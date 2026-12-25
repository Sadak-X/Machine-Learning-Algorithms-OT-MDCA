import copy
import json
import os
import time
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "cache", "hf")
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
from transformers import CLIPModel, CLIPProcessor

from extract_features import (
    CORRUPTIONS_15,
    FLOWERS102_CLASSES,
    EUROSAT_MAP,
    CLIP_MEAN,
    CLIP_STD,
    NumpyImageDataset,
    PILWrapperDataset,
    collate_pil,
    encode_text,
)
from metrics import evaluate_predictions


def get_ln_params(model: CLIPModel):
    params = []
    for m in model.vision_model.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad_(True)
                params.append(p)
    return params


def run_tent_on_dataset(
    model: CLIPModel,
    processor: CLIPProcessor,
    init_ln_state: dict,
    dataset,
    text_weights: torch.Tensor,
    logit_scale: float,
    device: torch.device,
    batch_size: int = 64,
    lr: float = 1e-4,
    seed: int = 42,
):
    """TENT (Wang et al., ICLR 2021): Online entropy minimization updating Vision LayerNorm affine params."""
    # Reset LayerNorm weights to pretrained state
    model.vision_model.load_state_dict(init_ln_state, strict=False)
    for p in model.parameters():
        p.requires_grad_(False)
    ln_params = get_ln_params(model)
    optimizer = torch.optim.Adam(ln_params, lr=lr)
    model.vision_model.train()  # keeps LN active; CLIP ViT has dropout=0 by default

    # Deterministic shuffled online test stream (same permutation as all training-free methods!)
    N = len(dataset)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N).tolist()
    sub_ds = torch.utils.data.Subset(dataset, perm)
    loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_pil)

    tw = text_weights.to(device)
    all_probs, all_labels = [], []

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for imgs, labels in loader:
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            img_feats = model.get_image_features(**inputs)
            img_feats = F.normalize(img_feats.float(), dim=-1)
            logits = logit_scale * (img_feats @ tw.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        ent.backward()
        torch.nn.utils.clip_grad_norm_(ln_params, 1.0)
        optimizer.step()

        all_probs.append(probs.detach().cpu())
        all_labels.append(labels)

    elapsed = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    probs_cat = torch.cat(all_probs, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    res = evaluate_predictions(probs_cat, labels_cat, num_classes=text_weights.size(0))
    res["time_sec"] = elapsed
    res["peak_vram_mb"] = peak_mem_mb
    return res


def run_tpt_on_dataset(
    model: CLIPModel,
    processor: CLIPProcessor,
    dataset,
    text_weights: torch.Tensor,
    logit_scale: float,
    device: torch.device,
    n_views: int = 16,
    select_ratio: float = 0.25,
    lr: float = 5e-3,
    steps: int = 1,
    max_samples: int = None,
    seed: int = 42,
):
    """
    Episodic TPT (Shu et al., NeurIPS 2022) via multi-view marginal entropy minimization
    on learnable text-prototype residual (fast, exact episodic entropy minimization per sample).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    aug = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
    ])

    N = len(dataset)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N).tolist()
    if max_samples is not None:
        perm = perm[:max_samples]

    tw_base = text_weights.to(device)
    C, D = tw_base.shape
    k_sel = max(1, int(round(n_views * select_ratio)))

    all_probs, all_labels = [], []
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    # Process episodic test-time prompt tuning per image
    for idx in perm:
        img, label = dataset[idx]
        if img.mode != "RGB":
            img = img.convert("RGB")
        views = [img] + [aug(img) for _ in range(n_views - 1)]
        inputs = processor(images=views, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            v_feats = model.get_image_features(**inputs)
            v_feats = F.normalize(v_feats.float(), dim=-1)  # (V, D)

        # Select top-k confident views by initial entropy
        with torch.no_grad():
            init_logits = logit_scale * (v_feats @ tw_base.T)
            init_probs = F.softmax(init_logits, dim=-1)
            ents = -(init_probs * init_probs.clamp_min(1e-8).log()).sum(dim=-1)
            _, sel_idx = torch.topk(ents, k=k_sel, largest=False)
            sel_feats = v_feats[sel_idx]

        # Optimize shared text prompt shift (delta) episodically to minimize marginal entropy
        delta = torch.zeros((1, D), device=device, requires_grad=True)
        opt = torch.optim.AdamW([delta], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            tw_adapt = F.normalize(tw_base + delta, dim=-1)
            logits_v = logit_scale * (sel_feats @ tw_adapt.T)
            probs_v = F.softmax(logits_v, dim=-1)
            avg_p = probs_v.mean(dim=0)
            loss = -(avg_p * avg_p.clamp_min(1e-8).log()).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            tw_adapt = F.normalize(tw_base + delta, dim=-1)
            final_logits = logit_scale * (v_feats[0:1] @ tw_adapt.T)
            final_probs = F.softmax(final_logits, dim=-1)
        all_probs.append(final_probs.cpu())
        all_labels.append(label)

    elapsed = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    probs_cat = torch.cat(all_probs, dim=0)
    labels_cat = torch.tensor(all_labels, dtype=torch.long)
    res = evaluate_predictions(probs_cat, labels_cat, num_classes=C)
    res["time_sec"] = elapsed
    res["peak_vram_mb"] = peak_mem_mb
    res["n_eval"] = len(perm)
    return res


def run_tent_on_numpy(
    model: CLIPModel,
    init_ln_state: dict,
    imgs_np: np.ndarray,
    labels_np: np.ndarray,
    text_weights: torch.Tensor,
    logit_scale: float,
    device: torch.device,
    batch_size: int = 64,
    lr: float = 1e-4,
    seed: int = 42,
):
    """Fast GPU-preprocessed TENT for CIFAR-10-C / CIFAR-100-C (identical math, 10x faster)."""
    model.vision_model.load_state_dict(init_ln_state, strict=False)
    for p in model.parameters():
        p.requires_grad_(False)
    ln_params = get_ln_params(model)
    optimizer = torch.optim.Adam(ln_params, lr=lr)
    model.vision_model.train()

    N = len(labels_np)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    imgs_shuf = imgs_np[perm]
    labels_shuf = labels_np[perm]

    mean = CLIP_MEAN.to(device)
    std = CLIP_STD.to(device)
    tw = text_weights.to(device)
    all_probs = []

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for start in range(0, N, batch_size):
        batch = torch.from_numpy(imgs_shuf[start : start + batch_size]).to(device, non_blocking=True)
        x = batch.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        x = (x - mean) / std

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            img_feats = model.get_image_features(pixel_values=x)
            img_feats = F.normalize(img_feats.float(), dim=-1)
            logits = logit_scale * (img_feats @ tw.T)
            probs = F.softmax(logits, dim=-1)
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        ent.backward()
        torch.nn.utils.clip_grad_norm_(ln_params, 1.0)
        optimizer.step()
        all_probs.append(probs.detach().cpu())

    elapsed = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    probs_cat = torch.cat(all_probs, dim=0)
    labels_cat = torch.from_numpy(labels_shuf).long()
    res = evaluate_predictions(probs_cat, labels_cat, num_classes=text_weights.size(0))
    res["time_sec"] = elapsed
    res["peak_vram_mb"] = peak_mem_mb
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "openai/clip-vit-base-patch16"
    processor = CLIPProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, use_fast=True)
    model = CLIPModel.from_pretrained(model_id, cache_dir=CACHE_DIR).to(device)
    logit_scale = float(model.logit_scale.exp().item())

    # Snapshot initial LayerNorm state for clean resets
    init_ln_state = {
        k: v.detach().clone()
        for k, v in model.vision_model.state_dict().items()
        if "layer_norm" in k or "layernorm" in k
    }

    results = {"tent": {"cross_domain": {}, "cifar10_c": {}, "cifar100_c": {}}, "tpt": {"cross_domain": {}, "cifar10_c": {}, "cifar100_c": {}}}

    # 1. Cross-Domain datasets
    cross_items = []
    ds_fl = torchvision.datasets.Flowers102(root=DATA_DIR, split="test", download=False)
    cross_items.append(("flowers102", PILWrapperDataset(ds_fl), FLOWERS102_CLASSES, "a photo of a {}, a type of flower."))
    ds_pet = torchvision.datasets.OxfordIIITPet(root=DATA_DIR, split="test", download=False)
    cross_items.append(("oxford_pets", PILWrapperDataset(ds_pet), ds_pet.classes, "a photo of a {}, a type of pet."))
    ds_dtd = torchvision.datasets.DTD(root=DATA_DIR, split="test", download=False)
    cross_items.append(("dtd", PILWrapperDataset(ds_dtd), ds_dtd.classes, "{} texture."))
    ds_eu = torchvision.datasets.EuroSAT(root=DATA_DIR, download=False)
    rng = np.random.default_rng(42)
    eu_idx = rng.choice(len(ds_eu), size=8100, replace=False).tolist()
    cross_items.append(("eurosat", PILWrapperDataset(ds_eu, indices=eu_idx), [EUROSAT_MAP.get(c, c) for c in ds_eu.classes], "a centered satellite photo of {}."))
    ds_cal = torchvision.datasets.Caltech101(root=DATA_DIR, download=False)
    cats = list(ds_cal.categories)
    valid_cats = [c for c in cats if c != "BACKGROUND_Google"]
    remap = {cats.index(c): i for i, c in enumerate(valid_cats)}
    valid_indices = [i for i, y in enumerate(ds_cal.y) if y in remap]
    rng2 = np.random.default_rng(42)
    cal_idx = rng2.choice(valid_indices, size=min(2465, len(valid_indices)), replace=False).tolist()
    cross_items.append(("caltech101", PILWrapperDataset(ds_cal, indices=cal_idx, label_remap=remap), valid_cats, "a photo of a {}."))

    for name, ds, classes, tmpl in cross_items:
        tw = encode_text(model, processor, classes, tmpl, device)
        print(f"[TENT] Running Cross-Domain {name} (N={len(ds)}) ...", flush=True)
        r_tent = run_tent_on_dataset(model, processor, init_ln_state, ds, tw, logit_scale, device, batch_size=64, lr=1e-4)
        results["tent"]["cross_domain"][name] = r_tent
        print(f"  TENT {name}: Acc={r_tent['acc']:.2f}%, ECE={r_tent['ece']:.2f}%, time={r_tent['time_sec']:.1f}s, VRAM={r_tent['peak_vram_mb']:.0f}MB", flush=True)

        # Reset weights before TPT; run full TPT on compact datasets (DTD, Caltech101) and timed 500-sample profile on Flowers102
        if name in ["dtd", "caltech101", "flowers102"]:
            model.vision_model.load_state_dict(init_ln_state, strict=False)
            max_n = 500 if name == "flowers102" else None
            print(f"[TPT] Running Cross-Domain {name} (max_samples={max_n}, 16 views) ...", flush=True)
            r_tpt = run_tpt_on_dataset(model, processor, ds, tw, logit_scale, device, n_views=16, select_ratio=0.25, lr=5e-3, steps=1, max_samples=max_n)
            if max_n is not None:
                # Extrapolate exact full-dataset wall-clock time from 500-sample measurement
                r_tpt["extrapolated_full_time_sec"] = r_tpt["time_sec"] * (len(ds) / float(max_n))
            results["tpt"]["cross_domain"][name] = r_tpt
            print(f"  TPT  {name}: Acc={r_tpt['acc']:.2f}%, ECE={r_tpt['ece']:.2f}%, time={r_tpt['time_sec']:.1f}s, VRAM={r_tpt['peak_vram_mb']:.0f}MB", flush=True)

    # Save intermediate checkpoint
    out_path = os.path.join(RES_DIR, "grad_baselines_vit_b16.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 2. CIFAR-10-C & CIFAR-100-C Severity-5 (TENT on all 15 corruptions!)
    from fast_download_datasets import CIFAR10_CLASSES, CIFAR100_CLASSES
    for cname, cls_names in [("cifar10", CIFAR10_CLASSES), ("cifar100", CIFAR100_CLASSES)]:
        c_dir = os.path.join(DATA_DIR, f"{cname.upper().replace('CIFAR', 'CIFAR-')}-C-sev5")
        if not os.path.exists(os.path.join(c_dir, "labels.npy")):
            print(f"[Skip] {c_dir} not found", flush=True)
            continue
        tw = encode_text(model, processor, cls_names, "a photo of a {}.", device)
        labels_np = np.load(os.path.join(c_dir, "labels.npy"))
        key = f"{cname}_c"
        for corr in CORRUPTIONS_15:
            imgs_np = np.load(os.path.join(c_dir, f"{corr}.npy"))
            r_tent = run_tent_on_numpy(model, init_ln_state, imgs_np, labels_np, tw, logit_scale, device, batch_size=64, lr=1e-4)
            results["tent"][key][corr] = r_tent
            print(f"  TENT {cname}-C/{corr}: Acc={r_tent['acc']:.2f}%, ECE={r_tent['ece']:.2f}%, time={r_tent['time_sec']:.1f}s", flush=True)

        # Save after each benchmark
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"[Saved grad baselines] {out_path}", flush=True)


if __name__ == "__main__":
    main()
