import json
import os
import time
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "cache", "hf")
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
os.makedirs(FEAT_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from transformers import CLIPModel, CLIPProcessor

CORRUPTIONS_15 = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

# Official Oxford Flowers102 class names (1-indexed in dataset, 0-indexed list here)
FLOWERS102_CLASSES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise",
    "monkshood", "globe thistle", "snapdragon", "colt's foot", "king protea",
    "spear thistle", "yellow iris", "globe-flower", "purple coneflower",
    "peruvian lily", "balloon flower", "giant white arum lily", "fire lily",
    "pincushion flower", "fritillary", "red ginger", "grape hyacinth",
    "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke",
    "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower",
    "great masterwort", "siam tulip", "lenten rose", "barbeton daisy",
    "daffodil", "sword lily", "poinsettia", "bolero deep blue", "wallflower",
    "marigold", "buttercup", "oxeye daisy", "common dandelion", "petunia",
    "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff",
    "gaura", "geranium", "orange dahlia", "pink-yellow dahlia", "cautleya spicata",
    "japanese anemone", "black-eyed susan", "silverbush", "californian poppy",
    "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy",
    "gazania", "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani",
    "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum",
    "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia",
    "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]

# Official CoOp / TPT / TDA human-readable EuroSAT class names
EUROSAT_MAP = {
    "AnnualCrop": "annual crop land",
    "Forest": "forest",
    "HerbaceousVegetation": "brushland or shrubland",
    "Highway": "highway or road",
    "Industrial": "industrial buildings or commercial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings or homes or apartments",
    "River": "river",
    "SeaLake": "lake or sea",
}


class NumpyImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        return img, int(self.labels[idx])


class PILWrapperDataset(Dataset):
    def __init__(self, base_ds, indices=None, label_remap=None):
        self.base_ds = base_ds
        self.indices = indices
        self.label_remap = label_remap

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.base_ds)

    def __getitem__(self, idx):
        real_idx = self.indices[idx] if self.indices is not None else idx
        img, label = self.base_ds[real_idx]
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.label_remap is not None:
            label = self.label_remap[label]
        return img, int(label)


def collate_pil(batch):
    imgs, labels = zip(*batch)
    return list(imgs), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def encode_text(model, processor, class_names, template, device):
    prompts = [template.format(c.replace("_", " ")) for c in class_names]
    inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    text_feats = model.get_text_features(**inputs)
    text_feats = F.normalize(text_feats.float(), dim=-1)
    return text_feats.cpu()


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


@torch.no_grad()
def encode_numpy_gpu(model, imgs_np: np.ndarray, labels_np: np.ndarray, device, batch_size=256):
    """Exact CLIP bicubic 224x224 + normalize on GPU: ~10x faster than CPU PIL loop."""
    mean = CLIP_MEAN.to(device)
    std = CLIP_STD.to(device)
    N = len(labels_np)
    feats_list = []
    for start in range(0, N, batch_size):
        batch = torch.from_numpy(imgs_np[start : start + batch_size]).to(device, non_blocking=True)
        # (B, H, W, 3) -> (B, 3, H, W) float in [0, 1]
        x = batch.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        x = (x - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.float16):
            img_feats = model.get_image_features(pixel_values=x)
        img_feats = F.normalize(img_feats.float(), dim=-1)
        feats_list.append(img_feats.cpu())
    return torch.cat(feats_list, dim=0), torch.from_numpy(labels_np).long()


@torch.no_grad()
def encode_images(model, processor, dataset, device, batch_size=256):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pil,
    )
    feats_list, labels_list = [], []
    for imgs, labels in loader:
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            img_feats = model.get_image_features(**inputs)
        img_feats = F.normalize(img_feats.float(), dim=-1)
        feats_list.append(img_feats.cpu())
        labels_list.append(labels)
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def extract_for_backbone(model_id: str, tag: str, include_cifarc: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Extracting features with {model_id} ({tag}) on {device} ===", flush=True)
    processor = CLIPProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, use_fast=True)
    model = CLIPModel.from_pretrained(model_id, cache_dir=CACHE_DIR).to(device)
    model.eval()
    logit_scale = float(model.logit_scale.exp().item())
    print(f"Loaded {model_id}, logit_scale={logit_scale:.4f}", flush=True)

    out_dir = os.path.join(FEAT_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Cross-Domain Datasets (TPT / TDA benchmark protocol)
    cross_specs = []
    # Flowers102 (test split = 6149 images)
    try:
        ds = torchvision.datasets.Flowers102(root=DATA_DIR, split="test", download=False)
        cross_specs.append(("flowers102", PILWrapperDataset(ds), FLOWERS102_CLASSES, "a photo of a {}, a type of flower."))
    except Exception as e:
        print(f"[Skip] flowers102: {e}", flush=True)

    # OxfordIIITPet (test split = 3669 images)
    try:
        ds = torchvision.datasets.OxfordIIITPet(root=DATA_DIR, split="test", download=False)
        cross_specs.append(("oxford_pets", PILWrapperDataset(ds), ds.classes, "a photo of a {}, a type of pet."))
    except Exception as e:
        print(f"[Skip] oxford_pets: {e}", flush=True)

    # DTD (test split = 1880 images)
    try:
        ds = torchvision.datasets.DTD(root=DATA_DIR, split="test", download=False)
        cross_specs.append(("dtd", PILWrapperDataset(ds), ds.classes, "{} texture."))
    except Exception as e:
        print(f"[Skip] dtd: {e}", flush=True)

    # EuroSAT (deterministic 8100-sample test split matching CoOp/TPT size)
    try:
        ds = torchvision.datasets.EuroSAT(root=DATA_DIR, download=False)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(ds), size=8100, replace=False)
        classes = [EUROSAT_MAP.get(c, c) for c in ds.classes]
        cross_specs.append(("eurosat", PILWrapperDataset(ds, indices=idx.tolist()), classes, "a centered satellite photo of {}."))
    except Exception as e:
        print(f"[Skip] eurosat: {e}", flush=True)

    # Caltech101 (exclude BACKGROUND_Google matching CoOp/TPT/TDA 100-class protocol, deterministic 2465 test samples)
    try:
        ds = torchvision.datasets.Caltech101(root=DATA_DIR, download=False)
        cats = list(ds.categories)
        valid_cats = [c for c in cats if c != "BACKGROUND_Google"]
        remap = {cats.index(c): i for i, c in enumerate(valid_cats)}
        valid_indices = [i for i, y in enumerate(ds.y) if y in remap]
        rng = np.random.default_rng(42)
        test_idx = rng.choice(valid_indices, size=min(2465, len(valid_indices)), replace=False)
        cross_specs.append(("caltech101", PILWrapperDataset(ds, indices=test_idx.tolist(), label_remap=remap), valid_cats, "a photo of a {}."))
    except Exception as e:
        print(f"[Skip] caltech101: {e}", flush=True)

    for name, ds, classes, template in cross_specs:
        save_path = os.path.join(out_dir, f"{name}.pt")
        if os.path.exists(save_path):
            print(f"[Cached] {save_path}", flush=True)
            continue
        t0 = time.time()
        text_w = encode_text(model, processor, classes, template, device)
        feats, labels = encode_images(model, processor, ds, device, batch_size=256)
        torch.save({
            "features": feats,
            "labels": labels,
            "text_weights": text_w,
            "classes": classes,
            "template": template,
            "logit_scale": logit_scale,
        }, save_path)
        print(f"[Saved] {name}: feats={tuple(feats.shape)}, classes={len(classes)}, time={time.time()-t0:.1f}s", flush=True)

    # 2. Clean CIFAR-10 & CIFAR-100 (from fast HF npz)
    from fast_download_datasets import CIFAR10_CLASSES, CIFAR100_CLASSES
    for cname, cls_names in [("cifar10", CIFAR10_CLASSES), ("cifar100", CIFAR100_CLASSES)]:
        save_path = os.path.join(out_dir, f"{cname}_clean.pt")
        npz_path = os.path.join(DATA_DIR, f"{cname}_test.npz")
        if not os.path.exists(npz_path):
            print(f"[Skip] {npz_path} not found", flush=True)
            continue
        dat = np.load(npz_path)
        clean_imgs = dat["images"]
        clean_labels = dat["labels"]
        text_w = encode_text(model, processor, cls_names, "a photo of a {}.", device)
        if not os.path.exists(save_path):
            t0 = time.time()
            feats, labels = encode_numpy_gpu(model, clean_imgs, clean_labels, device, batch_size=256)
            torch.save({
                "features": feats,
                "labels": labels,
                "text_weights": text_w,
                "classes": cls_names,
                "template": "a photo of a {}.",
                "logit_scale": logit_scale,
            }, save_path)
            print(f"[Saved] {cname}_clean: feats={tuple(feats.shape)}, time={time.time()-t0:.1f}s", flush=True)

        # 3. CIFAR-10-C & CIFAR-100-C Severity-5 (15 corruptions)
        if include_cifarc:
            c_dir = os.path.join(DATA_DIR, f"{cname.upper().replace('CIFAR', 'CIFAR-')}-C-sev5")
            if os.path.exists(os.path.join(c_dir, "labels.npy")):
                labels_np = np.load(os.path.join(c_dir, "labels.npy"))
                c_out = os.path.join(out_dir, f"{cname}_c_sev5")
                os.makedirs(c_out, exist_ok=True)
                for corr in CORRUPTIONS_15:
                    sp = os.path.join(c_out, f"{corr}.pt")
                    if os.path.exists(sp):
                        continue
                    imgs_np = np.load(os.path.join(c_dir, f"{corr}.npy"))
                    t0 = time.time()
                    feats, labels = encode_numpy_gpu(model, imgs_np, labels_np, device, batch_size=256)
                    torch.save({
                        "features": feats,
                        "labels": labels,
                        "text_weights": text_w,
                        "classes": cls_names,
                        "corruption": corr,
                        "logit_scale": logit_scale,
                    }, sp)
                    print(f"[Saved] {cname}-C/{corr}: feats={tuple(feats.shape)}, time={time.time()-t0:.1f}s", flush=True)
            else:
                print(f"[Wait] {c_dir} not ready yet.", flush=True)


if __name__ == "__main__":
    extract_for_backbone("openai/clip-vit-base-patch16", "vit_b16", include_cifarc=True)
    extract_for_backbone("openai/clip-vit-base-patch32", "vit_b32", include_cifarc=True)
    print("[EXTRACTION COMPLETE]", flush=True)
