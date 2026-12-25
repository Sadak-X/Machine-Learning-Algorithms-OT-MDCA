import json
import os
import time
import numpy as np
import torch

from metrics import evaluate_predictions, reliability_diagram_stats
from tta_methods import (
    zero_shot_clip,
    t3a_tta,
    lame_tta,
    tda_tta,
    ot_tta,
    ot_mdca_tta,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT_DIR = os.path.join(BASE_DIR, "features")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

CORRUPTIONS_15 = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

CROSS_DATASETS = ["flowers102", "oxford_pets", "dtd", "eurosat", "caltech101"]


def load_feat_pack(path: str, device: torch.device, seed: int = 42):
    pack = torch.load(path, map_location="cpu", weights_only=False)
    feats = pack["features"].float()
    labels = pack["labels"].long()
    tw = pack["text_weights"].float()
    scale = float(pack.get("logit_scale", 100.0))

    # Deterministic shuffled online test stream (identical across all methods!)
    rng = np.random.default_rng(seed)
    perm = torch.from_numpy(rng.permutation(len(labels))).long()
    feats = feats[perm].to(device)
    labels = labels[perm].to(device)
    tw = tw.to(device)
    return feats, labels, tw, scale


def make_imbalanced_indices(labels_cpu: torch.Tensor, num_classes: int, imbalance_factor: float, seed: int = 42):
    """Exponential long-tail subsampling (IF = N_max / N_min), then shuffled into online stream."""
    rng = np.random.default_rng(seed)
    by_class = [torch.where(labels_cpu == c)[0].numpy() for c in range(num_classes)]
    max_n = min(len(idx) for idx in by_class)
    chosen = []
    for c in range(num_classes):
        frac = (1.0 / imbalance_factor) ** (c / max(num_classes - 1, 1))
        n_keep = max(5, int(round(max_n * frac)))
        sel = rng.choice(by_class[c], size=min(n_keep, len(by_class[c])), replace=False)
        chosen.append(sel)
    all_idx = np.concatenate(chosen)
    rng.shuffle(all_idx)
    return torch.from_numpy(all_idx).long()


def run_all_methods_on_pack(feats, labels, tw, scale, batch_size=64, ours_kwargs=None):
    C = tw.size(0)
    ours_kwargs = ours_kwargs or {}
    out = {}

    methods = [
        ("Zero-Shot CLIP", lambda: zero_shot_clip(feats, tw, scale)),
        ("T3A", lambda: t3a_tta(feats, tw, scale, batch_size=batch_size, filter_k=20)),
        ("LAME", lambda: lame_tta(feats, tw, scale, batch_size=batch_size, knn=5)),
        ("TDA", lambda: tda_tta(feats, tw, scale, batch_size=batch_size, labels_for_diag=labels)),
        ("OT-TTA", lambda: ot_tta(feats, tw, scale, batch_size=batch_size, ot_eps=1.0, rho=1.0)),
        ("OT-MDCA (Ours)", lambda: ot_mdca_tta(feats, tw, scale, batch_size=batch_size, labels_for_diag=labels, **ours_kwargs)),
    ]

    probs_store = {}
    for mname, fn in methods:
        probs, info = fn()
        ev = evaluate_predictions(probs, labels, num_classes=C)
        ev["time_sec"] = info["time_sec"]
        if "pos_cache_purity" in info and info["pos_cache_purity"] is not None:
            ev["pos_cache_purity"] = info["pos_cache_purity"]
            ev["pos_cache_size"] = info["pos_cache_size"]
        out[mname] = ev
        probs_store[mname] = probs

    return out, probs_store


def avg_metrics(dict_of_datasets):
    """Aggregate mean metrics per method across a dict of {dataset_name: {method: metrics}}."""
    methods = list(next(iter(dict_of_datasets.values())).keys())
    summary = {}
    for m in methods:
        summary[m] = {}
        for k in ["acc", "macro_f1", "ece", "pred_norm_entropy", "pred_kl_uniform", "max_class_frac_pct", "time_sec"]:
            vals = [d[m][k] for d in dict_of_datasets.values() if k in d[m]]
            if vals:
                summary[m][k] = float(np.mean(vals))
        pur = [d[m]["pos_cache_purity"] for d in dict_of_datasets.values() if "pos_cache_purity" in d[m]]
        if pur:
            summary[m]["pos_cache_purity"] = float(np.mean(pur))
    return summary


def run_benchmark_suite(tag: str = "vit_b16", batch_size: int = 64, ours_kwargs=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fdir = os.path.join(FEAT_DIR, tag)
    print(f"\n================ Running Benchmark Suite ({tag}) on {device} ================", flush=True)

    results = {"backbone": tag, "batch_size": batch_size, "cross_domain": {}, "cifar10_c": {}, "cifar100_c": {}, "clean": {}}

    # 1. Cross-Domain
    for ds in CROSS_DATASETS:
        p = os.path.join(fdir, f"{ds}.pt")
        if not os.path.exists(p):
            print(f"[Missing] {p}", flush=True)
            continue
        feats, labels, tw, scale = load_feat_pack(p, device, seed=42)
        res, _ = run_all_methods_on_pack(feats, labels, tw, scale, batch_size=batch_size, ours_kwargs=ours_kwargs)
        results["cross_domain"][ds] = res
        print(f"  [Cross] {ds:12s} | ZS={res['Zero-Shot CLIP']['acc']:5.2f} | T3A={res['T3A']['acc']:5.2f} | LAME={res['LAME']['acc']:5.2f} | TDA={res['TDA']['acc']:5.2f} | OT={res['OT-TTA']['acc']:5.2f} | Ours={res['OT-MDCA (Ours)']['acc']:5.2f} (ECE {res['Zero-Shot CLIP']['ece']:.2f}->{res['OT-MDCA (Ours)']['ece']:.2f})", flush=True)

    # 2. Clean CIFAR-10 / 100
    for cname in ["cifar10", "cifar100"]:
        p = os.path.join(fdir, f"{cname}_clean.pt")
        if os.path.exists(p):
            feats, labels, tw, scale = load_feat_pack(p, device, seed=42)
            res, _ = run_all_methods_on_pack(feats, labels, tw, scale, batch_size=batch_size, ours_kwargs=ours_kwargs)
            results["clean"][cname] = res
            print(f"  [Clean] {cname:12s} | ZS={res['Zero-Shot CLIP']['acc']:5.2f} | TDA={res['TDA']['acc']:5.2f} | Ours={res['OT-MDCA (Ours)']['acc']:5.2f}", flush=True)

    # 3. CIFAR-10-C & CIFAR-100-C (15 corruptions)
    for cname in ["cifar10", "cifar100"]:
        cdir = os.path.join(fdir, f"{cname}_c_sev5")
        if not os.path.exists(cdir):
            continue
        key = f"{cname}_c"
        for corr in CORRUPTIONS_15:
            p = os.path.join(cdir, f"{corr}.pt")
            if not os.path.exists(p):
                continue
            feats, labels, tw, scale = load_feat_pack(p, device, seed=42)
            res, _ = run_all_methods_on_pack(feats, labels, tw, scale, batch_size=batch_size, ours_kwargs=ours_kwargs)
            results[key][corr] = res
        avg = avg_metrics(results[key])
        results[f"{key}_avg"] = avg
        print(f"\n  [{cname.upper()}-C Avg 15]", flush=True)
        for m, v in avg.items():
            pur_str = f" | Purity={v['pos_cache_purity']:.2f}%" if "pos_cache_purity" in v else ""
            print(f"    {m:16s}: Acc={v['acc']:6.2f}% | F1={v['macro_f1']:6.2f}% | ECE={v['ece']:5.2f}% | NormEnt={v['pred_norm_entropy']:.3f}{pur_str}", flush=True)

    if results["cross_domain"]:
        avg_cd = avg_metrics(results["cross_domain"])
        results["cross_domain_avg"] = avg_cd
        print(f"\n  [Cross-Domain Avg {len(results['cross_domain'])}]", flush=True)
        for m, v in avg_cd.items():
            print(f"    {m:16s}: Acc={v['acc']:6.2f}% | F1={v['macro_f1']:6.2f}% | ECE={v['ece']:5.2f}% | Time={v['time_sec']:.3f}s", flush=True)

    out_path = os.path.join(RES_DIR, f"main_results_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)
    return results


def run_ablations_and_extras(tag: str = "vit_b16", batch_size: int = 64, ours_kwargs=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fdir = os.path.join(FEAT_DIR, tag)
    ours_kwargs = ours_kwargs or {}

    # ---------------- 1. Ablation Study ----------------
    print("\n================ Running Ablation Study ================", flush=True)
    ablation_configs = [
        ("Zero-Shot CLIP", dict(use_ot=False, use_pos_cache=False, use_neg_cache=False, use_manifold=False, use_calibration=False)),
        ("+ Pos Cache Only", dict(use_ot=False, use_pos_cache=True, use_neg_cache=False, use_manifold=False, use_calibration=False)),
        ("+ Pos & Neg Dual Cache", dict(use_ot=False, use_pos_cache=True, use_neg_cache=True, use_manifold=False, use_calibration=False)),
        ("+ Unbalanced OT (OT-Purified Cache)", dict(use_ot=True, use_pos_cache=True, use_neg_cache=True, use_manifold=False, use_calibration=False)),
        ("+ Manifold Diffusion (w/o Calib)", dict(use_ot=True, use_pos_cache=True, use_neg_cache=True, use_manifold=True, use_calibration=False)),
        ("Full OT-MDCA (+ Uncertainty Calib)", dict(use_ot=True, use_pos_cache=True, use_neg_cache=True, use_manifold=True, use_calibration=True)),
        ("w/o Negative Cache", dict(use_ot=True, use_pos_cache=True, use_neg_cache=False, use_manifold=True, use_calibration=True)),
        ("w/o Optimal Transport", dict(use_ot=False, use_pos_cache=True, use_neg_cache=True, use_manifold=True, use_calibration=True)),
        ("w/o Manifold Diffusion", dict(use_ot=True, use_pos_cache=True, use_neg_cache=True, use_manifold=False, use_calibration=True)),
    ]

    abl_results = {}
    for cfg_name, cfg_flags in ablation_configs:
        merged = dict(ours_kwargs)
        merged.update(cfg_flags)
        c10_accs, c10_eces, c10_purs = [], [], []
        c100_accs, c100_eces = [], []
        cd_accs, cd_eces = [], []

        for corr in CORRUPTIONS_15:
            feats, labels, tw, scale = load_feat_pack(os.path.join(fdir, "cifar10_c_sev5", f"{corr}.pt"), device)
            probs, info = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, labels_for_diag=labels, **merged)
            ev = evaluate_predictions(probs, labels, tw.size(0))
            c10_accs.append(ev["acc"])
            c10_eces.append(ev["ece"])
            if info["pos_cache_purity"] is not None:
                c10_purs.append(info["pos_cache_purity"])

            feats100, labels100, tw100, scale100 = load_feat_pack(os.path.join(fdir, "cifar100_c_sev5", f"{corr}.pt"), device)
            probs100, _ = ot_mdca_tta(feats100, tw100, scale100, batch_size=batch_size, **merged)
            ev100 = evaluate_predictions(probs100, labels100, tw100.size(0))
            c100_accs.append(ev100["acc"])
            c100_eces.append(ev100["ece"])

        for ds in CROSS_DATASETS:
            p = os.path.join(fdir, f"{ds}.pt")
            if not os.path.exists(p):
                continue
            feats, labels, tw, scale = load_feat_pack(p, device)
            probs, _ = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, **merged)
            ev = evaluate_predictions(probs, labels, tw.size(0))
            cd_accs.append(ev["acc"])
            cd_eces.append(ev["ece"])

        abl_results[cfg_name] = {
            "cifar10_c_acc": float(np.mean(c10_accs)),
            "cifar10_c_ece": float(np.mean(c10_eces)),
            "cifar10_c_purity": float(np.mean(c10_purs)) if c10_purs else None,
            "cifar100_c_acc": float(np.mean(c100_accs)),
            "cifar100_c_ece": float(np.mean(c100_eces)),
            "cross_domain_acc": float(np.mean(cd_accs)),
            "cross_domain_ece": float(np.mean(cd_eces)),
        }
        r = abl_results[cfg_name]
        print(f"  [Abl] {cfg_name:38s} | C10C={r['cifar10_c_acc']:5.2f}/{r['cifar10_c_ece']:4.2f} | C100C={r['cifar100_c_acc']:5.2f}/{r['cifar100_c_ece']:4.2f} | CD={r['cross_domain_acc']:5.2f}/{r['cross_domain_ece']:4.2f}", flush=True)

    with open(os.path.join(RES_DIR, f"ablation_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(abl_results, f, indent=2)

    # ---------------- 2. Imbalanced / Non-IID Stream Stress Test ----------------
    print("\n================ Running Imbalanced Stream Stress Test ================", flush=True)
    ifs = [1, 5, 10, 20, 50]
    stress_corrs = ["gaussian_noise", "defocus_blur", "fog", "contrast", "jpeg_compression"]
    stress_res = {}
    for iff in ifs:
        stress_res[str(iff)] = {m: [] for m in ["Zero-Shot CLIP", "TDA", "Balanced OT-TTA", "Ours (Rigid OT)", "Ours (Unbalanced OT)"]}
        for corr in stress_corrs:
            pack = torch.load(os.path.join(fdir, "cifar10_c_sev5", f"{corr}.pt"), map_location="cpu", weights_only=False)
            idx = make_imbalanced_indices(pack["labels"].long(), 10, iff, seed=42)
            feats = pack["features"][idx].float().to(device)
            labels = pack["labels"][idx].long().to(device)
            tw = pack["text_weights"].float().to(device)
            scale = float(pack.get("logit_scale", 100.0))

            p_zs, _ = zero_shot_clip(feats, tw, scale)
            p_tda, _ = tda_tta(feats, tw, scale, batch_size=batch_size)
            p_ot, _ = ot_tta(feats, tw, scale, batch_size=batch_size, ot_eps=1.0, rho=1.0)
            rigid_kw = dict(ours_kwargs); rigid_kw.update(dict(ot_rho=1.0, prior_gamma=0.0))
            p_rigid, _ = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, **rigid_kw)
            p_unbal, _ = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, **ours_kwargs)

            for m, pr in [
                ("Zero-Shot CLIP", p_zs),
                ("TDA", p_tda),
                ("Balanced OT-TTA", p_ot),
                ("Ours (Rigid OT)", p_rigid),
                ("Ours (Unbalanced OT)", p_unbal),
            ]:
                stress_res[str(iff)][m].append(evaluate_predictions(pr, labels, 10))

        # Average over 5 representative corruptions
        for m in list(stress_res[str(iff)].keys()):
            items = stress_res[str(iff)][m]
            stress_res[str(iff)][m] = {
                "acc": float(np.mean([x["acc"] for x in items])),
                "macro_f1": float(np.mean([x["macro_f1"] for x in items])),
                "ece": float(np.mean([x["ece"] for x in items])),
            }
        sr = stress_res[str(iff)]
        print(f"  [Stress IF={iff:2d}] ZS={sr['Zero-Shot CLIP']['acc']:5.2f} | TDA={sr['TDA']['acc']:5.2f} | Bal-OT={sr['Balanced OT-TTA']['acc']:5.2f} | Ours(Rigid)={sr['Ours (Rigid OT)']['acc']:5.2f} | Ours(Unbal)={sr['Ours (Unbalanced OT)']['acc']:5.2f}", flush=True)

    with open(os.path.join(RES_DIR, f"imbalanced_stress_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(stress_res, f, indent=2)

    # ---------------- 3. Hyperparameter Sensitivity Analysis ----------------
    print("\n================ Running Hyperparameter Sensitivity ================", flush=True)
    sens = {"pos_shot": {}, "ot_rho_bal": {}, "ot_rho_imbal20": {}, "diff_eta": {}, "knn": {}, "batch_size": {}}
    sens_corrs = ["gaussian_noise", "defocus_blur", "fog", "contrast", "jpeg_compression"]

    def eval_c10_subset(kw, bs=batch_size, imbal_if=1):
        accs, eces = [], []
        for corr in sens_corrs:
            pack = torch.load(os.path.join(fdir, "cifar10_c_sev5", f"{corr}.pt"), map_location="cpu", weights_only=False)
            if imbal_if > 1:
                idx = make_imbalanced_indices(pack["labels"].long(), 10, imbal_if, seed=42)
                feats, labels = pack["features"][idx].float().to(device), pack["labels"][idx].long().to(device)
            else:
                rng = np.random.default_rng(42)
                perm = torch.from_numpy(rng.permutation(len(pack["labels"]))).long()
                feats, labels = pack["features"][perm].float().to(device), pack["labels"][perm].long().to(device)
            tw = pack["text_weights"].float().to(device)
            scale = float(pack.get("logit_scale", 100.0))
            pr, _ = ot_mdca_tta(feats, tw, scale, batch_size=bs, **kw)
            ev = evaluate_predictions(pr, labels, 10)
            accs.append(ev["acc"])
            eces.append(ev["ece"])
        return {"acc": float(np.mean(accs)), "ece": float(np.mean(eces))}

    for kp in [1, 2, 3, 4, 6, 8, 12]:
        kw = dict(ours_kwargs); kw["pos_shot"] = kp
        sens["pos_shot"][str(kp)] = eval_c10_subset(kw)

    for rho in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
        kw = dict(ours_kwargs); kw["ot_rho"] = rho
        sens["ot_rho_bal"][str(rho)] = eval_c10_subset(kw, imbal_if=1)
        sens["ot_rho_imbal20"][str(rho)] = eval_c10_subset(kw, imbal_if=20)

    for eta in [0.0, 0.1, 0.2, 0.25, 0.35, 0.5]:
        kw = dict(ours_kwargs); kw["diff_eta"] = eta
        sens["diff_eta"][str(eta)] = eval_c10_subset(kw)

    for k in [2, 4, 8, 12, 16, 24]:
        kw = dict(ours_kwargs); kw["knn"] = k
        sens["knn"][str(k)] = eval_c10_subset(kw)

    for bs in [16, 32, 64, 128, 256]:
        sens["batch_size"][str(bs)] = eval_c10_subset(dict(ours_kwargs), bs=bs)

    with open(os.path.join(RES_DIR, f"sensitivity_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2)
    print(f"[Saved sensitivity_{tag}.json]", flush=True)

    # ---------------- 4. Multi-Seed Order Stability ----------------
    print("\n================ Running Multi-Seed Order Stability ================", flush=True)
    seed_res = {}
    for sd in [42, 100, 2026]:
        c10_a, c10_e, cd_a, cd_e = [], [], [], []
        for corr in CORRUPTIONS_15:
            feats, labels, tw, scale = load_feat_pack(os.path.join(fdir, "cifar10_c_sev5", f"{corr}.pt"), device, seed=sd)
            pr, _ = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, **ours_kwargs)
            ev = evaluate_predictions(pr, labels, 10)
            c10_a.append(ev["acc"]); c10_e.append(ev["ece"])
        for ds in CROSS_DATASETS:
            p = os.path.join(fdir, f"{ds}.pt")
            if os.path.exists(p):
                feats, labels, tw, scale = load_feat_pack(p, device, seed=sd)
                pr, _ = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, **ours_kwargs)
                ev = evaluate_predictions(pr, labels, tw.size(0))
                cd_a.append(ev["acc"]); cd_e.append(ev["ece"])
        seed_res[str(sd)] = {
            "cifar10_c_acc": float(np.mean(c10_a)),
            "cifar10_c_ece": float(np.mean(c10_e)),
            "cross_domain_acc": float(np.mean(cd_a)),
            "cross_domain_ece": float(np.mean(cd_e)),
        }
    with open(os.path.join(RES_DIR, f"multiseed_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(seed_res, f, indent=2)
    print("[Multi-seed]", seed_res, flush=True)

    # ---------------- 5. Diagnostics for Plots (Reliability, Collapse Hist, Online Trace) ----------------
    print("\n================ Saving Diagnostics for Visualizations ================", flush=True)
    diag = {}
    for target_name, path in [
        ("c10c_gaussian_noise", os.path.join(fdir, "cifar10_c_sev5", "gaussian_noise.pt")),
        ("c10c_contrast", os.path.join(fdir, "cifar10_c_sev5", "contrast.pt")),
        ("c10c_fog", os.path.join(fdir, "cifar10_c_sev5", "fog.pt")),
        ("eurosat", os.path.join(fdir, "eurosat.pt")),
    ]:
        if not os.path.exists(path):
            continue
        feats, labels, tw, scale = load_feat_pack(path, device, seed=42)
        C = tw.size(0)
        p_zs, _ = zero_shot_clip(feats, tw, scale)
        p_tda, info_tda = tda_tta(feats, tw, scale, batch_size=batch_size, labels_for_diag=labels)
        p_lame, _ = lame_tta(feats, tw, scale, batch_size=batch_size)
        p_ot, _ = ot_tta(feats, tw, scale, batch_size=batch_size)
        p_ours, info_ours = ot_mdca_tta(feats, tw, scale, batch_size=batch_size, labels_for_diag=labels, **ours_kwargs)

        # Cumulative online accuracy traces (every batch)
        def cum_trace(probs_t):
            correct = (probs_t.argmax(dim=-1) == labels).float().cpu().numpy()
            steps = list(range(batch_size, len(correct) + 1, batch_size))
            return [float(correct[:s].mean() * 100.0) for s in steps]

        diag[target_name] = {
            "num_classes": C,
            "true_counts": torch.bincount(labels, minlength=C).cpu().tolist(),
            "methods": {},
            "tda_cache_purity": info_tda.get("pos_cache_purity"),
            "ours_cache_purity": info_ours.get("pos_cache_purity"),
        }
        for m, pr in [("Zero-Shot CLIP", p_zs), ("LAME", p_lame), ("TDA", p_tda), ("OT-TTA", p_ot), ("OT-MDCA (Ours)", p_ours)]:
            ev = evaluate_predictions(pr, labels, C)
            ev["reliability"] = reliability_diagram_stats(pr, labels, n_bins=15)
            ev["cum_acc_trace"] = cum_trace(pr)
            diag[target_name]["methods"][m] = ev

    with open(os.path.join(RES_DIR, f"diagnostics_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    print(f"[Saved diagnostics_{tag}.json]", flush=True)


if __name__ == "__main__":
    run_benchmark_suite("vit_b16", batch_size=64)
    run_ablations_and_extras("vit_b16", batch_size=64)
    if os.path.exists(os.path.join(FEAT_DIR, "vit_b32", "eurosat.pt")):
        run_benchmark_suite("vit_b32", batch_size=64)
