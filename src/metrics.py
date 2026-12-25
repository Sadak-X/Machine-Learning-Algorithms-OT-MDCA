import numpy as np
import torch


def top1_accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    preds = probs.argmax(dim=-1)
    return float((preds == labels).float().mean().item() * 100.0)


def macro_f1(probs: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    preds = probs.argmax(dim=-1).cpu().numpy()
    y = labels.cpu().numpy()
    f1s = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (y == c))
        fp = np.sum((preds == c) & (y != c))
        fn = np.sum((preds != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2.0 * tp / denom))
    return float(np.mean(f1s) * 100.0)


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Standard ECE (Guo et al., ICML 2017) in percentage (%)."""
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels).float()
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = torch.zeros(1, device=probs.device)
    n = probs.size(0)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += torch.abs(conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece.item() * 100.0)


def reliability_diagram_stats(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15):
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels).float()
    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    bin_accs, bin_confs, bin_counts = [], [], []
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(in_bin.sum().item())
        bin_counts.append(cnt)
        if cnt > 0:
            bin_accs.append(float(accuracies[in_bin].mean().item()))
            bin_confs.append(float(confidences[in_bin].mean().item()))
        else:
            bin_accs.append(0.0)
            bin_confs.append(float((lo + hi).item() / 2.0))
    return {
        "bin_edges": bin_boundaries.cpu().tolist(),
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def prediction_collapse_metrics(probs: torch.Tensor, num_classes: int):
    """Measures class collapse via normalized entropy & KL divergence to uniform."""
    preds = probs.argmax(dim=-1)
    counts = torch.bincount(preds, minlength=num_classes).float()
    dist = counts / counts.sum().clamp_min(1.0)
    eps = 1e-12
    ent = -(dist * (dist + eps).log()).sum().item()
    norm_ent = ent / np.log(num_classes)
    kl_unif = float((dist * ((dist + eps).log() + np.log(num_classes))).sum().item())
    max_class_frac = float(dist.max().item() * 100.0)
    return {
        "pred_norm_entropy": float(norm_ent),
        "pred_kl_uniform": float(kl_unif),
        "max_class_frac_pct": max_class_frac,
        "pred_counts": counts.long().cpu().tolist(),
    }


def evaluate_predictions(probs: torch.Tensor, labels: torch.Tensor, num_classes: int):
    out = {
        "acc": top1_accuracy(probs, labels),
        "macro_f1": macro_f1(probs, labels, num_classes),
        "ece": expected_calibration_error(probs, labels),
    }
    out.update(prediction_collapse_metrics(probs, num_classes))
    return out
