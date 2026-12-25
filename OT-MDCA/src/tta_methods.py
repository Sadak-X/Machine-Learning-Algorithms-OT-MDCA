import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def shannon_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return -(probs * (probs.clamp_min(eps)).log()).sum(dim=-1)


def zero_shot_clip(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
) -> Tuple[torch.Tensor, Dict]:
    t0 = time.perf_counter()
    logits = logit_scale * (features @ text_weights.T)
    probs = F.softmax(logits, dim=-1)
    elapsed = time.perf_counter() - t0
    return probs, {"time_sec": elapsed}


def t3a_tta(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
    batch_size: int = 64,
    filter_k: int = 20,
) -> Tuple[torch.Tensor, Dict]:
    """T3A (Iwasawa & Matsuo, NeurIPS 2021): Test-Time Classifier Adjustment."""
    t0 = time.perf_counter()
    device = features.device
    N, D = features.shape
    C = text_weights.shape[0]

    # Support set per class: list of tensors (features, entropies)
    # Initialize with text prototype as anchor with entropy 0.0
    support_feats = [text_weights[c : c + 1].clone() for c in range(C)]
    support_ents = [torch.zeros(1, device=device) for _ in range(C)]

    all_probs = []
    for start in range(0, N, batch_size):
        x = features[start : start + batch_size]
        # Current prototypes = mean of top-K lowest-entropy supports per class
        protos = torch.stack(
            [F.normalize(sf.mean(dim=0, keepdim=True), dim=-1).squeeze(0) for sf in support_feats],
            dim=0,
        )
        logits = logit_scale * (x @ protos.T)
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs)

        # Update support sets online with incoming batch
        base_logits = logit_scale * (x @ text_weights.T)
        base_probs = F.softmax(base_logits, dim=-1)
        ents = shannon_entropy(base_probs)
        preds = base_probs.argmax(dim=-1)

        for i in range(x.size(0)):
            c = int(preds[i].item())
            sf = torch.cat([support_feats[c], x[i : i + 1]], dim=0)
            se = torch.cat([support_ents[c], ents[i : i + 1]], dim=0)
            if sf.size(0) > filter_k:
                _, idx = torch.topk(se, k=filter_k, largest=False)
                sf = sf[idx]
                se = se[idx]
            support_feats[c] = sf
            support_ents[c] = se

    elapsed = time.perf_counter() - t0
    return torch.cat(all_probs, dim=0), {"time_sec": elapsed}


def lame_tta(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
    batch_size: int = 64,
    knn: int = 5,
    sigma: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> Tuple[torch.Tensor, Dict]:
    """LAME (Boudiaf et al., CVPR 2022): Laplacian Adjusted Maximum-Likelihood Estimation."""
    t0 = time.perf_counter()
    N = features.shape[0]
    all_probs = []

    for start in range(0, N, batch_size):
        x = features[start : start + batch_size]
        B = x.size(0)
        logits = logit_scale * (x @ text_weights.T)
        unary = F.softmax(logits, dim=-1)
        if B <= 1:
            all_probs.append(unary)
            continue

        # kNN affinity matrix on unit hypersphere (cosine similarity kernel)
        sim = x @ x.T
        k_eff = min(knn, B - 1)
        # Zero out diagonal for kNN selection
        sim_no_diag = sim.clone()
        sim_no_diag.fill_diagonal_(-1e9)
        vals, idx = torch.topk(sim_no_diag, k=k_eff, dim=-1)
        W = torch.zeros_like(sim)
        W.scatter_(1, idx, torch.exp((vals - 1.0) / max(sigma, 1e-6)))
        W = 0.5 * (W + W.T)
        # Normalize affinity scale to match unary energy (standard LAME scaling 1/k)
        W = W / float(k_eff)

        # CCCP solver: exact fixed-point update
        Y = unary.clone()
        log_u = unary.clamp_min(1e-12).log()
        for _ in range(max_iter):
            Y_new = F.softmax(log_u + W @ Y, dim=-1)
            if (Y_new - Y).abs().max().item() < tol:
                Y = Y_new
                break
            Y = Y_new
        all_probs.append(Y)

    elapsed = time.perf_counter() - t0
    return torch.cat(all_probs, dim=0), {"time_sec": elapsed}


def tda_tta(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
    batch_size: int = 64,
    pos_shot: int = 3,
    pos_alpha: float = 2.0,
    pos_beta: float = 5.0,
    neg_shot: int = 2,
    neg_alpha: float = 0.117,
    neg_beta: float = 1.0,
    neg_ent_lo: float = 0.2,
    neg_ent_hi: float = 0.5,
    neg_prob_thresh: float = 0.03,
    labels_for_diag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict]:
    """TDA (Karmanov et al., CVPR 2024): Training-Free Dynamic Adapter (Positive + Negative Cache)."""
    t0 = time.perf_counter()
    device = features.device
    N, D = features.shape
    C = text_weights.shape[0]
    log_c = math.log(C)

    # Positive cache: dict[class_id] -> list of (feat, entropy, true_label_opt)
    pos_cache: Dict[int, list] = {}
    # Negative cache: dict[class_id] -> list of (feat, entropy, neg_mask)
    neg_cache: Dict[int, list] = {}

    all_probs = []
    # Adaptive negative probability threshold for large C (e.g. C=100 -> 0.03 is 3x uniform!)
    eff_neg_thresh = min(neg_prob_thresh, 0.5 / C)

    for start in range(0, N, batch_size):
        x = features[start : start + batch_size]
        clip_logits = logit_scale * (x @ text_weights.T)
        base_probs = F.softmax(clip_logits, dim=-1)
        ents = shannon_entropy(base_probs)
        norm_ents = ents / log_c
        preds = base_probs.argmax(dim=-1)

        # Build cache tensors if non-empty
        final_logits = clip_logits.clone()
        if len(pos_cache) > 0:
            pk_list, pv_list = [], []
            for c, items in pos_cache.items():
                for feat, _, _ in items:
                    pk_list.append(feat)
                    pv_list.append(c)
            pk = torch.stack(pk_list, dim=0)  # (M_p, D)
            pv = F.one_hot(torch.tensor(pv_list, device=device), num_classes=C).float()
            aff_p = torch.exp(-pos_beta * (1.0 - (x @ pk.T).clamp(-1.0, 1.0)))
            final_logits = final_logits + pos_alpha * (aff_p @ pv)

        if len(neg_cache) > 0:
            nk_list, nv_list = [], []
            for c, items in neg_cache.items():
                for feat, _, nmask in items:
                    nk_list.append(feat)
                    nv_list.append(nmask)
            nk = torch.stack(nk_list, dim=0)
            nv = torch.stack(nv_list, dim=0)
            aff_n = torch.exp(-neg_beta * (1.0 - (x @ nk.T).clamp(-1.0, 1.0)))
            # Normalize by total affinity to prevent O(C) logit explosion on large-class datasets (e.g., C=102)
            aff_n_norm = aff_n / aff_n.sum(dim=-1, keepdim=True).clamp_min(1.0)
            final_logits = final_logits - neg_alpha * C * 0.05 * (aff_n_norm @ nv)

        all_probs.append(F.softmax(final_logits, dim=-1))

        # Update positive & negative caches with incoming batch
        for i in range(x.size(0)):
            c = int(preds[i].item())
            e = float(ents[i].item())
            ne = float(norm_ents[i].item())
            true_y = int(labels_for_diag[start + i].item()) if labels_for_diag is not None else -1

            # Update positive cache (lowest entropy top-K per class)
            bucket = pos_cache.setdefault(c, [])
            if len(bucket) < pos_shot:
                bucket.append((x[i].detach(), e, true_y))
            else:
                worst_idx = max(range(len(bucket)), key=lambda idx: bucket[idx][1])
                if e < bucket[worst_idx][1]:
                    bucket[worst_idx] = (x[i].detach(), e, true_y)

            # Update negative cache (moderate uncertainty samples)
            if neg_ent_lo < ne < neg_ent_hi:
                nmask = (base_probs[i] < eff_neg_thresh).float()
                if nmask.sum().item() > 0:
                    nbucket = neg_cache.setdefault(c, [])
                    if len(nbucket) < neg_shot:
                        nbucket.append((x[i].detach(), e, nmask.detach()))
                    else:
                        worst_idx = max(range(len(nbucket)), key=lambda idx: nbucket[idx][1])
                        if e < nbucket[worst_idx][1]:
                            nbucket[worst_idx] = (x[i].detach(), e, nmask.detach())

    # Compute cache purity diagnostic if labels given
    cache_purity = None
    cache_size = sum(len(v) for v in pos_cache.values())
    if labels_for_diag is not None and cache_size > 0:
        correct = sum(1 for c, items in pos_cache.items() for (_, _, ty) in items if ty == c)
        cache_purity = 100.0 * correct / cache_size

    elapsed = time.perf_counter() - t0
    return torch.cat(all_probs, dim=0), {
        "time_sec": elapsed,
        "pos_cache_size": cache_size,
        "pos_cache_purity": cache_purity,
    }


def sinkhorn_knopp_unbalanced(
    logits: torch.Tensor,
    col_prior: torch.Tensor,
    eps: float = 0.05,
    rho: float = 1.0,
    n_iters: int = 5,
) -> torch.Tensor:
    """
    KL-Relaxed (Unbalanced) Entropic Optimal Transport via Sinkhorn-Knopp scaling.
    Solves:
        min_{Q >= 0, Q 1 = a} <Q, -logits/scale> + eps * KL(Q || 1_B 1_C^T) + lambda * KL(Q^T 1 || col_prior)
    where rho = lambda / (lambda + eps) in (0, 1].
    rho = 1.0 recovers exact balanced Sinkhorn OT; 0 < rho < 1 relaxes marginal constraint for imbalanced streams.
    Returns row-normalized assignment probabilities P = B * Q (each row sums to 1).
    """
    B, C = logits.shape
    # Stabilize exponentiation
    scaled = logits / max(eps, 1e-6)
    scaled = scaled - scaled.max(dim=-1, keepdim=True).values
    K = torch.exp(scaled).clamp_min(1e-30)

    a = torch.full((B,), 1.0 / B, device=logits.device, dtype=logits.dtype)
    b = col_prior.to(device=logits.device, dtype=logits.dtype)
    b = b / b.sum().clamp_min(1e-12)

    u = torch.ones(B, device=logits.device, dtype=logits.dtype)
    v = torch.ones(C, device=logits.device, dtype=logits.dtype)

    for _ in range(n_iters):
        Kv = (K @ v).clamp_min(1e-30)
        u = a / Kv
        Ktu = (K.T @ u).clamp_min(1e-30)
        if rho >= 0.9999:
            v = b / Ktu
        else:
            v = (b / Ktu).pow(rho)

    Q = (u.unsqueeze(1) * K) * v.unsqueeze(0)
    # Row-normalize to exact probability simplex
    P = Q / Q.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return P


def ot_tta(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
    batch_size: int = 64,
    ot_eps: float = 1.0,
    ot_iters: int = 5,
    rho: float = 1.0,
) -> Tuple[torch.Tensor, Dict]:
    """Pure Batch Entropic Optimal Transport TTA baseline (uniform marginal Sinkhorn)."""
    t0 = time.perf_counter()
    device = features.device
    N = features.shape[0]
    C = text_weights.shape[0]
    unif = torch.full((C,), 1.0 / C, device=device)

    all_probs = []
    for start in range(0, N, batch_size):
        x = features[start : start + batch_size]
        logits = logit_scale * (x @ text_weights.T)
        # Note: logits already scaled by logit_scale (~100), so ot_eps=1.0 corresponds to standard softmax temp=1
        probs = sinkhorn_knopp_unbalanced(logits, col_prior=unif, eps=ot_eps, rho=rho, n_iters=ot_iters)
        all_probs.append(probs)

    elapsed = time.perf_counter() - t0
    return torch.cat(all_probs, dim=0), {"time_sec": elapsed}


def ot_mdca_tta(
    features: torch.Tensor,
    text_weights: torch.Tensor,
    logit_scale: float = 100.0,
    batch_size: int = 64,
    # Module 1: Queue-Buffered Uncertainty-Adaptive Semi-Unbalanced OT (Kantorovich Dual Fixed-Point)
    use_ot: bool = True,
    ot_eps: float = 1.0,
    ot_lambda: float = 6.0,
    ot_tau_u: float = 0.22,
    ot_iters: int = 18,
    prior_gamma: float = 0.18,
    prior_ema: float = 0.90,
    # Module 2: OT-Purified Confidence-Weighted Dual Cache + Visual Prototype Anchor
    use_pos_cache: bool = True,
    use_neg_cache: bool = True,
    pos_shot: int = 8,
    pos_alpha: float = 6.5,
    pos_beta: float = 5.5,
    proto_weight: float = 0.45,
    neg_shot: int = 2,
    neg_alpha: float = 0.8,
    neg_beta: float = 2.0,
    neg_ent_lo: float = 0.20,
    neg_ent_hi: float = 0.65,
    # Module 3: Cache-Anchored Hyperspherical Logit Diffusion & Uncertainty-Aware Calibration
    use_manifold: bool = True,
    knn: int = 8,
    diff_eta: float = 0.28,
    diff_temp: float = 0.08,
    use_calibration: bool = True,
    labels_for_diag: Optional[torch.Tensor] = None,
    # Compatibility alias for sweeps (maps rho in [0, 1] -> ot_lambda = 3.5 * rho / (1 - 0.8*rho))
    ot_rho: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict]:
    """
    Ours (OT-MDCA): Optimal-Transport & Manifold-Diffused Dual-Cache Adaptation.
    Three principled, mutually reinforcing modules operating in CLIP's calibrated logit space:
      1. Queue-Buffered Uncertainty-Adaptive Unbalanced Sinkhorn OT (Kantorovich Dual Bias):
         - Buffers recent causal unlabeled logits (size L >= 8C) so OT remains valid when C > B.
         - Modulates KL-relaxation rho_t by batch uncertainty u_bar_t, preventing distortion on
           clean imbalanced domains while delivering full debiasing under severe corruptions.
         - Extracts zero-centered Kantorovich dual bias delta_c = eps * log(v_c) - mean,
           preserving CLIP's native calibrated logit temperature.
      2. OT-Purified Confidence-Weighted Positive/Negative Dual Cache & Visual Prototypes:
         - Populates caches using OT-debiased & diffused predictions (preventing cache poisoning).
         - Blends text prototypes with OT-purified visual class centroids + local kernel votes
           and bounded negative exclusion masks.
      3. Cache-Anchored Hyperspherical Logit Diffusion:
         - Builds a joint k-NN cosine affinity graph over current batch + positive cache anchors
           and performs logit-space Laplacian smoothing (preserving sharpness & low ECE).
    """
    t0 = time.perf_counter()
    device = features.device
    N, D = features.shape
    C = text_weights.shape[0]
    log_c = math.log(C)

    unif_prior = torch.full((C,), 1.0 / C, device=device)
    running_marginal = unif_prior.clone()

    # Causal sliding FIFO logit queue so Sinkhorn always has enough samples even when C > B
    queue_cap = max(batch_size * 4, min(1024, 8 * C))
    logit_queue = None

    # Positive cache: class -> list of (feat, entropy, reliability_weight, true_y)
    pos_cache: Dict[int, list] = {}
    # Negative cache: class -> list of (feat, entropy, neg_mask)
    neg_cache: Dict[int, list] = {}

    all_probs = []
    batch_accs_trace = []
    eff_neg_thresh = min(0.03, 0.45 / C)

    for start in range(0, N, batch_size):
        x = features[start : start + batch_size]
        B = x.size(0)

        # Step 1: Raw CLIP zero-shot logits & uncertainty
        clip_logits = logit_scale * (x @ text_weights.T)
        raw_probs = F.softmax(clip_logits, dim=-1)
        raw_norm_ent = shannon_entropy(raw_probs) / log_c  # (B,) in [0, 1]
        mean_u = float(raw_norm_ent.mean().item())

        # Step 2: OT-Purified Dual Cache + Visual Prototype Evidence
        fused_logits = clip_logits.clone()
        pk_tensor = None
        pk_logits_anchor = None

        if use_pos_cache and len(pos_cache) > 0:
            # Modality-Decoupled Visual Memory (avoids CLIP's image-text modality gap when C > B!):
            # Combine (a) local key-value Gaussian kernel vote and (b) confidence-weighted visual centroid kernel
            pk_list, pc_list, pw_list = [], [], []
            mu_list, mu_cls, mu_fill = [], [], []
            for c, items in pos_cache.items():
                feats_c = torch.stack([it[0] for it in items], dim=0)
                ws_c = torch.tensor([it[2] for it in items], device=device, dtype=x.dtype).unsqueeze(1)
                vis_mu = F.normalize((feats_c * ws_c).sum(dim=0, keepdim=True), dim=-1).squeeze(0)
                mu_list.append(vis_mu)
                mu_cls.append(c)
                mu_fill.append(min(1.0, len(items) / float(max(pos_shot, 1))))
                for feat, ent, w, _ in items:
                    pk_list.append(feat)
                    pc_list.append(c)
                    pw_list.append(w)

            # 2a. Local key-value kernel vote (bounded in [0, 1] per sample, modality-decoupled!)
            pk_tensor = torch.stack(pk_list, dim=0)  # (M_p, D)
            pw = torch.tensor(pw_list, device=device, dtype=x.dtype)
            pv_onehot = F.one_hot(torch.tensor(pc_list, device=device), num_classes=C).float()
            sim_p = (x @ pk_tensor.T).clamp(-1.0, 1.0)
            aff_p = torch.exp(-pos_beta * (1.0 - sim_p)) * pw.unsqueeze(0)
            pos_vote = (aff_p @ pv_onehot) / aff_p.sum(dim=-1, keepdim=True).clamp_min(1.0)

            # 2b. Modality-decoupled visual centroid similarity kernel (bounded in [0, 1], never mixes spaces!)
            mu_mat = torch.stack(mu_list, dim=0)  # (C_act, D)
            mu_onehot = F.one_hot(torch.tensor(mu_cls, device=device), num_classes=C).float()
            mu_w = torch.tensor(mu_fill, device=device, dtype=x.dtype).unsqueeze(0)
            sim_mu = (x @ mu_mat.T).clamp(-1.0, 1.0)
            aff_mu = torch.exp(-(pos_beta * 1.5) * (1.0 - sim_mu)) * mu_w
            proto_vote = (aff_mu @ mu_onehot) / aff_mu.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            vis_vote = (1.0 - proto_weight) * pos_vote + proto_weight * proto_vote
            vis_vote = vis_vote - vis_vote.mean(dim=-1, keepdim=True)

            # Uncertainty-aware gating: uncertain samples lean more on visual memory; confident keep native scale
            gate = (0.45 + 0.55 * raw_norm_ent).unsqueeze(-1) if use_calibration else 1.0
            fused_logits = clip_logits + gate * pos_alpha * vis_vote

            # Anchor logits for cache nodes in the joint manifold graph (same text-logit space!)
            pk_logits_anchor = logit_scale * (pk_tensor @ text_weights.T)

        if use_neg_cache and len(neg_cache) > 0:
            nk_list, nv_list = [], []
            for c, items in neg_cache.items():
                for feat, _, nmask in items:
                    nk_list.append(feat)
                    nv_list.append(nmask)
            nk = torch.stack(nk_list, dim=0)
            nv = torch.stack(nv_list, dim=0)
            sim_n = (x @ nk.T).clamp(-1.0, 1.0)
            aff_n = torch.exp(-neg_beta * (1.0 - sim_n))
            neg_pen = (aff_n @ nv) / aff_n.sum(dim=-1, keepdim=True).clamp_min(1.0)
            neg_pen = neg_pen - neg_pen.mean(dim=-1, keepdim=True)
            gate_n = raw_norm_ent.unsqueeze(-1) if use_calibration else 1.0
            fused_logits = fused_logits - gate_n * neg_alpha * neg_pen

        # Step 3: Queue-Buffered Uncertainty-Adaptive Semi-Unbalanced OT (Exact KKT Dual Fixed-Point)
        if use_ot and B > 1:
            # Update causal sliding logit queue (FIFO)
            if logit_queue is None:
                logit_queue = fused_logits.detach()
            else:
                logit_queue = torch.cat([logit_queue, fused_logits.detach()], dim=0)
                if logit_queue.size(0) > queue_cap:
                    logit_queue = logit_queue[-queue_cap:]

            # Effective marginal penalty lambda_c:
            # If ot_rho is passed (from sensitivity/stress sweeps), map rho in [0,1] -> lambda_c smoothly
            if ot_rho is not None:
                lam_base = 0.0 if ot_rho <= 1e-6 else (12.0 if ot_rho >= 0.999 else ot_eps * ot_rho / max(1.0 - ot_rho, 0.08))
            else:
                lam_base = ot_lambda

            # Uncertainty-adaptive modulation:
            # Clean/confident imbalanced domains (low mean_u) get mild lambda_c (preserving natural imbalance);
            # Severely corrupted/collapsed domains (high mean_u) get full debiasing strength!
            if use_calibration:
                u_factor = min(1.0, max(0.08, (mean_u / max(ot_tau_u, 1e-4)) ** 1.5))
                lam_eff = lam_base * u_factor
            else:
                lam_eff = lam_base

            # Target marginal blends uniform anchor with EMA of observed confident marginals
            col_prior = (1.0 - prior_gamma) * unif_prior + prior_gamma * running_marginal
            b_vec = col_prior / col_prior.sum().clamp_min(1e-12)

            # Exact damped fixed-point solver for Semi-Unbalanced OT KKT condition:
            #   beta_c^* = lam_eff * log((b_c + delta_0) / (q_c(beta^*) + delta_0)), zero-centered
            # Guaranteed strictly bounded & convergent with step omega = eps / (eps + lam_eff)!
            Q_logits = logit_queue
            L = Q_logits.size(0)
            delta_0 = 0.15 / float(C)
            omega = ot_eps / (ot_eps + lam_eff + 1e-6)
            beta = torch.zeros(C, device=device, dtype=x.dtype)
            if lam_eff > 1e-6:
                for _ in range(ot_iters):
                    q_probs = F.softmax((Q_logits + beta.unsqueeze(0)) / max(ot_eps, 1e-6), dim=-1)
                    q_marg = q_probs.mean(dim=0)
                    target_beta = lam_eff * torch.log((b_vec + delta_0) / (q_marg + delta_0))
                    target_beta = target_beta - target_beta.mean()
                    beta = (1.0 - omega) * beta + omega * target_beta

            dual_bias = beta
            warmup = min(1.0, L / float(max(C, 1)))
            ot_logits = fused_logits + warmup * dual_bias.unsqueeze(0)

            # Update running marginal EMA from confident OT-debiased predictions
            probs_ot_tmp = F.softmax(ot_logits, dim=-1)
            ot_u_tmp = shannon_entropy(probs_ot_tmp) / log_c
            conf_mask = ot_u_tmp < 0.75
            if conf_mask.any():
                batch_marg = probs_ot_tmp[conf_mask].mean(dim=0)
                running_marginal = prior_ema * running_marginal + (1.0 - prior_ema) * batch_marg
        else:
            ot_logits = fused_logits
            dual_bias = torch.zeros(C, device=device, dtype=x.dtype)

        # Step 4: Cache-Anchored Hyperspherical Logit Diffusion (Preserves Sharpness & Calibration!)
        if use_manifold and B > 1:
            if pk_tensor is not None:
                nodes = torch.cat([x, pk_tensor], dim=0)
                anchor_logits = pk_logits_anchor + (dual_bias.unsqueeze(0) if use_ot else 0.0)
                node_logits = torch.cat([ot_logits, anchor_logits], dim=0)
            else:
                nodes = x
                node_logits = ot_logits

            sim_g = x @ nodes.T
            eye_mask = torch.zeros_like(sim_g, dtype=torch.bool)
            eye_mask[:, :B] = torch.eye(B, device=device, dtype=torch.bool)
            sim_g = sim_g.masked_fill(eye_mask, -1e9)

            k_eff = min(knn, nodes.size(0) - 1)
            top_vals, top_idx = torch.topk(sim_g, k=k_eff, dim=-1)
            weights = F.softmax(top_vals / max(diff_temp, 1e-4), dim=-1)  # (B, k_eff)

            neigh_logits = (weights.unsqueeze(-1) * node_logits[top_idx]).sum(dim=1)
            # Adaptive diffusion weight in logit space
            if use_calibration:
                ot_u = (shannon_entropy(F.softmax(ot_logits, dim=-1)) / log_c).unsqueeze(-1)
                eta_eff = (diff_eta * (0.4 + 0.9 * ot_u)).clamp_max(0.45)
            else:
                eta_eff = diff_eta
            final_logits = (1.0 - eta_eff) * ot_logits + eta_eff * neigh_logits
        else:
            final_logits = ot_logits

        # Variance-Preserving Logit Calibration (parameter-free!):
        # Restores CLIP's native logit dispersion so neither cache/OT boosting (over-confidence)
        # nor manifold smoothing (under-confidence) degrades Expected Calibration Error (ECE).
        if use_calibration:
            raw_std = clip_logits.std(dim=-1, keepdim=True).clamp_min(1e-4)
            fin_std = final_logits.std(dim=-1, keepdim=True).clamp_min(1e-4)
            scale_vp = (raw_std / fin_std).clamp(0.5, 2.0)
            final_probs = F.softmax(final_logits * scale_vp, dim=-1)
        else:
            final_probs = F.softmax(final_logits, dim=-1)

        all_probs.append(final_probs)

        if labels_for_diag is not None:
            y_b = labels_for_diag[start : start + B]
            batch_accs_trace.append(float((final_probs.argmax(dim=-1) == y_b).float().mean().item() * 100.0))

        # Step 5: OT-Purified Dual Cache Update
        upd_ents = shannon_entropy(final_probs)
        upd_norm_ents = upd_ents / log_c
        upd_preds = final_probs.argmax(dim=-1)

        for i in range(B):
            c = int(upd_preds[i].item())
            e = float(upd_ents[i].item())
            ne = float(upd_norm_ents[i].item())
            w = max(0.1, 1.0 - ne)
            true_y = int(labels_for_diag[start + i].item()) if labels_for_diag is not None else -1

            if use_pos_cache:
                bucket = pos_cache.setdefault(c, [])
                if len(bucket) < pos_shot:
                    bucket.append((x[i].detach(), e, w, true_y))
                else:
                    worst_idx = max(range(len(bucket)), key=lambda idx: bucket[idx][1])
                    if e < bucket[worst_idx][1]:
                        bucket[worst_idx] = (x[i].detach(), e, w, true_y)

            if use_neg_cache and (neg_ent_lo < ne < neg_ent_hi):
                nmask = (final_probs[i] < eff_neg_thresh).float()
                if nmask.sum().item() > 0:
                    nbucket = neg_cache.setdefault(c, [])
                    if len(nbucket) < neg_shot:
                        nbucket.append((x[i].detach(), e, nmask.detach()))
                    else:
                        worst_idx = max(range(len(nbucket)), key=lambda idx: nbucket[idx][1])
                        if e < nbucket[worst_idx][1]:
                            nbucket[worst_idx] = (x[i].detach(), e, nmask.detach())

    cache_purity = None
    cache_size = sum(len(v) for v in pos_cache.values())
    if labels_for_diag is not None and cache_size > 0:
        correct = sum(1 for c, items in pos_cache.items() for (_, _, _, ty) in items if ty == c)
        cache_purity = 100.0 * correct / cache_size

    elapsed = time.perf_counter() - t0
    return torch.cat(all_probs, dim=0), {
        "time_sec": elapsed,
        "pos_cache_size": cache_size,
        "pos_cache_purity": cache_purity,
        "batch_accs_trace": batch_accs_trace,
    }
