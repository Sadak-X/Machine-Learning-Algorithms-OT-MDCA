import json
import math
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from sklearn.manifold import TSNE
import torch

# Crisp Chinese academic typography with genuine Bold weight on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stixsans"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["xtick.labelsize"] = 11.5
plt.rcParams["ytick.labelsize"] = 11.5
plt.rcParams["legend.framealpha"] = 0.94

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")
FEAT_DIR = os.path.join(BASE_DIR, "features", "vit_b16")
FIG_DIR = os.path.join(BASE_DIR, "assets")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

PALETTE = {
    "Zero-Shot CLIP": "#7F8C8D",
    "TENT": "#8E44AD",
    "TPT": "#D35400",
    "T3A": "#16A085",
    "LAME": "#2980B9",
    "TDA": "#E67E22",
    "OT-TTA": "#27AE60",
    "OT-MDCA (Ours)": "#C0392B",
}

CORR_ZH = {
    "gaussian_noise": "高斯噪声",
    "shot_noise": "散粒噪声",
    "impulse_noise": "脉冲噪声",
    "defocus_blur": "失焦模糊",
    "glass_blur": "毛玻璃模糊",
    "motion_blur": "运动模糊",
    "zoom_blur": "变焦模糊",
    "snow": "积雪",
    "frost": "冰霜",
    "fog": "雾霾",
    "brightness": "过曝亮度",
    "contrast": "低对比度",
    "elastic_transform": "弹性形变",
    "pixelate": "像素化",
    "jpeg_compression": "JPEG压缩",
}


def load_json(name):
    p = os.path.join(RES_DIR, name)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig_jpg(fig, stem, max_w=2000):
    """Save figure as crisp high-res RGB JPEG (fast Overleaf compile, zero alpha overhead)."""
    tmp_png = os.path.join(CACHE_DIR, f"{stem}_tmp.png")
    out_jpg = os.path.join(FIG_DIR, f"{stem}.jpg")
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    im = Image.open(tmp_png).convert("RGB")
    w, h = im.size
    if w > max_w:
        im = im.resize((max_w, int(round(h * max_w / w))), Image.LANCZOS)
    im.save(out_jpg, "JPEG", quality=94, optimize=True, subsampling=0)
    print(f"[Plot] Saved {out_jpg} ({im.size[0]}x{im.size[1]}, {os.path.getsize(out_jpg)/1024:.0f} KB)")


def plot_fig2_diagnosis(diag, main_b16):
    candidates = [k for k in ["c10c_contrast", "c10c_gaussian_noise", "c10c_fog", "eurosat"] if k in diag]
    target = max(candidates, key=lambda k: diag[k]["methods"]["Zero-Shot CLIP"]["pred_kl_uniform"])
    d = diag[target]
    C = d["num_classes"]
    x = np.arange(C)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # (a) Class Prediction Distribution Collapse vs Debiasing
    ax = axes[0]
    w = 0.26
    total = sum(d["true_counts"])
    zs_pct = np.array(d["methods"]["Zero-Shot CLIP"]["pred_counts"]) / total * 100.0
    tda_pct = np.array(d["methods"]["TDA"]["pred_counts"]) / total * 100.0
    ours_pct = np.array(d["methods"]["OT-MDCA (Ours)"]["pred_counts"]) / total * 100.0

    ax.axhline(100.0 / C, color="#2C3E50", linestyle="--", linewidth=1.5, label="理想均匀分布 (10.0%)")
    ax.bar(x - w, zs_pct, width=w, color=PALETTE["Zero-Shot CLIP"], alpha=0.90,
           label=f"Zero-Shot CLIP (KL={d['methods']['Zero-Shot CLIP']['pred_kl_uniform']:.3f})")
    ax.bar(x, tda_pct, width=w, color=PALETTE["TDA"], alpha=0.90,
           label=f"TDA (KL={d['methods']['TDA']['pred_kl_uniform']:.3f})")
    ax.bar(x + w, ours_pct, width=w, color=PALETTE["OT-MDCA (Ours)"], alpha=0.94,
           label=f"OT-MDCA (KL={d['methods']['OT-MDCA (Ours)']['pred_kl_uniform']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{i}" for i in range(C)], fontsize=11.5)
    ax.tick_params(axis="y", labelsize=11.5)
    ax.set_ylim(0, max(zs_pct.max(), tda_pct.max()) * 1.12)
    ax.set_ylabel("预测样本占比 (%)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("类别索引", fontsize=12.5, fontweight="bold")
    t_title = target.replace("c10c_", "CIFAR-10-C ").replace("_", " ").upper()
    ax.set_title(f"(a) {t_title} 强偏移下预测分布坍缩诊断", fontsize=13.0, fontweight="bold", pad=8)
    ax.legend(fontsize=10.2, frameon=True, loc="upper right", borderpad=0.45)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (b) Collapse KL-to-Uniform Reduction across 8 hardest CIFAR-10-C corruptions
    ax2 = axes[1]
    corrs = list(main_b16["cifar10_c"].keys())
    corrs_sorted = sorted(corrs, key=lambda c: main_b16["cifar10_c"][c]["Zero-Shot CLIP"]["pred_kl_uniform"], reverse=True)[:8]
    zs_kls = [main_b16["cifar10_c"][c]["Zero-Shot CLIP"]["pred_kl_uniform"] for c in corrs_sorted]
    tda_kls = [main_b16["cifar10_c"][c]["TDA"]["pred_kl_uniform"] for c in corrs_sorted]
    ours_kls = [main_b16["cifar10_c"][c]["OT-MDCA (Ours)"]["pred_kl_uniform"] for c in corrs_sorted]
    y_pos = np.arange(len(corrs_sorted))
    h = 0.27
    ax2.barh(y_pos - h, zs_kls, height=h, color=PALETTE["Zero-Shot CLIP"], alpha=0.90,
             label=f"Zero-Shot CLIP (均值 {main_b16['cifar10_c_avg']['Zero-Shot CLIP']['pred_kl_uniform']:.3f})")
    ax2.barh(y_pos, tda_kls, height=h, color=PALETTE["TDA"], alpha=0.90,
             label=f"TDA (均值 {main_b16['cifar10_c_avg']['TDA']['pred_kl_uniform']:.3f})")
    ax2.barh(y_pos + h, ours_kls, height=h, color=PALETTE["OT-MDCA (Ours)"], alpha=0.94,
             label=f"OT-MDCA (均值 {main_b16['cifar10_c_avg']['OT-MDCA (Ours)']['pred_kl_uniform']:.3f})")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([CORR_ZH.get(c, c) for c in corrs_sorted], fontsize=11.5)
    ax2.tick_params(axis="x", labelsize=11.5)
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel(r"预测分布偏斜度 $\mathrm{KL}(\hat{q}\|\mathcal{U})\downarrow$（越低越均衡）", fontsize=12.2, fontweight="bold")
    ax2.set_title("(b) 严重退化工况下类别坍缩程度定量对比", fontsize=13.0, fontweight="bold", pad=8)
    ax2.legend(fontsize=10.2, loc="upper right", frameon=True, borderpad=0.45)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout(w_pad=1.6)
    save_fig_jpg(fig, "fig2_diagnosis_collapse")


def plot_fig3_radar(main_b16, grad_b16):
    corrs = list(CORR_ZH.keys())
    labels = [CORR_ZH[c] for c in corrs]
    angles = np.linspace(0, 2 * np.pi, len(corrs), endpoint=False).tolist()
    angles += angles[:1]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.0), subplot_kw=dict(polar=True))
    plot_methods = ["Zero-Shot CLIP", "TENT", "LAME", "TDA", "OT-TTA", "OT-MDCA (Ours)"]

    for ax, (key, title) in zip(axes, [("cifar10_c", "CIFAR-10-C (Severity 5)"), ("cifar100_c", "CIFAR-100-C (Severity 5)")]):
        for m in plot_methods:
            vals = []
            for c in corrs:
                if m == "TENT":
                    if grad_b16 and c in grad_b16.get("tent", {}).get(key, {}):
                        vals.append(grad_b16["tent"][key][c]["acc"])
                    else:
                        vals = None
                        break
                else:
                    vals.append(main_b16[key][c][m]["acc"])
            if vals is None:
                continue
            vals += vals[:1]
            lw = 2.8 if m == "OT-MDCA (Ours)" else 1.7
            ls = "-" if m in ["OT-MDCA (Ours)", "TDA", "Zero-Shot CLIP"] else "--"
            ax.plot(angles, vals, linewidth=lw, linestyle=ls, color=PALETTE[m], label=m)
            if m == "OT-MDCA (Ours)":
                ax.fill(angles, vals, color=PALETTE[m], alpha=0.11)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=11.5, fontweight="bold")
        ax.tick_params(axis="x", pad=17)
        ax.set_rlabel_position(36)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.set_title(title, fontsize=14.2, fontweight="bold", pad=28)
        ax.grid(True, linestyle=":", alpha=0.6)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=6, fontsize=11.4,
               frameon=True, columnspacing=1.1, handlelength=2.0, bbox_to_anchor=(0.5, -0.02))
    plt.subplots_adjust(left=0.06, right=0.94, top=0.87, bottom=0.12, wspace=0.42)
    save_fig_jpg(fig, "fig3_corruption_radar")


def plot_fig4_online_traces(diag):
    targets = [
        ("c10c_gaussian_noise", "CIFAR-10-C 高斯噪声 (Sev-5)"),
        ("c10c_fog", "CIFAR-10-C 雾霾退化 (Sev-5)"),
        ("eurosat", "EuroSAT 卫星遥感跨域"),
    ]
    targets = [(k, t) for k, t in targets if k in diag]
    fig, axes = plt.subplots(1, len(targets), figsize=(11.6, 4.3))
    if len(targets) == 1:
        axes = [axes]

    k_fmt = FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v/1000)}k")
    for idx, (ax, (k, title)) in enumerate(zip(axes, targets)):
        for m in ["Zero-Shot CLIP", "LAME", "TDA", "OT-TTA", "OT-MDCA (Ours)"]:
            trace = diag[k]["methods"][m]["cum_acc_trace"]
            xs = np.arange(1, len(trace) + 1) * 64
            lw = 2.6 if m == "OT-MDCA (Ours)" else 1.7
            ls = "-" if m in ["OT-MDCA (Ours)", "TDA", "Zero-Shot CLIP"] else "--"
            ax.plot(xs, trace, label=m, color=PALETTE[m], linewidth=lw, linestyle=ls)
        ax.set_title(title, fontsize=13.2, fontweight="bold", pad=8)
        ax.set_xlabel("已处理无标注样本数", fontsize=12.2, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("累计在线准确率 (%)", fontsize=12.2, fontweight="bold")
        ax.xaxis.set_major_locator(MultipleLocator(2000))
        ax.xaxis.set_major_formatter(k_fmt)
        ax.tick_params(axis="both", labelsize=11.5)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=5, fontsize=11.6,
               frameon=True, columnspacing=1.3, handlelength=2.2, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.2)
    save_fig_jpg(fig, "fig4_online_adaptation")


def plot_fig5_reliability(diag):
    key = "c10c_gaussian_noise" if "c10c_gaussian_noise" in diag else list(diag.keys())[0]
    d = diag[key]["methods"]
    show_methods = ["Zero-Shot CLIP", "TDA", "OT-TTA", "OT-MDCA (Ours)"]

    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.8), sharey=True)
    for ax, m in zip(axes, show_methods):
        rel = d[m]["reliability"]
        edges = np.array(rel["bin_edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        accs = np.array(rel["bin_accs"])
        confs = np.array(rel["bin_confs"])
        counts = np.array(rel["bin_counts"])
        mask = counts > 0

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="完美校准")
        ax.bar(centers[mask], accs[mask], width=width * 0.85, color=PALETTE[m], alpha=0.80,
               edgecolor="#2C3E50", linewidth=0.7, label="实测准确率")
        gap = confs[mask] - accs[mask]
        ax.bar(centers[mask], np.abs(gap), bottom=np.minimum(accs[mask], confs[mask]),
               width=width * 0.85, color="#E74C3C", alpha=0.25, hatch="//",
               edgecolor="#C0392B", linewidth=0.5, label="校准偏差")

        ax.set_title(f"{m}\nAcc={d[m]['acc']:.2f}% | ECE={d[m]['ece']:.2f}%",
                     fontsize=11.8, fontweight="bold", pad=8)
        ax.set_xlabel("预测置信度", fontsize=12.0, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=11.0)
        ax.tick_params(axis="y", labelsize=11.0)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].set_ylabel("分箱实际准确率", fontsize=12.2, fontweight="bold")
    axes[0].legend(fontsize=10.2, loc="upper left", frameon=True, borderpad=0.35, handlelength=1.5)
    plt.tight_layout(w_pad=0.9)
    save_fig_jpg(fig, "fig5_calibration_reliability")


def plot_fig6_imbalanced(stress):
    ifs = [1, 5, 10, 20, 50]
    x = np.arange(len(ifs))
    methods = [
        ("Zero-Shot CLIP", "#7F8C8D", "o", "--"),
        ("TDA", "#E67E22", "s", "-."),
        ("Balanced OT-TTA", "#27AE60", "^", ":"),
        ("Ours (Rigid OT)", "#2980B9", "D", "--"),
        ("Ours (Unbalanced OT)", "#C0392B", "*", "-"),
    ]
    names_zh = {
        "Zero-Shot CLIP": "Zero-Shot CLIP",
        "TDA": "TDA (CVPR 2024)",
        "Balanced OT-TTA": r"刚性平衡 OT-TTA ($\rho=1.0$)",
        "Ours (Rigid OT)": r"OT-MDCA 刚性变体 ($\rho=1.0,\gamma=0$)",
        "Ours (Unbalanced OT)": "OT-MDCA 完整版 (KL松弛非平衡OT)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, metric, ylabel, title in [
        (axes[0], "acc", "Top-1 准确率 (%)", "(a) 不同不平衡度下 Top-1 准确率对比"),
        (axes[1], "macro_f1", "宏平均 F1 分数 (%)", "(b) 不同不平衡度下 Macro-F1 对比"),
    ]:
        for m, col, mk, ls in methods:
            ys = [stress[str(iff)][m][metric] for iff in ifs]
            lw = 2.8 if m == "Ours (Unbalanced OT)" else 1.8
            ms = 11 if m == "Ours (Unbalanced OT)" else 7
            ax.plot(x, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=names_zh[m])
        ax.set_xticks(x)
        ax.set_xticklabels([f"IF={iff}" for iff in ifs], fontsize=11.5)
        ax.tick_params(axis="y", labelsize=11.5)
        ax.set_xlabel("测试流长尾不平衡因子 (IF)", fontsize=12.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12.5, fontweight="bold")
        ax.set_title(title, fontsize=13.2, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.55)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, fontsize=10.8,
               frameon=True, columnspacing=1.2, handlelength=2.2, bbox_to_anchor=(0.5, -0.10))
    plt.tight_layout(rect=[0, 0.10, 1, 1], w_pad=1.6)
    save_fig_jpg(fig, "fig6_imbalanced_stress")


def plot_fig7_sensitivity(sens):
    # Embedded at 0.74\textwidth in LaTeX -> compact figsize + large bold fonts!
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.6))

    # (a) Positive Cache Shot Kp
    ax = axes[0, 0]
    ks = [int(k) for k in sens["pos_shot"].keys()]
    accs = [sens["pos_shot"][str(k)]["acc"] for k in ks]
    eces = [sens["pos_shot"][str(k)]["ece"] for k in ks]
    l1 = ax.plot(ks, accs, "o-", color="#C0392B", linewidth=2.4, markersize=7, label="Top-1 准确率 (%)")
    ax.set_xlabel(r"正缓存每类容量 $K_p$", fontsize=12.2, fontweight="bold")
    ax.set_ylabel("Top-1 准确率 (%)", color="#C0392B", fontsize=12.0, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.2)
    ax.tick_params(axis="y", colors="#C0392B")
    ax2 = ax.twinx()
    l2 = ax2.plot(ks, eces, "s--", color="#2980B9", linewidth=2.1, markersize=6.5, label=r"校准误差 ECE (%) $\downarrow$")
    ax2.set_ylabel(r"ECE (%) $\downarrow$", color="#2980B9", fontsize=12.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=11.2, colors="#2980B9")
    ax.set_ylim(48.90, 49.22)
    ax.set_title(r"(a) 正缓存容量 $K_p$ 敏感性分析", fontsize=13.2, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.46, 0.98), fontsize=10.2, frameon=True)

    # (b) Unbalanced OT relaxation rho (Balanced vs Imbalanced IF=20)
    ax = axes[0, 1]
    rhos = [float(r) for r in sens["ot_rho_bal"].keys()]
    acc_bal = [sens["ot_rho_bal"][str(r)]["acc"] for r in rhos]
    acc_imb = [sens["ot_rho_imbal20"][str(r)]["acc"] for r in rhos]
    ax.plot(rhos, acc_bal, "o-", color="#27AE60", linewidth=2.4, markersize=7, label="均衡测试流 (IF=1)")
    ax.plot(rhos, acc_imb, "D--", color="#E67E22", linewidth=2.4, markersize=6.5, label="强长尾流 (IF=20)")
    ax.axvline(0.75, color="#C0392B", linestyle=":", linewidth=1.8, label=r"默认选值 $\rho=0.75$")
    ax.set_xlabel(r"OT 边缘松弛指数 $\rho = \lambda_c / (\lambda_c + \varepsilon)$", fontsize=12.0, fontweight="bold")
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=12.0, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.2)
    ax.set_ylim(39.5, 52.0)
    ax.set_title(r"(b) 非平衡 OT 松弛指数 $\rho$ 权衡分析", fontsize=13.2, fontweight="bold", pad=8)
    ax.legend(fontsize=10.2, loc="lower right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    # (c) Manifold diffusion eta
    ax = axes[1, 0]
    etas = [float(e) for e in sens["diff_eta"].keys()]
    acc_eta = [sens["diff_eta"][str(e)]["acc"] for e in etas]
    ece_eta = [sens["diff_eta"][str(e)]["ece"] for e in etas]
    l1 = ax.plot(etas, acc_eta, "o-", color="#C0392B", linewidth=2.4, markersize=7, label="Top-1 准确率 (%)")
    ax.set_xlabel(r"流形扩散强度 $\eta$", fontsize=12.2, fontweight="bold")
    ax.set_ylabel("Top-1 准确率 (%)", color="#C0392B", fontsize=12.0, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.2)
    ax.tick_params(axis="y", colors="#C0392B")
    ax2 = ax.twinx()
    l2 = ax2.plot(etas, ece_eta, "s--", color="#8E44AD", linewidth=2.1, markersize=6.5, label=r"ECE (%) $\downarrow$")
    ax2.set_ylabel(r"ECE (%) $\downarrow$", color="#8E44AD", fontsize=12.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=11.2, colors="#8E44AD")
    ax.set_title(r"(c) 超球面流形扩散系数 $\eta$ 敏感性", fontsize=13.2, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=10.4, frameon=True)

    # (d) Batch Size B robustness
    ax = axes[1, 1]
    bss = [int(b) for b in sens["batch_size"].keys()]
    acc_bs = [sens["batch_size"][str(b)]["acc"] for b in bss]
    ece_bs = [sens["batch_size"][str(b)]["ece"] for b in bss]
    x_bs = np.arange(len(bss))
    l1 = ax.plot(x_bs, acc_bs, "o-", color="#C0392B", linewidth=2.4, markersize=7, label="Top-1 准确率 (%)")
    ax.set_xticks(x_bs)
    ax.set_xticklabels([str(b) for b in bss], fontsize=11.2)
    ax.set_xlabel(r"测试流批次大小 $B$", fontsize=12.2, fontweight="bold")
    ax.set_ylabel("Top-1 准确率 (%)", color="#C0392B", fontsize=12.0, fontweight="bold")
    ax.tick_params(axis="y", labelsize=11.2, colors="#C0392B")
    ax2 = ax.twinx()
    l2 = ax2.plot(x_bs, ece_bs, "s--", color="#16A085", linewidth=2.1, markersize=6.5, label=r"ECE (%) $\downarrow$")
    ax2.set_ylabel(r"ECE (%) $\downarrow$", color="#16A085", fontsize=12.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=11.2, colors="#16A085")
    ax.set_title(r"(d) 在线测试批次大小 $B$ 稳健性", fontsize=13.2, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=10.4, frameon=True)

    plt.tight_layout(h_pad=1.6, w_pad=1.8)
    save_fig_jpg(fig, "fig7_sensitivity_ablation")


def plot_fig8_tsne_and_efficiency(main_b16, grad_b16):
    from tta_methods import zero_shot_clip, ot_mdca_tta
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0))

    # (a) t-SNE visualization on CIFAR-10-C fog showing Zero-Shot errors corrected by OT-MDCA
    ax = axes[0]
    p_path = os.path.join(FEAT_DIR, "cifar10_c_sev5", "fog.pt")
    pack = torch.load(p_path, map_location="cpu", weights_only=False)
    rng = np.random.default_rng(42)
    perm = torch.from_numpy(rng.permutation(len(pack["labels"]))).long()
    feats = pack["features"][perm].float()
    labels = pack["labels"][perm].long()
    tw = pack["text_weights"].float()
    scale = float(pack.get("logit_scale", 100.0))

    p_zs, _ = zero_shot_clip(feats, tw, scale)
    p_ours, _ = ot_mdca_tta(feats, tw, scale, batch_size=64)
    pred_zs = p_zs.argmax(dim=-1)
    pred_ours = p_ours.argmax(dim=-1)

    sub = 1200
    f_sub = feats[:sub].numpy()
    y_sub = labels[:sub].numpy()
    zs_ok = (pred_zs[:sub] == labels[:sub]).numpy()
    ours_ok = (pred_ours[:sub] == labels[:sub]).numpy()
    corrected = (~zs_ok) & ours_ok

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    emb = tsne.fit_transform(f_sub)

    cmap = plt.get_cmap("tab10")
    for c in range(10):
        m = (y_sub == c) & (~corrected)
        ax.scatter(emb[m, 0], emb[m, 1], s=18, color=cmap(c), alpha=0.45, edgecolors="none")
    ax.scatter(emb[corrected, 0], emb[corrected, 1], s=52, facecolors="none", edgecolors="#C0392B",
               linewidths=1.4, label=f"Zero-Shot 错分被 OT-MDCA 纠偏 ({corrected.sum()} 个)")
    ax.set_title("(a) CIFAR-10-C 雾霾流形 t-SNE 与纠偏分布", fontsize=12.8, fontweight="bold", pad=8)
    ax.set_xlabel("t-SNE 维度 1", fontsize=12.2, fontweight="bold")
    ax.set_ylabel("t-SNE 维度 2", fontsize=12.2, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11.2)
    ax.set_ylim(emb[:, 1].min() - 10, emb[:, 1].max() + 5)
    ax.legend(fontsize=10.4, loc="lower right", frameon=True, borderpad=0.4)
    ax.grid(True, linestyle=":", alpha=0.35)

    # (b) Accuracy vs Inference Latency (Cross-Domain Avg, log-x scale)
    ax2 = axes[1]
    eff = load_json("efficiency_profile_vit_b16.json")
    points = []
    if eff:
        for m, info in eff.items():
            points.append((m, info["time_sec"], info["acc"], info["peak_vram_mb"]))
    else:
        for m, info in main_b16["cross_domain_avg"].items():
            points.append((m, max(info["time_sec"], 0.01), info["acc"], 1200.0))

    offsets = {
        "Zero-Shot CLIP": (-108, 2),
        "T3A": (-100, -40),
        "LAME": (24, -28),
        "TDA": (-102, 16),
        "OT-TTA": (16, -8),
        "OT-MDCA (Ours)": (18, 6),
        "TENT": (16, -30),
        "TPT": (-48, 28),
    }
    for m, t_sec, acc, vram in points:
        sz = max(90, (vram / 18.0))
        col = PALETTE.get(m, "#34495E")
        mk = "*" if m == "OT-MDCA (Ours)" else "o"
        ax2.scatter([t_sec], [acc], s=sz * (2.2 if mk == "*" else 1.0), color=col, marker=mk, alpha=0.90,
                    edgecolors="#1A252F", linewidths=1.1, zorder=5)
        dx, dy = offsets.get(m, (10, 8))
        ax2.annotate(f"{m}\n({t_sec:.1f}s, {vram/1024:.2f}GB)", (t_sec, acc),
                     textcoords="offset points", xytext=(dx, dy),
                     fontsize=9.6, fontweight="bold" if m == "OT-MDCA (Ours)" else "normal",
                     color=col, linespacing=1.15,
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7))

    ax2.set_xscale("log")
    ax2.set_xlim(left=11, right=1400)
    ax2.set_ylim(57.5, 77.2)
    ax2.tick_params(axis="both", labelsize=11.2)
    ax2.set_xlabel("单数据集端到端耗时 / 秒（对数坐标，越左越快）", fontsize=12.0, fontweight="bold")
    ax2.set_ylabel("跨域 5 数据集平均准确率 (%)", fontsize=12.0, fontweight="bold")
    ax2.set_title("(b) 精度—推理速度—显存帕累托权衡（气泡∝显存）", fontsize=12.8, fontweight="bold", pad=8)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)

    plt.tight_layout(w_pad=1.6)
    save_fig_jpg(fig, "fig8_tsne_efficiency")


def main():
    main_b16 = load_json("main_results_vit_b16.json")
    grad_b16 = load_json("grad_baselines_vit_b16.json")
    diag = load_json("diagnostics_vit_b16.json")
    stress = load_json("imbalanced_stress_vit_b16.json")
    sens = load_json("sensitivity_vit_b16.json")

    # Note: fig1_architecture.jpg is generated separately by draw_pipeline_v4.py (preserved untouched).
    if diag and main_b16:
        plot_fig2_diagnosis(diag, main_b16)
        plot_fig4_online_traces(diag)
        plot_fig5_reliability(diag)
    if main_b16:
        plot_fig3_radar(main_b16, grad_b16)
        plot_fig8_tsne_and_efficiency(main_b16, grad_b16)
    if stress:
        plot_fig6_imbalanced(stress)
    if sens:
        plot_fig7_sensitivity(sens)
    print("[ALL NON-MAIN FIGURES GENERATED]")


if __name__ == "__main__":
    main()
