"""
OT-MDCA pipeline figure (v4) -- explanatory redesign.

Design principles
- Each module panel states: problem -> method -> mechanism sketch, so the figure is self-explanatory.
- Real data: CIFAR-10-C (Gaussian noise, sev.5) thumbnails and the measured prediction
  histograms / accuracy / ECE of Zero-shot CLIP vs. OT-MDCA from results/diagnostics_vit_b16.json.
- Coordinates are in inches (axes fills the figure), images placed by exact extent (no overflow).
- Built-in layout checker: text-vs-panel containment, text-text / text-image / text-chart overlaps.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stixsans"

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICON_DIR = os.path.join(BASE, "assets", "icons")
OUT_PNG = os.path.join(BASE, "cache", "fig1_architecture_v4_hq.png")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
OUT_JPG = os.path.join(BASE, "assets", "fig1_architecture.jpg")

W, H = 12.0, 5.75
DPI = 100
fig = plt.figure(figsize=(W, H), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

TEXTS, IMGS, OBST, PANELS, SUBS = [], [], [], {}, []
PY0, PY1, HDR = 0.62, 4.98, 4.58          # panel bottom / top / header-strip bottom

# ---------------------------------------------------------------- colours
C_IN, C_A, C_B, C_C, C_O = "#2E6DA4", "#C0790F", "#138D75", "#A93259", "#4A4FA3"
L_IN, L_A, L_B, L_C, L_O = "#EAF2FA", "#FDF3E3", "#E6F5F1", "#FBEAF0", "#ECEDF8"
RED, GREEN, GREY, LOOP = "#E0453A", "#27AE60", "#AEB8C4", "#7D3C98"
INK, INK2 = "#1C2833", "#4D5B69"


# ---------------------------------------------------------------- primitives
def rbox(x, y, w, h, fc, ec, lw=1.2, r=0.08, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def shadow(x, y, w, h, r, z):
    for dx, dy, a in [(0.022, -0.028, 0.07), (0.045, -0.055, 0.035)]:
        rbox(x + dx, y + dy, w, h, "#1B2631", "none", lw=0, r=r, z=z - 0.5, alpha=a)


def grad(patch, x, y, w, h, ctop, cbot, z):
    g = np.linspace(0, 1, 64).reshape(64, 1)
    cm = LinearSegmentedColormap.from_list("g", [cbot, ctop])
    im = ax.imshow(g, extent=[x, x + w, y, y + h], origin="lower", aspect="auto",
                   cmap=cm, zorder=z, interpolation="bicubic")
    im.set_clip_path(patch)


def gbox(x, y, w, h, ctop, cbot, ec, lw=1.2, r=0.08, z=3, sh=True, ls="-", sub=True):
    if sub:
        SUBS.append((x, y, x + w, y + h))
    if sh:
        shadow(x, y, w, h, r, z)
    p = rbox(x, y, w, h, "none", ec, lw=lw, r=r, z=z + 0.2, ls=ls)
    grad(p, x, y, w, h, ctop, cbot, z)
    return p


def T(x, y, s, size=10.5, w="normal", c=INK, ha="center", va="center", panel=None, z=20, bbox=None):
    t = ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va=va, zorder=z, bbox=bbox)
    TEXTS.append((t, panel, s))
    return t


def img(arr, x, y, w, h, panel, border="#FFFFFF", lw=1.2, z=8, sh=True):
    if sh:
        ax.add_patch(Rectangle((x + 0.02, y - 0.025), w, h, fc="#1B2631", ec="none", alpha=0.18, zorder=z - 0.5))
    ax.imshow(arr, extent=[x, x + w, y, y + h], aspect="auto", zorder=z, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=border, lw=lw, zorder=z + 0.1))
    IMGS.append(((x, y, x + w, y + h), panel))


def icon(name, cx, cy, s, panel=None, z=16):
    a = np.asarray(Image.open(os.path.join(ICON_DIR, name)).convert("RGBA"))
    ax.imshow(a, extent=[cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2], aspect="auto",
              zorder=z, interpolation="lanczos")
    IMGS.append(((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), panel))


def arrow(x1, y1, x2, y2, c="#34495E", lw=1.6, ls="-", z=12, hl=7.0, hw=4.0, sa=0, sb=0, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                 connectionstyle=f"arc3,rad={rad}", color=c, lw=lw, ls=ls,
                                 zorder=z, shrinkA=sa, shrinkB=sb))


def bars(x0, base, vals, cols, bw, step, z=10, axis=True, ec="white", ghost=False, obst=True):
    tops, bots = [], []
    for i, (v, c) in enumerate(zip(vals, cols)):
        y = base if v >= 0 else base + v
        if ghost:
            ax.add_patch(Rectangle((x0 + i * step, y), bw, abs(v), fill=False, ec=c, lw=0.9,
                                   ls=(0, (2, 1.2)), zorder=z))
        else:
            ax.add_patch(Rectangle((x0 + i * step, y), bw, abs(v), fc=c, ec=ec, lw=0.5, zorder=z))
        tops.append(base + max(v, 0))
        bots.append(base + min(v, 0))
        if obst:
            OBST.append((x0 + i * step, base + min(v, 0), x0 + i * step + bw, base + max(v, 0)))
    x1 = x0 + (len(vals) - 1) * step + bw
    if axis:
        ax.plot([x0 - 0.03, x1 + 0.03], [base, base], color="#5D6D7E", lw=0.9, zorder=z + 0.1)
    if obst and axis:
        OBST.append((x0 - 0.03, base - 0.005, x1 + 0.03, base + 0.005))


def panel(name, x0, x1, title, color, light):
    PANELS[name] = (x0, PY0, x1, PY1)
    p = gbox(x0, PY0, x1 - x0, PY1 - PY0, "#FFFFFF", light, color, lw=1.5, r=0.11, z=1, sub=False)
    hdr_cm = LinearSegmentedColormap.from_list("h", [color, color])
    g = np.linspace(0, 1, 32).reshape(32, 1)
    im = ax.imshow(g, extent=[x0, x1, HDR, PY1], origin="lower", aspect="auto",
                   cmap=LinearSegmentedColormap.from_list("hh", [color, lighten(color, 0.22)]),
                   zorder=1.5, interpolation="bicubic")
    im.set_clip_path(p)
    T((x0 + x1) / 2, (HDR + PY1) / 2, title, 13, "bold", "white", panel=name)
    return p


def lighten(hexc, a):
    c = np.array(matplotlib.colors.to_rgb(hexc))
    return tuple(c + (1 - c) * a)


def divider(name, y, color):
    x0, _, x1, _ = PANELS[name]
    ax.plot([x0 + 0.12, x1 - 0.12], [y, y], color=color, alpha=0.45, lw=1.0, ls=(0, (3, 2)), zorder=2)


def tags(name, problem, method, color):
    x0, _, x1, _ = PANELS[name]
    cx = (x0 + x1) / 2
    T(cx, 4.36, problem, 11, "bold", color, panel=name)
    T(cx, 4.10, method, 11, "normal", INK, panel=name)


# ---------------------------------------------------------------- data
d10 = np.load(os.path.join(BASE, "data", "CIFAR-10-C-sev5", "gaussian_noise.npy"), mmap_mode="r")
lab = np.load(os.path.join(BASE, "data", "CIFAR-10-C-sev5", "labels.npy"))


def pick(cls, k, skip=()):
    idx = [int(i) for i in np.where(lab == cls)[0] if int(i) not in skip][:k]
    return [np.asarray(Image.fromarray(np.asarray(d10[i])).resize((96, 96), Image.BICUBIC)) for i in idx], idx


ship_imgs, ship_idx = pick(8, 5)
cat_imgs, _ = pick(3, 4)
car_imgs, _ = pick(1, 4)
truck_imgs, _ = pick(9, 1)
query = ship_imgs[0]

diag = json.load(open(os.path.join(BASE, "results", "diagnostics_vit_b16.json"), encoding="utf-8"))["c10c_gaussian_noise"]
zs, ours = diag["methods"]["Zero-Shot CLIP"], diag["methods"]["OT-MDCA (Ours)"]
zs_cnt, our_cnt = np.array(zs["pred_counts"], float), np.array(ours["pred_counts"], float)
CAT = 3
HSCALE = 0.55 / zs_cnt.max()

# ======================================================================
# Panel 0 : input & zero-shot prediction
# ======================================================================
X0a, X0b = 0.08, 2.33
cx0 = (X0a + X0b) / 2
panel("P0", X0a, X0b, "输入与零样本预测", C_IN, L_IN)
icon("snowflake.png", 0.36, 4.36, 0.22, panel="P0")
T(0.52, 4.36, "CLIP 冻结 · 免反向传播", 11, "bold", C_IN, ha="left", panel="P0")
T(cx0, 4.08, "高斯噪声测试流（逐批到达）", 11, "normal", INK, panel="P0")
for k, im_ in enumerate([ship_imgs[0], cat_imgs[0], car_imgs[0]]):
    img(im_, 0.30 + 0.62 * k, 3.30, 0.58, 0.58, "P0", border="#FFFFFF")

trap = Polygon([(0.28, 3.15), (2.13, 3.15), (1.79, 2.60), (0.62, 2.60)], closed=True,
               fc="none", ec=C_IN, lw=1.6, zorder=6.2, joinstyle="round")
ax.add_patch(trap)
grad(trap, 0.28, 2.60, 1.85, 0.55, "#D6E6F5", "#A9C8E8", 6)
T(cx0, 2.88, "CLIP 图像编码器", 11.5, "bold", "#143A5C", panel="P0")
icon("snowflake.png", 2.12, 3.14, 0.24, panel="P0")
arrow(cx0, 2.60, cx0, 2.38, c=C_IN)
T(cx0 + 0.10, 2.49, r"$\mathbf{f}_i$", 11, ha="left", c="#143A5C", panel="P0")
gbox(0.28, 1.98, 1.85, 0.38, "#FFFFFF", "#DCE9F6", C_IN, lw=1.1, r=0.07, z=6)
T(cx0, 2.17, r"匹配文本原型 $\mathbf{W}$ → $\mathbf{z}^{(0)}$", 11, "bold", "#143A5C", panel="P0")
arrow(cx0, 1.98, cx0, 1.84, c=C_IN)
T(cx0, 1.72, "零样本预测分布（实测）", 11, "bold", INK, panel="P0")
cols0 = [RED if i == CAT else "#7F93AB" for i in range(10)]
bars(0.36, 0.98, zs_cnt * HSCALE, cols0, 0.12, 0.17)
T(1.06, 1.47, "56.7%判为“猫”", 10.5, "bold", RED, ha="left", panel="P0")
T(cx0, 0.79, "准确率 36.8%　ECE 13.2%", 10.5, "normal", INK2, panel="P0")

# ======================================================================
# Panel A : modality-decoupled dual cache
# ======================================================================
XAa, XAb = 2.55, 5.00
cxa = (XAa + XAb) / 2
panel("PA", XAa, XAb, "(a) 模态解耦双缓存", C_A, L_A)
tags("PA", "问题：单样本预测不稳定", "做法：检索历史样本投票修正", C_A)

img(query, 2.68, 3.08, 0.50, 0.50, "PA", border=C_IN, lw=1.6)
T(2.93, 2.94, "当前样本", 10.5, "bold", INK, panel="PA")

gbox(3.36, 2.66, 1.56, 1.26, "#FFFFFF", "#E3F4EA", GREEN, lw=1.3, r=0.07, z=5)
T(3.46, 3.79, r"正缓存 $\mathcal{M}_+$（低熵）", 10.5, "bold", "#145A32", ha="left", panel="PA")
rows = [("猫", cat_imgs[1:4], 3.47, 0.30), ("船", ship_imgs[1:4], 3.17, 0.92), ("车", car_imgs[1:4], 2.87, 0.22)]
for name, ims, yc, vote in rows:
    T(3.51, yc, name, 10.5, "bold", INK, panel="PA")
    for j, im_ in enumerate(ims):
        img(im_, 3.64 + 0.29 * j, yc - 0.13, 0.26, 0.26, "PA", lw=0.8, sh=False)
    vc = GREEN if vote > 0.5 else "#B9C4CE"
    ax.add_patch(Rectangle((4.53, yc - 0.06), 0.33 * vote, 0.12, fc=vc, ec="none", zorder=9))
    lw_ = 2.6 if vote > 0.5 else 0.9
    ax.plot([3.19, 3.36], [3.33, yc], color=GREEN if vote > 0.5 else "#AAB7B8", lw=lw_, zorder=7,
            solid_capstyle="round")
OBST.append((4.53, 2.79, 4.86, 3.53))

gbox(3.36, 1.98, 1.56, 0.58, "#FFFFFF", "#FBE4E1", RED, lw=1.3, r=0.07, z=5)
T(3.46, 2.43, r"负缓存 $\mathcal{M}_-$（中熵）", 10.5, "bold", "#78281F", ha="left", panel="PA")
img(ship_imgs[4], 3.46, 2.04, 0.25, 0.25, "PA", lw=0.8, sh=False)
T(3.80, 2.165, "排除：猫、狗", 10.5, "bold", RED, ha="left", panel="PA")

T(2.93, 2.66, "门控", 10.5, "bold", C_A, panel="PA")
T(2.93, 2.42, "越不确定", 10.5, "normal", INK, panel="PA")
T(2.93, 2.20, "修正越强", 10.5, "normal", INK, panel="PA")

divider("PA", 1.90, C_A)
cls4 = ["猫", "船", "车", "狗"]
col4 = [RED, GREEN, GREY, GREY]
T(3.065, 1.74, r"$\mathbf{z}^{(0)}$", 11.5, c=INK, panel="PA")
bars(2.76, 1.12, [0.48, 0.40, 0.16, 0.22], col4, 0.12, 0.17)
T(4.465, 1.74, r"$\mathbf{z}^{\mathrm{fused}}$", 11.5, c=INK, panel="PA")
bars(4.16, 1.12, [0.26, 0.50, 0.14, 0.10], col4, 0.12, 0.17)
for k, cname in enumerate(cls4):
    T(2.82 + 0.17 * k, 0.99, cname, 10, "normal", INK2, panel="PA")
    T(4.22 + 0.17 * k, 0.99, cname, 10, "normal", INK2, panel="PA")
arrow(3.50, 1.33, 4.06, 1.33, c=C_A, lw=1.7)
T(3.78, 1.50, r"$+\mathbf{v}^{+}-\mathbf{v}^{-}$", 11, c="#7E5109", panel="PA")
T(cxa, 0.77, r"$\mathbf{z}^{\mathrm{fused}}=\mathbf{z}^{(0)}+g(u)\,\mathbf{v}^{+}-u\,\mathbf{v}^{-}$", 11, c=INK, panel="PA")

# ======================================================================
# Panel B : semi-unbalanced queue OT
# ======================================================================
XBa, XBb = 5.22, 7.67
cxb = (XBa + XBb) / 2
panel("PB", XBa, XBb, "(b) 半非平衡队列最优传输", C_B, L_B)
tags("PB", "问题：预测坍缩到少数类", "做法：在历史队列上求类别偏置", C_B)

qv = np.array([[0.2, .85, .45, .15, .7], [.55, .25, .9, .65, .2], [.88, .3, .18, .5, .78], [.35, .82, .22, .4, .92]])
qcm = LinearSegmentedColormap.from_list("q", ["#E3F4EF", "#117A65"])
gbox(5.33, 3.32, 0.70, 0.60, "#FFFFFF", "#E3F4EF", C_B, lw=1.0, r=0.05, z=5)
for rr in range(4):
    for cc in range(5):
        ax.add_patch(Rectangle((5.38 + cc * 0.124, 3.37 + rr * 0.128), 0.11, 0.112, fc=qcm(qv[rr, cc]),
                               ec="white", lw=0.5, zorder=7))
T(6.14, 3.76, r"因果队列 $\tilde{\mathbf{Z}}_t$", 10.5, "bold", "#0E6251", ha="left", panel="PB")
T(6.14, 3.50, r"汇集 $L\gg C$ 个样本", 10.5, "normal", INK, ha="left", panel="PB")

T(5.605, 3.12, "纠偏前", 10.5, "bold", INK, panel="PB")
T(6.445, 3.12, r"偏置 $\beta^*$", 10.5, "bold", INK, panel="PB")
T(7.285, 3.12, "纠偏后", 10.5, "bold", INK, panel="PB")
col6 = [RED] + ["#8FB9B0"] * 5
bars(5.32, 2.32, [0.59, 0.11, 0.10, 0.13, 0.08, 0.10], col6, 0.07, 0.10)
bars(6.16, 2.52, [-0.30, 0.05, 0.07, 0.045, 0.085, 0.06], ["#F1948A"] + ["#16A085"] * 5, 0.07, 0.10)
bars(7.00, 2.32, [0.21, 0.16, 0.17, 0.18, 0.15, 0.19], col6, 0.07, 0.10)
for xs in (5.29, 6.97):
    ax.plot([xs, xs + 0.63], [2.49, 2.49], color=INK, lw=1.4, ls=(0, (3, 1.6)), zorder=11)
arrow(5.92, 2.62, 6.12, 2.62, c=C_B, lw=1.4, hl=5.5, hw=3.2)
arrow(6.76, 2.62, 6.96, 2.62, c=C_B, lw=1.4, hl=5.5, hw=3.2)
T(cxb, 2.06, r"虚线：目标先验 $\mathbf{b}_t$", 10, "normal", INK2, panel="PB")

divider("PB", 1.90, C_B)
T(cxb, 1.73, r"纠偏强度 $\lambda_{\mathrm{eff}}$ 随不确定度 $\bar{u}_t$ 自适应", 10.5, "bold", "#0E6251", panel="PB")
sl = Rectangle((5.40, 1.42), 2.10, 0.09, fc="none", ec="#7B8A8B", lw=0.6, zorder=9)
ax.add_patch(sl)
gx = np.linspace(0, 1, 128).reshape(1, 128)
ims = ax.imshow(gx, extent=[5.40, 7.50, 1.42, 1.51], aspect="auto", zorder=8,
                cmap=LinearSegmentedColormap.from_list("s", ["#58D68D", "#F4D03F", "#E74C3C"]))
ax.add_patch(Polygon([(7.18, 1.60), (7.30, 1.60), (7.24, 1.525)], closed=True, fc=INK, ec="none", zorder=10))
T(5.32, 1.29, "干净域→弱约束", 10, "normal", INK, ha="left", panel="PB")
T(7.60, 1.29, "强退化→强纠偏", 10, "bold", "#B03A2E", ha="right", panel="PB")
T(cxb, 0.99, r"$\mathbf{z}^{\mathrm{OT}}=\mathbf{z}^{\mathrm{fused}}+\kappa_t\,\beta^*$", 12, c=INK, panel="PB")
T(cxb, 0.75, "KL 软约束：缺失类时偏置仍有界", 10, "normal", INK2, panel="PB")

# ======================================================================
# Panel C : manifold diffusion + variance-preserving calibration
# ======================================================================
XCa, XCb = 7.89, 10.34
cxc = (XCa + XCb) / 2
panel("PC", XCa, XCb, "(c) 流形扩散与方差校准", C_C, L_C)
tags("PC", "问题：决策孤立、置信度失准", "做法：沿近邻平滑，再缩放校准", C_C)

DX = -0.12
cen = (8.66 + DX, 3.27)
ax.add_patch(Circle(cen, 0.60, fc="#EEF4FB", ec="#A9C8E8", lw=1.1, ls=(0, (2, 1.5)), zorder=5))
T(9.20 + DX, 2.64, r"$\mathbb{S}^{D-1}$", 10, c="#5D8AA8", panel="PC")
batch = [(8.27 + DX, 3.58), (8.24 + DX, 3.00)]
anchors = [(9.04 + DX, 3.62), (9.12 + DX, 3.18), (8.82 + DX, 2.84), (8.58 + DX, 3.72)]
nbrs = [(batch[0], 1.6), (anchors[0], 2.6), (anchors[1], 2.0), (anchors[2], 1.6)]
ax.plot([batch[1][0], cen[0]], [batch[1][1], cen[1]], color="#C0C8D0", lw=0.9, ls=(0, (2, 1.5)), zorder=6)
ax.plot([anchors[3][0], anchors[0][0]], [anchors[3][1], anchors[0][1]], color="#C0C8D0", lw=0.9, ls=(0, (2, 1.5)), zorder=6)
for (p, lw_) in nbrs:
    arrow(p[0], p[1], cen[0], cen[1], c="#C0392B", lw=lw_, hl=5.5, hw=3.2, sa=6, sb=9, z=7)
for (x, y) in batch:
    ax.add_patch(Circle((x, y), 0.085, fc="#3498DB", ec="white", lw=1.2, zorder=9))
for (x, y) in anchors:
    ax.add_patch(Circle((x, y), 0.085, fc=GREEN, ec="white", lw=1.2, zorder=9))
ax.add_patch(Circle(cen, 0.125, fc="#3498DB", ec="#F5B041", lw=2.2, zorder=10))
TX = 9.30
T(TX, 3.72, "批内样本", 10.5, "bold", "#2471A3", ha="left", panel="PC")
T(TX, 3.46, "+ 缓存锚点", 10.5, "bold", "#1E8449", ha="left", panel="PC")
T(TX, 3.20, r"构建 $k$-NN 图", 10.5, "normal", INK, ha="left", panel="PC")
T(TX, 2.94, "邻居加权平均", 10.5, "normal", INK, ha="left", panel="PC")
T(cxc, 2.32, r"$\mathbf{z}^{\mathrm{final}}=(1-\eta_i)\,\mathbf{z}^{\mathrm{OT}}+\eta_i\sum_j W_{ij}\mathbf{z}_j$", 10.5, c=INK, panel="PC")

divider("PC", 1.95, C_C)
T(cxc, 1.76, "方差守恒校准（无参数）", 10.5, "bold", C_C, panel="PC")
bars(8.08, 1.14, [0.16, 0.26, 0.13, 0.11], col4, 0.10, 0.15)
bars(9.58, 1.14, [0.28, 0.455, 0.23, 0.19], col4, 0.10, 0.15)
T(8.355, 1.01, "扩散后", 10, "normal", INK2, panel="PC")
T(9.855, 1.01, "校准后", 10, "normal", INK2, panel="PC")
arrow(8.74, 1.32, 9.50, 1.32, c=C_C, lw=1.7)
T(9.12, 1.47, r"$\times\, s_i$", 11.5, c=C_C, panel="PC")
T(9.12, 1.18, "Top-1 不变", 10, "normal", INK2, panel="PC")
T(cxc, 0.77, r"$s_i=\sigma(\mathbf{z}^{(0)})\,/\,\sigma(\mathbf{z}^{\mathrm{final}})$", 11, c=INK, panel="PC")

# ======================================================================
# Panel O : output & measured effect
# ======================================================================
XOa, XOb = 10.56, 11.92
cxo = (XOa + XOb) / 2
panel("PO", XOa, XOb, r"输出 $\mathbf{p}^*$", C_O, L_O)
T(cxo, 4.36, "校准后验概率", 11, "bold", C_O, panel="PO")
T(cxo, 4.08, "预测类别分布", 10.5, "bold", INK, panel="PO")
bars(10.67, 3.15, zs_cnt * HSCALE, ["#95A5A6"] * 10, 0.08, 0.113, ghost=True, axis=False)
bars(10.67, 3.15, our_cnt * HSCALE, [RED if i == CAT else "#7F93AB" for i in range(10)], 0.08, 0.113)
T(cxo, 3.00, "虚框为零样本", 10, "normal", INK2, panel="PO")
for yb, lab_, val, vc in [(2.22, "“猫”占比", "56.7→26.5%", RED),
                          (1.60, "准确率", "36.8→47.1%", "#1E8449"),
                          (0.98, "校准误差 ECE", "13.2→3.8%", "#1E8449")]:
    gbox(10.66, yb, 1.16, 0.56, "#FFFFFF", "#E5E7F6", C_O, lw=1.0, r=0.06, z=5)
    T(cxo, yb + 0.40, lab_, 10, "bold", INK, panel="PO")
    T(cxo, yb + 0.16, val, 11, "bold", vc, panel="PO")
T(cxo, 0.79, "CIFAR-10-C 实测", 10, "normal", INK2, panel="PO")

# ======================================================================
# Inter-panel flow
# ======================================================================
arrow(2.15, 3.40, 2.66, 3.40, c=C_IN, lw=1.7)                 # sample -> query
arrow(2.10, 1.22, 2.70, 1.22, c=C_IN, lw=1.7)                 # z0 -> cache fusion
arrow(XAb, 2.61, XBa, 2.61, c="#34495E", lw=1.9)
arrow(XBb, 2.61, XCa, 2.61, c="#34495E", lw=1.9)
arrow(10.18, 1.33, XOa + 0.08, 1.33, c="#34495E", lw=1.9)

# top band: legend + anchor injection
icon("snowflake.png", 0.26, 5.36, 0.22)
T(0.42, 5.36, "参数冻结", 10.5, "normal", INK, ha="left")
ax.add_patch(Circle((1.24, 5.36), 0.075, fc="#3498DB", ec="white", lw=1.0, zorder=12))
T(1.36, 5.36, "批内样本", 10.5, "normal", INK, ha="left")
ax.add_patch(Circle((2.18, 5.36), 0.075, fc=GREEN, ec="white", lw=1.0, zorder=12))
T(2.30, 5.36, "缓存锚点", 10.5, "normal", INK, ha="left")
ax.plot([4.15, 4.15, 8.66, 8.66], [PY1, 5.36, 5.36, 5.06], color=GREEN, lw=1.7, ls=(0, (4, 2)), zorder=4)
arrow(8.66, 5.10, 8.66, PY1 + 0.005, c=GREEN, lw=1.7)
T(6.40, 5.36, r"正缓存锚点 $\mathcal{M}_+$ 加入近邻图", 10.5, "bold", "#145A32",
  bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.12", fc="#EAFAF1", ec=GREEN, lw=1.1))

# bottom band: closed-loop feedback (thin line, no big box)
LY = 0.33
ax.plot([cxo, cxo, cxa], [PY0, LY, LY], color=LOOP, lw=1.7, ls=(0, (4, 2)), zorder=4)
arrow(cxa, LY, cxa, PY0 + 0.005, c=LOOP, lw=1.7)
arrow(cxb, LY, cxb, PY0 + 0.005, c=LOOP, lw=1.7)
T((cxa + cxb) / 2, LY, r"低熵→$\mathcal{M}_+$，中熵→$\mathcal{M}_-$", 10.5, "bold", "#512E5F",
  bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.12", fc="#F7F1FB", ec=LOOP, lw=1.1))
T(8.98, LY, r"闭环反馈：用 $\mathbf{p}^*$ 与熵 $H(\mathbf{p}^*)$ 更新缓存，EMA 更新先验 $\hat{\pi}_t$", 10.5, "bold",
  "#512E5F", bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.12", fc="#F7F1FB", ec=LOOP, lw=1.1))
ax.add_patch(Circle((6.92, LY), 0.15, fc="white", ec=LOOP, lw=1.1, zorder=21))
icon("cycle.png", 6.92, LY, 0.21, z=22)

ax.set_xlim(0, W)
ax.set_ylim(0, H)


# ======================================================================
# Layout checker
# ======================================================================
def check():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    boxes = []
    for t, pn, s in TEXTS:
        bp = t.get_bbox_patch()
        bb = bp.get_window_extent(r) if bp is not None else t.get_window_extent(r)
        b = (bb.x0 / DPI, bb.y0 / DPI, bb.x1 / DPI, bb.y1 / DPI)
        boxes.append((b, pn, s))
        if b[0] < 0.01 or b[1] < 0.01 or b[2] > W - 0.01 or b[3] > H - 0.01:
            issues.append(f"OUT-OF-CANVAS  {s!r} {np.round(b, 2)}")
        if pn:
            px0, py0, px1, py1 = PANELS[pn]
            m = 0.03
            if b[0] < px0 + m or b[2] > px1 - m or b[1] < py0 + m or b[3] > py1 - 0.005:
                issues.append(f"OUT-OF-PANEL[{pn}] {s!r} {np.round(b, 2)} panel={PANELS[pn]}")
    for (bb, pn), in [((b, p),) for b, p in IMGS]:
        if pn:
            px0, py0, px1, py1 = PANELS[pn]
            if bb[0] < px0 + 0.03 or bb[2] > px1 - 0.03 or bb[1] < py0 + 0.03 or bb[3] > py1:
                issues.append(f"IMG-OUT[{pn}] {np.round(bb, 2)}")

    def inter(a, b, tol=0.004):
        return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if inter(boxes[i][0], boxes[j][0]):
                issues.append(f"TEXT-TEXT  {boxes[i][2]!r}  x  {boxes[j][2]!r}")
        for ib, _ in IMGS:
            if inter(boxes[i][0], ib):
                issues.append(f"TEXT-IMG   {boxes[i][2]!r} x img{np.round(ib, 2)}")
        for ob in OBST:
            if inter(boxes[i][0], ob):
                issues.append(f"TEXT-CHART {boxes[i][2]!r} x chart{np.round(ob, 2)}")
    # sub-box containment: a text touching a sub-box must lie fully inside it
    for b, pn, s in boxes:
        for sb in SUBS:
            if inter(b, sb, tol=0.0):
                if not (b[0] >= sb[0] + 0.03 and b[2] <= sb[2] - 0.03 and b[1] >= sb[1] + 0.02 and b[3] <= sb[3] - 0.02):
                    issues.append(f"SUBBOX-CROSS {s!r} {np.round(b, 2)} box={np.round(sb, 2)}")
    for ib, _ in IMGS:
        for sb in SUBS:
            if inter(ib, sb, tol=0.0) and not (ib[0] >= sb[0] and ib[2] <= sb[2] and ib[1] >= sb[1] and ib[3] <= sb[3]):
                issues.append(f"IMG-SUBBOX-CROSS img{np.round(ib, 2)} box={np.round(sb, 2)}")
    # tightest horizontal margin per panel (to spot near-overflow)
    for b, pn, s in boxes:
        if pn:
            px0, _, px1, _ = PANELS[pn]
            mg = min(b[0] - px0, px1 - b[2])
            if mg < 0.07:
                issues.append(f"TIGHT[{pn}] margin={mg:.3f}  {s!r}")
    return issues


iss = check()
print(f"[check] {len(TEXTS)} texts, {len(IMGS)} images, {len(OBST)} charts -> {len(iss)} issues")
for s in iss:
    print("   ", s)

fig.savefig(OUT_PNG, dpi=300, facecolor="white")
im = Image.open(OUT_PNG).convert("RGB")
w, h = im.size
im = im.resize((2400, int(round(h * 2400 / w))), Image.LANCZOS)
im.save(OUT_JPG, "JPEG", quality=94, optimize=True, subsampling=0)
print(f"[saved] {OUT_JPG} {im.size} {os.path.getsize(OUT_JPG) / 1024:.0f} KB")
