# OT-MDCA: Training-Free Test-Time Adaptation via Semi-Unbalanced Optimal Transport and Manifold Dual-Cache Calibration

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F16%20%26%20B%2F32-2E6DA4" alt="CLIP"/>
  <img src="https://img.shields.io/badge/Training--Free-No%20Backprop-27AE60" alt="Training-Free"/>
  <img src="https://img.shields.io/badge/Peak%20VRAM-~1.14%20GB-8E44AD" alt="VRAM"/>
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License"/>
</p>

> **面向分布偏移的免训练测试时自适应：半非平衡最优传输与流形双缓存校准**  
> 本仓库为**OT-MDCA**（Optimal Transport & Manifold Dual-Cache Adaptation）算法的官方开源实现，涵盖全部对比基线、消融实验、长尾不平衡压力测试、超参数敏感性分析、RTX 3060 端到端效率评测以及论文全部图表的一键复现代码。

<p align="center">
  <img src="assets/fig1_architecture.jpg" width="100%" alt="OT-MDCA Architecture"/>
</p>

---

## 核心亮点

在强图像退化（如高斯噪声、雾霾、低对比度）与跨域场景下，预训练 CLIP 的零样本预测容易发生严重的**类别坍缩**（例如 CIFAR-10-C 五级高斯噪声下高达 56.7% 的样本被误判为单一类别“猫”）与**置信度失准**。OT-MDCA 全程冻结 CLIP 视觉与文本编码器，**无需任何反向传播与梯度更新**，在消费级 6 GB 显存笔记本显卡（RTX 3060 Laptop GPU）上以不足 **1.2 GB 峰值显存**实现高精度、低校准误差的在线测试时自适应：

1. **模态解耦正负双动态缓存（Modality-Decoupled Dual Cache）**  
   在纯视觉特征空间构建低熵正缓存 $\mathcal{M}_+$（局部键值核 + 视觉质心核）与中熵负缓存 $\mathcal{M}_-$（行归一化排除掩码），规避 CLIP 图文跨模态鸿沟，并依据样本零样本熵执行不确定性门控融合。
2. **因果队列半非平衡最优传输（Semi-Unbalanced Queue OT）**  
   在长度为 $L \gg C$ 的因果滑动队列上，将传统 Sinkhorn 硬列约束松弛为不确定性自适应的 KL 散度软惩罚项，并通过带 Dirichlet 平滑的阻尼对偶不动点求解严格有界的类别去偏偏置 $\beta^*$，同时兼顾严重退化去偏与长尾不平衡流稳健性。
3. **超球面流形扩散与方差守恒校准（Manifold Diffusion & Variance-Preserving Calibration）**  
   将批内查询特征与正缓存锚点拼接构建单位超球面 $k$-NN 亲和图，在对数几率空间平滑局部决策；随后通过无参数正标量缩放 $s_i = \sigma(\mathbf{z}^{(0)}) / \sigma(\mathbf{z}^{\mathrm{final}})$ 对齐对数几率分散度，在严格保持 Top-1 预测排序不变的前提下大幅降低期望校准误差（ECE）。
4. **OT 净化闭环在线更新**  
   使用去偏并校准后的最终后验 $\mathbf{p}^*$ 与香农熵 $H(\mathbf{p}^*)$ 反向筛选入库样本并同步 EMA 更新边缘先验，打破“伪标签污染缓存”的恶性循环。

---

## 主要实验结果（CLIP ViT-B/16）

> 全部实验日志已保存在 [`results/`](results/) 目录中，可直接运行 `python src/summarize_results.py` 查看完整指标。

| 方法 | 类型 | CIFAR-10-C (15类均值)<br>Acc (%) ↑ / ECE (%) ↓ | CIFAR-100-C (15类均值)<br>Acc (%) ↑ / ECE (%) ↓ | 跨域 5 数据集均值<br>Acc (%) ↑ / Macro-F1 (%) ↑ | Clean CIFAR-10 / 100<br>Acc (%) ↑ | 峰值显存<br>(GB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot CLIP | 零样本 | 46.65 / 6.19 | 24.61 / 6.02 | 68.97 / 66.15 | 90.10 / 65.38 | 1.14 |
| TENT (ICLR 2021) | 梯度更新 | 41.17 / 41.87 | 1.53 / 93.57 | 71.62 / — | — | 4.56 |
| T3A (NeurIPS 2021) | 免训练 | 46.48 / 13.14 | 21.02 / 6.99 | 68.38 / 65.73 | 86.65 / 56.88 | 1.14 |
| LAME (CVPR 2022) | 免训练 | 46.04 / 7.71 | 24.47 / 5.93 | 68.88 / 65.84 | 90.48 / 65.33 | 1.14 |
| TDA (CVPR 2024) | 免训练 | 47.29 / 7.89 | 24.58 / 6.39 | 71.64 / 68.79 | 90.55 / 65.04 | 1.14 |
| OT-TTA (平衡 OT) | 免训练 | 51.54 / 6.75 | 27.39 / 13.34 | 60.36 / 58.72 | 88.26 / 61.17 | 1.14 |
| **OT-MDCA (Ours)** | **免训练** | **52.40 / 4.64** | **28.51 / 6.33** | **73.25 / 71.03** | **91.38 / 67.96** | **1.14** |

- **跨骨干一致性（CLIP ViT-B/32）**：OT-MDCA 在 CIFAR-10-C（51.73% vs. 46.23%）、CIFAR-100-C（26.35% vs. 22.09%）与跨域 5 数据集（69.55% vs. 65.75%）上均稳定取得最佳精度。
- **长尾不平衡压力测试**：在 `IF=50` 极端长尾流下，传统刚性平衡 OT-TTA 准确率暴跌至 38.94%，而 OT-MDCA 凭借 KL 松弛非平衡约束与 EMA 边缘先验保持 **46.88%**（领先刚性 OT +7.94 pp）。

<p align="center">
  <img src="assets/fig2_diagnosis_collapse.jpg" width="49%" alt="Collapse Diagnosis"/>
  <img src="assets/fig6_imbalanced_stress.jpg" width="49%" alt="Imbalanced Stress Test"/>
</p>

---

## 目录结构

> 为保持仓库轻量（不含约 8 GB 的预训练权重、原始数据集与特征缓存），大文件已通过 `.gitignore` 排除，可通过下方脚本一键自动下载。

```text
OT-MDCA/
├── README.md                        # 项目说明文档
├── LICENSE                          # MIT 开源协议
├── requirements.txt                 # Python 依赖清单
├── .gitignore                       # 忽略权重、数据集与临时缓存
├── assets/                          # 论文高清图表（图 1–8）及图标素材
│   ├── fig1_architecture.jpg
│   ├── fig2_diagnosis_collapse.jpg
│   ├── ...
│   └── icons/
├── results/                         # 完整实验评测 JSON 日志（支持免重跑直接复查与绘图）
│   ├── main_results_vit_b16.json
│   ├── main_results_vit_b32.json
│   ├── ablation_vit_b16.json
│   ├── diagnostics_vit_b16.json
│   ├── imbalanced_stress_vit_b16.json
│   ├── sensitivity_vit_b16.json
│   ├── multiseed_vit_b16.json
│   ├── grad_baselines_vit_b16.json
│   └── efficiency_profile_vit_b16.json
└── src/
    ├── tta_methods.py               # 核心算法：OT-MDCA 及全部免训练基线实现
    ├── metrics.py                   # Top-1 Acc / Macro-F1 / ECE / KL / 可靠性分箱指标
    ├── download_assets.py           # 下载 CLIP 权重与 5 个跨域基准数据集
    ├── download_cifarc.py           # 下载并解压 CIFAR-10-C / CIFAR-100-C (Severity 5)
    ├── extract_features.py          # 提取冻结 CLIP 视觉特征与领域文本原型
    ├── run_experiments.py           # 主实验、消融、不平衡压力测试、敏感性与多种子复现
    ├── run_grad_baselines.py        # 梯度基线 TENT / TPT 评测
    ├── profile_efficiency.py        # 端到端耗时、吞吐率与峰值显存评测
    ├── summarize_results.py         # 汇总打印所有 JSON 实验指标
    ├── plot_figures.py              # 一键重绘论文图 2 至图 8
    └── draw_pipeline_v4.py          # 重绘主架构图（图 1）
```

---

## 快速开始

### 1. 环境配置

建议使用 Python 3.10+ 与支持 CUDA 的 PyTorch 环境（实测环境：Windows 11 + RTX 3060 Laptop 6 GB + PyTorch 2.x）：

```bash
pip install -r requirements.txt
```

### 2. 直接查看已有实验汇总与重绘图表（无需下载数据集）

仓库已附带完整的 `results/*.json` 评测日志，克隆后即可直接查看全部表格数据：

```bash
python src/summarize_results.py
```

### 3. 从零完整复现实验

如需从原始图像与 CLIP 权重完整复现全部实验，按以下步骤依次执行（若网络访问 HuggingFace / Zenodo 受限，可先设置环境变量 `HTTP_PROXY` 与 `HTTPS_PROXY`）：

```bash
# Step 1: 下载 CLIP (ViT-B/16, ViT-B/32) 权重与 5 个跨域数据集（Flowers102, Pets, DTD, EuroSAT, Caltech101）
python src/download_assets.py

# Step 2: 下载并提取 CIFAR-10-C 与 CIFAR-100-C (Severity 5)
python src/download_cifarc.py

# Step 3: 提取冻结 CLIP 视觉特征与文本原型（缓存至 features/）
python src/extract_features.py

# Step 4: 运行主实验、消融、不平衡压力测试、敏感性扫描与多随机种子实验
python src/run_experiments.py

# Step 5:（可选）运行梯度基线 TENT / TPT 与端到端效率显存评测
python src/run_grad_baselines.py
python src/profile_efficiency.py

# Step 6: 一键生成全部论文图表（输出至 assets/）
python src/plot_figures.py
python src/draw_pipeline_v4.py
```

---

## 核心算法调用示例

`src/tta_methods.py` 中的 `ot_mdca_tta` 函数接口清晰独立，可直接迁移到任意 CLIP 特征流上：

```python
import torch
from src.tta_methods import ot_mdca_tta

# feats: [N, D] L2-normalized CLIP image features
# text_weights: [C, D] L2-normalized CLIP text prototypes
probs, stats = ot_mdca_tta(
    feats=feats,
    text_weights=text_weights,
    logit_scale=100.0,
    batch_size=64,
)
preds = probs.argmax(dim=-1)
```

---

## 致谢与参考

本项目的评测协议与基线实现参考了 [TDA (CVPR 2024)](https://github.com/kdiAAA/TDA)、[TPT (NeurIPS 2022)](https://github.com/azshue/TPT)、[T3A (NeurIPS 2021)](https://github.com/matsuolab/T3A)、[LAME (CVPR 2022)](https://github.com/fiveai/LAME) 以及 [TENT (ICLR 2021)](https://github.com/DequanWang/tent) 等优秀开源工作；扁平化示意图图标采用 [Twemoji](https://github.com/twitter/twemoji)（CC-BY 4.0）。

## 开源协议

本项目采用 [MIT License](LICENSE) 开源。
