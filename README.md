# Based-on-ReChorus-to-achieve-RMBRec

> **小组编号**：50 ｜ **小组成员**：邓江（24334025）、林梓槿（23305029）  
> **仓库地址**：https://github.com/JIM-hub0728/Based-on-ReChorus-to-achieve-RMBRec

本项目基于清华大学开源推荐算法框架 **ReChorus**，完整复现了 WWW 2026 论文 ***RMBRec: Robust Multi-Behavior Recommendation towards Target Behaviors***（[arXiv:2601.08705](https://arxiv.org/abs/2601.08705)），并在此基础上提出了改进模型 **`RMBRecPlus`（`RMBRec+`）**，在 ReChorus 自带数据集（`Grocery_and_Gourmet_Food`、`MovieLens_1M`）以及原生多行为电商数据集（`TMall`）上与同类通用推荐基线（`BPRMF`、`NeuMF`、`LightGCN`）进行了系统的对比、消融、超参敏感性与抗噪鲁棒性实验。

---

## 1. 核心新增文件结构

```text
ReChorus/
├── data/
│   ├── prepare_multibehavior.py        # 三数据集多行为统一预处理脚本（零测试泄露）
│   ├── Grocery_and_Gourmet_Food/       # ReChorus 自带数据集 + behaviors/ (substitute, complement, buy)
│   ├── MovieLens_1M/                   # ReChorus 自带数据集 + behaviors/ (low_rate, mid_rate, like)
│   └── TMall/                          # 原论文原生多行为数据集 + behaviors/ (click, collect, cart, buy)
├── src/
│   ├── helpers/
│   │   └── MBReader.py                 # 继承 BaseReader 的多行为数据读取器（支持 --noise_ratio 注入）
│   └── models/general/
│       ├── RMBRec.py                   # RMBRec (WWW 2026) ReChorus 忠实复现（LightGCN + RRM + ORM）
│       └── RMBRecPlus.py               # 创新改进版 RMBRec+（TACAF 余弦门控 + 双侧对齐感知 AD-RRM）
├── run_all_experiments.py              # 一键批量实验脚本（主对比 / 消融 / 超参 / 抗噪）
└── results/
    ├── experiment_results.json         # 全量实验结果汇总
    ├── generate_plots.py               # 论文级可视化图表绘制脚本
    └── figures/                        # 生成的 6 张实验分析图
```

---

## 2. 环境配置

推荐环境（已实测通过）：
- Python 3.10+ / PyTorch 2.5.1 + CUDA 12.x（NVIDIA RTX 4060 Laptop GPU）
- 依赖包：`numpy`, `pandas`, `scipy`, `scikit-learn`, `tqdm`, `matplotlib`

```bash
pip install -r requirements.txt
```

---

## 3. 快速复现指南

### 3.1 数据准备

```bash
python data/prepare_multibehavior.py
```

该脚本将在保留 ReChorus 原始留一法（Leave-One-Out）评测划分的基础上，为 3 个数据集生成 `behaviors/` 多行为交互文件，并显式过滤 `dev/test` 交互以确保零数据泄露。

### 3.2 单模型训练命令

```bash
cd src

# 基线模型（LightGCN / BPRMF / NeuMF）
python main.py --model_name LightGCN --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --emb_size 64 --n_layers 2 --batch_size 1024 --l2 1e-5 --num_workers 0

# 复现模型 RMBRec (REx 风险方差 + 目标锚定 RRM)
python main.py --model_name RMBRec --dataset TMall --path ../data/ --gpu 0 --emb_size 64 --n_layers 2 --batch_size 2048 --lambda_cl 0.05 --penalty_irm_coeff 0.2 --temperature 0.2 --irm_mode rex --reg_coeff 1e-4 --num_workers 0

# 创新改进模型 RMBRec+ (TACAF + AD-RRM)
python main.py --model_name RMBRecPlus --dataset TMall --path ../data/ --gpu 0 --emb_size 64 --n_layers 2 --batch_size 2048 --lambda_cl 0.05 --penalty_irm_coeff 0.2 --temperature 0.2 --irm_mode rex --reg_coeff 1e-4 --item_cl_weight 0.15 --aux_bpr_weight 0.15 --fusion_temp 2.5 --num_workers 0
```

### 3.3 一键全量实验与绘图

```bash
python run_all_experiments.py main       # 3 个数据集 × 5 模型主对比实验
python run_all_experiments.py ablation   # 消融实验
python run_all_experiments.py hyper      # 超参敏感性与 ORM 变体 (REx/IRMv1/IRMv2)
python run_all_experiments.py noise      # 辅助行为噪声鲁棒性实验
python results/generate_plots.py         # 生成 6 张实验分析图
```

---

## 4. 主对比实验结果（Test Set）

| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Grocery** (ReChorus 自带) | NeuMF | 0.2540 | 0.1719 | 0.3564 | 0.2053 | 0.4296 | 0.2238 |
| | LightGCN | 0.3545 | 0.2398 | 0.4842 | 0.2820 | 0.6070 | 0.3130 |
| | BPRMF | 0.3695 | 0.2537 | **0.4916** | 0.2935 | 0.6083 | 0.3230 |
| | **RMBRec (复现)** | 0.3658 | 0.2672 | 0.4728 | 0.3017 | 0.5951 | 0.3325 |
| | **RMBRec+ (创新)** | **0.3782** | **0.2749** | 0.4878 | **0.3104** | **0.6102** | **0.3413** |
| **MovieLens-1M** (ReChorus 自带) | NeuMF | 0.3031 | 0.2023 | 0.4533 | 0.2505 | 0.6329 | 0.2958 |
| | LightGCN | 0.3421 | 0.2273 | 0.5040 | 0.2795 | 0.6846 | 0.3251 |
| | BPRMF | 0.4455 | 0.3027 | 0.6253 | 0.3607 | 0.7990 | 0.4047 |
| | **RMBRec (复现)** | 0.5017 | 0.3457 | 0.6727 | 0.4011 | 0.8238 | 0.4395 |
| | **RMBRec+ (创新)** | **0.5124** | **0.3544** | **0.6896** | **0.4120** | **0.8351** | **0.4488** |
| **TMall** (原生多行为) | NeuMF | 0.1972 | 0.1318 | 0.3036 | 0.1659 | 0.4418 | 0.2007 |
| | LightGCN | 0.2750 | 0.1899 | 0.3955 | 0.2287 | 0.5499 | 0.2676 |
| | BPRMF | 0.2968 | 0.2105 | 0.4134 | 0.2481 | 0.5624 | 0.2856 |
| | **RMBRec (复现)** | 0.4182 | 0.3101 | 0.5425 | 0.3503 | 0.6815 | 0.3854 |
| | **RMBRec+ (创新)** | **0.4336** | **0.3217** | **0.5591** | **0.3622** | **0.6977** | **0.3972** |

---

## 5. 致谢与参考

- **ReChorus**: Wang et al., *ReChorus: 综合高效易扩展的轻量级推荐算法框架*, 软件学报 2022. ([GitHub](https://github.com/THUwangcy/ReChorus))
- **RMBRec**: Cai et al., *RMBRec: Robust Multi-Behavior Recommendation towards Target Behaviors*, WWW 2026. ([GitHub](https://github.com/miaomiao-cai2/RMBRec))
