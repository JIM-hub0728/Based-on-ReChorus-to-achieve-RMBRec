# -*- coding: UTF-8 -*-
"""
Generate 6 publication-quality figures from ReChorus experiment results & logs.
Saves figures to ReChorus/results/figures/.
"""

import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(RESULTS_DIR, 'figures')
LOG_DIR = os.path.join(RESULTS_DIR, 'logs')
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(RESULTS_DIR, 'experiment_results.json'), 'r', encoding='utf-8') as f:
    RES = json.load(f)

COLORS = {
    'NeuMF': '#94A3B8',
    'LightGCN': '#60A5FA',
    'BPRMF': '#34D399',
    'RMBRec': '#F59E0B',
    'RMBRecPlus': '#EF4444',
}


def fig1_main_comparison():
    datasets = ['Grocery_and_Gourmet_Food', 'MovieLens_1M', 'TMall']
    ds_labels = ['Grocery\n(ReChorus 自带)', 'MovieLens-1M\n(ReChorus 自带)', 'TMall\n(原生多行为)']
    models = ['NeuMF', 'LightGCN', 'BPRMF', 'RMBRec', 'RMBRecPlus']
    model_labels = ['NeuMF', 'LightGCN', 'BPRMF', 'RMBRec (复现)', 'RMBRec+ (创新)']

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(datasets))
    width = 0.155

    for ax_idx, metric in enumerate(['NDCG@10', 'HR@10']):
        ax = axes[ax_idx]
        for m_idx, (m, ml) in enumerate(zip(models, model_labels)):
            vals = [RES[f'main_{ds}_{m}']['test'][metric] for ds in datasets]
            offset = (m_idx - 2) * width
            bars = ax.bar(x + offset, vals, width, label=ml, color=COLORS[m], edgecolor='white', linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}',
                        ha='center', va='bottom', fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels, fontsize=10)
        ax.set_ylabel(metric, fontsize=11, fontweight='bold')
        ax.set_title(f'主对比实验：{metric} 性能对比', fontsize=12, fontweight='bold', pad=10)
        ax.set_ylim(0, max(0.85 if metric == 'HR@10' else 0.50, 0.1))
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(FIG_DIR, 'fig1_main_comparison.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig1_main_comparison.png')


def fig2_ablation_study():
    variants = [
        ('MB-LightGCN\n(w/o RRM&ORM)', lambda ds: RES[f'abl_{ds}_wo_RRM_ORM']['test']),
        ('w/o ORM\n(+RRM)', lambda ds: RES[f'abl_{ds}_wo_ORM']['test']),
        ('w/o RRM\n(+ORM)', lambda ds: RES[f'abl_{ds}_wo_RRM']['test']),
        ('RMBRec\n(Full)', lambda ds: RES[f'main_{ds}_RMBRec']['test']),
        ('RMBRec+\n(w/o AD-RRM)', lambda ds: RES[f'abl_{ds}_Plus_wo_DualCL']['test']),
        ('RMBRec+\n(w/o TACAF)', lambda ds: RES[f'abl_{ds}_Plus_wo_TABF']['test']),
        ('RMBRec+\n(Full)', lambda ds: RES[f'main_{ds}_RMBRecPlus']['test']),
    ]
    bar_colors = ['#94A3B8', '#60A5FA', '#38BDF8', '#F59E0B', '#FB923C', '#F87171', '#DC2626']

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, ds, title in [
        (axes[0], 'TMall', 'TMall（原生多行为）消融实验'),
        (axes[1], 'Grocery_and_Gourmet_Food', 'Grocery（ReChorus 自带）消融实验'),
    ]:
        labels = [v[0] for v in variants]
        ndcg10 = [v[1](ds)['NDCG@10'] for v in variants]
        ndcg5 = [v[1](ds)['NDCG@5'] for v in variants]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w/2, ndcg10, w, label='NDCG@10', color=bar_colors, edgecolor='white')
        b2 = ax.bar(x + w/2, ndcg5, w, label='NDCG@5', color=bar_colors, alpha=0.55, edgecolor='white', hatch='//')
        for b, v in zip(b1, ndcg10):
            ax.text(b.get_x() + b.get_width()/2, v + 0.004, f'{v:.4f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel('NDCG', fontsize=10.5, fontweight='bold')
        ax.set_title(title, fontsize=11.5, fontweight='bold', pad=10)
        ymin = min(min(ndcg5), min(ndcg10)) - 0.04
        ymax = max(max(ndcg5), max(ndcg10)) + 0.05
        ax.set_ylim(max(0, ymin), ymax)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc='lower right')

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig2_ablation_study.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig2_ablation_study.png')


def fig3_behavior_weights():
    data = {
        'Grocery\n(ReChorus 自带)': (['substitute\n(替代浏览)', 'complement\n(互补加购)', 'buy\n(目标购买)'], [0.2525, 0.2492, 0.4982], [0.2445, 0.2448, 0.5107]),
        'MovieLens-1M\n(ReChorus 自带)': (['low_rate\n(1-2分噪声)', 'mid_rate\n(3分中性)', 'like\n(≥4分目标)'], [0.2324, 0.2356, 0.5320], [0.2328, 0.2357, 0.5315]),
        'TMall\n(原生多行为)': (['click\n(点击)', 'collect\n(收藏)', 'cart\n(稀疏加购)', 'buy\n(目标购买)'], [0.2917, 0.1733, 0.1779, 0.3571], [0.3142, 0.1795, 0.1692, 0.3371]),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (title, (behs, uw, iw)) in zip(axes, data.items()):
        x = np.arange(len(behs))
        w = 0.34
        b1 = ax.bar(x - w/2, uw, w, label='用户侧融合权重', color='#3B82F6', edgecolor='white')
        b2 = ax.bar(x + w/2, iw, w, label='物品侧融合权重', color='#EF4444', edgecolor='white')
        for b, v in zip(b1, uw):
            ax.text(b.get_x() + b.get_width()/2, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
        for b, v in zip(b2, iw):
            ax.text(b.get_x() + b.get_width()/2, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
        ax.axhline(1.0 / len(behs), color='gray', linestyle='--', linewidth=1, label=f'等权均值 ({1.0/len(behs):.2f})')
        ax.set_xticks(x)
        ax.set_xticklabels(behs, fontsize=8.5)
        ax.set_ylim(0, 0.65)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].set_ylabel('学习到的注意力权重 α', fontsize=10.5, fontweight='bold')
    fig.suptitle('RMBRec+ 目标锚定余弦注意力融合（TACAF）学习到的行为权重分布', fontsize=12.5, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig3_behavior_weights.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig3_behavior_weights.png')


def fig4_hyperparam_sensitivity():
    ds = 'Grocery_and_Gourmet_Food'
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # (a) lambda_cl
    lcls_all = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
    lcls, cl_ndcg = [], []
    for v in lcls_all:
        k = f'abl_{ds}_wo_RRM' if v == 0.0 else (f'main_{ds}_RMBRec' if v == 0.05 else f'hyp_{ds}_lcl_{v}')
        if k in RES and RES[k].get('test'):
            lcls.append(v)
            cl_ndcg.append(RES[k]['test']['NDCG@10'])

    ax = axes[0]
    ax.plot(range(len(lcls)), cl_ndcg, 'o-', color='#EF4444', linewidth=2, markersize=6, label='NDCG@10')
    for xi, yi in enumerate(cl_ndcg):
        ax.text(xi, yi + 0.0015, f'{yi:.4f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(lcls)))
    ax.set_xticklabels([str(x) for x in lcls])
    ax.set_xlabel('RRM 对比损失权重 $\\lambda_{cl}$', fontsize=10)
    ax.set_ylabel('Test NDCG@10', fontsize=10, fontweight='bold')
    ax.set_title('(a) $\\lambda_{cl}$ 超参敏感性', fontsize=11, fontweight='bold')
    ax.set_ylim(min(cl_ndcg) - 0.008, max(cl_ndcg) + 0.01)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (b) penalty_irm_coeff
    lirms_all = [0.0, 0.05, 0.2, 0.5, 1.0]
    lirms, irm_ndcg = [], []
    for v in lirms_all:
        k = f'abl_{ds}_wo_ORM' if v == 0.0 else (f'main_{ds}_RMBRec' if v == 0.2 else f'hyp_{ds}_lirm_{v}')
        if k in RES and RES[k].get('test'):
            lirms.append(v)
            irm_ndcg.append(RES[k]['test']['NDCG@10'])

    ax = axes[1]
    ax.plot(range(len(lirms)), irm_ndcg, 's-', color='#3B82F6', linewidth=2, markersize=6, label='NDCG@10')
    for xi, yi in enumerate(irm_ndcg):
        ax.text(xi, yi + 0.0008, f'{yi:.4f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(lirms)))
    ax.set_xticklabels([str(x) for x in lirms])
    ax.set_xlabel('ORM 风险方差权重 $\\lambda_{irm}$', fontsize=10)
    ax.set_ylabel('Test NDCG@10', fontsize=10, fontweight='bold')
    ax.set_title('(b) $\\lambda_{irm}$ 超参敏感性', fontsize=11, fontweight='bold')
    ax.set_ylim(min(irm_ndcg) - 0.004, max(irm_ndcg) + 0.005)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (c) ORM mode comparison (rex vs v1 vs v2)
    modes = [('REx (默认)', f'main_{ds}_RMBRec'), ('IRMv1', f'hyp_{ds}_irm_v1'), ('IRMv2', f'hyp_{ds}_irm_v2')]
    m_labels = [m[0] for m in modes]
    m_ndcg10 = [RES[m[1]]['test']['NDCG@10'] if m[1] in RES else 0 for m in modes]
    m_hr10 = [RES[m[1]]['test']['HR@10'] if m[1] in RES else 0 for m in modes]
    ax = axes[2]
    x = np.arange(len(modes))
    w = 0.34
    b1 = ax.bar(x - w/2, m_ndcg10, w, label='NDCG@10', color='#10B981', edgecolor='white')
    b2 = ax.bar(x + w/2, m_hr10, w, label='HR@10', color='#6366F1', edgecolor='white')
    for b, v in zip(b1, m_ndcg10):
        ax.text(b.get_x() + b.get_width()/2, v + 0.008, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    for b, v in zip(b2, m_hr10):
        ax.text(b.get_x() + b.get_width()/2, v + 0.008, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=9.5)
    ax.set_ylim(0, 0.60)
    ax.set_title('(c) ORM 不变性正则变体对比', fontsize=11, fontweight='bold')
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig4_hyperparam_sensitivity.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig4_hyperparam_sensitivity.png')


def fig5_noise_robustness():
    ds = 'Grocery_and_Gourmet_Food'
    nrs = [0.0, 0.2, 0.4, 0.6]
    series = {
        'MB-LightGCN (无鲁棒模块)': [],
        'RMBRec (复现)': [],
        'RMBRec+ (创新)': [],
    }
    series_hr = {k: [] for k in series}

    for nr in nrs:
        if nr == 0.0:
            k_mb = f'abl_{ds}_wo_RRM_ORM'
            k_rmb = f'main_{ds}_RMBRec'
            k_plus = f'main_{ds}_RMBRecPlus'
        else:
            k_mb = f'noise_{ds}_MBLGCN_nr{nr}'
            k_rmb = f'noise_{ds}_RMBRec_nr{nr}'
            k_plus = f'noise_{ds}_RMBRecPlus_nr{nr}'
        for name, k in [('MB-LightGCN (无鲁棒模块)', k_mb), ('RMBRec (复现)', k_rmb), ('RMBRec+ (创新)', k_plus)]:
            series[name].append(RES[k]['test']['NDCG@10'] if k in RES else np.nan)
            series_hr[name].append(RES[k]['test']['HR@10'] if k in RES else np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    styles = [
        ('MB-LightGCN (无鲁棒模块)', '#64748B', '^--'),
        ('RMBRec (复现)', '#F59E0B', 's-'),
        ('RMBRec+ (创新)', '#EF4444', 'o-'),
    ]
    for ax, dat, ylabel, title in [
        (axes[0], series, 'Test NDCG@10', '不同辅助行为噪声比例下的 NDCG@10'),
        (axes[1], series_hr, 'Test HR@10', '不同辅助行为噪声比例下的 HR@10'),
    ]:
        for name, col, st in styles:
            vals = dat[name]
            ax.plot([int(x*100) for x in nrs], vals, st, color=col, linewidth=2.2, markersize=7, label=name)
            for xi, yi in zip([int(x*100) for x in nrs], vals):
                if not np.isnan(yi):
                    dy = -0.0045 if 'RMBRec (复现)' in name else 0.0035
                    va = 'top' if dy < 0 else 'bottom'
                    ax.text(xi, yi + dy, f'{yi:.4f}', ha='center', va=va, fontsize=8, color=col)
        ax.set_xticks([0, 20, 40, 60])
        ax.set_xticklabels(['0%', '20%', '40%', '60%'])
        ax.set_xlabel('辅助行为随机噪声注入比例', fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight='bold')
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig5_noise_robustness.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig5_noise_robustness.png')


def fig6_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    models = [('LightGCN', 'LightGCN'), ('BPRMF', 'BPRMF'), ('RMBRec', 'RMBRec (复现)'), ('RMBRecPlus', 'RMBRec+ (创新)')]

    for ax, ds, title in [
        (axes[0], 'MovieLens_1M', 'MovieLens-1M 验证集 NDCG@10 收敛曲线'),
        (axes[1], 'TMall', 'TMall 验证集 NDCG@10 收敛曲线'),
    ]:
        for m, ml in models:
            lp = os.path.join(LOG_DIR, f'main_{ds}_{m}.txt')
            if not os.path.exists(lp):
                continue
            txt = open(lp, 'r', encoding='utf-8', errors='ignore').read()
            matches = re.findall(r'Epoch\s+(\d+).*?NDCG@10:([\d\.]+)', txt)
            if matches:
                ep = [int(a) for a, _ in matches]
                val = [float(b) for _, b in matches]
                ax.plot(ep, val, label=ml, color=COLORS[m], linewidth=2.0)
        ax.set_xlabel('训练轮次 (Epoch)', fontsize=10.5)
        ax.set_ylabel('Dev NDCG@10', fontsize=10.5, fontweight='bold')
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc='lower right')

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig6_training_curves.png'), bbox_inches='tight')
    plt.close()
    print('Saved fig6_training_curves.png')


if __name__ == '__main__':
    fig1_main_comparison()
    fig2_ablation_study()
    fig3_behavior_weights()
    fig4_hyperparam_sensitivity()
    fig5_noise_robustness()
    fig6_training_curves()
    print('\nAll 6 figures generated successfully!')
