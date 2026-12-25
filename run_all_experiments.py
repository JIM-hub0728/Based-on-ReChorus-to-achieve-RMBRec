# -*- coding: UTF-8 -*-
"""
Unified experiment runner for ReChorus RMBRec reproduction & RMBRec+ innovation.
Runs:
  1. Main comparison (BPRMF, NeuMF, LightGCN, RMBRec, RMBRecPlus) on 3 datasets
  2. Ablation study on Grocery_and_Gourmet_Food & TMall
  3. Hyperparameter sensitivity & ORM variant (rex / v1 / v2) study
  4. Auxiliary behavior noise robustness study (noise_ratio = 0.0, 0.2, 0.4, 0.6)
Parses logs and saves structured JSON to results/experiment_results.json.
"""

import os
import re
import sys
import json
import time
import subprocess

PYTHON_EXE = sys.executable
RECHORUS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(RECHORUS_DIR, 'src')
RESULTS_DIR = os.path.join(RECHORUS_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_FILE = os.path.join(RESULTS_DIR, 'experiment_results.json')

DATASET_BS = {
    'Grocery_and_Gourmet_Food': 1024,
    'MovieLens_1M': 2048,
    'TMall': 2048,
}


def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_results(results):
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def parse_log(log_text):
    res = {'dev': {}, 'test': {}, 'best_epoch': None, 'avg_epoch_time': None, 'total_time': None, 'params': None}
    m_params = re.search(r'#params:\s*(\d+)', log_text)
    if m_params:
        res['params'] = int(m_params.group(1))

    epoch_times = [float(x) for x in re.findall(r'Epoch\s+\d+\s+loss=[\d\.nan]+\s+\[([\d\.]+)\s*s\]', log_text)]
    if epoch_times:
        res['avg_epoch_time'] = round(sum(epoch_times) / len(epoch_times), 3)

    m_best = re.search(r'Best Iter\(dev\)=\s*(\d+).*?\[([\d\.]+)\s*s\]', log_text)
    if m_best:
        res['best_epoch'] = int(m_best.group(1))
        res['total_time'] = float(m_best.group(2))

    for split, label in [('dev', 'Dev  After Training:'), ('test', 'Test After Training:')]:
        m = re.search(re.escape(label) + r'\s*\(([^)]+)\)', log_text)
        if m:
            pairs = m.group(1).split(',')
            for p in pairs:
                k, v = p.strip().split(':')
                res[split][k.strip()] = float(v.strip())
    return res


def run_exp(exp_id, model_name, dataset, extra_args=None, force=False):
    results = load_results()
    if exp_id in results and not force and results[exp_id].get('test'):
        print(f"[SKIP] {exp_id} already completed: Test={results[exp_id]['test']}")
        return results[exp_id]

    bs = DATASET_BS.get(dataset, 1024)
    log_path = os.path.join(RESULTS_DIR, 'logs', f'{exp_id}.txt')
    model_path = os.path.join(RESULTS_DIR, 'checkpoints', f'{exp_id}.pt')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if os.path.exists(log_path):
        os.remove(log_path)

    cmd = [
        PYTHON_EXE, 'main.py',
        '--model_name', model_name,
        '--dataset', dataset,
        '--path', '../data/',
        '--gpu', '0',
        '--emb_size', '64',
        '--batch_size', str(bs),
        '--eval_batch_size', str(bs),
        '--lr', '1e-3',
        '--epoch', '60',
        '--early_stop', '8',
        '--topk', '5,10,20',
        '--metric', 'HR,NDCG',
        '--main_metric', 'NDCG@10',
        '--num_workers', '0',
        '--random_seed', '2026',
        '--save_final_results', '0',
        '--log_file', log_path,
        '--model_path', model_path,
    ]
    if extra_args:
        cmd.extend([str(x) for x in extra_args])

    print(f"\n>>> Running [{exp_id}]: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=SRC_DIR, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)

    if proc.returncode != 0:
        print(f"[ERROR] {exp_id} failed (code={proc.returncode})")
        print(proc.stderr[-1500:])
        return None

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        log_text = f.read()

    parsed = parse_log(log_text)
    parsed['model_name'] = model_name
    parsed['dataset'] = dataset
    parsed['wall_time'] = elapsed
    parsed['extra_args'] = extra_args or []

    results[exp_id] = parsed
    save_results(results)
    print(f"[DONE] {exp_id} ({elapsed}s) | Test={parsed['test']}")
    return parsed


def run_suite(stage='all'):
    if stage == 'check':
        ds = 'Grocery_and_Gourmet_Food'
        run_exp(f'main_{ds}_RMBRec', 'RMBRec', ds, [
            '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
            '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4'
        ], force=True)
        run_exp(f'main_{ds}_RMBRecPlus', 'RMBRecPlus', ds, [
            '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
            '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
            '--item_cl_weight', '0.2', '--fusion_temp', '1.5'
        ], force=True)
        return

    # 1. Main Comparison across 3 datasets
    if stage in ('all', 'main'):
        datasets = ['Grocery_and_Gourmet_Food', 'MovieLens_1M', 'TMall']
        for ds in datasets:
            run_exp(f'main_{ds}_BPRMF', 'BPRMF', ds, ['--l2', '1e-5'])
            run_exp(f'main_{ds}_NeuMF', 'NeuMF', ds, ['--l2', '1e-5'])
            run_exp(f'main_{ds}_LightGCN', 'LightGCN', ds, ['--n_layers', '2', '--l2', '1e-5'])
            run_exp(f'main_{ds}_RMBRec', 'RMBRec', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4'
            ])
            run_exp(f'main_{ds}_RMBRecPlus', 'RMBRecPlus', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
                '--item_cl_weight', '0.15', '--aux_bpr_weight', '0.15', '--fusion_temp', '2.5'
            ])

    # 2. Ablation Study on Grocery and TMall
    if stage in ('all', 'ablation'):
        for ds in ['Grocery_and_Gourmet_Food', 'TMall']:
            run_exp(f'abl_{ds}_wo_RRM_ORM', 'RMBRec', ds, [
                '--n_layers', '2', '--use_rrm', '0', '--use_orm', '0', '--l2', '0', '--reg_coeff', '1e-4'
            ])
            run_exp(f'abl_{ds}_wo_RRM', 'RMBRec', ds, [
                '--n_layers', '2', '--use_rrm', '0', '--use_orm', '1',
                '--penalty_irm_coeff', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4'
            ])
            run_exp(f'abl_{ds}_wo_ORM', 'RMBRec', ds, [
                '--n_layers', '2', '--use_rrm', '1', '--use_orm', '0',
                '--lambda_cl', '0.05', '--temperature', '0.2', '--l2', '0', '--reg_coeff', '1e-4'
            ])
            run_exp(f'abl_{ds}_Plus_wo_TABF', 'RMBRecPlus', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
                '--use_tabf', '0', '--use_dual_cl', '1', '--item_cl_weight', '0.15', '--aux_bpr_weight', '0.15'
            ])
            run_exp(f'abl_{ds}_Plus_wo_DualCL', 'RMBRecPlus', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
                '--use_tabf', '1', '--use_dual_cl', '0', '--fusion_temp', '2.5'
            ])

    # 3. Hyperparameter Sensitivity & ORM variants on Grocery_and_Gourmet_Food
    if stage in ('all', 'hyper'):
        ds = 'Grocery_and_Gourmet_Food'
        for lcl in [0.01, 0.02, 0.1, 0.2]:
            run_exp(f'hyp_{ds}_lcl_{lcl}', 'RMBRec', ds, [
                '--n_layers', '2', '--lambda_cl', str(lcl), '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4'
            ])
        for lirm in [0.05, 0.5, 1.0]:
            run_exp(f'hyp_{ds}_lirm_{lirm}', 'RMBRec', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', str(lirm),
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4'
            ])
        for mode in ['v1', 'v2']:
            run_exp(f'hyp_{ds}_irm_{mode}', 'RMBRec', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', mode, '--l2', '0', '--reg_coeff', '1e-4'
            ])

    # 4. Auxiliary Behavior Noise Robustness Study on Grocery_and_Gourmet_Food
    if stage in ('all', 'noise'):
        ds = 'Grocery_and_Gourmet_Food'
        for nr in [0.2, 0.4, 0.6]:
            run_exp(f'noise_{ds}_MBLGCN_nr{nr}', 'RMBRec', ds, [
                '--n_layers', '2', '--use_rrm', '0', '--use_orm', '0', '--l2', '0', '--reg_coeff', '1e-4',
                '--noise_ratio', str(nr), '--regenerate', '1'
            ])
            run_exp(f'noise_{ds}_RMBRec_nr{nr}', 'RMBRec', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
                '--noise_ratio', str(nr), '--regenerate', '1'
            ])
            run_exp(f'noise_{ds}_RMBRecPlus_nr{nr}', 'RMBRecPlus', ds, [
                '--n_layers', '2', '--lambda_cl', '0.05', '--penalty_irm_coeff', '0.2',
                '--temperature', '0.2', '--irm_mode', 'rex', '--l2', '0', '--reg_coeff', '1e-4',
                '--item_cl_weight', '0.15', '--aux_bpr_weight', '0.15', '--fusion_temp', '2.5',
                '--noise_ratio', str(nr), '--regenerate', '1'
            ])


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    run_suite(stage)
