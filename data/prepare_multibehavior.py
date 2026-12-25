# -*- coding: UTF-8 -*-
"""
Prepare multi-behavior datasets in unified ReChorus format:
1. Grocery_and_Gourmet_Food (ReChorus built-in, auxiliary behaviors from item_meta r_substitute / r_complement, zero leakage)
2. MovieLens_1M (ReChorus built-in, 5-core rating>=4 target 'like', auxiliary 'low_rate' (1-2) & 'mid_rate' (3))
3. TMall (RMBRec native multi-behavior benchmark: click, collect, cart, buy)
"""

import os
import json
import ast
import random
import numpy as np
import pandas as pd
from collections import defaultdict

SEED = 0
NEG_ITEMS = 99
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RMBREC_DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', '..', 'RMBRec', 'data'))


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def save_behavior_files(out_dir, behavior_dict, behavior_order, target_behavior):
    beh_dir = os.path.join(out_dir, 'behaviors')
    os.makedirs(beh_dir, exist_ok=True)
    stats = {}
    for b in behavior_order:
        pairs = behavior_dict[b]
        df = pd.DataFrame(pairs, columns=['user_id', 'item_id'])
        df = df.drop_duplicates().sort_values(['user_id', 'item_id']).reset_index(drop=True)
        df.to_csv(os.path.join(beh_dir, f'{b}.csv'), sep='\t', index=False)
        stats[b] = len(df)
    meta = {
        'behaviors': behavior_order,
        'target': target_behavior,
        'stats': stats
    }
    with open(os.path.join(beh_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f"[{os.path.basename(out_dir)}] Saved behaviors: {stats}")


def prepare_grocery():
    print("\n=== 1. Preparing Grocery_and_Gourmet_Food (ReChorus built-in) ===")
    data_dir = os.path.join(BASE_DIR, 'Grocery_and_Gourmet_Food')
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'), sep='\t')
    dev_df = pd.read_csv(os.path.join(data_dir, 'dev.csv'), sep='\t')
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'), sep='\t')
    meta_df = pd.read_csv(os.path.join(data_dir, 'item_meta.csv'), sep='\t')

    # Forbidden (user, item) pairs in dev/test to guarantee zero leakage
    forbidden = defaultdict(set)
    for df in [dev_df, test_df]:
        for u, i in zip(df['user_id'], df['item_id']):
            forbidden[int(u)].add(int(i))

    # Build item relation lookup
    sub_map = {}
    comp_map = {}
    max_item = int(max(train_df['item_id'].max(), dev_df['item_id'].max(), test_df['item_id'].max()))
    for _, row in meta_df.iterrows():
        iid = int(row['item_id'])
        if iid > max_item:
            continue
        subs = ast.literal_eval(row['r_substitute']) if isinstance(row['r_substitute'], str) else []
        comps = ast.literal_eval(row['r_complement']) if isinstance(row['r_complement'], str) else []
        sub_map[iid] = [int(x) for x in subs if 1 <= int(x) <= max_item][:5]
        comp_map[iid] = [int(x) for x in comps if 1 <= int(x) <= max_item][:5]

    buy_pairs = []
    sub_pairs = set()
    comp_pairs = set()
    for u, i in zip(train_df['user_id'], train_df['item_id']):
        u, i = int(u), int(i)
        buy_pairs.append((u, i))
        for j in sub_map.get(i, []):
            if j not in forbidden[u]:
                sub_pairs.add((u, j))
        for j in comp_map.get(i, []):
            if j not in forbidden[u]:
                comp_pairs.add((u, j))

    save_behavior_files(
        data_dir,
        {'substitute': list(sub_pairs), 'complement': list(comp_pairs), 'buy': buy_pairs},
        ['substitute', 'complement', 'buy'],
        'buy'
    )


def prepare_movielens_1m():
    print("\n=== 2. Preparing MovieLens_1M (ReChorus built-in) ===")
    set_seed(SEED)
    data_dir = os.path.join(BASE_DIR, 'MovieLens_1M')
    ratings_path = os.path.join(data_dir, 'ml-1m', 'ml-1m', 'ratings.dat')
    if not os.path.exists(ratings_path):
        ratings_path = os.path.join(data_dir, 'ml-1m', 'ratings.dat')
    assert os.path.exists(ratings_path), f"Cannot find ratings.dat at {ratings_path}"

    interactions = []
    user_freq, item_freq = defaultdict(int), defaultdict(int)
    with open(ratings_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            uid, iid, rating, ts = int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
            label = 1 if rating >= 4.0 else 0
            interactions.append((uid, iid, rating, ts, label))
            if label == 1:
                user_freq[uid] += 1
                item_freq[iid] += 1

    # 5-core filtering on positive (rating >= 4) interactions, matching ReChorus MovieLens-1M.ipynb
    while True:
        select_u = {u for u, c in user_freq.items() if c >= 5}
        select_i = {i for i, c in item_freq.items() if c >= 5}
        if len(select_u) == len(user_freq) and len(select_i) == len(item_freq):
            break
        user_freq, item_freq = defaultdict(int), defaultdict(int)
        new_inter = []
        for row in interactions:
            uid, iid, rating, ts, label = row
            if uid in select_u and iid in select_i:
                new_inter.append(row)
                if label == 1:
                    user_freq[uid] += 1
                    item_freq[iid] += 1
        interactions = new_inter

    df = pd.DataFrame(interactions, columns=['orig_u', 'orig_i', 'rating', 'time', 'label'])
    # Remap IDs starting from 1
    u_sorted = sorted(df['orig_u'].unique())
    i_sorted = sorted(df['orig_i'].unique())
    u2id = {u: idx + 1 for idx, u in enumerate(u_sorted)}
    i2id = {i: idx + 1 for idx, i in enumerate(i_sorted)}
    df['user_id'] = df['orig_u'].map(u2id)
    df['item_id'] = df['orig_i'].map(i2id)
    n_users = len(u2id)
    n_items = len(i2id)
    print(f"MovieLens_1M 5-core: {n_users} users, {n_items} items, {len(df)} total interactions")

    # Positive interactions (rating >= 4) -> Leave-One-Out split
    pos_df = df[df['label'] == 1].sort_values(['user_id', 'time']).reset_index(drop=True)
    all_user_items = df.groupby('user_id')['item_id'].apply(set).to_dict()

    train_rows, dev_rows, test_rows = [], [], []
    forbidden = defaultdict(set)
    for uid, group in pos_df.groupby('user_id'):
        items = group['item_id'].tolist()
        times = group['time'].tolist()
        if len(items) < 3:
            for it, t in zip(items, times):
                train_rows.append((uid, it, t))
            continue
        for it, t in zip(items[:-2], times[:-2]):
            train_rows.append((uid, it, t))
        dev_it, dev_t = items[-2], times[-2]
        test_it, test_t = items[-1], times[-1]
        forbidden[uid].add(dev_it)
        forbidden[uid].add(test_it)

        clicked = all_user_items[uid]
        def sample_negs():
            negs = []
            while len(negs) < NEG_ITEMS:
                cand = random.randint(1, n_items)
                if cand not in clicked:
                    negs.append(cand)
            return negs

        dev_rows.append((uid, dev_it, dev_t, sample_negs()))
        test_rows.append((uid, test_it, test_t, sample_negs()))

    train_df = pd.DataFrame(train_rows, columns=['user_id', 'item_id', 'time']).sort_values(['user_id', 'time'])
    dev_df = pd.DataFrame(dev_rows, columns=['user_id', 'item_id', 'time', 'neg_items']).sort_values(['user_id', 'time'])
    test_df = pd.DataFrame(test_rows, columns=['user_id', 'item_id', 'time', 'neg_items']).sort_values(['user_id', 'time'])

    train_df.to_csv(os.path.join(data_dir, 'train.csv'), sep='\t', index=False)
    dev_df.to_csv(os.path.join(data_dir, 'dev.csv'), sep='\t', index=False)
    test_df.to_csv(os.path.join(data_dir, 'test.csv'), sep='\t', index=False)
    print(f"MovieLens_1M split: train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}")

    # Multi-behavior files: low_rate (rating <= 2), mid_rate (rating == 3), like (train rating >= 4)
    low_df = df[df['rating'] <= 2.0]
    mid_df = df[df['rating'] == 3.0]
    low_pairs = [(int(u), int(i)) for u, i in zip(low_df['user_id'], low_df['item_id']) if int(i) not in forbidden[int(u)]]
    mid_pairs = [(int(u), int(i)) for u, i in zip(mid_df['user_id'], mid_df['item_id']) if int(i) not in forbidden[int(u)]]
    like_pairs = [(int(u), int(i)) for u, i in zip(train_df['user_id'], train_df['item_id'])]

    save_behavior_files(
        data_dir,
        {'low_rate': low_pairs, 'mid_rate': mid_pairs, 'like': like_pairs},
        ['low_rate', 'mid_rate', 'like'],
        'like'
    )


def prepare_tmall():
    print("\n=== 3. Preparing TMall (RMBRec native multi-behavior benchmark) ===")
    set_seed(SEED)
    src_dir = os.path.join(RMBREC_DATA_DIR, 'TMall')
    out_dir = os.path.join(BASE_DIR, 'TMall')
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, 'count.txt'), 'r', encoding='utf-8') as f:
        counts = json.load(f)
    n_users, n_items = counts['user'], counts['item']
    print(f"TMall raw counts: {n_users} users, {n_items} items")

    def read_pairs(fname):
        pairs = []
        with open(os.path.join(src_dir, fname), 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    pairs.append((int(parts[0]), int(parts[1])))
        return pairs

    train_pairs = read_pairs('train.txt')
    val_pairs = read_pairs('validation.txt')
    test_pairs = read_pairs('test.txt')
    click_pairs = read_pairs('click.txt')
    collect_pairs = read_pairs('collect.txt')
    cart_pairs = read_pairs('cart.txt')

    # Filter out any dev/test items from buy_pairs; keep 1 item per user for ReChorus leave-one-out dev/test
    user_buy_all = defaultdict(set)
    for u, i in train_pairs + val_pairs + test_pairs:
        user_buy_all[u].add(i)

    # Deduplicate val/test to 1 target item per user (standard ReChorus Top-K evaluation)
    val_by_u = {}
    for u, i in val_pairs:
        if u not in val_by_u and u in user_buy_all:
            val_by_u[u] = i
    test_by_u = {}
    for u, i in test_pairs:
        if u not in test_by_u and u in user_buy_all:
            test_by_u[u] = i

    # Only keep users who have at least 1 training buy interaction
    train_users = {u for u, _ in train_pairs}
    val_by_u = {u: i for u, i in val_by_u.items() if u in train_users}
    test_by_u = {u: i for u, i in test_by_u.items() if u in train_users}

    train_rows = [(u, i, idx + 1) for idx, (u, i) in enumerate(train_pairs)]
    dev_rows = []
    test_rows = []

    for u, i in sorted(val_by_u.items()):
        clicked = user_buy_all[u]
        negs = []
        while len(negs) < NEG_ITEMS:
            cand = random.randint(1, n_items)
            if cand not in clicked:
                negs.append(cand)
        dev_rows.append((u, i, len(train_rows) + 1, negs))

    for u, i in sorted(test_by_u.items()):
        clicked = user_buy_all[u]
        negs = []
        while len(negs) < NEG_ITEMS:
            cand = random.randint(1, n_items)
            if cand not in clicked:
                negs.append(cand)
        test_rows.append((u, i, len(train_rows) + 2, negs))

    train_df = pd.DataFrame(train_rows, columns=['user_id', 'item_id', 'time'])
    dev_df = pd.DataFrame(dev_rows, columns=['user_id', 'item_id', 'time', 'neg_items'])
    test_df = pd.DataFrame(test_rows, columns=['user_id', 'item_id', 'time', 'neg_items'])

    train_df.to_csv(os.path.join(out_dir, 'train.csv'), sep='\t', index=False)
    dev_df.to_csv(os.path.join(out_dir, 'dev.csv'), sep='\t', index=False)
    test_df.to_csv(os.path.join(out_dir, 'test.csv'), sep='\t', index=False)
    print(f"TMall split: train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}")

    save_behavior_files(
        out_dir,
        {'click': click_pairs, 'collect': collect_pairs, 'cart': cart_pairs, 'buy': train_pairs},
        ['click', 'collect', 'cart', 'buy'],
        'buy'
    )


if __name__ == '__main__':
    prepare_grocery()
    prepare_movielens_1m()
    prepare_tmall()
    print("\nAll 3 multi-behavior datasets prepared successfully!")
