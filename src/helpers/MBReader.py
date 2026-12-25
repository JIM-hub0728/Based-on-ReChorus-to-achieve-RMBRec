# -*- coding: UTF-8 -*-

import os
import json
import logging
import numpy as np
import pandas as pd

from helpers.BaseReader import BaseReader


class MBReader(BaseReader):
    """
    Multi-Behavior Reader extending ReChorus BaseReader.
    Reads standard train/dev/test target-behavior splits and additionally loads
    auxiliary + target behavior interaction graphs from `<dataset>/behaviors/`.
    Supports optional auxiliary noise injection (`--noise_ratio`) for robustness studies.
    """

    @staticmethod
    def parse_data_args(parser):
        parser = BaseReader.parse_data_args(parser)
        parser.add_argument('--noise_ratio', type=float, default=0.0,
                            help='Fraction of auxiliary behavior edges randomly corrupted (for robustness eval).')
        return parser

    def __init__(self, args):
        self.noise_ratio = getattr(args, 'noise_ratio', 0.0)
        super().__init__(args)
        self._read_behaviors()

    def _read_behaviors(self):
        beh_dir = os.path.join(self.prefix, self.dataset, 'behaviors')
        meta_path = os.path.join(beh_dir, 'meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Multi-behavior metadata not found at {meta_path}. "
                f"Please run data/prepare_multibehavior.py first."
            )

        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)

        self.behaviors = meta['behaviors']  # ordered list, target behavior is last
        self.target_behavior = meta['target']
        assert self.behaviors[-1] == self.target_behavior, (
            f"Target behavior {self.target_behavior} must be the last entry in {self.behaviors}"
        )

        self.behavior_clicked_set = {}
        self.behavior_clicked_list = {}
        self.all_behavior_clicked_set = {u: set() for u in range(self.n_users)}

        rng = np.random.RandomState(42)

        for b in self.behaviors:
            b_path = os.path.join(beh_dir, f'{b}.csv')
            df = pd.read_csv(b_path, sep=self.sep)
            u_arr = df['user_id'].values.astype(np.int64)
            i_arr = df['item_id'].values.astype(np.int64)

            # Optional noise injection ONLY on auxiliary behaviors
            if self.noise_ratio > 0.0 and b != self.target_behavior:
                n_corrupt = int(len(i_arr) * self.noise_ratio)
                if n_corrupt > 0:
                    corrupt_idx = rng.choice(len(i_arr), size=n_corrupt, replace=False)
                    i_arr = i_arr.copy()
                    i_arr[corrupt_idx] = rng.randint(1, self.n_items, size=n_corrupt)
                logging.info(f'[MBReader] Injected {self.noise_ratio*100:.1f}% noise into auxiliary behavior "{b}" ({n_corrupt} edges).')

            clicked_set = {}
            for u, i in zip(u_arr, i_arr):
                if u >= self.n_users or i >= self.n_items:
                    continue
                if u not in clicked_set:
                    clicked_set[u] = set()
                clicked_set[u].add(i)
                self.all_behavior_clicked_set[u].add(i)

            self.behavior_clicked_set[b] = clicked_set
            self.behavior_clicked_list[b] = {u: list(s) for u, s in clicked_set.items()}
            n_edges = sum(len(s) for s in clicked_set.values())
            logging.info(f'[MBReader] Loaded behavior "{b}": {len(clicked_set)} active users, {n_edges} edges.')
