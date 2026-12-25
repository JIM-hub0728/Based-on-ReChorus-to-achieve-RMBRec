# -*- coding: UTF-8 -*-
"""
RMBRec: Robust Multi-Behavior Recommendation towards Target Behaviors (WWW 2026)
Faithful reproduction within the ReChorus framework.

Core components:
1. Per-behavior LightGCN encoders sharing base user/item ID embeddings.
2. Representation Robustness Module (RRM): Target-anchored symmetric InfoNCE contrastive loss
   aligning each auxiliary behavior's user representation with the target behavior.
3. Optimization Robustness Module (ORM): Behavior-environment invariance regularization
   supporting REx (risk variance, default), IRMv1, and IRMv2.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel


class BehaviorLightGCN(nn.Module):
    """Per-behavior LightGCN propagation matching RMBRec/lightGCN.py."""

    def __init__(self, n_users, n_items, norm_adj, n_layers, device):
        super(BehaviorLightGCN, self).__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.device = device
        self.register_buffer('sparse_norm_adj', self._convert_sp_mat_to_sp_tensor(norm_adj))

    @staticmethod
    def _convert_sp_mat_to_sp_tensor(X):
        coo = X.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape)).coalesce()

    def forward(self, user_emb, item_emb):
        in_embs = torch.cat([user_emb, item_emb], dim=0)
        embs_list = [in_embs]
        adj = self.sparse_norm_adj.to(user_emb.device)
        for _ in range(self.n_layers):
            in_embs = torch.sparse.mm(adj, in_embs)
            in_embs = F.normalize(in_embs, dim=-1)
            embs_list.append(in_embs)
        out_embs = torch.stack(embs_list, dim=0).sum(dim=0)
        return torch.split(out_embs, [self.n_users, self.n_items], dim=0)


class RMBRec(GeneralModel):
    reader = 'MBReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'lambda_cl', 'penalty_irm_coeff', 'irm_mode', 'temperature']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of embedding vectors.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of LightGCN propagation layers per behavior.')
        parser.add_argument('--lambda_cl', type=float, default=0.5,
                            help='Weight of Representation Robustness Module (RRM) contrastive loss.')
        parser.add_argument('--temperature', type=float, default=0.2,
                            help='Temperature parameter for InfoNCE contrastive loss.')
        parser.add_argument('--penalty_irm_coeff', type=float, default=0.5,
                            help='Weight of Optimization Robustness Module (ORM) invariance penalty.')
        parser.add_argument('--irm_mode', type=str, default='rex',
                            choices=['rex', 'v1', 'v2'],
                            help='Invariance regularization variant: rex, v1 (IRMv1), v2 (IRMv2).')
        parser.add_argument('--reg_coeff', type=float, default=1e-4,
                            help='L2 regularization weight on embeddings.')
        parser.add_argument('--use_rrm', type=int, default=1,
                            help='Whether to enable RRM (1: enabled, 0: ablation).')
        parser.add_argument('--use_orm', type=int, default=1,
                            help='Whether to enable ORM (1: enabled, 0: ablation).')
        return GeneralModel.parse_model_args(parser)

    @staticmethod
    def build_adjmat(user_count, item_count, clicked_set):
        rows, cols = [], []
        for u, items in clicked_set.items():
            for i in items:
                rows.append(u)
                cols.append(i)
        if len(rows) == 0:
            adj_mat = sp.coo_matrix((user_count + item_count, user_count + item_count), dtype=np.float32)
            return adj_mat.tocsr()

        rows = np.array(rows, dtype=np.int64)
        cols = np.array(cols, dtype=np.int64)
        # Bipartite symmetric adjacency matrix
        all_rows = np.concatenate([rows, cols + user_count])
        all_cols = np.concatenate([cols + user_count, rows])
        data = np.ones(len(all_rows), dtype=np.float32)
        adj_mat = sp.coo_matrix(
            (data, (all_rows, all_cols)),
            shape=(user_count + item_count, user_count + item_count),
            dtype=np.float32
        ).tocsr()

        rowsum = np.array(adj_mat.sum(axis=1)).flatten() + 1e-7
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
        norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt)
        return norm_adj.tocsr()

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.lambda_cl = args.lambda_cl
        self.temperature = args.temperature
        self.penalty_irm_coeff = args.penalty_irm_coeff
        self.irm_mode = args.irm_mode
        self.reg_coeff = args.reg_coeff
        self.use_rrm = args.use_rrm
        self.use_orm = args.use_orm
        self.behaviors = corpus.behaviors

        self._define_params(corpus)
        self._cached_user_embs = None
        self._cached_item_embs = None

    def _define_params(self, corpus):
        self.user_embedding = nn.Embedding(self.user_num, self.emb_size, padding_idx=0)
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        with torch.no_grad():
            self.user_embedding.weight[0].zero_()
            self.item_embedding.weight[0].zero_()

        if self.irm_mode == 'v1':
            self.dummy_w = nn.Parameter(torch.ones(1))

        self.behavior_gcns = nn.ModuleDict()
        for b in self.behaviors:
            norm_adj = self.build_adjmat(self.user_num, self.item_num, corpus.behavior_clicked_set[b])
            self.behavior_gcns[b] = BehaviorLightGCN(
                self.user_num, self.item_num, norm_adj, self.n_layers, self.device
            )

    def gcn_propagate(self):
        user_id_emb = self.user_embedding.weight
        item_id_emb = self.item_embedding.weight
        user_embs_list, item_embs_list = [], []
        for b in self.behaviors:
            u_e, i_e = self.behavior_gcns[b](user_id_emb, item_id_emb)
            user_embs_list.append(u_e)
            item_embs_list.append(i_e)

        # [n_users, n_behaviors, emb_size], [n_items, n_behaviors, emb_size]
        all_user_embs = torch.stack(user_embs_list, dim=1)
        all_item_embs = torch.stack(item_embs_list, dim=1)
        final_user_embs, final_item_embs = self.fuse_behaviors(all_user_embs, all_item_embs)
        return all_user_embs, all_item_embs, final_user_embs, final_item_embs

    def fuse_behaviors(self, all_user_embs, all_item_embs):
        """Standard RMBRec equal-weight mean fusion across behaviors."""
        return all_user_embs.mean(dim=1), all_item_embs.mean(dim=1)

    def compute_rrm_loss(self, all_user_embs, all_item_embs, unique_users, unique_items):
        """Target-anchored symmetric InfoNCE contrastive loss (RRM)."""
        if len(self.behaviors) <= 1 or unique_users.numel() <= 1:
            return torch.tensor(0.0, device=all_user_embs.device)

        anchor_idx = len(self.behaviors) - 1
        anchor_embs = F.normalize(all_user_embs[unique_users, anchor_idx], dim=-1)
        labels = torch.arange(anchor_embs.shape[0], device=anchor_embs.device)

        total_cl = torch.tensor(0.0, device=all_user_embs.device)
        n_aux = len(self.behaviors) - 1
        for i in range(n_aux):
            other_embs = F.normalize(all_user_embs[unique_users, i], dim=-1)
            sim = torch.matmul(anchor_embs, other_embs.T) / self.temperature
            loss_a2o = F.cross_entropy(sim, labels)
            loss_o2a = F.cross_entropy(sim.T, labels)
            total_cl = total_cl + 0.5 * (loss_a2o + loss_o2a)
        return total_cl / float(n_aux)

    def compute_orm_penalty(self, behavior_losses):
        if len(behavior_losses) <= 1:
            return torch.tensor(0.0, device=self.user_embedding.weight.device)
        if self.irm_mode == 'rex':
            return torch.var(torch.stack(behavior_losses, dim=0), unbiased=False)
        elif self.irm_mode == 'v1':
            penalty = torch.tensor(0.0, device=self.user_embedding.weight.device)
            for b_loss in behavior_losses:
                grad_w = torch.autograd.grad(
                    b_loss, self.dummy_w, create_graph=True, retain_graph=True
                )[0]
                penalty = penalty + torch.norm(grad_w, p=2) ** 2
            return penalty
        elif self.irm_mode == 'v2':
            grads = []
            for b_loss in behavior_losses:
                g = torch.autograd.grad(
                    b_loss, self.user_embedding.weight, create_graph=True, retain_graph=True
                )[0]
                grads.append(g.flatten())
            grad_mat = torch.stack(grads, dim=0)
            return torch.var(grad_mat, dim=0, unbiased=False).mean()
        return torch.tensor(0.0, device=self.user_embedding.weight.device)

    def forward(self, feed_dict):
        self.check_list = []
        users = feed_dict['user_id'].long()
        items = feed_dict['item_id'].long()

        if self.training:
            self._cached_user_embs = None
            self._cached_item_embs = None
            all_user_embs, all_item_embs, final_user_embs, final_item_embs = self.gcn_propagate()
        else:
            if self._cached_user_embs is None:
                with torch.no_grad():
                    _, _, final_user_embs, final_item_embs = self.gcn_propagate()
                    self._cached_user_embs = final_user_embs
                    self._cached_item_embs = final_item_embs
            final_user_embs = self._cached_user_embs
            final_item_embs = self._cached_item_embs

        u_embed = final_user_embs[users]        # [B, D]
        i_embed = final_item_embs[items]        # [B, K, D]
        prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)

        out_dict = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

        if self.training:
            # Per-behavior BPR losses for ORM + L2 reg
            behavior_losses = []
            reg_loss = torch.tensor(0.0, device=users.device)
            b_pos_all = feed_dict['beh_pos_items'].long()  # [B, n_beh]
            b_neg_all = feed_dict['beh_neg_items'].long()  # [B, n_beh]

            for b_idx in range(len(self.behaviors)):
                pos_b = b_pos_all[:, b_idx]
                neg_b = b_neg_all[:, b_idx]
                valid = pos_b > 0
                if valid.sum() == 0:
                    continue
                u_v = users[valid]
                p_v = pos_b[valid]
                n_v = neg_b[valid]
                uf = all_user_embs[u_v, b_idx]
                pf = all_item_embs[p_v, b_idx]
                nf = all_item_embs[n_v, b_idx]
                pos_s = (uf * pf).sum(dim=-1)
                neg_s = (uf * nf).sum(dim=-1)
                b_bpr = F.softplus(-(pos_s - neg_s)).mean()
                if self.irm_mode == 'v1':
                    b_bpr = b_bpr * self.dummy_w
                behavior_losses.append(b_bpr)
                reg_loss = reg_loss + 0.5 * (
                    uf.norm(2).pow(2) + pf.norm(2).pow(2) + nf.norm(2).pow(2)
                ) / float(valid.sum())

            if self.use_rrm:
                unique_users = torch.unique(users)
                unique_items = torch.unique(items[:, 0])
                cl_loss = self.compute_rrm_loss(all_user_embs, all_item_embs, unique_users, unique_items)
            else:
                cl_loss = torch.tensor(0.0, device=users.device)

            if self.use_orm and len(behavior_losses) > 1:
                orm_loss = self.compute_orm_penalty(behavior_losses)
            else:
                orm_loss = torch.tensor(0.0, device=users.device)

            out_dict['cl_loss'] = cl_loss
            out_dict['orm_loss'] = orm_loss
            out_dict['reg_loss'] = reg_loss
            self._last_all_u = all_user_embs
            self._last_all_i = all_item_embs

        return out_dict

    def loss(self, out_dict):
        main_loss = super().loss(out_dict)
        total = main_loss
        if 'cl_loss' in out_dict and self.use_rrm:
            total = total + self.lambda_cl * out_dict['cl_loss']
        if 'orm_loss' in out_dict and self.use_orm:
            total = total + self.penalty_irm_coeff * out_dict['orm_loss']
        if 'reg_loss' in out_dict:
            total = total + self.reg_coeff * out_dict['reg_loss']
        return total

    class Dataset(GeneralModel.Dataset):
        def actions_before_epoch(self):
            super().actions_before_epoch()
            # Pre-sample per-behavior (pos, neg) items for each training instance
            n_inst = len(self)
            n_beh = len(self.corpus.behaviors)
            beh_pos = np.zeros((n_inst, n_beh), dtype=np.int64)
            beh_neg = np.zeros((n_inst, n_beh), dtype=np.int64)

            users = self.data['user_id']
            target_items = self.data['item_id']
            target_negs = self.data['neg_items']
            n_items = self.corpus.n_items

            for b_idx, b in enumerate(self.corpus.behaviors):
                if b_idx == n_beh - 1:
                    # Target behavior reuses the exact (pos, neg) of this training instance
                    beh_pos[:, b_idx] = target_items
                    beh_neg[:, b_idx] = target_negs[:, 0]
                else:
                    b_list_map = self.corpus.behavior_clicked_list[b]
                    all_clicked = self.corpus.all_behavior_clicked_set
                    rand_negs = np.random.randint(1, n_items, size=n_inst)
                    for i, u in enumerate(users):
                        u_items = b_list_map.get(u, None)
                        if u_items:
                            beh_pos[i, b_idx] = u_items[np.random.randint(0, len(u_items))]
                            neg = rand_negs[i]
                            u_all = all_clicked[u]
                            while neg in u_all:
                                neg = np.random.randint(1, n_items)
                            beh_neg[i, b_idx] = neg

            self.data['beh_pos_items'] = beh_pos
            self.data['beh_neg_items'] = beh_neg

        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            if self.phase == 'train':
                feed_dict['beh_pos_items'] = self.data['beh_pos_items'][index]
                feed_dict['beh_neg_items'] = self.data['beh_neg_items'][index]
            return feed_dict
