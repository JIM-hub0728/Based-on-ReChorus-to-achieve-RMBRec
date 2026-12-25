# -*- coding: UTF-8 -*-
"""
RMBRecPlus (RMBRec+): Target-Anchored Cosine-Adaptive Multi-Behavior Recommendation
Innovative extension of RMBRec (WWW 2026) with two synergistic modules:

1. Target-Anchored Cosine Attention Fusion (TACAF):
   Replaces equal-weight mean pooling across behaviors with a lightweight,
   overfitting-free cosine attention mechanism anchored on the target behavior:
       alpha_{u,b} = softmax((sg(cos(e_u^(T), e_u^(b))) + tanh(w_b)) / fusion_temp)
   adaptively weighting each behavior per user/item with only 2*|B| extra parameters.

2. Alignment-Aware Dual-Side Robustness (AD-RRM + Aligned Aux Supervision):
   - Extends user-only RRM to both user and item representations, weighting each
     auxiliary behavior's InfoNCE pull by its stop-gradient alignment confidence.
   - Incorporates alignment-weighted auxiliary BPR supervision (`aux_bpr_weight`)
     so informative auxiliary behaviors directly enrich sparse user/item embeddings
     while noisy behaviors are suppressed.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.general.RMBRec import RMBRec


class RMBRecPlus(RMBRec):
    reader = 'MBReader'
    runner = 'BaseRunner'
    extra_log_args = [
        'emb_size', 'n_layers', 'lambda_cl', 'penalty_irm_coeff',
        'item_cl_weight', 'aux_bpr_weight', 'fusion_temp', 'use_tabf', 'use_dual_cl'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = RMBRec.parse_model_args(parser)
        parser.add_argument('--item_cl_weight', type=float, default=0.15,
                            help='Relative weight of item-side target-anchored contrastive loss.')
        parser.add_argument('--aux_bpr_weight', type=float, default=0.15,
                            help='Weight of alignment-weighted auxiliary behavior BPR supervision.')
        parser.add_argument('--fusion_temp', type=float, default=2.5,
                            help='Softmax temperature for Target-Anchored Cosine Attention Fusion.')
        parser.add_argument('--use_tabf', type=int, default=1,
                            help='Enable Target-Anchored Cosine Attention Fusion (1: on, 0: mean pooling).')
        parser.add_argument('--use_dual_cl', type=int, default=1,
                            help='Enable Alignment-Aware Dual-Side RRM + Aux Supervision (1: on, 0: original RRM).')
        return parser

    def __init__(self, args, corpus):
        self.item_cl_weight = args.item_cl_weight
        self.aux_bpr_weight = args.aux_bpr_weight
        self.fusion_temp = args.fusion_temp
        self.use_tabf = args.use_tabf
        self.use_dual_cl = args.use_dual_cl
        super().__init__(args, corpus)

        if self.use_tabf:
            self.beh_bias_u = nn.Parameter(torch.zeros(len(self.behaviors)))
            self.beh_bias_i = nn.Parameter(torch.zeros(len(self.behaviors)))
            self.last_user_attn = None
            self.last_item_attn = None

    def _cosine_adaptive_fuse(self, all_embs, beh_bias):
        # all_embs: [N, B, D]
        with torch.no_grad():
            norm_embs = F.normalize(all_embs, dim=-1)
            target_norm = norm_embs[:, -1:, :]  # [N, 1, D]
            cos_sim = (norm_embs * target_norm).sum(dim=-1)  # [N, B]
        logits = (cos_sim + torch.tanh(beh_bias).unsqueeze(0)) / self.fusion_temp
        attn = F.softmax(logits, dim=-1)  # [N, B]
        fused = (attn.unsqueeze(-1) * all_embs).sum(dim=1)  # [N, D]
        return fused, attn

    def fuse_behaviors(self, all_user_embs, all_item_embs):
        if not self.use_tabf:
            return super().fuse_behaviors(all_user_embs, all_item_embs)
        final_u, u_attn = self._cosine_adaptive_fuse(all_user_embs, self.beh_bias_u)
        final_i, i_attn = self._cosine_adaptive_fuse(all_item_embs, self.beh_bias_i)
        self.last_user_attn = u_attn.detach().mean(dim=0)
        self.last_item_attn = i_attn.detach().mean(dim=0)
        return final_u, final_i

    def actions_after_train(self):
        if self.use_tabf and self.last_user_attn is not None:
            u_w = {b: round(float(w), 4) for b, w in zip(self.behaviors, self.last_user_attn.cpu().tolist())}
            i_w = {b: round(float(w), 4) for b, w in zip(self.behaviors, self.last_item_attn.cpu().tolist())}
            logging.info(f'[RMBRecPlus] Learned User Behavior Fusion Weights: {u_w}')
            logging.info(f'[RMBRecPlus] Learned Item Behavior Fusion Weights: {i_w}')

    def _aligned_infonce(self, all_embs, unique_ids):
        if len(self.behaviors) <= 1 or unique_ids.numel() <= 1:
            return torch.tensor(0.0, device=all_embs.device)

        anchor_idx = len(self.behaviors) - 1
        anchor_embs = F.normalize(all_embs[unique_ids, anchor_idx], dim=-1)
        labels = torch.arange(anchor_embs.shape[0], device=anchor_embs.device)

        total_cl = torch.tensor(0.0, device=all_embs.device)
        n_aux = len(self.behaviors) - 1
        for i in range(n_aux):
            other_embs = F.normalize(all_embs[unique_ids, i], dim=-1)
            with torch.no_grad():
                cos_sim = (anchor_embs * other_embs).sum(dim=-1).mean()
                align_conf = torch.clamp((cos_sim + 1.0) * 0.5, min=0.2, max=1.0)
            sim = torch.matmul(anchor_embs, other_embs.T) / self.temperature
            loss_a2o = F.cross_entropy(sim, labels)
            loss_o2a = F.cross_entropy(sim.T, labels)
            total_cl = total_cl + align_conf * 0.5 * (loss_a2o + loss_o2a)
        return total_cl / float(n_aux)

    def compute_rrm_loss(self, all_user_embs, all_item_embs, unique_users, unique_items):
        if not self.use_dual_cl:
            return super().compute_rrm_loss(all_user_embs, all_item_embs, unique_users, unique_items)
        cl_u = self._aligned_infonce(all_user_embs, unique_users)
        cl_i = self._aligned_infonce(all_item_embs, unique_items)
        return cl_u + self.item_cl_weight * cl_i

    def forward(self, feed_dict):
        out_dict = super().forward(feed_dict)
        if self.training and self.use_dual_cl and self.aux_bpr_weight > 0:
            # Compute alignment-weighted auxiliary BPR loss using per-behavior embeddings
            users = feed_dict['user_id'].long()
            b_pos_all = feed_dict['beh_pos_items'].long()
            b_neg_all = feed_dict['beh_neg_items'].long()
            all_u, all_i = self._last_all_u, self._last_all_i
            anchor_u = F.normalize(all_u[users, -1], dim=-1)
            aux_bpr = torch.tensor(0.0, device=users.device)
            n_aux = len(self.behaviors) - 1
            for b_idx in range(n_aux):
                pos_b = b_pos_all[:, b_idx]
                neg_b = b_neg_all[:, b_idx]
                valid = pos_b > 0
                if valid.sum() == 0:
                    continue
                uf = all_u[users[valid], b_idx]
                pf = all_i[pos_b[valid], b_idx]
                nf = all_i[neg_b[valid], b_idx]
                with torch.no_grad():
                    cos_b = (anchor_u[valid] * F.normalize(uf, dim=-1)).sum(dim=-1)
                    w_b = torch.clamp((cos_b + 1.0) * 0.5, min=0.1, max=1.0)
                b_loss = (w_b * F.softplus(-((uf * pf).sum(dim=-1) - (uf * nf).sum(dim=-1)))).mean()
                aux_bpr = aux_bpr + b_loss
            out_dict['aux_bpr_loss'] = aux_bpr / max(1, n_aux)
        return out_dict

    def loss(self, out_dict):
        total = super().loss(out_dict)
        if 'aux_bpr_loss' in out_dict:
            total = total + self.aux_bpr_weight * out_dict['aux_bpr_loss']
        return total
