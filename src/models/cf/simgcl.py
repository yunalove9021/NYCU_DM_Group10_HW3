"""SimGCL: Simple Graph Contrastive Learning for Recommendation.

Reference: Yu et al., SIGIR 2022.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.steam_dataset import SteamDataset
from src.models.base import BaseRecommender, bpr_loss, infonce_loss, l2_reg_loss


class SimGCL(BaseRecommender):
    """LightGCN with augmentation-free uniform-noise contrastive learning."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        l2_reg: float = 1e-4,
        eps: float = 0.1,
        cl_weight: float = 0.2,
        cl_temp: float = 0.2,
    ) -> None:
        super().__init__(num_users, num_items, emb_dim)
        self.n_layers = int(n_layers)
        self.l2_reg = float(l2_reg)
        self.eps = float(eps)
        self.cl_weight = float(cl_weight)
        self.cl_temp = float(cl_temp)

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def _propagate(
        self, norm_adj: torch.Tensor, perturbed: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        x = ego
        layers = []
        for _ in range(self.n_layers):
            x = torch.sparse.mm(norm_adj, x)
            if perturbed:
                random_noise = torch.rand_like(x)
                x = x + torch.sign(x) * F.normalize(random_noise, dim=-1) * self.eps
            layers.append(x)
        final_emb = torch.stack(layers, dim=0).mean(dim=0)
        return torch.split(final_emb, [self.num_users, self.num_items], dim=0)

    def get_user_item_embeddings(
        self, dataset: SteamDataset, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_adj = dataset.get_norm_adj(device)
        return self._propagate(norm_adj, perturbed=False)

    def compute_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        edge_indices: torch.Tensor,
        dataset: SteamDataset,
    ) -> Dict[str, torch.Tensor]:
        norm_adj = dataset.get_norm_adj(users.device)
        u_all, i_all = self._propagate(norm_adj, perturbed=False)
        loss_bpr = bpr_loss(u_all[users], i_all[pos_items], i_all[neg_items])

        u_v1, i_v1 = self._propagate(norm_adj, perturbed=True)
        u_v2, i_v2 = self._propagate(norm_adj, perturbed=True)

        uniq_u = torch.unique(users)
        uniq_i = torch.unique(pos_items)
        loss_cl_u = infonce_loss(u_v1[uniq_u], u_v2[uniq_u], temperature=self.cl_temp)
        loss_cl_i = infonce_loss(i_v1[uniq_i], i_v2[uniq_i], temperature=self.cl_temp)
        loss_cl = self.cl_weight * (loss_cl_u + loss_cl_i)

        loss_reg = self.l2_reg * l2_reg_loss(
            self.user_emb(users), self.item_emb(pos_items), self.item_emb(neg_items)
        )
        return {
            "loss": loss_bpr + loss_cl + loss_reg,
            "bpr": loss_bpr,
            "cl": loss_cl,
            "reg": loss_reg,
        }
