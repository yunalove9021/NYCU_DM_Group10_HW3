"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

Reference: He et al., SIGIR 2020.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.data.steam_dataset import SteamDataset
from src.models.base import BaseRecommender, bpr_loss, l2_reg_loss


class LightGCN(BaseRecommender):
    """Multi-layer Light Graph Convolution Network optimized with BPR loss."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        l2_reg: float = 1e-4,
    ) -> None:
        super().__init__(num_users, num_items, emb_dim)
        self.n_layers = int(n_layers)
        self.l2_reg = float(l2_reg)
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def get_user_item_embeddings(
        self, dataset: SteamDataset, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_adj = dataset.get_norm_adj(device)
        ego = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        all_layers = [ego]
        x = ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(norm_adj, x)
            all_layers.append(x)
        final_emb = torch.stack(all_layers, dim=0).mean(dim=0)
        u_all, i_all = torch.split(final_emb, [self.num_users, self.num_items], dim=0)
        return u_all, i_all

    def compute_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        edge_indices: torch.Tensor,
        dataset: SteamDataset,
    ) -> Dict[str, torch.Tensor]:
        u_all, i_all = self.get_user_item_embeddings(dataset, users.device)
        u_e = u_all[users]
        pos_e = i_all[pos_items]
        neg_e = i_all[neg_items]

        loss_bpr = bpr_loss(u_e, pos_e, neg_e)
        loss_reg = self.l2_reg * l2_reg_loss(
            self.user_emb(users), self.item_emb(pos_items), self.item_emb(neg_items)
        )
        return {"loss": loss_bpr + loss_reg, "bpr": loss_bpr, "reg": loss_reg}
