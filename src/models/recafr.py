"""ReCAFR: Review-centric Contrastive Alignment Framework for Recommendation.

Reference: Dong, Fang, and Lauw, WSDM 2025.
Pluggable contrastive alignment wrapper for graph CF backbones (LightGCN, SimGCL):
  - Review-Augmented Contrastive Learning (disjoint 2-view denoising: L_rev)
  - Cross-space Alignment Contrastive Learning (L_align)
  - Missing-review robustness: entities without reviews are masked out cleanly
  - Zero inference overhead: pure collaborative dot product at test time
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.steam_dataset import SteamDataset
from src.models.base import BaseRecommender, infonce_loss, l2_reg_loss


class ReCAFR(BaseRecommender):
    """Review-centric Contrastive Alignment Framework wrapping a CF backbone."""

    def __init__(
        self,
        backbone: BaseRecommender,
        dataset: SteamDataset,
        lambda_rev: float = 0.5,
        lambda_align: float = 0.5,
        cl_temp: float = 0.2,
        l2_reg: float = 1e-4,
        use_text_init: bool = True,
        use_user_cl: bool = True,
        use_item_cl: bool = True,
        view_mode: str = "mlp",
        init_scale: float = 0.1,
        view_seed: int = 42,
    ) -> None:
        super().__init__(dataset.num_users, dataset.num_items, backbone.emb_dim)
        self.backbone = backbone
        self.text_dim = dataset.text_dim
        self.lambda_rev = float(lambda_rev)
        self.lambda_align = float(lambda_align)
        self.cl_temp = float(cl_temp)
        self.l2_reg = float(l2_reg)
        self.use_text_init = bool(use_text_init)
        self.use_user_cl = bool(use_user_cl)
        self.use_item_cl = bool(use_item_cl)
        self.view_mode = str(view_mode).lower()

        svd_proj = dataset.compute_svd_projection(self.emb_dim, target_std=init_scale)

        if self.use_text_init and hasattr(self.backbone, "user_emb") and hasattr(self.backbone, "item_emb"):
            u_init = (dataset.user_mean_review @ svd_proj).astype(np.float32)
            i_init = (dataset.item_mean_review @ svd_proj).astype(np.float32)
            with torch.no_grad():
                self.backbone.user_emb.weight.copy_(torch.from_numpy(u_init))
                self.backbone.item_emb.weight.copy_(torch.from_numpy(i_init))

        views = dataset.build_recafr_views(seed=view_seed)
        self.u_has_two_cpu = torch.from_numpy(views["u_has_two_views"])
        self.u_has_any_cpu = torch.from_numpy(views["u_has_any_review"])
        self.i_has_two_cpu = torch.from_numpy(views["i_has_two_views"])
        self.i_has_any_cpu = torch.from_numpy(views["i_has_any_review"])

        if self.view_mode == "mlp":
            self.u_v1_cpu = torch.from_numpy(views["u_view1"])
            self.u_v2_cpu = torch.from_numpy(views["u_view2"])
            self.i_v1_cpu = torch.from_numpy(views["i_view1"])
            self.i_v2_cpu = torch.from_numpy(views["i_view2"])

            self.u_view_lin = nn.Linear(self.text_dim, self.emb_dim, bias=False)
            self.i_view_lin = nn.Linear(self.text_dim, self.emb_dim, bias=False)
            with torch.no_grad():
                self.u_view_lin.weight.copy_(torch.from_numpy(svd_proj.T))
                self.i_view_lin.weight.copy_(torch.from_numpy(svd_proj.T))

            self.u_view_mlp = nn.Sequential(
                nn.Linear(self.emb_dim, self.emb_dim),
                nn.ReLU(),
                nn.Linear(self.emb_dim, self.emb_dim),
            )
            self.i_view_mlp = nn.Sequential(
                nn.Linear(self.emb_dim, self.emb_dim),
                nn.ReLU(),
                nn.Linear(self.emb_dim, self.emb_dim),
            )
        elif self.view_mode == "embedding":
            self.u_v1_emb = nn.Embedding(self.num_users, self.emb_dim)
            self.u_v2_emb = nn.Embedding(self.num_users, self.emb_dim)
            self.i_v1_emb = nn.Embedding(self.num_items, self.emb_dim)
            self.i_v2_emb = nn.Embedding(self.num_items, self.emb_dim)
            with torch.no_grad():
                self.u_v1_emb.weight.copy_(torch.from_numpy((views["u_view1"] @ svd_proj).astype(np.float32)))
                self.u_v2_emb.weight.copy_(torch.from_numpy((views["u_view2"] @ svd_proj).astype(np.float32)))
                self.i_v1_emb.weight.copy_(torch.from_numpy((views["i_view1"] @ svd_proj).astype(np.float32)))
                self.i_v2_emb.weight.copy_(torch.from_numpy((views["i_view2"] @ svd_proj).astype(np.float32)))
        else:
            raise ValueError(f"Unsupported view_mode='{view_mode}'. Choose 'mlp' or 'embedding'.")

    def _get_user_views(self, user_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.view_mode == "mlp":
            dev = user_ids.device
            idx_cpu = user_ids.detach().cpu()
            raw1 = self.u_v1_cpu[idx_cpu].to(dev, non_blocking=True)
            raw2 = self.u_v2_cpu[idx_cpu].to(dev, non_blocking=True)
            base1 = self.u_view_lin(raw1)
            base2 = self.u_view_lin(raw2)
            return base1 + self.u_view_mlp(base1), base2 + self.u_view_mlp(base2)
        return self.u_v1_emb(user_ids), self.u_v2_emb(user_ids)

    def _get_item_views(self, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.view_mode == "mlp":
            dev = item_ids.device
            idx_cpu = item_ids.detach().cpu()
            raw1 = self.i_v1_cpu[idx_cpu].to(dev, non_blocking=True)
            raw2 = self.i_v2_cpu[idx_cpu].to(dev, non_blocking=True)
            base1 = self.i_view_lin(raw1)
            base2 = self.i_view_lin(raw2)
            return base1 + self.i_view_mlp(base1), base2 + self.i_view_mlp(base2)
        return self.i_v1_emb(item_ids), self.i_v2_emb(item_ids)

    def get_user_item_embeddings(
        self, dataset: SteamDataset, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure collaborative inference using primary embeddings e_u and e_i."""
        return self.backbone.get_user_item_embeddings(dataset, device)

    def compute_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        edge_indices: torch.Tensor,
        dataset: SteamDataset,
    ) -> Dict[str, torch.Tensor]:
        dev = users.device

        cf_dict = self.backbone.compute_loss(users, pos_items, neg_items, edge_indices, dataset)
        loss_cf = cf_dict["loss"]

        u_all, i_all = self.backbone.get_user_item_embeddings(dataset, dev)

        loss_rev_u = torch.tensor(0.0, device=dev)
        loss_rev_i = torch.tensor(0.0, device=dev)
        loss_align_u = torch.tensor(0.0, device=dev)
        loss_align_i = torch.tensor(0.0, device=dev)

        if self.use_user_cl:
            uniq_u = torch.unique(users)
            uniq_u_cpu = uniq_u.detach().cpu()

            two_mask_u = self.u_has_two_cpu[uniq_u_cpu].to(dev)
            valid_rev_u = uniq_u[two_mask_u]
            if valid_rev_u.numel() >= 2:
                h_u1, h_u2 = self._get_user_views(valid_rev_u)
                loss_rev_u = infonce_loss(h_u1, h_u2, temperature=self.cl_temp)

            any_mask_u = self.u_has_any_cpu[uniq_u_cpu].to(dev)
            valid_align_u = uniq_u[any_mask_u]
            if valid_align_u.numel() >= 2:
                h_u1_a, h_u2_a = self._get_user_views(valid_align_u)
                pick = (torch.rand(valid_align_u.shape[0], 1, device=dev) > 0.5).float()
                h_u = pick * h_u1_a + (1.0 - pick) * h_u2_a
                loss_align_u = infonce_loss(u_all[valid_align_u], h_u, temperature=self.cl_temp)

        if self.use_item_cl:
            uniq_i = torch.unique(pos_items)
            uniq_i_cpu = uniq_i.detach().cpu()

            two_mask_i = self.i_has_two_cpu[uniq_i_cpu].to(dev)
            valid_rev_i = uniq_i[two_mask_i]
            if valid_rev_i.numel() >= 2:
                h_i1, h_i2 = self._get_item_views(valid_rev_i)
                loss_rev_i = infonce_loss(h_i1, h_i2, temperature=self.cl_temp)

            any_mask_i = self.i_has_any_cpu[uniq_i_cpu].to(dev)
            valid_align_i = uniq_i[any_mask_i]
            if valid_align_i.numel() >= 2:
                h_i1_a, h_i2_a = self._get_item_views(valid_align_i)
                pick = (torch.rand(valid_align_i.shape[0], 1, device=dev) > 0.5).float()
                h_i = pick * h_i1_a + (1.0 - pick) * h_i2_a
                loss_align_i = infonce_loss(i_all[valid_align_i], h_i, temperature=self.cl_temp)

        loss_rev = self.lambda_rev * (loss_rev_u + loss_rev_i)
        loss_align = self.lambda_align * (loss_align_u + loss_align_i)

        loss_view_reg = torch.tensor(0.0, device=dev)
        if self.view_mode == "embedding" and self.l2_reg > 0.0:
            loss_view_reg = self.l2_reg * l2_reg_loss(
                self.u_v1_emb(users),
                self.u_v2_emb(users),
                self.i_v1_emb(pos_items),
                self.i_v2_emb(pos_items),
            )

        return {
            "loss": loss_cf + loss_rev + loss_align + loss_view_reg,
            "cf": loss_cf,
            "rev": loss_rev,
            "align": loss_align,
        }
