"""ReCAFRSeq: Review-centric Contrastive Alignment Framework for Sequential Transformers.

Extends ReCAFR (Dong et al., WSDM 2025) from static CF backbones to sequential
Transformer recommenders (`ReCAFR+SASRec` and `ReCAFR+BERT4Rec`):
  1. Leakage-free SVD review initialization of in-graph warm `item_emb` (cold items untouched).
  2. Disjoint 2-view Review-Augmented Contrastive Learning (L_rev^user + L_rev^item).
  3. Cross-space Alignment Contrastive Learning (L_align^user + L_align^item) aligning
     Transformer sequence user representations h_u and item embeddings e_i with reviews.
  4. Missing-review robustness: entities without reviews are strictly masked out
     (never imputed with dummy vectors).
  5. Zero inference overhead: inference delegates directly to the pure sequential backbone.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.base import BaseRecommender, infonce_loss
from src.models.sequential.bert4rec import BERT4Rec
from src.models.sequential.sasrec import SASRec


class ReCAFRSeq(BaseRecommender):
    """Model-agnostic ReCAFR wrapper for sequential backbones (SASRec / BERT4Rec)."""

    def __init__(
        self,
        backbone: SASRec | BERT4Rec,
        dataset,
        lambda_rev: float = 0.05,
        lambda_align: float = 0.05,
        cl_temp: float = 0.2,
        use_text_init: bool = True,
        use_user_cl: bool = True,
        use_item_cl: bool = True,
        init_scale: float = 0.02,
        view_seed: int = 42,
    ) -> None:
        super().__init__(dataset.num_users, dataset.num_items, backbone.emb_dim)
        self.backbone = backbone
        self.is_bert = isinstance(backbone, BERT4Rec)
        self.text_dim = int(dataset.text_dim)
        self.lambda_rev = float(lambda_rev)
        self.lambda_align = float(lambda_align)
        self.cl_temp = float(cl_temp)
        self.use_text_init = bool(use_text_init)
        self.use_user_cl = bool(use_user_cl)
        self.use_item_cl = bool(use_item_cl)

        # Leakage-free SVD projection strictly from current stage's training reviews
        svd_proj = dataset.compute_svd_projection(self.emb_dim, target_std=init_scale)

        # Initialize ONLY warm items that have reviews (leave PAD=0, cold items, [MASK] untouched)
        if self.use_text_init:
            warm_with_rev = np.array(
                [int(i) for i in dataset.in_graph_items if dataset.item_has_review[int(i)]],
                dtype=np.int64,
            )
            if len(warm_with_rev) > 0:
                i_init = (dataset.item_mean_review[warm_with_rev] @ svd_proj).astype(np.float32)
                with torch.no_grad():
                    # 1-based item tokens in SASRec / BERT4Rec
                    self.backbone.item_emb.weight[warm_with_rev + 1].copy_(
                        torch.from_numpy(i_init)
                    )

        # Disjoint 2-view review pools stored compactly in fp16 GPU buffers
        views = dataset.build_recafr_views(seed=view_seed)
        self.register_buffer("u_v1_buf", torch.from_numpy(views["u_view1"]).half())
        self.register_buffer("u_v2_buf", torch.from_numpy(views["u_view2"]).half())
        self.register_buffer("i_v1_buf", torch.from_numpy(views["i_view1"]).half())
        self.register_buffer("i_v2_buf", torch.from_numpy(views["i_view2"]).half())

        self.register_buffer("u_has_two_buf", torch.from_numpy(views["u_has_two_views"]))
        self.register_buffer("u_has_any_buf", torch.from_numpy(views["u_has_any_review"]))
        self.register_buffer("i_has_two_buf", torch.from_numpy(views["i_has_two_views"]))
        self.register_buffer("i_has_any_buf", torch.from_numpy(views["i_has_any_review"]))

        # SVD-residual semantic projection heads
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

    def _get_user_views(self, user_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw1 = self.u_v1_buf[user_ids].float()
        raw2 = self.u_v2_buf[user_ids].float()
        b1 = self.u_view_lin(raw1)
        b2 = self.u_view_lin(raw2)
        return b1 + self.u_view_mlp(b1), b2 + self.u_view_mlp(b2)

    def _get_item_views(self, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw1 = self.i_v1_buf[item_ids].float()
        raw2 = self.i_v2_buf[item_ids].float()
        b1 = self.i_view_lin(raw1)
        b2 = self.i_view_lin(raw2)
        return b1 + self.i_view_mlp(b1), b2 + self.i_view_mlp(b2)

    def _compute_recafr_cl(
        self,
        batch_users: torch.Tensor,
        user_repr: torch.Tensor,
        batch_item_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (loss_rev, loss_align) cleanly excluding entities without reviews."""
        dev = batch_users.device
        loss_rev_u = torch.tensor(0.0, device=dev)
        loss_rev_i = torch.tensor(0.0, device=dev)
        loss_align_u = torch.tensor(0.0, device=dev)
        loss_align_i = torch.tensor(0.0, device=dev)

        # User-side review CL & alignment CL
        if self.use_user_cl:
            if self.lambda_rev > 0.0:
                two_u = self.u_has_two_buf[batch_users]
                valid_rev_u = batch_users[two_u]
                if valid_rev_u.numel() >= 2:
                    h_u1, h_u2 = self._get_user_views(valid_rev_u)
                    loss_rev_u = infonce_loss(h_u1, h_u2, temperature=self.cl_temp)

            if self.lambda_align > 0.0:
                any_u = self.u_has_any_buf[batch_users]
                valid_align_u = batch_users[any_u]
                if valid_align_u.numel() >= 2:
                    h_u1_a, h_u2_a = self._get_user_views(valid_align_u)
                    pick = (torch.rand(valid_align_u.shape[0], 1, device=dev) > 0.5).float()
                    h_u = pick * h_u1_a + (1.0 - pick) * h_u2_a
                    loss_align_u = infonce_loss(
                        user_repr[any_u], h_u, temperature=self.cl_temp
                    )

        # Item-side review CL & alignment CL
        if self.use_item_cl and batch_item_ids.numel() >= 2:
            uniq_i = torch.unique(batch_item_ids)
            if self.lambda_rev > 0.0:
                two_i = self.i_has_two_buf[uniq_i]
                valid_rev_i = uniq_i[two_i]
                if valid_rev_i.numel() >= 2:
                    h_i1, h_i2 = self._get_item_views(valid_rev_i)
                    loss_rev_i = infonce_loss(h_i1, h_i2, temperature=self.cl_temp)

            if self.lambda_align > 0.0:
                any_i = self.i_has_any_buf[uniq_i]
                valid_align_i = uniq_i[any_i]
                if valid_align_i.numel() >= 2:
                    h_i1_a, h_i2_a = self._get_item_views(valid_align_i)
                    pick = (torch.rand(valid_align_i.shape[0], 1, device=dev) > 0.5).float()
                    h_i = pick * h_i1_a + (1.0 - pick) * h_i2_a
                    # 1-based item token indices in backbone.item_emb
                    e_i = self.backbone.item_emb.weight[valid_align_i + 1]
                    loss_align_i = infonce_loss(e_i, h_i, temperature=self.cl_temp)

        loss_rev = self.lambda_rev * (loss_rev_u + loss_rev_i)
        loss_align = self.lambda_align * (loss_align_u + loss_align_i)
        return loss_rev, loss_align

    def compute_sasrec_recafr_loss(
        self,
        batch_users: torch.Tensor,
        inp_seq: torch.Tensor,
        tgt_local: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Joint SASRec Full-CE + ReCAFR Review/Alignment CL loss."""
        assert not self.is_bert
        h = self.backbone.encode_sequence(inp_seq)  # [B, L, d]
        mask = tgt_local != -100
        h_valid = h[mask]
        t_valid = tgt_local[mask]
        if h_valid.numel() == 0:
            loss_seq = h.sum() * 0.0
        else:
            warm_embs = self.backbone.item_emb.weight[self.backbone.in_graph_tokens]
            logits = torch.matmul(h_valid, warm_embs.T)
            loss_seq = nn.functional.cross_entropy(logits, t_valid)

        # User representation = final causal hidden state; items = all non-pad tokens in batch
        u_repr = h[:, -1, :]
        valid_tokens = inp_seq[inp_seq > 0] - 1  # 0-based item_idx
        loss_rev, loss_align = self._compute_recafr_cl(batch_users, u_repr, valid_tokens)

        return {
            "loss": loss_seq + loss_rev + loss_align,
            "seq": loss_seq,
            "rev": loss_rev,
            "align": loss_align,
        }

    def compute_bert4rec_recafr_loss(
        self,
        batch_users: torch.Tensor,
        raw_seq: torch.Tensor,
        masked_seq: torch.Tensor,
        tgt_local: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Joint BERT4Rec Cloze Full-CE + ReCAFR Review/Alignment CL loss."""
        assert self.is_bert
        h = self.backbone.encode_sequence(masked_seq)  # [B, L, d]
        mask = tgt_local != -100
        h_masked = h[mask]
        t_masked = tgt_local[mask]
        if h_masked.numel() == 0:
            loss_seq = h.sum() * 0.0
        else:
            proj = self.backbone.out_head(h_masked)
            warm_embs = self.backbone.item_emb.weight[self.backbone.in_graph_tokens]
            logits = torch.matmul(proj, warm_embs.T)
            loss_seq = nn.functional.cross_entropy(logits, t_masked)

        # Sequence-level user representation in tied item space (mean-pooled valid positions)
        valid_f = (masked_seq != 0).unsqueeze(-1).to(h.dtype)
        pooled = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        u_repr = self.backbone.out_head(pooled)

        # Real 0-based item IDs appearing in the unmasked input sequences
        valid_tokens = raw_seq[raw_seq > 0] - 1
        loss_rev, loss_align = self._compute_recafr_cl(batch_users, u_repr, valid_tokens)

        return {
            "loss": loss_seq + loss_rev + loss_align,
            "seq": loss_seq,
            "rev": loss_rev,
            "align": loss_align,
        }

    @torch.no_grad()
    def get_user_item_embeddings(
        self, dataset, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-overhead pure sequential inference (reviews discarded at test time)."""
        return self.backbone.get_user_item_embeddings(dataset, device)

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError("Use `compute_sasrec_recafr_loss` or `compute_bert4rec_recafr_loss`.")
