"""BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations
from Transformer (Sun et al., CIKM 2019).

Faithful implementation with:
  - Bidirectional Transformer encoder (2 layers, 2 heads, GELU, Pre-LN).
  - Cloze (Masked Item Prediction) Full Cross-Entropy strictly over in-graph warm items.
  - Mix of random Cloze masking (`mask_prob=0.2`) and last-item-only masking
    (`last_mask_prob=0.2`, following Sun et al.) to align training with inference.
  - Inference appends `[MASK]` at the rightmost position and scores via tied embeddings.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseRecommender
from src.models.sequential.sasrec import PreLNTransformerBlock


class BERT4Rec(BaseRecommender):
    """Bidirectional Transformer Sequential Recommender (Cloze / MLM Full CE)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        in_graph_items: np.ndarray,
        emb_dim: int = 64,
        max_len: int = 50,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(num_users, num_items, emb_dim)
        self.max_len = int(max_len)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.dropout_rate = float(dropout)
        self.mask_token_id = self.num_items + 1

        # Token 0 = [PAD], 1..num_items = items, num_items+1 = [MASK]
        self.item_emb = nn.Embedding(self.num_items + 2, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_len, emb_dim)
        self.emb_ln = nn.LayerNorm(emb_dim)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    emb_dim=emb_dim,
                    n_heads=n_heads,
                    ffn_mult=4,
                    dropout=dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(emb_dim)

        # Output projection head with tied item embeddings
        self.out_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
        )

        in_graph_tokens = torch.as_tensor(in_graph_items, dtype=torch.long) + 1
        self.register_buffer("in_graph_tokens", in_graph_tokens)

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.padding_idx is not None:
                    with torch.no_grad():
                        mod.weight[mod.padding_idx].zero_()
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        """Encode left-padded bidirectional sequence [B, L] -> [B, L, d]."""
        bsz, seq_len = seq.shape
        dev = seq.device
        valid = seq != 0  # [B, L] (both real items and [MASK] are valid)
        valid_f = valid.unsqueeze(-1).to(self.item_emb.weight.dtype)

        pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
        x = self.item_emb(seq) + self.pos_emb(pos_ids)
        x = self.emb_drop(self.emb_ln(x)) * valid_f

        eye = torch.eye(seq_len, dtype=torch.bool, device=dev).unsqueeze(0)
        # Bidirectional: every valid query attends to all valid keys; pad attends to self
        allow = valid.unsqueeze(1).expand(-1, seq_len, -1) | eye
        attn_mask = allow.unsqueeze(1)  # [B, 1, L, L]

        for blk in self.blocks:
            x = blk(x, attn_mask, valid_f)
        return self.final_ln(x) * valid_f

    def compute_cloze_loss(
        self,
        masked_seq: torch.Tensor,
        tgt_local: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Cloze Masked Language Model CE strictly over in-graph warm items.

        Args:
            masked_seq: [B, L] left-padded sequence with [MASK] tokens
            tgt_local: [B, L] local warm-item index at masked positions, -100 elsewhere
        """
        h = self.encode_sequence(masked_seq)  # [B, L, d]
        mask = tgt_local != -100
        h_masked = h[mask]
        t_masked = tgt_local[mask]
        if h_masked.numel() == 0:
            return h.sum() * 0.0

        proj = self.out_head(h_masked)  # [N_masked, d]
        warm_embs = self.item_emb.weight[self.in_graph_tokens]  # [V_warm, d]
        logits = torch.matmul(proj, warm_embs.T)
        return F.cross_entropy(logits, t_masked)

    @torch.no_grad()
    def get_user_item_embeddings(
        self,
        dataset,
        device: torch.device,
        user_seqs: List[np.ndarray] | None = None,
        batch_size: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append [MASK] to each user's history and encode the masked next-item vector."""
        self.eval()
        if user_seqs is None:
            user_seqs = dataset.build_user_sequences()

        pad_mat = np.zeros((self.num_users, self.max_len), dtype=np.int64)
        hist_cap = self.max_len - 1
        for u, seq in enumerate(user_seqs):
            if len(seq) > 0:
                tail = seq[-hist_cap:] + 1
                pad_mat[u, -1 - len(tail) : -1] = tail
            pad_mat[u, -1] = self.mask_token_id

        u_chunks = []
        for s in range(0, self.num_users, batch_size):
            batch_seq = torch.from_numpy(pad_mat[s : s + batch_size]).to(device)
            h = self.encode_sequence(batch_seq)
            u_chunks.append(self.out_head(h[:, -1, :]))
        u_all = torch.cat(u_chunks, dim=0)
        i_all = self.item_emb.weight[1 : self.num_items + 1]
        return u_all, i_all

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError("Use `compute_cloze_loss` for sequential Cloze training.")
