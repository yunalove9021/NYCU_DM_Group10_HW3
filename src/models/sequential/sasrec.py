"""SASRec: Self-Attentive Sequential Recommendation (Kang & McAuley, ICDM 2018).

Implemented with Full Softmax Cross-Entropy strictly over in-graph warm items
(Petrov & Macdonald, RecSys 2022/2023) so that:
  - Comparison against BERT4Rec (Full Softmax CE) is strictly apples-to-apples.
  - Zero future cold-start item leakage occurs in the softmax denominator.
  - Inference plugs directly into `evaluate_candidates` via `prepare_eval`.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import BaseRecommender


class PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block using PyTorch native SDPA."""

    def __init__(
        self,
        emb_dim: int,
        n_heads: int = 2,
        ffn_mult: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        assert emb_dim % n_heads == 0, "emb_dim must be divisible by n_heads"
        self.emb_dim = emb_dim
        self.n_heads = n_heads
        self.head_dim = emb_dim // n_heads
        self.dropout = float(dropout)

        self.ln1 = nn.LayerNorm(emb_dim)
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * ffn_mult, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, L, d]
            attn_mask: [B, 1, L, L] bool (True = attend, False = mask)
            valid_mask: [B, L, 1] float (1.0 for non-pad, 0.0 for pad)
        """
        bsz, seq_len, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, D_h]
        q = q.transpose(1, 2)  # [B, H, L, D_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.attn_drop(self.out_proj(attn_out))
        x = x * valid_mask

        x = x + self.ffn(self.ln2(x))
        x = x * valid_mask
        return x


class SASRec(BaseRecommender):
    """Unidirectional (causal) Self-Attentive Sequential Recommender with Full CE."""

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

        # Token 0 = [PAD], tokens 1..num_items = item_idx + 1
        self.item_emb = nn.Embedding(self.num_items + 1, emb_dim, padding_idx=0)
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

        # Strictly in-graph item token indices for zero-leakage full softmax CE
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
        """Encode left-padded 1-based item token sequence [B, L] -> [B, L, d]."""
        bsz, seq_len = seq.shape
        dev = seq.device
        valid = seq != 0  # [B, L]
        valid_f = valid.unsqueeze(-1).to(self.item_emb.weight.dtype)

        pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, -1)
        x = self.item_emb(seq) + self.pos_emb(pos_ids)
        x = self.emb_drop(self.emb_ln(x)) * valid_f

        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=dev))
        eye = torch.eye(seq_len, dtype=torch.bool, device=dev).unsqueeze(0)
        # Key j must be <= i and non-pad; pad query attends to itself to avoid all-False NaN
        allow = (causal.unsqueeze(0) & valid.unsqueeze(1)) | eye
        attn_mask = allow.unsqueeze(1)  # [B, 1, L, L]

        for blk in self.blocks:
            x = blk(x, attn_mask, valid_f)
        return self.final_ln(x) * valid_f

    def compute_seq_loss(
        self,
        inp_seq: torch.Tensor,
        tgt_local: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full Cross-Entropy loss strictly over in-graph warm items.

        Args:
            inp_seq: [B, L] left-padded 1-based input tokens (0 = PAD)
            tgt_local: [B, L] target indices in [0, num_in_graph - 1], -100 for ignored pads
        """
        h = self.encode_sequence(inp_seq)  # [B, L, d]
        mask = tgt_local != -100
        h_valid = h[mask]  # [N_valid, d]
        t_valid = tgt_local[mask]  # [N_valid]
        if h_valid.numel() == 0:
            return h.sum() * 0.0

        warm_embs = self.item_emb.weight[self.in_graph_tokens]  # [V_warm, d]
        logits = torch.matmul(h_valid, warm_embs.T)  # [N_valid, V_warm]
        return F.cross_entropy(logits, t_valid)

    @torch.no_grad()
    def get_user_item_embeddings(
        self,
        dataset,
        device: torch.device,
        user_seqs: List[np.ndarray] | None = None,
        batch_size: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute user sequence representations h_u and item embeddings e_i."""
        self.eval()
        if user_seqs is None:
            user_seqs = dataset.build_user_sequences()

        pad_mat = np.zeros((self.num_users, self.max_len), dtype=np.int64)
        for u, seq in enumerate(user_seqs):
            if len(seq) == 0:
                continue
            tail = seq[-self.max_len :] + 1  # 1-based tokens
            pad_mat[u, -len(tail) :] = tail

        u_chunks = []
        for s in range(0, self.num_users, batch_size):
            batch_seq = torch.from_numpy(pad_mat[s : s + batch_size]).to(device)
            h = self.encode_sequence(batch_seq)  # [B, L, d]
            u_chunks.append(h[:, -1, :])  # rightmost position = latest history item
        u_all = torch.cat(u_chunks, dim=0)
        i_all = self.item_emb.weight[1 : self.num_items + 1]
        return u_all, i_all

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError("Use `compute_seq_loss` for sequential training.")
