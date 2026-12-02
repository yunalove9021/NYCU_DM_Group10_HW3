"""Shared base recommender interface and loss primitives (BPR, InfoNCE, L2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.steam_dataset import SteamDataset


def bpr_loss(
    u_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor
) -> torch.Tensor:
    """Pairwise Bayesian Personalized Ranking loss (Rendle et al., 2009)."""
    pos_scores = (u_emb * pos_emb).sum(dim=-1)
    neg_scores = (u_emb * neg_emb).sum(dim=-1)
    return -F.logsigmoid(pos_scores - neg_scores).mean()


def l2_reg_loss(*tensors: torch.Tensor) -> torch.Tensor:
    """Mean squared L2 regularization normalized by batch size."""
    total = torch.tensor(0.0, device=tensors[0].device)
    batch_size = tensors[0].shape[0]
    for t in tensors:
        total = total + t.pow(2).sum()
    return total / (2.0 * max(batch_size, 1))


def infonce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.2,
    max_samples: int = 1024,
) -> torch.Tensor:
    """Cosine-similarity InfoNCE loss between matched pairs (z1[i], z2[i])."""
    if z1.shape[0] > max_samples:
        perm = torch.randperm(z1.shape[0], device=z1.device)[:max_samples]
        z1 = z1[perm]
        z2 = z2[perm]
    z1_norm = F.normalize(z1, p=2, dim=-1)
    z2_norm = F.normalize(z2, p=2, dim=-1)
    logits = torch.matmul(z1_norm, z2_norm.T) / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return F.cross_entropy(logits, labels)


class BaseRecommender(nn.Module, ABC):
    """Unified interface for graph CF, sequential, and ReCAFR models."""

    is_trainable: bool = True

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim

    @abstractmethod
    def get_user_item_embeddings(
        self, dataset: SteamDataset, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return full (user_embeddings [U, d], item_embeddings [I, d])."""

    @abstractmethod
    def compute_loss(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        edge_indices: torch.Tensor,
        dataset: SteamDataset,
    ) -> Dict[str, torch.Tensor]:
        """Compute training loss dictionary containing at least key `'loss'`."""

    def prepare_eval(self, dataset: SteamDataset, device: torch.device) -> Any:
        """Precompute full user/item embeddings once per evaluation pass."""
        return self.get_user_item_embeddings(dataset, device)

    def score_all_items(
        self,
        users: torch.Tensor,
        dataset: SteamDataset,
        cached_state: Optional[Any] = None,
    ) -> torch.Tensor:
        """Return preference scores of shape [batch_users, num_items]."""
        if cached_state is None:
            u_all, i_all = self.get_user_item_embeddings(dataset, users.device)
        else:
            u_all, i_all = cached_state
        return torch.matmul(u_all[users], i_all.T)
