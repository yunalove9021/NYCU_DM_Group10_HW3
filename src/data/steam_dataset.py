"""Two-stage temporal Steam dataset loader (validation and test stages).

Loads preprocessed interaction edges, fixed 100-candidate evaluation tables
(`eval_{stage}_{warm,full}.csv`), and stage-filtered review embeddings with
strict temporal leakage assertions.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


class SteamDataset:
    """Two-stage Steam V2 dataset for `val` (< 2017-01-01) or `test` (< 2017-07-01)."""

    def __init__(
        self,
        data_dir: str | Path = "processed_data",
        cache_dir: str | Path = "data/review_cache",
        stage: str = "val",
        drop_review_ratio: float = 0.0,
        seed: int = 42,
        load_reviews: bool = True,
    ) -> None:
        if stage not in ("val", "test"):
            raise ValueError(f"stage must be 'val' or 'test', got '{stage}'")

        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.stage = stage
        self.drop_review_ratio = float(drop_review_ratio)
        self.seed = int(seed)

        self.user_map = pd.read_csv(self.data_dir / "user_map.csv", dtype={"user_id": str})
        self.item_map = pd.read_csv(self.data_dir / "item_map.csv", dtype={"product_id": str})
        self.num_users = len(self.user_map)
        self.num_items = len(self.item_map)

        # Load stage training edges (strictly < 2017-01-01 for val, < 2017-07-01 for test)
        self.train_df = pd.read_csv(self.data_dir / f"train_edges_{stage}.csv")
        cutoff = "2017-01-01" if stage == "val" else "2017-07-01"
        assert self.train_df["date"].max() < cutoff, (
            f"LEAKAGE DETECTED in train_edges_{stage}: max date {self.train_df['date'].max()} >= {cutoff}"
        )

        # Fixed 100-candidate evaluation tables (warm and full)
        self.eval_warm_df = pd.read_csv(self.data_dir / f"eval_{stage}_warm.csv")
        self.eval_full_df = pd.read_csv(self.data_dir / f"eval_{stage}_full.csv")
        assert self.eval_warm_df["answer_date"].min() >= cutoff
        assert self.eval_full_df["answer_date"].min() >= cutoff

        # Active training items in this stage's graph (used for negative sampling and softmax)
        self.in_graph_items = self.item_map.loc[
            self.item_map[f"in_graph_{stage}"], "item_idx"
        ].to_numpy(dtype=np.int64)
        self.in_graph_set = set(int(x) for x in self.in_graph_items)

        self.train_users = self.train_df["user_idx"].to_numpy(dtype=np.int64)
        self.train_items = self.train_df["item_idx"].to_numpy(dtype=np.int64)

        self.train_user_items: Dict[int, Set[int]] = defaultdict(set)
        self.train_item_users: Dict[int, Set[int]] = defaultdict(set)
        for u, i in zip(self.train_users, self.train_items):
            self.train_user_items[int(u)].add(int(i))
            self.train_item_users[int(i)].add(int(u))

        self.item_pop = np.bincount(self.train_items, minlength=self.num_items).astype(np.float32)
        self.user_activity = np.bincount(self.train_users, minlength=self.num_users).astype(np.float32)

        # Load stage-filtered training review texts & precomputed embeddings (only when needed)
        self.load_reviews = bool(load_reviews)
        self.user_review_indices: Dict[int, List[int]] = defaultdict(list)
        self.item_review_indices: Dict[int, List[int]] = defaultdict(list)
        self.user_has_review = np.zeros(self.num_users, dtype=bool)
        self.item_has_review = np.zeros(self.num_items, dtype=bool)

        if self.load_reviews:
            rev_parquet = self.cache_dir / "train_reviews_test.parquet"
            emb_npy = self.cache_dir / "review_embeddings_test.npy"
            if not rev_parquet.exists() or not emb_npy.exists():
                raise FileNotFoundError(
                    f"Missing review cache in '{self.cache_dir}' "
                    f"(expected '{rev_parquet.name}' and '{emb_npy.name}').\n"
                    "Generate them once by running:\n"
                    "  python -m src.data.extract_reviews --data_dir processed_data --cache_dir data/review_cache\n"
                    "(Supports either processed_data/reviews_text.csv[.gz] from Google Drive "
                    "or raw data/raw/steam_reviews.json.gz.)"
                )
            rev_all = pd.read_parquet(rev_parquet)
            emb_all = np.load(emb_npy).astype(np.float32)
            assert len(rev_all) == len(emb_all)

            if stage == "val":
                stage_mask = rev_all["usable_in_val"].to_numpy(dtype=bool) & rev_all["has_valid_text"].to_numpy(dtype=bool)
            else:
                stage_mask = rev_all["has_valid_text"].to_numpy(dtype=bool)

            self.reviews_df = rev_all.loc[stage_mask].reset_index(drop=True)
            self.review_embs = emb_all[stage_mask]
            assert self.reviews_df["date"].max() < cutoff, (
                f"REVIEW LEAKAGE DETECTED in stage={stage}: {self.reviews_df['date'].max()} >= {cutoff}"
            )

            # Optional controlled review dropout
            if self.drop_review_ratio > 0.0:
                rng = np.random.default_rng(self.seed + 999)
                keep = rng.random(len(self.reviews_df)) >= self.drop_review_ratio
                self.reviews_df = self.reviews_df.loc[keep].reset_index(drop=True)
                self.review_embs = self.review_embs[keep]

            self.text_dim = int(self.review_embs.shape[1])

            rng_dummy = np.random.default_rng(self.seed + 1234)
            sample_n = min(10000, len(self.review_embs))
            if sample_n > 0:
                s_idx = rng_dummy.choice(len(self.review_embs), size=sample_n, replace=False)
                self.dummy_review_emb = self.review_embs[s_idx].mean(axis=0).astype(np.float32)
            else:
                self.dummy_review_emb = np.zeros(self.text_dim, dtype=np.float32)

            rev_u = self.reviews_df["user_idx"].to_numpy(dtype=np.int64)
            rev_i = self.reviews_df["item_idx"].to_numpy(dtype=np.int64)
            for idx, (u, i) in enumerate(zip(rev_u, rev_i)):
                self.user_review_indices[int(u)].append(idx)
                self.item_review_indices[int(i)].append(idx)

            self.user_mean_review = np.repeat(self.dummy_review_emb[None, :], self.num_users, axis=0)
            self.item_mean_review = np.repeat(self.dummy_review_emb[None, :], self.num_items, axis=0)

            for u, idxs in self.user_review_indices.items():
                if u < self.num_users and len(idxs) > 0:
                    self.user_has_review[u] = True
                    self.user_mean_review[u] = self.review_embs[idxs].mean(axis=0)
            for i, idxs in self.item_review_indices.items():
                if i < self.num_items and len(idxs) > 0:
                    self.item_has_review[i] = True
                    self.item_mean_review[i] = self.review_embs[idxs].mean(axis=0)
        else:
            self.reviews_df = pd.DataFrame()
            self.review_embs = np.zeros((0, 0), dtype=np.float32)
            self.text_dim = 0
            self.dummy_review_emb = np.zeros(0, dtype=np.float32)
            self.user_mean_review = np.zeros((self.num_users, 0), dtype=np.float32)
            self.item_mean_review = np.zeros((self.num_items, 0), dtype=np.float32)

        # Build normalized bipartite adjacency matrix (cached per device)
        self._norm_adj_scipy = self._build_norm_adj_scipy()
        self._norm_adj_torch_cache: Dict[str, torch.Tensor] = {}

        # Map item_idx -> game title for case studies
        self._item_titles: Dict[int, str] = {
            int(idx): str(name) if pd.notna(name) else f"SteamApp_{pid}"
            for idx, pid, name in zip(
                self.item_map["item_idx"], self.item_map["product_id"], self.item_map["app_name"]
            )
        }

    def _build_norm_adj_scipy(self) -> sp.coo_matrix:
        n_nodes = self.num_users + self.num_items
        u = self.train_users
        i = self.train_items + self.num_users
        rows = np.concatenate([u, i])
        cols = np.concatenate([i, u])
        data = np.ones(len(rows), dtype=np.float32)
        adj = sp.coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
        adj.sum_duplicates()
        adj.data[:] = 1.0

        deg = np.asarray(adj.sum(axis=1)).flatten()
        d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
        nonzero = deg > 0
        d_inv_sqrt[nonzero] = np.power(deg[nonzero], -0.5)
        d_mat = sp.diags(d_inv_sqrt)
        return (d_mat @ adj @ d_mat).tocoo()

    def get_norm_adj(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._norm_adj_torch_cache:
            coo = self._norm_adj_scipy
            indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
            values = torch.from_numpy(coo.data.astype(np.float32))
            tensor = torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape)).coalesce()
            tensor = tensor.to(device)
            if device.type == "cuda":
                tensor = tensor.to_sparse_csr()
            self._norm_adj_torch_cache[key] = tensor
        return self._norm_adj_torch_cache[key]

    def build_recafr_views(self, seed: int = 42) -> Dict[str, np.ndarray]:
        """Construct disjoint two-view review pools for ReCAFR contrastive learning."""
        rng = np.random.default_rng(seed + 777)

        def _make_side(n_entities: int, rev_idx_map: Dict[int, List[int]]):
            v1 = np.zeros((n_entities, self.text_dim), dtype=np.float32)
            v2 = np.zeros((n_entities, self.text_dim), dtype=np.float32)
            has_two = np.zeros(n_entities, dtype=bool)
            has_any = np.zeros(n_entities, dtype=bool)
            for eid, idxs in rev_idx_map.items():
                if eid >= n_entities or len(idxs) == 0:
                    continue
                has_any[eid] = True
                if len(idxs) == 1:
                    emb = self.review_embs[idxs[0]]
                    v1[eid] = emb
                    v2[eid] = emb
                else:
                    has_two[eid] = True
                    perm = rng.permutation(idxs)
                    mid = len(perm) // 2
                    v1[eid] = self.review_embs[perm[:mid]].mean(axis=0)
                    v2[eid] = self.review_embs[perm[mid:]].mean(axis=0)
            return v1, v2, has_two, has_any

        u_v1, u_v2, u_two, u_any = _make_side(self.num_users, self.user_review_indices)
        i_v1, i_v2, i_two, i_any = _make_side(self.num_items, self.item_review_indices)
        return {
            "u_view1": u_v1,
            "u_view2": u_v2,
            "u_has_two_views": u_two,
            "u_has_any_review": u_any,
            "i_view1": i_v1,
            "i_view2": i_v2,
            "i_has_two_views": i_two,
            "i_has_any_review": i_any,
        }

    def compute_svd_projection(self, target_dim: int, target_std: float = 0.1) -> np.ndarray:
        """Fit a leakage-free PCA/SVD projection strictly on training reviews."""
        if len(self.review_embs) == 0:
            return np.eye(self.text_dim, target_dim, dtype=np.float32)
        rng = np.random.default_rng(self.seed + 2025)
        n = len(self.review_embs)
        mat = (
            self.review_embs[rng.choice(n, size=50000, replace=False)]
            if n > 50000
            else self.review_embs
        ).astype(np.float32)
        centered = mat - mat.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(len(centered) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        top_idx = np.argsort(eigvals)[::-1][:target_dim]
        proj = eigvecs[:, top_idx].astype(np.float32)
        sample_proj = mat[: min(2000, len(mat))] @ proj
        cur_std = float(sample_proj.std())
        if cur_std > 1e-6:
            proj = proj * (target_std / cur_std)
        return proj

    def sample_bpr_epoch(
        self, batch_size: int, rng: np.random.Generator
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Sample BPR mini-batches drawing negatives strictly from in-graph training items."""
        n = len(self.train_users)
        perm = rng.permutation(n)
        pool = self.in_graph_items
        neg_idx = rng.integers(0, len(pool), size=n)
        neg_items = pool[neg_idx].copy()

        for idx in range(n):
            u = int(self.train_users[perm[idx]])
            pos_set = self.train_user_items[u]
            while int(neg_items[idx]) in pos_set:
                neg_items[idx] = int(pool[int(rng.integers(0, len(pool)))])

        users_shuf = self.train_users[perm]
        pos_shuf = self.train_items[perm]
        batches = []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            batches.append((users_shuf[s:e], pos_shuf[s:e], neg_items[s:e], perm[s:e]))
        return batches

    def build_user_sequences(self) -> List[np.ndarray]:
        """Return chronologically sorted 0-based item_idx sequences per user."""
        if hasattr(self, "_user_seqs_cache"):
            return self._user_seqs_cache
        df_sorted = self.train_df.sort_values(
            ["user_idx", "date", "item_idx"], kind="mergesort"
        )
        seqs: List[List[int]] = [[] for _ in range(self.num_users)]
        for u, i in zip(
            df_sorted["user_idx"].to_numpy(dtype=np.int64),
            df_sorted["item_idx"].to_numpy(dtype=np.int64),
        ):
            seqs[int(u)].append(int(i))
        self._user_seqs_cache = [np.asarray(s, dtype=np.int64) for s in seqs]
        return self._user_seqs_cache

    def get_item_title(self, item_id: int) -> str:
        return self._item_titles.get(int(item_id), f"Item_{item_id}")

    def summary(self) -> str:
        rev_str = f"reviews={len(self.reviews_df):,}" if self.load_reviews else "reviews=skipped"
        return (
            f"stage={self.stage} | users={self.num_users:,} | items={self.num_items:,} "
            f"(in_graph={len(self.in_graph_items):,}) | train_edges={len(self.train_users):,} | "
            f"eval_warm={len(self.eval_warm_df):,} | eval_full={len(self.eval_full_df):,} | {rev_str}"
        )
