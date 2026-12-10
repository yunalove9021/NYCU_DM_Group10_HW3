"""Fixed 100-candidate ranking evaluator (warm & full), slice analysis, and case studies.

Evaluates models on `eval_{stage}_{warm,full}.csv` (1 positive + 99 fixed negatives):
  - Metrics: HR@5, NDCG@5, HR@10, NDCG@10, HR@20, NDCG@20, MRR, Coverage@10
  - Slices: `pop_group` (head / tail / cold) and `user_activity` (low / mid / high)
  - Case study extraction with exact 1..100 candidate ranks and Steam game titles
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.steam_dataset import SteamDataset
from src.eval.metrics import bootstrap_ci_metric


@dataclass
class CandidateEvalOutput:
    summary: Dict[str, float]
    slices: Dict[str, Dict[str, Dict[str, float]]]
    per_user: Dict[int, Dict[str, float]]
    user_pos_rank: Dict[int, int]  # 1-based rank among 100 candidates (1..100)
    bootstrap_ci: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _parse_candidates(eval_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = eval_df["user_idx"].to_numpy(dtype=np.int64)
    pos = eval_df["pos_item"].to_numpy(dtype=np.int64)
    neg_lists = [list(map(int, str(s).split())) for s in eval_df["neg_items"]]
    cands = np.hstack([pos[:, None], np.asarray(neg_lists, dtype=np.int64)])  # [N, 100]
    return users, pos, cands


@torch.no_grad()
def evaluate_candidates(
    model: torch.nn.Module,
    dataset: SteamDataset,
    kind: str = "warm",
    ks: Sequence[int] = (5, 10, 20),
    batch_size: int = 1024,
    device: torch.device = torch.device("cuda"),
    compute_bootstrap: bool = False,
    n_bootstrap: int = 1000,
    bootstrap_alpha: float = 0.05,
    bootstrap_seed: int = 42,
) -> CandidateEvalOutput:
    """Evaluate a model on fixed 100-candidate test/validation sets (`warm` or `full`)."""
    model.eval()
    ks = tuple(sorted(ks))
    max_k = max(ks)

    eval_df = dataset.eval_warm_df if kind == "warm" else dataset.eval_full_df
    users, _, cands = _parse_candidates(eval_df)
    n_eval = len(users)

    u_all, i_all = model.prepare_eval(dataset, device)

    all_scores = np.empty((n_eval, cands.shape[1]), dtype=np.float32)
    users_w = np.ascontiguousarray(users)
    cands_w = np.ascontiguousarray(cands)
    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        u_t = torch.from_numpy(users_w[start:end]).to(device)
        c_t = torch.from_numpy(cands_w[start:end]).to(device)  # [B, 100]
        u_vec = u_all[u_t].unsqueeze(1)  # [B, 1, d]
        c_vec = i_all[c_t]               # [B, 100, d]
        batch_sc = (u_vec * c_vec).sum(dim=-1)  # [B, 100]
        all_scores[start:end] = batch_sc.detach().cpu().numpy()

    # Deterministic unbiased tie-breaking (prevents column 0 from always winning ties)
    rng_tie = np.random.default_rng(42)
    tie_jitter = rng_tie.uniform(0.0, 1e-7, size=all_scores.shape).astype(np.float64)
    scores_tiebroken = all_scores.astype(np.float64) + tie_jitter

    # Positive item is always column 0
    pos_scores = scores_tiebroken[:, 0:1]
    ranks_0based = np.sum(scores_tiebroken[:, 1:] > pos_scores, axis=1)  # 0..99
    ranks_1based = ranks_0based + 1

    top_col_idx = np.argsort(-scores_tiebroken, axis=1)[:, :max_k]
    top_item_ids = np.take_along_axis(cands, top_col_idx, axis=1)  # [N, max_k]

    per_user: Dict[int, Dict[str, float]] = {}
    user_pos_rank: Dict[int, int] = {}
    rec_sets: Dict[int, Set[int]] = {k: set() for k in ks}

    for idx in range(n_eval):
        u = int(users[idx])
        r0 = int(ranks_0based[idx])
        r1 = int(ranks_1based[idx])
        user_pos_rank[u] = r1

        m: Dict[str, float] = {"MRR": 1.0 / r1}
        for k in ks:
            hit = 1.0 if r0 < k else 0.0
            m[f"HR@{k}"] = hit
            m[f"NDCG@{k}"] = (1.0 / np.log2(r0 + 2.0)) if r0 < k else 0.0
            topk_items = top_item_ids[idx, :k]
            rec_sets[k].update(int(x) for x in topk_items)
        per_user[u] = m

    def _agg_users(u_subset: Sequence[int]) -> Dict[str, float]:
        if not u_subset:
            return {}
        out: Dict[str, float] = {"MRR": float(np.mean([per_user[u]["MRR"] for u in u_subset]))}
        for k in ks:
            out[f"HR@{k}"] = float(np.mean([per_user[u][f"HR@{k}"] for u in u_subset]))
            out[f"NDCG@{k}"] = float(np.mean([per_user[u][f"NDCG@{k}"] for u in u_subset]))
        return out

    all_u_list = [int(u) for u in users]
    summary = _agg_users(all_u_list)
    denom_items = len(dataset.in_graph_items) if kind == "warm" else dataset.num_items
    for k in ks:
        summary[f"Coverage@{k}"] = float(len(rec_sets[k]) / max(denom_items, 1))

    # Sub-population slices (`pop_group` and `user_activity`)
    slices: Dict[str, Dict[str, Dict[str, float]]] = {}
    for col in ("pop_group", "user_activity"):
        if col not in eval_df.columns:
            continue
        slices[col] = {}
        for grp_val, grp_df in eval_df.groupby(col, observed=False):
            grp_users = [int(u) for u in grp_df["user_idx"].tolist()]
            g_res = _agg_users(grp_users)
            g_res["count"] = float(len(grp_users))
            slices[col][str(grp_val)] = g_res

    bootstrap_ci: Dict[str, Dict[str, float]] = {}
    if compute_bootstrap and per_user:
        boot_metrics = ["MRR"] + [f"{m}@{k}" for k in ks for m in ("HR", "NDCG")]
        for met in boot_metrics:
            bootstrap_ci[met] = bootstrap_ci_metric(
                per_user,
                metric=met,
                n_resamples=n_bootstrap,
                alpha=bootstrap_alpha,
                seed=bootstrap_seed,
            )

    return CandidateEvalOutput(
        summary=summary,
        slices=slices,
        per_user=per_user,
        user_pos_rank=user_pos_rank,
        bootstrap_ci=bootstrap_ci,
    )


def extract_case_studies(
    model_outputs: Dict[str, CandidateEvalOutput],
    dataset: SteamDataset,
    main_model: str,
    baseline_model: str,
    kind: str = "warm",
    top_n_each: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract win/loss user cases with exact 1..100 candidate ranks and game titles."""
    eval_df = dataset.eval_warm_df if kind == "warm" else dataset.eval_full_df
    eval_meta = eval_df.set_index("user_idx")
    main_r = model_outputs[main_model].user_pos_rank
    base_r = model_outputs[baseline_model].user_pos_rank

    wins, losses = [], []
    for u in sorted(set(main_r.keys()) & set(base_r.keys())):
        rm, rb = main_r[u], base_r[u]
        gap = rb - rm
        if not ((rm <= 10 and rb > 20) or (rm > 20 and rb <= 10)):
            continue
        row_meta = eval_meta.loc[u]
        gt_i = int(row_meta["pos_item"])
        hist_items = sorted(dataset.train_user_items.get(u, set()))[:8]
        u_rev_idxs = dataset.user_review_indices.get(u, [])
        sample_revs = [
            str(dataset.reviews_df.iloc[idx]["review_text"])[:160]
            for idx in u_rev_idxs[:2]
        ]
        rec = {
            "user_idx": u,
            "user_n_train": int(row_meta["user_n_train"]),
            "user_activity": str(row_meta["user_activity"]),
            "num_user_reviews": len(u_rev_idxs),
            "history_sample": [dataset.get_item_title(i) for i in hist_items],
            "gt_item_idx": gt_i,
            "gt_title": dataset.get_item_title(gt_i),
            "pop_group": str(row_meta["pop_group"]),
            "answer_pop": int(row_meta["answer_pop"]),
            "ranks_out_of_100": {m: out.user_pos_rank.get(u, -1) for m, out in model_outputs.items()},
            "rank_gain_vs_baseline": gap,
            "sample_user_reviews": sample_revs,
        }
        if rm <= 10 and rb > 20:
            wins.append(rec)
        else:
            losses.append(rec)

    wins.sort(key=lambda x: x["rank_gain_vs_baseline"], reverse=True)
    losses.sort(key=lambda x: x["rank_gain_vs_baseline"])
    return {"main_wins": wins[:top_n_each], "main_loses": losses[:top_n_each]}
