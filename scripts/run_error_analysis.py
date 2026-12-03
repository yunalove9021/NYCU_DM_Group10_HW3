"""10-decile user activity error analysis (D1..D10, equal ~1,408 users per decile).

Computes NDCG@10, HR@10, Coverage@10, tail target share, mean target popularity,
mean unique tags, and mean genre entropy across 10 equal-size user activity deciles
on `eval_test_warm.csv` (seed=42).

Caches per-user ranks and Top-10 predictions to `<cache_dir>/seed42_warm_preds.npz`
so subsequent runs with `--use_cache` finish in seconds without retraining.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_recafr_seq_experiments import (
    _build_tensors_with_users,
    _make_recafr_seq_model,
    _train_one_epoch_recafr_seq,
)
from scripts.run_sequential_experiments import (
    _build_sasrec_tensors,
    _make_seq_model,
    _train_one_epoch,
)
from src.data.steam_dataset import SteamDataset
from src.eval.evaluator import _parse_candidates
from src.trainer import build_graph_model
from src.utils import resolve_device, save_json, seed_everything

DEFAULT_MODELS = ("lightgcn", "recafr_lightgcn", "sasrec", "recafr_sasrec")
DEFAULT_BEST_EPOCHS = {
    "lightgcn": 44,
    "recafr_lightgcn": 14,
    "sasrec": 30,
    "recafr_sasrec": 20,
}


def _load_best_epochs(cost_csv: Path) -> Dict[str, int]:
    epochs = dict(DEFAULT_BEST_EPOCHS)
    if cost_csv.exists():
        df = pd.read_csv(cost_csv)
        if "Model" in df.columns and "Best_Epoch" in df.columns:
            for _, row in df.iterrows():
                epochs[str(row["Model"])] = int(row["Best_Epoch"])
    return epochs


@torch.no_grad()
def _predict_warm_ranks_top10(
    model: torch.nn.Module,
    dataset: SteamDataset,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ranks_0based [N], top10_items [N, 10]) aligned with `dataset.eval_warm_df`."""
    model.eval()
    users, _, cands = _parse_candidates(dataset.eval_warm_df)
    n_eval = len(users)
    all_scores = np.empty((n_eval, cands.shape[1]), dtype=np.float32)

    u_all, i_all = model.prepare_eval(dataset, device)
    users_w = np.ascontiguousarray(users)
    cands_w = np.ascontiguousarray(cands)
    for s in range(0, n_eval, batch_size):
        e = min(s + batch_size, n_eval)
        u_t = torch.from_numpy(users_w[s:e]).to(device)
        c_t = torch.from_numpy(cands_w[s:e]).to(device)
        sc = (u_all[u_t].unsqueeze(1) * i_all[c_t]).sum(dim=-1)
        all_scores[s:e] = sc.detach().cpu().numpy()

    rng_tie = np.random.default_rng(42)
    scores_tb = all_scores.astype(np.float64) + rng_tie.uniform(0.0, 1e-7, size=all_scores.shape)
    pos_scores = scores_tb[:, 0:1]
    ranks_0 = np.sum(scores_tb[:, 1:] > pos_scores, axis=1).astype(np.int32)
    top10_col = np.argsort(-scores_tb, axis=1)[:, :10]
    top10_items = np.take_along_axis(cands, top10_col, axis=1).astype(np.int32)
    return ranks_0, top10_items


def _train_and_predict(
    m_name: str,
    ds_test: SteamDataset,
    cfg: Dict[str, Any],
    best_epochs: Dict[str, int],
    recafr_seq_lambda: float,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    train_cfg = dict(cfg["train"])
    m_cfg = dict(cfg["models"][m_name])
    ep = int(best_epochs[m_name])
    seed_everything(seed)

    if m_name in ("lightgcn", "recafr_lightgcn"):
        model = build_graph_model(m_name, ds_test, m_cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))
        rng = np.random.default_rng(seed)
        for _ in range(ep):
            model.train()
            for bu, bp, bn, be in ds_test.sample_bpr_epoch(int(train_cfg["batch_size"]), rng):
                opt.zero_grad(set_to_none=True)
                loss = model.compute_loss(
                    torch.from_numpy(bu).to(device),
                    torch.from_numpy(bp).to(device),
                    torch.from_numpy(bn).to(device),
                    torch.from_numpy(be).to(device),
                    ds_test,
                )["loss"]
                loss.backward()
                opt.step()
        out = _predict_warm_ranks_top10(model, ds_test, device)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    if m_name == "sasrec":
        model = _make_seq_model("sasrec", ds_test, m_cfg, device)
        tensors = _build_sasrec_tensors(ds_test, int(m_cfg.get("max_len", 50)), device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(m_cfg["lr"]),
            weight_decay=float(m_cfg["weight_decay"]),
        )
        for _ in range(ep):
            _train_one_epoch("sasrec", model, tensors, opt, int(m_cfg["batch_size"]), m_cfg, device)
        out = _predict_warm_ranks_top10(model, ds_test, device)
        del model, tensors
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    if m_name == "recafr_sasrec":
        tensors = _build_tensors_with_users("sasrec", ds_test, int(m_cfg.get("max_len", 50)), device)
        model = _make_recafr_seq_model("recafr_sasrec", ds_test, m_cfg, recafr_seq_lambda, seed, device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(m_cfg["lr"]),
            weight_decay=float(m_cfg["weight_decay"]),
        )
        for _ in range(ep):
            _train_one_epoch_recafr_seq(model, tensors, opt, int(m_cfg["batch_size"]), m_cfg, device)
        out = _predict_warm_ranks_top10(model, ds_test, device)
        del model, tensors
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    raise ValueError(f"Unsupported model for 10-decile error analysis: {m_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-decile user activity error analysis.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", type=str, nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recafr_seq_lambda", type=float, default=0.10)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--use_cache", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    data_dir = Path(exp_cfg["data_dir"])
    cache_dir = Path(exp_cfg["cache_dir"])
    out_dir = Path(args.out_dir or exp_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device or exp_cfg.get("device", "cuda"))

    needs_reviews = any(m.startswith("recafr_") for m in args.models)
    ds_test = SteamDataset(
        data_dir=data_dir,
        cache_dir=cache_dir,
        stage="test",
        drop_review_ratio=0.0,
        seed=args.seed,
        load_reviews=needs_reviews and not args.use_cache,
    )

    best_epochs = _load_best_epochs(out_dir / "cost_results.csv")
    cache_path = cache_dir / f"seed{args.seed}_warm_preds.npz"
    preds_ranks: Dict[str, np.ndarray] = {}
    preds_top10: Dict[str, np.ndarray] = {}

    if args.use_cache and cache_path.exists():
        cached = np.load(cache_path)
        for m in args.models:
            preds_ranks[m] = cached[f"{m}_ranks0"]
            preds_top10[m] = cached[f"{m}_top10"]
        print(f"[ErrorAnalysis] Loaded cached predictions from {cache_path}", flush=True)
    else:
        for m in args.models:
            print(f"[ErrorAnalysis] Training & predicting seed={args.seed} for {m}...", flush=True)
            r0, t10 = _train_and_predict(
                m, ds_test, cfg, best_epochs, args.recafr_seq_lambda, args.seed, device
            )
            preds_ranks[m] = r0
            preds_top10[m] = t10

        save_dict = {"user_idx": ds_test.eval_warm_df["user_idx"].to_numpy(dtype=np.int32)}
        for m in args.models:
            save_dict[f"{m}_ranks0"] = preds_ranks[m]
            save_dict[f"{m}_top10"] = preds_top10[m]
        np.savez_compressed(cache_path, **save_dict)
        print(f"[ErrorAnalysis] Cached predictions to {cache_path}", flush=True)

    # Load game genres & tags for per-user taste diversity metrics
    attr_map = pd.read_csv(data_dir / "attr_map.csv")
    item_attrs = pd.read_csv(data_dir / "item_attr_edges.csv")
    attr_lookup = {
        int(r["attr_idx"]): (str(r["attr_type"]), str(r["value"]))
        for _, r in attr_map.iterrows()
    }
    item_genres = defaultdict(set)
    item_tags = defaultdict(set)
    for it_id, a_id in zip(item_attrs["item_idx"], item_attrs["attr_idx"]):
        at, av = attr_lookup[int(a_id)]
        if at == "genres":
            item_genres[int(it_id)].add(av)
        elif at == "tags":
            item_tags[int(it_id)].add(av)

    def _entropy(cnt: Counter) -> float:
        tot = sum(cnt.values())
        return float(-sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0)) if tot > 0 else 0.0

    seqs = ds_test.build_user_sequences()
    eval_w = ds_test.eval_warm_df.copy().reset_index(drop=True)
    eval_w["decile"] = pd.qcut(
        eval_w["user_n_train"].rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)]
    )

    uniq_tags_arr = np.zeros(len(eval_w), dtype=np.float32)
    genre_ent_arr = np.zeros(len(eval_w), dtype=np.float32)
    for row_i, u in enumerate(eval_w["user_idx"].to_numpy(dtype=np.int64)):
        g_cnt: Counter[str] = Counter()
        t_cnt: Counter[str] = Counter()
        for it in seqs[int(u)]:
            for g in item_genres[int(it)]:
                g_cnt[g] += 1
            for t in item_tags[int(it)]:
                t_cnt[t] += 1
        uniq_tags_arr[row_i] = len(t_cnt)
        genre_ent_arr[row_i] = _entropy(g_cnt)
    eval_w["unique_tags"] = uniq_tags_arr
    eval_w["genre_entropy"] = genre_ent_arr

    n_warm_items = len(ds_test.in_graph_items)
    decile_records: List[Dict[str, Any]] = []
    for d_idx in range(1, 11):
        dk = f"D{d_idx}"
        idxs = eval_w.index[eval_w["decile"] == dk].to_numpy()
        sub = eval_w.iloc[idxs]
        n_min, n_max = int(sub["user_n_train"].min()), int(sub["user_n_train"].max())
        rec: Dict[str, Any] = {
            "decile": dk,
            "count": int(len(idxs)),
            "n_train_min": n_min,
            "n_train_max": n_max,
            "n_train_median": float(sub["user_n_train"].median()),
            "tail_share": round(float((sub["pop_group"] == "tail").mean()), 4),
            "mean_answer_pop": round(float(sub["answer_pop"].mean()), 1),
            "mean_unique_tags": round(float(sub["unique_tags"].mean()), 2),
            "mean_genre_entropy": round(float(sub["genre_entropy"].mean()), 3),
            "models": {},
        }
        for m in args.models:
            r0 = preds_ranks[m][idxs]
            t10 = preds_top10[m][idxs]
            ndcg10 = float(np.mean(np.where(r0 < 10, 1.0 / np.log2(r0 + 2.0), 0.0)))
            hr10 = float(np.mean(r0 < 10))
            cov10 = float(len(np.unique(t10)) / n_warm_items)
            rec["models"][m] = {
                "NDCG@10": round(ndcg10, 4),
                "HR@10": round(hr10, 4),
                "Coverage@10": round(cov10, 4),
            }
        decile_records.append(rec)
        print(
            f"  {dk} ({n_min:3d}-{n_max:3d}, n={len(idxs)}) | "
            f"tail={rec['tail_share'] * 100:4.1f}% tags={rec['mean_unique_tags']:5.1f}",
            flush=True,
        )

    out_path = out_dir / "error_analysis_deciles.json"
    save_json({"deciles": decile_records}, out_path)
    print(f"[ErrorAnalysis] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
