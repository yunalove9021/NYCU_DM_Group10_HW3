"""Two-stage temporal experiment runner for Graph CF models and ReCAFR.

Protocol:
  Stage 1 (`val`):  train on `train_edges_val.csv` (< 2017-01-01) and select
                    `best_epoch` via early stopping on `eval_val_warm.csv` (NDCG@10).
  Stage 2 (`test`): train fresh on `train_edges_test.csv` (< 2017-07-01) for fixed
                    `best_epoch` across multiple seeds and evaluate on `eval_test_warm.csv`
                    and `eval_test_full.csv`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.steam_dataset import SteamDataset
from src.eval.evaluator import CandidateEvalOutput, evaluate_candidates
from src.trainer import GRAPH_MODELS, build_graph_model
from src.utils import (
    CostTracker,
    count_parameters,
    load_json,
    resolve_device,
    save_json,
    seed_everything,
    timer,
)

METRIC_COLUMNS = (
    "HR@5",
    "NDCG@5",
    "HR@10",
    "NDCG@10",
    "HR@20",
    "NDCG@20",
    "MRR",
    "Coverage@10",
)


def _fmt_summary_row(label: str, summaries: List[Dict[str, float]]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"Model": label}
    for key in METRIC_COLUMNS:
        if key in summaries[0]:
            vals = [s[key] for s in summaries]
            row[key] = f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
    return row


def _upsert_csv_rows(csv_path: Path, new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    new_names = {r["Model"] for r in new_rows}
    if not df.empty and "Model" in df.columns:
        df = df[~df["Model"].isin(new_names)].reset_index(drop=True)
    df_out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    df_out.to_csv(csv_path, index=False)
    return df_out


def _train_val_stage(
    model_name: str,
    ds_val: SteamDataset,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ks: Sequence[int],
    verbose: bool = True,
) -> Tuple[int, CandidateEvalOutput, CandidateEvalOutput]:
    """Train on validation split to select optimal `best_epoch` on `eval_val_warm`."""
    seed_everything(seed)
    model = build_graph_model(model_name, ds_val, model_cfg).to(device)

    lr = float(train_cfg["lr"])
    batch_size = int(train_cfg["batch_size"])
    max_epochs = int(train_cfg["max_epochs"])
    eval_every = int(train_cfg["eval_every"])
    patience = int(train_cfg["patience"])
    select_metric = str(train_cfg.get("select_metric", "NDCG@10"))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    best_score = -1.0
    best_epoch = eval_every
    best_state = copy.deepcopy(model.state_dict())
    best_w_out: CandidateEvalOutput | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        batches = ds_val.sample_bpr_epoch(batch_size=batch_size, rng=rng)
        ep_loss = 0.0
        for u_np, pos_np, neg_np, e_np in batches:
            u_t = torch.from_numpy(u_np).to(device)
            pos_t = torch.from_numpy(pos_np).to(device)
            neg_t = torch.from_numpy(neg_np).to(device)
            e_t = torch.from_numpy(e_np).to(device)
            optimizer.zero_grad()
            ld = model.compute_loss(u_t, pos_t, neg_t, e_t, ds_val)
            ld["loss"].backward()
            optimizer.step()
            ep_loss += float(ld["loss"].item())

        if epoch % eval_every == 0 or epoch == max_epochs:
            w_out = evaluate_candidates(model, ds_val, kind="warm", ks=ks, device=device)
            sc = w_out.summary[select_metric]
            if verbose:
                print(
                    f"[VAL|{model_name}|seed={seed}] ep={epoch:02d} loss={ep_loss / len(batches):.4f} | "
                    f"val_warm HR@10={w_out.summary['HR@10']:.4f} NDCG@10={sc:.4f}",
                    flush=True,
                )
            if sc > best_score:
                best_score = sc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_w_out = w_out
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    model.load_state_dict(best_state)
    assert best_w_out is not None
    best_f_out = evaluate_candidates(model, ds_val, kind="full", ks=ks, device=device)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_epoch, best_w_out, best_f_out


def _train_test_stage_fixed_epochs(
    model_name: str,
    ds_test: SteamDataset,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    fixed_epochs: int,
    device: torch.device,
    seed: int,
    ks: Sequence[int],
) -> Tuple[CandidateEvalOutput, CandidateEvalOutput, CostTracker]:
    """Train fresh on test stage for fixed `fixed_epochs` and evaluate once."""
    seed_everything(seed)
    cost = CostTracker()
    cost.best_epoch = fixed_epochs

    with timer() as t_build:
        model = build_graph_model(model_name, ds_test, model_cfg).to(device)
    cost.preprocess_sec = t_build["elapsed"]
    cost.num_params = count_parameters(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    lr = float(train_cfg["lr"])
    batch_size = int(train_cfg["batch_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    with timer() as t_tr:
        for epoch in range(1, fixed_epochs + 1):
            model.train()
            batches = ds_test.sample_bpr_epoch(batch_size=batch_size, rng=rng)
            for u_np, pos_np, neg_np, e_np in batches:
                u_t = torch.from_numpy(u_np).to(device)
                pos_t = torch.from_numpy(pos_np).to(device)
                neg_t = torch.from_numpy(neg_np).to(device)
                e_t = torch.from_numpy(e_np).to(device)
                optimizer.zero_grad()
                ld = model.compute_loss(u_t, pos_t, neg_t, e_t, ds_test)
                ld["loss"].backward()
                optimizer.step()
            cost.epochs_run = epoch
    cost.train_total_sec = t_tr["elapsed"]

    with timer() as t_inf:
        w_out = evaluate_candidates(model, ds_test, kind="warm", ks=ks, device=device)
    f_out = evaluate_candidates(model, ds_test, kind="full", ks=ks, device=device)
    cost.inference_total_sec = t_inf["elapsed"]
    cost.num_eval_users = len(w_out.per_user)
    if device.type == "cuda":
        cost.peak_gpu_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return w_out, f_out, cost


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Graph CF & ReCAFR experiments on Steam.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", type=str, nargs="+", default=list(GRAPH_MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    train_cfg = dict(cfg["train"])
    device = resolve_device(args.device or exp_cfg.get("device", "cuda"))
    seeds: List[int] = args.seeds or list(exp_cfg.get("seeds", [42, 43, 44]))
    ks = tuple(exp_cfg.get("ks", [5, 10, 20]))
    out_dir = Path(args.out_dir or exp_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    needs_reviews = any(m.startswith("recafr_") for m in args.models)
    ds_val = SteamDataset(
        data_dir=exp_cfg["data_dir"],
        cache_dir=exp_cfg["cache_dir"],
        stage="val",
        drop_review_ratio=float(exp_cfg.get("drop_review_ratio", 0.0)),
        seed=seeds[0],
        load_reviews=needs_reviews,
    )
    ds_test = SteamDataset(
        data_dir=exp_cfg["data_dir"],
        cache_dir=exp_cfg["cache_dir"],
        stage="test",
        drop_review_ratio=float(exp_cfg.get("drop_review_ratio", 0.0)),
        seed=seeds[0],
        load_reviews=needs_reviews,
    )
    print(f"[Graph] VAL  stage: {ds_val.summary()}", flush=True)
    print(f"[Graph] TEST stage: {ds_test.summary()}", flush=True)
    print(f"[Graph] Device={device} | Seeds={seeds} | Models={args.models}\n", flush=True)

    val_warm_rows, val_full_rows = [], []
    test_warm_rows, test_full_rows = [], []
    cost_rows = []

    sw_path = out_dir / "slice_analysis_warm.json"
    sf_path = out_dir / "slice_analysis_full.json"
    slices_warm: Dict[str, Any] = load_json(sw_path) if sw_path.exists() else {}
    slices_full: Dict[str, Any] = load_json(sf_path) if sf_path.exists() else {}

    for m_name in args.models:
        m_cfg = dict(cfg["models"].get(m_name, {}))
        best_ep, val_w, val_f = _train_val_stage(
            m_name, ds_val, m_cfg, train_cfg, device, seed=seeds[0], ks=ks, verbose=not args.quiet
        )
        print(
            f"[VAL DONE] {m_name:16s} | best_ep={best_ep:2d} | "
            f"val_warm HR@10={val_w.summary['HR@10']:.4f} NDCG@10={val_w.summary['NDCG@10']:.4f} | "
            f"val_full HR@10={val_f.summary['HR@10']:.4f} NDCG@10={val_f.summary['NDCG@10']:.4f}",
            flush=True,
        )

        tw_sums, tf_sums, costs = [], [], []
        for s_idx, seed in enumerate(seeds):
            tw, tf, cost = _train_test_stage_fixed_epochs(
                m_name, ds_test, m_cfg, train_cfg, fixed_epochs=best_ep, device=device, seed=seed, ks=ks
            )
            tw_sums.append(tw.summary)
            tf_sums.append(tf.summary)
            costs.append(cost.to_dict())
            if s_idx == 0:
                slices_warm[m_name] = tw.slices
                slices_full[m_name] = tf.slices

        val_w_row = _fmt_summary_row(m_name, [val_w.summary])
        val_f_row = _fmt_summary_row(m_name, [val_f.summary])
        tw_row = _fmt_summary_row(m_name, tw_sums)
        tf_row = _fmt_summary_row(m_name, tf_sums)
        c_row = {
            "Model": m_name,
            "Params": costs[0]["num_params"],
            "Best_Epoch": best_ep,
            "Train_Sec": round(float(np.mean([c["train_total_sec"] for c in costs])), 2),
            "Infer_ms_per_user": round(float(np.mean([c["inference_ms_per_user"] for c in costs])), 4),
            "Peak_GPU_MB": round(float(np.max([c["peak_gpu_mb"] for c in costs])), 1),
        }

        val_warm_rows.append(val_w_row)
        val_full_rows.append(val_f_row)
        test_warm_rows.append(tw_row)
        test_full_rows.append(tf_row)
        cost_rows.append(c_row)

        print(
            f"[TEST DONE] {m_name:16s} | test_warm HR@10={tw_row['HR@10']} NDCG@10={tw_row['NDCG@10']} | "
            f"test_full HR@10={tf_row['HR@10']} NDCG@10={tf_row['NDCG@10']} | "
            f"train={c_row['Train_Sec']}s\n",
            flush=True,
        )

    _upsert_csv_rows(out_dir / "val_warm_results.csv", val_warm_rows)
    _upsert_csv_rows(out_dir / "val_full_results.csv", val_full_rows)
    df_tw = _upsert_csv_rows(out_dir / "test_warm_results.csv", test_warm_rows)
    df_tf = _upsert_csv_rows(out_dir / "test_full_results.csv", test_full_rows)
    df_cost = _upsert_csv_rows(out_dir / "cost_results.csv", cost_rows)
    save_json(slices_warm, sw_path)
    save_json(slices_full, sf_path)

    print("\n================ TEST WARM ================")
    print(df_tw.to_string(index=False))
    print("\n================ TEST FULL ================")
    print(df_tf.to_string(index=False))
    print("\n================ COST SUMMARY ================")
    print(df_cost.to_string(index=False))


if __name__ == "__main__":
    main()
