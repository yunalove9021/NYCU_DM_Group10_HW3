"""Two-stage temporal experiment runner for SASRec (Full CE) and BERT4Rec.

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
from src.models.sequential import BERT4Rec, SASRec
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


def _build_local_item_map(dataset: SteamDataset) -> np.ndarray:
    """Map global 0-based item_idx -> local warm index [0..V_warm-1], -100 if out-of-graph."""
    mapping = np.full(dataset.num_items, -100, dtype=np.int64)
    for local_idx, global_idx in enumerate(dataset.in_graph_items):
        mapping[int(global_idx)] = local_idx
    return mapping


def _build_sasrec_tensors(
    dataset: SteamDataset, max_len: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build GPU-resident left-padded (input_tokens, target_local_ids) for all users."""
    seqs = dataset.build_user_sequences()
    g2l = _build_local_item_map(dataset)

    inp_list, tgt_list = [], []
    for seq in seqs:
        if len(seq) < 2:
            continue
        sub = seq[-(max_len + 1) :]
        inp = sub[:-1] + 1  # 1-based token IDs
        tgt = g2l[sub[1:]]  # local warm item indices
        L = len(inp)
        row_inp = np.zeros(max_len, dtype=np.int64)
        row_tgt = np.full(max_len, -100, dtype=np.int64)
        row_inp[-L:] = inp
        row_tgt[-L:] = tgt
        inp_list.append(row_inp)
        tgt_list.append(row_tgt)

    inp_t = torch.from_numpy(np.asarray(inp_list, dtype=np.int64)).to(device)
    tgt_t = torch.from_numpy(np.asarray(tgt_list, dtype=np.int64)).to(device)
    return inp_t, tgt_t


def _build_bert4rec_tensors(
    dataset: SteamDataset, max_len: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build GPU-resident left-padded (seq_tokens, local_ids) for dynamic Cloze masking."""
    seqs = dataset.build_user_sequences()
    g2l = _build_local_item_map(dataset)

    seq_list, loc_list = [], []
    for seq in seqs:
        if len(seq) < 2:
            continue
        sub = seq[-max_len:]
        L = len(sub)
        row_seq = np.zeros(max_len, dtype=np.int64)
        row_loc = np.full(max_len, -100, dtype=np.int64)
        row_seq[-L:] = sub + 1
        row_loc[-L:] = g2l[sub]
        seq_list.append(row_seq)
        loc_list.append(row_loc)

    seq_t = torch.from_numpy(np.asarray(seq_list, dtype=np.int64)).to(device)
    loc_t = torch.from_numpy(np.asarray(loc_list, dtype=np.int64)).to(device)
    return seq_t, loc_t


def _make_seq_model(
    model_name: str, dataset: SteamDataset, m_cfg: Dict[str, Any], device: torch.device
) -> torch.nn.Module:
    common = dict(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        in_graph_items=dataset.in_graph_items,
        emb_dim=int(m_cfg.get("emb_dim", 64)),
        max_len=int(m_cfg.get("max_len", 50)),
        n_layers=int(m_cfg.get("n_layers", 2)),
        n_heads=int(m_cfg.get("n_heads", 2)),
        dropout=float(m_cfg.get("dropout", 0.2)),
    )
    if model_name == "sasrec":
        return SASRec(**common).to(device)
    if model_name == "bert4rec":
        return BERT4Rec(**common).to(device)
    raise ValueError(f"Unsupported sequential model: {model_name}")


def _train_one_epoch(
    model_name: str,
    model: torch.nn.Module,
    tensors: Tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    m_cfg: Dict[str, Any],
    device: torch.device,
) -> float:
    model.train()
    x_all, y_all = tensors
    n = x_all.shape[0]
    perm = torch.randperm(n, device=device)

    total_loss = 0.0
    n_steps = 0
    mask_prob = float(m_cfg.get("mask_prob", 0.2))
    last_mask_prob = float(m_cfg.get("last_mask_prob", 0.2))

    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        bx = x_all[idx]
        by = y_all[idx]

        optimizer.zero_grad(set_to_none=True)
        if model_name == "sasrec":
            loss = model.compute_seq_loss(bx, by)
        else:
            valid = bx != 0
            bsz = bx.shape[0]
            is_last = torch.rand(bsz, device=device) < last_mask_prob

            rnd_mask = (torch.rand(bx.shape, device=device) < mask_prob) & valid
            empty_rows = rnd_mask.sum(dim=1) == 0
            if empty_rows.any():
                rnd_mask[empty_rows, -1] = valid[empty_rows, -1]

            last_mask = torch.zeros_like(valid)
            last_mask[:, -1] = valid[:, -1]

            final_mask = torch.where(is_last.unsqueeze(1), last_mask, rnd_mask)
            masked_seq = torch.where(final_mask, model.mask_token_id, bx)
            tgt = torch.where(final_mask, by, -100)
            loss = model.compute_cloze_loss(masked_seq, tgt)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += float(loss.item())
        n_steps += 1
    return total_loss / max(n_steps, 1)


def _train_val_stage_seq(
    model_name: str,
    ds_val: SteamDataset,
    m_cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
    ks: Sequence[int],
) -> Tuple[int, CandidateEvalOutput, CandidateEvalOutput]:
    seed_everything(seed)
    model = _make_seq_model(model_name, ds_val, m_cfg, device)
    max_len = int(m_cfg.get("max_len", 50))
    tensors = (
        _build_sasrec_tensors(ds_val, max_len, device)
        if model_name == "sasrec"
        else _build_bert4rec_tensors(ds_val, max_len, device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg.get("lr", 0.001)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
    )
    batch_size = int(m_cfg.get("batch_size", 256))
    max_epochs = int(m_cfg.get("max_epochs", 60))
    eval_every = int(m_cfg.get("eval_every", 2))
    patience = int(m_cfg.get("patience", 6))

    best_score = -1.0
    best_epoch = eval_every
    best_state = None
    best_warm: CandidateEvalOutput | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        avg_loss = _train_one_epoch(
            model_name, model, tensors, optimizer, batch_size, m_cfg, device
        )
        if epoch % eval_every == 0 or epoch == max_epochs:
            w_out = evaluate_candidates(model, ds_val, kind="warm", ks=ks, device=device)
            score = w_out.summary["NDCG@10"]
            print(
                f"  [VAL {model_name:8s} ep={epoch:3d}] loss={avg_loss:.4f} | "
                f"val_warm HR@10={w_out.summary['HR@10']:.4f} NDCG@10={score:.4f}",
                flush=True,
            )
            if score > best_score + 1e-5:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_warm = w_out
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(
                        f"  [VAL {model_name:8s}] Early stop at ep={epoch} "
                        f"(best_epoch={best_epoch}, NDCG@10={best_score:.4f})",
                        flush=True,
                    )
                    break

    assert best_state is not None and best_warm is not None
    model.load_state_dict(best_state)
    best_full = evaluate_candidates(model, ds_val, kind="full", ks=ks, device=device)
    print(
        f"  [VAL {model_name:8s} BEST ep={best_epoch}] "
        f"val_warm NDCG@10={best_warm.summary['NDCG@10']:.4f} | "
        f"val_full NDCG@10={best_full.summary['NDCG@10']:.4f}",
        flush=True,
    )

    del model, tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_epoch, best_warm, best_full


def _train_test_stage_seq(
    model_name: str,
    ds_test: SteamDataset,
    m_cfg: Dict[str, Any],
    fixed_epochs: int,
    device: torch.device,
    seed: int,
    ks: Sequence[int],
) -> Tuple[CandidateEvalOutput, CandidateEvalOutput, CostTracker]:
    seed_everything(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = _make_seq_model(model_name, ds_test, m_cfg, device)
    max_len = int(m_cfg.get("max_len", 50))
    tensors = (
        _build_sasrec_tensors(ds_test, max_len, device)
        if model_name == "sasrec"
        else _build_bert4rec_tensors(ds_test, max_len, device)
    )

    cost = CostTracker(num_params=count_parameters(model), best_epoch=fixed_epochs)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg.get("lr", 0.001)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
    )
    batch_size = int(m_cfg.get("batch_size", 256))

    with timer() as t_tr:
        for ep in range(1, fixed_epochs + 1):
            _train_one_epoch(model_name, model, tensors, optimizer, batch_size, m_cfg, device)
            cost.epochs_run = ep
    cost.train_total_sec = t_tr["elapsed"]

    with timer() as t_inf:
        w_out = evaluate_candidates(model, ds_test, kind="warm", ks=ks, device=device)
    f_out = evaluate_candidates(model, ds_test, kind="full", ks=ks, device=device)
    cost.inference_total_sec = t_inf["elapsed"]
    cost.num_eval_users = len(w_out.per_user)
    if device.type == "cuda":
        cost.peak_gpu_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    del model, tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return w_out, f_out, cost


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SASRec & BERT4Rec experiments on Steam.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", type=str, nargs="+", default=["sasrec", "bert4rec"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    out_dir = Path(args.out_dir or exp_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device or exp_cfg.get("device", "cuda"))
    seeds: List[int] = args.seeds or list(exp_cfg.get("seeds", [42, 43, 44]))
    ks = tuple(exp_cfg.get("ks", [5, 10, 20]))

    print(f"[Sequential] Device={device}, Seeds={seeds}, Models={args.models}", flush=True)
    ds_val = SteamDataset(
        data_dir=exp_cfg["data_dir"],
        cache_dir=exp_cfg["cache_dir"],
        stage="val",
        drop_review_ratio=float(exp_cfg.get("drop_review_ratio", 0.0)),
        seed=seeds[0],
        load_reviews=False,
    )
    ds_test = SteamDataset(
        data_dir=exp_cfg["data_dir"],
        cache_dir=exp_cfg["cache_dir"],
        stage="test",
        drop_review_ratio=float(exp_cfg.get("drop_review_ratio", 0.0)),
        seed=seeds[0],
        load_reviews=False,
    )

    val_warm_new, val_full_new = [], []
    test_warm_new, test_full_new = [], []
    cost_new = []

    sw_path = out_dir / "slice_analysis_warm.json"
    sf_path = out_dir / "slice_analysis_full.json"
    slices_warm: Dict[str, Any] = load_json(sw_path) if sw_path.exists() else {}
    slices_full: Dict[str, Any] = load_json(sf_path) if sf_path.exists() else {}

    for m_name in args.models:
        m_cfg = dict(cfg["models"][m_name])
        print(f"\n================ {m_name.upper()} ================", flush=True)

        best_ep, val_w, val_f = _train_val_stage_seq(
            m_name, ds_val, m_cfg, device=device, seed=seeds[0], ks=ks
        )

        tw_sums, tf_sums, costs = [], [], []
        for s_idx, seed in enumerate(seeds):
            tw, tf, cost = _train_test_stage_seq(
                m_name, ds_test, m_cfg, fixed_epochs=best_ep, device=device, seed=seed, ks=ks
            )
            tw_sums.append(tw.summary)
            tf_sums.append(tf.summary)
            costs.append(cost.to_dict())
            print(
                f"  [TEST {m_name:8s} seed={seed}] "
                f"warm NDCG@10={tw.summary['NDCG@10']:.4f} HR@10={tw.summary['HR@10']:.4f} | "
                f"full NDCG@10={tf.summary['NDCG@10']:.4f} HR@10={tf.summary['HR@10']:.4f} | "
                f"time={cost.train_total_sec:.1f}s",
                flush=True,
            )
            if s_idx == 0:
                slices_warm[m_name] = tw.slices
                slices_full[m_name] = tf.slices

        val_warm_new.append(_fmt_summary_row(m_name, [val_w.summary]))
        val_full_new.append(_fmt_summary_row(m_name, [val_f.summary]))
        test_warm_new.append(_fmt_summary_row(m_name, tw_sums))
        test_full_new.append(_fmt_summary_row(m_name, tf_sums))
        cost_new.append(
            {
                "Model": m_name,
                "Params": costs[0]["num_params"],
                "Best_Epoch": best_ep,
                "Train_Sec": round(float(np.mean([c["train_total_sec"] for c in costs])), 2),
                "Infer_ms_per_user": round(
                    float(np.mean([c["inference_ms_per_user"] for c in costs])), 4
                ),
                "Peak_GPU_MB": round(float(np.max([c["peak_gpu_mb"] for c in costs])), 1),
            }
        )

    _upsert_csv_rows(out_dir / "val_warm_results.csv", val_warm_new)
    _upsert_csv_rows(out_dir / "val_full_results.csv", val_full_new)
    df_tw = _upsert_csv_rows(out_dir / "test_warm_results.csv", test_warm_new)
    df_tf = _upsert_csv_rows(out_dir / "test_full_results.csv", test_full_new)
    df_cost = _upsert_csv_rows(out_dir / "cost_results.csv", cost_new)
    save_json(slices_warm, sw_path)
    save_json(slices_full, sf_path)

    print("\n================ UPDATED TEST WARM ================")
    print(df_tw.to_string(index=False))
    print("\n================ UPDATED TEST FULL ================")
    print(df_tf.to_string(index=False))
    print("\n================ UPDATED COST ================")
    print(df_cost.to_string(index=False))


if __name__ == "__main__":
    main()
