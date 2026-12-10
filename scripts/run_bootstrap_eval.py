"""Single-model and paired user-level Bootstrap 95% CI evaluation for all 8 models.

Trains each of the 8 compared models on the test-stage training split at its
selected `Best_Epoch` from `results/cost_results.csv` (seed=42), evaluates on
both `test_warm` and `test_full`, and computes:
  1. Single-model user-level Bootstrap 95% CIs (HR@5/10/20, NDCG@5/10/20, MRR)
  2. Paired user-level Bootstrap 95% CIs (A - B) across key model comparisons

Outputs saved to `results/` by default:
  - bootstrap_ci_summary.csv
  - bootstrap_ci_paired_summary.csv
"""

from __future__ import annotations

import argparse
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

from scripts.run_recafr_seq_experiments import (
    _build_tensors_with_users,
    _make_recafr_seq_model,
    _train_one_epoch_recafr_seq,
)
from scripts.run_sequential_experiments import (
    _build_bert4rec_tensors,
    _build_sasrec_tensors,
    _make_seq_model,
    _train_one_epoch,
)
from src.data.steam_dataset import SteamDataset
from src.eval.evaluator import CandidateEvalOutput, evaluate_candidates
from src.eval.metrics import bootstrap_ci_difference
from src.trainer import build_graph_model
from src.utils import resolve_device, save_json, seed_everything, timer

MODEL_ORDER = (
    "lightgcn",
    "simgcl",
    "recafr_lightgcn",
    "recafr_simgcl",
    "bert4rec",
    "recafr_bert4rec",
    "sasrec",
    "recafr_sasrec",
)

BOOT_METRICS = ("HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20", "MRR")

PAIRED_COMPARISONS = (
    ("recafr_lightgcn", "lightgcn"),
    ("recafr_simgcl", "simgcl"),
    ("recafr_bert4rec", "bert4rec"),
    ("recafr_sasrec", "sasrec"),
    ("sasrec", "bert4rec"),
    ("recafr_sasrec", "recafr_bert4rec"),
    ("recafr_sasrec", "recafr_lightgcn"),
    ("recafr_sasrec", "recafr_simgcl"),
    ("simgcl", "lightgcn"),
)


def _load_best_epochs(cost_csv: Path) -> Dict[str, int]:
    df = pd.read_csv(cost_csv)
    return {str(r["Model"]): int(r["Best_Epoch"]) for _, r in df.iterrows()}


def _train_and_eval_one(
    m_name: str,
    ds_test: SteamDataset,
    cfg: Dict[str, Any],
    fixed_epochs: int,
    recafr_seq_lambda: float,
    seed: int,
    n_resamples: int,
    ks: Sequence[int],
    device: torch.device,
) -> Tuple[CandidateEvalOutput, CandidateEvalOutput, float]:
    seed_everything(seed)
    train_cfg = dict(cfg["train"])
    m_cfg = dict(cfg["models"][m_name])

    with timer() as t_tr:
        if m_name in ("lightgcn", "simgcl", "recafr_lightgcn", "recafr_simgcl"):
            model = build_graph_model(m_name, ds_test, m_cfg).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))
            rng = np.random.default_rng(seed)
            bsz = int(train_cfg["batch_size"])
            for _ in range(fixed_epochs):
                model.train()
                for bu, bp, bn, be in ds_test.sample_bpr_epoch(bsz, rng):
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
            tensors = None
        elif m_name in ("sasrec", "bert4rec"):
            model = _make_seq_model(m_name, ds_test, m_cfg, device)
            max_len = int(m_cfg.get("max_len", 50))
            tensors = (
                _build_sasrec_tensors(ds_test, max_len, device)
                if m_name == "sasrec"
                else _build_bert4rec_tensors(ds_test, max_len, device)
            )
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=float(m_cfg.get("lr", 0.001)),
                weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
            )
            bsz = int(m_cfg.get("batch_size", 256))
            for _ in range(fixed_epochs):
                _train_one_epoch(m_name, model, tensors, opt, bsz, m_cfg, device)
        elif m_name in ("recafr_sasrec", "recafr_bert4rec"):
            base_name = "sasrec" if m_name == "recafr_sasrec" else "bert4rec"
            max_len = int(m_cfg.get("max_len", 50))
            tensors = _build_tensors_with_users(base_name, ds_test, max_len, device)
            model = _make_recafr_seq_model(
                m_name, ds_test, m_cfg, recafr_seq_lambda, seed, device
            )
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=float(m_cfg.get("lr", 0.001)),
                weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
            )
            bsz = int(m_cfg.get("batch_size", 256))
            for _ in range(fixed_epochs):
                _train_one_epoch_recafr_seq(model, tensors, opt, bsz, m_cfg, device)
        else:
            raise ValueError(f"Unknown model: {m_name}")

    w_out = evaluate_candidates(
        model,
        ds_test,
        kind="warm",
        ks=ks,
        device=device,
        compute_bootstrap=True,
        n_bootstrap=n_resamples,
        bootstrap_seed=seed,
    )
    f_out = evaluate_candidates(
        model,
        ds_test,
        kind="full",
        ks=ks,
        device=device,
        compute_bootstrap=True,
        n_bootstrap=n_resamples,
        bootstrap_seed=seed,
    )

    del model, tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return w_out, f_out, t_tr["elapsed"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute single-model and paired Bootstrap 95% CIs for all 8 models."
    )
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recafr_seq_lambda", type=float, default=0.10)
    parser.add_argument("--n_resamples", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--save_json",
        action="store_true",
        help="Optionally also save raw JSON bootstrap outputs.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    data_dir = ROOT / exp_cfg["data_dir"]
    cache_dir = ROOT / exp_cfg["cache_dir"]
    cost_csv = ROOT / exp_cfg["output_dir"] / "cost_results.csv"

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / exp_cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    ks = tuple(exp_cfg.get("ks", [5, 10, 20]))

    best_epochs = _load_best_epochs(cost_csv)
    ds_test = SteamDataset(
        data_dir=data_dir,
        cache_dir=cache_dir,
        stage="test",
        drop_review_ratio=0.0,
        seed=args.seed,
        load_reviews=True,
    )
    print(f"[Bootstrap-Eval] {ds_test.summary()}", flush=True)
    print(
        f"[Bootstrap-Eval] Best epochs: {best_epochs} | seed={args.seed} | resamples={args.n_resamples}",
        flush=True,
    )

    warm_outs: Dict[str, CandidateEvalOutput] = {}
    full_outs: Dict[str, CandidateEvalOutput] = {}

    for m_name in MODEL_ORDER:
        ep = best_epochs[m_name]
        w_out, f_out, sec = _train_and_eval_one(
            m_name,
            ds_test,
            cfg,
            fixed_epochs=ep,
            recafr_seq_lambda=args.recafr_seq_lambda,
            seed=args.seed,
            n_resamples=args.n_resamples,
            ks=ks,
            device=device,
        )
        warm_outs[m_name] = w_out
        full_outs[m_name] = f_out
        print(
            f"  [{m_name:15s} ep={ep:2d}] warm NDCG@10={w_out.summary['NDCG@10']:.4f} "
            f"HR@10={w_out.summary['HR@10']:.4f} | "
            f"full NDCG@10={f_out.summary['NDCG@10']:.4f} "
            f"HR@10={f_out.summary['HR@10']:.4f} | {sec:.1f}s",
            flush=True,
        )

    def _compute_stage(
        outs: Dict[str, CandidateEvalOutput], stage_name: str
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        single_json: Dict[str, Any] = {}
        paired_json: Dict[str, Any] = {}
        single_rows: List[Dict[str, Any]] = []
        paired_rows: List[Dict[str, Any]] = []

        for m in MODEL_ORDER:
            single_json[m] = {met: outs[m].bootstrap_ci[met] for met in BOOT_METRICS}
            s_row: Dict[str, Any] = {"Split": stage_name, "Model": m}
            for met in BOOT_METRICS:
                b = single_json[m][met]
                s_row[met] = f"{b['mean']:.4f} [{b['ci_low']:.4f}, {b['ci_high']:.4f}]"
            single_rows.append(s_row)

        for a, b in PAIRED_COMPARISONS:
            pkey = f"{a}_vs_{b}"
            paired_json[pkey] = {
                met: bootstrap_ci_difference(
                    outs[a].per_user,
                    outs[b].per_user,
                    metric=met,
                    n_resamples=args.n_resamples,
                    seed=args.seed,
                )
                for met in BOOT_METRICS
            }
            n10 = paired_json[pkey]["NDCG@10"]
            h10 = paired_json[pkey]["HR@10"]
            mrr = paired_json[pkey]["MRR"]
            paired_rows.append(
                {
                    "Split": stage_name,
                    "Comparison": f"{a} vs {b}",
                    "Delta_NDCG@10": f"{n10['mean_diff']:+.4f}",
                    "NDCG@10_95CI": f"[{n10['ci_low']:+.4f}, {n10['ci_high']:+.4f}]",
                    "NDCG@10_p": f"{n10['p_value_approx']:.4f}",
                    "NDCG@10_Sig": n10["significant"],
                    "Delta_HR@10": f"{h10['mean_diff']:+.4f}",
                    "HR@10_95CI": f"[{h10['ci_low']:+.4f}, {h10['ci_high']:+.4f}]",
                    "HR@10_Sig": h10["significant"],
                    "Delta_MRR": f"{mrr['mean_diff']:+.4f}",
                    "MRR_95CI": f"[{mrr['ci_low']:+.4f}, {mrr['ci_high']:+.4f}]",
                }
            )

        payload = {
            "split": stage_name,
            "seed": args.seed,
            "n_resamples": args.n_resamples,
            "alpha": 0.05,
            "n_users": len(outs[MODEL_ORDER[0]].per_user),
            "single_model": single_json,
            "paired_diff": paired_json,
        }
        return payload, single_rows, paired_rows

    warm_payload, warm_s_rows, warm_p_rows = _compute_stage(warm_outs, "test_warm")
    full_payload, full_s_rows, full_p_rows = _compute_stage(full_outs, "test_full")

    df_single = pd.DataFrame(warm_s_rows + full_s_rows)
    df_paired = pd.DataFrame(warm_p_rows + full_p_rows)
    df_single.to_csv(out_dir / "bootstrap_ci_summary.csv", index=False)
    df_paired.to_csv(out_dir / "bootstrap_ci_paired_summary.csv", index=False)

    if args.save_json:
        save_json(warm_payload, out_dir / "bootstrap_ci_warm.json")
        save_json(full_payload, out_dir / "bootstrap_ci_full.json")

    print("\n================ SINGLE-MODEL BOOTSTRAP 95% CI ================")
    print(df_single[["Split", "Model", "HR@10", "NDCG@10", "MRR"]].to_string(index=False))
    print("\n================ PAIRED BOOTSTRAP 95% CI ================")
    print(
        df_paired[
            [
                "Split",
                "Comparison",
                "Delta_NDCG@10",
                "NDCG@10_95CI",
                "NDCG@10_p",
                "NDCG@10_Sig",
                "Delta_HR@10",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
