"""3-Seed ReCAFR+SASRec loss ablation study.

Compares 5 controlled variants across 3 random seeds [42, 43, 44]:
  1. ReCAFR+SASRec (Full)          (SVD init + L_rev=0.10 + L_align=0.10, ep=20)
  2. w/o L_rev (SVD + L_align)     (SVD init + L_rev=0.00 + L_align=0.10, ep=20)
  3. w/o L_align (SVD + L_rev)     (SVD init + L_rev=0.10 + L_align=0.00, ep=20)
  4. w/o SVD Init (L_rev + L_align)(no SVD init + L_rev=0.10 + L_align=0.10, ep=20)
  5. SASRec (Pure Backbone, ep=30) (pure SASRec backbone, ep=30)

Evaluates on both `test_warm` and `test_full`, reporting 3-seed mean ± std,
Head/Tail/Cold slices, and user-level Bootstrap 95% CIs.

Outputs saved to `results/` by default:
  - ablation_sasrec_loss_warm.csv
  - ablation_sasrec_loss_full.csv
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
    _train_one_epoch_recafr_seq,
)
from scripts.run_sequential_experiments import (
    _build_sasrec_tensors,
    _make_seq_model,
    _train_one_epoch,
)
from src.data.steam_dataset import SteamDataset
from src.eval.evaluator import CandidateEvalOutput, evaluate_candidates
from src.eval.metrics import bootstrap_ci_difference, bootstrap_ci_metric
from src.models.sequential.recafr_seq import ReCAFRSeq
from src.models.sequential.sasrec import SASRec
from src.utils import resolve_device, save_json, seed_everything, timer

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

BOOT_METRICS = ("HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20", "MRR")


def average_per_user_across_seeds(
    per_user_list: Sequence[Dict[int, Dict[str, float]]],
) -> Dict[int, Dict[str, float]]:
    """Average each user's per-metric score across multiple training seeds."""
    users = sorted(per_user_list[0].keys())
    metrics = list(per_user_list[0][users[0]].keys())
    avg_out: Dict[int, Dict[str, float]] = {}
    for u in users:
        avg_out[u] = {
            m: float(np.mean([pu[u][m] for pu in per_user_list])) for m in metrics
        }
    return avg_out


def _run_pure_sasrec_seed(
    ds_test: SteamDataset,
    m_cfg: Dict[str, Any],
    fixed_epochs: int,
    seed: int,
    ks: Sequence[int],
    device: torch.device,
) -> Tuple[CandidateEvalOutput, CandidateEvalOutput, float]:
    seed_everything(seed)
    model = _make_seq_model("sasrec", ds_test, m_cfg, device)
    max_len = int(m_cfg.get("max_len", 50))
    tensors = _build_sasrec_tensors(ds_test, max_len, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg.get("lr", 0.001)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
    )
    batch_size = int(m_cfg.get("batch_size", 256))
    with timer() as t_tr:
        for _ in range(fixed_epochs):
            _train_one_epoch("sasrec", model, tensors, optimizer, batch_size, m_cfg, device)

    w_out = evaluate_candidates(model, ds_test, kind="warm", ks=ks, device=device)
    f_out = evaluate_candidates(model, ds_test, kind="full", ks=ks, device=device)

    del model, tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return w_out, f_out, t_tr["elapsed"]


def _run_recafr_sasrec_variant_seed(
    ds_test: SteamDataset,
    m_cfg: Dict[str, Any],
    lambda_rev: float,
    lambda_align: float,
    use_text_init: bool,
    fixed_epochs: int,
    seed: int,
    ks: Sequence[int],
    device: torch.device,
) -> Tuple[CandidateEvalOutput, CandidateEvalOutput, float]:
    seed_everything(seed)
    max_len = int(m_cfg.get("max_len", 50))
    tensors = _build_tensors_with_users("sasrec", ds_test, max_len, device)
    backbone = SASRec(
        num_users=ds_test.num_users,
        num_items=ds_test.num_items,
        in_graph_items=ds_test.in_graph_items,
        emb_dim=int(m_cfg.get("emb_dim", 64)),
        max_len=max_len,
        n_layers=int(m_cfg.get("n_layers", 2)),
        n_heads=int(m_cfg.get("n_heads", 2)),
        dropout=float(m_cfg.get("dropout", 0.2)),
    )
    model = ReCAFRSeq(
        backbone=backbone,
        dataset=ds_test,
        lambda_rev=float(lambda_rev),
        lambda_align=float(lambda_align),
        cl_temp=float(m_cfg.get("cl_temp", 0.2)),
        use_text_init=bool(use_text_init),
        use_user_cl=bool(m_cfg.get("use_user_cl", True)),
        use_item_cl=bool(m_cfg.get("use_item_cl", True)),
        init_scale=0.02,
        view_seed=seed,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(m_cfg.get("lr", 0.001)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
    )
    batch_size = int(m_cfg.get("batch_size", 256))
    with timer() as t_tr:
        for _ in range(fixed_epochs):
            _train_one_epoch_recafr_seq(model, tensors, optimizer, batch_size, m_cfg, device)

    w_out = evaluate_candidates(model, ds_test, kind="warm", ks=ks, device=device)
    f_out = evaluate_candidates(model, ds_test, kind="full", ks=ks, device=device)

    del model, tensors
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return w_out, f_out, t_tr["elapsed"]


def _fmt_mean_std(vals: Sequence[float]) -> str:
    return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed ReCAFR+SASRec loss ablation.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--recafr_epochs", type=int, default=20)
    parser.add_argument("--sasrec_epochs", type=int, default=30)
    parser.add_argument("--lambda_cl", type=float, default=0.10)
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

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / exp_cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    ks = tuple(exp_cfg.get("ks", [5, 10, 20]))
    seeds = list(args.seeds)

    ds_test = SteamDataset(
        data_dir=data_dir,
        cache_dir=cache_dir,
        stage="test",
        drop_review_ratio=0.0,
        seed=seeds[0],
        load_reviews=True,
    )
    print(f"[SASRec-Ablation] {ds_test.summary()}", flush=True)
    print(
        f"[SASRec-Ablation] Device={device} | Seeds={seeds} | lambda={args.lambda_cl} | ep={args.recafr_epochs}",
        flush=True,
    )

    sas_cfg = dict(cfg["models"]["sasrec"])
    rec_cfg = dict(cfg["models"]["recafr_sasrec"])

    variants = [
        {
            "key": "recafr_sasrec_full",
            "label": "ReCAFR+SASRec (Full)",
            "kind": "recafr",
            "lambda_rev": args.lambda_cl,
            "lambda_align": args.lambda_cl,
            "use_text_init": True,
            "epochs": args.recafr_epochs,
        },
        {
            "key": "recafr_sasrec_wo_rev",
            "label": "w/o L_rev (SVD + L_align)",
            "kind": "recafr",
            "lambda_rev": 0.0,
            "lambda_align": args.lambda_cl,
            "use_text_init": True,
            "epochs": args.recafr_epochs,
        },
        {
            "key": "recafr_sasrec_wo_align",
            "label": "w/o L_align (SVD + L_rev)",
            "kind": "recafr",
            "lambda_rev": args.lambda_cl,
            "lambda_align": 0.0,
            "use_text_init": True,
            "epochs": args.recafr_epochs,
        },
        {
            "key": "recafr_sasrec_wo_init",
            "label": "w/o SVD Init (L_rev + L_align)",
            "kind": "recafr",
            "lambda_rev": args.lambda_cl,
            "lambda_align": args.lambda_cl,
            "use_text_init": False,
            "epochs": args.recafr_epochs,
        },
        {
            "key": "sasrec",
            "label": "SASRec (Pure Backbone, ep=30)",
            "kind": "pure",
            "lambda_rev": 0.0,
            "lambda_align": 0.0,
            "use_text_init": False,
            "epochs": args.sasrec_epochs,
        },
    ]

    warm_rows: List[Dict[str, Any]] = []
    full_rows: List[Dict[str, Any]] = []
    per_user_seed0_warm: Dict[str, Dict[int, Dict[str, float]]] = {}
    per_user_seed0_full: Dict[str, Dict[int, Dict[str, float]]] = {}
    per_user_avg_warm: Dict[str, Dict[int, Dict[str, float]]] = {}
    per_user_avg_full: Dict[str, Dict[int, Dict[str, float]]] = {}
    per_seed_records: Dict[str, Any] = {}

    for v in variants:
        vk = v["key"]
        print(
            f"\n================ {v['label']} (ep={v['epochs']}, l_rev={v['lambda_rev']}, "
            f"l_align={v['lambda_align']}, init={v['use_text_init']}) ================",
            flush=True,
        )
        w_sums, f_sums = [], []
        w_heads, w_tails, f_colds = [], [], []
        w_pus, f_pus = [], []
        tr_secs = []
        seed_logs = []

        for seed in seeds:
            if v["kind"] == "pure":
                w_out, f_out, sec = _run_pure_sasrec_seed(
                    ds_test, sas_cfg, v["epochs"], seed, ks, device
                )
            else:
                w_out, f_out, sec = _run_recafr_sasrec_variant_seed(
                    ds_test,
                    rec_cfg,
                    lambda_rev=v["lambda_rev"],
                    lambda_align=v["lambda_align"],
                    use_text_init=v["use_text_init"],
                    fixed_epochs=v["epochs"],
                    seed=seed,
                    ks=ks,
                    device=device,
                )
            w_sums.append(w_out.summary)
            f_sums.append(f_out.summary)
            w_heads.append(w_out.slices["pop_group"]["head"]["NDCG@10"])
            w_tails.append(w_out.slices["pop_group"]["tail"]["NDCG@10"])
            f_colds.append(f_out.slices["pop_group"]["cold"]["NDCG@10"])
            w_pus.append(w_out.per_user)
            f_pus.append(f_out.per_user)
            tr_secs.append(sec)
            seed_logs.append(
                {
                    "seed": seed,
                    "train_sec": round(sec, 2),
                    "warm": w_out.summary,
                    "full": f_out.summary,
                    "warm_head_ndcg10": round(w_heads[-1], 4),
                    "warm_tail_ndcg10": round(w_tails[-1], 4),
                    "full_cold_ndcg10": round(f_colds[-1], 4),
                }
            )
            print(
                f"  [seed={seed}] warm NDCG@10={w_out.summary['NDCG@10']:.4f} HR@10={w_out.summary['HR@10']:.4f} "
                f"Tail={w_tails[-1]:.4f} Cov@10={w_out.summary['Coverage@10']:.4f} | "
                f"full NDCG@10={f_out.summary['NDCG@10']:.4f} | {sec:.1f}s",
                flush=True,
            )

        per_user_seed0_warm[vk] = w_pus[0]
        per_user_seed0_full[vk] = f_pus[0]
        per_user_avg_warm[vk] = average_per_user_across_seeds(w_pus)
        per_user_avg_full[vk] = average_per_user_across_seeds(f_pus)
        per_seed_records[vk] = seed_logs

        b_w_n10 = bootstrap_ci_metric(
            per_user_avg_warm[vk], "NDCG@10", n_resamples=args.n_resamples
        )
        b_f_n10 = bootstrap_ci_metric(
            per_user_avg_full[vk], "NDCG@10", n_resamples=args.n_resamples
        )

        w_row: Dict[str, Any] = {
            "Variant": v["label"],
            "Key": vk,
            "Epochs": v["epochs"],
            "Lambda_Rev": v["lambda_rev"],
            "Lambda_Align": v["lambda_align"],
            "SVD_Init": v["use_text_init"],
        }
        f_row = dict(w_row)

        for col in METRIC_COLUMNS:
            w_row[col] = _fmt_mean_std([s[col] for s in w_sums])
            f_row[col] = _fmt_mean_std([s[col] for s in f_sums])

        w_row["Warm_Head_NDCG@10"] = _fmt_mean_std(w_heads)
        w_row["Warm_Tail_NDCG@10"] = _fmt_mean_std(w_tails)
        w_row["NDCG@10_95CI_3seed"] = f"[{b_w_n10['ci_low']:.4f}, {b_w_n10['ci_high']:.4f}]"
        w_row["Train_Sec"] = round(float(np.mean(tr_secs)), 2)

        f_row["Full_Cold_NDCG@10"] = _fmt_mean_std(f_colds)
        f_row["NDCG@10_95CI_3seed"] = f"[{b_f_n10['ci_low']:.4f}, {b_f_n10['ci_high']:.4f}]"
        f_row["Train_Sec"] = round(float(np.mean(tr_secs)), 2)

        warm_rows.append(w_row)
        full_rows.append(f_row)

    df_w = pd.DataFrame(warm_rows)
    df_f = pd.DataFrame(full_rows)
    df_w.to_csv(out_dir / "ablation_sasrec_loss_warm.csv", index=False)
    df_f.to_csv(out_dir / "ablation_sasrec_loss_full.csv", index=False)

    pair_specs = [
        ("recafr_sasrec_full", "recafr_sasrec_wo_rev"),
        ("recafr_sasrec_full", "recafr_sasrec_wo_align"),
        ("recafr_sasrec_full", "recafr_sasrec_wo_init"),
        ("recafr_sasrec_full", "sasrec"),
        ("recafr_sasrec_wo_rev", "recafr_sasrec_wo_align"),
        ("recafr_sasrec_wo_rev", "sasrec"),
        ("recafr_sasrec_wo_align", "sasrec"),
        ("recafr_sasrec_wo_init", "sasrec"),
    ]

    def _build_boot_bundle(pu_map: Dict[str, Dict[int, Dict[str, float]]]) -> Dict[str, Any]:
        single = {
            k: {
                met: bootstrap_ci_metric(pu, met, n_resamples=args.n_resamples)
                for met in BOOT_METRICS
            }
            for k, pu in pu_map.items()
        }
        paired = {}
        for a, b in pair_specs:
            paired[f"{a}_vs_{b}"] = {
                met: bootstrap_ci_difference(
                    pu_map[a], pu_map[b], metric=met, n_resamples=args.n_resamples
                )
                for met in BOOT_METRICS
            }
        return {"single_model": single, "paired_diff": paired}

    warm_3seed_bundle = _build_boot_bundle(per_user_avg_warm)

    if args.save_json:
        boot_payload = {
            "protocol": {
                "seeds": seeds,
                "n_resamples": args.n_resamples,
                "alpha": 0.05,
                "recafr_epochs": args.recafr_epochs,
                "sasrec_epochs": args.sasrec_epochs,
                "lambda_cl": args.lambda_cl,
                "n_warm_users": len(ds_test.eval_warm_df),
                "n_full_users": len(ds_test.eval_full_df),
            },
            "per_seed": per_seed_records,
            "warm_seed42": _build_boot_bundle(per_user_seed0_warm),
            "full_seed42": _build_boot_bundle(per_user_seed0_full),
            "warm_3seed_avg": warm_3seed_bundle,
            "full_3seed_avg": _build_boot_bundle(per_user_avg_full),
        }
        save_json(boot_payload, out_dir / "ablation_sasrec_loss_bootstrap.json")

    print("\n================ SASREC LOSS ABLATION: TEST WARM ================")
    print(
        df_w[
            [
                "Variant",
                "HR@10",
                "NDCG@10",
                "Warm_Head_NDCG@10",
                "Warm_Tail_NDCG@10",
                "Coverage@10",
                "NDCG@10_95CI_3seed",
            ]
        ].to_string(index=False)
    )
    print("\n================ SASREC LOSS ABLATION: TEST FULL ================")
    print(
        df_f[
            [
                "Variant",
                "HR@10",
                "NDCG@10",
                "MRR",
                "Coverage@10",
                "NDCG@10_95CI_3seed",
            ]
        ].to_string(index=False)
    )
    print("\n================ PAIRED BOOTSTRAP (WARM, 3-SEED AVG, NDCG@10) ================")
    for pname, pvals in warm_3seed_bundle["paired_diff"].items():
        n10 = pvals["NDCG@10"]
        print(
            f"  {pname:45s} | diff={n10['mean_diff']:+.4f} "
            f"95%CI=[{n10['ci_low']:+.4f}, {n10['ci_high']:+.4f}] "
            f"sig={n10['significant']} p={n10['p_value_approx']:.4f}"
        )


if __name__ == "__main__":
    main()
