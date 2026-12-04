"""Generate the two summary figures from saved JSON results:
  1. figures/fig_slice_item_pop.png                 — Item Popularity Slices (Head / Tail / Cold)
  2. figures/fig_error_analysis_deciles_coverage.png — 10-Decile NDCG@10 vs. Coverage@10
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_slice_item_pop(results_dir: Path, fig_dir: Path, save_pdf: bool = False) -> None:
    """Item Popularity Slices grouped bar chart for the 8 compared models."""
    sw = json.load(open(results_dir / "slice_analysis_warm.json", "r", encoding="utf-8"))
    sf = json.load(open(results_dir / "slice_analysis_full.json", "r", encoding="utf-8"))

    models = [
        ("lightgcn", "LightGCN", "#9ECAE1"),
        ("recafr_lightgcn", "ReCAFR+LightGCN", "#1F77B4"),
        ("simgcl", "SimGCL", "#FF9896"),
        ("recafr_simgcl", "ReCAFR+SimGCL", "#D62728"),
        ("bert4rec", "BERT4Rec", "#C5B0D5"),
        ("recafr_bert4rec", "ReCAFR+BERT4Rec", "#7B3294"),
        ("sasrec", "SASRec", "#A1D99B"),
        ("recafr_sasrec", "ReCAFR+SASRec", "#1B7837"),
    ]

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=300)

    first_m = models[0][0]
    n_head = int(round(sw[first_m]["pop_group"]["head"]["count"]))
    n_tail = int(round(sw[first_m]["pop_group"]["tail"]["count"]))
    n_cold = int(round(sf[first_m]["pop_group"]["cold"]["count"]))
    pop_labels = [
        f"Warm Head\n(n={n_head:,})",
        f"Warm Tail\n(n={n_tail:,})",
        f"Full Cold\n(n={n_cold:,})",
    ]
    x = np.arange(len(pop_labels))
    n_m = len(models)
    width = 0.095
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

    vals_by_model: Dict[str, List[float]] = {}
    for idx, (mk, lbl, bar_col) in enumerate(models):
        vals = [
            sw[mk]["pop_group"]["head"]["NDCG@10"],
            sw[mk]["pop_group"]["tail"]["NDCG@10"],
            sf[mk]["pop_group"]["cold"]["NDCG@10"],
        ]
        vals_by_model[mk] = vals
        is_rec = mk.startswith("recafr")
        ax.bar(
            x + offsets[idx],
            vals,
            width=width * 0.90,
            color=bar_col,
            edgecolor="#111111" if is_rec else "white",
            linewidth=0.85 if is_rec else 0.45,
            label=lbl,
            zorder=3,
        )

    tail_pairs = [
        ("lightgcn", "recafr_lightgcn", 1, "#1F77B4", 0.015),
        ("simgcl", "recafr_simgcl", 3, "#D62728", 0.052),
        ("bert4rec", "recafr_bert4rec", 5, "#7B3294", 0.018),
        ("sasrec", "recafr_sasrec", 7, "#1B7837", 0.055),
    ]
    for base_k, rec_k, bar_idx, col, dy in tail_pairs:
        b_v = vals_by_model[base_k][1]
        r_v = vals_by_model[rec_k][1]
        pct = (r_v - b_v) / b_v * 100.0
        bx = x[1] + offsets[bar_idx]
        if dy > 0.03:
            ax.annotate(
                f"+{pct:.1f}%",
                xy=(bx, r_v + 0.004),
                xytext=(bx, r_v + dy),
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.85, shrinkA=1, shrinkB=1),
            )
        else:
            ax.text(
                bx,
                r_v + dy,
                f"+{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=col,
            )

    head_best = max(vals_by_model["sasrec"][0], vals_by_model["recafr_sasrec"][0])
    cold_max = max(vals[2] for vals in vals_by_model.values())
    cold_cap = math.ceil(cold_max * 200.0) / 200.0
    ax.text(
        x[0] + 0.5 * (offsets[6] + offsets[7]),
        head_best + 0.014,
        f"{head_best:.3f}\n(Seq. Best)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#1B7837",
    )
    ax.text(
        x[2],
        0.042,
        f"All models ≤ {cold_cap:.3f}\n(zero-interaction cold limit)",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#555555",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(pop_labels, fontsize=10.0)
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0.0, 0.695)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.8)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
        fontsize=9.1,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.suptitle(
        "Item Popularity Slices (Head / Tail / Cold): Graph CF vs. Sequential & ReCAFR",
        y=1.10,
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = fig_dir / "fig_slice_item_pop.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(fig_dir / "fig_slice_item_pop.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def plot_error_deciles(results_dir: Path, fig_dir: Path, save_pdf: bool = False) -> None:
    """10-decile user activity bar charts for NDCG@10 and Coverage@10."""
    deciles = json.load(open(results_dir / "error_analysis_deciles.json", "r", encoding="utf-8"))["deciles"]
    x = np.arange(len(deciles))
    x_labels = [
        f"{d['decile']}\n({d['n_train_min']}"
        + (f"–{d['n_train_max']})" if d["n_train_min"] != d["n_train_max"] else ")")
        for d in deciles
    ]

    bar_models = [
        ("lightgcn", "LightGCN", "#9ECAE1", False),
        ("recafr_lightgcn", "ReCAFR+LightGCN", "#1F77B4", True),
        ("sasrec", "SASRec", "#A1D99B", False),
        ("recafr_sasrec", "ReCAFR+SASRec", "#1B7837", True),
    ]
    n_b = len(bar_models)
    width = 0.19
    offsets = (np.arange(n_b) - (n_b - 1) / 2.0) * width
    yticks = np.arange(0.35, 0.601, 0.05)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.0), dpi=300, sharex=True)

    for idx, (mk, lbl, col, is_rec) in enumerate(bar_models):
        vals = [d["models"][mk]["NDCG@10"] for d in deciles]
        ax1.bar(
            x + offsets[idx],
            vals,
            width=width * 0.90,
            color=col,
            edgecolor="#111111" if is_rec else "white",
            linewidth=0.85 if is_rec else 0.45,
            label=lbl,
            zorder=3,
        )

    ax1.set_ylabel("NDCG@10 (Test Warm)")
    ax1.set_ylim(0.35, 0.60)
    ax1.set_yticks(yticks)
    ax1.set_title("(a) Ranking Accuracy (NDCG@10)", fontweight="bold", fontsize=11.0, pad=8)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.8)

    for idx, (mk, lbl, col, is_rec) in enumerate(bar_models):
        vals = [d["models"][mk]["Coverage@10"] for d in deciles]
        ax2.bar(
            x + offsets[idx],
            vals,
            width=width * 0.90,
            color=col,
            edgecolor="#111111" if is_rec else "white",
            linewidth=0.85 if is_rec else 0.45,
            zorder=3,
        )

    decile_n = int(round(np.mean([d["count"] for d in deciles])))
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.9)
    ax2.set_xlabel(f"User Activity Deciles (Equal-Size Bins, n ≈ {decile_n:,} Users per Decile; Training Games in Parentheses)")
    ax2.set_ylabel("Coverage@10 (Equal-N)")
    ax2.set_ylim(0.35, 0.60)
    ax2.set_yticks(yticks)
    ax2.set_title("(b) Catalog Coverage (Coverage@10)", fontweight="bold", fontsize=11.0, pad=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=9.8,
        columnspacing=1.4,
    )
    fig.suptitle(
        "10-Decile User Activity Error Analysis: NDCG@10 vs. Coverage@10",
        y=1.06,
        fontsize=12.6,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png = fig_dir / "fig_error_analysis_deciles_coverage.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(fig_dir / "fig_error_analysis_deciles_coverage.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Item Popularity Slices and 10-Decile Error Analysis.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--fig_dir", type=str, default="figures")
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDF versions.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    plot_slice_item_pop(results_dir, fig_dir, save_pdf=args.pdf)
    plot_error_deciles(results_dir, fig_dir, save_pdf=args.pdf)


if __name__ == "__main__":
    main()
