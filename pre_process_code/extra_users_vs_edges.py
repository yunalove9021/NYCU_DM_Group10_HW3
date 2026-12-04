"""獨立腳本 (不屬於 s01–s08 流程): 依評論則數, 比較「人數佔比」與「邊數佔比」。

評論則數 = 5-core 使用者 (42,639 人) 遊玩 >= 2 小時的評論數。資料範圍用 --stage 選 (見 extra_common.py):
    all (預設) = 所有期間、所有遊戲; val = 2016 以前的圖; test = 2017/06 以前的圖。
對每個則數 n:
    人數佔比 = 剛好 n 則的使用者數 / 全部使用者數
    邊數佔比 = 這些使用者的邊數總和 (n × 人數) / 全部邊數

用法:
    python extra_users_vs_edges.py                  # 所有期間 (預設 --stage all), 畫到 40, 超過合併成 41+
    python extra_users_vs_edges.py --log            # y 軸對數刻度
    python extra_users_vs_edges.py --stage test --cap 30

輸出 (processed/):
    users_vs_edges_by_review_count_{stage}.csv      完整數字 (不受 --cap 影響)
    fig_users_vs_edges_{stage}.png                  (加 --log 時為 ..._{stage}_log.png)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from extra_common import DESC, STAGES, review_counts

BLUE, ORANGE, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--cap", type=int, default=40, help="超過此則數的使用者合併成最後一組")
    ap.add_argument("--log", action="store_true", help="y 軸用對數刻度")
    args = ap.parse_args()

    n = review_counts(args.stage)
    n_users, n_edges = len(n), int(n.sum())

    # 完整統計表
    t = n.value_counts().sort_index().rename_axis("n_reviews").reset_index(name="users")
    t["edges"] = t["n_reviews"] * t["users"]
    t["users_%"] = (t["users"] / n_users * 100).round(3)
    t["edges_%"] = (t["edges"] / n_edges * 100).round(3)
    t["cum_users_%"] = (t["users"].cumsum() / n_users * 100).round(2)
    t["cum_edges_%"] = (t["edges"].cumsum() / n_edges * 100).round(2)
    assert t["edges"].sum() == n_edges
    t.to_csv(C.OUT_DIR / f"users_vs_edges_by_review_count_{args.stage}.csv", index=False)

    # 圖用的分組: lo..cap 每個值一組, 超過 cap 合併
    lo = int(n.min())
    vals = list(range(lo, args.cap + 1))
    tail = t[t["n_reviews"] > args.cap]
    row = t.set_index("n_reviews")
    users_pct = [row["users_%"].get(v, 0.0) for v in vals] + [tail["users"].sum() / n_users * 100]
    edges_pct = [row["edges_%"].get(v, 0.0) for v in vals] + [tail["edges"].sum() / n_edges * 100]
    labels = [str(v) for v in vals] + [f"{args.cap + 1}+"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(max(12, 0.42 * len(labels) + 2), 5))
    x = np.arange(len(labels))
    w = 0.4
    ax.bar(x - w / 2, users_pct, w - 0.02, color=BLUE, linewidth=0, label="% of users")
    ax.bar(x + w / 2, edges_pct, w - 0.02, color=ORANGE, linewidth=0, label="% of edges")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if args.log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    else:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Reviews (≥2 h) per user")
    ax.set_ylabel("Share" + (" (log scale)" if args.log else ""))
    ax.set_title(f"Users vs. edges by number of reviews (5-core users, {DESC[args.stage]}; "
                 f"{n_users:,} users, {n_edges:,} edges = ≥2 h reviews)", loc="left", color=TXT)
    ax.legend(frameon=False, fontsize=9, loc="upper center")

    # 選擇性標註: 只標最後合併組 (旁邊有空間); 最前面幾組的關鍵數字寫在右上角說明
    top = max(max(users_pct), max(edges_pct))
    i = len(labels) - 1
    for dx, v in [(-w / 2, users_pct[i]), (w / 2, edges_pct[i])]:
        y = v * 1.15 if args.log else v + top * 0.012
        ax.text(x[i] + dx, y, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=TXT)
    first2 = t[t["n_reviews"] <= lo + 1]
    note = (f"{lo}–{lo + 1} reviews: {first2['users'].sum() / n_users * 100:.1f}% of users, "
            f"{first2['edges'].sum() / n_edges * 100:.1f}% of edges\n"
            f"{args.cap + 1}+ reviews: {users_pct[-1]:.1f}% of users, {edges_pct[-1]:.1f}% of edges")
    ax.text(0.99, 0.96, note, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            color=TXT2, linespacing=1.5)
    if args.log:
        ax.set_ylim(top=top * 3)
    else:
        ax.set_ylim(0, top * 1.08)
    ax.grid(axis="y", color="#efefef")
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = C.OUT_DIR / f"fig_users_vs_edges_{args.stage}{'_log' if args.log else ''}.png"
    plt.savefig(out, dpi=160)
    print(t.head(8).to_string(index=False))
    print(f"> {args.cap}: users {tail['users'].sum():,} ({users_pct[-1]:.2f}%), "
          f"edges {tail['edges'].sum():,} ({edges_pct[-1]:.2f}%)")
    print(f"已輸出 {out}")


if __name__ == "__main__":
    main()
