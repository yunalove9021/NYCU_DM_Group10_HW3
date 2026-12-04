"""獨立腳本 (不屬於 s01–s08 流程): 每位使用者的評論則數分布。

評論則數 = 5-core 使用者 (42,639 人) 遊玩 >= 2 小時的評論數。資料範圍用 --stage 選 (見 extra_common.py):
    all (預設) = 所有期間、所有遊戲; val = 2016 以前的圖; test = 2017/06 以前的圖。

用法:
    python extra_user_review_count.py                  # 所有期間 (預設 --stage all), 畫到 40, 超過合併成 41+
    python extra_user_review_count.py --stage test     # 只用 test stage 的圖 (2017/06 以前)
    python extra_user_review_count.py --cap 30 --log   # 改上限、y 軸改對數 (看清楚尾巴)

輸出 (processed/):
    users_by_review_count_{stage}.csv   每個則數有幾人 (完整, 不受 --cap 影響)
    fig_users_by_review_count_{stage}.png       (加 --log 時為 ..._{stage}_log.png)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from extra_common import DESC, STAGES, review_counts

BLUE, GRAY, TXT, TXT2 = "#257de0", "#9c9c9c", "#191919", "#666666"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--cap", type=int, default=40, help="超過此則數的使用者合併成最後一根")
    ap.add_argument("--log", action="store_true", help="y 軸用對數刻度")
    args = ap.parse_args()

    n = review_counts(args.stage)

    # 完整統計表 (每個出現過的則數)
    t = n.value_counts().sort_index().rename_axis("n_reviews").reset_index(name="users")
    t["share_%"] = (t["users"] / len(n) * 100).round(2)
    t["cumulative_%"] = t["share_%"].cumsum().round(2)
    t.to_csv(C.OUT_DIR / f"users_by_review_count_{args.stage}.csv", index=False)

    # 圖: lo..cap 每個值一根, 超過 cap 合併
    lo = int(n.min())
    vals = list(range(lo, args.cap + 1))
    counts = [int((n == v).sum()) for v in vals] + [int((n > args.cap).sum())]
    labels = [str(v) for v in vals] + [f"{args.cap + 1}+"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(max(10, 0.32 * len(counts) + 2), 4.8))
    x = np.arange(len(counts))
    ax.bar(x, counts, 0.8, color=BLUE, linewidth=0)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.6, len(counts) - 0.4)
    if args.log:
        ax.set_yscale("log")
    ax.set_xlabel("Reviews (≥2 h) per user")
    ax.set_ylabel("Users" + (" (log scale)" if args.log else ""))
    ax.set_title(f"Users by number of reviews (5-core users, {DESC[args.stage]}; "
                 f"{len(n):,} users)", loc="left", color=TXT)

    # 選擇性標註: 前三根與合併的最後一根
    for i in [0, 1, 2, len(counts) - 1]:
        y = counts[i]
        ax.text(x[i], y * (1.15 if args.log else 1) + (0 if args.log else max(counts) * 0.012),
                f"{y:,}", ha="center", va="bottom", fontsize=8, color=TXT)
    q = n.quantile([.5, .9, .99])
    ax.text(0.99, 0.96, f"median {q[.5]:.0f} · P90 {q[.9]:.0f} · P99 {q[.99]:.0f} · max {n.max()}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TXT2)
    ax.grid(axis="y", color="#efefef")
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = C.OUT_DIR / f"fig_users_by_review_count_{args.stage}{'_log' if args.log else ''}.png"
    plt.savefig(out, dpi=160)
    print(t.head(10).to_string(index=False))
    print(f"... 共 {len(t)} 種則數; 已輸出 {out}")


if __name__ == "__main__":
    main()
