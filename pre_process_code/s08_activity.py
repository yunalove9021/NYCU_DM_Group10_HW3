"""Step 8: 活躍用戶分析 (論文 §3 資料特性、§7 切片分析用)。

母體: 圖中 42,639 位使用者 (歷史期間至少 CORE_K 款遊戲玩 >= POS_HOURS 小時, 並通過 K-core)。
活躍度 = 使用者在訓練圖中的邊數, 以 config.ACTIVITY_CUTS 固定分組 (low / mid / high),
和 eval_*.csv 的 user_activity 欄位用同一個規則。
使用者輪廓一律只用 val stage 的圖 (2016 以前) 計算, 不看驗證、測試期間 (留存率除外)。

輸出 (processed/)
  user_activity.csv   每位使用者一列的活躍度輪廓 (欄位說明見 README)
  activity_stats.md   統計表
  fig_activity.png    四張圖: 邊數分布 / 人數 vs 邊數佔比 / 偏好熱門遊戲程度 / 之後是否仍活躍
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import config as C
from s04_make_eval import activity_group, head_items
from s05_stats import md_table

O = C.OUT_DIR
GROUPS = ["low", "mid", "high"]
LO, HI = C.ACTIVITY_CUTS
GROUP_LABEL = {"low": f"low ({C.CORE_K}–{LO - 1})", "mid": f"mid ({LO}–{HI - 1})", "high": f"high (≥{HI})"}


def build_profile():
    users = pd.read_csv(O / "user_map.csv", dtype={"user_id": str})
    items = pd.read_csv(O / "item_map.csv", dtype={"product_id": str})
    tv = pd.read_csv(O / "train_edges_val.csv", parse_dates=["date"])
    tt = pd.read_csv(O / "train_edges_test.csv")
    wv = pd.read_csv(O / "weak_edges_val.csv")

    deg = tv["item_idx"].value_counts()
    head = head_items(deg)
    tv["is_head"] = tv["item_idx"].isin(head)
    tv["item_pop"] = tv["item_idx"].map(deg)

    g = tv.groupby("user_idx")
    p = pd.DataFrame({
        "n_train_val": g.size(),
        "median_hours": g["hours"].median().round(1),
        "head_share": g["is_head"].mean().round(4),
        "median_item_pop": g["item_pop"].median(),
        "first_date": g["date"].min(),
        "last_hist_date": g["date"].max(),
    })
    p["n_weak_val"] = wv["user_idx"].value_counts().reindex(p.index, fill_value=0)
    p["weak_share"] = (p["n_weak_val"] / (p["n_weak_val"] + p["n_train_val"])).round(4)
    p["tenure_years"] = ((p["last_hist_date"] - p["first_date"]).dt.days / 365.25).round(2)
    p["n_train_test"] = tt["user_idx"].value_counts().reindex(p.index, fill_value=0)
    p["activity_val"] = activity_group(p["n_train_val"])
    p["activity_test"] = activity_group(p["n_train_test"])

    # 留存: 之後的期間是否仍有正樣本 (任何遊戲, 含圖外遊戲)
    u2i = dict(zip(users["user_id"], users["user_idx"]))
    inter = pd.read_parquet(O / "interactions_clean.parquet",
                            columns=["user_id", "pos", "period"])
    inter = inter[inter["user_id"].isin(u2i) & inter["pos"]]
    cnt = inter.assign(u=inter["user_id"].map(u2i)).groupby(["u", "period"]).size().unstack(fill_value=0)
    p["n_pos_val_period"] = cnt.get("val", pd.Series(dtype=int)).reindex(p.index, fill_value=0)
    p["n_pos_test_period"] = cnt.get("test", pd.Series(dtype=int)).reindex(p.index, fill_value=0)

    for st in ["val", "test"]:
        for kind in ["warm", "full"]:
            ev = pd.read_csv(O / f"eval_{st}_{kind}.csv", usecols=["user_idx"])
            p[f"in_eval_{st}_{kind}"] = p.index.isin(ev["user_idx"])

    p = p.reset_index().rename(columns={"index": "user_idx"})
    assert len(p) == len(users)
    for c in ["first_date", "last_hist_date"]:
        p[c] = p[c].dt.strftime("%Y-%m-%d")
    return p, head


def tables(p):
    out = ["# 活躍用戶分析", "",
           f"母體: 圖中 {len(p):,} 位使用者 (2016 以前至少 {C.CORE_K} 款遊戲玩 >= {C.POS_HOURS:g} 小時, "
           f"並通過 {C.CORE_K}-core)。活躍度 = val stage 訓練圖中的邊數 (喜歡的遊戲數), "
           f"分組: {', '.join(GROUP_LABEL[g] for g in GROUPS)}。", ""]

    n = p["n_train_val"]
    q = n.quantile([.25, .5, .75, .9, .99])
    out += ["## 1. 邊數分布 (val stage)", "",
            md_table(pd.DataFrame([{"min": int(n.min()), "P25": int(q[.25]), "median": int(q[.5]),
                                    "P75": int(q[.75]), "P90": int(q[.9]), "P99": int(q[.99]),
                                    "max": int(n.max()), "mean": round(n.mean(), 2)}])), ""]

    s = n.sort_values(ascending=False).to_numpy()
    conc = [{"top users": f"{int(f*100)}%", "users": int(np.ceil(len(s) * f)),
             "share of edges": round(s[:int(np.ceil(len(s) * f))].sum() / s.sum(), 4)}
            for f in [0.01, 0.05, 0.10, 0.25, 0.50]]
    out += ["## 2. 集中度: 最活躍的使用者佔多少邊", "", md_table(pd.DataFrame(conc)), ""]

    g = p.groupby("activity_val", observed=True)
    ov = pd.DataFrame({
        "users": g.size(),
        "users %": (g.size() / len(p) * 100).round(1),
        "edges": g["n_train_val"].sum(),
        "edges %": (g["n_train_val"].sum() / p["n_train_val"].sum() * 100).round(1),
        "median edges": g["n_train_val"].median(),
        "median hours": g["median_hours"].median(),
        "weak share (mean)": g["weak_share"].mean().round(3),
        "head share (mean)": g["head_share"].mean().round(3),
        "median item pop": g["median_item_pop"].median(),
        "tenure yrs (median)": g["tenure_years"].median(),
    }).reindex(GROUPS).rename(index=GROUP_LABEL).reset_index(names="group")
    out += ["## 3. 各活躍度組的輪廓 (只用 2016 以前資料)", "",
            "- head share: 喜歡的遊戲中屬於熱門前 20% 的比例; median item pop: 喜歡的遊戲被多少人喜歡 (中位數)",
            "- weak share: 玩不到 2 小時的互動比例; tenure: 第一則到最後一則正樣本評論相隔幾年", "",
            md_table(ov), ""]

    ret = pd.DataFrame({
        "users": g.size(),
        "active in 2017H1 %": (g["n_pos_val_period"].apply(lambda x: (x > 0).mean()) * 100).round(1),
        "active in 2017H2 %": (g["n_pos_test_period"].apply(lambda x: (x > 0).mean()) * 100).round(1),
        "mean positives 2017H1": g["n_pos_val_period"].mean().round(2),
        "mean positives 2017H2": g["n_pos_test_period"].mean().round(2),
    }).reindex(GROUPS).rename(index=GROUP_LABEL).reset_index(names="group")
    out += ["## 4. 留存: 之後還有沒有喜歡新遊戲 (任何遊戲)", "", md_table(ret), ""]

    rows = []
    for st in ["val", "test"]:
        for kind in ["warm", "full"]:
            ev = pd.read_csv(O / f"eval_{st}_{kind}.csv")
            vc = ev["user_activity"].value_counts()
            cold = ev.groupby("user_activity")["pop_group"].apply(lambda x: (x == "cold").mean())
            r = {"set": f"{st}_{kind}", "questions": len(ev)}
            for gname in GROUPS:
                r[f"{gname} n"] = int(vc.get(gname, 0))
                if kind == "full":
                    r[f"{gname} cold %"] = round(cold.get(gname, 0) * 100, 1)
            rows.append(r)
    out += ["## 5. 評估集中的活躍度分布", "",
            "eval_*.csv 的 user_activity 依「該 stage」訓練圖邊數分組; test stage 圖含 2017 上半年, "
            "所以同一人在 test stage 可能升到較高組。", "",
            md_table(pd.DataFrame(rows).fillna("-")), ""]

    mv = pd.crosstab(p["activity_val"], p["activity_test"]).reindex(index=GROUPS, columns=GROUPS)
    mv.index = [f"val: {g}" for g in GROUPS]
    out += ["## 6. 同一使用者在兩個 stage 的分組變化", "",
            md_table(mv.reset_index(names="").rename(columns=lambda c: f"test: {c}" if c else c)), ""]
    return out


def plot(p):
    SEQ = {"low": "#84b9f3", "mid": "#257de0", "high": "#0f4a96"}
    BLUE, ORANGE, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    ax = ax.ravel()
    labels = [GROUP_LABEL[g] for g in GROUPS]
    g = p.groupby("activity_val", observed=True)
    x = np.arange(3)

    # (a) 邊數分布: 邊數是整數, 每個值一根長條, 超過 CAP 的合併成最後一根
    n = p["n_train_val"]
    CAP = 40
    vals = list(range(C.CORE_K, CAP + 1))
    cnt = [int((n == v).sum()) for v in vals] + [int((n > CAP).sum())]
    grp = list(activity_group(pd.Series(vals + [CAP + 1])))
    xs = np.arange(len(cnt))
    ax[0].bar(xs, cnt, 0.85, color=[SEQ[k] for k in grp], linewidth=0)
    ticks = [i for i, v in enumerate(vals) if (v % 5 == 0 or v == C.CORE_K) and v < CAP - 2] + [len(vals)]
    ax[0].set_xticks(ticks, [str(vals[i]) for i in ticks[:-1]] + [f"{CAP + 1}+"])
    ax[0].set_xlabel(f"Liked games per user in history graph (max {int(n.max())})")
    ax[0].set_ylabel("Users")
    ax[0].set_title("(a) Activity distribution", loc="left", color=TXT)
    for cut in C.ACTIVITY_CUTS:
        ax[0].axvline(vals.index(cut) - 0.5, ls="--", lw=1, c=TXT2)
    ax[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SEQ[k]) for k in GROUPS],
                 labels=labels, frameon=False, fontsize=9)

    # (b) 人數 % vs 邊數 %
    u = (g.size() / len(p) * 100).reindex(GROUPS)
    e = (g["n_train_val"].sum() / n.sum() * 100).reindex(GROUPS)
    w = 0.38
    b1 = ax[1].bar(x - w / 2 - 0.01, u, w, color=BLUE, label="% of users")
    b2 = ax[1].bar(x + w / 2 + 0.01, e, w, color=ORANGE, label="% of edges")
    for bars in (b1, b2):
        for b in bars:
            ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%",
                       ha="center", fontsize=9, color=TXT)
    ax[1].set_xticks(x, labels)
    ax[1].set_ylabel("Share (%)")
    ax[1].set_ylim(0, max(u.max(), e.max()) * 1.18)
    ax[1].set_title("(b) Users vs. edges by activity group", loc="left", color=TXT)
    ax[1].legend(frameon=False, fontsize=9)

    # (c) 偏好熱門遊戲程度
    hs = (g["head_share"].mean() * 100).reindex(GROUPS)
    bars = ax[2].bar(x, hs, 0.55, color=[SEQ[k] for k in GROUPS])
    for b in bars:
        ax[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%",
                   ha="center", fontsize=9, color=TXT)
    ax[2].set_xticks(x, labels)
    ax[2].set_ylabel("Liked games that are head items (%)")
    ax[2].set_ylim(0, hs.max() * 1.18)
    ax[2].set_title(f"(c) Popularity bias: share of head (top {int(C.HEAD_FRAC*100)}%) games",
                    loc="left", color=TXT)

    # (d) 留存
    r1 = (g["n_pos_val_period"].apply(lambda s: (s > 0).mean()) * 100).reindex(GROUPS)
    r2 = (g["n_pos_test_period"].apply(lambda s: (s > 0).mean()) * 100).reindex(GROUPS)
    b1 = ax[3].bar(x - w / 2 - 0.01, r1, w, color=BLUE, label="2017 H1 (val)")
    b2 = ax[3].bar(x + w / 2 + 0.01, r2, w, color=ORANGE, label="2017 H2 (test)")
    for bars in (b1, b2):
        for b in bars:
            ax[3].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%",
                       ha="center", fontsize=9, color=TXT)
    ax[3].set_xticks(x, labels)
    ax[3].set_ylabel("Users with ≥1 new liked game (%)")
    ax[3].set_ylim(0, max(r1.max(), r2.max()) * 1.2)
    ax[3].set_title("(d) Still active after 2016?", loc="left", color=TXT)
    ax[3].legend(frameon=False, fontsize=9)

    for a in ax:
        a.grid(axis="y", color="#efefef")
        a.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(O / "fig_activity.png", dpi=160)


def main():
    p, _ = build_profile()
    p.to_csv(O / "user_activity.csv", index=False)
    out = tables(p)
    (O / "activity_stats.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    plot(p)
    print("已輸出 user_activity.csv、activity_stats.md、fig_activity.png")


if __name__ == "__main__":
    main()
