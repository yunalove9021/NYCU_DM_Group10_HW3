"""Step 5: 產生論文 §3 / §6 用的統計表與分布圖。

輸出 (processed/)
  stats.md          清理流程、切分規模、圖密度、長尾、冷啟動比例、屬性統計、評估集大小
  fig_hours.png     清理後 (有 user_id) 遊玩時數分布 + 門檻取捨
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from s04_make_eval import head_items

O = C.OUT_DIR


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines)

def fmt(v):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:,.4f}".rstrip("0").rstrip(".")      # 48.6000 -> 48.6, 0.00184 -> 0.0018
    return str(v)

def main():
    out = ["# Steam V2 前處理統計", "",
           f"設定: 正樣本 hours >= {C.POS_HOURS:g}; 歷史 < {C.VAL_START} <= 驗證 < {C.TEST_START} <= 測試; "
           f"{C.CORE_K}-core; 每題 1 正解 + {C.N_NEG} 負樣本; seed = {C.SEED}", ""]

    f = pd.read_csv(O / "funnel.csv")
    for c in ["rows", "users", "items"]:
        f[c] = f[c].map(lambda v: "-" if pd.isna(v) else f"{int(v):,}")
    out += ["## 1. 清理流程", "", md_table(f), ""]

    inter = pd.read_parquet(O / "interactions_clean.parquet")
    per = inter.groupby("period").agg(interactions=("pos", "size"), positives=("pos", "sum"),
                                      users=("user_id", "nunique"), items=("product_id", "nunique"))
    per = per.loc[["hist", "val", "test"]].reset_index()
    per["pos_share"] = (per["positives"] / per["interactions"]).round(4)
    out += ["## 2. 時間切分 (清理後, 全部有 user_id 的使用者)", "", md_table(per), ""]

    item_map = pd.read_csv(O / "item_map.csv")
    users = pd.read_csv(O / "user_map.csv")
    rows = []
    for st in ["val", "test"]:
        e = pd.read_csv(O / f"train_edges_{st}.csv")
        w = pd.read_csv(O / f"weak_edges_{st}.csv")
        nu, ni = e["user_idx"].nunique(), e["item_idx"].nunique()
        deg = e["item_idx"].value_counts()
        # head_share = deg.iloc[:int(np.ceil(len(deg) * C.HEAD_FRAC))].sum() / len(e)
        head = head_items(deg)
        head_share = deg[list(head)].sum() / len(e)
        ud = e["user_idx"].value_counts()
        rows.append({"stage": st, "users": nu, "items": ni, "edges": len(e),
                     "density": round(len(e) / (nu * ni), 5),
                     "edges/user (median)": int(ud.median()),
                     "head items": len(head),
                     "head edge share": round(head_share, 4),
                     "weak (<2h) edges": len(w)})
    out += ["## 3. User-Item Graph", "",
            f"使用者 = 歷史期間 {C.CORE_K}-core 後的使用者 ({len(users):,} 人), 兩個 stage 相同。"
            " test stage 的圖 = 歷史 + 驗證期間正樣本。", "", md_table(pd.DataFrame(rows)), ""]

    am = pd.read_csv(O / "attr_map.csv")
    ae = pd.read_csv(O / "item_attr_edges.csv").merge(am[["attr_idx", "attr_type"]], on="attr_idx")
    at = am.groupby("attr_type").agg(attributes=("attr_idx", "size")).join(
        ae.groupby("attr_type").agg(edges=("item_idx", "size"),
                                   items=("item_idx", "nunique"))).reset_index()
    out += ["## 4. 屬性節點 (主方法)", "",
            f"只保留連到 >= {C.ATTR_MIN_ITEMS} 款遊戲的屬性值。全部 {len(item_map):,} 款遊戲中, "
            f"{ae['item_idx'].nunique():,} 款至少有一個屬性。", "", md_table(at), ""]

    ev = []
    for st in ["val", "test"]:
        for kind in ["warm", "full"]:
            e = pd.read_csv(O / f"eval_{st}_{kind}.csv")
            pg = e["pop_group"].value_counts()
            ev.append({"set": f"{st}_{kind}", "users": len(e),
                       "head": int(pg.get("head", 0)), "tail": int(pg.get("tail", 0)),
                       "cold": int(pg.get("cold", 0)),
                       "cold share": round(pg.get("cold", 0) / len(e), 4)})
    out += ["## 5. 評估集", "",
            "warm: 正解一定在訓練圖中; full: 正解可為新遊戲 (cold)。", "", md_table(pd.DataFrame(ev)), ""]

    (O / "stats.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    plot(inter)


def plot(inter):
    BLUE, GRAY, TXT, TXT2 = "#257de0", "#9c9c9c", "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    h = inter["hours"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    hp = h[h > 0]
    ax[0].hist(hp, bins=np.logspace(-1, np.log10(hp.max()), 70), color=BLUE,
               edgecolor="white", linewidth=0.4)
    ax[0].set_xscale("log")
    ax[0].axvline(C.POS_HOURS, ls="--", lw=1, c=TXT2)
    ax[0].text(C.POS_HOURS * 1.1, ax[0].get_ylim()[1] * 0.92, f"{C.POS_HOURS:g} h", color=TXT2)
    ax[0].set_xlabel("Hours played at review time (log scale)")
    ax[0].set_ylabel("Reviews")
    ax[0].set_title("(a) Hours per review", loc="left", color=TXT)

    hist = inter[inter["period"] == "hist"]
    ths = [0.5, 1, 2, 5, 10, 20]
    users5 = [(hist[hist["hours"] >= t].groupby("user_id").size() >= C.CORE_K).sum() / 1e3 for t in ths]
    kept = [(h >= t).mean() * 100 for t in ths]
    x = np.arange(len(ths))
    ax[1].bar(x, users5, color=[BLUE if t == C.POS_HOURS else "#84b9f3" for t in ths], width=0.6)
    ax[1].set_xticks(x, [f"≥{t:g}" for t in ths])
    ax[1].set_xlabel("Positive threshold (hours)")
    ax[1].set_ylabel(f"Users with ≥{C.CORE_K} history positives (k)")
    ax[1].set_title("(b) Users kept vs. threshold", loc="left", color=TXT)
    for i, (u, k) in enumerate(zip(users5, kept)):
        ax[1].text(i, u + max(users5) * 0.02, f"{u:.1f}k\n{k:.0f}%", ha="center", fontsize=8, color=TXT2)
    ax[1].set_ylim(0, max(users5) * 1.22)
    ax[1].text(0.99, 0.97, "label: users / % reviews kept", transform=ax[1].transAxes,
               ha="right", va="top", fontsize=8, color=TXT2)
    for a in ax:
        a.grid(axis="y", color="#efefef")
        a.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(O / "fig_hours.png", dpi=160)


if __name__ == "__main__":
    main()
