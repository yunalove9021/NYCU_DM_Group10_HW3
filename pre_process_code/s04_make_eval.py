"""Step 4: 產生固定的評估題目 (所有方法共用同一份)。

每個 stage 產生兩組:
  warm: 正解 = 使用者在評估期間第一個「已在訓練圖中」的正樣本; 候選只從訓練圖中的遊戲抽
        -> 純協同過濾也能公平比較
  full: 正解 = 使用者在評估期間第一個正樣本 (可能是新遊戲); 候選從當時已存在的所有遊戲抽
        -> 用來展示屬性節點對新遊戲的幫助

負樣本: 從候選池中排除「該使用者在任何期間互動過的遊戲」(含 <2h 與未來的互動) 後隨機抽 N_NEG 個。

輸出 (processed/)
  eval_{val,test}_{warm,full}.csv
     user_idx, pos_item, neg_items(空白分隔), answer_date,
     pop_group(head/tail/cold), answer_pop, user_n_train, user_activity(low/mid/high), user_weak_share
  llm_users_{val,test}.csv   固定的 LLM_SAMPLE 位使用者 (同時出現在 warm 與 full)
"""
import numpy as np
import pandas as pd

import config as C


def sample_negs(rng, pool, exclude, n):
    """從 pool (np.array) 抽 n 個不在 exclude 中且不重複的元素。"""
    out = set()
    while len(out) < n:
        for x in rng.choice(pool, size=2 * n, replace=True):
            if x not in exclude and x not in out:
                out.add(int(x))
                if len(out) == n:
                    break
    return sorted(out)

def head_items(deg):
    """deg: 依度數遞減排序的 value_counts。度數 >= 分界度數的遊戲都算 head (同度數不拆開)。"""
    n_head = int(np.ceil(len(deg) * C.HEAD_FRAC))
    return set(deg.index[deg >= deg.iloc[n_head - 1]])


def activity_group(n):
    lo, hi = C.ACTIVITY_CUTS
    return pd.cut(n, bins=[0, lo, hi, np.inf], right=False, labels=["low", "mid", "high"])

def main():
    user_map = pd.read_csv(C.OUT_DIR / "user_map.csv", dtype={"user_id": str})
    item_map = pd.read_csv(C.OUT_DIR / "item_map.csv", dtype={"product_id": str})
    u2i = dict(zip(user_map["user_id"], user_map["user_idx"]))
    p2i = dict(zip(item_map["product_id"], item_map["item_idx"]))

    inter = pd.read_parquet(C.OUT_DIR / "interactions_clean.parquet")
    inter = inter[inter["user_id"].isin(u2i)].copy()
    inter["user_idx"] = inter["user_id"].map(u2i)
    inter["item_idx"] = inter["product_id"].map(p2i)
    # 遊戲「上架」時間: 全資料 (含沒有 user_id 的評論) 中最早被評論的日期
    raw = pd.read_parquet(C.OUT_DIR / "reviews_raw.parquet", columns=["user_id", "product_id", "date"])

    # 負樣本排除清單: 用「原始」資料 (含沒有 hours、日期壞掉、重複的評論), 只要評論過就排除
    r = raw[raw["user_id"].isin(u2i)]
    exclude = (pd.DataFrame({"u": r["user_id"].map(u2i), "i": r["product_id"].map(p2i)})
                 .groupby("u")["i"].agg(set).to_dict())
    first_seen = pd.to_datetime(raw["date"], errors="coerce").groupby(raw["product_id"]).min()
    item_map["first_seen"] = item_map["product_id"].map(first_seen)

    by_seen = item_map.dropna(subset=["first_seen"]).sort_values(["first_seen", "item_idx"])
    seen_items = by_seen["item_idx"].to_numpy()
    seen_dates = by_seen["first_seen"].to_numpy()

    stages = {"val": (C.VAL_START, C.TEST_START), "test": (C.TEST_START, None)}
    for s_i, (stage, (start, end)) in enumerate(stages.items()):
        train = pd.read_csv(C.OUT_DIR / f"train_edges_{stage}.csv")
        weak = pd.read_csv(C.OUT_DIR / f"weak_edges_{stage}.csv")
        in_graph = item_map.loc[item_map[f"in_graph_{stage}"], "item_idx"].to_numpy()
        in_graph_set = set(in_graph)

        # 熱門度與 head/tail (以該 stage 的訓練圖計算, 不看評估期間)
        deg = train["item_idx"].value_counts()
        head = head_items(deg)

        n_train = train["user_idx"].value_counts()
        n_weak = weak["user_idx"].value_counts()

        # cat = item_map["first_seen"] < pd.Timestamp(end) if end else item_map["first_seen"].notna()
        # full_pool = item_map.loc[cat, "item_idx"].to_numpy()

        win = inter[(inter["date"] >= start) & inter["pos"]]
        if end:
            win = win[win["date"] < end]
        # win = win.sort_values(["user_idx", "date", "item_idx"])
        win = win.sort_values(["user_idx", "date", "row_id"])

        answers = {
            "warm": win[win["item_idx"].isin(in_graph_set)].drop_duplicates("user_idx"),
            "full": win.drop_duplicates("user_idx"),
        }
        users_by_set = {}
        for k_i, (kind, ans) in enumerate(answers.items()):
            # pool = in_graph if kind == "warm" else full_pool
            rng = np.random.default_rng(C.SEED + 10 * s_i + k_i)
            rows, pool_sizes = [], []
            for u, it, d in zip(ans["user_idx"], ans["item_idx"], ans["date"]):
                if kind == "warm":
                    pool = in_graph
                else:
                    pool = seen_items[:np.searchsorted(seen_dates, d.to_datetime64(), side="right")]
                pool_sizes.append(len(pool))
                negs = sample_negs(rng, pool, exclude[u], C.N_NEG)
                rows.append({
                    "user_idx": u, "pos_item": it,
                    "neg_items": " ".join(map(str, negs)),
                    "answer_date": d.strftime("%Y-%m-%d"),
                    "pop_group": "cold" if it not in in_graph_set else ("head" if it in head else "tail"),
                    "answer_pop": int(deg.get(it, 0)),
                    "user_n_train": int(n_train.get(u, 0)),
                    "user_weak_share": round(n_weak.get(u, 0) / (n_weak.get(u, 0) + n_train.get(u, 0)), 4),
                })
            ev = pd.DataFrame(rows)
            # ev["user_activity"] = pd.qcut(ev["user_n_train"].rank(method="first"), 3,
            #                               labels=["low", "mid", "high"])
            ev["user_activity"] = activity_group(ev["user_n_train"])
            ev.to_csv(C.OUT_DIR / f"eval_{stage}_{kind}.csv", index=False)
            users_by_set[kind] = set(ev["user_idx"])
            print(f"eval_{stage}_{kind}: {len(ev):,} users | pop_group "
                  f"{ev['pop_group'].value_counts().to_dict()} | "
                  f"activity {ev['user_activity'].value_counts().to_dict()} | "
                  f"pool {min(pool_sizes):,}–{max(pool_sizes):,}")

        both = sorted(users_by_set["warm"] & users_by_set["full"])
        rng = np.random.default_rng(C.SEED + 100 + s_i)
        pick = sorted(rng.choice(both, size=min(C.LLM_SAMPLE, len(both)), replace=False))
        pd.DataFrame({"user_idx": pick}).to_csv(C.OUT_DIR / f"llm_users_{stage}.csv", index=False)
        print(f"llm_users_{stage}: {len(pick):,}")


if __name__ == "__main__":
    main()
