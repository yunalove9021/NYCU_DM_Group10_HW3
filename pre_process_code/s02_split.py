"""Step 2: 清理、標正樣本、依時間切分、歷史期間 K-core、ID 編號、兩個 stage 的訓練邊。

兩個 stage:
  val  stage: 訓練圖 = 歷史期間;          評估 = 驗證期間 (調參、early stopping)
  test stage: 訓練圖 = 歷史 + 驗證期間;   評估 = 測試期間 (參數固定後只跑一次)

輸出 (processed/)
  interactions_clean.parquet  清理後所有互動 (含 <2h), 用 raw id, 供負樣本排除與分析
  user_map.csv                user_idx, user_id
  item_map.csv                item_idx, product_id, app_name, in_graph_val, in_graph_test
  train_edges_{val,test}.csv  user_idx, item_idx, hours, date   (正樣本, 即 User-Item Graph)
  weak_edges_{val,test}.csv   同欄位, 訓練期間 <2h 的互動 (選用, 例如當 LLM 歷史)
  funnel.csv                  每一步清理後剩多少, 給論文 §3
"""
import pandas as pd

import config as C

funnel = []


def log(step, df):
    funnel.append({"step": step, "rows": len(df),
                   "users": df["user_id"].nunique(), "items": df["product_id"].nunique()})
    print(f"{step:<45} rows={len(df):>10,} users={df['user_id'].nunique():>9,} "
          f"items={df['product_id'].nunique():>6,}")


def k_core(df, k):
    """反覆刪除度數 < k 的 user / item, 直到穩定。"""
    while True:
        uc = df["user_id"].map(df["user_id"].value_counts())
        ic = df["product_id"].map(df["product_id"].value_counts())
        keep = (uc >= k) & (ic >= k)
        if keep.all():
            return df
        df = df[keep]


def main():
    df = pd.read_parquet(C.OUT_DIR / "reviews_raw.parquet",
                         columns=["row_id", "username", "user_id", "product_id", "hours",
                                  "date", "early_access", "compensation"])
    funnel.append({"step": "0 raw reviews", "rows": len(df), "users": None,
                   "items": df["product_id"].nunique()})

    # 1) 只留有 user_id 的評論 (username 會撞名, 見 README)
    df = df[df["user_id"].notna()]
    log("1 keep rows with user_id", df)

    # 2) 移除爬蟲造成的完全重複列
    df = df.drop_duplicates(["user_id", "product_id", "date", "hours", "username"])
    log("2 drop exact duplicate rows", df)

    # 3) 丟掉沒有 hours 的評論
    df = df[df["hours"].notna()]
    log("3 drop missing hours", df)

    # 4) 同一 (user, item) 只留最早一筆; 同日依原始順序
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna()]
    df = df.sort_values(["date", "row_id"]).drop_duplicates(["user_id", "product_id"], keep="first")
    log("4 dedup (user, item), keep earliest", df)

    # 5) 標記正樣本與時間區段
    df["pos"] = df["hours"] >= C.POS_HOURS
    df["period"] = "hist"
    df.loc[df["date"] >= C.VAL_START, "period"] = "val"
    df.loc[df["date"] >= C.TEST_START, "period"] = "test"
    df[["row_id", "user_id", "product_id", "hours", "date", "pos", "period",
        "early_access", "compensation"]].to_parquet(C.OUT_DIR / "interactions_clean.parquet", index=False)
    log(f"5 positives (hours >= {C.POS_HOURS:g})", df[df["pos"]])

    # 6) 歷史期間正樣本做 K-core -> val stage 的圖
    hist_pos = df[(df["period"] == "hist") & df["pos"]]
    log("6a history positives", hist_pos)
    core = k_core(hist_pos, C.CORE_K)
    log(f"6b history positives, {C.CORE_K}-core", core)

    # 7) ID 編號: user = K-core 使用者; item = 所有出現過的遊戲,
    #    val stage 圖中的遊戲排前面 (0..n-1), 方便模型只取前 n 個 embedding
    users = sorted(core["user_id"].unique())
    user_map = pd.DataFrame({"user_idx": range(len(users)), "user_id": users})
    graph_items = sorted(core["product_id"].unique())
    other_items = sorted(set(df["product_id"]) - set(graph_items))
    items = graph_items + other_items
    item_map = pd.DataFrame({"item_idx": range(len(items)), "product_id": items})
    games = pd.read_parquet(C.OUT_DIR / "games.parquet", columns=["product_id", "app_name"])
    item_map = item_map.merge(games, on="product_id", how="left")

    u2i = dict(zip(user_map["user_id"], user_map["user_idx"]))
    p2i = dict(zip(item_map["product_id"], item_map["item_idx"]))

    # 只保留 K-core 使用者的互動
    mine = df[df["user_id"].isin(u2i)].copy()
    mine["user_idx"] = mine["user_id"].map(u2i)
    mine["item_idx"] = mine["product_id"].map(p2i)
    cols = ["user_idx", "item_idx", "hours", "date"]

    def graph_edges(x):
        deg = x["item_idx"].map(x["item_idx"].value_counts())
        return x[deg >= C.CORE_K]   

    train_val = graph_edges(mine[(mine["period"] == "hist") & mine["pos"]])
    assert len(train_val) == len(core), "val stage 圖應等於歷史期間 K-core"
    train_test = graph_edges(mine[mine["period"].isin(["hist", "val"]) & mine["pos"]])
    assert train_test["user_idx"].value_counts().min() >= C.CORE_K

    weak_val = mine[(mine["period"] == "hist") & ~mine["pos"]]
    weak_test = mine[mine["period"].isin(["hist", "val"]) & ~mine["pos"]]

    for name, x in [("train_edges_val", train_val), ("train_edges_test", train_test),
                    ("weak_edges_val", weak_val), ("weak_edges_test", weak_test)]:
        x = x.sort_values(["user_idx", "date"])[cols]
        x.assign(date=x["date"].dt.strftime("%Y-%m-%d")).to_csv(C.OUT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(x):,} edges")

    item_map["in_graph_val"] = item_map["item_idx"].isin(train_val["item_idx"])
    item_map["in_graph_test"] = item_map["item_idx"].isin(train_test["item_idx"])
    user_map.to_csv(C.OUT_DIR / "user_map.csv", index=False)
    item_map.to_csv(C.OUT_DIR / "item_map.csv", index=False)
    pd.DataFrame(funnel).to_csv(C.OUT_DIR / "funnel.csv", index=False)
    print(f"users={len(user_map):,} items={len(item_map):,} "
          f"(graph items: val={item_map['in_graph_val'].sum():,}, test={item_map['in_graph_test'].sum():,})")


if __name__ == "__main__":
    main()
