"""Step 7: 匯出使用者評論文字 (給 LLM 摘要、Wiki、案例分析)。

只輸出圖中 42,639 位使用者、且通過清理的評論 (每個 user-game 一則), 不分期間全部輸出,
用 period 與 usable_in_* 欄位標明「哪個 stage 可以用」。

  !! 防洩漏: val stage 只能用 usable_in_val == True 的評論 (2016 以前);
             test stage 只能用 usable_in_test == True 的評論 (2017/06 以前)。
             評估期間的評論文字等於答案, 不能拿來建 KG / Wiki / 摘要。

輸出 (processed/)
  reviews_text.csv.gz
     user_idx, item_idx, app_name, date, hours, pos, period, usable_in_val, usable_in_test,
     early_access, compensation, found_funny, text
"""
import ast
import gzip
import re

import pandas as pd

import config as C

UID = re.compile(r"'user_id': u?'([^']+)'")


def main():
    users = pd.read_csv(C.OUT_DIR / "user_map.csv", dtype={"user_id": str})
    items = pd.read_csv(C.OUT_DIR / "item_map.csv", dtype={"product_id": str})
    u2i = dict(zip(users["user_id"], users["user_idx"]))
    p2i = dict(zip(items["product_id"], items["item_idx"]))

    inter = pd.read_parquet(C.OUT_DIR / "interactions_clean.parquet")
    if "row_id" not in inter.columns:
        raise SystemExit("interactions_clean.parquet 缺少 row_id 欄位 (由舊版 s02 產生)。"
                        "請先用新版 s02_split.py 重跑: python s02_split.py, 再執行 s07。")
    inter = inter[inter["user_id"].isin(u2i)].set_index("row_id")
    want = set(inter.index)

    # 依序讀原始檔; 行號 = s01 的 row_id (s01 解析失敗 0 行, 兩者一致, 下方再逐筆核對)
    rows = []
    with gzip.open(C.RAW_REVIEWS, "rt", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            if row_id not in want:
                continue
            m = UID.search(line)
            if not m or m.group(1) not in u2i:      # 快速預檢, 避免解析不需要的行
                continue
            d = ast.literal_eval(line)
            r = inter.loc[row_id]
            assert d.get("user_id") == r["user_id"] and d.get("product_id") == r["product_id"], \
                f"row_id {row_id} 對不上, 請重跑 s01"
            rows.append({"row_id": row_id, "found_funny": d.get("found_funny") or 0,
                         "text": (d.get("text") or "").strip()})

    t = pd.DataFrame(rows).set_index("row_id").join(inter)
    assert len(t) == len(want), f"找到 {len(t):,} 則, 預期 {len(want):,}"
    t["user_idx"] = t["user_id"].map(u2i)
    t["item_idx"] = t["product_id"].map(p2i)
    t["app_name"] = t["item_idx"].map(dict(zip(items["item_idx"], items["app_name"])))
    t["usable_in_val"] = t["period"] == "hist"
    t["usable_in_test"] = t["period"].isin(["hist", "val"])
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    cols = ["user_idx", "item_idx", "app_name", "date", "hours", "pos", "period",
            "usable_in_val", "usable_in_test", "early_access", "compensation", "found_funny", "text"]
    t = t.sort_values(["user_idx", "date"])[cols]
    t.to_csv(C.OUT_DIR / "reviews_text.csv.gz", index=False, compression="gzip")
    # 依期間各存一份: hist = 2016 (含) 以前, val = 2017 上半年, test = 2017 下半年 (到 2018-01-05)
    for p in ["hist", "val", "test"]:
        t[t["period"] == p].to_csv(C.OUT_DIR / f"reviews_text_{p}.csv.gz", index=False, compression="gzip")

    # 精簡版: 只有 user_idx, item_idx, hours, review (全資料 + 各期間)
    s = t[["user_idx", "item_idx", "hours", "text", "period"]].rename(columns={"text": "review"})
    s.drop(columns="period").to_csv(C.OUT_DIR / "reviews_slim.csv.gz", index=False, compression="gzip")
    for p in ["hist", "val", "test"]:
        s[s["period"] == p].drop(columns="period") \
            .to_csv(C.OUT_DIR / f"reviews_slim_{p}.csv.gz", index=False, compression="gzip")

    print(f"reviews_text: {len(t):,} 則, {t['user_idx'].nunique():,} 位使用者")
    print(t.groupby("period").agg(n=("text", "size"),
                                  empty_text=("text", lambda s: (s == "").sum()),
                                  median_chars=("text", lambda s: int(s.str.len().median()))).to_string())


if __name__ == "__main__":
    main()
