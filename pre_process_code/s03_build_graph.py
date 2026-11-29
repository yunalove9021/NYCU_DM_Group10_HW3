"""Step 3: 遊戲屬性節點 (主方法: User-Item Graph + Item-Attribute 邊)。

User-Item 邊已在 Step 2 產生 (train_edges_{val,test}.csv)。這裡只建屬性部分,
兩個 stage 共用 (屬性是靜態 metadata, 不隨時間切分)。

輸出 (processed/)
  attr_map.csv         attr_idx, attr_type, value, n_items
  item_attr_edges.csv  item_idx, attr_idx
"""
import re

import pandas as pd

import config as C


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    item_map = pd.read_csv(C.OUT_DIR / "item_map.csv", dtype={"product_id": str})
    games = pd.read_parquet(C.OUT_DIR / "games.parquet")
    g = item_map[["item_idx", "product_id"]].merge(games, on="product_id", how="left")

    pairs = []
    for t in C.ATTR_TYPES:
        for idx, vals in zip(g["item_idx"], g[t]):
            if vals is None or (isinstance(vals, float)):
                continue
            # 同一型別內, 大小寫不同視為同一值 (developer 常見 "Valve" vs "valve")
            for v in {norm(x).lower(): norm(x) for x in vals}.values():
                pairs.append((idx, t, v))
    e = pd.DataFrame(pairs, columns=["item_idx", "attr_type", "value"])
    e["key"] = e["attr_type"] + "::" + e["value"].str.lower()
    e = e.drop_duplicates(["item_idx", "key"])

    # 只保留連到 >= ATTR_MIN_ITEMS 款遊戲的屬性值 (太稀有的節點對圖傳遞幫助不大)
    cnt = e.groupby("key")["item_idx"].nunique()
    e = e[e["key"].map(cnt) >= C.ATTR_MIN_ITEMS]

    attrs = (e.drop_duplicates("key")[["key", "attr_type", "value"]]
              .assign(n_items=lambda x: x["key"].map(cnt))
              .sort_values(["attr_type", "n_items"], ascending=[True, False])
              .reset_index(drop=True))
    attrs.insert(0, "attr_idx", range(len(attrs)))
    k2a = dict(zip(attrs["key"], attrs["attr_idx"]))
    e["attr_idx"] = e["key"].map(k2a)

    attrs.drop(columns="key").to_csv(C.OUT_DIR / "attr_map.csv", index=False)
    e[["item_idx", "attr_idx"]].sort_values(["item_idx", "attr_idx"]) \
        .to_csv(C.OUT_DIR / "item_attr_edges.csv", index=False)

    print(f"attributes kept: {len(attrs):,}  item-attr edges: {len(e):,}")
    print(attrs.groupby("attr_type").agg(n_attrs=("attr_idx", "size")).join(
        e.groupby("attr_type").agg(n_edges=("item_idx", "size"))).to_string())
    no_attr = (~item_map["item_idx"].isin(e["item_idx"])).sum()
    print(f"items with no kept attribute: {no_attr:,} / {len(item_map):,}")


if __name__ == "__main__":
    main()
