"""Step 1: 讀原始檔 (每行是 Python dict, 需 ast.literal_eval) 並轉成 parquet。

輸出
  processed/reviews_raw.parquet   所有評論 (不含文字)
  processed/games.parquet         遊戲 metadata (只留可用欄位)
評論文字由 s07_export_text.py 另外輸出。
"""
import argparse
import ast
import gzip
from multiprocessing import Pool, cpu_count

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config as C

REVIEW_KEYS = ["username", "user_id", "product_id", "hours", "recommended",
               "date", "early_access", "products", "compensation", "text"]


def _parse(line):
    try:
        d = ast.literal_eval(line)
    except (ValueError, SyntaxError):
        return None
    return tuple(d.get(k) for k in REVIEW_KEYS)


def _batches(f, size):
    batch = []
    for line in f:
        batch.append(line)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def load_reviews(batch_size=500_000):
    """分批解析 (整份含文字約數 GB, 一次讀入會爆記憶體)。"""
    parts, offset, bad = [], 0, 0
    with gzip.open(C.RAW_REVIEWS, "rt", encoding="utf-8") as f, Pool(max(cpu_count(), 1)) as pool:
        for lines in _batches(f, batch_size):
            rows = pool.map(_parse, lines, chunksize=5000)
            ok = [i for i, r in enumerate(rows) if r is not None]
            bad += len(rows) - len(ok)
            df = pd.DataFrame([rows[i] for i in ok], columns=REVIEW_KEYS).drop(columns="text")
            df["compensation"] = df["compensation"].notna()          # 是否免費取得
            # row_id = 原始檔行號 (解析失敗的行也佔一個號碼), 用於同日排序與 s07 取回文字
            df["row_id"] = [offset + i for i in ok]
            offset += len(lines)
            parts.append(df)
            print(f"  parsed {offset:,} lines", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(C.OUT_DIR / "reviews_raw.parquet", index=False)
    print(f"reviews: {len(df):,} rows (無法解析 {bad:,}), recommended=True 比例 {df['recommended'].mean():.4f}")

def load_games():
    keep = ["id", "app_name", "release_date", "price", "early_access"] + C.ATTR_TYPES
    rows = []
    with gzip.open(C.RAW_GAMES, "rt", encoding="utf-8") as f:
        for line in f:
            d = ast.literal_eval(line)
            if d.get("id") is None:
                continue
            rows.append({k: d.get(k) for k in keep})
    g = pd.DataFrame(rows).rename(columns={"id": "product_id"})
    g = g.drop_duplicates("product_id")
    # developer / publisher 名稱可能含逗號 (例如 "Making Fun, Inc."), 整串視為一個實體
    for k in C.ATTR_TYPES:
        if k in ("developer", "publisher"):
            g[k] = g[k].map(lambda v: [v.strip()] if isinstance(v, str) and v.strip() else [])
        else:
            g[k] = g[k].map(lambda v: [x.strip() for x in v if x and x.strip()] if isinstance(v, list) else [])
    g["price"] = pd.to_numeric(g["price"], errors="coerce")  # "Free to Play" 等字串 -> NaN
    g.to_parquet(C.OUT_DIR / "games.parquet", index=False)
    print(f"games: {len(g):,}")


if __name__ == "__main__":
    # ap = argparse.ArgumentParser()
    # ap.add_argument("--keep_text", action="store_true")
    # args = ap.parse_args()
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    load_games()
    load_reviews()
