"""Extract and encode training-period Steam review texts with strict leakage guards.

Aligns raw reviews from `steam_reviews.json.gz` with `processed_data/train_edges_test.csv`
(all dates < 2017-07-01) and marks validation-usable rows (< 2017-01-01), then encodes
all training review texts once using `all-MiniLM-L6-v2` into `data/review_cache/`.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import re
import time
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.data.text_encoder import encode_reviews_and_cache

UID_RE = re.compile(r"'user_id': u?'([^']+)'")


def extract_and_encode_reviews(
    data_dir: str | Path = "processed_data",
    raw_reviews_gz: str | Path = "data/raw/steam_reviews.json.gz",
    cache_dir: str | Path = "data/review_cache",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 1024,
    max_length: int = 128,
    device: str = "cuda",
    force_extract: bool = False,
    force_encode: bool = False,
) -> Tuple[Path, Path]:
    d_dir = Path(data_dir)
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)

    reviews_parquet = c_dir / "train_reviews_test.parquet"
    emb_npy = c_dir / "review_embeddings_test.npy"

    if not reviews_parquet.exists() or force_extract:
        t0 = time.perf_counter()
        user_map = pd.read_csv(d_dir / "user_map.csv", dtype={"user_id": str})
        item_map = pd.read_csv(d_dir / "item_map.csv", dtype={"product_id": str})
        train_test = pd.read_csv(d_dir / "train_edges_test.csv")
        train_val = pd.read_csv(d_dir / "train_edges_val.csv")

        assert train_val["date"].max() < "2017-01-01", "val train edges leak >= 2017-01-01!"
        assert train_test["date"].max() < "2017-07-01", "test train edges leak >= 2017-07-01!"

        u2i = dict(zip(user_map["user_id"], user_map["user_idx"]))
        p2i = dict(zip(item_map["product_id"], item_map["item_idx"]))
        valid_u_raw = set(u2i.keys())

        val_pairs = set(zip(train_val["user_idx"].to_numpy(), train_val["item_idx"].to_numpy()))
        target_dates: Dict[Tuple[int, int], str] = dict(
            zip(
                zip(train_test["user_idx"].to_numpy(), train_test["item_idx"].to_numpy()),
                train_test["date"].astype(str),
            )
        )
        print(
            f"[ExtractReviews] Extracting texts for {len(target_dates):,} test-stage train pairs "
            f"(including {len(val_pairs):,} val-stage pairs) ...",
            flush=True,
        )

        matched: Dict[Tuple[int, int], Tuple[str, int, str]] = {}
        scanned = 0
        with gzip.open(raw_reviews_gz, "rt", encoding="utf-8", errors="replace") as f:
            for row_id, line in enumerate(f):
                scanned += 1
                if scanned % 2_000_000 == 0:
                    print(f"  ... scanned {scanned:,} lines (matched={len(matched):,})", flush=True)
                m = UID_RE.search(line)
                if not m or m.group(1) not in valid_u_raw:
                    continue
                try:
                    d = ast.literal_eval(line)
                except Exception:
                    continue
                uid_raw = d.get("user_id")
                pid_raw = d.get("product_id")
                if not uid_raw or not pid_raw:
                    continue
                u_idx = u2i.get(str(uid_raw))
                i_idx = p2i.get(str(pid_raw))
                if u_idx is None or i_idx is None:
                    continue
                key = (u_idx, i_idx)
                if key not in target_dates:
                    continue
                date_str = str(d.get("date", ""))[:10]
                if date_str >= "2017-07-01":
                    continue
                txt = str(d.get("text") or "").strip()
                prev = matched.get(key)
                exp_date = target_dates[key]
                is_exact = date_str == exp_date
                if prev is None:
                    matched[key] = (date_str, row_id, txt)
                else:
                    prev_exact = prev[0] == exp_date
                    if (is_exact and not prev_exact) or (
                        is_exact == prev_exact and (date_str, row_id) < (prev[0], prev[1])
                    ):
                        matched[key] = (date_str, row_id, txt)

        rows = []
        valid_text_count = 0
        for u_idx, i_idx, dt, hrs in zip(
            train_test["user_idx"].to_numpy(),
            train_test["item_idx"].to_numpy(),
            train_test["date"].astype(str),
            train_test["hours"].to_numpy(),
        ):
            key = (int(u_idx), int(i_idx))
            txt = matched.get(key, (dt, -1, ""))[2]
            has_text = bool(re.search(r"[A-Za-z0-9]", txt))
            if has_text:
                valid_text_count += 1
            rows.append(
                {
                    "user_idx": int(u_idx),
                    "item_idx": int(i_idx),
                    "date": dt,
                    "hours": float(hrs),
                    "usable_in_val": key in val_pairs,
                    "has_valid_text": has_text,
                    "review_text": txt if has_text else "",
                }
            )

        df_out = pd.DataFrame(rows)
        assert len(df_out) == len(train_test)
        assert df_out.loc[df_out["usable_in_val"], "date"].max() < "2017-01-01"
        assert df_out["date"].max() < "2017-07-01"
        df_out.to_parquet(reviews_parquet, index=False)
        print(
            f"[ExtractReviews] Saved {len(df_out):,} aligned rows to {reviews_parquet} "
            f"(matched={len(matched):,}, valid_text={valid_text_count:,}, "
            f"val_rows={int(df_out['usable_in_val'].sum()):,}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    else:
        df_out = pd.read_parquet(reviews_parquet)
        print(f"[ExtractReviews] Loaded cached {len(df_out):,} rows from {reviews_parquet}")

    t_enc = time.perf_counter()
    embs = encode_reviews_and_cache(
        df_out,
        cache_path=emb_npy,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        use_fp16=True,
        force=force_encode,
    )
    print(
        f"[ExtractReviews] Embeddings ready: {embs.shape} ({embs.dtype}) at {emb_npy} "
        f"in {time.perf_counter() - t_enc:.1f}s",
        flush=True,
    )
    return reviews_parquet, emb_npy


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and encode training-period Steam reviews.")
    parser.add_argument("--data_dir", type=str, default="processed_data")
    parser.add_argument("--raw_reviews_gz", type=str, default="data/raw/steam_reviews.json.gz")
    parser.add_argument("--cache_dir", type=str, default="data/review_cache")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument("--force_encode", action="store_true")
    args = parser.parse_args()
    extract_and_encode_reviews(
        data_dir=args.data_dir,
        raw_reviews_gz=args.raw_reviews_gz,
        cache_dir=args.cache_dir,
        device=args.device,
        force_extract=args.force_extract,
        force_encode=args.force_encode,
    )


if __name__ == "__main__":
    main()
