#!/usr/bin/env bash
# 從原始檔跑完整前處理。需先把 steam_reviews.json.gz、steam_games.json.gz 放進 raw/
set -euo pipefail
cd "$(dirname "$0")"
python s01_load.py "$@"     # 加 --keep_text 會另存評論文字
python s02_split.py
python s03_build_graph.py
python s04_make_eval.py
python s05_stats.py
python s06_check.py
python s07_export_text.py
python s08_activity.py

python extra_user_review_count.py
python extra_user_review_count.py --log
python extra_users_vs_edges.py
python extra_users_vs_edges.py --log
