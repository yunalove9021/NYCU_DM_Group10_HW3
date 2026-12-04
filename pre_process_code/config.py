"""
all preprocess code here, can change here
then re-run run_all.sh。
"""
from pathlib import Path

# ---------- 路徑 ----------
RAW_DIR = Path("raw")              # 放 steam_reviews.json.gz、steam_games.json.gz
OUT_DIR = Path("processed")        # 所有輸出

RAW_REVIEWS = RAW_DIR / "steam_reviews.json.gz"
RAW_GAMES = RAW_DIR / "steam_games.json.gz"

# ---------- 正樣本 ----------
POS_HOURS = 2.0                    # hours >= 2 視為「推薦／喜歡」

# ---------- 時間切分 (左閉右開) ----------
VAL_START = "2017-01-01"           # 歷史: date <  VAL_START
TEST_START = "2017-07-01"          # 驗證: VAL_START <= date < TEST_START
                                   # 測試: date >= TEST_START (資料到 2018-01-05)

# ---------- 圖 ----------
CORE_K = 5                         # 歷史期間正樣本做 K-core (user 與 item 都 >= K)

# 遊戲屬性節點 (主方法用)。刻意不使用 sentiment / metascore：
# 它們是 2018 年爬取時根據累積評論算出的，含測試期資訊。
ATTR_TYPES = ["tags", "genres", "specs", "developer", "publisher"]
ATTR_MIN_ITEMS = 5                 # 屬性值至少連到這麼多款遊戲才保留

# ---------- 評估 ----------
N_NEG = 99                         # 每題 1 正解 + 99 負樣本
SEED = 42
HEAD_FRAC = 0.2                    # 依圖中熱門度，前 20% 遊戲 = head，其餘 = tail
# 使用者活躍度分組 (依訓練圖中的邊數, 固定分界, 兩個 stage 相同):
#   low: < 7 條, mid: 7–10 條, high: >= 11 條
ACTIVITY_CUTS = [7, 11]
LLM_SAMPLE = 1000                  # 給 LLM 類方法的固定使用者子集大小
