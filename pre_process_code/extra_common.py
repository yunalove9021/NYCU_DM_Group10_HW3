"""extra_*.py 共用: 取得每位使用者的「≥2 小時評論數」。

母體一律是 5-core 後的使用者 (user_map.csv, 42,639 人)。
  all  : 所有期間 (資料到 2018-01-05)、所有遊戲 (含不在圖中的遊戲) 的 ≥2h 評論
  val  : val stage 訓練圖 = 2016 (含) 以前, 只含圖中遊戲 (train_edges_val.csv)
  test : test stage 訓練圖 = 2017/06 以前, 只含圖中遊戲 (train_edges_test.csv)
"""
import pandas as pd

import config as C

STAGES = ["all", "val", "test"]

DESC = {
    "all": "all periods up to 2018-01-05, any game",
    "val": "2016 and earlier, games in graph",
    "test": "up to 2017-06, games in graph",
}


def review_counts(stage):
    """回傳 Series: index = user, value = 該使用者的 ≥2h 評論數。"""
    if stage == "all":
        users = pd.read_csv(C.OUT_DIR / "user_map.csv", dtype={"user_id": str})
        it = pd.read_parquet(C.OUT_DIR / "interactions_clean.parquet", columns=["user_id", "pos"])
        it = it[it["pos"] & it["user_id"].isin(set(users["user_id"]))]
        n = it["user_id"].value_counts()
        assert len(n) == len(users), "有 5-core 使用者沒有任何 ≥2h 評論"
        return n
    return pd.read_csv(C.OUT_DIR / f"train_edges_{stage}.csv")["user_idx"].value_counts()
