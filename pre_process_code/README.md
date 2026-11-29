# Steam V2 前處理 (NYCU Data Mining HW3)

把 UCSD Steam V2 評論資料轉成 User-Item Graph、遊戲屬性節點與固定的評估題目。
所有方法 (主方法與 baseline) 都讀同一份輸出，確保比較公平。

## 執行

```bash
pip install pandas numpy pyarrow matplotlib
# 下載到 raw/:
#   https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_reviews.json.gz  (1.2 GB)
#   https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_games.json.gz
bash run_all.sh               # 約 5 分鐘; 加 --keep_text 會另存評論文字 (案例分析用)
```

參數都在 `config.py`（門檻、切分日期、K-core、負樣本數、seed）。改完重跑 `run_all.sh` 即可。
最後一步 `s06_check.py` 會自動檢查資料洩漏與候選集，有問題會直接報錯。

| 腳本 | 做什麼 |
|---|---|
| `s01_load.py` | 解析原始檔（每行是 Python dict，需 `ast.literal_eval`），分批讀取避免爆記憶體 |
| `s02_split.py` | 清理 → 正樣本 → 時間切分 → 歷史期間 5-core → ID 編號 → 兩個 stage 的訓練邊 |
| `s03_build_graph.py` | 遊戲屬性節點（tags / genres / specs / developer / publisher） |
| `s04_make_eval.py` | 固定的評估題目（1 正解 + 99 負樣本） |
| `s05_stats.py` | 論文用統計表 `stats.md` 與分布圖 `fig_hours.png` |
| `s06_check.py` | 洩漏與候選集檢查 |

## 設計決策（論文 §3 可直接引用）

| 決策 | 理由 |
|---|---|
| 只用有 `user_id` 的評論 | 59% 的評論只有 `username`，而 username 不唯一：4.15% 的 username 對應多個 user_id（例如 `Alex` 對應 325 人） |
| 移除完全重複的列 | 爬蟲重複抓取，約 34 萬列（有 user_id 的部分） |
| 同一 (user, game) 只留最早一筆 | 推薦任務關心第一次接觸 |
| 正樣本 = `hours >= 2` | `recommended` 欄位 100% 為 True，無法區分喜好；2 小時保留 83% 評論，且 5 小時會讓短遊戲（中位數 < 2h 的 2,280 款）幾乎沒有正樣本 |
| 時間切分：歷史 < 2017-01-01 ≤ 驗證 < 2017-07-01 ≤ 測試 | 依時間防洩漏；資料到 2018-01-05 |
| 只在歷史期間做 5-core | 確保每位使用者有足夠歷史；用評估期資料做過濾會洩漏 |
| 不使用 `sentiment`、`metascore` | 2018 年爬取時根據累積評論計算，含測試期資訊 |
| developer / publisher 不用逗號拆 | 名稱本身含逗號（例如 "Making Fun, Inc."） |
| 屬性值至少連到 5 款遊戲才保留 | 太稀有的節點對圖傳遞幫助不大 |

## 兩個 stage（重要）

| stage | 訓練圖 | 評估 | 用途 |
|---|---|---|---|
| `val` | 歷史期間 | 驗證期間 | 調參、early stopping |
| `test` | 歷史 + 驗證期間 | 測試期間 | 參數固定後**只跑一次** |

使用者集合兩個 stage 相同（歷史 5-core 的 42,639 人）。

## 輸出檔案（`processed/`）

**ID 對照**
- `user_map.csv`：`user_idx, user_id`
- `item_map.csv`：`item_idx, product_id, app_name, in_graph_val, in_graph_test`
  item_idx 0..4856 是 val stage 圖中的遊戲；`in_graph_*` 標記該 stage 圖中是否有這款遊戲

**圖**
- `train_edges_{val,test}.csv`：`user_idx, item_idx, hours, date`（正樣本 = User-Item Graph）
- `weak_edges_{val,test}.csv`：同欄位，訓練期間 < 2h 的互動（選用；例如給 LLM 當「玩過但很快放棄」）
- `attr_map.csv`：`attr_idx, attr_type, value, n_items`
- `item_attr_edges.csv`：`item_idx, attr_idx`（兩個 stage 共用）

**評估**
- `eval_{val,test}_{warm,full}.csv`

| 欄位 | 說明 |
|---|---|
| `user_idx` | 每位使用者一題 |
| `pos_item` | 正解：評估期間第一個正樣本 |
| `neg_items` | 99 個負樣本（空白分隔） |
| `answer_date` | 正解日期 |
| `pop_group` | `head`（圖中熱門度前 20%）/ `tail` / `cold`（不在圖中，只出現在 full） |
| `answer_pop` | 正解在訓練圖中的度數 |
| `user_n_train` | 使用者在訓練圖中的邊數 |
| `user_activity` | `low/mid/high`（依 `user_n_train` 三等分） |
| `user_weak_share` | 使用者 < 2h 互動的比例 |

- `warm`：正解與候選都在訓練圖中，純協同過濾也能公平比較。
- `full`：正解可以是新遊戲；候選從當時已存在的所有遊戲抽（以全資料中最早被評論的日期判斷）。
- 負樣本排除使用者**在任何期間評論過**的遊戲（含 < 2h、沒有時數、未來的互動）。
- `llm_users_{val,test}.csv`：固定的 1,000 位使用者（同時在 warm 與 full），LLM 類方法只跑這些人，非 LLM 方法也要在同一批人上回報一次，才能比較。

**統計**：`stats.md`、`fig_hours.png`、`funnel.csv`

## 讀取範例

```python
import pandas as pd
ev = pd.read_csv("processed/eval_test_warm.csv")
ev["candidates"] = ev.apply(lambda r: [r.pos_item] + list(map(int, r.neg_items.split())), axis=1)
# 模型對 candidates 打分 -> 正解排名 r (0-based) -> HR@10 = r < 10, NDCG@10 = 1/log2(r+2)
```

## Sanity check（MostPop，以訓練圖熱門度排序）

| set | MostPop HR@10 | MostPop NDCG@10 | 隨機 HR@10 |
|---|---|---|---|
| val_warm | 0.495 | 0.273 | 0.102 |
| val_full | 0.576 | 0.341 | 0.103 |
| test_warm | 0.535 | 0.305 | 0.103 |
| test_full | 0.561 | 0.338 | 0.103 |

注意：
- **只比較同一組內的方法，不要跨組比較。** full 的候選池包含很多冷門遊戲，負樣本較容易排除，所以 MostPop 在 full 反而比 warm 高。
- 均勻抽樣的負樣本以冷門遊戲為主，MostPop 分數偏高是正常現象（熱門度偏差），論文中可說明。
- cold 正解在 MostPop 下熱門度為 0，用 `pop_group` 切片可看出主方法對新遊戲的幫助。

## 已知限制（寫進 Limitations）
- V2 只有正向評論（`recommended` 全為 True），< 2h 是「弱正樣本」而不是「不喜歡」。
- 只用有 user_id 的評論，可能偏向特定類型的使用者。
- `tags` 是玩家標籤、2018 年爬取，可能含少量評估期之後的資訊。
- `hours` 是寫評論當下的累積時數，不是最終時數。
