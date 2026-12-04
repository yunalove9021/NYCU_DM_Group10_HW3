# Steam V2 前處理 (NYCU Data Mining HW3)

把 UCSD Steam V2 評論資料轉成 User-Item Graph、遊戲屬性節點與固定的評估題目。
所有方法 (主方法與 baseline) 都讀同一份輸出，確保比較公平。

## 執行

```bash
pip install pandas numpy pyarrow matplotlib
# 下載到 raw/:
#   https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_reviews.json.gz  (1.2 GB)
#   https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_games.json.gz
bash run_all.sh               # 約 7 分鐘
```

參數都在 `config.py`（門檻、切分日期、K-core、負樣本數、活躍度分組、seed）。改完重跑 `run_all.sh` 即可。
`s06_check.py` 會自動檢查資料洩漏、候選集與各分組欄位，有問題會直接報錯。

## 修正紀錄（2026-12-03）

| 問題 | 修正 | 影響的檔案 |
|---|---|---|
| test stage 的圖規則和 val stage 不一致：驗證期間的邊全部加入，留下 1,679 款只有 1–4 條邊的遊戲；同時歷史期間連到冷門遊戲的邊又被丟掉 | 兩個 stage 用同一規則：訓練期間的正樣本只保留「至少 5 位使用者喜歡」的遊戲。test 圖：420,542 → 419,207 條邊、6,813 → 5,340 款遊戲 | `train_edges_test`、`item_map`（`in_graph_test`）、`eval_test_*`、`llm_users_test` |
| 同一天喜歡多款遊戲時，用 `item_idx` 決定「第一個」，會偏向圖內遊戲（val 184 人、test 213 人受影響），使 full 的新遊戲題目偏少 | 改用原始檔順序決定 | `eval_*` |
| `user_activity` 用三等分切，同樣邊數的人會被分到不同組，且各組定義隨題組改變 | 改成固定分界：low 5–6、mid 7–10、high ≥ 11 條邊，所有題組相同 | `eval_*` |
| head / tail 分界處，同度數的遊戲被拆到兩邊 | 同度數一律歸 head | `eval_*` |
| full 的負樣本可能是正解日期之後才上架的遊戲 | 候選池改為「正解日期當天以前已存在」的遊戲 | `eval_*_full` |
| s01 的 `row_id` 只計算解析成功的列，s07 卻當作行號使用（目前 0 列失敗，所以結果未受影響） | `row_id` 改為原始檔行號；移除已由 s07 取代、且可能因欄位型別不一致而中斷的 `--keep_text` | 無（輸出相同） |

`train_edges_val`、`weak_edges_*`、`attr_map`、`item_attr_edges`、`user_map`、`reviews_*` 內容不變。
**模型組請改用新的 `train_edges_test.csv`、`item_map.csv`、`eval_*.csv`、`llm_users_test.csv`。**

| 腳本 | 做什麼 |
|---|---|
| `s01_load.py` | 解析原始檔（每行是 Python dict，需 `ast.literal_eval`），分批讀取避免爆記憶體 |
| `s02_split.py` | 清理 → 正樣本 → 時間切分 → 歷史期間 5-core → ID 編號 → 兩個 stage 的訓練邊 |
| `s03_build_graph.py` | 遊戲屬性節點（tags / genres / specs / developer / publisher） |
| `s04_make_eval.py` | 固定的評估題目（1 正解 + 99 負樣本） |
| `s05_stats.py` | 論文用統計表 `stats.md` 與分布圖 `fig_hours.png` |
| `s06_check.py` | 洩漏與候選集檢查 |
| `s07_export_text.py` | 匯出使用者評論文字（給 LLM / 案例分析） |
| `s08_activity.py` | 活躍用戶分析：`user_activity.csv`、`activity_stats.md`、`fig_activity.png` |

## 設計決策（論文 §3 可直接引用）

| 決策 | 理由 |
|---|---|
| 只用有 `user_id` 的評論 | 59% 的評論只有 `username`，而 username 不唯一：4.15% 的 username 對應多個 user_id（例如 `Alex` 對應 325 人） |
| 移除完全重複的列 | 爬蟲重複抓取，約 34 萬列（有 user_id 的部分） |
| 同一 (user, game) 只留最早一筆 | 推薦任務關心第一次接觸 |
| 正樣本 = `hours >= 2` | `recommended` 欄位 100% 為 True，無法區分喜好；2 小時保留 83% 評論，且 5 小時會讓短遊戲（中位數 < 2h 的 2,280 款）幾乎沒有正樣本 |
| 時間切分：歷史 < 2017-01-01 ≤ 驗證 < 2017-07-01 ≤ 測試 | 依時間防洩漏；資料到 2018-01-05 |
| 只在歷史期間做 5-core | 確保每位使用者有足夠歷史；用評估期資料做過濾會洩漏 |
| 兩個 stage 的圖都只保留至少 5 位使用者喜歡的遊戲 | 規則一致；邊太少的遊戲 embedding 學不好，交給屬性節點處理（視為 cold） |
| 同一天喜歡多款時依原始檔順序決定「第一個」 | 不偏向圖內或圖外遊戲 |
| 不使用 `sentiment`、`metascore` | 2018 年爬取時根據累積評論計算，含測試期資訊 |
| developer / publisher 不用逗號拆 | 名稱本身含逗號（例如 "Making Fun, Inc."） |
| 屬性值至少連到 5 款遊戲才保留 | 太稀有的節點對圖傳遞幫助不大 |

## 兩個 stage（重要）

| stage | 訓練圖 | 評估 | 用途 |
|---|---|---|---|
| `val` | 歷史期間 | 驗證期間 | 調參、early stopping |
| `test` | 歷史 + 驗證期間 | 測試期間 | 參數固定後**只跑一次** |

使用者集合兩個 stage 相同（歷史 5-core 的 42,639 人）。
兩個 stage 的圖都只保留「至少 5 位使用者喜歡」的遊戲：val 圖 381,237 條邊、4,857 款遊戲；test 圖 419,207 條邊、5,340 款遊戲。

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
| `pos_item` | 正解：評估期間第一個正樣本（依日期，同一天依原始檔順序） |
| `neg_items` | 99 個負樣本（空白分隔） |
| `answer_date` | 正解日期 |
| `pop_group` | `head`（圖中熱門度前 20%，同度數不拆開）/ `tail` / `cold`（不在圖中，只出現在 full） |
| `answer_pop` | 正解在訓練圖中的度數 |
| `user_n_train` | 使用者在該 stage 訓練圖中的邊數 |
| `user_activity` | `low`（5–6 條邊）/ `mid`（7–10）/ `high`（≥ 11），固定分界，所有題組相同 |
| `user_weak_share` | 使用者 < 2h 互動的比例 |

- `warm`：正解與候選都在訓練圖中，純協同過濾也能公平比較。
- `full`：正解可以是新遊戲；候選從「正解日期當天以前已存在」的所有遊戲抽（以全資料中最早被評論的日期判斷）。
- test stage 的圖包含 2017 上半年，所以同一位使用者在 test 題組中的 `user_activity` 可能比 val 題組高一級。
- 負樣本排除使用者**在任何期間評論過**的遊戲（含 < 2h、沒有時數、未來的互動）。
- `llm_users_{val,test}.csv`：固定的 1,000 位使用者（同時在 warm 與 full），LLM 類方法只跑這些人，非 LLM 方法也要在同一批人上回報一次，才能比較。

**評論文字**（`s07_export_text.py`）
- `reviews_text_{hist,val,test}.csv.gz`：同內容依期間拆開（hist = 2016 含以前、val = 2017 上半年、test = 2017 下半年）
- `reviews_slim{,_hist,_val,_test}.csv.gz`：精簡版，只有 `user_idx, item_idx, hours, review` 四欄（全資料 + 各期間）
- `reviews_text.csv.gz`：圖中 42,639 位使用者通過清理的所有評論（557,939 則，每個 user-game 一則），給 LLM 摘要、Wiki、案例分析用。

| 欄位 | 說明 |
|---|---|
| `user_idx`, `item_idx`, `app_name` | 與其他檔案相同的編號 |
| `date`, `hours`, `pos` | 評論日期、當時遊玩時數、是否 ≥ 2h |
| `period` | `hist` / `val` / `test` |
| `usable_in_val` / `usable_in_test` | **該 stage 可不可以用這則評論**（防洩漏，見下） |
| `early_access`, `compensation`, `found_funny` | 搶先體驗、免費取得、被標為有趣的次數 |
| `text` | 評論原文 |

**防洩漏**：val stage 只能用 `usable_in_val == True`（2016 以前）的評論；test stage 只能用 `usable_in_test == True`（2017/06 以前）。
評估期間的評論等於答案，不能拿來做摘要、KG 或 Wiki。
約 0.5% 的評論不是英文（例如日文），約 0.4% 是空白。
`hist` 期間的評論有一部分對應的遊戲不在圖中（被 5-core 過濾掉），所以數量比 `train_edges` + `weak_edges` 多。

**統計**：`stats.md`、`fig_hours.png`、`funnel.csv`

**活躍用戶分析**（`s08_activity.py`）
- `activity_stats.md`：邊數分布、集中度、各組輪廓、留存、評估集中的分布、兩個 stage 的分組變化
- `fig_activity.png`：(a) 邊數分布 (b) 各組人數 vs 邊數佔比 (c) 各組偏好熱門遊戲程度 (d) 2017 年是否仍活躍
- `user_activity.csv`：每位使用者一列（只用 2016 以前資料，留存欄位除外）

| 欄位 | 說明 |
|---|---|
| `n_train_val` / `n_train_test` | val / test stage 訓練圖中的邊數 |
| `activity_val` / `activity_test` | 依上面邊數的分組（與 `eval_*` 的 `user_activity` 相同規則） |
| `median_hours` | 喜歡的遊戲的遊玩時數中位數 |
| `head_share` | 喜歡的遊戲中屬於 head 的比例 |
| `median_item_pop` | 喜歡的遊戲被多少人喜歡（中位數） |
| `n_weak_val`, `weak_share` | < 2h 互動數與比例 |
| `first_date`, `last_hist_date`, `tenure_years` | 2016 以前第一則與最後一則正樣本評論日期、相隔年數 |
| `n_pos_val_period`, `n_pos_test_period` | 2017 上半年 / 下半年新喜歡的遊戲數（任何遊戲） |
| `in_eval_{val,test}_{warm,full}` | 是否出現在該題組 |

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
| val_warm | 0.490 | 0.269 | 0.102 |
| val_full | 0.549 | 0.323 | 0.103 |
| test_warm | 0.482 | 0.269 | 0.103 |
| test_full | 0.531 | 0.315 | 0.103 |

注意：
- **只比較同一組內的方法，不要跨組比較。** full 的候選池包含很多冷門遊戲，負樣本較容易排除，所以 MostPop 在 full 反而比 warm 高。
- 均勻抽樣的負樣本以冷門遊戲為主，MostPop 分數偏高是正常現象（熱門度偏差），論文中可說明。
- cold 正解在 MostPop 下熱門度為 0，用 `pop_group` 切片可看出主方法對新遊戲的幫助。

## 已知限制（寫進 Limitations）
- V2 只有正向評論（`recommended` 全為 True），< 2h 是「弱正樣本」而不是「不喜歡」。
- 只用有 user_id 的評論，可能偏向特定類型的使用者。
- `tags` 是玩家標籤、2018 年爬取，可能含少量評估期之後的資訊。
- `hours` 是寫評論當下的累積時數，不是最終時數。
