# Steam V2 前處理統計

設定: 正樣本 hours >= 2; 歷史 < 2017-01-01 <= 驗證 < 2017-07-01 <= 測試; 5-core; 每題 1 正解 + 99 負樣本; seed = 42

## 1. 清理流程

| step | rows | users | items |
|---|---|---|---|
| 0 raw reviews | 7,793,069 | - | 15,474 |
| 1 keep rows with user_id | 3,176,223 | 1,485,611 | 14,513 |
| 2 drop exact duplicate rows | 2,832,936 | 1,485,611 | 14,513 |
| 3 drop missing hours | 2,825,200 | 1,483,232 | 14,448 |
| 4 dedup (user, item), keep earliest | 2,824,799 | 1,483,232 | 14,448 |
| 5 positives (hours >= 2) | 2,389,602 | 1,332,151 | 12,781 |
| 6a history positives | 1,564,760 | 923,135 | 9,113 |
| 6b history positives, 5-core | 381,237 | 42,639 | 4,857 |

## 2. 時間切分 (清理後, 全部有 user_id 的使用者)

| period | interactions | positives | users | items | pos_share |
|---|---|---|---|---|---|
| hist | 1,852,706 | 1,564,760 | 1,034,297 | 9,896 | 0.8446 |
| val | 383,000 | 324,651 | 276,030 | 9,567 | 0.8477 |
| test | 589,093 | 500,191 | 417,253 | 11,696 | 0.8491 |

## 3. User-Item Graph

使用者 = 歷史期間 5-core 後的使用者 (42,639 人), 兩個 stage 相同。 test stage 的圖 = 歷史 + 驗證期間正樣本。

| stage | users | items | edges | density | edges/user (median) | head items | head edge share | weak (<2h) edges |
|---|---|---|---|---|---|---|---|---|
| val | 42,639 | 4,857 | 381,237 | 0.0018 | 7 | 977 | 0.773 | 68,786 |
| test | 42,639 | 5,340 | 419,207 | 0.0018 | 7 | 1,078 | 0.7754 | 78,205 |

## 4. 屬性節點 (主方法)

只保留連到 >= 5 款遊戲的屬性值。全部 14,448 款遊戲中, 14,448 款至少有一個屬性。

| attr_type | attributes | edges | items |
|---|---|---|---|
| developer | 335 | 2,827 | 2,827 |
| genres | 21 | 36,933 | 14,084 |
| publisher | 365 | 5,500 | 5,500 |
| specs | 29 | 52,581 | 14,047 |
| tags | 331 | 111,444 | 14,443 |

## 5. 評估集

warm: 正解一定在訓練圖中; full: 正解可為新遊戲 (cold)。

| set | users | head | tail | cold | cold share |
|---|---|---|---|---|---|
| val_warm | 13,165 | 8,941 | 4,224 | 0 | 0 |
| val_full | 15,542 | 8,330 | 3,810 | 3,402 | 0.2189 |
| test_warm | 13,884 | 9,242 | 4,642 | 0 | 0 |
| test_full | 16,815 | 8,378 | 4,078 | 4,359 | 0.2592 |
