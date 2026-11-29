## games.parquet

game data, each row is a game

    product_id
    app_name
    release_date
    price
    early_access(是否搶先體驗過)
    tags玩家標籤
    genres 官方類型
    specs 遊戲功能
    developer 開發商
    publisher 發行商

## interactions_clean.parquet

comment data, each row is a comment

    user_id
    product_id(game id)
    hours(遊玩時數)
    date
    pos(我設定的, 是否大於2小)
    period (2016前, 2017上半, 2017下半)
    early_access 評論時這款遊戲是否還在搶先體驗
    compensation 遊戲是否免費取得（例如開發商贈送）

## user_map.csv

user map

    user_idx: 0-42638
    user_id: SteamID

## User-Item Graph

train_edges_val.csv(2016前) / train_edges_test.csv(2017 6月前)
each row is an edge，在檔案都是推薦的遊戲(遊玩時數 ≥ 2 小時)

    user_idx
    item_idx
    hours
    date

eval_val_warm.csv(2017上半) / eval_val_full.csv(2017上半)

eval_test_warm.csv(2017下半) / eval_test_full.csv(2017下半)

warm 表示無包含該年度新遊戲，full有

例如:

    1. 20170725 遊玩 Dead By Daylight(但DBD是2017下半年出的 所以只會出現在eval_test_full.csv)
    2. 20170725 遊玩 LoL(LoL很早就出了)

## review_text.csv

User 對應的 comment text