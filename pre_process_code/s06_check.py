"""Step 6: 自動檢查 (資料洩漏、候選集、ID)。任何一項失敗會 raise AssertionError。"""
import pandas as pd

import config as C

O = C.OUT_DIR


def main():
    users = pd.read_csv(O / "user_map.csv")
    items = pd.read_csv(O / "item_map.csv")
    # 用原始評論 (未清理) 檢查: 負樣本不可是使用者評論過的任何遊戲
    raw = pd.read_parquet(O / "reviews_raw.parquet", columns=["user_id", "product_id"])
    u2i = dict(zip(users["user_id"].astype(str), users["user_idx"]))
    p2i = dict(zip(items["product_id"].astype(str), items["item_idx"]))
    raw = raw[raw["user_id"].isin(u2i)]
    seen = (raw.assign(u=raw["user_id"].map(u2i), i=raw["product_id"].map(p2i))
               .groupby("u")["i"].agg(set).to_dict())

    assert users["user_idx"].tolist() == list(range(len(users))), "user_idx 不連續"
    assert items["item_idx"].tolist() == list(range(len(items))), "item_idx 不連續"

    for st, start, end in [("val", C.VAL_START, C.TEST_START), ("test", C.TEST_START, None)]:
        tr = pd.read_csv(O / f"train_edges_{st}.csv", parse_dates=["date"])
        wk = pd.read_csv(O / f"weak_edges_{st}.csv", parse_dates=["date"])
        assert tr["date"].max() < pd.Timestamp(start), f"{st}: 訓練邊含評估期間資料"
        assert wk["date"].max() < pd.Timestamp(start), f"{st}: weak 邊含評估期間資料"
        assert not tr.duplicated(["user_idx", "item_idx"]).any(), f"{st}: 訓練邊重複"
        assert tr["user_idx"].between(0, len(users) - 1).all()
        train_pairs = set(zip(tr["user_idx"], tr["item_idx"]))
        graph = set(items.loc[items[f"in_graph_{st}"], "item_idx"])
        assert graph == set(tr["item_idx"]), f"{st}: in_graph 旗標與訓練邊不一致"

        for kind in ["warm", "full"]:
            ev = pd.read_csv(O / f"eval_{st}_{kind}.csv", parse_dates=["answer_date"])
            assert ev["user_idx"].is_unique, f"{st}_{kind}: 同一使用者多題"
            assert (ev["answer_date"] >= pd.Timestamp(start)).all()
            if end:
                assert (ev["answer_date"] < pd.Timestamp(end)).all()
            for u, p, negs in zip(ev["user_idx"], ev["pos_item"], ev["neg_items"]):
                n = [int(x) for x in negs.split()]
                assert len(n) == C.N_NEG and len(set(n)) == C.N_NEG, "負樣本數量或重複"
                assert p not in n, "正解出現在負樣本"
                assert not (set(n) & seen[u]), "負樣本是使用者互動過的遊戲"
                assert (u, p) not in train_pairs, "正解已在訓練邊中"
                if kind == "warm":
                    assert p in graph and set(n) <= graph, "warm 題含圖外遊戲"
            print(f"OK  eval_{st}_{kind}: {len(ev):,} 題")
        print(f"OK  {st} stage: 訓練邊 {len(tr):,} 條, 最晚日期 {tr['date'].max().date()} < {start}")
    print("全部檢查通過")


if __name__ == "__main__":
    main()
