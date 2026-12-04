"""Step 6: 自動檢查 (資料洩漏、候選集、ID、分組)。任何一項失敗會 raise AssertionError。"""
import pandas as pd

import config as C
from s04_make_eval import activity_group, head_items

O = C.OUT_DIR


def main():
    users = pd.read_csv(O / "user_map.csv", dtype={"user_id": str})
    items = pd.read_csv(O / "item_map.csv", dtype={"product_id": str})
    # 用原始評論 (未清理) 檢查: 負樣本不可是使用者評論過的任何遊戲
    raw = pd.read_parquet(O / "reviews_raw.parquet", columns=["user_id", "product_id", "date"])
    first_seen = pd.to_datetime(raw["date"], errors="coerce").groupby(raw["product_id"]).min()
    item_seen = dict(zip(items["item_idx"], items["product_id"].map(first_seen)))
    u2i = dict(zip(users["user_id"], users["user_idx"]))
    p2i = dict(zip(items["product_id"], items["item_idx"]))
    raw = raw[raw["user_id"].isin(u2i)]
    seen = (raw.assign(u=raw["user_id"].map(u2i), i=raw["product_id"].map(p2i))
               .groupby("u")["i"].agg(set).to_dict())

    # 正解必須是評估期間「第一個」正樣本 (依日期, 再依原始順序)
    inter = pd.read_parquet(O / "interactions_clean.parquet")
    inter = inter[inter["user_id"].isin(u2i) & inter["pos"]]
    inter = inter.assign(u=inter["user_id"].map(u2i), i=inter["product_id"].map(p2i))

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
        deg = tr["item_idx"].value_counts()
        assert deg.min() >= C.CORE_K, f"{st}: 圖中有遊戲少於 {C.CORE_K} 條邊"
        assert tr["user_idx"].value_counts().min() >= C.CORE_K, f"{st}: 有使用者少於 {C.CORE_K} 條邊"
        head = head_items(deg)
        n_train = tr["user_idx"].value_counts()

        win = inter[inter["date"] >= start]
        if end:
            win = win[win["date"] < end]
        win = win.sort_values(["u", "date", "row_id"])
        first_full = dict(zip(*win.drop_duplicates("u")[["u", "i"]].T.values))
        first_warm = dict(zip(*win[win["i"].isin(graph)].drop_duplicates("u")[["u", "i"]].T.values))

        for kind in ["warm", "full"]:
            ev = pd.read_csv(O / f"eval_{st}_{kind}.csv", parse_dates=["answer_date"])
            assert ev["user_idx"].is_unique, f"{st}_{kind}: 同一使用者多題"
            assert (ev["answer_date"] >= pd.Timestamp(start)).all()
            if end:
                assert (ev["answer_date"] < pd.Timestamp(end)).all()
            first = first_warm if kind == "warm" else first_full
            assert set(ev["user_idx"]) == set(first), f"{st}_{kind}: 出題使用者不符"
            for u, p, negs, d, pg, nt in zip(ev["user_idx"], ev["pos_item"], ev["neg_items"],
                                            ev["answer_date"], ev["pop_group"], ev["user_n_train"]):
                n = [int(x) for x in negs.split()]
                assert len(n) == C.N_NEG and len(set(n)) == C.N_NEG, "負樣本數量或重複"
                assert p not in n, "正解出現在負樣本"
                assert not (set(n) & seen[u]), "負樣本是使用者互動過的遊戲"
                assert (u, p) not in train_pairs, "正解已在訓練邊中"
                assert p == first[u], "正解不是評估期間第一個正樣本"
                assert nt == n_train.get(u, 0), "user_n_train 錯誤"
                assert pg == ("cold" if p not in graph else ("head" if p in head else "tail")), "pop_group 錯誤"
                if kind == "warm":
                    assert p in graph and set(n) <= graph, "warm 題含圖外遊戲"
                else:
                    assert all(item_seen[x] <= d for x in n), "full 負樣本在正解日期時尚未上架"
            assert (ev["user_activity"].astype(str) == activity_group(ev["user_n_train"]).astype(str)).all(), \
                "user_activity 分組錯誤"
            print(f"OK  eval_{st}_{kind}: {len(ev):,} 題")
        print(f"OK  {st} stage: 訓練邊 {len(tr):,} 條, 最晚日期 {tr['date'].max().date()} < {start}")
    print("全部檢查通過")


if __name__ == "__main__":
    main()
