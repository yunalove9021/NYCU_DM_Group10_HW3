# Steam Game Recommendation: Graph CF, Sequential Transformers & ReCAFR

Review-centric contrastive alignment (**ReCAFR**) evaluated across static Graph Collaborative Filtering (**LightGCN**, **SimGCL**) and Sequential Transformer (**BERT4Rec**, **SASRec**) backbones on the **UCSD Steam Video Games V2** dataset under a zero-leakage two-stage temporal evaluation protocol.

> Raw review texts / preprocessed review files are shared on Google Drive:  
> https://drive.google.com/drive/folders/1srfK0_1Qgxr61ZV6Wpyr6G_v0bbR48F5?usp=sharing

---

## Models Compared (8 Models)

| Family | Backbone | Review-Enhanced (+ReCAFR) |
| :--- | :--- | :--- |
| **Graph CF** | `lightgcn`, `simgcl` | `recafr_lightgcn`, `recafr_simgcl` |
| **Sequential Transformer** | `bert4rec`, `sasrec` | `recafr_bert4rec`, `recafr_sasrec` |

- **ReCAFR** (Dong et al., WSDM 2025) injects review semantics purely during training via leakage-free SVD embedding initialization and dual contrastive alignment ($\mathcal{L}_{\text{rev}} + \mathcal{L}_{\text{align}}$), adding **zero inference overhead**.
- **SASRec** and **BERT4Rec** are trained with Full Softmax Cross-Entropy strictly over in-graph warm items (`in_graph_{stage}`) to prevent future item leakage.

---

## Repository Structure

```text
.
├── configs/
│   └── experiment.yaml                 # Hyperparameters & two-stage protocol config
├── pre_process_code/                   # Dataset preprocessing scripts
├── processed_data/                     # Temporal train edges, maps & 100-candidate eval sets
├── results/
│   ├── test_warm_results.csv           # 3-seed main results (Warm, 14,076 users)
│   ├── test_full_results.csv           # 3-seed main results (Full, 16,815 users)
│   ├── val_warm_results.csv            # Validation stage results (Warm)
│   ├── val_full_results.csv            # Validation stage results (Full)
│   ├── cost_results.csv                # Params, best epoch, training/inference runtime & VRAM
│   ├── slice_analysis_warm.json        # Popularity (head/tail) & user activity slices (Warm)
│   └── slice_analysis_full.json        # Popularity (head/tail/cold) & user activity slices (Full)
├── scripts/
│   ├── run_graph_experiments.py        # LightGCN, SimGCL, ReCAFR+LightGCN, ReCAFR+SimGCL
│   ├── run_sequential_experiments.py   # SASRec, BERT4Rec
│   └── run_recafr_seq_experiments.py   # ReCAFR+SASRec, ReCAFR+BERT4Rec
└── src/
    ├── data/                           # SteamDataset loader & MiniLM review encoder
    ├── eval/                           # Fixed 100-candidate evaluator, slices, case studies & metrics
    ├── models/
    │   ├── base.py                     # BaseRecommender & InfoNCE loss
    │   ├── cf/                         # LightGCN, SimGCL
    │   ├── recafr.py                   # ReCAFR wrapper for Graph CF
    │   └── sequential/                 # SASRec, BERT4Rec, ReCAFRSeq
    ├── trainer.py                      # Graph model factory
    └── utils.py                        # Seeding, timing, GPU memory & JSON helpers
```

---

## Two-Stage Temporal Protocol

1. **Validation Stage (`val`)**: Train strictly on interactions and reviews before `2017-01-01` (`train_edges_val.csv`); tune hyperparameters and select `best_epoch` via early stopping on `eval_val_warm.csv` (`NDCG@10`).
2. **Test Stage (`test`)**: Re-train from scratch on interactions and reviews before `2017-07-01` (`train_edges_test.csv`) for the fixed `best_epoch` across 3 random seeds (`42, 43, 44`), then evaluate on fixed 100-candidate ranking sets (1 positive + 99 negatives):
   - **Test Warm** (`eval_test_warm.csv`, 14,076 users): Ground-truth item appears in the training graph.
   - **Test Full** (`eval_test_full.csv`, 16,815 users): Includes 2,739 strict cold-start ground-truth items unseen before `2017-07-01`.

---

## Main Results (3 Seeds: 42, 43, 44)

### Test Warm (14,076 users)

| Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | MRR | Coverage@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgcn` | 0.5380 ± 0.0022 | 0.3793 ± 0.0011 | 0.7034 ± 0.0012 | 0.4330 ± 0.0006 | 0.8418 ± 0.0015 | 0.4681 ± 0.0007 | 0.3636 ± 0.0007 | 0.7435 ± 0.0012 |
| `simgcl` | 0.5496 ± 0.0007 | 0.3873 ± 0.0004 | 0.7132 ± 0.0009 | 0.4404 ± 0.0006 | 0.8368 ± 0.0012 | 0.4719 ± 0.0005 | 0.3683 ± 0.0005 | 0.7171 ± 0.0016 |
| `recafr_lightgcn` | 0.5591 ± 0.0013 | 0.3965 ± 0.0010 | 0.7221 ± 0.0009 | 0.4493 ± 0.0008 | 0.8510 ± 0.0008 | 0.4821 ± 0.0004 | 0.3780 ± 0.0007 | 0.7334 ± 0.0007 |
| `recafr_simgcl` | 0.5601 ± 0.0006 | 0.3976 ± 0.0007 | 0.7186 ± 0.0013 | 0.4491 ± 0.0008 | 0.8357 ± 0.0009 | 0.4790 ± 0.0008 | 0.3775 ± 0.0007 | 0.7172 ± 0.0005 |
| `bert4rec` | 0.5983 ± 0.0052 | 0.4363 ± 0.0037 | 0.7467 ± 0.0054 | 0.4845 ± 0.0038 | 0.8720 ± 0.0044 | 0.5164 ± 0.0035 | 0.4155 ± 0.0031 | 0.7181 ± 0.0039 |
| `recafr_bert4rec` | 0.6277 ± 0.0017 | 0.4623 ± 0.0019 | 0.7765 ± 0.0013 | 0.5106 ± 0.0011 | 0.8906 ± 0.0017 | 0.5396 ± 0.0010 | 0.4389 ± 0.0018 | 0.7217 ± 0.0097 |
| `sasrec` | 0.6401 ± 0.0030 | 0.4730 ± 0.0020 | 0.7839 ± 0.0024 | 0.5198 ± 0.0017 | 0.8943 ± 0.0022 | 0.5480 ± 0.0016 | 0.4482 ± 0.0015 | 0.7690 ± 0.0036 |
| **`recafr_sasrec`** | **0.6436 ± 0.0006** | **0.4762 ± 0.0009** | **0.7914 ± 0.0010** | **0.5243 ± 0.0010** | **0.9002 ± 0.0010** | **0.5520 ± 0.0008** | **0.4514 ± 0.0013** | **0.8409 ± 0.0018** |

### Test Full (16,815 users, including 2,739 cold-start items)

| Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 | MRR | Coverage@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgcn` | 0.5390 ± 0.0009 | 0.3984 ± 0.0003 | 0.6476 ± 0.0008 | 0.4338 ± 0.0004 | 0.7239 ± 0.0006 | 0.4532 ± 0.0002 | 0.3780 ± 0.0003 | 0.4287 ± 0.0007 |
| `simgcl` | 0.5454 ± 0.0013 | 0.4042 ± 0.0008 | 0.6415 ± 0.0008 | 0.4356 ± 0.0009 | 0.6988 ± 0.0006 | 0.4502 ± 0.0009 | 0.3809 ± 0.0011 | 0.5577 ± 0.0030 |
| `recafr_lightgcn` | 0.5517 ± 0.0010 | 0.4115 ± 0.0005 | 0.6549 ± 0.0006 | 0.4452 ± 0.0004 | 0.7224 ± 0.0005 | 0.4623 ± 0.0005 | 0.3900 ± 0.0005 | 0.4582 ± 0.0004 |
| `recafr_simgcl` | 0.5499 ± 0.0006 | 0.4112 ± 0.0003 | 0.6392 ± 0.0004 | 0.4404 ± 0.0003 | 0.6967 ± 0.0010 | 0.4550 ± 0.0004 | 0.3877 ± 0.0003 | 0.5799 ± 0.0038 |
| `bert4rec` | 0.5584 ± 0.0060 | 0.4324 ± 0.0046 | 0.6245 ± 0.0081 | 0.4539 ± 0.0054 | 0.6867 ± 0.0034 | 0.4695 ± 0.0040 | 0.4108 ± 0.0040 | 0.7692 ± 0.0050 |
| `recafr_bert4rec` | 0.5846 ± 0.0016 | 0.4550 ± 0.0012 | 0.6533 ± 0.0015 | 0.4776 ± 0.0007 | 0.7112 ± 0.0021 | 0.4921 ± 0.0009 | 0.4321 ± 0.0009 | 0.7255 ± 0.0005 |
| `sasrec` | 0.5963 ± 0.0019 | 0.4643 ± 0.0011 | **0.6687 ± 0.0060** | 0.4880 ± 0.0023 | **0.7263 ± 0.0097** | 0.5025 ± 0.0032 | 0.4405 ± 0.0014 | 0.7373 ± 0.0026 |
| **`recafr_sasrec`** | **0.5984 ± 0.0019** | **0.4685 ± 0.0007** | 0.6658 ± 0.0038 | **0.4906 ± 0.0011** | 0.7205 ± 0.0084 | **0.5043 ± 0.0023** | **0.4447 ± 0.0006** | **0.8243 ± 0.0016** |

### Slice Highlights (NDCG@10)

| Model | Warm Head (10,415) | Warm Tail (3,661) | Full Cold (2,739) |
| :--- | :---: | :---: | :---: |
| `lightgcn` | 0.5297 | 0.1609 | 0.0000 |
| `simgcl` | 0.5370 | 0.1649 | 0.0007 |
| `recafr_lightgcn` | 0.5429 | 0.1800 | 0.0001 |
| `recafr_simgcl` | 0.5426 | 0.1844 | 0.0007 |
| `bert4rec` | 0.5708 | 0.2598 | 0.0249 |
| `recafr_bert4rec` | 0.5843 | 0.3048 | 0.0164 |
| `sasrec` | **0.6007** | 0.2838 | 0.0119 |
| `recafr_sasrec` | 0.5982 | **0.3153** | 0.0107 |

---

## Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract and encode training-period reviews (place raw steam_reviews.json.gz under data/raw/)
python -m src.data.extract_reviews \
  --data_dir processed_data \
  --raw_reviews_gz data/raw/steam_reviews.json.gz \
  --cache_dir data/review_cache

# 3. Run Graph CF + ReCAFR models
python scripts/run_graph_experiments.py --config configs/experiment.yaml

# 4. Run Sequential Transformer baselines (SASRec & BERT4Rec)
python scripts/run_sequential_experiments.py --config configs/experiment.yaml

# 5. Run Review-Enhanced Sequential models (ReCAFR+SASRec & ReCAFR+BERT4Rec)
python scripts/run_recafr_seq_experiments.py --config configs/experiment.yaml
```
