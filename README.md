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
