# Steam Game Recommendation: Graph CF, Sequential Transformers & ReCAFR

Review-centric contrastive alignment (**ReCAFR**) evaluated across static Graph Collaborative Filtering (**LightGCN**, **SimGCL**) and Sequential Transformer (**BERT4Rec**, **SASRec**) backbones on the **UCSD Steam Video Games V2** dataset under a zero-leakage two-stage temporal evaluation protocol.

> Raw review texts / exported `reviews_text.csv` are shared on Google Drive:  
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
│   └── experiment.yaml                   # Hyperparameters & two-stage protocol config
├── figures/
│   ├── fig_slice_item_pop.png            # Item popularity slices (Head / Tail / Cold)
│   └── fig_error_analysis_deciles_coverage.png  # 10-decile NDCG@10 vs. Coverage@10
├── pre_process_code/                     # Dataset preprocessing scripts
├── processed_data/                       # Temporal train edges, maps & 100-candidate eval sets
├── results/
│   ├── test_warm_results.csv           # 3-seed main results (Warm, 13,884 users)
│   ├── test_full_results.csv           # 3-seed main results (Full, 16,815 users)
│   ├── val_warm_results.csv            # Validation stage results (Warm)
│   ├── val_full_results.csv            # Validation stage results (Full)
│   ├── cost_results.csv                # Params, best epoch, training/inference runtime & VRAM
│   ├── bootstrap_ci_summary.csv        # Single-model user-level Bootstrap 95% CIs (8 models)
│   ├── bootstrap_ci_paired_summary.csv # Paired user-level Bootstrap 95% CIs (A vs. B)
│   ├── ablation_sasrec_loss_warm.csv   # 3-seed ReCAFR+SASRec loss ablation (Warm)
│   ├── ablation_sasrec_loss_full.csv   # 3-seed ReCAFR+SASRec loss ablation (Full)
│   ├── slice_analysis_warm.json        # Popularity (head/tail) & user activity slices (Warm)
│   ├── slice_analysis_full.json        # Popularity (head/tail/cold) & user activity slices (Full)
│   └── error_analysis_deciles.json     # 10-decile user activity error analysis (NDCG@10 & Coverage@10)
├── scripts/
│   ├── run_graph_experiments.py          # LightGCN, SimGCL, ReCAFR+LightGCN, ReCAFR+SimGCL
│   ├── run_sequential_experiments.py     # SASRec, BERT4Rec
│   ├── run_recafr_seq_experiments.py     # ReCAFR+SASRec, ReCAFR+BERT4Rec
│   ├── run_bootstrap_eval.py             # Single-model & paired Bootstrap 95% CI evaluation
│   ├── run_sasrec_ablation.py            # 3-seed ReCAFR+SASRec loss ablation (L_rev / L_align / SVD)
│   ├── run_error_analysis.py             # 10-decile user activity error analysis (D1–D10)
│   └── plot_results.py                   # Plot item popularity slices & 10-decile error analysis
└── src/
    ├── data/                             # SteamDataset loader & MiniLM review encoder
    ├── eval/                             # Fixed 100-candidate evaluator, slices, case studies & metrics
    ├── models/
    │   ├── base.py                       # BaseRecommender & InfoNCE loss
    │   ├── cf/                           # LightGCN, SimGCL
    │   ├── recafr.py                     # ReCAFR wrapper for Graph CF
    │   └── sequential/                   # SASRec, BERT4Rec, ReCAFRSeq
    ├── trainer.py                        # Graph model factory
    └── utils.py                          # Seeding, timing, GPU memory & JSON helpers
```

---

## Two-Stage Temporal Protocol

1. **Validation Stage (`val`)**: Train strictly on interactions and reviews before `2017-01-01` (`train_edges_val.csv`); tune hyperparameters and select `best_epoch` via early stopping on `eval_val_warm.csv` (`NDCG@10`).
2. **Test Stage (`test`)**: Re-train from scratch on interactions and reviews before `2017-07-01` (`train_edges_test.csv`) for the fixed `best_epoch` across 3 random seeds (`42, 43, 44`), then evaluate on fixed 100-candidate ranking sets (1 positive + 99 negatives):
   - **Test Warm** (`eval_test_warm.csv`, 13,884 users): Ground-truth item appears in the training graph.
   - **Test Full** (`eval_test_full.csv`, 16,815 users): Includes **4,359 (25.92%)** strict cold-start ground-truth items unseen before `2017-07-01`.

---

## Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(GPU with CUDA recommended; scripts automatically fall back to CPU if CUDA is unavailable.)*

### 2. Pure CF & Pure Sequential Models (No Extra Downloads Required!)
`LightGCN`, `SimGCL`, `SASRec`, and `BERT4Rec` run directly on `processed_data/` with **no review cache needed**:
```bash
# Pure Graph CF baselines
python scripts/run_graph_experiments.py --config configs/experiment.yaml --models lightgcn simgcl

# Pure Sequential Transformer baselines
python scripts/run_sequential_experiments.py --config configs/experiment.yaml
```

### 3. Build Review Cache (Only Required for `ReCAFR+*` Models)
Large review files (`train_reviews_test.parquet` ~126 MB and `review_embeddings_test.npy` ~617 MB) exceed GitHub's 100 MB limit and are generated locally in ~2 minutes (requires internet once to fetch `sentence-transformers/all-MiniLM-L6-v2` ~90 MB).

Choose **either** review source:
- **Option A (Fast path — recommended)**: Download `reviews_text.csv` (or `reviews_text.csv.gz`) from the [team Google Drive](https://drive.google.com/drive/folders/1srfK0_1Qgxr61ZV6Wpyr6G_v0bbR48F5?usp=sharing) into `processed_data/`, then run:
  ```bash
  python -m src.data.extract_reviews --data_dir processed_data --cache_dir data/review_cache
  ```
- **Option B (From UCSD raw archive)**: Download [`steam_reviews.json.gz`](https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_reviews.json.gz) into `data/raw/steam_reviews.json.gz`, then run:
  ```bash
  python -m src.data.extract_reviews \
    --data_dir processed_data \
    --raw_reviews_gz data/raw/steam_reviews.json.gz \
    --cache_dir data/review_cache
  ```

### 4. Run Review-Enhanced (`ReCAFR+*`) Models
```bash
# Graph CF + ReCAFR
python scripts/run_graph_experiments.py --config configs/experiment.yaml

# Sequential Transformer + ReCAFR
python scripts/run_recafr_seq_experiments.py --config configs/experiment.yaml
```

### 5. Run 10-Decile User Activity Error Analysis & Plot Figures
```bash
python scripts/run_error_analysis.py --config configs/experiment.yaml
python scripts/plot_results.py --results_dir results --fig_dir figures
```

### 6. Run Bootstrap 95% CI Evaluation & SASRec Loss Ablation
```bash
# Single-model & paired Bootstrap 95% CIs across all 8 models (1,000 resamples)
python scripts/run_bootstrap_eval.py --config configs/experiment.yaml

# 3-seed ReCAFR+SASRec loss ablation (Full vs. w/o L_rev vs. w/o L_align vs. w/o SVD Init vs. SASRec)
python scripts/run_sasrec_ablation.py --config configs/experiment.yaml
```
