# What transfers in cross-machine tool wear regression?

Code and per-run results for the controlled study of multi-source unsupervised domain adaptation for flank wear (VB)
regression across machine tools (Hannover/IFW milling dataset, external validation on NASA milling).

Raw data are **not** redistributed here. Download them from the original sources:
- Hannover/IFW: Denkena, Klemme & Stiehl, *Data in Brief* 50 (2023) 109574 (Mendeley Data).
- NASA milling: Agogino & Goebel, NASA Ames Prognostics Data Repository (`mill.mat`).

## Pipeline

Run the notebooks in this order. Steps 0–1 ran on Google Colab; steps 2–6 on Kaggle (one NVIDIA T4); step 7 on any CPU.

| Step | Notebook | Input | Output | Manuscript |
|---|---|---|---|---|
| 0 | `data_prep/00_hannover_audit.ipynb` | raw Hannover files | coverage tables, wear trajectories | Fig. 2(a) |
| 1 | `data_prep/01_build_cache.ipynb` | raw Hannover files | `{tool}_shard*.npz`, `target_split_manifest.csv`, `pipeline_config.json` | Table 1, Fig. 2(b) |
| 2 | `experiments/02_bounds_oracles.ipynb` | cache from step 1 | `phase2a_bounds.csv`, `phase2a_full_oracle.csv` | Table 3 (oracles) |
| 3 | `experiments/03_controlled_hannover.ipynb` | cache | `phase6a.csv` | Tables 4–6, Fig. 3 |
| 4 | `experiments/04_consistency_form.ipynb` | cache | `phase6b.csv` | Table 7 |
| 5 | `experiments/05_signal_shift.ipynb` | cache | `phase6c_features.npz`, `phase6c_tool_stats.csv` | Tables 9–10, Fig. 4 |
| 6 | `experiments/06_nasa_controlled.ipynb` | `mill.mat` | `phase6d.csv` | Table 8 |
| 7 | `analysis/07_tables_figures.ipynb` (`.py`) | `results/` | `tables/`, `figures/` | all tables and Figs. 3–4 |
| 6b | `experiments/06b_nasa_sourcescale.ipynb` | `mill.mat` | `phase6f.csv` | Table 8 (revision: label scale from source conditions only) |
| 8 | `experiments/08_revision_grid.ipynb` | cache, `phase6a.csv` | `phase8.csv`, `preds/*.npz` | revision controls: pooled multi-head, per-domain BN, full MFSAN, alignment weights, seeds 3–4 |
| 8a | `analysis/08_robust_stats.py` | `results/` | `tables/table5r_*`, `table6r_*`, `tableA6_*` | Holm, rank-biserial, rotation-cluster bootstrap and sign-flip tests |
| 9 | `analysis/09_wear_stage.py` | `preds/` | `tables/table11_*`, `table12_*` | error by wear stage, tool-change calls |

After step 1, upload the cache folder as a Kaggle dataset and attach it to the notebooks of steps 2–5.
Steps 3, 4 and 6 skip rows that already exist in their output CSV, so a long grid can be split over several sessions
(`ROTATION_FILTER`, `METHOD_FILTER`).

To regenerate every table and figure from the stored results:

```bash
pip install numpy pandas scipy matplotlib
python analysis/07_tables_figures.py        # reads results/, writes tables/ and figures/
```

## Results files

| File | Rows | Content |
|---|---|---|
| `results/phase6a.csv` | method × target × seed | Controlled Hannover comparison (3 seeds). Columns: `MAE` (µm), `adapt_frac` (share of the training loss from the adaptation term at the selected epoch), `val_mae` (source validation). |
| `results/phase6b.csv` | | Consistency-penalty form and weight; head-wise model selection |
| `results/phase6c_*` | | Label-free signal features and per-tool amplitude statistics |
| `results/phase6d.csv` | | NASA milling, controlled protocol (5 seeds) |
| `results/phase2a_*.csv` | | ERM, support-oracle and full-oracle bounds (5 seeds) |
| `results/phase6f.csv` | | NASA milling rerun with the label scale taken from source conditions only (replaces `phase6d.csv`) |
| `results/phase8.csv` | method × target × seed | Revision runs; also `oracle_mae`/`oracle_ep` (target MAE at the best epoch in hindsight, diagnostic only) |

Method labels: `P-` pooled learners (`P-ERM`, `P-ERM-tgtBN` = BN-exposure control, `P-ERMwide` = parameter-matched,
`P-MMD`, `P-CORAL`); `MS-` multi-source learners (`MS-ERM` = no consistency, `MS-cons` = proposed recipe).
Rows for variants not reported in the manuscript (`MS-cons-mean`, `MS-ERM-noTgt`, `P-DAREGRAM`) are kept for completeness.

## Protocol (summary)

Target labels are used only for the reported test metrics. Early stopping uses 15% of the source recordings, held out
from training. Each source domain is standardised with its own statistics; the target with its unlabelled support set
only. Splits are at recording level. Every learner receives one batch of 128 windows per source domain and 128 target
support windows per step, AdamW (lr 1e-3, wd 1e-4), ≤30 epochs × 200 steps, patience 6, deterministic cuDNN.
Statistics are computed over transfer tasks (seeds averaged): two-sided Wilcoxon signed-rank tests and 95% hierarchical
bootstrap intervals (tasks, then seeds within tasks).
