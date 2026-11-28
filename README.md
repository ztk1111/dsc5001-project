# Who Will Click? Customer History for Promotional Email Targeting

**DSC5001 Statistical Machine Learning I · Team Maple001**

[简体中文](README.zh-CN.md)

If an email campaign can contact only a fraction of its recipients, who should it select first? We use REES46 email records to predict whether a first send receives a click within seven days. We then rank the recipients of each campaign and compare how many recorded clicks each method recovers at a 10%, 20%, or 30% contact budget.

## Study and key results

| Comparison | Result on the chronological test set |
|---|---|
| **Campaign information vs. campaign information plus customer history** | Adding customer history increased random-forest average precision (AP) from **0.0067** to **0.0890**. Gains were positive across the three tabular model families and all development folds. |
| **Ranking vs. random selection at the same budget** | At a **10% per-campaign budget**, the history-aware random forest recovered **707 of 1,228** observed clicks (**57.6%**). Random selection at the same budget was expected to recover about **123**. |
| **A simple history rule vs. recent-event models** | The GRU achieved higher pooled AP than mean pooling (**0.1037** vs. **0.0943**), but the paired campaign-mean precision intervals for GRU minus pooling included zero at all three budgets. |

The practical comparison is within each campaign: select the same number of recipients and count how many of their already recorded clicks the ranking recovers.

## Data and evaluation

We use [REES46 Direct Messaging](https://rees46.com/en/datasets) and its [dataset documentation and demo](https://www.kaggle.com/datasets/mkechinov/direct-messaging). The demo contains 24 days and 18 bulk email campaigns. For the main experiments, we sample customers from the full archive using a deterministic hash of customer identifiers, with a sampling threshold of 0.0015, and retain their available email histories.

The analysis cohort includes **595,246** first customer–campaign sends, **14,269** customers, and **401** campaigns. A historical event is available only when it occurred before the campaign's first observed send. After a 30-day history-building period, the first **309** eligible campaigns form the development set and the last **78** form the test set. The test set contains **192,485** sends and **1,228** recorded clicks.

## Reproduce the results

Run the commands from the repository root. The raw archive and model checkpoints are not tracked. If you already have both prepared Parquet files, skip to step 3. The published tables and figures can be read without downloading the data.

### 1. Create the environment

```bash
conda env create -f environment.yml
conda activate 5001
```

The environment uses Python 3.11. The neural models use PyTorch with MPS when available and otherwise run on CPU.

### 2. Prepare the data

```bash
# Download the demo and supplementary campaign/calendar files.
python -m src.download_data

# Optional: check the demo's temporal and campaign coverage.
python -m src.audit_data

# Download the full archive (about 21.5 GB compressed).
python -m src.download_data --full

# Retain sampled customers' email histories and build the analysis data.
python -m src.sample_full_archive --keep-rate 0.0015
python -m src.prepare_data --messages data/raw/full_email_sample.csv
```

The last command writes `data/interim/analysis_sample.parquet` (prediction rows and labels) and `data/interim/email_events.parquet` (events available for building histories).

### 3. Run the experiments and checks

```bash
python -m src.run_experiments
python -m src.report_v1
python -m src.train_v2
python -m src.plot_report
python -m unittest discover -s tests
```

`src.report_v1` summarises the completed tabular experiments. `src.train_v2` builds the most recent event sequences from the event table and evaluates the smoothed-rate rule, pooling, and GRU. To redraw the main comparison charts from existing result CSVs, run only `python -m src.plot_report`.

## Reports and supporting material

| File | Contents |
|---|---|
| [10-page course presentation](reports/course/Team-Maple001-Main-Report.pdf) | Research questions, methods, results, and recommendations |
| [Code appendix PDF](reports/course/Team-Maple001-Appendix.pdf) | Complete project source listings with line numbers and a clickable index |
| [Study report](reports/submission_report.md) | Full results narrative and interpretation |
| [Tabular experiments](reports/experiment_report.md) · [Robustness](reports/v1_robustness.md) | Tuning, temporal folds, test-set results, and paired selection intervals |
| [Recent-event model results](reports/v2_report.md) | Historical rule, mean pooling, and GRU |
| [Figures](reports/figures/) · [Code guide](CODE_APPENDIX.md) | Visual results and a map of the reproduction workflow |

## Team

Tiankuo Zhang · Zeyuan Zu · Quanlin Meng · Fengqiong Liu · Liangpu Zhou
