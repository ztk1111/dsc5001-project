# DSC 5001 · Code Appendix

## Data and split

- Build the customer sample from the archive using the ID-hash rule in `src/sample_full_archive.py`; keep every available email for sampled customers. Run the audit and first-send/7-day-label preparation in `src/audit_data.py` and `src/prepare_data.py`.
- Identify activities by `(campaign_type, campaign_id)`. Use the first observed send in the sampled email event table as the prediction cutoff. Calendar features use this same cutoff; history events must be strictly earlier.
- Reproduce the 30-day history buildup, three expanding development folds and latest 20% campaign holdout using `src/split.py`. Only mature training labels enter a fit. V2 also applies a campaign-disjoint, seven-day-purged validation split inside the eligible development training rows.

## Models and outputs

| Step | Entry point | Evidence |
|---|---|---|
| V1 equal-weight experiment | `python -m src.run_experiments` | Tuning, fold and holdout metrics; activity-level capacity results |
| V1 robustness and interpretation | `python -m src.report_v1` | Week-block intervals, pooled selection counts, paired AP/Brier, standardized LR coefficients |
| V2 ranking experiment | `python -m src.train_v2` | Rule/Pool/GRU overall and capacity metrics, both GRU contrasts, checkpoints |
| Regression tests | `python -m unittest discover -s tests` | Cutoff, 0/1/32-event masks, short GRU input, purged early stop, block pairing |

Run the steps from the repository root after preparing data as described in the README. V2 builds sequences in sample order and right-pads short histories. To reuse a V2 checkpoint, construct matrices with `build_v2_matrices` and matching sequences with `build_sequences`, then call `score_checkpoint` with the saved file and both inputs. Its outputs are ranking scores, not calibrated probabilities. The checkpoint is not a substitute for the feature and event definitions.

## Reading the capacity results

Within each activity, take `ceil(capacity × recipients)` scores and break ties by message ID. The activity mean treats each activity equally; pooled precision divides total hits by total selections, and pooled coverage divides total hits by all observed clicks. Random results are analytical expectations over the same activity-specific budgets. The paired interval resamples contiguous calendar weeks by campaign first send and is approximate: repeated customers and dependence across weeks remain possible.
