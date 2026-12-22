# When Machine Learning Pays Off in ERP Procurement

Code and results for the paper *When Machine Learning Pays Off in ERP Procurement: Decomposing the
Decision Value of Purchase-Order Pre-Checks* by Georgina Asuah, Tamás Orosz and Evelyn Lamisi Asuah
(submitted to *Machine Learning with Applications*).

The study asks whether a buyer should pre-check a purchase-order item when it is created, and splits
the value of a checking policy into the contributions of a risk signal, the cost structure and
learning (the decision-value ladder). Everything runs on the public BPI Challenge 2019
purchase-to-pay event log.

## Data

The BPI Challenge 2019 event log is openly available from 4TU.ResearchData under CC BY 4.0:
https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1

Download `BPI_Challenge_2019.xes` (about 700 MB) and pass its path to the scripts below. The XES file is
converted to CSV by a streaming parser on first use. The log is not included in this repository.

## Quick start

```bash
git clone https://github.com/<your-account>/erp-precheck-decision-value.git
cd erp-precheck-decision-value
pip install -r requirements.txt               # or requirements-lock.txt for the exact versions
./run_all.sh /path/to/BPI_Challenge_2019.xes  # every table and figure, written to out/
```

Without the log, the simulation with known risks runs in seconds:
`PYTHONPATH=src python3 -m p2p.sim_truncation out`. The leakage test (also run by `run_all.sh`):
`P2P_LOG=/path/to/BPI_Challenge_2019.xes python3 tests/test_leakage.py`.

Or open `notebooks/P2P_governed_execution_experiments.ipynb` in Jupyter or Google Colab. The
notebook recreates the code if needed, runs every analysis and checks the results against the
values reported in the paper. An executed copy with all outputs is included.

## Contents

| Path | What it is |
| --- | --- |
| `src/p2p/load.py`, `xes2csv.py` | Loading, streaming XES conversion, data-quality report |
| `src/p2p/build.py` | Decision-point dataset, outcome definitions, flat and object-context features (maturity-adjusted history rates) |
| `src/p2p/models.py` | Deployment-time split with purging, models, isotonic calibration, metrics |
| `src/p2p/policies.py` | Cost model, intervention policies, paired bootstrap over purchasing documents |
| `src/p2p/run.py` | Main analysis: policy comparison, cost grid, cost shapes, capacity, drift, governance |
| `src/p2p/robustness.py` | Alternative outcomes, horizon, features and seeds |
| `src/p2p/ensembles.py` | Seven-learner comparison |
| `src/p2p/costweight.py` | Cost-weighted training versus post-hoc cost-sensitive decisions |
| `src/p2p/history_ablation.py` | History-feature ablation (2^3 variants) and label-free shift check before the test fold |
| `src/p2p/sim_truncation.py` | Simulation with known true rates on a left-truncated extract (no BPIC data) |
| `src/p2p/outcome_types.py` | Correction types: horizon coverage, composition, savings by type, type-specific effectiveness |
| `src/p2p/static_attributes.py` | Static case attributes: inventory, logged change activities, consistency, ablation |
| `src/p2p/calibration_check.py` | Reliability with bootstrap bands, decisions flipped by calibration error, isotonic ties |
| `src/p2p/governance_frontier.py` | Efficient governance ordering versus the risk-floor curve |
| `src/p2p/review_extras.py` | Approval steps recorded in the log, processing time of corrected items, cost of an unnecessary check, and check precision, recall and value spread |
| `src/p2p/calibration_variants.py` | The main learner with four calibration maps (isotonic, uncalibrated, Platt scaling, smoothed isotonic) across the cost grid, and the expected-loss rule on the vendor's raw rate at the base case |
| `src/p2p/tuning.py` | Hyper-parameter search (LR, LightGBM, MLP), selection by calibration-fold cost, hyper-parameter table |
| `src/p2p/descriptives.py`, `figures.py` | Descriptive tables and figures |
| `tests/test_leakage.py` | Automated leakage test (features rebuilt from a truncated log must not change) |
| `results/` | Result files (CSV/JSON) behind every table and figure; `vendor_cluster/` holds the vendor-level bootstrap sensitivity run |

## Analyses beyond the main comparison

`run_all.sh` runs all of them.

1. **Transparent expected-loss rule.** `Rule: vendor expected loss` intervenes when
   rho_vendor * e * C_i > c, with rho_vendor the vendor's maturity-adjusted correction rate mapped to a
   probability by an isotonic fit on the calibration fold (the same calibration step the ML policies
   get). `Rule: vendor expected loss (raw rate)` uses the rate unchanged. The rule is added to the
   base-case tables (new column: difference vs the expected-loss rule), the cost grid, the
   cost-shape table, the capacity table (ranking by rate x cost) and the rolling-origin comparison.
2. **Drift-study timing.** The static model in the rolling-origin study is fitted and
   calibrated only on labels known at the first evaluation origin, because evaluation starts a
   month before the deployment time T.
3. **Rolling-origin rule comparison** (`results/drift_rules.csv`, `tables/tab_drift_rules.tex`):
   static ML policy against the best tuned rule and the expected-loss rule for every monthly
   window, in both cost regimes, with the window's period before or from September 2018.
4. **Reporting by theta = c/e** (`results/sensitivity_by_theta.csv`): one row per distinct ratio.
   Decisions, tuned thresholds and normalised savings depend on (c, e) only through c/e; the
   manifest records the largest saving difference within a ratio (`grid_theta_max_saving_spread`).
5. **Strict reference in the grid** (`ml_vs_strict`): the ML policy against whichever of the
   tuned rule and no intervention is cheaper on the test fold. No intervention was already a
   candidate when rule thresholds are tuned on the calibration fold (`tune_threshold`); this
   check also removes any rule that turns out worse than doing nothing on the test fold.
6. **History-feature ablation** (`history_ablation.py`; `results/history_ablation.csv`,
   `history_shift.csv`, `tables/tab_history_ablation.tex`). v2 changes three things relative to v1:
   the correction events counted, the rate denominator (maturity adjustment) and the activity
   window. All eight combinations are rebuilt (`BuildConfig(history="variant", history_parts=...)`;
   the v1 and v2 settings reproduce the original features exactly) and the base case is re-run for
   each. For every variant, KS statistics of the history features between the training and
   calibration folds show whether the drift is visible before the test fold is used.
7. **Truncation simulation** (`sim_truncation.py`; `results/sim_truncation_*.csv`,
   `tables/tab_sim_truncation.tex`, `figures/fig_sim_truncation.pdf`). A stationary process with
   known vendor risks, observed from a fixed start date; the study's own feature code is applied
   to it. Runs in seconds and needs no data: `PYTHONPATH=src python3 -m p2p.sim_truncation out`.
8. **Correction types** (`outcome_types.py`; `results/outcome_coverage.csv`, `outcome_composition.csv`,
   `saving_by_type.csv`, `type_effectiveness.csv` and three tables). Horizon coverage that is not
   conditional on the horizon (items with 270 days of observed follow-up), composition of the
   positives, each policy's prevented cost split by correction type, and scenarios in which a
   pre-check prevents receipt cancellations and payment blocks less well than price and quantity
   errors (e = 0.5, 0.25 or 0 for those types).

9. **Static attributes** (`static_attributes.py`): attribute inventory with an assumed header/item
   classification (`ATTRIBUTE_CLASS`, to be confirmed), the logged "Change ..." activities, the
   consistency of attributes within multi-day documents, and the base case and grid re-run without
   item-level attributes and without any categorical attribute.
10. **Calibration diagnostics** (`calibration_check.py`): reliability bins with bootstrap intervals,
    the share of decisions that would flip if the top bin (or every bin) were set to its observed
    test rate, and the isotonic tie structure (`figures/fig_reliability_ci.pdf`).
11. **Governance frontier** (`governance_frontier.py`): high-value items forced into review in order
    of expected exposure reduction per unit of expected extra cost, against the risk-floor order.
12. **Tuning and MLP** (`tuning.py`): time-ordered search inside the training fold, refit and
    calibration as in the main analysis, selection by cross-fitted calibration-fold cost, and a
    hyper-parameter table for all learners.
13. **Inference details**: `--B` sets the replicate count; `run_all.sh` passes one value (default
    2,000) to every module, so the same comparison has the same interval in every table. The
    manifest records fold date ranges, the number of test documents and vendors, and whether any
    document has several vendors (none in BPIC 2019, so vendor clustering nests document
    clustering). `results/prauc_diff.csv` tests PR-AUC differences directly. The vendor-level run
    is written to `out/vendor_cluster/`.
14. **Approval steps, processing time, unnecessary checks and error types** (`review_extras.py`): whether approval steps recorded in the
    log (purchase requisition, SRM approval, order release, approval changes) go with fewer corrections
    among comparable items; days from order to cleared invoice and non-correction events for corrected and
    uncorrected items; policies re-tuned when a check on an item that needs no correction costs an extra k;
    and check rate, precision, recall and check rate by order-value quintile at the base case.
15. **Calibration maps** (`calibration_variants.py`): the trained GBM-object model with four
    maps from score to probability, each fitted on the calibration fold, evaluated over the whole cost grid
    against the best rule, the expected-loss rule and the isotonic version (Table S3 of the paper); and the
    expected-loss rule on the vendor's raw rate against GBM-object and against the calibrated rule at the base case.

## Reproducing the results

The files in `results/` come from a full run on 18 December 2026 (`./run_all.sh <log> 90 2000`,
16 minutes on two CPU cores, versions in `requirements-lock.txt`). Point estimates do not depend on the
number of bootstrap replicates; intervals vary slightly with it. The main analysis alone takes about two minutes:

```bash
PYTHONPATH=src python3 -m p2p.run /path/to/BPI_Challenge_2019.xes out
```

The four files from `review_extras.py` (`approval_steps.csv`, `processing_time.json`,
`unnecessary_check_cost.csv`, `error_types.csv`) come from a run of 20 December 2026 with the same settings;
at k = 0 they reproduce the base-case results of the main analysis exactly.

The three files from `calibration_variants.py` (`calibration_variants_predictive.csv`,
`calibration_variants_grid.csv`, `raw_rate_rule_base_case.json`) come from a run of 22 December 2026 with the
same settings; the isotonic and uncalibrated rows reproduce the main analysis exactly.

Confidence intervals resample whole purchasing documents. Set `P2P_CLUSTER=vendor` or
`P2P_CLUSTER=none` to resample vendors or single items instead.

## Citation

If you use this code, please cite the paper (`CITATION.cff`; the reference will be updated on publication).

## Licence

The code is released under the MIT Licence (`LICENSE`). The BPI Challenge 2019 log is distributed by
4TU.ResearchData under CC BY 4.0 and is not part of this repository.

## Contact

Georgina Asuah, Department of Data Science and Engineering, Eötvös Loránd University, Budapest,
Hungary, asuahgeorgina@inf.elte.hu
