# Predicting customer churn

![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Binary churn prediction on Kaggle's
[Playground Series S6E3](https://www.kaggle.com/competitions/playground-series-s6e3):
594,194 synthetic telecom customers with 19 features (demographics, subscribed
services, contract and billing), 22.5% of whom churn, scored on **ROC-AUC**. A churn
model is typically used to rank customers so that a limited retention budget reaches
those most likely to leave, and ROC-AUC measures the quality of that ranking.

The project is built around one question: *which differences between models are
real, and which are noise?* It
- runs 72 experiments through a single leakage-aware cross-validation setup;
- logs each one to a git-tracked ledger with enough provenance to rebuild it; and
- tests the whole process against held-out truth: the competition's private
  leaderboard, a hidden test set scored by Kaggle.

**Result:** the best submission, a blend of 11 models, scored **0.91582** ROC-AUC on
the private leaderboard, and the best single model, a tuned LightGBM, **0.91558**. The
winning team scored 0.91850, and at least 49 teams scored 0.91825 or better, about
0.0024 above this project's best. All submissions were made after the competition
closed, so they have no official rank.
[What the top teams did differently](docs/top_solutions_analysis.md) is analysed in
the docs.

## Results

The main steps, each a run from the ledger. OOF (out-of-fold) ROC-AUC comes from 5-fold
cross-validation, where every training row is predicted by a model that never saw it;
the private leaderboard is the hidden test set.

| Step | Model | OOF ROC-AUC | Private LB |
|---|---|---|---|
| Baseline | Logistic regression, one-hot features | 0.90794 | 0.90685 |
| Default GBDT | LightGBM, library defaults | 0.91513 | 0.91366 |
| + tuning | LightGBM, Optuna-tuned | 0.91644 | 0.91520 |
| + features, re-tuned | LightGBM on native categoricals + 3 engineered features (**best single model**) | **0.91681** | **0.91558** |
| + ensembling | Logistic stack of 11 models (**best overall**) | **0.91719** | **0.91582** |
| Other families | Deep tabular net (RealMLP) | 0.91399 | 0.91248 |
| | Tabular foundation model (TabPFN, bagged over subsamples) | 0.91425 | 0.91269 |

A default LightGBM gets most of the way: it is within about 0.002 of the final blend
on both measures. After it, tuning bought the most (+0.0015 on the private
leaderboard), then the engineered features with a second round of tuning (+0.0004),
then ensembling (+0.0002). Each of these steps improved the score on all five
cross-validation folds and held on the private leaderboard (highlight 2). The neural
nets and foundation models were competitive but never beat a tuned gradient-boosted
tree on this data; the foundation models were limited to 50,000-row subsamples of the
training data.

## Highlights

**1. Cross-validation that measurably predicts held-out performance.** Every model
uses the same frozen 5-fold split, and 68 runs were also scored on the private
leaderboard. OOF scores rank the runs almost exactly as the private leaderboard does
(Spearman ρ = 0.977), with a stable offset of 0.0013. The runs that break the pattern
are the level-2 stacks, models trained on other models' predictions (point 4).

<p align="center"><img src="reports/figures/oof_vs_private.png" width="560" alt="OOF ROC-AUC against private leaderboard ROC-AUC for 68 runs"></p>

**2. Telling real differences from noise.** One model's AUC varies by 0.0009 from fold
to fold, but mostly because some folds are harder than others, for every model alike.
Compared fold by fold, two runs differ far more consistently. In a fixed set of 17
comparisons, 14 had the same winner on all five folds, and 12 of those held on the
private leaderboard, including every step of the results table and the choice of
feature set. The other three were near-ties with mixed folds, such as the best
LightGBM against the best XGBoost and EBM. ([04_Results](04_Results.ipynb), section 3)

**3. OOF scores could not pick between near-equal blends.** The two comparisons that
failed are both about choosing a blend. Six blend recipes were fixed before any blend
was submitted. In both rounds of blending, the highest-OOF blend beat the curated
logistic stack on every fold, by about 0.0001, yet finished behind it on the private
leaderboard. The curated stack — a moderately regularised logistic regression over one
model per engine, designated in advance as a robust default — was first on both
leaderboards in both rounds; another default, the rank mean, finished last. Two
explanations are plausible, neither tested: the favourite was the largest of several
near-equal OOF estimates, which is biased upwards, and its 54-run pool included the
level-2 stacks, whose OOF scores track the leaderboard poorly.
([03_Blending](03_Blending.ipynb))

**4. A documented negative result.** Feeding other models' OOF predictions to a
second-level GBDT never beat the base model, in 14 variants.
[The write-up](docs/stacking_experiments.md) traces the failures to two mechanisms:
- the stacked features are distributed differently on test rows than on training
  rows, and trees split on their exact values;
- the per-fold encoding meant to fix that leaves four in five stacked values missing
  on training rows but none on test rows.

A linear stacker is much less sensitive to the first, which is why it is the final
layer. Pseudo-labelling, tried alongside, added nothing, though it was only tried on
top of the stacked features, and its most aggressive variant used a labelling rule
that marked half the test rows as churners, against a true rate of 22.5%.

**5. Reproducible from the record.** `02_Experiments` rebuilds the best single model
from its ledger row alone. Its training data hashes to the recorded fingerprint, and
all 594,194 OOF predictions match the logged ones exactly.

## Approach

- **EDA** ([01_EDA](01_EDA.ipynb)) — the data is clean, with no duplicates even on
  the features alone. Churn is driven by contract type, tenure, internet service and
  payment method. A max-depth probe shows the target is main effects plus low-order
  interactions: CV AUC peaks at depth-3 trees. Adversarial validation (AUC 0.511)
  shows train and test come from the same distribution.
- **Validation** — `StratifiedKFold(5, shuffle=True, random_state=42)` over raw row
  order, committed as [a fold map](experiments/cv_folds_seed42.csv.gz). Each row is a
  different customer and there is no time column, so a stratified split is the right
  choice rather than a grouped or time-based one. Before any saved OOF vector is
  reused, its AUC is recomputed and must match the ledger to 1e-9; this catches row
  reordering from runs made on Kaggle.
- **Features** ([docs](docs/feature_engineering.md)) — stateless (row-wise)
  features are computed before the split; anything fitted, such as target encoding,
  lives inside the model pipeline and is refitted per fold. Consistent with the
  depth probe, a small, targeted set — one ratio and two `Contract` crosses — beat
  larger sets of crosses on every fold when the same search was run on each, for
  LightGBM, XGBoost and CatBoost.
- **Models** — LightGBM, XGBoost, CatBoost, EBM, random forest, extra trees,
  logistic regression, RealMLP, TabM, TabPFN and TabICL. The GPU models ran on
  Kaggle kernels that clone this repository. Hyperparameters come from Optuna
  studies with early stopping and per-fold pruning, with the final pick made on the
  outer CV. No resampling or class weights were used: the metric depends only on
  the ranking, and with 22.5% positives the models have plenty of churners to learn
  from.
- **Blending** ([03_Blending](03_Blending.ipynb)) — one model per engine, then
  weighted means, hill climbing, and logistic / LightGBM stacks, all cross-validated
  on the same folds. Equal-weight averaging scored *below* the best single model;
  every learned combiner beat it by +0.0003 to +0.0004 OOF.
- **Error analysis** ([04_Results](04_Results.ipynb)) — the few churners that all 11
  models rank as low-risk (0.5% of churners) look like the most loyal customers: long
  tenure, long contracts, low bills.
- **Stack** — Python 3.14, pandas, scikit-learn, LightGBM, XGBoost, CatBoost,
  InterpretML (EBM), Optuna, SHAP; pytabkit, TabPFN and TabICL on Kaggle GPUs; uv,
  pytest, ruff and GitHub Actions.

<p align="center"><img src="reports/figures/error_analysis.png" width="820" alt="Profile of churners missed by the ensemble"></p>

## Experiment tracking

Every run writes one row to [`experiments/runs.csv`](experiments/runs.csv) and a
folder under `experiments/runs/{run_id}/` with:
- the resolved parameters and per-fold metrics;
- notes on what the run was;
- the uncommitted git diff and a lock-file snapshot;
- OOF and test predictions.

The row records the git commit, a hash of the exact training data, a parameter hash
and the Kaggle public/private scores. Blends are logged as runs too. It is plain CSV
plus files, chosen over MLflow so that it works unchanged inside short-lived Kaggle
kernels and diffs in git. [Design and schema](docs/experiment_tracking.md).

The repository history was rewritten once, to remove large binary files;
[`docs/commit_map.txt`](docs/commit_map.txt) translates the commit hashes recorded in
the ledger to the current ones.

## Repository

```
01_EDA.ipynb             exploratory analysis, depth probe, adversarial validation
02_Experiments.ipynb     the tracking system; rebuilds the best model from its record
03_Blending.ipynb        model diversity, combiners, the pre-registration result
04_Results.ipynb         leaderboard, paired comparisons, CV-vs-LB fidelity, error analysis
src/
  data.py                raw CSVs -> one-hot or native-categorical frames (cached)
  features.py            versioned feature sets with a code-hash cache key
  cv.py                  run_cv_experiment / save_experiment
  tracking.py            the ledger: save_run, load_runs, provenance helpers
  tuning.py              Optuna refinement: early stopping, pruning, outer-CV selection
  blending.py            aligned OOF loading, combiners, blends as ledger runs
  stacking.py            level-2 feature builders (the negative result)
  kaggle_io.py           submissions and leaderboard backfill via the Kaggle CLI
scripts/                 fold map, OOF alignment check, blend logging, LB backfill
  archive/               one-off drivers for the level-2 experiments
experiments/             runs.csv, the fold map, per-run records
docs/                    tracking design, feature engineering, stacking post-mortem,
                         top-solution comparison, Kaggle how-tos
tests/                   pytest suite for the invariants above
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle account that has accepted the
competition rules ([setup](docs/reference/kaggle_setup.md)).

```bash
uv sync --group dev                   # add --extra tfm for TabPFN / TabICL / TabM / RealMLP
uv run python data/fetch_data.py      # competition CSVs -> data/
uv run pytest                         # invariants, including the fold map vs StratifiedKFold
uv run --with jupyterlab jupyter lab  # then run 01 -> 04 from the repository root
```

`01_EDA` and `02_Experiments` need only the competition data, and sections 1–4 of
`04_Results` only the committed ledger. The OOF and test prediction arrays of the 72
runs (about 1 GB) are not committed, so `03_Blending` and section 5 of `04_Results`
show their saved outputs but need those arrays to re-run. With the arrays present,
`python scripts/check_oof_alignment.py` verifies all of them against the local data.

## Limitations and next steps

- **The data is synthetic.** Churn here has no time dimension, costs or labelling
  delay, so the project optimises ranking (AUC) only. A deployed model would need
  calibrated probabilities and a decision threshold set from the cost of a retention
  offer against the value of a saved customer.
- **The best model is a blend that cannot be served.** Seven of its eleven members
  were trained on Kaggle, four of them on GPUs that are not bit-reproducible, and no
  fitted models were kept. The single LightGBM, 0.0002 behind on the private
  leaderboard and rebuildable exactly from its record, is the model to deploy;
  distilling the blend into it is the natural next step.
- **One split, one seed.** Every comparison uses the same 5-fold split and
  single-seed models. Fold-by-fold comparisons control for fold difficulty but not for
  seed-to-seed variance, which was not measured; repeated cross-validation with
  several seeds would put a proper error bar on each difference.
- **The remaining gap is mostly in the inputs.** The top teams used the original IBM
  Telco data and features that exploit artefacts of the synthetic generator. Both
  are untested here and are the first things to try
  ([analysis](docs/top_solutions_analysis.md)).
