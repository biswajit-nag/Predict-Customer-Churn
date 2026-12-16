# Predicting customer churn

[![CI](https://github.com/biswajit-nag/Predict-Customer-Churn/actions/workflows/ci.yml/badge.svg)](https://github.com/biswajit-nag/Predict-Customer-Churn/actions/workflows/ci.yml)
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
- logs each one to a git-tracked ledger with its code, data and parameter provenance;
  and
- tests the whole process against held-out truth: the competition's private
  leaderboard, a hidden test set scored by Kaggle.

**Result:** the best submission, a blend of 11 models, scored **0.91582** ROC-AUC on
the private leaderboard, and the best single model, a tuned LightGBM, **0.91558**. On
retrospective cross-validation predictions, the 20% of customers each model ranks
riskiest contain 63.8% of all churners for the LightGBM and 63.9% for the blend,
against 62.2% for a logistic-regression baseline. At that illustrative budget the
blend and the LightGBM are nearly identical, which supports deploying the simpler
LightGBM.

For context, the winning team scored 0.91850, and at least 49 teams scored 0.91825 or
better, about 0.0024 above this project's best. All submissions here were made after
the competition closed, so they have no official rank;
[what the top teams did differently](docs/top_solutions_analysis.md) is analysed in
the docs.

## Results

The main steps, each a run from the ledger. OOF (out-of-fold) ROC-AUC comes from 5-fold
cross-validation, where every training row is predicted by a model that never saw it
(for the blend, see the caveat under Approach); the private leaderboard is the hidden
test set.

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

<p align="center"><img src="reports/figures/capture_curve.png" width="560" alt="Share of all churners reached when contacting the customers each model ranks riskiest, for the logistic-regression baseline, the best LightGBM and the 11-model blend, with a random-selection reference"></p>

## Highlights

**1. Cross-validation that measurably predicts held-out performance.** Every
full-length run uses the same frozen 5-fold split, and 68 runs were also scored on the
private leaderboard. OOF scores rank the runs almost exactly as the private
leaderboard does (Spearman ρ = 0.977), with a stable offset of 0.0013. The ranking is
reliable for coarse differences and weaker among near-equal runs: over the 37 runs
above 0.916 OOF, ρ is 0.905 (point 3). The largest departures from the pattern are
level-2 stacks: GBDTs trained on the base features plus other models' predictions
(point 4).

<p align="center"><img src="reports/figures/oof_vs_private.png" width="560" alt="OOF ROC-AUC against private leaderboard ROC-AUC for 68 runs"></p>

**2. Telling real differences from noise.** One model's AUC varies by 0.0009 from fold
to fold, but mostly because some folds are harder than others, for every model alike.
Compared fold by fold, two runs differ far more consistently. In 17 comparisons chosen
by rule, after the fact — each step of the results table, the same search design on
different feature sets, engine against engine, blend against blend — 14 had the same
winner on all five folds, and 12 of those held on the private leaderboard, including
every step of the results table and the choice of feature set. The leaderboard is a
sample too. Using OOF predictions and assuming an 80% private share gives estimated
standard errors of 0.00001–0.0001 for 16 comparisons and 0.00021 for the comparison
with the logistic baseline. Eleven of the 12 gains exceed twice their estimated
standard error. The three comparisons with mixed folds were near-ties, such as the best LightGBM
against the best XGBoost and EBM. ([04_Results](04_Results.ipynb), sections 3 and 7)

**3. OOF scores could not pick between near-equal blends.** The two comparisons that
failed are both about choosing a blend. Six blend recipes were fixed before any blend
was submitted and applied in two rounds, the second on a larger pool of models. In
both rounds the highest-OOF blend beat the curated logistic stack on every fold, by
about 0.0001, yet finished behind it on the private leaderboard: by 0.00018 in the
second round, about six estimated standard errors, and by 0.00004 in the first, which
is inconclusive. The curated stack — a moderately regularised logistic regression
over one model per engine, designated in advance as a robust default — was first on
both leaderboards in both rounds; another default, the rank mean, finished last. Two
explanations are plausible, neither tested: the favourite was the largest of several
near-equal OOF estimates, which tends to be biased upwards; and its recipe was chosen
on 37 level-1 runs, but by the two rounds its pool (47 runs, then 54) included the
level-2 stacks, whose OOF scores track the leaderboard poorly.
([03_Blending](03_Blending.ipynb))

**4. A documented negative result.** Ten submitted variants added other models' OOF
predictions to the base features of a GBDT, eight of them also training on
pseudo-labelled test rows; none beat the single-model baseline on the private
leaderboard. [The write-up](docs/stacking_experiments.md) separates what the runs
show from what they leave open:
- with one stacked column per model, the variants were already 0.001–0.002 behind
  in cross-validation, and their OOF-to-leaderboard gaps were no wider than usual.
  They changed the features, the tuning and the pseudo-labels together, so the cause
  was not isolated;
- the per-fold encoding fills its columns differently on training rows (one in five)
  and test rows (all five), and the two runs that used it without pseudo-labels had
  the widest positive OOF-to-leaderboard gaps in the ledger. Their out-of-fold
  scores could not have warned of it: each validation fold's populated stacked
  columns are entirely missing during training, so the score cannot assess how the
  model responds to them at test time.

A stack over the predictions alone behaved better: a logistic stack is the final
layer, and a shallow LightGBM stack also beat the single model (0.91570 private) while
trailing the logistic one. The negative result applies to the ten feature-augmentation
variants, not to tree meta-learners in general. Pseudo-labelling was never tested on
its own: it was only tried on top of the stacked features, and the rule that labelled
every test row marked half of them as churners, against 22.5% in the training data.

**5. Reproducible from the record.** `02_Experiments` rebuilds the best single model
from its committed record and feature code under newer versions of LightGBM, pandas
and pyarrow, reproducing all 594,194 logged OOF predictions exactly. A committed
digest of those predictions lets a fresh clone check this without the original
arrays.

## Approach

- **EDA** ([01_EDA](01_EDA.ipynb)) — the data is clean, with no duplicates even on
  the features alone. The strongest predictors of churn are contract type, tenure,
  internet service and payment method. A max-depth probe suggests mostly main effects
  plus low-order interactions: CV AUC is highest for trees of depth 2–3 and falls for
  deeper ones. Adversarial validation
  (AUC 0.511) finds only weak train/test separation with the classifiers tested.
- **Validation** — `StratifiedKFold(5, shuffle=True, random_state=42)` over raw row
  order, committed as [a fold map](experiments/cv_folds_seed42.csv.gz). Each row is a
  different customer and there is no time column, so a stratified split is the right
  choice rather than a grouped or time-based one. Before any saved OOF vector is
  reused, its AUC is recomputed and must match the ledger to 1e-9, a consistency
  check that catches realistic row reorderings, such as those from runs made on
  Kaggle.
- **Features** ([docs](docs/feature_engineering.md)) — stateless (row-wise)
  features are computed before the split; anything fitted, such as target encoding,
  lives inside the model pipeline and is refitted per fold. Consistent with the
  depth probe, a small, targeted set — one ratio and two `Contract` crosses — beat
  the larger engineered sets it was compared with on every fold, under the same
  search design, for LightGBM, XGBoost and CatBoost.
- **Models** — LightGBM, XGBoost, CatBoost, EBM, random forest, extra trees,
  logistic regression, RealMLP, TabM, TabPFN and TabICL. The GPU models ran on
  Kaggle kernels that clone this repository. Hyperparameter refinement used 3-fold
  Optuna searches with early stopping (for the boosted trees) and per-fold pruning; up
  to three top trials were then compared on the shared 5-fold CV. Search and
  selection reuse the same data (not nested), so the chosen run's OOF score may be
  optimistic; the private leaderboard provides a held-out check. No class rebalancing was used. The metric depends only on the ranking, and
  with 22.5% positives the models have plenty of churners to learn from.
- **Blending** ([03_Blending](03_Blending.ipynb)) — one model per engine, then
  weighted means, hill climbing, and logistic / LightGBM stacks. The stacks'
  meta-models are cross-validated on the same folds, but the pipeline as a whole is
  not nested, and hill-climbing and strength weights are fitted on all OOF rows, so
  these OOF scores can be optimistic. Equal-weight averaging scored *below* the best
  single model; the stacks and hill climbing beat it by +0.0003 to +0.0004 OOF.
- **Error analysis** ([04_Results](04_Results.ipynb)) — the 623 churners (0.5%) in
  the bottom 30% of the 11 models' consensus risk look like the most loyal
  customers: long tenure, long contracts, low bills. More than half are in the
  bottom 30% for every one of the models.
- **Stack** — Python 3.14, pandas, scikit-learn, LightGBM, XGBoost, CatBoost,
  InterpretML (EBM), Optuna, SHAP; pytabkit, TabPFN and TabICL on Kaggle GPUs; uv,
  pytest, ruff and GitHub Actions.

## Experiment tracking

Every run writes one row to [`experiments/runs.csv`](experiments/runs.csv) and a
folder under `experiments/runs/{run_id}/` with:
- the resolved parameters and per-fold metrics;
- notes on what the run was;
- the git diff of uncommitted changes to tracked files and a snapshot of the
  repository's lock file (Kaggle runs used Kaggle's own image, so the snapshot
  does not describe their actual environment);
- OOF and test predictions.

The row records the git commit, a data fingerprint, a parameter hash and the
Kaggle public/private scores. Blends are logged as runs too. It is plain CSV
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
04_Results.ipynb         leaderboard, paired comparisons, CV-vs-LB fidelity, error
                         analysis, churner capture, leaderboard noise
src/
  data.py                raw CSVs -> one-hot or native-categorical frames (cached)
  features.py            the final feature set, cached under a code-hash key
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

Requires [uv](https://docs.astral.sh/uv/) and the Kaggle CLI with an API token for an
account that has accepted the competition rules ([setup](docs/reference/kaggle_setup.md)).

```bash
uv sync --group dev                   # add --extra tfm for TabPFN / TabICL / TabM / RealMLP
uv run python data/fetch_data.py      # competition CSVs -> data/
uv run pytest                         # invariants, including the fold map vs StratifiedKFold
uv run --with jupyterlab jupyter lab  # then run 01 -> 04 from the repository root
```

`01_EDA` needs only the competition data, and sections 1–4 of `04_Results` only the
committed ledger. `02_Experiments` retrains the best model from the competition data
and its committed record, and checks the rebuilt predictions against a committed
digest of the logged ones; only its optional element-wise comparison needs that run's
OOF array. The prediction arrays of the 72 runs (about 1 GB) are not committed, so
`03_Blending` and sections 5–7 of `04_Results` show their saved outputs but need the
arrays to re-run. With the arrays present, `uv run python
scripts/check_oof_alignment.py` verifies all 70 full-length OOF vectors against the
local data.

## Limitations and next steps

- **The data is synthetic.** Churn here has no time dimension, costs or labelling
  delay, so the project optimises ranking (AUC) only. A deployed model would need
  calibrated probabilities and a decision threshold set from the cost of a retention
  offer against the value of a saved customer.
- **The best model is a blend that cannot be served.** Seven of its eleven members
  were trained on Kaggle, four of them on GPUs that are not bit-reproducible, and no
  fitted models were kept. The single LightGBM, 0.0002 behind on the private
  leaderboard, nearly identical in churner capture and rebuildable exactly from its
  record, is the model to deploy.
- **One split, one training run.** Every comparison uses the same 5-fold split and
  one training run per model. Fold-by-fold comparisons control for fold difficulty,
  and the leaderboard standard errors estimate the effect of which customers are in
  the test set, but neither covers seed-to-seed variance, which was not measured;
  repeated cross-validation with several seeds would show how much each difference
  moves with the seed and the split.
- **New inputs are the next experiment to run.** The strongest runs from the four
  boosted-tree engines fall within 0.0002 OOF AUC of each other, and the 11-model
  blend gains only 0.00024 on the private leaderboard over the best single model;
  these results favour testing new inputs before further blend tuning. The top teams,
  the winner included, used the original IBM Telco data and features that exploit
  artefacts of the synthetic generator, and the winner credits feature engineering
  most. Their write-ups report no ablations, so how much each contributed is unknown;
  both are untested here
  ([analysis](docs/top_solutions_analysis.md)).
