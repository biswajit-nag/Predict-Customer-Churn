# Experiment tracking

Every model in this project — 72 runs across local CPU and Kaggle GPU kernels,
including the blends — is recorded in one plain, git-tracked ledger. This page
describes the design, the columns, and the guarantees it provides.

## Design

Two layers, written by `src/tracking.py::save_run`:

* **`experiments/runs.csv`** — one row per run, scalars only. It is the leaderboard
  and the index; `load_runs()` reads it sorted by OOF ROC-AUC.
* **`experiments/runs/{run_id}/`** — the run's provenance and outputs:

  | File | Contents |
  |---|---|
  | `params.json` | resolved model parameters (`get_params()`), or a blend's members and recipe, including explicit weights or coefficients where applicable |
  | `metrics.json` | per-fold scores and CV configuration, plus timings and features for model runs or member records for blends |
  | `notes.md` | a free-text description of what the run was and why |
  | `git_diff.patch` | uncommitted changes to tracked files at run time (`git diff HEAD`; new, untracked files are not captured) |
  | `environment.txt` | a snapshot of the repository's `uv.lock` at run time (see the note on Kaggle runs below) |
  | `feature_importance.csv` | per-fold-averaged gain and split importance (LightGBM runs) |
  | `oof_proba.npy`, `test_proba_mean.npy`, `test_proba_folds.npy` | out-of-fold predictions for every training row, and test predictions (not committed: about 1 GB in all) |

`run_id` is `{YYYYMMDD-HHMMSS}-{6 hex}`: sortable by time, unique without
coordination between machines.

**Why a CSV and a folder instead of MLflow or Weights & Biases?** The ledger had
to work identically on a laptop and inside short-lived Kaggle kernels, survive
being zipped and copied back, diff cleanly in git, and be analysable with one
`pd.read_csv`. A CSV plus files does all of that with no server, account or SDK.
What it gives up — a UI, concurrent writers, artifact deduplication — did not matter
for a single-author project of this size.

**What the record does not capture for Kaggle runs.** The 19 runs made on Kaggle
kernels (`kaggle_run`) used Kaggle's prebuilt image under Python 3.12, not the
locked environment, so their `environment.txt` describes the repository's lock file
rather than what ran. Their `python_version` and `platform` columns are correct, and
some runs name key library versions in their notes. The GPU runs are also not
bit-reproducible. The exact rebuild shown below is of a local run.

**Run, inspect, then save.** `run_cv_experiment` returns an inspectable result and
writes nothing; `save_experiment(result)` persists it (and optionally submits it to
Kaggle). A run is logged only when it is worth keeping, and an expensive GPU run
cannot be lost to a failure in the saving step.

## Columns

| Group | Columns | Meaning |
|---|---|---|
| Identity | `run_id`, `timestamp`, `tag`, `notes`, `status`, `parent_run_id` | what the run was; `parent_run_id` links refinements to the run they started from |
| Code provenance | `git_hash`, `git_dirty` | the commit the run used (see the history rewrite below); if dirty, `git_diff.patch` holds the difference |
| Data provenance | `data_version`, `data_hash` | the feature-set label and a truncated SHA-256 fingerprint of a reference training parquet (see [feature_engineering.md](feature_engineering.md) for older runs, Kaggle runs, subsamples and blends) |
| Environment | `python_version`, `platform`, `kaggle_run` | where it ran; `kaggle_run` marks on-platform runs |
| Model | `model_class`, `params_hash`, `n_features` | `params_hash` answers "have I already run these exact parameters?" (it does not cover the data or pseudo-labels) |
| Validation | `cv_type`, `n_splits`, `random_state`, `n_train`, `n_test`, `n_pseudo` | the CV splitter, data sizes, and the number of pseudo-labelled rows added to training folds |
| Primary metric | `metric`, `oof_roc_auc`, `fold_roc_auc_mean`, `fold_roc_auc_std` | ROC-AUC, the competition metric; the per-fold scores themselves are in `metrics.json` |
| Secondary metric | `oof_accuracy`, `fold_acc_mean`, `fold_acc_std` | accuracy at a 0.5 threshold, a diagnostic only |
| Held-out truth | `lb_public`, `lb_private` | Kaggle leaderboard scores, filled in after submission (68 of 72 runs) |
| Cost | `training_time_sec`, `artifact_dir` | total fit time (not meaningful for blends) and where the artifacts live |

The schema grew during the project. When a new column appears, `save_run` rewrites
the file as an outer join — older rows get an empty value — instead of appending a
misaligned row.

**Commit hashes and the history rewrite.** In September 2026 the repository history
was rewritten with `git filter-repo` to remove large binary files (prediction arrays,
fitted models, cached parquets), which changed every commit hash. The ledger keeps
the hashes exactly as they were recorded; [`commit_map.txt`](commit_map.txt) maps
each one to its commit in the current history.

## The shared-folds contract

Every full-length base or level-2 model run uses the same cross-validation split.
The two exploratory runs on 50,000-row subsamples are excluded. The splitter is
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` over the training data
in raw `train.csv` row order. Nothing in the pipeline reorders rows, so fold *k* is
the same set of customers for every model on every machine. The assignment is
committed as `experiments/cv_folds_seed42.csv.gz`.

That is what makes the OOF vectors of different models comparable and stackable:
every row's prediction comes from a model that did not train on that row, and a
meta-model can be cross-validated on the same folds. That evaluation is not nested —
the predictions a meta-model trains on come from base models that saw its validation
rows — so a stack's OOF score can be optimistic (`03_Blending.ipynb`, section 4).

**The alignment guard.** Kaggle kernels regenerate the data on-platform, so their
OOF vectors could in principle arrive in a different row order. Before any saved
OOF vector is reused, its ROC-AUC is recomputed against the local target and must
equal the logged `oof_roc_auc` to within 1e-9. It is a consistency check: it catches
realistic reorderings, though it cannot prove row identity.
`scripts/check_oof_alignment.py` runs it over every full-length run in the ledger;
`src/blending.py` and `src/stacking.py` enforce it on every load.

## Blends are runs too

A blend is logged like a model run, through its own path
(`src/blending.py::save_blend_run`): OOF and test vectors, per-fold AUC, members and
the combining recipe in `params.json`, and leaderboard scores after submission.
The stackers cross-validate their meta-models. Hill climbing and strength weighting
use all OOF labels to fit their weights, so their fold scores include weight fitting. A few columns
take blend conventions: `data_version = "blend_v1"`, `model_class` names the
combining scheme, and `n_features` is the number of members. Blends are excluded
when the blending pool is loaded, so a blend is never a member of another blend.

## What it made possible

* **Rebuilding a model from its record.** `02_Experiments.ipynb` rebuilds the best
  single model from its ledger row, its `params.json` and the feature code, and
  reproduces every one of its 594,194 OOF predictions exactly.
* **Measuring the validation itself.** Because 68 runs carry both an OOF score and a
  private-leaderboard score, the fidelity of the CV setup is a number — Spearman
  0.977, with a stable offset of 0.0013, and 0.905 among the 37 runs above 0.916 OOF
  (`04_Results.ipynb`).
* **Telling real differences from noise.** A single run's AUC varies by about 0.0009
  from fold to fold, mostly because some folds are harder than others. Since every
  full-length run stores its per-fold scores on the same folds, two runs can be compared fold by
  fold instead, which is far more sensitive; `04_Results.ipynb` checks which such
  differences held on the private leaderboard, and how large each leaderboard
  difference is against an estimate of its own sampling error.
* **An honest record of what failed.** Negative results stay in the ledger with the
  same provenance as the successes
  ([stacking_experiments.md](stacking_experiments.md)).
