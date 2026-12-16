# Stacking, pseudo-labels & per-fold encoding — an experimental post-mortem

**Written:** 2026-06-27, updated with the final leaderboard results; revised
2026-10-15 (the validation blind spot of the per-fold encoding, §4.4) and 2026-11-16
(§4.1–4.3: the explanations checked against the prediction arrays and the run
scripts) ·
**Competition:** Kaggle Playground S6E3 (ROC-AUC) ·
**Question:** can a GBDT trained on the base features plus the diverse models'
predictions, and/or pseudo-labelled test rows, beat the best single model?

**Answer: no.** Across the ten variants submitted — collapsed vs per-fold OOF
columns, no / 5% / 100% pseudo-labels, conservative vs aggressive tuning — **none
beat the `fe_v4_native` base** on the private leaderboard (**0.91543** for the base
model of the time); four later repairs (§4.6) have no leaderboard score. The diverse signal
is real, and a stack over the predictions alone harvests it: the **linear stack** in
[03_Blending.ipynb](../03_Blending.ipynb) reached OOF 0.91719 / private 0.91582, and
a shallow LightGBM stack 0.91570 private. The negative result applies to the ten
submitted feature-augmentation variants; it does not rule out tree meta-learners or
repaired feature-augmentation schemes. The value of the exercise is in the observed
failure patterns, in what the runs can and cannot say about their causes, and in a
validation blind spot (§4.4).

---

## 1. The baseline to beat

The best single models, all on `fe_v4_native` (the 19 raw features with the string
columns as native categoricals, + `AverageMonthly` + 2 contract crosses), fully tuned
(60-trial Optuna, full data):

| model | OOF ROC-AUC | private LB |
|---|---|---|
| **lgbm-catreg-fe-min3** | 0.916685 | **0.91543** |
| catboost-gpu-fe-min3 | 0.916485 | 0.91537 |
| xgb-coupled-fe-min3 | 0.916650 | 0.91529 |

OOF↔private-LB Spearman across the 39 runs scored before these experiments was
**0.953** (0.977 over all 68 scored runs by the end of the project), and the
OOF-to-LB gap is stable (interquartile range 0.0012–0.0014 over all scored runs), so
a gap well outside that range below is worth explaining.

The 6 base models stacked in (the best full-length run per mechanism outside boosted
trees, chosen to add diversity; their OOF predictions have a Spearman ρ of
0.979–0.992 with the base LightGBM's):

| column key | model | mechanism | OOF |
|---|---|---|---|
| tabpfn | TabPFN (subfold-bag3) | in-context (TFM) | 0.9142 |
| tabicl | TabICL (subfold-bag3) | in-context (TFM) | 0.9142 |
| realmlp | RealMLP | deep net | 0.9140 |
| tabm | TabM | deep net | 0.9137 |
| rf | RandomForest | bagged trees | 0.9147 |
| lr | LogReg + target-enc | linear | 0.9101 |

---

## 2. The two data versions

- **`fe_v5_stack`** — `fe_v4_native` + 6 *collapsed* OOF columns (one per model).
  Train rows get the model's OOF prediction; test rows get the mean of its five
  fold-models' predictions, `test_proba_mean`.
  (`src/stacking.py::build_stacked_dataset`)
- **`fe_v6_perfold`** — `fe_v4_native` + 30 *per-fold* columns (6 models × 5
  folds). Train: `{model}_f{k}` holds the held-out OOF for fold-k rows only, **NaN
  for the other 4/5**. Test: each `{model}_f{k}` holds that fold-model's test
  prediction (**all 5 filled**). (`src/stacking.py::build_perfold_dataset`)

Pseudo-labels (when used): test rows appended to **each fold's training set only**,
so OOF is still computed on real rows, full-length
(`run_cv_experiment(..., X_pseudo=, y_pseudo=)`). The labels come from a rank-mean
blend of ten runs' test predictions — the three base GBDTs above, EBM and the six
stacked models — rescaled to [0, 1]:
- **"5%"** keeps the rows whose blend value is below 0.05 or above 0.95: 23,805
  rows, 9.3% of the test set, of which 51% are labelled churners;
- **"100%"** keeps every test row, with the hard label `blend > 0.5`, which marks
  49.8% of them as churners.

In every variant the hyperparameters were tuned on the real rows only; the
pseudo-labelled rows enter at the final 5-fold fit.

The level-2 cross-validation is not nested. A stacked value on a training row comes
from a base model trained on the other four folds, which include the rows the
level-2 model is later validated on, and the pseudo-labels come from fold-models that
between them saw every training row. Any optimism this adds favours the stacked
variants, so it does not weaken the negative result.

---

## 3. Results — every variant (gap = OOF − private LB)

| variant | data | n_pseudo | OOF | private LB | gap |
|---|---|---|---|---|---|
| **base** lgbm-catreg | fe_v4 | 0 | 0.91668 | **0.91543** | 0.00125 |
| stack + 5% pseudo (lgbm) | fe_v5 | 23 805 | 0.91569 | 0.91429 | 0.00140 |
| stack + 5% pseudo (xgb) | fe_v5 | 23 805 | 0.91575 | 0.91443 | 0.00132 |
| stack + 5% pseudo (cat) | fe_v5 | 23 805 | 0.91524 | 0.91376 | 0.00148 |
| stack + 100% pseudo (lgbm, aggr) | fe_v5 | 254 655 | 0.91480 | 0.91433 | 0.00047 |
| stack + 100% pseudo (xgb, aggr) | fe_v5 | 254 655 | 0.91500 | 0.91436 | 0.00064 |
| stack + 100% pseudo (cat, aggr) | fe_v5 | 254 655 | 0.91499 | 0.91388 | 0.00111 |
| **per-fold**, no pseudo (lgbm, aggr) | fe_v6 | 0 | 0.91578 | 0.91389 | 0.00189 |
| **per-fold**, no pseudo (xgb, aggr) | fe_v6 | 0 | **0.91599** | 0.91344 | **0.00255** |
| per-fold + 100% pseudo (lgbm, aggr) | fe_v6 | 254 655 | **0.79924** | 0.85668 | −0.05744 |
| per-fold + 100% pseudo (xgb, aggr) | fe_v6 | 254 655 | 0.84885 | 0.85909 | −0.01024 |

None of these submitted variants clears 0.91543; the per-fold pseudo-label variants
perform especially poorly.

---

## 4. What the runs show, and what they leave open

### 4.1 The collapsed variants were already behind in cross-validation
The six collapsed-stack runs score 0.9148–0.9158 OOF against 0.9167 for the base.
Their OOF→LB gaps are no wider than usual: 0.0013–0.0015 for the 5% runs, which is
ordinary, and 0.0005–0.0011 for the 100% runs. Whatever cost them 0.001–0.002 was
visible to cross-validation; it is not a failure that appears only at test time.

The cause was not isolated. Relative to the base, every collapsed run changed three
things at once:
- **the features** — six added columns from models that are individually weaker
  than the base GBDT (0.910–0.9147) and highly rank-correlated with it, so little
  new signal was on offer;
- **the search** — 40 trials (20 for CatBoost) on a 100–150k-row subsample with a
  regularisation-biased space for the 5% runs, 60 unconstrained trials on the full
  data for the 100% runs, against the base's own 60-trial full-data study;
- **the pseudo-labelled rows** (§4.3).

No run adds the columns alone, so whether the columns hurt, the search under-fitted
or the pseudo-labels did the damage cannot be read off these runs. The larger search
did not recover the deficit: the 100% runs score lower on OOF (0.9148–0.9150) than
the 5% runs (0.9152–0.9158), though the pseudo-labelling changed with it.

### 4.2 A train/test *value* mismatch in the collapsed columns: hypothesised, then measured, and small
The explanation first offered here was that a collapsed column is distributed
differently on training and test rows: a training row carries one fold-model's OOF
prediction, a test row the mean of five fold-models, supposedly smoother. A tree
splits on exact thresholds, so such a shift would hurt it more than a linear stacker,
which uses each meta-feature through one monotone coefficient.

Measured on the prediction arrays (2026-11-16), the premise does not hold:
- **Averaging the five fold-models changes little.** They agree closely on the test
  set (pairwise correlation ≥ 0.997 for each of the six models), so the mean is no
  smoother than one of them: the standard deviation of TabPFN's test predictions is
  0.2794 for a single fold-model and 0.2793 for the mean, and for all six models the
  two differ by at most 0.0003.
- **The stacked columns shift no more than anything else.** The
  Kolmogorov–Smirnov distance between a stacked model's OOF values and its test
  values is 0.008–0.017. The base LightGBM's own predictions give 0.009, and the
  raw features up to 0.018 (`01_EDA.ipynb`). This is the small difference between
  the training and test customers, not an effect of the encoding.

The scores agree. A mismatch that hurt only at test time would widen the OOF→LB
gap, and the collapsed 5% runs' gaps are ordinary (§4.1). That a linear stacker is
less exposed to a shift in its inputs than a tree remains a sound general argument;
these runs do not demonstrate it.

### 4.3 Pseudo-labels were never tested on their own
Every collapsed run used pseudo-labels, so their effect there cannot be separated
from the stacked columns and the search (§4.1). The one controlled comparison is in
the per-fold runs (§4.5), where they were destructive for a reason specific to that
encoding.

Both labelling rules also distorted the base rate. `blend > 0.5` on a rank-mean
blend labels the top half of the test rows by rank positive, so the 100% variant
adds 254,655 rows of which 49.8% are "churners", against a true rate of 22.5%; the
5% variant's 23,805 rows are 51% positive. With the training base rate pulled up,
OOF *accuracy* at a 0.5 threshold fell from 0.86 to 0.81–0.82 on the collapsed 100%
runs (0.70–0.77 in the per-fold runs of §4.5). The skew is a flaw of the labelling
rule, not a property of pseudo-labelling: a threshold at the 77.5th percentile would
have kept the base rate.

So the negative result is for pseudo-labelling as run here: on top of the stacked
features, with rules that over-label churners. Whether a better-run version on the
base model alone would help is untested.

### 4.4 Per-fold encoding introduces a *missingness*-pattern mismatch
The per-fold encoding was designed against the mismatch hypothesised in §4.2: each
`{model}_f{k}` is the *same fitted model's out-of-sample output* on both its train
rows (the held-out fold) and all test rows. Since that mismatch turned out to be
negligible, the encoding had little to fix, **and it creates a new asymmetry:**
train rows have **1/5** per-fold columns filled (4/5 NaN), test rows have **5/5**
filled. Within one fold's training set, a split on `tabpfn_f2` is learned from the
quarter of the rows where it is present (the rest routed to the NaN default); at
test *every* row takes the real-value branch — a routing regime the tree never
trained on.

The tell is in the gaps: the per-fold runs have the **two widest positive OOF→LB
gaps of the 68 scored runs** (LGBM
0.00189, XGB **0.00255**) — the XGB run posts the **highest OOF of any submitted
stacked variant (0.91599)** yet **among the lowest LB (0.91344)**. OOF and LB have
decoupled, and the cross-validation itself explains why OOF cannot see it. For the
variants without pseudo-labelled rows, holding out fold *k* leaves every `_f{k}`
column entirely missing during training. Those are the validation rows' only
populated per-fold columns, so their varying values cannot be learned; other columns
can still shape the fitted trees and their missing-value routing. OOF therefore
cannot assess how the model responds to the populated per-fold columns it meets at
test time.

### 4.5 Per-fold + 100% pseudo → degenerate shortcut + base-rate poison → collapse
This is the one controlled comparison in the programme: the per-fold runs with and
without pseudo-labels share their hyperparameters exactly, so the collapse (OOF
0.9158 → **0.80** for LightGBM, 0.9160 → **0.85** for XGBoost; LB ~0.857) is due
to the added rows. The account of *why* is an interpretation that fits the scores;
nothing logged at training time tests it.
1. Each appended pseudo (test) row carries all 30 per-fold columns, and its label
   comes from a blend that includes the six stacked models: it agrees with
   `rank-mean(the row's own 30 columns) > 0.5` on 99.1% of test rows. The label is
   nearly a function of **the row's own features**, a **shortcut** a tree can fit
   on the pseudo rows, which are about a third of each fold's training set.
2. That shortcut needs the columns *filled* — but real train/OOF rows are **1/5
   filled** (4/5 NaN). A model that leans on the shortcut does badly on real OOF
   rows, which is what an OOF of 0.80 looks like.
3. The distorted base rate (§4.3) on top.

On this reading the missingness asymmetry was not fixed but **inverted**: now OOF
(1/5-filled, shortcut unavailable) is *pessimistic* relative to test (5/5-filled,
shortcut partly available), and both the OOF and the leaderboard scores are wrecked.

**Corollary:** the clean form of the "show the model the all-5-filled pattern"
hypothesis is **untestable with pseudo-labels** — you can't add unlabeled test
rows to supervised GBDT training, and any label you attach is the confound that
builds the shortcut. The label-free way to harden a tree against the pattern would
be **training-time masking/dropout of the per-fold columns**, not pseudo-labels.

### 4.6 Postscript: the label-free repairs (2026-06-30)
Both repairs were implemented in `src/stacking.py::PerFoldMaskingClassifier` and run
on the aggressive per-fold GBDTs:

| repair | LightGBM OOF | XGBoost OOF |
|---|---|---|
| none (per-fold, aggressive) | 0.91578 | 0.91599 |
| mask-bagging (predict on 5 masked views — view *k* keeps only the fold-*k* columns — and average; applied to OOF and test rows alike) | 0.91578 | 0.91599 |
| train-time dropout (hide each filled per-fold value with probability 0.5 while fitting) | 0.91603 | 0.91633 |

Mask-bagging left OOF unchanged to six decimals while changing the test predictions
by a mean absolute 0.0205 (LightGBM) and 0.0279 (XGBoost). For validation fold *k*,
the only populated per-fold columns were entirely missing during fitting, so the
fitted trees cannot use them; masking those columns therefore leaves OOF unchanged
(§4.4). Train-time dropout lifts OOF by
0.0003 but still leaves both models below the 0.91668 base. Neither repair has a
leaderboard score, so its effect on private-leaderboard performance remains unknown;
unchanged OOF does not establish that mask-bagging failed.

---

## 5. Takeaways

1. **No submitted variant beat the `fe_v4` single model** (LB 0.91543) on the private
   leaderboard.
2. **For the final layer, a stack over the predictions alone did better, a linear
   one best.** The logistic stack in `03_Blending.ipynb` clears the base on both OOF
   (0.91719) and the private leaderboard (0.91582); a shallow LightGBM stack over the
   same predictions also beat it (0.91570 private) while trailing the logistic one.
   The negative result here applies to the ten submitted feature-augmentation
   variants; it does not rule out tree meta-learners or repaired feature-augmentation
   schemes.
3. **The collapsed variants' deficit was visible in cross-validation, and its cause
   was not isolated** (§4.1). The value-mismatch explanation first offered for it
   does not survive measurement (§4.2). A clean test would add the stacked columns
   alone, under the base model's own search.
4. **Pseudo-labelling was not tested on its own**, and both labelling rules
   over-labelled churners (§4.3). Combined with the per-fold encoding it was
   destructive (§4.5) — the one controlled comparison here.
5. **OOF can mislead when meta-features are populated differently on training and
   test rows**, and per-fold columns can be invisible to it altogether (§4.4).
   Confirm level-2 work on held-out data — the per-fold runs had the highest OOF of
   the submitted variants and were among the worst on the leaderboard.
6. For this feature set and model pool the plateau was ~0.917; the added level-2
   complexity bought no lift. It is not a ceiling for the dataset — the
   competition's top private scores were ~0.9185, reached with additional
   information such as the original IBM Telco data (see
   [top_solutions_analysis.md](top_solutions_analysis.md)).

---

## 6. Reproducibility

| run group | script | data_version |
|---|---|---|
| collapsed stack + 5% pseudo | `scripts/archive/run_stacked_experiments.py` | fe_v5_stack |
| collapsed stack + 100% pseudo (aggressive) | `scripts/archive/run_stacked_aggressive.py` | fe_v5_stack |
| per-fold, no pseudo (aggressive) | `scripts/archive/run_perfold_aggressive.py` | fe_v6_perfold |
| per-fold + 100% pseudo (aggressive) | `scripts/archive/run_perfold_pseudo_aggressive.py` | fe_v6_perfold |
| per-fold masking repairs (§4.6) | `scripts/archive/run_perfold_masking.py` | fe_v6_perfold |

Builders: `src/stacking.py::build_stacked_dataset` / `build_perfold_dataset`.
Every run is in `experiments/runs.csv` with OOF, `lb_public`/`lb_private`, and
`n_pseudo`; OOF row-alignment is asserted before any OOF vector is reused.
