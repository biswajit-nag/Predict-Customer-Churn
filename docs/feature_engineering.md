# Feature engineering

How features are built, versioned and kept leakage-free, and what the feature
experiments found.

## Versioned feature sets

Every feature set has a label, its `data_version`, which is recorded on each run
in `experiments/runs.csv` and names the cached files the run trained on:

```
data/processed/train_df_{data_version}.parquet
data/processed/test_df_{data_version}.parquet
```

The code for the final feature set, `fe_v4_native`, lives in
[`src/features.py`](../src/features.py): a function registered in `FEATURE_SETS`,
which `build_features(data_version)` applies to return the train/test frames,
building and caching them on first use. It is the only version registered there.
The six earlier versions in the table below were built in notebooks before this
module existed. Their code can be traced through the repository history and the
Kaggle notebooks archived with some runs.

```python
from src.features import build_features

train_df, test_df = build_features("fe_v4_native")
```

**Cache safety.** A cache keyed only on the label can silently serve stale data:
edit the function, forget to change the label, and the old parquet is loaded as if
nothing had changed. `build_features` stores a hash of the feature function's source
code next to the parquets and rebuilds them when the hash no longer matches. The
label still changes whenever a change is meant to produce a new, separately logged
feature set — never reuse a label.

**Reproducing a past run's data.** Each ledger row carries `data_hash`, the first 12 hexadecimal characters of a
training parquet's SHA-256 digest. On 2026-06-26 the hashes for the 39 earlier
runs were recomputed from the local parquets. All 19 Kaggle runs also carry the
corresponding local hashes. These records cannot establish the exact file bytes
read on Kaggle. The two 50,000-row runs carry the full feature set's hash, and
blends carry the hash of `train_df.parquet`, the row-order reference for their
prediction arrays. It fingerprints the file's bytes,
which depend on the pandas and pyarrow versions that wrote them: the file cached when the
best model was trained still matches its recorded hash, while a fresh build under
the currently locked versions holds identical values but hashes differently. In the
recorded execution of `02_Experiments.ipynb`, a fresh rebuild from the raw CSVs
matched the cached training data value for value, and refitting under the newer
locked library versions reproduced the saved OOF predictions exactly.

## Stateless vs stateful features

The split decides *where* a transform may run.

**Stateless (row-wise)** — each row's output depends only on that row:
ratios, differences, logs, indicators, crosses of two categorical columns. These are
computed once on the full train and test frames, before any cross-validation split,
without leaking anything across folds. Every feature in `src/features.py` is of this
kind.

**Stateful** — anything fitted on data: target or frequency encoding, scaling,
imputation with learned values, binning with learned edges. Fitting these on the
full training set before the split leaks validation-fold statistics into training
and can inflate out-of-fold scores. They must be fitted inside the fold loop on the
training rows only. The clean way to do that is to make the transform part of the
model, so `run_cv_experiment` refits it per fold. This is the historical pipeline of
the target-encoded logistic-regression run (`lr-targetenc-crosses-native`), on the
`fe_v3_native` feature set:

```python
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

crosses = ["contract_x_payment", "contract_x_internet",
           "service_profile", "tenure_bin_x_contract"]   # fe_v3_native's four crosses
numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
           "TotalDiscount", "PriceRatio", "AverageMonthly"]
categorical = [c for c in X.columns if c not in crosses + numeric]  # the 15 raw string columns

model_factory = lambda params: make_pipeline(
    make_column_transformer(
        (TargetEncoder(target_type="binary",
                       cv=StratifiedKFold(5, shuffle=True, random_state=42)), crosses),
        (OneHotEncoder(handle_unknown="ignore"), categorical),
        (StandardScaler(), numeric)),
    LogisticRegression(**params))
```

`TargetEncoder` is fitted inside each training fold, and on those rows it encodes
with its own internal cross-fitting, so no row's encoding uses its own label.

**Categorical encoding is structural, not fitted.** `src/data.py` produces two
encodings of the raw data — one-hot columns for linear models, and native pandas
`category` columns that LightGBM, XGBoost and CatBoost consume directly. Both read
the levels off the frame they are given, with no fitted encoder. Every level of
every column occurs in both train and test, so encoding the two independently yields
identical schemas; a frame missing a level, such as a single row at serving time,
would need the training levels passed in explicitly.

## What the feature experiments found

Best run per feature set (OOF ROC-AUC over the shared 5-fold CV, and the private
leaderboard score):

| `data_version` | Features added to the 19 raw columns | Best OOF | Private LB |
|---|---|---|---|
| `fe_v0_native` | none (native categoricals) | 0.91629 (EBM) | 0.91485 |
| `fe_v0` | none (40 one-hot columns) | 0.91655 (XGBoost) | 0.91525 |
| `fe_v1` | `TotalDiscount` | 0.91656 (LightGBM) | 0.91525 |
| `fe_v2_native` | `TotalDiscount`, `PriceRatio`, `AverageMonthly` | 0.91651 (LightGBM) | 0.91528 |
| `fe_v3_native` | fe_v2 + four categorical crosses: `Contract × PaymentMethod`, `Contract × InternetService`, a combined service-subscription profile, `tenure band × Contract` | 0.91652 (CatBoost) | 0.91521 |
| `fe_nocross5_native` | fe_v3 without the two high-cardinality crosses | 0.91656 (XGBoost) | 0.91513 |
| **`fe_v4_native`** | **`AverageMonthly`, `Contract × PaymentMethod`, `Contract × InternetService`** | **0.91681** (LightGBM) | **0.91558** |

Where `AverageMonthly = TotalCharges / tenure` (what the customer has actually paid
per month), `TotalDiscount = TotalCharges − MonthlyCharges × tenure` and
`PriceRatio = MonthlyCharges / AverageMonthly`.

Three things to take from the table:

1. **The differences are small.** The best runs of all versions lie within about
   0.0005 OOF of each other. Feature engineering was not where this problem's score
   came from; the untuned baseline already reached 0.9150 (`01_EDA.ipynb`).
2. **But the small, targeted set consistently did best.** The table compares the best
   run of each version, which mixes engines and tuning runs. The cleaner test runs
   the same search design on each feature set: a 60-trial Optuna study with the same
   search space and sampler seed within each engine. Under it, `fe_v4_native` (three
   added features) beat every larger set it was compared with — `fe_v3_native`
   (seven) for LightGBM and CatBoost, `fe_nocross5_native` (five) for LightGBM and
   XGBoost — on
   every one of the five folds (mean paired gains of 0.0001–0.0003 OOF), and on the
   private leaderboard in every case, three of the four by more than twice the
   estimated standard error of the leaderboard difference (`04_Results.ipynb`, sections 3 and 7).
   Because every model is scored on the same folds, these paired differences are far
   steadier than the ~0.0009 fold-to-fold spread of a single score.

   Two limits. Each comparison is one tuned configuration per feature set, so it
   reflects the features and the outcome of the search together: for LightGBM on
   `fe_nocross5_native`, the comparison with the largest margin, the study returned
   its seeded starting point. Later refinement searches show mean paired OOF margins of up to +0.0005
   for `fe_v4`, which also got a bigger, narrower search than `fe_v3`. They cannot
   isolate the feature effect. The closest comparison for the two high-cardinality
   crosses is LightGBM on `fe_v3_native` against `fe_nocross5_native`. The run
   keeping them scored +0.00003 higher on mean paired OOF (three folds of five)
   and +0.00026 higher on the private leaderboard, against the weak comparator
   above. The two sets were tuned separately.
3. **This is consistent with the depth probe.** Under fixed settings, the max-depth
   probe in `01_EDA.ipynb` scores best with trees of depth 2–3, and deeper trees do
   not help. That suggests strong main effects plus a few low-order interactions, which a
   tuned GBDT largely finds on its own, and fits a small, targeted set — here,
   `Contract` with the payment and internet type — doing at least as well as larger
   ones.

## What was not tried

Two feature ideas used by top-ranked competitors were not explored here — using
the original IBM Telco dataset (which the synthetic data was generated from) as a
source of aggregate features, and features built from the digits of the charge
columns, which can carry artefacts of the synthetic generator. See
[top_solutions_analysis.md](top_solutions_analysis.md).
