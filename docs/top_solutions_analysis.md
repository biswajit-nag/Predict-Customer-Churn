# What the top solutions did differently

A retrospective, written after the competition closed, comparing this project with
the published write-ups of teams that finished near the top. The goal is to find out
what the write-ups say about this project's open hypotheses and what a second attempt
should change. The write-ups describe what the teams did; none reports an ablation of
a single idea, so they are evidence of what worked in combination, not proof that any
one ingredient helps.

## The gap

| | Private leaderboard ROC-AUC |
|---|---|
| 1st place | 0.91850 |
| 3rd place | 0.91845 |
| 21st place | 0.91834 |
| 49th place | 0.91825 |
| **This project, best blend** (submitted after the deadline, unranked) | **0.91582** |
| **This project, best single model** | **0.91558** |

The top of the leaderboard is extremely compressed: at least 49 teams scored within
0.00025 of the winner. This project finished **0.0027** below the winner on the
private leaderboard — more than its whole climb from a default LightGBM to the final
blend (+0.0022), and about ten times what blending added (+0.0002).

## What the write-ups report

Sources were read on 2026-09-22 from the competition's write-up and discussion
pages, and the 1st-place write-up on 2026-12-16. Numbers are quoted as the authors
state them. Each team's out-of-fold (OOF) scores use its own CV setup, limiting direct
comparisons. The winner's reported ensemble OOF is 0.00135 above its private
score, close to this project's median gap of 0.00133.

**1st place** ([write-up](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm))
* A four-level stack: feature-extraction models (nearest neighbours, a denoising
  autoencoder, target encoding); two levels of GBDTs and neural nets, each trained on
  5×5 nested out-of-fold predictions from the level below; and a logistic regression
  over levels 2 and 3. Final ensemble OOF 0.91985.
* The author reports selecting 150 models from 850 built, with 90 tree-based
  models and 60 neural networks. The code
  was written with LLM coding agents.
* Credits feature engineering as "the dominant driver of performance": mapping each
  charge to its nearest value in the original IBM data (used in nearly every model),
  extracting the decimal digits of the charges, nested target encoding, and churn
  priors from the original data. No ablation is reported.
* The final submissions were a Ridge and a logistic-regression stack, chosen over hill
  climbing because both scored better in CV.

**17th place** ([write-up](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/17th-place-solution))
* **Used the original IBM Telco dataset** — the source data used to generate the synthetic set — as a source of group statistics: "groupby(Contract)['tenure'].mean()
  and its siblings (std, min, max, median, Q10–Q90, IQR) computed from the IBM
  dataset".
* **Periodic features on the charges**: "For MonthlyCharges: periods of 10, 25, 50,
  100 (billing round numbers)."
* Generated 800+ features, but noted that "throwing all 800+ features into a single
  GBDT caused overfitting"; the pool was used as a "feature buffet" for different
  models.
* "138 models across 15+ architecture families", combined by greedy hill climbing:
  final OOF 0.91974; best single model 0.91903 OOF — itself a two-stage
  Ridge → XGBoost model ("Ridge→XGB (proven best single: 0.91903)").
* Pseudo-labelling at high thresholds gave a "marginal gain, not worth the complexity."

**21st place — "Final Blend Selection with Ridge and Nelder-Mead"**
([write-up](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/21st-place-solution-final-blend-selection-with-ri))
* "Around 50 to 70 single models in total"; the main twelve range from 0.913 to 0.919
  OOF. Several are named for **digit features** ("CAT DIGIT STRONGER", "XGB DIGIT").
* Submitted two blends as final candidates — a Ridge blend ("stable type") and a
  Nelder–Mead-weighted blend ("numerically strongest type") — rather than picking one
  by CV.
* Weak models earned places as "correction terms in the 'subtracting' direction", and
  a candidate was kept only if it improved the *blend*: "Do not adopt something just
  because the single-model CV improved slightly."

**3rd place — "An Ensemble of 100 OOFs"**
([write-up](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/3rd-place-solution-an-ensemble-of-100-oofs))
* About 100 OOF prediction sets: XGBoost variants, LightAutoML, field-aware
  factorisation machines, ResNet, RealMLP, DCN, TabTransformer, AutoGluon, CatBoost and
  others, including models from public notebooks.
* Hill climbing was tried; **a plain linear regression over the OOF predictions** was
  the best combiner on both public and private leaderboards.
* Folds were not consistent across all models, which the author believes widened the
  CV–leaderboard gap.

**Chris Deotte, "Bartz Starter — CV 0.916401"**
([discussion](https://www.kaggle.com/competitions/playground-series-s6e3/discussion/680976))
* Introduces BART (Bayesian additive regression trees) as a diverse ensemble member
  alongside XGBoost, logistic regression with target encoding, an MLP and a GNN.
* Points out that model families want different categorical encodings: "GBDT like TE
  categorical and LogReg likes OHE categorical and NN like Label encode to embedding
  categorical."

## What the write-ups suggest

| Open question in this project | What the write-ups say |
|---|---|
| Would the **original IBM Telco data** help? (Never tried here.) | **Probably.** The winner's most widely used features map each charge to its nearest original value, and the 17th-place team used the original data for group statistics; neither reports its effect on its own. It is the largest single idea this project did not try. |
| Does the synthetic generator leave **artefacts in the charge values** that a model can exploit? (Never tried here.) | **Probably.** Digit and "billing round number" features appear in the 1st-, 17th- and 21st-place solutions: the winner names digit extraction as one of its two most impactful techniques, and digit models are among the 21st-place team's strongest; again, no isolated effect is reported. |
| Was **~0.917 the ceiling** of the data? | **No ceiling was established.** This setup reached about 0.917 OOF; other teams reported around 0.919–0.920 under different CV setups (the winner's ensemble 0.91985), including a two-stage Ridge → XGBoost single model. How the remaining gap divides between inputs, model construction and ensembling is unknown. |
| Are **pseudo-labels** worth it on this data? | **Unresolved here.** The 17th-place team found pseudo-labelling at high thresholds a "marginal gain, not worth the complexity"; this project only tried it on top of stacked features, never on its own ([stacking_experiments.md](stacking_experiments.md), §4.3). |
| Is a **linear combiner** over OOF predictions the right final layer? | **It did well elsewhere too.** The winner's final layer was a logistic regression, chosen over hill climbing on CV; the 3rd-place team's plain linear regression beat hill climbing, and the 21st place used Ridge; the 17th place used hill climbing. Here the logistic stack finished 0.00006 ahead of hill climbing on both leaderboards. The private margin is about four estimated standard errors (`04_Results.ipynb`, section 7). |
| Can a **deeper stack** work? | **For the winner it did**, with each intermediate level trained on 5×5 nested out-of-fold predictions. This project's level-2 experiments used non-nested predictions ([stacking_experiments.md](stacking_experiments.md), §2) and added them to the base features. |
| How should the **final blend be chosen**? | Not by the OOF maximum alone. The 21st-place team submitted a stable and an aggressive candidate; this project pre-registered its candidates. Both guard against the same risk: picking the maximum of several near-equal OOF scores. |
| How many **base models**? | Far more than here: 50–150 (the winner selected 150 from 850) against this project's 11-model curated pool, many of them the same algorithm on different feature sets or encodings. |

## What a second attempt would change

1. **Bring in the original IBM Telco data** — as a source of per-category statistics
   and as additional training rows, checking with the existing adversarial-validation
   code whether it shifts the distribution.
2. **Test generator artefacts directly** — the decimal digits and round-number
   structure of `MonthlyCharges` and `TotalCharges`, and each charge's distance from
   its nearest value in the original data. (The gap between `TotalCharges` and
   `MonthlyCharges × tenure` was already tried, as `TotalDiscount`.) The depth probe
   suggests a GBDT already finds the smooth structure, so any remaining signal may
   lie in such discontinuities.
3. **Diversify by feature set and encoding, not just by algorithm.** This project's
   diversity came from different learners on nearly the same inputs; every pair
   ranked customers with Spearman ρ ≥ 0.96. The top teams trained the same strong
   learners on different feature views.
4. **Keep what worked here**: one frozen fold map for every model (the 3rd-place author
   believes inconsistent folds widened the CV–leaderboard gap), OOF scores checked
   against the leaderboard, and a linear, pre-registered final combiner.
