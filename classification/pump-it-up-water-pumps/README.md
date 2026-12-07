# Case Study: Pump it Up — Predicting Water Pump Condition in Tanzania

**Source:** Real — DrivenData practice competition [Pump it Up: Data Mining the Water Table](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/). Code: [Competitive-DataScience/DrivenData/Pump-It-Up](https://github.com/debanjanm/Competitive-DataScience/tree/main/DrivenData/Pump-It-Up), especially the [research notebooks](https://github.com/debanjanm/Competitive-DataScience/tree/main/DrivenData/Pump-It-Up/notebooks) (`00_data`, `v1`–`v7`, the `98_features` scorecard and the `99_comparison` summary).
**Problem type:** Classification (multiclass, tabular)

> This is a real project, and its main lesson is uncomfortable: seven versions of "improvements" were each judged against the previous version's number, and a single setting added in v2 quietly cost 3 points of accuracy for the next six versions. Every number below is local 5-fold CV on the same folds.

## 1. Problem Statement
Predict whether each water pump in Tanzania is `functional`, `functional needs repair` or `non functional`, from Taarifa / Ministry of Water records (location, funder, installer, extraction type, water quantity, payment scheme, and so on). The business goal is to target maintenance visits. The competition scores plain **classification accuracy**, which matters a lot here: accuracy rewards getting the two big classes right and barely notices the small one.

## 2. Data
- Train: 59,400 pumps × 40 features. Test: 14,850 pumps.
- Target shares: functional 54.3%, non functional 38.4%, **needs repair 7.3%**. Always predicting "functional" already scores 0.543.
- Mostly categorical, several with very high cardinality: `wpt_name` 37k levels, `subvillage` 19k, `installer` 2.1k, `funder` 1.9k.
- **Disguised missing values.** `construction_year`, `population` and `gps_height` are 0 in about 35% of rows, meaning "unknown". `longitude` is 0 for 1,812 pumps, and on exactly those rows `latitude` is `-2e-08`, not 0, so a `replace(0, nan)` step never catches it.
- **The raw files were mislabeled on disk.** `Test set values.csv` actually held the training labels and `Training set labels.csv` held the test features. A load-time shape/column guard now catches this immediately instead of failing later with a confusing `KeyError`.

## 3. Exploratory Data Analysis
- `quantity == dry` is about 97% non functional. One very strong single feature suggests simple tree models will do well and later gains will be small. That turned out to be exactly right.
- Missingness is informative: rows with missing `funder`/`installer` have a higher needs-repair share (12% vs 7%).
- Functional share varies a lot by region (Iringa 78%, Kigoma 48%), which motivated region-aware imputation and a spatial-cluster feature.
- Train and test have the same category shares to within 0.5 percentage points, so random stratified folds are a reasonable local proxy for the leaderboard.
- The EDA notebook ended with **eight written hypotheses (H1–H8)**, one per planned change, so every later version had something concrete to confirm or reject.

## 4. Preprocessing & Feature Engineering
The versions added, in order:

| Version | Change |
|---|---|
| v1 | Clean single-script baseline: frequency-encode categoricals, keep the top-15 features by mutual information, XGBoost |
| v2 | Native categorical XGBoost, region-median imputation, missingness flags, **balanced class weights** |
| v3 | `RandomizedSearchCV` hyperparameter search + early stopping |
| v4 | `geo_cluster`: KMeans on latitude/longitude |
| v5 | Normalise `funder`/`installer` text and collapse rare categories |
| v6 | Interactions: `quantity × waterpoint_type`, `payment × management`, population density ratio |
| v7 | XGBoost + LightGBM blend, averaged per fold |

Two of these are worth showing as code. The first is the guard against the disguised placeholder:

```python
# longitude uses 0 as "unknown"; latitude uses -2e-08 on the same rows
df["longitude"] = df["longitude"].replace(0, np.nan)
df.loc[df["latitude"] > -1e-4, "latitude"] = np.nan
```

The second is the change that, in hindsight, decided the whole project:

```python
from sklearn.utils.class_weight import compute_sample_weight

clf.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))  # added in v2
```

## 5. Modeling
XGBoost throughout (native categoricals from v2). The v3 search over 5-fold CV chose deep trees with a low learning rate:

```python
params = dict(max_depth=12, learning_rate=0.03, subsample=0.6,
              colsample_bytree=0.7, min_child_weight=5)
```

v7 added LightGBM and averaged class probabilities 50/50 with XGBoost in each fold. LightGBM reused XGBoost's searched parameters, mapped across, rather than getting its own search.

## 6. Validation Strategy
- Stratified 5-fold (`shuffle=True, random_state=42`), stratified because the needs-repair class is only 7%. The same folds are used for every experiment, so results can be compared **fold by fold**.
- Everything that learns from data (imputation medians, KMeans, rare-category maps) is **fit inside each fold**.
- Early stopping is done "honestly": on an inner holdout carved from the training fold, not on the validation fold. Stopping on the validation fold looked +0.002 better, which is a small leak.
- The `98_features` scorecard reports each change as a **paired, same-fold delta** against its reference row, with a paired t-statistic and a minimum effect size of 0.002 (about 120 pumps). A change is called "helps" or "hurts" only if it clears both bars. Otherwise it is noise.

## 7. Results

**As shipped vs the same stack without class weights** (from `99_comparison`):

| Version | As shipped | Same stack, no weights, honest early stopping | Gap |
|---|---|---|---|
| v1 | 0.8037 | 0.8090 (with the MI cut removed) | +0.005 |
| v2 | 0.7772 | 0.7979 | +0.021 |
| v3 | 0.7818 | 0.8106 | +0.029 |
| v4 | 0.7813 | 0.8111 | +0.030 |
| v5 | 0.7817 | 0.8115 | +0.030 |
| v6 | 0.7817 | 0.8108 | +0.029 |
| v7 | 0.7800 | 0.8081 | +0.028 |

Fold standard deviation is about 0.004 throughout.

**What actually moved accuracy** (29 changes tested, 5 cleared both bars):

| Change | Δ accuracy | Folds improved | Verdict |
|---|---|---|---|
| Remove the top-15 mutual-information cut (v1) | +0.0056 | 5/5 | helps |
| Searched params vs v2's hand-picked ones (v3) | +0.0131 | 5/5 | helps, but only ~+0.002 vs v1's untuned params |
| Balanced class weights (v2) | −0.0206 | 0/5 | **hurts** |
| Balanced class weights (v3) | −0.0306 | 0/5 | **hurts** |
| Drop `funder` + `installer` (v5) | −0.0021 | — | hurts: the columns carry a little signal |
| LightGBM at v7's parameter mapping vs XGBoost | −0.0105 | — | hurts: an artefact of `num_leaves=31` |

**All 15 engineered-feature changes were noise:** native categoricals, region imputation, missingness flags, `geo_cluster` at k = 10, 30 and 60, four text-cleaning settings and three interactions. None helped or hurt beyond fold noise. The latitude bug fix (1,812 rows) was also neutral.

**What to ship:** a single XGBoost with v3's searched parameters and **no class weights**. Expected CV ≈ 0.811, about +0.008 over v1. The blend adds cost and gives nothing back.

## 8. Error Analysis
- **The class weights did what they're designed to do, but for the wrong metric.** With balanced weights, recall on *needs repair* goes from 0.32 to 0.58. If the goal were macro-recall, or catching repairs, the weights would be correct. Under accuracy, every extra needs-repair prediction mostly converts right answers on the 54% and 38% classes into wrong ones.
- **Why six versions missed it.** Each write-up compared itself to the previous version, which already had the weights. Against that baseline every change looked flat or slightly positive. Only re-running each stack against a leak-free, same-fold v1 exposed the 3-point gap.
- **Why features didn't help.** Depth-12 boosted trees on 59k rows already find region and location effects, rare categories, and `quantity`-type interactions by themselves. `quantity × waterpoint_type` ranked **1st of 45 by gain importance** and still added nothing measurable. High importance means the model *uses* a feature, not that the model *needs* it.
- **Open question:** random folds may be optimistic because nearby pumps share traits. Neither the leaderboard check nor a spatially grouped CV has been run yet.

## 9. Patterns Used
- [[gradient-boosted-trees-baseline]] — the untuned v1 XGBoost was already within 0.008 of the best result
- [[stratified-k-fold]] — the 7% minority class needed stable shares in every fold
- [[fit-transforms-inside-each-fold]] — imputation, clustering and category maps fit per fold
- [[paired-same-fold-ablation]] — compare each change fold by fold against a fixed reference, with an effect-size floor
- [[class-weights-vs-the-scored-metric]] — balanced weights trade accuracy for minority recall; check which one is scored
- [[honest-early-stopping]] — stop on an inner holdout, not on the fold you report
- [[importance-is-not-contribution]] — a top-ranked feature can still add nothing when removed or added

## 10. Key Takeaway
Always compare against a fixed, leak-free baseline on the same folds, not against the previous version. One setting that conflicted with the metric (class weights under accuracy) outweighed every feature added over six versions. Separately, deep boosted trees on clean tabular data leave little room for hand-made features.
