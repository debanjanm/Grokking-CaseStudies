# Case Study: PaySim — Mobile-Money Fraud Detection

**Source:** Real — Kaggle dataset [Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1) (PaySim; Lopez-Rojas et al., 2016). Code: [Competitive-DataScience/Kaggle/Financial-Fraud-Detection](https://github.com/debanjanm/Competitive-DataScience/tree/main/Kaggle/Financial-Fraud-Detection): 7 versions following a staged learning plan (`PLAN.md`).
**Problem type:** Imbalanced-Data (binary classification, 0.13% positives)

> Companion to the illustrative [Credit Card Fraud Detection](../credit-card-fraud-detection/README.md) case study. That one compares resampling strategies on clean PCA features. This one is a real end-to-end run, and its biggest lessons are about features: a leaky feature that makes the problem look easy, and a fraud pattern that anomaly detection can't see.

## 1. Problem Statement
Flag fraudulent transactions in a simulated mobile-money service. Fraudsters take over an account, drain it with a `TRANSFER` to an account they control, then `CASH_OUT`. There is no official leaderboard metric. Because fraud is 0.13% of rows, the project uses **PR-AUC** (average precision) and **F1 on the fraud class**, never accuracy.

## 2. Data
- 6,362,620 transactions over 744 hourly steps (30 days), about 471 MB.
- Columns: `step`, `type` (5 types), `amount`, origin and destination IDs, origin and destination balances before and after, `isFlaggedFraud` (a rule: a single transfer over 200,000), and the target `isFraud`.
- **Leakage warning from the dataset author:** fraudulent transactions are cancelled, so the four balance columns show the *after-cancellation* state, not what was visible at transaction time. They "must not be used" as features.
- `nameOrig` is almost unique (6.35M distinct values in 6.36M rows), so a per-origin history feature is impossible. `nameDest` repeats up to 113 times.

## 3. Exploratory Data Analysis
- Fraud rate **0.1291%**. Fraud appears **only** in `TRANSFER` (4,097 of 533k) and `CASH_OUT` (4,116 of 2.24M), and never in `CASH_IN`, `DEBIT` or `PAYMENT`. This matches the documented fraud scenario.
- `isFlaggedFraud` fired on zero validation rows. As a detector it does nothing.
- `amount` is heavily right-skewed. A log transform helps linear models.
- Graph "role overlap" features (is a destination account later an origin of a cash-out?) looked plausible on paper. In v6, EDA showed near-zero separation before any model was trained, which killed the idea cheaply.

## 4. Preprocessing & Feature Engineering
Base features (v1): `step`, one-hot `type`, `amount`, `isMerchantDest` (destination ID starts with `M`). The balance columns and raw IDs were excluded.

v3 added **safe** engineered features. Anything learned from data is fit on the training split only:

```python
df["hour"] = df["step"] % 24
df["day"] = df["step"] // 24
df["amount_log"] = np.log1p(df["amount"])
df["highAmountFlag"] = (df["amount"] > 200_000).astype(int)

dest_counts = train["nameDest"].value_counts()          # train split only
df["destTxnCount"] = df["nameDest"].map(dest_counts).fillna(0)
```

v3 also ran a **deliberate leakage demonstration**. It added the balance-consistency errors that the author warned against, kept them clearly separate, and never adopted them:

```python
# DO NOT USE: built from post-cancellation balances
df["errorBalanceOrig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
```

## 5. Modeling
Each stage changed one thing, so its effect could be isolated:

| Stage | Held fixed | Changed |
|---|---|---|
| v1 | — | Naive baselines → Logistic Regression (`class_weight="balanced"`) |
| v2 | v1 model and features | Imbalance technique: threshold tuning vs undersampling vs SMOTE |
| v3 | v1 model | Features: safe set, then the leakage demo |
| v4 | v3 safe features | Model class: Random Forest, XGBoost, LightGBM |
| v5 | v3 safe features | Unsupervised: Isolation Forest, One-Class SVM, autoencoder (trained on legitimate rows only) |
| v6 | — | MLP + graph features |
| v7 | v4 XGBoost | SHAP explanations |

The winner was untuned XGBoost on the v3 safe features, scored at an F1-tuned threshold. The threshold is about 0.996, not 0.5.

## 6. Validation Strategy
- Stratified 80/20 split on `isFraud` (seed 42). That leaves 1,643 fraud cases in validation, enough for stable PR-AUC on this scale.
- Every model is reported at the default 0.5 threshold **and** at its F1-optimal threshold.
- Resampling is applied to the training split only.
- **Comparison traps that came up:** One-Class SVM can't train on millions of rows, so it was scored on a 6,643-row subsample that was 24.7% fraud. PR-AUC's random baseline equals the prevalence, so its 0.73 is **not comparable** to numbers measured at 0.13%.
- Known shortcut: the threshold was tuned on the same validation set it is reported on. That is acceptable for learning, but a production pipeline would use a separate split.

## 7. Results

| Version | Technique | PR-AUC | Note |
|---|---|---|---|
| v1 | Majority class / `isFlaggedFraud` | — | 99.87% accuracy, 0 recall: the accuracy trap |
| v1 | Logistic Regression, balanced | 0.0207 | ROC-AUC 0.92 vs PR-AUC 0.02 |
| v2 | + threshold tuning (0.991) | 0.0207 | F1 0.010 → 0.071 (7×), no retraining |
| v2 | Undersampling / SMOTE | 0.0204 / 0.0188 | barely moved |
| v3 | + safe features | 0.0359 | +74% relative: features move the ceiling |
| v3 | + leakage demo | *0.5695* | 16× jump from two features: a red flag, not a win |
| v4 | Random Forest | 0.4041 | |
| v4 | **XGBoost** | **0.6091** | F1 0.619 at tuned threshold; 824 of 1,643 fraud caught with 196 false positives |
| v4 | LightGBM | 0.6022 | close second |
| v5 | Isolation Forest | 0.0488 | weak |
| v5 | One-Class SVM | *0.73* | inflated: evaluated at 24.7% prevalence |
| v5 | Autoencoder | 0.0015 | ROC-AUC 0.42, worse than random |
| v6 | MLP + graph features | 0.4598 | below XGBoost |

Overall: from 0.021 to 0.609 PR-AUC, about 30×. Features moved the ceiling once and model class moved it again. Neither alone got there.

## 8. Error Analysis
- **Resampling can't fix a feature wall.** With four weak features, SMOTE generated 10M synthetic rows and lowered PR-AUC slightly. Undersampling kept only 13k of 5M rows. Neither changed what the model could separate.
- **Why anomaly detection failed.** This fraud is a *behavioral sequence* (take over, drain, cash out), not a point that sits far from normal transactions. Legitimate traffic spans all five types, so it is *more* varied than fraud. The autoencoder ended up reconstructing the narrow fraud pattern *better* than legitimate rows, which inverted its scores.
- **SHAP on the XGBoost winner (v7).** `type` dominates: `PAYMENT` and `CASH_IN` are near-proof of legitimate. Next come `amount`, `step` and `destTxnCount`. One false negative is instructive: a real fraud sent to a destination with a long transaction history scored 0.71, below the threshold, because `destTxnCount` pushed it toward legitimate. Laundering through busy accounts beats that feature.
- **False positives** are large ordinary `TRANSFER`s, which these features can't tell apart from fraud.
- **Engineering lesson.** On macOS, `RandomForestClassifier(n_jobs>1)` spawned workers that re-imported module-level `xgboost` and `lightgbm` and crashed with a segfault from duplicate OpenMP runtimes. The fix was lazy imports plus an explicit shutdown of the joblib pool.
- **Not done:** hyperparameter tuning of XGBoost; point-in-time `destTxnCount` (the current version counts the whole month, including future transactions); per-account sequence features; a full GNN.

## 9. Patterns Used
- [[pr-auc-over-accuracy]] — 99.87% accuracy for a model that catches nothing
- [[decision-threshold-tuning]] — 7× F1 with no retraining; the right threshold was about 0.99
- [[class-weighted-loss]] — required to get Logistic Regression off the majority-class solution
- [[resampling-on-train-fold-only]] — and here, resampling barely helped anyway
- [[too-good-to-be-true-is-leakage]] — a 16× jump from two features means leakage until proven otherwise
- [[one-change-per-version]] — each stage isolated one variable against a fixed reference
- [[gradient-boosted-trees-baseline]] — trees gave 17× PR-AUC over the linear model on identical features
- [[compare-pr-auc-at-equal-prevalence]] — PR-AUC numbers are only comparable at the same positive rate
- [[shap-for-individual-errors]] — explain specific misses, not just global importance

## 10. Key Takeaway
Under heavy imbalance, fix the metric first, then the threshold, then the features, then the model, in that order. Resampling is rarely the bottleneck. A feature that suddenly makes a hard problem easy is almost always leakage. Before reaching for anomaly detection, ask whether the fraud is an unusual *point* or an unusual *sequence*: these methods only see the first kind.
