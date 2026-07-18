# Case Study: Credit Card Fraud Detection

**Source:** Illustrative (classic highly-imbalanced binary classification dataset)
**Problem type:** Imbalanced-Data

## 1. Problem Statement
Flag fraudulent transactions among legitimate ones. Fraud is ~0.17% of transactions — the entire problem is shaped by that ratio: accuracy is meaningless (predicting "not fraud" always scores ~99.8%), and every downstream choice (metric, resampling, threshold) has to account for it explicitly.

## 2. Data
- ~285,000 transactions, 30 numeric features (`V1`-`V28` are PCA-anonymized, plus raw `Amount` and `Time`).
- 492 fraud cases total (0.173%).
- No missing values (already anonymized/cleaned upstream) — the difficulty here is entirely about class imbalance, not data quality.

## 3. Exploratory Data Analysis
- Fraudulent transactions have a noticeably different `Amount` distribution — median fraud amount is lower than median legitimate amount, but fraud also has its own long tail of high-value transactions, so `Amount` alone is a weak-to-moderate signal, not a clean separator.
- A handful of the PCA components (`V14`, `V17`, `V12`, `V10`) show strong class separation on univariate distribution plots — unsurprising since the anonymized PCA was presumably built with fraud-relevant structure in the original features, but confirms the model has real signal to work with, not just noise.
- Plotting fraud counts over `Time` shows no obvious pattern (fraud isn't concentrated in a particular time window in this data) — ruled out any time-of-day feature engineering that might otherwise have seemed promising.
- Simulated a random 5-fold split without stratification: one fold had only 61 fraud cases vs. another with 108 — nearly 2x variance in a class that already has almost no examples, which would make fold-to-fold metric comparisons unreliable. This is what motivated stratified folds rather than being assumed upfront.

## 4. Preprocessing & Feature Engineering
Scale `Amount` and `Time` (the two non-PCA features) to match the already-standardized `V1`-`V28`:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[['Amount_scaled', 'Time_scaled']] = scaler.fit_transform(df[['Amount', 'Time']])
df = df.drop(columns=['Amount', 'Time'])
```

Three imbalance-handling strategies were implemented and compared rather than assumed — this comparison is the core of the case study:

```python
# (a) class-weighted loss — no data modification
model_weighted = XGBClassifier(scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]))

# (b) SMOTE oversampling — fit only on the training fold, never on validation
from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

# (c) random undersampling of the majority class
from imblearn.under_sampling import RandomUnderSampler
X_res, y_res = RandomUnderSampler(random_state=42).fit_resample(X_train, y_train)
```

## 5. Modeling
All three strategies trained the same base model (XGBoost, `max_depth=5`, `n_estimators=400`, `learning_rate=0.05`) so the comparison isolates the effect of the imbalance strategy, not confounded by different model choices:

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    max_depth=5, n_estimators=400, learning_rate=0.05,
    eval_metric='aucpr',
)
```

## 6. Validation Strategy
Stratified 5-fold CV (`StratifiedKFold`), scored on PR-AUC rather than ROC-AUC — with a positive rate this low, ROC-AUC stays deceptively high even for weak models (the false-positive rate denominator is dominated by the huge negative class), while PR-AUC is sensitive to exactly the precision/recall tradeoff that matters operationally.

Resampling (SMOTE/undersampling) was applied *after* the fold split, fit on the training portion only — applying it before splitting was tried once during setup and produced an obviously-too-good PR-AUC (~0.95), traced back to synthetic/duplicated near-neighbors of validation points leaking into the training set.

## 7. Results

| Strategy | PR-AUC | Recall @ 90% Precision |
|---|---|---|
| Class-weighted loss | 0.87 | 80% |
| SMOTE oversampling | 0.81 | 71% |
| Random undersampling | 0.76 | 65% |

Threshold tuning on the winning (class-weighted) model, sweeping the decision cutoff on validation folds to find the operating point matching a target precision the fraud-review team could actually act on (90%, chosen because their review capacity caps false-positive volume):

```python
precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_proba)
target_idx = np.argmin(np.abs(precisions - 0.90))
chosen_threshold = thresholds[target_idx]  # ≈ 0.83, not the default 0.5
```

## 8. Error Analysis
SMOTE underperformed class weighting specifically because the anonymized `V1`-`V28` space isn't Euclidean-meaningful in an intuitive sense (it's a PCA projection) — SMOTE's linear interpolation between minority neighbors generates synthetic points that don't correspond to realistic transactions, adding noise rather than signal. Undersampling did worse still because throwing away ~99.6% of majority-class examples discarded genuine variation the model needed to distinguish "unusual but legitimate" from "fraudulent." Missed fraud cases under the final model cluster around low-amount transactions that resemble routine small purchases — the hardest category almost by definition, since that's exactly what fraudsters testing a stolen card number would do first.

## 9. Patterns Used
- [[pr-auc-over-accuracy]] — matched the metric to the actual cost of errors
- [[stratified-k-fold]] — guaranteed minority class presence in every fold
- [[class-weighted-loss]] — outperformed synthetic resampling on this data
- [[decision-threshold-tuning]] — default 0.5 cutoff is arbitrary, not optimal
- [[resampling-on-train-fold-only]] — avoided leaking synthetic/duplicated minority samples into validation

## 10. Key Takeaway
For severe imbalance, the metric and the resampling strategy matter more than the model architecture — and "more synthetic data" (SMOTE) isn't automatically better than just reweighting the loss, especially in anonymized/PCA feature spaces where interpolation between points isn't meaningful. Try multiple strategies and compare on the same model rather than picking one by reputation.
