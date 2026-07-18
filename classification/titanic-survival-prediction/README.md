# Case Study: Titanic Survival Prediction

**Source:** Illustrative (classic binary classification dataset)
**Problem type:** Classification

## 1. Problem Statement
Predict whether a passenger survived the Titanic sinking, given ticket class, demographics, and family relations recorded at boarding. The interesting part isn't the algorithm — it's that half the useful signal is buried in fields that look useless at first glance (`Name`, `Cabin`, `Ticket`).

## 2. Data
- ~891 training rows, 11 raw columns: `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`, target `Survived`.
- `Age`: 19.9% missing. `Cabin`: 77.1% missing. `Embarked`: 2 rows missing.
- Target imbalance is mild: 38.4% survived, 61.6% did not — doesn't need special imbalance handling, just stratification.

## 3. Exploratory Data Analysis
- Survival rate by sex: 74.2% for women, 18.9% for men — the single strongest univariate signal in the dataset.
- Survival rate by class: 63.0% (1st), 47.3% (2nd), 24.2% (3rd) — monotonic, consistent with "women and children first, upper deck first."
- `Fare` is right-skewed (a handful of tickets >$200 against a median of $14.45) and correlates with `Pclass` (r ≈ -0.55) — largely redundant with class once class is in the model, but the tail still separates survivors within 1st class.
- Missingness in `Age` is not random: disproportionately concentrated in 3rd class and among passengers traveling alone — a global median fill would systematically bias those rows.
- `Cabin` is too sparse to use as-is, but *whether it's recorded at all* is informative (recorded cabin correlates with 1st/2nd class and higher survival) — kept as a binary `HasCabin` flag instead of dropped outright.

## 4. Preprocessing & Feature Engineering
Title extraction from `Name` first, since it recovers signal for the `Age` imputation step that follows:

```python
df['Title'] = df['Name'].str.extract(r',\s*([^.]*)\.')
title_map = {
    'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
    **{t: 'Rare' for t in ['Lady', 'Countess', 'Capt', 'Col', 'Don',
                            'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']}
}
df['Title'] = df['Title'].replace(title_map)
```

Grouped-median imputation for `Age`, keyed on the group that actually predicts age (class + title, not class + sex — `Master` vs. `Mr` separates boys from men better than sex alone):

```python
df['Age'] = df.groupby(['Pclass', 'Title'])['Age'].transform(
    lambda s: s.fillna(s.median())
)
```

Family and cabin features:

```python
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
df['HasCabin'] = df['Cabin'].notna().astype(int)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'])
df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title'], drop_first=True)
```

## 5. Modeling
Baseline: logistic regression on the engineered features, `C=1.0`, `class_weight=None` (imbalance is mild enough not to need it).

Final: gradient-boosted trees (XGBoost), tuned via grid search on CV folds:

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
)
model.fit(X_train, y_train)
```
`max_depth=4` was chosen deliberately shallow — deeper trees (6-8) overfit on a ~900-row dataset, visible as a growing train/val accuracy gap during grid search.

## 6. Validation Strategy
Stratified 5-fold CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) to keep the ~38% survival ratio stable across folds — a plain K-fold occasionally produced folds with <30% positive rate and noisier fold-to-fold scores.

## 7. Results

| Model | CV Accuracy | CV F1 |
|---|---|---|
| Logistic regression (baseline) | 79.1% | 0.73 |
| XGBoost (tuned) | 83.2% | 0.78 |

## 8. Error Analysis
Remaining errors cluster in two groups: (1) 3rd-class men traveling with family, where the "women/children first" heuristic partially breaks down and the model has weaker signal to fall back on, and (2) 1st-class men who did not survive despite favorable features — a genuinely irreducible group given the available data (no info on cabin deck location relative to lifeboats). Adding `FamilySize` interaction terms with `Pclass` closed part of the first gap but not the second.

## 9. Patterns Used
- [[title-extraction-from-names]] — recovered signal from missing `Age`
- [[grouped-median-imputation]] — smarter fill than global median/mode
- [[family-size-aggregation]] — combined sparse count features into one signal
- [[stratified-k-fold]] — kept fold class balance stable
- [[gradient-boosted-trees-baseline]] — strong default over linear baseline

## 10. Key Takeaway
When a "useless" text field (`Name`) encodes structured signal (title → social status/age), extracting it beats dropping it — cheap feature engineering often outperforms model tuning on small tabular datasets. And missingness itself can be a feature (`HasCabin`), not just a problem to patch over.
