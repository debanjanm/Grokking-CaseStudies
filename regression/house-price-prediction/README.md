# Case Study: House Price Prediction

**Source:** Illustrative (classic tabular regression dataset)
**Problem type:** Regression

## 1. Problem Statement
Predict sale price of residential homes from ~80 features spanning size, quality ratings, location, and age. Eval metric is RMSE on log(price) — so the real objective is *relative* error (a $20k miss on a $100k home is worse than a $20k miss on a $500k home), which shapes several decisions below.

## 2. Data
- ~1,460 rows, ~80 features: numeric (`GrLivArea`, `LotArea`, `YearBuilt`...), ordinal-categorical (`ExterQual`: Po/Fa/TA/Gd/Ex), nominal-categorical (`Neighborhood`, `SaleType`...).
- Missingness is structural, not random: `PoolQC` 99.5% missing (most homes have no pool), `Alley` 93.8%, `Fence` 80.8%, `MiscFeature` 96.3%.
- `SalePrice` skewness ≈ 1.88 (heavy right tail); `GrLivArea`, `LotArea`, `TotalBsmtSF` similarly skewed.

## 3. Exploratory Data Analysis
- `OverallQual` (1-10 rating) has the single highest correlation with `SalePrice` (r ≈ 0.79) — stronger than square footage alone, confirming quality ratings carry real signal, not just noise.
- Two houses with `GrLivArea` > 4,500 sq ft sold far below the price trend line for their size — inspected and flagged as outliers (likely distressed sales) rather than genuine signal.
- Neighborhood matters a lot and non-linearly: median price ranges from ~$105k (cheapest neighborhood) to ~$335k (most expensive) — a categorical the model needs to see directly, not something summarizable by lot size or age.
- Basement, garage, and quality columns each have their own "no basement/garage" NA pattern that must be encoded consistently (`BsmtQual` NA and `GarageType` NA both mean "doesn't exist," not "unknown").

## 4. Preprocessing & Feature Engineering
NA-as-category for structural missingness, ordinal mapping for quality scales:

```python
none_cols = ['PoolQC', 'Alley', 'Fence', 'MiscFeature', 'FireplaceQu',
             'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2']
df[none_cols] = df[none_cols].fillna('None')

qual_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
for col in ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond',
            'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']:
    df[col] = df[col].map(qual_map)
```

Outlier removal (identified via `GrLivArea` vs. `SalePrice` scatter, not a blanket IQR rule):

```python
df = df[~((df['GrLivArea'] > 4500) & (df['SalePrice'] < 300000))]
```

Log-transform target and skewed numeric predictors:

```python
import numpy as np
df['SalePrice'] = np.log1p(df['SalePrice'])
skewed = df[numeric_cols].apply(lambda x: x.skew()).abs()
for col in skewed[skewed > 0.75].index:
    df[col] = np.log1p(df[col])
```

Consolidate redundant bathroom/porch columns and check multicollinearity:

```python
df['TotalBath'] = (df['FullBath'] + 0.5 * df['HalfBath']
                    + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath'])
df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch']
                       + df['3SsnPorch'] + df['ScreenPorch'])
# VIF check flagged GarageCars/GarageArea (VIF > 10) as redundant — dropped GarageArea
```

## 5. Modeling
Baseline: Lasso regression (`alpha` tuned via CV) on standardized features — interpretable, and a reasonable fit given the log-transform already linearized much of the skew.

Final: stacked ensemble — Lasso + Ridge + LightGBM, blended via a linear meta-model on out-of-fold predictions:

```python
from sklearn.linear_model import Lasso, Ridge
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression

base_models = {
    'lasso': Lasso(alpha=0.0005, random_state=42),
    'ridge': Ridge(alpha=10.0, random_state=42),
    'lgbm': LGBMRegressor(n_estimators=1200, learning_rate=0.01,
                           num_leaves=8, random_state=42),
}
oof_preds = build_oof_predictions(base_models, X_train, y_train, KFold(5))
meta_model = LinearRegression().fit(oof_preds, y_train)
```
`num_leaves=8` on LightGBM was intentionally conservative — a wider default (31) overfit the ~1,400-row training set, visible as CV RMSE improving while holdout RMSE got worse.

## 6. Validation Strategy
5-fold CV (plain KFold — no stratification needed for continuous targets), with out-of-fold predictions used both to score each base model and to train the stacking meta-model (avoids the meta-model overfitting to in-sample base predictions).

## 7. Results

| Model | CV RMSE (log scale) |
|---|---|
| Lasso (baseline) | 0.1187 |
| Ridge | 0.1179 |
| LightGBM | 0.1145 |
| Stacked ensemble | 0.1043 |

## 8. Error Analysis
Largest remaining residuals cluster in two places: very old homes (`YearBuilt` < 1920) where renovation history isn't captured by any column, and homes in small/rare neighborhoods with too few training examples for the model to learn a reliable neighborhood effect. The linear base models underpredict luxury homes (top 5% by price) since log-transform compresses the tail — LightGBM's tree splits handle that tail better, which is most of what the ensemble gains over Lasso alone.

## 9. Patterns Used
- [[na-as-category]] — structural missingness handled without losing signal
- [[log-transform-skewed-target]] — stabilized variance for linear models
- [[ordinal-encoding]] — preserved rank information one-hot would discard
- [[multicollinearity-pruning]] — removed redundant correlated features
- [[stacking-linear-plus-boosted]] — combined interpretable + high-capacity models

## 10. Key Takeaway
For tabular regression, feature encoding choices (ordinal vs. one-hot, NA vs. category) often move the metric more than model choice — get the representation right before reaching for a bigger model. And match the transform to the metric: RMSE-on-log-price meant the log-transform wasn't optional preprocessing, it was aligning the loss with what's actually being scored.
