# Case Study: Retail Demand Forecasting

**Source:** Illustrative (classic multi-store/multi-item forecasting dataset)
**Problem type:** Time-Series

## 1. Problem Statement
Forecast daily unit sales per store/item combination, 28 days ahead, for inventory planning. Eval metric is WAPE (weighted absolute percentage error, weighted by item volume) — so getting high-volume items right matters far more than nailing a slow-moving item exactly.

## 2. Data
- Multi-year daily sales, thousands of store × item series.
- Exogenous signals: holiday calendar, promotion flags, day-of-week, an oil-price series (regional macro proxy).
- Many series are intermittent (long stretches of zero sales for slow movers) — plain ARIMA assumptions (continuous, roughly Gaussian residuals) don't hold for a large chunk of the catalog.

## 3. Exploratory Data Analysis
- Strong weekly seasonality (weekend sales ~1.4x weekday average) and yearly seasonality (holiday-season spike ~2x baseline) — both need to be explicit features, not left for the model to infer from a raw date column.
- Promotion flag correlates with a 30-80% sales lift depending on item category — too large an effect to treat as noise; must be an input feature, and its *absence* in the forecast horizon (future promotions unknown in advance) needs to be handled as a planning assumption, not silently zero-filled.
- ~22% of series have more than half their days at zero sales (intermittent demand) — these series' WAPE is dominated by getting the *timing* of nonzero days right, not the magnitude, which favors a classification-flavored feature set (days since last sale, sale frequency) over pure regression lag features.
- Series-level ACF/PACF plots on a sample of high-volume items confirmed 7-day and 28-day lags carry the most autocorrelation — set the lag feature windows accordingly rather than guessing.

## 4. Preprocessing & Feature Engineering
Lag and rolling-window features per store-item series:

```python
for lag in [1, 7, 14, 28]:
    df[f'lag_{lag}'] = df.groupby(['store', 'item'])['sales'].shift(lag)

for window in [7, 28]:
    df[f'roll_mean_{window}'] = (
        df.groupby(['store', 'item'])['sales']
          .shift(1).rolling(window).mean().reset_index(level=[0, 1], drop=True)
    )
```

Explicit seasonality and event features instead of relying on the model to learn them from a raw date:

```python
df['dow'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month
df['is_weekend'] = df['dow'].isin([5, 6]).astype(int)
df = df.merge(holiday_calendar, on='date', how='left')
df['is_holiday'] = df['holiday_name'].notna().astype(int)
df['is_promo'] = df['promo_flag'].fillna(0)
```

Intermittent-demand features for the ~22% sparse series:

```python
df['days_since_last_sale'] = (
    df.groupby(['store', 'item'])['sales']
      .apply(lambda s: s.eq(0).groupby(s.ne(0).cumsum()).cumcount())
)
```

## 5. Modeling
Baseline: per-series ARIMA (auto-tuned order via `pmdarima.auto_arima`), one model per series — the traditional approach, kept as a reference point.

Final: a single global LightGBM model across all series, with `store` and `item` as categorical features so the model can share learned patterns (e.g. weekend lift) across series while still specializing per item:

```python
from lightgbm import LGBMRegressor

model = LGBMRegressor(
    n_estimators=800, learning_rate=0.03, num_leaves=63,
    objective='tweedie', tweedie_variance_power=1.2,  # handles zero-inflated sales
)
model.fit(
    X_train, y_train,
    categorical_feature=['store', 'item', 'dow', 'month'],
)
```
`objective='tweedie'` specifically to handle the zero-inflated distribution from intermittent series — plain regression (`l2`) systematically over-forecasted the sparsest items during early experiments.

## 6. Validation Strategy
Time-based split: train on all data up to a cutoff date, validate on the following 28 days (matching the actual forecast horizon) — no shuffling, no random K-fold. A random K-fold was tried early on purely to see the effect, and it produced a WAPE estimate ~35% better than the honest time-split estimate, entirely from leaking future rolling-window values into "past" training rows.

## 7. Results

| Model | WAPE |
|---|---|
| Per-series ARIMA (baseline) | 24.8% |
| Global LightGBM (l2 objective) | 22.1% |
| Global LightGBM (tweedie objective) | 21.1% |

## 8. Error Analysis
Errors concentrate around holiday weeks not well-represented in training history (e.g. a holiday that fell on a different day-of-week than in prior years) and around newly-launched items with under 60 days of history, where lag/rolling features are mostly missing. The global model handles cold-start items far better than per-series ARIMA (which has no history to fit at all), but still underperforms on them relative to established items.

## 9. Patterns Used
- [[lag-and-rolling-window-features]] — turned raw time index into learnable signal
- [[time-based-train-test-split]] — avoided leakage from future into past
- [[global-model-across-series]] — pooled sparse per-series data into one model
- [[exogenous-event-flags]] — encoded known demand shocks instead of treating them as noise

## 10. Key Takeaway
Random K-fold CV is actively wrong for time-series — it leaks future information into training and will make a bad model look meaningfully better than it is (35% WAPE gap here, not a rounding error). Always validate on a forward time split that matches how the model will actually be used, and match the loss objective to the data's actual distribution (tweedie for zero-inflated sales, not plain L2).
