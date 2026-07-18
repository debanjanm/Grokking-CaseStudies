# Patterns

Reusable techniques observed across case studies. Each pattern links back to the case studies where it was applied.

## Feature Engineering
- **title-extraction-from-names** — pull structured signal (title → age/status) out of free-text name fields instead of dropping them — used in: [Titanic Survival Prediction](./classification/titanic-survival-prediction/README.md)
- **grouped-median-imputation** — impute missing numeric values using a group-wise median (e.g. by class + sex) instead of a global median — used in: [Titanic Survival Prediction](./classification/titanic-survival-prediction/README.md)
- **family-size-aggregation** — combine sparse count features into one denser signal — used in: [Titanic Survival Prediction](./classification/titanic-survival-prediction/README.md)
- **na-as-category** — treat structurally missing values ("doesn't have this feature") as their own category instead of imputing — used in: [House Price Prediction](./regression/house-price-prediction/README.md)
- **ordinal-encoding** — map ordered categorical strings to integer scales instead of one-hot, preserving rank — used in: [House Price Prediction](./regression/house-price-prediction/README.md)
- **lag-and-rolling-window-features** — turn a raw time index into learnable signal via lag values and rolling stats — used in: [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md)
- **exogenous-event-flags** — encode known demand shocks (holidays, promotions) as features instead of treating them as anomalies — used in: [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md)

## Handling Imbalanced Data
- **class-weighted-loss** — reweight the loss function by class frequency instead of resampling the data — used in: [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md)
- **resampling-on-train-fold-only** — apply SMOTE/undersampling after the train/validation split, never before, to avoid leaking synthetic or duplicated points into validation — used in: [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md)
- **decision-threshold-tuning** — tune the classification cutoff on validation data instead of assuming 0.5 — used in: [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md)

## Validation Strategy
- **stratified-k-fold** — keep class ratio stable across folds, critical for imbalanced or small datasets — used in: [Titanic Survival Prediction](./classification/titanic-survival-prediction/README.md), [Movie Review Sentiment Classification](./nlp/movie-review-sentiment-classification/README.md), [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md)
- **time-based-train-test-split** — split chronologically, never randomly, for time-series to avoid leaking the future into training — used in: [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md)
- **pr-auc-over-accuracy** — pick an evaluation metric that matches the actual cost of errors instead of defaulting to accuracy — used in: [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md)
- **ranking-metrics-over-point-error** — evaluate with Precision@K/NDCG when the product surface is a ranked list, not a single prediction — used in: [Movie Recommendation System](./other/movie-recommendation-system/README.md)

## Ensembling
- **gradient-boosted-trees-baseline** — try gradient-boosted trees as a strong default before more complex models — used in: [Titanic Survival Prediction](./classification/titanic-survival-prediction/README.md)
- **stacking-linear-plus-boosted** — combine an interpretable linear model with a high-capacity boosted model for a final blended prediction — used in: [House Price Prediction](./regression/house-price-prediction/README.md)
- **global-model-across-series** — train one shared model across all time-series (with series ID as a feature) instead of one model per series — used in: [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md)

## Feature Selection / Dimensionality Reduction
- **multicollinearity-pruning** — check VIF and drop/merge redundant correlated features before modeling — used in: [House Price Prediction](./regression/house-price-prediction/README.md)

## Text / NLP Preprocessing
- **tfidf-ngram-baseline** — start with TF-IDF (including bigrams) + linear model before reaching for deep learning — used in: [Movie Review Sentiment Classification](./nlp/movie-review-sentiment-classification/README.md)
- **negation-aware-stopword-removal** — keep negation words (`not`, `no`, `never`) during stopword removal since they flip sentiment meaning — used in: [Movie Review Sentiment Classification](./nlp/movie-review-sentiment-classification/README.md)
- **transfer-learning-pretrained-transformer** — fine-tune a pretrained language model instead of training from scratch when context/negation matters — used in: [Movie Review Sentiment Classification](./nlp/movie-review-sentiment-classification/README.md)

## Time-Series Specific
- **log-transform-skewed-target** — log-transform a right-skewed target (and skewed predictors) to stabilize variance for linear models — used in: [House Price Prediction](./regression/house-price-prediction/README.md)

## Computer Vision
- **cnn-over-mlp-for-images** — use convolution to exploit spatial locality instead of flattening images into an MLP — used in: [Handwritten Digit Classification](./computer-vision/mnist-digit-classification/README.md)
- **batch-normalization** — normalize activations between layers for faster, more stable convergence — used in: [Handwritten Digit Classification](./computer-vision/mnist-digit-classification/README.md)
- **data-augmentation-for-cv** — apply random rotations/shifts to training images to reduce overfitting — used in: [Handwritten Digit Classification](./computer-vision/mnist-digit-classification/README.md)
- **dropout-regularization** — randomly zero activations during training to reduce train/test gap — used in: [Handwritten Digit Classification](./computer-vision/mnist-digit-classification/README.md)

## Other
- **matrix-factorization** — learn low-dimensional latent user/item vectors from a sparse interaction matrix — used in: [Movie Recommendation System](./other/movie-recommendation-system/README.md)
- **bias-term-decomposition** — separate global/per-user/per-item bias from the actual preference signal before factorizing — used in: [Movie Recommendation System](./other/movie-recommendation-system/README.md)
- **cold-start-fallback** — fall back to content-based similarity when collaborative signal is too sparse (new users/items) — used in: [Movie Recommendation System](./other/movie-recommendation-system/README.md)
