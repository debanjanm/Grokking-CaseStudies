# HOWTO: How to Think While Solving a Case Study

A problem-type-agnostic checklist. Not a modeling cookbook — a thinking order. Skipping steps (usually jumping straight to modeling) is the most common way these problems go wrong.

## 1. Nail the objective before touching data
- What metric is actually being scored, and what real-world cost does it stand in for? Accuracy on a 0.2% positive class is meaningless — see [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md). RMSE on raw price vs. RMSE on log(price) reward different models — see [House Price Prediction](./regression/house-price-prediction/README.md).
- What's the actual product surface? A single prediction, or a ranked list? Point accuracy and ranking quality are different objectives — see [[ranking-metrics-over-point-error]] in [Movie Recommendation System](./other/movie-recommendation-system/README.md).
- Write the metric down before writing any code. If you can't state it precisely, you don't understand the problem yet.

## 2. Let EDA change your plan, not just decorate the notebook
- Check *why* data is missing, not just how much. Structural missingness ("no pool" → `PoolQC` NA) needs a different fix than random missingness — see [[na-as-category]]. Missingness correlated with the target (3rd-class passengers missing `Age` more often) needs group-aware imputation — see [[grouped-median-imputation]].
- Check target distribution and class/value balance before picking a metric or validation scheme.
- Look for signal in fields that look useless (free text, IDs, "has this field at all") before dropping them — see [[title-extraction-from-names]].
- Manually read a sample of hard cases before modeling anything. You'll usually find the failure mode (negation, sarcasm, ambiguous handwriting) before the model does.

## 3. Ship a dumb baseline first
- Logistic regression / linear regression / TF-IDF+linear / popularity-baseline — whatever's fastest to build. Every case study in this repo has one, and every final model is compared against it explicitly.
- The baseline isn't throwaway — it's the number that tells you whether added complexity earns its cost. If the fancy model beats it by 1%, that's a real finding, not a failure to reach for something bigger.

## 4. Pick a validation scheme that matches the data's actual structure
- Time-series → time-based split, never random K-fold. Random splits leak the future into training and inflate scores in a way that looks like a working model until it hits production — see [[time-based-train-test-split]] in [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md).
- Imbalanced classes → stratified K-fold, or a single random split can leave a fold with almost no minority examples — see [[stratified-k-fold]].
- Recommendation/ranking → leave-one-out per user, mirroring how the model is actually used, not a random split of all interactions.
- If resampling (SMOTE, undersampling) is part of the pipeline, apply it after the split, on the training fold only — see [[resampling-on-train-fold-only]]. Doing it before splitting is the single most common source of an inflated, wrong validation score.

## 5. Get the representation right before reaching for a bigger model
- Ordinal vs. one-hot, log-transform vs. raw, category vs. imputed-numeric — these choices usually move the metric more than swapping algorithms. See [[ordinal-encoding]], [[log-transform-skewed-target]].
- Match the model's inductive bias to the data's structure: convolution for images (spatial locality is real), n-grams for negation in text (local word order matters), lag/rolling features for time-series (recent history predicts near future). Don't use an architecture whose assumptions don't hold for the data — see [[cnn-over-mlp-for-images]].

## 6. Compare strategies, don't assume one by reputation
- SMOTE is not automatically better than class weighting — it lost in [Credit Card Fraud Detection](./imbalanced-data/credit-card-fraud-detection/README.md) because the feature space wasn't meaningfully interpolatable. Test alternatives on the same model/split before committing.
- Compare against a fixed, leak-free baseline on the same folds, not against the previous version. In [Pump it Up](./classification/pump-it-up-water-pumps/README.md), class weights added in v2 cost 3 points of accuracy and went unnoticed for six versions because each version only compared itself to the one before — see [[paired-same-fold-ablation]].
- A single holdout on a small dataset can overstate a gain by as much as the gain itself. In [Disaster Tweets](./nlp/disaster-tweets/README.md) this happened three times, once per model family — see [[single-split-optimism]].
- A result that suddenly looks too good is leakage until proven otherwise — see [[too-good-to-be-true-is-leakage]] in [PaySim Mobile-Money Fraud](./imbalanced-data/paysim-mobile-money-fraud/README.md).
- Try more than one imbalance/resampling/regularization strategy when the choice is non-obvious, and report the comparison — the comparison itself is often the most useful part of the write-up.

## 7. Tune the decision, not just the model
- Default thresholds (0.5), default objectives (L2 loss), default hyperparameters are starting points, not answers. Tune the threshold to the metric that matters operationally — see [[decision-threshold-tuning]]. Tune the loss objective to the data's distribution (tweedie for zero-inflated sales, not plain L2) — see [Retail Demand Forecasting](./time-series/retail-demand-forecasting/README.md).

## 8. Read the errors, not just the score
- Pull a sample of misclassified/high-residual examples and read them. The aggregate metric tells you *how much* is wrong; error analysis tells you *why* — and usually reveals whether more feature engineering, more data, or a fundamentally different approach is what's actually needed next.
- Distinguish irreducible error (genuinely ambiguous handwriting, sarcasm, missing information) from fixable error (a feature you haven't engineered yet). Chasing the former wastes time; chasing the latter is where the next iteration should go.

## 9. Capture the pattern, not just the solution
- If a technique generalizes beyond this one problem, add it to [PATTERNS.md](./PATTERNS.md) and link it back to the case study. The case study is the instance; the pattern is the reusable lesson — that's the actual point of this repo.

## The one-paragraph version
Know what you're actually optimizing before you touch data. Let the data's real structure (missingness, imbalance, time-dependence) decide your validation scheme, not convenience. Baseline first, compare alternatives honestly, tune the decision as well as the model, and read your errors instead of just your score. Then write down what generalizes.
