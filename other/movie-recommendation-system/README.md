# Case Study: Movie Recommendation System

**Source:** Illustrative (classic collaborative-filtering dataset)
**Problem type:** Other (Recommendation)

## 1. Problem Statement
Recommend movies to users based on past ratings. This doesn't fit classification/regression cleanly — the actual product surface is a ranked top-K list per user, not a single label or number, which changes both the modeling approach and the evaluation metric from the start.

## 2. Data
- Sparse user × movie rating matrix: ~100,000+ observed ratings out of a possible ~tens of millions of user-movie pairs — well under 5% density.
- Ratings on a 1-5 scale, integer.
- Long-tail item popularity: a small fraction of movies account for a large share of ratings, while most movies have only a handful.
- Cold-start users/items: new users with 0-2 ratings, new movies with no ratings at all.

## 3. Exploratory Data Analysis
- Per-user rating counts are heavily right-skewed (median ~20 ratings, some power users >500) — a model needs to handle both very sparse and moderately dense user histories well.
- Per-user rating averages vary a lot (some users rate everything 4-5, others center around 2-3) — this is a scale/bias effect, not a taste signal, and needs to be separated out or the model will confuse "generous rater" with "loved everything."
- Popularity distribution follows a long tail: top 10% of movies receive ~50% of all ratings — a naive "most popular" baseline is a surprisingly strong reference point precisely because of this skew, so it was kept as the comparison baseline rather than something weaker.
- Ratings are missing-not-at-random: users rate movies they chose to watch, which already correlates with liking that genre/actor — worth noting as a limitation (the matrix isn't a random sample of "how would this user rate any given movie") rather than something the model fixes.

## 4. Preprocessing & Feature Engineering
Center ratings by removing global, per-user, and per-item bias before factorizing — otherwise the latent factors end up re-learning "this user rates high" instead of actual taste:

```python
global_mean = ratings['rating'].mean()
user_bias = ratings.groupby('user_id')['rating'].mean() - global_mean
item_bias = ratings.groupby('movie_id')['rating'].mean() - global_mean

ratings['rating_centered'] = (
    ratings['rating'] - global_mean
    - ratings['user_id'].map(user_bias)
    - ratings['movie_id'].map(item_bias)
)
```

Build the sparse interaction matrix, masking unobserved entries rather than treating them as zero (zero is a valid rating-adjacent value here, not "no interaction"):

```python
from scipy.sparse import csr_matrix

interaction_matrix = csr_matrix(
    (ratings['rating_centered'], (ratings['user_idx'], ratings['movie_idx']))
)
```

## 5. Modeling
Matrix factorization via alternating least squares (implicit-style, adapted for explicit ratings), learning latent factors only from observed entries:

```python
from implicit.als import AlternatingLeastSquares

model = AlternatingLeastSquares(factors=50, regularization=0.05, iterations=20)
model.fit(interaction_matrix.T)  # library expects item-user orientation
```
`factors=50` chosen via a small grid (20/50/100) — 100 factors overfit given the sparsity (validation Precision@10 dropped vs. 50), 20 underfit and couldn't separate genres well on manual inspection of nearest-neighbor movies.

Cold-start fallback for users/items with fewer than 5 ratings, using content similarity (genre + cast overlap) instead of the factorization, which has nothing to learn from near-empty rows/columns:

```python
def recommend(user_id, n_ratings, model, content_sim_matrix, k=10):
    if n_ratings < 5:
        return content_based_recommend(user_id, content_sim_matrix, k)
    return model.recommend(user_id, interaction_matrix, N=k)
```

## 6. Validation Strategy
Leave-one-out per user (hold out each user's most recent rating, or a random one if timestamps aren't reliable), then check whether the held-out movie appears in the model's top-K recommendations — mirrors the actual usage pattern (recommend before the user has rated the thing) better than a random split of all (user, movie) pairs would.

## 7. Results

| Approach | Precision@10 | NDCG@10 |
|---|---|---|
| Popularity baseline (recommend top-rated movies to everyone) | 0.19 | 0.24 |
| Matrix factorization, no bias terms | 0.26 | 0.31 |
| Matrix factorization + bias terms | 0.31 | 0.37 |
| + cold-start content fallback (blended, all users) | 0.30 | 0.36 |

(The cold-start fallback slightly lowers the blended average since it's evaluated on the hardest user segment — but without it, those users would get no personalized recommendations at all, so the honest comparison is "0.30 for everyone" vs. "factorization for warm users only, nothing for cold-start users.")

## 8. Error Analysis
The largest remaining gap is genre-diversity blindness: the factorization model tends to recommend more of what a user has already rated highly (safe, similar items) rather than surfacing adjacent-but-different content — a known collaborative filtering tendency, not a bug in this implementation. The content-based cold-start fallback performs noticeably worse than warm-start factorization, as expected, but still clears the popularity baseline for most new users by leveraging genre/cast metadata.

## 9. Patterns Used
- [[matrix-factorization]] — learned latent taste/genre dimensions from sparse ratings
- [[bias-term-decomposition]] — separated rating scale effects from actual preference signal
- [[cold-start-fallback]] — content-based backup when collaborative signal is too sparse
- [[ranking-metrics-over-point-error]] — matched eval metric to the actual product use case

## 10. Key Takeaway
When the real task is "produce a ranked list," optimizing RMSE on individual rating predictions is optimizing the wrong thing — pick eval metrics (Precision@K, NDCG) that mirror the actual product surface, not whatever the dataset makes convenient to compute. And bias decomposition isn't optional preprocessing here — without it, the model conflates "generous rater" with "loved this movie," which measurably hurt Precision@10 in the ablation above.
