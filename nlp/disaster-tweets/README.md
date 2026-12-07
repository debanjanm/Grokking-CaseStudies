# Case Study: Disaster Tweets — Real Emergency or Not?

**Source:** Real — Kaggle [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started). Code: [Competitive-DataScience/Kaggle/Disaster-Tweets](https://github.com/debanjanm/Competitive-DataScience/tree/main/Kaggle/Disaster-Tweets): 12 versions, each with a script and a write-up of what changed and why.
**Problem type:** NLP (binary text classification)

> The project deliberately walked through three model families: classical TF-IDF, static word embeddings with a small neural net, and a fine-tuned transformer. Each family was pushed to its ceiling and evaluated with the same rigor before moving on. The scores are F1 under 5-fold CV unless marked "single split".

## 1. Problem Statement
Classify whether a tweet reports a **real disaster** (`target=1`) or not. The hard part is that disaster words are everywhere in ordinary speech. "The sky was ABLAZE" can be a sunset. "This new album is fire" is not a fire. A useful model has to read words in context, not just look for keywords. Metric: **F1** on the positive class.

## 2. Data
- 7,613 labelled tweets (43% disasters), 3,263 test tweets.
- Columns: `text`, plus sparse and noisy `keyword` (sometimes blank) and `location` (free text, often junk).
- The competition ships contraction and acronym lookup tables, which hints at slang-normalising preprocessing.
- The dataset is small. A 20% holdout is only about 1,500 tweets, so a single split has a noise floor of roughly ±1–2 F1 points. That fact ended up driving the whole story.

## 3. Exploratory Data Analysis
- The class split is 57/43. That looks imbalanced but isn't enough to matter: `class_weight="balanced"` was tested in v6 and changed nothing. It was cheap to check and stopped a non-problem from being treated as one.
- `keyword` is useful as an auxiliary feature. `location` is mostly noise, so only "has a location" was kept.
- Tweets are capped at 280 characters, so most carry only a few content words. This later explained why sequence models didn't beat mean pooling.
- Against `glove-twitter-100`, 87% of tokens were in vocabulary. The other 13% were misspellings, hashtags and usernames, which fall back to random vectors.

## 4. Preprocessing & Feature Engineering
The preprocessing changed with the model family, because each family expects different input:

| Family | Preprocessing | Why |
|---|---|---|
| TF-IDF (v1–v6) | Lowercase, strip URLs and mentions, expand contractions and acronyms, **remove stopwords but keep `not`/`no`/`nor`**, POS-aware lemmatization, word + char n-grams | Shrinks a sparse vocabulary. Negations flip meaning, so they stay. |
| GloVe + NN (v7–v10) | Same cleaning, **no stopword removal, no lemmatization** | GloVe indexes raw tweet tokens. Lemmatizing can map a word to a different vector, or to none at all. |
| DistilBERT (v11–v12) | Strip URLs, mentions and `#` only | The pretrained tokenizer expects natural text. Heavy cleaning works against it. |

The leak-safe TF-IDF setup from v3. Before this, the vectorizer was fit once outside CV, so validation text leaked into the vocabulary and IDF weights:

```python
pipe = Pipeline([
    ("features", ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), max_features=10_000), "text_combined"),
        ("num", "passthrough", ["has_location", "word_count", "char_count"]),
    ])),
    ("clf", LogisticRegression(C=3.0, max_iter=2000)),
])
oof_proba = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5), method="predict_proba")[:, 1]
```

## 5. Modeling
- **Classical:** Logistic Regression beat a linear SVM and Naive Bayes in v2. It was then tuned with `GridSearchCV`, and char n-grams were added in v5.
- **GloVe + NN:** frozen `glove-twitter-100` → mask-aware mean pooling → `Linear(103→64) → ReLU → Dropout(0.3) → Linear(64→1)`. v9 unfroze the embeddings with a **two-speed optimizer** so the pretrained vectors drift only slightly:

```python
optim = torch.optim.Adam([
    {"params": model.embedding.parameters(), "lr": 1e-4},  # pretrained: nudge
    {"params": model.head.parameters(),      "lr": 1e-3},  # random init: learn fast
])
```

- **Transformer:** fine-tune `distilbert-base-uncased` end to end, with linear warmup (10%) and decay, gradient clipping at 1.0, and early stopping on validation F1 (patience 2). Validation F1 peaked at epoch 3 while train loss kept falling, which is the classic fine-tuning overfit signature on about 6,000 rows.

## 6. Validation Strategy
- `StratifiedKFold(5)` from v3 onwards, scored on out-of-fold (OOF) predictions.
- **Every new model family first ran on a single split (v7, v11), then got a 5-fold version (v8, v12).** All three times, the honest CV number came in 1–2 F1 points *below* the single-split number before it.
- For the hand-written PyTorch loops, a **fresh model is built inside each fold**: a new `nn.Module`, or a fresh `from_pretrained()`. Reusing one model object would leak the previous fold's learning into the next fold's "held-out" score. sklearn's cloning does this for you; a manual loop does not.
- The decision threshold is tuned on OOF probabilities (sweeping 0.10–0.90), never on the rows the model was trained on.
- Test predictions are the average of the 5 fold models.

## 7. Results

| Version | Technique | F1 | Note |
|---|---|---|---|
| v1 | TF-IDF + Logistic Regression | 0.7686 | single split, baseline |
| v2 | + keyword/location features, tuned TF-IDF | 0.7793 | single split |
| v3 | + stopwords/lemmas, leak-safe `Pipeline`, 5-fold CV | 0.7581 ± 0.0133 | first honest number: lower, not a regression |
| v5 | + char n-grams | **0.7643** | best classical |
| v6 | + `TruncatedSVD`, `class_weight` | 0.7467 | SVD hurt; weights did nothing |
| v7 | GloVe-Twitter (frozen) + mean-pool NN | 0.7825 | single split |
| v8 | + 5-fold CV | 0.7690 ± 0.0134 | same single-split drop again |
| v9 | + fine-tuned embeddings, two-speed LR | **0.7796** | best GloVe; std fell to 0.0086 |
| v10 | BiLSTM pooling | 0.7789 | flat, 7× slower |
| v11 | Fine-tuned DistilBERT | 0.8187 | single split |
| v12 | + 5-fold CV | **0.8029 ± 0.0070** | **best overall**; 0.8040 at tuned threshold |

**The cost side.** TF-IDF trains in seconds. GloVe + NN takes minutes per fold. DistilBERT took about 37 minutes per split and **5 h 23 min** for 5-fold CV on an Apple-Silicon GPU. The last ~0.02 F1 (v9 → v12) cost roughly 500× the compute of the first ~0.01 (v1 → v2).

## 8. Error Analysis
- **Each family has a real ceiling, and they rank in the expected order**: TF-IDF 0.764 < static embeddings 0.780 < contextual embeddings 0.803. The DistilBERT jump is the only one that addresses the core ambiguity, because it gives "fire" a different vector in "building on fire" and "you're fired".
- **Two negative results with clear reasons.** `TruncatedSVD` hurt (−0.018): a linear model already copes with sparse, high-dimensional TF-IDF, so compressing it only loses information. BiLSTM pooling was flat: tweets are short enough that word order adds little beyond mean pooling.
- **Fine-tuning GloVe was the biggest single change within a family** (+0.010). It also made folds more consistent (std 0.0134 → 0.0086).
- **Threshold tuning was a near-free gain in almost every version** (e.g. v3: 0.7580 → 0.7641 at threshold 0.43), with no retraining.
- **Not tried:** BERTweet or another tweet-pretrained transformer, which is the most likely next lever. Also not tried: a DistilBERT hyperparameter search, full BERT-base, and blending the three families.

## 9. Patterns Used
- [[tfidf-ngram-baseline]] — v1–v6, and the yardstick every later family had to beat
- [[negation-aware-stopword-removal]] — kept `not`/`no`/`nor` in the TF-IDF family
- [[preprocess-for-the-model-family]] — heavy cleaning for TF-IDF, light for GloVe, almost none for BERT
- [[domain-matched-pretrained-embeddings]] — Twitter-trained GloVe instead of Wikipedia GloVe
- [[discriminative-learning-rates]] — pretrained layers at 10× lower LR than the new head
- [[transfer-learning-pretrained-transformer]] — DistilBERT fine-tune, the largest jump in the series
- [[single-split-optimism]] — every single-split result was 1–2 points above its 5-fold re-run
- [[fit-transforms-inside-each-fold]] — vectorizer inside a `Pipeline`; a fresh model per fold in manual loops
- [[decision-threshold-tuning]] — tuned on OOF probabilities

## 10. Key Takeaway
On a dataset this small, a single validation split will mislead you by about as much as most of your improvements are worth. Get a k-fold number before believing any gain. When the real difficulty is context ("ablaze" as metaphor), switch representation family instead of tuning the old one. That family switch was worth more than everything inside the earlier families combined, and it cost about 500× more compute.
