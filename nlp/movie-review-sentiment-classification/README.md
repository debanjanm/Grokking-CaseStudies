# Case Study: Movie Review Sentiment Classification

**Source:** Illustrative (classic binary text classification dataset)
**Problem type:** NLP

## 1. Problem Statement
Classify movie reviews as positive or negative from raw text. The dataset is easy in aggregate but the failure cases are concentrated: negation ("not good"), sarcasm, and mixed reviews that praise one aspect while panning another.

## 2. Data
- ~50,000 reviews, balanced 50/50 positive/negative.
- Raw text includes HTML line breaks (`<br />`), inconsistent casing, contractions, and review lengths ranging from a few words to several paragraphs.

## 3. Exploratory Data Analysis
- Review length distribution is right-skewed (median ~170 words, some reviews >2,000 words) — long reviews aren't just "more of the same sentiment," they often contain both praise and criticism, which is exactly where bag-of-words models struggle most.
- Raw unigram frequency analysis shows `"not"` is one of the top 20 most frequent tokens — removing it as a stopword (the default in many off-the-shelf pipelines) would silently destroy a large fraction of the sentiment signal.
- Punctuation carries signal: reviews with multiple `!` skew positive, while `?`-heavy reviews skew slightly negative (rhetorical "how did this get made?" pattern) — worth keeping rather than stripping during cleaning.
- Manual read of 30 misclassified baseline examples showed ~40% were negation cases ("not as bad as I expected" → predicted negative, actually mildly positive) and ~25% were sarcasm ("what a masterpiece" used ironically) — sarcasm is essentially unaddressable without world knowledge; negation is fixable with n-grams.

## 4. Preprocessing & Feature Engineering
Cleaning that preserves sentiment-bearing tokens:

```python
import re

def clean_text(text):
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = text.lower()
    text = re.sub(r"n't", " not", text)          # normalize contractions before tokenizing
    text = re.sub(r"[^a-z0-9\s!?]", ' ', text)     # keep ! and ? as signal
    return re.sub(r'\s+', ' ', text).strip()

NEGATION_WORDS = {'not', 'no', 'never', 'none', 'cannot'}
custom_stopwords = ENGLISH_STOP_WORDS - NEGATION_WORDS
```

## 5. Modeling
Baseline: TF-IDF (unigrams + bigrams, `max_features=30000`, `min_df=3`) + logistic regression:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2), max_features=30000, min_df=3,
    stop_words=list(custom_stopwords),
)
X = vectorizer.fit_transform(df['clean_text'])
clf = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
```
Bigrams specifically to catch negation bigrams like `"not good"`, `"not bad"` — unigram-only TF-IDF treats "not" and "good" independently and loses exactly the signal EDA flagged as most common in errors.

Final: fine-tuned DistilBERT (`distilbert-base-uncased`), 3 epochs, `lr=2e-5`, `batch_size=16`, max sequence length 256 (truncating covers ~95% of reviews without cutting off the sentiment-bearing sentences, usually near the start or end):

```python
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    'distilbert-base-uncased', num_labels=2
)
args = TrainingArguments(
    output_dir='out', num_train_epochs=3, learning_rate=2e-5,
    per_device_train_batch_size=16, evaluation_strategy='epoch',
)
Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds).train()
```

## 6. Validation Strategy
Stratified 80/20 split (classes are already balanced, but stratification removes any risk from shuffle variance); accuracy and F1 both tracked since production traffic isn't guaranteed to stay exactly balanced.

## 7. Results

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF unigram + LogReg | 87.4% | 0.874 |
| TF-IDF uni+bigram + LogReg (baseline) | 89.1% | 0.890 |
| Fine-tuned DistilBERT | 93.2% | 0.932 |

## 8. Error Analysis
Re-running the same 30-example manual error review on the transformer's mistakes: negation-related errors dropped from ~40% to under 10% of errors (bigrams/attention both capture local negation fine), but sarcasm-related errors stayed roughly constant — confirming sarcasm is a genuinely different problem (needs pragmatics/context, not just better local text encoding) rather than something more model capacity fixes.

## 9. Patterns Used
- [[negation-aware-stopword-removal]] — avoided destroying sentiment-bearing tokens
- [[tfidf-ngram-baseline]] — fast, strong linear baseline before reaching for deep learning
- [[transfer-learning-pretrained-transformer]] — fine-tuning beat bag-of-words on context-dependent cases
- [[stratified-k-fold]] — stable validation despite near-balanced classes

## 10. Key Takeaway
Always ship the TF-IDF baseline first — it's cheap, fast to iterate on, and tells you whether the extra complexity (transformer fine-tuning) is actually earning its cost. Here it bought +4 points of accuracy, concentrated almost entirely in negation handling — worth knowing before deciding sarcasm-level errors are worth chasing further.
