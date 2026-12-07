# Grokking Case Studies

Curated write-ups of data science / ML case studies — problem, approach, patterns used, result. Raw competition code/notebooks live in a separate repo; this repo is the distilled, teachable layer.

Start with [HOWTO.md](./HOWTO.md) — the general thinking process behind every case study here, before diving into any specific one.

## Structure
Case studies are grouped by problem type, not by source platform.

| Folder | Covers |
|---|---|
| [classification](./classification/README.md) | Binary/multiclass classification problems |
| [regression](./regression/README.md) | Continuous target prediction |
| [nlp](./nlp/README.md) | Text classification, sentiment, NER, etc. |
| [time-series](./time-series/README.md) | Forecasting, sequence problems |
| [imbalanced-data](./imbalanced-data/README.md) | Rare-event / skewed-class problems |
| [computer-vision](./computer-vision/README.md) | Image classification, detection, segmentation |
| [other](./other/README.md) | Anything that doesn't fit above |

Each case study folder uses [TEMPLATE.md](./TEMPLATE.md) as its README.

## Real vs Illustrative
Each case study's **Source** line says which kind it is.

- **Real** case studies are distilled from actual competition work in [Competitive-DataScience](https://github.com/debanjanm/Competitive-DataScience), with every number traceable to the code: [Pump it Up](./classification/pump-it-up-water-pumps/README.md), [Disaster Tweets](./nlp/disaster-tweets/README.md), [PaySim Mobile-Money Fraud](./imbalanced-data/paysim-mobile-money-fraud/README.md).
- **Illustrative** case studies are worked examples on classic datasets, written to teach a pattern. Their numbers are representative, not from a logged run.

## Patterns
Reusable techniques (feature engineering, validation strategy, ensembling, etc.) are catalogued in [PATTERNS.md](./PATTERNS.md) and cross-linked from each case study.

## Adding a Case Study
1. Pick the problem-type folder that fits.
2. Copy [TEMPLATE.md](./TEMPLATE.md) into a new subfolder, e.g. `classification/titanic-survival/README.md`.
3. Fill it in, link any new patterns into [PATTERNS.md](./PATTERNS.md).
4. Add a row to that folder's index table and, if relevant, to `PATTERNS.md`.
