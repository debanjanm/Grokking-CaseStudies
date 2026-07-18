# Case Study: Handwritten Digit Classification

**Source:** Illustrative (classic image classification dataset)
**Problem type:** Computer-Vision

## 1. Problem Statement
Classify 28×28 grayscale images of handwritten digits (0-9). The task itself is close to "solved" territory, which makes it a clean testbed to isolate and demonstrate specific CNN design choices (convolution vs. flattening, batch norm, augmentation, regularization) without a messy real-world dataset obscuring their individual effects.

## 2. Data
- 60,000 training / 10,000 test images, single channel, 10 balanced classes (~6,000 examples per class).
- Clean, centered, size-normalized digits — minimal preprocessing needed compared to real-world photos with variable lighting/orientation/background.

## 3. Exploratory Data Analysis
- Per-class example counts are close to balanced (5,421-6,742 per digit in training) — no imbalance handling needed.
- A random sample of misclassifications from an early plain-MLP baseline showed most errors on digit pairs that are genuinely visually similar even to a human at a glance (4/9, 3/5, 7/1) — set the expectation that a "perfect" model isn't the target, since some fraction of errors reflect real ambiguity in handwriting, not model weakness.
- Pixel intensity histograms are bimodal (mostly-background near 0, ink near 255, little in between) — confirms binarization-style normalization is appropriate rather than needing more elaborate contrast handling.

## 4. Preprocessing & Feature Engineering
Normalize to [0,1] and reshape for convolutional input:

```python
X_train = X_train.astype('float32') / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)
```

Light augmentation — deliberately mild given the "clean, centered" EDA finding; aggressive augmentation (large rotations, shears) was tried and *hurt* validation accuracy, since it created digit variants unlike anything in the actual test distribution:

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=10, width_shift_range=0.1,
    height_shift_range=0.1, zoom_range=0.1,
)
```

## 5. Modeling
Baseline: plain MLP (flatten → dense(256) → dense(128) → softmax) — establishes what convolution actually buys over just treating pixels as an unordered feature vector.

Final: small CNN with batch norm and dropout:

```python
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Conv2D(32, 3, activation='relu', padding='same', input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax'),
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```
Batch norm specifically allowed a higher learning rate (`1e-3` vs. `3e-4` needed for stable convergence without it) and cut training time to reach a given validation accuracy roughly in half during experimentation.

## 6. Validation Strategy
Standard held-out test set (provided split, not re-shuffled) plus a 10% validation slice carved from training for early stopping — no K-fold needed given the dataset size (60k) makes a single split's variance negligible.

## 7. Results

| Model | Test Accuracy |
|---|---|
| Plain MLP (baseline) | 97.8% |
| CNN, no augmentation, no batchnorm | 98.9% |
| CNN + batchnorm | 99.1% |
| CNN + batchnorm + augmentation + dropout (final) | 99.4% |

## 8. Error Analysis
Remaining errors on the final model concentrate almost entirely on the same visually-ambiguous digit pairs flagged during EDA (4/9, 3/5, 7/1) — a manual review of the ~60 remaining test errors found the large majority genuinely hard to read even by eye, suggesting the model is close to the irreducible error floor for this dataset rather than leaving obvious gains on the table.

## 9. Patterns Used
- [[cnn-over-mlp-for-images]] — exploited spatial structure instead of flattening it away
- [[batch-normalization]] — faster, more stable convergence
- [[data-augmentation-for-cv]] — synthetic variation reduced overfitting, but only within a realistic range
- [[dropout-regularization]] — reduced train/test gap

## 10. Key Takeaway
Match the architecture's inductive bias to the data: convolution assumes "nearby pixels are related," which is true for images and false for arbitrary tabular columns — that's why CNNs beat MLPs here but wouldn't automatically help on the tabular case studies in this repo. Also, augmentation strength should be validated, not maximized — augmenting beyond what the real data distribution contains actively hurt accuracy here.
