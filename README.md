# Predictive Analytics & Classification Engine
### Multinomial Naive Bayes Text Classifier in C++

A from-scratch implementation of a probabilistic NLP text classifier with preprocessing, statistical benchmarking, and hyperparameter analysis.

---

## Features

| Component | Description |
|---|---|
| **NLP Pipeline** | Tokenization → lowercasing → punctuation stripping → stopword removal → Porter-lite stemming |
| **Naive Bayes** | Multinomial model in log-space with Laplace (add-k) smoothing |
| **Benchmarking** | Accuracy, per-class Precision/Recall/F1, macro averages, confusion matrix, latency |
| **Hyperparameter Sweep** | Grid search over smoothing constant k |
| **CSV Loader** | Load any `label,text` CSV dataset |

---

## Project Structure

```
naive_bayes/
├── include/
│   ├── nlp_utils.h      # Tokenization, stemming, stopword removal
│   ├── naive_bayes.h    # Multinomial NB classifier
│   ├── benchmark.h      # Evaluation metrics & reporting
│   └── dataset.h        # CSV loader, train/test split, synthetic data
├── src/
│   └── main.cpp         # Full demo pipeline
├── tests/
│   └── test_all.cpp     # 36-case unit test suite
├── data/                # Drop custom.csv here (label,text format)
└── Makefile
```

---

## Quick Start

```bash
# Build and run everything
make run

# Run unit tests (36 tests, all pass)
make tests

# Build only
make all
```

**Requirements:** g++ with C++17 support (GCC 8+ or Clang 7+)

---

## The Math

Multinomial Naive Bayes classifies text by computing:

```
P(class | doc) ∝ P(class) × ∏ P(word | class)
```

In log-space to avoid floating-point underflow:

```
log P(class | doc) = log P(class) + Σ log P(word | class)
```

With **Laplace smoothing** to handle unseen words:

```
P(word | class) = (count(word, class) + k) / (total_words(class) + k × |vocab|)
```

Confidence is computed via softmax over log-scores.

---

## Using a Custom Dataset

Place a CSV file at `data/custom.csv` with format:
```
label,text
politics,"The senator proposed new legislation..."
sports,"The team won the championship..."
```

The loader will automatically merge it with the built-in dataset.

---

## Sample Output

```
Accuracy  : 45.83 %
Macro-P   : 40.97 %
Macro-R   : 43.90 %
Macro-F1  : 40.97 %
Latency   : 0.015 ms/sample

  Class        Precision  Recall  F1      Support
  health       0.6000     0.4286  0.5000  7
  politics     0.2857     0.6667  0.4000  3
  sports       0.4000     0.5000  0.4444  4
  technology   0.6000     0.6000  0.6000  5
```

> Note: These metrics are on a small 120-sample synthetic dataset (80/20 split).
> With real-world datasets like 20 Newsgroups, Naive Bayes typically achieves 85-92% accuracy.
