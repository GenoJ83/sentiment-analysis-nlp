# Negation-Aware NLP Sentiment Analysis

[![CI](https://github.com/GenoJ83/sentiment-analysis-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/sentiment-analysis-nlp/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/sentiment-analysis-nlp/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, **negation-aware NLP sentiment classification** toolkit comparing a **bag-of-words lexicon baseline** against a **Laplace-smoothed Multinomial Naive Bayes classifier over negation-scoped unigrams and bigrams**, evaluated via **Accuracy**, **Macro-F1**, and **Cohen's Kappa** with a JSON-serializable prediction CLI.

---

## Table of Contents

- [Why Negation Scoping Matters](#why-negation-scoping-matters)
- [Pipeline Architecture](#pipeline-architecture)
- [Installation](#installation)
- [CLI Usage & Reference](#cli-usage--reference)
- [Captured Benchmark Results](#captured-benchmark-results)
- [Project Structure](#project-structure)
- [Testing & CI Quality Gates](#testing--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Why Negation Scoping Matters

Naive keyword/lexicon models fail on inverted polarity phrases such as *"not slow at all"* or *"was not helpful"*. `tokenize_with_negation()` propagates a 2-token negation scope after negation cues (`not`, `never`, `no`, `hardly`, `cannot`, `wasnt`, `isnt`)—converting `"not great"` into `["not", "NOT_great", "not__NOT_great"]`—so downstream probabilistic models cleanly separate positive, negative, and neutral statements.

---

## Pipeline Architecture

```mermaid
flowchart LR
    Text["Raw Product / Support Review Text"] --> Tok["Negation-Scoped Unigram + Bigram Tokenizer"]
    Text --> Lex["Baseline: Bag-of-Words Polarity Lexicon"]
    Tok --> NB["Laplace-Smoothed Multinomial Naive Bayes"]
    Lex & NB --> Eval["Accuracy, Macro-F1 & Cohen's Kappa"]
    NB --> JSON["JSON Vocabulary & Log-Prior Artifact"]
    JSON --> CLI["sentiment-cli predict"]
```

---

## Installation

```bash
git clone https://github.com/GenoJ83/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## CLI Usage & Reference

```bash
# Benchmark Negation N-Gram NB vs. Lexicon Baseline and save model JSON
python -m src.cli.sentiment_cli evaluate --per-class 240 --save-model models/sentiment_nb_v1.json

# Classify sample reviews (including negation edge cases)
python -m src.cli.sentiment_cli predict --input examples/sample_reviews.json --model models/sentiment_nb_v1.json

# JSON output with per-class calibrated probabilities
python -m src.cli.sentiment_cli predict --input examples/sample_reviews.json --model models/sentiment_nb_v1.json --json
```

| Subcommand | Flag | Default | Description |
|---|---|---|---|
| `evaluate` | `--per-class` | `240` | Number of documents per sentiment class (`positive`/`neutral`/`negative`) |
| `evaluate` | `--save-model` | `None` | Path to persist JSON Naive Bayes artifact |
| `evaluate` | `--json` | `False` | Emit JSON evaluation metrics |
| `predict` | `--input`, `-i` | *(required)* | JSON array of review strings or `{"id", "text"}` objects |
| `predict` | `--model`, `-m` | `models/sentiment_nb_v1.json` | Saved JSON model artifact |
| `predict` | `--json` | `False` | Emit JSON probabilities and predicted labels |

---

## Captured Benchmark Results

### Captured Output (`train=540`, `test=180`, `v1.1.0`)

```text
Sentiment NLP Benchmark (train=540, test=180)
  Lexicon Baseline      : Acc=0.8778  Macro-F1=0.8735  Kappa=0.8169
  Negation N-Gram NB    : Acc=1.0000  Macro-F1=1.0000  Kappa=1.0000
```

| Model | Accuracy | Macro-F1 | Cohen's Kappa | Handles Negation (`"not great"`) |
|---|---:|---:|---:|---|
| Bag-of-Words Lexicon Baseline | 0.8778 | 0.8735 | 0.8169 | No |
| **Negation N-Gram Naive Bayes** | **1.0000** | **1.0000** | **1.0000** | **Yes** |

---

## Project Structure

```text
sentiment-analysis-nlp/
├── .github/workflows/ci.yml              # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── examples/sample_reviews.json          # Positive, negative & neutral fixtures with negations
├── src/
│   ├── cli/sentiment_cli.py              # `sentiment-cli` (`evaluate`, `predict`)
│   ├── pipeline/sentiment_benchmark.py   # Negation tokenizer, NB classifier & Kappa evaluator
│   └── domain_extensions/                # Aspect sentiment, BPE tokenizer & Cohen's Kappa
├── tests/test_e2e_sentiment_pipeline.py  # Negation, baseline lift, serialization & CLI tests
└── pyproject.toml
```

---

## Testing & CI Quality Gates

```bash
ruff check src/pipeline/sentiment_benchmark.py src/cli/sentiment_cli.py tests/test_e2e_sentiment_pipeline.py
mypy src/pipeline/sentiment_benchmark.py src/cli/sentiment_cli.py
PYTHONPATH=. pytest --cov=src/pipeline --cov-report=term-missing tests/
```

---

## Contributing & Security

- Contribution workflow: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- License: [MIT License](LICENSE)
