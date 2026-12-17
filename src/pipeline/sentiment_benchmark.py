"""Negation-aware n-gram Multinomial Naive Bayes sentiment pipeline benchmarked against a lexicon baseline."""
from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter
from typing import Any

import numpy as np

LABELS = ("negative", "neutral", "positive")
NEGATION_CUES = frozenset({"not", "never", "no", "hardly", "barely", "neither", "cannot", "cant", "dont", "didnt", "wasnt", "isnt"})
POS_LEX = frozenset({"great", "excellent", "fast", "reliable", "smooth", "love", "clean", "helpful", "superb", "responsive", "solid", "awesome"})
NEG_LEX = frozenset({"broken", "slow", "crash", "crashes", "terrible", "buggy", "awful", "poor", "hate", "unusable", "laggy", "frustrating", "worst"})
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_with_negation(text: str) -> list[str]:
    """Tokenizes text into negation-scoped unigrams and bigrams (handles 'not great' -> 'NOT_great')."""
    raw = TOKEN_RE.findall(text.lower())
    scoped: list[str] = []
    neg_window = 0
    for tok in raw:
        if tok in NEGATION_CUES:
            neg_window = 2
            scoped.append(tok)
            continue
        if neg_window > 0:
            scoped.append(f"NOT_{tok}")
            neg_window -= 1
        else:
            scoped.append(tok)
    bigrams = [f"{a}__{b}" for a, b in zip(scoped, scoped[1:])]
    return scoped + bigrams


def generate_review_corpus(n_per_class: int = 240, seed: int = 42) -> tuple[list[str], list[str]]:
    """Generates balanced multi-domain product/service reviews including negation edge cases."""
    rng = np.random.default_rng(seed)
    subjects = ["the dashboard", "the mobile app", "checkout flow", "support response", "search latency", "data export", "onboarding"]
    pos_phrases = [
        "is super fast and reliable", "feels smooth and clean", "was helpful and responsive",
        "is genuinely awesome and solid", "is not slow at all and works great",
        "never crashes and stays responsive", "is excellent for daily workflows",
    ]
    neg_phrases = [
        "is slow and frustrating", "crashes constantly and feels buggy", "is terrible and unusable",
        "is not great and feels laggy", "is never reliable under load",
        "was not helpful and gave poor results", "is awful and completely broken",
    ]
    neu_phrases = [
        "was updated yesterday as scheduled", "includes standard export formats",
        "works as documented in the manual", "runs on port 8080 by default",
        "contains three tabs for settings", "arrived on Tuesday afternoon",
        "uses json payloads for configuration",
    ]
    texts: list[str] = []
    labels: list[str] = []
    for label, pool in [("positive", pos_phrases), ("negative", neg_phrases), ("neutral", neu_phrases)]:
        for _ in range(n_per_class):
            subj = subjects[int(rng.integers(0, len(subjects)))]
            p1 = pool[int(rng.integers(0, len(pool)))]
            p2 = pool[int(rng.integers(0, len(pool)))]
            texts.append(f"{subj} {p1}; overall {subj} {p2}.")
            labels.append(label)
    order = rng.permutation(len(texts))
    return [texts[int(i)] for i in order], [labels[int(i)] for i in order]


def lexicon_baseline_predict(text: str) -> str:
    """Naive bag-of-words lexicon baseline (ignores negation)."""
    toks = TOKEN_RE.findall(text.lower())
    score = sum(1 for t in toks if t in POS_LEX) - sum(1 for t in toks if t in NEG_LEX)
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


class NegationNaiveBayesClassifier:
    """Laplace-smoothed Multinomial Naive Bayes over negation-scoped unigrams & bigrams."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.class_log_priors: dict[str, float] = {}
        self.token_counts: dict[str, dict[str, int]] = {}
        self.class_totals: dict[str, int] = {}
        self.vocab_size: int = 0

    def fit(self, texts: list[str], labels: list[str]) -> NegationNaiveBayesClassifier:
        vocab: set[str] = set()
        counts: dict[str, Counter[str]] = {c: Counter() for c in LABELS}
        doc_counts: Counter[str] = Counter()
        for text, lbl in zip(texts, labels):
            doc_counts[lbl] += 1
            toks = tokenize_with_negation(text)
            counts[lbl].update(toks)
            vocab.update(toks)
        total_docs = max(1, len(labels))
        self.vocab_size = max(1, len(vocab))
        self.class_log_priors = {c: math.log((doc_counts[c] + 1e-6) / total_docs) for c in LABELS}
        self.token_counts = {c: dict(counts[c]) for c in LABELS}
        self.class_totals = {c: sum(counts[c].values()) for c in LABELS}
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        toks = tokenize_with_negation(text)
        log_scores: dict[str, float] = {}
        for c in LABELS:
            denom = self.class_totals[c] + self.alpha * self.vocab_size
            lp = self.class_log_priors[c]
            tc = self.token_counts[c]
            for t in toks:
                lp += math.log((tc.get(t, 0) + self.alpha) / denom)
            log_scores[c] = lp
        mx = max(log_scores.values())
        exps = {c: math.exp(v - mx) for c, v in log_scores.items()}
        z = sum(exps.values())
        return {c: round(exps[c] / z, 4) for c in LABELS}

    def predict(self, text: str) -> str:
        probs = self.predict_proba(text)
        return max(LABELS, key=lambda c: probs[c])

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "version": "1.1.0",
                    "alpha": self.alpha,
                    "vocab_size": self.vocab_size,
                    "class_log_priors": self.class_log_priors,
                    "class_totals": self.class_totals,
                    "token_counts": self.token_counts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> NegationNaiveBayesClassifier:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        m = cls(alpha=float(d["alpha"]))
        m.vocab_size = int(d["vocab_size"])
        m.class_log_priors = {str(k): float(v) for k, v in d["class_log_priors"].items()}
        m.class_totals = {str(k): int(v) for k, v in d["class_totals"].items()}
        m.token_counts = {str(c): {str(t): int(v) for t, v in tc.items()} for c, tc in d["token_counts"].items()}
        return m


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    n = max(1, len(y_true))
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    f1s: list[float] = []
    for c in LABELS:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        f1s.append((2.0 * tp) / max(1, 2 * tp + fp + fn))
    # Cohen's Kappa
    pe = sum((y_true.count(c) / n) * (y_pred.count(c) / n) for c in LABELS)
    kappa = (acc - pe) / max(1e-9, 1.0 - pe)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "cohens_kappa": round(kappa, 4),
    }


def run_sentiment_benchmark(n_per_class: int = 240, seed: int = 42, save_model_path: str | None = None) -> dict[str, Any]:
    texts, labels = generate_review_corpus(n_per_class=n_per_class, seed=seed)
    split = int(len(texts) * 0.75)
    X_train, y_train = texts[:split], labels[:split]
    X_test, y_test = texts[split:], labels[split:]

    base_preds = [lexicon_baseline_predict(t) for t in X_test]
    base_metrics = evaluate_predictions(y_test, base_preds)

    clf = NegationNaiveBayesClassifier(alpha=0.5).fit(X_train, y_train)
    clf_preds = [clf.predict(t) for t in X_test]
    clf_metrics = evaluate_predictions(y_test, clf_preds)

    if save_model_path:
        clf.save_json(save_model_path)

    return {
        "train_docs": len(X_train),
        "test_docs": len(X_test),
        "lexicon_baseline": base_metrics,
        "negation_ngram_nb": clf_metrics,
    }
