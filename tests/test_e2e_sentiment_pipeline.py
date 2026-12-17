"""End-to-end tests for negation-aware NLP sentiment benchmark, JSON model round-trip, and CLI."""
from __future__ import annotations

import json
import subprocess
import sys

from src.pipeline.sentiment_benchmark import (
    NegationNaiveBayesClassifier,
    run_sentiment_benchmark,
    tokenize_with_negation,
)


def test_negation_tokenizer_and_benchmark_lift():
    toks = tokenize_with_negation("not great at all")
    assert "NOT_great" in toks
    rep = run_sentiment_benchmark(n_per_class=200, seed=42)
    assert rep["negation_ngram_nb"]["macro_f1"] > rep["lexicon_baseline"]["macro_f1"]
    assert rep["negation_ngram_nb"]["cohens_kappa"] > 0.90


def test_sentiment_cli_and_model_roundtrip(tmp_path):
    mpath = tmp_path / "sent.json"
    ev = subprocess.run(
        [sys.executable, "-m", "src.cli.sentiment_cli", "evaluate", "--per-class", "160", "--save-model", str(mpath), "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(ev.stdout)["negation_ngram_nb"]["accuracy"] > 0.95

    clf = NegationNaiveBayesClassifier.load_json(mpath)
    assert clf.predict("checkout flow is not great and feels laggy") == "negative"

    pr = subprocess.run(
        [sys.executable, "-m", "src.cli.sentiment_cli", "predict", "--input", "examples/sample_reviews.json", "--model", str(mpath), "--json"],
        capture_output=True, text=True, check=True,
    )
    preds = {r["id"]: r["label"] for r in json.loads(pr.stdout)["predictions"]}
    assert preds["REV-1"] == "positive"
    assert preds["REV-2"] == "negative"
    assert preds["REV-3"] == "neutral"
