"""CLI entrypoint (`sentiment-cli`) for sentiment evaluation and batch text classification."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from src.pipeline.sentiment_benchmark import NegationNaiveBayesClassifier, run_sentiment_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sentiment-cli", description="Negation-Aware NLP Sentiment Analysis CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Benchmark negation-aware NB against lexicon baseline")
    p_eval.add_argument("--per-class", type=int, default=240)
    p_eval.add_argument("--save-model", type=str, default=None)
    p_eval.add_argument("--json", action="store_true")

    p_pred = sub.add_parser("predict", help="Predict sentiment for JSON array of review texts")
    p_pred.add_argument("--input", "-i", required=True)
    p_pred.add_argument("--model", "-m", default="models/sentiment_nb_v1.json")
    p_pred.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        rep = run_sentiment_benchmark(n_per_class=args.per_class, save_model_path=args.save_model)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            b, m = rep["lexicon_baseline"], rep["negation_ngram_nb"]
            print(f"Sentiment NLP Benchmark (train={rep['train_docs']}, test={rep['test_docs']})")
            print(f"  Lexicon Baseline      : Acc={b['accuracy']:.4f}  Macro-F1={b['macro_f1']:.4f}  Kappa={b['cohens_kappa']:.4f}")
            print(f"  Negation N-Gram NB    : Acc={m['accuracy']:.4f}  Macro-F1={m['macro_f1']:.4f}  Kappa={m['cohens_kappa']:.4f}")
        return 0

    mpath = pathlib.Path(args.model)
    if not mpath.exists():
        run_sentiment_benchmark(n_per_class=180, save_model_path=str(mpath))
    clf = NegationNaiveBayesClassifier.load_json(mpath)
    items = json.loads(pathlib.Path(args.input).read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for idx, row in enumerate(items):
        text = row["text"] if isinstance(row, dict) else str(row)
        probs = clf.predict_proba(text)
        label = max(probs, key=lambda k: probs[k])
        results.append({"id": row.get("id", f"REV-{idx}") if isinstance(row, dict) else f"REV-{idx}", "label": label, "probabilities": probs, "text": text})
    if args.json:
        print(json.dumps({"predictions": results}, indent=2))
    else:
        for r in results:
            print(f"  {r['id']:8s} [{r['label']:8s}] (p={r['probabilities'][r['label']]:.3f}) {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
