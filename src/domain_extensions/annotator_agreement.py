from collections import Counter
from typing import Sequence


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> float:
    """Computes inter-annotator Cohen's kappa agreement statistic."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("rater sequences must be non-empty and equal length")
    n = len(rater_a)
    po = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    ca = Counter(rater_a)
    cb = Counter(rater_b)
    labels = set(ca.keys()) | set(cb.keys())
    pe = sum((ca[lbl] / n) * (cb[lbl] / n) for lbl in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 6)
