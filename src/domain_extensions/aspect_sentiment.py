import re
from typing import Dict, List


class NegationAwareAspectAnalyzer:
    """Extracts clause-level polarity with negation scope inversion."""

    POSITIVE = {"great", "excellent", "fast", "clean", "reliable", "helpful", "love", "smooth"}
    NEGATIVE = {"slow", "broken", "terrible", "buggy", "crash", "poor", "bad", "awful"}
    NEGATORS = {"not", "never", "no", "hardly", "without", "cannot", "isn't", "wasn't", "don't"}

    def score_text(self, text: str) -> float:
        tokens = re.findall(r"[a-z']+", text.lower())
        score = 0.0
        negate_window = 0
        for tok in tokens:
            if tok in self.NEGATORS:
                negate_window = 3
                continue
            pol = 1.0 if tok in self.POSITIVE else (-1.0 if tok in self.NEGATIVE else 0.0)
            if pol != 0.0:
                score += -pol if negate_window > 0 else pol
            if negate_window > 0:
                negate_window -= 1
        return score

    def analyze_aspects(self, text: str, aspects: List[str]) -> Dict[str, float]:
        clauses = re.split(r"[.,;!]| but | however ", text, flags=re.IGNORECASE)
        results: Dict[str, float] = {}
        for aspect in aspects:
            matched = [c for c in clauses if aspect.lower() in c.lower()]
            results[aspect] = sum(self.score_text(c) for c in matched) if matched else 0.0
        return results
