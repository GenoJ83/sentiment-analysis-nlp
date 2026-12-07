from collections import Counter
from typing import Dict, List, Sequence, Tuple


class SimpleBPETokenizer:
    """Lightweight Byte-Pair Encoding subword vocabulary learner and encoder."""

    def __init__(self) -> None:
        self.merges: List[Tuple[str, str]] = []

    def train(self, corpus: Sequence[str], num_merges: int = 10) -> List[Tuple[str, str]]:
        words: Dict[Tuple[str, ...], int] = Counter()
        for text in corpus:
            for w in text.lower().split():
                words[tuple(list(w) + ["</w>"])] += 1
        self.merges = []
        for _ in range(num_merges):
            pairs: Dict[Tuple[str, str], int] = Counter()
            for sym_tuple, freq in words.items():
                for i in range(len(sym_tuple) - 1):
                    pairs[(sym_tuple[i], sym_tuple[i + 1])] += freq
            if not pairs:
                break
            best_pair = max(pairs.items(), key=lambda x: (x[1], x[0]))[0]
            self.merges.append(best_pair)
            merged_token = best_pair[0] + best_pair[1]
            new_words: Dict[Tuple[str, ...], int] = {}
            for sym_tuple, freq in words.items():
                out: List[str] = []
                i = 0
                while i < len(sym_tuple):
                    if i < len(sym_tuple) - 1 and (sym_tuple[i], sym_tuple[i + 1]) == best_pair:
                        out.append(merged_token)
                        i += 2
                    else:
                        out.append(sym_tuple[i])
                        i += 1
                new_words[tuple(out)] = freq
            words = new_words
        return list(self.merges)

    def encode_word(self, word: str) -> List[str]:
        tokens = list(word.lower()) + ["</w>"]
        for a, b in self.merges:
            merged = a + b
            out: List[str] = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            tokens = out
        return tokens
