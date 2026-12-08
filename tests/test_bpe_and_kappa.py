from src.domain_extensions.annotator_agreement import cohens_kappa
from src.domain_extensions.bpe_tokenizer import SimpleBPETokenizer


def test_bpe_learns_frequent_subwords():
    tok = SimpleBPETokenizer()
    merges = tok.train(["low lower lowest", "low lower", "low"], num_merges=4)
    assert len(merges) == 4
    encoded = tok.encode_word("lowest")
    assert len(encoded) < len("lowest") + 1


def test_cohens_kappa():
    assert cohens_kappa(["pos", "neg", "pos", "neg"], ["pos", "neg", "pos", "neg"]) == 1.0
    k = cohens_kappa(["pos", "pos", "neg", "neg"], ["pos", "neg", "neg", "neg"])
    assert 0.4 <= k <= 0.6
