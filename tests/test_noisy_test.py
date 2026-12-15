import random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from make_noisy_test import changed_share, noisify, row_rng

MODEL = {"kinds": {"vowels_dropped": 0.3, "letters_dropped": 0.2, "vowels_changed": 0.2,
                   "repeats_removed": 0.1, "letters_repeated": 0.1, "other": 0.1},
         "variants": {"nahi": {"nhi": 9, "ni": 1}}}
TEXT = "Mera order nahi aaya please refund kab milega"

def test_deterministic_and_rate():
    a = noisify(TEXT, MODEL, 0.5, row_rng(0, TEXT))
    assert a == noisify(TEXT, MODEL, 0.5, row_rng(0, TEXT))
    texts = [f"{TEXT} number {i}" for i in range(300)]
    noisy = [noisify(t, MODEL, 0.3, row_rng(1, t)) for t in texts]
    assert 0.2 < changed_share(texts, noisy) < 0.4

def test_structure_kept():
    for seed in range(50):
        out = noisify(TEXT, MODEL, 1.0, random.Random(seed))
        assert len(out.split()) == len(TEXT.split())
        assert out.split()[0][0] == "M" and all(w[0] == o[0].lower() or o[0] == w[0]
                                              for w, o in zip(TEXT.lower().split(), out.lower().split())
                                              if w != "nahi")

def test_recorded_variant_used():
    outs = {noisify("nahi", MODEL, 1.0, random.Random(s)) for s in range(30)}
    assert outs <= {"nhi", "ni"} and "nhi" in outs
