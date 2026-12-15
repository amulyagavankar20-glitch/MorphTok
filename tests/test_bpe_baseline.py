import json, os, random, subprocess, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parents[1]))
from morphex import bpe

SCRIPT = Path(__file__).parents[1] / "scripts" / "train_bpe_baseline.py"

def test_same_input_same_tokenizer(tmp_path):
    rng = random.Random(0)
    syl = ["ka", "ra", "na", "hai", "gi", "ta", "mo", "bhi", "sha", "do", "ing", "ed"]
    lines = [" ".join("".join(rng.choices(syl, k=rng.randint(1, 4))) for _ in range(8))
             for _ in range(3000)]
    for name, part in [("tokenizer_dev_train_only", lines), ("corpus_val", lines[:200])]:
        pq.write_table(pa.table({"text": part}), tmp_path / f"{name}.parquet")
    runs = []
    for seed, out in enumerate(("a", "b", "c")):
        r = subprocess.run([sys.executable, SCRIPT, "--frozen", tmp_path, "--out", tmp_path/out,
                            "--vocab-size", "300"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": str(seed)})
        assert r.returncode == 0, r.stderr
        runs.append(json.loads((tmp_path/out/"metrics.json").read_text()))
    assert len({m["tokenizer_sha256"] for m in runs}) == 1
    assert runs[0]["corpus_val"]["tokens_per_word"] >= 1


def reference(counts, vocab_size):
    """Slow textbook BPE that recounts every pair after each merge."""
    words = {w: list(w[:-1]) + [w[-1] + bpe.END] for w in counts}
    size = len({s for p in words.values() for s in p}) + len(bpe.SPECIALS)
    merges = []
    while size < vocab_size:
        stats = {}
        for w, p in words.items():
            for pair in zip(p, p[1:]):
                stats[pair] = stats.get(pair, 0) + counts[w]
        if not stats:
            break
        best = min(stats, key=lambda q: (-stats[q], q))
        if stats[best] < 2:
            break
        merges.append(best)
        size += 1
        words = {w: bpe._merge(p, *best) for w, p in words.items()}
    return merges

def test_matches_textbook_bpe_and_respects_boundaries():
    rng = random.Random(1)
    counts = {"".join(rng.choices("abcd", k=rng.randint(1, 8))): rng.randint(1, 20)
              for _ in range(400)}
    assert bpe.train(counts, 120).merges == reference(counts, 120)

    cut = lambda w: [w[:2], w[2:]]
    tok = bpe.train(counts, 120, segment=cut)
    for w in counts:
        pos = 0
        for t in tok.tokenize_word(w):
            end = pos + len(t.removesuffix(bpe.END))
            assert not pos < 2 < end, (w, t)
            pos = end

def test_devanagari_words_stay_whole():
    assert bpe.split_words("घर, ok!!") == ["घर", ",", "ok", "!!"]

def test_tokenize_normalizes_case_and_devanagari():
    tok = bpe.train({"main": 5, "ghar": 5}, vocab_size=100)
    assert tok.tokenize("MAIN ghar") == tok.tokenize("मैं घर")
    assert bpe.UNK not in tok.tokenize("मैं घर")

def test_unsupported_devanagari_becomes_unknown_without_aborting_sentence():
    tok = bpe.train({"main": 5, "ghar": 5}, vocab_size=100)
    tokens = tok.tokenize("मैं ॐ घर")
    assert bpe.UNK in tokens
    assert tokens[-1] == "ghar</w>"

def test_morphex_is_repeatable(tmp_path):
    lines = ["kar karna karte karta karti bolna bolte bolta talk talking"] * 50
    for name in ("tokenizer_dev_train_only", "corpus_val"):
        pq.write_table(pa.table({"text": lines}), tmp_path / f"{name}.parquet")
    hashes = set()
    for seed in "12":
        r = subprocess.run([sys.executable, SCRIPT, "--frozen", tmp_path, "--out", tmp_path/seed,
                            "--vocab-size", "200", "--morphex"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": seed})
        assert r.returncode == 0, r.stderr
        hashes.add(json.loads((tmp_path/seed/"metrics.json").read_text())["tokenizer_sha256"])
        saved = json.loads((tmp_path/seed/"tokenizer.json").read_text())
        assert "karta</w>" not in saved["vocab"]          # no merge across the split
    assert len(hashes) == 1
