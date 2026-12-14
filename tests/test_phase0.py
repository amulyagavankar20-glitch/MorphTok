import json, subprocess, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

SCRIPT = Path(__file__).parents[1] / "scripts" / "phase0_freeze.py"

def make(d):
    d.mkdir()
    w = lambda n, t: pq.write_table(pa.table(t), d / f"morphex_{n}.parquet")
    text = [f"yeh sentence number {i} hai" for i in range(5000)]
    sem = text[:500]  # overlaps the corpus on purpose
    valid = [f"validation line {i}" for i in range(2000)]
    w("corpus", {"text": text + valid + text[:100],          # last 100 repeat train rows
                 "split": ["train"]*5000 + ["validation"]*2100})
    w("language_id", {"text": [f"lid {i}" for i in range(200)], "language": ["hi"]*200})
    w("morphology", {"word": [f"ghar{'a'*(i%7+1)}{chr(97+i%26)}{chr(97+i//26%26)}" for i in range(300)] + ["घर"]*10,
                     "segmentation": ["ghar a"]*310, "language": ["hi"]*310})
    w("normalization", {"noisy_text": [f"nsy {i}" for i in range(200)], "normalized_text": ["x"]*200, "source": ["L3Cube-TN"]*200})
    w("semantics", {"hinglish": sem, "english": ["x"]*500})

def run(tmp, out, *extra):
    return subprocess.run([sys.executable, SCRIPT, "--data", tmp/"in", "--out", tmp/out, *extra],
                          capture_output=True, text=True)

def col(p, c="text"):
    return set(pq.read_table(p)[c].to_pylist())

def test_freeze(tmp_path):
    make(tmp_path / "in")
    for out in ("a", "b"):
        r = run(tmp_path, out)
        assert r.returncode == 0, r.stderr
    a, b = (json.loads((tmp_path/o/"manifest.json").read_text()) for o in "ab")
    assert a["outputs"] == b["outputs"]                       # deterministic
    assert a["morphology_counts"]["rows_roman"] == 300
    assert a["morphology_counts"]["rows_devanagari"] == 10
    f = tmp_path / "a"
    dev = col(f/"tokenizer_dev_train_only.parquet")
    assert dev
    assert not dev & {f"yeh sentence number {i} hai" for i in range(100)}                        # also in validation
    assert col(f/"corpus_test.parquet") and not col(f/"corpus_test.parquet") & col(f/"corpus_val.parquet")
    for held in ["corpus_val", "corpus_test", "semantics/val", "semantics/test"]:
        c = "hinglish" if held.startswith("sem") else "text"
        assert not dev & col(f/f"{held}.parquet", c), held    # no leakage
    assert not col(f/"morphology/train.parquet", "word") & col(f/"morphology/test.parquet", "word")
    assert run(tmp_path, "a").returncode != 0                 # locked

    parts = json.loads((f/"manifest.json").read_text())["splits"]["normalization"]
    assert all(parts.values())                                # split on text, not "source"
    r = run(tmp_path, "c", "--profile")
    assert "hi / devanagari" in r.stdout and not (tmp_path/"c").exists(), r.stderr


def test_targets_met_when_corpus_repeats(tmp_path):
    make(tmp_path / "in")
    rows = [f"line {i % 4000}" for i in range(16000)]          # every sentence 4 times
    pq.write_table(pa.table({"text": rows + [f"v {i % 1000}" for i in range(4000)],
                             "split": ["train"]*16000 + ["validation"]*4000}),
                   tmp_path / "in" / "morphex_corpus.parquet")
    (tmp_path / "cfg.json").write_text('{"dev_sample_rows": 1000, "corpus_eval_rows": 100}')
    r = run(tmp_path, "d", "--config", tmp_path / "cfg.json")
    assert r.returncode == 0, r.stderr
    c = json.loads((tmp_path/"d"/"manifest.json").read_text())["splits"]["corpus"]
    assert (c["dev_rows"], c["val_rows"], c["test_rows"]) == (1000, 100, 100)
