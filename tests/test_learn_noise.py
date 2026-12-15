import json, subprocess, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from learn_noise import aligned, kind

SCRIPT = Path(__file__).parents[1] / "scripts" / "learn_noise.py"

def test_kinds():
    assert kind("hamesha", "hmsh") == "vowels_dropped"
    assert kind("please", "pls") == "vowels_dropped"
    assert kind("please", "plz") == "other"
    assert kind("kahaan", "kha") == "letters_dropped"
    assert kind("so", "sooo") == "letters_repeated"
    assert kind("sooo", "so") == "repeats_removed"
    assert kind("kya", "kia") == "vowels_changed"
    assert kind("hai", "hh") == "other"

def test_alignment_ignores_punctuation():
    got = list(aligned("Abhi abhi to Kashmir hai .....thoda wakt Dena",
                       "Abhi abhi toh Kashmir hai, thoda waqt dena."))
    assert ("toh", "to") in got and ("waqt", "wakt") in got and len(got) == 8

def test_script(tmp_path):
    rows = [("aap kha ho yaar", "aap kahaan ho yaar")] * 3
    pq.write_table(pa.table({"noisy_text": [r[0] for r in rows], "normalized_text": [r[1] for r in rows]}),
                   tmp_path / "t.parquet")
    r = subprocess.run([sys.executable, SCRIPT, "--pairs", tmp_path / "t.parquet", "--out", tmp_path / "m.json"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["variants"] == {"kahaan": {"kha": 3}} and m["change_rate"] == 0.25
