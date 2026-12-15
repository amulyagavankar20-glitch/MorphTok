import csv, json, subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_retail.py"

def test_cleaning(tmp_path):
    def write(name, rows):
        with open(tmp_path / "in" / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["text", "label"]); w.writerows(rows)
    (tmp_path / "in").mkdir()
    a, b = "mera order kab aayega abhi tak nahi aaya", "order cancel kar do please bhai jaldi"
    write("train.csv", [(a, "track_order"), (a, "track_order"), (b, "cancel_order"),
                        ("refund kab milega", "refund_status"), ("refund kab milega", "other")])
    write("validation.csv", [(a, "track_order"), (a + " bhai", "track_order"),   # exact, near
                             ("kuch aur hi baat hai yaar sunao", "other"),
                             ("kuch aur hi baat hai yaar sunao", "other")])      # repeat inside
    write("test.csv", [("kuch aur hi baat hai yaar sunao", "other"),             # copy of a val row
                       ("payment fail ho gaya mera", "payment_issue")])
    r = subprocess.run([sys.executable, SCRIPT, "--path", tmp_path / "in", "--out", tmp_path / "out"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["clean"] == {"train": 2, "val": 1, "test": 1}, m      # conflicting text dropped
    assert m["train_conflicting_texts_dropped"] == 1
    assert m["val_dropped"] == {"exact_copy": 1, "near_copy": 1, "duplicate_inside": 1}
