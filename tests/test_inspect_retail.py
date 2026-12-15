import csv, subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "inspect_retail.py"

def test_reports_leakage(tmp_path):
    def write(name, rows):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text", "intent"])
            w.writerows(rows)
    base = [("mera order kab aayega", "track_order"), ("order cancel kar do", "cancel_order"),
            ("refund kab milega", "refund_status"), ("payment fail ho gaya", "payment_issue")]
    write("train.csv", base * 5)
    write("test.csv", [("mera order kab aayega bhai", "track_order"),   # near copy
                       ("kuch aur hi baat hai yaar", "other")])
    r = subprocess.run([sys.executable, SCRIPT, "--path", tmp_path], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "near-duplicate (>= 80% word overlap): 1 (50.0%)" in r.stdout, r.stdout
    assert "exact duplicates inside 16" in r.stdout
