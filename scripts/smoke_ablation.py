"""Local end-to-end smoke run of the encoder ablation on tiny temporary slices.

Runs all three variants for 3 steps through both phases (validation, then final
test with the shared E0 baseline), then aggregates. It reads only 64-row slices
of the frozen data copied to a temporary folder; nothing is tuned or kept.

    python scripts/smoke_ablation.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix="morphex-smoke-") as temporary:
        temporary = Path(temporary)
        semantics = temporary / "semantics"
        semantics.mkdir()
        for path in sorted((ROOT / "data/frozen/semantics").glob("*.parquet")):
            pq.write_table(pq.read_table(path).slice(0, 64), semantics / path.name)
        train = temporary / "train.parquet"
        pq.write_table(
            pq.read_table(ROOT / "data/frozen/tokenizer_dev_train_only.parquet").slice(0, 256),
            train,
        )
        results = temporary / "results"
        subprocess.run([
            sys.executable, str(ROOT / "scripts/run_encoder_ablation.py"),
            "--output-root", str(temporary / "checkpoints"),
            "--results-dir", str(results),
            "--semantics-dir", str(semantics), "--train-file", str(train),
            "--max-steps", "3", "--batch-size", "8", "--max-length", "32",
        ], cwd=ROOT, check=True)
        subprocess.run([
            sys.executable, str(ROOT / "scripts/aggregate_encoder.py"),
            "--results-dir", str(results),
            "--output", str(temporary / "report.md"),
            "--bootstrap-iterations", "200",
        ], cwd=ROOT, check=True)
        report = (temporary / "report.md").read_text(encoding="utf-8")
        assert "| E3 - E2 | mrr |" in report
        print("SMOKE OK: 9 runs, test extension, aggregation")


if __name__ == "__main__":
    main()
