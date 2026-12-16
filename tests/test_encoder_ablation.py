import csv
import json

import numpy as np
from types import SimpleNamespace

from scripts.aggregate_encoder import aggregate, paired_bootstrap_interval, per_query_scores
from scripts.run_encoder_ablation import run_ablation


def test_ablation_runner_finishes_all_validation_before_test(tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)

    args = SimpleNamespace(
        adapt_script=tmp_path / "adapt_xlmr.py",
        output_root=tmp_path / "checkpoints",
        results_dir=tmp_path / "results",
        bpe_tokenizer=tmp_path / "bpe.json",
        morphex_tokenizer=tmp_path / "morphex.json",
        base_model=None,
        max_steps=3,
        batch_size=4,
        learning_rate=2e-5,
        temperature=0.05,
        unfreeze_last_layers=1,
        max_length=32,
        seeds=[42, 43, 44],
        repository_root=tmp_path,
    )
    run_ablation(args, runner=fake_run)

    assert len(calls) == 18
    assert all("--evaluate-test" not in command for command in calls[:9])
    assert all("--evaluate-test" in command for command in calls[9:])
    assert calls[0][calls[0].index("--variant") + 1] == "xlmr"
    assert calls[0][calls[0].index("--seed") + 1] == "42"
    assert calls[0][calls[0].index("--unfreeze-last-layers") + 1] == "1"
    assert "--baseline-metrics" not in calls[9]
    assert calls[10][calls[10].index("--baseline-metrics") + 1] == str(
        tmp_path / "checkpoints" / "xlmr_seed42" / "metrics.json"
    )


def _write_run(path, variant, seed, score, parameters, ranks=None):
    path.mkdir(parents=True, exist_ok=True)
    ranks = ranks if ranks is not None else [1, 2, 7, 1, 3, 9, 1, 2]
    with (path / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "split", "row_index", "gold_label", "predicted_label", "confidence", "rank"))
        writer.writeheader()
        for split in ("val", "test"):
            for index, rank in enumerate(ranks):
                writer.writerow({"split": split, "row_index": index, "gold_label": index,
                                 "predicted_label": index, "confidence": "0.5", "rank": rank})
    metrics = {
        "variant": variant,
        "config": {"seed": seed},
        "training": {"trainable_parameters": parameters},
        "test_split_included": True,
        "retrieval": {
            "untouched_xlmr": {
                split: {"recall_at_5": 0.4, "mrr": 0.3}
                for split in ("val", "test")
            },
            "adapted": {
                split: {"recall_at_5": score, "mrr": score - 0.1}
                for split in ("val", "test")
            },
        },
    }
    (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_aggregate_generates_seeded_validation_and_test_report(tmp_path):
    results = tmp_path / "results"
    for seed, score_delta in ((42, 0.0), (43, 0.01), (44, -0.01)):
        for variant, base, parameters in (
            ("xlmr", 0.5, 1_000),
            ("bpe", 0.6, 2_000),
            ("morphex", 0.65, 2_500),
        ):
            _write_run(
                results / f"{variant}_seed{seed}",
                variant,
                seed,
                base + score_delta,
                parameters,
            )

    output = tmp_path / "encoder-ablation.md"
    aggregate(results, output, bootstrap_iterations=500)
    report = output.read_text(encoding="utf-8")

    assert "| E3 - E2 | recall_at_5 |" in report
    assert "| E3 - E1 | mrr |" in report
    assert "2,500" in report
    assert "Held-out test (final evaluation only)" in report
    assert "earlier two-step smoke run" in report


def test_paired_bootstrap_is_deterministic_and_paired():
    first = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    second = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    one = paired_bootstrap_interval(first, second, iterations=1000)
    two = paired_bootstrap_interval(first, second, iterations=1000)

    assert one == two
    assert one[0] == 0.375
    assert 0 < one[1][0] <= one[1][1]
    flat = paired_bootstrap_interval(first, first, iterations=1000)
    assert flat == (0.0, (0.0, 0.0))


def test_per_query_scores_from_ranks():
    ranks = np.array([1, 2, 5, 6])
    assert per_query_scores(ranks, "recall_at_5").tolist() == [1, 1, 1, 0]
    assert per_query_scores(ranks, "mrr").tolist() == [1, 0.5, 0.2, 1 / 6]
