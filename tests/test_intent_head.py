import csv
import json
from types import SimpleNamespace

import numpy as np
import torch

from scripts.aggregate_intent import aggregate, paired_bootstrap_interval
from scripts.intent_head import (
    SEEDS,
    TEST_SPLITS,
    embed_texts,
    few_shot_indices,
    load_or_create_embeddings,
    run_experiments,
    synthetic_embeddings,
)


def _synthetic_data():
    embeddings, labels = synthetic_embeddings(seed=11, rows=20)
    hashes = {
        split: f"synthetic-{split}"
        for split in labels
    }
    return embeddings, labels, hashes


def test_few_shot_sampling_is_seeded_and_capped_per_intent():
    labels = ["a"] * 7 + ["b"] * 6 + ["c"] * 7
    classes = ("a", "b", "c")

    first = few_shot_indices(labels, classes, 5, 42)
    repeated = few_shot_indices(labels, classes, 5, 42)
    larger = few_shot_indices(labels, classes, 10, 42)

    assert first.tolist() == repeated.tolist()
    assert len(first) == 15
    assert len(larger) == 20
    assert len(few_shot_indices(labels, classes, None, 42)) == 20


def test_embedding_cache_reuses_vectors_and_invalidates_changed_input(tmp_path):
    calls = []

    def embed():
        calls.append(True)
        return np.ones((3, 4), dtype=np.float32)

    args = (
        tmp_path, "checkpoint-hash", "morphex", "train",
        "input-hash", 3, "tokenizer-hash", 128,
    )
    first = load_or_create_embeddings(*args, embed)
    second = load_or_create_embeddings(*args, embed)
    changed = load_or_create_embeddings(
        tmp_path, "checkpoint-hash", "morphex", "train",
        "new-input-hash", 3, "tokenizer-hash", 128, embed,
    )

    assert len(calls) == 2
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(changed, first)
    assert (tmp_path / "checkpoint-hash" / "morphex" / "train.npy").is_file()


def test_embeddings_are_mean_pooled_without_gradients():
    class TinyTokenizer:
        ids = {"[PAD]": 0}

        def encode(self, text, max_length):
            del text, max_length
            return [2, 3]

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(5, 3)

        def forward(self, input_ids, attention_mask):
            del attention_mask
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    model = TinyModel()
    vectors = embed_texts(
        model, ["sample one", "sample two"], TinyTokenizer(), True,
        batch_size=2, max_length=8, device=torch.device("cpu"),
    )

    assert vectors.shape == (2, 3)
    assert np.isfinite(vectors).all()
    assert model.embedding.weight.grad is None


def test_linear_head_metrics_and_text_free_predictions(tmp_path):
    embeddings, labels, hashes = _synthetic_data()
    run_experiments(
        embeddings, labels, hashes, "synthetic", "synthetic-checkpoint",
        "morphex", tmp_path,
    )

    result_dir = tmp_path / "morphex_5_seed42"
    metrics = json.loads(
        (result_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["validation_selection"]["temperature"] > 0
    assert set(metrics["test_metrics"]) == set(TEST_SPLITS)
    for split_metrics in metrics["test_metrics"].values():
        assert {"accuracy", "macro_f1", "ece", "accuracy_at_confidence"} <= set(
            split_metrics
        )
        assert set(split_metrics["accuracy_at_confidence"]) == {"0.5", "0.7", "0.9"}

    with (result_dir / "predictions.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        assert set(reader.fieldnames) == {
            "split", "row_index", "gold", "predicted", "confidence"
        }
        rows = list(reader)
    assert len(rows) == sum(len(labels[split]) for split in TEST_SPLITS)
    assert {row["split"] for row in rows} == set(TEST_SPLITS)
    assert "text" not in reader.fieldnames


def test_bootstrap_uses_paired_scores_and_actual_point_estimate():
    first_bootstrap = np.asarray([[0.2, 0.4, 0.6], [0.3, 0.5, 0.7]])
    second_bootstrap = np.asarray([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    point, interval = paired_bootstrap_interval(
        first_bootstrap,
        second_bootstrap,
        first_point_values=[0.8, 0.6],
        second_point_values=[0.4, 0.2],
    )

    assert point == 0.4
    np.testing.assert_allclose(interval, (0.1, 0.1))


def test_aggregate_generates_mean_sd_and_paired_test_report(tmp_path):
    embeddings, labels, hashes = _synthetic_data()
    for variant in ("xlmr", "bpe", "morphex"):
        run_experiments(
            embeddings, labels, hashes, f"synthetic-{variant}",
            f"checkpoint-{variant}", variant, tmp_path,
        )

    output = tmp_path / "intent-results.md"
    aggregate(
        tmp_path,
        output,
        seeds=SEEDS,
        bootstrap_resamples=100,
        bootstrap_seed=12,
    )
    report = output.read_text(encoding="utf-8")

    assert "Per-seed metrics: mean +/- SD" in report
    assert "Paired bootstrap differences" in report
    assert "morphex - bpe" in report
    assert "morphex - xlmr" in report
    assert "inconclusive" in report
