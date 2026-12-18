"""Aggregate intent-head runs and paired-bootstrap the held-out test differences."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

if __package__:
    from .intent_head import (
        CONFIDENCE_THRESHOLDS,
        REGIMES,
        SEEDS,
        TEST_SPLITS,
        VARIANTS,
        classification_metrics,
    )
else:
    from intent_head import (
        CONFIDENCE_THRESHOLDS,
        REGIMES,
        SEEDS,
        TEST_SPLITS,
        VARIANTS,
        classification_metrics,
    )

COMPARISONS = (("morphex", "bpe"), ("morphex", "xlmr"))
BOOTSTRAP_METRICS = (
    "accuracy",
    "macro_f1",
    "ece",
    *(f"accuracy_at_{threshold:.1f}" for threshold in CONFIDENCE_THRESHOLDS),
    *(f"coverage_at_{threshold:.1f}" for threshold in CONFIDENCE_THRESHOLDS),
)


def flatten_metrics(metrics):
    flattened = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ece": metrics["ece"],
    }
    for threshold, values in metrics["accuracy_at_confidence"].items():
        flattened[f"accuracy_at_{threshold}"] = values["accuracy"]
        flattened[f"coverage_at_{threshold}"] = values["coverage"]
    return flattened


def load_predictions(path):
    expected_columns = {
        "split", "row_index", "gold", "predicted", "confidence"
    }
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != expected_columns:
            raise ValueError(
                f"{path}: predictions must contain only {sorted(expected_columns)}"
            )
        rows = list(reader)
    split_rows = {}
    for split in TEST_SPLITS:
        rows_for_split = [row for row in rows if row["split"] == split]
        rows_for_split.sort(key=lambda row: int(row["row_index"]))
        if not rows_for_split:
            raise ValueError(f"{path}: missing predictions for {split}")
        indices = [int(row["row_index"]) for row in rows_for_split]
        if indices != list(range(len(indices))):
            raise ValueError(f"{path}: {split} row indices are not contiguous from zero")
        try:
            confidence = np.asarray(
                [float(row["confidence"]) for row in rows_for_split],
                dtype=np.float64,
            )
        except ValueError as error:
            raise ValueError(f"{path}: invalid confidence in {split}") from error
        if (
            not np.isfinite(confidence).all()
            or np.any(confidence < 0.0)
            or np.any(confidence > 1.0)
        ):
            raise ValueError(f"{path}: confidence outside [0, 1] in {split}")
        split_rows[split] = {
            "row_index": indices,
            "gold": np.asarray([row["gold"] for row in rows_for_split]),
            "predicted": np.asarray([row["predicted"] for row in rows_for_split]),
            "confidence": confidence,
        }
    unexpected_splits = {row["split"] for row in rows} - set(TEST_SPLITS)
    if unexpected_splits:
        raise ValueError(f"{path}: unexpected prediction splits {sorted(unexpected_splits)}")
    return split_rows


def load_runs(results_dir, seeds=SEEDS):
    results_dir = Path(results_dir)
    runs = {}
    for variant in VARIANTS:
        for regime in REGIMES:
            for seed in seeds:
                run_dir = results_dir / f"{variant}_{regime}_seed{seed}"
                metrics_path = run_dir / "metrics.json"
                predictions_path = run_dir / "predictions.csv"
                if not metrics_path.is_file():
                    raise FileNotFoundError(f"missing intent metrics: {metrics_path}")
                if not predictions_path.is_file():
                    raise FileNotFoundError(f"missing intent predictions: {predictions_path}")
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if (
                    metrics.get("variant") != variant
                    or metrics.get("regime") != regime
                    or metrics.get("seed") != seed
                ):
                    raise ValueError(f"run metadata does not match directory: {run_dir}")
                if set(metrics.get("test_metrics", {})) != set(TEST_SPLITS):
                    raise ValueError(f"test metrics are incomplete in {metrics_path}")
                runs[(variant, regime, seed)] = {
                    "metrics": metrics,
                    "predictions": load_predictions(predictions_path),
                }
    return runs


def metrics_from_bootstrap_samples(gold, predicted, confidence, classes, indices):
    label_ids = {label: index for index, label in enumerate(classes)}
    gold_ids = np.asarray([label_ids[label] for label in gold], dtype=np.int64)
    predicted_ids = np.asarray(
        [label_ids[label] for label in predicted], dtype=np.int64
    )
    sampled_gold = gold_ids[indices]
    sampled_predicted = predicted_ids[indices]
    sampled_confidence = confidence[indices]
    correct = sampled_gold == sampled_predicted
    count, row_count = indices.shape
    results = {
        "accuracy": correct.mean(axis=1),
        "macro_f1": np.zeros(count, dtype=np.float64),
    }

    for class_id in range(len(classes)):
        true_class = sampled_gold == class_id
        predicted_class = sampled_predicted == class_id
        true_positive = (true_class & predicted_class).sum(axis=1)
        denominator = (
            2 * true_positive
            + (predicted_class & ~true_class).sum(axis=1)
            + (true_class & ~predicted_class).sum(axis=1)
        )
        class_f1 = np.divide(
            2.0 * true_positive,
            denominator,
            out=np.zeros(count, dtype=np.float64),
            where=denominator > 0,
        )
        results["macro_f1"] += class_f1 / len(classes)

    bin_indices = np.minimum(
        (sampled_confidence * 15).astype(np.int64), 14
    )
    ece = np.zeros(count, dtype=np.float64)
    for bin_index in range(15):
        in_bin = bin_indices == bin_index
        bin_count = in_bin.sum(axis=1)
        accuracy_sum = (correct & in_bin).sum(axis=1)
        confidence_sum = (sampled_confidence * in_bin).sum(axis=1)
        accuracy_mean = np.divide(
            accuracy_sum,
            bin_count,
            out=np.zeros(count, dtype=np.float64),
            where=bin_count > 0,
        )
        confidence_mean = np.divide(
            confidence_sum,
            bin_count,
            out=np.zeros(count, dtype=np.float64),
            where=bin_count > 0,
        )
        ece += (bin_count / row_count) * np.abs(accuracy_mean - confidence_mean)
    results["ece"] = ece

    for threshold in CONFIDENCE_THRESHOLDS:
        selected = sampled_confidence >= threshold
        selected_count = selected.sum(axis=1)
        results[f"coverage_at_{threshold:.1f}"] = selected_count / row_count
        results[f"accuracy_at_{threshold:.1f}"] = np.divide(
            (correct & selected).sum(axis=1),
            selected_count,
            out=np.full(count, np.nan, dtype=np.float64),
            where=selected_count > 0,
        )
    return results


def paired_bootstrap_interval(
    first_values,
    second_values,
    first_point_values,
    second_point_values,
):
    differences = np.asarray(first_values, dtype=np.float64) - np.asarray(
        second_values, dtype=np.float64
    )
    if differences.ndim != 2 or differences.shape[0] < 1:
        raise ValueError("paired bootstrap values must have seed-by-resample shape")
    if np.shape(first_values) != np.shape(second_values):
        raise ValueError("paired bootstrap arrays must have matching shapes")
    iterations = differences.shape[1]
    if iterations < 1:
        raise ValueError("paired bootstrap needs at least one resample")
    first_point_values = np.asarray(first_point_values, dtype=np.float64)
    second_point_values = np.asarray(second_point_values, dtype=np.float64)
    if (
        first_point_values.shape != (differences.shape[0],)
        or second_point_values.shape != (differences.shape[0],)
    ):
        raise ValueError("point estimates must contain one value per seed")
    valid = np.isfinite(differences)
    valid_counts = valid.sum(axis=0)
    means = np.divide(
        np.nansum(differences, axis=0),
        valid_counts,
        out=np.full(iterations, np.nan, dtype=np.float64),
        where=valid_counts > 0,
    )
    usable = means[np.isfinite(means)]
    if not len(usable):
        return None, None
    point_differences = first_point_values - second_point_values
    point = (
        float(np.nanmean(point_differences))
        if np.isfinite(point_differences).any()
        else None
    )
    low, high = np.percentile(usable, [2.5, 97.5])
    return point, (float(low), float(high))


def mean_sd(values):
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None, None
    return (
        statistics.mean(valid),
        statistics.stdev(valid) if len(valid) > 1 else 0.0,
    )


def format_mean_sd(values):
    mean, deviation = mean_sd(values)
    if mean is None:
        return "NA"
    return f"{mean:.3f} +/- {deviation:.3f}"


def aggregate(
    results_dir,
    output_path="docs/intent-results.md",
    seeds=SEEDS,
    bootstrap_resamples=10_000,
    bootstrap_seed=20261219,
):
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("aggregation requires at least three unique seeds")
    if bootstrap_resamples < 100:
        raise ValueError("bootstrap_resamples must be at least 100")
    runs = load_runs(results_dir, seeds)
    metric_values = {}
    point_metrics = {}
    class_sets = {}

    for regime in REGIMES:
        for split in TEST_SPLITS:
            reference = runs[("xlmr", regime, seeds[0])]["predictions"][split]
            row_count = len(reference["gold"])
            for seed in seeds:
                for variant in VARIANTS:
                    run = runs[(variant, regime, seed)]
                    prediction = run["predictions"][split]
                    if len(prediction["gold"]) != row_count:
                        raise ValueError(
                            f"row count mismatch for {variant}/{regime}/{seed}/{split}"
                        )
                    if prediction["row_index"] != reference["row_index"]:
                        raise ValueError(f"row indices differ for {split}")
                    if not np.array_equal(prediction["gold"], reference["gold"]):
                        raise ValueError(f"gold labels differ for {variant}/{split}")
                    classes = tuple(run["metrics"]["classes"])
                    if classes != tuple(runs[("xlmr", regime, seed)]["metrics"]["classes"]):
                        raise ValueError(f"class sets differ across variants for {regime}/{seed}")
                    class_sets[(regime, split)] = classes
                    point_metrics[(variant, regime, seed, split)] = flatten_metrics(
                        classification_metrics(
                            prediction["gold"],
                            prediction["predicted"],
                            prediction["confidence"],
                            classes,
                        )
                    )

            rng = np.random.default_rng(
                bootstrap_seed
                + list(REGIMES).index(regime) * 100
                + TEST_SPLITS.index(split)
            )
            sample_indices = rng.integers(
                0, row_count, size=(bootstrap_resamples, row_count)
            )
            for variant in VARIANTS:
                for seed in seeds:
                    prediction = runs[(variant, regime, seed)]["predictions"][split]
                    metric_values[(variant, regime, seed, split)] = (
                        metrics_from_bootstrap_samples(
                            prediction["gold"],
                            prediction["predicted"],
                            prediction["confidence"],
                            class_sets[(regime, split)],
                            sample_indices,
                        )
                    )

    differences = {}
    for regime in REGIMES:
        for split in TEST_SPLITS:
            for first_variant, second_variant in COMPARISONS:
                for metric in BOOTSTRAP_METRICS:
                    first = np.stack([
                        metric_values[(first_variant, regime, seed, split)][metric]
                        for seed in seeds
                    ])
                    second = np.stack([
                        metric_values[(second_variant, regime, seed, split)][metric]
                        for seed in seeds
                    ])
                    first_points = [
                        point_metrics[(first_variant, regime, seed, split)][metric]
                        for seed in seeds
                    ]
                    second_points = [
                        point_metrics[(second_variant, regime, seed, split)][metric]
                        for seed in seeds
                    ]
                    first_points = np.asarray([
                        np.nan if value is None else value for value in first_points
                    ])
                    second_points = np.asarray([
                        np.nan if value is None else value for value in second_points
                    ])
                    point, interval = paired_bootstrap_interval(
                        first, second, first_points, second_points
                    )
                    differences[
                        (regime, split, first_variant, second_variant, metric)
                    ] = (point, interval)

    lines = [
        "# Intent-head results",
        "",
        "Generated by `scripts/aggregate_intent.py` from "
        "`results/intent/<variant>_<regime>_seed<N>/`. No test split is used to "
        "select C or fit the temperature; these scores and intervals are held-out "
        "evaluation only.",
        "",
        "The table reports mean +/- sample SD across head-subset seeds 42/43/44. "
        "ECE uses 15 equal-width confidence bins. Accuracy at a confidence "
        "threshold is conditional on retained examples; coverage is the retained "
        "fraction.",
        "",
        "## Per-seed metrics: mean +/- SD",
        "",
        "| Variant | Examples/intent | Test split | Accuracy | Macro-F1 | ECE | "
        "Acc@0.5 (coverage) | Acc@0.7 (coverage) | Acc@0.9 (coverage) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        for regime in REGIMES:
            for split in TEST_SPLITS:
                values = {
                    metric: [
                        point_metrics[(variant, regime, seed, split)].get(metric)
                        for seed in seeds
                    ]
                    for metric in BOOTSTRAP_METRICS
                }
                threshold_cells = []
                for threshold in CONFIDENCE_THRESHOLDS:
                    accuracy = format_mean_sd(
                        values[f"accuracy_at_{threshold:.1f}"]
                    )
                    coverage = format_mean_sd(
                        values[f"coverage_at_{threshold:.1f}"]
                    )
                    threshold_cells.append(f"{accuracy} ({coverage})")
                lines.append(
                    f"| {variant} | {regime} | {split} | "
                    f"{format_mean_sd(values['accuracy'])} | "
                    f"{format_mean_sd(values['macro_f1'])} | "
                    f"{format_mean_sd(values['ece'])} | "
                    + " | ".join(threshold_cells)
                    + " |"
                )

    lines.extend([
        "",
        "## Paired bootstrap differences",
        "",
        f"Paired percentile bootstrap over test rows ({bootstrap_resamples:,} "
        "resamples; identical row indices across variants and seeds). Each "
        "difference is MorpheX minus the comparator, averaged over head seeds. "
        "Positive accuracy/Macro-F1 differences favor MorpheX; negative ECE "
        "differences favor MorpheX calibration. Intervals containing zero are "
        "**inconclusive**.",
        "",
        "| Regime | Test split | Difference | Metric | Mean difference | 95% interval | Interpretation |",
        "|---:|---|---|---|---:|---:|---|",
    ])
    for regime in REGIMES:
        for split in TEST_SPLITS:
            for first_variant, second_variant in COMPARISONS:
                for metric in BOOTSTRAP_METRICS:
                    point, interval = differences[
                        (regime, split, first_variant, second_variant, metric)
                    ]
                    if point is None or interval is None:
                        point_text, interval_text, status = "NA", "NA", "inconclusive"
                    else:
                        low, high = interval
                        status = (
                            "inconclusive"
                            if low <= 0.0 <= high
                            else "interval excludes zero"
                        )
                        point_text = f"{point:+.4f}"
                        interval_text = f"[{low:+.4f}, {high:+.4f}]"
                    lines.append(
                        f"| {regime} | {split} | {first_variant} - {second_variant} | "
                        f"{metric} | {point_text} | {interval_text} | {status} |"
                    )

    lines.extend([
        "",
        "Few-shot regimes sample up to the requested number of rows per intent "
        "from `train.parquet`; the validation split alone selects C and the "
        "temperature. Clean test, realistic-noise test, and heavy-noise test are "
        "never used for training or model selection.",
        "",
    ])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/intent"))
    parser.add_argument("--output", type=Path, default=Path("docs/intent-results.md"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261219)
    args = parser.parse_args()
    report_path = aggregate(
        args.results_dir,
        args.output,
        args.seeds,
        args.bootstrap_resamples,
        args.bootstrap_seed,
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
