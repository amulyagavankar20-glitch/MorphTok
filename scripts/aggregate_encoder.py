"""Aggregate completed encoder ablation runs into a generated Markdown report."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np


CONDITIONS = ("E0", "E1", "E2", "E3")
VARIANTS = {"E1": "xlmr", "E2": "bpe", "E3": "morphex"}
METRICS = ("recall_at_5", "mrr")


def load_run(results_dir, variant, seed):
    path = Path(results_dir) / f"{variant}_seed{seed}" / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing ablation run metrics: {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("config", {}).get("seed") != seed:
        raise ValueError(f"seed mismatch in {path}")
    if result.get("variant") != variant:
        raise ValueError(f"variant mismatch in {path}")
    if not result.get("test_split_included"):
        raise ValueError(f"test evaluation is incomplete in {path}")
    return result


def load_ranks(results_dir, variant, seed, split):
    path = Path(results_dir) / f"{variant}_seed{seed}" / "predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing predictions: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    if not rows or "rank" not in rows[0]:
        raise ValueError(f"no {split} ranks in {path}; rerun with the current adapt_xlmr.py")
    rows.sort(key=lambda row: int(row["row_index"]))
    return np.array([int(row["rank"]) for row in rows])


def per_query_scores(ranks, metric):
    return (ranks <= 5).astype(float) if metric == "recall_at_5" else 1.0 / ranks


def paired_bootstrap_interval(first, second, iterations=10_000, seed=20261216):
    """Paired percentile bootstrap over queries for mean(first - second)."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("paired score arrays must be equal-length and non-empty")
    difference = first - second
    rng = np.random.default_rng(seed)
    means = np.empty(iterations)
    for start in range(0, iterations, 500):
        count = min(500, iterations - start)
        indices = rng.integers(0, len(difference), size=(count, len(difference)))
        means[start:start + count] = difference[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(difference.mean()), (float(low), float(high))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(results_dir, output_path, seeds=(42, 43, 44), bootstrap_iterations=10_000):
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("aggregation requires at least three unique seeds")
    runs = {
        (variant, seed): load_run(results_dir, variant, seed)
        for variant in VARIANTS.values()
        for seed in seeds
    }

    values = {condition: {"validation": {}, "test": {}} for condition in CONDITIONS}
    parameter_counts = {"E0": [0 for _ in seeds]}
    for seed in seeds:
        run = runs[("xlmr", seed)]
        for split in ("validation", "test"):
            metrics_split = "val" if split == "validation" else "test"
            baseline = run["retrieval"]["untouched_xlmr"][metrics_split]
            for metric in METRICS:
                values["E0"][split].setdefault(metric, []).append(baseline[metric])

    for condition, variant in VARIANTS.items():
        parameter_counts[condition] = []
        for seed in seeds:
            run = runs[(variant, seed)]
            parameter_counts[condition].append(
                run["training"]["trainable_parameters"]
            )
            for split in ("validation", "test"):
                metrics_split = "val" if split == "validation" else "test"
                adapted = run["retrieval"]["adapted"][metrics_split]
                for metric in METRICS:
                    values[condition][split].setdefault(metric, []).append(adapted[metric])

    for condition, counts in parameter_counts.items():
        if len(set(counts)) != 1:
            raise ValueError(f"trainable-parameter count varies across seeds for {condition}")

    comparison_intervals = {"validation": {}, "test": {}}
    for split, ranks_split in (("validation", "val"), ("test", "test")):
        ranks = {
            condition: [
                load_ranks(results_dir, VARIANTS[condition], seed, ranks_split)
                for seed in seeds
            ]
            for condition in VARIANTS
        }
        for metric in METRICS:
            scores = {
                condition: np.mean(
                    [per_query_scores(seed_ranks, metric) for seed_ranks in ranks[condition]],
                    axis=0,
                )
                for condition in VARIANTS
            }
            for index, comparator in enumerate(("E2", "E1")):
                comparison_intervals[split][(metric, comparator)] = paired_bootstrap_interval(
                    scores["E3"], scores[comparator], bootstrap_iterations,
                    seed=20261216 + index,
                )

    lines = [
        "# Encoder ablation results",
        "",
        "Generated from `results/{xlmr,bpe,morphex}_seed{42,43,44}/metrics.json` by "
        "`scripts/aggregate_encoder.py`. The test split was evaluated after all "
        "validation runs completed; test metrics are descriptive and were not used "
        "for tuning.",
        "",
        "## Validation",
        "",
        "| Condition | Trainable parameters | Recall@5 (mean +/- SD) | MRR (mean +/- SD) |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        recall_mean, recall_sd = mean_sd(values[condition]["validation"]["recall_at_5"])
        mrr_mean, mrr_sd = mean_sd(values[condition]["validation"]["mrr"])
        lines.append(
            f"| {condition} | {parameter_counts[condition][0]:,} | "
            f"{recall_mean:.4f} +/- {recall_sd:.4f} | {mrr_mean:.4f} +/- {mrr_sd:.4f} |"
        )

    lines.extend([
        "",
        "## Paired validation differences",
        "",
        "Per-query paired bootstrap (10,000 resamples of validation queries, "
        "identical indices for both conditions, scores averaged over seeds); "
        "percentile 95% intervals. A difference is marked significant only when "
        "its interval excludes zero. Intervals reflect query sampling, not seed "
        "variance; see the per-seed SD in the table above.",
        "",
        "| Difference | Metric | Mean difference | Paired bootstrap 95% interval | Significant |",
        "|---|---|---:|---:|---|",
    ])
    for metric in METRICS:
        for comparator in ("E2", "E1"):
            mean_difference, (low, high) = comparison_intervals["validation"][(metric, comparator)]
            significant = "yes" if low > 0 or high < 0 else "no"
            lines.append(
                f"| E3 - {comparator} | {metric} | {mean_difference:+.4f} | "
                f"[{low:+.4f}, {high:+.4f}] | {significant} |"
            )

    lines.extend([
        "",
        "## Held-out test (final evaluation only)",
        "",
        "| Condition | Recall@5 (mean +/- SD) | MRR (mean +/- SD) |",
        "|---|---:|---:|",
    ])
    for condition in CONDITIONS:
        recall_mean, recall_sd = mean_sd(values[condition]["test"]["recall_at_5"])
        mrr_mean, mrr_sd = mean_sd(values[condition]["test"]["mrr"])
        lines.append(
            f"| {condition} | {recall_mean:.4f} +/- {recall_sd:.4f} | "
            f"{mrr_mean:.4f} +/- {mrr_sd:.4f} |"
        )

    lines.extend([
        "",
        "Test differences (descriptive, same paired bootstrap over test queries):",
        "",
        "| Difference | Metric | Mean difference | Paired bootstrap 95% interval |",
        "|---|---|---:|---:|",
    ])
    for metric in METRICS:
        for comparator in ("E2", "E1"):
            mean_difference, (low, high) = comparison_intervals["test"][(metric, comparator)]
            lines.append(
                f"| E3 - {comparator} | {metric} | {mean_difference:+.4f} | "
                f"[{low:+.4f}, {high:+.4f}] |"
            )

    lines.extend([
        "",
        "## Interpretation and caveats",
        "",
        "E0 is untouched XLM-R with its original tokenizer. E1 uses the original "
        "tokenizer with contrastive training; E2 and E3 use the BPE and MorpheX "
        "vocabulary swaps with the same training protocol. Only an E3-minus-E2 "
        "interval excluding zero supports a tokenizer difference under this setup; "
        "an interval including zero is inconclusive. E1 also trains the full original "
        "embedding matrix, so it has far more trainable parameters than E2 and E3 "
        "(see the table); E3 vs E2 is the size-matched tokenizer comparison.",
        "",
        "An earlier two-step smoke run inspected the PHINC test split before test "
        "evaluation became opt-in and before shared normalization was enforced. "
        "It was not used to select the objective or hyperparameters. Do not use "
        "test results to tune subsequent runs.",
        "",
    ])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("docs/encoder-ablation.md"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    args = parser.parse_args()
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations must be at least 100")
    report_path = aggregate(
        args.results_dir, args.output, args.seeds, args.bootstrap_iterations
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
