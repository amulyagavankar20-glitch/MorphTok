"""Aggregate completed encoder ablation runs into a generated Markdown report."""

import argparse
import json
import random
import statistics
from pathlib import Path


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


def paired_bootstrap_interval(differences, iterations=10_000, seed=20261216):
    if not differences:
        raise ValueError("at least one paired difference is required")
    rng = random.Random(seed)
    means = [
        statistics.mean(rng.choices(differences, k=len(differences)))
        for _ in range(iterations)
    ]
    means.sort()
    low = means[int(0.025 * iterations)]
    high = means[min(iterations - 1, int(0.975 * iterations))]
    return low, high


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

    comparison_intervals = {}
    for metric in METRICS:
        for comparator in ("E2", "E1"):
            differences = [
                values["E3"]["validation"][metric][index]
                - values[comparator]["validation"][metric][index]
                for index in range(len(seeds))
            ]
            interval = paired_bootstrap_interval(
                differences, bootstrap_iterations,
                seed=20261216 + len(comparison_intervals),
            )
            comparison_intervals[(metric, comparator)] = (
                statistics.mean(differences), interval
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
        "Intervals are paired bootstrap percentile 95% intervals across seeds. "
        "A difference is marked significant only when its interval excludes zero.",
        "",
        "| Difference | Metric | Mean difference | Paired bootstrap 95% interval | Significant |",
        "|---|---|---:|---:|---|",
    ])
    for metric in METRICS:
        for comparator in ("E2", "E1"):
            mean_difference, (low, high) = comparison_intervals[(metric, comparator)]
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
        "## Interpretation and caveats",
        "",
        "E0 is untouched XLM-R with its original tokenizer. E1 uses the original "
        "tokenizer with contrastive training; E2 and E3 use the BPE and MorpheX "
        "vocabulary swaps with the same training protocol. Only an E3-minus-E2 "
        "interval excluding zero supports a tokenizer difference under this setup; "
        "an interval including zero is inconclusive.",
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
