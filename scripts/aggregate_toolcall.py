"""Aggregate W5 runs and paired-bootstrap exact-match differences."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_toolcall import read_jsonl, score, summarize  # noqa: E402


VARIANTS = ("d0", "d1", "d2", "d3")
SEEDS = (42, 43, 44)
DEFAULT_SPLITS = ("test_clean", "test_realistic", "test_heavy")
METRICS = (
    "exact", "json_valid", "contract_valid", "action_acc", "tool_acc",
    "args_exact", "missing_exact", "false_call_rate",
)


def _read_predictions(path, gold_rows):
    rows = read_jsonl(path)
    if len(rows) != len(gold_rows):
        raise ValueError(f"{path} has {len(rows)} rows; expected {len(gold_rows)}")
    if [row["id"] for row in rows] != [row["id"] for row in gold_rows]:
        raise ValueError(f"prediction ids/order do not match gold file: {path}")
    return score(gold_rows, rows)


def paired_bootstrap_difference(first, second, iterations=10_000, seed=20261218):
    if iterations < 1:
        raise ValueError("bootstrap iterations must be positive")
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or not first.size:
        raise ValueError("paired arrays must be equal-length, 1D, and non-empty")
    differences = first - second
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=float)
    for start in range(0, iterations, 500):
        count = min(500, iterations - start)
        indices = rng.integers(0, differences.size, size=(count, differences.size))
        means[start:start + count] = differences[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(differences.mean()),
        "ci95": [float(low), float(high)],
        "interpretation": "inconclusive" if low <= 0 <= high else "interval excludes zero",
    }


def _mean_sd(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0


def _format_mean_sd(value):
    mean, deviation = value
    if not math.isfinite(mean):
        return "n/a"
    if not math.isfinite(deviation):
        return f"{mean:.3f}"
    return f"{mean:.3f} +/- {deviation:.3f}"


def _format_single(value):
    return "n/a" if not math.isfinite(float(value)) else f"{float(value):.3f}"


def aggregate(results_dir, data_dir, output, iterations=10_000, seeds=SEEDS):
    if iterations < 1:
        raise ValueError("bootstrap iterations must be positive")
    results_dir = Path(results_dir)
    decoder_results_dir = results_dir.parent / "decoder"
    data_dir = Path(data_dir)
    split_files = {
        split: data_dir / f"{split}.jsonl"
        for split in DEFAULT_SPLITS
    }
    human_file = Path("gold/toolcall_human.jsonl")
    if human_file.is_file():
        split_files["human"] = human_file
    for path in split_files.values():
        if not path.is_file():
            raise FileNotFoundError(f"required evaluation gold file is missing: {path}")

    gold_by_split = {name: read_jsonl(path) for name, path in split_files.items()}
    run_metrics = {}
    predictions = {}
    generation_metrics = {}
    for variant in VARIANTS:
        for seed in seeds:
            run = f"{variant}_seed{seed}"
            metrics_path = results_dir / run / "metrics.json"
            if not metrics_path.is_file():
                raise FileNotFoundError(f"run metrics are missing: {metrics_path}")
            run_metrics[(variant, seed)] = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )
            generation_path = results_dir / run / "generation_metrics.json"
            if not generation_path.is_file():
                raise FileNotFoundError(f"generation metrics are missing: {generation_path}")
            generation_metrics[(variant, seed)] = json.loads(
                generation_path.read_text(encoding="utf-8")
            )
            for split, gold_rows in gold_by_split.items():
                prediction_path = results_dir / run / "predictions" / f"{split}.jsonl"
                if not prediction_path.is_file():
                    raise FileNotFoundError(
                        f"predictions are missing: {prediction_path}"
                    )
                predictions[(variant, seed, split)] = _read_predictions(
                    prediction_path, gold_rows
                )

    reference_config_path = results_dir / "reference" / "reference_config.json"
    reference_available = reference_config_path.is_file()
    reference_predictions = {}
    reference_metrics = {}
    if reference_available:
        reference_metrics = json.loads(
            (results_dir / "reference" / "generation_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        for split, gold_rows in gold_by_split.items():
            path = results_dir / "reference" / "predictions" / f"{split}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"reference predictions are missing: {path}")
            reference_predictions[split] = _read_predictions(path, gold_rows)

    report_lines = [
        "# Tool-call W4/W5 results",
        "",
        "Stage-1 continued-pretraining reports bits per character (BPC) on the "
        "corpus validation split. Stage-2 checkpoints are selected only by tool-call "
        "validation exact match. Test splits are evaluation-only.",
        "",
        "## Stage 1: corpus validation BPC",
        "",
        "| Variant | BPC (mean +/- SD) | Seeds |",
        "|---|---:|---:|",
    ]
    for variant in ("d0", "d1", "d2"):
        values = []
        for seed in seeds:
            path = decoder_results_dir / f"{variant}_seed{seed}" / "metrics.json"
            if path.is_file():
                values.append(json.loads(path.read_text(encoding="utf-8"))["bpc"])
        report_lines.append(
            f"| {variant.upper()} | {_format_mean_sd(_mean_sd(values))} | "
            f"{len(values)}/{len(seeds)} |"
        )

    report_lines.extend([
        "",
        "## Stage 2 and test metrics",
        "",
        "Values are mean +/- sample SD across seeds 42/43/44. The false-call rate "
        "is shown for every split; it is the share of gold refusals that were "
        "incorrectly turned into tool calls.",
        "",
        "| Variant | Split | Validation exact | Test exact | JSON valid | Contract valid | "
        "Action acc. | Tool acc. | Args exact | Missing exact | False-call rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for split in split_files:
        for variant in VARIANTS:
            per_seed_metrics = [
                summarize(
                    gold_by_split[split],
                    predictions[(variant, seed, split)],
                )["overall"]
                for seed in seeds
            ]
            values = {
                name: _mean_sd([item[name] for item in per_seed_metrics])
                for name in METRICS
            }
            validation = _mean_sd([
                run_metrics[(variant, seed)]["best_validation_exact_match"]
                for seed in seeds
            ])
            report_lines.append(
                f"| {variant.upper()} | {split} | {_format_mean_sd(validation)} | "
                + " | ".join(_format_mean_sd(values[name]) for name in (
                    "exact", "json_valid", "contract_valid", "action_acc",
                    "tool_acc", "args_exact", "missing_exact", "false_call_rate",
                ))
                + " |"
            )
        if reference_available:
            reference_score = summarize(
                gold_by_split[split], reference_predictions[split]
            )["overall"]
            report_lines.append(
                f"| Reference | {split} | n/a | "
                + " | ".join(_format_single(reference_score[name]) for name in (
                    "exact", "json_valid", "contract_valid", "action_acc",
                    "tool_acc", "args_exact", "missing_exact", "false_call_rate",
                ))
                + " |"
            )

    bootstrap_results = {}
    report_lines.extend([
        "",
        "## Paired exact-match differences",
        "",
        f"Paired bootstrap over test examples ({iterations:,} resamples). Each example's "
        "score is averaged over the three seeds before resampling; the same resampled "
        "indices are used for each model pair. Intervals containing zero are inconclusive.",
        "",
        "| Split | Contrast | Mean difference | 95% CI | Interpretation |",
        "|---|---|---:|---:|---|",
    ])
    for split in split_files:
        for comparator in ("d1", "d0"):
            first = np.mean(
                [
                    [row["exact"] for row in predictions[("d2", seed, split)]]
                    for seed in seeds
                ],
                axis=0,
            )
            second = np.mean(
                [
                    [row["exact"] for row in predictions[(comparator, seed, split)]]
                    for seed in seeds
                ],
                axis=0,
            )
            result = paired_bootstrap_difference(
                first, second, iterations, seed=20261218
            )
            bootstrap_results[(split, comparator)] = result
            low, high = result["ci95"]
            report_lines.append(
                f"| {split} | D2 - {comparator.upper()} | {result['mean']:+.3f} | "
                f"[{low:+.3f}, {high:+.3f}] | {result['interpretation']} |"
            )

    report_lines.extend([
        "",
        "## Inference cost",
        "",
        "Per-prompt token counts, generated token counts, and generation latency "
        "are averaged over the same examples. Variant values are mean +/- SD over "
        "seeds; the prompted reference is a single run.",
        "",
        "| Variant | Split | Prompt tokens | Generated tokens | Seconds / example |",
        "|---|---|---:|---:|---:|",
    ])
    for split in split_files:
        for variant in VARIANTS:
            per_seed = [
                generation_metrics[(variant, seed)][split]
                for seed in seeds
            ]
            report_lines.append(
                f"| {variant.upper()} | {split} | "
                + " | ".join(
                    _format_mean_sd(_mean_sd([item[key] for item in per_seed]))
                    for key in (
                        "mean_prompt_tokens",
                        "mean_generated_tokens",
                        "mean_latency_seconds",
                    )
                )
                + " |"
            )
        if reference_available:
            item = reference_metrics[split]
            report_lines.append(
                f"| Reference | {split} | "
                + " | ".join(_format_single(item[key]) for key in (
                    "mean_prompt_tokens",
                    "mean_generated_tokens",
                    "mean_latency_seconds",
                ))
                + " |"
            )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "output": str(output),
        "splits": list(split_files),
        "bootstrap": {
            f"{split}:{comparator}": result
            for (split, comparator), result in bootstrap_results.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/toolcall"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/toolcall"))
    parser.add_argument("--output", type=Path, default=Path("docs/toolcall-results.md"))
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    args = parser.parse_args()
    if args.bootstrap_iterations < 1:
        parser.error("--bootstrap-iterations must be positive")
    result = aggregate(
        args.results_dir,
        args.data_dir,
        args.output,
        args.bootstrap_iterations,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
