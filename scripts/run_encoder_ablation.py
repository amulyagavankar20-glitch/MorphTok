"""Run the controlled E1-E3 encoder ablation on Colab.

All validation runs finish before any command evaluates the frozen test split.
"""

import argparse
from pathlib import Path
import subprocess
import sys


VARIANTS = ("xlmr", "bpe", "morphex")
SEEDS = (42, 43, 44)


def build_command(args, variant, seed, evaluate_test=False, baseline_metrics=None):
    command = [
        sys.executable,
        str(args.adapt_script),
        "--variant", variant,
        "--objective", "contrastive",
        "--max-steps", str(args.max_steps),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--contrastive-temperature", str(args.temperature),
        "--unfreeze-last-layers", str(args.unfreeze_last_layers),
        "--max-length", str(args.max_length),
        "--seed", str(seed),
        "--output-dir", str(args.output_root / f"{variant}_seed{seed}"),
        "--results-dir", str(args.results_dir),
    ]
    if variant == "bpe":
        command.extend(["--tokenizer", str(args.bpe_tokenizer)])
    elif variant == "morphex":
        command.extend(["--tokenizer", str(args.morphex_tokenizer)])
    if getattr(args, "semantics_dir", None):
        command.extend(["--semantics-dir", str(args.semantics_dir)])
    if getattr(args, "train_file", None):
        command.extend(["--train-file", str(args.train_file)])
    if args.base_model:
        command.extend(["--base-model", args.base_model])
    if evaluate_test:
        command.append("--evaluate-test")
    if baseline_metrics is not None:
        command.extend(["--baseline-metrics", str(baseline_metrics)])
    return command


def run_ablation(args, runner=subprocess.run):
    runs = [(variant, seed) for variant in VARIANTS for seed in args.seeds]
    for variant, seed in runs:
        command = build_command(args, variant, seed)
        print("Running validation:", " ".join(command), flush=True)
        runner(command, cwd=args.repository_root, check=True)

    baseline_metrics = args.output_root / "xlmr_seed42" / "metrics.json"
    for index, (variant, seed) in enumerate(runs):
        command = build_command(
            args, variant, seed, evaluate_test=True,
            baseline_metrics=baseline_metrics if index else None,
        )
        print("Running final test evaluation:", " ".join(command), flush=True)
        runner(command, cwd=args.repository_root, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--adapt-script", type=Path, default=Path("scripts/adapt_xlmr.py"))
    parser.add_argument("--output-root", type=Path, required=True,
                        help="checkpoint directory; use persistent Google Drive storage")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--bpe-tokenizer", type=Path,
                        default=Path("artifacts/bpe_norm16k/tokenizer.json"))
    parser.add_argument("--morphex-tokenizer", type=Path,
                        default=Path("artifacts/morphex_norm16k/tokenizer.json"))
    parser.add_argument("--base-model")
    parser.add_argument("--semantics-dir", type=Path,
                        help="override the PHINC pair folder (used for smoke runs on temporary data)")
    parser.add_argument("--train-file", type=Path,
                        help="override the MLM text file (used for smoke runs)")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--unfreeze-last-layers", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if args.max_steps < 1 or args.batch_size < 2 or args.unfreeze_last_layers < 0:
        parser.error("steps must be positive, contrastive batch size at least 2, and layers non-negative")
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least three unique seeds")
    args.repository_root = args.repository_root.resolve()
    if not args.adapt_script.is_absolute():
        args.adapt_script = args.repository_root / args.adapt_script
    if not args.output_root.is_absolute():
        args.output_root = args.repository_root / args.output_root
    if not args.results_dir.is_absolute():
        args.results_dir = args.repository_root / args.results_dir
    if not args.bpe_tokenizer.is_absolute():
        args.bpe_tokenizer = args.repository_root / args.bpe_tokenizer
    if not args.morphex_tokenizer.is_absolute():
        args.morphex_tokenizer = args.repository_root / args.morphex_tokenizer
    run_ablation(args)


if __name__ == "__main__":
    main()
