"""Greedily generate text-only prediction JSONL files for frozen tool-call splits."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphex.decoder import (  # noqa: E402
    DecoderTokenizer,
    load_trainable_state_dict,
    prepare_lora_model,
    generate_toolcall_output,
)
from scripts.eval_toolcall import read_jsonl  # noqa: E402
from scripts.finetune_toolcall import (  # noqa: E402
    load_run_model,
    load_run_tokenizers,
)
from scripts.transplant_decoder import write_json  # noqa: E402


DEFAULT_SPLITS = ("test_clean", "test_realistic", "test_heavy")
REFERENCE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REFERENCE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def _write_predictions(path, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def generate_splits(
    variant,
    adapter_dir,
    data_dir=Path("data/toolcall"),
    output_dir=None,
    splits=None,
    include_human=True,
    model_checkpoint=None,
    revision=None,
    max_new_tokens=None,
    quantized=True,
):
    adapter_dir = Path(adapter_dir)
    adapter_config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    if adapter_config.get("variant") != variant:
        raise ValueError("adapter variant does not match the requested variant")
    model_checkpoint = model_checkpoint or adapter_config["model_checkpoint"]
    revision = revision or adapter_config["revision"]
    if max_new_tokens is None:
        max_new_tokens = adapter_config["max_new_tokens"]
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    seed = adapter_config["seed"]
    if output_dir is None:
        output_dir = Path("results/toolcall") / f"{variant}_seed{seed}" / "predictions"
    else:
        output_dir = Path(output_dir)

    data_dir = Path(data_dir)
    selected_splits = list(splits or DEFAULT_SPLITS)
    human_file = Path("gold/toolcall_human.jsonl")
    if include_human and splits is None and human_file.is_file():
        selected_splits.append("human")
    split_files = {
        "test_clean": data_dir / "test_clean.jsonl",
        "test_realistic": data_dir / "test_realistic.jsonl",
        "test_heavy": data_dir / "test_heavy.jsonl",
        "human": human_file,
    }
    for split in selected_splits:
        if split not in split_files:
            raise ValueError(f"unsupported prediction split: {split}")
        if not split_files[split].is_file():
            raise FileNotFoundError(f"prediction gold file is missing: {split_files[split]}")

    config = adapter_config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_tokenizer, decoder_tokenizer = load_run_tokenizers(
        model_checkpoint, variant, revision
    )
    model = load_run_model(
        model_checkpoint, revision, quantized, device, training=False
    )
    prepare_lora_model(
        model,
        rank=config["lora_rank"],
        alpha=config["lora_alpha"],
        dropout=config["lora_dropout"],
    )
    state = torch.load(
        adapter_dir / "adapter_model.pt", map_location="cpu", weights_only=False
    )
    load_trainable_state_dict(model, state)
    model.config.use_cache = True
    if isinstance(decoder_tokenizer, DecoderTokenizer):
        model.config.pad_token_id = decoder_tokenizer.pad_token_id
        model.config.eos_token_id = decoder_tokenizer.eos_token_id
        model.config.bos_token_id = decoder_tokenizer.bos_token_id

    outputs = {}
    generation_metrics = {}
    for split in selected_splits:
        rows = read_jsonl(split_files[split])
        if not rows:
            raise ValueError(f"evaluation split is empty: {split_files[split]}")
        predictions = []
        timings = []
        prompt_tokens = []
        generated_tokens = []
        for row in rows:
            output, prompt_count, generated_count, elapsed = generate_toolcall_output(
                    model,
                    source_tokenizer,
                    decoder_tokenizer,
                    row["prompt"],
                    device,
                    max_new_tokens,
                    return_details=True,
                )
            predictions.append({"id": row["id"], "output": output})
            prompt_tokens.append(prompt_count)
            generated_tokens.append(generated_count)
            timings.append(elapsed)
        path = output_dir / f"{split}.jsonl"
        _write_predictions(path, predictions)
        outputs[split] = {"rows": len(predictions), "path": str(path)}
        generation_metrics[split] = {
            "rows": len(predictions),
            "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
            "mean_generated_tokens": sum(generated_tokens) / len(generated_tokens),
            "mean_latency_seconds": sum(timings) / len(timings),
            "total_latency_seconds": sum(timings),
        }
    write_json(output_dir.parent / "generation_metrics.json", generation_metrics)
    return outputs


def generate_reference_splits(
    model_name=REFERENCE_MODEL,
    revision=REFERENCE_REVISION,
    data_dir=Path("data/toolcall"),
    output_dir=Path("results/toolcall/reference/predictions"),
    splits=None,
    quantized=True,
):
    selected_splits = list(splits or DEFAULT_SPLITS)
    split_files = {split: Path(data_dir) / f"{split}.jsonl" for split in selected_splits}
    human_file = Path("gold/toolcall_human.jsonl")
    if splits is None and human_file.is_file():
        split_files["human"] = human_file
    for split, path in split_files.items():
        if split not in (*DEFAULT_SPLITS, "human"):
            raise ValueError(f"unsupported prediction split: {split}")
        if not path.is_file():
            raise FileNotFoundError(f"prediction gold file is missing: {path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_run_model(model_name, revision, quantized, device, training=False)
    outputs = {}
    generation_metrics = {}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, gold_path in split_files.items():
        rows = read_jsonl(gold_path)
        if not rows:
            raise ValueError(f"evaluation split is empty: {gold_path}")
        predictions, timings, prompt_tokens, generated_tokens = [], [], [], []
        for row in rows:
            output, prompt_count, generated_count, elapsed = generate_toolcall_output(
                model,
                tokenizer,
                tokenizer,
                row["prompt"],
                device,
                max_new_tokens=128,
                return_details=True,
            )
            predictions.append({"id": row["id"], "output": output})
            prompt_tokens.append(prompt_count)
            generated_tokens.append(generated_count)
            timings.append(elapsed)
        path = output_dir / f"{split}.jsonl"
        _write_predictions(path, predictions)
        outputs[split] = {"rows": len(predictions), "path": str(path)}
        generation_metrics[split] = {
            "rows": len(predictions),
            "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
            "mean_generated_tokens": sum(generated_tokens) / len(generated_tokens),
            "mean_latency_seconds": sum(timings) / len(timings),
            "total_latency_seconds": sum(timings),
        }
    write_json(output_dir.parent / "generation_metrics.json", generation_metrics)
    write_json(
        output_dir.parent / "reference_config.json",
        {"model_name": model_name, "revision": revision, "quantized_4bit": quantized},
    )
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("d0", "d1", "d2", "d3"))
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--model-checkpoint")
    parser.add_argument("--revision")
    parser.add_argument("--data-dir", type=Path, default=Path("data/toolcall"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--splits", nargs="+", choices=(*DEFAULT_SPLITS, "human"))
    parser.add_argument("--no-human", action="store_true")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--no-4bit", action="store_true",
                        help="disable quantization for tiny local CPU tests only")
    parser.add_argument("--reference-model")
    parser.add_argument("--reference-revision", default=REFERENCE_REVISION)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    quantized = not args.no_4bit
    outputs = {}
    if not args.reference_only:
        if not args.variant or not args.adapter_dir:
            parser.error("--variant and --adapter-dir are required unless --reference-only is set")
        outputs["adapted"] = generate_splits(
            args.variant,
            args.adapter_dir,
            args.data_dir,
            args.output_dir,
            args.splits,
            not args.no_human,
            args.model_checkpoint,
            args.revision,
            args.max_new_tokens,
            quantized,
        )
    if args.reference_model or args.reference_only:
        outputs["reference"] = generate_reference_splits(
            args.reference_model or REFERENCE_MODEL,
            args.reference_revision,
            args.data_dir,
            Path("results/toolcall/reference/predictions"),
            args.splits,
            quantized,
        )
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
