"""Stage 2: 4-bit LoRA fine-tuning on target JSON and validation-only selection."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphex.decoder import (  # noqa: E402
    DecoderTokenizer,
    format_toolcall_prompt,
    generate_toolcall_output,
    load_trainable_state_dict,
    prepare_lora_model,
    trainable_state_dict,
    validate_toolcall_tokenizer,
)
from morphex.tools import validate_output  # noqa: E402
from scripts.eval_toolcall import read_jsonl, score  # noqa: E402
from scripts.transplant_decoder import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    config_hash,
    validate_source_tokenizer,
    write_json,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run_tokenizers(model_checkpoint, variant, revision):
    model_checkpoint = str(model_checkpoint)
    local_checkpoint = Path(model_checkpoint)
    source_directory = local_checkpoint / "source_tokenizer"
    if source_directory.is_dir():
        source_tokenizer = AutoTokenizer.from_pretrained(source_directory)
    else:
        source_tokenizer = AutoTokenizer.from_pretrained(
            model_checkpoint, revision=revision
        )
    if variant in {"d1", "d2"}:
        decoder_file = local_checkpoint / "decoder_tokenizer.json"
        if not decoder_file.is_file():
            raise FileNotFoundError(f"custom decoder tokenizer is missing: {decoder_file}")
        decoder_tokenizer = DecoderTokenizer.load(decoder_file)
    else:
        decoder_tokenizer = source_tokenizer
    return source_tokenizer, decoder_tokenizer


def load_run_model(model_checkpoint, revision, quantized, device, training=True):
    if quantized:
        if device.type != "cuda":
            raise RuntimeError("4-bit QLoRA requires a CUDA device; use --no-4bit only for CPU tests")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as error:
            raise RuntimeError("4-bit QLoRA requires transformers BitsAndBytesConfig") from error
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "4-bit QLoRA requires bitsandbytes; install requirements-colab.txt"
            ) from error
        compute_dtype = torch.float16
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_checkpoint,
            revision=revision,
            quantization_config=quantization,
            torch_dtype=compute_dtype,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_checkpoint,
            revision=revision,
            torch_dtype=torch.float32,
        )
        model.to(device)
    model.get_input_embeddings().to(dtype=torch.float32)
    output_module = model.get_output_embeddings()
    if output_module is None:
        raise ValueError("causal LM has no output embedding matrix")
    output_module.to(dtype=torch.float32)
    model.config.use_cache = not training
    model.train(training)
    if training and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


def encode_target_example(row, source_tokenizer, decoder_tokenizer, max_length):
    prompt = format_toolcall_prompt(source_tokenizer, row["prompt"])
    prompt_ids = (
        decoder_tokenizer.encode(prompt)
        if isinstance(decoder_tokenizer, DecoderTokenizer)
        else decoder_tokenizer.encode(prompt, add_special_tokens=False)
    )
    target_ids = (
        decoder_tokenizer.encode(row["target"])
        if isinstance(decoder_tokenizer, DecoderTokenizer)
        else decoder_tokenizer.encode(row["target"], add_special_tokens=False)
    )
    if not prompt_ids or not target_ids:
        raise ValueError(f"row {row.get('id')} has an empty prompt or target encoding")
    if len(prompt_ids) + len(target_ids) > max_length:
        raise ValueError(
            f"row {row.get('id')} needs {len(prompt_ids) + len(target_ids)} tokens, "
            f"exceeding max_length={max_length}"
        )
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return input_ids, labels


def _validate_rows(rows, path):
    if not rows:
        raise ValueError(f"no rows found in {path}")
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("target"), str):
            raise ValueError(f"row {row.get('id')} in {path} lacks prompt/target text")
        try:
            target = json.loads(row["target"])
        except json.JSONDecodeError as error:
            raise ValueError(f"row {row.get('id')} has invalid JSON target") from error
        errors = validate_output(target)
        if errors:
            raise ValueError(f"row {row.get('id')} has invalid target contract: {errors}")


def _save_checkpoint(path, state):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _checkpoint_state(
    model, optimizer, order, cursor, rng, step, best_exact, best_step, run_hash
):
    return {
        "config_hash": run_hash,
        "trainable": trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "order": order,
        "cursor": cursor,
        "rng_state": rng.getstate(),
        "step": step,
        "best_exact": best_exact,
        "best_step": best_step,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state):
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def validation_exact(
    model, validation_rows, source_tokenizer, decoder_tokenizer, device, max_new_tokens
):
    predictions = [
        {
            "id": row["id"],
            "output": generate_toolcall_output(
                model,
                source_tokenizer,
                decoder_tokenizer,
                row["prompt"],
                device,
                max_new_tokens,
            ),
        }
        for row in validation_rows
    ]
    scored = score(validation_rows, predictions)
    return sum(row["exact"] for row in scored) / len(scored)


def run_stage2(
    variant,
    seed,
    model_checkpoint,
    model_name=DEFAULT_MODEL,
    revision=DEFAULT_REVISION,
    train_file=Path("data/toolcall/train.jsonl"),
    validation_file=Path("data/toolcall/validation.jsonl"),
    output_root=Path("artifacts/toolcall"),
    results_dir=Path("results/toolcall"),
    max_steps=500,
    max_length=512,
    max_new_tokens=128,
    learning_rate=2e-4,
    gradient_accumulation_steps=4,
    eval_every=50,
    checkpoint_every=50,
    quantized=True,
):
    if variant not in {"d0", "d1", "d2", "d3"}:
        raise ValueError("variant must be d0, d1, d2, or d3")
    if seed not in (42, 43, 44):
        raise ValueError("seed must be 42, 43, or 44")
    if min(max_steps, max_length, max_new_tokens, gradient_accumulation_steps,
           eval_every, checkpoint_every) < 1:
        raise ValueError("steps, lengths, and checkpoint intervals must be positive")
    for path in (train_file, validation_file):
        if not Path(path).is_file():
            raise FileNotFoundError(f"required tool-call input is missing: {path}")
    if variant != "d3" and not Path(str(model_checkpoint)).exists():
        raise FileNotFoundError(f"stage-1 checkpoint is missing: {model_checkpoint}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_tokenizer, decoder_tokenizer = load_run_tokenizers(
        model_checkpoint, variant, revision
    )
    target_check = (
        validate_toolcall_tokenizer(decoder_tokenizer, train_file)
        if isinstance(decoder_tokenizer, DecoderTokenizer)
        else validate_source_tokenizer(decoder_tokenizer, train_file)
    )
    train_rows = read_jsonl(train_file)
    validation_rows = read_jsonl(validation_file)
    _validate_rows(train_rows, train_file)
    _validate_rows(validation_rows, validation_file)
    train_hash = sha256_file(train_file)
    validation_hash = sha256_file(validation_file)
    base_config = Path(str(model_checkpoint)) / "run_config.json"
    base_config_hash = None
    if base_config.is_file():
        base_config_hash = json.loads(base_config.read_text(encoding="utf-8")).get(
            "config_hash"
        )
    config = {
        "stage": 2,
        "variant": variant,
        "seed": seed,
        "model_checkpoint": str(model_checkpoint),
        "model_name": model_name,
        "revision": revision,
        "base_config_hash": base_config_hash,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "max_steps": max_steps,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
        "learning_rate": learning_rate,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "eval_every": eval_every,
        "checkpoint_every": checkpoint_every,
        "quantized": quantized,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    }
    run_hash = config_hash(config)
    run_name = f"{variant}_seed{seed}"
    output_dir = Path(output_root) / run_name
    result_dir = Path(results_dir) / run_name
    result_file = result_dir / "metrics.json"
    if result_file.is_file():
        existing = json.loads(result_file.read_text(encoding="utf-8"))
        if existing.get("config_hash") != run_hash:
            raise ValueError(f"finished result has a different config hash: {result_file}")
        return existing
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    if config_path.is_file():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved.get("config_hash") != run_hash:
            raise ValueError(f"checkpoint config hash does not match: {output_dir}")
    else:
        write_json(config_path, {"config_hash": run_hash, "config": config})

    model = load_run_model(
        model_checkpoint, revision, quantized, device
    )
    lora_modules = prepare_lora_model(model, rank=16, alpha=32, dropout=0.05)
    if isinstance(decoder_tokenizer, DecoderTokenizer):
        model.config.pad_token_id = decoder_tokenizer.pad_token_id
        model.config.eos_token_id = decoder_tokenizer.eos_token_id
        model.config.bos_token_id = decoder_tokenizer.bos_token_id
    model.config.use_cache = False
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if quantized:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_parameters, lr=learning_rate, weight_decay=0.01
        )
    else:
        optimizer = AdamW(trainable_parameters, lr=learning_rate, weight_decay=0.01)

    rng = random.Random(seed)
    order = list(range(len(train_rows)))
    rng.shuffle(order)
    cursor = 0
    step = 0
    best_exact = -1.0
    best_step = 0
    state_path = output_dir / "training_state.pt"
    best_path = output_dir / "best_trainable.pt"
    if state_path.is_file():
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
        if checkpoint.get("config_hash") != run_hash:
            raise ValueError(f"resume checkpoint config hash does not match: {state_path}")
        load_trainable_state_dict(model, checkpoint["trainable"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        order = checkpoint["order"]
        cursor = checkpoint["cursor"]
        rng.setstate(checkpoint["rng_state"])
        step = checkpoint["step"]
        best_exact = checkpoint["best_exact"]
        best_step = checkpoint["best_step"]
        _restore_rng(checkpoint)
    if best_path.is_file():
        best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    else:
        best_state = None

    while step < max_steps:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(gradient_accumulation_steps):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            row = train_rows[order[cursor]]
            cursor += 1
            input_values, label_values = encode_target_example(
                row, source_tokenizer, decoder_tokenizer, max_length
            )
            input_ids = torch.tensor(
                input_values, dtype=torch.long, device=device
            ).unsqueeze(0)
            labels = torch.tensor(
                label_values, dtype=torch.long, device=device
            ).unsqueeze(0)
            attention_mask = torch.ones_like(input_ids)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss
            (loss / gradient_accumulation_steps).backward()
        optimizer.step()
        step += 1

        should_evaluate = step % eval_every == 0 or step == max_steps
        if should_evaluate:
            exact = validation_exact(
                model,
                validation_rows,
                source_tokenizer,
                decoder_tokenizer,
                device,
                max_new_tokens,
            )
            if exact > best_exact:
                best_exact = exact
                best_step = step
                best_state = trainable_state_dict(model)
                _save_checkpoint(best_path, best_state)
        if step % checkpoint_every == 0 or step == max_steps:
            _save_checkpoint(
                state_path,
                _checkpoint_state(
                    model, optimizer, order, cursor, rng, step,
                    best_exact, best_step, run_hash,
                ),
            )

    if best_state is None:
        raise RuntimeError("training ended without a validation-selected checkpoint")
    load_trainable_state_dict(model, best_state)
    adapter_config = {
        "config_hash": run_hash,
        "variant": variant,
        "seed": seed,
        "model_checkpoint": str(model_checkpoint),
        "model_name": model_name,
        "revision": revision,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_modules": lora_modules,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
    }
    _save_checkpoint(output_dir / "adapter_model.pt", best_state)
    write_json(output_dir / "adapter_config.json", adapter_config)
    metrics = {
        "config_hash": run_hash,
        "variant": variant,
        "seed": seed,
        "best_validation_exact_match": best_exact,
        "selected_step": best_step,
        "optimizer_steps": step,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "toolcall_train_targets": target_check,
        "lora_rank": 16,
        "lora_modules": len(lora_modules),
        "quantized_4bit": quantized,
    }
    write_json(output_dir / "metrics.json", metrics)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_file, metrics)
    for temporary_path in (state_path, best_path):
        if temporary_path.exists():
            temporary_path.unlink()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("d0", "d1", "d2", "d3"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--model-checkpoint", required=True,
                        help="stage-1 checkpoint for d0-d2; base model directory for d3")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--train-file", type=Path, default=Path("data/toolcall/train.jsonl"))
    parser.add_argument("--validation-file", type=Path,
                        default=Path("data/toolcall/validation.jsonl"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/toolcall"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/toolcall"))
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--no-4bit", action="store_true",
                        help="disable quantization for tiny local CPU tests only")
    args = parser.parse_args()
    options = vars(args).copy()
    options["quantized"] = not options.pop("no_4bit")
    options["model_name"] = options.pop("model")
    metrics = run_stage2(**options)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
