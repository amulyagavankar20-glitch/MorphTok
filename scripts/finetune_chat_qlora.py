"""QLoRA fine-tuning for the MorpheX Hinglish retail-support assistant.

The script consumes prompt/completion JSONL files for training and validation.
It intentionally has no test-data input; final test messages stay untouched.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SYSTEM_PROMPT = (
    "You are a Hinglish e-commerce support assistant. Help with order tracking, "
    "cancellations, returns, and refunds. Reply in Roman Hinglish unless the "
    "customer uses another language. Do not invent order status or claim an action "
    "has been completed unless verified information is provided. If details are "
    "missing, ask a brief clarifying question. Never request passwords, OTPs, or "
    "full payment-card details."
)
LORA_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def read_jsonl(path):
    examples = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be an object")
            prompt = row.get("prompt")
            completion = row.get("completion")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{line_number}: prompt must be non-empty text")
            if not isinstance(completion, str) or not completion.strip():
                raise ValueError(
                    f"{path}:{line_number}: completion must be non-empty text"
                )
            examples.append({"prompt": prompt.strip(), "completion": completion.strip()})
    if not examples:
        raise ValueError(f"{path}: no examples found")
    return examples


def validate_split_separation(train_examples, validation_examples):
    train_prompts = {
        " ".join(row["prompt"].split()).casefold() for row in train_examples
    }
    overlaps = [
        row["prompt"] for row in validation_examples
        if " ".join(row["prompt"].split()).casefold() in train_prompts
    ]
    if overlaps:
        raise ValueError(
            f"training and validation contain {len(overlaps)} identical prompts"
        )


def encode_example(tokenizer, prompt, completion, max_length):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": completion}],
        tokenize=False,
        add_generation_prompt=False,
    ).rstrip("\n")
    if not full_text.startswith(prompt_text):
        raise ValueError("model chat template does not preserve the prompt prefix")

    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if len(input_ids) > max_length:
        raise ValueError(
            f"example has {len(input_ids)} tokens, exceeding --max-length {max_length}"
        )

    boundary = len(prompt_text)
    if any(start < boundary < end for start, end in offsets if end > start):
        raise ValueError("a token crosses the prompt/completion boundary")
    labels = [
        token_id if start >= boundary and end > start else -100
        for token_id, (start, end) in zip(input_ids, offsets)
    ]
    if not input_ids or input_ids[-1] != tokenizer.eos_token_id:
        raise ValueError("chat template must end the assistant response with EOS")
    labels[-1] = input_ids[-1]
    if not any(label != -100 for label in labels):
        raise ValueError("example has no assistant completion tokens to train on")
    return {"input_ids": input_ids, "labels": labels}


class ChatDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length):
        self.rows = [
            encode_example(
                tokenizer, example["prompt"], example["completion"], max_length
            )
            for example in examples
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class CompletionOnlyCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch_length = max(len(row["input_ids"]) for row in features)
        input_ids = torch.full(
            (len(features), batch_length),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(features), batch_length), dtype=torch.long)
        labels = torch.full((len(features), batch_length), -100, dtype=torch.long)
        for index, row in enumerate(features):
            length = len(row["input_ids"])
            input_ids[index, :length] = torch.tensor(row["input_ids"])
            attention_mask[index, :length] = 1
            labels[index, :length] = torch.tensor(row["labels"])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_sha256(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_REVISION)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU; run this script on Colab T4")
    if args.epochs <= 0 or args.learning_rate <= 0 or args.max_length < 32:
        raise ValueError("epochs and learning rate must be positive; max length >= 32")
    if (args.batch_size < 1 or args.gradient_accumulation_steps < 1
            or args.lora_rank < 1):
        raise ValueError("batch size, gradient accumulation, and LoRA rank must be positive")
    if args.train_file.resolve() == args.validation_file.resolve():
        raise ValueError("training and validation files must be different")

    train_examples = read_jsonl(args.train_file)
    validation_examples = read_jsonl(args.validation_file)
    validate_split_separation(train_examples, validation_examples)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(args.seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "system_prompt_sha256": hashlib.sha256(
            SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "train_sha256": file_sha256(args.train_file),
        "validation_sha256": file_sha256(args.validation_file),
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_rank": args.lora_rank,
        "lora_alpha": 2 * args.lora_rank,
        "lora_dropout": 0.05,
        "lora_target_modules": list(LORA_TARGET_MODULES),
        "quantization": {
            "bits": 4,
            "type": "nf4",
            "double_quant": True,
            "compute_dtype": "float16",
        },
        "gradient_checkpointing": True,
        "optimizer": "adamw_torch",
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "seed": args.seed,
    }
    config_hash = config_sha256(config)
    config["config_sha256"] = config_hash
    config_path = output_dir / "training_config.json"
    complete_path = output_dir / "run_complete.json"
    if complete_path.exists():
        raise ValueError(f"run is already complete; choose a new output directory: {output_dir}")
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash:
            raise ValueError(
                f"output directory belongs to a different configuration: {output_dir}"
            )
    elif any(output_dir.iterdir()):
        raise ValueError(f"output directory is non-empty: {output_dir}")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.model_revision, use_fast=True
    )
    if not tokenizer.is_fast:
        raise RuntimeError("a fast tokenizer is required for completion-only labels")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        quantization_config=quantization,
        torch_dtype=torch.float16,
        device_map={"": torch.cuda.current_device()},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        lora_dropout=0.05,
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    train_dataset = ChatDataset(train_examples, tokenizer, args.max_length)
    validation_dataset = ChatDataset(
        validation_examples, tokenizer, args.max_length
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        fp16=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CompletionOnlyCollator(tokenizer),
    )
    last_checkpoint = get_last_checkpoint(str(output_dir))
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    trainer.save_state()
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", eval_metrics)
    complete_path.write_text(
        json.dumps({
            "config_sha256": config["config_sha256"],
            "eval_metrics": eval_metrics,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Training complete. Adapter and validation metrics: {output_dir}")


if __name__ == "__main__":
    main()
