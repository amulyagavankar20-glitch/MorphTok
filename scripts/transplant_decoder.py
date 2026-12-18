"""Stage 1: transplant the decoder vocabulary and adapt embeddings/head only."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphex.decoder import (  # noqa: E402
    DecoderTokenizer,
    initialize_decoder_vocabulary,
    validate_toolcall_tokenizer,
)


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config):
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def read_parquet_texts(path, limit=None):
    table = pq.read_table(path, columns=["text"])
    texts = [value for value in table.column("text").to_pylist() if isinstance(value, str)]
    return texts if limit is None else texts[:limit]


def _encode(tokenizer, text):
    if isinstance(tokenizer, DecoderTokenizer):
        return tokenizer.encode(text)
    return tokenizer.encode(text, add_special_tokens=False)


def validate_source_tokenizer(tokenizer, train_targets):
    unknown_id = getattr(tokenizer, "unk_token_id", None)
    unknown = total = rows = 0
    for line_number, line in enumerate(
        Path(train_targets).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        target = row.get("target")
        if not isinstance(target, str):
            raise ValueError(f"{train_targets}:{line_number} has no string target")
        ids = _encode(tokenizer, target)
        rows += 1
        total += len(ids)
        if unknown_id is not None:
            unknown += sum(token_id == unknown_id for token_id in ids)
    if not rows or not total:
        raise ValueError(f"no non-empty tool-call targets found in {train_targets}")
    rate = unknown / total
    if rate:
        raise ValueError(f"tool-call training-target unknown rate is {rate:.6%}")

    required = "{}\":,_0123456789"
    missing = [
        char for char in required
        if unknown_id is not None and unknown_id in _encode(tokenizer, char)
    ]
    if missing:
        raise ValueError(
            "decoder vocabulary is missing required tool-call characters: "
            + ", ".join(repr(char) for char in missing)
        )
    return {"target_rows": rows, "unknown_tokens": unknown, "unknown_rate": rate}


class CausalTextStream:
    def __init__(self, texts, tokenizer, seed, sample_rows):
        if not texts:
            raise ValueError("the corpus training file contains no text rows")
        sample_count = min(len(texts), sample_rows)
        selector = random.Random(seed)
        self.sample_indices = selector.sample(range(len(texts)), sample_count)
        self.order = list(self.sample_indices)
        self.rng = random.Random(seed + 1)
        self.rng.shuffle(self.order)
        self.texts = texts
        self.tokenizer = tokenizer
        self.cursor = 0
        self.buffer = []

    def _encode_text(self, text):
        token_ids = _encode(self.tokenizer, text)
        token_ids.append(self.tokenizer.eos_token_id)
        return token_ids

    def _append_text(self):
        if self.cursor >= len(self.order):
            self.rng.shuffle(self.order)
            self.cursor = 0
        row_index = self.order[self.cursor]
        self.cursor += 1
        self.buffer.extend(self._encode_text(self.texts[row_index]))

    def next_block(self, target_tokens):
        while len(self.buffer) < target_tokens + 1:
            self._append_text()
        block = self.buffer[:target_tokens + 1]
        del self.buffer[:target_tokens]
        return block

    def state_dict(self):
        return {
            "sample_indices": self.sample_indices,
            "order": self.order,
            "cursor": self.cursor,
            "buffer": self.buffer,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state):
        if state["sample_indices"] != self.sample_indices:
            raise ValueError("checkpoint corpus sample does not match this run")
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.buffer = state["buffer"]
        self.rng.setstate(state["rng_state"])


def _model_tokenizer(variant, tokenizer_path, source_tokenizer):
    if variant in {"d1", "d2"}:
        if tokenizer_path is None:
            raise ValueError(f"{variant} requires --tokenizer-file")
        decoder_tokenizer = DecoderTokenizer.from_hinglish(
            tokenizer_path, source_tokenizer
        )
        return decoder_tokenizer
    return source_tokenizer


def _make_model(model_name, revision, source_tokenizer, decoder_tokenizer, device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, torch_dtype=dtype
    )
    if decoder_tokenizer is not source_tokenizer:
        initialize_decoder_vocabulary(model, source_tokenizer, decoder_tokenizer)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.get_input_embeddings().to(dtype=torch.float32)
    output_module = model.get_output_embeddings()
    if output_module is None:
        raise ValueError("causal LM has no output embedding matrix")
    output_module.to(dtype=torch.float32)
    model.get_input_embeddings().weight.requires_grad_(True)
    output_module.weight.requires_grad_(True)
    model.config.use_cache = False
    model.to(device)
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


def _save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _restore_rng(state):
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _training_state(model, optimizer, scaler, stream, step, trained_tokens, run_hash):
    return {
        "config_hash": run_hash,
        "model": {
            "input_embeddings": model.get_input_embeddings().weight.detach().cpu(),
            "output_embeddings": model.get_output_embeddings().weight.detach().cpu(),
        },
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "stream": stream.state_dict(),
        "step": step,
        "trained_tokens": trained_tokens,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def evaluate_bpc(model, tokenizer, texts, device, max_length=512):
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_characters = 0
    with torch.inference_mode():
        for text in texts:
            ids = _encode(tokenizer, text)
            if not ids:
                continue
            prefix = getattr(tokenizer, "bos_token_id", None)
            if prefix is None:
                prefix = tokenizer.eos_token_id
            ids = [prefix] + ids + [tokenizer.eos_token_id]
            total_characters += len(text)
            for start in range(0, len(ids) - 1, max_length):
                chunk = ids[start:start + max_length + 1]
                if len(chunk) < 2:
                    continue
                input_ids = torch.tensor(chunk[:-1], device=device).unsqueeze(0)
                labels = torch.tensor(chunk[1:], device=device).unsqueeze(0)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    output = model(input_ids=input_ids, labels=labels)
                count = labels.numel()
                total_nll += float(output.loss) * count
                total_tokens += count
    if total_tokens == 0 or total_characters == 0:
        raise ValueError("validation corpus contains no scoreable text")
    model.train()
    return total_nll / math.log(2) / total_characters


def run_stage1(
    variant,
    seed,
    model_name=DEFAULT_MODEL,
    revision=DEFAULT_REVISION,
    train_file=Path("data/frozen/tokenizer_dev_train_only.parquet"),
    validation_file=Path("data/frozen/corpus_val.parquet"),
    toolcall_train=Path("data/toolcall/train.jsonl"),
    tokenizer_file=None,
    output_root=Path("artifacts/decoder"),
    results_dir=Path("results/decoder"),
    token_budget=131072,
    max_length=256,
    sample_rows=100000,
    learning_rate=2e-4,
    checkpoint_every=25,
    validation_rows=None,
):
    if variant not in {"d0", "d1", "d2"}:
        raise ValueError("stage 1 variant must be d0, d1, or d2")
    if seed not in (42, 43, 44):
        raise ValueError("seed must be 42, 43, or 44")
    if (token_budget < 1 or max_length < 2 or sample_rows < 1
            or checkpoint_every < 1 or learning_rate <= 0):
        raise ValueError(
            "token budget, sample rows, checkpoint interval, and learning rate "
            "must be positive; max length must be at least 2"
        )
    if validation_rows is not None and validation_rows < 1:
        raise ValueError("validation_rows must be positive when specified")
    for path in (train_file, validation_file, toolcall_train):
        if not Path(path).is_file():
            raise FileNotFoundError(f"required training input is missing: {path}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, trust_remote_code=False
    )
    tokenizer = _model_tokenizer(variant, tokenizer_file, source_tokenizer)
    target_check = (
        validate_toolcall_tokenizer(tokenizer, toolcall_train)
        if isinstance(tokenizer, DecoderTokenizer)
        else validate_source_tokenizer(tokenizer, toolcall_train)
    )
    train_hash = sha256_file(train_file)
    validation_hash = sha256_file(validation_file)
    target_hash = sha256_file(toolcall_train)
    tokenizer_hash = sha256_file(tokenizer_file) if tokenizer_file else None
    config = {
        "stage": 1,
        "variant": variant,
        "seed": seed,
        "model_name": model_name,
        "revision": revision,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "toolcall_train_sha256": target_hash,
        "tokenizer_sha256": tokenizer_hash,
        "token_budget": token_budget,
        "max_length": max_length,
        "sample_rows": sample_rows,
        "learning_rate": learning_rate,
        "checkpoint_every": checkpoint_every,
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

    model = _make_model(
        model_name, revision, source_tokenizer, tokenizer, device
    )

    source_tokenizer_dir = output_dir / "source_tokenizer"
    source_tokenizer.save_pretrained(source_tokenizer_dir)
    if isinstance(tokenizer, DecoderTokenizer):
        tokenizer.save(output_dir / "decoder_tokenizer.json")
    model.config._name_or_path = str(model_name)

    texts = read_parquet_texts(train_file)
    stream = CausalTextStream(texts, tokenizer, seed, sample_rows)
    trainable = [
        model.get_input_embeddings().weight,
        model.get_output_embeddings().weight,
    ]
    if trainable[0] is trainable[1]:
        trainable = trainable[:1]
    optimizer = AdamW(trainable, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    state_path = output_dir / "training_state.pt"
    step = 0
    trained_tokens = 0
    if state_path.is_file():
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
        if checkpoint.get("config_hash") != run_hash:
            raise ValueError(f"resume checkpoint config hash does not match: {state_path}")
        with torch.no_grad():
            model.get_input_embeddings().weight.copy_(
                checkpoint["model"]["input_embeddings"].to(device)
            )
            model.get_output_embeddings().weight.copy_(
                checkpoint["model"]["output_embeddings"].to(device)
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        stream.load_state_dict(checkpoint["stream"])
        step = checkpoint["step"]
        trained_tokens = checkpoint["trained_tokens"]
        _restore_rng(checkpoint)

    while trained_tokens < token_budget:
        count = min(max_length, token_budget - trained_tokens)
        block = stream.next_block(count)
        input_ids = torch.tensor(block, dtype=torch.long, device=device).unsqueeze(0)
        labels = input_ids.clone()
        labels[:, 0] = -100
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            loss = model(input_ids=input_ids, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        step += 1
        trained_tokens += count
        if step % checkpoint_every == 0 or trained_tokens == token_budget:
            _save_checkpoint(
                state_path,
                _training_state(model, optimizer, scaler, stream, step, trained_tokens, run_hash),
            )

    validation_texts = read_parquet_texts(validation_file, validation_rows)
    bpc = evaluate_bpc(model, tokenizer, validation_texts, device, max_length)
    model.config.use_cache = True
    model.save_pretrained(output_dir, safe_serialization=True)
    model.generation_config.save_pretrained(output_dir)
    metrics = {
        "config_hash": run_hash,
        "variant": variant,
        "seed": seed,
        "revision": revision,
        "train_tokens": trained_tokens,
        "optimizer_steps": step,
        "bpc": bpc,
        "validation_rows": len(validation_texts),
        "toolcall_train_targets": target_check,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
    }
    write_json(output_dir / "metrics.json", metrics)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_file, metrics)
    if state_path.exists():
        state_path.unlink()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("d0", "d1", "d2"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--train-file", type=Path,
                        default=Path("data/frozen/tokenizer_dev_train_only.parquet"))
    parser.add_argument("--validation-file", type=Path,
                        default=Path("data/frozen/corpus_val.parquet"))
    parser.add_argument("--toolcall-train", type=Path, default=Path("data/toolcall/train.jsonl"))
    parser.add_argument("--tokenizer-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/decoder"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/decoder"))
    parser.add_argument("--token-budget", type=int, default=131072)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--sample-rows", type=int, default=100000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--validation-rows", type=int)
    args = parser.parse_args()
    options = vars(args).copy()
    options["model_name"] = options.pop("model")
    metrics = run_stage1(**options)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
