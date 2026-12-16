"""Vocabulary-swap and low-VRAM XLM-RoBERTa adaptation."""

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphex import bpe
from morphex.romanize import normalize_hinglish
from morphex.segment import Segmenter
from morphex.xlmr import (
    HinglishTokenizer,
    configure_trainable_parameters,
    initialize_xlmr_vocabulary,
    mean_pool,
    mask_language_batch,
    retrieval_metrics,
    symmetric_contrastive_loss,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_training_state(path, state):
    path = Path(path)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="training-state-", suffix=".tmp", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_config_hash(config):
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_texts(path, column):
    return [
        normalize_hinglish(text or "")
        for text in pq.read_table(path, columns=[column])[column].to_pylist()
    ]


def load_pairs(path):
    rows = pq.read_table(path, columns=["hinglish", "english"]).to_pylist()
    return [
        (normalize_hinglish(row["hinglish"] or ""),
         normalize_hinglish(row["english"] or ""))
        for row in rows
        if (row["hinglish"] or "").strip() and (row["english"] or "").strip()
    ]


def build_tokenizer(tokenizer_path, variant, training_texts):
    data = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    if variant == "morphex":
        counts = Counter(
            word for text in training_texts for word in bpe.split_words(text)
        )
        segmenter = Segmenter(counts)
        tokenizer = bpe.Tokenizer(data["vocab"], data["merges"], segmenter)
        return HinglishTokenizer(tokenizer, variant, segmenter.words)
    return HinglishTokenizer(
        bpe.Tokenizer(data["vocab"], data["merges"], bpe.whole_word), variant
    )


def make_batches(texts, tokenizer, batch_size, max_length, pad_id, device):
    encoded = [tokenizer.encode(text, max_length) for text in texts]
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        width = max(map(len, batch))
        input_ids = torch.full(
            (len(batch), width), pad_id, dtype=torch.long, device=device
        )
        for row, ids in enumerate(batch):
            input_ids[row, :len(ids)] = torch.tensor(ids, device=device)
        attention_mask = input_ids.ne(pad_id)
        yield input_ids, attention_mask


def embed_texts(model, texts, tokenizer, batch_size, max_length, device, custom=False):
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            if custom:
                inputs = next(make_batches(
                    batch_texts, tokenizer, batch_size, max_length, 0, device
                ))
                input_ids, attention_mask = inputs
            else:
                batch = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
            encoder = model.base_model if hasattr(model, "base_model") else model
            hidden = encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            vectors.append(mean_pool(hidden, attention_mask).cpu())
    return torch.cat(vectors)


def evaluate_retrieval(model, hinglish, english, tokenizer, batch_size, max_length,
                       device, custom=False):
    queries = embed_texts(
        model, hinglish, tokenizer, batch_size, max_length, device, custom
    )
    candidates = embed_texts(
        model, english, tokenizer, batch_size, max_length, device, custom
    )
    return retrieval_metrics(queries @ candidates.T)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("bpe", "morphex"), default="morphex")
    parser.add_argument("--objective", choices=("contrastive", "mlm"), default="contrastive")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--base-model", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--train-file", type=Path,
                        default=Path("data/frozen/tokenizer_dev_train_only.parquet"))
    parser.add_argument("--semantics-dir", type=Path,
                        default=Path("data/frozen/semantics"))
    parser.add_argument("--evaluate-test", action="store_true",
                        help="include the held-out test split; use only for a final run")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--contrastive-temperature", type=float, default=0.05)
    parser.add_argument("--unfreeze-last-layers", type=int, default=1,
                        help="train this many final XLM-R layers; use 0 for embeddings-only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="save a resumable training state every N optimizer steps")
    args = parser.parse_args()

    if args.batch_size is None:
        args.batch_size = 16 if args.objective == "contrastive" else 1
    if args.gradient_accumulation_steps is None:
        args.gradient_accumulation_steps = 1 if args.objective == "contrastive" else 8
    if args.learning_rate is None:
        args.learning_rate = 2e-5 if args.objective == "contrastive" else 5e-5
    if (args.max_steps < 1 or args.batch_size < 1
            or args.gradient_accumulation_steps < 1):
        parser.error("step and batch sizes must be positive")
    if args.objective == "contrastive" and args.batch_size < 2:
        parser.error("contrastive training requires --batch-size >= 2")
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    if args.learning_rate <= 0 or args.gradient_clip_norm <= 0:
        parser.error("--learning-rate and --gradient-clip-norm must be positive")
    if args.contrastive_temperature <= 0:
        parser.error("--contrastive-temperature must be positive")
    if args.unfreeze_last_layers < 0:
        parser.error("--unfreeze-last-layers cannot be negative")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    args.tokenizer = args.tokenizer or Path(
        "artifacts/morphex_norm16k/tokenizer.json"
        if args.variant == "morphex"
        else "artifacts/bpe_norm16k/tokenizer.json"
    )
    args.output_dir = args.output_dir or Path(
        f"artifacts/encoder/xlmr_{args.variant}_{args.objective}"
    )
    if not args.tokenizer.is_file():
        parser.error(f"tokenizer file does not exist: {args.tokenizer}")

    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    print(f"device={device}; mixed_precision={use_fp16}; max_length={args.max_length}")

    train_texts = load_texts(args.train_file, "text")
    train_texts = [text for text in train_texts if text]
    if not train_texts:
        parser.error(f"no non-empty training text found in {args.train_file}")
    tokenizer = build_tokenizer(args.tokenizer, args.variant, train_texts)
    source_tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    training_pairs = []
    if args.objective == "contrastive":
        training_pairs = load_pairs(args.semantics_dir / "train.parquet")
        if len(training_pairs) < args.batch_size:
            parser.error("PHINC train split has fewer pairs than the contrastive batch size")
        random.Random(args.seed).shuffle(training_pairs)

    semantics = {}
    split_names = ("val", "test") if args.evaluate_test else ("val",)
    for split in split_names:
        pairs = load_pairs(args.semantics_dir / f"{split}.parquet")
        semantics[split] = (
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
        )

    training_data_path = (
        args.train_file if args.objective == "mlm"
        else args.semantics_dir / "train.parquet"
    )
    semantic_hashes = {
        split: sha256_file(args.semantics_dir / f"{split}.parquet")
        for split in split_names
    }
    if args.objective == "contrastive":
        semantic_hashes["train"] = sha256_file(args.semantics_dir / "train.parquet")
    precision = "fp16" if use_fp16 else "fp32"
    config = {
        "base_model": args.base_model,
        "variant": args.variant,
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "training_data_sha256": sha256_file(training_data_path),
        "tokenizer_training_data_sha256": sha256_file(args.train_file),
        "semantics": semantic_hashes,
        "seed": args.seed,
        "objective": args.objective,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "gradient_clip_norm": args.gradient_clip_norm,
        "contrastive_temperature": args.contrastive_temperature,
        "unfreeze_last_layers": args.unfreeze_last_layers,
        "checkpoint_every": args.checkpoint_every,
        "precision": precision,
    }
    config_hash = run_config_hash(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing.get("config_hash") != config_hash:
            parser.error(f"finished run has a different config hash: {metrics_path}")
        print(f"finished run already exists with matching config; skipping: {args.output_dir}")
        return
    checkpoint_path = args.output_dir / "training_state.pt"
    for partial in args.output_dir.glob("training-state-*.tmp"):
        partial.unlink()

    print("evaluating untouched XLM-R retrieval baseline...", flush=True)
    baseline = AutoModel.from_pretrained(args.base_model).to(device)
    baseline_metrics = {
        split: evaluate_retrieval(
            baseline, pairs[0], pairs[1], source_tokenizer, 8,
            args.max_length, device,
        )
        for split, pairs in semantics.items()
    }
    del baseline
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("loading XLM-R and initializing the swapped vocabulary...", flush=True)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model)
    initialize_xlmr_vocabulary(model, source_tokenizer, tokenizer.tokenizer.vocab)
    try:
        trainable_parameter_count = configure_trainable_parameters(
            model,
            args.unfreeze_last_layers,
            train_mlm_head=args.objective == "mlm",
        )
    except ValueError as error:
        parser.error(str(error))
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.to(device)
    print(
        f"trainable_parameters={trainable_parameter_count:,}/"
        f"{total_parameter_count:,}; unfreeze_last_layers={args.unfreeze_last_layers}",
        flush=True,
    )

    print("evaluating the vocabulary swap before adaptation...", flush=True)
    initial_metrics = {
        split: evaluate_retrieval(
            model.base_model, pairs[0], pairs[1], tokenizer, 8,
            args.max_length, device, custom=True,
        )
        for split, pairs in semantics.items()
    }

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    resume_state = None
    if checkpoint_path.exists():
        resume_state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if resume_state.get("config_hash") != config_hash:
            parser.error(f"checkpoint has a different config hash: {checkpoint_path}")
        model.load_state_dict(resume_state["trainable_model"], strict=False)
        optimizer.load_state_dict(resume_state["optimizer"])
        scaler.load_state_dict(resume_state["scaler"])

    shuffled = list(train_texts) if args.objective == "mlm" else []
    random.Random(args.seed).shuffle(shuffled)
    micro_batch_count = args.max_steps * args.gradient_accumulation_steps
    optimizer.zero_grad(set_to_none=True)
    model.train()
    start_step = 0
    total_loss = 0.0
    if resume_state is not None:
        start_step = resume_state["step"]
        total_loss = resume_state["total_loss"]
        random.setstate(resume_state["python_rng"])
        torch.set_rng_state(resume_state["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(resume_state["cuda_rng"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    step_loss = 0.0
    for micro_step in range(start_step * args.gradient_accumulation_steps,
                            micro_batch_count):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            if args.objective == "mlm":
                start = (micro_step * args.batch_size) % len(shuffled)
                batch_texts = [
                    shuffled[(start + offset) % len(shuffled)]
                    for offset in range(args.batch_size)
                ]
                inputs, attention_mask = next(make_batches(
                    batch_texts, tokenizer, args.batch_size, args.max_length, 0, device
                ))
                masked, labels = mask_language_batch(inputs, len(tokenizer.ids))
                output = model(
                    input_ids=masked, attention_mask=attention_mask, labels=labels
                )
                loss = output.loss / args.gradient_accumulation_steps
            else:
                start = (micro_step * args.batch_size) % len(training_pairs)
                batch_pairs = [
                    training_pairs[(start + offset) % len(training_pairs)]
                    for offset in range(args.batch_size)
                ]
                paired_texts = [pair[0] for pair in batch_pairs]
                paired_texts.extend(pair[1] for pair in batch_pairs)
                input_ids, attention_mask = next(make_batches(
                    paired_texts, tokenizer, args.batch_size * 2,
                    args.max_length, 0, device,
                ))
                hidden = model.base_model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state
                embeddings = mean_pool(hidden, attention_mask)
                hinglish_embeddings, english_embeddings = embeddings.split(
                    args.batch_size
                )
                loss = symmetric_contrastive_loss(
                    hinglish_embeddings,
                    english_embeddings,
                    args.contrastive_temperature,
                ) / args.gradient_accumulation_steps
        scaler.scale(loss).backward()
        current_loss = loss.item() * args.gradient_accumulation_steps
        total_loss += current_loss
        step_loss += current_loss
        if (micro_step + 1) % args.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step = (micro_step + 1) // args.gradient_accumulation_steps
            if step == 1 or step % 25 == 0 or step == args.max_steps:
                print(
                    f"step={step}/{args.max_steps}; "
                    f"loss={step_loss / args.gradient_accumulation_steps:.4f}; "
                    f"mean_loss={total_loss / step:.4f}",
                    flush=True,
                )
            step_loss = 0.0
            if step % args.checkpoint_every == 0 or step == args.max_steps:
                save_training_state(checkpoint_path, {
                    "config_hash": config_hash,
                    "step": step,
                    "total_loss": total_loss,
                    "trainable_model": {
                        name: parameter.detach().cpu()
                        for name, parameter in model.named_parameters()
                        if parameter.requires_grad
                    },
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()
                    if device.type == "cuda" else [],
                })

    print("evaluating adapted XLM-R retrieval...", flush=True)
    adapted_metrics = {
        split: evaluate_retrieval(
            model.base_model, pairs[0], pairs[1], tokenizer, 8,
            args.max_length, device, custom=True,
        )
        for split, pairs in semantics.items()
    }
    peak_gpu_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if device.type == "cuda"
        else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output_dir / "tokenizer.json")
    model.save_pretrained(args.output_dir)
    source_tokenizer.save_pretrained(args.output_dir / "source_tokenizer")
    result = {
        "config_hash": config_hash,
        "config": config,
        "base_model": args.base_model,
        "variant": args.variant,
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "training_data_sha256": sha256_file(training_data_path),
        "tokenizer_training_data_sha256": sha256_file(args.train_file),
        "training_pair_count": len(training_pairs) if training_pairs else None,
        "semantics": {
            split: sha256_file(args.semantics_dir / f"{split}.parquet")
            for split in semantics
        },
        "test_split_included": args.evaluate_test,
        "config": {
            "seed": args.seed,
            "objective": args.objective,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "learning_rate": args.learning_rate,
            "gradient_clip_norm": args.gradient_clip_norm,
            "contrastive_temperature": args.contrastive_temperature,
            "unfreeze_last_layers": args.unfreeze_last_layers,
            "trainable_parameters": trainable_parameter_count,
            "total_parameters": total_parameter_count,
            "frozen_transformer": args.unfreeze_last_layers == 0,
            "trainable": (
                "embeddings, MLM transform, and selected final layers"
                if args.objective == "mlm"
                else "embeddings and selected final layers"
            ),
            "precision": "fp16" if use_fp16 else "fp32",
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
        },
        "runtime": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device)
            if device.type == "cuda" else None,
        },
        "mean_training_objective": total_loss / args.max_steps,
        "retrieval": {
            "untouched_xlmr": baseline_metrics,
            "vocabulary_swap_initial": initial_metrics,
            "adapted": adapted_metrics,
        },
    }
    metrics_path.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    checkpoint_path.unlink(missing_ok=True)
    print(json.dumps(result["retrieval"], indent=2))


if __name__ == "__main__":
    main()
