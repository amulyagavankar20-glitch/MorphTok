"""Fit calibrated linear intent heads on cached XLM-R-family embeddings."""

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphex.romanize import normalize_hinglish
from morphex.xlmr import HinglishTokenizer, mean_pool

VARIANTS = ("xlmr", "bpe", "morphex")
REGIMES = {"5": 5, "10": 10, "20": 20, "all": None}
SEEDS = (42, 43, 44)
TEST_SPLITS = ("test", "test_noisy_realistic", "test_noisy_heavy")
SPLIT_FILES = {
    "train": "train.parquet",
    "validation": "val.parquet",
    "test": "test.parquet",
    "test_noisy_realistic": "test_noisy_realistic.parquet",
    "test_noisy_heavy": "test_noisy_heavy.parquet",
}
C_VALUES = (0.01, 0.1, 1.0, 10.0)
CONFIDENCE_THRESHOLDS = (0.5, 0.7, 0.9)
ECE_BINS = 15
LOGISTIC_PARAMETERS = inspect.signature(LogisticRegression).parameters


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def checkpoint_fingerprint(checkpoint, revision=None, resolved_revision=None):
    checkpoint = str(checkpoint)
    path = Path(checkpoint)
    files = []
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file()
            and (
                candidate.name == "config.json"
                or candidate.name.endswith(".safetensors")
                or candidate.name.startswith("pytorch_model")
                and candidate.suffix == ".bin"
            )
        )
    file_state = [
        {
            "path": str(file.relative_to(path)) if path.is_dir() else file.name,
            "size": file.stat().st_size,
            "mtime_ns": file.stat().st_mtime_ns,
        }
        for file in files
    ]
    return stable_hash({
        "checkpoint": checkpoint,
        "revision": revision,
        "resolved_revision": resolved_revision,
        "files": file_state,
    })


def load_retail_split(path):
    table = pq.read_table(path, columns=("text", "label"))
    rows = table.to_pylist()
    if not rows:
        raise ValueError(f"{path}: split is empty")
    texts, labels = [], []
    for row_index, row in enumerate(rows):
        text, label = row["text"], row["label"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: row {row_index} has empty or invalid text")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{path}: row {row_index} has empty or invalid label")
        texts.append(text)
        labels.append(label)
    return texts, labels


def load_retail_data(retail_dir):
    retail_dir = Path(retail_dir)
    texts, labels, hashes = {}, {}, {}
    for split, filename in SPLIT_FILES.items():
        path = retail_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing retail split: {path}")
        texts[split], labels[split] = load_retail_split(path)
        hashes[split] = sha256_file(path)

    classes = set(labels["train"])
    if len(classes) < 2:
        raise ValueError("training split must contain at least two intents")
    for split, split_labels in labels.items():
        unknown = set(split_labels) - classes
        if unknown:
            raise ValueError(
                f"{split} contains intents absent from train: {sorted(unknown)}"
            )
    return texts, labels, hashes


def tokenizer_fingerprint(tokenizer, variant, tokenizer_path=None):
    if tokenizer_path is not None:
        return sha256_file(tokenizer_path)
    return stable_hash({
        "variant": variant,
        "vocabulary": tokenizer.get_vocab(),
        "special_tokens": {
            "pad": tokenizer.pad_token_id,
            "unk": tokenizer.unk_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
        },
    })


def build_tokenizer(checkpoint, variant, tokenizer_file=None, revision=None):
    from transformers import AutoTokenizer

    if variant == "xlmr":
        checkpoint_path = Path(checkpoint)
        source_tokenizer = checkpoint_path / "source_tokenizer"
        tokenizer_source = (
            str(source_tokenizer) if source_tokenizer.is_dir() else str(checkpoint)
        )
        kwargs = {"revision": revision} if revision else {}
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **kwargs)
        return tokenizer, False, None

    checkpoint_path = Path(checkpoint)
    embedded = checkpoint_path / "tokenizer.json"
    has_embedded = checkpoint_path.is_dir() and embedded.is_file()
    if has_embedded:
        data = json.loads(embedded.read_text(encoding="utf-8"))
        embedded_variant = data.get("variant", "bpe")
        if embedded_variant != variant:
            raise ValueError(
                f"checkpoint tokenizer is {embedded_variant!r}, "
                f"not requested {variant!r}: {embedded}"
            )

    if tokenizer_file is not None:
        path = Path(tokenizer_file)
        if has_embedded and sha256_file(path) != sha256_file(embedded):
            raise ValueError(
                f"tokenizer file does not match the checkpoint tokenizer: {path}"
            )
    elif has_embedded:
        path = embedded
    else:
        repo_root = Path(__file__).resolve().parents[1]
        path = repo_root / "artifacts" / f"{variant}_norm16k" / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer file does not exist: {path}")
    tokenizer = HinglishTokenizer.load(path)
    if tokenizer.variant != variant:
        raise ValueError(
            f"tokenizer file variant {tokenizer.variant!r} does not match {variant!r}"
        )
    return tokenizer, True, path


def tokenizer_vocab_size(tokenizer, custom):
    if custom:
        return max(tokenizer.ids.values()) + 1
    return max(tokenizer.get_vocab().values()) + 1


def encode_batch(texts, tokenizer, custom, max_length, device):
    normalized = [normalize_hinglish(text) for text in texts]
    if custom:
        pad_id = tokenizer.ids["[PAD]"]
        encoded = [tokenizer.encode(text, max_length) for text in normalized]
        width = max(len(ids) for ids in encoded)
        input_ids = torch.full(
            (len(encoded), width), pad_id, dtype=torch.long, device=device
        )
        for row_index, ids in enumerate(encoded):
            input_ids[row_index, :len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
        attention_mask = input_ids.ne(pad_id)
        return input_ids, attention_mask

    batch = tokenizer(
        normalized,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return batch["input_ids"].to(device), batch["attention_mask"].to(device)


def embed_texts(model, texts, tokenizer, custom, batch_size, max_length, device):
    if not texts:
        raise ValueError("cannot embed an empty split")
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            input_ids, attention_mask = encode_batch(
                texts[start:start + batch_size],
                tokenizer,
                custom,
                max_length,
                device,
            )
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            vectors.append(mean_pool(output.last_hidden_state, attention_mask).cpu())
    return torch.cat(vectors).numpy().astype(np.float32, copy=False)


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_or_create_embeddings(
    cache_dir,
    checkpoint_key,
    variant,
    split,
    source_sha256,
    row_count,
    tokenizer_hash,
    max_length,
    embed,
):
    cache_dir = Path(cache_dir) / checkpoint_key / variant
    cache_path = cache_dir / f"{split}.npy"
    metadata_path = cache_dir / f"{split}.json"
    expected = {
        "checkpoint_fingerprint": checkpoint_key,
        "variant": variant,
        "split": split,
        "source_sha256": source_sha256,
        "row_count": row_count,
        "tokenizer_sha256": tokenizer_hash,
        "max_length": max_length,
    }

    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata == expected:
            embeddings = np.load(cache_path, allow_pickle=False)
            if (
                embeddings.ndim == 2
                and embeddings.shape[0] == row_count
                and np.isfinite(embeddings).all()
            ):
                return embeddings
            raise ValueError(f"invalid embedding cache shape or values: {cache_path}")
        print(f"Embedding cache metadata changed; rebuilding {cache_path}")
    elif cache_path.exists() or metadata_path.exists():
        print(f"Embedding cache is incomplete; rebuilding {cache_path}")

    embeddings = np.asarray(embed(), dtype=np.float32)
    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != row_count
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError(
            f"embedder returned invalid vectors for {split}: {embeddings.shape}"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=cache_dir, prefix=split + ".", suffix=".npy", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            np.save(stream, embeddings, allow_pickle=False)
        os.replace(temporary_path, cache_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    atomic_write_json(metadata_path, expected)
    return embeddings


def few_shot_indices(labels, classes, shots, seed):
    if shots is None:
        return np.arange(len(labels), dtype=np.int64)
    rng = random.Random(seed)
    selected = []
    labels = np.asarray(labels)
    for label in classes:
        indices = np.flatnonzero(labels == label).tolist()
        rng.shuffle(indices)
        selected.extend(indices[:min(shots, len(indices))])
    return np.asarray(sorted(selected), dtype=np.int64)


def classifier_logits(classifier, embeddings):
    scores = np.asarray(classifier.decision_function(embeddings), dtype=np.float64)
    if scores.ndim == 1:
        scores = np.column_stack((-scores / 2.0, scores / 2.0))
    return scores


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def negative_log_likelihood(logits, labels, classes, temperature):
    label_indices = {label: index for index, label in enumerate(classes)}
    target_indices = np.asarray([label_indices[label] for label in labels])
    scaled = logits / temperature
    maximum = np.max(scaled, axis=1, keepdims=True)
    log_normalizer = maximum[:, 0] + np.log(
        np.exp(scaled - maximum).sum(axis=1)
    )
    return float(np.mean(log_normalizer - scaled[np.arange(len(labels)), target_indices]))


def fit_temperature(logits, labels, classes):
    if logits.ndim != 2 or logits.shape[1] != len(classes):
        raise ValueError("validation logits do not match the class list")
    lower, upper = math.log(1e-3), math.log(1e3)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    def objective(log_temperature):
        return negative_log_likelihood(
            logits, labels, classes, math.exp(log_temperature)
        )

    left_value, right_value = objective(left), objective(right)
    for _ in range(80):
        if left_value <= right_value:
            upper, right, right_value = right, left, left_value
            left = upper - ratio * (upper - lower)
            left_value = objective(left)
        else:
            lower, left, left_value = left, right, right_value
            right = lower + ratio * (upper - lower)
            right_value = objective(right)

    candidates = (1.0, math.exp(lower), math.exp(upper), math.exp((lower + upper) / 2))
    return min(candidates, key=lambda temperature: objective(math.log(temperature)))


def choose_classifier(
    train_embeddings,
    train_labels,
    validation_embeddings,
    validation_labels,
    classes,
    seed,
    c_values=C_VALUES,
):
    best = None
    for c_value in c_values:
        parameters = {
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": seed,
        }
        if "alpha" in LOGISTIC_PARAMETERS:
            parameters["alpha"] = 1.0 / c_value
        else:
            parameters["C"] = c_value
        classifier = LogisticRegression(**parameters)
        classifier.fit(train_embeddings, train_labels)
        validation_logits = classifier_logits(classifier, validation_embeddings)
        validation_predictions = np.asarray(classifier.classes_)[
            validation_logits.argmax(axis=1)
        ]
        macro_f1 = f1_score(
            validation_labels,
            validation_predictions,
            labels=list(classes),
            average="macro",
            zero_division=0,
        )
        accuracy = accuracy_score(validation_labels, validation_predictions)
        candidate = (float(macro_f1), float(accuracy), -float(c_value))
        if best is None or candidate > best[0]:
            best = (candidate, classifier, c_value, validation_logits)

    _, classifier, selected_c, validation_logits = best
    temperature = fit_temperature(validation_logits, validation_labels, classes)
    return classifier, selected_c, temperature, float(best[0][0]), negative_log_likelihood(
        validation_logits, validation_labels, classes, temperature
    )


def predict_with_confidence(classifier, embeddings, temperature):
    probabilities = softmax(classifier_logits(classifier, embeddings) / temperature)
    predictions = np.asarray(classifier.classes_)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    return predictions, confidence


def expected_calibration_error(confidence, correct, bins=ECE_BINS):
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for bin_index in range(bins):
        if bin_index == bins - 1:
            in_bin = (
                (confidence >= boundaries[bin_index])
                & (confidence <= boundaries[bin_index + 1])
            )
        else:
            in_bin = (
                (confidence >= boundaries[bin_index])
                & (confidence < boundaries[bin_index + 1])
            )
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(confidence[in_bin].mean())
            )
    return ece


def classification_metrics(gold, predicted, confidence, classes):
    correct = np.asarray(gold) == np.asarray(predicted)
    confidence = np.asarray(confidence, dtype=np.float64)
    metrics = {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(
            gold,
            predicted,
            labels=list(classes),
            average="macro",
            zero_division=0,
        )),
        "ece": expected_calibration_error(confidence, correct),
        "accuracy_at_confidence": {},
    }
    for threshold in CONFIDENCE_THRESHOLDS:
        selected = confidence >= threshold
        selected_count = int(selected.sum())
        metrics["accuracy_at_confidence"][f"{threshold:.1f}"] = {
            "accuracy": (
                float(correct[selected].mean()) if selected_count else None
            ),
            "coverage": float(selected.mean()),
        }
    return metrics


def atomic_write_predictions(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(
                stream,
                fieldnames=("split", "row_index", "gold", "predicted", "confidence"),
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_experiments(
    embeddings,
    labels,
    data_hashes,
    checkpoint,
    checkpoint_key,
    variant,
    results_dir,
    max_length=128,
    tokenizer_hash=None,
):
    classes = tuple(sorted(set(labels["train"])))
    if len(classes) < 2:
        raise ValueError("training data must contain at least two intents")

    for split, split_labels in labels.items():
        unknown = set(split_labels) - set(classes)
        if unknown:
            raise ValueError(
                f"{split} contains intents absent from train: {sorted(unknown)}"
            )
        if len(embeddings[split]) != len(split_labels):
            raise ValueError(f"embedding and label row counts differ for {split}")

    results_dir = Path(results_dir)
    for regime, shots in REGIMES.items():
        for seed in SEEDS:
            indices = few_shot_indices(
                labels["train"], classes, shots, seed
            )
            train_labels = np.asarray(labels["train"])[indices]
            classifier, selected_c, temperature, val_macro_f1, val_nll = (
                choose_classifier(
                    embeddings["train"][indices],
                    train_labels,
                    embeddings["validation"],
                    labels["validation"],
                    classes,
                    seed,
                )
            )
            test_metrics = {}
            prediction_rows = []
            for split in TEST_SPLITS:
                predicted, confidence = predict_with_confidence(
                    classifier, embeddings[split], temperature
                )
                gold = labels[split]
                test_metrics[split] = classification_metrics(
                    gold, predicted, confidence, classes
                )
                prediction_rows.extend(
                    {
                        "split": split,
                        "row_index": row_index,
                        "gold": label,
                        "predicted": str(predicted[row_index]),
                        "confidence": f"{confidence[row_index]:.10f}",
                    }
                    for row_index, label in enumerate(gold)
                )

            run_name = f"{variant}_{regime}_seed{seed}"
            output_dir = results_dir / run_name
            configuration = {
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_key,
                "tokenizer_variant": variant,
                "tokenizer_sha256": tokenizer_hash,
                "max_length": max_length,
                "regime": regime,
                "seed": seed,
                "selected_c": float(selected_c),
                "c_values": list(C_VALUES),
                "temperature": float(temperature),
                "data_sha256": data_hashes,
            }
            config_hash = stable_hash(configuration)
            metrics_path = output_dir / "metrics.json"
            if metrics_path.is_file():
                existing = json.loads(metrics_path.read_text(encoding="utf-8"))
                if existing.get("config_hash") != config_hash:
                    raise ValueError(
                        f"refusing to overwrite result run with a different config: "
                        f"{metrics_path}"
                    )

            result = {
                "config_hash": config_hash,
                "variant": variant,
                "regime": regime,
                "seed": seed,
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_key,
                "classes": list(classes),
                "training": {
                    "examples": int(len(indices)),
                    "examples_per_intent": dict(Counter(train_labels)),
                },
                "validation_selection": {
                    "criterion": "macro_f1",
                    "selected_c": float(selected_c),
                    "macro_f1": val_macro_f1,
                    "temperature": float(temperature),
                    "calibrated_nll": float(val_nll),
                },
                "test_metrics": test_metrics,
            }
            atomic_write_json(metrics_path, result)
            atomic_write_predictions(output_dir / "predictions.csv", prediction_rows)
            print(f"Wrote {output_dir}")


def synthetic_embeddings(seed=20261219, rows=20):
    classes = ("intent_a", "intent_b", "intent_c")
    centers = np.asarray([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
    ])
    embeddings, labels = {}, {}
    for split_index, split in enumerate(SPLIT_FILES):
        rng = np.random.default_rng(seed + split_index)
        split_labels = [classes[index % len(classes)] for index in range(rows)]
        split_embeddings = np.vstack([
            centers[classes.index(label)] + rng.normal(0.0, 0.35, 4)
            for label in split_labels
        ]).astype(np.float32)
        embeddings[split] = split_embeddings
        labels[split] = split_labels
    return embeddings, labels


def run_smoke(results_dir=None):
    embeddings, labels = synthetic_embeddings()
    hashes = {
        split: stable_hash({
            "labels": labels[split],
            "embeddings": embeddings[split].tolist(),
        })
        for split in labels
    }
    if results_dir is not None:
        run_experiments(
            embeddings, labels, hashes, "synthetic", "synthetic",
            "morphex", results_dir,
        )
        return 12

    with tempfile.TemporaryDirectory(prefix="morphex-intent-smoke-") as directory:
        run_experiments(
            embeddings, labels, hashes, "synthetic", "synthetic",
            "morphex", directory,
        )
        run_count = sum(
            1 for path in Path(directory).glob("morphex_*_seed*/metrics.json")
            if path.is_file()
        )
        if run_count != 12:
            raise RuntimeError(f"smoke run wrote {run_count} runs, expected 12")
    return run_count


def run_from_checkpoint(args):
    from transformers import AutoModel

    texts, labels, data_hashes = load_retail_data(args.retail_dir)
    tokenizer, custom, tokenizer_path = build_tokenizer(
        args.checkpoint, args.tokenizer_variant, args.tokenizer_file, args.revision
    )
    tokenizer_hash = tokenizer_fingerprint(
        tokenizer, args.tokenizer_variant, tokenizer_path
    )
    model_kwargs = {"revision": args.revision} if args.revision else {}
    model = AutoModel.from_pretrained(args.checkpoint, **model_kwargs)
    if model.config.model_type != "xlm-roberta":
        raise ValueError(
            f"expected an XLM-RoBERTa checkpoint, got {model.config.model_type!r}"
        )
    model_vocab_size = model.get_input_embeddings().num_embeddings
    requested_vocab_size = tokenizer_vocab_size(tokenizer, custom)
    if model_vocab_size != requested_vocab_size:
        raise ValueError(
            f"checkpoint embedding vocabulary has {model_vocab_size} rows but "
            f"{args.tokenizer_variant} tokenizer has {requested_vocab_size} IDs"
        )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    model.to(device)
    model.eval()
    checkpoint_key = checkpoint_fingerprint(
        args.checkpoint,
        revision=args.revision,
        resolved_revision=getattr(model.config, "_commit_hash", None),
    )

    vectors = {}
    for split, split_texts in texts.items():
        path = Path(args.retail_dir) / SPLIT_FILES[split]
        vectors[split] = load_or_create_embeddings(
            args.cache_dir,
            checkpoint_key,
            args.tokenizer_variant,
            split,
            data_hashes[split],
            len(split_texts),
            tokenizer_hash,
            args.max_length,
            lambda split_texts=split_texts: embed_texts(
                model,
                split_texts,
                tokenizer,
                custom,
                args.batch_size,
                args.max_length,
                device,
            ),
        )
        print(f"Cached {split}: {len(vectors[split])} embeddings")

    return run_experiments(
        vectors,
        labels,
        data_hashes,
        args.checkpoint,
        checkpoint_key,
        args.tokenizer_variant,
        args.results_dir,
        args.max_length,
        tokenizer_hash,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="adapted XLM-R checkpoint or base model ID")
    parser.add_argument(
        "--tokenizer-variant", choices=VARIANTS,
        help="tokenizer paired with the encoder checkpoint",
    )
    parser.add_argument("--tokenizer-file", type=Path)
    parser.add_argument("--revision", help="optional Hugging Face model revision")
    parser.add_argument("--retail-dir", type=Path, default=Path("data/retail"))
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("artifacts/intent-embeddings")
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        runs = run_smoke(args.results_dir)
        print(f"SMOKE OK: 3 intents, 20 rows per split, {runs} runs")
        return
    if not args.checkpoint or not args.tokenizer_variant:
        parser.error("--checkpoint and --tokenizer-variant are required unless --smoke is used")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    if args.results_dir is None:
        args.results_dir = Path("results/intent")
    run_from_checkpoint(args)


if __name__ == "__main__":
    main()
