"""Phase 1: standard BPE baseline.

Trains on the train-only dev sample and scores on corpus validation.
The test split is not touched.
"""
import argparse, hashlib, json, sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphex import bpe
from morphex.segment import Segmenter
from morphex.romanize import normalize_hinglish

CONFIG = {"vocab_size": 16_000, "min_frequency": 2, "limit_alphabet": 500,
          "min_word_count": 2}

def texts(path):
    normalized = (normalize_hinglish(text or "")
                  for text in pq.read_table(path, columns=["text"])["text"].to_pylist())
    return [text for text in normalized if text]

def count_words(lines, min_count):
    counts = Counter()
    for line in lines:
        counts.update(bpe.split_words(line))
    return {w: n for w, n in counts.items() if n >= min_count}

def evaluate(tok, lines):
    words = tokens = unknown = 0
    for line in lines:
        out = tok.tokenize(line)
        words += len(bpe.split_words(line))
        tokens += len(out)
        unknown += out.count(bpe.UNK)
    return {"sentences": len(lines), "words": words, "tokens": tokens,
            "tokens_per_word": round(tokens / words, 4),
            "unknown_rate": round(unknown / tokens, 6)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    ap.add_argument("--morphex", action="store_true", help="no merges across rule splits")
    ap.add_argument("--out", type=Path, help="default: artifacts/bpe_baseline or artifacts/morphex")
    ap.add_argument("--vocab-size", type=int, default=CONFIG["vocab_size"])
    args = ap.parse_args()
    cfg = {**CONFIG, "vocab_size": args.vocab_size}
    args.out = args.out or Path("artifacts/morphex" if args.morphex else "artifacts/bpe_baseline")

    train_file = args.frozen / "tokenizer_dev_train_only.parquet"
    print("counting words...", flush=True)
    counts = count_words(texts(train_file), cfg["min_word_count"])
    print(f"training on {len(counts):,} unique words...", flush=True)
    segment = Segmenter(counts) if args.morphex else bpe.whole_word
    tok = bpe.train(counts, cfg["vocab_size"], cfg["min_frequency"], cfg["limit_alphabet"], segment)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = args.out / "tokenizer.json"
    saved.write_bytes(json.dumps(tok.to_dict()).encode())
    result = {
        "config": cfg, "morphex": args.morphex, "unique_train_words": len(counts),
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
        "actual_vocab_size": len(tok.vocab),
        "corpus_val": evaluate(tok, texts(args.frozen / "corpus_val.parquet")),
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
