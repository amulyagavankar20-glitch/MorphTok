"""Blank sheets for hand-marking morpheme boundaries in everyday corpus words.

gold_dev.csv is for writing and tuning split rules. gold_test.csv is for final scoring
only: do not look at it while writing rules.
"""
import argparse, csv, hashlib, re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphex import bpe
from train_bpe_baseline import texts

def draw(counts, n):
    """Repeatable sample without replacement; frequent words are more likely."""
    def key(word):
        h = hashlib.sha256(word.encode()).digest()[:8]
        u = (int.from_bytes(h, "big") + 1) / (2**64 + 1)
        return u ** (1 / counts[word])
    return sorted(counts, key=key, reverse=True)[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    ap.add_argument("--out", type=Path, default=Path("data/gold"))
    ap.add_argument("--dev", type=int, default=200)
    ap.add_argument("--test", type=int, default=300)
    args = ap.parse_args()

    counts = Counter()
    for line in texts(args.frozen / "tokenizer_dev_train_only.parquet"):
        counts.update(w for w in bpe.split_words(line) if re.fullmatch(r"[a-z]{4,}", w))
    words = draw(counts, args.dev + args.test)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in [("gold_dev", words[: args.dev]), ("gold_test", words[args.dev :])]:
        path = args.out / f"{name}.csv"
        if path.exists():
            print(f"{path} exists, left as it is")
            continue
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["word", "corpus_count", "split"])
            w.writerows([word, counts[word], ""] for word in part)
        print(f"wrote {path}: {len(part)} words")

if __name__ == "__main__":
    main()
