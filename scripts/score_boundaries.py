"""Boundary precision, recall and F1 of the split rules and the BPE baseline on a gold file."""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphex import bpe
from morphex.segment import Segmenter
from train_bpe_baseline import CONFIG, count_words, texts

def cuts(parts):
    pos, out = 0, set()
    for p in parts[:-1]:
        pos += len(p)
        out.add(pos)
    return out

def read_gold(path):
    """Accepts the tab-separated dev file or a filled-in CSV sheet."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ","))
    gold = {}
    for r in rows:
        word, split = r["word"].strip(), (r["split"] or "").strip()
        if not split or split.lower() == "skip":
            continue
        if split.replace("|", "") != word:
            sys.exit(f"{path}: '{split}' does not spell '{word}'")
        gold[word] = split.split("|")
    if not gold:
        sys.exit(f"{path}: no filled rows")
    return gold

def score(gold, split_word):
    hit = found = wanted = exact = 0
    for word, parts in gold.items():
        g, p = cuts(parts), cuts(split_word(word))
        hit, found, wanted = hit + len(g & p), found + len(p), wanted + len(g)
        exact += g == p
    precision, recall = hit / found if found else 0.0, hit / wanted if wanted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return (f"precision {precision:.1%} | recall {recall:.1%} | F1 {f1:.1%} | "
            f"words exactly right {exact / len(gold):.1%}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=Path("gold/gold_dev.tsv"))
    ap.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    ap.add_argument("--baseline", type=Path, default=Path("artifacts/bpe_baseline/tokenizer.json"))
    ap.add_argument("--morphex", type=Path, default=Path("artifacts/morphex/tokenizer.json"))
    args = ap.parse_args()

    gold = read_gold(args.gold)
    counts = count_words(texts(args.frozen / "tokenizer_dev_train_only.parquet"),
                         CONFIG["min_word_count"])
    segment = Segmenter(counts)
    def load(path, segment=bpe.whole_word):
        saved = json.loads(path.read_text())
        tok = bpe.Tokenizer(saved["vocab"], saved["merges"], segment)
        return lambda w: [t.removesuffix(bpe.END) for t in tok.tokenize_word(w)]

    print(f"{len(gold)} words")
    print("no splitting :", score(gold, lambda w: [w]))
    print("standard BPE :", score(gold, load(args.baseline)))
    print("split rules  :", score(gold, segment))
    if args.morphex.exists():
        print("MorpheX      :", score(gold, load(args.morphex, segment)))
    if args.gold.stem == "gold_dev":        # never list test errors
        print("\nrule errors (word: ours / gold)")
        for word, parts in gold.items():
            if cuts(segment(word)) != cuts(parts):
                print(f"  {word}: {'|'.join(segment(word))} / {'|'.join(parts)}")

if __name__ == "__main__":
    main()
