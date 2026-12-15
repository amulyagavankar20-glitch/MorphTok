"""Inspect a labelled intent dataset before using it.

python scripts/inspect_retail.py                      # downloads the retail Hinglish set
python scripts/inspect_retail.py --path some/folder   # files you already have

Needs: pip install huggingface_hub scikit-learn   (the last is optional)
"""
import argparse, csv, json, re, statistics, sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

REPO = "Hari5115/hinglish-retail-intent-dataset"
TEXT = ["text", "utterance", "query", "message", "instruction", "sentence"]
LABEL = ["intent", "label", "category"]
DEVANAGARI = re.compile(r"[ऀ-ॿ]")

def read(path):
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix == ".jsonl":
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))

def split_of(path):
    name = path.stem.lower()
    for key, out in [("train", "train"), ("val", "val"), ("dev", "val"), ("test", "test")]:
        if key in name:
            return out
    return "all"

def pick(names, options, what, given):
    if given:
        return given
    for o in options:
        if o in names:
            return o
    sys.exit(f"cannot find the {what} column in {names}; pass --{what}")

def tokens(text):
    return re.sub(r"[^\w\s]", " ", str(text).casefold()).split()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path)
    ap.add_argument("--text")
    ap.add_argument("--label")
    ap.add_argument("--near", type=float, default=0.8, help="word-overlap level counted as near-duplicate")
    args = ap.parse_args()

    root = args.path
    if root is None:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(REPO, repo_type="dataset"))
    files = sorted(p for p in Path(root).rglob("*")
                   if p.suffix in (".parquet", ".csv", ".jsonl", ".json")
                   and not p.name.startswith(".") and "cache" not in p.parts)
    if not files:
        sys.exit(f"no data files under {root}")

    parts = {}
    for p in files:
        parts.setdefault(split_of(p), []).extend(read(p))
    names = list(next(iter(parts.values()))[0])
    tcol, lcol = pick(names, TEXT, "text", args.text), pick(names, LABEL, "label", args.label)
    print(f"files: {[p.name for p in files]}\ncolumns: {names} | text={tcol} label={lcol}")

    data = {s: [(str(r[tcol]), str(r[lcol])) for r in rows if r.get(tcol) and r.get(lcol)]
            for s, rows in parts.items()}
    for s, rows in data.items():
        words = [len(tokens(t)) for t, _ in rows]
        dev = sum(bool(DEVANAGARI.search(t)) for t, _ in rows)
        dup = len(rows) - len({" ".join(tokens(t)) for t, _ in rows})
        print(f"\n[{s}] {len(rows):,} rows | median {statistics.median(words):.0f} words | "
              f"Devanagari rows {dev} | exact duplicates inside {dup}")
        counts = Counter(l for _, l in rows)
        print("  labels:", ", ".join(f"{l} {n} ({n / len(rows):.0%})" for l, n in counts.most_common()))

    train = data.get("train")
    if not train:
        print("\nno train split found, so no leakage or ceiling check")
        return
    seen = {" ".join(tokens(t)) for t, _ in train}
    sets = [(set(tokens(t)), l) for t, l in train]
    for s in ("val", "test"):
        if s not in data:
            continue
        exact = near = 0
        for t, _ in data[s]:
            toks = set(tokens(t))
            exact += " ".join(tokens(t)) in seen
            near += any(toks and len(toks & o) / len(toks | o) >= args.near for o, _ in sets)
        n = len(data[s])
        print(f"\n[{s}] rows with an exact copy in train: {exact} ({exact / n:.1%}) | "
              f"near-duplicate (>= {args.near:.0%} word overlap): {near} ({near / n:.1%})")

    test = data.get("test") or data.get("val")
    if test:
        majority = Counter(l for _, l in train).most_common(1)[0][0]
        print(f"\nmajority-class accuracy: {sum(l == majority for _, l in test) / len(test):.1%}")
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import accuracy_score, f1_score
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
            clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform([t for t, _ in train]),
                                                         [l for _, l in train])
            pred = clf.predict(vec.transform([t for t, _ in test]))
            gold = [l for _, l in test]
            print(f"character n-gram + logistic regression: accuracy {accuracy_score(gold, pred):.1%}, "
                  f"macro F1 {f1_score(gold, pred, average='macro'):.1%}")
            print("(if this is already very high, the task is too easy to separate tokenizers)")
        except ImportError:
            print("pip install scikit-learn to see the simple-model ceiling")

if __name__ == "__main__":
    main()
