"""Leakage-free version of the retail intent set.

Train: exact duplicates removed; texts with conflicting labels removed.
Val and test: rows that copy or nearly copy a train row (and, for test, a val row) removed.

python scripts/prepare_retail.py [--path folder]   writes data/retail/ and manifest.json
"""
import argparse, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from inspect_retail import LABEL, REPO, TEXT, pick, read, split_of, tokens

def key(text):
    return " ".join(tokens(text))

def near(toks, pool, level):
    return any(toks and len(toks & o) / len(toks | o) >= level for o in pool)

def ceiling(train, test, shots, seeds=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    by = defaultdict(list)
    for t, l in train:
        by[l].append((t, l))
    scores = []
    for seed in range(seeds if shots else 1):
        rng = random.Random(seed)
        rows = [r for l in sorted(by) for r in (rng.sample(by[l], min(shots, len(by[l]))) if shots else by[l])]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform([t for t, _ in rows]), [l for _, l in rows])
        pred = clf.predict(vec.transform([t for t, _ in test]))
        scores.append(accuracy_score([l for _, l in test], pred))
    return sum(scores) / len(scores)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/retail"))
    ap.add_argument("--near", type=float, default=0.8)
    args = ap.parse_args()

    root = args.path
    if root is None:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(REPO, repo_type="dataset"))
    parts = {}
    for p in sorted(Path(root).rglob("*")):
        if p.suffix in (".parquet", ".csv", ".jsonl", ".json") and "cache" not in p.parts:
            parts.setdefault(split_of(p), []).extend(read(p))
    if not {"train", "val", "test"} <= set(parts):
        sys.exit(f"need train, val and test files, found {sorted(parts)}")
    names = list(parts["train"][0])
    tcol, lcol = pick(names, TEXT, "text", None), pick(names, LABEL, "label", None)
    data = {s: [(str(r[tcol]), str(r[lcol])) for r in rows if r.get(tcol) and r.get(lcol)]
            for s, rows in parts.items()}

    report = {"raw": {s: len(r) for s, r in data.items()}}
    labels_of = defaultdict(set)
    for t, l in data["train"]:
        labels_of[key(t)].add(l)
    conflicts = {k for k, v in labels_of.items() if len(v) > 1}
    seen, train = set(), []
    for t, l in data["train"]:
        k = key(t)
        if k in conflicts or k in seen:
            continue
        seen.add(k)
        train.append((t, l))
    report["train_conflicting_texts_dropped"] = len(conflicts)

    clean, pool, keys = {"train": train}, [set(tokens(t)) for t, _ in train], set(seen)
    for s in ("val", "test"):
        kept, local, dropped = [], set(), Counter()
        for t, l in data[s]:
            k, toks = key(t), set(tokens(t))
            if k in local:
                dropped["duplicate_inside"] += 1
            elif k in keys:
                dropped["exact_copy"] += 1
            elif near(toks, pool, args.near):
                dropped["near_copy"] += 1
            else:
                kept.append((t, l))
                local.add(k)
        clean[s] = kept
        report[f"{s}_dropped"] = dict(dropped)
        keys |= local
        pool += [set(tokens(t)) for t, _ in kept]       # test is also checked against val
    report["clean"] = {s: len(r) for s, r in clean.items()}
    report["clean_test_labels"] = dict(Counter(l for _, l in clean["test"]).most_common())

    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for s, rows in clean.items():
        path = args.out / f"{s}.parquet"
        pq.write_table(pa.table({"text": [t for t, _ in rows], "label": [l for _, l in rows]}), path)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["near_threshold"] = args.near
    report["sha256"] = hashes
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    try:
        print("\nsimple-model ceiling on the CLEAN test set (character n-grams + logistic regression)")
        for shots in (0, 20, 10, 5):
            label = "all training rows" if not shots else f"{shots} examples per intent"
            print(f"  {label:>22}: accuracy {ceiling(clean['train'], clean['test'], shots):.1%}")
    except ImportError:
        print("pip install scikit-learn to see the ceiling")

if __name__ == "__main__":
    main()
