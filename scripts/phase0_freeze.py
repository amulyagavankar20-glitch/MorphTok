"""Phase 0: freeze datasets and splits.

python scripts/phase0_freeze.py --inspect   # show schemas and resolved columns
python scripts/phase0_freeze.py --profile   # label, split and script counts
python scripts/phase0_freeze.py             # write splits and manifest
"""
import argparse, hashlib, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

DEFAULTS = {
    "seed": 42,
    "val_frac": 0.10, "test_frac": 0.10,
    "corpus_eval_rows": 50_000,     # val and test each, from the corpus validation split
    "dev_sample_rows": 1_000_000,
    "oversample": 5,
    "batch_rows": 200_000,
    # text column used as the split key; null = auto-detect
    "columns": {"corpus": None, "language_id": None, "morphology": None,
                "normalization": None, "semantics": None, "segmentation": None},
}
CANDIDATES = {
    "corpus": ["text", "sentence"],
    "language_id": ["text", "sentence", "tokens", "words"],
    "morphology": ["word", "token"],
    "segmentation": ["segmentation", "segmented", "segments", "morphemes"],
    "normalization": ["noisy_text", "noisy", "input", "text"],
    "semantics": ["hinglish", "text", "sentence"],
}
ROMAN = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")

def norm(value):
    if isinstance(value, list):
        value = " ".join(map(str, value))
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(text.split())

def bucket(key, seed):
    """Stable number in [0, 1); does not depend on row order or machine."""
    d = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") / 2**64

def split_of(key, cfg, val, test):
    b = bucket(key, cfg["seed"])
    return "test" if b < test else "val" if b < test + val else "train"

def source(root, name):
    hits = sorted(root.glob(f"morphex_{name}*"))
    if not hits:
        return None
    if len(hits) > 1:
        sys.exit(f"{name}: several matches, keep one: {[h.name for h in hits]}")
    return ds.dataset(hits[0], format="parquet")

def column(data, role, cfg):
    wanted = cfg["columns"].get(role)
    names = data.schema.names
    if wanted:
        if wanted not in names:
            sys.exit(f"{role}: column '{wanted}' not in {names}")
        return wanted
    for c in CANDIDATES[role]:
        if c in names:
            return c
    sys.exit(f"{role}: cannot detect column in {names}; set columns.{role} in --config")

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def save(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)

def split_table(table, col, cfg, out, name):
    """Group split: identical normalized text always lands in the same split."""
    splits = [split_of(norm(v), cfg, cfg["val_frac"], cfg["test_frac"])
              for v in table[col].to_pylist()]
    held = set()
    for part in ("train", "val", "test"):
        sub = table.filter(pa.array([s == part for s in splits]))
        save(sub, out / name / f"{part}.parquet")
        if part != "train":
            held.update(norm(v) for v in sub[col].to_pylist())
    return {p: splits.count(p) for p in ("train", "val", "test")}, held

def freeze_morphology(data, cfg, out):
    word, seg = column(data, "morphology", cfg), column(data, "segmentation", cfg)
    table = data.to_table()
    words = [str(w or "").strip() for w in table[word].to_pylist()]
    segs = table[seg].to_pylist()
    roman = [bool(ROMAN.match(w)) for w in words]
    rtable = table.filter(pa.array(roman))
    save(rtable, out / "morphology_roman.parquet")
    pairs = {(norm(w), norm(s)) for w, s, r in zip(words, segs, roman) if r}
    counts = {
        "rows_total": table.num_rows,
        "rows_empty_word": sum(not w for w in words),
        "unique_words": len({norm(w) for w in words}),
        "unique_word_segmentation": len({(norm(w), norm(s)) for w, s in zip(words, segs)}),
        "rows_devanagari": sum(bool(re.search(r"[ऀ-ॿ]", w)) for w in words),
        "rows_roman": rtable.num_rows,
        "roman_unique_words": len({p[0] for p in pairs}),
        "roman_words_with_conflicting_segmentations": len(pairs) - len({p[0] for p in pairs}),
    }
    sizes, held = split_table(table, word, cfg, out, "morphology")
    return counts, sizes, held

def freeze_corpus(data, cfg, out, held):
    """Keep the corpus's own split: dev sample from 'train', val and test from 'validation'."""
    col = column(data, "corpus", cfg)
    if "split" not in data.schema.names:
        sys.exit("corpus: expected a 'split' column")
    is_val = ds.field("split") == "validation"
    total, n_train = data.count_rows(), data.count_rows(filter=ds.field("split") == "train")
    n_val = data.count_rows(filter=is_val)
    if not n_train or not n_val or n_train + n_val != total:
        sys.exit(f"corpus: unexpected split values (train {n_train}, validation {n_val}, all {total})")
    # Samples hold unique sentences and the corpus repeats many, so oversample rows,
    # then trim by hash order to the exact target.
    rate = min(1.0, cfg["dev_sample_rows"] * cfg["oversample"] / n_train)
    ev = min(0.5, cfg["corpus_eval_rows"] * cfg["oversample"] / n_val)
    picked = {"val": {}, "test": {}, "dev": {}}
    validation_keys, excluded = set(), 0
    for batch in data.to_batches(columns=[col, "split"], batch_size=cfg["batch_rows"]):
        for raw, origin in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            key = norm(raw)
            if not key:
                continue
            if origin == "validation":
                validation_keys.add(hash(key))
                part = split_of(key, cfg, ev, ev)
                if part != "train":
                    picked[part][key] = raw
            elif key in held:
                excluded += 1
            elif bucket(key, cfg["seed"] + 1) < rate:
                picked["dev"][key] = raw
    overlap = [k for k in picked["dev"] if hash(k) in validation_keys]
    for k in overlap:
        del picked["dev"][k]
    sizes = {}
    for part, rows in picked.items():
        keys = sorted(rows, key=lambda k: bucket(k, cfg["seed"] + 1))
        keys = keys[: cfg["dev_sample_rows" if part == "dev" else "corpus_eval_rows"]]
        name = "tokenizer_dev_train_only" if part == "dev" else f"corpus_{part}"
        save(pa.table({"text": pa.array([str(rows[k]) for k in keys], pa.string())}),
             out / f"{name}.parquet")
        sizes[part] = len(keys)
    return {"rows_total": total, "rows_train": n_train, "rows_validation": n_val,
            "train_rows_excluded_as_held_out_elsewhere": excluded,
            "dev_candidates_dropped_as_also_in_validation": len(overlap),
            **{f"{k}_rows": v for k, v in sizes.items()}}

DEVANAGARI = "[\u0900-\u097F]"

def profile(data):
    """Counts to read before locking the splits. Writes nothing."""
    def tally(d, cols, script_of=None):
        out = Counter()
        read = cols + ([script_of] if script_of else [])
        for batch in d.to_batches(columns=read):
            keys = [batch.column(c).to_pylist() for c in cols]
            if script_of:
                hit = pc.match_substring_regex(batch.column(script_of), DEVANAGARI)
                keys.append(["devanagari" if h else "other" for h in hit.to_pylist()])
            out.update(zip(*keys))
        return {" / ".join(map(str, k)): v for k, v in sorted(out.items(), key=str)}

    for name, cols, text in [("corpus", ["split"], None),
                             ("language_id", ["language"], "text"),
                             ("morphology", ["language"], "word")]:
        have = [c for c in cols if c in data[name].schema.names]
        print(name, tally(data[name], have, text))
    words = data["morphology"].to_table(columns=["word", "segmentation"])
    w = words["word"].to_pylist()
    print("morphology unique words:", len(set(w)),
          "| unique pairs:", len(set(zip(w, words["segmentation"].to_pylist()))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("data/frozen"))
    ap.add_argument("--config", type=Path)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--profile", action="store_true", help="counts only")
    ap.add_argument("--force", action="store_true", help="overwrite a locked freeze")
    args = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    if args.config:
        user = json.loads(args.config.read_text())
        cfg["columns"].update(user.pop("columns", {}))
        cfg.update(user)

    names = ["corpus", "language_id", "morphology", "normalization", "semantics"]
    data = {n: source(args.data, n) for n in names}
    missing = [n for n, d in data.items() if d is None]
    if missing:
        sys.exit(f"missing datasets in {args.data}: {missing}")
    if args.inspect:
        for n, d in data.items():
            print(f"\n== {n}: {d.count_rows():,} rows\n{d.schema.to_string(show_schema_metadata=False)}")
            print("first row:", d.head(1).to_pylist())
        return

    if args.profile:
        profile(data)
        return

    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and not args.force:
        sys.exit(f"{manifest_path} exists: splits are locked (--force to redo)")

    held, splits = set(), {}
    counts, splits["morphology"], morph_held = freeze_morphology(data["morphology"], cfg, args.out)
    for n in ["language_id", "normalization", "semantics"]:
        splits[n], h = split_table(data[n].to_table(), column(data[n], n, cfg), cfg, args.out, n)
        held |= h
    # morphology holds single words, so it is not used to filter corpus sentences
    splits["corpus"] = freeze_corpus(data["corpus"], cfg, args.out, held)

    inputs = {}
    for n in names:
        inputs[n] = {"rows": data[n].count_rows(), "schema": data[n].schema.names,
                     "files": {Path(f).name: file_hash(f) for f in sorted(data[n].files)}}
    outputs = {p.relative_to(args.out).as_posix(): file_hash(p)
               for p in sorted(args.out.rglob("*.parquet"))}
    manifest = {"config": cfg, "pyarrow": pa.__version__, "inputs": inputs,
                "morphology_counts": counts, "splits": splits, "outputs": outputs}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({"morphology_counts": counts, "splits": splits}, indent=2))

if __name__ == "__main__":
    main()
