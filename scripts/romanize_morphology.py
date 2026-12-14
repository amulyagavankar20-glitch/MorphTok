"""Romanize clean-joining segmentations and report how often they occur in the corpus.

Writes data/roman/{train,val,test}.parquet and data/roman/check_sample.csv.
"""
import argparse, csv, hashlib, sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morphex import bpe
from morphex.romanize import romanize
from check_morphology import nfc
from train_bpe_baseline import texts

def romanized(path):
    """{roman word: 'seg|seg'} for clean joins; words with two different splits are dropped."""
    t = pq.read_table(path, columns=["word", "segmentation"])
    found = {}
    for word, seg in zip(t["word"].to_pylist(), t["segmentation"].to_pylist()):
        segs = [nfc(x) for x in seg.split("+") if x.strip()]
        if len(segs) < 2 or "".join(segs) != nfc(word):
            continue
        parts = [romanize(s) for s in segs]
        if all(parts):
            found.setdefault("".join(parts), {})["|".join(parts)] = word
    return {r: next(iter(v.items())) for r, v in found.items() if len(v) == 1}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    ap.add_argument("--out", type=Path, default=Path("data/roman"))
    ap.add_argument("--sample", type=int, default=300)
    args = ap.parse_args()

    corpus = Counter()
    for line in texts(args.frozen / "tokenizer_dev_train_only.parquet"):
        corpus.update(bpe.split_words(line))
    total = sum(corpus.values())

    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for part in ("train", "val", "test"):
        found = romanized(args.frozen / "morphology" / f"{part}.parquet")
        # two Devanagari words can share a Roman form: keep it in the first split only
        found = {r: v for r, v in found.items() if r not in seen}
        seen |= set(found)
        pq.write_table(pa.table({"word": list(found), "segmentation": [v[0] for v in found.values()],
                                 "devanagari": [v[1] for v in found.values()]}),
                       args.out / f"{part}.parquet")
        hit = [w for w in found if corpus[w]]
        uses = sum(corpus[w] for w in hit)
        print(f"{part}: {len(found):,} words | seen in corpus {len(hit):,} "
              f"({len(hit) / len(found):.1%}) | share of corpus words {uses / total:.2%}")

        if part == "test":
            order = sorted(found, key=lambda w: (not corpus[w],
                                                 hashlib.sha256(w.encode()).hexdigest()))
            sheet = args.out / "check_sample.csv"
            if sheet.exists():
                print(f"{sheet} exists, left as it is")
                continue
            with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["devanagari", "roman", "split", "corpus_count", "ok (y/n)", "correct_split"])
                for r in order[: args.sample]:
                    seg, dev = found[r]
                    w.writerow([dev, r, seg, corpus[r], "", ""])

if __name__ == "__main__":
    main()
