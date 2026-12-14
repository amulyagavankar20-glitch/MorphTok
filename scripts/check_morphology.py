"""How many segmentations join back into the word, so a boundary can be carried over?"""
import argparse, unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

def nfc(s):
    return unicodedata.normalize("NFC", s.strip())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    args = ap.parse_args()
    for part in ("train", "val", "test"):
        t = pq.read_table(args.frozen / "morphology" / f"{part}.parquet",
                          columns=["word", "segmentation"])
        rows, clean, words, pieces = 0, 0, set(), Counter()
        for word, seg in zip(t["word"].to_pylist(), t["segmentation"].to_pylist()):
            rows += 1
            segs = [nfc(x) for x in seg.split("+") if x.strip()]
            if len(segs) > 1 and "".join(segs) == nfc(word):
                clean += 1
                words.add(nfc(word))
                pieces[len(segs)] += 1
        print(f"{part}: rows {rows:,} | clean joins {clean:,} ({clean / rows:.1%}) | "
              f"unique words {len(words):,} | segments per word {dict(sorted(pieces.items()))}")

if __name__ == "__main__":
    main()
