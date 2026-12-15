"""Learn how people misspell Roman Hinglish words from the L3Cube-TN pairs.

Uses only the frozen train split. Writes artifacts/noise_model.json (not for Git:
the source data is non-commercial).
"""
import argparse, difflib, json, re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

WORD = re.compile(r"[a-z]+")
VOWELS = set("aeiouy")      # y often stands in for a vowel in Roman Hindi (kya, kia)

def words(text):
    return WORD.findall(str(text).casefold())

def aligned(noisy, clean):
    """(clean word, noisy word) pairs where the two sentences line up one to one."""
    c, n = words(clean), words(noisy)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, c, n, autojunk=False).get_opcodes():
        if tag == "equal":
            yield from zip(c[i1:i2], n[j1:j2])
        elif tag == "replace" and i2 - i1 == j2 - j1:
            yield from zip(c[i1:i2], n[j1:j2])

def subsequence(small, big):
    it = iter(big)
    return all(ch in it for ch in small)

def kind(clean, noisy):
    squash = lambda w: re.sub(r"(.)\1+", r"\1", w)
    skeleton = lambda w: "".join(ch for ch in w if ch not in VOWELS)
    if squash(noisy) == squash(clean):
        return "letters_repeated" if len(noisy) > len(clean) else "repeats_removed"
    if subsequence(noisy, clean):
        return "vowels_dropped" if set(_removed(clean, noisy)) <= VOWELS else "letters_dropped"
    if skeleton(noisy) == skeleton(clean):
        return "vowels_changed"
    return "other"

def _removed(clean, noisy):
    it, out = iter(noisy), []
    cur = next(it, None)
    for ch in clean:
        if ch == cur:
            cur = next(it, None)
        else:
            out.append(ch)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=Path("data/frozen/normalization/train.parquet"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/noise_model.json"))
    ap.add_argument("--min-count", type=int, default=2)
    args = ap.parse_args()

    t = pq.read_table(args.pairs, columns=["noisy_text", "normalized_text"])
    total, variants, kinds = 0, defaultdict(Counter), Counter()
    for noisy, clean in zip(t["noisy_text"].to_pylist(), t["normalized_text"].to_pylist()):
        for c, n in aligned(noisy, clean):
            total += 1
            if c != n:
                variants[c][n] += 1
                kinds[kind(c, n)] += 1
    changed = sum(kinds.values())
    table = {c: {n: k for n, k in v.items() if k >= args.min_count} for c, v in variants.items()}
    table = {c: v for c, v in table.items() if v}
    model = {"aligned_words": total, "changed_words": changed, "change_rate": round(changed / total, 4),
             "kinds": {k: round(v / changed, 4) for k, v in kinds.most_common()},
             "variants": table}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=1, ensure_ascii=False))

    print(f"aligned words {total:,} | changed {changed:,} ({changed / total:.1%})")
    print("how changed words differ:", {k: f"{v:.0%}" for k, v in model["kinds"].items()})
    print(f"words with a recorded misspelling (seen {args.min_count}+ times): {len(table):,}")
    top = sorted(((sum(v.values()), c, v) for c, v in table.items()), reverse=True)[:20]
    for n, c, v in top:
        print(f"  {c:>10} <- {', '.join(f'{w} ({k})' for w, k in Counter(v).most_common(4))}")

if __name__ == "__main__":
    main()
