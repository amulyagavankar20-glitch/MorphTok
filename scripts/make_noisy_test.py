"""Noisy copies of the clean retail test set.

Words are changed at the measured rate (and a heavier rate). A word with recorded
misspellings gets one of them, by frequency; any other word gets a rule-based change
drawn from the measured mix of change types. Labels never change.

python scripts/make_noisy_test.py   -> data/retail/test_noisy_{realistic,heavy}.parquet
"""
import argparse, hashlib, json, random, re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

WORD = re.compile(r"[A-Za-z]+")
VOWELS = "aeiou"
HEAVY_RATE = 0.45
SOUND = {"c": "k", "k": "c", "s": "z", "z": "s", "v": "w", "w": "v", "d": "t", "t": "d",
         "j": "z", "f": "p", "b": "v"}

def drop_vowels(w, rng):
    idx = [i for i, ch in enumerate(w) if i and ch in VOWELS]
    if not idx:
        return None
    kill = {i for i in idx if rng.random() < 0.7} or {rng.choice(idx)}
    out = "".join(ch for i, ch in enumerate(w) if i not in kill)
    return out if len(out) >= 2 else None

def drop_letter(w, rng):
    if len(w) < 4:
        return None
    i = rng.randrange(1, len(w))
    return w[:i] + w[i + 1:]

def change_vowel(w, rng):
    idx = [i for i, ch in enumerate(w) if i and ch in VOWELS]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + rng.choice([v for v in VOWELS if v != w[i]]) + w[i + 1:]

def collapse_repeat(w, rng):
    idx = [i for i in range(1, len(w)) if w[i] == w[i - 1]]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + w[i + 1:]

def repeat_letter(w, rng):
    if len(w) < 3:
        return None
    i = len(w) - 1 if rng.random() < 0.6 else rng.randrange(1, len(w))
    return w[: i + 1] + w[i] * rng.randint(1, 2) + w[i + 1:]

def swap_sound(w, rng):
    idx = [i for i, ch in enumerate(w) if i and ch in SOUND]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + SOUND[w[i]] + w[i + 1:]

OPS = {"vowels_dropped": drop_vowels, "letters_dropped": drop_letter, "vowels_changed": change_vowel,
       "repeats_removed": collapse_repeat, "letters_repeated": repeat_letter, "other": swap_sound}

def noisify(text, model, rate, rng):
    kinds, weights = list(model["kinds"]), list(model["kinds"].values())

    def one(match):
        word = match.group(0)
        low = word.lower()
        if rng.random() >= rate:
            return word
        variants = model["variants"].get(low)
        if variants:
            new = rng.choices(list(variants), weights=list(variants.values()))[0]
        else:
            for _ in range(5):
                new = OPS[rng.choices(kinds, weights)[0]](low, rng)
                if new and new != low:
                    break
            else:
                return word
        return new.capitalize() if word[0].isupper() else new
    return WORD.sub(one, text)

def row_rng(seed, text):
    return random.Random(int(hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()[:12], 16))

def changed_share(clean, noisy):
    pairs = [(a, b) for c, n in zip(clean, noisy) for a, b in zip(WORD.findall(c), WORD.findall(n))]
    return sum(a != b for a, b in pairs) / len(pairs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retail", type=Path, default=Path("data/retail"))
    ap.add_argument("--model", type=Path, default=Path("artifacts/noise_model.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    levels = {"realistic": model["change_rate"], "heavy": HEAVY_RATE}
    test = pq.read_table(args.retail / "test.parquet").to_pylist()
    train = [(r["text"], r["label"]) for r in pq.read_table(args.retail / "train.parquet").to_pylist()]
    clean = [r["text"] for r in test]
    try:
        from prepare_retail import ceiling
    except ImportError:
        ceiling = None

    if ceiling:
        print("simple-model accuracy (character n-grams, trained on clean text)")
        print(f"  clean test: all rows {ceiling(train, [(r['text'], r['label']) for r in test], 0):.1%}"
              f" | 10 per intent {ceiling(train, [(r['text'], r['label']) for r in test], 10):.1%}")
    for level, rate in levels.items():
        noisy = [noisify(t, model, rate, row_rng(args.seed, t)) for t in clean]
        path = args.retail / f"test_noisy_{level}.parquet"
        pq.write_table(pa.table({"text": noisy, "label": [r["label"] for r in test], "clean_text": clean}), path)
        print(f"\n{level}: words changed {changed_share(clean, noisy):.1%} -> {path}")
        for c, n in [(c, n) for c, n in zip(clean, noisy) if c != n][:5]:
            print(f"  {c}\n  {n}\n")
        if ceiling:
            rows = [(n, r["label"]) for n, r in zip(noisy, test)]
            print(f"  simple-model accuracy: all rows {ceiling(train, rows, 0):.1%}"
                  f" | 10 per intent {ceiling(train, rows, 10):.1%}")

if __name__ == "__main__":
    main()
