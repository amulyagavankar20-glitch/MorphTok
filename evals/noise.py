"""Typo noise for Roman Hinglish, used to make messy evaluation prompts.

Rule-based mix of the misspelling kinds measured on real Hinglish social-media text
(letters or vowels dropped, vowels changed, repeats). No learned model is required.
"""
import re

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

DEFAULT_NOISE = {
    "change_rate": 0.215,
    "variants": {},
    "kinds": {"letters_dropped": 25, "vowels_dropped": 22, "vowels_changed": 21,
              "other": 19, "repeats_removed": 10, "letters_repeated": 3},
}
