"""Deterministic BPE shared by the baseline and MorpheX.

The only difference between the two is `segment`: merges never cross segment
boundaries. The baseline treats every word as a single segment.
"""
import heapq, unicodedata
from collections import Counter, defaultdict

from .romanize import normalize_hinglish

END, UNK = "</w>", "[UNK]"
SPECIALS = ["[PAD]", UNK, "[CLS]", "[SEP]", "[MASK]"]

def whole_word(word):
    return [word]

def split_words(text, _cache={}):
    """Whitespace split, with punctuation and symbols separated. Keeps Devanagari matras."""
    out = []
    for chunk in text.split():
        parts = _cache.get(chunk)
        if parts is None:
            parts, kind = [], None
            for ch in chunk:
                k = unicodedata.category(ch)[0] in "PS"
                if k == kind:
                    parts[-1] += ch
                else:
                    parts.append(ch)
                    kind = k
            if len(_cache) < 2_000_000:
                _cache[chunk] = parts
        out += parts
    return out

def symbols(word, segment):
    """Characters grouped by segment; the last character of the word carries END."""
    parts = [list(s) for s in segment(word) if s]
    assert "".join("".join(p) for p in parts) == word, f"segments do not rebuild {word!r}"
    parts[-1][-1] += END
    return parts

def _merge(part, a, b):
    out, i = [], 0
    while i < len(part):
        if i + 1 < len(part) and part[i] == a and part[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(part[i])
            i += 1
    return out

def train(word_counts, vocab_size=16_000, min_frequency=2, limit_alphabet=500, segment=whole_word):
    chars = Counter()
    for w, n in word_counts.items():
        for c in w:
            chars[c] += n
    keep = {c for c, _ in sorted(chars.items(), key=lambda x: (-x[1], x[0]))[:limit_alphabet]}

    words, freqs = [], []
    for w in sorted(word_counts):
        words.append([[s if s.removesuffix(END) in keep else UNK for s in p]
                      for p in symbols(w, segment)])
        freqs.append(word_counts[w])
    vocab = dict.fromkeys(SPECIALS + sorted({s for w in words for p in w for s in p} - {UNK}))

    def pairs(word):
        return Counter((a, b) for p in word for a, b in zip(p, p[1:]) if UNK not in (a, b))

    stats, where = Counter(), defaultdict(set)
    for i, word in enumerate(words):
        for pair, k in pairs(word).items():
            stats[pair] += k * freqs[i]
            where[pair].add(i)
    # heap entries may be stale; they are checked against `stats` when popped
    heap = [(-n, pair) for pair, n in stats.items()]
    heapq.heapify(heap)

    merges = []
    while len(vocab) < vocab_size and heap:
        count, pair = heapq.heappop(heap)
        if stats[pair] != -count:
            continue
        if -count < min_frequency:
            break
        a, b = pair
        merges.append(pair)
        vocab[a + b] = None
        changed = set()
        for i in where.pop(pair):
            old = pairs(words[i])
            words[i] = [_merge(p, a, b) for p in words[i]]
            new = pairs(words[i])
            for q, k in old.items():
                stats[q] -= k * freqs[i]
                changed.add(q)
            for q, k in new.items():
                stats[q] += k * freqs[i]
                where[q].add(i)
                changed.add(q)
        for q in changed:
            if stats[q] > 0:
                heapq.heappush(heap, (-stats[q], q))
    return Tokenizer(list(vocab), merges, segment)

class Tokenizer:
    def __init__(self, vocab, merges, segment=whole_word):
        self.vocab, self.merges, self.segment = vocab, [tuple(m) for m in merges], segment
        self.ids = {t: i for i, t in enumerate(vocab)}
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.cache = {}

    def tokenize_word(self, word):
        if word not in self.cache:
            out = []
            for part in symbols(word, self.segment):
                part = [s if s in self.ids else UNK for s in part]
                while len(part) > 1:
                    best = min(zip(part, part[1:]), key=lambda p: self.rank.get(p, len(self.rank)))
                    if best not in self.rank:
                        break
                    part = _merge(part, *best)
                out += [s if s in self.ids else UNK for s in part]
            self.cache[word] = out
        return self.cache[word]

    def tokenize(self, text):
        text = normalize_hinglish(text)
        return [t for w in split_words(text) for t in self.tokenize_word(w)]

    def to_dict(self):
        return {"vocab": self.vocab, "merges": self.merges}
