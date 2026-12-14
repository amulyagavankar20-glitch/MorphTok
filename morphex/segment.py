"""Split rules for Roman Hinglish words.

A suffix is cut only when the corpus vocabulary supports the stem, so that
"karta" splits (karna, karte, kar exist) and "beta" does not.
Common English words never take Hindi endings.
"""
from wordfreq import zipf_frequency

ENGLISH_ZIPF = 3.5      # log10 uses per billion words of English
VERB = ["ta", "te", "ti", "na", "ne"]
HINDI = ["unga", "ungi", "enge", "engi", "iyat", "wale", "wala", "wali", "kar", "ta", "te", "ti",
         "na", "ne", "ni", "ya", "ye", "ga", "ge", "gi", "do", "wa", "on", "en", "a", "e", "i", "o"]
ENGLISH = ["ing", "ers", "er", "ed", "ful", "ly", "s"]
PRONOUNS = ["is", "us", "un", "in", "hum", "tum", "ap", "aap", "kis", "jis"]
POSTPOSITIONS = ["ko", "se", "ka", "ki", "ke", "ne", "me", "mein", "liye", "par"]
FUSED = {p + q: [p, q] for p in PRONOUNS for q in POSTPOSITIONS}
WHOLE = set("""mera meri mere tera teri tere mujhe tujhe unhe inhe kuch nahi hain liye kabhi abhi
yahi wahi bhai kaun sirf they this thus does news always""".split())

class Segmenter:
    def __init__(self, counts, min_count=3, min_forms=3):
        self.words = {w for w, n in counts.items() if n >= min_count}
        self.min_forms = min_forms

    def _forms(self, stem):
        """How many Hindi endings (or the bare stem) the corpus shows for this stem."""
        return (stem in self.words) + sum(stem + s in self.words for s in HINDI)

    def _inflects(self, stem):
        """A one-letter ending needs a verb (two verb forms) or an a/e/i adjective."""
        return (sum(stem + s in self.words for s in VERB) >= 2
                or all(stem + s in self.words for s in "aei"))

    def _english(self, word):
        for suf in ENGLISH:
            stem = word[: -len(suf)]
            if not word.endswith(suf) or len(stem) < 2:
                continue
            if suf == "s":
                if len(stem) >= 3 and stem in self.words and not stem.endswith("s"):
                    head = self._english(stem) if stem.endswith("er") else [stem]
                    return head + ["s"]
            elif suf == "ers":
                continue
            elif len(stem) >= 3 and (stem in self.words or stem + "e" in self.words):
                return [stem, suf]
            elif len(stem) == 2 and suf in ("ed", "ing") and stem + "e" in self.words:
                return [stem, suf]
        return [word]

    def __call__(self, word):
        if len(word) < 4 or not (word.isascii() and word.isalpha() and word.islower()):
            return [word]
        if word in FUSED:
            return list(FUSED[word])
        if word in WHOLE:
            return [word]
        parts = self._english(word)
        if len(parts) > 1 or zipf_frequency(word, "en") >= ENGLISH_ZIPF:
            return parts
        for suf in sorted(HINDI, key=len, reverse=True):
            stem = word[: -len(suf)]
            if (word.endswith(suf) and len(stem) >= 2 and self._forms(stem) >= self.min_forms
                    and (len(suf) > 1 or self._inflects(stem))):
                return [stem, suf]
        return [word]
