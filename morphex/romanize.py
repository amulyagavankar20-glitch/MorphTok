"""Rule-based Devanagari to casual Roman Hindi (deterministic).

One spelling per word; real Hinglish varies, so results need a hand check.
"""
import re
import unicodedata

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
DEVANAGARI_DIGITS_START = 0x0966
DEVANAGARI_DIGITS_END = 0x096F
DEVANAGARI_START = 0x0900
DEVANAGARI_END = 0x097F
DEVANAGARI_JOINERS = {"\u200c", "\u200d"}
DANDA = {"\u0964", "\u0965"}

CONS = {"क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n","च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n",
        "ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n","त":"t","थ":"th","द":"d","ध":"dh","न":"n",
        "प":"p","फ":"ph","ब":"b","भ":"bh","म":"m","य":"y","र":"r","ल":"l","ळ":"l","व":"v",
        "श":"sh","ष":"sh","स":"s","ह":"h"}
NUKTA = {"क":"q","ख":"kh","ग":"g","ज":"z","ड":"d","ढ":"dh","फ":"f"}
VOWELS = {"अ":"a","आ":"aa","इ":"i","ई":"i","उ":"u","ऊ":"u","ऋ":"ri","ए":"e","ऐ":"ai","ओ":"o",
          "औ":"au","ऑ":"o","ऍ":"e","ऎ":"e"}
MATRAS = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"u","ृ":"ri","ॄ":"ri","े":"e","ै":"ai","ो":"o","ौ":"au",
          "ॉ":"o","ॅ":"e","ॆ":"e"}
VIRAMA, NUKTA_SIGN = "्", "़"
NASAL, VISARGA = ("ं", "ँ"), "ः"

def _is_devanagari_letter_or_mark(char):
    codepoint = ord(char)
    return (DEVANAGARI_START <= codepoint <= DEVANAGARI_END
            and unicodedata.category(char)[0] in "LM")

def romanize(text):
    """Return the Roman form, or None if a character is not covered."""
    units = []          # [onset, vowel, coda, inherent]
    chars, i = unicodedata.normalize("NFD", text).replace("‍", "").replace("‌", ""), 0
    while i < len(chars):
        c = chars[i]
        if c in CONS:
            units.append([CONS[c], "a", "", True])
        elif c in VOWELS:
            units.append(["", VOWELS[c], "", False])
        elif c in MATRAS and units:
            if not units[-1][3]:
                return None
            units[-1][1], units[-1][3] = MATRAS[c], False
        elif c == NUKTA_SIGN and units and units[-1][0]:
            units[-1][0] = NUKTA.get(units[-1][0], units[-1][0])
        elif c == VIRAMA and units:
            units[-1][1], units[-1][3] = "", False
        elif c in NASAL and units:
            following = CONS.get(chars[i + 1:i + 2], "")
            units[-1][2] += "m" if following[:1] in ("p", "b") else "n"
        elif c == VISARGA and units:
            units[-1][2] += "h"
        else:
            return None
        i += 1
    # drop unspoken 'a': at the end of a word, then in vowel-consonant-a-consonant-vowel
    n = len(units)
    if n > 1 and units[-1][3] and not units[-1][2] and units[-2][1]:
        units[-1][1] = ""
    for k in range(n - 2, 0, -1):
        prev, cur, nxt = units[k - 1], units[k], units[k + 1]
        if cur[3] and not cur[2] and cur[0] and prev[1] and not prev[2] and nxt[0] and nxt[1]:
            cur[1] = ""
    return "".join(o + v + coda for o, v, coda, _ in units)

def normalize_hinglish(text):
    """Normalize text, transliterating supported Devanagari to Roman.

    Unsupported Devanagari sequences are preserved for downstream UNK handling.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    if not DEVANAGARI_RE.search(text):
        return " ".join(text.split())
    out, i = [], 0
    while i < len(text):
        char = text[i]
        codepoint = ord(char)
        if char in DANDA:
            out.append(".")
            i += 1
        elif char == VISARGA:
            out.append(":")
            i += 1
        elif DEVANAGARI_DIGITS_START <= codepoint <= DEVANAGARI_DIGITS_END:
            out.append(str(codepoint - DEVANAGARI_DIGITS_START))
            i += 1
        elif _is_devanagari_letter_or_mark(char):
            start = i
            i += 1
            while i < len(text) and (
                _is_devanagari_letter_or_mark(text[i]) or text[i] in DEVANAGARI_JOINERS
            ):
                i += 1
            word = text[start:i]
            transliterated = romanize(word)
            out.append(word if transliterated is None else transliterated)
        else:
            out.append(char)
            i += 1
    return " ".join("".join(out).split())
