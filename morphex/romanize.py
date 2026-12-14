"""Rule-based Devanagari to casual Roman Hindi (deterministic).

One spelling per word; real Hinglish varies, so results need a hand check.
"""
import unicodedata

CONS = {"क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n","च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n",
        "ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n","त":"t","थ":"th","द":"d","ध":"dh","न":"n",
        "प":"p","फ":"ph","ब":"b","भ":"bh","म":"m","य":"y","र":"r","ल":"l","ळ":"l","व":"v",
        "श":"sh","ष":"sh","स":"s","ह":"h"}
NUKTA = {"क":"q","ख":"kh","ग":"g","ज":"z","ड":"d","ढ":"dh","फ":"f"}
VOWELS = {"अ":"a","आ":"aa","इ":"i","ई":"i","उ":"u","ऊ":"u","ऋ":"ri","ए":"e","ऐ":"ai","ओ":"o",
          "औ":"au","ऑ":"o","ऍ":"e"}
MATRAS = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"u","ृ":"ri","े":"e","ै":"ai","ो":"o","ौ":"au",
          "ॉ":"o","ॅ":"e"}
VIRAMA, NUKTA_SIGN = "्", "़"
NASAL, VISARGA = ("ं", "ँ"), "ः"

def romanize(text):
    """Return the Roman form, or None if a character is not covered."""
    units = []          # [onset, vowel, coda, inherent]
    chars, i = unicodedata.normalize("NFD", text).replace("‍", "").replace("‌", ""), 0
    while i < len(chars):
        c = chars[i]
        if c in CONS:
            onset = CONS[c]
            if chars[i + 1:i + 2] == NUKTA_SIGN:
                onset, i = NUKTA.get(c, onset), i + 1
            units.append([onset, "a", "", True])
        elif c in VOWELS:
            units.append(["", VOWELS[c], "", False])
        elif c in MATRAS and units:
            units[-1][1], units[-1][3] = MATRAS[c], False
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
