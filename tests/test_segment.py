import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from morphex.segment import Segmenter

def test_rules():
    words = "kar karna karte karta make talk offend offender beta team india king acha ache achi lik like likhe".split()
    seg = Segmenter({w: 10 for w in words})
    cases = {"karta": "kar|ta", "making": "mak|ing", "talks": "talk|s", "offenders": "offend|er|s",
             "isko": "is|ko", "acha": "ach|a", "like": "like", "beta": "beta", "king": "king", "team": "team", "मकान": "मकान"}
    got = {w: "|".join(seg(w)) for w in cases}
    assert got == cases
    assert all("".join(seg(w)) == w for w in words)
