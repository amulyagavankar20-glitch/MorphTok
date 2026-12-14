import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from morphex.romanize import romanize

def test_common_words():
    cases = {"रस": "ras", "दशा": "dasha", "गढ": "gadh", "पुर": "pur", "कमल": "kamal",
             "समझना": "samajhna", "लड़का": "ladka", "हिंदी": "hindi", "मुंबई": "mumbai",
             "दत्त": "datta", "ईश": "ish", "आज": "aaj", "न": "na"}
    assert {k: romanize(k) for k in cases} == cases
    assert romanize("abc") is None
