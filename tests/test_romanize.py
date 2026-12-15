import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from morphex.romanize import normalize_hinglish, romanize

def test_common_words():
    cases = {"रस": "ras", "दशा": "dasha", "गढ": "gadh", "पुर": "pur", "कमल": "kamal",
             "समझना": "samajhna", "लड़का": "ladka", "हिंदी": "hindi", "मुंबई": "mumbai",
             "दत्त": "datta", "ईश": "ish", "आज": "aaj", "न": "na"}
    assert {k: romanize(k) for k in cases} == cases
    assert romanize("abc") is None

def test_normalize_mixed_script_text():
    assert normalize_hinglish("  HELLO,\tमैं घर जाना है।  ") == "hello, main ghar jana hai."
    assert normalize_hinglish("घर १२॥") == "ghar 12."

def test_normalize_rejects_unsupported_devanagari():
    try:
        normalize_hinglish("ॐ")
    except ValueError as exc:
        assert "Unsupported Devanagari sequence" in str(exc)
    else:
        raise AssertionError("unsupported Devanagari should be reported")
