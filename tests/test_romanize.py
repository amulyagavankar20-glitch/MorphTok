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

def test_normalize_preserves_unsupported_devanagari():
    assert normalize_hinglish("ॐ") == "ॐ"

def test_normalize_common_devanagari_variants():
    cases = {
        "\u092c\u0921\u0947\u093c": "bade",
        "\u0915\u0946": "ke",
        "\u091c\u0941\u0921\u093c\u093c\u0947": "jude",
        "News\u0903 update": "news: update",
    }
    assert {source: normalize_hinglish(source) for source in cases} == cases

def test_visarga_inside_devanagari_word_is_preserved_as_h():
    assert normalize_hinglish("\u0926\u0941\u0903\u0916") == "duhkh"

def test_invalid_multiple_vowel_marks_are_preserved_for_unknown_handling():
    source = "\u092a\u0930\u092b\u093e\u0944\u092e\u0917"
    assert romanize(source) is None
    assert normalize_hinglish(source) == source
