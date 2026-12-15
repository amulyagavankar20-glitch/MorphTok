# Tokenizer normalization: follow-up fixes

## Test status

The current normalization change passes the project test suite (13 tests) and a
basic smoke test: `मैं Ghar है।` and `MAIN ghar hai.` normalize to the same
Roman text and produce identical tokens with both saved 16K tokenizers.

It is **not yet robust enough for general Devanagari input**. Testing against
the project's L3Cube-MLI rows found:

- 18,572 rows contain Devanagari.
- 13 rows fail normalization with `ValueError` (11 distinct unsupported
  sequences). One unsupported sequence aborts tokenization of its entire input
  sentence.
- The failures include Devanagari visarga (`U+0903`) and nukta spellings where
  Unicode normalization leaves the nukta after a vowel mark, such as the
  sequence in `बड़े` (`U+0921 U+0947 U+093C`).
- Of rows that normalize, the saved baseline produced 4,087 `[UNK]` tokens out
  of 658,085 tokens (0.621%); MorpheX produced 4,087 out of 691,719 (0.591%).
  The small smoke test therefore does not establish broad vocabulary coverage.

## Fixes needed

1. Make Devanagari handling grapheme-aware. Support valid nukta ordering and
   common signs such as visarga, while distinguishing punctuation/noise from
   actual letters. Do not silently drop unsupported text.
2. Define a sentence-level fallback for malformed or unsupported sequences so
   one uncommon character does not unexpectedly abort an otherwise usable
   message. Keep the unsupported sequence observable (for example, through a
   clear error or explicit unknown representation).
3. Add regression tests for the observed nukta and visarga forms, Unicode
   combining-order variants, mixed Roman/Devanagari messages, digits, danda,
   punctuation, and unsupported characters.
4. Evaluate on a held-out, human-checked Roman Hinglish set and representative
   Devanagari/mixed-script inputs. Report transliteration failures, `[UNK]`
   rate, and meaning/spelling review results separately.
5. Once normalization is stable, retrain tokenizer artifacts with the exact
   same normalization used at inference, then regenerate and compare hashes
   and validation metrics. Do not treat the currently saved artifacts as
   trained on newly transliterated Devanagari.

## Verification commands

Run the project suite with the project's `uv` environment:

```powershell
uv run --python .\.venv\Scripts\python.exe python -m pytest -q tests
```

Recheck the focused test cases against the saved baseline and MorpheX artifacts,
then profile the held-out script-mixed data before considering this complete.
