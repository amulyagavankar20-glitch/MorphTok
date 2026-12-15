# Tokenizer normalization: follow-up fixes

## Test status

The current normalization change passes the project test suite (13 tests) and a
basic smoke test: `मैं Ghar है।` and `MAIN ghar hai.` normalize to the same
Roman text and produce identical tokens with both saved 16K tokenizers.

It was **not yet robust enough for general Devanagari input**. Testing against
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

After the fixes below, all 18,572 rows complete normalization without raising.
Malformed or unsupported Devanagari fragments are preserved rather than
silently rewritten: 85 rows retain such characters and surface them as unknown
tokens. Across these rows, the saved baseline has 4,696 unknowns out of 659,212
tokens (0.712%); MorpheX has 4,696 out of 692,884 (0.678%).

## Fixes applied and remaining work

1. The transliterator now applies nukta after a vowel sign, supports additional
   short-e and vocalic-RR marks, maps standalone visarga to a colon, and keeps
   visarga inside Devanagari words phonetic. Regression cases cover observed
   spellings.
2. Corpus-scale validation is still required. A remaining unsupported character
   should stay observable; do not silently discard unknown text. The current
   corpus run verified 18,572 rows, with 85 rows retaining unsupported fragments.
3. Evaluate on a held-out, human-checked Roman Hinglish set and representative
   Devanagari/mixed-script inputs. Report transliteration failures, `[UNK]`
   rate, and meaning/spelling review results separately.
4. Once normalization is stable, retrain tokenizer artifacts with the exact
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

## Validation after the fixes

- Full suite: 23 tests passed.
- All 18,572 L3Cube-MLI rows containing Devanagari now normalize without raising.
  Roman-equivalent rows produce identical tokens with the saved baseline and
  MorpheX tokenizers. Unsupported fragments remain visible as unknown tokens.
- Fresh 16K tokenizers were written to `artifacts/bpe_norm16k/` and
  `artifacts/morphex_norm16k/`, leaving the previous artifacts intact. Their
  tokenizer hashes exactly match the old artifacts, and validation tokens per
  word/unknown rates are unchanged: BPE 1.1054/0.000456; MorpheX
  1.2406/0.000406.
- Fresh-tokenizer development boundary F1 is 13.2% for BPE and 82.1% for
  MorpheX. The final gold test set was not rerun.
