# MorpheX

Morphology and code-mixing aware tokenizer for Roman-script Hinglish, with an adapted
encoder, intent classification and a chatbot on top.

**Status:** tokenizer prototype and Phase 3 evaluation complete; downstream model code is not yet implemented.

## Question
Does morphology-constrained BPE beat standard BPE for Roman Hinglish, both as a tokenizer
and on a downstream task? Results get reported either way.

## Docs
- [Architecture and scope](docs/architecture.md) ([original draft, PDF](docs/MorpheX_architecture_and_scope.pdf))
- [Phases and evaluation](docs/roadmap.md)
- [Tokenizer results](docs/results.md)
- [Retail data choice](docs/retail-data.md)
- [Data sources, licences and download](docs/data.md)

Data is not stored in this repository.

## Phase 0: freeze the data
Put the five `morphex_*.parquet` files in `data/processed/`, then:

    pip install -r requirements.txt
    python -m pytest -q tests
    python scripts/phase0_freeze.py --profile   # check counts first
    python scripts/phase0_freeze.py             # writes data/frozen/ and locks it

Splits are assigned by a hash of the normalized text, so duplicates stay together:
80/10/10 for the small sets. The corpus keeps its own split: up to 50K validation and 50K
test rows come from its `validation` part, and the tokenizer development sample from `train`.

## Phase 1: standard BPE baseline

    python scripts/train_bpe_baseline.py

Trains `morphex/bpe.py` on the dev sample, scores it on corpus validation and writes
`artifacts/bpe_baseline/`. MorpheX will use the same trainer and settings, changing only
the `segment` function that limits where merges are allowed.

Training text and `Tokenizer.tokenize()` share `morphex.romanize.normalize_hinglish`:
Unicode normalization, case-folding, whitespace cleanup, and supported Devanagari-to-Roman
transliteration. Unsupported Devanagari sequences are preserved and become unknown tokens.
Noisy-spelling correction is not included in tokenizer inference yet.

## Phase 2: MorpheX and boundary scores

    python scripts/train_bpe_baseline.py --morphex     # same trainer and settings, rule splits
    python scripts/score_boundaries.py                 # dev words
    python scripts/score_boundaries.py --gold data/gold/gold_test.csv   # final, run once
