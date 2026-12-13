# MorpheX

Morphology and code-mixing aware tokenizer for Roman-script Hinglish, with an adapted
encoder, intent classification and a chatbot on top.

**Status:** planning and data collection. No model code yet.

## Question
Does morphology-constrained BPE beat standard BPE for Roman Hinglish, both as a tokenizer
and on a downstream task? Results get reported either way.

## Docs
- [Architecture and scope](docs/architecture.md) ([original draft, PDF](docs/MorpheX_architecture_and_scope.pdf))
- [Phases and evaluation](docs/roadmap.md)
- [Data sources, licences and download](docs/data.md)

Data is not stored in this repository.

## Phase 0: freeze the data
Put the five `morphex_*.parquet` files in `data/processed/`, then:

    pip install -r requirements.txt
    python -m pytest -q tests
    python scripts/phase0_freeze.py --profile   # check counts first
    python scripts/phase0_freeze.py             # writes data/frozen/ and locks it

Splits are assigned by a hash of the normalized text, so duplicates stay together:
80/10/10 for the small sets, 0.1% validation and 0.1% test for the corpus. The tokenizer
development sample comes from corpus training text only.
