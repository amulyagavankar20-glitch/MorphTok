# MorpheX

Morphology and code-mixing aware tokenizer for Roman-script Hinglish, with an adapted
encoder (router), a pretrained LLM that produces validated tool calls (no fine-tuning), and a
retail-support agent with voice input on top.

**Status:** tokenizer and its evaluation are complete; the XLM-R encoder ablation, the
tool-calling contract, verified data, scorer and agent loop are implemented. The encoder
ablation has not been run yet, and the decoder, intent head and voice are not built.
See the [final plan](docs/plan.md) and [handoff](docs/HANDOFF.md).

## Question
Does morphology-constrained BPE beat standard BPE for Roman Hinglish, both as a tokenizer
and on a downstream task? Results get reported either way.

## Docs
- [Final plan and status](docs/plan.md)
- [Architecture and scope](docs/architecture.md) ([original draft, PDF](docs/MorpheX_architecture_and_scope.pdf))
- [Phases and evaluation](docs/roadmap.md)
- [Tokenizer results](docs/results.md)
- [Retail data choice](docs/retail-data.md)
- [Data sources, licences and download](docs/data.md)
- [Colab workflow](docs/colab-workflow.md)
- [Tool-calling data and scoring](docs/toolcall-data.md)
- [Pretrained-LLM tool-calling benchmark spec](docs/llm-benchmark.md)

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
    python scripts/score_boundaries.py --gold gold/gold_test.tsv   # final, run once

## Phase 4: XLM-R retrieval adaptation

The adaptation code is implemented in `morphex/xlmr.py` and
`scripts/adapt_xlmr.py`. Training and fine-tuning run on Google Colab, not the
local machine. Build and upload the Colab bundle as described in
[the Colab workflow](docs/colab-workflow.md), then add the command below to the
notebook's `COMMANDS` cell. Choose a new output directory for each run; checkpoints
belong on Drive, not in Git.

    ["python", "scripts/adapt_xlmr.py", "--variant", "morphex", "--objective", "contrastive", "--max-steps", "500", "--batch-size", "32", "--learning-rate", "2e-5", "--contrastive-temperature", "0.05", "--seed", "42", "--output-dir", "/content/drive/MyDrive/MorpheX/artifacts/encoder/morphex_contrastive_seed42"]

## Retail data preparation

`scripts/prepare_retail.py` downloads and prepares the retail intent dataset.
To inspect an already prepared split, pass its directory to
`scripts/inspect_retail.py`. The noise model uses only the frozen normalization
training split; its output is ignored by Git. Generate the deterministic noisy
test sets after preparing the retail data and noise model:

    uv run --python .\.venv\Scripts\python.exe --with huggingface-hub python scripts/prepare_retail.py --out data/retail
    uv run --python .\.venv\Scripts\python.exe python scripts/inspect_retail.py --path data/retail
    uv run --python .\.venv\Scripts\python.exe python scripts/learn_noise.py
    uv run --python .\.venv\Scripts\python.exe python scripts/make_noisy_test.py

`learn_noise.py` requires `data/frozen/normalization/train.parquet`; the retail
preparation and noise outputs remain local under ignored `data/` and `artifacts/`.

## Tool-calling data (no model needed)

    python scripts/make_toolcall_data.py        # writes data/toolcall/ (ignored by Git)
    python scripts/eval_toolcall.py --gold data/toolcall/test_realistic.jsonl --predictions preds.jsonl

See [docs/toolcall-data.md](docs/toolcall-data.md).
