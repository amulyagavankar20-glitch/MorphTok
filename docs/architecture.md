# Architecture and scope (draft v0.1, 12 Dec 2026)

> Updated 18 Dec 2026: the chat LLM became a tool-calling decoder behind a router.
> See [plan.md](plan.md) for the current diagram and decisions; this file keeps the
> component details.

```mermaid
flowchart TD
  V["Voice: Whisper to text"] --> N["Normalize to Roman Hinglish"]
  T["Typed text"] --> N
  N --> M["MorpheX tokenizer"] --> E["Adapted encoder"] --> I["Intent classifier"]
  N --> L["Chat LLM (own tokenizer)"]
  I --> L --> R["Text reply"]
```

## Components
| Component | Starts from | What gets trained |
|---|---|---|
| Speech to text | Whisper-small | Fine-tune on Hindi-English speech |
| Normalizer | Unicode/case normalization and rule-based Devanagari-to-Roman transliteration | Nothing; implemented in `morphex/romanize.py` |
| Tokenizer | Morphology rules, constrained BPE | The whole tokenizer |
| Encoder | XLM-RoBERTa base | Initialize new token vectors from old subwords; adapt embeddings and the final transformer layer with contrastive learning |
| Intent classifier | The encoder | Classification head |
| Tool-calling LLM | Pretrained instruct model, chosen by benchmark | Prompted with the tool schema and few-shot examples, no training (`llm-benchmark.md`) |

For the vocabulary swap: keep vectors of existing tokens, start each new token from the
average of its old subword vectors, then continue masked-language training.

The memory-constrained Phase 4 run uses gradient checkpointing and trains the swapped
embeddings plus the final XLM-R layer. Contrastive learning on PHINC train pairs is the
default; `--objective mlm` retains the exploratory MLM path, and
`--unfreeze-last-layers 0` keeps all transformer layers frozen. Retrieval on PHINC
validation is always measured against untouched XLM-R, with the same text
normalization applied to both models. The held-out test split is excluded by default;
pass `--evaluate-test` only for a final run. Metrics distinguish untouched XLM-R, the
untrained vocabulary swap, and the adapted model. See `docs/roadmap.md` for pilot
results.
Install dependencies into the project environment with
`uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt`, then run
`uv run --python .\.venv\Scripts\python.exe python scripts\adapt_xlmr.py`. Use
`--variant bpe` to evaluate the standard BPE tokenizer instead of MorpheX. Outputs go
to a new directory under `artifacts/encoder/` and do not overwrite tokenizer artifacts.

## Decisions
| Topic | State |
|---|---|
| Custom tokenizer built by us; encoder adapted, not trained from scratch | Decided |
| Downstream task: intent classification | Decided |
| RAG out of v1 | Decided |
| Voice input through Whisper | Proposed |
| Pretrained LLM for tool calls; user-facing replies are templates | Decided |
| Domain: retail support; intents from the cleaned retail dataset; tools in `morphex/tools.py` | Decided |

## Requirements
- Accept typed Roman Hinglish (and recorded speech, if voice is kept).
- Normalize supported Devanagari to Roman; noisy-spelling normalization remains future work.
- Predict intent with a confidence score; ask again when it is low.
- Reply in Hinglish text from fixed templates; the model only emits tool calls, clarifications or refusals.
- Research Mode: tokens, intent, standard BPE against MorpheX.
- Every reported number reproducible from a config file and a fixed seed.
- Store no user audio by default.

## Stack
Python, PyTorch, Hugging Face (Transformers, Tokenizers, PEFT), FastAPI, simple web UI, Docker.

## Out of scope
Training an LLM from scratch, phonetics, live phone calls. Other languages are not trained; they are inherited from the base model and at most spot-checked.
Later: voice output, retrieval, more tasks, mobile app.
