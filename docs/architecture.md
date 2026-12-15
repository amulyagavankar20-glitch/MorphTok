# Architecture and scope (draft v0.1, 12 Dec 2026)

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
| Encoder | Pretrained multilingual encoder | New token vectors, then contrastive training |
| Intent classifier | The encoder | Classification head |
| Chat model | Qwen or Gemma, 1-4B | QLoRA on Hinglish conversations |

For the vocabulary swap: keep vectors of existing tokens, start each new token from the
average of its old subword vectors, then continue masked-language training.

## Decisions
| Topic | State |
|---|---|
| Custom tokenizer built by us; encoder adapted, not trained from scratch | Decided |
| Downstream task: intent classification | Decided |
| RAG out of v1 | Decided |
| Voice input through Whisper | Proposed |
| Fine-tuned chat LLM (alternative: template replies) | Proposed |
| Domain, intent labels and their source | Open |

## Requirements
- Accept typed Roman Hinglish (and recorded speech, if voice is kept).
- Normalize supported Devanagari to Roman; noisy-spelling normalization remains future work.
- Predict intent with a confidence score; ask again when it is low.
- Reply in Hinglish text.
- Research Mode: tokens, intent, standard BPE against MorpheX.
- Every reported number reproducible from a config file and a fixed seed.
- Store no user audio by default.

## Stack
Python, PyTorch, Hugging Face (Transformers, Tokenizers, PEFT), FastAPI, simple web UI, Docker.

## Out of scope
Marathi and other languages, training an LLM from scratch, phonetics, live phone calls.
Later: voice output, retrieval, more tasks, mobile app.
