# Final plan (v3, 20 Dec 2026)

Supersedes v2. Change: **no fine-tuning of the chat or tool-calling model.** The agent
uses a pretrained model through prompting, and the project benchmarks pretrained models
on verified Hinglish tool calling. The MorpheX evidence stays in the encoder study.

## Goal
A Hinglish-first support agent with a measured core: a **router** (MorpheX tokenizer +
XLM-R encoder + intent head) gates a **pretrained LLM** that turns the message into a
validated tool call. Whisper provides voice. Replies are fixed templates.

```mermaid
flowchart TD
  V["Voice: pretrained Whisper"] --> N["Normalize to Roman Hinglish"]
  T["Typed text"] --> N
  N --> R["Router: MorpheX encoder + intent head"]
  R -- "low confidence" --> Q["Ask again"]
  R -- "confident" --> L["Pretrained LLM, schema prompt + few-shot"]
  L --> J{"Valid JSON per tool contract?"}
  J -- "no, after 1 retry" --> H["Hand off to human"]
  J -- "tool_call" --> X["Backend executes tool"] --> Y["Hinglish template reply"]
  J -- "clarify / refuse" --> Y
```

## What changed and why
- Fine-tuning data was the bottleneck: synthetic chat replies overfit templates, and no
  real Hinglish support dialogues with tool labels exist. A decoder fine-tune on
  template data would mostly learn the templates.
- Pretrained instruct models already read Hindi and English. The open questions are how
  well they handle *messy Roman Hinglish*, and which one to use. That is answerable
  with the verified data and scorer already built.
- The decoder vocabulary transplant and tool-calling fine-tune (old W4/W5) are removed.
  The code is in Git history (commit `d10db19`) if it is ever wanted again.

## Workstreams and status
| ID | Work | Gate | Status |
|---|---|---|---|
| W0 | Local checks (`pytest`, `smoke_ablation.py`) | Pass, exit 0 | Ablation smoke passed; run the rest after the code removal |
| W1 | Encoder ablation E0-E3 on Colab (`docs/encoder-ablation.md`) | 3 seeds, paired CIs | Code done; run pending |
| W2 | Tool contract, verified data, scorer, agent loop | Tests pass | Done |
| W3 | Intent head on the encoders, noisy test sets, optional Laya zero-shot baseline | Macro F1 and ECE with CIs | Code done; run pending (needs W1) |
| W4 | **Pretrained-LLM tool-calling benchmark** (`docs/llm-benchmark.md`) | Table over models and noise levels, human set | Spec done; code pending |
| W5 | Voice: pretrained Whisper, Roman output, WER on ~30 own clips | WER reported | Not started |
| W6 | Router + chosen LLM + backend in FastAPI, Research Mode | End-to-end demo, latency measured | Loop done; wiring pending |
| W7 | Release: README, model card, licences | Every number reproducible | Not started |

Order: W0 -> W1 -> W3 -> W4 -> W5 -> W6 -> W7. W4 needs no training, so it can start
now in parallel with W1.

## Decisions
| Topic | Decision |
|---|---|
| LLM | Pretrained only. Chosen by validation score from a small candidate set (see W4), tested once |
| Fine-tuning | None for the LLM. The encoder adaptation in W1 is the only training, plus linear heads |
| Replies | Fixed Hinglish templates; the model emits tool calls, clarifications or refusals |
| Retrieval (RAG) | Not used |
| Voice | Pretrained Whisper; no fine-tuning |
| Languages | Hinglish is the measured claim; others are inherited from the pretrained models |
| Synthetic data | Used only for evaluation and few-shot examples, never to train a model |

## Honest limits
- The MorpheX claim rests on the encoder study (W1/W3). The LLM benchmark compares
  pretrained models; it does not test the tokenizer, because pretrained LLMs keep their
  own. Say so in the README.
- Tool-calling data is template-built (about 70 templates). Expand it and write the human
  test set (50-100 messages, hand-written, never AI-written) before trusting numbers.
- Gold boundary test labels came from a separate Claude instance; human spot-check pending.
- The MorpheX corpus is CC BY-NC-SA 4.0, so anything derived from it is non-commercial.
- A null result for MorpheX is reported as such.

## Compute
Training happens only for W1 (and the linear heads in W3), on Colab. W4 is inference:
small open models run on Colab T4 (or locally in 4-bit); API models cost tokens, so cap
the test run size.
