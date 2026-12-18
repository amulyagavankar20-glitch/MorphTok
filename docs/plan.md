# Final plan (v2, 18 Dec 2026)

Supersedes the phase table in `roadmap.md` where they differ. Decision record: why the
chat fine-tune on synthetic replies was dropped, and what replaces it.

## Goal
A Hinglish-first support agent whose pieces are ours and measured:
a **router** (MorpheX encoder + intent head) in front of a **tool-calling decoder**
(a small pretrained decoder carrying the MorpheX vocabulary, fine-tuned to emit tool
calls), with Whisper for voice. Success is a measured comparison, not a demo alone.

```mermaid
flowchart TD
  V["Voice: Whisper"] --> N["Normalize to Roman Hinglish"]
  T["Typed text"] --> N
  N --> R["Router: MorpheX encoder + intent head"]
  R -- "low confidence" --> Q["Ask again"]
  R -- "confident" --> D["Tool-calling decoder (MorpheX vocab)"]
  D --> J{"Valid JSON per tool contract?"}
  J -- "no, after 1 retry" --> H["Hand off to human"]
  J -- "tool_call" --> X["Backend executes tool"] --> Y["Hinglish template reply"]
  J -- "clarify / refuse" --> Y
```

## Why the earlier chat fine-tune was dropped
Free-text replies on synthetic data gave a very low loss, which means the model learned
the templates, not the task. Reply quality cannot be verified automatically. A tool call
can: the right tool and arguments are known exactly, so every training and test example
is checked by code. The model never writes free text to the user; replies are templates.
The earlier exploratory QLoRA implementation was removed during repository cleanup;
this tool-call approach supersedes that baseline.

## Workstreams, gates and status
| ID | Work | Gate | Status |
|---|---|---|---|
| W0 | Local checks: `pytest`, `scripts/smoke_ablation.py` | Both pass, exit 0 | Pending (owner) |
| W1 | Encoder ablation E0-E3 on Colab (`docs/encoder-ablation.md`) | Report generated, 3 seeds | Code done; run pending |
| W2 | Tool contract, verified data, scorer, agent loop | Tests pass; data regenerates byte-identically from the seed | **Done** (this change) |
| W3 | Intent head on the encoder (cached embeddings), noisy test sets | Macro F1 vs BPE encoder, with CIs | Code done; Colab evaluation pending |
| W4 | Decoder transplant D0-D3 (`docs/decoder-transplant.md`) | Bits-per-character and tool-call accuracy vs controls | Spec done; code not started |
| W5 | Tool-calling fine-tune of D0-D3 + baselines, scored by `scripts/eval_toolcall.py` | Table with paired CIs, every noise level | Not started |
| W6 | Voice: Whisper baseline, Roman output, WER on ~30 own clips | WER reported clean and noisy | Not started |
| W7 | Router + decoder + backend in FastAPI, Research Mode | End-to-end demo; latency and memory measured | Loop done; model wiring pending |
| W8 | Release: README, model card, licences | Every number reproducible | Not started |

Order: W0 -> W1 -> W3 -> W4 -> W5 -> W6 -> W7 -> W8. W1 decides how W4 is framed: if
MorpheX shows no encoder gain, W4 still runs as a clean test, with lower expectations.

## Decisions
| Topic | Decision |
|---|---|
| Own model | Fine-tuned open decoder with our vocabulary and training, not from scratch (needs far more compute than Colab T4 allows) |
| Task | Hinglish request -> structured tool call, clarify, or refuse |
| Replies | Fixed Hinglish templates; no free-text generation to users |
| Retrieval (RAG) | Not used |
| Voice | Pretrained Whisper first; Whisper fine-tuning only if a code-mixed dataset with a clear licence is found |
| Languages | Hinglish is the measured claim. Other languages are inherited from the base model and only spot-checked, if at all |
| Synthetic data | Allowed for tool calling because every example is machine-verified; test sets still include human-written prompts |

## Honest limits (state these in the README)
- The tool-calling data is template-built (about 70 templates at the time of writing).
  Held-out *templates* test unseen phrasings, but a model that does well here may still
  fail on real phrasing. Expand templates (reviewed paraphrases) before training and
  add the human-written set below.
- Human test set: ~50-100 messy messages written by the owner, labelled with the
  expected tool call, never used for training or tuning. Without it, results are
  synthetic-only and must be described that way.
- Gold boundary test labels came from a separate Claude instance; human spot-check pending.
- The MorpheX corpus is CC BY-NC-SA 4.0, so models trained on it are non-commercial.
- Whether MorpheX helps downstream is unknown until W1 and W4/W5 finish. A null result
  is reported as such.

## Compute and credits
All training on Colab. Local work is code, tests, data prep and tiny smoke runs.
W1 is about 10 training runs (hours). W4 stage 1 is a few hours per variant, four
variants. Everything resumes from Drive checkpoints. Keep copilot prompts small and
spec-driven: the specs in `docs/` are written so one prompt per workstream suffices.
