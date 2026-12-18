# Phases and evaluation

> The final plan, workstreams W0-W8 and the dropped chat fine-tune are in
> [plan.md](plan.md). The table below is the original phase list; where it conflicts
> with `plan.md`, `plan.md` wins (Phase 7 is now the tool-calling decoder, W4-W5).

| Phase | Work | Gate to pass |
|---|---|---|
| 0 | Freeze datasets, splits, experiments | Manifest saved; test sets locked |
| 1 | Tokenizer pipeline, standard BPE baseline | Same input gives same output; tests pass |
| 2 | MorpheX constrained BPE | Trained under the baseline's conditions |
| 3 | Tokenizer evaluation | Comparison table written, win or lose |
| 4 | Encoder vocabulary swap, adaptation, embeddings | Retrieval results against the untouched encoder |
| 5 | Intent classifier | F1 against a standard baseline |
| 6 | Robustness and ablation (E1-E4) | All runs logged and repeatable |
| 7 | Tool-calling decoder with MorpheX vocabulary (was: chat model with QLoRA) | Beats controls on verified tool-call accuracy, all noise levels |
| 8 | Speech input | Word error rate before and after fine-tuning |
| 9 | Integration, Research Mode, release | End-to-end demo |

Phase 7 can start after phase 0. Re-estimate the timeline after phase 1.

## Phase 4 pilot status

MLM-only adaptation did not pass the gate: the initial MorpheX vocabulary swap scored
Recall@5 `0.3293` / MRR `0.2992` on validation; 500 MLM steps scored `0.3300` /
`0.3017`, while 2,000 steps with the final layer unfrozen fell to `0.3163` / `0.2815`.
Those early comparisons used raw text for untouched XLM-R but normalized text for
MorpheX, so the baseline numbers from those runs are not directly comparable.

The supervised contrastive run passed the retrieval gate. It trained on the 10,886
PHINC training pairs for 500 steps (batch 32, temperature `0.05`, learning rate
`2e-5`, max length 128, final transformer layer unfrozen). Peak allocated VRAM was
`1,200.6 MB`. Both untouched XLM-R and MorpheX received identical normalized text.
Validation Recall@5/MRR improved from `0.3702`/`0.3252` to `0.6578`/`0.5778`;
held-out test improved from `0.3877`/`0.3362` to `0.6562`/`0.5898`. The checkpoint
and detailed metrics are in the ignored local output
`artifacts/encoder/morphex_contrastive_final_normalized/`.

**Interpretation limit:** this result compares a contrastively trained encoder
using the MorpheX vocabulary against an untouched XLM-R baseline. It combines
the effects of contrastive training and the tokenizer, so it does not isolate a
MorpheX tokenizer benefit. The tokenizer effect remains unmeasured until the
controlled encoder ablation in Step 1 is complete.

The test split was also inspected in an earlier two-step smoke run before test
evaluation became opt-in and before shared normalization was enforced. That result
was not used to select the objective or hyperparameters; the final metrics above use
the corrected shared-normalization evaluation. Do not use the test split as a tuning
target.

## Evaluation
| Part | Measure | Compare with |
|---|---|---|
| Tokenizer | Tokens per word, segmentation accuracy, unknown rate | Standard BPE, pretrained tokenizers |
| Embeddings | Recall@5, MRR | Untouched encoder |
| Intent | Macro F1, including misspelled input | Standard-BPE encoder |
| Tool-calling decoder | Exact match, false-call rate, bits per character | Original-tokenizer and BPE-swap controls, untuned base, prompted larger model |
| Speech | Word error rate, clean and noisy | Untuned Whisper |
| System | Response time, memory | First working version |

## Risks
| Risk | Response |
|---|---|
| MorpheX does not beat standard BPE | Report it, ship the better encoder |
| Too large for one person | Release tokenizer, chatbot, speech separately |
| Vocabulary swap weakens the encoder | Adapt on the corpus, compare with untouched |
| No good intent or chat data | Settle in phase 0; hand-label a small set |
| Whisper writes Hindi in Devanagari | Transliterate in the normalizer and test |
| Models do not fit free Colab | Smaller model, or paid GPU for short runs |
