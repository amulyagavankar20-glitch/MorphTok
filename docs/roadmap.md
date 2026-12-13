# Phases and evaluation

| Phase | Work | Gate to pass |
|---|---|---|
| 0 | Freeze datasets, splits, experiments | Manifest saved; test sets locked |
| 1 | Tokenizer pipeline, standard BPE baseline | Same input gives same output; tests pass |
| 2 | MorpheX constrained BPE | Trained under the baseline's conditions |
| 3 | Tokenizer evaluation | Comparison table written, win or lose |
| 4 | Encoder vocabulary swap, adaptation, embeddings | Retrieval results against the untouched encoder |
| 5 | Intent classifier | F1 against a standard baseline |
| 6 | Robustness and ablation (E1-E4) | All runs logged and repeatable |
| 7 | Chat model with QLoRA | Beats the untuned model on a fixed test set |
| 8 | Speech input | Word error rate before and after fine-tuning |
| 9 | Integration, Research Mode, release | End-to-end demo |

Phase 7 can start after phase 0. Re-estimate the timeline after phase 1.

## Evaluation
| Part | Measure | Compare with |
|---|---|---|
| Tokenizer | Tokens per word, segmentation accuracy, unknown rate | Standard BPE, pretrained tokenizers |
| Embeddings | Recall@5, MRR | Untouched encoder |
| Intent | Macro F1, including misspelled input | Standard-BPE encoder |
| Chat model | Human rating of fixed questions | Untuned model |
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
