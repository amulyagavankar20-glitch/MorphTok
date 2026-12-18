# Decoder vocabulary transplant (W4) and tool-calling fine-tune (W5)

Question: does the MorpheX vocabulary help inside a pretrained decoder, with
compute and data held equal?

## Base model
A small open instruct decoder that fits a Colab T4: Qwen2.5-0.5B-Instruct first
(Qwen2.5-1.5B-Instruct if memory allows; `docs/chat-qlora.md` records its Apache-2.0
declaration). Check the licence on the model card for whatever is used. Pin the revision.

## Variants (identical data, steps, seeds, optimizer)
| ID | Tokenizer | Notes |
|---|---|---|
| D0 | Original | Continued training as below, no vocabulary change |
| D1 | BPE-16K swapped in | Embeddings and head re-initialised from old subwords |
| D2 | MorpheX-16K swapped in | Same initialisation recipe as D1 |
| D3 | None (no continued training) | Fine-tuned straight to tool calling; floor baseline |

Also report one larger prompted model on the same test set as an external reference.

## Initialisation (D1, D2)
Reuse `initialize_xlmr_vocabulary` logic: each new token starts as the mean of the
original-tokenizer subword vectors of its string. Do the same for the output head
(untie first if tied). Special tokens and the chat template keep their original vectors;
map them explicitly. Tool-call JSON needs `{ } " : , _` and digits: verify the new
vocabulary covers them and that the unknown rate on all training targets is 0, or add
reserved tokens. The MorpheX normalizer casefolds, which is why targets are lowercase.

## Training
1. **Stage 1, adapt (D0-D2):** continued causal-LM training on the train-only corpus
   sample (`data/frozen/tokenizer_dev_train_only.parquet`) in the bundle. Train the
   embeddings and head only, everything else frozen, LoRA off. Same token budget for all.
2. **Stage 2, tool calling (D0-D3):** LoRA (r=16) plus trainable embeddings/head on
   `data/toolcall/train.jsonl`; loss on the target JSON only; validate on
   `validation.jsonl`; select by validation exact match, never by test.
3. Seeds 42/43/44. Checkpoints on Drive, resumable, `config_hash` as in
   `docs/colab-workflow.md`. Fit check: 4-bit base, gradient checkpointing, batch 1-4
   with accumulation; measure peak VRAM in a 3-step smoke run first.

## Metrics
- **Language modelling:** bits per character on held-out corpus validation text
  (tokenizer-independent, so variants are comparable). Never compare token perplexity.
- **Downstream:** `scripts/eval_toolcall.py` on `test_clean/realistic/heavy` and the
  human set; mean +/- SD over seeds and paired bootstrap CIs for D2 - D1 and D2 - D0.
- **Cost:** tokens per prompt and generation latency per variant.
- Test files are scored once, after all selection is done.

## Reading the result
D2 - D1 is the size- and recipe-matched tokenizer comparison. If its interval includes
zero, report no measurable benefit. D0 shows what is lost or gained by leaving the
original vocabulary. A transplant that forgets the base model's abilities shows up as D0
beating D1 and D2 on tool calling; say so plainly.

## Before running on Colab
- `scripts/make_colab_bundle.py` does not yet include `data/toolcall/`. Add it (small
  JSONL files) and the MorpheX/BPE tokenizer files, then rebuild and re-upload the bundle.
- Write `scripts/transplant_decoder.py` (stage 1) and `scripts/finetune_toolcall.py`
  (stage 2) to this spec; reuse the resume, `config_hash` and results-export pattern of
  `scripts/adapt_xlmr.py`. Smoke-test all four variants for 3 steps locally first.
