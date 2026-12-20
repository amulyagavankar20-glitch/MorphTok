# Decoder vocabulary transplant and tool-calling fine-tune: SHELVED (20 Dec 2026)

> Not part of the plan. Decision: no fine-tuning; see `plan.md` and `llm-benchmark.md`.
> Kept only as a record. The implementation is in Git history at commit `d10db19`.

Question: does the MorpheX vocabulary help inside a pretrained decoder, with
compute and data held equal?

## Base model
A small open instruct decoder that fits a Colab T4: Qwen2.5-0.5B-Instruct first
(Qwen2.5-1.5B-Instruct if memory allows). Check the licence on the model card for
whatever is used. The implemented default is Qwen2.5-0.5B-Instruct, revision
`7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0). The larger prompted
reference is Qwen2.5-1.5B-Instruct, revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache-2.0).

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
   with accumulation; run the 3-step CPU smoke locally, then measure peak VRAM in a
   3-step Colab fit check. The default Stage-2 microbatch is one example, with four
   gradient-accumulation steps.

## Metrics
- **Language modelling:** bits per character on held-out corpus validation text
  (tokenizer-independent, so variants are comparable). Never compare token perplexity.
- **Downstream:** `scripts/eval_toolcall.py` on `test_clean/realistic/heavy` and the
  human set; mean +/- SD over seeds and paired bootstrap CIs for D2 - D1 and D2 - D0.
- **External reference:** prompt-only Qwen2.5-1.5B-Instruct on the same evaluation
  files; no fine-tuning or test-based prompt selection.
- **Cost:** prompt tokens, generated tokens, and generation latency per variant/split.
- Test files are scored once, after all selection is done.

## Reading the result
D2 - D1 is the size- and recipe-matched tokenizer comparison. If its interval includes
zero, report no measurable benefit. D0 shows what is lost or gained by leaving the
original vocabulary. A transplant that forgets the base model's abilities shows up as D0
beating D1 and D2 on tool calling; say so plainly.

## Before running on Colab
- `scripts/make_colab_bundle.py` includes the `data/toolcall/` JSONL files, both
  tokenizer files, and `data/frozen/corpus_val.parquet` for BPC evaluation. Generate
  the tool-call data before bundling if it is not already present; never pass
  `--force` for frozen test data.
- `scripts/transplant_decoder.py`, `scripts/finetune_toolcall.py`,
  `scripts/generate_toolcall_preds.py`, and `scripts/aggregate_toolcall.py` implement
  the workstreams. They use config-hashed resumable checkpoints and export metrics
  under `results/`. `scripts/smoke_decoder.py` exercises D0-D3 for three steps on
  synthetic data, without model downloads or test-split reads.

## Review notes (19 Dec)
- **Spaces:** the project tokenizers mark word ends, so a space and "no space" decode
  identically. Outputs therefore never rely on spaces; multi-word products are slugs
  (`phone_cover`) in the tool contract. Regenerate `data/toolcall/` after this change.
- **Bits per character is exactly comparable only between D1 and D2.** Both normalize
  (casefold) the text, while D0 keeps case, so D0 carries extra case information. Do not
  read D0 vs D1/D2 differences in bits per character as a tokenizer effect.
- **Stage 1 token budget:** the script default (`--token-budget 131072`) is far too small
  to re-learn 16K embedding rows. Set it explicitly, identical for all variants, after
  measuring tokens per second in the smoke run (aim for tens of millions of tokens).
- **Prompt length:** every example carries the full tool schema in the system prompt.
  That is fair across variants but slow on a T4. Measure sequence length in the smoke run;
  shorten the system prompt if it dominates training time.
