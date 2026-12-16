# Work Done by Me

**Project:** MorpheX

**Status snapshot:** 16 December 2026

This document records completed work and measured results so far. It does not mean
that the full chatbot or production retail-support system is complete.

## Project direction

MorpheX is a morphology- and code-mixing-aware tokenizer for Roman Hinglish. The
intended system is:

1. Normalize typed Hinglish (and optionally speech transcribed by Whisper).
2. Tokenize with MorpheX.
3. Encode with an adapted XLM-RoBERTa model.
4. Predict an intent and confidence.
5. Route the request to a response or support action.

The chosen initial domain is e-commerce and retail support. RAG, other languages,
and live phone calls are outside the first release.

## Data work

- Reviewed the project datasets and documented their intended uses: HingCorpus for
  language text, MorphTok for morphology, PHINC for Hinglish-English pairs, and
  L3Cube-MLI / L3Cube-TN for language identification and normalization work.
- Recorded unresolved source or licence checks for some L3Cube datasets in
  `docs/data.md`; those still need confirmation before redistribution or model
  release.
- Selected `Hari5115/hinglish-retail-intent-dataset` as an initial retail intent
  dataset. Its Hugging Face card declares MIT and describes the data as synthetic,
  with about 10% spot-checked.
- Prepared a duplicate-filtered local version with 2,098 training, 208 validation,
  and 209 test messages over 13 intents. The target intents include `track_order`,
  `cancel_order`, `refund_status`, and `return_request`. The data is Roman-script
  only.
- Generated deterministic clean, measured-noise, and heavy-noise retail test
  variants. These are robustness probes, not a substitute for human-written real
  customer messages.

## Tokenizer and normalization work

- Built standard BPE and MorpheX with the same trainer, training data, and
  vocabulary-size settings; MorpheX constrains merges at morphology boundaries.
- Added a shared Hinglish normalizer for training and inference, including Unicode
  and case normalization, whitespace cleanup, and supported Devanagari-to-Roman
  transliteration.
- Added handling for observed Devanagari edge cases. Unsupported fragments remain
  visible and can become unknown tokens instead of silently aborting a sentence.
- Corpus checks covered 18,572 Devanagari-containing rows: normalization completes
  without raising, while 85 rows retain unsupported fragments.
- On the 141-word gold boundary evaluation at 16K vocabulary, MorpheX scored 61.4%
  boundary F1 versus 12.7% for standard BPE. MorpheX used 1.241 tokens per word
  versus 1.105 for BPE. These are tokenizer results; they do not by themselves prove
  downstream task improvement.
- Documented the tokenizer findings and remaining transliteration limits in
  `docs/results.md` and `new-fixes.md`.

## Encoder adaptation (Phase 4)

- Added `morphex/xlmr.py` and `scripts/adapt_xlmr.py` to initialize a custom
  vocabulary from XLM-RoBERTa base, train with either masked-language modeling or
  supervised contrastive learning, save reproducible metrics, and compare retrieval
  with untouched XLM-R.
- The selected run used contrastive training on the 10,886 PHINC training pairs,
  with batch size 32, 500 steps, learning rate `2e-5`, temperature `0.05`, sequence
  length 128, and the final transformer layer unfrozen.
- Both baseline and adapted encoder received the same normalized evaluation text.
  Peak allocated GPU memory was 1,200.6 MB on the RTX 4050.

| PHINC retrieval | Untouched XLM-R Recall@5 / MRR | Adapted MorpheX XLM-R Recall@5 / MRR |
|---|---:|---:|
| Validation | 0.3702 / 0.3252 | 0.6578 / 0.5778 |
| Test | 0.3877 / 0.3362 | 0.6562 / 0.5898 |

The selected checkpoint, custom tokenizer, and metrics are in the local,
Git-ignored directory `artifacts/encoder/morphex_contrastive_final_normalized/`.
The checkpoint was reloaded and produced finite embeddings in a smoke test.

**Evaluation caveat:** an earlier two-step smoke run inspected the PHINC test split
before test evaluation became opt-in and before shared normalization was enforced.
That exploratory result was not used to select the objective or hyperparameters.
Do not use the test split as a future tuning target.

## Retail baseline work

- The prepared retail split contains 13 labels, with 131-177 training examples per
  label and 11-22 examples per label in validation/test.
- A character n-gram plus logistic-regression probe scored 95.7% clean accuracy
  using all training rows and 84.4% with 10 examples per intent. On generated
  measured-noise and heavy-noise tests, the corresponding scores were 96.2% / 82.2%
  and 91.9% / 78.5%.
- These scores show the synthetic dataset is learnable; they are not final intent
  classifier results or evidence of real-world customer-support performance.

## Verification

- Added focused XLM-R tests for vocabulary initialization, special-token handling,
  contrastive loss, retrieval metrics, and trainable-layer selection.
- Latest complete project test run: **31 passed** using the project `uv` environment.
- Pylance diagnostics for the new XLM-R adapter and training script were clear.
- The CUDA-enabled project environment successfully ran the final adaptation on the
  RTX 4050.

## Roadmap from here

1. **Phase 5 - Intent classifier:** train on the retail intent data and report macro
   F1 against a standard baseline. Include misspellings and a human-written,
   held-out set; keep evaluation splits separate.
2. **Phase 6 - Robustness and ablations:** compare BPE and MorpheX under the same
   intent task and record results across seeds and noisy inputs.
3. **Phase 7 - Chat model:** test a small Qwen or Gemma model with QLoRA against an
   untuned baseline on fixed questions.
4. **Phase 8 - Speech:** add Whisper only if voice remains in scope; measure WER on
   clean and noisy speech.
5. **Phase 9 - Integration and release:** connect the intent model to retail
   responses/actions, add Research Mode, and prepare an end-to-end demo.

The encoder retrieval phase has been demonstrated, but the intent classifier,
chat model, speech path, retail backend actions, and integrated chatbot are not yet
implemented.

## Repository state

The encoder source, tests, and documentation changes are committed in
`6d7ff34` (`Implement XLM-R retrieval adaptation`). The local `dta.ipynb` remains
untracked and was left untouched. Data and model artifacts are ignored by Git and
are not included in this repository.
