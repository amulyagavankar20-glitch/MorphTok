# Brief for the coding assistant (read this fully before any step)

Project: MorpheX, a morphology-aware tokenizer for Roman Hinglish, an adapted XLM-R
encoder, and a retail-support intent classifier. Owner works on Windows, PowerShell, `uv`.
Run local Python with `uv run --python .\.venv\Scripts\python.exe python ...`.

## Compute: training happens on Google Colab only
All training and fine-tuning (encoder adaptation, intent fine-tuning, QLoRA, Whisper) runs on
Colab (assume a 16 GB T4; sessions disconnect without warning). The local machine is for code,
tests, data preparation, tiny smoke runs (a few steps) and aggregation. Every script meant for
Colab must: accept `--output-dir`; write `metrics.json` after each finished run; skip runs that
are already finished; resume after a disconnect; record torch version and GPU in its metrics;
use fixed seeds; keep large checkpoints on Drive, never in Git. Small result files (metrics, and
predictions as row index, gold label, predicted label, confidence, with no text) go in a tracked
`results/` folder.

## What exists (check the code, do not trust this list blindly)
- Tokenizers: `morphex/bpe.py`, `morphex/segment.py`, `morphex/romanize.py` (shared
  `normalize_hinglish`); 16K artifacts in `artifacts/bpe_norm16k/`, `artifacts/morphex_norm16k/`.
- Encoder: `morphex/xlmr.py`, `scripts/adapt_xlmr.py` (vocabulary swap, contrastive training on
  PHINC train pairs, retrieval metrics). One MorpheX run exists, in
  `artifacts/encoder/morphex_contrastive_final_normalized/`.
- Retail data (local, Git-ignored), columns `text,label`: `data/retail/{train,val,test}.parquet`,
  `test_noisy_realistic.parquet`, `test_noisy_heavy.parquet` (also `clean_text`).
  Built by `scripts/prepare_retail.py`, `learn_noise.py`, `make_noisy_test.py`.
- Gold boundary test: `gold/gold_test.tsv` (labelled by Claude, human spot-check pending).

## Non-negotiable rules
1. **Frozen test sets:** `gold/gold_test.tsv`, `data/frozen/**` test and validation files made by
   phase 0, PHINC test, `data/retail/test*.parquet`. Never edit them, never tune on them.
   Tune on validation only. Use test once per final configuration and say so in the docs.
2. **Fair comparison:** BPE and MorpheX must share vocabulary size (16K), normalization, data,
   steps, learning rate and seeds. Change one thing at a time.
3. **Seeds and statistics:** at least 3 seeds (5 for few-shot). Report mean and standard deviation,
   and a paired bootstrap 95% interval for every MorpheX-minus-BPE difference. Do not write
   "better" when the interval includes zero.
4. **Report negative results as they are.** Do not change an evaluation to rescue a result.
5. **No invented numbers.** Every number in a doc must be produced by a script from a saved
   `metrics.json` or predictions file. Generate result tables with code.
6. **Git hygiene:** never commit `data/`, `artifacts/`, checkpoints or the noise model (derived
   from non-commercial data). Run the full test suite and check its exit code before every
   commit. Small commits, one step each, docs updated in the same commit.
7. Training only on Colab (see above). If something does not fit a 16 GB GPU, report it instead
   of silently changing the setup.
8. Do not write human test data (step 4) yourself. It must come from the owner.

## Steps (do one at a time, then stop and report)

### Step 0: make the docs true
- `README.md`: status says downstream code is not implemented (encoder code exists); the phase 2
  command uses `data/gold/gold_test.csv` (now `gold/gold_test.tsv`); add sections for phase 4 and the
  retail data scripts with the real commands.
- `Work-Done-by-ME.md`: the "Repository state" paragraph says changes are uncommitted (they are
  committed in 6d7ff34). Update it, or move the file to `docs/progress.md`.
- `docs/roadmap.md`: the phase 4 result compares adapted MorpheX with untouched XLM-R. Say plainly
  that it does not isolate the tokenizer until step 1 is done.
Done when: README commands run as written; tests pass.

### Step 0b: Colab workflow (build once, reuse for every training step)
- `scripts/make_colab_bundle.py`: zips only what Colab needs, with a manifest of sha256 hashes
  and sizes: both 16K tokenizer files, `data/frozen/tokenizer_dev_train_only.parquet`,
  `data/frozen/semantics/*`, `data/retail/*`. Never the 3.8 GB corpus. Fail if over 500 MB.
- `notebooks/colab_runner.ipynb`: mount Drive; install pinned requirements; clone the private repo
  with a read-only GitHub token from Colab Secrets; unzip the bundle from Drive and verify hashes;
  run a command list set in one cell; zip `results/` to Drive when done.
- `scripts/import_colab_results.py`: unzips a downloaded `results.zip` into `results/` and refuses
  to overwrite a finished run with different config hashes.
Done when: a dry run of the bundle works locally and the notebook cells are consistent with the
real script paths.

### Step 1: encoder ablation (the missing control)
Current result (Recall@5 0.37 to 0.66) mixes two effects: contrastive training and the tokenizer.
Conditions, all with the same normalized text, steps, batch size, learning rate and seeds 42, 43, 44:
- E0: untouched XLM-R, original tokenizer, no training (exists).
- E1: original XLM-R tokenizer plus the same contrastive training. Add `--variant xlmr` to
  `scripts/adapt_xlmr.py` (no vocabulary swap). Use the same training protocol as E2 and E3 (embeddings plus last layer) if it fits a Colab
  GPU; if not, train the last layer only for every condition. Record the trainable-parameter count
  for every condition.
- E2: BPE 16K swap plus the same training (`--variant bpe`).
- E3: MorpheX 16K swap plus the same training (`--variant morphex`).
Deliver `scripts/run_encoder_ablation.py` (runs all, skips finished runs) and
`scripts/aggregate_encoder.py` writing `docs/encoder-ablation.md`: validation Recall@5 and MRR,
mean and standard deviation, parameter counts, bootstrap intervals for E3 minus E2 and E3 minus E1.
Run the test split once at the end with `--evaluate-test` for all conditions.
Done when: the doc exists, states which differences are significant, and the earlier smoke-run
caveat is repeated.

### Step 2: noisy validation sets
Extend `scripts/make_noisy_test.py` with a `--split val` option that writes
`val_noisy_realistic.parquet` and `val_noisy_heavy.parquet` using a different seed from the test
files. The existing `test_noisy_*` files must stay byte-identical: record their sha256 in
`data/retail/manifest.json` and assert it in a test.

### Step 3: intent classifier (phase 5)
`scripts/train_intent.py`: mean-pooled encoder, dropout, linear head, over encoders E0 to E3
(E0 with its original tokenizer; E1 to E3 from step 1) plus a character n-gram baseline.
- Regimes: 5, 10, 20 examples per intent (5 seeds, the same sampled subsets for every encoder) and
  all rows (3 seeds). Two modes: encoder frozen (head only) and last layer plus head.
- Choose learning rate and epochs on validation (clean and noisy) from a small fixed grid.
- Evaluate on: clean test, realistic-noise test, heavy-noise test, and later the human test set.
- Metrics: macro F1 and accuracy; confidence from max softmax; calibration error; the
  confidence threshold that reaches 95% precision on validation, with coverage on test.
- Save per-example predictions. `scripts/aggregate_intent.py` writes `docs/intent-results.md` with
  mean and standard deviation, and paired bootstrap intervals for MorpheX minus BPE in every cell.
Fast profile (use this first, it keeps Colab time short): for the frozen-encoder mode, embed every
train, validation and test text once per encoder, cache the vectors, and train the head on the
cache (seconds per run). Run the last-layer fine-tuning mode only for 10 per intent and all rows,
3 seeds. Add the remaining regimes only if time allows.
Done when: the table exists for every regime and test set, and the doc says where MorpheX does not
help.

### Step 4: human test set (owner writes it)
Generate `data/retail/human_test_template.csv` (columns `text,label`, 13 valid labels listed in a
header comment or companion file) and `scripts/validate_human_test.py`: checks labels, flags
duplicates and near-copies of training rows (word overlap 0.8), prints counts per intent (aim for
7 or more each, about 100 total). The owner writes messages in natural, messy spelling. When the
file is valid, record its hash in the manifest and add it to step 3's evaluation.

### Step 5: replies and routing
`morphex/respond.py`: one reply template per intent (Hinglish, hand-edited; Bitext English replies
may inspire them, with attribution), a `clarify` reply below the confidence threshold from step 3,
and a stub for order lookup. Unit tests for every intent and for the low-confidence path.

### Step 6: service and demo
FastAPI `/predict` returning normalized text, tokens from BPE and MorpheX side by side, intent,
confidence and reply; a small web page ("Research Mode") showing the same. Dockerfile. Do not store
user text by default. Smoke test with the demo and a screenshot in `docs/`.

### Step 7: voice baseline (needed before step 10)
Pretrained Whisper, no fine-tuning: audio to text, then `normalize_hinglish`, then the classifier.
Measure word error rate on about 50 clips the owner records (clean and noisy). Report intent
accuracy from speech against typed text.

### Step 8: release hygiene
Model card and licence notes: HingCorpus is CC BY-NC-SA 4.0 (non-commercial, share-alike), the
noise model derives from L3Cube-TN, the retail set is MIT and synthetic, Bitext is share-alike if
used. List limits: synthetic training data, 141-word boundary test labelled by a model, small test
sets. Add a reproduction guide with seeds and hashes.

### Step 9: chat model (phase 7, after steps 0 to 6 are done and reviewed)
The chat model uses its own tokenizer, so it does not test MorpheX. It is the application layer.
- Data: none exists. Build 1,500 to 3,000 synthetic Hinglish retail dialogues (customer message,
  then reply) from the 13 intents and the step 5 templates, with seeded variety and the learned
  spelling noise applied to customer turns. The owner reviews a 10% sample. Keep a separate
  held-out prompt set of about 100 (the owner's human test messages are the best source).
- Model: a 1B to 2B instruct model such as Qwen2.5-1.5B-Instruct or a Gemma 2B variant. Check the
  licence first. 4-bit QLoRA with PEFT and bitsandbytes on Colab, sequence length 256, small batch with
  gradient accumulation. Up to about 3B parameters fits a T4. Do not silently change the model
  size.
- The model must never invent order details. Facts (status, dates, amounts) come from the backend
  stub and are inserted into the prompt; if the reply contradicts them or breaks a simple rule
  check, fall back to the step 5 template.
- Evaluate: untuned against tuned on the fixed prompts, rated blind by the owner (correctness,
  natural Hinglish, safe), plus the rule checks. Report both.
Done when: results doc exists with the blind ratings, and the fallback path is tested.

### Step 10: speech fine-tuning (phase 8, after step 7 gives a baseline)
- First list candidate open Hindi-English code-switched speech datasets with their licences and
  transcript scripts, and wait for the owner to choose. Do not download before that.
- Transcripts become Roman Hinglish with `normalize_hinglish`. Hold out speakers for validation
  and test. Whisper-small with fp16, gradient checkpointing and small batches (or LoRA), on
  Colab.
- Evaluate word error rate before and after on held-out speakers and on the owner's 50 clips, clean
  and with added noise at a fixed signal-to-noise ratio. Also report intent accuracy from speech
  against typed text.
Done when: before and after word error rates are in a generated doc with the caveats.

## Report format after each step
Commit hash, tests run and their exit code, the exact commands the owner should run, the paths of
generated files, and the headline numbers copied from the generated docs. List anything that
failed or was skipped.
