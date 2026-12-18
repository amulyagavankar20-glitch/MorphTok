# Project handoff (read this first)

For any AI assistant or collaborator picking up MorpheX. Last updated 2026-12-16.
Read this, then `README.md`, `docs/architecture.md`, `docs/roadmap.md`, `docs/results.md`
and `docs/colab-workflow.md`.

## Goal
Build **MorpheX**: a morphology- and code-mixing-aware tokenizer for Roman-script Hinglish,
an XLM-R encoder adapted to it, an intent classifier, and a retail-support chatbot with
voice input and a "Research Mode" that compares standard BPE against MorpheX.
Domain: retail / e-commerce support.

Target system (see `docs/plan.md`, which supersedes older text): typed or spoken Hinglish
-> (Whisper for voice) -> router (MorpheX encoder + intent head) -> tool-calling decoder
with the MorpheX vocabulary -> validated JSON tool call -> backend -> template reply.
The free-text QLoRA chat model was dropped (synthetic replies overfit templates);
Whisper fine-tuning only if a licensed code-mixed dataset is found. No RAG.

## Working style of the owner (Amulya)
Terse, no fluff, structured output. Wants text that does not read as AI-written.
Prefers iterating in small steps. Limited AI credits: keep changes small, do not
rewrite working code, avoid long explanations.

## Hard rules
- **All training and fine-tuning runs on Google Colab only** (T4). The local machine
  (Windows, PowerShell, `uv`, RTX 4050) is for code, tests, data prep and tiny smoke runs.
- **Frozen test data is never edited or tuned on:** `gold/gold_test.tsv`, test/val splits
  under `data/frozen/**`, PHINC test, `data/retail/test*.parquet`. Segmenter rules must
  not be changed after seeing test scores.
- `gold/gold_test.tsv` was labelled by a separate Claude instance with no access to the
  rules; a human spot-check is still pending. Say so in any write-up.
- Licences: HingCorpus and L3Cube are CC BY-NC-SA 4.0 (non-commercial, share-alike).
  The noise model learned from L3Cube-TN must not go into Git. Never commit `data/`,
  `artifacts/`, checkpoints or the noise model.
- The Colab data bundle goes only in a private Drive folder. The GitHub token used in
  Colab must be fine-grained, read-only (Contents: read), this repo only, stored as the
  Colab Secret `GITHUB_READ_TOKEN`.
- Do not have an AI write the human retail test messages (independence).
- Always check the pytest exit code before committing (a failing test was once pushed
  by hiding it behind a pipe).

## Repo and environment
Private GitHub repo `amulyagavankar20-glitch/MorphTok`. Data (3.8 GB) stays on the
owner's machine. Local: `C:\Amulya\Projects\MorphTok`, run scripts with
`uv run --python .\.venv\Scripts\python.exe python ...` or plain `python` in the venv.
Colab runs Python 3.13; pins are in `requirements-colab.txt` (sentencepiece 0.2.3 is
required because 0.2.0 has no 3.13 wheel). The Colab notebook only clones when
`/content/MorphTok` is missing, so run `!rm -rf /content/MorphTok` before re-cloning
to pick up pushes.

## What is done
- Phase 0: data freeze (hash-based splits), `scripts/phase0_freeze.py`.
- Phase 1-3: deterministic BPE trainer (`morphex/bpe.py`), rule-based Roman Hinglish
  segmenter (`morphex/segment.py`), MorpheX = same BPE with merges blocked across
  proposed splits. Gold boundary sets in `gold/`.
- Retail intent data (Hari5115/hinglish-retail-intent-dataset, synthetic, MIT, 13
  intents): leakage cleaning, few-shot regimes, learned-noise test sets
  (realistic ~21% / heavy ~44% of words changed).
- Phase 4 pilot: XLM-R vocabulary swap + contrastive training on PHINC pairs
  (`morphex/xlmr.py`, `scripts/adapt_xlmr.py`).
- Colab workflow: bundle, resumable runs, notebook (`notebooks/colab_runner.ipynb`).
  Verified on real Colab up to GPU check (T4 works).
- Encoder ablation code: variants `xlmr` (original tokenizer), `bpe`, `morphex`;
  `scripts/run_encoder_ablation.py`, `scripts/aggregate_encoder.py` (per-query paired
  bootstrap), `scripts/smoke_ablation.py`.

## Key results so far
- Tokens per word (corpus validation): BPE 8K/16K/32K = 1.197/1.105/1.055;
  MorpheX = 1.314/1.241/1.202 (about 10-14% more tokens).
- Boundary F1 on 141 test words: BPE 17.6/12.7/3.4% vs MorpheX 56.3/61.4/66.7%
  (8K/16K/32K). Rules alone: 67.3%.
- Retrieval pilot (PHINC, Recall@5): untouched XLM-R 0.370 val / 0.388 test ->
  adapted MorpheX 0.658 / 0.656. **Not attributable to the tokenizer**: no control
  yet. The ablation (E0 untouched, E1 original tokenizer + same training, E2 BPE-16K,
  E3 MorpheX-16K, seeds 42/43/44) exists to answer this.
- Retail intent: char n-gram probe ceiling 95.7% (all data), 84.4% at 10 per intent.
- If MorpheX shows no downstream gain, report it as "better boundaries, small token
  cost, no downstream gain". That is a valid result.

## Added 18 Dec 2026
`morphex/tools.py` (contract), `morphex/agent.py` (turn loop, mock backend),
`scripts/make_toolcall_data.py`, `scripts/eval_toolcall.py`, `tests/test_toolcall.py`,
and docs `plan.md`, `toolcall-data.md`, `decoder-transplant.md`. These are pure Python and
tested; the decoder training code (W4/W5) is specified but not written.

## Pending (in order)
1. Locally: `python -m pytest -q` (check exit code) and `python scripts\smoke_ablation.py`
   (must print `SMOKE OK`). These torch-dependent parts were NOT run by the last
   assistant (no torch in its sandbox), so expect possible small fixes.
2. Build and upload the Colab bundle (`scripts/make_colab_bundle.py`), run the ablation
   on Colab with the `COMMANDS` list from `docs/colab-workflow.md` (9 runs + final test,
   a few hours, resumable).
3. Import `results.zip` with `scripts/import_colab_results.py`, run
   `scripts/aggregate_encoder.py`, commit `docs/encoder-ablation.md`.
4. Run `scripts/intent_head.py` on the W1 checkpoints and aggregate the cached-embedding
   intent metrics with `scripts/aggregate_intent.py`; the three test variants are held
   out from C selection and temperature calibration. See the W3 commands in
   `docs/colab-workflow.md`.
5. Chatbot: template replies, FastAPI, Research Mode (BPE vs MorpheX), voice via
   pretrained Whisper in front of the same pipeline.
6. Follow `docs/plan.md` workstreams W3-W8: intent head, decoder transplant (spec in
   `docs/decoder-transplant.md`), tool-calling fine-tune scored by `eval_toolcall.py`,
   Whisper baseline, FastAPI wiring. Expand tool-call templates and write the human test
   set before training.
7. Optional: ~50-100 human-written messy retail test messages by the owner;
   human spot-check of `gold/gold_test.tsv`; cleanup complete: `Work-Done-by-ME.md`
   was archived as `docs/status-2026-12-16.md`; `.kilo/agents/data.md`,
   `UV_VENV_SETUP.txt`, and `dta.ipynb` were removed. Keep `new-fixes.md` until
   the human spot-check is complete.

More detailed step descriptions live in `docs/copilot-brief.md`.
