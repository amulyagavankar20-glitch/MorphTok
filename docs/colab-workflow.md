# Reusable Google Colab workflow

All model training and fine-tuning runs on Google Colab. The local machine is for
data preparation, tests, and bundle creation. The bundle contains the two 16K
tokenizer JSON files, the train-only tokenizer-development sample, corpus
validation text, frozen semantic pairs, prepared retail data, and tool-call
JSONL splits. It excludes the full corpus, checkpoints, and noise model.

## Build the data bundle locally

From the repository root in PowerShell, validate the required inputs and list
their SHA-256 hashes and byte sizes:

```powershell
uv run --python .\.venv\Scripts\python.exe python scripts\make_colab_bundle.py --dry-run
```

Create the archive (the script rejects bundles larger than 500 MiB):

```powershell
uv run --python .\.venv\Scripts\python.exe python scripts\make_colab_bundle.py --output artifacts\colab_bundle.zip
```

Upload `artifacts\colab_bundle.zip` to `MyDrive/MorpheX/colab_bundle.zip`.

## Run from the notebook

Open `notebooks/colab_runner.ipynb` in Google Colab and run its cells in order.
Before cloning, add a Colab Secret named `GITHUB_READ_TOKEN` containing a
fine-grained, read-only GitHub token with Contents read access to this private
repository. Do not paste the token into a notebook cell. The notebook mounts
Drive, clones the repository without putting the token in the remote URL,
installs the exact package versions from `requirements-colab.txt`, and verifies
all bundle hashes before extracting its data.

The notebook's `COMMANDS` cell is configured for the Step 1 encoder ablation.
The runner executes all validation configurations first and evaluates the frozen
test split only after those have finished. It computes the untouched E0 test
baseline once and reuses that saved metric for the trained conditions. It uses
seeds 42, 43, and 44, the
same 500 steps, batch size 32, learning rate `2e-5`, and one unfrozen final
transformer layer for E1/E2/E3. Set `--output-root` to a persistent Drive
directory; each variant/seed gets its own checkpoint subdirectory.

```python
COMMANDS = [[
    "python", "scripts/run_encoder_ablation.py",
    "--output-root", "/content/drive/MyDrive/MorpheX/artifacts/encoder-ablation",
    "--results-dir", "results",
    "--max-steps", "500",
    "--batch-size", "32",
    "--learning-rate", "2e-5",
    "--temperature", "0.05",
    "--max-length", "128",
    "--unfreeze-last-layers", "1",
], [
    "python", "scripts/aggregate_encoder.py",
    "--results-dir", "results",
    "--output", "/content/drive/MyDrive/MorpheX/encoder-ablation.md",
]]
```

Every adaptation run writes only `metrics.json` and a text-free `predictions.csv`
to `results/<variant>_seed<seed>/`; full checkpoints remain under `--output-root`
on Drive. If Colab disconnects, rerun the same commands to resume incomplete
training and skip finished runs. When all configured commands succeed, the final
cell zips `results/` to
`MyDrive/MorpheX/results.zip`. Keep result metrics and predictions small; saved
predictions must contain row index, gold label, predicted label, and confidence,
not source text. Do not put checkpoints or data in the tracked `results/` folder.

The aggregate command writes `encoder-ablation.md` directly to Drive. The report
includes validation means and standard deviations, trainable-parameter counts,
paired bootstrap intervals for E3 minus E2/E1, and descriptive test metrics.
It marks differences significant only when the interval excludes zero and
repeats the prior smoke-run caveat.

## Run W3: intent head

After W1 checkpoints are on Drive, append these commands to the notebook's
`COMMANDS` list. This compares the W1 seed-42 checkpoints; the head's 42/43/44
seeds select independent few-shot subsets. Embeddings are cached on Drive, while
metrics and text-free predictions go under `results/intent/`.

```python
COMMANDS += [[
    "python", "scripts/intent_head.py",
    "--checkpoint", "/content/drive/MyDrive/MorpheX/artifacts/encoder-ablation/xlmr_seed42",
    "--tokenizer-variant", "xlmr",
    "--cache-dir", "/content/drive/MyDrive/MorpheX/artifacts/intent-embeddings",
], [
    "python", "scripts/intent_head.py",
    "--checkpoint", "/content/drive/MyDrive/MorpheX/artifacts/encoder-ablation/bpe_seed42",
    "--tokenizer-variant", "bpe",
    "--cache-dir", "/content/drive/MyDrive/MorpheX/artifacts/intent-embeddings",
], [
    "python", "scripts/intent_head.py",
    "--checkpoint", "/content/drive/MyDrive/MorpheX/artifacts/encoder-ablation/morphex_seed42",
    "--tokenizer-variant", "morphex",
    "--cache-dir", "/content/drive/MyDrive/MorpheX/artifacts/intent-embeddings",
], [
    "python", "scripts/aggregate_intent.py",
    "--results-dir", "results/intent",
    "--output", "/content/drive/MyDrive/MorpheX/intent-results.md",
]]
```

Each head run evaluates `test.parquet`, `test_noisy_realistic.parquet`, and
`test_noisy_heavy.parquet` only after selecting regularisation and fitting the
temperature on `val.parquet`. The aggregate uses 10,000 paired test-row
resamples by default; intervals containing zero are reported as inconclusive.
Copy the generated Drive report to `docs/intent-results.md` after the run. A
local synthetic smoke run is available with
`python scripts/intent_head.py --smoke`; it downloads no model.

## Import results locally

Download `results.zip`, then import it from the repository root:

```powershell
uv run --python .\.venv\Scripts\python.exe python scripts\import_colab_results.py .\results.zip
```

The importer validates archive paths and requires a `metrics.json` for each run.
It skips an already-finished run with the same configuration. If an existing
finished run has a different configuration hash, it refuses the import rather
than replacing that run. Existing `metrics.json` files without a comparable
configuration are also rejected.

## Run W4/W5: decoder transplant and tool calling

Before bundling, create `data/toolcall/` with the project generator if it is not
already present. The generator refuses to replace existing frozen test files.
The bundle includes the three evaluation splits, but training and validation
scripts open only `train.jsonl` and `validation.jsonl`; tests are read only by
the prediction and aggregation commands below.

The base model is Qwen2.5-0.5B-Instruct at pinned revision
`7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0). Run the 3-step CPU
smoke before the full Colab run:

```powershell
uv run --python .\.venv\Scripts\python.exe python scripts\smoke_decoder.py
```

Append these commands to the notebook `COMMANDS` cell. They use the same Stage-1
token budget and Stage-2 step count for every variant/seed; checkpoints go to
Drive. D3 skips Stage 1. D1 and D2 use the existing BPE-16K and MorpheX-16K
tokenizers. Stage 2 defaults to 4-bit NF4 with gradient checkpointing and
validation-only exact-match selection.

```python
DECODER_CHECKPOINTS = "/content/drive/MyDrive/MorpheX/artifacts/decoder"
TOOLCALL_CHECKPOINTS = "/content/drive/MyDrive/MorpheX/artifacts/toolcall"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKENIZER_FILES = {
    "d1": "artifacts/bpe_norm16k/tokenizer.json",
    "d2": "artifacts/morphex_norm16k/tokenizer.json",
}

for variant in ("d0", "d1", "d2"):
    for seed in (42, 43, 44):
        command = [
            "python", "scripts/transplant_decoder.py",
            "--variant", variant, "--seed", str(seed),
            "--model", BASE_MODEL, "--revision", BASE_REVISION,
            "--token-budget", "131072", "--max-length", "256",
            "--output-root", DECODER_CHECKPOINTS,
        ]
        if variant in TOKENIZER_FILES:
            command += ["--tokenizer-file", TOKENIZER_FILES[variant]]
        COMMANDS.append(command)

for variant in ("d0", "d1", "d2", "d3"):
    for seed in (42, 43, 44):
        checkpoint = (
            f"{DECODER_CHECKPOINTS}/{variant}_seed{seed}"
            if variant != "d3"
            else BASE_MODEL
        )
        COMMANDS.append([
            "python", "scripts/finetune_toolcall.py",
            "--variant", variant, "--seed", str(seed),
            "--model-checkpoint", checkpoint,
            "--model", BASE_MODEL, "--revision", BASE_REVISION,
            "--max-steps", "500", "--max-length", "512",
            "--gradient-accumulation-steps", "4",
            "--output-root", TOOLCALL_CHECKPOINTS,
        ])

for variant in ("d0", "d1", "d2", "d3"):
    for seed in (42, 43, 44):
        COMMANDS.append([
            "python", "scripts/generate_toolcall_preds.py",
            "--variant", variant,
            "--adapter-dir", f"{TOOLCALL_CHECKPOINTS}/{variant}_seed{seed}",
        ])

COMMANDS += [[
    "python", "scripts/generate_toolcall_preds.py",
    "--reference-only",
    "--reference-model", "Qwen/Qwen2.5-1.5B-Instruct",
    "--reference-revision", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
], [
    "python", "scripts/aggregate_toolcall.py",
    "--results-dir", "results/toolcall",
    "--output", "/content/drive/MyDrive/MorpheX/toolcall-results.md",
]]
```

The larger prompted reference is Qwen2.5-1.5B-Instruct at pinned revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache-2.0); it is not fine-tuned.
`generate_toolcall_preds.py` records prompt/generated token counts and latency
separately from text-free `{"id","output"}` prediction JSONL. The aggregator
reports BPC, validation and test metrics, false-call rate, inference cost, and
10,000-example paired bootstrap intervals for D2-D1 and D2-D0. Intervals that
include zero are inconclusive. Copy the completed report from Drive to
`docs/toolcall-results.md`.
