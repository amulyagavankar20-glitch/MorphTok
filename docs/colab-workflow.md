# Reusable Google Colab workflow

All model training and fine-tuning runs on Google Colab. The local machine is for
data preparation, tests, and bundle creation. The bundle contains only the two
16K tokenizer JSON files, the frozen tokenizer-development sample, the frozen
semantic pairs, and the prepared retail data. It excludes the large corpus,
checkpoints, and noise model.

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

The optional chat-model QLoRA trainer and guide were removed during repository
cleanup.
