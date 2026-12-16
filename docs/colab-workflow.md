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

Set `COMMANDS` in its one command-list cell. Use a distinct run output directory
for each configuration and put large checkpoints under Drive, for example:

```python
COMMANDS = [[
    "python", "scripts/adapt_xlmr.py",
    "--variant", "morphex",
    "--objective", "contrastive",
    "--max-steps", "500",
    "--batch-size", "32",
    "--learning-rate", "2e-5",
    "--contrastive-temperature", "0.05",
    "--seed", "42",
    "--output-dir",
    "/content/drive/MyDrive/MorpheX/artifacts/encoder/morphex_contrastive_seed42",
]]
```

When all configured commands succeed, the final cell zips `results/` to
`MyDrive/MorpheX/results.zip`. Keep result metrics and predictions small; saved
predictions must contain row index, gold label, predicted label, and confidence,
not source text. Do not put checkpoints or data in the tracked `results/` folder.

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
