import json
import zipfile

import pytest
import torch

from scripts.adapt_xlmr import run_config_hash, save_training_state
from scripts.import_colab_results import import_results
from scripts.make_colab_bundle import build_bundle, verify_bundle


def _bundle_inputs(root):
    files = (
        "artifacts/bpe_norm16k/tokenizer.json",
        "artifacts/morphex_norm16k/tokenizer.json",
        "data/frozen/tokenizer_dev_train_only.parquet",
        "data/frozen/corpus_val.parquet",
        "data/frozen/semantics/train.parquet",
        "data/retail/train.parquet",
        "data/toolcall/train.jsonl",
    )
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())


def _write_results_zip(path, config, prediction=b"prediction"):
    metrics = json.dumps({"config": config}).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("results/run-a/metrics.json", metrics)
        archive.writestr("results/run-a/predictions.jsonl", prediction)


def test_colab_bundle_dry_run_and_verified_extraction(tmp_path):
    _bundle_inputs(tmp_path)
    manifest = build_bundle(tmp_path, tmp_path / "bundle.zip", dry_run=True)

    assert "data/frozen/semantics/train.parquet" in manifest["files"]
    assert "data/retail/train.parquet" in manifest["files"]
    assert "data/frozen/corpus_val.parquet" in manifest["files"]
    assert "data/toolcall/train.jsonl" in manifest["files"]
    assert "data/frozen/corpus_test.parquet" not in manifest["files"]
    assert not (tmp_path / "bundle.zip").exists()

    bundle_path = tmp_path / "bundle.zip"
    build_bundle(tmp_path, bundle_path)
    extracted = tmp_path / "extracted"
    verified = verify_bundle(bundle_path, extracted)
    assert verified == {key: value for key, value in manifest.items()}
    assert (extracted / "data/frozen/semantics/train.parquet").read_bytes() == (
        b"data/frozen/semantics/train.parquet"
    )


def test_bundle_verification_rejects_modified_payload(tmp_path):
    _bundle_inputs(tmp_path)
    bundle_path = tmp_path / "bundle.zip"
    build_bundle(tmp_path, bundle_path)
    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(bundle_path) as source, zipfile.ZipFile(damaged, "w") as target:
        for info in source.infolist():
            contents = source.read(info.filename)
            if info.filename == "data/retail/train.parquet":
                contents += b"modified"
            target.writestr(info, contents)

    with pytest.raises(ValueError, match="size mismatch|sha256 mismatch"):
        verify_bundle(damaged)


def test_result_import_skips_same_config_and_refuses_different_config(tmp_path):
    archive = tmp_path / "results.zip"
    output = tmp_path / "results"
    _write_results_zip(archive, {"seed": 42})

    imported = import_results(archive, output)
    assert imported["imported_runs"] == ["run-a"]
    assert (output / "run-a/predictions.jsonl").read_bytes() == b"prediction"

    repeated = import_results(archive, output)
    assert repeated["skipped_identical_runs"] == ["run-a"]

    _write_results_zip(archive, {"seed": 43}, prediction=b"must-not-replace")
    with pytest.raises(ValueError, match="refusing to overwrite finished run"):
        import_results(archive, output)
    assert (output / "run-a/predictions.jsonl").read_bytes() == b"prediction"


def test_training_checkpoint_is_atomic_and_config_hash_is_stable(tmp_path):
    checkpoint = tmp_path / "training_state.pt"
    config = {"seed": 42, "steps": 10}
    save_training_state(checkpoint, {"config_hash": run_config_hash(config), "step": 5})

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state == {"config_hash": run_config_hash(config), "step": 5}
    assert run_config_hash(config) == run_config_hash({"steps": 10, "seed": 42})
    assert not list(tmp_path.glob("training-state-*.tmp"))
