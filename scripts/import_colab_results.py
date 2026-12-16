"""Safely import finished Colab runs without replacing results from other configs."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


MAX_ARCHIVE_BYTES = 500 * 1024 * 1024


def _safe_member(name):
    if "\\" in name:
        raise ValueError(f"invalid results path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"invalid results path: {name!r}")
    if ":" in path.parts[0]:
        raise ValueError(f"invalid results path: {name!r}")
    if path.parts[0] == "results":
        path = PurePosixPath(*path.parts[1:])
        if not path.parts:
            raise ValueError(f"invalid results path: {name!r}")
    return path


def _config_hash(metrics_path):
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    explicit = metrics.get("config_hash")
    if isinstance(explicit, str) and explicit:
        return explicit

    config = metrics.get("config")
    if not isinstance(config, dict):
        raise ValueError(
            f"{metrics_path} has no config object or explicit config_hash"
        )
    identity = {
        "config": config,
        "base_model": metrics.get("base_model"),
        "variant": metrics.get("variant"),
        "tokenizer_sha256": metrics.get("tokenizer_sha256"),
        "training_data_sha256": metrics.get("training_data_sha256"),
        "tokenizer_training_data_sha256": metrics.get("tokenizer_training_data_sha256"),
        "semantics": metrics.get("semantics"),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def import_results(archive_path, output_dir):
    archive_path = Path(archive_path)
    output_dir = Path(output_dir).resolve()
    if archive_path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"results archive exceeds {MAX_ARCHIVE_BYTES:,} bytes")
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="colab-results-") as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            normalized = {}
            for info in infos:
                if info.is_dir():
                    continue
                relative = _safe_member(info.filename)
                if relative in normalized:
                    raise ValueError(f"duplicate results path: {relative}")
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"refusing results symlink: {info.filename}")
                normalized[relative] = info
            if not normalized:
                raise ValueError("results archive contains no files")

            for relative, info in normalized.items():
                target = staging.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(info))

        metrics_files = sorted(staging.rglob("metrics.json"))
        if not metrics_files:
            raise ValueError("results archive has no metrics.json run files")

        run_roots = [path.parent for path in metrics_files]
        run_hashes = {root: _config_hash(root / "metrics.json") for root in run_roots}
        assignments = {root: [] for root in run_roots}
        for path in staging.rglob("*"):
            if not path.is_file():
                continue
            owners = [root for root in run_roots if path == root or root in path.parents]
            if not owners:
                raise ValueError(f"results file is not inside a run directory: {path}")
            assignments[max(owners, key=lambda root: len(root.parts))].append(path)

        skipped = set()
        for root, imported_hash in run_hashes.items():
            relative_root = root.relative_to(staging)
            existing_metrics = output_dir / relative_root / "metrics.json"
            if existing_metrics.exists():
                existing_hash = _config_hash(existing_metrics)
                if existing_hash != imported_hash:
                    raise ValueError(
                        f"refusing to overwrite finished run {relative_root}: "
                        f"config hash differs ({existing_hash} != {imported_hash})"
                    )
                skipped.add(root)

        imported = []
        for root, files in assignments.items():
            relative_root = root.relative_to(staging)
            if root in skipped:
                continue
            for source in files:
                relative = source.relative_to(staging)
                target = output_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            imported.append(relative_root.as_posix() or ".")

    return {
        "imported_runs": sorted(imported),
        "skipped_identical_runs": sorted(root.relative_to(staging).as_posix() for root in skipped),
        "output_dir": str(output_dir),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="downloaded results.zip")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        result = import_results(args.archive, args.out)
    except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
