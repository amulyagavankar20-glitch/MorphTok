"""Build and verify the small, data-only bundle used by the Colab notebook."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


MANIFEST_NAME = "bundle-manifest.json"
MAX_BUNDLE_BYTES = 500 * 1024 * 1024
REQUIRED_FILES = (
    Path("artifacts/bpe_norm16k/tokenizer.json"),
    Path("artifacts/morphex_norm16k/tokenizer.json"),
    Path("data/frozen/tokenizer_dev_train_only.parquet"),
    Path("data/frozen/corpus_val.parquet"),
)
REQUIRED_DIRECTORIES = (
    Path("data/frozen/semantics"),
    Path("data/retail"),
    Path("data/toolcall"),
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files(root):
    root = Path(root).resolve()
    files = set()
    for relative in REQUIRED_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"required bundle input is missing: {relative}")
        files.add(relative)

    for relative in REQUIRED_DIRECTORIES:
        directory = root / relative
        if not directory.is_dir():
            raise FileNotFoundError(f"required bundle directory is missing: {relative}")
        nested_files = [path for path in directory.rglob("*") if path.is_file()]
        if not nested_files:
            raise ValueError(f"required bundle directory is empty: {relative}")
        for path in nested_files:
            if path.is_symlink():
                raise ValueError(f"refusing to bundle symlink: {path}")
            files.add(path.relative_to(root))

    return sorted(files, key=lambda path: path.as_posix())


def make_manifest(root, files):
    root = Path(root).resolve()
    entries = {}
    for relative in files:
        path = root / relative
        if path.is_symlink():
            raise ValueError(f"refusing to bundle symlink: {relative}")
        entries[relative.as_posix()] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {"format_version": 1, "files": entries}


def build_bundle(root, output, dry_run=False):
    root = Path(root).resolve()
    files = collect_files(root)
    manifest = make_manifest(root, files)
    if dry_run:
        return manifest

    output = Path(output).resolve()
    if any((root / relative).resolve() == output for relative in files):
        raise ValueError("bundle output path cannot replace a bundle input")
    output.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="colab-bundle-", suffix=".zip", dir=output.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(
            temporary_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for relative in files:
                archive.write(root / relative, relative.as_posix())
            archive.writestr(
                MANIFEST_NAME,
                json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
            )
        size = temporary_path.stat().st_size
        if size > MAX_BUNDLE_BYTES:
            raise ValueError(
                f"bundle is {size:,} bytes; limit is {MAX_BUNDLE_BYTES:,} bytes"
            )
        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return {**manifest, "bundle_size_bytes": size, "output": str(output)}


def _safe_member(name):
    if "\\" in name:
        raise ValueError(f"invalid bundle member path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError(f"invalid bundle member path: {name!r}")
    if ":" in path.parts[0]:
        raise ValueError(f"invalid bundle member path: {name!r}")
    if path.parts[0] == "results":
        raise ValueError(f"unexpected results path in data bundle: {name!r}")
    return path


def verify_bundle(bundle_path, extract_to=None):
    bundle_path = Path(bundle_path)
    with zipfile.ZipFile(bundle_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("bundle contains duplicate member paths")
        if MANIFEST_NAME not in names:
            raise ValueError(f"bundle is missing {MANIFEST_NAME}")
        manifest = json.loads(archive.read(MANIFEST_NAME))
        if manifest.get("format_version") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("unsupported or malformed bundle manifest")

        payload = {}
        for info in infos:
            if info.filename == MANIFEST_NAME:
                continue
            relative = _safe_member(info.filename)
            if info.is_dir():
                raise ValueError(f"unexpected directory entry in bundle: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"refusing bundle symlink: {info.filename}")
            payload[relative.as_posix()] = archive.read(info)

        expected = manifest["files"]
        if set(payload) != set(expected):
            raise ValueError("bundle files do not match the manifest")
        for name, content in payload.items():
            metadata = expected[name]
            if len(content) != metadata.get("size_bytes"):
                raise ValueError(f"bundle size mismatch: {name}")
            digest = hashlib.sha256(content).hexdigest()
            if digest != metadata.get("sha256"):
                raise ValueError(f"bundle sha256 mismatch: {name}")

        if extract_to is not None:
            destination = Path(extract_to).resolve()
            destination.mkdir(parents=True, exist_ok=True)
            for name, content in payload.items():
                relative = _safe_member(name)
                target = (destination / Path(*relative.parts)).resolve()
                if os.path.commonpath((destination, target)) != str(destination):
                    raise ValueError(f"bundle member escapes extraction directory: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("artifacts/colab_bundle.zip"))
    parser.add_argument("--dry-run", action="store_true",
                        help="validate inputs and print the manifest without writing a zip")
    parser.add_argument("--verify", type=Path,
                        help="verify an existing bundle instead of creating one")
    parser.add_argument("--extract-to", type=Path,
                        help="extract verified bundle contents under this directory")
    args = parser.parse_args()

    try:
        if args.verify:
            result = verify_bundle(args.verify, args.extract_to)
        else:
            if args.extract_to:
                parser.error("--extract-to requires --verify")
            result = build_bundle(args.root, args.output, args.dry_run)
    except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
