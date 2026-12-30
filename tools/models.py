"""Check or download the pinned MAGI-2 W3A8 files. Default mode is offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


MANIFEST = Path(__file__).with_name("models.json")
WEIGHTS = "diffusion_models/magi2_w3a8"
SMALL_LIMIT = 1_000_000_000


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(name):
    p = Path(name)
    if not name or p.drive or p.root or ".." in p.parts:
        raise ValueError(f"Unsafe relative filename in model manifest: {name}")
    return p


def locate(root, folder):
    default = root / relative(folder)
    if folder == WEIGHTS:
        alternate = root / "magi2" / "magi2_w3a8"
        if alternate.is_dir():
            if default.is_dir() and not default.samefile(alternate):
                raise ValueError(f"Two model directories found. Keep only one active: {default} and {alternate}")
            return alternate
    return default


def inspect(path, spec, full):
    if not path.exists():
        return "missing"
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return "wrong size or file type"
    if full or spec["bytes"] < SMALL_LIMIT:
        if sha256(path) != spec["sha256"]:
            return "SHA-256 mismatch"
    return "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "download"], nargs="?", default="check")
    parser.add_argument("--models", type=Path, required=True, help="ComfyUI models directory")
    parser.add_argument("--full", action="store_true", help="Also hash existing files of 1 GB or larger")
    parser.add_argument("--only", choices=["weights", "companions"], help="Limit the file set")
    args = parser.parse_args()
    root = args.models.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Select an existing ComfyUI models directory: {root}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pending, invalid, count = [], [], 0
    for pack in manifest:
        primary = pack["folder"] == WEIGHTS
        if args.only and (args.only == "weights") != primary:
            continue
        folder = locate(root, pack["folder"])
        print(f"{pack['repo']} -> {folder}", flush=True)
        for spec in pack["files"]:
            path = folder / relative(spec["path"])
            # The node also accepts audio statistics in the parent directory.
            if spec["path"] == "audio_latent_stats.safetensors" and not path.exists():
                for alt in (folder.resolve(), folder.resolve().parent, root / "diffusion_models",
                            root / "magi2", root / "vae"):
                    if (alt / path.name).is_file():
                        path = alt / path.name
                        break
            count += 1
            if args.full and path.is_file() and spec["bytes"] >= SMALL_LIMIT:
                print(f"  Checking SHA-256: {path.name}", flush=True)
            result = inspect(path, spec, args.full)
            if result == "missing":
                pending.append((pack, folder, spec))
            elif result != "ok":
                invalid.append((path, result))

    for path, reason in invalid:
        print(f"ERROR: {path} ({reason})", file=sys.stderr)
    total = sum(item[2]["bytes"] for item in pending)
    print(f"Checked {count} files. Missing {len(pending)} ({total / 1e9:.3f} GB). Invalid {len(invalid)}.")
    if invalid:
        print("No files changed. Inspect or move incorrect files before retrying.", file=sys.stderr)
        return 1
    if pending and args.action == "check":
        for _, folder, spec in pending:
            print(f"Missing: {folder / spec['path']}")
        return 1
    if pending:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            parser.error("Download requires huggingface_hub in this Python environment.")
        for i, (pack, folder, spec) in enumerate(pending, 1):
            target = folder / relative(spec["path"])
            print(f"[{i}/{len(pending)}] {target}", flush=True)
            if not target.exists():
                hf_hub_download(repo_id=pack["repo"], filename=spec["path"],
                                revision=pack["revision"], local_dir=str(folder))
            result = inspect(target, spec, True)
            if result != "ok":
                raise ValueError(f"{target}: {result}. Inspect the file before retrying.")
    print("OK. SHA-256 verified for all new files and " +
          ("all existing files." if args.full else "existing files under 1 GB. Larger existing files checked by size."))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
