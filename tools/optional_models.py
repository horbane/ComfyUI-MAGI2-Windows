"""Check or install optional MAGI-2 assets. The default check is offline."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile

# Each tuple is (repository, revision, remote file, local path, bytes, SHA-256).
REFINER = ("Alissonerdx/MAGI-2-ComfyUI", "fe39e0a6d0e597fe7bbad452e1021af36359c092")
ASSETS = {
    "fast": [
        ("Comfy-Org/Frame-Interpolation", "aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc",
         "frame_interpolation/film_net_fp16.safetensors", "frame_interpolation/film_net_fp16.safetensors",
         68882302, "f226e51375dc839d4b40e5c3d63da560dd1ea1c962364ec78f5adf2d05db05c0"),
    ],
    "ultra": [
        (*REFINER, "magi2_refiner/magi2_refiner_int8_convrot.safetensors",
         "diffusion_models/magi2_refiner/magi2_refiner_int8_convrot.safetensors",
         7010257912, "e215a61656fee506b52c2ab89ced424d2d208f49ffb8c102f04ae177f3c0aa8d"),
        (*REFINER, "loras/magi2_refiner_distill_1step_lora.safetensors",
         "loras/magi2_refiner_distill_1step_lora.safetensors",
         1175492664, "4357ab97e3a4414114607572671a3df679619ba685ee05b9c33f06b32f768650"),
    ],
    "ludicrous": [
        ("RadixArk/MAGI-2-Ludicrous-Preview", "e6bf9c5cf0d2f4b5fa2aa37c74950c1c997d03e2",
         "magi2_ludicrous_preview_lora_bf16.safetensors", "loras/magi2_ludicrous_atomic.safetensors",
         1226907976, "b51401505aa5dc5c89f389bfdc57cb54393c187045197b5d5f889e5c7ef4e9c3"),
    ],
}
CONVERTED = (1226903080, "a540c404b79976076162c2efbadc95cff341ce4ac299d96e12531e37417f5176")


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path}. Expected {size:,} bytes.")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Existing files are never replaced.")


def convert(source, output):
    """Adapt only the verified RadixArk preview header to Atomic's LoRA layout."""
    verify(source, *ASSETS["ludicrous"][0][-2:])
    with source.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        metadata = header.pop("__metadata__")
        converted = {}
        for name, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            # Keep the three modality-specific matrices. Ordinary linears need 2D weights.
            if spec["shape"][0] == 1:
                spec["shape"] = spec["shape"][1:]
            converted[name.removesuffix(".weight")] = spec
        converted["__metadata__"] = metadata
        blob = json.dumps(converted, separators=(",", ":")).encode("utf8")
        blob += b" " * (-len(blob) % 8)
        with output.open("xb") as out:
            out.write(struct.pack("<Q", len(blob)))
            out.write(blob)
            shutil.copyfileobj(f, out, 8 << 20)
    verify(output, *CONVERTED)


def install(root, feature, entry, local_source):
    repo, rev, remote, relative, size, digest = entry
    dest = root / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination volume. Interrupted files never appear as loadable models.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".magi2-") as staging:
        folder = Path(staging)
        if local_source and feature == "ludicrous":
            file = local_source
        else:
            from huggingface_hub import hf_hub_download
            file = Path(hf_hub_download(repo_id=repo, revision=rev, filename=remote, local_dir=str(folder)))
        if feature == "ludicrous":
            converted = folder / "converted.tmp"
            convert(file, converted)
            file = converted
        else:
            verify(file, size, digest)
        if dest.exists():
            raise FileExistsError(dest)
        file.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "download"])
    parser.add_argument("features", nargs="+", choices=list(ASSETS))
    parser.add_argument("--models", type=Path, required=True, help="ComfyUI models directory")
    parser.add_argument("--lora-source", type=Path, help="Use an already downloaded RadixArk preview")
    args = parser.parse_args()
    if not args.models.is_dir():
        parser.error(f"Missing models directory: {args.models}")
    if args.lora_source and ("ludicrous" not in args.features or args.action != "download"):
        parser.error("--lora-source requires download ludicrous")
    missing = []
    for feature in dict.fromkeys(args.features):
        for entry in ASSETS[feature]:
            dest = args.models / entry[3]
            if dest.exists():
                verify(dest, *(CONVERTED if feature == "ludicrous" else entry[-2:]))
                print(f"Verified {dest}")
            else:
                missing.append((feature, entry))
                print(f"Missing {dest}")
    if args.action == "check":
        return int(bool(missing))
    for feature, entry in missing:
        install(args.models, feature, entry, args.lora_source)
        print(f"Installed and verified {args.models / entry[3]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ImportError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
