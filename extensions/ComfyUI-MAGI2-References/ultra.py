"""Ultra mode for Atomic W3A8, adapted from the local magi2-refiner-bridge.
The optional Alisson MAGI-2 backend is private to this extension.
"""
import time
from pathlib import Path

import folder_paths

MODEL = ("diffusion_models", "magi2_refiner/magi2_refiner_int8_convrot.safetensors", 7010257912)
LORA = ("loras", "magi2_refiner_distill_1step_lora.safetensors", 1175492664)
SIZE = "Trained size (about 2.1x)"


def target_size(w, h):
    # The refiner works in 16-pixel blocks. Decode one 1088 side and
    # crop its four-pixel margins in finish(). Preserve custom formats.
    if abs(max(w, h) / min(w, h) - 16 / 9) <= 0.03 * (16 / 9):
        return (1920, 1088) if w > h else (1088, 1920)
    from ._alisson.backend import refiner
    return refiner.resolve_size(w, h, SIZE)


def locate(kind, name, size):
    paths = [Path(root) / name for root in folder_paths.get_folder_paths(kind)]
    for p in paths:
        if p.is_file() and p.stat().st_size == size:
            return str(p)
    raise FileNotFoundError(f"Ultra needs the complete models/{kind}/{name} ({size:,} bytes). "
                            "Finish the download or choose Quality or Fast.")


def prepare(atomic, conditioning):
    # Check everything before spending several minutes generating the base clip.
    locate(*MODEL)
    locate(*LORA)
    from ._alisson.backend import paths, pipeline, refiner
    encoder = Path(atomic.asset("text_encoder", "auto"))
    if not encoder.is_file() or encoder.suffix.lower() != ".safetensors":
        raise ValueError("Ultra requires the Qwen3.5-27B W4A8 text encoder.")
    paths.find_tokenizer_dir(encoder, paths.find_magi2_code_dir())
    prompts = tuple(conditioning.get("prompts") or [conditioning.get("prompt")])
    if any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Enter a prompt for Ultra, including when using references.")
    return prompts


def refine(atomic, samples, bar):
    import comfy.model_management as mm
    from ._alisson.backend import paths, pipeline, refiner as stage
    prompts, seed, _ = samples["magi2_ultra"]
    w, h = samples["width"], samples["height"]
    clips = samples.get("video_lats") or [samples["video_lat"]]
    if samples["fps"] != 12.5 or "magi2_target_frames" in samples:
        raise ValueError("Ultra requires unprocessed 12.5 fps MAGI-2 samples.")
    if len(prompts) not in (1, len(clips)):
        raise ValueError("The prompt count does not match the video batch.")
    for clip in clips:
        if clip.ndim != 4 or clip.shape[0] != 48 or tuple(clip.shape[-2:]) != (h // 16, w // 16):
            raise ValueError("Expected Atomic video latents shaped [48, time, height/16, width/16].")
    device = mm.get_torch_device()
    width, height = target_size(w, h)
    print(f"[MAGI2 Ultra] {w}x{h} @ 12.5 -> {width}x{height} @ 25 fps, seed {seed}", flush=True)
    bar.update_absolute(1)
    start = time.perf_counter()
    texts = pipeline.encode_plain(Path(atomic.asset("text_encoder", "auto")), list(prompts),
                                  paths.find_magi2_code_dir())
    mm.throw_exception_if_processing_interrupted()
    encoded = time.perf_counter()
    weights = stage.load(locate(*MODEL), locate(*LORA), device)
    try:
        loaded = time.perf_counter()
        completed = 0
        def progress(done, total):
            nonlocal completed
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(min(994, int(994 * (completed + done / total) / len(clips))))
            if done == total:
                completed += 1
        result = stage.refine(dict(samples), texts, weights, width, height, seed, device=device,
                              noise=220, progress=progress, say=lambda s: print(s, flush=True),
                              steps=1, guidance=1.0, shift=5.0)
        print(f"[MAGI2 Ultra] text {encoded-start:.1f}s, load {loaded-encoded:.1f}s, "
              f"refine {time.perf_counter()-loaded:.1f}s", flush=True)
    finally:
        del weights
        mm.soft_empty_cache()
    return result


def finish(images, tracks, fps, target):
    if fps != 25.0 or len(images) != len(tracks) or not images:
        raise ValueError("Expected matching 25 fps video and audio batches from the refiner.")
    for i, (frames, track) in enumerate(zip(images, tracks)):
        needed = round(target * track["sample_rate"] / fps)
        if len(frames) - target not in (0, 4) or track["waveform"].shape[-1] < needed:
            raise ValueError("Ultra received mismatched frame or audio lengths.")
        # Match native 25 fps duration. Center-crop only the 1088p alignment margin.
        frames = frames[:target]
        if frames.shape[1:3] == (1088, 1920):
            frames = frames[:, 4:-4]
        elif frames.shape[1:3] == (1920, 1088):
            frames = frames[:, :, 4:-4]
        images[i] = frames.contiguous()
        tracks[i] = dict(track, waveform=track["waveform"][..., :needed].contiguous())
    return images, tracks, fps


def decode_ultra(atomic, samples, decoders):
    import torch
    from comfy.utils import ProgressBar
    bar = ProgressBar(1000)
    with torch.inference_mode():
        result = refine(atomic, samples, bar)
        bar.update_absolute(1000)
        # A zero tile size in the base workflow means full decode. Limit Ultra separately.
        tile = min(512, decoders.get("tile_size") or 512)
        images, audio, fps = atomic.AtomicMagi2Decode().decode(result, **dict(decoders, tile_size=tile))
        return finish(images, audio, fps, samples["magi2_ultra"][2])
