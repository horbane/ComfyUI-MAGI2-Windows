"""MAGI-2 inputs and sampler presets for the patched Atomic Triton backend."""
import hashlib
import importlib
import json
import math
from pathlib import Path
import re

import folder_paths
import nodes

WEB_DIRECTORY = "./web"
WAN = "Wan2.2_VAE.pth"
UNIPC = "UniPC2 BH2 LogSNR (8 steps)"


def atomic():
    # Resolve through the registered class, independent of custom_nodes import order.
    cls = nodes.NODE_CLASS_MAPPINGS.get("AtomicMagi2Encode")
    if cls is None:
        raise RuntimeError("Install ComfyUI-MAGI2-Atomic and restart ComfyUI.")
    return importlib.import_module(cls.__module__)


SLOTS = tuple(f"ref_{i}" for i in range(1, 13))
LIMITS = {"image": 8, "video": 2, "audio": 2}
FORMATS = {
    "image": {".png", ".jpg", ".jpeg", ".webp"},
    "video": {".mp4", ".mov", ".webm", ".mkv"},
    "audio": {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"},
}


def reference_groups(files):
    root = Path(folder_paths.get_input_directory()).resolve()
    muted = {i.strip() for i in files.get("mute_videos", "").split(",") if i.strip()}
    counts = dict.fromkeys(LIMITS, 0)
    groups = []
    for index, slot in enumerate(SLOTS, 1):
        value = files.get(slot, "")
        if not value:
            continue
        if index != len(groups) + 1:
            raise ValueError("Fill reference slots in order starting at ref_1.")
        relative = Path(value)
        path = (root / relative).resolve()
        if relative.anchor or ":" in value or not path.is_relative_to(root):
            raise ValueError(f"{slot} must be a relative file in ComfyUI input.")
        if not path.is_file():
            raise ValueError(f"{slot} is missing. Select the file again.")
        kind = next((k for k, exts in FORMATS.items() if path.suffix.lower() in exts), None)
        if not kind:
            raise ValueError(f"Unsupported file type for {slot}. Use an image, video or audio file.")
        counts[kind] += 1
        if counts[kind] > LIMITS[kind]:
            raise ValueError(f"Too many {kind} references. The limit is {LIMITS[kind]}.")
        group = {kind + "_path": str(path)}
        if kind == "video" and str(index) not in muted:
            group["audio_path"] = str(path)
        groups.append(group)
    return groups


def wan_path():
    path = folder_paths.get_full_path("vae", WAN)
    if not path:
        raise ValueError(f"Image and video references need models/vae/{WAN}.")
    return Path(path)


def fit_frames(media, frames, budget):
    """Bound the Wan latent grid. Keep all frames, aspect ratio and timing."""
    import numpy as np
    from PIL import Image
    length, height, width, _ = frames.shape
    temporal = 1 + (length - 1) // 4
    cells = max(1, budget // temporal)
    if width % 16 == height % 16 == 0 and width * height <= cells * 256:
        return frames
    size = media.area_resize(width, height, cells * 256)
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))
                     for frame in frames])


def encode_media(a, pipeline, media, groups, vae, ear, stats):
    """Keep the visual reference context near 10k tokens on the 16 GB preset."""
    import torch
    images, videos, audios, parents = media.split_groups(groups)
    result = dict(ref_images=[], ref_videos=[], ref_audios=[], audio_parents=parents, groups=groups)
    device = pipeline.get_device()
    pipeline.free_memory(device, unload_models=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if images or videos:
        sampling = importlib.import_module(".backend.native.sampling", a.__package__)
        wan = importlib.import_module(".backend.native.vae2_2", a.__package__)
        unit = 10240 // (len(images) + 3 * len(videos))
        encoder = wan.get_vae2_2(str(vae), device, weight_dtype=torch.float32)
        try:
            for key, paths, prepare, budget in (
                ("ref_images", images, media.prepare_reference_image, unit),
                ("ref_videos", videos, media.prepare_reference_video, 3 * unit),
            ):
                for path in paths:
                    pipeline.check_interrupted()
                    frames = fit_frames(media, prepare(path), budget)
                    tensor = sampling._vae_input(frames, device)
                    result[key].append(encoder.encode(tensor)[0].detach().cpu())
                    del frames, tensor
        finally:
            del encoder
            pipeline.free_memory(device, unload_models=False)
    if audios:
        audio = importlib.import_module(".backend.native.ear_vae", a.__package__)
        directory = ear.parent.parent if ear.is_file() else ear
        encoder = audio.AudioVAE(str(directory), str(stats), device=device)
        try:
            for path, parent in zip(audios, parents):
                pipeline.check_interrupted()
                samples = media.load_reference_audio(path, own_track=parent >= 0)
                result["ref_audios"].append(encoder.encode(torch.from_numpy(samples)).detach().cpu())
        finally:
            del encoder
            pipeline.free_memory(device, unload_models=False)
    return result


class AppEncode:
    CATEGORY = "Atomic/MAGI-2"
    FUNCTION = "encode"
    RETURN_TYPES = ("ATOMIC_MAGI_COND",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(cls):
        optional = {k: ("STRING", {"default": "", "dynamicPrompts": False}) for k in SLOTS}
        optional["mute_videos"] = ("STRING", {"default": "", "dynamicPrompts": False,
            "tooltip": "Comma-separated ref numbers of videos whose audio should be ignored."})
        return {"required": {
            "prompts": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
            "use_references": ("BOOLEAN", {"default": False, "label_on": "On", "label_off": "Off"}),
        }, "optional": optional}

    @classmethod
    def IS_CHANGED(cls, use_references=False, **files):
        if not use_references:
            return False
        try:
            digest = hashlib.sha256()
            for group in reference_groups(files):
                digest.update(json.dumps(group).encode())
                with Path(next(iter(group.values()))).open("rb") as f:
                    digest.update(hashlib.file_digest(f, "sha256").digest())
            return digest.hexdigest()
        except (ValueError, OSError):
            return float("nan")

    def encode(self, prompts, use_references=False, **files):
        a = atomic()
        if not use_references:
            return a.AtomicMagi2Encode().encode("auto", prompts, False)
        groups = reference_groups(files)
        if not groups:
            raise ValueError("Add a reference or turn off References for prompt only.")
        pipeline = importlib.import_module(".backend.pipeline", a.__package__)
        media = importlib.import_module(".backend.native.references", a.__package__)
        groups = media.parse_groups(groups)
        images, videos, audios, parents = media.split_groups(groups)
        for index, group in enumerate(groups, 1):
            if "video_path" in group:
                media.video_size(group["video_path"])
            elif "audio_path" in group and not media.video_has_audio(group["audio_path"]):
                raise ValueError(f"ref_{index} has no readable audio. Try a WAV file.")
        counts = {"ref": len(groups), "figure": len(images), "video": len(videos), "audio": parents.count(-1)}
        batch = pipeline.parse_prompt_batch(prompts, separator="---")
        if len(batch) != 1:
            raise ValueError("Use one prompt with references. Remove any --- separator lines.")
        prompt = pipeline.normalize_r2v_tags(batch[0])
        for kind, tag in re.findall(r"\b(ref|figure|video|audio)_(\d+)\b", prompt, flags=re.I):
            if not 1 <= int(tag) <= counts[kind.lower()]:
                raise ValueError(f"No reference for {kind}_{tag}. Check the prompt and reference order.")
        code = a.paths.find_magi2_code_dir()
        vae = wan_path() if images or videos else None
        ear = a.asset("audio_decoder", "ear_vae") if audios else None
        stats = pipeline.find_audio_stats(a.asset("model", "magi2_w3a8"), code) if audios else None
        cond = pipeline.encode_text(a.asset("text_encoder", "auto"), prompt, code,
                                    reference_groups=groups)
        cond["ref_latents"] = encode_media(a, pipeline, media, groups, vae, ear, stats)
        print(f"[MAGI2 App] Encoded {len(images)} image(s), {len(videos)} video(s), "
              f"{len(audios)} audio track(s) including {parents.count(-1)} standalone.")
        return (cond,)


class AppSampler:
    CATEGORY = "Atomic/MAGI-2"
    FUNCTION = "sample"
    RETURN_TYPES = ("ATOMIC_MAGI_LATENTS", "STRING")
    RETURN_NAMES = ("samples", "report_json")

    @classmethod
    def INPUT_TYPES(cls):
        inputs = atomic().AtomicMagi2Sampler.INPUT_TYPES()
        engines = inputs["required"]["engine"][0]
        inputs["required"]["engine"] = (engines, {"default": "Triton"})
        inputs["required"]["steps"][1]["tooltip"] = "Euler steps only. UniPC2 always uses eight steps."
        inputs.setdefault("optional", {})["sampling"] = ([UNIPC, "Euler"], {
            "default": UNIPC,
            "tooltip": "Euler uses the workflow step count. UniPC2 uses 8 evaluations with paired video and audio schedules."
        })
        return inputs

    def sample(self, conditioning, sampling=UNIPC, **settings):
        a = atomic()
        refs = conditioning.get("ref_latents")
        triton_q3 = settings.get("engine") == "Triton" and settings.get("model") == "magi2_w3a8"
        if sampling not in ("Euler", UNIPC):
            raise ValueError(f"Unknown MAGI-2 sampler: {sampling}")
        unipc = sampling == UNIPC
        if unipc:
            if not triton_q3:
                raise ValueError("UniPC2 requires magi2_w3a8 and the Triton engine in this app.")
            settings["steps"] = 8
        if refs is None and not unipc:
            return a.AtomicMagi2Sampler().sample(conditioning, **settings)
        if not triton_q3:
            raise ValueError("For references use magi2_w3a8 with the Triton engine.")
        return sample_triton(a, conditioning, refs, **settings,
                             sampler_name="unipc2_bh2_logsnr" if unipc else "euler")


def sample_triton(a, conditioning, refs, model, engine, width, height, fps, seconds, steps,
                  seed, ram_cache_gib, vram_cache_gib, lora, strength, pinned_cache_gib=0,
                  sampler_name="euler"):
    """Run W3A8 with optional references, paired UniPC2 and bounded caches."""
    import torch
    from comfy.utils import ProgressBar
    pipeline = importlib.import_module(".backend.pipeline", a.__package__)
    if sampler_name == "unipc2_bh2_logsnr" and not getattr(pipeline, "SUPPORTS_PAIRED_UNIPC2", False):
        raise RuntimeError("The Atomic backend is missing the local UniPC2 patch. Restore the patch or choose Euler.")
    ops = importlib.import_module(".backend.w4a8_ops", a.__package__)
    trace = importlib.import_module(".backend.trace", a.__package__)
    device = pipeline.get_device()
    if device.type != "cuda":
        raise RuntimeError("MAGI-2 requires an NVIDIA GPU.")
    path = a.asset("model", model)
    if a.checkpoint_bits(path) != 3:
        raise ValueError("Expected Atomic W3A8 (Q3) weights.")
    # Include all reference tokens when estimating the working set.
    t = 1 + max(0, math.ceil((seconds * fps - 1 - int(fps == 25.) - 1e-6) / 4))
    audio = math.ceil((1 + 4 * (t - 1) + int(fps == 25.)) / fps * 44100 / 1024)
    texts = conditioning.get("texts") or [conditioning["text"]]
    tokens = sum(t * (width // 16) * (height // 16) + audio + x.shape[0] for x in texts)
    media = refs or {}
    images = media.get("ref_images", [])
    videos = media.get("ref_videos", [])
    audios = media.get("ref_audios", [])
    standalone = media.get("audio_parents", []).count(-1)
    tokens += sum(math.prod(x.shape[1:]) for x in [*images, *videos]) + sum(x.shape[0] for x in audios)
    pipeline.free_memory(device)
    ram, vram = a.cache_plan(ram_cache_gib, vram_cache_gib, ops._mem_available_bytes(),
                             torch.cuda.mem_get_info(device)[0], tokens)
    swap = pipeline.SwapConfig(vram_preset="Manual", experts_per_batch=256, token_chunk=4096,
                               ram_cache_gb=ram, vram_cache_gb=vram, prefetch=True,
                               fast_grouped_mm=True, direct_io=True)
    bundle = dict(model_path=path, code_dir=a.paths.find_magi2_code_dir(), swap=swap, pinned_cache_gib=0)
    if lora != "Off" and strength:
        bundle["loras"] = [{"path": a.asset("lora", lora), "strength": strength}]
    progress = ProgressBar(steps)
    meter = trace.Trace(None, 2, "Resident", 3)
    token = trace.CURRENT.set(meter)
    try:
        data = pipeline.sample_latents(
            bundle, conditioning, width=width, height=height, fps=float(fps), seconds=seconds,
            steps=steps, seed=seed, top_k=8, ref_latents=refs, cache_mode="Off (Exact)",
            attention_backend="Flash H8", sampler_name=sampler_name, scheduler="magi2_shifted",
            video_shift=7., audio_shift=3.,
            progress_cb=lambda cur, total, *args, **kwargs: progress.update_absolute(cur, total))
    finally:
        trace.CURRENT.reset(token)
    return data, json.dumps(dict(engine=engine, model=model, tokens=tokens, steps=steps, sampler=sampler_name,
                                 references=len(images) + len(videos) + standalone,
                                 images=len(images), videos=len(videos), audio_tracks=len(audios),
                                 standalone_audio=standalone, ram_cache_gib=ram,
                                 vram_cache_gib=vram, events=meter.steps))


NODE_CLASS_MAPPINGS = {"Magi2AppEncode": AppEncode, "Magi2AppSampler": AppSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"Magi2AppEncode": "MAGI-2 · Prompt and references",
                              "Magi2AppSampler": "MAGI-2 · App sampler"}
