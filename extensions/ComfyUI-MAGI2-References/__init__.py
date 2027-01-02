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
LUDICROUS = "Ludicrous (6 steps)"
LUDICROUS_FILE = "magi2_ludicrous_atomic.safetensors"


def ludicrous_path(a):
    path = a.paths.discover_models("lora").get(LUDICROUS_FILE)
    if path is None:
        raise FileNotFoundError(f"Ludicrous needs the converted RadixArk LoRA in models/loras/{LUDICROUS_FILE}. "
                                "Install it or select UniPC2.")
    # Check the adapter layout without loading a second copy onto the GPU.
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        projections = ("attention.linear_qkv", "attention.linear_proj", "mlp.merge_linear",
                       "mlp.split_linear", "mlp.shared_down_proj", "mlp.shared_gate_up_proj",
                       "mlp.modality_down_proj", "mlp.modality_gate_up_proj")
        expected = {f"block.layers.{i}.{p}.lora_{m}" for i in range(2, 38)
                    for p in projections for m in ("A", "B")}
        if (keys != expected or float(meta.get("lora_alpha", 0)) != 32
                or float(meta.get("lora_rank", 0)) != 128):
            raise ValueError("Invalid Ludicrous LoRA. Convert the RadixArk preview before using this preset.")
    return path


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
        inputs["required"]["steps"][1]["tooltip"] = "Euler only. UniPC2 uses 8 steps and Ludicrous uses 6."
        inputs.setdefault("optional", {})["sampling"] = ([UNIPC, LUDICROUS, "Euler"], {
            "default": UNIPC,
            "tooltip": "UniPC2 uses 8 steps. Ludicrous automatically applies the RadixArk LoRA with 6 Euler steps. Euler uses the workflow step count."
        })
        return inputs

    def sample(self, conditioning, sampling=UNIPC, **settings):
        a = atomic()
        refs = conditioning.get("ref_latents")
        triton_q3 = settings.get("engine") == "Triton" and settings.get("model") == "magi2_w3a8"
        if sampling not in ("Euler", UNIPC, LUDICROUS):
            raise ValueError(f"Unknown MAGI-2 sampler: {sampling}")
        unipc = sampling == UNIPC
        ludicrous = sampling == LUDICROUS
        if (unipc or ludicrous) and not triton_q3:
            raise ValueError(f"{sampling} requires magi2_w3a8 and the Triton engine in this app.")
        if unipc:
            settings["steps"] = 8
        elif ludicrous:
            if settings.get("lora", "Off") not in ("Off", LUDICROUS_FILE):
                raise ValueError("Set the manual LoRA to Off. Ludicrous supplies its own base adapter.")
            path = ludicrous_path(a)
            settings.update(steps=6, lora=LUDICROUS_FILE, strength=1.0)
            print(f"[MAGI2 App] Ludicrous 6-step Euler, video/audio shifts 7/3, LoRA {path.name}")
        single = len(conditioning.get("texts") or []) <= 1
        tuned = triton_q3 and single and settings.get("ram_cache_gib") == 32
        if settings.get("ram_cache_gib") == 32 and (refs is not None or not single):
            # This preset was measured on a single prompt without references.
            settings.update(ram_cache_gib=12, vram_cache_gib=0)
        if refs is None and not tuned and not unipc and not ludicrous:
            return a.AtomicMagi2Sampler().sample(conditioning, **settings)
        if not triton_q3:
            raise ValueError("For references use magi2_w3a8 with the Triton engine.")
        return sample_triton(a, conditioning, refs, **settings,
                             sampler_name="unipc2_bh2_logsnr" if unipc else "euler")


def cache_limits(a, requested_ram, requested_vram, available, free_gpu, tokens, has_refs):
    ram, vram = a.cache_plan(requested_ram, requested_vram, available, free_gpu, tokens)
    if requested_ram == 32 and available is not None:
        # Atomic checks 8 GiB of headroom *after* reading each 5.32 GiB
        # expert layer. Reserve staging space up front to avoid reading
        # whole layers repeatedly when the streamer cannot retain them.
        ram = min(requested_ram, max(0, available // 2**30 - 15))
        # Never force a 5.32 GiB expert layer into a 16 GB GPU. Only
        # promote smaller dense tensors on short, single-prompt clips.
        if (1 <= requested_vram <= 3 and not has_refs and tokens <= 33000
                and free_gpu >= 14 * 2**30):
            vram = requested_vram
    return ram, vram


def dense_cache_trace(trace, budget, steps):
    """Move cached dense layers to VRAM after the first step, local to this job."""
    import torch

    class DenseTrace(trace.Trace):
        def end(self, wrapper):
            super().end(wrapper)
            if len(self.steps) != 1 or steps <= 1:
                return
            cache = getattr(wrapper, "_layer_non_moe_cache", {})
            if not cache or not hasattr(wrapper, "_layer_non_moe_cache_bytes"):
                return
            used = 0
            for idx, tensors in cache.items():
                size = sum(v.numel() * v.element_size() for v in tensors.values())
                if used + size > budget * 2**30:
                    continue
                free = torch.cuda.mem_get_info(wrapper.device)[0]
                if free < size + 2 * 2**30:
                    break
                try:
                    cache[idx] = {k: v.to(wrapper.device) for k, v in tensors.items()}
                except torch.cuda.OutOfMemoryError:
                    break
                used += size
                wrapper._layer_non_moe_cache_bytes -= size
                # Preserve the expert-layer budget as dense tensors move.
                wrapper.ram_cache_bytes -= size
            self.steps[-1]["dense_cache_bytes"] = used
            print(f"[MAGI2 App] Dense weights cached on GPU for remaining steps: {used/2**30:.2f} GiB")

    return DenseTrace(None, 2, "Resident", 3)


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
    ram, vram = cache_limits(a, ram_cache_gib, vram_cache_gib, ops._mem_available_bytes(),
                             torch.cuda.mem_get_info(device)[0], tokens, refs is not None)
    print(f"[MAGI2 App] Requested RAM/VRAM {ram_cache_gib}/{vram_cache_gib} GiB, "
          f"planned {ram}/{vram} GiB for {tokens} tokens. Streaming may reduce further.")
    dense = vram if ram_cache_gib == 32 and 1 <= vram <= 3 and refs is None else 0
    swap = pipeline.SwapConfig(vram_preset="Manual", experts_per_batch=256, token_chunk=4096,
                               ram_cache_gb=ram, vram_cache_gb=vram - dense, prefetch=True,
                               fast_grouped_mm=True, direct_io=True)
    bundle = dict(model_path=path, code_dir=a.paths.find_magi2_code_dir(), swap=swap, pinned_cache_gib=0)
    if lora != "Off" and strength:
        bundle["loras"] = [{"path": a.asset("lora", lora), "strength": strength}]
    progress = ProgressBar(steps)
    meter = dense_cache_trace(trace, dense, steps) if dense else trace.Trace(None, 2, "Resident", 3)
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
                                 lora=lora, strength=strength,
                                 references=len(images) + len(videos) + standalone,
                                 images=len(images), videos=len(videos), audio_tracks=len(audios),
                                 standalone_audio=standalone, ram_cache_gib=ram,
                                 vram_cache_gib=vram, events=meter.steps))


NODE_CLASS_MAPPINGS = {"Magi2AppEncode": AppEncode, "Magi2AppSampler": AppSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"Magi2AppEncode": "MAGI-2 · Prompt and references",
                              "Magi2AppSampler": "MAGI-2 · App sampler"}


# The original sampler stays registered for existing workflows with an FPS input.
QUALITY = "Quality · Native 25 fps"
FAST = "Fast · 12.5 fps + Google FILM"
ULTRA = "Ultra · MAGI-2 Refiner"
FILM_FILE = "film_net_fp16.safetensors"


def film_nodes():
    try:
        from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader, FrameInterpolate
    except ImportError as exc:
        raise RuntimeError("Fast mode needs ComfyUI's built-in frame interpolation nodes. "
                           "Update ComfyUI or choose Quality.") from exc
    if not folder_paths.get_full_path("frame_interpolation", FILM_FILE):
        raise FileNotFoundError(f"Fast mode needs models/frame_interpolation/{FILM_FILE}. "
                                "Install the Comfy-Org Frame-Interpolation weights or choose Quality.")
    return FrameInterpolationModelLoader, FrameInterpolate


class AppModeSampler(AppSampler):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        mode_input = ([QUALITY, FAST, ULTRA], {"default": QUALITY,
                      "tooltip": "All export 25 fps. Fast uses Google FILM. Ultra refines a 12.5 fps base before decoding. Ultra starts at 896 × 512 for 1920 × 1080 or 512 × 896 for portrait. Other aspect ratios retain trained scaling."})
        schema["required"] = {
            ("generation_mode" if k == "fps" else k): (mode_input if k == "fps" else v)
            for k, v in schema["required"].items()
        }
        return schema

    def sample(self, conditioning, generation_mode=QUALITY, **settings):
        if generation_mode not in (QUALITY, FAST, ULTRA):
            raise ValueError(f"Unknown MAGI-2 generation mode: {generation_mode}")
        fast = generation_mode == FAST
        ultra = generation_mode == ULTRA
        if ultra:
            from .ultra import prepare
            prompts = prepare(atomic(), conditioning)
        if fast:
            film_nodes()  # Check dependencies before the expensive sampler.
        settings["fps"] = 12.5 if (fast or ultra) else 25.0
        samples, report = super().sample(conditioning, **settings)
        if fast or ultra:
            sampling = importlib.import_module(".backend.native.sampling", atomic().__package__)
            # Atomic's temporal stride is four. A 25 fps decode appends a tail frame.
            latent_count, _ = sampling.latent_lengths(settings["seconds"], 25.0, 4)
            target = 4 * (latent_count - 1) + 2
            if ultra:
                samples = dict(samples, magi2_ultra=(prompts, settings["seed"], target))
            else:
                samples = dict(samples, magi2_target_frames=target)
        return samples, report


class AppModeDecode:
    CATEGORY = "Atomic/MAGI-2"
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_IS_LIST = (True, True, False)

    @classmethod
    def INPUT_TYPES(cls):
        return atomic().AtomicMagi2Decode.INPUT_TYPES()

    @staticmethod
    def finish(frames, audio, target, patcher):
        import torch
        from comfy_extras.nodes_frame_interpolation import FrameInterpolate
        # For N frames, 2x Google FILM yields 2N-1. At most one final hold is needed.
        # Remove only the rounding surplus at the end. The audio clock never changes.
        if target not in (2 * len(frames), 2 * len(frames) - 4) or target < 2:
            raise ValueError(f"Unexpected MAGI-2 frame counts: {len(frames)} source, {target} target.")
        needed = round(target * audio["sample_rate"] / 25.0)
        if audio["waveform"].shape[-1] < needed:
            raise ValueError("The decoded audio is shorter than the target video.")
        source = frames[:target // 2 + 1]
        result = FrameInterpolate.execute(patcher, source, 2).result[0]
        if len(result) == target - 1:
            result = torch.cat([result, result[-1:]], dim=0)
        if len(result) < target:
            raise RuntimeError("Google FILM returned too few frames for a synchronized clip.")
        return result[:target], dict(audio, waveform=audio["waveform"][..., :needed].contiguous())

    def decode(self, samples, **decoders):
        if "magi2_ultra" in samples:
            from .ultra import decode_ultra
            return decode_ultra(atomic(), samples, decoders)
        images, audio, fps = atomic().AtomicMagi2Decode().decode(samples, **decoders)
        target = samples.get("magi2_target_frames")
        if target is None:
            return images, audio, fps
        if fps != 12.5 or len(images) != len(audio):
            raise ValueError("Fast mode requires matching MAGI-2 video and audio batches at 12.5 fps.")
        loader, _ = film_nodes()
        patcher = loader.execute(FILM_FILE).result[0]
        for index in range(len(images)):
            images[index], audio[index] = self.finish(images[index], audio[index], target, patcher)
        print(f"[MAGI2 App] Google FILM 2x | {len(images)} clip(s), {target} frames at 25 fps")
        return images, audio, 25.0


NODE_CLASS_MAPPINGS.update({"Magi2AppModeSampler": AppModeSampler, "Magi2AppModeDecode": AppModeDecode})
NODE_DISPLAY_NAME_MAPPINGS.update({"Magi2AppModeSampler": "MAGI-2 · Generation mode and sampler",
                                   "Magi2AppModeDecode": "MAGI-2 · Decode and finish at 25 fps"})
