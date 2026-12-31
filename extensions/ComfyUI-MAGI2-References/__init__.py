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
SLOTS = ("ref_1", "ref_2", "ref_3", "ref_4")


def atomic():
    # Resolve through the registered class, independent of custom_nodes import order.
    cls = nodes.NODE_CLASS_MAPPINGS.get("AtomicMagi2Encode")
    if cls is None:
        raise RuntimeError("Install ComfyUI-MAGI2-Atomic and restart ComfyUI.")
    return importlib.import_module(cls.__module__)


def image_paths(files):
    root = Path(folder_paths.get_input_directory()).resolve()
    paths = []
    for slot in SLOTS:
        value = files.get(slot, "")
        if not value:
            continue
        if slot != SLOTS[len(paths)]:
            raise ValueError("Fill reference slots in order starting at ref_1.")
        path = (root / value).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise ValueError(f"{slot} must be a PNG, JPEG or WebP in the ComfyUI input folder.")
        if not path.is_file():
            raise ValueError(f"{slot} is missing. Select the image again.")
        paths.append(path)
    return paths


def wan_path():
    path = folder_paths.get_full_path("vae", WAN)
    if not path:
        raise ValueError(f"Image references need models/vae/{WAN}. "
                         "Switch off Image references to generate from text alone.")
    return Path(path)


class AppEncode:
    CATEGORY = "Atomic/MAGI-2"
    FUNCTION = "encode"
    RETURN_TYPES = ("ATOMIC_MAGI_COND",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompts": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
            "use_references": ("BOOLEAN", {"default": False, "label_on": "On", "label_off": "Off"}),
        }, "optional": {k: ("STRING", {"default": "", "dynamicPrompts": False}) for k in SLOTS}}

    @classmethod
    def IS_CHANGED(cls, use_references=False, **files):
        if not use_references:
            return False
        try:
            digest = hashlib.sha256()
            for path in image_paths(files):
                with path.open("rb") as f:
                    digest.update(hashlib.file_digest(f, "sha256").digest())
            return digest.hexdigest()
        except (ValueError, OSError):
            return float("nan")

    def encode(self, prompts, use_references=False, **files):
        a = atomic()
        if not use_references:
            return a.AtomicMagi2Encode().encode("auto", prompts, False)
        paths = image_paths(files)
        if not paths:
            raise ValueError("Add a reference image or switch off Image references for prompt only.")
        pipeline = importlib.import_module(".backend.pipeline", a.__package__)
        batch = pipeline.parse_prompt_batch(prompts, separator="---")
        if len(batch) != 1:
            raise ValueError("Use one prompt for image references. Remove any --- separator lines.")
        prompt = pipeline.normalize_r2v_tags(batch[0])
        for tag in re.findall(r"\b(?:ref|figure)_(\d+)\b", prompt, flags=re.I):
            if not 1 <= int(tag) <= len(paths):
                raise ValueError(f"ref_{tag} has no image. Add it or correct the prompt.")
        vae = wan_path()
        groups = [{"image_path": str(p)} for p in paths]
        code = a.paths.find_magi2_code_dir()
        # Both conditioning paths must see the same ordered images. Release the
        # visual encoder before loading Wan to keep their VRAM usage separate.
        cond = pipeline.encode_text(a.asset("text_encoder", "auto"), prompt, code,
                                    reference_groups=groups)
        cond["ref_latents"] = pipeline.encode_references({"groups": groups}, vae, None, code)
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
            raise ValueError("For image references use magi2_w3a8 with the Triton engine.")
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
    images = refs["ref_images"] if refs is not None else []
    tokens += sum(math.prod(im.shape[1:]) for im in images)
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
                                 references=len(images), ram_cache_gib=ram,
                                 vram_cache_gib=vram, events=meter.steps))


NODE_CLASS_MAPPINGS = {"Magi2AppEncode": AppEncode, "Magi2AppSampler": AppSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"Magi2AppEncode": "MAGI-2 · Prompt and references",
                              "Magi2AppSampler": "MAGI-2 · App sampler"}
