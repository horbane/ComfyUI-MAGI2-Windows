# MAGI-2 Q3 for ComfyUI on Windows

Generate a video with stereo audio from one text prompt using Sand AI’s MAGI-2, Atomic Chat’s W3A8 weights and the Triton sampler. This community package includes a simple ComfyUI app and an editable node graph. Both run locally on an NVIDIA GPU.

> [!IMPORTANT]
> **Non-commercial use only under the [MAGI Model Community License](LICENSE).** Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. The agreement covers the MAGI materials and restricts use of outputs. Commercial use, including internal evaluation by a for-profit organization, requires prior written authorization from Sand AI. Review Sections III–V, including the restrictions on redistribution and using materials or outputs to train or improve other AI models, and Annex 1 on acceptable use. Keep the [license](LICENSE) and [notices](NOTICE) with redistributed copies.

[Install](#installation) · [Add live progress](#4-add-the-app-progress-bar) · [Get the models](#model-downloads) · [Use a second drive](#using-a-second-drive) · [Run the app](#first-run) · [Fix a problem](#troubleshooting)

| Open this file | Best for | Starting settings |
|---|---|---|
| [MAGI-2.app.json](workflows/MAGI-2.app.json) | A form with prompt, width, height, duration, frame rate and seed | 864 × 480, 25 fps, 3 seconds |
| [MAGI-2-Q3-Windows.json](workflows/MAGI-2-Q3-Windows.json) | Editing the full five-node graph | 640 × 352, 12.5 fps, 5 seconds |

Both presets use one prompt, 16 steps, seed 42, Triton and MP4 output. The local Atomic nodes in this release support text input. No reference image, API key or cloud generation account is needed. The app’s resolution controls use 16-pixel increments.

## Before you start

- **Disk space** — The 57 required model files total **234.02 GB** (about 218 GiB). Allow at least 250 GB of free space for a fresh download, plus room for ComfyUI, caches and output. Use a fast local NVMe SSD if possible. The sampler streams weights repeatedly during generation.
- **GPU and memory** — Tested with an RTX 4070 Ti SUPER (16 GB) and 64 GB system RAM. These are the test machine’s specifications. Minimum requirements for this Windows setup have not been established.
- **Software** — Start with a working NVIDIA installation of [ComfyUI](https://github.com/Comfy-Org/ComfyUI), [Git for Windows](https://git-scm.com/download/win) and PowerShell. Confirm that ComfyUI can already run a local GPU workflow.
- **Tested environment** — ComfyUI 0.50.0, frontend 1.62.3, Python 3.13.12, PyTorch 2.12.1+cu130, triton-windows 3.5.1.post24, comfy-kitchen 0.2.45 and Transformers 5.17.0. The Windows fix uses internal PyTorch operators. Other builds may behave differently.

### Measured runs

These are completed runs on the Windows machine above with the patched sampler, one prompt and 16 steps. Times include prompt encoding and decoding. Frame counts follow MAGI-2’s temporal rounding.

| Size | FPS | Requested duration | Frames | Elapsed |
|---|---:|---:|---:|---:|
| 640 × 352 | 12.5 | 3 s | 41 | 15 min 08 s |
| 864 × 480 | 25 | 3 s | 78 | 24 min 30 s |

Drive throughput, free memory, prompt length and GPU load affect runtime. Atomic Chat’s [12 GB RTX 5070 benchmark](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/tree/b0d7d29b01dca3b51b0d142522d884532cea11e3/benchmarks/rtx-5070-q3) used a separate Linux CUDA executable. Its timing and VRAM figures apply to that configuration.

## Installation

### 1. Locate your ComfyUI instance

Download **Code → Download ZIP** from this repository and extract it. Open PowerShell **inside the extracted folder containing this README**. Keep that session open for all command blocks. Save your work and stop the target ComfyUI instance before changing nodes or Python packages.

The examples below use ComfyUI Desktop. Set `$Comfy` to the folder containing `main.py` and `custom_nodes` for the instance you actually run. Set `$Py` to the **Python executable** shown in that instance’s startup log. The Desktop installation name and location may vary.

```powershell
$Kit = (Get-Location).Path
$Comfy = Join-Path $env:LOCALAPPDATA 'Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI'
$Py = Join-Path $Comfy '.venv\Scripts\python.exe'
```

For [ComfyUI Portable](https://docs.comfy.org/installation/comfyui_portable_windows), replace the last two assignments with these examples, adapting the drive and folder.

```powershell
$Comfy = 'D:\ComfyUI_windows_portable\ComfyUI'
$Py = Join-Path (Split-Path -Parent $Comfy) 'python_embeded\python.exe'
```

For either layout, run the following checks before proceeding.

```powershell
$Node = Join-Path $Comfy 'custom_nodes\ComfyUI-MAGI2-Atomic'
$Models = Join-Path $Comfy 'models'
$Patch = Join-Path $Kit 'patches\windows-attention.patch'
$Rev = 'b0d7d29b01dca3b51b0d142522d884532cea11e3'

foreach ($Path in @($Py, $Models, $Patch, (Join-Path $Comfy 'main.py'))) {
    if (-not (Test-Path -LiteralPath $Path)) { throw "Check this path first: $Path" }
}
git --version
& $Py -s -m pip --version
& $Py -s -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name()); print('BF16:', torch.cuda.is_bf16_supported())"
```

Stop if any check fails. The GPU command should print the NVIDIA device and `BF16: True`. If pip is unavailable, use the package manager for this specific ComfyUI environment. Installing into an unrelated system Python will leave the app without its dependencies.

### 2. Install the Atomic node pack

This release targets [ComfyUI-MAGI2-Atomic at b0d7d29](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/tree/b0d7d29b01dca3b51b0d142522d884532cea11e3). For a **fresh installation** run the following block. The revision is pinned so the patch matches the original source.

```powershell
if (Test-Path -LiteralPath $Node) { throw 'Node folder already exists. Follow the existing-install instructions.' }
git clone --no-checkout https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic.git "$Node"
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
git -C "$Node" checkout --detach "$Rev"
if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
```

**Existing installation** — Skip the clone. Check `git -C "$Node" rev-parse HEAD` and `git -C "$Node" status --short`. If the revision differs or you have edits, keep a backup outside `custom_nodes` before changing anything. Avoid loading multiple copies of the pack. A clean copy at the pinned revision is easiest to support.

Install the pack’s dependencies into ComfyUI’s Python. Review the dry run first, particularly if other workflows depend on different library versions. The tested Triton wheel targets Windows x64. Keep the CUDA-enabled PyTorch from your working ComfyUI installation.

```powershell
$Req = Join-Path $Node 'requirements.txt'
& $Py -s -m pip install --dry-run -r "$Req" 'triton-windows==3.5.1.post24'
```

If the plan is compatible with your environment, run the install and check imports.

```powershell
& $Py -s -m pip install -r "$Req" 'triton-windows==3.5.1.post24'
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $Py -s -m pip check
& $Py -s -c "import triton, torch, comfy_kitchen, transformers, huggingface_hub; print(triton.__version__, torch.__version__, transformers.__version__)"
```

### 3. Apply the Windows attention fix

The upstream Triton path selects `Flash H8` and directly calls PyTorch’s Flash Attention operator. Some Windows builds lack that operator. The [patch](patches/windows-attention.patch) changes only `backend/attention.py`. It preserves Flash Attention when compiled in and otherwise uses PyTorch’s memory-efficient attention. It trims padded log-sum-exp rows before applying MAGI-2’s learned attention sinks.

```powershell
git -C "$Node" apply --check "$Patch"
if ($LASTEXITCODE -ne 0) { throw 'Patch check failed. See Troubleshooting before continuing.' }
git -C "$Node" apply "$Patch"
if ($LASTEXITCODE -ne 0) { throw 'Patch failed' }
git -C "$Node" diff --stat
& $Py -s "$Kit\tools\check_attention.py" "$Node"
```

Expect two `PASS` lines. This small GPU test checks padding and compares selected outputs to a full-precision reference. It needs no model downloads. A log line reporting `Flash H8` can still appear after patching because the outer mode name stays the same.

### 4. Add the app progress bar

The [progress extension](extensions/ComfyUI-MAGI2-Progress) adds a live panel above **Run** in App mode. It works with existing copies of `MAGI-2.app.json`. The JSON alone does not install it. If you already have a working MAGI-2 setup, follow step 1 to set `$Kit` and `$Comfy`, then run just this step. No new Python packages or model downloads are needed for the panel.

Save any open edits and stop ComfyUI. Copy the extension folder into the same instance as the Atomic nodes.

```powershell
$ProgressSource = Join-Path $Kit 'extensions\ComfyUI-MAGI2-Progress'
$ProgressDest = Join-Path $Comfy 'custom_nodes\ComfyUI-MAGI2-Progress'
if (Test-Path -LiteralPath $ProgressDest) { throw 'Progress extension already installed. See update instructions below.' }
Copy-Item -LiteralPath $ProgressSource -Destination $ProgressDest -Recurse -ErrorAction Stop
Get-Item -LiteralPath "$ProgressDest\__init__.py", "$ProgressDest\web\magi-progress.js"
```

Start ComfyUI again after installation and refresh the frontend. Open the MAGI-2 app and look for **MAGI-2 · Ready** above the run controls. To update or uninstall the panel, stop ComfyUI and move the old `ComfyUI-MAGI2-Progress` directory outside `custom_nodes`. For an update, repeat the copy from the new release. Restart and refresh.

During sampling, **Step 10 of 16 · 62.5%** means the sampler has completed ten steps. Triton reports each layer, so the percentage advances within a step. This measures sampling work, not elapsed time or the entire render. Encoding, decoding and saving have separate status labels. **Complete** appears after ComfyUI reports success. Cached stages can be skipped. The graph view keeps its usual node progress bar.

## Model downloads

The workflow can live anywhere. The folder **directly containing the 41 shards and index** must be named `magi2_w3a8` for the saved preset to resolve automatically. The model dropdown includes default names even when the files are missing.

| Required files | Size (decimal) | Destination under `$Models` |
|---|---:|---|
| [Atomic Chat W3A8](https://huggingface.co/AtomicChat/MAGI-2-W3A8/tree/2476fcfcbb61c291b21a4711d5c9f92535259917) · all 41 shards, index, `config.json` and `quantization.json` | 214.73 GB | `diffusion_models/magi2_w3a8/` |
| [Audio latent statistics](https://huggingface.co/AtomicChat/MAGI-2-W3A8/resolve/2476fcfcbb61c291b21a4711d5c9f92535259917/audio_latent_stats.safetensors) | 672 bytes | Same folder as the shards |
| [Qwen3.5-27B W4A8 encoder](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/577887840a84a1471d778e1b2d31974982b75475/qwen3.5_27b_w4a8_int.safetensors) | 18.25 GB | `text_encoders/` |
| [Qwen3.5-27B tokenizer and configuration](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) · eight top-level JSON files only | 19.68 MB | `text_encoders/Qwen3.5-27B/` |
| [TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/tree/e71461270f40d2d3f0105961213ba959e06d668b) · `config.json` and `model.safetensors` | 428.5 MB | `vae/turbo_vae/` |
| [EAR VAE audio decoder](https://huggingface.co/earlab/EAR_VAE/resolve/5950873f1bca6d105fb873af8b68f43b05380093/pretrained_weight/ear_vae_44k.pyt) | 591.5 MB | `vae/ear_vae/pretrained_weight/` |

The Qwen tokenizer repository also contains full model weights. Skip those. The separate quantized encoder above is the one used here. Review the terms on each source model page. Treat model files and custom-node code as trusted software, especially the EAR PyTorch checkpoint. Verify its hash before loading.

### Using a second drive

Skip this section if you want everything under `$Models`. If the transformer is already on another drive, leave it there. **Before downloading**, create a directory junction with the exact name expected by the workflow. Replace the example target with the folder containing `model.safetensors.index.json`. For a new download, choose an empty target folder on the SSD.

```powershell
$Target = 'D:\AI\Models\MAGI-2-W3A8'
$Parent = Join-Path $Models 'diffusion_models'
$Link = Join-Path $Parent 'magi2_w3a8'
if (Test-Path -LiteralPath $Link) { throw 'Model folder already exists. Inspect it before continuing.' }
New-Item -ItemType Directory -Path $Parent -Force | Out-Null
New-Item -ItemType Directory -Path $Target -Force | Out-Null
New-Item -ItemType Junction -Path $Link -Target $Target
Get-Item -LiteralPath $Link | Format-List FullName, LinkType, Target
```

Windows will expose the same files at both locations without a second copy. An existing `models/magi2/magi2_w3a8` junction is also supported. Use one location per model. Avoid an extra layer such as `magi2_w3a8/MAGI-2-W3A8/model-00001...`.

### Download or reuse the files

The included [model tool](tools/models.py) reads the [pinned manifest](tools/models.json). It uses the Hugging Face client already required by the nodes. Run the offline check first. A missing-file report and exit code 1 are expected on an empty installation.

```powershell
& $Py -s "$Kit\tools\models.py" check --models "$Models"
```

The next command can transfer **234 GB** on an empty installation. It downloads only missing files, verifies each new file by SHA-256, and stops if the initial check detects an invalid existing file. Re-run after a network interruption. Inspect incorrect files and move them aside yourself before retrying.

```powershell
& $Py -s "$Kit\tools\models.py" download --models "$Models"
```

- If all 57 files are already present, skip the download and run the full check below.
- Add `--only companions` to get just Qwen, the tokenizer and both decoders. Use `--only weights` for the transformer and audio statistics.
- The quick check compares every size and hashes existing files smaller than 1 GB. The optional full check reads all 234 GB. Run it while the drive is idle.
- The checker scans the two layouts described here. If you use custom search paths, point `--models` to the appropriate model root or create the junction first. A split setup across multiple custom roots may require separate checks with `--only`.

```powershell
& $Py -s "$Kit\tools\models.py" check --models "$Models" --full
```

<details>
<summary>Expected folder layout for manual downloads</summary>

```text
ComfyUI/
└── models/
    ├── diffusion_models/
    │   └── magi2_w3a8/
    │       ├── model-00001-of-00041.safetensors
    │       ├── ... all intermediate shards ...
    │       ├── model-00041-of-00041.safetensors
    │       ├── model.safetensors.index.json
    │       ├── config.json
    │       ├── quantization.json
    │       └── audio_latent_stats.safetensors
    ├── text_encoders/
    │   ├── qwen3.5_27b_w4a8_int.safetensors
    │   └── Qwen3.5-27B/
    │       ├── config.json
    │       ├── generation_config.json
    │       ├── model.safetensors.index.json
    │       ├── preprocessor_config.json
    │       ├── tokenizer.json
    │       ├── tokenizer_config.json
    │       ├── video_preprocessor_config.json
    │       └── vocab.json
    └── vae/
        ├── turbo_vae/
        │   ├── config.json
        │   └── model.safetensors
        └── ear_vae/
            └── pretrained_weight/
                └── ear_vae_44k.pyt
```

The node also finds `audio_latent_stats.safetensors` directly under `models/diffusion_models/`. Keep the two index files in their respective folders.

</details>

## First run

1. Start or fully restart ComfyUI. Check the startup log for a successful import of `ComfyUI-MAGI2-Atomic`.
2. For the form, open `workflows/MAGI-2.app.json` in ComfyUI. To keep it in **Apps**, save it with **App** as the opening mode. Alternatively, on a standard single-user installation, copy the file into `ComfyUI/user/default/workflows/` with its `.app.json` extension intact and refresh the Apps panel. On older frontends use the regular graph.
3. For the node graph, drag `workflows/MAGI-2-Q3-Windows.json` onto the canvas. Replace the sample text in **Text prompt**. The decoder feeds images, audio and FPS into **Create Video** automatically.
4. For a lighter first run, set **640 × 352**, **3 seconds**, **12.5 fps** and **one run**. Keep the graph at 16 steps. Describe the subject, movement, camera and sounds. Use a single prompt. A line containing `---` separates prompts into a batch and increases resource use.
5. Click **Run**. The first run may compile Triton kernels. Find the result in the app or ComfyUI’s output directory. The app uses `video/MAGI-2/` and the graph uses `video/Atomic/`.

**Example prompt**

> A paper boat drifts across a rain puddle at sunrise. The camera tracks it at water level as a drop lands beside it and sends ripples across the reflection. Soft rain and distant birds.

Choose multiples of 16 for both dimensions. Swap 864 × 480 to 480 × 864 for portrait. Increasing area, duration or FPS increases the number of tokens. Keep the seed fixed when comparing prompts and change it to try another variation.

### Graph settings

| Setting | Value | Reason |
|---|---|---|
| Text encoder | `auto` | Selects the Qwen3.5-27B W4A8 file when present |
| `standalone_w4a8` | Off | Runs Qwen inside ComfyUI |
| Model and engine | `magi2_w3a8` and `Triton` | Uses the local Q3 weights without the Linux native executable |
| RAM / VRAM / pinned caches | 12 / 0 / 0 GiB | The sampler can lower the RAM cache based on free memory. Zero VRAM cache still uses GPU memory for computation. |
| LoRA | Off | No extra adapter required |
| Video / audio decoders | `turbo_vae` / `ear_vae` | Produces synchronized frames and stereo audio |

## Troubleshooting

| Symptom | What to check |
|---|---|
| Missing `AtomicMagi2Encode`, `AtomicMagi2Sampler` or `AtomicMagi2Decode` | Check the installed pack name, its import traceback, the Python executable and `pip check`. The separate upstream `MAGI2W4A8*` workflow uses different nodes. |
| `USE_FLASH_ATTENTION was not enabled for build` | Run the attention test against the node folder actually loaded, then restart the backend. Reloading the frontend alone leaves the previous Python code active. |
| Patch check fails | Run `git -C "$Node" apply --reverse --check "$Patch"`. Success usually means it is already applied. If both checks fail, check the commit and local edits. Avoid forcing the patch onto a different revision. |
| `No Qwen3.5-27B text encoder found` | Check the 18.25 GB file in `text_encoders`. A tokenizer folder alone or another Qwen size cannot replace it. |
| Missing model, tokenizer, audio stats or decoder | Run the model checker. Verify the exact folder names and look for duplicate nested directories. The EAR file goes inside `pretrained_weight`. |
| `Missing magi-denoise` | Choose `Triton` in the sampler. The Native options expect a separate compiled program. |
| Triton compilation fails | Check the NVIDIA driver, CUDA-enabled PyTorch and [Triton Windows compatibility notes](https://github.com/triton-lang/triton-windows). The portable distribution may need Python development headers and libraries. |
| Out of memory or very slow runs | Start with one short clip, 640 × 352 at 12.5 fps, close other GPU jobs, and confirm that the shards are on fast storage. Lower the RAM cache if system memory is tight. |
| The app opens as a graph | Keep the `.app.json` suffix. Select App mode or import the normal workflow on a frontend without Apps. |
| Progress panel missing | Check for `custom_nodes/ComfyUI-MAGI2-Progress/__init__.py` and `web/magi-progress.js` inside that folder. Restart the backend, refresh the frontend and open App mode. The panel uses the App layout in frontend 1.62.3. Other versions may change it. |
| Progress stays on Ready | Launch the run from this ComfyUI session. The panel uses workflow IDs in live ComfyUI events. Older servers or a lost connection can prevent updates. Check the queue before running again. |

### Updates and rollback

This patch is a local change to the Atomic pack. An update may conflict with it or replace it. Keep your previous working revision and configuration. To remove only this patch, stop ComfyUI, run the commands below and restart. This restores the original attention behavior, including its Flash Attention requirement.

```powershell
git -C "$Node" apply --reverse --check "$Patch"
if ($LASTEXITCODE -ne 0) { throw 'The file has changed. Inspect the diff before reverting.' }
git -C "$Node" apply --reverse "$Patch"
```

## Credits and modifications

This independent community integration uses [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2), [Atomic Chat’s quantization](https://huggingface.co/AtomicChat/MAGI-2-W3A8) and [Atomic’s ComfyUI nodes](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic), based on [Alisson Anjos’ MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI). Thanks to the Qwen, TurboVAED, EAR VAE, ComfyUI and Triton contributors.

- The graph adapts [Atomic’s single-clip Q3 example](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/blob/b0d7d29b01dca3b51b0d142522d884532cea11e3/benchmarks/rtx-5070-q3/workflow.json) to ComfyUI’s editable graph format with Triton, in-process encoding, Windows cache settings and explicit video links.
- The app adds the six labeled inputs, a different prompt and a three-second preset. The patch modifies `backend/attention.py` as described above. The checker and manifest are installation aids.
- The optional progress panel reads ComfyUI execution events in the frontend. It leaves the sampler, saved workflows and video settings unchanged.
- The package contains no model weights, generated media, private prompts, ComfyUI installation or compiled sampler. Model sources and their own terms remain with their respective publishers. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [upstream changes](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/blob/b0d7d29b01dca3b51b0d142522d884532cea11e3/CHANGES.md).
