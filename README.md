# MAGI-2 Q3 for ComfyUI on Windows

Generate video with stereo audio in ComfyUI on Windows using [Atomic Chat’s MAGI-2 W3A8 checkpoint](https://huggingface.co/AtomicChat/MAGI-2-W3A8). Start with a prompt or [add up to 12 references](#using-references). The app defaults to **Quality** and **UniPC2 (8 steps)**. This combination uses only the base files.

**New in this update** · [Fast, Quality and Ultra](#generation-modes) · [Ludicrous 6-step sampler](#optional-models) · [RTX 4070 Ti SUPER benchmarks](#mode-and-sampler-benchmarks) · Accurate progress for all three samplers.

> [!IMPORTANT]
> **Non-commercial use only under the [MAGI Model Community License](LICENSE).** Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. The agreement covers the MAGI materials and restricts use of outputs. Commercial use, including internal evaluation by a for-profit organization, requires prior written authorization from Sand AI. Review Sections III–V, including the restrictions on redistribution and using materials or outputs to train or improve other AI models, and Annex 1 on acceptable use. Keep the [license](LICENSE) and [notices](NOTICE) with redistributed copies.

[Install](#installation) · [Upgrade](#upgrading-an-existing-installation) · [Get the models](#model-downloads) · [Use a second drive](#using-a-second-drive) · [Run](#first-run) · [Troubleshoot](#troubleshooting)

| Workflow | Controls | Starting settings |
|---|---|---|
| [MAGI-2.app.json](workflows/MAGI-2.app.json) | Prompt, optional images, videos and audio, sampler, size, duration, generation mode and seed | 864 × 480, 25 fps, 3 seconds |
| [MAGI-2-Q3-Windows.json](workflows/MAGI-2-Q3-Windows.json) | Editable five-node graph with a text prompt | 640 × 352, 12.5 fps, 5 seconds |

Both workflows use W3A8, Triton, seed 42 and MP4 output. Both require the [app nodes](#5-install-the-magi-2-app-nodes). The editable graph keeps its manual frame rate and exposes all three samplers. Generation modes and the reference picker are in the app.

## Generation modes

| App mode | What happens | Additional downloads |
|---|---|---|
| **Quality** · default | Generates at 25 fps at the selected size. | None |
| **Fast** | Generates at 12.5 fps and uses Google FILM to interpolate decoded frames to 25 fps at the same size. | [FILM](#optional-models) · 69 MB |
| **Ultra** | Generates at 12.5 fps and refines the latents at 25 fps before decoding. The landscape preset uses **896 × 512 → 1920 × 1080**. | [INT8 refiner and one-step LoRA](#optional-models) · 8.19 GB |

Switching into Ultra with a widescreen size sets 896 × 512, or 512 × 896 for portrait. The app displays the expected output size. It removes four pixels from each end of the 1088-pixel dimension for a 1080p export. You can edit the base size after switching. Other aspect ratios use the refiner’s trained scaling. Switching back restores the previous size in the current session. Saved apps retain explicit sizes, including older 848 × 480 settings.

**Sampler** is independent of the mode. UniPC2 uses eight steps. **Ludicrous (6 steps)** uses six Euler steps with RadixArk’s preview LoRA at strength 1.0 and video/audio shifts 7/3. **Euler** uses the editable step count, initially 16. The Ultra refiner uses a separate one-step adapter. Choose both optional downloads to run Ultra with Ludicrous.

Start with a short test. A four-second Ultra run worked on the 16 GB test card. A ten-second run at 896 × 512 slowed substantially during sampling and was interrupted. Try a shorter duration or manually select 848 × 480 after entering Ultra if memory is tight. Check faces and hands during rapid motion, since interpolation and refinement can both leave artifacts.

## Before you start

- **Disk space** — The 57 required model files total **234.02 GB** (about 218 GiB). Allow at least 250 GB of free space for a fresh download, plus room for ComfyUI, caches and output. Use a fast local NVMe SSD if possible. The sampler streams weights repeatedly during generation.
- **GPU and memory** — Tested with an RTX 4070 Ti SUPER (16 GB) and 64 GB system RAM. These are the test machine’s specifications. Minimum requirements for this Windows setup have not been established.
- **Software** — Start with a working NVIDIA installation of [ComfyUI](https://github.com/Comfy-Org/ComfyUI), [Git for Windows](https://git-scm.com/download/win) and PowerShell. Confirm that ComfyUI can already run a local GPU workflow.
- **Tested environment** — ComfyUI 0.50.0, frontend 1.62.3, Python 3.13.12, PyTorch 2.12.1+cu130, triton-windows 3.5.1.post24, comfy-kitchen 0.2.45 and Transformers 5.17.0. The Windows fix uses internal PyTorch operators. Other builds may behave differently.

## Mode and sampler benchmarks

**RTX 4070 Ti SUPER 16 GB · 64 GB RAM · Windows · Atomic W3A8 with Triton.** The following runs used the same four-second fight prompt, seed 43, no references, 12 GiB RAM cache limit and no dedicated VRAM weight cache. Each 25 fps comparison clip was trimmed to 100 frames. [Download the measured stage timings](benchmarks/modes-and-samplers.json).

| Mode and base size | Sampler | Sampling | Total | Peak allocated VRAM |
|---|---|---:|---:|---:|
| Ultra · 896 × 512 | UniPC2 · 8 | 10m 30s | 13m 27s | 7.71 GiB |
| Ultra · 896 × 512 | Ludicrous · 6 | 8m 15s | **11m 23s** | 7.71 GiB |
| Ultra · 848 × 480 | UniPC2 · 8 | 9m 38s | 12m 30s | 7.71 GiB |
| Ultra · 848 × 480 | Ludicrous · 6 | 7m 16s | 10m 08s | 7.71 GiB |
| Fast · 848 × 480 | UniPC2 · 8 | 9m 38s | 10m 35s | 6.19 GiB |
| Fast · 848 × 480 | Ludicrous · 6 | 7m 16s | 7m 35s | 6.18 GiB |

**At the Ultra default, Ludicrous saved 2m 04s overall (15.4%) and cut sampling time by 21.4%.** Refinement itself took about 101 seconds for either sampler. Both showed some blurring in fast punches. Changing the base size can change the action even with the same seed.

The 896 × 512 runs used fresh samples, Ludicrous first. Each Ultra pass loaded the verified unrefined samples in a separate process. The 848 × 480 Ultra passes reused the Fast samples before FILM. Totals add measured prompt encoding, sampling, finishing and MP4 export. They exclude startup, file prefetch and diagnostic saves. Prompt encoding and file caching varied between runs, particularly in Fast mode. VRAM is peak active PyTorch allocation. Leave room for other GPU memory use. These are single examples.

### Three modes on the lake prompt

The default example ran with UniPC2, 896 × 512, seed 42 and a three-second request. Fast and Ultra shared the same sampled latents. Quality used a separate native 25 fps run.

| Mode | Output | Total |
|---|---|---:|
| Fast · Google FILM | 896 × 512 | 9m 26s |
| Quality · native | 896 × 512 | 13m 48s |
| Ultra · MAGI-2 refiner | 1920 × 1080 | 11m 18s |

## Sampler benchmark

One complete run per sampler on the Windows machine above. Both used the same W3A8 checkpoint, identical prompt embeddings, seed 42 and exact sampling with video shift 7 and audio shift 3. A 3-second request at 864 × 480 and 25 fps produced 78 frames (3.12 seconds) with 44.1 kHz stereo audio in each run.

| Sampler | Steps | Sampling | Total | Peak active VRAM | Peak process RAM |
|---|---:|---:|---:|---:|---:|
| **UniPC2 BH2 LogSNR** | **8** | **12m 17.6s** | **12m 33.5s** | 7.92 GiB | 18.11 GiB |
| Euler | 16 | 24m 38.9s | 24m 54.9s | 7.90 GiB | 18.15 GiB |

**UniPC2 cut sampling time by 50.1%** and saved about 12 minutes 21 seconds overall. Both averaged about 92 seconds per step. The speedup came from running half as many steps.

**Compare the results.** Download [comparison.html](benchmarks/comparison.html) using GitHub’s **Download raw file** button or open it from the extracted ZIP. Both AI-generated videos and their audio tracks are embedded. Open it in a browser, switch between side-by-side and split view, step through frames and choose which clip to hear. [Timing data and per-step measurements](benchmarks/results.json) are available as JSON.

> A single drop of water lands on a still blue lake at sunrise. The camera follows the widening ripples. Soft wind and distant birds.

The two clips look similar in this scene. At 0.32 seconds, Euler already shows a splash ring. UniPC2 keeps the drop rounded for one extra frame. The sun’s reflection is brighter in UniPC2. Both soundtracks include the splash and distant birds. This single test says little about fast action, faces, dialogue or image references.

<details>
<summary>Measurement method and reproduction</summary>

1. Use the app’s default lake prompt and settings. Keep **References** off. Select **Euler** and run once. Switch **Sampler** to **UniPC2 BH2 LogSNR (8 steps)** and run again with seed 42. Each benchmark run used a fresh process with ComfyUI Desktop’s CUDA allocator.
2. Both runs used a 12 GiB RAM cache limit, zero dedicated GPU weight cache and two cached expert layers. The benchmark explicitly matched UniPC2’s RAM limit to Euler’s because automatic sizing would have lowered it to 11 GiB. The release preserves Atomic’s automatic limits.
3. Sampling covers the sampler call, including setup and cleanup. Total time adds prompt encoding, decoding and MP4 export. It excludes application startup. Memory figures cover sampling. VRAM is peak active PyTorch allocation. RAM is the sampled peak resident size of the process. Neither measures all memory in use on the computer.

Drive throughput, free memory, prompt length and GPU load affect results. Atomic Chat’s [12 GB RTX 5070 benchmark](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/tree/b0d7d29b01dca3b51b0d142522d884532cea11e3/benchmarks/rtx-5070-q3) used a different Linux CUDA executable.

</details>

## 12-reference benchmark

The RTX 4070 Ti SUPER (16 GB VRAM, 64 GB RAM) completed one generation with **all 12 slots filled** using Atomic W3A8 and 8-step UniPC2. The run used the same lake prompt, seed 42 and 864 × 480 output at 25 fps as the earlier sampler test. Both produced 78 frames and stereo audio.

| Input | Tokens | Encoding | Sampling | Total | Peak sampling VRAM |
|---|---:|---:|---:|---:|---:|
| Prompt only, earlier run | 32,565 | 7.8s | 12m 17.6s | 12m 33.5s | 7.92 GiB |
| 8 images, 2 videos, 2 audio clips | 42,610 | 18.4s | 16m 12.1s | 16m 42.3s | 9.69 GiB |

The 12-reference run took **4m 08.8s longer overall**. Atomic automatically reduced the requested 12 GiB RAM cache to 3 GiB, so no expert layers stayed cached. The earlier run used 12 GiB and cached two layers. The time difference reflects both the references and the changed cache. VRAM measures active PyTorch allocations during sampling. Total time includes encoding, sampling, decoding and export, excluding startup and uploads. [See the measurements](benchmarks/references.json).

The first attempt used the original Wan reference sizes and reached 88,144 tokens. Windows reported about 6.1 GiB of shared GPU memory for the process. We stopped that attempt before layer 10 of the first step. With the app’s visual budget, Wan encoded the stills at 560 × 320 and the video inputs at 368 × 208. The 864 × 480 output setting stayed the same. A Windows snapshot near step 5 showed 11.94 GiB dedicated and 1.09 GiB shared for the benchmark process. These are point-in-time readings and include allocations outside active PyTorch tensors.

**Test media.** The eight stills came from frames 1, 10, 27 and 49 (zero-based) of each [lake clip](benchmarks/comparison.html). Each clip also supplied its first two seconds as MP4 and WAV. The Euler video used its own sound, and the UniPC2 video was muted. The encoder saw three audio tracks in total. We kept the original prompt without numbered tags to measure the workload. This test confirms a completed render with these inputs. It does not establish how closely the model follows twelve distinct subjects, voices or movements.

**Output check.** The render showed a water drop and ripples at sunrise. We saw texture artifacts in the background and heard a much louder soundtrack than in the prompt-only clip. For a new scene, start with the fewest files that describe it well and check the audio level before playback.

## Upgrading an existing installation

**Upgrading from the 12-reference release?** Keep the patched Atomic node pack if it is already on the pinned revision. Replace **both** extension folders and the app JSON. The progress panel now reads the job’s actual step count, including the six-step preset. The new app requires the mode sampler and decoder. Back up edited workflows separately. The [optional model commands](#optional-models) let you install only the features you need.

Keep your existing W3A8 weights, encoder and decoders. UniPC2 needs no extra checkpoint or LoRA. Save any custom workflows under separate names and stop ComfyUI before updating.

1. Extract the latest ZIP and run [step 1](#1-locate-your-comfyui-instance) to set the PowerShell variables. Check that your Atomic checkout matches the revision in [step 2](#2-install-the-atomic-node-pack).
2. Run [step 3](#3-apply-the-windows-and-unipc2-patches). It skips patches already installed on the pinned version.
3. Update the [progress panel](#4-add-the-app-progress-bar) if you use it, then install the [sampler nodes](#5-install-the-magi-2-app-nodes). Move older copies of these extension folders outside `custom_nodes` first.
4. Restart ComfyUI, refresh the frontend and open the **new** JSON files from `workflows/`. Existing saved workflows keep their own settings. If you only see the old controls, check which workflow you opened.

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
$UniPC = Join-Path $Kit 'patches\unipc2.patch'
$Rev = 'b0d7d29b01dca3b51b0d142522d884532cea11e3'

foreach ($Path in @($Py, $Models, $Patch, $UniPC, (Join-Path $Comfy 'main.py'))) {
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

### 3. Apply the Windows and UniPC2 patches

The [attention patch](patches/windows-attention.patch) retains Flash Attention on supported builds. On Windows builds without that operator, it uses PyTorch’s memory-efficient attention and trims padded log-sum-exp rows. The [UniPC2 patch](patches/unipc2.patch) adds the solver and routes its paired video and audio updates through Atomic’s existing Triton loop. Both patches target the pinned revision above.

```powershell
if ((git -C "$Node" rev-parse HEAD) -ne $Rev) { throw 'Check the Atomic revision in step 2.' }
foreach ($File in @($Patch, $UniPC)) {
    git -C "$Node" apply --reverse --check --quiet "$File"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Already applied $File"
        continue
    }
    git -C "$Node" apply --check "$File"
    if ($LASTEXITCODE -ne 0) { throw "Patch check failed for $File. Check the revision and local edits." }
    git -C "$Node" apply "$File"
    if ($LASTEXITCODE -ne 0) { throw "Could not apply $File" }
}
& $Py -s "$Kit\tools\check_attention.py" "$Node"
```

Expect two `PASS` lines from the attention test. It uses the GPU without loading model weights. The log may still say `Flash H8` when the fallback runs.

### 4. Add the app progress bar

The optional [progress extension](extensions/ComfyUI-MAGI2-Progress) shows sampling progress above **Run**. To update it, move the previous `ComfyUI-MAGI2-Progress` folder outside `custom_nodes` while ComfyUI is stopped.

```powershell
$ProgressSource = Join-Path $Kit 'extensions\ComfyUI-MAGI2-Progress'
$ProgressDest = Join-Path $Comfy 'custom_nodes\ComfyUI-MAGI2-Progress'
if (Test-Path -LiteralPath $ProgressDest) { throw 'Back up the old progress extension outside custom_nodes first.' }
Copy-Item -LiteralPath $ProgressSource -Destination $ProgressDest -Recurse -ErrorAction Stop
```

The sampling counter uses the running job’s progress total. For example, halfway through sampling you should see **Step 3 of 6** for Ludicrous, **Step 4 of 8** for UniPC2 or **Step 8 of 16** for default Euler. The percentage applies to the current stage. The panel also labels FILM interpolation, Ultra refinement, decoding and saving.

### 5. Install the MAGI-2 app nodes

**Required for both workflows**, including prompt-only use. Copy the entire [extension folder](extensions/ComfyUI-MAGI2-References), including `web`, `ultra.py` and `_alisson`. It supplies the prompt, reference, sampler and mode nodes. The bundled backend is private to this extension and needs no separate Alisson custom node.

```powershell
$RefSource = Join-Path $Kit 'extensions\ComfyUI-MAGI2-References'
$RefDest = Join-Path $Comfy 'custom_nodes\ComfyUI-MAGI2-References'
if (Test-Path -LiteralPath $RefDest) { throw 'Back up the old reference extension outside custom_nodes first.' }
Copy-Item -LiteralPath $RefSource -Destination $RefDest -Recurse -ErrorAction Stop
Get-Item -LiteralPath "$RefDest\__init__.py", "$RefDest\web\references.js", "$RefDest\web\ultra.js", "$RefDest\ultra.py", "$RefDest\_alisson\backend\refiner.py", "$Node\backend\unipc_rf.py"
```

If your base models are already installed, choose any [optional features](#optional-models) or continue to [First run](#first-run).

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

### Optional models

Skip this section for prompt-only Quality with UniPC2 or Euler. The [base checker](tools/models.py) still covers only the 57 required files. All modes share the same Atomic W3A8 model.

Run the commands you need in the PowerShell session from [step 1](#1-locate-your-comfyui-instance). The [optional installer](tools/optional_models.py) uses pinned Hugging Face revisions, checks SHA-256 and preserves existing files. If a check fails, inspect the file and move it aside before downloading again.

```powershell
# Fast
& $Py -s "$Kit\tools\optional_models.py" download fast --models "$Models"
# Ultra
& $Py -s "$Kit\tools\optional_models.py" download ultra --models "$Models"
# Ludicrous with any mode
& $Py -s "$Kit\tools\optional_models.py" download ludicrous --models "$Models"
```

For an offline check, list just the features you installed. For example, to check Ultra with Ludicrous, run `& $Py -s "$Kit\tools\optional_models.py" check ultra ludicrous --models "$Models"`. Restart ComfyUI and refresh the frontend once the files are in place.

| Feature | Source | Installed path under `$Models` |
|---|---|---|
| Fast | [Google FILM FP16 via Comfy-Org](https://huggingface.co/Comfy-Org/Frame-Interpolation/blob/main/frame_interpolation/film_net_fp16.safetensors) | `frame_interpolation/film_net_fp16.safetensors` |
| Ultra | [Alisson’s INT8 refiner](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/magi2_refiner/magi2_refiner_int8_convrot.safetensors) | `diffusion_models/magi2_refiner/magi2_refiner_int8_convrot.safetensors` |
| Ultra | [Refiner distillation LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/loras/magi2_refiner_distill_1step_lora.safetensors) | `loras/magi2_refiner_distill_1step_lora.safetensors` |
| Ludicrous | [RadixArk MAGI-2 Ludicrous Preview](https://huggingface.co/RadixArk/MAGI-2-Ludicrous-Preview) · 1.23 GB | `loras/magi2_ludicrous_atomic.safetensors` after conversion |

Fast needs ComfyUI’s built-in Frame Interpolation nodes. Ultra works independently of FILM. Ludicrous requires Triton and W3A8. Leave the manual LoRA selector **Off** when using the preset. It applies the converted adapter automatically. Allow space for the original and converted files during installation.

**Already downloaded the [original BF16 LoRA](https://huggingface.co/RadixArk/MAGI-2-Ludicrous-Preview/blob/main/magi2_ludicrous_preview_lora_bf16.safetensors)?** Supply its path to convert it locally. Renaming the original file alone will fail. The converter checks the original hash, adapts tensor names and dimensions for Atomic, copies the tensor data unchanged and verifies the result.

```powershell
& $Py -s "$Kit\tools\optional_models.py" download ludicrous --models "$Models" --lora-source "$HOME\Downloads\magi2_ludicrous_preview_lora_bf16.safetensors"
```

### Using references

Leave **References** off for prompt-only generation. Turn it on in **MAGI-2** to mix up to **12 references** in any order. The regular five-node graph still uses text input.

| Type | Maximum | Accepted files | Guidance |
|---|---:|---|---|
| Images | 8 | PNG, JPEG, WebP | Use a character, object or setting as a visual guide. |
| Videos | 2 | MP4, MOV, WebM, MKV | Each clip can guide motion and camera work. Uncheck **Use video audio if present** to ignore that clip’s soundtrack. |
| Standalone audio | 2 | WAV, FLAC, MP3, M4A, OGG, AAC | Use a sound as a reference for the generated audio. |

A video with sound uses **one** slot. Its soundtrack leaves both standalone audio slots available. Video and audio clips should each be 2–30 seconds long. Start with 2 seconds. Large or long files can still exhaust memory. Browser previews depend on codec support. Try H.264 MP4 and WAV if needed.

1. Click **+ Add Reference** to choose one or more files, or drop them on that button. **All types** lets you mix formats. Change the filter to pick a specific type.
2. Wait for the upload to finish. Check the numbered cards. Click the card heading to replace a file or **×** to remove it. Removing a file renumbers later cards, so check any affected prompt tags. The player volume affects preview playback only.
3. Write one prompt using the displayed numbers from `ref_1` to `ref_12`. For an image, a video and a recording in that order, try the example below. Use the same numbers for all media types.
4. Choose **Run**. Turning **References** off ignores the files and keeps the selection for later. Uploads stay in `ComfyUI/input/magi2-references/`. Clear the cards before sharing a saved app because it can contain filenames.

> Place the paper boat from ref_1 on a lake at dawn. Follow the slow camera movement in ref_2. Use the soft water sounds from ref_3 as the boat drifts past.

<details>
<summary>See the reference picker in ComfyUI</summary>

![Reference picker with image, video and audio previews](docs/references.png)

</details>

**Memory and detail.** The app shares a budget of 10,240 visual tokens across the Wan inputs, giving each video three times the budget of a still. It shrinks oversized reference frames before Wan encoding and preserves the clip timing. Output resolution, audio and the original files stay unchanged. Fewer references and shorter videos leave more detail per frame. The Qwen encoder still processes the original files, so downsize very large inputs if encoding runs out of memory. See the [12-reference benchmark](#12-reference-benchmark).

**Required models.** Audio uses the base EAR VAE and audio statistics. Only images and video need the additional [Wan2.2_VAE.pth](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/main/Wan2.2_VAE.pth) (about 2.8 GB). The 57-file checker covers the base setup only. Skip this download if the file is already in `models/vae/`.

```powershell
& $Py -s -c "import sys; from huggingface_hub import hf_hub_download; print(hf_hub_download('Wan-AI/Wan2.2-TI2V-5B', 'Wan2.2_VAE.pth', local_dir=sys.argv[1]))" "$Models\vae"
if ($LASTEXITCODE -ne 0) { throw 'Wan download failed.' }
$WanHash = (Get-FileHash -LiteralPath "$Models\vae\Wan2.2_VAE.pth" -Algorithm SHA256).Hash
if ($WanHash -ne '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36') { throw 'Unexpected Wan file. Check the published SHA256 before use.' }
```

## First run

1. Start or fully restart ComfyUI. Check the startup log for a successful import of `ComfyUI-MAGI2-Atomic`.
2. For the form, open `workflows/MAGI-2.app.json` in ComfyUI. To keep it in **Apps**, save it with **App** as the opening mode. Alternatively, on a standard single-user installation, copy the file into `ComfyUI/user/default/workflows/` with its `.app.json` extension intact and refresh the Apps panel. On older frontends use the regular graph.
3. For the node graph, drag `workflows/MAGI-2-Q3-Windows.json` onto the canvas. Replace the sample text in **Text prompt**. The decoder feeds images, audio and FPS into **Create Video** automatically.
4. For a first app run use **Quality**, **UniPC2 BH2 LogSNR (8 steps)**, **3 seconds**, and one prompt. The editable graph can run at 640 × 352 and 12.5 fps. Choose **Euler** for the original 16 steps. Only Euler uses the editable **Euler steps** field. A line containing `---` separates prompts into a batch and increases resource use.
5. Click **Run**. The first run may compile Triton kernels. Find the result in the app or ComfyUI’s output directory. The app uses `video/MAGI-2/` and the graph uses `video/Atomic/`.

**Example prompt**

> A paper boat drifts across a rain puddle at sunrise. The camera tracks it at water level as a drop lands beside it and sends ripples across the reflection. Soft rain and distant birds.

Choose multiples of 16 for both dimensions. Swap 864 × 480 to 480 × 864 for portrait. Increasing area, duration or FPS increases the number of tokens. Keep the seed fixed when comparing prompts and change it to try another variation.

### Graph settings

| Setting | Value | Reason |
|---|---|---|
| Sampler | UniPC2 BH2 LogSNR (8 steps) | Choose Ludicrous for 6 steps with its adapter, or Euler for the editable count (16 by default). |
| Text encoder | `auto` | Selects the Qwen3.5-27B W4A8 file when present |
| `standalone_w4a8` | Off | Runs Qwen inside ComfyUI |
| Model and engine | `magi2_w3a8` and `Triton` | Uses the local Q3 weights without the Linux native executable |
| RAM / VRAM / pinned caches | 12 / 0 / 0 GiB | The sampler can lower the RAM cache based on free memory. Zero VRAM cache still uses GPU memory for computation. |
| LoRA | Off | The Ludicrous preset manages its own adapter. |
| Video / audio decoders | `turbo_vae` / `ear_vae` | Produces synchronized frames and stereo audio |

## Troubleshooting

| Symptom | What to check |
|---|---|
| Missing `Magi2AppModeSampler`, `Magi2AppModeDecode`, `Magi2AppSampler` or `Magi2AppEncode` | Replace the whole extension from step 5, restart ComfyUI and open the new workflow. |
| Ludicrous shows 16 steps in the panel | Replace the progress extension in step 4 and hard-refresh with Ctrl+F5. The graph’s Euler field stays at 16. Check the log for `steps=6` and 288 loaded modules. |
| Missing FILM, refiner or Ludicrous file | Run the [optional model checker](#optional-models) for that feature. For Ludicrous, use the converted file. For Ultra, install both files. |
| Ultra still starts at 480p | Reopen the new app and switch from Quality to Ultra, or enter 896 × 512 manually. Check that `web/ultra.js` is installed. |
| Missing UniPC2 patch or `unipc_rf` | Check the Atomic revision and rerun step 3 in the active installation. Restart the backend. |
| Missing `AtomicMagi2Encode`, `AtomicMagi2Sampler` or `AtomicMagi2Decode` | Check the installed pack name, its import traceback, the Python executable and `pip check`. The separate upstream `MAGI2W4A8*` workflow uses different nodes. |
| `USE_FLASH_ATTENTION was not enabled for build` | Run the attention test against the node folder actually loaded, then restart the backend. Reloading the frontend alone leaves the previous Python code active. |
| Patch check fails | Run `git -C "$Node" apply --reverse --check "$Patch"`. Success usually means it is already applied. If both checks fail, check the commit and local edits. Avoid forcing the patch onto a different revision. |
| `No Qwen3.5-27B text encoder found` | Check the 18.25 GB file in `text_encoders`. A tokenizer folder alone or another Qwen size cannot replace it. |
| Missing model, tokenizer, audio stats or decoder | Run the model checker. Verify the exact folder names and look for duplicate nested directories. The EAR file goes inside `pretrained_weight`. |
| `Missing magi-denoise` | Choose `Triton` in the sampler. The Native options expect a separate compiled program. |
| Triton compilation fails | Check the NVIDIA driver, CUDA-enabled PyTorch and [Triton Windows compatibility notes](https://github.com/triton-lang/triton-windows). The portable distribution may need Python development headers and libraries. |
| Out of memory or very slow runs | Start with one short clip, 640 × 352 at 12.5 fps, close other GPU jobs, and confirm that the shards are on fast storage. Lower the RAM cache if system memory is tight. |
| The app opens as a graph | Keep the `.app.json` suffix. Select App mode or import the normal workflow on a frontend without Apps. |
| No **+ Add Reference** button | Open the updated app, enable **References** and check that the extension’s Python and JavaScript files are both from this release. Restart ComfyUI and refresh the browser. |
| Missing reference or wrong tag | Use a single prompt. Check the numbered cards after removing a file. Saved selections require files in this ComfyUI installation’s input directory. |
| Progress panel missing | Check for `custom_nodes/ComfyUI-MAGI2-Progress/__init__.py` and `web/magi-progress.js` inside that folder. Restart the backend, refresh the frontend and open App mode. The panel uses the App layout in frontend 1.62.3. Other versions may change it. |
| Progress stays on Ready | Launch the run from this ComfyUI session. The panel uses workflow IDs in live ComfyUI events. Older servers or a lost connection can prevent updates. Check the queue before running again. |

### Updates and rollback

Keep a backup before updating the Atomic checkout. Updates can overwrite the patched files. Rerun step 3 after restoring the supported revision.

To switch back to 16 steps, select **Euler**. To remove the UniPC2 code as well, stop ComfyUI, back up any edits, and reverse the sampler patch. This leaves the Windows attention fix in place.

```powershell
git -C "$Node" apply --reverse --check "$UniPC"
if ($LASTEXITCODE -ne 0) { throw 'Inspect local changes before reverting.' }
git -C "$Node" apply --reverse "$UniPC"
```

After reversal, select Euler before running. To restore the upstream attention behavior separately, repeat the two Git commands with `$Patch` in place of `$UniPC`. Windows builds without Flash Attention need the fallback.

## Credits and modifications

This independent community integration uses [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2), [Atomic Chat’s quantization](https://huggingface.co/AtomicChat/MAGI-2-W3A8) and [Atomic’s ComfyUI nodes](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic), based on [Alisson Anjos’ MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI). Thanks to the Qwen, TurboVAED, EAR VAE, ComfyUI and Triton contributors.

- The graph adapts [Atomic’s single-clip Q3 example](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/blob/b0d7d29b01dca3b51b0d142522d884532cea11e3/benchmarks/rtx-5070-q3/workflow.json) to ComfyUI’s editable graph format with Triton, in-process encoding, Windows cache settings and explicit video links.
- The UniPC2 patch adds [Alisson Anjos’ solver](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/a79a0ca5eb4339a11a14d3ae09f01cd1c369d10e/backend/unipc_rf.py) unchanged as `backend/unipc_rf.py`. It modifies `backend/pipeline.py` to use independent per-clip video and audio histories with the existing Atomic kernels. Both JSON workflows use the new sampler selector.
- The app adds labeled controls, a different prompt and a three-second preset. The reference extension adapts Atomic’s Triton sampler to pass ordered media groups to Qwen and the visual and audio encoders, following [Alisson’s reference workflow](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/r2v_low_vram.json). The Windows attention patch modifies `backend/attention.py` as described above. The checker and manifest are installation aids.
- The Ultra integration uses [Alisson Anjos’ backend at 76bf0c7](https://github.com/alisson-anjos/MAGI-2-ComfyUI/tree/76bf0c77f33bd3f07dcc9b5f0f998e71f6d14f54/backend). The vendored Python code and licensing files are in [`_alisson`](extensions/ComfyUI-MAGI2-References/_alisson). The integration supplies its own node wrapper, size selection, cropping and audio alignment. Compiled kernels and checkpoints are excluded.
- Fast uses [Google FILM](https://github.com/google-research/frame-interpolation) through ComfyUI. The six-step preset uses [RadixArk’s preview](https://huggingface.co/RadixArk/MAGI-2-Ludicrous-Preview) with a local header conversion for Atomic.
- The optional progress panel reads ComfyUI execution events without changing the sampler or the saved workflow.
- The offline benchmark viewer embeds the two AI-generated lake clips. The package contains no model weights, private prompts, ComfyUI installation or compiled sampler. Model sources and their own terms remain with their respective publishers. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [upstream changes](https://github.com/AtomicBot-ai/ComfyUI-MAGI2-Atomic/blob/b0d7d29b01dca3b51b0d142522d884532cea11e3/CHANGES.md).
