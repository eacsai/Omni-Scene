# Omni-Scene* Panoramic Baseline (`panoramic-baseline` branch)

This branch provides the clean, portable **Omni-Scene\*** panoramic adaptation used as the two-view (`V=2`) baseline in **CylinderSplat / CylinderSplat+** at `160×320`, `256×512`, and `512×1024`. It lets you train from scratch or evaluate our six MIT-licensed retrained checkpoints (`MP3D` and `360Loc` × three resolutions) hosted on Hugging Face ([`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat)).

> **Upstream attribution.** Omni-Scene was introduced by Dongxu Wei, Zhiqi Li, and Peidong Liu ([`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene), MIT License). The underlying 3D Gaussian rasteriser extensions derive from Inria GRAPHDECO's 3D Gaussian Splatting codebase.

**Contents:** [1. Environment](#1-clone--environment) · [2. Checkpoints & data](#2-checkpoints--data-on-eacsaicylindersplat) · [3. Evaluation](#3-evaluation-commands) · [4. Training](#4-training-commands) · [5. Outputs](#5-outputs--qualitative-visualizations) · [6. Tests](#6-cpu-tests)

---

## 1. Clone & Environment

```bash
git clone -b panoramic-baseline https://github.com/eacsai/Omni-Scene.git
cd Omni-Scene
```

This branch uses the same PyTorch + `mmengine` / `mmdet` / `mmdet3d` + `accelerate` + `safetensors` + panoramic `diff-gaussian-rasterization` environment as [`wangqww/CylinderSplat`](https://github.com/wangqww/CylinderSplat) (see the CylinderSplat README for environment installation).

If you only need to install the Python packages into an existing CUDA PyTorch environment:

```bash
pip install mmengine mmdet mmdet3d accelerate safetensors einops jaxtyping \
    lpips scikit-image torchmetrics imageio plyfile opencv-python matplotlib pillow
# Install the panoramic diff-gaussian-rasterization extension (same as CylinderSplat)
```

The DINO ResNet-50 image backbone is read from `pretrained/dino_resnet50_pretrain.pth` (path set in every config); it is only needed for training, because the released `model.safetensors` already contain the backbone weights.

---

## 2. Checkpoints & Data on `eacsai/CylinderSplat`

### 2.1 The six MIT checkpoints

All six checkpoints are `model.safetensors` files (`769` tensors, `371 MB` each, strict `769/769` load) under `checkpoints/baselines/` of the Hugging Face **dataset** repo [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat). Metrics are `WS-PSNR / SSIM / LPIPS / PCC` (see [Section 3](#3-evaluation-commands) for the commands that produce them).

| HF path (`checkpoints/baselines/...`) | Config (`configs/OmniScene/`) | Step | All views | `--novel-only` |
|---|---|---|---|---|
| `omniscene_mp3d_160x320/model.safetensors` | `omni_gs_160x320_mp3d.py` | 27000 | `24.47 / 0.831 / 0.147 / 0.862` | `23.42 / 0.794 / 0.170 / 0.874` |
| `omniscene_mp3d_256x512/model.safetensors` | `omni_gs_256x512_mp3d.py` | 12500 | `25.11 / 0.844 / 0.162 / 0.859` | `23.92 / 0.808 / 0.188 / 0.872` |
| `omniscene_mp3d_512x1024/model.safetensors` | `omni_gs_512x1024_mp3d.py` | 10000 | `24.44 / 0.859 / 0.238 / 0.860` | `22.84 / 0.819 / 0.267 / 0.879` |
| `omniscene_loc360_160x320/model.safetensors` | `omni_gs_160x320_360Loc.py` | 21000 | `22.87 / 0.745 / 0.182 / 0.841` | `21.94 / 0.701 / 0.226 / 0.842` |
| `omniscene_loc360_256x512/model.safetensors` | `omni_gs_256x512_360Loc.py` | 10840 | `24.26 / 0.761 / 0.166 / 0.846` | `22.71 / 0.708 / 0.219 / 0.847` |
| `omniscene_loc360_512x1024/model.safetensors` | `omni_gs_512x1024_360Loc.py` | 16250 | `23.58 / 0.736 / 0.276 / 0.847` | `21.67 / 0.665 / 0.330 / 0.847` |

- **MP3D** rows: MP3D / Replica / Residential two-view test sets, `n=71` scenes; all views = targets `[0, 1, 2]`, `--novel-only` = middle view `[1]`.
- **360Loc** rows: `atrium`, `n=500` samples (`--times-per-scene 100`); all views = targets `[0, 1, 2, 3]`, `--novel-only` = interior views `[1, 2]`.
- `WS-PSNR` is the weighted-to-spherical PSNR; `PCC` is the Pearson correlation of predicted vs. Depth-Anything depth.

### 2.2 Download checkpoints and evaluation data

```bash
pip install huggingface_hub
# Optional mirror: export HF_ENDPOINT=https://hf-mirror.com
python - <<'EOF'
from huggingface_hub import hf_hub_download

for path in (
    "checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_mp3d_256x512/model.safetensors",
    "checkpoints/baselines/omniscene_mp3d_512x1024/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_256x512/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_512x1024/model.safetensors",
    "eval/pano_grf_evalsets_images.tar",   # 0.3 GB
    "eval/pano_grf_evalsets_depth.tar",    # 2.2 GB
    "eval/360Loc_atrium_images.tar",       # 5.7 GB
    "eval/360Loc_atrium_depth.tar",        # 11.4 GB
    "SHA256SUMS",
):
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

# Extract evaluation data into datasets/pano_grf and datasets/360Loc
mkdir -p datasets/pano_grf datasets/360Loc
tar -xf hf_data/eval/pano_grf_evalsets_images.tar -C datasets/pano_grf
tar -xf hf_data/eval/pano_grf_evalsets_depth.tar  -C datasets/pano_grf
tar -xf hf_data/eval/360Loc_atrium_images.tar     -C datasets/360Loc
tar -xf hf_data/eval/360Loc_atrium_depth.tar      -C datasets/360Loc
```

Optional integrity check of the six checkpoints (SHA-256 values are listed in `SHA256SUMS` on the Hub):

```bash
cd hf_data && grep "checkpoints/baselines/omniscene_" SHA256SUMS | sha256sum -c - ; cd ..
```

> **Evaluation data layout.** The loaders resize on the fly (`LANCZOS`) from the native `512×1024` panoramas to the resolution in the config, so the same extracted `datasets/pano_grf` and `datasets/360Loc` folders serve all three resolutions. `datasets/pano_grf` must contain `png_render_test_1024x512_seq_len_3_*` folders; `datasets/360Loc` must contain `atrium/{mapping,query_360}/*360*`.

> **Precomputed depth archives.** The Omni-Scene\* pixel branch (`PixelGaussianOri` / `PixelGaussian360Loc`) takes precomputed UniK3D metric depth (`depth_metric.npy`) and confidence (`depth_conf.npy`) as context inputs, and PCC is computed against `depth_anywhere.png`. Extract both `*_images.tar` and `*_depth.tar` for exact reproduction. If any optional depth file is absent, the loaders emit a one-time warning and fall back to zero tensors so RGB evaluation still runs, but the numbers will differ.

### 2.3 Training data (only needed for training)

```bash
python - <<'EOF'
from huggingface_hub import hf_hub_download

paths = [f"train/pano_grf_train_unik3d.part{i:02d}.tar.xz" for i in range(10)]   # 146 GB in total
paths += [
    "train/pano_grf_train_depth_anywhere.tar",   # 3.4 GB
    "train/360Loc_train_unik3d.tar.xz",          # 17 GB
    "train/360Loc_train_depth_anywhere.tar",     # 0.5 GB (not read by training)
]
for path in paths:
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

for f in hf_data/train/pano_grf_train_unik3d.part*.tar.xz; do tar -xJf "$f" -C datasets/pano_grf; done
tar -xf  hf_data/train/pano_grf_train_depth_anywhere.tar   -C datasets/pano_grf
tar -xJf hf_data/train/360Loc_train_unik3d.tar.xz          -C datasets/360Loc
tar -xf  hf_data/train/360Loc_train_depth_anywhere.tar     -C datasets/360Loc
```

These archives hold only the UniK3D / Depth-Anything priors. The **training RGB images are not included**: download `pano_grf_lr.tar` (Matterport3D PanoGRF) and the 360Loc release as described in [PanSplat's Data Preparation](https://github.com/chengzhag/PanSplat?tab=readme-ov-file#-data-preparation) and extract them into the same `datasets/pano_grf` and `datasets/360Loc` folders. Training expects `datasets/pano_grf/png_render_train_1024x512_seq_len_3_m3d_dist_0.5/` and `datasets/360Loc/{concourse,hall,piatrium}/{mapping,query_360}/*360*`.

---

## 3. Evaluation Commands

Data roots default to `datasets/pano_grf` and `datasets/360Loc`, and can be overridden with `--data-root` or the environment variables `CYLINDERSPLAT_PANO_GRF` / `CYLINDERSPLAT_360LOC`. Select the GPU with `CUDA_VISIBLE_DEVICES`. Both scripts enforce **strict `769/769` checkpoint loading** and fail loudly on any missing, unexpected, or shape-mismatched key.

- `evaluate_mp3d_double.py`: all views `[0, 1, 2]` by default, `--novel-only` evaluates the middle view `[1]`.
- `evaluate_360Loc_double.py`: all views `[0, 1, 2, 3]` by default, `--novel-only` evaluates the interior views `[1, 2]`. The default is `--times-per-scene 10` (`50` samples); **pass `--times-per-scene 100` to reproduce the `n=500` numbers above.**

Pass `--no-save-vis` to skip PNG export (faster), or `--save-ply` to export Gaussian point clouds. Legacy `--output-dir <workdir> --load-from checkpoint-<step>` invocations are also supported.

### 3.1 `512×1024`

```bash
# MP3D / Replica / Residential: all views [0, 1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_512x1024 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_512x1024_all \
    --save-vis

# MP3D / Replica / Residential: novel view [1]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_512x1024 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_512x1024_novel \
    --novel-only \
    --save-vis

# 360Loc atrium: all views [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_512x1024 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_512x1024_all \
    --times-per-scene 100 \
    --save-vis

# 360Loc atrium: novel views [1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_512x1024 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_512x1024_novel \
    --times-per-scene 100 \
    --novel-only \
    --save-vis
```

### 3.2 `256×512`

```bash
# MP3D / Replica / Residential: all views [0, 1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_256x512 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_256x512_all \
    --save-vis

# MP3D / Replica / Residential: novel view [1]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_256x512 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_256x512_novel \
    --novel-only \
    --save-vis

# 360Loc atrium: all views [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_256x512 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_256x512_all \
    --times-per-scene 100 \
    --save-vis

# 360Loc atrium: novel views [1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_256x512 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_256x512_novel \
    --times-per-scene 100 \
    --novel-only \
    --save-vis
```

### 3.3 `160×320`

```bash
# MP3D / Replica / Residential: all views [0, 1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_160x320 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_160x320_all \
    --save-vis

# MP3D / Replica / Residential: novel view [1]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_160x320 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_160x320_novel \
    --novel-only \
    --save-vis

# 360Loc atrium: all views [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_160x320 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_160x320_all \
    --times-per-scene 100 \
    --save-vis

# 360Loc atrium: novel views [1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_160x320 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_160x320_novel \
    --times-per-scene 100 \
    --novel-only \
    --save-vis
```

---

## 4. Training Commands

`train_mp3d_double.py` and `train_360Loc_double.py` share one CLI (`--py-config`, `--data-root`, `--work-dir`, `--init-from`, `--resume-from`, `--batch-size`, `--grad-accum`, `--lr`, `--backbone-lr-scale`, `--max-epochs`, `--save-freq`, `--val-freq`, `--val-max-batches`, `--mixed-precision`, `--use-checkpoint`, `--lpips-checkpoint`, `--lpips-max-hw`, `--save-final`, `--seed`, ...; run with `--help` for the full list). The seed is `1111` everywhere. `--batch-size` is **per GPU**, so the global batch is `GPUs × batch-size × grad-accum`. `accelerate launch --config-file configs/accelerate/accel_4proc.yaml` starts 4 processes (override with `--num_processes N`).

### 4.1 Recipes of the released checkpoints

| Checkpoint | GPUs × `--batch-size` × `--grad-accum` (global) | `--lr` | Epochs | Steps (released) | Initialization |
|---|---|---|---|---|---|
| `mp3d_160x320` | config default (`batch_size_train=6` per GPU) | `1e-4` (config) | `10` (config cap) | 27000 | from scratch |
| `mp3d_256x512` | 4 × 4 × 1 (`16`) | `1.6330e-4` | `10` | 12500 (end of run) | from scratch |
| `mp3d_512x1024` | 8 × 2 × 1 (`16`) | `1.6330e-4` | `10` schedule (`12500` steps) | 10000 (saved checkpoint, epoch 8 of 10) | from scratch |
| `loc360_160x320` | config default (`batch_size_train=6` per GPU) | `1e-4` (config) | `10` (config cap) | 21000 | `--init-from` MP3D `160×320` |
| `loc360_256x512` | 4 × 3 × 1 (`12`) | `1.4142e-4` | `10` | 10840 (end of run) | `--init-from` MP3D `256×512` |
| `loc360_512x1024` | 4 × 1 × 2 (`8`) | `1.1547e-4` | `10` | 16250 (end of run) | from scratch (no `--init-from`) |

- `--lr` is the base learning rate of the cosine schedule (`500` warmup steps, floor `0.1×`); the image backbone uses `--backbone-lr-scale 0.1` of it. The `lr` values above follow `1e-4 × sqrt(global_batch / 6)`.
- `--max-epochs 10` is the same for every resolution; the step counts are `10 × steps per epoch` (`1250` steps per epoch for MP3D at global batch `16`).
- The `160×320` configs use their own defaults (`constant_with_warmup`, `1000` warmup steps, fp32, saved every `3000` steps), so the `160×320` commands pass `--mixed-precision no` (otherwise the bf16 of `accel_4proc.yaml` takes over). The released `160×320` checkpoints are the steps listed above; the original launch logs of these two older runs are not part of this release, so their GPU count is not fixed. If you have a different number of GPUs, scale `--lr` with the same square-root rule.
- To keep a global batch of `16` on fewer GPUs, trade `--batch-size` for `--grad-accum`, for example `4` GPUs × `--batch-size 2` × `--grad-accum 2` for `512×1024`.
- 360Loc fine-tuning uses `--init-from <dir or model.safetensors>`: it loads the MP3D weights strictly (`769/769`) and starts a fresh optimizer and scheduler (`--resume-from` instead restores a full Accelerate state; the two flags are mutually exclusive).
- The commands below write checkpoints to `workdirs/<run>/checkpoint-<step>/model.safetensors` plus a `latest` link, which you can pass directly to `--init-from` or `--ckpt`.

### 4.2 `160×320`

```bash
# MP3D
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --data-root datasets/pano_grf \
    --work-dir workdirs/mp3d_160x320 \
    --mixed-precision no \
    --save-final

# 360Loc, fine-tuned from the MP3D 160x320 weights
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --data-root datasets/360Loc \
    --work-dir workdirs/loc360_160x320 \
    --init-from workdirs/mp3d_160x320/latest \
    --mixed-precision no \
    --save-final
```

### 4.3 `256×512` (4 GPUs)

```bash
# MP3D (global batch 16, 12500 steps)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_mp3d.py \
    --data-root datasets/pano_grf \
    --work-dir workdirs/mp3d_256x512 \
    --batch-size 4 --grad-accum 1 \
    --lr 1.6330e-4 --backbone-lr-scale 0.1 \
    --max-epochs 10 \
    --save-freq 2500 --val-freq 2500 --val-max-batches 50 \
    --mixed-precision bf16 --use-checkpoint false --lpips-checkpoint true \
    --seed 1111 --save-final

# 360Loc, fine-tuned from the MP3D 256x512 weights (global batch 12, 10840 steps)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_256x512_360Loc.py \
    --data-root datasets/360Loc \
    --work-dir workdirs/loc360_256x512 \
    --init-from workdirs/mp3d_256x512/latest \
    --batch-size 3 --grad-accum 1 \
    --lr 1.4142e-4 --backbone-lr-scale 0.1 \
    --max-epochs 10 \
    --save-freq 2168 --val-freq 2168 --val-max-batches 20 \
    --mixed-precision bf16 --use-checkpoint false --lpips-checkpoint false \
    --seed 1111 --save-final
```

### 4.4 `512×1024`

```bash
# MP3D: 8 GPUs x batch 2 (global batch 16, 12500-step schedule; the released checkpoint is step 10000)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml --num_processes 8 train_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_mp3d.py \
    --data-root datasets/pano_grf \
    --work-dir workdirs/mp3d_512x1024 \
    --batch-size 2 --grad-accum 1 \
    --lr 1.6330e-4 --backbone-lr-scale 0.1 \
    --max-epochs 10 \
    --save-freq 2500 --val-freq 2500 --val-max-batches 10 \
    --mixed-precision bf16 --use-checkpoint false --lpips-checkpoint false --lpips-max-hw 256,512 \
    --seed 1111 --save-final

# 360Loc: 4 GPUs x batch 1 x grad-accum 2 (global batch 8, 16250 steps), trained directly on 360Loc (no --init-from)
accelerate launch --config-file configs/accelerate/accel_4proc.yaml train_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_512x1024_360Loc.py \
    --data-root datasets/360Loc \
    --work-dir workdirs/loc360_512x1024 \
    --batch-size 1 --grad-accum 2 \
    --lr 1.1547e-4 --backbone-lr-scale 0.1 --warmup-steps 500 \
    --max-epochs 10 \
    --save-freq 350 --val-freq 1625 --val-batch-size 1 --val-max-batches 20 \
    --mixed-precision bf16 --use-checkpoint false --lpips-checkpoint true --lpips-max-hw 256,512 \
    --seed 1111 --save-final
```

To resume an interrupted run, repeat the same command with `--resume-from workdirs/<run>/checkpoint-<step>` (or `--resume-from latest`). Evaluate any checkpoint you trained with the commands of [Section 3](#3-evaluation-commands) by replacing `--ckpt` with `workdirs/<run>/checkpoint-<step>`.

---

## 5. Outputs & Qualitative Visualizations

Each evaluation writes to `<output-dir>/<ckpt-tag>/`:

- `metrics.json`: overall and per-scene `ws_psnr`, `psnr`, `ssim`, `lpips`, and `pcc` metrics, together with the config, resolution, checkpoint path, `769/769` load status, target views, and number of samples.
- `Batch_*_Sample_*.png`: stacked qualitative grids (ground-truth RGB, rendered RGB, predicted depth colormap, and GT depth colormap on MP3D).
- `views/<scene>/pred_v*.png` and `views/<scene>/gt_v*.png`: individual rendered and ground-truth panoramas at the evaluation resolution for side-by-side figure grids (pass `--no-save-vis` to skip writing PNGs, or `--save-ply` to export Gaussian point clouds).

---

## 6. CPU Tests

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -v tests/test_panoramic_highres.py
```
