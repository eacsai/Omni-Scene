<h1 align=center font-weight:100> [CVPR2025] <strong><i>Omni-Scene</i></strong>⚡️: Omni-Gaussian Representation for Ego-Centric Sparse-View Scene Reconstruction</h1>

<p align="center">
    <a href="weidongxu@westlake.edu.cn">Dongxu Wei</a>
    &nbsp;·&nbsp;
    <a href="lizhiqi49@westlake.edu.cn">Zhiqi Li</a>
    &nbsp;·&nbsp;
    <a href="https://ethliup.github.io/">Peidong Liu*</a>
    <h3 align="center"><a href="https://arxiv.org/abs/2412.06273">Paper</a> | <a href="https://wswdx.github.io/omniscene">Project Page</a> </h3>
  </p>

This as an official implementation of our CVPR 2025 paper 
[**Omni-Scene**: Omni-Gaussian Representation for Ego-Centric Sparse-View Scene Reconstruction](https://wswdx.github.io/omniscene), based on the [mmdet3d](https://github.com/open-mmlab/mmdetection3d) framework and [accelerate](https://github.com/huggingface/accelerate) library.
In this repository, we provide our code, along with our pre-processed nuScenes dataset, which is specially reformulated for ego-centric scene reconstruction.

<div align="center">
  <img src="assets/figures/omniscene.jpg" alt=""  width="1100" />
</div>

## Panoramic Baseline (`panoramic-baseline` branch)

This branch adapts [**Omni-Scene**](https://github.com/WU-CVGL/Omni-Scene) (MIT License) for two-view (`V=2`) equirectangular panoramic novel view synthesis on **Matterport3D / Replica / Residential** (`n=71`) and **360Loc** (`atrium`, `n=500`) at **`160×320`**, **`256×512`**, and **`512×1024`**, used as the **Omni-Scene\*** baseline in [CylinderSplat / CylinderSplat+](https://github.com/wangqww/CylinderSplat). Everything below (and the longer guide in [`README_PANORAMIC.md`](README_PANORAMIC.md), which also covers the environment, the training-data archives, and the output layout) reproduces all six MIT checkpoints hosted on Hugging Face [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat).

```bash
git clone -b panoramic-baseline https://github.com/eacsai/Omni-Scene.git
cd Omni-Scene
```

Environment: same PyTorch + `mmengine` / `mmdet` / `mmdet3d` + `accelerate` + `safetensors` + panoramic `diff-gaussian-rasterization` setup as [`wangqww/CylinderSplat`](https://github.com/wangqww/CylinderSplat); see [`README_PANORAMIC.md`](README_PANORAMIC.md#1-clone--environment).

### Checkpoints (six MIT checkpoints)

All six checkpoints are `model.safetensors` files (`769` tensors, `371 MB` each, strict `769/769` load) under `checkpoints/baselines/` of the Hugging Face **dataset** repo [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat). Metrics are `WS-PSNR / SSIM / LPIPS / PCC` (the evaluation commands below produce them).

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

### Download checkpoints and evaluation data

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

### Evaluation commands

Data roots default to `datasets/pano_grf` and `datasets/360Loc`, and can be overridden with `--data-root` or the environment variables `CYLINDERSPLAT_PANO_GRF` / `CYLINDERSPLAT_360LOC`. Select the GPU with `CUDA_VISIBLE_DEVICES`. Both scripts enforce **strict `769/769` checkpoint loading** and fail loudly on any missing, unexpected, or shape-mismatched key.

- `evaluate_mp3d_double.py`: all views `[0, 1, 2]` by default, `--novel-only` evaluates the middle view `[1]`.
- `evaluate_360Loc_double.py`: all views `[0, 1, 2, 3]` by default, `--novel-only` evaluates the interior views `[1, 2]`. The default is `--times-per-scene 10` (`50` samples); **pass `--times-per-scene 100` to reproduce the `n=500` numbers above.**

Pass `--no-save-vis` to skip PNG export (faster), or `--save-ply` to export Gaussian point clouds. Legacy `--output-dir <workdir> --load-from checkpoint-<step>` invocations are also supported.

#### `512×1024`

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

#### `256×512`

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

#### `160×320`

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

### Training commands

`train_mp3d_double.py` and `train_360Loc_double.py` share one CLI (`--py-config`, `--data-root`, `--work-dir`, `--init-from`, `--resume-from`, `--batch-size`, `--grad-accum`, `--lr`, `--backbone-lr-scale`, `--max-epochs`, `--save-freq`, `--val-freq`, `--val-max-batches`, `--mixed-precision`, `--use-checkpoint`, `--lpips-checkpoint`, `--lpips-max-hw`, `--save-final`, `--seed`, ...; run with `--help` for the full list). The seed is `1111` everywhere. `--batch-size` is **per GPU**, so the global batch is `GPUs × batch-size × grad-accum`. `accelerate launch --config-file configs/accelerate/accel_4proc.yaml` starts 4 processes (override with `--num_processes N`).

#### Recipes of the released checkpoints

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

#### `160×320`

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

#### `256×512` (4 GPUs)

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

#### `512×1024`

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

To resume an interrupted run, repeat the same command with `--resume-from workdirs/<run>/checkpoint-<step>` (or `--resume-from latest`). Evaluate any checkpoint you trained with the commands of the evaluation commands above by replacing `--ckpt` with `workdirs/<run>/checkpoint-<step>`.

Run CPU tests with `CUDA_VISIBLE_DEVICES="" python -m pytest -v tests/test_panoramic_highres.py`. Training-data archives, output layout, and further notes: [`README_PANORAMIC.md`](README_PANORAMIC.md).

## News
- 2025/2/27: Our paper is accepted by CVPR 2025!
- 2025/3/3: Code and data are now available. If you find this repository useful, please give us a star🌟!

## TODO
- [X] Upload code and data
- [X] Upload subset of our data for fast demo running
- [ ] Add tutorial for 3D generation
- [ ] Add code and documents for Waymo dataset

## Demo (3D Reconstruction)

Reconstruct scenes with 3D Gaussians given 6-view images from [nuScenes](https://www.nuscenes.org/) in a feed-forward manner:

https://github.com/user-attachments/assets/99732d4d-613b-43bf-9476-a6b42dfe5301

## Demo (3D Generation)

Generate scenes with 3D Gaussians by combining our method with 2D multi-view diffusion model [MagicDrive](https://github.com/cure-lab/MagicDrive):

https://github.com/user-attachments/assets/dba0bb77-31ae-47df-a1f5-4abe5b96c87d

## Get started

### 1. Installation

```bash
# (Optional) create a fresh conda env
conda create --name omniscene -y "python==3.10"
conda activate omniscene

# install dependencies
pip install --upgrade pip setuptools

## install pytorch (CUDA 11.8)
pip install "torch==2.1.0+cu118" "torchvision==0.16.0+cu118" torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
## install pytorch (CUDA 12.1)
pip install "torch==2.1.0+cu121" "torchvision==0.16.0+cu121" torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

## install 3DGS rasterizer (w/ depth)
git clone --recursive https://github.com/ashawkey/diff-gaussian-rasterization
pip install diff-gaussian-rasterization

## common dependencies
pip install -r requirements.txt

## compile mmcv-2.1.0 and install mmdet3d-1.4.0
pip install -U openmim
pip install mmengine
pip install ninja psutil
git clone https://github.com/open-mmlab/mmcv.git
git checkout v2.1.0
MAX_JOBS=16 MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.9+PTX" pip install -e . -v
mim install 'mmdet>=3.0.0'
mim install 'mmdet3d==1.4.0'
```
You can refer to [MMLab documents](https://mmdetection3d.readthedocs.io/en/latest/get_started.html) for details about mmcv and mmdet3d installation.

### 2. Prepare the dataset
We have provided a pre-processed dataset on [OneDrive](https://westlakeu-my.sharepoint.com/:f:/g/personal/cvgl_westlake_edu_cn/EleccAyvf8RFimGfDqqThzsBNxA3SS0o86eHN4nSUd1TQg), and [BaiduYun](https://pan.baidu.com/s/1iM5RDj3_Q4jdb0a5hZo-CA) (extract code: qbck). You can download and extract the compressed data files as follows.
```bash
cat dataset_omniscene_part* > dataset_omniscene.tar
tar -xvf dataset_omniscene.tar
rm -rf *.tar
rm -rf *part*
mv dataset_omniscene {ROOT}/data/nuScenes
```
We also have provided a subset of the above full data on [GoogleDrive](https://drive.google.com/file/d/1P0CuGHBXMfCNDAlq2SbZgBM1TF8YGXKY/view?usp=sharing) for convenience in running demonstration and checking data formulation.

Put the extracted files under {ROOT}/data, and the data should be structured like this:
```bash
{ROOT}/data/nuScenes
├── samples_small
├── samples_dpt_small
├── samples_dptm_small
├── samples_param_small
├── sweeps_small
├── sweeps_dpt_small
├── sweeps_dptm_small
├── sweeps_param_small
├── interp_12Hz_trainval
```

### 3. Running demo

This command will generate and save 360 degree exploring videos for the reconstructed 3D scenes:

```bash
accelerate launch --config-file accelerate_config.yaml demo.py \
    --py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py \
    --output-dir outputs/omni_gs_nusc_novelview_r50_224x400_vis \
    --load-from checkpoints/checkpoint-100000
```
where
- `--config-file accelerate_config.yaml` is the relative path of accelrate configuration file;
- `--py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py"` is the relative path of Omni-Scene's configuration file;
- `--output-dir` is the relative path of output directory. We save the rendered videos here.
- `--load-from` is the relative path of model weights that you want to use.

> Note1: >=1 A100 GPUs are required to run the demo of our full method.

> Note2: you can only download the subset of our full data for fast running demo.
>

### 4. Training

The training script is as follows. We have released our pre-trained weights [here](https://drive.google.com/drive/folders/1vgc8VjXhuo35KwFqbJiqdu5FEDg6AMRy?usp=sharing).

```bash
accelerate launch --config-file accelerate_config.yaml train.py \
    --py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py \
    --work-dir workdirs/omni_gs_nusc_novelview_r50_224x400 \
    --resume-from path/to/checkpoints
```
where
- `--config-file accelerate_config.yaml` is the relative path of accelrate configuration file;
- `--py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py"` is the relative path of Omni-Scene's configuration file;
- `--work-dir` is the relative path of experiment work directory. We save logs, checkpoints, visualizations, plys here;
- (optional) `--resume-from` is the relative path of checkpoints that you want to resume from. You should delete this argument for training from scratch.

> Note: >=2 A100 GPUs are required to run the training of our full method.
>

### 5. Evaluation

The evaluation script is as follows.

```bash
accelerate launch --config-file accelerate_config.yaml evaluate.py \
    --py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py \
    --output-dir outputs/omni_gs_nusc_novelview_r50_224x400 \
    --load-from checkpoints/checkpoint-100000
```
where
- `--config-file accelerate_config.yaml` is the relative path of accelrate configuration file;
- `--py-config configs/OmniScene/omni_gs_nusc_novelview_r50_224x400.py"` is the relative path of Omni-Scene's configuration file;
- `--output-dir` is the relative path of output directory. We save the results and visualizations here.
- `--load-from` is the relative path of model weights that you want to evaluate.

> Note: >=1 A100 GPUs are required to run the evaluation of our full method.
>

## Citation

If you find this useful, please consider citing:

```bibtex
@inproceedings{wei2024omniscene,
    author = {Wei, Dongxu and Li, Zhiqi and Liu, Peidong},
    title = {Omni-scene: omni-gaussian representation for ego-centric sparse-view scene reconstruction},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year = {2025}
}
```

## Acknowledgments

Omni-Scene is based on [mmdetection3d]((https://github.com/open-mmlab/mmdetection3d)). It is also greatly inspired by the following outstanding contributions to the open-source community: [TPVFormer](https://github.com/wzzheng/TPVFormer), [BEVFormer](https://github.com/fundamentalvision/BEVFormer), [MVSplat](https://github.com/donydchen/mvsplat), [pixelSplat](https://github.com/dcharatan/pixelsplat), [Metric3D-v2](https://github.com/YvanYin/Metric3D) and [MagicDrive](https://github.com/cure-lab/MagicDrive).