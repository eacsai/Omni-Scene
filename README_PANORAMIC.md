# Omni-Scene* Panoramic Baseline (`panoramic-baseline` branch)

This branch provides the clean, portable **Omni-Scene\*** panoramic adaptation used as the `160×320` (`V=2`) baseline in **CylinderSplat / CylinderSplat+**, ready to evaluate our MIT-licensed retrained checkpoints hosted on Hugging Face ([`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat)).

> **Upstream attribution.** Omni-Scene was introduced by Dongxu Wei, Zhiqi Li, and Peidong Liu ([`WU-CVGL/Omni-Scene`](https://github.com/WU-CVGL/Omni-Scene), MIT License). The underlying 3D Gaussian rasteriser extensions derive from Inria GRAPHDECO's 3D Gaussian Splatting codebase.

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

---

## 2. Download Checkpoints & Evaluation Datasets from `eacsai/CylinderSplat`

Both MIT checkpoints (`769` tensors each, `371 MB`) and both evaluation datasets (images + precomputed UniK3D metric depth/confidence & DepthAnything maps) are hosted on Hugging Face dataset [`eacsai/CylinderSplat`](https://huggingface.co/datasets/eacsai/CylinderSplat):

| Checkpoint in `eacsai/CylinderSplat` | Config | Eval Script | Setting |
|---|---|---|---|
| `checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors` | `configs/OmniScene/omni_gs_160x320_mp3d.py` | `evaluate_mp3d_double.py` | MP3D / Replica / Residential (`V=2`, `160×320`, step 27000) |
| `checkpoints/baselines/omniscene_loc360_160x320/model.safetensors` | `configs/OmniScene/omni_gs_160x320_360Loc.py` | `evaluate_360Loc_double.py` | 360Loc `atrium` (`V=2`, `160×320`, step 21000) |

```bash
# Prefix with HF_ENDPOINT=https://hf-mirror.com if needed
python - <<'EOF'
from huggingface_hub import hf_hub_download

for path in (
    "checkpoints/baselines/omniscene_mp3d_160x320/model.safetensors",
    "checkpoints/baselines/omniscene_loc360_160x320/model.safetensors",
    "eval/pano_grf_evalsets_images.tar",
    "eval/pano_grf_evalsets_depth.tar",
    "eval/360Loc_atrium_images.tar",
    "eval/360Loc_atrium_depth.tar",
):
    hf_hub_download("eacsai/CylinderSplat", path, repo_type="dataset", local_dir="hf_data")
EOF

# Extract evaluation datasets into datasets/pano_grf and datasets/360Loc
mkdir -p datasets/pano_grf datasets/360Loc
tar -xf hf_data/eval/pano_grf_evalsets_images.tar -C datasets/pano_grf
tar -xf hf_data/eval/pano_grf_evalsets_depth.tar  -C datasets/pano_grf
tar -xf hf_data/eval/360Loc_atrium_images.tar     -C datasets/360Loc
tar -xf hf_data/eval/360Loc_atrium_depth.tar      -C datasets/360Loc
```

> **Note on precomputed depth archives.** The Omni-Scene\* pixel branch (`PixelGaussianOri` / `PixelGaussian360Loc`) takes precomputed UniK3D metric depth (`depth_metric.npy`) and confidence (`depth_conf.npy`) as context inputs, and PCC is computed against `depth_anywhere.png`. Extracting both `*_images.tar` and `*_depth.tar` is required for exact reproduction. If any optional depth file is absent, the loaders emit a one-time warning and fall back to zero tensors so RGB evaluation still runs without crashing.

---

## 3. Evaluation Commands

Data roots default to `datasets/pano_grf` and `datasets/360Loc`, and can be overridden via environment variables (`CYLINDERSPLAT_PANO_GRF`, `CYLINDERSPLAT_360LOC`) or `--data-root`. Select your GPU explicitly via `CUDA_VISIBLE_DEVICES`.

### MP3D / Replica / Residential (`V=2`, `160×320`, 71 scenes)

```bash
# Direct checkpoint loading via --ckpt (recommended)
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_160x320 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_160x320 \
    --save-vis

# Optional: strict novel-view-only target [1] instead of all-views [0, 1, 2]
CUDA_VISIBLE_DEVICES=0 python evaluate_mp3d_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_mp3d.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_mp3d_160x320 \
    --data-root datasets/pano_grf \
    --output-dir workdirs/eval_mp3d_160x320_novel \
    --novel-only \
    --save-vis
```

### 360Loc `atrium` (`V=2`, `160×320`)

```bash
# Default 50 samples (5 atrium sequences x 10 pairs); pass --times-per-scene 100 for 500 samples
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_160x320 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_160x320 \
    --save-vis

# Optional: strict novel-view-only interior targets [1, 2] instead of [0, 1, 2, 3]
CUDA_VISIBLE_DEVICES=0 python evaluate_360Loc_double.py \
    --py-config configs/OmniScene/omni_gs_160x320_360Loc.py \
    --ckpt hf_data/checkpoints/baselines/omniscene_loc360_160x320 \
    --data-root datasets/360Loc \
    --output-dir workdirs/eval_loc360_160x320_novel \
    --novel-only \
    --save-vis
```

Legacy `--output-dir <workdir> --load-from checkpoint-<step>` invocations are also fully supported (and work safely even when `<workdir>` contains hyphens). Both scripts enforce **strict `769/769` checkpoint loading** by default and fail loudly on any missing, unexpected, or shape-mismatched keys.

---

## 4. Outputs & Qualitative Visualizations

Each evaluation writes to `<output-dir>/<ckpt-tag>/`:

- `metrics.json`: overall and per-scene `ws_psnr`, `psnr`, `ssim`, `lpips`, and `pcc` metrics.
- `Batch_*_Sample_*.png`: stacked qualitative grids (ground-truth RGB, rendered RGB, predicted depth colormap, and GT depth colormap on MP3D).
- `views/<scene>/pred_v*.png` and `views/<scene>/gt_v*.png`: individual `160×320` rendered and ground-truth panoramas for side-by-side figure grids (pass `--no-save-vis` to skip writing PNGs, or `--save-ply` to export Gaussian point clouds).
