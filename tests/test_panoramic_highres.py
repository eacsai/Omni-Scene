"""CPU unit test suite for high-resolution (256x512 / 512x1024) panoramic Omni-Scene*.

Run from the repository root on CPU:

    CUDA_VISIBLE_DEVICES="" pytest -v tests/test_panoramic_highres.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import os.path as osp
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch = pytest.importorskip("torch")
from torch.overrides import TorchFunctionMode  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & portable helpers (zero personal paths / hardcoded GPUs)
# ---------------------------------------------------------------------------

ALL_CONFIG_SPECS: List[Tuple[str, Tuple[int, int], str, str, bool, Optional[Tuple[int, int]]]] = [
    # (rel_path, (H, W), model_type, pixel_gs_type, is_new_highres, expected_lpips_max_hw)
    (
        "configs/OmniScene/omni_gs_160x320_mp3d.py",
        (160, 320),
        "OmniGaussianOriginal",
        "PixelGaussianOri",
        False,
        None,
    ),
    (
        "configs/OmniScene/omni_gs_160x320_360Loc.py",
        (160, 320),
        "OmniGaussianOriginal360Loc",
        "PixelGaussian360Loc",
        False,
        None,
    ),
    (
        "configs/OmniScene/omni_gs_256x512_mp3d.py",
        (256, 512),
        "OmniGaussianOriginal",
        "PixelGaussianOri",
        True,
        None,
    ),
    (
        "configs/OmniScene/omni_gs_256x512_360Loc.py",
        (256, 512),
        "OmniGaussianOriginal360Loc",
        "PixelGaussian360Loc",
        True,
        None,
    ),
    (
        "configs/OmniScene/omni_gs_512x1024_mp3d.py",
        (512, 1024),
        "OmniGaussianOriginal",
        "PixelGaussianOri",
        True,
        (256, 512),
    ),
    (
        "configs/OmniScene/omni_gs_512x1024_360Loc.py",
        (512, 1024),
        "OmniGaussianOriginal360Loc",
        "PixelGaussian360Loc",
        True,
        (256, 512),
    ),
]

EXPECTED_STATE_DICT_KEYS = 769

# Generic regex catching host-specific user/cluster absolute paths without embedding any literal username.
_PERSONAL_PATH_RE = re.compile(
    r"(?:/(?:home|data|storage|Users|mnt|scratch)/[A-Za-z0-9._-]+|[A-Za-z]:\\)"
)


def _iter_string_leaves(node: Any, prefix: str = ""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _iter_string_leaves(v, f"{prefix}{k}.")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _iter_string_leaves(v, f"{prefix}[{i}].")
    elif isinstance(node, str):
        yield prefix.rstrip("."), node


def _load_script_module(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_cuda_device(device: Any) -> bool:
    if isinstance(device, torch.device):
        return device.type == "cuda"
    return isinstance(device, str) and device.startswith("cuda")


class _CudaOnCpu(TorchFunctionMode):
    """Redirect hardcoded device='cuda' / .cuda() / .to('cuda') allocations onto CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if _is_cuda_device(kwargs.get("device")):
            kwargs["device"] = "cpu"
        name = getattr(func, "__name__", None)
        if name == "cuda":
            return args[0]
        if name == "to":
            args = tuple("cpu" if _is_cuda_device(arg) else arg for arg in args)
        return func(*args, **kwargs)


def _build_model_on_cpu(cfg, monkeypatch):
    try:
        from builder import builder as model_builder
    except ImportError as exc:
        pytest.skip(f"model builder dependencies unavailable: {exc}")

    orig_load = torch.load

    def _cpu_load(f, *args, **kwargs):
        if not args:
            kwargs.setdefault("map_location", "cpu")
        return orig_load(f, *args, **kwargs)

    monkeypatch.setattr(torch, "load", _cpu_load)
    monkeypatch.chdir(REPO_ROOT)
    try:
        with _CudaOnCpu():
            model = model_builder.build(cfg.model)
    except OSError as exc:
        pytest.skip(f"pretrained weights unavailable in test environment: {exc}")
    return model


def _find_hf_baselines_dir() -> Optional[Path]:
    """Locate staged baseline checkpoints via env var or sibling staging dir; None if absent."""
    candidates: List[Path] = []
    for env_var in ("OMNISCENE_HF_STAGING", "CYLINDERSPLAT_HF_STAGING"):
        val = os.environ.get(env_var)
        if val:
            base = Path(val)
            candidates.extend([
                base / "upload" / "checkpoints" / "baselines",
                base / "checkpoints" / "baselines",
                base / "baselines",
                base,
            ])

    parent = REPO_ROOT.parent
    candidates.extend([
        parent / "hf_stage_plus" / "upload" / "checkpoints" / "baselines",
        parent / "hf_stage_plus" / "checkpoints" / "baselines",
    ])

    for cand in candidates:
        if (cand / "omniscene_mp3d_160x320").is_dir() or (cand / "omniscene_loc360_160x320").is_dir():
            return cand
    return None


def _make_rotation_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _create_synthetic_mp3d_root(
    root: Path,
    stages: Tuple[str, ...] = ("train", "val", "test"),
    num_scenes: int = 2,
    img_hw: Tuple[int, int] = (512, 1024),
) -> Path:
    rng = np.random.RandomState(42)
    h, w = img_hw
    for stage in stages:
        split_dir = root / f"png_render_{stage}_1024x512_seq_len_3_m3d_dist_0.5"
        for s_idx in range(num_scenes):
            scene_dir = split_dir / f"scene_{s_idx:03d}"
            for v_idx in range(3):
                v_dir = scene_dir / f"{v_idx:02d}"
                v_dir.mkdir(parents=True, exist_ok=True)
                rgb = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
                Image.fromarray(rgb, mode="RGB").save(v_dir / "rgb.png")
                da = rng.randint(0, 256, size=(h, w), dtype=np.uint8)
                Image.fromarray(da, mode="L").save(v_dir / "depth_anywhere.png")
                depth_m = (rng.rand(1, h, w).astype(np.float32) * 8.0) + 0.5
                conf_m = rng.rand(1, h, w).astype(np.float32)
                np.save(v_dir / "depth_metric.npy", depth_m)
                np.save(v_dir / "depth_conf.npy", conf_m)
                rot = _make_rotation_y(0.15 * v_idx + 0.05 * s_idx)
                tran = np.array([0.4 * v_idx + 0.1 * s_idx, -0.05 * v_idx, 0.2 * v_idx], dtype=np.float32)
                np.savetxt(v_dir / "rot.txt", rot)
                np.savetxt(v_dir / "tran.txt", tran)
    return root


def _create_synthetic_360loc_sequence(
    root: Path,
    location: str,
    folder: str,
    seq_name: str,
    num_frames: int = 6,
    img_hw: Tuple[int, int] = (64, 128),
    seed: int = 0,
    with_depth_anywhere: bool = True,
) -> Path:
    rng = np.random.RandomState(seed)
    h, w = img_hw
    seq_dir = root / location / folder / seq_name
    (seq_dir / "image").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth_metric").mkdir(parents=True, exist_ok=True)
    if with_depth_anywhere:
        (seq_dir / "depthanywhere").mkdir(parents=True, exist_ok=True)

    poses: Dict[str, List[List[float]]] = {}
    for k in range(num_frames):
        frame = f"{k:04d}.jpg"
        rgb = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(seq_dir / "image" / frame, quality=95)
        depth_m = (rng.rand(1, h, w).astype(np.float32) * 10.0) + 0.5
        conf_m = rng.rand(1, h, w).astype(np.float32)
        np.save(seq_dir / "depth_metric" / f"{k:04d}_depth.npy", depth_m)
        np.save(seq_dir / "depth_metric" / f"{k:04d}_conf.npy", conf_m)
        if with_depth_anywhere:
            da = rng.randint(0, 256, size=(h, w), dtype=np.uint8)
            Image.fromarray(da, mode="L").save(seq_dir / "depthanywhere" / f"{k:04d}_depth_anywhere.png")

        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = _make_rotation_y(0.12 * k + 0.03 * seed)
        pose[:3, 3] = np.array([0.6 * k + 1.0, 0.05 * k - 0.2, 0.3 * k + 0.5], dtype=np.float32)
        poses[frame] = pose.tolist()

    with open(seq_dir / "camera_pose.json", "w", encoding="utf-8") as f:
        json.dump(poses, f)
    return seq_dir


def _create_synthetic_360loc_root(
    root: Path,
    num_train_seqs: int = 13,
    num_eval_seqs: int = 2,
    num_frames: int = 6,
    img_hw: Tuple[int, int] = (64, 128),
) -> Path:
    train_specs = [
        ("concourse", "mapping", "daytime_360_0"),
        ("concourse", "mapping", "daytime_360_1"),
        ("concourse", "query_360", "daytime_360_2"),
        ("concourse", "query_360", "nighttime_360_0"),
        ("hall", "mapping", "daytime_360_0"),
        ("hall", "mapping", "daytime_360_1"),
        ("hall", "query_360", "daytime_360_2"),
        ("hall", "query_360", "nighttime_360_0"),
        ("hall", "query_360", "nighttime_360_1"),
        ("piatrium", "mapping", "daytime_360_0"),
        ("piatrium", "mapping", "daytime_360_1"),
        ("piatrium", "query_360", "daytime_360_2"),
        ("piatrium", "query_360", "nighttime_360_0"),
    ][:num_train_seqs]
    for idx, (loc, folder, name) in enumerate(train_specs):
        _create_synthetic_360loc_sequence(
            root, loc, folder, name, num_frames=num_frames, img_hw=img_hw, seed=100 + idx
        )

    eval_specs = [
        ("atrium", "mapping", "daytime_360_0"),
        ("atrium", "query_360", "daytime_360_1"),
    ][:num_eval_seqs]
    for idx, (loc, folder, name) in enumerate(eval_specs):
        _create_synthetic_360loc_sequence(
            root, loc, folder, name, num_frames=num_frames, img_hw=img_hw, seed=200 + idx
        )
    return root


# ---------------------------------------------------------------------------
# 1. Config loading, hygiene, seed=1111, and accelerate config tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path,expected_hw,expected_model_type,expected_pixel_type,is_highres,expected_lpips_max_hw",
    ALL_CONFIG_SPECS,
)
def test_all_six_configs_load_cleanly_and_have_no_personal_paths(
    rel_path,
    expected_hw,
    expected_model_type,
    expected_pixel_type,
    is_highres,
    expected_lpips_max_hw,
):
    mmengine_cfg = pytest.importorskip("mmengine.config")
    cfg_path = REPO_ROOT / rel_path
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"

    raw_text = cfg_path.read_text(encoding="utf-8")
    assert not _PERSONAL_PATH_RE.search(raw_text), f"Hardcoded personal path found in {rel_path}"

    cfg = mmengine_cfg.Config.fromfile(str(cfg_path))
    assert list(cfg.resolution) == list(expected_hw)
    assert list(cfg.camera_args.resolution) == list(expected_hw)
    assert list(cfg.dataset_params.resolution) == list(expected_hw)
    assert list(cfg.loss_args.perceptual_resolution) == list(expected_hw)
    assert cfg.model.type == expected_model_type
    assert cfg.model.pixel_gs.type == expected_pixel_type
    assert list(cfg.model.pixel_gs.patch_sizes) == [8, 8, 4, 2]
    assert cfg.num_cams == 2
    assert not osp.isabs(cfg.output_dir), f"output_dir must be relative in {rel_path}"
    assert cfg.model.backbone.init_cfg.checkpoint == "pretrained/dino_resnet50_pretrain.pth"

    for key_path, val in _iter_string_leaves(cfg.to_dict()):
        assert not _PERSONAL_PATH_RE.search(val), f"Personal path in {rel_path} at {key_path}={val!r}"

    if is_highres:
        assert cfg.seed == 1111
        assert cfg.dataset_params.seed == 1111
        assert cfg.model.dataset_params.seed == 1111
        assert cfg.mixed_precision == "bf16"
        assert cfg.use_lpips_checkpoint is True
        assert cfg.model.use_lpips_checkpoint is True
        assert cfg.loss_args.use_lpips_checkpoint is True
        assert cfg.lpips_max_hw == expected_lpips_max_hw
        assert cfg.model.lpips_max_hw == expected_lpips_max_hw
        assert cfg.loss_args.lpips_max_hw == expected_lpips_max_hw


def test_accelerate_4proc_yaml_is_valid():
    yaml_path = REPO_ROOT / "configs" / "accelerate" / "accel_4proc.yaml"
    assert yaml_path.is_file()
    raw = yaml_path.read_text(encoding="utf-8")
    assert not _PERSONAL_PATH_RE.search(raw)

    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(raw)
    assert data["distributed_type"] == "MULTI_GPU"
    assert int(data["num_processes"]) == 4
    assert data["mixed_precision"] == "bf16"


# ---------------------------------------------------------------------------
# 2. Model build (769 keys) across all 3 resolutions + strict 769/769 HF load
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path,expected_hw,expected_model_type,expected_pixel_type,is_highres,expected_lpips_max_hw",
    ALL_CONFIG_SPECS,
)
def test_model_builds_with_769_keys_at_all_three_resolutions(
    rel_path,
    expected_hw,
    expected_model_type,
    expected_pixel_type,
    is_highres,
    expected_lpips_max_hw,
    monkeypatch,
):
    mmengine_cfg = pytest.importorskip("mmengine.config")
    cfg = mmengine_cfg.Config.fromfile(str(REPO_ROOT / rel_path))
    model = _build_model_on_cpu(cfg, monkeypatch)

    assert type(model).__name__ == expected_model_type
    assert type(model.pixel_gs).__name__ == expected_pixel_type

    sd = model.state_dict()
    assert len(sd) == EXPECTED_STATE_DICT_KEYS, (
        f"Expected {EXPECTED_STATE_DICT_KEYS} state_dict keys for {rel_path}, got {len(sd)}"
    )
    # Guard against uninitialized tensor parameters (e.g., cams_embeds heap NaN/Inf).
    for name, tensor in model.named_parameters():
        assert torch.isfinite(tensor).all(), f"Non-finite parameter {name} after init in {rel_path}"

    if is_highres:
        assert model.perceptual_loss.use_lpips_checkpoint is True
        assert model.perceptual_loss.lpips_max_hw == expected_lpips_max_hw


@pytest.mark.parametrize(
    "rel_path,ckpt_subdir",
    [
        ("configs/OmniScene/omni_gs_160x320_mp3d.py", "omniscene_mp3d_160x320"),
        ("configs/OmniScene/omni_gs_256x512_mp3d.py", "omniscene_mp3d_160x320"),
        ("configs/OmniScene/omni_gs_512x1024_mp3d.py", "omniscene_mp3d_160x320"),
        ("configs/OmniScene/omni_gs_160x320_360Loc.py", "omniscene_loc360_160x320"),
        ("configs/OmniScene/omni_gs_256x512_360Loc.py", "omniscene_loc360_160x320"),
        ("configs/OmniScene/omni_gs_512x1024_360Loc.py", "omniscene_loc360_160x320"),
    ],
)
def test_strict_769_checkpoint_load_from_hf_staging(rel_path, ckpt_subdir, monkeypatch):
    hf_dir = _find_hf_baselines_dir()
    if hf_dir is None:
        pytest.skip("HF baseline staging directory not present")
    ckpt_dir = hf_dir / ckpt_subdir
    if not ckpt_dir.is_dir():
        pytest.skip(f"Checkpoint directory '{ckpt_subdir}' not present in staging dir")

    mmengine_cfg = pytest.importorskip("mmengine.config")
    from tools.ckpt_io import load_checkpoint_strict

    cfg = mmengine_cfg.Config.fromfile(str(REPO_ROOT / rel_path))
    model = _build_model_on_cpu(cfg, monkeypatch)

    info = load_checkpoint_strict(model, str(ckpt_dir), allow_partial=False)
    assert info["loaded"] == EXPECTED_STATE_DICT_KEYS
    assert info["total_model_keys"] == EXPECTED_STATE_DICT_KEYS
    assert info["missing"] == 0
    assert info["unexpected"] == 0
    assert info["shape_mismatch"] == 0


def test_lpips_checkpoint_parity_and_max_hw_downsample(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    try:
        from model.losses import LPIPS
    except ImportError as exc:
        pytest.skip(f"LPIPS dependencies unavailable: {exc}")

    try:
        lpips_plain = LPIPS(use_lpips_checkpoint=False, lpips_max_hw=None).eval()
        lpips_ckpt = LPIPS(use_lpips_checkpoint=True, lpips_max_hw=None).eval()
        lpips_capped = LPIPS(use_lpips_checkpoint=True, lpips_max_hw=(32, 64)).eval()
    except OSError as exc:
        pytest.skip(f"LPIPS weights unavailable: {exc}")

    torch.manual_seed(1111)
    x_base = torch.rand(1, 3, 64, 128) * 2.0 - 1.0
    y = torch.rand(1, 3, 64, 128) * 2.0 - 1.0

    x1 = x_base.clone().requires_grad_(True)
    x2 = x_base.clone().requires_grad_(True)
    out1 = lpips_plain(y, x1).mean()
    out2 = lpips_ckpt(y, x2).mean()
    out1.backward()
    out2.backward()

    assert torch.allclose(out1, out2, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6, rtol=1e-5)

    # Downsampled LPIPS matches running uncapped LPIPS on pre-downsampled inputs.
    x_cap = x_base.clone().requires_grad_(True)
    out_cap = lpips_capped(y, x_cap).mean()
    out_cap.backward()
    assert torch.isfinite(out_cap) and torch.isfinite(x_cap.grad).all()

    y_small = torch.nn.functional.interpolate(y, size=(32, 64), mode="bilinear", align_corners=False, antialias=True)
    x_small = torch.nn.functional.interpolate(x_base, size=(32, 64), mode="bilinear", align_corners=False, antialias=True)
    out_ref = lpips_plain(y_small, x_small).mean()
    assert torch.allclose(out_cap.detach(), out_ref.detach(), atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. DatasetMP3D & Dataset360Loc at (256, 512) and (512, 1024)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mp3d_synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mp3d_synthetic")
    return _create_synthetic_mp3d_root(root, stages=("train", "val", "test"), num_scenes=2, img_hw=(512, 1024))


@pytest.fixture(scope="module")
def loc360_sharding_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("loc360_sharding")
    return _create_synthetic_360loc_root(root, num_train_seqs=13, num_eval_seqs=2, num_frames=6, img_hw=(64, 128))


@pytest.fixture(scope="module")
def loc360_highres_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("loc360_highres")
    return _create_synthetic_360loc_root(root, num_train_seqs=2, num_eval_seqs=1, num_frames=5, img_hw=(256, 512))


@pytest.mark.parametrize("height,width", [(256, 512), (512, 1024)])
def test_dataset_mp3d_shapes_and_novel_only_origin_invariance(mp3d_synthetic_root, height, width):
    from data.mp3d_dataloader_double import DatasetMP3D, load_MP3D_data
    from torch.utils.data import RandomSampler, SequentialSampler

    ds_full = DatasetMP3D(stage="train", data_root=mp3d_synthetic_root, novel_only=False, height=height, width=width)
    ds_novel = DatasetMP3D(stage="train", data_root=mp3d_synthetic_root, novel_only=True, height=height, width=width)
    assert len(ds_full) == 2

    sample_full = ds_full[0]
    sample_novel = ds_novel[0]

    assert sample_full["inputs"]["rgb"].shape == (2, 3, height, width)
    assert sample_full["inputs_pix"]["depth_m"].shape == (2, 1, height, width)
    assert sample_full["inputs_pix"]["conf_m"].shape == (2, 1, height, width)
    assert sample_full["inputs_pix"]["rays_o"].shape == (2, height, width, 3)
    assert sample_full["inputs_pix"]["rays_d"].shape == (2, height, width, 3)
    assert sample_full["inputs_pix"]["c2w"].shape == (2, 4, 4)
    assert sample_full["inputs_vol"]["w2i"].shape == (2, 4, 4)

    assert sample_full["outputs"]["rgb"].shape == (3, 3, height, width)
    assert sample_full["outputs"]["depth"].shape == (3, 1, height, width)
    assert sample_full["outputs"]["depth_m"].shape == (3, 1, height, width)
    assert sample_full["outputs"]["conf_m"].shape == (3, 1, height, width)
    assert sample_full["outputs"]["rays_o"].shape == (3, height, width, 3)
    assert sample_full["outputs"]["rays_d"].shape == (3, height, width, 3)
    assert sample_full["outputs"]["c2w"].shape == (3, 4, 4)

    assert sample_novel["outputs"]["rgb"].shape == (1, 3, height, width)
    assert sample_novel["outputs"]["rays_o"].shape == (1, height, width, 3)

    # Origin invariance: context inputs & poses are identical; novel outputs equal middle slice [1:2].
    assert torch.equal(sample_full["inputs"]["rgb"], sample_novel["inputs"]["rgb"])
    assert torch.equal(sample_full["inputs_vol"]["w2i"], sample_novel["inputs_vol"]["w2i"])
    for key in ("depth_m", "conf_m", "c2w", "rays_o", "rays_d"):
        assert torch.equal(sample_full["inputs_pix"][key], sample_novel["inputs_pix"][key]), key
    for key in ("rgb", "depth", "depth_m", "conf_m", "c2w", "rays_o", "rays_d"):
        assert torch.equal(sample_full["outputs"][key][1:2], sample_novel["outputs"][key]), key

    # Default shuffle behavior: train -> RandomSampler, test -> SequentialSampler.
    train_loader = load_MP3D_data(1, stage="train", data_root=mp3d_synthetic_root, num_workers=0, height=height, width=width)
    test_loader = load_MP3D_data(1, stage="test", data_root=mp3d_synthetic_root, num_workers=0, height=height, width=width)
    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)


@pytest.mark.parametrize("height,width", [(256, 512), (512, 1024)])
def test_dataset_360loc_shapes_and_uint8_cache_parity(loc360_highres_root, height, width):
    from data.loc360_dataloader_double import Dataset360Loc

    ds_train = Dataset360Loc(
        stage="train",
        data_root=loc360_highres_root,
        times_per_scene=2,
        height=height,
        width=width,
        seed=1111,
    )
    seq_dir = ds_train.data[0]
    img_paths = sorted((seq_dir / "image").glob("*.jpg"))[:3]

    # Verify uint8 cache dtype/shape and bit-exact equivalence to float ToTensor.
    u8 = ds_train.convert_images_uint8(img_paths)
    f32 = ds_train.convert_images(img_paths)
    assert u8.dtype == torch.uint8
    assert u8.shape == (3, 3, height, width)
    assert torch.equal(u8.to(dtype=torch.float32) / 255.0, f32)

    # Fetch a real train sample and check all high-res tensor shapes & value ranges.
    sample = next(iter(ds_train))
    assert sample["inputs"]["rgb"].dtype == torch.float32
    assert sample["inputs"]["rgb"].shape == (2, 3, height, width)
    assert 0.0 <= float(sample["inputs"]["rgb"].min()) and float(sample["inputs"]["rgb"].max()) <= 1.0
    assert sample["inputs_pix"]["depth_m"].shape == (2, 1, height, width)
    assert sample["inputs_pix"]["conf_m"].shape == (2, 1, height, width)
    assert sample["inputs_pix"]["rays_o"].shape == (2, height, width, 3)
    assert sample["inputs_pix"]["rays_d"].shape == (2, height, width, 3)
    assert sample["inputs_pix"]["c2w"].shape == (2, 4, 4)
    assert sample["inputs_vol"]["w2i"].shape == (2, 4, 4)

    assert sample["outputs"]["rgb"].shape == (4, 3, height, width)
    assert sample["outputs"]["depth"].shape == (4, 1, height, width)
    assert sample["outputs"]["depth_m"].shape == (4, 1, height, width)
    assert sample["outputs"]["conf_m"].shape == (4, 1, height, width)
    assert sample["outputs"]["rays_o"].shape == (4, height, width, 3)
    assert sample["outputs"]["rays_d"].shape == (4, height, width, 3)
    assert sample["outputs"]["c2w"].shape == (4, 4, 4)


@pytest.mark.parametrize("height,width", [(256, 512), (512, 1024)])
@pytest.mark.parametrize("stage", ["val", "test"])
def test_dataset_360loc_novel_only_origin_invariance(loc360_highres_root, height, width, stage):
    from data.loc360_dataloader_double import Dataset360Loc

    ds_full = Dataset360Loc(
        stage=stage,
        data_root=loc360_highres_root,
        novel_only=False,
        times_per_scene=2,
        height=height,
        width=width,
    )
    ds_novel = Dataset360Loc(
        stage=stage,
        data_root=loc360_highres_root,
        novel_only=True,
        times_per_scene=2,
        height=height,
        width=width,
    )

    samples_full = list(ds_full)
    samples_novel = list(ds_novel)
    assert len(samples_full) == len(samples_novel) == 2

    eye4 = torch.eye(4, dtype=torch.float32)
    for sf, sn in zip(samples_full, samples_novel):
        assert sf["outputs"]["rgb"].shape == (4, 3, height, width)
        assert sn["outputs"]["rgb"].shape == (2, 3, height, width)
        assert sn["outputs"]["rays_o"].shape == (2, height, width, 3)

        # Reference frame must remain context_extrinsics[:1] (identity at context view 0).
        assert torch.allclose(sf["inputs_pix"]["c2w"][0], eye4, atol=1e-5)
        assert torch.allclose(sn["inputs_pix"]["c2w"][0], eye4, atol=1e-5)

        assert torch.equal(sf["inputs"]["rgb"], sn["inputs"]["rgb"])
        assert torch.equal(sf["inputs_vol"]["w2i"], sn["inputs_vol"]["w2i"])
        for key in ("depth_m", "conf_m", "c2w", "rays_o", "rays_d"):
            assert torch.equal(sf["inputs_pix"][key], sn["inputs_pix"][key]), key

        # Novel outputs must match interior slice [1:-1] of full outputs bit-identically.
        for key in ("rgb", "depth", "depth_m", "conf_m", "c2w", "rays_o", "rays_d"):
            assert torch.equal(sf["outputs"][key][1:-1], sn["outputs"][key]), key


def test_dataset_360loc_ddp_4rank_sharding_disjointness_and_balance(loc360_sharding_root):
    from data.loc360_dataloader_double import Dataset360Loc, load_360Loc_data

    world_size = 4
    tps = 5
    expected_per_rank = math.ceil(13 * tps / world_size)  # ceil(65 / 4) = 17

    ranks = [
        Dataset360Loc(
            stage="train",
            data_root=loc360_sharding_root,
            times_per_scene=tps,
            height=64,
            width=128,
            rank=r,
            world_size=world_size,
            seed=1111,
        )
        for r in range(world_size)
    ]

    # Check static schedule disjointness & reshuffling across epochs 0 and 1.
    epoch_orders = []
    for epoch in (0, 1):
        seen_scenes = set()
        per_rank_scenes = []
        for ds in ranks:
            ds.set_epoch(epoch)
            scenes = ds.get_rank_scene_indices()
            assert len(scenes) >= 3
            assert len(seen_scenes.intersection(scenes)) == 0, f"Overlap across ranks at epoch {epoch}"
            seen_scenes.update(scenes)
            per_rank_scenes.append(tuple(scenes))
            assert len(ds) == expected_per_rank
        assert seen_scenes == set(range(13))
        epoch_orders.append(tuple(per_rank_scenes))
    assert epoch_orders[0] != epoch_orders[1], "set_epoch should reshuffle rank sequence assignments"

    # Iterate all 4 ranks at epoch=0 and verify actual yielded scene_idx disjointness & equal lengths.
    yielded_scenes_union = set()
    for ds in ranks:
        ds.set_epoch(0)
        rank_samples = list(ds)
        assert len(rank_samples) == expected_per_rank
        rank_scenes = {int(s["scene_idx"].item()) for s in rank_samples}
        assert rank_scenes == set(ds.get_rank_scene_indices())
        assert len(yielded_scenes_union.intersection(rank_scenes)) == 0
        yielded_scenes_union.update(rank_scenes)
    assert yielded_scenes_union == set(range(13))

    # Multi-worker DataLoader inside a single rank preserves total count and avoids cross-worker overlap.
    loader = load_360Loc_data(
        batch_size=1,
        stage="train",
        data_root=loc360_sharding_root,
        times_per_scene=tps,
        num_workers=2,
        height=64,
        width=128,
        rank=0,
        world_size=world_size,
        seed=1111,
    )
    batches = list(loader)
    assert len(batches) == expected_per_rank
    loader_scenes = {int(b["scene_idx"].item()) for b in batches}
    assert loader_scenes == set(loader.dataset.get_rank_scene_indices())


# ---------------------------------------------------------------------------
# 4. train_mp3d_double.py & train_360Loc_double.py CLI, LR math & --init-from
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name,required_flags",
    [
        (
            "train_mp3d_double.py",
            [
                "--py-config",
                "--work-dir",
                "--output-dir",
                "--data-root",
                "--init-from",
                "--resume-from",
                "--batch-size",
                "--grad-accum",
                "--lr",
                "--backbone-lr-scale",
                "--max-epochs",
                "--max-steps",
                "--save-freq",
                "--val-freq",
                "--save-final",
                "--num-workers",
                "--seed",
                "--use-checkpoint",
                "--lpips-checkpoint",
                "--lpips-max-hw",
            ],
        ),
        (
            "train_360Loc_double.py",
            [
                "--py-config",
                "--work-dir",
                "--output-dir",
                "--data-root",
                "--init-from",
                "--resume-from",
                "--batch-size",
                "--grad-accum",
                "--lr",
                "--backbone-lr-scale",
                "--max-epochs",
                "--max-steps",
                "--save-freq",
                "--val-freq",
                "--save-final",
                "--num-workers",
                "--seed",
                "--use-checkpoint",
                "--lpips-checkpoint",
                "--lpips-max-hw",
            ],
        ),
        (
            "evaluate_mp3d_double.py",
            ["--py-config", "--output-dir", "--data-root", "--ckpt", "--load-from"],
        ),
        (
            "evaluate_360Loc_double.py",
            ["--py-config", "--output-dir", "--data-root", "--ckpt", "--load-from"],
        ),
    ],
)
def test_train_and_eval_scripts_help_cli(script_name, required_flags):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_name), "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
    for flag in required_flags:
        assert flag in proc.stdout, f"Missing flag {flag} in {script_name} --help"


@pytest.mark.parametrize(
    "script_name,mod_name",
    [
        ("train_mp3d_double.py", "train_mp3d_double_mod"),
        ("train_360Loc_double.py", "train_360loc_double_mod"),
    ],
)
def test_train_lr_scheduler_optimizer_and_cli_overrides(script_name, mod_name, tmp_path):
    mmengine_cfg = pytest.importorskip("mmengine.config")
    mod = _load_script_module(script_name, mod_name)

    # 1. Closed-form multiplier checks: linear warmup + cosine decay to min_lr_ratio + clamp.
    total_steps = 1100
    warmup_steps = 100
    min_ratio = 0.1
    assert math.isclose(mod.compute_lr_multiplier(0, total_steps, warmup_steps, min_ratio), 0.01, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(49, total_steps, warmup_steps, min_ratio), 0.50, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(99, total_steps, warmup_steps, min_ratio), 1.00, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(100, total_steps, warmup_steps, min_ratio), 1.00, rel_tol=1e-9)
    # Cosine midpoint: step = warmup + decay/2 = 600 -> 0.5 * (1 + min_ratio) = 0.55
    assert math.isclose(mod.compute_lr_multiplier(600, total_steps, warmup_steps, min_ratio), 0.55, rel_tol=1e-9)
    # Cosine end & post-end clamp -> min_ratio
    assert math.isclose(mod.compute_lr_multiplier(total_steps, total_steps, warmup_steps, min_ratio), min_ratio, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(total_steps + 500, total_steps, warmup_steps, min_ratio), min_ratio, rel_tol=1e-9)
    # Zero warmup starts directly at peak 1.0 and decays cleanly.
    assert math.isclose(mod.compute_lr_multiplier(0, 100, 0, min_ratio), 1.0, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(50, 100, 0, min_ratio), 0.55, rel_tol=1e-9)
    assert math.isclose(mod.compute_lr_multiplier(100, 100, 0, min_ratio), min_ratio, rel_tol=1e-9)

    # 2. Optimizer excludes frozen parameters & keeps backbone LR strictly proportional under scheduler.step().
    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 4)
            self.frozen = torch.nn.Linear(4, 4)
            for p in self.frozen.parameters():
                p.requires_grad = False

    tiny = _TinyModel()
    base_lr = 1e-4
    bb_scale = 0.1
    opt = mod.build_optimizer(tiny, lr=base_lr, backbone_lr_scale=bb_scale, weight_decay=0.01)
    assert len(opt.param_groups) == 2
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    for p in tiny.frozen.parameters():
        assert id(p) not in opt_param_ids

    sched = mod.build_lr_scheduler(opt, total_steps=110, warmup_steps=10, min_lr_ratio=0.1)
    # LambdaLR sets initial lr for step=0 immediately upon construction.
    assert math.isclose(opt.param_groups[0]["lr"], base_lr * 0.1, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], base_lr * bb_scale * 0.1, rel_tol=1e-6)

    for step in range(1, 111):
        opt.step()
        sched.step()
        expected_mult = mod.compute_lr_multiplier(step, total_steps=110, warmup_steps=10, min_lr_ratio=0.1)
        assert math.isclose(opt.param_groups[0]["lr"], base_lr * expected_mult, rel_tol=1e-6)
        assert math.isclose(opt.param_groups[1]["lr"], base_lr * bb_scale * expected_mult, rel_tol=1e-6)

    # 3. CLI overrides propagation & conflict validation.
    cfg_rel = (
        "configs/OmniScene/omni_gs_512x1024_mp3d.py"
        if "mp3d" in script_name
        else "configs/OmniScene/omni_gs_512x1024_360Loc.py"
    )
    cfg = mmengine_cfg.Config.fromfile(str(REPO_ROOT / cfg_rel))
    assert mod.resolve_resolution(cfg) == (512, 1024)

    parser = mod.build_arg_parser()
    args = parser.parse_args([
        "--py-config", str(REPO_ROOT / cfg_rel),
        "--work-dir", str(tmp_path / "run_a"),
        "--batch-size", "3",
        "--grad-accum", "2",
        "--lr", "2e-4",
        "--seed", "1111",
        "--use-checkpoint", "false",
        "--lpips-checkpoint", "false",
        "--lpips-max-hw", "none",
    ])
    work_dir = mod.apply_cli_overrides(cfg, args)
    assert work_dir == str(tmp_path / "run_a")
    assert cfg.dataset_params.batch_size_train == 3
    assert cfg.gradient_accumulation_steps == 2
    assert math.isclose(cfg.lr, 2e-4)
    assert cfg.use_checkpoint is False
    assert cfg.model.use_checkpoint is False
    assert cfg.model.pixel_gs.use_checkpoint is False
    assert cfg.model.volume_gs.use_checkpoint is False
    assert cfg.use_lpips_checkpoint is False
    assert cfg.model.use_lpips_checkpoint is False
    assert cfg.lpips_max_hw is None
    assert cfg.model.lpips_max_hw is None

    bad_args = parser.parse_args([
        "--py-config", str(REPO_ROOT / cfg_rel),
        "--init-from", str(tmp_path / "a"),
        "--resume-from", str(tmp_path / "b"),
    ])
    with pytest.raises(ValueError, match="init-from"):
        mod.apply_cli_overrides(cfg, bad_args)

    # 4. resolve_resume_dir('latest') via symlink and highest checkpoint-N fallback.
    resume_work = tmp_path / "resume_work"
    ckpt_10 = resume_work / "checkpoint-10"
    ckpt_20 = resume_work / "checkpoint-20"
    ckpt_10.mkdir(parents=True)
    ckpt_20.mkdir(parents=True)
    assert mod.resolve_resume_dir("latest", str(resume_work)) == str(ckpt_20)
    os.symlink("checkpoint-10", str(resume_work / "latest"))
    assert mod.resolve_resume_dir("latest", str(resume_work)) == str(ckpt_10)


@pytest.mark.parametrize(
    "script_name,mod_name",
    [
        ("train_mp3d_double.py", "train_mp3d_init_mod"),
        ("train_360Loc_double.py", "train_360loc_init_mod"),
    ],
)
def test_train_init_from_strict_model_load_synthetic(script_name, mod_name, tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    mod = _load_script_module(script_name, mod_name)

    class _DummyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 2)

    torch.manual_seed(1111)
    src = _DummyNet()
    dst = _DummyNet()
    with torch.no_grad():
        for p in dst.parameters():
            p.zero_()

    ckpt_dir = tmp_path / "checkpoint-100"
    ckpt_dir.mkdir(parents=True)
    safetensors_torch.save_file(
        {k: v.detach().cpu().contiguous() for k, v in src.state_dict().items()},
        str(ckpt_dir / "model.safetensors"),
    )

    info = mod.load_init_weights(dst, str(ckpt_dir), allow_partial=False)
    assert info["loaded"] == len(src.state_dict())
    assert info["missing"] == 0 and info["unexpected"] == 0 and info["shape_mismatch"] == 0
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)

    # Missing key must fail loudly under strict load.
    bad_missing_dir = tmp_path / "bad_missing"
    bad_missing_dir.mkdir()
    partial_sd = {k: v.detach().cpu().contiguous() for k, v in src.state_dict().items() if k != "head.bias"}
    safetensors_torch.save_file(partial_sd, str(bad_missing_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="missing_keys"):
        mod.load_init_weights(dst, str(bad_missing_dir), allow_partial=False)

    # Shape mismatch must fail loudly under strict load.
    bad_shape_dir = tmp_path / "bad_shape"
    bad_shape_dir.mkdir()
    mismatch_sd = {k: v.detach().cpu().contiguous() for k, v in src.state_dict().items()}
    mismatch_sd["head.weight"] = torch.zeros(3, 4)
    safetensors_torch.save_file(mismatch_sd, str(bad_shape_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="shape_mismatches"):
        mod.load_init_weights(dst, str(bad_shape_dir), allow_partial=False)


def test_train_init_from_strict_real_hf_cross_dataset_load(monkeypatch):
    hf_dir = _find_hf_baselines_dir()
    if hf_dir is None or not (hf_dir / "omniscene_mp3d_160x320").is_dir():
        pytest.skip("HF baseline staging directory not present")

    mmengine_cfg = pytest.importorskip("mmengine.config")
    mod = _load_script_module("train_360Loc_double.py", "train_360loc_hf_init_mod")

    cfg = mmengine_cfg.Config.fromfile(str(REPO_ROOT / "configs/OmniScene/omni_gs_256x512_360Loc.py"))
    model = _build_model_on_cpu(cfg, monkeypatch)

    # Verify --init-from strictly loads an MP3D checkpoint into a 256x512 360Loc model (769/769).
    info = mod.load_init_weights(model, str(hf_dir / "omniscene_mp3d_160x320"), allow_partial=False)
    assert info["loaded"] == EXPECTED_STATE_DICT_KEYS
    assert info["total_model_keys"] == EXPECTED_STATE_DICT_KEYS
    assert info["missing"] == 0 and info["unexpected"] == 0 and info["shape_mismatch"] == 0


# ---------------------------------------------------------------------------
# 5. Rasterizer Gaussian sanitization, pixel scale clamp, & LPIPS zero-norm grad
# ---------------------------------------------------------------------------


def test_sanitize_gaussians_for_rasterizer_guards_nan_inf_and_overflow():
    from model.gaussian import _sanitize_gaussians_for_rasterizer

    means = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [0.5, 0.5, 2.0],
            [0.5, 0.5, 2.0],
            [0.5, 0.5, 2.0],
            [float("nan"), 0.0, 1.0],
            [0.5, 0.5, 2.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    rgbs = torch.full((6, 3), 0.5, dtype=torch.float32, requires_grad=True)
    opacity = torch.full((6, 1), 0.7, dtype=torch.float32, requires_grad=True)
    rotations = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [float("nan"), 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    scales = torch.tensor(
        [
            [0.05, 0.05, 0.05],
            [float("nan"), 0.05, 0.05],
            [1e20, float("inf"), 0.05],
            [0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05],
            [1e5, 0.0, -1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    m_out, c_out, o_out, r_out, s_out = _sanitize_gaussians_for_rasterizer(
        means, rgbs, opacity, rotations, scales
    )

    for t in (m_out, c_out, o_out, r_out, s_out):
        assert torch.isfinite(t).all()

    # Row 0 (valid) is preserved accurately.
    assert torch.allclose(m_out[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(s_out[0], torch.tensor([0.05, 0.05, 0.05]))
    assert torch.allclose(o_out[0], torch.tensor([0.7]))

    # Non-finite rows (1, 2, 3, 4) have zeroed opacity & unit default rotation.
    for bad_idx in (1, 2, 3, 4):
        assert o_out[bad_idx].item() == 0.0
        assert torch.allclose(r_out[bad_idx], torch.tensor([1.0, 0.0, 0.0, 0.0]))

    # Row 5 (zero quat + extreme/negative scale) is clamped & normalized cleanly.
    assert torch.allclose(r_out[5], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert math.isclose(s_out[5].min().item(), 1e-6, rel_tol=1e-6)
    assert math.isclose(s_out[5].max().item(), 3.0, rel_tol=1e-6)

    # Backward through sanitizer produces 100% finite gradients (no NaN leakage).
    loss = m_out.sum() + c_out.sum() + o_out.sum() + r_out.sum() + s_out.sum()
    loss.backward()
    for t in (means, rgbs, opacity, rotations, scales):
        assert torch.isfinite(t.grad).all()
        assert t.grad[1:5].abs().max().item() == 0.0


def test_lpips_normalize_tensor_zero_input_finite_grad():
    from model.losses import normalize_tensor

    x = torch.zeros(1, 64, 4, 4, dtype=torch.float32, requires_grad=True)
    y = normalize_tensor(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_pixel_scale_act_clamps_overflow_logits(monkeypatch):
    mmengine_cfg = pytest.importorskip("mmengine.config")
    for rel_path in (
        "configs/OmniScene/omni_gs_512x1024_mp3d.py",
        "configs/OmniScene/omni_gs_512x1024_360Loc.py",
    ):
        cfg = mmengine_cfg.Config.fromfile(str(REPO_ROOT / rel_path))
        model = _build_model_on_cpu(cfg, monkeypatch)
        logits = torch.tensor([-50.0, 0.0, 4.5, 100.0], dtype=torch.float32, requires_grad=True)
        scales = model.pixel_gs.scale_act(logits)
        assert torch.isfinite(scales).all()
        assert scales.min().item() > 0.0 and scales.max().item() <= 3.0
        # Normal logit 4.5 (exp(4.5)*0.01 = 0.9002) stays untouched.
        assert math.isclose(scales[2].item(), math.exp(4.5) * 0.01, rel_tol=1e-5)
        scales.sum().backward()
        assert torch.isfinite(logits.grad).all()
