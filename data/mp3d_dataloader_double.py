from pathlib import Path
import os
import random
import warnings

import numpy as np
from PIL import Image
import torch
from torch import Generator
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as tf
from einops import repeat

from model.utils.ops import get_panorama_ray_directions, get_rays

test_datasets = [
    {'name': 'm3d', 'dis': 0.1},
    {'name': 'm3d', 'dis': 0.25},
    {'name': 'm3d', 'dis': 0.5},
    {'name': 'm3d', 'dis': 0.75},
    {'name': 'm3d', 'dis': 1.0},
    {'name': 'residential', 'dis': 0.15},
    {'name': 'replica', 'dis': 0.5},
]
DEFAULT_PANO_GRF_ROOT = "datasets/pano_grf"
pano_width = 320
pano_height = 160


def resolve_pano_grf_root(data_root=None) -> Path:
    if data_root:
        return Path(data_root)
    return Path(os.environ.get("CYLINDERSPLAT_PANO_GRF", DEFAULT_PANO_GRF_ROOT))


class DatasetMP3D(Dataset):
    def __init__(
        self,
        stage='train',
        data_root=None,
        novel_only: bool = False,
        height: int = pano_height,
        width: int = pano_width,
    ):
        super().__init__()
        self.stage = stage
        self.novel_only = bool(novel_only)
        self.to_tensor = tf.ToTensor()
        # NOTE: update near & far; remember to DISABLE `apply_bounds_shim` in encoder
        self.near = 0.45
        self.far = 10.0
        self.width = int(width)
        self.height = int(height)
        self._warned_missing_depth = set()

        # scan folders under pano_grf root
        if stage == "predict":
            stage = "test"

        root_base = resolve_pano_grf_root(data_root)
        native_height = 512
        resolution = f"{native_height * 2}x{native_height}"
        if stage == "test":
            self.roots = []
            split_defs = test_datasets
            for test_dataset in split_defs:
                name = test_dataset["name"]
                dis = test_dataset["dis"]
                self.roots.append(
                    root_base / f"png_render_{stage}_{resolution}_seq_len_3_{name}_dist_{dis}"
                )
        else:
            split_defs = [{'name': 'm3d', 'dis': 0.5}]
            self.roots = [root_base / f"png_render_{stage}_{resolution}_seq_len_3_m3d_dist_0.5"]

        data = []
        for root, split_def in zip(self.roots, split_defs):
            if not root.exists():
                continue
            scenes = sorted(
                f for f in os.listdir(root)
                if not f.startswith(".") and "DS_Store" not in f and (root / f).is_dir()
            )
            for s in scenes:
                data.append({
                    'root': root,
                    'scene_id': s,
                    'name': split_def["name"],
                    'dis': split_def["dis"],
                    'baseline': split_def["dis"] * 2,
                })
        if len(data) == 0:
            raise FileNotFoundError(
                f"No PanoGRF/MP3D scenes found under '{root_base}' (stage='{stage}'). "
                f"Set CYLINDERSPLAT_PANO_GRF or pass --data-root pointing to the directory containing "
                f"png_render_{stage}_{resolution}_seq_len_3_* folders."
            )
        self.data = data
        self.direction = get_panorama_ray_directions(self.height, self.width)

    def _warn_missing_once(self, kind: str, sample_path: str) -> None:
        if kind not in self._warned_missing_depth:
            self._warned_missing_depth.add(kind)
            warnings.warn(
                f"Optional depth file '{kind}' not found (e.g., {sample_path}); "
                f"falling back to zeros so RGB evaluation can proceed. "
                f"For exact Omni-Scene* reproduction (metric depth input + PCC), "
                f"also extract eval/pano_grf_evalsets_depth.tar from HF eacsai/CylinderSplat.",
                RuntimeWarning,
                stacklevel=3,
            )

    def __getitem__(self, idx):
        data = self.data[idx].copy()
        scene = data['scene_id']
        scene_path = data['root'] / scene
        views = sorted(
            f for f in os.listdir(scene_path)
            if not f.startswith(".") and "DS_Store" not in f and (scene_path / f).is_dir()
        )

        # Load the images.
        rgbs_path = [str(scene_path / v / 'rgb.png') for v in views]
        context_indices = torch.tensor([0, 2])
        target_indices = torch.tensor([1]) if self.novel_only else torch.tensor([0, 1, 2])
        context_images = [rgbs_path[i] for i in context_indices]
        target_images = [rgbs_path[i] for i in target_indices]
        context_images = self.convert_images(context_images)
        target_images = self.convert_images(target_images)

        # Load relative depth (DepthAnything) for PCC evaluation; gracefully fall back to zeros if absent.
        depths_path = [str(scene_path / v / 'depth_anywhere.png') for v in views]
        context_depths, _ = self.convert_depth_images([depths_path[i] for i in context_indices], kind="depth_anywhere.png")
        target_depths, has_gt_depth = self.convert_depth_images([depths_path[i] for i in target_indices], kind="depth_anywhere.png")

        # Load metric depth & confidence (UniK3D) used by the pixel branch; fall back to zeros if absent.
        depths_m_path = [str(scene_path / v / 'depth_metric.npy') for v in views]
        confs_m_path = [str(scene_path / v / 'depth_conf.npy') for v in views]
        context_m_depths = self.convert_depths([depths_m_path[i] for i in context_indices], kind="depth_metric.npy")
        target_m_depths = self.convert_depths([depths_m_path[i] for i in target_indices], kind="depth_metric.npy")

        context_m_confs = self.convert_depths([confs_m_path[i] for i in context_indices], kind="depth_conf.npy")
        target_m_confs = self.convert_depths([confs_m_path[i] for i in target_indices], kind="depth_conf.npy")

        context_depths = context_depths.clamp(min=0.)
        target_depths = target_depths.clamp(min=0.)

        # load camera
        trans_path = [scene_path / v / 'tran.txt' for v in views]
        rots_path = [scene_path / v / 'rot.txt' for v in views]
        trans = []
        rots = []
        for tran_path, rot_path in zip(trans_path, rots_path):
            trans.append(np.loadtxt(tran_path))
            rots.append(np.loadtxt(rot_path))
        trans = torch.tensor(np.array(trans))
        rots = torch.tensor(np.array(rots))
        extrinsics = self.convert_poses(trans, rots)

        intrinsics = torch.eye(3, dtype=torch.float32)
        fx, fy, cx, cy = 0.25, 0.5, 0.5, 0.5
        intrinsics[0, 0] = fx
        intrinsics[1, 1] = fy
        intrinsics[0, 2] = cx
        intrinsics[1, 2] = cy
        intrinsics = repeat(intrinsics, "h w -> b h w", b=len(extrinsics)).clone()

        input_dict = {"rgb": context_images}

        # process rays
        output_fovxs = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        output_fovys = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
        input_directions = output_directions = self.direction.unsqueeze(0)
        input_rays_o, input_rays_d = get_rays(
            input_directions, extrinsics[context_indices], keepdim=True, normalize=False)
        output_rays_o, output_rays_d = get_rays(
            output_directions, extrinsics[target_indices], keepdim=True, normalize=False)

        input_dict_pix = {
            "depth_m": context_m_depths,
            "conf_m": context_m_confs,
            "ck": torch.zeros(1, 3, 3),
            "c2w": extrinsics[context_indices],
            "cx": torch.tensor([cx]),
            "cy": torch.tensor([cy]),
            "fx": torch.tensor([fx]),
            "fy": torch.tensor([fy]),
            "rays_o": input_rays_o,
            "rays_d": input_rays_d,
        }

        input_dict_vol = {"w2i": torch.inverse(extrinsics[context_indices])}

        output_dict = {
            "rgb": target_images,
            "depth": target_depths,
            "depth_m": target_m_depths,
            "conf_m": target_m_confs,
            "c2w": extrinsics[target_indices],
            "fovx": output_fovxs,
            "fovy": output_fovys,
            "rays_o": output_rays_o,
            "rays_d": output_rays_d,
        }

        scene_name = str(data['name']) + "_" + str(data['dis'])
        return {
            "outputs": output_dict,
            "inputs": input_dict,
            "inputs_pix": input_dict_pix,
            "inputs_vol": input_dict_vol,
            "scene": scene_name,
            "scene_id": scene,
            "has_gt_depth": has_gt_depth,
        }

    def convert_poses(self, trans, rots):
        b, _ = trans.shape
        c2w = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        c2w[:, :3, :3] = rots
        c2w[:, :3, 3] = -trans
        return c2w

    def convert_images(self, images):
        torch_images = []
        for image_path in images:
            with Image.open(image_path) as image:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                if image.size != (self.width, self.height):
                    image = image.resize([self.width, self.height], Image.LANCZOS)
                torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def convert_depth_images(self, images, kind="depth_anywhere.png"):
        torch_images = []
        all_present = True
        for image_path in images:
            if os.path.exists(image_path):
                with Image.open(image_path) as image:
                    if image.size != (self.width, self.height):
                        image = image.resize([self.width, self.height], Image.LANCZOS)
                    torch_images.append(self.to_tensor(image))
            else:
                all_present = False
                self._warn_missing_once(kind, str(image_path))
                torch_images.append(torch.zeros((1, self.height, self.width), dtype=torch.float32))
        return torch.stack(torch_images), all_present

    def convert_depths(self, depths, kind="depth_metric.npy"):
        torch_depths = []
        for depth_path in depths:
            if os.path.exists(depth_path):
                depth = np.load(depth_path, allow_pickle=False)
                depth = torch.tensor(depth, dtype=torch.float32)
                if depth.ndim == 2:
                    depth = depth.unsqueeze(0)
                if depth.shape[-2:] != (self.height, self.width):
                    depth = F.interpolate(
                        depth.unsqueeze(0),
                        size=(self.height, self.width),
                        mode='bilinear',
                        align_corners=False,
                    ).squeeze(0)
                torch_depths.append(depth)
            else:
                self._warn_missing_once(kind, str(depth_path))
                torch_depths.append(torch.zeros((1, self.height, self.width), dtype=torch.float32))
        return torch.stack(torch_depths)

    def get_bound(self, bound, num_views):
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __len__(self) -> int:
        return len(self.data)


def get_generator(seed):
    generator = Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def load_MP3D_data(
    batch_size,
    stage='train',
    data_root=None,
    novel_only: bool = False,
    num_workers=None,
    height: int = pano_height,
    width: int = pano_width,
    shuffle=None,
):
    """Build DataLoader for MP3D / PanoGRF panoramic evaluation or training."""
    MP3D = DatasetMP3D(
        stage=stage,
        data_root=data_root,
        novel_only=novel_only,
        height=height,
        width=width,
    )

    if num_workers is None:
        env_workers = os.environ.get("CYLINDERSPLAT_NUM_WORKERS")
        if env_workers is not None:
            num_workers = int(env_workers)
        else:
            num_workers = min(8, os.cpu_count() or 1)

    if shuffle is None:
        shuffle = (stage == 'train')
    else:
        shuffle = bool(shuffle)

    if stage == 'train':
        seed = 1234
        persistent_workers = num_workers > 0
    elif stage == 'val':
        seed = 3456
        persistent_workers = num_workers > 0
    elif stage == 'test':
        seed = 2345
        persistent_workers = False
    else:
        seed = 6789
        persistent_workers = num_workers > 0

    dataloader = DataLoader(
        MP3D,
        batch_size=batch_size,
        num_workers=num_workers,
        generator=get_generator(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=shuffle,
    )
    return dataloader
