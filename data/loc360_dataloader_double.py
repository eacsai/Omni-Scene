from functools import cached_property
import json
import math
import os
from pathlib import Path
import random
from typing import Literal
import warnings

from einops import repeat
from jaxtyping import Float
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import Generator, Tensor
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
import torchvision.transforms as tf

from model.utils.ops import get_panorama_ray_directions, get_rays

DEFAULT_360LOC_ROOT = "datasets/360Loc"
pano_width = 320
pano_height = 160

w2w = torch.tensor([  # X -> X, Z -> Y, Y -> -Z
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, -1, 0, 0],
    [0, 0, 0, 1],
]).float()


def resolve_360loc_root(data_root=None) -> Path:
    if data_root:
        return Path(data_root)
    return Path(os.environ.get("CYLINDERSPLAT_360LOC", DEFAULT_360LOC_ROOT))


def _resolve_image_path(path) -> Path:
    """Return ``path`` if present, else a ``.png`` sibling for ``.jpg`` paths."""
    p = Path(path)
    if p.exists():
        return p
    if p.suffix.lower() == ".jpg":
        png = p.with_suffix(".png")
        if png.exists():
            return png
    return p


def one_sample(scene, extrinsics, stage="train", i=0):
    num_views, _, _ = extrinsics.shape
    context_gap = 4

    if stage == "val":
        index_context_left = (num_views - context_gap - 1) * (i + 1) / max((100 + 1), 1)
        index_context_left = int(index_context_left)
    else:
        index_context_left = torch.randint(context_gap, (num_views - context_gap - 1), (1,)).item()

    return (
        torch.tensor([index_context_left]),
        torch.tensor((index_context_left - context_gap // 2, index_context_left, index_context_left + context_gap // 2)),
    )


def two_sample(
    scene,
    extrinsics,
    times_per_scene,
    stage="train",
    i=0,
    novel_only: bool = False,
    generator=None,
):
    num_views, _, _ = extrinsics.shape
    min_gap = max_gap = 3
    max_gap = min(num_views - 1, min_gap)

    context_gap = torch.randint(
        min_gap,
        max_gap + 1,
        size=tuple(),
        device='cpu',
        generator=generator,
    ).item()

    if stage in ("val", "test"):
        index_context_left = (num_views - context_gap - 1) * i / max((times_per_scene - 1), 1)
        index_context_left = int(index_context_left)
    else:
        index_context_left = torch.randint(
            num_views - context_gap,
            size=tuple(),
            device='cpu',
            generator=generator,
        ).item()
    index_context_right = index_context_left + context_gap

    if novel_only:
        index_target = torch.arange(
            index_context_left + 1,
            index_context_right,
            device='cpu',
        )
    else:
        index_target = torch.arange(
            index_context_left,
            index_context_right + 1,
            device='cpu',
        )

    return (
        torch.tensor((index_context_left, index_context_right)),
        index_target,
    )


def sample(scene, extrinsics, times_per_scene, stage="train", gap=2, i=0):
    num_views, _, _ = extrinsics.shape
    min_gap = max_gap = gap
    max_gap = min(num_views - 1, min_gap)

    context_gap = torch.randint(
        min_gap,
        max_gap + 1,
        size=tuple(),
        device='cpu',
    ).item()

    if stage == "val":
        index_context_left = (num_views - context_gap - 1) * i / max((times_per_scene - 1), 1)
        index_context_left = int(index_context_left)
    else:
        index_context_left = torch.randint(
            num_views - context_gap,
            size=tuple(),
            device='cpu',
        ).item()
    index_context_right = index_context_left + context_gap

    index_context = torch.arange(
        start=index_context_left,
        end=index_context_right + 1,
        step=2,
        device='cpu',
    )

    index_target = torch.arange(
        index_context_left,
        index_context_right + 1,
        device='cpu',
    )

    return (
        index_context,
        index_target,
    )


class Dataset360Loc(IterableDataset):
    def __init__(
        self,
        stage,
        data_root=None,
        novel_only: bool = False,
        times_per_scene=None,
        height: int = pano_height,
        width: int = pano_width,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 1111,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.novel_only = bool(novel_only)
        self.to_tensor = tf.ToTensor()
        self.near = 0.45
        self.far = 50
        self.width = int(width)
        self.height = int(height)
        self.world_size = max(1, int(world_size))
        self.rank = int(rank)
        if not (0 <= self.rank < self.world_size):
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size, got rank={self.rank}, world_size={self.world_size}"
            )
        self.seed = int(seed)
        self.epoch = 0
        self._warned_missing_depth = set()

        if stage == "train":
            locations = ['concourse', 'hall', 'piatrium']
        else:
            locations = ['atrium']
        root = resolve_360loc_root(data_root)
        self.data = []
        for location in locations:
            for folder in ('mapping', 'query_360'):
                folder_path = root / location / folder
                if not folder_path.exists():
                    continue
                seqs = sorted(
                    p for p in folder_path.glob('*360*')
                    if p.is_dir() and not p.name.startswith('.')
                )
                self.data.extend(seqs)

        if len(self.data) == 0:
            raise FileNotFoundError(
                f"No 360Loc sequences found under '{root}' (stage='{stage}', locations={locations}). "
                f"Set CYLINDERSPLAT_360LOC or pass --data-root pointing to the directory containing "
                f"atrium/{{mapping,query_360}}/*360* folders."
            )

        self.scene_names = [
            f"{example_path.parts[-3]}-{example_path.parts[-1]}"
            for example_path in self.data
        ]

        if times_per_scene is not None:
            self.times_per_scene = int(times_per_scene)
        else:
            self.times_per_scene = 1000 if self.stage == "train" else 10
        self.load_images = True
        self.direction = get_panorama_ray_directions(self.height, self.width)

    def _warn_missing_once(self, kind: str, sample_path: str) -> None:
        if self.stage == "train" and kind.startswith("depthanywhere"):
            return
        if kind not in self._warned_missing_depth:
            self._warned_missing_depth.add(kind)
            warnings.warn(
                f"Optional depth file '{kind}' not found (e.g., {sample_path}); "
                f"falling back to zeros so RGB evaluation can proceed. "
                f"For exact Omni-Scene* reproduction (metric depth input + PCC), "
                f"also extract eval/360Loc_atrium_depth.tar from HF eacsai/CylinderSplat.",
                RuntimeWarning,
                stacklevel=3,
            )

    def set_epoch(self, epoch: int) -> None:
        """Set epoch index for deterministic per-epoch sequence shuffling across DDP ranks."""
        self.epoch = int(epoch)

    def shuffle(self, lst: list, generator=None) -> list:
        indices = torch.randperm(len(lst), generator=generator)
        return [lst[x] for x in indices]

    def _samples_per_rank(self) -> int:
        if self.times_per_scene <= 0:
            return 0
        total = len(self.data) * self.times_per_scene
        if self.stage != "train" or self.world_size <= 1:
            return total
        max_seqs_per_rank = math.ceil(len(self.data) / self.world_size)
        return max(max_seqs_per_rank, math.ceil(total / self.world_size))

    def _get_rank_schedule(self):
        """Return list of (scene_idx, example_path, num_samples) assigned to this rank for self.epoch."""
        indexed_data = list(enumerate(self.data))
        if self.times_per_scene <= 0:
            return []
        if self.stage != "train":
            return [(scene_idx, path, self.times_per_scene) for scene_idx, path in indexed_data]

        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch * 10007)
        shuffled = self.shuffle(indexed_data, generator=gen)

        if self.world_size == 1:
            return [(scene_idx, path, self.times_per_scene) for scene_idx, path in shuffled]

        n_seqs = len(shuffled)
        if n_seqs >= self.world_size:
            rank_items = [
                item for idx, item in enumerate(shuffled)
                if idx % self.world_size == self.rank
            ]
        else:
            rank_items = [shuffled[self.rank % n_seqs]]

        target_per_rank = self._samples_per_rank()
        n_local = len(rank_items)
        base = target_per_rank // n_local
        rem = target_per_rank % n_local
        return [
            (scene_idx, path, base + (1 if local_i < rem else 0))
            for local_i, (scene_idx, path) in enumerate(rank_items)
        ]

    def get_rank_scene_indices(self):
        """Return the scene indices assigned to this rank for the current epoch."""
        return [scene_idx for scene_idx, _, _ in self._get_rank_schedule()]

    def load_extrinsics(self, example_path):
        example = example_path / 'camera_pose.json'
        with open(example) as f:
            example = json.load(f)
        frames, extrinsics_orig = list(example.keys()), list(example.values())
        extrinsics_orig = torch.tensor(extrinsics_orig)
        return frames, extrinsics_orig

    @cached_property
    def total_frames(self):
        extrinsics = [self.load_extrinsics(example)[1] for example in self.data]
        return sum(len(e) for e in extrinsics)

    def __iter__(self):
        schedule = self._get_rank_schedule()

        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0
        if worker_info is not None:
            worker_id = worker_info.id
            schedule = [
                item
                for item_idx, item in enumerate(schedule)
                if item_idx % worker_info.num_workers == worker_info.id
            ]

        sample_gen = None
        if self.stage == "train":
            sample_gen = torch.Generator()
            sample_gen.manual_seed(
                self.seed + self.epoch * 100003 + self.rank * 1009 + worker_id * 37
            )

        for scene_idx, example_path, seq_samples in schedule:
            frames, extrinsics_orig = self.load_extrinsics(example_path)
            scene = self.scene_names[scene_idx]

            images_u8 = None
            if self.stage == "train":
                images_path = [example_path / 'image' / frame for frame in frames]
                images_u8 = self.convert_images_uint8(images_path)

            for sample_i in range(seq_samples):
                context_indices, target_indices = two_sample(
                    scene,
                    extrinsics_orig,
                    seq_samples,
                    stage=self.stage,
                    i=sample_i,
                    novel_only=self.novel_only,
                    generator=sample_gen,
                )
                if context_indices is None:
                    break

                context_extrinsics = extrinsics_orig[context_indices]
                target_extrinsics = extrinsics_orig[target_indices]
                ref_extrinsics = context_extrinsics[:1]
                target_extrinsics_relative = torch.inverse(ref_extrinsics) @ target_extrinsics
                context_extrinsics_relative = torch.inverse(ref_extrinsics) @ context_extrinsics

                # Load the images (convert uint8 slice -> float32 [0, 1] per sample on train).
                if self.stage == "train":
                    context_images = images_u8[context_indices].to(dtype=torch.float32).div_(255.0)
                    target_images = images_u8[target_indices].to(dtype=torch.float32).div_(255.0)
                else:
                    context_images_path = [example_path / 'image' / frames[j] for j in context_indices]
                    context_images = self.convert_images(context_images_path)
                    target_images_path = [example_path / 'image' / frames[j] for j in target_indices]
                    target_images = self.convert_images(target_images_path)

                input_dict = {"rgb": context_images}

                # Load depth files (gracefully fall back to zeros if optional depth archives are absent).
                index = torch.cat((context_indices, target_indices))
                depths_path = [
                    example_path / 'depthanywhere' / f"{Path(frames[j]).stem}_depth_anywhere.png"
                    for j in index
                ]
                depths_m_path = [
                    example_path / 'depth_metric' / f"{Path(frames[j]).stem}_depth.npy"
                    for j in index
                ]
                confs_m_path = [
                    example_path / 'depth_metric' / f"{Path(frames[j]).stem}_conf.npy"
                    for j in index
                ]

                target_index = len(context_indices)

                context_depths, _ = self.convert_depth_images(depths_path[:target_index], kind="depthanywhere/*_depth_anywhere.png")
                target_depths, has_gt_depth = self.convert_depth_images(depths_path[target_index:], kind="depthanywhere/*_depth_anywhere.png")
                context_depths = context_depths.clamp(min=0.)
                target_depths = target_depths.clamp(min=0.)

                context_m_depths = self.convert_depths(depths_m_path[:target_index], kind="depth_metric/*_depth.npy")
                target_m_depths = self.convert_depths(depths_m_path[target_index:], kind="depth_metric/*_depth.npy")

                context_m_confs = self.convert_depths(confs_m_path[:target_index], kind="depth_metric/*_conf.npy")
                target_m_confs = self.convert_depths(confs_m_path[target_index:], kind="depth_metric/*_conf.npy")

                # process rays
                output_fovxs = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
                output_fovys = torch.deg2rad(torch.tensor([90], dtype=torch.float32)).repeat(len(target_indices))
                input_directions = output_directions = self.direction.unsqueeze(0)

                input_rays_o, input_rays_d = get_rays(
                    input_directions, context_extrinsics_relative, keepdim=True, normalize=False)
                output_rays_o, output_rays_d = get_rays(
                    output_directions, target_extrinsics_relative, keepdim=True, normalize=False)
                fx, fy, cx, cy = 0.25, 0.5, 0.5, 0.5

                input_dict_pix = {
                    "depth_m": context_m_depths,
                    "conf_m": context_m_confs,
                    "ck": torch.zeros(1, 3, 3),
                    "c2w": context_extrinsics_relative,
                    "cx": torch.tensor([cx]),
                    "cy": torch.tensor([cy]),
                    "fx": torch.tensor([fx]),
                    "fy": torch.tensor([fy]),
                    "rays_o": input_rays_o,
                    "rays_d": input_rays_d,
                }

                input_dict_vol = {"w2i": torch.inverse(context_extrinsics_relative)}

                output_dict = {
                    "rgb": target_images,
                    "depth": target_depths,
                    "depth_m": target_m_depths,
                    "conf_m": target_m_confs,
                    "c2w": target_extrinsics_relative,
                    "fovx": output_fovxs,
                    "fovy": output_fovys,
                    "rays_o": output_rays_o,
                    "rays_d": output_rays_d,
                }

                yield {
                    "outputs": output_dict,
                    "inputs": input_dict,
                    "inputs_pix": input_dict_pix,
                    "inputs_vol": input_dict_vol,
                    "scene_idx": torch.tensor(scene_idx, dtype=torch.long),
                    "sample_idx": torch.tensor(sample_i, dtype=torch.long),
                    "has_gt_depth": torch.tensor(has_gt_depth, dtype=torch.bool),
                }

            del images_u8

    def convert_depths(self, depths, kind="depth_metric/*_depth.npy"):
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
                        mode='nearest',
                    ).squeeze(0)
                torch_depths.append(depth)
            else:
                self._warn_missing_once(kind, str(depth_path))
                torch_depths.append(torch.zeros((1, self.height, self.width), dtype=torch.float32))
        return torch.stack(torch_depths)

    def convert_images_uint8(self, images):
        """Load RGB frames into a pre-allocated uint8 tensor [N, 3, H, W] (4x less RAM than float32)."""
        out = torch.empty((len(images), 3, self.height, self.width), dtype=torch.uint8)
        for idx, image_path in enumerate(images):
            resolved = _resolve_image_path(image_path)
            with Image.open(resolved) as image:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                if image.size != (self.width, self.height):
                    image = image.resize([self.width, self.height], Image.LANCZOS)
                arr = np.array(image, dtype=np.uint8, copy=True)
                out[idx] = torch.from_numpy(arr).permute(2, 0, 1)
        return out

    def convert_images(self, images):
        torch_images = []
        for image_path in images:
            resolved = _resolve_image_path(image_path)
            with Image.open(resolved) as image:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                if image.size != (self.width, self.height):
                    image = image.resize([self.width, self.height], Image.LANCZOS)
                torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def convert_depth_images(self, images, kind="depthanywhere/*_depth_anywhere.png"):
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

    def convert_poses(self, context_extrinsics, target_extrinsics):
        c2w = torch.inverse(context_extrinsics) @ target_extrinsics
        c2w = w2w @ c2w
        return c2w

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __len__(self) -> int:
        return self._samples_per_rank()


def get_generator(seed):
    generator = Generator()
    generator.manual_seed(seed)
    return generator


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


def load_360Loc_data(
    batch_size,
    stage='train',
    data_root=None,
    novel_only: bool = False,
    times_per_scene=None,
    num_workers=None,
    height: int = pano_height,
    width: int = pano_width,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 1111,
):
    """Build DataLoader for 360Loc panoramic evaluation or training."""
    Loc360 = Dataset360Loc(
        stage=stage,
        data_root=data_root,
        novel_only=novel_only,
        times_per_scene=times_per_scene,
        height=height,
        width=width,
        rank=rank,
        world_size=world_size,
        seed=seed,
    )

    if num_workers is None:
        num_workers = 1

    if stage == 'train':
        dl_seed = 1234 + int(rank)
        persistent_workers = False
    elif stage == 'val':
        dl_seed = 3456
        persistent_workers = False
    elif stage == 'test':
        dl_seed = 2345
        persistent_workers = False
    else:
        dl_seed = 6789
        persistent_workers = False

    dataloader = DataLoader(
        Loc360,
        batch_size=batch_size,
        num_workers=num_workers,
        generator=get_generator(dl_seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent_workers,
        shuffle=False,
    )
    return dataloader


def ply_post_opencv(data):
    camera_positions = data[:, :, 3].numpy()
    x = camera_positions[:, 0]
    y = camera_positions[:, 2]
    plt.figure()
    plt.plot(x, y, marker='o', color='b', label='Camera Trajectory')
    plt.axis('equal')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Camera Movement in XY Plane')
    plt.legend()
    plt.savefig("camera_trajectory_xy1.png", dpi=300)
    plt.close()


def ply_post(data):
    camera_positions = data[:, :, 3].numpy()
    x = camera_positions[:, 0]
    y = camera_positions[:, 1]
    plt.figure()
    plt.plot(x, y, marker='o', color='b', label='Camera Trajectory')
    plt.axis('equal')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Camera Movement in XY Plane')
    plt.legend()
    plt.savefig("camera_trajectory_xy2.png", dpi=300)
    plt.close()
