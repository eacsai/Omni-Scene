import os
import os.path as osp
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import imageio
from mmengine.model import BaseModule
from mmengine.registry import MODELS
import warnings
from einops import rearrange, einsum, repeat
from scipy.spatial.transform import Rotation as R
from plyfile import PlyData, PlyElement
from jaxtyping import Bool, Complex, Float, Inexact, Int, Integer, Num, Shaped, UInt
from torch import Tensor
from .gaussian import GaussianRenderer
from .losses import LPIPS, LossDepthTV
from .utils.image import maybe_resize
from .utils.benchmarker import Benchmarker
from .utils.interpolation import interpolate_extrinsics

from pano2cube import Equirec2Cube, Cube2Equirec
from vis_feat import single_features_to_RGB
import torchvision.transforms as transforms
to_pil_image = transforms.ToPILImage()


import matplotlib.cm as cm
import cv2

import torch
import numpy as np
import cv2
# import matplotlib.cm as cm # 不再需要 colormap

@torch.cuda.amp.autocast(enabled=False)
def transform_points(points, extrinsics):
    """
    使用相机外参矩阵变换一批点云。

    参数:
    points (torch.Tensor): 形状为 [B, N, 3] 的点云张量。
    extrinsics (torch.Tensor): 形状为 [B, 4, 4] 的相机外参(w2c)矩阵。

    返回:
    torch.Tensor: 形状为 [B, N, 3] 的变换后的点云张量。
    """
    points = points.float()
    extrinsics = extrinsics.float()
    # 获取批次大小 B 和点的数量 N
    B, N, _ = points.shape

    # 1. 将3D点云转换为齐次坐标
    # 创建一个形状为 [B, N, 1] 且值为1的张量
    ones = torch.ones((B, N, 1), device=points.device, dtype=points.dtype)
    # 沿着最后一个维度拼接，从 [B, N, 3] -> [B, N, 4]
    homogeneous_points = torch.cat([points, ones], dim=-1)

    # 2. 调整张量形状以进行批处理矩阵乘法
    # 我们需要将每个4x4矩阵与其对应的N个4x1向量相乘。
    # 为了高效地做到这一点，我们将点云张量转置为 [B, 4, N]
    # 这样就可以使用批处理矩阵乘法了。
    homogeneous_points_transposed = torch.transpose(homogeneous_points, 1, 2)

    # 3. 执行批处理矩阵乘法
    # [B, 4, 4] @ [B, 4, N] -> [B, 4, N]
    transformed_points_transposed = torch.matmul(extrinsics, homogeneous_points_transposed)

    # 4. 将结果转置回标准形状
    # [B, 4, N] -> [B, N, 4]
    transformed_points_homogeneous = torch.transpose(transformed_points_transposed, 1, 2)

    # 5. 将齐次坐标转换回3D坐标
    # 取出前三个分量 [x', y', z']
    transformed_points_3d = transformed_points_homogeneous[..., :3]

    # (可选) 处理w分量不为1的情况（通常在透视投影中出现，但在外参变换中w总是1）
    # w = transformed_points_homogeneous[..., 3:]
    # transformed_points_3d = transformed_points_homogeneous[..., :3] / w

    return transformed_points_3d

def onlyDepth(depth, save_name, invert=False):
    """
    将深度图保存为灰度（黑白）图像。

    Args:
        depth (torch.Tensor): 输入的深度张量 (例如, shape [H, W])。
        save_name (str): 保存图像的文件名。
        invert (bool): 是否反转灰度图。默认为 False (近黑远白)。
                       设置为 True 则 近白远黑。
    """
    # 1. 确保张量在 CPU 上并分离计算图
    depth = depth.cpu().detach()

    # 2. 处理无效值并归一化到 [0, 1]
    #    找到有效的深度值（非 NaN, 非 Inf）用于计算 min/max
    valid_depth = depth[torch.isfinite(depth)]

    if valid_depth.numel() == 0:
        # 如果没有有效深度值，创建一个全黑或全白的图像
        print(f"Warning: No finite depth values found for {save_name}. Saving black image.")
        h, w = depth.shape[:2] # 尝试获取原始尺寸
        grayscale_depth_uint8 = np.zeros((h, w), dtype=np.uint8)
    else:
        depth_min = valid_depth.min()
        depth_max = valid_depth.max()

        # 避免除以零（如果所有有效深度都相同）
        if depth_max == depth_min:
             # 可以选择全黑、全白或中间灰度
             print(f"Warning: Constant depth value found for {save_name}. Saving mid-gray image.")
             # 使用原始张量的值（可能是 Inf 或 NaN），将它们映射到一个固定值
             # 为了安全，我们创建一个固定值的数组
             grayscale_depth_uint8 = np.full(depth.shape, 128, dtype=np.uint8) # 中间灰度
        else:
            # 将有效范围归一化到 [0, 1]
            # 将原始张量中的值限制在有效范围内，并将 NaN/Inf 替换掉（例如替换为最大深度）
            # 这样可以确保所有值都参与归一化计算
            depth_clamped = torch.clamp(depth, depth_min, depth_max)
            depth_clamped[~torch.isfinite(depth)] = depth_max # 将无效值设为最远

            depth_normalized = (depth_clamped - depth_min) / (depth_max - depth_min)

            # 3. (可选) 反转灰度值
            if invert:
                # 近白远黑
                depth_normalized = 1.0 - depth_normalized

            # 4. 缩放到 [0, 255] 并转换为 uint8
            depth_scaled = depth_normalized * 255.0
            grayscale_depth_uint8 = depth_scaled.numpy().astype(np.uint8)

    # 5. 保存灰度图像
    cv2.imwrite(save_name, grayscale_depth_uint8)
    # print(f"Grayscale depth map saved to {save_name}") # 可以取消注释以确认保存

@MODELS.register_module()
class OmniGaussianOriginal360Loc(BaseModule):

    def __init__(self,
                 backbone=None,
                 neck=None,
                 pixel_gs=None,
                 volume_gs=None,
                 camera_args=None,
                 loss_args=None,
                 dataset_params=None,
                 use_checkpoint=False,
                 use_lpips_checkpoint=None,
                 lpips_max_hw=None,
                 task=None,
                 **kwargs,
                 ):

        super().__init__()

        assert pixel_gs is not None and volume_gs is not None
        self.use_checkpoint = use_checkpoint
        if backbone:
            self.backbone = MODELS.build(backbone)
        if neck:
            self.neck = MODELS.build(neck)
        self.pixel_gs = MODELS.build(pixel_gs)
        self.volume_gs = MODELS.build(volume_gs)
        self.dataset_params = dataset_params
        self.camera_args = camera_args
        self.loss_args = loss_args

        self.renderer = GaussianRenderer(self.device, **camera_args)

        if use_lpips_checkpoint is None:
            use_lpips_checkpoint = (
                bool(loss_args.get("use_lpips_checkpoint", False))
                if loss_args is not None
                else False
            )
        else:
            use_lpips_checkpoint = bool(use_lpips_checkpoint)
        if lpips_max_hw is None and loss_args is not None:
            lpips_max_hw = loss_args.get("lpips_max_hw", None)
        self.use_lpips_checkpoint = use_lpips_checkpoint
        self.lpips_max_hw = (
            (int(lpips_max_hw[0]), int(lpips_max_hw[1]))
            if lpips_max_hw is not None
            else None
        )

        # Perceptual loss
        if self.loss_args.weight_perceptual > 0 or self.loss_args.get("weight_perceptual_vol", 0) > 0:
            self.perceptual_loss = LPIPS(
                use_lpips_checkpoint=self.use_lpips_checkpoint,
                lpips_max_hw=self.lpips_max_hw,
            ).eval()
        else:
            self.perceptual_loss = None

        # record runtime
        self.benchmarker = Benchmarker()

        self.E2C = Equirec2Cube(equ_h=320, equ_w=640, cube_length=self.camera_args['resolution'][0])
        self.C2E = Cube2Equirec(cube_length=40, equ_h=80)

    def extract_img_feat(self, img, status="train"):
        """Extract features of images."""
        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W)

        if self.use_checkpoint and status != "test":
            img_feats = torch.utils.checkpoint.checkpoint(
                            self.backbone, img, use_reentrant=False)
        else:
            img_feats = self.backbone(img)
        img_feats = self.neck(img_feats) # BV, C, H, W
        img_feats_reshaped = []
        for img_feat in img_feats:
            _, C, H, W = img_feat.size()
            # single_features_to_RGB(img_feat)
            img_feats_reshaped.append(img_feat.view(B, N, C, H, W))
        return img_feats_reshaped

    def cube_extract_img_feat(self, img, status="train"):
        # TODO: transform panorama to cubemap
        cube_rgb = self.E2C(img.squeeze(1))
        """Extract features of images."""
        B, N, C, H, W = cube_rgb.size()
        cube_rgb = cube_rgb.view(B * N, C, H, W)

        if self.use_checkpoint and status != "test":
            img_feats = torch.utils.checkpoint.checkpoint(
                            self.backbone, cube_rgb, use_reentrant=False)
        else:
            img_feats = self.backbone(cube_rgb)
        img_feats = self.neck(img_feats) # BV, C, H, W
        img_feats_reshaped = []
        for img_feat in img_feats:
            _, C, H, W = img_feat.size()
            # TODO: transform cubemap to panorama
            panorama_feat = self.C2E(img_feat)
            single_features_to_RGB(panorama_feat)
            img_feats_reshaped.append(panorama_feat.unsqueeze(1))
        return img_feats_reshaped

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def plucker_embedder(
        self,
        rays_o,
        rays_d
    ):
        rays_o = rays_o.permute(0, 1, 4, 2, 3)
        rays_d = rays_d.permute(0, 1, 4, 2, 3)
        plucker = torch.cat([torch.cross(rays_o, rays_d, dim=2), rays_d], dim=2)
        return plucker

    def get_data(self, batch):

        # ================== batch data process ================== #
        device_id = self.device
        data_dict = {}
        # for img feature extraction
        data_dict["imgs"] = batch["inputs"]["rgb"].to(device_id, dtype=self.dtype)
        # for pixel-gs
        rays_o = batch["inputs_pix"]["rays_o"].to(device_id, dtype=self.dtype)
        rays_d = batch["inputs_pix"]["rays_d"].to(device_id, dtype=self.dtype)
        data_dict["rays_o"] = rays_o
        data_dict["rays_d"] = rays_d
        # TODO Panorama direction
        data_dict["pluckers"] = self.plucker_embedder(rays_o, rays_d)
        data_dict["fxs"] = batch["inputs_pix"]["fx"].to(device_id, dtype=self.dtype)
        data_dict["fys"] = batch["inputs_pix"]["fy"].to(device_id, dtype=self.dtype)
        data_dict["cxs"] = batch["inputs_pix"]["cx"].to(device_id, dtype=self.dtype)
        data_dict["cys"] = batch["inputs_pix"]["cy"].to(device_id, dtype=self.dtype)
        data_dict["c2ws"] = batch["inputs_pix"]["c2w"].to(device_id, dtype=self.dtype)
        data_dict["cks"] = batch["inputs_pix"]["ck"].to(device_id, dtype=self.dtype)
        data_dict["depths"] = batch["inputs_pix"]["depth_m"].to(device_id, dtype=self.dtype)
        data_dict["confs"] = batch["inputs_pix"]["conf_m"].to(device_id, dtype=self.dtype)
        # for volume-gs
        img_metas = []
        bs, v, c, h, w = batch["inputs"]["rgb"].shape
        with torch.cuda.amp.autocast(enabled=False):
            for w2i in batch["inputs_vol"]["w2i"]:
                w2i = w2i.to(device_id, dtype=torch.float32)
                # 1. 動態獲取當前樣本的視圖數量 v
                v = w2i.shape[0]
                if v < 2: # 如果視圖少於2個，無法計算相對姿態，跳過或只用絕對姿態
                    img_metas.append({"lidar2img": w2i, "img_shape": [[h, w]] * v})
                    continue

                # 2. 循環遍歷每一個視圖，將其輪流作為參考視圖 (reference camera)
                for i in range(v):
                    # 複製一份原始姿態，以防修改原數據
                    w2i_relative = w2i.clone()

                    # 選取第 i 個視圖作為參考相機
                    ref_cam = w2i[i]

                    # 計算參考相機的逆矩陣，用於將世界坐標轉換到該相機的坐標系
                    ref_cam_inv = ref_cam.inverse()

                    # 3. 使用向量化操作，將所有視圖的姿態都轉換為相對於 ref_cam 的姿態
                    w2i_relative = w2i @ ref_cam_inv

                    # 4. 將這一組增強後的相對姿態添加到 meta 列表中
                    img_metas.append({"lidar2img": w2i_relative, "img_shape": [[h, w]] * v})
        data_dict["img_metas"] = img_metas
        # for render and loss and eval
        data_dict["output_imgs"] = batch["outputs"]["rgb"].to(device_id, dtype=self.dtype)
        data_dict["output_depths"] = batch["outputs"]["depth"].to(device_id, dtype=self.dtype)
        data_dict["output_depths_m"] = batch["outputs"]["depth_m"].to(device_id, dtype=self.dtype)
        data_dict["output_confs_m"] = batch["outputs"]["conf_m"].to(device_id, dtype=self.dtype)
        depth_m = rearrange(batch["outputs"]["depth_m"], "b v c h w -> b v h w c")
        data_dict["output_positions"] = (batch["outputs"]["rays_o"] + batch["outputs"]["rays_d"] * \
                            depth_m).to(device_id, dtype=self.dtype)
        data_dict["output_rays_o"] = batch["outputs"]["rays_o"].to(device_id, dtype=self.dtype)
        data_dict["output_rays_d"] = batch["outputs"]["rays_d"].to(device_id, dtype=self.dtype)
        data_dict["output_c2ws"] = batch["outputs"]["c2w"].to(device_id, dtype=self.dtype)
        data_dict["output_fovxs"] = batch["outputs"]["fovx"].to(device_id, dtype=self.dtype)
        data_dict["output_fovys"] = batch["outputs"]["fovy"].to(device_id, dtype=self.dtype)

        data_dict["bin_token"] = 'test'

        return data_dict

    def configure_optimizers(self, lr):
        backbone_layers = torch.nn.ModuleList([self.backbone])
        backbone_layers_params = list(map(id, backbone_layers.parameters()))
        base_params = list(filter(lambda p: id(p) not in backbone_layers_params, self.parameters()))

        opt = torch.optim.AdamW(
            [{'params': base_params}, {'params': backbone_layers.parameters(), 'lr': lr*0.1}],
            lr=lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
        return [opt]

    def forward(self, batch, split="train", iter=0, iter_end=100000):
        """Forward training function.
        """
        data_dict = self.get_data(batch)
        img = data_dict["imgs"]
        # test_img = to_pil_image(img[0,0].clip(min=0, max=1))
        # test_img.save('input_img.png')

        bs,v,c,h,w = img.shape
        img_feats = self.extract_img_feat(img=img)

        # pixel-gs prediction
        gaussians_pixel, gaussians_feat = self.pixel_gs(
                rearrange(img_feats[0], "b v c h w -> (b v) c h w"),
                data_dict["depths"].squeeze(2), data_dict["confs"].squeeze(2), data_dict["pluckers"],
                data_dict["rays_o"], data_dict["rays_d"])

        # volume-pixel-gs prediction
        tmp_gaussians_pixel = rearrange(gaussians_pixel, "b v hw c -> b (v hw) c").unsqueeze(1).repeat(1,v,1,1).contiguous()
        tmp_gaussians_pixel = rearrange(tmp_gaussians_pixel, 'b v n c -> (b v) n c').contiguous()
        tmp_gaussians_feat = rearrange(gaussians_feat, "b v hw c -> b (v hw) c").unsqueeze(1).repeat(1,v,1,1).contiguous()
        volume_gaussians_feat = rearrange(tmp_gaussians_feat, 'b v n c -> (b v) n c').contiguous()
        with torch.cuda.amp.autocast(enabled=False):
            c2ws_inv = rearrange(torch.inverse(data_dict["c2ws"].float()), "b v h w -> (b v) h w")
        tmp_gaussians_points = transform_points(tmp_gaussians_pixel[..., :3], c2ws_inv)
        volume_gaussians_pixel = torch.cat([tmp_gaussians_points, tmp_gaussians_pixel[..., 3:].float()], dim=-1)

        gaussians_pixel = rearrange(gaussians_pixel, "b v hw c -> (b v) hw c")
        gaussians_feat = rearrange(gaussians_feat, "b v hw c -> (b v) hw c")

        # volume-gs prediction
        pc_range = self.dataset_params.pc_range
        x_start, y_start, z_start, x_end, y_end, z_end = pc_range
        gaussians_pixel_mask, gaussians_feat_mask = [], []

        # decare
        for b in range(bs*v):
            mask_pixel_i = (volume_gaussians_pixel[b, :, 0] >= x_start) & (volume_gaussians_pixel[b, :, 0] <= x_end) & \
                        (volume_gaussians_pixel[b, :, 1] >= y_start) & (volume_gaussians_pixel[b, :, 1] <= y_end) & \
                        (volume_gaussians_pixel[b, :, 2] >= z_start) & (volume_gaussians_pixel[b, :, 2] <= z_end)
            gaussians_pixel_mask_i = volume_gaussians_pixel[b][mask_pixel_i]
            gaussians_feat_mask_i = volume_gaussians_feat[b][mask_pixel_i]

            gaussians_pixel_mask.append(gaussians_pixel_mask_i)
            gaussians_feat_mask.append(gaussians_feat_mask_i)

        with self.benchmarker.time("volume_gs"):
            gaussians_volume = self.volume_gs(
                [repeat(img_feats[0], "b vo c h w -> (b v) vo c h w", v=v)],
                gaussians_pixel_mask,
                gaussians_feat_mask,
                data_dict["img_metas"],
            )

        new_gaussian_points = transform_points(gaussians_volume[..., :3], rearrange(data_dict["c2ws"], "b v h w -> (b v) h w"))
        gaussians_volume = torch.cat([new_gaussian_points, gaussians_volume[..., 3:].float()], dim=-1)

        gaussians_all = torch.cat([gaussians_pixel, gaussians_volume], dim=1)

        render_c2w = data_dict["output_c2ws"]
        render_c2w = repeat(render_c2w, "b vc h w -> (b v) vc h w", v=v)
        render_fovxs = data_dict["output_fovxs"]
        render_fovxs = repeat(render_fovxs, "b vc -> (b v) vc", v=v)
        render_fovys = data_dict["output_fovys"]
        render_fovys = repeat(render_fovys, "b vc -> (b v) vc", v=v)

        render_pkg_fuse = self.renderer.render(
            gaussians=gaussians_all,
            c2w=render_c2w,
            fovx=render_fovxs,
            fovy=render_fovys,
            rays_o=None,
            rays_d=None
        )

        needs_pixel_render = (
            split == "val"
            or self.loss_args.recon_loss_vol_type == "l2_mask_self"
            or self.loss_args.depth_abs_loss_vol_type == "mask_self"
        )
        if split == "train" or split == "val":
            if needs_pixel_render:
                with torch.no_grad():
                    render_pkg_pixel = self.renderer.render(
                        gaussians=gaussians_pixel.detach(),
                        c2w=render_c2w,
                        fovx=render_fovxs,
                        fovy=render_fovys,
                        rays_o=None,
                        rays_d=None
                    )
            else:
                render_pkg_pixel = None
            render_pkg_volume = self.renderer.render(
                gaussians=gaussians_volume,
                c2w=render_c2w,
                fovx=render_fovxs,
                fovy=render_fovys,
                rays_o=None,
                rays_d=None
            )
        else:
            render_pkg_pixel, render_pkg_volume = None, None

        # Inverse-distance multi-view blending in FP32
        with torch.cuda.amp.autocast(enabled=False):
            target = repeat(data_dict["output_c2ws"][:, :, :3, 3].float(), "b v d -> b v vc d", vc=data_dict["c2ws"].shape[1])
            context = repeat(data_dict["c2ws"][:, :, :3, 3].float(), "b vc d -> b v vc d", v=data_dict["output_c2ws"].shape[1])
            dist = torch.norm(target - context, dim=-1)

            eps = 1e-8
            inv_dist = 1.0 / (dist + eps)
            weights = inv_dist / inv_dist.sum(-1, keepdim=True)

            # fuse
            tmp_pixel_img = rearrange(render_pkg_fuse["image"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
            tmp_pixel_depth = rearrange(render_pkg_fuse["depth"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
            render_pkg_fuse["image"] = (tmp_pixel_img * weights[..., None, None, None]).sum(dim=2, keepdim=False)
            render_pkg_fuse["depth"] = (tmp_pixel_depth * weights[..., None, None, None]).sum(dim=2, keepdim=False)

            # pixel
            if render_pkg_pixel is not None:
                tmp_pixel_img = rearrange(render_pkg_pixel["image"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
                tmp_pixel_depth = rearrange(render_pkg_pixel["depth"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
                render_pkg_pixel["image"] = (tmp_pixel_img * weights[..., None, None, None]).sum(dim=2, keepdim=False)
                render_pkg_pixel["depth"] = (tmp_pixel_depth * weights[..., None, None, None]).sum(dim=2, keepdim=False)

            # volume
            if render_pkg_volume is not None:
                tmp_volume_img = rearrange(render_pkg_volume["image"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
                tmp_volume_depth = rearrange(render_pkg_volume["depth"].float(), "(b v) vc c h w -> b vc v c h w", b=bs, v=v)
                render_pkg_volume["image"] = (tmp_volume_img * weights[..., None, None, None]).sum(dim=2, keepdim=False)
                render_pkg_volume["depth"] = (tmp_volume_depth * weights[..., None, None, None]).sum(dim=2, keepdim=False)

        # ======================== losses ======================== #
        loss = 0.0
        loss_terms = {}
        def set_loss(key, split, loss_value, loss_weight=1.0):
            loss_terms[f"{split}/loss_{key}"] = loss_value.item()
            loss_terms[f"{split}/loss_{key}_w"] = loss_value.item() * loss_weight

        # =================== Data preparation =================== #
        rgb_gt = data_dict["output_imgs"]
        data_dict["rgb_gt"] = rgb_gt
        depth_m_gt = data_dict["output_depths_m"]
        conf_m_gt = data_dict["output_confs_m"]
        data_dict["depth_m_gt"] = depth_m_gt
        data_dict["conf_m_gt"] = conf_m_gt
        pc_range = self.dataset_params.pc_range
        x_start, y_start, z_start, x_end, y_end, z_end = pc_range
        if self.loss_args.mask_dptm and self.loss_args.recon_loss_vol_type == "l2_mask_self":
            depth_for_mask = render_pkg_pixel["depth"].squeeze(2).detach().unsqueeze(-1)
            output_positions = data_dict["output_rays_o"] + data_dict["output_rays_d"] * depth_for_mask
            mask_dptm = (output_positions[..., 0] >= x_start) & (output_positions[..., 0] <= x_end) & \
                        (output_positions[..., 1] >= y_start) & (output_positions[..., 1] <= y_end) & \
                        (output_positions[..., 2] >= z_start) & (output_positions[..., 2] <= z_end)
            mask_dptm = mask_dptm & (depth_for_mask[..., 0] > 0.1)
            mask_dptm = mask_dptm.float()
        elif self.loss_args.mask_dptm and self.loss_args.recon_loss_vol_type == "l2_mask":
            output_positions = data_dict["output_positions"]
            mask_dptm = (output_positions[..., 0] >= x_start) & (output_positions[..., 0] <= x_end) & \
                        (output_positions[..., 1] >= y_start) & (output_positions[..., 1] <= y_end) & \
                        (output_positions[..., 2] >= z_start) & (output_positions[..., 2] <= z_end)
            mask_dptm = mask_dptm.float()

        data_dict["mask_dptm"] = mask_dptm

        # ======================== RGB loss ======================== #
        with torch.cuda.amp.autocast(enabled=False):
            rgb_gt_fp32 = rgb_gt.float()
            if self.loss_args.weight_recon > 0:
                # RGB loss for omni-gs
                if self.loss_args.recon_loss_type == "l1":
                    rec_loss = torch.abs(rgb_gt_fp32 - render_pkg_fuse["image"].float())
                elif self.loss_args.recon_loss_type == "l2":
                    rec_loss = (rgb_gt_fp32 - render_pkg_fuse["image"].float()) ** 2
                loss = loss + (rec_loss.mean() * self.loss_args.weight_recon)
                set_loss("recon", split, rec_loss.mean(), self.loss_args.weight_recon)
            if self.loss_args.weight_recon_vol > 0:
                # RGB loss for volume-gs
                if self.loss_args.recon_loss_vol_type == "l1":
                    rec_loss_vol = torch.abs(rgb_gt_fp32 - render_pkg_volume["image"].float())
                elif self.loss_args.recon_loss_vol_type == "l2":
                    rec_loss_vol = (rgb_gt_fp32 - render_pkg_volume["image"].float()) ** 2
                elif self.loss_args.recon_loss_vol_type == "l2_mask" or self.loss_args.recon_loss_vol_type == "l2_mask_self":
                    rec_loss_vol = (rgb_gt_fp32 * mask_dptm.unsqueeze(2) - render_pkg_volume["image"].float() * mask_dptm.unsqueeze(2)) ** 2
                loss = loss + (rec_loss_vol.mean() * self.loss_args.weight_recon_vol)
                set_loss("recon_vol", split, rec_loss_vol.mean(), self.loss_args.weight_recon_vol)

        # ==================== Perceptual loss ===================== #
        render_h, render_w = render_pkg_fuse["image"].shape[-2:]
        if self.loss_args.weight_perceptual > 0:
            # Perceptual loss for omni-gs
            p_inp_pred = maybe_resize(
                render_pkg_fuse["image"].reshape(-1, 3, render_h, render_w),
                tgt_reso=self.loss_args.perceptual_resolution
            )
            p_inp_gt = maybe_resize(
                rgb_gt.reshape(-1, 3, render_h, render_w),
                tgt_reso=self.loss_args.perceptual_resolution
            )
            p_loss = self.perceptual_loss(p_inp_pred, p_inp_gt)
            p_loss = rearrange(p_loss, "(b v) c h w -> b v c h w", b=bs)
            p_loss = p_loss.float().mean()
            loss = loss + (p_loss * self.loss_args.weight_perceptual)
            set_loss("perceptual", split, p_loss, self.loss_args.weight_perceptual)
        if self.loss_args.weight_perceptual_vol > 0:
            # Perceptual loss for volume-gs
            p_inp_pred_vol = maybe_resize(
                render_pkg_volume["image"].reshape(-1, 3, render_h, render_w),
                tgt_reso=self.loss_args.perceptual_resolution
            )
            p_inp_gt = maybe_resize(
                rgb_gt.reshape(-1, 3, render_h, render_w),
                tgt_reso=self.loss_args.perceptual_resolution
            )
            p_inp_mask_vol = maybe_resize(
                mask_dptm.reshape(-1, 1, render_h, render_w),
                tgt_reso=self.loss_args.perceptual_resolution
            )
            p_loss_vol = self.perceptual_loss(p_inp_pred_vol * p_inp_mask_vol, p_inp_gt * p_inp_mask_vol)
            p_loss_vol = rearrange(p_loss_vol, "(b v) c h w -> b v c h w", b=bs)
            p_loss_vol = p_loss_vol.float().mean()
            loss = loss + (p_loss_vol * self.loss_args.weight_perceptual_vol)
            set_loss("perceptual_vol", split, p_loss_vol, self.loss_args.weight_perceptual_vol)

        # ==================== Depth loss ===================== #
        with torch.cuda.amp.autocast(enabled=False):
            depth_m_gt_fp32 = depth_m_gt.float()
            conf_m_gt_fp32 = conf_m_gt.float()
            if self.loss_args.weight_depth_abs > 0:
                depth_abs_loss = torch.abs(render_pkg_fuse["depth"].float() - depth_m_gt_fp32)
                depth_abs_loss = depth_abs_loss * conf_m_gt_fp32
                depth_abs_loss = depth_abs_loss.mean()
                loss = loss + self.loss_args.weight_depth_abs * depth_abs_loss
                set_loss("depth_abs", split, depth_abs_loss, self.loss_args.weight_depth_abs)
            ## Depth loss for volume-gs
            if self.loss_args.weight_depth_abs_vol > 0:
                if self.loss_args.depth_abs_loss_vol_type == "mask":
                    depth_abs_loss_vol = torch.abs(render_pkg_volume["depth"].float() * mask_dptm.unsqueeze(2) - depth_m_gt_fp32 * mask_dptm.unsqueeze(2))
                    depth_abs_loss_vol = depth_abs_loss_vol * conf_m_gt_fp32
                elif self.loss_args.depth_abs_loss_vol_type == "mask_self":
                    depth_m_gt_pseudo = render_pkg_pixel["depth"].detach().float()
                    depth_abs_loss_vol = torch.abs(render_pkg_volume["depth"].float() * mask_dptm.unsqueeze(2) - depth_m_gt_pseudo * mask_dptm.unsqueeze(2))
                depth_abs_loss_vol = depth_abs_loss_vol.mean()
                loss = loss + self.loss_args.weight_depth_abs_vol * depth_abs_loss_vol
                set_loss("depth_abs_vol", split, depth_abs_loss_vol, self.loss_args.weight_depth_abs_vol)

        return loss, loss_terms, render_pkg_fuse, render_pkg_pixel, render_pkg_volume, gaussians_all, gaussians_pixel, gaussians_volume, data_dict

    def validation_step(self, batch, val_result_savedir):
        (loss_val, loss_term_val, render_pkg_fuse,
         render_pkg_pixel, render_pkg_volume, gaussians_all,
         gaussians_pixel, gaussians_volume, batch_data) = \
            self.forward(batch, "val")
        self.save_val_results(batch_data, render_pkg_fuse, render_pkg_pixel, render_pkg_volume,
                                gaussians_all, gaussians_pixel, gaussians_volume, val_result_savedir)
        return loss_term_val

    def forward_test(self, batch):
        data_dict = self.get_data(batch)
        img = data_dict["imgs"]
        bs,v,c,h,w = img.shape
        img_feats = self.extract_img_feat(img=img, status="test")

        # pixel-gs prediction
        with self.benchmarker.time("pixel_gs"):
            gaussians_pixel, gaussians_feat = self.pixel_gs(
                    rearrange(img_feats[0], "b v c h w -> (b v) c h w"),
                    data_dict["depths"].squeeze(2), data_dict["confs"].squeeze(2), data_dict["pluckers"],
                    data_dict["rays_o"], data_dict["rays_d"], status="test")
        # volume-pixel-gs prediction
        tmp_gaussians_pixel = rearrange(gaussians_pixel, "b v hw c -> b (v hw) c").unsqueeze(1).repeat(1,v,1,1).contiguous()
        tmp_gaussians_pixel = rearrange(tmp_gaussians_pixel, 'b v n c -> (b v) n c').contiguous()
        tmp_gaussians_feat = rearrange(gaussians_feat, "b v hw c -> b (v hw) c").unsqueeze(1).repeat(1,v,1,1).contiguous()
        volume_gaussians_feat = rearrange(tmp_gaussians_feat, 'b v n c -> (b v) n c').contiguous()
        tmp_gaussians_points = transform_points(tmp_gaussians_pixel[..., :3], rearrange(torch.inverse(data_dict["c2ws"]), "b v h w -> (b v) h w"))
        volume_gaussians_pixel = torch.cat([tmp_gaussians_points, tmp_gaussians_pixel[..., 3:]], dim=-1)

        gaussians_pixel = rearrange(gaussians_pixel, "b v hw c -> (b v) hw c")
        gaussians_feat = rearrange(gaussians_feat, "b v hw c -> (b v) hw c")

        # volume-gs prediction
        pc_range = self.dataset_params.pc_range
        x_start, y_start, z_start, x_end, y_end, z_end = pc_range
        gaussians_pixel_mask, gaussians_feat_mask = [], []

        # decare
        for b in range(bs*v):
            mask_pixel_i = (volume_gaussians_pixel[b, :, 0] >= x_start) & (volume_gaussians_pixel[b, :, 0] <= x_end) & \
                        (volume_gaussians_pixel[b, :, 1] >= y_start) & (volume_gaussians_pixel[b, :, 1] <= y_end) & \
                        (volume_gaussians_pixel[b, :, 2] >= z_start) & (volume_gaussians_pixel[b, :, 2] <= z_end)
            gaussians_pixel_mask_i = volume_gaussians_pixel[b][mask_pixel_i]
            gaussians_feat_mask_i = volume_gaussians_feat[b][mask_pixel_i]

            gaussians_pixel_mask.append(gaussians_pixel_mask_i)
            gaussians_feat_mask.append(gaussians_feat_mask_i)

        with self.benchmarker.time("volume_gs"):
            gaussians_volume = self.volume_gs(
                [repeat(img_feats[0], "b vo c h w -> (b v) vo c h w", v=v)],
                gaussians_pixel_mask,
                gaussians_feat_mask,
                data_dict["img_metas"],
                status="test",
            )

        new_gaussian_points = transform_points(gaussians_volume[..., :3], rearrange(data_dict["c2ws"], "b v h w -> (b v) h w"))
        gaussians_volume = torch.cat([new_gaussian_points, gaussians_volume[..., 3:]], dim=-1)

        gaussians_all = torch.cat([gaussians_pixel, gaussians_volume], dim=1)
        render_c2w = data_dict["output_c2ws"]
        render_c2w = repeat(render_c2w, "b vc h w -> (b v) vc h w", v=v)
        render_fovxs = data_dict["output_fovxs"]
        render_fovxs = repeat(render_fovxs, "b vc -> (b v) vc", v=v)
        render_fovys = data_dict["output_fovys"]
        render_fovys = repeat(render_fovys, "b vc -> (b v) vc", v=v)

        with self.benchmarker.time("render", num_calls=render_c2w.shape[1]):
            render_pkg_fuse = self.renderer.render(
                gaussians=gaussians_all,
                c2w=render_c2w,
                fovx=render_fovxs,
                fovy=render_fovys,
                rays_o=None,
                rays_d=None
            )

        # fuse
        tmp_pixel_img = rearrange(render_pkg_fuse["image"], "(b v) vc c h w -> b vc v c h w", b=bs, v=v) # b v vc 3 h w
        tmp_pixel_depth = rearrange(render_pkg_fuse["depth"], "(b v) vc c h w -> b vc v c h w", b=bs, v=v) # b v vc 1 h w

        target = repeat(data_dict["output_c2ws"][:, :, :3, 3], "b v d -> b v vc d", vc=data_dict["c2ws"].shape[1])
        context = repeat(data_dict["c2ws"][:, :, :3, 3], "b vc d -> b v vc d", v=data_dict["output_c2ws"].shape[1])
        dist = torch.norm(target - context, dim=-1)

        eps = 1e-8
        inv_dist = 1.0 / (dist + eps)
        weights = inv_dist / inv_dist.sum(-1, keepdim=True)

        # weights = 0.5 * torch.ones_like(weights)
        tmp_pixel_img = tmp_pixel_img * weights[..., None, None, None]
        render_pkg_fuse["image"] = tmp_pixel_img.sum(dim=2, keepdim=False) # b v 3 h w
        tmp_pixel_depth = tmp_pixel_depth * weights[..., None, None, None]
        render_pkg_fuse["depth"] = tmp_pixel_depth.sum(dim=2, keepdim=False) # b v 1 h w

        output_imgs = render_pkg_fuse["image"] # b v 3 h w
        output_depths = render_pkg_fuse["depth"].squeeze(2) # b v h w

        target_imgs = data_dict["output_imgs"] # b v 3 h w
        target_depths = data_dict["output_depths"] # b v h w
        target_depths_m = data_dict["output_depths_m"] # b v h w

        preds = {"img": output_imgs, "depth": output_depths, "gaussian": gaussians_all}
        gts = {"img": target_imgs, "depth": target_depths, "depth_m": target_depths_m}

        return preds, gts

    def forward_demo(self, batch):
        data_dict = self.get_data(batch)
        img = data_dict["imgs"]
        bs = img.shape[0]
        img_feats = self.extract_img_feat(img=img, status="test")

        # pixel-gs prediction
        gaussians_pixel, gaussians_feat = self.pixel_gs(
                rearrange(img_feats[0], "b v c h w -> (b v) c h w"),
                data_dict["depths"], data_dict["confs"], data_dict["pluckers"],
                data_dict["rays_o"], data_dict["rays_d"])

        # volume-gs prediction
        pc_range = self.dataset_params.pc_range
        x_start, y_start, z_start, x_end, y_end, z_end = pc_range
        gaussians_pixel_mask, gaussians_feat_mask = [], []
        for b in range(bs):
            mask_pixel_i = (gaussians_pixel[b, :, 0] >= x_start) & (gaussians_pixel[b, :, 0] <= x_end) & \
                        (gaussians_pixel[b, :, 1] >= y_start) & (gaussians_pixel[b, :, 1] <= y_end) & \
                        (gaussians_pixel[b, :, 2] >= z_start) & (gaussians_pixel[b, :, 2] <= z_end)
            gaussians_pixel_mask_i = gaussians_pixel[b][mask_pixel_i]
            gaussians_feat_mask_i = gaussians_feat[b][mask_pixel_i]
            gaussians_pixel_mask.append(gaussians_pixel_mask_i)
            gaussians_feat_mask.append(gaussians_feat_mask_i)
        gaussians_volume = self.volume_gs(
                [img_feats[0]],
                gaussians_pixel_mask,
                gaussians_feat_mask,
                data_dict["img_metas"])

        gaussians_all = torch.cat([gaussians_pixel, gaussians_volume], dim=1)

        bs = gaussians_all.shape[0]
        # forward 3 meters, return, and then rotate. backward 3 meters, return, and then rotate.
        c2w_cf = data_dict["output_c2ws"][:, -6]
        c2w_cf_forward = c2w_cf.clone()
        c2w_cf_forward[..., 1, 3] = c2w_cf_forward[..., 1, 3] + 3
        c2w_cfr = data_dict["output_c2ws"][:, -5]
        c2w_cfl = data_dict["output_c2ws"][:, -4]
        c2w_cb = data_dict["output_c2ws"][:, -3]
        c2w_cb[..., 1, 3] = c2w_cb[..., 1, 3] + 1.5
        c2w_cb_backward = c2w_cb.clone()
        c2w_cb_backward[..., 1, 3] = c2w_cb_backward[..., 1, 3] - 3
        c2w_cbl = data_dict["output_c2ws"][:, -2]
        c2w_cbr = data_dict["output_c2ws"][:, -1]
        # cf -> cfr -> cbr -> cb -> cbl -> cfl -> cf
        num_frames_short = 60
        num_frames_long = 120
        num_frames_all = 60 * 4 + 120 * 6
        t_short = torch.linspace(0, 1, num_frames_short, dtype=torch.float32, device=self.device)
        t_long = torch.linspace(0, 1 - 1 / (num_frames_long + 1), num_frames_long, dtype=torch.float32, device=self.device)
        # obtain camera trajectories for each clip
        c2w_interp_forward0 = interpolate_extrinsics(c2w_cf, c2w_cf_forward, t_short)
        c2w_interp_forward1 = interpolate_extrinsics(c2w_cf_forward, c2w_cf, t_short)
        c2w_interp_0 = interpolate_extrinsics(c2w_cf, c2w_cfr, t_long)
        c2w_interp_1 = interpolate_extrinsics(c2w_cfr, c2w_cbr, t_long)
        c2w_interp_2 = interpolate_extrinsics(c2w_cbr, c2w_cb, t_long)
        c2w_interp_backward0 = interpolate_extrinsics(c2w_cb, c2w_cb_backward, t_short)
        c2w_interp_backward1 = interpolate_extrinsics(c2w_cb_backward, c2w_cb, t_short)
        c2w_interp_3 = interpolate_extrinsics(c2w_cb, c2w_cbl, t_long)
        c2w_interp_4 = interpolate_extrinsics(c2w_cbl, c2w_cfl, t_long)
        c2w_interp_5 = interpolate_extrinsics(c2w_cfl, c2w_cf, t_long)
        c2w_interp = torch.cat([c2w_interp_forward0, c2w_interp_forward1,
                                c2w_interp_0, c2w_interp_1, c2w_interp_2,
                                c2w_interp_backward0, c2w_interp_backward1,
                                c2w_interp_3, c2w_interp_4, c2w_interp_5], dim=1)
        fovxs_interp = data_dict["output_fovxs"][:, -6:-5].repeat(1, num_frames_all)
        fovys_interp = data_dict["output_fovys"][:, -6:-5].repeat(1, num_frames_all)

        render_pkg_fuse = self.renderer.render(
            gaussians=gaussians_all,
            c2w=c2w_interp,
            fovx=fovxs_interp,
            fovy=fovys_interp,
            rays_o=None,
            rays_d=None
        )

        output_imgs = render_pkg_fuse["image"] # b v 3 h w
        output_depths = render_pkg_fuse["depth"].squeeze(2) # b v h w

        preds = {"img": output_imgs, "depth": output_depths}

        return preds, data_dict["bin_token"]

    def save_val_results(self, batch_gt, render_pkg_fuse, render_pkg_pixel, render_pkg_volume,
                         gaussians_all, gaussians_pixel, gaussians_volume, save_dir):
        # os.makedirs(save_dir, exist_ok=True)
        batch_size = render_pkg_fuse["image"].shape[0]
        n_rand_view = render_pkg_fuse["image"].shape[1]

        rgbs_gt = batch_gt["output_imgs"].cpu()
        depths_gt = batch_gt["output_depths"]
        depths_gt = (depths_gt / depths_gt.max()).repeat(1, 1, 3, 1, 1).cpu()
        depths_m_gt = batch_gt["output_depths_m"]
        depths_m_gt = (depths_m_gt / depths_m_gt.max()).repeat(1, 1, 3, 1, 1).cpu()
        confs_m_gt = batch_gt["output_confs_m"]
        confs_m_gt = confs_m_gt.repeat(1, 1, 3, 1, 1).cpu()
        mask_dptm = batch_gt["mask_dptm"].unsqueeze(2).repeat(1, 1, 3, 1, 1).cpu()

        def save_vis(prefix, i, save_dir, n_rand_view, render_pkg, gaussians, rgbs_gt, depths_m_gt, mask_dptm, renderer):

            sample_save_dir = "/".join(save_dir.split('/')[:-1])
            os.makedirs(sample_save_dir, exist_ok=True)

            for v in range(n_rand_view):
                rgb = render_pkg["image"][i, v].cpu()
                depth = render_pkg["depth"][i, v]
                h, w = depth.shape[1:]
                depth_abs = (depth / depth.max()).repeat(3, 1, 1).cpu()
                cat_gt = torch.cat(
                        [rgbs_gt[i, v], depths_m_gt[i, v], mask_dptm[i, v]],
                        dim=-1
                    )
                cat_pred = torch.cat(
                        [rgb, depth_abs, mask_dptm[i, v]], dim=-1
                    )
                grid = torch.cat(
                    [cat_gt, cat_pred], dim=1
                )
                grid = (grid.permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                imageio.imwrite(os.path.join(sample_save_dir, f"{save_dir.split('/')[-1]}-sample-{i}-{prefix}-{v}.png"), grid)
            # if gaussians is not None:
            #     gs_save_path = os.path.join(sample_save_dir, f"sample-{i}-{prefix}.ply")
            #     gaussians_reformat = torch.cat([gaussians[i:i+1, :, 0:3],
            #                                     gaussians[i:i+1, :, 6:7],
            #                                     gaussians[i:i+1, :, 11:14],
            #                                     gaussians[i:i+1, :, 7:11],
            #                                     gaussians[i:i+1, :, 3:6]], dim=-1)
            #     renderer.save_ply(gaussians_reformat, gs_save_path)

        for i in range(batch_size):
            save_vis("omni", i, save_dir, n_rand_view, render_pkg_fuse, gaussians_all, rgbs_gt, depths_m_gt, mask_dptm, self.renderer)

        if render_pkg_pixel is not None:
            for i in range(batch_size):
                save_vis("pixel", i, save_dir, n_rand_view, render_pkg_pixel, None, rgbs_gt, depths_m_gt, mask_dptm, self.renderer)

        if render_pkg_volume is not None:
            for i in range(batch_size):
                save_vis("volume", i, save_dir, n_rand_view, render_pkg_volume, None, rgbs_gt, depths_m_gt, mask_dptm, self.renderer)
