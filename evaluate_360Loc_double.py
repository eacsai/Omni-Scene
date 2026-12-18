import argparse
import json
import logging
import os
import os.path as osp
import time
import warnings

import imageio.v2 as imageio
import numpy as np
import torch
from einops import rearrange
from mmengine import MMLogger
from mmengine.config import Config
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed

from data.loc360_dataloader_double import load_360Loc_data, resolve_360loc_root
from tools.ckpt_io import load_checkpoint_strict, parse_checkpoint_tag, resolve_checkpoint_path
from tools.metrics import compute_lpips, compute_pcc, compute_psnr, compute_ssim, compute_ws_psnr
from tools.visualization import depths_to_colors

warnings.filterwarnings("ignore")


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def resolve_resolution(cfg):
    res = cfg.get("resolution", None)
    if res is None and cfg.get("camera_args", None) is not None:
        res = cfg.camera_args.get("resolution", None)
    if res is None:
        return 160, 320
    return int(res[0]), int(res[1])


def create_logger(log_file=None, is_main_process=False, log_level=logging.INFO):
    logger = logging.getLogger(__name__)
    logger.setLevel(log_level)
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s  %(levelname)5s  %(message)s')
    console = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        file_handler = logging.FileHandler(filename=log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def main(args):
    # Load config
    cfg = Config.fromfile(args.py_config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    else:
        cfg.output_dir = osp.join(cfg.output_dir, cfg.exp_name)

    if args.save_vis is not None:
        cfg.eval_args.save_vis = args.save_vis
    if args.save_ply is not None:
        cfg.eval_args.save_ply = args.save_ply

    MMLogger.get_instance('mmengine', log_level='WARNING')

    accelerator_project_config = ProjectConfiguration(
        project_dir=cfg.output_dir,
        logging_dir=None,
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
        log_with=None,
        project_config=accelerator_project_config,
    )

    if cfg.seed is not None:
        set_seed(cfg.seed + accelerator.local_process_index)

    dataset_config = cfg.dataset_params

    # Configure logger
    if accelerator.is_main_process:
        os.makedirs(cfg.output_dir, exist_ok=True)
        cfg.dump(osp.join(cfg.output_dir, osp.basename(args.py_config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.output_dir, f'{timestamp}.log')
    os.makedirs(osp.dirname(log_file), exist_ok=True)
    logger = create_logger(log_file=log_file, is_main_process=accelerator.is_main_process)

    # Resolve checkpoint before loading data so invalid paths fail fast
    ckpt_path = resolve_checkpoint_path(
        ckpt=args.ckpt,
        load_from=args.load_from or cfg.get("load_from"),
        output_dir=cfg.output_dir,
    )
    ckpt_tag = parse_checkpoint_tag(ckpt_path)

    # Build model
    from builder import builder as model_builder

    my_model = model_builder.build(cfg.model).to(accelerator.device)
    n_parameters = sum(p.numel() for p in my_model.parameters() if p.requires_grad)
    logger.info(f'Number of params: {n_parameters}')

    load_info = load_checkpoint_strict(
        my_model, ckpt_path, allow_partial=args.allow_partial_load
    )
    logger.info(
        f"Loaded checkpoint ({load_info['loaded']}/{load_info['total_model_keys']} keys, "
        f"missing={load_info['missing']}, unexpected={load_info['unexpected']}, "
        f"shape_mismatch={load_info['shape_mismatch']}) from {load_info['weights_file']}"
    )

    # Generate datasets
    data_root = resolve_360loc_root(args.data_root)
    res_h, res_w = resolve_resolution(cfg)
    eval_batch_size = args.batch_size or dataset_config.get("batch_size_test", dataset_config.batch_size_train)
    val_dataloader = load_360Loc_data(
        eval_batch_size,
        stage='val',
        data_root=data_root,
        novel_only=args.novel_only,
        times_per_scene=args.times_per_scene,
        num_workers=args.num_workers,
        height=res_h,
        width=res_w,
    )
    val_dataset = val_dataloader.dataset

    my_model, val_dataloader = accelerator.prepare(my_model, val_dataloader)
    raw_model = accelerator.unwrap_model(my_model)

    eval_out_dir = osp.join(cfg.output_dir, ckpt_tag)
    os.makedirs(eval_out_dir, exist_ok=True)
    logger.info(f'Data root: {data_root} (resolution={res_h}x{res_w})')
    logger.info(
        f'Eval output dir: {eval_out_dir} (novel_only={args.novel_only}, '
        f'times_per_scene={args.times_per_scene or 10}, '
        f'save_vis={cfg.eval_args.save_vis}, save_ply={cfg.eval_args.save_ply})'
    )

    scene_res = {}
    target_view_indices = [1, 2] if args.novel_only else [0, 1, 2, 3]

    time_s = time.time()
    with torch.no_grad():
        raw_model.eval()
        sample_ws_psnr_sum = 0.0
        sample_psnr_sum = 0.0
        sample_ssim_sum = 0.0
        sample_lpips_sum = 0.0
        sample_pcc_sum = 0.0
        num_samples = 0
        num_pcc_samples = 0

        for i_iter, batch in enumerate(val_dataloader):
            with accelerator.autocast():
                preds, gts = raw_model.forward_test(batch)
            bs = preds["img"].shape[0]
            pred_gaussians = preds["gaussian"]
            pred_imgs = preds["img"].float()
            pred_depths = preds["depth"].float()
            gt_imgs = gts["img"].float()
            gt_depths = gts["depth"].float()

            gt_flat = rearrange(gt_imgs, "b v c h w -> (b v) c h w")
            pred_flat = rearrange(pred_imgs, "b v c h w -> (b v) c h w")

            bv_ws_psnr = compute_ws_psnr(gt_flat, pred_flat).view(bs, -1)
            bv_psnr = compute_psnr(gt_flat, pred_flat).view(bs, -1)
            bv_ssim = compute_ssim(gt_flat, pred_flat).view(bs, -1)
            bv_lpips = compute_lpips(gt_flat, pred_flat).view(bs, -1)

            has_gt_depth_flags = batch.get("has_gt_depth", [True] * bs)
            if isinstance(has_gt_depth_flags, torch.Tensor):
                has_gt_depth_flags = has_gt_depth_flags.detach().cpu().reshape(-1).tolist()
            scene_indices = batch.get("scene_idx")
            if scene_indices is not None:
                if isinstance(scene_indices, torch.Tensor):
                    scene_indices = scene_indices.detach().cpu().reshape(-1).tolist()
                scenes = [val_dataset.scene_names[int(sidx)] for sidx in scene_indices]
            else:
                scenes = batch.get("scene", ["atrium"] * bs)
            sample_indices = batch.get("sample_idx", list(range(bs)))
            if isinstance(sample_indices, torch.Tensor):
                sample_indices = sample_indices.detach().cpu().reshape(-1).tolist()

            batch_pcc_vals = []
            for b in range(bs):
                v_ws_psnr_mean = bv_ws_psnr[b].mean().item()
                v_psnr_mean = bv_psnr[b].mean().item()
                v_ssim_mean = bv_ssim[b].mean().item()
                v_lpips_mean = bv_lpips[b].mean().item()

                sample_ws_psnr_sum += v_ws_psnr_mean
                sample_psnr_sum += v_psnr_mean
                sample_ssim_sum += v_ssim_mean
                sample_lpips_sum += v_lpips_mean
                num_samples += 1

                v_pcc_val = None
                if bool(has_gt_depth_flags[b]) and float(gt_depths[b].std().item()) > 1e-8:
                    pcc_b = compute_pcc(
                        rearrange(gt_depths[b:b + 1], "b v c h w -> (b v c) h w"),
                        rearrange(pred_depths[b:b + 1], "b v h w -> (b v) h w"),
                    ).item()
                    if np.isfinite(pcc_b):
                        v_pcc_val = pcc_b
                        batch_pcc_vals.append(pcc_b)
                        sample_pcc_sum += pcc_b
                        num_pcc_samples += 1

                scene_name = scenes[b]
                scene_res.setdefault(scene_name, []).append({
                    "ws_psnr": v_ws_psnr_mean,
                    "psnr": v_psnr_mean,
                    "ssim": v_ssim_mean,
                    "lpips": v_lpips_mean,
                    "pcc": v_pcc_val,
                })

            dev_idx = bv_psnr.device.index if bv_psnr.device.type == "cuda" else -1
            pcc_str = f"{float(np.mean(batch_pcc_vals)):.4f}" if batch_pcc_vals else "N/A"
            logger.info(
                '[Eval] Batch %d-%d: ws_psnr: %.3f, psnr: %.3f, ssim: %.4f, lpips: %.4f, pcc: %s' % (
                    i_iter,
                    dev_idx,
                    bv_ws_psnr.mean().item(),
                    bv_psnr.mean().item(),
                    bv_ssim.mean().item(),
                    bv_lpips.mean().item(),
                    pcc_str,
                )
            )

            if cfg.eval_args.save_ply:
                for b in range(bs):
                    gaussians = pred_gaussians[b]
                    ply_path = osp.join(
                        eval_out_dir,
                        f"Batch_{i_iter}_Sample_{b}_{scenes[b]}_{int(sample_indices[b]):04d}.ply",
                    )
                    os.makedirs(osp.dirname(ply_path), exist_ok=True)
                    save_ply(gaussians, ply_path, crop_range=None)

            if cfg.eval_args.save_vis:
                views_root = osp.join(eval_out_dir, "views")
                for b in range(bs):
                    scene_name = scenes[b]
                    sidx = int(sample_indices[b])
                    v_pred_imgs = pred_imgs[b]
                    v_pred_depths = pred_depths[b].clamp(0.0, 140.0)
                    v_gt_imgs = gt_imgs[b]

                    cat_img_gt = rearrange(v_gt_imgs, "v c h w -> c h (v w)")
                    cat_img_pred = rearrange(v_pred_imgs, "v c h w -> c h (v w)")
                    grid_img = torch.cat([cat_img_gt, cat_img_pred], dim=1)
                    grid_img = (grid_img.permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                    grid_depth = depths_to_colors(v_pred_depths)
                    grid_all = np.concatenate([grid_img, grid_depth], axis=0)
                    imageio.imwrite(
                        osp.join(eval_out_dir, f"Batch_{i_iter}_Sample_{b}_{scene_name}_{sidx:04d}.png"),
                        grid_all,
                    )

                    sample_views_dir = osp.join(views_root, f"{scene_name}_{sidx:04d}")
                    os.makedirs(sample_views_dir, exist_ok=True)
                    for vi, view_num in enumerate(target_view_indices[:v_pred_imgs.shape[0]]):
                        pred_u8 = (v_pred_imgs[vi].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                        gt_u8 = (v_gt_imgs[vi].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) * 255.0).astype(np.uint8)
                        imageio.imwrite(osp.join(sample_views_dir, f"pred_v{view_num}.png"), pred_u8)
                        imageio.imwrite(osp.join(sample_views_dir, f"gt_v{view_num}.png"), gt_u8)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        per_scene_summary = {}
        for s, res in scene_res.items():
            if not res:
                continue
            s_ws_psnr = float(np.mean([m['ws_psnr'] for m in res]))
            s_psnr = float(np.mean([m['psnr'] for m in res]))
            s_ssim = float(np.mean([m['ssim'] for m in res]))
            s_lpips = float(np.mean([m['lpips'] for m in res]))
            pcc_list = [m['pcc'] for m in res if m['pcc'] is not None]
            s_pcc = float(np.mean(pcc_list)) if pcc_list else None
            per_scene_summary[s] = {
                "n": len(res),
                "ws_psnr": s_ws_psnr,
                "psnr": s_psnr,
                "ssim": s_ssim,
                "lpips": s_lpips,
                "pcc": s_pcc,
            }
            pcc_fmt = f"{s_pcc:.4f}" if s_pcc is not None else "N/A"
            logger.info(
                " %s (n=%d) ws_psnr: %.3f, psnr: %.3f, ssim: %.4f, lpips: %.4f, pcc: %s." % (
                    s, len(res), s_ws_psnr, s_psnr, s_ssim, s_lpips, pcc_fmt
                )
            )

        if num_samples == 0:
            raise RuntimeError("Evaluation dataloader yielded 0 samples.")

        overall_ws_psnr = sample_ws_psnr_sum / num_samples
        overall_psnr = sample_psnr_sum / num_samples
        overall_ssim = sample_ssim_sum / num_samples
        overall_lpips = sample_lpips_sum / num_samples
        overall_pcc = (sample_pcc_sum / num_pcc_samples) if num_pcc_samples > 0 else None
        pcc_overall_str = f"{overall_pcc:.4f}" if overall_pcc is not None else "N/A"

        time_e = time.time()
        logger.info(
            "Finish evaluation (%d s, n=%d). Total ws_psnr: %.3f, psnr: %.3f, ssim: %.4f, lpips: %.4f, pcc: %s." % (
                int(time_e - time_s),
                num_samples,
                overall_ws_psnr,
                overall_psnr,
                overall_ssim,
                overall_lpips,
                pcc_overall_str,
            )
        )
        if cfg.eval_args.save_vis:
            logger.info(f"Saved qualitative grids & per-view PNGs to: {eval_out_dir}")

        metrics_payload = {
            "config": args.py_config,
            "resolution": [res_h, res_w],
            "checkpoint": load_info["weights_file"],
            "loaded_keys": f"{load_info['loaded']}/{load_info['total_model_keys']}",
            "data_root": str(data_root),
            "novel_only": bool(args.novel_only),
            "times_per_scene": int(args.times_per_scene or 10),
            "target_views": target_view_indices,
            "num_samples": num_samples,
            "num_pcc_samples": num_pcc_samples,
            "overall": {
                "ws_psnr": overall_ws_psnr,
                "psnr": overall_psnr,
                "ssim": overall_ssim,
                "lpips": overall_lpips,
                "pcc": overall_pcc,
            },
            "per_scene": per_scene_summary,
        }
        metrics_path = osp.join(eval_out_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)
        logger.info(f"Wrote metrics JSON to: {metrics_path}")

        benchmarker = raw_model.benchmarker
        for tag, times in benchmarker.execution_times.items():
            logger.info(f"{tag}: {len(times)} calls, avg. {np.mean(times):.6f} seconds per call")

    accelerator.wait_for_everyone()
    accelerator.end_training()


def save_ply(gaussians, path, crop_range=[-50.0, -50.0, -3.0, 50.0, 50.0, 12.0], compatible=True):
    gaussians = torch.cat([
        gaussians[:, 0:3],
        gaussians[:, 6:7],
        gaussians[:, 11:14],
        gaussians[:, 7:11],
        gaussians[:, 3:6],
    ], dim=-1)

    from plyfile import PlyData, PlyElement

    means3D = gaussians[:, 0:3].contiguous().float()
    opacity = gaussians[:, 3:4].contiguous().float()
    scales = gaussians[:, 4:7].contiguous().float()
    rotations = gaussians[:, 7:11].contiguous().float()
    shs = gaussians[:, 11:].unsqueeze(1).contiguous().float()

    if crop_range is not None:
        x_start, y_start, z_start, x_end, y_end, z_end = crop_range
        mask = (
            (means3D[:, 0] > x_start) & (means3D[:, 0] < x_end) &
            (means3D[:, 1] > y_start) & (means3D[:, 1] < y_end) &
            (means3D[:, 2] > z_start) & (means3D[:, 2] < z_end)
        )
        means3D = means3D[mask]
        opacity = opacity[mask]
        scales = scales[mask]
        rotations = rotations[mask]
        shs = shs[mask]

    mask = opacity.squeeze(-1) >= 0.005
    means3D = means3D[mask]
    opacity = opacity[mask]
    scales = scales[mask]
    rotations = rotations[mask]
    shs = shs[mask]

    if compatible:
        opacity = inverse_sigmoid(opacity)
        scales = torch.log(scales + 1e-8)
        shs = (shs - 0.5) / 0.28209479177387814

    xyzs = means3D.detach().cpu().numpy()
    f_dc = shs.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    opacities = opacity.detach().cpu().numpy()
    scales = scales.detach().cpu().numpy()
    rotations = rotations.detach().cpu().numpy()

    cols = ['x', 'y', 'z']
    for i in range(f_dc.shape[1]):
        cols.append(f'f_dc_{i}')
    cols.append('opacity')
    for i in range(scales.shape[1]):
        cols.append(f'scale_{i}')
    for i in range(rotations.shape[1]):
        cols.append(f'rot_{i}')

    dtype_full = [(attribute, 'f4') for attribute in cols]
    elements = np.empty(xyzs.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyzs, f_dc, opacities, scales, rotations), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')

    PlyData([el]).write(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate panoramic Omni-Scene* on 360Loc atrium.')
    parser.add_argument('--py-config', required=True, help='Path to mmengine config file.')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory for logs, metrics.json, and rendered PNGs.')
    parser.add_argument('--load-from', type=str, default=None, help='Checkpoint subdirectory under --output-dir (or direct path).')
    parser.add_argument('--ckpt', type=str, default=None, help='Direct path to checkpoint directory or model.safetensors file.')
    parser.add_argument('--data-root', type=str, default=None, help='Path to 360Loc root (overrides CYLINDERSPLAT_360LOC).')
    parser.add_argument('--batch-size', type=int, default=None, help='Override evaluation batch size.')
    parser.add_argument('--num-workers', type=int, default=None, help='Override DataLoader num_workers.')
    parser.add_argument('--times-per-scene', type=int, default=None, help='Number of sampled pairs per sequence (default: 10, i.e. 50 atrium samples; use 100 for 500 samples).')
    parser.add_argument('--novel-only', action='store_true', help='Evaluate only the 2 interior novel frames [1, 2] instead of [0, 1, 2, 3].')
    parser.add_argument('--save-vis', dest='save_vis', action='store_true', default=None, help='Save qualitative comparison PNGs.')
    parser.add_argument('--no-save-vis', dest='save_vis', action='store_false', help='Disable saving qualitative PNGs.')
    parser.add_argument('--save-ply', dest='save_ply', action='store_true', default=None, help='Save predicted Gaussian .ply files.')
    parser.add_argument('--allow-partial-load', action='store_true', help='Allow missing/unexpected/shape-mismatched checkpoint keys.')

    args = parser.parse_args()
    args.gpus = torch.cuda.device_count()
    print(args)
    main(args)
