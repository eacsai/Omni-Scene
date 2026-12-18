"""Multi-GPU DDP + BF16 training script for panoramic Omni-Scene* on 360Loc."""

import argparse
from datetime import timedelta
import json
import logging
import math
import os
import os.path as osp
import time
import warnings

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    set_seed,
)
from einops import rearrange
from mmengine import MMLogger
from mmengine.config import Config
from safetensors.torch import save_file

from data.loc360_dataloader_double import load_360Loc_data, resolve_360loc_root
from tools.ckpt_io import (
    load_checkpoint_strict,
    parse_checkpoint_tag,
    resolve_checkpoint_path,
)
from tools.metrics import (
    compute_lpips,
    compute_psnr,
    compute_ssim,
    compute_ws_psnr,
)

warnings.filterwarnings("ignore")


def str2bool(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value ('true'/'false'), got '{value}'.")


def parse_hw_override(value):
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("none", "null", "off", ""):
        return "none"
    parts = s.replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Expected 'H,W' or 'HxW' or 'none' for --lpips-max-hw, got '{value}'."
        )
    return (int(parts[0]), int(parts[1]))


def resolve_resolution(cfg):
    res = cfg.get("resolution", None)
    if res is None and cfg.get("camera_args", None) is not None:
        res = cfg.camera_args.get("resolution", None)
    if res is None:
        return 160, 320
    return int(res[0]), int(res[1])


def create_logger(log_file=None, is_main_process=False, log_level=logging.INFO):
    if not is_main_process:
        return None
    logger = logging.getLogger("train_360Loc_double")
    logger.setLevel(log_level)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s  %(levelname)5s  %(message)s")
    console = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        os.makedirs(osp.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(filename=log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def build_optimizer(
    model,
    lr: float,
    backbone_lr_scale: float = 0.1,
    weight_decay: float = 0.01,
):
    """Build AdamW optimizer with separate backbone LR group, excluding frozen parameters."""
    backbone_param_ids = set()
    backbone_params = []
    if hasattr(model, "backbone") and model.backbone is not None:
        for param in model.backbone.parameters():
            if param.requires_grad:
                backbone_param_ids.add(id(param))
                backbone_params.append(param)

    base_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in backbone_param_ids
    ]

    param_groups = [{"params": base_params, "lr": float(lr)}]
    if backbone_params:
        param_groups.append(
            {"params": backbone_params, "lr": float(lr) * float(backbone_lr_scale)}
        )

    return torch.optim.AdamW(
        param_groups,
        lr=float(lr),
        betas=(0.9, 0.999),
        weight_decay=float(weight_decay),
        eps=1e-8,
    )


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup over [0, warmup_steps) followed by cosine decay to min_lr_ratio."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))
    min_lr_ratio = float(min_lr_ratio)

    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_lr_scheduler(
    optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
):
    """Construct proportional LambdaLR (linear warmup + cosine decay to min_lr_ratio)."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: compute_lr_multiplier(
            step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        ),
    )


def apply_cli_overrides(cfg, args):
    """Apply CLI overrides onto mmengine Config in-place and return resolved work_dir."""
    if args.work_dir and args.output_dir and osp.abspath(args.work_dir) != osp.abspath(args.output_dir):
        raise ValueError(
            f"Conflicting --work-dir ('{args.work_dir}') and --output-dir ('{args.output_dir}')."
        )
    if args.init_from and args.resume_from:
        raise ValueError("Specify at most one of --init-from and --resume-from, not both.")

    work_dir = (
        args.work_dir
        or args.output_dir
        or osp.join(cfg.get("output_dir", "workdirs"), cfg.get("exp_name", "omni_360loc"))
    )
    cfg.work_dir = work_dir
    cfg.output_dir = work_dir

    if args.batch_size is not None:
        cfg.dataset_params.batch_size_train = int(args.batch_size)
    if args.val_batch_size is not None:
        cfg.dataset_params.batch_size_val = int(args.val_batch_size)
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = int(args.grad_accum)
    if args.lr is not None:
        cfg.lr = float(args.lr)
    if args.max_epochs is not None:
        cfg.max_epochs = int(args.max_epochs)
    if args.save_freq is not None:
        cfg.save_freq = int(args.save_freq)
    if args.val_freq is not None:
        cfg.val_freq = int(args.val_freq)
    if args.print_freq is not None:
        cfg.print_freq = int(args.print_freq)
    if args.warmup_steps is not None:
        cfg.warmup_steps = int(args.warmup_steps)
    if args.grad_max_norm is not None:
        cfg.grad_max_norm = float(args.grad_max_norm)
    if args.mixed_precision is not None:
        cfg.mixed_precision = args.mixed_precision

    cfg.seed = int(args.seed)

    if args.use_checkpoint is not None:
        flag = bool(args.use_checkpoint)
        cfg.use_checkpoint = flag
        cfg.model.use_checkpoint = flag
        if cfg.model.get("pixel_gs") is not None:
            cfg.model.pixel_gs.use_checkpoint = flag
        if cfg.model.get("volume_gs") is not None:
            cfg.model.volume_gs.use_checkpoint = flag

    if args.lpips_checkpoint is not None:
        flag = bool(args.lpips_checkpoint)
        cfg.use_lpips_checkpoint = flag
        cfg.model.use_lpips_checkpoint = flag
        if cfg.get("loss_args") is not None:
            cfg.loss_args.use_lpips_checkpoint = flag
        if cfg.model.get("loss_args") is not None:
            cfg.model.loss_args.use_lpips_checkpoint = flag

    if args.lpips_max_hw is not None:
        hw_val = None if args.lpips_max_hw == "none" else args.lpips_max_hw
        cfg.lpips_max_hw = hw_val
        cfg.model.lpips_max_hw = hw_val
        if cfg.get("loss_args") is not None:
            cfg.loss_args.lpips_max_hw = hw_val
        if cfg.model.get("loss_args") is not None:
            cfg.model.loss_args.lpips_max_hw = hw_val

    return work_dir


def load_init_weights(model, init_from: str, allow_partial: bool = False) -> dict:
    """Strictly load model weights only (e.g., fine-tuning 360Loc from same-res MP3D)."""
    ckpt_path = resolve_checkpoint_path(ckpt=init_from)
    return load_checkpoint_strict(model, ckpt_path, allow_partial=allow_partial)


def resolve_resume_dir(resume_from: str, work_dir: str) -> str:
    """Resolve --resume-from directory ('latest' or explicit checkpoint path)."""
    if resume_from == "latest":
        latest_link = osp.join(work_dir, "latest")
        if osp.isdir(latest_link):
            return osp.realpath(latest_link)
        if osp.isdir(work_dir):
            ckpts = []
            for name in os.listdir(work_dir):
                full = osp.join(work_dir, name)
                if name.startswith("checkpoint-") and osp.isdir(full):
                    tail = name.split("-")[-1]
                    if tail.isdigit():
                        ckpts.append((int(tail), full))
            if ckpts:
                ckpts.sort(key=lambda item: item[0])
                return ckpts[-1][1]
        raise FileNotFoundError(
            f"Requested --resume-from latest, but no checkpoint-* directory exists in '{work_dir}'."
        )

    if osp.isdir(resume_from):
        return resume_from
    joined = osp.join(work_dir, resume_from)
    if osp.isdir(joined):
        return joined
    raise FileNotFoundError(
        f"Resume checkpoint directory not found at '{resume_from}' or '{joined}'."
    )


def _register_unwrapped_model_hooks(accelerator: Accelerator):
    """Ensure accelerator.save_state/load_state always serialize unwrapped model.safetensors."""

    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            for idx, model in enumerate(models):
                unwrapped = accelerator.unwrap_model(model)
                state_dict = {
                    k: v.detach().cpu().contiguous()
                    for k, v in unwrapped.state_dict().items()
                }
                fname = "model.safetensors" if idx == 0 else f"model_{idx}.safetensors"
                save_file(state_dict, osp.join(output_dir, fname))
        weights.clear()

    def load_model_hook(models, input_dir):
        for idx, model in enumerate(models):
            unwrapped = accelerator.unwrap_model(model)
            fname = "model.safetensors" if idx == 0 else f"model_{idx}.safetensors"
            load_checkpoint_strict(
                unwrapped,
                osp.join(input_dir, fname),
                allow_partial=False,
            )
        models.clear()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)


def _atomic_symlink(target: str, link_path: str):
    tmp_link = f"{link_path}.tmp.{os.getpid()}"
    if osp.lexists(tmp_link):
        os.unlink(tmp_link)
    os.symlink(target, tmp_link)
    os.replace(tmp_link, link_path)


def save_checkpoint(
    accelerator: Accelerator,
    work_dir: str,
    global_step: int,
    epoch: int,
    total_steps: int,
    res_hw,
    logger=None,
) -> str:
    """Save full Accelerate state + clean unwrapped model.safetensors + training_state.json."""
    accelerator.wait_for_everyone()
    save_dir = osp.join(osp.abspath(work_dir), f"checkpoint-{global_step}")
    if accelerator.is_main_process:
        os.makedirs(save_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    accelerator.save_state(save_dir)

    if accelerator.is_main_process:
        state_meta = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "total_steps": int(total_steps),
            "resolution": [int(res_hw[0]), int(res_hw[1])],
        }
        with open(osp.join(save_dir, "training_state.json"), "w", encoding="utf-8") as f:
            json.dump(state_meta, f, indent=2)
        _atomic_symlink(save_dir, osp.join(osp.abspath(work_dir), "latest"))
        if logger is not None:
            logger.info(
                f"[CKPT] Saved checkpoint to {save_dir} "
                f"(step={global_step}/{total_steps}, epoch={epoch})"
            )
    accelerator.wait_for_everyone()
    return save_dir


def _move_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


def _set_train_mode(model, raw_model):
    model.train()
    if getattr(raw_model, "perceptual_loss", None) is not None:
        raw_model.perceptual_loss.eval()


def run_validation(
    accelerator: Accelerator,
    my_model,
    val_dataloader,
    global_step: int,
    total_steps: int,
    epoch: int,
    max_batches: int = 0,
    logger=None,
):
    """Run main-process 360Loc atrium validation with unwrapped model under no_grad."""
    raw_model = accelerator.unwrap_model(my_model)
    val_metrics = {}
    accelerator.wait_for_everyone()

    if accelerator.is_main_process and val_dataloader is not None:
        raw_model.eval()
        ws_psnr_sum = 0.0
        psnr_sum = 0.0
        ssim_sum = 0.0
        lpips_sum = 0.0
        n_samples = 0
        t0 = time.time()

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_dataloader):
                if max_batches > 0 and batch_idx >= max_batches:
                    break
                batch = _move_to_device(batch, accelerator.device)
                with accelerator.autocast():
                    preds, gts = raw_model.forward_test(batch)
                pred_imgs = preds["img"].float()
                gt_imgs = gts["img"].float()
                bs = pred_imgs.shape[0]
                gt_flat = rearrange(gt_imgs, "b v c h w -> (b v) c h w")
                pred_flat = rearrange(pred_imgs, "b v c h w -> (b v) c h w")

                bv_ws_psnr = compute_ws_psnr(gt_flat, pred_flat).view(bs, -1).mean(dim=1)
                bv_psnr = compute_psnr(gt_flat, pred_flat).view(bs, -1).mean(dim=1)
                bv_ssim = compute_ssim(gt_flat, pred_flat).view(bs, -1).mean(dim=1)
                bv_lpips = compute_lpips(gt_flat, pred_flat).view(bs, -1).mean(dim=1)

                ws_psnr_sum += float(bv_ws_psnr.sum().item())
                psnr_sum += float(bv_psnr.sum().item())
                ssim_sum += float(bv_ssim.sum().item())
                lpips_sum += float(bv_lpips.sum().item())
                n_samples += bs

        if n_samples > 0:
            val_metrics = {
                "val/ws_psnr": ws_psnr_sum / n_samples,
                "val/psnr": psnr_sum / n_samples,
                "val/ssim": ssim_sum / n_samples,
                "val/lpips": lpips_sum / n_samples,
            }
            if logger is not None:
                logger.info(
                    "[VAL | Step %d/%d | Ep %d] n=%d ws_psnr=%.3f psnr=%.3f "
                    "ssim=%.4f lpips=%.4f (%.1fs)"
                    % (
                        global_step,
                        total_steps,
                        epoch,
                        n_samples,
                        val_metrics["val/ws_psnr"],
                        val_metrics["val/psnr"],
                        val_metrics["val/ssim"],
                        val_metrics["val/lpips"],
                        time.time() - t0,
                    )
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    accelerator.wait_for_everyone()
    _set_train_mode(my_model, raw_model)
    return val_metrics


def _resolve_report_to(cfg, args):
    report_to = args.report_to if args.report_to is not None else cfg.get("report_to", None)
    if report_to is False:
        return None
    if isinstance(report_to, str) and report_to.strip().lower() in ("", "none", "null", "false"):
        return None
    if report_to == "tensorboard":
        try:
            import torch.utils.tensorboard  # noqa: F401
        except Exception:
            return None
    return report_to


def main(args):
    cfg = Config.fromfile(args.py_config)
    work_dir = apply_cli_overrides(cfg, args)
    res_h, res_w = resolve_resolution(cfg)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    MMLogger.get_instance("mmengine", log_level="WARNING")

    mixed_precision = (
        args.mixed_precision
        if args.mixed_precision is not None
        else os.environ.get("ACCELERATE_MIXED_PRECISION")
        or cfg.get("mixed_precision", "no")
    )
    report_to = _resolve_report_to(cfg, args)

    init_pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))
    # mmdet.FPN builds num_outs=4 (fpn_convs.1..3 have requires_grad=True), while
    # OmniGaussianOriginal360Loc consumes img_feats[0] only; DDP needs unused-param detection.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    project_config = ProjectConfiguration(
        project_dir=work_dir,
        logging_dir=osp.join(work_dir, "logs"),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
        mixed_precision=mixed_precision,
        log_with=report_to,
        project_config=project_config,
        kwargs_handlers=[init_pg_kwargs, ddp_kwargs],
    )

    set_seed(int(cfg.seed) + accelerator.process_index)

    if accelerator.is_main_process:
        os.makedirs(work_dir, exist_ok=True)
        cfg.dump(osp.join(work_dir, osp.basename(args.py_config)))
        if report_to is not None:
            init_kwargs = {}
            if report_to == "wandb":
                init_kwargs = {"wandb": {"name": cfg.get("exp_name", osp.basename(work_dir))}}
            accelerator.init_trackers(
                project_name=cfg.get("exp_name", "omni-gs"),
                init_kwargs=init_kwargs,
            )
    accelerator.wait_for_everyone()

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = osp.join(work_dir, f"train_{timestamp}.log")
    logger = create_logger(log_file=log_file, is_main_process=accelerator.is_main_process)

    # Build model
    from builder import builder as model_builder

    my_model = model_builder.build(cfg.model)
    n_total = sum(p.numel() for p in my_model.parameters())
    n_trainable = sum(p.numel() for p in my_model.parameters() if p.requires_grad)

    if args.init_from:
        init_info = load_init_weights(
            my_model, args.init_from, allow_partial=args.allow_partial_load
        )
        if logger is not None:
            logger.info(
                f"Initialized model weights from {init_info['weights_file']} "
                f"({init_info['loaded']}/{init_info['total_model_keys']} keys, "
                f"missing={init_info['missing']}, unexpected={init_info['unexpected']}, "
                f"shape_mismatch={init_info['shape_mismatch']})"
            )

    my_model = my_model.to(accelerator.device)

    # Build optimizer
    weight_decay = float(cfg.get("optimizer", {}).get("weight_decay", 0.01))
    optimizer = build_optimizer(
        my_model,
        lr=float(cfg.lr),
        backbone_lr_scale=float(args.backbone_lr_scale),
        weight_decay=weight_decay,
    )

    # Build rank-sharded 360Loc IterableDataset WITHOUT passing it to accelerator.prepare
    # (passing an already rank-sharded IterableDataset to accelerator.prepare would either
    # dispatch only rank-0's shard or double-shard via IterableDatasetShard).
    data_root = resolve_360loc_root(args.data_root)
    train_batch_size = int(cfg.dataset_params.batch_size_train)
    train_dataloader = load_360Loc_data(
        train_batch_size,
        stage="train",
        data_root=data_root,
        times_per_scene=args.times_per_scene,
        num_workers=args.num_workers,
        height=res_h,
        width=res_w,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
        seed=int(cfg.seed),
    )
    train_dataset = train_dataloader.dataset

    val_freq = int(cfg.get("val_freq", 0))
    val_dataloader = None
    if val_freq > 0 and accelerator.is_main_process:
        val_batch_size = int(
            args.val_batch_size
            or cfg.dataset_params.get("batch_size_val", train_batch_size)
        )
        try:
            val_dataloader = load_360Loc_data(
                val_batch_size,
                stage="val",
                data_root=data_root,
                times_per_scene=args.val_times_per_scene,
                num_workers=args.num_workers,
                height=res_h,
                width=res_w,
                rank=0,
                world_size=1,
                seed=int(cfg.seed),
            )
        except FileNotFoundError:
            if logger is not None:
                logger.warning(
                    "360Loc 'atrium' validation sequences not found under %s; disabling in-loop validation.",
                    data_root,
                )
            val_dataloader = None

    # Prepare model and optimizer ONLY (scheduler kept outside prepare to avoid
    # Accelerate 1.5.2 stepping scheduler num_processes times per optimizer step).
    my_model, optimizer = accelerator.prepare(my_model, optimizer)
    _register_unwrapped_model_hooks(accelerator)
    raw_model = accelerator.unwrap_model(my_model)

    grad_accum = int(cfg.gradient_accumulation_steps)
    local_samples = len(train_dataset)
    local_batches = max(1, math.ceil(local_samples / train_batch_size))
    batches_tensor = torch.tensor(local_batches, device=accelerator.device, dtype=torch.int64)
    if (
        accelerator.num_processes > 1
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        torch.distributed.all_reduce(
            batches_tensor, op=torch.distributed.ReduceOp.MIN
        )
    batches_per_epoch = int(batches_tensor.item())
    if batches_per_epoch <= 0:
        raise RuntimeError("360Loc training dataloader yielded 0 batches.")
    steps_per_epoch = max(1, batches_per_epoch // grad_accum)

    max_epochs = int(cfg.max_epochs)
    if args.max_steps > 0:
        total_steps = int(args.max_steps)
        effective_max_epochs = max(
            1, math.ceil((total_steps * grad_accum) / batches_per_epoch)
        )
    else:
        total_steps = max(1, (max_epochs * batches_per_epoch) // grad_accum)
        effective_max_epochs = max_epochs

    cfg_warmup = int(cfg.get("warmup_steps", 0))
    if args.warmup_steps is not None:
        warmup_steps = max(0, int(args.warmup_steps))
    elif cfg_warmup >= total_steps:
        warmup_steps = min(cfg_warmup, max(1, total_steps // 10)) if total_steps > 1 else 0
    else:
        warmup_steps = max(0, cfg_warmup)

    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=float(args.min_lr_ratio),
    )
    accelerator.register_for_checkpointing(scheduler)

    global_step = 0
    start_epoch = 0
    if args.resume_from:
        resume_dir = resolve_resume_dir(args.resume_from, work_dir)
        accelerator.load_state(resume_dir)
        state_file = osp.join(resume_dir, "training_state.json")
        if osp.isfile(state_file):
            with open(state_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            global_step = int(meta.get("global_step", 0))
        else:
            tag = parse_checkpoint_tag(resume_dir)
            global_step = int(tag) if tag.isdigit() else 0
        start_epoch = global_step // steps_per_epoch
        if logger is not None:
            logger.info(
                f"Resumed full training state from {resume_dir} "
                f"(global_step={global_step}, start_epoch={start_epoch})"
            )

    mid_step = max(1, total_steps // 2)
    print_freq = int(cfg.get("print_freq", 100))
    save_freq = int(cfg.get("save_freq", 0))
    grad_max_norm = float(cfg.get("grad_max_norm", 1.0))

    if logger is not None:
        lr_step1 = float(cfg.lr) * compute_lr_multiplier(0, total_steps, warmup_steps, args.min_lr_ratio)
        lr_mid = float(cfg.lr) * compute_lr_multiplier(
            max(0, mid_step - 1), total_steps, warmup_steps, args.min_lr_ratio
        )
        lr_end = float(cfg.lr) * compute_lr_multiplier(
            max(0, total_steps - 1), total_steps, warmup_steps, args.min_lr_ratio
        )
        logger.info(
            "Start 360Loc training | exp=%s | res=%dx%d | world=%d | mp=%s | "
            "bs=%d | grad_accum=%d | global_bs=%d | params=%.2fM (trainable=%.2fM)"
            % (
                cfg.get("exp_name", "omni_360loc"),
                res_h,
                res_w,
                accelerator.num_processes,
                accelerator.mixed_precision,
                train_batch_size,
                grad_accum,
                train_batch_size * grad_accum * accelerator.num_processes,
                n_total / 1e6,
                n_trainable / 1e6,
            )
        )
        logger.info(
            "Schedule | epochs=%d | samples/rank=%d | batches/ep=%d | steps/ep=%d | "
            "total_steps=%d | warmup=%d | lr=%.2e (bb_scale=%.3g) | "
            "lr_plan(step1=%.2e, mid@%d=%.2e, end@%d=%.2e)"
            % (
                effective_max_epochs,
                local_samples,
                batches_per_epoch,
                steps_per_epoch,
                total_steps,
                warmup_steps,
                float(cfg.lr),
                float(args.backbone_lr_scale),
                lr_step1,
                mid_step,
                lr_mid,
                total_steps,
                lr_end,
            )
        )
        logger.info(
            "Paths & flags | work_dir=%s | data_root=%s | seed=%d | use_ckpt=%s | lpips_ckpt=%s | "
            "save_freq=%d | val_freq=%d | save_final=%s"
            % (
                work_dir,
                data_root,
                int(cfg.seed),
                cfg.model.get("use_checkpoint", False),
                cfg.model.get("use_lpips_checkpoint", cfg.loss_args.get("use_lpips_checkpoint", False)),
                save_freq,
                val_freq,
                bool(args.save_final),
            )
        )

    last_saved_step = global_step
    stop_training = global_step >= total_steps
    consecutive_nonfinite_grads = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, effective_max_epochs):
        if stop_training:
            break
        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        _set_train_mode(my_model, raw_model)

        accum_loss = 0.0
        accum_psnr = 0.0
        accum_count = 0
        last_log_terms = {}
        step_t0 = time.time()

        for batch_idx, batch in enumerate(train_dataloader):
            if batch_idx >= batches_per_epoch:
                break
            batch = _move_to_device(batch, accelerator.device)

            with accelerator.accumulate(my_model):
                with accelerator.autocast():
                    outputs = my_model(
                        batch,
                        "train",
                        iter=global_step,
                        iter_end=total_steps,
                    )
                loss = outputs[0]
                log_terms = outputs[1]
                render_pkg_fuse = outputs[2]
                data_dict = outputs[8]

                # Cross-rank NaN/Inf guard so all ranks abort cleanly without NCCL hang
                loss_finite = torch.isfinite(loss.detach()).to(
                    device=accelerator.device, dtype=torch.int32
                )
                if (
                    accelerator.num_processes > 1
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    torch.distributed.all_reduce(
                        loss_finite, op=torch.distributed.ReduceOp.MIN
                    )
                if int(loss_finite.item()) == 0:
                    err_msg = (
                        f"Non-finite loss detected at step={global_step + 1}/{total_steps}, "
                        f"epoch={epoch}, rank={accelerator.process_index}, "
                        f"loss={loss.detach().float().item()}, terms={log_terms}"
                    )
                    if logger is not None:
                        logger.error(err_msg)
                    raise RuntimeError(err_msg)

                with torch.no_grad():
                    mse = F.mse_loss(
                        render_pkg_fuse["image"].detach().float().clamp(0.0, 1.0),
                        data_dict["rgb_gt"].detach().float().clamp(0.0, 1.0),
                    )
                    batch_psnr = float((-10.0 * torch.log10(mse.clamp(min=1e-10))).item())

                accum_loss += float(loss.detach().float().item())
                accum_psnr += batch_psnr
                accum_count += 1
                last_log_terms = log_terms

                accelerator.backward(loss)

                grad_norm = None
                step_skipped_nonfinite_grad = False
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        my_model.parameters(), grad_max_norm
                    )
                    gn_val = (
                        float(grad_norm.item())
                        if isinstance(grad_norm, torch.Tensor)
                        else float(grad_norm)
                        if grad_norm is not None
                        else 0.0
                    )
                    grad_finite = torch.tensor(
                        1 if math.isfinite(gn_val) else 0,
                        device=accelerator.device,
                        dtype=torch.int32,
                    )
                    if (
                        accelerator.num_processes > 1
                        and torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                    ):
                        torch.distributed.all_reduce(
                            grad_finite, op=torch.distributed.ReduceOp.MIN
                        )
                    if int(grad_finite.item()) == 0:
                        step_skipped_nonfinite_grad = True
                        consecutive_nonfinite_grads += 1
                        if logger is not None:
                            logger.warning(
                                "[WARN] Non-finite grad_norm=%s at step=%d/%d (epoch=%d, consecutive=%d); "
                                "skipping optimizer.step() to preserve weights.",
                                gn_val,
                                global_step + 1,
                                total_steps,
                                epoch,
                                consecutive_nonfinite_grads,
                            )
                        optimizer.zero_grad(set_to_none=True)
                        if consecutive_nonfinite_grads >= 5:
                            raise RuntimeError(
                                f"Aborting after {consecutive_nonfinite_grads} consecutive non-finite "
                                f"gradient steps at step={global_step + 1}/{total_steps}."
                            )
                    else:
                        consecutive_nonfinite_grads = 0
                if not step_skipped_nonfinite_grad:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                if step_skipped_nonfinite_grad:
                    accum_loss = 0.0
                    accum_psnr = 0.0
                    accum_count = 0
                    step_t0 = time.time()
                    continue
                lr_used = float(optimizer.param_groups[0]["lr"])
                bb_lr_used = (
                    float(optimizer.param_groups[1]["lr"])
                    if len(optimizer.param_groups) > 1
                    else lr_used
                )
                if not accelerator.optimizer_step_was_skipped:
                    scheduler.step()

                global_step += 1
                step_dt = time.time() - step_t0
                avg_loss = accum_loss / max(1, accum_count)
                avg_psnr = accum_psnr / max(1, accum_count)
                grad_norm_val = (
                    float(grad_norm.item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm)
                    if grad_norm is not None
                    else 0.0
                )

                should_log = (
                    global_step == 1
                    or global_step == mid_step
                    or global_step == total_steps
                    or (print_freq > 0 and global_step % print_freq == 0)
                )
                if should_log and accelerator.is_main_process and logger is not None:
                    if torch.cuda.is_available():
                        cur_gb = torch.cuda.memory_allocated(accelerator.device) / (1024 ** 3)
                        max_gb = torch.cuda.max_memory_allocated(accelerator.device) / (1024 ** 3)
                        vram_str = f"{cur_gb:.2f}/{max_gb:.2f}GB"
                    else:
                        vram_str = "CPU"
                    extra_parts = []
                    for key, label in (
                        ("train/loss_recon", "recon"),
                        ("train/loss_perceptual", "perc"),
                        ("train/loss_depth_abs", "dpt"),
                    ):
                        if key in last_log_terms:
                            extra_parts.append(f"{label}={float(last_log_terms[key]):.4f}")
                    extra_str = (" " + " ".join(extra_parts)) if extra_parts else ""
                    logger.info(
                        "[Step %d/%d | Ep %d] loss=%.4f psnr=%.2f lr=%.6e bb_lr=%.6e "
                        "gnorm=%.2f s/iter=%.3f vram=%s%s"
                        % (
                            global_step,
                            total_steps,
                            epoch,
                            avg_loss,
                            avg_psnr,
                            lr_used,
                            bb_lr_used,
                            grad_norm_val,
                            step_dt,
                            vram_str,
                            extra_str,
                        )
                    )

                if report_to is not None:
                    tracker_payload = {
                        "train/loss": avg_loss,
                        "train/psnr": avg_psnr,
                        "train/lr": lr_used,
                        "train/bb_lr": bb_lr_used,
                        "train/grad_norm": grad_norm_val,
                        "train/s_per_iter": step_dt,
                    }
                    for k, v in last_log_terms.items():
                        tracker_payload[k] = float(v)
                    accelerator.log(tracker_payload, step=global_step)

                if save_freq > 0 and global_step % save_freq == 0:
                    save_checkpoint(
                        accelerator,
                        work_dir,
                        global_step,
                        epoch,
                        total_steps,
                        (res_h, res_w),
                        logger=logger,
                    )
                    last_saved_step = global_step

                if val_freq > 0 and global_step % val_freq == 0:
                    val_metrics = run_validation(
                        accelerator,
                        my_model,
                        val_dataloader,
                        global_step=global_step,
                        total_steps=total_steps,
                        epoch=epoch,
                        max_batches=int(args.val_max_batches),
                        logger=logger,
                    )
                    if report_to is not None and val_metrics and accelerator.is_main_process:
                        accelerator.log(val_metrics, step=global_step)

                accum_loss = 0.0
                accum_psnr = 0.0
                accum_count = 0
                step_t0 = time.time()

                if global_step >= total_steps:
                    stop_training = True
                    break

    if args.save_final and global_step > 0 and global_step != last_saved_step:
        save_checkpoint(
            accelerator,
            work_dir,
            global_step,
            min(effective_max_epochs - 1, global_step // steps_per_epoch),
            total_steps,
            (res_h, res_w),
            logger=logger,
        )

    if logger is not None:
        final_lr = float(optimizer.param_groups[0]["lr"])
        peak_gb = (
            torch.cuda.max_memory_allocated(accelerator.device) / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        logger.info(
            "Finished 360Loc training | global_step=%d/%d | final_next_lr=%.6e | peak_vram=%.2fGB"
            % (global_step, total_steps, final_lr, peak_gb)
        )

    accelerator.wait_for_everyone()
    accelerator.end_training()


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Train panoramic Omni-Scene* on 360Loc with DDP + BF16."
    )
    parser.add_argument("--py-config", required=True, help="Path to mmengine config file.")
    parser.add_argument("--work-dir", type=str, default=None, help="Output work directory for checkpoints and logs.")
    parser.add_argument("--output-dir", type=str, default=None, help="Alias for --work-dir.")
    parser.add_argument("--data-root", type=str, default=None, help="Path to 360Loc root (overrides CYLINDERSPLAT_360LOC).")
    parser.add_argument("--init-from", type=str, default=None, help="Initialize model weights strictly from checkpoint dir or model.safetensors (fresh optimizer/scheduler).")
    parser.add_argument("--resume-from", type=str, default=None, help="Resume full Accelerate state from checkpoint dir or 'latest'.")
    parser.add_argument("--allow-partial-load", action="store_true", help="Allow partial key loading when using --init-from.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-GPU training micro-batch size.")
    parser.add_argument("--val-batch-size", type=int, default=None, help="Override validation batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override base learning rate.")
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1, help="Backbone LR multiplier relative to --lr (default: 0.1).")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override linear warmup optimizer steps.")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor as fraction of base LR (default: 0.1).")
    parser.add_argument("--grad-max-norm", type=float, default=None, help="Override gradient clipping max norm.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override maximum training epochs.")
    parser.add_argument("--max-steps", type=int, default=0, help="Stop cleanly after N optimizer steps (0 = run full epochs).")
    parser.add_argument("--save-freq", type=int, default=None, help="Checkpoint save interval in optimizer steps (<=0 disables periodic saves).")
    parser.add_argument("--val-freq", type=int, default=None, help="Validation interval in optimizer steps (<=0 disables periodic val).")
    parser.add_argument("--val-max-batches", type=int, default=0, help="Cap validation batches per eval (0 = full val loader).")
    parser.add_argument("--print-freq", type=int, default=None, help="Logging interval in optimizer steps.")
    parser.add_argument("--save-final", action="store_true", help="Save final checkpoint upon training completion.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    parser.add_argument("--times-per-scene", type=int, default=None, help="Override training samples per sequence (default: 1000).")
    parser.add_argument("--val-times-per-scene", type=int, default=10, help="Validation samples per atrium sequence (default: 10, i.e. 50 samples).")
    parser.add_argument("--seed", type=int, default=1111, help="Random seed (default: 1111).")
    parser.add_argument("--mixed-precision", type=str, default=None, choices=["no", "fp16", "bf16"], help="Override mixed precision mode.")
    parser.add_argument("--use-checkpoint", type=str2bool, default=None, help="Override activation checkpointing ('true'/'false').")
    parser.add_argument("--lpips-checkpoint", type=str2bool, default=None, help="Override LPIPS VGG16 checkpointing ('true'/'false').")
    parser.add_argument("--lpips-max-hw", type=parse_hw_override, default=None, help="Override LPIPS max spatial resolution ('H,W', 'HxW', or 'none').")
    parser.add_argument("--report-to", type=str, default=None, help="Tracker backend ('tensorboard', 'wandb', or 'none').")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    main(args)
