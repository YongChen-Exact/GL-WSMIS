"""Standalone segmentation evaluation with three-level confidence and entropy visualization."""
import math
import os

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

from datasets import get_dataloader
from models import get_model_opt
from parse_args import args_parser
from utils import mkdirs, setup_logger
from utils.metric import compute_asd, compute_dice, compute_hd95, compute_iou


def load(path, model, optimizer=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_state_dicts = checkpoint["model_state_dicts"]
    opt_state_dicts = checkpoint["opt_state_dicts"]

    assert len(model) == len(model_state_dicts), (
        f"Checkpoint has {len(model_state_dicts)} sub-models "
        f"but received {len(model)} models."
    )
    for sub_net, state_dict in zip(model, model_state_dicts):
        target = sub_net.module if isinstance(sub_net, nn.DataParallel) else sub_net
        target.load_state_dict(state_dict)

    if optimizer is not None:
        for opt, state_dict in zip(optimizer, opt_state_dicts):
            opt.load_state_dict(state_dict)

    return {
        "epoch": checkpoint.get("epoch"),
        "iteration": checkpoint.get("iteration"),
        "best_performance": checkpoint.get("best_performance"),
        "best_iteration": checkpoint.get("best_iteration"),
    }


def validate(args, dataloader, model, save_pred=False, save_root=None):
    anchoring_model, expansion_model = model
    device = next(anchoring_model.parameters()).device
    anchoring_model.eval()
    expansion_model.eval()

    iou_branches = [[] for _ in range(2)]
    dice_branches = [[] for _ in range(2)]
    hd95_branches = [[] for _ in range(2)]
    asd_branches = [[] for _ in range(2)]

    iou_ensemble, dice_ensemble, hd95_ensemble, asd_ensemble = [], [], [], []

    with torch.no_grad():
        for minibatch in dataloader:
            names = minibatch.get("subject_id", minibatch.get("name"))
            image = minibatch["image"].to(device)
            label = minibatch["label"].to(device)
            eval_mask = ~minibatch["trimap"].to(device) if "trimap" in minibatch else None

            with autocast(enabled=args.fp16):
                anchoring_output = anchoring_model(image)
                expansion_output = expansion_model(image)

                branch_preds = [
                    F.interpolate(
                        anchoring_output["logits"],
                        size=label.shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                    F.interpolate(
                        expansion_output["logits"],
                        size=label.shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    ),
                ]
                ensemble_pred = torch.stack(branch_preds, dim=0).mean(dim=0)

            if save_pred and save_root is not None:
                os.makedirs(save_root, exist_ok=True)

                expansion_fg_logits = branch_preds[1][:, 1:2, :, :]
                expansion_fg_prob = torch.sigmoid(expansion_fg_logits)
                expansion_three_level = torch.zeros_like(expansion_fg_prob)
                expansion_three_level[expansion_fg_prob >= 0.3] = 0.5
                expansion_three_level[expansion_fg_prob > 0.8] = 1.0

                eps = 1e-6
                prob_clamped = expansion_fg_prob.clamp(eps, 1 - eps)
                entropy = -(prob_clamped * torch.log(prob_clamped) + (1 - prob_clamped) * torch.log(1 - prob_clamped))
                entropy_norm = entropy / math.log(2)

                for b, sample_name in enumerate(names):
                    sample_stem = os.path.splitext(os.path.basename(str(sample_name)))[0]

                    pred_np = expansion_three_level[b, 0].detach().cpu().numpy()
                    Image.fromarray((pred_np * 255).astype(np.uint8)).save(
                        os.path.join(save_root, f"{sample_stem}.png")
                    )

                    entropy_np = entropy_norm[b, 0].detach().cpu().numpy()
                    heatmap = cv2.applyColorMap((entropy_np * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    Image.fromarray(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)).save(
                        os.path.join(save_root, f"{sample_stem}_entropy.png")
                    )

            for i in range(2):
                branch_fg_logits = branch_preds[i][:, 1:2, :, :]
                iou_branches[i].append(
                    compute_iou(branch_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
                )
                dice_branches[i].append(
                    compute_dice(branch_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
                )
                hd95_branches[i].append(compute_hd95(branch_fg_logits, label, mask=eval_mask).cpu().numpy())
                asd_branches[i].append(compute_asd(branch_fg_logits, label, mask=eval_mask).cpu().numpy())

            ensemble_fg_logits = ensemble_pred[:, 1:2, :, :]
            iou_ensemble.append(
                compute_iou(ensemble_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
            )
            dice_ensemble.append(
                compute_dice(ensemble_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
            )
            hd95_ensemble.append(compute_hd95(ensemble_fg_logits, label).cpu().numpy())
            asd_ensemble.append(compute_asd(ensemble_fg_logits, label).cpu().numpy())

    iou_ensemble = np.concatenate(iou_ensemble, axis=0)
    dice_ensemble = np.concatenate(dice_ensemble, axis=0)
    hd95_ensemble = np.concatenate(hd95_ensemble, axis=0)
    asd_ensemble = np.concatenate(asd_ensemble, axis=0)

    perf = {
        "miou": np.mean(iou_ensemble),
        "miou_std": np.std(iou_ensemble),
        "mdice": np.mean(dice_ensemble),
        "mdice_std": np.std(dice_ensemble),
        "hd95": np.nanmean(hd95_ensemble),
        "hd95_std": np.nanstd(hd95_ensemble),
        "asd": np.nanmean(asd_ensemble),
        "asd_std": np.nanstd(asd_ensemble),
    }

    for i in range(args.num_levels):
        iou_s = np.concatenate(iou_branches[i], axis=0)
        dice_s = np.concatenate(dice_branches[i], axis=0)
        hd95_s = np.concatenate(hd95_branches[i], axis=0)
        asd_s = np.concatenate(asd_branches[i], axis=0)

        perf[f"miou_{i + 1}"] = np.mean(iou_s)
        perf[f"miou_std_{i + 1}"] = np.std(iou_s)
        perf[f"mdice_{i + 1}"] = np.mean(dice_s)
        perf[f"mdice_std_{i + 1}"] = np.std(dice_s)
        perf[f"hd95_{i + 1}"] = np.nanmean(hd95_s)
        perf[f"hd95_std_{i + 1}"] = np.nanstd(hd95_s)
        perf[f"asd_{i + 1}"] = np.nanmean(asd_s)
        perf[f"asd_std_{i + 1}"] = np.nanstd(asd_s)

    return perf


def main():
    args = args_parser()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    ckpt_path = args.ckpt_path
    if not ckpt_path:
        raise ValueError("--ckpt_path must point to a trained segmentation checkpoint")
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")

    args.exp_path = os.path.dirname(os.path.abspath(ckpt_path))
    mkdirs(args.exp_path)
    logger = setup_logger("test", args.exp_path, "test", screen=True, tofile=False)
    logger.propagate = False
    logger.info(args)

    model, _ = get_model_opt(args)
    if isinstance(model, list):
        model = [m.to(device) for m in model]
    else:
        model = model.to(device)

    assert os.path.isfile(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    meta = load(ckpt_path, model=model, optimizer=None)
    logger.info(
        f"Loaded checkpoint from '{ckpt_path}' | "
        f"epoch={meta['epoch']} | iter={meta['iteration']} | "
        f"best_performance={meta['best_performance']} | "
        f"best_iter={meta['best_iteration']}"
    )

    test_loader = get_dataloader(args, split="test")
    save_root = os.path.join(args.exp_path, "expansion_predictions")
    os.makedirs(save_root, exist_ok=True)
    perf = validate(args, test_loader, model, save_pred=True, save_root=save_root)

    branch_titles = ("Anchoring Branch", "Expansion Branch")
    logger.info("=== Test Results ===")
    logger.info(f"  mIoU  : {perf['miou']:.4f} ± {perf['miou_std']:.4f}")
    logger.info(f"  mDice : {perf['mdice']:.4f} ± {perf['mdice_std']:.4f}")
    logger.info(f"  HD95  : {perf['hd95']:.4f} ± {perf['hd95_std']:.4f}")
    logger.info(f"  ASD   : {perf['asd']:.4f} ± {perf['asd_std']:.4f}")

    for i in range(args.num_levels):
        title = branch_titles[i] if i < len(branch_titles) else f"Branch {i + 1}"
        logger.info(f"  --- {title} ---")
        logger.info(f"  mIoU_{i + 1}  : {perf[f'miou_{i + 1}']:.4f} ± {perf[f'miou_std_{i + 1}']:.4f}")
        logger.info(f"  mDice_{i + 1} : {perf[f'mdice_{i + 1}']:.4f} ± {perf[f'mdice_std_{i + 1}']:.4f}")
        logger.info(f"  HD95_{i + 1}  : {perf[f'hd95_{i + 1}']:.4f} ± {perf[f'hd95_std_{i + 1}']:.4f}")
        logger.info(f"  ASD_{i + 1}   : {perf[f'asd_{i + 1}']:.4f} ± {perf[f'asd_std_{i + 1}']:.4f}")


if __name__ == "__main__":
    main()
