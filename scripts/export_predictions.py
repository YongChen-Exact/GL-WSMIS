"""Evaluate a trained dual-branch GL-WSMIS checkpoint and export binary PNG masks."""
import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import get_dataloader
from models.unet import AnchoringUNet, ExpansionUNet
from utils.metric import compute_dice, compute_iou


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, required=True, choices=["kvasir", "isic", "prostate", "busi"])
    parser.add_argument("--root", type=str, required=True, help="Root path of the dataset")
    parser.add_argument("--spatial_size", type=int, default=224)
    parser.add_argument("--data_size_rate", type=float, default=1.0)

    parser.add_argument("--model", type=str, default="unet")
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--ckpt_path", type=str, required=True, help="Trained segmentation checkpoint (.pth)")
    parser.add_argument("--save_root", type=str, required=True, help="Output directory for PNG masks")

    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--num_worker", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--method", type=str, default="gl_wsmis", choices=["gl_wsmis", "gaze_sup"])
    parser.add_argument("--num_levels", type=int, default=2)
    parser.add_argument("--feat_dim", type=int, default=128)
    return parser.parse_args()


def save_pred_as_png(pred_logits: torch.Tensor, save_dir: str, filenames: list):
    os.makedirs(save_dir, exist_ok=True)
    pred_binary = (pred_logits[:, 1:2, :, :] > 0).float()

    for i, fname in enumerate(filenames):
        mask_np = pred_binary[i, 0].cpu().numpy()
        mask_uint8 = (mask_np * 255).astype(np.uint8)
        stem = os.path.splitext(os.path.basename(str(fname)))[0]
        Image.fromarray(mask_uint8).save(os.path.join(save_dir, f"{stem}.png"))


def load_checkpoint(anchoring_model, expansion_model, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    states = ckpt["model_state_dicts"]
    if len(states) < 2:
        raise ValueError(f"Expected 2 branch state_dicts in {ckpt_path}, found {len(states)}")

    anchoring_model.load_state_dict(states[0])
    expansion_model.load_state_dict(states[1])

    print(
        f"Loaded checkpoint from {ckpt_path} "
        f"(epoch={ckpt.get('epoch', '?')}, iteration={ckpt.get('iteration', '?')}, "
        f"best_performance={ckpt.get('best_performance', '?')})"
    )
    return anchoring_model, expansion_model


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    test_loader = get_dataloader(args, split="test")

    anchoring_model = AnchoringUNet(in_channels=args.in_channels, out_channels=2, feat_dim=args.feat_dim)
    expansion_model = ExpansionUNet(in_channels=args.in_channels, out_channels=2, feat_dim=args.feat_dim)

    anchoring_model, expansion_model = load_checkpoint(anchoring_model, expansion_model, args.ckpt_path, device)
    anchoring_model = anchoring_model.to(device).eval()
    expansion_model = expansion_model.to(device).eval()

    save_ensemble = os.path.join(args.save_root, "ensemble")
    save_anchoring = os.path.join(args.save_root, "anchoring")
    save_expansion = os.path.join(args.save_root, "expansion")

    iou_ensemble, dice_ensemble = [], []
    iou_anchoring, dice_anchoring = [], []
    iou_expansion, dice_expansion = [], []

    with torch.no_grad():
        for minibatch in test_loader:
            image = minibatch["image"].to(device)
            label = minibatch["label"].to(device)
            filenames = minibatch.get("subject_id", minibatch.get("name"))
            eval_mask = (~minibatch["trimap"].to(device)) if "trimap" in minibatch else None

            with autocast(enabled=args.fp16):
                anchoring_out = anchoring_model(image)
                expansion_out = expansion_model(image)

                anchoring_logits = F.interpolate(
                    anchoring_out["logits"], size=label.shape[2:], mode="bilinear", align_corners=False
                )
                expansion_logits = F.interpolate(
                    expansion_out["logits"], size=label.shape[2:], mode="bilinear", align_corners=False
                )
                ensemble_logits = (anchoring_logits + expansion_logits) / 2.0

            save_pred_as_png(ensemble_logits, save_ensemble, filenames)
            save_pred_as_png(anchoring_logits, save_anchoring, filenames)
            save_pred_as_png(expansion_logits, save_expansion, filenames)

            anchoring_fg = anchoring_logits[:, 1:2, :, :]
            expansion_fg = expansion_logits[:, 1:2, :, :]
            ensemble_fg = ensemble_logits[:, 1:2, :, :]

            iou_ensemble.append(compute_iou(ensemble_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())
            dice_ensemble.append(compute_dice(ensemble_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())
            iou_anchoring.append(compute_iou(anchoring_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())
            dice_anchoring.append(compute_dice(anchoring_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())
            iou_expansion.append(compute_iou(expansion_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())
            dice_expansion.append(compute_dice(expansion_fg, label, mask=eval_mask, do_threshold=True).cpu().numpy())

    def report(tag, ious, dices):
        ious = np.concatenate(ious, axis=0)
        dices = np.concatenate(dices, axis=0)
        print(f"[{tag}]  mIoU={np.mean(ious):.4f}±{np.std(ious):.4f}  mDice={np.mean(dices):.4f}±{np.std(dices):.4f}")

    print("\n===== Test Results =====")
    report("Ensemble ", iou_ensemble, dice_ensemble)
    report("Anchoring", iou_anchoring, dice_anchoring)
    report("Expansion", iou_expansion, dice_expansion)
    print(f"\nPredictions saved to: {args.save_root}")


if __name__ == "__main__":
    main()
