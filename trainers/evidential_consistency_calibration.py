"""Evidential Consistency Calibration (ECC) trainer for dual-branch GL-WSMIS segmentation."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

from .seg import SegTrainer
from utils.metric import compute_asd, compute_dice, compute_hd95, compute_iou


def kl_divergence(alpha, num_classes):
    ones = alpha.new_ones((1, num_classes))
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        + torch.lgamma(ones).sum(dim=1, keepdim=True)
        - torch.lgamma(ones.sum(dim=1, keepdim=True))
    )
    second_term = (
        (alpha - ones)
        .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
        .sum(dim=1, keepdim=True)
    )
    return first_term + second_term


def edl_loss(func, y, alpha, epoch_num, num_classes, annealing_step, use_kl=True):
    strength = torch.sum(alpha, dim=1, keepdim=True)
    digamma_term = torch.sum(y * (func(strength) - func(alpha)), dim=1, keepdim=True)

    if not use_kl:
        return digamma_term

    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32, device=alpha.device),
        torch.tensor(epoch_num / annealing_step, dtype=torch.float32, device=alpha.device),
    )

    kl_alpha = (alpha - 1) * (1 - y) + 1
    kl_div = annealing_coef * kl_divergence(kl_alpha, num_classes)
    return digamma_term + kl_div


def edl_digamma_loss(alpha, target, epoch_num, num_classes, annealing_step):
    """Pixel-wise Dirichlet evidential loss for segmentation."""
    target = target.squeeze(1).long()
    y_onehot = F.one_hot(target, num_classes=num_classes).float()
    y_flat = y_onehot.view(-1, num_classes)
    alpha_flat = alpha.permute(0, 2, 3, 1).reshape(-1, num_classes)
    loss = edl_loss(torch.digamma, y_flat, alpha_flat, epoch_num, num_classes, annealing_step)
    return torch.mean(loss)


def mask_disagreement_regions(
    image,
    high_confidence_mask,
    fused_expansion_mask,
    mask_ratio=0.3,
    block_size_range=(3, 10),
):
    """Randomly occlude blocks within regions where high-confidence and fused expansion masks disagree."""
    _, _, h, w = image.shape
    masked_image = image.clone()
    masked_expansion_mask = fused_expansion_mask.clone()

    anchor_np = high_confidence_mask.squeeze(1).cpu().numpy()
    expansion_np = fused_expansion_mask.squeeze(1).cpu().numpy()

    disagreement_mask = expansion_np != anchor_np
    disagreement_coords = np.argwhere(disagreement_mask)
    total_disagreement_pixels = disagreement_coords.shape[0]

    if total_disagreement_pixels == 0:
        return masked_image, masked_expansion_mask

    total_pixels_to_mask = int(total_disagreement_pixels * mask_ratio)
    masked_pixels = 0
    np.random.shuffle(disagreement_coords)

    for batch_idx, center_y, center_x in disagreement_coords:
        if masked_pixels >= total_pixels_to_mask:
            break

        block_size = np.random.randint(block_size_range[0], block_size_range[1] + 1)
        start_y = max(0, center_y - block_size // 2)
        end_y = min(h, center_y + block_size // 2 + 1)
        start_x = max(0, center_x - block_size // 2)
        end_x = min(w, center_x + block_size // 2 + 1)

        masked_image[batch_idx, :, start_y:end_y, start_x:end_x] = 0
        masked_expansion_mask[batch_idx, 0, start_y:end_y, start_x:end_x] = 0
        masked_pixels += (end_y - start_y) * (end_x - start_x)

    return masked_image, masked_expansion_mask


class ConsistencyWeight:
    """Sigmoid ramp-up schedule for cross-branch consistency calibration."""

    def __init__(self):
        self.final_w = 1
        self.iter_per_epoch = 100
        self.start_iter = 0 * self.iter_per_epoch
        self.rampup_length = 40 * self.iter_per_epoch
        self.rampup_func = self.sigmoid
        self.current_rampup = 0

    def __call__(self, current_idx):
        if current_idx <= self.start_iter:
            return 0.0
        self.current_rampup = self.rampup_func(current_idx - self.start_iter, self.rampup_length)
        return self.final_w * self.current_rampup

    @staticmethod
    def gaussian(start, current, rampup_length):
        assert rampup_length >= 0
        if current == 0 or current < start:
            return 0.0
        if current >= rampup_length:
            return 1.0
        return np.exp(-5 * (1 - current / rampup_length) ** 2)

    @staticmethod
    def sigmoid(current, rampup_length):
        if rampup_length == 0:
            return 1.0
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

    @staticmethod
    def linear(current, rampup_length):
        assert current >= 0 and rampup_length >= 0
        if current >= rampup_length:
            return 1.0
        return current / rampup_length


def calibrated_consistency_loss(
    inputs,
    targets,
    threshold=0.8,
    neg_threshold=0.2,
    conf_mask=True,
    uncertainty_map=None,
):
    """Uncertainty-calibrated cross-branch consistency loss across high-, low-, and mid-confidence pixels."""
    if not conf_mask:
        raise NotImplementedError
    targets_prob = F.softmax(targets, dim=1)

    if uncertainty_map is not None:
        conf_factor = 1.0 - uncertainty_map.squeeze(1)
    else:
        conf_factor = 1.0

    pos_weight = targets_prob.max(1)[0]
    pos_mask = pos_weight >= threshold

    neg_weight = targets_prob.min(1)[0]
    neg_mask = neg_weight < neg_threshold
    y_tilde = torch.argmax(targets, dim=1)

    mid_mask = (~pos_mask) & (~neg_mask)

    with torch.no_grad():
        targets_prob_detach = F.softmax(targets, dim=1)
    inputs_prob = F.softmax(inputs, dim=1)

    consistency_map = (1 - (inputs_prob * targets_prob_detach).sum(1)) * conf_factor
    consistency_mid = consistency_map[mid_mask]
    cons_loss = (
        consistency_mid.mean()
        if consistency_mid.numel() > 0
        else torch.tensor(0.0, device=inputs.device)
    )

    if not torch.any(pos_mask):
        positive_loss_mat = torch.tensor([0.0], device=targets.device)
    else:
        positive_loss_mat = F.nll_loss(torch.log_softmax(inputs, dim=1), y_tilde, reduction="none")
        positive_loss_mat = (positive_loss_mat * conf_factor)[pos_mask]

    if not torch.any(neg_mask):
        negative_loss_mat = torch.tensor([0.0], device=targets.device)
    else:
        inverse_prob = torch.clamp(1 - F.softmax(inputs, dim=1), min=1e-6, max=1.0)
        negative_loss_mat = F.nll_loss(inverse_prob.log(), (1 - y_tilde), reduction="none")
        negative_loss_mat = (negative_loss_mat * conf_factor)[neg_mask]

    return positive_loss_mat.mean() + negative_loss_mat.mean() + 0.5 * cons_loss


class EvidentialConsistencyTrainer(SegTrainer):
    BRANCH_DIRS = ("anchoring", "expansion")

    def __init__(self, *argv, **kargs):
        super().__init__(*argv, **kargs)
        self.main_metric = "mdice_2"
        self.weight_scheduler = ConsistencyWeight()
        self.iter_num = self.iteration - 1

    @staticmethod
    def rand_bbox(size, lam=None):
        w = size[2]
        h = size[3]
        b = size[0]
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        cx = np.random.randint(size=[b], low=int(w / 8), high=w)
        cy = np.random.randint(size=[b], low=int(h / 8), high=h)
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        return bbx1, bby1, bbx2, bby2

    def cut_mix(self, volume, target):
        mix_volume = volume.clone()
        mix_target = target.clone()

        u_rand_index = torch.randperm(volume.size(0), device=volume.device)
        u_bbx1, u_bby1, u_bbx2, u_bby2 = self.rand_bbox(volume.size(), lam=np.random.beta(4, 4))

        for i in range(mix_volume.shape[0]):
            mix_volume[i, :, u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]] = (
                volume[u_rand_index[i], :, u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]]
            )
            if len(mix_target.shape) > 3:
                mix_target[i, :, u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]] = (
                    target[u_rand_index[i], :, u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]]
                )
            else:
                mix_target[i, u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]] = (
                    target[u_rand_index[i], u_bbx1[i]:u_bbx2[i], u_bby1[i]:u_bby2[i]]
                )
        return mix_volume, mix_target

    def _update(self, minibatch):
        self.iter_num += 1
        image = minibatch["image"].to(self.device)
        anchoring_model, expansion_model = self.model
        anchoring_optimizer, expansion_optimizer = self.optimizer
        loss_dict = {"lr": anchoring_optimizer.param_groups[0]["lr"]}

        anchoring_model.train()
        expansion_model.train()

        with autocast(enabled=self.args.fp16):
            high_confidence_mask = minibatch["high_confidence_mask"].to(self.device)
            fused_expansion_mask = minibatch["fused_expansion_mask"].to(self.device)
            masked_image, masked_expansion_mask = mask_disagreement_regions(
                image,
                high_confidence_mask,
                fused_expansion_mask,
            )

            anchoring_output = anchoring_model(image)
            expansion_output = expansion_model(masked_image)

            # Foreground class logits (channel index 1)
            anchoring_fg_logits = anchoring_output["logits"][:, 1:2, :, :]
            expansion_fg_logits = expansion_output["logits"][:, 1:2, :, :]
            anchoring_seg_loss = self.criterion(anchoring_fg_logits, high_confidence_mask.float())
            expansion_seg_loss = self.criterion(expansion_fg_logits, masked_expansion_mask.float())

            consistency_weight = self.weight_scheduler(self.iter_num)

            expansion_target = expansion_output["logits"].clone().detach()
            alpha = expansion_output["alpha"].float()
            uncertainty_map = expansion_output["uncertainty"].clone().detach()
            evidential_loss = edl_digamma_loss(alpha, masked_expansion_mask, self.iter_num, 2, 3000)

            noise_1 = torch.zeros_like(image).uniform_(-0.2, 0.2)
            anchoring_cutmix_input, expansion_cutmix_guidance = self.cut_mix(
                image + noise_1,
                torch.cat((expansion_target, uncertainty_map), dim=1),
            )
            anchoring_cutmix_output = anchoring_model(anchoring_cutmix_input)
            expansion_to_anchoring_loss = calibrated_consistency_loss(
                inputs=anchoring_cutmix_output["logits"],
                targets=expansion_cutmix_guidance[:, :-1],
                threshold=0.8,
                neg_threshold=0.2,
                conf_mask=True,
                uncertainty_map=expansion_cutmix_guidance[:, -1:],
            )

            anchoring_target = anchoring_output["logits"].clone().detach()
            noise_2 = torch.zeros_like(image).uniform_(-0.2, 0.2)
            expansion_cutmix_input, anchoring_cutmix_guidance = self.cut_mix(
                image + noise_2,
                anchoring_target,
            )
            expansion_cutmix_output = expansion_model(expansion_cutmix_input)
            anchoring_to_expansion_loss = calibrated_consistency_loss(
                inputs=expansion_cutmix_output["logits"],
                targets=anchoring_cutmix_guidance,
                threshold=0.8,
                neg_threshold=0.2,
                conf_mask=True,
            )

            loss = (
                anchoring_seg_loss
                + expansion_seg_loss
                + 0.5 * evidential_loss
                + consistency_weight * (expansion_to_anchoring_loss + anchoring_to_expansion_loss)
            )

            loss_dict["anchoring_seg_loss"] = anchoring_seg_loss.item()
            loss_dict["expansion_seg_loss"] = expansion_seg_loss.item()
            loss_dict["edl_loss"] = evidential_loss.item()
            loss_dict["expansion_to_anchoring_loss"] = expansion_to_anchoring_loss.item()
            loss_dict["anchoring_to_expansion_loss"] = anchoring_to_expansion_loss.item()
            loss_dict["loss"] = loss.item()

        if self.args.fp16:
            for param in anchoring_model.parameters():
                param.grad = None
            for param in expansion_model.parameters():
                param.grad = None

            self.scaler.scale(loss).backward()
            self.scaler.step(anchoring_optimizer)
            self.scaler.step(expansion_optimizer)
            self.scaler.update()
        else:
            anchoring_optimizer.zero_grad()
            expansion_optimizer.zero_grad()
            loss.backward()
            anchoring_optimizer.step()
            expansion_optimizer.step()

        return loss_dict

    def validate(self, dataloader, model=None, save_pred=False, save_root=None):
        anchoring_model, expansion_model = self.model
        anchoring_model.eval()
        expansion_model.eval()

        iou_branches = [[] for _ in range(2)]
        dice_branches = [[] for _ in range(2)]
        hd95_branches = [[] for _ in range(2)]
        asd_branches = [[] for _ in range(2)]

        iou_ensemble, dice_ensemble = [], []
        hd95_ensemble, asd_ensemble = [], []

        with torch.no_grad():
            for minibatch in dataloader:
                image = minibatch["image"].to(self.device)
                label = minibatch["label"].to(self.device)
                eval_mask = ~minibatch["trimap"].to(self.device) if "trimap" in minibatch else None

                with autocast(enabled=self.args.fp16):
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
                    self.save_pred_batch(
                        ensemble_pred.clone(),
                        save_root=save_root,
                        save_filenames=minibatch["subject_id"],
                    )
                    for i, branch_name in enumerate(self.BRANCH_DIRS):
                        self.save_pred_batch(
                            branch_preds[i].clone(),
                            save_root=os.path.join(save_root, branch_name),
                            save_filenames=minibatch["subject_id"],
                        )

                for i in range(2):
                    branch_fg_logits = branch_preds[i][:, 1:2, :, :]
                    iou_branches[i].append(
                        compute_iou(branch_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
                    )
                    dice_branches[i].append(
                        compute_dice(branch_fg_logits, label, mask=eval_mask, do_threshold=True).cpu().numpy()
                    )
                    hd95_branches[i].append(compute_hd95(branch_fg_logits, label).cpu().numpy())
                    asd_branches[i].append(compute_asd(branch_fg_logits, label).cpu().numpy())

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

        performance_dict = {
            "miou": np.mean(iou_ensemble),
            "miou_std": np.std(iou_ensemble),
            "mdice": np.mean(dice_ensemble),
            "mdice_std": np.std(dice_ensemble),
            "hd95": np.nanmean(hd95_ensemble),
            "hd95_std": np.nanstd(hd95_ensemble),
            "asd": np.nanmean(asd_ensemble),
            "asd_std": np.nanstd(asd_ensemble),
        }

        for i in range(self.args.num_levels):
            iou_sub = np.concatenate(iou_branches[i], axis=0)
            dice_sub = np.concatenate(dice_branches[i], axis=0)
            hd95_sub = np.concatenate(hd95_branches[i], axis=0)
            asd_sub = np.concatenate(asd_branches[i], axis=0)

            performance_dict[f"miou_{i + 1}"] = np.mean(iou_sub)
            performance_dict[f"miou_std_{i + 1}"] = np.std(iou_sub)
            performance_dict[f"mdice_{i + 1}"] = np.mean(dice_sub)
            performance_dict[f"mdice_std_{i + 1}"] = np.std(dice_sub)
            performance_dict[f"hd95_{i + 1}"] = np.nanmean(hd95_sub)
            performance_dict[f"hd95_std_{i + 1}"] = np.nanstd(hd95_sub)
            performance_dict[f"asd_{i + 1}"] = np.nanmean(asd_sub)
            performance_dict[f"asd_std_{i + 1}"] = np.nanstd(asd_sub)

        return performance_dict
