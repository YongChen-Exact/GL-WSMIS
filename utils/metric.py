import torch
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
from sklearn.linear_model import LogisticRegression

from medpy.metric import binary
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface_distances(pred, gt, spacing=None):
    """
    pred, gt: binary numpy arrays, shape [H, W] or [D, H, W]
    spacing: pixel spacing, e.g., (1.0, 1.0) for 2D
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if spacing is None:
        spacing = tuple([1.0] * pred.ndim)

    if pred.sum() == 0 and gt.sum() == 0:
        return np.array([0.0])

    if pred.sum() == 0 or gt.sum() == 0:
        return np.array([np.inf])

    pred_border = pred ^ binary_erosion(pred)
    gt_border = gt ^ binary_erosion(gt)

    dt_gt = distance_transform_edt(~gt_border, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=spacing)

    dist_pred_to_gt = dt_gt[pred_border]
    dist_gt_to_pred = dt_pred[gt_border]

    surface_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred], axis=0)

    return surface_distances


def compute_hd95(input, target, mask=None, include_background=False, do_threshold=True):
    """
    input:  torch.Tensor, shape [B, C, H, W], logits
    target: torch.Tensor, shape [B, C, H, W]
    mask:   torch.Tensor, shape [B, C, H, W] or None

    return:
        hd95: torch.Tensor, shape [B]
    """

    device = input.device

    # Apply sigmoid activation consistently with compute_dice
    input = torch.sigmoid(input)

    # Binarize predictions before computing surface-based HD95
    if do_threshold:
        input = (input > 0.5).float()
    else:
        input = (input > 0.5).float()

    target = target.float()
    target = (target > 0.5).float()

    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.float()

    assert input.shape == target.shape

    # Apply evaluation region mask
    input = input * mask
    target = target * mask

    # Convert tensors to boolean NumPy arrays on CPU
    input_np = input.detach().cpu().numpy().astype(bool)
    target_np = target.detach().cpu().numpy().astype(bool)

    B, C = input_np.shape[:2]

    hd95_batch = []

    for b in range(B):
        hd95_channel = []

        for c in range(C):
            # Follow the same foreground channel selection rule as compute_dice
            if include_background and C > 1 and c == 0:
                continue

            pred_b_c = input_np[b, c]
            gt_b_c = target_np[b, c]

            if pred_b_c.sum() > 0 and gt_b_c.sum() > 0:
                value = binary.hd95(pred_b_c, gt_b_c)
            elif pred_b_c.sum() == 0 and gt_b_c.sum() == 0:
                value = 0.0
            else:
                value = np.nan

            hd95_channel.append(value)

        if len(hd95_channel) == 0:
            hd95_batch.append(np.nan)
        else:
            hd95_batch.append(np.nanmean(hd95_channel))

    hd95_batch = torch.tensor(hd95_batch, dtype=torch.float32, device=device)

    return hd95_batch

def compute_asd(input, target, mask=None, include_background=False, do_threshold=True):
    """
    input:  torch.Tensor, shape [B, C, H, W], logits
    target: torch.Tensor, shape [B, C, H, W]
    mask:   torch.Tensor, shape [B, C, H, W] or None

    return:
        asd: torch.Tensor, shape [B]
    """

    device = input.device

    # Apply sigmoid activation consistently with compute_dice and compute_hd95
    input = torch.sigmoid(input)

    # Binarize predictions before computing surface-based ASD
    if do_threshold:
        input = (input > 0.5).float()
    else:
        input = (input > 0.5).float()

    target = target.float()
    target = (target > 0.5).float()

    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.float()

    assert input.shape == target.shape

    # Apply evaluation region mask
    input = input * mask
    target = target * mask

    # Convert tensors to boolean NumPy arrays on CPU
    input_np = input.detach().cpu().numpy().astype(bool)
    target_np = target.detach().cpu().numpy().astype(bool)

    B, C = input_np.shape[:2]

    asd_batch = []

    for b in range(B):
        asd_channel = []

        for c in range(C):
            # Follow the same foreground channel selection rule as compute_hd95
            if include_background and C > 1 and c == 0:
                continue

            pred_b_c = input_np[b, c]
            gt_b_c = target_np[b, c]

            if pred_b_c.sum() > 0 and gt_b_c.sum() > 0:
                value = binary.asd(pred_b_c, gt_b_c)
            elif pred_b_c.sum() == 0 and gt_b_c.sum() == 0:
                value = 0.0
            else:
                value = np.nan

            asd_channel.append(value)

        if len(asd_channel) == 0:
            asd_batch.append(np.nan)
        else:
            asd_batch.append(np.nanmean(asd_channel))

    asd_batch = torch.tensor(asd_batch, dtype=torch.float32, device=device)

    return asd_batch

def compute_iou(input, target, mask=None, include_background=False, do_threshold=False):
    input = torch.sigmoid(input)
    if do_threshold:
        input = (input > 0.5).float()
    target = target.float()

    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.int()

    assert input.shape == target.shape

    reduce_axis = list(range(2, len(input.shape)))

    intersection = torch.sum(input * target * mask, dim=reduce_axis)
    input_o = torch.sum(input * mask, dim=reduce_axis)
    target_o = torch.sum(target * mask, dim=reduce_axis)

    union = input_o + target_o - intersection

    if include_background and input.shape[1] > 1:
        intersection = intersection[:, 1:]
        union = union[:, 1:]

    iou = torch.mean(intersection / (union + 1e-7), dim=1)

    return iou


def compute_acc(input, target, mask=None, include_background=False):
    input = (torch.sigmoid(input) > 0.5).float()
    target = target.float()

    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.int()

    assert input.shape == target.shape

    reduce_axis = list(range(2, len(input.shape)))

    corrects = (input == target).float()
    corrects = torch.sum(corrects * mask, dim=reduce_axis)

    divison = torch.sum(mask, dim=reduce_axis)

    if include_background and input.shape[1] > 1:
        corrects = corrects[:, 1:]
        divison = divison[:, 1:]

    iou = torch.mean(corrects / (divison + 1e-7), dim=1)

    return iou


def compute_dice(input, target, mask=None, include_background=False, do_threshold=False):
    input = torch.sigmoid(input)
    if do_threshold:
        input = (input > 0.5).float()
    target = target.float()

    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.int()

    assert input.shape == target.shape

    reduce_axis = list(range(2, len(input.shape)))

    intersection = torch.sum(input * target * mask, dim=reduce_axis)
    input_o = torch.sum(input * mask, dim=reduce_axis)
    target_o = torch.sum(target * mask, dim=reduce_axis)

    if include_background and input.shape[1] > 1:
        intersection = intersection[:, 1:]
        input_o = input_o[:, 1:]
        target_o = target_o[:, 1:]

    dice = torch.mean(2 * intersection / (input_o + target_o + 1e-7), dim=1)
    return dice


def compute_cluster_nmi(input, target, mask=None):
    B, C, H, W = input.shape

    input = input.permute(0, 2, 3, 1).contiguous().view(-1, C)
    target = target.view(-1)

    assert input.shape[0] == target.shape[0]

    if mask is not None:
        mask = mask.int().view(-1)

        input = input[mask != 0, :]
        target = target[mask != 0]

    input = input.detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    pred = KMeans(n_clusters=2, n_init="auto", max_iter=1000).fit_predict(input)

    nmi = normalized_mutual_info_score(target, pred)

    return nmi


def compute_downstream_cls_score(input, target, mask=None):
    B, C, H, W = input.shape

    input = input.permute(0, 2, 3, 1).contiguous().view(-1, C)
    target = target.view(-1)

    assert input.shape[0] == target.shape[0]

    if mask is not None:
        mask = mask.int().view(-1)

        input = input[mask != 0, :]
        target = target[mask != 0]

    input = input.detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    clf = LogisticRegression(max_iter=100).fit(input, target)
    acc = clf.score(input, target)

    return acc
