"""Compute Dice statistics between a reference mask folder and a predicted/pseudo-mask folder."""
import argparse
import os

import cv2
import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


def calculate_dice(mask1, mask2):
    mask1_bool = mask1 > 127
    mask2_bool = mask2 > 127
    intersection = np.logical_and(mask1_bool, mask2_bool).sum()
    sum_masks = mask1_bool.sum() + mask2_bool.sum()
    if sum_masks == 0:
        return 1.0
    return (2.0 * intersection) / sum_masks


def find_file_with_extensions(directory, basename, extensions):
    for ext in extensions:
        filepath = os.path.join(directory, basename + ext)
        if os.path.exists(filepath):
            return filepath
    return None


def compute_dice_between_folders(
    reference_dir,
    prediction_dir,
    reference_suffix=".png",
    prediction_extensions=None,
    save_missing_log=False,
):
    if prediction_extensions is None:
        prediction_extensions = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]

    files_ref = sorted(f for f in os.listdir(reference_dir) if f.endswith(reference_suffix))
    dice_scores = []
    results = {}
    missing_files = []
    mismatched_sizes = []

    for filename in tqdm(files_ref, desc="Computing Dice"):
        basename = os.path.splitext(filename)[0]
        path_pred = find_file_with_extensions(prediction_dir, basename, prediction_extensions)
        if path_pred is None:
            missing_files.append(filename)
            continue

        img_ref = cv2.imread(os.path.join(reference_dir, filename), cv2.IMREAD_GRAYSCALE)
        img_pred = cv2.imread(path_pred, cv2.IMREAD_GRAYSCALE)
        if img_ref is None or img_pred is None:
            continue

        if img_ref.shape != img_pred.shape:
            mismatched_sizes.append((filename, img_ref.shape, img_pred.shape))
            continue

        dice = calculate_dice(img_ref, img_pred)
        dice_scores.append(dice)
        results[filename] = {"dice": dice, "matched_file": os.path.basename(path_pred)}

    if save_missing_log and missing_files:
        log_path = os.path.join(os.path.dirname(prediction_dir), "missing_files_log.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            for item in missing_files:
                f.write(f"{item}\n")

    if not dice_scores:
        raise RuntimeError("No matching mask pairs were evaluated.")

    scores_np = np.array(dice_scores)
    return {
        "scores": scores_np,
        "avg": float(np.mean(scores_np)),
        "std": float(np.std(scores_np)),
        "min": float(np.min(scores_np)),
        "max": float(np.max(scores_np)),
        "count": len(scores_np),
        "missing_count": len(missing_files),
        "mismatched_count": len(mismatched_sizes),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True, help="Directory of ground-truth masks")
    parser.add_argument("--prediction-dir", required=True, help="Directory of predicted or fused expansion masks")
    parser.add_argument("--reference-suffix", default=".png", help="Filename extension in reference-dir")
    parser.add_argument("--save-missing-log", action="store_true")
    args = parser.parse_args()

    stats = compute_dice_between_folders(
        reference_dir=args.reference_dir,
        prediction_dir=args.prediction_dir,
        reference_suffix=args.reference_suffix,
        save_missing_log=args.save_missing_log,
    )
    print(f"Evaluated pairs : {stats['count']}")
    print(f"Mean Dice       : {stats['avg']:.4f} ± {stats['std']:.4f}")
    print(f"Min / Max Dice  : {stats['min']:.4f} / {stats['max']:.4f}")


if __name__ == "__main__":
    main()
