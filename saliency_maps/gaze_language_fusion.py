"""Fuse a gaze map and a refined language-conditioned CAM, both scaled to 0–255."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def fuse_gaze_and_cam(gaze_map, refined_cam, slope=8, bias=0.7):
    if gaze_map.ndim != 2 or gaze_map.shape != refined_cam.shape:
        raise ValueError("Gaze and CAM must be aligned grayscale images of the same size")
    gaze = gaze_map / 255.0
    cam = refined_cam / 255.0
    uncertain = (gaze > 0.2) & (gaze < 0.4)
    expansion_mask = (gaze > 0.4).astype(np.float32)
    expansion_mask[uncertain] = 1 / (1 + np.exp(-slope * (gaze[uncertain] + cam[uncertain] - bias)))
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx((expansion_mask > 0.5).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel) * 255


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read {path}")
    return image


def fuse_directory(gaze_dir, cam_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    cams = {p.stem: p for p in cam_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    for path in sorted(gaze_dir.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            mask = fuse_gaze_and_cam(read_gray(path), read_gray(cams[path.stem]))
            target = output_dir / (path.stem + ".png")
            if not cv2.imwrite(str(target), mask):
                raise OSError(f"Could not write {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gaze_dir", "cam_dir", "output_dir"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fuse_directory(args.gaze_dir, args.cam_dir, args.output_dir)
