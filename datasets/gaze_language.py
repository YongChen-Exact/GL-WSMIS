"""Image-only inputs with two precomputed weak supervision targets."""
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from monai.transforms import Compose, EnsureChannelFirstd, NormalizeIntensityd, RandFlipd, Resized
from torch.utils.data import Dataset


class GazeLanguageDataset(Dataset):
    def __init__(self, args):
        self.root = Path(args.root)
        self.image_suffix = {"kvasir": ".jpg", "isic": ".jpg", "busi": ".png", "prostate": ".dcm"}[args.data]
        self.is_mri = args.data == "prostate"
        ids = [line.split()[0] for line in (self.root / "train.txt").read_text().splitlines() if line.strip()]
        self.ids = ids[:int(len(ids) * args.data_size_rate)]
        self.anchor_dir = Path(args.high_confidence_dir or self.root / "gaze" / "high_confidence")
        self.expansion_dir = Path(args.fused_mask_dir or self.root / "gaze" / "fused_expansion")
        masks = ["high_confidence_mask", "fused_expansion_mask"]
        keys = ["image", *masks]
        normalization = {} if self.is_mri else {
            "subtrahend": np.array([0.485, 0.456, 0.406]) * 255,
            "divisor": np.array([0.229, 0.224, 0.225]) * 255,
            "channel_wise": True,
        }
        self.transform = Compose([
            EnsureChannelFirstd("image", channel_dim="no_channel" if self.is_mri else 2),
            EnsureChannelFirstd(masks, channel_dim="no_channel"),
            NormalizeIntensityd("image", **normalization),
            Resized(keys, (args.spatial_size, args.spatial_size), mode=["bilinear", "nearest", "nearest"]),
            RandFlipd(keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys, prob=0.5, spatial_axis=1),
        ])

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def read_mask(folder, subject):
        with Image.open(folder / f"{subject}.png") as image:
            return (np.asarray(image.convert("L")) > 0).astype(np.float32)

    def __getitem__(self, index):
        subject = self.ids[index]
        path = self.root / "images" / (subject + self.image_suffix)
        if self.is_mri:
            image = pydicom.dcmread(path).pixel_array
        else:
            with Image.open(path) as source:
                image = np.asarray(source.convert("RGB"))
        return self.transform({
            "subject_id": subject,
            "image": image.astype(np.float32),
            "high_confidence_mask": self.read_mask(self.anchor_dir, subject),
            "fused_expansion_mask": self.read_mask(self.expansion_dir, subject),
        })
