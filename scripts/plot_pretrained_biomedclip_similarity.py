"""Plot a 10x10 global image-text cosine similarity matrix using pretrained BioMedCLIP."""
import argparse
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from open_clip import create_model_from_pretrained, get_tokenizer
from PIL import Image
import torch
import torch.nn.functional as F


class PretrainedBiomedCLIPEncoder:
    HF_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

    def __init__(self, device):
        self.device = device
        self.model, self.preprocess = create_model_from_pretrained(self.HF_ID)
        self.tokenizer = get_tokenizer(self.HF_ID)
        self.model.to(device).eval()

    @torch.no_grad()
    def encode_image(self, pil_img):
        x = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        return F.normalize(self.model.encode_image(x), dim=-1)

    @torch.no_grad()
    def encode_text(self, text):
        tokens = self.tokenizer([text]).to(self.device)
        return F.normalize(self.model.encode_text(tokens), dim=-1)


def run(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    with open(args.text_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    text_mapping = {k: (v if isinstance(v, str) else v[0]) for k, v in raw.items()}

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    image_folder = Path(args.image_folder)
    candidates = [
        p for p in sorted(image_folder.iterdir())
        if p.suffix.lower() in image_exts and p.name in text_mapping
    ]
    if len(candidates) < args.num_samples:
        raise ValueError(f"Only {len(candidates)} matched pairs found (need {args.num_samples}).")

    random.seed(args.seed)
    selected = random.sample(candidates, args.num_samples)
    encoder = PretrainedBiomedCLIPEncoder(device)

    img_embeds, txt_embeds = [], []
    for path in selected:
        img = Image.open(path).convert("RGB")
        img_embeds.append(encoder.encode_image(img))
        txt_embeds.append(encoder.encode_text(text_mapping[path.name]))

    sim = (torch.cat(img_embeds, dim=0) @ torch.cat(txt_embeds, dim=0).T).cpu().numpy()

    n = args.num_samples
    fig_size = n * 0.7 + 2.5
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(sim, vmin=sim.min() - 0.05, vmax=sim.max() + 0.05, cmap="viridis", aspect="equal")
    tick_labels = [str(k) for k in range(n)]
    ax.tick_params(colors="#3a7fa8", length=0)
    ax.set_xticks(range(n))
    ax.set_xticklabels(tick_labels, fontsize=22, color="#000000")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tick_labels, fontsize=22, color="#000000")
    ax.set_xlabel("Text Index", color="#000000", fontsize=25, labelpad=8)
    ax.set_ylabel("Image Index", color="#000000", fontsize=25, labelpad=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5a")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#3a7fa8", labelcolor="#000000", labelsize=22)
    ax.set_title("Pretrained BioMedCLIP — Image × Text Cosine Similarity", fontsize=12, pad=14, fontweight="bold")
    plt.tight_layout()

    out_dir = Path(args.save_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pretrained_similarity_matrix.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved similarity matrix to {out_path}")


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--save-folder", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(get_parser())
