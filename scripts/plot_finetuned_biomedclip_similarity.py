"""Plot a global image-text cosine similarity matrix using a PLA fine-tuned BioMedCLIP checkpoint."""
import argparse
import glob
import json
import os
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from open_clip import create_model_from_pretrained, get_tokenizer
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from saliency_maps.language_reliability_map import LocalAlignedBiomedCLIP


def resolve_checkpoint_path(checkpoint_path: str, checkpoint_dir: str) -> str:
    if checkpoint_path:
        return checkpoint_path
    pts = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt"))
    if not pts:
        raise FileNotFoundError(f"No epoch_*.pt files found in {checkpoint_dir}")
    pts.sort(key=lambda p: int(Path(p).stem.split("_")[1]))
    return pts[-1]


def load_finetuned_model(biomedclip_dir: str, pt_path: str, device: torch.device):
    hf_id = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    _, preprocess = create_model_from_pretrained(hf_id)
    tokenizer = get_tokenizer(hf_id)
    base_model = AutoModel.from_pretrained(biomedclip_dir, trust_remote_code=True)

    model = LocalAlignedBiomedCLIP(base_model)
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    local_weights = {k: v for k, v in state_dict.items() if k.startswith("local_")}
    model.load_state_dict(local_weights, strict=False)
    model.to(device).eval()
    return model, preprocess, tokenizer


class FinetunedGlobalEncoder:
    def __init__(self, model: LocalAlignedBiomedCLIP, preprocess, tokenizer, device):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    @torch.no_grad()
    def encode_image(self, pil_img: Image.Image) -> torch.Tensor:
        x = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        out = self.model.clip_model.vision_model(pixel_values=x, output_hidden_states=True)
        feat = out[0] if isinstance(out, tuple) else out.last_hidden_state
        proj = self.model.clip_model.visual_projection(feat[:, 0, :])
        return F.normalize(proj, dim=-1)

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text]).to(self.device)
        if isinstance(tokens, dict):
            out = self.model.clip_model.text_model(**tokens, output_hidden_states=True)
        else:
            out = self.model.clip_model.text_model(input_ids=tokens, output_hidden_states=True)
        feat = out[0] if isinstance(out, tuple) else out.last_hidden_state
        proj = self.model.clip_model.text_projection(feat[:, 0, :])
        return F.normalize(proj, dim=-1)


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
        raise ValueError(f"Only {len(candidates)} matched pairs found (need >= {args.num_samples}).")

    random.seed(args.seed)
    selected = random.sample(candidates, args.num_samples)

    pt_path = resolve_checkpoint_path(args.checkpoint, args.checkpoint_dir)
    model, preprocess, tokenizer = load_finetuned_model(args.biomedclip_dir, pt_path, device)
    encoder = FinetunedGlobalEncoder(model, preprocess, tokenizer, device)

    image_labels, text_labels = [], []
    img_embeds, txt_embeds = [], []
    for path in selected:
        text = text_mapping[path.name]
        img = Image.open(path).convert("RGB")
        img_embeds.append(encoder.encode_image(img))
        txt_embeds.append(encoder.encode_text(text))
        image_labels.append(path.stem[:20])
        text_labels.append((text[:35] + "…") if len(text) > 35 else text)

    sim = (torch.cat(img_embeds, dim=0) @ torch.cat(txt_embeds, dim=0).T).cpu().numpy()
    n = args.num_samples

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.patch.set_facecolor("#0a0f1e")
    ax.set_facecolor("#0a0f1e")
    im = ax.imshow(sim, vmin=0.28, vmax=0.5, cmap="viridis", aspect="auto")

    for i in range(n):
        for j in range(n):
            val = sim[i, j]
            color = "white" if val < 0.55 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color=color, fontweight="bold")

    ax.tick_params(colors="#3a7fa8")
    ax.set_xticks(range(n))
    ax.set_xticklabels(text_labels, rotation=40, ha="right", fontsize=8, color="#c8dff0")
    ax.set_yticks(range(n))
    ax.set_yticklabels(image_labels, fontsize=8, color="#c8dff0")
    ax.set_xlabel("Text Prompts", color="#7ca4cc", fontsize=10, labelpad=8)
    ax.set_ylabel("Images", color="#7ca4cc", fontsize=10, labelpad=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5a")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Cosine Similarity", color="#7ca4cc", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#3a7fa8", labelcolor="#c8dff0")
    ax.set_title(
        f"PLA Fine-tuned BioMedCLIP — Image × Text Cosine Similarity ({n} pairs)",
        color="#e8f4ff",
        fontsize=12,
        pad=14,
        fontweight="bold",
    )
    plt.tight_layout()

    out_dir = Path(args.save_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "finetuned_similarity_matrix.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved similarity matrix to {out_path}")


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit PLA checkpoint file (.pt)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory containing epoch_*.pt files")
    parser.add_argument(
        "--biomedclip-dir",
        type=str,
        default=str(PROJECT_ROOT / "saliency_maps/model"),
        help="Local Hugging Face BioMedCLIP model directory",
    )
    parser.add_argument("--save-folder", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint and not args.checkpoint_dir:
        parser.error("Either --checkpoint or --checkpoint-dir is required")
    return args


if __name__ == "__main__":
    run(get_parser())
