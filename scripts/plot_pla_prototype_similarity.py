"""Plot the (N*K)x(N*K) PLA prototype-to-text local cosine similarity matrix."""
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
import numpy as np
from open_clip import create_model_from_pretrained, get_tokenizer
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENCLIP_SRC = PROJECT_ROOT / "biomedclip_finetuning/open_clip/src"
for _path in (str(PROJECT_ROOT), str(OPENCLIP_SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from open_clip.prototype_guided_local_alignment import PrototypeGuidedLocalAlignmentLoss
from saliency_maps.language_reliability_map import LocalAlignedBiomedCLIP


class LocalFeatureExtractor:
    """Extract PLA local patch tokens [1, HW, 512] and word-level text tokens [1, L, 512]."""

    def __init__(self, model: LocalAlignedBiomedCLIP, preprocess, tokenizer, device):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    @torch.no_grad()
    def extract(self, pil_img: Image.Image, text: str):
        x = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        vis_out = self.model.clip_model.vision_model(pixel_values=x, output_hidden_states=True)
        vis_feat = vis_out[0] if isinstance(vis_out, tuple) else vis_out.last_hidden_state
        patch_tokens = vis_feat[:, 1:, :]
        local_image_features = self.model.local_visual_proj(patch_tokens)

        tokens = self.tokenizer([text]).to(self.device)
        if isinstance(tokens, dict):
            txt_out = self.model.clip_model.text_model(**tokens, output_hidden_states=True)
        else:
            txt_out = self.model.clip_model.text_model(input_ids=tokens, output_hidden_states=True)
        txt_feat = txt_out[0] if isinstance(txt_out, tuple) else txt_out.last_hidden_state
        word_tokens = txt_feat[:, 1:, :]
        token_features = self.model.local_text_proj(word_tokens)
        return local_image_features, token_features


def resolve_checkpoint_path(checkpoint_path: str, checkpoint_dir: str) -> str:
    if checkpoint_path:
        return checkpoint_path
    pts = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pt"))
    if not pts:
        raise FileNotFoundError(f"No epoch_*.pt found in {checkpoint_dir}")
    pts.sort(key=lambda p: int(Path(p).stem.split("_")[1]))
    return pts[-1]


def load_pla_components(biomedclip_dir: str, pt_path: str, num_clusters: int, device: torch.device):
    hf_id = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    _, preprocess = create_model_from_pretrained(hf_id)
    tokenizer = get_tokenizer(hf_id)
    base_model = AutoModel.from_pretrained(biomedclip_dir, trust_remote_code=True)
    model = LocalAlignedBiomedCLIP(base_model)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    local_weights = {k: v for k, v in state_dict.items() if k.startswith("local_")}
    model.load_state_dict(local_weights, strict=False)
    model.to(device).eval()

    pla_state = ckpt.get("pla_loss") or ckpt.get("local_loss")
    if pla_state is None:
        raise KeyError(f"Checkpoint {pt_path} does not contain 'pla_loss' or 'local_loss' weights")

    inferred_clusters = pla_state["cluster_queries"].shape[1] if "cluster_queries" in pla_state else num_clusters
    pla_module = PrototypeGuidedLocalAlignmentLoss(feature_dim=512, num_clusters=inferred_clusters)
    pla_module.load_state_dict(pla_state, strict=False)
    pla_module.to(device).eval()
    return model, preprocess, tokenizer, pla_module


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

    pt_path = resolve_checkpoint_path(args.checkpoint, args.checkpoint_dir)
    model, preprocess, tokenizer, pla_module = load_pla_components(
        args.biomedclip_dir, pt_path, args.num_clusters, device
    )
    extractor = LocalFeatureExtractor(model, preprocess, tokenizer, device)

    k = pla_module.K
    n = args.num_samples
    nk = n * k

    all_image_protos = []
    all_text_protos = []
    with torch.no_grad():
        for path in selected:
            text = text_mapping[path.name]
            img = Image.open(path).convert("RGB")
            local_img, local_txt = extractor.extract(img, text)
            img_protos, txt_protos, _ = pla_module.extract_aligned_prototypes(
                local_img, local_txt, deterministic=True
            )
            all_image_protos.append(F.normalize(img_protos.reshape(k, -1), dim=-1).cpu())
            all_text_protos.append(F.normalize(txt_protos.reshape(k, -1), dim=-1).cpu())

    full_sim = torch.matmul(torch.cat(all_image_protos, dim=0), torch.cat(all_text_protos, dim=0).t()).numpy()

    figsize = nk * 0.30 + 3.5
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    fig.patch.set_facecolor("#0a0f1e")
    ax.set_facecolor("#0a0f1e")

    vmin, vmax = full_sim.min() - 0.02, full_sim.max() + 0.02
    im = ax.imshow(full_sim, vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal")

    for s in range(1, n):
        pos = s * k - 0.5
        ax.axhline(pos, color="#5599cc", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.axvline(pos, color="#5599cc", linewidth=0.8, linestyle="--", alpha=0.7)

    block_centers = [i * k + k / 2 - 0.5 for i in range(n)]
    sample_labels = [f"S{i}" for i in range(n)]
    ax.set_xticks(block_centers)
    ax.set_xticklabels(sample_labels, fontsize=8, color="#c8dff0")
    ax.set_yticks(block_centers)
    ax.set_yticklabels(sample_labels, fontsize=8, color="#c8dff0")

    ax.set_xticks([idx - 0.5 for idx in range(1, nk)], minor=True)
    ax.set_yticks([idx - 0.5 for idx in range(1, nk)], minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="#1e3a5a", linewidth=0.3, alpha=0.5)

    ax.set_xlabel(f"Text Sample × Prototype (K={k})", color="#7ca4cc", fontsize=9, labelpad=8)
    ax.set_ylabel(f"Image Sample × Prototype (K={k})", color="#7ca4cc", fontsize=9, labelpad=8)
    ax.tick_params(which="major", colors="#3a7fa8", length=4)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5a")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Cosine Similarity", color="#7ca4cc", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#3a7fa8", labelcolor="#c8dff0")
    ax.set_title(
        f"PLA Prototype-Guided Local Similarity (N={n} × K={k})",
        color="#e8f4ff",
        fontsize=10,
        pad=14,
        fontweight="bold",
    )
    plt.tight_layout()

    out_dir = Path(args.save_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pla_prototype_similarity_matrix.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PLA prototype similarity matrix to {out_path}")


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
    parser.add_argument("--num-clusters", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint and not args.checkpoint_dir:
        parser.error("Either --checkpoint or --checkpoint-dir is required")
    return args


if __name__ == "__main__":
    run(get_parser())
