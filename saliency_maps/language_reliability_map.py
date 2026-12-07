"""Compute spatial language reliability maps from a PLA-aligned BioMedCLIP model."""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

SALIENCY_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SALIENCY_DIR.parent
for _path in (str(PROJECT_ROOT), str(SALIENCY_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


class LocalProjectionHead(nn.Module):
    def __init__(self, in_dim=768, out_dim=512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim, bias=False),
            nn.GELU(),
            nn.Linear(out_dim, out_dim, bias=False),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.proj(x))


class LocalAlignedBiomedCLIP(nn.Module):
    """BioMedCLIP wrapper equipped with PLA local visual and text projection heads."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
        # Attribute names match PLA training checkpoint keys (`local_visual_proj.*`, `local_text_proj.*`).
        self.local_visual_proj = LocalProjectionHead(768, 512)
        self.local_text_proj = LocalProjectionHead(768, 512)
        self.local_norm = nn.LayerNorm(512)

    def forward(self, images, input_ids, attention_mask=None):
        vision_outputs = self.clip_model.vision_model(
            pixel_values=images,
            output_hidden_states=True,
        )
        vision_features = (
            vision_outputs[0]
            if isinstance(vision_outputs, tuple)
            else vision_outputs.last_hidden_state
        )

        text_outputs = self.clip_model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        text_features = (
            text_outputs[0]
            if isinstance(text_outputs, tuple)
            else text_outputs.last_hidden_state
        )

        global_vision = F.normalize(
            self.clip_model.visual_projection(vision_features[:, 0, :]),
            dim=-1,
        )
        global_text = F.normalize(
            self.clip_model.text_projection(text_features[:, 0, :]),
            dim=-1,
        )

        logit_scale = self.clip_model.logit_scale.exp()
        image_logits = logit_scale * global_vision @ global_text.t()
        return image_logits, image_logits.t()


class LanguageReliabilityMap:
    """Extract patch-level visual features and text embeddings to compute language reliability maps."""

    def __init__(self, model: LocalAlignedBiomedCLIP):
        self.model = model
        self.image_features = None
        self.text_features = None

    def get_image_feature(self, images, target_layer=None):
        """Extract spatial patch features [B, 768, H, W] from the last vision transformer layer."""
        if target_layer is None:
            target_layer = self.model.clip_model.vision_model.encoder.layers[-1].layer_norm2

        self.image_features = None

        def hook_fn(module, input, output):
            self.image_features = output.detach()

        handle = target_layer.register_forward_hook(hook_fn)
        with torch.no_grad():
            _ = self.model.clip_model.vision_model(pixel_values=images)
        handle.remove()

        if self.image_features is None:
            raise RuntimeError("Failed to capture vision patch features")

        x = self.image_features
        if x.shape[1] == 197:  # ViT-B/16: 1 CLS + 196 patches
            x = x[:, 1:, :]
            h = w = 14
        else:
            h = w = int(x.shape[1] ** 0.5)

        return x.permute(0, 2, 1).reshape(-1, x.shape[2], h, w)

    def get_text_feature(self, texts):
        """Extract text representation [B, 768] from the last text encoder layer."""
        self.text_features = None

        def hook_fn(module, input, output):
            if hasattr(output, "last_hidden_state"):
                self.text_features = output.last_hidden_state[:, 0, :].detach()
            elif isinstance(output, tuple) and len(output) > 0:
                self.text_features = output[0][:, 0, :].detach()
            else:
                raise ValueError(f"Cannot extract text features from {type(output)}")

        target_layer = self.model.clip_model.text_model.encoder.layers[-1]
        handle = target_layer.register_forward_hook(hook_fn)
        with torch.no_grad():
            _ = self.model.clip_model.text_model(texts)
        handle.remove()

        if self.text_features is None:
            raise RuntimeError("Failed to capture text features")
        return self.text_features

    def compute_reliability_map(self, images, texts, temperature=0.01):
        """Compute spatial cosine-similarity reliability map [B, H, W] in the PLA local projection space."""
        visual_feat_768 = self.get_image_feature(images)  # [B, 768, 14, 14]
        b, c, h, w = visual_feat_768.shape
        visual_feat_flat = visual_feat_768.permute(0, 2, 3, 1).reshape(b, -1, c)

        local_visual_512 = self.model.local_visual_proj(visual_feat_flat)
        local_visual_512 = local_visual_512.permute(0, 2, 1).reshape(b, -1, h, w)

        text_feat_768 = self.get_text_feature(texts)
        local_text_512 = self.model.local_text_proj(text_feat_768)

        local_visual_norm = F.normalize(local_visual_512, dim=1, p=2)
        local_text_norm = F.normalize(local_text_512, dim=1, p=2)

        score_map = torch.sum(local_visual_norm * local_text_norm[:, :, None, None], dim=1)
        return torch.sigmoid(score_map / temperature)


def verify_language_reliability_map(model_dir, checkpoint_path):
    from transformers import AutoModel
    from open_clip import get_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    biomedclip_model = AutoModel.from_pretrained(model_dir, trust_remote_code=True).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"]

    local_weights = {key: value for key, value in state_dict.items() if key.startswith("local_")}
    aligned_model = LocalAlignedBiomedCLIP(biomedclip_model)
    aligned_model.load_state_dict(local_weights, strict=False)
    aligned_model = aligned_model.to(device).eval()

    reliability_estimator = LanguageReliabilityMap(aligned_model)

    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    texts = tokenizer(
        ["endoscopic image of a colorectal polyp", "ultrasound image of a breast lesion"],
        context_length=256,
    ).to(device)

    with torch.no_grad():
        reliability_map = reliability_estimator.compute_reliability_map(images, texts)

    print(f"  Reliability map shape: {reliability_map.shape}")
    print(f"  Reliability range: [{reliability_map.min().item():.4f}, {reliability_map.max().item():.4f}]")
    return reliability_estimator, reliability_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", help="Local Hugging Face BioMedCLIP directory")
    parser.add_argument("checkpoint_path", help="PLA fine-tuned BioMedCLIP checkpoint (.pt)")
    cli_args = parser.parse_args()
    verify_language_reliability_map(cli_args.model_dir, cli_args.checkpoint_path)
