import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.nets import BasicUNet


class EncoderProjectionBlock(nn.Module):
    """1x1 projection block retained for multi-scale encoder alignment and checkpoint compatibility."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.proj(x)


class UNet(nn.Module):
    """Standard U-Net backbone used for fully supervised baseline training."""

    def __init__(self, in_channels=3, out_channels=1, feat_dim=128):
        super().__init__()
        self.feat_dim = feat_dim

        self.encoder = BasicUNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=feat_dim,
            features=(64, 128, 256, 512, 1024, 128),
            norm=("group", {"num_groups": 4}),
        )

        self.head = nn.Sequential(
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
        )

        self.classifier = nn.Conv2d(in_channels=feat_dim, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        feat = self.encoder(x)
        logits = self.classifier(feat)
        return {"logits": logits, "feature": feat}


class AnchoringUNet(nn.Module):
    """Anchoring branch supervised by high-confidence gaze masks."""

    def __init__(self, in_channels=3, out_channels=1, feat_dim=128):
        super().__init__()
        self.feat_dim = feat_dim

        self.encoder = BasicUNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=feat_dim,
            features=(32, 64, 128, 256, 512, 32),
            norm=("group", {"num_groups": 4}),
        )

        # Retained submodule names preserve exact state_dict compatibility with saved checkpoints and baseline trainers.
        self.distill_proj_x1 = EncoderProjectionBlock(64, 64)
        self.distill_proj_x2 = EncoderProjectionBlock(128, 128)
        self.distill_proj_x3 = EncoderProjectionBlock(256, 256)
        self.distill_proj_x4 = EncoderProjectionBlock(512, 512)

        self.student_adapter_x1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x4 = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
        )

        self.classifier = nn.Conv2d(in_channels=feat_dim, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        x0 = self.encoder.conv_0(x)
        x1 = self.encoder.down_1(x0)
        x2 = self.encoder.down_2(x1)
        x3 = self.encoder.down_3(x2)
        x4 = self.encoder.down_4(x3)

        aligned_x1 = self.student_adapter_x1(self.distill_proj_x1(x1))
        aligned_x2 = self.student_adapter_x2(self.distill_proj_x2(x2))
        aligned_x3 = self.student_adapter_x3(self.distill_proj_x3(x3))
        aligned_x4 = self.student_adapter_x4(self.distill_proj_x4(x4))

        u4 = self.encoder.upcat_4(x4, x3)
        u3 = self.encoder.upcat_3(u4, x2)
        u2 = self.encoder.upcat_2(u3, x1)
        u1 = self.encoder.upcat_1(u2, x0)

        feat = self.encoder.final_conv(u1)
        head_out = self.head(feat)
        logits = self.classifier(head_out)

        return {
            "logits": logits,
            "feature": feat,
            "encoder_features": {
                "x1": aligned_x1,
                "x2": aligned_x2,
                "x3": aligned_x3,
                "x4": aligned_x4,
            },
        }


class ExpansionUNet(nn.Module):
    """Expansion branch supervised by gaze-language fused masks with Dirichlet evidential uncertainty."""

    def __init__(self, in_channels=3, out_channels=1, feat_dim=128):
        super().__init__()
        self.feat_dim = feat_dim

        self.encoder = BasicUNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=feat_dim,
            features=(32, 64, 128, 256, 512, 32),
            norm=("group", {"num_groups": 4}),
        )

        self.distill_proj_x1 = EncoderProjectionBlock(64, 64)
        self.distill_proj_x2 = EncoderProjectionBlock(128, 128)
        self.distill_proj_x3 = EncoderProjectionBlock(256, 256)
        self.distill_proj_x4 = EncoderProjectionBlock(512, 512)

        self.student_adapter_x1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.student_adapter_x4 = nn.Sequential(
            nn.Conv2d(512, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(in_channels=feat_dim, out_channels=feat_dim, kernel_size=1),
        )

        self.classifier = nn.Conv2d(in_channels=feat_dim, out_channels=out_channels, kernel_size=1)
        self.evidence_head = nn.Conv2d(in_channels=feat_dim, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        x0 = self.encoder.conv_0(x)
        x1 = self.encoder.down_1(x0)
        x2 = self.encoder.down_2(x1)
        x3 = self.encoder.down_3(x2)
        x4 = self.encoder.down_4(x3)

        aligned_x1 = self.student_adapter_x1(self.distill_proj_x1(x1))
        aligned_x2 = self.student_adapter_x2(self.distill_proj_x2(x2))
        aligned_x3 = self.student_adapter_x3(self.distill_proj_x3(x3))
        aligned_x4 = self.student_adapter_x4(self.distill_proj_x4(x4))

        u4 = self.encoder.upcat_4(x4, x3)
        u3 = self.encoder.upcat_3(u4, x2)
        u2 = self.encoder.upcat_2(u3, x1)
        u1 = self.encoder.upcat_1(u2, x0)

        feat = self.encoder.final_conv(u1)
        head_out = self.head(feat)
        logits = self.classifier(head_out)

        # Dirichlet evidential modeling: evidence e >= 0, alpha = e + 1, total strength S = sum(alpha), uncertainty u = K / S.
        evidence = F.softplus(self.evidence_head(head_out))
        alpha = evidence + 1
        strength = torch.sum(alpha, dim=1, keepdim=True)
        uncertainty = out_channels_count(alpha) / strength

        return {
            "logits": logits,
            "feature": feat,
            "alpha": alpha,
            "uncertainty": uncertainty,
            "encoder_features": {
                "x1": aligned_x1,
                "x2": aligned_x2,
                "x3": aligned_x3,
                "x4": aligned_x4,
            },
        }


def out_channels_count(alpha: torch.Tensor) -> int:
    return alpha.shape[1]
