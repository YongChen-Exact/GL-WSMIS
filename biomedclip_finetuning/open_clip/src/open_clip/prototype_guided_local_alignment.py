import torch
from torch import nn
from torch.nn import functional as F


class PrototypeGuidedLocalAlignmentLoss(nn.Module):
    def __init__(self, feature_dim=512, num_clusters=32, alpha=0.1,
                 tau_proto=0.1, tau_gumbel=1.0, tau_contrast=0.07,
                 lambda_spatial=0.005):
        super(PrototypeGuidedLocalAlignmentLoss, self).__init__()
        self.K = num_clusters
        self.alpha = alpha
        self.tau_proto = tau_proto
        self.tau_gumbel = tau_gumbel
        self.tau_contrast = tau_contrast
        self.lambda_spatial = lambda_spatial

        # Learnable prototype query vectors
        self.cluster_queries = nn.Parameter(torch.empty(1, num_clusters, feature_dim))
        nn.init.xavier_uniform_(self.cluster_queries)

        # Cross-modal linear projection head g
        self.g = nn.Linear(feature_dim, feature_dim)

        # Finite-difference convolution kernel for spatial total-variation regularization
        self.register_buffer(
            'tv_kernel',
            torch.tensor([[-1, 0, 1]], dtype=torch.float32).view(1, 1, 1, 3)
        )

    def get_prototypes_and_assignment(self, local_image_features):
        """Aggregate visual patch features into K regional prototypes via query-based soft assignment."""
        B, HW, D = local_image_features.shape
        queries = self.cluster_queries.expand(B, -1, -1)
        queries_norm = F.normalize(queries, dim=-1)
        I_l_norm = F.normalize(local_image_features, dim=-1)
        attn_logits = torch.matmul(
            queries_norm, I_l_norm.transpose(-1, -2)
        )  # [B, K, HW]
        attn_weights = F.softmax(
            attn_logits / self.tau_proto, dim=-1
        )  # [B, K, HW]
        prototypes = torch.matmul(attn_weights, local_image_features)  # [B, K, D]
        return prototypes, attn_weights, attn_logits

    def calculate_tv_loss(self, spatial_map, H, W):
        B, K, HW = spatial_map.shape
        v_map = spatial_map.reshape(B * K, 1, H, W)
        grad_h = F.conv2d(v_map, self.tv_kernel, padding=(0, 1))
        grad_v = F.conv2d(v_map, self.tv_kernel.transpose(-1, -2), padding=(1, 0))
        return torch.mean(torch.abs(grad_h)) + torch.mean(torch.abs(grad_v))



    def extract_aligned_prototypes(self, local_image_features, token_features, deterministic=False):
        """Return image prototypes, prototype-aligned text features, and spatial assignment logits."""
        # ============================================================
        # Step 1: Query-based soft clustering to extract regional visual prototypes
        # ============================================================
        prototypes, _, attn_logits = self.get_prototypes_and_assignment(local_image_features)

        # ============================================================
        # Step 2: Token-level diagnostic saliency estimation to suppress non-diagnostic word noise
        # ============================================================
        I_proj = self.g(prototypes)
        R_norm = F.normalize(token_features, dim=-1)
        I_norm = F.normalize(I_proj, dim=-1)
        token_prototype_similarity = torch.matmul(R_norm, I_norm.transpose(-1, -2))  # [B, L, K]

        mean_s = token_prototype_similarity.mean(dim=-1)  # [B, L]
        std_s = token_prototype_similarity.std(dim=-1)  # [B, L]
        token_saliency = torch.sigmoid(mean_s + self.alpha * std_s)  # [B, L]

        # ============================================================
        # Step 3: Saliency-gated Gumbel-Softmax prototype-to-token alignment
        # ============================================================
        prototype_token_similarity = torch.matmul(I_norm, R_norm.transpose(-1, -2))  # [B, K, L]
        selection_logits = prototype_token_similarity * token_saliency.unsqueeze(1)  # [B, K, L]

        if deterministic:
            token_weights = F.softmax(selection_logits / self.tau_gumbel, dim=-1)
        else:
            token_weights = F.gumbel_softmax(
                selection_logits,
                tau=self.tau_gumbel,
                hard=False,
                dim=-1,
            )  # [B, K, L]

        prototype_text_features = torch.bmm(token_weights, token_features)  # [B, K, D]
        return prototypes, prototype_text_features, attn_logits

    def forward(self, local_image_features, token_features):
        """
        Args:
            local_image_features: [B, HW, D] local visual patch features.
            token_features: [B, L, D] local word-level text features.
        """
        B, HW, D = local_image_features.shape
        H = W = int(HW ** 0.5)

        # Execute Steps 1-3 to obtain regional visual prototypes and aligned text representations
        prototypes, prototype_text_features, attn_logits = self.extract_aligned_prototypes(
            local_image_features,
            token_features,
            deterministic=False,
        )

        # ============================================================
        # Step 4: Spatial total-variation regularization and symmetric prototype contrastive loss
        # ============================================================
        l_spatial = self.calculate_tv_loss(attn_logits, H, W)

        I_proto_flat = F.normalize(prototypes.reshape(B * self.K, D), dim=-1)
        R_proto_flat = F.normalize(prototype_text_features.reshape(B * self.K, D), dim=-1)

        logits = torch.matmul(I_proto_flat, R_proto_flat.t()) / self.tau_contrast
        labels = torch.arange(B * self.K, device=local_image_features.device)

        # Mask out intra-sample non-matching prototype pairs to prevent false-negative interference
        block = torch.ones(self.K, self.K, dtype=logits.dtype, device=local_image_features.device)
        block.fill_diagonal_(0.0)
        mask = torch.block_diag(*([block] * B))
        logits = logits + mask * (torch.finfo(logits.dtype).min / 2)

        l_local = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

        return l_local + self.lambda_spatial * l_spatial

    def anneal_gumbel_temperature(self, new_tau):
        self.tau_gumbel = max(0.1, new_tau)
