import numpy as np
from saliency_maps.pytorch_grad_cam.gscore_cam import GScoreCAM
from saliency_maps.pytorch_grad_cam.utils.svd_on_activations import get_2d_projection


class LanguageConditionedGScoreCAM(GScoreCAM):
    """Modulate GScoreCAM activations with the PLA spatial language reliability map."""

    def __init__(self, model, target_layers, reliability_map_extractor=None, feature_extractor=None, **kwargs):
        super().__init__(model, target_layers, **kwargs)
        self.reliability_map_extractor = (
            reliability_map_extractor if reliability_map_extractor is not None else feature_extractor
        )

    def compute_reliability_map(self, input_tensor, text_tensor):
        if self.reliability_map_extractor is not None:
            return self.reliability_map_extractor.compute_reliability_map(input_tensor, text_tensor)
        return None

    def get_cam_image(self, input_tensor, target_layer, targets, activations, grads, eigen_smooth=False):
        self.weights = self.get_cam_weights(input_tensor, target_layer, targets, activations, grads)

        weight_dim = self.dim_mapper(activations.shape, self.weights.shape)
        weighted_activations = np.einsum(
            f"{weight_dim},ncwh->ncwh",
            self.weights.astype(np.float32),
            activations.astype(np.float32),
        )
        if eigen_smooth:
            cam = get_2d_projection(weighted_activations)
        else:
            cam = weighted_activations.sum(axis=1)

        if self.reliability_map_extractor is not None:
            reliability_map = self.compute_reliability_map(input_tensor[0], input_tensor[1])
            if reliability_map is not None:
                reliability_np = reliability_map.detach().squeeze(1).cpu().numpy()
                cam = cam * reliability_np
        return cam


FusedGScoreCAM = LanguageConditionedGScoreCAM

