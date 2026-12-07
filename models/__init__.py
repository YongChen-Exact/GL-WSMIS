import torch

from .unet import *
from .multi_level import MultiLevelModel



def get_model_opt(args):
    if args.model != "unet":
        raise ValueError(f"Unsupported model: {args.model}")
    if args.method == "full_sup":
        models = [UNet(in_channels=args.in_channels, out_channels=1, feat_dim=args.feat_dim)]
    else:
        models = [
            AnchoringUNet(in_channels=args.in_channels, out_channels=2, feat_dim=args.feat_dim),
            ExpansionUNet(in_channels=args.in_channels, out_channels=2, feat_dim=args.feat_dim),
        ]

    def make_opt(m):
        if m is None:
            return None
        if args.opt == "adam":
            return torch.optim.Adam(
                m.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
        elif args.opt == "sgd":
            return torch.optim.SGD(
                m.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
                momentum=0.9,
                nesterov=True,
            )
        else:
            raise NotImplementedError(f"Optimizer {args.opt} not implemented")

    optimizers = [make_opt(model) for model in models]
    if args.method == "full_sup":
        return models[0], optimizers[0]
    return models, optimizers
