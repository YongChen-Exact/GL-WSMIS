from .base import BaseTrainer
from .seg import SegTrainer
from .gaze_sup import GazeSupTrainer
from .evidential_consistency_calibration import EvidentialConsistencyTrainer

trainer_dict = {
    "full_sup": SegTrainer,
    "gaze_sup": GazeSupTrainer,
    "gl_wsmis": EvidentialConsistencyTrainer,
}


def get_trainer_class(args):
    return trainer_dict[args.method]
