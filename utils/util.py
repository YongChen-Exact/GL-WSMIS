import logging
import math
import os
import time


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def mkdirs(paths):
    if isinstance(paths, str):
        mkdir(paths)
    else:
        for path in paths:
            mkdir(path)


def get_timestamp():
    timestamp_time = time.strftime("%H%M%S")
    timestamp_date = time.strftime("%Y%m%d")
    return timestamp_date + "-" + timestamp_time


def setup_logger(logger_name, root, phase, level=logging.INFO, screen=False, tofile=False):
    lg = logging.getLogger(logger_name)
    formatter = logging.Formatter("%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s", datefmt="%y-%m-%d %H:%M:%S")
    lg.setLevel(level)
    if tofile:
        log_file = os.path.join(root, phase + "_{}.log".format(get_timestamp()))
        fh = logging.FileHandler(log_file, mode="w")
        fh.setFormatter(formatter)
        lg.addHandler(fh)
    if screen:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        lg.addHandler(sh)

    return lg


def adjust_learning_rate(optimizer, epoch, total_epoch, base_lr, min_lr, warmup_ite):
    """Decay the learning rate with half-cycle cosine after warmup (supports single optimizer or list)."""
    if epoch < warmup_ite:
        lr = base_lr * epoch / warmup_ite
    else:
        lr = min_lr + (base_lr - min_lr) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - warmup_ite) / (total_epoch - warmup_ite))
        )

    if isinstance(optimizer, list):
        for opt in optimizer:
            for param_group in opt.param_groups:
                param_group["lr"] = lr
    else:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
    return lr
