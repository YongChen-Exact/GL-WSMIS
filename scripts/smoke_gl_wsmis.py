"""Exercise PLA, mask fusion, dual-model training and standalone checkpoint evaluation on CPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "biomedclip_finetuning/open_clip/src/open_clip"))
from prototype_guided_local_alignment import PrototypeGuidedLocalAlignmentLoss


def check_alignment():
    torch.manual_seed(0)
    objective = PrototypeGuidedLocalAlignmentLoss(feature_dim=16, num_clusters=3)
    optimizer = torch.optim.SGD(objective.parameters(), lr=0.01)
    original = objective.g.weight.detach().clone()
    img_tokens = torch.randn(2, 16, 16)
    txt_tokens = torch.randn(2, 5, 16)
    loss = objective(img_tokens, txt_tokens)
    loss.backward()
    optimizer.step()
    img_protos, txt_protos, _ = objective.extract_aligned_prototypes(img_tokens, txt_tokens, deterministic=True)
    assert img_protos.shape == (2, 3, 16) and txt_protos.shape == (2, 3, 16)
    assert torch.isfinite(loss) and not torch.equal(original, objective.g.weight)
    print(f"PLA loss {loss.item():.6f}", flush=True)


def create_samples(root):
    rng = np.random.default_rng(1234)
    folders = ["images", "masks", "gaze/high_confidence", "gaze/broad", "cam"]
    for folder in folders:
        (root / folder).mkdir(parents=True)
    y, x = np.ogrid[:32, :32]
    for split in ("train", "test"):
        subjects = [f"{split}_{i}" for i in range(2)]
        (root / f"{split}.txt").write_text("\n".join(subjects) + "\n")
        for subject in subjects:
            distance = (x - rng.integers(12, 20))**2 + (y - rng.integers(12, 20))**2
            image = rng.integers(0, 100, (32, 32, 3), dtype=np.uint8)
            image[distance < 64] += 110
            Image.fromarray(image).save(root / "images" / (subject + ".jpg"))
            if split == "test":
                Image.fromarray(np.uint8(distance < 64) * 255).save(root / "masks" / (subject + ".jpg"))
            else:
                fields = {"gaze/high_confidence": (distance < 25) * 255,
                          "gaze/broad": np.maximum(0, 175 - distance),
                          "cam": (distance < 81) * 220}
                for folder, field in fields.items():
                    Image.fromarray(field.astype(np.uint8)).save(root / folder / (subject + ".png"))


def run(script, *args):
    command = [sys.executable, "-B", str(PROJECT / script), *map(str, args)]
    subprocess.run(command, cwd=PROJECT, check=True, env={**os.environ, "OMP_NUM_THREADS": "2"})


def smoke(parent):
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="gl-wsmis-", dir=parent)).resolve()
    print(f"Smoke test files: {root}", flush=True)
    check_alignment()
    create_samples(root)
    run("saliency_maps/gaze_language_fusion.py", root / "gaze/broad", root / "cam", root / "gaze/fused_expansion")
    common = ["--method", "gl_wsmis", "--root", root, "--data", "kvasir",
              "--device", "cpu", "--spatial_size", 32, "--num_worker", 0, "--opt", "sgd"]
    run("run.py", *common, "--exp_path", root / "training", "--batch_size", 2, "--max_ite", 1,
        "--lr", 0.001, "--val_step", 1, "--log_step", 1, "--save_pred")
    checkpoint, = (root / "training").rglob("model_latest.pth")
    saved = torch.load(checkpoint, map_location="cpu")
    assert saved["iteration"] == 1 and len(saved["model_state_dicts"]) == 2
    for state in saved["opt_state_dicts"]:
        assert any(torch.count_nonzero(p["momentum_buffer"]) for p in state["state"].values())
    run("run.py", *common, "--exp_path", root / "evaluation", "--test", "--ckpt_path", checkpoint, "--save_pred")
    for subject in ("test_0", "test_1"):
        for branch in ("", "anchoring", "expansion"):
            expected, = (root / "training").rglob(f"pred_ite1/{branch + '/' if branch else ''}{subject}.npy")
            actual, = (root / "evaluation").rglob(f"predictions/{branch + '/' if branch else ''}{subject}.npy")
            prediction = np.load(actual)
            assert prediction.shape == (32, 32) and np.isfinite(prediction).all()
            np.testing.assert_array_equal(prediction, np.load(expected))
    run("test_metric.py", *common, "--ckpt_path", checkpoint)
    run("scripts/export_predictions.py", "--data", "kvasir", "--root", root, "--spatial_size", 32,
        "--num_worker", 0, "--device", "cpu", "--ckpt_path", checkpoint, "--save_root", root / "exported_png")
    run("scripts/evaluate_mask_dice.py", "--reference-dir", root / "masks", "--reference-suffix", ".jpg",
        "--prediction-dir", root / "exported_png/ensemble")
    print(f"PASS. Both branches and ensemble predictions match after reload. Checkpoint: {checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    smoke(parser.parse_args().output)
