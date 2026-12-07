# GL-WSMIS: Gaze–Language-Supervised Medical Image Segmentation via Prototype-Guided Local Alignment and Evidential Consistency Calibration

<div align="center">

[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch 1.13+](https://img.shields.io/badge/PyTorch-1.13+-ee4c2c?logo=pytorch)](https://pytorch.org/)

</div>

> **Gaze–Language-Supervised Medical Image Segmentation via Prototype-Guided Local Alignment and Evidential Consistency Calibration**  
> Yong Chen, Qingbo Kang, Lina Liu, Yajun Mu, Yiyue Li, Ting Wen, Yuxi Cheng, He Lyu, Huan Song, Xuesong Lu*, and Kang Li*

---

## Overview

GL-WSMIS is a two-stage gaze–language-supervised medical image segmentation framework that jointly exploits radiologists' gaze-derived spatial cues and language-derived semantic cues as explicit supervisory signals during training — **requiring only raw images during inference without dense pixel-wise annotations**.

- **Prototype-Guided Local Alignment (PLA):** Clusters local visual features into representative visual prototypes and uses each prototype to guide soft aggregation of target-relevant textual tokens into a prototype-specific textual representation, bridging the image–text modality gap via joint local and global contrastive learning.
- **Multimodal Supervision from Gaze and Language:** Refines VLM-derived class activation maps (CAMs) using local–global image–text relevance maps and fuses them with continuous gaze intensities within broad-coverage gaze masks to supervise the **expansion model**, while conservative high-confidence gaze masks supervise the **anchoring model**.
- **Evidential Consistency Calibration (ECC):** Estimates pixel-wise Dirichlet evidential uncertainty on the expansion model (supervised by anchoring predictions) to downweight unreliable expansion-to-anchoring supervision during bidirectional consistency learning across confident and intermediate-confidence regions. At inference, only the expansion model is used to segment input images.

<div align="center">
<img src="images/methods.png" width="900"/>
<br>
<em>Overview of GL-WSMIS. Stage 1 aligns visual prototypes with prototype-specific textual representations via PLA. Stage 2 refines VLM-derived CAMs with image–text relevance maps, fuses them with gaze intensities within broad-coverage masks to supervise the expansion model alongside high-confidence gaze masks for the anchoring model, and regulates bidirectional consistency learning via ECC.</em>
</div>

---

## Installation

```bash
git clone https://github.com/YongChen-Exact/GL-WSMIS.git
cd GL-WSMIS
conda create -n gl_wsmis python=3.9 -y
conda activate gl_wsmis
pip install -r requirements-segmentation.txt
```

For Stage 1 VLM alignment and CAM extraction, also install:

```bash
pip install -e biomedclip_finetuning/open_clip
pip install transformers accelerate tqdm matplotlib ttach ftfy regex
```

---

## Datasets

### Dataset Structure

Each dataset directory contains `train.txt` and `test.txt` (one sample ID per line without file extension):

```text
data/
└── Kvasir-SEG/
    ├── train.txt
    ├── test.txt
    ├── images/                  # input medical images
    ├── masks/                   # ground-truth masks (test evaluation only; labels/ for ISIC)
    └── gaze/
        ├── high_confidence/     # high-confidence gaze masks (anchoring model)
        └── fused_expansion/     # fused gaze-language targets (expansion model)
```

### Data Sources

We evaluate on four public datasets across different medical imaging modalities:

| Dataset | Modality | Source |
|---------|----------|--------|
| Kvasir-SEG | Endoscopy | [Simula Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) |
| NCI-ISBI 2013 | Prostate T2W MRI | [TCIA NCI-ISBI 2013](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/) |
| ISIC 2017 | Dermoscopy | [ISIC Archive](https://challenge.isic-archive.com/data/) |
| BUSI | Breast Ultrasound | [BUSI Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) |

---

## Usage

### Quick Verification

Verify the end-to-end pipeline on synthetic data:

```bash
python scripts/smoke_gl_wsmis.py --output ./verification
```

### Stage 1: Prototype-Guided Local Alignment

Fine-tune BioMedCLIP on paired training images and textual descriptions, then export the aligned backbone weights:

```bash
PYTHONPATH=biomedclip_finetuning/open_clip/src python -m open_clip_train.main \
    --train-data ./data/Kvasir-SEG/image_text_pairs.csv \
    --dataset-type csv --csv-separator "," \
    --csv-img-root ./data/Kvasir-SEG/images \
    --csv-img-key image --csv-caption-key caption \
    --model hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 \
    --lr 1e-6 --batch-size 16 --epochs 32 --precision amp --logs ./logs/pla

python saliency_maps/model/convert.py \
    --checkpoint ./logs/pla/<exp_name>/checkpoints/epoch_32.pt \
    --output ./saliency_maps/model/pytorch_model.bin
```

### Stage 2: Multimodal Supervision & Segmentation Training

1. Extract relevance-refined CAMs and fuse them with gaze maps:

```bash
python saliency_maps/language_conditioned_cam.py \
    --image-folder ./data/Kvasir-SEG/images \
    --text-file ./data/Kvasir-SEG/text_descriptions.json \
    --biomedclip-dir ./saliency_maps/model \
    --checkpoint ./logs/pla/<exp_name>/checkpoints/epoch_32.pt \
    --cam-version language_conditioned_cam \
    --refined-cam-dir ./data/Kvasir-SEG/cam --gpu 0

python saliency_maps/gaze_language_fusion.py \
    ./data/Kvasir-SEG/gaze/broad ./data/Kvasir-SEG/cam ./data/Kvasir-SEG/gaze/fused_expansion
```

2. Train the dual-model segmentation framework with ECC:

```bash
bash scripts/gl_wsmis_kvasir.sh
bash scripts/gl_wsmis_prostate.sh
bash scripts/gl_wsmis_isic.sh
bash scripts/gl_wsmis_busi.sh
```

### Evaluation

```bash
python test_metric.py -m gl_wsmis --data kvasir --root ./data/Kvasir-SEG --spatial_size 224 --ckpt_path ./runs/0/kvasir/<run_id>/model_best.pth --device 0
```

### Arguments

| Argument | Description | Example |
|----------|-------------|---------|
| `-m`, `--method` | Training paradigm (`gl_wsmis`, `gaze_sup`, `full_sup`) | `gl_wsmis` |
| `--data` | Dataset name | `kvasir`, `prostate`, `isic`, `busi` |
| `--root` | Path to dataset root directory | `./data/Kvasir-SEG` |
| `--in_channels` | Input image channels (`1` for `prostate`, `3` otherwise) | `3` |
| `--ckpt_path` | Path to trained checkpoint for evaluation | `./runs/.../model_best.pth` |
| `--device` | GPU device ID | `0` |

---

## Project Structure

```text
GL-WSMIS/
├── biomedclip_finetuning/
│   └── open_clip/src/open_clip/
│       └── prototype_guided_local_alignment.py   # Stage 1 PLA alignment objective
├── saliency_maps/
│   ├── language_reliability_map.py               # Spatial image-text relevance map
│   ├── language_conditioned_cam.py               # Relevance-refined CAM extraction
│   └── gaze_language_fusion.py                   # Gaze-language supervision fusion
├── datasets/
│   └── gaze_language.py                          # Gaze-language dataset loader
├── models/
│   └── unet.py                                   # Anchoring and expansion UNet models
├── trainers/
│   └── evidential_consistency_calibration.py     # Stage 2 ECC dual-model trainer
├── scripts/
│   ├── gl_wsmis_{kvasir,prostate,isic,busi}.sh   # Benchmark training scripts
│   ├── generate_mllm_descriptions.py             # Batch description query client
│   └── smoke_gl_wsmis.py                         # End-to-end verification script
├── qwen3_vl_service.py                           # Qwen3-VL-32B-Instruct inference service
├── run.py                                        # Training and evaluation entry point
└── test_metric.py                                # Metric evaluation (mIoU, mDice, HD95, ASD)
```

---

## Qualitative Results

<div align="center">
<img src="images/results.png" width="900"/>
<br>
<em>Qualitative comparison across four datasets (Kvasir-SEG, NCI-ISBI, ISIC, and BUSI). Gaze heatmaps and textual descriptions are used only during training; green and red contours indicate ground-truth annotations and model predictions, respectively.</em>
</div>

---

## Acknowledgements

Our code builds on:
- [From Gaze to Insight](https://doi.org/10.1109/TMI.2025.3616598) — Chen et al., *IEEE TMI* 2026
- [OpenCLIP](https://github.com/mlfoundations/open_clip) — Vision–language pretraining and fine-tuning framework

---

## License

This project is released under the [Apache-2.0 License](LICENSE).
