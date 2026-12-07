# Gaze–Language Supervised Medical Image Segmentation via Prototype-guided Local Alignment and Evidential Consistency Calibration

## Introduction 📜
This repository provides the official PyTorch implementation of **GL-WSMIS**, a weakly-supervised medical image segmentation framework that bridges human visual gaze attention and vision–language semantic priors.\
We first propose **Prototype-guided Local Alignment (PLA)** to fine-tune BioMedCLIP on medical image–text pairs. Specifically, visual patch tokens are soft-clustered into regional prototypes via learnable queries, while a token-level diagnostic saliency gate suppresses non-diagnostic word noise before Gumbel-Softmax prototype–token alignment. Building upon the learned local projection space, **language-conditioned CAM refinement** computes spatial language reliability maps to modulate GScoreCAM activations, which are subsequently fused with gaze heatmaps to construct complementary **gaze–language multimodal supervision** targets (`high_confidence_mask` and `fused_expansion_mask`). Finally, we develop a dual-branch segmentation architecture (**AnchoringUNet** and **ExpansionUNet**) trained under **Evidential Consistency Calibration (ECC)**, combining disagreement-region block occlusion, Dirichlet evidential deep learning, and uncertainty-calibrated CutMix cross-branch consistency.\
Experiments across four diverse medical imaging benchmarks (endoscopy, dermoscopy, prostate MRI, and breast ultrasound) validate the effectiveness of our framework without requiring pixel-level manual annotations during training.

### Core Modules & Implementation Mapping

| Paper Component | Implementation |
| --- | --- |
| Prototype-guided Local Alignment (PLA) | `PrototypeGuidedLocalAlignmentLoss` in `biomedclip_finetuning/open_clip/src/open_clip/prototype_guided_local_alignment.py` |
| Language-conditioned CAM refinement | `LocalAlignedBiomedCLIP` and `LanguageReliabilityMap` in `saliency_maps/language_reliability_map.py`; `LanguageConditionedGScoreCAM` in `saliency_maps/pytorch_grad_cam/FusedGScoreCAM.py`; entry script `saliency_maps/language_conditioned_cam.py` |
| Gaze–language multimodal supervision | `fuse_gaze_and_cam` in `saliency_maps/gaze_language_fusion.py` and `GazeLanguageDataset` in `datasets/gaze_language.py` |
| Anchoring & Expansion branches | `AnchoringUNet` and `ExpansionUNet` (Dirichlet `alpha` and pixel-wise `uncertainty`) in `models/unet.py` |
| Evidential Consistency Calibration (ECC) | `EvidentialConsistencyTrainer`, `edl_digamma_loss`, and `calibrated_consistency_loss` in `trainers/evidential_consistency_calibration.py` |

## Dataset 📂

Experiments are conducted on four public medical image segmentation benchmarks:

- **Kvasir-SEG** (Gastrointestinal Polyp Segmentation): click [here](https://datasets.simula.no/kvasir-seg/).
- **ISIC** (Dermoscopic Skin Lesion Segmentation): click [here](https://challenge.isic-archive.com/data/).
- **NCI-ISBI 2013** (Prostate MRI Segmentation): click [here](https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/).
- **BUSI** (Breast Ultrasound Lesion Segmentation): click [here](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset).

Each dataset root contains `train.txt` and `test.txt` (one sample ID per line without file extension). Training uses **only** the two weak supervision masks (`gaze/high_confidence/<id>.png` and `gaze/fused_expansion/<id>.png`), whereas ground-truth segmentation masks are used strictly for validation and testing.

For example, the **Kvasir-SEG** (`--data kvasir`) directory is organized as follows:
```text
your_dataset_path/Kvasir-SEG/
       train.txt
       test.txt
       images/
              <id>.jpg
              ...
       masks/
              <id>.jpg          # Used only for test evaluation
              ...
       gaze/
              high_confidence/
                     <id>.png   # Binary high-confidence gaze masks for AnchoringUNet
                     ...
              fused_expansion/
                     <id>.png   # Binary gaze-language fused masks for ExpansionUNet
                     ...
```

Dataset-specific file conventions expected by the data loaders:
- `kvasir`: `images/<id>.jpg`, `masks/<id>.jpg` (`--in_channels 3`)
- `isic`: `images/<id>.jpg`, `labels/<id>_segmentation.png` (`--in_channels 3`)
- `prostate`: `images/<id>.dcm`, `masks/<id>.png` (`--in_channels 1`)
- `busi`: `images/<id>.png`, `masks/<id>.png` (`--in_channels 3`)

## How to Run the Code 🚀
We provide the following step-by-step instructions to facilitate the minimal reproduction of our method.

### Step 0: Preparation

#### 1. Environment Installation 🖥️
Requirements: Linux / macOS, Python 3.9, PyTorch >= 1.13 (CUDA recommended for full training).

1. Create and activate a virtual environment:
```bash
conda create -n gl_wsmis python=3.9 -y
conda activate gl_wsmis
cd /your_root_path/GL-WSMIS
```

2. Install the minimal dependencies for dual-branch segmentation training, mask fusion, and evaluation:
```bash
pip install -r requirements-segmentation.txt
```

3. *(Optional)* If you also run **Step 1** (BioMedCLIP PLA fine-tuning) or **Step 2.1** (language-conditioned CAM extraction), install the vision–language dependencies:
```bash
pip install -e biomedclip_finetuning/open_clip
pip install transformers tqdm matplotlib ttach ftfy regex
```

#### 2. Minimal End-to-End Verification 🔄
Before preparing real datasets, you can verify PLA backpropagation, gaze–language mask fusion, dual-branch ECC training, checkpoint reloading, and metric evaluation in a single command using synthetic data on CPU:

```bash
python scripts/smoke_gl_wsmis.py --output ./verification
```

*(Note: If `gaze/high_confidence/` and `gaze/fused_expansion/` masks are already prepared for your dataset, you can skip **Step 1** and **Step 2** and proceed directly to **Step 3**.)*

### Step 1: Fine-tuning BioMedCLIP via Prototype-guided Local Alignment (PLA) 🕸️
Prepare a CSV/TSV file pairing training image filenames with diagnostic text descriptions, then fine-tune BioMedCLIP with the PLA objective and export the updated vision–language backbone weights for Hugging Face loading:

```bash
PYTHONPATH=biomedclip_finetuning/open_clip/src python -m open_clip_train.main \
    --train-data ./data/Kvasir-SEG/image_text_pairs.csv \
    --dataset-type csv \
    --csv-separator "," \
    --csv-img-root ./data/Kvasir-SEG/images \
    --csv-img-key image \
    --csv-caption-key caption \
    --model hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 \
    --lr 1e-6 \
    --batch-size 32 \
    --epochs 30 \
    --workers 4 \
    --precision amp \
    --logs ./logs/pla_finetuning

python saliency_maps/model/convert.py \
    --checkpoint ./logs/pla_finetuning/<exp_name>/checkpoints/epoch_30.pt \
    --output ./saliency_maps/model/pytorch_model.bin
```

Arguments:

`--train-data`: Path to the CSV file containing paired image filenames and text descriptions.\
`--csv-img-root`: Root image folder prepended to relative filenames in the CSV file.\
`--csv-img-key` / `--csv-caption-key`: Column names for image paths and text descriptions in the CSV file.\
`--model`: Pretrained BioMedCLIP identifier.\
`--logs`: Output directory storing training logs and `epoch_*.pt` checkpoints (containing both backbone weights and `local_*` / `pla_loss` parameters).\
`--checkpoint` (in `convert.py`): Path to the fine-tuned `.pt` checkpoint used to export `saliency_maps/model/pytorch_model.bin`.

### Step 2: Language-conditioned CAM Extraction and Gaze–Language Mask Fusion 🎯

#### 1. Extract language-conditioned refined CAMs
Prepare a JSON file mapping each image filename (e.g., `"cju0qkwl35piu0993l0dewei2.jpg"`) to its text description (optionally generated in batch via `qwen3_vl_service.py` and `scripts/generate_mllm_descriptions.py`), and extract PLA-modulated grayscale CAMs:

```bash
python saliency_maps/language_conditioned_cam.py \
    --image-folder ./data/Kvasir-SEG/images \
    --text-file ./data/Kvasir-SEG/text_descriptions.json \
    --biomedclip-dir ./saliency_maps/model \
    --checkpoint ./logs/pla_finetuning/<exp_name>/checkpoints/epoch_30.pt \
    --cam-version language_conditioned_cam \
    --refined-cam-dir ./data/Kvasir-SEG/cam \
    --save-folder ./runs/cam_overlays \
    --gpu 0
```

Arguments:

`--image-folder`: Directory containing raw training images.\
`--text-file`: JSON file mapping image filenames to diagnostic text prompts.\
`--biomedclip-dir`: Local Hugging Face BioMedCLIP model directory (`./saliency_maps/model`).\
`--checkpoint`: Path to the PLA fine-tuned checkpoint (`.pt`) providing `local_visual_proj` and `local_text_proj` weights.\
`--cam-version`: CAM formulation (`language_conditioned_cam` modulates GScoreCAM with the spatial language reliability map).\
`--refined-cam-dir`: Output directory where 8-bit grayscale refined CAMs (`<id>.png`) are exported.

#### 2. Fuse gaze heatmaps and refined CAMs ✨
Fuse the aligned 0–255 grayscale gaze maps and refined language-conditioned CAMs to produce binary expansion supervision targets:

```bash
python saliency_maps/gaze_language_fusion.py \
    ./data/Kvasir-SEG/gaze/broad \
    ./data/Kvasir-SEG/cam \
    ./data/Kvasir-SEG/gaze/fused_expansion
```

Arguments:

`gaze_dir`: Directory of 0–255 grayscale gaze heatmaps (paired by file stem).\
`cam_dir`: Directory of 0–255 grayscale refined CAMs exported in Step 2.1.\
`output_dir`: Destination directory for binary fused expansion masks (`./data/Kvasir-SEG/gaze/fused_expansion`).

### Step 3: Training Dual-branch Segmentation Model with ECC 🕸️
Train the dual-branch network (`AnchoringUNet` + `ExpansionUNet`) using Evidential Consistency Calibration. Standard launcher scripts are provided for all four benchmarks in `scripts/gl_wsmis_{kvasir,isic,prostate,busi}.sh`, or you can invoke `run.py` directly:

```bash
python run.py \
    -m gl_wsmis \
    --data kvasir \
    --root ./data/Kvasir-SEG \
    --exp_path ./runs \
    --in_channels 3 \
    --spatial_size 224 \
    -bs 8 \
    --opt sgd \
    --lr 1e-2 \
    --lr_min 1e-4 \
    --lr_scheduler cos \
    --max_ite 15000 \
    --device 0 \
    --seed 0
```

Arguments:

`-m` / `--method`: Training paradigm (`gl_wsmis` for our method; `gaze_sup` and `full_sup` for baselines).\
`--data`: Target benchmark (`kvasir`, `isic`, `prostate`, or `busi`).\
`--root`: Root directory of the prepared dataset.\
`--in_channels`: Input image channels (`3` for RGB/ultrasound; set to `1` for `prostate` DICOM slices).\
`--spatial_size`: Training and inference spatial resolution (default `224` in benchmark scripts).\
`--high_confidence_dir` / `--fused_mask_dir`: Optional custom paths overriding `<root>/gaze/high_confidence` and `<root>/gaze/fused_expansion`.\
`--exp_path`: Directory where training logs and checkpoints (`model_best.pth`, `model_latest.pth`) are saved.

### Step 4: Testing and Evaluation 📊
Evaluate a trained dual-branch checkpoint on the test split and optionally save branch-level (`anchoring/`, `expansion/`) and ensemble predictions:

```bash
python run.py \
    -m gl_wsmis \
    --data kvasir \
    --root ./data/Kvasir-SEG \
    --exp_path ./runs \
    --in_channels 3 \
    --spatial_size 224 \
    --test \
    --ckpt_path ./runs/0/kvasir/<run_id>/model_best.pth \
    --save_pred \
    --device 0
```

For standalone metric reporting (mIoU, mDice, HD95, ASD) with pixel-entropy heatmaps or binary PNG mask export (`ensemble/`, `anchoring/`, `expansion/`), you can also run:

```bash
python test_metric.py -m gl_wsmis --data kvasir --root ./data/Kvasir-SEG --spatial_size 224 --ckpt_path ./runs/0/kvasir/<run_id>/model_best.pth --device 0

python scripts/export_predictions.py --data kvasir --root ./data/Kvasir-SEG --spatial_size 224 --ckpt_path ./runs/0/kvasir/<run_id>/model_best.pth --save_root ./runs/exported_masks --device 0
```

Arguments:

`--test`: Switch `run.py` into standalone test evaluation mode.\
`--ckpt_path`: Path to the trained dual-branch segmentation checkpoint (`.pth`).\
`--save_pred`: Export `.npy` probability predictions for the ensemble, `anchoring/`, and `expansion/` branches.\
`--save_root` (in `export_predictions.py`): Destination directory for exported binary `.png` segmentation masks.

## Acknowledge
Parts of the segmentation codebase and gaze preprocessing utilities are adapted from [From Gaze to Insight](https://ieeexplore.ieee.org/document/10839382) (*Chen et al., IEEE Transactions on Medical Imaging, 2025*), and the vision–language fine-tuning module builds upon [OpenCLIP](https://github.com/mlfoundations/open_clip). We thank the authors for making their code publicly available.
