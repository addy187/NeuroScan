# NeuroScan-2026: Brain Tumor Detection with Hybrid ConvNeXt–Swin Transformers

Research project developed as a Minor Project at **Punjab Engineering College (Deemed to be University), Chandigarh** (2026).

> **Research/demo disclaimer:** This repository is an academic research prototype, not a clinically validated medical device. Predictions must not be used for diagnosis or treatment decisions.

## Overview

NeuroScan-2026 investigates brain MRI classification across four categories: **Glioma, Meningioma, Pituitary, and No Tumor**. It compares six architectures and proposes **H-ConvNeXt-Swin**, a dual-branch hybrid combining ConvNeXt-Tiny local feature extraction and Swin-Tiny global context with gated cross-attention fusion.

The project also includes MRI preprocessing, dataset deduplication and patient-level splitting utilities, model training/evaluation, controlled ablation experiments, and explainability methods (Grad-CAM++ and Eigen-CAM).

## Architectures

1. Baseline CNN
2. ResNet-50
3. ConvNeXt-Tiny
4. ViT-B/16
5. Swin-Tiny
6. **H-ConvNeXt-Swin (proposed hybrid)**

## Reported results

The accompanying project report records **98.39% accuracy** and **98.23% Macro-F1** for the proposed model on its internal leak-audited four-class benchmark. It also reports **96.89% accuracy** on the external SARTAJ cohort. These are results reported by the project team; consult the report's dataset protocol, split definitions and evaluation sections before comparing them with other studies.

## Repository structure

```text
NeuroScan_2026_Codebase/
├── app/                  # Gradio demonstration app
├── configs/              # Project and training configuration
├── docs/                 # Project report, execution guide and slides
├── notebooks/            # Data preparation, training, XAI notebooks
├── src/                  # Dataset, preprocessing, models, training, evaluation and XAI
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment

The implementation in this repository uses **PyTorch**, `torchvision`, `timm`, Albumentations and OpenCV. It is not a Keras/TensorFlow implementation.

Python 3.10 or 3.11 is recommended. Install the PyTorch build appropriate for your machine (CPU or CUDA) using the official PyTorch installation selector, then install the remaining dependencies:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a CUDA-compatible PyTorch build matching your system. Verify availability with:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Datasets

The code is designed to work with the following Kaggle datasets (download/access them separately and comply with their respective terms):

- `awsaf49/brats2020-training-data`
- `masoudnickparvar/brain-tumor-mri-dataset`
- `sartajbhuvaji/brain-tumor-classification-mri`

**Datasets and trained model checkpoints are not included in this repository.** Dataset paths and preparation steps are described in `configs/config.yaml` and `docs/Free_Cloud_Execution_Guide.pdf`.

## Running the pipeline

The included cloud guide describes the intended Kaggle workflow. After attaching the datasets and preparing the manifests, the training entry point can be called as follows (adjust manifest paths to the files generated in your environment):

```bash
python -m src.train \
  --manifest results/tables/multiclass_dedup_5fold.csv \
  --model h_convnext_swin \
  --out_dir results/checkpoints \
  --fold 0 --epochs 20 --batch_size 32 --lr 1e-4
```

The six supported model identifiers are `baseline_cnn`, `resnet50`, `convnext_tiny`, `vit_base`, `swin_tiny`, and `h_convnext_swin`.

Refer to `docs/Free_Cloud_Execution_Guide.pdf` and the notebooks for the complete dataset preparation, benchmark, BraTS and explainability workflow.

## Launching the Gradio demo

The app expects a trained checkpoint at `results/checkpoints/h_convnext_swin_fold0_best.pt` by default. Set `MODEL_CKPT` to point to your checkpoint if it is stored elsewhere:

```bash
MODEL_CKPT=/path/to/h_convnext_swin_fold0_best.pt python app/app.py
```

Then open the local Gradio URL printed in the terminal. Without a checkpoint, the app indicates demo mode; it does not produce meaningful trained predictions.

## Reproducibility notes

- The project configuration records seed, image size, class labels, dataset identifiers and training parameters in `configs/config.yaml`.
- The project report describes pHash-based duplicate auditing, five-fold stratification for the internal benchmark and patient-level splitting for the BraTS track.
- Re-running training may produce different results depending on package versions, GPU hardware, random seeds and dataset revisions.

## Team and supervision

**Project team:** Abhijeet, Arin Gupta, Gunamay Aggarwal, Aditya Garg and Karrtik Gupta.

**Supervisors:** Prof. Neena Gupta and Dr. Lovepreet Singh Brar.

**Institution:** Punjab Engineering College (Deemed to be University), Chandigarh.

## Citation / acknowledgement

If you use this code, please cite or acknowledge the NeuroScan-2026 Minor Project Report included in `docs/`, and cite the original datasets and third-party libraries used in your work.
