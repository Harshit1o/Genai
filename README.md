# 🎨 MagicBrush: Instruction-Based Image Editing

> **Fine-tune InstructPix2Pix on the MagicBrush dataset for instruction-guided image editing.**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Diffusers-yellow.svg)](https://huggingface.co/docs/diffusers)
[![Dataset](https://img.shields.io/badge/Dataset-MagicBrush-green.svg)](https://huggingface.co/datasets/osunlp/MagicBrush)

---

## 📋 Overview

This project implements an instruction-based image editing system using the **MagicBrush** dataset (NeurIPS 2023) and the **InstructPix2Pix** architecture. Given a source image and a natural language instruction, the model generates the edited image.

```
Input:  Source Image 🖼️  +  "Change the apple to a banana" 📝
Output: Edited Image 🎨 (with the apple replaced by a banana)
```

### What's Inside

| Component | Description |
|-----------|-------------|
| `src/dataset.py` | MagicBrush dataset loader with HuggingFace integration |
| `src/train.py` | Training pipeline (fine-tune InstructPix2Pix) |
| `src/inference.py` | Single & batch image editing inference |
| `src/evaluate.py` | Evaluation metrics (CLIP, SSIM, PSNR, LPIPS) |
| `app/` | Beautiful web demo for interactive editing |
| `scripts/` | Dataset download & analysis scripts |
| `config/` | Training configuration |

---

## 🖥️ Prerequisites

- **Python** 3.9+
- **NVIDIA GPU** with CUDA support (recommended, 12GB+ VRAM)
- **Git**

---

## 🚀 Quick Start

### Step 1: Clone & Setup Environment

```bash
git clone <your-repo-url> genai_project
cd genai_project

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Download the MagicBrush Dataset

```bash
# Download dataset from HuggingFace + explore statistics
python scripts/download_dataset.py --explore

# Generate analysis charts (instruction distributions, word frequency, etc.)
python scripts/prepare_data.py
```

Output charts are saved to `outputs/analysis/`.

### Step 3: Run Inference (No Training Needed!)

You can use the pre-trained InstructPix2Pix model directly:

```bash
# Edit a single image
python -m src.inference \
    --model_path timbrooks/instruct-pix2pix \
    --image <path_to_your_image.jpg> \
    --instruction "Make the sky a beautiful sunset" \
    --output edited.png

# Generate multiple variations
python -m src.inference \
    --model_path timbrooks/instruct-pix2pix \
    --image photo.jpg \
    --instruction "Add snow to the scene" \
    --num_images 3

# Interactive mode (load image, then type instructions freely)
python -m src.inference \
    --model_path timbrooks/instruct-pix2pix \
    --interactive
```

> 💡 The model (~4.3GB) will be downloaded automatically on first run and cached in `~/.cache/huggingface/`.

### Step 4: Train the Model (Requires NVIDIA GPU)

```bash
# Configure accelerate (first time only — select your GPU setup)
accelerate config

# Start fine-tuning InstructPix2Pix on MagicBrush
accelerate launch src/train.py --config config/train_config.yaml

# Resume from a checkpoint
accelerate launch src/train.py \
    --config config/train_config.yaml \
    --resume_from outputs/magicbrush-instruct-pix2pix/checkpoint-5000
```

Training config is in `config/train_config.yaml`. Key settings to adjust:

| Setting | Default | Notes |
|---------|---------|-------|
| `train_batch_size` | 4 | Reduce to 1-2 if low VRAM |
| `max_train_steps` | 15000 | Total optimization steps |
| `learning_rate` | 5e-05 | Fine-tuning LR |
| `mixed_precision` | fp16 | Set to `no` if not on NVIDIA GPU |
| `resolution` | 256 | Image resolution (256 or 512) |

### Step 5: Run Inference with Your Fine-Tuned Model

```bash
python -m src.inference \
    --model_path ./outputs/magicbrush-instruct-pix2pix \
    --image photo.jpg \
    --instruction "Change the car color to red" \
    --output edited.png
```

### Step 6: Evaluate

```bash
# Evaluate on dev set (computes CLIP, SSIM, PSNR, LPIPS metrics)
python -m src.evaluate \
    --model_path timbrooks/instruct-pix2pix \
    --split dev \
    --num_samples 50

# Evaluate your fine-tuned model
python -m src.evaluate \
    --model_path ./outputs/magicbrush-instruct-pix2pix \
    --split dev
```

Results (JSON + comparison images) are saved to `outputs/evaluation/`.

### Step 7: Web Demo

```bash
# Start the web server
python app/server.py

# Or specify a custom model
python app/server.py --model_path ./outputs/magicbrush-instruct-pix2pix --port 5000
```

Then open **http://localhost:5000** in your browser. The web UI lets you:
- Upload a source image (drag & drop)
- Type an edit instruction
- Adjust inference parameters (steps, guidance scales)
- Download the edited result

---

## 📊 Dataset: MagicBrush

| Property | Value |
|----------|-------|
| **Source** | [osunlp/MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) |
| **Paper** | MagicBrush (NeurIPS 2023) |
| **Size** | ~10,000 edit pairs |
| **Train** | 8,807 edit turns (4,512 sessions) |
| **Dev** | 528 edit turns (266 sessions) |
| **Format** | (source_image, instruction, target_image, mask) |

### Edit Types
- 🔄 Object replacement
- 🎨 Color change
- ✏️ Attribute edits
- 🌍 Scene modifications
- 🔀 Multi-turn editing

---

## 🧠 Model Architecture

We use **InstructPix2Pix** (`timbrooks/instruct-pix2pix`) — a conditional diffusion model designed for instruction-based editing:

```
┌─────────────┐     ┌──────────────┐
│ Source Image │────▶│   VAE        │────▶ Source Latents ──┐
└─────────────┘     │  Encoder     │                       │
                    └──────────────┘                       │
                                                           ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────────┐
│ Instruction │────▶│   CLIP Text  │────▶│       UNet          │──▶ Predicted noise
└─────────────┘     │   Encoder    │     │  (Concatenated      │
                    └──────────────┘     │   Conditioning)     │
                                         └─────────────────────┘
                                                           │
                                         ┌──────────────┐  │
                                         │   VAE        │◀─┘
                                         │  Decoder     │
                                         └──────┬───────┘
                                                │
                                         ┌──────▼───────┐
                                         │ Edited Image │
                                         └──────────────┘
```

### Key Inference Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--steps` | Number of denoising steps (more = better quality, slower) | 20 |
| `--text_guidance` | How strongly to follow the instruction (higher = stronger edit) | 7.0 |
| `--image_guidance` | How much to preserve the source image (higher = more faithful) | 1.5 |
| `--seed` | Random seed for reproducibility | Random |

---

## 📈 Evaluation Metrics

| Metric | Measures | Direction |
|--------|----------|-----------|
| **CLIP Score** | Text-image alignment | ↑ Higher = Better |
| **SSIM** | Structural similarity | ↑ Higher = Better |
| **PSNR** | Peak signal-to-noise ratio | ↑ Higher = Better |
| **LPIPS** | Perceptual similarity | ↓ Lower = Better |
| **L1/L2** | Pixel-level distance | ↓ Lower = Better |
| **CLIP Direction** | Edit direction consistency | ↑ Higher = Better |

---

## 📁 Project Structure

```
genai_project/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── config/
│   └── train_config.yaml        # Training hyperparameters
├── src/
│   ├── __init__.py
│   ├── dataset.py               # MagicBrush dataset loader
│   ├── train.py                 # Training script (fine-tune InstructPix2Pix)
│   ├── inference.py             # Inference (single, batch, interactive)
│   ├── evaluate.py              # Evaluation metrics
│   └── utils.py                 # Utility functions
├── scripts/
│   ├── download_dataset.py      # Download MagicBrush from HuggingFace
│   └── prepare_data.py          # Dataset analysis & visualization
├── app/
│   ├── index.html               # Web UI
│   ├── style.css                # CSS styling
│   ├── app.js                   # Frontend logic
│   └── server.py                # Flask API backend
└── outputs/                     # Checkpoints, logs & results (gitignored)
```

---

## 🛠️ Hardware Requirements

| Config | GPU | VRAM | Batch Size | Training Time |
|--------|-----|------|------------|---------------|
| **Minimum** | RTX 3060 | 12GB | 1 | ~24 hours |
| **Recommended** | RTX 3090/4090 | 24GB | 4 | ~8 hours |
| **Optimal** | A100 | 40GB+ | 8 | ~3 hours |

> 💡 **Tip:** Enable `gradient_checkpointing: true` and `mixed_precision: fp16` in `config/train_config.yaml` for lower VRAM usage. Both are enabled by default.

> ⚠️ **Apple Silicon (MPS):** Inference works but is slow (~2-5 min/image). Training is not recommended on MPS.

---

## 📚 References

- **MagicBrush** — Zhang et al., NeurIPS 2023 [[Paper](https://arxiv.org/abs/2306.10012)] [[Dataset](https://huggingface.co/datasets/osunlp/MagicBrush)]
- **InstructPix2Pix** — Brooks et al., CVPR 2023 [[Paper](https://arxiv.org/abs/2211.09800)] [[Model](https://huggingface.co/timbrooks/instruct-pix2pix)]
- **Stable Diffusion** — Rombach et al., CVPR 2022 [[Paper](https://arxiv.org/abs/2112.10752)]
- **HuggingFace Diffusers** [[Docs](https://huggingface.co/docs/diffusers)]

---

## 📄 License

This project is for educational purposes. The MagicBrush dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
