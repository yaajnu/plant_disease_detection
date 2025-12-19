# CL-ViT Training Guide

This guide will help you set up and train the CL-ViT (Cross-Learning Vision Transformer) model for plant disease recognition.

## Table of Contents
- [What You Need to Download](#what-you-need-to-download)
- [Directory Structure Setup](#directory-structure-setup)
- [Installation Steps](#installation-steps)
- [Configuration](#configuration)
- [Running Training](#running-training)
- [Troubleshooting](#troubleshooting)

---

## What You Need to Download

### 1. Dataset: PlantVillage Dataset

**Source:** [spMohanty GitHub Repository](https://github.com/spMohanty/PlantVillage-Dataset/tree/master)

**What to download:**
- Download all plant disease images from the PlantVillage dataset
- The dataset contains images of 14 plant species with 21 disease classes

**Organization:**
- Create a single folder and place all images together (e.g., `C:/datasets/plantvillage`)
- The CSV files provided in this repo ([dataset/csv_CLViT/](dataset/csv_CLViT/)) reference individual image filenames
- Make sure your images are accessible from the path specified in the CSV files

**CSV Files Included:**
- `dataset/csv_CLViT/PV_train.csv` - Training metadata (2.6MB, ~30k images)
- `dataset/csv_CLViT/PV_seen_test.csv` - Seen test metadata (~652KB)
- `dataset/csv_CLViT/PV_unseen_test.csv` - Unseen test metadata (~14KB)

**CSV Format:**
```
image_filename,plant_class_label,disease_class_label
4b22a1e7-745b-4c78-a49e-14ca8cfba26a___RS_HL-8111.JPG,0,0
9ee2b5e6-46cf-400f-a82f-660a2ac05157___RS_HL-5643.JPG,0,0
```

### 2. Pretrained ViT Weights

**Download Link:** [jx_vit_base_p16_224-80ecf9dd.pth](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)

**Details:**
- Model: Vision Transformer Base, patch size 16, image size 224x224
- Pretrained on: ImageNet21k + ImageNet2012
- Source: Ross Wightman's [timm library](https://github.com/huggingface/pytorch-image-models)
- File size: ~330 MB

**Where to save:**
- Create a folder: `pretrained/` in your project directory
- Save the downloaded file as: `pretrained/jx_vit_base_p16_224-80ecf9dd.pth`

---

## Directory Structure Setup

After downloading everything, your project directory should look like this:

```
Cross-Learning-Vision-Transformer-CL-ViT/
├── dataset/
│   ├── csv_CLViT/
│   │   ├── PV_train.csv
│   │   ├── PV_seen_test.csv
│   │   └── PV_unseen_test.csv
│   └── csv_FFViT/
│       └── ...
├── model/
│   ├── CL-ViT.py
│   └── FF-ViT.py
├── pretrained/                              # CREATE THIS FOLDER
│   └── jx_vit_base_p16_224-80ecf9dd.pth    # DOWNLOAD THIS FILE
├── saved_models/                            # WILL BE CREATED AUTOMATICALLY
├── train_clvit.py                          # NEW TRAINING SCRIPT
├── TRAINING_GUIDE.md                       # THIS FILE
└── README.md
```

**External data folder** (can be anywhere on your system):
```
C:/datasets/plantvillage/                   # OR YOUR PREFERRED LOCATION
├── image1.JPG
├── image2.JPG
└── ... (all PlantVillage images)
```

---

## Installation Steps

### Step 1: Install Python Dependencies

**Required Python version:** 3.8 or higher

**Install required packages:**

```bash
pip install pandas==1.4.1
pip install numpy==1.22.2
pip install torch==1.10.2
pip install timm==0.5.4
pip install tqdm==4.62.3
pip install torchvision==0.11.3
pip install albumentations==1.1.0
pip install opencv-python
pip install pillow
```

**OR install all at once:**

```bash
pip install pandas==1.4.1 numpy==1.22.2 torch==1.10.2 timm==0.5.4 tqdm==4.62.3 torchvision==0.11.3 albumentations==1.1.0 opencv-python pillow
```

**Note:** If you have a CUDA-enabled GPU, make sure to install the CUDA version of PyTorch:

```bash
# For CUDA 11.3 (example)
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
```

### Step 2: Verify Installation

Create a test script `test_install.py`:

```python
import torch
import timm
import albumentations
import cv2
import pandas as pd
import numpy as np

print("All imports successful!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"timm version: {timm.__version__}")
```

Run it:
```bash
python test_install.py
```

---

## Configuration

Edit the `CONFIG` dictionary in [train_clvit.py](train_clvit.py) (lines 33-65) to match your setup:

### Required Configuration Changes

```python
CONFIG = {
    # ========== CHANGE THESE PATHS ==========

    # Path to your PlantVillage dataset images
    'data_path': 'C:/datasets/plantvillage',  # CHANGE THIS

    # CSV files (relative paths from project root are fine)
    'train_csv_path': 'dataset/csv_CLViT/PV_train.csv',
    'test_seen_csv_path': 'dataset/csv_CLViT/PV_seen_test.csv',
    'test_unseen_csv_path': 'dataset/csv_CLViT/PV_unseen_test.csv',

    # Where to save trained models
    'save_model_path': 'saved_models',

    # Path to pretrained ViT weights
    'pretrained_vit_path': 'pretrained/jx_vit_base_p16_224-80ecf9dd.pth',

    # ========== OPTIONAL: Resume Training ==========
    'resume_training': False,
    'checkpoint_model_path': None,
    'checkpoint_optimizer_path': None,

    # ========== MODEL HYPERPARAMETERS ==========
    'num_plant': 14,        # Number of plant classes
    'num_disease': 21,      # Number of disease classes
    'num_rotation': 4,      # SSL: rotation classes (0, 90, 180, 270)
    'num_crop': 3,          # SSL: crop options (original, 4x4, 16x16)
    'num_flip': 3,          # SSL: flip options (original, horizontal, vertical)
    'img_size': 224,        # Input image size

    # ========== TRAINING HYPERPARAMETERS ==========
    'num_epochs': 30,       # Number of training epochs
    'batch_size': 1,        # Batch size (kept at 1 for gradient accumulation)
    'iter_batch': 32,       # Effective batch size via gradient accumulation
    'learning_rate': 0.001, # Initial learning rate
    'momentum': 0.9,        # SGD momentum
    'weight_decay': 0.00001,# Weight decay for regularization

    # ========== LOSS WEIGHTS ==========
    'alpha': 0.5,           # Weight for supervised learning (seen classes)
    'beta': 1.0,            # Weight for self-supervised learning (unseen classes)

    # ========== OTHER SETTINGS ==========
    'use_pretrained_vit': True,      # Use ImageNet pretrained weights
    'save_every_n_epochs': 1,        # Save model every N epochs
}
```

### Key Parameters to Consider Changing

| Parameter | Default | Description | When to Change |
|-----------|---------|-------------|----------------|
| `num_epochs` | 30 | Number of training epochs | Increase for better convergence (e.g., 50-100) |
| `learning_rate` | 0.001 | Initial learning rate | If training is unstable, try 0.0001 |
| `iter_batch` | 32 | Effective batch size | Reduce if running out of GPU memory |
| `alpha` | 0.5 | Weight for supervised loss | Increase to focus more on seen classes |
| `beta` | 1.0 | Weight for SSL loss | Increase to improve unseen class generalization |

---

## Running Training

### Basic Training

Once you've configured the paths, simply run:

```bash
python train_clvit.py
```

### What to Expect

**Training output will show:**

```
================================================================================
CL-ViT Training Script
================================================================================
Device: cuda

Models will be saved to: saved_models

Loading datasets...
Train dataset size: 30000
Test seen dataset size: 7500
Test unseen dataset size: 500

Creating model...
Loading pretrained ViT weights from: pretrained/jx_vit_base_p16_224-80ecf9dd.pth

================================================================================
Starting training for 30 epochs
Effective batch size: 32 (gradient accumulation)
Learning rate: 0.001
================================================================================

Epoch 1/30
Learning rate: 0.001
100%|███████████████████████████████| 30000/30000 [45:23<00:00, 11.01it/s]

Training Results:
  Unseen images: 500
  Plant accuracy: 85.2341%
  Disease accuracy: 82.1523%
  SSL rotation accuracy: 78.3421%
  ...

Seen Test Results:
  Plant accuracy (method 1): 87.5432%
  Disease accuracy (method 1): 84.3211%
  Combined accuracy (method 1): 79.2341%
  ...

Saving model to: saved_models/vit_base_patch16_224_1e_82.1523_84.3211_model.pth
```

### Training Time Estimates

| Hardware | Time per Epoch | Total Time (30 epochs) |
|----------|----------------|------------------------|
| RTX 3090 (24GB) | ~30-40 min | ~15-20 hours |
| RTX 3080 (10GB) | ~45-60 min | ~22-30 hours |
| V100 (16GB) | ~35-45 min | ~17-22 hours |
| CPU Only | ~8-12 hours | ~10-15 days |

**Note:** Training on CPU is **NOT recommended**. Use a GPU for practical training times.

### Resume Training from Checkpoint

If training is interrupted, you can resume from a saved checkpoint:

```python
CONFIG = {
    # ... other configs ...

    'resume_training': True,
    'checkpoint_model_path': 'saved_models/vit_base_patch16_224_15e_85.1234_87.2345_model.pth',
    'checkpoint_optimizer_path': 'saved_models/vit_base_patch16_224_15e_85.1234_87.2345_opt.pth',
}
```

Then run:
```bash
python train_clvit.py
```

---

## Understanding the Model Architecture

### CL-ViT Overview

**CL-ViT** (Cross-Learning Vision Transformer) combines:

1. **Supervised Learning (SL)**: Trains on seen plant disease classes
2. **Self-Supervised Learning (SSL)**: Learns representations from image transformations
3. **Cross-Attention**: Shares knowledge between plant and disease features

### Three SSL Tasks

1. **Rotation Prediction** (4 classes): 0°, 90°, 180°, 270°
2. **Patch Order Prediction** (3 classes): Original, 4x4 shuffled, 16x16 shuffled
3. **Flip Prediction** (3 classes): Original, Horizontal flip, Vertical flip

### Training Strategy

- **Seen Classes**: Train with both SL and SSL (weighted by `alpha`)
- **Unseen Classes**: Train with SSL only (weighted by `beta`)
- This allows the model to generalize to diseases it hasn't seen during training

---

## Saved Model Files

Models are saved with the naming convention:
```
{model_name}_{epoch}e_{train_disease_acc}_{test_disease_acc}_model.pth
```

Example:
```
vit_base_patch16_224_30e_95.1234_93.5678_model.pth
```

This means:
- Model: ViT Base Patch 16 224x224
- Epoch: 30
- Training disease accuracy: 95.1234%
- Test disease accuracy: 93.5678%

**Corresponding optimizer file:**
```
vit_base_patch16_224_30e_95.1234_93.5678_opt.pth
```

---

## Troubleshooting

### Issue: CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
1. Reduce `iter_batch` (effective batch size):
   ```python
   'iter_batch': 16,  # Instead of 32
   ```

2. Use CPU (slower but works):
   ```python
   device = 'cpu'  # In train_clvit.py line ~1060
   ```

3. Use mixed precision training (requires code modification)

---

### Issue: Cannot Find CSV File

**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'dataset/csv_CLViT/PV_train.csv'
```

**Solution:**
- Verify you're running the script from the project root directory
- Check that CSV files exist in `dataset/csv_CLViT/`
- Use absolute paths if needed

---

### Issue: Cannot Load Images

**Error:**
```
cv2.error: OpenCV(4.x.x) error: (-215:Assertion failed) !_src.empty()
```

**Solution:**
- Verify `data_path` points to the correct folder containing images
- Check that image filenames in CSV match actual filenames
- Ensure images are not corrupted

---

### Issue: Pretrained Weights Not Found

**Warning:**
```
WARNING: Pretrained ViT weights not found at: pretrained/jx_vit_base_p16_224-80ecf9dd.pth
Training will proceed without pretrained weights.
```

**Solution:**
- Download the pretrained weights from the link above
- Place in `pretrained/jx_vit_base_p16_224-80ecf9dd.pth`
- Or set `'use_pretrained_vit': False` to train from scratch (not recommended)

---

### Issue: Poor Performance / Low Accuracy

**Possible causes:**

1. **Not using pretrained weights**
   - Solution: Download and use ImageNet pretrained ViT weights

2. **Dataset path incorrect**
   - Solution: Verify images are loading correctly

3. **Learning rate too high**
   - Solution: Try `'learning_rate': 0.0001`

4. **Not enough epochs**
   - Solution: Train for 50-100 epochs for better results

5. **Data augmentation issues**
   - Solution: Check that images are being augmented correctly

---

## Expected Results

Based on the paper, you should expect:

| Metric | Seen Classes | Unseen Classes |
|--------|--------------|----------------|
| Plant Accuracy | ~95-98% | ~85-90% |
| Disease Accuracy | ~93-96% | ~80-88% |
| Combined Accuracy | ~90-94% | ~75-85% |

**Note:** Results may vary based on:
- Dataset split
- Training hyperparameters
- Random initialization
- Hardware/software environment

---

## Advanced Usage

### Modify Hyperparameters

You can experiment with different hyperparameters by editing the `CONFIG` dictionary:

```python
# Example: Stronger SSL regularization
CONFIG = {
    'alpha': 0.3,  # Lower SL weight
    'beta': 1.5,   # Higher SSL weight
}

# Example: Faster training with larger batch
CONFIG = {
    'iter_batch': 64,  # Larger effective batch
    'learning_rate': 0.002,  # Scale LR accordingly
}
```

### Add Learning Rate Scheduling

You can add a learning rate scheduler by modifying the training loop:

```python
# Add after optimizer creation
from torch.optim.lr_scheduler import CosineAnnealingLR
scheduler = CosineAnnealingLR(optimizer, T_max=CONFIG['num_epochs'])

# In training loop, after optimizer.step()
scheduler.step()
```

---

## Citation

If you use this code or the CL-ViT model, please cite:

```bibtex
@article{chai2024beyond,
  title={Beyond supervision: Harnessing self-supervised learning in unseen plant disease recognition},
  author={Chai, Abel Yu Hao and Lee, Sue Han and Tay, Fei Siang and Bonnet, Pierre and Joly, Alexis},
  journal={Neurocomputing},
  pages={128608},
  year={2024},
  publisher={Elsevier}
}
```

---

## Support

If you encounter issues:

1. Check this troubleshooting guide
2. Verify your environment matches the dependencies
3. Check the original repository: [CL-ViT GitHub](https://github.com/abelyuhao/Beyond-supervision-Harnessing-self-supervised-learning-in-unseen-plant-disease-recognition)
4. Review the paper: [Beyond supervision (Elsevier)](https://www.sciencedirect.com/science/article/pii/S0925231224013791)

---

## Quick Start Checklist

- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip install ...`)
- [ ] PlantVillage dataset downloaded
- [ ] Images placed in accessible folder
- [ ] Pretrained ViT weights downloaded to `pretrained/`
- [ ] CSV files exist in `dataset/csv_CLViT/`
- [ ] `CONFIG` paths updated in `train_clvit.py`
- [ ] GPU available (check with `torch.cuda.is_available()`)
- [ ] Ready to run: `python train_clvit.py`

Good luck with your training!
