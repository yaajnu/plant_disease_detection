# Quick Start Guide - CL-ViT Training

## ✅ What's Already Done

- [x] **Dataset copied**: 54,305 images successfully copied to `plantdataset/` folder
- [x] **Training script created**: [train_clvit.py](train_clvit.py) is ready to use
- [x] **CSV files present**: Training and test metadata files exist in `dataset/csv_CLViT/`
- [x] **Data path configured**: Training script points to `plantdataset/` folder

## 📋 What You Still Need to Do

### 1. Download Pretrained ViT Weights (Required)

**Download this file:**
- **URL:** https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth
- **Size:** ~330 MB
- **Save to:** `pretrained/jx_vit_base_p16_224-80ecf9dd.pth`

**Steps:**
```bash
# Create the directory
mkdir pretrained

# Download the file (use browser or wget/curl)
# Save it as: pretrained/jx_vit_base_p16_224-80ecf9dd.pth
```

### 2. Install Python Dependencies

**Option A - Install all at once:**
```bash
pip install -r requirements.txt
```

**Option B - Install individually:**
```bash
pip install pandas==1.4.1 numpy==1.22.2 torch==1.10.2 timm==0.5.4 tqdm==4.62.3 torchvision==0.11.3 albumentations==1.1.0 opencv-python pillow
```

**For GPU training (highly recommended):**
```bash
# Install PyTorch with CUDA support
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
```

### 3. Verify Setup

**Check your directory structure:**
```
Cross-Learning-Vision-Transformer-CL-ViT/
├── dataset/
│   └── csv_CLViT/
│       ├── PV_train.csv           ✓ Present
│       ├── PV_seen_test.csv       ✓ Present
│       └── PV_unseen_test.csv     ✓ Present
├── plantdataset/                  ✓ Present (54,305 images)
├── pretrained/
│   └── jx_vit_base_p16_224-80ecf9dd.pth  ⚠ NEED TO DOWNLOAD
├── train_clvit.py                 ✓ Ready
└── requirements.txt               ✓ Ready
```

**Test your installation:**
```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected output:
```
PyTorch: 1.10.2+cu113
CUDA: True
```

### 4. Start Training

Once you have the pretrained weights downloaded:

```bash
python train_clvit.py
```

## ⏱ Training Time Estimates

| Hardware | Time per Epoch | Total (30 epochs) |
|----------|----------------|-------------------|
| RTX 3090 | 30-40 min | 15-20 hours |
| RTX 3080 | 45-60 min | 22-30 hours |
| RTX 3070 | 60-80 min | 30-40 hours |

**Note:** CPU training is not recommended (would take ~10-15 days)

## 📊 Expected Results

After 30 epochs, you should see:

| Metric | Seen Classes | Unseen Classes |
|--------|--------------|----------------|
| Plant Accuracy | ~95-98% | ~85-90% |
| Disease Accuracy | ~93-96% | ~80-88% |

## 🔧 Optional Configuration

You can adjust hyperparameters in [train_clvit.py](train_clvit.py) line 35:

```python
CONFIG = {
    'num_epochs': 30,        # Increase for better results (e.g., 50)
    'learning_rate': 0.001,  # Default works well
    'iter_batch': 32,        # Reduce if GPU memory is low
    'alpha': 0.5,            # Supervised learning weight
    'beta': 1.0,             # Self-supervised learning weight
}
```

## 📁 Output Files

Models will be saved to `saved_models/` folder:

```
saved_models/
├── vit_base_patch16_224_1e_82.15_84.32_model.pth
├── vit_base_patch16_224_1e_82.15_84.32_opt.pth
├── vit_base_patch16_224_2e_85.43_87.21_model.pth
└── ...
```

Naming format: `{model}_{epoch}e_{train_acc}_{test_acc}_model.pth`

## ❓ Troubleshooting

### CUDA Out of Memory
```python
# Reduce effective batch size
'iter_batch': 16,  # Instead of 32
```

### Pretrained weights not found
- Download from the link above
- Place in `pretrained/` folder
- Check filename matches exactly

### Import errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## 📚 More Information

- **Full Guide:** [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
- **Original Paper:** [Beyond supervision](https://www.sciencedirect.com/science/article/pii/S0925231224013791)
- **Model Code:** [model/CL-ViT.py](model/CL-ViT.py)

## 🚀 Ready to Train?

**Final Checklist:**
- [ ] Downloaded pretrained ViT weights to `pretrained/`
- [ ] Installed all dependencies (`pip install -r requirements.txt`)
- [ ] Verified GPU is available (`torch.cuda.is_available() == True`)
- [ ] Ready to run: `python train_clvit.py`

---

**Good luck with your training! 🌱🔬**
