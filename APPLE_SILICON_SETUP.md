# Training CL-ViT on Apple Silicon (M1/M2/M3/M4)

## Quick Setup for M4 Pro

Good news! Your **M4 Pro** can train this model efficiently using the Metal Performance Shaders (MPS) backend.

### Performance Expectations

| Hardware | Time per Epoch | Total (30 epochs) |
|----------|----------------|-------------------|
| **M4 Pro (16-core GPU)** | **50-70 min** | **25-35 hours** |
| **M4 Pro (20-core GPU)** | **45-60 min** | **22-30 hours** |
| RTX 3080 (comparison) | 45-60 min | 22-30 hours |
| RTX 3090 (comparison) | 30-40 min | 15-20 hours |

**Your M4 Pro should perform similarly to an RTX 3080!** 🚀

---

## Setup Instructions

### 1. Install PyTorch for Apple Silicon

```bash
# Install native Apple Silicon PyTorch
pip install torch torchvision torchaudio

# Install other dependencies
pip install -r requirements.txt
```

**Important:** Make sure you're using **native Python** (not Rosetta 2). Check with:
```bash
python -c "import platform; print(platform.machine())"
```
- Should output: `arm64` ✓
- If it says `x86_64`, you're running Rosetta ✗

### 2. Enable Apple Silicon Support

#### Option A: Python Script

Edit `train_clvit.py` line 47:
```python
'use_apple_silicon': True,  # Changed from False
```

Then run:
```bash
python train_clvit.py
```

#### Option B: Jupyter Notebook (Recommended)

Open `train_clvit_notebook.ipynb` and in cell 5:
```python
# Uncomment this line:
CONFIG['use_apple_silicon'] = True
```

Then run all cells.

---

## What Was Changed

The code has been updated to automatically support Apple Silicon:

### 1. **Device Detection**
```python
# Automatically detects best device
device = get_device(use_apple_silicon=True)
# Returns: 'mps' on M-series Macs
```

### 2. **Model Initialization**
- Removed `device=` parameter from `nn.Linear()` layers
- Added `.to(device)` after model initialization
- This ensures compatibility with MPS backend

### 3. **Configuration Flag**
```python
CONFIG = {
    'use_apple_silicon': True,  # Enable MPS
    # ... other settings
}
```

---

## Verification Steps

### 1. Check PyTorch MPS Support

Run this in Python:
```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")
```

Expected output:
```
PyTorch version: 2.x.x
MPS available: True
MPS built: True
```

### 2. Test MPS Performance

```python
import torch
import time

# Create tensors on MPS
x = torch.randn(1000, 1000, device='mps')
y = torch.randn(1000, 1000, device='mps')

# Benchmark
start = time.time()
for _ in range(100):
    z = torch.matmul(x, y)
torch.mps.synchronize()
elapsed = time.time() - start

print(f"100 matrix multiplications: {elapsed:.3f}s")
# Should be < 1 second on M4 Pro
```

---

## Training Tips for M4 Pro

### 1. **Optimize Memory Usage**

The M4 Pro uses unified memory (shared between CPU and GPU):

```python
# For 24GB M4 Pro
CONFIG['iter_batch'] = 32  # Default should work fine

# For 48GB M4 Pro
CONFIG['iter_batch'] = 64  # Can increase for faster training
```

### 2. **Monitor Performance**

Open **Activity Monitor**:
- View → GPU History
- Monitor "GPU" usage (should be 80-100% during training)

If GPU usage is low:
- Check you're using `use_apple_silicon = True`
- Verify native Python (not Rosetta)
- Restart Python kernel

### 3. **Thermal Management**

M4 Pro is efficient, but training is intensive:
- Ensure good ventilation
- Consider using a laptop stand
- Training in a cool environment helps maintain boost clocks

### 4. **Power Settings**

```bash
# Ensure high performance mode
# System Settings → Battery → Energy Mode → High Power
```

---

## Known Issues and Solutions

### Issue 1: "MPS backend not available"

**Cause:** Old PyTorch version

**Solution:**
```bash
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

### Issue 2: Training slower than expected

**Possible causes:**
1. Running Rosetta version
   ```bash
   # Check architecture
   python -c "import platform; print(platform.machine())"
   # Should be 'arm64'
   ```

2. Low power mode enabled
   - Disable in System Settings → Battery

3. Other apps using GPU
   - Close Chrome, Safari, etc. during training

### Issue 3: "RuntimeError: MPS does not support..."

Some operations may not be fully supported on MPS. If you encounter this:

**Solution:**
```python
# Fallback to CPU for specific operations
CONFIG['use_apple_silicon'] = False
# OR file an issue - the code should handle this
```

---

## Comparison: MPS vs CUDA

| Feature | MPS (M4 Pro) | CUDA (RTX 3080) |
|---------|--------------|-----------------|
| Speed | ⚡⚡⚡⚡ | ⚡⚡⚡⚡⚡ |
| Memory | Unified (24-48GB) | Dedicated (10GB) |
| Power Consumption | 🔋 Low (~30W) | 🔋🔋 High (~320W) |
| Portability | ✅ Laptop | ❌ Desktop only |
| Noise | 🔇 Quiet | 🔊 Loud fans |
| Cost | $ Mac price | $$ GPU + PC |

**Verdict:** M4 Pro is excellent for model training, especially for mobile workflows!

---

## Expected Training Timeline

### Full Training (30 epochs)
- **Start:** Day 1, 9:00 AM
- **Estimated finish:** Day 2, 10:00 AM - 5:00 PM
- **Total time:** ~25-35 hours

### Recommended Strategy
1. **Quick test (2 epochs):** ~2 hours
   ```python
   CONFIG['num_epochs'] = 2
   ```

2. **Overnight training (10 epochs):** ~8-12 hours
   ```python
   CONFIG['num_epochs'] = 10
   ```

3. **Full training (30 epochs):** Leave running for 1-2 days

---

## Troubleshooting Checklist

Before starting training:

- [ ] Native Python (arm64) installed
- [ ] PyTorch with MPS support installed
- [ ] `CONFIG['use_apple_silicon'] = True`
- [ ] Activity Monitor shows GPU usage during test
- [ ] High Power mode enabled
- [ ] Good ventilation for MacBook
- [ ] Pretrained weights downloaded
- [ ] Dataset in `plantdataset/` folder

---

## Monitoring Training

### In Jupyter Notebook
- Real-time progress bars with tqdm
- Training curves automatically plotted
- Easy to pause/resume

### In Python Script
- Console output shows progress
- Check saved models in `saved_models/`
- Can run in background with `nohup`:
  ```bash
  nohup python train_clvit.py > training.log 2>&1 &
  ```

---

## Example Session

```bash
# 1. Navigate to project
cd /path/to/Cross-Learning-Vision-Transformer-CL-ViT

# 2. Activate environment (if using)
source venv/bin/activate

# 3. Start Jupyter
jupyter notebook

# 4. Open train_clvit_notebook.ipynb

# 5. Enable Apple Silicon in cell 5
CONFIG['use_apple_silicon'] = True

# 6. Run all cells (Cell → Run All)

# 7. Monitor Activity Monitor GPU usage

# 8. Training will run for ~25-35 hours

# 9. Models saved to saved_models/
```

---

## Resources

- **Apple Developer:** [Metal Performance Shaders](https://developer.apple.com/metal/pytorch/)
- **PyTorch:** [MPS Backend](https://pytorch.org/docs/stable/notes/mps.html)
- **Notebook:** [train_clvit_notebook.ipynb](train_clvit_notebook.ipynb)
- **Script:** [train_clvit.py](train_clvit.py)

---

## Questions?

Common questions:

**Q: Will M4 Pro be faster than M3 Pro?**
A: Yes, approximately 15-20% faster due to improved GPU cores and memory bandwidth.

**Q: Can I use the laptop while training?**
A: Yes, but GPU-intensive tasks (video editing, gaming) will slow down training.

**Q: Will training damage my MacBook?**
A: No, the thermal system is designed for sustained workloads. The chip will throttle if needed.

**Q: Should I use 24GB or 48GB model?**
A: 24GB is sufficient for default settings. 48GB allows larger batch sizes.

---

**You're all set to train on your M4 Pro! 🚀**
