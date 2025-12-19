"""
Training script for CL-ViT (Cross-Learning Vision Transformer)
Based on: Beyond supervision: Harnessing self-supervised learning in unseen plant disease recognition
https://www.sciencedirect.com/science/article/pii/S0925231224013791

This script provides a complete training pipeline for the CL-ViT model.
Configure paths and hyperparameters in the CONFIG section below.
"""

import pandas as pd
import numpy as np
import os
import torch
import timm
from tqdm import tqdm
import cv2
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
from timm.models.vision_transformer import Block
from functools import partial
# trunc_normal_ import compatibility for different timm versions
try:
    from timm.layers import trunc_normal_
except ImportError:
    try:
        from timm.models.layers import trunc_normal_
    except ImportError:
        # Fallback for very old timm versions
        from torch.nn.init import trunc_normal_
from albumentations import Normalize, CoarseDropout, Resize, Compose, Crop, CenterCrop
from albumentations.pytorch import ToTensorV2
# Cutout moved to augmentations.dropout in albumentations 2.0+
try:
    from albumentations import Cutout
except ImportError:
    from albumentations.augmentations.dropout import Cutout
import torchvision.transforms as transforms
from itertools import repeat
import collections.abc

# ============================================================================
# CONFIGURATION - CHANGE THESE PATHS TO MATCH YOUR SETUP
# ============================================================================

CONFIG = {
    # Data paths
    'data_path': 'plantdataset',  # All images in a single folder
    'train_csv_path': 'dataset/csv_CLViT/PV_train.csv',
    'test_seen_csv_path': 'dataset/csv_CLViT/PV_seen_test.csv',
    'test_unseen_csv_path': 'dataset/csv_CLViT/PV_unseen_test.csv',

    # Model paths
    'save_model_path': 'saved_models',
    'pretrained_vit_path': 'pretrained/jx_vit_base_p16_224-80ecf9dd.pth',

    # Device settings
    'use_apple_silicon': False,  # Set to True for M-series Macs (M1/M2/M3/M4)

    # Optional: Load checkpoint to resume training
    'resume_training': False,
    'checkpoint_model_path': None,  # e.g., 'saved_models/vit_base_patch16_224_10e_model.pth'
    'checkpoint_optimizer_path': None,  # e.g., 'saved_models/vit_base_patch16_224_10e_opt.pth'

    # Model hyperparameters
    'num_plant': 14,
    'num_disease': 21,
    'num_rotation': 4,
    'num_crop': 3,
    'num_flip': 3,
    'img_size': 224,

    # Training hyperparameters
    'num_epochs': 30,
    'batch_size': 1,
    'iter_batch': 32,  # Gradient accumulation - effective batch size = 32
    'learning_rate': 0.001,
    'momentum': 0.9,
    'weight_decay': 0.00001,

    # Loss weights
    'alpha': 0.5,  # Weight for supervised learning (seen classes)
    'beta': 1.0,   # Weight for self-supervised learning (unseen classes)

    # Other settings
    'use_pretrained_vit': True,
    'save_every_n_epochs': 1,
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse

to_2tuple = _ntuple(2)

# Device detection utility
def get_device(use_apple_silicon=False):
    """
    Automatically detect the best available device.

    Args:
        use_apple_silicon: If True, will use MPS (Metal Performance Shaders) on Apple Silicon Macs

    Returns:
        str: 'cuda', 'mps', or 'cpu'
    """
    if torch.cuda.is_available():
        return 'cuda'
    elif use_apple_silicon and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'

# SSL data augmentation functions
def tensor_rot_90(x):
    return x.flip(2).transpose(1, 2)

def tensor_rot_180(x):
    return x.flip(2).flip(1)

def tensor_rot_270(x):
    return x.transpose(1, 2).flip(2)

def flip_ver(x):
    return x.flip(1)

def flip_hor(x):
    return x.flip(2)

# ============================================================================
# DATASET CLASSES
# ============================================================================

class CustomDatasetFromImagesForalbumentation(Dataset):
    """Dataset for testing images with albumentations transforms"""

    def __init__(self, csv_path, data_path, transforms):
        self.data_info = pd.read_csv(csv_path, header=None)
        self.image_arr = np.asarray(self.data_info.iloc[:, 0])
        self.label_arr_p = np.asarray(self.data_info.iloc[:, 1])
        self.label_arr_d = np.asarray(self.data_info.iloc[:, 2])
        self.transforms = transforms
        self.data_len = len(self.data_info.index)
        self.data_path = data_path

    def __getitem__(self, index):
        single_image_name = self.image_arr[index]
        img_path = os.path.join(self.data_path, single_image_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        transformed = self.transforms(image=image)
        img_as_tensor = transformed["image"]

        single_image_label_p = self.label_arr_p[index]
        single_image_label_d = self.label_arr_d[index]

        return (img_as_tensor, single_image_label_p, single_image_label_d)

    def __len__(self):
        return self.data_len


class CustomDatasetForSLandSSL_SingleA(Dataset):
    """Dataset for training with supervised and self-supervised learning"""

    def __init__(self, csv_path, data_path, transforms1, transforms2, img_size):
        self.data_info = pd.read_csv(csv_path, header=None)
        self.image_arr = np.asarray(self.data_info.iloc[:, 0])
        self.label_arr_p = np.asarray(self.data_info.iloc[:, 1])
        self.label_arr_d = np.asarray(self.data_info.iloc[:, 2])

        self.transforms1 = transforms1
        self.transforms2 = transforms2
        self.data_len = len(self.data_info.index)
        self.data_path = data_path
        self.img_size = img_size

        # SSL data augmentations - 4x4 crop
        self.crop4_1 = Compose([Resize(self.img_size, self.img_size), Crop(0, 0, 112, 112)], p=1.)
        self.crop4_2 = Compose([Resize(self.img_size, self.img_size), Crop(112, 0, 224, 112)], p=1.)
        self.crop4_3 = Compose([Resize(self.img_size, self.img_size), Crop(0, 112, 112, 224)], p=1.)
        self.crop4_4 = Compose([Resize(self.img_size, self.img_size), Crop(112, 112, 224, 224)], p=1.)

        # SSL data augmentations - 16x16 crop
        self.crop16_1 = Compose([Resize(self.img_size, self.img_size), Crop(0, 0, 56, 56)], p=1.)
        self.crop16_2 = Compose([Resize(self.img_size, self.img_size), Crop(56, 0, 112, 56)], p=1.)
        self.crop16_3 = Compose([Resize(self.img_size, self.img_size), Crop(112, 0, 168, 56)], p=1.)
        self.crop16_4 = Compose([Resize(self.img_size, self.img_size), Crop(168, 0, 224, 56)], p=1.)
        self.crop16_5 = Compose([Resize(self.img_size, self.img_size), Crop(0, 56, 56, 112)], p=1.)
        self.crop16_6 = Compose([Resize(self.img_size, self.img_size), Crop(56, 56, 112, 112)], p=1.)
        self.crop16_7 = Compose([Resize(self.img_size, self.img_size), Crop(112, 56, 168, 112)], p=1.)
        self.crop16_8 = Compose([Resize(self.img_size, self.img_size), Crop(168, 56, 224, 112)], p=1.)
        self.crop16_9 = Compose([Resize(self.img_size, self.img_size), Crop(0, 112, 56, 168)], p=1.)
        self.crop16_10 = Compose([Resize(self.img_size, self.img_size), Crop(56, 112, 112, 168)], p=1.)
        self.crop16_11 = Compose([Resize(self.img_size, self.img_size), Crop(112, 112, 168, 168)], p=1.)
        self.crop16_12 = Compose([Resize(self.img_size, self.img_size), Crop(168, 112, 224, 168)], p=1.)
        self.crop16_13 = Compose([Resize(self.img_size, self.img_size), Crop(0, 168, 56, 224)], p=1.)
        self.crop16_14 = Compose([Resize(self.img_size, self.img_size), Crop(56, 168, 112, 224)], p=1.)
        self.crop16_15 = Compose([Resize(self.img_size, self.img_size), Crop(112, 168, 168, 224)], p=1.)
        self.crop16_16 = Compose([Resize(self.img_size, self.img_size), Crop(168, 168, 224, 224)], p=1.)

        self.transformToTensor = Compose([
            Resize(img_size, img_size),
            CenterCrop(img_size, img_size, p=1.),
            ToTensorV2(p=1.0),
        ], p=1.)

        self.transformToPIL = transforms.ToPILImage()

    def __getitem__(self, index):
        single_image_name = self.image_arr[index]
        img_path = os.path.join(self.data_path, single_image_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        transformed = self.transforms1(image=image)
        img_as_tensor = transformed["image"]

        transformed2 = self.transforms2(image=image)
        img_as_tensor2 = transformed2["image"]

        single_image_label_p = self.label_arr_p[index]
        single_image_label_d = self.label_arr_d[index]

        # Randomized selection of SSL data augmentations
        ss_aug = np.random.randint(3)

        # SSL Type 0: Rotation augmentations (0, 90, 180, 270 degrees)
        if ss_aug == 0:
            ss1_label = np.random.randint(4)
            ss2_label = 0
            ss3_label = 0

            if ss1_label == 0:
                img_as_tensor = img_as_tensor2
            elif ss1_label == 1:
                img_as_tensor = tensor_rot_90(img_as_tensor2)
            elif ss1_label == 2:
                img_as_tensor = tensor_rot_180(img_as_tensor2)
            elif ss1_label == 3:
                img_as_tensor = tensor_rot_270(img_as_tensor2)

        # SSL Type 1: Patch augmentations (4x4 or 16x16 grid)
        elif ss_aug == 1:
            ss2_label = np.random.randint(3)
            ss1_label = 0
            ss3_label = 0

            if ss2_label == 0:
                img_as_tensor = img_as_tensor2
            elif ss2_label == 1:
                image = img_as_tensor
                i1 = self.crop4_1(image=image)["image"]
                i2 = self.crop4_2(image=image)["image"]
                i3 = self.crop4_3(image=image)["image"]
                i4 = self.crop4_4(image=image)["image"]

                n1 = np.concatenate((i4, i3), axis=1)
                n2 = np.concatenate((i2, i1), axis=1)
                image = np.concatenate((n1, n2), axis=0)
                img_as_tensor = self.transformToTensor(image=image)["image"]

            elif ss2_label == 2:
                image = img_as_tensor
                i1 = self.crop16_1(image=image)["image"]
                i2 = self.crop16_2(image=image)["image"]
                i3 = self.crop16_3(image=image)["image"]
                i4 = self.crop16_4(image=image)["image"]
                i5 = self.crop16_5(image=image)["image"]
                i6 = self.crop16_6(image=image)["image"]
                i7 = self.crop16_7(image=image)["image"]
                i8 = self.crop16_8(image=image)["image"]
                i9 = self.crop16_9(image=image)["image"]
                i10 = self.crop16_10(image=image)["image"]
                i11 = self.crop16_11(image=image)["image"]
                i12 = self.crop16_12(image=image)["image"]
                i13 = self.crop16_13(image=image)["image"]
                i14 = self.crop16_14(image=image)["image"]
                i15 = self.crop16_15(image=image)["image"]
                i16 = self.crop16_16(image=image)["image"]

                n1 = np.concatenate((i6, i5, i8, i7), axis=1)
                n2 = np.concatenate((i2, i1, i4, i3), axis=1)
                n3 = np.concatenate((i14, i13, i16, i15), axis=1)
                n4 = np.concatenate((i10, i9, i12, i11), axis=1)
                image = np.concatenate((n1, n2, n3, n4), axis=0)
                img_as_tensor = self.transformToTensor(image=image)["image"]

        # SSL Type 2: Flip augmentations (horizontal/vertical)
        elif ss_aug == 2:
            ss3_label = np.random.randint(3)
            ss1_label = 0
            ss2_label = 0

            if ss3_label == 0:
                img_as_tensor = img_as_tensor2
            elif ss3_label == 1:
                img_as_tensor = flip_ver(img_as_tensor2)
            elif ss3_label == 2:
                img_as_tensor = flip_hor(img_as_tensor2)

        return (img_as_tensor, single_image_label_p, single_image_label_d, ss1_label, ss2_label, ss3_label)

    def __len__(self):
        return self.data_len


# ============================================================================
# MODEL DEFINITION
# ============================================================================

class Model_SL_SSL(nn.Module):
    """CL-ViT model with supervised and self-supervised learning"""

    def __init__(self, model, num_plant, num_disease, num_rotation, num_crop, num_flip, device):
        super(Model_SL_SSL, self).__init__()
        self.model = model

        self.dim = 768
        self.dim_a = 768
        self.dim_r = 192
        self.num_heads = 12
        self.mlp_ratio = 4.
        self.qkv_bias = True
        self.drop = 0.
        self.attn_drop = 0.
        self.drop_path = 0.
        self.act_layer = nn.GELU
        self.norm_layer = partial(nn.LayerNorm, eps=1e-6)

        # Transformer blocks for plant features
        self.block1a_p = Block(
            dim=self.dim_a, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )
        self.block1b_p = Block(
            dim=self.dim_r, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )

        # Transformer blocks for disease features
        self.block1a_d = Block(
            dim=self.dim_a, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )
        self.block1b_d = Block(
            dim=self.dim_r, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )

        # Transformer blocks for SSL tasks
        self.block2a = Block(
            dim=self.dim_a, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )
        self.block2b = Block(
            dim=self.dim_r, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )

        self.block3a = Block(
            dim=self.dim_a, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )
        self.block3b = Block(
            dim=self.dim_r, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )

        self.block4a = Block(
            dim=self.dim_a, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )
        self.block4b = Block(
            dim=self.dim_r, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias, attn_drop=self.attn_drop, drop_path=self.drop_path,
            norm_layer=self.norm_layer, act_layer=self.act_layer
        )

        # MLP layers (device parameter removed for Apple Silicon compatibility)
        bias = True
        bias_mlp = to_2tuple(bias)
        self.mlp1p = nn.Linear(self.dim, self.dim_r, bias=bias_mlp[0])
        self.mlp1d = nn.Linear(self.dim, self.dim_r, bias=bias_mlp[0])
        self.mlp2 = nn.Linear(self.dim, self.dim_r, bias=bias_mlp[0])
        self.mlp3 = nn.Linear(self.dim, self.dim_r, bias=bias_mlp[0])
        self.mlp4 = nn.Linear(self.dim, self.dim_r, bias=bias_mlp[0])

        # Classification heads (device parameter removed for Apple Silicon compatibility)
        self.linearh1p = nn.Linear(self.dim_r, num_plant)
        self.linearh1d = nn.Linear(self.dim_r, num_disease)
        self.linearh2 = nn.Linear(self.dim_r, num_rotation)
        self.linearh3 = nn.Linear(self.dim_r, num_crop)
        self.linearh4 = nn.Linear(self.dim_r, num_flip)
        self.softmax = nn.Softmax(dim=1)

        self.apply(self._init_weights)

        # Move to device after initialization (works with both CUDA and MPS)
        self.to(device)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def testp(self, i1):
        """Test forward pass for plant classification"""
        self.f = self.model.forward_features(i1)

        self.h1p = self.block1a_p(self.f)
        self.h2 = self.block2a(self.f)
        self.h3 = self.block3a(self.f)
        self.h4 = self.block4a(self.f)

        self.h1p = self.mlp1p(self.h1p)
        self.h2 = self.mlp2(self.h2)
        self.h3 = self.mlp3(self.h3)
        self.h4 = self.mlp4(self.h4)

        self.h1cp = self.h1p[:, 0]
        self.h2c = self.h2[:, 0]
        self.h3c = self.h3[:, 0]
        self.h4c = self.h4[:, 0]

        self.h1pp = self.h1p[:, 1:]

        self.h1new1p = torch.cat((self.h1cp.unsqueeze(1), self.h1pp), dim=1)
        self.h1new2 = torch.cat((self.h2c.unsqueeze(1), self.h1pp), dim=1)
        self.h1new3 = torch.cat((self.h3c.unsqueeze(1), self.h1pp), dim=1)
        self.h1new4 = torch.cat((self.h4c.unsqueeze(1), self.h1pp), dim=1)

        self.h1n1p = self.block1b_p(self.h1new1p)
        self.h1n2 = self.block1b_p(self.h1new2)
        self.h1n3 = self.block1b_p(self.h1new3)
        self.h1n4 = self.block1b_p(self.h1new4)

        self.h1n1p = self.linearh1p(self.h1n1p[:, 0])
        self.h1n2 = self.linearh1p(self.h1n2[:, 0])
        self.h1n3 = self.linearh1p(self.h1n3[:, 0])
        self.h1n4 = self.linearh1p(self.h1n4[:, 0])

        self.h1n1p_soft = self.softmax(self.h1n1p)
        self.h1n2_soft = self.softmax(self.h1n2)
        self.h1n3_soft = self.softmax(self.h1n3)
        self.h1n4_soft = self.softmax(self.h1n4)
        self.h1nt_soft = self.h1n1p_soft + self.h1n2_soft + self.h1n3_soft + self.h1n4_soft

        return (self.h1n1p, self.h1n1p_soft, self.h1nt_soft)

    def testd(self, i1):
        """Test forward pass for disease classification"""
        self.f = self.model.forward_features(i1)

        self.h1d = self.block1a_d(self.f)
        self.h2 = self.block2a(self.f)
        self.h3 = self.block3a(self.f)
        self.h4 = self.block4a(self.f)

        self.h1d = self.mlp1d(self.h1d)
        self.h2 = self.mlp2(self.h2)
        self.h3 = self.mlp3(self.h3)
        self.h4 = self.mlp4(self.h4)

        self.h1cd = self.h1d[:, 0]
        self.h2c = self.h2[:, 0]
        self.h3c = self.h3[:, 0]
        self.h4c = self.h4[:, 0]

        self.h1pd = self.h1d[:, 1:]

        self.h1new1d = torch.cat((self.h1cd.unsqueeze(1), self.h1pd), dim=1)
        self.h1new2 = torch.cat((self.h2c.unsqueeze(1), self.h1pd), dim=1)
        self.h1new3 = torch.cat((self.h3c.unsqueeze(1), self.h1pd), dim=1)
        self.h1new4 = torch.cat((self.h4c.unsqueeze(1), self.h1pd), dim=1)

        self.h1n1d = self.block1b_d(self.h1new1d)
        self.h1n2 = self.block1b_d(self.h1new2)
        self.h1n3 = self.block1b_d(self.h1new3)
        self.h1n4 = self.block1b_d(self.h1new4)

        self.h1n1d = self.linearh1d(self.h1n1d[:, 0])
        self.h1n2 = self.linearh1d(self.h1n2[:, 0])
        self.h1n3 = self.linearh1d(self.h1n3[:, 0])
        self.h1n4 = self.linearh1d(self.h1n4[:, 0])

        self.h1n1d_soft = self.softmax(self.h1n1d)
        self.h1n2_soft = self.softmax(self.h1n2)
        self.h1n3_soft = self.softmax(self.h1n3)
        self.h1n4_soft = self.softmax(self.h1n4)
        self.h1nt_soft = self.h1n1d_soft + self.h1n2_soft + self.h1n3_soft + self.h1n4_soft

        return (self.h1n1d, self.h1n1d_soft, self.h1nt_soft)

    def seen(self, i1):
        """Forward pass for seen class training (SL + SSL)"""
        self.f = self.model.forward_features(i1)

        self.h1p = self.block1a_p(self.f)
        self.h1d = self.block1a_d(self.f)
        self.h2 = self.block2a(self.f)
        self.h3 = self.block3a(self.f)
        self.h4 = self.block4a(self.f)

        self.h1p = self.mlp1p(self.h1p)
        self.h1d = self.mlp1d(self.h1d)
        self.h2 = self.mlp2(self.h2)
        self.h3 = self.mlp3(self.h3)
        self.h4 = self.mlp4(self.h4)

        self.h1cp = self.h1p[:, 0]
        self.h1cd = self.h1d[:, 0]
        self.h2c = self.h2[:, 0]
        self.h3c = self.h3[:, 0]
        self.h4c = self.h4[:, 0]

        # Randomize CLS tokens for plant and SSL prediction
        self.hcp_new = torch.cat((self.h1cp.unsqueeze(1), self.h2c.unsqueeze(1),
                                  self.h3c.unsqueeze(1), self.h4c.unsqueeze(1)), dim=1)
        self.hcp_new = self.hcp_new.squeeze(0)
        self.idx = torch.randperm(self.hcp_new.shape[0])
        self.hcpnew_s = self.hcp_new[self.idx].view(self.hcp_new.size())
        self.hcpnew_s = self.hcpnew_s.unsqueeze(0)

        self.h1ccp = self.hcpnew_s[0][0]
        self.h2cc = self.hcpnew_s[0][1]
        self.h3cc = self.hcpnew_s[0][2]
        self.h4cc = self.hcpnew_s[0][3]

        # Randomize CLS tokens for disease and SSL prediction
        self.hcd_new = torch.cat((self.h1cd.unsqueeze(1), self.h2c.unsqueeze(1),
                                  self.h3c.unsqueeze(1), self.h4c.unsqueeze(1)), dim=1)
        self.hcd_new = self.hcd_new.squeeze(0)
        self.idx = torch.randperm(self.hcd_new.shape[0])
        self.hcdnew_s = self.hcd_new[self.idx].view(self.hcd_new.size())
        self.hcdnew_s = self.hcdnew_s.unsqueeze(0)

        self.h1ccd = self.hcdnew_s[0][0]
        self.h2cc = self.hcdnew_s[0][1]
        self.h3cc = self.hcdnew_s[0][2]
        self.h4cc = self.hcdnew_s[0][3]

        self.h1pp = self.h1p[:, 1:]
        self.h1pd = self.h1d[:, 1:]
        self.h2p = self.h2[:, 1:]
        self.h3p = self.h3[:, 1:]
        self.h4p = self.h4[:, 1:]

        # Cross attention - concatenate randomized CLS tokens with local patch features
        self.h1newp = torch.cat((self.h1ccp.unsqueeze(0).unsqueeze(0), self.h1pp), dim=1)
        self.h2newp = torch.cat((self.h2cc.unsqueeze(0).unsqueeze(0), self.h2p), dim=1)
        self.h3newp = torch.cat((self.h3cc.unsqueeze(0).unsqueeze(0), self.h3p), dim=1)
        self.h4newp = torch.cat((self.h4cc.unsqueeze(0).unsqueeze(0), self.h4p), dim=1)

        self.h1newd = torch.cat((self.h1ccd.unsqueeze(0).unsqueeze(0), self.h1pd), dim=1)
        self.h2newd = torch.cat((self.h2cc.unsqueeze(0).unsqueeze(0), self.h2p), dim=1)
        self.h3newd = torch.cat((self.h3cc.unsqueeze(0).unsqueeze(0), self.h3p), dim=1)
        self.h4newd = torch.cat((self.h4cc.unsqueeze(0).unsqueeze(0), self.h4p), dim=1)

        self.h1p = self.block1b_p(self.h1newp)
        self.h1d = self.block1b_d(self.h1newd)
        self.h2p = self.block2b(self.h2newp)
        self.h3p = self.block3b(self.h3newp)
        self.h4p = self.block4b(self.h4newp)
        self.h2d = self.block2b(self.h2newd)
        self.h3d = self.block3b(self.h3newd)
        self.h4d = self.block4b(self.h4newd)

        self.h1p = self.linearh1p(self.h1p[:, 0])
        self.h1d = self.linearh1d(self.h1d[:, 0])
        self.h2p = self.linearh2(self.h2p[:, 0])
        self.h3p = self.linearh3(self.h3p[:, 0])
        self.h4p = self.linearh4(self.h4p[:, 0])
        self.h2d = self.linearh2(self.h2d[:, 0])
        self.h3d = self.linearh3(self.h3d[:, 0])
        self.h4d = self.linearh4(self.h4d[:, 0])

        return (self.h1p, self.h1d, self.h2p, self.h3p, self.h4p, self.h2d, self.h3d, self.h4d)

    def unseen(self, i1):
        """Forward pass for unseen class training (SSL only)"""
        self.f = self.model.forward_features(i1)

        self.h2 = self.block2a(self.f)
        self.h3 = self.block3a(self.f)
        self.h4 = self.block4a(self.f)

        self.h2 = self.mlp2(self.h2)
        self.h3 = self.mlp3(self.h3)
        self.h4 = self.mlp4(self.h4)

        self.h2c = self.h2[:, 0]
        self.h3c = self.h3[:, 0]
        self.h4c = self.h4[:, 0]

        # Randomize CLS tokens for SSL prediction
        self.hc_new = torch.cat((self.h2c.unsqueeze(1), self.h3c.unsqueeze(1),
                                 self.h4c.unsqueeze(1)), dim=1)
        self.hc_new = self.hc_new.squeeze(0)
        self.idx = torch.randperm(self.hc_new.shape[0])
        self.hcnew_s = self.hc_new[self.idx].view(self.hc_new.size())
        self.hcnew_s = self.hcnew_s.unsqueeze(0)

        self.h2cc = self.hcnew_s[0][0]
        self.h3cc = self.hcnew_s[0][1]
        self.h4cc = self.hcnew_s[0][2]

        self.h2p = self.h2[:, 1:]
        self.h3p = self.h3[:, 1:]
        self.h4p = self.h4[:, 1:]

        # Cross attention
        self.h2new = torch.cat((self.h2cc.unsqueeze(0).unsqueeze(0), self.h2p), dim=1)
        self.h3new = torch.cat((self.h3cc.unsqueeze(0).unsqueeze(0), self.h3p), dim=1)
        self.h4new = torch.cat((self.h4cc.unsqueeze(0).unsqueeze(0), self.h4p), dim=1)

        self.h2 = self.block2b(self.h2new)
        self.h3 = self.block3b(self.h3new)
        self.h4 = self.block4b(self.h4new)

        self.h2 = self.linearh2(self.h2[:, 0])
        self.h3 = self.linearh3(self.h3[:, 0])
        self.h4 = self.linearh4(self.h4[:, 0])

        return (self.h2, self.h3, self.h4)


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(model, train_loader, optimizer, error, device, config):
    """Train for one epoch"""
    model.train()

    # Training metrics
    total_train = 0
    seen_count = 0
    unseen_count = 0
    correct_train_p = 0
    correct_train_d = 0
    ss1_correct_train = 0
    ss2_correct_train = 0
    ss3_correct_train = 0
    ss1_p_correct_train = 0
    ss2_p_correct_train = 0
    ss3_p_correct_train = 0
    ss1_d_correct_train = 0
    ss2_d_correct_train = 0
    ss3_d_correct_train = 0
    total_ss1_loss = 0
    total_ss2_loss = 0
    total_ss3_loss = 0
    total_ss1_p_loss = 0
    total_ss2_p_loss = 0
    total_ss3_p_loss = 0
    total_ss1_d_loss = 0
    total_ss2_d_loss = 0
    total_ss3_d_loss = 0
    total_slp_loss = 0
    total_sld_loss = 0
    total_com_loss = 0

    a = config['alpha']
    b = config['beta']
    iter_batch = config['iter_batch']
    batch_size = config['batch_size']
    num_disease = config['num_disease']

    for batch_idx, (images, labels_p, labels_d, ss1_labels, ss2_labels, ss3_labels) in enumerate(tqdm(train_loader)):
        images, labels_p, labels_d = images.to(device), labels_p.to(device), labels_d.to(device)
        ss1_labels = ss1_labels.to(device)
        ss2_labels = ss2_labels.to(device)
        ss3_labels = ss3_labels.to(device)

        batch_com_loss = 0

        # Check if image is seen or unseen class
        for x in range(len(labels_d)):
            if labels_d[x] <= (num_disease - 1):
                # Seen class - compute SL + SSL losses
                sl_op, sl_od, ss1_op, ss2_op, ss3_op, ss1_od, ss2_od, ss3_od = model.seen(images[x].unsqueeze(0))

                slp_l = error(sl_op, labels_p[x].unsqueeze(0))
                sld_l = error(sl_od, labels_d[x].unsqueeze(0))
                ss1_lp = error(ss1_op, ss1_labels[x].unsqueeze(0))
                ss2_lp = error(ss2_op, ss2_labels[x].unsqueeze(0))
                ss3_lp = error(ss3_op, ss3_labels[x].unsqueeze(0))
                ss1_ld = error(ss1_od, ss1_labels[x].unsqueeze(0))
                ss2_ld = error(ss2_od, ss2_labels[x].unsqueeze(0))
                ss3_ld = error(ss3_od, ss3_labels[x].unsqueeze(0))
                seen_count += 1

                h1p_predictions = torch.max(sl_op, 1)[1].to(device)
                h1d_predictions = torch.max(sl_od, 1)[1].to(device)
                h2p_predictions = torch.max(ss1_op, 1)[1].to(device)
                h3p_predictions = torch.max(ss2_op, 1)[1].to(device)
                h4p_predictions = torch.max(ss3_op, 1)[1].to(device)
                h2d_predictions = torch.max(ss1_od, 1)[1].to(device)
                h3d_predictions = torch.max(ss2_od, 1)[1].to(device)
                h4d_predictions = torch.max(ss3_od, 1)[1].to(device)

                correct_train_p += (h1p_predictions == labels_p[x].unsqueeze(0)).sum()
                correct_train_d += (h1d_predictions == labels_d[x].unsqueeze(0)).sum()
                ss1_p_correct_train += (h2p_predictions == ss1_labels[x].unsqueeze(0)).sum()
                ss2_p_correct_train += (h3p_predictions == ss2_labels[x].unsqueeze(0)).sum()
                ss3_p_correct_train += (h4p_predictions == ss3_labels[x].unsqueeze(0)).sum()
                ss1_d_correct_train += (h2d_predictions == ss1_labels[x].unsqueeze(0)).sum()
                ss2_d_correct_train += (h3d_predictions == ss2_labels[x].unsqueeze(0)).sum()
                ss3_d_correct_train += (h4d_predictions == ss3_labels[x].unsqueeze(0)).sum()

                slp_l = slp_l / batch_size
                sld_l = sld_l / batch_size
                ss1_lp = ss1_lp / batch_size
                ss2_lp = ss2_lp / batch_size
                ss3_lp = ss3_lp / batch_size
                ss1_ld = ss1_ld / batch_size
                ss2_ld = ss2_ld / batch_size
                ss3_ld = ss3_ld / batch_size

                total_slp_loss += slp_l.item()
                total_sld_loss += sld_l.item()
                total_ss1_p_loss += ss1_lp.item()
                total_ss2_p_loss += ss2_lp.item()
                total_ss3_p_loss += ss3_lp.item()
                total_ss1_d_loss += ss1_ld.item()
                total_ss2_d_loss += ss2_ld.item()
                total_ss3_d_loss += ss3_ld.item()

                com_loss = a * (slp_l + sld_l) + a * (ss1_lp + ss2_lp + ss3_lp) + a * (ss1_ld + ss2_ld + ss3_ld)
                batch_com_loss += com_loss
                total_com_loss += com_loss.item()

            else:
                # Unseen class - compute SSL losses only
                ss1_o, ss2_o, ss3_o = model.unseen(images[x].unsqueeze(0))
                unseen_count += 1

                ss1_l = error(ss1_o, ss1_labels[x].unsqueeze(0))
                ss2_l = error(ss2_o, ss2_labels[x].unsqueeze(0))
                ss3_l = error(ss3_o, ss3_labels[x].unsqueeze(0))

                h2_predictions = torch.max(ss1_o, 1)[1].to(device)
                h3_predictions = torch.max(ss2_o, 1)[1].to(device)
                h4_predictions = torch.max(ss3_o, 1)[1].to(device)

                ss1_correct_train += (h2_predictions == ss1_labels[x].unsqueeze(0)).sum()
                ss2_correct_train += (h3_predictions == ss2_labels[x].unsqueeze(0)).sum()
                ss3_correct_train += (h4_predictions == ss3_labels[x].unsqueeze(0)).sum()

                ss1_l = ss1_l / batch_size
                ss2_l = ss2_l / batch_size
                ss3_l = ss3_l / batch_size

                total_ss1_loss += ss1_l.item()
                total_ss2_loss += ss2_l.item()
                total_ss3_loss += ss3_l.item()

                com_loss = b * (ss1_l + ss2_l + ss3_l)
                batch_com_loss += com_loss
                total_com_loss += com_loss.item()

        # Gradient accumulation and optimization
        batch_com_loss = batch_com_loss / iter_batch
        batch_com_loss.backward()
        total_train += len(labels_p)

        if ((batch_idx + 1) % iter_batch == 0) or (batch_idx + 1 == len(train_loader)):
            optimizer.step()
            optimizer.zero_grad()

    # Calculate accuracies
    accuracy_train_p = correct_train_p * 100 / seen_count if seen_count > 0 else 0
    accuracy_train_d = correct_train_d * 100 / seen_count if seen_count > 0 else 0
    accuracy_ss1_p_train = (ss1_p_correct_train + ss1_correct_train) * 100 / total_train if total_train > 0 else 0
    accuracy_ss2_p_train = (ss2_p_correct_train + ss2_correct_train) * 100 / total_train if total_train > 0 else 0
    accuracy_ss3_p_train = (ss3_p_correct_train + ss3_correct_train) * 100 / total_train if total_train > 0 else 0
    accuracy_ss1_d_train = (ss1_d_correct_train + ss1_correct_train) * 100 / total_train if total_train > 0 else 0
    accuracy_ss2_d_train = (ss2_d_correct_train + ss2_correct_train) * 100 / total_train if total_train > 0 else 0
    accuracy_ss3_d_train = (ss3_d_correct_train + ss3_correct_train) * 100 / total_train if total_train > 0 else 0

    return {
        'unseen_count': unseen_count,
        'accuracy_train_p': accuracy_train_p,
        'accuracy_train_d': accuracy_train_d,
        'accuracy_ss1_p_train': accuracy_ss1_p_train,
        'accuracy_ss2_p_train': accuracy_ss2_p_train,
        'accuracy_ss3_p_train': accuracy_ss3_p_train,
        'accuracy_ss1_d_train': accuracy_ss1_d_train,
        'accuracy_ss2_d_train': accuracy_ss2_d_train,
        'accuracy_ss3_d_train': accuracy_ss3_d_train,
        'total_slp_loss': total_slp_loss,
        'total_sld_loss': total_sld_loss,
        'total_ss1_loss': total_ss1_loss,
        'total_ss2_loss': total_ss2_loss,
        'total_ss3_loss': total_ss3_loss,
        'total_ss1_p_loss': total_ss1_p_loss,
        'total_ss2_p_loss': total_ss2_p_loss,
        'total_ss3_p_loss': total_ss3_p_loss,
        'total_ss1_d_loss': total_ss1_d_loss,
        'total_ss2_d_loss': total_ss2_d_loss,
        'total_ss3_d_loss': total_ss3_d_loss,
    }


def evaluate(model, test_loader, error, device, test_name="Testing"):
    """Evaluate model on test set"""
    model.eval()
    total = 0
    correct_p_o = 0
    correct_p_t = 0
    correct_d_o = 0
    correct_d_t = 0
    total_loss_p_loss = 0
    total_loss_d_loss = 0
    correct_test_o_combine = 0
    correct_test_t_combine = 0

    with torch.no_grad():
        for images, labels_p, labels_d in tqdm(test_loader):
            images, labels_p, labels_d = images.to(device), labels_p.to(device), labels_d.to(device)

            outputs_p, outputs_soft_p, outputs_t_soft_p = model.testp(images)
            outputs_d, outputs_soft_d, outputs_t_soft_d = model.testd(images)

            loss_p = error(outputs_p, labels_p)
            loss_d = error(outputs_d, labels_d)
            total_loss_p_loss += loss_p.item()
            total_loss_d_loss += loss_d.item()

            h1_prediction_p_o = torch.max(outputs_soft_p, 1)[1].to(device)
            h1_prediction_p_t = torch.max(outputs_t_soft_p, 1)[1].to(device)
            h1_prediction_d_o = torch.max(outputs_soft_d, 1)[1].to(device)
            h1_prediction_d_t = torch.max(outputs_t_soft_d, 1)[1].to(device)

            correct_p_o += (h1_prediction_p_o == labels_p).sum()
            correct_p_t += (h1_prediction_p_t == labels_p).sum()
            correct_d_o += (h1_prediction_d_o == labels_d).sum()
            correct_d_t += (h1_prediction_d_t == labels_d).sum()

            for x in range(len(labels_p)):
                if (h1_prediction_p_o[x] == labels_p[x]) and (h1_prediction_d_o[x] == labels_d[x]):
                    correct_test_o_combine += 1
                if (h1_prediction_p_t[x] == labels_p[x]) and (h1_prediction_d_t[x] == labels_d[x]):
                    correct_test_t_combine += 1

            total += len(labels_p)

    accuracy_p_o = correct_p_o * 100 / total if total > 0 else 0
    accuracy_p_t = correct_p_t * 100 / total if total > 0 else 0
    accuracy_d_o = correct_d_o * 100 / total if total > 0 else 0
    accuracy_d_t = correct_d_t * 100 / total if total > 0 else 0
    accuracy_o = correct_test_o_combine * 100 / total if total > 0 else 0
    accuracy_t = correct_test_t_combine * 100 / total if total > 0 else 0

    return {
        'accuracy_p_o': accuracy_p_o,
        'accuracy_p_t': accuracy_p_t,
        'accuracy_d_o': accuracy_d_o,
        'accuracy_d_t': accuracy_d_t,
        'accuracy_o': accuracy_o,
        'accuracy_t': accuracy_t,
        'total_loss': total_loss_p_loss + total_loss_d_loss,
    }


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    print("="*80)
    print("CL-ViT Training Script")
    print("="*80)

    # Device setup
    device = get_device(CONFIG['use_apple_silicon'])
    print(f"Device: {device}")

    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    elif device == 'mps':
        print("Using Apple Silicon GPU (Metal Performance Shaders)")
        print(f"PyTorch version: {torch.__version__}")
        print("Note: Ensure you're using native Python (not Rosetta)")
    else:
        print("WARNING: Training on CPU will be very slow!")

    # Create save directory
    os.makedirs(CONFIG['save_model_path'], exist_ok=True)
    print(f"Models will be saved to: {CONFIG['save_model_path']}")

    # Data augmentation transforms
    ori_train_transforms_2 = Compose([
        Resize(CONFIG['img_size'], CONFIG['img_size']),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0, p=1.0),
        CoarseDropout(p=0.5),
        Cutout(p=0.5),
    ], p=1.)

    ori_train_transforms_3 = Compose([
        Resize(CONFIG['img_size'], CONFIG['img_size']),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0, p=1.0),
        CoarseDropout(p=0.5),
        Cutout(p=0.5),
        ToTensorV2(p=1.0),
    ], p=1.)

    ori_valid_transforms = Compose([
        Resize(CONFIG['img_size'], CONFIG['img_size']),
        CenterCrop(CONFIG['img_size'], CONFIG['img_size'], p=1.),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0, p=1.0),
        ToTensorV2(p=1.0),
    ], p=1.)

    # Create datasets
    print("\nLoading datasets...")
    train_dataset = CustomDatasetForSLandSSL_SingleA(
        CONFIG['train_csv_path'],
        CONFIG['data_path'],
        transforms1=ori_train_transforms_2,
        transforms2=ori_train_transforms_3,
        img_size=CONFIG['img_size']
    )
    test_dataset1 = CustomDatasetFromImagesForalbumentation(
        CONFIG['test_seen_csv_path'],
        CONFIG['data_path'],
        transforms=ori_valid_transforms
    )
    test_dataset2 = CustomDatasetFromImagesForalbumentation(
        CONFIG['test_unseen_csv_path'],
        CONFIG['data_path'],
        transforms=ori_valid_transforms
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test seen dataset size: {len(test_dataset1)}")
    print(f"Test unseen dataset size: {len(test_dataset2)}")

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=False)
    test_loader1 = DataLoader(test_dataset1, batch_size=CONFIG['batch_size'], shuffle=False, drop_last=False)
    test_loader2 = DataLoader(test_dataset2, batch_size=CONFIG['batch_size'], shuffle=False, drop_last=False)

    # Create model
    print("\nCreating model...")
    model_name = "vit_base_patch16_224"
    base_model = timm.create_model(model_name, pretrained=False).to(device)

    model = Model_SL_SSL(
        base_model,
        CONFIG['num_plant'],
        CONFIG['num_disease'],
        CONFIG['num_rotation'],
        CONFIG['num_crop'],
        CONFIG['num_flip'],
        device
    )
    model.to(device)

    # Load pretrained ViT weights
    if CONFIG['use_pretrained_vit']:
        if os.path.exists(CONFIG['pretrained_vit_path']):
            print(f"Loading pretrained ViT weights from: {CONFIG['pretrained_vit_path']}")
            model.model.load_state_dict(torch.load(CONFIG['pretrained_vit_path']), strict=True)
        else:
            print(f"WARNING: Pretrained ViT weights not found at: {CONFIG['pretrained_vit_path']}")
            print("Training will proceed without pretrained weights.")

    # Setup optimizer
    parameters = list(model.parameters())
    error = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        parameters,
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay'],
        momentum=CONFIG['momentum']
    )

    # Load checkpoint if resuming
    start_epoch = 0
    if CONFIG['resume_training']:
        if CONFIG['checkpoint_model_path'] and os.path.exists(CONFIG['checkpoint_model_path']):
            print(f"Loading model checkpoint from: {CONFIG['checkpoint_model_path']}")
            model.load_state_dict(torch.load(CONFIG['checkpoint_model_path']), strict=True)
        if CONFIG['checkpoint_optimizer_path'] and os.path.exists(CONFIG['checkpoint_optimizer_path']):
            print(f"Loading optimizer checkpoint from: {CONFIG['checkpoint_optimizer_path']}")
            optimizer.load_state_dict(torch.load(CONFIG['checkpoint_optimizer_path']))
            # Extract epoch from filename if possible
            try:
                import re
                match = re.search(r'_(\d+)e_', CONFIG['checkpoint_model_path'])
                if match:
                    start_epoch = int(match.group(1))
            except:
                pass

    # Training loop
    print("\n" + "="*80)
    print(f"Starting training for {CONFIG['num_epochs']} epochs")
    print(f"Effective batch size: {CONFIG['iter_batch']} (gradient accumulation)")
    print(f"Learning rate: {CONFIG['learning_rate']}")
    print("="*80 + "\n")

    for epoch in range(start_epoch, CONFIG['num_epochs']):
        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']}")

        # Train
        train_metrics = train_one_epoch(model, train_loader, optimizer, error, device, CONFIG)

        # Print training metrics
        print(f"\nTraining Results:")
        print(f"  Unseen images: {train_metrics['unseen_count']}")
        print(f"  Plant accuracy: {train_metrics['accuracy_train_p']:.4f}%")
        print(f"  Disease accuracy: {train_metrics['accuracy_train_d']:.4f}%")
        print(f"  SSL rotation accuracy: {train_metrics['accuracy_ss1_p_train']:.4f}%")
        print(f"  SSL crop accuracy: {train_metrics['accuracy_ss2_p_train']:.4f}%")
        print(f"  SSL flip accuracy: {train_metrics['accuracy_ss3_p_train']:.4f}%")

        # Evaluate on seen test set
        print("\nEvaluating on seen test set...")
        seen_metrics = evaluate(model, test_loader1, error, device, "Seen Testing")
        print(f"Seen Test Results:")
        print(f"  Plant accuracy (method 1): {seen_metrics['accuracy_p_o']:.4f}%")
        print(f"  Disease accuracy (method 1): {seen_metrics['accuracy_d_o']:.4f}%")
        print(f"  Plant accuracy (method 2): {seen_metrics['accuracy_p_t']:.4f}%")
        print(f"  Disease accuracy (method 2): {seen_metrics['accuracy_d_t']:.4f}%")
        print(f"  Combined accuracy (method 1): {seen_metrics['accuracy_o']:.4f}%")
        print(f"  Combined accuracy (method 2): {seen_metrics['accuracy_t']:.4f}%")

        # Evaluate on unseen test set
        print("\nEvaluating on unseen test set...")
        unseen_metrics = evaluate(model, test_loader2, error, device, "Unseen Testing")
        print(f"Unseen Test Results:")
        print(f"  Plant accuracy (method 1): {unseen_metrics['accuracy_p_o']:.4f}%")
        print(f"  Disease accuracy (method 1): {unseen_metrics['accuracy_d_o']:.4f}%")
        print(f"  Plant accuracy (method 2): {unseen_metrics['accuracy_p_t']:.4f}%")
        print(f"  Disease accuracy (method 2): {unseen_metrics['accuracy_d_t']:.4f}%")
        print(f"  Combined accuracy (method 1): {unseen_metrics['accuracy_o']:.4f}%")
        print(f"  Combined accuracy (method 2): {unseen_metrics['accuracy_t']:.4f}%")

        # Save model
        if (epoch + 1) % CONFIG['save_every_n_epochs'] == 0:
            model_path = os.path.join(
                CONFIG['save_model_path'],
                f'{model_name}_{epoch+1}e_{train_metrics["accuracy_train_d"]:.4f}_{seen_metrics["accuracy_d_o"]:.4f}_model.pth'
            )
            opt_path = os.path.join(
                CONFIG['save_model_path'],
                f'{model_name}_{epoch+1}e_{train_metrics["accuracy_train_d"]:.4f}_{seen_metrics["accuracy_d_o"]:.4f}_opt.pth'
            )

            print(f"\nSaving model to: {model_path}")
            torch.save(model.state_dict(), model_path)
            print(f"Saving optimizer to: {opt_path}")
            torch.save(optimizer.state_dict(), opt_path)

        print("\n" + "="*80 + "\n")

    print("Training completed!")


if __name__ == "__main__":
    main()
