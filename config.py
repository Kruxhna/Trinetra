"""
config.py — Centralized configuration for Project Trinetra.
All hyperparameters, paths, and hardware constraints in one place.
"""

import os
import torch

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = r"D:\download\dfdc_train_part_12\dfdc_train_part_12"  # DFDC dataset path
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_data")   # output of preprocess.py
METADATA_CSV = os.path.join(PROCESSED_DIR, "metadata.csv")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

# ──────────────────────────────────────────────
#  Preprocessing
# ──────────────────────────────────────────────
IMG_SIZE = 380                     # EfficientNet-B4 native resolution
SEQ_LEN = 10                      # Frames sampled per video
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ──────────────────────────────────────────────
#  Model
# ──────────────────────────────────────────────
EFFICIENTNET_FEATURE_DIM = 1792   # EfficientNet-B4 output features
LSTM_HIDDEN = 512
LSTM_LAYERS = 1
FREEZE_BLOCKS = 5                 # Freeze first N EfficientNet blocks
DROPOUT = 0.3

# ──────────────────────────────────────────────
#  Training  (tuned for RTX 4060 8 GB VRAM)
# ──────────────────────────────────────────────
BATCH_SIZE = 4                    # Real micro-batch size
ACCUM_STEPS = 8                   # Effective batch = BATCH_SIZE * ACCUM_STEPS = 32
EPOCHS = 20
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4                   # Safe for i7-13650HX (14 cores) + 24 GB RAM on Windows
VAL_SPLIT = 0.2                   # 80/20 train/val
RANDOM_SEED = 42

# ──────────────────────────────────────────────
#  Device
# ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
