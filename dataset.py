"""
dataset.py — PyTorch Dataset and DataLoader for Project Trinetra.

Reads from the metadata.csv ledger produced by preprocess.py.
Handles two sample types:
  • Sequences (video):  (SEQ_LEN, C, H, W) tensors
  • Static images:      (1, C, H, W)  tensors

A custom collate_fn splits each batch into sequence and static sub-batches,
keeping shapes consistent and avoiding padding waste.

All data is loaded lazily from disk — nothing is held in RAM.
"""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import (
    BATCH_SIZE,
    IMG_SIZE,
    METADATA_CSV,
    NUM_WORKERS,
    PROCESSED_DIR,
    SEQ_LEN,
)

# ──────────────────────────────────────────────
#  Transforms  (no augmentation here — that was done at save-time)
# ──────────────────────────────────────────────
_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # ImageNet stats
        std=[0.229, 0.224, 0.225],
    ),
])


# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────

class DeepfakeDataset(Dataset):
    """
    Each item is either:
      • A *sequence* sample  → dict with tensor (SEQ_LEN, C, H, W), label, is_sequence=True
      • A *static* sample    → dict with tensor (1, C, H, W),       label, is_sequence=False

    The dataset first groups rows by sequence_id so that all 10 frames
    of a video are returned as a single sample.
    """

    def __init__(
        self,
        metadata_csv: str = METADATA_CSV,
        processed_dir: str = PROCESSED_DIR,
        transform=None,
    ):
        self.processed_dir = processed_dir
        self.transform = transform or _transform

        df = pd.read_csv(metadata_csv)

        self.samples: list[dict] = []

        # ── Group video sequences by sequence_id ──
        seq_df = df[df["is_sequence"] == True]  # noqa: E712
        if not seq_df.empty:
            for seq_id, group in seq_df.groupby("sequence_id"):
                group = group.sort_values("frame_index")
                paths = group["file_path"].tolist()
                label = int(group["label"].iloc[0])
                self.samples.append({
                    "paths": paths,
                    "label": label,
                    "is_sequence": True,
                })

        # ── Static images are individual samples ──
        static_df = df[df["is_sequence"] == False]  # noqa: E712
        for _, row in static_df.iterrows():
            self.samples.append({
                "paths": [row["file_path"]],
                "label": int(row["label"]),
                "is_sequence": False,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        frames = []
        for p in sample["paths"]:
            full_path = os.path.join(self.processed_dir, p)
            img = Image.open(full_path).convert("RGB")
            frames.append(self.transform(img))

        # Stack: (T, C, H, W)  where T = SEQ_LEN or 1
        tensor = torch.stack(frames, dim=0)

        # Truncate or pad sequences to exactly SEQ_LEN
        if sample["is_sequence"]:
            if tensor.shape[0] > SEQ_LEN:
                # Trim overlong sequences (e.g. 20 frames when SEQ_LEN=10)
                tensor = tensor[:SEQ_LEN]
            elif tensor.shape[0] < SEQ_LEN:
                # Pad short sequences (e.g. fewer faces detected)
                pad = torch.zeros(
                    SEQ_LEN - tensor.shape[0], *tensor.shape[1:],
                    dtype=tensor.dtype,
                )
                tensor = torch.cat([tensor, pad], dim=0)

        return {
            "frames": tensor,                       # (T, C, H, W)
            "label": torch.tensor(sample["label"], dtype=torch.float32),
            "is_sequence": sample["is_sequence"],
        }


# ──────────────────────────────────────────────
#  Custom collate function
# ──────────────────────────────────────────────

def collate_fn(batch: list[dict]) -> dict:
    """
    Splits the batch into two sub-batches (sequences and statics) so that
    tensors within each group share the same temporal dimension.

    Returns a dict with keys:
      seq_frames   : (B_seq, SEQ_LEN, C, H, W) or None
      seq_labels   : (B_seq,) or None
      static_frames: (B_static, 1, C, H, W) or None
      static_labels: (B_static,) or None
    """
    seq_frames, seq_labels = [], []
    static_frames, static_labels = [], []

    for item in batch:
        if item["is_sequence"]:
            seq_frames.append(item["frames"])
            seq_labels.append(item["label"])
        else:
            static_frames.append(item["frames"])
            static_labels.append(item["label"])

    result = {
        "seq_frames": torch.stack(seq_frames) if seq_frames else None,
        "seq_labels": torch.stack(seq_labels) if seq_labels else None,
        "static_frames": torch.stack(static_frames) if static_frames else None,
        "static_labels": torch.stack(static_labels) if static_labels else None,
    }
    return result


# ──────────────────────────────────────────────
#  Convenience builder
# ──────────────────────────────────────────────

def build_dataloaders(
    train_indices: list[int],
    val_indices: list[int],
    metadata_csv: str = METADATA_CSV,
    processed_dir: str = PROCESSED_DIR,
) -> tuple[DataLoader, DataLoader]:
    """Return train and val DataLoaders from pre-computed index splits."""

    full_dataset = DeepfakeDataset(metadata_csv, processed_dir)

    train_subset = torch.utils.data.Subset(full_dataset, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader
