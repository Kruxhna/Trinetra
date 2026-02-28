"""
train.py — Training loop for Project Trinetra.

Hardware-aware optimizations for RTX 4060 (8 GB VRAM):
  • Mixed precision   (torch.amp)
  • Gradient accumulation  (simulate large batches)
  • Epoch checkpointing    (resume on crash)
  • ReduceLROnPlateau scheduler

Usage:
    python train.py
    python train.py --resume              # auto-resume from latest checkpoint
    python train.py --metadata path.csv   # custom metadata path
"""

import argparse
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import (
    ACCUM_STEPS,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DEVICE,
    EPOCHS,
    LR,
    METADATA_CSV,
    PROCESSED_DIR,
    RANDOM_SEED,
    VAL_SPLIT,
    WEIGHT_DECAY,
)
from dataset import DeepfakeDataset, build_dataloaders
from model import DeepfakeDetector


# ──────────────────────────────────────────────
#  Checkpoint helpers
# ──────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    epoch: int,
    best_val_loss: float,
    path: str,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
    }, path)
    print(f"  💾 Checkpoint saved → {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
) -> tuple[int, float]:
    """Returns (start_epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    scaler.load_state_dict(ckpt["scaler_state_dict"])
    print(f"  ✅ Resumed from {path}  (epoch {ckpt['epoch']+1})")
    return ckpt["epoch"] + 1, ckpt["best_val_loss"]


def find_latest_checkpoint(ckpt_dir: str) -> str | None:
    if not os.path.isdir(ckpt_dir):
        return None
    ckpts = sorted(
        [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")],
        key=lambda f: os.path.getmtime(os.path.join(ckpt_dir, f)),
    )
    return os.path.join(ckpt_dir, ckpts[-1]) if ckpts else None


# ──────────────────────────────────────────────
#  Sub-batch forward helper
# ──────────────────────────────────────────────

def forward_subbatch(
    model: nn.Module,
    frames: torch.Tensor | None,
    labels: torch.Tensor | None,
    criterion: nn.Module,
) -> tuple[torch.Tensor | None, int, int]:
    """
    Run forward + loss for one sub-batch (either sequence or static).
    Returns (loss, correct_count, total_count).
    """
    if frames is None:
        return None, 0, 0

    frames = frames.to(DEVICE, non_blocking=True)
    labels = labels.to(DEVICE, non_blocking=True)

    with autocast(device_type="cuda"):
        logits = model(frames)            # (B, 1)
        loss = criterion(logits.squeeze(1), labels)

    preds = (torch.sigmoid(logits.squeeze(1)) >= 0.5).float()
    correct = (preds == labels).sum().item()
    return loss, int(correct), len(labels)


# ──────────────────────────────────────────────
#  Training epoch
# ──────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
) -> tuple[float, float]:
    """Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(tqdm(loader, desc="  Train", leave=False)):
        # Process both sub-batches (sequences + statics) from the collate_fn
        loss_total = torch.tensor(0.0, device=DEVICE)

        for key_frames, key_labels in [
            ("seq_frames", "seq_labels"),
            ("static_frames", "static_labels"),
        ]:
            loss, correct, count = forward_subbatch(
                model, batch[key_frames], batch[key_labels], criterion,
            )
            if loss is not None:
                loss_total = loss_total + loss
                total_correct += correct
                total_samples += count

        # Scale loss for gradient accumulation
        scaled_loss = loss_total / ACCUM_STEPS
        scaler.scale(scaled_loss).backward()

        running_loss += loss_total.item()

        # Step optimizer every ACCUM_STEPS micro-batches
        if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    avg_loss = running_loss / max(len(loader), 1)
    accuracy = total_correct / max(total_samples, 1)
    return avg_loss, accuracy


# ──────────────────────────────────────────────
#  Validation epoch
# ──────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Returns (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in tqdm(loader, desc="  Val  ", leave=False):
        for key_frames, key_labels in [
            ("seq_frames", "seq_labels"),
            ("static_frames", "static_labels"),
        ]:
            frames = batch[key_frames]
            labels = batch[key_labels]
            if frames is None:
                continue

            frames = frames.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with autocast(device_type="cuda"):
                logits = model(frames)
                loss = criterion(logits.squeeze(1), labels)

            running_loss += loss.item()
            preds = (torch.sigmoid(logits.squeeze(1)) >= 0.5).float()
            total_correct += (preds == labels).sum().item()
            total_samples += len(labels)

    avg_loss = running_loss / max(len(loader), 1)
    accuracy = total_correct / max(total_samples, 1)
    return avg_loss, accuracy


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────

def main(args):
    print("=" * 60)
    print("  Project Trinetra — Training")
    print(f"  Device    : {DEVICE}")
    print(f"  Batch     : {BATCH_SIZE}  ×  {ACCUM_STEPS} accum  =  {BATCH_SIZE * ACCUM_STEPS} effective")
    print(f"  Epochs    : {EPOCHS}")
    print(f"  LR        : {LR}")
    print("=" * 60)

    # ── 1. Data split ──
    metadata_csv = args.metadata
    full_ds = DeepfakeDataset(metadata_csv, PROCESSED_DIR)
    labels = [s["label"] for s in full_ds.samples]

    train_idx, val_idx = train_test_split(
        list(range(len(full_ds))),
        test_size=VAL_SPLIT,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    print(f"  Train samples: {len(train_idx)}   Val samples: {len(val_idx)}")

    train_loader, val_loader = build_dataloaders(
        train_idx, val_idx, metadata_csv, PROCESSED_DIR,
    )

    # ── 2. Model, optimizer, scheduler, scaler ──
    model = DeepfakeDetector().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()

    # Only optimize parameters that require grad
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, verbose=True)
    scaler = GradScaler()

    # ── 3. Resume from checkpoint ──
    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume:
        latest = find_latest_checkpoint(CHECKPOINT_DIR)
        if latest:
            start_epoch, best_val_loss = load_checkpoint(
                latest, model, optimizer, scheduler, scaler,
            )
        else:
            print("  ⚠ No checkpoint found, starting from scratch.")

    # ── 4. Training loop ──
    for epoch in range(start_epoch, EPOCHS):
        t0 = time.time()
        print(f"\n{'─'*60}")
        print(f"  Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'─'*60}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler,
        )
        val_loss, val_acc = validate(model, val_loader, criterion)
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  Train Loss: {train_loss:.4f}  |  Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f}  |  Acc: {val_acc:.4f}")
        print(f"  LR: {current_lr:.2e}  |  Time: {elapsed:.1f}s")

        # ── Save checkpoint every epoch ──
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch + 1:03d}.pt")
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_loss, ckpt_path)

        # ── Track best model ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_loss, best_path)
            print(f"  ⭐ New best val loss: {best_val_loss:.4f}")

    print(f"\n{'='*60}")
    print(f"  Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"  Checkpoints → {CHECKPOINT_DIR}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trinetra Training Loop")
    parser.add_argument(
        "--metadata", type=str, default=METADATA_CSV,
        help="Path to metadata.csv from preprocessing",
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Resume from the latest checkpoint in CHECKPOINT_DIR",
    )
    args = parser.parse_args()
    main(args)
