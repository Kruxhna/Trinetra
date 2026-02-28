"""
preprocess.py — Adaptive Preprocessing Pipeline for Project Trinetra.

Supports the DFDC (Deepfake Detection Challenge) dataset format:
  - Flat directory of .mp4 videos
  - metadata.json with {"filename.mp4": {"label": "REAL"/"FAKE", ...}}

Also supports a generic real/fake subdirectory layout.

Usage:
    python preprocess.py                          # uses config defaults
    python preprocess.py --src path/to/dfdc_dir   # custom source
"""

import argparse
import csv
import json
import os
import uuid
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

from config import (
    IMG_SIZE,
    SEQ_LEN,
    RAW_DATA_DIR,
    PROCESSED_DIR,
    VIDEO_EXTENSIONS,
    IMAGE_EXTENSIONS,
)

# ──────────────────────────────────────────────
#  MTCNN face detector  (uses GPU if available)
# ──────────────────────────────────────────────
import torch as _torch
_detect_device = "cuda" if _torch.cuda.is_available() else "cpu"
print(f"[INFO] MTCNN running on: {_detect_device.upper()}")
detector = MTCNN(
    image_size=IMG_SIZE,
    margin=40,
    keep_all=True,          # detect multiple faces per frame
    post_process=False,     # return PIL-compatible uint8 images
    device=_detect_device,
)

# ──────────────────────────────────────────────
#  Albumentations augmentation pipeline
# ──────────────────────────────────────────────
augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=10, p=0.3, border_mode=cv2.BORDER_REFLECT_101),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.4),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    A.ImageCompression(quality_range=(70, 95), p=0.3),
])


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def sample_video_frames(video_path: str, n_frames: int = SEQ_LEN) -> list[np.ndarray]:
    """Uniformly sample `n_frames` RGB frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def batch_extract_faces(
    frames_rgb: list[np.ndarray],
) -> list[list[np.ndarray]]:
    """
    Run MTCNN on ALL frames in a single GPU forward pass.
    Returns one list of face-crops per frame.
    Produces identical crops to single-frame detect — zero accuracy impact.
    """
    pil_frames = [Image.fromarray(f) for f in frames_rgb]
    boxes_batch, probs_batch = detector.detect(pil_frames)  # one batched GPU call

    result: list[list[np.ndarray]] = []
    for frame_rgb, boxes, probs in zip(frames_rgb, boxes_batch, probs_batch):
        if boxes is None or probs is None:
            result.append([])
            continue
        h, w = frame_rgb.shape[:2]
        faces = []
        for box, prob in zip(boxes, probs):
            if prob < 0.90:
                continue
            x1, y1, x2, y2 = [int(b) for b in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            crop = frame_rgb[y1:y2, x1:x2]
            crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
            faces.append(crop)
        result.append(faces)
    return result


def augment_and_save(face_rgb: np.ndarray, save_path: str) -> None:
    """Apply augmentations and save the face crop to disk."""
    augmented = augment(image=face_rgb)["image"]
    img = Image.fromarray(augmented)
    img.save(save_path)


# ──────────────────────────────────────────────
#  Dataset discovery  (DFDC or generic)
# ──────────────────────────────────────────────

def discover_files(src_dir: str) -> list[tuple[str, int, str]]:
    """
    Returns list of (filepath, label_int, label_name).
    
    Supports two layouts:
      1. DFDC: flat dir with metadata.json  →  reads labels from JSON
      2. Generic: src_dir/real/ and src_dir/fake/ subdirs
    """
    meta_path = os.path.join(src_dir, "metadata.json")

    if os.path.isfile(meta_path):
        # ─── DFDC format ───
        print(f"[INFO] Detected DFDC format (metadata.json found)")
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        files = []
        for filename, info in metadata.items():
            filepath = os.path.join(src_dir, filename)
            if not os.path.isfile(filepath):
                continue
            label_str = info.get("label", "").upper()
            label = 0 if label_str == "REAL" else 1
            label_name = "real" if label == 0 else "fake"
            files.append((filepath, label, label_name))

        print(f"[INFO] Found {len(files)} entries in metadata.json "
              f"({sum(1 for _, l, _ in files if l == 0)} real, "
              f"{sum(1 for _, l, _ in files if l == 1)} fake)")
        return files

    else:
        # ─── Generic real/fake subdirectory format ───
        print(f"[INFO] Using generic real/fake subdirectory layout")
        files = []
        for label_name in ("real", "fake"):
            label_dir = os.path.join(src_dir, label_name)
            if not os.path.isdir(label_dir):
                print(f"[WARN] Directory not found, skipping: {label_dir}")
                continue
            label = 0 if label_name == "real" else 1
            for fname in os.listdir(label_dir):
                ext = Path(fname).suffix.lower()
                if ext in VIDEO_EXTENSIONS or ext in IMAGE_EXTENSIONS:
                    files.append((os.path.join(label_dir, fname), label, label_name))
        print(f"[INFO] Found {len(files)} files")
        return files


# ──────────────────────────────────────────────
#  Main processing loop
# ──────────────────────────────────────────────

def process_dataset(src_dir: str, dst_dir: str) -> None:
    """Walk the source directory, process each file, and write metadata.csv."""

    os.makedirs(dst_dir, exist_ok=True)
    metadata_path = os.path.join(dst_dir, "metadata.csv")

    all_files = discover_files(src_dir)
    if not all_files:
        print("[ERROR] No files found to process. Check your --src path.")
        return

    with open(metadata_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "file_path", "label", "source_file", "is_sequence",
            "sequence_id", "frame_index",
        ])

        saved_count = 0
        skipped_count = 0

        for filepath, label, label_name in tqdm(all_files, desc="Processing"):
            stem = Path(filepath).stem
            ext = Path(filepath).suffix.lower()
            out_subdir = os.path.join(dst_dir, label_name)
            os.makedirs(out_subdir, exist_ok=True)

            # ─── Video path ───
            if ext in VIDEO_EXTENSIONS:
                frames = sample_video_frames(filepath, SEQ_LEN)
                if not frames:
                    skipped_count += 1
                    continue

                seq_id = uuid.uuid4().hex[:12]
                seq_face_count = 0
                # One batched GPU call for all frames in this video
                faces_per_frame = batch_extract_faces(frames)
                for frame_idx, faces in enumerate(faces_per_frame):
                    for face_idx, face in enumerate(faces):
                        fname_out = f"{stem}_frame{frame_idx}_face{face_idx}.png"
                        save_path = os.path.join(out_subdir, fname_out)
                        augment_and_save(face, save_path)

                        rel_path = os.path.relpath(save_path, dst_dir)
                        writer.writerow([
                            rel_path, label, os.path.basename(filepath),
                            True, seq_id, frame_idx,
                        ])
                        seq_face_count += 1
                        saved_count += 1

                if seq_face_count == 0:
                    skipped_count += 1

            # ─── Image path ───
            elif ext in IMAGE_EXTENSIONS:
                img = cv2.imread(filepath)
                if img is None:
                    skipped_count += 1
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                faces = extract_faces(img_rgb)

                if not faces:
                    skipped_count += 1
                    continue

                for face_idx, face in enumerate(faces):
                    fname_out = f"{stem}_frame0_face{face_idx}.png"
                    save_path = os.path.join(out_subdir, fname_out)
                    augment_and_save(face, save_path)

                    rel_path = os.path.relpath(save_path, dst_dir)
                    writer.writerow([
                        rel_path, label, os.path.basename(filepath),
                        False, None, 0,
                    ])
                    saved_count += 1

    print(f"\n{'='*50}")
    print(f"  Preprocessing complete!")
    print(f"  Saved   : {saved_count} face crops")
    print(f"  Skipped : {skipped_count} files (no faces / unreadable)")
    print(f"  Output  : {dst_dir}")
    print(f"  Ledger  : {metadata_path}")
    print(f"{'='*50}")


# ──────────────────────────────────────────────
#  CLI entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trinetra Preprocessing Pipeline")
    parser.add_argument("--src", type=str, default=RAW_DATA_DIR,
                        help="Path to raw dataset (DFDC dir with metadata.json, "
                             "or dir with real/ and fake/ subdirs)")
    parser.add_argument("--dst", type=str, default=PROCESSED_DIR,
                        help="Output directory for processed face crops")
    args = parser.parse_args()

    process_dataset(args.src, args.dst)
