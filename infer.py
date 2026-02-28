"""
infer.py — Explainable Inference Pipeline for Project Trinetra.

Provides:
  • GradCAM class           – spatial artifact localisation via last EfficientNet block
  • run_inference()         – master orchestrator (image / video routing)
  • InferenceResult         – structured dataclass returned to callers (UI or CLI)

Usage (standalone CLI):
    python infer.py --input "path/to/file.mp4"
    python infer.py --input "path/to/face.jpg" --checkpoint checkpoints/best_model.pt
"""

import argparse
import os
import sys
import time
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import (
    CHECKPOINT_DIR,
    DEVICE,
    IMAGE_EXTENSIONS,
    IMG_SIZE,
    SEQ_LEN,
    VIDEO_EXTENSIONS,
)
from model import DeepfakeDetector


# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


# ──────────────────────────────────────────────
#  Result dataclass
# ──────────────────────────────────────────────

@dataclass
class InferenceResult:
    """Structured output returned by run_inference()."""
    fake_probability: float                     # 0.0 – 1.0
    label: str                                  # "FAKE" or "REAL"
    face_crop: Image.Image | None = None        # Detected face (PIL RGB)
    gradcam_overlay: Image.Image | None = None  # Heatmap blended onto face
    per_frame_scores: list[float] | None = None # Per-frame fake% (video only)
    forensic_log: dict = field(default_factory=dict)


# ──────────────────────────────────────────────
#  Grad-CAM
# ──────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for EfficientNet-B4.

    Hooks into the LAST feature block (model.features[-1]) to capture
    activations and gradients, then produces a spatial heatmap.
    """

    def __init__(self, model: DeepfakeDetector):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

        # Register hooks on the last conv block
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self._fwd_hook)
        target_layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self._activations = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    @torch.enable_grad()
    def generate(self, frame_tensor: torch.Tensor) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for a single frame.

        Parameters
        ----------
        frame_tensor : (1, C, H, W)  — preprocessed, on DEVICE

        Returns
        -------
        heatmap : np.ndarray of shape (H_feat, W_feat), values in [0, 1]
        """
        self.model.eval()
        frame_tensor = frame_tensor.requires_grad_(True)

        # Forward through spatial backbone only (single-frame path)
        features = self.model.features(frame_tensor)
        pooled = self.model.pool(features)
        pooled = torch.flatten(pooled, 1)
        logit = self.model.fc_static(self.model.dropout(pooled))  # (1, 1)

        # Backward
        self.model.zero_grad()
        logit.backward(retain_graph=False)

        # Weighted combination
        grads = self._gradients          # (1, C, h, w)
        acts = self._activations         # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


# ──────────────────────────────────────────────
#  Heatmap overlay
# ──────────────────────────────────────────────

def overlay_heatmap(face_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """
    Blend a Grad-CAM heatmap onto the original face crop.

    Parameters
    ----------
    face_rgb  : (H, W, 3) uint8 RGB
    heatmap   : (h, w) float32 in [0, 1]
    alpha     : blending factor

    Returns
    -------
    PIL.Image — blended overlay
    """
    h, w = face_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colormap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
    blended = np.uint8(alpha * colormap_rgb + (1 - alpha) * face_rgb)
    return Image.fromarray(blended)


# ──────────────────────────────────────────────
#  Frame sampling
# ──────────────────────────────────────────────

def sample_frames(video_path: str, n_frames: int) -> list[np.ndarray]:
    """Uniformly sample n_frames RGB frames from the video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError("Video has no frames.")

    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


# ──────────────────────────────────────────────
#  Face detection helpers
# ──────────────────────────────────────────────

def _load_mtcnn():
    try:
        from facenet_pytorch import MTCNN
        return MTCNN(
            keep_all=False,
            device=DEVICE,
            post_process=False,
            image_size=IMG_SIZE,
            margin=20,
        )
    except ImportError:
        warnings.warn(
            "facenet-pytorch not installed — using full-frame fallback. "
            "Install with: pip install facenet-pytorch"
        )
        return None


def _crop_face(frame_rgb: np.ndarray, mtcnn) -> np.ndarray | None:
    """Return face crop (H, W, 3) or None."""
    pil = Image.fromarray(frame_rgb)
    box, prob = mtcnn.detect(pil)
    if box is None or prob[0] is None or prob[0] < 0.90:
        return None
    x1, y1, x2, y2 = [int(v) for v in box[0]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_rgb.shape[1], x2), min(frame_rgb.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_rgb[y1:y2, x1:x2]


# ──────────────────────────────────────────────
#  Master inference function
# ──────────────────────────────────────────────

def run_inference(
    file_path: str,
    checkpoint_path: str | None = None,
    *,
    _model_cache: dict = {},
) -> InferenceResult:
    """
    Run full explainable inference on an image or video file.

    Parameters
    ----------
    file_path        : path to image (.jpg/.png) or video (.mp4/.avi/…)
    checkpoint_path  : path to .pt checkpoint (default: checkpoints/best_model.pt)

    Returns
    -------
    InferenceResult with all forensic fields populated
    """
    t_start = time.perf_counter()

    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    ext = os.path.splitext(file_path)[1].lower()
    is_image = ext in IMAGE_EXTENSIONS
    is_video = ext in VIDEO_EXTENSIONS
    if not is_image and not is_video:
        raise ValueError(f"Unsupported file extension: {ext}")

    # ── Load model (cached) ──
    if "model" not in _model_cache or _model_cache.get("ckpt") != checkpoint_path:
        model = DeepfakeDetector().to(DEVICE)
        ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.eval()
        _model_cache["model"] = model
        _model_cache["ckpt"] = checkpoint_path
        _model_cache["gradcam"] = GradCAM(model)
    model = _model_cache["model"]
    gradcam = _model_cache["gradcam"]

    # ── Load MTCNN (cached) ──
    if "mtcnn" not in _model_cache:
        _model_cache["mtcnn"] = _load_mtcnn()
    mtcnn = _model_cache["mtcnn"]

    # ── Read frames ──
    if is_image:
        raw = cv2.imread(file_path)
        if raw is None:
            raise IOError(f"Cannot read image: {file_path}")
        raw_frames = [cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)]
    else:
        raw_frames = sample_frames(file_path, SEQ_LEN)
        if len(raw_frames) == 0:
            raise ValueError("No frames could be extracted from video.")

    # ── Face crop (use first detected face for display) ──
    face_crop_rgb = None
    processed_frames = []
    for frame in raw_frames:
        crop = None
        if mtcnn is not None:
            crop = _crop_face(frame, mtcnn)
        if crop is None:
            crop = frame  # fallback to full frame
        if face_crop_rgb is None:
            face_crop_rgb = crop.copy()  # keep the first face for Grad-CAM display
        processed_frames.append(crop)

    face_tensor_dims = list(_transform(processed_frames[0]).shape)  # (C, H, W)

    # ── Per-frame scoring (for temporal anomaly plot) ──
    per_frame_scores = None
    if is_video and len(processed_frames) > 1:
        per_frame_scores = []
        for crop in processed_frames:
            t = _transform(crop).unsqueeze(0).to(DEVICE)  # (1, C, H, W)
            with torch.no_grad():
                # Single-frame path: wrap as (1, 1, C, H, W)
                single_input = t.unsqueeze(1)  # (1, 1, C, H, W)
                logit = model(single_input)
                prob = torch.sigmoid(logit).item()
            per_frame_scores.append(round(prob * 100, 2))

    # ── Grad-CAM on first face ──
    first_tensor = _transform(processed_frames[0]).unsqueeze(0).to(DEVICE)
    heatmap = gradcam.generate(first_tensor)
    gradcam_overlay = overlay_heatmap(face_crop_rgb, heatmap)
    face_pil = Image.fromarray(face_crop_rgb)

    # ── Full model prediction ──
    model.eval()
    with torch.no_grad():
        if is_image:
            full_input = first_tensor.unsqueeze(1)  # (1, 1, C, H, W)
        else:
            seq_tensors = [_transform(c).to(DEVICE) for c in processed_frames]
            # Pad to SEQ_LEN if needed
            while len(seq_tensors) < SEQ_LEN:
                seq_tensors.append(torch.zeros_like(seq_tensors[0]))
            seq_tensors = seq_tensors[:SEQ_LEN]
            full_input = torch.stack(seq_tensors).unsqueeze(0)  # (1, T, C, H, W)

        logit = model(full_input)
        fake_prob = torch.sigmoid(logit).item()

    label = "FAKE" if fake_prob >= 0.5 else "REAL"
    t_end = time.perf_counter()
    latency_ms = round((t_end - t_start) * 1000, 2)

    forensic_log = {
        "inference_latency_ms": latency_ms,
        "face_tensor_dims": face_tensor_dims,
        "classification_label": label,
    }

    return InferenceResult(
        fake_probability=round(fake_prob, 6),
        label=label,
        face_crop=face_pil,
        gradcam_overlay=gradcam_overlay,
        per_frame_scores=per_frame_scores,
        forensic_log=forensic_log,
    )


# ──────────────────────────────────────────────
#  CLI entry point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Trinetra — Explainable Deepfake Inference")
    parser.add_argument("--input", required=True, help="Path to image or video file")
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(CHECKPOINT_DIR, "best_model.pt"),
        help="Path to model checkpoint",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"[ERROR] File not found: {args.input}")
    if not os.path.isfile(args.checkpoint):
        sys.exit(f"[ERROR] Checkpoint not found: {args.checkpoint}")

    result = run_inference(args.input, args.checkpoint)

    print(f"\n{'='*60}")
    print(f"  VERDICT : {'🔴' if result.label == 'FAKE' else '🟢'} {result.label}")
    print(f"  Fake %  : {result.fake_probability * 100:.2f}%")
    print(f"  Latency : {result.forensic_log['inference_latency_ms']} ms")
    if result.per_frame_scores:
        print(f"  Frames  : {result.per_frame_scores}")
    print(f"{'='*60}\n")

    import json
    print("Forensic Triage Log:")
    print(json.dumps(result.forensic_log, indent=2))


if __name__ == "__main__":
    main()
