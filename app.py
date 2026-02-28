"""
app.py — Trinetra Verdict Presentation Layer.

Minimal Gradio Blocks UI focused on forensic explainability.
Run with:  python app.py
"""

import json
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from infer import run_inference, InferenceResult
from config import CHECKPOINT_DIR


# ──────────────────────────────────────────────
#  Temporal Anomaly Plot
# ──────────────────────────────────────────────

def _build_temporal_plot(scores: list[float] | None):
    """Return a matplotlib Figure or None if no temporal data."""
    if scores is None or len(scores) <= 1:
        return None

    fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    x = np.arange(1, len(scores) + 1)
    y = np.array(scores)

    # Color the line red above 50%, green below
    ax.plot(x, y, color="#f85149", linewidth=2, marker="o",
            markersize=6, markerfacecolor="#f85149", markeredgecolor="white",
            markeredgewidth=1, zorder=3)
    ax.axhline(y=50, color="#8b949e", linestyle="--", linewidth=1,
               alpha=0.6, label="Decision boundary")
    ax.fill_between(x, y, 50, where=(y >= 50),
                    color="#f85149", alpha=0.15, interpolate=True)
    ax.fill_between(x, y, 50, where=(y < 50),
                    color="#3fb950", alpha=0.15, interpolate=True)

    ax.set_xlabel("Frame Index", color="#c9d1d9", fontsize=10)
    ax.set_ylabel("Manipulation Confidence (%)", color="#c9d1d9", fontsize=10)
    ax.set_title("Temporal Anomaly Distribution", color="#e6edf3",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(0.5, len(scores) + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.tick_params(colors="#8b949e", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#30363d")
    ax.spines["left"].set_color("#30363d")
    ax.legend(loc="upper right", fontsize=8, facecolor="#0d1117",
              edgecolor="#30363d", labelcolor="#8b949e")
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────
#  Inference callback
# ──────────────────────────────────────────────

def analyze(file_obj):
    """Gradio callback — receives uploaded file, returns all UI components."""
    if file_obj is None:
        return (
            "⚠️  No file uploaded.",
            None,
            None,
            {},
        )

    file_path = file_obj if isinstance(file_obj, str) else file_obj.name
    ckpt = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    if not os.path.isfile(ckpt):
        return (
            "❌  Checkpoint not found at: " + ckpt,
            None,
            None,
            {"error": "best_model.pt missing"},
        )

    try:
        result: InferenceResult = run_inference(file_path, ckpt)
    except Exception as e:
        return (
            f"❌  Inference failed: {e}",
            None,
            None,
            {"error": str(e)},
        )

    # ── Probability text ──
    pct = result.fake_probability * 100
    if result.label == "FAKE":
        prob_text = f"🔴  FAKE — {pct:.2f}% manipulation probability"
    else:
        prob_text = f"🟢  REAL — {100 - pct:.2f}% authenticity confidence"

    # ── Temporal plot ──
    temporal_fig = _build_temporal_plot(result.per_frame_scores)

    # ── Forensic log ──
    forensic = result.forensic_log

    return (
        prob_text,
        result.gradcam_overlay,
        temporal_fig,
        forensic,
    )


# ──────────────────────────────────────────────
#  Gradio Interface
# ──────────────────────────────────────────────

_CSS = """
.gradio-container { max-width: 860px !important; }
#verdict-text textarea {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    text-align: center !important;
    background: #161b22 !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    padding: 14px !important;
}
#forensic-json { font-family: 'JetBrains Mono', 'Fira Code', monospace !important; }
"""

def create_ui():
    with gr.Blocks(
        title="Trinetra — Deepfake Forensic Analyzer",
        theme=gr.themes.Base(
            primary_hue="red",
            neutral_hue="gray",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=_CSS,
    ) as app:
        gr.Markdown(
            "## 🔬  TRINETRA  —  Deepfake Forensic Analyzer\n"
            "Upload an image or video. The system returns a manipulation verdict "
            "with Grad-CAM spatial evidence and temporal analysis.",
        )

        with gr.Row():
            file_input = gr.File(
                label="Upload Image or Video",
                file_types=["image", "video"],
                type="filepath",
            )

        analyse_btn = gr.Button("⚡ Analyze", variant="primary", size="lg")

        # ── Output panels ──
        verdict_box = gr.Textbox(
            label="Absolute Probability",
            interactive=False,
            elem_id="verdict-text",
        )

        with gr.Row():
            gradcam_img = gr.Image(
                label="Grad-CAM Heatmap",
                type="pil",
                interactive=False,
            )
            temporal_plot = gr.Plot(
                label="Temporal Anomaly Plot",
            )

        forensic_json = gr.JSON(
            label="Forensic Triage Log",
            elem_id="forensic-json",
        )

        # ── Wire callback ──
        analyse_btn.click(
            fn=analyze,
            inputs=[file_input],
            outputs=[verdict_box, gradcam_img, temporal_plot, forensic_json],
        )

        gr.Markdown(
            "<center style='color:#8b949e;font-size:0.8rem;'>"
            "Project Trinetra · EfficientNet-B4 + LSTM · Grad-CAM Explainability"
            "</center>"
        )

    return app


# ──────────────────────────────────────────────
#  Entry
# ──────────────────────────────────────────────

if __name__ == "__main__":
    app = create_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
    )
