import os
import numpy as np
import torch
import gradio as gr

from src.models import build_model
from src.xai_explain import generate_xai_panel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = os.environ.get("MODEL_CKPT", "results/checkpoints/h_convnext_swin_fold0_best.pt")

MODEL = build_model("h_convnext_swin", num_classes=4, pretrained=False, fusion="gated").to(DEVICE)
if os.path.exists(CKPT_PATH):
    MODEL.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    WEIGHTS_LOADED = True
else:
    WEIGHTS_LOADED = False


def analyze_mri(image: np.ndarray):
    if image is None:
        return None, None, {}, "Please upload an axial/coronal/sagittal brain MRI scan."
    res = generate_xai_panel(MODEL, "h_convnext_swin", image, DEVICE)
    entropy = -sum(p * np.log(p + 1e-9) for p in res["probs"].values()) / np.log(4)
    triage = (
        "HIGH CONFIDENCE — Routine Radiologist Verification"
        if res["confidence"] >= 0.85
        else "UNCERTAIN — Priority Senior Radiologist Review Recommended"
    )
    lines = [
        f"**Predicted Class:** {res['pred_class'].upper()} ({res['confidence']*100:.2f}%)",
        f"**Normalized Uncertainty (Entropy):** {entropy:.3f}",
        f"**Clinical Triage Flag:** {triage}",
    ]
    if not WEIGHTS_LOADED:
        lines.append("*Note: Demo mode (checkpoint not found). Place trained `.pt` in `results/checkpoints/`.*")
    return res["gradcam_pp"], res["eigencam"], res["probs"], "\n\n".join(lines)


demo = gr.Interface(
    fn=analyze_mri,
    inputs=gr.Image(type="numpy", label="Upload Brain MRI Scan"),
    outputs=[
        gr.Image(label="Grad-CAM++ Tumor Localization"),
        gr.Image(label="Eigen-CAM Activation Map"),
        gr.Label(num_top_classes=4, label="Calibrated Class Probabilities"),
        gr.Markdown(label="Diagnostic & Uncertainty Summary"),
    ],
    title="NeuroScan-2026: Hybrid ConvNeXt-Swin Brain Tumor Classifier & XAI",
    description="PEC Chandigarh Minor Project (2026) — Dual-Branch ConvNeXt + Swin Transformer with Grad-CAM++ & Uncertainty Triage.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
