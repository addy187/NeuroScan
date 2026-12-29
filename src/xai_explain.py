import os
import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.preprocessing import preprocess_mri_image, get_transforms
from src.dataset_builder import IDX_TO_CLASS


def get_target_layer(model, model_name: str):
    """Select the optimal spatial feature layer for Grad-CAM++ without crashing on ViT/Swin."""
    if model_name == "baseline_cnn":
        return [model.features[-2]]
    if model_name == "resnet50":
        return [model.layer4[-1]]
    if model_name == "convnext_tiny":
        return [model.stages[-1].blocks[-1]]
    if model_name == "h_convnext_swin":
        return [model.local_branch.stages[-1].blocks[-1]]
    raise ValueError(f"Use reshape_transform for pure Transformer {model_name} or explain local ConvNeXt branch.")


def generate_xai_panel(
    model: torch.nn.Module,
    model_name: str,
    image_rgb: np.ndarray,
    device: torch.device,
    save_path: str = None,
) -> dict:
    """
    Generate side-by-side Grad-CAM++ and Eigen-CAM visual explanations + calibrated confidence.
    Fixes the previous year's Grad-CAM crash by using lightweight PyTorch hooks in eval() mode.
    """
    model.eval()
    clean = preprocess_mri_image(image_rgb, use_crop=True, use_clahe=True)
    resized = cv2.resize(clean, (224, 224))
    rgb_float = resized.astype(np.float32) / 255.0

    tensor = get_transforms(224, is_train=False)(image=resized)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(probs.argmax())
    target_layers = get_target_layer(model, model_name)
    targets = [ClassifierOutputTarget(pred_idx)]

    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam_pp:
        gray_pp = cam_pp(input_tensor=tensor, targets=targets)[0]
    overlay_pp = show_cam_on_image(rgb_float, gray_pp, use_rgb=True)

    with EigenCAM(model=model, target_layers=target_layers) as cam_eig:
        gray_eig = cam_eig(input_tensor=tensor, targets=targets)[0]
    overlay_eig = show_cam_on_image(rgb_float, gray_eig, use_rgb=True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        panel = np.hstack([resized, overlay_pp, overlay_eig])
        cv2.imwrite(save_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    return {
        "pred_class": IDX_TO_CLASS[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probs": {IDX_TO_CLASS[i]: float(probs[i]) for i in range(4)},
        "gradcam_pp": overlay_pp,
        "eigencam": overlay_eig,
    }
