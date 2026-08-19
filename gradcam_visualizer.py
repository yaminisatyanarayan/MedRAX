"""
Grad-CAM Visualizer for MediBridge
==================================
Author: L Yamini (MCA Final Year Project)

Addresses the "black box" problem in medical AI by producing a
Grad-CAM heatmap overlay that highlights which lung region the
DenseNet-121 classifier focused on when predicting a given pathology.

The classifier (medrax/tools/classification.py) outputs a probability
for each of 18 chest pathologies but does not explain *where* in the
image the evidence came from. This module fills that gap by hooking
the last dense block (features.denseblock4) and producing a jet-colored
heatmap overlaid on the original X-ray at 40% opacity — the standard
visualization for radiology XAI.

This is part of the MediBridge contribution layer on top of MedRAX
(Fallahpour et al., ICML 2025).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import skimage.io
import torch
import torchvision
import torchxrayvision as xrv
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


PROJECT_ROOT = Path(__file__).resolve().parent
HEATMAP_DIR = PROJECT_ROOT / "temp"
HEATMAP_DIR.mkdir(exist_ok=True)

_MODEL_CACHE: dict = {}


def _get_model(device: str = "cpu") -> xrv.models.DenseNet:
    """Load DenseNet-121 once and cache it. Same weights as ChestXRayClassifierTool."""
    key = device
    if key not in _MODEL_CACHE:
        model = xrv.models.DenseNet(weights="densenet121-res224-all")
        model.eval()
        model = model.to(device)
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def _resolve_disease_index(disease_name: str, pathologies: list) -> Optional[int]:
    """Match the user-provided disease name against xrv's pathology list (case- and space-insensitive)."""
    target = disease_name.strip().lower().replace(" ", "").replace("_", "")
    for idx, name in enumerate(pathologies):
        if name.strip().lower().replace(" ", "").replace("_", "") == target:
            return idx
    return None


def _prepare_input(image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Load and preprocess an X-ray for the DenseNet model.

    Returns:
        Tuple of (model_input_tensor, display_rgb_image_at_input_resolution).
    """
    img = skimage.io.imread(image_path)
    img = xrv.datasets.normalize(img, 255)  # -> [-1024, 1024] range

    if len(img.shape) > 2:
        img = img[:, :, 0]

    img = img[None, :, :]  # add channel dim
    transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop()])
    img = transform(img)

    tensor = torch.from_numpy(img).unsqueeze(0).float()

    # Build an RGB display image at the same crop the model saw so the heatmap aligns.
    display = img[0].copy()
    display = (display - display.min()) / (display.max() - display.min() + 1e-8)
    display = (display * 255.0).astype(np.uint8)
    display_rgb = cv2.cvtColor(display, cv2.COLOR_GRAY2RGB)

    return tensor, display_rgb


def generate_heatmap(
    image_path: str,
    disease_name: str,
    device: str = "cpu",
) -> str:
    """
    Generate a Grad-CAM heatmap overlay highlighting the region the
    DenseNet-121 classifier focused on for a given pathology.

    Args:
        image_path: Path to the chest X-ray image (JPG / PNG).
        disease_name: One of TorchXRayVision's 18 pathologies
            (e.g. "Pneumonia", "Cardiomegaly", "Effusion"). Matching is
            case- and underscore-insensitive.
        device: Torch device string ("cpu" or "cuda"). Defaults to "cpu"
            to match the rest of the MedRAX runtime.

    Returns:
        Filesystem path to the saved overlay PNG.

    Raises:
        ValueError: if `disease_name` does not match a known pathology.
        FileNotFoundError: if `image_path` does not exist.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"X-ray image not found: {image_path}")

    model = _get_model(device=device)
    class_idx = _resolve_disease_index(disease_name, model.pathologies)
    if class_idx is None:
        raise ValueError(
            f"Unknown disease '{disease_name}'. "
            f"Expected one of: {model.pathologies}"
        )

    input_tensor, display_rgb = _prepare_input(image_path)
    input_tensor = input_tensor.to(device)

    # Target the last dense block — standard choice for DenseNet Grad-CAM.
    target_layers = [model.features.denseblock4]
    targets = [ClassifierOutputTarget(class_idx)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    # Resize CAM to the display image dimensions (XRayCenterCrop -> 224x224 typically).
    h, w = display_rgb.shape[:2]
    cam_resized = cv2.resize(grayscale_cam, (w, h))
    cam_uint8 = np.uint8(255 * cam_resized)
    heatmap_color = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(display_rgb, 0.6, heatmap_rgb, 0.4, 0)

    timestamp = int(time.time())
    safe_name = disease_name.strip().lower().replace(" ", "_").replace("/", "_")
    output_path = HEATMAP_DIR / f"heatmap_{timestamp}_{safe_name}.png"
    Image.fromarray(overlay).save(output_path)

    return str(output_path)


# ============================================================
# Standalone test mode
# ============================================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        path = generate_heatmap(sys.argv[1], sys.argv[2])
        print(f"Heatmap saved to: {path}")
    else:
        print("Usage: python gradcam_visualizer.py <image_path> <disease_name>")
        print(f"Disease names: {xrv.models.DenseNet(weights='densenet121-res224-all').pathologies}")
