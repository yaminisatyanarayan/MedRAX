"""
Confidence Display Module for MediBridge
=========================================
Generates visual bar chart of top disease probabilities from
DenseNet-121, displayed alongside the LLM's natural-language response.

This addresses the explainability requirement for medical AI:
users can directly verify that the LLM's text matches the
underlying model output.

Part of the MediBridge contribution layer.
"""

import torch
import torchxrayvision as xrv
from PIL import Image
import numpy as np
import skimage
from typing import List, Tuple


_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = xrv.models.DenseNet(weights="densenet121-res224-all")
        _MODEL.eval()
    return _MODEL


def get_disease_probabilities(image_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Run DenseNet-121 on the X-ray and return top K disease probabilities.

    Args:
        image_path: Path to X-ray image
        top_k: How many top diseases to return (default 5)

    Returns:
        List of (disease_name, probability) tuples sorted by probability descending
    """
    try:
        model = _get_model()

        img = skimage.io.imread(image_path)
        if len(img.shape) == 3:
            img = img.mean(axis=2)

        img = xrv.datasets.normalize(img, 255)
        img = img[None, ...]
        img = skimage.transform.resize(img, (1, 224, 224))

        with torch.no_grad():
            tensor = torch.from_numpy(img).float()
            tensor = tensor.unsqueeze(0)
            outputs = model(tensor)
            probs = outputs[0].numpy()

        diseases = model.pathologies
        disease_probs = list(zip(diseases, probs.tolist()))

        disease_probs.sort(key=lambda x: x[1], reverse=True)
        return disease_probs[:top_k]

    except Exception as e:
        return [("Error", 0.0)]


def format_as_html(disease_probs: List[Tuple[str, float]]) -> str:
    """
    Format the probability list as styled HTML bar chart.
    """
    html = '''
    <div style="
        background: #F8FAFB;
        border: 1px solid #E0E6ED;
        border-radius: 8px;
        padding: 16px;
        margin: 12px 0;
        font-family: Arial, sans-serif;
    ">
        <h3 style="margin: 0 0 12px 0; color: #2C3E50; font-size: 15px;">
            Raw Model Findings (Top Confidence Scores)
        </h3>
        <div style="font-size: 12px; color: #7F8C8D; margin-bottom: 12px;">
            These are direct outputs from DenseNet-121, shown for transparency.
            The natural-language explanation above is derived from these scores.
        </div>
    '''

    for disease, prob in disease_probs:
        if prob >= 0.7:
            color = "#C0392B"
            label = "High"
        elif prob >= 0.4:
            color = "#E67E22"
            label = "Moderate"
        elif prob >= 0.2:
            color = "#F39C12"
            label = "Low"
        else:
            color = "#7F8C8D"
            label = "Very Low"

        width_pct = max(1, int(prob * 100))

        html += f'''
        <div style="margin-bottom: 8px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="font-weight: 500; color: #2C3E50;">{disease}</span>
                <span style="color: {color}; font-weight: bold;">
                    {prob:.3f} ({label})
                </span>
            </div>
            <div style="background: #ECF0F1; height: 10px; border-radius: 4px; overflow: hidden;">
                <div style="
                    background: {color};
                    height: 100%;
                    width: {width_pct}%;
                    transition: width 0.4s ease;
                "></div>
            </div>
        </div>
        '''

    html += '''
        <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #E0E6ED; font-size: 11px; color: #95A5A6;">
            Threshold guide: Above 0.5 = system flags as detected.
            Below 0.5 = uncertain or not detected.
        </div>
    </div>
    '''

    return html


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        probs = get_disease_probabilities(sys.argv[1])
        print("\nTop 5 Disease Probabilities:")
        for d, p in probs:
            print(f"  {d:30s} {p:.4f}")
    else:
        print("Usage: python confidence_display.py <path_to_xray>")
