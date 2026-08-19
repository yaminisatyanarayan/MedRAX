"""
HeatmapVisualizationTool — LangChain tool wrapper for Grad-CAM
==============================================================
Author: L Yamini (MCA Final Year Project)

Exposes `gradcam_visualizer.generate_heatmap` to the MedRAX agent as
a LangChain BaseTool. When the chest_xray_classifier returns a high
probability for a pathology, the agent can call this tool to produce
a heatmap showing *where* in the image the evidence is, and the
streamed image is then rendered in the Gradio chat by interface.py.

Part of the MediBridge contribution layer on top of MedRAX
(Fallahpour et al., ICML 2025).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Type

from pydantic import BaseModel, Field

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool

from gradcam_visualizer import generate_heatmap


class HeatmapInput(BaseModel):
    """Input for the heatmap visualization tool."""

    image_path: str = Field(
        ..., description="Path to the chest X-ray image (JPG or PNG)."
    )
    disease_name: str = Field(
        ...,
        description=(
            "Name of the pathology to visualize. Must be one of TorchXRayVision's "
            "18 supported pathologies: Atelectasis, Consolidation, Infiltration, "
            "Pneumothorax, Edema, Emphysema, Fibrosis, Effusion, Pneumonia, "
            "Pleural Thickening, Cardiomegaly, Nodule, Mass, Hernia, Lung Lesion, "
            "Fracture, Lung Opacity, Enlarged Cardiomediastinum."
        ),
    )


class HeatmapVisualizationTool(BaseTool):
    """Tool that produces a Grad-CAM heatmap for a chest pathology.

    Call this AFTER chest_xray_classifier identifies a pathology with high
    probability (>0.5). The tool overlays a jet-colored heatmap on the
    original X-ray showing which region the DenseNet-121 classifier
    focused on when predicting that disease. The output image is saved to
    the temp/ directory and the path is returned so the UI can render it.
    """

    name: str = "heatmap_visualizer"
    description: str = (
        "Generates a Grad-CAM explainability heatmap that highlights which "
        "region of a chest X-ray the DenseNet-121 classifier focused on for "
        "a given pathology. Input: image_path (path to JPG/PNG X-ray) and "
        "disease_name (one of the 18 supported pathologies). Output: a "
        "dictionary with 'image_path' set to the generated overlay PNG. "
        "Use this when chest_xray_classifier reports probability > 0.5 for "
        "a disease and the user would benefit from seeing where in the "
        "lungs the evidence is."
    )
    args_schema: Type[BaseModel] = HeatmapInput
    device: Optional[str] = "cpu"

    def __init__(self, device: Optional[str] = "cpu"):
        super().__init__()
        self.device = device

    def _run(
        self,
        image_path: str,
        disease_name: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, str], Dict]:
        """Generate the heatmap and return (output, metadata)."""
        try:
            heatmap_path = generate_heatmap(
                image_path=image_path,
                disease_name=disease_name,
                device=self.device or "cpu",
            )
            output = {"image_path": heatmap_path, "disease": disease_name}
            metadata = {
                "source_image": image_path,
                "disease": disease_name,
                "analysis_status": "completed",
                "note": (
                    "Red/yellow regions indicate where the classifier focused; "
                    "blue regions had little influence on the prediction."
                ),
            }
            return output, metadata
        except Exception as e:
            return {"error": str(e)}, {
                "source_image": image_path,
                "disease": disease_name,
                "analysis_status": "failed",
            }

    async def _arun(
        self,
        image_path: str,
        disease_name: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Tuple[Dict[str, str], Dict]:
        return self._run(image_path, disease_name)
