"""
X-ray Validator for MediBridge
==============================
Author: L Yamini (MCA Final Year Project)

This module addresses a critical safety issue in medical AI systems:
the underlying CNN models (DenseNet-121, PSPNet) will process any image
provided to them, producing potentially misleading diagnostic outputs
for non-medical images. This validator performs heuristic checks to
reject non-X-ray images before they reach the diagnostic pipeline.

This is part of the MediBridge contribution layer on top of MedRAX
(Fallahpour et al., ICML 2025).
"""

from PIL import Image
import numpy as np
from typing import Tuple


def is_likely_xray(image_path: str) -> Tuple[bool, str]:
    """
    Heuristic check to determine if an uploaded image is likely a
    chest X-ray.

    Performs five validations:
    1. Grayscale verification (X-rays are grayscale, not color photos)
    2. Brightness range (X-rays have high contrast)
    3. Brightness distribution (mean brightness in expected range)
    4. Aspect ratio (chest X-rays are roughly square or portrait)
    5. Minimum resolution (medical analysis requires adequate detail)

    Args:
        image_path: Path to the uploaded image file

    Returns:
        Tuple of (is_xray: bool, reason: str)
    """
    try:
        img = Image.open(image_path)
        img_array = np.array(img)

        # ----- CHECK 1: Grayscale verification -----
        # Real X-rays are grayscale. Color photos have varied R, G, B values.
        if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
            r = img_array[:, :, 0].astype(int)
            g = img_array[:, :, 1].astype(int)
            b = img_array[:, :, 2].astype(int)
            color_variance = np.mean(np.abs(r - g) + np.abs(g - b))
            if color_variance > 15:
                return False, (
                    "The image appears to be a color photograph rather than "
                    "a grayscale X-ray. Chest X-rays are always in grayscale."
                )

        # Convert to grayscale for remaining checks
        gray = np.array(img.convert('L'))

        # ----- CHECK 2: Brightness range / contrast -----
        # X-rays have very high contrast (bright bones, dark background)
        brightness_range = int(gray.max()) - int(gray.min())
        if brightness_range < 100:
            return False, (
                "The image has low contrast unlike a typical X-ray. "
                "Chest X-rays show high contrast between bones (bright) "
                "and lung fields (dark)."
            )

        # ----- CHECK 3: Mean brightness distribution -----
        # X-rays usually have mean brightness in moderate range
        mean_brightness = gray.mean()
        if mean_brightness < 30:
            return False, (
                "The image is too dark to be a valid X-ray."
            )
        if mean_brightness > 200:
            return False, (
                "The image is too bright to be a valid X-ray."
            )

        # ----- CHECK 4: Aspect ratio sanity -----
        # Chest X-rays are roughly square or portrait
        h, w = gray.shape
        aspect_ratio = w / h
        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            return False, (
                "The image aspect ratio is unusual for a chest X-ray. "
                "Chest X-rays are typically square or moderately rectangular."
            )

        # ----- CHECK 5: Minimum resolution -----
        # Medical analysis requires adequate detail
        if h < 200 or w < 200:
            return False, (
                "The image resolution is too low for reliable medical "
                "analysis. Please upload a higher quality X-ray."
            )

        # ----- All checks passed -----
        return True, "Image passes X-ray validation checks."

    except FileNotFoundError:
        return False, "Image file could not be located."
    except Exception as e:
        return False, f"Cannot process image: {str(e)}"


# ============================================================
# Standalone test mode
# ============================================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_path = sys.argv[1]
        print(f"\nValidating: {test_path}")
        is_xray, reason = is_likely_xray(test_path)
        print(f"Is X-ray:   {is_xray}")
        print(f"Reason:     {reason}\n")
    else:
        print("Usage: python xray_validator.py <path-to-image>")
