"""
evaluate.py — minimal accuracy harness for MedRAX + MediBridge.

For each test case (image + expected pathology label), runs the
ChestXRayClassifierTool directly (bypassing the LLM agent so the eval is
deterministic and zero-cost) and checks whether the expected label appears
in the top-k predictions. Prints a per-case result table and an aggregate
accuracy score.

Run after dropping a few labeled chest X-rays into ./test_xrays/ and editing
TEST_CASES below to point at them. See README in test_xrays/ for free dataset
sources (NIH ChestX-ray14, MIMIC-CXR, etc.).

Underlying framework: MedRAX (Fallahpour et al., ICML 2025).
This harness is part of MediBridge — Yamini Satyanarayan's MCA project, 2026.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent
TEST_DIR = PROJECT_ROOT / "test_xrays"


@dataclass
class TestCase:
    image_path: str        # path relative to project root
    expected_labels: List[str]   # any label here counts as a hit
    notes: str = ""


# Edit this list once you have labeled X-rays in test_xrays/.
# Labels must match the torchxrayvision pathology vocabulary, e.g.:
#   "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
#   "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
#   "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
TEST_CASES: List[TestCase] = [
    # TestCase(
    #     image_path="test_xrays/sample_pneumonia.png",
    #     expected_labels=["Pneumonia", "Consolidation"],
    #     notes="NIH ChestX-ray14 sample, ground truth = pneumonia",
    # ),
]

TOP_K = 5
PROB_THRESHOLD = 0.4  # mark a label as "predicted" if its probability >= threshold


def _load_classifier(device: str = "cpu"):
    from medrax.tools import ChestXRayClassifierTool
    return ChestXRayClassifierTool(device=device)


def _evaluate_one(tool, case: TestCase):
    img_path = (PROJECT_ROOT / case.image_path).resolve()
    if not img_path.exists():
        return {
            "case": case.image_path,
            "status": "missing_file",
            "expected": case.expected_labels,
            "predicted": [],
            "hit": False,
        }

    raw = tool._run(str(img_path))
    # ChestXRayClassifierTool returns (output_dict, metadata) per MedRAX convention
    output = raw[0] if isinstance(raw, tuple) else raw
    # output is a dict of {label: probability}
    if not isinstance(output, dict):
        return {
            "case": case.image_path,
            "status": "unexpected_output",
            "expected": case.expected_labels,
            "predicted": str(output)[:200],
            "hit": False,
        }

    ranked = sorted(output.items(), key=lambda kv: kv[1], reverse=True)[:TOP_K]
    predicted_top = [label for label, _ in ranked]
    predicted_thresh = [label for label, p in output.items() if p >= PROB_THRESHOLD]

    hit = any(lbl in predicted_top or lbl in predicted_thresh for lbl in case.expected_labels)

    return {
        "case": case.image_path,
        "status": "ok",
        "expected": case.expected_labels,
        "top_k": [(label, round(prob, 3)) for label, prob in ranked],
        "above_threshold": predicted_thresh,
        "hit": hit,
    }


def run() -> int:
    if not TEST_CASES:
        print(
            "No test cases configured.\n"
            "  1. Drop labeled chest X-rays into ./test_xrays/\n"
            "  2. Edit TEST_CASES at the top of evaluate.py\n"
            "  3. Re-run: python evaluate.py"
        )
        return 0

    print(f"Loading ChestXRayClassifierTool (device=cpu) ...")
    tool = _load_classifier(device="cpu")
    print(f"Running {len(TEST_CASES)} test case(s)\n")

    results = []
    for case in TEST_CASES:
        r = _evaluate_one(tool, case)
        results.append(r)
        flag = "✓" if r["hit"] else "✗" if r["status"] == "ok" else "!"
        print(f"  [{flag}] {r['case']}  status={r['status']}")
        if r["status"] == "ok":
            print(f"        expected: {r['expected']}")
            print(f"        top-{TOP_K}:    {r['top_k']}")
            print(f"        >={PROB_THRESHOLD}:    {r['above_threshold']}")

    hits = sum(1 for r in results if r["hit"])
    total = len(results)
    print(f"\nAccuracy: {hits}/{total} = {hits / total:.1%}" if total else "no cases")

    out_path = PROJECT_ROOT / "evaluate_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Detailed results written to {out_path}")
    return 0 if hits == total else 1


if __name__ == "__main__":
    sys.exit(run())
