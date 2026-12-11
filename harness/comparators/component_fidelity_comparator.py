"""
Component Fidelity Comparator
=============================
Leverages the Gemini Vision API to compare multi-angle renders and component
close-ups of a generated 3D scene against the original reference image.
Focuses on extracting actionable refinement cues (geometry, textures, scale).
"""

import os
from typing import Dict, Any, Optional

from harness.utils import gemini_client

COMPONENT_FIDELITY_SCHEMA = {
    "type": "object",
    "properties": {
        "component_name": {"type": "string"},
        "fidelity_score": {"type": "number", "description": "Score from 0 to 100 representing how closely this component matches the reference."},
        "missing_geometry_details": {
            "type": "array",
            "items": {"type": "string"}
        },
        "missing_texture_details": {
            "type": "array",
            "items": {"type": "string"}
        },
        "proportional_discrepancies": {
            "type": "array",
            "items": {"type": "string"}
        },
        "recommended_actions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific, actionable steps to improve the component fidelity (e.g. 'Scale up the roof by 1.2x')."
        }
    },
    "required": ["component_name", "fidelity_score", "missing_geometry_details", "missing_texture_details", "proportional_discrepancies", "recommended_actions"]
}

class ComponentFidelityComparator:
    """Uses Gemini Vision to compare a component-specific render against the master reference image."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key if api_key is not None else gemini_client.api_key()
        self.model_name = gemini_client.model_name(model_name)

    def compare(self, reference_image_path: str, render_image_path: str, component_name: str) -> Dict[str, Any]:
        """
        Compare a specific render against the reference image.
        """
        reference_image_path = os.path.abspath(reference_image_path)
        render_image_path = os.path.abspath(render_image_path)

        if not os.path.isfile(reference_image_path):
            raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
        if not os.path.isfile(render_image_path):
            raise FileNotFoundError(f"Render image not found: {render_image_path}")

        print(f"[ComponentFidelity] Analyzing '{component_name}' fidelity vs reference image...")

        if not self.api_key:
            print("[ComponentFidelity] No GEMINI_API_KEY: component fidelity not measured.")
            return self._generate_fallback_report(component_name)

        try:
            return self._call_gemini_api(reference_image_path, render_image_path, component_name)
        except gemini_client.GeminiError as e:
            print(f"[ComponentFidelity] Gemini API call failed: {e}")
            return self._generate_fallback_report(component_name)

    def _call_gemini_api(self, ref_img_path: str, render_img_path: str, component_name: str) -> Dict[str, Any]:
        """Two images in, structured fidelity report out."""
        prompt = (
            "You are an expert 3D artist reviewing a generated 3D scene. "
            f"The first image is the original reference photograph. The second image is a close-up or "
            f"alternate-angle render of the '{component_name}' from the generated 3D model. "
            f"Compare the '{component_name}' in the render to the same element in the reference. "
            "Identify missing geometric details, missing texture details and proportional discrepancies, "
            "and give specific, actionable recommendations."
        )
        parsed, meta = gemini_client.generate_json(
            prompt, [ref_img_path, render_img_path], schema=COMPONENT_FIDELITY_SCHEMA,
            model=self.model_name, key=self.api_key,
        )
        parsed["is_fallback"] = False
        parsed["model"] = meta.get("model")
        return parsed

    def _generate_fallback_report(self, component_name: str) -> Dict[str, Any]:
        """No API result: say so, with no score and no actions (nothing invented)."""
        return {
            "component_name": component_name,
            "is_fallback": True,
            "fidelity_score": None,
            "missing_geometry_details": [],
            "missing_texture_details": [],
            "proportional_discrepancies": [],
            "recommended_actions": [],
            "note": "Not measured: Gemini API key missing or call failed",
        }
