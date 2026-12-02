"""Groq-backed, plain-language explanations for Grad-CAM results.

Only derived model outputs and aggregate heatmap statistics are sent to Groq.
Uploaded histopathology images never leave this application through this module.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"


def grad_cam_summary(cam: Any) -> dict[str, Any]:
    """Convert a normalized Grad-CAM map into non-image summary statistics."""
    import numpy as np

    values = np.asarray(cam, dtype=np.float32)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Grad-CAM map must be a non-empty two-dimensional array")
    mask = values >= 0.60
    height, width = values.shape
    if mask.any():
        y, x = np.argwhere(mask).mean(axis=0)
    else:
        y, x = np.unravel_index(values.argmax(), values.shape)
    horizontal = "left" if x < width / 3 else "right" if x >= 2 * width / 3 else "central"
    vertical = "upper" if y < height / 3 else "lower" if y >= 2 * height / 3 else "middle"
    return {
        "high_attention_area_percent": round(float(mask.mean() * 100), 1),
        "mean_attention": round(float(values.mean()), 3),
        "peak_attention": round(float(values.max()), 3),
        "high_attention_location": f"{vertical}-{horizontal} image region",
        "threshold": 0.60,
    }


async def explain_grad_cam_with_groq(
    prediction: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    """Request a constrained educational explanation from Groq.

    An unavailable provider never invalidates a Grad-CAM result: callers receive
    a clear local fallback message instead.
    """
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    if not api_key:
        return {
            "available": False,
            "provider": "Groq",
            "message": "Groq explanation is not configured. Set GROQ_API_KEY and restart the backend.",
            "text": (
                f"Model result: The classifier predicted {prediction['class_name']} "
                f"with {prediction['confidence'] * 100:.1f}% confidence.\n\n"
                "What the heatmap means: Grad-CAM highlights image regions that "
                "contributed most to this prediction. It shows where the model "
                "looked, not whether a region is cancerous.\n\n"
                "Important limitation: This is an AI-assisted research explanation, "
                "not a clinical diagnosis."
            ),
        }

    system_prompt = (
        "You explain machine-learning visualizations for a breast-histopathology "
        "research dashboard. Be clear, brief, and cautious. Explain only what Grad-CAM "
        "means: high-attention regions influenced this model output. Do not diagnose cancer, "
        "claim that highlighted tissue is malignant, recommend treatment, or infer morphology "
        "not present in the supplied statistics. Use 3 short sections named 'Model result', "
        "'What the heatmap means', and 'Important limitation'."
    )
    user_prompt = (
        "Explain this Grad-CAM result in plain language. No image was provided.\n"
        f"Predicted class: {prediction['class_name']}\n"
        f"Model confidence: {prediction['confidence'] * 100:.1f}%\n"
        f"Class probabilities: {prediction.get('probabilities', {})}\n"
        f"Heatmap statistics: {summary}"
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 350,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                GROQ_CHAT_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        if not content:
            raise ValueError("Groq returned an empty explanation")
        return {"available": True, "provider": "Groq", "model": model, "text": content}
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        return {
            "available": False,
            "provider": "Groq",
            "message": "Groq could not create an explanation. The Grad-CAM images remain available.",
            "text": (
                f"Model result: The classifier predicted {prediction['class_name']} "
                f"with {prediction['confidence'] * 100:.1f}% confidence.\n\n"
                "What the heatmap means: brighter regions contributed more strongly "
                "to the model output. Grad-CAM does not prove that highlighted tissue "
                "is malignant.\n\n"
                "Important limitation: Treat this as a research aid, not a medical diagnosis."
            ),
            "error": str(error),
        }
