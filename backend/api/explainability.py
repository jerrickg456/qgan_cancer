"""Explainability API — Grad-CAM on uploads, dataset samples, or synthetic images."""

from __future__ import annotations

import base64
import io
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from backend.api import registry
from backend.api.classification import load_path, load_upload, to_tensor

router = APIRouter()


def _png(array) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


async def _explain(img_np, regime: Optional[str]) -> dict:
    from backend.models.explainability import GradCAM
    from backend.utils.groq_explainer import explain_grad_cam_with_groq, grad_cam_summary

    try:
        regime = registry.resolve_regime(regime)
        model = registry.get_classifier(regime)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(409, str(error)) from error

    with registry._lock:  # Grad-CAM registers hooks on the shared cached model.
        grad_cam = GradCAM(model)
        try:
            result = grad_cam.generate(to_tensor(img_np))
        finally:
            remove = getattr(grad_cam, "remove_hooks", None)
            if callable(remove):
                remove()
        model.eval()
    summary = grad_cam_summary(result["cam_raw"])
    ai_explanation = await explain_grad_cam_with_groq(result["prediction"], summary)
    response = {
        "prediction": result["prediction"],
        "regime": regime,
        "regime_name": registry.CLASSIFIER_REGIMES[regime]["name"],
        "disclaimer": result["disclaimer"],
        "model_trained": True,
        "grad_cam_summary": summary,
        "ai_explanation": ai_explanation,
    }
    for key in ("original", "heatmap", "overlay"):
        response[key] = _png(result[key])
    return response


@router.post("/explain")
async def explain_prediction(file: UploadFile = File(...), regime: Optional[str] = Form(None)):
    """Generate a Grad-CAM explanation for an uploaded image."""
    return await _explain(load_upload(await file.read()), regime or None)


class ExplainPathRequest(BaseModel):
    path: str
    regime: Optional[str] = None


@router.post("/explain/path")
async def explain_path(request: ExplainPathRequest):
    """Grad-CAM for a synthetic image (data/generated) or a BreakHis dataset image."""
    response = await _explain(load_path(request.path), request.regime)
    response["path"] = request.path
    return response
