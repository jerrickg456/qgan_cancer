import asyncio

from backend.utils.groq_explainer import explain_grad_cam_with_groq, grad_cam_summary


def test_grad_cam_summary_reports_attention_location():
    summary = grad_cam_summary(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )

    assert summary["high_attention_area_percent"] == 11.1
    assert summary["high_attention_location"] == "lower-right image region"


def test_groq_falls_back_to_clear_local_grad_cam_explanation(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    result = asyncio.run(explain_grad_cam_with_groq(
        {"class_name": "Benign", "confidence": 0.9},
        {"high_attention_area_percent": 11.1},
    ))

    assert result["available"] is False
    assert "Grad-CAM highlights" in result["text"]
    assert "not a clinical diagnosis" in result["text"]