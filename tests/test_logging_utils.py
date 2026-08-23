"""Tests for CUDA-aware experiment metadata."""

from types import SimpleNamespace
from unittest.mock import patch

from backend.utils.logging_utils import ExperimentLogger


def test_system_info_uses_current_pytorch_memory_property(tmp_path):
    """CUDA metadata reads ``total_memory`` on current PyTorch releases."""
    properties = SimpleNamespace(total_memory=6 * 1024**3)
    with (
        patch("backend.utils.logging_utils.torch.cuda.is_available", return_value=True),
        patch("backend.utils.logging_utils.torch.cuda.get_device_name", return_value="Test GPU"),
        patch("backend.utils.logging_utils.torch.cuda.get_device_properties", return_value=properties),
    ):
        logger = ExperimentLogger(str(tmp_path), "cuda_metadata")

    assert logger.data["system"]["gpu_name"] == "Test GPU"
    assert logger.data["system"]["vram_total_gb"] == 6.0
