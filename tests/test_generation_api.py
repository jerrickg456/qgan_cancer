"""Contract tests for generation API routing rules and checkpoint selection."""

from backend.api.generation import GenerateRequest, _ablation_from_flags
from backend.models.factory import preferred_checkpoint


def test_generation_defaults_to_fast_ddim():
    assert GenerateRequest().sampling_method == "ddim"


def test_generation_ablation_directories_are_unambiguous():
    assert _ablation_from_flags(True, True, True) == "C"
    assert _ablation_from_flags(False, True, True) == "B"
    assert _ablation_from_flags(True, False, True) == "A"
    assert _ablation_from_flags(True, True, False) == "diffusion_quantum"
    assert _ablation_from_flags(False, True, False) == "diffusion_classical"


def test_preferred_checkpoint_uses_latest_ema_then_best(tmp_path):
    assert preferred_checkpoint(tmp_path) == tmp_path / "latest.pt"
    (tmp_path / "best.pt").write_bytes(b"checkpoint")
    assert preferred_checkpoint(tmp_path) == tmp_path / "best.pt"
    (tmp_path / "latest.pt").write_bytes(b"checkpoint")
    assert preferred_checkpoint(tmp_path) == tmp_path / "latest.pt"
