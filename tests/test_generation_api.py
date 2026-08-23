"""Small contract tests for generation API routing rules."""

from backend.api.generation import GenerateRequest, _generation_ablation
from backend.models.factory import preferred_checkpoint


def test_generation_defaults_to_fast_ddim():
    assert GenerateRequest().sampling_method == "ddim"


def test_generation_ablation_directories_are_unambiguous():
    assert _generation_ablation(True, True, True) == "C"
    assert _generation_ablation(False, True, True) == "B"
    assert _generation_ablation(True, False, True) == "A"
    assert _generation_ablation(True, True, False) == "diffusion_quantum"
    assert _generation_ablation(False, True, False) == "diffusion_classical"


def test_preferred_checkpoint_uses_best_then_latest(tmp_path):
    assert preferred_checkpoint(tmp_path) == tmp_path / "latest.pt"
    (tmp_path / "best.pt").write_bytes(b"checkpoint")
    assert preferred_checkpoint(tmp_path) == tmp_path / "best.pt"
