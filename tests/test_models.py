"""
Unit and integration tests for core model components:
- Quantum feature layer
- DDPM Unet
- GAN Refiner & Discriminator
- Classifier & Grad-CAM
"""

import pytest
import torch
from backend.config import get_config
from backend.models.quantum_layer import QuantumFeatureLayer
from backend.models.diffusion import DDPM, LightweightUNet
from backend.models.gan import RefinementGAN, PatchGANDiscriminator
from backend.models.classifier import HistopathologyClassifier
from backend.models.explainability import GradCAM
from backend.generation.pipeline import GenerationPipeline


@pytest.fixture
def config():
    return get_config()


def test_quantum_feature_layer(config):
    ql = QuantumFeatureLayer(
        latent_dim=config.latent_dim,
        num_qubits=config.num_qubits,
        num_layers=config.quantum_layers,
        conditioning_dim=config.conditioning_dim,
    )
    z = torch.randn(2, config.latent_dim)
    labels = torch.tensor([0, 1])
    out = ql(z, labels)
    assert out.shape == (2, config.conditioning_dim)
    assert out.dtype == torch.float32
    out.square().mean().backward()
    assert ql.quantum_weights.grad is not None
    assert ql.quantum_weights.grad.norm().item() > 0
    assert ql.output_projection[0].weight.grad.norm().item() > 0


def test_ddpm_unet(config):
    unet = LightweightUNet(
        in_channels=3,
        out_channels=3,
        channels=config.unet_channels,
        conditioning_dim=config.conditioning_dim,
        use_gradient_checkpointing=False,
    )
    x = torch.randn(2, 3, config.image_size, config.image_size)
    t = torch.tensor([10, 20])
    c = torch.randn(2, config.conditioning_dim)
    out = unet(x, t, c)
    assert out.shape == (2, 3, config.image_size, config.image_size)


def test_scheduler_buffers_follow_the_model(config):
    ddpm = DDPM(
        image_size=config.image_size,
        channels=[16, 32, 64],
        conditioning_dim=config.conditioning_dim,
        num_timesteps=10,
        use_gradient_checkpointing=False,
    )
    assert "scheduler.betas" in dict(ddpm.named_buffers())
    loss = ddpm(torch.randn(1, 3, config.image_size, config.image_size))
    assert torch.isfinite(loss)


def test_gan_refiner(config):
    gan = RefinementGAN(
        in_channels=3,
        num_residual_blocks=2,
    )
    x = torch.randn(2, 3, config.image_size, config.image_size)
    refined = gan(x)
    assert refined.shape == (2, 3, config.image_size, config.image_size)


def test_patchgan_discriminator(config):
    disc = PatchGANDiscriminator(in_channels=3)
    x = torch.randn(2, 3, config.image_size, config.image_size)
    out = disc(x)
    assert out.ndim == 4
    assert out.shape[0] == 2


def test_classifier_and_gradcam(config):
    clf = HistopathologyClassifier(num_classes=config.num_classes, pretrained=False)
    x = torch.randn(2, 3, config.image_size, config.image_size)
    logits = clf(x)
    assert logits.shape == (2, config.num_classes)

    explainer = GradCAM(clf)
    res = explainer.generate(x[0].unsqueeze(0), target_class=0)
    assert res["cam_raw"].shape == (config.image_size, config.image_size)


def test_generation_refuses_random_initialization(config):
    ddpm = DDPM(
        image_size=config.image_size,
        channels=[16, 32, 64],
        conditioning_dim=config.conditioning_dim,
        num_timesteps=10,
        use_gradient_checkpointing=False,
    )
    pipeline = GenerationPipeline(diffusion_model=ddpm, diffusion_ready=False)
    with pytest.raises(RuntimeError, match="trained diffusion checkpoint"):
        pipeline.generate(use_diffusion=True, use_gan=False)


def test_generation_keeps_default_qubit_conditioner_on_cpu(config):
    quantum = QuantumFeatureLayer(
        latent_dim=config.latent_dim,
        num_qubits=config.num_qubits,
        num_layers=config.quantum_layers,
        conditioning_dim=config.conditioning_dim,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = GenerationPipeline(
        quantum_layer=quantum,
        latent_dim=config.latent_dim,
        conditioning_dim=config.conditioning_dim,
        device=device,
    )
    assert next(pipeline.quantum_layer.parameters()).device.type == "cpu"
    conditioning = pipeline._get_conditioning(
        torch.randn(1, config.latent_dim, device=device),
        torch.tensor([0], device=device),
        use_quantum=True,
    )
    assert conditioning.device.type == device.type
    assert conditioning.shape == (1, config.conditioning_dim)
