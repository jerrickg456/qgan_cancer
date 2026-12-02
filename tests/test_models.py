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


def test_torch_simulator_matches_pennylane():
    import math
    from backend.models.quantum_layer import torch_statevector_expvals

    torch.manual_seed(3)
    layer = QuantumFeatureLayer(simulator="pennylane")
    angles = (torch.rand(6, 4) * math.pi).requires_grad_(True)
    reference = layer.measure(angles)
    reference.sum().backward()
    ref_grad = layer.quantum_weights.grad.clone()
    layer.quantum_weights.grad = None
    fast = torch_statevector_expvals(angles, layer.quantum_weights, 4, 2)
    fast.sum().backward()
    assert torch.allclose(fast, reference, atol=1e-5)
    assert torch.allclose(layer.quantum_weights.grad, ref_grad, atol=1e-4)


@pytest.mark.parametrize("prediction_type", ["eps", "v"])
def test_ddpm_sampling_with_guidance(prediction_type):
    ddpm = DDPM(
        image_size=16, channels=[16, 32], conditioning_dim=8, num_timesteps=20,
        use_gradient_checkpointing=False, prediction_type=prediction_type,
        cond_drop_prob=0.5, beta_schedule="cosine",
    )
    ddpm.train()
    loss = ddpm(torch.randn(2, 3, 16, 16), torch.randn(2, 8))
    assert torch.isfinite(loss)
    ddpm.eval()
    for method in ("ddim", "ddpm"):
        out = ddpm.sample(2, torch.randn(2, 8), method, ddim_steps=5, guidance_scale=2.0)
        assert out.shape == (2, 3, 16, 16)
        assert out.abs().max() <= 1.0


def test_tensor_batches_augment_and_range():
    from backend.data.tensor_cache import TensorBatches

    images = torch.randint(0, 256, (10, 3, 8, 8), dtype=torch.uint8)
    labels = torch.arange(10) % 2
    batches = TensorBatches(images, labels, 4, torch.device("cpu"))
    assert len(batches) == 2
    x, y = next(iter(batches))
    assert x.shape == (4, 3, 8, 8) and x.min() >= -1 and x.max() <= 1
    assert y.shape == (4,)


def test_gan_only_generator_is_not_residual():
    gan = RefinementGAN(num_residual_blocks=1)
    gan.generator.residual = False
    x = torch.randn(1, 3, 16, 16)
    assert gan(x).shape == x.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast overflow is a CUDA concern")
def test_gan_texture_loss_is_finite_under_amp():
    gan = RefinementGAN(num_residual_blocks=1).cuda()
    x = torch.rand(4, 3, 64, 64, device="cuda") * 2 - 1
    real = torch.rand(4, 3, 64, 64, device="cuda") * 2 - 1
    with torch.autocast("cuda", dtype=torch.float16):
        losses = gan.compute_generator_loss(x, real)
    assert torch.isfinite(losses["total"])
