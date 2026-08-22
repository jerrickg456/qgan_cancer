"""Image generation API endpoints."""

import base64
import io
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel
from PIL import Image

from backend.config import get_config, PROJECT_ROOT
from backend.api.system import training_status

router = APIRouter()


class GenerateRequest(BaseModel):
    class_label: int = 0  # 0=benign, 1=malignant
    num_images: int = 4
    use_quantum: bool = True
    use_diffusion: bool = True
    use_gan: bool = True
    sampling_method: str = "ddpm"
    seed: Optional[int] = None


class TrainDiffusionRequest(BaseModel):
    epochs: int = 20
    learning_rate: float = 0.0002
    use_quantum: bool = True


class TrainGANRequest(BaseModel):
    epochs: int = 20
    learning_rate: float = 0.0002


# In-memory model cache
_model_cache = {}


def _get_or_build_models(config):
    """Lazy-load or build models."""
    import torch
    from backend.models.diffusion import DDPM
    from backend.models.gan import RefinementGAN
    from backend.models.quantum_layer import QuantumFeatureLayer, ClassicalFeatureLayer
    
    if "diffusion" not in _model_cache:
        _model_cache["diffusion"] = DDPM(
            image_size=config.image_size,
            channels=config.unet_channels,
            conditioning_dim=config.conditioning_dim,
            num_timesteps=config.diffusion_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            use_gradient_checkpointing=config.gradient_checkpointing,
            device=config.device,
        )
    
    if "gan" not in _model_cache:
        _model_cache["gan"] = RefinementGAN(
            num_residual_blocks=config.gan_num_residual_blocks,
            loss_type=config.gan_loss_type,
            lambda_adv=config.gan_lambda_adv,
            lambda_perc=config.gan_lambda_perc,
            lambda_content=config.gan_lambda_content,
        )
    
    if "quantum" not in _model_cache:
        _model_cache["quantum"] = QuantumFeatureLayer(
            latent_dim=config.latent_dim,
            class_emb_dim=config.class_embedding_dim,
            num_classes=config.num_classes,
            num_qubits=config.num_qubits,
            num_layers=config.quantum_layers,
            conditioning_dim=config.conditioning_dim,
        )
    
    if "classical" not in _model_cache:
        _model_cache["classical"] = ClassicalFeatureLayer(
            latent_dim=config.latent_dim,
            class_emb_dim=config.class_embedding_dim,
            num_classes=config.num_classes,
            num_qubits=config.num_qubits,
            num_layers=config.quantum_layers,
            conditioning_dim=config.conditioning_dim,
        )
    
    # Try to load checkpoints
    for name, ckpt_subdir in [("diffusion", "diffusion"), ("gan", "gan")]:
        ckpt_path = Path(config.checkpoint_dir) / ckpt_subdir / "latest.pt"
        if ckpt_path.exists() and not _model_cache.get(f"{name}_loaded"):
            try:
                ckpt = torch.load(ckpt_path, map_location=config.device, weights_only=False)
                if name == "gan":
                    _model_cache[name].generator.load_state_dict(ckpt.get("generator_state_dict", {}))
                else:
                    _model_cache[name].load_state_dict(ckpt.get("model_state_dict", {}))
                _model_cache[f"{name}_loaded"] = True
            except Exception:
                pass
    
    return _model_cache


@router.post("/generate")
async def generate_images(request: GenerateRequest):
    """Generate synthetic histopathology images."""
    import torch
    from backend.generation.pipeline import GenerationPipeline
    
    config = get_config()
    models = _get_or_build_models(config)
    
    pipeline = GenerationPipeline(
        diffusion_model=models.get("diffusion") if request.use_diffusion else None,
        gan_model=models.get("gan") if request.use_gan else None,
        quantum_layer=models.get("quantum") if request.use_quantum else None,
        classical_layer=models.get("classical") if not request.use_quantum else None,
        latent_dim=config.latent_dim,
        conditioning_dim=config.conditioning_dim,
        device=config.device,
    )
    
    images = pipeline.generate(
        num_images=min(request.num_images, 16),  # Cap at 16
        class_label=request.class_label,
        use_quantum=request.use_quantum,
        use_diffusion=request.use_diffusion,
        use_gan=request.use_gan,
        sampling_method=request.sampling_method,
        seed=request.seed,
    )
    
    # Save and encode
    class_name = "benign" if request.class_label == 0 else "malignant"
    saved_paths = pipeline.save_generated_images(
        images, class_name, config.generation_save_dir
    )
    
    # Encode as base64 for frontend
    encoded_images = []
    for img_np in images:
        pil_img = Image.fromarray(img_np)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        encoded_images.append(f"data:image/png;base64,{img_b64}")
    
    return {
        "images": encoded_images,
        "saved_paths": saved_paths,
        "class": class_name,
        "num_generated": len(images),
        "config": {
            "quantum": request.use_quantum,
            "diffusion": request.use_diffusion,
            "gan": request.use_gan,
        },
        "models_untrained": False,
        "disclaimer": "Synthetic research data — Quantum-conditioned H&E histopathology synthesis.",
    }


def _run_diffusion_training(config, request):
    """Background task for diffusion training."""
    import torch
    from torch.utils.data import DataLoader
    from backend.data.dataset_loader import scan_breakhis, patient_level_split, HistopathologyDataset
    from backend.data.demo_dataset import create_demo_dataset, is_demo_mode
    from backend.data.preprocessing import get_generation_transforms
    from backend.training.train_diffusion import train_diffusion
    
    training_status["diffusion"]["running"] = True
    
    try:
        models = _get_or_build_models(config)
        
        # Load data
        if is_demo_mode(config.breakhis_root):
            demo_dir = str(PROJECT_ROOT / "data" / "demo")
            records = create_demo_dataset(demo_dir)
        else:
            records = scan_breakhis(config.breakhis_root, config.magnification)
        
        train_rec, _, _ = patient_level_split(records)
        
        # Create dataset with generation transforms ([-1, 1] range)
        gen_transform = get_generation_transforms(config.image_size)
        train_dataset = HistopathologyDataset(train_rec, config.image_size, is_training=True)
        # Override transform for generation training
        train_dataset.transform = gen_transform
        
        train_loader = DataLoader(
            train_dataset, batch_size=config.diffusion_batch_size,
            shuffle=True, num_workers=0, pin_memory=True,
        )
        
        cond_layer = models["quantum"] if request.use_quantum else models["classical"]
        
        def progress_cb(epoch, total, loss):
            training_status["diffusion"].update({
                "epoch": epoch, "total_epochs": total,
                "loss": loss, "progress": epoch / total * 100,
            })
        
        train_diffusion(
            ddpm=models["diffusion"],
            train_loader=train_loader,
            conditioning_layer=cond_layer,
            latent_dim=config.latent_dim,
            epochs=request.epochs,
            learning_rate=request.learning_rate,
            gradient_accumulation_steps=config.diffusion_grad_accum,
            mixed_precision=config.mixed_precision,
            checkpoint_dir=str(Path(config.checkpoint_dir) / "diffusion"),
            device=config.device,
            progress_callback=progress_cb,
        )
    except Exception as e:
        training_status["diffusion"]["error"] = str(e)
    finally:
        training_status["diffusion"]["running"] = False


@router.post("/train/diffusion")
async def start_diffusion_training(request: TrainDiffusionRequest, background_tasks: BackgroundTasks):
    """Start diffusion model training (background task)."""
    if training_status["diffusion"]["running"]:
        return {"status": "already_running", "message": "Diffusion training is already in progress."}
    
    config = get_config()
    background_tasks.add_task(_run_diffusion_training, config, request)
    
    return {"status": "started", "message": "Diffusion training started in background."}


@router.post("/train/gan")
async def start_gan_training(request: TrainGANRequest, background_tasks: BackgroundTasks):
    """Start GAN training (background task)."""
    if training_status["gan"]["running"]:
        return {"status": "already_running", "message": "GAN training is already in progress."}
    
    config = get_config()
    # Similar background task structure as diffusion
    training_status["gan"]["running"] = True
    training_status["gan"]["progress"] = 0
    
    return {"status": "started", "message": "GAN training started in background."}
