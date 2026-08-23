"""Image generation API endpoints."""

import base64
import io
import threading
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel
from PIL import Image

from backend.config import get_config, PROJECT_ROOT
from backend.api.system import training_status

router = APIRouter()


class GenerateRequest(BaseModel):
    class_label: Literal[0, 1] = 0  # 0=benign, 1=malignant
    num_images: int = 4
    use_quantum: bool = True
    use_diffusion: bool = True
    use_gan: bool = True
    sampling_method: Literal["ddim", "ddpm"] = "ddim"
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


def _generation_ablation(use_quantum: bool, use_diffusion: bool, use_gan: bool) -> str:
    """Map an API pipeline selection to its on-disk experiment namespace."""
    if use_diffusion and use_gan:
        return "C" if use_quantum else "B"
    if use_gan:
        return "A"
    return "diffusion_quantum" if use_quantum else "diffusion_classical"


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
            backend=config.quantum_backend,
            diff_method=config.quantum_diff_method,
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
        _model_cache[f"{name}_checkpoint"] = str(ckpt_path)
        if ckpt_path.exists() and not _model_cache.get(f"{name}_loaded"):
            try:
                ckpt = torch.load(ckpt_path, map_location=config.device, weights_only=False)
                if name == "gan":
                    _model_cache[name].generator.load_state_dict(ckpt.get("generator_state_dict", {}))
                else:
                    _model_cache[name].load_state_dict(ckpt.get("model_state_dict", {}))
                _model_cache[f"{name}_loaded"] = True
            except Exception as error:
                _model_cache[f"{name}_error"] = str(error)
    
    return _model_cache


@router.post("/generate")
async def generate_images(request: GenerateRequest):
    """Generate synthetic histopathology images."""
    from backend.generation.pipeline import GenerationPipeline

    if not 1 <= request.num_images <= 16:
        raise HTTPException(status_code=422, detail="num_images must be between 1 and 16")
    if not request.use_diffusion and not request.use_gan:
        raise HTTPException(
            status_code=422, detail="Enable diffusion, GAN refinement, or both."
        )
    
    config = get_config()
    models = _get_or_build_models(config)
    from backend.models.factory import (
        load_diffusion_checkpoint,
        load_gan_checkpoint,
        preferred_checkpoint,
    )

    class_name = "benign" if request.class_label == 0 else "malignant"
    conditioning_mode = "quantum" if request.use_quantum else "classical"
    conditioner = models[conditioning_mode]
    if request.use_diffusion:
        diffusion_dir = (
            Path(config.checkpoint_dir)
            / "diffusion"
            / conditioning_mode
        )
        diffusion_path = preferred_checkpoint(diffusion_dir)
        try:
            load_diffusion_checkpoint(
                models["diffusion"], conditioner, diffusion_path, config.device
            )
            models["diffusion_loaded"] = True
            models["diffusion_checkpoint"] = str(diffusion_path)
        except (FileNotFoundError, KeyError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
    if request.use_gan:
        gan_mode = conditioning_mode if request.use_diffusion else "gan_only"
        gan_path = (
            Path(config.checkpoint_dir)
            / "gan"
            / gan_mode
            / class_name
            / "latest.pt"
        )
        try:
            load_gan_checkpoint(models["gan"], gan_path, config.device)
            models["gan_loaded"] = True
            models["gan_checkpoint"] = str(gan_path)
        except (FileNotFoundError, KeyError, RuntimeError) as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
    
    pipeline = GenerationPipeline(
        diffusion_model=models.get("diffusion") if request.use_diffusion else None,
        gan_model=models.get("gan") if request.use_gan else None,
        quantum_layer=models.get("quantum") if request.use_quantum else None,
        classical_layer=models.get("classical") if not request.use_quantum else None,
        latent_dim=config.latent_dim,
        conditioning_dim=config.conditioning_dim,
        device=config.device,
        diffusion_ready=bool(models.get("diffusion_loaded")),
        gan_ready=bool(models.get("gan_loaded")),
        diffusion_checkpoint=models.get("diffusion_checkpoint"),
        gan_checkpoint=models.get("gan_checkpoint"),
    )
    try:
        images = pipeline.generate(
            num_images=min(request.num_images, 16),
            class_label=request.class_label,
            use_quantum=request.use_quantum,
            use_diffusion=request.use_diffusion,
            use_gan=request.use_gan,
            sampling_method=request.sampling_method,
            ddim_steps=config.ddim_steps,
            seed=request.seed,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    
    # Save and encode
    ablation = _generation_ablation(
        request.use_quantum, request.use_diffusion, request.use_gan
    )
    save_dir = Path(config.generation_save_dir) / ablation

    saved_paths = pipeline.save_generated_images(
        images,
        class_name,
        str(save_dir),
        metadata={
            "quantum": request.use_quantum,
            "diffusion": request.use_diffusion,
            "gan": request.use_gan,
            "sampling_method": request.sampling_method,
            "seed": request.seed,
        },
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
            "sampling_method": request.sampling_method,
            "ablation": ablation,
        },
        "models_untrained": False,
        "disclaimer": "Synthetic research data — Quantum-conditioned H&E histopathology synthesis.",
    }


def _run_diffusion_training(config, request):
    """Background task for diffusion training."""
    import torch
    from torch.utils.data import DataLoader
    from backend.data.dataset_loader import HistopathologyDataset
    from backend.data.dataset_manager import build_breakhis_manifest, assert_train_only
    from backend.data.preprocessing import get_generation_transforms
    from backend.training.train_diffusion import train_diffusion
    
    training_status["diffusion"]["running"] = True
    
    try:
        models = _get_or_build_models(config)
        
        records, _ = build_breakhis_manifest(
            config.breakhis_root,
            config.magnification,
            config.train_ratio,
            config.val_ratio,
            config.test_ratio,
            config.split_seed,
        )
        train_rec = [record for record in records if record["split"] == "train"]
        assert_train_only(train_rec)
        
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
            checkpoint_dir=str(
                Path(config.checkpoint_dir)
                / "diffusion"
                / ("quantum" if request.use_quantum else "classical")
            ),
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
    raise HTTPException(
        status_code=501,
        detail=(
            "Use scripts/train_gan_refiner.py with --mode and --class-name; "
            "the API does not launch ambiguous GAN ablations."
        ),
    )
