"""Generation API: synthetic image sampling, synthetic dataset building, gallery
management, and diffusion / GAN training jobs."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from PIL import Image
from pydantic import BaseModel

from backend.api import registry
from backend.api.jobs import JobCancelled, job_manager
from backend.config import get_config

router = APIRouter()

AblationId = Literal["A", "B", "C", "diffusion_quantum", "diffusion_classical"]


def _ablation_from_flags(use_quantum: bool, use_diffusion: bool, use_gan: bool) -> str:
    if use_diffusion and use_gan:
        return "C" if use_quantum else "B"
    if use_gan:
        return "A"
    return "diffusion_quantum" if use_quantum else "diffusion_classical"


def _build_pipeline(ablation: str, class_name: str):
    from backend.generation.pipeline import GenerationPipeline

    config = get_config()
    spec = registry.ABLATIONS[ablation]
    mode = "quantum" if spec["quantum"] else "classical"
    try:
        models = registry.get_generation_models(mode, spec["diffusion"], spec["gan"], class_name)
    except FileNotFoundError as error:
        raise HTTPException(
            409,
            f"{error}. Ablation {ablation} ({spec['name']}) needs trained checkpoints — "
            "train them from the Training page first.",
        ) from error
    pipeline = GenerationPipeline(
        diffusion_model=models["diffusion"],
        gan_model=models["gan"],
        quantum_layer=models["conditioner"] if mode == "quantum" else None,
        classical_layer=models["conditioner"] if mode == "classical" else None,
        latent_dim=config.latent_dim,
        conditioning_dim=config.conditioning_dim,
        device=config.device,
        diffusion_ready=models["diffusion"] is not None,
        gan_ready=models["gan"] is not None,
        diffusion_checkpoint=registry.to_project_relative(models["diffusion_checkpoint"])
        if models["diffusion_checkpoint"] else None,
        gan_checkpoint=registry.to_project_relative(models["gan_checkpoint"])
        if models["gan_checkpoint"] else None,
    )
    return pipeline, spec


def _metadata(ablation: str, spec: dict, class_label: int, sampling_method: str,
              ddim_steps: int, seed: Optional[int]) -> dict:
    return {
        "ablation": ablation,
        "ablation_name": spec["name"],
        "class_label": class_label,
        "quantum": spec["quantum"],
        "diffusion": spec["diffusion"],
        "gan": spec["gan"],
        "sampling_method": sampling_method,
        "diffusion_steps": ddim_steps if sampling_method == "ddim" else get_config().diffusion_timesteps,
        "seed": seed,
    }


def _image_entry(path: Path) -> dict:
    root = registry.generated_root()
    relative = path.relative_to(root).as_posix()
    entry = {
        "name": path.name,
        "ablation": relative.split("/")[0],
        "class": path.parent.name,
        "url": f"/static/generated/{relative}",
        "path": registry.to_project_relative(path),
    }
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        try:
            with sidecar.open("r", encoding="utf-8") as handle:
                meta = json.load(handle)
            entry["created_at"] = meta.get("created_at")
            entry["seed"] = meta.get("seed")
            entry["sampling_method"] = meta.get("sampling_method")
        except (OSError, json.JSONDecodeError):
            pass
    return entry


# --- Sampling ---------------------------------------------------------------

class GenerateRequest(BaseModel):
    class_label: Literal[0, 1] = 0
    num_images: int = 4
    ablation: Optional[AblationId] = None
    # Legacy flag interface (still accepted).
    use_quantum: bool = True
    use_diffusion: bool = True
    use_gan: bool = True
    sampling_method: Literal["ddim", "ddpm"] = "ddim"
    ddim_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    save: bool = True


@router.post("/generate")
def generate_images(request: GenerateRequest):
    """Generate up to 16 synthetic images and (by default) save them with JSON sidecars."""
    if not 1 <= request.num_images <= 16:
        raise HTTPException(422, "num_images must be between 1 and 16")
    if request.ablation is None and not request.use_diffusion and not request.use_gan:
        raise HTTPException(422, "Enable diffusion, GAN refinement, or both.")
    config = get_config()
    ablation = request.ablation or _ablation_from_flags(
        request.use_quantum, request.use_diffusion, request.use_gan
    )
    class_name = registry.CLASS_NAMES[request.class_label]
    ddim_steps = request.ddim_steps or config.ddim_steps
    if not 5 <= ddim_steps <= config.diffusion_timesteps:
        raise HTTPException(422, f"ddim_steps must be between 5 and {config.diffusion_timesteps}")

    guidance = config.guidance_scale if request.guidance_scale is None else request.guidance_scale
    if not 0.0 <= guidance <= 10.0:
        raise HTTPException(422, "guidance_scale must be between 0 and 10")
    pipeline, spec = _build_pipeline(ablation, class_name)
    try:
        with registry._lock:
            images = pipeline.generate(
                num_images=request.num_images,
                class_label=request.class_label,
                use_quantum=spec["quantum"],
                use_diffusion=spec["diffusion"],
                use_gan=spec["gan"],
                sampling_method=request.sampling_method,
                ddim_steps=ddim_steps,
                seed=request.seed,
                guidance_scale=guidance,
            )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(409, str(error)) from error

    saved = []
    if request.save:
        paths = pipeline.save_generated_images(
            images, class_name, str(registry.generated_root() / ablation),
            metadata=_metadata(ablation, spec, request.class_label, request.sampling_method,
                               ddim_steps, request.seed) | {"guidance_scale": guidance},
        )
        saved = [_image_entry(Path(p)) for p in paths]

    encoded = []
    for img_np in images:
        buffer = io.BytesIO()
        Image.fromarray(img_np).save(buffer, format="PNG")
        encoded.append(f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}")

    return {
        "images": encoded,
        "saved": saved,
        "saved_paths": [entry["path"] for entry in saved],
        "class": class_name,
        "num_generated": len(images),
        "ablation": ablation,
        "config": {
            "ablation": ablation,
            "ablation_name": spec["name"],
            "quantum": spec["quantum"],
            "diffusion": spec["diffusion"],
            "gan": spec["gan"],
            "sampling_method": request.sampling_method,
            "ddim_steps": ddim_steps,
            "guidance_scale": guidance,
            "seed": request.seed,
            "diffusion_checkpoint": pipeline.diffusion_checkpoint,
            "gan_checkpoint": pipeline.gan_checkpoint,
        },
        "disclaimer": "Synthetic research images — not real patient tissue and not for clinical use.",
    }


class BatchGenerateRequest(BaseModel):
    ablation: AblationId = "C"
    per_class: int = 100
    classes: list[Literal["benign", "malignant"]] = ["benign", "malignant"]
    sampling_method: Literal["ddim", "ddpm"] = "ddim"
    ddim_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = 42
    batch_size: int = 8


def _batch_generate_job(job, request: BatchGenerateRequest) -> dict:
    config = get_config()
    ddim_steps = request.ddim_steps or config.ddim_steps
    guidance = config.guidance_scale if request.guidance_scale is None else request.guidance_scale
    total = request.per_class * len(request.classes)
    done = 0
    written: dict[str, int] = {}
    for class_name in request.classes:
        label = registry.CLASS_NAMES.index(class_name)
        pipeline, spec = _build_pipeline(request.ablation, class_name)
        written[class_name] = 0
        chunk_index = 0
        while written[class_name] < request.per_class:
            job.check_cancelled()
            count = min(request.batch_size, request.per_class - written[class_name])
            seed = None if request.seed is None else request.seed + label * 1_000_003 + chunk_index * 7919
            with registry._lock:
                images = pipeline.generate(
                    num_images=count, class_label=label, use_quantum=spec["quantum"],
                    use_diffusion=spec["diffusion"], use_gan=spec["gan"],
                    sampling_method=request.sampling_method, ddim_steps=ddim_steps, seed=seed,
                    guidance_scale=guidance,
                )
            pipeline.save_generated_images(
                images, class_name, str(registry.generated_root() / request.ablation),
                prefix=f"synthetic_b{chunk_index:04d}",
                metadata=_metadata(request.ablation, spec, label, request.sampling_method,
                                   ddim_steps, seed) | {"guidance_scale": guidance},
            )
            written[class_name] += count
            done += count
            chunk_index += 1
            job.update(100.0 * done / total,
                       f"{class_name}: {written[class_name]}/{request.per_class} images saved",
                       generated=done, total=total)
    return {"ablation": request.ablation, "written": written,
            "directory": registry.to_project_relative(registry.generated_root() / request.ablation)}


@router.post("/generate/batch")
def generate_batch(request: BatchGenerateRequest):
    """Build a labelled synthetic dataset (used by classifier regimes C3 / C4)."""
    if not 1 <= request.per_class <= 2000:
        raise HTTPException(422, "per_class must be between 1 and 2000")
    if not request.classes:
        raise HTTPException(422, "Choose at least one class")
    request.batch_size = max(1, min(request.batch_size, 16))
    # Fail fast if checkpoints are missing instead of queueing a doomed job.
    for class_name in request.classes:
        _build_pipeline(request.ablation, class_name)
    job = job_manager.submit(
        "generate_batch",
        f"Generate {request.per_class}/class · ablation {request.ablation}",
        lambda job: _batch_generate_job(job, request),
        params=request.model_dump(),
    )
    return {"status": "started", "job": job.to_dict()}


# --- Gallery ----------------------------------------------------------------

@router.get("/generated")
def list_generated(
    ablation: Optional[str] = None,
    class_name: Optional[str] = Query(None, alias="class"),
    limit: int = 60,
    offset: int = 0,
):
    """List saved synthetic images (newest first) with counts per ablation and class."""
    root = registry.generated_root()
    counts = {}
    for key in registry.ABLATIONS:
        counts[key] = {name: len(list((root / key / name).glob("*.png"))) for name in registry.CLASS_NAMES}
    ablations = [ablation] if ablation else list(registry.ABLATIONS)
    classes = [class_name] if class_name else list(registry.CLASS_NAMES)
    files = []
    for key in ablations:
        if key not in registry.ABLATIONS:
            raise HTTPException(422, f"Unknown ablation {key}")
        for name in classes:
            files.extend((root / key / name).glob("*.png"))
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    page = files[offset: offset + max(1, min(limit, 500))]
    return {"total": len(files), "counts": counts, "images": [_image_entry(p) for p in page]}


def _safe_generated_path(ablation: str, class_name: str, filename: Optional[str] = None) -> Path:
    if ablation not in registry.ABLATIONS or class_name not in registry.CLASS_NAMES:
        raise HTTPException(422, "Unknown ablation or class")
    folder = (registry.generated_root() / ablation / class_name).resolve()
    if filename is None:
        return folder
    target = (folder / filename).resolve()
    if target.parent != folder or target.suffix != ".png":
        raise HTTPException(403, "Invalid file name")
    return target


@router.delete("/generated/{ablation}/{class_name}/{filename}")
def delete_generated(ablation: str, class_name: str, filename: str):
    target = _safe_generated_path(ablation, class_name, filename)
    if not target.is_file():
        raise HTTPException(404, "Image not found")
    target.unlink()
    target.with_suffix(".json").unlink(missing_ok=True)
    return {"deleted": filename}


@router.delete("/generated/{ablation}")
def clear_generated(ablation: str, class_name: Optional[str] = Query(None, alias="class")):
    if any(job.params.get("ablation") == ablation for job in job_manager.active("generate_batch")):
        raise HTTPException(409, "A batch generation for this ablation is running.")
    removed = 0
    for name in ([class_name] if class_name else registry.CLASS_NAMES):
        folder = _safe_generated_path(ablation, name)
        for png in folder.glob("*.png"):
            png.unlink()
            png.with_suffix(".json").unlink(missing_ok=True)
            removed += 1
    return {"removed": removed}


# --- Training jobs ----------------------------------------------------------

class TrainDiffusionRequest(BaseModel):
    conditioning: Literal["quantum", "classical"] = "quantum"
    epochs: int = 20  # additional epochs on top of the latest checkpoint
    learning_rate: Optional[float] = None
    resume: bool = True
    # Legacy field.
    use_quantum: Optional[bool] = None


def _train_diffusion_job(job, request: TrainDiffusionRequest) -> dict:
    import torch

    from backend.data.dataset_manager import assert_train_only, load_manifest
    from backend.data.tensor_cache import TensorBatches, build_tensor_cache
    from backend.models.factory import build_conditioner, build_diffusion
    from backend.training.train_diffusion import train_diffusion
    from backend.utils.logging_utils import ExperimentLogger
    from backend.utils.seed import set_seed

    config = get_config()
    set_seed(config.random_seed)
    records = load_manifest(config.manifest_path, "train")
    assert_train_only(records)
    images, labels = build_tensor_cache(
        records, config.image_size, Path(config.manifest_path).parent,
        progress=lambda i, n: job.update(None, f"Caching train images {i}/{n}"),
    )
    batches = TensorBatches(images, labels, config.diffusion_batch_size, config.device)
    checkpoint_dir = Path(config.checkpoint_dir) / "diffusion" / request.conditioning
    latest = checkpoint_dir / "latest.pt"
    resume_from = str(latest) if request.resume and latest.is_file() else None
    start_epoch = 0
    if resume_from:
        start_epoch = int(torch.load(latest, map_location="cpu", weights_only=False).get("epoch", -1)) + 1
    target_epochs = start_epoch + request.epochs
    model = build_diffusion(config)
    conditioner = build_conditioner(config, request.conditioning)
    logger = ExperimentLogger(config.log_dir, f"diffusion_{request.conditioning}", resume=bool(resume_from))
    logger.log_config(config.to_dict() | {"conditioning_mode": request.conditioning})
    job.update(1, f"Training {request.conditioning} diffusion on {len(records)} train-patient images, "
                  f"epochs {start_epoch + 1}–{target_epochs}"
               + (" (resuming)" if resume_from else ""))

    def batch_cb(epoch, step, steps, loss):
        job.check_cancelled()
        if step % 20 == 0 or step == steps:
            done = (epoch - start_epoch + step / steps) / request.epochs
            job.update(100.0 * done, None, loss=round(loss, 5))
            job.message = f"Epoch {epoch + 1}/{target_epochs} · batch {step}/{steps} · loss {loss:.4f}"

    def epoch_cb(epoch, total, loss):
        job.update(100.0 * (epoch - start_epoch) / request.epochs,
                   f"Epoch {epoch}/{total} · mean loss {loss:.5f}", epoch=epoch, epoch_loss=round(loss, 5))

    try:
        history = train_diffusion(
            model, batches, conditioner, config.latent_dim, target_epochs,
            request.learning_rate or config.diffusion_lr, config.diffusion_grad_accum,
            config.mixed_precision, str(checkpoint_dir), config.save_every_epochs,
            config.device, logger, progress_callback=epoch_cb, resume_from=resume_from,
            batch_callback=batch_cb, ema_decay=config.ema_decay,
            warmup_steps=config.diffusion_warmup_steps,
            sample_dir=str(Path(config.results_dir) / "samples" / f"diffusion_{request.conditioning}"),
            sample_every=config.diffusion_sample_every, guidance_scale=config.guidance_scale,
            diffusion_config={"beta_schedule": config.beta_schedule, "timesteps": config.diffusion_timesteps},
        )
    except JobCancelled:
        logger.finish("cancelled")
        raise
    except Exception:
        logger.finish("failed")
        raise
    logger.log_metrics({"best_loss": history["best_loss"]})
    logger.finish("completed")
    return {"best_loss": history["best_loss"], "epochs_completed": target_epochs}


@router.post("/train/diffusion")
def start_diffusion_training(request: TrainDiffusionRequest):
    if request.use_quantum is not None:
        request.conditioning = "quantum" if request.use_quantum else "classical"
    if not 1 <= request.epochs <= 500:
        raise HTTPException(422, "epochs must be between 1 and 500")
    if job_manager.active("train_diffusion"):
        raise HTTPException(409, "A diffusion training job is already running.")
    job = job_manager.submit(
        "train_diffusion", f"Train {request.conditioning} diffusion",
        lambda job: _train_diffusion_job(job, request), params=request.model_dump(),
    )
    return {"status": "started", "job": job.to_dict()}


class TrainGANRequest(BaseModel):
    mode: Literal["gan_only", "classical", "quantum"] = "quantum"
    class_name: Literal["benign", "malignant"] = "benign"
    epochs: int = 5
    learning_rate: Optional[float] = None


def _train_gan_job(job, request: TrainGANRequest) -> dict:
    from backend.training.run_gan import run_gan_training

    config = get_config()
    job.update(1, f"Preparing {request.mode} GAN for {request.class_name}")

    def pool_cb(done, total):
        job.check_cancelled()
        job.update(10.0 * done / total, f"Sampling diffusion pool {done}/{total}")

    def batch_cb(epoch, step, steps, loss):
        job.check_cancelled()
        if step % 10 == 0 or step == steps:
            job.update(10 + 90.0 * (epoch + step / steps) / request.epochs, None, g_loss=round(loss, 4))
            job.message = f"Epoch {epoch + 1}/{request.epochs} · batch {step}/{steps} · G loss {loss:.3f}"

    def epoch_cb(epoch, total, loss):
        job.update(10 + 90.0 * epoch / total, f"Epoch {epoch}/{total} · G loss {loss:.3f}", epoch=epoch)

    history = run_gan_training(
        config, request.mode, request.class_name, request.epochs, request.learning_rate,
        progress_callback=epoch_cb, batch_callback=batch_cb, pool_progress=pool_cb,
        message=lambda text: job.update(None, text),
    )
    return {"final_g_loss": history["g_losses"][-1] if history["g_losses"] else None}


@router.post("/train/gan")
def start_gan_training(request: TrainGANRequest):
    if not 1 <= request.epochs <= 500:
        raise HTTPException(422, "epochs must be between 1 and 500")
    if job_manager.active("train_gan"):
        raise HTTPException(409, "A GAN training job is already running.")
    job = job_manager.submit(
        "train_gan", f"Train {request.mode} GAN · {request.class_name}",
        lambda job: _train_gan_job(job, request), params=request.model_dump(),
    )
    return {"status": "started", "job": job.to_dict()}
