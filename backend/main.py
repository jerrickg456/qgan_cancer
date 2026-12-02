"""
FastAPI backend for the Quantum Diffusion-Enhanced GAN dashboard.

Provides REST API endpoints for dataset management, model training,
image generation, classification, explainability, and experiments.
"""

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv(Path(__file__).parent.parent / ".env")

from backend.config import get_config, PROJECT_ROOT
from backend.utils.seed import set_seed

# Import API routers
from backend.api.system import router as system_router
from backend.api.dataset import router as dataset_router
from backend.api.generation import router as generation_router
from backend.api.classification import router as classification_router
from backend.api.explainability import router as explainability_router
from backend.api.experiments import router as experiments_router
from backend.api.quantum import router as quantum_router
from backend.api.jobs import router as jobs_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — initialize on startup."""
    config = get_config()
    set_seed(config.random_seed)
    print(f"\n{'='*60}")
    print(f"  {config.project_name}")
    print(f"  Device: {config.device}")
    gpu_info = config.get_gpu_info()
    if gpu_info["cuda_available"]:
        print(f"  GPU: {gpu_info['gpu_name']}")
        print(f"  VRAM: {gpu_info['vram_total_gb']} GB")
    print(f"{'='*60}\n")
    yield
    print("\nShutting down...")


app = FastAPI(
    title="Quantum Diffusion-Enhanced GAN",
    description=(
        "Synthetic Breast Histopathology Image Generation "
        "and Explainable Cancer Diagnosis — Research Dashboard"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files for generated images
generated_dir = PROJECT_ROOT / "data" / "generated"
generated_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static/generated", StaticFiles(directory=str(generated_dir)), name="generated")
samples_dir = PROJECT_ROOT / "results" / "samples"
samples_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static/samples", StaticFiles(directory=str(samples_dir)), name="samples")

# Register API routers
app.include_router(system_router, prefix="/api", tags=["System"])
app.include_router(dataset_router, prefix="/api", tags=["Dataset"])
app.include_router(generation_router, prefix="/api", tags=["Generation"])
app.include_router(classification_router, prefix="/api", tags=["Classification"])
app.include_router(explainability_router, prefix="/api", tags=["Explainability"])
app.include_router(experiments_router, prefix="/api", tags=["Experiments"])
app.include_router(quantum_router, prefix="/api", tags=["Quantum"])
app.include_router(jobs_router, prefix="/api", tags=["Jobs"])

# Serve the built React dashboard (frontend/dist) when present, so
# `uvicorn backend.main:app` alone gives the full app on http://127.0.0.1:8000.
frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    from fastapi.responses import FileResponse

    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str):
        if full_path.startswith(("api/", "static/", "docs", "openapi.json", "redoc")):
            from fastapi import HTTPException

            raise HTTPException(404)
        candidate = (frontend_dist / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(frontend_dist.resolve()):
            return FileResponse(candidate)
        return FileResponse(frontend_dist / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)
