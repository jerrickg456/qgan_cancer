<div align="center">

<img src="docs/assets/qdiff-gan-hero.svg" width="100%" alt="QDiff-GAN animated architecture banner" />

# QDiff-GAN

### Quantum-Conditioned Diffusion-GAN for Synthetic Breast Histopathology and Explainable Diagnosis

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45-00C7B7?style=for-the-badge)](https://pennylane.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=071426)](https://react.dev/)

**Research software · simulated quantum circuits · not a medical device**

[Architecture](#architecture) · [Quick start](#quick-start) · [Experiments](#locked-experiment-design) · [Commands](#training-and-generation) · [Dashboard](#api-and-dashboard) · [Scientific safeguards](#scientific-safeguards)

</div>

---

QDiff-GAN is an evidence-first research implementation for testing whether a small simulated parameterized quantum circuit can provide useful conditioning to a class-conditional diffusion model. A residual GAN then refines the diffusion output, and an EfficientNet-B0 classifier measures whether classical or quantum synthetic images change downstream benign-versus-malignant performance.

The repository is deliberately strict about research validity:

- BreakHis is split by **patient**, never by individual image.
- Diffusion and GAN training accept **train-split records only**.
- Generated images require real trained checkpoints; random weights and procedural drawings are rejected.
- Classifier predictions come from learned EfficientNet logits, not hand-written image heuristics.
- Empty experiments remain empty. No FID, KID, accuracy, or AUC values are fabricated.
- Every generated PNG receives a JSON provenance sidecar.

## Project status (v2)

Every stage now runs end to end on a 4 GB RTX 3050 laptop GPU and is driven from the dashboard or the CLI.

| Area | State | Evidence |
|---|---:|---|
| BreakHis discovery + patient split | ✅ Verified | 7,909 images, 81 patients, zero cross-split overlap |
| Quantum conditioning | ✅ Verified | Exact batched PyTorch state-vector simulation of the PQC, matches PennyLane `default.qubit` to 3e-7 (values and gradients); 571 ms → 9 ms per batch |
| Quantum diffusion (C) | ✅ Trained | 120 epochs, v-prediction, cosine schedule, EMA, classifier-free guidance |
| Classical diffusion (B) | ✅ Trained | Identical budget and architecture (capacity-matched MLP conditioner) |
| GAN refiners / GAN-only (A) | ✅ Trained | Class-specific; Gram-matrix VGG texture loss |
| Class fidelity | ✅ Measured | Real-data classifier recognises the intended class of 84% of quantum samples (guidance 3.0; chance = 50%) |
| Classifiers C1 / C3 / C4 | ✅ Measured | See results below |
| Evaluation suite | ✅ Measured | FID, KID, linear-probe two-sample test, calibrated memorization check |
| Automated tests | ✅ Passing | `34 passed` |

### Measured results

Generation quality (1,000 synthetic images per set vs a class-matched real reference set from train patients):

| Set | Pipeline | FID ↓ | KID ↓ | Separability by linear probe (50% ideal) | Near-duplicates |
|---|---|---:|---:|---:|---:|
| A | GAN only | 143.7 | 0.113 | 99.3% ± 0.3 | 0 |
| B | Classical diffusion + GAN | **71.6** | **0.038** | 86.0% ± 0.9 | 0 |
| C | Quantum diffusion + GAN | 77.6 | 0.041 | **84.3% ± 1.7** | 0 |

The previous prototype's quantum generator measured FID 451 / KID 0.558 (pure noise). The GAN-only baseline mode-collapses. Quantum (C) and classical (B) conditioning reach comparable quality: B is slightly better by FID/KID, C slightly harder to separate from real tissue. With this sample size neither difference is conclusive.

Downstream diagnosis (EfficientNet-B0, 12 epochs, identical seed; synthetic images only added to *training* data):

| Regime | Training data | Test acc | Test F1 | Test ROC-AUC | Test specificity |
|---|---|---:|---:|---:|---:|
| C1 | 5,315 real | 83.2% | 0.883 | 0.884 | 63.6% |
| C3 | real + 1,000 classical synthetic (B) | 83.1% | 0.888 | 0.893 | 53.5% |
| C4 | real + 1,000 quantum synthetic (C) | 82.4% | 0.877 | 0.864 | 63.8% |
| C4-filtered | real + 782 quantum synthetic kept by the C1 teacher (confidence ≥ 0.9) | **85.3%** | **0.897** | **0.925** | **69.3%** |
| C4-balanced | real + 1,843 quantum synthetic benign (class-balanced) | 82.2% | 0.882 | 0.875 | 49.6% |

Test = 1,575 images from 15 held-out patients. Adding *all* synthetic images (C3, C4) gives no measurable benefit: those differences are within single-run variance. A likely reason is the resolution gap, since synthetic 64×64 images upsampled to 224×224 are blurrier than real 700×460 scans.

Follow-up (`python scripts/run_synthetic_variants.py`): with a single seed, **teacher-filtered** quantum synthetic data (C4-filtered) beat the real-only baseline on every test metric. Class-balancing with synthetic benign images (C4-balanced) hurt specificity, which suggests synthetic benign tissue is not yet faithful enough to stand in for real benign tissue. The teacher C1 is trained on train patients only, so filtering does not leak validation or test information.

Multi-seed check (`python scripts/run_seed_study.py`, 3 training seeds, test set):

| Regime | Accuracy | ROC-AUC | Specificity |
|---|---:|---:|---:|
| C1 · real only | 82.6% ± 1.2 | 0.883 ± 0.004 | 59.9% ± 3.3 |
| C4-filtered | 83.2% ± 2.6 | 0.884 ± 0.049 | 63.2% ± 10.6 |

**The single-seed gain does not hold up.** Averaged over seeds, C4-filtered matches the real-only baseline, and adding synthetic images makes training markedly less stable (per-seed AUC 0.925 / 0.897 / 0.829). Conclusion: in this setup, quantum-generated 64×64 images reach realistic tissue texture and class fidelity, but do not yet provide a reliable diagnostic benefit. Higher-resolution generation is the most promising next step.

> Research software. Quantum circuits are simulated on classical hardware; no quantum advantage is claimed. Synthetic images are not patient data and nothing here is for clinical use.

### Running the app

```powershell
.\run_app.ps1            # builds the UI if needed, then serves UI + API on http://127.0.0.1:8000
.\run_app.ps1 -Dev       # API on :8000 plus Vite hot-reload UI on :5173
```

The React dashboard (React Bits components, light and dark themes) has pages for Overview, Dataset, Quantum circuit, Generate, Training, Classify, Explain and Results. Training, batch generation and evaluation run as background jobs with live progress and a Stop button, queued one at a time on the GPU.

## Architecture

```mermaid
flowchart LR
    A[BreakHis images] --> B[Patient-level manifest]
    B -->|train patients only| C[64×64 H&E preprocessing]
    C --> D{Conditioning ablation}
    D -->|Classical| E[Capacity-matched MLP]
    D -->|Quantum| F[4-qubit PQC]
    F --> G[Learned 4 → 128 projection]
    E --> H[Conditional UNet DDPM]
    G --> H
    H --> I[50-step DDIM sampling]
    I --> J[Residual GAN refiner]
    J --> K[Synthetic benign / malignant PNG + JSON]
    K --> L[EfficientNet-B0 at 224×224]
    A --> L
    L --> M[Metrics + Grad-CAM]
    K --> N[FID · KID · realism · memorization]
```

### Why the build order matters

The pipeline follows a serial validation strategy:

1. Validate the real dataset and preprocessing.
2. Train the classical diffusion baseline until sample grids show tissue-like structure.
3. Replace only the conditioner with the capacity-matched quantum layer.
4. Train GAN refinement after diffusion works.
5. Generate labeled experiment batches with checkpoint provenance.
6. Train C1/C3/C4 classifiers and run the evaluation suite.

This isolates failures. If the classical DDPM cannot learn tissue structure, adding a quantum circuit or GAN cannot make the comparison scientifically meaningful.

## Locked experiment design

### Generative ablations

| ID | Input path | Conditioning | GAN | Purpose |
|---|---|---|---|---|
| **A** | Image-shaped Gaussian noise | None | GAN-only model | Non-diffusion baseline |
| **B** | DDIM sample | Classical MLP | Residual refiner | Capacity-matched classical baseline |
| **C** | DDIM sample | 4-qubit PQC + projection | Residual refiner | Full quantum-conditioned system |

GAN-only and refinement checkpoints are trained separately per class. This keeps the A configuration labeled even though the refiner itself has no class-embedding input.

### Classifier regimes

| ID | Training data | Validation data |
|---|---|---|
| **C1** | Real train-patient images | Real validation-patient images |
| **C3** | Real + classical synthetic B | Real validation-patient images |
| **C4** | Real + quantum synthetic C | Real validation-patient images |

The test split is held back for final reporting. Synthetic data is never added to validation or test.

## Dataset contract

The dataset is private runtime input and must not be committed. Expected local layout:

```text
qgan_cancer/
└── BreakHis - Breast Cancer Histopathological Database/
    └── dataset_cancer_v1/
        └── dataset_cancer_v1/
            └── classificacao_binaria/
                ├── 40X/
                │   ├── benign/
                │   └── malignant/
                ├── 100X/
                ├── 200X/
                └── 400X/
```

`scripts/prepare_dataset.py` parses the filename into diagnosis, subtype, magnification and the complete patient identifier. It then performs a class-stratified 70/15/15 split at patient level.

Current local preparation snapshot:

| Split | Patients | Images | Benign | Malignant |
|---|---:|---:|---:|---:|
| Train | 55 | 5,310 | 1,731 | 3,579 |
| Validation | 11 | 1,019 | 258 | 761 |
| Test | 15 | 1,575 | 486 | 1,089 |
| **Total** | **81** | **7,904** | **2,475** | **5,429** |

The exact split is seed-controlled. Runtime outputs are written to:

```text
data/processed/breakhis_manifest.jsonl
results/dataset_stats.json
results/dataset_preview.png
```

These are ignored by Git because manifests may reveal local file paths and dataset identifiers.

## Quick start

### 1. Create the supported environment

The research environment is pinned to Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA build on an NVIDIA machine:

```powershell
python -m pip install -r requirements-cuda.txt
```

For CPU-only development or CI:

```powershell
python -m pip install -r requirements-cpu.txt
```

Verify the runtime:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 3. Enable plain-language Grad-CAM explanations

The explainability page sends Grad-CAM summary statistics to Groq and displays a
clear explanation of what the heatmap means. The uploaded image is not sent to
Groq. Configure the key in the backend environment; never commit it to a file:

```powershell
Copy-Item .env.example .env
# Edit .env and replace the placeholder with your Groq key.
```

The backend loads `.env` from the repository root when it starts. Restart the
backend after changing the file.

If `GROQ_API_KEY` is not set or the service is unavailable, the page displays a
local explanation and keeps the Grad-CAM images available.

If `nvidia-smi` sees a GPU but PyTorch prints `False`, a CPU-only PyTorch wheel is installed. Reinstall from `requirements-cuda.txt` inside the active Python 3.11 virtual environment.

### 4. Prepare and inspect BreakHis

```powershell
python scripts/prepare_dataset.py
```

Open `results/dataset_preview.png`. Do not begin model training if tissue colors are washed out, corrupted, or incorrectly normalized.

### 3. Run fast verification

```powershell
python -m pytest -q
python scripts/train_diffusion.py --conditioning classical --smoke-test
python scripts/train_diffusion.py --conditioning quantum --smoke-test
```

Smoke tests perform a real model forward pass, but do not update weights or create a trained checkpoint.

## Training and generation

### Phase A — GAN-only baseline

```powershell
python scripts/train_gan_refiner.py --mode gan_only --class-name benign
python scripts/train_gan_refiner.py --mode gan_only --class-name malignant

python scripts/generate_images.py --ablation A --class-name benign --num-images 500
python scripts/generate_images.py --ablation A --class-name malignant --num-images 500
```

### Phase B — classical diffusion + GAN

```powershell
python scripts/train_diffusion.py --conditioning classical

python scripts/train_gan_refiner.py --mode classical --class-name benign
python scripts/train_gan_refiner.py --mode classical --class-name malignant

python scripts/generate_images.py --ablation B --class-name benign --num-images 500
python scripts/generate_images.py --ablation B --class-name malignant --num-images 500
```

Resume interrupted diffusion training:

```powershell
python scripts/train_diffusion.py --conditioning classical --resume checkpoints/diffusion/classical/latest.pt
```

### Phase C — quantum diffusion + GAN

```powershell
python scripts/train_diffusion.py --conditioning quantum

python scripts/train_gan_refiner.py --mode quantum --class-name benign
python scripts/train_gan_refiner.py --mode quantum --class-name malignant

python scripts/generate_images.py --ablation C --class-name benign --num-images 500
python scripts/generate_images.py --ablation C --class-name malignant --num-images 500
```

The PennyLane `default.qubit` simulator runs in fp32 with `diff_method="backprop"`. The convolutional network may use CUDA mixed precision, but the quantum boundary explicitly disables autocast.

### Classifier experiments

```powershell
python scripts/train_classifier.py --regime C1
python scripts/train_classifier.py --regime C3
python scripts/train_classifier.py --regime C4
```

EfficientNet-B0 receives both real and generated 64×64 inputs after bicubic upsampling to 224×224. Upsampling does not restore lost microscopic detail; this is an explicit limitation of the core experiment.

### Evaluation

```powershell
python scripts/evaluate.py
```

The consolidated report is written to `results/evaluation_report.json`. It contains measured values only, along with the Git commit, sample counts, preprocessing description, checkpoint provenance and the FID/KID sample-size caveat.

### One-command experiment runner

Inspect the ordered commands without starting a long run:

```powershell
python scripts/run_experiment.py full-core --dry-run
```

Run the complete core pipeline:

```powershell
python scripts/run_experiment.py full-core
```

Named partial runs are available: `gan-only`, `classical`, `quantum`, `classifiers`, and `evaluation`.

## Configuration

[`config/config.yaml`](config/config.yaml) is the single source of truth.

| Section | Important defaults |
|---|---|
| Dataset | all magnifications, 70/15/15 patient split, seed 42 |
| Generative image | 64×64 RGB, normalized to `[-1, 1]` |
| Classifier boundary | 224×224 bicubic, ImageNet normalization |
| Quantum | 4 qubits, 2 layers, `default.qubit`, backprop, fp32 |
| Conditioning | latent 64, class embedding 16, output embedding 128 |
| DDPM | 1,000 timesteps, linear beta schedule, DDIM preview at 50 steps |
| UNet | channels 64/128/128/256, 8×8 bottleneck attention |
| Memory controls | batch 2, gradient accumulation 8, AMP, checkpointed UNet blocks |
| GAN | 6 residual blocks, PatchGAN, LSGAN + VGG + content loss |
| Classifier | pretrained EfficientNet-B0, C1/C3/C4 regimes |

Change hyperparameters in YAML rather than editing training code.

## API and dashboard

Start the FastAPI service:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

API documentation is available at `http://127.0.0.1:8000/docs`.

Start the React dashboard in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

On systems where another application owns IPv6 `localhost:5173`, using the explicit IPv4 address above prevents the browser from opening the wrong project.

Key API behavior:

- `GET /api/health` reports the actual Python/PyTorch device.
- `GET /api/models/status` reports strict checkpoint readiness for each frontend model combination.
- `POST /api/dataset/analyze` analyzes the real configured dataset; there is no silent demo substitution.
- `POST /api/generate` returns HTTP 409 if the requested trained checkpoint is missing.
- `POST /api/classify` and `POST /api/explain` require the configured trained classifier regime.
- `POST /api/train/gan` intentionally directs users to the explicit CLI because GAN mode and class must be named.

## Output provenance

Generated batches follow this layout:

```text
data/generated/
├── A/
│   ├── benign/
│   └── malignant/
├── B/
└── C/
```

Every image has a same-name `.json` sidecar:

```json
{
  "ablation": "C",
  "class": "malignant",
  "class_label": 1,
  "quantum": true,
  "diffusion": true,
  "gan": true,
  "sampling_method": "ddim",
  "diffusion_steps": 50,
  "seed": 42,
  "diffusion_checkpoint": "checkpoints/diffusion/quantum/best.pt",
  "gan_checkpoint": "checkpoints/gan/quantum/malignant/latest.pt"
}
```

## Evaluation interpretation

| Metric | Direction | Meaning |
|---|---:|---|
| FID | ↓ | Distance between real and generated Inception feature distributions |
| KID | ↓ | Unbiased polynomial-kernel distribution distance |
| Realism accuracy | toward 50% | Ability of a separate CNN to distinguish real from synthetic |
| Nearest-neighbor distance | ↑ | Feature-space novelty relative to real training images |
| Classifier F1 / ROC-AUC | ↑ | Downstream diagnostic discrimination under C1/C3/C4 |

FID and KID are resized and converted through the same TorchMetrics Inception path for every ablation. With roughly 500 images per class, use them for **relative A/B/C comparison**. Absolute FID values are noisy at small sample sizes and should not be compared casually with papers using much larger sets.

The memorization check is a warning diagnostic, not a formal privacy guarantee.

## Scientific safeguards

### Leakage prevention

```text
patient ID ──> exactly one of train / validation / test
                         │
                         └── generators see train only
                                     │
                                     └── synthetic images augment classifier train only
```

`assert_train_only()` raises immediately when a val/test record reaches diffusion or GAN training.

### Capacity-matched conditioning

The 4-qubit circuit emits four Pauli-Z expectation values. Feeding only four values to the UNet would create an unfair bottleneck against the classical baseline. Both paths therefore terminate in a learned 128-dimensional conditioning vector:

```text
Classical: latent + class → projection → MLP → 128
Quantum:   latent + class → 4 angles → PQC → 4 measurements → projection → 128
```

### Honest failure behavior

Missing checkpoints are errors. The code does not silently produce procedural “histopathology,” label random noise as trained output, or replace neural predictions with a handcrafted heuristic.

## Repository map

```text
qgan_cancer/
├── backend/
│   ├── api/                  # FastAPI routes and checkpoint guards
│   ├── data/                 # BreakHis parser, split manager, transforms
│   ├── evaluation/           # FID/KID, realism, novelty, classifier metrics
│   ├── experiments/          # Run metadata and comparison tables
│   ├── generation/           # Strict end-to-end generation pipeline
│   ├── models/               # DDPM, quantum layer, GAN, classifier, Grad-CAM
│   ├── training/             # Reusable training loops
│   └── utils/                # Seeds and structured logging
├── config/config.yaml        # Single source of truth
├── data/README.md            # Dataset handling contract
├── docs/assets/              # Animated README artwork
├── frontend/                 # React + Vite research dashboard
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_diffusion.py
│   ├── train_gan_refiner.py
│   ├── generate_images.py
│   ├── train_classifier.py
│   ├── evaluate.py
│   └── run_experiment.py
├── tests/
├── requirements-cpu.txt
├── requirements-cuda.txt
└── requirements.txt
```

## Troubleshooting

<details>
<summary><strong>CUDA is available in nvidia-smi but not in PyTorch</strong></summary>

Confirm the active interpreter with `Get-Command python`. Activate the Python 3.11 virtual environment, uninstall CPU wheels, and reinstall `requirements-cuda.txt`. The NVIDIA driver can support CUDA while the selected PyTorch package remains CPU-only.

</details>

<details>
<summary><strong>Dataset preparation says the manifest is missing</strong></summary>

Check the path in `config/config.yaml`, preserve the expected `classificacao_binaria/{magnification}/{class}` layout, then run `python scripts/prepare_dataset.py`.

</details>

<details>
<summary><strong>Generation returns “trained checkpoint required”</strong></summary>

This is intentional. Train the matching diffusion/GAN ablation first. Configuration B cannot use C checkpoints, and benign/malignant GAN checkpoints are separate.

</details>

<details>
<summary><strong>Samples remain noise after many epochs</strong></summary>

Check the saved preview, confirm inputs are in `[-1,1]`, inspect loss for NaNs, lower the learning rate, and verify the conditioning tensor reaches FiLM blocks. Do not proceed to GAN refinement until classical DDIM grids show tissue-like structure.

</details>

## Reproducibility checklist

- [ ] Python 3.11 environment recorded
- [ ] CUDA device and VRAM recorded
- [ ] `config/config.yaml` snapshot saved with the run
- [ ] Git commit stored in experiment metadata
- [ ] Dataset manifest regenerated with seed 42
- [ ] Patient overlap assertion passed
- [ ] Checkpoint path recorded in every generated sidecar
- [ ] Raw JSON/CSV metrics preserved without manual edits
- [ ] Sample grids visually reviewed at training checkpoints
- [ ] Research disclaimer retained in every Grad-CAM output

## Research disclaimer

QDiff-GAN is a research prototype. Quantum circuits are simulated on classical hardware with PennyLane. The project makes no claim of quantum speedup, quantum advantage, clinical validity, or diagnostic approval. Synthetic images, classifier outputs, confidence scores, and Grad-CAM heatmaps must not be used for patient care.

---

<div align="center">

Built for reproducible comparison, honest negative results, and inspectable evidence.

**Repository:** [github.com/jerrickg456/qgan_cancer](https://github.com/jerrickg456/qgan_cancer)

</div>
