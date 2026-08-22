# Quantum Diffusion-Enhanced GAN for Synthetic Breast Histopathology Image Generation and Explainable Cancer Diagnosis

A complete research system for synthetic breast histopathology image generation, hybrid quantum-classical latent conditioning, GAN refinement, and explainable cancer classification.

---

## Key Features

1. **Hybrid Quantum-Classical Latent Conditioning**: Simulated Parameterized Quantum Circuit (PQC) using PennyLane (`default.qubit`) with 4 qubits, 2 variational layers, angle encoding ($R_y$), trainable rotations ($R_z, R_y$), and CNOT entanglement.
2. **Lightweight DDPM**: UNet (~2M parameters) with sinusoidal time embeddings, class/quantum conditioning via FiLM (Feature-wise Linear Modulation), and mixed precision (`torch.cuda.amp`).
3. **GAN Refinement**: ResNet-based generator with 6 residual blocks and PatchGAN discriminator trained with adversarial, perceptual (VGG-16), and content preservation losses.
4. **EfficientNet-B0 Classifier & Grad-CAM**: Fine-tuned classifier for benign vs. malignant prediction with visual Grad-CAM interpretability heatmaps.
5. **Rigorous Evaluation Framework**: Includes FID, KID, feature-space diversity, auxiliary Realism Test classifier, and Nearest-Neighbor Memorization Check.
6. **Experiment Manager**: Modular tracking of ablation studies (A–F) and classifier synthetic data augmentation experiments (C1–C4).
7. **FastAPI Backend + Modern React Dashboard**: Sleek dark navy UI with Vite, Tailwind CSS v4, live quantum circuit diagrams, and interactive generation controls.

---

## Hardware Requirements

- **GPU**: NVIDIA RTX 3050 (4 GB VRAM) or higher
- **RAM**: 8 GB minimum
- **OS**: Windows / Linux
- **PyTorch**: 2.x with CUDA 12.x support

---

## Installation & Setup

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Backend API
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Interactive API docs available at: `http://127.0.0.1:8000/docs`

### 3. Run Frontend UI
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Running Tests

Run the complete automated test suite:
```powershell
python -m pytest -v
```

---

## Project Architecture

```text
BreakHis / BACH Dataset
          ↓
  Preprocessing & Normalization
          ↓
 Hybrid Quantum Layer (PennyLane PQC)
          ↓
    Lightweight DDPM (UNet)
          ↓
   GAN Image Refinement
          ↓
 Generated Histopathology Image
          ↓
  EfficientNet-B0 Classifier → Grad-CAM Explainability
```

---

## Experiment Matrix

### Generative Ablation Studies (A–F)
- **Config A**: GAN only
- **Config B**: Diffusion only
- **Config C**: Diffusion + GAN
- **Config D**: Quantum + Diffusion
- **Config E**: Quantum + Diffusion + GAN (Full System)
- **Config F**: Classical + Diffusion + GAN

### Classifier Experiments (C1–C4)
- **C1**: Real data only
- **C2**: Real + Standard Augmentation
- **C3**: Real + Classical Synthetic Data
- **C4**: Real + Quantum Synthetic Data

---

## Research Disclaimer

This project is a research implementation evaluating quantum-classical machine learning architectures for biomedical image synthesis. 
- Quantum circuits are simulated on classical hardware using PennyLane `default.qubit`.
- No quantum speedup, quantum advantage, or clinical diagnostic claim is made.
- Synthetic images and Grad-CAM heatmaps are provided strictly for research evaluation.
