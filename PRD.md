# Product Requirements Document (PRD)

## 1. Product Overview

QDiff-GAN is a research platform for exploring whether a simulated quantum-conditioned diffusion model can improve synthetic breast histopathology generation and downstream diagnostic modeling. The project combines patient-safe dataset preparation, conditional diffusion training, residual GAN refinement, classifier evaluation, explainability analysis, and a web dashboard for experimentation.

The system is designed primarily for research and technical validation rather than clinical deployment. It is not a medical device and does not claim clinical readiness or patient care use.

## 2. Problem Statement

Medical imaging research often faces a scarcity of labeled pathology datasets and a need to investigate synthetic data augmentation strategies without introducing leakage or over-optimistic evaluation. This project addresses that challenge by:

- preparing a patient-disjoint BreakHis dataset split
- training class-conditional diffusion models under classical and quantum conditioning variants
- refining generated samples with a residual GAN
- measuring downstream classifier impact under controlled experimental regimes
- exposing generated artifacts and metrics through a dashboard and API

The key technical motivation is to compare a capacity-matched classical conditioning path against a 4-qubit parameterized quantum circuit conditioning path, and evaluate whether the quantum path offers meaningful value under controlled conditions.

## 3. Product Goal

Build a reproducible research workflow that allows users to:

1. ingest and validate BreakHis data according to patient-level split rules
2. train and compare classical vs quantum conditioning models
3. generate synthetic benign and malignant tissue images with provenance metadata
4. evaluate synthetic data quality and downstream classifier performance
5. inspect model explanations and experiment results in a dashboard

## 4. Target Users

### Primary Users
- ML researchers studying generative models for medical imaging
- Graduate students or lab teams evaluating synthetic data augmentation strategies
- Scientific engineers working in reproducible computational research

### Secondary Users
- Dataset maintainers preparing manifest and split metadata
- Analysts comparing experimental metrics across ablations
- Developers validating API and backend services

## 5. Use Cases

### 5.1 Dataset preparation
- Import the BreakHis raw dataset structure
- Parse patient, subtype, diagnosis, and magnification metadata
- Create patient-disjoint train/validation/test splits
- Inspect dataset quality, counts, and tissue preview

### 5.2 Classical and quantum model training
- Train diffusion models with classical or quantum conditioning
- Perform smoke tests without updating weights when requested
- Resume long-running experiments from checkpoints

### 5.3 Synthetic generation
- Generate labeled synthetic benign and malignant images for each ablation
- Save PNG outputs with same-name JSON provenance sidecars
- Enforce checkpoint readiness and explicit ablation matching

### 5.4 Model evaluation
- Measure FID, KID, realism, novelty, and classifier performance
- Ensure evaluation is performed only on valid configured checkpoints and splits
- Produce comparison tables and experiment metadata

### 5.5 Explainability and diagnosis support
- Run classifier inference on real or synthetic images
- Generate Grad-CAM visual explanations for model attention
- Provide plain-language summaries via Groq-backed explanation service when configured

### 5.6 Dashboard operations
- Check system health and model readiness
- Analyze dataset characteristics
- Trigger generation and classification flows
- Review experiment summaries and metrics through the frontend UI

## 6. Product Scope

### In Scope
- Python 3.11 research environment
- BreakHis preprocessing and patient-level manifest generation
- Diffusion model training with classical and quantum conditioning
- Residual GAN refinement for synthetic image enhancement
- EfficientNet-based classification and explainability
- Metric evaluation suite for realism and diagnostic quality
- FastAPI backend and React/Vite frontend dashboard
- Strict provenance and checkpoint validation

### Out of Scope
- Clinical deployment or medical decision support
- Production-grade model serving with SLA guarantees
- Real-time patient diagnosis workflows
- Broad generalization beyond the BreakHis binary classification setup
- End-user deployment in regulated healthcare environments

## 7. Functional Requirements

### 7.1 Dataset and preprocessing
- The system shall parse BreakHis dataset files into a standardized manifest.
- The system shall enforce patient-level splitting to prevent overlap across train/validation/test.
- The system shall support preprocessing to 64x64 normalized image inputs for generative training.
- The system shall store metadata and dataset statistics in result files.
- The system shall reject silently invalid dataset layouts or missing manifest data.

### 7.2 Generative model pipeline
- The system shall support ablation A, B, and C configurations:
  - A: GAN-only baseline
  - B: classical diffusion + GAN
  - C: quantum diffusion + GAN
- The system shall allow classical conditioning and quantum conditioning modes.
- The system shall require trained checkpoints before generation is allowed.
- The system shall produce generated images with matching class labels and provenance JSON sidecars.

### 7.3 Training workflow
- The system shall support training commands for diffusion, GAN refinement, and classifier regimes.
- The system shall allow smoke tests for rapid validation without model weight updates.
- The system shall support resume behavior for training continuation.
- The system shall use a single configuration source, config/config.yaml, for core settings.

### 7.4 Evaluation and comparison
- The system shall compute FID and KID values for generated batches.
- The system shall compute realism and memorization diagnostics.
- The system shall support classifier training under regimes C1, C3, and C4.
- The system shall persist evaluation reports with experiment metadata and checkpoint provenance.

### 7.5 API and dashboard
- The backend shall provide health checks and model readiness endpoints.
- The API shall expose dataset analysis, generation, classification, explainability, and experiments endpoints.
- The frontend shall allow users to monitor model status and generate outputs based on trained checkpoints.
- The frontend shall present diagnostics and summary results in a research dashboard.

### 7.6 Explainability
- The system shall generate Grad-CAM heatmaps for classifier decisions.
- The system shall provide plain-language explanation summaries when Groq API configuration is available.
- The system shall fall back to a local explanation if external API access is unavailable.

## 8. Non-Functional Requirements

### Performance
- The system must support training on GPU when available and CPU fallback when not.
- The system should minimize unnecessary repeated dataset loading during batch generation and evaluation.
- The project should support reproducible long-run experiments with saved metadata.

### Reliability
- The system shall fail loudly when required checkpoints are missing.
- The system shall prevent train/validation/test leakage during generation and evaluation.
- The system shall preserve experiment provenance and dataset metadata for auditability.

### Security and Privacy
- The project shall not expose or commit private dataset contents.
- External API keys shall not be committed into source control.
- Synthetic outputs and explanations shall be clearly marked as research artifacts, not clinical outputs.

### Maintainability
- Configuration values should be centralized in config/config.yaml.
- Training and evaluation scripts should be runnable from the command line without modifying code for common experiment flows.
- Code should be structured around backend modules for data, generation, models, evaluation, and experiments.

## 9. Product Constraints

- The system depends on the private BreakHis dataset and local file organization.
- A GPU-capable environment is recommended for efficient training.
- Results are explicitly research-only and cannot be treated as clinical evidence.
- The generation pipeline is limited by the realism and convergence quality of the current implementation.
- The project intentionally prioritizes honest scientific reporting over publication-style optimism.

## 10. User Stories

### Researcher story
As a researcher, I want to compare classical and quantum conditioning under the same dataset split so that I can assess the effect of quantum conditioning on image generation quality and downstream diagnosis.

### Dataset engineer story
As a dataset engineer, I want patient-level dataset manifests and stats so that I can validate split correctness and avoid leakage.

### ML engineer story
As an ML engineer, I want training scripts, config control, and checkpoint guarding so that I can run reproducible experiments and avoid invalid generation requests.

### Analyst story
As an analyst, I want evaluation reports and generated provenance metadata so that I can compare FID, KID, realism, and classifier metrics across ablations.

### Dashboard user story
As a dashboard user, I want health checks and model status information so that I can quickly know whether the required pipeline components are ready.

## 11. Functional Priorities

### MVP (must-have)
- patient-level dataset preparation
- classical and quantum diffusion training paths
- GAN refinement and generation output creation
- strict checkpoint validation
- classifier training and evaluation flows
- API and dashboard smoke coverage

### Post-MVP / research extension
- more robust convergence optimization for generator realism
- expanded benchmarks and comparison plots
- richer experiment tracking and run comparisons
- stronger automation for model deployment and artifact cataloging

## 12. Success Metrics

The product is successful when the following objectives are met:

- dataset split integrity is verified and protected from leakage
- users can train and compare classical and quantum conditioning workflows
- synthetic generation runs produce valid artifacts with provenance metadata
- evaluator metrics can be compared across A/B/C ablations
- classifier regimes C1, C3, and C4 are reproducibly executable
- the API and dashboard can surface pipeline status without manual repo inspection

## 13. Risks and Mitigations

### Risk: generator realism remains noisy
- Mitigation: maintain honest reporting, visual inspection, and explicit caveats in output and documentation

### Risk: model leakage across train/validation/test
- Mitigation: enforce patient-level splits, strict assertions, and explicit checkpoint guards

### Risk: missing dependencies or environment mismatches
- Mitigation: document required Python version, CUDA/CPU install paths, and environment validation commands

### Risk: over-claiming scientific significance
- Mitigation: require provenance, metrics caveats, and research disclaimers in UI and docs

## 14. Release Plan

### Phase 1: Research foundation
- dataset preparation, split validation, and build environment
- smoke-test pipeline for diffusion and quantum conditioning

### Phase 2: Generative pipeline
- classical and quantum diffusion training
- GAN refinement and synthetic generation
- checkpoint and provenance enforcement

### Phase 3: Evaluation and explainability
- FID/KID, realism, novelty, and classifier metrics
- Grad-CAM and plain-language explanation support

### Phase 4: Dashboard and usability
- FastAPI endpoints and React dashboard
- experiment visibility and run management

## 15. Acceptance Criteria

The project meets the PRD when:

1. a dataset can be prepared from the BreakHis layout without patient overlap
2. classical and quantum conditioning models can each be trained or smoke-tested
3. generation requires matching trained checkpoints and outputs provenance JSON
4. evaluation metrics are measurable and reproducible across ablations
5. classifier training can be run for C1, C3, and C4 regimes
6. the backend and frontend expose required operational features
7. scientific caveats and research disclaimers are present in the product and docs

## 16. Research Disclaimer

This project is a research prototype and not a clinical diagnostic system. Quantum circuits are simulated on classical hardware, and the generated outputs should be treated as experimental artifacts rather than validated medical data. Any use in patient care is strictly outside the intended scope.

## 17. Appendix: Current Project Architecture Summary

The repository contains the following major system areas:

- backend/ for API, model logic, data processing, evaluation, experiments, and training flows
- frontend/ for React-based research dashboard UI
- scripts/ for dataset preparation, training, generation, evaluation, and orchestration
- config/config.yaml as the single source of truth for runtime settings
- data/ for processed manifests and generated outputs
- tests/ for verification of core functionality

This PRD reflects the current state of the implementation and its research-first product direction.
