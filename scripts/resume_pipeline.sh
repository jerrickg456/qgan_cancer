#!/usr/bin/env bash
# Remaining v2 stages: classical GAN -> set B -> C3 -> GAN-only A -> eval A/B/C (~1 h).
# Run from Git Bash in the project root:  bash scripts/resume_pipeline.sh
# Sequential v2 pipeline after the quantum diffusion run (PID given as $1) exits.
set -e
cd "d:/Quantum/projects/qgan finale"
PY=.venv/Scripts/python.exe
LOG=results/pipeline_v2.log
stage() { echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG"; }


stage "GAN classical"; $PY -u scripts/train_gan_refiner.py --mode classical --class-name both --epochs 20 >> "$LOG" 2>&1
stage "generate B"; for c in benign malignant; do $PY -u scripts/generate_images.py --ablation B --class-name $c --num-images 500 --seed 1000 >> "$LOG" 2>&1; done
stage "classifier C3"; $PY -u scripts/train_classifier.py --regime C3 --epochs 12 >> "$LOG" 2>&1
stage "GAN only"; $PY -u scripts/train_gan_refiner.py --mode gan_only --class-name both --epochs 20 >> "$LOG" 2>&1
stage "generate A"; for c in benign malignant; do $PY -u scripts/generate_images.py --ablation A --class-name $c --num-images 500 --seed 1000 >> "$LOG" 2>&1; done
stage "evaluate A B C"; $PY -u scripts/evaluate.py --ablations A B C --max-images 1000 >> "$LOG" 2>&1
stage "ALL DONE"
