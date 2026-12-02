"""
Configuration loader for the Quantum Diffusion-Enhanced GAN project.

Reads config.yaml and provides typed access to all settings.
Includes device auto-detection and VRAM-aware defaults.
"""

import os
import yaml
import torch
from pathlib import Path
from typing import Optional


# Project root: the repository root. The canonical config lives in config/.
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


class Config:
    """Central configuration object loaded from config.yaml."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = PROJECT_ROOT / "config" / "config.yaml"
        
        with open(config_path, "r") as f:
            self._cfg = yaml.safe_load(f)
        
        project = self._cfg.get("project", {})
        self.project_name = project.get("name", "QDiff-GAN")
        self.project_description = project.get("description", "")
        self.random_seed = project.get("seed", 42)
        
        # Device
        device_cfg = self._cfg.get("device", {})
        self.device = self._resolve_device(device_cfg.get("accelerator", "auto"))
        self.mixed_precision = device_cfg.get("mixed_precision", True)
        
        # Dataset
        ds = self._cfg.get("dataset", {})
        self.dataset_name = ds.get("name", "breakhis")
        self.breakhis_root = str(PROJECT_ROOT / ds.get("root", "data/raw/BreaKHis_v1"))
        self.bach_root = str(PROJECT_ROOT / ds.get("bach_root", "data/raw/BACH"))
        self.magnification = ds.get("magnification", "all")
        self.train_ratio = ds.get("train_ratio", 0.7)
        self.val_ratio = ds.get("val_ratio", 0.15)
        self.test_ratio = ds.get("test_ratio", 0.15)
        self.patient_level_split = ds.get("patient_level_split", True)
        self.split_seed = ds.get("split_seed", 42)
        self.manifest_path = str(PROJECT_ROOT / ds.get("manifest_path", "data/processed/breakhis_manifest.jsonl"))
        self.dataset_stats_path = str(PROJECT_ROOT / ds.get("stats_path", "results/dataset_stats.json"))
        self.dataset_preview_path = str(PROJECT_ROOT / ds.get("preview_path", "results/dataset_preview.png"))
        
        # Preprocessing
        pp = self._cfg.get("preprocessing", {})
        self.image_size = pp.get("image_size", 64)
        self.classifier_image_size = pp.get("classifier_image_size", 224)
        self.normalization = pp.get("normalization", "minus_one_one")
        self.stain_normalization = pp.get("stain_normalization", False)
        aug = pp.get("augmentation", {})
        self.augmentation_enabled = aug.get("enabled", True)
        self.aug_horizontal_flip = aug.get("horizontal_flip", True)
        self.aug_vertical_flip = aug.get("vertical_flip", True)
        self.aug_rotation_limit = aug.get("rotation_limit", 45)
        self.aug_random_crop = aug.get("random_crop", True)
        self.aug_brightness_contrast = aug.get("brightness_contrast", True)
        self.aug_brightness_limit = aug.get("brightness_limit", 0.1)
        self.aug_contrast_limit = aug.get("contrast_limit", 0.1)
        
        # Quantum
        q = self._cfg.get("quantum", {})
        self.quantum_enabled = q.get("enabled", True)
        self.num_qubits = q.get("num_qubits", 4)
        self.quantum_layers = q.get("num_layers", 2)
        self.quantum_backend = q.get("backend", "default.qubit")
        self.quantum_interface = q.get("interface", "torch")
        self.quantum_diff_method = q.get("diff_method", "backprop")
        self.quantum_force_float32 = q.get("force_float32", True)
        self.quantum_simulator = q.get("simulator", "torch")
        
        # Latent
        lt = self._cfg.get("conditioning", {})
        self.latent_dim = lt.get("latent_dim", 64)
        self.class_embedding_dim = lt.get("class_embedding_dim", 16)
        self.conditioning_dim = lt.get("embedding_dim", 128)
        
        # Diffusion
        diff = self._cfg.get("diffusion", {})
        self.diffusion_timesteps = diff.get("timesteps", 1000)
        self.beta_start = diff.get("beta_start", 0.0001)
        self.beta_end = diff.get("beta_end", 0.02)
        self.beta_schedule = diff.get("beta_schedule", "linear")
        self.unet_channels = diff.get("unet_channels", [32, 64, 128, 256])
        self.diffusion_lr = diff.get("learning_rate", 0.0002)
        self.diffusion_epochs = diff.get("epochs", 20)
        self.diffusion_batch_size = diff.get("batch_size", 1)
        self.diffusion_grad_accum = diff.get("gradient_accumulation_steps", 4)
        self.gradient_checkpointing = diff.get("gradient_checkpointing", True)
        self.ema_decay = diff.get("ema_decay", 0.999)
        self.sampling_method = diff.get("sampling_method", "ddpm")
        self.ddim_steps = diff.get("ddim_steps", 50)
        self.prediction_type = diff.get("prediction_type", "eps")
        self.cond_drop_prob = diff.get("cond_drop_prob", 0.0)
        self.guidance_scale = diff.get("guidance_scale", 1.0)
        self.diffusion_warmup_steps = diff.get("warmup_steps", 0)
        self.diffusion_sample_every = diff.get("sample_every_epochs", 5)
        
        # GAN
        gan = self._cfg.get("gan", {})
        self.gan_enabled = gan.get("enabled", True)
        gen = gan.get("generator", {})
        self.gan_num_residual_blocks = gen.get("num_residual_blocks", 6)
        disc = gan.get("discriminator", {})
        self.gan_disc_type = disc.get("type", "patchgan")
        loss = gan.get("loss", {})
        self.gan_loss_type = loss.get("type", "lsgan")
        self.gan_lambda_adv = loss.get("lambda_adversarial", 1.0)
        self.gan_lambda_perc = loss.get("lambda_perceptual", 10.0)
        self.gan_lambda_content = loss.get("lambda_content", 1.0)
        self.gan_lr = gan.get("learning_rate", 0.0002)
        self.gan_beta1 = gan.get("beta1", 0.5)
        self.gan_beta2 = gan.get("beta2", 0.999)
        self.gan_epochs = gan.get("epochs", 20)
        self.gan_batch_size = gan.get("batch_size", 1)
        self.gan_grad_accum = gan.get("gradient_accumulation_steps", 4)
        self.gan_spectral_norm = gan.get("spectral_norm", True)
        
        # Classifier
        cls = self._cfg.get("classifier", {})
        self.classifier_model = cls.get("model", "efficientnet_b0")
        self.classifier_active_regime = cls.get("active_regime", "C1")
        self.classifier_pretrained = cls.get("pretrained", True)
        self.num_classes = cls.get("num_classes", 2)
        self.classifier_lr = cls.get("learning_rate", 0.0001)
        self.classifier_weight_decay = cls.get("weight_decay", 0.01)
        self.classifier_scheduler = cls.get("scheduler", "cosine")
        self.classifier_epochs = cls.get("epochs", 30)
        self.classifier_batch_size = cls.get("batch_size", 8)
        self.classifier_grad_accum = cls.get("gradient_accumulation_steps", 1)
        self.early_stopping_patience = cls.get("early_stopping_patience", 5)
        self.synthetic_ratio = cls.get("synthetic_ratio", 0.5)
        
        # Evaluation
        ev = self._cfg.get("evaluation", {})
        self.fid_batch_size = ev.get("fid_batch_size", 16)
        self.kid_subset_size = ev.get("kid_subset_size", 100)
        self.minimum_recommended_samples = ev.get("minimum_recommended_samples", 2000)
        self.memorization_threshold = ev.get("memorization_threshold", 0.05)
        rt = ev.get("realism_test", {})
        self.realism_test_enabled = rt.get("enabled", True)
        self.realism_test_epochs = rt.get("epochs", 10)
        mc = ev.get("memorization_check", {})
        self.memorization_check_enabled = mc.get("enabled", True)
        self.memorization_top_k = mc.get("top_k", 5)
        
        # Generation
        gn = self._cfg.get("generation", {})
        self.generation_num_images = gn.get("num_images", 50)
        self.generation_save_dir = str(PROJECT_ROOT / gn.get("save_dir", "data/generated"))
        self.require_trained_checkpoint = gn.get("require_trained_checkpoint", True)
        self.metadata_sidecar = gn.get("metadata_sidecar", True)
        
        # Logging
        paths = self._cfg.get("paths", {})
        lg = self._cfg.get("logging", {})
        self.log_dir = str(PROJECT_ROOT / paths.get("logs", "results/logs"))
        self.checkpoint_dir = str(PROJECT_ROOT / paths.get("checkpoints", "checkpoints"))
        self.results_dir = str(PROJECT_ROOT / paths.get("results", "results"))
        self.experiments_dir = str(PROJECT_ROOT / paths.get("experiments", "experiments"))
        self.save_every_epochs = lg.get("save_every_epochs", 5)
        self.log_interval = lg.get("log_interval", 10)
    
    def _resolve_device(self, device_str: str) -> torch.device:
        """Resolve device string to torch.device with VRAM check."""
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(device_str)
    
    def get_gpu_info(self) -> dict:
        """Return GPU information dictionary."""
        info = {
            "cuda_available": torch.cuda.is_available(),
            "device": str(self.device),
            "gpu_name": None,
            "vram_total_gb": None,
            "vram_free_gb": None,
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
            free, total = torch.cuda.mem_get_info(0)
            info["vram_free_gb"] = round(free / (1024 ** 3), 2)
        return info
    
    def to_dict(self) -> dict:
        """Serialize config to dict for logging/API."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k != "device"
        } | {"device": str(self.device)}


# Global singleton
_config: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """Get or create the global Config singleton."""
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config


def reload_config(config_path: Optional[str] = None) -> Config:
    """Force reload configuration from disk."""
    global _config
    _config = Config(config_path)
    return _config
