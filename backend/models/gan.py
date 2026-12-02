"""
Lightweight GAN refinement network for improving diffusion-generated
histopathology images.

Architecture:
- Generator/Refiner: ResNet-based with residual learning (input → refined output)
- Discriminator: PatchGAN with spectral normalization

Loss:
    L_G = λ_adv × L_adversarial + λ_perc × L_perceptual + λ_content × L_content

- L_adversarial: LSGAN or hinge loss
- L_perceptual: VGG feature matching (first few layers for VRAM)
- L_content: Content preservation between refiner input and output
  (NOT arbitrary L1 against unpaired real images)

All λ values configurable in config.yaml.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# --- Spectral Normalization Helper ---

def spectral_norm_conv(in_ch, out_ch, kernel_size, stride=1, padding=0):
    """Conv2d with spectral normalization for discriminator stability."""
    return nn.utils.spectral_norm(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
    )


# --- Generator / Refiner ---

class ResidualBlock(nn.Module):
    """Residual block with Instance Normalization for the generator."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GANRefiner(nn.Module):
    """
    ResNet-based image refiner (Generator).
    
    Takes a diffusion-generated image and refines:
    - Cellular texture
    - Tissue structure
    - Edges and local visual details
    - H&E staining appearance
    
    Uses residual learning: output = input + learned_refinement
    This preserves the overall structure from diffusion while improving details.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_residual_blocks: int = 6,
    ):
        super().__init__()
        
        # Initial feature extraction
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, padding=3),
            nn.InstanceNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            # Downsample
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        # Residual blocks
        res_blocks = []
        for _ in range(num_residual_blocks):
            res_blocks.append(ResidualBlock(base_channels * 2))
        self.res_blocks = nn.Sequential(*res_blocks)
        
        # Decoder (upsample back)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 2, base_channels, 3, stride=2,
                               padding=1, output_padding=1),
            nn.InstanceNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, in_channels, 7, padding=3),
            nn.Tanh(),  # Output in [-1, 1]
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Refine input image.
        
        Args:
            x: (B, C, H, W) diffusion-generated image in [-1, 1]
        
        Returns:
            (B, C, H, W) refined image in [-1, 1]
        """
        features = self.encoder(x)
        features = self.res_blocks(features)
        refined = self.decoder(features)
        
        if not getattr(self, "residual", True):
            # GAN-only ablation: the input is pure noise, so the network is a
            # full generator rather than a residual refiner.
            return refined
        # Residual learning: add refinement to input
        # Weighted to allow gradual learning
        return torch.clamp(x + refined * 0.5, -1, 1)


# --- Discriminator ---

class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN discriminator with spectral normalization.
    
    70×70 receptive field for local texture discrimination.
    Distinguishes real H&E images from refined synthetic images.
    """
    
    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        
        self.model = nn.Sequential(
            # Layer 1: no normalization
            spectral_norm_conv(in_channels, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 2
            spectral_norm_conv(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3
            spectral_norm_conv(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4
            spectral_norm_conv(base_channels * 4, base_channels * 8, 4, stride=1, padding=1),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output: 1-channel prediction map
            spectral_norm_conv(base_channels * 8, 1, 4, stride=1, padding=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) image
        Returns:
            (B, 1, H', W') patch-level real/fake predictions
        """
        return self.model(x)


# --- Losses ---

def _gram(features: torch.Tensor) -> torch.Tensor:
    # Autocast would re-cast this matmul to fp16, where summing over H*W
    # products overflows to inf/NaN; keep the Gram matrix in fp32.
    with torch.autocast(device_type=features.device.type, enabled=False):
        b, c, h, w = features.shape
        flat = features.float().reshape(b, c, h * w) / (h * w) ** 0.5
        return flat @ flat.transpose(1, 2) / c


class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual/feature loss.
    
    Uses first few layers of pretrained VGG16 for VRAM efficiency.
    Compares high-level features rather than pixel values.
    """
    
    def __init__(self, layers: list[int] = None, mode: str = "gram"):
        super().__init__()
        self.mode = mode
        
        if layers is None:
            layers = [3, 8, 15]  # relu1_2, relu2_2, relu3_3
        
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        
        # Extract feature layers
        self.blocks = nn.ModuleList()
        prev = 0
        for layer_idx in layers:
            self.blocks.append(nn.Sequential(*list(vgg.features.children())[prev:layer_idx + 1]))
            prev = layer_idx + 1
        
        # Freeze VGG
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss between x and target.
        
        Both should be in [-1, 1] range (will be normalized internally).
        """
        # Normalize to ImageNet range
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        
        x_norm = (x * 0.5 + 0.5 - mean) / std
        target_norm = (target * 0.5 + 0.5 - mean) / std
        
        loss = 0.0
        feat_x, feat_t = x_norm, target_norm
        
        for block in self.blocks:
            feat_x = block(feat_x)
            with torch.no_grad():
                feat_t = block(feat_t)
            if self.mode == "gram":
                # Unpaired images: match batch-level texture statistics (Gram
                # matrices) rather than pixel-aligned features.
                loss += F.l1_loss(_gram(feat_x).mean(0), _gram(feat_t).mean(0)) * 100.0
            else:
                loss += F.l1_loss(feat_x, feat_t)
        
        return loss


class GANLoss:
    """
    GAN loss computation (LSGAN or Hinge).
    
    LSGAN: L_D = E[(D(real) - 1)²] + E[D(fake)²]
           L_G = E[(D(fake) - 1)²]
    
    Hinge: L_D = E[max(0, 1 - D(real))] + E[max(0, 1 + D(fake))]
           L_G = -E[D(fake)]
    """
    
    def __init__(self, loss_type: str = "lsgan"):
        self.loss_type = loss_type
    
    def discriminator_loss(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor,
    ) -> torch.Tensor:
        if self.loss_type == "lsgan":
            real_loss = F.mse_loss(real_pred, torch.ones_like(real_pred))
            fake_loss = F.mse_loss(fake_pred, torch.zeros_like(fake_pred))
            return (real_loss + fake_loss) * 0.5
        elif self.loss_type == "hinge":
            real_loss = F.relu(1.0 - real_pred).mean()
            fake_loss = F.relu(1.0 + fake_pred).mean()
            return (real_loss + fake_loss) * 0.5
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
    
    def generator_loss(self, fake_pred: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "lsgan":
            return F.mse_loss(fake_pred, torch.ones_like(fake_pred))
        elif self.loss_type == "hinge":
            return -fake_pred.mean()
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


class ContentPreservationLoss(nn.Module):
    """
    Content preservation loss between refiner input and output.
    
    Ensures the GAN refiner doesn't drastically alter the diffusion output.
    Uses L1 loss between the INPUT to the refiner and its OUTPUT
    (not against unrelated real images).
    """
    
    def forward(self, refined: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(refined, original)


# --- Combined GAN System ---

class RefinementGAN(nn.Module):
    """
    Complete refinement GAN system.
    
    Combines generator (refiner), discriminator, and all losses.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_residual_blocks: int = 6,
        loss_type: str = "lsgan",
        lambda_adv: float = 1.0,
        lambda_perc: float = 10.0,
        lambda_content: float = 1.0,
    ):
        super().__init__()
        
        self.generator = GANRefiner(in_channels, base_channels, num_residual_blocks)
        self.discriminator = PatchGANDiscriminator(in_channels, base_channels)
        # VGG16 is large and frozen; initialize it lazily only for training
        # loss computation, never for inference or checkpoint inspection.
        self.perceptual_loss = None
        self.content_loss = ContentPreservationLoss()
        self.gan_loss = GANLoss(loss_type)
        
        self.lambda_adv = lambda_adv
        self.lambda_perc = lambda_perc
        self.lambda_content = lambda_content
    
    def forward(self, diffusion_output: torch.Tensor) -> torch.Tensor:
        """Generate refined image from diffusion output."""
        return self.generator(diffusion_output)
    
    def compute_generator_loss(
        self,
        diffusion_output: torch.Tensor,
        real_images: torch.Tensor,
    ) -> dict:
        """
        Compute generator losses.
        
        L_G = λ_adv × L_adversarial + λ_perc × L_perceptual + λ_content × L_content
        
        - L_adversarial: fool discriminator
        - L_perceptual: VGG feature matching with real images
        - L_content: preserve content from diffusion input
        """
        refined = self.generator(diffusion_output)
        
        # Adversarial loss
        fake_pred = self.discriminator(refined)
        loss_adv = self.gan_loss.generator_loss(fake_pred)
        
        # Perceptual loss — compare refined vs real for texture quality
        if self.perceptual_loss is None:
            self.perceptual_loss = PerceptualLoss().to(refined.device).eval()
        loss_perc = self.perceptual_loss(refined, real_images)
        
        # Content preservation — refined should still resemble diffusion input
        # (not meaningful for the GAN-only ablation, whose input is noise).
        if getattr(self.generator, "residual", True):
            loss_content = self.content_loss(refined, diffusion_output)
        else:
            loss_content = torch.zeros((), device=refined.device)
        
        # Total generator loss
        total_loss = (
            self.lambda_adv * loss_adv
            + self.lambda_perc * loss_perc
            + self.lambda_content * loss_content
        )
        
        return {
            "total": total_loss,
            "adversarial": loss_adv.item(),
            "perceptual": loss_perc.item(),
            "content": loss_content.item(),
            "refined": refined,
        }
    
    def compute_discriminator_loss(
        self,
        real_images: torch.Tensor,
        diffusion_output: torch.Tensor,
    ) -> dict:
        """
        Compute discriminator loss.
        
        Discriminator learns to distinguish real H&E images from refined synthetic.
        """
        # Generate refined images (detach to not update generator)
        with torch.no_grad():
            refined = self.generator(diffusion_output)
        
        real_pred = self.discriminator(real_images)
        fake_pred = self.discriminator(refined.detach())
        
        loss = self.gan_loss.discriminator_loss(real_pred, fake_pred)
        
        return {
            "total": loss,
            "real_mean": real_pred.mean().item(),
            "fake_mean": fake_pred.mean().item(),
        }
    
    def get_model_info(self) -> dict:
        """Get model information for logging."""
        g_params = sum(p.numel() for p in self.generator.parameters())
        d_params = sum(p.numel() for p in self.discriminator.parameters())
        return {
            "generator_params": g_params,
            "discriminator_params": d_params,
            "total_params": g_params + d_params,
            "loss_type": self.gan_loss.loss_type,
            "lambda_adv": self.lambda_adv,
            "lambda_perc": self.lambda_perc,
            "lambda_content": self.lambda_content,
        }
