"""
Lightweight DDPM (Denoising Diffusion Probabilistic Model) for histopathology
image generation, optimized for RTX 3050 4GB VRAM.

Architecture:
- Small UNet (~2M parameters) with channel progression [32, 64, 128, 256]
- Sinusoidal time embedding
- Class + quantum conditioning via FiLM (Feature-wise Linear Modulation)
- Group normalization, SiLU activation
- Skip connections

Supports:
- Linear and cosine beta schedules
- DDPM and DDIM sampling
- Mixed precision training
- Gradient checkpointing
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# --- Time Embedding ---

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for diffusion timestep."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=1)
        return emb


# --- FiLM Conditioning ---

class FiLMConditioner(nn.Module):
    """Feature-wise Linear Modulation for conditioning."""
    
    def __init__(self, conditioning_dim: int, feature_dim: int):
        super().__init__()
        self.fc = nn.Linear(conditioning_dim, feature_dim * 2)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) feature map
            cond: (B, conditioning_dim) conditioning vector
        """
        params = self.fc(cond)  # (B, C*2)
        gamma, beta = params.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta


# --- UNet Blocks ---

class ResBlock(nn.Module):
    """Residual block with time/conditioning injection."""
    
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        conditioning_dim: int = 0,
        use_film: bool = True,
    ):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )
        
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        
        self.use_film = use_film and conditioning_dim > 0
        if self.use_film:
            self.film = FiLMConditioner(conditioning_dim, out_ch)
    
    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding
        t = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + t
        
        # Apply FiLM conditioning
        if self.use_film and cond is not None:
            h = self.film(h, cond)
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        return h + self.skip(x)


class DownBlock(nn.Module):
    """Downsampling block: ResBlock + downsample."""
    
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, conditioning_dim: int = 0):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, time_dim, conditioning_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
    
    def forward(self, x, t_emb, cond=None):
        h = self.res(x, t_emb, cond)
        return self.down(h), h  # Return skip connection


class UpBlock(nn.Module):
    """Upsampling block: upsample + concat skip + ResBlock."""
    
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, conditioning_dim: int = 0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1)
        self.res = ResBlock(in_ch * 2, out_ch, time_dim, conditioning_dim)  # concat skip (in_ch * 2 -> out_ch)
    
    def forward(self, x, skip, t_emb, cond=None):
        x = self.up(x)
        # Handle potential size mismatch
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x, t_emb, cond)


class SelfAttention2d(nn.Module):
    """Memory-conscious self-attention used only at the 8×8 bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        sequence = self.norm(x).flatten(2).transpose(1, 2)
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        return x + attended.transpose(1, 2).reshape(batch, channels, height, width)


# --- UNet ---

class LightweightUNet(nn.Module):
    """
    Lightweight UNet for DDPM, optimized for 4GB VRAM.
    
    ~2M parameters with channel progression [32, 64, 128, 256].
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: list[int] = None,
        time_dim: int = 128,
        conditioning_dim: int = 128,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()
        
        if channels is None:
            channels = [32, 64, 128, 256]
        
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Input convolution
        self.conv_in = nn.Conv2d(in_channels, channels[0], 3, padding=1)
        
        # Encoder (downsampling)
        self.down_blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.down_blocks.append(
                DownBlock(channels[i], channels[i + 1], time_dim, conditioning_dim)
            )
        
        # Bottleneck
        self.mid = ResBlock(channels[-1], channels[-1], time_dim, conditioning_dim)
        self.mid_attention = SelfAttention2d(channels[-1])
        
        # Decoder (upsampling)
        self.up_blocks = nn.ModuleList()
        for i in range(len(channels) - 1, 0, -1):
            self.up_blocks.append(
                UpBlock(channels[i], channels[i - 1], time_dim, conditioning_dim)
            )
        
        # Output
        self.conv_out = nn.Sequential(
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], out_channels, 3, padding=1),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict noise ε_θ(x_t, t, c).
        
        Args:
            x: (B, C, H, W) — noisy image
            t: (B,) — timestep indices
            cond: (B, conditioning_dim) — conditioning vector (quantum or classical)
        """
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Encoder
        h = self.conv_in(x)
        skips = []
        for down in self.down_blocks:
            if self.use_gradient_checkpointing and self.training:
                h, skip = checkpoint(down, h, t_emb, cond, use_reentrant=False)
            else:
                h, skip = down(h, t_emb, cond)
            skips.append(skip)
        
        # Bottleneck
        h = self.mid(h, t_emb, cond)
        h = self.mid_attention(h)
        
        # Decoder
        for up, skip in zip(self.up_blocks, reversed(skips)):
            if self.use_gradient_checkpointing and self.training:
                h = checkpoint(up, h, skip, t_emb, cond, use_reentrant=False)
            else:
                h = up(h, skip, t_emb, cond)
        
        return self.conv_out(h)


# --- Diffusion Scheduler ---

class DiffusionScheduler(nn.Module):
    """
    DDPM/DDIM noise scheduler.
    
    Manages the forward (noising) and reverse (denoising) diffusion process.
    """
    
    def __init__(
        self,
        num_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        schedule: str = "linear",
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Beta schedule
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        elif schedule == "cosine":
            steps = torch.linspace(0, num_timesteps, num_timesteps + 1, device=device)
            alpha_bar = torch.cos((steps / num_timesteps + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
            betas = betas.clamp(max=0.999)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1.0 - betas)
        self.register_buffer("alpha_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer(
            "alpha_cumprod_prev", F.pad(self.alpha_cumprod[:-1], (1, 0), value=1.0)
        )
        
        # Precompute useful quantities
        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(self.alpha_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - self.alpha_cumprod)
        )
        self.register_buffer("sqrt_recip_alpha", torch.sqrt(1.0 / self.alphas))
        
        # Posterior variance for DDPM sampling
        self.register_buffer(
            "posterior_variance",
            self.betas * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod),
        )
    
    def add_noise(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: q(x_t | x_0) = N(sqrt(ᾱ_t) * x_0, (1-ᾱ_t) * I)
        
        Returns: (noisy_image, noise)
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alpha = self.sqrt_alpha_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alpha_cumprod[t].view(-1, 1, 1, 1)
        
        noisy = sqrt_alpha * x0 + sqrt_one_minus_alpha * noise
        return noisy, noise
    
    @torch.no_grad()
    def ddpm_step(
        self,
        model_output: torch.Tensor,
        t: int,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        """Single DDPM reverse step: x_{t-1} from x_t and predicted noise."""
        beta = self.betas[t]
        sqrt_recip_alpha = self.sqrt_recip_alpha[t]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alpha_cumprod[t]
        
        # Predicted x_{t-1} mean
        pred_mean = sqrt_recip_alpha * (x_t - beta / sqrt_one_minus_alpha * model_output)
        
        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(self.posterior_variance[t])
            return pred_mean + sigma * noise
        return pred_mean
    
    @torch.no_grad()
    def ddim_step(
        self,
        model_output: torch.Tensor,
        t: int,
        t_prev: int,
        x_t: torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Single DDIM step for faster sampling."""
        alpha_t = self.alpha_cumprod[t]
        alpha_prev = (
            self.alpha_cumprod[t_prev]
            if t_prev >= 0
            else torch.ones((), device=x_t.device, dtype=x_t.dtype)
        )
        
        # Predicted x_0
        pred_x0 = (x_t - torch.sqrt(1 - alpha_t) * model_output) / torch.sqrt(alpha_t)
        pred_x0 = pred_x0.clamp(-1, 1)
        
        # Direction pointing to x_t
        sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
        dir_xt = torch.sqrt(1 - alpha_prev - sigma ** 2) * model_output
        
        noise = torch.randn_like(x_t) if eta > 0 and t_prev > 0 else 0
        
        x_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma * noise
        return x_prev


class DDPM(nn.Module):
    """
    Complete DDPM model combining UNet and diffusion scheduler.
    
    Supports:
    - Conditioned generation (quantum or classical conditioning)
    - Unconditional generation
    - DDPM and DDIM sampling
    - Mixed precision training
    """
    
    def __init__(
        self,
        image_size: int = 128,
        in_channels: int = 3,
        channels: list[int] = None,
        conditioning_dim: int = 128,
        num_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        use_gradient_checkpointing: bool = True,
        device: torch.device = torch.device("cpu"),
        prediction_type: str = "eps",
        cond_drop_prob: float = 0.0,
    ):
        super().__init__()
        
        if prediction_type not in ("eps", "v"):
            raise ValueError("prediction_type must be 'eps' or 'v'")
        self.image_size = image_size
        self.in_channels = in_channels
        self.conditioning_dim = conditioning_dim
        # "v" (velocity) prediction keeps the target well-scaled at every noise
        # level, which fixes the colour/mean drift seen with eps-prediction at
        # high t on small datasets.
        self.prediction_type = prediction_type
        # Probability of replacing the conditioning vector with zeros during
        # training, enabling classifier-free guidance at sampling time.
        self.cond_drop_prob = cond_drop_prob
        
        self.unet = LightweightUNet(
            in_channels=in_channels,
            out_channels=in_channels,
            channels=channels,
            time_dim=128,
            conditioning_dim=conditioning_dim,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        
        self.scheduler = DiffusionScheduler(
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            schedule=beta_schedule,
            device=device,
        )
        
        self.num_timesteps = num_timesteps
    
    def forward(
        self,
        x0: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Training forward pass: predict noise from noisy image.
        
        Returns MSE loss between predicted and actual noise.
        """
        batch_size = x0.shape[0]
        device = x0.device
        
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device)
        noisy, noise = self.scheduler.add_noise(x0, t)
        
        if cond is not None and self.training and self.cond_drop_prob > 0:
            keep = (torch.rand(batch_size, 1, device=cond.device) >= self.cond_drop_prob).to(cond.dtype)
            cond = cond * keep
        
        prediction = self.unet(noisy, t, cond)
        if self.prediction_type == "v":
            a = self.scheduler.sqrt_alpha_cumprod[t].view(-1, 1, 1, 1)
            s = self.scheduler.sqrt_one_minus_alpha_cumprod[t].view(-1, 1, 1, 1)
            target = a * noise - s * x0
        else:
            target = noise
        return F.mse_loss(prediction.float(), target.float())
    
    def _eps_and_x0(self, model_output: torch.Tensor, x_t: torch.Tensor, t: int):
        """Convert the network output at integer timestep ``t`` to (ε̂, x̂0)."""
        a = self.scheduler.sqrt_alpha_cumprod[t]
        s = self.scheduler.sqrt_one_minus_alpha_cumprod[t]
        if self.prediction_type == "v":
            x0 = a * x_t - s * model_output
            eps = s * x_t + a * model_output
        else:
            eps = model_output
            x0 = (x_t - s * eps) / a
        return eps, x0
    
    def _guided_output(self, x, t_batch, cond, guidance_scale: float):
        if cond is None or guidance_scale == 1.0:
            return self.unet(x, t_batch, cond)
        both = self.unet(
            torch.cat([x, x]), torch.cat([t_batch, t_batch]),
            torch.cat([cond, torch.zeros_like(cond)]),
        )
        conditional, unconditional = both.chunk(2)
        return unconditional + guidance_scale * (conditional - unconditional)
    
    @torch.no_grad()
    def sample(
        self,
        batch_size: int = 1,
        cond: Optional[torch.Tensor] = None,
        method: str = "ddpm",
        ddim_steps: int = 50,
        device: torch.device = torch.device("cpu"),
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate images via reverse diffusion.
        
        Args:
            batch_size: number of images to generate
            cond: (batch_size, conditioning_dim) conditioning vector
            method: "ddpm" or "ddim"
            ddim_steps: number of steps for DDIM (ignored for DDPM)
        
        Returns:
            (batch_size, C, H, W) generated images in [-1, 1]
        """
        shape = (batch_size, self.in_channels, self.image_size, self.image_size)
        x = torch.randn(shape, device=device)
        sched = self.scheduler
        
        if method == "ddpm":
            timesteps = list(range(self.num_timesteps))[::-1]
            for t in timesteps:
                t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
                out = self._guided_output(x, t_batch, cond, guidance_scale)
                eps, x0 = self._eps_and_x0(out, x, t)
                x0 = x0.clamp(-1, 1)
                if t > 0:
                    # Posterior q(x_{t-1} | x_t, x0) with clipped x0 (Ho et al. 2020, eq. 7).
                    a_prev = sched.alpha_cumprod_prev[t]
                    a_t = sched.alpha_cumprod[t]
                    beta = sched.betas[t]
                    coef0 = beta * torch.sqrt(a_prev) / (1 - a_t)
                    coeft = (1 - a_prev) * torch.sqrt(sched.alphas[t]) / (1 - a_t)
                    mean = coef0 * x0 + coeft * x
                    x = mean + torch.sqrt(sched.posterior_variance[t]) * torch.randn_like(x)
                else:
                    x = x0
        elif method == "ddim":
            if ddim_steps < 1 or ddim_steps > self.num_timesteps:
                raise ValueError("ddim_steps must be between 1 and num_timesteps")
            # Evenly spaced timesteps that always include the final, noisiest step.
            timesteps = torch.linspace(self.num_timesteps - 1, 0, ddim_steps).round().long().tolist()
            timesteps = sorted(set(timesteps), reverse=True)
            for i, t in enumerate(timesteps):
                t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
                out = self._guided_output(x, t_batch, cond, guidance_scale)
                eps, x0 = self._eps_and_x0(out, x, t)
                x0 = x0.clamp(-1, 1)
                t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
                a_prev = sched.alpha_cumprod[t_prev] if t_prev >= 0 else torch.ones((), device=device)
                # Recompute ε from the clipped x0 for a consistent deterministic step.
                eps = (x - torch.sqrt(sched.alpha_cumprod[t]) * x0) / torch.sqrt(1 - sched.alpha_cumprod[t])
                x = torch.sqrt(a_prev) * x0 + torch.sqrt(1 - a_prev) * eps
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        
        return x.clamp(-1, 1)
    
    def get_model_info(self) -> dict:
        """Get model information for logging."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "image_size": self.image_size,
            "num_timesteps": self.num_timesteps,
            "conditioning_dim": self.conditioning_dim,
            "prediction_type": self.prediction_type,
        }
