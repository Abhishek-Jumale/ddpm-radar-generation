"""
DDPM U-Net Model for Radar Range-Doppler Map Generation
=========================================================
Denoising Diffusion Probabilistic Model (DDPM) based on Ho et al. (2020)
adapted for single-channel radar Range-Doppler map generation.

Author: Abhishek Jumale
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal time-step embedding (Vaswani et al., 2017)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    """Residual block with time-step conditioning and group normalization."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, num_groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        # Add time embedding
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return h + self.shortcut(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention for 2D feature maps."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attention = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.reshape(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        h, _ = self.attention(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + h


class DownBlock(nn.Module):
    """Encoder block: two residual blocks + optional attention + downsample."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, has_attn: bool = False):
        super().__init__()
        self.res1 = ResidualBlock(in_ch, out_ch, time_emb_dim)
        self.res2 = ResidualBlock(out_ch, out_ch, time_emb_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)
        return x, self.downsample(x)


class UpBlock(nn.Module):
    """Decoder block: upsample + concat skip + two residual blocks + optional attention."""

    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, has_attn: bool = False):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
        self.res1 = ResidualBlock(in_ch + out_ch, out_ch, time_emb_dim)
        self.res2 = ResidualBlock(out_ch, out_ch, time_emb_dim)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor):
        x = self.upsample(x)
        # Handle size mismatches from odd dimensions
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)
        return x


class UNet(nn.Module):
    """
    U-Net noise prediction network for DDPM.

    Architecture:
        - Sinusoidal time embedding
        - 4-level encoder-decoder with skip connections
        - Self-attention at the bottleneck resolution
        - Predicts noise epsilon given noisy input x_t and timestep t

    Args:
        in_channels: Number of input channels (1 for single-channel radar maps)
        base_channels: Base channel count (doubled at each level)
        channel_mults: Channel multipliers per level
        time_emb_dim: Dimension of time embedding
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4, 8),
        time_emb_dim: int = 256,
    ):
        super().__init__()

        # Time embedding MLP
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Initial convolution
        ch0 = base_channels * channel_mults[0]
        self.init_conv = nn.Conv2d(in_channels, ch0, 3, padding=1)

        # Encoder
        self.downs = nn.ModuleList()
        channels = [ch0]
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            in_ch = channels[-1]
            has_attn = i >= 2  # Attention at lower resolutions
            self.downs.append(DownBlock(in_ch, out_ch, time_emb_dim, has_attn))
            channels.append(out_ch)

        # Bottleneck
        mid_ch = channels[-1]
        self.mid_res1 = ResidualBlock(mid_ch, mid_ch, time_emb_dim)
        self.mid_attn = SelfAttention(mid_ch)
        self.mid_res2 = ResidualBlock(mid_ch, mid_ch, time_emb_dim)

        # Decoder
        self.ups = nn.ModuleList()
        prev_ch = mid_ch
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            has_attn = i >= 2
            self.ups.append(UpBlock(prev_ch, out_ch, time_emb_dim, has_attn))
            prev_ch = out_ch

        # Output projection
        self.final_norm = nn.GroupNorm(8, base_channels * channel_mults[0])
        self.final_conv = nn.Conv2d(base_channels * channel_mults[0], in_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predict noise epsilon.

        Args:
            x: Noisy input (B, C, H, W)
            t: Timestep indices (B,)
        Returns:
            Predicted noise (B, C, H, W)
        """
        t_emb = self.time_embed(t)
        x = self.init_conv(x)

        skips = []
        for down in self.downs:
            skip, x = down(x, t_emb)
            skips.append(skip)

        x = self.mid_res1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_res2(x, t_emb)

        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip, t_emb)

        x = F.silu(self.final_norm(x))
        return self.final_conv(x)
