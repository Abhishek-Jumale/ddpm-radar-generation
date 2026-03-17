"""
DDPM Diffusion Scheduler
=========================
Implements the forward (noising) and reverse (denoising) diffusion processes
as described in Ho et al., "Denoising Diffusion Probabilistic Models" (2020).

Author: Abhishek Jumale
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class DDPMScheduler:
    """
    DDPM noise schedule and sampling utilities.

    The forward process adds Gaussian noise to data according to a variance
    schedule beta_1, ..., beta_T. The reverse process iteratively denoises
    starting from pure noise.

    Args:
        num_timesteps: Total diffusion steps T
        beta_start: Starting variance β₁
        beta_end: Ending variance β_T
        schedule: Type of schedule ('linear' or 'cosine')
        device: Torch device
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
        device: str = "cpu",
    ):
        self.num_timesteps = num_timesteps
        self.device = device

        # Define beta schedule
        if schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        elif schedule == "cosine":
            self.betas = self._cosine_schedule(num_timesteps).to(device)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # Pre-compute useful quantities (all on device)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_cumprod_prev = torch.cat(
            [torch.ones(1, device=device), self.alpha_cumprod[:-1]]
        )

        # For q(x_t | x_0) — the "diffusion kernel"
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

        # For the reverse process posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)
        )
        self.posterior_log_variance = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alpha_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alpha_cumprod)
        )

    @staticmethod
    def _cosine_schedule(T: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as proposed in Nichol & Dhariwal (2021)."""
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos((steps / T + s) / (1 + s) * (np.pi / 2)) ** 2
        alpha_cumprod = f / f[0]
        betas = 1.0 - alpha_cumprod[1:] / alpha_cumprod[:-1]
        return torch.clamp(betas, 0.0, 0.999).float()

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        """Extract coefficients at timestep t, broadcast to x_shape."""
        batch_size = t.shape[0]
        out = a.gather(0, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward process: sample x_t from q(x_t | x_0).

        x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε

        Args:
            x_0: Clean data (B, C, H, W)
            t: Timestep indices (B,)
            noise: Optional pre-sampled noise

        Returns:
            x_t: Noisy data at timestep t
            noise: The noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x_0.shape)

        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
        return x_t, noise

    def predict_x0_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Recover x_0 estimate from x_t and predicted noise."""
        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus_alpha * noise) / sqrt_alpha

    @torch.no_grad()
    def p_sample(
        self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Reverse process: one denoising step p_θ(x_{t-1} | x_t).

        Args:
            model: Noise prediction network ε_θ
            x_t: Current noisy sample
            t: Current timestep (as tensor of shape (B,))

        Returns:
            x_{t-1}: Denoised one step
        """
        # Predict noise
        predicted_noise = model(x_t, t)

        # Compute posterior mean
        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)

        # Predict x_0
        x_0_pred = self.predict_x0_from_noise(x_t, t, predicted_noise)
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        # Posterior mean
        mean = coef1 * x_0_pred + coef2 * x_t

        # Add noise (except at t=0)
        log_var = self._extract(self.posterior_log_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().reshape(-1, *((1,) * (len(x_t.shape) - 1)))

        return mean + nonzero_mask * torch.exp(0.5 * log_var) * noise

    @torch.no_grad()
    def sample(
        self, model: nn.Module, shape: tuple, device: str = None
    ) -> torch.Tensor:
        """
        Generate samples by running the full reverse diffusion process.

        Args:
            model: Trained noise prediction network
            shape: Shape of samples to generate (B, C, H, W)
            device: Device to use

        Returns:
            Generated samples (B, C, H, W)
        """
        device = device or self.device
        model.eval()

        # Start from pure noise
        x = torch.randn(shape, device=device)

        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t_batch)

        return x
