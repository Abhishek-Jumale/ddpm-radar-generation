"""
Synthetic Radar Range-Doppler Map Dataset
==========================================
Generates physically-inspired synthetic Range-Doppler (RD) maps for training
the DDPM when real radar data is unavailable. Each map simulates multiple
targets with realistic radar characteristics.

The synthetic data models:
    - Multiple targets with range, velocity, and RCS (Radar Cross Section)
    - Sidelobe patterns from windowed FFT processing
    - Background noise floor (thermal + clutter)
    - Range-dependent signal attenuation (1/R^4 power law)

This allows the diffusion model to learn the statistical structure of
Range-Doppler maps without requiring access to proprietary radar datasets.

Author: Abhishek Jumale
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple


def generate_single_rd_map(
    range_bins: int = 64,
    doppler_bins: int = 64,
    num_targets_range: Tuple[int, int] = (2, 8),
    snr_range_db: Tuple[float, float] = (10.0, 40.0),
    noise_floor_db: float = -30.0,
    sidelobe_level_db: float = -13.0,
    seed: int = None,
) -> np.ndarray:
    """
    Generate a single synthetic Range-Doppler map.

    Simulates an FMCW radar processing pipeline output:
        1. Place targets at random (range, velocity) locations
        2. Apply range-dependent power decay (R^-4 law)
        3. Add realistic sidelobe patterns (sinc-like spread)
        4. Add thermal noise + clutter floor

    Args:
        range_bins: Number of range bins (rows)
        doppler_bins: Number of Doppler bins (columns)
        num_targets_range: (min, max) number of targets per map
        snr_range_db: (min, max) target SNR in dB
        noise_floor_db: Noise floor level in dB
        sidelobe_level_db: First sidelobe level (e.g., -13 dB for rectangular window)
        seed: Random seed for reproducibility

    Returns:
        rd_map: Range-Doppler map of shape (range_bins, doppler_bins), normalized to [0, 1]
    """
    if seed is not None:
        np.random.seed(seed)

    # Initialize with noise floor
    noise_floor = 10 ** (noise_floor_db / 10)
    rd_map = np.random.rayleigh(scale=np.sqrt(noise_floor), size=(range_bins, doppler_bins))

    # Number of targets
    num_targets = np.random.randint(num_targets_range[0], num_targets_range[1] + 1)

    for _ in range(num_targets):
        # Target parameters
        range_idx = np.random.uniform(2, range_bins - 2)
        doppler_idx = np.random.uniform(2, doppler_bins - 2)
        snr_db = np.random.uniform(snr_range_db[0], snr_range_db[1])

        # Range-dependent attenuation: targets further away are weaker
        range_factor = (range_idx / range_bins) ** 2  # Simplified R^-4
        effective_snr_db = snr_db - 20 * range_factor

        amplitude = 10 ** (effective_snr_db / 20)

        # Create target response with sidelobe structure
        # This simulates the point spread function of windowed FFT
        range_axis = np.arange(range_bins)
        doppler_axis = np.arange(doppler_bins)

        # Spread in range (simulates range resolution cell)
        range_spread = np.random.uniform(0.8, 1.5)
        range_response = np.exp(-0.5 * ((range_axis - range_idx) / range_spread) ** 2)

        # Add sinc-like sidelobes
        sinc_range = np.sinc((range_axis - range_idx) / 2.0)
        sidelobe_amp = 10 ** (sidelobe_level_db / 20)
        range_response = range_response + sidelobe_amp * np.abs(sinc_range) * 0.3

        # Spread in Doppler
        doppler_spread = np.random.uniform(0.6, 1.2)
        doppler_response = np.exp(-0.5 * ((doppler_axis - doppler_idx) / doppler_spread) ** 2)

        # Combine as outer product
        target_response = amplitude * np.outer(range_response, doppler_response)
        rd_map += target_response

    # Add some clutter (extended targets / ground returns in near range)
    clutter_strength = np.random.uniform(0.1, 0.5)
    clutter_range = np.random.randint(3, range_bins // 4)
    clutter = clutter_strength * np.random.rayleigh(
        scale=0.5, size=(clutter_range, doppler_bins)
    )
    rd_map[:clutter_range, :] += clutter

    # Convert to log scale (dB-like) for better dynamic range representation
    rd_map = np.abs(rd_map)
    rd_map = 20 * np.log10(rd_map + 1e-10)

    # Normalize to [0, 1]
    rd_map = (rd_map - rd_map.min()) / (rd_map.max() - rd_map.min() + 1e-10)

    return rd_map.astype(np.float32)


class SyntheticRadarDataset(Dataset):
    """
    PyTorch Dataset of synthetic Range-Doppler maps.

    Generates a fixed-size dataset of synthetic RD maps at initialization.
    Each map is returned as a single-channel tensor normalized to [-1, 1]
    (standard for diffusion models).

    Args:
        num_samples: Number of maps in the dataset
        image_size: Spatial resolution (square maps)
        num_targets_range: (min, max) targets per map
        seed: Base random seed
    """

    def __init__(
        self,
        num_samples: int = 10000,
        image_size: int = 64,
        num_targets_range: Tuple[int, int] = (2, 8),
        seed: int = 42,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_targets_range = num_targets_range
        self.seed = seed

        # Pre-generate all maps
        print(f"Generating {num_samples} synthetic radar maps ({image_size}x{image_size})...")
        self.data = []
        for i in range(num_samples):
            rd_map = generate_single_rd_map(
                range_bins=image_size,
                doppler_bins=image_size,
                num_targets_range=num_targets_range,
                seed=seed + i,
            )
            self.data.append(rd_map)
        self.data = np.stack(self.data, axis=0)
        print(f"Dataset ready. Shape: {self.data.shape}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Returns a single RD map as tensor in [-1, 1] range."""
        rd_map = self.data[idx]
        # Add channel dimension: (H, W) -> (1, H, W)
        tensor = torch.from_numpy(rd_map).unsqueeze(0)
        # Scale from [0, 1] to [-1, 1] (standard for diffusion models)
        tensor = tensor * 2.0 - 1.0
        return tensor


if __name__ == "__main__":
    """Quick visualization test."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Synthetic Radar Range-Doppler Maps", fontsize=14)

    for i, ax in enumerate(axes.flat):
        rd_map = generate_single_rd_map(seed=i * 7)
        im = ax.imshow(rd_map, cmap="viridis", aspect="auto", origin="lower")
        ax.set_xlabel("Doppler Bin")
        ax.set_ylabel("Range Bin")
        ax.set_title(f"Sample {i+1}")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig("figures/synthetic_samples.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved figures/synthetic_samples.png")
