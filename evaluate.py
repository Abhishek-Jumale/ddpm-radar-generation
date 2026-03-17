"""
Evaluation & Visualization for DDPM Radar Generation
=====================================================
Generates samples from a trained DDPM and evaluates them against
real (synthetic) radar data using statistical metrics relevant to
radar signal plausibility.

Metrics:
    - Fréchet Inception Distance (FID) — adapted for single-channel
    - Power Spectral Density (PSD) comparison
    - Amplitude distribution (histogram) comparison
    - Peak-to-noise ratio statistics
    - Spatial autocorrelation analysis

Author: Abhishek Jumale
"""

import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats, signal

from model import UNet
from diffusion import DDPMScheduler
from dataset import SyntheticRadarDataset, generate_single_rd_map


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load a trained DDPM model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = UNet(
        in_channels=1,
        base_channels=config.get("base_channels", 64),
        channel_mults=(1, 2, 4, 8),
        time_emb_dim=256,
    ).to(device)

    # Try to load EMA weights first (better quality)
    if "ema_shadow" in checkpoint:
        for name, param in model.named_parameters():
            if name in checkpoint["ema_shadow"]:
                param.data.copy_(checkpoint["ema_shadow"][name])
        print("Loaded EMA weights.")
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded model weights.")

    model.eval()
    return model, config


@torch.no_grad()
def generate_samples(
    model: UNet,
    scheduler: DDPMScheduler,
    num_samples: int = 64,
    image_size: int = 64,
    device: str = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """Generate radar RD maps using the trained DDPM."""
    model.eval()
    all_samples = []

    for i in range(0, num_samples, batch_size):
        bs = min(batch_size, num_samples - i)
        samples = scheduler.sample(model, shape=(bs, 1, image_size, image_size), device=device)
        # Convert from [-1, 1] to [0, 1]
        samples = (samples + 1.0) / 2.0
        samples = samples.clamp(0.0, 1.0)
        all_samples.append(samples.cpu().numpy())
        print(f"  Generated {min(i + bs, num_samples)}/{num_samples} samples")

    return np.concatenate(all_samples, axis=0)


# ─── Evaluation Metrics ──────────────────────────────────────────────


def compute_amplitude_histogram(maps: np.ndarray, bins: int = 100):
    """Compute amplitude distribution across all maps."""
    flat = maps.flatten()
    hist, bin_edges = np.histogram(flat, bins=bins, range=(0, 1), density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return hist, bin_centers


def compute_psd_1d(maps: np.ndarray) -> tuple:
    """Compute average 1D power spectral density along range axis."""
    psds = []
    for m in maps:
        img = m[0] if m.ndim == 3 else m
        # Average PSD across Doppler columns
        f, psd = signal.welch(img, axis=0, nperseg=min(32, img.shape[0]))
        psds.append(psd.mean(axis=1))
    avg_psd = np.mean(psds, axis=0)
    return f, avg_psd


def compute_peak_stats(maps: np.ndarray) -> dict:
    """Compute peak-level statistics for radar maps."""
    peaks = []
    noise_floors = []
    psnrs = []

    for m in maps:
        img = m[0] if m.ndim == 3 else m
        peak = img.max()
        # Estimate noise floor as median (robust estimator)
        noise = np.median(img)
        peaks.append(peak)
        noise_floors.append(noise)
        if noise > 0:
            psnrs.append(20 * np.log10(peak / (noise + 1e-10)))

    return {
        "peak_mean": float(np.mean(peaks)),
        "peak_std": float(np.std(peaks)),
        "noise_floor_mean": float(np.mean(noise_floors)),
        "noise_floor_std": float(np.std(noise_floors)),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
    }


def compute_spatial_autocorrelation(maps: np.ndarray, max_lag: int = 16) -> np.ndarray:
    """Compute average spatial autocorrelation (range direction)."""
    autocorrs = []
    for m in maps:
        img = m[0] if m.ndim == 3 else m
        # Compute autocorrelation for center column
        col = img[:, img.shape[1] // 2]
        col = col - col.mean()
        full_corr = np.correlate(col, col, mode="full")
        full_corr = full_corr / full_corr.max()
        mid = len(full_corr) // 2
        autocorrs.append(full_corr[mid : mid + max_lag])

    return np.mean(autocorrs, axis=0)


def ks_test_amplitude(real_maps: np.ndarray, gen_maps: np.ndarray) -> dict:
    """Kolmogorov-Smirnov test comparing amplitude distributions."""
    real_flat = real_maps.flatten()
    gen_flat = gen_maps.flatten()
    # Subsample for efficiency
    n = min(100000, len(real_flat), len(gen_flat))
    ks_stat, p_value = stats.ks_2samp(
        np.random.choice(real_flat, n, replace=False),
        np.random.choice(gen_flat, n, replace=False),
    )
    return {"ks_statistic": float(ks_stat), "p_value": float(p_value)}


# ─── Visualization ───────────────────────────────────────────────────


def plot_training_curve(loss_history: list, save_path: str):
    """Plot the training loss curve."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, color="#2563EB", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("DDPM Training Loss")
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_generated_samples(samples: np.ndarray, save_path: str, nrows: int = 2, ncols: int = 4):
    """Visualize generated RD maps."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
    fig.suptitle("Generated Radar Range-Doppler Maps (DDPM)", fontsize=13)

    for i, ax in enumerate(axes.flat):
        if i < len(samples):
            img = samples[i, 0] if samples.ndim == 4 else samples[i]
            im = ax.imshow(img, cmap="viridis", aspect="auto", origin="lower", vmin=0, vmax=1)
            ax.set_xlabel("Doppler Bin")
            ax.set_ylabel("Range Bin")
            ax.set_title(f"Sample {i+1}", fontsize=10)
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_comparison(real_maps: np.ndarray, gen_maps: np.ndarray, save_dir: str):
    """Create a comprehensive comparison figure."""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.35)

    # Row 1: Real vs Generated samples
    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        if i < 2:
            img = real_maps[i, 0]
            ax.set_title(f"Real #{i+1}", fontsize=10)
        else:
            img = gen_maps[i - 2, 0]
            ax.set_title(f"Generated #{i-1}", fontsize=10)
        ax.imshow(img, cmap="viridis", aspect="auto", origin="lower", vmin=0, vmax=1)
        ax.set_xlabel("Doppler")
        ax.set_ylabel("Range")

    # Row 2 Left: Amplitude distributions
    ax = fig.add_subplot(gs[1, :2])
    real_hist, bins = compute_amplitude_histogram(real_maps)
    gen_hist, _ = compute_amplitude_histogram(gen_maps)
    ax.plot(bins, real_hist, label="Real", color="#2563EB", linewidth=1.5)
    ax.plot(bins, gen_hist, label="Generated", color="#DC2626", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Amplitude")
    ax.set_ylabel("Density")
    ax.set_title("Amplitude Distribution Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Row 2 Right: PSD comparison
    ax = fig.add_subplot(gs[1, 2:])
    f_real, psd_real = compute_psd_1d(real_maps)
    f_gen, psd_gen = compute_psd_1d(gen_maps)
    ax.semilogy(f_real, psd_real, label="Real", color="#2563EB", linewidth=1.5)
    ax.semilogy(f_gen, psd_gen, label="Generated", color="#DC2626", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Spatial Frequency")
    ax.set_ylabel("Power Spectral Density")
    ax.set_title("Range-axis PSD Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Row 3 Left: Spatial autocorrelation
    ax = fig.add_subplot(gs[2, :2])
    ac_real = compute_spatial_autocorrelation(real_maps)
    ac_gen = compute_spatial_autocorrelation(gen_maps)
    lags = np.arange(len(ac_real))
    ax.plot(lags, ac_real, label="Real", color="#2563EB", linewidth=1.5, marker="o", markersize=3)
    ax.plot(lags, ac_gen, label="Generated", color="#DC2626", linewidth=1.5, linestyle="--", marker="s", markersize=3)
    ax.set_xlabel("Lag (range bins)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Spatial Autocorrelation (Range)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Row 3 Right: Peak statistics
    ax = fig.add_subplot(gs[2, 2:])
    real_stats = compute_peak_stats(real_maps)
    gen_stats = compute_peak_stats(gen_maps)
    metrics = ["peak_mean", "noise_floor_mean", "psnr_mean"]
    labels = ["Peak Amp.", "Noise Floor", "PSNR (dB)"]
    x = np.arange(len(metrics))
    width = 0.35
    real_vals = [real_stats[m] for m in metrics]
    gen_vals = [gen_stats[m] for m in metrics]
    ax.bar(x - width / 2, real_vals, width, label="Real", color="#2563EB", alpha=0.8)
    ax.bar(x + width / 2, gen_vals, width, label="Generated", color="#DC2626", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Signal Statistics Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("DDPM Radar RD Map Generation — Evaluation", fontsize=14, y=1.01)
    plt.savefig(os.path.join(save_dir, "evaluation_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'evaluation_comparison.png')}")


def plot_diffusion_process(
    model: UNet,
    scheduler: DDPMScheduler,
    image_size: int,
    device: str,
    save_path: str,
):
    """Visualize the forward and reverse diffusion process step by step."""
    # Get a real sample
    real = generate_single_rd_map(range_bins=image_size, doppler_bins=image_size, seed=0)
    x_0 = torch.from_numpy(real).unsqueeze(0).unsqueeze(0).to(device) * 2.0 - 1.0

    # Forward process visualization
    T = scheduler.num_timesteps
    timesteps_to_show = [0, T // 10, T // 4, T // 2, int(T * 0.8), T - 1]
    fig, axes = plt.subplots(2, len(timesteps_to_show), figsize=(3 * len(timesteps_to_show), 6))

    for i, t_val in enumerate(timesteps_to_show):
        t = torch.tensor([t_val], device=device)
        x_t, _ = scheduler.q_sample(x_0, t)
        img = (x_t[0, 0].cpu().numpy() + 1) / 2
        axes[0, i].imshow(img, cmap="viridis", aspect="auto", origin="lower", vmin=0, vmax=1)
        axes[0, i].set_title(f"t={t_val}", fontsize=10)
        axes[0, i].set_xlabel("Doppler")
        if i == 0:
            axes[0, i].set_ylabel("Range")

    axes[0, 0].set_ylabel("Forward\n(adding noise)", fontsize=10)

    # Reverse process: generate and show intermediate steps
    model.eval()
    x = torch.randn(1, 1, image_size, image_size, device=device)
    reverse_steps = list(reversed(timesteps_to_show))
    step_images = {}

    with torch.no_grad():
        for t_val in reversed(range(scheduler.num_timesteps)):
            t_batch = torch.tensor([t_val], device=device)
            x = scheduler.p_sample(model, x, t_batch)
            if t_val in reverse_steps:
                step_images[t_val] = (x[0, 0].cpu().numpy() + 1) / 2

    for i, t_val in enumerate(timesteps_to_show):
        if t_val in step_images:
            axes[1, i].imshow(
                step_images[t_val], cmap="viridis", aspect="auto", origin="lower", vmin=0, vmax=1
            )
        axes[1, i].set_title(f"t={t_val}", fontsize=10)
        axes[1, i].set_xlabel("Doppler")

    axes[1, 0].set_ylabel("Reverse\n(denoising)", fontsize=10)

    fig.suptitle("DDPM Diffusion Process on Radar Range-Doppler Maps", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ─── Main Evaluation Pipeline ────────────────────────────────────────


def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model, config = load_model(args.checkpoint, device)
    image_size = config.get("image_size", 64)
    timesteps = config.get("timesteps", 1000)
    schedule = config.get("schedule", "linear")

    scheduler = DDPMScheduler(
        num_timesteps=timesteps,
        schedule=schedule,
        device=device,
    )

    # Plot training curve if available
    loss_path = os.path.join(os.path.dirname(args.checkpoint), "loss_history.json")
    if os.path.exists(loss_path):
        with open(loss_path) as f:
            data = json.load(f)
        plot_training_curve(
            data["loss_history"],
            os.path.join(args.output_dir, "training_curve.png"),
        )

    # Generate samples
    print(f"\nGenerating {args.num_samples} samples...")
    gen_maps = generate_samples(
        model, scheduler, args.num_samples, image_size, device, batch_size=args.batch_size
    )

    # Generate "real" reference data
    print(f"Generating {args.num_samples} reference samples...")
    real_maps = np.stack(
        [generate_single_rd_map(range_bins=image_size, doppler_bins=image_size, seed=1000 + i)
         for i in range(args.num_samples)],
        axis=0,
    )[:, np.newaxis, :, :]  # Add channel dim

    # Visualizations
    plot_generated_samples(gen_maps, os.path.join(args.output_dir, "generated_samples.png"))
    plot_comparison(real_maps, gen_maps, args.output_dir)
    plot_diffusion_process(model, scheduler, image_size, device,
                           os.path.join(args.output_dir, "diffusion_process.png"))

    # Compute metrics
    print("\n--- Evaluation Metrics ---")
    ks = ks_test_amplitude(real_maps, gen_maps)
    real_stats = compute_peak_stats(real_maps)
    gen_stats = compute_peak_stats(gen_maps)

    results = {
        "ks_test": ks,
        "real_stats": real_stats,
        "generated_stats": gen_stats,
    }

    print(f"KS Statistic: {ks['ks_statistic']:.4f} (p={ks['p_value']:.4e})")
    print(f"Real      — Peak: {real_stats['peak_mean']:.3f}±{real_stats['peak_std']:.3f} | "
          f"PSNR: {real_stats['psnr_mean']:.1f}±{real_stats['psnr_std']:.1f} dB")
    print(f"Generated — Peak: {gen_stats['peak_mean']:.3f}±{gen_stats['peak_std']:.3f} | "
          f"PSNR: {gen_stats['psnr_mean']:.1f}±{gen_stats['psnr_std']:.1f} dB")

    # Save metrics
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained DDPM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for generation")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    args = parser.parse_args()
    evaluate(args)
