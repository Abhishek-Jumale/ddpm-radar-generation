# DDPM for Radar Range-Doppler Map Generation

A PyTorch implementation of **Denoising Diffusion Probabilistic Models (DDPM)** applied to the synthetic generation of automotive radar Range-Doppler (RD) maps. This project demonstrates how generative AI can be used to create physically plausible radar signals for autonomous driving simulation.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Motivation

Modern autonomous vehicles rely on radar sensors for robust perception in all weather conditions. However, collecting large-scale radar datasets is expensive and time-consuming. **Generative models** can produce realistic synthetic radar data to:

- Augment training datasets for radar-based perception models
- Enable closed-loop simulation of radar sensors
- Test perception algorithms under rare or dangerous scenarios

This project implements a DDPM that learns to generate realistic Range-Doppler maps — the fundamental output of FMCW radar signal processing — from synthetic training data with physically-inspired properties.

## Architecture

### Diffusion Process

The DDPM consists of two processes:

1. **Forward process** (fixed): Gradually adds Gaussian noise to a clean RD map over *T = 1000* timesteps according to a variance schedule β₁, ..., β_T
2. **Reverse process** (learned): A U-Net neural network learns to iteratively denoise, recovering clean RD maps from pure noise

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

The model is trained to predict the noise ε with a simple MSE loss:

$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

### U-Net Architecture

| Component | Details |
|---|---|
| Input | Single-channel 64×64 RD map |
| Encoder | 4 levels, channels: 64 → 128 → 256 → 512 |
| Decoder | Symmetric with skip connections |
| Time conditioning | Sinusoidal positional embedding → MLP |
| Attention | Self-attention at 16×16 and 8×8 resolutions |
| Normalization | GroupNorm (8 groups) |
| Activation | SiLU (Swish) |

### Synthetic Radar Data

Since real radar data requires proprietary sensors, this project includes a **physics-inspired synthetic data generator** that simulates:

- **Multiple targets** at random (range, velocity) positions
- **Range-dependent attenuation** following the radar equation (R⁻⁴ power law)
- **Sidelobe patterns** from windowed FFT processing (sinc-like response)
- **Thermal noise floor** (Rayleigh-distributed)
- **Ground clutter** in near-range bins

## Project Structure

```
ddpm-radar-project/
├── model.py          # U-Net noise prediction network
├── diffusion.py      # DDPM forward/reverse process scheduler
├── dataset.py        # Synthetic radar RD map generator
├── train.py          # Training loop with EMA & cosine LR
├── evaluate.py       # Generation, metrics & visualization
├── requirements.txt  # Dependencies
└── README.md
```

## Quick Start

### Installation

```bash
git clone https://github.com/Abhishek-Jumale/ddpm-radar-generation.git
cd ddpm-radar-generation
pip install -r requirements.txt
```

### Training

```bash
# Default config (50 epochs, 10k synthetic samples, 64×64 maps)
python train.py --epochs 50 --batch_size 64

# Faster experiment with smaller model
python train.py --epochs 30 --base_channels 32 --num_samples 5000

# Cosine noise schedule (often better quality)
python train.py --epochs 50 --schedule cosine
```

### Evaluation & Visualization

```bash
python evaluate.py --checkpoint checkpoints/ddpm_radar_best.pt --num_samples 64
```

This generates:
- `results/generated_samples.png` — Grid of generated RD maps
- `results/evaluation_comparison.png` — Statistical comparison (amplitude distribution, PSD, autocorrelation, peak statistics)
- `results/diffusion_process.png` — Forward and reverse process visualization
- `results/metrics.json` — Quantitative metrics

### Visualize Synthetic Data Only

```bash
python dataset.py  # Saves figures/synthetic_samples.png
```

## Evaluation Metrics

The generated radar maps are evaluated against reference data using:

| Metric | What it measures |
|---|---|
| **Amplitude Distribution** | Whether generated pixel intensities follow the same statistical distribution as real data |
| **Power Spectral Density** | Whether spatial frequency content matches (important for radar resolution) |
| **Spatial Autocorrelation** | Whether local correlations (target spread, sidelobes) are realistic |
| **Peak-to-Noise Ratio** | Whether the dynamic range of generated maps is physically plausible |
| **KS Test** | Two-sample Kolmogorov-Smirnov test for distribution similarity |

## Key Design Decisions

1. **Single-channel input**: Radar RD maps are naturally single-channel (power magnitude), unlike RGB images. The U-Net is adapted accordingly.

2. **Log-scale representation**: RD maps are converted to dB scale before normalization, compressing the large dynamic range typical of radar signals (~60-80 dB).

3. **Physics-informed data**: The synthetic generator encodes radar physics (R⁻⁴ law, sidelobes, clutter) so the diffusion model learns physically meaningful patterns rather than arbitrary textures.

4. **EMA weights**: Exponential Moving Average of model parameters is used during sampling for improved generation quality, following the original DDPM paper.

## Extending to Real Data

This architecture can be directly applied to real radar datasets:

- **[RADIal](https://github.com/valeoai/RADIal)** — Raw HD radar with camera and LiDAR (CVPR 2022)
- **[CARRADA](https://arxiv.org/abs/2005.01456)** — Camera and radar with Range-Angle-Doppler annotations
- **[nuScenes](https://www.nuscenes.org/)** — Multi-modal dataset including radar point clouds

To use real data, replace `SyntheticRadarDataset` with a loader for the real RD maps and adjust the normalization accordingly.

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Nichol, A. & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML 2021. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Rebut, J. et al. (2022). *Raw High-Definition Radar for Multi-Task Learning*. CVPR 2022.
- Feng, T. et al. (2025). *A Survey of World Models for Autonomous Driving*. [arXiv:2501.11260](https://arxiv.org/abs/2501.11260)

## License

MIT License — see [LICENSE](LICENSE) for details.

## Author

**Abhishek Jumale**
M.Sc. Mechatronics, University of Applied Sciences Ravensburg-Weingarten
[GitHub](https://github.com/Abhishek-Jumale) | [LinkedIn](https://linkedin.com/in/abhishek-jumale)
