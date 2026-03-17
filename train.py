"""
DDPM Training Script for Radar Range-Doppler Map Generation
=============================================================
Trains a Denoising Diffusion Probabilistic Model on synthetic radar data.

Usage:
    python train.py --epochs 50 --batch_size 64 --image_size 64

Author: Abhishek Jumale
"""

import os
import argparse
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import UNet
from diffusion import DDPMScheduler
from dataset import SyntheticRadarDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train DDPM on Radar RD Maps")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--image_size", type=int, default=64, help="Image size (square)")
    parser.add_argument("--num_samples", type=int, default=10000, help="Dataset size")
    parser.add_argument("--timesteps", type=int, default=1000, help="Diffusion timesteps T")
    parser.add_argument("--base_channels", type=int, default=64, help="Base UNet channels")
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="EMA decay rate")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Save directory")
    parser.add_argument("--log_every", type=int, default=10, help="Log every N batches")
    parser.add_argument("--save_every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {name: param.clone().detach() for name, param in model.named_parameters()}

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply(self, model: nn.Module):
        """Apply EMA weights to model (for sampling)."""
        self.backup = {name: param.clone() for name, param in model.named_parameters()}
        for name, param in model.named_parameters():
            param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        """Restore original weights after sampling."""
        for name, param in model.named_parameters():
            param.data.copy_(self.backup[name])


def train(args):
    # Setup
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Training on: {device}")
    print(f"Config: {json.dumps(vars(args), indent=2)}")

    # Dataset
    dataset = SyntheticRadarDataset(
        num_samples=args.num_samples,
        image_size=args.image_size,
        seed=args.seed,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Model
    model = UNet(
        in_channels=1,
        base_channels=args.base_channels,
        channel_mults=(1, 2, 4, 8),
        time_emb_dim=256,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Diffusion scheduler
    scheduler = DDPMScheduler(
        num_timesteps=args.timesteps,
        schedule=args.schedule,
        device=device,
    )

    # Optimizer & LR schedule
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # EMA
    ema = EMA(model, decay=args.ema_decay)

    # Training loop
    loss_history = []
    best_loss = float("inf")

    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Dataset: {len(dataset)} samples | Batches/epoch: {len(dataloader)}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, x_0 in enumerate(dataloader):
            x_0 = x_0.to(device)
            batch_size = x_0.shape[0]

            # Sample random timesteps
            t = torch.randint(0, args.timesteps, (batch_size,), device=device)

            # Forward diffusion: add noise
            noise = torch.randn_like(x_0)
            x_t, _ = scheduler.q_sample(x_0, t, noise)

            # Predict noise
            predicted_noise = model(x_t, t)

            # Simple MSE loss (L_simple from DDPM paper)
            loss = nn.functional.mse_loss(predicted_noise, noise)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Update EMA
            ema.update(model)

            epoch_loss += loss.item()

            if (batch_idx + 1) % args.log_every == 0:
                avg = epoch_loss / (batch_idx + 1)
                print(
                    f"  Epoch {epoch}/{args.epochs} | "
                    f"Batch {batch_idx+1}/{len(dataloader)} | "
                    f"Loss: {loss.item():.6f} | Avg: {avg:.6f}"
                )

        # Epoch summary
        avg_loss = epoch_loss / len(dataloader)
        elapsed = time.time() - epoch_start
        loss_history.append(avg_loss)
        lr_scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss: {avg_loss:.6f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        # Save checkpoint
        if epoch % args.save_every == 0 or avg_loss < best_loss:
            if avg_loss < best_loss:
                best_loss = avg_loss
                tag = "best"
            else:
                tag = f"epoch_{epoch}"

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "ema_shadow": ema.shadow,
                "loss": avg_loss,
                "loss_history": loss_history,
                "config": vars(args),
            }
            path = os.path.join(args.save_dir, f"ddpm_radar_{tag}.pt")
            torch.save(checkpoint, path)
            print(f"  -> Saved checkpoint: {path}")

    # Save final training curve data
    curve_path = os.path.join(args.save_dir, "loss_history.json")
    with open(curve_path, "w") as f:
        json.dump({"loss_history": loss_history, "config": vars(args)}, f, indent=2)
    print(f"\nTraining complete! Loss history saved to {curve_path}")
    print(f"Best loss: {best_loss:.6f}")

    return model, ema, scheduler, loss_history


if __name__ == "__main__":
    args = parse_args()
    train(args)
