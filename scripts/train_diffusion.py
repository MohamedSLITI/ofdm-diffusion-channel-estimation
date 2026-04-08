from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import torch
    import torch.optim as optim
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "PyTorch is required for training. Install torch and re-run: pip install torch"
    ) from e

from ofdm_diffusion.channel import ChannelConfig
from ofdm_diffusion.data import BatchConfig, generate_ofdm_batch
from ofdm_diffusion.diffusion.diffusion import DDPM, DDPMConfig
from ofdm_diffusion.diffusion.unet import ConditionalUNet2D, UNetConfig
from ofdm_diffusion.ofdm import OFDMConfig, ls_channel_estimate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["channel", "denoise"], default="channel")
    p.add_argument("--qam", type=int, choices=[16, 64], default=16)
    p.add_argument("--fft", type=int, choices=[64, 128, 256], default=64)
    p.add_argument("--cp", type=int, default=None)
    p.add_argument("--num-symbols", type=int, default=1)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--ddpm-timesteps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def sample_channel_cfg(rng: np.random.Generator) -> ChannelConfig:
    fading = rng.choice(["rayleigh", "rician", "awgn"], p=[0.55, 0.35, 0.10]).item()
    snr_db = float(rng.uniform(0.0, 30.0))
    doppler_hz = float(rng.choice([0.0, 30.0, 120.0, 300.0], p=[0.50, 0.25, 0.20, 0.05]).item())
    if fading == "awgn":
        return ChannelConfig(fading="awgn", snr_db=snr_db, doppler_hz=doppler_hz, rng_seed=int(rng.integers(1e9)))
    return ChannelConfig(
        fading=fading,
        snr_db=snr_db,
        doppler_hz=doppler_hz,
        k_factor=float(rng.uniform(0.0, 10.0)),
        rng_seed=int(rng.integers(1e9)),
    )


def build_model(task: Literal["channel", "denoise"], num_symbols: int) -> tuple[DDPM, DDPMConfig, UNetConfig]:
    ddpm_cfg = DDPMConfig(timesteps=1000, beta_schedule="cosine", prediction="eps")
    if task == "channel":
        x_ch = 2
        cond_ch = 2 + 2 + 1
        unet_cfg = UNetConfig(
            in_channels=x_ch + cond_ch,
            out_channels=x_ch,
            base_channels=64,
            channel_mults=(1, 2, 4),
            num_res_blocks=2,
            dropout=0.0,
            attention_at=(2,),
            time_embed_dim=256,
        )
    else:
        x_ch = 2
        cond_ch = 2 + 2 + 2
        unet_cfg = UNetConfig(
            in_channels=x_ch + cond_ch,
            out_channels=x_ch,
            base_channels=64,
            channel_mults=(1, 2, 4),
            num_res_blocks=2,
            dropout=0.0,
            attention_at=(2,),
            time_embed_dim=256,
        )
    net = ConditionalUNet2D(unet_cfg)
    ddpm = DDPM(net, ddpm_cfg)
    return ddpm, ddpm_cfg, unet_cfg


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    ofdm_cfg = OFDMConfig(fft_size=args.fft, cp_len=args.cp, qam_order=args.qam, pilot_spacing=4)
    batch_cfg = BatchConfig(num_ofdm_symbols=args.num_symbols, batch_size=args.batch)

    ddpm, ddpm_cfg, unet_cfg = build_model(args.task, num_symbols=args.num_symbols)
    ddpm_cfg = DDPMConfig(**{**asdict(ddpm_cfg), "timesteps": int(args.ddpm_timesteps)})
    ddpm = DDPM(ddpm.model, ddpm_cfg)
    ddpm = ddpm.to(torch.device(args.device))
    opt = optim.AdamW(ddpm.parameters(), lr=args.lr)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ema_loss = None
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        channel_cfg = sample_channel_cfg(rng)
        batch = generate_ofdm_batch(ofdm_cfg, channel_cfg, batch_cfg, rng=rng)
        y_freq = batch["y_freq"].astype(np.complex128)
        pilot_symbols = batch["pilot_symbols"]
        pilot_idx = batch["pilot_indices"]
        h_true = batch["h_freq"]
        noise_var = float(batch["noise_var"])

        if h_true is None:
            continue

        b = batch_cfg.batch_size
        s = batch_cfg.num_ofdm_symbols
        n = ofdm_cfg.fft_size

        y = y_freq.reshape(b * s, n)
        pilots = np.tile(pilot_symbols, (b, 1)).reshape(b * s, -1)
        h_ls = ls_channel_estimate(y, pilots, pilot_idx, fft_size=n).reshape(b, s, n)

        pilot_mask = np.zeros((b, 1, s, n), dtype=np.float32)
        pilot_mask[:, 0, :, pilot_idx] = 1.0

        y_2ch = np.stack([y_freq.real, y_freq.imag], axis=1).astype(np.float32)
        hls_2ch = np.stack([h_ls.real, h_ls.imag], axis=1).astype(np.float32)

        if args.task == "channel":
            x0 = np.stack([h_true.real, h_true.imag], axis=1).astype(np.float32)
            cond = np.concatenate([y_2ch, hls_2ch, pilot_mask], axis=1)
        else:
            x_clean = batch["x_freq"].astype(np.complex128)
            x0 = np.stack([x_clean.real, x_clean.imag], axis=1).astype(np.float32)
            h_est = h_ls
            x_hat = y_freq / np.where(np.abs(h_est) < 1e-12, 1e-12 + 0j, h_est)
            xhat_2ch = np.stack([x_hat.real, x_hat.imag], axis=1).astype(np.float32)
            hest_2ch = hls_2ch
            cond = np.concatenate([xhat_2ch, y_2ch, hest_2ch], axis=1)

        x0_t = torch.from_numpy(x0).to(args.device)
        cond_t = torch.from_numpy(cond).to(args.device)
        loss = ddpm.p_losses(x0=x0_t, cond=cond_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
        opt.step()

        l = float(loss.detach().cpu().item())
        ema_loss = l if ema_loss is None else 0.98 * ema_loss + 0.02 * l

        if step % args.log_every == 0:
            dt = time.perf_counter() - t0
            print(
                f"step={step} loss={l:.6f} ema={ema_loss:.6f} snr={channel_cfg.snr_db:.1f} "
                f"fading={channel_cfg.fading} doppler={channel_cfg.doppler_hz:.1f} dt={dt:.2f}s"
            )
            t0 = time.perf_counter()

        if step % args.save_every == 0:
            ckpt_path = ckpt_dir / f"ddpm_{args.task}_step{step}.pt"
            torch.save(
                {
                    "ddpm": ddpm.state_dict(),
                    "ddpm_cfg": asdict(ddpm_cfg),
                    "unet_cfg": asdict(unet_cfg),
                    "ofdm_cfg": asdict(ofdm_cfg),
                    "task": args.task,
                    "noise_var_example": noise_var,
                },
                ckpt_path,
            )
            print(f"saved {ckpt_path}")


if __name__ == "__main__":
    main()
