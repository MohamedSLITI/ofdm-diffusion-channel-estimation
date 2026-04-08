from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofdm_diffusion.channel import ChannelConfig, WirelessChannel
from ofdm_diffusion.ofdm import OFDMConfig, OFDMReceiver, OFDMTransmitter, ber, qam_hard_indices


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--qam", type=int, choices=[16, 64], default=16)
    p.add_argument("--fft", type=int, choices=[64, 128, 256], default=64)
    p.add_argument("--cp", type=int, default=None)
    p.add_argument("--num-symbols", type=int, default=1)
    p.add_argument("--frames", type=int, default=500)
    p.add_argument("--snr-start", type=float, default=0.0)
    p.add_argument("--snr-end", type=float, default=30.0)
    p.add_argument("--snr-step", type=float, default=5.0)
    p.add_argument("--fading", choices=["awgn", "rayleigh", "rician"], default="rayleigh")
    p.add_argument("--doppler-hz", type=float, default=0.0)
    p.add_argument("--k-factor", type=float, default=3.0)
    p.add_argument("--out", type=str, default="results.csv")
    p.add_argument("--diffusion-channel-ckpt", type=str, default=None)
    p.add_argument("--diffusion-denoise-ckpt", type=str, default=None)
    p.add_argument("--diffusion-steps", type=int, default=50)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def try_load_diffusion_channel_estimator(
    ckpt_path: Optional[str], steps: int, device: str
):
    if ckpt_path is None:
        return None
    if not Path(ckpt_path).exists():
        print(f"Diffusion channel checkpoint not found: {ckpt_path}. Running baselines only for channel estimation.")
        return None
    try:
        import torch

        from ofdm_diffusion.diffusion.bridges import DiffusionChannelEstimator, DiffusionRuntimeConfig
        from ofdm_diffusion.diffusion.diffusion import DDPMConfig
        from ofdm_diffusion.diffusion.unet import UNetConfig
    except Exception:
        return None

    ckpt = torch.load(ckpt_path, map_location=torch.device(device))
    ddpm_cfg = DDPMConfig(**ckpt["ddpm_cfg"])
    unet_cfg = UNetConfig(**ckpt["unet_cfg"])
    runtime = DiffusionRuntimeConfig(device=device, sampler="ddim", steps=int(steps), eta=0.0)
    return DiffusionChannelEstimator(
        checkpoint_path=ckpt_path, ddpm_cfg=ddpm_cfg, unet_cfg=unet_cfg, runtime=runtime
    )


def try_load_diffusion_symbol_denoiser(
    ckpt_path: Optional[str], steps: int, device: str
):
    if ckpt_path is None:
        return None
    if not Path(ckpt_path).exists():
        print(f"Diffusion denoiser checkpoint not found: {ckpt_path}. Running without diffusion denoiser.")
        return None
    try:
        import torch

        from ofdm_diffusion.diffusion.bridges import DiffusionRuntimeConfig, DiffusionSymbolDenoiser
        from ofdm_diffusion.diffusion.diffusion import DDPMConfig
        from ofdm_diffusion.diffusion.unet import UNetConfig
    except Exception:
        return None

    ckpt = torch.load(ckpt_path, map_location=torch.device(device))
    ddpm_cfg = DDPMConfig(**ckpt["ddpm_cfg"])
    unet_cfg = UNetConfig(**ckpt["unet_cfg"])
    runtime = DiffusionRuntimeConfig(device=device, sampler="ddim", steps=int(steps), eta=0.0)
    return DiffusionSymbolDenoiser(
        checkpoint_path=ckpt_path, ddpm_cfg=ddpm_cfg, unet_cfg=unet_cfg, runtime=runtime
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    ofdm_cfg = OFDMConfig(fft_size=args.fft, cp_len=args.cp, qam_order=args.qam, pilot_spacing=4)
    tx = OFDMTransmitter(ofdm_cfg)
    rx = OFDMReceiver(ofdm_cfg)

    diff_ch = try_load_diffusion_channel_estimator(args.diffusion_channel_ckpt, args.diffusion_steps, args.device)
    diff_dn = try_load_diffusion_symbol_denoiser(args.diffusion_denoise_ckpt, args.diffusion_steps, args.device)
    if (args.diffusion_channel_ckpt or args.diffusion_denoise_ckpt) and (diff_ch is None and diff_dn is None):
        print("Diffusion checkpoints provided but PyTorch or checkpoints could not be loaded. Running baselines only.")

    snrs = np.arange(args.snr_start, args.snr_end + 1e-9, args.snr_step, dtype=np.float64)

    rows = []
    for snr_db in snrs.tolist():
        ch_cfg = ChannelConfig(
            fading=args.fading,
            snr_db=float(snr_db),
            doppler_hz=float(args.doppler_hz),
            k_factor=float(args.k_factor),
            rng_seed=int(rng.integers(1e9)),
        )
        ch = WirelessChannel(ch_cfg)

        ber_ls = []
        ber_mmse = []
        ber_diff = []
        ser_ls = []
        ser_mmse = []
        ser_diff = []
        t_ls = []
        t_mmse = []
        t_diff = []

        ofdm_symbol_duration_s = (ofdm_cfg.fft_size + ofdm_cfg.cp_len) / float(ch_cfg.sample_rate)

        bits_per_symbol = ofdm_cfg.num_data_subcarriers * ofdm_cfg.bits_per_qam_symbol
        needed = args.num_symbols * bits_per_symbol
        pilots = tx.pilots(args.num_symbols)

        for _ in range(args.frames):
            bits = rng.integers(0, 2, size=needed, dtype=np.uint8)
            tx_out = tx.transmit(bits, num_symbols=args.num_symbols, pilot_symbols=pilots)
            ch_out = ch.transmit(
                tx_out["x_cp"],
                ofdm_symbol_duration_s=ofdm_symbol_duration_s,
                fft_size=ofdm_cfg.fft_size,
            )
            y = ch_out["y"]

            t0 = time.perf_counter()
            out_ls = rx.receive(
                y,
                pilot_symbols=pilots,
                channel_estimator="ls",
                timing_sync=True,
                diffusion_enhancer=None,
                denoise_symbols=None,
            )
            t_ls.append(time.perf_counter() - t0)
            ber_ls.append(ber(bits, out_ls["bits_hat"]))
            ser_ls.append(
                float(
                    np.mean(
                        qam_hard_indices(tx_out["qam_symbols"].reshape(-1), ofdm_cfg.qam_order)
                        != qam_hard_indices(out_ls["data_syms_hat"], ofdm_cfg.qam_order)
                    )
                )
            )

            t1 = time.perf_counter()
            out_mmse = rx.receive(
                y,
                pilot_symbols=pilots,
                channel_estimator="mmse",
                timing_sync=True,
                noise_var=float(ch_out["noise_var"]),
            )
            t_mmse.append(time.perf_counter() - t1)
            ber_mmse.append(ber(bits, out_mmse["bits_hat"]))
            ser_mmse.append(
                float(
                    np.mean(
                        qam_hard_indices(tx_out["qam_symbols"].reshape(-1), ofdm_cfg.qam_order)
                        != qam_hard_indices(out_mmse["data_syms_hat"], ofdm_cfg.qam_order)
                    )
                )
            )

            if diff_ch is None and diff_dn is None:
                continue

            def _enhance(**kwargs):
                if diff_ch is None:
                    return kwargs["h_ls"]
                return diff_ch(**kwargs)

            def _denoise(**kwargs):
                if diff_dn is None:
                    return kwargs["x_hat_freq"]
                return diff_dn(**kwargs)

            t2 = time.perf_counter()
            out_diff = rx.receive(
                y,
                pilot_symbols=pilots,
                channel_estimator="ls",
                timing_sync=True,
                diffusion_enhancer=_enhance,
                denoise_symbols=_denoise,
            )
            t_diff.append(time.perf_counter() - t2)
            ber_diff.append(ber(bits, out_diff["bits_hat"]))
            ser_diff.append(
                float(
                    np.mean(
                        qam_hard_indices(tx_out["qam_symbols"].reshape(-1), ofdm_cfg.qam_order)
                        != qam_hard_indices(out_diff["data_syms_hat"], ofdm_cfg.qam_order)
                    )
                )
            )

        row = {
            "snr_db": float(snr_db),
            "ber_ls": float(np.mean(ber_ls)),
            "ber_mmse": float(np.mean(ber_mmse)),
            "ser_ls": float(np.mean(ser_ls)),
            "ser_mmse": float(np.mean(ser_mmse)),
            "t_ls_ms": float(np.mean(t_ls) * 1000.0),
            "t_mmse_ms": float(np.mean(t_mmse) * 1000.0),
        }
        if ber_diff:
            row.update(
                {
                    "ber_diff": float(np.mean(ber_diff)),
                    "ser_diff": float(np.mean(ser_diff)),
                    "t_diff_ms": float(np.mean(t_diff) * 1000.0),
                }
            )
        rows.append(row)
        print(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path}")

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    plt.figure()
    plt.semilogy([r["snr_db"] for r in rows], [r["ber_ls"] for r in rows], marker="o", label="LS")
    plt.semilogy([r["snr_db"] for r in rows], [r["ber_mmse"] for r in rows], marker="o", label="MMSE")
    if "ber_diff" in rows[0]:
        plt.semilogy([r["snr_db"] for r in rows], [r.get("ber_diff", np.nan) for r in rows], marker="o", label="Diffusion")
    plt.grid(True, which="both")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.legend()
    fig_path = out_path.with_suffix(".png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
