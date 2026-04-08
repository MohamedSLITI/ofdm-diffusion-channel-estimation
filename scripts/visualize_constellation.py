from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofdm_diffusion.channel import ChannelConfig, WirelessChannel
from ofdm_diffusion.ofdm import OFDMConfig, OFDMReceiver, OFDMTransmitter, ber, qam_constellation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--qam", type=int, choices=[16, 64], default=16)
    p.add_argument("--fft", type=int, choices=[64, 128, 256], default=64)
    p.add_argument("--cp", type=int, default=None)
    p.add_argument("--num-symbols", type=int, default=1)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--snr-start", type=float, default=0.0)
    p.add_argument("--snr-end", type=float, default=30.0)
    p.add_argument("--snr-step", type=float, default=5.0)
    p.add_argument("--fading", choices=["awgn", "rayleigh", "rician"], default="rayleigh")
    p.add_argument("--doppler-hz", type=float, default=0.0)
    p.add_argument("--k-factor", type=float, default=3.0)
    p.add_argument("--out", type=str, default="constellation.gif")
    p.add_argument("--diffusion-channel-ckpt", type=str, default=None)
    p.add_argument("--diffusion-denoise-ckpt", type=str, default=None)
    p.add_argument("--diffusion-steps", type=int, default=50)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def try_load_diffusion(ckpt_ch: Optional[str], ckpt_dn: Optional[str], steps: int, device: str):
    if ckpt_ch is None and ckpt_dn is None:
        return None, None
    if ckpt_ch is not None and not Path(ckpt_ch).exists():
        print(f"Diffusion channel checkpoint not found: {ckpt_ch}. Running without diffusion channel estimator.")
        ckpt_ch = None
    if ckpt_dn is not None and not Path(ckpt_dn).exists():
        print(f"Diffusion denoiser checkpoint not found: {ckpt_dn}. Running without diffusion denoiser.")
        ckpt_dn = None
    if ckpt_ch is None and ckpt_dn is None:
        return None, None
    try:
        import torch

        from ofdm_diffusion.diffusion.bridges import DiffusionChannelEstimator, DiffusionRuntimeConfig, DiffusionSymbolDenoiser
        from ofdm_diffusion.diffusion.diffusion import DDPMConfig
        from ofdm_diffusion.diffusion.unet import UNetConfig
    except Exception:
        return None, None

    runtime = DiffusionRuntimeConfig(device=device, sampler="ddim", steps=int(steps), eta=0.0)
    diff_ch = None
    diff_dn = None
    if ckpt_ch is not None:
        ckpt = torch.load(ckpt_ch, map_location=torch.device(device))
        diff_ch = DiffusionChannelEstimator(
            checkpoint_path=ckpt_ch, ddpm_cfg=DDPMConfig(**ckpt["ddpm_cfg"]), unet_cfg=UNetConfig(**ckpt["unet_cfg"]), runtime=runtime
        )
    if ckpt_dn is not None:
        ckpt = torch.load(ckpt_dn, map_location=torch.device(device))
        diff_dn = DiffusionSymbolDenoiser(
            checkpoint_path=ckpt_dn, ddpm_cfg=DDPMConfig(**ckpt["ddpm_cfg"]), unet_cfg=UNetConfig(**ckpt["unet_cfg"]), runtime=runtime
        )
    return diff_ch, diff_dn


def _colors(n: int) -> list[tuple[int, int, int]]:
    base = [
        (228, 26, 28),
        (55, 126, 184),
        (77, 175, 74),
        (152, 78, 163),
        (255, 127, 0),
        (255, 255, 51),
        (166, 86, 40),
        (247, 129, 191),
    ]
    out = []
    for i in range(n):
        out.append(base[i % len(base)])
    return out


def _nearest_idx(points: np.ndarray, ref: np.ndarray) -> np.ndarray:
    points = points.reshape(-1, 1)
    ref = ref.reshape(1, -1)
    d2 = np.abs(points - ref) ** 2
    return np.argmin(d2, axis=1)


def render_constellation(
    points: np.ndarray,
    ref: np.ndarray,
    title: str,
    subtitle: str,
    size: int = 560,
    lim: float = 2.0,
) -> Image.Image:
    img = Image.new("RGB", (size, size), (18, 18, 20))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    cx = cy = size // 2
    scale = (size * 0.42) / lim

    draw.line([(0, cy), (size, cy)], fill=(80, 80, 80), width=1)
    draw.line([(cx, 0), (cx, size)], fill=(80, 80, 80), width=1)
    draw.rectangle([(8, 8), (size - 8, size - 8)], outline=(60, 60, 60), width=1)

    draw.text((14, 12), title, font=font, fill=(235, 235, 235))
    draw.text((14, 34), subtitle, font=font, fill=(200, 200, 200))

    pts = points.reshape(-1)
    keep = (np.abs(pts.real) <= lim) & (np.abs(pts.imag) <= lim)
    pts = pts[keep]
    if pts.size == 0:
        return img

    idx = _nearest_idx(pts, ref)
    cols = _colors(ref.size)
    for p, cidx in zip(pts.tolist(), idx.tolist()):
        x = int(round(cx + float(np.real(p)) * scale))
        y = int(round(cy - float(np.imag(p)) * scale))
        c = cols[int(cidx)]
        draw.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=c, outline=None)

    for r in ref.tolist():
        x = int(round(cx + float(np.real(r)) * scale))
        y = int(round(cy - float(np.imag(r)) * scale))
        draw.ellipse([(x - 4, y - 4), (x + 4, y + 4)], outline=(230, 230, 230), width=1)
    return img


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    ofdm_cfg = OFDMConfig(fft_size=args.fft, cp_len=args.cp, qam_order=args.qam, pilot_spacing=4)
    tx = OFDMTransmitter(ofdm_cfg)
    rx = OFDMReceiver(ofdm_cfg)
    pilots = tx.pilots(args.num_symbols)
    ref = qam_constellation(ofdm_cfg.qam_order)

    diff_ch, diff_dn = try_load_diffusion(args.diffusion_channel_ckpt, args.diffusion_denoise_ckpt, args.diffusion_steps, args.device)

    snrs = np.arange(args.snr_start, args.snr_end + 1e-9, args.snr_step, dtype=np.float64)
    frames = []

    bits_per_symbol = ofdm_cfg.num_data_subcarriers * ofdm_cfg.bits_per_qam_symbol
    needed = args.num_symbols * bits_per_symbol

    for snr_db in snrs.tolist():
        ch_cfg = ChannelConfig(
            fading=args.fading,
            snr_db=float(snr_db),
            doppler_hz=float(args.doppler_hz),
            k_factor=float(args.k_factor),
            rng_seed=int(rng.integers(1e9)),
        )
        ch = WirelessChannel(ch_cfg)
        ofdm_symbol_duration_s = (ofdm_cfg.fft_size + ofdm_cfg.cp_len) / float(ch_cfg.sample_rate)

        clouds_y = []
        clouds_ls = []
        clouds_diff = []
        b_ls = []
        b_diff = []

        for _ in range(args.frames):
            bits = rng.integers(0, 2, size=needed, dtype=np.uint8)
            tx_out = tx.transmit(bits, num_symbols=args.num_symbols, pilot_symbols=pilots)
            ch_out = ch.transmit(
                tx_out["x_cp"],
                ofdm_symbol_duration_s=ofdm_symbol_duration_s,
                fft_size=ofdm_cfg.fft_size,
            )
            y = ch_out["y"]

            out_ls = rx.receive(y, pilot_symbols=pilots, channel_estimator="ls", timing_sync=True)
            b_ls.append(ber(bits, out_ls["bits_hat"]))
            clouds_y.append(out_ls["y_freq"][:, ofdm_cfg.data_indices].reshape(-1))
            clouds_ls.append(out_ls["x_hat_freq"][:, ofdm_cfg.data_indices].reshape(-1))

            if diff_ch is not None or diff_dn is not None:
                def _enhance(**kwargs):
                    if diff_ch is None:
                        return kwargs["h_ls"]
                    return diff_ch(**kwargs)

                def _denoise(**kwargs):
                    if diff_dn is None:
                        return kwargs["x_hat_freq"]
                    return diff_dn(**kwargs)

                out_d = rx.receive(
                    y,
                    pilot_symbols=pilots,
                    channel_estimator="ls",
                    timing_sync=True,
                    diffusion_enhancer=_enhance,
                    denoise_symbols=_denoise,
                )
                b_diff.append(ber(bits, out_d["bits_hat"]))
                clouds_diff.append(out_d["x_hat_freq"][:, ofdm_cfg.data_indices].reshape(-1))

        pts_y = np.concatenate(clouds_y, axis=0)
        pts_ls = np.concatenate(clouds_ls, axis=0)
        ber_ls = float(np.mean(b_ls))

        frames.append(
            render_constellation(
                pts_y,
                ref,
                title=f"SNR={snr_db:.1f} dB | Stage: After FFT (no equalization)",
                subtitle=f"BER (LS after EQ): {ber_ls:.3e}",
            )
        )
        frames.append(
            render_constellation(
                pts_ls,
                ref,
                title=f"SNR={snr_db:.1f} dB | Stage: LS Equalized",
                subtitle=f"BER: {ber_ls:.3e}",
            )
        )

        if clouds_diff:
            pts_d = np.concatenate(clouds_diff, axis=0)
            ber_d = float(np.mean(b_diff))
            frames.append(
                render_constellation(
                    pts_d,
                    ref,
                    title=f"SNR={snr_db:.1f} dB | Stage: Diffusion-Enhanced",
                    subtitle=f"BER: {ber_d:.3e}",
                )
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=650,
        loop=0,
        optimize=True,
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
