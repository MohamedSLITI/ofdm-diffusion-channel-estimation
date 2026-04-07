# OFDM + Diffusion for Channel Estimation and Signal Recovery

This codebase integrates a configurable Orthogonal Frequency-Division Multiplexing (OFDM) physical layer with a **conditional diffusion model** (DDPM/DDIM) for:

- **Channel estimation** (diffusion-enhanced replacement for LS/MMSE baselines)
- **Symbol denoising** prior to QAM demodulation (optional second diffusion model)

The implementation is modular and intentionally written to support extension to more realistic PHY features.

## Features

- End-to-end OFDM link (TX → channel → RX) with configurable FFT size (64/128/256), CP length, and 16/64-QAM.
- Pilot-aided channel estimation baselines: LS (+ interpolation) and LMMSE/MMSE (via frequency correlation).
- Wireless channel models: AWGN, Rayleigh fading, Rician fading with configurable multipath delays/PDP and Doppler.
- Conditional diffusion models (PyTorch) with U-Net + attention:
  - Channel estimator: refines LS into a full-band channel response.
  - Symbol denoiser: cleans equalized symbols prior to demodulation.
- Evaluation utilities:
  - BER/SER across an SNR sweep.
  - Runtime measurements (ms/frame) as a practical complexity proxy.
  - Constellation GIF animation across processing stages and SNRs.

## Architecture

**Signal Path (Baseline)**

1. OFDM TX: bits → QAM → pilot insertion → IFFT → CP insertion
2. Channel: multipath fading (Rayleigh/Rician) + Doppler + AWGN
3. OFDM RX: timing sync (CP correlation) → CP removal → FFT → LS/MMSE channel estimation → equalization → QAM demod

**Diffusion Enhancements**

- Channel estimation diffusion model: learns to map `(Y, H_LS, pilot_mask) → H` via denoising diffusion
- Symbol denoising diffusion model: learns to map `(X_hat, Y, H_est) → X_clean`

## Repository Layout

- `ofdm_diffusion/ofdm.py`: QAM modem, OFDM TX/RX, pilots, LS/MMSE baselines, BER utilities
- `ofdm_diffusion/channel.py`: AWGN + Rayleigh/Rician multipath channel + Doppler (per-OFDM-symbol)
- `ofdm_diffusion/data.py`: synthetic batch generator for training/eval
- `ofdm_diffusion/diffusion/`: PyTorch diffusion implementation (U-Net + attention, DDPM/DDIM)
- `scripts/train_diffusion.py`: training loop (on-the-fly synthetic data)
- `scripts/evaluate.py`: BER vs SNR evaluation and runtime/complexity tracking
- `scripts/visualize_constellation.py`: constellation GIF with processing-stage comparison
- `tests/`: unit tests (diffusion tests are skipped if PyTorch is not installed)

## Installation

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

If you want to install a specific PyTorch build (CPU-only vs CUDA), install PyTorch using the official selector and then install the remaining packages from `requirements.txt`.

Baseline OFDM + channel simulation uses:

- `numpy`
- `scipy` (only required for MMSE estimation)
- `pytest` (for tests)

Diffusion models use:

- `torch`

Visualization uses:

- `Pillow`

## Quick Start

### Run Unit Tests

```bash
python -m pytest -q
```

### Evaluate BER/SER vs SNR (Baselines)

```bash
python scripts/evaluate.py --fading rayleigh --frames 200 --out results.csv
```

This writes:

- `results.csv` (metrics and runtimes per SNR point)
- `results.png` (BER curves if `matplotlib` is available)

### Train Diffusion Channel Estimator (PyTorch Required)

```bash
python scripts/train_diffusion.py --task channel --fft 64 --qam 16 --num-symbols 1 --batch 64 --steps 200000
```

This creates checkpoints in `checkpoints/` like:

- `checkpoints/ddpm_channel_step10000.pt`

### Train Diffusion Symbol Denoiser (Optional Second Model)

```bash
python scripts/train_diffusion.py --task denoise --fft 64 --qam 16 --num-symbols 1 --batch 64 --steps 200000
```

### Evaluate With Diffusion (If PyTorch + Checkpoints Are Available)

```bash
python scripts/evaluate.py --diffusion-channel-ckpt checkpoints/ddpm_channel_step10000.pt --diffusion-steps 50
```

You can also enable the symbol denoiser:

```bash
python scripts/evaluate.py ^
  --diffusion-channel-ckpt checkpoints/ddpm_channel_step10000.pt ^
  --diffusion-denoise-ckpt checkpoints/ddpm_denoise_step10000.pt ^
  --diffusion-steps 50
```

### Constellation GIF

```bash
python scripts/visualize_constellation.py --out constellation.gif --frames 200
```

If diffusion checkpoints are provided, the GIF includes an extra “Diffusion-Enhanced” stage per SNR:

```bash
python scripts/visualize_constellation.py ^
  --diffusion-channel-ckpt checkpoints/ddpm_channel_step10000.pt ^
  --diffusion-denoise-ckpt checkpoints/ddpm_denoise_step10000.pt ^
  --out constellation.gif
```

## Diffusion Model I/O (How Conditioning Works)

Complex-valued tensors are represented as two channels: real and imaginary.

- Channel estimation model:
  - Target: full channel frequency response `H` (2 channels).
  - Conditioning: received grid `Y` (2 channels), LS estimate `H_LS` (2 channels), and `pilot_mask` (1 channel).
- Symbol denoising model:
  - Target: clean transmitted grid `X_clean` (2 channels).
  - Conditioning: equalized grid `X_hat` (2 channels), received grid `Y` (2 channels), and channel estimate `H_est` (2 channels).

At inference time, DDIM sampling is recommended for speed (`--diffusion-steps 20..100`).

## Notes and Defaults

- FFT size configurable (64/128/256).
- CP length defaults to `25%` of FFT size if not provided.
- Pilot pattern: comb pilots every `pilot_spacing` active subcarriers.
- Doppler is modeled as **per-symbol phase evolution per tap** (fast, mobile-scenario benchmark).
