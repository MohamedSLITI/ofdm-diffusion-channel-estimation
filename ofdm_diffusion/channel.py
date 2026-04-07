from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

"""
Wireless channel models used for OFDM simulation:

- AWGN-only
- Rayleigh multipath fading (complex Gaussian taps)
- Rician multipath fading (LOS + NLOS with configurable K-factor)

Features:

- Configurable multipath delays and power delay profile (PDP)
- Per-OFDM-symbol Doppler approximation via tap phase evolution
- SNR-controlled AWGN injection (0–30 dB benchmark range)
"""


@dataclass(frozen=True)
class ChannelConfig:
    fading: Literal["awgn", "rayleigh", "rician"] = "rayleigh"
    snr_db: float = 20.0
    delay_samples: Optional[np.ndarray] = None
    pdp: Optional[np.ndarray] = None
    k_factor: float = 3.0
    doppler_hz: float = 0.0
    sample_rate: float = 15_360_000.0
    rng_seed: int = 0

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.snr_db) <= 30.0):
            raise ValueError("snr_db must be within 0-30 dB for this benchmark.")
        if self.delay_samples is None:
            object.__setattr__(self, "delay_samples", np.array([0, 1, 2, 3], dtype=np.int64))
        if self.pdp is None:
            object.__setattr__(self, "pdp", np.array([0.55, 0.25, 0.12, 0.08], dtype=np.float64))
        delay = np.asarray(self.delay_samples, dtype=np.int64).reshape(-1)
        pdp = np.asarray(self.pdp, dtype=np.float64).reshape(-1)
        if delay.size != pdp.size:
            raise ValueError("delay_samples and pdp must have the same length.")
        if np.any(delay < 0):
            raise ValueError("delay_samples must be non-negative.")
        if np.any(pdp < 0):
            raise ValueError("pdp must be non-negative.")
        s = float(pdp.sum())
        if s <= 0:
            raise ValueError("pdp must sum to a positive value.")
        object.__setattr__(self, "pdp", pdp / s)
        if float(self.sample_rate) <= 0:
            raise ValueError("sample_rate must be positive.")
        if float(self.k_factor) < 0:
            raise ValueError("k_factor must be non-negative.")


def _complex_normal(rng: np.random.Generator, shape, scale: float = 1.0) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * (scale / np.sqrt(2.0))


def awgn(x: np.ndarray, snr_db: float, rng: Optional[np.random.Generator] = None) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.complex128)
    power = float(np.mean(np.abs(x) ** 2))
    snr_lin = 10 ** (float(snr_db) / 10.0)
    noise_var = power / (snr_lin + 1e-12)
    rng = np.random.default_rng() if rng is None else rng
    noise = _complex_normal(rng, x.shape, scale=np.sqrt(noise_var))
    return x + noise, float(noise_var)


def generate_multipath_taps(
    rng: np.random.Generator,
    pdp: np.ndarray,
    fading: Literal["rayleigh", "rician"],
    k_factor: float,
) -> np.ndarray:
    pdp = np.asarray(pdp, dtype=np.float64).reshape(-1)
    if fading == "rayleigh":
        taps = _complex_normal(rng, pdp.shape, scale=1.0) * np.sqrt(pdp)
        return taps.astype(np.complex128)

    nlos = _complex_normal(rng, pdp.shape, scale=1.0) * np.sqrt(pdp)
    los = np.sqrt(pdp) * np.exp(1j * 2.0 * np.pi * rng.random(size=pdp.shape))
    k = float(k_factor)
    taps = np.sqrt(k / (k + 1.0)) * los + np.sqrt(1.0 / (k + 1.0)) * nlos
    return taps.astype(np.complex128)


def apply_multipath_time_domain(
    x: np.ndarray, taps: np.ndarray, delays: np.ndarray
) -> np.ndarray:
    x = np.asarray(x, dtype=np.complex128)
    taps = np.asarray(taps, dtype=np.complex128).reshape(-1)
    delays = np.asarray(delays, dtype=np.int64).reshape(-1)
    if taps.size != delays.size:
        raise ValueError("taps and delays must have the same length.")
    if x.ndim == 1:
        x = x.reshape(1, -1)

    num_symbols, n = x.shape
    max_d = int(delays.max(initial=0))
    out = np.zeros((num_symbols, n + max_d), dtype=np.complex128)
    for l, d in enumerate(delays.tolist()):
        out[:, d : d + n] += taps[l] * x
    return out


def apply_doppler_per_symbol(
    taps: np.ndarray,
    doppler_hz: float,
    ofdm_symbol_duration_s: float,
    rng: np.random.Generator,
    num_symbols: int,
) -> np.ndarray:
    taps = np.asarray(taps, dtype=np.complex128).reshape(-1)
    if doppler_hz <= 0.0 or num_symbols <= 1:
        return np.tile(taps.reshape(1, -1), (num_symbols, 1))

    theta = 2.0 * np.pi * rng.random(size=taps.shape)
    fd = float(doppler_hz)
    n = np.arange(num_symbols, dtype=np.float64).reshape(-1, 1)
    phase = np.exp(1j * (2.0 * np.pi * fd * ofdm_symbol_duration_s * n) * np.cos(theta).reshape(1, -1))
    return (phase * taps.reshape(1, -1)).astype(np.complex128)


def freq_response_from_taps(taps: np.ndarray, delays: np.ndarray, fft_size: int) -> np.ndarray:
    taps = np.asarray(taps, dtype=np.complex128)
    delays = np.asarray(delays, dtype=np.int64).reshape(-1)
    if taps.ndim == 1:
        taps = taps.reshape(1, -1)
    if taps.shape[1] != delays.size:
        raise ValueError("taps must have shape (num_symbols, num_paths) matching delays.")
    k = np.arange(fft_size, dtype=np.float64).reshape(1, -1)
    exp = np.exp(-1j * 2.0 * np.pi * k * delays.reshape(-1, 1) / float(fft_size))
    return (taps @ exp).astype(np.complex128)


class WirelessChannel:
    def __init__(self, cfg: ChannelConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(int(cfg.rng_seed))

    def transmit(
        self,
        x_cp: np.ndarray,
        ofdm_symbol_duration_s: float,
        fft_size: int,
    ) -> dict:
        x_cp = np.asarray(x_cp, dtype=np.complex128)
        if x_cp.ndim == 1:
            x_cp = x_cp.reshape(1, -1)
        num_symbols = x_cp.shape[0]

        if self.cfg.fading == "awgn":
            y, noise_var = awgn(x_cp, self.cfg.snr_db, rng=self.rng)
            return {
                "y": y,
                "noise_var": noise_var,
                "taps_per_symbol": None,
                "delays": None,
                "h_freq": None,
            }

        base_taps = generate_multipath_taps(
            rng=self.rng,
            pdp=self.cfg.pdp,
            fading=self.cfg.fading,
            k_factor=self.cfg.k_factor,
        )
        taps_ps = apply_doppler_per_symbol(
            taps=base_taps,
            doppler_hz=self.cfg.doppler_hz,
            ofdm_symbol_duration_s=ofdm_symbol_duration_s,
            rng=self.rng,
            num_symbols=num_symbols,
        )

        delays = np.asarray(self.cfg.delay_samples, dtype=np.int64)
        h_freq = freq_response_from_taps(taps_ps, delays, fft_size=int(fft_size))
        y_mp = []
        for s in range(num_symbols):
            y_s = apply_multipath_time_domain(x_cp[s], taps_ps[s], delays).reshape(-1)
            y_mp.append(y_s)
        y_mp = np.stack(y_mp, axis=0)

        y_mp = y_mp[:, : x_cp.shape[1]]
        y, noise_var = awgn(y_mp, self.cfg.snr_db, rng=self.rng)
        return {
            "y": y,
            "noise_var": noise_var,
            "taps_per_symbol": taps_ps,
            "delays": delays,
            "h_freq": h_freq,
        }
