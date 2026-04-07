from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import numpy as np

"""
OFDM PHY building blocks:

- Gray-mapped 16-QAM / 64-QAM modem (hard decision)
- Pilot insertion (comb pattern) and CP insertion/removal
- IFFT/FFT processing
- Baseline channel estimators: LS (pilot-aided interpolation) and LMMSE (frequency-domain covariance)
- Simple CP-based timing sync (correlation metric)

Diffusion-based enhancements are integrated at the receiver via callables:

- diffusion_enhancer: replaces the baseline channel estimate
- denoise_symbols: denoises equalized symbols prior to demodulation
"""


def _bits_to_integers(bits: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if bits.size % bits_per_symbol != 0:
        raise ValueError(
            f"bits length ({bits.size}) must be divisible by bits_per_symbol ({bits_per_symbol})"
        )
    groups = bits.reshape(-1, bits_per_symbol)
    weights = (1 << np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint32)).reshape(1, -1)
    return (groups * weights).sum(axis=1).astype(np.uint32)


def _integers_to_bits(values: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.uint32).reshape(-1, 1)
    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint32).reshape(1, -1)
    return ((values >> shifts) & 1).astype(np.uint8).reshape(-1)


def qam_constellation(m: int) -> np.ndarray:
    if m not in (16, 64):
        raise ValueError("Only 16-QAM and 64-QAM are supported (m in {16, 64}).")
    k = int(np.log2(m))
    side = int(np.sqrt(m))
    if side * side != m:
        raise ValueError("m must be a square QAM order.")

    levels = np.arange(-(side - 1), side, 2, dtype=np.float64)
    xv, yv = np.meshgrid(levels, levels[::-1])
    points = xv.reshape(-1) + 1j * yv.reshape(-1)

    avg_power = np.mean(np.abs(points) ** 2)
    points = points / np.sqrt(avg_power)

    if m == 16:
        gray_2 = np.array([0, 1, 3, 2], dtype=np.uint8)
        idx = np.zeros(16, dtype=np.uint8)
        n = 0
        for i in range(4):
            for q in range(4):
                idx[n] = (gray_2[i] << 2) | gray_2[q]
                n += 1
        points = points[np.argsort(idx)]
    else:
        gray_3 = np.array([0, 1, 3, 2, 6, 7, 5, 4], dtype=np.uint8)
        idx = np.zeros(64, dtype=np.uint8)
        n = 0
        for i in range(8):
            for q in range(8):
                idx[n] = (gray_3[i] << 3) | gray_3[q]
                n += 1
        points = points[np.argsort(idx)]
    return points.astype(np.complex128)


def qam_mod(bits: np.ndarray, m: int) -> np.ndarray:
    k = int(np.log2(m))
    integers = _bits_to_integers(bits, k)
    const = qam_constellation(m)
    return const[integers]


def qam_demod(symbols: np.ndarray, m: int, decision: Literal["hard", "soft"] = "hard") -> np.ndarray:
    if decision != "hard":
        raise NotImplementedError("Only hard-decision demodulation is implemented.")
    symbols = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    const = qam_constellation(m).reshape(1, -1)
    d2 = np.abs(symbols.reshape(-1, 1) - const) ** 2
    idx = np.argmin(d2, axis=1).astype(np.uint32)
    k = int(np.log2(m))
    return _integers_to_bits(idx, k)


def qam_hard_indices(symbols: np.ndarray, m: int) -> np.ndarray:
    symbols = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    const = qam_constellation(m).reshape(1, -1)
    d2 = np.abs(symbols.reshape(-1, 1) - const) ** 2
    return np.argmin(d2, axis=1).astype(np.int64)


@dataclass(frozen=True)
class OFDMConfig:
    """OFDM system configuration (FFT size, CP, pilots, QAM order, and active subcarriers)."""

    fft_size: int = 64
    cp_len: Optional[int] = None
    qam_order: int = 16
    pilot_spacing: int = 4
    guard_bins: int = 0
    exclude_dc: bool = True
    pilot_value: complex = 1 + 0j

    def __post_init__(self) -> None:
        if self.fft_size <= 0 or (self.fft_size & (self.fft_size - 1)) != 0:
            raise ValueError("fft_size must be a power of 2.")
        cp_len = self.cp_len if self.cp_len is not None else int(round(0.25 * self.fft_size))
        object.__setattr__(self, "cp_len", int(cp_len))
        if self.cp_len < 0 or self.cp_len >= self.fft_size:
            raise ValueError("cp_len must satisfy 0 <= cp_len < fft_size.")
        if self.qam_order not in (16, 64):
            raise ValueError("Only 16-QAM and 64-QAM are supported.")
        if self.pilot_spacing <= 0:
            raise ValueError("pilot_spacing must be positive.")
        if self.guard_bins < 0 or self.guard_bins * 2 >= self.fft_size:
            raise ValueError("guard_bins must satisfy 0 <= guard_bins < fft_size/2.")

    @property
    def active_subcarriers(self) -> np.ndarray:
        n = self.fft_size
        idx = np.arange(self.guard_bins, n - self.guard_bins, dtype=np.int64)
        if self.exclude_dc:
            dc = 0
            idx = idx[idx != dc]
        return idx

    @property
    def pilot_indices(self) -> np.ndarray:
        act = self.active_subcarriers
        return act[:: self.pilot_spacing]

    @property
    def data_indices(self) -> np.ndarray:
        act = self.active_subcarriers
        pilots = set(self.pilot_indices.tolist())
        return np.array([i for i in act.tolist() if i not in pilots], dtype=np.int64)

    @property
    def bits_per_qam_symbol(self) -> int:
        return int(np.log2(self.qam_order))

    @property
    def num_data_subcarriers(self) -> int:
        return int(self.data_indices.size)

    @property
    def num_pilot_subcarriers(self) -> int:
        return int(self.pilot_indices.size)


def insert_cyclic_prefix(x_time: np.ndarray, cp_len: int) -> np.ndarray:
    x_time = np.asarray(x_time, dtype=np.complex128)
    if x_time.ndim == 1:
        x_time = x_time.reshape(1, -1)
    if cp_len == 0:
        return x_time
    cp = x_time[:, -cp_len:]
    return np.concatenate([cp, x_time], axis=1)


def remove_cyclic_prefix(rx_time: np.ndarray, cp_len: int) -> np.ndarray:
    rx_time = np.asarray(rx_time, dtype=np.complex128)
    if rx_time.ndim == 1:
        rx_time = rx_time.reshape(1, -1)
    if cp_len == 0:
        return rx_time
    return rx_time[:, cp_len:]


def ofdm_ifft(x_freq: np.ndarray) -> np.ndarray:
    return np.fft.ifft(x_freq, axis=-1)


def ofdm_fft(x_time: np.ndarray) -> np.ndarray:
    return np.fft.fft(x_time, axis=-1)


def cp_correlation_timing_sync(rx: np.ndarray, fft_size: int, cp_len: int, search: int = 64) -> int:
    rx = np.asarray(rx, dtype=np.complex128).reshape(-1)
    if cp_len == 0:
        return 0
    win = min(search, max(0, rx.size - (fft_size + cp_len) - 1))
    if win <= 0:
        return 0
    scores = np.zeros(win, dtype=np.float64)
    for d in range(win):
        a = rx[d : d + cp_len]
        b = rx[d + fft_size : d + fft_size + cp_len]
        scores[d] = np.abs(np.vdot(a, b))
    return int(np.argmax(scores))


class OFDMTransmitter:
    """OFDM transmitter producing time-domain samples with cyclic prefix."""

    def __init__(self, cfg: OFDMConfig):
        self.cfg = cfg

    def pilots(self, num_symbols: int) -> np.ndarray:
        p = np.full((num_symbols, self.cfg.num_pilot_subcarriers), self.cfg.pilot_value, np.complex128)
        return p

    def map_to_subcarriers(
        self,
        data_symbols: np.ndarray,
        num_symbols: int,
        pilot_symbols: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        data_symbols = np.asarray(data_symbols, dtype=np.complex128).reshape(num_symbols, -1)
        if data_symbols.shape[1] != self.cfg.num_data_subcarriers:
            raise ValueError(
                f"data_symbols must have {self.cfg.num_data_subcarriers} symbols per OFDM symbol."
            )
        if pilot_symbols is None:
            pilot_symbols = self.pilots(num_symbols)
        pilot_symbols = np.asarray(pilot_symbols, dtype=np.complex128).reshape(num_symbols, -1)
        if pilot_symbols.shape[1] != self.cfg.num_pilot_subcarriers:
            raise ValueError(
                f"pilot_symbols must have {self.cfg.num_pilot_subcarriers} pilots per OFDM symbol."
            )

        x_freq = np.zeros((num_symbols, self.cfg.fft_size), dtype=np.complex128)
        x_freq[:, self.cfg.data_indices] = data_symbols
        x_freq[:, self.cfg.pilot_indices] = pilot_symbols
        return x_freq

    def transmit(
        self,
        bits: np.ndarray,
        num_symbols: int,
        pilot_symbols: Optional[np.ndarray] = None,
    ) -> dict:
        bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
        bits_per_ofdm_symbol = self.cfg.num_data_subcarriers * self.cfg.bits_per_qam_symbol
        needed = num_symbols * bits_per_ofdm_symbol
        if bits.size != needed:
            raise ValueError(f"bits must have length {needed} for num_symbols={num_symbols}.")

        qam_syms = qam_mod(bits, self.cfg.qam_order).reshape(num_symbols, self.cfg.num_data_subcarriers)
        x_freq = self.map_to_subcarriers(qam_syms, num_symbols=num_symbols, pilot_symbols=pilot_symbols)
        x_time = ofdm_ifft(x_freq)
        x_cp = insert_cyclic_prefix(x_time, self.cfg.cp_len)
        return {
            "bits": bits,
            "qam_symbols": qam_syms,
            "x_freq": x_freq,
            "x_time": x_time,
            "x_cp": x_cp,
            "pilot_symbols": self.pilots(num_symbols) if pilot_symbols is None else pilot_symbols,
            "pilot_indices": self.cfg.pilot_indices,
            "data_indices": self.cfg.data_indices,
        }


def ls_channel_estimate(
    y_freq: np.ndarray, pilot_symbols: np.ndarray, pilot_indices: np.ndarray, fft_size: int
) -> np.ndarray:
    y_freq = np.asarray(y_freq, dtype=np.complex128)
    pilot_symbols = np.asarray(pilot_symbols, dtype=np.complex128)
    if y_freq.ndim == 1:
        y_freq = y_freq.reshape(1, -1)
    if pilot_symbols.ndim == 1:
        pilot_symbols = pilot_symbols.reshape(1, -1)
    h_p = y_freq[:, pilot_indices] / (pilot_symbols + 1e-12)

    h_est = np.zeros((y_freq.shape[0], fft_size), dtype=np.complex128)
    x = pilot_indices.astype(np.float64)
    grid = np.arange(fft_size, dtype=np.float64)
    for i in range(y_freq.shape[0]):
        h_est[i].real = np.interp(grid, x, h_p[i].real)
        h_est[i].imag = np.interp(grid, x, h_p[i].imag)
    return h_est


def lmmse_channel_estimate_from_ls(
    h_ls: np.ndarray,
    pilot_indices: np.ndarray,
    noise_var: float,
    pdp: Optional[np.ndarray] = None,
) -> np.ndarray:
    try:
        from scipy.linalg import toeplitz  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError("scipy is required for MMSE channel estimation.") from e

    h_ls = np.asarray(h_ls, dtype=np.complex128)
    if h_ls.ndim == 1:
        h_ls = h_ls.reshape(1, -1)

    n = h_ls.shape[1]
    if pdp is None:
        pdp = np.exp(-np.arange(16, dtype=np.float64) / 4.0)
    pdp = np.asarray(pdp, dtype=np.float64).reshape(-1)
    pdp = pdp / (pdp.sum() + 1e-12)

    k = np.arange(n, dtype=np.float64)
    corr = np.zeros(n, dtype=np.complex128)
    for l, p in enumerate(pdp):
        corr += p * np.exp(-1j * 2.0 * np.pi * k * l / n)
    corr = corr / (corr[0].real + 1e-12)
    r = toeplitz(corr)

    pidx = pilot_indices.astype(np.int64)
    r_pp = r[np.ix_(pidx, pidx)]
    r_hp = r[:, pidx]

    a = r_pp + noise_var * np.eye(pidx.size, dtype=np.complex128)
    a_inv = np.linalg.inv(a)

    out = np.zeros_like(h_ls)
    for i in range(h_ls.shape[0]):
        h_p = h_ls[i, pidx]
        out[i] = r_hp @ (a_inv @ h_p)
    return out


class OFDMReceiver:
    """OFDM receiver with optional timing sync and pluggable diffusion-based enhancements."""

    def __init__(self, cfg: OFDMConfig):
        self.cfg = cfg

    def synchronize(self, rx: np.ndarray, search: int = 64) -> int:
        return cp_correlation_timing_sync(rx, self.cfg.fft_size, self.cfg.cp_len, search=search)

    def receive(
        self,
        rx: np.ndarray,
        pilot_symbols: np.ndarray,
        channel_estimator: Literal["ls", "mmse"] = "ls",
        timing_sync: bool = True,
        noise_var: Optional[float] = None,
        pdp: Optional[np.ndarray] = None,
        diffusion_enhancer: Optional[callable] = None,
        denoise_symbols: Optional[callable] = None,
    ) -> dict:
        rx = np.asarray(rx, dtype=np.complex128)
        if rx.ndim == 1:
            rx = rx.reshape(1, -1)

        num_symbols = rx.shape[0]
        offset = 0
        if timing_sync:
            offset = self.synchronize(rx.reshape(-1), search=64)
            rx = rx.reshape(-1)[offset : offset + num_symbols * (self.cfg.fft_size + self.cfg.cp_len)]
            rx = rx.reshape(num_symbols, -1)

        y_no_cp = remove_cyclic_prefix(rx, self.cfg.cp_len)
        y_freq = ofdm_fft(y_no_cp)

        h_ls = ls_channel_estimate(
            y_freq=y_freq,
            pilot_symbols=pilot_symbols,
            pilot_indices=self.cfg.pilot_indices,
            fft_size=self.cfg.fft_size,
        )
        h_est = h_ls
        if channel_estimator == "mmse":
            if noise_var is None:
                raise ValueError("noise_var is required for MMSE channel estimation.")
            h_est = lmmse_channel_estimate_from_ls(
                h_ls=h_ls, pilot_indices=self.cfg.pilot_indices, noise_var=float(noise_var), pdp=pdp
            )

        if diffusion_enhancer is not None:
            h_est = diffusion_enhancer(y_freq=y_freq, h_ls=h_ls, pilot_symbols=pilot_symbols, cfg=self.cfg)

        h_est = np.where(np.abs(h_est) < 1e-12, 1e-12 + 0j, h_est)
        x_hat_freq = y_freq / h_est

        if denoise_symbols is not None:
            x_hat_freq = denoise_symbols(x_hat_freq=x_hat_freq, y_freq=y_freq, h_est=h_est, cfg=self.cfg)

        data_syms_hat = x_hat_freq[:, self.cfg.data_indices].reshape(-1)
        bits_hat = qam_demod(data_syms_hat, self.cfg.qam_order, decision="hard")
        return {
            "timing_offset": offset,
            "y_freq": y_freq,
            "h_ls": h_ls,
            "h_est": h_est,
            "x_hat_freq": x_hat_freq,
            "data_syms_hat": data_syms_hat,
            "bits_hat": bits_hat,
        }


def ber(true_bits: np.ndarray, pred_bits: np.ndarray) -> float:
    true_bits = np.asarray(true_bits, dtype=np.uint8).reshape(-1)
    pred_bits = np.asarray(pred_bits, dtype=np.uint8).reshape(-1)
    if true_bits.size != pred_bits.size:
        raise ValueError("true_bits and pred_bits must have the same length.")
    return float(np.mean(true_bits != pred_bits))


def ser(true_syms: np.ndarray, pred_syms: np.ndarray) -> float:
    true_syms = np.asarray(true_syms, dtype=np.complex128).reshape(-1)
    pred_syms = np.asarray(pred_syms, dtype=np.complex128).reshape(-1)
    if true_syms.size != pred_syms.size:
        raise ValueError("true_syms and pred_syms must have the same length.")
    return float(np.mean(true_syms != pred_syms))
