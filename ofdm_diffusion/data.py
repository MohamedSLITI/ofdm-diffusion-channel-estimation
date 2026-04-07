from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .channel import ChannelConfig, WirelessChannel
from .ofdm import OFDMConfig, OFDMReceiver, OFDMTransmitter, ofdm_fft, remove_cyclic_prefix


@dataclass(frozen=True)
class BatchConfig:
    num_ofdm_symbols: int = 1
    batch_size: int = 64


def generate_ofdm_batch(
    ofdm_cfg: OFDMConfig,
    channel_cfg: ChannelConfig,
    batch_cfg: BatchConfig,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    rng = np.random.default_rng() if rng is None else rng
    tx = OFDMTransmitter(ofdm_cfg)
    rx = OFDMReceiver(ofdm_cfg)
    ch = WirelessChannel(channel_cfg)

    bits_per_symbol = ofdm_cfg.num_data_subcarriers * ofdm_cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=(batch_cfg.batch_size, batch_cfg.num_ofdm_symbols * bits_per_symbol), dtype=np.uint8)

    x_cp = []
    x_freq = []
    pilot_symbols = tx.pilots(batch_cfg.num_ofdm_symbols)
    for b in range(batch_cfg.batch_size):
        out = tx.transmit(bits[b], num_symbols=batch_cfg.num_ofdm_symbols, pilot_symbols=pilot_symbols)
        x_cp.append(out["x_cp"])
        x_freq.append(out["x_freq"])
    x_cp = np.stack(x_cp, axis=0)
    x_freq = np.stack(x_freq, axis=0)

    ofdm_symbol_duration_s = (ofdm_cfg.fft_size + ofdm_cfg.cp_len) / float(channel_cfg.sample_rate)
    y = []
    h_freq = []
    noise_vars = []
    for b in range(batch_cfg.batch_size):
        chan_out = ch.transmit(
            x_cp[b],
            ofdm_symbol_duration_s=ofdm_symbol_duration_s,
            fft_size=ofdm_cfg.fft_size,
        )
        y.append(chan_out["y"])
        h_freq.append(chan_out["h_freq"])
        noise_vars.append(chan_out["noise_var"])
    y = np.stack(y, axis=0)
    h_freq = np.stack(h_freq, axis=0) if h_freq[0] is not None else None
    noise_var = float(np.mean(noise_vars))

    y_no_cp = remove_cyclic_prefix(y.reshape(-1, y.shape[-1]), ofdm_cfg.cp_len).reshape(
        batch_cfg.batch_size, batch_cfg.num_ofdm_symbols, -1
    )
    y_freq = ofdm_fft(y_no_cp)

    return {
        "bits": bits,
        "x_freq": x_freq,
        "x_cp": x_cp,
        "y": y,
        "y_freq": y_freq,
        "pilot_symbols": pilot_symbols,
        "pilot_indices": ofdm_cfg.pilot_indices,
        "data_indices": ofdm_cfg.data_indices,
        "h_freq": h_freq,
        "noise_var": noise_var,
        "ofdm_cfg": ofdm_cfg,
        "channel_cfg": channel_cfg,
        "batch_cfg": batch_cfg,
        "rx": rx,
    }
