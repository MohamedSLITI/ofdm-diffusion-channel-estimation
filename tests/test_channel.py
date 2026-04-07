import numpy as np

from ofdm_diffusion.channel import ChannelConfig, WirelessChannel
from ofdm_diffusion.ofdm import OFDMConfig, OFDMTransmitter


def test_wireless_channel_shapes():
    ofdm_cfg = OFDMConfig(fft_size=64, cp_len=16)
    tx = OFDMTransmitter(ofdm_cfg)
    bits = np.zeros(ofdm_cfg.num_data_subcarriers * ofdm_cfg.bits_per_qam_symbol, dtype=np.uint8)
    pilots = tx.pilots(1)
    out = tx.transmit(bits, num_symbols=1, pilot_symbols=pilots)

    ch_cfg = ChannelConfig(fading="rayleigh", snr_db=20.0, rng_seed=0)
    ch = WirelessChannel(ch_cfg)
    ofdm_symbol_duration_s = (ofdm_cfg.fft_size + ofdm_cfg.cp_len) / float(ch_cfg.sample_rate)
    y = ch.transmit(out["x_cp"], ofdm_symbol_duration_s=ofdm_symbol_duration_s, fft_size=ofdm_cfg.fft_size)

    assert y["y"].shape == out["x_cp"].shape
    assert isinstance(y["noise_var"], float)
    assert y["h_freq"] is not None
    assert y["h_freq"].shape == (1, ofdm_cfg.fft_size)
