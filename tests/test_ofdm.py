import numpy as np

from ofdm_diffusion.ofdm import OFDMConfig, OFDMReceiver, OFDMTransmitter, ber, qam_demod, qam_mod


def test_qam_roundtrip_16qam():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=4000, dtype=np.uint8)
    syms = qam_mod(bits, 16)
    bits_hat = qam_demod(syms, 16)
    assert bits_hat.shape == bits.shape
    assert ber(bits, bits_hat) == 0.0


def test_ofdm_tx_rx_awgn_high_snr():
    rng = np.random.default_rng(0)
    cfg = OFDMConfig(fft_size=64, qam_order=16, pilot_spacing=4, cp_len=16)
    tx = OFDMTransmitter(cfg)
    rx = OFDMReceiver(cfg)

    num_symbols = 2
    bits_per_symbol = cfg.num_data_subcarriers * cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=num_symbols * bits_per_symbol, dtype=np.uint8)
    pilots = tx.pilots(num_symbols)
    out = tx.transmit(bits, num_symbols=num_symbols, pilot_symbols=pilots)

    x = out["x_cp"]
    power = float(np.mean(np.abs(x) ** 2))
    snr_db = 50.0
    snr_lin = 10 ** (snr_db / 10.0)
    noise_var = power / snr_lin
    noise = (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) * np.sqrt(noise_var / 2.0)
    y = x + noise

    rx_out = rx.receive(y, pilot_symbols=pilots, channel_estimator="ls", timing_sync=False)
    assert ber(bits, rx_out["bits_hat"]) < 0.01
