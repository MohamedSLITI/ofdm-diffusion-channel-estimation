from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .diffusion import DDPM, DDPMConfig
from .unet import ConditionalUNet2D, UNetConfig


def _to_2ch(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.complex128)
    return np.stack([x.real, x.imag], axis=1).astype(np.float32)


def _pilot_mask(cfg, batch: int, num_symbols: int) -> np.ndarray:
    mask = np.zeros((batch, 1, num_symbols, cfg.fft_size), dtype=np.float32)
    mask[:, 0, :, cfg.pilot_indices] = 1.0
    return mask


@dataclass(frozen=True)
class DiffusionRuntimeConfig:
    device: str = "cpu"
    sampler: str = "ddim"
    steps: int = 50
    eta: float = 0.0


class DiffusionChannelEstimator:
    def __init__(
        self,
        checkpoint_path: str,
        ddpm_cfg: DDPMConfig,
        unet_cfg: UNetConfig,
        runtime: DiffusionRuntimeConfig = DiffusionRuntimeConfig(),
    ):
        self.runtime = runtime
        self.device = torch.device(runtime.device)
        self.ddpm_cfg = ddpm_cfg
        self.unet_cfg = unet_cfg
        self.net = ConditionalUNet2D(unet_cfg).to(self.device)
        self.ddpm = DDPM(self.net, ddpm_cfg).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.ddpm.load_state_dict(ckpt["ddpm"])
        self.ddpm.eval()

    @torch.no_grad()
    def __call__(self, *, y_freq: np.ndarray, h_ls: np.ndarray, pilot_symbols: np.ndarray, cfg) -> np.ndarray:
        y_freq = np.asarray(y_freq, dtype=np.complex128)
        h_ls = np.asarray(h_ls, dtype=np.complex128)
        if y_freq.ndim == 1:
            y_freq = y_freq.reshape(1, -1)
        if h_ls.ndim == 1:
            h_ls = h_ls.reshape(1, -1)
        batch = y_freq.shape[0]
        num_symbols = 1
        if y_freq.ndim == 2:
            y = y_freq[:, None, :]
            h = h_ls[:, None, :]
        else:
            num_symbols = y_freq.shape[1]
            y = y_freq
            h = h_ls

        cond = np.concatenate(
            [
                _to_2ch(y),
                _to_2ch(h),
                _pilot_mask(cfg, batch=batch, num_symbols=num_symbols),
            ],
            axis=1,
        )
        cond_t = torch.from_numpy(cond).to(self.device)
        x = self.ddpm.sample(
            shape=(batch, 2, num_symbols, cfg.fft_size),
            cond=cond_t,
            steps=self.runtime.steps,
            sampler=self.runtime.sampler,
            eta=self.runtime.eta,
        )
        x = x.detach().cpu().numpy()
        h_hat = x[:, 0] + 1j * x[:, 1]
        if h_hat.shape[1] == 1:
            h_hat = h_hat[:, 0]
        return h_hat.astype(np.complex128)


class DiffusionSymbolDenoiser:
    def __init__(
        self,
        checkpoint_path: str,
        ddpm_cfg: DDPMConfig,
        unet_cfg: UNetConfig,
        runtime: DiffusionRuntimeConfig = DiffusionRuntimeConfig(),
    ):
        self.runtime = runtime
        self.device = torch.device(runtime.device)
        self.ddpm_cfg = ddpm_cfg
        self.unet_cfg = unet_cfg
        self.net = ConditionalUNet2D(unet_cfg).to(self.device)
        self.ddpm = DDPM(self.net, ddpm_cfg).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.ddpm.load_state_dict(ckpt["ddpm"])
        self.ddpm.eval()

    @torch.no_grad()
    def __call__(self, *, x_hat_freq: np.ndarray, y_freq: np.ndarray, h_est: np.ndarray, cfg) -> np.ndarray:
        x_hat_freq = np.asarray(x_hat_freq, dtype=np.complex128)
        y_freq = np.asarray(y_freq, dtype=np.complex128)
        h_est = np.asarray(h_est, dtype=np.complex128)
        if x_hat_freq.ndim == 1:
            x_hat_freq = x_hat_freq.reshape(1, -1)
            y_freq = y_freq.reshape(1, -1)
            h_est = h_est.reshape(1, -1)
        batch = x_hat_freq.shape[0]
        num_symbols = 1
        xh = x_hat_freq[:, None, :]
        y = y_freq[:, None, :]
        h = h_est[:, None, :]
        cond = np.concatenate([_to_2ch(xh), _to_2ch(y), _to_2ch(h)], axis=1)
        cond_t = torch.from_numpy(cond).to(self.device)
        x = self.ddpm.sample(
            shape=(batch, 2, num_symbols, cfg.fft_size),
            cond=cond_t,
            steps=self.runtime.steps,
            sampler=self.runtime.sampler,
            eta=self.runtime.eta,
        )
        x = x.detach().cpu().numpy()
        out = x[:, 0] + 1j * x[:, 1]
        return out[:, 0].astype(np.complex128)
