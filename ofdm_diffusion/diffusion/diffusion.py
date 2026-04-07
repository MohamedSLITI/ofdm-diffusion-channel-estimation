from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Minimal conditional diffusion implementation for PHY denoising tasks.

- Forward process q(x_t | x_0) with linear/cosine beta schedules
- Reverse sampling using DDPM or DDIM (for faster inference)
- Training objective: predict noise (eps) or x0 (configurable)
"""


@dataclass(frozen=True)
class DDPMConfig:
    timesteps: int = 1000
    beta_schedule: Literal["linear", "cosine"] = "linear"
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    clip_denoised: bool = True
    prediction: Literal["eps", "x0"] = "eps"


def _make_betas(cfg: DDPMConfig, device: torch.device) -> torch.Tensor:
    t = cfg.timesteps
    if cfg.beta_schedule == "linear":
        return torch.linspace(cfg.beta_start, cfg.beta_end, t, device=device)
    if cfg.beta_schedule == "cosine":
        s = 0.008
        steps = t + 1
        x = torch.linspace(0, t, steps, device=device)
        alphas_cumprod = torch.cos(((x / t) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 1e-8, 0.999)
    raise ValueError(f"Unknown beta_schedule={cfg.beta_schedule}")


class DDPM(nn.Module):
    def __init__(self, model: nn.Module, cfg: DDPMConfig):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.register_buffer("betas", _make_betas(cfg, device=torch.device("cpu")))
        self._recompute_buffers()

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        self._recompute_buffers()
        return out

    def _recompute_buffers(self) -> None:
        device = self.betas.device
        betas = self.betas
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-12)
        self.register_buffer("posterior_variance", posterior_var)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        s1 = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return s1 * x0 + s2 * noise

    def p_losses(
        self,
        x0: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x0.shape[0]
        device = x0.device
        if t is None:
            t = torch.randint(0, self.cfg.timesteps, (b,), device=device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x0)

        xt = self.q_sample(x0=x0, t=t, noise=noise)
        pred = self.model(xt, t, cond=cond)

        if self.cfg.prediction == "eps":
            target = noise
        else:
            target = x0
        return F.mse_loss(pred, target)

    @torch.no_grad()
    def p_sample(self, xt: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        pred = self.model(xt, t, cond=cond)
        if self.cfg.prediction == "x0":
            x0_pred = pred
        else:
            x0_pred = (xt - self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1) * pred) / (
                self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1) + 1e-12
            )

        if self.cfg.clip_denoised:
            x0_pred = torch.clamp(x0_pred, -1.5, 1.5)

        beta_t = self.betas[t].view(-1, 1, 1, 1)
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_bar_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        alpha_bar_prev = self.alphas_cumprod_prev[t].view(-1, 1, 1, 1)

        mean = (
            torch.sqrt(alpha_bar_prev) * beta_t / (1.0 - alpha_bar_t + 1e-12) * x0_pred
            + torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t + 1e-12) * xt
        )
        var = self.posterior_variance[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(xt)
        nonzero = (t != 0).float().view(-1, 1, 1, 1)
        return mean + nonzero * torch.sqrt(var + 1e-12) * noise

    @torch.no_grad()
    def sample(
        self,
        shape: tuple[int, int, int, int],
        cond: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        sampler: Literal["ddpm", "ddim"] = "ddpm",
        eta: float = 0.0,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        b = shape[0]
        xt = torch.randn(shape, device=device)
        steps = self.cfg.timesteps if steps is None else int(steps)

        if sampler == "ddpm":
            for i in reversed(range(steps)):
                t = torch.full((b,), i, device=device, dtype=torch.long)
                xt = self.p_sample(xt=xt, t=t, cond=cond)
            return xt

        if sampler == "ddim":
            ts = torch.linspace(self.cfg.timesteps - 1, 0, steps, device=device).long()
            for idx, t_i in enumerate(ts):
                t = torch.full((b,), int(t_i.item()), device=device, dtype=torch.long)
                pred_eps = self.model(xt, t, cond=cond)
                alpha_bar = self.alphas_cumprod[t].view(-1, 1, 1, 1)
                x0_pred = (xt - torch.sqrt(1.0 - alpha_bar) * pred_eps) / (torch.sqrt(alpha_bar) + 1e-12)
                if self.cfg.clip_denoised:
                    x0_pred = torch.clamp(x0_pred, -1.5, 1.5)

                if idx == len(ts) - 1:
                    xt = x0_pred
                    continue
                t_next = torch.full((b,), int(ts[idx + 1].item()), device=device, dtype=torch.long)
                alpha_bar_next = self.alphas_cumprod[t_next].view(-1, 1, 1, 1)
                sigma = (
                    eta
                    * torch.sqrt((1 - alpha_bar_next) / (1 - alpha_bar))
                    * torch.sqrt(1 - alpha_bar / alpha_bar_next)
                )
                noise = torch.randn_like(xt)
                dir_xt = torch.sqrt(1.0 - alpha_bar_next - sigma**2) * pred_eps
                xt = torch.sqrt(alpha_bar_next) * x0_pred + dir_xt + sigma * noise
            return xt

        raise ValueError(f"Unknown sampler={sampler}")
