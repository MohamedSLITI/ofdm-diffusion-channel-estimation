from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Conditional U-Net backbone with a lightweight attention block.

Inputs are treated as 2D feature maps (OFDM symbols × subcarriers), where complex-valued
signals are represented as 2 channels (real/imag).

The network is used as the denoiser in the diffusion model:

    eps_hat = UNet(x_t, t, cond)
"""


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -torch.log(torch.tensor(float(max_period), device=t.device)) * torch.arange(half, device=t.device) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _num_groups(channels: int, max_groups: int = 8) -> int:
    g = min(int(max_groups), int(channels))
    while g > 1 and channels % g != 0:
        g -= 1
    return g


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_ch: int, dropout: float = 0.0):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_ch, out_ch)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads.")
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x).reshape(b, c, h * w)
        qkv = self.qkv(y)
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w)
        k = k.reshape(b, self.num_heads, head_dim, h * w)
        v = v.reshape(b, self.num_heads, head_dim, h * w)
        scale = head_dim**-0.5
        attn = torch.softmax(torch.einsum("bnhm,bnhk->bnmk", q * scale, k * scale), dim=-1)
        out = torch.einsum("bnmk,bnhk->bnhm", attn, v).reshape(b, c, h * w)
        out = self.proj(out).reshape(b, c, h, w)
        return x + out


@dataclass(frozen=True)
class UNetConfig:
    in_channels: int
    out_channels: int
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    dropout: float = 0.0
    attention_at: tuple[int, ...] = (2,)
    time_embed_dim: int = 256


class ConditionalUNet2D(nn.Module):
    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.cfg = cfg
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_embed_dim, cfg.time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(cfg.time_embed_dim * 4, cfg.time_embed_dim),
        )

        self.in_conv = nn.Conv2d(cfg.in_channels, cfg.base_channels, kernel_size=3, padding=1)

        downs = []
        ch = cfg.base_channels
        for level, mult in enumerate(cfg.channel_mults):
            out_ch = cfg.base_channels * mult
            for _ in range(cfg.num_res_blocks):
                downs.append(ResBlock(ch, out_ch, cfg.time_embed_dim, dropout=cfg.dropout))
                ch = out_ch
                if level in cfg.attention_at:
                    downs.append(AttentionBlock(ch))
            if level != len(cfg.channel_mults) - 1:
                downs.append(nn.Conv2d(ch, ch, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1)))
        self.down = nn.ModuleList(downs)

        self.mid = nn.ModuleList(
            [
                ResBlock(ch, ch, cfg.time_embed_dim, dropout=cfg.dropout),
                AttentionBlock(ch),
                ResBlock(ch, ch, cfg.time_embed_dim, dropout=cfg.dropout),
            ]
        )

        ups = []
        for level, mult in reversed(list(enumerate(cfg.channel_mults))):
            out_ch = cfg.base_channels * mult
            for _ in range(cfg.num_res_blocks):
                ups.append(ResBlock(ch + out_ch, out_ch, cfg.time_embed_dim, dropout=cfg.dropout))
                ch = out_ch
                if level in cfg.attention_at:
                    ups.append(AttentionBlock(ch))
            if level != 0:
                ups.append(nn.ConvTranspose2d(ch, ch, kernel_size=(3, 4), stride=(1, 2), padding=(1, 1)))
        self.up = nn.ModuleList(ups)

        self.out_norm = nn.GroupNorm(_num_groups(ch), ch)
        self.out_conv = nn.Conv2d(ch, cfg.out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        if cond is not None:
            x = torch.cat([x, cond], dim=1)
        t_emb = timestep_embedding(t, self.cfg.time_embed_dim)
        t_emb = self.time_mlp(t_emb)

        h = self.in_conv(x)
        hs = []
        for layer in self.down:
            if isinstance(layer, ResBlock):
                h = layer(h, t_emb)
                hs.append(h)
            elif isinstance(layer, AttentionBlock):
                h = layer(h)
            else:
                h = layer(h)

        for layer in self.mid:
            if isinstance(layer, ResBlock):
                h = layer(h, t_emb)
            else:
                h = layer(h)

        for layer in self.up:
            if isinstance(layer, ResBlock):
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = layer(h, t_emb)
            elif isinstance(layer, AttentionBlock):
                h = layer(h)
            else:
                h = layer(h)

        return self.out_conv(F.silu(self.out_norm(h)))
