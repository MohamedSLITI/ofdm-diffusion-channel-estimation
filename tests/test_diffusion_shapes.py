import pytest

torch = pytest.importorskip("torch")

from ofdm_diffusion.diffusion.diffusion import DDPM, DDPMConfig
from ofdm_diffusion.diffusion.unet import ConditionalUNet2D, UNetConfig


def test_ddpm_forward_shapes():
    b, s, n = 4, 1, 64
    x_ch = 2
    cond_ch = 5
    unet_cfg = UNetConfig(in_channels=x_ch + cond_ch, out_channels=x_ch, base_channels=32, channel_mults=(1, 2))
    net = ConditionalUNet2D(unet_cfg)
    ddpm = DDPM(net, DDPMConfig(timesteps=50))

    x0 = torch.randn(b, x_ch, s, n)
    cond = torch.randn(b, cond_ch, s, n)
    loss = ddpm.p_losses(x0=x0, cond=cond)
    assert loss.ndim == 0
