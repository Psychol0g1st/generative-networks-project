"""DDPM utilities (course VI style + clipped-x0 sampling)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class DDPM:
    def __init__(self, B: torch.Tensor, device: torch.device):
        self.B = B.to(device)
        self.T = len(B)
        self.device = device

        self.a = 1.0 - self.B
        self.a_bar = torch.cumprod(self.a, dim=0)
        self.sqrt_a_bar = torch.sqrt(self.a_bar)
        self.sqrt_one_minus_a_bar = torch.sqrt(1 - self.a_bar)

        self.sqrt_a_inv = torch.sqrt(1 / self.a)
        self.pred_noise_coeff = (1 - self.a) / torch.sqrt(1 - self.a_bar)

        # Posterior variance β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        a_bar_prev = torch.cat([torch.ones(1, device=device), self.a_bar[:-1]])
        self.posterior_var = self.B * (1.0 - a_bar_prev) / (1.0 - self.a_bar).clamp(min=1e-20)
        self.posterior_var[0] = self.B[0]
        self.a_bar_prev = a_bar_prev

    def q(self, x_0: torch.Tensor, t: torch.Tensor):
        t = t.int()
        noise = torch.randn_like(x_0)
        sqrt_a_bar_t = self.sqrt_a_bar[t, None, None, None]
        sqrt_one_minus_a_bar_t = self.sqrt_one_minus_a_bar[t, None, None, None]
        x_t = sqrt_a_bar_t * x_0 + sqrt_one_minus_a_bar_t * noise
        return x_t, noise

    def get_loss(self, model, x_0: torch.Tensor, t: torch.Tensor, *model_args):
        x_noisy, noise = self.q(x_0, t)
        noise_pred = model(x_noisy, t, *model_args)
        return F.mse_loss(noise, noise_pred)

    @staticmethod
    def _bcast(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        while v.ndim < like.ndim:
            v = v.unsqueeze(-1)
        return v

    @torch.no_grad()
    def reverse_q(self, x_t: torch.Tensor, t: torch.Tensor, e_t: torch.Tensor, clip_x0: bool = True):
        """
        One reverse step. With clip_x0=True (default) use the clipped-x0
        posterior mean — prevents neon/magenta blow-ups from bad ε predictions.
        """
        t = t.int()
        ab = self._bcast(self.a_bar[t], x_t)
        x0 = (x_t - torch.sqrt(1.0 - ab) * e_t) / torch.sqrt(ab.clamp(min=1e-8))
        if clip_x0:
            x0 = x0.clamp(-1, 1)

        t0 = int(t.reshape(-1)[0].item())
        if t0 == 0:
            return x0

        ab_prev = self._bcast(self.a_bar_prev[t], x_t)
        beta = self._bcast(self.B[t], x_t)
        a_t = self._bcast(self.a[t], x_t)
        # μ̃_t(x_t, x0) from DDPM paper
        coef_x0 = torch.sqrt(ab_prev) * beta / (1.0 - ab).clamp(min=1e-8)
        coef_xt = torch.sqrt(a_t) * (1.0 - ab_prev) / (1.0 - ab).clamp(min=1e-8)
        mu = coef_x0 * x0 + coef_xt * x_t

        var = self._bcast(self.posterior_var[t], x_t)
        return mu + torch.sqrt(var.clamp(min=1e-20)) * torch.randn_like(x_t)


def make_beta_schedule(T: int, beta_min: float = 1e-4, beta_max: float = 0.02) -> torch.Tensor:
    """Linear beta schedule (course VI defaults: 1e-4 → 0.02)."""
    return torch.linspace(beta_min, beta_max, T)
