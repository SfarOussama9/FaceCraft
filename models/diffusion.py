"""The maths of diffusion (no neural network in this file).

Idea (Ho et al., 2020, "DDPM"): take a clean face x0 and add Gaussian noise in T = 1000 small steps,
until it is pure static. A network learns to predict the noise that was added; then we can run the
process backwards, from static to a face.

  Forward (noising), closed form for any step t:
      x_t = sqrt(a_t) * x0 + sqrt(1 - a_t) * eps,      eps ~ N(0, I)
  where a_t ("alpha bar", alphas_cumprod[t]) goes from ~1 (t = 0, almost clean) to ~0 (t = T-1, pure noise).

  Training loss: pick a random t and random eps, make x_t, ask the network for eps, MSE(prediction, eps).

  Sampling with DDIM (Song et al., 2021): a deterministic shortcut that jumps through e.g. 50 of the
  1000 steps instead of all of them. At each jump: guess the clean image from the predicted noise,
  then re-noise that guess to the (smaller) noise level of the next jump.

  Classifier-free guidance (Ho & Salimans, 2022): ask the network twice, with the caption and with an
  empty caption, and push the prediction further in the direction the caption points:
      eps = eps_uncond + w * (eps_cond - eps_uncond)     (w = 1: plain conditional; w > 1: follow the text harder)
"""
import math

import torch
import torch.nn.functional as F


def cfg_eps(eps_cond: torch.Tensor, eps_uncond: torch.Tensor, w: float) -> torch.Tensor:
    """Classifier-free guidance: start at the unconditional prediction and move w times towards the conditional one."""
    return eps_uncond + w * (eps_cond - eps_uncond)


class GaussianDiffusion:
    """Noise schedule + noising + training loss + DDIM sampler. `model_fn(x_t, t) -> predicted noise`."""

    def __init__(self, T: int = 1000):
        self.T = T
        # Cosine schedule (Nichol & Dhariwal, 2021): the noise level rises slowly at the start and end,
        # which wastes fewer steps on almost-clean or almost-pure-noise images than a linear schedule.
        s = 0.008                                                           # small offset so beta_0 is not ~0
        f = lambda t: math.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2  # f(t) is proportional to alpha bar
        betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=torch.float64)
        self.betas = betas.float()                                          # noise added at each single step
        self.alphas_cumprod = torch.cumprod(1 - betas, dim=0).float()       # a_t: how much of x0 survives at step t

    def to(self, device) -> "GaussianDiffusion":
        self.betas = self.betas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def _a(self, t: torch.Tensor) -> torch.Tensor:
        """alpha bar for a batch of timesteps, shaped [B, 1, 1, 1] so it broadcasts over images."""
        return self.alphas_cumprod[t].view(-1, 1, 1, 1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Jump straight to noise level t: x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps."""
        a = self._a(t)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model_fn, x0: torch.Tensor, t: torch.Tensor = None, noise: torch.Tensor = None) -> torch.Tensor:
        """The DDPM training loss: how wrong is the network's guess of the noise (mean squared error)."""
        if t is None:
            t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)  # a random noise level per image
        if noise is None:
            noise = torch.randn_like(x0)
        return F.mse_loss(model_fn(self.q_sample(x0, t, noise), t), noise)

    def ddim_timesteps(self, steps: int) -> torch.Tensor:
        """`steps` timesteps from near-pure noise down to 0 (clean), evenly spaced.

        We lay `steps + 1` points from T-1 to 0 and drop the first one, so sampling never starts at T-1.
        There alpha_bar ~ 2e-9: guessing the clean image divides the model's error by sqrt(alpha_bar)
        (~20,000x), clipping turns that guess into a flat saturated colour, and every later step inherits
        it (strong colour tints). One spacing lower (t = 979 for 50 steps) the noise is still essentially
        pure, but the factor is only ~32x. Measured on our checkpoint: colour spread 75 -> 38 (real data ~30).
        """
        if not 1 <= steps <= self.T:
            raise ValueError(f"steps must be between 1 and {self.T}, got {steps}")
        ts = torch.linspace(self.T - 1, 0, steps + 1)[1:].round().long()
        return torch.unique_consecutive(ts)                                 # rounding never repeats a step

    @torch.no_grad()
    def ddim_sample(self, model_fn, x_T: torch.Tensor, steps: int, callback=None) -> torch.Tensor:
        """Deterministic DDIM (eta = 0): from noise x_T to a clean image in `steps` jumps.

        callback(i, t, x_t, x0_pred), optional: called at every jump with the current noisy image and the model's
        current guess of the clean image (the demo uses it to show the denoising and to read attention maps).
        It only watches: the result is the same with or without it.
        """
        ts = self.ddim_timesteps(steps).tolist()
        x = x_T
        for i, t in enumerate(ts):
            a_t = self.alphas_cumprod[t]
            a_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(a_t)  # last jump: to clean
            t_batch = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            eps = model_fn(x, t_batch)                                      # the network's guess of the noise in x
            # Guess the clean image by removing that noise; clip to the valid pixel range [-1, 1]
            # (clipping matters a lot with strong guidance, which can push values out of range).
            x0_pred = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            if callback is not None:
                callback(i, t, x, x0_pred)
            # Re-derive the noise so that it agrees with the clipped clean-image guess.
            eps = (x - a_t.sqrt() * x0_pred) / (1 - a_t).sqrt()
            # Re-noise the clean guess to the next (lower) noise level, reusing the same noise direction.
            x = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps
        return x
