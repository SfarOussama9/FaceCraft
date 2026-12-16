"""Tests for the diffusion maths (no neural network): schedule, noising, loss, DDIM sampling, guidance."""
import pytest
import torch

from models.diffusion import GaussianDiffusion, cfg_eps


def test_cosine_schedule_shape_and_range():
    d = GaussianDiffusion(1000)
    a = d.alphas_cumprod
    assert a.shape == (1000,) and (a[1:] < a[:-1]).all()          # strictly decreasing
    assert a[0] > 0.999 and a[-1] < 1e-3 and (d.betas <= 0.999).all()


def test_q_sample_formula():
    d = GaussianDiffusion(1000)
    x0, eps, t = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8), torch.tensor([0, 10, 500, 999])
    a = d.alphas_cumprod[t].view(-1, 1, 1, 1)
    assert torch.allclose(d.q_sample(x0, t, eps), a.sqrt() * x0 + (1 - a).sqrt() * eps, atol=1e-6)


def _oracle(d, x0):
    """A "perfect" denoiser that knows the clean image, so it can compute the exact noise."""
    def fn(x_t, t):
        a = d.alphas_cumprod[t].view(-1, 1, 1, 1)
        return (x_t - a.sqrt() * x0) / (1 - a).sqrt()
    return fn


def test_loss_is_zero_for_perfect_model_and_positive_otherwise():
    d, x0 = GaussianDiffusion(1000), torch.rand(4, 3, 8, 8) * 2 - 1
    assert d.loss(_oracle(d, x0), x0).item() < 1e-6
    assert d.loss(lambda x, t: torch.zeros_like(x), x0).item() > 0.1


def test_ddim_with_perfect_model_recovers_image():
    d, x0 = GaussianDiffusion(1000), torch.rand(2, 3, 8, 8) * 1.8 - 0.9
    out = d.ddim_sample(_oracle(d, x0), torch.randn(2, 3, 8, 8), steps=50)
    assert torch.allclose(out, x0, atol=1e-3)


def test_ddim_timesteps():
    d = GaussianDiffusion(1000)
    ts = d.ddim_timesteps(50)
    assert len(ts) == 50 and ts[-1] == 0 and (ts[1:] < ts[:-1]).all()
    # Never start at T-1: there alpha_bar ~ 2e-9, so the clean-image guess divides the model's error by
    # ~5e-5 and clipping turns it into a flat saturated colour (the "colour tint" bug). Start one spacing lower.
    assert ts[0] == 979 and d.alphas_cumprod[ts[0]] > 1e-4
    assert d.ddim_timesteps(1000).max() < 999
    with pytest.raises(ValueError):
        d.ddim_timesteps(0)
    with pytest.raises(ValueError):
        d.ddim_timesteps(1001)


def test_cfg_formula():
    c, u = torch.full((2,), 3.0), torch.full((2,), 1.0)
    assert torch.equal(cfg_eps(c, u, 1.0), c) and torch.equal(cfg_eps(c, u, 0.0), u)
    assert torch.equal(cfg_eps(c, u, 3.0), torch.full((2,), 7.0))


def test_ddim_callback_sees_every_step_without_changing_the_result():
    # The demo shows the denoising step by step: the callback gets (step index, t, noisy x_t, clean guess x0).
    d, x0, x_T = GaussianDiffusion(1000), torch.rand(2, 3, 8, 8) * 1.8 - 0.9, torch.randn(2, 3, 8, 8)
    seen = []
    out = d.ddim_sample(_oracle(d, x0), x_T, steps=10,
                        callback=lambda i, t, x_t, x0_pred: seen.append((i, t, x_t.shape, x0_pred.shape)))
    assert [s[0] for s in seen] == list(range(10))
    assert [s[1] for s in seen] == d.ddim_timesteps(10).tolist()
    assert all(s[2] == s[3] == x_T.shape for s in seen)
    assert torch.equal(out, d.ddim_sample(_oracle(d, x0), x_T, steps=10))   # same image with or without it
