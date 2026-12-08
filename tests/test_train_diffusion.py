"""Tests for the diffusion training script: schedules, caption dropout, resume, and the sampler."""
import numpy as np
import pytest
import torch
import yaml


def test_lr_warmup():
    from training.train_diffusion import lr_at
    assert lr_at(0, 1e-4, 1000) == pytest.approx(1e-7)
    assert lr_at(999, 1e-4, 1000) == pytest.approx(1e-4)
    assert lr_at(5000, 1e-4, 1000) == pytest.approx(1e-4)


def test_ema_decay_warmup():
    from training.train_diffusion import ema_decay_at
    assert ema_decay_at(0, 0.9999) == pytest.approx(0.1)
    assert ema_decay_at(10 ** 6, 0.9999) == pytest.approx(0.9999)


def test_drop_captions():
    from training.train_diffusion import drop_captions
    ids = torch.arange(1000 * 77).reshape(1000, 77) % 500 + 1
    empty = torch.zeros(77, dtype=torch.long)
    original = ids.clone()
    g = torch.Generator().manual_seed(0)
    assert torch.equal(drop_captions(ids, empty, 0.0, g), ids)
    assert (drop_captions(ids, empty, 1.0, g) == empty).all()
    out = drop_captions(ids, empty, 0.5, g)
    replaced = (out == empty).all(dim=1)
    assert 400 < replaced.sum() < 600
    assert torch.equal(out[~replaced], ids[~replaced])        # rows are either untouched or fully empty
    assert torch.equal(ids, original)                          # the input is not modified


def test_check_finite_raises_with_step():
    from training.train_diffusion import check_finite
    check_finite(torch.tensor(0.5), 1)
    with pytest.raises(FloatingPointError, match="123"):
        check_finite(torch.tensor(float("nan")), 123)


def test_diffusion_resumes_and_snapshots(tmp_path, tiny_diffusion_cfg):
    from training.train_diffusion import run_diffusion
    cfg = dict(tiny_diffusion_cfg, out_dir=str(tmp_path), snapshot_steps=[2])
    assert run_diffusion(dict(cfg, steps=4)) == 0
    assert run_diffusion(dict(cfg, steps=6)) == 4
    for name in ("last.pt", "step_000002.pt", "samples/step_000002.png", "metrics.json"):
        assert (tmp_path / name).exists(), name
    assert yaml.safe_load((tmp_path / "last.yaml").read_text())["model"] == "diffusion"


def _tiny_sampler(cfg):
    from data.tokenizer import make_tokenizer
    from models.diffusion import GaussianDiffusion
    from training.train_diffusion import DiffusionSampler, build_diffusion_models
    torch.manual_seed(0)
    tok = make_tokenizer("hash")
    unet, text = build_diffusion_models(cfg, tok)
    torch.nn.init.normal_(unet.out_conv.weight, std=0.02)     # untrained output layer is zero; make it non-trivial
    return DiffusionSampler(unet, text, GaussianDiffusion(cfg["T"]), tok, "cpu")


def test_sampler_shape_grouping_and_batch_independence(tiny_diffusion_cfg):
    s = _tiny_sampler(tiny_diffusion_cfg)
    a = s.sample(["a", "b"], n=3, seed=1, steps=3)
    assert a.shape == (6, 64, 64, 3) and a.dtype == np.uint8
    # Same seed -> same faces for any batch size. Different batch sizes use different math kernels (~1e-6 float
    # differences), which can flip the rounding of a rare pixel by one level; different noise would change everything.
    diff = np.abs(s.sample(["a", "b"], n=3, seed=1, steps=3, batch=1).astype(int) -
                  s.sample(["a", "b"], n=3, seed=1, steps=3, batch=64).astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3
    assert not np.array_equal(a, s.sample(["a", "b"], n=3, seed=2, steps=3))


def test_sampler_guidance_one_skips_uncond(tiny_diffusion_cfg):
    s = _tiny_sampler(tiny_diffusion_cfg)
    sizes = []
    real_forward = s.unet.forward
    s.unet.forward = lambda x, *a: (sizes.append(x.shape[0]), real_forward(x, *a))[1]
    s.sample(["a", "b"], n=2, seed=0, steps=3, guidance=1.0)
    assert sizes == [4, 4, 4]
    sizes.clear()
    s.sample(["a", "b"], n=2, seed=0, steps=3, guidance=3.0)
    assert sizes == [8, 8, 8]


def test_training_sample_grids_use_the_small_sample_batch(tmp_path, tiny_diffusion_cfg, monkeypatch):
    # Regression: in-loop grids ran 64 images (128 with guidance) through the U-Net in one batch on top of the
    # training memory; on an 8 GB GPU that spills to system RAM (crawl) or crashes at step 5000.
    from training import train_diffusion as td
    seen, real_sample = [], td.DiffusionSampler.sample

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("batch"))
        return real_sample(self, *args, **kwargs)

    monkeypatch.setattr(td.DiffusionSampler, "sample", spy)
    td.run_diffusion(dict(tiny_diffusion_cfg, out_dir=str(tmp_path), steps=2, sample_batch=4))
    assert seen == [4]


def test_evaluate_fid_samples_in_the_given_batch(tiny_diffusion_cfg, monkeypatch):
    import evaluation.fid_kid as fid_kid
    from data.tokenizer import make_tokenizer
    from training.common import evaluate_fid
    from utils.config import load_config
    monkeypatch.setattr(fid_kid, "compute_fid_kid", lambda fake, real, device: {"fid": 0.0})

    class RecordingSampler:
        def sample(self, prompts, n=1, seed=0, batch=None, **kwargs):
            self.batch = batch
            return np.zeros((len(prompts) * n, 64, 64, 3), np.uint8)

    s = RecordingSampler()
    evaluate_fid(dict(tiny_diffusion_cfg, fid_samples=2), load_config(tiny_diffusion_cfg["data_config"]), s,
                 make_tokenizer("hash"), "cpu", batch=4)
    assert s.batch == 4
