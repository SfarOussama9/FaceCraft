"""Test the command-line generator: prompt in, PNG grid out."""
from PIL import Image


def test_generate_from_checkpoint_writes_grid(tmp_path, tiny_gan_cfg):
    from training.train_gan import run_gan
    from scripts.generate import generate
    run_dir = tmp_path / "gan"
    run_gan(dict(tiny_gan_cfg, out_dir=str(run_dir), steps=2, ckpt_every=2))
    out = generate(["a smiling woman", "a bald man"], n=3, seed=0, run_dir=str(run_dir), out=str(tmp_path / "g.png"))
    img = Image.open(out)
    assert img.size == (3 * 64, 2 * 64)          # one row per prompt, n columns


def test_same_seed_same_faces(tmp_path, tiny_gan_cfg):
    from training.train_gan import run_gan
    from scripts.generate import generate
    import numpy as np
    run_dir = tmp_path / "gan"
    run_gan(dict(tiny_gan_cfg, out_dir=str(run_dir), steps=2, ckpt_every=2))
    a = np.array(Image.open(generate(["a man"], n=2, seed=5, run_dir=str(run_dir), out=str(tmp_path / "a.png"))))
    b = np.array(Image.open(generate(["a man"], n=2, seed=5, run_dir=str(run_dir), out=str(tmp_path / "b.png"))))
    assert (a == b).all()


def test_generate_from_diffusion_checkpoint(tmp_path, tiny_diffusion_cfg):
    from training.train_diffusion import run_diffusion
    from scripts.generate import generate
    run_dir = tmp_path / "diffusion"
    run_diffusion(dict(tiny_diffusion_cfg, out_dir=str(run_dir), steps=2))
    out = generate(["a smiling woman", "a bald man"], n=3, seed=0, run_dir=str(run_dir),
                   out=str(tmp_path / "d.png"), steps=3)
    assert Image.open(out).size == (3 * 64, 2 * 64)


def test_load_sampler_picks_the_right_kind(tmp_path, tiny_gan_cfg, tiny_diffusion_cfg):
    from scripts.generate import load_sampler
    from training.train_diffusion import DiffusionSampler, run_diffusion
    from training.train_gan import GANSampler, run_gan
    run_gan(dict(tiny_gan_cfg, out_dir=str(tmp_path / "gan"), steps=2, ckpt_every=2))
    run_diffusion(dict(tiny_diffusion_cfg, out_dir=str(tmp_path / "diffusion"), steps=2))
    assert isinstance(load_sampler(tmp_path / "gan", "cpu"), GANSampler)
    assert isinstance(load_sampler(tmp_path / "diffusion", "cpu"), DiffusionSampler)


def test_load_sampler_from_a_snapshot_file(tmp_path, tiny_diffusion_cfg):
    # Evaluation/demo work during a long run must read a snapshot, never the live last.pt (Windows file locks).
    from scripts.generate import load_sampler
    from training.train_diffusion import DiffusionSampler, run_diffusion
    run_dir = tmp_path / "diffusion"
    run_diffusion(dict(tiny_diffusion_cfg, out_dir=str(run_dir), steps=2, snapshot_steps=[2]))
    (run_dir / "last.pt").unlink()
    (run_dir / "last.yaml").unlink()
    assert isinstance(load_sampler(run_dir, "cpu", ckpt=run_dir / "step_000002.pt"), DiffusionSampler)
