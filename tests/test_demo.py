"""Test the demo's model logic on a tiny untrained model (CPU, no checkpoint needed)."""
import numpy as np
import pytest
import torch


@pytest.fixture
def demo(tiny_diffusion_cfg):
    from data.tokenizer import HashTokenizer
    from demo.inference import FaceCraftDemo
    from models.diffusion import GaussianDiffusion
    from training.train_diffusion import DiffusionSampler, build_diffusion_models
    torch.manual_seed(0)
    tok = HashTokenizer()
    unet, text = build_diffusion_models(tiny_diffusion_cfg, tok)
    return FaceCraftDemo(DiffusionSampler(unet, text, GaussianDiffusion(tiny_diffusion_cfg["T"]), tok, "cpu"))


def test_generate_gives_n_faces_and_is_repeatable(demo):
    faces = demo.generate("a smiling woman", n=3, guidance=3.0, steps=4, seed=7)
    assert len(faces) == 3 and all(f.shape == (64, 64, 3) and f.dtype == np.uint8 for f in faces)
    again = demo.generate("a smiling woman", n=3, guidance=3.0, steps=4, seed=7)
    assert all((a == b).all() for a, b in zip(faces, again))


def test_guidance_sweep_one_face_per_scale(demo):
    out = demo.guidance_sweep("a bald man", seed=1, steps=4, scales=(1, 3, 5))
    assert [w for w, _ in out] == [1, 3, 5]
    assert all(img.shape == (64, 64, 3) for _, img in out)


def test_denoise_frames_end_on_the_generated_faces(demo):
    frames = demo.denoise("a man with glasses", n=2, guidance=3.0, steps=5, seed=3)
    assert len(frames) == 5
    assert all(f["noisy"].shape == f["guess"].shape == (2, 64, 64, 3) for f in frames)
    assert [f["t"] for f in frames] == sorted((f["t"] for f in frames), reverse=True)   # noise level goes down
    final = demo.generate("a man with glasses", n=2, guidance=3.0, steps=5, seed=3)
    assert np.abs(frames[-1]["guess"].astype(int) - np.stack(final).astype(int)).max() <= 1   # last guess = the face


def test_attention_maps_one_per_content_word(demo):
    face, words, maps = demo.attention("a smiling woman with glasses", guidance=3.0, steps=4, seed=0)
    assert face.shape == (64, 64, 3)
    assert words == ["smiling", "woman", "glasses"]                      # "a", "with" are skipped
    assert maps.shape == (3, 64, 64) and maps.min() >= 0 and np.allclose(maps.max(axis=(1, 2)), 1)
    from models.unet import CrossAttention
    assert not any(m.capture for m in demo.sampler.unet.modules() if isinstance(m, CrossAttention))  # switched off


def test_merge_bpe_pieces_into_words():
    from demo.inference import merge_bpe
    pieces = ["<|startoftext|>", "smil", "ing</w>", "woman</w>", "<|endoftext|>", "<|endoftext|>"]
    assert merge_bpe(pieces) == [("smiling", [1, 2]), ("woman", [3])]


def test_content_words_skip_stopwords_and_punctuation():
    from demo.inference import is_content_word
    assert [w for w in ["old", "man", ",", "a", "with", "beard", "."] if is_content_word(w)] == ["old", "man", "beard"]


def test_helpers_upscale_grid_overlay():
    from demo.inference import grid, overlay, upscale
    img = np.zeros((64, 64, 3), np.uint8)
    assert upscale(img, 256).shape == (256, 256, 3)
    assert grid(np.stack([img] * 4), cols=2).shape == (128, 128, 3)
    heat = np.random.rand(64, 64).astype(np.float32)
    assert overlay(img, heat, size=128).shape == (128, 128, 3)


def test_app_builds_without_launching(demo):
    import gradio as gr
    from demo.app import build_app
    assert isinstance(build_app(demo), gr.Blocks)
