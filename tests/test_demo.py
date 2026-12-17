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


def test_denoise_many_groups_faces_by_prompt(demo):
    frames = demo.denoise_many(["a bald man", "a smiling woman"], n=2, steps=3, seed=0)
    assert len(frames) == 3 and frames[-1]["guess"].shape == (4, 64, 64, 3)
    alone = demo.denoise("a bald man", n=2, steps=3, seed=0)                  # first prompt = first two faces
    assert np.abs(alone[-1]["guess"].astype(int) - frames[-1]["guess"][:2].astype(int)).max() <= 1


def test_guidance_sweep_one_face_per_scale(demo):
    out = demo.guidance_sweep("a bald man", seed=1, steps=4, scales=(1, 3, 5))
    assert [w for w, _ in out] == [1, 3, 5]
    assert all(img.shape == (64, 64, 3) for _, img in out)


def test_denoise_frames_end_on_the_generated_faces(demo):
    frames = demo.denoise("a man with glasses", n=2, guidance=3.0, steps=5, seed=3)       # same faces as generate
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
    from demo.inference import grid, spotlight, upscale
    img = np.zeros((64, 64, 3), np.uint8)
    assert upscale(img, 256).shape == (256, 256, 3)
    assert grid(np.stack([img] * 4), cols=2).shape == (128, 128, 3)
    heat = np.random.rand(64, 64).astype(np.float32)
    assert spotlight(img, heat, size=128).shape == (128, 128, 3)


def test_one_face_can_be_made_again_alone(demo):
    # Clicking face k in the page re-makes only that face (attention, guidance): it must be the same face.
    faces = demo.generate("a smiling man", n=3, guidance=3.0, steps=4, seed=5)
    face, _, _ = demo.attention("a smiling man", guidance=3.0, steps=4, seed=5, index=2)
    (_, again), = demo.guidance_sweep("a smiling man", seed=5, steps=4, scales=(3.0,), index=2)
    assert np.abs(face.astype(int) - faces[2].astype(int)).max() <= 2       # attention path: same math, other kernel
    assert np.abs(again.astype(int) - faces[2].astype(int)).max() <= 1


def test_api_generate_attention_guidance(demo):
    from fastapi.testclient import TestClient
    from demo.app import build_app
    client = TestClient(build_app(demo, steps=4))
    assert client.get("/").status_code == 200
    r = client.post("/api/generate", json={"prompt": "a smiling woman", "n": 2, "guidance": 3, "seed": 1}).json()
    assert len(r["faces"]) == 2 and len(r["frames"]) >= 2 and r["faces"][0].startswith("data:image/png;base64,")
    a = client.post("/api/attention", json={"prompt": "a smiling woman", "guidance": 3, "seed": 1, "index": 1}).json()
    assert [w["word"] for w in a["words"]] == ["smiling", "woman"]
    g = client.post("/api/guidance", json={"prompt": "a smiling woman", "seed": 1, "index": 1}).json()
    assert [x["guidance"] for x in g["faces"]] == [1, 2, 3, 5, 7]
    wall = client.get("/api/wall").json()
    assert len(wall["frames"]) >= 2 and wall["count"] == 32 and wall["frames"][-1].startswith("data:image/jpeg")
    bad = client.post("/api/generate", json={"prompt": "   ", "n": 2, "guidance": 3, "seed": 1})
    assert bad.status_code == 400 and "Describe" in bad.json()["detail"]
