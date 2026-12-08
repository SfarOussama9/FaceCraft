"""Type a prompt, get faces: generate images from a trained model checkpoint (diffusion model or GAN).

    python scripts/generate.py "a smiling young woman with blond hair"
    python scripts/generate.py "a bald older man" "a young man with glasses" --n 8 --seed 42
    python scripts/generate.py "a woman with bangs" --guidance 5 --steps 100       # diffusion options
    python scripts/generate.py "a woman with bangs" --run outputs/gan --out my_faces.png   # the GAN baseline

Output: one PNG grid, one row per prompt, --n faces per row (default 8), opened automatically.
The same --seed always gives the same faces. The kind of model is read from <run>/last.yaml
("model: diffusion"; runs without that key are GANs). --guidance and --steps only matter for diffusion.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # allow running as a plain script

from data.tokenizer import make_tokenizer
from models.diffusion import GaussianDiffusion
from models.gan import Generator
from models.text_encoder import TextEncoder
from training.common import save_grid
from training.train_diffusion import DiffusionSampler, build_diffusion_models
from training.train_gan import GANSampler
from utils.config import load_config


def _ema_part(ema: dict, prefix: str) -> dict:
    """The EMA weights of one sub-network, e.g. prefix "unet." -> the U-Net's state dict."""
    return {k[len(prefix):]: v for k, v in ema.items() if k.startswith(prefix)}


def load_sampler(run_dir, device=None, ckpt=None):
    """Load the EMA (smoothed) weights of a run and return its sampler: DiffusionSampler or GANSampler.

    ckpt: a specific checkpoint file, e.g. <run>/step_060000.pt (default <run>/last.pt). While a run is still
    training, use a snapshot: reading last.pt can block the trainer from replacing it on Windows.
    """
    run_dir = Path(run_dir)
    ckpt = Path(ckpt) if ckpt else run_dir / "last.pt"
    cfg = load_config(ckpt.with_suffix(".yaml"))                 # the config saved next to the checkpoint
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = make_tokenizer(cfg.get("tokenizer", "clip"))
    ema = torch.load(ckpt, map_location="cpu", weights_only=False)["ema"]
    if cfg.get("model", "gan") == "diffusion":
        unet, text = build_diffusion_models(cfg, tok)
        unet.load_state_dict(_ema_part(ema, "unet."))
        text.load_state_dict(_ema_part(ema, "text."))
        return DiffusionSampler(unet.to(device), text.to(device), GaussianDiffusion(cfg["T"]), tok, device)
    text = TextEncoder(tok.vocab_size, cfg["text_dim"], cfg["text_layers"], cfg["text_heads"], pad_id=tok.pad_id)
    G = Generator(cfg["z_dim"], cfg["text_dim"], cfg["ch"])
    G.load_state_dict(_ema_part(ema, "G."))
    text.load_state_dict(_ema_part(ema, "text."))
    return GANSampler(G.to(device), text.to(device), tok, cfg["z_dim"], device)


def generate(prompts: list, n: int = 8, seed: int = 0, run_dir: str = "outputs/diffusion", out: str = "generated.png",
             guidance: float = 3.0, steps: int = 50, ckpt: str = None) -> str:
    """Draw n faces per prompt with the model in run_dir (or a specific checkpoint file) and save them as one grid."""
    images = load_sampler(run_dir, ckpt=ckpt).sample(prompts, n=n, seed=seed, guidance=guidance, steps=steps)
    save_grid(images, len(prompts), Path(out))
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate faces from text prompts.")
    ap.add_argument("prompts", nargs="+", help='one or more prompts in quotes, e.g. "a smiling woman with glasses"')
    ap.add_argument("--n", type=int, default=8, help="faces per prompt")
    ap.add_argument("--seed", type=int, default=0, help="change it to get different faces")
    ap.add_argument("--run", default="outputs/diffusion", help="folder with last.pt / last.yaml")
    ap.add_argument("--out", default="generated.png")
    ap.add_argument("--guidance", type=float, default=3.0, help="diffusion: how strongly to follow the text (1 = off)")
    ap.add_argument("--steps", type=int, default=50, help="diffusion: DDIM denoising steps (more = slower, finer)")
    ap.add_argument("--ckpt", default=None, help="a specific checkpoint, e.g. outputs/diffusion/step_060000.pt")
    a = ap.parse_args()
    path = generate(a.prompts, a.n, a.seed, a.run, a.out, a.guidance, a.steps, a.ckpt)
    print(f"saved {path}")
    if os.name == "nt":
        os.startfile(os.path.abspath(path))                       # open the image on Windows
