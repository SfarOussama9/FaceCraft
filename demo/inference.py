"""The model side of the Gradio demo: load the trained diffusion model once, then answer the four demo questions.

    generate        prompt -> n faces
    guidance_sweep  the same face at several guidance strengths (shows classifier-free guidance at work)
    denoise         every DDIM step: the noisy image x_t and the model's current guess of the clean face
    attention       one face + one heatmap per word: which pixels looked at that word (cross-attention)

No Gradio here (see demo/app.py), so all of this is testable on the CPU with a tiny model.
Images are uint8 [64, 64, 3]; the helpers at the bottom enlarge them for the screen.
"""
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.unet import CrossAttention

# Words that carry no visual attribute: no heatmap for them.
STOPWORDS = {"a", "an", "the", "with", "and", "of", "in", "on", "his", "her", "is", "who", "has", "wearing", "very"}


def is_content_word(word: str) -> bool:
    """True for words worth a heatmap: not a stopword, not punctuation."""
    return word not in STOPWORDS and re.search("[a-z]", word) is not None


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[B, 3, H, W] in [-1, 1] -> uint8 [B, H, W, 3]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def merge_bpe(pieces: list) -> list:
    """CLIP BPE pieces -> [(word, [token positions])]. A piece ending in "</w>" closes a word.
    Position 0 is <|startoftext|>; the caption stops at the first <|endoftext|>."""
    words, cur, pos = [], "", []
    for i, p in enumerate(pieces):
        if p == "<|startoftext|>":
            continue
        if p == "<|endoftext|>":
            break
        cur += p.replace("</w>", "")
        pos.append(i)
        if p.endswith("</w>"):
            words.append((cur, pos))
            cur, pos = "", []
    if cur:
        words.append((cur, pos))
    return words


class FaceCraftDemo:
    def __init__(self, sampler):
        self.sampler = sampler                     # a DiffusionSampler (training/train_diffusion.py)

    @classmethod
    def load(cls, run_dir: str = "outputs/diffusion", ckpt: str = None, device: str = None) -> "FaceCraftDemo":
        """Load the EMA weights of a finished run (default: <run_dir>/last.pt)."""
        from scripts.generate import load_sampler
        return cls(load_sampler(Path(run_dir), device=device, ckpt=ckpt))

    # ------------------------------------------------------------------ the four demo functions

    def generate(self, prompt: str, n: int = 8, guidance: float = 3.0, steps: int = 50, seed: int = 0) -> list:
        return list(self.sampler.sample([prompt], n=n, seed=seed, guidance=guidance, steps=steps))

    def guidance_sweep(self, prompt: str, seed: int = 0, steps: int = 50, scales=(1, 2, 3, 5, 7)) -> list:
        """Same starting noise (same seed) for every scale, so only the guidance changes."""
        return [(w, self.generate(prompt, 1, w, steps, seed)[0]) for w in scales]

    def denoise(self, prompt: str, n: int = 4, guidance: float = 3.0, steps: int = 50, seed: int = 0) -> list:
        """One dict per DDIM step: {"i", "t", "noisy": uint8 [n,64,64,3], "guess": uint8 [n,64,64,3]}."""
        frames = []

        def watch(i, t, x_t, x0_pred):
            frames.append({"i": i, "t": int(t), "noisy": to_uint8(x_t), "guess": to_uint8(x0_pred)})

        self.sampler.sample([prompt], n=n, seed=seed, guidance=guidance, steps=steps, batch=n, callback=watch)
        return frames

    def attention(self, prompt: str, guidance: float = 3.0, steps: int = 50, seed: int = 0):
        """One face, the content words of the prompt, and one heatmap per word: float [W, 64, 64] in [0, 1].

        Every cross-attention layer stores softmax(q k^T / sqrt(d)): for each pixel, how much it looks at
        each token. We average over heads, layers (16x16 and 8x8 maps, enlarged to 64x64) and all denoising
        steps, then sum the tokens of each word.
        """
        spans = [(w, pos) for w, pos in self.word_spans(prompt) if is_content_word(w)]
        layers = [m for m in self.sampler.unet.modules() if isinstance(m, CrossAttention)]
        size = self.sampler.unet.img_size
        total = torch.zeros(77, size, size)
        count = 0

        def watch(i, t, x_t, x0_pred):
            nonlocal total, count
            for m in layers:
                w = m.last_attn[:1].float().mean(dim=1)[0]            # cond image only, mean over heads: [HW, L]
                side = int(w.shape[0] ** 0.5)
                w = w.T.reshape(-1, 1, side, side)                    # [L, 1, side, side]
                total += F.interpolate(w, size=size, mode="bilinear", align_corners=False)[:, 0].cpu()
                count += 1

        for m in layers:
            m.capture = True
        try:
            face = self.sampler.sample([prompt], n=1, seed=seed, guidance=guidance, steps=steps, callback=watch)[0]
        finally:
            for m in layers:
                m.capture, m.last_attn = False, None
        maps = np.zeros((len(spans), size, size), np.float32)
        for k, (_, pos) in enumerate(spans):
            m = (total[pos].sum(0) / max(count, 1)).numpy()
            m = m - m.min()
            maps[k] = m / m.max() if m.max() > 0 else m
        return face, [w for w, _ in spans], maps

    def word_spans(self, prompt: str) -> list:
        """[(word, [token positions])] for the tokenizer in use (CLIP BPE, or the offline hash tokenizer)."""
        tok = self.sampler.tok
        if hasattr(tok, "tok"):                                       # CLIP: position 0 is <|startoftext|>
            ids = tok([prompt])[0].tolist()
            return merge_bpe(tok.tok.convert_ids_to_tokens(ids))
        words = re.findall(r"[a-z']+", prompt.lower())[: tok.max_len]  # hash tokenizer: one id per word
        return [(w, [i]) for i, w in enumerate(words)]


# ---------------------------------------------------------------------- display helpers

def upscale(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Enlarge a 64x64 face for the screen (Lanczos: smooth, no new detail is invented)."""
    return np.array(Image.fromarray(img).resize((size, size), Image.LANCZOS))


def grid(images: np.ndarray, cols: int) -> np.ndarray:
    """uint8 [N, H, W, 3] -> one image with `cols` faces per row."""
    n, h, w, c = images.shape
    rows = -(-n // cols)
    out = np.zeros((rows * h, cols * w, c), np.uint8)
    for k, img in enumerate(images):
        out[(k // cols) * h:(k // cols + 1) * h, (k % cols) * w:(k % cols + 1) * w] = img
    return out


def overlay(face: np.ndarray, heat: np.ndarray, size: int = 256, alpha: float = 0.55) -> np.ndarray:
    """Draw a [0, 1] heatmap over the face (bright = this word influenced these pixels a lot)."""
    from matplotlib import colormaps
    big = upscale(face, size).astype(np.float32)
    h = np.array(Image.fromarray((heat * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255.0
    colour = colormaps["inferno"](h)[..., :3] * 255
    return (big * (1 - alpha) + colour * alpha).clip(0, 255).astype(np.uint8)
