"""The denoising network: a U-Net that looks at a noisy face and predicts the noise in it.

Shape of the network (Ronneberger et al., 2015; the DDPM variant of Ho et al., 2020):
  - Down path: 64x64 -> 32x32 -> 16x16 -> 8x8. Each level has residual blocks; the image gets smaller
    and the number of channels grows, so deeper layers see the "big picture" (face shape, pose).
  - Middle: residual block, attention, residual block at 8x8.
  - Up path: back to 64x64. Each level also receives the down-path features of the same size
    ("skip connections"), so fine details (eyes, hair strands) are not lost.

How the network knows WHEN and WHAT:
  - Timestep t (how noisy the input is) -> sinusoidal embedding -> MLP -> added inside every residual block.
  - Text, "cross" mode (the main model): at 16x16 and 8x8, every pixel attends to the caption's token
    vectors (cross-attention, as in Stable Diffusion). The pixels near the eyes can "look at" the word
    "glasses". Padding tokens are masked out.
  - Text, "pooled" mode (ablation E3): one sentence vector is simply added to the timestep embedding.
    No cross-attention at all. This shows why modern models use cross-attention.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(ch: int) -> nn.GroupNorm:
    """GroupNorm with 32 groups (fewer if the layer has fewer channels). Works with any batch size."""
    return nn.GroupNorm(min(32, ch), ch)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the timestep (like Transformer positions): [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]            # each timestep at many frequencies
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class ResBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm + SiLU, the timestep added in between, and a skip connection."""

    def __init__(self, in_ch: int, out_ch: int, temb_dim: int, dropout: float):
        super().__init__()
        self.block1 = nn.Sequential(norm(in_ch), nn.SiLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.temb = nn.Sequential(nn.SiLU(), nn.Linear(temb_dim, out_ch))
        self.block2 = nn.Sequential(norm(out_ch), nn.SiLU(), nn.Dropout(dropout), nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.temb(temb)[:, :, None, None]       # same timestep shift for every pixel of a channel
        return self.block2(h) + self.skip(x)


class SelfAttention(nn.Module):
    """Every pixel looks at every other pixel (e.g. the left eye can match the right eye)."""

    def __init__(self, ch: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        # [B, C, H, W] -> [B, heads, H*W, C/heads]: each pixel becomes one "token"
        q, k, v = (z.reshape(B, self.heads, C // self.heads, H * W).transpose(2, 3) for z in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)     # softmax(q k^T / sqrt(d)) v
        out = out.transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj(out)                         # residual: attention adds information


class CrossAttention(nn.Module):
    """Every pixel looks at the caption's token vectors: queries from pixels, keys/values from words.

    Set `capture = True` to keep the attention weights in `last_attn` [B, heads, H*W, L]
    (used to draw which pixels each word influences).
    """

    def __init__(self, ch: int, context_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = norm(ch)
        self.q = nn.Conv2d(ch, ch, 1)
        self.kv = nn.Linear(context_dim, 2 * ch)          # word vector -> key and value
        self.proj = nn.Conv2d(ch, ch, 1)
        self.capture = False
        self.last_attn = None

    def forward(self, x: torch.Tensor, context: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        L = context.shape[1]
        d = C // self.heads
        q = self.q(self.norm(x)).reshape(B, self.heads, d, H * W).transpose(2, 3)      # [B, h, HW, d]
        k, v = self.kv(context).chunk(2, dim=-1)
        k, v = (z.reshape(B, L, self.heads, d).transpose(1, 2) for z in (k, v))         # [B, h, L, d]
        keep = ~pad_mask                                                                # True = a real word
        keep = keep.clone()
        keep[:, 0] = True              # always keep the first token: a fully masked row would give NaN
        keep = keep[:, None, None, :]  # [B, 1, 1, L], broadcast over heads and pixels
        if self.capture:
            w = (q @ k.transpose(-1, -2)) / math.sqrt(d)
            w = w.masked_fill(~keep, float("-inf")).softmax(dim=-1)
            self.last_attn = w.detach()
            out = w @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        out = out.transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj(out)


class AttentionBlock(nn.Module):
    """Self-attention, then (in "cross" mode) cross-attention to the caption."""

    def __init__(self, ch: int, context_dim: int, heads: int, cross: bool):
        super().__init__()
        self.self_attn = SelfAttention(ch, heads)
        self.cross_attn = CrossAttention(ch, context_dim, heads) if cross else None

    def forward(self, x, context, pad_mask):
        x = self.self_attn(x)
        if self.cross_attn is not None:
            x = self.cross_attn(x, context, pad_mask)
        return x


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)    # halves height and width

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))   # doubles height and width


class UNet(nn.Module):
    """forward(x [B,3,H,W] noisy image, t [B] timestep, tokens [B,L,D], pad_mask [B,L], pooled [B,D]) -> noise [B,3,H,W]."""

    def __init__(self, base_ch: int = 128, ch_mult=(1, 2, 2, 2), num_res_blocks: int = 2, attn_res=(16, 8),
                 context_dim: int = 512, heads: int = 4, dropout: float = 0.1, cond_mode: str = "cross",
                 img_size: int = 64):
        super().__init__()
        assert cond_mode in ("cross", "pooled")
        self.cond_mode, self.img_size, self.base_ch = cond_mode, img_size, base_ch
        temb_dim = 4 * base_ch
        cross = cond_mode == "cross"
        self.temb = nn.Sequential(nn.Linear(base_ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.pool_proj = nn.Linear(context_dim, temb_dim) if not cross else None
        attn = lambda ch: AttentionBlock(ch, context_dim, heads, cross)

        self.conv_in = nn.Conv2d(3, base_ch, 3, padding=1)
        # ---- down path: remember every output's channel count for the skip connections ----
        self.down = nn.ModuleList()
        skip_chans, ch, res = [base_ch], base_ch, img_size
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                layers = nn.ModuleList([ResBlock(ch, base_ch * mult, temb_dim, dropout)])
                ch = base_ch * mult
                if res in attn_res:
                    layers.append(attn(ch))
                self.down.append(layers)
                skip_chans.append(ch)
            if level != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([Downsample(ch)]))
                skip_chans.append(ch)
                res //= 2
        # ---- middle ----
        self.mid = nn.ModuleList([ResBlock(ch, ch, temb_dim, dropout), attn(ch), ResBlock(ch, ch, temb_dim, dropout)])
        # ---- up path: each block also takes one skip connection (concatenated channels) ----
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res_blocks + 1):
                layers = nn.ModuleList([ResBlock(ch + skip_chans.pop(), base_ch * mult, temb_dim, dropout)])
                ch = base_ch * mult
                if res in attn_res:
                    layers.append(attn(ch))
                self.up.append(layers)
            if level != 0:
                self.up.append(nn.ModuleList([Upsample(ch)]))
                res *= 2
        self.out_norm = norm(ch)
        self.out_conv = nn.Conv2d(ch, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)            # start by predicting zero noise: stable early training
        nn.init.zeros_(self.out_conv.bias)

    @staticmethod
    def _run(layers, h, temb, context, pad_mask):
        for layer in layers:
            if isinstance(layer, ResBlock):
                h = layer(h, temb)
            elif isinstance(layer, AttentionBlock):
                h = layer(h, context, pad_mask)
            else:
                h = layer(h)
        return h

    def forward(self, x, t, tokens, pad_mask, pooled):
        temb = self.temb(timestep_embedding(t, self.base_ch))
        if self.pool_proj is not None:
            temb = temb + self.pool_proj(pooled)        # pooled mode: the sentence only shifts the time embedding
        h = self.conv_in(x)
        skips = [h]
        for layers in self.down:
            h = self._run(layers, h, temb, tokens, pad_mask)
            skips.append(h)
        h = self._run(self.mid, h, temb, tokens, pad_mask)
        for layers in self.up:
            if isinstance(layers[0], ResBlock):
                h = torch.cat([h, skips.pop()], dim=1)  # skip connection from the same resolution
            h = self._run(layers, h, temb, tokens, pad_mask)
        return self.out_conv(F.silu(self.out_norm(h)))
