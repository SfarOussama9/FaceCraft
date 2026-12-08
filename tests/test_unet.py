"""Tests for the diffusion U-Net (self- and cross-attention, pooled mode) and the text padding mask."""
import torch

from models.text_encoder import TextEncoder
from models.unet import CrossAttention, UNet

T = dict(base_ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_res=(16,), context_dim=16, heads=2, img_size=32)


def _inputs(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 3, 32, 32, generator=g)
    t = torch.tensor([10, 900])[:b]
    tokens = torch.randn(b, 77, 16, generator=g)
    mask = torch.zeros(b, 77, dtype=torch.bool)
    mask[:, 5:] = True                                   # 5 real tokens, the rest is padding
    pooled = torch.randn(b, 16, generator=g)
    return x, t, tokens, mask, pooled


def _model(**kw):
    torch.manual_seed(0)
    m = UNet(**{**T, **kw}).eval()
    torch.nn.init.normal_(m.out_conv.weight, std=0.02)   # the last conv starts at zero; perturb it so outputs differ
    return m


def test_unet_output_shape():
    m, (x, t, tok, mask, pooled) = _model(), _inputs()
    assert m(x, t, tok, mask, pooled).shape == (2, 3, 32, 32)


def test_unet_depends_on_text():
    m, (x, t, tok, mask, pooled) = _model(), _inputs()
    tok2 = tok.clone()
    tok2[:, :5] = torch.randn(2, 5, 16)
    assert not torch.allclose(m(x, t, tok, mask, pooled), m(x, t, tok2, mask, pooled))


def test_unet_ignores_padded_tokens():
    m, (x, t, tok, mask, pooled) = _model(), _inputs()
    tok2 = tok.clone()
    tok2[:, 5:] = torch.randn(2, 72, 16)
    assert torch.allclose(m(x, t, tok, mask, pooled), m(x, t, tok2, mask, pooled), atol=1e-5)


def test_unet_empty_prompt_mask_is_finite():
    m, (x, t, tok, mask, pooled) = _model(), _inputs()
    mask = torch.ones(2, 77, dtype=torch.bool)
    mask[0, 0] = False                                   # row 0: only the first token visible (the empty prompt)
    assert torch.isfinite(m(x, t, tok, mask, pooled)).all()   # row 1: everything masked, must not become NaN


def test_pooled_mode_has_no_cross_attention_and_uses_pooled():
    m, (x, t, tok, mask, pooled) = _model(cond_mode="pooled"), _inputs()
    assert not any(isinstance(mod, CrossAttention) for mod in m.modules())
    assert not torch.allclose(m(x, t, tok, mask, pooled), m(x, t, tok, mask, torch.randn(2, 16)))


def test_cross_attention_capture():
    m, (x, t, tok, mask, pooled) = _model(), _inputs()
    layers = [mod for mod in m.modules() if isinstance(mod, CrossAttention)]
    for layer in layers:
        layer.capture = True
    m(x, t, tok, mask, pooled)
    maps = [layer.last_attn for layer in layers if layer.last_attn.shape[2] == 256]   # 16x16 = 256 pixels
    assert maps and maps[0].shape == (2, 2, 256, 77)
    assert torch.allclose(maps[0].sum(-1), torch.ones(2, 2, 256), atol=1e-5)


def test_default_unet_size():
    n = sum(p.numel() for p in UNet().parameters())
    assert 30e6 <= n <= 45e6, n


def test_padding_mask_keeps_first_token():
    mask = TextEncoder.padding_mask(torch.full((1, 77), 7), pad_id=7)
    assert not mask[0, 0] and mask[0, 1:].all()
