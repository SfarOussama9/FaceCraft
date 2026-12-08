# Diffusion Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train FaceCraft's core model: a text-conditioned diffusion U-Net plus a Transformer text encoder, both from scratch. It must sample faces through the same `sample()` interface as the GAN, and the main run must be training on the RTX 4070 by **10 Dec**, aiming for the spec's 150k steps.

**Architecture:**
- `models/diffusion.py` holds the maths only, with no network: the cosine schedule, the noising step, the ε-MSE loss, the DDIM sampler and the guidance formula.
- `models/unet.py` holds the 64×64 U-Net. It has self-attention and cross-attention at 16×16 and 8×8, and a `pooled` mode for ablation E3.
- `training/train_diffusion.py` trains the U-Net and the existing `TextEncoder` jointly. It follows the same pattern as `train_gan.py` (auto-resume, EMA, sample grids, FID at the end) and provides a `DiffusionSampler`.
- `scripts/generate.py` learns to load either kind of run.

**Tech Stack:** PyTorch 2.6 (`F.scaled_dot_product_attention`, fp16 autocast with `GradScaler`), the existing data pipeline, CLIP BPE tokenizer, torchmetrics FID/KID.

**Spec:** `docs/superpowers/specs/2026-11-08-facecraft-design.md`. This plan implements §4.1 and §4.2 and the diffusion part of §8. Read `CLAUDE.md` too.

## Global Constraints

- Core model trained **from scratch**. No pretrained weights anywhere in the U-Net or the text encoder.
- Image size 64×64, values in [−1, 1].
- DDPM T = 1000, cosine schedule, ε-prediction, MSE loss.
- DDIM sampling with 50 steps by default; any value from 1 to 1000 is allowed.
- Classifier-free guidance:
  - During training, replace the caption with the empty prompt `""` 10% of the time.
  - At sampling, `ε = ε_uncond + w·(ε_cond − ε_uncond)`, with default w = 3.
- EMA decay 0.9999 (with warm-up), used for sampling.
- AdamW, lr 1e-4 with linear warm-up, mixed precision, checkpoint every 2k steps, automatic resume.
- Text encoder: 6 layers, width 512, 8 heads, trained jointly through the diffusion loss.
- Shared interfaces from `CLAUDE.md`, unchanged:
  - The dataset item tuple.
  - `TextEncoder.forward(token_ids) -> (tokens [B,77,D], pooled [B,D])`.
  - `sample(prompts, n, seed, guidance, steps) -> uint8 [N,64,64,3]`, with N = len(prompts)·n and images grouped per prompt.
  - Checkpoint keys `model` / `ema` / `optimizer` / `step`, plus `last.yaml`.
- Every module starts with a docstring explaining *what and why*, and every non-obvious line in the diffusion and attention code is commented. Students defend this code orally.
- All hyperparameters live in `configs/diffusion.yaml`; none are hard-coded.
- Python: `C:/Users/oussa/venvs/facecraft/Scripts/python`. Test command: `$PY -m pytest tests -q -p no:warnings`.
- Commits: **no `Co-Authored-By: Claude` trailer** (the user's explicit instruction).
- The existing 55 tests must keep passing.

## Review Focus

1. **The empty prompt in cross-attention.** CLIP's pad id equals EOS (49407), so `""` keeps only the BOS position. Cross-attention must never see a fully masked key row; that would turn into NaN and poison CFG. The fix is to always keep key position 0, and a test is added to Task 2.
2. **Sampling must not depend on batch size.** `sample(..., batch=1)` and `sample(..., batch=64)` must return identical images for the same seed, because evaluation and the demo use different batch sizes. The fix is to draw all initial noise up front from the seed; the test is in Task 3.
3. **An fp16 NaN must not go unnoticed.** A non-finite loss has to stop training with the step number. Without that, it would silently train on garbage overnight. The test is in Task 3.
4. **Resume must give the same learning rate and EMA warm-up.** Both are pure functions of `step`, so there is no scheduler state to lose. Tested in Task 3.
5. **Generating from a GAN run must still work** after `generate.py` learns about diffusion. Covered by the existing `tests/test_generate.py`, and Task 4 adds the diffusion case.

---

### Task 1: Diffusion maths: schedule, loss, DDIM, guidance

**Files:**
- Create: `models/diffusion.py`
- Test: `tests/test_diffusion.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class GaussianDiffusion(T: int = 1000)`:
    - Attributes: `betas`, `alphas_cumprod` (float32 [T]).
    - `.to(device) -> self`
    - `q_sample(x0, t, noise) -> x_t`
    - `loss(model_fn, x0, t=None, noise=None) -> scalar tensor`, where `model_fn(x_t, t) -> eps_pred`.
    - `ddim_timesteps(steps: int) -> LongTensor` (descending, starts at T−1, ends at 0).
    - `ddim_sample(model_fn, x_T, steps: int) -> x0` (deterministic, η = 0).
  - `cfg_eps(eps_cond, eps_uncond, w: float) -> eps`

- [ ] **Step 1: Write the failing tests** in `tests/test_diffusion.py`:

```python
import pytest, torch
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

def _oracle(d, x0):   # a "perfect" denoiser that knows the clean image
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
    assert len(ts) == 50 and ts[0] == 999 and ts[-1] == 0 and (ts[1:] < ts[:-1]).all()
    assert d.ddim_timesteps(1).tolist() == [999]
    with pytest.raises(ValueError):
        d.ddim_timesteps(0)
    with pytest.raises(ValueError):
        d.ddim_timesteps(1001)

def test_cfg_formula():
    c, u = torch.full((2,), 3.0), torch.full((2,), 1.0)
    assert torch.equal(cfg_eps(c, u, 1.0), c) and torch.equal(cfg_eps(c, u, 0.0), u)
    assert torch.equal(cfg_eps(c, u, 3.0), torch.full((2,), 7.0))
```

- [ ] **Step 2: Run** `$PY -m pytest tests/test_diffusion.py -q`. Expected: FAIL (`ModuleNotFoundError: models.diffusion`).

- [ ] **Step 3: Implement `models/diffusion.py`.**
  - Cosine schedule (Nichol & Dhariwal 2021), computed in float64 and stored as float32:
    - `f(t) = cos(((t/T + s)/(1 + s)) · π/2)²` with s = 0.008.
    - `betas[i] = min(1 − f(i+1)/f(i), 0.999)` for i = 0…T−1.
    - `alphas_cumprod = cumprod(1 − betas)`.
  - `loss`: if `t` is None, draw it uniformly from [0, T); if `noise` is None, draw `randn_like`. Then `F.mse_loss(model_fn(q_sample(x0, t, noise), t), noise)`.
  - `ddim_timesteps(steps)`: `torch.linspace(T−1, 0, steps).round().long()`, deduplicated while keeping order. `steps = 1` gives `[T−1]`. Raise `ValueError` outside the range [1, T].
  - `ddim_sample`: for each consecutive pair (t, t_prev), with ᾱ_prev = 1 for the last step:

```python
eps = model_fn(x, t_batch)
x0_pred = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)   # clipping helps a lot under strong CFG
eps = (x - a_t.sqrt() * x0_pred) / (1 - a_t).sqrt()                  # re-derive eps consistent with the clipped x0
x = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps
```

  Comment each line in plain words.

- [ ] **Step 4: Run** `$PY -m pytest tests/test_diffusion.py -q`. Expected: 6 passed.

- [ ] **Step 5: Commit:** `git add models/diffusion.py tests/test_diffusion.py && git commit -m "feat(diffusion): cosine schedule, eps loss, DDIM sampler, CFG formula"`

---

### Task 2: U-Net with self- and cross-attention

**Files:**
- Create: `models/unet.py`
- Modify: `models/text_encoder.py`. Extract the existing mask logic into a static method that `forward` reuses, with unchanged behaviour.
- Test: `tests/test_unet.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces:
  - `TextEncoder.padding_mask(token_ids, pad_id) -> bool [B,L]` (staticmethod). True means padding to ignore, and column 0 is always False.
  - `class UNet(base_ch=128, ch_mult=(1,2,2,2), num_res_blocks=2, attn_res=(16,8), context_dim=512, heads=4, dropout=0.1, cond_mode="cross", img_size=64)`
  - `UNet.forward(x [B,3,H,W], t long [B], tokens [B,L,Dc], pad_mask bool [B,L], pooled [B,Dc]) -> eps [B,3,H,W]`
    - `"cross"` mode uses only `tokens` and `pad_mask`.
    - `"pooled"` mode uses only `pooled`, projected and added to the time embedding, and contains no cross-attention modules.
  - `class CrossAttention(nn.Module)` with attribute `capture: bool = False`. When it is True, forward stores `self.last_attn`, the detached softmax weights `[B, heads, HW, L]`. This is for the attention-map figure in a later plan.

- [ ] **Step 1: Write the failing tests** in `tests/test_unet.py`. Use a tiny model, `T = dict(base_ch=32, ch_mult=(1,2), num_res_blocks=1, attn_res=(16,), context_dim=16, heads=2, img_size=32)`, on 32×32 inputs, with `torch.manual_seed(0)` and `.eval()`:
  - `test_unet_output_shape`: output shape equals input shape `[2,3,32,32]`.
  - `test_unet_depends_on_text`: different `tokens` give a different output.
    - The final conv is zero-initialised, so first perturb it: `torch.nn.init.normal_(m.out_conv.weight, std=0.02)`.
    - Then assert `not allclose`.
  - `test_unet_ignores_padded_tokens`: changing `tokens[:, 5:]` where `pad_mask[:, 5:] = True` leaves the output `allclose` (atol 1e-5).
  - `test_unet_empty_prompt_mask_is_finite` (Review Focus 1): `pad_mask` is True everywhere except column 0, and also a row where it is True everywhere including column 0. The output is finite.
  - `test_pooled_mode_has_no_cross_attention_and_uses_pooled`:
    - `UNet(**T, cond_mode="pooled")` contains no `CrossAttention` module.
    - A different `pooled` gives a different output (after the same output-weight perturbation).
  - `test_cross_attention_capture`: set `capture = True` on every `CrossAttention`. After a forward pass, one at 16×16 has `last_attn.shape == (2, 2, 256, 77)`, and its rows sum to 1.
  - `test_default_unet_size`: `UNet()` has between 30M and 45M parameters. This is the ≈35M target from spec §4.1.
  - `test_padding_mask_keeps_first_token`: `TextEncoder.padding_mask(torch.full((1,77), 7), pad_id=7)[0, 0]` is False and `[0, 1:]` is all True.

- [ ] **Step 2: Run** `$PY -m pytest tests/test_unet.py -q`. Expected: FAIL (import error).

- [ ] **Step 3: Implement `models/unet.py`.** Building blocks, each a small class with a docstring:
  - `timestep_embedding(t, dim)`: sinusoidal, then an MLP `Linear(base_ch, 4·base_ch) → SiLU → Linear` gives `temb`.
  - `ResBlock(in_ch, out_ch, temb_dim, dropout)`: `GN(32)→SiLU→Conv3`, plus `Linear(temb)` added per channel, then `GN→SiLU→Dropout→Conv3`, with a 1×1 skip when the channel count changes.
  - `SelfAttention(ch, heads)`: `GN` → qkv 1×1 → `F.scaled_dot_product_attention` → proj, residual.
  - `CrossAttention(ch, context_dim, heads)`: `GN` → q from pixels, k and v from `Linear(context_dim, ch)` → SDPA with `attn_mask = ~pad_mask` broadcast to `[B,1,1,L]` → proj, residual.
    - Force key 0 visible: `mask[:, 0] = True` on a copy.
    - When `capture` is True, compute `softmax(q·kᵀ/√d)` explicitly instead of SDPA and store it.
  - Layout:
    - `conv_in(3→base_ch)`.
    - Down path: for each level, `num_res_blocks` ResBlocks, each followed by Self- and CrossAttention if the current resolution is in `attn_res` (SelfAttention only in pooled mode). Then a stride-2 conv downsample, except at the last level.
    - Middle: `Res → Self(+Cross) → Res`.
    - Up path: mirror with skip concatenation (`num_res_blocks + 1` blocks per level), nearest-neighbour upsample plus conv.
    - `out_norm = GN`, then SiLU, then `out_conv = Conv3(→3)`, zero-initialised. Store `self.img_size` for the sampler.
  - Pooled mode adds `Linear(context_dim, 4·base_ch)(pooled)` to `temb`.

  Then refactor `TextEncoder.forward` to call `padding_mask`.

- [ ] **Step 4: Run** `$PY -m pytest tests/test_unet.py tests/test_gan.py -q`. Expected: all pass, including the existing text-encoder tests.

- [ ] **Step 5: Commit:** `git add models/unet.py models/text_encoder.py tests/test_unet.py && git commit -m "feat(unet): 64x64 U-Net with self/cross-attention and pooled-conditioning mode"`

---

### Task 3: Training script, sampler, config

**Files:**
- Create: `training/train_diffusion.py`, `configs/diffusion.yaml`, `tests/test_train_diffusion.py`
- Modify:
  - `training/common.py`: move `save_grid` and `evaluate_fid` here from `train_gan.py`, unchanged.
  - `training/train_gan.py`: import them from common, so existing imports keep working.
  - `tests/conftest.py`: add a `tiny_diffusion_cfg` fixture.

**Interfaces:**
- Consumes:
  - `GaussianDiffusion` and `cfg_eps` (Task 1).
  - `UNet` and `TextEncoder.padding_mask` (Task 2).
  - `TextEncoder(vocab_size, dim, layers, heads, pad_id=)`.
  - From `training/common.py`: `build_dataset`, `save_ckpt`, `load_latest`, `make_ema`, `ema_update`, `amp_context`.
- Produces:
  - `run_diffusion(cfg: dict) -> int`: returns the start step, like `run_gan`.
  - `class DiffusionSampler(unet, text_encoder, diffusion, tokenizer, device)` with `.sample(prompts, n=1, seed=0, guidance=3.0, steps=50, batch=64) -> uint8 [len(prompts)·n,64,64,3]`.
  - `build_diffusion_models(cfg, tok) -> (unet, text)`: builds both from config keys. Used by `generate.py`.
  - Pure helpers:
    - `lr_at(step, base_lr, warmup) -> float`
    - `ema_decay_at(step, max_decay) -> float`
    - `drop_captions(token_ids, empty_ids [77], p, generator) -> LongTensor`
    - `check_finite(loss, step) -> None` (raises `FloatingPointError`)
  - Every checkpoint written by this script has its config with `model: diffusion`. Runs without that key are GANs.

- [ ] **Step 1: Write `configs/diffusion.yaml`.** Copy `data_config`, `tokenizer`, `num_workers`, `seed` and `sample_prompts` from `configs/gan.yaml`, then:

```yaml
model: diffusion
text_dim: 512            # spec §4.2: 6 layers, width 512, 8 heads
text_layers: 6
text_heads: 8
base_ch: 128             # spec §4.1: ~35M-parameter U-Net
ch_mult: [1, 2, 2, 2]    # 64 -> 32 -> 16 -> 8
num_res_blocks: 2
attn_res: [16, 8]
attn_heads: 4
dropout: 0.1
cond_mode: cross         # "pooled" = ablation E3
T: 1000
steps: 150000            # spec §4.1 target; lowered in Task 5 only if the measured speed can't reach it by 13 Dec
batch_size: 64
lr: 1.0e-4
warmup: 1000
weight_decay: 0.0
grad_clip: 1.0
ema_decay: 0.9999
p_uncond: 0.1            # classifier-free guidance: caption dropped 10% of the time
amp: true
ckpt_every: 2000
snapshot_steps: [30000, 70000]  # kept as step_XXXXXX.pt: ablations compare at equal steps; eval/demo work starts on these early
sample_every: 5000
sample_guidance: 3.0
sample_steps: 50
fid_samples: 5000
out_dir: outputs/diffusion
```

- [ ] **Step 2: Add the `tiny_diffusion_cfg` fixture.** Reuse the `tiny_gan_cfg` data. Settings:
  - `tokenizer: hash`, `text_dim 16`, `text_layers 1`, `text_heads 2`.
  - `base_ch 32`, `ch_mult [1, 2, 2]`, `num_res_blocks 1`, `attn_res [16]` (the fake cache is real-size 64×64), `attn_heads 2`, `dropout 0`.
  - `T 50`, `batch_size 2`, `warmup 2`, `amp false`, `fid_samples 0`.
  - `sample_steps 3`, `sample_every 2`, `ckpt_every 2`, `snapshot_steps []`, `steps 4`.

- [ ] **Step 3: Write the failing tests** in `tests/test_train_diffusion.py`:
  - `test_lr_warmup`: `lr_at(0,1e-4,1000) == 1e-7`, `lr_at(999,…) == 1e-4`, `lr_at(5000,…) == 1e-4`.
  - `test_ema_decay_warmup`: `ema_decay_at(0, 0.9999) == 0.1` and `ema_decay_at(10**6, 0.9999) == 0.9999`.
  - `test_drop_captions`:
    - With p = 0 the result is unchanged.
    - With p = 1 every row equals `empty_ids`.
    - With p = 0.5 on 1000 rows and a seeded generator, 400 < replaced rows < 600, and every replaced row equals `empty_ids` exactly.
    - The input tensor is not modified.
  - `test_check_finite_raises_with_step`: `check_finite(torch.tensor(float("nan")), 123)` raises `FloatingPointError` whose message contains `"123"`.
  - `test_diffusion_resumes_and_snapshots(tmp_path, tiny_diffusion_cfg)`:
    - `run_diffusion(steps=4, snapshot_steps=[2])` returns 0, then `steps=6` returns 4.
    - `last.pt`, `step_000002.pt`, `samples/step_000002.png` and `metrics.json` exist.
    - `last.yaml` has `model: diffusion`.
  - `test_sampler_shape_grouping_and_batch_independence` (Review Focus 2):
    - Build a sampler from a fresh tiny model.
    - `s.sample(["a", "b"], n=3, seed=1, steps=3)` has shape `(6,64,64,3)` and dtype uint8.
    - `batch=1` and `batch=64` give equal arrays.
    - Seed 1 and seed 2 differ.
  - `test_sampler_guidance_one_skips_uncond`: wrap the U-Net in a call counter. With `guidance=1.0` and `steps=3`, the U-Net gets 3 forward calls each of batch size N. With `guidance=3.0` it gets 3 calls of batch 2N (cond and uncond concatenated).

- [ ] **Step 4: Run** `$PY -m pytest tests/test_train_diffusion.py -q`. Expected: FAIL (import error).

- [ ] **Step 5: Implement `training/train_diffusion.py`.** Mirror `train_gan.py` section for section, so the two scripts read alike:
  - `nets = ModuleDict({"unet", "text"})` with a matching EMA `ModuleDict`, and **one** AdamW over both (`betas (0.9, 0.999)`).
  - Each step:
    1. Set the lr with `lr_at(step, …)` on every param group.
    2. `token_ids = drop_captions(…, p_uncond)`.
    3. `tokens, pooled = text(token_ids)`; `mask = TextEncoder.padding_mask(token_ids, tok.pad_id)`.
    4. Under `amp_context`: `loss = diffusion.loss(lambda x, t: unet(x, t, tokens, mask, pooled), images)`.
    5. `check_finite(loss, step)`.
    6. `GradScaler` (enabled only when `amp` is set and on CUDA): `unscale_`, clip with `grad_clip`, step, update.
    7. `ema_update(…, ema_decay_at(step, cfg["ema_decay"]))` for both nets.
  - `losses.csv` columns: `step, loss, lr, it_per_s`, logged every 50 steps.
  - Print `step / loss / it/s / ETA h` every 200 steps.
  - `save_ckpt` every `ckpt_every`. At each `snapshot_steps` step, also copy to `step_XXXXXX.pt`.
  - Sample grid every `sample_every` with `sample_guidance` and `sample_steps`.
  - Final `save_ckpt`, then `evaluate_fid` if `fid_samples > 0`, then `metrics.json`.
  - CLI flags: `--config --max_steps --out_dir --fid_samples`, the same as the GAN.
  - `DiffusionSampler.sample`:
    - Encode `""` once to get the unconditional tokens.
    - Draw **all** `x_T` noise at once with `torch.Generator("cpu").manual_seed(seed)`, then chunk by `batch`.
    - Inside the DDIM `model_fn`, when `guidance != 1`, concatenate `[x, x]` with `[cond, uncond]` contexts, split the output, and apply `cfg_eps`.
    - Convert the result to uint8 the same way `GANSampler` does.
  - Then move `save_grid` and `evaluate_fid` into `training/common.py`, and in `train_gan.py` replace their definitions with `from training.common import save_grid, evaluate_fid`.

- [ ] **Step 6: Run** `$PY -m pytest tests -q -p no:warnings`. Expected: all pass (55 existing tests plus the new ones).

- [ ] **Step 7: Commit:** `git add training/ configs/diffusion.yaml tests/ && git commit -m "feat(training): diffusion training loop with CFG dropout, EMA warm-up, DDIM sampler"`

---

### Task 4: `generate.py` loads diffusion runs

**Files:**
- Modify: `scripts/generate.py`
- Test: `tests/test_generate.py` (add tests; keep the existing two)

**Interfaces:**
- Consumes:
  - `build_diffusion_models(cfg, tok)`, `DiffusionSampler` and `GaussianDiffusion`.
  - The checkpoint EMA keys `unet.*` and `text.*`.
- Produces:
  - `load_sampler(run_dir, device=None) -> sampler`: returns a `GANSampler` or a `DiffusionSampler`, chosen by `last.yaml`'s `model` key (default `"gan"`). The demo and evaluation plans import this.
  - `generate(prompts, n=8, seed=0, run_dir="outputs/diffusion", out="generated.png", guidance=3.0, steps=50) -> str`
  - CLI flags `--guidance` (default 3.0) and `--steps` (default 50). Both are ignored for GAN runs.

- [ ] **Step 1: Write the failing tests:**
  - `test_generate_from_diffusion_checkpoint(tmp_path, tiny_diffusion_cfg)`: train 2 steps, `generate(["a smiling woman", "a bald man"], n=3, run_dir=…, steps=3)`. The image size is `(3*64, 2*64)`.
  - `test_load_sampler_picks_the_right_kind`: a GAN run gives `GANSampler` and a diffusion run gives `DiffusionSampler`.
  - The existing GAN tests pass `run_dir` explicitly, so changing the default to `outputs/diffusion` does not affect them.

- [ ] **Step 2: Run** `$PY -m pytest tests/test_generate.py -q`. Expected: the new tests FAIL.

- [ ] **Step 3: Implement `load_sampler`.** Move the current GAN loading into it and add the diffusion branch (EMA weights, prefixes `unet.` and `text.`). Update the module docstring.

- [ ] **Step 4: Run** `$PY -m pytest tests -q -p no:warnings`. Expected: all pass.

- [ ] **Step 5: Commit:** `git add scripts/generate.py tests/test_generate.py && git commit -m "feat(scripts): generate faces from diffusion or GAN runs"`

---

### Task 5: Speed test and main run (operations, no new code)

**Files:**
- Modify: `configs/diffusion.yaml` (`steps`, and `batch_size` if needed)
- Modify: `README.md` (one line under Results: "Diffusion main run in progress, N steps")

- [ ] **Step 1: Check the GPU is free:** `nvidia-smi` shows no python process.
- [ ] **Step 2: Speed test:** `$PY -m training.train_diffusion --config configs/diffusion.yaml --max_steps 400 --out_dir outputs/diffusion_speedtest --fid_samples 0`
  - Record it/s from the last printed line, and the peak memory from `nvidia-smi` while it runs.
  - If it runs out of memory at batch 64, set `batch_size: 48`.
  - Delete `outputs/diffusion_speedtest` afterwards.
- [ ] **Step 3: Set the step count:** keep `steps: 150000` (spec §4.1) if `150000 / it_per_s` finishes before **13 Dec 12:00**; otherwise `steps = round_down_to_5000(it_per_s × hours_left_until_13_Dec_noon × 3600)`. Evaluation and demo code are built meanwhile on the 30k/70k snapshots, so a long run blocks nothing. Write the measured it/s and the expected finish time in a comment next to `steps`.
- [ ] **Step 4: Launch in the background**, logging to `outputs_diffusion.log`: `$PY -m training.train_diffusion --config configs/diffusion.yaml > outputs_diffusion.log 2>&1`
- [ ] **Step 5: Sanity gate at 5k steps.** `outputs/diffusion/samples/step_005000.png` must show face-like blobs, with a centred face and hair and skin regions. Loss in `losses.csv` must be falling (typically about 0.05 by 5k). If the samples are pure noise or the loss is flat, stop and use superpowers:systematic-debugging before spending more GPU time.
- [ ] **Step 6: Commit** the config and README: `git commit -m "chore: diffusion main-run config (measured N it/s)"`. Push to `origin main`.

---

## Out of scope (next plans, written while the main run trains)

- **Evaluation:**
  - `evaluation/attribute_accuracy.py`, using the judge plus the keyword matcher for Face2Text.
  - The compositional test.
  - The controlled one-word test (Ines's method).
  - Final 10k-sample FID/KID.
  - Attention-map figure (uses `CrossAttention.capture`).
- **Ablations on Kaggle:**
  - E3: `cond_mode: pooled`.
  - E4: `f2t_prob 0`, `dialog_prob 0`.
  - E2: a CLIP text-encoder wrapper.

  All are compared against the main model's `step_030000.pt` snapshot. E5 is sampling only.
- **Demo:** Gradio app, denoising GIF, SDEdit edit tab.
- **Report and slides.**
