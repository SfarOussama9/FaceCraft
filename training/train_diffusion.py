"""Train the core model: the diffusion U-Net and its Transformer text encoder, jointly, from scratch.

    python -m training.train_diffusion --config configs/diffusion.yaml
    python -m training.train_diffusion --config configs/diffusion.yaml --max_steps 400 --fid_samples 0   # speed test

One training step:
  1. take a batch of (face, caption); replace 10% of captions with the empty prompt ""
     (so the same network also learns the UNconditional model needed for classifier-free guidance)
  2. encode the captions -> one vector per token (text encoder)
  3. diffusion loss: add noise at a random level, the U-Net predicts that noise, MSE   (models/diffusion.py)
  4. one AdamW update of BOTH networks (the text encoder learns only through this loss)
  5. update the EMA copies (smoothed weights, used for every sample we show)

Outputs in out_dir: last.pt (auto-resume), step_XXXXXX.pt snapshots, samples/step_XXXXXX.png,
losses.csv, metrics.json (FID/KID at the end).
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.tokenizer import make_tokenizer
from models.diffusion import GaussianDiffusion, cfg_eps
from models.text_encoder import TextEncoder
from models.unet import UNet
from training.common import (amp_context, build_dataset, ema_update, evaluate_fid, load_latest, make_ema,
                             save_ckpt, save_grid)
from utils.config import load_config
from utils.seed import set_seed


# Exit code meaning "planned stop, start me again right away" (scripts/train_until_done.ps1 knows it).
RESTART_EXIT_CODE = 75


class RestartRequested(Exception):
    """Raised after an in-loop sample grid when cfg["restart_after_sample"] is set.

    Why: on an 8 GB laptop GPU training fills almost all memory. Sampling the grid inside the training
    process fragments it, part of it spills into (slow) system RAM, and training stays ~10-40% slower
    until the process restarts. So we save, exit, and let the watchdog start a fresh process (~1 min).
    """


# ---------------------------------------------------------------- small pure helpers (unit-tested)

def lr_at(step: int, base_lr: float, warmup: int) -> float:
    """Linear warm-up from ~0 to base_lr over `warmup` steps, then constant. A pure function of step,
    so resuming from a checkpoint gives exactly the same learning rate."""
    if warmup <= 0:
        return base_lr
    return base_lr * min(1.0, (step + 1) / warmup)


def ema_decay_at(step: int, max_decay: float) -> float:
    """EMA warm-up: early on the weights change fast, so average over a short window (decay 0.1, 0.17, ...);
    later the window grows until max_decay (0.9999 = roughly the last 10k steps)."""
    return min(max_decay, (1 + step) / (10 + step))


def drop_captions(token_ids: torch.Tensor, empty_ids: torch.Tensor, p: float, generator) -> torch.Tensor:
    """Replace each caption by the empty prompt with probability p (classifier-free guidance training).
    Returns a new tensor; the input is not modified."""
    drop = torch.rand(len(token_ids), generator=generator) < p
    out = token_ids.clone()
    out[drop] = empty_ids
    return out


def check_finite(loss: torch.Tensor, step: int) -> None:
    """Stop at once if the loss became NaN/inf: better than training on garbage all night."""
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss is {loss.item()} at step {step}; resume from the last checkpoint "
                                 f"with a lower lr or amp: false")


def build_diffusion_models(cfg: dict, tok):
    """The U-Net and the text encoder described by a config (used by training, generate.py and the demo)."""
    text = TextEncoder(tok.vocab_size, cfg["text_dim"], cfg["text_layers"], cfg["text_heads"], pad_id=tok.pad_id)
    unet = UNet(base_ch=cfg["base_ch"], ch_mult=tuple(cfg["ch_mult"]), num_res_blocks=cfg["num_res_blocks"],
                attn_res=tuple(cfg["attn_res"]), context_dim=cfg["text_dim"], heads=cfg["attn_heads"],
                dropout=cfg["dropout"], cond_mode=cfg["cond_mode"], img_size=cfg.get("img_size", 64))
    return unet, text


# ---------------------------------------------------------------- sampling (shared generator interface)

class DiffusionSampler:
    """Shared generator interface: sample(prompts, n, seed, guidance, steps) -> uint8 [len(prompts) * n, H, W, 3]."""

    def __init__(self, unet, text_encoder, diffusion: GaussianDiffusion, tokenizer, device):
        self.unet, self.text, self.tok, self.device = unet, text_encoder, tokenizer, device
        self.diffusion = diffusion.to(device)

    def _encode(self, prompts: list):
        ids = self.tok(prompts).to(self.device)
        tokens, pooled = self.text(ids)
        return tokens, TextEncoder.padding_mask(ids, self.tok.pad_id), pooled

    @torch.no_grad()
    def sample(self, prompts: list, n: int = 1, seed: int = 0, guidance: float = 3.0, steps: int = 50,
               batch: int = 64, callback=None, noise: torch.Tensor = None) -> np.ndarray:
        """callback: optional, passed to ddim_sample (called at every denoising jump, once per batch of images).
        noise: optional starting noise [len(prompts) * n, 3, H, W]; by default it is drawn from `seed`."""
        self.unet.eval()
        self.text.eval()
        all_prompts = [p for p in prompts for _ in range(n)]          # n images per prompt, grouped
        size = self.unet.img_size
        # Draw ALL starting noise at once from the seed: the same seed gives the same faces whatever the batch size.
        if noise is None:
            noise = torch.randn(len(all_prompts), 3, size, size, generator=torch.Generator("cpu").manual_seed(seed))
        uncond = self._encode([""])                                    # the empty prompt, for guidance
        out = []
        for i in range(0, len(all_prompts), batch):
            chunk = all_prompts[i:i + batch]
            cond = self._encode(chunk)
            if guidance == 1.0:                                        # plain conditional model: one pass per step
                def model_fn(x, t):
                    with amp_context(self.device):
                        return self.unet(x, t, *cond).float()
            else:                                                      # guidance: cond + uncond in ONE batch
                ctx = [torch.cat([c, u.expand(len(chunk), *u.shape[1:])]) for c, u in zip(cond, uncond)]

                def model_fn(x, t):
                    with amp_context(self.device):
                        eps = self.unet(torch.cat([x, x]), torch.cat([t, t]), *ctx).float()
                    eps_cond, eps_uncond = eps.chunk(2)
                    return cfg_eps(eps_cond, eps_uncond, guidance)
            img = self.diffusion.ddim_sample(model_fn, noise[i:i + batch].to(self.device), steps, callback)
            out.append(((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out)


# ---------------------------------------------------------------- training

def _infinite(loader):
    while True:
        yield from loader


def run_diffusion(cfg: dict) -> int:
    """Train (or resume) until cfg["steps"]; returns the step training started from."""
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_cfg = load_config(cfg["data_config"])
    tok = make_tokenizer(cfg.get("tokenizer", "clip"))
    train_ds = build_dataset(data_cfg, "train", tok)
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["num_workers"], pin_memory=device == "cuda",
                        persistent_workers=cfg["num_workers"] > 0)

    unet, text = build_diffusion_models(cfg, tok)
    unet, text = unet.to(device), text.to(device)
    nets = nn.ModuleDict({"unet": unet, "text": text})
    ema = nn.ModuleDict({"unet": make_ema(unet), "text": make_ema(text)})
    opt = torch.optim.AdamW(nets.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=cfg["weight_decay"])
    use_amp = bool(cfg["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)        # rescales the fp16 loss so gradients don't underflow
    diffusion = GaussianDiffusion(cfg["T"]).to(device)

    out = Path(cfg["out_dir"])
    start = step = load_latest(out, nets, ema, opt)
    if start:
        print(f"resumed from step {start}")
        set_seed(cfg["seed"] + start)           # new randomness (data order, noise) instead of replaying session 1
    sampler = DiffusionSampler(ema["unet"], ema["text"], diffusion, tok, device)
    empty_ids = tok([""])[0]
    drop_gen = torch.Generator().manual_seed(cfg["seed"] + start)   # caption dropout randomness
    out.mkdir(parents=True, exist_ok=True)
    new_log = start == 0 or not (out / "losses.csv").exists()
    log_f = open(out / "losses.csv", "w" if start == 0 else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "loss", "lr", "it_per_s"])

    batches, t0 = _infinite(loader), time.time()
    t_win, step_win = time.time(), step                             # speed measured over the last window
    nets.train()
    while step < cfg["steps"]:
        images, token_ids, _, _ = next(batches)
        token_ids = drop_captions(token_ids, empty_ids, cfg["p_uncond"], drop_gen)
        images, token_ids = images.to(device, non_blocking=True), token_ids.to(device, non_blocking=True)
        lr = lr_at(step, cfg["lr"], cfg["warmup"])
        for group in opt.param_groups:
            group["lr"] = lr

        with amp_context(device, use_amp):
            tokens, pooled = text(token_ids)
            mask = TextEncoder.padding_mask(token_ids, tok.pad_id)
            loss = diffusion.loss(lambda x, t: unet(x, t, tokens, mask, pooled), images)
        check_finite(loss, step)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)                                        # back to true gradient values before clipping
        torch.nn.utils.clip_grad_norm_(nets.parameters(), cfg["grad_clip"])
        scaler.step(opt)                                            # skipped automatically if a gradient is inf
        scaler.update()

        decay = ema_decay_at(step, cfg["ema_decay"])
        ema_update(ema["unet"], unet, decay)
        ema_update(ema["text"], text, decay)
        step += 1

        if step % 50 == 0 or step == cfg["steps"]:
            speed = (step - step_win) / max(time.time() - t_win, 1e-9)
            t_win, step_win = time.time(), step
            log.writerow([step, f"{loss.item():.5f}", f"{lr:.2e}", f"{speed:.2f}"])
            log_f.flush()
            if step % 200 == 0:
                eta_h = (cfg["steps"] - step) / max(speed, 1e-9) / 3600
                print(f"step {step}/{cfg['steps']}  loss {loss.item():.4f}  {speed:.2f} it/s  ETA {eta_h:.1f} h", flush=True)
        if step % cfg["sample_every"] == 0:
            grid = sampler.sample(cfg["sample_prompts"], n=8, seed=123, guidance=cfg["sample_guidance"],
                                  steps=cfg["sample_steps"], batch=cfg["sample_batch"])   # small: training memory is still in use
            if device == "cuda":
                torch.cuda.empty_cache()                                # give the sampling memory back to training
            save_grid(grid, len(cfg["sample_prompts"]), out / "samples" / f"step_{step:06d}.png")
        if step % cfg["ckpt_every"] == 0:
            save_ckpt(out / "last.pt", nets, ema, opt, step, cfg)
        if step in cfg.get("snapshot_steps", []):
            save_ckpt(out / f"step_{step:06d}.pt", nets, ema, opt, step, cfg)
        if cfg.get("restart_after_sample") and step % cfg["sample_every"] == 0 and step < cfg["steps"]:
            if step % cfg["ckpt_every"] != 0:
                save_ckpt(out / "last.pt", nets, ema, opt, step, cfg)
            log_f.close()
            print(f"step {step}: sample grid done, restarting for clean GPU memory", flush=True)
            raise RestartRequested(step)
    save_ckpt(out / "last.pt", nets, ema, opt, step, cfg)
    log_f.close()

    metrics = {"step": step, "train_seconds_this_session": round(time.time() - t0)}
    if cfg.get("fid_samples", 0) > 0:
        metrics.update(evaluate_fid(cfg, data_cfg, sampler, tok, device, batch=cfg["sample_batch"]))
        metrics.update({"guidance": 3.0, "ddim_steps": 50})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("metrics", metrics)
    return start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--fid_samples", type=int, default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    if a.max_steps:
        c["steps"] = a.max_steps
    if a.out_dir:
        c["out_dir"] = a.out_dir
    if a.fid_samples is not None:
        c["fid_samples"] = a.fid_samples
    try:
        run_diffusion(c)
    except RestartRequested:
        sys.exit(RESTART_EXIT_CODE)
