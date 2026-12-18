"""Build every data-driven figure of the report (CPU only, so it can run while a model trains on the GPU).

    set CUDA_VISIBLE_DEVICES=   (empty)    then    python report/make_figures.py [--only name ...]

Figures (written to report/figures/):
  teaser.pdf            six prompts -> six faces from the final diffusion model
  forward_process.pdf   one real face noised to t = 0 ... 999 (the forward diffusion process)
  data_examples.pdf     three training faces, each with its template / CelebA-Dialog / Face2Text caption
  attr_freq.pdf         how often each of the 40 CelebA attributes is present in the training split
  judge_acc.pdf         the attribute classifier ("judge") vs. always guessing the majority label
  loss_curves.pdf       diffusion training loss and GAN losses
  progress.pdf          the same prompt and the same starting noise at several training steps
  guidance.pdf          one face at guidance w = 1, 2, 3, 5, 7.5 (same noise)
  neutral.pdf           16 faces for the neutral prompt "a photo of a person" (bias check)
  nearest.pdf           generated faces next to their nearest training image (memorisation check)
"""
import argparse
import csv
import random
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.celeba import ATTR_NAMES, load_celeba_metadata          # noqa: E402
from data.captions import EXCLUDED, template_caption               # noqa: E402
from data.dialog import dialog_caption, load_dialog_levels         # noqa: E402
from data.face2text import load_face2text                          # noqa: E402
from data.preprocess import load_cache                             # noqa: E402
from models.diffusion import GaussianDiffusion                     # noqa: E402
from utils.config import load_config                               # noqa: E402

OUT = ROOT / "report" / "figures"
NAVY, BLUE, GREY = "#10206a", "#2340c8", "#9aa1b2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})

TEASER = ["a smiling young woman with blond hair",
          "an elderly man with a full, bushy beard",
          "a young man with black hair and thick-framed glasses",
          "a bald older man",
          "a woman with long bangs and heavy makeup",
          "a middle-aged man with gray hair wearing a hat"]


def data_cfg():
    return load_config(ROOT / "configs" / "data.yaml")


_sampler = None


def up(img, factor=4):
    """64x64 uint8 face -> 256x256, smooth (Lanczos) so it prints sharp instead of blocky/blurry."""
    from PIL import Image
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    return np.array(im.resize((im.width * factor, im.height * factor), Image.LANCZOS))


def cached(name, make):
    """Generated images are saved once (report/figures/cache/<name>.npy) so re-plotting is instant."""
    path = OUT / "cache" / f"{name}.npy"
    if path.exists():
        return np.load(path)
    arr = np.asarray(make())
    path.parent.mkdir(exist_ok=True)
    np.save(path, arr)
    return arr


def diffusion():
    global _sampler
    if _sampler is None:
        from scripts.generate import load_sampler
        _sampler = load_sampler(ROOT / "outputs" / "diffusion", device="cpu")
    return _sampler


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("saved", name)


def face_row(images, labels, name, width=1.75, fontsize=7.5, wrap=19, cols=None):
    n = len(images)
    cols = cols or n
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, (width + 0.55) * rows))
    for ax in np.atleast_1d(axes).flat[n:]:
        ax.set_axis_off()
    for ax, img, lab in zip(np.atleast_1d(axes).flat, images, labels):
        ax.imshow(up(img))
        ax.set_axis_off()
        ax.text(0.5, -0.04, "\n".join(w for line in lab.split("\n") for w in textwrap.wrap(line, wrap)), fontsize=fontsize, color=NAVY,
                ha="center", va="top", transform=ax.transAxes, linespacing=1.3)
    fig.subplots_adjust(wspace=0.06, hspace=0.32)
    save(fig, name)


# ---------------------------------------------------------------------------------------------------------
def fig_teaser():
    cached = OUT / "teaser_faces.npy"                             # reused by the nearest-neighbour figure
    if cached.exists():
        imgs = np.load(cached)
    else:
        imgs = diffusion().sample(TEASER, n=1, seed=11, guidance=3.0, steps=50)
        np.save(cached, imgs)
    face_row(list(imgs), TEASER, "teaser.pdf", width=2.4, fontsize=9, wrap=26, cols=3)


def fig_forward():
    cfg = data_cfg()
    meta = load_celeba_metadata(cfg["celeba_root"])
    cache, ids = load_cache(cfg["cache_path"])
    pos = {i: k for k, i in enumerate(ids)}
    test_ids = [i for i in meta.index[meta["split"] == "test"] if i in pos]
    x0 = torch.from_numpy(np.array(cache[pos[test_ids[7]]])).permute(2, 0, 1).float()[None] / 127.5 - 1
    diff = GaussianDiffusion(1000)
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0))
    ts = [0, 100, 250, 400, 550, 700, 850, 999]
    imgs, labels = [], []
    for t in ts:
        xt = diff.q_sample(x0, torch.tensor([t]), noise)
        imgs.append(((xt[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy())
        labels.append(f"t = {t}\nᾱ = {diff.alphas_cumprod[t].item():.3f}")
    face_row(imgs, labels, "forward_process.pdf", width=1.8, fontsize=9, cols=4)


def fig_data_examples():
    cfg = data_cfg()
    meta = load_celeba_metadata(cfg["celeba_root"])
    cache, ids = load_cache(cfg["cache_path"])
    pos = {i: k for k, i in enumerate(ids)}
    import glob
    f2t = load_face2text(sorted(glob.glob(str(Path(cfg["face2text_dir"]) / "clean_*.json"))))
    dialog = load_dialog_levels(cfg["dialog_labels"])
    rng = random.Random(4)
    cands = [i for i in meta.index[meta["split"] == "train"] if i in f2t and i in dialog.index and i in pos]
    chosen = rng.sample(cands, 3)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.3), gridspec_kw={"width_ratios": [1.45, 3.4]})
    for r, image_id in enumerate(chosen):
        row = meta.loc[image_id]
        male = row["Male"] == 1
        caps = [("Template", template_caption(row[ATTR_NAMES].to_dict(), rng)),
                ("Dialog", dialog_caption(dialog.loc[image_id].to_dict(), male, rng)),
                ("Human (Face2Text)", f2t[image_id][0])]
        axes[r, 0].imshow(up(np.array(cache[pos[image_id]])))
        axes[r, 0].set_aspect("equal")
        axes[r, 0].set_axis_off()
        ax = axes[r, 1]
        ax.set_axis_off()
        y = 0.97
        for label, text in caps:
            wrapped = textwrap.wrap(text, 62)[:3]
            ax.text(0.02, y, label, fontsize=8.5, color=BLUE, weight="bold", va="top", transform=ax.transAxes)
            ax.text(0.02, y - 0.085, "\n".join(wrapped), fontsize=8.5, color="#222", va="top", transform=ax.transAxes)
            y -= 0.115 + 0.085 * len(wrapped)
    fig.subplots_adjust(wspace=0.03, hspace=0.08)
    save(fig, "data_examples.pdf")


def fig_attr_freq():
    meta = load_celeba_metadata(data_cfg()["celeba_root"])
    freq = meta[meta["split"] == "train"][ATTR_NAMES].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    colors = [GREY if a in EXCLUDED else BLUE for a in freq.index]
    ax.bar(range(len(freq)), freq.values * 100, color=colors, width=0.75)
    ax.set_xticks(range(len(freq)))
    ax.set_xticklabels([a.replace("_", " ") for a in freq.index], rotation=70, ha="right", fontsize=6.5)
    ax.set_ylabel("% of training images")
    ax.set_xlim(-0.7, len(freq) - 0.3)
    save(fig, "attr_freq.pdf")


def fig_judge():
    import json
    m = json.loads((ROOT / "outputs" / "classifier" / "metrics.json").read_text())
    acc, base = m["per_attr_acc"], m["majority_baseline_per_attr"]
    order = sorted(acc, key=lambda a: acc[a])
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    x = np.arange(len(order))
    ax.bar(x, [base[a] * 100 for a in order], color="#d3d7de", width=0.8, label="majority label")
    ax.scatter(x, [acc[a] * 100 for a in order], color=BLUE, s=10, zorder=3, label="our judge (ResNet-18)")
    ax.axhline(90, color=NAVY, lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", " ") for a in order], rotation=70, ha="right", fontsize=6.5)
    ax.set_ylim(40, 101)
    ax.set_ylabel("test accuracy (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_xlim(-0.7, len(order) - 0.3)
    save(fig, "judge_acc.pdf")


def _read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _smooth(y, k):
    return np.convolve(y, np.ones(k) / k, mode="valid")


def fig_losses():
    d = _read(ROOT / "outputs" / "diffusion" / "losses.csv")
    g = _read(ROOT / "outputs" / "gan" / "losses.csv")
    with plt.rc_context({"font.size": 11}):                     # larger text: this figure is printed full width
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
        k = 40
        a1.plot(d["step"][k - 1:] / 1000, _smooth(d["loss"], k), color=BLUE, lw=1.2)
        a1.set_yscale("log")
        a1.set_xlabel("training step (thousands)")
        a1.set_ylabel(r"$\|\epsilon-\hat\epsilon\|^2$ (log scale)")
        a1.set_title("Diffusion: noise-prediction loss", fontsize=12, color=NAVY)
        k = 20
        a2.plot(g["step"][k - 1:] / 1000, _smooth(g["loss_D"], k), color=NAVY, lw=1.2, label="discriminator")
        a2.plot(g["step"][k - 1:] / 1000, _smooth(g["loss_G"], k), color=BLUE, lw=1.2, ls="--", label="generator")
        a2.set_xlabel("generator step (thousands)")
        a2.set_title("GAN: hinge losses", fontsize=12, color=NAVY)
        a2.legend(frameon=False, fontsize=10)
        fig.tight_layout()
    save(fig, "loss_curves.pdf")


def _grid(images, row_labels, col_labels, name, cell=1.3):
    """images[r][c] -> a labelled grid figure."""
    R, C = len(images), len(images[0])
    fig, axes = plt.subplots(R, C, figsize=(cell * C + 0.6, cell * R + 0.25), squeeze=False)
    for r in range(R):
        for c in range(C):
            ax = axes[r, c]
            ax.imshow(up(images[r][c]))
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(col_labels[c], fontsize=8, color=NAVY)
        axes[r, 0].set_ylabel(row_labels[r], fontsize=8, color=NAVY)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, name)


PROGRESS_PROMPTS = ["a smiling young woman with blond hair", "an older man with gray hair and a beard",
                    "a young man with black hair and glasses"]
PROGRESS_TAGS = ["blond woman", "gray-haired man", "man, glasses"]          # short row labels


def fig_progress():
    """Same prompts and same starting noise, sampled (with the fixed sampler) from three saved checkpoints."""
    from scripts.generate import load_sampler
    run = ROOT / "outputs" / "diffusion"
    ckpts = [("step 60k", run / "step_060000.pt"), ("step 140k", run / "step_140000.pt"), ("step 300k", run / "last.pt")]
    cols = [cached(f"progress_{k}", lambda p=p: load_sampler(run, device="cpu", ckpt=p).sample(PROGRESS_PROMPTS, n=1, seed=123)) for k, (_, p) in enumerate(ckpts)]
    images = [[cols[c][r] for c in range(len(ckpts))] for r in range(len(PROGRESS_PROMPTS))]
    _grid(images, PROGRESS_TAGS, [lab for lab, _ in ckpts], "progress.pdf")


def fig_tint():
    """The DDIM start-step bug: first jump from t = 999 (alpha_bar ~ 2e-9) vs. from t = 979, same model and noise."""
    from scripts.generate import load_sampler

    def make():
        s = load_sampler(ROOT / "outputs" / "diffusion", device="cpu", ckpt=ROOT / "outputs" / "diffusion" / "step_060000.pt")
        fixed = s.sample(PROGRESS_PROMPTS, n=1, seed=123)
        s.diffusion.ddim_timesteps = lambda steps: torch.linspace(s.diffusion.T - 1, 0, steps).round().long()
        return np.stack([s.sample(PROGRESS_PROMPTS, n=1, seed=123), fixed])
    old, fixed = cached("tint", make)
    images = [[old[r], fixed[r]] for r in range(len(PROGRESS_PROMPTS))]
    _grid(images, PROGRESS_TAGS, ["t = 999 (old)", "t = 979 (fixed)"], "tint.pdf")


def fig_guidance():
    prompts = ["a young man with black hair and thick-framed glasses", "an elderly man with a full, bushy beard"]
    ws = [1.0, 2.0, 3.0, 5.0, 7.5]
    fig, axes = plt.subplots(len(prompts), len(ws), figsize=(1.45 * len(ws), 1.45 * len(prompts) + 0.3))
    for r, p in enumerate(prompts):
        for c, w in enumerate(ws):
            img = cached(f"guidance_{r}_{w:g}", lambda: diffusion().sample([p], n=1, seed=5, guidance=w, steps=50))[0]
            axes[r, c].imshow(up(img))
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            for sp in axes[r, c].spines.values():
                sp.set_visible(False)
            if r == 0:
                axes[r, c].set_title(f"w = {w:g}", fontsize=8, color=NAVY)
        axes[r, 0].set_ylabel(["glasses", "bushy beard"][r], fontsize=8, color=NAVY)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "guidance.pdf")


def fig_neutral():
    imgs = cached("neutral", lambda: diffusion().sample(["a photo of a person"], n=16, seed=21, guidance=3.0, steps=50))
    fig, axes = plt.subplots(2, 8, figsize=(7.2, 1.9))
    for ax, img in zip(axes.flat, imgs):
        ax.imshow(up(img))
        ax.set_axis_off()
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "neutral.pdf")


def fig_nearest():
    """For each teaser face, the closest training image in pixel space (32x32, L2). Looks for copying."""
    cfg = data_cfg()
    meta = load_celeba_metadata(cfg["celeba_root"])
    cache, ids = load_cache(cfg["cache_path"])
    pos = {i: k for k, i in enumerate(ids)}
    train_pos = np.array([pos[i] for i in meta.index[meta["split"] == "train"] if i in pos])
    fake = np.load(OUT / "teaser_faces.npy").astype(np.float32)
    down = lambda a: a.reshape(a.shape[0], 32, 2, 32, 2, 3).mean((2, 4)).reshape(a.shape[0], -1)
    q = down(fake)
    nn_cache = OUT / "cache" / "nearest.npz"
    if nn_cache.exists():
        z = np.load(nn_cache); best_d, best_i = z["d"], z["i"]
    else:
      best_d = np.full(len(q), np.inf)
      best_i = np.zeros(len(q), dtype=np.int64)
      for s in range(0, len(train_pos), 8192):
          chunk = train_pos[s:s + 8192]
          x = down(np.array(cache[np.sort(chunk)]).astype(np.float32))
          order = np.sort(chunk)
          d = ((q[:, None, :] - x[None]) ** 2).mean(-1)
          j = d.argmin(1)
          better = d[np.arange(len(q)), j] < best_d
          best_d[better] = d[np.arange(len(q)), j][better]
          best_i[better] = order[j][better]
      (OUT / "cache").mkdir(exist_ok=True)
      np.savez(nn_cache, d=best_d, i=best_i)
    fig, axes = plt.subplots(2, len(q), figsize=(1.2 * len(q), 2.6))
    for c in range(len(q)):
        axes[0, c].imshow(up(fake[c]))
        axes[1, c].imshow(up(np.array(cache[best_i[c]])))
        axes[1, c].set_title(f"RMSE {np.sqrt(best_d[c]):.0f}", fontsize=7, color=NAVY, y=-0.2)
        for r in range(2):
            axes[r, c].set_axis_off()
    axes[0, 0].text(-30, 128, "generated", rotation=90, va="center", ha="right", fontsize=7, color=NAVY)
    axes[1, 0].text(-30, 128, "nearest\ntraining", rotation=90, va="center", ha="right", fontsize=7, color=NAVY)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "nearest.pdf")
    print("nearest-neighbour RMSE (0-255 scale):", np.sqrt(best_d).round(1).tolist())


def fig_compare():
    """The same-prompt comparison grids (5 samples each), cropped to 3 samples per prompt and upscaled 4x."""
    from PIL import Image
    for name in ("cmp_diffusion", "cmp_gan", "cmp_gan30"):
        grid = np.array(Image.open(OUT / f"{name}.png"))[:, :3 * 64]
        Image.fromarray(grid).resize((grid.shape[1] * 4, grid.shape[0] * 4), Image.LANCZOS).save(OUT / f"{name}_3.png")
        print("saved", f"{name}_3.png")


FIGS = {"teaser": fig_teaser, "forward": fig_forward, "data": fig_data_examples, "attr": fig_attr_freq,
        "judge": fig_judge, "losses": fig_losses, "progress": fig_progress, "tint": fig_tint, "guidance": fig_guidance,
        "neutral": fig_neutral, "nearest": fig_nearest, "compare": fig_compare}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    args = ap.parse_args()
    torch.set_num_threads(8)
    for name in args.only:
        FIGS[name]()
