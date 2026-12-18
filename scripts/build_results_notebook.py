"""Generate notebooks/02_full_project.ipynb: the whole project in one executed notebook (data, models, training,
generation, comparison with the GAN, evaluation, bias, memorisation).

    python scripts/build_results_notebook.py
    jupyter nbconvert --to notebook --execute notebooks/02_full_project.ipynb --output 02_full_project_executed.ipynb

Like notebook 01, it is generated with nbformat so that it stays reviewable in git diffs. All the logic lives in the
repository's modules; the notebook calls them and shows the results. It needs the 64x64 data cache (see README) and
the trained weights from the GitHub release, unzipped into outputs/. About 5 minutes on an RTX 4070 Laptop GPU.
"""
from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text: str):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


# ----------------------------------------------------------------------------------------------------------------
md("""
# FaceCraft: Text-to-Face Generation Trained from Scratch
**CS495 Deep Learning, Fall 2026.** Team: Oussama Sfar, Ines Turki, Feriel Charrad, Yasmine Jedidi

A user types a description (*"a smiling young woman with blond hair and glasses"*) and our model generates a matching
64×64 face. The core model is a text-conditioned **diffusion U-Net** with a **Transformer text encoder**, both trained
from scratch; the baseline is a **conditional GAN**; a **ResNet-18 judge**, also trained by us, checks whether the
generated faces contain what the text asked for.

This notebook walks through the whole project with the trained models:

1. Data and captions
2. The models and their sizes
3. The diffusion process
4. Training curves
5. Generating faces: samples, denoising, guidance, attention maps
6. Diffusion vs. GAN on the same prompts
7. Evaluation: realism, text fidelity, unseen attribute pairs, guidance, checkpoints
8. The colour-tint bug and its fix
9. Bias: what "a person" means to the model
10. Memorisation check

The full write-up is in `report/main.pdf`. The training scripts are in `training/`; this notebook only uses the
trained weights (GitHub release v1.0, unzipped into `outputs/`).
""")

code("""
import os, sys, json, random
from pathlib import Path

REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from utils.config import load_config
from data.tokenizer import make_tokenizer
from training.common import build_dataset

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0); random.seed(0)
print("device:", device, "| torch", torch.__version__)


def show_row(images, titles=None, size=2.0, title_size=9):
    \"\"\"Show a list of uint8 [64,64,3] images side by side.\"\"\"
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size + (0.5 if titles else 0)))
    axes = np.atleast_1d(axes)
    for k, ax in enumerate(axes):
        ax.imshow(images[k]); ax.axis("off")
        if titles: ax.set_title(titles[k], fontsize=title_size)
    plt.tight_layout(); plt.show()


def show_grid(images, row_titles, col_titles=None, size=1.6):
    \"\"\"images[r][c] -> a grid with a label on the left of each row.\"\"\"
    R, C = len(images), len(images[0])
    fig, axes = plt.subplots(R, C, figsize=(size * C + 1.6, size * R), squeeze=False)
    for r in range(R):
        for c in range(C):
            ax = axes[r][c]; ax.imshow(images[r][c]); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if c == 0: ax.set_ylabel(row_titles[r], fontsize=8, rotation=0, ha="right", va="center", wrap=True)
            if r == 0 and col_titles: ax.set_title(col_titles[c], fontsize=9)
    plt.tight_layout(); plt.show()
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 1. Data and captions

Three datasets describe the **same** CelebA images: CelebA (202,599 faces, 40 yes/no attributes), CelebA-Dialog
(0-5 levels for bangs, glasses, beard, smile, age) and Face2Text (18,690 human descriptions). Images are centre-cropped
to 140×140, resized to 64×64 and cached once as a `uint8` array. Three attribute pairs are removed from the training
split so that we can later test whether the model combines concepts it never saw together.
""")

code("""
data_cfg = load_config("configs/data.yaml")
tok = make_tokenizer("clip")
train = build_dataset(data_cfg, "train", tok)
test = build_dataset(data_cfg, "test", tok)

print(f"training faces (after removing held-out pairs): {len(train):,}")
print(f"test faces: {len(test):,}")
print(f"training faces with a human description: {len(train.f2t):,}")
print("held-out pairs:", [" + ".join(p) for p in data_cfg["heldout_pairs"]])
""")

md("""
Every time an image is loaded, a new caption is drawn: the human description (probability 0.5 when one exists),
otherwise a degree-aware Dialog caption (0.3), otherwise a template sentence written from the labels. Here are a few
images with one caption of each kind.
""")

code("""
from data.captions import template_caption
from data.dialog import dialog_caption

rng = random.Random(3)
examples = [i for i in train.ids if i in train.f2t and train.dialog and i in train.dialog][:3]
for image_id in examples:
    k = train.ids.index(image_id)
    face = np.array(train.cache[train.cache_pos[k]])
    plt.figure(figsize=(1.6, 1.6)); plt.imshow(face); plt.axis("off"); plt.show()
    print("  template :", template_caption(train.label_dicts[image_id], rng))
    print("  dialog   :", dialog_caption(train.dialog[image_id], train.male[image_id], rng))
    print("  human    :", rng.choice(train.f2t[image_id]))

sources = [train.caption_for(i, rng)[1] for i in rng.sample(train.ids, 20000)]
print("\\ncaption mix over 20,000 draws:", pd.Series(sources).value_counts(normalize=True).round(3).to_dict())
""")

code("""
attrs = pd.DataFrame(train.attrs, columns=list(train.label_dicts[train.ids[0]].keys()))
print(f"men: {attrs.Male.mean():.1%} | young: {attrs.Young.mean():.1%} | pale skin: {attrs.Pale_Skin.mean():.1%} | smiling: {attrs.Smiling.mean():.1%}")
attrs.mean().sort_values().plot.barh(figsize=(6, 8), color="#2340c8", title="Share of training faces with each attribute")
plt.tight_layout(); plt.show()
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 2. The models

Every network is trained from random initialisation. The only pretrained parts are the tokenizer's vocabulary table
and the InceptionV3 network used inside FID/KID.
""")

code("""
from training.train_diffusion import build_diffusion_models
from models.text_encoder import TextEncoder
from models.gan import Generator, Discriminator
from models.classifier import AttributeClassifier

diff_cfg, gan_cfg = load_config("configs/diffusion.yaml"), load_config("configs/gan.yaml")
unet, text_enc = build_diffusion_models(diff_cfg, tok)
nets = {
    "Text encoder (diffusion)": text_enc,
    "U-Net": unet,
    "GAN generator": Generator(gan_cfg["z_dim"], gan_cfg["text_dim"], gan_cfg["ch"]),
    "GAN discriminator": Discriminator(gan_cfg["text_dim"], gan_cfg["ch"]),
    "GAN text encoder": TextEncoder(tok.vocab_size, gan_cfg["text_dim"], gan_cfg["text_layers"], gan_cfg["text_heads"]),
    "Judge (ResNet-18)": AttributeClassifier(width=64),
}
pd.DataFrame({"parameters (M)": {k: round(sum(p.numel() for p in m.parameters()) / 1e6, 1) for k, m in nets.items()}})
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 3. The diffusion process

The forward process mixes a clean image with Gaussian noise: $x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon$.
With the cosine schedule, $\\bar\\alpha_t$ goes from about 1 to about 0 over $T = 1000$ steps. The U-Net learns to
predict $\\epsilon$ from $x_t$, $t$ and the caption.
""")

code("""
from models.diffusion import GaussianDiffusion

diffusion = GaussianDiffusion(1000)
x0 = torch.from_numpy(np.array(test.cache[test.cache_pos[0]])).permute(2, 0, 1).float()[None] / 127.5 - 1
ts = [0, 100, 250, 400, 550, 700, 850, 999]
noisy = []
for t in ts:
    xt = diffusion.q_sample(x0, torch.tensor([t]), torch.randn(x0.shape, generator=torch.Generator().manual_seed(0)))
    noisy.append(((xt[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).byte().numpy())
show_row(noisy, [f"t={t}\\nᾱ={diffusion.alphas_cumprod[t]:.3f}" for t in ts], size=1.5)
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 4. Training curves

The diffusion model trained for 300,000 steps of batch 32 (about 39 hours on an RTX 4070 Laptop GPU). Its loss stops
changing early, although the samples keep improving (Section 7): the loss averages over all noise levels, and at high
noise most of the error cannot be removed. The GAN losses show the discriminator winning more and more after about 6k
generator steps, which is when the GAN starts to collapse.
""")

code("""
d = pd.read_csv("outputs/diffusion/losses.csv").drop_duplicates("step", keep="last")
g = pd.read_csv("outputs/gan/losses.csv").drop_duplicates("step", keep="last")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.5))
a1.plot(d.step / 1000, d.loss.rolling(40).mean(), color="#2340c8"); a1.set_yscale("log")
a1.set(title="Diffusion: noise-prediction loss", xlabel="step (thousands)")
a2.plot(g.step / 1000, g.loss_D.rolling(20).mean(), label="discriminator")
a2.plot(g.step / 1000, g.loss_G.rolling(20).mean(), "--", label="generator")
a2.set(title="GAN: hinge losses", xlabel="generator step (thousands)"); a2.legend()
plt.tight_layout(); plt.show()

window = lambda a, b: d[(d.step > a) & (d.step <= b)].loss.mean()
print(f"mean loss around step 60k: {window(55_000, 60_000):.4f} | at the end: {window(295_000, 300_000):.4f}")
print(f"training time from the log: {(50 / d.it_per_s).sum() / 3600:.1f} h")

judge = json.load(open("outputs/classifier/metrics.json"))
print(f"judge: mean test accuracy {judge['mean_acc']:.1%} (always guessing the majority label: {judge['majority_baseline_mean_acc']:.1%})")
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 5. Generating faces

Sampling starts from pure noise and runs 50 DDIM steps. Each step evaluates the U-Net with and without the prompt and
combines the two with classifier-free guidance ($w = 3$).
""")

code("""
from demo.inference import FaceCraftDemo, spotlight, upscale

demo = FaceCraftDemo.load("outputs/diffusion", device=device)
prompts = ["a smiling young woman with blond hair", "an elderly man with a full, bushy beard",
           "a young man with black hair and thick-framed glasses", "a bald older man",
           "a woman with long bangs and heavy makeup", "a middle-aged man with gray hair wearing a hat"]
faces = [demo.generate(p, n=4, seed=11) for p in prompts]
show_grid(faces, prompts)
""")

md("""
**A face forming.** The top row is the image being denoised at steps 0, 10, 20, 30, 40 and 49; the bottom row is the
model's current guess of the final face at the same steps. The large shapes are decided early, details at the end.
""")

code("""
frames = demo.denoise("an old man with gray hair and a beard", n=1, seed=3)
idx = [0, 10, 20, 30, 40, 49]
show_grid([[frames[i]["noisy"][0] for i in idx], [frames[i]["guess"][0] for i in idx]],
          ["noisy image", "guess of the result"], [f"step {i}" for i in idx])
""")

md("""
**Guidance.** The same face (same seed) at different guidance scales: with $w = 1$ the prompt is followed weakly; larger
$w$ makes the named attributes stronger, until colours become exaggerated.
""")

code("""
sweep = demo.guidance_sweep("an elderly man with a full, bushy beard", seed=5, scales=(1, 2, 3, 5, 7.5))
show_row([img for _, img in sweep], [f"w = {w}" for w, _ in sweep], size=2.0)
""")

md("""
**Where each word acts.** Cross-attention weights, averaged over heads, layers and steps, give one map per word.
Nobody told the model where on a face each attribute lives; it learned it from (image, caption) pairs alone.
""")

code("""
face, words, maps = demo.attention("a smiling young woman with blond hair and glasses", 3.0, 50, 4, 0)
keep = [w for w in ["smiling", "blond", "glasses"] if w in words]
show_row([upscale(face, 256)] + [spotlight(face, maps[words.index(w)], 256) for w in keep],
         ["generated face"] + [f'"{w}"' for w in keep], size=2.6)
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 6. Diffusion vs. GAN on the same prompts

Same prompts and seeds for the diffusion model and two GAN checkpoints (10k and 30k generator steps).
""")

code("""
from scripts.generate import load_sampler

cmp_prompts = ["a smiling young woman with blond hair and glasses", "an older man with gray hair and a beard",
               "a young man with black hair and a mustache", "a woman with wavy brown hair and bangs, wearing lipstick"]
models = {"Diffusion": demo.sampler,
          "GAN 10k": load_sampler("outputs/gan", device=device, ckpt="outputs/gan/step_010000.pt"),
          "GAN 30k": load_sampler("outputs/gan", device=device, ckpt="outputs/gan/last.pt")}
for name, sampler in models.items():
    imgs = sampler.sample(cmp_prompts, n=4, seed=3, guidance=3.0, steps=50)
    print(name)
    show_grid([list(imgs[4 * r:4 * r + 4]) for r in range(len(cmp_prompts))], cmp_prompts, size=1.3)
""")

md("""
The diffusion model shows every requested attribute. The GAN at 10k turns the older man into young, mostly feminine
faces and never draws the mustache. At 30k it gets gender and age right but repeats nearly the same face with the same
colour cast: partial mode collapse.
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 7. Evaluation

**Live check.** First, the judge applied to a small number of fresh samples, to show how the measurement works: one
template caption per test image, one generated face per caption, and the judge checks each requested attribute.
""")

code("""
from evaluation.evaluate import Judge, requested, attr_scores

judge_net = Judge(device)
n = 200
caps, reqs = [], []
for k, i in enumerate(test.ids[:n]):
    caps.append(template_caption(test.label_dicts[i], random.Random(k)))
    reqs.append(requested(test.label_dicts[i]))
print("example caption:", caps[0], "| requested:", reqs[0])

live = {}
for name, sampler in models.items():
    fake = sampler.sample(caps, n=1, seed=0, guidance=3.0, steps=50)
    live[name] = attr_scores(judge_net(fake), reqs)
real = np.stack([np.array(test.cache[p]) for p in test.cache_pos[:n]])
live["Real faces"] = attr_scores(judge_net(real), reqs)
pd.DataFrame({k: {"requested attributes found (%)": round(100 * v["mean_scored"], 1),
                  "gender correct (%)": round(100 * v["gender"], 1)} for k, v in live.items()}).T
""")

md("""
**Full results.** The numbers in the report come from `evaluation/evaluate.py` (1,000 captions per model; FID/KID from
5,000 samples at the end of each training run). They are loaded here from `outputs/eval/results.json` and the
`metrics.json` files.
""")

code("""
R = json.load(open("outputs/eval/results.json"))
m_diff = json.load(open("outputs/diffusion/metrics.json"))
m_g10 = json.load(open("outputs/gan/metrics_step010000.json"))
m_g30 = json.load(open("outputs/gan/metrics.json"))
pd.DataFrame({
    "FID (5k)": [m_g10["fid"], m_g30["fid"], m_diff["fid"]],
    "KID": [m_g10["kid_mean"], m_g30["kid_mean"], m_diff["kid_mean"]],
    "attributes found (%)": [100 * R[k]["mean_scored"] for k in ["gan_10k", "gan_30k", "diffusion_300k_w3"]],
    "gender correct (%)": [100 * R[k]["gender"] for k in ["gan_10k", "gan_30k", "diffusion_300k_w3"]],
}, index=["GAN 10k", "GAN 30k", "Diffusion"]).round(3)
""")

code("""
cols = {"Real faces": "real_test_faces", "GAN 10k": "gan_10k", "GAN 30k": "gan_30k", "Diffusion": "diffusion_300k_w3"}
per_attr = pd.DataFrame({c: {a: round(100 * v, 1) for a, v in R[k]["per_attr"].items()} for c, k in cols.items()})
per_attr["#captions"] = pd.Series(R["diffusion_300k_w3"]["counts"])
per_attr.sort_values("#captions", ascending=False)
""")

md("""
**Unseen combinations.** For each held-out pair, the share of faces where the judge finds **both** attributes. No
generator saw these combinations during training.
""")

code("""
rows = {}
for pair, v in R["comp_diffusion"]["pairs"].items():
    rows[pair] = {"#captions": v["generated"]["n"], "Real faces": 100 * v["real"]["both"],
                  "GAN 10k": 100 * R["comp_gan_10k"]["pairs"][pair]["generated"]["both"],
                  "Diffusion": 100 * v["generated"]["both"]}
pd.DataFrame(rows).T.round(1)
""")

md("""
**Guidance scale and checkpoints** (FID on 1,000 samples, so higher than the 5,000-sample values above). Fidelity
peaks at $w = 3$ while FID keeps getting worse, so larger $w$ only costs realism. The model keeps improving between
60k and 300k steps although the loss does not move.
""")

code("""
keys = {"w=1": "diffusion_300k_w1", "w=2": "diffusion_300k_w2", "w=3": "diffusion_300k_w3", "w=5": "diffusion_300k_w5",
        "w=7.5": "diffusion_300k_w7.5", "60k steps": "diffusion_60k_w3", "140k steps": "diffusion_140k_w3"}
table = pd.DataFrame({k: {"FID-1k": R[v]["fid"], "attributes found (%)": 100 * R[v]["mean_scored"]} for k, v in keys.items()}).round(1)
display(table)

ws = [1, 2, 3, 5, 7.5]
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot([R[f"diffusion_300k_w{w:g}"]["fid"] for w in ws], [100 * R[f"diffusion_300k_w{w:g}"]["mean_scored"] for w in ws], "o-")
for w in ws:
    ax.annotate(f"w={w:g}", (R[f"diffusion_300k_w{w:g}"]["fid"], 100 * R[f"diffusion_300k_w{w:g}"]["mean_scored"]),
                textcoords="offset points", xytext=(5, -10))
ax.set(xlabel="FID-1k (lower is better)", ylabel="attributes found (%)", title="Guidance: realism vs. fidelity")
plt.tight_layout(); plt.show()
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 8. The colour-tint bug

Early samples had strong colour casts. The cause was one sampling step: DDIM started at $t = 999$, where
$\\bar\\alpha_t \\approx 2\\times10^{-9}$, so estimating the clean image divides the prediction error by
$\\sqrt{\\bar\\alpha_t}$, about 20,000 times amplification. Starting one spacing lower ($t = 979$) fixes it without
retraining. Below, the 60k checkpoint with both schedules, same noise.
""")

code("""
s60 = load_sampler("outputs/diffusion", device=device, ckpt="outputs/diffusion/step_060000.pt")
tint_prompts = ["a smiling young woman with blond hair", "an older man with gray hair and a beard",
                "a young man with black hair and glasses"]
fixed = s60.sample(tint_prompts, n=1, seed=123)
print("fixed schedule starts at t =", int(s60.diffusion.ddim_timesteps(50)[0]))
s60.diffusion.ddim_timesteps = lambda steps: torch.linspace(999, 0, steps).round().long()   # the old schedule
old = s60.sample(tint_prompts, n=1, seed=123)
for name, a in (("bar alpha at t=999", 999), ("bar alpha at t=979", 979)):
    print(f"{name}: {float(s60.diffusion.alphas_cumprod[a]):.2e}  -> error amplification x{1 / float(s60.diffusion.alphas_cumprod[a]) ** 0.5:,.0f}")
show_grid([[old[r], fixed[r]] for r in range(3)], tint_prompts, ["start t = 999 (old)", "start t = 979 (fixed)"], size=1.8)
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 9. Bias: what "a person" means to the model

We expected the neutral prompt to reproduce the training data. It does not: the faces are almost all young men.
Our templates always name a gender, and "person" appears in only 93 of the 18,690 human descriptions, so the model
ties the word to the few unusual images where it appears.
""")

code("""
neutral = demo.generate("a photo of a person", n=16, seed=21)
show_grid([list(neutral[:8]), list(neutral[8:])], ["", ""], size=1.3)
nb = R["neutral_person"]
print(f"judge on 1,000 samples: men {nb['Male']:.1%} (training {attrs.Male.mean():.1%}), "
      f"young {nb['Young']:.1%} ({attrs.Young.mean():.1%}), pale skin {nb['Pale_Skin']:.1%} ({attrs.Pale_Skin.mean():.1%}), "
      f"smiling {nb['Smiling']:.1%} ({attrs.Smiling.mean():.1%})")
""")

# ----------------------------------------------------------------------------------------------------------------
md("""
## 10. Memorisation check

Does the model copy training faces? For a few generated faces we search all training images for the closest one in
pixel space (both downsampled to 32×32). A copy would have a distance close to 0.
""")

code("""
queries = np.stack([faces[r][0] for r in range(len(prompts))])
down = lambda a: torch.from_numpy(a.astype(np.float32)).reshape(len(a), 32, 2, 32, 2, 3).mean((2, 4)).reshape(len(a), -1)
q = down(queries).to(device)
best_d, best_i = torch.full((len(q),), float("inf"), device=device), torch.zeros(len(q), dtype=torch.long, device=device)
for s in range(0, len(train), 8192):
    chunk = np.sort(train.cache_pos[s:s + 8192])
    x = down(np.array(train.cache[chunk])).to(device)
    dist = torch.cdist(q, x).pow(2) / x.shape[1]          # mean squared pixel difference
    d_min, j = dist.min(1)
    better = d_min < best_d
    best_d[better], best_i[better] = d_min[better], torch.as_tensor(chunk, device=device)[j][better]
nearest = [np.array(train.cache[int(i)]) for i in best_i.cpu()]
show_grid([list(queries), nearest], ["generated", "nearest\\ntraining face"],
          [f"RMSE {v:.0f}" for v in best_d.sqrt().cpu().numpy()], size=1.6)
""")

md("""
The nearest training faces share pose or details (white hair, sunglasses, a hat) but are different people, at
pixel distances far from zero. This simple test would miss shifted or flipped copies; a feature-space search would be
stronger.

## Conclusion

A text-to-face diffusion model trained entirely from scratch on one laptop GPU beats a conditional GAN on realism
(FID 11.7 against 48.7), on text fidelity (92.6% of requested attributes against 27.9%) and on attribute combinations
never seen in training (67% to 78% against at most 2%). Its cross-attention maps show that it learned where each word
acts on the face. Its main weaknesses are the 64×64 resolution, a vocabulary limited to the words in our captions,
and the demographic and wording biases of CelebA and of our captions.
""")

# ----------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = Path(__file__).resolve().parents[1] / "notebooks" / "02_full_project.ipynb"
    nbf.write(nb, out)
    print("wrote", out, f"({len(CELLS)} cells)")
