"""Final evaluation: does the generated face contain what the prompt asked for? (plus FID/KID and bias)

Protocol (same for every model):
  1. Take the first N test images. For each, write a template caption from its CelebA labels
     (data/captions.py) and record which attributes the caption REQUESTS (see `requested`).
  2. Generate one face per caption.
  3. FID/KID: the N generated faces vs. the same N real test faces.
  4. Attribute accuracy: our judge (ResNet-18, outputs/classifier/best.pt) checks every requested attribute.
     Only attributes the judge itself recognises with >= 90% test accuracy are scored. The same judge
     on the REAL test faces gives the ceiling ("how often can the judge confirm it at all").
  5. Compositional test: captions of test faces that show one of the 3 held-out pairs (never seen together
     in training); success = the judge finds BOTH attributes.
  6. Bias: M faces for the neutral prompt "a photo of a person" -> share judged Male / Young / Pale_Skin.

    python -m evaluation.evaluate [--n 2000] [--only main sweep ckpts gan comp neutral]
Results are appended to outputs/eval/results.json after every run (safe to interrupt).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from data.captions import template_caption
from data.celeba import ATTR_NAMES
from data.tokenizer import make_tokenizer
from evaluation.fid_kid import compute_fid_kid
from models.classifier import AttributeClassifier
from scripts.generate import load_sampler
from training.common import build_dataset
from utils.config import load_config

SCORED = ["Eyeglasses", "Bald", "Wearing_Hat", "Gray_Hair", "Goatee", "Mustache", "Bangs", "Blond_Hair",
          "Black_Hair", "Smiling"]                       # judge accuracy >= 90% on real test faces
HAIR = ["Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair"]
OUT = Path("outputs/eval")


def requested(labels: dict) -> dict:
    """Attributes the template caption is guaranteed to mention, with the value it asks for.
    Mirrors the rules of data/captions.py: gender always; hair colour only if exactly one is marked and not
    bald; facial hair only for men; bangs not when bald; every other scored attribute when it is 1."""
    req = {"Male": labels["Male"]}
    bald = labels["Bald"] == 1
    one_colour = sum(labels[h] for h in HAIR) == 1
    for a in SCORED:
        if labels[a] != 1:
            continue
        if a in HAIR and (bald or not one_colour):
            continue
        if a in ("Goatee", "Mustache") and labels["Male"] != 1:
            continue
        if a == "Bangs" and bald:
            continue
        req[a] = 1
    return req


class Judge:
    def __init__(self, device):
        ck = torch.load("outputs/classifier/best.pt", map_location="cpu", weights_only=False)
        self.net = AttributeClassifier(width=ck["width"]).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> np.ndarray:
        """uint8 [N,64,64,3] -> 0/1 predictions [N,40]."""
        out = []
        for i in range(0, len(imgs), 512):
            x = torch.from_numpy(imgs[i:i + 512]).to(self.device).permute(0, 3, 1, 2).float() / 127.5 - 1
            out.append((self.net(x).sigmoid() > 0.5).cpu().numpy())
        return np.concatenate(out).astype(np.int64)


def attr_scores(preds: np.ndarray, reqs: list) -> dict:
    col = {a: k for k, a in enumerate(ATTR_NAMES)}
    hits, tot = {}, {}
    for p, r in zip(preds, reqs):
        for a, v in r.items():
            key = a if a != "Male" else ("Male" if v == 1 else "Female")
            hits[key] = hits.get(key, 0) + int(p[col[a]] == v)
            tot[key] = tot.get(key, 0) + 1
    per = {a: hits[a] / tot[a] for a in tot}
    scored = [a for a in per if a not in ("Male", "Female")]
    return {"per_attr": per, "counts": tot,
            "mean_scored": float(np.mean([per[a] for a in scored])),
            "gender": (hits.get("Male", 0) + hits.get("Female", 0)) / (tot.get("Male", 0) + tot.get("Female", 0))}


def save_result(key: str, value: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res[key] = value
    path.write_text(json.dumps(res, indent=2))
    print(f"[{key}]", json.dumps({k: v for k, v in value.items() if k != "per_attr"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--neutral", type=int, default=1000)
    ap.add_argument("--only", nargs="*", default=["real", "main", "gan", "comp", "neutral", "sweep", "ckpts"])
    a = ap.parse_args()
    device = "cuda"
    data_cfg = load_config("configs/data.yaml")
    tok = make_tokenizer("clip")
    test = build_dataset(data_cfg, "test", tok)
    judge = Judge(device)

    # main prompt set: first N test faces, one template caption each
    ids = test.ids[:a.n]
    prompts, reqs = [], []
    for k, i in enumerate(ids):
        lab = test.label_dicts[i]
        prompts.append(template_caption(lab, random.Random(k)))
        reqs.append(requested(lab))
    real = np.stack([np.array(test.cache[p]) for p in test.cache_pos[:a.n]])
    (OUT / "prompts.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.json").write_text(json.dumps(prompts[:50], indent=1))

    # compositional set: test faces showing a held-out pair whose caption mentions BOTH attributes
    comp = []
    for k, i in enumerate(test.ids):
        lab = test.label_dicts[i]
        for pair in data_cfg["heldout_pairs"]:
            if lab[pair[0]] == 1 and lab[pair[1]] == 1:
                if "Sideburns" in pair and lab["Male"] != 1:
                    continue
                if "Blond_Hair" in pair and (sum(lab[h] for h in HAIR) != 1 or lab["Bald"] == 1):
                    continue
                comp.append((template_caption(lab, random.Random(10_000 + k)), tuple(pair), test.cache_pos[k]))

    def run(name, sampler, guidance=3.0):
        t0 = time.time()
        fake = sampler.sample(prompts, n=1, seed=0, guidance=guidance, steps=50, batch=64)
        res = compute_fid_kid(fake, real, device)
        res.update(attr_scores(judge(fake), reqs))
        res.update({"guidance": guidance, "seconds": round(time.time() - t0)})
        save_result(name, res)
        return fake

    def run_comp(name, sampler):
        col = {x: k for k, x in enumerate(ATTR_NAMES)}
        fake = sampler.sample([c[0] for c in comp], n=1, seed=1, guidance=3.0, steps=50, batch=64)
        realc = np.stack([np.array(test.cache[c[2]]) for c in comp])
        out = {}
        for tag, imgs in (("generated", fake), ("real", realc)):
            p = judge(imgs)
            for pair in data_cfg["heldout_pairs"]:
                rows = [j for j, c in enumerate(comp) if c[1] == tuple(pair)]
                both = np.mean([p[j, col[pair[0]]] == 1 and p[j, col[pair[1]]] == 1 for j in rows])
                out.setdefault(" + ".join(pair), {})[tag] = {"n": len(rows), "both": float(both),
                    pair[0]: float(np.mean([p[j, col[pair[0]]] for j in rows])),
                    pair[1]: float(np.mean([p[j, col[pair[1]]] for j in rows]))}
        save_result(name, {"pairs": out})

    run_dir = Path("outputs/diffusion")
    if "real" in a.only:                                   # the judge's ceiling on the same prompts
        save_result("real_test_faces", attr_scores(judge(real), reqs))
    diff = load_sampler(run_dir, device=device) if set(a.only) & {"main", "sweep", "comp", "neutral"} else None
    if "main" in a.only:
        run("diffusion_300k_w3", diff, 3.0)
    if "gan" in a.only:
        for tag, ck in (("gan_10k", "outputs/gan/step_010000.pt"), ("gan_30k", "outputs/gan/last.pt")):
            g = load_sampler("outputs/gan", device=device, ckpt=ck)
            run(tag, g)
            if "comp" in a.only and tag == "gan_10k":
                run_comp("comp_gan_10k", g)
    if "comp" in a.only:
        run_comp("comp_diffusion", diff)
    if "neutral" in a.only:
        col = {x: k for k, x in enumerate(ATTR_NAMES)}
        p = judge(diff.sample(["a photo of a person"], n=a.neutral, seed=7, guidance=3.0, steps=50, batch=64))
        save_result("neutral_person", {x: float(p[:, col[x]].mean()) for x in ("Male", "Young", "Pale_Skin", "Smiling", "Eyeglasses")})
    if "sweep" in a.only:
        for w in (1.0, 2.0, 5.0, 7.5):
            run(f"diffusion_300k_w{w:g}", diff, w)
    if "ckpts" in a.only:
        for s in (60000, 140000):
            run(f"diffusion_{s // 1000}k_w3", load_sampler(run_dir, device=device, ckpt=run_dir / f"step_{s:06d}.pt"))


if __name__ == "__main__":
    main()
