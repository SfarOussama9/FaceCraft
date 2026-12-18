# FaceCraft

**Text-to-face generation with models trained entirely from scratch.**
Type *"a smiling young woman with blond hair"* and get a matching 64×64 face.

CS495 Deep Learning, Fall 2026, MedTech, South Mediterranean University. Theme: Generative AI & Intelligent Language Systems.
Team: **Oussama Sfar, Ines Turki, Feriel Charrad, Yasmine Jedidi**

📄 **Final report:** [`report/main.pdf`](report/main.pdf) &nbsp;·&nbsp; 📓 **Full project notebook (executed):** [`notebooks/02_full_project_executed.ipynb`](notebooks/02_full_project_executed.ipynb) &nbsp;·&nbsp; 📦 **Trained weights:** [Release v1.0](https://github.com/SfarOussama9/FaceCraft/releases/tag/v1.0)

![pipeline](docs/images/pipeline.png)

## What it is

| Component | What it does |
|---|---|
| **Diffusion model** (core) | 41.4M-parameter U-Net with self- and cross-attention at 16×16 and 8×8, trained with the DDPM loss (cosine schedule, T = 1000), sampled with DDIM (50 steps) and classifier-free guidance (w = 3) |
| **Text encoder** | 6-layer Transformer (width 512, 8 heads, 44.3M parameters) trained jointly with the U-Net; only the CLIP tokenizer's vocabulary table is reused |
| **GAN baseline** | Conditional-BatchNorm generator, spectral-norm projection discriminator, hinge loss with mismatched captions, its own Transformer text encoder |
| **Judge** | ResNet-18 attribute classifier (40 CelebA attributes, 91.5% test accuracy) used only to evaluate generated faces |
| **Web demo** | Prompt to faces developing out of noise; click a face to scrub through the denoising steps, see each word's attention map and compare guidance scales |

![core model](docs/images/core_model.png)

Every network is trained from random initialisation. The only pretrained parts are the tokenizer's vocabulary and the InceptionV3 network inside FID/KID.

## Results

All numbers are on the CelebA test split at 64×64 (details in the report).

| | GAN, 10k steps | GAN, 30k steps | **Diffusion (ours)** |
|---|---|---|---|
| FID ↓ (5,000 samples) | 48.72 | 71.02 | **11.71** |
| KID ↓ | 0.0367 ± 0.0010 | 0.0455 ± 0.0013 | **0.0061 ± 0.0007** |
| Requested attributes present (10 attributes, 1,000 captions) | 27.9% | 19.6% | **92.6%** |
| Gender correct | 70.9% | 92.8% | **99.8%** |
| Training time (RTX 4070 Laptop, 8 GB) | 2.5 h | 5.9 h | 39 h |

**Unseen combinations.** Three attribute pairs were removed from all training data. The diffusion model still draws both attributes in most faces; the GAN almost never does:

| Held-out pair | GAN, 10k steps | **Diffusion** |
|---|---|---|
| Sideburns + Smiling | 1.8% | **77.8%** |
| High cheekbones + Pale skin | 0.0% | **74.8%** |
| Blond hair + Narrow eyes | 0.9% | **67.0%** |

Same prompts and seeds, three samples each (rows: *a smiling young woman with blond hair and glasses*, *an older man with gray hair and a beard*, *a young man with black hair and a mustache*, *a woman with wavy brown hair and bangs, wearing lipstick*):

![comparison](docs/images/comparison.png)

Per-word cross-attention maps (*smiling*, *blond*, *glasses*):

![attention](report/figures/attention_strip.png)

## Quick start

Tested with Python 3.11 on Windows 11, PyTorch 2.6 and CUDA 12.4.

```bash
git clone https://github.com/SfarOussama9/FaceCraft.git && cd FaceCraft
python -m venv .venv && .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pytest -q                                                  # 97 tests on synthetic data, CPU, under a minute
```

### Use the trained models (no training needed)

Download the zip files from [Release v1.0](https://github.com/SfarOussama9/FaceCraft/releases/tag/v1.0) and unzip them **in the repository root**; they extract into `outputs/`.

| File | Contents | Needed for |
|---|---|---|
| `facecraft-diffusion.zip` (316 MB) | final diffusion model (300k steps), config, loss log | demo, generation, evaluation |
| `facecraft-gan.zip` (173 MB) | GAN at 10k and 30k steps, configs, loss log | baseline generation and evaluation |
| `facecraft-judge.zip` (42 MB) | attribute classifier | evaluation |
| `facecraft-diffusion-snapshots.zip` (634 MB) | diffusion checkpoints at 60k and 140k steps | checkpoint comparison only |
| `facecraft-eval-results.zip` | our evaluation results (`outputs/eval/results.json`) | rebuilding the report tables without re-running the evaluation |

The checkpoints contain the averaged (EMA) weights used for sampling, without optimizer state.

```bash
python -m demo.app                                                          # web demo at http://127.0.0.1:7860
python scripts/generate.py "a smiling young woman with blond hair" --n 8 --seed 0     # diffusion model -> generated.png
python scripts/generate.py "a bald older man" --run outputs/gan                       # GAN baseline
```

`demo.app` options: `--device cpu` if no GPU is free (about 4x slower), `--host 0.0.0.0` to open it from another device on the network.

### Notebooks

* [`01_data_and_preprocessing`](notebooks/01_data_and_preprocessing_executed.ipynb): data acquisition, cleaning, captions, preprocessing and the first baseline results (Deliverable 2).
* [`02_full_project`](notebooks/02_full_project_executed.ipynb): the whole project with the trained models: data and captions, model sizes, the diffusion process, training curves, generation (denoising, guidance, attention maps), diffusion vs. GAN, evaluation tables, the colour-tint fix, bias and memorisation. Re-run with `jupyter nbconvert --to notebook --execute notebooks/02_full_project.ipynb` (about 3 minutes on an RTX 4070; needs the data cache and the release weights).

Both notebooks are generated from `scripts/build_notebook.py` and `scripts/build_results_notebook.py`.

### Data

Needed only to train or evaluate. Keep datasets outside cloud-synced folders (OneDrive, Dropbox).

```bash
python scripts/download_data.py --out C:/datasets/facecraft   # downloads Face2Text; prints CelebA / Dialog instructions
```

* **CelebA**: [Kaggle `jessicali9530/celeba-dataset`](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset), unzipped into `<out>/celeba`
* **CelebA-Dialog** labels: [`combined_annotation.txt`](https://drive.google.com/file/d/1wZcVEjJ5LwP1Ciuc3j_RFw9Vcusj4UEU/view) into `<out>/dialog/`
* **Face2Text v2.1**: [Zenodo 10973388](https://zenodo.org/records/10973388) (downloaded by the script)

Set the paths in `configs/data.yaml`, then build the 64×64 cache (about 2 minutes, 2.5 GB):

```bash
python -m data.preprocess --config configs/data.yaml
```

### Train

Every hyperparameter is in `configs/`, every run is seeded, and every script saves `outputs/<run>/last.pt` and resumes automatically after an interruption.

```bash
python -m training.train_classifier --config configs/classifier.yaml   # judge, about 2 h
python -m training.train_gan        --config configs/gan.yaml          # GAN baseline, about 6 h for 30k steps
python -m training.train_diffusion  --config configs/diffusion.yaml    # core model, about 39 h on an RTX 4070 Laptop
```

On Windows, `scripts/train_until_done.ps1` restarts a run automatically if the process dies. Running on Kaggle: see [`docs/KAGGLE.md`](docs/KAGGLE.md).

### Evaluate and rebuild the report

```bash
python -m evaluation.evaluate --n 1000 --neutral 1000   # attribute accuracy, unseen pairs, bias, guidance sweep, checkpoints (1-2 h on an RTX 4070)
python report/fill_results.py                           # writes the result tables of the report
python report/make_figures.py                           # regenerates the report figures
cd report && latexmk -pdf main.tex                      # builds report/main.pdf
```

The FID/KID values of the main table are computed at the end of each training run and saved in `outputs/<run>/metrics.json`.

## Repository layout

```
data/        CelebA, Face2Text and Dialog loaders, caption engine, held-out pairs, preprocessing cache, Dataset
models/      U-Net, Gaussian diffusion and DDIM sampler, Transformer text encoder, GAN, attribute classifier
training/    training scripts and shared helpers (checkpoint/resume, EMA, mixed precision)
evaluation/  FID/KID and the full evaluation (attributes, unseen pairs, bias, guidance, checkpoints)
demo/        web demo (FastAPI server + HTML page) and its inference helpers
scripts/     data download, prompt-to-faces generation, notebook builders, Windows training watchdog
configs/     one YAML file per experiment
notebooks/   01: dataset and preprocessing; 02: the whole project with the trained models (source, executed, HTML)
tests/       97 pytest tests on synthetic data (no dataset needed)
report/      LaTeX source of the final report, figures, figure/table scripts and the PDF
docs/        Kaggle guide and README images
```

## Design notes

* **Truthful captions.** The 40 yes/no labels become varied sentences (15 patterns, synonyms, random order) but never contradictory ones: one hair colour at most, none for bald faces, facial hair only for men. Captions mix templates (68%), CelebA-Dialog degrees (29%) and human descriptions (3%).
* **Compositional test.** Sideburns + Smiling, High_Cheekbones + Pale_Skin and Blond_Hair + Narrow_Eyes are removed from all generator training data (7,461 images), leaving 155,309 training faces.
* **Sampler fix.** Starting DDIM at t = 979 instead of 999 removes strong colour tints: at t = 999 the cosine schedule gives ᾱ ≈ 2·10⁻⁹, which amplifies prediction errors about 20,000 times.
* **GAN stability.** One discriminator step per generator step let the discriminator collapse; five steps (the SN-GAN recipe) fixed it. Training longer (30k steps) still made the GAN worse through mode collapse.

## Datasets & ethics

CelebA, CelebA-Dialog and Face2Text are used under their non-commercial research licenses; no dataset files are redistributed here. CelebA is skewed toward young celebrities, and the model inherits it: the neutral prompt *"a photo of a person"* gives 79.5% men and 91.2% young faces (see the report). A nearest-neighbour search found no copied training faces. All generated faces are synthetic.

## References

Ho et al., *DDPM*, NeurIPS 2020 · Song et al., *DDIM*, ICLR 2021 · Nichol & Dhariwal, *Improved DDPM*, ICML 2021 · Ho & Salimans, *Classifier-Free Guidance*, 2021 · Rombach et al., *Latent Diffusion*, CVPR 2022 · Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 · Reed et al., *Generative Adversarial Text to Image Synthesis*, ICML 2016 · Miyato et al., *Spectral Normalization for GANs*, ICLR 2018 · Miyato & Koyama, *cGANs with Projection Discriminator*, ICLR 2018 · Liu et al., *CelebA*, ICCV 2015 · Jiang et al., *Talk-to-Edit (CelebA-Dialog)*, ICCV 2021 · Tanti et al., *Face2Text revisited*, LREC 2022 · Heusel et al., *FID*, NeurIPS 2017 · Bińkowski et al., *KID*, ICLR 2018. Full list in the report.
