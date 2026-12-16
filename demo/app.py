"""FaceCraft live demo (Gradio): type a description, get faces, and look inside the model.

    python -m demo.app                      # opens http://127.0.0.1:7860 in the browser
    python -m demo.app --share              # also prints a public link (e.g. for another laptop / the projector)
    python -m demo.app --device cpu         # when the GPU is busy (e.g. training); ~4x slower

Four tabs:
    Generate                prompt -> faces; "Compare guidance" shows the same face at guidance 1..7
    Watch it denoise        the 50 DDIM steps from pure noise to a face, as an animation you can scrub
    What the model looks at one heatmap per word, from the cross-attention layers
    How it works            the pipeline and our numbers, in plain words

Only the user interface lives here; the model logic is in demo/inference.py.
"""
import argparse
import random
import tempfile
import time

import gradio as gr
import numpy as np
from PIL import Image

from demo.inference import FaceCraftDemo, grid, overlay, upscale

EXAMPLES = [
    "a smiling young woman with blond hair",
    "an old man with wavy hair and glasses",
    "a young man with a goatee and a mustache",
    "a woman with bangs, earrings and lipstick",
    "a bald older man",
    "a young woman with straight black hair and heavy makeup",
    "a bald young woman with a mustache and heavy makeup",
    "a young man with a mustache wearing a hat, heavy makeup and lipstick",
]

THEME = gr.themes.Soft(primary_hue="violet", secondary_hue="pink", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])

CSS = """
#fc-header {text-align: center; padding: 18px 0 6px;}
#fc-header h1 {font-size: 2.6em; font-weight: 800; margin: 0;
               background: linear-gradient(90deg, #7c3aed, #db2777); -webkit-background-clip: text;
               background-clip: text; color: transparent;}
#fc-header .tag {font-size: 1.1em; margin: 6px 0 10px; opacity: .85;}
#fc-header .chips span {display: inline-block; margin: 3px; padding: 3px 12px; border-radius: 999px;
                        background: rgba(124, 58, 237, .12); font-size: .9em;}
#fc-header .team {font-size: .85em; opacity: .65; margin-top: 8px;}
.fc-note {opacity: .8; font-size: .92em;}
footer {display: none !important;}
"""

HEADER = """
<div id="fc-header">
  <h1>FaceCraft</h1>
  <div class="tag">Type a description, get a face. A text-to-face diffusion model trained <b>from scratch</b>.</div>
  <div class="chips"><span>Diffusion U-Net + Transformer text encoder</span><span>300k training steps</span>
    <span>155k CelebA faces</span><span>FID 11.7</span><span>64×64 pixels</span></div>
  <div class="team">CS495 Deep Learning · MedTech · Oussama Sfar · Ines Turki · Feriel Charrad · Yasmine Jedidi</div>
</div>
"""

HOW_IT_WORKS = """
### How FaceCraft makes a face
1. **Read the text.** The prompt is split into tokens and read by our **Transformer text encoder** (trained from
   scratch, together with the image model). Every word becomes a vector.
2. **Start from pure noise.** A 64×64 image of random static.
3. **Remove noise, step by step.** At each of the 50 **DDIM** steps the **U-Net** guesses the noise in the image and
   removes part of it. Through **cross-attention**, every pixel can "look at" the words (see the attention tab).
4. **Classifier-free guidance.** At every step the U-Net runs twice, with the prompt and with an empty prompt; we
   push the result away from the empty-prompt version. Guidance 1 = off; higher = follows the text more strongly,
   with less variety.

### Training
- **Data:** 155,309 CelebA training faces (official split; 3 attribute pairs held out to test new combinations),
  captions from CelebA attributes, CelebA-Dialog and human-written Face2Text descriptions.
- **300,000 steps** × 32 images (≈ 62 passes over the data) on one laptop GPU (RTX 4070, 8 GB), ≈ 36 hours.
- **Quality:** FID 11.7 on 5,000 faces (lower is better; the GAN baseline at 10k steps: 48.7).

### What it knows, and what it doesn't
It learned the vocabulary of its data: **smiling, young/old, man/woman, blond / black / brown / gray hair, bangs, wavy
or straight hair, bald, beard, goatee, mustache, glasses, hat, makeup, lipstick, earrings…** Words it never saw with
faces (*"blue hair"*, *"sad"*) are mostly ignored. "Glasses" sometimes gives sunglasses: CelebA labels both the same.
"""


def faces_to_gallery(faces, size=256, captions=None):
    return [(upscale(f, size), captions[k] if captions else None) for k, f in enumerate(faces)]


def build_app(demo: FaceCraftDemo) -> gr.Blocks:
    """The whole interface around a loaded model (no launch: tests build it too)."""

    # ---------------------------------------------------------------- callbacks
    def on_generate(prompt, n, guidance, steps, seed):
        faces = demo.generate(prompt, int(n), float(guidance), int(steps), int(seed))
        return faces_to_gallery(faces)

    def on_sweep(prompt, steps, seed):
        out = demo.guidance_sweep(prompt, int(seed), int(steps))
        return faces_to_gallery([img for _, img in out], captions=[f"guidance {w}" for w, _ in out])

    def frame_images(frame):
        noisy = upscale(grid(frame["noisy"], cols=2), 384)
        guess = upscale(grid(frame["guess"], cols=2), 384)
        return noisy, guess

    def status(k, n, t):
        return f"**Step {k + 1} / {n}** · noise level t = {t} (999 = pure noise, 0 = clean)"

    def on_play(prompt, guidance, steps, seed):
        frames = demo.denoise(prompt, 4, float(guidance), int(steps), int(seed))
        pictures = [(*frame_images(f), f["t"]) for f in frames]       # (noisy, guess, noise level) per step
        for k, (noisy, guess, t) in enumerate(pictures):             # play it back as an animation
            # gr.skip(): leave the stored frames and the GIF alone until the end (copying them each step is slow)
            yield noisy, guess, status(k, len(pictures), t), gr.Slider(value=k + 1), gr.skip(), gr.skip()
            time.sleep(0.02)                                          # sending a frame already takes ~0.1 s
        gif = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
        strips = [Image.fromarray(np.concatenate([noisy, guess], axis=1)) for noisy, guess, _ in pictures]
        strips[0].save(gif, save_all=True, append_images=strips[1:], duration=[80] * (len(strips) - 1) + [2000],
                       loop=0)
        last = len(pictures) - 1
        yield (*pictures[last][:2], status(last, len(pictures), pictures[last][2]),
               gr.Slider(minimum=1, maximum=len(frames), value=len(frames), step=1, interactive=True), pictures, gif)

    def on_scrub(k, pictures):
        if not pictures:
            return None, None, ""
        k = min(int(k), len(pictures)) - 1
        noisy, guess, t = pictures[k]
        return noisy, guess, status(k, len(pictures), t)

    def on_attention(prompt, guidance, seed):
        face, words, maps = demo.attention(prompt, float(guidance), 50, int(seed))
        if not words:
            raise gr.Error("No describing words found in the prompt (try e.g. 'a smiling man with glasses').")
        return upscale(face, 320), [(overlay(face, m, 256), w) for w, m in zip(words, maps)]

    # ---------------------------------------------------------------- layout
    with gr.Blocks(title="FaceCraft: text-to-face diffusion") as app:
        gr.HTML(HEADER)
        with gr.Tabs():
            with gr.Tab("✨ Generate", id="generate"):
                with gr.Row():
                    with gr.Column(scale=2):
                        prompt = gr.Textbox(label="Describe a face", value=EXAMPLES[0], lines=2,
                                            placeholder="e.g. a smiling young woman with blond hair and glasses")
                        gr.Examples(EXAMPLES, inputs=prompt, label="Try one")
                        n = gr.Slider(1, 16, value=8, step=1, label="Number of faces")
                        guidance = gr.Slider(1, 7, value=3, step=0.5, label="Guidance",
                                             info="How strongly to follow the text (1 = ignore it)")
                        steps = gr.Slider(10, 100, value=50, step=10, label="Denoising steps",
                                          info="More = slower, slightly finer")
                        with gr.Row(equal_height=True):
                            seed = gr.Number(value=0, precision=0, label="Seed (same seed = same faces)", scale=3)
                            dice = gr.Button("🎲 Random seed", scale=2)
                        with gr.Row():
                            go = gr.Button("Generate", variant="primary")
                            sweep = gr.Button("Compare guidance")
                    with gr.Column(scale=3):
                        gallery = gr.Gallery(label="Generated faces (64×64, shown enlarged)", columns=4,
                                             height="auto", object_fit="contain")
                        sweep_gallery = gr.Gallery(label="Same face, guidance 1 → 7", columns=5, height="auto")
                        gr.Markdown("Guidance 1 = the model ignores the text; higher = closer to the prompt, "
                                    "less variety.", elem_classes="fc-note")
                go.click(on_generate, [prompt, n, guidance, steps, seed], gallery)
                prompt.submit(on_generate, [prompt, n, guidance, steps, seed], gallery)
                sweep.click(on_sweep, [prompt, steps, seed], sweep_gallery)
                dice.click(lambda: random.randint(0, 99999), None, seed)
                app.load(on_generate, [prompt, n, guidance, steps, seed], gallery)   # open with faces on screen

            with gr.Tab("🎬 Watch it denoise", id="denoise"):
                with gr.Row():
                    with gr.Column(scale=2):
                        d_prompt = gr.Textbox(label="Describe a face", value="a bald older man", lines=2)
                        d_guidance = gr.Slider(1, 7, value=3, step=0.5, label="Guidance")
                        d_steps = gr.Slider(10, 100, value=50, step=10, label="Denoising steps")
                        d_seed = gr.Number(value=0, precision=0, label="Seed")
                        play = gr.Button("▶ Play", variant="primary")
                        gr.Markdown("Left: the image the model is cleaning, x<sub>t</sub>. Right: its guess of the "
                                    "final face at that step. The outline appears first, the details last.",
                                    elem_classes="fc-note")
                    with gr.Column(scale=4):
                        info = gr.Markdown("Press **Play**.")
                        with gr.Row():
                            noisy_img = gr.Image(label="What the model sees (noisy image)", height=384)
                            guess_img = gr.Image(label="Its guess of the final face", height=384)
                        step_slider = gr.Slider(1, 50, value=1, step=1, label="Step (drag after playing)",
                                                interactive=False)
                        gif_file = gr.File(label="Download the animation (GIF)")
                pictures = gr.State([])
                play.click(on_play, [d_prompt, d_guidance, d_steps, d_seed],
                           [noisy_img, guess_img, info, step_slider, pictures, gif_file])
                step_slider.input(on_scrub, [step_slider, pictures], [noisy_img, guess_img, info])

            with gr.Tab("🔍 What the model looks at", id="attention"):
                with gr.Row():
                    with gr.Column(scale=2):
                        a_prompt = gr.Textbox(label="Describe a face", lines=2,
                                              value="a smiling young woman with blond hair and glasses")
                        a_guidance = gr.Slider(1, 7, value=3, step=0.5, label="Guidance")
                        a_seed = gr.Number(value=4, precision=0, label="Seed")
                        look = gr.Button("Show attention", variant="primary")
                        gr.Markdown("Each heatmap shows which pixels paid attention to that word in the U-Net's "
                                    "cross-attention layers, averaged over all denoising steps. Bright = strong.",
                                    elem_classes="fc-note")
                        a_face = gr.Image(label="Generated face", height=320)
                    with gr.Column(scale=4):
                        a_maps = gr.Gallery(label="Attention per word", columns=3, height="auto")
                look.click(on_attention, [a_prompt, a_guidance, a_seed], [a_face, a_maps])

            with gr.Tab("ℹ️ How it works", id="about"):
                gr.Markdown(HOW_IT_WORKS)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FaceCraft live demo")
    ap.add_argument("--run", default="outputs/diffusion", help="run folder with last.pt / last.yaml")
    ap.add_argument("--ckpt", default=None, help="a specific checkpoint, e.g. outputs/diffusion/step_140000.pt")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--share", action="store_true", help="also create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    t0 = time.time()
    model = FaceCraftDemo.load(a.run, a.ckpt, a.device)
    print(f"model loaded on {model.sampler.device} in {time.time() - t0:.0f} s")
    build_app(model).queue(default_concurrency_limit=1).launch(
        theme=THEME, css=CSS, share=a.share, server_port=a.port, inbrowser=True)
