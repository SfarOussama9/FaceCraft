"""FaceCraft live demo: a small web server around the trained model + one hand-made page (demo/web/index.html).

    python -m demo.app                      # opens http://127.0.0.1:7860 in the browser
    python -m demo.app --host 0.0.0.0       # also reachable from another device on the same network
    python -m demo.app --device cpu         # when the GPU is busy; ~4x slower

The page calls three endpoints (JSON in, JSON out, images as base64 data URLs):
    POST /api/generate   {prompt, n, guidance, seed}         -> the faces + every denoising step (for the animation)
    POST /api/attention  {prompt, guidance, seed, index}     -> face `index` + a spotlight image per word
    POST /api/guidance   {prompt, seed, index}               -> face `index` at guidance 1, 2, 3, 5, 7
    GET  /api/wall                                           -> 32 faces from 8 descriptions, for the top of the page
The model logic is in demo/inference.py; this file only converts images and answers requests.
"""
import argparse
import base64
import io
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from demo.inference import FaceCraftDemo, spotlight, upscale

WEB = Path(__file__).parent / "web"
WALL_PROMPTS = [                                   # the wall of faces at the top of the page: 4 faces each
    "a smiling young woman with blond hair", "an old man with gray hair and a beard",
    "a young man with black hair and glasses", "a woman with wavy brown hair wearing lipstick",
    "a bald older man", "a young woman with bangs and earrings",
    "a young man with a goatee and a mustache", "a young woman with straight black hair and heavy makeup",
]


def data_url(img: np.ndarray, fmt: str = "PNG") -> str:
    """uint8 image -> "data:image/...;base64,..." (the browser shows it directly)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt, **({"quality": 88} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def strip(images: np.ndarray) -> np.ndarray:
    """uint8 [n, 64, 64, 3] -> one row [64, n*64, 3]: one small image per animation frame instead of n."""
    return np.concatenate(list(images), axis=1)


class GenerateRequest(BaseModel):
    prompt: str
    n: int = 8
    guidance: float = 3.0
    seed: int = 0


class FaceRequest(BaseModel):
    prompt: str
    guidance: float = 3.0
    seed: int = 0
    index: int = 0


def build_app(demo: FaceCraftDemo, steps: int = 50) -> FastAPI:
    app = FastAPI(title="FaceCraft")
    gpu = threading.Lock()                                   # one model call at a time on the single GPU

    def clean(prompt: str) -> str:
        prompt = " ".join(prompt.split())
        if not prompt:
            raise HTTPException(400, "Describe a face first, for example: a smiling woman with glasses.")
        return prompt[:300]

    @app.post("/api/generate")
    def generate(r: GenerateRequest):
        prompt, n = clean(r.prompt), max(1, min(16, r.n))
        with gpu:
            frames = demo.denoise(prompt, n, max(1.0, min(10.0, r.guidance)), steps, r.seed)
        keep = list(range(0, len(frames) - 1, 2)) + [len(frames) - 1]     # every 2nd step is smooth enough
        return {
            "faces": [data_url(upscale(f, 256)) for f in frames[-1]["guess"]],
            "frames": [{"t": frames[k]["t"], "noisy": data_url(strip(frames[k]["noisy"]), "JPEG"),
                        "guess": data_url(strip(frames[k]["guess"]), "JPEG")} for k in keep],
        }

    @app.post("/api/attention")
    def attention(r: FaceRequest):
        with gpu:
            face, words, maps = demo.attention(clean(r.prompt), max(1.0, min(10.0, r.guidance)), steps, r.seed,
                                               max(0, r.index))
        return {"face": data_url(upscale(face, 512)),
                "words": [{"word": w, "image": data_url(spotlight(face, m, 512))} for w, m in zip(words, maps)]}

    @app.post("/api/guidance")
    def guidance(r: FaceRequest):
        with gpu:
            out = demo.guidance_sweep(clean(r.prompt), r.seed, steps, index=max(0, r.index))
        return {"faces": [{"guidance": w, "image": data_url(upscale(img, 256))} for w, img in out]}

    wall = {}

    @app.get("/api/wall")
    def face_wall():
        """Made once, then reused: the page shows it on every load without waiting for the GPU."""
        with gpu:
            if not wall:
                frames = demo.denoise_many(WALL_PROMPTS, 4, 3.0, steps, seed=7)
                keep = list(range(0, len(frames) - 1, 5))                    # every 5th step, then the faces
                wall["count"] = len(WALL_PROMPTS) * 4
                wall["frames"] = [data_url(strip(frames[k]["noisy"]), "JPEG") for k in keep] + \
                                 [data_url(strip(frames[-1]["guess"]), "JPEG")]
        return wall

    app.mount("/fonts", StaticFiles(directory=WEB / "fonts"), name="fonts")

    @app.get("/")
    def page():
        return FileResponse(WEB / "index.html")

    return app


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser(description="FaceCraft live demo")
    ap.add_argument("--run", default="outputs/diffusion", help="run folder with last.pt / last.yaml")
    ap.add_argument("--ckpt", default=None, help="a specific checkpoint, e.g. outputs/diffusion/step_140000.pt")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other devices on the network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    model = FaceCraftDemo.load(a.run, a.ckpt, a.device)
    print(f"model loaded on {model.sampler.device} in {time.time() - t0:.0f} s -> http://127.0.0.1:{a.port}")
    app = build_app(model)
    print("drawing the face wall (about 30 s on a free GPU)...")
    for route in app.routes:                                   # make the face wall now, before the first visitor
        if getattr(route, "path", "") == "/api/wall":
            route.endpoint()
    print(f"ready -> http://127.0.0.1:{a.port}")
    if not a.no_browser:                                       # open the page only once the server is about to answer
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
