"""Write the LaTeX tables of Section 4.1 from outputs/eval/results.json (made by evaluation/evaluate.py).

    python report/fill_results.py      -> report/results_{attr,comp,guidance}.tex  (\\input by main.tex)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "eval" / "results.json").read_text())

ROWS = [("Gender (man / woman)", "gender"), ("Eyeglasses", "Eyeglasses"), ("Bald", "Bald"), ("Hat", "Wearing_Hat"),
        ("Gray hair", "Gray_Hair"), ("Blond hair", "Blond_Hair"), ("Black hair", "Black_Hair"), ("Bangs", "Bangs"),
        ("Goatee", "Goatee"), ("Mustache", "Mustache"), ("Smiling", "Smiling")]
COLS = [("real_test_faces", "Real faces"), ("gan_10k", "GAN 10k"), ("gan_30k", "GAN 30k"), ("diffusion_300k_w3", "Diffusion")]


def pct(x):
    return f"{100 * x:.1f}"


def cell(run, key):
    r = R[run]
    if key == "gender":
        return pct(r["gender"])
    return pct(r["per_attr"][key]) if key in r["per_attr"] else "--"


lines = []
# --- attribute accuracy -----------------------------------------------------------------------------------
counts = R["diffusion_300k_w3"]["counts"]
best = {}
lines += [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{lrcccc}", r"\toprule",
          r"\textbf{Requested attribute} & \textbf{\#prompts} & " + " & ".join(rf"\textbf{{{c}}}" for _, c in COLS) + r" \\",
          r"\midrule"]
for label, key in ROWS:
    n = counts.get("Male", 0) + counts.get("Female", 0) if key == "gender" else counts.get(key, 0)
    vals = [cell(run, key) for run, _ in COLS]
    gen = [float(v) if v != "--" else -1 for v in vals[1:]]
    top = max(gen)
    vals[1:] = [rf"\textbf{{{v}}}" if v != "--" and float(v) == top else v for v in vals[1:]]
    lines.append(f"{label} & {n} & " + " & ".join(vals) + r" \\")
lines += [r"\midrule",
          r"\textbf{Mean over the 10 attributes} & & " + " & ".join(
              (rf"\textbf{{{pct(R[run]['mean_scored'])}}}" if run == "diffusion_300k_w3" else pct(R[run]["mean_scored"]))
              for run, _ in COLS) + r" \\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Attributes found in generated faces (\%)}", r"\label{tab:attr}", r"\end{table}", ""]

# --- compositional --------------------------------------------------------------------------------------
lines += [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{lrccc}", r"\toprule",
          r"\textbf{Held-out pair} & \textbf{\#prompts} & \textbf{Real faces} & \textbf{GAN 10k} & \textbf{Diffusion} \\",
          r"\midrule"]
for pair, v in R["comp_diffusion"]["pairs"].items():
    g = R["comp_gan_10k"]["pairs"][pair]["generated"]["both"]
    lines.append(f"{pair.replace('_', ' ')} & {v['generated']['n']} & {pct(v['real']['both'])} & {pct(g)} & "
                 rf"\textbf{{{pct(v['generated']['both'])}}} \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Held-out attribute pairs: both attributes found (\%)}", r"\label{tab:comp}", r"\end{table}", ""]

# --- guidance sweep and checkpoints -------------------------------------------------------------------------
ws = [1, 2, 3, 5, 7.5]
keys = [f"diffusion_300k_w{w:g}" for w in ws]
lines += [r"\begin{table}[!htbp]", r"\centering", r"\small", r"\begin{tabular}{lccccc|cc}", r"\toprule",
          r" & \multicolumn{5}{c|}{\textbf{Guidance $w$ (300k steps)}} & \multicolumn{2}{c}{\textbf{Checkpoint ($w=3$)}} \\",
          r" & " + " & ".join(f"{w:g}" for w in ws) + r" & 60k & 140k \\", r"\midrule"]
ck = ["diffusion_60k_w3", "diffusion_140k_w3"]
# runs that have not finished yet are printed in red, like every other pending number in the report
fid = lambda k: f"{R[k]['fid']:.1f}" if k in R else r"\pending{--}"
found = lambda k: pct(R[k]["mean_scored"]) if k in R else r"\pending{--}"
lines.append(r"FID-1k $\downarrow$ & " + " & ".join(fid(k) for k in keys + ck) + r" \\")
lines.append(r"Attributes found $\uparrow$ & " + " & ".join(found(k) for k in keys + ck) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Guidance scale and checkpoints}", r"\label{tab:guidance}", r"\end{table}"]

# one file per table, so main.tex can put each next to the paragraph that discusses it
text = "\n".join(lines)
for part, name in zip(text.split("\n\n"), ["results_attr.tex", "results_comp.tex", "results_guidance.tex"]):
    (ROOT / "report" / name).write_text(part.strip() + "\n", encoding="utf-8")
print("\n".join(lines))
n = R["neutral_person"]
print("neutral:", {k: round(100 * v, 1) for k, v in n.items()})
