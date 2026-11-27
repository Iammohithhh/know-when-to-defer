"""Figures for the presentation, as PNG files (docs/slides/figures/). Every number is read from saved results.

Run from the repository root:  python docs/slides/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(EXP))

INK, MUTED, GRID = "#222B33", "#66717B", "#E3E6E9"
OLD, BASE, NEW = "#B5562F", "#8E99A3", "#17766B"
FLAG, SAFE, REFER, ALARM = "#3A6EA5", "#C0392B", "#C3CAD0", "#E0A13A"

plt.rcParams.update({
    "font.family": "Calibri", "font.size": 15, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "axes.titlesize": 16,
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def bars(ax, labels, values, colors, total=None, fmt="{}"):
    x = np.arange(len(values))
    ax.bar(x, values, color=colors, width=0.58)
    for xi, v in zip(x, values):
        ax.text(xi, v + max(values) * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=20, fontweight="bold", color=INK)
    ax.set_xticks(x, labels, fontsize=15, color=INK)
    ax.set_ylim(0, (total or max(values)) * 1.12)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


checks = json.loads((EXP / "results/checks_study.json").read_text(encoding="utf-8"))
main, secondary = checks["results"]["panel_cutoff_0.995"], checks["results"]["panel_cutoff_0.9"]
ens = json.loads((EXP / "results/ensemble_study.json").read_text(encoding="utf-8"))
defer = json.loads((EXP / "results/defer_study.json").read_text(encoding="utf-8"))

# 1. risk-coverage on the 632 benchmark questions
fig, ax = plt.subplots(figsize=(9, 5.2))
for name, label, color in (("qwen2.5-1.5b", "Qwen2.5-1.5B", OLD), ("qwen2.5-7b", "Qwen2.5-7B", BASE), ("qwen3-8b", "Qwen3-8B", NEW)):
    rows = read_jsonl(next(EXP.glob(f"gpu_results/*/{name}__zeroshot.jsonl")))
    conf = np.array([max(r["probs"]) for r in rows])
    ok = np.array([r["correct"] for r in rows])
    order = np.argsort(-conf, kind="stable")
    n = np.arange(1, len(ok) + 1)
    risk = np.cumsum(~ok[order]) / n
    cov = n / len(ok)
    keep = cov >= 0.10
    ax.plot(cov[keep] * 100, risk[keep] * 100, color=color, lw=2.6)
    ax.text(101, risk[-1] * 100 + {"qwen3-8b": 1.2, "qwen2.5-7b": -1.2}.get(name, 0), label, color=color,
            fontsize=15, fontweight="bold", va="center")
ax.set_xlabel("Questions answered (%)")
ax.set_ylabel("Wrong among answered (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 45)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.text(3, 42, "Questions ordered from most to least confident", fontsize=14, color=MUTED)
save(fig, "f01_risk_coverage.png")

old_c, b7_c = main["old four-step (rebuilt)"]["cas"], main["7B alone"]["cas"]

# 3. CAS: full outcome split
fig, ax = plt.subplots(figsize=(10, 3.6))
systems = [("Original four-step", old_c), ("Qwen2.5-7B alone", b7_c)]
for i, (label, r) in enumerate(systems[::-1]):
    left = 0
    for key, color, name in (("hazards_flagged", FLAG, "Flagged"), ("hazards_called_safe", SAFE, "Called safe"),
                             ("handed_to_person", REFER, "Referred to a person")):
        v = r[key]
        ax.barh(i, v, left=left, color=color, height=0.55)
        if v >= 8:
            ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=17, fontweight="bold",
                    color="white" if color != REFER else INK)
        elif v > 0:
            ax.text(left + v / 2, i + 0.42, str(v), ha="center", va="center", fontsize=17, fontweight="bold", color=SAFE)
        left += v
ax.set_yticks([0, 1], [s[0] for s in systems[::-1]], fontsize=16, color=INK)
ax.set_xlim(0, 169)
ax.set_xlabel("CAS incident checks (169, all hazards)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FLAG, SAFE, REFER)]
ax.legend(handles, ["Flagged", "Called safe", "Referred to a person"], ncol=3, frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, 1.28), fontsize=15)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
save(fig, "f03_cas_outcomes.png")

# 4. notes effect: first-choice changes of the same 7B, with vs without notes
fl = checks["cas_7b_notes_first_choice_flips"]
fig, ax = plt.subplots(figsize=(6.4, 5))
bars(ax, ["Moved toward\n\"safe\"", "Moved away\nfrom \"safe\""], [fl["to_clear"], fl["from_clear"]], [SAFE, BASE])
ax.set_ylabel("CAS checks (same Qwen2.5-7B)")
save(fig, "f04_notes_flips.png")

# 5. benchmark: correct of 206 test questions, no human deferral
res = {r["system"]: r for r in ens["test_results"]}
wf = next(w for w in ens["escalation_workflows"] if w["ensemble_budget"] == "<=8.2B"
          and w["escalate_to"] == "qwen2.5-7b" and w["planned_rate"] == 0.3)
vals = [res["qwen2.5-7b alone"]["correct"], res["qwen3-8b alone"]["correct"], wf["correct"]]
fig, ax = plt.subplots(figsize=(8, 5))
bars(ax, ["Qwen2.5-7B\nalone", "Qwen3-8B\nalone", "Panel, unsure\nto Qwen2.5-7B"], vals, [BASE, BASE, NEW], total=206)
ax.set_ylabel("Correct (of 206 test questions)")
ax.set_ylim(0, 206 * 1.1)
save(fig, "f05_benchmark.png")

# 6. pooled panel confidence on the 347 checks vs the two thresholds
import analyze_checks as AC
pool = AC.frozen_pool()
runs = {m: AC.load(m) for m in AC.PANEL}
keys = list(runs[AC.PANEL[0]])
pooled = np.array([pool.predict([np.array([runs[m][k]["probs"]]) for m in AC.PANEL])[0].max() for k in keys])
ceiling = max(pool.predict([np.eye(4)[[j]], np.eye(4)[[j]]])[0].max() for j in range(4))
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.hist(pooled * 100, bins=np.arange(30, 100.5, 2), color=NEW, alpha=0.85)
top = 30
ax.set_ylim(0, top)
ax.axvline(90, color=INK, lw=2, ls="--")
ax.axvline(99.5, color=SAFE, lw=2.4)
ax.text(89.3, top * 0.93, "secondary\nthreshold 90%", ha="right", va="top", fontsize=14, color=INK)
ax.text(31, top * 0.93, f"primary threshold 99.5% (red line)\nhighest pooled confidence possible: {ceiling * 100:.3f}%",
        ha="left", va="top", fontsize=15, color=SAFE)
ax.set_xlabel("Panel's pooled confidence on each check (%)")
ax.set_ylabel("Checks")
ax.set_xlim(30, 101)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
save(fig, "f06_pooled_confidence.png")
print(f"  pooled max observed {pooled.max():.4f}, ceiling {ceiling:.5f}")

# 7. the 29 decisions the panel changed relative to Qwen3-8B alone (secondary configuration)
q8 = AC.load("qwen3-8b")
changed = []
for k in keys:
    exp, ch = q8[k]["expected"], q8[k]["choices"]
    s8 = AC.stage_from_probs(ch, q8[k]["probs"], 0.995) or "defer"
    p = pool.predict([np.array([runs[m][k]["probs"]]) for m in AC.PANEL])[0]
    sp = AC.stage_from_probs(ch, p, 0.9)
    if sp == "clear" and not all(runs[m][k]["choice"] == "clear" for m in AC.PANEL):
        sp = None
    new = sp or s8
    if new != s8:
        changed.append((s8, new, exp))
good = sum(1 for s, n, e in changed if s == "defer" and n == "flag" and e == "flag")
bad = sum(1 for s, n, e in changed if s == "defer" and n == "flag" and e == "clear")
assert good + bad == len(changed), changed
fig, ax = plt.subplots(figsize=(10, 3.4))
cols = 10
for i in range(len(changed)):
    r, c = divmod(i, cols)
    ax.add_patch(plt.Rectangle((c * 1.15, -r * 1.15), 1, 1, color=FLAG if i < good else ALARM))
ax.set_xlim(-0.2, cols * 1.15 + 6)
ax.set_ylim(-3 * 1.15 + 0.8, 1.3)
ax.set_aspect("equal")
ax.axis("off")
ax.text(cols * 1.15 + 0.5, 0.5, f"{good} became correct hazard flags", fontsize=18, fontweight="bold", color=FLAG, va="center")
ax.text(cols * 1.15 + 0.5, -1.0, f"{bad} became false alarms", fontsize=18, fontweight="bold", color=ALARM, va="center")
save(fig, "f07_changed_decisions.png")
print(f"  changed {len(changed)}: good {good}, false alarms {bad}")

# 8. cost: large-model calls and estimated total compute (parameter count per pass)
n = len(keys)
calls_8b = sum(secondary["8B alone"][s]["big_model_calls"] for s in AC.SETS)
calls_new = sum(secondary["new: panel -> 8B"][s]["big_model_calls"] for s in AC.SETS)
size = {"qwen3-4b": 4.02, "phi4-mini": 3.84, "qwen3-8b": 8.19}
compute_new = (size["qwen3-4b"] + size["phi4-mini"] + size["qwen3-8b"] * calls_new / n) / size["qwen3-8b"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
bars(a1, ["Qwen3-8B\nalone", "Panel, unsure\nto Qwen3-8B"], [calls_8b, calls_new], [BASE, NEW], total=n)
a1.set_title(f"Large-model calls (of {n} checks)", color=INK)
bars(a2, ["Qwen3-8B\nalone", "Panel, unsure\nto Qwen3-8B"], [1.0, round(compute_new, 2)], [BASE, NEW], total=2.0, fmt="{:.2f}x")
a2.set_title("Estimated total compute", color=INK)
fig.tight_layout(w_pad=4)
save(fig, "f08_cost.png")
print(f"  calls {calls_8b} -> {calls_new}; compute {compute_new:.2f}x")

