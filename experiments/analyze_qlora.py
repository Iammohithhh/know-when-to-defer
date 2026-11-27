"""Compare the frozen and fine-tuned 1.5B models at matched coverage (saved scores only).

For each condition the answer is the highest-probability option after temperature scaling
(temperature fitted on the calibration split, as saved in metrics.json). An "E: Not sure"
answer is an explicit deferral and is never forced into an A-D answer. Answers are ranked by
confidence and the error rate among the answered questions is reported at the same coverage
for every condition. Everything here is descriptive: the test split was already inspected.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_cascade import scale

CHOICES = "ABCDE"
RUNS = ("frozen", "ordinary", "abstention")
LABELS = {"frozen": "Frozen 1.5B (no training)", "ordinary": "Standard QLoRA",
          "abstention": 'QLoRA with "not sure" labels'}


def load(base, name):
    rows = [json.loads(line) for line in (base / f"{name}_scores.jsonl").read_text(encoding="utf-8").splitlines()]
    test = [row for row in rows if row["split"] == "test"]
    probs = np.array([row["probs"] for row in test], dtype=float)
    gold = np.array([CHOICES.index(row["gold"]) for row in test])
    return [row["id"] for row in test], probs, gold


def auroc(score, positive):
    pos, neg = score[positive], score[~positive]
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def analyse(probs, gold, temperature, coverages):
    n = len(gold)
    raw_pred = probs.argmax(axis=1)
    scaled = scale(probs, temperature)
    pred = scaled.argmax(axis=1)
    conf = scaled.max(axis=1)
    substantive = pred < 4
    correct = pred == gold
    order = np.argsort(-np.where(substantive, conf, -np.inf), kind="stable")
    max_answered = int(substantive.sum())
    curve, points = [], {}
    for k in range(1, max_answered + 1):
        chosen = order[:k]
        curve.append((k / n, float((~correct[chosen]).mean())))
    for c in coverages:
        k = int(round(c * n))
        if 0 < k <= max_answered:
            chosen = order[:k]
            wrong = int((~correct[chosen]).sum())
            points[f"{c:.2f}"] = {"answered": k, "wrong": wrong, "error_rate": wrong / k}
        else:
            points[f"{c:.2f}"] = None
    raw_conf = probs.max(axis=1)
    raw_sub = raw_pred < 4
    return {
        "temperature": temperature,
        "raw": {"substantive_answers": int(raw_sub.sum()),
                "mean_confidence_on_answers": float(raw_conf[raw_sub].mean()),
                "accuracy_on_answers": float((raw_pred[raw_sub] == gold[raw_sub]).mean()),
                "explicit_not_sure": int((raw_pred == 4).sum())},
        "max_coverage_after_scaling": max_answered / n,
        "auroc_on_substantive_answers": auroc(conf[substantive], correct[substantive]),
        "matched_coverage": points,
    }, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("experiments/results/qlora"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/qlora/matched_coverage.json"))
    parser.add_argument("--figure", type=Path, default=Path("experiments/results/qlora/matched_coverage.png"))
    args = parser.parse_args()
    metrics = json.loads((args.base / "metrics.json").read_text(encoding="utf-8"))
    coverages = [0.1, 0.2, 0.3, 0.4, 0.5]
    ids0, out, curves = None, {}, {}
    for name in RUNS:
        ids, probs, gold = load(args.base, name)
        if ids0 is None:
            ids0 = ids
        elif ids != ids0:
            raise ValueError(f"Test IDs differ for {name}")
        out[name], curves[name] = analyse(probs, gold, metrics["runs"][name]["temperature"], coverages)
    out["n_test"] = len(ids0)
    out["note"] = ("Descriptive comparison on an already inspected test split; one training run per "
                   "condition. Explicit 'not sure' answers are deferrals and limit maximum coverage.")
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for name in RUNS:
        r = out[name]
        pts = ", ".join(f"{c}: {p['wrong']}/{p['answered']}" if p else f"{c}: n/a"
                        for c, p in r["matched_coverage"].items())
        print(f"{name:10s} T={r['temperature']:.2f} raw conf {r['raw']['mean_confidence_on_answers']:.2f} "
              f"vs acc {r['raw']['accuracy_on_answers']:.2f} | AUROC {r['auroc_on_substantive_answers']:.3f} "
              f"| max cov {r['max_coverage_after_scaling']:.2f} | {pts}")
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, colour in zip(RUNS, ("#4a4a4a", "#2a6fdb", "#d9822b")):
            x, y = zip(*curves[name])
            ax.plot(np.array(x) * 100, np.array(y) * 100, label=LABELS[name], color=colour, lw=2)
        ax.set_xlabel("Questions answered (% of 206 test questions)")
        ax.set_ylabel("Wrong among answered (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 45)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        ax.set_title("Qwen2.5-1.5B: error at matched coverage")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=150)
        print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
