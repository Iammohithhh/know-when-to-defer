"""Analyse pilot runs: accuracy (with bootstrap CI), question-type breakdown, calibration,
temperature scaling (2-fold), selective prediction (risk-coverage) and split-conformal prediction
sets (2-fold). Writes results/summary.json, results/summary.md and two figures."""
import glob, json, os, collections
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
L = ["A", "B", "C", "D"]; RNG = np.random.RandomState(0)
HUMAN_AVG = 65.52   # paper: mean of 50 participants on 100 sampled MCQs (80 text + 20 image)
NAMES = {"qwen2.5-0.5b_zeroshot": "Qwen2.5-0.5B-Instruct", "qwen2.5-1.5b_zeroshot": "Qwen2.5-1.5B-Instruct",
         "qwen2.5-3b_zeroshot": "Qwen2.5-3B-Instruct", "smollm2-1.7b_zeroshot": "SmolLM2-1.7B-Instruct",
         "qwen3-1.7b_zeroshot": "Qwen3-1.7B (non-thinking)", "qwen2.5-1.5b_rag": "Qwen2.5-1.5B-Instruct + retrieval"}


def load(tag):
    rows = [json.loads(l) for l in open(os.path.join(RES, tag + ".jsonl"), encoding="utf-8")]
    return sorted(rows, key=lambda r: r["id"])


def boot_ci(x, n=2000):
    x = np.asarray(x, float); m = [x[RNG.randint(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ece(conf, corr, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += abs(corr[m].mean() - conf[m].mean()) * m.mean()
    return float(e)


def auroc(conf, corr):
    pos, neg = conf[corr], conf[~corr]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :])))


def scale(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def fit_T(P, y):
    nll = lambda T: -np.mean(np.log(np.clip(scale(P, T)[np.arange(len(y)), y], 1e-12, 1)))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def risk_coverage(conf, corr):
    order = np.argsort(-conf); c = corr[order].astype(float)
    cov = np.arange(1, len(c) + 1) / len(c); risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return cov, risk, float(np.trapezoid(risk, cov))


def analyse(tag):
    rows = load(tag)
    P = np.array([r["probs"] for r in rows]); y = np.array([L.index(r["gold"]) for r in rows])
    pred = P.argmax(1); corr = pred == y; conf = P.max(1)
    out = {"model": NAMES.get(tag, tag), "n": len(rows), "accuracy": float(corr.mean()), "acc_ci95": boot_ci(corr)}
    hs = np.array([r["source"] == "human_subset" for r in rows])
    out["acc_human_subset"] = float(corr[hs].mean()); out["acc_random_subset"] = float(corr[~hs].mean())
    out["acc_by_level"] = {lv: float(corr[[r["level"] == lv for r in rows]].mean()) for lv in ("Easy", "Hard")}
    cat = collections.defaultdict(list)
    for r, c in zip(rows, corr):
        for k in (r["category"] if isinstance(r["category"], list) else [r["category"]]): cat[k].append(c)
    out["acc_by_category"] = {k: (float(np.mean(v)), len(v)) for k, v in sorted(cat.items(), key=lambda kv: -len(kv[1]))}
    out["pred_letter_share"] = {L[i]: float(np.mean(pred == i)) for i in range(4)}
    out["mean_conf"] = float(conf.mean()); out["ece"] = ece(conf, corr); out["auroc"] = auroc(conf, corr)
    out["brier"] = float(np.mean(np.sum((P - np.eye(4)[y]) ** 2, 1)))
    # 2-fold temperature scaling + split conformal (alpha = 0.1)
    idx = RNG.permutation(len(rows)); folds = [idx[: len(idx) // 2], idx[len(idx) // 2:]]
    ece_T, Ts, cover, size, single, single_acc = [], [], [], [], [], []
    for k in range(2):
        cal, te = folds[k], folds[1 - k]
        T = fit_T(P[cal], y[cal]); Ts.append(float(T))
        Pt = scale(P[te], T); ece_T.append(ece(Pt.max(1), Pt.argmax(1) == y[te]))
        s_cal = 1 - scale(P[cal], T)[np.arange(len(cal)), y[cal]]
        n = len(cal); q = np.quantile(s_cal, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
        sets = (1 - Pt) <= q
        cover.append(float(sets[np.arange(len(te)), y[te]].mean())); size.append(float(sets.sum(1).mean()))
        sg = sets.sum(1) == 1; single.append(float(sg.mean()))
        single_acc.append(float((Pt.argmax(1)[sg] == y[te][sg]).mean()) if sg.any() else float("nan"))
    out.update({"temperature": Ts, "ece_after_T": float(np.mean(ece_T)), "conformal_alpha": 0.1,
                "conformal_coverage": float(np.mean(cover)), "conformal_mean_set_size": float(np.mean(size)),
                "answer_rate_singleton": float(np.mean(single)), "acc_when_answered_singleton": float(np.nanmean(single_acc))})
    cov, risk, aurc = risk_coverage(conf, corr); out["aurc"] = aurc
    out["selective_acc"] = {f"{int(c*100)}%": float(1 - risk[int(np.ceil(c * len(cov))) - 1]) for c in (1.0, 0.8, 0.6, 0.4, 0.2)}
    return out, (cov, risk, conf, corr)


def main():
    tags = [os.path.basename(f)[:-6] for f in sorted(glob.glob(os.path.join(RES, "*.jsonl")))]
    tags = [t for t in tags if sum(1 for _ in open(os.path.join(RES, t + ".jsonl"))) >= 200]
    letters = collections.Counter(r["gold"] for r in load(tags[0]))
    summary = {"majority_letter_baseline": max(letters.values()) / sum(letters.values()), "runs": {}}
    curves = {}
    for t in tags:
        s, c = analyse(t); summary["runs"][t] = s; curves[t] = c
    if "qwen2.5-1.5b_zeroshot" in tags and "qwen2.5-1.5b_rag" in tags:
        a = {r["id"]: r["correct"] for r in load("qwen2.5-1.5b_zeroshot")}; b = {r["id"]: r["correct"] for r in load("qwen2.5-1.5b_rag")}
        summary["rag_vs_zeroshot_1.5b"] = {"only_zeroshot_correct": sum(a[k] and not b[k] for k in a), "only_rag_correct": sum(b[k] and not a[k] for k in a),
                                         "delta_acc": float(np.mean(list(b.values())) - np.mean(list(a.values())))}
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    # markdown tables
    md = [f"Majority-letter baseline (always the most common answer letter): {100*summary['majority_letter_baseline']:.1f}% · uniform guess 25%\n",
          "| Model / condition | Acc. (95% CI) | Human subset (n=80) | Easy | Hard | Mean conf. | ECE | ECE after T | AUROC | AURC | Acc. @60% cov. | Conformal set size (90%) | Coverage |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, s in summary["runs"].items():
        md.append(f"| {s['model']} | {100*s['accuracy']:.1f} ({100*s['acc_ci95'][0]:.0f}–{100*s['acc_ci95'][1]:.0f}) | {100*s['acc_human_subset']:.1f} | {100*s['acc_by_level']['Easy']:.1f} | {100*s['acc_by_level']['Hard']:.1f} | "
                  f"{s['mean_conf']:.2f} | {s['ece']:.3f} | {s['ece_after_T']:.3f} | {s['auroc']:.2f} | {s['aurc']:.3f} | {100*s['selective_acc']['60%']:.1f} | {s['conformal_mean_set_size']:.2f} | {100*s['conformal_coverage']:.1f} |")
    open(os.path.join(RES, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md)); print(json.dumps({t: {"by_category": s["acc_by_category"], "pred_letters": s["pred_letter_share"], "T": s["temperature"],
                                                "singleton_rate": s["answer_rate_singleton"], "singleton_acc": s["acc_when_answered_singleton"], "sel": s["selective_acc"]}
                                            for t, s in summary["runs"].items()}, indent=1))
    if "rag_vs_zeroshot_1.5b" in summary: print("RAG vs zero-shot (1.5B):", summary["rag_vs_zeroshot_1.5b"])
    # figures
    plt.figure(figsize=(6, 4.2))
    for t, (cov, risk, _, _) in curves.items():
        plt.plot(cov, 1 - risk, label=NAMES.get(t, t))
    plt.axhline(summary["majority_letter_baseline"], ls=":", c="grey", label="majority-letter baseline")
    plt.xlabel("coverage (fraction of questions answered)"); plt.ylabel("accuracy on answered questions"); plt.title("Selective prediction on LabSafety Bench (n=200)")
    plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_risk_coverage.png"), dpi=200)
    plt.figure(figsize=(6, 4.2)); edges = np.linspace(0, 1, 11)
    for t, (_, _, conf, corr) in curves.items():
        xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (conf > a) & (conf <= b)
            if m.sum() >= 3: xs.append(conf[m].mean()); ys.append(corr[m].mean())
        plt.plot(xs, ys, "o-", ms=3, label=NAMES.get(t, t))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    plt.xlabel("confidence"); plt.ylabel("accuracy"); plt.title("Reliability diagram (zero-shot, before calibration)")
    plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_reliability.png"), dpi=200)


if __name__ == "__main__":
    main()
