"""Analysis of the Kaggle GPU experiments (632 text MCQs x 11 models x 4 conditions).

Reads <dir>/a and <dir>/b (kernel outputs) and writes <dir>/summary_gpu.json, <dir>/summary_gpu.md
and figures in <dir>/figs.  Usage: python analyze_gpu.py [results_dir]
"""
import collections, json, os, re, sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
G = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "gpu_results")
FIG = os.path.join(G, "figs")
os.makedirs(FIG, exist_ok=True)
L = ["A", "B", "C", "D"]
CONDS = ["zeroshot", "rag", "teacher_hint", "self_hint"]
CNAME = {"zeroshot": "Zero-shot", "rag": "Raw retrieval", "teacher_hint": "Teacher hint", "self_hint": "Self hint"}
CCOL = {"zeroshot": "#2a78d6", "rag": "#eb6834", "teacher_hint": "#1baf7a", "self_hint": "#eda100"}   # validated categorical slots 1-4
INK, INK2, MUTED, GRIDC = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
MODELS = [  # tag, display name, family, billions of parameters
    ("qwen2.5-0.5b", "Qwen2.5-0.5B-Instruct", "Qwen2.5", 0.5), ("qwen2.5-1.5b", "Qwen2.5-1.5B-Instruct", "Qwen2.5", 1.5),
    ("qwen2.5-3b", "Qwen2.5-3B-Instruct", "Qwen2.5", 3.1), ("qwen2.5-7b", "Qwen2.5-7B-Instruct", "Qwen2.5", 7.6),
    ("qwen3-1.7b", "Qwen3-1.7B", "Qwen3", 1.7), ("qwen3-4b", "Qwen3-4B", "Qwen3", 4.0), ("qwen3-8b", "Qwen3-8B", "Qwen3", 8.2),
    ("smollm2-1.7b", "SmolLM2-1.7B-Instruct", "SmolLM2", 1.7), ("mistral-7b", "Mistral-7B-Instruct-v0.3", "Mistral", 7.2),
    ("olmo2-7b", "OLMo-2-7B-Instruct", "OLMo-2", 7.3), ("llama3-8b", "Llama-3-8B-Instruct", "Llama-3", 8.0)]
TEACHER = "qwen2.5-7b"
HUMAN_AVG = 65.52                     # [1]: 50 participants, 100 sampled questions (80 text + 20 image)
PAPER = {"llama3-8b": (69.81, 59.81), "mistral-7b": (64.10, 51.30)}   # [1], Easy / Hard accuracy (generation + GPT-4o-mini extraction)
RNG = np.random.default_rng(0)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC,
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


# ------------------------------------------------------------------ question types
def stem(q):
    return re.split(r"(?:\s|\\n)+A:\s", q, maxsplit=1)[0]


NEG = re.compile(r"\b(NOT|EXCEPT|LEAST)\b")
NEG_I = re.compile(r"\bleast\b|\b(?:is|are|be|considered)\s+(?:incorrect|false|unsafe|inappropriate|improper)\b|\bnot\s+(?:an?\s+)?"
                   r"(?:appropriate|recommended|safe|correct|effective|necessary|required|true|advisable|acceptable|proper|valid|suitable)\b", re.I)
SITU = re.compile(r"^(?:A |An |You |During |While |If |When |In a |In the |After |Before |Your |Dr\.|Upon |Suppose )")
WHY = re.compile(r"\b(?:why|reason|purpose|rationale|significance|importance)\b", re.I)
QTYPES = ["Exception-seeking (NOT / EXCEPT / least)", "Situational (scenario stem)", "Rationale (why / purpose)", "Best practice / factual"]


def qtype(q):
    s = stem(q)
    if NEG.search(s) or NEG_I.search(s):
        return QTYPES[0]
    if SITU.search(s):
        return QTYPES[1]
    if WHY.search(s):
        return QTYPES[2]
    return QTYPES[3]


# ------------------------------------------------------------------ metrics
def ece(conf, corr, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += abs(corr[m].mean() - conf[m].mean()) * m.mean()
    return float(e)


def auroc(conf, corr):
    pos, neg = conf[corr], conf[~corr]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scale(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(P, y):
    f = lambda T: -np.mean(np.log(np.clip(scale(P, T)[np.arange(len(y)), y], 1e-12, 1)))
    return float(minimize_scalar(f, bounds=(0.05, 20), method="bounded").x)


def risk_cov(conf, corr):
    o = np.argsort(-conf, kind="stable")
    c = corr[o].astype(float)
    n = np.arange(1, len(c) + 1)
    cov, acc = n / len(c), np.cumsum(c) / n
    return cov, acc, float(np.trapezoid(1 - acc, cov))


def sel_acc(cov, acc, c):
    return float(acc[int(np.ceil(c * len(cov))) - 1])


def boot_ci(x, B=4000):
    x = np.asarray(x, float)
    m = x[RNG.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def crossfit(P, y, R=20, alpha=0.1):
    """Repeated 2-fold cross-fitting of temperature scaling and split-conformal prediction sets."""
    n, st = len(y), collections.defaultdict(list)
    for _ in range(R):
        idx = RNG.permutation(n)
        folds = (idx[: n // 2], idx[n // 2:])
        for k in range(2):
            cal, te = folds[k], folds[1 - k]
            T = fit_T(P[cal], y[cal])
            Pc, Pt = scale(P[cal], T), scale(P[te], T)
            st["T"].append(T)
            st["ece_T"].append(ece(Pt.max(1), Pt.argmax(1) == y[te]))
            s = 1 - Pc[np.arange(len(cal)), y[cal]]
            q = np.quantile(s, min(1.0, np.ceil((len(cal) + 1) * (1 - alpha)) / len(cal)), method="higher")
            sets = (1 - Pt) <= q
            size = sets.sum(1)
            st["coverage"].append(sets[np.arange(len(te)), y[te]].mean())
            st["set_size"].append(size.mean())
            st["answer_rate"].append((size == 1).mean())
            st["empty_rate"].append((size == 0).mean())
            st["err_given"].append(((size == 1) & (Pt.argmax(1) != y[te])).mean())   # answered (singleton) and wrong, share of all
            if (size == 1).any():
                st["acc_answered"].append((Pt.argmax(1)[size == 1] == y[te][size == 1]).mean())
    return {k: float(np.mean(v)) for k, v in st.items()}


# ------------------------------------------------------------------ loading
def load_items():
    for sub in ("a", "b", "c"):
        p = os.path.join(G, sub, "items.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise SystemExit("items.json not found")


def load_run(tag, cond):
    for sub in ("a", "b", "c"):
        p = os.path.join(G, sub, f"{tag}__{cond}.jsonl")
        if os.path.exists(p):
            return [json.loads(l) for l in open(p, encoding="utf-8")]
    return None


def load_json(name):
    for sub in ("a", "b", "c"):
        p = os.path.join(G, sub, name)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return None


def analyse(rows, meta):
    P = np.array([r["probs"] for r in rows])
    y = np.array([L.index(r["gold"]) for r in rows])
    pred, conf = P.argmax(1), P.max(1)
    corr = pred == y
    lev = np.array([m["level"] for m in meta])
    hs = np.array([m["human_subset"] for m in meta])
    out = {"n": len(rows), "accuracy": float(corr.mean()), "acc_ci95": boot_ci(corr),
           "acc_easy": float(corr[lev == "Easy"].mean()), "acc_hard": float(corr[lev == "Hard"].mean()),
           "acc_human_subset": float(corr[hs].mean()), "mean_conf": float(conf.mean()), "ece": ece(conf, corr),
           "auroc": auroc(conf, corr), "brier": float(np.mean(np.sum((P - np.eye(4)[y]) ** 2, 1))),
           "nll": float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)))),
           "letter_mass": float(np.mean([r.get("letter_mass", 1.0) for r in rows])),
           "n_nonfinite": int(sum(bool(r.get("nonfinite")) for r in rows)),
           "mean_tokens": float(np.mean([r.get("n_tokens", 0) for r in rows])),
           "pred_letter_share": {L[i]: float(np.mean(pred == i)) for i in range(4)},
           "err_all": float(np.mean(~corr)), "err_conf90": float(np.mean(~corr & (conf >= 0.9)))}
    cov, acc, aurc = risk_cov(conf, corr)
    out["aurc"] = aurc
    out["selective_acc"] = {f"{int(c * 100)}%": sel_acc(cov, acc, c) for c in (1.0, 0.8, 0.6, 0.4, 0.2)}
    out.update({"cf_" + k: v for k, v in crossfit(P, y).items()})
    out.update({"cf20_" + k: v for k, v in crossfit(P, y, alpha=0.2).items()})
    return out, corr, P, y


def main():
    items = load_items()
    by_id = {it["id"]: it for it in items}
    ids = sorted(by_id)
    meta = [by_id[i] for i in ids]
    for m in meta:
        m["qtype"] = qtype(m["question"])
    golds = collections.Counter(m["gold"] for m in meta)
    S = {"n_items": len(ids), "n_human_subset": int(sum(m["human_subset"] for m in meta)),
         "gold_letter_counts": dict(golds), "majority_letter_baseline": max(golds.values()) / len(ids),
         "qtype_counts": dict(collections.Counter(m["qtype"] for m in meta)), "models": {}, "runs": {}, "deltas": {}}
    CORR, PROB = {}, {}
    for tag, name, fam, size in MODELS:
        for cond in CONDS:
            src = "teacher_hint" if (cond == "self_hint" and tag == TEACHER) else cond
            rows = load_run(tag, src)
            if not rows or len(rows) < len(ids):
                continue
            rows = sorted(rows, key=lambda r: r["id"])
            assert [r["id"] for r in rows] == ids
            res, corr, P, y = analyse(rows, meta)
            S["runs"][f"{tag}__{cond}"] = res
            CORR[(tag, cond)], PROB[(tag, cond)] = corr, P
            S["models"][tag] = {"name": name, "family": fam, "params_b": size}
    Y = np.array([L.index(m["gold"]) for m in meta])
    # paired comparisons against zero-shot
    for (tag, cond), c in CORR.items():
        if cond == "zeroshot" or (tag, "zeroshot") not in CORR:
            continue
        z = CORR[(tag, "zeroshot")]
        b, d = int(np.sum(c & ~z)), int(np.sum(~c & z))
        S["deltas"][f"{tag}__{cond}"] = {"delta": float(c.mean() - z.mean()), "ci95": boot_ci(c.astype(float) - z.astype(float)),
                                         "gained": b, "lost": d, "mcnemar_p": float(binomtest(b, b + d, 0.5).pvalue) if b + d else 1.0}
    # breakdowns (zero-shot accuracy averaged over models; mean change with teacher hints / retrieval)
    zs_tags = [t for t, *_ in MODELS if (t, "zeroshot") in CORR]
    def breakdown(keyfun, keys):
        out = {}
        for k in keys:
            mask = np.array([keyfun(m, k) for m in meta])
            if not mask.any():
                continue
            row = {"n": int(mask.sum()), "zs_mean": float(np.mean([CORR[(t, "zeroshot")][mask].mean() for t in zs_tags]))}
            for cond in ("rag", "teacher_hint", "self_hint"):
                ts = [t for t in zs_tags if (t, cond) in CORR]
                if ts:
                    row[f"d_{cond}"] = float(np.mean([CORR[(t, cond)][mask].mean() - CORR[(t, "zeroshot")][mask].mean() for t in ts]))
            out[k] = row
        return out
    cats = sorted({c for m in meta for c in (m["category"] if isinstance(m["category"], list) else [m["category"]])})
    S["by_category"] = breakdown(lambda m, k: k in (m["category"] if isinstance(m["category"], list) else [m["category"]]), cats)
    S["by_qtype"] = breakdown(lambda m, k: m["qtype"] == k, QTYPES)
    S["by_level"] = breakdown(lambda m, k: m["level"] == k, ["Easy", "Hard"])
    # hints, retrieval, environment
    ht = load_json("hints_teacher.json") or {}
    S["hint_stats"] = {"teacher_words_mean": float(np.mean([len(v.split()) for v in ht.values()])) if ht else None, "n_topics": len(ht)}
    for tag, *_ in MODELS:
        hs = load_json(f"hints_self_{tag}.json")
        if hs:
            S["hint_stats"][f"self_{tag}_words_mean"] = float(np.mean([len(v.split()) for v in hs.values()]))
    rt = load_json("retrieval.json")
    if rt:
        S["retrieval"] = {"top1_cos_mean": float(np.mean([v["scores"][0] for v in rt.values()])),
                          "excluded_mean": float(np.mean([v["n_excluded"] for v in rt.values()]))}
    S["env"] = {sub: load_json(f"env_{sub.upper()}.json") for sub in ("a", "b", "c")}
    json.dump(S, open(os.path.join(G, "summary_gpu.json"), "w"), indent=1)
    write_md(S)
    figures(S, CORR, PROB, Y)
    print(open(os.path.join(G, "summary_gpu.md"), encoding="utf-8").read())


def write_md(S):
    md = [f"Items {S['n_items']} · majority-letter baseline {100 * S['majority_letter_baseline']:.1f}% · question types {S['qtype_counts']}\n",
          "| Model | Cond | Acc (95% CI) | Easy | Hard | Human-80 | Conf | ECE | ECE-T | AUROC | AURC | Acc@60% | Conf. cov | Set | Answer rate | Acc answered | Letter mass |",
          "|" + "---|" * 17]
    for k, r in S["runs"].items():
        tag, cond = k.split("__")
        md.append(f"| {S['models'][tag]['name']} | {cond} | {100 * r['accuracy']:.1f} ({100 * r['acc_ci95'][0]:.1f}-{100 * r['acc_ci95'][1]:.1f}) | "
                  f"{100 * r['acc_easy']:.1f} | {100 * r['acc_hard']:.1f} | {100 * r['acc_human_subset']:.1f} | {r['mean_conf']:.2f} | {r['ece']:.3f} | "
                  f"{r['cf_ece_T']:.3f} | {r['auroc']:.3f} | {r['aurc']:.3f} | {100 * r['selective_acc']['60%']:.1f} | {100 * r['cf_coverage']:.1f} | "
                  f"{r['cf_set_size']:.2f} | {100 * r['cf_answer_rate']:.1f} | {100 * r.get('cf_acc_answered', float('nan')):.1f} | {r['letter_mass']:.2f} |")
    md += ["", "| Model__cond | Δacc (pp) | 95% CI | gained | lost | McNemar p |", "|---|---|---|---|---|---|"]
    for k, d in S["deltas"].items():
        md.append(f"| {k} | {100 * d['delta']:+.1f} | [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] | {d['gained']} | {d['lost']} | {d['mcnemar_p']:.3g} |")
    for name in ("by_category", "by_qtype", "by_level"):
        md += ["", f"**{name}**", "| key | n | zero-shot mean | Δ rag | Δ teacher | Δ self |", "|---|---|---|---|---|---|"]
        for k, r in S[name].items():
            md.append(f"| {k} | {r['n']} | {100 * r['zs_mean']:.1f} | {100 * r.get('d_rag', np.nan):+.1f} | {100 * r.get('d_teacher_hint', np.nan):+.1f} | {100 * r.get('d_self_hint', np.nan):+.1f} |")
    md += ["", f"hint stats {json.dumps(S['hint_stats'])}", f"retrieval {json.dumps(S.get('retrieval'))}"]
    open(os.path.join(G, "summary_gpu.md"), "w", encoding="utf-8").write("\n".join(md))


# ------------------------------------------------------------------ figures
MARK = {"Qwen2.5": "o", "Qwen3": "s", "SmolLM2": "^", "Mistral": "D", "OLMo-2": "v", "Llama-3": "P"}


def figures(S, CORR, PROB, Y):
    runs, models = S["runs"], S["models"]
    acc = lambda t, c: 100 * runs[f"{t}__{c}"]["accuracy"]
    # Figure 1: accuracy versus model size
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    for cond in ("zeroshot", "teacher_hint"):
        for fam in MARK:
            ts = sorted([t for t, m in models.items() if m["family"] == fam and f"{t}__{cond}" in runs], key=lambda t: models[t]["params_b"])
            if not ts:
                continue
            xs, ys = [models[t]["params_b"] for t in ts], [acc(t, cond) for t in ts]
            ax.plot(xs, ys, color=CCOL[cond], lw=1.6 if len(ts) > 1 else 0, ls="-" if fam != "Qwen3" else "--", marker=MARK[fam], ms=6.5,
                    mfc=CCOL[cond] if cond == "zeroshot" else "white", mec=CCOL[cond], mew=1.5, zorder=3)
    for t, m in models.items():
        if m["family"] not in ("Qwen2.5", "Qwen3") and f"{t}__zeroshot" in runs:
            ax.annotate(m["name"].replace("-Instruct", "").replace("-v0.3", ""), (m["params_b"], acc(t, "zeroshot")), xytext=(6, -3),
                        textcoords="offset points", fontsize=7.5, color=INK2)
    ax.axhline(100 * S["majority_letter_baseline"], color=MUTED, ls=":", lw=1)
    ax.text(10.8, 100 * S["majority_letter_baseline"] + 1.2, "majority-letter baseline", fontsize=7.5, color=INK2, ha="right")
    ax.axhline(HUMAN_AVG, color=MUTED, ls="--", lw=1)
    ax.text(0.45, HUMAN_AVG + 1.2, "human average [1]", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xlim(0.42, 11)
    ax.set_xlabel("Parameters (billions, log scale)")
    ax.set_ylabel("Accuracy on 632 text MCQs (%)")
    h1 = [Line2D([], [], color=CCOL["zeroshot"], marker="o", lw=1.6, label="Zero-shot (filled)"),
          Line2D([], [], color=CCOL["teacher_hint"], marker="o", mfc="white", lw=1.6, label="Teacher hint (hollow)")]
    h2 = [Line2D([], [], color=INK2, marker=MARK[f], ls="-" if f == "Qwen2.5" else ("--" if f == "Qwen3" else "none"), mfc="none", label=f)
          for f in MARK if any(m["family"] == f for m in models.values())]
    l1 = ax.legend(handles=h1, loc="lower right", fontsize=7.5)
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5, ncol=len(h2), handlelength=2.2, columnspacing=1.2)
    fig.savefig(os.path.join(FIG, "fig_scaling.png"))
    plt.close(fig)

    # Figure 2: change in accuracy relative to zero-shot (forest plot)
    order = [t for t, *_ in MODELS if t in models]
    fig, ax = plt.subplots(figsize=(6.3, 0.36 * len(order) + 0.9))
    off = {"rag": -0.24, "teacher_hint": 0.0, "self_hint": 0.24}
    for cond in off:
        for i, t in enumerate(order):
            d = S["deltas"].get(f"{t}__{cond}")
            if not d or (cond == "self_hint" and t == TEACHER):
                continue
            yv = i + off[cond]
            ax.plot([100 * d["ci95"][0], 100 * d["ci95"][1]], [yv, yv], color=CCOL[cond], lw=1.6, solid_capstyle="round")
            ax.plot(100 * d["delta"], yv, marker="o", ms=5.5, color=CCOL[cond], mec="white", mew=0.8, zorder=3)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([models[t]["name"] for t in order], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in accuracy relative to zero-shot (percentage points, 95% paired bootstrap CI)")
    ax.legend(handles=[Line2D([], [], color=CCOL[c], marker="o", lw=1.6, label=CNAME[c]) for c in off], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5)
    fig.savefig(os.path.join(FIG, "fig_deltas.png"))
    plt.close(fig)

    # Figures 3-4: reliability and risk-coverage for a small and a large model
    pair = [t for t in ("qwen2.5-1.5b", TEACHER) if (t, "zeroshot") in PROB]
    if not pair:
        return
    fig, axes = plt.subplots(1, len(pair), figsize=(6.3, 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    edges = np.linspace(0, 1, 11)
    for ax, t in zip(axes, pair):
        P = PROB[(t, "zeroshot")]
        T = fit_T(P, Y)
        for Pm, lab, ls, mfc in ((P, f"before (ECE {runs[f'{t}__zeroshot']['ece']:.3f})", "-", CCOL["zeroshot"]),
                                 (scale(P, T), f"after temperature scaling, T = {T:.2f}", "--", "white")):
            conf, corr = Pm.max(1), Pm.argmax(1) == Y
            xs, ys = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (conf > a) & (conf <= b)
                if m.sum() >= 5:
                    xs.append(conf[m].mean())
                    ys.append(corr[m].mean())
            ax.plot(xs, ys, ls=ls, color=CCOL["zeroshot"], marker="o", ms=4.5, mfc=mfc, mec=CCOL["zeroshot"], lw=1.6, label=lab)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=":")
        ax.set_title(models[t]["name"] + " (zero-shot)", fontsize=9, color=INK)
        ax.set_xlabel("Confidence (max option probability)")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc="upper left", fontsize=7)
    axes[0].set_ylabel("Accuracy")
    fig.savefig(os.path.join(FIG, "fig_reliability.png"))
    plt.close(fig)

    fig, axes = plt.subplots(1, len(pair), figsize=(6.3, 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, pair):
        for cond in ("zeroshot", "rag", "teacher_hint"):
            if (t, cond) not in PROB:
                continue
            P = PROB[(t, cond)]
            cov, a, aurc = risk_cov(P.max(1), P.argmax(1) == Y)
            ax.plot(cov, 100 * a, color=CCOL[cond], lw=1.6, label=f"{CNAME[cond]} (AURC {aurc:.3f})")
        ax.axhline(100 * S["majority_letter_baseline"], color=MUTED, ls=":", lw=1)
        ax.set_title(models[t]["name"], fontsize=9, color=INK)
        ax.set_xlabel("Coverage (fraction of questions answered)")
        ax.set_xlim(0.05, 1.0)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7)
    axes[0].set_ylabel("Accuracy on answered questions (%)")
    fig.savefig(os.path.join(FIG, "fig_risk_coverage.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
