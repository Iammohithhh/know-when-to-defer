"""Can several small models, read together, match or beat one larger model? (LabSafety Bench MCQs)

Protocol (written before any test-split result of this study was computed):
  * Data: zero-shot letter probabilities in two option orders ("orig" and a fixed random "shuf" order mapped
    back to the original letters). Readers and Qwen2.5-7B: Kaggle 2x T4 run (kaggle/readers_gpu.ipynb, fp16);
    LFM2-1.2B and SmolLM2-1.7B: laptop run (score_readers.py). Qwen3-8B, Llama-3-8B, Mistral-7B, OLMo-2-7B:
    saved GPU runs in gpu_results/ (benchmark order only; the Kaggle run of Qwen3-8B/Llama-3-8B hit a disk
    error). The Kaggle run matched the saved runs on 630-632 of 632 answers per model.
  * Exclusions (validity, decided before any ensemble result): Gemma-4-E2B (no probability on letter tokens),
    Llama-3.2-1B and Gemma-3-1B (collapse to "A"); and any reader under 50% development accuracy.
  * Splits: the project's topic-grouped split (seed 624): development 224, calibration 202, test 206.
    Every choice (which models, how to combine them, regularisation) uses development questions only;
    temperatures and thresholds use calibration questions only; the test questions are scored once.
  * Combination: a log-linear pool. score_j = sum_m w_m * log p_m(j) + b_j, softmax over the four letters.
    "equal": w_m = 1 / T_m with T_m fitted per model on development questions, b = 0.
    "stacked": w_m >= 0 and per-letter bias b learned on development questions (L2 strength chosen by
    topic-grouped 5-fold cross-validation on development questions).
    Optionally each model's probabilities are first averaged over the two option orders ("debiased"),
    which costs a second forward pass and is counted as double compute.
  * Model choice: greedy forward selection on development log-likelihood (5-fold topic-grouped CV for the
    stacked pool), under a compute budget = total parameters of all forward passes per question. Budgets:
    <= 7.6B (Qwen2.5-7B) and <= 8.2B (Qwen3-8B), and unlimited.
  * Escalation workflow: the small ensemble answers when its calibrated confidence is high; otherwise the
    larger model answers. Escalation rates 20%, 30% and 50% are fixed in advance; the confidence threshold for
    each is the matching quantile on calibration questions.
  * Reported on test: accuracy; paired exact McNemar test and topic-bootstrap 95% CI of the accuracy
    difference against each larger model; errors at matched coverage (selective answering); ECE after
    calibration-split temperature scaling; wrong answers given with calibrated confidence >= 0.9;
    compute per question.
"""
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from replay_cascade import split_topics, topic_key

HERE = Path(__file__).parent
L = "ABCD"
EPS = 1e-6
SEED = 624

# total parameters (billions) per forward pass, from the model repositories
SIZE = {"qwen2.5-1.5b": 1.54, "llama3.2-1b": 1.24, "gemma3-1b": 1.00, "granite4-1b": 1.63, "lfm2-1.2b": 1.17,
        "smollm2-1.7b": 1.71, "qwen3-1.7b": 2.03, "llama3.2-3b": 3.21, "smollm3-3b": 3.08, "qwen2.5-3b": 3.09,
        "granite4-micro": 3.40, "phi4-mini": 3.84, "qwen3-4b": 4.02, "gemma3-4b": 4.30, "gemma4-e2b": 5.12,
        "qwen2.5-7b": 7.62, "qwen3-8b": 8.19, "llama3-8b": 8.03, "mistral-7b": 7.25, "olmo2-7b": 7.30}
COMPANY = {"qwen": "Alibaba", "llama": "Meta", "gemma": "Google", "granite": "IBM", "lfm2": "Liquid AI",
           "smollm": "Hugging Face", "phi": "Microsoft", "mistral": "Mistral", "olmo": "AI2"}
BIG = ["qwen2.5-7b", "qwen3-8b", "llama3-8b", "mistral-7b", "olmo2-7b"]
# Small readers: the Kaggle T4 run (kaggle/readers_gpu.ipynb, fp16, both orders) for every model it scored; the
# laptop Arc run (reader_results/) only for models not in the Kaggle run. The Kaggle run reproduced the saved
# GPU runs on 631/632 (Qwen2.5-7B), 630/632 (Qwen3-4B) and 632/632 (Qwen2.5-3B, Qwen2.5-1.5B) answers.
KAGGLE_DIR = HERE / "kaggle_readers"
LOCAL_DIR = HERE / "reader_results"
# Excluded before any ensemble result was computed, on validity grounds (whole-set diagnostics, no gold labels
# needed for the first, and below-chance accuracy for the others):
EXCLUDED = {"gemma4-e2b": "median probability mass on the letter tokens is 0.0: the model does not answer with "
                          "a letter as its first token, so letter scores are not its answer (20.6%)",
            "llama3.2-1b": "answers collapse to 'A' in benchmark order (607/632); chance level when shuffled",
            "gemma3-1b": "answers collapse to 'A' in benchmark order (569/632); chance level when shuffled"}
MIN_DEV_ACC = 0.50   # pre-stated: a reader is considered only if its development accuracy (orig order) >= 50%
BUDGETS = {"<=7.6B": 7.62, "<=8.2B": 8.19, "unlimited": 1e9}


def company(name):
    return next(v for k, v in COMPANY.items() if name.startswith(k))


def load_items():
    return sorted(json.loads((HERE / "gpu_results/a/items.json").read_text(encoding="utf-8")), key=lambda i: i["id"])


def read_jsonl(path, ids):
    rows = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    return np.array([rows[i]["probs"] for i in ids], dtype=float)


def load_probs(ids):
    """small: {name: {"orig", "shuf"}}; big: {name: orig probs}; big_shuf: {name: shuf probs} where available."""
    small, big, big_shuf, source = {}, {}, {}, {}
    for d in (KAGGLE_DIR, LOCAL_DIR):
        for path in sorted(d.glob("*__orig.jsonl")):
            name = path.stem.split("__")[0]
            if name not in SIZE or name in EXCLUDED or name in small or name in big:
                continue
            shuf_path = path.with_name(f"{name}__shuf.jsonl")
            orig, shuf = read_jsonl(path, ids), read_jsonl(shuf_path, ids) if shuf_path.exists() else None
            if name in BIG:
                big[name] = orig
                if shuf is not None:
                    big_shuf[name] = shuf
            else:
                small[name] = {"orig": orig, "shuf": shuf}
            source[name] = d.name
    for name in BIG:
        if name not in big:
            big[name] = read_jsonl(next(HERE.glob(f"gpu_results/*/{name}__zeroshot.jsonl")), ids)
            source[name] = "gpu_results"
    return small, big, big_shuf, source


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y):
    lp = np.log(np.clip(p, EPS, 1))
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 300))
    return float(min(grid, key=lambda t: nll(softmax(lp / t), y)))


def model_probs(entry, debias):
    if debias and entry["shuf"] is not None:
        return (entry["orig"] + entry["shuf"]) / 2
    return entry["orig"]


class Pool:
    """Log-linear pool of several models' option probabilities."""

    def __init__(self, kind="equal", lam=1.0):
        self.kind, self.lam = kind, lam

    def fit(self, P, y):
        logs = [np.log(np.clip(p, EPS, 1)) for p in P]
        if self.kind == "equal":
            self.w = np.array([1 / fit_temperature(p, y) for p in P])
            self.b = np.zeros(4)
            return self
        k = len(P)

        def loss(theta):
            w, b = np.log1p(np.exp(theta[:k])), theta[k:]
            s = sum(wi * li for wi, li in zip(w, logs)) + b
            return nll(softmax(s), y) + self.lam * (np.sum(w ** 2) + np.sum(b ** 2)) / len(y)

        theta0 = np.concatenate([np.full(k, np.log(np.expm1(1 / k))), np.zeros(4)])
        res = minimize(loss, theta0, method="L-BFGS-B")
        self.w, self.b = np.log1p(np.exp(res.x[:k])), res.x[k:]
        return self

    def predict(self, P):
        logs = [np.log(np.clip(p, EPS, 1)) for p in P]
        return softmax(sum(wi * li for wi, li in zip(self.w, logs)) + self.b)


def group_folds(groups, k=5, seed=SEED):
    uniq = np.array(sorted(set(groups)))
    np.random.default_rng(seed).shuffle(uniq)
    fold = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold[g] for g in groups])


def cv_nll(P, y, folds, kind, lam):
    out = np.zeros((len(y), 4))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        pool = Pool(kind, lam).fit([p[tr] for p in P], y[tr])
        out[te] = pool.predict([p[te] for p in P])
    return nll(out, y), float((out.argmax(1) == y).mean())


def greedy(small, y, idx, folds, budget, kind, lam, debias, max_models=6):
    chosen, best = [], np.inf
    cost = lambda names: sum(SIZE[n] * (2 if debias and small[n]["shuf"] is not None else 1) for n in names)
    while len(chosen) < max_models:
        cands = []
        for n in small:
            if n in chosen or cost(chosen + [n]) > budget:
                continue
            P = [model_probs(small[m], debias)[idx] for m in chosen + [n]]
            score = cv_nll(P, y, folds, kind, lam)[0] if kind == "stacked" else \
                nll(Pool("equal").fit(P, y).predict(P), y)
            cands.append((score, n))
        if not cands:
            break
        score, n = min(cands)
        if score >= best - 1e-4:
            break
        chosen.append(n)
        best = score
    return chosen, best, cost(chosen)


def ece(p, y, bins=15):
    conf, ok = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(total)


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = b + c
    if n == 0:
        return 1.0, b, c
    p = 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, p), b, c


def topic_bootstrap(a_ok, b_ok, groups, reps=4000, seed=SEED):
    uniq = np.array(sorted(set(groups)))
    members = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        pick = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        diffs.append(a_ok[pick].mean() - b_ok[pick].mean())
    return [float(np.percentile(diffs, 2.5) * 100), float(np.percentile(diffs, 97.5) * 100)]


def selective(p, y, coverages=(0.5, 0.7, 0.8, 0.9)):
    conf, ok = p.max(1), p.argmax(1) == y
    order = np.argsort(-conf, kind="stable")
    out = {}
    for c in coverages:
        k = int(round(c * len(y)))
        out[f"{int(c * 100)}%"] = {"answered": k, "wrong": int((~ok[order[:k]]).sum())}
    risks = np.cumsum(~ok[order]) / np.arange(1, len(y) + 1)
    out["aurc"] = float(risks.mean())
    return out


def evaluate(name, p_test, y, groups, big_test, compute):
    ok = p_test.argmax(1) == y
    row = {"system": name, "compute_b": round(compute, 2), "correct": int(ok.sum()), "n": len(y),
           "accuracy": round(float(ok.mean()) * 100, 1), "ece": round(ece(p_test, y), 3),
           "wrong_conf_ge_0.9": int(((p_test.max(1) >= 0.9) & ~ok).sum()),
           "wrong_conf_ge_0.99": int(((p_test.max(1) >= 0.99) & ~ok).sum()),
           "selective": selective(p_test, y), "vs": {}}
    for b, pb in big_test.items():
        bok = pb.argmax(1) == y
        pval, wins, losses = mcnemar(ok, bok)
        row["vs"][b] = {"diff_correct": int(ok.sum() - bok.sum()), "only_ours": wins, "only_theirs": losses,
                        "mcnemar_p": round(pval, 4), "diff_pp_95ci": [round(v, 1) for v in topic_bootstrap(ok, bok, groups)]}
    return row


def main():
    items = load_items()
    ids = [i["id"] for i in items]
    y_all = np.array([L.index(i["gold"]) for i in items])
    groups_all = np.array([topic_key(i) for i in items])
    split = split_topics(items, SEED)
    dev, cal, test = (split[s][0] for s in ("development", "calibration", "test"))
    small, big, big_shuf, source = load_probs(ids)
    y_dev = y_all[dev]
    dropped = {n: round(float((small[n]["orig"][dev].argmax(1) == y_dev).mean()), 3) for n in small
               if (small[n]["orig"][dev].argmax(1) == y_dev).mean() < MIN_DEV_ACC}
    for n in dropped:
        del small[n]
    print("dropped by the development-accuracy rule:", dropped)
    print("sources:", source)
    print("small readers:", {n: (SIZE[n], company(n), "both orders" if small[n]["shuf"] is not None else "orig only")
                             for n in small})
    y_cal, y_test = y_all[cal], y_all[test]
    folds = group_folds(groups_all[dev])

    # development-split view of every single model (for the write-up; not used to pick test results)
    singles = {}
    for n, e in small.items():
        for debias in (False, True):
            if debias and e["shuf"] is None:
                continue
            p = model_probs(e, debias)
            singles[f"{n}{' (both orders)' if debias else ''}"] = {
                "dev_acc": round(float((p[dev].argmax(1) == y_dev).mean()) * 100, 1),
                "company": company(n), "size_b": SIZE[n]}
    for n, ps in big_shuf.items():
        p = (big[n] + ps) / 2
        singles[f"{n} (both orders)"] = {"dev_acc": round(float((p[dev].argmax(1) == y_dev).mean()) * 100, 1),
                                         "company": company(n), "size_b": 2 * SIZE[n]}
    for n, p in big.items():
        singles[n] = {"dev_acc": round(float((p[dev].argmax(1) == y_dev).mean()) * 100, 1),
                      "company": company(n), "size_b": SIZE[n]}

    # error correlation with every other model on development questions
    names = list(small) + BIG
    preds = {n: (model_probs(small[n], False) if n in small else big[n])[dev].argmax(1) for n in names}
    corr = {}
    for a, b in itertools.combinations(names, 2):
        both_wrong = (preds[a] != y_dev) & (preds[b] != y_dev)
        corr[f"{a}|{b}"] = {"both_wrong": int(both_wrong.sum()),
                            "same_wrong_share": round(float((preds[a][both_wrong] == preds[b][both_wrong]).mean()), 3)
                            if both_wrong.any() else None}

    # choose the pooling kind and stacked regularisation on development CV (all small models, orig order)
    lam_grid = [0.1, 1.0, 10.0, 100.0]
    allP = [model_probs(small[n], False)[dev] for n in small]
    lam_cv = {lam: cv_nll(allP, y_dev, folds, "stacked", lam)[0] for lam in lam_grid}
    lam = min(lam_cv, key=lam_cv.get)
    eq_cv = cv_nll(allP, y_dev, folds, "equal", 1.0)[0]
    print("dev CV NLL, all small: equal", round(eq_cv, 4), "stacked", {k: round(v, 4) for k, v in lam_cv.items()})

    configs = {}
    for budget_name, budget in BUDGETS.items():
        for kind in ("equal", "stacked"):
            for debias in (False, True):
                chosen, score, cost = greedy(small, y_dev, dev, folds, budget, kind, lam, debias)
                P = [model_probs(small[m], debias)[dev] for m in chosen]
                cv = cv_nll(P, y_dev, folds, kind, lam)
                configs[(budget_name, kind, debias)] = {"models": chosen, "compute_b": cost,
                                                       "dev_cv_nll": cv[0], "dev_cv_acc": cv[1]}
    # one final configuration per budget: lowest development CV NLL
    finals = {}
    for budget_name in BUDGETS:
        key = min((k for k in configs if k[0] == budget_name), key=lambda k: configs[k]["dev_cv_nll"])
        finals[budget_name] = key
        print(f"chosen for {budget_name}: {key[1]}, {'both orders' if key[2] else 'orig order'}, "
              f"{configs[key]['models']} ({configs[key]['compute_b']:.1f}B), dev CV acc {configs[key]['dev_cv_acc']:.3f}")

    if DEV_ONLY:
        dev_path = HERE / "results/ensemble_study_dev.json"
        dev_path.write_text(json.dumps({"sources": source, "dropped_dev_rule": dropped, "excluded": EXCLUDED,
                                        "dev_single_models": singles, "dev_error_correlation": corr,
                                        "stacked_lambda_cv": {str(k): v for k, v in lam_cv.items()},
                                        "equal_cv_nll": eq_cv,
                                        "dev_configs": {f"{k[0]}|{k[1]}|{'both' if k[2] else 'orig'}": v
                                                        for k, v in configs.items()}}, indent=2) + "\n",
                            encoding="utf-8")
        print(f"Wrote {dev_path} (development split only; test not touched)")
        return

    big_test = {b: big[b][test] for b in BIG}
    results = []
    for b in BIG:
        T = fit_temperature(big[b][cal], y_cal)
        p = softmax(np.log(np.clip(big[b][test], EPS, 1)) / T)
        results.append(evaluate(f"{b} alone", p, y_test, groups_all[test], big_test, SIZE[b]))
    for b, ps in big_shuf.items():     # the big model given the same two-order treatment (double compute)
        avg = (big[b] + ps) / 2
        T = fit_temperature(avg[cal], y_cal)
        p = softmax(np.log(np.clip(avg[test], EPS, 1)) / T)
        results.append(evaluate(f"{b} alone, both orders", p, y_test, groups_all[test], big_test, 2 * SIZE[b]))
    best_single = max((n for n in small), key=lambda n: (model_probs(small[n], False)[dev].argmax(1) == y_dev).mean())
    T = fit_temperature(small[best_single]["orig"][cal], y_cal)
    results.append(evaluate(f"best single small model on dev ({best_single})",
                            softmax(np.log(np.clip(small[best_single]["orig"][test], EPS, 1)) / T),
                            y_test, groups_all[test], big_test, SIZE[best_single]))
    ens_test = {}
    for budget_name, key in finals.items():
        _, kind, debias = key
        cfg = configs[key]
        pool = Pool(kind, lam).fit([model_probs(small[m], debias)[dev] for m in cfg["models"]], y_dev)
        raw_cal = pool.predict([model_probs(small[m], debias)[cal] for m in cfg["models"]])
        raw_test = pool.predict([model_probs(small[m], debias)[test] for m in cfg["models"]])
        T = fit_temperature(raw_cal, y_cal)
        p_cal = softmax(np.log(np.clip(raw_cal, EPS, 1)) / T)
        p_test = softmax(np.log(np.clip(raw_test, EPS, 1)) / T)
        ens_test[budget_name] = (p_cal, p_test, cfg, kind, debias)
        results.append(evaluate(f"small-model ensemble, budget {budget_name}: {' + '.join(cfg['models'])}"
                                f" ({kind}, {'both orders' if debias else 'orig order'})",
                                p_test, y_test, groups_all[test], big_test, cfg["compute_b"]))

    # escalation workflow: ensemble answers when confident, otherwise the larger model answers
    workflows = []
    for budget_name in ("<=7.6B", "<=8.2B"):
        p_cal, p_test, cfg, kind, debias = ens_test[budget_name]
        for b in ("qwen2.5-7b", "qwen3-8b"):
            for rate in (0.2, 0.3, 0.5):
                tau = float(np.quantile(p_cal.max(1), rate))
                esc = p_test.max(1) < tau
                pred = np.where(esc, big[b][test].argmax(1), p_test.argmax(1))
                ok = pred == y_test
                bok = big[b][test].argmax(1) == y_test
                pval, wins, losses = mcnemar(ok, bok)
                workflows.append({"ensemble_budget": budget_name, "escalate_to": b, "planned_rate": rate,
                                  "actual_escalations": int(esc.sum()), "correct": int(ok.sum()),
                                  "big_alone_correct": int(bok.sum()), "only_ours": wins, "only_theirs": losses,
                                  "mcnemar_p": round(pval, 4),
                                  "diff_pp_95ci": [round(v, 1) for v in topic_bootstrap(ok, bok, groups_all[test])],
                                  "compute_b_per_question": round(cfg["compute_b"] + esc.mean() * SIZE[b], 2)})
            # double reading: escalate whenever the ensemble members do not all give the same answer
            if len(cfg["models"]) >= 2:
                member = np.array([model_probs(small[m], debias)[test].argmax(1) for m in cfg["models"]])
                for gate_name, esc in (("members disagree", (member != member[0]).any(0)),
                                       ("members disagree or confidence in lowest 30%",
                                        (member != member[0]).any(0) | (p_test.max(1) < float(np.quantile(p_cal.max(1), 0.3))))):
                    pred = np.where(esc, big[b][test].argmax(1), p_test.argmax(1))
                    ok = pred == y_test
                    bok = big[b][test].argmax(1) == y_test
                    pval, wins, losses = mcnemar(ok, bok)
                    workflows.append({"ensemble_budget": budget_name, "escalate_to": b, "planned_rate": gate_name,
                                      "actual_escalations": int(esc.sum()), "correct": int(ok.sum()),
                                      "big_alone_correct": int(bok.sum()), "only_ours": wins, "only_theirs": losses,
                                      "mcnemar_p": round(pval, 4),
                                      "diff_pp_95ci": [round(v, 1) for v in topic_bootstrap(ok, bok, groups_all[test])],
                                      "compute_b_per_question": round(cfg["compute_b"] + esc.mean() * SIZE[b], 2)})

    out = {"protocol": __doc__.split("Protocol")[1].strip(), "sources": source, "excluded": EXCLUDED,
           "dropped_dev_rule": dropped, "readers": {n: {"size_b": SIZE[n], "company": company(n),
           "orders": ["orig"] + (["shuf"] if small[n]["shuf"] is not None else [])} for n in small},
           "dev_single_models": singles, "dev_error_correlation": corr,
           "stacked_lambda_cv": {str(k): v for k, v in lam_cv.items()}, "chosen_lambda": lam, "equal_cv_nll": eq_cv,
           "dev_configs": {f"{k[0]}|{k[1]}|{'both' if k[2] else 'orig'}": v for k, v in configs.items()},
           "final_configs": {b: f"{k[0]}|{k[1]}|{'both' if k[2] else 'orig'}" for b, k in finals.items()},
           "test_results": results, "escalation_workflows": workflows}
    path = HERE / "results/ensemble_study.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    for r in results:
        vs = r["vs"]
        print(f"{r['system'][:95]:95s} {r['compute_b']:5.1f}B acc {r['accuracy']:5.1f} ({r['correct']}) ece {r['ece']:.3f} "
              f"conf>=.9 wrong {r['wrong_conf_ge_0.9']:3d} | vs qwen3-8b {vs['qwen3-8b']['diff_correct']:+d} p={vs['qwen3-8b']['mcnemar_p']}"
              f" | vs qwen2.5-7b {vs['qwen2.5-7b']['diff_correct']:+d} p={vs['qwen2.5-7b']['mcnemar_p']}")
    for w in workflows:
        print(w)


if __name__ == "__main__":
    import sys
    DEV_ONLY = "--dev-only" in sys.argv
    main()
