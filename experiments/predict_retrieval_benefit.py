"""Can we predict, before retrieving, whether retrieval will fix or break an answer? (saved outputs only)

For Qwen2.5-1.5B, each question is labelled by what retrieval did to it (the saved zero-shot and
retrieved-notes predictions): fixed (+1), broke (-1) or no change (0).

Predictor: two L2-regularised logistic models, P(fixed) and P(broke), using only information available
before retrieval: the zero-shot answer probabilities (top probability, top-two margin, entropy), the
predicted letter, question length and whether the question asks for an exception (NOT / EXCEPT / least).
Score = P(fixed) - P(broke). The regularisation strength is chosen by topic-grouped 5-fold
cross-validation on the 224 development questions only; the model is then fitted on all development
questions and applied once to the 206 test questions.

Comparison on the test questions at the same number of retrievals k: the predictor (top-k scores), the
confidence rule (k least confident questions), random choice (expectation over 2000 draws), never and
always. The test split was inspected earlier in the project, so this comparison is exploratory.
"""
import json
from pathlib import Path

import numpy as np

from analyze_gpu import qtype
from replay_cascade import split_topics, topic_key

HERE = Path(__file__).parent
RES = HERE / "gpu_results"
LETTERS = "ABCD"
SEED = 624


def load(cond):
    path = next(RES.glob(f"*/qwen2.5-1.5b__{cond}.jsonl"))
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def features(items, zero):
    rows = []
    for it in items:
        p = np.array(zero[it["id"]]["probs"], dtype=float)
        s = np.sort(p)[::-1]
        letter = np.eye(4)[int(p.argmax())]
        rows.append([s[0], s[0] - s[1], -(p * np.log(np.clip(p, 1e-12, 1))).sum(),
                     np.log(len(it["question"].split())),
                     float(qtype(it["question"]).startswith("Exception")), *letter[:3]])
    return np.array(rows)


NAMES = ["top probability", "top-two margin", "entropy", "log question length", "exception question",
         "picked A", "picked B", "picked C"]


def fit_logistic(X, y, lam, iters=200):
    w = np.zeros(X.shape[1] + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    reg = np.full(len(w), lam)
    reg[-1] = 0.0
    for _ in range(iters):   # Newton steps
        p = 1 / (1 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) + reg * w
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + np.diag(reg) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-(np.hstack([X, np.ones((len(X), 1))]) @ w)))


class Predictor:
    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, benefit):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.w_fix = fit_logistic(Z, (benefit == 1).astype(float), self.lam)
        self.w_break = fit_logistic(Z, (benefit == -1).astype(float), self.lam)
        return self

    def score(self, X):
        Z = (X - self.mu) / self.sd
        return predict(self.w_fix, Z) - predict(self.w_break, Z)


def gain_top(score, benefit, k):
    """Net change in correct answers when retrieving for the k highest-scoring questions."""
    if k == 0:
        return 0
    return int(benefit[np.argsort(-score, kind="stable")[:k]].sum())


def choose_lambda(X, benefit, groups, grid=(0.01, 0.1, 1, 10, 100, 1000)):
    rng = np.random.default_rng(SEED)
    unique = np.array(sorted(set(groups)))
    rng.shuffle(unique)
    fold_of = {g: i % 5 for i, g in enumerate(unique)}
    folds = np.array([fold_of[g] for g in groups])
    results = {}
    for lam in grid:
        total = 0
        for f in range(5):
            train, held = folds != f, folds == f
            model = Predictor(lam).fit(X[train], benefit[train])
            s = model.score(X[held])
            k = max(1, int(round(0.25 * held.sum())))
            total += gain_top(s, benefit[held], k)
        results[lam] = total
    best = max(grid, key=lambda lam: (results[lam], lam))   # ties -> stronger regularisation
    return best, results


def main():
    items = sorted(json.loads((RES / "a/items.json").read_text(encoding="utf-8")), key=lambda i: i["id"])
    zero, rag = load("zeroshot"), load("rag")
    split = split_topics(items, SEED)
    idx = {name: np.array(split[name][0]) for name in ("development", "test")}
    X = features(items, zero)
    benefit = np.array([int(rag[i["id"]]["correct"]) - int(zero[i["id"]]["correct"]) for i in items])
    base = np.array([int(zero[i["id"]]["correct"]) for i in items])
    groups = np.array([topic_key(i) for i in items])

    dev, test = idx["development"], idx["test"]
    lam, cv = choose_lambda(X[dev], benefit[dev], groups[dev])
    model = Predictor(lam).fit(X[dev], benefit[dev])
    s_pred = model.score(X[test])
    s_conf = -X[test, 0]                         # least confident first
    b_test, n = benefit[test], len(test)
    base_correct = int(base[test].sum())

    rng = np.random.default_rng(SEED)
    draws = np.array([rng.permutation(n) for _ in range(2000)])
    curve = []
    for k in range(n + 1):
        rand = b_test[draws[:, :k]].sum(1) if k else np.zeros(len(draws))
        curve.append({"k": k, "predictor": base_correct + gain_top(s_pred, b_test, k),
                      "confidence": base_correct + gain_top(s_conf, b_test, k),
                      "random_mean": base_correct + float(rand.mean()),
                      "random_low": base_correct + float(np.percentile(rand, 2.5)),
                      "random_high": base_correct + float(np.percentile(rand, 97.5))})

    def detail(score, k):
        chosen = np.argsort(-score, kind="stable")[:k]
        return {"correct": base_correct + int(b_test[chosen].sum()), "fixed": int((b_test[chosen] == 1).sum()),
                "broke": int((b_test[chosen] == -1).sum())}

    # topic-grouped bootstrap of the predictor-minus-confidence difference at each budget
    tgroups = groups[test]
    utop = np.array(sorted(set(tgroups)))
    members = {g: np.where(tgroups == g)[0] for g in utop}
    budgets = {}
    for share in (0.10, 0.25, 0.50):
        k = int(round(share * n))
        diffs = []
        brng = np.random.default_rng(SEED + int(share * 100))
        for _ in range(2000):
            pick = np.concatenate([members[g] for g in brng.choice(utop, len(utop), replace=True)])
            kk = int(round(share * len(pick)))
            diffs.append(gain_top(s_pred[pick], b_test[pick], kk) - gain_top(s_conf[pick], b_test[pick], kk))
        budgets[f"{int(share * 100)}%"] = {
            "k": k, "predictor": detail(s_pred, k), "confidence": detail(s_conf, k),
            "random_mean_correct": curve[k]["random_mean"],
            "random_95_range": [curve[k]["random_low"], curve[k]["random_high"]],
            "predictor_minus_confidence_95ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        }

    weights = {"P(fixed)": dict(zip(NAMES, np.round(model.w_fix[:-1], 3).tolist())),
               "P(broke)": dict(zip(NAMES, np.round(model.w_break[:-1], 3).tolist()))}
    out = {"description": __doc__.strip().splitlines()[0],
           "labels": {"development": {"fixed": int((benefit[dev] == 1).sum()), "broke": int((benefit[dev] == -1).sum()),
                                      "n": len(dev)},
                      "test": {"fixed": int((b_test == 1).sum()), "broke": int((b_test == -1).sum()), "n": n}},
           "lambda": lam, "cv_net_gain_by_lambda": {str(k): v for k, v in cv.items()},
           "test_never": base_correct, "test_always": base_correct + int(b_test.sum()),
           "budgets": budgets, "weights_standardised": weights, "curve": curve}
    path = HERE / "results/retrieval_benefit.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    print("labels", out["labels"], "lambda", lam, "cv", cv)
    print("never", base_correct, "always", out["test_always"])
    for b, r in budgets.items():
        print(b, "k", r["k"], "| predictor", r["predictor"], "| confidence", r["confidence"],
              "| random", round(r["random_mean_correct"], 1), r["random_95_range"],
              "| diff CI", r["predictor_minus_confidence_95ci"])
    print(json.dumps(weights))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = np.array([c["k"] for c in curve])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.fill_between(k, [c["random_low"] for c in curve], [c["random_high"] for c in curve], color="#bbbbbb",
                    alpha=0.5, label="Random choice (95% range)")
    ax.plot(k, [c["confidence"] for c in curve], color="#2a6fdb", lw=2, label="Least confident first")
    ax.plot(k, [c["predictor"] for c in curve], color="#d9822b", lw=2, label="Benefit predictor")
    ax.axhline(base_correct, color="#444444", lw=1, ls=":", label="Never retrieve")
    ax.set_xlabel("Number of retrievals (of 206 test questions)")
    ax.set_ylabel("Correct answers")
    ax.set_title("Qwen2.5-1.5B: where should retrieval go?")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "results/retrieval_benefit.png", dpi=150)


if __name__ == "__main__":
    main()
