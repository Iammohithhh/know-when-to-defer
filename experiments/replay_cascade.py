"""Evaluate frozen routing policies on the committed per-question predictions."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta

RESULTS = Path(__file__).resolve().parent / "gpu_results"
LETTERS = "ABCD"
TARGETS = (0.10, 0.15, 0.20)
GRID = (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, None)
POLICIES = {
    "small": ("small",),
    "large": ("large",),
    "always_rag": ("rag",),
    "cascade_rag": ("small", "rag", "large"),
    "cascade_hint": ("small", "hint", "large_hint"),
}
RUNS = {
    "small": "qwen2.5-1.5b__zeroshot",
    "rag": "qwen2.5-1.5b__rag",
    "hint": "qwen2.5-1.5b__teacher_hint",
    "large": "qwen2.5-7b__zeroshot",
    "large_hint": "qwen2.5-7b__teacher_hint",
}


def split_topics(items, seed):
    groups = {}
    for index, item in enumerate(items):
        key = topic_key(item)
        groups.setdefault(key, []).append(index)
    rng = np.random.default_rng(seed)
    shuffled = [groups[key] for key in sorted(groups)]
    rng.shuffle(shuffled)
    size = len(shuffled)
    result = {}
    for name, batch in zip(
        ("development", "calibration", "test"),
        (shuffled[:size // 3], shuffled[size // 3:2 * size // 3], shuffled[2 * size // 3:]),
    ):
        result[name] = (np.array(sorted(itertools.chain.from_iterable(batch))),
                        np.array(sorted(rng.choice(group) for group in batch)))
    return result


def topic_key(item):
    return " ".join(item["topic"].casefold().split()) or item["id"]


def load_results():
    items = sorted(json.loads((RESULTS / "a/items.json").read_text(encoding="utf-8")),
                   key=lambda item: item["id"])
    ids = [item["id"] for item in items]
    gold = [item["gold"] for item in items]
    stages = {}
    files = list(RESULTS.glob("*/*.jsonl"))
    for stage, filename in RUNS.items():
        (path,) = (path for path in files if path.stem == filename)
        rows = sorted(map(json.loads, path.read_text(encoding="utf-8").splitlines()),
                      key=lambda row: row["id"])
        if [r["id"] for r in rows] != ids or [r["gold"] for r in rows] != gold:
            raise ValueError(f"Question IDs or labels do not match in {path}")
        stages[stage] = {key: np.array([r[key] for r in rows]) for key in ("probs", "n_tokens")}
    return items, np.array([LETTERS.index(letter) for letter in gold]), stages


def scale(probs, temperature):
    # Recover logits up to an additive constant from the saved option probabilities.
    z = np.log(np.clip(probs, 1e-12, 1)) / temperature
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(probs, gold):
    def nll(temperature):
        return -np.log(scale(probs, temperature)[np.arange(len(gold)), gold]).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def upper_error(wrong, answered, alpha=0.05):
    if not answered or wrong == answered:
        return 1.0
    return float(beta.ppf(1 - alpha, wrong + 1, answered - wrong))


def run_policy(stages, conditions, masks):
    n = len(stages[conditions[0]]["probs"])
    selected = np.full(n, -1)
    prediction = np.full(n, -1)
    tokens = np.zeros(n, dtype=int)
    calls = {stage: np.zeros(n, dtype=bool) for stage in stages}
    for step, (stage, passes) in enumerate(zip(conditions, masks)):
        pending = selected < 0
        calls[stage] = pending
        tokens[pending] += stages[stage]["n_tokens"][pending]
        accepted = pending & passes
        prediction[accepted] = stages[stage]["probs"][accepted].argmax(axis=1)
        selected[accepted] = step
    return prediction, calls, tokens


def scores(result, gold, idx):
    predictions, calls, tokens = result
    answered = predictions[idx] >= 0
    n = int(answered.sum())
    wrong = int((answered & (predictions[idx] != gold[idx])).sum())
    return {
        "n": len(idx), "answered": n, "wrong": wrong, "coverage": n / len(idx),
        "wrong_given_answer": wrong / n if n else None, "wrong_per_question": wrong / len(idx),
        "calls": {stage: int(mask[idx].sum()) for stage, mask in calls.items()},
        "mean_input_tokens": float(tokens[idx].mean()),
    }


def category_scores(result, items, gold, test, seed):
    groups = {}
    for i in test:
        labels = items[i]["category"]
        for label in (labels if isinstance(labels, list) else [labels]):
            groups.setdefault(label, {}).setdefault(topic_key(items[i]), []).append(i)
    rng = np.random.default_rng(seed)
    summary = {}
    predictions = result[0]
    for label, topics in sorted(groups.items()):
        indices = [i for group in topics.values() for i in group]
        counts = []
        for group in topics.values():
            answered = predictions[group] >= 0
            counts.append((len(group), answered.sum(), (answered & (predictions[group] != gold[group])).sum()))
        draws = np.array(counts)[rng.integers(0, len(counts), (2000, len(counts)))].sum(axis=1)
        all_items, accepts, errors = draws.T
        nonempty = accepts > 0
        interval = np.quantile(errors[nonempty] / accepts[nonempty], [0.025, 0.975]).tolist() if nonempty.any() else None
        summary[label] = {
            **scores(result, gold, indices), "topics": len(topics),
            "coverage_interval95": np.quantile(accepts / all_items, [0.025, 0.975]).tolist(),
            "answered_error_interval95": interval,
        }
    return summary


def threshold_masks(probabilities, conditions, cutoffs):
    return [probabilities[name].max(axis=1) >= (np.inf if cut is None else cut)
            for name, cut in zip(conditions, cutoffs)]


def select_cutoffs(stages, probabilities, conditions, gold, dev, target):
    best = (0, 0, float("-inf"))
    selected = (None,) * len(conditions)
    for cutoffs in itertools.product(GRID, repeat=len(conditions)):
        outcome = run_policy(stages, conditions, threshold_masks(probabilities, conditions, cutoffs))
        metrics = scores(outcome, gold, dev)
        if upper_error(metrics["wrong"], metrics["answered"], alpha=0.20) <= target:
            rank = (metrics["answered"], -metrics["wrong"], -metrics["mean_input_tokens"])
            if rank > best:
                best, selected = rank, cutoffs
    return selected


def gate_experiment(stages, gold, splits, seed):
    base = stages["small"]["probs"]
    retry = stages["rag"]["probs"]
    gain = (retry.argmax(axis=1) == gold).astype(int) - (base.argmax(axis=1) == gold)
    rng = np.random.default_rng(seed)
    rows = []
    for budget in (0.10, 0.25, 0.50):
        dev = splits["development"][0]
        test = splits["test"][0]
        threshold = np.quantile(base[dev].max(axis=1), budget)
        routed = test[base[test].max(axis=1) <= threshold]
        random = [gain[rng.choice(test, len(routed), replace=False)].sum() for _ in range(1000)]
        start = int((base[test].argmax(axis=1) == gold[test]).sum())
        rows.append({"nominal_budget": budget, "threshold": float(threshold),
                     "n": len(test), "retrieval_calls": len(routed),
                     "small_correct": start, "always_rag_correct": start + int(gain[test].sum()),
                     "gated_correct": start + int(gain[routed].sum()),
                     "random_expected_correct": start + float(np.mean(random)),
                     "random_middle_95_correct": (start + np.quantile(random, [0.025, 0.975])).tolist()})
    return rows


def diagnose(items, gold, stages, test):
    zero_shot = []
    for path in sorted(RESULTS.glob("*/*__zeroshot.jsonl")):
        rows = {r["id"]: r["pred"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        zero_shot.append([rows[item["id"]] for item in items])
    consensus = {}
    unanimous_errors = []
    for i, votes in enumerate(zip(*zero_shot)):
        (first, n), *rest = Counter(votes).most_common()
        if rest and rest[0][1] == n:
            continue
        key = str(n)
        entry = consensus.setdefault(key, {"questions": 0, "disagreements_with_gold": 0})
        entry["questions"] += 1
        if first != LETTERS[gold[i]]:
            entry["disagreements_with_gold"] += 1
            if n == len(zero_shot):
                unanimous_errors.append(items[i]["id"])
    conditions = POLICIES["cascade_hint"]
    ever_correct = np.logical_or.reduce([stages[s]["probs"].argmax(axis=1) == gold for s in conditions])
    return {
        "zero_shot_models": len(zero_shot), "plurality_by_vote_count": consensus,
        "unanimous_disagreements_with_gold": unanimous_errors,
        "oracle": {"stages": conditions, "all_correct": int(ever_correct.sum()), "all_n": len(gold),
                   "test_correct": int(ever_correct[test].sum()), "test_n": len(test)},
    }


def plot_results(summary, path):
    import matplotlib.pyplot as plt

    fig, (gate, policy) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    rows = summary["gate"]
    calls = [0] + [row["retrieval_calls"] for row in rows]
    base, total = rows[0]["small_correct"], rows[0]["n"]
    gate.plot(calls, [base] + [row["gated_correct"] for row in rows], "o-", label="Confidence gate")
    gate.plot(calls, [base] + [row["random_expected_correct"] for row in rows], "o--", label="Random gate")
    gate.scatter(total, rows[0]["always_rag_correct"], color="#ab512c", label="Always retrieve", zorder=3)
    gate.set(xlabel="Retrieval calls on the test split", ylabel=f"Questions correct out of {total}",
             title="Retrieval budget")
    gate.legend(loc="best", fontsize=8, frameon=False)
    for name, label in (("large", "7B only"), ("cascade_rag", "Cascade with RAG"),
                        ("cascade_hint", "Cascade with topic hint")):
        selected = [row for row in summary["risk_control"] if row["policy"] == name]
        points = [row["test_candidate"] for row in selected if row["test_candidate"]["answered"]]
        policy.plot([100 * point["coverage"] for point in points],
                    [100 * point["wrong_given_answer"] for point in points], "o-", label=label)
    accepted_count = sum(row["accepted"] for row in summary["risk_control"])
    policy.set(xlim=(0, 100), ylim=(0, None), xlabel="Test questions answered (%)",
               ylabel="Wrong among answers (%)", title=f"Candidate policies ({accepted_count} passed calibration)")
    policy.legend(loc="best", fontsize=8, frameon=False)
    for ax in (gate, policy):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/cascade_replay.json"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    seed = 624
    items, gold, stages = load_results()
    splits = split_topics(items, seed)
    dev, cal, test = (splits[name][0] for name in ("development", "calibration", "test"))
    cal_topics, test_topics = splits["calibration"][1], splits["test"][1]
    temperatures = {stage: fit_temperature(row["probs"][dev], gold[dev])
                    for stage, row in stages.items()}
    probs = {stage: scale(row["probs"], temperatures[stage]) for stage, row in stages.items()}
    conformal = {}
    for stage, p in probs.items():
        nonconformity = np.sort(1 - p[cal_topics, gold[cal_topics]])
        rank = int(np.ceil((len(nonconformity) + 1) * 0.90))
        cutoff = nonconformity[rank - 1] if rank <= len(nonconformity) else np.inf
        conformal[stage] = ((1 - p) <= cutoff).sum(axis=1) == 1
    summary = {
        "seed": seed, "temperatures": temperatures, "gate": gate_experiment(stages, gold, splits, seed),
        "diagnostics": diagnose(items, gold, stages, test),
        "splits": {name: {"items": [items[i]["id"] for i in full],
                          "topic_representatives": [items[i]["id"] for i in unique]}
                   for name, (full, unique) in splits.items()},
        "test": {}, "risk_control": [],
    }
    per_test_alpha = 0.05 / (len(POLICIES) * len(TARGETS))
    for name, conditions in POLICIES.items():
        baselines = {
            "fixed_0.8": threshold_masks(probs, conditions, (0.8,) * len(conditions)),
            "conformal_singleton": [conformal[stage] for stage in conditions],
        }
        if len(conditions) == 1:
            baselines["always_answer"] = [np.ones(len(gold), dtype=bool)]
        summary["test"][name] = {
            key: scores(run_policy(stages, conditions, masks), gold, test)
            for key, masks in baselines.items()
        }
        if name == "cascade_hint":
            result = run_policy(stages, conditions, baselines["fixed_0.8"])
            summary["test_categories_fixed_0.8_cascade_hint"] = category_scores(result, items, gold, test, seed)
        for target in TARGETS:
            cuts = select_cutoffs(stages, probs, conditions, gold, dev, target)
            result = run_policy(stages, conditions, threshold_masks(probs, conditions, cuts))
            calibration = scores(result, gold, cal_topics)
            bound = upper_error(calibration["wrong"], calibration["answered"], per_test_alpha)
            summary["risk_control"].append({
                "policy": name, "target": target, "thresholds": cuts,
                "calibration_item_count": len(cal), "calibration_topic_representatives": calibration,
                "calibration_upper_error": bound, "accepted": bound <= target,
                "test_candidate": scores(result, gold, test),
                "test_topic_representatives": scores(result, gold, test_topics),
            })
    summary["risk_control_per_test_alpha"] = per_test_alpha
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.figure:
        plot_results(summary, args.figure)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
