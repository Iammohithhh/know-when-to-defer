"""The four-step "know when to defer" system, rebuilt with a small-model panel, against the original one.

Systems (LabSafety Bench MCQs, zero-shot letter probabilities, same topic-grouped split as everywhere else):
  old four-step   Qwen2.5-1.5B -> Qwen2.5-1.5B with retrieved notes -> Qwen2.5-7B -> human   (replay_cascade.py)
  old, hint       Qwen2.5-1.5B -> 1.5B with topic hint -> 7B with topic hint -> human
  new             small panel -> Qwen2.5-7B (or Qwen3-8B) -> human; no retrieved notes
  single models   one model -> human
The panels are the configurations frozen by ensemble_study.py on development questions (<=7.6B and <=8.2B
budgets). On development questions the panel's probabilities are out-of-fold (5-fold topic-grouped), so the
cutoffs below are not chosen on in-sample fits.

Part A, the project's original guarantee procedure (replay_cascade.select_cutoffs / upper_error, unchanged):
  for an error target (10/15/20% wrong among answered), choose each stage's confidence cutoff on development
  questions (most answers with a one-sided 80% upper error bound <= target), check the bound on calibration
  topic representatives (Bonferroni over all policies x targets), report test.
Part B, matched hand-off: route between stages with cutoffs chosen on development questions for the most correct
  answers; then hand the lowest-confidence 10/20/30% (quantile of the final confidence on calibration questions)
  to a human. Report wrong answers given on test. Exact McNemar-style sign test on the questions where the two
  systems' outcomes differ (outcome: wrong answer given vs not).
Part C, robustness (sensitivity analysis, labelled as such): every pair and triple of the eligible readers,
  stacked pool (orig order), alone and with 20%/30% escalation to Qwen2.5-7B; test accuracy distribution.
"""
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np

import ensemble_study as E
import replay_cascade as R

HERE = Path(__file__).parent
TARGETS = (0.10, 0.15, 0.20)
HANDOFF = (0.10, 0.20, 0.30)


def oof_and_fit(P_all, y, dev, folds, lam):
    """Out-of-fold development probabilities and a pool fitted on all development questions."""
    out = np.zeros((len(y), 4))
    for f in np.unique(folds):
        tr, te = dev[folds != f], dev[folds == f]
        pool = E.Pool("stacked", lam).fit([p[tr] for p in P_all], y[tr])
        out[te] = pool.predict([p[te] for p in P_all])
    pool = E.Pool("stacked", lam).fit([p[dev] for p in P_all], y[dev])
    full = pool.predict(P_all)
    full[dev] = out[dev]
    return full, pool.w


def sign_test(a_bad, b_bad):
    b, c = int((a_bad & ~b_bad).sum()), int((~a_bad & b_bad).sum())
    n = b + c
    return (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)), b, c


def main():
    items, gold, stages = R.load_results()
    ids = [i["id"] for i in items]
    splits = R.split_topics(items, R.SEED if hasattr(R, "SEED") else 624)
    dev, cal, test = (splits[s][0] for s in ("development", "calibration", "test"))
    cal_topics, test_topics = splits["calibration"][1], splits["test"][1]
    groups = np.array([R.topic_key(i) for i in items])
    folds = E.group_folds(groups[dev])

    small, big, _, _ = E.load_probs(ids)
    small = {n: e for n, e in small.items() if (e["orig"][dev].argmax(1) == gold[dev]).mean() >= E.MIN_DEV_ACC}
    frozen = json.loads((HERE / "results/ensemble_study.json").read_text(encoding="utf-8"))
    lam = frozen["chosen_lambda"]
    panels = {}
    for budget in ("<=7.6B", "<=8.2B"):
        key = frozen["final_configs"][budget]
        models = frozen["dev_configs"][key]["models"]
        assert key.endswith("|stacked|orig"), key
        P = [small[m]["orig"] for m in models]
        probs, w = oof_and_fit(P, gold, dev, folds, lam)
        panels[f"panel {budget}: {' + '.join(models)}"] = {"probs": probs, "n_tokens": stages["small"]["n_tokens"] * len(models),
                                                           "weights": [round(float(x), 3) for x in w]}

    # every stage as raw probabilities; temperatures fitted on development (as in replay_cascade)
    S = {k: dict(v) for k, v in stages.items()}
    S["qwen3-8b"] = {"probs": big["qwen3-8b"], "n_tokens": stages["large"]["n_tokens"]}
    S["qwen3-4b"] = {"probs": small["qwen3-4b"]["orig"], "n_tokens": stages["small"]["n_tokens"]}
    for name, p in panels.items():
        S[name] = {"probs": p["probs"], "n_tokens": p["n_tokens"]}
    temps = {k: R.fit_temperature(v["probs"][dev], gold[dev]) for k, v in S.items()}
    probs = {k: R.scale(v["probs"], temps[k]) for k, v in S.items()}
    Sc = {k: {"probs": probs[k], "n_tokens": v["n_tokens"]} for k, v in S.items()}

    p76, p82 = list(panels)
    policies = {
        "Qwen2.5-1.5B alone": ("small",),
        "Qwen2.5-7B alone": ("large",),
        "Qwen3-8B alone": ("qwen3-8b",),
        "Qwen3-4B alone": ("qwen3-4b",),
        "old four-step (1.5B -> 1.5B+notes -> 7B)": ("small", "rag", "large"),
        "old four-step, topic hint": ("small", "hint", "large_hint"),
        f"{p76} alone": (p76,),
        f"{p82} alone": (p82,),
        f"new: {p76} -> Qwen2.5-7B": (p76, "large"),
        f"new: {p82} -> Qwen2.5-7B": (p82, "large"),
        f"new: {p82} -> Qwen3-8B": (p82, "qwen3-8b"),
    }

    # Part A
    per_alpha = 0.05 / (len(policies) * len(TARGETS))
    part_a = []
    for name, cond in policies.items():
        for target in TARGETS:
            cuts = R.select_cutoffs(Sc, probs, cond, gold, dev, target)
            res = R.run_policy(Sc, cond, R.threshold_masks(probs, cond, cuts))
            c = R.scores(res, gold, cal_topics)
            bound = R.upper_error(c["wrong"], c["answered"], per_alpha)
            t = R.scores(res, gold, test)
            part_a.append({"policy": name, "target": target, "cutoffs": cuts, "calibration_upper_error": round(bound, 3),
                           "certified": bound <= target, "test_answered": t["answered"], "test_wrong": t["wrong"],
                           "test_n": t["n"], "test_to_human": t["n"] - t["answered"], "calls": t["calls"]})

    # Part B
    part_b, outcomes = [], {}
    for name, cond in policies.items():
        best, best_cuts = -1, None
        for cuts in itertools.product(R.GRID, repeat=len(cond) - 1):
            full = tuple(cuts) + (0.0,)
            pred = R.run_policy(Sc, cond, R.threshold_masks(probs, cond, full))[0]
            ok = int((pred[dev] == gold[dev]).sum())
            if ok > best:
                best, best_cuts = ok, full
        masks = R.threshold_masks(probs, cond, best_cuts)
        pred, calls, _ = R.run_policy(Sc, cond, masks)
        conf = np.zeros(len(gold))
        answered_by = np.full(len(gold), "", dtype=object)
        done = np.zeros(len(gold), dtype=bool)
        for stage, m in zip(cond, masks):
            take = ~done & m
            conf[take] = probs[stage][take].max(1)
            answered_by[take] = stage
            done |= take
        for h in HANDOFF:
            tau = float(np.quantile(conf[cal], h))
            human = conf < tau
            bad = (~human) & (pred != gold)
            outcomes[(name, h)] = (bad, human)
            part_b.append({"policy": name, "routing_cutoffs": best_cuts, "handoff_planned": h,
                           "test_to_human": int(human[test].sum()), "test_wrong_answers": int(bad[test].sum()),
                           "test_answered": int((~human[test]).sum()),
                           "test_correct_answers": int(((~human) & (pred == gold))[test].sum()),
                           "escalated_beyond_stage1": int((answered_by[test] != cond[0]).sum()) if len(cond) > 1 else 0})
    comparisons = []
    for h in HANDOFF:
        for ref in ("old four-step (1.5B -> 1.5B+notes -> 7B)", "Qwen2.5-7B alone", "Qwen3-8B alone"):
            for new in (f"new: {p76} -> Qwen2.5-7B", f"new: {p82} -> Qwen2.5-7B", f"new: {p82} -> Qwen3-8B"):
                a_bad, _ = outcomes[(new, h)]
                b_bad, _ = outcomes[(ref, h)]
                pval, only_new, only_ref = sign_test(a_bad[test], b_bad[test])
                comparisons.append({"handoff": h, "new": new, "reference": ref, "new_wrong": int(a_bad[test].sum()),
                                    "reference_wrong": int(b_bad[test].sum()), "wrong_only_new": only_new,
                                    "wrong_only_reference": only_ref, "sign_test_p": round(pval, 4)})

    # Part C
    names = sorted(small)
    big7 = big["qwen2.5-7b"]
    T7 = E.fit_temperature(big7[cal], gold[cal])
    acc7 = int((big7[test].argmax(1) == gold[test]).sum())
    combos = []
    for k in (2, 3):
        for combo in itertools.combinations(names, k):
            P = [small[m]["orig"] for m in combo]
            pool = E.Pool("stacked", lam).fit([p[dev] for p in P], gold[dev])
            raw = pool.predict(P)
            T = E.fit_temperature(raw[cal], gold[cal])
            p = E.softmax(np.log(np.clip(raw, E.EPS, 1)) / T)
            row = {"models": combo, "compute_b": round(sum(E.SIZE[m] for m in combo), 2),
                   "companies": len({E.company(m) for m in combo}),
                   "test_correct": int((p[test].argmax(1) == gold[test]).sum())}
            for rate in (0.2, 0.3):
                tau = float(np.quantile(p[cal].max(1), rate))
                esc = p[test].max(1) < tau
                pred = np.where(esc, big7[test].argmax(1), p[test].argmax(1))
                row[f"escalate_{int(rate * 100)}_correct"] = int((pred == gold[test]).sum())
            combos.append(row)

    def summ(rows, key):
        v = np.array([r[key] for r in rows])
        return {"n": len(v), "median": float(np.median(v)), "min": int(v.min()), "max": int(v.max()),
                "share_beating_7b": round(float((v > acc7).mean()), 3), "share_tying_7b": round(float((v == acc7).mean()), 3)}

    part_c = {"qwen2.5-7b_test_correct": acc7, "n_test": len(test), "readers": names}
    for k in (2, 3):
        rows = [r for r in combos if len(r["models"]) == k]
        part_c[f"{k} models"] = {key: summ(rows, key) for key in ("test_correct", "escalate_20_correct", "escalate_30_correct")}
        within = [r for r in rows if r["compute_b"] <= 7.62]
        if within:
            part_c[f"{k} models, compute <= 7.6B"] = {key: summ(within, key) for key in
                                                      ("test_correct", "escalate_20_correct", "escalate_30_correct")}
        multi = [r for r in rows if r["companies"] == k]
        part_c[f"{k} models, all different companies"] = {key: summ(multi, key) for key in
                                                          ("test_correct", "escalate_20_correct", "escalate_30_correct")}

    out = {"protocol": __doc__, "temperatures_dev": temps, "panel_weights": {k: v["weights"] for k, v in panels.items()},
           "part_a_guarantee": part_a, "part_a_alpha_per_test": per_alpha, "part_b_matched_handoff": part_b,
           "part_b_comparisons": comparisons, "part_c_robustness": part_c, "part_c_all_combinations": combos}
    path = HERE / "results/defer_study.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Wrote {path}\n")
    print("PART A  (answered on test at a certified error target; rest to human)")
    for r in part_a:
        print(f"  {r['policy'][:62]:62s} target {r['target']:.2f} certified {str(r['certified']):5s} "
              f"answered {r['test_answered']:3d}/{r['test_n']} wrong {r['test_wrong']:3d} cal-bound {r['calibration_upper_error']}")
    print("\nPART B  (matched human hand-off; wrong answers given on test)")
    for r in part_b:
        print(f"  {r['policy'][:62]:62s} hand-off {r['handoff_planned']:.0%} -> human {r['test_to_human']:3d} "
              f"answered {r['test_answered']:3d} correct {r['test_correct_answers']:3d} wrong {r['test_wrong_answers']:3d}")
    for c in comparisons:
        print(f"  h={c['handoff']:.0%} {c['new'][:50]:50s} vs {c['reference'][:42]:42s} wrong {c['new_wrong']} vs {c['reference_wrong']} "
              f"(only new {c['wrong_only_new']}, only ref {c['wrong_only_reference']}) p={c['sign_test_p']}")
    print("\nPART C  (robustness)")
    print(json.dumps(part_c, indent=1))


if __name__ == "__main__":
    main()
