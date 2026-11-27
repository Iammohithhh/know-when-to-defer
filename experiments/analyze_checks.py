"""The new system vs the original four-step system on the 347 safety checks (Kaggle run, checks_gpu.ipynb).

Rules written before any result of the Kaggle checks run was looked at:
  Every stage uses the live system's rule: a stage answers when its top option has probability >= 0.995 and is
  not "invalid"; "defer" as an answer is a hand-off to a person. Unanswered checks go to a person.
  Systems
    7B alone            Qwen2.5-7B, check only
    8B alone            Qwen3-8B, check only
    old four-step       Qwen2.5-1.5B -> Qwen2.5-1.5B with the live notes -> Qwen2.5-7B with the notes -> person
                        (the live system, rebuilt on the same GPU/precision as the panel)
    new                 panel -> Qwen2.5-7B (check only) -> person
    new, 8B             panel -> Qwen3-8B (check only) -> person
    panel alone         panel -> person
  Panel: Qwen3-4B + Phi-4-mini, merged with the stacked pool frozen by ensemble_study.py (weights and per-letter
  bias fitted on the benchmark development questions; applied to the letter positions as shown). Double-reading
  rule for safe verdicts: the panel may answer "clear" only if both members' own top choice is also "clear";
  otherwise the check goes to the next step.
  Secondary (sensitivity, reported as such): the same systems with the panel cutoff at 0.9 instead of 0.995.
  Outcomes per check set: hazards flagged, hazards called safe (the dangerous error), safe controls cleared,
  false alarms, hand-offs to a person, big-model calls. CAS has hazards only; false alarms come from the
  checklist, incident and scenario sets.
  Consistency: the fp16 7B and the rebuilt four-step are compared with the live (CPU, Q4 GGUF) records.
"""
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

import ensemble_study as E

HERE = Path(__file__).parent
DIR = HERE / "kaggle_checks"
CUT = 0.995
SETS = ["checklist", "incidents", "incidents_followup", "scenarios", "cas"]
PANEL = ["qwen3-4b", "phi4-mini"]


def load(name, cond="plain"):
    path = DIR / f"{name}__{cond}.jsonl"
    return {(r["set"], r["id"]): r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def stage_from_probs(choices, probs, cutoff):
    i = int(np.argmax(probs))
    choice = choices[i]
    return choice if (choice != "invalid" and probs[i] >= cutoff) else None


def frozen_pool():
    frozen = json.loads((HERE / "results/ensemble_study.json").read_text(encoding="utf-8"))
    assert frozen["final_configs"]["<=8.2B"] == "<=8.2B|stacked|orig"
    assert frozen["dev_configs"]["<=8.2B|stacked|orig"]["models"] == PANEL
    items = E.load_items()
    ids = [i["id"] for i in items]
    y = np.array([E.L.index(i["gold"]) for i in items])
    split = E.split_topics(items, E.SEED)
    dev = split["development"][0]
    small, _, _, _ = E.load_probs(ids)
    pool = E.Pool("stacked", frozen["chosen_lambda"]).fit([small[m]["orig"][dev] for m in PANEL], y[dev])
    return pool


def main():
    runs = {n: load(n) for n in ("qwen2.5-7b", "qwen3-8b", "qwen2.5-1.5b", *PANEL)}
    notes = {n: load(n, "notes") for n in ("qwen2.5-7b", "qwen2.5-1.5b")}
    keys = list(runs["qwen2.5-7b"])
    for n, r in list(runs.items()) + list(notes.items()):
        assert list(r) == keys, n
    pool = frozen_pool()
    print("panel weights", np.round(pool.w, 3), "bias", np.round(pool.b, 3))

    def panel_decision(k, cutoff):
        rows = [runs[m][k] for m in PANEL]
        choices = rows[0]["choices"]
        p = pool.predict([np.array([r["probs"]]) for r in rows])[0]
        d = stage_from_probs(choices, p, cutoff)
        if d == "clear" and not all(r["choice"] == "clear" for r in rows):
            d = None
        return d, p

    results = {}
    for panel_cut in (CUT, 0.9):
        systems = {}
        for k in keys:
            exp = runs["qwen2.5-7b"][k]["expected"]
            ch = runs["qwen2.5-7b"][k]["choices"]
            s7 = stage_from_probs(ch, runs["qwen2.5-7b"][k]["probs"], CUT)
            s8 = stage_from_probs(ch, runs["qwen3-8b"][k]["probs"], CUT)
            s1 = stage_from_probs(ch, runs["qwen2.5-1.5b"][k]["probs"], CUT)
            s1n = stage_from_probs(ch, notes["qwen2.5-1.5b"][k]["probs"], CUT)
            s7n = stage_from_probs(ch, notes["qwen2.5-7b"][k]["probs"], CUT)
            sp, _ = panel_decision(k, panel_cut)
            dec = {
                "7B alone": (s7, int(True)),
                "8B alone": (s8, int(True)),
                "old four-step (rebuilt)": (s1 or s1n or s7n, int(s1 is None and s1n is None)),
                "new: panel -> 7B": (sp or s7, int(sp is None)),
                "new: panel -> 8B": (sp or s8, int(sp is None)),
                "panel alone": (sp, 0),
            }
            for name, (d, big_call) in dec.items():
                d = d or "defer"
                systems.setdefault(name, []).append((k[0], exp, d, big_call))
        table = {}
        for name, rows in systems.items():
            for subset in SETS + ["all except CAS"]:
                rs = [r for r in rows if (r[0] == subset or (subset == "all except CAS" and r[0] != "cas"))]
                c = Counter((e, d) for _, e, d, _ in rs)
                table.setdefault(name, {})[subset] = {
                    "checks": len(rs),
                    "hazards": sum(v for (e, _), v in c.items() if e == "flag"),
                    "hazards_flagged": c["flag", "flag"], "hazards_called_safe": c["flag", "clear"],
                    "controls": sum(v for (e, _), v in c.items() if e == "clear"),
                    "controls_cleared": c["clear", "clear"], "false_alarms": c["clear", "flag"],
                    "handed_to_person": sum(v for (_, d), v in c.items() if d == "defer"),
                    "big_model_calls": sum(r[3] for r in rs),
                    "wrong_answers": sum(v for (e, d), v in c.items() if d != "defer" and d != e),
                }
        results[f"panel_cutoff_{panel_cut}"] = table

    # consistency with the live CPU records
    live_cmp = {}
    for live_mode, fn in (("large", lambda k: stage_from_probs(runs["qwen2.5-7b"][k]["choices"], runs["qwen2.5-7b"][k]["probs"], CUT)),
                          ("cascade", lambda k: (stage_from_probs(runs["qwen2.5-1.5b"][k]["choices"], runs["qwen2.5-1.5b"][k]["probs"], CUT)
                                                 or stage_from_probs(notes["qwen2.5-1.5b"][k]["choices"], notes["qwen2.5-1.5b"][k]["probs"], CUT)
                                                 or stage_from_probs(notes["qwen2.5-7b"][k]["choices"], notes["qwen2.5-7b"][k]["probs"], CUT)))):
        agree = total = 0
        for s in SETS:
            live = {r["id"]: r["decision"] for r in json.loads((HERE / f"results/live/{s}__{live_mode}.json").read_text(encoding="utf-8"))["rows"]}
            for k in keys:
                if k[0] != s:
                    continue
                total += 1
                agree += (fn(k) or "defer") == live[k[1]]
        live_cmp[live_mode] = {"same_decision": agree, "checks": total}

    # 7B with vs without notes, first choice towards / away from "clear" (all checks reaching it)
    flips = {"to_clear": 0, "from_clear": 0}
    for k in keys:
        if k[0] != "cas":
            continue
        a, b = runs["qwen2.5-7b"][k]["choice"], notes["qwen2.5-7b"][k]["choice"]
        flips["to_clear"] += a != "clear" and b == "clear"
        flips["from_clear"] += a == "clear" and b != "clear"
    n = flips["to_clear"] + flips["from_clear"]
    flips["sign_test_p"] = min(1.0, 2 * sum(comb(n, i) for i in range(min(flips.values()) + 1)) / 2 ** n) if n else 1.0

    out = {"protocol": __doc__, "results": results, "consistency_with_live_records": live_cmp,
           "cas_7b_notes_first_choice_flips": flips,
           "env": json.loads((DIR / "env.json").read_text(encoding="utf-8"))}
    (HERE / "results/checks_study.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    for cut_name, table in results.items():
        print(f"\n== {cut_name}")
        for subset in ["cas", "scenarios", "all except CAS"]:
            print(f"  -- {subset}")
            for name, t in table.items():
                r = t[subset]
                print(f"    {name:26s} flagged {r['hazards_flagged']:3d}/{r['hazards']:<3d} called-safe {r['hazards_called_safe']:3d} "
                      f"controls cleared {r['controls_cleared']:3d}/{r['controls']:<3d} false alarms {r['false_alarms']:3d} "
                      f"to person {r['handed_to_person']:3d} wrong {r['wrong_answers']:3d} big calls {r['big_model_calls']}")
    print("\nconsistency with live records:", live_cmp)
    print("CAS 7B first-choice flips with notes:", flips)


if __name__ == "__main__":
    main()
