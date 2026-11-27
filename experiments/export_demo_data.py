"""Bundle recorded outputs for the interactive presentation (docs/demo). No model is run here.

Sections:
  flip       option-order check (1.5B and 7B): question text, options and the answer in each order
  budget     retrieval budget scene: per test question what retrieval did, confidence and predictor score
  dial       deferral dial: temperature-scaled option probabilities of the three cascade stages on the
             206 test questions (1.5B, 1.5B with retrieved notes, 7B), as used by replay_cascade.py
  live       recorded traces of the four-step system on every live check (all check sets)
  evidence   per check set: the 7B's top choice without the look-up notes (7B alone) and with them
             (7B step of the four-step system), on the checks that reached the 7B
  systems    live comparison table (all systems, all check sets)
  qlora      matched-coverage numbers for the fine-tuning comparison
"""
import json
from pathlib import Path
import re

import numpy as np

from predict_retrieval_benefit import Predictor, features, load as load_small
from replay_cascade import load_results, scale, split_topics

HERE = Path(__file__).parent
RES = HERE / "results"
OUT = HERE.parent / "docs/demo/demo_data.js"


def split_options(question):
    parts = re.split(r"\s(?=[A-D]: )", question)
    return parts[0].strip(), [re.sub(r"^[A-D]:\s*", "", p).strip().rstrip(",").strip() for p in parts[1:]]


def main():
    items_list = sorted(json.loads((HERE / "gpu_results/a/items.json").read_text(encoding="utf-8")),
                        key=lambda i: i["id"])
    items = {i["id"]: i for i in items_list}

    def question(qid):
        stem, options = split_options(items[qid]["question"])
        return {"id": qid, "stem": stem, "options": options, "key": items[qid]["gold"],
                "category": items[qid]["category"], "topic": items[qid]["topic"]}

    flip = {}
    for name, path in (("1.5B", "confidence_check.json"), ("7B", "confidence_check_7b.json")):
        rows = json.loads((RES / path).read_text(encoding="utf-8"))["rows"]
        flip[name] = [{**question(r["id"]),
                       "answers": [p["letter_score"] for p in r["rotations"]],
                       "confidence": [round(p["confidence"], 4) for p in r["rotations"]]} for r in rows]

    # retrieval budget scene (same data and split as predict_retrieval_benefit.py)
    zero, rag = load_small("zeroshot"), load_small("rag")
    split = split_topics(items_list, 624)
    dev, test = np.array(split["development"][0]), np.array(split["test"][0])
    X = features(items_list, zero)
    benefit = np.array([int(rag[i["id"]]["correct"]) - int(zero[i["id"]]["correct"]) for i in items_list])
    rb = json.loads((RES / "retrieval_benefit.json").read_text(encoding="utf-8"))
    model = Predictor(rb["lambda"]).fit(X[dev], benefit[dev])
    pscore = model.score(X[test])
    retrieval = json.loads((HERE / "gpu_results/a/retrieval.json").read_text(encoding="utf-8"))
    budget = []
    for j, i in enumerate(test):
        qid = items_list[i]["id"]
        z, r = zero[qid], rag[qid]
        budget.append({**question(qid), "zero": z["pred"], "zero_conf": round(max(z["probs"]), 4),
                       "rag": r["pred"], "rag_conf": round(max(r["probs"]), 4),
                       "benefit": int(benefit[i]), "predictor": round(float(pscore[j]), 4),
                       "notes": [items[n]["explanation"][:500] for n in retrieval[qid]["ids"]]})

    # deferral dial: scaled probabilities, cascade small -> rag -> large
    ritems, gold, stages = load_results()
    temps = json.loads((RES / "cascade_replay.json").read_text(encoding="utf-8"))["temperatures"]
    rsplit = split_topics(ritems, 624)
    rtest = rsplit["test"][0]
    scaled = {s: scale(stages[s]["probs"], temps[s]) for s in ("small", "rag", "large")}
    dial = [{"id": ritems[i]["id"], "key": ritems[i]["gold"],
             **{s: [round(float(x), 4) for x in scaled[s][i]] for s in scaled}} for i in rtest]

    live = []
    for path in sorted((RES / "live").glob("*__cascade.json")):
        set_name = path.stem.split("__")[0]
        cases_file = {"checklist": "checklist_cases.json", "incidents": "incident_cases.json",
                      "incidents_followup": "incident_followup.json", "scenarios": "scenario_cases.json",
                      "cas": "cas_cases.json"}[set_name]
        cases = {c["id"]: c for c in json.loads((HERE / cases_file).read_text(encoding="utf-8"))["cases"]}
        alone_path = RES / "live" / f"{set_name}__large.json"
        alone = ({r["id"]: r["decision"] for r in json.loads(alone_path.read_text(encoding="utf-8"))["rows"]}
                 if alone_path.exists() else {})
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            case = cases[row["id"]]
            live.append({"set": set_name, "id": row["id"], "text": case["scenario"],
                         "expected": row["expected"], "decision": row["decision"],
                         "alone_7b": alone.get(row["id"]),
                         "stages": {k: {f: v[f] for f in ("model", "choice", "confidence", "options", "accepted",
                                                         "cutoff", "seconds") if f in v}
                                    for k, v in row["stages"].items()},
                         "source": row.get("source"), "handoff": row.get("handoff"),
                         "hidden_outcome": case.get("hidden_outcome") or case.get("benchmark_consequence"),
                         "origin_url": case.get("origin_url"), "pair": case.get("counterfactual_for")})

    # evidence effect: the 7B's top choice on the same checks, without the look-up notes (7B alone)
    # and with them (the 7B step of the four-step system)
    evidence = {}
    for path in sorted((RES / "live").glob("*__cascade.json")):
        set_name = path.stem.split("__")[0]
        alone_path = RES / "live" / f"{set_name}__large.json"
        if not alone_path.exists():
            continue
        alone = {r["id"]: r for r in json.loads(alone_path.read_text(encoding="utf-8"))["rows"]}
        without, with_notes, cleared = {}, {}, {"alone": [], "with_notes": []}
        reached = 0
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            if "large" not in row["stages"]:
                continue
            reached += 1
            a, w = alone[row["id"]]["stages"]["large"]["choice"], row["stages"]["large"]["choice"]
            without[a] = without.get(a, 0) + 1
            with_notes[w] = with_notes.get(w, 0) + 1
            if row["expected"] == "flag":
                if alone[row["id"]]["decision"] == "clear":
                    cleared["alone"].append(row["id"])
                if row["decision"] == "clear":
                    cleared["with_notes"].append(row["id"])
        evidence[set_name] = {"reached_7b": reached, "top_choice_without_notes": without,
                              "top_choice_with_notes": with_notes, "hazards_cleared": cleared}

    systems = json.loads((RES / "live/summary.json").read_text(encoding="utf-8"))
    qlora = json.loads((RES / "qlora/matched_coverage.json").read_text(encoding="utf-8"))
    bundle = {"flip": flip, "budget": budget, "budget_summary": {k: rb[k] for k in ("budgets", "test_never",
                                                                                      "test_always", "labels")},
              "dial": dial, "live": live, "systems": systems, "evidence": evidence,
              "qlora": {k: {"matched": qlora[k]["matched_coverage"], "auroc": qlora[k]["auroc_on_substantive_answers"],
                            "raw": qlora[k]["raw"]} for k in ("frozen", "ordinary", "abstention")}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.DEMO = " + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB): {len(budget)} budget, {len(dial)} dial, "
          f"{len(live)} live traces")


if __name__ == "__main__":
    main()
