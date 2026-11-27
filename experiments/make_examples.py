"""Pick concrete examples for the write-up from the saved predictions (no model runs).

1. One benchmark question of each question type, with options, key and how many of the 11 models
   answered it correctly zero-shot.
2. Three traces for Qwen2.5-1.5B on the test split: retrieval fixes an answer, retrieval breaks an
   answer, and a question where both the small and the large model stay unsure (the system defers).
Writes experiments/results/examples.json and examples.md.
"""
import json
from pathlib import Path
import re

import numpy as np

from analyze_gpu import qtype
from replay_cascade import fit_temperature, scale

HERE = Path(__file__).parent
RES = HERE / "gpu_results"
LETTERS = "ABCD"
MODELS = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b",
          "smollm2-1.7b", "mistral-7b", "olmo2-7b", "llama3-8b"]


def load(tag, cond):
    path = next(RES.glob(f"*/{tag}__{cond}.jsonl"))
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def split_options(question):
    parts = re.split(r"\s(?=[A-D]: )", question)
    return parts[0].strip(), [p.strip().rstrip(",").strip() for p in parts[1:]]


def main():
    items = {it["id"]: it for it in json.loads((RES / "a/items.json").read_text(encoding="utf-8"))}
    retrieval = json.loads((RES / "a/retrieval.json").read_text(encoding="utf-8"))
    zero = {m: load(m, "zeroshot") for m in MODELS}
    splits = json.loads((HERE / "results/cascade_replay.json").read_text(encoding="utf-8"))["splits"]
    test = splits["test"]["items"]
    calibration = splits["calibration"]["items"]

    # 1. one question per type: the shortest question of each type in the human-baseline subset
    by_type = {}
    for qid, it in sorted(items.items()):
        t = qtype(it["question"])
        if it["human_subset"]:
            by_type.setdefault(t, []).append(qid)
    questions = []
    for t, ids in by_type.items():
        qid = min(ids, key=lambda i: len(items[i]["question"]))
        stem, options = split_options(items[qid]["question"])
        questions.append({"type": t, "id": qid, "stem": stem, "options": options, "key": items[qid]["gold"],
                          "category": items[qid]["category"], "level": items[qid]["level"],
                          "models_correct": sum(zero[m][qid]["correct"] for m in MODELS)})

    # 2. traces for Qwen2.5-1.5B (small) and Qwen2.5-7B (large), temperatures fitted on calibration
    small_z, small_r = zero["qwen2.5-1.5b"], load("qwen2.5-1.5b", "rag")
    large = zero["qwen2.5-7b"]
    def temp(run):
        p = np.array([run[i]["probs"] for i in calibration])
        return fit_temperature(p, np.array([LETTERS.index(items[i]["gold"]) for i in calibration]))
    t_small, t_rag, t_large = temp(small_z), temp(small_r), temp(large)
    def view(run, qid, t):
        p = scale(np.array([run[qid]["probs"]]), t)[0]
        return {"answer": LETTERS[int(p.argmax())], "confidence": round(float(p.max()), 3),
                "probabilities": {l: round(float(x), 3) for l, x in zip(LETTERS, p)}}
    def trace(qid, label):
        stem, options = split_options(items[qid]["question"])
        notes = [items[j]["explanation"] for j in retrieval[qid]["ids"]]
        return {"label": label, "id": qid, "stem": stem, "options": options, "key": items[qid]["gold"],
                "small_zero_shot": view(small_z, qid, t_small),
                "small_with_retrieved_notes": view(small_r, qid, t_rag),
                "large_zero_shot": view(large, qid, t_large),
                "retrieved_notes": [n[:400] + ("..." if len(n) > 400 else "") for n in notes]}
    short = sorted(test, key=lambda i: len(items[i]["question"]))
    fixes = [i for i in short if not small_z[i]["correct"] and small_r[i]["correct"]]
    breaks = [i for i in short if small_z[i]["correct"] and not small_r[i]["correct"]]
    unsure = [i for i in short
              if view(small_z, i, t_small)["confidence"] < 0.6 and view(large, i, t_large)["confidence"] < 0.6
              and not small_z[i]["correct"] and not large[i]["correct"]]
    traces = [trace(fixes[0], "Retrieval fixes the answer"), trace(breaks[0], "Retrieval breaks the answer"),
              trace(unsure[0], "Both models unsure and both wrong: deferring avoids an error")]
    counts = {"test_questions": len(test), "retrieval_fixed": len(fixes), "retrieval_broke": len(breaks),
              "both_unsure_below_0.6_and_both_wrong": len(unsure)}

    out = {"question_types": questions, "traces": traces, "counts": counts,
           "temperatures": {"small": t_small, "small_rag": t_rag, "large": t_large}}
    (HERE / "results/examples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    md = ["# Example questions", ""]
    for q in questions:
        md += [f"**{q['type']}** ({q['id']}, {q['level']}; {q['models_correct']}/11 models correct)", "",
               q["stem"], ""] + [f"- {o}" for o in q["options"]] + ["", f"Key: **{q['key']}**", ""]
    md += ["# Traces (Qwen2.5-1.5B, test split)", ""]
    for t in traces:
        md += [f"## {t['label']} ({t['id']}, key {t['key']})", "", t["stem"], ""] + [f"- {o}" for o in t["options"]]
        md += ["", f"- 1.5B alone: {t['small_zero_shot']['answer']} ({t['small_zero_shot']['confidence']})",
               f"- 1.5B with retrieved notes: {t['small_with_retrieved_notes']['answer']} "
               f"({t['small_with_retrieved_notes']['confidence']})",
               f"- 7B alone: {t['large_zero_shot']['answer']} ({t['large_zero_shot']['confidence']})", ""]
    (HERE / "results/examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    print("\n".join(md))


if __name__ == "__main__":
    main()
