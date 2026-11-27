"""Run a source-grounded cascade on a small scenario evaluation."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter

from replay_cascade import LETTERS, upper_error

DEFAULT_CASES = Path(__file__).with_name("grounded_cases.json")
DECISIONS = {
    "flag": "Flag the concern described in the check",
    "clear": "No issue is apparent for the specific check described",
    "defer": "Refer the check to the lab supervisor because essential information is missing",
    "invalid": "The question asks for a different check",
}


def retrieve(scenario, sources):
    words = Counter(re.findall("[a-z]+", scenario.lower()))
    ranked = [(sum(words[term] for term in source["terms"].split()), source) for source in sources]
    n, source = max(ranked, key=lambda row: row[0])
    return source if n else None


def check(model, question, hint, choices, cutoff):
    started = perf_counter()
    probs, n_tokens = model.score(question, hint)
    best = int(probs.argmax())
    choice = choices[best]
    accepted = choice != "invalid" and probs[best] >= cutoff
    return {
        "model": model.name, "choice": choice, "confidence": float(probs[best]),
        "input_tokens": int(n_tokens), "seconds": perf_counter() - started, "accepted": bool(accepted),
        "cutoff": cutoff,
        "options": {name: float(p) for name, p in zip(choices, probs)},
    }


def keyword_search(scenario, sources):
    source = retrieve(scenario, sources)
    return {k: source[k] for k in ("id", "section", "url", "hint")} if source else None


def handoff(row):
    """Step 4 of the report: show the options the system was weighing, the evidence and the reason."""
    last = list(row["stages"].values())[-1]
    ranked = sorted(((p, name) for name, p in last["options"].items() if name != "invalid"), reverse=True)
    if last["accepted"] and last["choice"] == "defer":
        reason = "The model judged that essential information is missing from the description."
    else:
        reason = (f"Not confident enough at any step: the most likely answer was "
                  f"'{DECISIONS[last['choice']]}' with confidence {last['confidence']:.2f}, below the "
                  f"{last['cutoff']} cutoff.")
    source = row.get("source")
    return {
        "message": "Please check with the lab supervisor or safety officer, or consult the safety data sheet.",
        "reason": reason,
        "options_considered": [{"option": DECISIONS[name], "probability": round(p, 3)} for p, name in ranked[:2]],
        "evidence": ({"hint": source["hint"], "section": source["section"], "url": source["url"]}
                     if source else None),
    }


def evaluate(data, load_small, load_large, thresholds, search=None, mode="cascade"):
    """mode: cascade (the four steps), small (step 1 only), rag_always (small model with the
    looked-up hint on every check) or large (the large model alone). Unanswered checks are deferred."""
    search = search or (lambda text: keyword_search(text, data["sources"]))
    results, pending, prepared = [], [], []
    for i, case in enumerate(data["cases"]):
        order = list(DECISIONS)
        shift = (i // 2 + 2 * (i % 2)) % 4
        choices = order[shift:] + order[:shift]
        options = [f"{letter}: {DECISIONS[label]}" for letter, label in zip(LETTERS, choices)]
        question = "\n".join([case["scenario"], "Which action fits the stated check?", *options])
        row = {"id": case["id"], "expected": case["expected"], "topic": case.get("topic"),
               "stages": {}, "decision": None}
        row.update({key: case[key] for key in ("origin_url", "counterfactual_for", "source_scenario")
                    if key in case})
        results.append(row)
        prepared.append((row, case, question, choices))

    def look_up(row, case):
        started = perf_counter()
        row["source"] = search(case["scenario"])
        row["retrieval_seconds"] = perf_counter() - started
        return row["source"]["hint"] if row["source"] else None

    if mode in ("cascade", "small", "rag_always"):
        with ExitStack() as stack:
            small = load_small(stack)
            for row, case, question, choices in prepared:
                if mode == "rag_always":
                    stage = check(small, question, look_up(row, case), choices, thresholds[1])
                    row["stages"]["small_with_lookup"] = stage
                    row["decision"] = stage["choice"] if stage["accepted"] else None
                    continue
                first = check(small, question, None, choices, thresholds[0])
                row["stages"]["small"] = first
                if first["accepted"]:
                    row["decision"] = first["choice"]
                if row["decision"] is not None or mode == "small":
                    continue
                hint = look_up(row, case)
                if hint:
                    second = check(small, question, hint, choices, thresholds[1])
                    row["stages"]["grounded_retry"] = second
                    if second["accepted"]:
                        row["decision"] = second["choice"]
                if row["decision"] is None:
                    pending.append((row, question, hint, choices))
            del small
    elif mode == "large":
        pending = [(row, question, None, choices) for row, _, question, choices in prepared]

    with ExitStack() as stack:
        if pending and load_large and mode in ("cascade", "large"):
            large = load_large(stack)
            for row, question, hint, choices in pending:
                third = check(large, question, hint, choices, thresholds[2])
                row["stages"]["large"] = third
                if third["accepted"]:
                    row["decision"] = third["choice"]
    for row in results:
        if row["decision"] in (None, "invalid"):
            row["decision"] = "defer"
        if row["decision"] == "defer":
            row["handoff"] = handoff(row)
    return results


def summarize(rows):
    counts = Counter((r["expected"], r["decision"]) for r in rows)
    stage_timings = {}
    for row in rows:
        for name, stage in row["stages"].items():
            stage_timings.setdefault(name, []).append(stage["seconds"])
    answered = [r for r in rows if r["decision"] in ("flag", "clear")]
    labelled = [r for r in rows if r.get("topic") and r.get("source")]
    return {
        "cases": len(rows),
        "answered": len(answered),
        "wrong_answers": sum(r["decision"] != r["expected"] for r in answered),
        "hazards_flagged": counts["flag", "flag"], "hazards_cleared": counts["flag", "clear"],
        "false_alarms": counts["clear", "flag"],
        "ambiguous_deferred": counts["defer", "defer"],
        "deferrals": sum(r["decision"] == "defer" for r in rows),
        "retrieval_calls": sum("retrieval_seconds" in r for r in rows),
        "retrievals_returning_text": sum(bool(r.get("source")) for r in rows),
        # Only meaningful for cases whose topic label names a keyword source (grounded_cases.json).
        "retrieval_topic_matches": (sum(r["source"]["id"] == r["topic"] for r in labelled)
                                    if labelled else None),
        "small_model_calls": sum("small" in r["stages"] or "small_with_lookup" in r["stages"]
                                 or "grounded_retry" in r["stages"] for r in rows),
        "large_model_calls": sum("large" in r["stages"] for r in rows),
        "confusion": {x: {y: counts[x, y] for y in ("flag", "clear", "defer")}
                      for x in ("flag", "clear", "defer")},
        "mean_scoring_seconds": sum(map(sum, stage_timings.values())) / len(rows),
        "stage_seconds": {name: {"calls": len(times), "first": times[0],
                                 "subsequent_mean": sum(times[1:]) / (len(times) - 1) if len(times) > 1 else None}
                          for name, times in stage_timings.items()},
        "mean_input_tokens": sum(sum(s["input_tokens"] for s in r["stages"].values())
                                 for r in rows) / len(rows),
    }


def assess_answered_error(rows, protocol):
    answered = [row for row in rows if row["decision"] in ("flag", "clear")]
    wrong = sum(row["decision"] != row["expected"] for row in answered)
    n = len(answered)
    bound = upper_error(wrong, n, alpha=1 - protocol["one_sided_confidence"])
    return {
        "answered": n, "wrong": wrong, "coverage": n / len(rows),
        "wrong_given_answer": wrong / n if n else None,
        "one_sided_exact_upper_error": bound,
        "nominal_bound_at_or_below_target": bound <= protocol["target_answered_error"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--small", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--large", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--small-only", action="store_true", help="Defer after the grounded retry")
    parser.add_argument("--thresholds", nargs=3, type=float, default=(0.995, 0.995, 0.995))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/grounded_scenarios.json"))
    parser.add_argument("--mode", default="cascade", choices=["cascade", "small", "rag_always", "large"],
                        help="cascade: all four steps; small: small model alone; rag_always: small model with "
                             "the looked-up hint on every check; large: large model alone")
    parser.add_argument("--library", action="store_true",
                        help="Look up the OSHA/Stanford document library (safety_library.py) instead of the "
                             "eight keyword-matched notes in grounded_cases.json")
    args = parser.parse_args()
    if args.small_only and args.mode != "cascade":
        parser.error("--small-only applies to the cascade mode only")
    if not all(0 <= x <= 1 for x in args.thresholds):
        parser.error("thresholds must lie between zero and one")
    case_bytes = args.cases.read_bytes()
    data = json.loads(case_bytes)
    source_bytes = case_bytes
    if "sources" not in data:
        source_bytes = DEFAULT_CASES.read_bytes()
        data["sources"] = json.loads(source_bytes)["sources"]
    if not data["cases"]:
        parser.error("case file must contain at least one scenario")
    cases = data["cases"]
    if len({c["id"] for c in cases}) != len(cases) or any(c["expected"] not in DECISIONS or c["expected"] == "invalid" for c in cases):
        parser.error("cases must have unique IDs and flag, clear, or defer labels")
    protocol = data.get("protocol")
    if protocol:
        actual = (Path(args.small).name, Path(args.large).name)
        required = ("qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")
        if args.small_only or list(args.thresholds) != protocol["thresholds"] or actual != required:
            parser.error("this protocol fixes both Q4_K_M models and all three thresholds")
        random.Random(protocol["case_order_seed"]).shuffle(cases)

    def load(name, stack):
        if name.lower().endswith(".gguf"):
            from gguf_model import GgufModel
            model = GgufModel(name)
            stack.callback(model.close)
            return model
        from lab_model import LabModel
        return LabModel(name, args.device)

    search, library_info = None, None
    if args.library:
        from safety_library import DOCUMENTS, SafetyLibrary
        library = SafetyLibrary()
        search = library.search
        library_info = {"method": library.method, "passages": len(library.chunks),
                        "documents": [{"title": d["title"], "url": d["url"]} for d in DOCUMENTS],
                        "documents_sha256": library.fingerprint}

    started = perf_counter()
    uses_large = args.mode in ("cascade", "large") and not args.small_only
    rows = evaluate(data, lambda stack: load(args.small, stack),
                    (lambda stack: load(args.large, stack)) if uses_large else None,
                    args.thresholds, search=search, mode=args.mode)
    output = {"mode": args.mode, "small": args.small if args.mode != "large" else None,
              "large": args.large if uses_large else None,
              "thresholds": args.thresholds, "wall_seconds": perf_counter() - started,
              "cases_sha256": sha256(case_bytes).hexdigest(),
              "retrieval": library_info or {"method": "keyword notes",
                                            "source_file_sha256": sha256(source_bytes).hexdigest()},
              "metrics": summarize(rows), "rows": rows}
    if protocol:
        output["protocol"] = protocol
        output["risk_assessment"] = assess_answered_error(rows, protocol)
        output["risk_assessment"]["prespecified_configuration"] = args.mode == "cascade" and not args.library
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
