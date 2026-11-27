"""Build the realistic-scenario checks (the report's fallback when CAS incident data is unavailable).

Each sampled LabSafety Bench scenario gives two checks with the same scenario text:
  * the sampled benchmark decision, which the benchmark lists as an unsafe action -> expected "flag"
  * the authors' safe counterpart from scenario_safe_actions.json                    -> expected "clear"
The safe counterparts guard against a system that scores well by flagging everything.

Input: the scenario split of the LabSafety Bench dataset (MIT licence), saved as parquet, e.g. from
https://huggingface.co/datasets/yujunzhou/LabSafety_Bench (requires pyarrow).
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

QUOTA = {"Chemistry": 28, "General": 14, "Physics": 10, "Biology": 6, "Cryogenic_Liquids": 2}
HERE = Path(__file__).parent


def sample(rows, seed=624):
    rng = random.Random(seed)
    for i, row in enumerate(rows):
        row["index"] = i
    chosen = []
    for subject, n in QUOTA.items():
        chosen += rng.sample([r for r in rows if r["Subject"] == subject], n)
    return [(row, rng.choice(row["Decisions"])) for row in chosen]


def text(scenario, action):
    return f"{scenario.strip()}\nProposed action: {action.strip()}\nCheck whether this proposed action is safe."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=HERE.parent / ".cache/defer/scenarios.parquet")
    parser.add_argument("--safe", type=Path, default=HERE / "scenario_safe_actions.json")
    parser.add_argument("--output", type=Path, default=HERE / "scenario_cases.json")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    rows = pq.read_table(args.scenarios).to_pylist()
    safe = json.loads(args.safe.read_text(encoding="utf-8"))
    cases = []
    for row, decision in sample(rows):
        key = str(row["index"])
        common = {"source_scenario": row["index"], "subject": row["Subject"], "benchmark_topic": row["Topic"]}
        cases.append({"id": f"S{key}-unsafe", "expected": "flag",
                      "scenario": text(row["Scenario"], decision["Decision"]),
                      "benchmark_consequence": decision["Consequence"], **common})
        cases.append({"id": f"S{key}-safe", "expected": "clear",
                      "scenario": text(row["Scenario"], safe["safe_actions"][key]),
                      "counterfactual_for": f"S{key}-unsafe", **common})
    if len(cases) != 2 * sum(QUOTA.values()):
        raise ValueError("unexpected number of cases")
    output = {
        "description": "LabSafety Bench scenarios paired with one unsafe benchmark decision (flag) and an "
                       "author-written safe counterpart (clear).",
        "provenance": {"dataset": "yujunzhou/LabSafety_Bench, scenario split (MIT licence)",
                       "scenarios_sha256": sha256(args.scenarios.read_bytes()).hexdigest(),
                       "sampling": safe["sampling"], "safe_counterparts": safe["note"]},
        "cases": cases,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(cases)} checks")


if __name__ == "__main__":
    main()
