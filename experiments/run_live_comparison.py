"""Run the four-step system and the simpler systems of the report on the same checks, then tabulate.

Systems (all on CPU with the Q4_K_M GGUF models, cutoff 0.995 at every step):
  small       Qwen2.5-1.5B alone, no look-up
  large       Qwen2.5-7B alone, no look-up
  rag_always  Qwen2.5-1.5B with the document look-up on every check
  cascade     the four steps: 1.5B -> look-up + 1.5B -> 7B -> defer
Check sets: the 40 fixed-policy checklist cases, the 18 incident-derived checks, the 120
LabSafety Bench scenario checks and the 169 CAS Chemical Safety Library checks (build_cas_cases.py).
Results go to experiments/results/live/.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).parent
SMALL = ".cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf"
LARGE = ".cache/defer/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
SETS = {"checklist": "checklist_cases.json", "incidents": "incident_cases.json",
        "incidents_followup": "incident_followup.json", "scenarios": "scenario_cases.json",
        "cas": "cas_cases.json"}
MODES = ("small", "large", "rag_always", "cascade")
OUT = HERE / "results/live"


def run(sets, modes, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sets:
        for mode in modes:
            target = OUT / f"{name}__{mode}.json"
            if target.exists() and not force:
                continue
            cmd = [sys.executable, str(HERE / "live_cascade.py"), "--cases", str(HERE / SETS[name]),
                   "--small", SMALL, "--large", LARGE, "--mode", mode, "--output", str(target)]
            if mode in ("rag_always", "cascade"):
                cmd.append("--library")
            print(f"== {name} / {mode}", flush=True)
            subprocess.run(cmd, check=True, cwd=HERE.parent)


def table():
    rows = []
    for name in SETS:
        for mode in MODES:
            path = OUT / f"{name}__{mode}.json"
            if not path.exists():
                continue
            m = json.loads(path.read_text(encoding="utf-8"))["metrics"]
            c = m["confusion"]
            hazards = sum(c["flag"].values())
            controls = sum(c["clear"].values())
            rows.append({
                "set": name, "system": mode, "checks": m["cases"], "answered": m["answered"],
                "wrong": m["wrong_answers"], "deferred": m["deferrals"],
                "hazards_flagged": f"{c['flag']['flag']}/{hazards}",
                "hazards_cleared": c["flag"]["clear"],
                "controls_cleared": f"{c['clear']['clear']}/{controls}" if controls else "-",
                "false_alarms": c["clear"]["flag"],
                "small_calls": m.get("small_model_calls"), "large_calls": m["large_model_calls"],
                "lookups": m["retrieval_calls"],
                "mean_input_tokens": round(m["mean_input_tokens"], 1),
                "mean_seconds_per_check": round(m["mean_scoring_seconds"], 2),
            })
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if rows:
        keys = list(rows[0])
        lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
        (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    parser.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES))
    parser.add_argument("--force", action="store_true", help="Re-run even if a result file exists")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    if not args.table_only:
        run(args.sets, args.modes, args.force)
    table()
