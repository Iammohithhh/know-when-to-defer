"""Build checks_gpu.py / checks_gpu.ipynb: embed the 347 checks, their option order and the live system's notes."""
import base64, gzip, json
from pathlib import Path

HERE = Path(__file__).parent
EXP = HERE.parent
SETS = {"checklist": "checklist_cases.json", "incidents": "incident_cases.json",
        "incidents_followup": "incident_followup.json", "scenarios": "scenario_cases.json", "cas": "cas_cases.json"}
ORDER = ["flag", "clear", "defer", "invalid"]

cases = []
for name, fname in SETS.items():
    data = json.loads((EXP / fname).read_text(encoding="utf-8"))
    live = {r["id"]: r for r in json.loads((EXP / f"results/live/{name}__rag_always.json").read_text(encoding="utf-8"))["rows"]}
    for i, case in enumerate(data["cases"]):
        # option order exactly as the live system showed it (identical across its four runs; the rotation
        # formula in the current live_cascade.py no longer reproduces it, so it is read from the records)
        row = live[case["id"]]
        choices = list(next(iter(row["stages"].values()))["options"])
        assert sorted(choices) == sorted(ORDER), choices
        cases.append({"set": name, "id": case["id"], "expected": case["expected"], "scenario": case["scenario"],
                      "choices": choices, "hint": (row.get("source") or {}).get("hint")})
assert len({(c["set"], c["id"]) for c in cases}) == len(cases)
blob = base64.b64encode(gzip.compress(json.dumps(cases).encode("utf-8"))).decode("ascii")
src = (HERE / "checks_template.py").read_text(encoding="utf-8").replace("__CASES_B64__", blob)
(HERE / "checks_gpu.py").write_text(src, encoding="utf-8")
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": src.splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "checks_gpu.ipynb").write_text(json.dumps(nb), encoding="utf-8")
print(f"{len(cases)} checks, {sum(1 for c in cases if c['hint'])} with notes; "
      f"notebook {len(json.dumps(nb)) / 1024:.0f} KB")
