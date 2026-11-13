"""Compare the earlier CPU pilot (fp32, 200 questions) with the GPU runs (fp16) on the same questions."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
items = json.load(open(os.path.join(HERE, "results", "eval_items.json"), encoding="utf-8"))
qid = {it["id"]: f"Q{it['qa_index']:03d}" for it in items}
out = {}
for tag in ("qwen2.5-0.5b", "qwen2.5-1.5b"):
    cpu_p = os.path.join(HERE, "results", f"{tag}_zeroshot.jsonl")
    gpu_p = os.path.join(HERE, "gpu_results", "a", f"{tag}__zeroshot.jsonl")
    if not (os.path.exists(cpu_p) and os.path.exists(gpu_p)):
        continue
    cpu = {qid[r["id"]]: r for r in map(json.loads, open(cpu_p, encoding="utf-8"))}
    gpu = {r["id"]: r for r in map(json.loads, open(gpu_p, encoding="utf-8")) if r["id"] in cpu}
    ks = sorted(cpu)
    agree = np.mean([cpu[k]["pred"] == gpu[k]["pred"] for k in ks])
    dp = max(abs(a - b) for k in ks for a, b in zip(cpu[k]["probs"], gpu[k]["probs"]))
    out[tag] = {"n": len(ks), "cpu_acc": float(np.mean([cpu[k]["correct"] for k in ks])), "gpu_acc": float(np.mean([gpu[k]["correct"] for k in ks])),
                "prediction_agreement": float(agree), "max_abs_prob_diff": float(dp)}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "gpu_results", "cpu_gpu_consistency.json"), "w"), indent=1)
