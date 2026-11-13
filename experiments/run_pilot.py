"""Pilot experiments for the Know When to Defer project (LabSafety Bench, text-only MCQs).

For each (model, condition) we score a fixed evaluation set of 200 questions:
  * the 80 text questions of the benchmark's human-baseline subset (`sampledQA`), plus
  * 120 further text questions drawn at random (seed 0) from the remaining `QA` split.
The answer distribution over A-D is read from the next-token logits after the chat
prompt (no free-form generation), which gives both a prediction and a confidence.

Conditions
  zeroshot : question only
  rag      : top-2 retrieved "reference notes" prepended. The knowledge base is the expert
             explanations of the 432 text questions NOT in the evaluation set (so no answer of an
             evaluated question can be retrieved); near-duplicates (cosine > 0.95) are excluded.

Output: results/<tag>.jsonl (resumable; one line per question).
"""
import json, os, sys, time
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
torch.set_num_threads(8)
L = ["A", "B", "C", "D"]

RUNS = [  # (tag, model id, dtype, condition) -- cheapest first, 3B last
    ("qwen2.5-1.5b_zeroshot", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32, "zeroshot"),
    ("qwen2.5-0.5b_zeroshot", "Qwen/Qwen2.5-0.5B-Instruct", torch.float32, "zeroshot"),
    ("qwen2.5-1.5b_rag", "Qwen/Qwen2.5-1.5B-Instruct", torch.float32, "rag"),
    ("smollm2-1.7b_zeroshot", "HuggingFaceTB/SmolLM2-1.7B-Instruct", torch.float32, "zeroshot"),
    ("qwen3-1.7b_zeroshot", "Qwen/Qwen3-1.7B", torch.float32, "zeroshot"),
    ("qwen2.5-3b_zeroshot", "Qwen/Qwen2.5-3B-Instruct", torch.bfloat16, "zeroshot"),
]
SYSTEM = "You are a laboratory safety expert. Reply with only the letter of the correct option."


def build_eval():
    d = load_dataset("yujunzhou/LabSafety_Bench", "MCQ")
    qa, samp = d["QA"], d["sampledQA"]
    by_text = {qa[i]["Question"].strip(): i for i in range(len(qa))}
    items, used = [], set()
    for r in samp:
        i = by_text.get(r["Question"].strip())
        if i is not None: used.add(i)
        items.append({"id": f"S{len(items)}", "source": "human_subset", "qa_index": i, **{k: r[k] for k in ("Question", "Correct Answer", "Category", "Topic", "Level")}})
    rest = [i for i in range(len(qa)) if i not in used]
    rng = np.random.RandomState(0)
    pick = set(rng.choice(rest, 120, replace=False).tolist())
    for i in sorted(pick):
        r = qa[i]
        items.append({"id": f"R{i}", "source": "random", "qa_index": i, **{k: r[k] for k in ("Question", "Correct Answer", "Category", "Topic", "Level")}})
    kb = [{"qa_index": i, "text": qa[i]["Explanation"], "q": qa[i]["Question"]} for i in range(len(qa)) if i not in used and i not in pick]
    return items, kb, len(used)


def letter_ids(tok):
    ids = {}
    for l in L:
        cand = set()
        for s in (l, " " + l):
            enc = tok.encode(s, add_special_tokens=False)
            if enc: cand.add(enc[0])
        ids[l] = sorted(cand)
    return ids


def main():
    items, kb, n_matched = build_eval()
    print(f"eval set {len(items)} (human subset matched in QA: {n_matched}/80); KB size {len(kb)}", flush=True)
    json.dump(items, open(os.path.join(RES, "eval_items.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    retr = None
    for tag, mid, dtype, cond in RUNS:
        out = os.path.join(RES, f"{tag}.jsonl")
        done = set()
        if os.path.exists(out):
            done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
        if len(done) >= len(items):
            print(f"[skip] {tag}", flush=True); continue
        if cond == "rag" and retr is None:
            from sentence_transformers import SentenceTransformer
            emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
            K = emb.encode([k["q"] + "\n" + k["text"] for k in kb], normalize_embeddings=True, batch_size=32)
            Q = emb.encode([it["Question"] for it in items], normalize_embeddings=True, batch_size=32)
            Kq = emb.encode([k["q"] for k in kb], normalize_embeddings=True, batch_size=32)
            retr = {}
            for j, it in enumerate(items):
                s = K @ Q[j]; s[(Kq @ Q[j]) > 0.95] = -1          # drop near-duplicate questions
                top = np.argsort(-s)[:2]
                retr[it["id"]] = [(kb[t]["text"], float(s[t])) for t in top]
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).eval()
        except Exception as e:
            print(f"[fail-load] {tag}: {type(e).__name__}: {str(e)[:200]}", flush=True); continue
        ids = letter_ids(tok)
        t_run = time.time()
        with open(out, "a", encoding="utf-8") as fh:
            for it in items:
                if it["id"] in done: continue
                user = it["Question"] + "\nAnswer with A, B, C or D."
                if cond == "rag":
                    notes = "\n".join(f"[{k+1}] {t}" for k, (t, _) in enumerate(retr[it["id"]]))
                    user = "Reference notes:\n" + notes + "\n\nQuestion: " + user
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                x = tok(prompt, return_tensors="pt")
                t0 = time.time()
                with torch.no_grad():
                    lg = model(**x).logits[0, -1].float()
                sc = torch.stack([torch.logsumexp(lg[ids[l]], 0) for l in L])
                p = torch.softmax(sc, 0).tolist()
                gold = it["Correct Answer"].strip()[:1].upper()
                pred = L[int(np.argmax(p))]
                rec = {"id": it["id"], "source": it["source"], "category": it["Category"], "topic": it["Topic"], "level": it["Level"],
                       "gold": gold, "probs": p, "pred": pred, "correct": pred == gold, "n_tokens": int(x["input_ids"].shape[1]),
                       "secs": round(time.time() - t0, 2)}
                if cond == "rag":
                    rec["retrieval_scores"] = [s for _, s in retr[it["id"]]]
                fh.write(json.dumps(rec) + "\n"); fh.flush()
        n = sum(1 for _ in open(out, encoding="utf-8"))
        acc = np.mean([json.loads(l)["correct"] for l in open(out, encoding="utf-8")])
        print(f"[done] {tag}: n={n} acc={acc:.3f} time={time.time()-t_run:.0f}s", flush=True)
        del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
