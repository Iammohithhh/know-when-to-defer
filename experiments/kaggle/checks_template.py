"""Know When to Defer: score models on the 347 safety checks (Kaggle, GPU T4 x2).

Check sets (same files as the live comparison): checklist 40, incidents 6, incidents follow-up 12,
LabSafety Bench scenarios 120 (60 hazards, 60 safe controls), CAS Chemical Safety Library 169 (all hazards).
Each check is the same four-option question the live system saw (options rotated per check exactly as in
live_cascade.evaluate). Two conditions:
  plain  the check alone (every model)
  notes  the check with the reference notes the live system retrieved for it (taken from the live
         rag_always runs), formatted as in lab_model / gguf_model; only Qwen2.5-1.5B and Qwen2.5-7B, so the
         original four-step system can be rebuilt on the same GPU and precision as the panel.
Prompt, chat rendering and letter scoring are identical to readers_gpu / labsafety_gpu.

Output (/kaggle/working): checks/<name>__<condition>.jsonl, checks/env.json, checks/progress.log, checks.zip
"""
import base64, gc, gzip, json, os, shutil, subprocess, sys, time, traceback

KAGGLE = os.path.isdir("/kaggle/working")
if KAGGLE:
    # keep downloads inside /kaggle/working: in the previous run the container's root disk became read-only
    # after ~14 models, which broke the 8B downloads
    os.environ["HF_HOME"] = "/kaggle/working/hf_home"
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.5", "accelerate"],
                   check=False)

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer

transformers.utils.logging.set_verbosity_error()
SMOKE = int(os.environ.get("SMOKE", "0"))
OUT = "/kaggle/working/checks" if KAGGLE else os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_checks")
os.makedirs(OUT, exist_ok=True)
CUDA = torch.cuda.is_available()
L = "ABCD"
SYSTEM = "You are a laboratory safety expert. Reply with only the letter of the correct option."
PROBE = "Which item protects the eyes?\nA: Goggles\nB: Apron\nC: Gloves\nD: Boots\nAnswer with A, B, C or D."
DECISIONS = {
    "flag": "Flag the concern described in the check",
    "clear": "No issue is apparent for the specific check described",
    "defer": "Refer the check to the lab supervisor because essential information is missing",
    "invalid": "The question asks for a different check",
}

# (name, Hugging Face id, billions of parameters, conditions); the 8B models first while the disk is fresh
MODELS = [
    ("qwen3-8b", "Qwen/Qwen3-8B", 8.19, ("plain",)),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 7.62, ("plain", "notes")),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.54, ("plain", "notes")),
    ("qwen3-4b", "Qwen/Qwen3-4B", 4.02, ("plain",)),
    ("phi4-mini", "microsoft/Phi-4-mini-instruct", 3.84, ("plain",)),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", 3.09, ("plain",)),
    ("granite4-micro", "ibm-granite/granite-4.0-micro", 3.40, ("plain",)),
    ("gemma3-4b", "unsloth/gemma-3-4b-it", 4.30, ("plain",)),
    ("llama3-8b", "NousResearch/Meta-Llama-3-8B-Instruct", 8.03, ("plain",)),
]
if SMOKE:
    MODELS = [("smoke", os.environ["SMOKE_MODEL"], 1.5, ("plain", "notes"))]

CASES = json.loads(gzip.decompress(base64.b64decode("__CASES_B64__")).decode("utf-8"))
if SMOKE:
    CASES = CASES[:SMOKE]
LOG = open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def question_text(case, condition):
    options = [f"{letter}: {DECISIONS[label]}" for letter, label in zip(L, case["choices"])]
    text = "\n".join([case["scenario"], "Which action fits the stated check?", *options]) + "\nAnswer with A, B, C or D."
    if condition == "notes" and case.get("hint"):
        text = f"Reference notes:\n{case['hint']}\n\nQuestion: {text}"
    return text


def render(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        msgs = [{"role": "user", "content": system + "\n\n" + user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def get_tokenizer(tok):
    return getattr(tok, "tokenizer", tok)


def letter_ids(tok):
    vocab = tok.get_vocab()
    ids = {}
    for letter in L:
        cands = set()
        for s in (letter, " " + letter):
            e = tok.encode(s, add_special_tokens=False)
            if len(e) == 1:
                cands.add(e[0])
        for t in (letter, "▁" + letter, "Ġ" + letter):
            if t in vocab:
                cands.add(vocab[t])
        ids[letter] = sorted(cands)
    flat = [t for letter in L for t in ids[letter]]
    assert all(ids[letter] for letter in L) and len(flat) == len(set(flat)), f"bad letter ids {ids}"
    return ids


@torch.no_grad()
def last_logits(model, seqs, pad_id):
    m = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), m), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, m - len(s):] = torch.tensor(s, dtype=torch.long)
        att[r, m - len(s):] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    dev = model.get_input_embeddings().weight.device
    kw = dict(input_ids=ids.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev), use_cache=False)
    try:
        out = model(**kw, logits_to_keep=1)
    except TypeError:
        out = model(**kw)
    return out.logits[:, -1].float().cpu()


def free():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


def disk_report():
    used = 0
    for root, _, files in os.walk(os.environ.get("HF_HOME", "/nonexistent")):
        for f in files:
            try:
                used += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    log(f"  hf cache {used / 1e9:.1f} GB; /kaggle/working free {shutil.disk_usage(OUT).free / 1e9:.0f} GB")


def purge():
    if KAGGLE:
        shutil.rmtree(os.environ["HF_HOME"], ignore_errors=True)
        disk_report()


def load(repo, size_b):
    tok = get_tokenizer(AutoTokenizer.from_pretrained(repo))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    chain = [torch.float32] if not CUDA else [torch.float16, torch.float32] if size_b <= 5.5 else [torch.float16]
    probe = tok(render(tok, SYSTEM, PROBE), add_special_tokens=False)["input_ids"]
    for dt in chain:
        kw = {"dtype": dt}
        if CUDA:
            need = size_b * (4 if dt == torch.float32 else 2)
            kw["device_map"] = {"": 0} if need <= 13 else "auto"
            if kw["device_map"] == "auto":
                kw["max_memory"] = {i: "13GiB" for i in range(torch.cuda.device_count())}
                kw["max_memory"]["cpu"] = "24GiB"
        model = None
        for loader in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                model = getattr(transformers, loader).from_pretrained(repo, **kw).eval()
                break
            except Exception as e:
                log(f"  {loader} failed ({dt}): {type(e).__name__}: {str(e)[:300]}")
                free()
        if model is None:
            continue
        lg = last_logits(model, [probe], tok.pad_token_id)
        if torch.isfinite(lg).all():
            return tok, model, str(dt).replace("torch.", "")
        log(f"  non-finite logits with {dt}; trying next dtype")
        del model
        free()
    raise RuntimeError(f"could not load {repo}")


def run(name, repo, size_b, conditions, env):
    todo = [c for c in conditions if not os.path.exists(os.path.join(OUT, f"{name}__{c}.jsonl"))]
    if not todo:
        log(f"{name}: done already")
        return
    t0 = time.time()
    tok, model, dt = load(repo, size_b)
    lid = letter_ids(tok)
    allids = [t for letter in L for t in lid[letter]]
    env["models"][name] = {"repo": repo, "params_b": size_b, "dtype": dt, "letter_ids": lid}
    log(f"{name}: loaded {repo} as {dt} in {time.time() - t0:.0f}s")
    for cond in todo:
        prompts = [(c, tok(render(tok, SYSTEM, question_text(c, cond)), add_special_tokens=False)["input_ids"])
                   for c in CASES]
        rows, bs, i, t1 = [], 8, 0, time.time()
        while i < len(prompts):
            chunk = prompts[i:i + bs]
            try:
                logits = last_logits(model, [s for _, s in chunk], tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                free()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                log(f"  OOM -> batch {bs}")
                continue
            for (c, seq), row in zip(chunk, logits):
                if torch.isfinite(row).all():
                    probs = torch.softmax(torch.stack([torch.logsumexp(row[lid[x]], 0) for x in L]), 0).numpy()
                    mass = float(torch.softmax(row, 0)[allids].sum())
                else:
                    probs, mass = np.full(4, 0.25), 0.0
                labels = {lab: float(p) for lab, p in zip(c["choices"], probs)}
                rows.append({"set": c["set"], "id": c["id"], "expected": c["expected"], "choices": c["choices"],
                             "probs": [float(x) for x in probs], "label_probs": labels,
                             "choice": max(labels, key=labels.get), "letter_mass": mass, "n_tokens": len(seq),
                             "had_notes": cond == "notes" and bool(c.get("hint"))})
            i += len(chunk)
        with open(os.path.join(OUT, f"{name}__{cond}.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        summary = {}
        for r in rows:
            s = summary.setdefault(r["set"], {})
            key = f"{r['expected']}->{r['choice']}"
            s[key] = s.get(key, 0) + 1
        env["models"][name][cond] = {"by_set": summary, "seconds": round(time.time() - t1, 1),
                                     "median_letter_mass": float(np.median([r["letter_mass"] for r in rows]))}
        log(f"  {name} {cond}: {summary}  ({time.time() - t1:.0f}s)")
    del model
    free()


def main():
    env = {"transformers": transformers.__version__, "torch": torch.__version__,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else [],
           "n_cases": len(CASES), "models": {}}
    env_path = os.path.join(OUT, "env.json")
    if os.path.exists(env_path):
        env["models"] = json.load(open(env_path, encoding="utf-8")).get("models", {})
    log(f"start: transformers {env['transformers']}, torch {env['torch']}, gpus {env['gpus']}, {len(CASES)} checks")
    if KAGGLE:
        disk_report()
    for name, repo, size_b, conditions in MODELS:
        try:
            run(name, repo, size_b, conditions, env)
        except Exception as e:
            env["models"].setdefault(name, {})["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            log(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
            log(traceback.format_exc()[-1500:])
            free()
        purge()
        with open(env_path, "w", encoding="utf-8") as f:
            json.dump(env, f, indent=1)
    if KAGGLE:
        shutil.make_archive("/kaggle/working/checks", "zip", OUT)
    log("finished; download checks.zip from the Output panel" if KAGGLE else "finished (smoke)")


main()
