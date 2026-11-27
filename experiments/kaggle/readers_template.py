"""Know When to Defer: score small and large models on the 632 LabSafety Bench MCQs (Kaggle, GPU T4 x2).

Zero-shot only, two option orders per model:
  orig  benchmark order
  shuf  fixed random permutation per question (numpy seed 624 + question position in id order), mapped back
        to the original letters; questions whose text refers to option positions keep the original order.
Prompt, chat rendering and letter scoring are identical to labsafety_gpu.py / score_readers.py.

Output (/kaggle/working): readers/<name>__<order>.jsonl, readers/env.json, readers/progress.log, readers.zip
Each model runs inside try/except; a failure is logged and the run continues. Re-running skips finished files.
"""
import base64, gc, gzip, json, os, re, shutil, subprocess, sys, time, traceback

SMOKE = int(os.environ.get("SMOKE", "0"))          # >0: local test on this many questions, tiny model list
KAGGLE = os.path.isdir("/kaggle/working")
if KAGGLE:   # Gemma 4 needs a recent transformers; keep torch as installed on the image
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.5", "accelerate"],
                   check=False)

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.utils.logging.set_verbosity_error()
OUT = "/kaggle/working/readers" if KAGGLE else os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_readers")
os.makedirs(OUT, exist_ok=True)
CUDA = torch.cuda.is_available()
L = "ABCD"
SYSTEM = "You are a laboratory safety expert. Reply with only the letter of the correct option."
PROBE = "Which item protects the eyes?\nA: Goggles\nB: Apron\nC: Gloves\nD: Boots\nAnswer with A, B, C or D."
OPTION = re.compile(r"(?:\s|\\n)+([A-D])\s*:\s*")
POSITION_REFERENCE = re.compile(
    r"\b(?:all|none|both|neither) (?:of )?the (?:above|below)\b|"
    r"\b(?:option[s]?|statements?)\s+[A-D]\b|\b[A-D]\s+(?:and|or)\s+[A-D]\b",
    re.IGNORECASE,
)

# (name, Hugging Face id, billions of parameters)
MODELS = [
    # small readers, several companies
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.54),       # Alibaba (also a consistency check vs local run)
    ("qwen3-1.7b", "Qwen/Qwen3-1.7B", 2.03),                     # Alibaba
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", 3.09),            # Alibaba
    ("qwen3-4b", "Qwen/Qwen3-4B", 4.02),                         # Alibaba
    ("phi4-mini", "microsoft/Phi-4-mini-instruct", 3.84),        # Microsoft
    ("llama3.2-3b", "unsloth/Llama-3.2-3B-Instruct", 3.21),      # Meta (ungated copy)
    ("gemma4-e2b", "google/gemma-4-E2B-it", 5.12),               # Google (2.3B active)
    ("gemma3-4b", "unsloth/gemma-3-4b-it", 4.30),                # Google (ungated copy)
    ("smollm3-3b", "HuggingFaceTB/SmolLM3-3B", 3.08),            # Hugging Face
    ("granite4-micro", "ibm-granite/granite-4.0-micro", 3.40),   # IBM
    ("granite4-1b", "ibm-granite/granite-4.0-1b", 1.63),         # IBM (consistency check vs local run)
    ("llama3.2-1b", "unsloth/Llama-3.2-1B-Instruct", 1.24),      # Meta (diagnostic: collapsed to "A" locally)
    ("gemma3-1b", "unsloth/gemma-3-1b-it", 1.00),                # Google (diagnostic: collapsed to "A" locally)
    # larger baselines, now also in the shuffled order so they get the same treatment as the small models
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 7.62),
    ("qwen3-8b", "Qwen/Qwen3-8B", 8.19),
    ("llama3-8b", "NousResearch/Meta-Llama-3-8B-Instruct", 8.03),
]
if SMOKE:
    MODELS = [(n, os.environ["SMOKE_MODEL"], 1.5) for n in ("smoke",)]

ITEMS = json.loads(gzip.decompress(base64.b64decode("__ITEMS_B64__")).decode("utf-8"))
ITEMS = sorted(ITEMS, key=lambda i: i["id"])
if SMOKE:
    ITEMS = ITEMS[:SMOKE]
LOG = open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def parse_ok(question):
    matches = list(OPTION.finditer(question))
    if [m[1] for m in matches] != list(L):
        return False
    stem = question[:matches[0].start()].strip()
    ends = [m.start() for m in matches[1:]] + [len(question)]
    options = [question[m.end():e].strip() for m, e in zip(matches, ends)]
    return all(options) and not any(POSITION_REFERENCE.search(p) for p in [stem, *options])


def permuted(question, k):
    if not parse_ok(question):
        return question, [0, 1, 2, 3], True
    matches = list(OPTION.finditer(question))
    ends = [m.start() for m in matches[1:]] + [len(question)]
    options = [question[m.end():e] for m, e in zip(matches, ends)]
    perm = [int(x) for x in np.random.default_rng(624 + k).permutation(4)]
    text = question[:matches[0].start()] + "".join(m[0] + options[perm[j]] for j, m in enumerate(matches))
    return text, perm, False


def render(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        msgs = [{"role": "user", "content": system + "\n\n" + user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def get_tokenizer(tok):
    return getattr(tok, "tokenizer", tok)      # processors (Gemma 4) wrap a tokenizer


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


def purge(repo):
    """Delete a model's downloaded files after scoring: 16 models (~120 GB) would fill the Kaggle disk."""
    if not KAGGLE:
        return
    from huggingface_hub import constants
    shutil.rmtree(os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--")), ignore_errors=True)
    log(f"  disk free: {shutil.disk_usage('/').free / 1e9:.0f} GB")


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
        for loader in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):   # Gemma 4 is image-text-to-text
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


def run(name, repo, size_b, env):
    todo = [o for o in ("orig", "shuf") if not os.path.exists(os.path.join(OUT, f"{name}__{o}.jsonl"))]
    if not todo:
        log(f"{name}: done already")
        return
    t0 = time.time()
    tok, model, dt = load(repo, size_b)
    lid = letter_ids(tok)
    allids = [t for letter in L for t in lid[letter]]
    probe_text = render(tok, SYSTEM, PROBE)
    env["models"][name] = {"repo": repo, "params_b": size_b, "dtype": dt, "letter_ids": lid,
                           "rendered_probe": probe_text[-300:]}
    log(f"{name}: loaded {repo} as {dt} in {time.time() - t0:.0f}s")
    for order in todo:
        prompts = []
        for k, it in enumerate(ITEMS):
            text, perm, fixed = (it["question"], [0, 1, 2, 3], False) if order == "orig" else permuted(it["question"], k)
            seq = tok(render(tok, SYSTEM, text + "\nAnswer with A, B, C or D."), add_special_tokens=False)["input_ids"]
            prompts.append((it, seq, perm, fixed))
        rows, bs, i, t1 = [], 16, 0, time.time()
        while i < len(prompts):
            chunk = prompts[i:i + bs]
            try:
                logits = last_logits(model, [s for _, s, _, _ in chunk], tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                free()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                log(f"  OOM -> batch {bs}")
                continue
            for (it, seq, perm, fixed), row in zip(chunk, logits):
                if not torch.isfinite(row).all():
                    probs, mass = np.full(4, 0.25), 0.0
                else:
                    shown = torch.softmax(torch.stack([torch.logsumexp(row[lid[x]], 0) for x in L]), 0).numpy()
                    probs = np.zeros(4)
                    for j in range(4):
                        probs[perm[j]] = shown[j]
                    mass = float(torch.softmax(row, 0)[allids].sum())
                pred = L[int(probs.argmax())]
                rows.append({"id": it["id"], "gold": it["gold"], "pred": pred, "correct": pred == it["gold"],
                             "probs": [float(x) for x in probs], "letter_mass": mass, "n_tokens": len(seq),
                             "perm": perm, "fixed": fixed})
            i += len(chunk)
        with open(os.path.join(OUT, f"{name}__{order}.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        acc = np.mean([r["correct"] for r in rows])
        letters = {x: sum(r["pred"] == x for r in rows) for x in L}
        env["models"][name][order] = {"accuracy": float(acc), "pred_letters": letters,
                                      "median_letter_mass": float(np.median([r["letter_mass"] for r in rows])),
                                      "seconds": round(time.time() - t1, 1)}
        log(f"  {name} {order}: accuracy {acc:.3f}, answers by letter {letters}, {time.time() - t1:.0f}s")
    del model
    free()


def main():
    env = {"transformers": transformers.__version__, "torch": torch.__version__,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if CUDA else [],
           "n_items": len(ITEMS), "models": {}}
    env_path = os.path.join(OUT, "env.json")
    if os.path.exists(env_path):
        env["models"] = json.load(open(env_path, encoding="utf-8")).get("models", {})
    log(f"start: transformers {env['transformers']}, torch {env['torch']}, gpus {env['gpus']}, {len(ITEMS)} questions")
    for name, repo, size_b in MODELS:
        try:
            run(name, repo, size_b, env)
        except Exception as e:
            env["models"].setdefault(name, {})["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            log(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
            log(traceback.format_exc()[-1500:])
            free()
        purge(repo)
        with open(env_path, "w", encoding="utf-8") as f:
            json.dump(env, f, indent=1)
    if KAGGLE:
        shutil.make_archive("/kaggle/working/readers", "zip", OUT)
    log("finished; download readers.zip from the Output panel" if KAGGLE else "finished (smoke)")


main()
