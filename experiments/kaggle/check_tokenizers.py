import sys
from transformers import AutoTokenizer
from labsafety_gpu import render, letter_ids, encode, SYSTEM, HINT_SYSTEM
ids = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B",
       "HuggingFaceTB/SmolLM2-1.7B-Instruct", "NousResearch/Meta-Llama-3-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "allenai/OLMo-2-1124-7B-Instruct"]
for mid in ids:
    try:
        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        p = render(tok, SYSTEM, "Q?\nA: x\nB: y\nC: z\nD: w\nAnswer with A, B, C or D.")
        h = render(tok, HINT_SYSTEM, "Hydrofluoric acid")
        e = encode(tok, [p])[0]
        bos = tok.bos_token_id
        nb = sum(1 for t in e[:3] if bos is not None and t == bos)
        print(f"OK {mid}\n   letters={letter_ids(tok)} pad={tok.pad_token!r} bos_at_start={nb} sys_in_prompt={'laboratory safety expert' in p}")
        print("   start:", repr(p[:70]), "\n   end:", repr(p[-60:]), "\n   hint end:", repr(h[-50:]))
    except Exception as ex:
        print(f"FAIL {mid}: {type(ex).__name__}: {str(ex)[:300]}")
