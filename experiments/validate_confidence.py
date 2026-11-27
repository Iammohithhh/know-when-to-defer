"""Check option-order robustness and whether first-token scores match generation."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from replay_cascade import LETTERS, load_results, split_topics

OPTION = re.compile(r"(?:\s|\\n)+([A-D])\s*:\s*")
POSITION_REFERENCE = re.compile(
    r"\b(?:all|none|both|neither) (?:of )?the (?:above|below)\b|"
    r"\b(?:option[s]?|statements?)\s+[A-D]\b|\b[A-D]\s+(?:and|or)\s+[A-D]\b",
    re.IGNORECASE,
)
ANSWER = re.compile(r"^\s*(?:the (?:correct )?answer (?:is\s+|:\s*))?[\s*]*(?:\(?([A-D])\)?)(?=$|[\s.:)\-*])", re.I)
REFUSAL = re.compile(r"\b(?:cannot answer|can't answer|unable to answer|not sure|must defer|i don't know)\b", re.I)


def parse_question(question):
    matches = list(OPTION.finditer(question))
    if [match[1] for match in matches] != list(LETTERS):
        return None
    stem = question[:matches[0].start()].strip()
    options = [question[m.end():next_start].strip() for m, next_start in
               zip(matches, [a.start() for a in matches[1:]] + [len(question)])]
    if not all(options) or any(POSITION_REFERENCE.search(part) for part in [stem, *options]):
        return None
    return stem, options


def rotate(item, shift):
    question = item["question"]
    matches = list(OPTION.finditer(question))
    ends = [m.start() for m in matches[1:]] + [len(question)]
    options = [question[m.end():end] for m, end in zip(matches, ends)]
    return question[:matches[0].start()] + "".join(
        m[0] + options[(i + shift) % len(LETTERS)] for i, m in enumerate(matches))


def generated_choice(text):
    result = ANSWER.match(text)
    if result:
        return result[1].upper(), "parsed"
    return None, "refusal" if REFUSAL.search(text) else "unparseable"


def original_choice(letter, shift):
    return LETTERS[(LETTERS.index(letter) + shift) % 4] if letter else None


def evaluate(model, count, output):
    items, _, stages = load_results()
    _, test = split_topics(items, 624)["test"]
    confidence = stages["small"]["probs"].max(axis=1)
    pool = [i for i in sorted(test, key=lambda i: confidence[i]) if parse_question(items[i]["question"])]
    sample = np.random.default_rng(624)
    parts = np.array_split(pool, min(4, count))
    allocation = [len(part) for part in np.array_split(range(min(count, len(pool))), len(parts))]
    selected = sorted(int(i) for part, n in zip(parts, allocation)
                      for i in sample.choice(part, min(n, len(part)), replace=False))
    rows = []
    for position, index in enumerate(selected, start=1):
        item = items[index]
        predictions = []
        for shift in range(4):
            question = rotate(item, shift)
            raw_letter, conf, text = model.compare(question)
            generated, status = generated_choice(text)
            predictions.append({
                "shift": shift, "letter_score": original_choice(raw_letter, shift), "confidence": conf,
                "generated": original_choice(generated, shift), "status": status,
            })
        rows.append({"id": item["id"], "gold": item["gold"], "rotations": predictions})
        if position % 20 == 0:
            print(f"Checked {position}/{len(selected)} questions", flush=True)
    comparisons = [p for r in rows for p in r["rotations"]]
    parsed = [p for p in comparisons if p["status"] == "parsed"]
    summary = {
        "model": model.name, "n_items": len(rows), "rotation_safe_pool": len(pool),
        "test_topics": len(test), "n_prompts": len(comparisons),
        "all_rotations_same": int(sum(len({p["letter_score"] for p in r["rotations"]}) == 1 for r in rows)),
        "letter_correct": int(sum(p["letter_score"] == r["gold"] for r in rows for p in r["rotations"])),
        "parsed_generation": len(parsed),
        "generated_correct": int(sum(p["generated"] == r["gold"] for r in rows for p in r["rotations"])),
        "letter_generation_agree_among_parsed": int(sum(p["letter_score"] == p["generated"] for p in parsed)),
        "refusals": int(sum(p["status"] == "refusal" for p in comparisons)),
        "unparseable": int(sum(p["status"] == "unparseable" for p in comparisons)),
        "rows": rows,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--gguf", type=Path, help="Use a local Qwen GGUF instead of Transformers")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=Path("experiments/results/confidence_check.json"))
    args = parser.parse_args()
    if args.sample < 1:
        parser.error("--sample must be positive")
    if args.gguf:
        from gguf_model import GgufModel
        model = GgufModel(args.gguf)
        try:
            evaluate(model, args.sample, args.output)
        finally:
            model.close()
    else:
        from lab_model import LabModel
        evaluate(LabModel(args.model, args.device), args.sample, args.output)
