"""Compare matched QLoRA adapters with and without explicit abstention labels."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from replay_cascade import fit_temperature, load_results, scale, split_topics

CHOICES = "ABCDE"
ABSTAIN = "\nE: Not sure. Refer this question to the lab supervisor."


def experiment_data(limit=None):
    items, gold, stages = load_results()
    split = split_topics(items, 624)
    train = np.random.default_rng(624).permutation(split["development"][0])[:limit]
    predicted = stages["small"]["probs"].argmax(axis=1)
    regular = [(items[i]["question"] + ABSTAIN, items[i]["gold"]) for i in train]
    abstain = [(question, label if predicted[i] == gold[i] else "E")
               for i, (question, label) in zip(train, regular)]
    return items, gold, split, {"ordinary": regular, "abstention": abstain}


def load_base(name, device):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.float16 if device in ("cuda", "xpu") else torch.float32
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=dtype,
                                     bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(
        name, quantization_config=quantization, dtype=dtype, device_map={"": device},
    )


def train_adapter(base, model, examples, args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(624)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    model.model.train()
    optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad), lr=1e-4)
    losses = []
    accumulation = 8
    for epoch in range(args.epochs):
        for start in range(0, len(examples), accumulation):
            batch = examples[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), args.train_microbatch):
                microbatch = batch[offset:offset + args.train_microbatch]
                inputs = model.pack([question for question, _ in microbatch], CHOICES)
                tokens = [model.tokenizer.encode(answer, add_special_tokens=False) for _, answer in microbatch]
                if any(len(ids) != 1 for ids in tokens):
                    raise ValueError("Every training target must be a single token")
                target = torch.tensor([ids[0] for ids in tokens], device=model.device)
                logits = model.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
                if not torch.isfinite(loss).all():
                    raise RuntimeError(f"Nonfinite training loss in epoch {epoch + 1}")
                (loss.sum() / len(batch)).backward()
                losses.extend(loss.detach().cpu().tolist())
            torch.nn.utils.clip_grad_norm_((p for p in model.model.parameters() if p.requires_grad),
                                           max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            if (start + len(batch)) % 32 == 0 or start + len(batch) == len(examples):
                print(f"Epoch {epoch + 1}: trained {start + len(batch)}/{len(examples)} questions", flush=True)
    model.model.eval()
    return float(np.mean(losses))


def evaluate(model, items, gold, split, batch_size, scores_file):
    calibration, test = (split[name][0] for name in ("calibration", "test"))
    def predict(indices, name):
        order = sorted(range(len(indices)), key=lambda index: len(items[indices[index]]["question"]))
        result = np.empty((len(indices), len(CHOICES)), dtype=np.float32)
        for start in range(0, len(indices), batch_size):
            batch = order[start:start + batch_size]
            questions = [items[indices[index]]["question"] + ABSTAIN for index in batch]
            result[batch] = model.score_batch(questions, letters=CHOICES)
            completed = start + len(batch)
            if completed // 40 > start // 40 or completed == len(indices):
                print(f"{name}: scored {completed}/{len(indices)} questions", flush=True)
        return result

    calibration_raw = predict(calibration, "Calibration")
    training_temperature = fit_temperature(calibration_raw, gold[calibration])
    raw = predict(test, "Test")
    prediction = raw.argmax(axis=1)
    results = {}
    for name, probabilities in (("raw", raw), ("scaled", scale(raw, training_temperature))):
        confidence = probabilities.max(axis=1)
        correct = prediction == gold[test]
        ece = sum(float(mask.mean()) * abs(float(confidence[mask].mean() - correct[mask].mean()))
                  for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:])
                  if (mask := (confidence > low) & (confidence <= high)).any())
        results[name] = {"ece_including_abstentions_as_nongold": ece, "operating_points": []}
        for threshold in (0, 0.7, 0.8, 0.9):
            answered = (prediction < 4) & (confidence >= threshold)
            n = int(answered.sum())
            wrong = int((answered & ~correct).sum())
            results[name]["operating_points"].append({
                "cutoff": threshold, "answered": n, "wrong": wrong, "coverage": n / len(test),
                "wrong_given_answer": wrong / n if n else None,
            })
    calibrated = scale(calibration_raw, training_temperature)
    cal_predictions = calibrated.argmax(axis=1)
    cal_confidence = calibrated.max(axis=1)
    test_confidence = scale(raw, training_temperature).max(axis=1)
    policies = {}
    for risk in (0.10, 0.15, 0.20):
        best = (0, None)
        for cutoff in np.unique(cal_confidence):
            eligible = (cal_predictions < 4) & (cal_confidence >= cutoff)
            n = int(eligible.sum())
            if n > best[0] and (cal_predictions[eligible] != gold[calibration][eligible]).mean() <= risk:
                best = (n, float(cutoff))
        eligible = (prediction < 4) & (test_confidence >= (np.inf if best[1] is None else best[1]))
        n = int(eligible.sum())
        errors = int((prediction[eligible] != gold[test][eligible]).sum())
        policies[str(risk)] = {"cutoff": best[1], "calibration_answers": best[0],
                               "test_answers": n, "test_errors": errors,
                               "test_error_rate": errors / n if n else None}
    with scores_file.open("w", encoding="utf-8") as stream:
        for part, indices, scores in (("calibration", calibration, calibration_raw), ("test", test, raw)):
            for i, row in zip(indices, scores):
                stream.write(json.dumps({"split": part, "id": items[i]["id"], "gold": items[i]["gold"],
                                         "probs": row.tolist()}) + "\n")
    return {"temperature": training_temperature, "test_items": len(test),
            "explicit_abstentions": int((prediction == 4).sum()), "accuracy": float((prediction == gold[test]).mean()),
            "metrics": results, "empirical_calibration_targets": policies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cuda", choices=["cuda", "xpu", "cpu"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--train-microbatch", type=int, choices=[1, 2, 4, 8], default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed conditions from this exact run")
    parser.add_argument("--output", type=Path, default=Path("experiments/results/qlora"))
    args = parser.parse_args()
    if args.epochs < 1 or args.eval_batch_size < 1 or (args.max_train is not None and args.max_train < 1):
        parser.error("epochs, evaluation batch size and training example limit must be positive")
    items, gold, split, variants = experiment_data(args.max_train)
    plan = {"model": args.model, "epochs": args.epochs,
            "examples": len(variants["ordinary"]),
            "explicit_abstention_labels": sum(label == "E" for _, label in variants["abstention"]),
            "training_data_sha256": sha256(json.dumps(variants, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "eval_batch_size": args.eval_batch_size,
            "train_microbatch": args.train_microbatch,
            "note": "Abstention training labels use frozen 1.5B errors on development topics."}
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA runner or explicitly select --device cpu.")
    if args.device == "xpu" and not torch.xpu.is_available():
        parser.error("XPU is unavailable in this PyTorch installation.")
    from lab_model import LabModel

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {**plan, "device": args.device, "runs": {}}
    metrics_path = args.output / "metrics.json"
    if args.resume and metrics_path.is_file():
        previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        if {k: v for k, v in previous.items() if k != "runs"} != {k: v for k, v in summary.items() if k != "runs"}:
            parser.error("existing metrics use a different training plan or device")
        summary = previous
    for condition in ("frozen", "ordinary", "abstention"):
        scores_file = args.output / f"{condition}_scores.jsonl"
        if condition in summary["runs"]:
            if not scores_file.is_file():
                parser.error(f"missing scores for completed condition {condition}")
            print(f"Reusing completed {condition} condition", flush=True)
            continue
        started = perf_counter()
        print(f"Loading NF4 base for {condition}", flush=True)
        model = LabModel(args.model, args.device, model=load_base(args.model, args.device))
        training_loss = None
        if condition != "frozen":
            training_loss = train_adapter(model.model, model, variants[condition], args)
            model.model.save_pretrained(args.output / condition)
        summary["runs"][condition] = {"mean_training_loss": training_loss,
                                      **evaluate(model, items, gold, split, args.eval_batch_size, scores_file),
                                      "seconds": perf_counter() - started}
        temporary = args.output / "metrics.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(metrics_path)
        print(f"Completed {condition}", flush=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        elif args.device == "xpu":
            torch.xpu.empty_cache()
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
