# Know When to Defer

**Small open LLMs for laboratory safety questions that answer when they are confident and defer to a human when they are not.**

> **Status:** Every item of the submitted project report has been carried out. **[docs/results.md](docs/results.md)** summarises all results against the plan; **[docs/demo/index.html](docs/demo/index.html)** is an interactive walk-through of the main results (open it in a browser); [docs/follow-up.md](docs/follow-up.md) has further detail on the deferral analysis.

## Why

LLMs are increasingly used for lab work, including safety questions, and [LabSafety Bench](https://arxiv.org/abs/2410.14182) shows they are unreliable there: no model it tested crossed 70% on hazard identification. For safety, a confident wrong answer is worse than no answer. This project builds an assistant on small open models (0.5B to 8B parameters) that can say "I am not sure" and escalate, instead of always answering.

The full problem statement and plan are in [`docs/proposal.md`](docs/proposal.md).

## Planned system

```mermaid
flowchart LR
    Q[Question] --> S[Small model<br/>1.5B - 3B]
    S -- confident --> A[Answer]
    S -- unsure --> H[Retrieve hazard info<br/>and summarise as hint]
    H --> S2[Small model + hint]
    S2 -- confident --> A
    S2 -- unsure --> L[Larger model<br/>7B - 8B]
    L -- confident --> A
    L -- unsure --> D[Defer to a safety officer]
```

## Results so far

We evaluated **11 instruction-tuned open models** (Qwen2.5, Qwen3, SmolLM2, Mistral, OLMo-2, Llama-3; 0.5B to 8B) on the **632 text-only multiple-choice questions** of LabSafety Bench. Each model was run in four settings: question only (zero-shot), question plus retrieved expert notes (RAG), plus a topic hint written by a 7B teacher, and plus a hint written by the model itself. Answers and confidences are read from next-token probabilities over the option letters A-D.

| Model | Zero-shot acc. (%) | Δ RAG (pp) | Δ teacher hint (pp) | ECE → ECE after temp. scaling | AUROC (conf. → correct) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 24.4 | +6.3 | +2.1 | 0.661 → 0.076 | 0.497 |
| Qwen2.5-1.5B | 60.1 | +6.0 | +6.5 | 0.326 → 0.066 | 0.718 |
| Qwen2.5-3B | 66.0 | −1.6 | +1.3 | 0.318 → 0.063 | 0.701 |
| Qwen2.5-7B | 73.3 | −6.5 | −0.2 | 0.226 → 0.051 | 0.746 |
| Qwen3-1.7B | 62.0 | −7.0 | +1.3 | 0.335 → 0.054 | 0.700 |
| Qwen3-4B | 70.6 | −4.4 | −1.1 | 0.273 → 0.055 | 0.723 |
| Qwen3-8B | 71.8 | −4.9 | −1.3 | 0.249 → 0.066 | 0.769 |
| SmolLM2-1.7B | 43.4 | −8.1 | +3.0 | 0.082 → 0.091 | 0.748 |
| Mistral-7B-v0.3 | 49.7 | +3.2 | 0.0 | 0.456 → 0.087 | 0.509 |
| OLMo-2-7B | 60.1 | −10.9 | 0.0 | 0.188 → 0.058 | 0.679 |
| Llama-3-8B | 67.2 | −7.0 | +0.9 | 0.206 → 0.075 | 0.689 |

Δ columns are changes in accuracy relative to zero-shot. The complete table (confidence intervals, per-category and per-question-type breakdowns, McNemar tests, risk-coverage numbers) is in [`experiments/gpu_results/summary_gpu.md`](experiments/gpu_results/summary_gpu.md).

**Findings**

1. **Zero-shot accuracy ranges from 24.4% to 73.3%**, so there is a lot of room to improve.
2. **Naive retrieval hurts.** Adding retrieved text significantly lowered accuracy for 7 of the 11 models (by up to 10.9 points) and helped only the two smallest Qwen models, in line with the LabSafety Bench paper.
3. **Short precaution hints never significantly hurt**, and gave Qwen2.5-1.5B a gain of 6.5 points.
4. **Models are overconfident but their confidence is informative.** 10 of 11 models are overconfident, yet for 9 of them higher confidence goes with correct answers (AUROC 0.68 to 0.77). Temperature scaling brings ECE down to roughly 0.05 to 0.09.
5. **Deferral works but costs coverage.** Answering only the confident questions cuts wrong answers from 27-57% of all questions to 1-6%, at the price of answering only 8-52% of them.

<p align="center">
  <img src="experiments/gpu_results/figs/fig_risk_coverage.png" width="48%" alt="Risk-coverage curves">
  <img src="experiments/gpu_results/figs/fig_reliability.png" width="48%" alt="Reliability diagrams">
</p>
<p align="center">
  <img src="experiments/gpu_results/figs/fig_deltas.png" width="48%" alt="Accuracy change from retrieval and hints">
  <img src="experiments/gpu_results/figs/fig_scaling.png" width="48%" alt="Accuracy versus model size">
</p>

## Roadmap

- [x] Benchmark 11 open models under zero-shot, RAG and hint conditions
- [x] Measure calibration (ECE, temperature scaling), selective prediction and conformal prediction sets
- [x] Validate confidence scores with four option orders and written answers (Qwen2.5-1.5B and 7B, 100 questions each)
- [x] Compare deferral rules (fixed cutoff, conformal sets, error-target cutoffs); no error-target rule could be certified on the benchmark
- [x] Evaluate one fixed policy against a 15% answered-error target on 40 fresh checklist cases
- [x] Evaluate confidence-gated retrieval against equal-budget random routing on held-out topics
- [x] Train and evaluate both 1.5B QLoRA adapters, including the "not sure" variant, and compare them at matched coverage
- [x] Four-step system with a document look-up (OSHA Laboratory Standard + Stanford Chemical Hygiene Plan) and a hand-off that shows options, evidence and reason
- [x] Compare the four-step system with the 1.5B alone, the 7B alone and look-up on every check, on 178 checks (checklist, incidents, 60 LabSafety Bench scenarios with safe counterparts)
- [x] Real incident test: 169 CAS Chemical Safety Library reports (via PubChem) as pre-incident checks; off-topic look-up notes made the 7B call 12 hazards safe (1 without notes)
- [x] Retrieval-benefit predictor: decides where retrieval goes from pre-retrieval signals; 154 vs 149 correct (confidence rule) at 38 retrievals on held-out topics (exploratory)
- [x] Interactive presentation page (docs/demo) built from the recorded outputs
- [ ] Retrieval guard (use notes only when they mention the materials), to be tested on a fresh incident set
- [ ] Independent review of the author-written checks (scenario safe counterparts, incident and checklist cases)

## Repository layout

| Path | Contents |
|---|---|
| `docs/proposal.md` | Problem statement, approach and evaluation plan |
| `experiments/run_pilot.py` | Small CPU pilot: eval-set construction, retrieval, logit scoring |
| `experiments/analyze.py` | Pilot analysis: accuracy CIs, calibration, selective prediction, conformal sets |
| `experiments/kaggle/` | GPU experiment script and the three Kaggle kernel configs (A: Qwen2.5, B: other families, C: Qwen3-4B/8B re-run) |
| `experiments/gpu_results/` | Per-question outputs, summary tables and figures for all 11 models |
| `experiments/analyze_gpu.py` | Cross-model analysis that produces `summary_gpu.*` and the figures |
| `experiments/consistency_check.py` | Checks that CPU (fp32) and GPU (fp16) runs agree on the same questions |

## Reproducing

```bash
pip install -r requirements.txt

# Analysis from the committed per-question outputs (no GPU needed)
python experiments/analyze_gpu.py

# Small CPU pilot (downloads the dataset and models from the Hugging Face Hub)
python experiments/run_pilot.py && python experiments/analyze.py
```

The full GPU runs were executed as Kaggle kernels on 2x T4 GPUs; the configs are in `experiments/kaggle/kA`, `kB` and `kC` and can be pushed with the Kaggle CLI (`kaggle kernels push -p experiments/kaggle/kA`). Update the `id` field in each `kernel-metadata.json` to your own Kaggle username first. Kernel C reuses the teacher hints produced by kernel A, so run A first.

**Method notes**

- Dataset: [`yujunzhou/LabSafety_Bench`](https://huggingface.co/datasets/yujunzhou/LabSafety_Bench) (MIT licence), 632 text MCQs.
- RAG knowledge base: expert explanations of *other* benchmark questions, retrieved with `bge-small-en-v1.5`; same-topic and near-duplicate (cosine > 0.95) questions are excluded, so no answer to an evaluated question can be retrieved.
- Hints are generated from the topic only, never from the question, options or explanation, to avoid leakage.

## Team

- Rahul ([@rahul-singh-ai](https://github.com/rahul-singh-ai))
- Mohith ([@Iammohithhh](https://github.com/Iammohithhh))

## References

1. Y. Zhou et al. *LabSafety Bench: Benchmarking LLMs on Safety Issues in Scientific Labs.* Nature Machine Intelligence, 2026. [arXiv:2410.14182](https://arxiv.org/abs/2410.14182).

The full reference list is in [`docs/proposal.md`](docs/proposal.md).

## License

[MIT](LICENSE)
