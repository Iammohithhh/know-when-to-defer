# Know When to Defer

**Small open LLMs for laboratory safety questions that answer when they are confident and defer to a human when they are not.**

IE 624 course project, IIT Bombay · Instructor: Prof. Manjesh Kumar Hanawal

**[Watch the 56-second demo video](docs/demo/know-when-to-defer-demo.mp4)** (silent, captioned; [scene list and photo credits](docs/demo/video-credits.md))

> **Status:** Complete. **[Final report (PDF)](docs/report/report.pdf)** · [slides](docs/slides/know_when_to_defer.pptx) · [results against the plan](docs/results.md) · [interactive walk-through](docs/demo/index.html) (open in a browser) · [deferral analysis details](docs/follow-up.md)

## Main results

| Finding | Evidence |
|---|---|
| **Retrieved notes made the original system less safe.** On 169 checks built from real CAS incident reports, the four-step system called **14 hazards safe**; Qwen2.5-7B alone called **3**. It also referred more checks to a person (137 vs 109). | GPU run, fp16 ([`analyze_checks.py`](experiments/analyze_checks.py)); laptop run showed 12 vs 1 |
| **The notes shifted decisions toward "safe".** Same 7B, same checks, with vs without notes: top choice moved toward "safe" 19 times, away 5 times (exact sign test p = 0.0066). | [`results/checks_study.json`](experiments/results/checks_study.json) |
| **Two small models plus escalation beat the 7B on the benchmark.** Qwen3-4B + Phi-4-mini, unsure questions sent to Qwen2.5-7B: **172 / 206** correct vs **155** (McNemar p = 0.0009). Not significant against Qwen3-8B (164). | [`ensemble_study.py`](experiments/ensemble_study.py), settings fixed on development questions |
| **On the safety checks the panel caught more hazards, at a cost.** In front of Qwen3-8B (secondary 90% threshold): hazards flagged **119 vs 94** of 254, hazards called safe **5 vs 5**, false alarms 15 vs 11, referrals 152 vs 181, about **1.8x** estimated compute. | [`analyze_checks.py`](experiments/analyze_checks.py) |
| **The primary 99.5% threshold could never fire.** The pooled panel's confidence is capped at 99.488%, so under that rule the panel answered nothing. | Reported as an engineering error |

Limits: one benchmark whose test split informed earlier decisions; CAS motivated the redesign, so it does not show generalisation; most checks were written by us; compute is estimated from parameter counts.

## Why

LLMs are increasingly used for lab work, including safety questions, and [LabSafety Bench](https://arxiv.org/abs/2410.14182) shows they are unreliable there: no model it tested crossed 70% on hazard identification. For safety, a confident wrong answer is worse than no answer. This project builds an assistant on small open models (0.5B to 8B parameters) that can say "I am not sure" and escalate, instead of always answering.

The full problem statement and plan are in [`docs/proposal.md`](docs/proposal.md).

## Systems

**Original (proposed) system**, each step accepts its answer at confidence of 99.5% or more:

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

**Revised system**: no retrieved notes; two small readers from different companies, combined by a learned log-linear pool (6 numbers fitted on development questions; the language models are not trained):

```mermaid
flowchart LR
    Q[Question] --> R1[Qwen3-4B]
    Q --> R2[Phi-4-mini]
    R1 --> P[Pooled decision]
    R2 --> P
    P -- confident --> A[Answer]
    P -- unsure --> L[Larger model<br/>no notes]
    L -- confident --> A
    L -- unsure --> D[Defer to a person]
```

The panel may answer "safe" only if both readers choose "safe".

## Model benchmark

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
- [x] Score 16 more small models from several companies on Kaggle in two option orders; select reader panels on development questions under compute budgets
- [x] Revised system (reader panel, then larger model, then person) on the benchmark, with a matched hand-off comparison and every pair and triple of readers
- [x] Revised system on all 347 safety checks, original system rebuilt on the same GPU run
- [x] Final report (LaTeX) and slide deck
- [ ] Cost-weighted decision rule (dangerous clearance, false alarm, referral, compute), tested on fresh data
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
| `experiments/live_cascade.py`, `run_live_comparison.py`, `safety_library.py` | The four-step system with document look-up, and the live comparison on the check sets |
| `experiments/*_cases.json`, `build_*_cases.py`, `fetch_cas_csl.py` | Check sets (checklist, incidents, scenarios) and the scripts that build the CAS checks |
| `experiments/kaggle/readers_gpu.ipynb`, `checks_gpu.ipynb` | Kaggle notebooks for the reader models (632 questions) and the 347 safety checks |
| `experiments/kaggle_readers/`, `kaggle_checks/`, `reader_results/` | Per-question outputs of those runs |
| `experiments/ensemble_study.py`, `defer_study.py`, `analyze_checks.py` | Panel selection and benchmark results, hand-off comparison, safety-check results |
| `experiments/results/` | Saved result files (JSON) for every analysis |
| `docs/report/`, `docs/slides/` | LaTeX report and PDF; slide deck, its build script and figure script |

## Reproducing

```bash
pip install -r requirements.txt

# Analysis from the committed per-question outputs (no GPU needed)
python experiments/analyze_gpu.py

# Small CPU pilot (downloads the dataset and models from the Hugging Face Hub)
python experiments/run_pilot.py && python experiments/analyze.py

# Revised system (from the committed Kaggle outputs, no GPU needed)
python experiments/ensemble_study.py --dev-only   # choices on development questions only
python experiments/ensemble_study.py              # frozen choices, test questions once
python experiments/defer_study.py
python experiments/analyze_checks.py

# Figures, slides and report
python docs/slides/make_figures.py && python docs/slides/build_deck.py
cd docs/report && pdflatex report.tex && pdflatex report.tex
```

The raw CAS records are not committed. Rebuild them with `python experiments/fetch_cas_csl.py` and `python experiments/build_cas_cases.py`.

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
