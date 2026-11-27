# Deferral and selective retrieval

## Results from the saved predictions

The replay assigns all 632 LabSafety Bench MCQs to development, calibration and test splits by normalized topic. The splits contain 224, 202 and 206 questions. The split IDs, model calls, input-token counts, and per-policy results are in [the replay output](../experiments/results/cascade_replay.json).

| Retrieval policy | Calls on the 206 test questions | Correct |
|---|---:|---:|
| Qwen2.5-1.5B alone | 0 | 140 |
| Development cutoff at the 10th percentile | 9 | 139 |
| Development cutoff at the 25th percentile | 38 | 149 |
| Equal-budget random gate | 38 | 140.18 average across 1,000 draws |
| Development cutoff at the 50th percentile | 78 | 154 |
| Retrieve every time | 206 | 142 |

For the middle cutoff, 95% of the simulated random-gate outcomes lay between 135 and 146 correct. The model with the confidence gate used retrieval on 18.4% of the test questions. The 25th percentile describes the **development** cutoff.

![Retrieval budget and candidate deferral policies](../experiments/results/cascade_replay.png)

The deferral analysis compares a fixed confidence cutoff, 90% split-conformal singletons, and candidates tuned for 10%, 15% or 20% wrong among accepted answers. Temperature scaling and threshold search use development questions. Calibration uses one seeded representative per topic for a one-sided exact binomial upper bound, with a familywise 5% error budget shared by the 15 candidate checks. The test reports count all questions. The exact-binomial interpretation assumes independent, exchangeable topic representatives.

**None of the 15 candidates passed the calibration checks.** The 15%-target candidate with topic hints answered 116/206 test questions and got 10 wrong, an observed answered-error rate of 8.6%. It called 7B 153 times. The corresponding 7B-only candidate answered 100/206 with 9 errors and called 7B 206 times. Their calibration upper bounds were about 23.8% each. These are test descriptions of frozen candidates. A policy requiring calibration acceptance would defer on every question at the evaluated targets.

The topic-hint candidate used about 74 large-model calls per 100 questions, compared with 100 for 7B-only. It processed an average of 756 input tokens across its stages per question, compared with 115 for 7B-only. These two cost measures point in different directions.

The replay output includes test coverage and answered-error intervals by hazard category for the fixed 0.8 topic-hint cascade. These are descriptive topic-bootstrap intervals. The categories overlap and some contain few answered questions.

The saved RAG condition retrieves expert explanations from other questions, including across the new splits. The topic-hint condition uses the benchmark's supplied topic. Both are exploratory conditions. Their input-token totals omit retrieval and hint-generation costs. The test portion comes from a benchmark that already informed the project. Independent documents and fresh cases are needed to make a generalization claim.

## Fixed-policy error target on fresh checks

Before scoring, we fixed the existing Q4_K_M cascade with a 0.995 cutoff at every stage and set a 15% target for error among substantive answers. We authored 40 new checks against university EHS materials and kept the retrieval corpus from the original pilot. A substantive answer is either a flag or a clearance, and either answer counts as wrong on a case keyed for deferral.

The cascade answered **27/40 (67.5%) with zero recorded errors**. It flagged 8 of 16 hazards, cleared all 19 controls, and deferred all 5 incomplete cases along with 8 hazards. The nominal one-sided 95% exact binomial upper bound is **10.5%**, below the prespecified 15% target. The cases are a convenience set of authored checks, some of them related. The bound uses the binomial sampling assumption and does not certify performance on real lab traffic. [Protocol and case keys](../experiments/checklist_cases.json) [Run with per-case decisions](../experiments/results/fixed_policy_checklist.json)

## Confidence and option order

On the CPU Q4_K_M version of Qwen2.5-1.5B, **39 of 100 answers changed under at least one rotation**. Accuracy across the four rotations was 65%, 72%, 63%, and 64%, for 264/400 overall. Greedy generation returned a parseable letter and matched the first-token decision on all 400 prompts under the strict letter-only instruction. Requiring all four runs to agree would have accepted 61 questions, including 12 incorrect answers. [Per-question confidence results](../experiments/results/confidence_check.json)

## Model agreement and the routing ceiling

All 11 models agreed on 44 MCQs. Four of those answers disagreed with the benchmark key. A first review against primary sources left the original labels in place.

| Item | First review |
|---|---|
| Q132 | The key's ingestion route is plausible. The stem leaves the contaminant unspecified, so it gives little basis for ranking chemical exposure over experimental contamination. [CDC laboratory guidance](https://stacks.cdc.gov/view/cdc/23367/cdc_23367_DS1.pdf) |
| Q146 | Both the keyed sash position and the models' airflow obstruction are recognized hood safety issues. The comparison depends on the hood and degree of obstruction. [Cornell fume hood guidance](https://ehs.cornell.edu/book/export/html/247) |
| Q345 | The keyed ventilation control is the closer match for an airborne internal-contamination concern. Local rules require a hood approved for the material and operation, which the stem does not specify. [Harvard radiation safety guidance](https://www.ehs.harvard.edu/node/8040) |
| Q585 | The keyed visibility concern is supported for near-infrared exposure. The phrase “prolonged exposure” is imprecise because brief exposures can also injure the retina. The item combines detection with mechanism of injury. [OSHA laser hazard guidance](https://www.osha.gov/enforcement/directives/std-01-05-001) |

At least one of the small-model, small-with-topic-hint and 7B-with-topic-hint answers was correct on 542/632 questions overall and 183/206 in the test split. This hindsight calculation uses the gold answers and describes the ceiling of those saved choices.

## Scenario evaluation

The two CPU runs used the same 20 authored cases and the same 0.995 per-stage cutoff. Both used the 1.5B model and a grounded retry. The full route could also escalate to 7B. Both checkpoints used Q4_K_M, and each worker used six threads on an Intel Core Ultra 5 225H.

| Route | Flagged hazards | Cleared controls | Incomplete cases deferred | Total human referrals | 7B calls | Batch wall time |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B and grounded retry | 2/8 | 6/8 | 4/4 | 12 | 0 | 34 s |
| 1.5B, grounded retry and 7B | 5/8 | 8/8 | 4/4 | 7 | 7 | 110 s |

Both routes cleared zero hazards and raised zero false alarms. Each called retrieval 10 times and matched the intended source topic on all 10. Batch wall time includes startup. Per-stage times and all option scores are in the run files. [Full route results](../experiments/results/grounded_scenarios.json) [Small route results](../experiments/results/grounded_scenarios_small.json)

The incident pilot adapts three public OSHA reports into prospective checks and pairs each with an authored control. The model sees only the prospective check. Both routes referred all three incident cases, cleared two controls, and referred the third. The 7B route added three model calls and changed zero final decisions. Batch times were 14 seconds for the small route and 61 seconds for the full route. This is a convenience sample for exercising the incident evaluation. CAS coverage and independent annotation remain open. [Cases and provenance](../experiments/incident_cases.json) [Full incident results](../experiments/results/incident_pilot.json) [Small-only incident results](../experiments/results/incident_pilot_small.json)

The follow-up adds six distinct public incidents from OSHA and the U.S. Chemical Safety Board, each with an authored control. The full cascade flagged **3/6** incident conditions and referred the other three. Among the six new controls, it cleared four and issued two false alarms. Across both incident batches, it flagged **3/9** incident conditions, referred six, and cleared zero. Across the nine controls, it cleared six, flagged two, and referred one. The cases were source-checked during drafting. They still need independent review. [New cases and provenance](../experiments/incident_followup.json) [Per-case results](../experiments/results/incident_followup.json)

## Full 1.5B QLoRA comparison

All three conditions ran on the laptop's Intel Arc 130T using PyTorch XPU 2.12 and the native bitsandbytes XPU backend. Each adapter trained for one epoch on the same 224 development questions in the same order. The effective training batch was eight, processed four examples at a time. All conditions used the same 202 calibration and 206 test questions.

| Condition | Correct out of 206 before thresholding | Explicit deferrals before thresholding | Answers after 15%-target calibration | Wrong among those answers |
|---|---:|---:|---:|---:|
| Frozen NF4 baseline | 139 | 5 | 43 | 5/43 (11.6%) |
| Standard QLoRA | 132 | 0 | 85 | 10/85 (11.8%) |
| QLoRA with “not sure” labels | 94 | 92 | 102 | 14/102 (13.7%) |

The “not sure” adapter made 114 substantive predictions before confidence thresholding, with 20 wrong. The standard adapter made 206, with 74 wrong. At the empirically selected 15% calibration target, the standard adapter answered nearly twice as many held-out questions as the frozen model at a similar observed error rate. The “not sure” adapter answered the most at that calibration setting and had the lowest raw exact-match accuracy because explicit deferrals count as missing the gold letter. The QLoRA thresholds use empirical calibration error. The fixed-policy confidence bound earlier in this report applies to the separate checklist run.

The frozen, standard, and abstention conditions took about 67, 215, and 267 seconds respectively, including model load and evaluation. Verification matched every saved score to its split ID and gold label, recomputed the decision counts, and checked that both adapters had finite, nonzero learned weights. [Comparison metrics](../experiments/results/qlora/metrics.json) [Frozen scores](../experiments/results/qlora/frozen_scores.jsonl) [Standard scores](../experiments/results/qlora/ordinary_scores.jsonl) [Abstention scores](../experiments/results/qlora/abstention_scores.jsonl)

## Reproduce

From the repository root, use Python 3.10 or newer.

```bash
python -m pip install numpy scipy matplotlib
python experiments/replay_cascade.py --figure experiments/results/cascade_replay.png
python experiments/train_abstention.py --prepare-only
```

The confidence experiment rotates eligible questions through all four choice positions, maps letters back to the original choice, and compares the first-token score with greedy generation. It samples one question per topic from the test split across confidence quartiles. The grounded evaluation uses 20 authored cases with clear concerns, matched acceptable examples, and deliberately incomplete descriptions. Retrieval selects a brief paraphrased passage from the small, versioned [source set](../experiments/grounded_cases.json). Grounded evaluation cutoffs are fixed smoke-test settings. The cases were authored for this project and have no independent review or incident provenance.

Use Qwen's Q4_K_M GGUF checkpoints to run on CPU. Save both 7B shards in the same directory and pass the first shard. The scripts also support the regular Transformers checkpoints. [1.5B files](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) [7B files](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f)

```bash
npm install --prefix .cache/defer --ignore-scripts --no-audit --no-fund node-llama-cpp@3.22.3
python experiments/validate_confidence.py --gguf .cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf --sample 100
python experiments/live_cascade.py --small .cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf --large .cache/defer/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
python experiments/live_cascade.py --small .cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf --large .cache/defer/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --cases experiments/incident_cases.json --output experiments/results/incident_pilot.json
python experiments/live_cascade.py --small .cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf --large .cache/defer/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --cases experiments/incident_followup.json --output experiments/results/incident_followup.json
python experiments/live_cascade.py --small .cache/defer/qwen2.5-1.5b-instruct-q4_k_m.gguf --large .cache/defer/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf --cases experiments/checklist_cases.json --output experiments/results/fixed_policy_checklist.json
```

Both QLoRA adapters see the same 224 development questions, in the same order, with the same five available options. The abstention adapter uses E on the 107 development questions the historical 1.5B baseline missed. This is a proxy for difficulty. The comparison fits temperature on 202 calibration questions and evaluates on 206 fixed test questions. The code runs the frozen NF4 baseline and both adapters sequentially. It saves per-question scores and can resume from completed conditions.

The actual checkpoint passed CPU and XPU preflights. In the isolated Windows environment, Triton required an additional SYCL build setup, so the XPU run used the native bitsandbytes backend with Triton disabled. The base weight file was checked against its published SHA-256 digest. [Qwen checkpoint revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) [PyTorch XPU setup](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)

```bash
python -m pip install torch "transformers>=4.57,<5" "peft>=0.17,<0.19" "bitsandbytes>=0.46" accelerate numpy scipy
python experiments/train_abstention.py
```

On the configured Intel XPU environment, the completed run used these flags.

```bash
python experiments/train_abstention.py --device xpu --model .cache/defer/qwen25-15b-hf --train-microbatch 4 --eval-batch-size 8 --resume
```
