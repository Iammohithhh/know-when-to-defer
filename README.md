# Know When to Defer

Small open LLMs for laboratory safety questions that answer when they are confident and defer to a human when they are not.

> **Status:** work in progress. Benchmarking and calibration study complete; deferral policy, fine-tuning and the end-to-end system are in progress.

## Why

LLMs are increasingly used for lab work, including safety questions, and LabSafety Bench [1] shows they are unreliable there. For safety, a confident wrong answer is worse than no answer. This project builds an assistant on small open models (0.5B to 8B parameters) that can say "I am not sure" and escalate, instead of always answering.

See [`docs/proposal.md`](docs/proposal.md) for the full problem statement and plan.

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

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | Project proposal |
| `experiments/` | Benchmark, calibration and analysis code, and results (added as the work progresses) |

## Reference

[1] Y. Zhou et al. *LabSafety Bench: Benchmarking LLMs on Safety Issues in Scientific Labs.* Nature Machine Intelligence, 2026. arXiv:2410.14182.
