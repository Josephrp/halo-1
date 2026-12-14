# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->


## Assets (read these first)

- [EXPLAINER.md](../EXPLAINER.md) — plain-language explanation of the weight-space method + 90 s animation brief (diagram: [docs/pipeline.svg](../docs/pipeline.svg))
- [RESULTS.md](../RESULTS.md) — auto-generated table of every head-to-head result, linked to its JSON in `Tonic/halo-demo-v1`
- [INVENTORY_AND_PROPOSAL.md](../INVENTORY_AND_PROPOSAL.md) — full asset inventory and the communication improvement plan
- [ASSETS.md](../ASSETS.md) — comprehensive catalogue of every model, dataset, Space and the collection
- EuskalQuant collection (all public assets): https://huggingface.co/collections/Tonic/euskalquant-halo-weight-space-assets
- Spaces: explainer + 18 s film https://huggingface.co/spaces/Tonic/halo-weightspace · make-your-own-model https://huggingface.co/spaces/Tonic/euskalquant
- Headline models: `Tonic/halo-full-luciole1b` (full generated 1B), `Tonic/halo-wf-materialized-v2`, `Tonic/halo-ws-f-materialized-v2`, `Tonic/halo-kernel-w-sft-fast-merged`

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @Josephrp
- Branch of the public fork that holds the final code: submission (github.com/Josephrp/halo-1)
- X post about the fine-tune (finetune.post): https://x.com/josephpollack/status/2131135014658306532

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->


### Detailed size / speed / quality vs origin models

| Artifact | Weights | Quality vs origin | Speed |
|---|---|---|---|
| `Tonic/halo-full-luciole1b` | 2.64 GB (same as origin; 1,282/1,282 blocks generated) | ppl 1.2224 vs 1.4418 (**0.848**), MMLU 0.183 vs 0.120 (**+0.063**) | gen ~62 blocks/s/shard, full run ~12 h / ~$60-90 |
| `Tonic/halo-full-partial-luciole1b` | 2.64 GB | ppl ratio **0.847** | 20% checkpoint |
| `Tonic/halo-wf-materialized-v2` | 8.05 GB (= origin) | ppl 1.0038, MMLU **+0.040** (0.460 vs 0.420) | kernels **3.21x**, pass@1 1.000 vs 0.375 |
| `Tonic/halo-ws-f-materialized-v2` | 8.05 GB (= origin) | ppl 1.0001, MMLU **+0.010** | - |
| `Tonic/halo-ws-f-materialized-gemma4e2b` | 10.25 GB (= origin) | ppl 1.0001, MMLU **+0.010** | - |
| `Tonic/halo-ws-f-materialized-gptoss20b` | **13.76 GB vs 41.27 GB (3.0x smaller)** | ppl 1.0000 | - |
| `Tonic/halo-kernel-w-sft-fast-merged` | 8.05 GB (= origin) | ppl 1.0000, MMLU -0.090 (W-only) | kernels 3.21x, pass@1 1.000 |

Full per-family kernel table and per-artifact detail: [EXPLAINER.md](../EXPLAINER.md) §5, [RESULTS.md](../RESULTS.md), and each model card on HuggingFace.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Josephrp, 2026-12-02
