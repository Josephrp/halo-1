# ASSETS — complete catalogue of the Halo ft-hf weight-space project

Generated 2026-12-16 13:17 UTC from live HuggingFace state. Everything below is public.

**Collection (euskaquant catalogue):** https://huggingface.co/collections/Tonic/euskaquant-halo-weight-space-assets — every asset below is in it.
**Spaces:** explainer + 18 s concept film: https://huggingface.co/spaces/Tonic/halo-weightspace · make-your-own-model app: https://huggingface.co/spaces/Tonic/euskaquant

## Models (47)

| Model | Role |
|---|---|
| [halo-full-luciole1b](https://huggingface.co/Tonic/halo-full-luciole1b) | FULL 1B model, every weight block F-generated — first model materialized entirely non-deterministically (ppl 0.848, MMLU +0.063) |
| [halo-full-luciole1b-i4](https://huggingface.co/Tonic/halo-full-luciole1b-i4) | Compact int4 artifact of the fully generated Luciole-1B (raw emitted 4-bit codes + scales, block=64) — ~2.1 GB vs 2.65 GB bf16; native-int4 eval ppl 2.2590 / MMLU 0.237 (vs parent 1.3547 / 0.323, vs HF GGUF Q4_K_M 1.4173 / 0.260) |
| [halo-full-luciole1b-i4-dq](https://huggingface.co/Tonic/halo-full-luciole1b-i4-dq) | bf16-dequantized eval copy of the int4 artifact (ppl ratio 1.843, MMLU -0.010 vs ancestor) |
| [halo-full-partial-luciole1b](https://huggingface.co/Tonic/halo-full-partial-luciole1b) | 20% partial checkpoint of the full generation (ppl ratio 0.847) |
| [halo-kernel-sft-r1](https://huggingface.co/Tonic/halo-kernel-sft-r1) | W LoRA, r1 variant |
| [halo-kernel-w-sft](https://huggingface.co/Tonic/halo-kernel-w-sft) | W kernel-writer LoRA (base) |
| [halo-kernel-w-sft-band-early](https://huggingface.co/Tonic/halo-kernel-w-sft-band-early) | W LoRA, early-band targets |
| [halo-kernel-w-sft-band-late](https://huggingface.co/Tonic/halo-kernel-w-sft-band-late) | W LoRA, late-band targets |
| [halo-kernel-w-sft-band-mid](https://huggingface.co/Tonic/halo-kernel-w-sft-band-mid) | W LoRA, mid-band targets |
| [halo-kernel-w-sft-fast](https://huggingface.co/Tonic/halo-kernel-w-sft-fast) | W kernel-writer LoRA, fast arm (pass@1 1.000, 3.21x) |
| [halo-kernel-w-sft-fast-merged](https://huggingface.co/Tonic/halo-kernel-w-sft-fast-merged) | w-sft-fast merged into Qwen3-4B |
| [halo-kernel-w-sft-gemma4](https://huggingface.co/Tonic/halo-kernel-w-sft-gemma4) | W LoRA (gemma-4) |
| [halo-kernel-w-sft-gemma4e2b](https://huggingface.co/Tonic/halo-kernel-w-sft-gemma4e2b) | W LoRA (gemma-4-E2B) |
| [halo-kernel-w-sft-gemma4e2b-merged](https://huggingface.co/Tonic/halo-kernel-w-sft-gemma4e2b-merged) | supporting experiment artifact |
| [halo-kernel-w-sft-gptoss20b](https://huggingface.co/Tonic/halo-kernel-w-sft-gptoss20b) | W LoRA (gpt-oss-20b) |
| [halo-kernel-w-sft-gptoss20b-attn](https://huggingface.co/Tonic/halo-kernel-w-sft-gptoss20b-attn) | W LoRA (gpt-oss-20b, attention-only) |
| [halo-kernel-w-sft-luciole1b](https://huggingface.co/Tonic/halo-kernel-w-sft-luciole1b) | W LoRA (Luciole-1B) |
| [halo-kernel-w-sft-ministral8b](https://huggingface.co/Tonic/halo-kernel-w-sft-ministral8b) | W LoRA (ministral-8B) |
| [halo-kernel-w-sft-v2](https://huggingface.co/Tonic/halo-kernel-w-sft-v2) | W kernel-writer LoRA v2 |
| [halo-kernel-w-sft-v2-merged](https://huggingface.co/Tonic/halo-kernel-w-sft-v2-merged) | w-sft-v2 merged into Qwen3-4B |
| [halo-kernel-ziburu-large-bit-best](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-best) | F bit-writer, best checkpoint |
| [halo-kernel-ziburu-large-bit-grpo-wc-r33-s64122-a0](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r33-s64122-a0) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-grpo-wc-r33-s64122-a0p5](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r33-s64122-a0p5) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-grpo-wc-r33-s90417-a0](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r33-s90417-a0) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-grpo-wc-r35-s64122-a0](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r35-s64122-a0) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-grpo-wc-r35-s64122-a0p5](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r35-s64122-a0p5) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-grpo-wc-r35-s90417-a0](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r35-s90417-a0) | F bit-writer, bit-GRPO (ziburu) |
| [halo-kernel-ziburu-large-bit-grpo-wc-r35-s90417-a0p5](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-grpo-wc-r35-s90417-a0p5) | supporting experiment artifact |
| [halo-kernel-ziburu-large-bit-s731-a0](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-s731-a0) | F bit-writer variant |
| [halo-kernel-ziburu-large-bit-s731-a0p5](https://huggingface.co/Tonic/halo-kernel-ziburu-large-bit-s731-a0p5) | supporting experiment artifact |
| [halo-wf-materialized-fast](https://huggingface.co/Tonic/halo-wf-materialized-fast) | W+F materialized Qwen3-4B, fast W arm (ppl 0.9998) |
| [halo-wf-materialized-gemma4e2b](https://huggingface.co/Tonic/halo-wf-materialized-gemma4e2b) | supporting experiment artifact |
| [halo-wf-materialized-v2](https://huggingface.co/Tonic/halo-wf-materialized-v2) | W+F materialized Qwen3-4B (MMLU +0.040) |
| [halo-ws-demo-qwen3-0.6b-i4](https://huggingface.co/Tonic/halo-ws-demo-qwen3-0.6b-i4) | demo materialized Qwen3-0.6B |
| [halo-ws-f-demo-ckpt100](https://huggingface.co/Tonic/halo-ws-f-demo-ckpt100) | F demo writer ckpt100 |
| [halo-ws-f-demo-final](https://huggingface.co/Tonic/halo-ws-f-demo-final) | F demo writer |
| [halo-ws-f-materialized-gemma4](https://huggingface.co/Tonic/halo-ws-f-materialized-gemma4) | F-materialized gemma-4 |
| [halo-ws-f-materialized-gemma4e2b](https://huggingface.co/Tonic/halo-ws-f-materialized-gemma4e2b) | F-materialized gemma-4-E2B (MMLU +0.010) |
| [halo-ws-f-materialized-gptoss20b](https://huggingface.co/Tonic/halo-ws-f-materialized-gptoss20b) | F-materialized gpt-oss-20b (ppl 1.0000) |
| [halo-ws-f-materialized-luciole1b](https://huggingface.co/Tonic/halo-ws-f-materialized-luciole1b) | F-materialized Luciole-1B (layer-slice arm) |
| [halo-ws-f-materialized-v2](https://huggingface.co/Tonic/halo-ws-f-materialized-v2) | F-materialized Qwen3-4B (ppl 1.0001, MMLU +0.010) |
| [halo-ws-f-materialized-x](https://huggingface.co/Tonic/halo-ws-f-materialized-x) | F-materialized Qwen3-4B variant |
| [halo-ws-f-sft](https://huggingface.co/Tonic/halo-ws-f-sft) | F writer LoRA (base) |
| [halo-ws-f-sft-gemma4e2b](https://huggingface.co/Tonic/halo-ws-f-sft-gemma4e2b) | F writer LoRA (gemma-4-E2B) |
| [halo-ws-f-sft-gptoss20b](https://huggingface.co/Tonic/halo-ws-f-sft-gptoss20b) | F writer LoRA (gpt-oss-20b) |
| [halo-ws-f-sft-luciole1b](https://huggingface.co/Tonic/halo-ws-f-sft-luciole1b) | F writer LoRA (Luciole-1B) — writer of the full 1B generation |
| [halo-ws-f-sft-v2](https://huggingface.co/Tonic/halo-ws-f-sft-v2) | F weight-bit-writer LoRA (Qwen3-4B) — the writer behind materialized models + EuskaQuant Space |

## Datasets (14)

- [halo-demo-v1](https://huggingface.co/datasets/Tonic/halo-demo-v1) — all evaluation result JSONs (h2h ppl/MMLU QA)
- [halo-full-luciole1b](https://huggingface.co/datasets/Tonic/halo-full-luciole1b) — 6.1 GB, 192 resumable shards — the full F-generation of Luciole-1B (4.13M blocks)
- [halo-kernel-mt-data](https://huggingface.co/datasets/Tonic/halo-kernel-mt-data) — kernel generation data + `ab-eval-w-fast.json` (pass@1 1.000, 3.21x)
- [halo-kernel-mt-pending](https://huggingface.co/datasets/Tonic/halo-kernel-mt-pending) — supporting dataset
- [halo-kernel-probs-18](https://huggingface.co/datasets/Tonic/halo-kernel-probs-18) — supporting dataset
- [halo-kernel-teacher-data](https://huggingface.co/datasets/Tonic/halo-kernel-teacher-data) — supporting dataset
- [halo-kernel-teacher-data-r1](https://huggingface.co/datasets/Tonic/halo-kernel-teacher-data-r1) — supporting dataset
- [halo-kernel-traj-v2](https://huggingface.co/datasets/Tonic/halo-kernel-traj-v2) — W kernel-writer training trajectories
- [halo-metrics](https://huggingface.co/datasets/Tonic/halo-metrics) — run metrics
- [halo-trajectories](https://huggingface.co/datasets/Tonic/halo-trajectories) — supporting dataset
- [halo-ws-data-ws2](https://huggingface.co/datasets/Tonic/halo-ws-data-ws2) — supporting dataset
- [halo-ws-data-ws3](https://huggingface.co/datasets/Tonic/halo-ws-data-ws3) — supporting dataset
- [halo-ws-data-ws4](https://huggingface.co/datasets/Tonic/halo-ws-data-ws4) — F training rows (weight-space)
- [halo-ws-f-ab](https://huggingface.co/datasets/Tonic/halo-ws-f-ab) — F emitted-block A/B training rows

## Spaces & collection

- [euskaquant](https://huggingface.co/spaces/Tonic/euskaquant)
- [halo-weightspace](https://huggingface.co/spaces/Tonic/halo-weightspace)
- Collection: https://huggingface.co/collections/Tonic/euskaquant-halo-weight-space-assets

## Code & docs (this repo, branch `submission`)

- `competition/daytona_multimodel.py` (W/F SFT), `daytona_fullgen.py` (full generation, resumable shards), `daytona_materialize.py`, `daytona_eval_h2h.py`, `daytona_eval_qa.py`, `mini_openai_server.py`, kernel harnesses (`kernelgen*.py`, `kernel_bench.py`, ...)
- `competition/euskaquant/` — the make-your-own-model Space app + runbook
- `EXPLAINER.md` (narrative + animation brief), `RESULTS.md` (auto-generated results), `INVENTORY_AND_PROPOSAL.md`, `ASSETS.md` (this file), `docs/pipeline.svg`, `competition/SUBMISSION.md`

## Headline results

| Result | Value |
|---|---|
| W kernels, holdout pass@1 / speedup | 1.000 (24/24) / 3.21x vs base 0.375 / 0.99x |
| F-materialized ppl ratio (Qwen3-4B, gemma-4-E2B) | 1.0001 |
| F-materialized MMLU delta | +0.010 |
| W+F (wf-v2) MMLU | +0.040 (0.460 vs 0.420), ppl ratio 1.0038 |
| Full Luciole-1B (all weights generated) | ppl ratio 0.848, MMLU +0.063 |
| 20% partial Luciole-1B | ppl ratio 0.847 |
| Full Luciole-1B int4 artifact (raw generated 4-bit codes) | -dq: ppl 1.843, MMLU n=1000 -0.032, weight fidelity 0.0059 vs bf16 |
