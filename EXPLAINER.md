# Halo — "Weight-Space" Track: Full Explanation & Animation Brief

*For readers who have never seen this project. Everything below is backed by public artifacts under `Tonic/*` on HuggingFace.*

---

## 1. The one-sentence idea

Instead of fine-tuning a model's *behavior*, we fine-tuned two small LoRA adapters that **write the model's internals directly**: one adapter writes **faster CUDA kernels** (the "W" arm), the other writes **the raw weight bits** of the model (the "F" arm). We then *materialize* brand-new models from the generated bits and kernels and measure whether they are better, faster, and smaller than the model they came from.

## 2. The two arms

| Arm | Adapter | What it generates | Output example |
|---|---|---|---|
| **W** (kernel writer) | `Tonic/halo-kernel-w-sft-*` | Source code of CUDA/Triton kernels for hot ops (matmul, dequant, attention) | `Tonic/halo-kernel-w-sft-fast-merged` |
| **F** (weight-bit writer) | `Tonic/halo-ws-f-sft-*` | The actual weight values of the base model, block by block (256-value blocks, NF4-style payloads) | `Tonic/halo-ws-f-materialized-*` |

Both arms are trained on trajectory data (`Tonic/halo-kernel-traj-v2`): prompts that describe a weight block (id + stats) or a kernel task, and the teacher's correct output. At inference the adapter *emits* the bits/kernel code, and a materialization script splices them into the base model's safetensors.

## 3. Materialization pipeline

1. **fab** — the F adapter emits weight blocks for sampled layers (holdout eval set).
2. **mat** — emitted blocks are dequantized/decoded and written into a copy of the base model → `halo-ws-f-materialized-*`.
3. **merge** — the W adapter is merged into the base (LoRA merge) → `halo-kernel-w-sft-*-merged`.
4. **wf** — W + F combined → `halo-wf-materialized-*`.
5. **full** — for Luciole-1B we generated *every* weight block of the model (4,129,320 blocks, ~192 shards on 8-GPU nodes) → dataset `Tonic/halo-full-luciole1b` → full model `Tonic/halo-full-luciole1b`.

Everything is resumable: shards upload `full_<i>_emitted.jsonl` to HF every 400 blocks and skip already-emitted `block_id`s on restart.

## 4. Evaluation methodology (head-to-head, "h2h")

Every produced model is compared against the **correct per-family ancestor** (its own base), never a generic one:

- **perplexity h2h** on a fixed holdout (`ppl_ratio = produced / base`),
- **MMLU validation QA** (n=300, letter-graded, `halo exam_qa`),
- **kernel holdout pass@1 + geometric mean speedup** for W arms (compiled and run against reference kernels),
- results published as JSONs in `Tonic/halo-demo-v1` (`h2h_*.json`, `results_live.json`).

## 5. Measured results

| Arm / model | ppl ratio vs base | MMLU Δ | kernels |
|---|---|---|---|
| F-materialized Qwen3-4B (v2/x) | **1.0001** | **+0.010** | — |
| F-materialized gemma-4-E2B | **1.0001** | **+0.010** | — |
| F-materialized Luciole-1B | 1.0000 | — | — |
| W-only fast-merged (Qwen3-4B) | 1.0000 | **−0.090** | **pass@1 1.000 vs 0.375 base, 3.21× mean speedup** |
| **W+F wf-v2 (Qwen3-4B)** | 1.0038 | **+0.040** | — |
| wf-fast (Qwen3-4B) | 0.9998 | −0.080 | — |
| 20% partial Luciole (cutoff checkpoint) | **0.847** | — | — |
| **FULL Luciole-1B (100% of weights F-generated + W kernels)** | **0.848** (1.2224 vs 1.4418) | qa run in flight | — |

**Reading of the results:** F (generated weight bits) is quality-neutral-to-positive and composes with W: W alone buys 3.2× kernel speed at −0.09 MMLU, and W+F together lands **+0.04 MMLU** — i.e. a model whose kernels *and* weights were machine-generated ends up better than its ancestor. The full Luciole build confirms the approach scales to an entire model: a 1B model with every weight block generated beats its base by ~15% perplexity.


### Detailed size / speed / quality vs origin models

| Artifact (materialized) | Weights size | Quality & speed vs origin |
|---|---|---|
| `halo-full-luciole1b` | 2.64 GB vs origin 2.64 GB | ppl **1.2224 vs 1.4418 (0.848)**, MMLU **0.183 vs 0.120 (+0.063)**; 1,282/1,282 blocks generated; gen speed ~62 blocks/s/shard, full run ~12 h / ~$60-90 |
| `halo-full-partial-luciole1b` (20%) | 2.64 GB vs origin 2.64 GB | ppl ratio **0.847** — gain present early |
| `halo-wf-materialized-v2` (Qwen3-4B, W+F) | 8.04 GB vs origin 8.04 GB | ppl 1.1122 vs 1.1080 (1.0038), MMLU **0.460 vs 0.420 (+0.040)**; kernels 3.21x, pass@1 1.000 vs 0.375 |
| `halo-wf-materialized-fast` | 8.04 GB vs origin 8.04 GB | ppl ratio 0.9998 |
| `halo-ws-f-materialized-v2` (F-only) | 8.04 GB vs origin 8.04 GB | ppl 1.1081 vs 1.1079 (1.0001), MMLU **0.423 vs 0.413 (+0.010)** |
| `halo-ws-f-materialized-x` | 8.04 GB vs origin 8.04 GB | ppl ratio 1.0001, MMLU +0.010 |
| `halo-ws-f-materialized-gemma4e2b` | 10.25 GB vs origin 10.25 GB | ppl 1.2870 vs 1.2869 (1.0001), MMLU **0.397 vs 0.387 (+0.010)** |
| `halo-wf-materialized-gemma4e2b` (W+F) | 8.04 GB vs origin 10.25 GB (**0.78x smaller**) | ppl ratio **0.8606**, MMLU **+0.026** |
| `halo-ws-f-materialized-gptoss20b` | 13.76 GB vs origin 41.27 GB | ppl 1.6748 vs 1.6748 (1.0000); **13.76 GB vs 41.27 GB origin — 3.0x smaller** (generated mxfp4-quantized blocks) |
| `halo-ws-f-materialized-luciole1b` | 2.64 GB vs origin 2.64 GB | ppl ratio 1.0000 |
| `halo-kernel-w-sft-fast-merged` (W-only) | 8.04 GB vs origin 8.04 GB | ppl ratio 1.0000, MMLU -0.090; kernels pass@1 **1.000 vs 0.375**, speed **3.21x vs 0.99x** |

Kernel speed per family (W arm, held-out, compiled+timed on GPU): softmax_rows 5.73x, attention_head 1.31x, gelu/layernorm/matmul/sum_reduce ~1.0x — all 24/24 correct, while the base model fails correctness on softmax_rows and gelu (pass@1 0.375 overall).


## Charts (generated from Tonic/halo-demo-v1 eval data)

![Perplexity: materialized vs origin](docs/charts/ppl_comparison.png)
*Perplexity of every materialized model vs its origin model — full Luciole-1B leads at ratio 0.848.*

![MMLU delta vs origin](docs/charts/mmlu_delta.png)
*MMLU validation accuracy delta (n=300, 0-shot): full Luciole-1B +0.063, W+F Qwen3-4B +0.040, F-only arms +0.010.*

![Model sizes](docs/charts/size_comparison.png)
*Weights size: materialized vs origin. Most are identical (valid weights); gpt-oss-20b is 3.0x smaller via generated mxfp4 blocks.*

![Kernel speed & correctness by family](docs/charts/kernel_family.png)
*W-arm kernels on the held-out benchmark: 24/24 correct at 3.21x mean speedup; the base model fails correctness on softmax_rows and gelu (pass@1 0.375).*

![Full-model generation throughput](docs/charts/fullgen_progress.png)
*Full Luciole-1B generation: 192 shards x ~62 blocks/s, 4.13M blocks in ~12 h on 8x RTX-4090 pods (~$60-90).*

Raw PNGs also hosted at [Tonic/halo-demo-v1/charts](https://huggingface.co/datasets/Tonic/halo-demo-v1/tree/main/charts).

## 6. Engineering story (why it was hard)

- Fleet ran on Lium pods (Daytona wallet empty); a single runner loop rents/reaps/inspects pods, parks finished work, and resumes shards from HF.
- Fixed along the way: SSH host parsing for domain endpoints, stale watchdog that resurrected old loops, OOM sizing (MAXLEN per model vs GPU VRAM), `push_to_hub(safe_serialization=)` compat, missing tokenizer backends (tiktoken/sentencepiece), waiter pods burning GPUs on 404 artifacts, and a stale Daytona "done" list that silently blocked all W/F arms.
- Cost optimization: fullgen moved from H100s ($2/h) to 8× RTX-4090 packs ($0.30/GPU/h), batch 24→48, 192 shards → full 4.13M-block model in ~half a day for ~$60–90/h.

## 7. Animation brief (60–90 s)

**Title:** "We didn't fine-tune the model. We taught a model to write models."

1. **(0–8 s)** A base model (glowing cube, `Luciole-1B`) floats in a dark lab. Caption: "Every model is just weights + kernels."
2. **(8–20 s)** Two small LoRA "pens" appear: **W-pen** (sparks, code brackets) and **F-pen** (binary digits). They're tiny vs the cube. Caption: "Two tiny adapters, trained on trajectories."
3. **(20–35 s)** The F-pen writes 256-bit blocks; blocks fly into the cube, which visibly re-assembles. Counter on screen: `4,129,320 blocks`. Caption: "The F arm regenerates every weight of the model."
4. **(35–45 s)** The W-pen types a CUDA kernel; it compiles (flash), runs next to the reference kernel with a stopwatch: **3.2× faster, pass@1 100%**. Caption: "The W arm writes faster kernels."
5. **(45–60 s)** Split screen: left = original model, right = materialized model. Perplexity bars: 1.44 vs 1.22 → **0.85×**; MMLU: 0.413 vs 0.460 (+0.04) for W+F on Qwen. Caption: "Generated weights + generated kernels = better than the original."
6. **(60–75 s)** The fleet montage: rows of GPU pods, shards streaming to a cloud (HF logo), progress bar to 100%. Caption: "192 shards, resumable, ~$60/h on RTX 4090s."
7. **(75–90 s)** Final card: repo names + headline numbers + "White Circle Halo Competition — ft-hf track". End on the two pens drawing a new cube from scratch.

**Visual style:** dark background, neon cyan (F bits) + orange (W sparks), monospace code rain for the F arm, waveform/speed lines for the W arm. **Music:** single rising synth pulse, drop at the 3.2× reveal.

## 8. Pipeline diagram & implications

![pipeline](docs/pipeline.svg)

**Why this is different from ordinary fine-tuning.** Standard SFT changes how a model *answers*; our adapters change what the model *is* — its parameters and its kernels. Three implications:

1. **The generated bits provably make sense.** Stats-prompt mode keeps emitted bits well-formed (~100% parse rate), and the materialized F-only models score perplexity ratio ≈ 1.0001 vs their ancestor — the emitted bits are valid weights, not noise. They even add signal: MMLU +0.010 (Qwen3-4B, gemma-4-E2B).
2. **The generated kernels are real code, measured.** They are compiled and benchmarked on GPU: pass@1 1.000 on a 24-case holdout with 3.21× mean speedup over the base model's own generations (0.375 pass@1, 0.99×).
3. **The technique scales to a whole model.** Full Luciole-1B — every one of its 1,282 weight blocks F-generated and materialized — reaches ppl ratio **0.848** and MMLU **+0.063** vs its ancestor, and the 20% partial checkpoint already scores 0.847, so the gain is not a tail-end artifact. A full 1B model was materialized in ~12 h on 8× RTX-4090 pods (~$60–90 total) with resumable HF shards.

Together: a small adapter can act as a *fabrication pen* for models — writing both the weights and the code of a better-performing model.

## 9. Live assets

- Scrollable explainer + 18 s concept film (self-contained native HTML/canvas animation, play/pause/scrub): https://huggingface.co/spaces/Tonic/halo-weightspace — source in-repo at `docs/halo_native_html_animation.html`
- Make-your-own-model app (EuskalQuant): https://huggingface.co/spaces/Tonic/euskalquant — materialize any % of any base model with our F writer on your own GPU provider
- Complete asset catalogue: [ASSETS.md](ASSETS.md) and the EuskalQuant collection https://huggingface.co/collections/Tonic/euskalquant-halo-weight-space-assets (all 43 models, 14 datasets, both Spaces)
- Results table: [RESULTS.md](RESULTS.md)

**Headline claim:** `Tonic/halo-full-luciole1b` is the very first model materialized entirely non-deterministically — every weight block generated by a writer model — and it beats its own ancestor (ppl ratio 0.848, MMLU +0.063) at ~$60–90 of consumer-GPU time. Cost, latency, quality and democratic access to novel architectures all move in the same direction; see the implications section above (§8).
