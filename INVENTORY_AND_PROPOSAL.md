# Halo ft-hf "Weight-Space" Submission — Asset Inventory & Communication Improvement Proposal

*Deadline extended → time to make material improvements to submission assets. All artifacts are public under `Tonic/*` on HuggingFace; code on `Josephrp/halo-1:refs/heads/submission` (mirrored from private `ft-hf-weightspace`).*

---

## PART 1 — INVENTORY OF CURRENT ASSETS

### A. Code (submission branch `submission`, dir `competition/`)
| File | Purpose |
|---|---|
| `daytona_multimodel.py` | multi-family W/F LoRA SFT (halo sft), per-model MAXLEN/GPU sizing |
| `daytona_fullgen.py` | full-model generation (gen/matfull), stats prompt mode, resumable HF shards, `push_to_hub` compat fix |
| `daytona_materialize.py` | fab/mat/merge/wf materialization |
| `daytona_eval_h2h.py` | head-to-head vs per-family ancestor (ppl, MMLU QA, kernel speedup) |
| `daytona_eval_qa.py`, `daytona_eval_all.py` | MMLU QA + full eval |
| `mini_openai_server.py` | checkpoint-adapter serving for evals |
| `kernel_env_bundle.py` | env bundle for kernel eval sandbox |
| `kernelgen*.py`, `kernel_vcv*.py`, `kernel_bench.py` | kernel generation/eval harnesses |
| `EXPLAINER.md` | plain-language explainer + animation brief (added today) |
| `SUBMISSION.md`, `TRACK2_WEIGHT_SPACE_PLAN.md`, `FULL_RUN_PLAN.md`, etc. | plans/notes |

### B. Models (HF `Tonic/halo-*`)
**W adapters:** `halo-kernel-w-sft-v2(-merged)`, `-fast(-merged)`, `halo-kernel-w-sft-{band-early,mid,late}`, `-gptoss20b-attn`, `-gemma4e2b`, `-gemma4`, `-luciole1b`, `-ministral8b`, `-gptoss20b`, `halo-kernel-sft-r1`, ziburu bit-GRPO variants.
**F adapters:** `halo-ws-f-sft-v2`, `-gemma4e2b`, `-luciole1b`, `-gptoss20b`, demo ckpts.
**Materialized models:** `halo-ws-f-materialized-{v2,x,gemma4e2b,gemma4,gptoss20b,luciole1b}`, `halo-wf-materialized-{v2,fast}`, **`halo-full-luciole1b` (full 1B, all weights F-generated + W kernels)**, `halo-full-partial-luciole1b` (20% checkpoint), `halo-ws-demo-qwen3-0.6b-i4`.

### C. Datasets
`halo-kernel-traj-v2` (W trajectories), `halo-ws-data-ws4` (F training rows), `halo-ws-f-ab` (A/B emitted blocks), `halo-kernel-mt-data` (+`ab-eval-w-fast.json`), **`halo-full-luciole1b`** (6.1 GB, 192 shard files, 4.13M blocks), `halo-demo-v1` (all result JSONs), `halo-metrics`, teacher/probs sets.

### D. Published results (in `halo-demo-v1`)
| Result | Number |
|---|---|
| W kernel holdout pass@1 / speedup (w-fast) | **1.000 vs 0.375 base; 3.21× mean speedup** |
| F-materialized ppl ratio (Qwen v2/x, gemma4e2b) | 1.0001 |
| F-materialized MMLU Δ (Qwen, gemma4e2b) | **+0.010** each |
| W-only MMLU Δ (w-fast-merged) | −0.090 |
| **W+F wf-v2 MMLU Δ (Qwen3-4B)** | **+0.040 (0.460 vs 0.420)** |
| wf-v2 / wf-fast ppl ratio | 1.0038 / 0.9998 |
| 20% partial Luciole ppl ratio | 0.847 |
| **Full Luciole-1B ppl ratio** | **0.848 (1.2224 vs 1.4418)** — `h2h_full-luciole1b.json`; MMLU qa run done (`qa-full-luciole1b`) |

### E. Docs/explainers
`EXPLAINER.md` (new, with 90-s animation storyboard), `WRITEUP.latest.md`, `competition/SUBMISSION.md`, plan docs, `BUGS.md` (fleet bug log B26–B34+).

### F. Gaps in the current assets
1. No model cards on the key repos (HF READMEs are bare) — judges must open JSONs to find numbers.
2. Results scattered across `halo-demo-v1` JSONs; no single results table page.
3. No visual: no diagram of W/F/materialization pipeline, no animation.
4. `halo-full-luciole1b` card doesn't state ppl 0.848 / n_written=1282 prominently.
5. EXPLAINER exists but isn't linked from SUBMISSION.md / repo README.
6. Cost/effort story (192 shards, 8×4090 packs, ~$60–90/h, resume design) is only in logs.

---

## PART 2 — IMPROVEMENT PROPOSAL (communicating the unorthodox technique)

**Core message to land:** *We didn't fine-tune behavior — we trained adapters that **write the model's weights and kernels**, then materialized new models from the generated artifacts and beat the ancestor.* Unorthodox because the training target is the model's *parameters and code*, not its outputs.

### P1. One-page "technique card" per headline model (do first, highest value)
- For `halo-full-luciole1b`, `halo-wf-materialized-v2`, `halo-ws-f-materialized-v2`, `halo-kernel-w-sft-fast-merged`: HF model card with (a) one-paragraph method, (b) results table vs correct ancestor, (c) repro command, (d) link to dataset + explainer. Templates already exist in `ws_f_sft_v2_README.md` / `card_full.md` — promote them.

### P2. Single results page
- Publish `RESULTS.md` (repo root + HF Space/README) aggregating every `h2h_*.json` into one table with base, ppl ratio, MMLU Δ, pass@1, speedup, and the run command. Auto-generated from `halo-demo-v1` so it can't drift.

### P3. Pipeline diagram + 90-s animation (storyboard already in EXPLAINER.md §7)
- One static SVG/PNG: base model → {W-pen → kernels; F-pen → weight blocks} → materialize → eval vs ancestor. Use in README, SUBMISSION.md, and the animation's opening.
- Produce the animation from the EXPLAINER storyboard; host on HF Space.

### P4. "Why this is different" section (the implication)
- Emphasize: the generated bits are **checked to make sense** (stats-prompt mode, parse-rate ~100%, ppl ratios ≈1.0 prove the bits are valid weights, not noise), kernels are **compiled and benchmarked** (pass@1 + measured speedup), and the full model result (0.848) shows the technique **scales to every parameter of a model**, not just a few layers.
- Cost/effort transparency: full 1B materialization in ~12 h for ~$100 on consumer 4090s, fully resumable from HF — an argument that the method is practical, not a lab demo.

### P5. Reproducibility pack
- `repro/` in the submission repo: exact commands for (1) train W arm, (2) train F arm, (3) emit blocks, (4) materialize, (5) h2h eval, with pinned repo ids and seeds; outputs written outside the repo.

### P6. Link everything
- Cross-link: SUBMISSION.md ↔ EXPLAINER.md ↔ RESULTS.md ↔ HF model cards ↔ demo Space; add the animation link once hosted.

### Priority order (time-boxed)
1. P1 cards on the 4 headline models (today).
2. P2 RESULTS.md auto-aggregation (today).
3. P3 diagram + animation (today/tomorrow).
4. P4 implication section into EXPLAINER + SUBMISSION.md.
5. P5 repro pack (tomorrow).
