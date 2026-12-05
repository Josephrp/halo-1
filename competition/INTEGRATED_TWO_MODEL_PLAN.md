# Integrated Two-Model Plan: kernel-writer + binary-filler (Halo post-training only)

Date: 2026-12-05. Cutoff: 2026-12-10 23:59 CET. Track: ft-hf, model Qwen/Qwen3-4B-Instruct-2507.
VCV is dropped (α=0 was the best arm; 120-step flat). Everything below uses plain verified GRPO/SFT/DPO on Halo.

## End state
Two Halo-post-trained models that together quantize any target model:
- **Writer model W**: given a target op/weight spec, emits a correct, fast dequant/load kernel (multi-turn: write → compile → profile → fix).
- **Filler model F**: given real weight tensors, emits the packed low-bit payload (codes + scales + header) in the exact format W's kernels decode.
- Demo (later): W + F quantize a real public model end-to-end; artifact = smaller checkpoint + ppl/size report.

## Current assets (reuse)
- `competition/kernelgen2.py`, `competition/kernel_vcv_trainer.py`, `competition/eval_kernel.py` — kernel cases, env, eval (holdout families held out).
- `competition/teacher_gen.py`, `teacher_dpo.py` (57 DPO pairs), `modal_sft.py` → `Tonic/halo-kernel-sft-r1`.
- Pilot result: 30-step α=0 holdout pass@1 0.833 vs base 0.500 (`Tonic/halo-kernel-vcv-best`).
- `competition/wsgen.py` (QuantConfig grid, fake_quantize_block, ppl guard), `competition/ws_demo.py` (emit-step verifier + real-model artifact builder), `competition/model_card.py`.
- Verifier fixes already in: proxy/full scale match, reference-in-memory stdin (reward-hack closed), ppl sign fix.

## Model W — kernel writer
Data:
1. Multi-turn trajectories per kernel case: turn 1 = initial kernel, turn 2+ = fix after compile/profile feedback (Kevin 2507.11948; Dr. Kernel KernelGym). Synthesize with a strong teacher via OpenRouter, verify every turn (compile + run + latency).
2. Scale: 130 rows → 2–5k verified rows across all kernel families; keep 2 families fully held out for eval.
3. DPO pairs from failed turns (chosen = fixed verified turn, rejected = failed turn) — we already have the pipeline (`teacher_dpo.py`).
Training:
4. SFT on verified multi-turn trajectories (warm start from `Tonic/halo-kernel-sft-r1`).
5. GRPO with plain group-relative advantage (no VCV), optionally TRLOO leave-one-out (arXiv 2602.05885) as a variant arm; reward = verified correctness + measured speedup (profiling-based reward, PR/PRS per Dr. Kernel).
6. Sweep: seeds {731, 732, 733} × {single-turn-only, multi-turn} × 3 repeats; report all points incl. slowdowns (manifest requires ≥3 same-job measurements).
Infra: HF Jobs two-job layout (trainer + SGLang server) — the proven path; Modal colocated weight-sync is blocked by the `/pause_generation` bug (file upstream). rtx-pro-6000 flavor.

## Model F — binary filler
Data:
1. Real weight chunks (256-float slices of real matrices from public models) → payload rows {config, blocks:[{scale, q}]} produced by the reference encoder, verified by decode (rel err ≤ 1e-3).
2. Use low-rank SVID-style payloads (LittleBit 2506.13771) so int4/block128 passes the ppl guard on 4B too; ws3 showed plain int4 on 4B fails guard 0.5 (Δ 2.15–8.90) while 0.6B passes (+0.30).
3. Scale: 256-sample slice → 2k+ chunks across layers/models; whole models held out for eval.
Training:
4. SFT on verified payload rows (emit format = exactly what `ws_demo.py` verifies).
5. GRPO with verifier reward on emit: decode(payload) vs reference chunk; plus ppl guard on the eval slice.
6. Sweep: seeds × {block-fakequant, low-rank-binary} × 3 repeats.
Infra: Modal L4 (cheap, proven for 4B LoRA SFT/synthesis) with our own image `cr.hf.co/tonic/halo-grpo:v12`.

## Evaluation (one command each)
- W: `python -m competition.eval_kernel --base_url <server>/v1 --holdout N --seed S` → holdout pass@1 vs base, whole families held out.
- F: `python -m competition.ws_demo --emit-model <F>` → emit rel err + artifact size + ppl delta on seeded WikiText-2 slice.

## Milestones to Dec 10
1. Multi-turn synthesis pipeline running (Modal L4) — 500+ verified trajectories.
2. W SFT+GRPO sweep (HF Jobs), multi-seed, all points reported.
3. F payload dataset 2k+ chunks (real weights), SFT on Modal, emit-skill A/B vs base.
4. Artifacts on HF with compliant cards (`competition/model_card.py`), datasets public.
5. Manifest + SUBMISSION.md truthful at every commit; push to `Josephrp/halo:submission` well before cutoff.

## Risks
- HF Jobs budget: $74.27 of $100 used; keep arms small (30 steps), reuse server job where possible.
- Modal budget ~$0.15 used; L4 synthesis is cheap.
- Colocated Modal GRPO stays blocked; do not spend more time there.
