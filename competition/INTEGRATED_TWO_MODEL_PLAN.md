# Integrated Two-Model Plan v3: kernel-writer W + binary-filler F (Halo post-training only)

Date: 2026-12-05. Cutoff: 2026-12-10 23:59 CET. Track: ft-hf, Qwen/Qwen3-4B-Instruct-2507.
VCV dropped (α=0 best, 120-step flat). Plain verified GRPO/SFT/DPO on Halo throughout.

## End state
W (writes dequant/load kernels, multi-turn) + F (emits packed low-bit payloads) together quantize
any target model, trained purely via Halo post-training. Demo later; artifacts now.

## 0. Judging = verified verifiers, not LLM judges
- All rewards/evals are **procedural verifiers** (compile+run+latency for kernels; decode+rel-err+ppl-guard for payloads). No LLM-as-judge anywhere in the reward path.
- LLMs (Nebius/OpenRouter teachers) may **propose verifier code**, but every verifier is itself verified before use: (a) LLM review pass for holes/reward-hacking, (b) procedural test suite (known-good, known-bad, edge cases, adversarial cases like the stdin-reference hack we already closed), (c) only then wired into the reward.
- Verifier registry in `competition/verifiers/` with tests; a verifier that fails its own tests is never used.

## 1. Data generation — focused, diverse, cheap
Teacher sources (budget-tracked in scratchpad/budgets.json, ≤$100/provider):
- **Nebius Token Factory** (`https://api.tokenfactory.nebius.com/v1`, key in scratchpad): free tier serves
  big instruct models (e.g. Qwen3-235B-A22B-Instruct-2507) — use as the *primary teacher* for kernel code.
- **OpenRouter** (`:free` slugs rotate; good picks for coding: Qwen3-Coder:free, GLM-4.5-Air, Kimi K2.6;
  limits ~20 rpm / 50–1000 req/day) — use for *diversity* (second teacher, paraphrase, judge-of-quality).
- Never use a private HF repo for teachers; all teacher outputs verified locally before use.
Diversity axes for kernel cases: op family (matmul variants, attention pieces, norm, activations, reductions,
convs), shape regimes (small/large/odd), precision (bf16/fp16), target (correctness-only vs speed),
difficulty tier. Multi-turn trajectories: write → compile → profile → fix (Kevin 2507.11948, Dr. Kernel
KernelGym). Filler data: real weight chunks from several public models (0.6B–4B), low-rank SVID-style payloads
(LittleBit 2506.13771) so 4B passes the ppl guard; block-fakequant kept as a control arm.
Scale: 2–5k verified multi-turn trajectories for W; 2k+ verified payload chunks for F. Whole families/models held out.

## 2. Seeds — randomized, not clustered
Drop 731/732/733 (clustered, and 732's base was saturated). Use random 5-digit seeds e.g. **64122, 90417, 11893**,
fixed per run and recorded in the manifest; 3 repeats per point, same job, same seed, all points reported.

## 3. Compute: Modal + HuggingFace together
- **Modal** (L4 $0.79/hr, A100 when needed) with our own image `cr.hf.co/tonic/halo-grpo:v12` (HF container
  registry) for: data synthesis, SFT, F training, demos. HF Spaces used for any public demo/trackio logging
  (`Tonic/halo-kernel-grpo-trackio` pattern) — Modal computes, HF hosts/artifacts/logs.
- **HF Jobs** (rtx-pro-6000, $2.75/hr, $74.27/$100 spent) for W's GRPO arms as two jobs (trainer + SGLang server) —
  the proven layout; colocated Modal weight-sync is blocked by the `/pause_generation` bug (file upstream).
- Both models do **not** need separate remote VMs for everything: synthesis + SFT + F fit one L4; W's GRPO needs
  trainer+server (2 jobs) but only for short 30-step arms. Eval of arms can run via OpenRouter/Nebius API (no GPU).
- Train longer where cheap: SFT epochs up on L4 (data is the bottleneck, not GPU-hours); GRPO stays 30-step arms
  but more seeds/arms; consider 60-step arm once at one seed to test the flat-120-step signal.

## 4. Halo ecosystem as the improvement substrate
- Rewards run inside `halo.environments` (environment renders episodes, returns verifiable outcomes) � the verifier registry plugs in there, not into ad-hoc scripts.
- Weight sync + async rollouts + SGLang/vLLM clients reused for GRPO arms; reference-benchmark kit for any speed claims; `make verify-ep` comparison harnesses to prove base behavior unchanged.
- Recipes under `examples/` are the config base; unknown config keys are refused, so all changes go through declared keys.
- Verifier changes are code-reviewed like any halo patch: ruff + CPU tests in the image before push.
- `halo.environments` + `scripts/training/grpo/environmental.py` for multi-turn env rollouts (Ray actors),
  weight sync to SGLang, async rollouts — reuse, don't rebuild.
- Reference benchmarks kit for any speed claims; comparison harnesses (`make verify-ep`) to prove training
  didn't change base behavior.
- Recipes under `examples/grpo/environmental/kernel/` as the base configs.

## 5. Training plan
W: SFT (multi-turn verified trajectories, warm start `Tonic/halo-kernel-sft-r1`) → GRPO arms on HF Jobs:
  seeds {64122, 90417, 11893} × {single-turn-only, multi-turn} × {plain-GRPO, TRLOO} × 3 repeats, 30 steps,
  reward = verified correctness + measured speedup (profiling reward per Dr. Kernel).
F: SFT on payload chunks (Modal L4) → GRPO with emit-verifier reward, seeds × {block-fakequant, low-rank} × 3.
DPO stage from failed turns before GRPO (pipeline exists: `teacher_dpo.py`).

## 6. Evaluation (one command each)
- W: `python -m competition.eval_kernel --base_url <server>/v1 --holdout N --seed S` (holdout pass@1 vs base).
- F: `python -m competition.ws_demo --emit-model <F>` (emit rel err + artifact size + ppl delta on seeded WikiText-2).

## 7. Milestones to Dec 10
1. Teacher pipeline wired to Nebius + OpenRouter, synthesis running on Modal L4 (500+ trajectories).
2. W: SFT + GRPO sweep on HF Jobs, randomized seeds, all points reported.
3. F: payload dataset 2k+ chunks, SFT on Modal, emit A/B vs base.
4. Public artifacts (models, datasets, cards via `competition/model_card.py`), trackio space for logs.
5. Truthful `submission.yaml` + `SUBMISSION.md` at every commit; push to `Josephrp/halo:submission` well before cutoff.

## Risks
- Free-tier rate limits (OpenRouter 50–1000/day) → batch synthesis, cache aggressively, Nebius as primary.
- HF Jobs budget $25.73 left → keep arms 30-step, share server job across arms where possible.
- Modal colocated GRPO blocked — don't spend time there.
