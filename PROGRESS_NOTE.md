# Progress note — 2026-12-14 ~14:15 UTC (everything paused by request)

## Fleet
- Lium runner loop STOPPED (was process …ee938); both running pods (f-luciole1b, f-ministral8b) deleted (200).
- All 8 pending compute jobs moved to `paused` (32 paused total = 24 fullgen packs + 8 arms). Balance $839.97, 0 pods.
- gemma4 (26B-A4B) dropped from docket (9 jobs skipped); gemma4e2b unaffected.

## Done (37 jobs) — headline results, all public under Tonic/*
- W champion `halo-kernel-w-sft-fast(-merged)`: kernel holdout pass@1 1.000 vs 0.375, 3.21× speedup.
- F-materialized: Qwen3-4B v2/x (ppl 1.0001, MMLU +0.010), gemma4e2b (ppl 1.0001, MMLU +0.010), gptoss20b (ppl 1.0000, 13.76 GB vs 41.27 GB = 3.0× smaller), luciole1b (1.0000).
- W+F `halo-wf-materialized-v2`: MMLU +0.040 (0.460 vs 0.420), ppl 1.0038.
- **Full Luciole-1B** `halo-full-luciole1b`: all 1,282 blocks F-generated (192 shards, 6.1 GB), ppl ratio **0.848** (1.2224 vs 1.4418), MMLU **+0.063** (0.183 vs 0.120); 20% partial 0.847. First model materialized entirely non-deterministically.

## gemma4e2b (google/gemma-4-E2B-it) — where we are
- DONE: w-gemma4e2b (W LoRA, 12 files), f-gemma4e2b (F writer, 93 files), fab-gemma4e2b, mat-gemma4e2b → `halo-ws-f-materialized-gemma4e2b` (9 files), h2h ppl ratio **1.0001**, qa MMLU **+0.010** (0.397 vs 0.387, n=300).
- REMAINING (paused): `mat-wf-gemma4e2b` (W+F merge), then h2h-wf/qa-wf/eval-wf — the combined arm for this base. merge-w-gemma4e2b also pending.

## Assets published
- Collection `Tonic/euskalquant-halo-weight-space-assets` (59 items: 43 models, 14 datasets, 2 spaces).
- Spaces: `Tonic/euskalquant` (make-your-own-model), `Tonic/halo-weightspace` (explainer + native 18 s animation + charts), `Tonic/post-training-is-all-you-need` (presentation, hero fade fixed).
- Repo `Josephrp/halo-1@submission`: EXPLAINER.md, RESULTS.md, ASSETS.md, INVENTORY_AND_PROPOSAL.md, docs/pipeline.svg, docs/charts/*.png, docs/halo_native_html_animation.html, competition/euskalquant/, 13 full model cards with detailed comparisons + charts.

## To resume
- Restart loop: `cd /c/Users/claud/scratchpad-ref && set -a && . ./lium.env && set +a && python -u lium_runner.py loop >> lium_loop.log 2>&1`
- Unpause arms by removing them from `lium_state.json` `paused` (loop honors paused).
