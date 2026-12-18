
## 2026-12-18 — experiment paused by participant (fleet shutdown)
- Fleet stopped: loop halted, all 55 Lium pods reaped, balance $207.15 remaining.
- fullgen-e4b (E4B language-model weight writing, 96 shards x 32k blocks plan = 10.5% of LM):
  1,673,664 / 3,072,000 blocks emitted (54.5% of plan = 5.70% of the 29.37M-block LM), 48/54 uploaded shards complete.
  Shard files resume on re-run: Tonic/halo-full-e4b (e4b_*_emitted.jsonl); matfull-e4b pending.
- E4B kernel data DONE: Tonic/halo-kernel-probs-e4b (80 train + 16 holdout E4B-shaped problems),
  Tonic/halo-kernel-traj-e4b (504 sandbox-verified SFT rows, 2,459 merged with v2).
  w-e4b (Qwen3-4B writer on merged data) -> merge-w-e4b -> eval-w-e4b were queued, not started.
- Completed headline results unchanged: W champion pass@1 1.000 / 3.21x; full Luciole-1B ppl ratio 0.848 / MMLU +0.063;
  int4 artifact native eval vs parent vs GGUF Q4_K_M in quant_compare_i4-vs-gguf.json; wf-gemma4e2b ppl 0.8606 / MMLU +0.026.
