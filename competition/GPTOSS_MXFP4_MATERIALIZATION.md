# Materializing an F artifact into gpt-oss-20b (MXFP4-native) — proposal

## Why the Qwen materialize path doesn't transfer as-is
`daytona_materialize` decodes the F model's 4-bit payloads to float32 and writes them into
plain bf16/fp32 safetensors tensors of the base (works for Qwen3-4B, Luciole-1B, Ministral-8B).
`openai/gpt-oss-20b` ships natively MXFP4-quantized: expert weights are stored as
`*_blocks` (uint8, two E2M1 nibbles per byte, shape (..., S, 16)) plus `*_scales` (uint8 E4M3,
shape (..., S)) — one scale per 32 weights. Writing dequantized NF4 values into those tensors
is a category error.

## What already works in our code
`competition/ws_ab.py` already knows the MXFP4 layout:
- `freeze_blocks(..., include_mxfp4=True)` dequantizes `*_blocks`/`*_scales` to float32 and
  samples 256-float held-out chunks from them — so an F emit/ablation arm for gpt-oss-20b is
  possible today (`fab --base openai/gpt-oss-20b`, H100).
- `mxfp4_dequant(blocks, scales)` is the decode side.

## Proposed gpt-oss-aligned materialization
1. **Payload stays float32-chunk-based**: the F writer emits the same 4-bit q*scale payload for a
   256-float chunk of the *dequantized* MXFP4 expert block (prompt carries the chunk, not the
   storage format). No dataset change needed.
2. **Add `mxfp4_quant(vals) -> (blocks_u8, scales_u8)`** in `ws_ab.py` — the inverse of
   `mxfp4_dequant`: per 32-element group, scale = amax/448 (E2M1 max), clamp, quantize each value
   to E2M1 (nearest of {0,.5,1,1.5,2,3,4,6} × scale), pack two nibbles per byte (high nibble =
   even element, matching `mxfp4_dequant`), scale stored as E4M3 uint8. Block offsets must be
   32-aligned — enforce in `select_block_indices` when the matrix is MXFP4 (offset % 32 == 0).
3. **Materialize for MXFP4 bases**: in `daytona_materialize`, when the target tensor is
   `*_blocks` with a `*_scales` sibling, decode the payload to float32, run `mxfp4_quant`,
   and write the packed bytes/scales instead of float32 values. Rel-err is then measured
   against the *original MXFP4-dequantized* chunk (round-trip through the same quant grid), which
   is the honest metric: it measures payload fidelity, and the model stays loadable because the
   storage format is preserved.
4. **Eval**: `fab-gptoss20b` (H100, emit 24 MXFP4 blocks with `halo-ws-f-sft-gptoss20b`),
   `mat-gptoss20b` (requantize + write + sanity-generate + chunked ppl vs base), then
   `h2h`/`qa-f-mat-gptoss20b`. Expected ceiling: payload rel-err vs the dequantized chunk; the
   model's own MXFP4 round-trip error is the floor, so match_rate/pass@5pct are reported against
   the dequantized ground truth, not the original fp32 weights.

## Status
- Luciole-1B chain enqueued (fab → mat → h2h → qa) — bf16 path, works with current code via `--base`.
- gpt-oss chain needs the `mxfp4_quant` + 32-aligned offsets + MXFP4 write branch (~60 lines in
  ws_ab/materialize). Not yet implemented; schedule after the luciole chain lands.
