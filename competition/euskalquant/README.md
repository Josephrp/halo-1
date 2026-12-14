# EuskalQuant — "make your own model" Space

Live demo: **https://huggingface.co/spaces/Tonic/euskalquant**

EuskalQuant lets anyone materialize a configurable percentage of any base model using our
trained **F (weight-bit-writer)** LoRA, on their own GPU provider (Hugging Face Jobs, Modal or
Daytona), publishing the result to their own (optionally gated) Hugging Face repo. Tokens are
entered in the browser's Connect tab and forwarded only to the provider SDK / remote job.

## Architecture

- `app.py` — Gradio UI: pick base model, writer adapter (`Tonic/halo-ws-f-sft-v2` or a family
  variant), materialization percentage, provider, budget cap. Refuses to launch above the
  estimated cost.
- `pipeline.py` — drives the remote job: fullgen-style block emission (`competition/daytona_fullgen.py`
  in stats prompt mode, resumable HF shards) → materialization (`competition/daytona_materialize.py`)
  → optional eval (`competition/daytona_eval_h2h.py`) → publish.
- `providers.py` / `api_providers.py` — HF Jobs / Modal / Daytona backends.
- `cost.py` — per-GPU-hour price caps and budget enforcement.
- `credentials.py` — token handling; nothing is stored server-side.
- `space_app.py` / `space_requirements.txt` — the Space entrypoint and requirements (kept here so the
  submission repo is self-contained; the Space repo carries them at its root).

## Runbook

1. Deploy: push this folder's `space_app.py` as `app.py` + `space_requirements.txt` as
   `requirements.txt` to a Space (sdk: gradio), or run locally: `pip install -r space_requirements.txt && python space_app.py`.
2. In the Space, open **Connect**, paste provider tokens, set a budget cap.
3. Choose base model + writer adapter + % to materialize, launch, and the Space streams job logs,
   then publishes the materialized model to your repo.

## Why it exists

`Tonic/halo-full-luciole1b` showed that a writer adapter can regenerate **every** weight of a
1B model (the first model ever materialized entirely non-deterministically; ppl ratio 0.848,
MMLU +0.063 vs its ancestor). EuskalQuant turns that into a tool: anyone with a base model, a
writer adapter and one GPU can mint their own variant — democratizing access to novel model
architectures, at a fraction of training cost (a full 1B materialization ran ~12 h on 8× RTX-4090
pods, ~$60–90 total, resumable from public shards).

See the repo root for `EXPLAINER.md`, `ASSETS.md`, `RESULTS.md` and the asset collection
https://huggingface.co/collections/Tonic/euskalquant-halo-weight-space-assets.
