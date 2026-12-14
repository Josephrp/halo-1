---
# EuskaQuant (in-repo doc + publish runbook)
---

EuskaQuant is a Gradio demo (HF Space, SDK `gradio`) that lets a user:

1. **log in** to their own accounts — Hugging Face, Modal, Daytona, plus OpenRouter / Nebius
   Token Factory token APIs — with one-call validation and session-only handling
   (`credentials.py`);
2. **Run (one click)**: a pre-selected configuration — train the F writer
   (`daytona_multimodel --task f` on the verified ws4 payloads; the W is reused as-is), emit
   payloads for a configurable % of a supported base model's blocks, `matfull`, gated publish —
   with a live cost estimate that recomputes on every change;
3. **Custom run**: family → model dropdown over all Halo-matrix families (✅ = verified by our
   pipeline), %, shards, batch, optional F training in the same run, adapters, repos, provider
   and GPU, budget cap — again with a live estimate;
4. **cost calculator**: interactive per-step GPU-hour model (F SFT, block emission, materialize
   + ppl), scaled by the selected model's approximate bf16 size, with wall-clock vs GPU-hours,
   sourced price table, editable hour assumptions, price warnings, and the budget verdict
   (`cost.py`);
5. **publish the full materialized model** to a **gated** HF repo (`RepoSpec(private=True)`),
   with the competition-compliant card from `competition/model_card.py` and
   `fullgen_summary.json` from `matfull`.

The one-click path and the custom path share `pipeline.plan_fullgen` + `chain_f_sft`: one run
produces everything — F SFT → sharded block emission with the fresh adapter → `matfull` →
gated publish.

The Space itself is a CPU-only control plane: no GPU work happens in the Space process; every
GPU step runs in the user's provider account. Custom CSS/HTML lives in `static/style.css` and
the header/warning banners in `app.py`.

## Layout

```
competition/euskaquant/
  app.py            # gr.Blocks UI: Connect / Run (one click) / Custom run / Cost calculator
  credentials.py    # token validation (fail loud), masking, session env; never persists tokens
  cost.py           # sourced GPU price table, per-step hour model, budget guard, warnings
  providers.py      # HF Jobs / Modal / Daytona runners (thin wrappers, cleanup in finally)
  pipeline.py       # pure planning: pct->blocks->shards, command lines, repo spec, executor
  static/style.css  # theme
  space/            # files copied into the HF Space repo at publish time
```

## Run locally

```bash
python -m competition.euskaquant.app            # loopback, port 7860
python -m competition.euskaquant.app --share    # public gradio.live link
```

Gradio is already a Halo dependency (`pyproject.toml`: `gradio>=6.15.1,<7`); the module imports
without gradio installed, so the CPU tests exercise everything except the Blocks wiring.

## Publish the Space (participant's call, before the cutoff)

1. Create a Space under the team namespace: `https://huggingface.co/new-space` ->
   namespace `Tonic`, name `euskaquant`, SDK **gradio**, hardware **CPU** (free tier).
2. Copy into the Space repo: `competition/` (the package) and `space/README.md` ->
   `README.md`, `space/app.py` -> `app.py`, `space/requirements.txt` -> `requirements.txt`.
3. Optional Space secret `HF_TOKEN` (write) so the Space can pre-validate HF; all other tokens
   are entered per session in the UI.
4. Push. The Space URL goes into `competition/submission.yaml` `partner.url` and the writeup's
   "Platforms used" section (the demo drives GPU spend to Modal and token spend to
   OpenRouter/Nebius — the `modal`, `openrouter`, `nebius` best-use tracks; HF Jobs itself is
   not a best-use track ID, it is reported under Platforms used).

## Security model

- Tokens are validated with one cheap call per provider and held in `gr.State` (browser session);
  they are passed to the provider SDK or the remote job env and never logged, written to disk,
  or committed (the repo's trufflehog rule applies to this code too).
- Publishing uses the user's own HF token with `create_repo(..., private=True)` for gated
  repos. Note for the competition: judges cannot read private repos, so final submission
  artifacts must be public; gated is the demo default, public is one checkbox away.
- The UI warns that a public Space process can see session memory; production keys belong in a
  private Space or a self-hosted instance.

## Tests

`tests/cpu/competition/test_euskaquant.py` covers the cost math, budget refusal, pct/shard
planning, command shapes, credential masking, and that `app` imports without gradio/torch.
