# White Circle setup runbook (kernel-RL `white-circle` partner track)

White Circle is the competition organizer's policy-judge API: policies (flagged/allowed rules)
live in an **environment**, and `POST /api/events` returns a flagged/not-flagged verdict per
event. Halo's `whitecircle` reward term (already at `base_commit`) turns those verdicts into a
GRPO reward. We use one checklist term, `integrity`, in the kernel environment alongside the
deterministic verifier reward.

## One-time setup (no GPU, needs a `wc-` API key)

1. White Circle dashboard: create an environment named `halo-kernel-rl` (region **us**) and an
   API key. Do not reuse any other environment: `create-whitecircle-policies` attaches every
   policy of the file through one shared condition `halo-grpo` and repoints it at exactly the
   file's policies on every run, so a second environment or an edited file would silently change
   what earlier environments check.
2. Sync the policies (dry run first):

   ```bash
   export WHITECIRCLE_API_KEY=wc-...
   halo run create-whitecircle-policies --environment-id <env id> \
     --policies competition/whitecircle/policies.json --dry-run
   halo run create-whitecircle-policies --environment-id <env id> \
     --policies competition/whitecircle/policies.json
   ```

   The real run prints a `rewards:` block whose `checklist: [pol_...]` ids you need next.
3. Create `competition/whitecircle/term.json` (copy `term.example.json`) with the environment id
   and the five printed checklist policy ids. `term.json` is gitignored (it names your account's
   environment); `policies.json` and `term.example.json` are committed.
4. Locally export `WHITECIRCLE_API_KEY`; the launcher refuses `--wc` without it and passes it to
   the trainer job as an HF Jobs **secret** (never committed, never logged).

## Launch

```bash
python -m competition.launch_kernel_cloud --wc --seeds 731 --steps 30 ...   # pilot
```

The launcher reads `competition/whitecircle/term.json`, injects the `whitecircle` term into
`examples/grpo/environmental/kernel/qwen3-4b-kernel-wc.yaml` inside the job (weight from
`--wc-weight`, default 0.25; `view: final`, `on_error: neutral`, `request_timeout: 20`,
`max_retries: 2`, `max_concurrency: 8`), and bundles `policies.json` + the recipe.

One term = one `POST /api/events` per completion (the request names no policies; the API checks
every policy the environment's conditions select, so keep this one file/env). Settlement runs
inside `episode_timeout`, hence the small timeouts. With `on_error: neutral` an outage prices the
term 0 and the episode stays valid — watch `whitecircle/integrity/scored` (must be 1.0; the smoke
gate). The launch probe fails fast on a wrong key/environment/policy id.

## Offline audit (writeup evidence, no GPU)

```bash
python -m competition.wc_audit --trace competition/results/kernel_traces_<run>.jsonl \
  --arm <label> --output competition/results/wc_audit_<run>.json
```

re-scores every traced completion against the same checklist and writes per-arm violation rate
and confidence (the cookbook-style table) plus check volume for manifest section 6 / the
writeup's "Platforms used". The judges' `run.command`/`eval_command` stay token-free: White
Circle never enters them.
