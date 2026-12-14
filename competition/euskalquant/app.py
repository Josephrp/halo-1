"""EuskalQuant Gradio app: connect a GPU provider, then in one click train the F (bit-writer)
and materialize a configurable percentage of any supported base model into a full checkpoint,
published to a gated HF repo.

The Space is a CPU-only control plane: every GPU step runs on the user's own provider account
through providers.py. Run locally with:

    python -m competition.euskalquant.app [--host 127.0.0.1] [--port 7860] [--share]

Gradio is imported lazily inside build_demo/main so the planning modules import (and test)
without it. The cost estimate is live: every input's change event recomputes it from the
current selection.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from . import cost as cost_mod
from . import credentials as cred_mod
from . import pipeline as pipe_mod
from . import providers as prov_mod

log = logging.getLogger("euskalquant")

HEADER_HTML = """
<div class="eq-header">
  <div class="eq-title">EuskalQuant</div>
  <div class="eq-sub">One click: train the F writer on your GPU provider, let it materialize a configurable % of a
  supported base model, and publish the full model to your gated HF repo.</div>
</div>
"""

SECURITY_HTML = """
<div class="eq-warn"><b>Token safety.</b> Tokens you paste live only in this browser session and are
forwarded straight to the provider SDK / the remote job's environment. They are never written to disk,
logs, or this repository. Use fine-grained, spend-limited tokens. A public Space process can see session
memory &mdash; for production keys, self-host the Space (private Space or your own machine).</div>
"""

# The one-click recommended configuration (tab 2).
ONECLICK = {
    "target": "Qwen/Qwen3-4B-Instruct-2507",
    "train_f": True,
    "f_policy": pipe_mod.F_POLICY_MODELS[0],
    "f_name": "euskalquant-f",
    "f_epochs": 1.0,
    "f_rows": 5000,
    "pct": 25.0,
    "nshards": 2,
    "batch": 16,
    "w_adapter": pipe_mod.DEFAULT_W_ADAPTER,
    "gated": True,
    "provider": "hf-jobs",
    "gpu": "rtx-pro-6000",
    "budget": 10.0,
}


def _status_md(results: dict[str, str]) -> str:
    lines = ["| Provider | Status |", "|---|---|"]
    for name, text in results.items():
        lines.append(f"| {name} | {text} |")
    return "\n".join(lines)


def _resolve_repo(repo: str, hf_user: str) -> str:
    """'<you>' placeholders resolve to the validated HF username."""
    user = hf_user or "you"
    if repo.strip():
        return repo.replace("<you>", user)
    return f"{user}/euskalquant-out"


def _spec(train_f, f_rows, f_epochs, f_policy, pct, total_blocks, batch, model, nshards) -> cost_mod.TaskSpec:
    fam = pipe_mod.family_of_model(model)
    policy_fam = pipe_mod.family_of_model(f_policy)
    return cost_mod.TaskSpec(
        train_f=bool(train_f),
        f_rows=int(f_rows or 0),
        f_epochs=float(f_epochs or 1.0),
        f_policy_gb=policy_fam.gb_bf16 if policy_fam else None,
        pct=float(pct),
        total_blocks=int(total_blocks or 0),
        batch=int(batch or 16),
        target_gb=fam.gb_bf16 if fam else None,
        nshards=int(nshards or 1),
    )


def _est_md(est: cost_mod.Estimate, g: cost_mod.GpuOption) -> str:
    lines = ["| Step | GPU-hours | Note |", "|---|---|---|"]
    for s in est.steps:
        lines.append(f"| {s.label} | {s.gpu_hours:.3f} | {s.note} |")
    lines.append("")
    lines.append(f"- **GPU-hours** (what you pay): **{est.gpu_hours:.3f}** h on {g.provider}/{g.gpu}")
    lines.append(f"- **Wall-clock** at the selected shard count: **{est.wall_hours:.2f}** h")
    price = g.usd_per_hour
    lines.append(
        f"- **Price**: {'$' + format(price, '.2f') + '/hr (catalog)' if price is not None else 'unknown — enter the current list price'}"
    )
    lines.append(
        f"- **Estimated cost**: **{'$' + format(est.cost_usd, '.2f') if est.cost_usd is not None else 'unknown (price missing)'}**"
    )
    lines.append(
        f"- **Budget verdict**: {'🚫 BLOCKED — ' + est.blocked if est.blocked else '✅ within cap (or no cap)'}"
    )
    lines.append("")
    lines.append("**Warnings:**")
    lines += [f"- {w}" for w in est.warnings]
    return "\n".join(lines)


def _build_plan(
    base,
    pct,
    total_blocks,
    nshards,
    batch,
    f_adapter,
    train_f,
    f_policy,
    f_name,
    f_epochs,
    f_out,
    f_rows,
    w_adapter,
    ds,
    out_repo,
    gated,
    hf_user,
):
    plan = pipe_mod.plan_fullgen(
        base,
        pct=float(pct),
        total_blocks=int(total_blocks or 0),
        nshards=int(nshards or 1),
        batch=int(batch or 16),
        adapter_repo=f_adapter or pipe_mod.DEFAULT_F_ADAPTER,
        dataset_repo=ds,
        prefix="euskalquant",
        w_adapter=w_adapter,
        out_repo=_resolve_repo(out_repo, hf_user),
        gated=bool(gated),
    )
    if train_f:
        sft_repo = _resolve_repo(f_out, hf_user) if f_out.strip() else f"{hf_user or 'you'}/euskalquant-f-sft"
        sft_cmd = pipe_mod.plan_f_sft(policy=f_policy, name=f_name, out_repo=sft_repo, epochs=float(f_epochs))
        plan = pipe_mod.chain_f_sft(plan, sft_cmd, int(f_rows or 0), float(f_epochs))
    return plan


def _estimate_for(plan, spec, prov_, gpu_, price_, budget_):
    g = prov_mod.gpu_option(prov_, gpu_)
    est = cost_mod.estimate(
        spec,
        g,
        image_tag=prov_mod.DEFAULT_IMAGE,
        gated=plan.repo.private,
        price_override=price_ if price_ else None,
        budget_usd=budget_ if budget_ else None,
    )
    return g, est


def _run_stream(c, hf_user, state, prov_, gpu_, budget_):
    if not state:
        yield "Configure the run first — nothing ran."
        return
    plan, est = state["plan"], state["est"]
    try:
        cost_mod.budget_check(est.cost_usd, budget_ if budget_ else None)
        runner = prov_mod.make_runner(prov_, c, gpu=gpu_)
        yield from pipe_mod.execute_plan(plan, runner, c.as_env())
        yield f"\nDONE. Model published to https://huggingface.co/{plan.repo.repo_id} ({'gated' if plan.repo.private else 'public'})."
    except (ValueError, cost_mod.BudgetExceeded) as e:
        yield f"REFUSED: {e}"
    except Exception as e:
        log.exception("run failed")
        yield f"FAILED: {type(e).__name__}: {e}"


def build_demo():
    import gradio as gr

    with gr.Blocks(title="EuskalQuant") as demo:
        gr.HTML(HEADER_HTML)
        gr.HTML(SECURITY_HTML)
        creds = gr.State(cred_mod.Credentials())
        hf_user = gr.State("")

        # ---------------------------------------------------------------- connect
        with gr.Tab("1 · Connect"):
            gr.Markdown(
                "Paste the tokens for the accounts you want to spend. Each is validated with one cheap call; nothing is stored."
            )
            hf_tok = gr.Textbox(label="Hugging Face token (hf_..., needs repo write to publish)", type="password")
            modal_id = gr.Textbox(label="Modal token id (ak-...)", type="password")
            modal_sec = gr.Textbox(label="Modal token secret (as-...)", type="password")
            daytona_key = gr.Textbox(label="Daytona API key", type="password")
            or_key = gr.Textbox(label="OpenRouter API key (optional, token-API evals)", type="password")
            neb_key = gr.Textbox(label="Nebius Token Factory API key (optional)", type="password")
            validate_btn = gr.Button("Validate connections", variant="primary")
            status = gr.Markdown("_No tokens entered yet._")

            def _validate(hf, mid, msec, day, orr, neb):
                c = cred_mod.Credentials(hf, mid, msec, day, orr, neb)
                results: dict[str, str] = {}
                user = ""
                try:
                    info = cred_mod.validate_hf(c.hf_token)
                    user = info["user"]
                    results["huggingface"] = (
                        f"✅ @{info['user']} (role {info['token_role']}, write={info['write']}) — token {cred_mod.mask(c.hf_token)}"
                    )
                except ValueError as e:
                    results["huggingface"] = f"❌ {e}"
                try:
                    info = cred_mod.validate_modal(c.modal_token_id, c.modal_token_secret)
                    results["modal"] = f"✅ profile {info['profile']}"
                except ValueError as e:
                    results["modal"] = f"❌ {e}"
                try:
                    info = cred_mod.validate_daytona(c.daytona_api_key)
                    results["daytona"] = f"✅ {info['sandboxes']} sandboxes visible"
                except Exception as e:
                    results["daytona"] = f"❌ {e}"
                for name, key in (("openrouter", c.openrouter_api_key), ("nebius", c.nebius_api_key)):
                    if key.strip():
                        try:
                            info = cred_mod.validate_token_api(name, key)
                            results[name] = f"✅ {info['models']} models visible"
                        except ValueError as e:
                            results[name] = f"❌ {e}"
                log.info("validated providers: %s", c.present())
                return c, user, _status_md(results)

            validate_btn.click(
                _validate, [hf_tok, modal_id, modal_sec, daytona_key, or_key, neb_key], [creds, hf_user, status]
            )

        # ------------------------------------------------------------- shared bits
        def _gpus_for(p):
            return gr.update(choices=[g.gpu for g in cost_mod.GPU_CATALOG if g.provider == p])

        def _provider_gpu_row(default_provider, default_gpu):
            with gr.Row():
                provider = gr.Dropdown(label="GPU provider", choices=list(prov_mod.PROVIDERS), value=default_provider)
                gpu = gr.Dropdown(
                    label="GPU",
                    choices=[g.gpu for g in cost_mod.GPU_CATALOG if g.provider == default_provider],
                    value=default_gpu,
                )
                price_override = gr.Number(label="Override price $/hr (blank = catalog)", value=None)
                budget = gr.Number(
                    label="Max budget $ (0 = no cap; launch refused above estimate)", value=ONECLICK["budget"]
                )
            provider.change(_gpus_for, provider, gpu)
            return provider, gpu, price_override, budget

        # ------------------------------------------------------------- one-click
        with gr.Tab("2 · Run (one click)"):
            gr.Markdown(
                "**Recommended configuration** (edit the % and destination; everything else is pre-selected): "
                f"train the F writer (`{ONECLICK['f_policy']}`, {ONECLICK['f_epochs']} epoch, ~{ONECLICK['f_rows']} verified ws4 rows) → "
                f"emit payloads for **{ONECLICK['pct']:.0f}%** of `{ONECLICK['target']}` on {ONECLICK['nshards']} shards (batch {ONECLICK['batch']}) → "
                f"`matfull` merges the W adapter (`{ONECLICK['w_adapter']}`), checks perplexity vs base, and publishes the full model gated. "
                "The estimate below recomputes live as you change anything."
            )
            pct1 = gr.Slider(
                1, 100, value=ONECLICK["pct"], step=1, label="Materialization % of the target's weight blocks"
            )
            out1 = gr.Textbox(
                label="Output model repo ('<you>' = your HF namespace)", value="<you>/euskalquant-qwen3-4b"
            )
            provider1, gpu1, price1, budget1 = _provider_gpu_row(ONECLICK["provider"], ONECLICK["gpu"])
            est1 = gr.Markdown("_Estimate appears as you adjust._")
            run1 = gr.Button("▶ Train F + materialize + publish (one click)", variant="primary")
            logs1 = gr.Textbox(label="Job log", lines=18, max_lines=40, interactive=False)
            state1 = gr.State(None)

            inputs1 = [pct1, out1, provider1, gpu1, price1, budget1, hf_user]

            def _recalc1(pct_, out_, prov_, gpu_, price_, budget_, user_):
                try:
                    spec = _spec(
                        ONECLICK["train_f"],
                        ONECLICK["f_rows"],
                        ONECLICK["f_epochs"],
                        ONECLICK["f_policy"],
                        pct_,
                        0,
                        ONECLICK["batch"],
                        ONECLICK["target"],
                        ONECLICK["nshards"],
                    )
                    plan = _build_plan(
                        ONECLICK["target"],
                        pct_,
                        0,
                        ONECLICK["nshards"],
                        ONECLICK["batch"],
                        "",
                        ONECLICK["train_f"],
                        ONECLICK["f_policy"],
                        ONECLICK["f_name"],
                        ONECLICK["f_epochs"],
                        "",
                        ONECLICK["f_rows"],
                        ONECLICK["w_adapter"],
                        pipe_mod.DEFAULT_DATASET_REPO,
                        out_,
                        ONECLICK["gated"],
                        user_,
                    )
                    g, est = _estimate_for(plan, spec, prov_, gpu_, price_, budget_)
                    return _est_md(est, g), {"plan": plan, "est": est}
                except (ValueError, cost_mod.BudgetExceeded) as e:
                    return f"⚠️ {e}", None

            for comp in inputs1:
                comp.change(_recalc1, inputs1, [est1, state1])
            run1.click(_run_stream, [creds, hf_user, state1, provider1, gpu1, budget1], logs1)

        # ------------------------------------------------------------- custom
        with gr.Tab("3 · Custom run"):
            gr.Markdown(
                "Full control: family → model, %, shards, batch, whether to train the F first (the gen step then uses the fresh adapter), "
                "adapters, repos, provider/GPU, budget. The estimate recomputes on every change."
            )
            family = gr.Dropdown(
                label="Supported model family (Halo compatibility matrix; ✅ = verified by our pipeline)",
                choices=[f"{'✅ ' if f.verified else ''}{f.family}" for f in pipe_mod.SUPPORTED_FAMILIES],
                value=f"✅ {pipe_mod.SUPPORTED_FAMILIES[0].family}",
            )
            base = gr.Dropdown(
                label="Base model",
                choices=list(pipe_mod.SUPPORTED_FAMILIES[0].models),
                value=pipe_mod.SUPPORTED_FAMILIES[0].models[0],
                allow_custom_value=True,
            )
            family_note = gr.Markdown("")
            pct = gr.Slider(1, 100, value=25, step=1, label="Materialization %")
            total_blocks = gr.Number(label="Total blocks of the base (0 = unknown)", value=0, precision=0)
            nshards = gr.Slider(1, 8, value=2, step=1, label="Parallel GPU shards (wall-clock, not cost)")
            batch = gr.Number(label="Blocks per generation row", value=16, precision=0)
            train_f = gr.Checkbox(label="Train the F writer first in this run", value=True)
            with gr.Row():
                f_policy = gr.Dropdown(
                    label="F policy model",
                    choices=list(pipe_mod.F_POLICY_MODELS),
                    value=pipe_mod.F_POLICY_MODELS[0],
                    allow_custom_value=True,
                )
                f_name = gr.Textbox(label="F run name", value="euskalquant-f")
                f_epochs = gr.Number(label="F SFT epochs", value=1.0)
            f_out = gr.Textbox(label="F adapter output repo ('<you>' ok; blank = <you>/euskalquant-f-sft)", value="")
            f_rows = gr.Number(label="F SFT rows (estimate)", value=5000, precision=0)
            f_adapter = gr.Textbox(label="F adapter repo (when not training F)", value=pipe_mod.DEFAULT_F_ADAPTER)
            w_adapter = gr.Textbox(
                label="W kernel-writer adapter (merged on top; blank = none)", value=pipe_mod.DEFAULT_W_ADAPTER
            )
            dataset_repo = gr.Textbox(label="Dataset repo for emitted shards", value=pipe_mod.DEFAULT_DATASET_REPO)
            out_repo = gr.Textbox(label="Output model repo ('<you>' ok)", value="<you>/euskalquant-out")
            gated = gr.Checkbox(label="Publish gated (private)", value=True)
            provider, gpu, price_override, budget = _provider_gpu_row("hf-jobs", "rtx-pro-6000")
            est_md = gr.Markdown("_Estimate appears as you adjust._")
            run_btn = gr.Button("▶ Run", variant="primary")
            logs = gr.Textbox(label="Job log", lines=18, max_lines=40, interactive=False)
            plan_state = gr.State(None)

            def _family_models(fam_label):
                fam_name = fam_label.lstrip("✅ ").strip()
                f = next(f for f in pipe_mod.SUPPORTED_FAMILIES if f.family == fam_name)
                return gr.update(choices=list(f.models), value=f.models[0]), f.note

            family.change(_family_models, family, [base, family_note])

            inputs = [
                base,
                pct,
                total_blocks,
                nshards,
                batch,
                train_f,
                f_policy,
                f_name,
                f_epochs,
                f_out,
                f_rows,
                f_adapter,
                w_adapter,
                dataset_repo,
                out_repo,
                gated,
                provider,
                gpu,
                price_override,
                budget,
                hf_user,
            ]

            def _recalc(
                base_,
                pct_,
                total_,
                nshards_,
                batch_,
                train_f_,
                f_policy_,
                f_name_,
                f_epochs_,
                f_out_,
                f_rows_,
                f_adapter_,
                w_,
                ds_,
                out_,
                gated_,
                prov_,
                gpu_,
                price_,
                budget_,
                user_,
            ):
                try:
                    plan = _build_plan(
                        base_,
                        pct_,
                        total_,
                        nshards_,
                        batch_,
                        f_adapter_,
                        train_f_,
                        f_policy_,
                        f_name_,
                        f_epochs_,
                        f_out_,
                        f_rows_,
                        w_,
                        ds_,
                        out_,
                        gated_,
                        user_,
                    )
                    spec = _spec(train_f_, f_rows_, f_epochs_, f_policy_, pct_, total_, batch_, base_, nshards_)
                    g, est = _estimate_for(plan, spec, prov_, gpu_, price_, budget_)
                    return _est_md(est, g), {"plan": plan, "est": est}
                except (ValueError, cost_mod.BudgetExceeded) as e:
                    return f"⚠️ {e}", None

            for comp in inputs:
                comp.change(_recalc, inputs, [est_md, plan_state])
            run_btn.click(_run_stream, [creds, hf_user, plan_state, provider, gpu, budget], logs)

        # ------------------------------------------------------------- cost calculator
        with gr.Tab("4 · Cost calculator"):
            gr.Markdown(
                "Interactive: change any input and the estimate recomputes. Prices marked *enter live* are not verified by the repo — supply the current list price."
            )
            with gr.Row():
                c_provider = gr.Dropdown(label="Provider", choices=list(prov_mod.PROVIDERS), value="hf-jobs")
                c_gpu = gr.Dropdown(
                    label="GPU",
                    choices=[g.gpu for g in cost_mod.GPU_CATALOG if g.provider == "hf-jobs"],
                    value="rtx-pro-6000",
                )
                c_price = gr.Number(label="Price $/hr override (blank = catalog)", value=None)
                c_budget = gr.Number(label="Budget cap $", value=10.0)
            c_provider.change(_gpus_for, c_provider, c_gpu)
            with gr.Row():
                c_model = gr.Dropdown(
                    label="Target model (sets approx bf16 GB)",
                    choices=list(pipe_mod.SUPPORTED_MODELS),
                    value=pipe_mod.SUPPORTED_MODELS[0],
                    allow_custom_value=True,
                )
                c_gb = gr.Number(label="...or enter target GB directly (overrides model)", value=None)
                c_pct = gr.Slider(1, 100, value=25, step=1, label="Materialization %")
                c_blocks = gr.Number(label="Total blocks of the base", value=0, precision=0)
                c_batch = gr.Number(label="Gen batch", value=16, precision=0)
                c_shards = gr.Slider(1, 8, value=2, step=1, label="Shards (wall-clock)")
            with gr.Row():
                c_train = gr.Checkbox(label="Include F SFT", value=True)
                c_rows = gr.Number(label="F SFT rows", value=5000, precision=0)
                c_epochs = gr.Number(label="F epochs", value=1.0)
            with gr.Accordion("Hour assumptions (editable)", open=False):
                a_setup = gr.Number(
                    label="setup minutes (image pull + download)", value=cost_mod.DEFAULT_ASSUMPTIONS["setup_minutes"]
                )
                a_gen = gr.Number(
                    label="gen seconds per row (at 8GB)", value=cost_mod.DEFAULT_ASSUMPTIONS["gen_seconds_per_row"]
                )
                a_sft = gr.Number(
                    label="SFT seconds per step (at 8GB)", value=cost_mod.DEFAULT_ASSUMPTIONS["sft_seconds_per_step"]
                )
                a_mat = gr.Number(
                    label="materialize base minutes", value=cost_mod.DEFAULT_ASSUMPTIONS["materialize_minutes"]
                )
            c_est = gr.Markdown("_Estimate appears as you adjust._")
            rows = [
                [
                    g.provider,
                    g.gpu,
                    g.memory_gb,
                    (f"${g.usd_per_hour:.2f}" if g.usd_per_hour is not None else "enter live"),
                    g.image_arch or "any",
                    g.source,
                    g.note,
                ]
                for g in cost_mod.GPU_CATALOG
            ]
            gr.Dataframe(
                headers=["provider", "gpu", "GB", "$/hr", "halo image arch", "price source", "note"],
                value=rows,
                interactive=False,
            )
            gr.Markdown(
                "Refresh HF Jobs prices live with your token: `hf jobs hardware`. Modal/Daytona: the providers' pricing pages (list prices change)."
            )

            c_inputs = [
                c_provider,
                c_gpu,
                c_price,
                c_budget,
                c_model,
                c_gb,
                c_pct,
                c_blocks,
                c_batch,
                c_shards,
                c_train,
                c_rows,
                c_epochs,
                a_setup,
                a_gen,
                a_sft,
                a_mat,
            ]

            def _cost_calc(
                prov_,
                gpu_,
                price_,
                budget_,
                model_,
                gb_,
                pct_,
                blocks_,
                batch_,
                shards_,
                train_,
                rows_,
                ep_,
                a_setup_,
                a_gen_,
                a_sft_,
                a_mat_,
            ):
                try:
                    g = prov_mod.gpu_option(prov_, gpu_)
                    fam = pipe_mod.family_of_model(model_)
                    target_gb = float(gb_) if gb_ else (fam.gb_bf16 if fam else None)
                    spec = cost_mod.TaskSpec(
                        train_f=bool(train_),
                        f_rows=int(rows_ or 0),
                        f_epochs=float(ep_ or 1.0),
                        f_policy_gb=pipe_mod.family_of_model(pipe_mod.F_POLICY_MODELS[0]).gb_bf16,
                        pct=float(pct_),
                        total_blocks=int(blocks_ or 0),
                        batch=int(batch_ or 16),
                        target_gb=target_gb,
                        nshards=int(shards_ or 1),
                    )
                    assumptions = {
                        **cost_mod.DEFAULT_ASSUMPTIONS,
                        "setup_minutes": float(a_setup_),
                        "gen_seconds_per_row": float(a_gen_),
                        "sft_seconds_per_step": float(a_sft_),
                        "materialize_minutes": float(a_mat_),
                    }
                    est = cost_mod.estimate(
                        spec,
                        g,
                        image_tag=prov_mod.DEFAULT_IMAGE,
                        gated=True,
                        price_override=price_ if price_ else None,
                        budget_usd=budget_ if budget_ else None,
                        assumptions=assumptions,
                    )
                    return _est_md(est, g)
                except (ValueError, cost_mod.BudgetExceeded) as e:
                    return f"⚠️ {e}"

            for comp in c_inputs:
                comp.change(_cost_calc, c_inputs, c_est)

    return demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EuskalQuant demo app")
    # Same bind policy as scripts/inference's add_gradio_server_args: loopback by default,
    # because the UI holds live provider tokens. On HF Spaces the GRADIO_SERVER_NAME /
    # GRADIO_SERVER_PORT env vars win, so the Space binds 0.0.0.0 as required there.
    parser.add_argument(
        "--host",
        default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        help="bind host (default: $GRADIO_SERVER_NAME or loopback; the UI holds live tokens)",
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    demo = build_demo()
    # Gradio 6: css is a launch() parameter, not a Blocks constructor one.
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share, css=load_css())


def load_css() -> str:
    return (Path(__file__).parent / "static" / "style.css").read_text(encoding="utf-8")


if __name__ == "__main__":
    main()
