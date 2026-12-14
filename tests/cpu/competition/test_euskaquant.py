"""EuskaQuant demo: cost math, budget refusal, pct/shard planning, command shapes, credential
masking, provider validation, and that the app module imports without gradio/torch installed."""

import pytest

from competition.euskaquant import app, cost, credentials, pipeline, providers

# --- pipeline: the configurable % and shard math -------------------------------------


def test_max_blocks_for_percent():
    assert pipeline.max_blocks_for_percent(1000, 25) == 250
    assert pipeline.max_blocks_for_percent(1000, 100) == 1000
    assert pipeline.max_blocks_for_percent(1000, 0) == 0
    assert pipeline.max_blocks_for_percent(7, 50) == 4  # rounds, never floors below intent


def test_max_blocks_rejects_bad_input():
    with pytest.raises(ValueError):
        pipeline.max_blocks_for_percent(100, 101)
    with pytest.raises(ValueError):
        pipeline.max_blocks_for_percent(100, -1)
    with pytest.raises(ValueError):
        pipeline.max_blocks_for_percent(-5, 50)


def test_per_shard_cap_covers_the_target():
    total, pct, nshards = 1000, 30, 8
    cap = pipeline.per_shard_cap(total, pct, nshards)
    assert cap * nshards >= pipeline.max_blocks_for_percent(total, pct)
    assert cap == 38  # ceil(300 / 8)
    with pytest.raises(ValueError):
        pipeline.per_shard_cap(total, pct, 0)


def test_plan_fullgen_command_shapes_and_gated_repo():
    plan = pipeline.plan_fullgen(
        "Qwen/Qwen3-4B-Instruct-2507",
        pct=25,
        total_blocks=1000,
        nshards=2,
        batch=16,
        adapter_repo="Tonic/halo-ws-f-sft-v2",
        dataset_repo="Tonic/halo-ws-f-ab",
        prefix="euskaquant",
        w_adapter="Tonic/halo-kernel-w-sft-fast",
        out_repo="alice/euskaquant-out",
        gated=True,
    )
    assert len(plan.gen_commands) == 2
    for i, cmd in enumerate(plan.gen_commands):
        assert cmd[:4] == ("python", "-m", "competition.daytona_fullgen", "gen")
        assert cmd[cmd.index("--shard") + 1] == str(i)
        assert cmd[cmd.index("--nshards") + 1] == "2"
        assert cmd[cmd.index("--max-blocks") + 1] == "125"  # ceil(250/2)
        assert f"euskaquant_{i}" == cmd[cmd.index("--prefix") + 1]
        assert "--skip-embed" in cmd
    matfull = plan.matfull_command
    assert matfull[3] == "matfull"
    assert matfull[matfull.index("--w-adapter") + 1] == "Tonic/halo-kernel-w-sft-fast"
    assert matfull[matfull.index("--out") + 1] == "alice/euskaquant-out"
    assert plan.repo == pipeline.RepoSpec("alice/euskaquant-out", "model", True)
    assert plan.steps, "the plan carries cost steps"


def test_plan_fullgen_requires_fields():
    with pytest.raises(ValueError):
        pipeline.plan_fullgen(
            "",
            pct=10,
            total_blocks=10,
            nshards=1,
            batch=1,
            adapter_repo="a",
            dataset_repo="d",
            prefix="p",
            w_adapter="",
            out_repo="o",
            gated=False,
        )
    with pytest.raises(ValueError):
        pipeline.plan_fullgen(
            "m",
            pct=10,
            total_blocks=10,
            nshards=1,
            batch=0,
            adapter_repo="a",
            dataset_repo="d",
            prefix="p",
            w_adapter="",
            out_repo="o",
            gated=False,
        )


def test_plan_wsft_and_kernel_grade_commands():
    wsft = pipeline.plan_wsft(
        data_repo="Tonic/halo-kernel-traj-v2", data_file="sft.jsonl", out_repo="alice/w", tag="t1"
    )
    assert wsft[:4] == ("python", "-m", "competition.daytona_jobs", "wsft")
    assert wsft[wsft.index("--out") + 1] == "alice/w"
    kg = pipeline.plan_kernel_grade(provider="nebius", api_model="m", dataset="d.jsonl", num_examples=4)
    assert "competition.eval_kernel_api" in kg
    assert kg[kg.index("--provider") + 1] == "nebius"
    with pytest.raises(ValueError):
        pipeline.plan_kernel_grade(provider="bogus", api_model="m", dataset="d")


def test_execute_plan_streams_in_order_and_stops_on_failure():
    plan = pipeline.plan_fullgen(
        "m",
        pct=10,
        total_blocks=100,
        nshards=2,
        batch=8,
        adapter_repo="a",
        dataset_repo="d",
        prefix="p",
        w_adapter="",
        out_repo="o",
        gated=False,
    )
    seen = []

    def runner(cmd, env):
        seen.append(cmd)
        return [f"log:{cmd[:24]}"]

    out = list(pipeline.execute_plan(plan, runner, {"HF_TOKEN": "x"}))
    assert len(seen) == 3  # 2 gen shards + matfull
    assert out[0].startswith("$ ") and any(l.startswith("log:") for l in out)

    def bad_runner(cmd, env):
        raise RuntimeError("provider exploded")

    with pytest.raises(RuntimeError, match="provider exploded"):
        list(pipeline.execute_plan(plan, bad_runner, {}))


# --- cost ------------------------------------------------------------------------------


def test_cost_math_and_unknown_price():
    steps = [cost.gen_hours(100, 10), cost.fixed_hours("mat", 30)]
    # 10 rows x 20s = 200s; + 30min = 0.0556 + 0.5 h; + 15min setup
    assert cost.total_gpu_hours(steps) == pytest.approx((200 / 3600) + 0.5 + 0.25)
    assert cost.total_cost_usd(steps, 2.0) == pytest.approx(cost.total_gpu_hours(steps) * 2.0)
    assert cost.total_cost_usd(steps, None) is None


def test_budget_guard():
    cost.budget_check(5.0, 10.0)
    cost.budget_check(5.0, 0)  # no cap
    with pytest.raises(cost.BudgetExceeded):
        cost.budget_check(15.0, 10.0)
    with pytest.raises(cost.BudgetExceeded):
        cost.budget_check(None, 10.0)  # unknown price + cap = refuse, never guess


def test_arch_preflight_and_warnings():
    cost.check_image_flavor(providers.HALO_IMAGES["hopper"], "h200")
    with pytest.raises(ValueError, match="sm_90"):
        cost.check_image_flavor(providers.HALO_IMAGES["hopper"], "rtx-pro-6000")
    with pytest.raises(ValueError, match="sm_120"):
        cost.check_image_flavor(providers.HALO_IMAGES["blackwell"], "h200")
    g = cost.GPU_CATALOG[2]  # rtx-pro-6000
    # matching image: no arch warning, but gated + budget + competition-credit warnings show
    warns = cost.warnings_for(g, providers.DEFAULT_IMAGE, True, 5.0)
    assert not any("ARCH MISMATCH" in w for w in warns)
    assert any("Gated repo" in w for w in warns) and any("Budget cap" in w for w in warns)
    # mismatched image: the arch warning fires
    warns = cost.warnings_for(g, providers.HALO_IMAGES["hopper"], False, None)
    assert any("ARCH MISMATCH" in w for w in warns)
    modal_l4 = next(g for g in cost.GPU_CATALOG if g.provider == "modal" and g.gpu == "L4")
    warns = cost.warnings_for(modal_l4, providers.DEFAULT_IMAGE, False, None)
    assert any("No verified price" in w for w in warns)
    assert any("per second" in w for w in warns)


# --- credentials ------------------------------------------------------------------------


def test_mask_never_leaks():
    assert credentials.mask("") == "(not set)"
    assert credentials.mask("abc") == "****"
    secret = "hf_abcdef123456"
    m = credentials.mask(secret)
    assert secret not in m and m.endswith("****")


def test_credentials_env_only_set_keys():
    c = credentials.Credentials(hf_token="hf_x", openrouter_api_key="sk-or-y")
    assert c.as_env() == {"HF_TOKEN": "hf_x", "OPENROUTER_API_KEY": "sk-or-y"}
    assert c.present() == ["huggingface", "openrouter"]


def test_validate_rejects_empty_and_unknown():
    with pytest.raises(ValueError):
        credentials.validate_hf("  ")
    with pytest.raises(ValueError):
        credentials.validate_modal("only-id", "")
    with pytest.raises(ValueError):
        credentials.validate_daytona("")
    with pytest.raises(ValueError):
        credentials.validate_token_api("bogus", "k")


def test_validate_modal_with_fake_runner():
    class Proc:
        returncode = 0
        stdout = "default\n"
        stderr = ""

    info = credentials.validate_modal("ak-x", "as-y", runner=lambda *a, **k: Proc())
    assert info["profile"] == "default"

    class Bad:
        returncode = 1
        stdout = ""
        stderr = "unauthorized"

    with pytest.raises(ValueError, match="rejected"):
        credentials.validate_modal("ak-x", "as-y", runner=lambda *a, **k: Bad())


# --- providers --------------------------------------------------------------------------


def test_unknown_gpu_and_provider_raise():
    with pytest.raises(ValueError, match="unknown GPU"):
        providers.gpu_option("hf-jobs", "quantum-9000")
    with pytest.raises(ValueError, match="unknown provider"):
        providers.make_runner("bogus", credentials.Credentials(), gpu="l4x1")


def test_hf_jobs_runner_requires_token_and_arch():
    with pytest.raises(ValueError, match="token"):
        providers.hf_jobs_runner("rtx-pro-6000", "  ")
    with pytest.raises(ValueError, match="sm_90"):
        providers.hf_jobs_runner("l4x1", "hf_x", image=providers.HALO_IMAGES["hopper"])


# --- app --------------------------------------------------------------------------------


def test_app_module_imports_without_gradio():
    # The import at the top of this file already proves it; gradio is imported lazily inside
    # build_demo/main only.
    assert callable(app.build_demo)
    assert callable(app.main)
    assert app.build_parser().parse_args([]).port == 7860


def test_supported_families_cover_the_demo_targets():
    assert set(pipeline.TARGET_MODELS) <= set(pipeline.SUPPORTED_MODELS)
    # every verified demo target maps to a verified family
    verified = {f.family for f in pipeline.SUPPORTED_FAMILIES if f.verified}
    for m in pipeline.TARGET_MODELS:
        fam = pipeline.family_of_model(m)
        assert fam is not None and fam.verified
        assert fam.family in verified
    # the dropdown is comprehensive: all Halo matrix families present, with notes and models
    names = {f.family for f in pipeline.SUPPORTED_FAMILIES}
    assert len(names) >= 15
    assert all(f.models and f.note and f.model_type for f in pipeline.SUPPORTED_FAMILIES)
    assert pipeline.FAMILY_OF["openai/gpt-oss-20b"].startswith("gpt-oss")
    assert "Qwen/Qwen3-4B-Instruct-2507" in pipeline.F_POLICY_MODELS


def test_family_gb_and_lookup():
    fam = pipeline.family_of_model("Qwen/Qwen3-4B-Instruct-2507")
    assert fam.params_b == 4.0 and fam.gb_bf16 == 8.0
    assert pipeline.family_of_model("google/gemma-4-26B-A4B-it").family == "gemma-4"
    assert pipeline.family_of_model("some-org/custom-model") is None  # unknown -> None, UI falls back


def test_task_aware_estimate_scales_with_selection():
    small = cost.TaskSpec(
        train_f=True,
        f_rows=5000,
        f_epochs=1.0,
        f_policy_gb=8.0,
        pct=25,
        total_blocks=1000,
        batch=16,
        target_gb=8.0,
        nshards=2,
    )
    big = cost.TaskSpec(
        train_f=True,
        f_rows=5000,
        f_epochs=1.0,
        f_policy_gb=8.0,
        pct=100,
        total_blocks=1000,
        batch=16,
        target_gb=52.0,
        nshards=2,
    )
    e_small = cost.estimate(
        small,
        next(g for g in cost.GPU_CATALOG if g.gpu == "rtx-pro-6000"),
        image_tag=providers.DEFAULT_IMAGE,
        gated=True,
        budget_usd=10.0,
    )
    e_big = cost.estimate(
        big,
        next(g for g in cost.GPU_CATALOG if g.gpu == "rtx-pro-6000"),
        image_tag=providers.DEFAULT_IMAGE,
        gated=True,
        budget_usd=10.0,
    )
    assert e_big.gpu_hours > e_small.gpu_hours  # more blocks + bigger model cost more
    assert e_small.wall_hours == pytest.approx(e_small.gpu_hours / 2)  # 2 shards halve wall-clock
    assert e_small.cost_usd == pytest.approx(e_small.gpu_hours * 2.75)
    assert e_small.blocked is None
    tight = cost.estimate(
        big,
        next(g for g in cost.GPU_CATALOG if g.gpu == "rtx-pro-6000"),
        image_tag=providers.DEFAULT_IMAGE,
        gated=True,
        budget_usd=1.0,
    )
    assert tight.blocked and "BLOCKED" not in tight.blocked and "exceeds" in tight.blocked
    assert any("total_blocks" in w or "Gated" in w for w in e_small.warnings)


def test_plan_f_sft_command():
    cmd = pipeline.plan_f_sft(
        policy="Qwen/Qwen3-4B-Instruct-2507", name="euskaquant-f", out_repo="alice/f-sft", epochs=2.0
    )
    assert cmd[:4] == ("python", "-m", "competition.daytona_multimodel", "--base")
    assert cmd[cmd.index("--task") + 1] == "f"  # only the F is trained, never the W here
    assert cmd[cmd.index("--out") + 1] == "alice/f-sft"
    with pytest.raises(ValueError):
        pipeline.plan_f_sft(policy="m", name="n", out_repo="  ")


def test_chain_f_sft_produces_everything_in_order():
    plan = pipeline.plan_fullgen(
        "m",
        pct=10,
        total_blocks=100,
        nshards=2,
        batch=8,
        adapter_repo="Tonic/halo-ws-f-sft-v2",
        dataset_repo="d",
        prefix="p",
        w_adapter="w",
        out_repo="o",
        gated=True,
    )
    sft = pipeline.plan_f_sft(
        policy="Qwen/Qwen3-4B-Instruct-2507", name="euskaquant-f", out_repo="alice/f-sft", epochs=1.0
    )
    chained = pipeline.chain_f_sft(plan, sft, sft_rows=5000, epochs=1.0)
    assert chained.pre_commands == (sft,)
    # the gen shards now point at the freshly trained F adapter
    for cmd in chained.gen_commands:
        assert cmd[cmd.index("--adapter-repo") + 1] == "alice/f-sft"
    assert chained.steps[0].label.startswith("SFT 5000 rows")  # SFT cost is the first step
    seen = []

    def runner(cmd, env):
        seen.append(cmd)
        return ["ok"]

    list(pipeline.execute_plan(chained, runner, {}))
    assert len(seen) == 4  # F SFT + 2 gen shards + matfull
    assert "daytona_multimodel" in seen[0] and "matfull" in seen[-1]
