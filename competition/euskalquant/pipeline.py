"""EuskalQuant run planning and orchestration.

The planning half is pure (command lines, repo specs, shard math) and CPU-tested; execution
delegates to a runner callable supplied by providers.py. Commands name competition entry
points by module, so they run unchanged inside the Halo image at /workspace.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .cost import DEFAULT_ASSUMPTIONS, StepHours, fixed_hours, gen_hours, sft_hours

# Mirrors competition.daytona_fullgen.CHUNK: values per weight block the F writer emits.
CHUNK = 256

# The demo targets, same list as competition/daytona_demo.py — the subset our F/fullgen
# pipeline is verified on (the ws4 writer data + the multimodel LoRA handling cover these).
TARGET_MODELS = (
    "Qwen/Qwen3-4B-Instruct-2507",
    "openai/gpt-oss-20b",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "google/gemma-4-26B-A4B-it",
)


@dataclass(frozen=True)
class ModelFamily:
    """A base-model family the dropdown offers.

    ``verified`` marks the families our F-writer / fullgen pipeline has actually run on;
    the rest are the families Halo's compatibility matrix supports (agent-docs/models/README.md)
    with repo IDs from examples/. ``params_b`` is approximate (from the release name) and only
    used for cost estimates; None means unknown.
    """

    family: str
    model_type: str
    models: tuple[str, ...]
    note: str
    verified: bool = False
    params_b: float | None = None

    @property
    def gb_bf16(self) -> float | None:
        return None if self.params_b is None else self.params_b * 2.0


SUPPORTED_FAMILIES: tuple[ModelFamily, ...] = (
    ModelFamily(
        "qwen3 (dense)",
        "qwen3",
        ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B"),
        "verified by our pipeline; ws4 F data covers Qwen3 blocks; full LoRA targets incl. MLP; maxlen 4096; bf16 LoRA fits 24GB",
        verified=True,
        params_b=4.0,
    ),
    ModelFamily(
        "qwen3.5 / qwen3.6",
        "qwen3_5_text / qwen3_5_moe",
        ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.6-35B-A3B"),
        "dense and MoE rows of the matrix; KV-head TP limit on 35B-A3B (tp <= 2); MoE needs EP",
        params_b=35.0,
    ),
    ModelFamily(
        "qwen3-next",
        "qwen3_next",
        ("Qwen/Qwen3-Next-80B-A3B-Instruct",),
        "MoE, EP only (no CP/TP); tiny-model verified in Halo; big checkpoint needs EP8",
        params_b=80.0,
    ),
    ModelFamily(
        "qwen3.8-flash-next",
        "qwen4_exp",
        ("Qwen/Qwen3.8-Flash-Next",),
        "experimental family; EP8 LoRA recipes exist; n-gram table stays in host memory",
    ),
    ModelFamily(
        "gpt-oss",
        "gpt_oss",
        ("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
        "verified by our pipeline; native MXFP4 weights: no bnb 4-bit, grouped-GEMM off; attention-only LoRA; bf16 >24GB so load 4-bit on a 24GB GPU; maxlen 2048",
        verified=True,
        params_b=20.0,
    ),
    ModelFamily(
        "ministral3 (dense)",
        "ministral3",
        ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "mistralai/Ministral-3-14B-Instruct-2512-BF16"),
        "verified by our pipeline; composite Pixtral tower: language-model-only LoRA regex, [/INST] template, liger off, 8-bit optim; maxlen 2048",
        verified=True,
        params_b=8.0,
    ),
    ModelFamily(
        "gemma-4",
        "gemma4",
        ("google/gemma-4-26B-A4B-it",),
        "verified by our pipeline; attn_implementation=eager (audio tower refuses sdpa); 26B-A4B MoE maxlen 512 on 24GB; dense E2B/E4B variants fit 24GB at 2048",
        verified=True,
        params_b=26.0,
    ),
    ModelFamily(
        "glm4 (moe-lite)",
        "glm4_moe_lite",
        ("zai-org/GLM-4.7-Flash",),
        "EP/ETP/CP yes; MLA expansion projections are the only TP-shardable part",
        params_b=30.0,
    ),
    ModelFamily(
        "laguna",
        "laguna",
        ("poolside/Laguna-S-2.1", "poolside/Laguna-XS-2.1"),
        "EP/ETP yes, CP no; tiny-model verified only in Halo",
    ),
    ModelFamily(
        "inkling / inkling2",
        "inkling_text / inkling2_text / inkling2_loop_text",
        ("thinkingmachines/Inkling-Small", "thinkingmachines/Inkling-2-Small", "thinkingmachines/Inkling-2-Mini"),
        "EP yes; inkling2 trains LoRA over frozen NVFP4/MXFP8 quantized experts at EP >= 2",
    ),
    ModelFamily(
        "bailing / ling",
        "bailing_moe",
        ("inclusionAI/Ling-mini-2.0",),
        "Ling 2.0 only (Ring-mini-linear-2.0 and Ling 3.0 refused); EP/ETP/CP yes",
    ),
    ModelFamily(
        "lfm2",
        "lfm2_moe",
        ("LiquidAI/LFM2.5-8B-A1B",),
        "EP/ETP yes, CP no, TP yes",
        params_b=8.0,
    ),
    ModelFamily(
        "mistral4 (moe)",
        "mistral4",
        ("mistralai/Mistral-Small-4-119B-2603",),
        "EP/ETP/CP/TP yes; EP+CP only tiny-model verified",
        params_b=119.0,
    ),
    ModelFamily(
        "muse-glimmer (dense)",
        "muse_glimmer",
        ("meta-models/Muse-Glimmer-30B",),
        "dense, CP/TP/PP yes",
        params_b=30.0,
    ),
    ModelFamily(
        "deepseek-v4",
        "deepseek_v4",
        ("deepseek-ai/DeepSeek-V4-Flash",),
        "EP/ETP yes, CP no; ETP tiny-model verified",
    ),
    ModelFamily(
        "nemotron-h",
        "nemotron_h",
        ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
        "text tower only for training (image data refused); EP8 recipes ran on 8x B300",
        params_b=120.0,
    ),
    ModelFamily(
        "zaya",
        "zaya",
        ("Zyphra/ZAYA1-8B",),
        "EP yes without gradient checkpointing",
        params_b=8.0,
    ),
    ModelFamily(
        "cohere2-moe (command a+)",
        "cohere2_moe",
        ("CohereLabs/command-a-plus-05-2026-bf16",),
        "EP/ETP/CP/TP yes; only EP8 ran on the full checkpoint, on Halo 1.0.0 or earlier",
    ),
    ModelFamily(
        "glm5-next",
        "glm5_next",
        ("zai-org/GLM-5.3-Flash",),
        "EP/ETP yes, CP no, PP yes (tiny); text tower only; hub id per examples/",
    ),
    ModelFamily(
        "step-3.7 flash",
        "step3p7",
        ("stepfun-ai/Step-3.7-Flash",),
        "EP/ETP/PP yes (tiny); text tower only",
    ),
    ModelFamily(
        "muse-spark",
        "muse_spark",
        ("unsloth/Muse-Spark-Open-816B-A42B",),
        "LoRA on text attention at EP8 on one 8x B300 node only; online RL/TP/CP/PP/ETP and full fine-tune are refused",
        params_b=816.0,
    ),
)

SUPPORTED_MODELS: tuple[str, ...] = tuple(m for f in SUPPORTED_FAMILIES for m in f.models)
FAMILY_OF = {m: f.family for f in SUPPORTED_FAMILIES for m in f.models}
MODEL_PARAMS_B = {m: f.params_b for f in SUPPORTED_FAMILIES for m in f.models}


def family_of_model(model: str) -> ModelFamily | None:
    """The family a base model belongs to (exact match, else a name heuristic, else None)."""
    for f in SUPPORTED_FAMILIES:
        if model in f.models:
            return f
    m = model.lower()
    for f in SUPPORTED_FAMILIES:
        key = f.family.split(" ")[0].split("/")[0]
        if key in m:
            return f
    return None


# Small policies the F (bit-writer) LoRA is trained on; the produced adapter is then applied to
# any supported target. Qwen3-4B is what Tonic/halo-ws-f-sft-v2 used.
F_POLICY_MODELS = (
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
)
# F SFT data, via competition/daytona_multimodel.py --task f.
F_SFT_DATA = "Tonic/halo-ws-data-ws4/train.jsonl"

DEFAULT_F_ADAPTER = "Tonic/halo-ws-f-sft-v2"  # bit-writer (weight-space) LoRA
DEFAULT_F_SUBFOLDER = "checkpoint-1012"
DEFAULT_W_ADAPTER = "Tonic/halo-kernel-w-sft-fast"  # kernel-writer LoRA
DEFAULT_W_SUBFOLDER = "checkpoint-596"
DEFAULT_DATASET_REPO = "Tonic/halo-ws-f-ab"  # where fullgen shards upload emitted payloads


@dataclass(frozen=True)
class RepoSpec:
    """The HF repo a plan publishes to; ``private=True`` is the gated option."""

    repo_id: str
    repo_type: str
    private: bool


@dataclass(frozen=True)
class PipelinePlan:
    steps: tuple[StepHours, ...]
    gen_commands: tuple[tuple[str, ...], ...]
    matfull_command: tuple[str, ...]
    repo: RepoSpec
    notes: tuple[str, ...] = ()
    pre_commands: tuple[tuple[str, ...], ...] = ()  # run before the gen shards, e.g. F SFT


def max_blocks_for_percent(total_blocks: int, pct: float) -> int:
    """The demo's "configurable %": how many of the model's blocks the F writer materializes."""
    if total_blocks < 0:
        raise ValueError("total_blocks must be >= 0")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct must be within [0, 100], got {pct}")
    return int(round(total_blocks * pct / 100.0))


def per_shard_cap(total_blocks: int, pct: float, nshards: int) -> int:
    """``--max-blocks`` per gen shard: fullgen partitions all blocks by index mod nshards, so the
    overall target divides across shards."""
    if nshards < 1:
        raise ValueError("nshards must be >= 1")
    return max(1, -(-max_blocks_for_percent(total_blocks, pct) // nshards))


def plan_fullgen(
    base: str,
    *,
    pct: float,
    total_blocks: int,
    nshards: int,
    batch: int,
    adapter_repo: str,
    dataset_repo: str,
    prefix: str,
    w_adapter: str,
    out_repo: str,
    gated: bool,
    prompt_mode: str = "stats",
    skip_embed: bool = True,
    max_new_tokens: int = 2048,
) -> PipelinePlan:
    """Plan a full materialization: sharded F-writer generation + matfull merge + publish."""
    if not base.strip():
        raise ValueError("base model is required")
    if not dataset_repo.strip():
        raise ValueError("dataset repo (fullgen upload target) is required")
    if not out_repo.strip():
        raise ValueError("output repo is required")
    if batch < 1:
        raise ValueError("batch must be >= 1")
    n_blocks = max_blocks_for_percent(total_blocks, pct)
    cap = per_shard_cap(total_blocks, pct, nshards)
    gen_commands = []
    for shard in range(nshards):
        cmd = [
            "python",
            "-m",
            "competition.daytona_fullgen",
            "gen",
            "--base",
            base,
            "--adapter-repo",
            adapter_repo,
            "--shard",
            str(shard),
            "--nshards",
            str(nshards),
            "--batch",
            str(batch),
            "--repo",
            dataset_repo,
            "--prefix",
            f"{prefix}_{shard}",
            "--max-blocks",
            str(cap),
            "--max-new-tokens",
            str(max_new_tokens),
            "--prompt-mode",
            prompt_mode,
        ]
        if skip_embed:
            cmd.append("--skip-embed")
        gen_commands.append(tuple(cmd))
    matfull = [
        "python",
        "-m",
        "competition.daytona_fullgen",
        "matfull",
        "--base",
        base,
        "--repo",
        dataset_repo,
        "--prefix",
        prefix,
        "--nshards",
        str(nshards),
        "--out",
        out_repo,
    ]
    if w_adapter.strip():
        matfull += ["--w-adapter", w_adapter]
    steps = (
        gen_hours(n_blocks, batch),
        fixed_hours(
            "materialize + ppl head-to-head",
            float(DEFAULT_ASSUMPTIONS["materialize_minutes"]),
            "load base, merge W, save, ppl vs base",
        ),
    )
    repo = RepoSpec(out_repo, "model", gated)
    notes = (
        f"pct={pct}% -> {n_blocks} of {total_blocks} blocks written by the F adapter; per-shard cap {cap} x {nshards} shards",
        f"publish to {out_repo} ({'gated' if gated else 'public'}) with competition.model_card card + fullgen_summary.json",
    )
    return PipelinePlan(steps, tuple(gen_commands), tuple(matfull), repo, notes)


def plan_f_sft(*, policy: str, name: str, out_repo: str, epochs: float = 1.0) -> tuple[str, ...]:
    """Train the F (bit-writer) LoRA on the verified ws4 payloads, via daytona_multimodel --task f.

    The W (kernel-writer) is reused as-is; only the F is trained.
    """
    if not policy.strip():
        raise ValueError("F policy model is required")
    if not out_repo.strip():
        raise ValueError("F adapter output repo is required")
    return (
        "python",
        "-m",
        "competition.daytona_multimodel",
        "--base",
        policy,
        "--name",
        name,
        "--task",
        "f",
        "--out",
        out_repo,
        "--epochs",
        str(epochs),
    )


def _set_flag(cmd: tuple[str, ...], flag: str, value: str) -> tuple[str, ...]:
    i = cmd.index(flag)
    return (*cmd[: i + 1], value, *cmd[i + 2 :])


def chain_f_sft(
    plan: PipelinePlan,
    sft_command: tuple[str, ...],
    sft_rows: int,
    epochs: float,
    sft_batch: int = 8,
) -> PipelinePlan:
    """Produce everything in one run: train the F, then emit blocks with the fresh adapter,
    then materialize. The gen shards are retargeted to the adapter the SFT step uploads."""
    out_repo = sft_command[sft_command.index("--out") + 1]
    gen = tuple(_set_flag(c, "--adapter-repo", out_repo) for c in plan.gen_commands)
    steps = (sft_hours(sft_rows, epochs, sft_batch),) + plan.steps
    notes = plan.notes + (f"step 0: train F -> {out_repo}, then generate with that adapter",)
    return PipelinePlan(steps, gen, plan.matfull_command, plan.repo, notes, pre_commands=(sft_command,))


def plan_wsft(*, data_repo: str, data_file: str, out_repo: str, tag: str) -> tuple[str, ...]:
    """Train the user's own W (kernel-writer) LoRA on verified trajectories, via daytona_jobs."""
    if not out_repo.strip():
        raise ValueError("output repo is required")
    return (
        "python",
        "-m",
        "competition.daytona_jobs",
        "wsft",
        "--data",
        data_repo,
        "--file",
        data_file,
        "--out",
        out_repo,
        "--tag",
        tag,
    )


def plan_kernel_grade(*, provider: str, api_model: str, dataset: str, num_examples: int = 8) -> tuple[str, ...]:
    """GPU-free kernel eval through a sponsor token provider (grading stays local/procedural)."""
    if provider not in ("openrouter", "nebius"):
        raise ValueError(f"provider must be openrouter or nebius, got {provider!r}")
    env_kwargs = json.dumps(
        {"cases_root": "competition/data/kernels", "sandbox_backend": "local", "grade_memory_mb": 32768}
    )
    return (
        "python",
        "-m",
        "competition.eval_kernel_api",
        "--provider",
        provider,
        "--api-model",
        api_model,
        "--dataset",
        dataset,
        "--split",
        "holdout",
        "--env_kwargs",
        env_kwargs,
        "--num_examples",
        str(num_examples),
    )


Runner = Callable[[str, dict[str, str]], Iterable[str]]


def execute_plan(plan: PipelinePlan, runner: Runner, env: dict[str, str]) -> Iterable[str]:
    """Run the plan's commands in order, streaming log lines; stop at the first failure.

    The runner owns provider cleanup (it deletes/cancels in a finally block), so a raise here
    never leaves a billable sandbox behind.
    """
    for cmd in (*plan.pre_commands, *plan.gen_commands, plan.matfull_command):
        line = shlex.join(cmd)
        yield f"$ {line}"
        yield from runner(line, env)


def plan_sft_hours(n_rows: int, epochs: float, batch: int) -> StepHours:
    return sft_hours(n_rows, epochs, batch)
