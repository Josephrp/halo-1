"""EuskalQuant cost model: a sourced GPU price table, per-step hour assumptions, and a budget
guard that refuses to launch above the user's cap.

Prices the repo does not know are ``None`` and the calculator asks for the current list price
instead of inventing one. The known HF Jobs flavors come from the repo's own launchers; Modal,
Daytona and the h200 price are refreshed live (``hf jobs hardware`` with the user's token, the
providers' pricing pages).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GpuOption:
    """One rentable GPU. ``usd_per_hour=None`` means the repo holds no verified price."""

    provider: str
    gpu: str
    memory_gb: int
    usd_per_hour: float | None
    image_arch: str | None  # halo image arch this GPU can run: "hopper" | "blackwell" | None (any)
    source: str
    note: str = ""


GPU_CATALOG: tuple[GpuOption, ...] = (
    GpuOption("hf-jobs", "l4x1", 24, 0.80, None, "competition/launch_kernel_cloud.py", "rollout server / smoke runs"),
    GpuOption(
        "hf-jobs", "l40sx1", 48, 1.80, None, "competition/launch_kernel_cloud.py", "cost optimum for 4B bf16 LoRA"
    ),
    GpuOption(
        "hf-jobs",
        "rtx-pro-6000",
        96,
        2.75,
        "blackwell",
        "launch_kernel_cloud.py + competition/COST_AND_PROVIDERS.md",
        "the flavor that runs the blackwell (sm_120) image; cheapest per COST_AND_PROVIDERS.md",
    ),
    GpuOption(
        "hf-jobs",
        "h200",
        141,
        None,
        "hopper",
        "human-docs/huggingface-jobs.md; live price via `hf jobs hardware`",
        "the flavor family that runs the hopper (sm_90) image",
    ),
    GpuOption(
        "modal",
        "L4",
        24,
        None,
        None,
        "modal.com/pricing (list price changes; enter current)",
        "per-second billing, scales to zero",
    ),
    GpuOption("modal", "H100", 80, None, "hopper", "modal.com/pricing", "halo hopper image"),
    GpuOption("modal", "H200", 141, None, "hopper", "modal.com/pricing", "halo hopper image"),
    GpuOption(
        "modal", "B200", 180, None, "blackwell", "modal.com/pricing", "halo blackwell image; up to 8x multi-node RDMA"
    ),
    GpuOption(
        "daytona", "RTX_4090", 24, None, None, "Daytona pricing page", "what competition/daytona_fleet.py runs today"
    ),
    GpuOption("daytona", "RTX_5090", 32, None, None, "Daytona pricing page", ""),
    GpuOption("daytona", "L40S", 48, None, None, "Daytona pricing page", ""),
)

# Which HF Jobs flavors can run which halo image arch (sm_90 vs sm_120 cubins), mirroring the
# arch pre-flight in competition/launch_kernel_cloud.py.
IMAGE_ARCH_FLAVORS = {
    "hopper": {"h200", "h200x2", "h200x4", "h200x8"},
    "blackwell": {"rtx-pro-6000", "rtx-pro-6000x2", "rtx-pro-6000x4", "rtx-pro-6000x8"},
}

# Modal GPU names per halo image arch (human-docs/modal.md's table).
MODAL_IMAGE_ARCH = {
    "hopper": {"H100", "H200", "H100:8", "H200:8"},
    "blackwell": {"B200", "B200:8"},
}

DEFAULT_ASSUMPTIONS = {
    "setup_minutes": 15.0,  # image pull + base-model download, billed while it runs
    "gen_seconds_per_row": 20.0,  # one F-writer row (a 256-value block -> quantized payload) on a 24GB GPU
    "sft_seconds_per_step": 2.0,  # one LoRA step at the given batch size
    "materialize_minutes": 45.0,  # load base + merge + save + ppl head-to-head vs base
    "kernel_eval_minutes": 10.0,  # serve + grade a handful of holdout kernel cases
}


@dataclass(frozen=True)
class StepHours:
    label: str
    gpu_hours: float
    note: str = ""


class BudgetExceeded(ValueError):
    """The estimate is above the user's cap (or the price is unknown); the UI refuses to launch."""


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def gen_hours(n_blocks: int, batch: int, assumptions: dict = DEFAULT_ASSUMPTIONS) -> StepHours:
    """F-writer generation over ``n_blocks`` blocks, ``batch`` blocks per row."""
    rows = ceil_div(max(0, n_blocks), max(1, batch))
    hours = rows * float(assumptions["gen_seconds_per_row"]) / 3600.0
    return StepHours(
        f"generate {n_blocks} weight blocks (batch {batch})",
        hours,
        f"{rows} rows x {assumptions['gen_seconds_per_row']}s",
    )


def sft_hours(n_rows: int, epochs: float, batch: int, assumptions: dict = DEFAULT_ASSUMPTIONS) -> StepHours:
    steps = ceil_div(max(0, n_rows), max(1, batch)) * float(epochs)
    hours = steps * float(assumptions["sft_seconds_per_step"]) / 3600.0
    return StepHours(
        f"SFT {n_rows} rows x {epochs} epochs (batch {batch})",
        hours,
        f"{int(steps)} steps x {assumptions['sft_seconds_per_step']}s",
    )


def fixed_hours(label: str, minutes: float, note: str = "") -> StepHours:
    return StepHours(label, minutes / 60.0, note)


def total_gpu_hours(steps: list[StepHours], assumptions: dict = DEFAULT_ASSUMPTIONS) -> float:
    """Step hours plus the billed setup (image pull + model download)."""
    return sum(s.gpu_hours for s in steps) + float(assumptions["setup_minutes"]) / 60.0


def total_cost_usd(
    steps: list[StepHours], usd_per_hour: float | None, assumptions: dict = DEFAULT_ASSUMPTIONS
) -> float | None:
    """``None`` when the price is unknown: the caller asks the user, never guesses."""
    if usd_per_hour is None:
        return None
    return total_gpu_hours(steps, assumptions) * usd_per_hour


def budget_check(cost_usd: float | None, max_budget_usd: float | None) -> None:
    """Refuse to launch above the cap. An unknown price with a cap set is also a refusal."""
    if max_budget_usd is None or max_budget_usd <= 0:
        return
    if cost_usd is None:
        raise BudgetExceeded(
            "no verified price for this GPU and a budget cap is set; enter the current list price or clear the cap"
        )
    if cost_usd > max_budget_usd:
        raise BudgetExceeded(f"estimate ${cost_usd:.2f} exceeds your cap ${max_budget_usd:.2f}; refusing to launch")


def image_arch_of(image_tag: str) -> str | None:
    if ":hopper-" in image_tag:
        return "hopper"
    if ":blackwell-" in image_tag:
        return "blackwell"
    return None


def check_image_flavor(image_tag: str, flavor: str) -> None:
    """Mirror of launch_kernel_cloud's arch pre-flight: hopper images ship sm_90 cubins only,
    blackwell images sm_120 only."""
    arch = image_arch_of(image_tag)
    if arch and flavor not in IMAGE_ARCH_FLAVORS[arch]:
        sm = {"hopper": "sm_90", "blackwell": "sm_120"}[arch]
        raise ValueError(
            f"image {image_tag!r} ships {arch} ({sm}) cubins only; HF Jobs flavor {flavor!r} cannot run it "
            f"(needs one of {sorted(IMAGE_ARCH_FLAVORS[arch])})"
        )


@dataclass(frozen=True)
class TaskSpec:
    """The user's current selection, distilled to what the estimate needs.

    ``target_gb`` / ``policy_gb`` are the base model's approximate bf16 size (from the family's
    param count) or None when unknown — estimates then use the assumption defaults and say so.
    """

    train_f: bool = False
    f_rows: int = 0
    f_epochs: float = 1.0
    f_policy_gb: float | None = None
    pct: float = 25.0
    total_blocks: int = 0
    batch: int = 16
    target_gb: float | None = None
    nshards: int = 1


@dataclass(frozen=True)
class Estimate:
    steps: tuple[StepHours, ...]
    gpu_hours: float
    wall_hours: float
    cost_usd: float | None
    warnings: tuple[str, ...]
    blocked: str | None  # set when the budget guard refuses the launch


def task_steps(spec: TaskSpec, assumptions: dict = DEFAULT_ASSUMPTIONS) -> list[StepHours]:
    """Per-step GPU-hours for the selected task, scaled by model size where known.

    - F SFT: rows x epochs / batch steps, seconds-per-step scaled by the policy size.
    - block emission: ceil(blocks/batch) rows, seconds-per-row scaled by the target size
      (the F adapter runs on top of the target base in fullgen gen).
    - materialize: load + merge + save + ppl scales with the target size.
    """
    steps: list[StepHours] = []
    gb = spec.target_gb
    policy = spec.f_policy_gb
    if spec.train_f and spec.f_rows > 0:
        sec_per_step = float(assumptions["sft_seconds_per_step"]) * (max(1.0, (policy or 8.0) / 8.0))
        n_steps = ceil_div(max(0, spec.f_rows), max(1, spec.batch)) * float(spec.f_epochs)
        steps.append(
            StepHours(
                f"train F ({spec.f_rows} rows x {spec.f_epochs} ep)",
                n_steps * sec_per_step / 3600.0,
                f"policy ~{policy:.0f}GB bf16" if policy else "policy size unknown",
            )
        )
    n_blocks = int(round(spec.total_blocks * spec.pct / 100.0))
    sec_per_row = float(assumptions["gen_seconds_per_row"]) * (max(1.0, (gb or 8.0) / 8.0))
    steps.append(gen_hours(n_blocks, max(1, spec.batch), {**assumptions, "gen_seconds_per_row": sec_per_row}))
    mat_min = float(assumptions["materialize_minutes"]) + (gb or 0.0) * 1.5
    steps.append(
        fixed_hours(
            "materialize + ppl vs base", mat_min, f"target ~{gb:.0f}GB bf16" if gb else "size unknown, flat estimate"
        )
    )
    return steps


def estimate(
    spec: TaskSpec,
    gpu: GpuOption,
    *,
    image_tag: str,
    gated: bool,
    price_override: float | None = None,
    budget_usd: float | None = None,
    assumptions: dict = DEFAULT_ASSUMPTIONS,
) -> Estimate:
    """The full interactive estimate for the current selection: steps, GPU-hours, wall-clock
    hours (shards run on separate GPUs in parallel), cost, warnings, and the budget verdict."""
    price = price_override if price_override is not None else gpu.usd_per_hour
    steps = task_steps(spec, assumptions)
    setup_h = (float(assumptions["setup_minutes"]) + (spec.target_gb or 0.0) * 1.0) / 60.0
    gpu_hours = sum(s.gpu_hours for s in steps) + setup_h
    wall_hours = gpu_hours / max(1, spec.nshards)
    cost = None if price is None else gpu_hours * price
    blocked = None
    try:
        budget_check(cost, budget_usd)
    except BudgetExceeded as e:
        blocked = str(e)
    warns = list(warnings_for(gpu, image_tag, gated, budget_usd))
    if spec.total_blocks == 0:
        warns.append(
            "total_blocks unknown: block count assumed 0 — enter it (from an enumerate_blocks run) for a real emission estimate"
        )
    return Estimate(tuple(steps), gpu_hours, wall_hours, cost, tuple(warns), blocked)


def warnings_for(gpu: GpuOption, image_tag: str, gated: bool, budget_usd: float | None) -> list[str]:
    """The price/footgun warnings the UI shows next to every estimate."""
    warns: list[str] = []
    arch = image_arch_of(image_tag)
    if gpu.provider == "hf-jobs" and arch:
        try:
            check_image_flavor(image_tag, gpu.gpu)
        except ValueError as e:
            warns.append(f"ARCH MISMATCH: {e}")
    if gpu.provider == "modal" and arch and gpu.gpu not in MODAL_IMAGE_ARCH.get(arch, set()):
        warns.append(
            f"ARCH MISMATCH: image {image_tag!r} is {arch}, but Modal GPU {gpu.gpu!r} is not in {sorted(MODAL_IMAGE_ARCH.get(arch, set()))}"
        )
    if gpu.usd_per_hour is None:
        warns.append(
            f"No verified price for {gpu.provider}/{gpu.gpu}: enter the current list price ({gpu.source}); the estimate uses it once given."
        )
    if gpu.provider == "hf-jobs":
        warns += [
            "HF Jobs bills while the job runs, including the ~26.5 GB image pull; queue time is free.",
            "Needs a Pro/Team/Enterprise plan and a token with job.write; the container disk is wiped at exit, so push artifacts to the Hub or a bucket.",
            "The launcher cancels the job when the command exits, so nothing idles on your card.",
        ]
    if gpu.provider == "modal":
        warns += [
            "Modal bills per second and scales to zero; new accounts get about $30/month of credit.",
            "Keep the token in a Modal secret or the session env, never in the image or the repo.",
        ]
    if gpu.provider == "daytona":
        warns.append(
            "Daytona sandboxes bill until deleted; the runner deletes the sandbox in a finally block — still check the dashboard after a run."
        )
    if gated:
        warns.append(
            "Gated repo: downloads need your approval, and the competition judges cannot read private repos — final submission artifacts must end up public."
        )
    if budget_usd:
        warns.append(f"Budget cap ${budget_usd:.2f}: the launcher refuses to start above the estimate.")
    warns.append("Competition partner credits are usable solely for competition work; no resale, no extra accounts.")
    return warns
