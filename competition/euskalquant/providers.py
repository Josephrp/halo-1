"""EuskalQuant provider launchers: HF Jobs, Modal sandboxes, Daytona.

Thin, fail-loud wrappers around the SDKs the repo already uses (huggingface_hub.run_job in
launch_*_cloud.py, modal in modal_*.py, daytona in daytona_fleet.py). Each factory returns a
runner callable for pipeline.execute_plan: ``runner(command, env) -> iterable of log lines``,
and each runner cleans up its billable resource in a finally block.
"""

from __future__ import annotations

import shlex

from .cost import GPU_CATALOG, MODAL_IMAGE_ARCH, check_image_flavor, image_arch_of
from .credentials import Credentials, local_provider_env

HALO_IMAGES = {
    "hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}
DEFAULT_IMAGE = HALO_IMAGES["blackwell"]
PROVIDERS = ("hf-jobs", "modal", "daytona")


def gpu_option(provider: str, gpu: str):
    """Look up a GPU in the cost catalog; unknown pairs are an error, never a guess."""
    for g in GPU_CATALOG:
        if g.provider == provider and g.gpu == gpu:
            return g
    known = [(g.provider, g.gpu) for g in GPU_CATALOG]
    raise ValueError(f"unknown GPU {provider}/{gpu}; choose from {known}")


def hf_jobs_runner(
    flavor: str, token: str, *, image: str = DEFAULT_IMAGE, timeout_minutes: int = 240, env: dict | None = None
):
    """HF Jobs runner with the repo's arch pre-flight (hopper/blackwell cubins)."""
    check_image_flavor(image, flavor)
    if not token.strip():
        raise ValueError("HF Jobs needs your Hugging Face token (a write token with job.write)")
    from huggingface_hub import run_job

    def runner(command: str, extra_env: dict[str, str]):
        job = run_job(
            image=image,
            command=["bash", "-lc", command],
            flavor=flavor,
            timeout=f"{timeout_minutes}m",
            env={**(env or {}), **extra_env},
            token=token,
            name="euskalquant",
        )
        yield f"hf job {job.id} {job.url} flavor={flavor} (queue time is free; billed from start)"
        logs = getattr(job, "get_logs", None) or getattr(job, "logs", None)
        if logs is None:
            yield f"(this hub SDK exposes no log stream; watch {job.url})"
            return
        yield from (str(line).rstrip("\n") for line in logs())

    return runner


def modal_runner(
    gpu: str = "L4",
    *,
    image: str = DEFAULT_IMAGE,
    env: dict | None = None,
    timeout: int = 8 * 3600,
    workspace: str | None = None,
):
    """Modal Sandbox runner: per-second billing, terminated in a finally block so nothing idles."""
    arch = image_arch_of(image)
    if arch and gpu not in MODAL_IMAGE_ARCH.get(arch, set()):
        raise ValueError(
            f"image {image!r} is {arch}; Modal GPU {gpu!r} cannot run it (needs one of {sorted(MODAL_IMAGE_ARCH.get(arch, set()))})"
        )
    import modal

    img = modal.Image.from_registry(image)
    if workspace:
        img = img.add_local_dir(workspace, "/workspace")

    def runner(command: str, extra_env: dict[str, str]):
        sb = modal.Sandbox.create(
            "bash",
            "-lc",
            command,
            app_name="euskalquant",
            image=img,
            env={**(env or {}), **extra_env},
            timeout=timeout,
        )
        try:
            yield f"modal sandbox {sb.id} gpu={gpu}"
            stdout = getattr(sb, "stdout", None)
            if stdout is not None:
                for line in stdout:
                    yield str(line).rstrip("\n")
            rc = sb.wait()
            if rc:
                raise RuntimeError(f"modal command exited with code {rc} (sandbox {sb.id})")
        finally:
            sb.terminate()

    return runner


def daytona_runner(
    gpu_type: str = "RTX_4090",
    *,
    image: str = DEFAULT_IMAGE,
    env: dict | None = None,
    cpu: int = 8,
    memory: int = 32,
    disk: int = 100,
):
    """Daytona sandbox runner, mirroring competition/daytona_fleet.py's create/exec/delete."""
    from daytona import Daytona, GpuType, Resources
    from daytona.v0 import CreateSandboxFromImageParams

    try:
        gpu_enum = getattr(GpuType, gpu_type)
    except AttributeError as e:
        raise ValueError(f"unknown Daytona GPU type {gpu_type!r}") from e

    def runner(command: str, extra_env: dict[str, str]):
        d = Daytona()
        params = CreateSandboxFromImageParams(
            image=image,
            env={**(env or {}), **extra_env},
            resources=Resources(cpu=cpu, memory=memory, disk=disk, gpu=1, gpu_type=gpu_enum),
        )
        sb = d.v0.create(params, timeout=2400)  # the ~26.5GB image pull is slow
        try:
            yield f"daytona sandbox {sb.id[:8]} gpu={gpu_type}"
            resp = sb.process.exec(f"bash -lc {shlex.quote(command)}")
            out = getattr(resp, "output", None) or getattr(resp, "result", "") or ""
            yield from str(out).splitlines()
            code = getattr(resp, "exit_code", 0) or 0
            if code:
                raise RuntimeError(f"daytona command exited {code} (sandbox {sb.id[:8]})")
        finally:
            d.v0.delete(sb.id)

    return runner


def _with_local_env(runner, creds: Credentials):
    """The modal/daytona SDKs read their token from this process's env at call time, so the
    env stays set while the runner streams, not just while the factory runs."""

    def wrapped(command: str, env: dict[str, str]):
        with local_provider_env(creds):
            yield from runner(command, env)

    return wrapped


def make_runner(
    provider: str,
    creds: Credentials,
    *,
    gpu: str,
    image: str = DEFAULT_IMAGE,
    timeout_minutes: int = 240,
    workspace: str | None = None,
):
    """Dispatch to a provider runner; unknown providers raise before any SDK call."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {PROVIDERS}")
    gpu_option(provider, gpu)  # validates the pair against the catalog
    if provider == "hf-jobs":
        return hf_jobs_runner(gpu, creds.hf_token, image=image, timeout_minutes=timeout_minutes, env=creds.as_env())
    if provider == "modal":
        return _with_local_env(modal_runner(gpu, image=image, env=creds.as_env(), workspace=workspace), creds)
    if provider == "daytona":
        return _with_local_env(daytona_runner(gpu, image=image, env=creds.as_env()), creds)
    raise ValueError(f"unknown provider {provider!r}; choose from {PROVIDERS}")
