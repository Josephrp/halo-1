"""EuskalQuant credential handling: validated on entry, held in Gradio session state only.

No token is written to disk, to the logs or to the repository (the competition rules forbid
secrets in the repo, and the App copies pushed branches). Validators fail loud: a rejected
token is an error, never a silent skip.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from competition.api_providers import PROVIDERS


@dataclass
class Credentials:
    """One session's provider tokens; an empty string means "not connected"."""

    hf_token: str = ""
    modal_token_id: str = ""
    modal_token_secret: str = ""
    daytona_api_key: str = ""
    openrouter_api_key: str = ""
    nebius_api_key: str = ""

    def present(self) -> list[str]:
        names = []
        if self.hf_token.strip():
            names.append("huggingface")
        if self.modal_token_id.strip() and self.modal_token_secret.strip():
            names.append("modal")
        if self.daytona_api_key.strip():
            names.append("daytona")
        if self.openrouter_api_key.strip():
            names.append("openrouter")
        if self.nebius_api_key.strip():
            names.append("nebius")
        return names

    def as_env(self) -> dict[str, str]:
        """Env mapping for remote jobs; only the set keys, so no empty var overrides a job's own."""
        env: dict[str, str] = {}
        if self.hf_token.strip():
            env["HF_TOKEN"] = self.hf_token
        if self.modal_token_id.strip():
            env["MODAL_TOKEN_ID"] = self.modal_token_id
        if self.modal_token_secret.strip():
            env["MODAL_TOKEN_SECRET"] = self.modal_token_secret
        if self.daytona_api_key.strip():
            env["DAYTONA_API_KEY"] = self.daytona_api_key
        if self.openrouter_api_key.strip():
            env["OPENROUTER_API_KEY"] = self.openrouter_api_key
        if self.nebius_api_key.strip():
            env["NEBIUS_API_KEY"] = self.nebius_api_key
        return env


@contextmanager
def local_provider_env(creds: Credentials) -> Iterator[None]:
    """Put the SDK-read token vars into this process's env for the duration of a launch.

    The Space process is per-session and ephemeral; nothing here persists beyond the runner.
    """
    keys = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "DAYTONA_API_KEY")
    saved = {k: os.environ.get(k) for k in keys}
    for k, v in creds.as_env().items():
        if k in keys:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def mask(secret: str, keep: int = 4) -> str:
    """UI-safe rendering; never returns the token itself."""
    s = secret.strip()
    if not s:
        return "(not set)"
    if len(s) <= keep:
        return "****"
    return f"{s[:keep]}...****"


def validate_hf(token: str) -> dict:
    """whoami round-trip; also reports whether the token can write repos (needed for publishing)."""
    if not token.strip():
        raise ValueError("empty Hugging Face token")
    from huggingface_hub import HfApi

    try:
        info = HfApi().whoami(token=token)
    except Exception as e:
        raise ValueError(f"Hugging Face rejected the token: {e}") from e
    role = ((info.get("auth") or {}).get("accessToken") or {}).get("role", "")
    return {
        "user": info.get("name", "?"),
        "token_role": role or "?",
        "write": role in ("write", "admin", "fineGrained"),
    }


def validate_modal(token_id: str, token_secret: str, runner=None) -> dict:
    """Round-trip the token pair through `python -m modal profile`, the same check `modal setup` does."""
    if not (token_id.strip() and token_secret.strip()):
        raise ValueError("Modal needs both a token id and a token secret")
    env = {**os.environ, "MODAL_TOKEN_ID": token_id.strip(), "MODAL_TOKEN_SECRET": token_secret.strip()}
    run = runner or subprocess.run
    try:
        proc = run(["python", "-m", "modal", "profile"], capture_output=True, text=True, env=env, timeout=90)
    except FileNotFoundError as e:
        raise ValueError("the modal package is not installed in this environment") from e
    if proc.returncode != 0:
        raise ValueError(f"Modal rejected the token id/secret pair: {(proc.stderr or proc.stdout).strip()[:300]}")
    lines = (proc.stdout or "").strip().splitlines()
    return {"profile": lines[0] if lines else "(ok)"}


def validate_daytona(api_key: str, client_factory=None) -> dict:
    """List sandboxes once; a rejected key raises inside the SDK."""
    if not api_key.strip():
        raise ValueError("empty Daytona API key")
    if client_factory is None:
        from daytona import Daytona

        def client_factory(key: str):
            os.environ["DAYTONA_API_KEY"] = key
            return Daytona()

    d = client_factory(api_key.strip())
    sandboxes = d.v0.list()
    return {"sandboxes": len(sandboxes)}


def validate_token_api(provider: str, key: str, opener=None) -> dict:
    """GET {base}/models with the bearer key; a rejected key comes back 401."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    if not key.strip():
        raise ValueError(f"empty {provider} API key")
    req = urllib.request.Request(
        PROVIDERS[provider]["base_url"] + "/models",
        headers={"authorization": f"Bearer {key.strip()}"},
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode())
    except Exception as e:
        raise ValueError(f"{provider} rejected the key or is unreachable: {e}") from e
    models = payload.get("data", []) if isinstance(payload, dict) else payload
    return {"models": len(models) if isinstance(models, list) else "?"}
