"""Track 2 F-model SFT on Modal L4: emit quantized payloads for real held-out weight blocks.

Freezes blocks from a real model (default Qwen/Qwen3-0.6B), builds SFT rows whose completion
is the reference quantizer's payload JSON (verified procedurally with ws_ab.valid_payload),
runs Halo SFT (LoRA) with periodic checkpoint upload to HF and trackio logging.

Run from the halo-private root:
  set -a; . ../scratchpad-ref/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
  modal run competition/modal_f_sft.py::train_f_sft
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import modal
from huggingface_hub import HfApi, upload_folder

OUT_REPO = "Tonic/halo-ws-f-sft"
TRACKIO_SPACE = "Tonic/halo-trackio"
DEFAULT_MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
]
CONFIG_GRID = [(b, bl, p) for b in (2, 3, 4) for bl in (32, 64, 128) for p in (True, False)]

app = modal.App("halo-ws-f-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("examples", "/workspace/examples")
    .add_local_dir("scripts", "/workspace/scripts")
)


def reference_payload(chunk: list[float], bits: int, block: int, pin: bool) -> dict:
    """Deterministic reference quantizer payload (wsgen.quantize_block_codes)."""
    import numpy as np

    from competition import wsgen

    qs, scales = wsgen.quantize_block_codes(np.asarray(chunk, dtype=np.float32), bits, block, pin)
    blocks = [{"scale": s, "q": q} for q, s in zip(qs, scales)]
    return {"config": {"bits": bits, "block": block, "pin": pin}, "blocks": blocks}


def build_rows(blocks: list[dict], configs: list[tuple[int, int, bool]]) -> list[dict]:
    """emit_prompt -> reference payload per (bits, block, pin) config, kept only if the payload
    matches the reference encoder (payload_decode semantics: decoded vs fake-quantized, rel <= 1e-3)."""
    import numpy as np

    from competition import wsgen
    from competition.ws_ab import emit_prompt, payload_rel_err

    rows = []
    for b, (bits, block, pin) in zip(blocks, configs):
        prompt = emit_prompt(b["chunk"], bits, block, pin)
        payload = reference_payload(b["chunk"], bits, block, pin)
        reference = np.asarray(wsgen.fake_quantize_block(np.asarray(b["chunk"], dtype=np.float32),
                                                         bits, block, pin)).reshape(-1).tolist()
        if payload_rel_err(payload, reference, bits) > 1e-3:
            continue
        rows.append({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(payload)},
        ], "model": b.get("model", "?"), "bits": bits, "block": block, "pin": pin})
    return rows


def _trainer_python() -> str:
    """Pick an interpreter with working torch+trl+trackio (sglang venv's triton builds fine;
    /usr/bin/python3 in the sglang base fails triton's gcc JIT)."""
    for cand in ("python", "/usr/bin/python3"):
        if subprocess.run([cand, "-c", "import torch, transformers"], capture_output=True).returncode == 0:
            subprocess.run([cand, "-m", "pip", "install", "--quiet", "trl==1.14.2", "trackio", "wandb", "clearml"],
                           capture_output=True)
            if subprocess.run([cand, "-c", "import trl, trackio, wandb, clearml"], capture_output=True).returncode == 0:
                return cand
    raise RuntimeError("no working trainer python found")


def _watch_checkpoints(out_dir: str, upload_repo: str, stop: threading.Event) -> None:
    api = HfApi()
    seen: set[str] = set()
    while not stop.is_set():
        try:
            for d in sorted(Path(out_dir).glob("checkpoint-*")):
                if d.name in seen or not any(d.iterdir()):
                    continue
                api.upload_folder(folder_path=str(d), path_in_repo=d.name, repo_id=upload_repo,
                                  repo_type="model", commit_message=f"checkpoint {d.name}")
                seen.add(d.name)
                logging.info("uploaded %s to %s", d.name, upload_repo)
        except Exception as e:
            logging.warning("checkpoint upload failed: %s", e)
        stop.wait(60)


@app.function(
    gpu="L4",
    image=image,
    secrets=[modal.Secret.from_name("halo-hf")],
    timeout=28800,
)
def train_f_sft(
    upload_repo: str = OUT_REPO,
    models: str = ",".join(DEFAULT_MODELS),
    blocks_per_model: int = 500,
    seed: int = 4242,
    epochs: float = 2.0,
    save_steps: int = 100,
    tag: str = "multi",
) -> str:
    import random

    import yaml

    sys.path.insert(0, "/workspace")
    from competition.ws_ab import freeze_blocks

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    all_blocks: list[dict] = []
    for m in models.split(","):
        m = m.strip()
        if not m:
            continue
        blocks = freeze_blocks(m, blocks_per_model, seed)
        for b in blocks:
            b["model"] = m
        all_blocks.extend(blocks)
        logging.info("froze %d blocks from %s", len(blocks), m)
    rng = random.Random(seed)
    configs = [rng.choice(CONFIG_GRID) for _ in all_blocks]
    rows = build_rows(all_blocks, configs)
    logging.info("verified payload rows: %d / %d across %d models", len(rows), len(all_blocks), len(models.split(",")))

    msg_path = Path(f"/tmp/f-sft-messages-{tag}.jsonl")
    with msg_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"messages": r["messages"]}) + "\n")

    recipe = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "dataset": [str(msg_path)],
        "conversation_field": "messages",
        "assistant_message_template": "<|im_start|>assistant\n",
        "use_peft": True, "lora_r": 16, "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "num_train_epochs": epochs,
        "gradient_accumulation_steps": 16,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 8,
        "bf16": True,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "max_length": 8192,
        "logging_steps": 5,
        "seed": seed,
        "data_seed": seed,
        "output_dir": f"/tmp/halo-ws-f-sft-{tag}",
        "report_to": ["trackio"],
        "trackio_space_id": TRACKIO_SPACE,
    }
    recipe_path = Path(f"/tmp/f-sft-{tag}.yaml")
    recipe_path.write_text(yaml.safe_dump(recipe))

    env = dict(os.environ, PYTHONPATH="/workspace", TRACKIO_SPACE_ID=TRACKIO_SPACE)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)

    # resume from the latest uploaded checkpoint if this is a relaunch
    from huggingface_hub import snapshot_download as _snap
    out_dir = Path(recipe["output_dir"])
    try:
        remote = [f.path.split("/")[0] for f in api.list_repo_tree(upload_repo, repo_type="model")
                  if f.path.startswith("checkpoint-")]
        if remote:
            latest = sorted(remote, key=lambda n: int(n.split("-")[1]))[-1]
            logging.info("resuming from %s/%s", upload_repo, latest)
            snap = _snap(upload_repo, repo_type="model", allow_patterns=f"{latest}/**")
            import shutil
            shutil.copytree(Path(snap) / latest, out_dir / latest, dirs_exist_ok=True)
            recipe["resume_from_checkpoint"] = str(out_dir / latest)
            recipe_path.write_text(yaml.safe_dump(recipe))
    except Exception as e:
        logging.warning("resume lookup failed: %s", e)

    stop = threading.Event()
    watcher = threading.Thread(target=_watch_checkpoints, args=(recipe["output_dir"], upload_repo, stop), daemon=True)
    watcher.start()

    trainer = _trainer_python()
    logging.info("trainer python: %s", trainer)
    subprocess.run([trainer, "scripts/training/sft.py", str(recipe_path)],
                   cwd="/workspace", check=True, env=env)
    stop.set()
    upload_folder(folder_path=recipe["output_dir"], repo_id=upload_repo, repo_type="model",
                  commit_message=f"F SFT on {len(rows)} verified payload rows ({models}, tag {tag})")
    logging.info("uploaded final to %s", upload_repo)
    return upload_repo
