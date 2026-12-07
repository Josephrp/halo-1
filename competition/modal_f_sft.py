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

app = modal.App("halo-ws-f-sft")
image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")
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


def build_rows(blocks: list[dict], bits: int, block: int, pin: bool) -> list[dict]:
    """emit_prompt -> reference payload, kept only if it matches the reference encoder (payload_decode semantics)."""
    import numpy as np

    from competition import wsgen
    from competition.ws_ab import emit_prompt, payload_rel_err

    rows = []
    for b in blocks:
        prompt = emit_prompt(b["chunk"], bits, block, pin)
        payload = reference_payload(b["chunk"], bits, block, pin)
        reference = np.asarray(wsgen.fake_quantize_block(np.asarray(b["chunk"], dtype=np.float32),
                                                         bits, block, pin)).reshape(-1).tolist()
        if payload_rel_err(payload, reference, bits) > 1e-3:
            continue
        rows.append({"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(payload)},
        ]})
    return rows


def _watch_checkpoints(out_dir: str, upload_repo: str, stop: threading.Event) -> None:
    api = HfApi()
    seen: set[str] = set()
    while not stop.is_set():
        try:
            for d in sorted(Path(out_dir).glob("checkpoint-*")):
                if d.name in seen or not (d / "adapter_config.json").exists():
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
    timeout=21600,
)
def train_f_sft(
    upload_repo: str = OUT_REPO,
    model: str = "Qwen/Qwen3-0.6B",
    n_blocks: int = 2000,
    seed: int = 4242,
    bits: int = 4,
    block: int = 64,
    epochs: float = 3.0,
    save_steps: int = 100,
    tag: str = "p0.6b",
) -> str:
    import yaml

    sys.path.insert(0, "/workspace")
    from competition.ws_ab import freeze_blocks

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    blocks = freeze_blocks(model, n_blocks, seed)
    logging.info("froze %d blocks from %s (seed %d)", len(blocks), model, seed)
    rows = build_rows(blocks, bits, block, True)
    logging.info("verified payload rows: %d / %d", len(rows), len(blocks))

    msg_path = Path(f"/tmp/f-sft-messages-{tag}.jsonl")
    with msg_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    recipe = yaml.safe_load(Path("/workspace/examples/sft/kernel/qwen3-4b-kernel-sft.yaml").read_text())
    recipe["model_name_or_path"] = model
    recipe["dataset"] = [str(msg_path)]
    recipe["num_train_epochs"] = epochs
    recipe["per_device_train_batch_size"] = 4
    recipe["gradient_accumulation_steps"] = 4
    recipe["save_steps"] = save_steps
    recipe["output_dir"] = f"/tmp/halo-ws-f-sft-{tag}"
    recipe["report_to"] = ["trackio"]
    recipe_path = Path(f"/tmp/f-sft-{tag}.yaml")
    recipe_path.write_text(yaml.safe_dump(recipe))

    env = dict(os.environ, PYTHONPATH="/workspace", TRACKIO_SPACE_ID=TRACKIO_SPACE)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_checkpoints, args=(recipe["output_dir"], upload_repo, stop), daemon=True)
    watcher.start()

    subprocess.run(["/usr/bin/python3", "scripts/training/sft.py", str(recipe_path)],
                   cwd="/workspace", check=True, env=env)
    stop.set()
    upload_folder(folder_path=recipe["output_dir"], repo_id=upload_repo, repo_type="model",
                  commit_message=f"F SFT on {len(rows)} verified payload rows ({model}, tag {tag})")
    logging.info("uploaded final to %s", upload_repo)
    return upload_repo
