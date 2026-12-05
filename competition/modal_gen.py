"""Track 1 data generation on Modal L4: kernel cases (seed 64122) + multi-turn teacher trajectories.

Teachers: Nebius Token Factory (primary) + OpenRouter (diversity), keys via the `halo-teachers` secret.
Every turn is verified by the procedural kernel_compile_run verifier. Uploads to Tonic/halo-kernel-mt-data.
No training here.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal secret create halo-teachers NEBIUS_API_KEY=... OPENROUTER_API_KEY=...   # once
  modal run competition/modal_gen.py
"""

from __future__ import annotations

import logging
import subprocess

import modal
from huggingface_hub import HfApi, upload_folder

OUT_REPO = "Tonic/halo-kernel-mt-data"
SEED = 64122

app = modal.App("halo-kernel-mt-gen")
image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("examples", "/workspace/examples")
)


@app.function(gpu="L4", image=image, secrets=[modal.Secret.from_name("halo-hf"), modal.Secret.from_name("halo-teachers")], timeout=21600)
def generate(upload_repo: str = OUT_REPO):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cuda", "--train", "120", "--holdout", "8", "--seed", str(SEED), "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.gen_multiturn", "--data", "/workspace/competition/data/kernels-mt",
         "--out", "/workspace/competition/data/mt", "--provider", "nebius",
         "--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--diversity-provider", "openrouter",
         "--diversity-model", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "--turns", "3", "--samples", "4",
         "--limit", "120", "--seed", str(SEED)],
        cwd="/workspace", check=True,
    )

    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
    upload_folder(folder_path="/workspace/competition/data/mt", repo_id=upload_repo, repo_type="dataset",
                  commit_message=f"track1 multi-turn kernel trajectories, seed {SEED}, verified per turn")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", generate.remote())
