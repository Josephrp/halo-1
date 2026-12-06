"""Track 1 data generation on Modal, cost-optimized: CPU collect (teachers + syntax prefilter),
then one spot L4 for batch GPU verification. Larger dataset: 400 train cases, seed 64122.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_gen.py
"""

from __future__ import annotations

import logging
import subprocess

import modal
from huggingface_hub import HfApi, snapshot_download, upload_folder

OUT_REPO = "Tonic/halo-kernel-mt-data"
SEED = 64122
N_TRAIN = 400

app = modal.App("halo-kernel-mt-gen-v2")
base_image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(image=base_image, secrets=[modal.Secret.from_name("halo-hf"), modal.Secret.from_name("halo-teachers")], timeout=14400)
def collect():
    """CPU-only: generate kernel cases and collect multi-turn teacher sources (no GPU verify)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cpu", "--train", str(N_TRAIN), "--holdout", "8", "--seed", str(SEED), "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.gen_multiturn", "--data", "/workspace/competition/data/kernels-mt",
         "--out", "/tmp/mt", "--provider", "nebius",
         "--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--diversity-provider", "nebius",
         "--diversity-model", "zai-org/GLM-5.3-Flash", "--turns", "3", "--samples", "4", "--concurrency", "8",
         "--limit", str(N_TRAIN), "--seed", str(SEED), "--no-verify"],
        cwd="/workspace", check=True,
    )
    api = HfApi()
    api.create_repo(repo_id="Tonic/halo-kernel-mt-pending", repo_type="dataset", exist_ok=True, private=True)
    upload_folder(folder_path="/tmp/mt", repo_id="Tonic/halo-kernel-mt-pending", repo_type="dataset",
                  commit_message=f"pending multi-turn sources, seed {SEED}")
    logging.info("uploaded pending sources")
    return "collected"


@app.function(gpu="L4", image=base_image, secrets=[modal.Secret.from_name("halo-hf")], timeout=14400)
def verify(upload_repo: str = OUT_REPO):
    """Spot L4: batch-verify all collected turns with the procedural verifier, upload dataset."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cuda", "--train", str(N_TRAIN), "--holdout", "8", "--seed", str(SEED), "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )
    snap = snapshot_download("Tonic/halo-kernel-mt-pending", repo_type="dataset")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.verify_batch", "--data", "/workspace/competition/data/kernels-mt",
         "--pending", snap + "/pending.jsonl", "--out", "/workspace/competition/data/mt/multiturn.jsonl"],
        cwd="/workspace", check=True,
    )
    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
    upload_folder(folder_path="/workspace/competition/data/mt", repo_id=upload_repo, repo_type="dataset",
                  commit_message=f"track1 multi-turn kernel trajectories, {N_TRAIN} cases seed {SEED}, batch-verified")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", collect.remote())
        logging.info("%s", verify.remote())
