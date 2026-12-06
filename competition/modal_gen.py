"""Track 1 data generation on Modal, resilient: CPU collect with periodic HF flush (survives
timeouts), parallel incremental spot-L4 verification that tails the pending dataset.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_gen.py::collect &   # background
  modal run competition/modal_gen.py::verify      # tails pending, verifies incrementally
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
from huggingface_hub import HfApi, snapshot_download, upload_folder

OUT_REPO = "Tonic/halo-kernel-mt-data"
PENDING_REPO = "Tonic/halo-kernel-mt-pending"
SEED = 64122
N_TRAIN = 400

app = modal.App("halo-kernel-mt-gen-v3")
base_image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(image=base_image, secrets=[modal.Secret.from_name("halo-hf"), modal.Secret.from_name("halo-teachers")], timeout=86400)
def collect(seed: int = SEED):
    """CPU-only, 24h timeout: generate 400 kernel cases (seed 64122) + collect multi-turn teacher
    sources with syntax prefilter; flush pending.jsonl to HF every 50 trajectories."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    HfApi().create_repo(repo_id=PENDING_REPO, repo_type="dataset", exist_ok=True, private=True)
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cpu", "--train", str(N_TRAIN), "--holdout", "8", "--seed", str(seed), "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.gen_multiturn", "--data", "/workspace/competition/data/kernels-mt",
         "--out", "/tmp/mt", "--provider", "nebius",
         "--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--diversity-provider", "nebius",
         "--diversity-model", "zai-org/GLM-5.3-Flash", "--turns", "3", "--samples", "4",
         "--limit", str(N_TRAIN), "--seed", str(seed), "--no-verify", "--concurrency", "8",
         "--flush-every", "50", "--flush-repo", PENDING_REPO,
         "--out-name", f"pending-{seed}.jsonl"],
        cwd="/workspace", check=True,
    )
    return f"collected seed={seed}"


@app.function(gpu="L4", image=base_image, secrets=[modal.Secret.from_name("halo-hf")], timeout=86400)
def verify(upload_repo: str = OUT_REPO):
    """L4: incrementally verify trajectories as they land in the pending repo; upload verified set."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cuda", "--train", str(N_TRAIN), "--holdout", "8", "--seed", str(SEED), "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )
    sys.path.insert(0, "/workspace")
    verifiers = importlib.import_module("competition.verifiers")
    sandbox_factory = importlib.import_module("halo.environments.sandbox.factory")
    sandbox = sandbox_factory.build_sandbox("local", memory_limit_mb=32768)
    verifier = verifiers.get("kernel_compile_run")
    api = HfApi()
    stable = [0]
    out_path = "/workspace/competition/data/mt/multiturn.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # resume across preemptions: load already-verified trajectories from the upload repo
    done_keys = set()
    try:
        prev = snapshot_download(upload_repo, repo_type="dataset")
        prev_file = Path(prev) / "multiturn.jsonl"
        if prev_file.exists():
            for line in prev_file.read_text(encoding="utf-8").splitlines():
                t = json.loads(line)
                done_keys.add((t["case"], t.get("seed")))
            Path(out_path).write_text(prev_file.read_text(encoding="utf-8"), encoding="utf-8")
            logging.info("resuming with %d already-verified trajectories", len(done_keys))
    except Exception:
        pass
    while True:
        try:
            snap = snapshot_download(PENDING_REPO, repo_type="dataset")
            _glob = importlib.import_module("glob")

            pending = []
            for f in sorted(_glob.glob(snap + "/pending*.jsonl")):
                pending.extend(Path(f).read_text(encoding="utf-8").splitlines())
            done = os.path.exists(snap + "/mt-done")
        except Exception:
            pending, done = [], False
        fresh = [l for l in pending
                 if (json.loads(l)["case"], json.loads(l).get("seed")) not in done_keys]
        if fresh:
            with open(out_path, "a", encoding="utf-8") as handle:
                for line in fresh:
                    traj = json.loads(line)
                    case_dir = "/workspace/competition/data/kernels-mt/" + traj["case"]
                    for turn in traj["turns"]:
                        vr = verifier({"source": turn["source"]}, {"sandbox": sandbox, "case_dir": case_dir})
                        turn["passed"] = vr.passed
                        turn["score"] = vr.score
                        turn["details"] = vr.details
                    traj["solved"] = bool(traj["turns"]) and traj["turns"][-1]["passed"]
                    handle.write(json.dumps(traj, sort_keys=True) + "\n")
                    done_keys.add((traj["case"], traj.get("seed")))
            handle.flush()
            logging.info("verified %d trajectories total", len(done_keys))
            api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
            upload_folder(folder_path=os.path.dirname(out_path), repo_id=upload_repo, repo_type="dataset",
                          commit_message=f"verified {len(done_keys)} trajectories")
        if done and not fresh:
            stable[0] += 1
            if stable[0] >= 10:  # mt-done present and no new trajectories for 10 polls
                logging.info("collect done and stable; final upload")
                break
        else:
            stable[0] = 0
        time.sleep(60)
    api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
    upload_folder(folder_path=os.path.dirname(out_path), repo_id=upload_repo, repo_type="dataset",
                  commit_message="final verified multi-turn dataset")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", collect.remote())
