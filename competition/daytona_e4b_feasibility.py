"""Feasibility test: google/gemma-4-E4B under the Halo weight-space / kernel-writer stack.

Phases:
  A. enumerate_blocks(E4B) -> block census (dense vs mxfp4) — can fullgen cover the checkpoint?
  B. int4 (bits=4, block=64, pin=True) fake-quant rel-err on sample dense + mxfp4 blocks —
     quantization feasibility with the same grid matfull --bits 4 uses.
  C. short LoRA SFT smoke runs on E4B for task w (kernel writer) and task f (weight writer)
     on a 24GB GPU — do they fit and train?

Uploads e4b_feasibility.json to Tonic/halo-demo-v1.
"""
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("e4b-feas")

BASE = "google/gemma-4-E4B"


def phase_a() -> dict:
    from competition.daytona_fullgen import enumerate_blocks
    blocks = enumerate_blocks(BASE)
    lm = [b for b in blocks if "language_model" in b["name"]]
    dense = [b for b in blocks if b["kind"] == "dense"]
    mx = [b for b in blocks if b["kind"] == "mxfp4"]
    names = sorted({b["name"] for b in blocks})
    lm_names = sorted({b["name"] for b in lm})
    return {
        "n_blocks": len(blocks), "n_dense_blocks": len(dense), "n_mxfp4_blocks": len(mx),
        "n_matrices": len(names),
        "n_lm_blocks": len(lm), "n_lm_matrices": len(lm_names),
        "sample_matrices": names[:8],
        "sample_lm_matrices": [n for n in lm_names if "self_attn" in n or "mlp" in n][:6],
        "lm_shards_at_192": -(-len(lm) // 192) if lm else 0,
    }


def phase_b() -> dict:
    """int4 fake-quant rel err on real E4B blocks (same grid as matfull --bits 4)."""
    import numpy as np
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from competition.daytona_fullgen import enumerate_blocks, CHUNK
    from competition.wsgen import quantize_block_codes
    from competition.ws_ab import mxfp4_dequant

    snap = snapshot_download(BASE, token=os.environ.get("HF_TOKEN") or None)
    blocks = enumerate_blocks(BASE)
    dense = [b for b in blocks if b["kind"] == "dense" and "language_model" in b["name"]][:2]
    mx = [b for b in blocks if b["kind"] == "mxfp4" and "language_model" in b["name"]][:1]
    out = []
    for b in dense + mx:
        with safe_open(b["file"], framework="pt") as sf:
            t = sf.get_tensor(b["name"])
        if b["kind"] == "mxfp4":
            name_s = b["name"].replace("_blocks", "_scales")
            with safe_open(b["file"], framework="pt") as sf:
                sc = sf.get_tensor(name_s)
            w = mxfp4_dequant(t, sc).reshape(-1).numpy().astype(np.float32)
        else:
            w = t.reshape(-1).float().cpu().numpy()
        seg = w[b["off"]: b["off"] + CHUNK]
        qs, scales = quantize_block_codes(seg, bits=4, block=64, pin=True)
        q = np.asarray(qs, dtype=np.float32).reshape(-1)
        s = np.asarray(scales, dtype=np.float32)
        deq = (q * np.repeat(s, 64))[: len(seg)]
        rel = float(np.linalg.norm(deq - seg) / (np.linalg.norm(seg) or 1.0))
        out.append({"block_id": b["block_id"], "kind": b["kind"], "n": int(len(seg)),
                    "int4_rel_err": rel})
    return {"samples": out}


def _peak_mem_gb(stop: threading.Event, peak: list):
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.split():
                peak[0] = max(peak[0], int(line) / 1024.0)
        except Exception:
            pass
        time.sleep(3)


def phase_c(task: str, max_rows: int = 512, maxlen: int = 2048) -> dict:
    """Short LoRA SFT on E4B with the task's data — the same config daytona_multimodel builds."""
    from competition.daytona_multimodel import TASKS, to_messages, lora_targets
    from huggingface_hub import hf_hub_download

    data_repo, data_file = TASKS[task]
    src = Path(hf_hub_download(data_repo, data_file, repo_type="dataset"))
    msg_path = Path(f"/tmp/e4b_{task}.jsonl")
    # cap rows
    rows = [l for l in src.open(encoding="utf-8").read().splitlines() if l.strip()][:max_rows]
    raw_path = Path(f"/tmp/e4b_{task}_raw.jsonl")
    raw_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    n = to_messages(raw_path, msg_path)
    lt = lora_targets(BASE)
    lora_tgt = ("'" + lt + "'") if isinstance(lt, str) else json.dumps(lt)
    steps = max(1, n // 16)
    cfg = f"""model_name_or_path: {BASE}
attn_implementation: eager  # gemma-4 audio tower refuses sdpa
load_in_4bit: false
use_grouped_gemm: true
text_only_model: false
use_bnb_nested_quant: true
dataset:
- {msg_path}
conversation_field: messages
train_on_completions_only: false
use_peft: true
lora_r: 64
lora_alpha: 128
lora_target_modules: {lora_tgt}
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
num_train_epochs: 1
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 4
max_length: {maxlen}
optim: adamw_torch
packing: true
output_dir: /tmp/e4b_out_{task}
eval_strategy: "no"
save_strategy: "no"
logging_steps: 4
report_to: []
dataloader_num_workers: 2
max_steps: {steps}
"""
    cfg_path = Path(f"/tmp/e4b_{task}.yaml")
    cfg_path.write_text(cfg, encoding="utf-8")
    env = dict(os.environ)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/tmp/hf"})
    stop = threading.Event()
    peak = [0.0]
    th = threading.Thread(target=_peak_mem_gb, args=(stop, peak), daemon=True)
    th.start()
    t0 = time.time()
    r = subprocess.run(["python", "scripts/training/sft.py", str(cfg_path)],
                       cwd="/workspace", env=env, capture_output=True, text=True)
    stop.set(); th.join()
    txt = r.stdout + r.stderr
    losses = [l for l in txt.replace("\r", "\n").splitlines() if "loss" in l.lower()]
    tail = txt[-3000:]
    return {"task": task, "rows": n, "max_steps": steps, "rc": r.returncode,
            "wall_s": round(time.time() - t0, 1), "peak_mem_gb": round(peak[0], 2),
            "loss_lines": losses[-6:], "ok": r.returncode == 0,
            "tail": tail[-1200:] if r.returncode != 0 else ""}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    globals()["BASE"] = a.base

    res = {"base": BASE, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    log.info("phase A: block census")
    res["blocks"] = phase_a()
    log.info("phase B: int4 quant fidelity on sample blocks")
    res["int4"] = phase_b()
    if not a.skip_train:
        for task in ("w", "f"):
            log.info("phase C: %s LoRA smoke on %s", task, BASE)
            try:
                res[f"train_{task}"] = phase_c(task)
            except Exception as e:
                res[f"train_{task}"] = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(res, indent=1))

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                        path_in_repo="e4b_feasibility.json", repo_id="Tonic/halo-demo-v1",
                        repo_type="dataset", commit_message="e4b feasibility test")
        log.info("uploaded e4b_feasibility.json")
    except Exception as e:
        log.info("upload failed: %s", e)


if __name__ == "__main__":
    main()
