"""Non-coding head-to-head QA eval: serve a produced FULL model and its ancestor with
vLLM, score both on an MMLU subsample (0-shot, exact letter match), upload
h2h_<label>_qa.json to Tonic/halo-demo-v1.

Run inside a Daytona GPU sandbox (halo image) from /workspace:

  python -m competition.daytona_eval_qa --model Tonic/halo-ws-f-materialized-x \
      --base Qwen/Qwen3-4B-Instruct-2507 --label f-mat-x --n 300 --wait-minutes 60
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("eval-qa")

OUT_DATASET = "Tonic/halo-demo-v1"
LETTERS = "ABCDEFGH"


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file
    return HfApi(), upload_file, hf_hub_download


def wait_repo(api, repo: str, wait_minutes: int):
    deadline = time.time() + wait_minutes * 60
    while True:
        try:
            api.model_info(repo)
            log.info("model %s is up", repo)
            return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(f"{repo} never appeared")
        time.sleep(60)


def serve(model: str, port: int) -> subprocess.Popen:
    srv = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server", model,
         "--port", str(port), "--dtype", "bfloat16"],
        stdout=open(f"/tmp/vllm_{port}.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            log.info("vllm up for %s on port %d", model, port)
            return srv
        except Exception:
            time.sleep(5)
    raise RuntimeError(f"vllm did not come up for {model} (see /tmp/vllm_{port}.log)")


def chat(port: int, model: str, prompt: str, max_tokens: int = 8) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"].strip()


def load_mmlu(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all")
    rows = []
    for split in ("dev", "validation"):
        for r in ds[split]:
            rows.append(r)
    # deterministic subsample
    rows.sort(key=lambda r: (r["subject"], r["question"]))
    step = max(1, len(rows) // n)
    return rows[::step][:n]


def mmlu_prompt(r: dict) -> tuple[str, str]:
    choices = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
    prompt = (f"Question: {r['question']}\n{choices}\nAnswer:")
    return prompt, LETTERS[int(r["answer"])]


def eval_qa(model: str, port: int, rows: list[dict]) -> dict:
    correct = 0
    parsed = 0
    for i, r in enumerate(rows):
        prompt, gold = mmlu_prompt(r)
        out = chat(port, model, prompt)
        m = out.strip().upper()[:1]
        if m in LETTERS:
            parsed += 1
            if m == gold:
                correct += 1
        if (i + 1) % 50 == 0:
            log.info("%s: %d/%d acc=%.3f", model, i + 1, len(rows), correct / (i + 1))
    return {"model": model, "n": len(rows), "parsed": parsed,
            "correct": correct, "accuracy": correct / len(rows),
            "parse_rate": parsed / len(rows)}


def main(a) -> dict:
    api, upload_file, _ = _hf()
    wait_repo(api, a.model, a.wait_minutes)
    rows = load_mmlu(a.n)
    log.info("MMLU subsample: %d questions", len(rows))
    res = {"label": a.label, "eval": "mmlu-0shot-exactmatch", "n": len(rows)}
    srv = serve(a.model, 8000)
    try:
        res["produced"] = eval_qa(a.model, 8000, rows)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
    srv = serve(a.base, 8001)
    try:
        res["ancestor"] = eval_qa(a.base, 8001, rows)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
    res["delta_accuracy"] = res["produced"]["accuracy"] - res["ancestor"]["accuracy"]
    upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                path_in_repo=f"h2h_{a.label}_qa.json", repo_id=OUT_DATASET,
                repo_type="dataset",
                commit_message=f"h2h QA eval {a.label} vs ancestor (MMLU 0-shot)")
    log.info("uploaded h2h_%s_qa.json: produced acc=%.3f ancestor acc=%.3f",
             a.label, res["produced"]["accuracy"], res["ancestor"]["accuracy"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--wait-minutes", type=int, default=60)
    a = ap.parse_args()
    print(json.dumps(main(a), indent=1)[:2000])
