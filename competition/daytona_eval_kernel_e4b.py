"""Evaluate a kernel-writer model on the E4B-shaped holdout (Tonic/halo-kernel-probs-e4b).

Serves the model with vLLM, grades generated kernels with the sandbox verifier via
competition.eval_kernel, uploads pass@1 + speedup JSON to Tonic/halo-demo-v1.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="w-e4b-merged")
    ap.add_argument("--num_examples", type=int, default=16)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--wait-minutes", type=int, default=0, help="accepted for fleet waiter gating; unused")
    a = ap.parse_args()

    from huggingface_hub import snapshot_download, HfApi
    data = Path("/tmp/halo-kernels-e4b")
    snapshot_download("Tonic/halo-kernel-probs-e4b", repo_type="dataset", local_dir=str(data))

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    srv = subprocess.Popen(["vllm", "serve", a.model, "--port", "8000", "--dtype", "bfloat16"],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import urllib.request
        for _ in range(90):
            try:
                urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(5)
        r = subprocess.run([
            "python", "-m", "competition.eval_kernel",
            "--env_type", "kernel",
            "--dataset", f"{data}/holdout.jsonl", "--split", "holdout",
            "--prompt_field", "prompt", "--context_fields", "case",
            "--base_url", "http://localhost:8000/v1", "--model", a.model,
            "--num_examples", str(a.num_examples), "--num_samples", str(a.num_samples),
            "--max_tokens", str(a.max_tokens), "--temperature", "0.0",
            "--env_kwargs", json.dumps({"cases_root": str(data), "sandbox_backend": "local",
                                         "grade_memory_mb": 32768}),
        ], cwd="/workspace", env=env, capture_output=True, text=True)
        print(r.stdout[-4000:])
        if r.returncode != 0:
            print(r.stderr[-3000:], file=sys.stderr)
            raise SystemExit(r.returncode)
        # report is the last JSON object on stdout
        res = None
        for line in reversed(r.stdout.replace("\r", "\n").splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    res = json.loads(line)
                    break
                except Exception:
                    continue
        if res is None:
            res = {"raw_stdout_tail": r.stdout[-3000:]}
        res["label"] = a.label
        res["dataset"] = "Tonic/halo-kernel-probs-e4b"
        HfApi().upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                            path_in_repo=f"eval_kernel_{a.label}.json", repo_id="Tonic/halo-demo-v1",
                            repo_type="dataset", commit_message=f"kernel holdout eval {a.label} (E4B-shaped)")
        print(json.dumps(res, indent=1)[:2000])
    finally:
        srv.terminate()


if __name__ == "__main__":
    import sys
    main()
