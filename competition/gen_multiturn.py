"""Multi-turn kernel trajectory generation with cheap API teachers (Nebius primary, OpenRouter diversity).

For each kernel case (kernelgen2 output): up to --turns turns; if the procedural verifier
(kernel_compile_run) fails, the next turn fixes it given the error. With --no-verify, sources are
collected with only a CPU syntax prefilter (verify later in one GPU batch via verify_batch.py).
Teacher calls are parallelized (--concurrency). Results are flushed to a HF dataset repo every
--flush-every trajectories so a timeout never loses collected data. No training here.

Run:
  python -m competition.gen_multiturn --data competition/data/kernels-mt --out /tmp/mt \
      --provider nebius --model Qwen/Qwen3-30B-A3B-Instruct-2507 --turns 3 --samples 4 \
      --limit 400 --seed 64122 --no-verify --concurrency 8 \
      --flush-every 50 --flush-repo Tonic/halo-kernel-mt-pending
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from competition.api_providers import chat
from competition.verifiers import get
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.kernels import extract_kernel_source

FIX_SUFFIX = "\n\nPrevious attempt failed: "


def one_trajectory(row, case_dir, sandbox, verifier, args, seed: int, n_verified: list[int]) -> dict:
    rng = random.Random(seed)
    provider = args.provider if rng.random() < 0.7 else args.diversity_provider
    model = args.model if provider == args.provider else args.diversity_model
    turns: list[dict[str, Any]] = []
    for turn in range(args.turns):
        prompt = row["prompt"]
        if turn > 0:
            prompt = prompt + FIX_SUFFIX + json.dumps(turns[-1].get("details", {}))
        res = None
        for attempt in range(4):
            try:
                res = chat(provider, model, [{"role": "user", "content": prompt}],
                           max_tokens=args.max_tokens, temperature=0.8)
                break
            except Exception as e:
                logging.warning("teacher call failed (attempt %d, %s/%s): %s", attempt + 1, provider, model, e)
                time.sleep(min(30.0, 5.0 * (attempt + 1)))
        if res is None:
            break
        source = extract_kernel_source(res.text)
        if args.no_verify:
            try:
                ast.parse(source)
                ok = True
            except SyntaxError:
                ok = False
            turns.append({"turn": turn, "provider": provider, "model": model,
                          "source": source, "passed": ok, "syntax_ok": ok})
            continue
        vr = verifier({"source": source}, {"sandbox": sandbox, "case_dir": str(case_dir)})
        turns.append({"turn": turn, "provider": provider, "model": model,
                      "source": source, "passed": vr.passed, "score": vr.score, "details": vr.details})
        n_verified[0] += int(vr.passed)
        if vr.passed:
            break
    solved = bool(turns) and turns[-1].get("passed", False)
    if args.no_verify:
        solved = bool(turns) and all(t.get("syntax_ok", False) for t in turns)
    return {"case": row["case"], "seed": args.seed, "turns": turns, "solved": solved}


def flush(path: Path, repo: str, message: str) -> None:
    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True, private=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name,
                    repo_id=repo, repo_type="dataset", commit_message=message)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--diversity-provider", default="nebius")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--diversity-model", default="zai-org/GLM-5.3-Flash")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=64122)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--flush-every", type=int, default=50)
    ap.add_argument("--flush-repo", default="")
    ap.add_argument("--out-name", default="")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rng.sample(rows, min(args.limit, len(rows)))
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verifier = get("kernel_compile_run")
    args.out.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or ("pending.jsonl" if args.no_verify else "multiturn.jsonl")
    out_path = args.out / out_name

    n_traj = 0
    n_verified = [0]
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            case_dir = args.data / row["case"]
            seeds = [args.seed * 1000 + i for i in range(args.samples)]
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                trajs = list(pool.map(
                    lambda s, r=row, c=case_dir: one_trajectory(r, c, sandbox, verifier, args, s, n_verified),
                    seeds))
            for traj in trajs:
                n_traj += 1
                handle.write(json.dumps(traj, sort_keys=True) + "\n")
                handle.flush()
                if n_traj % 25 == 0:
                    logging.info("trajectories=%d verified_turns=%d", n_traj, n_verified[0])
                if args.flush_repo and n_traj % args.flush_every == 0:
                    flush(out_path, args.flush_repo, f"flush {n_traj} trajectories")
                    logging.info("flushed %d trajectories to %s", n_traj, args.flush_repo)
    logging.info("DONE trajectories=%d verified_turns=%d -> %s", n_traj, n_verified[0], out_path)
    if args.flush_repo:
        flush(out_path, args.flush_repo, "final flush")
        Path("/tmp/mt-done").write_text("done", encoding="utf-8")
        flush(Path("/tmp/mt-done"), args.flush_repo, "collect done")
        logging.info("final flush + done marker uploaded")


if __name__ == "__main__":
    main()
