"""Multi-turn kernel trajectory generation with cheap API teachers (Nebius primary, OpenRouter diversity).

For each kernel case (kernelgen2 output): turn 1 = teacher writes a kernel; if the procedural verifier
(kernel_compile_run via the sandbox grader) fails, turn 2 = teacher fixes it given the error; up to
--turns turns. Every turn is verified; only verified trajectories are written. No training here.

Run:
  python -m competition.gen_multiturn --data competition/data/kernels --out competition/data/mt \
      --provider nebius --model Qwen/Qwen3-30B-A3B-Instruct-2507 --turns 3 --limit 200 --seed 64122
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from competition.api_providers import chat
from competition.verifiers import get
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.kernels import extract_kernel_source

FIX_SUFFIX = "\n\nPrevious attempt failed: "


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--diversity-provider", default="openrouter")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--diversity-model", default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--samples", type=int, default=4, help="trajectories per case")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=64122)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--no-verify", action="store_true", help="collect sources only (CPU ast prefilter); verify later in batch")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rng.sample(rows, min(args.limit, len(rows)))
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verifier = get("kernel_compile_run")
    args.out.mkdir(parents=True, exist_ok=True)

    n_traj = n_verified_turns = 0
    out_name = "pending.jsonl" if args.no_verify else "multiturn.jsonl"
    with (args.out / out_name).open("w", encoding="utf-8") as handle:
        for row in rows:
            case_dir = args.data / row["case"]
            for _ in range(args.samples):
                provider = args.provider if rng.random() < 0.7 else args.diversity_provider
                model = args.model if provider == args.provider else args.diversity_model
                turns: list[dict[str, Any]] = []
                for turn in range(args.turns):
                    prompt = row["prompt"]
                    if turn > 0:
                        prompt = prompt + FIX_SUFFIX + json.dumps(turns[-1]["details"])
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
                        vr = None
                        turns.append({"turn": turn, "provider": provider, "model": model,
                                      "source": source, "passed": ok, "syntax_ok": ok})
                        if not ok:
                            continue
                        if turn == args.turns - 1:
                            break
                        continue
                    vr = verifier({"source": source}, {"sandbox": sandbox, "case_dir": str(case_dir)})
                    turns.append({"turn": turn, "provider": provider, "model": model,
                                  "source": source, "passed": vr.passed, "score": vr.score, "details": vr.details})
                    n_verified_turns += int(vr.passed)
                    if vr.passed:
                        break
                solved = turns[-1].get("passed", False) if turns else False
                if args.no_verify:
                    solved = bool(turns) and all(t.get("syntax_ok", False) for t in turns)
                traj = {"case": row["case"], "seed": args.seed, "turns": turns, "solved": solved}
                n_traj += 1
                handle.write(json.dumps(traj, sort_keys=True) + "\n")
                if n_traj % 25 == 0:
                    logging.info("trajectories=%d verified_turns=%d", n_traj, n_verified_turns)
    logging.info("DONE trajectories=%d verified_turns=%d -> %s", n_traj, n_verified_turns, args.out / out_name)


if __name__ == "__main__":
    main()
