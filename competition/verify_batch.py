"""Batch GPU verification of collected multi-turn trajectories (gen_multiturn --no-verify output).

Reads pending trajectories, runs the procedural kernel_compile_run verifier on every turn's source
in one GPU job (no GPU idle between teacher calls), writes verified multiturn.jsonl.

Run:
  python -m competition.verify_batch --data competition/data/kernels-mt --pending competition/data/mt/pending.jsonl --out competition/data/mt/multiturn.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from competition.verifiers import get
from halo.environments.sandbox.factory import build_sandbox


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pending", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verifier = get("kernel_compile_run")
    trajs = [json.loads(line) for line in args.pending.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_turns = n_pass = 0
    with args.out.open("w", encoding="utf-8") as handle:
        for i, traj in enumerate(trajs):
            case_dir = args.data / traj["case"]
            for turn in traj["turns"]:
                vr = verifier({"source": turn["source"]}, {"sandbox": sandbox, "case_dir": str(case_dir)})
                turn["passed"] = vr.passed
                turn["score"] = vr.score
                turn["details"] = vr.details
                n_turns += 1
                n_pass += int(vr.passed)
            traj["solved"] = bool(traj["turns"]) and traj["turns"][-1]["passed"]
            handle.write(json.dumps(traj, sort_keys=True) + "\n")
            if (i + 1) % 25 == 0:
                logging.info("verified %d/%d trajectories, turns %d pass %d", i + 1, len(trajs), n_turns, n_pass)
    logging.info("DONE %d trajectories, %d turns, %d passed -> %s", len(trajs), n_turns, n_pass, args.out)


if __name__ == "__main__":
    main()
