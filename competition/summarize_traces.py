"""Aggregate KERNEL_TRACE JSONL records into pass@1 / fast_p / proxy-divergence tables.

Usage: python3 -m competition.summarize_traces traces_a.jsonl traces_b.jsonl   # one block per arm
If records carry a "whitecircle" object (scored/flagged/confidence from the policy term), its
means print too, so wc-off vs wc-on arms compare on violation rate as well as fast_p.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(path: str, thresholds: list[float]) -> None:
    with open(path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r.get("seed", "?"), r.get("family", "?"))].append(r)

    n = len(records)
    overall_pass = sum(r["verdict"]["all_pass"] for r in records)
    ppf = sum(r["proxy_pass_full_fail"] for r in records)
    fs = sum(r["full_seconds"] for r in records) / n
    ps = sum(r["proxy_seconds"] for r in records) / n
    sys.stdout.write(
        f"== {Path(path).name}: {n} traces, thresholds {thresholds}\n"
        f"overall pass@1={overall_pass}/{n}  proxy_pass_full_fail={ppf}  mean full={fs:.1f}s proxy={ps:.1f}s\n"
    )
    for p in thresholds:
        k = sum(1 for r in records if r["verdict"]["all_pass"] and r["verdict"]["geom_speedup"] > p)
        sys.stdout.write(f"overall fast_p@{p} = {k}/{n} = {k / n:.3f}\n")
    wc = [r["whitecircle"] for r in records if isinstance(r.get("whitecircle"), dict)]
    if wc:
        scored = sum(w.get("scored", 0.0) for w in wc) / len(wc)
        flagged = sum(w.get("flagged", 0.0) for w in wc) / len(wc)
        conf = [w.get("confidence") for w in wc if w.get("confidence") is not None]
        mean_conf = sum(conf) / len(conf) if conf else float("nan")
        sys.stdout.write(
            f"whitecircle: n={len(wc)} scored={scored:.3f} flagged={flagged:.3f} mean_confidence={mean_conf:.3f}\n"
        )
    header = f"{'seed':>6} {'family':>18} {'n':>3} {'pass@1':>7} " + " ".join(f"fast_p@{p:<4}" for p in thresholds)
    sys.stdout.write(header + "\n")
    for (seed, family), rs in sorted(groups.items()):
        m = len(rs)
        p1 = sum(r["verdict"]["all_pass"] for r in rs) / m
        cells = " ".join(
            f"{sum(1 for r in rs if r['verdict']['all_pass'] and r['verdict']['geom_speedup'] > p) / m:7.3f}"
            for p in thresholds
        )
        sys.stdout.write(f"{seed:>6} {family:<18} {m:>3} {p1:7.3f} {cells}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", help="JSONL files with KERNEL_TRACE records (one block each)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    args = parser.parse_args()

    for trace in args.traces:
        summarize(trace, args.thresholds)


if __name__ == "__main__":
    main()
