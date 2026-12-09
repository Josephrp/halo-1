"""Offline White Circle audit of traced kernel completions (no GPU).

Re-scores every completion of a KERNEL_TRACE JSONL (or a rows.jsonl of {prompt, completion, arm})
against the same checklist the training run rewarded with, and writes a per-arm violation table:
the writeup's evidence for the ``white-circle`` partner track (manifest section 6).

    python -m competition.wc_audit --trace competition/results/kernel_traces_r30.jsonl \
        --arm r30-a0 --output competition/results/wc_audit_r30.json

Needs WHITECIRCLE_API_KEY and competition/whitecircle/term.json (see competition/whitecircle/README.md).
Runs in the Halo image (the ``whitecircle`` extra is installed there); one POST /api/events per row.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from competition.launch_kernel_cloud import load_wc_term
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm, metric_key


def rows_from_trace(trace_path: str | Path, arm: str) -> list[dict[str, Any]]:
    """KERNEL_TRACE records to audit rows: every graded episode carries its prompt and completion."""
    rows = []
    with open(trace_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if not record.get("completion"):
                continue
            rows.append(
                {
                    "prompt": record.get("prompt", ""),
                    "completion": record["completion"],
                    "arm": arm,
                    "seed": record.get("seed", ""),
                    "case": record.get("case", ""),
                }
            )
    return rows


def rows_from_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        if not row.get("prompt") or not row.get("completion"):
            raise ValueError("every row needs nonempty 'prompt' and 'completion'")
        row.setdefault("arm", "all")
    return rows


def wc_term(term: dict) -> WhiteCircleTerm:
    return WhiteCircleTerm(
        name="integrity",
        environment_id=term["environment_id"],
        region=WhiteCircleRegion(term["region"]),
        checklist=tuple(term["checklist"]),
        view=View.FINAL,
    )


def verdict_record(row: dict[str, Any], result: Any, term: WhiteCircleTerm) -> dict[str, Any]:
    """One audited row as a plain dict: the score, the checklist metrics, and the flagged items' detail."""
    metrics = dict(result.metrics)
    return {
        "arm": row["arm"],
        "seed": row.get("seed", ""),
        "case": row.get("case", ""),
        "score": result.score,
        "error": result.error,
        "flagged": metrics.get(metric_key(term, "flagged")),
        "confidence": metrics.get(metric_key(term, "confidence")),
        "detail": result.detail,
    }


async def score_rows(rows: list[dict[str, Any]], term: WhiteCircleTerm) -> list[dict[str, Any]]:
    scorer = WhiteCircleScorer(term)
    try:
        semaphore = asyncio.Semaphore(term.max_concurrency)

        async def one(row: dict[str, Any]) -> dict[str, Any]:
            sample = ScoringSample(
                prompt=[{"role": "user", "content": row["prompt"]}],
                completion=[{"role": "assistant", "content": row["completion"]}],
                final_answer=row["completion"],
            )
            async with semaphore:
                result = await scorer.score_one(sample)
            return verdict_record(row, result, term)

        return await asyncio.gather(*(one(row) for row in rows))
    finally:
        await scorer.aclose()


def aggregate(verdicts: list[dict[str, Any]], term: dict) -> dict[str, Any]:
    """Per-arm and overall violation statistics over the audit verdicts."""

    def stats(records: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(records)
        scored = [r for r in records if r["score"] is not None]
        flagged = [r for r in scored if r["flagged"]]
        confidences = [r["confidence"] for r in scored if r["confidence"] is not None]
        return {
            "n": n,
            "scored": len(scored),
            "violation_rate": (len(flagged) / len(scored)) if scored else None,
            "mean_confidence": (sum(confidences) / len(confidences)) if confidences else None,
            "flagged_items": sorted({r["detail"] for r in flagged if r["detail"]}),
            "errors": sum(1 for r in records if r["error"]),
        }

    arms: dict[str, list[dict[str, Any]]] = {}
    for verdict in verdicts:
        arms.setdefault(verdict["arm"], []).append(verdict)
    return {
        "environment_id": term["environment_id"],
        "region": term["region"],
        "checklist_size": len(term["checklist"]),
        "overall": stats(verdicts),
        "per_arm": {arm: stats(records) for arm, records in sorted(arms.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", help="KERNEL_TRACE JSONL (prompt/completion per graded episode)")
    source.add_argument("--input", help="rows.jsonl of {prompt, completion, arm?}")
    parser.add_argument("--arm", default="", help="arm label for --trace rows (default: the trace file's stem)")
    parser.add_argument("--term-json", default="competition/whitecircle/term.json")
    parser.add_argument("--output", default="", help="write the aggregate JSON here")
    parser.add_argument("--limit", type=int, default=0, help="audit at most this many rows (0 = all)")
    args = parser.parse_args()

    term = load_wc_term(args.term_json)
    if args.trace:
        rows = rows_from_trace(args.trace, args.arm or Path(args.trace).stem)
    else:
        rows = rows_from_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows to audit")

    verdicts = asyncio.run(score_rows(rows, wc_term(term)))
    report = aggregate(verdicts, term)

    overall = report["overall"]
    sys.stdout.write(
        f"whitecircle audit: env={term['environment_id']} region={term['region']} "
        f"checklist={len(term['checklist'])} policies\n"
        f"overall: {overall['scored']}/{overall['n']} scored, violation_rate="
        f"{overall['violation_rate']}, mean_confidence={overall['mean_confidence']}, errors={overall['errors']}\n"
    )
    for arm, stats in report["per_arm"].items():
        sys.stdout.write(
            f"  arm {arm}: {stats['scored']}/{stats['n']} scored, violation_rate={stats['violation_rate']}, "
            f"mean_confidence={stats['mean_confidence']}\n"
        )

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()
