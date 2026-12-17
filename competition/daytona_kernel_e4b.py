"""E4B kernel data pipeline: generate E4B-shaped problems, teacher-generate candidate
kernels with a provider model, verify EVERY candidate in the sandbox (full verifier),
and upload:
  - Tonic/halo-kernel-probs-e4b (dataset): case dirs + train.jsonl + holdout.jsonl + manifest.json
  - Tonic/halo-kernel-traj-e4b (dataset): sft.jsonl (verified only), sft_merged.jsonl
    (halo-kernel-traj-v2 + e4b verified rows), teacher.jsonl, calibration.json, summary.json
"""
import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("kernel-e4b")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=80)
    ap.add_argument("--holdout", type=int, default=16)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=731)
    ap.add_argument("--provider", default="openrouter")
    ap.add_argument("--model", default="")  # teacher model on the provider
    ap.add_argument("--proxy-tests", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--wait-minutes", type=int, default=0, help="accepted for fleet waiter gating; unused")
    a = ap.parse_args()

    from competition import kernelgen_e4b, teacher_gen
    from competition.api_providers import chat
    from halo.environments.sandbox.factory import build_sandbox
    try:
        from halo.environments.tasks.coding.kernels import extract_kernel_source
    except ImportError:  # stock image: use the bundled copy
        from competition.kernel_env_bundle import extract_kernel_source
    from huggingface_hub import HfApi, hf_hub_download

    probs = Path("/tmp/e4b_probs")
    log.info("generating %d train / %d holdout E4B-shaped problems", a.train, a.holdout)
    manifest = kernelgen_e4b.generate_dataset(probs, "cuda", a.train, a.holdout, seed=a.seed)

    model = a.model or "Qwen/Qwen3-4B-Instruct-2507"
    rows = [json.loads(l) for l in (probs / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path("/tmp/e4b_teach"); out.mkdir(parents=True, exist_ok=True)
    sandbox = build_sandbox("local", memory_limit_mb=32768)

    teacher_rows = []
    with (out / "teacher.jsonl").open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            case_dir = probs / row["case"]
            family = row["case"].rsplit("_", 1)[0]
            for _ in range(a.samples):
                try:
                    res = chat(a.provider, model, [{"role": "user", "content": row["prompt"]}],
                               max_tokens=a.max_tokens, temperature=0.8)
                except Exception as e:
                    alt = "nebius" if a.provider == "openrouter" else "openrouter"
                    model = ("Qwen/Qwen3-30B-A3B-Instruct-2507" if alt == "nebius"
                             else "Qwen/Qwen3-4B-Instruct-2507")
                    log.info("provider %s failed (%s); falling back to %s/%s", a.provider, str(e)[:80], alt, model)
                    a.provider = alt
                    res = chat(a.provider, model, [{"role": "user", "content": row["prompt"]}],
                               max_tokens=a.max_tokens, temperature=0.8)
                source = extract_kernel_source(res.text)
                if "def custom_kernel" not in source:
                    continue
                verdict, full_s, proxy_verdict, proxy_s = teacher_gen._grade(sandbox, case_dir, source, a.proxy_tests)
                tr = {"seed": a.seed, "case": row["case"], "family": family,
                      "prompt": row["prompt"], "completion": res.text, "source": source,
                      "full_verdict": verdict, "full_seconds": full_s,
                      "proxy_verdict": proxy_verdict, "proxy_seconds": proxy_s,
                      "provider": a.provider, "request_id": res.request_id}
                teacher_rows.append(tr)
                handle.write(json.dumps(tr) + "\n")
            if (i + 1) % 10 == 0:
                log.info("case %d/%d done (%d teacher rows)", i + 1, len(rows), len(teacher_rows))

    sft = teacher_gen.verified_sft_rows(teacher_rows)
    with (out / "sft.jsonl").open("w", encoding="utf-8") as handle:
        for r in sft:
            handle.write(json.dumps(r) + "\n")
    (out / "calibration.json").write_text(json.dumps(teacher_gen.calibration_stats(teacher_rows), indent=2))

    # merged SFT: existing v2 kernel trajectories + new verified e4b rows
    v2 = hf_hub_download("Tonic/halo-kernel-traj-v2", "sft.jsonl", repo_type="dataset")
    merged = [l for l in Path(v2).read_text(encoding="utf-8").splitlines() if l.strip()]
    merged += [json.dumps(r) for r in sft]
    (out / "sft_merged.jsonl").write_text("\n".join(merged) + "\n", encoding="utf-8")

    api = HfApi()
    api.create_repo("Tonic/halo-kernel-probs-e4b", repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(repo_id="Tonic/halo-kernel-probs-e4b", folder_path=str(probs),
                      repo_type="dataset", commit_message="E4B-shaped kernel problems (train+holdout)")
    api.create_repo("Tonic/halo-kernel-traj-e4b", repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(repo_id="Tonic/halo-kernel-traj-e4b", folder_path=str(out),
                      repo_type="dataset", commit_message="E4B kernel SFT trajectories (sandbox-verified)")
    summary = {"train_cases": len(rows), "holdout_cases": a.holdout, "samples_per_case": a.samples,
               "teacher_rows": len(teacher_rows), "verified_sft_rows": len(sft),
               "merged_sft_rows": len(merged), "provider": a.provider, "teacher_model": model,
               "families": manifest["families"]}
    api.upload_file(path_or_fileobj=json.dumps(summary, indent=1).encode(),
                    path_in_repo="summary.json", repo_id="Tonic/halo-kernel-traj-e4b",
                    repo_type="dataset", commit_message="e4b kernel data summary")
    print(json.dumps(summary, indent=1))
    log.info("uploaded Tonic/halo-kernel-probs-e4b and Tonic/halo-kernel-traj-e4b")


if __name__ == "__main__":
    main()
