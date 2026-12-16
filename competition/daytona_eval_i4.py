"""Quantify the int4 storage round-trip: per-tensor relative Frobenius error of the
bf16-dequantized int4 artifact (-dq) against (a) the bf16 full materialization and
(b) the origin base model. Uploads i4_fidelity_<label>.json to Tonic/halo-demo-v1."""
import json, logging, math, os, sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("i4fidelity")


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file, list_repo_files
    return HfApi(), hf_hub_download, upload_file, list_repo_files


def load_sd(repo: str):
    import torch
    from safetensors import safe_open
    api, hf_hub_download, _, _ = _hf()
    files = [f for f in api.list_repo_files(repo, repo_type="model")
             if f.endswith(".safetensors") or f.endswith(".safetensors.index.json")]
    shards = sorted(f for f in files if f.endswith(".safetensors"))
    sd = {}
    if any(f.endswith(".index.json") for f in files):
        idx = json.load(open(hf_hub_download(repo, [f for f in files if f.endswith(".index.json")][0], repo_type="model")))
        for name, fn in idx["weight_map"].items():
            p = hf_hub_download(repo, fn, repo_type="model")
            with safe_open(p, framework="pt") as f:
                sd[name] = f.get_tensor(name).to(torch.float32)
    else:
        for fn in shards:
            p = hf_hub_download(repo, fn, repo_type="model")
            with safe_open(p, framework="pt") as f:
                for k in f.keys():
                    sd[k] = f.get_tensor(k).to(torch.float32)
    return sd


def rel_err(a, b):
    import torch
    num = float(torch.linalg.norm((a - b).reshape(-1)))
    den = float(torch.linalg.norm(b.reshape(-1))) or 1.0
    return num / den


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dequantized int4 repo (e.g. Tonic/halo-full-luciole1b-i4-dq)")
    ap.add_argument("--bf16", default="Tonic/halo-full-luciole1b")
    ap.add_argument("--base", default="OpenLLM-France/Luciole-1B-Instruct-1.1")
    ap.add_argument("--label", default="full-i4")
    a = ap.parse_args()
    import torch
    api, _, upload_file, _ = _hf()
    log.info("loading %s", a.model)
    sd_q = load_sd(a.model)
    log.info("loading %s", a.bf16)
    sd_b = load_sd(a.bf16)
    log.info("loading %s", a.base)
    sd_o = load_sd(a.base)
    per_tensor, agg = {}, {"n": 0, "err_vs_bf16": 0.0, "err_vs_base": 0.0, "norm_bf16": 0.0, "norm_base": 0.0}
    for name, tq in sd_q.items():
        if name not in sd_b or name not in sd_o:
            continue
        if tq.numel() != sd_b[name].numel():
            continue
        e_b = rel_err(tq, sd_b[name]); e_o = rel_err(tq, sd_o[name])
        per_tensor[name] = {"rel_err_vs_bf16_full": e_b, "rel_err_vs_base": e_o}
        agg["n"] += 1
        agg["err_vs_bf16"] += e_b * e_b; agg["err_vs_base"] += e_o * e_o
        agg["norm_bf16"] += float(torch.linalg.norm(sd_b[name].reshape(-1))) ** 2
        agg["norm_base"] += float(torch.linalg.norm(sd_o[name].reshape(-1))) ** 2
    out = {
        "label": a.label, "eval": "int4 round-trip fidelity (rel Frobenius per tensor)",
        "model": a.model, "bf16_full": a.bf16, "base": a.base,
        "n_tensors": agg["n"],
        "rel_err_vs_bf16_full": math.sqrt(agg["err_vs_bf16"] / max(1e-12, agg["norm_bf16"])),
        "rel_err_vs_base": math.sqrt(agg["err_vs_base"] / max(1e-12, agg["norm_base"])),
        "mean_per_tensor_rel_err_vs_bf16": sum(v["rel_err_vs_bf16_full"] for v in per_tensor.values()) / max(1, len(per_tensor)),
        "per_tensor": per_tensor,
    }
    log.info("vs bf16 full: %.4f | vs base: %.4f | mean per-tensor: %.4f",
             out["rel_err_vs_bf16_full"], out["rel_err_vs_base"], out["mean_per_tensor_rel_err_vs_bf16"])
    upload_file(path_or_fileobj=json.dumps(out, indent=1).encode(),
                path_in_repo=f"i4_fidelity_{a.label}.json", repo_id="Tonic/halo-demo-v1", repo_type="dataset",
                commit_message=f"i4 fidelity {a.label}")
    print(json.dumps({k: v for k, v in out.items() if k != "per_tensor"}, indent=1))


if __name__ == "__main__":
    main()
