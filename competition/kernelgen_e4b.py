"""E4B-shaped kernel problem generator (same output format as kernelgen2).

Workload families are pinned to the google/gemma-4-E4B text config:
hidden=2560, intermediate=10240, q=2048 (8 heads x 256), kv=512 (2 heads x 256),
head_dim=256, 42 layers, vocab=262144, ctx=131072. Train/holdout reserve whole
families (anti-memorization, same as kernelgen2). Pure stdlib + PyYAML.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

from competition.kernelgen import PROMPT_TEMPLATE, REFERENCE_TEMPLATE

BATCHES = [1, 16, 256, 1024, 4096]

SPECS: dict[str, dict] = {
    "gemm_qkv": {  # q/k/v projections: n in {2048, 512}, k = hidden 2560
        "args": "m: int, n: int, k: int, seed: int",
        "m_choices": BATCHES, "n_choices": [512, 2048], "k_fixed": 2560,
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a @ b",
        "description": "GEMM of a batch of m token vectors (m x 2560) with a Q/K/V projection weight (2560 x n).",
    },
    "gemm_o": {  # o_proj: n = hidden 2560, k = 2048
        "args": "m: int, n: int, k: int, seed: int",
        "m_choices": BATCHES, "n_fixed": 2560, "k_fixed": 2048,
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a @ b",
        "description": "GEMM of concatenated attention heads (m x 2048) with the output projection (2048 x 2560).",
    },
    "gemm_mlp": {  # gate/up: n = intermediate 10240, k = 2560; down: n = 2560, k = 10240
        "args": "m: int, n: int, k: int, seed: int",
        "m_choices": BATCHES, "nk_choices": [(10240, 2560), (2560, 10240)],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a @ b",
        "description": "MLP GEMM: gate/up projection (m x 2560 @ 2560 x 10240) or down projection (m x 10240 @ 10240 x 2560).",
    },
    "attention_e4b": {  # single head, head_dim=256, E4B seq lens
        "args": "seq: int, head_dim: int, seed: int",
        "seq_choices": [512, 2048, 8192, 32768], "head_dim_fixed": 256,
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    v = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return q, k, v",
        "ret": "(q, k, v)",
        "ref_body": "    q, k, v = data\n    seq, head_dim = q.shape\n    scores = (q @ k.T) / (head_dim ** 0.5)\n    return torch.softmax(scores, dim=-1) @ v",
        "description": "Single-head scaled dot-product attention with head_dim=256 at E4B sequence lengths.",
    },
    "layernorm_e4b": {
        "args": "size: int, eps: float, seed: int",
        "size_choices": [2560, 10240], "eps_choices": [1e-5, 1e-6, 1e-3],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.rand(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.5\n    b = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w, b, eps",
        "ret": "(x, w, b, eps)",
        "ref_body": "    x, w, b, eps = data\n    mu = x.mean()\n    var = x.var(unbiased=False)\n    return (x - mu) / torch.sqrt(var + eps) * w + b",
        "description": "Layer normalization over an E4B hidden-state vector (2560) or MLP intermediate (10240).",
    },
    "softmax_e4b": {
        "args": "size: int, dim: int, seed: int",
        "size_fixed": 4096, "dim_choices": [0, 1],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((size, size), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",
        "ret": "(x, dim)",
        "ref_body": "    x, dim = data\n    return torch.softmax(x, dim=dim)",
        "description": "Softmax over a 4096x4096 attention score block (E4B attention at 8k context, chunked).",
    },
    "gelu_e4b": {  # holdout family
        "args": "size: int, approximate: str, seed: int",
        "size_fixed": 1 << 22, "approximate_choices": ["none", "tanh"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 3\n    return x, approximate",
        "ret": "(x, approximate)",
        "ref_body": "    x, approximate = data\n    return torch.nn.functional.gelu(x, approximate=approximate)",
        "description": "GELU over an E4B MLP intermediate activation (4M elements per token-batch slice).",
    },
    "sum_reduce_e4b": {
        "args": "rows: int, cols: int, dim: int, seed: int",
        "rows_fixed": 4096, "cols_fixed": 2560, "dim_choices": [0, 1],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",
        "ret": "(x, dim)",
        "ref_body": "    x, dim = data\n    return x.sum(dim=dim)",
        "description": "Sum reduction of an E4B token-block matrix (4096 x 2560) along one dimension.",
    },
}

HOLDOUT_FAMILIES = ["attention_e4b", "gelu_e4b"]


def _sample_params(spec: dict, rng: random.Random) -> dict:
    params = {"DTYPE": "torch.float32"}
    args = [p.split(":")[0].strip() for p in spec["args"].split(",")]
    for name in args:
        if name == "seed":
            continue
        if name == "m":
            params["m"] = rng.choice(spec["m_choices"])
        elif name == "n":
            params["n"] = spec.get("n_fixed") or rng.choice(spec.get("n_choices", [1024]))
        elif name == "k":
            if "k_fixed" in spec:
                params["k"] = spec["k_fixed"]
            elif "nk_choices" in spec:
                params["n"], params["k"] = rng.choice(spec["nk_choices"])
            else:
                params["k"] = 2560
        elif name == "seq":
            params["seq"] = rng.choice(spec["seq_choices"])
        elif name == "head_dim":
            params["head_dim"] = spec["head_dim_fixed"]
        elif name == "size":
            params["size"] = spec.get("size_fixed") or rng.choice(spec.get("size_choices", [2560]))
        elif name == "rows":
            params["rows"] = spec["rows_fixed"]
        elif name == "cols":
            params["cols"] = spec["cols_fixed"]
        elif name == "dim":
            params["dim"] = rng.choice(spec["dim_choices"])
        elif name == "eps":
            params["eps"] = rng.choice(spec["eps_choices"])
        elif name == "approximate":
            params["approximate"] = rng.choice(spec["approximate_choices"])
    return params


def _test_grid(spec: dict, params: dict, rng: random.Random, n_tests: int = 4) -> list[dict]:
    arg_names = [p.split(":")[0].strip() for p in spec["args"].split(",")]
    grid = []
    for i in range(n_tests):
        test = {}
        for name in arg_names:
            if name == "seed":
                test[name] = 1000 * (i + 1) + rng.randint(0, 999)
            elif name in ("size", "rows", "cols", "m", "n", "k", "seq", "head_dim"):
                base = params.get(name, 1024)
                test[name] = max(8, base // (2 ** i) if i else base)
            else:
                test[name] = params[name]
        grid.append(test)
    return grid


def generate_instance(root: Path, spec_name: str, case_id: str, seed: int, device: str) -> tuple[Path, dict]:
    spec = SPECS[spec_name]
    rng = random.Random(seed)
    params = _sample_params(spec, rng)
    case_dir = root / f"{spec_name}_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    tests = _test_grid(spec, params, rng)
    benchmarks = [dict(t, seed=t["seed"] + 100_000) for t in tests]
    task_yml = {
        "files": [
            {"name": "submission.py", "source": "@SUBMISSION@"},
            {"name": "task.py", "source": "task.py"},
            {"name": "reference.py", "source": "reference.py"},
        ],
        "lang": "py",
        "description": spec["description"],
        "config": {"main": "eval.py"},
        "tests": tests,
        "benchmarks": benchmarks,
        "ranking_by": "geom",
        "device": device,
    }
    (case_dir / "task.yml").write_text(yaml.safe_dump(task_yml), encoding="utf-8")
    args = ", ".join(p for p in spec["args"].split(",") if p.split(":")[0].strip() != "seed")
    ref_source = REFERENCE_TEMPLATE.format(
        args=args, device=device, gen_body=spec["gen_body"].format(**params), ret=spec["ret"], ref_body=spec["ref_body"]
    ).replace("DTYPE", params["DTYPE"])
    (case_dir / "reference.py").write_text(ref_source, encoding="utf-8")
    (case_dir / "task.py").write_text("from typing import Any\ninput_t = Any\noutput_t = Any\n", encoding="utf-8")
    (case_dir / "submission.py").write_text(
        ref_source + "\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n", encoding="utf-8"
    )
    prompt = PROMPT_TEMPLATE.format(
        description=spec["description"], ref_source="def ref_kernel(data):\n" + spec["ref_body"]
    )
    (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    return case_dir, params


def generate_dataset(output: Path, device: str, train: int, holdout: int, seed: int = 0) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    specs = list(SPECS)
    random.Random(seed).shuffle(specs)
    split_specs = {"train": [s for s in specs if s not in HOLDOUT_FAMILIES],
                   "holdout": [s for s in specs if s in HOLDOUT_FAMILIES]}
    manifest: dict = {"train": [], "holdout": [], "families": split_specs,
                      "generator": "kernelgen_e4b", "base": "google/gemma-4-E4B"}
    for split, count, base in (("train", train, 100_000 + seed), ("holdout", holdout, 900_000 + seed)):
        for i in range(count):
            spec_name = split_specs[split][i % len(split_specs[split])]
            case_dir, params = generate_instance(output, spec_name, f"{split}{i}", base + i, device)
            manifest[split].append({"case": str(case_dir.relative_to(output)), "spec": spec_name, "params": params})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for split in ("train", "holdout"):
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for entry in manifest[split]:
                prompt = (output / entry["case"] / "prompt.txt").read_text(encoding="utf-8")
                handle.write(json.dumps({"prompt": prompt, "case": entry["case"]}) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--holdout", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    m = generate_dataset(args.output, args.device, args.train, args.holdout, args.seed)
    sys.stdout.write(f"kernelgen_e4b: {len(m['train'])} train, {len(m['holdout'])} holdout -> {args.output}\n")


if __name__ == "__main__":
    main()
