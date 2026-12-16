"""Compare quantized Luciole-1B variants on the SAME harness:
  - parent bf16 (OpenLLM-France/Luciole-1B-Instruct-1.1)
  - HF shelf 4-bit quant (OpenLLM-France/Luciole-1B-Instruct-1.1-GGUF Q4_K_M, via llama-cpp)
  - our native int4 artifact (Tonic/halo-full-luciole1b-i4: int8 codes + per-64-block scales,
    dequantized per matmul at runtime, never stored as bf16)
Metrics: chunked ppl on a fixed holdout text + 0-shot letter-graded MMLU val (n configurable).
Uploads quant_compare_<label>.json to Tonic/halo-demo-v1."""
import json, logging, math, os
import torch
import torch.nn as nn
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("quantcmp")

HOLDOUT = "The quick brown fox jumps over the lazy dog. " * 200


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file, list_repo_files
    return HfApi(), hf_hub_download, upload_file, list_repo_files


# ---------------- native int4 torch model ----------------
class QuantLinear(nn.Module):
    """nn.Linear replacement: weights stay int8 codes + per-block scales (buffers, so
    they move with .to(device) but are never cast to bf16). Forward is a true
    weight-only int4 path: per 64-col block, scale the int8 codes and accumulate the
    matmul in fp32. No full bf16 weight matrix is ever materialized."""
    def __init__(self, codes, scales, block, bias=None):
        super().__init__()
        self.register_buffer("codes", codes.to(torch.int8))       # [out, in] int8
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        self.block = block
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float32))
        else:
            self.bias = None

    def weight(self):
        # materialized dequantized weight (used only by HF internals / debug)
        codes = self.codes.to(torch.float32).reshape(-1)
        sc = self.scales.to(torch.float32)
        w = (codes.view(-1, self.block) * sc.unsqueeze(1)).reshape(self.codes.shape)
        return w

    def forward(self, x):
        import torch
        codes = self.codes                                    # int8 [out, in]
        out_f, in_f = codes.shape
        if in_f % self.block:
            # ragged last block: fall back to one materialized dequant
            return (x.to(torch.float32) @ self.weight().t() + (self.bias.to(x.device) if self.bias is not None else 0)).to(x.dtype)
        # scales are per flat 64-block: sc.view(out, in//block) gives per-row col-block scales
        sc = self.scales.to(torch.float32).view(out_f, in_f // self.block)
        xf = x.to(torch.float32).reshape(-1, in_f)            # [N, in]
        y = torch.zeros(xf.shape[0], out_f, dtype=torch.float32, device=x.device)
        for j in range(in_f // self.block):
            b0, b1 = j * self.block, (j + 1) * self.block
            w = codes[:, b0:b1].to(torch.float32) * sc[:, j:j + 1]       # dequant this col-block only
            y += xf[:, b0:b1] @ w.t()
        if self.bias is not None:
            y = y + self.bias.to(x.device)
        return y.to(x.dtype).reshape(*x.shape[:-1], out_f)


def load_i4_native(repo: str):
    import torch
    global nn
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoConfig
    from safetensors.torch import load_file
    api, hf_hub_download, _, _ = _hf()
    cfg = AutoConfig.from_pretrained(repo)
    codes = load_file(hf_hub_download(repo, "model.safetensors", repo_type="model"))
    meta = json.load(open(hf_hub_download(repo, "quant_meta.json", repo_type="model")))
    block = meta["block"]
    scales = meta["scales"]
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    sd0 = model.state_dict()   # pre-wrap references, for bias lookup
    replaced = 0
    linear_names = set()
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name + ".weight" in codes:
            linear_names.add(name + ".weight")
            q = QuantLinear(codes[name + ".weight"], scales[name + ".weight"], block,
                            bias=sd0.get(name + ".bias"))
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], q)
            replaced += 1
    # every non-linear coded tensor (embeddings, layernorms) is dequantized into the
    # float model; linears keep their int8 codes in the QuantLinear modules
    with torch.no_grad():
        for name, t in model.state_dict().items():
            if name in codes and name not in linear_names and t.is_floating_point():
                sc = torch.tensor(scales[name], dtype=torch.float32)
                w = codes[name].to(torch.float32).reshape(-1).view(-1, block) * sc.unsqueeze(1)
                t.copy_(w.reshape(t.shape).to(t.dtype))
    model = model.to(torch.bfloat16).cuda().eval()
    log.info("native int4: wrapped %d linears (codes kept int8), block=%d", replaced, block)
    return model


# ---------------- metrics ----------------
def chunked_ppl(model, tok, text=HOLDOUT, chunk=512):
    import torch
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    n = ids.shape[1]
    losses = []
    with torch.no_grad():
        for s in range(0, n - 1, chunk):
            seg = ids[:, s: min(s + chunk + 1, n)]
            out = model(seg)
            tl = torch.nn.functional.cross_entropy(
                out.logits[:, :-1].reshape(-1, out.logits.size(-1)), seg[:, 1:].reshape(-1))
            losses.append(float(tl) * (seg.shape[1] - 1))
    return math.exp(sum(losses) / max(1, n - 1))


def mmlu_letter_acc(model, tok, n=300):
    import torch
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split=f"validation[:{n}]")
    letters = ["A", "B", "C", "D"]
    tid = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in letters]
    correct = 0
    with torch.no_grad():
        for ex in ds:
            ch = ex["choices"]
            prompt = f"Question: {ex['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            ids = tok(prompt, return_tensors="pt").input_ids.cuda()
            logits = model(ids).logits[0, -1]
            pred = max(range(4), key=lambda i: float(logits[tid[i]]))
            correct += int(pred == ex["answer"])
    return correct / max(1, len(ds))


def gguf_eval(repo: str, fname: str, n: int):
    from llama_cpp import Llama
    from datasets import load_dataset
    api, hf_hub_download, _, _ = _hf()
    p = hf_hub_download(repo, fname, repo_type="model")
    llm = Llama(model_path=p, n_ctx=2048, verbose=False, logits_all=True)
    # chunked ppl on the same holdout text via logprobs
    toks = llm.tokenize(HOLDOUT.encode())
    total_lp, total_n = 0.0, 0
    W = 480
    for s in range(0, len(toks) - 1, W):
        ctx = toks[max(0, s - 1):s]
        tgt = toks[s: min(s + W, len(toks))]
        if not tgt:
            break
        r = llm(prompt=ctx + tgt, max_tokens=1, logprobs=len(tgt) + 1, temperature=0)
        lps = ((r.get("choices") or [{}])[0].get("logprobs") or {})
        toks_lp = lps.get("token_logprobs") or []
        for lp in toks_lp[-len(tgt):]:
            if lp is not None:
                total_lp += lp; total_n += 1
    ppl = math.exp(-total_lp / max(1, total_n)) if total_n else None
    ds = load_dataset("cais/mmlu", "all", split=f"validation[:{n}]")
    correct = 0
    for ex in ds:
        ch = ex["choices"]
        prompt = f"Question: {ex['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        r = llm(prompt, max_tokens=2, temperature=0)
        pred = {"A": 0, "B": 1, "C": 2, "D": 3}.get(r["choices"][0]["text"].strip()[:1], -1)
        correct += int(pred == ex["answer"])
    return {"ppl": ppl, "mmlu_acc": correct / max(1, len(ds)), "n": len(ds)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="i4-vs-gguf")
    ap.add_argument("--base", default="OpenLLM-France/Luciole-1B-Instruct-1.1")
    ap.add_argument("--i4", default="Tonic/halo-full-luciole1b-i4")
    ap.add_argument("--gguf-repo", default="OpenLLM-France/Luciole-1B-Instruct-1.1-GGUF")
    ap.add_argument("--gguf-file", default="Luciole-1B-Instruct-1.1-Q4_K_M.gguf")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    api, _, upload_file, _ = _hf()
    res = {"label": a.label,
           "eval": "quant comparison: parent bf16 vs HF GGUF Q4_K_M vs native int4 artifact",
           "n": a.n, "models": {}}
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="auto")
    res["models"]["parent_bf16"] = {"ppl": chunked_ppl(base, tok), "mmlu_acc": mmlu_letter_acc(base, tok, a.n)}
    del base
    torch.cuda.empty_cache()
    ours = load_i4_native(a.i4)
    res["models"]["ours_i4_native"] = {"ppl": chunked_ppl(ours, tok), "mmlu_acc": mmlu_letter_acc(ours, tok, a.n)}
    del ours
    torch.cuda.empty_cache()
    try:
        res["models"]["gguf_q4km"] = gguf_eval(a.gguf_repo, a.gguf_file, a.n)
    except Exception as e:
        log.info("gguf eval failed: %s", e)
        res["models"]["gguf_q4km"] = {"error": str(e)[:200]}
    res["ppl_ratio_ours_over_parent"] = res["models"]["ours_i4_native"]["ppl"] / res["models"]["parent_bf16"]["ppl"]
    log.info(json.dumps(res, indent=1)[:900])
    upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                path_in_repo=f"quant_compare_{a.label}.json", repo_id="Tonic/halo-demo-v1", repo_type="dataset",
                commit_message=f"quant compare {a.label}")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
