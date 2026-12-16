import json, logging, math, sys
sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("dbg")
from competition.daytona_eval_quant_compare import load_i4_native, chunked_ppl, _hf
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
api, hf_hub_download, _, _ = _hf()
tok = AutoTokenizer.from_pretrained("OpenLLM-France/Luciole-1B-Instruct-1.1")
m = load_i4_native("Tonic/halo-full-luciole1b-i4")
# compare one linear's effective weight vs -dq
from safetensors.torch import load_file
dq = load_file(hf_hub_download("Tonic/halo-full-luciole1b-i4-dq", "model.safetensors", repo_type="model"))
name = "model.layers.0.self_attn.q_proj"
mod = m
for p in name.split("."): mod = getattr(mod, p)
w_eff = mod.weight() if callable(getattr(mod, "weight", None)) else mod.weight
w_ref = dq[name + ".weight"].to(torch.float32)
print("q_proj eff-vs-dq rel err:", float(torch.linalg.norm(w_eff - w_ref) / torch.linalg.norm(w_ref)))
emb = dq["model.embed_tokens.weight"].to(torch.float32)
print("embed rel err:", float(torch.linalg.norm(m.get_input_embeddings().weight.to(torch.float32) - emb) / torch.linalg.norm(emb)))
ids = tok("The quick brown fox jumps over the lazy dog. " * 20, return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    out = m(ids)
print("logits[0,-1] top5:", torch.topk(out.logits[0, -1], 5).values.tolist())
print("logits std:", float(out.logits.std()))
print("ppl 1 chunk:", chunked_ppl(m, tok, "The quick brown fox jumps over the lazy dog. " * 20, chunk=512))
