"""Minimal OpenAI-compatible server for Halo eval_env when vLLM is absent (Halo 1.3.0 image).

Serves GET /v1/models, POST /v1/chat/completions (greedy when temperature==0) and POST /detokenize
using transformers only. Loads a full model repo, or a PEFT adapter repo on top of its base.

  python -m competition.mini_openai_server --model Tonic/halo-kernel-w-sft-fast-merged --port 8000
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = None
TOKENIZER = None
LOCK = threading.Lock()


def load(model: str):
    global MODEL, TOKENIZER
    from huggingface_hub import HfApi
    from peft import PeftModel

    files = HfApi().list_repo_files(model, repo_type="model")
    subfolder = None
    if "adapter_config.json" in files:
        pass
    else:
        # checkpoint-only SFT repos (no root adapter_config.json): use the highest checkpoint-*
        ckpts = sorted((f for f in files if f.startswith("checkpoint-") and f.endswith("/adapter_config.json")),
                       key=lambda f: int(f.split("checkpoint-")[1].split("/")[0]))
        if ckpts:
            subfolder = ckpts[-1].rsplit("/", 1)[0]
    if subfolder is not None or "adapter_config.json" in files:
        import json as _json
        from huggingface_hub import hf_hub_download

        cfg = _json.loads(open(hf_hub_download(model, "adapter_config.json", subfolder=subfolder,
                                              repo_type="model")).read())
        base = cfg["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(base)  # adapter repos ship no tokenizer files
        m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
        m = PeftModel.from_pretrained(m, model, subfolder=subfolder)
        m = m.merge_and_unload()
    else:
        tok = AutoTokenizer.from_pretrained(model)
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
    m.eval()
    MODEL, TOKENIZER = m, tok


def generate(messages, max_tokens: int, temperature: float) -> tuple[str, int]:
    text = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = TOKENIZER(text, return_tensors="pt").to(MODEL.device)
    with LOCK, torch.no_grad():
        out = MODEL.generate(**ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                             temperature=temperature if temperature > 0 else None,
                             pad_token_id=TOKENIZER.eos_token_id)
    new = out[0][ids["input_ids"].shape[1]:]
    return TOKENIZER.decode(new, skip_special_tokens=True), len(new)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/v1/chat/completions"):
            text, n = generate(body.get("messages", []), int(body.get("max_tokens") or 16),
                               float(body.get("temperature") or 0.0))
            self._json(200, {
                "id": "cmpl-mini", "object": "chat.completion", "model": body.get("model") or MODEL_NAME,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": n, "total_tokens": n}})
        elif self.path.startswith("/detokenize"):
            toks = body.get("tokens", [])
            self._json(200, {"prompt": TOKENIZER.decode(toks, skip_special_tokens=True)})
        else:
            self._json(404, {"error": "not found"})


MODEL_NAME = "model"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    MODEL_NAME = a.model
    load(a.model)
    print(f"mini_openai_server: {a.model} loaded on :{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
