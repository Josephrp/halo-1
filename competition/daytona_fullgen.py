"""Full-model weight generation: run the F (weight-bit writer) arm over EVERY block of a
model, not just 24 sampled ones, then materialize a complete generated model.

  # enumerate + generate one shard (deterministic; shards partition all blocks by index mod N)
  python -m competition.daytona_fullgen gen --base OpenLLM-France/Luciole-1B-Instruct-1.1 \
      --adapter-repo Tonic/halo-ws-f-sft-luciole1b --shard 0 --nshards 8 --batch 16 \
      --repo Tonic/halo-full-luciole1b --prefix full_0 [--max-blocks 32]

  # materialize the full generated model (optionally on top of the merged W adapter)
  python -m competition.daytona_fullgen matfull --base OpenLLM-France/Luciole-1B-Instruct-1.1 \
      --repo Tonic/halo-full-luciole1b --prefix full --nshards 8 \
      --w-adapter Tonic/halo-kernel-w-sft-luciole1b --out Tonic/halo-full-luciole1b

Block schema matches competition.ws_ab / daytona_jobs.fab exactly: block_id = "<tensor>:<flat_offset>",
chunk = 256 real float32 values, payload = {"config":..., "blocks":[{"scale":s,"q":[...]}]} (64 per block).
Eligible tensors: any 2-D with min dim >= 256, any 1-D with len >= 256 (norms included), and
4-D uint8 *_blocks with a *_scales sibling (MXFP4), same as ws_ab.freeze_blocks.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

log = logging.getLogger("fullgen")
CHUNK = 256
BITS, BLOCK, PIN = 4, 64, True


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file, list_repo_files
    return HfApi(), hf_hub_download, upload_file, list_repo_files


def enumerate_blocks(base: str, skip_embed: bool = False) -> list[dict]:
    """Deterministic full block list over the checkpoint's safetensors headers."""
    import os
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    snap = snapshot_download(base, token=os.environ.get("HF_TOKEN") or None)
    mats = []
    for f in sorted(Path(snap).glob("*.safetensors")):
        with safe_open(str(f), framework="np") as sf:
            names = set(sf.keys())
            for name in sorted(names):
                if skip_embed and ("embed_tokens" in name or name == "lm_head.weight"):
                    continue
                sl = sf.get_slice(name)
                shape = tuple(sl.get_shape())
                dtype = str(sl.get_dtype())
                if len(shape) == 2 and min(shape) >= CHUNK:
                    mats.append({"name": name, "n": shape[0] * shape[1], "file": str(f), "kind": "dense"})
                elif len(shape) == 1 and shape[0] >= CHUNK:
                    mats.append({"name": name, "n": shape[0], "file": str(f), "kind": "dense"})
                elif (len(shape) == 4 and dtype in ("U8", "UINT8") and name.endswith("_blocks")
                      and name.replace("_blocks", "_scales") in names):
                    lead = 1
                    for d in shape[:-2]:
                        lead *= d
                    mats.append({"name": name, "n": lead * shape[-2] * shape[-1] * 2, "file": str(f), "kind": "mxfp4"})
    blocks = []
    for m in mats:
        step = 32 if m["kind"] == "mxfp4" else CHUNK  # mxfp4 offsets must stay 32-aligned
        for off in range(0, max(0, m["n"] - CHUNK), step):
            blocks.append({"block_id": f"{m['name']}:{off}", "name": m["name"], "off": off,
                           "file": m["file"], "kind": m["kind"]})
    blocks.sort(key=lambda b: b["block_id"])
    return blocks


def _load_chunks(blocks: list[dict]) -> dict[str, list]:
    """Read the real float32 chunk values for the given blocks (per-file cache)."""
    import torch
    from safetensors import safe_open
    cache: dict[str, dict] = {}
    out = {}
    for b in blocks:
        if b["block_id"] in out:
            continue
        if b["file"] not in cache:
            sf = safe_open(b["file"], framework="pt")
            cache[b["file"]] = {"sf": sf, "tensors": {}}
        ent = cache[b["file"]]
        if b["name"] not in ent["tensors"]:
            ent["tensors"][b["name"]] = ent["sf"].get_tensor(b["name"]).float()
        t = ent["tensors"][b["name"]].reshape(-1).cpu().numpy()
        out[b["block_id"]] = t[b["off"]: b["off"] + CHUNK].tolist()
    return out


def gen(base: str, adapter_repo: str, shard: int, nshards: int, batch: int, repo: str,
        prefix: str, max_blocks: int = -1, max_new_tokens: int = 2048, subfolder: str = "",
        prompt_mode: str = "values", skip_embed: bool = False, name_filter: str = "",
        host_base: str = "") -> dict:
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from competition.ws_ab import emit_prompt, parse_payload

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api, _, upload_file, _ = _hf()
    api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)

    all_blocks = enumerate_blocks(base, skip_embed=skip_embed)
    if name_filter:
        all_blocks = [b for b in all_blocks if name_filter in b["name"]]
    blocks = all_blocks[shard::nshards]
    if max_blocks > 0:
        blocks = blocks[:max_blocks]
    log.info("gen %s shard %d/%d: %d/%d blocks", prefix, shard, nshards, len(blocks), len(all_blocks))

    # resume
    _, hf_hub_download, _, list_repo_files = _hf()
    done: set[str] = set()
    partial_name = f"{prefix}_emitted.jsonl"
    out_path = Path(f"/tmp/{partial_name}")
    existing_lines = ""
    try:
        p = hf_hub_download(repo, partial_name, repo_type="dataset")
        existing_lines = Path(p).read_text(encoding="utf-8")
        for line in existing_lines.splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("payload") is not None:  # unparsed rows are re-generated
                    done.add(r["block_id"])
        log.info("resumed %d blocks", len(done))
    except Exception:
        pass
    todo = [b for b in blocks if b["block_id"] not in done]
    if max_blocks > 0 and not done:
        todo = todo[:max_blocks]

    chunks = _load_chunks(todo) if prompt_mode in ("values", "hex", "short", "stats") else {}
    # chunks are in RAM now; free the target checkpoint's snapshot to avoid filling the pod disk
    # (host writer model + target snapshot together OOM the disk on small-root pods)
    try:
        import shutil
        from huggingface_hub import try_to_load_from_cache
        snap_root = os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        for d in Path(snap_root).glob("models--*"):
            if base.replace("/", "--") in d.name:
                shutil.rmtree(d, ignore_errors=True)
                log.info("freed snapshot cache %s", d.name)
    except Exception as e:
        log.info("cache cleanup skipped: %s", e)
    host = host_base or base  # the writer LoRA is hosted on host_base (e.g. Qwen3-4B), not the target checkpoint
    tok = AutoTokenizer.from_pretrained(host)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(host, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter_repo:
        model = PeftModel.from_pretrained(model, adapter_repo, subfolder=subfolder or None)
    model.eval()

    out_path = Path(f"/tmp/{partial_name}")
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write(existing_lines)  # keep already-uploaded rows so re-uploads never lose them
    n_done = len(done)
    with out_path.open("a", encoding="utf-8") as fh:
        def make_prompt(b):
            NL = chr(10)
            if prompt_mode == "hex":
                import numpy as np
                hx = "".join(np.float16(v).view(np.uint16).tobytes().hex() for v in chunks[b["block_id"]])
                return ("You are a weight-space encoder. The 256 float32 values of weight block "
                        + b["block_id"] + " are given as float16 hex (4 chars/value, big-endian), in order:" + NL
                        + hx + NL
                        + "Quantize them with config bits=%d, block=%d, pin=%s. Reply with ONLY a JSON "
                        'payload {"config": {...}, "blocks": [{"scale": s, "q": [...]}]} covering all 256 values in order.' % (BITS, BLOCK, PIN))
            if prompt_mode == "short":
                vals = json.dumps([round(v, 5) for v in chunks[b["block_id"]]])
                return ("You are a weight-space encoder. Quantize the following 256 float32 values with config "
                        "bits=%d, block=%d, pin=%s. Reply with ONLY a JSON payload "
                        '{"config": {...}, "blocks": [{"scale": s, "q": [...]}]} covering all 256 values in order.' % (BITS, BLOCK, PIN)
                        + NL + "VALUES:" + NL + vals)
            if prompt_mode == "stats":
                import numpy as np
                arr = np.asarray(chunks[b["block_id"]], dtype=np.float32)
                return ("You are a weight-space encoder. Weight block " + b["block_id"]
                        + " has 256 float32 values with mean=%.6g, max_abs=%.6g, std=%.6g. "
                        "Quantize them with config bits=%d, block=%d, pin=%s. Reply with ONLY a JSON "
                        'payload {"config": {...}, "blocks": [{"scale": s, "q": [...]}]} covering all 256 values in order.' % (float(arr.mean()), float(np.abs(arr).max()), float(arr.std()), BITS, BLOCK, PIN))
            if prompt_mode == "fixed":
                return ("You are a weight-space encoder. Emit the 4-bit quantized payload for weight block "
                        + b["block_id"] + " with config bits=%d, block=%d, pin=%s. Reply with ONLY a JSON "
                        'payload {"config": {...}, "blocks": [{"scale": s, "q": [...]}]} covering 256 values in order.' % (BITS, BLOCK, PIN))
            return emit_prompt(chunks[b["block_id"]], BITS, BLOCK, PIN)
        for i in range(0, len(todo), batch):
            grp = todo[i: i + batch]
            prompts = [make_prompt(b) for b in grp]
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for p in prompts]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                outs = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=tok.pad_token_id)
            for b, o in zip(grp, outs):
                text = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                try:
                    payload = parse_payload(text)
                    row = {"block_id": b["block_id"], "payload": payload}
                except Exception:
                    row = {"block_id": b["block_id"], "payload": None, "raw": text[-20000:]}
                fh.write(json.dumps(row) + "\n")
            n_done += len(grp)
            fh.flush()
            if n_done % 400 < batch:
                try:
                    upload_file(path_or_fileobj=out_path.read_bytes(), path_in_repo=partial_name,
                                repo_id=repo, repo_type="dataset",
                                commit_message=f"{prefix} {n_done}/{len(blocks)}")
                except Exception as e:
                    log.warning("partial upload failed: %s", e)
            log.info("shard %d: %d/%d blocks (%.1f blocks/s)", shard, n_done, len(blocks),
                     n_done / max(1e-6, __import__("time").time() - gen.t0) if hasattr(gen, "t0") else 0.0)
    import time
    summary = {"prefix": prefix, "shard": shard, "nshards": nshards, "n_blocks": len(blocks),
               "n_done": n_done, "batch": batch, "base": base, "adapter": adapter_repo}
    upload_file(path_or_fileobj=out_path.read_bytes(), path_in_repo=partial_name,
                repo_id=repo, repo_type="dataset", commit_message=f"{prefix} final {n_done}/{len(blocks)}")
    upload_file(path_or_fileobj=json.dumps(summary, indent=1).encode(),
                path_in_repo=f"{prefix}_summary.json", repo_id=repo, repo_type="dataset",
                commit_message=f"{prefix} summary")
    log.info("done %s: %d/%d", prefix, n_done, len(blocks))
    return summary


def matfull(base: str, repo: str, prefix: str, nshards: int, w_adapter: str, out_repo: str, w_subfolder: str = "", bits: int = 0) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from competition.ws_ab import parse_payload, payload_rel_err

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api, hf_hub_download, upload_file, list_repo_files = _hf()

    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.startswith(prefix) and f.endswith("_emitted.jsonl")]
    log.info("matfull: %d shard files in %s", len(files), repo)
    decoded: dict[str, tuple[str, int, list, float]] = {}
    n_rows = n_parsed = 0
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_rows += 1
            r = json.loads(line)
            bid = r["block_id"]
            pl = r.get("payload")
            if pl is None and r.get("raw"):
                try:
                    pl = parse_payload(r["raw"])
                except Exception:
                    pl = None
            if pl is None:
                continue
            n_parsed += 1
            name, off = bid.rsplit(":", 1)
            decoded[bid] = (name, int(off), pl)
    log.info("matfull: %d rows, %d parsed payloads, %d unique blocks", n_rows, n_parsed, len(decoded))

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    if w_adapter:
        model = PeftModel.from_pretrained(model, w_adapter, subfolder=w_subfolder or None)
        model = model.merge_and_unload()
        log.info("merged W adapter %s", w_adapter)
    sd = model.state_dict()
    n_written = 0
    used: dict[str, dict[int, dict]] = {}
    for bid, (name, off, pl) in decoded.items():
        if name not in sd:
            continue
        flat = sd[name].reshape(-1)
        q_all = [q for b in pl.get("blocks", []) for q in b.get("q", [])]
        scales = [b.get("scale", 1.0) for b in pl.get("blocks", [])]
        if len(q_all) != CHUNK:
            continue
        used.setdefault(name, {})[off] = pl
        vals = []
        bi = 0
        for s in scales:
            vals.extend(q * s for q in q_all[bi: bi + BLOCK])
            bi += BLOCK
        arr = torch.tensor(vals[:CHUNK], dtype=torch.float32)
        flat[off: off + CHUNK] = arr.to(flat.dtype)
        n_written += 1
    log.info("matfull: wrote %d/%d blocks", n_written, len(decoded))

    out_dir = Path("/tmp/matfull")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    # functional check: chunked ppl vs base on a fixed holdout text
    import urllib.request
    hold = "The quick brown fox jumps over the lazy dog. " * 200
    ids = tok(hold, return_tensors="pt").input_ids.cuda()

    def chunked_ppl(m):
        n, chunk = ids.shape[1], 512
        losses = []
        with torch.no_grad():
            for s in range(0, n - 1, chunk):
                seg = ids[:, s: min(s + chunk + 1, n)]
                out = m(seg)
                tl = torch.nn.functional.cross_entropy(
                    out.logits[:, :-1].reshape(-1, out.logits.size(-1)), seg[:, 1:].reshape(-1))
                losses.append(float(tl) * (seg.shape[1] - 1))
        return math.exp(sum(losses) / max(1, sum(min(chunk, n - 1 - s) for s in range(0, n - 1, chunk))))

    base_model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    ppl_full, ppl_base = chunked_ppl(model), chunked_ppl(base_model)
    del base_model
    torch.cuda.empty_cache()
    log.info("ppl full=%.4f base=%.4f ratio=%.5f", ppl_full, ppl_base, ppl_full / ppl_base)

    api.create_repo(repo_id=out_repo, repo_type="model", exist_ok=True)
    if not bits:
        try:
            model.push_to_hub(out_repo, safe_serialization=True)
        except TypeError:
            # older huggingface_hub: push_to_hub() has no safe_serialization kwarg
            model.push_to_hub(out_repo)
        tok.push_to_hub(out_repo)
    upload_file(path_or_fileobj=json.dumps({"n_blocks_written": n_written, "n_unique": len(decoded),
                                            "ppl_full": ppl_full, "ppl_base": ppl_base,
                                            "ppl_ratio": ppl_full / ppl_base, "base": base,
                                            "w_adapter": w_adapter}, indent=1).encode(),
                path_in_repo="fullgen_summary.json", repo_id=out_repo,
                commit_message="fullgen summary")
    log.info("pushed %s", out_repo)
    result = {"n_written": n_written, "ppl_ratio": ppl_full / ppl_base}
    if bits:
        # Publish an int{bits} artifact. When bits == the emitter's payload bits (4),
        # assemble the codes DIRECTLY from the generated payloads (no dequant->requant
        # round trip): tensors fully covered by payloads keep their original int4 codes
        # and scales at the payload block size; anything not covered is fake-quantized
        # from the float weights at the same block size. Then publish a bf16-dequantized
        # copy for the eval harnesses.
        import numpy as np
        from competition.wsgen import quantize_block_codes
        from safetensors.torch import save_file as _save_file
        use_raw = (bits == BITS)
        qblock = BLOCK if use_raw else 256
        # per-tensor payload coverage: name -> {offset: payload}
        # Per quant-block assembly: start from fake-quantizing the float weights at
        # the payload block size, then overwrite every block covered by a generated
        # payload with the ORIGINAL emitted codes+scale. Generated regions keep their
        # exact int4 codes; base-weight regions are fake-quantized at the same grid.
        codes: dict = {}
        meta: dict = {}
        n_raw = 0
        for name, t in model.state_dict().items():
            if not t.is_floating_point():
                continue
            w = t.detach().to("cpu", torch.float32).numpy()
            qs, scales = quantize_block_codes(w, bits=bits, block=qblock, pin=True)
            flat_q = [q for block in qs for q in block]
            scales = list(scales)
            for o, pl in (used.get(name, {}) if use_raw else {}).items():
                for j, b in enumerate(pl.get("blocks", [])):
                    bi = o // qblock + j
                    if bi * qblock + len(b.get("q", [])) <= len(flat_q):
                        flat_q[bi * qblock: bi * qblock + len(b["q"])] = b["q"]
                        scales[bi] = b.get("scale", 1.0)
                        n_raw += 1
            codes[name] = torch.tensor(flat_q, dtype=torch.int8).reshape(t.shape)
            meta[name] = scales
        log.info("int%d artifact: %d quant-blocks from raw generated codes, block=%d",
                 bits, n_raw, qblock)
        api.create_repo(repo_id=out_repo, repo_type="model", exist_ok=True)
        qdir = Path(f"/tmp/matfull-i{bits}"); qdir.mkdir(parents=True, exist_ok=True)
        _save_file(codes, str(qdir / "model.safetensors"))
        (qdir / "quant_meta.json").write_text(json.dumps({"bits": bits, "block": qblock, "pin": True, "scales": meta}))
        model.config.to_json_file(str(qdir / "config.json"))
        tok.save_pretrained(str(qdir))
        api.upload_folder(folder_path=str(qdir), repo_id=out_repo, repo_type="model",
                          commit_message=f"int{bits} artifact (codes + quant_meta"
                                         + (", raw generated codes" if use_raw else ", fake-quantized") + ")")
        with torch.no_grad():
            for name, t in model.state_dict().items():
                if name not in codes:
                    continue
                scales = meta[name]
                q = codes[name].to(torch.float32).reshape(-1).numpy()
                dq = np.empty_like(q)
                for i, start in enumerate(range(0, q.shape[0], qblock)):
                    dq[start: start + qblock] = q[start: start + qblock] * scales[i]
                t.copy_(torch.tensor(dq.reshape(t.shape)).to(t.dtype))
        dq_repo = out_repo + "-dq"
        api.create_repo(repo_id=dq_repo, repo_type="model", exist_ok=True)
        try:
            model.push_to_hub(dq_repo, safe_serialization=True)
        except TypeError:
            model.push_to_hub(dq_repo)
        tok.push_to_hub(dq_repo)
        upload_file(path_or_fileobj=json.dumps({"n_blocks_written": n_written, "int%d" % bits: True,
                                                "ppl_ratio": ppl_full / ppl_base, "base": base}).encode(),
                    path_in_repo="fullgen_summary.json", repo_id=dq_repo,
                    commit_message=f"int{bits}-dequantized full model summary")
        log.info("pushed int%d artifact %s and dequantized %s", bits, out_repo, dq_repo)
        result["int%d_repo" % bits] = out_repo
        result["dequant_repo"] = dq_repo
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--base", required=True)
    g.add_argument("--adapter-repo", default="")
    g.add_argument("--shard", type=int, required=True)
    g.add_argument("--nshards", type=int, required=True)
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--repo", required=True)
    g.add_argument("--prefix", required=True)
    g.add_argument("--max-blocks", type=int, default=-1)
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.add_argument("--subfolder", default="")
    g.add_argument("--prompt-mode", default="values", choices=["values", "hex", "short", "stats", "fixed"])
    g.add_argument("--skip-embed", action="store_true")
    g.add_argument("--name-filter", default="", help="only blocks whose tensor name contains this substring (e.g. language_model)")
    g.add_argument("--host-base", default="", help="model that hosts the writer LoRA (default: --base)")
    g.add_argument("--wait-minutes", type=int, default=0, help="accepted for fleet waiter gating; unused")
    m = sub.add_parser("matfull")
    m.add_argument("--base", required=True)
    m.add_argument("--repo", required=True)
    m.add_argument("--prefix", default="full")
    m.add_argument("--nshards", type=int, default=1)
    m.add_argument("--w-adapter", default="")
    m.add_argument("--w-subfolder", default="")
    m.add_argument("--int4", action="store_true", help="shorthand for --bits 4")
    m.add_argument("--bits", type=int, default=0, help="also publish an intN fake-quantized artifact + dequantized eval copy")
    m.add_argument("--out", required=True)
    m.add_argument("--wait-minutes", type=int, default=0, help="accepted for fleet waiter gating; unused")
    a = ap.parse_args()
    import time
    gen.t0 = time.time()
    if a.cmd == "gen":
        print(json.dumps(gen(a.base, a.adapter_repo, a.shard, a.nshards, a.batch, a.repo, a.prefix,
                             a.max_blocks, a.max_new_tokens, a.subfolder, a.prompt_mode, a.skip_embed,
                             a.name_filter, a.host_base), indent=1))
    else:
        print(json.dumps(matfull(a.base, a.repo, a.prefix, a.nshards, a.w_adapter, a.out, a.w_subfolder, bits=(4 if a.int4 else a.bits)), indent=1))


if __name__ == "__main__":
    main()
