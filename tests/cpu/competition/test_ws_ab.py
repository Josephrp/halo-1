"""CPU tests for the ws_ab held-out A/B harness (pure parts; torch parts are lazy)."""

from __future__ import annotations

import json
import math

from competition.ws_ab import (
    ab_table,
    checkpoint_bytes,
    emit_prompt,
    parse_payload,
    payload_bytes,
    payload_rel_err,
    select_block_indices,
    summarize,
    valid_payload,
)


def test_block_selection_deterministic_and_disjoint():
    mats = [1_000_000, 500_000, 2_000_000]
    a = select_block_indices(3, mats, 10, seed=4242)
    b = select_block_indices(3, mats, 10, seed=4242)
    c = select_block_indices(3, mats, 10, seed=999)  # training seed
    assert a == b
    assert len(a) == 10
    assert set(a).isdisjoint(set(c))


def test_prompt_contains_values_and_config():
    p = emit_prompt([0.1, 0.2], bits=4, block=64, pin=True)
    assert "bits=4" in p and "[0.1, 0.2]" in p and "JSON" in p


def test_parse_payload_extracts_json_from_prose():
    text = 'Sure! Here you go:\n{"config": {"bits": 4}, "blocks": [{"scale": 1.0, "q": [1]}]}\nDone.'
    assert parse_payload(text)["blocks"][0]["q"] == [1]
    try:
        parse_payload("no json here")
        assert False
    except ValueError:
        pass


def test_payload_rel_err_exact_and_wrong():
    chunk = [float(i % 8) for i in range(256)]
    q = [int(round(v * 8)) for v in chunk]  # within int4 range [-8, 7]? 7*8=56 too big; use scale
    # build a payload that decodes exactly: scale = 1/8, q = round(v*8) but clip to [-8,7]
    q = [max(-8, min(7, int(round(v * 8)))) for v in chunk]
    # recompute chunk to match exactly
    chunk2 = [qq / 8.0 for qq in q]
    payload = {"config": {"bits": 4}, "blocks": [{"scale": 1 / 8.0, "q": q}]}
    rel = payload_rel_err(payload, chunk2, 4)
    assert rel < 1e-9
    ok, rel2 = valid_payload(payload, [v + 1.0 for v in chunk2], 4)
    assert not ok and rel2 > 1e-3
    # wrong length -> inf
    assert payload_rel_err({"blocks": [{"scale": 1.0, "q": [1]}]}, chunk2, 4) == math.inf
    # out-of-range q -> inf
    bad = {"blocks": [{"scale": 1.0, "q": [100] * 256}]}
    assert payload_rel_err(bad, chunk2, 4) == math.inf


def test_byte_accounting():
    payload = {"config": {"bits": 4, "block": 64}, "blocks": [{"scale": 0.1, "q": list(range(256))}]}
    assert payload_bytes(payload) == 256 + 4 + len(json.dumps({"bits": 4, "block": 64}))
    assert checkpoint_bytes(1_000_000, 4) == 1_000_000 + math.ceil(1_000_000 / 64) * 4 + 4096


def test_summarize_rates():
    chunk = [0.0] * 256
    good = {"block_id": "a", "seed": 1, "chunk": chunk,
            "payload": {"blocks": [{"scale": 1.0, "q": [0] * 256}]}}
    bad = {"block_id": "b", "seed": 1, "chunk": [1.0] * 256,
           "payload": {"blocks": [{"scale": 1.0, "q": [0] * 256}]}}
    s = summarize([good, bad], 4)
    assert s["n_blocks"] == 2 and s["valid_rate"] == 0.5 and s["rel_err"] > 0


def test_ab_table_renders():
    t = ab_table([{"emitter": "base", "valid_rate": 0.0, "rel_err": "inf", "total_bytes": 0, "ppl": 3.61, "ppl_delta": 0.0}])
    assert t.startswith("| emitter") and "base" in t
