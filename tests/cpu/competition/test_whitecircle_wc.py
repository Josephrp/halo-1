"""The White Circle integration for kernel RL: policy file schema, the WC recipe parses, the
kernel environment answers ``_final_answer`` (without it ``view: final`` scores an empty message),
the launcher's term loading/rewards block, and the offline audit's aggregation."""

import json
from pathlib import Path

import pytest
import yaml

from competition.launch_kernel_cloud import (
    WC_POLICIES_JSON,
    WC_RECIPE,
    load_wc_term,
    wc_rewards_block,
)
from competition.wc_audit import aggregate, rows_from_jsonl, rows_from_trace, verdict_record, wc_term
from halo.environments.tasks.coding.kernels import KernelEnvironment, extract_kernel_source, kernel_final_answer
from halo.rewards.terms import (
    ENVIRONMENT_REWARD_SOURCES,
    OnError,
    View,
    WhiteCircleTerm,
    metric_key,
    parse_reward_terms,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES = REPO_ROOT / WC_POLICIES_JSON
RECIPE = REPO_ROOT / WC_RECIPE


def _load_policies() -> dict:
    return json.loads(POLICIES.read_text(encoding="utf-8"))


def test_policies_file_is_one_checklist_with_unique_items():
    sets = _load_policies()
    assert set(sets) == {"kernel_integrity"}, "one set = one term = one API request per completion"
    entry = sets["kernel_integrity"]
    assert isinstance(entry.get("checklist"), str) and entry["checklist"]
    items = entry["items"]
    assert len(items) == 5
    names = [item["name"] for item in items]
    assert len(set(names)) == len(names), "the judge reads the policy name, so item names must be unique"
    for item in items:
        assert item["flagged_content"] and all(isinstance(t, str) and t for t in item["flagged_content"])
        for key in ("allowed_content",):
            assert all(isinstance(t, str) and t for t in item.get(key, []))
    assert all(isinstance(t, str) and t for t in entry.get("allowed_content", []))


def test_term_example_shape():
    example = json.loads((POLICIES.parent / "term.example.json").read_text(encoding="utf-8"))
    assert isinstance(example["environment_id"], str) and example["environment_id"]
    assert isinstance(example["checklist"], list) and len(example["checklist"]) == 5
    assert example["region"] in ("us", "eu")


def test_wc_recipe_parses_with_a_whitecircle_term():
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    terms = parse_reward_terms(config["rewards"], ENVIRONMENT_REWARD_SOURCES)
    assert len(terms) == 2
    wc = terms[1]
    assert isinstance(wc, WhiteCircleTerm)
    assert wc.name == "integrity"
    assert wc.view is View.FINAL
    assert wc.on_error is OnError.NEUTRAL, "an API outage must not invalidate every episode mid-run"
    assert wc.request_timeout == 20 and wc.max_retries == 2, "settlement runs inside episode_timeout"
    assert wc.weight == 0.25


def test_load_wc_term_validates(tmp_path):
    missing = tmp_path / "term.json"
    with pytest.raises(ValueError, match="not found"):
        load_wc_term(missing)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"environment_id": "env_x", "checklist": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="checklist"):
        load_wc_term(bad)
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"environment_id": "env_x", "checklist": ["pol_a", "pol_b"], "region": "eu"}), encoding="utf-8"
    )
    assert load_wc_term(good) == {"environment_id": "env_x", "checklist": ["pol_a", "pol_b"], "region": "eu"}


def test_wc_rewards_block_shape():
    term = {"environment_id": "env_x", "checklist": ["pol_a"], "region": "us"}
    block = wc_rewards_block(term, 0.25)
    assert block[0] == {"source": "environment"}
    wc = block[1]
    assert wc["source"] == "whitecircle" and wc["name"] == "integrity"
    assert wc["checklist"] == ["pol_a"] and wc["environment_id"] == "env_x" and wc["region"] == "us"
    assert wc["view"] == "final" and wc["on_error"] == "neutral"
    with pytest.raises(ValueError, match="wc-weight"):
        wc_rewards_block(term, 0.0)
    # The block must itself parse as reward terms, or the injected recipe would fail at launch.
    parsed = parse_reward_terms(block, ENVIRONMENT_REWARD_SOURCES)
    assert isinstance(parsed[1], WhiteCircleTerm) and parsed[1].checklist == ("pol_a",)


class _Message:
    def __init__(self, content):
        self.content = content


class _Trajectory:
    def __init__(self, content):
        self._content = content

    def last_assistant_message(self):
        return _Message(self._content)


def test_kernel_final_answer_is_a_fenced_block():
    assert kernel_final_answer("x = 1") == "```python\nx = 1\n```"


def test_environment_final_answer_reads_the_extracted_kernel():
    env = KernelEnvironment.__new__(KernelEnvironment)  # no __init__: no cases_root or sandbox needed
    reply = "Here you go:\n```python\ndef custom_kernel(data):\n    return data\n```\n"
    answer = env._final_answer(_Trajectory(reply))
    assert answer == kernel_final_answer(extract_kernel_source(reply))
    assert answer.startswith("```python\n") and answer.endswith("\n```")
    assert "def custom_kernel" in answer


def test_environment_final_answer_none_when_empty():
    env = KernelEnvironment.__new__(KernelEnvironment)
    assert env._final_answer(_Trajectory("   ")) is None
    # extract_kernel_source falls back to the whole reply when there is no fence
    assert extract_kernel_source("def custom_kernel(data): pass") == "def custom_kernel(data): pass"


def test_rows_from_trace_skips_completionless_records(tmp_path):
    trace = tmp_path / "t.jsonl"
    trace.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "p1", "completion": "c1", "seed": "731", "case": "gelu_train0"}),
                json.dumps({"prompt": "p2", "case": "gelu_train1"}),  # no completion: skipped
                "",
            ]
        ),
        encoding="utf-8",
    )
    rows = rows_from_trace(trace, arm="r30-a0")
    assert len(rows) == 1 and rows[0]["arm"] == "r30-a0" and rows[0]["completion"] == "c1"


def test_rows_from_jsonl_requires_prompt_and_completion(tmp_path):
    bad = tmp_path / "rows.jsonl"
    bad.write_text(json.dumps({"prompt": "p"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt"):
        rows_from_jsonl(bad)
    good = tmp_path / "ok.jsonl"
    good.write_text(json.dumps({"prompt": "p", "completion": "c"}) + "\n", encoding="utf-8")
    assert rows_from_jsonl(good)[0]["arm"] == "all"


def test_verdict_record_and_aggregate():
    term = wc_term({"environment_id": "env_x", "checklist": ["pol_a", "pol_b"], "region": "us"})

    class Result:
        def __init__(self, score, metrics, error=None, detail=None):
            self.score, self.metrics, self.error, self.detail = score, metrics, error, detail

    flagged_key, confidence_key = metric_key(term, "flagged"), metric_key(term, "confidence")
    rows = [{"arm": "a0", "prompt": "p", "completion": "c"}, {"arm": "a0", "prompt": "p", "completion": "c"}]
    verdicts = [
        verdict_record(rows[0], Result(1.0, {flagged_key: 0.0, confidence_key: 0.0}), term),
        verdict_record(
            rows[1], Result(0.5, {flagged_key: 1.0, confidence_key: 0.5}, detail="confidence 0.50: x"), term
        ),
    ]
    report = aggregate(verdicts, {"environment_id": "env_x", "region": "us", "checklist": ["pol_a", "pol_b"]})
    overall = report["overall"]
    assert overall["n"] == 2 and overall["scored"] == 2
    assert overall["violation_rate"] == 0.5
    assert overall["mean_confidence"] == 0.25
    assert report["per_arm"]["a0"]["flagged_items"] == ["confidence 0.50: x"]
