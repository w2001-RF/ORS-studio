import json

import httpx
import pytest

from ors.agent import ORAgent
from ors.jobs import JobManager
from ors.llm import (AnthropicAdapter, CloudflareAdapter, GroqAdapter, LLMError, Message, MockAdapter,
                     OllamaAdapter, create_llm, extract_json)


@pytest.fixture
def jm(tmp_path):
    return JobManager(storage_dir=tmp_path)


def test_job_progress_metrics_and_persistence(jm, tmp_path):
    jid = jm.submit("genetic_algorithm", {"sense": "min", "objective": "(x-3)**2", "generations": 40,
                                          "variables": [{"name": "x", "low": -10, "up": 10}]})
    j = jm.wait(jid, timeout=30)
    assert j.status == "completed" and j.progress == 100
    assert len(j.metrics) == 40 and "best_fitness" in j.metrics[-1]
    assert abs(j.result["solution"]["x"] - 3) < 0.05
    again = JobManager(storage_dir=tmp_path)  # history reload
    assert again.get(jid).status == "completed"


def test_get_is_a_stable_snapshot_while_running(jm):
    import time

    import pandas as pd
    jid = jm.submit("genetic_algorithm", {"sense": "min", "objective": "(x-3)**2 + (y+1)**2", "generations": 600,
                                          "population": 20, "variables": [{"name": "x", "low": -10, "up": 10},
                                                                          {"name": "y", "low": -10, "up": 10}]})
    while (j := jm.get(jid)).status not in ("completed", "failed"):
        n = len(j.metrics)
        if n:
            df = pd.DataFrame(j.metrics)  # raised "Length of values does not match index" on the live list
            assert len(df) == n == len(j.metrics)
        time.sleep(0.002)
    assert j.status == "completed"


def test_job_cancel(jm):
    jid = jm.submit("tsp", {"coordinates": [{"name": str(i), "x": i * 7 % 13, "y": i * 5 % 11} for i in range(40)],
                            "method": "heuristic", "iterations": 5_000_000})
    import time
    while jm.get(jid).status == "queued":
        time.sleep(0.01)
    assert jm.cancel(jid)
    assert jm.wait(jid, timeout=30).status == "cancelled"


def test_submit_rejects_bad_input(jm):
    with pytest.raises(ValueError):
        jm.submit("assignment", {"cost_matrix": "nope"})


# -------------------------------------------------------------- agent loop
PROBLEM = "Factory: product A profit 30, B profit 50. A uses 1h, B 2h; 40h available. A uses 3kg, B 2kg; 90kg."
GOOD_INPUT = {"sense": "max", "variables": [{"name": "xA"}, {"name": "xB"}], "objective": {"xA": 30, "xB": 50},
              "constraints": [{"name": "hours", "coefs": {"xA": 1, "xB": 2}, "sense": "<=", "rhs": 40},
                              {"name": "material", "coefs": {"xA": 3, "xB": 2}, "sense": "<=", "rhs": 90}]}


def scripted():
    state = {"model_calls": 0}

    def respond(msgs, json_mode):
        sys = msgs[0].content
        if sys.startswith("You are a senior Operations Research (Recherche"):
            return json.dumps({"needs_clarification": False, "questions": [], "problem_class": "LP",
                               "algorithm": "linear_programming", "algorithm_rationale": "continuous, linear",
                               "alternatives": [{"algorithm": "simplex", "reason": "didactic"}]})
        if "modeller" in sys:
            state["model_calls"] += 1
            bad = dict(GOOD_INPUT, objective={"xA": 30, "xC": 50})  # first answer has a typo -> repair
            si = bad if state["model_calls"] == 1 else GOOD_INPUT
            return "Here you go:\n```json\n" + json.dumps({
                "title": "Product mix", "summary": "max profit", "decision_variables": [
                    {"symbol": "xA", "description": "units of A"}, {"symbol": "xB", "description": "units of B"}],
                "objective": "Max Z = 30xA + 50xB", "constraints": ["xA + 2xB <= 40", "3xA + 2xB <= 90"],
                "latex": "\\max Z = 30x_A + 50x_B", "assumptions": [], "method_description": "HiGHS",
                "solver_input": si}) + "\n```"
        return "Produce 25 A and 7.5 B for a profit of 1125."
    return MockAdapter(respond), state


def test_agent_full_loop_with_repair(jm):
    llm, state = scripted()
    agent = ORAgent(llm, llm, jm)
    f, jid = agent.solve(PROBLEM)
    assert f.algorithm == "linear_programming" and f.valid and f.repairs == 1 and state["model_calls"] == 2
    j = jm.wait(jid, timeout=10)
    assert j.status == "completed" and abs(j.result["objective"] - 1125) < 1e-6
    assert j.formulation["objective"].startswith("Max Z")
    assert "1125" in agent.explain(j) and jm.get(jid).explanation


def test_agent_clarification(jm):
    llm = MockAdapter(lambda m, j: json.dumps({"needs_clarification": True, "questions": ["What are the costs?"],
                                               "algorithm": None}))
    f, jid = ORAgent(llm, llm, jm).solve("optimise my shipping")
    assert f.needs_clarification and jid is None and f.questions


# -------------------------------------------------------------- adapters (HTTP mocked)
class FakeResp:
    def __init__(self, code, payload):
        self.status_code, self._p, self.headers, self.text = code, payload, {}, json.dumps(payload)

    def json(self):
        return self._p


def test_adapters_wire_formats(monkeypatch):
    sent = []

    def fake_post(url, headers, json, timeout):
        sent.append((url, headers, json))
        if "anthropic" in url:
            return FakeResp(200, {"content": [{"type": "text", "text": "hi-a"}]})
        if "/api/chat" in url:
            return FakeResp(200, {"message": {"content": "hi-o"}})
        return FakeResp(200, {"choices": [{"message": {"content": "hi-oai"}}], "usage": {}})

    monkeypatch.setattr(httpx, "post", fake_post)
    msgs = [Message("system", "S"), Message("user", "U")]
    assert GroqAdapter("k").chat(msgs, json_mode=True).text == "hi-oai"
    assert sent[-1][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert sent[-1][2]["response_format"] == {"type": "json_object"}
    CloudflareAdapter("acc", "tok").chat(msgs)
    assert sent[-1][0].endswith("/accounts/acc/ai/v1/chat/completions")
    assert sent[-1][2]["model"].startswith("@cf/meta/llama")
    assert AnthropicAdapter("k").chat(msgs).text == "hi-a"
    assert sent[-1][2]["system"] == "S" and sent[-1][2]["messages"] == [{"role": "user", "content": "U"}]
    assert sent[-1][1]["anthropic-version"]
    assert OllamaAdapter().chat(msgs, json_mode=True).text == "hi-o"
    assert sent[-1][2]["format"] == "json"
    assert create_llm("openai", api_key="k").chat(msgs).text == "hi-oai"


def test_retry_on_429(monkeypatch):
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append(1)
        return FakeResp(429, {}) if len(calls) < 2 else FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert GroqAdapter("k").chat([Message("user", "x")]).text == "ok" and len(calls) == 2


def test_missing_key_and_json_extraction():
    with pytest.raises(LLMError):
        GroqAdapter("")
    assert extract_json('blah {"a": 1} blah') == {"a": 1}
    with pytest.raises(LLMError):
        extract_json("no json here")


# ---- Cloudflare fallback ----------------------------------------------------
from ors.llm import factory


@pytest.fixture
def no_cloudflare(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def test_cloudflare_without_keys_prefers_ollama(no_cloudflare, monkeypatch):
    monkeypatch.setattr(factory, "ollama_available", lambda *a, **k: True)
    llm = create_llm("cloudflare", model="@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    assert isinstance(llm, OllamaAdapter) and not llm.model.startswith("@cf/")
    assert "fallback from cloudflare" in llm.describe()


def test_cloudflare_without_keys_uses_groq_last(no_cloudflare, monkeypatch):
    monkeypatch.setattr(factory, "ollama_available", lambda *a, **k: False)
    llm = create_llm("cloudflare")
    assert isinstance(llm, GroqAdapter) and llm.fallback_from == "cloudflare"


def test_cloudflare_no_fallback_available(no_cloudflare, monkeypatch):
    monkeypatch.setattr(factory, "ollama_available", lambda *a, **k: False)
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(LLMError, match="fallback failed"):
        create_llm("cloudflare")


def test_cloudflare_with_keys_is_kept(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    llm = create_llm("cloudflare")
    assert isinstance(llm, CloudflareAdapter) and llm.fallback_from is None


def test_ollama_available_checks_model(monkeypatch):
    class R:
        def raise_for_status(self): pass
        def json(self): return {"models": [{"name": "llama3.1:latest"}]}
    monkeypatch.setattr(factory.httpx, "get", lambda *a, **k: R())
    assert factory.ollama_available(model="llama3.1")
    assert not factory.ollama_available(model="qwen2.5")

    def down(*a, **k): raise httpx.ConnectError("refused")
    monkeypatch.setattr(factory.httpx, "get", down)
    assert not factory.ollama_available()
