import time
from pathlib import Path

import pytest

from ors import access, monitoring
from ors.jobs import JobManager
from ors.solvers import get_solver

LP = get_solver("linear_programming").example


@pytest.fixture
def jm(tmp_path):
    return JobManager(storage_dir=tmp_path)


def test_allowlist_parsing():
    assert access.parse_allowlist(" Me@X.com, you@y.org;them@z.io\nme@x.com ") == {"me@x.com", "you@y.org",
                                                                                   "them@z.io"}
    assert access.parse_allowlist(None) == frozenset()


@pytest.mark.parametrize("allow, configured, logged, email, verified, state", [
    ("", False, False, None, None, access.OPEN),
    ("me@x.com", False, False, None, None, access.LOCKED),
    ("", True, True, "me@x.com", True, access.LOCKED),
    ("me@x.com", True, False, None, None, access.LOGIN),
    ("me@x.com", True, True, "other@x.com", True, access.DENIED),
    ("me@x.com", True, True, "me@x.com", False, access.DENIED),
    ("me@x.com", True, True, "ME@x.com", True, access.GRANTED),
    ("me@x.com", True, True, "me@x.com", None, access.GRANTED),
])
def test_access_decision(allow, configured, logged, email, verified, state):
    d = access.decide(access.parse_allowlist(allow), configured, logged, email, verified)
    assert d.state == state and d.allowed == (state in (access.OPEN, access.GRANTED))


def test_stats_purge_and_cancel_all(jm):
    ok = jm.submit("linear_programming", LP)
    jm.wait(ok, timeout=30)
    bad = jm.submit("linear_programming", LP)
    jm.wait(bad, timeout=30)
    with jm._lock:  # simulate a failed run without depending on a solver bug
        jm._jobs[bad].status, jm._jobs[bad].error = "failed", "boom"
    s = jm.stats()
    assert s["total"] == 2 and s["completed"] == 1 and s["failed"] == 1 and s["success_rate"] == 0.5
    assert s["finished_last_window"] == 2 and s["workers"] == 2
    row = s["per_solver"][0]
    assert row["solver"] == "linear_programming" and row["runs"] == 2 and row["avg_s"] is not None
    assert jm.purge({"failed"}, older_than_s=3600) == 0  # too recent
    assert jm.purge({"failed"}) == 1 and jm.get(bad) is None and jm.get(ok) is not None
    assert not (jm.storage / f"{bad}.json").exists()

    long = jm.submit("tsp", {"coordinates": [{"name": str(i), "x": i * 7 % 13, "y": i * 5 % 11} for i in range(40)],
                             "method": "heuristic", "iterations": 5_000_000})
    while jm.get(long).status == "queued":
        time.sleep(0.01)
    assert jm.cancel_all() == 1
    assert jm.wait(long, timeout=30).status == "cancelled"


def test_monitoring_never_leaks_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret")
    monkeypatch.setenv("OR_MAX_WORKERS", "3")
    rows = {r["variable"]: r for r in monitoring.config_overview()}
    assert rows["GROQ_API_KEY"]["value"] == "set" and rows["OR_MAX_WORKERS"]["value"] == "3"
    assert "gsk_super_secret" not in repr(rows)
    (tmp_path / "a.json").write_text("{}")
    assert monitoring.dir_usage(tmp_path)["files"] == 1
    info = monitoring.system_info()
    assert info["python"] and info["threads"] >= 1
    assert monitoring.package_versions()["numpy"]


def _settings_page(monkeypatch, tmp_path, secrets: dict, admins: str | None = None):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("OR_RUNS_DIR", str(tmp_path))
    if admins is None:
        monkeypatch.delenv("OR_ADMIN_EMAILS", raising=False)
    else:
        monkeypatch.setenv("OR_ADMIN_EMAILS", admins)
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30)
    for k, v in secrets.items():
        at.secrets[k] = v
    at.run()
    at.sidebar.radio[0].set_value("⚙️ Settings").run()
    assert not at.exception
    return at


def test_settings_open_without_access_control(monkeypatch, tmp_path):
    at = _settings_page(monkeypatch, tmp_path, {})
    assert [t.label for t in at.tabs][:4] == ["🧠 LLM providers", "📈 Engine", "🖥 System", "🔐 Access"]


def test_settings_require_sign_in_when_locked(monkeypatch, tmp_path):
    auth = {"redirect_uri": "http://localhost:8501/oauth2callback", "cookie_secret": "x" * 32,
            "github": {"client_id": "id", "client_secret": "s",
                       "server_metadata_url": "https://example.auth0.com/.well-known/openid-configuration"}}
    at = _settings_page(monkeypatch, tmp_path, {"auth": auth}, admins="me@x.com")
    assert not at.tabs and [b.label for b in at.button] == ["Sign in with GitHub"]
    at = _settings_page(monkeypatch, tmp_path, {}, admins="me@x.com")  # allowlist but no provider: locked
    assert not at.tabs and not at.button and at.error
