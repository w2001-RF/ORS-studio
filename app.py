"""OR Studio - Streamlit UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
import time

import pandas as pd
import streamlit as st

import ors  # loads .env
from ors import access, monitoring
from ors.compute import device_info
from ors.solvers import native
from ors.agent import Formulation, ORAgent
from ors.jobs import FINAL, RUNNING, JobManager
from ors.llm import LLMError, Message, available_providers, create_llm
from ors.llm.factory import cloudflare_configured
from ors.solvers import REGISTRY, get_solver

st.set_page_config(page_title="OR Studio", page_icon="🧮", layout="wide")

STATUS_ICON = {"queued": "⏳", "running": "🔄", "completed": "✅", "failed": "❌", "cancelled": "🛑"}
PROVIDER_FIELDS = {  # which settings each adapter needs
    "groq": ["model", "api_key"], "cloudflare": ["model", "account_id", "api_key"],
    "openai": ["model", "api_key", "base_url"], "anthropic": ["model", "api_key"],
    "ollama": ["model", "base_url"], "openai_compatible": ["model", "api_key", "base_url"], "mock": [],
}
DEFAULT_MODELS = {"groq": "llama-3.3-70b-versatile", "cloudflare": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                  "openai": "gpt-4o-mini", "anthropic": "claude-sonnet-5-5", "ollama": "llama3.1",
                  "openai_compatible": "", "mock": ""}


@st.cache_resource
def job_manager() -> JobManager:
    return JobManager(max_workers=int(os.getenv("OR_MAX_WORKERS", "2")),
                      storage_dir=os.getenv("OR_RUNS_DIR", "runs"))


def _default_cfg(role: str) -> dict:
    if role == "assistant":
        prov = os.getenv("ASSISTANT_PROVIDER", "groq")
    else:
        prov = os.getenv("MODELER_PROVIDER") or ("cloudflare" if os.getenv("CLOUDFLARE_API_TOKEN")
                                                 else os.getenv("ASSISTANT_PROVIDER", "groq"))
    return {"provider": prov, "model": os.getenv(f"{role.upper()}_MODEL", ""), "api_key": "",
            "account_id": "", "base_url": "", "temperature": 0.1}


def init_state():
    ss = st.session_state
    ss.setdefault("llm_cfg", {"assistant": _default_cfg("assistant"), "modeler": _default_cfg("modeler")})
    ss.setdefault("formulation", None)
    ss.setdefault("active_job", None)
    ss.setdefault("chat", [])
    ss.setdefault("monitor_job", None)


def build_llm(role: str):
    c = {k: v for k, v in st.session_state.llm_cfg[role].items() if v not in ("", None)}
    return create_llm(c.pop("provider"), **c)


def get_agent() -> ORAgent:
    return ORAgent(modeler=build_llm("modeler"), assistant=build_llm("assistant"), jobs=job_manager())


# ---------------------------------------------------------------- rendering
def render_result(res: dict):
    c1, c2 = st.columns([1, 3])
    c1.metric("Status", res.get("status", "?"))
    if res.get("objective") is not None:
        c2.metric("Objective", f"{res['objective']:,.6g}" if isinstance(res["objective"], (int, float))
                  else res["objective"])
    if res.get("summary"):
        st.success(res["summary"])
    for section in ("solution", "details"):
        data = res.get(section) or {}
        if not data:
            continue
        with st.expander(section.capitalize(), expanded=section == "solution"):
            for key, val in data.items():
                st.markdown(f"**{key.replace('_', ' ')}**")
                if isinstance(val, list) and val and all(isinstance(v, dict) for v in val):
                    st.dataframe(pd.DataFrame(val), width="stretch", hide_index=True)
                elif isinstance(val, dict) and val and all(not isinstance(v, (dict, list)) for v in val.values()):
                    st.dataframe(pd.DataFrame({"key": list(val), "value": list(val.values())}),
                                 hide_index=True, width="stretch")
                elif isinstance(val, (dict, list)):
                    st.json(val, expanded=False)
                else:
                    st.write(val)


def render_metrics(metrics: list[dict], key: str):
    if not metrics:
        return
    df = pd.DataFrame(metrics)
    num = [c for c in df.columns if c != "t" and pd.api.types.is_numeric_dtype(df[c])]
    x_candidates = [c for c in ("iteration", "generation", "nodes", "piece", "start", "settled", "stage",
                                "subset_size") if c in num]
    x = x_candidates[0] if x_candidates else "t"
    series = [c for c in num if c != x]
    if not series:
        return
    defaults = [c for c in series if any(w in c for w in ("best", "objective", "incumbent", "bound",
                                                           "flow", "cost", "length", "value"))] or series[:2]
    pick = st.multiselect("Series", series, default=defaults, key=f"series_{key}")
    if pick:
        st.line_chart(df.set_index(x)[pick])


def render_job(job_id: str, key: str, full: bool = True):
    jm = job_manager()
    j = jm.get(job_id)
    if j is None:
        st.warning("Job not found")
        return
    st.markdown(f"#### {STATUS_ICON.get(j.status, '')} {j.title}  \n"
                f"`{j.id}` · solver **{j.solver}** · {j.status} · {j.elapsed:.1f}s")
    st.progress(min(1.0, j.progress / 100), text=f"{j.progress:.0f}% — {j.message}")
    if j.status in (RUNNING, "queued"):
        if st.button("🛑 Cancel", key=f"cancel_{key}_{j.id}"):
            jm.cancel(j.id)
    tabs = st.tabs(["📈 Convergence", "📜 Logs", "✅ Result"] + (["🧾 Input"] if full else []))
    with tabs[0]:
        if j.metrics:
            render_metrics(j.metrics, f"{key}_{j.id}")
        else:
            st.caption("This algorithm reports no iterative metrics (closed-form or single-step solver).")
    with tabs[1]:
        lines = [f"[{time.strftime('%H:%M:%S', time.localtime(t))}] {m}" for t, m in j.logs[-300:]]
        st.code("\n".join(lines) or "(no logs yet)", language="text")
    with tabs[2]:
        if j.result:
            render_result(j.result)
        elif j.error:
            st.error(j.error)
        else:
            st.info("Running…")
    if full:
        with tabs[3]:
            st.json(j.input, expanded=False)
    # once finished, refresh the whole page once so the auto-refresh stops
    seen = st.session_state.setdefault("_final_seen", set())
    if j.status in FINAL and j.id not in seen:
        seen.add(j.id)
        st.rerun()


def live_job(job_id: str, key: str, full: bool = True):
    j = job_manager().get(job_id)
    running = j is not None and j.status not in FINAL
    st.fragment(run_every=1.0 if running else None)(render_job)(job_id, key, full)


def render_formulation(f: Formulation):
    st.subheader(f.title or "Model")
    if f.summary:
        st.write(f.summary)
    c1, c2 = st.columns(2)
    c1.info(f"**Problem class:** {f.problem_class or '—'}\n\n**Algorithm:** `{f.algorithm}` — "
            f"{REGISTRY[f.algorithm].title if f.algorithm in REGISTRY else ''}")
    c2.write(f"**Why this algorithm:** {f.algorithm_rationale}")
    if f.alternatives:
        c2.caption("Alternatives: " + "; ".join(f"`{a.get('algorithm')}` ({a.get('reason', '')})"
                                               for a in f.alternatives))
    if f.decision_variables:
        st.markdown("**Decision variables**")
        st.dataframe(pd.DataFrame(f.decision_variables), hide_index=True, width="stretch")
    st.markdown(f"**Objective:** {f.objective}")
    if f.constraints:
        st.markdown("**Constraints**\n" + "\n".join(f"- {c}" for c in f.constraints))
    if f.latex:
        with st.expander("Mathematical model (LaTeX)", expanded=True):
            try:
                st.latex(f.latex)
            except Exception:  # noqa: BLE001
                st.code(f.latex, language="latex")
    if f.assumptions:
        st.markdown("**Assumptions**\n" + "\n".join(f"- {a}" for a in f.assumptions))
    if f.method_description:
        with st.expander("How the algorithm will solve it"):
            st.write(f.method_description)


# ---------------------------------------------------------------- pages
def page_assistant():
    st.title("🤖 AI Operations Research Assistant")
    st.caption("Describe your problem in plain language. The modeler LLM picks the algorithm, writes the "
               "equations and the solver input; the OR engine solves it in the background.")
    problem = st.text_area("Problem description", height=180, key="problem_text",
                           placeholder="Ex: Une usine fabrique 2 produits A et B. A rapporte 30 DH, B 50 DH. "
                                       "A demande 1h machine et 3 kg de matière, B 2h et 2 kg. On dispose de 40h "
                                       "et 90 kg par semaine. Combien produire pour maximiser le profit ?")
    c1, c2, c3 = st.columns([2, 1, 1])
    algo = c1.selectbox("Algorithm", ["Auto (let the AI choose)"] + list(REGISTRY),
                        format_func=lambda n: n if n.startswith("Auto") else f"{n} — {REGISTRY[n].title}")
    auto_run = c2.toggle("Run immediately", value=True)
    if c3.button("🧠 Formulate", type="primary", width="stretch", disabled=not problem.strip()):
        try:
            with st.status("Working…", expanded=True) as status:
                agent = get_agent()
                agent.on_step = lambda s: status.write(s)
                f = agent.formulate(problem, None if algo.startswith("Auto") else algo)
                st.session_state.formulation = f
                if f.valid and auto_run:
                    st.session_state.active_job = agent.submit(f)
                    status.write(f"Job `{st.session_state.active_job}` submitted to the OR engine")
                status.update(label="Done", state="complete")
        except (LLMError, ValueError, KeyError) as e:
            st.error(f"LLM error: {e}")

    f: Formulation | None = st.session_state.formulation
    if f:
        st.divider()
        if f.needs_clarification:
            st.warning("The assistant needs more information:")
            for q in f.questions:
                st.markdown(f"- {q}")
            st.caption("Add the details to the description and click Formulate again.")
        else:
            render_formulation(f)
            if not f.valid:
                st.error(f"Solver input still invalid after {f.repairs} repair attempts: {f.validation_error}. "
                         "Fix the JSON below by hand.")
            edited = st.text_area("Solver input (editable JSON)", json.dumps(f.solver_input, indent=2),
                                  height=260, key=f"si_{id(f)}")
            if st.button("▶ Run solver with this input"):
                try:
                    data = json.loads(edited)
                    st.session_state.active_job = job_manager().submit(
                        f.algorithm, data, title=f.title or f.problem[:80], formulation=f.to_dict())
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")
                except (ValueError, KeyError) as e:
                    st.error(f"Solver rejected input: {e}")

    jid = st.session_state.active_job
    if jid:
        st.divider()
        st.subheader("Live solving")
        live_job(jid, "assist", full=False)
        j = job_manager().get(jid)
        if j and j.status == "completed":
            if st.button("💡 Explain the results", type="primary"):
                with st.spinner("The assistant is interpreting the solution…"):
                    try:
                        get_agent().explain(j)
                    except LLMError as e:
                        st.error(str(e))
            if j.explanation:
                st.markdown(j.explanation)

    st.divider()
    st.subheader("💬 Ask the assistant")
    for m in st.session_state.chat:
        st.chat_message(m.role).write(m.content)
    if q := st.chat_input("Ask about the model, duality, sensitivity, another algorithm…"):
        st.session_state.chat.append(Message("user", q))
        ctx = {}
        if f:
            ctx["formulation"] = {k: v for k, v in f.to_dict().items() if k != "problem"}
            ctx["problem"] = f.problem
        if jid and job_manager().get(jid):
            ctx["result"] = job_manager().get(jid).result
        try:
            ans = get_agent().chat(st.session_state.chat, ctx)
        except LLMError as e:
            ans = f"⚠️ {e}"
        st.session_state.chat.append(Message("assistant", ans))
        st.rerun()


def page_workbench():
    st.title("🧮 Solver Workbench")
    st.caption("Run any algorithm directly with your own JSON data — no LLM involved.")
    name = st.selectbox("Solver", list(REGISTRY), format_func=lambda n: f"{REGISTRY[n].category} › {REGISTRY[n].title}")
    s = get_solver(name)
    st.write(s.description)
    st.caption(f"When to use: {s.when_to_use}")
    with st.expander("Input format"):
        st.code(s.input_doc, language="text")
    text = st.text_area("Input JSON", json.dumps(s.example, indent=2), height=320, key=f"wb_{name}")
    title = st.text_input("Job title", s.title)
    if st.button("▶ Submit job", type="primary"):
        try:
            jid = job_manager().submit(name, json.loads(text), title=title)
            st.session_state.wb_job = jid
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")
        except (ValueError, KeyError) as e:
            st.error(f"Invalid input: {e}")
    if st.session_state.get("wb_job"):
        st.divider()
        live_job(st.session_state.wb_job, "wb")


def page_monitor():
    st.title("📊 Job Monitor")
    jm = job_manager()

    @st.fragment(run_every=2.0)
    def table():
        jobs = jm.list()
        if not jobs:
            st.info("No jobs yet. Submit one from the Assistant or the Workbench.")
            return
        df = pd.DataFrame([{"": STATUS_ICON.get(j.status, ""), "id": j.id, "title": j.title, "solver": j.solver,
                            "status": j.status, "progress %": round(j.progress), "elapsed s": round(j.elapsed, 2),
                            "objective": (j.result or {}).get("objective"),
                            "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(j.created_at))}
                           for j in jobs])
        c = st.columns(4)
        c[0].metric("Total", len(jobs))
        c[1].metric("Running", sum(j.status == RUNNING for j in jobs))
        c[2].metric("Completed", sum(j.status == "completed" for j in jobs))
        c[3].metric("Failed / cancelled", sum(j.status in ("failed", "cancelled") for j in jobs))
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"progress %": st.column_config.ProgressColumn(min_value=0, max_value=100)})

    table()
    jobs = jm.list()
    if not jobs:
        return
    ids = [j.id for j in jobs]
    sel = st.selectbox("Inspect job", ids, format_func=lambda i: f"{i} — {jm.get(i).title} ({jm.get(i).status})")
    live_job(sel, "mon")
    j = jm.get(sel)
    if j.formulation:
        with st.expander("AI formulation of this job"):
            render_formulation(Formulation(**{k: v for k, v in j.formulation.items()
                                              if k in Formulation.__dataclass_fields__}))
    if j.explanation:
        with st.expander("AI explanation", expanded=True):
            st.markdown(j.explanation)
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download job JSON", json.dumps(j.to_dict(), indent=2), f"job_{j.id}.json",
                       "application/json")
    if j.status in FINAL and c2.button("🗑 Delete job"):
        jm.delete(j.id)
        st.rerun()


def page_catalog():
    st.title("📚 Algorithm catalog")
    by_cat: dict[str, list] = {}
    for s in REGISTRY.values():
        by_cat.setdefault(s.category, []).append(s)
    for cat, items in by_cat.items():
        st.subheader(cat)
        for s in items:
            with st.expander(f"`{s.name}` — {s.title}"):
                st.write(s.description)
                st.caption(f"When to use: {s.when_to_use}")
                st.code(s.input_doc, language="text")
                st.json(s.example, expanded=False)


def _secret(name: str):
    """A value from st.secrets, or None when there is no secrets file or no such key."""
    try:
        return st.secrets.get(name)
    except Exception:  # noqa: BLE001 - st.secrets raises when no secrets.toml exists
        return None


def auth_providers() -> list[str]:
    """Named [auth.<name>] OIDC providers from secrets, or ["default"] for a single flat [auth] section."""
    cfg = _secret("auth")
    if not cfg:
        return []
    named = [k for k, v in cfg.items() if hasattr(v, "get") and v.get("client_id")]
    return named or (["default"] if cfg.get("client_id") else [])


def admin_decision() -> access.Decision:
    raw = _secret("OR_ADMIN_EMAILS") or os.getenv("OR_ADMIN_EMAILS", "")
    allow = access.parse_allowlist(",".join(raw) if isinstance(raw, (list, tuple)) else str(raw))
    configured = bool(auth_providers())
    logged = configured and bool(st.user.get("is_logged_in", False))
    return access.decide(allow, configured, logged, st.user.get("email") if logged else None,
                         st.user.get("email_verified") if logged else None)


PROVIDER_LABELS = {"github": "GitHub", "google": "Google", "microsoft": "Microsoft", "auth0": "Auth0",
                   "default": "your account"}


def admin_gate(d: access.Decision) -> bool:
    """True when the visitor may see the admin console; otherwise renders the sign-in or refusal screen."""
    if d.allowed:
        return True
    st.title("🔐 Admin settings")
    if d.state == access.LOCKED:
        st.error(d.reason)
        st.caption("Add an `[auth]` OIDC provider and `OR_ADMIN_EMAILS` to the app secrets (see README).")
    elif d.state == access.LOGIN:
        st.info("Settings and monitoring are restricted to administrators. " + d.reason)
        for p in auth_providers():
            if st.button(f"Sign in with {PROVIDER_LABELS.get(p, p.title())}", key=f"login_{p}", type="primary"):
                st.login(None if p == "default" else p)
    else:
        st.error(d.reason)
        if st.button("Log out"):
            st.logout()
    return False


def probe_llm(role: str) -> tuple[bool, str]:
    """Send a tiny JSON prompt, record latency and outcome in the session's health history."""
    cfg = st.session_state.llm_cfg[role]
    row = {"time": time.strftime("%H:%M:%S"), "role": role, "provider": cfg["provider"],
           "model": cfg.get("model") or DEFAULT_MODELS.get(cfg["provider"], ""), "ok": False, "latency s": None}
    try:
        llm = build_llm(role)
        t = time.time()
        r = llm.chat([Message("user", 'Reply with the JSON {"ok": true}')], json_mode=True)
        row.update({"ok": True, "latency s": round(time.time() - t, 2), "detail": r.text[:120]})
        msg = f"{llm.describe()} answered in {row['latency s']:.2f}s: {r.text[:200]}"
    except (LLMError, ValueError) as e:
        row["detail"] = msg = str(e)[:300]
    hist = st.session_state.setdefault("llm_health", [])
    hist.append(row)
    del hist[:-50]
    return row["ok"], msg


def settings_llm():
    st.caption("Keys typed here live only in this browser session. Put permanent keys in `.env` or app secrets.")
    for role, label in (("assistant", "💬 Assistant (chat & explanations) — default Groq"),
                        ("modeler", "🧠 Modeler / system model (formulation engine) — default Cloudflare Llama")):
        st.subheader(label)
        cfg = st.session_state.llm_cfg[role]
        provs = [p for p in available_providers() if p != "mock"]
        cfg["provider"] = st.selectbox("Provider", provs, index=provs.index(cfg["provider"])
                                       if cfg["provider"] in provs else 0, key=f"{role}_prov")
        if cfg["provider"] == "cloudflare" and not cloudflare_configured(cfg):
            st.info("No Cloudflare account ID / API token: Ollama is used if it is running locally, "
                    "otherwise Groq.")
        fields = PROVIDER_FIELDS.get(cfg["provider"], [])
        cols = st.columns(max(1, len(fields) + 1))
        for i, fld in enumerate(fields):
            ph = DEFAULT_MODELS.get(cfg["provider"], "") if fld == "model" else \
                {"api_key": "from .env if empty", "account_id": "CLOUDFLARE_ACCOUNT_ID",
                 "base_url": "default"}.get(fld, "")
            cfg[fld] = cols[i].text_input(fld, cfg.get(fld, ""), placeholder=ph, key=f"{role}_{fld}",
                                          type="password" if fld == "api_key" else "default")
        cfg["temperature"] = cols[-1].slider("temperature", 0.0, 1.0, float(cfg.get("temperature", 0.1)),
                                             key=f"{role}_temp")
        if st.button("🔌 Test connection", key=f"{role}_test"):
            ok, msg = probe_llm(role)
            (st.success if ok else st.error)(msg)
        st.divider()
    st.subheader("🩺 Provider health")
    if st.button("Check both roles now"):
        for role in ("assistant", "modeler"):
            probe_llm(role)
    hist = st.session_state.get("llm_health", [])
    if hist:
        st.dataframe(pd.DataFrame(hist[::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No checks yet in this session.")


def _fmt_duration(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    return f"{h}h {rem // 60:02d}m" if h else f"{rem // 60}m {rem % 60:02d}s"


def settings_engine():
    jm = job_manager()

    @st.fragment(run_every=3.0)
    def live():
        s = jm.stats()
        c = st.columns(6)
        c[0].metric("Workers", s["workers"])
        c[1].metric("Queued", s["queued"])
        c[2].metric("Running", s["running"])
        c[3].metric("Success rate", f"{s['success_rate']:.0%}" if s["success_rate"] is not None else "—")
        c[4].metric("Finished (1h)", s["finished_last_window"])
        c[5].metric("Engine uptime", _fmt_duration(s["uptime_s"]))
        if s["queued"]:
            st.warning(f"{s['queued']} job(s) waiting for a worker; raise OR_MAX_WORKERS if the host has spare CPU.")
        if s["per_solver"]:
            st.markdown("**Per solver**")
            df = pd.DataFrame(s["per_solver"])
            st.dataframe(df, hide_index=True, width="stretch")
            timed = df.dropna(subset=["avg_s"])
            if not timed.empty:
                st.bar_chart(timed.set_index("solver")[["avg_s"]], y_label="avg seconds")
        failed = [j for j in jm.list() if j.status == "failed"][:10]
        if failed:
            st.markdown("**Recent failures**")
            st.dataframe(pd.DataFrame([{"id": j.id, "solver": j.solver, "title": j.title, "error": j.error,
                                        "finished": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                  time.localtime(j.finished_at or j.created_at))}
                                       for j in failed]), hide_index=True, width="stretch")

    live()
    st.divider()
    st.subheader("Maintenance")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Cancel every queued or running job**")
        sure = st.checkbox("I understand running work will be lost", key="confirm_cancel_all")
        if st.button("🛑 Cancel all", disabled=not sure):
            st.success(f"Cancelled {jm.cancel_all()} job(s).")
    with c2.container(border=True):
        st.markdown("**Purge finished jobs from history**")
        statuses = st.multiselect("Statuses", sorted(FINAL), default=["cancelled", "failed"])
        days = st.number_input("Older than (days)", min_value=0, value=7, step=1)
        if st.button("🗑 Purge", disabled=not statuses):
            st.success(f"Deleted {jm.purge(set(statuses), older_than_s=days * 86400)} job(s).")
    usage = monitoring.dir_usage(jm.storage)
    st.caption(f"Run history: {usage['files']} file(s), {usage['mb']:.2f} MB in `{usage['path']}`")


def settings_system():
    if st.button("↻ Refresh"):
        st.rerun()
    info = monitoring.system_info()
    c = st.columns(4)
    c[0].metric("Python", info["python"])
    c[1].metric("CPUs", info["cpus"] or "—")
    c[2].metric("Threads", info["threads"])
    c[3].metric("Load avg (1/5/15 min)", " / ".join(map(str, info["load_avg"])) if info["load_avg"] else "—")
    c = st.columns(3)
    c[0].metric("Process memory", f"{info['process_mb']:.0f} MB" if info["process_mb"] else "—")
    used, limit = info["container_mb"], info["container_limit_mb"]
    c[1].metric("Container memory", f"{used:.0f} MB" if used else "—")
    c[2].metric("Container limit", f"{limit:.0f} MB" if limit else "—")
    if used and limit:
        st.progress(min(1.0, used / limit), text=f"Memory use {used / limit:.0%} of the container limit")
    st.caption(f"{info['platform']} · compute: {device_info()} · solver kernels: {native.engine()} · "
               f"{len(REGISTRY)} solvers registered · OR Studio {ors.__version__}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Packages**")
        st.dataframe(pd.DataFrame([{"package": k, "version": v or "not installed"}
                                   for k, v in monitoring.package_versions().items()]),
                     hide_index=True, width="stretch")
    with right:
        st.markdown("**Configuration** (secrets show only whether they are set)")
        st.dataframe(pd.DataFrame(monitoring.config_overview()), hide_index=True, width="stretch")


def settings_access(d: access.Decision):
    if d.state == access.OPEN:
        st.warning("Access control is off: anyone who can open the app can use this page. To lock it, configure "
                   "an `[auth]` OIDC provider and `OR_ADMIN_EMAILS` in the app secrets.")
        return
    st.success(d.reason)
    st.dataframe(pd.DataFrame([{"field": k, "value": str(v)} for k, v in (
        ("name", st.user.get("name")), ("email", st.user.get("email")),
        ("identity", str(st.user.get("sub", "")).split("|")[0] or "—"),
        ("sign-in providers", ", ".join(auth_providers())))]), hide_index=True, width="stretch")
    if st.button("Log out", key="logout_access"):
        st.logout()


def page_settings():
    d = admin_decision()
    if not admin_gate(d):
        return
    st.title("⚙️ Settings & monitoring")
    tabs = st.tabs(["🧠 LLM providers", "📈 Engine", "🖥 System", "🔐 Access"])
    with tabs[0]:
        settings_llm()
    with tabs[1]:
        settings_engine()
    with tabs[2]:
        settings_system()
    with tabs[3]:
        settings_access(d)


# ---------------------------------------------------------------- main
init_state()
with st.sidebar:
    st.markdown("## 🧮 OR Studio")
    page = st.radio("Navigate", ["🤖 Assistant", "🧮 Workbench", "📊 Monitor", "📚 Catalog", "⚙️ Settings"],
                    label_visibility="collapsed")
    st.caption(f"Compute: {device_info()} · Solver kernels: {native.engine()}")
    st.divider()
    for role in ("assistant", "modeler"):
        c = st.session_state.llm_cfg[role]
        st.caption(f"**{role}**: {c['provider']} · {c.get('model') or DEFAULT_MODELS.get(c['provider'], '')}")
    running = sum(j.status == RUNNING for j in job_manager().list())
    st.caption(f"Jobs running: {running} · solvers: {len(REGISTRY)}")

{"🤖 Assistant": page_assistant, "🧮 Workbench": page_workbench, "📊 Monitor": page_monitor,
 "📚 Catalog": page_catalog, "⚙️ Settings": page_settings}[page]()
