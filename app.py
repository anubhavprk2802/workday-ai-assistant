"""Streamlit entry point for AI Workday Planner."""

from html import escape
from datetime import date, datetime, time
import logging
import os
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import database as db
from ai_providers import (
    AIProviderError,
    ProviderStatus,
    build_planning_payload,
    call_anthropic,
    call_ollama,
    call_openai,
    external_provider_blocked,
)
from calendar_import import (
    GraphIntegrationError,
    fetch_graph_meetings,
    test_graph_connection,
)
from models import CalendarBlock, PlanResult, Task
from planner import (
    analyze_historical_patterns,
    generate_daily_plan,
    infer_task_category,
)
from utils import format_hours, format_minutes, parse_time

LOGGER = logging.getLogger(__name__)

load_dotenv()

st.set_page_config(
    page_title="AI Workday Planner",
    page_icon=":material/calendar_month:",
    layout="wide",
)
db.init_db()

PROVIDERS = ["Ollama Local Model", "OpenAI", "Anthropic"]
NAV_ITEMS = [
    ("Dashboard", "🏠"),
    ("Add Work Item", "➕"),
    ("Calendar Import", "📅"),
    ("My Tasks", "✅"),
    ("History & Analytics", "📊"),
    ("Settings", "⚙️"),
]


def _apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #080b14;
            --panel: #111625;
            --panel-2: #171d30;
            --border: rgba(148, 163, 184, 0.16);
            --text: #f4f7ff;
            --muted: #9ca8bf;
            --red: #ff3b67;
            --magenta: #d946ef;
            --blue: #4f8cff;
            --purple: #b14cff;
            --green: #38d996;
            --orange: #ff9f43;
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 75% -10%, rgba(255,59,103,.13), transparent 30%),
                radial-gradient(circle at 45% 0%, rgba(79,140,255,.08), transparent 24%),
                var(--bg);
            color: var(--text);
            color-scheme: dark;
        }
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label { color: var(--text); }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
        [data-testid="stHeader"] { background: transparent; }
        #MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }
        .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1120 0%, #090c16 100%);
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            border-radius: 10px;
            border: 1px solid transparent;
            padding: .5rem .7rem;
            font-weight: 600;
            background: rgba(17,22,37,.72);
            color: var(--text);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(255,59,103,.30), rgba(217,70,239,.18));
            border-color: rgba(255,59,103,.50);
            box-shadow: 0 0 22px rgba(255,59,103,.12);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(23,29,48,.92), rgba(14,19,33,.92));
            border-color: var(--border);
            border-radius: 16px;
        }
        .stButton > button {
            border-radius: 10px;
            font-weight: 650;
            color: var(--text);
            border-color: var(--border);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, var(--red), var(--magenta));
            border: 0;
            box-shadow: 0 8px 24px rgba(255,59,103,.25);
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background: #101624;
            border-color: var(--border);
        }
        h1, h2, h3 { letter-spacing: -.02em; }
        .eyebrow {
            color: #ff6d90;
            font-size: .76rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: .12em;
        }
        .hero-copy {
            color: var(--muted);
            margin-top: -.5rem;
            margin-bottom: 1.25rem;
        }
        .status-card, .insight-card {
            background: linear-gradient(145deg, rgba(23,29,48,.94), rgba(13,18,31,.94));
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin: .4rem 0 1rem;
            box-shadow: 0 12px 34px rgba(0,0,0,.16);
            animation: fadeIn .35s ease-out both;
        }
        .status-dot {
            display: inline-block;
            width: 8px; height: 8px;
            border-radius: 99px;
            background: var(--green);
            box-shadow: 0 0 12px rgba(56,217,150,.7);
            margin-right: .45rem;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(140px, 1fr));
            gap: .75rem;
            margin: 1rem 0 1.5rem;
        }
        .kpi-card {
            background: linear-gradient(145deg, rgba(24,31,51,.95), rgba(13,18,31,.95));
            border: 1px solid var(--border);
            border-radius: 15px;
            padding: .9rem 1rem;
            min-height: 88px;
            box-shadow: 0 10px 28px rgba(0,0,0,.14);
            transition: transform .18s ease, border-color .18s ease;
            animation: fadeIn .35s ease-out both;
        }
        .kpi-card:hover { transform: translateY(-2px); border-color: rgba(255,59,103,.42); }
        .kpi-icon { font-size: 1rem; margin-bottom: .4rem; }
        .kpi-label { color: var(--muted); font-size: .76rem; margin-bottom: .55rem; }
        .kpi-value { color: var(--text); font-size: 1.35rem; font-weight: 760; }
        .kpi-good { color: var(--green); }
        .kpi-bad { color: var(--red); }
        .schedule-row {
            display: grid;
            grid-template-columns: 145px 1fr auto;
            gap: 1rem;
            align-items: center;
            background: rgba(20,27,45,.9);
            border: 1px solid var(--border);
            border-left: 3px solid var(--red);
            border-radius: 13px;
            padding: .85rem 1rem;
            margin: .55rem 0;
            box-shadow: 0 10px 26px rgba(0,0,0,.12);
            animation: fadeIn .35s ease-out both;
        }
        .schedule-time { color: #b7c3ff; font-weight: 720; font-size: .88rem; }
        .schedule-title { font-weight: 720; color: var(--text); }
        .schedule-detail { color: var(--muted); font-size: .82rem; margin-top: .18rem; }
        .badge {
            display: inline-block;
            border-radius: 99px;
            padding: .18rem .52rem;
            margin-left: .3rem;
            font-size: .69rem;
            font-weight: 750;
            background: rgba(109,140,255,.16);
            color: #bdc8ff;
            border: 1px solid rgba(109,140,255,.3);
        }
        .time-badge {
            display:inline-block;
            border-radius:10px;
            padding:.38rem .58rem;
            color:#fff;
            font-size:.76rem;
            font-weight:760;
            background:linear-gradient(90deg, rgba(255,59,103,.88), rgba(79,140,255,.88));
            box-shadow:0 5px 18px rgba(255,59,103,.18);
        }
        .badge-high, .badge-overtime { color: #ffc0cb; background: rgba(255,98,125,.13); border-color: rgba(255,98,125,.3); }
        .badge-medium { color: #ffd2a1; background: rgba(255,159,67,.12); border-color: rgba(255,159,67,.3); }
        .badge-low { color: #9deacb; background: rgba(56,217,150,.1); border-color: rgba(56,217,150,.25); }
        .capacity-bar {
            height: 13px;
            display: flex;
            overflow: hidden;
            border-radius: 99px;
            background: #232a3d;
            margin: .8rem 0;
        }
        .bar-meeting { background: linear-gradient(90deg,var(--red),var(--magenta)); }
        .bar-task { background: var(--blue); }
        .bar-remaining { background: #38d996; opacity: .82; }
        .legend { color: var(--muted); font-size: .78rem; display: flex; gap: 1rem; flex-wrap: wrap; }
        .legend b { color: var(--text); }
        .empty-state {
            text-align: center;
            padding: 2.1rem 1.2rem;
            background: rgba(17,22,37,.72);
            border: 1px dashed rgba(148,163,184,.25);
            border-radius: 16px;
            color: var(--muted);
        }
        .empty-state strong { display:block; color:var(--text); font-size:1rem; margin-bottom:.35rem; }
        .ai-status-strong {
            padding:.8rem;
            border-radius:14px;
            background:linear-gradient(135deg,rgba(255,59,103,.12),rgba(79,140,255,.10));
            border:1px solid rgba(255,59,103,.28);
            box-shadow:0 10px 28px rgba(255,59,103,.10);
        }
        .plan-loader {
            position:relative;
            overflow:hidden;
            min-height:132px;
            padding:1rem 1.1rem;
            margin:.7rem 0 1rem;
            border-radius:16px;
            background:linear-gradient(135deg,rgba(20,26,43,.98),rgba(12,16,29,.98));
            border:1px solid rgba(255,59,103,.30);
            box-shadow:0 14px 38px rgba(255,59,103,.12);
        }
        .loader-heading {
            display:flex;
            align-items:center;
            gap:.55rem;
            color:var(--text);
            font-weight:760;
            font-size:1rem;
        }
        .loading-dots span {
            display:inline-block;
            width:6px; height:6px;
            margin-left:3px;
            border-radius:99px;
            background:var(--red);
            animation:dotPulse 1.2s ease-in-out infinite;
        }
        .loading-dots span:nth-child(2) { animation-delay:.15s; }
        .loading-dots span:nth-child(3) { animation-delay:.3s; }
        .loader-progress-track {
            height:5px;
            overflow:hidden;
            border-radius:99px;
            margin:.8rem 0;
            background:rgba(148,163,184,.16);
        }
        .loader-progress-shimmer {
            width:42%; height:100%;
            border-radius:99px;
            background:linear-gradient(90deg,var(--red),var(--magenta),var(--blue));
            animation:progressSweep 1.65s ease-in-out infinite;
        }
        .loader-messages { position:relative; height:26px; color:#d7def0; }
        .loader-messages span {
            position:absolute; left:0; opacity:0;
            animation:messageCycle 10s linear infinite;
        }
        .loader-messages span:nth-child(1) { animation-delay:0s; }
        .loader-messages span:nth-child(2) { animation-delay:2s; }
        .loader-messages span:nth-child(3) { animation-delay:4s; }
        .loader-messages span:nth-child(4) { animation-delay:6s; }
        .loader-messages span:nth-child(5) { animation-delay:8s; }
        @keyframes dotPulse { 0%,70%,100% { opacity:.28; transform:scale(.8); } 35% { opacity:1; transform:scale(1.15); } }
        @keyframes progressSweep { 0% { transform:translateX(-110%); } 100% { transform:translateX(340%); } }
        @keyframes messageCycle {
            0%,18% { opacity:1; transform:translateY(0); }
            20%,100% { opacity:0; transform:translateY(3px); }
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(5px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (max-width: 1100px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(140px, 1fr)); }
            .schedule-row { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_apply_theme()


def _generation_loader_html() -> str:
    return """
    <div class="plan-loader" role="status" aria-live="polite">
      <div class="loader-heading">
        <span>🦙 Generating your workday plan…</span>
        <span class="loading-dots"><span></span><span></span><span></span></span>
      </div>
      <div class="loader-progress-track"><div class="loader-progress-shimmer"></div></div>
      <div class="loader-messages">
        <span>Reading tasks</span>
        <span>Reading calendar blocks</span>
        <span>Finding focus windows</span>
        <span>Checking historical patterns</span>
        <span>Building recommendations</span>
      </div>
    </div>
    """


def _resolved_provider_config(settings: dict[str, str]) -> dict[str, str]:
    def choose(setting_key: str, env_key: str, default: str = "") -> str:
        return (
            settings.get(setting_key, "").strip()
            or os.getenv(env_key, "").strip()
            or default
        )

    return {
        "openai_api_key": choose("openai_api_key", "OPENAI_API_KEY"),
        "openai_model": choose(
            "openai_model", "OPENAI_MODEL", "gpt-4o-mini"
        ),
        "anthropic_api_key": choose(
            "anthropic_api_key", "ANTHROPIC_API_KEY"
        ),
        "anthropic_model": choose(
            "anthropic_model",
            "ANTHROPIC_MODEL",
            "claude-3-5-haiku-latest",
        ),
        "ollama_base_url": choose(
            "ollama_base_url",
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        "ollama_model": choose(
            "ollama_model", "OLLAMA_MODEL", "mistral"
        ),
    }


def _secret_source(
    settings: dict[str, str],
    setting_key: str,
    env_key: str,
) -> str:
    if settings.get(setting_key, "").strip():
        return "Settings"
    if os.getenv(env_key, "").strip():
        return "Environment"
    return "Not configured"


def _masked_secret(secret: str) -> str:
    suffix = secret[-4:] if len(secret) >= 4 else "****"
    return f"************{suffix}"


def dashboard_page() -> None:
    st.markdown('<div class="eyebrow">Daily command center</div>', unsafe_allow_html=True)
    st.title("AI Workday Planner")
    st.markdown(
        '<div class="hero-copy">Turn tasks, meetings, and work patterns into a focused day.</div>',
        unsafe_allow_html=True,
    )

    settings = db.get_settings()
    start = parse_time(settings.get("workday_start", ""), time(9, 0))
    end = parse_time(settings.get("workday_end", ""), time(17, 0))
    provider = settings.get("ai_provider", PROVIDERS[0])
    if provider not in PROVIDERS:
        provider = PROVIDERS[0]
    allow_overtime = settings.get("allow_overtime", "false") == "true"

    header = st.columns([1.35, 1.15, .9, 1.05], vertical_alignment="bottom")
    selected_date = header[0].date_input("Planning Date", value=date.today())
    header[1].markdown(
        f"""
        <div class="status-card" style="margin:0;padding:.72rem .85rem">
          <div class="kpi-label">AI Provider</div>
          <div style="font-weight:700"><span class="status-dot"></span>{escape(provider)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    overtime_label = "Enabled" if allow_overtime else "Disabled"
    overtime_color = "var(--orange)" if allow_overtime else "var(--muted)"
    header[2].markdown(
        f"""
        <div class="status-card" style="margin:0;padding:.72rem .85rem">
          <div class="kpi-label">Overtime</div>
          <div style="font-weight:700;color:{overtime_color}">{overtime_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    generate_clicked = header[3].button(
        "✨ Generate Plan", type="primary", width="stretch"
    )

    previous_date = st.session_state.get("dashboard_selected_date")
    if previous_date != selected_date:
        st.session_state.pop("dashboard_plan", None)
        st.session_state["dashboard_selected_date"] = selected_date

    if "dashboard_include_overdue_initialized" not in st.session_state:
        # Reset widget state once when this version first loads. Subsequent
        # date changes preserve the user's explicit choice for the session.
        st.session_state["dashboard_include_overdue"] = False
        st.session_state["dashboard_include_overdue_initialized"] = True

    include_overdue = st.checkbox(
        "Include overdue tasks from previous dates",
        key="dashboard_include_overdue",
        help=(
            "When enabled, unfinished earlier tasks are carried forward into "
            "this plan."
        ),
    )
    state = st.session_state.get("dashboard_plan")
    if state and (
        state.get("date") != selected_date
        or state.get("include_overdue") != include_overdue
    ):
        st.session_state.pop("dashboard_plan", None)

    # Always query SQLite for the current date and carry-forward preference.
    due_today = db.get_tasks_due_on(selected_date)
    overdue = (
        db.get_overdue_pending_tasks(selected_date)
        if include_overdue
        else []
    )
    tasks = overdue + due_today
    blocks = db.get_calendar_blocks(selected_date)

    if generate_clicked:
        loader = st.empty()
        loader.markdown(
            _generation_loader_html(),
            unsafe_allow_html=True,
        )
        try:
            _generate_dashboard_plan(
                selected_date,
                tasks,
                blocks,
                settings,
                provider,
                start,
                end,
                include_overdue,
            )
        finally:
            loader.empty()

    state = st.session_state.get("dashboard_plan")

    st.subheader("Last 7 Days Time Utilization")
    chart_column, guide_column = st.columns([2.35, 1])
    with chart_column:
        with st.container(border=True):
            _render_utilization_chart(selected_date, start, end)
    with guide_column:
        st.markdown(
            """
            <div class="status-card" style="min-height:210px">
              <div class="eyebrow">How to read this</div>
              <h3 style="margin:.55rem 0">Your capacity at a glance</h3>
              <p style="color:var(--muted);font-size:.88rem">
                Each stacked bar represents one workday. Red is meeting time,
                blue is scheduled task time, and green is capacity still available.
              </p>
              <p style="color:var(--muted);font-size:.82rem">
                Hover over a segment to see exact values.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if state and state["date"] == selected_date:
        _render_generated_plan(state)
    else:
        st.info("Generate a plan to unlock schedule and productivity insights.")

    st.divider()
    _render_planning_inputs(selected_date, include_overdue)


def _render_utilization_chart(
    selected_date: date,
    workday_start: time,
    workday_end: time,
) -> None:
    history, has_history = db.get_utilization_history(
        selected_date, workday_start, workday_end
    )
    if has_history:
        chart = pd.DataFrame(history)
        chart["Annotation Height"] = chart[
            ["Workday Capacity", "Total Utilized Hours"]
        ].max(axis=1)
        components = [
            "Meeting Hours",
            "Scheduled Task Hours",
            "Remaining Capacity",
        ]
        long_chart = chart.melt(
            id_vars=["Date", "Day Type", "Weekend"],
            value_vars=components,
            var_name="Category",
            value_name="Hours",
        )
        bars = (
            alt.Chart(long_chart)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X(
                    "Date:N",
                    sort=chart["Date"].tolist(),
                    axis=alt.Axis(
                        title=None,
                        labelAngle=-18,
                        labelPadding=8,
                        labelColor="#9ca8bf",
                    ),
                ),
                y=alt.Y(
                    "Hours:Q",
                    stack="zero",
                    axis=alt.Axis(title="Hours", labelColor="#9ca8bf", titleColor="#9ca8bf"),
                ),
                color=alt.Color(
                    "Category:N",
                    scale=alt.Scale(
                        domain=components,
                        range=["#ff3b67", "#4f8cff", "#38d996"],
                    ),
                    legend=alt.Legend(
                        title=None,
                        orient="top",
                        labelColor="#c7d0e3",
                    ),
                ),
                opacity=alt.condition(
                    alt.datum.Weekend,
                    alt.value(0.5),
                    alt.value(1.0),
                ),
                tooltip=[
                    alt.Tooltip("Date:N"),
                    alt.Tooltip("Day Type:N"),
                    alt.Tooltip("Category:N"),
                    alt.Tooltip("Hours:Q", format=".1f"),
                ],
            )
        )
        weekend_labels = (
            alt.Chart(chart[chart["Weekend"]])
            .mark_text(
                text="Weekend",
                color="#77839a",
                fontSize=9,
                dy=-7,
            )
            .encode(
                x=alt.X("Date:N", sort=chart["Date"].tolist()),
                y=alt.Y("Annotation Height:Q"),
            )
        )
        visualization = (
            (bars + weekend_labels)
            .properties(height=275)
            .configure_view(strokeOpacity=0)
            .configure_axis(gridColor="rgba(148,163,184,.10)", domain=False)
        )
        st.altair_chart(visualization, width="stretch", theme=None)
    else:
        st.markdown(
            """
            <div class="empty-state">
              <strong>No historical planning data yet.</strong>
              Generate plans over the next few days and AI will begin learning
              your work patterns.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_ai_status(
    configured_provider: str,
    state: dict[str, Any] | None,
) -> None:
    status: ProviderStatus | None = (
        state.get("provider_status") if state else None
    )
    if status and status.success:
        success_name = (
            "Claude" if status.provider_name == "Anthropic"
            else status.provider_name
        )
        mode = f"✅ Plan generated using {success_name} ({status.model_name})"
        detail = "AI recommendations and adaptive insights are ready."
        dot_color = "var(--green)"
    elif status and status.fallback_used:
        if status.fallback_reason == "sensitive_items":
            mode = (
                "Sensitive items detected. External AI is disabled for this "
                "plan. A local fallback plan was created."
            )
        else:
            mode = (
                f"Unable to generate a plan using {status.provider_name}. "
                "A local fallback plan was created."
            )
        detail = "The deterministic local planner completed the schedule."
        dot_color = "var(--orange)"
    else:
        mode = f"{configured_provider} ready"
        detail = "Sensitive external work is automatically routed to local fallback."
        dot_color = "var(--green)"
    st.subheader("AI Status")
    st.markdown(
        f"""
        <div class="ai-status-strong">
          <div style="font-size:1.02rem;font-weight:720;margin:.3rem 0">
            <span class="status-dot" style="background:{dot_color}"></span>{escape(mode)}
          </div>
          <div style="color:var(--muted);font-size:.86rem">{escape(str(detail))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if (
        status
        and status.fallback_used
        and status.technical_error
    ):
        with st.expander("Technical Details"):
            st.code(status.technical_error, language=None)


def _generate_dashboard_plan(
    selected_date: date,
    tasks: list[Task],
    blocks: list[CalendarBlock],
    settings: dict[str, str],
    provider: str,
    start: time,
    end: time,
    include_overdue: bool,
) -> None:
    provider_config = _resolved_provider_config(settings)
    historical_tasks = db.get_tasks()
    historical_items = db.get_historical_plan_items(selected_date)
    adaptive_insights, _ = analyze_historical_patterns(
        tasks, historical_tasks, historical_items, selected_date
    )
    allow_overtime = settings.get("allow_overtime", "false") == "true"

    try:
        fallback_result = generate_daily_plan(
            selected_date,
            tasks,
            blocks,
            start,
            end,
            allow_overtime=allow_overtime,
        )
    except ValueError as error:
        st.error(str(error))
        return

    provider_result: dict[str, Any] | None = None
    provider_name, model_name = _provider_identity(provider, settings)
    provider_status: ProviderStatus
    LOGGER.info(
        "AI provider selected: provider=%s model=%s",
        provider_name,
        model_name,
    )
    if external_provider_blocked(provider, tasks, blocks):
        provider_status = ProviderStatus(
            provider_name=provider_name,
            model_name=model_name,
            success=False,
            fallback_used=True,
            fallback_reason="sensitive_items",
        )
        LOGGER.info(
            "AI provider not called: provider=%s reason=sensitive_items",
            provider_name,
        )
    else:
        payload = build_planning_payload(
            selected_date.isoformat(),
            tasks,
            blocks,
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes"),
        )
        payload["history"] = {
            "completed_tasks": [
                {
                    "title": task.title,
                    "estimated_minutes": task.estimated_minutes,
                    "actual_minutes": task.actual_minutes,
                    "due_date": task.due_date.isoformat(),
                    "completed_at": (
                        task.completed_at.isoformat(timespec="minutes")
                        if task.completed_at
                        else None
                    ),
                }
                for task in historical_tasks
                if task.status == "Done" and not task.sensitive
            ][-30:],
            "prior_plan_items": [
                item
                for item in historical_items
                if not item.get("sensitive")
            ][-50:],
        }
        payload["allow_overtime_planning"] = allow_overtime
        payload["capacity_metrics"] = {
            "workday_capacity_minutes": fallback_result.workday_capacity_minutes,
            "meeting_minutes": fallback_result.meeting_minutes,
            "task_effort_minutes": fallback_result.task_effort_minutes,
            "available_focus_minutes": fallback_result.available_focus_minutes,
            "scheduled_task_minutes": fallback_result.scheduled_task_minutes,
            "unscheduled_overload_minutes": fallback_result.overload_minutes,
            "total_utilized_minutes": fallback_result.total_utilized_minutes,
            "total_demand_minutes": fallback_result.total_demand_minutes,
            "remaining_capacity_minutes": (
                fallback_result.remaining_capacity_minutes
            ),
            "utilization_percent": fallback_result.utilization_percent,
        }
        try:
            if provider == "Ollama Local Model":
                call_result = call_ollama(
                    provider_config["ollama_base_url"],
                    provider_config["ollama_model"],
                    payload,
                )
            elif provider == "OpenAI":
                call_result = call_openai(
                    provider_config["openai_api_key"],
                    provider_config["openai_model"],
                    payload,
                )
            else:
                call_result = call_anthropic(
                    provider_config["anthropic_api_key"],
                    provider_config["anthropic_model"],
                    payload,
                )
            provider_result = call_result.response
            provider_status = call_result.status
        except AIProviderError as error:
            provider_status = ProviderStatus(
                provider_name=provider_name,
                model_name=model_name,
                success=False,
                fallback_used=True,
                fallback_reason="provider_error",
                technical_error=error.technical_error,
            )

    local_summary = _capacity_summary(fallback_result)
    if provider_status.success and provider_result is not None:
        recommendations = provider_result["recommendations"]
        rendered_insights = provider_result["adaptive_insights"]
        summary = provider_result["productivity_summary"]
    else:
        recommendations = _fallback_recommendations(fallback_result)
        rendered_insights = adaptive_insights
        summary = local_summary
    db.save_daily_plan(fallback_result, summary)
    st.session_state["dashboard_plan"] = {
        "date": selected_date,
        "include_overdue": include_overdue,
        "result": fallback_result,
        "provider_result": provider_result,
        "productivity_summary": summary,
        "recommendations": recommendations,
        "adaptive_insights": rendered_insights,
        "provider": provider,
        "provider_status": provider_status,
    }


def _provider_identity(
    provider: str,
    settings: dict[str, str],
) -> tuple[str, str]:
    config = _resolved_provider_config(settings)
    if provider == "Ollama Local Model":
        return "Ollama", config["ollama_model"]
    if provider == "OpenAI":
        return "OpenAI", config["openai_model"]
    return "Anthropic", config["anthropic_model"]


def _render_generated_plan(state: dict[str, Any]) -> None:
    result: PlanResult = state["result"]
    provider_result = state["provider_result"]

    st.subheader("Workday Metrics")
    _render_kpi_cards(result)

    schedule_column, summary_column = st.columns([1.35, 1])
    with schedule_column:
        st.subheader("Recommended Schedule")
        _render_schedule_section(result, provider_result)
    with summary_column:
        st.subheader("Productivity Summary")
        with st.container(border=True):
            st.write(state["productivity_summary"])
            _render_capacity_bar(result)
            provider_overload = (
                str(provider_result.get("overload_warning", "")).strip()
                if provider_result
                else ""
            )
            if result.is_overloaded:
                st.warning(
                    provider_overload
                    or (
                        "Required task effort exceeds the remaining in-workday "
                        "focus capacity."
                    )
                )

    recommendations = state["recommendations"]
    adaptive_insights = state["adaptive_insights"]

    st.subheader("Planning Intelligence")
    recommendation_card, insight_card, status_card = st.columns(3)
    with recommendation_card:
        with st.container(border=True):
            st.subheader("Recommendations")
            for recommendation in recommendations:
                st.write(f"→ {recommendation}")
    with insight_card:
        with st.container(border=True):
            st.subheader("Adaptive Insights")
            for insight in adaptive_insights:
                st.write(f"◆ {insight}")
    with status_card:
        with st.container(border=True):
            _render_ai_status(state.get("provider", "AI provider"), state)


def _render_schedule_section(
    result: PlanResult,
    provider_result: dict[str, Any] | None,
) -> None:
    if provider_result and provider_result.get("recommended_schedule"):
        for item in provider_result["recommended_schedule"]:
            if not isinstance(item, dict):
                continue
            start_text = item.get("start_time", "")
            end_text = item.get("end_time", "")
            _render_schedule_card(
                timing=(
                    f"{start_text} – {end_text}"
                    if start_text or end_text
                    else "Flexible"
                ),
                title=str(item.get("title", "Planned work")),
                priority=str(item.get("priority", "AI")),
                duration=str(item.get("estimated_duration", "Planned block")),
                detail=str(item.get("rationale", "AI-selected focus window")),
                overtime=bool(item.get("overtime")),
            )
    elif result.items:
        for item in result.items:
            duration = int(
                (item.end_time - item.start_time).total_seconds() // 60
            )
            _render_schedule_card(
                timing=(
                    f"{item.start_time:%I:%M %p} – "
                    f"{item.end_time:%I:%M %p}"
                ),
                title=item.title,
                priority=item.priority,
                duration=format_minutes(duration),
                detail=(
                    "Sensitive task"
                    if item.sensitive
                    else "Focused task block"
                ),
                overtime=item.overtime,
            )
    else:
        st.markdown(
            """
            <div class="empty-state">
              <strong>No tasks need scheduling.</strong>
              Add a pending task or choose another planning date.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if result.unscheduled_tasks:
        with st.expander(f"Unscheduled ({len(result.unscheduled_tasks)})"):
            for task in result.unscheduled_tasks:
                remaining = result.unscheduled_minutes.get(
                    task.id or 0, task.estimated_minutes
                )
                st.write(
                    f"{task.title} - {task.priority} - "
                    f"{format_minutes(remaining)} remaining"
                )


def _render_schedule_card(
    timing: str,
    title: str,
    priority: str,
    duration: str,
    detail: str,
    overtime: bool,
) -> None:
    with st.container(border=True):
        time_column, task_column, priority_column = st.columns(
            [1.25, 2.5, 1], vertical_alignment="center"
        )
        time_column.markdown(
            f'<span class="time-badge">{escape(timing)}</span>',
            unsafe_allow_html=True,
        )
        task_column.markdown(f"**{escape(title)}**")
        task_column.caption(f"{duration} · {detail}")
        priority_class = (
            priority.lower()
            if priority.lower() in {"high", "medium", "low"}
            else ""
        )
        overtime_badge = (
            '<br><span class="badge badge-overtime">OVERTIME</span>'
            if overtime
            else ""
        )
        priority_column.markdown(
            f'<span class="badge badge-{priority_class}">{escape(priority)}</span>'
            f"{overtime_badge}",
            unsafe_allow_html=True,
        )


def _render_kpi_cards(result: PlanResult) -> None:
    values = [
        ("◷", "Workday Capacity", format_hours(result.workday_capacity_minutes), ""),
        ("◉", "Meeting Hours", format_hours(result.meeting_minutes), ""),
        ("◇", "Task Effort Hours", format_hours(result.task_effort_minutes), ""),
        ("✦", "Available Focus Hours", format_hours(result.available_focus_minutes), ""),
        ("▶", "Scheduled Task Hours", format_hours(result.scheduled_task_minutes), ""),
        (
            "▲",
            "Overload Hours",
            format_hours(result.overload_minutes),
            "kpi-bad" if result.overload_minutes else "kpi-good",
        ),
        (
            "◫",
            "Total Demand Hours",
            format_hours(result.total_demand_minutes),
            "kpi-bad" if result.is_overloaded else "",
        ),
        (
            "◌",
            "Remaining Capacity",
            format_hours(result.remaining_capacity_minutes),
            "kpi-good",
        ),
        ("↗", "Utilization", f"{result.utilization_percent:.1f}%", ""),
        (
            "●",
            "Overload Status",
            "Overbooked" if result.utilization_percent > 100 else "On track",
            "kpi-bad" if result.is_overloaded else "kpi-good",
        ),
    ]
    cards = "".join(
        (
            '<div class="kpi-card">'
            f'<div class="kpi-icon">{escape(icon)}</div>'
            f'<div class="kpi-label">{escape(label)}</div>'
            f'<div class="kpi-value {css_class}">{escape(value)}</div>'
            "</div>"
        )
        for icon, label, value, css_class in values
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def _render_capacity_bar(result: PlanResult) -> None:
    capacity = max(1, result.workday_capacity_minutes)
    meeting = min(100, result.meeting_minutes / capacity * 100)
    tasks = min(100 - meeting, result.scheduled_task_minutes / capacity * 100)
    remaining = max(0, 100 - meeting - tasks)
    st.markdown(
        f"""
        <div class="capacity-bar">
          <div class="bar-meeting" style="width:{meeting:.2f}%"></div>
          <div class="bar-task" style="width:{tasks:.2f}%"></div>
          <div class="bar-remaining" style="width:{remaining:.2f}%"></div>
        </div>
        <div class="legend">
          <span><i style="color:#ff3b67">■</i> Meetings <b>{escape(format_hours(result.meeting_minutes))}</b></span>
          <span><i style="color:#4f8cff">■</i> Tasks <b>{escape(format_hours(result.scheduled_task_minutes))}</b></span>
          <span><i style="color:#38d996">■</i> Remaining <b>{escape(format_hours(result.remaining_capacity_minutes))}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _fallback_recommendations(result: PlanResult) -> list[str]:
    recommendations = ["Protect the scheduled task blocks from interruptions."]
    if result.unscheduled_tasks:
        recommendations.append(
            "Defer or split unscheduled tasks into smaller work blocks."
        )
    if result.is_overloaded:
        recommendations.append(
            "Reduce scope or move lower-priority work to another day."
        )
    return recommendations


def _capacity_summary(result: PlanResult) -> str:
    return (
        f"Total demand is {format_hours(result.total_demand_minutes)} against "
        f"{format_hours(result.workday_capacity_minutes)} of workday capacity. "
        f"Meetings require {format_hours(result.meeting_minutes)}, task effort "
        f"requires {format_hours(result.task_effort_minutes)}, scheduled tasks "
        f"occupy {format_hours(result.scheduled_task_minutes)}, and "
        f"{format_hours(result.remaining_capacity_minutes)} remain available."
    )


def _render_planning_inputs(
    selected_date: date, include_overdue: bool
) -> None:
    # Query again at render time; current inputs never come from session state.
    due_tasks = db.get_tasks_due_on(selected_date)
    overdue_tasks = db.get_overdue_pending_tasks(selected_date)
    future_tasks = db.get_future_tasks_after(selected_date)
    blocks = db.get_calendar_blocks(selected_date)

    st.subheader("Planning Inputs")
    action_column, calendar_action_column = st.columns(2)
    with action_column:
        confirm_tasks = st.checkbox(
            "Confirm clear tasks for selected date",
            key=f"confirm_clear_tasks_{selected_date.isoformat()}",
        )
        if st.button(
            "Clear tasks for selected date",
            disabled=not confirm_tasks,
            key=f"clear_tasks_{selected_date.isoformat()}",
        ):
            deleted = db.delete_tasks_for_date(selected_date)
            db.delete_daily_plans_for_date(selected_date)
            st.session_state.pop("dashboard_plan", None)
            st.success(
                f"Cleared {deleted} task(s) due on "
                f"{selected_date:%b %d, %Y}."
            )
            st.rerun()
    with calendar_action_column:
        confirm_blocks = st.checkbox(
            "Confirm clear calendar blocks for selected date",
            key=f"confirm_clear_blocks_{selected_date.isoformat()}",
        )
        if st.button(
            "Clear calendar blocks for selected date",
            disabled=not confirm_blocks,
            key=f"clear_blocks_{selected_date.isoformat()}",
        ):
            deleted = db.delete_calendar_blocks_for_date(selected_date)
            db.delete_daily_plans_for_date(selected_date)
            st.session_state.pop("dashboard_plan", None)
            st.success(
                f"Cleared {deleted} calendar block(s) on "
                f"{selected_date:%b %d, %Y}."
            )
            st.rerun()

    left, right = st.columns(2)
    with left:
        st.write("**Tasks due on selected date**")
        if not due_tasks:
            st.write("No pending tasks are due on this date.")
        for task in due_tasks:
            sensitive = " - Sensitive" if task.sensitive else ""
            st.write(
                f"{task.title} - {task.priority} - "
                f"{format_minutes(task.estimated_minutes)}{sensitive}"
            )
            actual = st.number_input(
                f"Actual minutes for {task.title}",
                min_value=1,
                max_value=1440,
                value=task.planned_minutes or task.estimated_minutes,
                key=f"actual_{task.id}",
            )
            if st.button("Mark Done", key=f"done_{task.id}"):
                db.complete_task(task.id or 0, int(actual))
                st.session_state.pop("dashboard_plan", None)
                st.rerun()

        if include_overdue:
            st.write("**Overdue tasks carried forward**")
            if not overdue_tasks:
                st.write("No overdue pending tasks.")
            for task in overdue_tasks:
                sensitive = " · Sensitive" if task.sensitive else ""
                with st.container(border=True):
                    st.markdown(
                        f"<strong>{escape(task.title)}</strong> "
                        '<span class="badge badge-high">Overdue</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Original due date: {task.due_date:%b %d}  \n"
                        f"Duration: {format_minutes(task.estimated_minutes)}"
                        f"{sensitive}"
                    )
                    actual = st.number_input(
                        f"Actual minutes for {task.title}",
                        min_value=1,
                        max_value=1440,
                        value=(
                            task.planned_minutes
                            or task.estimated_minutes
                        ),
                        key=f"actual_{task.id}",
                    )
                    if st.button("Mark Done", key=f"done_{task.id}"):
                        db.complete_task(task.id or 0, int(actual))
                        st.session_state.pop("dashboard_plan", None)
                        st.rerun()
        else:
            st.caption(
                "Overdue tasks are hidden. Enable carry-forward to include "
                "them."
            )

        st.write("**Future tasks not included**")
        if not future_tasks:
            st.write("No future pending tasks.")
        else:
            with st.expander(f"Future tasks ({len(future_tasks)})"):
                for task in future_tasks:
                    st.write(
                        f"{task.title} - due {task.due_date:%b %d} - "
                        f"{format_minutes(task.estimated_minutes)}"
                    )
    with right:
        st.write("**Calendar blocks**")
        if not blocks:
            st.write("No calendar blocks for this date.")
        for block in blocks:
            sensitive = " - Sensitive" if block.sensitive else ""
            source = (
                " - Outlook"
                if block.source == "microsoft_graph"
                else " - Manual"
            )
            st.write(
                f"{block.start_time:%I:%M %p}-{block.end_time:%I:%M %p} "
                f"{block.title} - {block.block_type}{source}{sensitive}"
            )


def add_work_item_page() -> None:
    st.title("Add Work Item")
    task_tab, calendar_tab = st.tabs(["Task", "Calendar Block"])
    with task_tab:
        _task_form()
    with calendar_tab:
        _calendar_form()


def _task_form() -> None:
    with st.form("task_form", clear_on_submit=True):
        title = st.text_input("Task title")
        col1, col2, col3 = st.columns(3)
        priority = col1.selectbox(
            "Priority", ["High", "Medium", "Low"], index=1
        )
        duration = col2.number_input(
            "Estimated duration (minutes)",
            min_value=5,
            max_value=480,
            value=30,
            step=5,
        )
        energy = col3.selectbox(
            "Energy level", ["High", "Medium", "Low"], index=1
        )
        due_date = st.date_input("Due date", value=date.today())
        sensitive = st.toggle("Sensitive task")
        status = st.selectbox("Status", ["Pending", "Done"])
        submitted = st.form_submit_button("Save task", type="primary")
        if submitted:
            if not title.strip():
                st.error("Task title is required.")
            else:
                clean_title = title.strip()
                db.add_task(
                    Task(
                        id=None,
                        title=clean_title,
                        priority=priority,
                        estimated_minutes=int(duration),
                        due_date=due_date,
                        energy_level=energy,
                        sensitive=sensitive,
                        status=status,
                        task_category=infer_task_category(clean_title),
                    )
                )
                st.session_state.pop("dashboard_plan", None)
                st.success("Task saved locally.")


def _calendar_form() -> None:
    with st.form("calendar_form", clear_on_submit=True):
        title = st.text_input("Title")
        block_date = st.date_input("Date", value=date.today())
        col1, col2 = st.columns(2)
        start = col1.time_input("Start time", value=time(9, 0))
        end = col2.time_input("End time", value=time(10, 0))
        block_type = st.selectbox(
            "Type", ["Meeting", "Focus", "Break", "Personal"]
        )
        sensitive = st.toggle("Sensitive calendar block")
        submitted = st.form_submit_button(
            "Save calendar block", type="primary"
        )
        if submitted:
            start_dt = datetime.combine(block_date, start)
            end_dt = datetime.combine(block_date, end)
            if not title.strip():
                st.error("Block title is required.")
            elif end_dt <= start_dt:
                st.error("End time must be after start time.")
            elif db.has_calendar_conflict(start_dt, end_dt):
                st.error("This block overlaps an existing calendar block.")
            else:
                db.add_calendar_block(
                    CalendarBlock(
                        id=None,
                        title=title.strip(),
                        start_time=start_dt,
                        end_time=end_dt,
                        block_type=block_type,
                        sensitive=sensitive,
                    )
                )
                st.session_state.pop("dashboard_plan", None)
                st.success("Calendar block saved locally.")


def settings_page() -> None:
    st.title("Settings")
    settings = db.get_settings()
    resolved = _resolved_provider_config(settings)
    current_provider = settings.get("ai_provider", PROVIDERS[0])
    if current_provider not in PROVIDERS:
        current_provider = PROVIDERS[0]

    provider = st.selectbox(
        "AI Provider",
        PROVIDERS,
        index=PROVIDERS.index(current_provider),
    )

    with st.form("settings_form"):
        if provider == "Ollama Local Model":
            st.info(
                "Uses a local Ollama model running on your machine. "
                "No external API key required."
            )
            ollama_url = st.text_input(
                "Ollama Base URL",
                value=resolved["ollama_base_url"],
            )
            ollama_model = st.text_input(
                "Ollama Model",
                value=resolved["ollama_model"],
            )
        elif provider == "OpenAI":
            st.warning(
                "Uses OpenAI for AI-generated planning. "
                "Do not use for sensitive work items."
            )
            saved_openai_key = settings.get("openai_api_key", "").strip()
            if saved_openai_key:
                st.caption(
                    f"Saved key: {_masked_secret(saved_openai_key)}"
                )
            elif os.getenv("OPENAI_API_KEY", "").strip():
                st.caption("Using API key from environment variable")
            openai_key = st.text_input(
                "OpenAI API Key",
                value="",
                type="password",
                placeholder="Leave blank to keep the saved key",
            )
            openai_model = st.text_input(
                "OpenAI Model",
                value=resolved["openai_model"],
            )
        else:
            st.warning(
                "Uses Anthropic Claude for AI-generated planning. "
                "Do not use for sensitive work items."
            )
            saved_anthropic_key = settings.get(
                "anthropic_api_key", ""
            ).strip()
            if saved_anthropic_key:
                st.caption(
                    f"Saved key: {_masked_secret(saved_anthropic_key)}"
                )
            elif os.getenv("ANTHROPIC_API_KEY", "").strip():
                st.caption("Using API key from environment variable")
            anthropic_key = st.text_input(
                "Anthropic API Key",
                value="",
                type="password",
                placeholder="Leave blank to keep the saved key",
            )
            anthropic_model = st.text_input(
                "Anthropic Model",
                value=resolved["anthropic_model"],
            )

        col1, col2 = st.columns(2)
        workday_start = col1.time_input(
            "Workday start",
            parse_time(settings.get("workday_start", ""), time(9, 0)),
        )
        workday_end = col2.time_input(
            "Workday end",
            parse_time(settings.get("workday_end", ""), time(17, 0)),
        )
        allow_overtime = st.toggle(
            "Allow overtime planning",
            value=settings.get("allow_overtime", "false") == "true",
            help="When enabled, remaining tasks may be scheduled after workday end.",
        )
        submitted = st.form_submit_button("Save settings", type="primary")
        if submitted:
            if workday_end <= workday_start:
                st.error("Workday end must be after workday start.")
            else:
                db.set_setting("ai_provider", provider)
                db.set_setting(
                    "workday_start",
                    workday_start.isoformat(timespec="minutes"),
                )
                db.set_setting(
                    "workday_end", workday_end.isoformat(timespec="minutes")
                )
                db.set_setting(
                    "allow_overtime", str(allow_overtime).lower()
                )
                if provider == "Ollama Local Model":
                    db.set_setting("ollama_base_url", ollama_url.strip())
                    db.set_setting("ollama_model", ollama_model.strip())
                elif provider == "OpenAI":
                    if openai_key.strip():
                        db.set_setting("openai_api_key", openai_key.strip())
                    db.set_setting("openai_model", openai_model.strip())
                else:
                    if anthropic_key.strip():
                        db.set_setting(
                            "anthropic_api_key", anthropic_key.strip()
                        )
                    db.set_setting(
                        "anthropic_model",
                        anthropic_model.strip(),
                    )
                st.success("Settings saved locally.")

    if provider == "OpenAI":
        saved = bool(settings.get("openai_api_key", "").strip())
        if st.button(
            "Clear saved OpenAI API key",
            disabled=not saved,
            key="clear_openai_key",
        ):
            db.set_setting("openai_api_key", "")
            st.session_state.pop("dashboard_plan", None)
            st.rerun()
    elif provider == "Anthropic":
        saved = bool(settings.get("anthropic_api_key", "").strip())
        if st.button(
            "Clear saved Anthropic API key",
            disabled=not saved,
            key="clear_anthropic_key",
        ):
            db.set_setting("anthropic_api_key", "")
            st.session_state.pop("dashboard_plan", None)
            st.rerun()

    st.divider()
    _render_configuration_status(settings)
    st.divider()
    st.subheader("Database Diagnostics")
    if st.button("Clear Demo Data / Reset Data"):
        db.clear_demo_data()
        st.session_state.pop("dashboard_plan", None)
        st.success(
            "Tasks, calendar blocks, plans, and utilization history cleared. "
            "Settings and credentials were preserved."
        )
    diagnostics = db.get_database_diagnostics()
    st.code(diagnostics["path"], language=None)
    diagnostic_columns = st.columns(3)
    diagnostic_columns[0].metric("Task count", diagnostics["tasks"])
    diagnostic_columns[1].metric(
        "Calendar block count", diagnostics["calendar_blocks"]
    )
    diagnostic_columns[2].metric(
        "Daily plan count", diagnostics["daily_plans"]
    )


def _render_configuration_status(settings: dict[str, str]) -> None:
    resolved = _resolved_provider_config(settings)
    openai_source = _secret_source(
        settings, "openai_api_key", "OPENAI_API_KEY"
    )
    anthropic_source = _secret_source(
        settings, "anthropic_api_key", "ANTHROPIC_API_KEY"
    )
    graph_configured = all(
        settings.get(key, "").strip()
        for key in (
            "graph_tenant_id",
            "graph_client_id",
            "graph_client_secret",
            "graph_calendar_user_email",
        )
    )
    st.subheader("Configuration Status")
    columns = st.columns(2)
    with columns[0]:
        with st.container(border=True):
            st.write(f"**OpenAI:** {openai_source}")
            st.caption(f"Model: {resolved['openai_model']}")
            st.write(f"**Anthropic:** {anthropic_source}")
            st.caption(f"Model: {resolved['anthropic_model']}")
    with columns[1]:
        with st.container(border=True):
            st.write("**Ollama:** Base URL and model configured")
            st.caption(
                f"{resolved['ollama_base_url']} · {resolved['ollama_model']}"
            )
            st.write(
                "**Microsoft Graph:** "
                + ("Configured" if graph_configured else "Not configured")
            )


def calendar_import_page() -> None:
    st.title("Calendar Import")
    st.caption(
        "Import Outlook meetings through Microsoft Graph app credentials. "
        "Microsoft passwords are never requested or stored."
    )
    settings = db.get_settings()

    with st.form("graph_settings_form"):
        tenant_id = st.text_input(
            "Tenant ID", value=settings.get("graph_tenant_id", "")
        )
        client_id = st.text_input(
            "Client ID", value=settings.get("graph_client_id", "")
        )
        saved_graph_secret = settings.get(
            "graph_client_secret", ""
        ).strip()
        if saved_graph_secret:
            st.caption(
                f"Saved secret: {_masked_secret(saved_graph_secret)}"
            )
        client_secret = st.text_input(
            "Client Secret",
            value="",
            type="password",
            placeholder="Leave blank to keep the saved secret",
        )
        redirect_uri = st.text_input(
            "Redirect URI",
            value=settings.get(
                "graph_redirect_uri", "http://localhost:8501"
            ),
        )
        calendar_email = st.text_input(
            "Calendar User Email",
            value=settings.get("graph_calendar_user_email", ""),
        )
        graph_scope = st.text_input(
            "Graph Scope",
            value=settings.get("graph_scope", "Calendars.Read"),
        )
        if st.form_submit_button(
            "Save Microsoft Graph Settings", type="primary"
        ):
            db.set_setting("graph_tenant_id", tenant_id.strip())
            db.set_setting("graph_client_id", client_id.strip())
            if client_secret.strip():
                db.set_setting("graph_client_secret", client_secret.strip())
            db.set_setting(
                "graph_redirect_uri",
                redirect_uri.strip() or "http://localhost:8501",
            )
            db.set_setting(
                "graph_calendar_user_email", calendar_email.strip()
            )
            db.set_setting(
                "graph_scope", graph_scope.strip() or "Calendars.Read"
            )
            st.success("Microsoft Graph settings saved locally.")

    if st.button(
        "Clear saved Client Secret",
        disabled=not bool(
            settings.get("graph_client_secret", "").strip()
        ),
        key="clear_graph_client_secret",
    ):
        db.set_setting("graph_client_secret", "")
        st.rerun()

    st.info(
        "This MVP uses app-only client credentials. The registered Azure app "
        "must have Calendars.Read application permission with admin consent. "
        "The redirect URI is stored for future delegated OAuth support."
    )
    if st.button("Test Connection"):
        try:
            message = test_graph_connection(db.get_settings())
            st.success(message)
        except GraphIntegrationError as error:
            st.error(str(error))

    st.subheader("Import Meetings")
    planning_date = st.date_input("Planning Date", value=date.today())
    skip_duplicates = st.checkbox("Skip duplicates", value=True)
    replace_existing = st.checkbox(
        "Replace existing imported meetings for this date", value=False
    )
    if st.button("Import Meetings", type="primary"):
        try:
            meetings = fetch_graph_meetings(
                db.get_settings(), planning_date
            )
            imported, skipped = db.import_calendar_blocks(
                planning_date,
                meetings,
                skip_duplicates=skip_duplicates,
                replace_existing=replace_existing,
            )
            st.session_state.pop("dashboard_plan", None)
            st.success(
                f"Imported {imported} meeting(s); skipped {skipped} duplicate(s)."
            )
        except GraphIntegrationError as error:
            st.error(str(error))


def my_tasks_page() -> None:
    st.markdown('<div class="eyebrow">Work inventory</div>', unsafe_allow_html=True)
    st.title("My Tasks")
    tasks = db.get_tasks()
    pending = [task for task in tasks if task.status == "Pending"]
    completed = [task for task in tasks if task.status == "Done"]
    summary = st.columns(3)
    summary[0].metric("Pending", len(pending))
    summary[1].metric("Completed", len(completed))
    summary[2].metric(
        "Pending effort",
        format_hours(sum(task.estimated_minutes for task in pending)),
    )

    pending_tab, completed_tab = st.tabs(
        [f"Pending ({len(pending)})", f"Completed ({len(completed)})"]
    )
    with pending_tab:
        if not pending:
            st.info("No pending tasks. Add a work item to get started.")
        for task in pending:
            with st.container(border=True):
                details, actual_col, action_col = st.columns(
                    [3, 1.25, .85], vertical_alignment="center"
                )
                details.markdown(f"**{task.title}**")
                details.caption(
                    f"{task.priority} priority · {task.energy_level} energy · "
                    f"Due {task.due_date:%b %d} · "
                    f"{format_minutes(task.estimated_minutes)}"
                )
                actual = actual_col.number_input(
                    "Actual minutes",
                    min_value=1,
                    max_value=1440,
                    value=task.planned_minutes or task.estimated_minutes,
                    key=f"my_actual_{task.id}",
                )
                if action_col.button(
                    "Mark Done", key=f"my_done_{task.id}", width="stretch"
                ):
                    db.complete_task(task.id or 0, int(actual))
                    st.session_state.pop("dashboard_plan", None)
                    st.rerun()
    with completed_tab:
        if not completed:
            st.info("Completed tasks will appear here.")
        for task in completed:
            with st.container(border=True):
                st.markdown(f"**{task.title}**")
                actual = task.actual_minutes or task.estimated_minutes
                completed_text = (
                    task.completed_at.strftime("%b %d, %Y")
                    if task.completed_at
                    else "Recorded"
                )
                st.caption(
                    f"{completed_text} · {format_minutes(actual)} actual · "
                    f"{task.task_category}"
                )


def history_analytics_page() -> None:
    st.markdown('<div class="eyebrow">Trends</div>', unsafe_allow_html=True)
    st.title("History & Analytics")
    settings = db.get_settings()
    start = parse_time(settings.get("workday_start", ""), time(9, 0))
    end = parse_time(settings.get("workday_end", ""), time(17, 0))
    end_date = st.date_input("Analytics through", value=date.today())
    with st.container(border=True):
        _render_utilization_chart(end_date, start, end)
    tasks = db.get_tasks()
    completed = [task for task in tasks if task.status == "Done"]
    if completed:
        actual_minutes = sum(
            task.actual_minutes or task.estimated_minutes for task in completed
        )
        columns = st.columns(3)
        columns[0].metric("Completed tasks", len(completed))
        columns[1].metric("Recorded effort", format_hours(actual_minutes))
        columns[2].metric(
            "Average task",
            format_minutes(round(actual_minutes / len(completed))),
        )
    else:
        st.info("Complete tasks to build historical productivity insights.")


def _render_sidebar() -> str:
    st.sidebar.markdown("## AI Workday Planner")
    st.sidebar.caption("LOCAL-FIRST PRODUCTIVITY")
    st.sidebar.divider()
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"
    active = st.session_state["active_page"]
    valid_pages = {label for label, _ in NAV_ITEMS}
    if active not in valid_pages:
        active = "Dashboard"
        st.session_state["active_page"] = active
    for label, icon in NAV_ITEMS:
        if st.sidebar.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            type="primary" if active == label else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = label
            st.rerun()
    st.sidebar.divider()
    st.sidebar.markdown(
        '<div style="color:#7f8aa3;font-size:.75rem">● SQLite connected<br>'
        "Your planning data stays local.<br><br>Version 1.0</div>",
        unsafe_allow_html=True,
    )
    return active


page = _render_sidebar()

if page == "Dashboard":
    dashboard_page()
elif page == "Add Work Item":
    add_work_item_page()
elif page == "Calendar Import":
    calendar_import_page()
elif page == "My Tasks":
    my_tasks_page()
elif page == "History & Analytics":
    history_analytics_page()
elif page == "Settings":
    settings_page()
