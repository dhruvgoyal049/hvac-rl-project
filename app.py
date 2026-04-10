"""
app.py — Smart HVAC Energy Optimization · Interactive Dashboard
===============================================================
Run with:  streamlit run app.py
Requires:  hvac_ppo_model.zip  (produced by train.py)
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Import the environment from train.py (same directory) ─────────────────────
sys.path.insert(0, os.path.dirname(__file__))
try:
    from train import HVACEnv, ACTION_LABELS, COMFORT_LOW, COMFORT_HIGH, ENERGY_MAP
except ImportError:
    st.error("Could not import `train.py`. Make sure it lives in the same folder as `app.py`.")
    st.stop()

try:
    from stable_baselines3 import PPO
except ImportError:
    st.error("`stable-baselines3` is not installed.  Run:  pip install stable-baselines3")
    st.stop()

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="HVAC simulation",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — minimal light theme
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
:root {
    --bg: #f6f7f9;
    --surface: #ffffff;
    --border: #d0d5dd;
    --text: #1a1a1a;
    --muted: #5c636a;
    --accent: #1a5fb4;
}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stHeader"], [data-testid="stSidebar"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif !important;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: var(--text) !important;
}

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

[data-testid="metric-container"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 12px 14px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.35rem !important;
    color: var(--text) !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.8rem !important;
    color: var(--muted) !important;
}
[data-testid="stMetricDelta"] svg { display: none; }

[data-testid="baseButton-primary"] {
    background: var(--accent) !important;
    color: #fff !important;
    border-radius: 4px !important;
}

hr { border-color: var(--border) !important; }
.block-container { padding-top: 1rem !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# MODEL LOADER  (cached so we only load once per session)
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_model_path(path: str) -> str:
    """Resolve model path relative to app directory when needed."""
    if os.path.isabs(path):
        return path
    return os.path.join(APP_DIR, path)


def _default_model_path() -> str:
    """Pick a sensible default model path if available."""
    candidates = [
        os.path.join(APP_DIR, "hvac_ppo_model.zip"),
        os.path.join(APP_DIR, "best_model", "best_model.zip"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return os.path.join(APP_DIR, "hvac_ppo_model.zip")


MODEL_PATH = _default_model_path()

@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_time: float):
    # modified_time participates in cache key, so retraining same filename reloads model.
    if not os.path.exists(path):
        return None
    return PPO.load(path)

# ──────────────────────────────────────────────────────────────────────────────
# SIMULATION RUNNER
# ──────────────────────────────────────────────────────────────────────────────

def run_episode(model, indoor_start: float, outdoor_base: float, occupancy: int):
    """
    Runs a single 24-step deterministic episode and returns a dict of logs.
    If model is None, falls back to a heuristic rule-based controller.
    """
    env = HVACEnv(max_steps=24)
    obs, _ = env.reset(options={
        "indoor_temp":  indoor_start,
        "outdoor_base": outdoor_base,
        "occupancy":    occupancy,
        "start_hour":   0,
    })

    logs = {
        "hour":        [],
        "indoor":      [],
        "outdoor":     [],
        "action":      [],
        "action_name": [],
        "energy":      [],
        "discomfort":  [],
        "reward":      [],
    }

    done = False
    while not done:
        if model is not None:
            act, _ = model.predict(obs, deterministic=True)
            act = int(act)
        else:
            # Simple rule-based fallback
            indoor = float(obs[0])
            if indoor < COMFORT_LOW:
                act = 4 if indoor < COMFORT_LOW - 2 else 3
            elif indoor > COMFORT_HIGH:
                act = 2 if indoor > COMFORT_HIGH + 2 else 1
            else:
                act = 0

        logs["hour"].append(int(obs[2]))        # before step
        logs["indoor"].append(float(obs[0]))
        logs["outdoor"].append(float(obs[1]))

        obs, rew, terminated, truncated, info = env.step(act)

        logs["action"].append(act)
        logs["action_name"].append(ACTION_LABELS[act])
        # Prefer env-reported energy, but fall back to action map for robustness.
        step_energy = float(info.get("energy", ENERGY_MAP.get(act, 0.0)))
        logs["energy"].append(step_energy)
        logs["discomfort"].append(info["discomfort"])
        logs["reward"].append(rew)

        done = terminated or truncated

    return logs


def controller_probe(model) -> tuple[float, float]:
    """Quick sanity run to detect obviously degenerate policies."""
    probe_logs = run_episode(model, indoor_start=30.0, outdoor_base=35.0, occupancy=5)
    total_energy = float(sum(probe_logs["energy"]))
    avg_discomfort = float(sum(probe_logs["discomfort"]) / len(probe_logs["discomfort"]))
    return total_energy, avg_discomfort

# ──────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME HELPER
# ──────────────────────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(0,0,0,0)",
    font          = dict(family="system-ui, sans-serif", color="#1a1a1a", size=11),
    margin        = dict(l=50, r=20, t=36, b=36),
    legend        = dict(
        bgcolor     = "#ffffff",
        bordercolor = "#d0d5dd",
        borderwidth = 1,
        font        = dict(size=10, color="#1a1a1a"),
    ),
    hoverlabel = dict(
        bgcolor     = "#ffffff",
        bordercolor = "#d0d5dd",
        font        = dict(size=11, color="#1a1a1a"),
    ),
)

_AXIS = dict(gridcolor="#e8eaed", linecolor="#c5cad3", tickfont=dict(size=10, color="#5c636a"))

ACTION_COLORS = {
    0: "#6b7280",
    1: "#2563eb",
    2: "#1d4ed8",
    3: "#ca8a04",
    4: "#b45309",
}

# ──────────────────────────────────────────────────────────────────────────────
# CHART 1 — Temperature traces + comfort band
# ──────────────────────────────────────────────────────────────────────────────

def chart_temperature(logs: dict) -> go.Figure:
    hours   = logs["hour"]
    indoor  = logs["indoor"]
    outdoor = logs["outdoor"]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x    = hours + hours[::-1],
        y    = [COMFORT_HIGH] * len(hours) + [COMFORT_LOW] * len(hours),
        fill = "toself",
        fillcolor = "rgba(22,163,74,0.12)",
        line = dict(color="rgba(0,0,0,0)"),
        name = "Comfort zone",
        hoverinfo = "skip",
    ))
    fig.add_hline(y=COMFORT_LOW,  line=dict(color="#16a34a", dash="dot", width=1),
                  annotation_text="21°C", annotation_font_color="#166534",
                  annotation_font_size=10)
    fig.add_hline(y=COMFORT_HIGH, line=dict(color="#16a34a", dash="dot", width=1),
                  annotation_text="24°C", annotation_font_color="#166534",
                  annotation_font_size=10)

    fig.add_trace(go.Scatter(
        x     = hours,
        y     = outdoor,
        name  = "Outdoor",
        line  = dict(color="#64748b", width=2, dash="dash"),
        mode  = "lines",
        hovertemplate = "Hour %{x}h — Outdoor: %{y:.1f}°C<extra></extra>",
    ))

    # Indoor temperature (coloured by action)
    for i in range(len(hours) - 1):
        fig.add_trace(go.Scatter(
            x    = [hours[i], hours[i+1]],
            y    = [indoor[i], indoor[i+1]],
            mode = "lines",
            line = dict(color=ACTION_COLORS[logs["action"][i]], width=3),
            showlegend = False,
            hoverinfo  = "skip",
        ))

    # Invisible trace for indoor hover
    fig.add_trace(go.Scatter(
        x     = hours,
        y     = indoor,
        mode  = "markers",
        marker = dict(size=5, color=[ACTION_COLORS[a] for a in logs["action"]]),
        name  = "Indoor",
        hovertemplate = (
            "Hour %{x}h<br>"
            "Indoor: %{y:.1f}°C<br>"
            "Action: %{customdata}<extra></extra>"
        ),
        customdata = logs["action_name"],
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title  = dict(text="Temperature (24 h)", font=dict(size=13)),
        yaxis  = dict(**_AXIS, title="Temperature (°C)"),
        xaxis  = dict(**_AXIS, title="Hour of Day", tickmode="linear", tick0=0, dtick=2),
        height = 360,
    )
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# CHART 2 — HVAC Actions (coloured bar chart)
# ──────────────────────────────────────────────────────────────────────────────

def chart_actions(logs: dict) -> go.Figure:
    hours   = logs["hour"]
    actions = logs["action"]
    colors  = [ACTION_COLORS[a] for a in actions]
    names   = logs["action_name"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x             = hours,
        y             = actions,
        marker_color  = colors,
        text          = names,
        textposition  = "outside",
        textfont      = dict(size=8, color="#5c636a"),
        hovertemplate = "Hour %{x}h — %{text}<extra></extra>",
        name          = "HVAC Action",
    ))

    # Add legend-like annotations via invisible scatter points
    for action_id, label in ACTION_LABELS.items():
        fig.add_trace(go.Scatter(
            x    = [None], y=[None],
            mode = "markers",
            marker = dict(size=10, color=ACTION_COLORS[action_id], symbol="square"),
            name = label,
        ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title  = dict(text="HVAC action per hour", font=dict(size=13)),
        yaxis  = dict(
            **_AXIS,
            title     = "Action ID",
            tickmode  = "array",
            tickvals  = list(ACTION_LABELS.keys()),
            ticktext  = [f"{k} · {v}" for k, v in ACTION_LABELS.items()],
        ),
        xaxis  = dict(**_AXIS, title="Hour of Day", tickmode="linear", tick0=0, dtick=2),
        height = 320,
        barmode = "relative",
        showlegend = True,
    )
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# CHART 3 — Energy & Discomfort breakdown
# ──────────────────────────────────────────────────────────────────────────────

def chart_energy_discomfort(logs: dict) -> go.Figure:
    hours      = logs["hour"]
    energy     = logs["energy"]
    discomfort = logs["discomfort"]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Energy Consumption (kWh)", "Thermal Discomfort (°C)"),
        horizontal_spacing=0.12,
    )

    fig.add_trace(go.Bar(
        x=hours, y=energy,
        marker_color="#2563eb",
        name="Energy (kWh)",
        hovertemplate="Hour %{x}h — %{y:.1f} kWh<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=hours, y=discomfort,
        marker_color="#c2410c",
        name="Discomfort (°C)",
        hovertemplate="Hour %{x}h — %{y:.2f}°C off<extra></extra>",
    ), row=1, col=2)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title  = dict(text="Energy and discomfort", font=dict(size=13)),
        height = 300,
        showlegend = False,
    )
    for col in (1, 2):
        fig.update_xaxes(gridcolor="#e8eaed", linecolor="#c5cad3",
                         title_text="Hour",
                         tickmode="linear", tick0=0, dtick=4, row=1, col=col)
        fig.update_yaxes(gridcolor="#e8eaed", linecolor="#c5cad3", row=1, col=col)
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# CHART 4 — Cumulative reward
# ──────────────────────────────────────────────────────────────────────────────

def chart_cumulative_reward(logs: dict) -> go.Figure:
    hours   = logs["hour"]
    cum_rew = np.cumsum(logs["reward"]).tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x     = hours,
        y     = cum_rew,
        mode  = "lines+markers",
        line  = dict(color="#1a5fb4", width=2),
        marker = dict(size=4, color="#1a5fb4"),
        name  = "Cumulative reward",
        hovertemplate = "Hour %{x}h — %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title  = dict(text="Cumulative reward", font=dict(size=13)),
        yaxis  = dict(**_AXIS, title="Reward"),
        xaxis  = dict(**_AXIS, title="Hour of Day", tickmode="linear", tick0=0, dtick=2),
        height = 260,
    )
    return fig

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Settings")
    st.caption("24-hour episode parameters")

    st.subheader("Episode")

    indoor_start = st.slider(
        "Starting Indoor Temp (°C)",
        min_value = 10.0,
        max_value = 35.0,
        value     = 26.0,
        step      = 0.5,
        help      = "Initial indoor temperature at hour 0.",
    )

    outdoor_base = st.slider(
        "Outdoor Base Temp (°C)",
        min_value = -5.0,
        max_value = 38.0,
        value     = 18.0,
        step      = 0.5,
        help      = "Mean outdoor temperature; a sinusoidal daily curve is applied around this.",
    )

    occupancy = st.slider(
        "Occupancy Count",
        min_value = 0,
        max_value = 20,
        value     = 3,
        step      = 1,
        help      = "Number of people in the room (each adds a small heat gain).",
    )

    st.subheader("Model")

    model_file = st.text_input("Model path (.zip)", value=MODEL_PATH)

    st.caption("Review parameters above, then run.")
    run_btn = st.button("Run simulation", type="primary", width="stretch")

    st.markdown("---")
    st.caption(
        "Reward: R = −(0.4·E + 0.6·D). Comfort 21–24 °C. "
        "Actions: 0 off, 1–2 cool, 3–4 heat. PPO (SB3)."
    )

# ──────────────────────────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────────────────────────

st.title("HVAC energy / comfort (RL)")
st.caption("PPO agent or rule-based fallback. One simulated day per run.")

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE  (persist last result across reruns)
# ──────────────────────────────────────────────────────────────────────────────

if "logs" not in st.session_state:
    st.session_state["logs"]       = None
    st.session_state["model_ok"]   = False
    st.session_state["using_rl"]   = False
    st.session_state["probe_energy"] = None
    st.session_state["probe_discomfort"] = None

# ──────────────────────────────────────────────────────────────────────────────
# RUN
# ──────────────────────────────────────────────────────────────────────────────

if run_btn:
    with st.spinner("Loading model and running simulation …"):
        resolved_model_file = _resolve_model_path(model_file)
        model_mtime = os.path.getmtime(resolved_model_file) if os.path.exists(resolved_model_file) else -1.0
        model = load_model(resolved_model_file, model_mtime)
        if model is None:
            st.warning(
                f"Model file `{resolved_model_file}` not found. Using rule-based controller. "
                "Run `python train.py` to train the PPO model."
            )
            st.session_state["model_ok"] = False
            st.session_state["using_rl"] = False
            st.session_state["probe_energy"] = None
            st.session_state["probe_discomfort"] = None
        else:
            st.session_state["model_ok"] = True
            st.session_state["using_rl"] = True
            probe_energy, probe_discomfort = controller_probe(model)
            st.session_state["probe_energy"] = probe_energy
            st.session_state["probe_discomfort"] = probe_discomfort

        logs = run_episode(model, indoor_start, outdoor_base, occupancy)
        st.session_state["logs"] = logs

# ──────────────────────────────────────────────────────────────────────────────
# DISPLAY RESULTS
# ──────────────────────────────────────────────────────────────────────────────

logs = st.session_state["logs"]

if logs is None:
    # Placeholder before first run
    st.info("Use the sidebar, then click **Run simulation**. Train with `python train.py` if the model zip is missing.")
    st.stop()

# ── Controller badge ──────────────────────────────────────────────────────────
if st.session_state["using_rl"]:
    st.success("Controller: PPO (deterministic).")
    if st.session_state["probe_energy"] is not None:
        st.caption(
            f"Controller probe (30°C indoor, 35°C outdoor): "
            f"energy={st.session_state['probe_energy']:.1f} kWh, "
            f"avg discomfort={st.session_state['probe_discomfort']:.2f}°C"
        )
else:
    st.warning("Controller: rule-based fallback (no model loaded).")

# ── Summary statistics ────────────────────────────────────────────────────────
total_reward     = sum(logs["reward"])
total_energy     = sum(logs["energy"])
avg_discomfort   = sum(logs["discomfort"]) / len(logs["discomfort"])
pct_comfort      = 100.0 * sum(1 for d in logs["discomfort"] if d == 0) / len(logs["discomfort"])
peak_indoor      = max(logs["indoor"])
min_indoor       = min(logs["indoor"])
action_counts    = {v: logs["action_name"].count(v) for v in set(logs["action_name"])}
most_used_action = max(action_counts, key=action_counts.get)

# ── TOP METRICS ───────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        label = "Total Reward",
        value = f"{total_reward:.2f}",
        delta = "higher = better",
    )
with col2:
    st.metric(
        label = "Total Energy (kWh)",
        value = f"{total_energy:.1f}",
        delta = f"avg {total_energy/24:.2f}/hr",
    )
with col3:
    st.metric(
        label = "Avg Discomfort (°C)",
        value = f"{avg_discomfort:.2f}",
        delta = f"{pct_comfort:.0f}% in comfort zone",
    )
with col4:
    st.metric(
        label = "Indoor Range",
        value = f"{min_indoor:.1f}–{peak_indoor:.1f}°C",
        delta = f"span {peak_indoor - min_indoor:.1f}°C",
    )
with col5:
    st.metric(
        label = "Dominant Action",
        value = most_used_action.split()[0],
        delta = f"{action_counts[most_used_action]} of 24 hrs",
    )

st.markdown("---")

# ── CHART 1: Temperature ──────────────────────────────────────────────────────
st.plotly_chart(chart_temperature(logs), width="stretch", config={"displayModeBar": False})

# ── CHART 2: Actions ──────────────────────────────────────────────────────────
st.plotly_chart(chart_actions(logs), width="stretch", config={"displayModeBar": False})

# ── CHART 3 + 4 ───────────────────────────────────────────────────────────────
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(chart_energy_discomfort(logs), width="stretch", config={"displayModeBar": False})
with right:
    st.plotly_chart(chart_cumulative_reward(logs), width="stretch", config={"displayModeBar": False})

st.markdown("---")

# ── DETAILED TABLE ────────────────────────────────────────────────────────────
with st.expander("Hour-by-hour data", expanded=False):
    import pandas as pd
    df = pd.DataFrame({
        "Hour":        logs["hour"],
        "Indoor (°C)": [f"{v:.2f}" for v in logs["indoor"]],
        "Outdoor (°C)": [f"{v:.2f}" for v in logs["outdoor"]],
        "Action":      logs["action_name"],
        "Energy (kWh)": logs["energy"],
        "Discomfort (°C)": [f"{v:.3f}" for v in logs["discomfort"]],
        "Reward":      [f"{v:.4f}" for v in logs["reward"]],
    })
    st.dataframe(
        df.style.apply(
            lambda col: [
                "background-color:#ecfdf5;color:#166534"
                if float(d) == 0 else "background-color:#fff7ed;color:#9a3412"
                for d in col
            ] if col.name == "Discomfort (°C)" else [""] * len(col),
            axis=0,
        ),
        width="stretch",
        height=500,
    )