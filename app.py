"""
SIQ Suite — Streamlit Application
====================================
Scientific Insight Quotient (SIQ) Diagnostic

Run with:
    streamlit run app.py

Requires:
    pip install streamlit numpy scipy matplotlib plotly requests pandas

LLM backend configuration: edit config.py or set environment variables:
    GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
import sys
import os

# Make sure local modules are importable
sys.path.insert(0, os.path.dirname(__file__))

from config import (
    ACTIVE_PROVIDER, MODELS, AXIS_WEIGHTS,
    SIQ_MEAN, SIQ_STD, REFERENCE_ANCHORS,
    GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY,
)
from scoring_engine import (
    compute_siq, get_reference_siq_table,
    raw_composite_to_siq, siq_percentile, describe_axis,
)
from evaluator import evaluate_work, evaluate_test_response, aggregate_evaluations
from question_bank import QUESTIONS, quick_battery, full_battery, get_question_by_id
from llm_backend import LLMBackend


# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "SIQ — Scientific Insight Quotient",
    page_icon   = "🧠",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .siq-score { font-size: 72px; font-weight: 900; color: #1a1a2e; text-align: center; }
  .siq-label { font-size: 22px; font-weight: 600; color: #16213e; text-align: center; }
  .siq-ci    { font-size: 15px; color: #888; text-align: center; }
  .axis-card { background: #f8f9fa; border-radius: 12px; padding: 16px; margin: 8px 0; }
  .axis-name { font-weight: 700; font-size: 16px; }
  .axis-score{ font-size: 28px; font-weight: 800; }
  .provider-badge { padding: 4px 12px; border-radius: 20px; font-size: 13px; font-weight: 600; }
  .groq-badge    { background: #ff6b35; color: white; }
  .gemini-badge  { background: #4285f4; color: white; }
  .ollama-badge  { background: #27ae60; color: white; }
  .openai-badge  { background: #10a37f; color: white; }
  hr.divider { border: 2px solid #1a1a2e; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — provider configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")

    # Provider selection
    st.subheader("LLM Backend")
    provider_options = {
        "🟠 Groq (Free — Llama 3.3 70B)":        "groq",
        "🔵 Gemini (Free Tier — Flash 1.5)":      "gemini",
        "🟢 Ollama (Local — No API key)":          "ollama",
        "🟩 OpenAI (GPT-4o-mini — Paid)":          "openai",
    }
    chosen_label = st.selectbox(
        "Select provider",
        list(provider_options.keys()),
        index=0,
    )
    chosen_provider = provider_options[chosen_label]

    # API Key input (masked)
    st.markdown("**API Key** (if required):")
    if chosen_provider == "groq":
        api_key = st.text_input("Groq API Key", type="password",
                                value=GROQ_API_KEY if not GROQ_API_KEY.startswith("YOUR") else "",
                                placeholder="gsk_...")
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key
            import config; config.GROQ_API_KEY = api_key
        st.caption("Free — sign up at [console.groq.com](https://console.groq.com)")

    elif chosen_provider == "gemini":
        api_key = st.text_input("Gemini API Key", type="password",
                                value=GEMINI_API_KEY if not GEMINI_API_KEY.startswith("YOUR") else "",
                                placeholder="AIza...")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            import config; config.GEMINI_API_KEY = api_key
        st.caption("Free tier — sign up at [ai.google.dev](https://ai.google.dev)")

    elif chosen_provider == "ollama":
        st.info("No API key needed.\n\nMake sure Ollama is running:\n```\nollama serve\nollama pull mistral\n```")

    elif chosen_provider == "openai":
        api_key = st.text_input("OpenAI API Key", type="password",
                                value=OPENAI_API_KEY if not OPENAI_API_KEY.startswith("YOUR") else "",
                                placeholder="sk-...")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            import config; config.OPENAI_API_KEY = api_key
        st.caption("Paid — GPT-4o-mini ~$0.02-0.05 per eval")

    # Store chosen_provider in session state for render function access
    st.session_state.active_provider = chosen_provider

    # Model override
    import config as cfg
    cfg.ACTIVE_PROVIDER = chosen_provider

    # Connectivity test
    st.markdown("---")
    if st.button("🔌 Test Connection"):
        with st.spinner("Pinging LLM..."):
            try:
                backend = LLMBackend(st.session_state.get("active_provider", chosen_provider))
                result = backend.ping()
                if result["ok"]:
                    st.success(f"✅ Connected — `{result['message']}`")
                else:
                    st.error(f"❌ Failed: {result['message']}")
            except Exception as e:
                st.error(f"❌ {str(e)}")

    st.markdown("---")
    st.subheader("Test Mode")
    test_mode = st.radio(
        "Battery length",
        ["Quick (4 questions, ~1 hr)", "Full (18 questions, ~4 hrs)"],
        index=0,
    )
    use_quick = "Quick" in test_mode

    st.markdown("---")
    st.caption("SIQ Suite v1.0 · Mean=100 · SD=15")


# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_home, tab_test, tab_upload, tab_reference, tab_about = st.tabs([
    "🏠 Home",
    "📝 Diagnostic Test",
    "📄 Upload & Evaluate",
    "📊 Reference Scale",
    "ℹ️ About",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB: HOME
# ════════════════════════════════════════════════════════════════════════════
with tab_home:
    st.title("🧠 Scientific Insight Quotient (SIQ)")
    st.markdown("""
    **SIQ** is a diagnostic framework for measuring the quality of scientific thinking
    across four dimensions that distinguish paradigm-shifting scientists from competent practitioners.

    > *"The measure of intelligence is the ability to change."* — Albert Einstein

    ---
    """)

    col1, col2, col3, col4 = st.columns(4)
    axis_colors = {"Novelty": "#e74c3c", "Depth": "#3498db",
                   "Synthesis": "#2ecc71", "Predictive_Power": "#9b59b6"}
    axis_icons  = {"Novelty": "🌱", "Depth": "🔬", "Synthesis": "🔗", "Predictive_Power": "🎯"}

    for col, (axis, w) in zip([col1, col2, col3, col4], AXIS_WEIGHTS.items()):
        with col:
            st.markdown(f"### {axis_icons[axis]} {axis.replace('_', ' ')}")
            st.markdown(f"**Weight: {int(w*100)}%**")
            st.markdown(describe_axis(axis)[:180] + "...")

    st.markdown("---")
    st.subheader("How to use this tool")
    st.markdown("""
    **Option 1 — Diagnostic Test:** Take the interactive question battery. Each question is
    evaluated by the LLM on all four axes. Your responses are aggregated into a final SIQ score.

    **Option 2 — Upload Your Work:** Paste or upload any scientific text (paper, abstract,
    hypothesis, derivation). The LLM evaluates it on the four-axis rubric and provides
    detailed critique, strengths, and gaps.

    **Statistical note:** SIQ is scaled like an IQ (mean=100, SD=15). A score of 130+ puts you
    in the top 2% of this framework's reference population. 160+ is historically rare.
    """)

    # Quick-start reference snapshot
    st.markdown("---")
    st.subheader("Calibration Snapshot")
    ref_table = get_reference_siq_table()
    fig_ref = px.bar(
        x=[r[4] for r in ref_table[:10]],
        y=[r[0] for r in ref_table[:10]],
        orientation="h",
        labels={"x": "SIQ Score", "y": ""},
        color=[r[4] for r in ref_table[:10]],
        color_continuous_scale="viridis",
        title="Top 10 Reference Anchors"
    )
    fig_ref.update_layout(showlegend=False, coloraxis_showscale=False, height=350)
    fig_ref.update_xaxes(range=[130, 175])
    st.plotly_chart(fig_ref, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB: DIAGNOSTIC TEST
# ════════════════════════════════════════════════════════════════════════════
with tab_test:
    st.header("📝 Diagnostic Test")
    st.caption(
        "Answer each question below. When finished, click **Evaluate All** to score your responses."
    )

    battery = quick_battery() if use_quick else full_battery()

    # Initialize session state
    if "test_responses" not in st.session_state:
        st.session_state.test_responses = {}
    if "test_results" not in st.session_state:
        st.session_state.test_results = None
    if "final_siq" not in st.session_state:
        st.session_state.final_siq = None

    # Render question inputs
    for i, q in enumerate(battery):
        with st.expander(
            f"Q{i+1} [{q['id']}] {q['domain']} · {'⭐'*q['difficulty']} · ~{q['time_min']} min",
            expanded=(i == 0),
        ):
            st.markdown(f"**{q['question']}**")
            if q.get("context"):
                st.info(f"📌 Context: {q['context']}")
            axes_str = " · ".join(q["axes"])
            st.caption(f"Primary axes: {axes_str} | Type: {q['type']}")
            response = st.text_area(
                "Your response:",
                key=f"q_{q['id']}",
                height=200,
                placeholder="Write your answer here. Be precise — depth, specificity, and originality are scored.",
            )
            st.session_state.test_responses[q["id"]] = response

    st.markdown("---")
    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        evaluate_btn = st.button("🚀 Evaluate All Responses", type="primary")
    with col_btn2:
        answered = sum(1 for v in st.session_state.test_responses.values() if v.strip())
        st.markdown(f"*{answered}/{len(battery)} questions answered*")

    if evaluate_btn:
        answered_qs = [
            (get_question_by_id(qid), resp)
            for qid, resp in st.session_state.test_responses.items()
            if resp.strip()
        ]
        if not answered_qs:
            st.warning("Please answer at least one question before evaluating.")
        else:
            all_evals = []
            progress  = st.progress(0)
            status    = st.empty()

            for idx, (q, resp) in enumerate(answered_qs):
                status.text(f"Evaluating Q{idx+1}/{len(answered_qs)}: {q['id']}...")
                try:
                    ev = evaluate_test_response(q, resp, st.session_state.get("active_provider", "groq"))
                    all_evals.append(ev)
                except Exception as e:
                    st.error(f"Error evaluating {q['id']}: {e}")
                progress.progress((idx + 1) / len(answered_qs))

            status.text("Computing SIQ score...")
            agg = aggregate_evaluations(all_evals)
            siq_result = compute_siq(agg["axis_scores"], agg.get("reasoning", {}))

            st.session_state.test_results  = {"evaluations": all_evals, "aggregate": agg}
            st.session_state.final_siq     = siq_result
            progress.empty()
            status.empty()
            st.success("Evaluation complete! See results below.")

    # ── Show results ──────────────────────────────────────────────────────────
    if st.session_state.final_siq is not None:
        _render_siq_results(st.session_state.final_siq, st.session_state.test_results["aggregate"])


# ════════════════════════════════════════════════════════════════════════════
# TAB: UPLOAD & EVALUATE
# ════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.header("📄 Upload & Evaluate Scientific Work")
    st.markdown(
        "Paste or upload scientific text — a paper, abstract, hypothesis, derivation, or idea. "
        "The LLM evaluator will score it on all four axes and provide structured critique."
    )

    input_method = st.radio("Input method:", ["Paste text", "Upload file"], horizontal=True)

    work_text = ""
    if input_method == "Paste text":
        work_text = st.text_area(
            "Scientific text to evaluate:",
            height=350,
            placeholder="Paste your paper, abstract, hypothesis, or derivation here...",
        )
    else:
        uploaded = st.file_uploader(
            "Upload a .txt, .md, .tex, or .py file",
            type=["txt", "md", "tex", "py"],
        )
        if uploaded:
            work_text = uploaded.read().decode("utf-8", errors="replace")
            st.success(f"Loaded: {uploaded.name} ({len(work_text):,} chars)")
            with st.expander("Preview (first 1000 chars)"):
                st.code(work_text[:1000])

    char_count = len(work_text.strip())
    st.caption(f"Character count: {char_count:,} (first 4,000 sent to LLM)")

    if st.button("🔬 Evaluate Work", type="primary", disabled=(char_count < 50)):
        with st.spinner("Evaluating with LLM..."):
            try:
                ev = evaluate_work(work_text, st.session_state.get("active_provider", "groq"))
                siq_result = compute_siq(ev["axis_scores"], ev.get("reasoning", {}))
                st.success("Evaluation complete!")
                _render_siq_results(siq_result, ev)
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
    elif char_count < 50 and char_count > 0:
        st.warning("Please provide at least 50 characters.")


# ════════════════════════════════════════════════════════════════════════════
# TAB: REFERENCE SCALE
# ════════════════════════════════════════════════════════════════════════════
with tab_reference:
    st.header("📊 Historical Reference Scale")
    st.markdown("""
    The SIQ scale is anchored by estimated composite scores for ~20 historical scientists.
    These are *calibration points*, not ground truth — they represent scholarly consensus
    assessments of each figure's novelty, depth, synthesis, and predictive contributions.

    **Scale:** Mean=100 (average educated adult), SD=15. Top historical figures cluster 150–165.
    """)

    ref_table = get_reference_siq_table()

    # Interactive table
    import pandas as pd
    df = pd.DataFrame(ref_table, columns=["Name", "Era", "Field", "Raw Composite", "SIQ", "Percentile (%)", "Notes"])
    df["SIQ"] = df["SIQ"].apply(lambda x: f"{x:.1f}")
    df["Percentile (%)"] = df["Percentile (%)"].apply(lambda x: f"{x:.3f}%")
    st.dataframe(df.drop(columns=["Notes"]), use_container_width=True, height=500)

    # Distribution plot
    st.markdown("---")
    siq_vals  = [r[4] for r in ref_table]
    names     = [r[0].split()[-1] for r in ref_table]

    x_range   = np.linspace(60, 185, 400)
    y_normal  = (1 / (SIQ_STD * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - SIQ_MEAN) / SIQ_STD) ** 2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_range, y=y_normal,
        fill="tozeroy", fillcolor="rgba(100,149,237,0.2)",
        line=dict(color="royalblue", width=2),
        name="Population distribution",
    ))
    for siq, name in zip(siq_vals, names):
        y_pos = (1 / (SIQ_STD * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((siq - SIQ_MEAN) / SIQ_STD) ** 2)
        fig.add_trace(go.Scatter(
            x=[siq], y=[y_pos],
            mode="markers+text",
            text=[name],
            textposition="top center",
            marker=dict(size=10, color="crimson"),
            showlegend=False,
        ))
    fig.update_layout(
        title="SIQ Distribution with Historical Reference Anchors",
        xaxis_title="SIQ Score",
        yaxis_title="Probability Density",
        xaxis=dict(range=[60, 185]),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Axis explanations
    st.markdown("---")
    st.subheader("Axis Descriptions")
    for axis in AXIS_WEIGHTS:
        with st.expander(f"{axis.replace('_', ' ')} (weight: {int(AXIS_WEIGHTS[axis]*100)}%)"):
            st.write(describe_axis(axis))


# ════════════════════════════════════════════════════════════════════════════
# TAB: ABOUT
# ════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.header("ℹ️ About the SIQ Framework")
    st.markdown(r"""
    ### Mathematical Framework

    **Axis scores** $r_i \in [0, 100]$ are assigned by an LLM on a structured rubric.
    The **weighted composite** is:

    $$C = \sum_i w_i \cdot r_i$$

    where weights $w_i$ are: Novelty=0.30, Depth=0.25, Synthesis=0.25, Predictive Power=0.20.

    The composite is mapped to the **SIQ scale** via z-score transformation:

    $$z = \frac{C - \mu_{\text{pop}}}{\sigma_{\text{pop}}}, \qquad
    \text{SIQ} = 100 + 15 \cdot z$$

    with population parameters $\mu_{\text{pop}} = 40.0$, $\sigma_{\text{pop}} = 18.0$
    calibrated against the historical reference dataset.

    **Uncertainty (95% CI):** LLM scoring noise is modeled as $\sigma_{\text{noise}} = 10$ per axis.
    The composite variance propagates as:

    $$\text{Var}(C) = \sum_i (w_i \cdot \sigma_{\text{noise}})^2$$

    giving an SIQ uncertainty of:

    $$\sigma_{\text{SIQ}} = \frac{\sigma_{\text{SIQ}}}{\sigma_{\text{pop}}} \sqrt{\text{Var}(C)} \approx \pm 7 \text{ SIQ points}$$

    **Percentile** from the normal CDF:

    $$P(\text{SIQ}) = \Phi\!\left(\frac{\text{SIQ} - 100}{15}\right) \times 100$$

    ---

    ### Calibration Methodology

    Reference anchors are estimated from scholarly biographies, citation analyses, and
    field-historian assessments of each figure's contributions. Scores reflect:
    - Retrospective novelty (how unprecedented at time of creation)
    - Formal/mathematical depth of original work
    - Cross-domain synthesis across disconnected fields
    - Falsifiable predictions made before experimental confirmation

    Calibration is necessarily subjective at the individual level but provides a
    stable distributional anchor for the percentile mapping.

    ---

    ### Limitations

    - LLM evaluators introduce ~10-point axis-level noise
    - Short work samples underrepresent depth and predictive power
    - Historical scores are consensus estimates, not ground truth
    - Domain expertise of the evaluator model affects Novelty scoring
    - SIQ is NOT a general-purpose intelligence measure — it probes scientific creativity specifically

    ---

    ### Provider Setup Guide

    | Provider | Cost | Setup | Model |
    |----------|------|-------|-------|
    | Groq     | Free | [console.groq.com](https://console.groq.com) | Llama 3.3 70B |
    | Gemini   | Free tier (15 rpm) | [ai.google.dev](https://ai.google.dev) | Gemini 1.5 Flash |
    | Ollama   | Free (local) | `ollama pull mistral` | Mistral 7B |
    | OpenAI   | ~$0.03/eval | [platform.openai.com](https://platform.openai.com) | GPT-4o-mini |
    """)


# ════════════════════════════════════════════════════════════════════════════
# Shared result rendering function — uses st.session_state.active_provider
# so it doesn't need chosen_provider in scope at call time
# ════════════════════════════════════════════════════════════════════════════
def _render_siq_results(siq_result, eval_data: dict):
    """Render the full SIQ result panel — score, radar chart, critique, anchors."""

    provider_label = st.session_state.get("active_provider", "groq")

    st.markdown("---")
    st.markdown("## 🎯 Your Results")

    # ── Score banner ──────────────────────────────────────────────────────
    col_score, col_label = st.columns([1, 2])
    with col_score:
        st.markdown(
            f'<div class="siq-score">{siq_result.siq:.0f}</div>'
            f'<div class="siq-ci">95% CI: [{siq_result.siq_ci_low:.0f} – {siq_result.siq_ci_high:.0f}]</div>',
            unsafe_allow_html=True,
        )
    with col_label:
        st.markdown(
            f'<div class="siq-label">{siq_result.label()}</div>'
            f'<br><div style="font-size:18px">Percentile: <b>{siq_result.percentile:.2f}%</b></div>'
            f'<div style="font-size:16px; color:#555">Raw composite: {siq_result.composite_raw:.1f}/100</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Axis breakdown + radar ─────────────────────────────────────────────
    col_axes, col_radar = st.columns([1, 1])

    with col_axes:
        st.subheader("Axis Breakdown")
        axis_colors_map = {"Novelty": "#e74c3c", "Depth": "#3498db",
                           "Synthesis": "#2ecc71", "Predictive_Power": "#9b59b6"}
        for axis, score in siq_result.axis_scores.items():
            color     = axis_colors_map.get(axis, "#333")
            reasoning = eval_data.get("reasoning", {}).get(axis, "")
            snippet   = ("<br><small>" + str(reasoning)[:200] + "...</small>") if reasoning else ""
            st.markdown(
                f'<div class="axis-card">'
                f'<span class="axis-name" style="color:{color}">{axis.replace("_"," ")}</span> '
                f'<span class="axis-score" style="color:{color}">{score:.0f}</span>/100'
                f'{snippet}'
                f'</div>',
                unsafe_allow_html=True,
            )

    with col_radar:
        st.subheader("Radar Profile")
        axes_list   = list(siq_result.axis_scores.keys())
        scores_list = [siq_result.axis_scores[a] for a in axes_list]
        axes_labels = [a.replace("_", " ") for a in axes_list]

        fig_radar = go.Figure(data=go.Scatterpolar(
            r         = scores_list + [scores_list[0]],
            theta     = axes_labels + [axes_labels[0]],
            fill      = "toself",
            fillcolor = "rgba(52,152,219,0.3)",
            line      = dict(color="royalblue", width=2),
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=350,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Critique ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 LLM Critique")
    critique = eval_data.get("overall_critique", "")
    if critique:
        st.info(critique)

    col_str, col_gap = st.columns(2)
    with col_str:
        st.subheader("✅ Strengths")
        for s in eval_data.get("strengths", []):
            st.markdown(f"- {s}")
    with col_gap:
        st.subheader("⚠️ Gaps & Challenges")
        for g in eval_data.get("gaps", []):
            st.markdown(f"- {g}")

    # ── Historical comparison ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🏛️ Nearest Historical Figures")
    nearest      = siq_result.nearest_historical(5)
    ref_siq_vals = [r[3] for r in nearest]
    ref_names    = [r[0].split()[-1] for r in nearest]
    all_siq      = ref_siq_vals + [siq_result.siq]

    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(
        y=ref_names + ["YOU"],
        x=all_siq,
        orientation="h",
        marker_color=["#95a5a6"] * len(ref_names) + ["#e74c3c"],
        text=[f"{v:.1f}" for v in all_siq],
        textposition="outside",
    ))
    fig_comp.update_layout(
        title="SIQ Comparison — Nearest Reference Anchors",
        xaxis_title="SIQ Score",
        height=300,
        xaxis=dict(range=[min(all_siq) - 10, max(all_siq) + 15]),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander("📖 Details on nearest matches"):
        for name, era, field, nsiq, notes in nearest:
            st.markdown(f"**{name}** ({era}) — *{field}* — SIQ ≈ {nsiq:.1f}")
            st.caption(notes)
            st.markdown("---")

    # ── Export ────────────────────────────────────────────────────────────
    st.markdown("---")
    export_data = {
        "siq":        siq_result.to_dict(),
        "evaluation": eval_data,
        "provider":   provider_label,
    }
    st.download_button(
        label     = "⬇️ Download Full Report (JSON)",
        data      = json.dumps(export_data, indent=2),
        file_name = "siq_report.json",
        mime      = "application/json",
    )
