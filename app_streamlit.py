"""
Credit Risk AI Dashboard
Streamlit interface for SME default probability prediction + AI agent analysis.
"""
import os

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go

API_URL = os.getenv("API_URL", "http://localhost:8001")

st.set_page_config(
    page_title="Credit Risk AI System",
    page_icon="💳",
    layout="wide"
)

# ── HEADER ────────────────────────────────────────────────────────────────
st.title("💳 Credit Risk AI System")
st.markdown("**ML model + autonomous AI agents for SME default probability analysis**")
st.divider()

# ── SIDEBAR ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🏢 Company Analysis")
    company_id = st.number_input("Company ID", min_value=1, max_value=10000, value=1)
    analyze_btn = st.button("🔍 Analyze Company", use_container_width=True)
    st.divider()
    st.markdown("**About this system:**")
    st.markdown("- Random Forest ML model")
    st.markdown("- 3 autonomous AI agents (CrewAI)")
    st.markdown("- Real-time financial ratio analysis")
    st.markdown("- Executive risk report generation")

# ── RISK GAUGE ────────────────────────────────────────────────────────────
def risk_gauge(prob: float, band: str):
    color_map = {"A": "#2ecc71", "BBB": "#27ae60", "BB": "#f39c12",
                 "B": "#e67e22", "CCC": "#e74c3c"}
    color = color_map.get(band, "#95a5a6")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={"text": f"Default Probability | Band: {band}"},
        number={"suffix": "%", "font": {"size": 40}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 0.5],  "color": "#2ecc71"},
                {"range": [0.5, 1.5], "color": "#27ae60"},
                {"range": [1.5, 3],  "color": "#f39c12"},
                {"range": [3, 7],    "color": "#e67e22"},
                {"range": [7, 100],  "color": "#e74c3c"},
            ],
            "threshold": {"line": {"color": "black", "width": 4}, "value": prob * 100}
        }
    ))
    fig.update_layout(height=300, margin=dict(t=50, b=0))
    return fig

# ── MAIN ──────────────────────────────────────────────────────────────────
if analyze_btn:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📊 ML Model Prediction")
        with st.spinner("Running ML model..."):
            try:
                resp = requests.post(f"{API_URL}/calcular_pd",
                                     json={"id_empresa": int(company_id)}, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    prob = data["pd_12m"]
                    band = data["banda_score"]

                    st.plotly_chart(risk_gauge(prob, band), use_container_width=True)

                    band_colors = {"A": "green", "BBB": "green", "BB": "orange",
                                   "B": "orange", "CCC": "red"}
                    bc = band_colors.get(band, "gray")
                    st.markdown(f"""
                    | Metric | Value |
                    |--------|-------|
                    | Company ID | {company_id} |
                    | Default Probability (12m) | **{prob*100:.2f}%** |
                    | Risk Band | :{bc}[**{band}**] |
                    """)
                else:
                    st.error(f"Company ID {company_id} not found.")
            except Exception as e:
                st.error(f"API connection error: {e}")
                st.info("Make sure the API is running: `uvicorn api_pd:app --reload`")

    with col2:
        st.subheader("🤖 AI Agent Analysis")
        with st.spinner("AI agents analyzing financial data..."):
            try:
                from agentes import ejecutar_equipo_riesgo
                report = ejecutar_equipo_riesgo(int(company_id))
                st.success("✅ Analysis complete")
                st.markdown("**Executive Risk Report:**")
                st.markdown(report)
            except ImportError:
                st.warning("⚠️ AI agents require an API key in `.env` file.")
                st.code("ANTHROPIC_API_KEY=sk-ant-...", language="bash")
            except Exception as e:
                st.error(f"Agent error: {e}")

else:
    # ── DEFAULT STATE ─────────────────────────────────────────────────────
    st.info("👈 Enter a Company ID and click **Analyze Company** to start.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Risk Bands", "5 levels", "A → CCC")
    with col2:
        st.metric("AI Agents", "3 specialized", "CrewAI")
    with col3:
        st.metric("Model", "Random Forest", "AUC optimized")

    st.divider()
    st.markdown("### 🏗️ System Architecture")
    st.code("""
Company ID Input
      │
      ▼
FastAPI (/calcular_pd)
      │
      ├── ML Model (Random Forest) → PD % + Risk Band
      │
      └── CrewAI Agents
            ├── Agent 1: PD Model Specialist
            ├── Agent 2: Financial Ratio Analyst
            └── Agent 3: Risk Orchestrator → Executive Report
    """)
