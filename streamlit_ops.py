"""
Credit Risk AI — Ops dashboard (Streamlit).

4 tabs (data-science / ML-ops profile, not chat):
  1. HITL queue        — pending cases, approve/reject, resume LangGraph
  2. Evals             — LangSmith runs + agent/human concordance
  3. Prompts           — version registry, A/B comparison, hub vs git source
  4. Drift             — PSI / CSI on PD scores and input features

Design decisions:
- All UI talks to the FastAPI backend via HTTP. Never imports graph/hitl
  directly from inside Streamlit — that lets the API container own state
  and lets us swap UIs later.
- Auto-refresh is opt-in (sidebar toggle). Default off so reading a case
  does not get interrupted by a rerun.
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from eval.drift import psi, csi, score_distribution, DriftLevel
from eval.langsmith_metrics import recent_runs, add_to_dataset, LANGSMITH_PROJECT
from eval.economics import (
    recent_run_costs, persist_daily, load_history,
    monthly_projection, caching_savings,
    PRICE_INPUT, PRICE_OUTPUT, PRICE_CACHE_READ, COST_ALERT_PER_RUN,
)
from hitl import DecisionLog
from prompts import get_prompt, list_versions, active_version

API_URL = os.getenv("API_URL", "http://localhost:8001")

st.set_page_config(
    page_title="Credit Risk AI — Ops",
    page_icon="🧠",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Ops Console")
    st.caption("Credit Risk AI v2 — LangGraph + HITL")
    st.markdown(f"**API**: `{API_URL}`")
    st.markdown(f"**Prompt activo**: `{active_version()}`")
    st.markdown(f"**LangSmith project**: `{LANGSMITH_PROJECT}`")
    st.divider()

    reviewer = st.text_input("Revisor (HITL)", value=os.getenv("USER", "analyst@bank.es"))
    auto_refresh = st.toggle("Auto-refresh (30s)", value=False)
    if st.button("🚀 Disparar nuevo análisis", use_container_width=True):
        st.session_state["trigger_dialog"] = True

# Trigger dialog (sidebar action)
if st.session_state.get("trigger_dialog"):
    with st.sidebar:
        cid = st.number_input("Company ID a analizar", min_value=1, max_value=10_000, value=1, key="trigger_cid")
        if st.button("Lanzar workflow", key="trigger_go"):
            try:
                r = requests.post(f"{API_URL}/trigger_assessment", json={"id_empresa": int(cid)}, timeout=120)
                r.raise_for_status()
                data = r.json()
                if data["paused"]:
                    st.success(f"Caso encolado a HITL — thread `{data['thread_id']}`")
                else:
                    st.success(f"Análisis completado — thread `{data['thread_id']}`")
            except Exception as e:
                st.error(f"Error: {e}")
            st.session_state["trigger_dialog"] = False

tab_hitl, tab_eval, tab_prompt, tab_drift, tab_econ = st.tabs([
    "🧑‍⚖️ HITL queue",
    "📊 Evals (LangSmith)",
    "✍️ Prompts",
    "📈 Drift (PSI/CSI)",
    "💸 Economics",
])

# ════════════════════════════════════════════════════════════════════════
# TAB 1 — HITL queue
# ════════════════════════════════════════════════════════════════════════
with tab_hitl:
    st.subheader("Cola de revisión humana")
    try:
        pending = requests.get(f"{API_URL}/hitl_pending", timeout=10).json()
    except Exception as e:
        st.error(f"No se puede leer la cola: {e}")
        pending = []

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Casos pendientes", len(pending))
    if pending:
        ages = [time.time() - p["enqueued_at"] for p in pending]
        col_b.metric("Antigüedad media", f"{np.mean(ages)/60:.1f} min")
        col_c.metric("Caso más antiguo", f"{max(ages)/60:.1f} min")

    st.divider()

    if not pending:
        st.info("✅ No hay casos esperando revisión humana.")
    else:
        for case in pending:
            thread_id = case["thread_id"]
            assessment = (case.get("payload") or {}).get("assessment") or {}
            ratios = (case.get("payload") or {}).get("ratios") or {}
            band = case["risk_band"]
            band_color = {"A": "🟢", "BBB": "🟢", "BB": "🟡", "B": "🟠", "CCC": "🔴"}.get(band, "⚪")

            with st.expander(
                f"{band_color} Empresa `{case['company_id']}` · PD `{case['pd_score']*100:.2f}%` · banda **{band}** · {case.get('escalation_reason') or 'revisión solicitada'}",
                expanded=False,
            ):
                left, right = st.columns([1, 1])

                with left:
                    st.markdown("**Evaluación del agente**")
                    st.markdown(f"- Nivel: `{assessment.get('risk_level', 'n/a')}`")
                    st.markdown(f"- Recomendación: `{assessment.get('recommendation', 'n/a')}`")
                    st.markdown(f"- Rationale: {assessment.get('rationale', '')}")
                    if assessment.get("red_flags"):
                        st.markdown("**Red flags**:")
                        for rf in assessment["red_flags"]:
                            st.markdown(f"  - 🚩 {rf}")
                    if assessment.get("items_to_verify"):
                        st.markdown("**Items a verificar**:")
                        for it in assessment["items_to_verify"]:
                            st.markdown(f"  - ☑️ {it}")

                with right:
                    st.markdown("**Ratios financieros**")
                    if ratios:
                        st.dataframe(
                            pd.DataFrame([ratios]).T.rename(columns={0: "valor"}),
                            use_container_width=True,
                        )

                rationale = st.text_area(
                    "Justificación de tu decisión (opcional, queda auditada)",
                    key=f"rat-{thread_id}",
                    height=70,
                )
                b1, b2, b3, _ = st.columns([1, 1, 1, 3])

                def _resume(decision: str):
                    try:
                        r = requests.post(
                            f"{API_URL}/resume_assessment",
                            json={
                                "thread_id": thread_id,
                                "decision": decision,
                                "reviewer": reviewer,
                                "rationale": rationale or None,
                            },
                            timeout=60,
                        )
                        r.raise_for_status()
                        st.success(f"Decisión `{decision}` registrada para `{thread_id}`")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")

                if b1.button("✅ Aprobar", key=f"app-{thread_id}", use_container_width=True):
                    _resume("approve")
                if b2.button("❌ Rechazar", key=f"rej-{thread_id}", use_container_width=True):
                    _resume("reject")
                if b3.button("ℹ️ Pedir info", key=f"inf-{thread_id}", use_container_width=True):
                    _resume("request_more_info")

# ════════════════════════════════════════════════════════════════════════
# TAB 2 — Evals (LangSmith)
# ════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("Trazas LangSmith y métricas operacionales")

    runs = recent_runs(limit=100, since_hours=168)
    log = DecisionLog().recent(limit=200)

    c1, c2, c3, c4 = st.columns(4)
    if runs:
        latencies = [r.latency_ms for r in runs if r.latency_ms]
        tokens = [r.total_tokens for r in runs if r.total_tokens]
        costs = [r.total_cost for r in runs if r.total_cost]
        c1.metric("Runs (7d)", len(runs))
        c2.metric("Latencia mediana", f"{np.median(latencies)/1000:.2f} s" if latencies else "n/a")
        c3.metric("Tokens medios", f"{np.mean(tokens):.0f}" if tokens else "n/a")
        c4.metric("Coste medio (USD)", f"${np.mean(costs):.4f}" if costs else "n/a")
    else:
        c1.info("No hay runs en LangSmith. Comprueba LANGSMITH_API_KEY y LANGSMITH_PROJECT.")

    if log:
        concord_signals = [r.agreed_with_agent() for r in log]
        valid = [s for s in concord_signals if s is not None]
        if valid:
            concord = sum(valid) / len(valid)
            st.metric("🤝 Concordancia agente-humano", f"{concord*100:.1f}%",
                      delta=f"{len(valid)} casos auditables")
        escalated = sum(1 for r in log if r.agent_recommendation == "escalate_human")
        st.caption(f"Decisiones registradas: {len(log)}  ·  escaladas por el agente: {escalated}")

    st.divider()
    st.markdown("### Últimas trazas")
    if runs:
        df_runs = pd.DataFrame([{
            "run_id": r.run_id[:8],
            "started": r.started_at,
            "name": r.name,
            "latency_s": round(r.latency_ms / 1000, 2),
            "tokens": r.total_tokens,
            "cost_usd": r.total_cost,
            "status": r.status,
        } for r in runs])
        st.dataframe(df_runs, use_container_width=True, hide_index=True)

        selected = st.selectbox("Promover run al golden dataset", [""] + [r.run_id for r in runs])
        if selected and st.button("➕ Añadir a dataset de eval"):
            if add_to_dataset(selected):
                st.success(f"Run `{selected[:8]}` añadido al golden dataset.")
            else:
                st.error("No se pudo añadir (revisa permisos LangSmith).")

    st.divider()
    st.markdown("### Tabla de auditoría — agente vs humano")
    if log:
        df_log = pd.DataFrame([{
            "decided_at": datetime.fromtimestamp(r.decided_at),
            "company_id": r.company_id,
            "pd": f"{r.pd_score*100:.2f}%",
            "banda": r.risk_band,
            "agente": r.agent_recommendation,
            "humano": r.decision,
            "concuerda": {True: "✅", False: "❌", None: "—"}[r.agreed_with_agent()],
            "prompt": r.prompt_version,
            "revisor": r.reviewer,
        } for r in log])
        st.dataframe(df_log, use_container_width=True, hide_index=True)
    else:
        st.info("Aún no hay decisiones registradas. Procesa casos en la pestaña HITL.")

# ════════════════════════════════════════════════════════════════════════
# TAB 3 — Prompts
# ════════════════════════════════════════════════════════════════════════
with tab_prompt:
    st.subheader("Registro de prompts (git + LangSmith Hub)")
    st.caption(
        "Los prompts viven como ficheros `.md` en `prompts/` y opcionalmente en LangSmith Prompt Hub. "
        "Las ediciones se hacen vía PR — esta pestaña es solo visor + comparativa de métricas."
    )

    versions = list_versions()
    if not versions:
        st.warning("No hay prompts en prompts/.")
    else:
        col_l, col_r = st.columns(2)
        v_a = col_l.selectbox("Versión A", versions, index=0, key="prompt_a")
        v_b = col_r.selectbox("Versión B", versions, index=min(1, len(versions) - 1), key="prompt_b")

        col_l.markdown(f"**Source**: `{get_prompt(v_a).source}`")
        col_l.code(get_prompt(v_a).body, language="markdown")
        col_r.markdown(f"**Source**: `{get_prompt(v_b).source}`")
        col_r.code(get_prompt(v_b).body, language="markdown")

        st.divider()
        st.markdown("### Métricas por versión (concordancia con humano)")
        log = DecisionLog().recent(limit=500)
        if not log:
            st.info("Necesito decisiones HITL para calcular métricas por versión.")
        else:
            rows = []
            for v in versions:
                subset = [r for r in log if r.prompt_version == v]
                if not subset: continue
                valid = [r.agreed_with_agent() for r in subset]
                valid = [s for s in valid if s is not None]
                rows.append({
                    "version": v,
                    "casos": len(subset),
                    "concordancia": f"{(sum(valid)/len(valid)*100):.1f}%" if valid else "n/a",
                    "escaladas": sum(1 for r in subset if r.agent_recommendation == "escalate_human"),
                    "pd_medio": np.mean([r.pd_score for r in subset]),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("Aún no hay datos por versión.")

        st.info(
            "Para promocionar v2 → activa: `PROMPT_VERSION=v2` en `.env` y redeploy. "
            "Para hot-swap sin redeploy: publica en LangSmith Prompt Hub con la misma versión."
        )

# ════════════════════════════════════════════════════════════════════════
# TAB 4 — Drift (PSI / CSI)
# ════════════════════════════════════════════════════════════════════════
with tab_drift:
    st.subheader("Stability monitoring — PSI / CSI")
    st.caption(
        "PSI sobre la PD producida por el modelo + CSI sobre las características clave. "
        "Umbrales Basel III: < 0.10 estable · 0.10-0.25 moderado · > 0.25 significativo."
    )

    try:
        df_val = pd.read_csv(os.path.join(os.getenv("DATA_DIR", "datos"), "pd_validacion.csv"))
    except Exception as e:
        st.error(f"No se pudo leer pd_validacion.csv: {e}")
        df_val = pd.DataFrame()

    if df_val.empty:
        st.stop()

    # Reference = first 70%, Current = last 30% (proxy of time split for the demo)
    cut = int(len(df_val) * 0.7)
    df_ref, df_cur = df_val.iloc[:cut].copy(), df_val.iloc[cut:].copy()

    # Score PSI requires PD scores. Generate them by hitting the API for a sample.
    sample_size = st.slider("Sample empresas para PSI sobre score", 20, min(300, len(df_val)), 80)
    sample = df_val.sample(min(sample_size, len(df_val)), random_state=42)
    sample_ref = sample.iloc[: int(len(sample) * 0.7)]
    sample_cur = sample.iloc[int(len(sample) * 0.7):]

    if st.button("⚙️ Calcular PSI sobre scores (llama la API)"):
        scores_ref, scores_cur = [], []
        bar = st.progress(0.0, text="Calculando scores...")
        total = len(sample_ref) + len(sample_cur)
        done = 0
        for cid in sample_ref["id_empresa"]:
            try:
                r = requests.post(f"{API_URL}/calcular_pd", json={"id_empresa": int(cid)}, timeout=10)
                if r.ok: scores_ref.append(r.json()["pd_12m"])
            except Exception: pass
            done += 1; bar.progress(done / total)
        for cid in sample_cur["id_empresa"]:
            try:
                r = requests.post(f"{API_URL}/calcular_pd", json={"id_empresa": int(cid)}, timeout=10)
                if r.ok: scores_cur.append(r.json()["pd_12m"])
            except Exception: pass
            done += 1; bar.progress(done / total)
        bar.empty()

        psi_score = psi(scores_ref, scores_cur)
        level = DriftLevel("PD score").classify(psi_score)
        emoji = {"stable": "🟢", "moderate": "🟡", "significant": "🔴"}[level]
        st.metric(f"{emoji} PSI sobre PD", f"{psi_score:.4f}", delta=level)

        st.markdown("### Distribución de scores — referencia vs actual")
        df_ref_d = score_distribution(scores_ref)
        df_cur_d = score_distribution(scores_cur)
        df_plot = pd.concat([
            df_ref_d.assign(periodo="ref"),
            df_cur_d.assign(periodo="actual"),
        ])
        fig = px.bar(df_plot, x="bucket", y="share", color="periodo", barmode="group",
                     title="Share por bucket de score")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### CSI por característica")
    feature_cols = [c for c in df_val.columns if c not in ("id_empresa",)]
    csi_vals = csi(df_ref, df_cur, feature_cols)
    if csi_vals:
        df_csi = pd.DataFrame([
            {"feature": k, "CSI": v, "estado": DriftLevel(k).classify(v)}
            for k, v in csi_vals.items()
        ]).sort_values("CSI", ascending=False)
        fig = px.bar(df_csi, x="feature", y="CSI", color="estado",
                     color_discrete_map={"stable": "#2ecc71", "moderate": "#f39c12", "significant": "#e74c3c"})
        fig.add_hline(y=0.10, line_dash="dash", line_color="orange")
        fig.add_hline(y=0.25, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_csi, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Distribución de bandas en cola HITL vs validación")
    try:
        pending = requests.get(f"{API_URL}/hitl_pending", timeout=10).json()
        log = DecisionLog().recent(limit=500)
        all_bands = [p["risk_band"] for p in pending] + [r.risk_band for r in log]
        if all_bands:
            counts = pd.Series(all_bands).value_counts().reindex(["A", "BBB", "BB", "B", "CCC"]).fillna(0)
            fig = go.Figure(go.Bar(x=counts.index, y=counts.values,
                                   marker_color=["#2ecc71", "#27ae60", "#f39c12", "#e67e22", "#e74c3c"]))
            fig.update_layout(title="Distribución observada de bandas (producción)")
            st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════════════
# TAB 5 — Economics (cost & tokens)
# ════════════════════════════════════════════════════════════════════════
with tab_econ:
    st.subheader("Economía operativa del sistema")
    st.caption(
        "Coste por análisis, breakdown por nodo del grafo, ahorro por prompt caching "
        "y proyección mensual. Datos extraídos de LangSmith `usage_metadata`."
    )

    # Pull recent costs + persist a daily snapshot in Redis
    costs = recent_run_costs(since_hours=24 * 7, limit=200)
    if costs:
        persist_daily(costs)
    history = load_history(days=30)
    proj = monthly_projection(history)
    savings = caching_savings(costs)

    # ── Top metrics row ───────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    # Aggregate cost per top-level run (sum children's costs by run_id ... approximated by node "graph")
    cost_per_run = None
    runs_total = 0
    if costs:
        # Group by run_id when possible; otherwise treat each cost row as a run share
        from collections import defaultdict as _dd
        bucket = _dd(float)
        for c in costs:
            bucket[c.run_id] += c.cost_usd
        runs_total = len(bucket)
        cost_per_run = sum(bucket.values()) / runs_total if runs_total else None

    c1.metric("Runs (7d)", runs_total or "n/a")
    c2.metric("Coste / run", f"${cost_per_run:.4f}" if cost_per_run else "n/a")
    c3.metric("Coste 7d", f"${sum(d.cost_usd for d in history[-7:]):.4f}")
    c4.metric("Proyección 30d", f"${proj['cost_usd']:.2f}", help=f"Basado en últimos {proj['based_on_days']}d con actividad")

    if cost_per_run and cost_per_run > COST_ALERT_PER_RUN:
        st.warning(
            f"⚠️ Coste medio por run **${cost_per_run:.4f}** supera el umbral configurado "
            f"`COST_ALERT_PER_RUN=${COST_ALERT_PER_RUN}`. Revisa el prompt o cambia a un modelo más barato."
        )

    st.divider()

    # ── Trend chart (last 30d) ────────────────────────────────────────────
    if history:
        df_hist = pd.DataFrame([d.to_dict() for d in history])
        df_hist["date"] = pd.to_datetime(df_hist["date"])
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(x=df_hist["date"], y=df_hist["cost_usd"],
                                   name="USD/día", marker_color="#3b82f6"))
        fig_trend.add_trace(go.Scatter(x=df_hist["date"], y=df_hist["runs"],
                                       name="runs/día", yaxis="y2", line=dict(color="#f97316")))
        fig_trend.update_layout(
            title="Coste y volumen — últimos 30 días",
            yaxis=dict(title="USD"),
            yaxis2=dict(title="runs", overlaying="y", side="right"),
            height=350, margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── Per-node breakdown ────────────────────────────────────────────────
    st.markdown("### Coste por nodo del grafo")
    if not costs:
        st.info(
            "Sin datos de coste todavía. Dispara análisis desde el sidebar o asegúrate "
            "de que `LANGSMITH_API_KEY` está configurado y que el cliente Anthropic está "
            "envuelto con `wrap_anthropic` (ver `graph/nodes.py`)."
        )
    else:
        df_costs = pd.DataFrame([c.to_row() for c in costs])
        node_agg = (
            df_costs.groupby("node")
            .agg(calls=("run_id", "count"),
                 input_tok=("input", "sum"),
                 output_tok=("output", "sum"),
                 cache_read_tok=("cache_read", "sum"),
                 cost_usd=("cost_usd", "sum"))
            .sort_values("cost_usd", ascending=False)
            .reset_index()
        )
        node_agg["cost_pct"] = (node_agg["cost_usd"] / node_agg["cost_usd"].sum() * 100).round(2)

        col_a, col_b = st.columns([2, 3])
        with col_a:
            st.dataframe(node_agg, use_container_width=True, hide_index=True)
        with col_b:
            fig_pie = px.pie(node_agg, values="cost_usd", names="node",
                             title="Share de coste por nodo (7d)")
            st.plotly_chart(fig_pie, use_container_width=True)

    # ── Caching savings ──────────────────────────────────────────────────
    st.markdown("### Ahorro por prompt caching")
    cs1, cs2, cs3 = st.columns(3)
    cs1.metric("Tokens leídos de caché", f"{savings['cache_read_tokens']:,}")
    cs2.metric("Cache hit rate", f"{savings['cache_hit_rate']*100:.1f}%")
    cs3.metric(
        "Ahorro estimado (7d)",
        f"${savings['saved_usd']:.4f}",
        help=f"Diferencia entre precio input (${PRICE_INPUT}/M) y precio cache_read (${PRICE_CACHE_READ}/M)",
    )
    if savings["cache_read_tokens"] == 0:
        st.caption(
            "💡 El prompt actual puede ser demasiado corto para activar caching "
            "(Sonnet/Opus requiere ≥1024 tokens). Amplía el system prompt o "
            "incluye contexto regulatorio para empezar a ver ahorro."
        )

    # ── Pricing transparency (CTO read) ──────────────────────────────────
    with st.expander("💵 Pricing usado en estos cálculos"):
        st.markdown(
            f"""
| Componente | USD / 1M tokens |
|---|---|
| Input | ${PRICE_INPUT:.2f} |
| Output | ${PRICE_OUTPUT:.2f} |
| Cache read | ${PRICE_CACHE_READ:.2f} |

Defaults son **claude-sonnet-4**. Override por modelo vía `.env`:
`ANTHROPIC_PRICE_INPUT`, `ANTHROPIC_PRICE_OUTPUT`, `ANTHROPIC_PRICE_CACHE_READ`,
`ANTHROPIC_PRICE_CACHE_WRITE`.
            """
        )


# ── auto-refresh footer ───────────────────────────────────────────────────
if auto_refresh:
    time.sleep(30)
    st.rerun()
