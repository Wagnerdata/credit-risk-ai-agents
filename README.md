# Credit Risk AI System — SME Default Prediction + Agentic Decisioning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/LangGraph-0.2-1C3C3C?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Claude-Opus%204.7-191919?style=for-the-badge&logo=anthropic&logoColor=white"/>
  <img src="https://img.shields.io/badge/MCP-Server-6A0DAD?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Streamlit-1.41-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Redis-7-DC382D?style=for-the-badge&logo=redis&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> End-to-end credit-risk platform for Spanish SMEs. A Random Forest model predicts 12-month default probability (AUC 0.9554, KS 0.8613) and a LangGraph + Claude agentic workflow turns that score into an auditable credit decision — with structured tool-use, human-in-the-loop escalation, prompt governance, LLM-as-judge evals, drift monitoring and per-run cost tracking. Same backend exposed as a FastAPI REST API **and** as an MCP server for Claude Desktop / Cursor.

---

## The two slices

This repo is two production slices stacked on top of each other. They are deployable independently and **each is interview-ready on its own**.

| Slice | What it is | Why it matters |
|---|---|---|
| **1 — ML + Serving** | Random Forest PD model · FastAPI REST · Streamlit single-company dashboard · Docker · Redis cache | Classic ML-in-prod: a model that *runs*, behind an API, in a container, with a UI a credit analyst can use. Real metrics: **AUC 0.9554**, **KS 0.8613**, **Gini 0.9108**. |
| **2 — Agentic Decisioning** | LangGraph stateful workflow · Claude tool-use orchestrator · HITL interrupt + Redis checkpointer · Prompt registry (Git + LangSmith Hub) · LLM-as-judge eval gate · Drift (PSI/CSI) · Per-run economics · MCP server | Modern AI-Engineer surface: an agent that *thinks* about the model's number, **escalates the hard cases to a human**, is traced end-to-end in LangSmith, versioned, evaluated in CI, and exposed to any MCP client. |

Slice 2 sits **on top of** slice 1 — the agent calls the FastAPI endpoint as one of its tools. One source of truth for the business logic.

---

## Table of Contents

- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Model Performance](#model-performance)
- [Risk Bands (Basel III aligned)](#risk-bands-basel-iii-aligned)
- [Key Financial Ratios](#key-financial-ratios)
- [API Reference](#api-reference)
- [Quick Start with Docker](#quick-start-with-docker)
- [Local Development](#local-development)
- [MCP Server — live demo](#mcp-server--live-demo)
- [Economics — operational cost tracking](#economics--operational-cost-tracking)
- [Eval Suite & CI Gate](#eval-suite--ci-gate)
- [Drift Monitoring](#drift-monitoring)
- [Project Structure](#project-structure)
- [Interview narrative](#interview-narrative)
- [Author](#author)

---

## Architecture

```
                        ┌──────────────────────────────────────────────┐
   ┌──── MCP ──────────►│         CLIENTS                              │
   │   (stdio/http)     │  Claude Desktop · Cursor IDE · Streamlit UI  │
   │                    └──────────────────┬───────────────────────────┘
   │                                       │ HTTP
   │                          ┌────────────▼────────────┐
   │                          │     FastAPI  :8001      │
   │                          │  /calcular_pd           │  ◄── Slice 1
   │                          │  /trigger_assessment    │
   │                          │  /resume_assessment     │
   │                          │  /hitl_pending          │
   │                          │  /hitl_decisions        │
   │                          └─────────┬───────────────┘
   │                                    │
   │           ┌────────────────────────┼─────────────────────────┐
   │           │                        │                         │
   │  ┌────────▼───────────┐    ┌───────▼─────────────┐    ┌──────▼─────────┐
   │  │  Random Forest     │    │  LangGraph          │    │  Redis :6379   │
   │  │  + StandardScaler  │    │                     │    │                │
   │  │  modelo_pd.pkl     │    │  quant ─► financial │    │  Checkpointer  │
   │  │  → PD% + Band      │    │   ─► decision       │    │  HITL queue    │
   │  └────────────────────┘    │   ─► hitl | report  │    │  Daily costs   │
   │                            │      ▲              │    └────────────────┘
   │                            │      └─ interrupt() │
   │                            │         resumes via │
   │                            │         Ops console │
   │                            └─────────┬───────────┘
   │                                      │ tool-use
   │                              ┌───────▼─────────┐         ◄── Slice 2
   │                              │  Anthropic      │
   │                              │  Claude         │
   │                              │  (cache_control)│
   │                              └───────┬─────────┘
   │                                      │ traces
   │                              ┌───────▼─────────┐
   └──────────────────────────────│   LangSmith     │
                                  │  runs · prompts │
                                  │  evals · costs  │
                                  └─────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **ML Model** | scikit-learn 1.5 · Random Forest · StandardScaler | 12-month PD prediction |
| **REST API** | FastAPI 0.115 · Pydantic 2.10 · Uvicorn 0.32 | Serve model + agent endpoints |
| **Agent runtime** | LangGraph 0.2 · `RedisSaver` checkpointer | Stateful workflow + HITL pauses |
| **LLM orchestrator** | Anthropic Claude (`claude-opus-4-7`) via tool-use | Structured `RiskAssessment` output |
| **LLM-as-judge** | Anthropic Claude Haiku 4.5 | Eval scoring across 4 dimensions |
| **Observability** | LangSmith 0.2 · `wrap_anthropic` | Token/cost traces, prompt versions, datasets |
| **MCP** | `mcp` SDK 1.0+ · stdio + streamable-http | Tools for Claude Desktop / Cursor |
| **Dashboards** | Streamlit 1.41 · Plotly 5.24 | v1 analyst UI + v2 ops console |
| **State & queues** | Redis 7 | Checkpoints · HITL queue · cost aggregates |
| **Data** | pandas 2.2 · numpy 1.26 · scipy 1.14 | Wrangling + feature engineering |
| **Runtime** | Docker · Docker Compose v2 | Container orchestration |
| **Config** | `python-dotenv` · env vars only | No secrets in code |

---

## Model Performance

Trained on 420 SMEs, evaluated on a 30% stratified hold-out (180 companies, 3.7% default rate).

| Metric | Score | Notes |
|--------|-------|-------|
| **AUC-ROC** | **0.9554** | Excellent discriminatory power |
| **Gini Coefficient** | **0.9108** | 2 × AUC − 1 |
| **KS Statistic** | **0.8613** | Max separation between default / non-default score distributions |
| **Precision** | 0.42 | Low by design — `class_weight="balanced"` |
| **Recall** | **0.7143** | Catches 71% of actual defaulters |
| **F1-Score** | 0.5263 | Harmonic mean |
| **Accuracy** | 0.9500 | Dominated by non-default class |

> **Basel III design choice:** low precision is intentional. An undetected default costs far more than a false alarm. The human analyst validates flagged cases before any credit decision is made.

**Top predictive features** (Random Forest importance):

| Feature | Importance | Role |
|---------|-----------|------|
| EBITDA Margin | 22.7% | Operating profitability |
| ROA | 19.1% | Asset efficiency |
| Debt / EBITDA | 17.5% | Leverage sustainability |
| Interest Coverage | 17.0% | Debt service capacity |
| Leverage Ratio | 10.3% | Balance sheet structure |

---

## Risk Bands (Basel III aligned)

| Band | PD Threshold | Interpretation |
|------|-------------|----------------|
| A | ≤ 0.50% | Investment grade — Very low risk |
| BBB | 0.50% – 1.50% | Investment grade — Low risk |
| BB | 1.50% – 3.00% | Speculative — Medium risk |
| B | 3.00% – 7.00% | Speculative — High risk |
| CCC | > 7.00% | Distressed — Very high risk |

Cases with `PD > HITL_PD_THRESHOLD` (default 5%) — **or** with three or more red flags — **or** with an explicit `escalate_human` recommendation from the LLM — are routed to human review.

---

## Key Financial Ratios

| Ratio | Formula | Healthy Threshold |
|-------|---------|-------------------|
| **Liquidity (Current Ratio)** | Current Assets / Current Liabilities | ≥ 1.2 |
| **Leverage** | Total Liabilities / Equity | ≤ 3.0 |
| **EBITDA Margin** | EBITDA / Revenue | > 10% |
| **Interest Coverage** | EBITDA / Interest Expense | > 3.0× |
| **Revenue Growth (YoY)** | (Revenue_t − Revenue_{t-1}) / Revenue_{t-1} | > 0% |

---

## API Reference

**Base URL (Docker):** `http://localhost:8001` — interactive docs at `/docs`.

### `POST /calcular_pd` — quantitative only

```json
// Request
{ "id_empresa": 42 }

// Response 200 OK
{ "id_empresa": 42, "pd_12m": 0.0312, "banda_score": "B" }
```

### `POST /trigger_assessment` — full agentic workflow

Runs `quantitative → financial → decision → (hitl | report)`. Returns the report — or, if HITL fired, the interrupt payload and a `thread_id` to resume with.

```json
// Request
{ "id_empresa": 1 }

// Response 200 OK — paused for human review
{
  "thread_id": "company-1-7b3f9c2a",
  "paused": true,
  "interrupt": { "kind": "credit_review", "pd_score": 0.1532, "risk_band": "CCC", ... },
  "state": { "assessment": { "risk_level": "very_high", "red_flags": [...], "recommendation": "escalate_human" }, ... }
}
```

### `POST /resume_assessment` — submit human decision

```json
{
  "thread_id": "company-1-7b3f9c2a",
  "decision": "approve" | "reject" | "request_more_info",
  "reviewer": "wagner@example.com",
  "rationale": "Validated 2024 audited statements; collateral covers exposure."
}
```

### `GET /hitl_pending` · `GET /hitl_decisions`

Read the pending HITL queue and the immutable decision audit log.

### `GET /health`

```json
{ "status": "ok" }
```

---

## Quick Start with Docker

### Prerequisites

- Docker Desktop 24+ with Compose V2
- Anthropic API key → [console.anthropic.com](https://console.anthropic.com)
- *(Optional, but recommended)* LangSmith account → [smith.langchain.com](https://smith.langchain.com)

### 1 — Clone & configure

```bash
git clone https://github.com/Wagnerdata/credit-risk-ai-agents.git
cd credit-risk-ai-agents
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY (required) and LANGSMITH_API_KEY (optional)
```

### 2 — Provide data + model artifacts

These are NOT committed to the repo. Put them in:

```
datos/
├── pd_validacion.csv
└── estados_financieros_validacion.csv

artefactos/
└── modelo_pd.pkl   ← dict: { modelo, escalador, columnas_caracteristicas }
```

### 3 — Build and run

```bash
docker compose up --build -d
```

| Service | URL | Purpose |
|---|---|---|
| API + agents | http://localhost:8001 | REST API |
| API docs | http://localhost:8001/docs | OpenAPI / Swagger |
| Analyst dashboard | http://localhost:8502 | Single-company UI (slice 1) |
| Ops console | http://localhost:8503 | HITL · Evals · Prompts · Drift · Economics (slice 2) |
| Redis | localhost:6380 | Checkpoints + queues |

### Useful commands

```bash
docker compose logs -f api          # follow API logs (now with structured exception traces)
docker compose logs -f ops          # follow ops console logs
docker compose down                 # stop
docker compose down -v              # stop + remove volumes (⚠ deletes checkpoints & queues)
```

---

## Local Development

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # fill in your keys
# Terminal 1 — API
uvicorn api_pd:app --reload --port 8001
# Terminal 2 — Ops console
streamlit run streamlit_ops.py --server.port 8503
```

---

## MCP Server — live demo

The same backend is exposed as an **MCP server** (`mcp_server.py`) so any MCP-compatible client (Claude Desktop, Cursor IDE, Continue, etc.) can call the credit-risk tools directly. No extra wrappers.

### Tools exposed

| Tool | Purpose |
|---|---|
| `calcular_pd(company_id)` | Run the Random Forest model only — fast quantitative score |
| `analizar_empresa(company_id)` | Full LangGraph workflow with HITL routing |
| `obtener_caso_hitl(limit)` | List SME cases currently pending human review |

Plus the resource `credit-risk://risk-bands` describing the Basel III scale.

### Confirmed end-to-end run — empresa 1

**Path:** MCP → Claude Desktop → `/trigger_assessment` → LangGraph (`quantitative → financial → decision → hitl`) → Claude tool-use → HITL escalation → LangSmith trace.

**Quantitative layer** (Random Forest):

| Field | Value |
|---|---|
| `pd_score` | **0.1532** (15.32%) |
| `risk_band` | **CCC** |
| `confidence` | 1.00 |

**Financial layer** (ratios from `estados_financieros_validacion.csv`):

| Ratio | Value | Verdict |
|---|---|---|
| `ratio_liquidez` | 6.98× | strong |
| `ratio_apalancamiento` | 2.94× | acceptable |
| `margen_ebitda` | **−7.60%** | weakness |
| `cobertura_intereses` | **−1.79×** | weakness |
| `crecimiento_ingresos` | **−20.30%** | weakness |

**Decision layer** (Claude orchestrator output via `submit_risk_assessment` tool-use):

```json
{
  "risk_level": "very_high",
  "recommendation": "escalate_human",
  "rationale": "PD a 12m de 15.32% en banda CCC, con margen EBITDA negativo (−7.60%) y cobertura de intereses negativa (−1.79x) que evidencian incapacidad operativa para servir deuda. La liquidez (6.98x) y apalancamiento (2.94x) son aceptables pero no compensan la destrucción de caja operativa y la contracción de ingresos del −20.30%.",
  "red_flags": [
    "PD 12m de 15.32% supera ampliamente el umbral del 5%",
    "Cobertura de intereses negativa (−1.79x): el EBITDA no cubre el servicio de la deuda",
    "Margen EBITDA negativo (−7.60%): pérdidas operativas estructurales",
    "Caída de ingresos del 20.30% interanual",
    "Banda CCC: grado especulativo profundo"
  ],
  "items_to_verify": [
    "Sostenibilidad de la liquidez 6.98x: composición del activo corriente y calidad de cuentas por cobrar",
    "Causa de la caída de ingresos −20.30% y plan de recuperación comercial",
    "Proyecciones de EBITDA y cronograma de retorno a cobertura de intereses >2x",
    "Vencimientos de deuda en los próximos 12 meses y opciones de refinanciación",
    "Posibles garantías reales o avales que mitiguen la severidad de pérdida"
  ]
}
```

**Routing:** `needs_human_review = true` (`PD 15.32% > umbral 5.00%`) → graph paused at `hitl` node, case enqueued in Redis with `thread_id = company-1-b3d9c318`, awaiting human decision via `/resume_assessment`. The full run is traced in LangSmith under project `credit-risk-v2`, prompt version `v2`.

### Observability — what every run captures

Every assessment lands in LangSmith with these dimensions, viewable per-node and aggregated in the **Economics** tab of the ops console:

| Dimension | Captured for | Surfaced as |
|---|---|---|
| **Input tokens** | each LLM call (`decision` node) | Per-run breakdown · 30-day trend |
| **Output tokens** | each LLM call | Per-run breakdown · 30-day trend |
| **Cache-read tokens** | system prompt with `cache_control: ephemeral` | Cache hit rate · USD saved |
| **Cache-write tokens** | first call after prompt change | Bootstrap cost |
| **Latency per node** | `quantitative` · `financial` · `decision` · `hitl` · `report` | p50 / p95 per node, end-to-end |
| **Cost per assessment** | input·output·cache prices × token counts | USD per run · monthly projection |
| **Prompt version** | tagged on every run (`v1` / `v2` / …) | A/B comparison in Economics tab |
| **Thread ID** | propagated via `langgraph_checkpoint_ns` | Correlates HITL pause ↔ resume |
| **Eval scores** | LLM-as-judge across 4 dimensions | CI gate on PRs, regression detection |

### Measured performance — empresa 1 run (LangSmith dashboard, project `credit-risk-v2`)

| Metric | Value | Source |
|---|---|---|
| **End-to-end latency (P99)** | ~10–12 s | LangSmith → Traces → Trace Latency |
| **LLM call latency (P99)** | ~8–10 s | LangSmith → LLM Calls → LLM Latency |
| **Decision node latency** | ~10 s (≈90% of run) | Run Types → Median Latency by Run Name |
| **Other nodes** (`quantitative`, `financial`, `hitl`) | < 1 s each | Run Types → Median Latency by Run Name |
| **Input tokens** | **1,883** | Cost & Tokens → Input Tokens |
| **Output tokens** | **591** | Cost & Tokens → Output Tokens |
| **Total tokens** | **2,474** | input + output |
| **Cost per assessment** | ~$0.02–0.03 | Cost & Tokens → Cost per Trace |
| **Success rate** | 100% (0 errors) | Traces → Trace Error Rate |

**Reading**: the orchestrator's `decision` node is, as expected, the bottleneck (~90% of end-to-end time and 100% of the cost). The three deterministic nodes (`quantitative` → API call, `financial` → ratio math, `hitl` → interrupt) run in well under a second combined. The 591 output tokens are dense because the LLM emits a fully-structured `RiskAssessment` (rationale + 5 red flags + 5 verification items) via tool-use, not free text — no padding. **Per-assessment cost in the low single cents is what makes this economically viable** for a credit team scaling to thousands of SMEs/month. With prompt caching enabled, repeat runs amortise the system prompt at ~10% of input price (visible in the Economics tab).

### Per-node breakdown — what gets traced

Each call to `/trigger_assessment` produces 4 depth-1 spans in LangSmith (one per executed node — `hitl` only appears when escalation fires), each with its own latency, token count and any thrown exceptions:

| Node | Type | Tokens | Notes |
|---|---|---|---|
| `quantitative` | HTTP → FastAPI | 0 | Calls `/calcular_pd`, deterministic Random Forest |
| `financial` | Pure compute | 0 | 5 ratios from `estados_financieros_validacion.csv` |
| `decision` | LLM (Claude tool-use) | 1,883 in / 591 out | The only billable call; system prompt is cached |
| `hitl` | LangGraph interrupt | 0 | Pauses the graph; checkpoint persisted to Redis |
| `report` | Pure compute | 0 | Markdown synthesis (skipped when HITL fires) |

### Hardening for live demos

- **Per-tool token-bucket rate limit** (`MCP_RATE_LIMIT_PER_MIN`, default 20/min). Stops accidental API spam during a demo or interview screenshare.
- **Anthropic prompt caching** on the orchestrator system prompt (`cache_control: { type: "ephemeral" }`). After the first run, repeated calls read the cached prefix at ~10% of the input price — visible in the Economics tab as concrete USD savings.
- **Same business logic as the FastAPI stack** — the MCP server is a thin adapter, not a parallel implementation.

### Run locally

```bash
python mcp_server.py                       # stdio transport (default)
MCP_TRANSPORT=http python mcp_server.py    # streamable-http for remote demos
```

### Connect Claude Desktop

Edit `%APPDATA%\Claude\claude_desktop_config.json` (Windows) or `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS):

```json
{
  "mcpServers": {
    "credit-risk": {
      "command": "python",
      "args": ["C:/Users/.../credit-risk-ai-agents/mcp_server.py"],
      "env": {
        "API_URL": "http://localhost:8001",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

Restart Claude Desktop. The tools appear in the 🔧 menu.

**Demo prompt:**
> *"Analiza la empresa 1, luego lista los casos pendientes de revisión humana."*

Expected behaviour: Claude calls `analizar_empresa(1)` → workflow returns `paused_for_human_review: true` with the escalation reason → Claude then calls `obtener_caso_hitl()` and surfaces the case for the reviewer.

### Connect Cursor IDE

Settings → MCP → Add server → command `python`, args `["mcp_server.py"]`. Same env vars.

---

## Economics — operational cost tracking

> *"The system tracks its own operational economics: cost per assessment, token breakdown by graph node, and caching savings — because in production, every API call has a price."*

The **Economics** tab in the ops console (`streamlit_ops.py`) reads `usage_metadata` from every LangSmith trace and computes:

- **Cost per assessment** in USD.
- **Token breakdown by graph node** — typically `decision` is the only LLM call.
- **30-day cost + volume trend.**
- **Cache hit rate** and explicit USD **savings from Anthropic prompt caching**.
- **Monthly projection** from the 7-day moving average.
- **Per-run cost alert** when the average exceeds `COST_ALERT_PER_RUN`.

All prices live in `.env` — when Anthropic updates pricing you change one variable, not code:

```env
ANTHROPIC_PRICE_INPUT=3.00         # USD per 1M tokens
ANTHROPIC_PRICE_OUTPUT=15.00
ANTHROPIC_PRICE_CACHE_READ=0.30
ANTHROPIC_PRICE_CACHE_WRITE=3.75
COST_ALERT_PER_RUN=0.05
```

Daily aggregates are persisted in Redis (30-day TTL) so the trend survives container restarts.

---

## Eval Suite & CI Gate

`eval/golden_cases.jsonl` holds **25 hand-curated SME cases** spanning clean approves, clear rejects, escalation borderlines, and contradictory-signal cases. Each carries the expected PD, band, decision and risk level.

`eval/judge.py` uses **Claude Haiku** as an LLM-as-judge scoring each `RiskAssessment` along four dimensions (0.0–1.0):

1. **Faithfulness** — does the rationale use the real ratio numbers?
2. **Coherence** — is the rationale consistent with the recommendation?
3. **Red-flag quality** — do flagged risks match the actual weaknesses?
4. **Schema compliance** — is the structured output valid?

```bash
python -m eval.run_suite                       # score the active prompt
python -m eval.run_suite --compare v1 v2       # side-by-side prompt diff
python -m eval.run_suite --gate                # exit non-zero if < EVAL_GATE_THRESHOLD
```

**`.github/workflows/eval.yml`** runs on every PR touching `prompts/`, `graph/nodes.py`, or the eval code. The job installs deps, runs the suite, fails the PR if aggregate < `0.75` (configurable), uploads the JSON report as an artifact, and posts a sticky comment with per-dimension means + decision-mismatch cases.

Required GitHub secrets: `ANTHROPIC_API_KEY` (and optionally `LANGSMITH_API_KEY`).

---

## Drift Monitoring

The **Drift** tab in the ops console computes **PSI** (Population Stability Index) and **CSI** (Characteristic Stability Index) on each feature, comparing the live distribution against the training reference. Thresholds follow **Basel III practitioner conventions**:

| PSI | Verdict |
|---|---|
| `< 0.10` | Stable |
| `0.10 – 0.25` | Watch — moderate drift |
| `> 0.25` | Action — significant drift, retrain candidate |

---

## Project Structure

```
credit-risk-ai-agents/
│
├── api_pd.py                    # FastAPI — model + LangGraph trigger/resume + HITL endpoints
│                                #   + global exception handler + structured logging
├── agentes.py                   # Legacy CrewAI crew (kept for backwards compat)
├── app_streamlit.py             # Slice 1 — single-company analyst dashboard
├── streamlit_ops.py             # Slice 2 — ops console: HITL · Evals · Prompts · Drift · Economics
├── mcp_server.py                # MCP server — 3 tools + 1 resource, stdio + http transports
│
├── graph/                       # LangGraph stateful workflow
│   ├── state.py                 # Typed state + Pydantic structured outputs
│   ├── nodes.py                 # quant → financial → decision → hitl|report
│   └── graph.py                 # StateGraph + RedisSaver checkpointer (ExitStack lifecycle)
│
├── prompts/                     # Prompts as code (versioned in git + LangSmith Prompt Hub)
│   ├── registry.py
│   ├── v1_orchestrator.md
│   └── v2_orchestrator.md
│
├── hitl/                        # Human-in-the-loop queue + audit log
│   ├── queue.py
│   └── decisions.py
│
├── eval/                        # Evals, drift, economics
│   ├── golden_cases.jsonl       # 25 SME cases with expected decisions
│   ├── judge.py                 # LLM-as-judge (Haiku) — 4 dimensions
│   ├── run_suite.py             # Suite runner + v1 vs v2 comparison + CI gate
│   ├── langsmith_metrics.py     # LangSmith client wrapper
│   ├── drift.py                 # PSI / CSI (Basel III thresholds)
│   └── economics.py             # Cost/token accounting from LangSmith usage_metadata
│
├── .github/workflows/eval.yml   # CI eval gate — runs on PRs touching prompts or graph
│
├── datos/                       # Input data (not committed)
├── artefactos/                  # Model artifacts (not committed)
│
├── Dockerfile                   # Python 3.11-slim image
├── docker-compose.yml           # redis + api:8001 + dashboard:8502 + ops:8503
├── .env.example                 # Environment variable template (no secrets)
├── requirements.txt
└── README.md
```

---

## Interview narrative

Three sentences I use to frame the project depending on what the interviewer is optimising for:

1. **ML in production.**
   *"I trained a Random Forest that hits AUC 0.95 and KS 0.86 on SME default prediction, then put it behind a FastAPI service and a Streamlit dashboard, containerized with Docker — not a notebook, a system a credit analyst can actually open and use."*

2. **Modern AI Engineering.**
   *"On top of the model I built a LangGraph agentic workflow where Claude reasons about the score using tool-use to force a structured output, escalates the hard cases to a human via a Redis-checkpointed interrupt, and every step is traced end-to-end in LangSmith — same backend exposed both as REST and as an MCP server for Claude Desktop."*

3. **Production thinking — what most portfolio projects skip.**
   *"It treats the AI layer like real software: prompts versioned in Git, an LLM-as-judge eval suite running as a CI gate on every PR, PSI/CSI drift monitoring with Basel III thresholds, and a per-run economics tab that turns LangSmith usage metadata into cost-per-assessment and dollar savings from prompt caching."*

---

## Author

**Wagner Alexandre Campos** — Data Scientist / Analytics → AI Engineer (Barcelona)

- 1.5 years of intensive Data Science & ML training (Google / Coursera, Correlation One)
- Stack: Python · FastAPI · LangGraph · Anthropic Claude · MCP · scikit-learn · Streamlit · Docker · Redis · LangSmith
- Domain: Credit risk modeling, financial ratio analysis, agentic AI for financial workflows

---

## License

MIT — see [LICENSE](LICENSE).
