# Credit Risk AI System — SME Default Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.41-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/CrewAI-Agents-6A0DAD?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Claude-Anthropic-191919?style=for-the-badge&logo=anthropic&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/Redis-7-DC382D?style=for-the-badge&logo=redis&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> End-to-end credit risk platform: a Random Forest model predicts 12-month default probability for SMEs, while 3 autonomous AI agents (CrewAI + Claude) analyze financial ratios and generate executive-ready credit reports — all served through a REST API and interactive dashboard, containerized with Docker.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Model Performance](#model-performance)
- [Dashboard](#dashboard)
- [Risk Band Scale](#risk-band-scale)
- [Key Financial Ratios](#key-financial-ratios)
- [API Reference](#api-reference)
- [Quick Start with Docker](#quick-start-with-docker)
- [Local Development](#local-development)
- [Project Structure](#project-structure)
- [Author](#author)

---

## Overview

This system solves a real credit risk problem: **how to efficiently assess the default risk of small and medium enterprises (SMEs)** combining quantitative models with qualitative AI analysis.

**Two-layer approach:**

1. **Quantitative layer** — A trained Random Forest classifier predicts the 12-month probability of default (PD) and maps it to a standard credit risk band (A → CCC), served via a FastAPI REST endpoint.

2. **Qualitative layer** — A CrewAI crew of 3 specialized agents, powered by Anthropic Claude, automatically queries the model API, analyzes financial statements (5 key ratios), synthesizes both signals, and produces a structured executive credit report — ready for a human analyst to act on.

---

## System Architecture

```
                     ┌─────────────────────────────────┐
                     │         Streamlit Dashboard      │
                     │  Company ID input → Risk gauge   │
                     │  + AI Executive Report           │
                     └──────────┬──────────────────────┘
                                │ HTTP (API_URL env var)
                     ┌──────────▼──────────────────────┐
                     │    FastAPI  :8001                │
                     │   POST /calcular_pd              │
                     │   GET  /health                   │
                     └──────────┬──────────────────────┘
                  ┌─────────────┴──────────────────┐
                  │                                │
     ┌────────────▼───────────┐      ┌─────────────▼────────────┐
     │  Random Forest Model   │      │    CrewAI Agent Crew      │
     │  + StandardScaler      │      │                           │
     │  modelo_pd.pkl         │      │  Agent 1: PD Specialist   │
     │  → PD% + Risk Band     │      │  Agent 2: Ratio Analyst   │
     └────────────────────────┘      │  Agent 3: Orchestrator    │
                                     │  LLM: Claude (Anthropic)  │
                                     └───────────────────────────┘
                                                  │
                                     ┌────────────▼──────────────┐
                                     │  Redis :6379  (cache)     │
                                     └───────────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **ML Model** | scikit-learn 1.5 · Random Forest · StandardScaler | 12-month PD prediction |
| **REST API** | FastAPI 0.115 · Pydantic 2.10 · Uvicorn | Serve model predictions |
| **AI Agents** | CrewAI · Anthropic Claude (`claude-opus-4-7`) | Autonomous financial analysis |
| **Dashboard** | Streamlit 1.41 · Plotly 5.24 | Interactive risk visualization |
| **Cache** | Redis 7 | Response caching layer |
| **Data** | pandas 2.2 · numpy 1.26 | Data wrangling & feature engineering |
| **Runtime** | Docker · Docker Compose | Container orchestration |
| **Config** | python-dotenv | Secrets via environment variables |

---

## Model Performance

The Random Forest classifier was trained on an SME financial dataset with temporal train/test split to prevent data leakage.

Trained on 420 SMEs, evaluated on a 30% stratified hold-out (180 companies, 3.7% default rate).

| Metric | Score | Notes |
|--------|-------|-------|
| **AUC-ROC** | **0.9554** | Excellent discriminatory power |
| **Gini Coefficient** | **0.9108** | 2 × AUC − 1 |
| **KS Statistic** | **0.8613** | Max separation between default / non-default score distributions |
| **Precision** | 0.42 | Low by design — model maximizes recall (`class_weight="balanced"`) |
| **Recall** | **0.7143** | Catches 71% of actual defaulters |
| **F1-Score** | 0.5263 | Harmonic mean of precision & recall |
| **Accuracy** | 0.9500 | 95% overall (dominated by non-default class) |

> **Design choice — Basel III alignment:** Low precision is by design — in credit risk, an undetected default costs significantly more than a false alarm (`class_weight="balanced"`). This follows Basel III risk management conventions, where capital requirements are calibrated to conservative loss estimates. The human analyst validates all flagged cases before any credit decision is made.

**Top predictive features** (Random Forest importance):

| Feature | Importance | Role |
|---------|-----------|------|
| EBITDA Margin | 22.7% | Operating profitability signal |
| ROA | 19.1% | Asset efficiency signal |
| Debt / EBITDA | 17.5% | Leverage sustainability |
| Interest Coverage | 17.0% | Debt service capacity |
| Leverage Ratio | 10.3% | Balance sheet structure |

**Risk band calibration** (PD thresholds aligned with Basel III conventions):

| Band | PD Threshold | Interpretation |
|------|-------------|----------------|
| A | ≤ 0.50% | Investment grade — Very low risk |
| BBB | 0.50% – 1.50% | Investment grade — Low risk |
| BB | 1.50% – 3.00% | Speculative — Medium risk |
| B | 3.00% – 7.00% | Speculative — High risk |
| CCC | > 7.00% | Distressed — Very high risk |

> Model artifacts (`modelo_pd.pkl`) are stored in the `models_data` Docker volume and persist across container restarts.

---

## Dashboard

The Streamlit dashboard (`app_streamlit.py`) provides a single-page interface for credit analysts:

**Left panel — ML Model Prediction**
- Plotly gauge chart with color-coded risk zones (green → red)
- Default probability displayed as a percentage
- Risk band highlighted with traffic-light color coding
- Summary metrics table

**Right panel — AI Agent Analysis**
- Real-time CrewAI crew execution (3 agents, sequential process)
- Agent 1 queries the FastAPI model and interprets the PD output
- Agent 2 reads financial statements and computes 5 key ratios with strengths/weaknesses
- Agent 3 synthesizes both analyses into a 2–3 paragraph executive credit report
- Final report rendered as formatted markdown

**Sidebar**
- Company ID input (numeric selector)
- One-click "Analyze Company" trigger
- System architecture summary

Dashboard URL (Docker): `http://localhost:8502`

---

## Key Financial Ratios

| Ratio | Formula | Healthy Threshold |
|-------|---------|-------------------|
| **Liquidity (Current Ratio)** | Current Assets / Current Liabilities | ≥ 1.2 |
| **Leverage** | Total Liabilities / Equity | ≤ 3.0 |
| **EBITDA Margin** | EBITDA / Revenue | > 10% |
| **Interest Coverage** | EBITDA / Interest Expense | > 3.0x |
| **Revenue Growth (YoY)** | (Revenue_t − Revenue_{t-1}) / Revenue_{t-1} | > 0% |

---

## API Reference

**Base URL (Docker):** `http://localhost:8001`

### `POST /calcular_pd`

Predict 12-month default probability for an SME.

**Request**
```json
{ "id_empresa": 42 }
```

**Response `200 OK`**
```json
{
  "id_empresa": 42,
  "pd_12m": 0.0312,
  "banda_score": "B"
}
```

**Response `404 Not Found`**
```json
{ "detail": "id_empresa no encontrado en el conjunto de validación." }
```

### `GET /health`

Health check for container orchestration.

```json
{ "status": "ok" }
```

**Interactive docs:** `http://localhost:8001/docs`

---

## Quick Start with Docker

### Prerequisites

- Docker Desktop 24+ with Compose V2
- Anthropic API key → [console.anthropic.com](https://console.anthropic.com)

### 1 — Clone

```bash
git clone https://github.com/Wagnerdata/credit-risk-ai-agents.git
cd credit-risk-ai-agents
```

### 2 — Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your key:

```env
ANTHROPIC_API_KEY=sk-ant-your-key-here
REDIS_URL=redis://redis:6379/0
MODELS_DIR=/app/models
DATA_DIR=/app/datos
```

### 3 — Add data & model artifacts

```
datos/
├── pd_validacion.csv
└── estados_financieros_validacion.csv

artefactos/
└── modelo_pd.pkl          ← dict with keys: modelo, escalador, columnas_caracteristicas
```

> The trained `.pkl` is not committed to the repo. Run your training pipeline to generate it, then copy it into `artefactos/`. It will be served from the `models_data` Docker volume.

### 4 — Build and run

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| Dashboard | http://localhost:8502 |
| API | http://localhost:8001 |
| API Docs | http://localhost:8001/docs |

### Useful commands

```bash
# Run in background
docker compose up --build -d

# View logs
docker compose logs -f api
docker compose logs -f dashboard

# Stop
docker compose down

# Stop and remove volumes (⚠ deletes cached models)
docker compose down -v
```

---

## Local Development

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# Terminal 1 — start API
uvicorn api_pd:app --reload --port 8001

# Terminal 2 — start dashboard
streamlit run app_streamlit.py --server.port 8502
```

---

## Project Structure

```
credit-risk-ai-agents/
│
├── api_pd.py                    # FastAPI — /calcular_pd + /health
├── agentes.py                   # CrewAI crew — 3 agents, Anthropic LLM
├── app_streamlit.py             # Streamlit dashboard — gauge + AI report
│
├── datos/                       # Input data (not committed)
│   ├── pd_validacion.csv
│   └── estados_financieros_validacion.csv
│
├── artefactos/                  # Model artifacts (not committed)
│   └── modelo_pd.pkl
│
├── Dockerfile                   # Python 3.11-slim image
├── docker-compose.yml           # redis + api:8001 + dashboard:8502
├── .env.example                 # Environment variable template
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## Author

**Wagner Alexandre Campos**
Data Analyst | Credit Risk & Financial Intelligence

- 1.5 years of intensive Data Science & ML training (Google / Coursera, Correlation One)
- Stack: Python · FastAPI · CrewAI · scikit-learn · Streamlit · Plotly · Docker
- Domain: Credit risk modeling, financial ratio analysis, autonomous AI agents

---

## License

MIT License — see [LICENSE](LICENSE) for details.
