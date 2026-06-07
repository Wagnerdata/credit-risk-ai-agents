
import logging
import os
import pickle
import sys
import traceback
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
log = logging.getLogger("credit-risk.api")

ruta_base = os.path.dirname(__file__)
MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(ruta_base, "artefactos"))
DATA_DIR   = os.getenv("DATA_DIR",   os.path.join(ruta_base, "datos"))

with open(os.path.join(MODELS_DIR, "modelo_pd.pkl"), "rb") as f:
    artefacto = pickle.load(f)

modelo = artefacto["modelo"]
escalador = artefacto["escalador"]
columnas_caracteristicas = artefacto["columnas_caracteristicas"]

df_validacion = pd.read_csv(os.path.join(DATA_DIR, "pd_validacion.csv"))

app = FastAPI(title="Credit Risk AI — PD model + LangGraph agentic workflow")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all: without this, an unhandled exception inside a sync endpoint
    becomes a bare 500 with no body and the traceback only lands on stderr —
    which is invisible behind Docker if you only tail stdout.
    """
    log.exception(
        "Unhandled exception on %s %s: %s: %s",
        request.method, request.url.path, type(exc).__name__, exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": type(exc).__name__,
            "detail": str(exc),
            "path": request.url.path,
            "traceback": traceback.format_exc().splitlines()[-12:],
        },
    )


@app.get("/health")
def health():
    return {"status": "ok"}


class SolicitudPD(BaseModel):
    id_empresa: int


class RespuestaPD(BaseModel):
    id_empresa: int
    pd_12m: float
    banda_score: str


def pd_a_banda(pd_12m: float) -> str:
    if pd_12m <= 0.005:
        return "A"
    elif pd_12m <= 0.015:
        return "BBB"
    elif pd_12m <= 0.03:
        return "BB"
    elif pd_12m <= 0.07:
        return "B"
    else:
        return "CCC"


def calcular_pd_empresa(id_empresa: int) -> Optional[RespuestaPD]:
    filas = df_validacion[df_validacion["id_empresa"] == id_empresa]
    if filas.empty:
        return None

    fila = filas.iloc[-1]
    X = fila[columnas_caracteristicas].values.reshape(1, -1)
    X_esc = escalador.transform(X)
    pd_estimado = float(modelo.predict_proba(X_esc)[0, 1])
    banda = pd_a_banda(pd_estimado)

    return RespuestaPD(
        id_empresa=id_empresa,
        pd_12m=pd_estimado,
        banda_score=banda
    )


@app.post("/calcular_pd", response_model=RespuestaPD)
def endpoint_calcular_pd(solicitud: SolicitudPD):
    resultado = calcular_pd_empresa(solicitud.id_empresa)
    if resultado is None:
        raise HTTPException(status_code=404, detail="id_empresa no encontrado en el conjunto de validación.")
    return resultado


# ── LangGraph agentic workflow endpoints ──────────────────────────────────
# These are wrapped in try/except so the API still starts even if the
# LangGraph optional deps are missing (e.g. during a base-image build).
class TriggerRequest(BaseModel):
    id_empresa: int
    thread_id: Optional[str] = None


class ResumeRequest(BaseModel):
    thread_id: str
    decision: str = Field(..., pattern="^(approve|reject|request_more_info)$")
    reviewer: str
    rationale: Optional[str] = None


class AssessmentResponse(BaseModel):
    thread_id: str
    paused: bool
    interrupt: Optional[dict] = None
    state: dict


@app.post("/trigger_assessment", response_model=AssessmentResponse)
def trigger_assessment(req: TriggerRequest) -> Any:
    log.info(
        "trigger_assessment start id_empresa=%s thread_id=%s",
        req.id_empresa, req.thread_id,
    )
    try:
        from graph import run_assessment
        from hitl import HITLQueue
    except ImportError as e:
        log.exception("LangGraph stack import failed")
        raise HTTPException(status_code=503, detail=f"LangGraph stack not available: {e}")

    try:
        result = run_assessment(req.id_empresa, thread_id=req.thread_id)
    except HTTPException:
        raise
    except Exception as e:
        log.exception(
            "run_assessment crashed id_empresa=%s thread_id=%s",
            req.id_empresa, req.thread_id,
        )
        raise HTTPException(
            status_code=500,
            detail={
                "error": type(e).__name__,
                "message": str(e),
                "where": "run_assessment",
                "id_empresa": req.id_empresa,
            },
        )

    try:
        if result["paused"] and result["interrupt"]:
            HITLQueue().enqueue(result["thread_id"], result["interrupt"])
    except Exception:
        log.exception(
            "HITL enqueue failed thread_id=%s — assessment ran but case not queued",
            result.get("thread_id"),
        )

    log.info(
        "trigger_assessment ok id_empresa=%s thread_id=%s paused=%s",
        req.id_empresa, result["thread_id"], result["paused"],
    )
    return result


@app.post("/resume_assessment", response_model=AssessmentResponse)
def resume_assessment(req: ResumeRequest) -> Any:
    log.info(
        "resume_assessment thread_id=%s decision=%s reviewer=%s",
        req.thread_id, req.decision, req.reviewer,
    )
    try:
        from graph import resume_with_decision
        from hitl import HITLQueue, DecisionLog
        from hitl.decisions import DecisionRecord
    except ImportError as e:
        log.exception("LangGraph stack import failed on resume")
        raise HTTPException(status_code=503, detail=f"LangGraph stack not available: {e}")

    q = HITLQueue()
    case = q.get(req.thread_id)
    if case is None:
        raise HTTPException(status_code=404, detail="thread_id no encontrado en la cola HITL")

    decision_payload = {
        "decision": req.decision,
        "reviewer": req.reviewer,
        "rationale": req.rationale,
    }
    try:
        result = resume_with_decision(req.thread_id, decision_payload)
    except Exception as e:
        log.exception("resume_with_decision crashed thread_id=%s", req.thread_id)
        raise HTTPException(
            status_code=500,
            detail={
                "error": type(e).__name__,
                "message": str(e),
                "where": "resume_with_decision",
                "thread_id": req.thread_id,
            },
        )

    assessment = (result.get("state") or {}).get("assessment") or {}
    DecisionLog().record(DecisionRecord(
        thread_id=req.thread_id,
        company_id=case.company_id,
        decision=req.decision,
        reviewer=req.reviewer,
        rationale=req.rationale,
        agent_recommendation=assessment.get("recommendation"),
        pd_score=case.pd_score,
        risk_band=case.risk_band,
        prompt_version=(result.get("state") or {}).get("prompt_version", "unknown"),
    ))
    q.remove(req.thread_id)
    return result


@app.get("/hitl_pending")
def hitl_pending(limit: int = 50) -> list[dict]:
    try:
        from hitl import HITLQueue
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"HITL stack not available: {e}")
    from dataclasses import asdict
    return [asdict(c) for c in HITLQueue().list_pending(limit=limit)]


@app.get("/hitl_decisions")
def hitl_decisions(limit: int = 100) -> list[dict]:
    try:
        from hitl import DecisionLog
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"HITL stack not available: {e}")
    from dataclasses import asdict
    return [asdict(r) for r in DecisionLog().recent(limit=limit)]
