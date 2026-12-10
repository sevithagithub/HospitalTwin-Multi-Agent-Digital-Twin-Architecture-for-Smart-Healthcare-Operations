from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from .db import SessionLocal, init_db, AuditLog
from .schemas import LoginRequest, EventRequest, SimulationRequest, ChatRequest
from .security import authenticate, create_token, current_user, require_roles
from .twin import DigitalTwin
from .events import publish_event
from .predict import predict_current, train_models, available_models
from .agents import run_agents
from .rag import RAGEngine
from .graph import KnowledgeGraph
from .simulation import simulate
from .hospital_recommender import HospitalRecommender

from pathlib import Path
import json


app = FastAPI(
    title="Smart Healthcare Digital Twin API",
    version="1.0.0",
    description="Real-data patient-centric hospital recommendation prototype",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------
# GLOBAL COMPONENTS
# -------------------------------------------------------------------

twin = DigitalTwin()
rag = RAGEngine()
graph = KnowledgeGraph()
hospital_recommender = HospitalRecommender()


# -------------------------------------------------------------------
# STARTUP
# -------------------------------------------------------------------

@app.on_event("startup")
def startup():
    init_db()


# -------------------------------------------------------------------
# DATABASE SESSION
# -------------------------------------------------------------------

def db():
    session = SessionLocal()

    try:
        yield session

    finally:
        session.close()


# -------------------------------------------------------------------
# BASIC ROUTES
# -------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "Smart Healthcare Patient Assistant",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "smart-healthcare-digital-twin",
    }


# -------------------------------------------------------------------
# AUTHENTICATION
# -------------------------------------------------------------------

@app.post("/auth/login")
def login(
    req: LoginRequest,
    session: Session = Depends(db),
):
    user = authenticate(req.username, req.password)

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
        )

    session.add(
        AuditLog(
            username=req.username,
            action="login",
            details="Successful authentication",
        )
    )

    session.commit()

    return {
        "access_token": create_token(
            req.username,
            user["role"],
        ),
        "token_type": "bearer",
        "role": user["role"],
    }


# -------------------------------------------------------------------
# DIGITAL TWIN
# -------------------------------------------------------------------

@app.get("/api/twin")
def get_twin(
    specialty: str = "",
    user=Depends(current_user),
    session: Session = Depends(db),
):
    """
    Return the Digital Twin state.

    The selected specialty is passed to the Digital Twin so that
    hospital capacity is calculated for hospitals reporting that
    specialty.
    """

    return twin.snapshot(
        session,
        specialty=specialty,
    )


# -------------------------------------------------------------------
# DATA STATUS
# -------------------------------------------------------------------

@app.get("/api/data-status")
def data_status(
    user=Depends(current_user),
):
    root = Path(__file__).resolve().parents[2]

    raw = root / "data" / "raw"

    files = sorted(
        p.name
        for p in raw.glob("*.csv")
    )

    metrics_file = (
        root
        / "data"
        / "processed"
        / "model_metrics.json"
    )

    metrics = {}

    if metrics_file.exists():
        try:
            metrics = json.loads(
                metrics_file.read_text()
            )
        except Exception:
            metrics = {}

    return {
        "raw_csv_files": files,
        "models": sorted(
            available_models()
        ),
        "metrics": metrics,
    }


# -------------------------------------------------------------------
# EVENTS
# -------------------------------------------------------------------

@app.post("/api/events")
def event(
    req: EventRequest,
    user=Depends(current_user),
    session: Session = Depends(db),
):
    try:
        snapshot = twin.apply_event(
            session,
            req.event_type,
            req.payload,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    bus = publish_event(
        req.event_type,
        req.payload,
    )

    session.add(
        AuditLog(
            username=user["username"],
            action=req.event_type,
            details=str(req.payload),
        )
    )

    session.commit()

    return {
        "snapshot": snapshot,
        "event_bus": bus,
    }


# -------------------------------------------------------------------
# PREDICTIONS
# -------------------------------------------------------------------

@app.get("/api/predictions")
def predictions(
    user=Depends(current_user),
    session: Session = Depends(db),
):
    return predict_current(
        twin.snapshot(session)
    )


# -------------------------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------------------------

@app.post("/api/models/train")
def train(
    user=Depends(
        require_roles("admin")
    ),
):
    try:
        return train_models()

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot train: {e}",
        )


# -------------------------------------------------------------------
# HOSPITAL SPECIALTIES
# -------------------------------------------------------------------

@app.get("/api/hospital-specialties")
def hospital_specialties(
    user=Depends(current_user),
):
    return {
        "specialties":
            hospital_recommender.specialties()
    }


# -------------------------------------------------------------------
# HOSPITAL RECOMMENDATIONS
# -------------------------------------------------------------------

@app.get("/api/hospital-recommendations")
def hospital_recommendations(
    specialty: str = "",
    postcode: str = "",
    preferred_hospital: str = "",
    limit: int = 5,
    user=Depends(current_user),
):
    limit = min(
        max(limit, 1),
        10,
    )

    try:
        return hospital_recommender.recommend(
            specialty=specialty,
            postcode=postcode,
            preferred_hospital=preferred_hospital,
            limit=limit,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Hospital recommendation failed: {e}",
        )


# -------------------------------------------------------------------
# MULTI-AGENT SYSTEM
# -------------------------------------------------------------------

@app.get("/api/agents")
def agents(
    specialty: str = "",
    user=Depends(current_user),
    session: Session = Depends(db),
):
    return {
        "agents": run_agents(
            twin.snapshot(
                session,
                specialty=specialty,
            )
        )
    }


# -------------------------------------------------------------------
# WHAT-IF SIMULATION
# -------------------------------------------------------------------

@app.post("/api/simulation")
def simulation(
    req: SimulationRequest,
    specialty: str = "",
    user=Depends(current_user),
    session: Session = Depends(db),
):
    return simulate(
        twin.snapshot(
            session,
            specialty=specialty,
        ),
        req.scenario,
        req.severity,
    )


# -------------------------------------------------------------------
# RAG
# -------------------------------------------------------------------

@app.post("/api/rag/query")
def rag_query(
    req: ChatRequest,
    user=Depends(current_user),
):
    return rag.answer(
        req.question
    )


# -------------------------------------------------------------------
# KNOWLEDGE GRAPH
# -------------------------------------------------------------------

@app.get("/api/graph")
def graph_query(
    keyword: str | None = None,
    user=Depends(current_user),
):
    return {
        "relationships":
            graph.query(keyword)
    }


# -------------------------------------------------------------------
# AUDIT
# -------------------------------------------------------------------

@app.get("/api/audit")
def audit(
    user=Depends(
        require_roles("admin")
    ),
    session: Session = Depends(db),
):
    rows = (
        session
        .query(AuditLog)
        .order_by(
            AuditLog.created_at.desc()
        )
        .limit(100)
        .all()
    )

    return [
        {
            "username": row.username,
            "action": row.action,
            "created_at":
                row.created_at.isoformat(),
            "details": row.details,
        }
        for row in rows
    ]