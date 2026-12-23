from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from swarm_engine import SwarmEngine, load_registry, search_agents

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["registry"] = load_registry()
    state["engine"] = SwarmEngine(registry=state["registry"])
    yield


app = FastAPI(title="MYRA 2000-Agent Swarm API", version="1.0.0", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
origins = [o.strip() for o in raw_origins.split(",") if o.strip()] if raw_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=6000)
    max_agents: int = Field(default=5, ge=1, le=10)
    plan_only: bool = Field(default=True)
    run_qa: bool = Field(default=True)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "site": "MYRA",
        "orchestrator": "मायरा (Myra)",
        "total_agents": len(state.get("registry", [])),
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "total_agents": len(state.get("registry", [])),
        "api_configured": bool(os.getenv("AI_API_KEY", "").strip() and os.getenv("AI_MODEL", "").strip()),
    }


@app.get("/agents")
def list_agents(
    q: str = Query(default="", max_length=200),
    domain: str = Query(default="", max_length=100),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    registry = state["registry"]
    matches = search_agents(registry, q=q, domain=domain, limit=limit)
    return {
        "total_registry": len(registry),
        "returned": len(matches),
        "agents": [
            {
                "id": a["id"],
                "name": a["name"],
                "domain": a["domain"],
                "specialty": a["specialty"],
                "role": a["role"],
            }
            for a in matches
        ],
    }


@app.post("/run")
async def run_swarm(req: RunRequest) -> dict[str, Any]:
    engine: SwarmEngine = state["engine"]
    try:
        return await engine.run(
            task=req.task,
            max_agents=req.max_agents,
            plan_only=req.plan_only,
            run_qa=req.run_qa,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Swarm execution failed: {exc}") from exc
