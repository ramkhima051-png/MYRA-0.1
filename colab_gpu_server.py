from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from media_pipeline import RenderConfig, detect_gpu_info, run_story_video_job
from swarm_engine import SwarmEngine, load_registry, search_agents

OUTPUT_ROOT = Path(os.getenv("MYRA_OUTPUT_DIR", "myra_outputs")).resolve()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
ACCESS_TOKEN = os.getenv("MYRA_ACCESS_TOKEN", "").strip()
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")

state: dict[str, Any] = {}
jobs_lock = threading.Lock()
gpu_semaphore = threading.Semaphore(1)
jobs: dict[str, dict[str, Any]] = {}


def _save_job_status(job_id: str, payload: dict[str, Any]) -> None:
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    tmp = job_dir / "status.json.tmp"
    dst = job_dir / "status.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, dst)


def _load_existing_jobs() -> None:
    for status_file in OUTPUT_ROOT.glob("*/status.json"):
        try:
            data = json.loads(status_file.read_text(encoding="utf-8"))
            jid = data.get("job_id", "")
            if JOB_ID_RE.fullmatch(jid):
                jobs[jid] = data
        except Exception:
            continue


def verify_token(x_myra_token: str | None = Header(default=None, alias="X-MYRA-Token")) -> None:
    if not ACCESS_TOKEN:
        return
    if not x_myra_token or not hmac.compare_digest(x_myra_token.strip(), ACCESS_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid or missing X-MYRA-Token header.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["registry"] = load_registry()
    state["engine"] = SwarmEngine(registry=state["registry"])
    state["gpu"] = detect_gpu_info()
    _load_existing_jobs()
    yield


app = FastAPI(title="MYRA 2000-Agent Swarm + Colab GPU API", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-MYRA-Token"],
)


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=6000)
    max_agents: int = Field(default=5, ge=1, le=10)
    plan_only: bool = Field(default=True)
    run_qa: bool = Field(default=True)


class RenderRequest(BaseModel):
    topic_or_script: str = Field(..., min_length=5, max_length=60000)
    mode: str = Field(default="script", pattern="^(topic|script)$")
    title: str = Field(default="MYRA Hindi Story", max_length=160)
    aspect_ratio: str = Field(default="16:9", pattern="^(16:9|9:16)$")
    voice_gender: str = Field(default="male", pattern="^(male|female)$")
    voice_rate: str = Field(default="+0%", max_length=8)
    target_scenes: int = Field(default=6, ge=1, le=60)
    max_agents: int = Field(default=5, ge=1, le=10)
    use_gpu_images: bool = Field(default=True)
    burn_subtitles: bool = Field(default=False)
    inference_steps: int = Field(default=18, ge=10, le=35)
    seed: int = Field(default=42, ge=0, le=999999)
    bgm_filename: str = Field(default="", max_length=120)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "site": "MYRA",
        "orchestrator": "मायरा (Myra)",
        "total_agents": len(state.get("registry", [])),
        "gpu": state.get("gpu", {}),
        "token_required": bool(ACCESS_TOKEN),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "total_agents": len(state.get("registry", [])),
        "api_configured": bool(os.getenv("AI_API_KEY", "").strip() and os.getenv("AI_MODEL", "").strip()),
        "gpu": state.get("gpu", {}),
        "token_required": bool(ACCESS_TOKEN),
        "output_dir": str(OUTPUT_ROOT),
    }


@app.get("/gpu")
def gpu_status() -> dict[str, Any]:
    info = detect_gpu_info()
    state["gpu"] = info
    return info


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


@app.post("/run", dependencies=[Depends(verify_token)])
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


def _worker_thread(job_id: str, cfg: RenderConfig) -> None:
    def update_state(pct: int, stage: str, message: str, status: str = "running", result: dict[str, Any] | None = None, error: str = "") -> None:
        with jobs_lock:
            entry = jobs[job_id]
            entry["status"] = status
            entry["progress"] = pct
            entry["stage"] = stage
            entry["message"] = message
            entry["updated_at"] = time.time()
            entry["logs"] = (entry.get("logs", []) + [f"[{pct:3d}%] {message}"])[-25:]
            if result is not None:
                entry["result"] = result
            if error:
                entry["error"] = error
            snapshot = dict(entry)
        _save_job_status(job_id, snapshot)

    update_state(1, "queued", "GPU क्यू में इंतजार कर रहा है...", status="queued")
    with gpu_semaphore:
        try:
            engine: SwarmEngine | None = state.get("engine")
            res = asyncio.run(
                run_story_video_job(
                    cfg=cfg,
                    engine=engine,
                    progress_cb=lambda p, st, m: update_state(p, st, m, status="running"),
                )
            )
            update_state(100, "done", f"वीडियो तैयार: {res['size_mb']} MB ({res['duration_sec']}s)", status="done", result=res)
        except Exception as exc:
            update_state(0, "error", f"एरर: {exc}", status="error", error=str(exc))


@app.post("/render/start", dependencies=[Depends(verify_token)])
def start_render(req: RenderRequest) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    bgm_path = ""
    if req.bgm_filename.strip():
        safe_name = Path(req.bgm_filename.strip()).name
        candidate = (OUTPUT_ROOT / "bgm" / safe_name).resolve()
        if candidate.is_relative_to(OUTPUT_ROOT) and candidate.exists():
            bgm_path = str(candidate)

    cfg = RenderConfig(
        topic_or_script=req.topic_or_script,
        mode=req.mode,
        title=req.title,
        aspect_ratio=req.aspect_ratio,
        voice_gender=req.voice_gender,
        voice_rate=req.voice_rate,
        target_scenes=req.target_scenes,
        max_agents=req.max_agents,
        use_gpu_images=req.use_gpu_images,
        burn_subtitles=req.burn_subtitles,
        inference_steps=req.inference_steps,
        seed=req.seed,
        bgm_path=bgm_path,
        output_dir=str(OUTPUT_ROOT),
        job_id=job_id,
    )

    now = time.time()
    entry: dict[str, Any] = {
        "job_id": job_id,
        "title": req.title,
        "status": "queued",
        "progress": 0,
        "stage": "queued",
        "message": "जॉब शुरू हो रहा है...",
        "created_at": now,
        "updated_at": now,
        "logs": [],
        "result": None,
        "error": "",
    }
    with jobs_lock:
        jobs[job_id] = entry
        snapshot = dict(entry)
    _save_job_status(job_id, snapshot)

    t = threading.Thread(target=_worker_thread, args=(job_id, cfg), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "queued", "output_dir": str(OUTPUT_ROOT / job_id)}


@app.get("/render/status/{job_id}", dependencies=[Depends(verify_token)])
def render_status(job_id: str) -> dict[str, Any]:
    if not JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format.")
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(jobs[job_id])


@app.get("/render/jobs", dependencies=[Depends(verify_token)])
def render_jobs(limit: int = Query(default=15, ge=1, le=50)) -> dict[str, Any]:
    with jobs_lock:
        items = sorted(jobs.values(), key=lambda x: x.get("created_at", 0), reverse=True)[:limit]
    return {"jobs": items}


@app.get("/render/download/{job_id}", dependencies=[Depends(verify_token)])
def render_download(job_id: str, kind: str = Query(default="video", pattern="^(video|srt)$")) -> FileResponse:
    if not JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format.")
    target_name = "final_video.mp4" if kind == "video" else "captions.srt"
    file_path = (OUTPUT_ROOT / job_id / target_name).resolve()
    if not file_path.is_relative_to(OUTPUT_ROOT) or not file_path.exists():
        raise HTTPException(status_code=404, detail=f"{target_name} अभी उपलब्ध नहीं है।")
    media_type = "video/mp4" if kind == "video" else "application/x-subrip"
    return FileResponse(path=str(file_path), media_type=media_type, filename=f"myra_{job_id}_{target_name}")
