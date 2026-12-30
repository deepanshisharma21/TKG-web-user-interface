"""Web app: a page where you upload a recording and ask questions in plain English.

Run:  uvicorn src.tkg.api:app --reload      then open http://localhost:8000

    GET    /                 the page
    GET    /health           is the database up, is an AI model configured
    POST   /ask              {"question": "...", "upload_id": "optional"}
    POST   /upload           send a file; returns a job id (audio can take a few minutes)
    GET    /upload/{job_id}  progress of that upload
    DELETE /upload/{id}      delete an upload's private graph
"""
import os
import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .ask import answer_question
from .db import db_up, default_graph_name, graph_exists
from .ingest import SUPPORTED, delete_upload, graph_name_for, ingest_file, upload_exists
from .tracing import flush

PAGE = Path(__file__).parent / "static" / "index.html"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "300"))

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_one_at_a_time = threading.Lock()                           # speech models: one recording at a time


@asynccontextmanager
async def lifespan(_app: FastAPI):
    def warm():                                             # load the search model in the background
        try:
            from .embeddings import warm_up
            warm_up()
        except Exception:                                   # noqa: BLE001
            pass
    threading.Thread(target=warm, daemon=True).start()
    yield


app = FastAPI(title="Temporal Knowledge Graph", lifespan=lifespan)


class AskBody(BaseModel):
    question: str
    upload_id: str | None = None          # None = the shared sample meetings

@app.get("/transcript")
def transcript(upload_id: str | None = None):
    if not db_up():
        raise HTTPException(503, "The database is not running. Start it with: docker start falkordb-new")
    if upload_id:
        if not upload_exists(upload_id):
            raise HTTPException(404, "That recording is no longer available.")
        name = graph_name_for(upload_id)
    else:
        name = default_graph_name()
    if not graph_exists(name):
        raise HTTPException(404, "No meetings are loaded yet.")

    from falkordb import FalkorDB
    client = FalkorDB(host=os.getenv("FALKORDB_HOST", "localhost"),
                      port=int(os.getenv("FALKORDB_PORT", "6379")))
    rows = client.select_graph(name).ro_query(
        "MATCH (m:Meeting)-[:HAS_UTTERANCE]->(u:Utterance) "
        "RETURN m.meeting_id, m.date, u.speaker_label, u.text "
        "ORDER BY m.date, m.meeting_id, u.idx"
    ).result_set
    return [{"meeting": r[0], "date": r[1], "speaker": r[2], "text": r[3]} for r in rows]


@app.get("/health")
def health():
    up = db_up()
    return {"falkordb": up,
            "samples_loaded": bool(up and graph_exists(default_graph_name())),
            "llm_configured": bool(os.getenv("OPENROUTER_API_KEY")),
            "supported_files": SUPPORTED, "max_upload_mb": MAX_UPLOAD_MB}


@app.post("/ask")
def ask(body: AskBody):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Type a question first.")
    if not db_up():
        raise HTTPException(503, "The database is not running. Start it with: docker compose up -d")
    graph = None
    if body.upload_id:
        if not upload_exists(body.upload_id):
            raise HTTPException(404, "That recording is no longer available. Upload it again.")
        graph = graph_name_for(body.upload_id)
    elif not graph_exists(default_graph_name()):
        raise HTTPException(404, "No meetings are loaded yet. Run: python -m src.tkg.build")
    try:
        return answer_question(question, graph=graph)
    except Exception as error:                              # noqa: BLE001
        raise HTTPException(502, f"Could not answer: {error}")
    finally:
        flush()


def _set(job_id: str, **fields):
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _run_job(job_id: str, path: str, filename: str, department: str):
    try:
        with _one_at_a_time:
            _set(job_id, status="processing", message="Reading the file...")
            result = ingest_file(path, filename, department,
                                 progress=lambda m: _set(job_id, message=m))
        _set(job_id, status="done", message="Ready", result=result)
    except (ValueError, RuntimeError) as error:
        _set(job_id, status="error", message=str(error))
    except Exception as error:                              # noqa: BLE001
        _set(job_id, status="error", message=f"Something went wrong: {error}")
    finally:
        Path(path).unlink(missing_ok=True)
        flush()


@app.post("/upload")
def upload(file: UploadFile = File(...), department: str = Form("Uploads")):
    filename = file.filename or "recording"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(400, f"'{suffix or filename}' is not supported. Use: {', '.join(SUPPORTED)}")
    if not db_up():
        raise HTTPException(503, "The database is not running. Start it with: docker compose up -d")

    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while chunk := file.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
            tmp.write(chunk)

    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "message": "Waiting to start...", "filename": filename}
    threading.Thread(target=_run_job, args=(job_id, tmp.name, filename, department.strip() or "Uploads"),
                     daemon=True).start()
    return {"job_id": job_id}


@app.get("/upload/{job_id}")
def upload_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown upload.")
    return job


@app.delete("/upload/{upload_id}")
def remove(upload_id: str):
    try:
        delete_upload(upload_id)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"deleted": upload_id}


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE.read_text(encoding="utf-8")
