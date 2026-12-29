import io, os, secrets, tempfile, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app.tts import SR, TTS, split_text

PASSWORD = os.getenv("APP_PASSWORD", "")
MAX_CHARS = int(os.getenv("MAX_CHARS", "2000"))
MAX_QUEUE, KEEP_SECONDS = 5, 3600
jobs: dict = {}
lock = threading.Lock()
pool = ThreadPoolExecutor(max_workers=1)  # one generation at a time
engine = None


@asynccontextmanager
async def lifespan(_):
    global engine
    engine = TTS()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


def auth(x_password: str = Header("")):
    if PASSWORD and not secrets.compare_digest(x_password.encode(), PASSWORD.encode()):
        raise HTTPException(401, "Wrong password.")


def run(job, chunks, sample):
    try:
        job["status"] = "working"
        voice = engine.default_voice
        if sample:
            with tempfile.NamedTemporaryFile(suffix=sample[0]) as f:
                f.write(sample[1])
                f.flush()
                voice = engine.encode_voice(f.name)
        parts = []
        for i, chunk in enumerate(chunks):
            parts += [engine.speak(chunk, voice), np.zeros(SR // 5, np.float32)]
            job["done"] = i + 1
        buf = io.BytesIO()
        sf.write(buf, np.concatenate(parts), SR, format="WAV", subtype="PCM_16")
        job.update(audio=buf.getvalue(), status="ready")
    except ValueError as e:
        job.update(status="error", error=str(e))
    except Exception as e:
        print("generation failed:", repr(e))
        job.update(status="error", error="Generation failed. Check the Koyeb logs.")


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/jobs", dependencies=[Depends(auth)])
def create(text: str = Form(...), voice: UploadFile | None = File(None)):
    text = text.strip()
    if not text or len(text) > MAX_CHARS:
        raise HTTPException(400, f"Enter 1 to {MAX_CHARS} characters.")
    sample = None
    if voice and voice.filename:
        data = voice.file.read(10_000_001)
        if len(data) > 10_000_000:
            raise HTTPException(413, "Voice sample must be under 10 MB.")
        sample = (os.path.splitext(voice.filename)[1].lower(), data)
    with lock:
        for key in [k for k, j in jobs.items()
                    if j["status"] in ("ready", "error")
                    and time.time() - j["time"] > KEEP_SECONDS]:
            del jobs[key]
        if sum(j["status"] in ("queued", "working") for j in jobs.values()) >= MAX_QUEUE:
            raise HTTPException(429, "The queue is full. Try again shortly.")
        chunks = split_text(text)
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "queued", "done": 0, "total": len(chunks),
                        "time": time.time()}
        # Keep memory bounded: only the 20 newest jobs survive
        for key in list(jobs)[:-20]:
            del jobs[key]
    pool.submit(run, jobs[job_id], chunks, sample)
    return {"id": job_id}


def find(job_id):
    if job_id not in jobs:
        raise HTTPException(404, "That job has expired. Generate it again.")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    return {k: v for k, v in find(job_id).items() if k not in ("audio", "time")}


@app.get("/api/jobs/{job_id}/audio")
def audio(job_id: str):
    job = find(job_id)
    if job["status"] != "ready":
        raise HTTPException(409, "Audio is not ready yet.")
    return Response(job["audio"], media_type="audio/wav")
