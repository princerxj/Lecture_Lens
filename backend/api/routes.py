from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
import uuid
import os
import shutil
from pathlib import Path

from api.job_store import job_store
from workers.pipeline import run_pipeline

router = APIRouter()

ALLOWED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".webm", ".mkv", ".avi", ".flac"}
MAX_FILE_SIZE_MB = 500


@router.post("/upload")
async def upload_lecture(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload a lecture file and start processing."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    job_id = str(uuid.uuid4())
    upload_path = Path("uploads") / f"{job_id}{ext}"

    # Save uploaded file
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Check file size
    size_mb = os.path.getsize(upload_path) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        os.remove(upload_path)
        raise HTTPException(status_code=400, detail=f"File too large. Max size: {MAX_FILE_SIZE_MB}MB")

    # Create job record
    job_store.create_job(job_id, file.filename)

    # Start background pipeline
    background_tasks.add_task(run_pipeline, job_id, str(upload_path))

    return {
        "job_id": job_id,
        "message": "Upload successful. Processing started.",
        "filename": file.filename,
    }


@router.get("/status/{job_id}")
def get_status(job_id: str):
    """Poll job status and progress."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/result/{job_id}")
def get_result(job_id: str):
    """Get final structured notes for a completed job."""
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job not completed. Current status: {job['status']}")
    return job["result"]


@router.get("/jobs")
def list_jobs():
    """List all jobs."""
    return job_store.all_jobs()
