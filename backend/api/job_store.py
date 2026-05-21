"""
In-memory job store for tracking processing jobs.
In production, replace with Redis or a database.
"""
import threading
from typing import Dict, Any, Optional
from datetime import datetime

class JobStore:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_job(self, job_id: str, filename: str) -> Dict[str, Any]:
        job = {
            "job_id": job_id,
            "filename": filename,
            "status": "queued",
            "progress": 0,
            "stage": "Waiting to start...",
            "created_at": datetime.utcnow().isoformat(),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        return job

    def update_job(self, job_id: str, **kwargs):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def all_jobs(self):
        with self._lock:
            return list(self._jobs.values())

# Singleton
job_store = JobStore()
