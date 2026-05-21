from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import uuid
import os
import shutil
from pathlib import Path

from api.routes import router
from api.job_store import job_store

app = FastAPI(
    title="AI Lecture-to-Notes Engine",
    description="Converts lecture audio/video to structured notes using Whisper + BART",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure upload directory exists
Path("uploads").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

app.include_router(router, prefix="/api")

@app.get("/")
def root():
    return {"message": "Lecture-to-Notes Engine API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}
