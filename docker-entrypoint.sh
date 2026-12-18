#!/bin/sh
# Idempotent startup: load hospital data into SQLite, incrementally index the medical KB
# into Chroma (first run downloads BGE-M3 into /models), then start the FastAPI server.
set -e

mkdir -p /app/data /app/logs /models
python scripts/build_db.py
python scripts/ingest_kb.py

exec uvicorn app.main:app --host 0.0.0.0 --port 8000
