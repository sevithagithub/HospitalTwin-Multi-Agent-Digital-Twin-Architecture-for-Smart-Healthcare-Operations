"""Standalone entry point to (re)train models from the original datasets.

Equivalent to `python ml/pipeline.py`, kept as a separate script so it can be
called from CI or a notebook without importing the FastAPI app.
"""
from ml.pipeline import main as run_pipeline

if __name__ == "__main__":
    run_pipeline()
