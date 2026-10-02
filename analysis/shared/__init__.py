"""Shared analysis utilities for the Bayesian Role Specialization experiment."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = REPO_ROOT / "data"
EXPORTS_DIR = DATA_ROOT / "exports"
HUMAN_ENVS_DIR = DATA_ROOT / "environments"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
