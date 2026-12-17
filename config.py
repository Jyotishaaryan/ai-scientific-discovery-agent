"""Central configuration: paths, fixed research decisions and environment settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

RESEARCH_QUESTION = "Can image enhancement improve crop disease classification using a lightweight CNN?"

PAPERS_DIR = ROOT / "data" / "papers"
DATASET_DIR = ROOT / "data" / "dataset"
RESULTS_DIR = ROOT / "results"
INDEX_DIR = PAPERS_DIR / "index"

PAPERS_JSON = PAPERS_DIR / "papers.json"
ANALYSIS_JSON = RESULTS_DIR / "paper_analysis.json"
GAP_JSON = RESULTS_DIR / "research_gap.json"
HYPOTHESIS_JSON = RESULTS_DIR / "hypothesis.json"
PLAN_JSON = RESULTS_DIR / "experiment_plan.json"
APPROVAL_JSON = RESULTS_DIR / "approval.json"
RESULTS_JSON = RESULTS_DIR / "experiment_results.json"
RESULTS_CSV = RESULTS_DIR / "experiment_results.csv"
INTERPRETATION_JSON = RESULTS_DIR / "result_interpretation.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


def groq_model() -> str:
    return os.getenv("GROQ_MODEL", "").strip()


def ensure_dirs() -> None:
    for d in (PAPERS_DIR, DATASET_DIR, RESULTS_DIR, INDEX_DIR):
        d.mkdir(parents=True, exist_ok=True)
