"""Central configuration and fail-closed access-control policy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
TRACE_DIR = ROOT / "traces"
EVAL_DIR = ROOT / "evals"
COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
RRF_K = 60

ROLES = {"intern", "employee", "finance_manager", "hr_manager", "engineering_manager", "legal_manager", "executive"}
DEFAULT_ALLOWED_ROLES = ["executive"]

def allowed_roles_for(metadata: dict) -> list[str]:
    roles = metadata.get("allowed_roles")
    if not isinstance(roles, list) or not roles or any(role not in ROLES for role in roles):
        return DEFAULT_ALLOWED_ROLES.copy()
    return sorted(set(roles))
