from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_UPLOAD_ROOT = PROJECT_ROOT / "data" / "user_uploads"
USER_RESULT_ROOT = PROJECT_ROOT / "results" / "user_results"
SESSION_USER_ID_KEY = "user_id"
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_filename(name: object) -> str:
    """Return a filesystem-safe filename stem for Windows and Linux."""
    value = str(name or "").strip()
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip(" ._")

    if not value:
        value = "untitled"

    stem = value.split(".", 1)[0].upper()
    if stem in WINDOWS_RESERVED_NAMES:
        value = f"{value}_file"

    return value[:150]


def get_user_id() -> str:
    """Get or create the current Streamlit session user id."""
    import streamlit as st

    user_id = st.session_state.get(SESSION_USER_ID_KEY)
    if not user_id:
        user_id = str(uuid.uuid4())
        st.session_state[SESSION_USER_ID_KEY] = user_id
    return str(user_id)


def get_user_upload_dir(user_id: str) -> Path:
    """Create and return the isolated upload directory for a user."""
    upload_dir = USER_UPLOAD_ROOT / safe_filename(user_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def get_user_result_dir(user_id: str) -> Path:
    """Create and return the isolated result directory for a user."""
    result_dir = USER_RESULT_ROOT / safe_filename(user_id)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def create_job_dir(user_id: str, job_name: Optional[str] = None) -> Path:
    """Create a unique analysis job directory under the user's result root."""
    user_result_dir = get_user_result_dir(user_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_slug = safe_filename(job_name or "job")
    job_dir = user_result_dir / f"{timestamp}_{job_slug}"

    if job_dir.exists():
        job_dir = user_result_dir / f"{timestamp}_{job_slug}_{uuid.uuid4().hex[:8]}"

    job_dir.mkdir(parents=True, exist_ok=False)
    return job_dir
