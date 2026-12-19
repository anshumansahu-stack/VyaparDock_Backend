"""Master Profile Vault — canonical sanitize + completion rules (Subphase 2B).

The vault is the user's persistent master-CV document (exactly one per
``user_id``). Its shape is bound 1:1 to the frontend ``create_resume`` JSON
schema:

  personalDetails  → the exact 13 scalar keys (``PERSONAL_DETAILS_KEYS``)
  education        → [{ vault_id, organisation, startDate, endDate, degree,
                        studyboard, cgpa, isCurrent, edudescription }]
  experiences      → [{ vault_id, jobtitle, startDate, jobstate, employer,
                        endDate, jobcity, jobdescription, isCurrent }]
  projects         → [{ vault_id, projecttitle, startDate, endDate,
                        projectdescription, skillstack, isCurrent }]
                     + Subphase 2C optional extensions (additive and fully
                       backward-compatible — legacy entries simply receive the
                       defaults): projectType ("technical" default |
                       "non_technical"), proofUrl (http(s) proof-of-work link)
                       and sourceNotes (raw README/notes text fed to the
                       /api/vault/projects/ingest Garud analysis).
  technicalSkills  → [{ vault_id, category, skillList }]
  responsibilities → [{ vault_id, position, startDate, organisation, endDate,
                        posdescription, isCurrent }]
  achievements     → [{ vault_id, achtitle, achdesc }]

Sanitization policy (deliberate split):
  • SKILL TAGS (``technicalSkills.skillList`` and ``projects.skillstack``) go
    through the EXISTING canonical pipeline in ``pipeline/step6_resumeGenerator.py``
    (``_sanitize_technical_skills`` / ``_sanitize_skillstack`` — fragment
    splitting, canonicalTags.json casing like mysql → MySQL, case-insensitive
    dedupe and the length caps). Byte-identical rules to the builder and the
    AI draft sanitizer — the canonical skill rules are never re-invented.
  • Dates / descriptions are stored AS ENTERED (stripped strings only). The
    builder's Garud default-date rule (empty start → today) is intentionally
    NOT applied here: a vault must never fabricate dates the user didn't type.
  • Every item carries a stable ``vault_id`` UUID — incoming values
    round-trip unchanged so the frontend can key lists across saves; unknown
    / malformed values are replaced with a fresh UUID.
  • Unknown keys are dropped (the personalDetails 13-key schema is strict).

Completion model (weighted, sums to 100) — FINAL v2 polish:
  personalDetails 25 (filled keys / 13) · education 15 · experiences 15 ·
  projects 10 · technicalSkills 20 · responsibilities 10 · achievements 5 —
  each array section scores its FULL weight as soon as it carries at least
  ONE VALID entry (any non-empty field; ghost/blank cards never count), so
  personalDetails 13/13 + 1+ valid entry in every array section reaches
  exactly 100%. The legacy ``min(entries, 3) / 3`` ramp made 100% unreachable
  for populated-but-compact vaults (the reported "stuck at 85%" symptom —
  e.g. 13/13 personal + 2-entry education/experiences + 2-entry POR/AOC
  scored 85 with every section visibly populated). Partial scaling: personal
  keys scale k/13; each array section contributes its weight only at >= 1
  valid entry. Ring bands unchanged: red < 40 · amber 40–79 · green >= 80.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import HTTPException

from auth_session import (
    PERSONAL_DETAILS_KEYS,
    extract_personal_details_from_google,
)
from database import get_database
from pipeline.step6_resumeGenerator import (
    # The existing canonical skill-tag pipeline — reused verbatim (private by
    # convention, but importing them is the ONLY way to guarantee byte-identical
    # casing/splitting rules with the builder + AI draft sanitizer).
    _sanitize_skillstack,
    _sanitize_technical_skills,
)

# Per-section item keys — the exact create_resume schema (step6
# RESUME_DRAFT_JSON_SCHEMA). vault_id is appended to every item.
_SECTION_ITEM_KEYS: Dict[str, tuple[str, ...]] = {
    "education": (
        "organisation", "startDate", "endDate", "degree",
        "studyboard", "cgpa", "isCurrent", "edudescription",
    ),
    "experiences": (
        "jobtitle", "startDate", "jobstate", "employer",
        "endDate", "jobcity", "jobdescription", "isCurrent",
    ),
    "projects": (
        "projecttitle", "startDate", "endDate",
        "projectdescription", "skillstack", "isCurrent",
    ),
    "responsibilities": (
        "position", "startDate", "organisation", "endDate",
        "posdescription", "isCurrent",
    ),
    "achievements": ("achtitle", "achdesc"),
}

# Completion weighting (sums to 100) + array scoring rule.
COMPLETION_WEIGHTS: Dict[str, int] = {
    "personalDetails": 25,
    "education": 15,
    "experiences": 15,
    "projects": 10,
    "technicalSkills": 20,
    "responsibilities": 10,
    "achievements": 5,
}
PERSONAL_FIELD_COUNT = len(PERSONAL_DETAILS_KEYS)
# A section reaches its full weight with ONE valid entry (any non-empty field)
# — the legacy 3-entry ramp capped populated vaults below 100% (the reported
# "stuck at 85%" symptom). Ghost entries (all fields blank) never count.
SECTION_FULL_MARK_ENTRIES = 1

# Subphase 2C — optional project-entry extensions (clamps for the two text
# fields; projectType is coerced to the "technical"/"non_technical" pair).
PROJECT_TYPE_VALUES = ("technical", "non_technical")
PROOF_URL_MAX_LEN = 300
SOURCE_NOTES_MAX_LEN = 8000


def _clean_text(value: Any, max_len: int = 1000) -> str:
    """Coerce any value to a stripped string (never None, length-clamped)."""
    if value is None:
        return ""
    return str(value).strip()[:max_len]


def _clean_bool(value: Any) -> bool:
    """Coerce any value to a boolean (tolerant of 'true'/'1'/'yes' strings)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "present"}
    return bool(value)


def _ensure_vault_id(item: Dict[str, Any]) -> str:
    """Keep a valid incoming vault_id UUID; mint a fresh one otherwise."""
    existing = str(item.get("vault_id") or "").strip()
    if existing:
        try:
            uuid.UUID(existing)
            return existing
        except (ValueError, TypeError):
            pass
    return str(uuid.uuid4())


def _apply_project_extensions(projects: List[Dict[str, Any]], raw_projects: Any) -> None:
    """Subphase 2C — merge the optional project extensions in place.

    ``clean_items("projects")`` never drops entries, so the 1:1 zip with the
    raw list is guaranteed to align. ``projectType`` is coerced to
    "technical"/"non_technical" (anything unrecognized defaults to
    "technical"); ``proofUrl``/``sourceNotes`` are trimmed strings. Legacy
    entries without the fields simply receive the defaults — the stored shape
    stays 100% backward-compatible with existing create_resume consumers
    (the step6 draft schema is untouched).
    """
    if not isinstance(raw_projects, list):
        for item in projects:
            item.setdefault("projectType", "technical")
            item.setdefault("proofUrl", "")
            item.setdefault("sourceNotes", "")
        return
    for item, source in zip(projects, raw_projects):
        source = source if isinstance(source, dict) else {}
        raw_type = str(source.get("projectType") or "").strip().lower()
        item["projectType"] = "non_technical" if raw_type == "non_technical" else "technical"
        item["proofUrl"] = _clean_text(source.get("proofUrl", ""), PROOF_URL_MAX_LEN)
        item["sourceNotes"] = _clean_text(source.get("sourceNotes", ""), SOURCE_NOTES_MAX_LEN)


def sanitize_vault_payload(raw: Any) -> Dict[str, Any]:
    """Normalize an inbound vault payload to the canonical master_vault shape.

    Runs EVERY write path (first-login init + PUT /api/vault): strict
    personalDetails schema, per-section item keys, canonical skill-tag
    sanitization, stable vault_ids and zero None values.
    """
    if not isinstance(raw, dict):
        raw = {}

    personal_raw = raw.get("personalDetails")
    personal_raw = personal_raw if isinstance(personal_raw, dict) else {}
    personal_details = {
        key: _clean_text(personal_raw.get(key, "")) for key in PERSONAL_DETAILS_KEYS
    }

    def clean_items(section: str) -> List[Dict[str, Any]]:
        items = raw.get(section)
        if not isinstance(items, list):
            return []
        keys = _SECTION_ITEM_KEYS[section]
        out: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            cleaned: Dict[str, Any] = {}
            for key in keys:
                if key == "isCurrent":
                    cleaned[key] = _clean_bool(item.get(key))
                elif key == "skillstack":
                    # Canonical skillstack pipeline (5-tag cap, ≤25-char tags,
                    # fragment splitting, canonicalTags.json casing, dedupe).
                    warnings: List[str] = []
                    cleaned[key] = _sanitize_skillstack(item.get(key), warnings)
                else:
                    cleaned[key] = _clean_text(item.get(key))
            cleaned["vault_id"] = _ensure_vault_id(item)
            out.append(cleaned)
        return out

    # technicalSkills runs through the EXACT canonical sanitizer — one item at
    # a time so the batch function's empty-skillList drop can never misalign
    # vault_id assignment.
    technical_skills: List[Dict[str, Any]] = []
    skills_raw = raw.get("technicalSkills")
    if isinstance(skills_raw, list):
        for item in skills_raw:
            if not isinstance(item, dict):
                continue
            warnings = []
            for entry in _sanitize_technical_skills([item], warnings):
                entry["vault_id"] = _ensure_vault_id(item)
                technical_skills.append(entry)

    projects = clean_items("projects")
    _apply_project_extensions(projects, raw.get("projects"))
    return {
        "personalDetails": personal_details,
        "education": clean_items("education"),
        "experiences": clean_items("experiences"),
        "projects": projects,
        "technicalSkills": technical_skills,
        "responsibilities": clean_items("responsibilities"),
        "achievements": clean_items("achievements"),
    }


def _entry_has_content(entry: Any) -> bool:
    """True when a vault entry carries at least one non-empty field.

    Ghost entries (a freshly added but untouched card — all fields blank)
    never count toward completion. ``vault_id`` is excluded (every sanitized
    entry carries one by construction) and ``isCurrent`` is excluded (an
    unchecked/checked box is a flag, not a fact — an entry whose ONLY content
    is the current checkbox stays a ghost).
    """
    if not isinstance(entry, dict):
        return False
    for key, value in entry.items():
        if key in ("vault_id", "isCurrent"):
            continue
        if isinstance(value, str):
            if value.strip():
                return True
        elif value is None:
            continue
        elif isinstance(value, bool):
            if value:
                return True
        elif isinstance(value, (list, tuple, dict)):
            if len(value) > 0:
                return True
        else:
            return True
    return False


def compute_completion(vault: Any) -> int:
    """Weighted 0-100 vault completion percentage (see module docstring).

    personalDetails scales k/13; every array section contributes its FULL
    weight at >= 1 valid entry — so a 13/13-personal vault with one valid
    entry per section scores exactly 100%.
    """
    if not isinstance(vault, dict):
        vault = {}
    personal = vault.get("personalDetails")
    personal = personal if isinstance(personal, dict) else {}
    filled = sum(
        1 for key in PERSONAL_DETAILS_KEYS if str(personal.get(key) or "").strip()
    )
    total = COMPLETION_WEIGHTS["personalDetails"] * (filled / PERSONAL_FIELD_COUNT)
    for section, weight in COMPLETION_WEIGHTS.items():
        if section == "personalDetails":
            continue
        entries = vault.get(section)
        valid_count = (
            sum(1 for entry in entries if _entry_has_content(entry))
            if isinstance(entries, list)
            else 0
        )
        total += weight * (1.0 if valid_count >= SECTION_FULL_MARK_ENTRIES else 0.0)
    return int(round(total))


def completion_band(percentage: int) -> str:
    """Naukri-style ring band: red < 40 · amber 40–79 · green >= 80."""
    if percentage >= 80:
        return "green"
    if percentage >= 40:
        return "amber"
    return "red"


def build_first_login_vault(google_payload: Dict[str, Any]) -> Dict[str, Any]:
    """First-login master_vault baseline: personalDetails auto-extracted from
    the verified Google payload, every other section empty."""
    return sanitize_vault_payload(
        {"personalDetails": extract_personal_details_from_google(google_payload)}
    )


def _require_database():
    database = get_database()
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not configured (MONGODB_URI missing).",
        )
    return database


async def fetch_vault_document(user_id: str) -> Dict[str, Any] | None:
    """Return the stored master_vault document for a user (or None)."""
    database = _require_database()
    return await database.master_vault.find_one({"user_id": user_id}, {"_id": 0})


async def save_vault_document(user_id: str, vault: Dict[str, Any]) -> Dict[str, Any]:
    """Full-document replace (upsert) + refreshed timestamps; returns stored doc."""
    database = _require_database()
    document = {
        **vault,
        "user_id": user_id,
        "updated_at": datetime.now(timezone.utc),
    }
    await database.master_vault.replace_one({"user_id": user_id}, document, upsert=True)
    stored = await database.master_vault.find_one({"user_id": user_id}, {"_id": 0})
    return stored or document