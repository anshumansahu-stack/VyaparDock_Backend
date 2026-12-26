"""Master Profile Vault — canonical sanitize + completion rules (Subphase 2B).

The vault is the user's persistent master-CV document (exactly one per
``user_id``). Its shape is bound 1:1 to the frontend ``create_resume`` JSON
schema:

  personalDetails  → the exact 14 scalar keys (``PERSONAL_DETAILS_KEYS`` —
                     Phase 1 added the OPTIONAL ``organisationalEmail``)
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
                     Phase 1 — startDate/endDate are stored in STRICT ISO
                       YYYY-MM-DD form (legacy strings like "2024-09" /
                       "Sep 2024" / "2023" normalize via the step6
                       _normalize_date rules; an empty end date of a current
                       entry becomes "Present"; invalid NON-EMPTY values blank
                       out for manual correction).
  technicalSkills  → [{ vault_id, category, skillList }]
  responsibilities → [{ vault_id, position, startDate, organisation, endDate,
                        posdescription, isCurrent }]
                     Phase 1 — same strict ISO startDate/endDate storage rule
                       as projects, PLUS the mandatory-date contract enforced
                       by ``validate_responsibility_dates`` (PUT /api/vault
                       answers HTTP 422 when a content-carrying POR entry has
                       a blank / malformed startDate, or a blank / malformed
                       endDate while it is NOT current and NOT "Present").
  achievements     → [{ vault_id, achtitle, achdesc }]

Sanitization policy (deliberate split):
  • SKILL TAGS (``technicalSkills.skillList`` and ``projects.skillstack``) go
    through the EXISTING canonical pipeline in ``pipeline/step6_resumeGenerator.py``
    (``_sanitize_technical_skills`` / ``_sanitize_skillstack`` — fragment
    splitting, canonicalTags.json casing like mysql → MySQL, case-insensitive
    dedupe and the length caps). Byte-identical rules to the builder and the
    AI draft sanitizer — the canonical skill rules are never re-invented.
  • Dates / descriptions are stored AS ENTERED (stripped strings only) — with
    ONE Phase 1 exception: the Projects + Positions of Responsibility
    ``startDate``/``endDate`` values are normalized to strict ISO YYYY-MM-DD
    (the step6 ``_normalize_date`` rules — never the Garud default-date rule:
    a vault must never fabricate dates the user didn't type; an empty end date
    of a CURRENT entry becomes "Present", an invalid NON-EMPTY value blanks out
    for manual correction).
  • Every item carries a stable ``vault_id`` UUID — incoming values
    round-trip unchanged so the frontend can key lists across saves; unknown
    / malformed values are replaced with a fresh UUID.
  • Unknown keys are dropped (the personalDetails 13-key schema is strict).

Completion model (weighted, sums to 100) — FINAL v2 polish:
  personalDetails 25 (filled keys / 14) · education 15 · experiences 15 ·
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

FINAL v2 — 10-slot artifact buckets (additive, orthogonal to the contract):
  savedJDs           → [{ id, title, company, text, updatedAt }]  (max 10)
  savedResumes       → [{ id, label, template, resumeData, updatedAt }]  (max 10)
  savedCoverLetters  → [{ id, title, company, role, content, updatedAt }]  (max 10)
Each bucket is newest-first with a deterministic [:10] FIFO cap; identical JD
text bumps the existing entry (stable id) to the top. The buckets NEVER touch
the 7-section completion math, sanitize_vault_payload's output contract or
any create_resume consumer — PUT /api/vault (profile saves) PRESERVES the
stored buckets via read-modify-write, and GET /api/vault serves all ten keys.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Set, Tuple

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
    # Phase 1 — the SAME date normalizer the AI draft sanitizer uses, reused
    # verbatim so vault-stored Projects/POR dates are byte-identical to the
    # builder drafts ("2024-09" → "2024-09-01", "Sep 2024" → "2024-09-01",
    # "2023" → "2023-01-01", invalid → "", empty+current end → "Present").
    _normalize_date,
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

# Phase 1 — strict ISO date STORAGE sections: every startDate/endDate value in
# these sections is normalized to YYYY-MM-DD (or "Present") on every sanitize
# pass, so the HTML5 <input type="date"> form inputs and PagePreview never
# desync on legacy strings ("2024-09", "Sep 2024", "2023", ...).
ISO_NORMALIZED_DATE_SECTIONS: Tuple[str, ...] = ("projects", "responsibilities")

# Strict ISO calendar-date pattern (YYYY-MM-DD) used by the POR validator.
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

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
        normalize_dates = section in ISO_NORMALIZED_DATE_SECTIONS
        out: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            # Parsed FIRST so the endDate normalization can honour the
            # isCurrent ↔ "Present" invariant in the same pass.
            is_current = _clean_bool(item.get("isCurrent"))
            cleaned: Dict[str, Any] = {}
            for key in keys:
                if key == "isCurrent":
                    cleaned[key] = is_current
                elif key == "skillstack":
                    # Canonical skillstack pipeline (5-tag cap, ≤25-char tags,
                    # fragment splitting, canonicalTags.json casing, dedupe).
                    warnings: List[str] = []
                    cleaned[key] = _sanitize_skillstack(item.get(key), warnings)
                elif normalize_dates and key in ("startDate", "endDate"):
                    # Phase 1 — strict ISO storage for Projects + POR dates.
                    # NEVER the Garud default-date rule: a vault must not
                    # fabricate dates (empty stays "" / "Present"-for-current;
                    # invalid NON-EMPTY values blank out for manual correction).
                    cleaned[key] = _normalize_date(
                        item.get(key), is_current if key == "endDate" else False
                    )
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


def validate_responsibility_dates(vault: Any) -> List[str]:
    """Phase 1 — strict Positions of Responsibility date contract.

    Runs on a CLEANED vault (``sanitize_vault_payload`` output — Projects/POR
    dates are already ISO-normalized by then). Every CONTENT-CARRYING
    responsibilities entry must carry:

      • a non-empty ``startDate`` in strict ``YYYY-MM-DD`` format;
      • a non-empty ``endDate`` in strict ``YYYY-MM-DD`` format (or the
        literal ``"Present"``) UNLESS the entry is marked ``isCurrent``.

    Ghost entries (a freshly added but untouched card — no content beyond
    ``vault_id``/``isCurrent``) NEVER block a save, mirroring the completion
    model's ghost rule. Returns a list of human-readable, field-path-prefixed
    error strings (empty list = valid); ``PUT /api/vault`` maps a non-empty
    list to HTTP 422.
    """
    errors: List[str] = []
    entries = vault.get("responsibilities") if isinstance(vault, dict) else None
    if not isinstance(entries, list):
        return errors
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not _entry_has_content(entry):
            continue
        label = str(entry.get("position") or "").strip() or f"entry #{index + 1}"
        start = str(entry.get("startDate") or "").strip()
        end = str(entry.get("endDate") or "").strip()
        is_current = _clean_bool(entry.get("isCurrent"))
        if not start:
            errors.append(
                f"responsibilities[{index}] ({label}): startDate is mandatory"
            )
        elif not _ISO_DATE_RE.match(start):
            errors.append(
                f"responsibilities[{index}] ({label}): startDate must be strict YYYY-MM-DD"
            )
        if not is_current and end != "Present":
            if not end:
                errors.append(
                    f"responsibilities[{index}] ({label}): endDate is mandatory "
                    "(or tick 'Current')"
                )
            elif not _ISO_DATE_RE.match(end):
                errors.append(
                    f"responsibilities[{index}] ({label}): endDate must be strict "
                    'YYYY-MM-DD or "Present"'
                )
    return errors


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
    the verified Google payload, every other section empty (+ the three EMPTY
    artifact buckets so the stored document shape is complete from day one)."""
    vault = sanitize_vault_payload(
        {"personalDetails": extract_personal_details_from_google(google_payload)}
    )
    vault.update(sanitize_artifact_buckets({}))
    return vault


# ---------------------------------------------------------------------------
# Phase 3 — parameterized Master Vault artifact storage limits
# (savedResumes / savedJDs / savedCoverLetters / savedJobs)
# ---------------------------------------------------------------------------
# Additive and fully orthogonal to the 7-section User Info contract: the
# completion math, sanitize_vault_payload's output and every create_resume
# consumer are untouched. The old hardcoded 10-slot cap is now a PER-USER
# ``maxStorageLimit``: the vault document may carry ``maxStorageLimit`` (set
# out-of-band for future premium tiers; the strict PUT /api/vault contract
# never accepts it from the client — put_vault PRESERVES the stored value).
# Resolution clamps into [1, MAX_VAULT_STORAGE]; missing/malformed values fall
# back to the 10-slot DEFAULT_STORAGE_LIMIT. Every bucket honours the resolved
# per-user limit; identical JD text still bumps the existing entry (stable id).

DEFAULT_STORAGE_LIMIT = 10
# Hard system ceiling — no user (premium or otherwise) can exceed it.
MAX_VAULT_STORAGE = 20
# Backward-compatible alias of the default (legacy imports/tests).
ARTIFACT_MAX_ITEMS = DEFAULT_STORAGE_LIMIT
# The four artifact buckets (sanitization order = bucket list order).
STORAGE_BUCKET_KEYS: Tuple[str, ...] = (
    "savedResumes",
    "savedJDs",
    "savedCoverLetters",
    "savedJobs",
)
JD_TEXT_MAX_LEN = 20000
COVER_LETTER_CONTENT_MAX_LEN = 20000
JD_TITLE_MAX_LEN = 200
JD_COMPANY_MAX_LEN = 120
JOB_FIELD_MAX_LEN = 300
# Phase 5 — savedJobs contract clamps: the provider-native jobId (adzuna /
# jooble listing ids are NOT UUIDs — kept verbatim, clamped), the per-skill
# text clamp and the matched/missing skill-list cap.
JOB_ID_MAX_LEN = 80
JOB_SKILL_MAX_LEN = 80
JOB_SKILL_LIST_MAX = 50
# The four application stages (PATCH /api/vault/jobs/{jobId}/status validates
# against exactly this tuple; "Rejected / Closed" carries the spaced slash).
JOB_STATUSES: Tuple[str, ...] = (
    "Saved",
    "Applied",
    "Interviewing",
    "Rejected / Closed",
)
RESUME_LABEL_MAX_LEN = 120
ARTIFACT_TIMESTAMP_MAX_LEN = 40


def resolve_storage_limit(source: Any) -> int:
    """Resolve a user's per-bucket artifact slot cap.

    Reads ``maxStorageLimit`` from a vault document (or any dict carrying the
    key); missing / non-integer / non-positive values fall back to
    :data:`DEFAULT_STORAGE_LIMIT` and everything is clamped into
    ``[1, MAX_VAULT_STORAGE]`` — the hard premium-tier ceiling.
    """
    raw = source.get("maxStorageLimit") if isinstance(source, dict) else None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_STORAGE_LIMIT
    return max(1, min(value, MAX_VAULT_STORAGE))


def _storage_cap(limit: Any) -> int:
    """Resolve an explicit cap argument for bucket writes (None → default 10)."""
    if limit is None:
        return DEFAULT_STORAGE_LIMIT
    return resolve_storage_limit({"maxStorageLimit": limit})
# Purification — the atomic resume unit's profileImage is a base64 data URL
# (the header photo/logo), so it gets a generous clamp instead of the text
# field sizes above.
PROFILE_IMAGE_MAX_LEN = 1_500_000
RESUME_SECTION_KEY_MAX_LEN = 40

# Role/company separators scanned on a JD's first line (in order) when the
# title/company are omitted — deterministic, never invents anything.
_JD_COMPANY_SEPARATORS = (" | ", " — ", " – ", " - ", " at ", " @ ")
_JD_WHITESPACE_RE = re.compile(r"\s+")


def _artifact_timestamp() -> str:
    """ISO-8601 UTC timestamp for an artifact save/bump (clamped to 40 chars)."""
    return datetime.now(timezone.utc).isoformat()[:ARTIFACT_TIMESTAMP_MAX_LEN]


def _clean_artifact_id(value: Any) -> str:
    """Keep a valid incoming artifact UUID; mint a fresh one otherwise."""
    existing = str(value or "").strip()
    if existing:
        try:
            uuid.UUID(existing)
            return existing
        except (ValueError, TypeError):
            pass
    return str(uuid.uuid4())


def _clean_section_order(value: Any) -> List[str]:
    """Clamp + dedupe a sectionOrder list (canonical create_resume keys)."""
    cleaned: List[str] = []
    if isinstance(value, list):
        for entry in value:
            text = _clean_text(entry, RESUME_SECTION_KEY_MAX_LEN)
            if text and text not in cleaned:
                cleaned.append(text)
    return cleaned


def normalize_saved_resume_item(item: Any) -> Dict[str, Any]:
    """Canonical STORAGE shape for one savedResumes atomic resume unit.

    Purification — accepts BOTH stored shapes and returns the strict unit
    contract ``{id, title, createdAt, updatedAt, data, template,
    profileImage, sectionOrder}`` (no duplicated payload keys):
      • unit item   → ``data`` is the payload, ``title`` the filename;
      • legacy item → ``resumeData``/``label`` map onto ``data``/``title``
        and ``createdAt`` falls back to ``updatedAt`` (legacy items carry no
        creation timestamp).
    ``profileImage`` falls back to the payload's root ``imageUrl`` when the
    unit stored none, so every consumer sees the header image either way.
    """
    if not isinstance(item, dict):
        item = {}
    data = item.get("data")
    if not isinstance(data, dict):
        data = item.get("resumeData")
        data = data if isinstance(data, dict) else {}
    title = _clean_text(item.get("title") or item.get("label"), RESUME_LABEL_MAX_LEN)
    created = _clean_text(item.get("createdAt"), ARTIFACT_TIMESTAMP_MAX_LEN)
    updated = _clean_text(item.get("updatedAt"), ARTIFACT_TIMESTAMP_MAX_LEN) or created
    if not created:
        created = updated
    profile_image = item.get("profileImage")
    if not isinstance(profile_image, str):
        profile_image = ""
    if not profile_image:
        root_image = data.get("imageUrl")
        profile_image = root_image if isinstance(root_image, str) else ""
    return {
        "id": _clean_artifact_id(item.get("id")),
        "title": title,
        "createdAt": created,
        "updatedAt": updated,
        "data": data,
        "template": _clean_text(item.get("template"), 40) or "classic",
        "profileImage": _clean_text(profile_image, PROFILE_IMAGE_MAX_LEN),
        "sectionOrder": _clean_section_order(item.get("sectionOrder")),
    }


def _clean_job_skill_list(value: Any) -> List[str]:
    """Phase 5 — clean a matched/missing skill list (clamped, deduped, capped)."""
    if not isinstance(value, list):
        return []
    cleaned: List[str] = []
    for entry in value:
        text = _clean_text(entry, JOB_SKILL_MAX_LEN)
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= JOB_SKILL_LIST_MAX:
            break
    return cleaned


def normalize_saved_job_item(item: Any) -> Dict[str, Any]:
    """Canonical Phase 5 STORAGE shape for one savedJobs listing.

    Accepts the Phase 5 contract AND the legacy Phase 3 shape (``id`` /
    ``url`` / ``updatedAt``) and migrates it: ``jobId`` keeps a provider-native
    listing id VERBATIM (adzuna/jooble ids are not UUIDs — clamped only),
    minting a fresh UUID solely when the item carries no identity;
    ``applyUrl`` ← ``url``; ``savedAt`` ← ``updatedAt``. ``status`` validates
    against :data:`JOB_STATUSES` (unknown → "Saved"); ``matchScore`` clamps
    into [0, 100]; ``appliedAt`` survives as the historical first-Applied
    stamp ('' when never applied).
    """
    if not isinstance(item, dict):
        item = {}
    job_id = _clean_text(item.get("jobId") or item.get("id"), JOB_ID_MAX_LEN)
    if not job_id:
        job_id = str(uuid.uuid4())
    status = _clean_text(item.get("status"), 40)
    if status not in JOB_STATUSES:
        status = "Saved"
    try:
        match_score = int(item.get("matchScore"))
    except (TypeError, ValueError):
        match_score = 0
    match_score = max(0, min(100, match_score))
    saved_at = _clean_text(item.get("savedAt") or item.get("updatedAt"), ARTIFACT_TIMESTAMP_MAX_LEN)
    if not saved_at:
        saved_at = _artifact_timestamp()
    return {
        "jobId": job_id,
        "title": _clean_text(item.get("title"), JD_TITLE_MAX_LEN),
        "company": _clean_text(item.get("company"), JD_COMPANY_MAX_LEN),
        "location": _clean_text(item.get("location"), JD_COMPANY_MAX_LEN),
        "salary": _clean_text(item.get("salary"), JOB_FIELD_MAX_LEN),
        "source": _clean_text(item.get("source"), 60),
        "applyUrl": _clean_text(item.get("applyUrl") or item.get("url"), 600),
        "matchScore": match_score,
        "matchedSkills": _clean_job_skill_list(item.get("matchedSkills")),
        "missingSkills": _clean_job_skill_list(item.get("missingSkills")),
        "status": status,
        "savedAt": saved_at,
        "appliedAt": _clean_text(item.get("appliedAt"), ARTIFACT_TIMESTAMP_MAX_LEN),
        # Phase 5 final polish — the resume-version provenance record
        # (appliedResumeId / appliedResumeTitle): stored as-is when present,
        # blank-migrated to "" for items saved before the provenance contract.
        "appliedResumeId": _clean_text(item.get("appliedResumeId"), RESUME_LABEL_MAX_LEN),
        "appliedResumeTitle": _clean_text(item.get("appliedResumeTitle"), RESUME_LABEL_MAX_LEN),
        "text": _clean_text(item.get("text"), JD_TEXT_MAX_LEN),
    }


def sanitize_artifact_buckets(
    raw: Any, *, aliases: bool = True, limit: Any = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Normalize the four artifact buckets — per-user ``[:limit]`` FIFO cap.

    Phase 3 — ``limit`` is the resolved per-user ``maxStorageLimit``
    (:func:`resolve_storage_limit`); omitted → :data:`DEFAULT_STORAGE_LIMIT`
    (10). Hard ceiling :data:`MAX_VAULT_STORAGE` (20) via resolution.

    Every bucket is newest-first; non-dict items are dropped; ids are
    validated/minted; text fields are clamped; ``resumeData``/``data`` must
    be dicts; unknown keys inside items are dropped (strict shapes).

    Purification — ``savedResumes`` items normalize to the atomic resume-unit
    contract. ``aliases=True`` (API reads — GET /api/vault, route handlers)
    serves the unit + legacy ``label``/``resumeData`` mirrors; ``aliases=
    False`` (STORAGE writes via ``write_artifact_buckets``) persists the
    strict shape only — legacy items keep their legacy key set (so
    ``upsert_saved_resume``'s label/id matching stays exact) and atomic
    units keep the unit key set — no duplicated payload keys in the document.
    """
    if not isinstance(raw, dict):
        raw = {}
    cap = resolve_storage_limit({"maxStorageLimit": limit}) if limit is not None else DEFAULT_STORAGE_LIMIT

    def bucket_items(key: str) -> List[Dict[str, Any]]:
        items = raw.get(key)
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict)][:cap]

    savedJDs: List[Dict[str, Any]] = []
    for item in bucket_items("savedJDs"):
        savedJDs.append(
            {
                "id": _clean_artifact_id(item.get("id")),
                "title": _clean_text(item.get("title"), JD_TITLE_MAX_LEN),
                "company": _clean_text(item.get("company"), JD_COMPANY_MAX_LEN),
                "text": _clean_text(item.get("text"), JD_TEXT_MAX_LEN),
                "updatedAt": _clean_text(item.get("updatedAt"), ARTIFACT_TIMESTAMP_MAX_LEN),
            }
        )

    savedResumes: List[Dict[str, Any]] = []
    for item in bucket_items("savedResumes"):
        unit = normalize_saved_resume_item(item)
        if aliases:
            savedResumes.append({**unit, "label": unit["title"], "resumeData": unit["data"]})
        elif isinstance(item, dict) and "resumeData" in item and "data" not in item:
            # STORAGE shape — legacy items persist with their legacy key set
            # (label-match dedupe in upsert_saved_resume stays exact).
            savedResumes.append(
                {
                    "id": unit["id"],
                    "label": unit["title"],
                    "template": unit["template"],
                    "resumeData": unit["data"],
                    "updatedAt": unit["updatedAt"],
                }
            )
        else:
            savedResumes.append(unit)

    savedCoverLetters: List[Dict[str, Any]] = []
    for item in bucket_items("savedCoverLetters"):
        savedCoverLetters.append(
            {
                "id": _clean_artifact_id(item.get("id")),
                "title": _clean_text(item.get("title"), JD_TITLE_MAX_LEN),
                "company": _clean_text(item.get("company"), JD_COMPANY_MAX_LEN),
                "role": _clean_text(item.get("role"), JD_COMPANY_MAX_LEN),
                "content": _clean_text(item.get("content"), COVER_LETTER_CONTENT_MAX_LEN),
                "updatedAt": _clean_text(item.get("updatedAt"), ARTIFACT_TIMESTAMP_MAX_LEN),
            }
        )

    # Phase 3/5 — the savedJobs bucket (Sandhaan job saves); every item
    # normalizes to the Phase 5 contract (legacy id/url/updatedAt migrated).
    savedJobs: List[Dict[str, Any]] = [
        normalize_saved_job_item(item) for item in bucket_items("savedJobs")
    ]

    return {
        "savedJDs": savedJDs,
        "savedResumes": savedResumes,
        "savedCoverLetters": savedCoverLetters,
        "savedJobs": savedJobs,
    }


def derive_jd_title_company(text: Any) -> Tuple[str, str]:
    """Auto-derive (title, company) previews from a JD's first line.

    Deterministic house heuristic — NEVER invents anything: the title is the
    first non-empty line (markdown '#' heading markers stripped, clamped).
    When that line carries a role/company separator (" | ", " — ", " – ",
    " - ", " at ", " @ " — scanned in that order), the title becomes the
    segment BEFORE the separator and the company the segment AFTER (clamped);
    otherwise the company is "" and the title stays the full first line.
    """
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return "", ""
    first = lines[0].lstrip("#").strip()
    for separator in _JD_COMPANY_SEPARATORS:
        index = first.find(separator)
        if index != -1:
            title = first[:index].strip()[:JD_TITLE_MAX_LEN]
            company = first[index + len(separator) :].strip()[:JD_COMPANY_MAX_LEN]
            return (title or first[:JD_TITLE_MAX_LEN].strip()), company
    return first[:JD_TITLE_MAX_LEN].strip(), ""


def _normalize_jd_text(text: Any) -> str:
    """Whitespace-insensitive, case-insensitive JD identity for dedupe/bumping."""
    return _JD_WHITESPACE_RE.sub(" ", str(text or "").strip().lower())


def upsert_saved_jd(
    existing: Any,
    text: Any,
    title: str = "",
    company: str = "",
    limit: Any = None,
) -> List[Dict[str, Any]]:
    """Dedup + bump-to-top + FIFO cap for the savedJDs bucket.

    Identical normalized JD text bumps the EXISTING entry (stable id) to the
    front — refreshing title/company only when newly provided; anything else
    inserts a fresh entry (new UUID) at the front. The result is deterministically
    truncated to the per-user ``limit`` (``maxStorageLimit``; default 10 —
    oldest dropped).
    """
    cap = _storage_cap(limit)
    items = [item for item in (existing or []) if isinstance(item, dict)]
    cleaned_text = _clean_text(text, JD_TEXT_MAX_LEN)
    normalized = _normalize_jd_text(cleaned_text)
    if normalized:
        for index, item in enumerate(items):
            if _normalize_jd_text(item.get("text")) == normalized:
                items.pop(index)
                bumped = {
                    "id": _clean_artifact_id(item.get("id")),
                    "title": _clean_text(title or item.get("title"), JD_TITLE_MAX_LEN),
                    "company": _clean_text(company or item.get("company"), JD_COMPANY_MAX_LEN),
                    "text": cleaned_text,
                    "updatedAt": _artifact_timestamp(),
                }
                return [bumped] + items[: cap - 1]
    fresh = {
        "id": str(uuid.uuid4()),
        "title": _clean_text(title, JD_TITLE_MAX_LEN),
        "company": _clean_text(company, JD_COMPANY_MAX_LEN),
        "text": cleaned_text,
        "updatedAt": _artifact_timestamp(),
    }
    return [fresh] + items[: cap - 1]


def upsert_saved_resume(
    existing: Any,
    label: Any,
    template: Any,
    resume_data: Any,
    item_id: str = "",
    limit: Any = None,
) -> List[Dict[str, Any]]:
    """Save-or-update for the savedResumes bucket (newest-first, FIFO cap).

    Match order: an explicit ``item_id`` (stable in-place update target), else
    a case-insensitive ``label`` match — re-saving the same label refreshes the
    snapshot (new template/resumeData/updatedAt) instead of duplicating it.
    Matched entries keep their id and move to the front; fresh entries get a
    new UUID. ``resume_data`` must be a dict (non-dict → {}). An omitted label
    falls back to a deterministic minute-precision timestamp label. Phase 3 —
    the FIFO cap is the per-user ``limit`` (``maxStorageLimit``; default 10).
    """
    cap = _storage_cap(limit)
    items = [item for item in (existing or []) if isinstance(item, dict)]
    now = _artifact_timestamp()
    clean_label = _clean_text(label, RESUME_LABEL_MAX_LEN) or (
        f"Resume snapshot · {now[:16].replace('T', ' ')}"
    )
    clean_template = _clean_text(template, 40) or "classic"
    data = resume_data if isinstance(resume_data, dict) else {}
    requested_id = str(item_id or "").strip()

    if requested_id:
        for index, item in enumerate(items):
            if str(item.get("id")) == requested_id:
                items.pop(index)
                updated = {
                    "id": requested_id,
                    "label": clean_label,
                    "template": clean_template,
                    "resumeData": data,
                    "updatedAt": now,
                }
                return [updated] + items[: cap - 1]
    else:
        label_key = clean_label.lower()
        for index, item in enumerate(items):
            if _clean_text(item.get("label"), RESUME_LABEL_MAX_LEN).lower() == label_key:
                items.pop(index)
                updated = {
                    "id": _clean_artifact_id(item.get("id")),
                    "label": clean_label,
                    "template": clean_template,
                    "resumeData": data,
                    "updatedAt": now,
                }
                return [updated] + items[: cap - 1]

    fresh = {
        "id": str(uuid.uuid4()),
        "label": clean_label,
        "template": clean_template,
        "resumeData": data,
        "updatedAt": now,
    }
    return [fresh] + items[: cap - 1]


def upsert_saved_cover_letter(
    existing: Any,
    title: Any,
    company: Any,
    role: Any,
    content: Any,
    item_id: str = "",
    limit: Any = None,
) -> List[Dict[str, Any]]:
    """Save-or-update for the savedCoverLetters bucket (newest-first, FIFO cap).

    Match order: an explicit ``item_id``, else a case-insensitive
    title+company+role triple. The frontend UI is "Under Construction —
    Coming Soon" while the schema + endpoints are already live. Phase 3 —
    the FIFO cap is the per-user ``limit`` (``maxStorageLimit``; default 10).
    """
    cap = _storage_cap(limit)
    items = [item for item in (existing or []) if isinstance(item, dict)]
    now = _artifact_timestamp()
    clean_title = _clean_text(title, JD_TITLE_MAX_LEN)
    clean_company = _clean_text(company, JD_COMPANY_MAX_LEN)
    clean_role = _clean_text(role, JD_COMPANY_MAX_LEN)
    clean_content = _clean_text(content, COVER_LETTER_CONTENT_MAX_LEN)
    requested_id = str(item_id or "").strip()

    if requested_id:
        for index, item in enumerate(items):
            if str(item.get("id")) == requested_id:
                items.pop(index)
                updated = {
                    "id": requested_id,
                    "title": clean_title,
                    "company": clean_company,
                    "role": clean_role,
                    "content": clean_content,
                    "updatedAt": now,
                }
                return [updated] + items[: cap - 1]
    else:
        identity = (clean_title.lower(), clean_company.lower(), clean_role.lower())
        for index, item in enumerate(items):
            item_identity = (
                _clean_text(item.get("title"), JD_TITLE_MAX_LEN).lower(),
                _clean_text(item.get("company"), JD_COMPANY_MAX_LEN).lower(),
                _clean_text(item.get("role"), JD_COMPANY_MAX_LEN).lower(),
            )
            if item_identity == identity:
                items.pop(index)
                updated = {
                    "id": _clean_artifact_id(item.get("id")),
                    "title": clean_title,
                    "company": clean_company,
                    "role": clean_role,
                    "content": clean_content,
                    "updatedAt": now,
                }
                return [updated] + items[: cap - 1]

    fresh = {
        "id": str(uuid.uuid4()),
        "title": clean_title,
        "company": clean_company,
        "role": clean_role,
        "content": clean_content,
        "updatedAt": now,
    }
    return [fresh] + items[: cap - 1]


def delete_artifact_item(existing: Any, item_id: Any) -> Tuple[List[Dict[str, Any]], bool]:
    """Remove one artifact by id — returns ``(remaining_items, deleted)``."""
    items = [item for item in (existing or []) if isinstance(item, dict)]
    target = str(item_id or "").strip()
    for index, item in enumerate(items):
        if str(item.get("id")) == target:
            items.pop(index)
            return items, True
    return items, False


# ---------------------------------------------------------------------------
# Purification — ATOMIC FILE-LIKE saved resume units
# (POST/PUT/PATCH/DELETE /api/vault/resumes[/{resumeId}])
# ---------------------------------------------------------------------------
# Each savedResumes item is ONE atomic "file": a stable resumeId, a
# user-editable title, creation/update timestamps and an ISOLATED canonical
# create_resume payload. The helpers below mutate the bucket list PURELY —
# the 7 User Info profile sections and every other saved resume are never
# touched (the routes persist via the surgical write_artifact_buckets $set).


def _existing_resume_titles(items: List[Dict[str, Any]], *, exclude_id: str = "") -> Set[str]:
    """Case-insensitive ``title.trim().toLowerCase()`` set of the bucket's names.

    Phase 3 unique-save-names contract — the EXACT normalization key the task
    prescribes (``title.trim().toLowerCase()``). ``exclude_id`` skips the unit
    being renamed (renaming to its own current name is a no-op, not a clash).
    """
    taken: Set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if exclude_id and str(item.get("id")) == exclude_id:
            continue
        name = _clean_text(item.get("title") or item.get("label"), RESUME_LABEL_MAX_LEN)
        taken.add(name.strip().lower())
    return taken


def create_resume_unit(
    existing: Any,
    *,
    title: Any,
    data: Any,
    template: Any = "classic",
    profileImage: Any = "",
    sectionOrder: Any = None,
    limit: Any = None,
) -> List[Dict[str, Any]]:
    """Create ONE new atomic resume unit at the FRONT of the bucket.

    A fresh resumeId UUID is assigned; an omitted title falls back to the
    deterministic minute-precision timestamp label (the legacy house rule).
    The per-user ``limit`` cap (``maxStorageLimit``; default 10, hard ceiling
    20) is enforced CLEANLY — a full bucket raises HTTP 409 with an actionable
    message instead of silently evicting the oldest file ("Save Resume to
    Vault" in-place PUTs stay allowed at the cap).

    Phase 3 — save names are CASE-INSENSITIVELY UNIQUE: an explicit title that
    collides with an existing unit (``title.trim().toLowerCase()``) raises HTTP
    409 with a clear warning; auto-minted timestamp names that collide get a
    deterministic " · 2" / " · 3" suffix (never a rejection — the user did not
    choose the name).
    """
    cap = _storage_cap(limit)
    items = [item for item in (existing or []) if isinstance(item, dict)]
    if len(items) >= cap:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Vault Resume Storage is full ({cap}/{cap}) — "
                "delete a saved resume first, or use 'Save Resume to Vault' "
                "to overwrite your open file in place."
            ),
        )
    now = _artifact_timestamp()
    taken = _existing_resume_titles(items)
    clean_title = _clean_text(title, RESUME_LABEL_MAX_LEN).strip()
    if clean_title:
        if clean_title.lower() in taken:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A saved resume named '{clean_title}' already exists — "
                    "save names must be unique (case-insensitive). Pick a "
                    "different name, or open the existing file and use "
                    "'Save Resume to Vault'."
                ),
            )
    else:
        clean_title = f"Resume · {now[:16].replace('T', ' ')}"
        # Auto-minted collision (two saves in the same minute) — deterministic
        # suffix instead of a rejection.
        suffix = 2
        candidate = clean_title
        while candidate.lower() in taken:
            candidate = f"{clean_title} · {suffix}"
            suffix += 1
        clean_title = candidate
    unit = {
        "id": str(uuid.uuid4()),
        "title": clean_title,
        "createdAt": now,
        "updatedAt": now,
        "data": data if isinstance(data, dict) else {},
        "template": _clean_text(template, 40) or "classic",
        "profileImage": _clean_text(profileImage, PROFILE_IMAGE_MAX_LEN),
        "sectionOrder": _clean_section_order(sectionOrder),
    }
    return [unit] + items


def update_resume_unit(
    existing: Any,
    resume_id: Any,
    *,
    data: Any,
    template: Any = None,
    profileImage: Any = None,
    sectionOrder: Any = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Atomically overwrite ONE unit IN PLACE — returns ``(items, found)``.

    The payload (+ any provided template/profileImage/sectionOrder override)
    and ``updatedAt`` are replaced; the resumeId, title, createdAt and the
    bucket POSITION are all preserved — no duplicate FIFO clones are ever
    created. Unknown resumeIds return ``found=False`` (the route maps 404).
    """
    items = [dict(item) for item in (existing or []) if isinstance(item, dict)]
    target = str(resume_id or "").strip()
    for index, item in enumerate(items):
        if str(item.get("id")) == target:
            unit = normalize_saved_resume_item(item)
            updated = dict(unit)
            if isinstance(data, dict) and data:
                updated["data"] = data
            if template is not None:
                updated["template"] = _clean_text(template, 40) or "classic"
            if profileImage is not None:
                updated["profileImage"] = _clean_text(profileImage, PROFILE_IMAGE_MAX_LEN)
            if sectionOrder is not None:
                updated["sectionOrder"] = _clean_section_order(sectionOrder)
            updated["updatedAt"] = _artifact_timestamp()
            items[index] = updated
            return items, True
    return items, False


def rename_resume_unit(
    existing: Any, resume_id: Any, title: Any
) -> Tuple[List[Dict[str, Any]], bool]:
    """Rename ONE unit IN PLACE — returns ``(items, found)``.

    Only ``title`` changes; ``updatedAt`` stays untouched (a rename is not a
    content change). Legacy items are migrated to the unit shape on rename
    (normalize first), keeping their resumeId, payload and timestamps.

    Phase 3 — unique save names: a new name colliding with ANOTHER unit
    (``title.trim().toLowerCase()``) raises HTTP 409 with a clear warning;
    renaming to the unit's own current name is an allowed no-op.
    """
    items = [dict(item) for item in (existing or []) if isinstance(item, dict)]
    target = str(resume_id or "").strip()
    clean_title = _clean_text(title, RESUME_LABEL_MAX_LEN)
    if not clean_title:
        raise HTTPException(status_code=400, detail="title is required — nothing to rename to.")
    taken = _existing_resume_titles(items, exclude_id=target)
    if clean_title.strip().lower() in taken:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Another saved resume is already named '{clean_title.strip()}' — "
                "save names must be unique (case-insensitive)."
            ),
        )
    for index, item in enumerate(items):
        if str(item.get("id")) == target:
            unit = normalize_saved_resume_item(item)
            unit["title"] = clean_title
            items[index] = unit
            return items, True
    return items, False


async def read_storage(
    user_id: str,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """Phase 3 — current normalized artifact buckets + the resolved per-user
    ``maxStorageLimit`` for a user (one document read; empty buckets when no
    document exists, default limit 10).

    Every artifact route reads through this helper so the SAME per-user cap
    drives bucket truncation, 409-on-full rejections and the capacity badge
    served by GET /api/vault.
    """
    database = _require_database()
    doc = await database.master_vault.find_one({"user_id": user_id}, {"_id": 0})
    doc = doc or {}
    limit = resolve_storage_limit(doc)
    return sanitize_artifact_buckets(doc, limit=limit), limit


async def read_artifact_buckets(user_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """Current normalized artifact buckets for a user (empty when no document).

    Thin backward-compatible wrapper over :func:`read_storage` (default
    10-slot cap when the document carries no ``maxStorageLimit``).
    """
    buckets, _limit = await read_storage(user_id)
    return buckets


async def write_artifact_buckets(
    user_id: str,
    buckets: Dict[str, List[Dict[str, Any]]],
    limit: Any = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """$set the four artifact buckets (+ updated_at) and return them normalized.

    Surgical update — the 7 User Info sections are NEVER touched by an
    artifact write, and an upsert-created document still carries ``user_id``.
    Phase 3 — ``limit`` is the resolved per-user cap passed through to the
    sanitizer (omitted → the 10-slot default).
    """
    database = _require_database()
    # Purification — persist the STRICT storage shapes (no legacy alias
    # duplication of the resume payload); API reads re-add the aliases.
    normalized = sanitize_artifact_buckets(buckets, aliases=False, limit=limit)
    await database.master_vault.update_one(
        {"user_id": user_id},
        {
            "$set": {
                "user_id": user_id,
                **normalized,
                "updated_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
    return normalized


def alias_resume_items(items: Any) -> List[Dict[str, Any]]:
    """Phase 3 — re-add the legacy ``label``/``resumeData`` mirrors for API reads.

    ``write_artifact_buckets`` persists the STRICT unit shape; unit-route
    responses must serve the SAME alias shape as GET /api/vault so the
    frontend's optimistic list updates never blank sibling thumbnails (the
    Phase 3 "delete wiped my resumes" regression — ``resumeData``/``label``
    ARE the payload/title keys the storage cards read).
    """
    return sanitize_artifact_buckets(
        {"savedResumes": items if isinstance(items, list) else []}
    )["savedResumes"]


# ---------------------------------------------------------------------------
# Phase 3 — atomic single-item deletes ($pull), job saves + bulk clears
# ---------------------------------------------------------------------------
# The single-resume delete is a SURGICAL MongoDB $pull — ONE update statement
# that removes exactly the matching array element; there is NO read-modify-write
# round trip, so a concurrent save can never be clobbered and sibling resumes
# are structurally untouched. The bulk clears $set exactly ONE bucket to []
# (profile sections + the other three buckets are never touched).


async def pull_resume_unit(user_id: str, resume_id: Any) -> bool:
    """Atomic ``$pull`` delete of ONE saved resume unit — True when removed.

    ``$pull: {"savedResumes": {"id": resumeId}}`` removes ONLY the element
    whose ``id`` matches (the resumeId); every sibling unit, the 7 profile
    sections and the other buckets are structurally untouched. ``modified_count``
    distinguishes a real removal from a no-match (the route maps no-match → 404).
    """
    database = _require_database()
    target = str(resume_id or "").strip()
    if not target:
        return False
    result = await database.master_vault.update_one(
        {"user_id": user_id},
        {"$pull": {"savedResumes": {"id": target}}},
    )
    return bool(getattr(result, "modified_count", 0))


async def pull_saved_job(user_id: str, job_id: Any) -> bool:
    """Atomic ``$pull`` delete of ONE saved job — True when removed.

    Phase 5 — the ``$pull`` condition matches the Phase 5 ``jobId`` AND the
    legacy Phase 3 ``id`` field (``$pull`` supports per-element query
    operators), so pre-Phase 5 documents remain deletable.
    """
    database = _require_database()
    target = str(job_id or "").strip()
    if not target:
        return False
    result = await database.master_vault.update_one(
        {"user_id": user_id},
        {"$pull": {"savedJobs": {"$or": [{"jobId": target}, {"id": target}]}}},
    )
    return bool(getattr(result, "modified_count", 0))


def save_job_item(
    existing: Any,
    *,
    jobId: Any = "",
    title: Any,
    company: Any = "",
    location: Any = "",
    applyUrl: Any = "",
    source: Any = "",
    salary: Any = "",
    matchScore: Any = 0,
    matchedSkills: Any = None,
    missingSkills: Any = None,
    status: Any = "",
    text: Any = "",
    limit: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Save-or-bump ONE Sandhaan job in the savedJobs bucket (Phase 5).

    Deterministic JD ``text`` composition happens in the ROUTE (the same
    title / company · location · salary / description recipe as the legacy
    save-jd endpoint) — this helper only dedupes + persists. Dedupe match
    order: the explicit ``jobId`` (provider-native id or UUID), then the
    apply URL, then the normalized JD text (bump-to-top keeps the stable
    jobId). Content fields refresh from the request (omitted → the stored
    value survives).

    Status semantics: an explicit ``status`` (validated against
    :data:`JOB_STATUSES` — 400 otherwise; the Apply Now tracking flow passes
    "Applied") WINS and stamps ``appliedAt`` when still empty; an omitted
    status means "Saved" for a fresh entry and PRESERVES the tracked status
    on a bump (re-saving never downgrades an Applied job). ``savedAt`` keeps
    the original save time. The per-user ``limit`` cap is enforced CLEANLY —
    a full bucket raises HTTP 409 (never a silent FIFO eviction).
    Returns ``(items, job)`` with the job at the FRONT of the bucket.
    """
    cap = _storage_cap(limit)
    items = [normalize_saved_job_item(item) for item in (existing or []) if isinstance(item, dict)]
    cleaned_text = _clean_text(text, JD_TEXT_MAX_LEN)
    job_id_key = _clean_text(jobId, JOB_ID_MAX_LEN)
    url_key = _normalize_jd_text(applyUrl)
    text_key = _normalize_jd_text(cleaned_text)
    requested_status = _clean_text(status, 40)
    if requested_status and requested_status not in JOB_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"status must be one of: {', '.join(JOB_STATUSES)}.",
        )
    try:
        clean_match_score = max(0, min(100, int(matchScore)))
    except (TypeError, ValueError):
        clean_match_score = 0
    clean_matched = _clean_job_skill_list(matchedSkills)
    clean_missing = _clean_job_skill_list(missingSkills)

    def _match(item: Dict[str, Any]) -> bool:
        if job_id_key and item.get("jobId") == job_id_key:
            return True
        if url_key and _normalize_jd_text(item.get("applyUrl")) == url_key:
            return True
        return bool(text_key) and _normalize_jd_text(item.get("text")) == text_key

    now = _artifact_timestamp()
    for index, item in enumerate(items):
        if _match(item):
            items.pop(index)
            bumped = dict(item)
            # Content refresh — request values win; omitted → keep stored.
            bumped["title"] = _clean_text(title, JD_TITLE_MAX_LEN) or item["title"]
            bumped["company"] = _clean_text(company, JD_COMPANY_MAX_LEN) or item["company"]
            bumped["location"] = _clean_text(location, JD_COMPANY_MAX_LEN) or item["location"]
            bumped["applyUrl"] = _clean_text(applyUrl, 600) or item["applyUrl"]
            bumped["source"] = _clean_text(source, 60) or item["source"]
            bumped["salary"] = _clean_text(salary, JOB_FIELD_MAX_LEN) or item["salary"]
            bumped["matchScore"] = clean_match_score or item["matchScore"]
            bumped["matchedSkills"] = clean_matched or item["matchedSkills"]
            bumped["missingSkills"] = clean_missing or item["missingSkills"]
            bumped["text"] = cleaned_text or item["text"]
            # Status — the explicit request wins (stamping appliedAt when
            # empty); otherwise the tracked status + appliedAt survive.
            if requested_status:
                bumped["status"] = requested_status
                if requested_status == "Applied" and not bumped.get("appliedAt"):
                    bumped["appliedAt"] = now
            return [bumped] + items[: cap - 1], bumped
    if len(items) >= cap:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Vault Saved Jobs storage is full ({cap}/{cap}) — "
                "clear the Saved Jobs storage or delete a saved job first."
            ),
        )
    fresh_status = requested_status or "Saved"
    fresh = {
        "jobId": job_id_key or str(uuid.uuid4()),
        "title": _clean_text(title, JD_TITLE_MAX_LEN),
        "company": _clean_text(company, JD_COMPANY_MAX_LEN),
        "location": _clean_text(location, JD_COMPANY_MAX_LEN),
        "salary": _clean_text(salary, JOB_FIELD_MAX_LEN),
        "source": _clean_text(source, 60),
        "applyUrl": _clean_text(applyUrl, 600),
        "matchScore": clean_match_score,
        "matchedSkills": clean_matched,
        "missingSkills": clean_missing,
        "status": fresh_status,
        "savedAt": now,
        "appliedAt": now if fresh_status == "Applied" else "",
        "text": cleaned_text,
    }
    return [fresh] + items, fresh


def set_job_status(
    existing: Any,
    job_id: Any,
    status: Any,
    applied_resume_id: Any = None,
    applied_resume_title: Any = None,
) -> Tuple[List[Dict[str, Any]], bool, Dict[str, Any]]:
    """Phase 5 — PATCH the application stage of ONE saved job.

    Returns ``(items, found, job)``. ``status`` validates against
    :data:`JOB_STATUSES` (400 on anything else). Marking "Applied" stamps
    ``appliedAt`` when still empty — the first Applied marking is the
    historical record and later stages (Interviewing / Rejected / Closed /
    Saved) never clear it. Legacy Phase 3 items (stored under ``id``) are
    matched through the normalize migration.

    Phase 5 final polish — the OPTIONAL ``applied_resume_id`` +
    ``applied_resume_title`` attach the resume-version provenance (the
    /view_resume and /karman_o_meter "Apply to Saved Job" flows pass the
    active resume's identity). NON-BLANK values win; omitted/blank values
    keep the stored record — a later stage never erases which resume file
    was submitted. Nothing is ever invented (zero-hallucination: the
    provenance is always client-supplied or previously stored).
    """
    clean_status = _clean_text(status, 40)
    if clean_status not in JOB_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"status must be one of: {', '.join(JOB_STATUSES)}.",
        )
    clean_resume_id = _clean_text(applied_resume_id, RESUME_LABEL_MAX_LEN)
    clean_resume_title = _clean_text(applied_resume_title, RESUME_LABEL_MAX_LEN)
    items = [normalize_saved_job_item(item) for item in (existing or []) if isinstance(item, dict)]
    target = _clean_text(job_id, JOB_ID_MAX_LEN)
    now = _artifact_timestamp()
    for index, item in enumerate(items):
        if item["jobId"] == target:
            item["status"] = clean_status
            if clean_status == "Applied" and not item.get("appliedAt"):
                item["appliedAt"] = now
            if clean_resume_id:
                item["appliedResumeId"] = clean_resume_id
            if clean_resume_title:
                item["appliedResumeTitle"] = clean_resume_title
            items[index] = item
            return items, True, dict(item)
    return items, False, {}


async def clear_storage_bucket(user_id: str, bucket_key: str) -> Dict[str, List[Dict[str, Any]]]:
    """Bulk-clear ONE artifact bucket — ``$set {bucket_key: []}`` ONLY.

    The surgical update never touches the 7 User Info profile sections, the
    stored ``maxStorageLimit`` or the other three buckets. Returns the full
    post-clear bucket state (alias shape — API reads) for the response.
    """
    if bucket_key not in STORAGE_BUCKET_KEYS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown storage bucket '{bucket_key}' — "
                f"expected one of {list(STORAGE_BUCKET_KEYS)}."
            ),
        )
    database = _require_database()
    await database.master_vault.update_one(
        {"user_id": user_id},
        {"$set": {bucket_key: []}},
    )
    doc = await fetch_vault_document(user_id)
    limit = resolve_storage_limit(doc or {})
    return sanitize_artifact_buckets(doc or {}, limit=limit)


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