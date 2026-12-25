"""Source-grounded AI resume draft generation via NVIDIA NIM.

This module powers ``POST /generate-resume-draft`` in ``main.py``. It sends
the raw resume text (extracted from the user's PDF by ``step1_pdfExtractor``
and re-exposed by ``/analyse`` as ``extracted_resume_text``) together with the
target job description to an NVIDIA NIM model
(``qwen/qwen4-35b-a3b`` by default, with automatic fallback to
``google/gemma-3-12b-it`` on upstream errors) through the
OpenAI-compatible chat completions endpoint, then runs a deterministic Python
post-sanitizer (:func:`sanitize_resume_draft`) that guarantees the returned
JSON matches the frontend ``Create_Resume`` form schema exactly: all 20
top-level keys present, exact casing, zero ``None``/``null`` values,
normalized dates, ``\\n– `` bullet separators, capped skill stacks, and
non-empty ``skillList`` arrays.

Two modes are supported:

- **Initial generation** (``current_draft is None``): every personal fact is
  extracted strictly from ``resume_text`` — the model is forbidden from
  inventing employers, degrees, GPAs, or dates. Unverified missing skills are
  NEVER written into ``draft.technicalskills``; they are deterministically
  grouped into semantic ``suggested_skill_groups`` (Languages, Databases,
  Frameworks & Libraries, Cloud & DevOps, Data & BI Tools, …) that the
  frontend stages in the Garud review popover, and inferred bullet claims are
  tagged ``[VERIFY]`` so the user can review them honestly.
- **Iterative refinement** (``current_draft`` + ``refinement_instruction``):
  the current draft (``methods.getValues()`` from the live form) is the SOLE
  AUTHORITATIVE STATE — it already contains every user edit, accepted skill
  and prior refinement. The instruction is applied surgically and the draft
  evolves monotonically: any skill present in ``current_draft`` is
  re-injected if the model drops it, and ``resume_text`` (optional on
  refinement turns) is used strictly as read-only background fact
  verification — never as a source that overwrites current-draft progress.

Dependencies: ``openai`` and ``python-dotenv`` (see ``requirements.txt``).

Environment variables:

- ``NVIDIA_API_KEY`` (required) — NVIDIA NIM API key.
- ``NVIDIA_BASE_URL`` (optional, default ``https://integrate.api.nvidia.com/v1``).
- ``NVIDIA_RESUME_MODEL`` (optional, default ``qwen/qwen4-35b-a3b``).
- ``NVIDIA_FALLBACK_MODEL`` (optional, default ``google/gemma-3-12b-it``) —
  retried automatically (without the Qwen ``enable_thinking`` extra body) when
  the primary model errors upstream.
- Optional secondary providers — the multi-provider cascade (each used ONLY
  when its key is configured): ``OPENROUTER_API_KEY`` / ``GROQ_API_KEY`` /
  ``GEMINI_API_KEY`` (+ ``*_BASE_URL`` / ``*_MODEL`` overrides). When the
  primary NVIDIA gateway returns 502/503/504/429, times out, or returns an
  empty response, Garud cascades through every configured provider with short
  jittered backoff before the request fails.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:  # Load .env automatically when python-dotenv is installed.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional at runtime
    pass

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - reported by _create_nim_client
    OpenAI = None  # type: ignore[assignment]

if __package__:
    from .step5_schemas import (
    ResumeDraftRequest,
    ResumeDraftResponse,
    SuggestedSkillGroup,
    )
else:
    from step5_schemas import (
    ResumeDraftRequest,
    ResumeDraftResponse,
    SuggestedSkillGroup,
    )


DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_FALLBACK_NVIDIA_MODEL = "google/gemma-3-12b-it"
RESUME_TEMPERATURE = 0.2
RESUME_MAX_TOKENS = 3500

# --- Purification — dense-JD latency fix (NIM client hardening) ----------------
# A dense ~350-word multi-track JD used to stall for 4-5 minutes: the OpenAI
# SDK defaults to a 600s per-request timeout AND max_retries=2 (up to 3 HTTP
# attempts), and the app layers ONE automatic fallback-model retry on top —
# worst case ≈ 2 models × 3 attempts × 600s of silent hanging. The client is
# now hard-capped at NIM_TIMEOUT_SECONDS per attempt with ZERO SDK-level
# retries: the app's single fallback-model retry is the only retry, so a user
# request costs at most 2 × 25s upstream. NIM_TIMEOUT_SECONDS is env-
# overridable (NIM_TIMEOUT_SECONDS) but always clamped to <= 25s.
NIM_TIMEOUT_SECONDS = 25.0
NIM_MAX_RETRIES = 0
NIM_TIMEOUT_MAX_SECONDS = 25.0

VERIFY_TAG = "[VERIFY]"
# Legacy quarantine category: the sanitizer strips it out of technicalskills
# and routes its skills into suggested_skill_groups so the CV stays clean.
SUGGESTED_SKILLS_CATEGORY = "Suggested Skills [VERIFY]"

# Fallback semantic category for skills that match no taxonomy rule below.
_DEFAULT_SKILL_CATEGORY = "Tools & Platforms"

# Ordered semantic taxonomy used to stage unverified missing-skill suggestions
# into meaningful technical categories (first matching rule wins). Checked in
# this order so e.g. "MySQL"/"SQL Server" land in Databases before the bare
# "sql" Languages rule can claim them. Keywords match on word boundaries only.
_SKILL_CATEGORY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "Databases",
        (
            "mysql", "postgresql", "postgres", "mariadb", "sql server", "sqlite",
            "mongodb", "oracle", "redis", "cassandra", "dynamodb", "neo4j",
            "elasticsearch", "snowflake", "couchdb", "firebase realtime db",
        ),
    ),
    (
        "Languages",
        (
            "python", "java", "javascript", "typescript", "sql", "c++", "c#",
            "c", "r", "go", "golang", "ruby", "php", "swift", "kotlin", "scala",
            "rust", "matlab", "bash", "shell", "powershell", "vba",
        ),
    ),
    (
        "Frameworks & Libraries",
        (
            "react", "angular", "vue", "next", "nuxt", "svelte", "node",
            "express", "django", "flask", "fastapi", "spring", "laravel",
            "rails", ".net", "asp.net", "pandas", "numpy", "matplotlib",
            "scikit-learn", "scikitlearn", "sklearn", "tensorflow", "pytorch",
            "keras", "seaborn", "bootstrap", "tailwind", "openpyxl", "xlsxwriter",
        ),
    ),
    (
        "Cloud & DevOps",
        (
            "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
            "terraform", "ansible", "jenkins", "git", "github", "gitlab",
            "linux", "unix", "ci/cd", "devops", "openshift", "heroku", "netlify",
            "vercel", "firebase", "lambda", "ec2", "s3",
        ),
    ),
    (
        "Data & BI Tools",
        (
            "power bi", "powerbi", "tableau", "excel", "looker", "looker studio",
            "spss", "sas", "powerquery", "power query", "qlik", "qliksense",
            "plotly", "dax", "stata", "word", "ms office",
        ),
    ),
)

TOP_LEVEL_KEYS: Tuple[str, ...] = (
    "firstname",
    "lastname",
    "currRole",
    "currOrg",
    "phone",
    "altphone",
    "email",
    "organisationalEmail",
    "github",
    "linkedin",
    "city",
    "state",
    "country",
    "postalcode",
    "education",
    "experiences",
    "projects",
    "technicalskills",
    "responsibilities",
    "achievementsandcertifications",
)
"""The exact 20 top-level keys of the frontend Create_Resume draft schema.

Phase 1 added the OPTIONAL ``organisationalEmail`` personal key (strict email
regex warning when malformed; never required — an empty value stays "")."""

REQUIRED_PERSONAL_FIELDS: Tuple[str, ...] = (
    "firstname",
    "email",
    "phone",
    "currRole",
    "currOrg",
)

SKILLSTACK_MAX_ITEMS = 5
SKILL_TEXT_MAX_LEN = 25

_FULL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH_DATE_RE = re.compile(r"^\d{4}-\d{2}$")
_MONTH_NAME_RE = re.compile(r"^([A-Za-z]{3,9})[.\s]+(\d{4})$")
_YEAR_SLASH_RE = re.compile(r"^(\d{4})[/-](\d{1,2})(?:[/-](\d{1,2}))?$")
_YEAR_ONLY_RE = re.compile(r"^\d{4}$")
_MONTH_LOOKUP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PRESENT_WORDS = frozenset(
    {"present", "current", "now", "ongoing", "till date", "till now", "to date"}
)
_PHONE_RE = re.compile(r"^\+?[0-9\s\-]{10,15}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Mirrors the frontend rule ^[\p{L}0-9\s+#./-]+$ (letters/digits/space/#/+/./-).
# Subphase 2E tag audit: `\w` would also KEEP the UNDERSCORE (a \w member), but
# the frontend regex rejects it — so `_` is explicitly treated as a disallowed
# separator here too ("front_end" splits into "front" + "end"), keeping the
# Python and JS sanitizers aligned on every input the builder can actually
# store. (Known benign residual: non-ASCII digit characters — e.g. Arabic-Indic
# numerals — are \w members here but outside the frontend's ASCII [0-9]; they
# never occur in canonical skill tags and the frontend re-validates on entry.)
_SKILL_BAD_CHARS_RE = re.compile(r"(?:_|[^\w\s#./+-])", re.UNICODE)
# Padded " / " compounds (e.g. "react / redux") are invalid compound
# separators and ARE split — unlike unpadded slashes, which stay valid tag
# characters so tech terms like "C++/Java" are never erroneously split.
_SKILL_PADDED_SLASH_RE = re.compile(r"\s+/\s+")
_BULLET_PREFIX_RE = re.compile(
    r"^[\s\u2022\u2023\u25aa\u25cf\u25e6\u2043\u2013\u2014\-*+>]+(?=\s|$)"
)
_CGPA_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


class ResumeGeneratorConfigError(RuntimeError):
    """The NVIDIA NIM client cannot be configured (missing API key / SDK). Maps to HTTP 503."""


class ResumeGeneratorUpstreamError(RuntimeError):
    """The upstream model call failed or its output was not parseable JSON. Maps to HTTP 502."""


class GarudGatewayOverloadedError(ResumeGeneratorUpstreamError):
    """EVERY configured Garud endpoint failed with a gateway-class error
    (HTTP 502/503/504/429, network timeout or an empty response) after the
    full provider/model cascade.

    Maps to HTTP 503 carrying the clean, student-safe message
    ``"AI gateway temporarily overloaded on this network. Please retry in a
    few seconds."`` (+ the attempt history) — never a raw 502/HTML traceback.
    The QuickCraft auto-select flow catches THIS class and degrades to the
    deterministic local matcher instead (200 OK + ``fallbackUsed: true``).
    """


# ---------------------------------------------------------------------------
# Deterministic post-sanitizer helpers
# ---------------------------------------------------------------------------


def _as_str(value: Any) -> str:
    """Coerce any model value to a clean string; ``None`` becomes ``""``."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "current", "present"}
    return bool(value)


def _clamp(text: str, max_len: int) -> str:
    """Clamp a string to ``max_len`` characters (no trailing whitespace left)."""
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip()


def _as_list_of_dicts(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def _normalize_date(value: Any, is_current: bool = False) -> str:
    """Normalize a date to ``YYYY-MM-DD`` or ``"Present"``; invalid values -> ``""``.

    Accepts ``YYYY-MM-DD``, ``YYYY-MM`` (-> ``YYYY-MM-01``), ``Month YYYY``
    (-> ``YYYY-MM-01``), ``YYYY/MM/DD`` style dates and ``YYYY`` alone. An
    empty value becomes ``"Present"`` only when ``is_current`` is true.
    """
    text = _as_str(value)
    if not text:
        return "Present" if is_current else ""
    if text.lower() in _PRESENT_WORDS:
        return "Present"
    if _FULL_DATE_RE.match(text):
        return text
    if _MONTH_DATE_RE.match(text):
        return f"{text}-01"
    month_match = _MONTH_NAME_RE.match(text)
    if month_match:
        month = _MONTH_LOOKUP.get(month_match.group(1)[:3].lower())
        if month:
            return f"{month_match.group(2)}-{month:02d}-01"
    slash_match = _YEAR_SLASH_RE.match(text)
    if slash_match:
        month = int(slash_match.group(2))
        day = int(slash_match.group(3) or 1)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{slash_match.group(1)}-{month:02d}-{day:02d}"
    if _YEAR_ONLY_RE.match(text):
        return f"{text}-01-01"
    return ""


def _today_iso() -> str:
    """Local ISO date string (``YYYY-MM-DD``) used for Garud default dates."""
    return date.today().isoformat()


def _normalize_start_date_with_default(value: Any) -> str:
    """Normalize a START date, auto-filling a default for null/empty values.

    Garud default-date rule: when the model returns a null/empty start (or
    single) date, the current date is auto-filled. Invalid NON-EMPTY values
    still blank out to ``""`` so the user can correct them manually.
    """
    normalized = _normalize_date(value)
    if normalized:
        return normalized
    if _as_str(value):
        # A non-empty but invalid/unparseable date — leave it blank for manual
        # correction instead of silently substituting today's date.
        return ""
    return _today_iso()


def _normalize_end_date_with_default(value: Any, is_current: bool) -> str:
    """Normalize an END date with the Garud default-date rule.

    Null/empty end dates become ``"Present"`` when the entry is marked
    current, otherwise the current date. Invalid NON-EMPTY values still blank
    out to ``""`` for manual correction.
    """
    normalized = _normalize_date(value, is_current)
    if normalized:
        # Covers real dates, explicit present-words AND empty+is_current
        # (which _normalize_date already resolves to "Present").
        return normalized
    if _as_str(value):
        return ""
    return "Present" if is_current else _today_iso()


def _format_bullets(value: Any, max_len: int) -> str:
    """Normalize a description to ``"\\n– "``-separated bullets, clamped to ``max_len``."""
    text = _as_str(value)
    if not text:
        return ""
    bullets: List[str] = []
    for raw_line in re.split(r"\r?\n", text):
        line = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        if line:
            bullets.append(f"– {line}")
    if not bullets:
        return ""
    out = "\n".join(bullets)
    if len(out) > max_len:
        out = out[:max_len].rstrip()
    return out


def _sanitize_cgpa(value: Any) -> str:
    """Return a ``0.00``-``10.00`` numeric string, or ``""`` when unavailable."""
    text = _as_str(value)
    if not text:
        return ""
    match = _CGPA_NUM_RE.search(text)
    if not match:
        return ""
    try:
        number = float(match.group(0))
    except ValueError:
        return ""
    number = min(max(number, 0.0), 10.0)
    return f"{number:.2f}"


def _clean_skill_text(value: Any) -> str:
    """Keep only characters allowed by the frontend skill regex, clamp to 25 chars."""
    text = _SKILL_BAD_CHARS_RE.sub("", _as_str(value))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > SKILL_TEXT_MAX_LEN:
        text = text[:SKILL_TEXT_MAX_LEN].strip()
    return text


_CANONICAL_TAGS_PATH = Path(__file__).resolve().parent / "skillWords" / "canonicalTags.json"


def _load_canonical_skill_tags() -> Dict[str, str]:
    """Load the shared canonical skill-tag casing dictionary.

    ``pipeline/skillWords/canonicalTags.json`` maps lowercase skill keys to
    their exact industry-standard casing (``mysql`` -> ``MySQL``,
    ``power bi`` -> ``Power BI``, ``nodejs`` -> ``Node.js``, ``github`` ->
    ``GitHub``, ``aws`` -> ``AWS`` …). A byte-identical copy lives at
    ``VyaparDock/src/components/Create_Resume/utils/canonicalTags.json``
    (the two repos deploy separately, so there is no cross-repo import).
    A missing/corrupt file degrades gracefully to an empty lookup — the
    fallback capitalization still applies.
    """
    try:
        with open(_CANONICAL_TAGS_PATH, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key).strip().lower(): str(value)
        for key, value in data.items()
        if isinstance(value, str) and str(key).strip()
    }


_CANONICAL_SKILL_TAGS: Dict[str, str] = _load_canonical_skill_tags()


def _capitalize_skill(text: str) -> str:
    """Canonical-aware capitalization for skill tags — NO AI model involved.

    1. Looks up ``text.trim().lower()`` in the shared ``canonicalTags.json``
       dictionary and returns the exact industry-standard casing when matched
       (``mysql`` -> ``MySQL``, ``power bi`` -> ``Power BI``,
       ``postgresql`` -> ``PostgreSQL``, ``nodejs`` -> ``Node.js``,
       ``github`` -> ``GitHub``, ``aws`` -> ``AWS``).
    2. Otherwise falls back to ``text[:1].upper() + text[1:]`` so unknown/
       custom tags still preserve internal user casing (``fastAPI`` ->
       ``FastAPI``).
    """
    canonical = _CANONICAL_SKILL_TAGS.get((text or "").strip().lower())
    if canonical:
        return canonical
    return text[:1].upper() + text[1:] if text else text


def _split_skill_fragments(value: Any) -> List[str]:
    """Split a raw skill string into valid candidate tag fragments.

    Invalid/compound tags (disallowed separators like ``,``/``;``/``&``/``|``,
    padded `` / `` compounds, or over-long compound strings) are split apart;
    over-long fragments are further compressed on whitespace. Dots and
    UNPADDED slashes stay intact, so tech terms like ``Node.js``, ``Next.js``
    or ``C++/Java`` are never erroneously split. Fragments that still cannot
    match the frontend tag validation regex are dropped.
    """
    fragments: List[str] = []
    for chunk in _SKILL_BAD_CHARS_RE.split(_as_str(value)):
        for piece in _SKILL_PADDED_SLASH_RE.split(chunk):
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) <= SKILL_TEXT_MAX_LEN:
                fragments.append(piece)
                continue
            # Compound over-long fragment — compress by splitting on whitespace.
            for word in piece.split():
                word = word.strip()
                if word and len(word) <= SKILL_TEXT_MAX_LEN:
                    fragments.append(word)
    return fragments


def _sanitize_skillstack(value: Any, warnings: List[str]) -> List[str]:
    """Cap a project ``skillstack`` at 5 valid tags of <= 25 chars each.

    Existing invalid/compound tags are split into valid smaller tags matching
    the frontend regex, every tag is capitalized (first letter uppercase,
    internal camelCase/acronyms preserved) and the result is deduplicated
    case-insensitively.
    """
    raw_items = value if isinstance(value, list) else ([value] if value else [])
    if len(raw_items) > SKILLSTACK_MAX_ITEMS:
        warnings.append(
            f"A project skillstack had {len(raw_items)} tags; capped to "
            f"{SKILLSTACK_MAX_ITEMS} per the frontend schema."
        )
    items: List[str] = []
    seen: set = set()
    for raw in raw_items:
        if len(items) >= SKILLSTACK_MAX_ITEMS:
            break
        for fragment in _split_skill_fragments(raw):
            if len(items) >= SKILLSTACK_MAX_ITEMS:
                break
            tag = _capitalize_skill(fragment)
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                items.append(tag)
    return items


# ---------------------------------------------------------------------------
# Semantic suggested-skill staging helpers (zero premature CV injection)
# ---------------------------------------------------------------------------


def _make_group_index() -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Fresh staging index: ``(lowercased-category -> group position, groups)``."""
    return {}, []


def _add_skill_to_group_index(
    index: Tuple[Dict[str, int], List[Dict[str, Any]]], category: str, skill: str
) -> None:
    """Stage one skill under a semantic category (case-insensitive dedupe)."""
    mapping, groups = index
    clean_category = (category or "").strip() or _DEFAULT_SKILL_CATEGORY
    key = clean_category.lower()
    if key not in mapping:
        mapping[key] = len(groups)
        groups.append({"category": clean_category, "skills": []})
    bucket = groups[mapping[key]]
    if skill not in bucket["skills"]:
        bucket["skills"].append(skill)


def _semantic_category_for_skill(skill: str) -> str:
    """Map a skill string onto its semantic technical category.

    Keywords match on word boundaries only, so e.g. ``"git"`` never claims
    ``"digital marketing"`` while ``"MySQL"`` correctly lands in Databases
    (its own rule) instead of the bare ``"sql"`` Languages rule.
    """
    text = (skill or "").strip().lower()
    if not text:
        return _DEFAULT_SKILL_CATEGORY
    for category, keywords in _SKILL_CATEGORY_RULES:
        for keyword in keywords:
            pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
            if re.search(pattern, text):
                return category
    return _DEFAULT_SKILL_CATEGORY


def _extract_legacy_suggested_skills(
    technical_skills: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Split legacy ``"Suggested Skills [VERIFY]"`` categories out of the CV.

    Returns ``(kept_categories, staged_skills)`` — any category whose name
    carries the legacy quarantine label (or any ``[VERIFY]`` marker) never
    reaches the rendered CV.
    """
    kept: List[Dict[str, Any]] = []
    staged: List[str] = []
    for item in technical_skills:
        category = _as_str(item.get("category"))
        is_legacy = VERIFY_TAG.lower() in category.lower() or (
            category.strip().lower() == SUGGESTED_SKILLS_CATEGORY.lower()
        )
        if is_legacy:
            staged.extend(_as_str(s) for s in item.get("skillList", []) if _as_str(s))
        else:
            kept.append(item)
    return kept, staged


def _build_suggested_groups(
    raw_groups: Any, legacy_skills: List[str], cv_skill_keys: set
) -> List[Dict[str, Any]]:
    """Normalize + dedupe staged suggested-skill groups for the response contract.

    Merges (in order) any ``suggested_skill_groups`` list the model emitted
    with skills pulled out of legacy ``"Suggested Skills [VERIFY]"``
    categories (semantically categorized), drops any skill already present —
    case insensitively — in the verified ``draft.technicalskills`` stack, and
    collapses duplicate category names.
    """
    index = _make_group_index()

    def _stage(category: str, skill: Any) -> None:
        clean = _clean_skill_text(skill)
        if clean and clean.lower() not in cv_skill_keys:
            _add_skill_to_group_index(index, category, clean)

    if isinstance(raw_groups, list):
        for item in raw_groups:
            if not isinstance(item, dict):
                continue
            category = _as_str(item.get("category")) or _DEFAULT_SKILL_CATEGORY
            raw_skills = item.get("skills")
            raw_skills = (
                raw_skills if isinstance(raw_skills, list) else ([raw_skills] if raw_skills else [])
            )
            for skill in raw_skills:
                _stage(category, skill)

    for skill in legacy_skills or []:
        _stage(_semantic_category_for_skill(_clean_skill_text(skill)), skill)

    return index[1]


# ---------------------------------------------------------------------------
# Deterministic post-sanitizer: guarantee the frontend Create_Resume schema
# ---------------------------------------------------------------------------

_SCALAR_FIELD_LIMITS: Tuple[Tuple[str, int], ...] = (
    ("firstname", 50),
    ("lastname", 40),
    ("currRole", 100),
    # Phase 1 — the organisation cap was raised 40 → 60 characters (the
    # frontend PersonalDetails validator + /vault form mirror the same 60).
    ("currOrg", 60),
    ("phone", 20),
    ("altphone", 20),
    ("email", 100),
    ("organisationalEmail", 100),
    ("github", 200),
    ("linkedin", 200),
    ("city", 40),
    ("state", 56),
    ("country", 40),
    ("postalcode", 11),
)


def _sanitize_education(raw: Any) -> List[Dict[str, Any]]:
    """Normalize ``education`` entries (dates, cgpa, no nulls)."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        is_current = _as_bool(item.get("isCurrent"))
        out.append(
            {
                "organisation": _clamp(_as_str(item.get("organisation")), 100),
                "startDate": _normalize_start_date_with_default(item.get("startDate")),
                "endDate": _normalize_end_date_with_default(item.get("endDate"), is_current),
                "degree": _clamp(_as_str(item.get("degree")), 60),
                "studyboard": _clamp(_as_str(item.get("studyboard")), 60),
                "cgpa": _sanitize_cgpa(item.get("cgpa")),
                "isCurrent": is_current,
                "edudescription": _clamp(_as_str(item.get("edudescription")), 1000),
            }
        )
    return out


def _sanitize_experiences(raw: Any) -> List[Dict[str, Any]]:
    """Normalize ``experiences`` entries (dates, bullet formatting, clamps)."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        is_current = _as_bool(item.get("isCurrent"))
        out.append(
            {
                "jobtitle": _clamp(_as_str(item.get("jobtitle")), 100),
                "startDate": _normalize_start_date_with_default(item.get("startDate")),
                "jobstate": _clamp(_as_str(item.get("jobstate")), 56),
                "employer": _clamp(_as_str(item.get("employer")), 100),
                "endDate": _normalize_end_date_with_default(item.get("endDate"), is_current),
                "jobcity": _clamp(_as_str(item.get("jobcity")), 58),
                "jobdescription": _format_bullets(item.get("jobdescription"), 1000),
                "isCurrent": is_current,
            }
        )
    return out


def _sanitize_projects(raw: Any, warnings: List[str]) -> List[Dict[str, Any]]:
    """Normalize ``projects`` entries; cap each ``skillstack`` at 5 valid tags."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        is_current = _as_bool(item.get("isCurrent"))
        out.append(
            {
                "projecttitle": _clamp(_as_str(item.get("projecttitle")), 100),
                "startDate": _normalize_start_date_with_default(item.get("startDate")),
                "endDate": _normalize_end_date_with_default(item.get("endDate"), is_current),
                "projectdescription": _format_bullets(item.get("projectdescription"), 500),
                "skillstack": _sanitize_skillstack(item.get("skillstack"), warnings),
                "isCurrent": is_current,
            }
        )
    return out


def _sanitize_technical_skills(raw: Any, warnings: List[str]) -> List[Dict[str, Any]]:
    """Normalize ``technicalskills``; drop categories with an empty ``skillList``.

    Every skill tag is sanitized against the frontend tag validation regex
    (invalid/compound tags are split into valid smaller tags), capitalized
    (first letter uppercase, internal camelCase/acronyms preserved) and
    deduplicated case-insensitively.
    """
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        category = _clamp(_as_str(item.get("category")), 100)
        raw_list = item.get("skillList")
        raw_items = raw_list if isinstance(raw_list, list) else ([raw_list] if raw_list else [])
        skills: List[str] = []
        seen: set = set()
        for entry in raw_items:
            for fragment in _split_skill_fragments(entry):
                tag = _capitalize_skill(fragment)
                key = tag.lower()
                if key not in seen:
                    seen.add(key)
                    skills.append(tag)
        if not skills:
            # The frontend renders skillList.length, so empty lists must be dropped.
            warnings.append(
                f"Dropped technical-skills category {category or '(unnamed)'} because its "
                "skillList was empty."
            )
            continue
        out.append({"category": category or "General", "skillList": skills})
    return out


def _sanitize_responsibilities(raw: Any) -> List[Dict[str, Any]]:
    """Normalize ``responsibilities`` entries (dates, bullet formatting, clamps)."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        is_current = _as_bool(item.get("isCurrent"))
        out.append(
            {
                "position": _clamp(_as_str(item.get("position")), 100),
                "startDate": _normalize_start_date_with_default(item.get("startDate")),
                "organisation": _clamp(_as_str(item.get("organisation")), 100),
                "endDate": _normalize_end_date_with_default(item.get("endDate"), is_current),
                "posdescription": _format_bullets(item.get("posdescription"), 1000),
                "isCurrent": is_current,
            }
        )
    return out


def _sanitize_achievements(raw: Any) -> List[Dict[str, Any]]:
    """Normalize ``achievementsandcertifications`` entries (clamped, no nulls)."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        out.append(
            {
                "achtitle": _clamp(_as_str(item.get("achtitle")), 150),
                "achdesc": _clamp(_as_str(item.get("achdesc")), 300),
            }
        )
    return out


def sanitize_resume_draft(raw: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Deterministically normalize a model-produced draft to the frontend schema.

    Guarantees:

    - all 20 top-level keys of :data:`TOP_LEVEL_KEYS` exist, in order, with exact
      casing and zero ``None``/``null`` values (missing values become ``""`` or ``[]``);
    - dates are ``YYYY-MM-DD`` or ``"Present"`` (``YYYY-MM`` becomes ``YYYY-MM-01``,
      month names and year-only values are expanded, invalid values fall back to
      ``""``; an empty end date of a current entry becomes ``"Present"``);
    - ``jobdescription``/``posdescription`` bullets are ``"\\n– "``-separated and
      clamped to 1000 chars, ``projectdescription`` to 500, ``achdesc`` to 300;
    - Garud default-date rule: a null/empty start (or single) date is
      auto-filled with the current date; a null/empty end date becomes
      ``"Present"`` when the entry is marked current, otherwise the current
      date (invalid NON-EMPTY values still blank out for manual correction);
    - every project ``skillstack`` is capped at 5 valid tags of <= 25 chars
      each, and every ``skillstack``/``skillList`` tag is sanitized against
      the frontend tag validation regex — invalid/compound tags (disallowed
      separators, over-long compound strings) are split into valid smaller
      tags, capitalized (first letter uppercase, internal camelCase/acronyms
      preserved, e.g. ``fastAPI`` -> ``FastAPI``) and deduplicated
      case-insensitively;
    - ``technicalskills`` entries with an empty ``skillList`` are dropped so the
      frontend ``PagePreview`` never crashes on ``.length``;
    - legacy ``"Suggested Skills [VERIFY]"`` categories are stripped out of
      ``technicalskills`` entirely and their skills are routed into the
      normalized ``suggested_skill_groups`` staging pool (excluding any skill
      already present case-insensitively in the CV) so the previewed CV stays
      100% clean and verified.

    Returns ``(draft, warnings, suggested_skill_groups)`` — the sanitized
    draft, human-readable transparency ``warnings`` (``[VERIFY]`` bullet
    claims, invalid contact fields, missing required personal fields) and the
    semantically categorized suggested-skill groups for interactive review.
    """
    warnings: List[str] = []
    source = raw if isinstance(raw, dict) else {}
    if not isinstance(raw, dict):
        warnings.append(
            "The model did not return a JSON object; an empty draft skeleton was returned."
        )

    draft: Dict[str, Any] = {}
    for key, limit in _SCALAR_FIELD_LIMITS:
        draft[key] = _clamp(_as_str(source.get(key)), limit)
    draft["education"] = _sanitize_education(source.get("education"))
    draft["experiences"] = _sanitize_experiences(source.get("experiences"))
    draft["projects"] = _sanitize_projects(source.get("projects"), warnings)
    draft["technicalskills"] = _sanitize_technical_skills(source.get("technicalskills"), warnings)
    draft["responsibilities"] = _sanitize_responsibilities(source.get("responsibilities"))
    draft["achievementsandcertifications"] = _sanitize_achievements(
        source.get("achievementsandcertifications")
    )

    # Progressive staging: legacy "Suggested Skills [VERIFY]" categories never
    # reach the CV — their skills are routed into suggested_skill_groups and
    # normalized/deduplicated against the verified technicalskills stack.
    draft["technicalskills"], legacy_staged = _extract_legacy_suggested_skills(
        draft["technicalskills"]
    )
    cv_skill_keys = {
        skill.strip().lower()
        for category in draft["technicalskills"]
        for skill in category["skillList"]
    }
    suggested_groups = _build_suggested_groups(
        source.get("suggested_skill_groups"), legacy_staged, cv_skill_keys
    )

    # Re-order/trim to exactly the 20 contract keys (defensive; unknown extras are dropped).
    draft = {key: draft.get(key) for key in TOP_LEVEL_KEYS}

    if draft["phone"] and not _PHONE_RE.match(draft["phone"]):
        warnings.append(
            "'phone' does not match the required pattern ^\\+?[0-9\\s\\-]{10,15}$; "
            "please correct it manually."
        )
    if draft["email"] and not _EMAIL_RE.match(draft["email"]):
        warnings.append("'email' does not look like a valid email address; please correct it manually.")
    # Phase 1 — the OPTIONAL organisational email gets the same strict check
    # (empty stays silent; a malformed non-empty value warns).
    if draft["organisationalEmail"] and not _EMAIL_RE.match(draft["organisationalEmail"]):
        warnings.append(
            "'organisationalEmail' does not look like a valid email address; please correct it manually."
        )
    for field in REQUIRED_PERSONAL_FIELDS:
        if not draft[field]:
            warnings.append(
                f"Required field '{field}' is empty — it was not found in the resume text; "
                "please fill it in manually."
            )

    verify_hits = json.dumps(draft, ensure_ascii=False).count(VERIFY_TAG)
    if verify_hits:
        warnings.append(
            f"{verify_hits} item(s) are tagged {VERIFY_TAG} (inferred claims "
            "not present in the original resume) — review and confirm them before submitting."
        )

    return draft, warnings, suggested_groups


# ---------------------------------------------------------------------------
# Prompt construction (anti-hallucination, source-grounded tailoring)
# ---------------------------------------------------------------------------

_MAX_RESUME_TEXT_CHARS = 12000
# Purification — payload hardening: the raw JD is whitespace-normalized and
# cleanly truncated at JD_PROMPT_MAX_CHARS (5,000 — inside the 4,500-6,000
# character safe band) BEFORE it joins a prompt, so an oversized dense-JD
# payload can never make an upstream gateway drop the request with a raw
# 502 Bad Gateway.
JD_PROMPT_MAX_CHARS = 5000


def _normalize_whitespace(text: Any) -> str:
    """Collapse every whitespace run (newlines/tabs/multiple spaces) to one."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _compact_jd_text(text: Any, ceiling: int = JD_PROMPT_MAX_CHARS) -> str:
    """Normalize + cleanly truncate raw JD input for prompt payloads.

    Whitespace is normalized FIRST (dense multi-track JDs arrive with heavy
    blank-line runs that inflate the payload and can earn gateway 502s), then
    the text is cut at the safe character ceiling on a CLEAN boundary — the
    last sentence terminator when it lands late enough (>= 70% of the
    ceiling), else the last word boundary — so the model never receives a
    half word.
    """
    normalized = _normalize_whitespace(text)
    if len(normalized) <= ceiling:
        return normalized
    cut = normalized[:ceiling]
    for separator in (". ", "; ", "! ", "? "):
        index = cut.rfind(separator)
        if index >= int(ceiling * 0.7):
            return cut[: index + 1].rstrip()
    index = cut.rfind(" ")
    if index >= int(ceiling * 0.7):
        cut = cut[:index]
    return cut.rstrip()


def _compact_prompt(text: str) -> str:
    """Light prompt compaction: collapse 3+ blank-line runs and strip trailing
    whitespace per line. Purely cosmetic byte reduction — the schema/rules
    text itself is never altered."""
    collapsed = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return "\n".join(line.rstrip() for line in collapsed.split("\n")).strip()

RESUME_DRAFT_JSON_SCHEMA = """
You must respond with a single JSON object (and nothing else) that uses EXACTLY
these 20 top-level keys with this exact casing:

{
  "firstname": string, "lastname": string, "currRole": string, "currOrg": string,
  "phone": string, "altphone": string, "email": string,
  "organisationalEmail": string, "github": string,
  "linkedin": string, "city": string, "state": string, "country": string,
  "postalcode": string,
  "education": [
    {"organisation": string, "startDate": "YYYY-MM-DD",
     "endDate": "YYYY-MM-DD" or "Present", "degree": string, "studyboard": string,
     "cgpa": "0.00"-"10.00" numeric string or "", "isCurrent": boolean,
     "edudescription": string}
  ],
  "experiences": [
    {"jobtitle": string, "startDate": "YYYY-MM-DD", "jobstate": string,
     "employer": string, "endDate": "YYYY-MM-DD" or "Present", "jobcity": string,
     "jobdescription": string, "isCurrent": boolean}
  ],
  "projects": [
    {"projecttitle": string, "startDate": "YYYY-MM-DD",
     "endDate": "YYYY-MM-DD" or "Present", "projectdescription": string,
     "skillstack": [at most 5 strings, each at most 25 chars], "isCurrent": boolean}
  ],
  "technicalskills": [
    {"category": string, "skillList": [non-empty array, each string at most 25 chars]}
  ],
  "responsibilities": [
    {"position": string, "startDate": "YYYY-MM-DD", "organisation": string,
     "endDate": "YYYY-MM-DD" or "Present", "posdescription": string, "isCurrent": boolean}
  ],
  "achievementsandcertifications": [
    {"achtitle": string, "achdesc": string}
  ]
}

Hard output rules:
- NEVER emit null. Use "" for any value you cannot ground in the resume text.
- NEVER invent employers, degrees, institutions, GPAs/CGPAs, dates, phone numbers,
  emails or URLs that are not present in the resume text.
- Dates must be "YYYY-MM-DD" (use "-01" when only a month is known) or "Present"
  when the entry is current (isCurrent: true).
- jobdescription, projectdescription and posdescription are bullet lists: each bullet
  on its own line, lines separated by a newline followed by the en-dash "– ".
- Every technicalskills.skillList must be non-empty; group skills under clean category
  names such as "Languages", "Frameworks & Libraries", "Tools & Platforms", "Databases",
  "Cloud & DevOps".
- NEVER create a technicalskills category whose name contains "[VERIFY]" or the words
  "Suggested Skills", and never add skills to technicalskills that are not evidenced in
  the resume text — unverified suggestions are staged for review separately.
- Every project skillstack entry must match ^[\\p{L}0-9\\s+#./-]+$ and be at most 25
  characters; keep at most 5 entries.
"""


def _build_system_prompt(mode: str) -> str:
    """Mode-aware system prompt: ``"initial"`` (Iteration 1) or ``"refine"`` (2+)."""
    if mode == "refine":
        return _compact_prompt(
            "You are VyaparDock's resume drafting engine in ITERATIVE REFINEMENT mode. You "
            "evolve an existing resume JSON for the Create_Resume form.\n"
            + RESUME_DRAFT_JSON_SCHEMA
            + "\nProgressive state continuity rules (STRICT):\n"
            "- The CURRENT DRAFT is the SOLE AUTHORITATIVE STATE. It already contains every "
            "user edit, accepted skill and prior refinement — treat it as canonical.\n"
            "- Evolve the current draft MONOTONICALLY: apply the refinement instruction "
            "surgically and keep every field, bullet, skill and entry intact unless the "
            "instruction explicitly targets it.\n"
            "- NEVER revert, overwrite or undo content back to the original resume text, and "
            "never remove user-accepted skills from technicalskills.\n"
            "- If an ORIGINAL RESUME TEXT is provided, use it strictly as read-only background "
            "for fact verification — never as a source that replaces current-draft progress.\n"
            "- Do not add skills to technicalskills that are not already present in the "
            "current draft unless the refinement instruction explicitly asks for them.\n"
            "- MANUAL-ONLY RULE (STRICT): NEVER add, create or auto-insert skills from the "
            "MISSING SKILLS / missing keywords list — not even when the refinement instruction "
            "asks you to. Missing keywords and skills must be added by the USER manually (or "
            "explicitly accepted from the review staging pool); your job is to leave technicalskills "
            "exactly as the current draft has it unless the user already added the skill themselves.\n"
            f"- Tag a bullet with {VERIFY_TAG} only when it implies a genuinely inferred claim "
            "supported by neither the current draft nor the resume text.\n"
            "- Respond with ONLY the JSON object. No markdown fences, no commentary."
        )
    return _compact_prompt(
        "You are VyaparDock's resume drafting engine. You turn raw resume text into a "
        "strictly source-grounded, job-tailored resume JSON for the Create_Resume form.\n"
        + RESUME_DRAFT_JSON_SCHEMA
        + "\nAnti-hallucination rules:\n"
        "- Every personal detail, education entry, employer, project, position of "
        "responsibility and achievement MUST come from the provided RESUME TEXT. "
        'If a fact is not there, use "".\n'
        "- You MAY rewrite bullet points with strong action verbs and align the wording "
        "with the JOB DESCRIPTION, but you MUST NOT add facts, metrics, tools or outcomes "
        "that are not supported by the resume text.\n"
        "- The MISSING SKILLS list is NOT part of the resume: NEVER add those skills to "
        'technicalskills and NEVER create any category containing "[VERIFY]" or the words '
        "'Suggested Skills — they are surfaced to the user separately as review suggestions.\n"
        f"- Any bullet that implies a fact beyond the resume text must end with the tag {VERIFY_TAG}.\n"
        "- Respond with ONLY the JSON object. No markdown fences, no commentary."
    )


def _build_initial_user_prompt(request: ResumeDraftRequest) -> str:
    matched = ", ".join(request.matched_skills) or "(none)"
    missing = ", ".join(request.missing_skills) or "(none)"
    resume_text = (request.resume_text or "")[:_MAX_RESUME_TEXT_CHARS]
    jd = _compact_jd_text(request.job_description)
    return (
        f"TARGET JOB TITLE: {request.job_title or '(not provided)'}\n\n"
        f"JOB DESCRIPTION:\n{jd}\n\n"
        f"MATCHED SKILLS (present in both resume and JD): {matched}\n\n"
        f"MISSING SKILLS (in the JD but not in the resume): {missing}\n\n"
        f"RESUME TEXT (the only source of truth for facts):\n{resume_text}\n\n"
        "TASK: Build the initial resume draft JSON exactly per the schema in the system prompt.\n"
        "- Extract firstname, lastname, phone, altphone, email, organisationalEmail, github, "
        "linkedin, city, state, country and postalcode strictly from the resume text "
        "(organisationalEmail is the candidate's organisation/institution email when present; "
        "otherwise \"\").\n"
        "- currRole: the target job title when provided, otherwise the candidate's latest role.\n"
        '- currOrg: the candidate\'s current organisation/university, or "Open to Opportunities" '
        "when not currently employed.\n"
        "- Organise the MATCHED SKILLS (plus any other skills genuinely evidenced in the resume "
        "text) into clean technicalskills categories. Do NOT put any of the MISSING SKILLS into "
        "technicalskills — they are staged for user review separately.\n"
        "- Rewrite experience / project / responsibility bullets with strong action verbs aligned "
        'with the JD while staying truthful to the resume text; separate bullets with newline + "– ".\n'
    )


def _build_refinement_user_prompt(request: ResumeDraftRequest) -> str:
    current = json.dumps(request.current_draft, ensure_ascii=False, indent=2)
    instruction = (request.refinement_instruction or "").strip() or (
        "Polish the draft: keep it schema-valid and grounded, and improve the bullet phrasing."
    )
    resume_text = (request.resume_text or "")[:_MAX_RESUME_TEXT_CHARS]
    jd = _compact_jd_text(request.job_description)
    if resume_text.strip():
        background = (
            "ORIGINAL RESUME TEXT (read-only background for fact verification ONLY — the "
            "current draft above remains the sole authoritative state):\n"
            f"{resume_text}"
        )
    else:
        background = (
            "ORIGINAL RESUME TEXT: not provided for this turn — the current draft above is "
            "your only source of facts."
        )
    return (
        f"REFINEMENT INSTRUCTION: {instruction}\n\n"
        "CURRENT DRAFT (SOLE AUTHORITATIVE STATE — contains all user edits, accepted skills "
        "and prior refinements; evolve it monotonically and preserve everything unless the "
        "instruction targets it):\n"
        f"{current}\n\n"
        f"JOB DESCRIPTION:\n{jd}\n\n"
        f"{background}\n\n"
        "TASK: Return the FULL updated draft JSON (all 20 keys) with the instruction applied "
        "surgically to the current draft. Do not remove or change fields, skills or bullets "
        "unless the instruction requires it, and never introduce facts that are not supported "
        f"by the current draft or the resume text (tag genuinely inferred claims with {VERIFY_TAG})."
    )


# ---------------------------------------------------------------------------
# NVIDIA NIM client & generation entry point
# ---------------------------------------------------------------------------


def _create_nim_client() -> Any:
    """Create an OpenAI-compatible client pointing at the NVIDIA NIM endpoint.

    Raises :class:`ResumeGeneratorConfigError` (mapped to HTTP 503 by ``main.py``)
    when the ``openai`` SDK is missing or ``NVIDIA_API_KEY`` is not configured.
    """
    if OpenAI is None:
        raise ResumeGeneratorConfigError(
            "The 'openai' package is not installed in the backend environment; "
            "install it with `pip install -r requirements.txt`."
        )
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        raise ResumeGeneratorConfigError(
            "NVIDIA_API_KEY is not set. Add it to the environment or .env file before "
            "calling POST /generate-resume-draft."
        )
    base_url = (os.getenv("NVIDIA_BASE_URL") or DEFAULT_NVIDIA_BASE_URL).strip() or DEFAULT_NVIDIA_BASE_URL
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=_nim_timeout_seconds(),
        max_retries=NIM_MAX_RETRIES,
    )


def _nim_timeout_seconds() -> float:
    """Per-request NIM timeout in seconds — env-overridable, clamped to <= 25s.

    Malformed or non-positive values fall back to :data:`NIM_TIMEOUT_SECONDS`;
    values above :data:`NIM_TIMEOUT_MAX_SECONDS` are clamped down so a stray
    env value can never reintroduce multi-minute stalls on dense JDs.
    """
    raw = (os.getenv("NIM_TIMEOUT_SECONDS") or "").strip()
    if not raw:
        return NIM_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return NIM_TIMEOUT_SECONDS
    if value <= 0:
        return NIM_TIMEOUT_SECONDS
    return min(value, NIM_TIMEOUT_MAX_SECONDS)


def _nim_failure_hint(exc: Exception) -> str:
    """Clean, timeout-aware upstream-failure text for the 503/502 mapping."""
    if isinstance(exc, _GarudEmptyResponseError):
        return "The model returned an empty response (no content / missing choices)."
    if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
        return (
            f"The AI provider timed out (limit {NIM_TIMEOUT_SECONDS:.0f}s per attempt) "
            "while processing this job description — please retry."
        )
    return str(exc)


# ---------------------------------------------------------------------------
# Purification — multi-provider Garud cascade for dense JDs / shared networks
# ---------------------------------------------------------------------------
# Dense multi-track JDs on shared campus NAT IPs intermittently earn a raw
# 502 Bad Gateway, a throttled 429, a gateway timeout or an EMPTY completion
# from the upstream provider. EVERY Garud provider call therefore rides
# ``_garud_chat_completion``: up to 3 attempts with PROGRESSIVE per-request
# timeouts (20s -> 35s -> 45s), JITTERED backoff (0.8s / 1.6s bases) and a
# provider/model CASCADE — each retryable failure moves to the NEXT endpoint
# (primary model -> NVIDIA fallback model -> any configured OpenRouter/Groq/
# Gemini provider) instead of hammering the same dead one. Empty/whitespace
# completions and missing ``choices`` are treated as retryable failures too.
# Every attempt logs "[garud] attempt N/3 ..."; total gateway-class exhaustion
# raises :class:`GarudGatewayOverloadedError` (clean HTTP 503), while
# non-retryable errors (400/401/...) still fail fast.
GARUD_RETRY_TIMEOUTS: Tuple[float, ...] = (20.0, 35.0, 45.0)
# Jittered backoff bases — the jitter band keeps concurrent students behind
# the same throttled gateway from retrying in lockstep.
GARUD_RETRY_BACKOFFS: Tuple[float, ...] = (0.8, 1.6)
GARUD_RETRY_JITTER: Tuple[float, float] = (0.85, 1.15)
# 502 Bad Gateway IS retryable: the cascade must move to the next
# model/provider instead of dead-ending on a flaky gateway.
GARUD_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
GARUD_GATEWAY_OVERLOADED_MESSAGE = (
    "AI gateway temporarily overloaded on this network. Please retry in a few seconds."
)

# Optional secondary AI providers — the multi-provider cascade. When the
# primary NVIDIA gateway fails in a gateway-class way, Garud cycles through
# EVERY provider whose key is present in .env (OpenRouter -> Groq -> Gemini,
# each over its own OpenAI-compatible endpoint). Unconfigured providers are
# simply skipped, so a NVIDIA-only deployment behaves exactly as before.
GARUD_PROVIDER_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "key_env": "OPENROUTER_API_KEY",
        "base_env": "OPENROUTER_BASE_URL",
        "default_base": "https://openrouter.ai/api/v1",
        "model_env": "OPENROUTER_MODEL",
        "default_model": "meta-llama/llama-3.3-70b-instruct",
    },
    {
        "key_env": "GROQ_API_KEY",
        "base_env": "GROQ_BASE_URL",
        "default_base": "https://api.groq.com/openai/v1",
        "model_env": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile",
    },
    {
        "key_env": "GEMINI_API_KEY",
        "base_env": "GEMINI_BASE_URL",
        "default_base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-2.0-flash",
    },
)


class _GarudEmptyResponseError(RuntimeError):
    """Internal sentinel: a completion carried no usable content (empty or
    whitespace-only body, or missing ``choices``). Always retryable — the
    cascade moves to the next model/provider instead of failing or hammering
    the same dead endpoint."""


def _is_retryable_garud_error(exc: Exception) -> bool:
    """Timeouts + empty responses + HTTP 429/502/503/504 are retryable;
    other errors (400/401/...) fail fast."""
    if isinstance(exc, _GarudEmptyResponseError):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name or "timed out" in str(exc).lower():
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in GARUD_RETRYABLE_STATUSES


def _jittered_backoff(base_seconds: float) -> float:
    """Jitter a backoff base so concurrent students never retry in lockstep."""
    low, high = GARUD_RETRY_JITTER
    return round(base_seconds * random.uniform(low, high), 2)


def _completion_content(completion: Any) -> str:
    """Extract ``choices[0].message.content`` (empty string when missing)."""
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return ""
    return str(getattr(getattr(choices[0], "message", None), "content", "") or "")


def _garud_chat_completion(
    client: Any,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = RESUME_MAX_TOKENS,
    chain: List[Tuple[Any, str]] | None = None,
) -> Any:
    """Cascade-retry wrapper around ONE Garud chat-completions call.

    ``chain`` is the ordered ``[(client, model)]`` endpoint cascade built by
    :func:`_garud_chain_for` (primary model -> NVIDIA fallback -> any
    configured OpenRouter/Groq/Gemini provider). When ``chain`` is omitted the
    legacy single-client behaviour applies (primary model, then the NVIDIA
    fallback model) — the test seam used by the Step 22/23 suites.

    Each attempt uses the next endpoint in the cascade (a dead endpoint is
    NEVER hammered twice in a row while a fresh one remains) with the
    progressive per-request timeout schedule and a short JITTERED backoff.
    An empty/whitespace completion or missing ``choices`` counts as a
    retryable failure and also moves to the next endpoint. Returns the first
    successful completion; raises :class:`GarudGatewayOverloadedError`
    (clean HTTP 503) ONLY after every attempt failed with gateway-class
    errors, or :class:`ResumeGeneratorUpstreamError` (HTTP 502) when a
    non-retryable error (400/401/...) ended the cascade — both carrying the
    full attempt history.
    """
    if chain:
        endpoints = [(endpoint_client, endpoint_model) for endpoint_client, endpoint_model in chain]
    else:
        primary_model = _resume_model_name()
        fallback_model = _fallback_model_name()
        endpoints = [(client, primary_model)]
        if fallback_model and fallback_model != primary_model:
            endpoints.append((client, fallback_model))
    total_attempts = len(GARUD_RETRY_TIMEOUTS)
    # A short cascade still gets the full progressive-timeout budget: the
    # last endpoint gets the remaining attempts (never an empty slot).
    while len(endpoints) < total_attempts:
        endpoints.append(endpoints[-1] if endpoints else (client, _resume_model_name()))
    attempt_log: List[str] = []
    last_exc: Exception | None = None
    non_retryable_failure = False
    for attempt in range(1, total_attempts + 1):
        timeout_s = GARUD_RETRY_TIMEOUTS[attempt - 1]
        attempt_client, attempt_model = endpoints[attempt - 1]
        try:
            completion = attempt_client.chat.completions.create(
                **_nim_create_kwargs(attempt_model, messages, max_tokens=max_tokens),
                timeout=timeout_s,
            )
            if not _completion_content(completion).strip():
                # Empty-response guard: a throttled/free-tier endpoint can
                # answer 200 OK with an empty body — never accept it, move
                # to the next endpoint instead of failing downstream.
                raise _GarudEmptyResponseError(
                    "The model returned an empty response."
                )
            if attempt > 1:
                print(
                    f"[garud] attempt {attempt}/{total_attempts} succeeded on '{attempt_model}'."
                )
            return completion
        except Exception as exc:  # mapped to a structured 503/502 below
            last_exc = exc
            retryable = _is_retryable_garud_error(exc)
            timed_out = (
                "timeout" in type(exc).__name__.lower()
                or "timed out" in str(exc).lower()
            )
            empty_response = isinstance(exc, _GarudEmptyResponseError)
            attempt_log.append(
                f"attempt {attempt}/{total_attempts} ({attempt_model}, {timeout_s:.0f}s budget): "
                f"{_nim_failure_hint(exc)}"
            )
            if not retryable or attempt >= total_attempts:
                non_retryable_failure = not retryable
                break
            backoff_s = _jittered_backoff(
                GARUD_RETRY_BACKOFFS[min(attempt - 1, len(GARUD_RETRY_BACKOFFS) - 1)]
            )
            if timed_out:
                print(
                    f"[garud] attempt {attempt}/{total_attempts} timed out after {timeout_s:.0f}s, "
                    f"retrying in {backoff_s:.2f}s..."
                )
            elif empty_response:
                print(
                    f"[garud] attempt {attempt}/{total_attempts} returned an empty response, "
                    f"moving to the next model — retrying in {backoff_s:.2f}s..."
                )
            else:
                print(
                    f"[garud] attempt {attempt}/{total_attempts} hit a retryable upstream status "
                    f"(cycling to the next model), retrying in {backoff_s:.2f}s..."
                )
            time.sleep(backoff_s)
    used_attempts = len(attempt_log)
    schedule = " -> ".join(f"{t:.0f}s" for t in GARUD_RETRY_TIMEOUTS)
    history = " | ".join(attempt_log)
    if non_retryable_failure:
        raise ResumeGeneratorUpstreamError(
            f"Garud AI processing failed after {used_attempts} attempt(s) "
            f"({schedule} progressive timeouts): {history}. "
            "Your JD and draft are safe — please retry, or try a shorter JD if this persists."
        ) from last_exc
    raise GarudGatewayOverloadedError(
        f"{GARUD_GATEWAY_OVERLOADED_MESSAGE} Garud exhausted {used_attempts} attempts "
        f"({schedule} progressive timeouts): {history}. "
        "Your JD and draft are safe — nothing was lost."
    ) from last_exc


def _resume_model_name() -> str:
    return (os.getenv("NVIDIA_RESUME_MODEL") or DEFAULT_NVIDIA_MODEL).strip() or DEFAULT_NVIDIA_MODEL


def _fallback_model_name() -> str:
    """Model retried automatically when the primary model errors upstream."""
    return (
        os.getenv("NVIDIA_FALLBACK_MODEL") or DEFAULT_FALLBACK_NVIDIA_MODEL
    ).strip() or DEFAULT_FALLBACK_NVIDIA_MODEL


def _garud_chain_for(primary_client: Any) -> List[Tuple[Any, str]]:
    """Build the ordered ``[(client, model)]`` cascade for one request.

    Order: the NVIDIA primary model -> the NVIDIA fallback model (when it
    differs) -> EVERY secondary provider whose key is configured in the
    environment (OpenRouter -> Groq -> Gemini, each over its own
    OpenAI-compatible endpoint and ``*_MODEL`` override). Providers without a
    key are skipped, so a NVIDIA-only deployment yields exactly the legacy
    two-model chain. A retryable failure on one endpoint moves to the NEXT
    endpoint — the cascade never keeps hammering the same dead one.
    """
    primary_model = _resume_model_name()
    chain: List[Tuple[Any, str]] = [(primary_client, primary_model)]
    fallback_model = _fallback_model_name()
    if fallback_model and fallback_model != primary_model:
        chain.append((primary_client, fallback_model))
    seen_models = {model for _client, model in chain}
    for spec in GARUD_PROVIDER_SPECS:
        api_key = (os.getenv(spec["key_env"]) or "").strip()
        if not api_key:
            continue
        model = (
            (os.getenv(spec["model_env"]) or "").strip() or spec["default_model"]
        )
        if model in seen_models:
            continue
        base_url = (
            (os.getenv(spec["base_env"]) or "").strip() or spec["default_base"]
        )
        provider_client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=_nim_timeout_seconds(),
            max_retries=NIM_MAX_RETRIES,
        )
        chain.append((provider_client, model))
        seen_models.add(model)
    return chain


# One-shot stricter-JSON reminder appended when the model's first completion
# could not be parsed (markdown fences / leading-trailing prose already get
# stripped by ``_extract_json_object`` before this fires).
GARUD_JSON_STRICT_REMINDER = (
    "Your previous response could not be parsed as JSON. Respond again with "
    "ONLY a single valid JSON object — no markdown fences, no prose before or "
    "after, no trailing commas, no comments. Follow the exact schema from the "
    "system prompt."
)


def _garud_json_completion(
    client: Any,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int = RESUME_MAX_TOKENS,
    chain: List[Tuple[Any, str]] | None = None,
) -> Dict[str, Any]:
    """Cascade completion + JSON extraction + ONE stricter-JSON retry.

    Runs :func:`_garud_chat_completion` (empty-response guarded), extracts
    the content and parses it with the fence/prose-tolerant
    :func:`_extract_json_object`. When parsing fails, the call is retried
    EXACTLY ONCE with the stricter JSON reminder appended (the bad completion
    rides back as an ``assistant`` turn), then re-parsed. A second parse
    failure raises the plain :class:`ResumeGeneratorUpstreamError` (HTTP 502
    — unparseable output, NOT a gateway failure).
    """
    completion = _garud_chat_completion(
        client, messages, max_tokens=max_tokens, chain=chain
    )
    content = _completion_content(completion)
    try:
        return _extract_json_object(content)
    except ResumeGeneratorUpstreamError as parse_exc:
        print(
            "[garud] JSON parse failed — retrying once with a stricter JSON reminder..."
        )
        reminder_messages = list(messages) + [
            {"role": "assistant", "content": content or ""},
            {"role": "user", "content": GARUD_JSON_STRICT_REMINDER},
        ]
        retry_completion = _garud_chat_completion(
            client, reminder_messages, max_tokens=max_tokens, chain=chain
        )
        retry_content = _completion_content(retry_completion)
        return _extract_json_object(retry_content)


def _is_qwen_model(model: str) -> bool:
    """True when the model id refers to a Qwen-family NIM deployment.

    Qwen chat models served on NIM return ``choices[0].message.content = None``
    unless thinking is explicitly disabled via the ``chat_template_kwargs``
    extra body, so we opt out of thinking for them (see ``_nim_create_kwargs``).
    """
    return "qwen" in model.lower()


def _nim_create_kwargs(
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = RESUME_MAX_TOKENS,
) -> Dict[str, Any]:
    """Build the ``chat.completions.create`` kwargs for one model attempt.

    Qwen models additionally get ``extra_body={"chat_template_kwargs":
    {"enable_thinking": False}}`` so the completion always carries a non-None
    ``message.content``; the fallback (Gemma) path omits ``extra_body`` because
    NIM rejects the Qwen-only chat-template kwarg for non-Qwen models.

    ``max_tokens`` is parameterized (Purification): callers whose expected
    output is small (e.g. the QuickCraft auto-select id-only JSON) pass a
    dedicated cap so a dense JD can never balloon the completion into a
    truncated-JSON / multi-minute generation.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": RESUME_TEMPERATURE,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if _is_qwen_model(model):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return kwargs


def _extract_json_object(content: str) -> Dict[str, Any]:
    """Parse the model completion into a JSON dict, tolerating markdown fences.

    Raises :class:`ResumeGeneratorUpstreamError` (mapped to HTTP 502 by ``main.py``)
    when the output cannot be parsed.
    """
    text = (content or "").strip()
    if not text:
        raise ResumeGeneratorUpstreamError("The model returned an empty response.")
    candidate = text
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"```\s*$", "", candidate)
    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError as exc:
                raise ResumeGeneratorUpstreamError(
                    f"Could not parse the model output as JSON: {exc}"
                ) from exc
        else:
            raise ResumeGeneratorUpstreamError("Could not find a JSON object in the model output.")
    if not isinstance(parsed, dict):
        raise ResumeGeneratorUpstreamError(
            f"Expected a JSON object from the model, got {type(parsed).__name__}."
        )
    return parsed


def _iteration_number(request: ResumeDraftRequest) -> int:
    """1 for the initial draft; incremented on each refinement turn."""
    if request.current_draft is None:
        return 1
    previous = request.current_draft.get("iteration") if isinstance(request.current_draft, dict) else None
    try:
        return int(previous) + 1
    except (TypeError, ValueError):
        return 2


def _stage_initial_missing_skills(
    draft: Dict[str, Any],
    suggested_groups: List[Dict[str, Any]],
    missing_skills: List[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Iteration-1 contract: missing skills never touch the CV.

    Strips any unverified ``request.missing_skills`` the model leaked into
    ``draft.technicalskills`` (case-insensitive exact match, empty categories
    dropped) and stages them — together with the sanitizer-produced groups —
    into semantically categorized ``suggested_skill_groups`` for interactive
    review in the Garud popover.
    """
    missing_keys = {
        _clean_skill_text(skill).lower() for skill in missing_skills or [] if _clean_skill_text(skill)
    }
    if missing_keys:
        kept: List[Dict[str, Any]] = []
        for category in draft["technicalskills"]:
            skills = [
                skill
                for skill in category["skillList"]
                if skill.strip().lower() not in missing_keys
            ]
            if skills:
                kept.append({"category": category["category"], "skillList": skills})
        draft["technicalskills"] = kept

    cv_skill_keys = {
        skill.strip().lower()
        for category in draft["technicalskills"]
        for skill in category["skillList"]
    }
    index = _make_group_index()
    for group in suggested_groups or []:
        for skill in group.get("skills", []):
            _add_skill_to_group_index(index, group.get("category", ""), skill)
    for raw_skill in missing_skills or []:
        clean = _clean_skill_text(raw_skill)
        if clean and clean.lower() not in cv_skill_keys:
            _add_skill_to_group_index(
                index, _semantic_category_for_skill(clean), clean
            )
    return draft, index[1]


def _enforce_monotonic_skill_preservation(
    old_draft: Any, new_draft: Dict[str, Any]
) -> Dict[str, Any]:
    """Monotonic evolution guarantee for refinement turns (Iteration 2+).

    Every skill present in ``current_draft``'s ``technicalskills`` — i.e. the
    user's verified stack plus anything they explicitly accepted from the
    staging pool — is re-injected into the refined draft (under its matching
    category, or a recreated one) when the model dropped it. Refinements can
    therefore only ever ADD skills, never silently remove user progress.
    """
    if not isinstance(old_draft, dict):
        return new_draft
    old_tech = old_draft.get("technicalskills")
    if not isinstance(old_tech, list):
        return new_draft

    old_index: Dict[str, Tuple[str, str]] = {}
    for category in old_tech:
        if not isinstance(category, dict):
            continue
        category_name = _as_str(category.get("category")) or "General"
        raw_skills = category.get("skillList")
        raw_skills = raw_skills if isinstance(raw_skills, list) else ([raw_skills] if raw_skills else [])
        for raw_skill in raw_skills:
            clean = _as_str(raw_skill)
            if clean:
                old_index.setdefault(clean.strip().lower(), (clean, category_name))

    present = {
        skill.strip().lower()
        for category in new_draft["technicalskills"]
        for skill in category["skillList"]
    }
    for key, (skill, category_name) in old_index.items():
        if key in present:
            continue
        target = next(
            (
                category
                for category in new_draft["technicalskills"]
                if category["category"].strip().lower() == category_name.lower()
            ),
            None,
        )
        if target is None:
            target = {"category": category_name, "skillList": []}
            new_draft["technicalskills"].append(target)
        if skill not in target["skillList"]:
            target["skillList"].append(skill)
    return new_draft


def _block_missing_skill_autoinsert(
    new_draft: Dict[str, Any],
    old_draft: Any,
    missing_skills: List[str],
) -> Dict[str, Any]:
    """Manual-only guardrail: the AI may never auto-insert missing-keyword skills.

    On refinement turns, any skill the model ADDS to ``technicalskills`` that
    is NOT already present in ``current_draft`` and that matches the request's
    ``missing_skills`` / missing keywords list is stripped (empty categories
    dropped). Missing keywords and skills must be added by the USER manually
    (or explicitly accepted from the staging pool) — Garud never creates,
    modifies or auto-inserts them.
    """
    missing_keys = {
        _clean_skill_text(skill).lower() for skill in missing_skills or [] if _clean_skill_text(skill)
    }
    if not missing_keys or not isinstance(old_draft, dict):
        return new_draft

    old_tech = old_draft.get("technicalskills")
    old_keys = {
        _clean_skill_text(skill).lower()
        for category in (old_tech if isinstance(old_tech, list) else [])
        if isinstance(category, dict)
        for skill in (
            category.get("skillList")
            if isinstance(category.get("skillList"), list)
            else []
        )
        if _as_str(skill)
    }

    kept: List[Dict[str, Any]] = []
    for category in new_draft["technicalskills"]:
        skills = [
            skill
            for skill in category["skillList"]
            if skill.strip().lower() not in missing_keys
            or skill.strip().lower() in old_keys
        ]
        if skills:
            kept.append({"category": category["category"], "skillList": skills})
    new_draft["technicalskills"] = kept
    return new_draft


def generate_resume_draft(request: ResumeDraftRequest) -> ResumeDraftResponse:
    """Generate or iteratively refine a source-grounded resume draft via NVIDIA NIM.

    Initial mode (``current_draft is None``) extracts every fact strictly from
    ``request.resume_text`` and stages unverified missing skills into
    ``suggested_skill_groups`` (never into ``draft.technicalskills``);
    refinement mode treats ``current_draft`` — the latest live form JSON — as
    the sole authoritative state, applies ``refinement_instruction``
    surgically, and deterministically preserves every prior skill. The raw
    model JSON is always passed through :func:`sanitize_resume_draft`.

    Purification — the call rides the full multi-provider cascade
    (``_garud_chain_for``: primary model -> NVIDIA fallback -> any configured
    OpenRouter/Groq/Gemini provider) with the empty-response guard, jittered
    0.8s/1.6s backoff and the one-shot stricter-JSON reminder. Total gateway
    exhaustion raises :class:`GarudGatewayOverloadedError`, which ``main.py``
    maps to a clean HTTP 503 ("AI gateway temporarily overloaded on this
    network. Please retry in a few seconds.") — never a raw 502/HTML
    traceback (draft synthesis is generative — no local fallback exists).
    """
    client = _create_nim_client()
    is_refinement = request.current_draft is not None
    user_prompt = (
        _build_refinement_user_prompt(request)
        if is_refinement
        else _build_initial_user_prompt(request)
    )
    messages = [
        {"role": "system", "content": _build_system_prompt("refine" if is_refinement else "initial")},
        {"role": "user", "content": user_prompt},
    ]
    # Purification — multi-provider cascade + empty-response guard + stricter-JSON retry.
    chain = _garud_chain_for(client)
    raw = _garud_json_completion(client, messages, max_tokens=RESUME_MAX_TOKENS, chain=chain)
    draft, warnings, suggested_groups = sanitize_resume_draft(raw)
    iteration = _iteration_number(request)

    if iteration == 1:
        # Iteration 1: guarantee zero premature CV injection — missing skills
        # are deterministically staged for interactive review, never printed.
        draft, suggested_groups = _stage_initial_missing_skills(
            draft, suggested_groups, request.missing_skills
        )
    else:
        # Manual-only guardrail: strip any missing-keyword skill the model
        # tried to auto-insert (only skills already present in current_draft
        # may survive), then re-inject any skill the model dropped so
        # refinements evolve monotonically.
        _block_missing_skill_autoinsert(draft, request.current_draft, request.missing_skills)
        _enforce_monotonic_skill_preservation(request.current_draft, draft)

    return ResumeDraftResponse(
        draft=draft,
        warnings=warnings,
        iteration=iteration,
        suggested_skill_groups=[SuggestedSkillGroup(**group) for group in suggested_groups],
    )
