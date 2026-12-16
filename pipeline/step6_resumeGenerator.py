"""Source-grounded AI resume draft generation via NVIDIA NIM.

This module powers ``POST /generate-resume-draft`` in ``main.py``. It sends
the raw resume text (extracted from the user's PDF by ``step1_pdfExtractor``
and re-exposed by ``/analyse`` as ``extracted_resume_text``) together with the
target job description to an NVIDIA NIM model
(``qwen/qwen4-35b-a3b`` by default, with automatic fallback to
``google/gemma-3-12b-it`` on upstream errors) through the
OpenAI-compatible chat completions endpoint, then runs a deterministic Python
post-sanitizer (:func:`sanitize_resume_draft`) that guarantees the returned
JSON matches the frontend ``Create_Resume`` form schema exactly: all 19
top-level keys present, exact casing, zero ``None``/``null`` values,
normalized dates, ``\\n– `` bullet separators, capped skill stacks, and
non-empty ``skillList`` arrays.

Two modes are supported:

- **Initial generation** (``current_draft is None``): every personal fact is
  extracted strictly from ``resume_text`` — the model is forbidden from
  inventing employers, degrees, GPAs, or dates. Relevant missing skills are
  placed in a ``"Suggested Skills [VERIFY]"`` category and inferred bullet
  claims are tagged ``[VERIFY]`` so the user can review them honestly.
- **Iterative refinement** (``current_draft`` + ``refinement_instruction``):
  the current draft is treated as the source of truth (preserving manual form
  edits) and the instruction is applied surgically while staying grounded in
  ``resume_text`` and the job description.

Dependencies: ``openai`` and ``python-dotenv`` (see ``requirements.txt``).

Environment variables:

- ``NVIDIA_API_KEY`` (required) — NVIDIA NIM API key.
- ``NVIDIA_BASE_URL`` (optional, default ``https://integrate.api.nvidia.com/v1``).
- ``NVIDIA_RESUME_MODEL`` (optional, default ``qwen/qwen4-35b-a3b``).
- ``NVIDIA_FALLBACK_MODEL`` (optional, default ``google/gemma-3-12b-it``) —
  retried automatically (without the Qwen ``enable_thinking`` extra body) when
  the primary model errors upstream.
"""

from __future__ import annotations

import json
import os
import re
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
    from .step5_schemas import ResumeDraftRequest, ResumeDraftResponse
else:
    from step5_schemas import ResumeDraftRequest, ResumeDraftResponse


DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_FALLBACK_NVIDIA_MODEL = "google/gemma-3-12b-it"
RESUME_TEMPERATURE = 0.2
RESUME_MAX_TOKENS = 3500

VERIFY_TAG = "[VERIFY]"
SUGGESTED_SKILLS_CATEGORY = "Suggested Skills [VERIFY]"

TOP_LEVEL_KEYS: Tuple[str, ...] = (
    "firstname",
    "lastname",
    "currRole",
    "currOrg",
    "phone",
    "altphone",
    "email",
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
"""The exact 19 top-level keys of the frontend Create_Resume draft schema."""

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
_SKILL_BAD_CHARS_RE = re.compile(r"[^\w\s#./+-]", re.UNICODE)
_BULLET_PREFIX_RE = re.compile(
    r"^[\s\u2022\u2023\u25aa\u25cf\u25e6\u2043\u2013\u2014\-*+>]+(?=\s|$)"
)
_CGPA_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


class ResumeGeneratorConfigError(RuntimeError):
    """The NVIDIA NIM client cannot be configured (missing API key / SDK). Maps to HTTP 503."""


class ResumeGeneratorUpstreamError(RuntimeError):
    """The upstream model call failed or its output was not parseable JSON. Maps to HTTP 502."""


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


def _sanitize_skillstack(value: Any, warnings: List[str]) -> List[str]:
    """Cap a project ``skillstack`` at 5 valid tags of <= 25 chars each."""
    raw_items = value if isinstance(value, list) else ([value] if value else [])
    if len(raw_items) > SKILLSTACK_MAX_ITEMS:
        warnings.append(
            f"A project skillstack had {len(raw_items)} tags; capped to "
            f"{SKILLSTACK_MAX_ITEMS} per the frontend schema."
        )
    items: List[str] = []
    for raw in raw_items:
        if len(items) >= SKILLSTACK_MAX_ITEMS:
            break
        tag = _clean_skill_text(raw)
        if tag and tag not in items:
            items.append(tag)
    return items


# ---------------------------------------------------------------------------
# Deterministic post-sanitizer: guarantee the frontend Create_Resume schema
# ---------------------------------------------------------------------------

_SCALAR_FIELD_LIMITS: Tuple[Tuple[str, int], ...] = (
    ("firstname", 50),
    ("lastname", 40),
    ("currRole", 100),
    ("currOrg", 40),
    ("phone", 20),
    ("altphone", 20),
    ("email", 100),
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
                "startDate": _normalize_date(item.get("startDate"), is_current),
                "endDate": _normalize_date(item.get("endDate"), is_current),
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
                "startDate": _normalize_date(item.get("startDate"), is_current),
                "jobstate": _clamp(_as_str(item.get("jobstate")), 56),
                "employer": _clamp(_as_str(item.get("employer")), 100),
                "endDate": _normalize_date(item.get("endDate"), is_current),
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
                "startDate": _normalize_date(item.get("startDate"), is_current),
                "endDate": _normalize_date(item.get("endDate"), is_current),
                "projectdescription": _format_bullets(item.get("projectdescription"), 500),
                "skillstack": _sanitize_skillstack(item.get("skillstack"), warnings),
                "isCurrent": is_current,
            }
        )
    return out


def _sanitize_technical_skills(raw: Any, warnings: List[str]) -> List[Dict[str, Any]]:
    """Normalize ``technicalskills``; drop categories with an empty ``skillList``."""
    out: List[Dict[str, Any]] = []
    for item in _as_list_of_dicts(raw):
        category = _clamp(_as_str(item.get("category")), 100)
        raw_list = item.get("skillList")
        raw_items = raw_list if isinstance(raw_list, list) else ([raw_list] if raw_list else [])
        skills: List[str] = []
        for entry in raw_items:
            tag = _clean_skill_text(entry)
            if tag and tag not in skills:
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
                "startDate": _normalize_date(item.get("startDate"), is_current),
                "organisation": _clamp(_as_str(item.get("organisation")), 100),
                "endDate": _normalize_date(item.get("endDate"), is_current),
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

    - all 19 top-level keys of :data:`TOP_LEVEL_KEYS` exist, in order, with exact
      casing and zero ``None``/``null`` values (missing values become ``""`` or ``[]``);
    - dates are ``YYYY-MM-DD`` or ``"Present"`` (``YYYY-MM`` becomes ``YYYY-MM-01``,
      month names and year-only values are expanded, invalid values fall back to
      ``""``; an empty end date of a current entry becomes ``"Present"``);
    - ``jobdescription``/``posdescription`` bullets are ``"\\n– "``-separated and
      clamped to 1000 chars, ``projectdescription`` to 500, ``achdesc`` to 300;
    - every project ``skillstack`` is capped at 5 valid tags of <= 25 chars each;
    - ``technicalskills`` entries with an empty ``skillList`` are dropped so the
      frontend ``PagePreview`` never crashes on ``.length``.

    Returns the sanitized draft plus human-readable transparency ``warnings``
    (``[VERIFY]`` items, invalid contact fields, missing required personal fields).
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

    # Re-order/trim to exactly the 19 contract keys (defensive; unknown extras are dropped).
    draft = {key: draft.get(key) for key in TOP_LEVEL_KEYS}

    if draft["phone"] and not _PHONE_RE.match(draft["phone"]):
        warnings.append(
            "'phone' does not match the required pattern ^\\+?[0-9\\s\\-]{10,15}$; "
            "please correct it manually."
        )
    if draft["email"] and not _EMAIL_RE.match(draft["email"]):
        warnings.append("'email' does not look like a valid email address; please correct it manually.")
    for field in REQUIRED_PERSONAL_FIELDS:
        if not draft[field]:
            warnings.append(
                f"Required field '{field}' is empty — it was not found in the resume text; "
                "please fill it in manually."
            )

    verify_hits = json.dumps(draft, ensure_ascii=False).count(VERIFY_TAG)
    if verify_hits:
        warnings.append(
            f"{verify_hits} item(s) are tagged {VERIFY_TAG} (suggested skills or inferred claims "
            "not present in the original resume) — review and confirm them before submitting."
        )

    return draft, warnings


# ---------------------------------------------------------------------------
# Prompt construction (anti-hallucination, source-grounded tailoring)
# ---------------------------------------------------------------------------

_MAX_RESUME_TEXT_CHARS = 12000
_MAX_JD_CHARS = 6000

RESUME_DRAFT_JSON_SCHEMA = """
You must respond with a single JSON object (and nothing else) that uses EXACTLY
these 19 top-level keys with this exact casing:

{
  "firstname": string, "lastname": string, "currRole": string, "currOrg": string,
  "phone": string, "altphone": string, "email": string, "github": string,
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
- Every project skillstack entry must match ^[\\p{L}0-9\\s+#./-]+$ and be at most 25
  characters; keep at most 5 entries.
"""


def _build_system_prompt() -> str:
    return (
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
        "- Skills from the MISSING SKILLS list that the candidate does not have must be "
        f'placed in a technicalskills category named exactly "{SUGGESTED_SKILLS_CATEGORY}"; '
        f"any bullet that implies such a skill must end with the tag {VERIFY_TAG}.\n"
        "- Respond with ONLY the JSON object. No markdown fences, no commentary."
    )


def _build_initial_user_prompt(request: ResumeDraftRequest) -> str:
    matched = ", ".join(request.matched_skills) or "(none)"
    missing = ", ".join(request.missing_skills) or "(none)"
    resume_text = request.resume_text[:_MAX_RESUME_TEXT_CHARS]
    jd = request.job_description[:_MAX_JD_CHARS]
    return (
        f"TARGET JOB TITLE: {request.job_title or '(not provided)'}\n\n"
        f"JOB DESCRIPTION:\n{jd}\n\n"
        f"MATCHED SKILLS (present in both resume and JD): {matched}\n\n"
        f"MISSING SKILLS (in the JD but not in the resume): {missing}\n\n"
        f"RESUME TEXT (the only source of truth for facts):\n{resume_text}\n\n"
        "TASK: Build the initial resume draft JSON exactly per the schema in the system prompt.\n"
        "- Extract firstname, lastname, phone, altphone, email, github, linkedin, city, state, "
        "country and postalcode strictly from the resume text.\n"
        "- currRole: the target job title when provided, otherwise the candidate's latest role.\n"
        '- currOrg: the candidate\'s current organisation/university, or "Open to Opportunities" '
        "when not currently employed.\n"
        "- Organise the MATCHED SKILLS into clean technicalskills categories; put the relevant "
        f'MISSING SKILLS only into the "{SUGGESTED_SKILLS_CATEGORY}" category.\n'
        "- Rewrite experience / project / responsibility bullets with strong action verbs aligned "
        'with the JD while staying truthful to the resume text; separate bullets with newline + "– ".\n'
    )


def _build_refinement_user_prompt(request: ResumeDraftRequest) -> str:
    current = json.dumps(request.current_draft, ensure_ascii=False, indent=2)
    instruction = (request.refinement_instruction or "").strip() or (
        "Polish the draft: keep it schema-valid and grounded, and improve the bullet phrasing."
    )
    resume_text = request.resume_text[:_MAX_RESUME_TEXT_CHARS]
    jd = request.job_description[:_MAX_JD_CHARS]
    return (
        f"REFINEMENT INSTRUCTION: {instruction}\n\n"
        "CURRENT DRAFT (source of truth — preserve the user's manual edits; already schema-valid):\n"
        f"{current}\n\n"
        f"JOB DESCRIPTION:\n{jd}\n\n"
        "ORIGINAL RESUME TEXT (all facts must stay grounded here):\n"
        f"{resume_text}\n\n"
        "TASK: Return the FULL updated draft JSON (all 19 keys) with the instruction applied "
        "surgically. Do not remove or change fields unless the instruction requires it, and never "
        f"introduce facts that are not in the resume text (tag inferred claims with {VERIFY_TAG})."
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
    return OpenAI(base_url=base_url, api_key=api_key)


def _resume_model_name() -> str:
    return (os.getenv("NVIDIA_RESUME_MODEL") or DEFAULT_NVIDIA_MODEL).strip() or DEFAULT_NVIDIA_MODEL


def _fallback_model_name() -> str:
    """Model retried automatically when the primary model errors upstream."""
    return (
        os.getenv("NVIDIA_FALLBACK_MODEL") or DEFAULT_FALLBACK_NVIDIA_MODEL
    ).strip() or DEFAULT_FALLBACK_NVIDIA_MODEL


def _is_qwen_model(model: str) -> bool:
    """True when the model id refers to a Qwen-family NIM deployment.

    Qwen chat models served on NIM return ``choices[0].message.content = None``
    unless thinking is explicitly disabled via the ``chat_template_kwargs``
    extra body, so we opt out of thinking for them (see ``_nim_create_kwargs``).
    """
    return "qwen" in model.lower()


def _nim_create_kwargs(model: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Build the ``chat.completions.create`` kwargs for one model attempt.

    Qwen models additionally get ``extra_body={"chat_template_kwargs":
    {"enable_thinking": False}}`` so the completion always carries a non-None
    ``message.content``; the fallback (Gemma) path omits ``extra_body`` because
    NIM rejects the Qwen-only chat-template kwarg for non-Qwen models.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": RESUME_TEMPERATURE,
        "max_tokens": RESUME_MAX_TOKENS,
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


def generate_resume_draft(request: ResumeDraftRequest) -> ResumeDraftResponse:
    """Generate or iteratively refine a source-grounded resume draft via NVIDIA NIM.

    Initial mode (``current_draft is None``) extracts every fact strictly from
    ``request.resume_text``; refinement mode treats ``current_draft`` as the source
    of truth and applies ``refinement_instruction`` surgically. The raw model JSON
    is always passed through :func:`sanitize_resume_draft` before being returned.

    If the primary model (``NVIDIA_RESUME_MODEL``, default Qwen) errors upstream,
    the call is retried once with ``NVIDIA_FALLBACK_MODEL`` (default Gemma, no
    Qwen ``extra_body``); the resulting :class:`ResumeGeneratorUpstreamError`
    (mapped to HTTP 502) always carries the exact upstream exception text.
    """
    client = _create_nim_client()
    model = _resume_model_name()
    fallback_model = _fallback_model_name()
    user_prompt = (
        _build_refinement_user_prompt(request)
        if request.current_draft is not None
        else _build_initial_user_prompt(request)
    )
    messages = [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "user", "content": user_prompt},
    ]
    try:
        completion = client.chat.completions.create(**_nim_create_kwargs(model, messages))
    except Exception as exc:
        # Upstream error on the primary model -> retry once on the fallback model.
        if fallback_model and fallback_model != model:
            try:
                completion = client.chat.completions.create(
                    **_nim_create_kwargs(fallback_model, messages)
                )
            except Exception as fallback_exc:
                raise ResumeGeneratorUpstreamError(
                    f"NVIDIA NIM request failed for model '{model}': {exc}. "
                    f"Fallback model '{fallback_model}' also failed: {fallback_exc}"
                ) from fallback_exc
        else:
            raise ResumeGeneratorUpstreamError(
                f"NVIDIA NIM request failed for model '{model}': {exc}"
            ) from exc

    choices = getattr(completion, "choices", None) or []
    content = ""
    if choices:
        content = getattr(getattr(choices[0], "message", None), "content", "") or ""
    raw = _extract_json_object(content)
    draft, warnings = sanitize_resume_draft(raw)
    return ResumeDraftResponse(draft=draft, warnings=warnings, iteration=_iteration_number(request))
