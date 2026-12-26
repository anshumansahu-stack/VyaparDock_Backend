"""FastAPI application entry point for the Karmanometer resume analyzer.

The analysis endpoint accepts a PDF upload and a job description as
multipart form fields, then delegates extraction, cleaning, scoring, and gap
analysis to the standalone pipeline modules. It is served under three paths:

- ``/analyse`` (legacy name, kept for backward compatibility)
- ``/karman_o_meter`` (what the frontend ``config.karmanMeterEndpoint`` calls in dev)
- ``/api/karman_o_meter`` (what the frontend calls in production behind the ``/api`` proxy)

It also serves ``POST /generate-resume-draft`` (plus the ``/api/``-prefixed alias),
the source-grounded AI resume draft & iterative refinement endpoint powered by
NVIDIA NIM — see ``pipeline/step6_resumeGenerator.py``.

Subphase 2B adds the Google-OAuth auth surface (``/api/auth/google``,
``/api/auth/me``, ``/api/auth/logout``) and the MongoDB-backed Master Profile
Vault (``GET/PUT /api/vault``) — see ``auth_routes.py``, ``vault_routes.py``,
``auth_session.py``, ``vault_store.py`` and ``database.py``.
"""

from __future__ import annotations

# --- Import robustness: anchor sys.path to THIS file's directory -------------
# `uvicorn main:app` resolves `main` through sys.path (the launch CWD by
# default). When the app is started from OUTSIDE VyaparDock_Backend/ (e.g.
# `uvicorn VyaparDock_Backend.main:app` from the monorepo root, or an IDE run
# config with a different CWD), the bare sibling imports below (auth_routes,
# vault_routes, resume_routes, pipeline.*) would fail with "Error loading ASGI
# app. Could not import module". Inserting the backend root HERE — before any
# router/pipeline import — makes every launch form resolve the identical
# modules regardless of CWD (same pattern pipeline/test.py already uses).
# NOTE: a plain `uvicorn main:app` from a foreign CWD still needs `--app-dir`
# or a `cd` into this directory — uvicorn must locate main.py itself before
# any code in this file can run.
import sys
from pathlib import Path

_BACKEND_ROOT = Path(__file__).resolve().parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

# --- Subphase 2B hotfix: .env loading order ---------------------------------
# Load VyaparDock_Backend/.env with an EXPLICIT path anchored to THIS file, at
# the very top of main.py — before any router/pipeline import or module-level
# os.getenv read below — so GOOGLE_CLIENT_ID, JWT_SECRET_KEY, MONGODB_URI,
# MONGODB_DB_NAME (plus the CORS ALLOWED_ORIGINS / FRONTEND_ORIGIN vars read
# at module level and step6's NVIDIA config) are always populated regardless
# of the process CWD (e.g. `uvicorn main:app` started without --env-file).
# python-dotenv never overrides variables already present in the real process
# environment, so real env vars / CI secrets always win.
from dotenv import load_dotenv

load_dotenv(_BACKEND_ROOT / ".env")

import os
import re

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pipeline.step4_keywordGap import analyze_keyword_gaps
from pipeline.step1_pdfExtractor import extract_text_from_pdf
from pipeline.step5_schemas import (
    AnalyseResponse,
    DiagnosticScores,
    DiagnosticSummary,
    ErrorResponse,
    HealthResponse,
    ResumeDraftRequest,
    ResumeDraftResponse,
    ScoringMethod,
)
from pipeline.step6_resumeGenerator import (
    GarudGatewayOverloadedError,
    ResumeGeneratorConfigError,
    ResumeGeneratorUpstreamError,
    generate_resume_draft,
)
from pipeline.step3_scorer import APPROVED_SKILLS, compute_score, scale_score
from pipeline.step2_textCleaner import clean_text

import asyncio
from contextlib import asynccontextmanager, suppress

from auth_routes import router as auth_router
from database import close_database, ensure_indexes, retry_index_bootstrap
from resume_routes import router as resume_router
from sandhaan_routes import router as sandhaan_router
from vault_routes import router as vault_router

_MAX_PDF_BYTES = 5 * 1024 * 1024
_ALLOWED_PDF_CONTENT_TYPES = frozenset(
    {"application/pdf", "application/octet-stream"}
)  # types of files accepted, octet-stream is a generic 'binary file' label that some browsers send for pdfs.

def _dedupe(items: list[str]) -> list[str]:
    """Return items with duplicates removed, preserving first-seen order."""
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


# --- Phase 6 (Task 2) — DYNAMIC JD title extraction -------------------------
# Deterministic, zero-invention job-title extraction from the pasted JD text.
# The legacy heuristic ended with a hardcoded "Data Analyst" fallback — a
# FABRICATED role shown as "Target Role: Data Analyst" on every JD without an
# obvious title. Phase 6 replaces it with three strictly ordered patterns and
# a CLEAN empty result when no title can be reliably inferred (the frontend
# then HIDES the Target Role badge instead of showing a fake one):
#   1. Label lines   — "Job Title: X" / "Position: X" / "Role: X" /
#                      "Designation: X" / "Title: X" (any line, first wins);
#   2. Hiring phrases — "we are hiring [X]", "is hiring [X]", "hiring for
#                      [X]", "role of [X]", "position of [X]", "seeking
#                      [X]", "looking for [X]" — the title runs up to the
#                      next preposition/punctuation boundary;
#   3. First-line heading — a short heading-style first line (e.g. the
#                      UIDAI JD's "Technical Executive — Young Professional
#                      Programme"): ≤ 100 chars, ≤ 12 words, no terminal
#                      sentence punctuation, no body-copy stopwords, no
#                      emails/URLs.
# Nothing is ever invented: every candidate is a verbatim slice of the JD.
_JOB_TITLE_LABEL_RE = re.compile(
    r"^\s*(?:job\s*title|job\s*role|position|role|designation|title)\s*[:\-\u2013]\s*(.{3,100})$",
    re.IGNORECASE,
)
_HIRING_TITLE_RE = re.compile(
    r"\b(?:we\s+are\s+hiring|is\s+hiring|are\s+hiring|now\s+hiring|hiring\s+for"
    r"|role\s+of|position\s+of|seeking|looking\s+for)\s+"
    r"(?:an?\s+|the\s+)?(.{3,100}?)"
    r"(?=\s+(?:in|at|for|to|with|on|who|which|and|but)\b|[.,;!?\n]|$)",
    re.IGNORECASE,
)
# Body-copy signals that disqualify a first line as a role heading.
_TITLE_LINE_STOPWORDS_RE = re.compile(
    r"\b(?:we|you|our|the|and|will|should|must|ability|experience|years|"
    r"responsibilities|requirements|qualifications|job\s+description|about)\b",
    re.IGNORECASE,
)


def _clean_title_candidate(raw: str) -> str:
    """Clamp a raw title candidate to a displayable, verbatim-safe string."""
    candidate = re.sub(r"\s+", " ", str(raw or "")).strip()
    candidate = candidate.strip(" \t-–—:;,|")
    if not (3 <= len(candidate) <= 100):
        return ""
    if len(candidate.split()) > 14:
        return ""
    if "@" in candidate or "http" in candidate.lower():
        return ""
    return candidate


def extract_job_title(cleaned_jd: str) -> str:
    """Deterministic JD title extraction — '' when nothing is reliable."""
    lines = [line.strip() for line in str(cleaned_jd or "").splitlines() if line.strip()]
    # 1. Explicit label lines ("Job Title: X" / "Position: X" / ...).
    for line in lines:
        match = _JOB_TITLE_LABEL_RE.match(line)
        if match:
            candidate = _clean_title_candidate(match.group(1))
            if candidate:
                return candidate
    # 2. Hiring phrases in the JD head (titles live near the top).
    head = "\n".join(lines[:15])
    match = _HIRING_TITLE_RE.search(head)
    if match:
        candidate = _clean_title_candidate(match.group(1))
        if candidate:
            return candidate
    # 3. Heading-style first line (e.g. "Technical Executive — Young
    #    Professional Programme") — strict heading shape, never body copy.
    if lines:
        first = lines[0].lstrip("#").strip()
        if (
            len(first) <= 100
            and len(first.split()) <= 12
            and not first.endswith((".", ":", ";", "!"))
            and not _TITLE_LINE_STOPWORDS_RE.search(first)
            and "@" not in first
            and "http" not in first.lower()
        ):
            candidate = _clean_title_candidate(first)
            if candidate:
                return candidate
    return ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Subphase 2B — boot the MongoDB index bootstrap (a no-op without
    MONGODB_URI) and close the motor client on shutdown. A misconfigured or
    unreachable Mongo logs a warning and boots anyway: every non-auth
    endpoint keeps working and the auth/vault routes answer 503.

    Purification fix — a FAILED startup bootstrap is no longer skipped for
    the process lifetime: the retrying ``database.retry_index_bootstrap``
    runs as a background task (3 attempts, 10s apart, each with the full
    20s server-selection window) so a Render cold start against a waking /
    electing Atlas replica set still lands its unique indexes once a primary
    exists. The task is cancelled cleanly on shutdown."""
    retry_task = None
    try:
        indexes_ready = await ensure_indexes()
        if indexes_ready:
            print("[database] MongoDB connected — users/master_vault indexes ensured.")
        else:
            print("[database] MONGODB_URI not set — auth/vault endpoints will answer 503.")
    except Exception as exc:
        print(f"[database] MongoDB index bootstrap failed on startup: {exc}")
        print(
            "[database] Scheduling background index-bootstrap retry "
            "(Atlas cold start / replica-set election in progress)."
        )
        retry_task = asyncio.create_task(retry_index_bootstrap())
    yield
    if retry_task is not None:
        retry_task.cancel()
        with suppress(asyncio.CancelledError):
            await retry_task
    await close_database()


app = FastAPI(  # creation of the application.
    title="Karmanometer API",
    description="Resume-to-Job-Description matching and keyword gap analysis API.",
    version="1.3.0",
    lifespan=lifespan,
)

_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://vyapar-dock.vercel.app",
]  # The sites that are allowed to call the API: local dev + the production frontend.

# ALLOWED_ORIGINS (comma-separated) and FRONTEND_ORIGIN let the host add deployment
# origins via environment variables without code changes (Render, Railway, Vercel...).
for _extra_origin in (os.getenv("ALLOWED_ORIGINS") or "").split(","):
    _extra_origin = _extra_origin.strip()
    if _extra_origin and _extra_origin not in _allowed_origins:
        _allowed_origins.append(_extra_origin)

_frontend_origin = os.getenv("FRONTEND_ORIGIN")
if _frontend_origin and _frontend_origin not in _allowed_origins:
    _allowed_origins.append(_frontend_origin)

# Locally neither variable is set, so the localhost + production origins above are allowed.
# On a host you can set ALLOWED_ORIGINS=https://vyapar-dock.vercel.app,https://other.app (or FRONTEND_ORIGIN) in the environment settings (Render, Railway and so on). The code then adds those URLs to the allowed CORS origins, so you don’t edit and recommit the code for each environment.

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,  # needed for cookies
    allow_methods=["*"],
    allow_headers=["*"],
)  # Wraps every response with headers that tell the browser which sites may call this API.

# Subphase 2B — Google OAuth auth surface + MongoDB Master Profile Vault.
# Subphase 2E — per-entry granular resume refinement (POST /api/resume/refine-entry).
# Phase 3A — Sandhaan job search, skill library & one-click JD save.
app.include_router(auth_router)
app.include_router(vault_router)
app.include_router(resume_router)
app.include_router(sandhaan_router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
# like a hello world route, makes sure that our app is live and working.
async def health() -> HealthResponse:
    """Report API health and the number of active taxonomy skills."""
    return HealthResponse(status="ok", skills_loaded=len(APPROVED_SKILLS))


@app.post(
    "/analyse",
    response_model=AnalyseResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    tags=["Analysis"],
)
@app.post(
    "/karman_o_meter",
    response_model=AnalyseResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    tags=["Analysis"],
)
@app.post(
    "/api/karman_o_meter",
    response_model=AnalyseResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    tags=["Analysis"],
)
async def analyse_resume(
    resume_file: UploadFile | None = File(
        None,
        description="Candidate resume in PDF format (max 5 MB). Omit when supplying resume_text.",
    ),
    resume_text: str | None = Form(
        None,
        description="Pre-extracted resume plain text (Resume Builder live-draft Re-Audit handoff). Used only when resume_file is omitted.",
    ),
    job_description: str = Form(
        ...,
        description="Target job description text.",
    ),
    scoring_method: ScoringMethod = Form(
        "cosine",
        description="Primary scoring formula ('cosine' or 'coverage').",
    ),
    job_title: str | None = Form(
        None,
        description="Optional job title override; extracted from the JD if omitted.",
    ),
) -> AnalyseResponse:
    """Analyze a resume against a submitted job description.

    Accepts EITHER an uploaded PDF (``resume_file``) OR pre-extracted plain
    text (``resume_text`` — the Resume Builder's live-draft Re-Audit handoff).
    When both are present the PDF wins, so existing callers are unaffected.
    """
    if len(job_description.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Job description is too short. Please provide at least 20 characters.",
        )

    if resume_file is not None:
        filename = resume_file.filename or ""
        content_type = (resume_file.content_type or "").strip().lower()
        if (
            not filename.lower().endswith(".pdf")
            or content_type not in _ALLOWED_PDF_CONTENT_TYPES
        ):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files (.pdf) are supported.",
            )

        file_bytes = await resume_file.read()
        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF file is empty.",
            )
        if len(file_bytes) > _MAX_PDF_BYTES:
            raise HTTPException(
                status_code=400,
                detail="PDF file size exceeds the 5 MB limit.",
            )

        try:
            resume_source_text = extract_text_from_pdf(file_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not extract readable text from the uploaded PDF. Ensure it is "
                    "not password-protected or a scanned image."
                ),
            ) from exc
        if not isinstance(resume_source_text, str) or not resume_source_text.strip():
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not extract readable text from the uploaded PDF. Ensure it is "
                    "not password-protected or a scanned image."
                ),
            )
    elif resume_text is not None and resume_text.strip():
        # Live-draft Re-Audit handoff: score the builder's serialized text
        # directly — no PDF round-trip, no extraction stage.
        resume_source_text = resume_text
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide either a PDF resume_file or a non-empty resume_text "
                "(pre-extracted resume text)."
            ),
        )

    cleaned_resume = clean_text(resume_source_text)
    cleaned_jd = clean_text(job_description)
    if not cleaned_resume.strip():
        raise HTTPException(
            status_code=400,
            detail="Resume contains no valid text after cleaning.",
        )
    if not cleaned_jd.strip():
        raise HTTPException(
            status_code=400,
            detail="Job description contains no valid text after cleaning.",
        )

    try:
        cosine_score = compute_score(cleaned_resume, cleaned_jd, method="cosine")
        coverage_score = compute_score(cleaned_resume, cleaned_jd, method="coverage")
        gap_report = analyze_keyword_gaps(cleaned_resume, cleaned_jd)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if scoring_method == "cosine":
        primary_score = cosine_score
        secondary_score = coverage_score
    else:
        primary_score = coverage_score
        secondary_score = cosine_score

    matched_skills = _dedupe(gap_report.get("matched_skills") or [])
    missing_skills = _dedupe(gap_report.get("missing_skills") or [])
    matched_keywords = _dedupe(gap_report.get("matched_keywords") or [])
    missing_keywords = _dedupe(gap_report.get("missing_keywords") or [])
    matched_skill_count = len(matched_skills)
    jd_skill_count = matched_skill_count + len(missing_skills)

    # Phase 6 (Task 2) — dynamic JD title extraction. The hardcoded
    # "Data Analyst" fallback is GONE: an explicit form override always wins;
    # otherwise the title is extracted deterministically from the JD text and
    # stays None when nothing can be reliably inferred (the frontend hides the
    # Target Role badge cleanly instead of showing a fabricated role).
    # NOTE: extraction runs on the RAW job_description — clean_text strips
    # punctuation/casing/clause structure ("Position: X" labels, the em-dash
    # heading, preposition boundaries), which the deterministic patterns need.
    explicit_title = (job_title or "").strip()
    if explicit_title:
        final_job_title = explicit_title
        extracted_title = None
    else:
        extracted = extract_job_title(job_description)
        final_job_title = extracted or None
        extracted_title = extracted or None

    return AnalyseResponse(
        extractedJobTitle=extracted_title,
        score=primary_score,
        secondary_score=secondary_score,
        scoring_method=scoring_method,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        scores=DiagnosticScores(
            cosine=scale_score(cosine_score),
            coverage=scale_score(coverage_score),
        ),
        summary_counts=DiagnosticSummary(
            total_jd_skills=jd_skill_count,
            matched_jd_skills=matched_skill_count,
        ),
        job_title=final_job_title,
        jd_skill_count=jd_skill_count,
        matched_skill_count=matched_skill_count,
        resume_char_count=len(resume_source_text),
        jd_char_count=len(job_description),
        extracted_resume_text=resume_source_text,
    )


@app.post(
    "/generate-resume-draft",
    response_model=ResumeDraftResponse,
    responses={
        400: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Resume Draft"],
)
@app.post(
    "/api/generate-resume-draft",
    response_model=ResumeDraftResponse,
    responses={
        400: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Resume Draft"],
)
async def generate_resume_draft_endpoint(
    request: ResumeDraftRequest,
) -> ResumeDraftResponse:
    """Generate (or iteratively refine) a source-grounded resume draft via NVIDIA NIM.

    ``resume_text`` is required only on the initial draft (Iteration 1, when
    ``current_draft`` is None); on refinement turns the provided
    ``current_draft`` — the latest live form JSON — is the sole authoritative
    state and ``resume_text`` serves strictly as read-only background.

    Returns ``503`` when ``NVIDIA_API_KEY`` is missing / the SDK is unavailable and
    ``502`` when the upstream model output cannot be parsed as JSON.
    """
    if request.current_draft is None and not (request.resume_text or "").strip():
        raise HTTPException(
            status_code=400,
            detail=(
                "resume_text must not be empty on the initial draft — pass "
                "extracted_resume_text from POST /analyse so no second PDF "
                "upload is needed. On refinement turns, send current_draft "
                "(the latest live form JSON) instead."
            ),
        )
    if not request.job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="job_description must not be empty.",
        )
    try:
        return generate_resume_draft(request)
    except ResumeGeneratorConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GarudGatewayOverloadedError as exc:
        # Purification — total gateway exhaustion (502/timeout/empty after the
        # full provider cascade) is a CLEAN 503 with the student-safe message,
        # never a raw 502/HTML traceback (draft synthesis is generative — no
        # local fallback exists for it).
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
