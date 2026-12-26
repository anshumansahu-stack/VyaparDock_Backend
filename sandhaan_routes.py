"""Phase 3A Sandhaan endpoints — job search, skill library & JD storage.

  GET  /api/sandhaan/profile-skills — aggregated user skills (technicalSkills
       + every skillBags value); AUTO-BACKFILLS the stored master_vault
       skillBags map when a legacy document predates Phase 3A.
  GET  /api/skills/library          — master skill-pill autocomplete over the
       canonical dictionary + curated domain skills (prefix-then-substring).
  POST /api/skills/normalize        — canonical normalization of user-typed
       tags through the shared _split_skill_fragments + _capitalize_skill
       pipeline (zero hallucination — user-typed tags are the user's claims).
  POST /api/sandhaan/search         — the 4-stage retrieval / pruning /
       Karman-rerank pipeline (Adzuna provider with seeded Indian fallback).
       Auth is OPTIONAL: a valid session cookie adds skillBags-backed
       sourceVaultEntries context; guests get the same search without it.
  POST /api/sandhaan/save-jd        — one-click save of a Sandhaan job card
       into the EXISTING savedJDs bucket (max-10 FIFO + dedupe/bump-to-top),
       so it is immediately available to /karman_o_meter and /quick_craft.

Repo convention: flat ``*_routes.py`` modules (like ``vault_routes.py`` /
``resume_routes.py``) registered in ``main.py``. Auth-gated routes reuse the
shared ``get_current_user`` dependency; DB access degrades to 503 exactly
like the vault surface when MONGODB_URI is missing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from auth_session import get_current_user, read_session_token
from database import get_database
from pipeline.sandhaan_engine import (
    aggregate_profile_skills,
    compute_skill_bags,
    normalize_skill_tags,
    run_sandhaan_search,
    search_skill_library,
)
from auth_vault_schemas import SaveJobRequest
from sandhaan_schemas import (
    NormalizeSkillsRequest,
    NormalizeSkillsResponse,
    ProfileSkillsResponse,
    SaveBothResponse,
    SaveSandhaanJDRequest,
    SaveSandhaanJDResponse,
    SandhaanSearchRequest,
    SandhaanSearchResponse,
    SkillLibraryResponse,
)
from vault_store import (
    read_storage,
    save_job_item,
    upsert_saved_jd,
    write_artifact_buckets,
)

router = APIRouter(tags=["Sandhaan"])


@router.get("/api/sandhaan/profile-skills", response_model=ProfileSkillsResponse)
async def get_profile_skills(
    user: Dict[str, Any] = Depends(get_current_user),
) -> ProfileSkillsResponse:
    """Aggregated, deduplicated user skills + automatic skillBags backfill.

    When the stored master_vault document predates Phase 3A (no ``skillBags``
    key), the map is computed deterministically and persisted with a surgical
    ``$set`` — the 7 User Info sections and the artifact buckets are never
    touched.
    """
    user_id = str(user["google_sub"])
    database = get_database()
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not configured (MONGODB_URI missing).",
        )
    doc = await database.master_vault.find_one({"user_id": user_id}, {"_id": 0})
    vault = doc if isinstance(doc, dict) else {}
    backfilled = False
    if "skillBags" not in vault:
        bags = compute_skill_bags(vault)
        if doc is not None:
            await database.master_vault.update_one(
                {"user_id": user_id},
                {
                    "$set": {
                        "skillBags": bags,
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
            )
            vault = {**vault, "skillBags": bags}
            backfilled = True
    bags = vault.get("skillBags")
    entries = len(bags) if isinstance(bags, dict) else 0
    return ProfileSkillsResponse(
        skills=aggregate_profile_skills(vault), entries=entries, backfilled=backfilled
    )


@router.get("/api/skills/library", response_model=SkillLibraryResponse)
async def get_skill_library(
    q: str = Query(default="", description="Case-insensitive prefix/substring query."),
    limit: int = Query(default=25, ge=1, le=100),
) -> SkillLibraryResponse:
    """Master skill-pill autocomplete over the canonical skill library."""
    query = (q or "").strip()
    results = search_skill_library(query, limit)
    return SkillLibraryResponse(query=query, count=len(results), results=results)


@router.post("/api/skills/normalize", response_model=NormalizeSkillsResponse)
async def normalize_skills(body: NormalizeSkillsRequest) -> NormalizeSkillsResponse:
    """Canonical normalization for user-typed skill pills (no hallucination)."""
    return NormalizeSkillsResponse(tags=normalize_skill_tags(body.tags))


@router.post("/api/sandhaan/search", response_model=SandhaanSearchResponse)
async def sandhaan_search(
    body: SandhaanSearchRequest, request: Request
) -> SandhaanSearchResponse:
    """4-stage Sandhaan search — works for guests AND authenticated users.

    When a valid session cookie is present the user's master_vault skillBags
    are resolved (in-memory backfill included) so every job card carries
    ``sourceVaultEntries`` context for /quick_craft; the search itself never
    persists anything.
    """
    vault: Dict[str, Any] | None = None
    payload = read_session_token(request)
    if payload and payload.get("sub"):
        database = get_database()
        if database is not None:
            doc = await database.master_vault.find_one(
                {"user_id": payload["sub"]}, {"_id": 0}
            )
            if isinstance(doc, dict):
                vault = doc
                if "skillBags" not in doc:
                    vault = {**doc, "skillBags": compute_skill_bags(doc)}
    result = await run_sandhaan_search(body, vault)
    return SandhaanSearchResponse(**result)


@router.post("/api/sandhaan/save-jd", response_model=SaveSandhaanJDResponse)
async def save_sandhaan_jd(
    body: SaveSandhaanJDRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveSandhaanJDResponse:
    """One-click save of a Sandhaan job card into the savedJDs bucket.

    The JD text is composed deterministically from the job card (title /
    company · location · salary / description) and then rides the EXISTING
    savedJDs rules: max 10, newest-first FIFO, identical normalized text
    bumps the existing entry (stable id) to the top. 400 when the card
    carries neither a title nor a description.
    """
    job = body.job if isinstance(body.job, dict) else {}
    title = str(job.get("title") or "").strip()
    company = str(job.get("company") or "").strip()
    description = str(job.get("description") or "").strip()
    location = str(job.get("location") or "").strip()
    salary = str(job.get("salaryDisplay") or "").strip()
    if not title and not description:
        raise HTTPException(
            status_code=400, detail="Job card has no title or description — nothing to save."
        )
    sub_line = " · ".join(part for part in (company, location, salary) if part)
    text = "\n".join(part for part in (title, sub_line, description) if part)
    user_id = str(user["google_sub"])
    # Phase 3 — the per-user maxStorageLimit drives the savedJDs FIFO cap.
    buckets, storage_limit = await read_storage(user_id)
    buckets["savedJDs"] = upsert_saved_jd(
        buckets["savedJDs"], text, title, company, limit=storage_limit
    )
    updated = await write_artifact_buckets(user_id, buckets, limit=storage_limit)
    return SaveSandhaanJDResponse(savedJDs=updated["savedJDs"])


@router.post("/api/sandhaan/save-both", response_model=SaveBothResponse)
async def save_sandhaan_both(
    body: SaveJobRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveBothResponse:
    """Phase 5 — ATOMIC "Save Both": the job card into savedJobs AND the
    composed JD text into savedJDs in ONE request.

    Both buckets are written through a SINGLE surgical ``$set``
    (write_artifact_buckets) — atomic per document, and both honour the
    per-user ``maxStorageLimit`` (a full savedJobs bucket rejects the whole
    save with 409 — never a silent FIFO eviction). The JD text uses the
    established deterministic composition (title / company · location ·
    salary / description — byte-identical to the legacy save-jd recipe and
    the frontend's composeJdText). 400 when the card carries neither title
    nor description.
    """
    title = (body.title or "").strip()
    description = (body.description or "").strip()
    if not title and not description:
        raise HTTPException(
            status_code=400, detail="Job card has no title or description — nothing to save."
        )
    company = (body.company or "").strip()
    location = (body.location or "").strip()
    salary = (body.salary or "").strip()
    sub_line = " · ".join(part for part in (company, location, salary) if part)
    text = "\n".join(part for part in (title, sub_line, description) if part)
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    job_items, job = save_job_item(
        buckets["savedJobs"],
        jobId=(body.jobId or "").strip(),
        title=title,
        company=company,
        location=location,
        applyUrl=(body.applyUrl or "").strip(),
        source=(body.source or "").strip(),
        salary=salary,
        matchScore=body.matchScore,
        matchedSkills=body.matchedSkills,
        missingSkills=body.missingSkills,
        status=(body.status or "").strip(),
        text=text,
        limit=storage_limit,
    )
    jd_items = upsert_saved_jd(
        buckets["savedJDs"], text, title, company, limit=storage_limit
    )
    updated = await write_artifact_buckets(
        user_id,
        {**buckets, "savedJobs": job_items, "savedJDs": jd_items},
        limit=storage_limit,
    )
    return SaveBothResponse(
        job=job,
        savedJobs=updated["savedJobs"],
        savedJDs=updated["savedJDs"],
    )