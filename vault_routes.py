"""Master Profile Vault endpoints (Subphase 2B).

  GET /api/vault — fetch the authenticated user's master_vault document
                   (canonical empty shape when uninitialized) + completion.
  PUT /api/vault — persist the full vault: every write runs through
                   vault_store.sanitize_vault_payload (strict personalDetails
                   schema, canonical skill-tag casing via the existing
                   step6 pipeline, stable vault_ids, strict ISO Projects/POR
                   dates) and returns the stored document with the updated
                   completion percentage + band. Phase 1 — the strict POR date
                   contract (mandatory YYYY-MM-DD startDate + endDate unless
                   isCurrent / "Present") is enforced by
                   vault_store.validate_responsibility_dates: a violation
                   answers HTTP 422 with the exact field-path errors.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request

from auth_session import get_current_user, read_session_token
from auth_vault_schemas import (
    ClearStorageResponse,
    CreateResumeUnitRequest,
    DeleteArtifactResponse,
    DeleteJobUnitResponse,
    DeleteResumeUnitResponse,
    ProjectIngestRequest,
    ProjectIngestResponse,
    QuickCraftAutoSelectRequest,
    QuickCraftAutoSelectResponse,
    RenameResumeUnitRequest,
    ResumeUnitResponse,
    SaveCoverLetterRequest,
    SaveCoverLetterResponse,
    SaveJDRequest,
    SaveJDResponse,
    SaveJobRequest,
    SaveJobResponse,
    SaveResumeRequest,
    SaveResumeResponse,
    UpdateJobStatusRequest,
    UpdateResumeUnitRequest,
    VaultPayload,
    VaultResponse,
)
from database import get_database
from pipeline.sandhaan_engine import aggregate_profile_skills, compute_skill_bags
from pipeline.step6_resumeGenerator import (
    GarudGatewayOverloadedError,
    ResumeGeneratorConfigError,
    ResumeGeneratorUpstreamError,
)
from pipeline.step7_projectIngest import generate_project_ingest
from pipeline.step8_quickcraftAutoSelect import (
    QUICKCRAFT_VAULT_SECTIONS,
    generate_quickcraft_auto_select,
)
from vault_store import (
    alias_resume_items,
    clear_storage_bucket,
    compute_completion,
    completion_band,
    create_resume_unit,
    delete_artifact_item,
    derive_jd_title_company,
    fetch_vault_document,
    pull_resume_unit,
    pull_saved_job,
    read_storage,
    rename_resume_unit,
    resolve_storage_limit,
    sanitize_artifact_buckets,
    sanitize_vault_payload,
    save_job_item,
    save_vault_document,
    set_job_status,
    update_resume_unit,
    validate_responsibility_dates,
    upsert_saved_cover_letter,
    upsert_saved_jd,
    upsert_saved_resume,
    write_artifact_buckets,
)

router = APIRouter(tags=["Vault"])


@router.get("/api/vault", response_model=VaultResponse)
async def get_vault(user: Dict[str, Any] = Depends(get_current_user)) -> VaultResponse:
    """Fetch the authenticated user's master_vault + completion + storage cap."""
    vault = await fetch_vault_document(str(user["google_sub"]))
    if vault is None:
        # Uninitialized vault (e.g. a user from before the vault feature):
        # serve the canonical empty 7-section shape so the editor always has
        # a complete document to work with.
        vault = sanitize_vault_payload({})
    completion = compute_completion(vault)
    # Phase 3 — the PER-USER artifact storage cap (maxStorageLimit; default
    # 10, hard ceiling 20) drives every bucket truncation AND is served to
    # the frontend for the capacity bars ("4 / 10 slots used (40% Full)")
    # + the "New Save in Vault" pre-check.
    storage_limit = resolve_storage_limit(vault)
    # FINAL v2 — the response vault ALSO carries the artifact buckets
    # alongside the 7 core profile sections (additive; completion is
    # computed on the profile sections only).
    response_vault = {**vault, **sanitize_artifact_buckets(vault, limit=storage_limit)}
    # Phase 3A — clean READ-ONLY aggregated skill list for the /vault UI
    # (technicalSkills + every skillBags value); the raw skillBags map rides
    # along in the stored document but the form never reads it.
    response_vault["profileSkills"] = aggregate_profile_skills(vault)
    return VaultResponse(
        vault=response_vault,
        completion=completion,
        band=completion_band(completion),
        maxStorageLimit=storage_limit,
    )


@router.put("/api/vault", response_model=VaultResponse)
async def put_vault(
    payload: VaultPayload,
    user: Dict[str, Any] = Depends(get_current_user),
) -> VaultResponse:
    """Persist the full master_vault (sanitized) + return updated completion."""
    cleaned = sanitize_vault_payload(payload.model_dump())
    # Phase 1 — strict Positions of Responsibility date contract: mandatory
    # ISO startDate + endDate (unless isCurrent / "Present"). The cleaned
    # payload already ISO-normalized the dates, so a remaining blank/malformed
    # value is a genuine user-input error → HTTP 422 with field-path details.
    date_errors = validate_responsibility_dates(cleaned)
    if date_errors:
        raise HTTPException(
            status_code=422,
            detail=(
                "Positions of Responsibility date validation failed: "
                + "; ".join(date_errors)
            ),
        )
    # FINAL v2 — the PUT carries ONLY the 7 User Info sections; PRESERVE the
    # stored artifact buckets (read-modify-write) so a profile save never
    # wipes JD / resume / cover-letter / jobs storage.
    stored_doc = await fetch_vault_document(str(user["google_sub"]))
    # Phase 3 — PRESERVE the per-user storage cap: the strict VaultPayload
    # never accepts maxStorageLimit from the client (premium tiers set it
    # out-of-band), so a profile save must not wipe the stored value.
    storage_limit = resolve_storage_limit(stored_doc or {})
    cleaned.update(sanitize_artifact_buckets(stored_doc or {}, limit=storage_limit))
    cleaned["maxStorageLimit"] = storage_limit
    # Phase 3A — automatic hidden per-entry skillBags extraction across the
    # four narrative sections (experiences / projects / responsibilities /
    # achievements). Added AFTER sanitize_vault_payload so its strict 7-key
    # output contract (Step 16 invariant) is untouched; VaultPayload drops
    # any inbound skillBags/profileSkills keys, so the map is always freshly
    # recomputed server-side — never client-influenced.
    cleaned["skillBags"] = compute_skill_bags(cleaned)
    stored = await save_vault_document(str(user["google_sub"]), cleaned)
    completion = compute_completion(stored)
    return VaultResponse(
        vault=stored,
        completion=completion,
        band=completion_band(completion),
        maxStorageLimit=storage_limit,
    )


@router.post("/api/vault/projects/ingest", response_model=ProjectIngestResponse)
async def ingest_project(request: ProjectIngestRequest) -> ProjectIngestResponse:
    """Subphase 2C — Garud smart project ingestion (stateless AI transform; no DB writes).

    Turns a technical project's README.md — or a non-technical project's
    proof-of-work link (+ optional notes) — into reviewable
    ``{ bullets, suggestedSkills, warnings }``; the frontend lets the user
    accept/merge skills instead of blindly overwriting manual edits. Error
    mapping mirrors the /generate-resume-draft house pattern: 400 invalid
    proofUrl / empty input, 503 unconfigured NVIDIA NIM, 502 unparseable
    upstream output.
    """
    proof_url = (request.proofUrl or "").strip()
    if proof_url and not re.match(r"^https?://", proof_url, re.IGNORECASE):
        raise HTTPException(
            status_code=400,
            detail="proofUrl must be an http(s) URL (e.g. https://drive.google.com/...).",
        )
    try:
        return generate_project_ingest(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResumeGeneratorConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GarudGatewayOverloadedError as exc:
        # Purification — clean 503 on total gateway exhaustion (README/bullet
        # synthesis is generative — no local fallback exists for it).
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


async def _resolve_quickcraft_vault(
    body: QuickCraftAutoSelectRequest, request: Request
) -> Dict[str, Any] | None:
    """Resolve the Master Vault for QuickCraft auto-select.

    Order (Subphase 2D contract): the AUTHENTICATED user's MongoDB
    master_vault wins when a valid session cookie is present; the request-body
    ``vault`` is the documented fallback (guest/offline/test flows). Returns
    None when neither resolves.
    """
    payload = read_session_token(request)
    if payload and payload.get("sub"):
        database = get_database()
        if database is not None:
            doc = await database.master_vault.find_one(
                {"user_id": payload["sub"]}, {"_id": 0}
            )
            if isinstance(doc, dict):
                return {
                    key: doc[key]
                    for key in QUICKCRAFT_VAULT_SECTIONS
                    if key in doc
                }
    body_vault = body.vault
    if isinstance(body_vault, dict) and body_vault:
        return body_vault
    return None


@router.post("/api/vault/quickcraft/auto-select", response_model=QuickCraftAutoSelectResponse)
async def quickcraft_auto_select(
    body: QuickCraftAutoSelectRequest, request: Request
) -> QuickCraftAutoSelectResponse:
    """Subphase 2D — Garud JD auto-select for the QuickCraft canvas.

    Reads the user's Master Vault (session-cookie MongoDB doc preferred, body
    ``vault`` as fallback), asks Garud for the highest-relevance vault_ids per
    section and returns DETERMINISTICALLY VALIDATED selections:
    ``{ selectedIds, matchSummary, warnings }``. Caps account for
    ``currentCanvasIds``; unknown ids are pruned; 1-entry minimums are
    backfilled. Error mapping mirrors the house pattern: 400 (no vault /
    empty JD), 503 (NIM unconfigured), 502 (unparseable upstream).
    """
    vault = await _resolve_quickcraft_vault(body, request)
    if vault is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "No Master Vault available — sign in with Google (session cookie) "
                "or include the `vault` object in the request body."
            ),
        )
    try:
        return generate_quickcraft_auto_select(body, vault)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResumeGeneratorConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GarudGatewayOverloadedError as exc:
        # Purification — the generator itself degrades to the deterministic
        # local matcher (200 + fallbackUsed) on gateway exhaustion; this
        # handler is the safety net if that path ever re-raises.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# --- FINAL v2 — Master Vault 10-slot artifact buckets --------------------------
# All four endpoints ride the authenticated session cookie (401 without it)
# and write SURGICALLY ($set on the three bucket keys) — the 7 User Info
# sections are never touched by an artifact write, and the completion math is
# untouched. Every write enforces the deterministic [:10] newest-first FIFO cap.

_ARTIFACT_BUCKET_KEYS = {
    "jd": "savedJDs",
    "resume": "savedResumes",
    "cover-letter": "savedCoverLetters",
}


@router.post("/api/vault/artifacts/jd", response_model=SaveJDResponse)
async def save_artifact_jd(
    body: SaveJDRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveJDResponse:
    """Save or bump a JD into the user's savedJDs bucket (max 10).

    Identical normalized JD text (whitespace/case-insensitive) bumps the
    existing entry — stable id — to the top; title/company are auto-derived
    from the JD's first line when omitted. Returns the updated savedJDs
    (newest first). 400 on blank text; 503 without MongoDB.
    """
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="JD text is required — nothing to save.")
    title = (body.title or "").strip()
    company = (body.company or "").strip()
    if not title or not company:
        derived_title, derived_company = derive_jd_title_company(text)
        title = title or derived_title
        company = company or derived_company
    user_id = str(user["google_sub"])
    # Phase 3 — read through read_storage so the per-user maxStorageLimit
    # drives BOTH the dedupe/bump FIFO cap and the write truncation.
    buckets, storage_limit = await read_storage(user_id)
    buckets["savedJDs"] = upsert_saved_jd(buckets["savedJDs"], text, title, company, limit=storage_limit)
    updated = await write_artifact_buckets(user_id, buckets, limit=storage_limit)
    return SaveJDResponse(savedJDs=updated["savedJDs"])


@router.post("/api/vault/artifacts/resume", response_model=SaveResumeResponse)
async def save_artifact_resume(
    body: SaveResumeRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveResumeResponse:
    """Save or update a tailored create_resume JSON snapshot (max 10).

    An explicit ``id`` refreshes that artifact in place; otherwise a
    case-insensitive ``label`` match refreshes the existing snapshot instead
    of duplicating it. Returns the updated savedResumes (newest first).
    400 on empty resumeData; 503 without MongoDB.
    """
    if not body.resumeData:
        raise HTTPException(
            status_code=400,
            detail="resumeData is required — send the tailored create_resume JSON snapshot.",
        )
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    buckets["savedResumes"] = upsert_saved_resume(
        buckets["savedResumes"], body.label, body.template, body.resumeData, body.id,
        limit=storage_limit,
    )
    updated = await write_artifact_buckets(user_id, buckets, limit=storage_limit)
    # Phase 3 — serve the FULL alias shape (label/resumeData mirrors) so the
    # response never blanks the storage cards' previews.
    return SaveResumeResponse(savedResumes=alias_resume_items(updated["savedResumes"]))


@router.post("/api/vault/artifacts/cover-letter", response_model=SaveCoverLetterResponse)
async def save_artifact_cover_letter(
    body: SaveCoverLetterRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveCoverLetterResponse:
    """Save or update a cover letter (savedCoverLetters, max 10).

    The schema + endpoints are live while the frontend UI shows
    "Under Construction — Coming Soon". 400 on blank content; 503 without
    MongoDB.
    """
    content = (body.content or "").strip()
    if not content:
        raise HTTPException(
            status_code=400, detail="Cover letter content is required — nothing to save."
        )
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    buckets["savedCoverLetters"] = upsert_saved_cover_letter(
        buckets["savedCoverLetters"],
        body.title,
        body.company,
        body.role,
        body.content,
        body.id,
        limit=storage_limit,
    )
    updated = await write_artifact_buckets(user_id, buckets, limit=storage_limit)
    return SaveCoverLetterResponse(savedCoverLetters=updated["savedCoverLetters"])


@router.delete(
    "/api/vault/artifacts/{bucket}/{item_id}", response_model=DeleteArtifactResponse
)
async def delete_artifact(
    bucket: str, item_id: str, user: Dict[str, Any] = Depends(get_current_user)
) -> DeleteArtifactResponse:
    """Delete one artifact from the jd / resume / cover-letter bucket.

    Returns the updated list under the matching bucket key ONLY (the other
    two stay empty). 400 on an unknown bucket; 404 when no id matched.
    """
    bucket_key = _ARTIFACT_BUCKET_KEYS.get(bucket.strip().lower())
    if bucket_key is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown artifact bucket '{bucket}' — expected 'jd', 'resume' "
                "or 'cover-letter'."
            ),
        )
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    items, deleted = delete_artifact_item(buckets[bucket_key], item_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"No {bucket} artifact with id '{item_id}'."
        )
    buckets[bucket_key] = items
    updated = await write_artifact_buckets(user_id, buckets, limit=storage_limit)
    served = updated[bucket_key]
    # Phase 3 — the resume bucket is served with its full alias shape.
    if bucket_key == "savedResumes":
        served = alias_resume_items(served)
    return DeleteArtifactResponse(
        bucket=bucket.strip().lower(),
        deletedId=item_id,
        deleted=True,
        **{bucket_key: served},
    )


# ---------------------------------------------------------------------------
# Purification — ATOMIC FILE-LIKE saved resume units (true local-file semantics)
# ---------------------------------------------------------------------------
# Every savedResumes item is ONE atomic "file" (stable resumeId + user-editable
# title + createdAt/updatedAt + isolated canonical create_resume payload).
# All four routes are surgical: they $set ONLY the savedResumes bucket (via
# write_artifact_buckets) — the 7 Master Vault profile sections and every
# other saved resume are NEVER touched. The legacy FINAL v2 artifact routes
# (POST /api/vault/artifacts/resume, DELETE /api/vault/artifacts/resume/{id})
# stay live and fully backward-compatible (label/id dedupe, FIFO cap).


def _find_resume_unit(buckets: Dict[str, Any], resume_id: str) -> Dict[str, Any]:
    """The stored unit matching ``resume_id`` ('' when none matched)."""
    target = str(resume_id or "").strip()
    for item in buckets.get("savedResumes") or []:
        if isinstance(item, dict) and str(item.get("id")) == target:
            return item
    return {}


@router.post("/api/vault/resumes", response_model=ResumeUnitResponse)
async def create_resume_unit_route(
    body: CreateResumeUnitRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> ResumeUnitResponse:
    """Create ONE new atomic saved resume unit (fresh resumeId, per-user cap).

    400 on an empty ``data`` payload; 409 when the bucket is already full
    (clean rejection — never a silent FIFO eviction of an existing file) or
    when the save name COLLIDES with an existing unit (Phase 3 — names are
    case-insensitively unique: ``title.trim().toLowerCase()``).
    """
    if not body.data:
        raise HTTPException(
            status_code=400,
            detail="data is required — send the canonical create_resume JSON payload.",
        )
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    items = create_resume_unit(
        buckets["savedResumes"],
        title=body.title,
        data=body.data,
        template=body.template,
        profileImage=body.profileImage,
        sectionOrder=body.sectionOrder,
        limit=storage_limit,
    )
    updated = await write_artifact_buckets(
        user_id, {**buckets, "savedResumes": items}, limit=storage_limit
    )
    # Phase 3 — serve the FULL alias shape (label/resumeData mirrors), exactly
    # like GET /api/vault, so optimistic client updates never blank previews.
    saved = alias_resume_items(updated["savedResumes"])
    return ResumeUnitResponse(
        resume=saved[0] if saved else {"id": "", "data": body.data},
        savedResumes=saved,
    )


@router.put("/api/vault/resumes/{resume_id}", response_model=ResumeUnitResponse)
async def update_resume_unit_route(
    resume_id: str,
    body: UpdateResumeUnitRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> ResumeUnitResponse:
    """Atomically overwrite ONE saved resume unit IN PLACE (no duplicate clone).

    Updates the payload (+ optional template/profileImage/sectionOrder
    overrides) and ``updatedAt``; resumeId, title, createdAt and the bucket
    position are preserved. 400 on empty ``data``; 404 on unknown resumeId.
    """
    if not body.data:
        raise HTTPException(
            status_code=400,
            detail="data is required — send the canonical create_resume JSON payload.",
        )
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    items, found = update_resume_unit(
        buckets["savedResumes"],
        resume_id,
        data=body.data,
        template=body.template,
        profileImage=body.profileImage,
        sectionOrder=body.sectionOrder,
    )
    if not found:
        raise HTTPException(
            status_code=404, detail=f"No saved resume with id '{resume_id}'."
        )
    updated = await write_artifact_buckets(
        user_id, {**buckets, "savedResumes": items}, limit=storage_limit
    )
    served = alias_resume_items(updated["savedResumes"])
    return ResumeUnitResponse(
        resume=_find_resume_unit({"savedResumes": served}, resume_id),
        savedResumes=served,
    )


@router.patch("/api/vault/resumes/{resume_id}", response_model=ResumeUnitResponse)
async def rename_resume_unit_route(
    resume_id: str,
    body: RenameResumeUnitRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> ResumeUnitResponse:
    """Rename ONE saved resume unit (title/filename) IN PLACE.

    ``updatedAt`` stays untouched (a rename is not a content change).
    400 on a blank title; 404 on unknown resumeId; 409 when the new name
    COLLIDES with another unit (Phase 3 — case-insensitively unique names).
    """
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    items, found = rename_resume_unit(buckets["savedResumes"], resume_id, body.title)
    if not found:
        raise HTTPException(
            status_code=404, detail=f"No saved resume with id '{resume_id}'."
        )
    updated = await write_artifact_buckets(
        user_id, {**buckets, "savedResumes": items}, limit=storage_limit
    )
    served = alias_resume_items(updated["savedResumes"])
    return ResumeUnitResponse(
        resume=_find_resume_unit({"savedResumes": served}, resume_id),
        savedResumes=served,
    )


@router.delete("/api/vault/resumes/{resume_id}", response_model=DeleteResumeUnitResponse)
async def delete_resume_unit_route(
    resume_id: str,
    user: Dict[str, Any] = Depends(get_current_user),
) -> DeleteResumeUnitResponse:
    """Delete ONLY the resumeId unit — profile sections and every other saved
    resume are untouched. 404 when nothing matched.

    Phase 3 (atomic-delete fix) — the removal is a SURGICAL MongoDB
    ``$pull: {"savedResumes": {"id": resumeId}}`` (ONE update statement, no
    read-modify-write round trip): sibling resumes are structurally untouched
    and the response serves the FULL alias shape (the old strict-shape
    response overwrote the client list with mirror-less items, blanking every
    sibling thumbnail — the "delete wiped my resumes" regression).
    """
    user_id = str(user["google_sub"])
    deleted = await pull_resume_unit(user_id, resume_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"No saved resume with id '{resume_id}'."
        )
    doc = await fetch_vault_document(user_id)
    storage_limit = resolve_storage_limit(doc or {})
    buckets = sanitize_artifact_buckets(doc or {}, limit=storage_limit)
    return DeleteResumeUnitResponse(
        deletedId=str(resume_id).strip(),
        deleted=True,
        savedResumes=buckets["savedResumes"],
    )


# ---------------------------------------------------------------------------
# Phase 3 — Saved Jobs bucket + bulk "Clear Storage" endpoints
# ---------------------------------------------------------------------------
# savedJobs: Sandhaan's one-click job saves (the JD text is composed
# deterministically from the card — the same recipe as the legacy save-jd
# endpoint). The three bulk clears $set EXACTLY ONE bucket to [] (profile
# sections + the other buckets are never touched) and serve the full
# post-clear state for a one-shot frontend sync.


@router.post("/api/vault/jobs", response_model=SaveJobResponse)
async def save_vault_job(
    body: SaveJobRequest, user: Dict[str, Any] = Depends(get_current_user)
) -> SaveJobResponse:
    """Save ONE Sandhaan job card into the savedJobs bucket (per-user cap).

    Phase 5 contract — the JD ``text`` is composed deterministically (title /
    company · location · salary / description — the legacy save-jd recipe);
    dedupe match order: explicit ``jobId`` → apply URL → normalized text
    (bump-to-top, stable jobId). An explicit ``status`` ("Applied" — the
    Apply Now tracking flow) stamps ``appliedAt``; an omitted status saves as
    "Saved" and never downgrades a tracked status on re-save. 400 when the
    card carries neither title nor description (or an unknown status); 409
    when the bucket is full (clean rejection — never a silent FIFO eviction).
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
    items, job = save_job_item(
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
    updated = await write_artifact_buckets(
        user_id, {**buckets, "savedJobs": items}, limit=storage_limit
    )
    return SaveJobResponse(job=job, savedJobs=updated["savedJobs"])


@router.delete("/api/vault/jobs", response_model=ClearStorageResponse)
async def clear_saved_jobs(user: Dict[str, Any] = Depends(get_current_user)) -> ClearStorageResponse:
    """Bulk-clear the ENTIRE savedJobs bucket — one surgical ``$set``."""
    buckets = await clear_storage_bucket(str(user["google_sub"]), "savedJobs")
    return ClearStorageResponse(bucket="jobs", cleared=True, **buckets)


@router.delete("/api/vault/jobs/{job_id}", response_model=DeleteJobUnitResponse)
async def delete_saved_job(
    job_id: str, user: Dict[str, Any] = Depends(get_current_user)
) -> DeleteJobUnitResponse:
    """Delete ONLY the jobId unit (atomic ``$pull``) — siblings untouched.

    404 when nothing matched.
    """
    user_id = str(user["google_sub"])
    deleted = await pull_saved_job(user_id, job_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"No saved job with id '{job_id}'."
        )
    doc = await fetch_vault_document(user_id)
    storage_limit = resolve_storage_limit(doc or {})
    buckets = sanitize_artifact_buckets(doc or {}, limit=storage_limit)
    return DeleteJobUnitResponse(
        deletedId=str(job_id).strip(),
        deleted=True,
        savedJobs=buckets["savedJobs"],
    )


@router.patch("/api/vault/jobs/{job_id}/status", response_model=SaveJobResponse)
async def update_saved_job_status(
    job_id: str,
    body: UpdateJobStatusRequest,
    user: Dict[str, Any] = Depends(get_current_user),
) -> SaveJobResponse:
    """Phase 5 — update ONE saved job's application stage (in place).

    ``status`` must be one of 'Saved' | 'Applied' | 'Interviewing' |
    'Rejected / Closed' (400 on anything else). Marking "Applied" stamps
    ``appliedAt`` when still empty — the first Applied marking is the
    historical record and later stages never clear it. The job's position,
    jobId and savedAt are preserved; 404 on an unknown jobId.

    Phase 5 final polish — the OPTIONAL ``appliedResumeId`` +
    ``appliedResumeTitle`` attach the Vault resume version the user
    submitted (the /view_resume and /karman_o_meter "Apply to Saved Job"
    flows pass the active resume's identity). Non-blank values win;
    omitted values keep the stored record and later stages never erase
    the provenance.
    """
    user_id = str(user["google_sub"])
    buckets, storage_limit = await read_storage(user_id)
    items, found, job = set_job_status(
        buckets["savedJobs"],
        job_id,
        body.status,
        applied_resume_id=body.appliedResumeId,
        applied_resume_title=body.appliedResumeTitle,
    )
    if not found:
        raise HTTPException(
            status_code=404, detail=f"No saved job with id '{job_id}'."
        )
    updated = await write_artifact_buckets(
        user_id, {**buckets, "savedJobs": items}, limit=storage_limit
    )
    return SaveJobResponse(job=job, savedJobs=updated["savedJobs"])


@router.delete("/api/vault/resumes", response_model=ClearStorageResponse)
async def clear_saved_resumes(
    user: Dict[str, Any] = Depends(get_current_user),
) -> ClearStorageResponse:
    """Bulk-clear the ENTIRE savedResumes bucket — one surgical ``$set``.

    The 7 profile sections, the stored ``maxStorageLimit`` and the other
    buckets are NEVER touched; the full post-clear state is served for a
    one-shot frontend sync.
    """
    buckets = await clear_storage_bucket(str(user["google_sub"]), "savedResumes")
    return ClearStorageResponse(bucket="resumes", cleared=True, **buckets)


@router.delete("/api/vault/jds", response_model=ClearStorageResponse)
async def clear_saved_jds(user: Dict[str, Any] = Depends(get_current_user)) -> ClearStorageResponse:
    """Bulk-clear the ENTIRE savedJDs bucket — one surgical ``$set``."""
    buckets = await clear_storage_bucket(str(user["google_sub"]), "savedJDs")
    return ClearStorageResponse(bucket="jds", cleared=True, **buckets)