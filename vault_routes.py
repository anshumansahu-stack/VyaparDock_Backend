"""Master Profile Vault endpoints (Subphase 2B).

  GET /api/vault — fetch the authenticated user's master_vault document
                   (canonical empty shape when uninitialized) + completion.
  PUT /api/vault — persist the full vault: every write runs through
                   vault_store.sanitize_vault_payload (strict personalDetails
                   schema, canonical skill-tag casing via the existing
                   step6 pipeline, stable vault_ids) and returns the stored
                   document with the updated completion percentage + band.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request

from auth_session import get_current_user, read_session_token
from auth_vault_schemas import (
    ProjectIngestRequest,
    ProjectIngestResponse,
    QuickCraftAutoSelectRequest,
    QuickCraftAutoSelectResponse,
    VaultPayload,
    VaultResponse,
)
from database import get_database
from pipeline.step6_resumeGenerator import (
    ResumeGeneratorConfigError,
    ResumeGeneratorUpstreamError,
)
from pipeline.step7_projectIngest import generate_project_ingest
from pipeline.step8_quickcraftAutoSelect import (
    QUICKCRAFT_VAULT_SECTIONS,
    generate_quickcraft_auto_select,
)
from vault_store import (
    compute_completion,
    completion_band,
    fetch_vault_document,
    sanitize_vault_payload,
    save_vault_document,
)

router = APIRouter(tags=["Vault"])


@router.get("/api/vault", response_model=VaultResponse)
async def get_vault(user: Dict[str, Any] = Depends(get_current_user)) -> VaultResponse:
    """Fetch the authenticated user's master_vault + completion."""
    vault = await fetch_vault_document(str(user["google_sub"]))
    if vault is None:
        # Uninitialized vault (e.g. a user from before the vault feature):
        # serve the canonical empty 7-section shape so the editor always has
        # a complete document to work with.
        vault = sanitize_vault_payload({})
    completion = compute_completion(vault)
    return VaultResponse(vault=vault, completion=completion, band=completion_band(completion))


@router.put("/api/vault", response_model=VaultResponse)
async def put_vault(
    payload: VaultPayload,
    user: Dict[str, Any] = Depends(get_current_user),
) -> VaultResponse:
    """Persist the full master_vault (sanitized) + return updated completion."""
    cleaned = sanitize_vault_payload(payload.model_dump())
    stored = await save_vault_document(str(user["google_sub"]), cleaned)
    completion = compute_completion(stored)
    return VaultResponse(vault=stored, completion=completion, band=completion_band(completion))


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
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc