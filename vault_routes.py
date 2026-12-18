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

from typing import Any, Dict

from fastapi import APIRouter, Depends

from auth_session import get_current_user
from auth_vault_schemas import VaultPayload, VaultResponse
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