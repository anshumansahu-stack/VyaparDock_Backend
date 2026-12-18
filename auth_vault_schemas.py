"""Pydantic models for the Subphase 2B Auth + Master Profile Vault API.

The vault payload is deliberately aligned 1:1 with the frontend
``create_resume`` JSON schema (the exact 13 ``personalDetails`` keys and the
per-section item keys enforced by ``pipeline/step6_resumeGenerator.py``), so
a stored vault document can seed the builder with zero translation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class GoogleAuthRequest(BaseModel):
    """Body of ``POST /api/auth/google`` — the Google ID token from the
    ``@react-oauth/google`` credential response."""

    credential: str = Field(
        ...,
        min_length=1,
        description="Google ID token (the OAuth credential response).",
    )


class UserOut(BaseModel):
    """Public shape of a ``users`` collection document."""

    google_sub: str
    email: str = ""
    name: str = ""
    avatar_url: str = ""
    created_at: Optional[datetime] = None
    last_login_at: Optional[datetime] = None


class VaultPayload(BaseModel):
    """Body of ``PUT /api/vault`` — the full master_vault document.

    Every section is optional; missing sections sanitize to ``""`` / ``[]``.
    Item keys mirror the ``create_resume`` schema exactly. ``vault_id`` values
    round-trip unchanged (stable identity across saves); omitted ones are
    generated server-side.
    """

    personalDetails: Dict[str, Any] = Field(default_factory=dict)
    education: List[Dict[str, Any]] = Field(default_factory=list)
    experiences: List[Dict[str, Any]] = Field(default_factory=list)
    projects: List[Dict[str, Any]] = Field(default_factory=list)
    technicalSkills: List[Dict[str, Any]] = Field(default_factory=list)
    responsibilities: List[Dict[str, Any]] = Field(default_factory=list)
    achievements: List[Dict[str, Any]] = Field(default_factory=list)


class AuthSessionResponse(BaseModel):
    """``{ user, vault, completion }`` (+ ring band) returned by
    ``POST /api/auth/google`` and ``GET /api/auth/me``."""

    user: UserOut
    vault: Dict[str, Any]
    completion: int = Field(..., ge=0, le=100, description="Weighted 0-100 vault completion.")
    band: str = Field(
        ...,
        description="Completion color band for the Naukri-style ring: "
        "'red' (<40), 'amber' (40-79), 'green' (>=80).",
    )


class VaultResponse(BaseModel):
    """``{ vault, completion }`` (+ band) returned by ``GET/PUT /api/vault``."""

    vault: Dict[str, Any]
    completion: int = Field(..., ge=0, le=100)
    band: str


class MessageResponse(BaseModel):
    """Simple ``{ status, detail }`` payload (e.g. ``POST /api/auth/logout``)."""

    status: str = "ok"
    detail: str = ""


class ProjectIngestRequest(BaseModel):
    """Body of ``POST /api/vault/projects/ingest`` (Subphase 2C — smart ingestion).

    ``projectType`` extends the create_resume project contract; the vault
    persists two optional companion fields per project entry — ``proofUrl``
    (live / public Google-Drive proof-of-work link) and ``sourceNotes`` (the
    raw README/notes text fed to Garud). Fully backward-compatible: legacy
    entries default to ``projectType="technical"`` with empty strings, and the
    step6 draft schema (``/generate-resume-draft``, /create_resume,
    /quick_craft, /karman_o_meter) is untouched.
    """

    projectType: Literal["technical", "non_technical"] = Field(
        default="technical",
        description="'technical' (README-driven) or 'non_technical' (proof-of-work driven).",
    )
    title: str = Field(default="", max_length=200, description="Optional project title context.")
    rawText: str = Field(
        default="",
        description="README.md markdown (technical) or project notes/summary (non-technical).",
    )
    proofUrl: str = Field(
        default="",
        max_length=300,
        description="Optional http(s) proof-of-work URL (live link / public Drive).",
    )
    existingSkills: List[str] = Field(
        default_factory=list,
        description="Current project skillstack + user's vault skills (dedupe context).",
    )


class ProjectIngestResponse(BaseModel):
    """``{ bullets, suggestedSkills, warnings }`` — reviewable, never auto-applied.

    ``suggestedSkills`` are canonical-cased (canonicalTags.json) and verified
    present in the source material; ``warnings`` carry the zero-hallucination
    guardrail notes (fabricated-metric flags, dropped unverifiable candidates,
    existing-skill dedupes, proof-fetch fallbacks).
    """

    bullets: List[str] = Field(default_factory=list, description="2-4 ATS-friendly bullet points.")
    suggestedSkills: List[str] = Field(
        default_factory=list,
        description="Canonical-cased skills explicitly present in the source (user accepts/merges).",
    )
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")