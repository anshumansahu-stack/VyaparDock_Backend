"""Pydantic models for the Subphase 2B Auth + Master Profile Vault API.

The vault payload is deliberately aligned 1:1 with the frontend
``create_resume`` JSON schema (the exact 13 ``personalDetails`` keys and the
per-section item keys enforced by ``pipeline/step6_resumeGenerator.py``), so
a stored vault document can seed the builder with zero translation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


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
    """``{ bullets, suggestedSkills, warnings, extracted* }`` — reviewable, never auto-applied.

    ``suggestedSkills`` are canonical-cased (canonicalTags.json) and verified
    present in the source material; ``warnings`` carry the zero-hallucination
    guardrail notes (fabricated-metric flags, dropped unverifiable candidates,
    existing-skill dedupes, proof-fetch fallbacks, discarded README metadata).

    The ``extracted*`` fields (FINAL v2 polish) surface a project's title and
    timeline ONLY when explicitly stated in the source material — each is
    deterministically validated (title must appear verbatim; dates must match
    the vault YYYY-MM / YYYY-MM-DD format AND appear in the source; "Present"
    is allowed for the end date only when the source says so) and blanked to
    "" otherwise. The frontend auto-fills them into EMPTY project fields only.
    """

    bullets: List[str] = Field(default_factory=list, description="2-4 ATS-friendly bullet points.")
    suggestedSkills: List[str] = Field(
        default_factory=list,
        description="Canonical-cased skills explicitly present in the source (user accepts/merges).",
    )
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")
    extractedTitle: str = Field(
        default="",
        max_length=200,
        description="Project title when explicitly stated in the source, else \"\" (never guessed).",
    )
    extractedStartDate: str = Field(
        default="",
        description="Start date in the vault YYYY-MM / YYYY-MM-DD format when explicitly stated, else \"\".",
    )
    extractedEndDate: str = Field(
        default="",
        description="End date (YYYY-MM / YYYY-MM-DD / \"Present\") when explicitly stated, else \"\".",
    )


class QuickCraftAutoSelectRequest(BaseModel):
    """Body of ``POST /api/vault/quickcraft/auto-select`` (Subphase 2D).

    The authenticated user's MongoDB ``master_vault`` WINS when a valid session
    cookie is present; ``vault`` is the documented fallback (guest/offline/test
    flows). ``currentCanvasIds`` lists vault_ids already placed on the
    QuickCraft canvas so the section caps account for them.
    """

    jobDescription: str = Field(
        default="",
        description="Target job description pasted into the QuickCraft Garud modal.",
    )
    vault: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional Master Vault fallback (canonical master_vault shape).",
    )
    currentCanvasIds: List[str] = Field(
        default_factory=list,
        description="vault_ids already placed on the QuickCraft canvas.",
    )


class QuickCraftAutoSelectResponse(BaseModel):
    """``{ selectedIds, matchSummary, warnings }`` — deterministic-validated.

    ``selectedIds`` maps sectionKey -> selected vault_ids (personalDetails
    first when available). Every id is guaranteed to exist in the user's
    Master Vault (or be the personalDetails sentinel); caps and 1-entry
    minimums are enforced server-side regardless of model output.
    """

    selectedIds: Dict[str, List[str]] = Field(default_factory=dict)
    matchSummary: str = Field(default="", description="Garud's 1-2 sentence JD-fit summary.")
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")


# ---------------------------------------------------------------------------
# Subphase 2E — per-entry granular refinement (POST /api/resume/refine-entry)
# FINAL v2.1 mode matrix: experiences/projects accept the four Garud actions
# (brief / detailed / technical / plain_clear) plus "moderate" as a
# backward-compatible alias (legacy callers + the /vault Enhance button);
# positionsOfResponsibility/achievements accept enhance_oneliner ONLY. The
# education + skills sections were REMOVED from the surface (their AI refine
# buttons are gone from /create_resume) — any request naming them is rejected
# with HTTP 422 by the Literal validators below.
# ---------------------------------------------------------------------------

# The refinable sections and their STRICT mode pairings. Anything else
# (including an unknown section or mode) is rejected with HTTP 422 by the
# Pydantic validators below.
ENTRY_SECTION_MODES: Dict[str, tuple] = {
    "experiences": ("brief", "detailed", "moderate", "technical", "plain_clear"),
    "projects": ("brief", "detailed", "moderate", "technical", "plain_clear"),
    "positionsOfResponsibility": ("enhance_oneliner",),
    "achievements": ("enhance_oneliner",),
}


class EntryRefineRequest(BaseModel):
    """Body of ``POST /api/resume/refine-entry`` (Subphase 2E, FINAL v2.1).

    ``entry`` is the SINGLE entry object being refined, in the canonical
    create_resume/vault item shape (e.g. ``{ jobtitle, employer, jobdescription,
    ... }`` for experiences). Every key the user did not ask to refine passes
    through the endpoint UNCHANGED — the model may only rewrite the section's
    description field.
    """

    section: Literal[
        "experiences",
        "projects",
        "positionsOfResponsibility",
        "achievements",
    ] = Field(..., description="The resume section the entry belongs to.")
    mode: Literal[
        "brief",
        "detailed",
        "moderate",
        "technical",
        "plain_clear",
        "enhance_oneliner",
    ] = Field(
        ...,
        description="Refinement depth — strictly paired with the section (see ENTRY_SECTION_MODES).",
    )
    entry: Dict[str, Any] = Field(
        default_factory=dict,
        description="The single entry object being refined (canonical item shape).",
    )

    @model_validator(mode="after")
    def _validate_section_mode_pairing(self) -> "EntryRefineRequest":
        """Strict section-mode validation — a mismatch is an HTTP 422."""
        allowed = ENTRY_SECTION_MODES.get(self.section, ())
        if self.mode not in allowed:
            raise ValueError(
                f"mode '{self.mode}' is not allowed for section '{self.section}' — "
                f"expected one of {list(allowed)}."
            )
        return self


class EntryRefineResponse(BaseModel):
    """``{ refinedEntry, warnings }`` — guardrail-validated, never auto-applied.

    ``refinedEntry`` keeps EVERY original key of the input entry (dates, flags,
    orgs, vault_ids …) unchanged; only the section's description field carries
    the model's refined text. ``warnings`` carry the zero-hallucination
    guardrail notes (stripped fabricated percentages, flagged new metrics,
    stripped out-of-stack skills, bullet-count deviations).
    """

    refinedEntry: Dict[str, Any] = Field(
        default_factory=dict, description="The refined entry (same canonical shape as the input)."
    )
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")


# ---------------------------------------------------------------------------
# FINAL v2 — Master Vault 10-slot artifact buckets
# (savedJDs / savedResumes / savedCoverLetters — newest-first, max 10 each)
# ---------------------------------------------------------------------------


class SavedJDItem(BaseModel):
    """One stored job description (savedJDs bucket — newest first, max 10).

    Identical normalized JD text bumps the existing entry (stable ``id``) to
    the top instead of duplicating; ``title``/``company`` are auto-derived
    from the JD's first line when the saver omits them.
    """

    id: str = Field(..., description="Stable artifact UUID (bump-to-top keeps it).")
    title: str = Field(default="", description="Role/company preview title.")
    company: str = Field(default="", description="Company preview (\"\" when not derivable).")
    text: str = Field(default="", description="The full JD text.")
    updatedAt: str = Field(default="", description="ISO-8601 UTC timestamp of the last save/bump.")


class SavedResumeItem(BaseModel):
    """One stored tailored create_resume JSON snapshot (savedResumes — newest first, max 10).

    Re-saving the same ``label`` (or posting an explicit ``id``) refreshes the
    snapshot in place instead of duplicating it.
    """

    id: str = Field(..., description="Stable artifact UUID.")
    label: str = Field(default="", description="Human label shown in Resume Storage.")
    template: str = Field(default="classic", description="The saved template id (classic/modern/minimal).")
    resumeData: Dict[str, Any] = Field(
        default_factory=dict,
        description="The tailored create_resume JSON snapshot (19-key draft, imageUrl included when present).",
    )
    updatedAt: str = Field(default="", description="ISO-8601 UTC timestamp of the last save/update.")


class SavedCoverLetterItem(BaseModel):
    """One stored cover letter (savedCoverLetters — newest first, max 10).

    The schema + endpoints are live while the frontend UI shows
    "Under Construction — Coming Soon".
    """

    id: str = Field(..., description="Stable artifact UUID.")
    title: str = Field(default="", description="Cover letter title.")
    company: str = Field(default="", description="Target company.")
    role: str = Field(default="", description="Target role.")
    content: str = Field(default="", description="The full cover letter text.")
    updatedAt: str = Field(default="", description="ISO-8601 UTC timestamp of the last save/update.")


class SaveJDRequest(BaseModel):
    """Body of ``POST /api/vault/artifacts/jd`` — save or bump a JD."""

    text: str = Field(default="", description="Full JD text (required — 400 when blank).")
    title: str = Field(
        default="",
        description="Optional title — auto-derived from the first JD line when omitted.",
    )
    company: str = Field(
        default="",
        description="Optional company — auto-derived from the first JD line when omitted.",
    )


class SaveJDResponse(BaseModel):
    """``{ savedJDs }`` — the updated bucket (newest first, max 10)."""

    savedJDs: List[SavedJDItem] = Field(default_factory=list)


class SaveResumeRequest(BaseModel):
    """Body of ``POST /api/vault/artifacts/resume`` — save or update a snapshot."""

    label: str = Field(
        default="",
        description="Optional label — a deterministic timestamp fallback is minted when omitted.",
    )
    template: str = Field(default="classic", description="Template id stored with the snapshot.")
    resumeData: Dict[str, Any] = Field(
        default_factory=dict,
        description="The tailored create_resume JSON snapshot (required — 400 when empty).",
    )
    id: str = Field(
        default="",
        description="Optional explicit update target — an existing artifact with this id is refreshed in place.",
    )


class SaveResumeResponse(BaseModel):
    """``{ savedResumes }`` — the updated bucket (newest first, max 10)."""

    savedResumes: List[SavedResumeItem] = Field(default_factory=list)


class SaveCoverLetterRequest(BaseModel):
    """Body of ``POST /api/vault/artifacts/cover-letter`` — save or update a letter."""

    title: str = Field(default="", description="Cover letter title.")
    company: str = Field(default="", description="Target company.")
    role: str = Field(default="", description="Target role.")
    content: str = Field(default="", description="Full cover letter text (required — 400 when blank).")
    id: str = Field(default="", description="Optional explicit update target.")


class SaveCoverLetterResponse(BaseModel):
    """``{ savedCoverLetters }`` — the updated bucket (newest first, max 10)."""

    savedCoverLetters: List[SavedCoverLetterItem] = Field(default_factory=list)


class DeleteArtifactResponse(BaseModel):
    """``DELETE /api/vault/artifacts/{bucket}/{item_id}`` result.

    ``bucket`` echoes the normalized bucket slug ('jd' | 'resume' |
    'cover-letter'); ONLY the matching list key is populated (the other two
    stay empty) so callers pick the updated list by bucket.
    """

    bucket: str = Field(..., description="Normalized bucket slug: 'jd' | 'resume' | 'cover-letter'.")
    deletedId: str = Field(default="", description="The removed artifact id.")
    deleted: bool = Field(default=False, description="True — a 404 fires when nothing matched.")
    savedJDs: List[SavedJDItem] = Field(default_factory=list)
    savedResumes: List[SavedResumeItem] = Field(default_factory=list)
    savedCoverLetters: List[SavedCoverLetterItem] = Field(default_factory=list)