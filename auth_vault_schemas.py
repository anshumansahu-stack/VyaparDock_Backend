"""Pydantic models for the Subphase 2B Auth + Master Profile Vault API.

The vault payload is deliberately aligned 1:1 with the frontend
``edit_resume`` (formerly ``create_resume``) JSON schema — the exact 14
``personalDetails`` keys (Phase 1 added the optional ``organisationalEmail``)
and the per-section item keys enforced by ``pipeline/step6_resumeGenerator.py``
— so a stored vault document can seed the builder with zero translation.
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
    """``{ vault, completion }`` (+ band + maxStorageLimit) from ``GET/PUT /api/vault``.

    Phase 3 — ``maxStorageLimit`` is the user's PER-BUCKET artifact slot cap
    (savedResumes / savedJDs / savedCoverLetters / savedJobs): default 10,
    scalable up to the hard system ceiling ``MAX_VAULT_STORAGE`` (20) for
    future premium tiers. The frontend renders the storage capacity bars
    ("4 / 10 slots used (40% Full)") and pre-checks "New Save in Vault"
    against it.
    """

    vault: Dict[str, Any]
    completion: int = Field(..., ge=0, le=100)
    band: str
    maxStorageLimit: int = Field(
        default=10,
        ge=1,
        description="Per-user artifact slot cap (default 10, hard ceiling 20).",
    )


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
    step6 draft schema (``/generate-resume-draft``, /edit_resume,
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

    Phase 2 — zero dead-end guarantee: when EVERY upstream AI gateway fails
    (502/503/504/429/timeout/empty after the full provider cascade), the
    deterministic local fallback synthesizes the bullets from the USER'S OWN
    source material (verbatim bullet lines / metric-rich sentences) and the
    skills from the deterministic canonical dictionary scan — ``extracted*``
    metadata is NEVER guessed in fallback mode (stays "") — and the response
    is flagged ``fallbackUsed: true`` + ``fallbackReason`` (200 OK — never a
    dead-end 503). The healthy AI path always answers ``fallbackUsed: false``.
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
    fallbackUsed: bool = Field(
        default=False,
        description=(
            "True when every upstream AI gateway failed and the deterministic "
            "local synthesis (verbatim source bullets + dictionary-scan skills) "
            "produced this result instead."
        ),
    )
    fallbackReason: str = Field(
        default="",
        description='Human-readable reason ("" unless fallbackUsed).',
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
    """``{ selectedIds, matchSummary, warnings, fallbackUsed, fallbackReason }``
    — deterministic-validated.

    ``selectedIds`` maps sectionKey -> selected vault_ids (personalDetails
    first when available). Every id is guaranteed to exist in the user's
    Master Vault (or be the personalDetails sentinel); caps and 1-entry
    minimums are enforced server-side regardless of model output.

    Purification — zero dead-end guarantee: when EVERY upstream AI gateway
    fails (502/timeout/empty after the full provider cascade), the selection
    is produced by the deterministic local matcher and the response is flagged
    ``fallbackUsed: true`` + ``fallbackReason`` (200 OK — never a dead-end
    502). The healthy AI path always answers ``fallbackUsed: false``.
    """

    selectedIds: Dict[str, List[str]] = Field(default_factory=dict)
    matchSummary: str = Field(default="", description="Garud's 1-2 sentence JD-fit summary.")
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")
    fallbackUsed: bool = Field(
        default=False,
        description=(
            "True when every upstream AI gateway failed and the deterministic "
            "local matcher (canonicalTags + skillBags + token overlap) produced "
            "this selection instead."
        ),
    )
    fallbackReason: str = Field(
        default="",
        description=(
            'Human-readable reason ("" unless fallbackUsed — e.g. "AI gateway '
            'busy — used fast local matcher").'
        ),
    )


# ---------------------------------------------------------------------------
# Subphase 2E — per-entry granular refinement (POST /api/resume/refine-entry)
# FINAL v2.1 mode matrix: experiences/projects accept the four Garud actions
# (brief / detailed / technical / plain_clear) plus "moderate" as a
# backward-compatible alias (legacy callers + the /vault Enhance button);
# positionsOfResponsibility/achievements accept enhance_oneliner ONLY. The
# education + skills sections were REMOVED from the surface (their AI refine
# buttons are gone from /edit_resume) — any request naming them is rejected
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
    """``{ refinedEntry, warnings, fallbackUsed, fallbackReason }`` — guardrail-validated, never auto-applied.

    ``refinedEntry`` keeps EVERY original key of the input entry (dates, flags,
    orgs, vault_ids …) unchanged; only the section's description field carries
    the model's refined text. ``warnings`` carry the zero-hallucination
    guardrail notes (stripped fabricated percentages, flagged new metrics,
    stripped out-of-stack skills, bullet-count deviations).

    Phase 2 — zero dead-end guarantee: when EVERY upstream AI gateway fails
    (502/503/504/429/timeout/empty after the full provider cascade), the
    deterministic local fallback keeps the entry's OWN description (only the
    bullet formatting is normalized — zero new facts) and the response is
    flagged ``fallbackUsed: true`` + ``fallbackReason`` (200 OK — never a
    dead-end 503). The healthy AI path always answers ``fallbackUsed: false``.
    """

    refinedEntry: Dict[str, Any] = Field(
        default_factory=dict, description="The refined entry (same canonical shape as the input)."
    )
    warnings: List[str] = Field(default_factory=list, description="Zero-hallucination guardrail notes.")
    fallbackUsed: bool = Field(
        default=False,
        description=(
            "True when every upstream AI gateway failed and the deterministic "
            "local fallback (entry kept, bullet formatting normalized) produced "
            "this result instead."
        ),
    )
    fallbackReason: str = Field(
        default="",
        description='Human-readable reason ("" unless fallbackUsed).',
    )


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

    Purification — ATOMIC FILE-LIKE resume units: every item now carries the
    full unit contract (``id`` = the stable ``resumeId`` file identity, the
    user-editable ``title`` filename, ``createdAt``/``updatedAt`` timestamps
    and the ISOLATED payload ``data``/``template``/``profileImage``/
    ``sectionOrder``) PLUS the legacy ``label``/``resumeData`` aliases
    (mirrors of ``title``/``data``) so every pre-Purification consumer and
    the FINAL v2 artifact endpoints keep working unchanged. Re-saving the
    same ``label`` (or posting an explicit ``id``) still refreshes the
    snapshot in place instead of duplicating it.
    """

    id: str = Field(..., description="Stable resumeId UUID — the atomic file identity.")
    label: str = Field(default="", description="Legacy alias of `title` (Resume Storage label).")
    title: str = Field(default="", description="User-editable filename (the unit title).")
    template: str = Field(default="classic", description="The saved template id (classic/modern/minimal).")
    resumeData: Dict[str, Any] = Field(
        default_factory=dict,
        description="Legacy alias of `data` — the tailored create_resume JSON snapshot.",
    )
    data: Dict[str, Any] = Field(
        default_factory=dict,
        description="The isolated canonical create_resume JSON payload (20-key draft, imageUrl included when present).",
    )
    createdAt: str = Field(default="", description="ISO-8601 UTC creation timestamp.")
    profileImage: str = Field(default="", description="The saved header photo/logo data URL ('' when none).")
    sectionOrder: List[str] = Field(
        default_factory=list,
        description="Ordered canonical create_resume section keys present in the payload.",
    )
    updatedAt: str = Field(default="", description="ISO-8601 UTC timestamp of the last save/update.")


class CreateResumeUnitRequest(BaseModel):
    """Body of ``POST /api/vault/resumes`` — create ONE new atomic resume unit.

    A fresh ``resumeId`` is assigned server-side; the 10-slot cap is enforced
    cleanly (HTTP 409 when full — never a silent FIFO eviction).
    """

    title: str = Field(
        default="",
        description="Filename — a deterministic minute-precision timestamp title is minted when omitted.",
    )
    data: Dict[str, Any] = Field(
        default_factory=dict,
        description="The canonical create_resume JSON payload (required — 400 when empty).",
    )
    template: str = Field(default="classic", description="The saved template id.")
    profileImage: str = Field(default="", description="Header photo/logo data URL ('' when none).")
    sectionOrder: List[str] = Field(
        default_factory=list,
        description="Ordered canonical create_resume section keys present in the payload.",
    )


class UpdateResumeUnitRequest(BaseModel):
    """Body of ``PUT /api/vault/resumes/{resumeId}`` — overwrite the unit IN PLACE.

    ``data`` is required (400 when empty); the payload + ``updatedAt`` are
    replaced atomically WITHOUT duplicating the unit. ``template`` /
    ``profileImage`` / ``sectionOrder`` are optional partial overrides
    (omitted → the stored value is preserved). The title is NEVER touched by
    PUT — renames ride PATCH.
    """

    data: Dict[str, Any] = Field(
        default_factory=dict,
        description="The new canonical create_resume JSON payload (required — 400 when empty).",
    )
    template: Optional[str] = Field(default=None, description="Optional template override.")
    profileImage: Optional[str] = Field(default=None, description="Optional profile-image override.")
    sectionOrder: Optional[List[str]] = Field(default=None, description="Optional section-order override.")


class RenameResumeUnitRequest(BaseModel):
    """Body of ``PATCH /api/vault/resumes/{resumeId}`` — rename the unit IN PLACE."""

    title: str = Field(
        default="",
        description="The new filename (required non-empty — 400 otherwise). `updatedAt` stays untouched (content unchanged).",
    )


class ResumeUnitResponse(BaseModel):
    """``{ resume, savedResumes }`` — the affected unit + the updated bucket."""

    resume: SavedResumeItem
    savedResumes: List[SavedResumeItem] = Field(default_factory=list)


class DeleteResumeUnitResponse(BaseModel):
    """``DELETE /api/vault/resumes/{resumeId}`` result — ONLY that unit is removed."""

    deletedId: str = Field(default="", description="The removed resumeId.")
    deleted: bool = Field(default=False, description="True — a 404 fires when nothing matched.")
    savedResumes: List[SavedResumeItem] = Field(default_factory=list)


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


class SavedJobItem(BaseModel):
    """One stored Sandhaan job listing (savedJobs bucket — Phase 5 contract).

    Saved via POST /api/vault/jobs (Save Job / Save Both) or the Apply Now
    tracking flow (``status: "Applied"`` auto-save); the deterministic JD
    ``text`` (title / company · location · salary / description) powers the
    Karman / QuickCraft handoffs from the Saved Jobs tab.

    Identity + dedupe: ``jobId`` (the provider-native listing id when the
    card carries one, else a minted UUID) — re-saving the same jobId /
    applyUrl / JD text bumps the existing entry in place (stable jobId,
    tracked status + appliedAt preserved). The bucket honours the per-user
    ``maxStorageLimit`` (409 when full — never a silent FIFO eviction).
    Legacy Phase 3 items (``id`` / ``url`` / ``updatedAt``) are migrated to
    this contract on every sanitize pass.
    """

    jobId: str = Field(..., description="Stable job identity (provider-native id or minted UUID).")
    title: str = Field(default="", description="Job role title.")
    company: str = Field(default="", description="Hiring company.")
    location: str = Field(default="", description="Job location.")
    salary: str = Field(default="", description="Display salary band (e.g. '₹6L - ₹12L').")
    source: str = Field(default="", description="Provider ('adzuna' | 'jooble' | 'seeded_fallback').")
    applyUrl: str = Field(default="", description="External apply link ('' when the provider exposes none).")
    matchScore: int = Field(default=0, ge=0, le=100, description="Karman skill-match coverage 0-100.")
    matchedSkills: List[str] = Field(default_factory=list, description="Matched JD skills at save time.")
    missingSkills: List[str] = Field(default_factory=list, description="Missing JD skills at save time.")
    status: str = Field(
        default="Saved",
        description="Application stage: 'Saved' | 'Applied' | 'Interviewing' | 'Rejected / Closed'.",
    )
    savedAt: str = Field(default="", description="ISO-8601 UTC timestamp of the original save.")
    appliedAt: str = Field(
        default="",
        description="ISO-8601 UTC timestamp set when the job is first marked 'Applied' ('' otherwise).",
    )
    appliedResumeId: str = Field(
        default="",
        description=(
            "Phase 5 final polish — the Vault resumeId of the resume version "
            "submitted with this application ('' when unknown). Attached via "
            "PATCH /api/vault/jobs/{jobId}/status; never cleared by later stages."
        ),
    )
    appliedResumeTitle: str = Field(
        default="",
        description=(
            "Phase 5 final polish — filename of the resume version submitted "
            "with this application ('' when unknown); the Saved Jobs tab "
            "renders it as the 'Applied with' provenance badge."
        ),
    )
    text: str = Field(default="", description="Deterministically composed JD text (Karman/QuickCraft handoffs).")


class SaveJobRequest(BaseModel):
    """Body of ``POST /api/vault/jobs`` — save ONE Sandhaan job card.

    Accepts the SandhaanJobCard field names directly (jobId / title /
    company / location / applyUrl / source / salary / description /
    matchScore / matchedSkills / missingSkills); the JD text is composed
    deterministically server-side (never invented).

    ``status`` is optional: omitted → the saved entry is "Saved" (a re-save
    of an existing jobId NEVER downgrades a tracked status); "Applied" (the
    Apply Now tracking flow) stamps ``appliedAt``. 400 when the card carries
    neither a title nor a description, or an unknown status.
    """

    jobId: str = Field(default="", description="Provider-native listing id (minted UUID when omitted).")
    title: str = Field(default="", description="Job role title.")
    company: str = Field(default="", description="Hiring company.")
    location: str = Field(default="", description="Job location.")
    applyUrl: str = Field(default="", description="External application link.")
    source: str = Field(default="", description="Provider tag ('adzuna' | 'jooble' | 'seeded_fallback').")
    salary: str = Field(default="", description="Display salary band.")
    description: str = Field(default="", description="Job description / summary (composes the JD text).")
    matchScore: int = Field(default=0, description="Karman skill-match coverage 0-100 (clamped).")
    matchedSkills: List[str] = Field(default_factory=list, description="Matched JD skills.")
    missingSkills: List[str] = Field(default_factory=list, description="Missing JD skills.")
    status: str = Field(
        default="",
        description="Optional explicit stage ('Saved' | 'Applied' | 'Interviewing' | 'Rejected / Closed').",
    )


class UpdateJobStatusRequest(BaseModel):
    """Body of ``PATCH /api/vault/jobs/{jobId}/status`` — the application stage.

    One of 'Saved' | 'Applied' | 'Interviewing' | 'Rejected / Closed'
    (400 on anything else). Marking "Applied" stamps ``appliedAt`` when it
    is still empty (the first Applied marking is the historical record —
    later stages never clear it).

    Phase 5 final polish — the OPTIONAL ``appliedResumeId`` +
    ``appliedResumeTitle`` attach the Vault resume version the user
    submitted (the /view_resume and /karman_o_meter "Apply to Saved Job"
    flows pass the active resume's identity so the Saved Jobs tab can
    track exactly which file was sent). Non-blank values win; omitted
    values keep the stored record.
    """

    status: str = Field(default="", description="The new application stage (required, validated).")
    appliedResumeId: str = Field(
        default="",
        description="Optional Vault resumeId of the submitted resume version (recorded, never invented).",
    )
    appliedResumeTitle: str = Field(
        default="",
        description="Optional filename of the submitted resume version (recorded, never invented).",
    )


class SaveJobResponse(BaseModel):
    """``{ job, savedJobs }`` — the saved unit + the updated bucket."""

    job: SavedJobItem = Field(..., description="The saved/deduped job unit.")
    savedJobs: List[SavedJobItem] = Field(default_factory=list)


class DeleteJobUnitResponse(BaseModel):
    """``DELETE /api/vault/jobs/{jobId}`` result — ONLY that job is removed."""

    deletedId: str = Field(default="", description="The removed job id.")
    deleted: bool = Field(default=False, description="True — a 404 fires when nothing matched.")
    savedJobs: List[SavedJobItem] = Field(default_factory=list)


class ClearStorageResponse(BaseModel):
    """Bulk-clear result — ``DELETE /api/vault/{resumes|jds|jobs}`` (Phase 3).

    ``bucket`` echoes the cleared surface ('resumes' | 'jds' | 'jobs'); the
    response serves ALL FOUR bucket lists (post-clear state, full legacy
    alias mirrors for savedResumes) so the frontend syncs every tab in one
    shot. Profile sections and the other buckets are NEVER touched.
    """

    bucket: str = Field(..., description="Cleared bucket slug: 'resumes' | 'jds' | 'jobs'.")
    cleared: bool = Field(default=True, description="True — the bucket is empty after the call.")
    savedJDs: List[SavedJDItem] = Field(default_factory=list)
    savedResumes: List[SavedResumeItem] = Field(default_factory=list)
    savedCoverLetters: List[SavedCoverLetterItem] = Field(default_factory=list)
    savedJobs: List[SavedJobItem] = Field(default_factory=list)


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