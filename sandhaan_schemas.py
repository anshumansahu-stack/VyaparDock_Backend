"""Pydantic models for the Phase 3A Sandhaan job-search API.

Lives at the backend root next to ``auth_vault_schemas.py`` — the repo's
established flat-module convention (there is no ``schemas/`` package). All
shapes are additive: the ``create_resume`` / ``master_vault`` JSON contracts
are untouched, and the save-JD response reuses the existing ``SavedJDItem``
model so the frontend renders Sandhaan saves exactly like manual JD saves.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from auth_vault_schemas import SavedJDItem, SavedJobItem


class SandhaanSearchRequest(BaseModel):
    """Body of ``POST /api/sandhaan/search`` — the Sandhaan left-panel state.

    Every filter is optional; ``activeSkills`` are the user's currently active
    skill pills and drive both the Karman match scoring and (when ``query`` is
    blank) the search vocabulary. ``minMatchScore`` implements the
    "Only show jobs matching my skills (80%+ match)" toggle.
    """

    query: str = Field(default="", description="Role, title, company or keywords.")
    location: str = Field(default="", description="e.g. 'Bengaluru', 'Remote', 'Hybrid'.")
    jobType: Optional[str] = Field(default=None, description="'Full-time' | 'Internship' | 'Contract' | None.")
    experienceLevel: Optional[str] = Field(default=None, description="'entry' | 'mid' | 'senior' | None.")
    salaryMinLpa: Optional[float] = Field(
        default=None,
        description="Minimum salary in LPA (e.g. 5, 10, 18) — converted to INR salary_min upstream.",
    )
    datePostedDays: Optional[int] = Field(default=None, description="1 | 3 | 7 | 30.")
    workMode: Optional[str] = Field(default=None, description="'Remote' | 'Hybrid' | 'On-site' | None.")
    activeSkills: List[str] = Field(
        default_factory=list,
        description="The user's currently active skill pills in Sandhaan's left panel.",
    )
    minMatchScore: int = Field(default=0, ge=0, le=100, description="e.g. 80 for the 80%+ match toggle.")
    sortBy: Literal["best_match", "recent", "salary_high"] = Field(default="best_match")
    page: int = Field(default=1, ge=1)
    pageSize: int = Field(default=15, ge=1, le=50)


class SandhaanJobCard(BaseModel):
    """One normalized job listing (+ its Karman match payload).

    ``source`` is ``"adzuna"`` for live results and ``"seeded_fallback"`` for
    the seeded Indian dataset. ``matchedSkills`` / ``missingSkills`` /
    ``sourceVaultEntries`` / ``sourceVaultEntryLabels`` come from the Karman
    scorer; the labels let the expanded job window pass vault context
    directly to /quick_craft.
    """

    id: str = Field(default="", description="Provider-native listing id (seed ids are stable).")
    title: str = Field(default="")
    company: str = Field(default="")
    location: str = Field(default="")
    workMode: str = Field(default="", description="'Remote' | 'Hybrid' | 'On-site'.")
    jobType: str = Field(default="", description="'Full-time' | 'Internship' | 'Contract' | 'Part-time'.")
    experienceLevel: str = Field(default="", description="'entry' | 'mid' | 'senior' (empty for Adzuna).")
    salaryMinLpa: float = Field(default=0.0)
    salaryMaxLpa: float = Field(default=0.0)
    salaryDisplay: str = Field(default="", description="e.g. '₹6L - ₹12L'.")
    description: str = Field(default="")
    applyUrl: str = Field(
        default="",
        description="External application link (Jooble jobUrl / Adzuna redirectUrl; '' when the provider exposes none — the frontend hides Apply Now).",
    )
    postedDaysAgo: int = Field(default=0)
    postedAt: str = Field(default="", description="ISO-8601 posting timestamp.")
    source: str = Field(default="seeded_fallback", description="'adzuna' | 'seeded_fallback'.")
    matchScore: int = Field(default=0, ge=0, le=100, description="Karman skill-match coverage 0-100.")
    matchedSkills: List[str] = Field(default_factory=list)
    missingSkills: List[str] = Field(default_factory=list)
    sourceVaultEntries: List[str] = Field(
        default_factory=list, description="skillBags vault_ids that contributed to matchedSkills."
    )
    sourceVaultEntryLabels: List[str] = Field(
        default_factory=list, description="Display titles for sourceVaultEntries (parallel list)."
    )


class SandhaanSearchResponse(BaseModel):
    """``{ jobs, total, page, pageSize, provider }`` — one page of results."""

    jobs: List[SandhaanJobCard] = Field(default_factory=list)
    total: int = Field(default=0, description="Total matching listings before pagination.")
    page: int = Field(default=1)
    pageSize: int = Field(default=15)
    provider: str = Field(
        default="seeded_fallback",
        description="'jooble' | 'adzuna' | 'seeded_fallback'.",
    )
    cached: bool = Field(
        default=False,
        description="True when the job batch was served from the on-demand lazy TTL cache (no upstream HTTP call on this request).",
    )


class ProfileSkillsResponse(BaseModel):
    """``GET /api/sandhaan/profile-skills`` — aggregated, deduplicated skills.

    Combines the explicit ``technicalSkills`` categories with every
    ``skillBags`` value. ``backfilled`` is True when the stored master_vault
    document had no ``skillBags`` yet and the endpoint computed + persisted
    it on this call.
    """

    skills: List[str] = Field(default_factory=list, description="Sorted, deduplicated skill list.")
    entries: int = Field(default=0, description="Number of skillBags entries behind the list.")
    backfilled: bool = Field(default=False, description="True when skillBags were computed on this call.")


class SkillLibraryResponse(BaseModel):
    """``GET /api/skills/library`` — master skill-pill autocomplete results."""

    query: str = Field(default="", description="The (trimmed) query the results were computed for.")
    count: int = Field(default=0)
    results: List[str] = Field(default_factory=list, description="Canonical-cased skill tags.")


class NormalizeSkillsRequest(BaseModel):
    """Body of ``POST /api/skills/normalize`` — user-typed skill pills."""

    tags: List[str] = Field(default_factory=list, description="Raw tags to normalize (no hallucination).")


class NormalizeSkillsResponse(BaseModel):
    """``{ tags }`` — split, canonical-cased, deduplicated tags."""

    tags: List[str] = Field(default_factory=list)


class SaveSandhaanJDRequest(BaseModel):
    """Body of ``POST /api/sandhaan/save-jd`` — one-click job-card save.

    ``job`` is the full Sandhaan job card from the search response; the JD
    text is composed deterministically from its title/company/location/
    salary/description and rides the EXISTING savedJDs bucket rules (max 10,
    newest-first FIFO, identical-text dedupe with bump-to-top).
    """

    job: Dict[str, Any] = Field(
        default_factory=dict,
        description="The Sandhaan job card to save (title/company/description used).",
    )


class SaveSandhaanJDResponse(BaseModel):
    """``{ savedJDs }`` — the updated bucket (newest first, max 10)."""

    savedJDs: List[SavedJDItem] = Field(default_factory=list)


class SaveBothResponse(BaseModel):
    """``{ job, savedJobs, savedJDs }`` — Phase 5 "Save Both" result.

    ``POST /api/sandhaan/save-both`` writes BOTH buckets in ONE surgical
    ``$set`` (atomic per document): the job listing into savedJobs (Phase 5
    contract — jobId/matchScore/matchedSkills/missingSkills/status/appliedAt)
    and the deterministically composed JD text into savedJDs (the legacy
    dedupe/bump rules). Both buckets honour the per-user ``maxStorageLimit``.
    """

    job: SavedJobItem = Field(..., description="The saved/deduped job unit.")
    savedJobs: List[SavedJobItem] = Field(default_factory=list)
    savedJDs: List[SavedJDItem] = Field(default_factory=list)