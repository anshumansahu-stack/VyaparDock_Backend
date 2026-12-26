"""Standalone Pydantic response schemas for the Karmanometer API.

The FastAPI ``main.py`` module uses :class:`AnalyseResponse` for successful
analysis responses, :class:`HealthResponse` for the health endpoint, and
:class:`ErrorResponse` to document human-readable HTTP error details. The
``/analyse`` request remains multipart form data and is intentionally not
represented by a JSON request model here.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


ScoringMethod = Literal["cosine", "coverage"]
"""Supported scoring formulas selectable by the API client."""


class DiagnosticScores(BaseModel):
    """Scaled 0-100 diagnostic scores for both scoring formulas."""

    cosine: float = Field(
        ge=0.0,
        le=100.0,
        description="TF-IDF cosine score scaled to the 0.0-100.0 range.",
    )
    coverage: float = Field(
        ge=0.0,
        le=100.0,
        description="Log-weighted coverage score scaled to the 0.0-100.0 range.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"cosine": 72.0, "coverage": 82.0}
        }
    )


class DiagnosticSummary(BaseModel):
    """Counts summarizing the job description skill sets."""

    total_jd_skills: int = Field(
        ge=0,
        description="Total number of recognized skills in the job description.",
    )
    matched_jd_skills: int = Field(
        ge=0,
        description="Number of job description skills matched in the resume.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"total_jd_skills": 4, "matched_jd_skills": 2}
        }
    )



class AnalyseResponse(BaseModel):
    """Validated JSON payload returned after resume-to-JD analysis.

    ``main.py`` constructs this model after parsing the uploaded resume and
    submitted job description. It includes the primary and alternate scores,
    skill and keyword gaps, and optional input-size metadata for the UI.
    """

    score: float = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Primary resume-to-JD match score on a 0.0 to 10.0 scale.",
    )
    secondary_score: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description=(
            "Alternate formula match score (0.0 to 10.0) so the UI can toggle "
            "between cosine and coverage without re-uploading."
        ),
    )
    scoring_method: ScoringMethod = Field(
        default="cosine",
        description="Formula used to compute the primary score ('cosine' or 'coverage').",
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Approved skills found in both the resume and the job description.",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Approved skills required by the job description that are missing "
            "from the resume."
        ),
    )
    missing_keywords: list[str] = Field(
        default_factory=list,
        description=(
            "Important non-skill contextual terms from the job description "
            "missing from the resume."
        ),
    )
    matched_keywords: list[str] = Field(
        default_factory=list,
        description=(
            "Important non-skill contextual terms from the job description "
            "that are present in the resume."
        ),
    )
    scores: DiagnosticScores = Field(
        default_factory=lambda: DiagnosticScores(cosine=0.0, coverage=0.0),
        description="Both scoring metrics scaled to the 0.0-100.0 range.",
    )
    summary_counts: DiagnosticSummary = Field(
        default_factory=lambda: DiagnosticSummary(
            total_jd_skills=0, matched_jd_skills=0
        ),
        description="Summary counts of job description skills.",
    )
    job_title: str | None = Field(
        default=None,
        description=(
            "Job title used for the analysis — the explicit form override when "
            "provided, else the deterministically extracted title, else None "
            "(Phase 6: the hardcoded 'Data Analyst' fallback is gone, so the "
            "frontend hides the Target Role badge cleanly when no title can be "
            "reliably inferred)."
        ),
    )
    extractedJobTitle: str | None = Field(
        default=None,
        description=(
            "Phase 6 — the job title extracted directly from the pasted JD "
            "text via deterministic header/pattern extraction ('Job Title: X' "
            "labels, 'hiring [X]' phrases, heading-style first lines such as "
            "'Technical Executive — Young Professional Programme'). None when "
            "no title can be reliably inferred or an explicit override was "
            "supplied — never a fabricated role."
        ),
    )
    jd_skill_count: int = Field(
        ...,
        ge=0,
        description="Total number of recognized skills extracted from the job description.",
    )
    matched_skill_count: int = Field(
        ...,
        ge=0,
        description="Number of recognized job description skills matched in the resume.",
    )
    resume_char_count: int | None = Field(
        default=None,
        ge=0,
        description="Character count of extracted resume text.",
    )
    jd_char_count: int | None = Field(
        default=None,
        ge=0,
        description="Character count of the submitted job description text.",
    )
    extracted_resume_text: str = Field(
        default="",
        description=(
            "Raw text extracted from the uploaded resume PDF. Exposed so the "
            "frontend can feed it straight into POST /generate-resume-draft "
            "without a second upload."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "score": 7.4,
                "secondary_score": 6.7,
                "scoring_method": "cosine",
                "matched_skills": ["python", "sql"],
                "missing_skills": ["docker"],
                "matched_keywords": ["reporting"],
                "missing_keywords": ["pipelines", "stakeholders"],
                "scores": {"cosine": 74.0, "coverage": 67.0},
                "summary_counts": {"total_jd_skills": 3, "matched_jd_skills": 2},
                "job_title": "Data Analyst",
                "jd_skill_count": 3,
                "matched_skill_count": 2,
                "resume_char_count": 3420,
                "jd_char_count": 1850,
                "extracted_resume_text": "Ada Lovelace\nada@example.com\n...",
            }
        }
    )


class HealthResponse(BaseModel):
    """Health endpoint payload returned by ``main.py``."""

    status: str = Field(default="ok", description="Service health status.")
    skills_loaded: int = Field(
        ...,
        ge=0,
        description="Total count of active skills loaded into memory.",
    )

    model_config = ConfigDict(
        json_schema_extra={"example": {"status": "ok", "skills_loaded": 512}}
    )


class ErrorResponse(BaseModel):
    """Documented error payload matching FastAPI HTTPException details."""

    detail: str = Field(
        ...,
        description="Human-readable error explanation matching FastAPI HTTPException responses.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"detail": "Uploaded file must be a valid PDF."}
        }
    )


class SuggestedSkillGroup(BaseModel):
    """A semantically categorized pool of unverified suggested skills.

    Suggested skills returned by ``POST /generate-resume-draft`` are staged
    here — completely separate from ``draft.technicalskills`` — so they never
    appear on the rendered CV until the user explicitly accepts them in the
    Garud review popover.
    """

    category: str = Field(
        ...,
        description=(
            "Semantic technical category name such as 'Languages', "
            "'Frameworks & Libraries', 'Databases', 'Cloud & DevOps' or "
            "'Data & BI Tools'."
        ),
    )
    skills: List[str] = Field(
        default_factory=list,
        description="Unverified skill strings staged for user review (never on the CV yet).",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"category": "Databases", "skills": ["MySQL", "PostgreSQL"]}
        }
    )


class ResumeDraftRequest(BaseModel):
    """JSON request body for ``POST /generate-resume-draft``.

    The frontend sends the raw resume text previously returned by
    ``/analyse`` (``extracted_resume_text``) so no second PDF upload is
    needed — but only on the initial draft (Iteration 1). During iterative
    refinement turns the frontend sends ``current_draft`` (the latest live
    form JSON, including manual edits and accepted skills) plus a natural
    language ``refinement_instruction``; ``resume_text`` is then optional and
    serves strictly as read-only background fact verification.
    """

    resume_text: Optional[str] = Field(
        default="",
        description=(
            "Raw text extracted from the user's resume PDF. Required on the "
            "initial draft (when ``current_draft`` is None); optional on "
            "refinement turns, where it is used only as read-only background "
            "fact verification and never overwrites ``current_draft``."
        ),
    )
    job_description: str = Field(
        ...,
        description="Target job description the resume should be tailored to.",
    )
    job_title: Optional[str] = Field(
        default="",
        description="Optional target job title (e.g. 'Data Analyst Intern').",
    )
    matched_skills: List[str] = Field(
        default_factory=list,
        description="Skills found in both the resume and the job description.",
    )
    missing_skills: List[str] = Field(
        default_factory=list,
        description="Job description skills missing from the resume.",
    )
    current_draft: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "The current resume draft JSON (including manual user edits). "
            "When provided together with ``refinement_instruction``, the model "
            "refines this draft instead of generating from scratch."
        ),
    )
    refinement_instruction: Optional[str] = Field(
        default=None,
        description=(
            "Natural language refinement instruction, e.g. 'Quantify bullets "
            "with metrics' or 'Focus on SQL and Power BI'."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "resume_text": "Ada Lovelace\nada@example.com\n+91 98765 43210\n...",
                "job_description": "We are hiring a Data Analyst Intern...",
                "job_title": "Data Analyst Intern",
                "matched_skills": ["python", "sql"],
                "missing_skills": ["power bi", "tableau"],
                "current_draft": None,
                "refinement_instruction": None,
            }
        }
    )


class ResumeDraftResponse(BaseModel):
    """Response of ``POST /generate-resume-draft``.

    ``draft`` is guaranteed by the deterministic sanitizer in
    ``pipeline/step6_resumeGenerator.py`` to contain all 19 top-level keys of
    the frontend ``Create_Resume`` schema with exact casing and no ``null``
    values.
    """

    draft: Dict[str, Any] = Field(
        ...,
        description=(
            "Validated, normalized resume JSON matching the Create_Resume "
            "form schema (19 top-level keys, lowercase keys except currRole, "
            "currOrg, startDate, endDate, isCurrent, skillList)."
        ),
    )
    warnings: List[str] = Field(
        default_factory=list,
        description=(
            "Transparency/verification notes, e.g. [VERIFY]-tagged suggested "
            "skills or missing required contact fields."
        ),
    )
    iteration: int = Field(
        ...,
        ge=1,
        description=(
            "1 for the initial draft; incremented (2, 3, ...) when the request "
            "refined a provided ``current_draft``."
        ),
    )
    suggested_skill_groups: List[SuggestedSkillGroup] = Field(
        default_factory=list,
        description=(
            "Semantically categorized pools of unverified missing-skill "
            "suggestions staged for interactive review in the Garud popover — "
            "kept entirely separate from ``draft.technicalskills`` so the CV "
            "preview stays 100% clean and verified."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "draft": {"firstname": "Ada", "lastname": "Lovelace"},
                "warnings": ["Required field 'phone' is empty ..."],
                "iteration": 1,
                "suggested_skill_groups": [
                    {"category": "Databases", "skills": ["MySQL", "PostgreSQL"]},
                    {"category": "Data & BI Tools", "skills": ["Tableau"]},
                ],
            }
        }
    )