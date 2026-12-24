"""Per-entry resume refinement endpoints (Subphase 2E, FINAL v2.1 matrix).

  POST /api/resume/refine-entry — refines ONE resume entry via Garud:
    experiences / projects                  → brief / detailed / moderate
                                              (backward-compatible alias) /
                                              technical / plain_clear
    positionsOfResponsibility / achievements → enhance_oneliner
  The education + skills sections were REMOVED from the surface in FINAL v2.1
  — any request naming them is rejected with HTTP 422. The response is
  ``{ refinedEntry, warnings }`` — guardrail-validated, never auto-applied;
  the frontend applies it surgically to a single entry card.

Stateless AI transform (no DB writes, no auth gate — identical posture to
/generate-resume-draft and /api/vault/projects/ingest). Error mapping mirrors
the house pattern: 422 invalid section/mode pairing (Pydantic), 400 empty
entry, 503 unconfigured NVIDIA NIM, 502 unparseable upstream output.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from auth_vault_schemas import EntryRefineRequest, EntryRefineResponse
from pipeline.step6_resumeGenerator import (
    GarudGatewayOverloadedError,
    ResumeGeneratorConfigError,
    ResumeGeneratorUpstreamError,
)
from pipeline.step9_entryRefiner import refine_entry

router = APIRouter(tags=["Resume Refinement"])


@router.post("/api/resume/refine-entry", response_model=EntryRefineResponse)
async def refine_resume_entry(body: EntryRefineRequest) -> EntryRefineResponse:
    """Refine a single resume entry with Garud (FINAL v2.1 matrix).

    Strict section-mode validation (422 on any mismatch — including the
    removed education/skills sections), deterministic zero-hallucination
    guardrails for EVERY mode (fabricated percentages stripped, new metrics
    flagged, out-of-stack project skills stripped).
    """
    try:
        return refine_entry(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResumeGeneratorConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GarudGatewayOverloadedError as exc:
        # Purification — clean 503 on total gateway exhaustion (bullet
        # rewriting is generative — no local fallback exists for it).
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc