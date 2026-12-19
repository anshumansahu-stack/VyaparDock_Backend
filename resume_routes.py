"""Per-entry resume refinement endpoints (Subphase 2E).

  POST /api/resume/refine-entry — refines ONE resume entry (education /
  experiences / projects / skills / positionsOfResponsibility / achievements)
  into a strictly paired ATS mode (detailed / moderate / brief for the three
  description sections; enhance_oneliner for skills / PoR / AOC) via Garud.
  The response is ``{ refinedEntry, warnings }`` — guardrail-validated, never
  auto-applied; the frontend applies it surgically to a single entry card.

Stateless AI transform (no DB writes, no auth gate — identical posture to
/generate-resume-draft and /api/vault/projects/ingest). Error mapping mirrors
the house pattern: 422 invalid section/mode pairing (Pydantic), 400 empty
entry, 503 unconfigured NVIDIA NIM, 502 unparseable upstream output.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from auth_vault_schemas import EntryRefineRequest, EntryRefineResponse
from pipeline.step6_resumeGenerator import (
    ResumeGeneratorConfigError,
    ResumeGeneratorUpstreamError,
)
from pipeline.step9_entryRefiner import refine_entry

router = APIRouter(tags=["Resume Refinement"])


@router.post("/api/resume/refine-entry", response_model=EntryRefineResponse)
async def refine_resume_entry(body: EntryRefineRequest) -> EntryRefineResponse:
    """Refine a single resume entry with Garud (Subphase 2E).

    Strict section-mode validation (422 on any mismatch), deterministic
    zero-hallucination guardrails (fabricated percentages stripped, new metrics
    flagged, out-of-stack project skills stripped, skills path fully
    deterministic — the model is never called for it).
    """
    try:
        return refine_entry(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResumeGeneratorConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResumeGeneratorUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc