"""Step 9 — Per-Entry Granular Refinement (Subphase 2E): POST /api/resume/refine-entry.

Refines ONE resume entry at a time into a chosen ATS mode:

  education · experiences · projects                 → detailed (3-4 bullets) |
                                                        moderate (2-3 bullets) |
                                                        brief (1-2 bullets)
  skills · positionsOfResponsibility · achievements  → enhance_oneliner (1-2 lines)

Zero-hallucination & skill-preservation guardrails run AFTER the model and are
DETERMINISTIC (the model output is never trusted):

  • only the section's description field is ever taken from the model — every
    other key (dates, flags, orgs, vault_ids, aiStatus …) passes through from
    the user's entry UNCHANGED (a refined entry can never rename the employer
    or move a date);
  • fabricated PERCENTAGE metrics absent from the entry are stripped (with a
    warning); any other new numeric token is flagged for verification;
  • project ``skillstack`` tags the model adds beyond the entry's existing
    stack are stripped (after canonical sanitization) with a warning;
  • the ``skills`` section NEVER calls the model at all — its skill list is
    rebuilt deterministically through the shared canonical sanitizer family
    (``_split_skill_fragments`` + ``_capitalize_skill`` + canonicalTags.json),
    so zero skills can ever be added or removed, only re-cased/re-formatted.

House pattern (identical to step7/step8): the same NVIDIA NIM client factory
(``_create_nim_client`` → ``ResumeGeneratorConfigError`` → HTTP 503), model
resolution (``NVIDIA_RESUME_MODEL`` + one automatic ``NVIDIA_FALLBACK_MODEL``
retry), ``temperature=0.2`` JSON-object response format and fence-tolerant
``_extract_json_object`` (→ 502 on unparseable output).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

if __package__:
    from .step6_resumeGenerator import (
        ResumeGeneratorConfigError,
        ResumeGeneratorUpstreamError,
        _as_str,
        _capitalize_skill,
        _create_nim_client,
        _extract_json_object,
        _fallback_model_name,
        _format_bullets,
        _nim_create_kwargs,
        _resume_model_name,
        _sanitize_skillstack,
        _split_skill_fragments,
    )
else:  # pragma: no cover - bare-module import (pipeline/test.py path layout)
    from step6_resumeGenerator import (
        ResumeGeneratorConfigError,
        ResumeGeneratorUpstreamError,
        _as_str,
        _capitalize_skill,
        _create_nim_client,
        _extract_json_object,
        _fallback_model_name,
        _format_bullets,
        _nim_create_kwargs,
        _resume_model_name,
        _sanitize_skillstack,
        _split_skill_fragments,
    )

from auth_vault_schemas import (
    ENTRY_SECTION_MODES,
    EntryRefineRequest,
    EntryRefineResponse,
)

# --- Contract constants --------------------------------------------------------
# The section's refined description field + its length clamp (the exact
# create_resume/vault per-section schema — vault_store._SECTION_ITEM_KEYS).
SECTION_TEXT_FIELDS: Dict[str, Tuple[str, int]] = {
    "education": ("edudescription", 1000),
    "experiences": ("jobdescription", 1000),
    "projects": ("projectdescription", 500),
    "positionsOfResponsibility": ("posdescription", 1000),
    "achievements": ("achdesc", 300),
}
# Soft bullet-count contract per mode (deviations are WARNED, never blocked).
MODE_BULLET_RANGE: Dict[str, Tuple[int, int]] = {
    "detailed": (3, 4),
    "moderate": (2, 3),
    "brief": (1, 2),
    "enhance_oneliner": (1, 2),
}
MODE_TASK_RULES: Dict[str, str] = {
    "detailed": (
        "TASK (detailed): Expand the entry into 3-4 crisp, well-structured ATS "
        "bullet points using ONLY the facts, context, numbers and tech terms "
        "already present in the entry JSON. STRICTLY forbid inventing metrics, "
        "percentages, tools, companies or unverified skills."
    ),
    "moderate": (
        "TASK (moderate): Produce a balanced 2-3 bullet ATS version of the "
        "entry, preserving ALL concrete facts and numbers exactly as written."
    ),
    "brief": (
        "TASK (brief): Condense the entry into a tight, high-impact 1-2 bullet "
        "summary, retaining the core outcomes and every existing tech term."
    ),
    "enhance_oneliner": (
        "TASK (enhance_oneliner): Sharpen the entry into 1-2 crisp lines with "
        "strong action verbs, clarity and conciseness — WITHOUT altering any "
        "fact, number, tool or company."
    ),
}

ENTRY_REFINE_SYSTEM_PROMPT = (
    "You are Garud (🦅 The VyaparBot), VyaparDock's per-entry resume refinement "
    "engine. You refine ONE resume entry at a time into crisp, ATS-friendly "
    "resume copy.\n\n"
    "HARD RULES (zero hallucination):\n"
    "1. Use ONLY facts, context, numbers and tech terms already present in the "
    "entry JSON you are given — never import anything from outside it.\n"
    "2. NEVER invent metrics, percentages, budgets, timelines, user counts, "
    "tools, companies or skills.\n"
    "3. NEVER drop or replace an existing concrete fact/number — preserve it.\n"
    "4. Every bullet starts with a strong action verb where the source supports one.\n"
    "5. Respond with a single JSON object: "
    '{"refinedEntry": {<the same keys as the input entry, with the refined '
    "description text>}} — copy every other key through unchanged. Only the "
    "description field named in the task may change."
)

# Fabricated-metric guards (step7's zero-hallucination pattern, refined for
# single entries): percentage tokens absent from the entry are STRIPPED (with
# the grammar remnant tidied), any other new numeric token is FLAGGED.
_PERCENT_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?\b")
_DANGLING_PREP_RE = re.compile(
    r"\b(?:by|of|approx\.?|about|around|over|under)\s+(?=[.,;])", re.IGNORECASE
)


def _tidy_strip_remnant(text: str) -> str:
    """Clean the grammar remnant left by a stripped fabricated claim."""
    cleaned = _DANGLING_PREP_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;])", r"\1", cleaned)
    return cleaned.strip()


def _strip_fabricated_percents(
    refined_text: str, haystack: str, warnings: List[str]
) -> str:
    """Strip percentage metrics that do NOT appear anywhere in the entry."""
    stripped: List[str] = []

    def _replace(match: "re.Match[str]") -> str:
        token = match.group(0)
        core = re.sub(r"\s+", "", token)
        if core.lower() in haystack or core.replace(",", "").lower() in haystack:
            return token
        stripped.append(token)
        return ""

    cleaned = _PERCENT_TOKEN_RE.sub(_replace, refined_text)
    if stripped:
        cleaned = _tidy_strip_remnant(cleaned)
        warnings.append(
            "Stripped fabricated percentage metric(s) "
            + ", ".join(repr(token) for token in stripped)
            + " — they do not appear in the original entry (zero-hallucination rule)."
        )
    return cleaned


def _flag_new_numeric_metrics(
    refined_text: str, haystack: str, warnings: List[str]
) -> None:
    """FLAG (never silently drop) numeric tokens absent from the entry."""
    for number in _NUMBER_TOKEN_RE.findall(refined_text):
        if number.lower() in haystack:
            continue
        if number.replace(",", "").lower() in haystack:
            continue
        warnings.append(
            f"The refined text contains the metric '{number}' which does NOT appear "
            "in the original entry — verify or remove it before accepting "
            "(zero-hallucination rule)."
        )


def _guard_project_skillstack(
    original_stack: Any, model_stack: Any, warnings: List[str]
) -> List[str]:
    """Deterministic skill-preservation guard for refined projects.

    The model-proposed stack is canonical-sanitized first (5-tag cap, ≤25-char
    tags, canonicalTags.json casing), then EVERY tag that is not already in the
    entry's original stack is stripped with a warning — refinement can never
    inject a new tool into the CV.
    """
    allowed = {
        _as_str(tag).strip().lower()
        for tag in (original_stack if isinstance(original_stack, list) else [])
        if _as_str(tag).strip()
    }
    stack_warnings: List[str] = []
    sanitized = _sanitize_skillstack(model_stack, stack_warnings)
    kept = [tag for tag in sanitized if tag.strip().lower() in allowed]
    dropped = [tag for tag in sanitized if tag.strip().lower() not in allowed]
    if dropped:
        warnings.append(
            "Stripped model-suggested skill(s) not present in the entry's original "
            "skill stack: " + ", ".join(dropped[:8]) + ("…" if len(dropped) > 8 else "")
            + " (zero-hallucination rule)."
        )
    return kept


def _canonicalize_skill_list(skill_list: Any, warnings: List[str]) -> List[str]:
    """Deterministic skills-path normalizer — the EXACT skill set is preserved.

    Every tag runs through the shared canonical sanitizer family
    (``_split_skill_fragments`` + ``_capitalize_skill`` + canonicalTags.json +
    case-insensitive dedupe), so only formatting/canonical casing can change —
    no skill is ever added or removed (compound tags split into their own
    tokens; over-long unsplittable tags are dropped WITH a warning).
    """
    raw_tags = [
        _as_str(item)
        for item in (skill_list if isinstance(skill_list, list) else [])
        if _as_str(item).strip()
    ]
    canonical: List[str] = []
    seen: set = set()
    for raw in raw_tags:
        for fragment in _split_skill_fragments(raw):
            tag = _capitalize_skill(fragment)
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                canonical.append(tag)
    if canonical != raw_tags:
        warnings.append(
            "Skill tags were normalized to canonical casing/formatting through the "
            "shared sanitizer — the exact skill set is preserved (zero skills added "
            "or removed)."
        )
    return canonical


def _extract_model_text(raw: Dict[str, Any], text_field: str) -> str:
    """Pull the refined description out of the model's ``refinedEntry`` object."""
    refined = raw.get("refinedEntry")
    if not isinstance(refined, dict):
        refined = {}
    return _as_str(refined.get(text_field))


def _warn_bullet_count(
    refined_text: str, mode: str, section: str, warnings: List[str]
) -> None:
    """Soft bullet-count contract per mode — deviations are warned, never blocked."""
    low, high = MODE_BULLET_RANGE[mode]
    count = len([line for line in refined_text.split("\n") if line.strip()])
    if count and not low <= count <= high:
        warnings.append(
            f"The refined {section} text has {count} bullet(s); the '{mode}' "
            f"contract is {low}-{high}. Review/edit it manually."
        )


def refine_entry(request: EntryRefineRequest) -> EntryRefineResponse:
    """Refine ONE resume entry (Subphase 2E).

    The model only ever rewrites the section's description field; every other
    key passes through unchanged and the deterministic guardrails below run
    AFTER the model, so Garud can never fabricate metrics, inject skills or
    alter facts. The ``skills`` section skips the model entirely (pure
    deterministic canonicalization). Mirrors the step7/step8 house NIM pattern
    (client factory → 503, fallback-model retry, JSON extraction → 502).
    """
    section = request.section
    mode = request.mode
    entry = request.entry if isinstance(request.entry, dict) else {}

    # Defense in depth — the Pydantic validator already enforces this pairing.
    allowed_modes = ENTRY_SECTION_MODES.get(section, ())
    if mode not in allowed_modes:
        raise ValueError(
            f"mode '{mode}' is not allowed for section '{section}' — "
            f"expected one of {list(allowed_modes)}."
        )

    warnings: List[str] = []

    # --- skills: DETERMINISTIC canonicalization — the model is NEVER called,
    # so the exact skill set is preserved by construction (zero additions).
    if section == "skills":
        raw_skill_list = entry.get("skillList")
        raw_tags = [
            _as_str(item)
            for item in (raw_skill_list if isinstance(raw_skill_list, list) else [])
            if _as_str(item).strip()
        ]
        if not raw_tags:
            raise ValueError("The skills entry has no skill tags — nothing to refine.")
        refined = dict(entry)
        refined["skillList"] = _canonicalize_skill_list(entry.get("skillList"), warnings)
        return EntryRefineResponse(refinedEntry=refined, warnings=warnings)

    # --- Model-backed sections (education/experiences/projects/PoR/achievements)
    text_field, max_len = SECTION_TEXT_FIELDS[section]
    has_content = any(
        _as_str(value).strip()
        for key, value in entry.items()
        if isinstance(value, (str, int, float)) and not key.startswith("_")
    )
    if not has_content:
        raise ValueError(
            "The entry is empty — fill in at least one field before refining."
        )

    client = _create_nim_client()
    model = _resume_model_name()
    fallback_model = _fallback_model_name()
    entry_facts = json.dumps(entry, ensure_ascii=False)
    messages = [
        {"role": "system", "content": ENTRY_REFINE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"SECTION: {section}\n"
                f"REFINE THE DESCRIPTION FIELD: '{text_field}'\n"
                f"{MODE_TASK_RULES[mode]}\n\n"
                "ENTRY JSON (the only facts you may use):\n```json\n"
                + entry_facts
                + "\n```\n\n"
                'Return {"refinedEntry": {...}} with the refined description text — '
                "copy every other key through unchanged."
            ),
        },
    ]
    try:
        completion = client.chat.completions.create(**_nim_create_kwargs(model, messages))
    except Exception as exc:
        # Upstream error on the primary model -> retry once on the fallback model.
        if fallback_model and fallback_model != model:
            try:
                completion = client.chat.completions.create(
                    **_nim_create_kwargs(fallback_model, messages)
                )
            except Exception as fallback_exc:
                raise ResumeGeneratorUpstreamError(
                    f"NVIDIA NIM request failed for model '{model}': {exc}. "
                    f"Fallback model '{fallback_model}' also failed: {fallback_exc}"
                ) from fallback_exc
        else:
            raise ResumeGeneratorUpstreamError(
                f"NVIDIA NIM request failed for model '{model}': {exc}"
            ) from exc

    choices = getattr(completion, "choices", None) or []
    content = ""
    if choices:
        content = getattr(getattr(choices[0], "message", None), "content", "") or ""
    raw = _extract_json_object(content)

    model_text = _extract_model_text(raw, text_field)
    refined = dict(entry)  # passthrough — every non-description key is preserved
    if not model_text:
        warnings.append(
            "The model returned no refined text — the original entry was kept unchanged."
        )
        return EntryRefineResponse(refinedEntry=refined, warnings=warnings)

    refined_text = _format_bullets(model_text, max_len)
    haystack = entry_facts.lower()
    refined_text = _strip_fabricated_percents(refined_text, haystack, warnings)
    _flag_new_numeric_metrics(refined_text, haystack, warnings)
    refined[text_field] = refined_text
    _warn_bullet_count(refined_text, mode, section, warnings)

    if section == "projects":
        model_refined = raw.get("refinedEntry")
        model_stack = model_refined.get("skillstack") if isinstance(model_refined, dict) else None
        refined["skillstack"] = _guard_project_skillstack(
            entry.get("skillstack"), model_stack, warnings
        )

    return EntryRefineResponse(refinedEntry=refined, warnings=warnings)