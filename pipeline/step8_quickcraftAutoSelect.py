"""Step 8 — QuickCraft Garud JD Auto-Select (Subphase 2D).

``POST /api/vault/quickcraft/auto-select`` analyzes a pasted job description
STRICTLY against the user's existing Master Vault entries and returns the
highest-relevance ``vault_id`` per section under hard section caps:

  personalDetails 1 (always included first when available — deterministic)
  education 1-3 · experiences 1-3 · projects 1-3
  technicalSkills 1-5 · responsibilities 1-5 · achievements 1-5

Zero hallucination is guaranteed DETERMINISTICALLY (never by trusting the
model): every returned id is validated against the vault's real ``vault_id``
values (unknown ids are dropped with a warning), caps are enforced after
accounting for ``currentCanvasIds`` already placed on the canvas, and empty/
invalid AI selections fall back to the first vault entry per section to honor
the 1-entry minimums. The model only ever SELECTS — it can never invent,
rewrite or inject entries.

House pattern (identical to step7/step6): the same NVIDIA NIM client factory
(``_create_nim_client`` → ``ResumeGeneratorConfigError`` → HTTP 503), the
multi-provider cascade (``_garud_chain_for``: primary model -> NVIDIA
fallback -> any configured OpenRouter/Groq/Gemini provider), ``temperature=0.2``
JSON-object response format and the fence-tolerant ``_garud_json_completion``
(502 on unparseable output, clean 503 on total gateway exhaustion).

Purification — ZERO DEAD-END GUARANTEE: when every upstream AI gateway fails
(``GarudGatewayOverloadedError``), this flow degrades to the deterministic
local matcher (``garud_local_fallback.local_quickcraft_auto_select``) and
answers **200 OK** with ``fallbackUsed: true`` + ``fallbackReason`` — the
student's Vault selection never dead-ends on a 502.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

if __package__:
    from .garud_local_fallback import (
        LOCAL_FALLBACK_REASON,
        local_quickcraft_auto_select,
    )
    from .step6_resumeGenerator import (
        GarudGatewayOverloadedError,
        _compact_jd_text,
        _create_nim_client,
        _garud_chain_for,
        _garud_json_completion,
    )
else:  # pragma: no cover - bare-module import (pipeline/test.py path layout)
    from garud_local_fallback import (
        LOCAL_FALLBACK_REASON,
        local_quickcraft_auto_select,
    )
    from step6_resumeGenerator import (
        GarudGatewayOverloadedError,
        _compact_jd_text,
        _create_nim_client,
        _garud_chain_for,
        _garud_json_completion,
    )

from auth_session import PERSONAL_DETAILS_KEYS
from auth_vault_schemas import QuickCraftAutoSelectRequest, QuickCraftAutoSelectResponse

# --- Contract constants --------------------------------------------------------
# Hard section caps (the QuickCraft canvas rules — the min is always 1 when the
# vault has entries for the section).
QUICKCRAFT_SECTION_CAPS: Dict[str, int] = {
    "personalDetails": 1,
    "education": 3,
    "experiences": 3,
    "projects": 3,
    "technicalSkills": 5,
    "responsibilities": 5,
    "achievements": 5,
}
QUICKCRAFT_SECTION_MIN = 1
# The vault's personalDetails is a single scalar object (no vault_id) — the
# canvas represents it as ONE deterministic bubble carrying this sentinel id.
# The selector always includes it first when available; it is never an AI pick.
PERSONAL_DETAILS_SENTINEL_ID = "personalDetails"
# Vault sections this module reads (the canonical master_vault shape).
QUICKCRAFT_VAULT_SECTIONS = tuple(QUICKCRAFT_SECTION_CAPS.keys())
# Purification — payload hardening: the JD is whitespace-normalized and
# cleanly truncated at JD_MAX_CHARS (5,000 — inside the 4,500-6,000 safe
# band) through the shared step6 helper, so oversized dense JDs can never
# earn a gateway 502 for the payload.
JD_MAX_CHARS = 5000
SUMMARY_MAX_CHARS = 500
# Purification — dense-JD latency fix: the auto-select completion is a SMALL
# id-only JSON ({selectedIds, matchSummary} — at most ~24 vault ids), so it
# gets a dedicated max_tokens cap instead of the 3500-token resume-draft
# budget. A dense multi-track JD can no longer balloon the generation into a
# truncated-JSON retry or a multi-minute output (the old symptom).
AUTO_SELECT_MAX_TOKENS = 900

QUICKCRAFT_SYSTEM_PROMPT = (
    "You are Garud (🦅 The VyaparBot), VyaparDock's QuickCraft auto-select engine. "
    "You choose which EXISTING Master Vault entries best match a target job "
    "description.\n\n"
    "HARD RULES (zero hallucination):\n"
    "1. Select ONLY vault_ids copied VERBATIM from the catalog you are given — "
    "never invent, rewrite or guess ids.\n"
    "2. You only SELECT existing entries — never add, edit or rephrase them.\n"
    "3. Respect the per-section slot budget in the prompt (caps already account "
    "for entries placed on the canvas).\n"
    "4. Choose the most JD-relevant entries first; fewer is fine, but include at "
    "least one per non-empty section.\n"
    "5. matchSummary: 1-2 sentences on why the selection fits the JD (no "
    "fabricated metrics).\n"
    '6. Respond with a single JSON object: {"selectedIds": {section: [vault_id, '
    '...]}, "matchSummary": string}'
)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _vault_entry_labels(vault: Dict[str, Any]) -> Dict[str, List[Tuple[str, str]]]:
    """Map every selectable vault entry to ``(vault_id, human label)`` per section.

    personalDetails is a scalar object → represented by the deterministic
    sentinel id when at least one of its 13 keys is populated. Array sections
    list only items carrying a real ``vault_id`` (the sanitizer guarantees it).
    """
    labels: Dict[str, List[Tuple[str, str]]] = {
        section: [] for section in QUICKCRAFT_VAULT_SECTIONS
    }

    personal = vault.get("personalDetails")
    personal = personal if isinstance(personal, dict) else {}
    name = " ".join(
        part
        for part in (_text(personal.get("firstname")), _text(personal.get("lastname")))
        if part
    )
    has_personal = bool(name) or any(
        _text(personal.get(key)) for key in PERSONAL_DETAILS_KEYS
    )
    if has_personal:
        role = _text(personal.get("currRole"))
        suffix = f" · {role}" if role else ""
        labels["personalDetails"] = [
            (
                PERSONAL_DETAILS_SENTINEL_ID,
                f"Personal details — {name or 'your profile'}{suffix}",
            )
        ]

    def entries(section: str, label_of) -> None:
        items = vault.get(section)
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            entry_id = _text(item.get("vault_id"))
            if not entry_id:
                continue
            labels[section].append((entry_id, label_of(item)))

    entries(
        "education",
        lambda item: " — ".join(
            part
            for part in (_text(item.get("organisation")), _text(item.get("degree")))
            if part
        )
        or "Education entry",
    )
    entries(
        "experiences",
        lambda item: " @ ".join(
            part
            for part in (_text(item.get("jobtitle")), _text(item.get("employer")))
            if part
        )
        or "Experience entry",
    )
    entries("projects", lambda item: _text(item.get("projecttitle")) or "Project entry")
    entries(
        "technicalSkills",
        lambda item: ": ".join(
            part
            for part in (
                _text(item.get("category")),
                ", ".join(
                    _text(skill)
                    for skill in (item.get("skillList") or [])[:6]
                    if _text(skill)
                ),
            )
            if part
        )
        or "Skill category",
    )
    entries(
        "responsibilities",
        lambda item: " @ ".join(
            part
            for part in (_text(item.get("position")), _text(item.get("organisation")))
            if part
        )
        or "Responsibility entry",
    )
    entries("achievements", lambda item: _text(item.get("achtitle")) or "Achievement entry")
    return labels


def _build_user_prompt(
    job_description: str,
    labels: Dict[str, List[Tuple[str, str]]],
    placed_by_section: Dict[str, List[str]],
) -> str:
    """Assemble the grounded prompt: JD + the vault catalog + slot budgets."""
    parts: List[str] = [
        "TARGET JOB DESCRIPTION:\n```\n"
        + _compact_jd_text(job_description, JD_MAX_CHARS)
        + "\n```"
    ]
    parts.append("MASTER VAULT CATALOG (select ONLY these exact ids):")
    for section, cap in QUICKCRAFT_SECTION_CAPS.items():
        catalog = labels.get(section) or []
        placed = placed_by_section.get(section) or []
        free_slots = max(0, cap - min(len(placed), cap))
        parts.append(
            f"\n[{section}] — max {cap}, already placed {len(placed)}, "
            f"FREE SLOTS: {free_slots}"
        )
        if not catalog:
            parts.append("  (empty — select nothing)")
            continue
        placed_set = set(placed)
        for entry_id, label in catalog:
            marker = " [ALREADY ON CANVAS — do not re-select]" if entry_id in placed_set else ""
            parts.append(f"  - {entry_id} — {label[:120]}{marker}")
    parts.append(
        'TASK: Return {"selectedIds": {section: [vault_id, ...]}, '
        '"matchSummary": "..."} choosing the most JD-relevant ids within the '
        "free-slot budgets (at least one per non-empty section)."
    )
    return "\n".join(parts)


def _prune_selection(
    raw_selected: Any,
    labels: Dict[str, List[Tuple[str, str]]],
    placed_by_section: Dict[str, List[str]],
    warnings: List[str],
) -> Dict[str, List[str]]:
    """Deterministic zero-hallucination validation/pruning of the model output.

    For every section: keep only ids that EXIST in the vault catalog, skip ids
    already placed on the canvas, clamp to the remaining free slots, and —
    when the vault has entries, nothing is placed and the model returned
    nothing valid — backfill the FIRST vault entry to honor the 1-entry
    minimum. personalDetails is deterministic: the sentinel is always included
    first when available and not yet placed (never an AI pick).
    """
    if not isinstance(raw_selected, dict):
        raw_selected = {}
    result: Dict[str, List[str]] = {}
    invalid_count = 0

    for section, cap in QUICKCRAFT_SECTION_CAPS.items():
        catalog = labels.get(section) or []
        available = [entry_id for entry_id, _ in catalog]
        available_set = set(available)
        placed = [
            entry_id for entry_id in placed_by_section.get(section, [])
            if entry_id in available_set
        ]
        placed_set = set(placed)
        picked: List[str] = []

        if section == "personalDetails":
            # Deterministic rule: always included first when available.
            if available and not placed:
                picked = [PERSONAL_DETAILS_SENTINEL_ID]
        else:
            raw_list = raw_selected.get(section)
            if not isinstance(raw_list, list):
                raw_list = []
            slots = max(0, cap - len(placed))
            for candidate in raw_list:
                candidate_id = str(candidate or "").strip()
                if not candidate_id:
                    continue
                if candidate_id not in available_set:
                    invalid_count += 1
                    continue
                if candidate_id in placed_set or candidate_id in picked:
                    continue
                if len(picked) >= slots:
                    warnings.append(
                        f"Clamped {section}: the model returned more ids than the "
                        f"{cap}-entry cap allows ({len(placed)} already placed)."
                    )
                    break
                picked.append(candidate_id)
            # Minimum-1 backfill (deterministic — first vault entry, vault order).
            if available and not placed and not picked:
                picked = [available[0]]
                warnings.append(
                    f"The model returned no valid {section} id — deterministically "
                    "selected the first Master Vault entry to satisfy the "
                    f"{QUICKCRAFT_SECTION_MIN}-entry minimum."
                )
        result[section] = picked

    if invalid_count:
        warnings.append(
            f"Ignored {invalid_count} model-returned id(s) not present in the "
            "Master Vault (zero-hallucination guard)."
        )
    return result


def generate_quickcraft_auto_select(
    request: QuickCraftAutoSelectRequest, vault: Dict[str, Any]
) -> QuickCraftAutoSelectResponse:
    """Garud JD auto-select over the user's Master Vault (Subphase 2D).

    The model only proposes; :func:`_prune_selection` guarantees the response:
    every id exists in the vault (or is the personalDetails sentinel), caps are
    respected after accounting for ``currentCanvasIds``, and every non-empty
    section carries at least one entry. Mirrors the step7/step6 house NIM
    pattern (client factory → 503, provider cascade, JSON extraction → 502).

    When EVERY gateway fails (``GarudGatewayOverloadedError``), the response
    degrades to the deterministic local matcher with ``fallbackUsed: True`` +
    ``fallbackReason`` — a valid 200 OK, never a dead-end 502.
    """
    job_description = (request.jobDescription or "").strip()
    if not job_description:
        raise ValueError("jobDescription is required — paste the target JD text.")
    if not isinstance(vault, dict) or not vault:
        raise ValueError("A Master Vault object is required for auto-select.")

    labels = _vault_entry_labels(vault)
    current_ids: List[str] = []
    seen_ids: set = set()
    for raw_id in request.currentCanvasIds or []:
        clean_id = str(raw_id or "").strip()
        if clean_id and clean_id not in seen_ids:
            seen_ids.add(clean_id)
            current_ids.append(clean_id)
    placed_by_section: Dict[str, List[str]] = {}
    for section, cap in QUICKCRAFT_SECTION_CAPS.items():
        available_set = {entry_id for entry_id, _ in labels.get(section) or []}
        placed_by_section[section] = [
            entry_id for entry_id in current_ids if entry_id in available_set
        ][:cap]

    warnings: List[str] = []
    client = _create_nim_client()
    messages = [
        {"role": "system", "content": QUICKCRAFT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _build_user_prompt(job_description, labels, placed_by_section),
        },
    ]
    # Purification — multi-provider cascade (primary -> NVIDIA fallback -> any
    # configured OpenRouter/Groq/Gemini), empty-response guard, jittered
    # 0.8s/1.6s backoff and the one-shot stricter-JSON reminder.
    chain = _garud_chain_for(client)
    try:
        raw = _garud_json_completion(
            client, messages, max_tokens=AUTO_SELECT_MAX_TOKENS, chain=chain
        )
    except GarudGatewayOverloadedError as exc:
        # --- Zero dead-end guarantee ---------------------------------------
        # EVERY upstream AI gateway failed (502/timeout/empty after the full
        # cascade). JD->Vault SELECTION does not need an LLM: degrade to the
        # deterministic local TF-IDF-style matcher (canonicalTags.json +
        # skillBags + token overlap) and flag the response so the frontend
        # shows the subtle "fast local mode" info toast. Students are NEVER
        # blocked by a gateway failure.
        print(
            f"[garud] all AI endpoints exhausted ({exc.__class__.__name__}) — "
            "deterministic local matcher engaged."
        )
        selected, summary, fallback_warnings = local_quickcraft_auto_select(
            job_description, vault, labels, placed_by_section, QUICKCRAFT_SECTION_CAPS
        )
        warnings.extend(fallback_warnings)
        return QuickCraftAutoSelectResponse(
            selectedIds=selected,
            matchSummary=summary,
            warnings=warnings,
            fallbackUsed=True,
            fallbackReason=LOCAL_FALLBACK_REASON,
        )

    selected = _prune_selection(raw.get("selectedIds"), labels, placed_by_section, warnings)
    total = sum(len(ids) for ids in selected.values())
    sections_covered = sum(1 for ids in selected.values() if ids)
    summary = _text(raw.get("matchSummary"))[:SUMMARY_MAX_CHARS]
    if not summary:
        summary = (
            f"Auto-selected {total} Master Vault entr{'y' if total == 1 else 'ies'} "
            f"across {sections_covered} section{'s' if sections_covered != 1 else ''} "
            "for the target JD."
        )
    return QuickCraftAutoSelectResponse(
        selectedIds=selected,
        matchSummary=summary,
        warnings=warnings,
    )