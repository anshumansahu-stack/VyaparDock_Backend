"""Step 7 — Smart Project Ingestion (Subphase 2C): Garud-powered README/proof analysis.

``POST /api/vault/projects/ingest`` turns a technical project's README.md (or a
non-technical project's proof-of-work link + optional notes) into:

  • 2-4 crisp, ATS-friendly resume bullets (action-verb led, quantified ONLY
    with numbers that appear verbatim in the source material), and
  • ``suggestedSkills`` — candidate tech/domain keywords extracted ONLY when
    explicitly present in the source, then passed through the SAME canonical
    skill sanitizer family as the builder/AI-draft pipeline
    (``_capitalize_skill`` + ``_split_skill_fragments`` + canonicalTags.json),
    so canonical casing (MySQL, PostgreSQL, FastAPI, Power BI …) and the
    ≤25-char tag rule are strictly enforced.

Everything is returned as REVIEWABLE suggestions (``{ bullets,
suggestedSkills, warnings }``) — the endpoint never writes to the vault and
never overwrites manual edits; the frontend lets the user accept/merge.

House pattern (identical to ``step6_resumeGenerator``): the same NVIDIA NIM
client factory (``_create_nim_client`` → ``ResumeGeneratorConfigError`` → HTTP
503), the same model resolution (``NVIDIA_RESUME_MODEL`` with one automatic
``NVIDIA_FALLBACK_MODEL`` retry), the same ``temperature=0.2`` JSON-object
response format and ``_extract_json_object`` parsing (→ 502 on unparseable
output). The deterministic guardrails run AFTER the model, so Garud can never
silently fabricate: candidate skills not found in the source are dropped
(with a warning) and bullet metrics absent from the source are flagged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

if __package__:
    from .step6_resumeGenerator import (
        SKILL_TEXT_MAX_LEN,
        GarudGatewayOverloadedError,
        ResumeGeneratorConfigError,
        ResumeGeneratorUpstreamError,
        _CANONICAL_SKILL_TAGS,
        _capitalize_skill,
        _create_nim_client,
        _garud_chain_for,
        _garud_json_completion,
        _split_skill_fragments,
    )
    from .garud_local_fallback import LOCAL_FALLBACK_REASON, local_project_ingest
else:  # pragma: no cover - bare-module import (pipeline/test.py path layout)
    from step6_resumeGenerator import (
        SKILL_TEXT_MAX_LEN,
        GarudGatewayOverloadedError,
        ResumeGeneratorConfigError,
        ResumeGeneratorUpstreamError,
        _CANONICAL_SKILL_TAGS,
        _capitalize_skill,
        _create_nim_client,
        _garud_chain_for,
        _garud_json_completion,
        _split_skill_fragments,
    )
    from garud_local_fallback import LOCAL_FALLBACK_REASON, local_project_ingest

from auth_vault_schemas import ProjectIngestRequest, ProjectIngestResponse

# --- Contract constants --------------------------------------------------------
INGEST_SOURCE_MAX_CHARS = 12000  # same clamp as step6's resume-text limit
INGEST_PROOF_METADATA_BYTES = 65536  # hard cap for the proof-URL metadata stream
BULLET_MIN = 2
BULLET_MAX = 4
BULLET_MAX_CHARS = 300
PROOF_URL_MAX_CHARS = 300
# Single-letter dictionary keys ("r", "c", …) are skipped by the deterministic
# scan — they false-positive on ordinary prose; short tags still arrive via
# verified AI candidates and manual chips.
_MIN_DICT_SCAN_KEY_LEN = 2

INGEST_SYSTEM_PROMPT = (
    "You are Garud (🦅 The VyaparBot), VyaparDock's source-grounded project-analysis "
    "engine. You turn a project's README/notes (or proof-link metadata) into 2-4 crisp, "
    "high-impact, ATS-friendly resume bullet points, a list of candidate skills, and — "
    "ONLY when explicitly stated — the project's title and timeline.\n\n"
    "HARD RULES (zero hallucination):\n"
    "1. Every bullet starts with a strong action verb (Built, Designed, Analyzed, Led…).\n"
    "2. Quantify ONLY with numbers that appear VERBATIM in the source material. NEVER "
    "invent metrics, percentages, budgets, timelines or user counts.\n"
    "3. NEVER mention tools, frameworks or technologies that are not explicitly named "
    "in the source material.\n"
    "4. For non_technical projects focus on impact, coordination and organizational "
    "outcomes — never inject technical jargon.\n"
    "5. candidate_skills: ONLY technologies/domain terms explicitly present in the "
    "source material (verbatim or an obvious casing variant). Empty list when none.\n"
    "6. extracted_title: the project title ONLY when clearly stated in the source "
    "(heading or text), copied verbatim — otherwise \"\". extracted_start_date / "
    "extracted_end_date: ONLY when explicitly stated in the source, in the exact "
    "YYYY-MM or YYYY-MM-DD format; \"Present\" for the end date ONLY when the "
    "source explicitly states the project is ongoing. NEVER guess, derive from "
    "other dates, or default to today — use \"\" whenever it is not explicit.\n"
    "7. Respond with a single JSON object and nothing else: "
    '{"bullets": [string, ...], "candidate_skills": [string, ...], '
    '"extracted_title": string, "extracted_start_date": string, '
    '"extracted_end_date": string}'
)


def _build_ingest_user_prompt(request: ProjectIngestRequest, source_text: str) -> str:
    """Assemble the grounded user prompt — the source material is the ONLY fact base."""
    parts: List[str] = [f"PROJECT TYPE: {request.projectType}"]
    title = (request.title or "").strip()
    if title:
        parts.append(f"PROJECT TITLE: {title}")
    existing = [str(skill).strip() for skill in (request.existingSkills or []) if str(skill).strip()]
    if existing:
        parts.append(
            "SKILLS THE USER ALREADY HAS (do NOT re-list these as new suggestions): "
            + ", ".join(existing[:60])
        )
    parts.append(
        "SOURCE MATERIAL (the only facts you may use):\n```\n"
        + source_text[:INGEST_SOURCE_MAX_CHARS]
        + "\n```"
    )
    parts.append(
        "TASK: Return the JSON object "
        + '{"bullets": [...], "candidate_skills": [...], "extracted_title": "...", '
        + '"extracted_start_date": "...", "extracted_end_date": "..."} with '
        + f"{BULLET_MIN}-{BULLET_MAX} bullets following every hard rule."
    )
    return "\n\n".join(parts)


def _clean_bullets(raw_bullets: Any, warnings: List[str]) -> List[str]:
    """Normalize model bullets: strip leading dashes, clamp length, enforce 2-4."""
    bullets: List[str] = []
    if isinstance(raw_bullets, list):
        for item in raw_bullets:
            text = str(item or "").strip()
            # Normalize any leading dash — the vault/builder convention is "– ".
            text = re.sub(r"^[-–—]\s*", "", text)
            if not text:
                continue
            if len(text) > BULLET_MAX_CHARS:
                text = text[:BULLET_MAX_CHARS].rstrip()
            bullets.append(text)
    if len(bullets) < BULLET_MIN:
        warnings.append(
            f"The model returned {len(bullets)} bullet(s); the contract is "
            f"{BULLET_MIN}-{BULLET_MAX}. Review/edit them manually."
        )
    elif len(bullets) > BULLET_MAX:
        warnings.append(
            f"The model returned {len(bullets)} bullets; capped to {BULLET_MAX} "
            "(ATS-friendly limit)."
        )
        bullets = bullets[:BULLET_MAX]
    return bullets


def _verify_bullets_against_source(
    bullets: List[str], source_text: str, warnings: List[str]
) -> None:
    """Zero-hallucination guardrail — FLAG (never silently drop) fabricated metrics.

    Any numeric token in a bullet that does not appear in the source material is
    reported as a warning so the user verifies it before accepting (the
    'quantified only if numbers appear in rawText' rule).
    """
    haystack = source_text.lower()
    for index, bullet in enumerate(bullets, 1):
        for number in re.findall(r"\b\d+(?:[.,]\d+)*%?\b", bullet):
            if number.lower() in haystack:
                continue
            if number.replace(",", "").lower() in haystack:
                continue
            warnings.append(
                f"Bullet {index} contains the metric '{number}' which does NOT appear "
                "in the source material — verify or remove it before accepting "
                "(zero-hallucination rule)."
            )


def _fetch_proof_metadata(url: str, warnings: List[str]) -> str:
    """Safe, lightweight proof-URL metadata extraction (title + meta description ONLY).

    Streams at most ``INGEST_PROOF_METADATA_BYTES`` and never parses/executes
    anything. ANY failure (private Google Drive link, login wall, timeout,
    oversized/non-HTML body) degrades gracefully: a warning is appended and ''
    is returned — callers fall back to the user's notes/title. No exception
    ever escapes this function.
    """
    try:
        import requests  # already a backend dependency (google-auth transport)

        response = requests.get(
            url,
            timeout=(3, 6),
            stream=True,
            allow_redirects=True,
            headers={"User-Agent": "VyaparDock-Garud/1.0 (project ingestion)"},
        )
        chunks: List[bytes] = []
        total = 0
        try:
            for chunk in response.iter_content(chunk_size=8192):
                chunks.append(chunk)
                total += len(chunk)
                if total >= INGEST_PROOF_METADATA_BYTES:
                    break
        finally:
            response.close()
        html = b"".join(chunks).decode("utf-8", errors="replace")
        metadata: List[str] = []
        title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
        if title_match and title_match.group(1).strip():
            metadata.append("Page title: " + " ".join(title_match.group(1).split())[:160])
        description = ""
        for pattern in (
            r"<meta[^>]+name=[\"']description[\"'][^>]*content=[\"'](.*?)[\"']",
            r"<meta[^>]+content=[\"'](.*?)[\"'][^>]*name=[\"']description[\"']",
        ):
            desc_match = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
            if desc_match and desc_match.group(1).strip():
                description = desc_match.group(1).strip()
                break
        if description:
            metadata.append("Meta description: " + " ".join(description.split())[:300])
        return "\n".join(metadata)
    except Exception as exc:
        warnings.append(
            f"Could not read the proof URL content ({exc.__class__.__name__}) — the "
            "link may be private or blocked. For Google Drive set sharing to 'Anyone "
            "with the link'; the analysis continues from your notes/title only."
        )
        return ""


def _extract_verified_skills(
    source_text: str,
    ai_candidates: Any,
    existing_skills: List[str],
    warnings: List[str],
) -> List[str]:
    """Canonical, source-verified skill extraction — the deterministic guardrail core.

    Pass 1 (deterministic): scan the source for every canonicalTags.json dictionary
    key (word-boundary regex, case-insensitive, keys >= _MIN_DICT_SCAN_KEY_LEN chars)
    and collect the industry-standard canonical values ("mysql" -> "MySQL",
    "power bi" -> "Power BI"). Pass 2 (AI candidates): split via the shared
    _split_skill_fragments, capitalize via _capitalize_skill and KEEP a fragment
    only when it explicitly appears in the source text (case-insensitive) —
    hallucinated tools are dropped with a warning. Every tag obeys the ≤25-char
    canonical rule (SKILL_TEXT_MAX_LEN), results dedupe case-insensitively and
    skills the user already owns (existing_skills) are filtered out with a note.
    """
    haystack = source_text.lower()
    suggested: List[str] = []
    seen: set = set()

    def add(tag: str) -> None:
        tag = (tag or "").strip()
        if not tag or len(tag) > SKILL_TEXT_MAX_LEN:
            return
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            suggested.append(tag)

    # Pass 1 — deterministic dictionary scan (explicit presence by construction).
    # Pure word boundaries (\w): sentence punctuation ("GitHub.", "Matplotlib.")
    # must still match, while in-word hits ("git" inside "GitHub", "aws" inside
    # "awsome") stay blocked.
    for dict_key, canonical in _CANONICAL_SKILL_TAGS.items():
        if len(dict_key) < _MIN_DICT_SCAN_KEY_LEN:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(dict_key)}(?!\w)", re.IGNORECASE)
        if pattern.search(source_text):
            add(_capitalize_skill(canonical))

    # Pass 2 — AI candidates, verified against the source (zero hallucination).
    dropped: List[str] = []
    if isinstance(ai_candidates, list):
        for candidate in ai_candidates:
            for fragment in _split_skill_fragments(candidate):
                tag = _capitalize_skill(fragment)
                if fragment.lower() in haystack:
                    add(tag)
                else:
                    dropped.append(tag)
    if dropped:
        warnings.append(
            "Dropped AI-suggested skills not explicitly present in the source "
            "material: " + ", ".join(dropped[:8]) + ("…" if len(dropped) > 8 else "")
            + " (zero-hallucination rule)."
        )

    # Filter skills the user already owns (vault categories + project stacks).
    owned = set()
    for skill in existing_skills or []:
        cleaned = str(skill or "").strip()
        if cleaned:
            owned.add(cleaned.lower())
            owned.add(_capitalize_skill(cleaned).lower())
    filtered = [tag for tag in suggested if tag.lower() not in owned]
    hidden = len(suggested) - len(filtered)
    if hidden:
        warnings.append(
            f"{hidden} extracted skill(s) are already in your vault/project stack "
            "and were not re-suggested."
        )
    return filtered


# --- README title/date metadata extraction (FINAL v2 polish) -------------------
# Strict anti-fabrication formats: the vault date inputs render YYYY-MM-DD
# (bare "YYYY-MM" also accepted per the extraction contract), and "Present"
# is legal for the END date only. Anything else blanks to "" with a warning.
INGEST_TITLE_MAX_LEN = 200
_INGEST_DATE_FULL_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_INGEST_DATE_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _extract_readme_metadata(
    raw: Dict[str, Any], source_text: str, warnings: List[str]
) -> Dict[str, str]:
    """Deterministic README title/date guard — the model only proposes.

    A value is kept ONLY when it is explicitly present in the source material:
      • extractedTitle — kept when the (clamped ≤200-char) string appears in
        the source verbatim (case-insensitive); anything else → "";
      • extractedStartDate — kept only in the exact YYYY-MM or YYYY-MM-DD
        vault format AND present in the source; "Present" is never a start;
      • extractedEndDate — same formats plus the literal "Present" when the
        source explicitly states the project is ongoing.
    Anti-fabrication: never guessed, never derived from other dates, never
    defaulted to today — every rejected value blanks to "" with a warning.
    """
    haystack = source_text.lower()

    title = str(raw.get("extracted_title") or "").strip()
    title = title[:INGEST_TITLE_MAX_LEN].strip()
    if title and title.lower() not in haystack:
        warnings.append(
            f"Discarded the model-suggested project title '{title}' — it is not "
            "explicitly stated in the source material (anti-fabrication rule)."
        )
        title = ""

    def _clean_date(value: Any, field_label: str, allow_present: bool) -> str:
        candidate = str(value or "").strip()
        if not candidate:
            return ""
        if candidate.lower() == "present":
            if not allow_present:
                warnings.append(
                    f"Discarded the model-suggested {field_label} 'Present' — "
                    "'Present' is only legal for an end date (anti-fabrication rule)."
                )
                return ""
        elif not (
            _INGEST_DATE_FULL_RE.match(candidate) or _INGEST_DATE_MONTH_RE.match(candidate)
        ):
            warnings.append(
                f"Discarded the model-suggested {field_label} '{candidate}' — not in "
                "the YYYY-MM / YYYY-MM-DD vault format (anti-fabrication rule)."
            )
            return ""
        if candidate.lower() not in haystack:
            warnings.append(
                f"Discarded the model-suggested {field_label} '{candidate}' — not "
                "explicitly present in the source material (anti-fabrication rule)."
            )
            return ""
        return candidate

    start = _clean_date(raw.get("extracted_start_date"), "start date", allow_present=False)
    end = _clean_date(raw.get("extracted_end_date"), "end date", allow_present=True)
    return {
        "extractedTitle": title,
        "extractedStartDate": start,
        "extractedEndDate": end,
    }


def generate_project_ingest(request: ProjectIngestRequest) -> ProjectIngestResponse:
    """Garud-powered smart project ingestion (Subphase 2C).

    Mirrors the step6 house pattern end to end: the same NVIDIA NIM client
    factory, the multi-provider cascade with progressive 20s/35s/45s timeouts
    (primary + NVIDIA fallback + configured OpenRouter/Groq/Gemini), empty-
    response guard and JSON extraction. Deterministic guardrails run AFTER the
    model: fabricated bullet metrics are flagged, unverifiable AI skill
    candidates are dropped, canonical casing is enforced and existing skills
    are deduped — so the response is always a reviewable suggestion set, never
    an auto-apply. Phase 2 — zero dead-end: total gateway exhaustion degrades
    to the deterministic local synthesis (verbatim source bullets +
    dictionary-scan skills; metadata never guessed) flagged ``fallbackUsed:
    true`` — 200 OK, never a dead-end 503.
    """
    project_type = (
        request.projectType
        if request.projectType in ("technical", "non_technical")
        else "technical"
    )
    raw_text = (request.rawText or "").strip()
    proof_url = (request.proofUrl or "").strip()[:PROOF_URL_MAX_CHARS]
    warnings: List[str] = []

    if project_type == "technical" and not raw_text:
        raise ValueError("rawText (README.md content) is required for technical projects.")
    if not raw_text and not proof_url:
        raise ValueError("Provide rawText (README.md / notes) or a proof URL — nothing to analyze.")

    # --- Assemble the source material (the ONLY facts the model may use) ---
    context_parts: List[str] = []
    if raw_text:
        context_parts.append(raw_text[:INGEST_SOURCE_MAX_CHARS])
    if proof_url:
        if raw_text:
            context_parts.append(f"[Proof URL provided by the user: {proof_url}]")
        else:
            metadata = _fetch_proof_metadata(proof_url, warnings)
            if metadata:
                context_parts.append(f"[Proof URL metadata for {proof_url}]\n{metadata}")
            else:
                # Graceful fallback — no readable metadata (private/blocked link,
                # login wall, or a Drive page without parseable title/description).
                # The caller owns this warning so it fires even when the fetch
                # itself did not raise (e.g. an empty 200 response).
                context_parts.append(
                    f"[Proof URL provided by the user: {proof_url}] (content unavailable)"
                )
                warnings.append(
                    "Proof URL content was unavailable (private/blocked or no readable "
                    "metadata) — Garud analyzed the link context only; add notes for "
                    "better results."
                )
    source_text = "\n\n".join(context_parts)

    # --- Garud generation (Purification — multi-provider cascade: primary ->
    # NVIDIA fallback -> configured OpenRouter/Groq/Gemini, progressive
    # 20s/35s/45s timeouts, empty-response guard, jittered 0.8s/1.6s backoff,
    # one-shot stricter-JSON reminder.
    # Phase 2 — zero dead-end: total gateway exhaustion (GarudGatewayOverloaded)
    # degrades to the DETERMINISTIC local synthesis below (verbatim source
    # bullets + dictionary-scan skills; metadata never guessed) flagged
    # fallbackUsed: true — 200 OK, never a dead-end 503.) ---
    client = _create_nim_client()
    messages = [
        {"role": "system", "content": INGEST_SYSTEM_PROMPT},
        {"role": "user", "content": _build_ingest_user_prompt(request, source_text)},
    ]
    chain = _garud_chain_for(client)
    try:
        raw = _garud_json_completion(client, messages, chain=chain)
    except GarudGatewayOverloadedError:
        # Deterministic local fallback — the bullets are VERBATIM material from
        # the user's own README/notes (bullet lines first, then metric-rich
        # sentences), the skills come from the deterministic canonical
        # dictionary scan (empty AI candidates), and extracted* metadata stays
        # "" (never guessed without the model's verified extraction).
        fallback_bullets, fallback_warnings = local_project_ingest(source_text)
        warnings.extend(fallback_warnings)
        fallback_bullets = _clean_bullets(fallback_bullets, warnings)
        _verify_bullets_against_source(fallback_bullets, source_text, warnings)
        fallback_skills = _extract_verified_skills(
            source_text,
            [],  # no AI candidates — the deterministic pass-1 scan only
            [str(skill) for skill in (request.existingSkills or [])],
            warnings,
        )
        return ProjectIngestResponse(
            bullets=fallback_bullets,
            suggestedSkills=fallback_skills,
            warnings=warnings,
            extractedTitle="",
            extractedStartDate="",
            extractedEndDate="",
            fallbackUsed=True,
            fallbackReason=LOCAL_FALLBACK_REASON,
        )

    bullets = _clean_bullets(raw.get("bullets"), warnings)
    _verify_bullets_against_source(bullets, source_text, warnings)
    suggested_skills = _extract_verified_skills(
        source_text,
        raw.get("candidate_skills"),
        [str(skill) for skill in (request.existingSkills or [])],
        warnings,
    )
    metadata = _extract_readme_metadata(raw, source_text, warnings)
    return ProjectIngestResponse(
        bullets=bullets,
        suggestedSkills=suggested_skills,
        warnings=warnings,
        **metadata,
    )