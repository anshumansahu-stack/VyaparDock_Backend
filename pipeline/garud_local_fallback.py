"""Deterministic local fallback matcher — the zero dead-end guarantee.

Purification (multi-provider cascade task): when EVERY upstream Garud LLM
endpoint fails (HTTP 502/503/504/429, network timeout or an empty response
after the full provider cascade), the QuickCraft JD auto-select flow degrades
to THIS module instead of dead-ending with an error. It is a pure-Python,
fully offline, deterministic ranker:

  • JD side   — canonical skill signals from the shared canonicalTags.json
                dictionary scan (``extract_canonical_skills_from_text``) plus
                stopword-filtered word tokens;
  • Vault side— every catalog entry's free text + its deterministic skill bag
                (``extract_entry_skill_bag`` — the SAME skillBags pipeline the
                vault PUT computes) + the entry's explicit user-declared skill
                arrays;
  • Scoring   — TF-IDF-style weighted token overlap: every shared token
                contributes ``idf(token) = ln(1 + N / df)``, and every shared
                CANONICAL skill contributes an extra ``_SKILL_MATCH_BONUS``
                weight (skill matches are the strongest relevance signal).

The response is flagged ``fallbackUsed: true`` + ``fallbackReason`` so the
frontend shows the subtle "Garud gateway was slow — matched your Vault using
fast local mode" info toast and renders the items normally. Only existing
vault ids are ever returned (caps + 1-entry minimums honored) — zero
hallucination by construction.

Scope note: Karman-o-meter SCORING (step3/step4) and JD keyword-gap extraction
are already deterministic local NLP with NO LLM seam — they are immune to
gateway failures by design. This module closes the last AI-dependent dead end
(JD -> Vault selection). Purely generative actions (draft generation, README
ingest, entry refinement) cannot be synthesized locally — their routes map
total gateway exhaustion to a clean 503 ("AI gateway temporarily overloaded
on this network. Please retry in a few seconds.") instead of a raw 502.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Set, Tuple

if __package__:
    from .sandhaan_engine import (
        extract_canonical_skills_from_text,
        extract_entry_skill_bag,
    )
else:  # pragma: no cover - bare-module import (pipeline/test.py path layout)
    from sandhaan_engine import (
        extract_canonical_skills_from_text,
        extract_entry_skill_bag,
    )

# Exact reason string flagged on every locally-matched response (task contract).
LOCAL_FALLBACK_REASON = "AI gateway busy — used fast local matcher"

# Canonical-skill overlap is the strongest relevance signal — weight it above
# a plain shared token.
_SKILL_MATCH_BONUS = 2.5

# Section -> free-text fields feeding the token-overlap score.
_LOCAL_TEXT_FIELDS: Dict[str, Tuple[str, ...]] = {
    "education": ("organisation", "degree", "studyboard", "edudescription", "course"),
    "experiences": ("jobtitle", "employer", "jobdescription"),
    "projects": ("projecttitle", "projectdescription"),
    "technicalSkills": ("category",),
    "responsibilities": ("position", "organisation", "posdescription"),
    "achievements": ("achtitle", "achdesc"),
}

# Section -> explicit user-declared skill arrays (trusted, never gated).
_LOCAL_SKILL_FIELDS: Dict[str, Tuple[str, ...]] = {
    "experiences": ("skills", "technologies"),
    "projects": ("skillstack", "skills", "technologies"),
    "technicalSkills": ("skillList",),
    "responsibilities": ("skills", "technologies"),
    "achievements": ("skills", "technologies"),
}

# Narrative sections whose skill bags come from the shared deterministic
# extractor (text scan + explicit arrays, canonical casing).
_BAG_SECTIONS = frozenset({"experiences", "projects", "responsibilities", "achievements"})

# Tokens keep tech punctuation (node.js, c++, ci/cd, rest apis) so canonical
# skill phrases survive tokenization.
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.+#/-]*")

# Minimal function-word set — the IDF weighting does the heavy lifting for the
# rest (common words across the corpus simply carry less weight).
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "you", "our", "are", "will", "has", "have",
        "not", "but", "all", "can", "from", "this", "that", "they", "their",
        "your", "into", "also", "via", "per", "new", "one", "two", "well",
        "must", "should", "like", "join", "looking", "seeking", "etc", "who",
        "what", "when", "where", "how", "why", "about", "above", "after",
        "again", "because", "before", "being", "below", "between", "both",
        "during", "each", "few", "more", "most", "other", "over", "same",
        "some", "such", "than", "too", "very", "was", "were", "been", "having",
        "here", "there", "only", "own", "just", "now", "any", "ability",
        "work", "working", "works", "role", "team", "teams", "year", "years",
        "strong", "good", "great", "knowledge", "understanding", "using",
        "used", "plus", "requirements", "requirement", "experience",
        "experiences", "skills", "skill", "qualifications", "among", "across",
    }
)


def local_jd_skill_extraction(jd_text: Any) -> List[str]:
    """Deterministic JD skill extraction — every canonical skill explicitly
    present in the JD (the shared canonicalTags.json word-boundary scan;
    nothing is ever inferred)."""
    return extract_canonical_skills_from_text(jd_text)


def _tokenize(text: Any) -> List[str]:
    tokens = _TOKEN_RE.findall(str(text or "").lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def _entry_text_and_skills(section: str, entry: Dict[str, Any]) -> Tuple[str, Set[str]]:
    """Free text + lowercase skill set used to score ONE vault entry."""
    parts = [
        str(entry.get(field) or "")
        for field in _LOCAL_TEXT_FIELDS.get(section, ())
    ]
    text = " ".join(part for part in parts if part.strip())
    skills: Set[str] = set()
    if section in _BAG_SECTIONS:
        for tag in extract_entry_skill_bag(section, entry):
            skills.add(tag.lower())
    for field in _LOCAL_SKILL_FIELDS.get(section, ()):
        raw = entry.get(field)
        items = raw if isinstance(raw, list) else ([raw] if raw else [])
        for item in items:
            cleaned = str(item or "").strip()
            if cleaned:
                skills.add(cleaned.lower())
    return text, skills


def local_quickcraft_auto_select(
    job_description: str,
    vault: Dict[str, Any],
    labels: Dict[str, List[Tuple[str, str]]],
    placed_by_section: Dict[str, List[str]],
    section_caps: Dict[str, int],
) -> Tuple[Dict[str, List[str]], str, List[str]]:
    """Deterministic local replacement for the Garud AI auto-select.

    Returns ``(selectedIds, matchSummary, warnings)`` — the same three-value
    contract :func:`step8._prune_selection` guarantees for AI output, produced
    WITHOUT any upstream call: every returned id exists in the vault catalog
    (or is the personalDetails sentinel), caps account for placed entries and
    every non-empty section carries at least one entry. Fully deterministic —
    ties break on vault order, no randomness, no network.
    """
    vault = vault if isinstance(vault, dict) else {}
    warnings: List[str] = []

    # --- JD side ------------------------------------------------------------
    jd_text = str(job_description or "")
    jd_token_set = set(_tokenize(jd_text))
    jd_skill_set = {skill.lower() for skill in local_jd_skill_extraction(jd_text)}

    # --- Vault side: per-section entry lookup + text/skill extraction -------
    lookup: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for section in section_caps:
        bucket: Dict[str, Dict[str, Any]] = {}
        items = vault.get(section)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                vault_id = str(item.get("vault_id") or "").strip()
                if vault_id:
                    bucket[vault_id] = item
        lookup[section] = bucket

    entry_tokens: Dict[Tuple[str, str], Set[str]] = {}
    entry_skills: Dict[Tuple[str, str], Set[str]] = {}
    corpus: List[Set[str]] = [jd_token_set]
    for section in section_caps:
        if section == "personalDetails":
            continue  # scalar object — deterministic sentinel, never ranked
        for entry_id, _label in labels.get(section) or []:
            item = lookup.get(section, {}).get(entry_id)
            if not isinstance(item, dict):
                continue
            text, skills = _entry_text_and_skills(section, item)
            tokens = set(_tokenize(text))
            entry_tokens[(section, entry_id)] = tokens
            entry_skills[(section, entry_id)] = skills
            corpus.append(tokens)

    # --- TF-IDF-style weights over the (JD + entries) corpus -----------------
    doc_count = max(1, len(corpus))
    doc_freq: Dict[str, int] = {}
    for token_set in corpus:
        for token in token_set:
            doc_freq[token] = doc_freq.get(token, 0) + 1

    def _idf(token: str) -> float:
        return math.log(1.0 + doc_count / doc_freq.get(token, 1))

    # --- Rank + select per section ------------------------------------------
    selected: Dict[str, List[str]] = {}
    for section, cap in section_caps.items():
        catalog = labels.get(section) or []
        if section == "personalDetails":
            # Deterministic rule (identical to the AI path): the sentinel is
            # always included first when available and not yet placed.
            placed_ids = {str(pid) for pid in placed_by_section.get(section, [])}
            if catalog and catalog[0][0] not in placed_ids:
                selected[section] = [catalog[0][0]]
            else:
                selected[section] = []
            continue

        placed_ids = [
            str(pid)
            for pid in placed_by_section.get(section, [])
            if any(pid == entry_id for entry_id, _ in catalog)
        ]
        placed_set = set(placed_ids)
        free_slots = max(0, cap - len(placed_ids))

        ranked: List[Tuple[float, int, str]] = []
        for index, (entry_id, _label) in enumerate(catalog):
            tokens = entry_tokens.get((section, entry_id), set())
            skills = entry_skills.get((section, entry_id), set())
            score = sum(_idf(token) for token in tokens & jd_token_set)
            score += _SKILL_MATCH_BONUS * sum(
                _idf(skill) for skill in skills & jd_skill_set
            )
            ranked.append((-score, index, entry_id))
        ranked.sort()  # deterministic: score desc, then vault order

        picked = [
            entry_id
            for negative_score, _index, entry_id in ranked
            if negative_score < 0.0 and entry_id not in placed_set
        ][:free_slots]

        if catalog and not placed_ids and not picked:
            # Minimum-1 backfill (identical deterministic rule to the AI path).
            picked = [catalog[0][0]]
            warnings.append(
                f"Local matcher: no JD-keyword overlap for any {section} entry — "
                "selected the first Master Vault entry to satisfy the 1-entry "
                "minimum."
            )
        selected[section] = picked

    # --- Summary + the honest fallback warning -------------------------------
    total = sum(len(ids) for ids in selected.values())
    sections_covered = sum(1 for ids in selected.values() if ids)
    top_signals = local_jd_skill_extraction(jd_text)[:6]
    summary = (
        f"Fast local matcher: selected {total} Master Vault "
        f"entr{'y' if total == 1 else 'ies'} across {sections_covered} "
        f"section{'s' if sections_covered != 1 else ''} by JD keyword + "
        "canonical-skill overlap."
    )
    if top_signals:
        summary += f" Top JD signals: {', '.join(top_signals)}."
    summary += " The AI gateway was busy — this selection is deterministic and complete."
    warnings.insert(
        0,
        "The AI gateway was unreachable or overloaded — the deterministic local "
        "matcher selected your Vault entries instead (only existing vault ids; "
        "zero hallucination).",
    )
    return selected, summary[:500], warnings