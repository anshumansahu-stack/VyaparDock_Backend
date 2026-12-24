"""Find skill and contextual-keyword gaps between cleaned resume and JD text.

Skill recognition is delegated to :mod:`scorer`; this module only formats
and compares the recognized skills and ranks non-skill terms from the JD.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Sequence

if __package__:
    from .step3_scorer import APPROVED_SKILLS, extract_skills
else:
    from step3_scorer import APPROVED_SKILLS, extract_skills

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:  # Use a deterministic standard-library fallback if absent.
    TfidfVectorizer = None  # type: ignore[assignment,misc]


_TOKEN_RE = re.compile(r"(?u)\b\w+\b")

# --- Purification — dense-JD latency fix --------------------------------------
# A dense ~350-word multi-track JD (5 engineering tracks × 35+ skills) can
# name dozens of canonical skills. Only the JD_SKILL_CAP highest-signal
# canonical skills ride the analysis response (ordered by occurrence count
# desc, first appearance as tie-break) — the gap lists stay scannable, the
# payload bounded, and downstream consumers (results page, AI draft grounding)
# never drown in skill noise. Keyword lists remain complete (uncapped).
JD_SKILL_CAP = 25

# 1-entry token cache: _first_appearance_index runs inside sort keys
# (O(K log K) calls) and the surface-form lookups run per skill — the old
# implementation re-ran _TOKEN_RE.findall(cleaned_jd) on EVERY call
# (O(K·T) tokenization for K terms over a T-token JD). The cache makes
# re-tokenization O(1) per call, which is the difference between seconds and
# minutes on dense multi-track JDs.
_JD_TOKEN_CACHE: list = []


def _jd_tokens(cleaned_jd: str) -> list[str]:
    """Casefolded JD token list with a 1-entry cache (see _JD_TOKEN_CACHE)."""
    if not _JD_TOKEN_CACHE or _JD_TOKEN_CACHE[0] != cleaned_jd:
        _JD_TOKEN_CACHE[:] = [
            cleaned_jd,
            [token.casefold() for token in _TOKEN_RE.findall(cleaned_jd)],
        ]
    return _JD_TOKEN_CACHE[1]


def _spaced_surface_lookup(cleaned_jd: str) -> dict[str, str]:
    """One-pass map: casefolded token-join -> earliest spaced surface form.

    BATCHED replacement for the per-skill O(T) rescans in
    :func:`_surface_form_for_skill`: a single pass over the JD registers the
    3- and 2-token joins per start position (first occurrence wins — the same
    earliest-start selection the old ``min(spaced_matches)`` scan produced),
    turning N skill lookups from O(N·T) comparisons into O(T + N) dict hits.
    """
    tokens = cleaned_jd.split()
    lookup: dict[str, str] = {}
    for start in range(len(tokens)):
        for width in (3, 2):
            if start + width > len(tokens):
                continue
            key = "".join(tokens[start : start + width]).casefold()
            if key not in lookup:
                lookup[key] = " ".join(tokens[start : start + width])
    return lookup


BOILERPLATE_NON_SKILLS: frozenset[str] = frozenset(
    {
        "hiring",
        "intern",
        "internship",
        "candidate",
        "applicant",
        "role",
        "position",
        "team",
        "work",
        "working",
        "experience",
        "requirements",
        "responsibilities",
    }
)
_FILLER_BIGRAM_TOKENS: frozenset[str] = frozenset(
    {
        "using",
        "present",
        "build",
        "experience",
        "good",
        "strong",
        "basic",
        "familiarity",
        "hiring",
        "intern",
        "requirements",
        "skills",
    }
)


def _surface_form_for_skill(skill: str, cleaned_jd: str) -> str:
    """Use a spaced JD span for display when it maps to a canonical skill key.

    Convenience wrapper over :func:`_spaced_surface_lookup` (kept for the
    self-tests and single-skill callers); hot paths inside
    :func:`analyze_keyword_gaps` build the lookup ONCE and reuse it for every
    skill instead of rescanning the JD per skill.
    """
    return _spaced_surface_lookup(cleaned_jd).get(skill.casefold(), skill)


def _skill_surface_tokens(cleaned_jd: str, skills: set[str]) -> set[str]:
    """Return component tokens from spaced surface forms of recognized skills."""
    components: set[str] = set()
    for skill in skills:
        surface = _surface_form_for_skill(skill, cleaned_jd)
        components.update(token.casefold() for token in surface.split())
    return components


def _first_appearance_index(term: str, cleaned_jd: str) -> int:
    """Return the first JD token offset for a unigram or contiguous n-gram."""
    tokens = _jd_tokens(cleaned_jd)
    phrase = tuple(token.casefold() for token in term.split())
    width = len(phrase)
    for start in range(max(0, len(tokens) - width + 1)):
        if tuple(tokens[start : start + width]) == phrase:
            return start
    return len(tokens)


def _contains_ngram(tokens: Sequence[str], ngram: Sequence[str]) -> bool:
    """Return whether an exact contiguous token sequence occurs in ``tokens``."""
    width = len(ngram)
    if width == 0 or width > len(tokens):
        return False
    return any(
        tuple(tokens[start : start + width]) == tuple(ngram)
        for start in range(len(tokens) - width + 1)
    )


# ---------------------------------------------------------------------------
# Clause-aware, POS-filtered, lemmatization-deduplicated keyword engine.
# No external NLP data is required: POS tagging and lemmatization are
# deterministic rule-based fallbacks (NLTK is installed but ships without its
# punkt/tagger/wordnet data here, and spaCy is not installed).
# ---------------------------------------------------------------------------

CANONICAL_PHRASES: frozenset[str] = frozenset(
    {
        "data analyst", "data analysis", "data cleaning", "data visualization",
        "data modeling", "data engineering", "data science", "data pipelines",
        "data workflows", "business intelligence", "business analyst",
        "version control", "source control", "machine learning", "deep learning",
        "neural networks", "natural language processing", "computer vision",
        "big data", "cloud computing", "analytical thinking", "critical thinking",
        "problem solving", "stakeholder management", "project management",
        "time management", "root cause analysis", "statistical analysis",
        "ab testing", "a b testing", "kpi dashboard", "interactive dashboards",
        "tableau dashboards", "power bi", "scikit learn", "etl pipelines",
        "financial analysis", "market analysis", "risk management",
        "process improvement", "quality assurance", "cross functional",
        "end to end", "data driven", "decision making",
    }
)

# Generic tokens that may appear inside a multi-word skill surface (e.g.
# "data" in "data engineering") but must NOT be treated as skill fragments,
# otherwise legitimate keyword phrases such as "data analyst" get over-stripped.
_GENERIC_SKILL_TOKENS: frozenset[str] = frozenset(
    {
        "data", "business", "cloud", "web", "app", "software", "system",
        "service", "product", "project", "team", "platform", "solution",
        "process", "strategy", "operations", "marketing", "sales", "finance",
        "customer", "user", "users", "experience", "skill", "skills", "role",
        "work", "working", "development", "management", "engineering",
        "science", "analysis", "analyst", "intelligence",
    }
)

_IRREGULAR_LEMMA: dict[str, str] = {
    "analyse": "analysis", "analyze": "analysis", "analysing": "analysis",
    "analyzing": "analysis", "analysed": "analysis", "analyzed": "analysis",
    "analyses": "analysis", "analyst": "analysis", "analysts": "analysis",
    "visualize": "visualization", "visualise": "visualization",
    "visualizing": "visualization", "visualising": "visualization",
    "visualized": "visualization", "visualised": "visualization",
    "visualizes": "visualization", "visualises": "visualization",
    "visualizations": "visualization", "visualisations": "visualization",
    "cleaning": "cleaning", "cleaned": "cleaning", "cleans": "cleaning",
    "clean": "cleaning",
    "reporting": "reporting", "reported": "reporting", "reports": "reporting",
    "report": "reporting",
    "building": "build", "built": "build", "builds": "build",
    "presenting": "presentation", "presented": "presentation",
    "presents": "presentation",
    "managing": "management", "managed": "management", "manages": "management",
    "developing": "development", "developed": "development",
    "develops": "development", "developer": "development",
    "developers": "development",
    "creating": "creation", "created": "creation", "creates": "creation",
    "designing": "design", "designed": "design", "designs": "design",
    "implementing": "implementation", "implemented": "implementation",
    "implements": "implementation",
    "supporting": "support", "supported": "support", "supports": "support",
    "leading": "leadership", "led": "leadership", "leads": "leadership",
    "driving": "drive", "driven": "drive", "drives": "drive",
    "ensuring": "ensure", "ensured": "ensure", "ensures": "ensure",
    "maintaining": "maintenance", "maintained": "maintenance",
    "optimizing": "optimization", "optimised": "optimization",
    "optimized": "optimization", "optimizes": "optimization",
    "streamlining": "streamline", "streamlined": "streamline",
    "collaborating": "collaboration", "collaborated": "collaboration",
    "communicating": "communication", "communicated": "communication",
    "delivering": "delivery", "delivered": "delivery", "delivers": "delivery",
    "translating": "translation", "translated": "translation",
    "writing": "write", "wrote": "write", "written": "write", "writes": "write",
    "using": "use", "used": "use", "uses": "use",
    "working": "work", "worked": "work", "works": "work",
}

_KNOWN_VERBS: frozenset[str] = frozenset(
    {
        "analyse", "analyze", "analysing", "analyzing", "analysed", "analyzed",
        "build", "built", "present", "presents", "presented", "deliver",
        "delivers", "delivered", "create", "creates", "created", "develop",
        "develops", "developed", "manage", "manages", "managed", "lead",
        "leads", "led", "work", "works", "worked", "use", "uses", "used",
        "clean", "cleans", "cleaned", "design", "designs", "designed",
        "implement", "implements", "implemented", "support", "supports",
        "supported", "collaborate", "collaborates", "collaborated",
        "communicate", "communicates", "communicated", "drive", "drives",
        "drove", "ensure", "ensures", "ensured", "maintain", "maintains",
        "maintained", "optimize", "optimise", "optimizes", "optimized",
        "optimised", "own", "owns", "partner", "partners", "provide",
        "provides", "provided", "review", "reviews", "reviewed", "streamline",
        "streamlines", "translate", "translates", "write", "writes", "wrote",
        "report", "reports", "reported", "show", "shows", "make", "makes",
        "made", "take", "takes", "took", "give", "gives", "gave", "help",
        "helps", "helped", "join", "joins", "looking", "seeking", "hiring",
        "handle", "handles",
    }
)

_KNOWN_ADJ: frozenset[str] = frozenset(
    {
        "good", "strong", "basic", "interactive", "analytical", "business",
        "financial", "technical", "excellent", "solid", "proven", "deep",
        "big", "cloud", "statistical", "critical", "creative", "effective",
        "efficient", "scalable", "robust", "agile", "cross", "functional",
        "full", "front", "back", "end", "natural", "computer", "artificial",
        "data", "machine", "power", "version", "source", "driven", "senior",
        "junior", "entry", "level", "hands",
    }
)

_ADJ_SUFFIXES = ("able", "ible", "ous", "ive", "ic", "al", "ary", "ful", "less", "ish", "ent", "ant")
_NOUN_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ism", "ance", "ence", "ship", "hood", "dom", "ist", "er", "or", "age", "ure")


def lemmatize_token(token: str) -> str:
    """Return a deterministic canonical root for a single token.

    A small irregular map collapses the analyse/analysis family (and other
    common resume verbs); suffix rules handle regular plurals and inflections.
    """
    t = token.casefold()
    if t in _IRREGULAR_LEMMA:
        return _IRREGULAR_LEMMA[t]
    if len(t) >= 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) >= 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    if len(t) >= 6 and t.endswith("ing"):
        stem = t[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if len(t) >= 5 and t.endswith("ed"):
        stem = t[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    return t


def _lemma_key(term: str) -> str:
    return " ".join(lemmatize_token(t) for t in term.split())


def heuristic_pos(token: str) -> str:
    """Return a coarse POS tag: ``NOUN``, ``ADJ``, ``VERB``, or ``ADV``."""
    t = token.casefold()
    if t in _KNOWN_VERBS:
        return "VERB"
    if t.endswith("ly"):
        return "ADV"
    if t in _KNOWN_ADJ:
        return "ADJ"
    if any(t.endswith(suffix) for suffix in _ADJ_SUFFIXES):
        return "ADJ"
    if any(t.endswith(suffix) for suffix in _NOUN_SUFFIXES):
        return "NOUN"
    if t.endswith("ing") or t.endswith("ed"):
        return "VERB"
    return "NOUN"


def _valid_bigram(first: str, second: str, term: str) -> bool:
    """Allow ADJ+NOUN, NOUN/ADJ+gerund, and canonical NOUN+NOUN only.

    Rejects VERB-first fragments (``analyse business``), NOUN+ADJ inversions
    (``communication analytical``), adverb pairs, and non-canonical NOUN+NOUN
    noise (``insights stakeholders``).
    """
    p1, p2 = heuristic_pos(first), heuristic_pos(second)
    if p1 in ("VERB", "ADV") or p2 == "ADV":
        return False
    if p1 == "ADJ" and p2 == "NOUN":
        return True
    if p2 == "VERB" and second.casefold().endswith("ing"):
        # Gerunds act as nouns: ADJ+gerund always (analytical thinking);
        # NOUN+gerund only for canonical phrases (data cleaning).
        if p1 == "ADJ":
            return True
        if p1 == "NOUN" and term in CANONICAL_PHRASES:
            return True
        return False
    if p1 == "NOUN" and p2 == "NOUN" and term in CANONICAL_PHRASES:
        return True
    return False


def _clause_token_lists(text: str) -> list[list[str]]:
    """Tokenize each clause (split on newlines) independently.

    Because ``clean_text`` preserves clause boundaries as ``\\n``, n-grams
    generated per clause can never cross bullets, line breaks, list
    separators, or sentence-ending punctuation.
    """
    return [
        _TOKEN_RE.findall(clause)
        for clause in text.split("\n")
        if clause.strip()
    ]


def _candidate_map(cleaned_jd: str) -> dict[str, dict]:
    """Map each clause-bounded JD n-gram (1-2 grams) to its width and spans."""
    mapping: dict[str, dict] = {}
    for clause_index, tokens in enumerate(_clause_token_lists(cleaned_jd)):
        for width in (1, 2):
            for start in range(len(tokens) - width + 1):
                term = " ".join(tokens[start : start + width])
                entry = mapping.setdefault(term, {"width": width, "spans": []})
                entry["spans"].append((clause_index, start, width))
    return mapping


def _score_candidates(
    cleaned_resume: str,
    cleaned_jd: str,
    candidates: dict[str, dict],
) -> dict[str, float]:
    """Clause-aware smoothed two-document TF-IDF score for each JD n-gram."""
    def doc_ngrams(text: str) -> Counter[str]:
        counts: Counter[str] = Counter()
        for tokens in _clause_token_lists(text):
            for width in (1, 2):
                for start in range(len(tokens) - width + 1):
                    counts[" ".join(tokens[start : start + width])] += 1
        return counts

    resume_ngrams = doc_ngrams(cleaned_resume)
    jd_ngrams = doc_ngrams(cleaned_jd)
    documents = (resume_ngrams, jd_ngrams)
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    idf = {
        term: math.log((1.0 + len(documents)) / (1.0 + frequency)) + 1.0
        for term, frequency in document_frequency.items()
    }
    scores: dict[str, float] = {}
    for term in candidates:
        frequency = jd_ngrams.get(term, 0)
        if frequency <= 0:
            continue
        scores[term] = (1.0 + math.log(frequency)) * idf.get(term, 1.0)
    return scores


def _skill_fragment_tokens(cleaned_jd: str, skills: set[str]) -> set[str]:
    """Return tokens belonging to a JD skill surface that must be isolated.

    Single-token skills (``tableau``, ``excel``, ``pandas``) and non-generic
    components of multi-word skills (``power``/``bi`` in ``power bi``) are
    returned so they are stripped from keyword lists. Generic words such as
    ``data`` are exempt so phrases like ``data analyst`` survive.

    The spaced surface lookup is built ONCE for the whole skill set (batched
    matching) instead of rescanning the JD per skill.
    """
    fragments: set[str] = set()
    surface_lookup = _spaced_surface_lookup(cleaned_jd)
    for skill in skills:
        surface = surface_lookup.get(skill.casefold(), skill)
        for token in surface.split():
            token = token.casefold()
            if token in _GENERIC_SKILL_TOKENS:
                continue
            fragments.add(token)
    return fragments


def _is_skill_related_candidate(term: str, skill_fragment_tokens: set[str]) -> bool:
    """Exclude an approved skill, its spaced phrase, or any skill fragment."""
    if term.replace(" ", "").casefold() in APPROVED_SKILLS:
        return True
    return bool({token.casefold() for token in term.split()} & skill_fragment_tokens)


def _is_boilerplate_skill(skill: str, surface: str) -> bool:
    """Identify generic recruitment words accidentally included as skills."""
    canonical = skill.replace(" ", "").casefold()
    surface_tokens = [token.casefold() for token in surface.split()]
    return canonical in BOILERPLATE_NON_SKILLS or (
        len(surface_tokens) == 1 and surface_tokens[0] in BOILERPLATE_NON_SKILLS
    )


def _select_keywords(
    cleaned_jd: str,
    candidates: dict[str, dict],
    scores: dict[str, float],
    skill_fragment_tokens: set[str],
) -> list[str]:
    """Greedy coverage-based selection with n-gram subsumption.

    Canonical phrases are locked first, then longer n-grams, then higher
    TF-IDF. A candidate is skipped when every one of its occurrences is
    already covered by a selected phrase, so constituent 1-grams
    (``scikit``/``learn``/``bi``) are suppressed unless they also appear
    standalone outside the phrase context.
    """
    valid: dict[str, dict] = {}
    for term, info in candidates.items():
        tokens = [token.casefold() for token in term.split()]
        width = info["width"]
        if _is_skill_related_candidate(term, skill_fragment_tokens):
            continue
        if width == 1 and tokens[0] in (BOILERPLATE_NON_SKILLS | _FILLER_BIGRAM_TOKENS):
            continue
        if width == 2 and any(token in _FILLER_BIGRAM_TOKENS for token in tokens):
            continue
        if width == 2 and not _valid_bigram(term.split()[0], term.split()[1], term):
            continue
        valid[term] = info

    ordered = sorted(
        valid,
        key=lambda term: (
            0 if term in CANONICAL_PHRASES else 1,
            -valid[term]["width"],
            -scores.get(term, 0.0),
            _first_appearance_index(term, cleaned_jd),
        ),
    )

    covered: set[tuple[int, int]] = set()
    selected: list[str] = []
    for term in ordered:
        spans = valid[term]["spans"]
        if all(
            all((clause_index, start + offset) in covered for offset in range(width))
            for (clause_index, start, width) in spans
        ):
            continue
        selected.append(term)
        for (clause_index, start, width) in spans:
            for offset in range(width):
                covered.add((clause_index, start + offset))
    return selected


def _dedupe_by_lemma(
    selected: list[str],
    scores: dict[str, float],
    cleaned_jd: str,
) -> list[str]:
    """Collapse morphological variants (analyse/analysis/...) to one term."""
    groups: dict[str, list[str]] = {}
    for term in selected:
        groups.setdefault(_lemma_key(term), []).append(term)
    deduped: list[str] = []
    for terms in groups.values():
        terms.sort(key=lambda t: (-scores.get(t, 0.0), _first_appearance_index(t, cleaned_jd)))
        deduped.append(terms[0])
    deduped.sort(key=lambda t: _first_appearance_index(t, cleaned_jd))
    return deduped


def analyze_keyword_gaps(
    cleaned_resume: str,
    cleaned_jd: str,
    top_k_keywords: int | None = None,
) -> dict[str, list[str]]:
    """Return missing/matched skills and missing contextual JD keywords.

    Skill identification and ordering of skill occurrences come directly from
    :func:`extract_skills` imported from ``scorer``. JD skills are ranked by
    occurrence count, capped at the ``JD_SKILL_CAP`` (25) highest-signal
    canonical skills, and displayed using spaced forms found in the JD.

    Args:
        cleaned_resume: Normalized resume text.
        cleaned_jd: Normalized job-description text.
        top_k_keywords: Deprecated; accepted for backward compatibility but
            ignored, because keyword lists are complete (no truncation).

    Returns:
        A dictionary with ``missing_skills``, ``matched_skills``,
        ``matched_keywords``, and ``missing_keywords`` lists. All lists are
        deduplicated and default to empty lists.

    Raises:
        TypeError: If either text input is not a string or ``top_k_keywords``
            is not ``None`` or a non-negative integer.
    """
    if not isinstance(cleaned_resume, str) or not isinstance(cleaned_jd, str):
        raise TypeError("cleaned_resume and cleaned_jd must both be strings")
    if top_k_keywords is not None and (
        isinstance(top_k_keywords, bool)
        or not isinstance(top_k_keywords, int)
        or top_k_keywords < 0
    ):
        raise TypeError("top_k_keywords must be a non-negative integer or None")

    empty_result = {
        "missing_skills": [],
        "matched_skills": [],
        "matched_keywords": [],
        "missing_keywords": [],
    }
    if not cleaned_jd.strip():
        return empty_result

    jd_skills = extract_skills(cleaned_jd)
    resume_skills = extract_skills(cleaned_resume)
    resume_skill_set = set(resume_skills)
    jd_skill_counts = Counter(jd_skills)
    first_appearance: dict[str, int] = {}
    for index, skill in enumerate(jd_skills):
        first_appearance.setdefault(skill, index)
    ordered_unique_skills = sorted(
        jd_skill_counts,
        key=lambda skill: (-jd_skill_counts[skill], first_appearance[skill]),
    )
    # Purification — dense-JD latency fix: cap the extracted JD skills at the
    # JD_SKILL_CAP (25) highest-signal canonical skills (occurrence count desc,
    # first appearance tie-break) BEFORE any surface/boilerplate processing,
    # so a 5-track 35+ skill JD stays fast and the response bounded.
    ordered_unique_skills = ordered_unique_skills[:JD_SKILL_CAP]

    # One batched surface lookup for the whole skill set (instead of a per-skill
    # O(T) JD rescan in _surface_form_for_skill).
    surface_lookup = _spaced_surface_lookup(cleaned_jd)
    skill_surfaces = {
        skill: surface_lookup.get(skill.casefold(), skill)
        for skill in ordered_unique_skills
    }
    non_boilerplate_missing_skills = [
        skill
        for skill in ordered_unique_skills
        if not _is_boilerplate_skill(skill, skill_surfaces[skill])
    ]
    missing_skills = [
        skill_surfaces[skill]
        for skill in non_boilerplate_missing_skills
        if skill not in resume_skill_set
    ]
    matched_skills = [
        skill_surfaces[skill]
        for skill in ordered_unique_skills
        if skill in resume_skill_set
    ]
    skills_for_keyword_filter = {
        skill
        for skill in ordered_unique_skills
        if skill in resume_skill_set or skill in non_boilerplate_missing_skills
    }
    skill_fragment_tokens = _skill_fragment_tokens(cleaned_jd, skills_for_keyword_filter)
    candidates = _candidate_map(cleaned_jd)
    scores = _score_candidates(cleaned_resume, cleaned_jd, candidates)
    selected = _select_keywords(cleaned_jd, candidates, scores, skill_fragment_tokens)
    selected = _dedupe_by_lemma(selected, scores, cleaned_jd)

    resume_tokens = _TOKEN_RE.findall(cleaned_resume)
    resume_token_set = set(resume_tokens)
    resume_lemmas = [lemmatize_token(token) for token in resume_tokens]
    resume_lemma_set = set(resume_lemmas)
    resume_bigrams = set(zip(resume_tokens, resume_tokens[1:]))
    resume_lemma_bigrams = set(zip(resume_lemmas, resume_lemmas[1:]))

    def is_matched(term: str) -> bool:
        tokens = term.split()
        if len(tokens) == 1:
            return (
                tokens[0] in resume_token_set
                or lemmatize_token(tokens[0]) in resume_lemma_set
            )
        surface = tuple(tokens)
        lemma = tuple(lemmatize_token(token) for token in tokens)
        return surface in resume_bigrams or lemma in resume_lemma_bigrams

    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    for term in selected:
        target = matched_keywords if is_matched(term) else missing_keywords
        if term not in target:
            target.append(term)
    return {
        "missing_skills": list(dict.fromkeys(missing_skills)),
        "matched_skills": list(dict.fromkeys(matched_skills)),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
    }


def _run_self_tests() -> None:
    """Run deterministic behavior checks when the taxonomy is available."""
    exact = analyze_keyword_gaps(
        "python sql power bi tableau version control",
        "python sql power bi tableau version control",
    )
    assert exact["missing_skills"] == []
    assert exact["missing_keywords"] == []

    partial = analyze_keyword_gaps(
        "python sql",
        "python sql power bi tableau version control",
    )
    assert {"python", "sql"}.issubset(set(partial["matched_skills"]))
    if "powerbi" in APPROVED_SKILLS:
        assert "power bi" in partial["missing_skills"] or "powerbi" in partial[
            "missing_skills"
        ]
    if "tableau" in APPROVED_SKILLS:
        assert "tableau" in partial["missing_skills"]
    assert "version control" in partial["missing_keywords"]
    assert "version control" not in partial["missing_skills"]

    disjoint = analyze_keyword_gaps("banana apple", "python sql")
    assert disjoint["missing_skills"] == [
        _surface_form_for_skill(skill, "python sql")
        for skill in extract_skills("python sql")
    ]
    assert isinstance(disjoint["missing_keywords"], list)

    boilerplate = analyze_keyword_gaps("python sql", "hiring python sql")
    assert "hiring" not in boilerplate["missing_skills"]

    # Compound-term fragments must never appear alongside their phrase.
    compound = analyze_keyword_gaps(
        "python sql",
        "python sql power bi scikit learn tableau version control data analyst",
    )
    all_keywords = compound["matched_keywords"] + compound["missing_keywords"]
    for fragment in ("bi", "scikit", "learn"):
        assert fragment not in all_keywords, f"fragment {fragment!r} leaked into keywords"
    assert "version control" in all_keywords
    assert "data analyst" in all_keywords

    # Zero overlap between skills and keywords (strict isolation).
    for term in compound["matched_skills"] + compound["missing_skills"]:
        assert term not in all_keywords, f"skill {term!r} leaked into keywords"
        joined = term.replace(" ", "")
        assert joined not in {k.replace(" ", "") for k in all_keywords}

    # No cross-boundary bigrams: tokens on separate clauses never pair up.
    boundary_jd = "dashboards\npower\ninsights\nstakeholders\npandas\nnumpy"
    boundary = analyze_keyword_gaps("python sql", boundary_jd)
    bk = boundary["matched_keywords"] + boundary["missing_keywords"]
    for bad in ("dashboards power", "insights stakeholders", "pandas numpy"):
        assert bad not in bk, f"cross-boundary bigram {bad!r} was generated"

    # Lemmatization dedup: analyse/analysis collapse to a single concept.
    lemma = analyze_keyword_gaps(
        "python sql",
        "python sql analyse business data analysis analyzing stakeholders",
    )
    lk = lemma["matched_keywords"] + lemma["missing_keywords"]
    unigram_roots = [lemmatize_token(k) for k in lk if " " not in k]
    assert unigram_roots.count("analysis") <= 1, "analyse/analysis not deduplicated"


def _read_cli_text(value: str | None, file_path: Path | None, label: str) -> str | None:
    """Return supplied text or read cleaned text from a UTF-8 file."""
    if value is not None:
        return value
    if file_path is None:
        return None
    try:
        return file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Unable to read {label} text from {file_path}: {exc}") from exc


def _main(argv: list[str] | None = None) -> int:
    """Run self-tests or inspect keyword gaps for supplied cleaned text."""
    parser = argparse.ArgumentParser(description=__doc__)
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", help="Cleaned resume text")
    resume_group.add_argument(
        "--resume-file", type=Path, help="UTF-8 file containing cleaned resume text"
    )
    jd_group = parser.add_mutually_exclusive_group()
    jd_group.add_argument("--jd", help="Cleaned job-description text")
    jd_group.add_argument(
        "--jd-file", type=Path, help="UTF-8 file containing cleaned JD text"
    )
    parser.add_argument("--top-k-keywords", type=int, default=15)
    args = parser.parse_args(argv)

    _run_self_tests()
    if not any((args.resume is not None, args.resume_file, args.jd is not None, args.jd_file)):
        print("keyword_gap.py self-tests passed")
        return 0

    try:
        resume_text = _read_cli_text(args.resume, args.resume_file, "resume")
        jd_text = _read_cli_text(args.jd, args.jd_file, "job description")
        if resume_text is None or jd_text is None:
            parser.error("provide both --resume and --jd (or both file options)")
        result = analyze_keyword_gaps(
            resume_text,
            jd_text,
            top_k_keywords=args.top_k_keywords,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
