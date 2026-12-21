"""Phase 3A — Sandhaan job-search engine: skill bags, skill library, Adzuna
connector (with seeded fallback) and the Karman-o-Meter job matcher.

This module is the deterministic core behind:

  GET  /api/sandhaan/profile-skills — aggregated user skills + skillBags backfill
  GET  /api/skills/library          — master skill-pill autocomplete
  POST /api/skills/normalize        — canonical normalization of typed tags
  POST /api/sandhaan/search         — 4-stage retrieval / pruning / Karman rerank
  POST /api/sandhaan/save-jd        — one-click job-card save into savedJDs

Zero-hallucination invariant: every skill that leaves this module was EITHER
(a) found verbatim in the scanned text as a ``canonicalTags.json`` dictionary
key (word-boundary regex — the same pass-1 scan ``step7_projectIngest`` uses),
OR (b) explicitly declared by the user in an entry's own ``skillstack`` /
``skills`` / ``technologies`` array (sanitized through the shared step6
fragment-splitting + ``_capitalize_skill`` canonical pipeline, never invented).

Skill bags: ``compute_skill_bags(vault)`` returns the hidden backend map
``{ vault_id: [sorted canonical skills] }`` for every entry of the four
narrative vault sections — ``experiences``, ``projects``,
``responsibilities`` (the vault key behind the UI's "Positions of
Responsibility" / ``positionsOfResponsibility`` refine-entry section) and
``achievements`` — so the frontend User Info form contract stays byte-identical
while Sandhaan can attribute every matched skill back to its source entry.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

# The EXISTING canonical skill-tag pipeline — reused verbatim (private by
# convention, but importing them is the ONLY way to guarantee byte-identical
# casing/splitting rules with the builder, the vault sanitizer and step7).
from pipeline.step6_resumeGenerator import (
    SKILL_TEXT_MAX_LEN,
    _CANONICAL_SKILL_TAGS,
    _capitalize_skill,
    _split_skill_fragments,
)

# ---------------------------------------------------------------------------
# Canonical word-boundary skill scan (zero hallucination, deterministic)
# ---------------------------------------------------------------------------
# Prose-homograph dictionary keys are excluded from the free-text scan: "go"
# ("go above and beyond"), "next" ("next steps") and "rest" ("the rest of the
# team") would otherwise mint false skills out of ordinary English. The exact
# tech terms still match through their own keys ("golang" -> Go, "next.js" ->
# Next.js, "rest api" / "restapi" -> REST API).
_SCAN_STOP_KEYS = frozenset({"go", "next", "rest"})
# Phrase-level additions the bare dictionary keys cannot express ("REST APIs"
# in plural never matches the singular "rest api" key under word boundaries).
_PHRASE_SKILLS: Dict[str, str] = {
    "rest apis": "REST API",
    "apis": "REST API",
    "node js": "Node.js",
}

_MIN_SCAN_KEY_LEN = 2


def _build_canonical_scan() -> Tuple[Optional[re.Pattern], Dict[str, str]]:
    """Compile ONE longest-first alternation regex over the canonical dictionary.

    Returns ``(compiled_regex, lowercase_key -> canonical_value)``. Keys are
    sorted by length descending so e.g. ``node.js`` always wins over ``node``
    at the same start position. Pure ``\\w`` lookarounds keep sentence
    punctuation ("GitHub.") matching while blocking in-word hits ("git" inside
    "GitHub") — identical semantics to the step7 pass-1 scan.
    """
    keys = sorted(
        (k for k in _CANONICAL_SKILL_TAGS if len(k) >= _MIN_SCAN_KEY_LEN and k not in _SCAN_STOP_KEYS),
        key=len,
        reverse=True,
    )
    lookup = {k: _CANONICAL_SKILL_TAGS[k] for k in keys}
    for phrase, canonical in _PHRASE_SKILLS.items():
        if phrase not in lookup:
            keys.append(phrase)
            lookup[phrase] = canonical
    keys.sort(key=len, reverse=True)
    if not keys:
        return None, {}
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(k) for k in keys) + r")(?!\w)",
        re.IGNORECASE,
    )
    return pattern, lookup


_CANONICAL_SCAN_RE, _CANONICAL_SCAN_LOOKUP = _build_canonical_scan()


def extract_canonical_skills_from_text(text: Any) -> List[str]:
    """Return every canonical skill explicitly present in ``text`` (sorted).

    Deterministic word-boundary scan of the ~190-key ``canonicalTags.json``
    dictionary plus the small phrase table — NOTHING is ever inferred, so a
    job description mentioning "Docker" yields Docker and nothing else.
    """
    if not text or _CANONICAL_SCAN_RE is None:
        return []
    found: List[str] = []
    seen: set = set()
    for match in _CANONICAL_SCAN_RE.finditer(str(text)):
        canonical = _capitalize_skill(_CANONICAL_SCAN_LOOKUP[match.group(0).lower()])
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            found.append(canonical)
    return sorted(found, key=str.lower)


# ---------------------------------------------------------------------------
# Hidden per-entry skillBags (Phase 3A requirement 1)
# ---------------------------------------------------------------------------
# The four narrative vault sections scanned on EVERY PUT /api/vault. The
# vault document key for the UI's "Positions of Responsibility" section is
# ``responsibilities`` (the refine-entry API calls it positionsOfResponsibility)
# — both names resolve to the same entries here.
SKILL_BAG_SECTIONS: Tuple[str, ...] = (
    "experiences",
    "projects",
    "responsibilities",
    "achievements",
)

# Free-text fields scanned per section (title / role / organization / description).
_SECTION_TEXT_FIELDS: Dict[str, Tuple[str, ...]] = {
    "experiences": ("jobtitle", "employer", "jobdescription"),
    "projects": ("projecttitle", "projectdescription"),
    "responsibilities": ("position", "organisation", "posdescription"),
    "achievements": ("achtitle", "achdesc"),
}

# Explicit user-declared skill arrays per section (sanitized, never dictionary-gated:
# the user asserted these themselves — same trust level as technicalSkills).
_SECTION_EXPLICIT_SKILL_FIELDS: Dict[str, Tuple[str, ...]] = {
    "experiences": ("skills", "technologies"),
    "projects": ("skillstack", "skills", "technologies"),
    "responsibilities": ("skills", "technologies"),
    "achievements": ("skills", "technologies"),
}

# The display-title field per section (used for sourceVaultEntry labels).
_SECTION_TITLE_FIELDS: Dict[str, str] = {
    "experiences": "jobtitle",
    "projects": "projecttitle",
    "responsibilities": "position",
    "achievements": "achtitle",
}


def extract_entry_skill_bag(section: str, entry: Dict[str, Any]) -> List[str]:
    """Deterministically extract ONE vault entry's skill bag (sorted, deduped).

    Pass 1 scans the entry's title/role/organization/description text for
    canonical dictionary hits (explicit presence by construction). Pass 2
    folds in the entry's explicit ``skillstack`` / ``skills`` / ``technologies``
    arrays through the shared ``_split_skill_fragments`` + ``_capitalize_skill``
    canonical pipeline (user-declared — re-cased and split, never invented).
    """
    if not isinstance(entry, dict):
        return []
    text_parts = [
        str(entry.get(field) or "")
        for field in _SECTION_TEXT_FIELDS.get(section, ())
    ]
    skills = extract_canonical_skills_from_text("\n".join(text_parts))
    for field in _SECTION_EXPLICIT_SKILL_FIELDS.get(section, ()):
        raw = entry.get(field)
        items = raw if isinstance(raw, list) else ([raw] if raw else [])
        for item in items:
            for fragment in _split_skill_fragments(item):
                skills.append(_capitalize_skill(fragment))
    deduped: List[str] = []
    seen: set = set()
    for tag in skills:
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(tag)
    return sorted(deduped, key=str.lower)


def compute_skill_bags(vault: Any) -> Dict[str, List[str]]:
    """Build the hidden ``skillBags`` map ``{ vault_id: [sorted skills] }``.

    Only entries with at least one verified skill appear in the map (empty
    bags would just be clutter). Entries without a ``vault_id`` are skipped —
    sanitized vault entries always carry one by construction.
    """
    bags: Dict[str, List[str]] = {}
    if not isinstance(vault, dict):
        return bags
    for section in SKILL_BAG_SECTIONS:
        entries = vault.get(section)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vault_id = str(entry.get("vault_id") or "").strip()
            if not vault_id:
                continue
            bag = extract_entry_skill_bag(section, entry)
            if bag:
                bags[vault_id] = bag
    return bags


def compute_skill_bag_labels(vault: Any) -> Dict[str, str]:
    """``{ vault_id: display title }`` for every skill-bag-able entry."""
    labels: Dict[str, str] = {}
    if not isinstance(vault, dict):
        return labels
    for section in SKILL_BAG_SECTIONS:
        entries = vault.get(section)
        if not isinstance(entries, list):
            continue
        title_field = _SECTION_TITLE_FIELDS[section]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vault_id = str(entry.get("vault_id") or "").strip()
            if not vault_id:
                continue
            labels[vault_id] = str(entry.get(title_field) or "").strip()
    return labels


def aggregate_profile_skills(vault: Any) -> List[str]:
    """Aggregated, deduplicated, sorted list of ALL user skills.

    Combines the explicit ``technicalSkills`` categories with every
    ``skillBags`` value (when the stored document carries the map) — the
    clean read-only payload ``GET /api/sandhaan/profile-skills`` serves.
    """
    if not isinstance(vault, dict):
        vault = {}
    skills: List[str] = []
    seen: set = set()

    def add(tag: Any) -> None:
        cleaned = str(tag or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            skills.append(cleaned)

    categories = vault.get("technicalSkills")
    if isinstance(categories, list):
        for category in categories:
            if not isinstance(category, dict):
                continue
            skill_list = category.get("skillList")
            if isinstance(skill_list, list):
                for tag in skill_list:
                    add(tag)
    bags = vault.get("skillBags")
    if isinstance(bags, dict):
        for tags in bags.values():
            if isinstance(tags, list):
                for tag in tags:
                    add(tag)
    return sorted(skills, key=str.lower)


# ---------------------------------------------------------------------------
# Master skill-pill library + normalization (Phase 3A requirement 2)
# ---------------------------------------------------------------------------
# Curated additions on top of the canonicalTags.json values — domain/soft
# skills Sandhaan should suggest for non-tech and product roles. Every tag is
# normalized through _capitalize_skill so the library is casing-consistent.
_CURATED_LIBRARY_TAGS: Tuple[str, ...] = (
    "REST APIs",
    "Microservices",
    "System Design",
    "Data Structures",
    "Algorithms",
    "Machine Learning",
    "Deep Learning",
    "Data Analysis",
    "Data Visualization",
    "Product Management",
    "Product Analytics",
    "User Research",
    "Wireframing",
    "Prototyping",
    "Design Systems",
    "Digital Marketing",
    "SEO",
    "Content Writing",
    "Public Speaking",
    "Project Management",
    "Business Analysis",
    "Financial Modeling",
    "Statistical Analysis",
    "A/B Testing",
    "Technical Writing",
)


def _build_skill_library() -> List[str]:
    """Unique, canonical-cased, alphabetically sorted master skill library."""
    tags = set(_CANONICAL_SKILL_TAGS.values())
    tags.update(_CURATED_LIBRARY_TAGS)
    unique: Dict[str, str] = {}
    for tag in tags:
        canonical = _capitalize_skill(str(tag).strip())
        if canonical:
            unique.setdefault(canonical.lower(), canonical)
    return sorted(unique.values(), key=str.lower)


SKILL_LIBRARY: List[str] = _build_skill_library()


def _compact_skill_form(tag: str) -> str:
    """Dot/space/punctuation-free comparison form ('Node.js' -> 'nodejs')."""
    return re.sub(r"[^a-z0-9]", "", str(tag or "").lower())


_SKILL_LIBRARY_COMPACT: Dict[str, str] = {
    tag: _compact_skill_form(tag) for tag in SKILL_LIBRARY
}


def search_skill_library(query: Any, limit: int = 25) -> List[str]:
    """Case-insensitive prefix-first, then substring, match on the library.

    Matching runs on BOTH the canonical tag and its compacted form (all
    non-alphanumerics stripped), so typing ``nodejs`` surfaces ``Node.js``
    and ``ci cd`` surfaces ``CI/CD``. An empty query returns the top
    canonical skills sorted alphabetically.
    """
    limit = max(1, min(int(limit or 25), 100))
    q = str(query or "").strip().lower()
    if not q:
        return SKILL_LIBRARY[:limit]
    qc = _compact_skill_form(q)
    prefix: List[str] = []
    substring: List[str] = []
    for tag in SKILL_LIBRARY:
        lowered = tag.lower()
        compact = _SKILL_LIBRARY_COMPACT[tag]
        if lowered.startswith(q) or (qc and compact.startswith(qc)):
            prefix.append(tag)
        elif q in lowered or (qc and qc in compact):
            substring.append(tag)
    return (prefix + substring)[:limit]


def normalize_skill_tags(tags: Any) -> List[str]:
    """Canonical normalization for user-typed skill pills — NO hallucination.

    Runs every tag through the shared ``_split_skill_fragments`` (compound
    splitting) + ``_capitalize_skill`` (canonicalTags.json casing, first-letter
    fallback) pipeline and deduplicates case-insensitively. User-typed skills
    are the user's own claims, so dictionary validation is deliberately NOT
    applied here (identical trust level to ``technicalSkills`` /
    ``skillstack``).
    """
    normalized: List[str] = []
    seen: set = set()
    if isinstance(tags, str):
        tags = [tags]
    for tag in tags if isinstance(tags, list) else []:
        for fragment in _split_skill_fragments(tag):
            canonical = _capitalize_skill(fragment)
            key = canonical.lower()
            if key not in seen:
                seen.add(key)
                normalized.append(canonical)
    return normalized


# ---------------------------------------------------------------------------
# Stage 1 — Query expansion (role aliases + active-skill blending)
# ---------------------------------------------------------------------------
# Deterministic alias table: a blank/alias query is expanded into the canonical
# skill vocabulary Sandhaan searches with. Keys are matched case-insensitively
# as substrings of the raw query, so "React Dev", "react developer role" and
# "Senior React Dev" all expand to the React vocabulary.
ROLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "react dev": ("React", "Frontend", "JavaScript", "Redux"),
    "react developer": ("React", "Frontend", "JavaScript", "Redux"),
    "frontend": ("React", "JavaScript", "HTML", "CSS", "Tailwind CSS"),
    "front end": ("React", "JavaScript", "HTML", "CSS", "Tailwind CSS"),
    "sde": ("Software Engineer", "Developer", "Data Structures", "Algorithms"),
    "software engineer": ("Java", "Python", "Data Structures", "System Design"),
    "java developer": ("Java", "Spring Boot", "SQL", "REST APIs"),
    "python developer": ("Python", "FastAPI", "Django", "REST APIs"),
    "backend": ("FastAPI", "Python", "Node.js", "REST APIs"),
    "back end": ("FastAPI", "Python", "Node.js", "REST APIs"),
    "full stack": ("React", "Node.js", "MongoDB", "REST APIs", "Express"),
    "fullstack": ("React", "Node.js", "MongoDB", "REST APIs", "Express"),
    "data analyst": ("SQL", "Excel", "Power BI", "Python"),
    "data scientist": ("Python", "Machine Learning", "SQL", "Scikit-learn"),
    "machine learning": ("Python", "Scikit-learn", "TensorFlow", "PyTorch"),
    "ml engineer": ("Python", "PyTorch", "TensorFlow", "Machine Learning"),
    "ai engineer": ("Python", "LLM", "PyTorch", "Machine Learning"),
    "devops": ("Docker", "Kubernetes", "AWS", "CI/CD"),
    "product manager": ("Product Management", "Agile", "User Research"),
    "ui designer": ("Figma", "UI", "Wireframing", "Prototyping"),
    "ux designer": ("Figma", "UX", "User Research", "Prototyping"),
    "android": ("Android", "Kotlin", "Java"),
    "ios": ("iOS", "Swift"),
    "qa engineer": ("Jest", "Postman", "Linux", "Git"),
}


def expand_search_query(query: Any, active_skills: Any) -> List[str]:
    """Stage-1 query expansion — deterministic, never invents vocabulary.

    When ``query`` is present it is kept verbatim AND every alias it contains
    is expanded into its canonical vocabulary. When the query is BLANK the
    user's top ``activeSkills`` pills are blended in as the search terms
    (the documented Sandhaan behaviour for a skills-only search).
    """
    tokens: List[str] = []
    seen: set = set()

    def add(token: Any) -> None:
        cleaned = str(token or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)

    q = str(query or "").strip().lower()
    if q:
        add(q)
        for alias, expansions in ROLE_ALIASES.items():
            if alias in q:
                for expansion in expansions:
                    add(expansion)
    else:
        skill_list = active_skills if isinstance(active_skills, list) else []
        for skill in skill_list:
            add(skill)
            if len(tokens) >= 10:
                break
    return tokens


# ---------------------------------------------------------------------------
# Seeded fallback dataset — 31 realistic Indian tech & non-tech listings
# ---------------------------------------------------------------------------
# Used whenever the Adzuna keys are missing OR the upstream call fails /
# rate-limits, so Sandhaan ALWAYS renders a rich result set. Every listing
# carries ``source: "seeded_fallback"`` metadata, realistic INR LPA ranges,
# and a fresh ISO timestamp derived from ``postedDaysAgo`` at import time.
# Descriptions' skills are genuinely extractable by the canonical scanner
# (zero fabricated-skill risk — the descriptions ARE the source material).
#
# Raw definition tuple: (title, company, location, work_mode, job_type,
# experience_level, salary_min_lpa, salary_max_lpa, posted_days_ago, description)
_SEED_DEFS: Tuple[Tuple[Any, ...], ...] = (
    # --- Bengaluru ---------------------------------------------------------
    ("Software Engineer I (Backend)", "Razorpay", "Bengaluru, KA", "On-site", "Full-time", "entry", 6, 12, 3,
     "Design and ship payment flows in Python and Java. Build REST APIs consumed by thousands of merchants, write unit tests and debug production issues on Linux. Git and GitHub code-review culture; Docker for local development."),
    ("SDE II - Platform", "Swiggy", "Bengaluru, KA", "Hybrid", "Full-time", "mid", 18, 26, 5,
     "Own high-throughput microservices in Python and Go. Kafka event streams, Redis caching and PostgreSQL. Deploy on AWS with Docker and Kubernetes; CI/CD through Jenkins."),
    ("Frontend Engineer", "Atlassian", "Bengaluru, KA", "Hybrid", "Full-time", "mid", 16, 28, 7,
     "Build collaborative product UIs with React, TypeScript and GraphQL. Strong HTML and CSS fundamentals, browser devtools and performance profiling. Partner with designers in Figma."),
    ("Backend Engineer - Python/FastAPI", "Darwinbox", "Hyderabad, TS", "On-site", "Full-time", "mid", 14, 22, 2,
     "Build HR-tech APIs with FastAPI, MongoDB and Redis. Async Python services documented with Swagger and Postman. Docker containers deployed on AWS; MySQL for reporting workloads."),
    ("Full Stack Developer", "Freshworks", "Bengaluru, KA", "Hybrid", "Full-time", "mid", 12, 20, 10,
     "Ship features across a React frontend and Node.js/Express backend. MySQL and MongoDB persistence, REST APIs, unit and integration tests, Git workflows and Code Review."),
    ("Data Scientist", "Uber", "Bengaluru, KA", "On-site", "Full-time", "senior", 30, 50, 14,
     "Build ML models for pricing and marketplace dynamics with Python, Scikit-learn and TensorFlow. Big-data tooling with Spark and BigQuery; SQL, statistical analysis and A/B Testing."),
    ("Product Manager - Payments", "CRED", "Bengaluru, KA", "On-site", "Full-time", "senior", 40, 60, 21,
     "Own the payments product roadmap end to end. Write PRDs, run user research, join API design discussions with engineering and drive execution in an Agile environment."),
    ("Software Engineer - Full Stack", "PhonePe", "Bengaluru, KA", "Hybrid", "Full-time", "mid", 16, 28, 6,
     "Build merchant dashboard features with React and Node.js. Java and Kotlin microservices behind the scenes, MySQL, Kafka and AWS. Strong fundamentals in Data Structures and Algorithms."),
    ("ML Engineer", "Sprinklr", "Gurugram, HR (Delhi NCR)", "Hybrid", "Full-time", "mid", 15, 25, 9,
     "Train and deploy NLP and LLM models with PyTorch and TensorFlow. Python feature pipelines with Scikit-learn; model serving on Kubernetes with Docker on AWS."),
    ("DevOps Engineer", "Groww", "Bengaluru, KA", "Hybrid", "Full-time", "mid", 14, 24, 11,
     "Own CI/CD with Jenkins and GitHub. Infrastructure as code with Terraform; AWS (EC2, S3), Docker, Kubernetes, Linux and Bash, plus monitoring and alerting."),
    # --- Hyderabad ----------------------------------------------------------
    ("SDE - Full Stack", "Amazon", "Hyderabad, TS", "On-site", "Full-time", "mid", 22, 35, 4,
     "Design distributed systems in Java and Python. AWS services (EC2, S3, DynamoDB), REST APIs and CI/CD. Own services end to end with a bias for operational excellence on Linux."),
    ("Data Engineer", "Google", "Hyderabad, TS", "On-site", "Full-time", "senior", 35, 55, 12,
     "Build large-scale data pipelines with Spark, SQL and BigQuery. Python and Java for data processing; Airflow orchestration and Data Modeling in Linux environments."),
    ("Frontend Developer", "Optum", "Hyderabad, TS", "Hybrid", "Full-time", "entry", 6, 10, 6,
     "Build healthcare UI screens with React and JavaScript. HTML, CSS and modern frontend tooling; unit tests with Jest. Work closely with UX researchers and Figma design systems."),
    ("Backend Engineer - Java", "Salesforce", "Hyderabad, TS", "Hybrid", "Full-time", "mid", 18, 30, 8,
     "Build enterprise integrations with Java and Spring Boot. REST and GraphQL APIs with Kafka messaging; Azure cloud services and Docker containers; Git-based collaboration."),
    # --- Pune -----------------------------------------------------------------
    ("Java Backend Developer", "Persistent Systems", "Pune, MH", "Hybrid", "Full-time", "mid", 8, 14, 9,
     "Develop enterprise Java services with Spring Boot and Microservices. Oracle and MySQL databases, REST APIs, Docker, Jenkins CI/CD and Agile delivery."),
    ("Software Development Intern", "KPIT Technologies", "Pune, MH", "On-site", "Internship", "entry", 4, 6, 15,
     "Automotive software intern working with Python and C++ tooling on Linux. Bash scripting, Git and test automation; convert a prototype into a production-ready internal tool."),
    ("UI/UX Designer", "Thoughtworks", "Pune, MH", "Hybrid", "Full-time", "mid", 10, 16, 11,
     "Design end-to-end product experiences - user research, wireframing and high-fidelity prototypes in Figma. Design systems, usability testing and close collaboration with React developers."),
    ("Data Analyst", "Deloitte", "Pune, MH", "Hybrid", "Full-time", "entry", 7, 12, 5,
     "Analyse business data with SQL and Excel. Build dashboards in Power BI and Tableau; data cleaning with Python (NumPy, Pandas) and stakeholder reporting."),
    # --- Mumbai ---------------------------------------------------------------
    ("Full Stack Developer", "Tata Digital", "Mumbai, MH", "Hybrid", "Full-time", "mid", 12, 20, 6,
     "Build commerce features with React and Node.js. MongoDB and MySQL, REST APIs and Redis caching; Docker and AWS. Agile squads with Figma handoffs."),
    ("Product Analyst", "Dream11", "Mumbai, MH", "On-site", "Full-time", "mid", 12, 20, 13,
     "Drive product analytics for a fantasy-sports platform. SQL queries, Excel models and Power BI dashboards; Python for analysis; partner with PMs on A/B Testing readouts."),
    ("Senior Product Designer", "Zepto", "Mumbai, MH", "Hybrid", "Full-time", "senior", 22, 34, 10,
     "Own quick-commerce user flows - user research, wireframes and polished prototypes in Figma. Design QA with developers, motion specs and usability testing; UI craft matters here."),
    ("Software Engineer - Backend (Intern)", "CleverTap", "Mumbai, MH", "Remote", "Internship", "entry", 4, 6, 8,
     "Backend internship with Python, Flask and MySQL. Write scheduled jobs and REST APIs; learn production debugging with Linux and Git; mentorship from senior engineers."),
    # --- Delhi NCR --------------------------------------------------------------
    ("SDE II - Frontend", "Paytm", "Noida, UP (Delhi NCR)", "Hybrid", "Full-time", "mid", 20, 32, 7,
     "Build consumer fintech UIs with React and JavaScript. Performance budgets, accessibility and HTML/CSS mastery; component libraries, Jest tests and Git workflows."),
    ("Frontend Engineer", "Info Edge", "Noida, UP (Delhi NCR)", "On-site", "Full-time", "mid", 10, 18, 12,
     "Ship recruiter and job-seeker experiences with React and modern JavaScript. HTML, CSS and responsive design; A/B tests, Google Analytics insights and cross-browser QA."),
    ("Backend Engineer - Node.js", "Delhivery", "Gurugram, HR (Delhi NCR)", "Hybrid", "Full-time", "mid", 14, 24, 5,
     "Build logistics APIs with Node.js and Express. MongoDB, Redis and RabbitMQ, REST APIs, Docker, AWS and CI/CD pipelines; strong MySQL fundamentals too."),
    ("Talent Acquisition Partner", "Accenture", "Delhi, DL (Delhi NCR)", "On-site", "Full-time", "entry", 5, 8, 4,
     "Own end-to-end tech hiring for the consulting practice. Screening, sourcing, stakeholder calibration and offer management; excellent communication, ownership and Excel reporting."),
    ("Financial Analyst", "KPMG", "Delhi, DL (Delhi NCR)", "Hybrid", "Full-time", "mid", 9, 15, 16,
     "Support statutory and internal audits with Excel modeling and SQL reporting. Power BI dashboards for clients; strong documentation and communication skills."),
    # --- Remote -------------------------------------------------------------------
    ("Full Stack Developer", "Hasura", "Remote", "Remote", "Full-time", "mid", 15, 25, 3,
     "Remote-first company building GraphQL and PostgreSQL developer tools. React frontend, Node.js and Python backend work, Docker, Kubernetes and open-source collaboration on GitHub."),
    ("Frontend Engineer (Remote)", "BrowserStack", "Remote", "Remote", "Full-time", "senior", 25, 40, 9,
     "Own customer-facing web app surfaces with React and TypeScript. Design systems, accessibility and performance; async, written-first culture across timezones."),
    ("Content Writing Intern", "Unacademy", "Remote", "Remote", "Internship", "entry", 3, 5, 6,
     "Ed-tech content intern - write and edit JEE/NEET study material. Research, fact-checking, SEO basics and clear communication; Microsoft Word and Google Workspace."),
    ("Data Analyst Intern", "PhysicsWallah", "Remote", "Remote", "Internship", "entry", 3, 6, 10,
     "Analytics intern using SQL, Excel and Python (NumPy, Pandas) for learning-platform metrics; build simple Power BI dashboards; curious, detail-oriented and communicative."),
)


def _seed_salary_display(min_lpa: Any, max_lpa: Any) -> str:
    """Realistic INR display string, e.g. '₹6L - ₹12L'."""
    return f"₹{int(min_lpa)}L - ₹{int(max_lpa)}L"


def _build_seed_jobs() -> List[Dict[str, Any]]:
    """Materialize the raw seed definitions into normalized job dicts."""
    now = datetime.now(timezone.utc)
    jobs: List[Dict[str, Any]] = []
    for index, definition in enumerate(_SEED_DEFS):
        (title, company, location, work_mode, job_type, level,
         min_lpa, max_lpa, days_ago, description) = definition
        posted_at = now - timedelta(days=days_ago)
        jobs.append(
            {
                "id": f"seed-{index + 1:03d}",
                "title": title,
                "company": company,
                "location": location,
                "workMode": work_mode,
                "jobType": job_type,
                "experienceLevel": level,
                "salaryMinLpa": float(min_lpa),
                "salaryMaxLpa": float(max_lpa),
                "salaryDisplay": _seed_salary_display(min_lpa, max_lpa),
                "description": description,
                "postedDaysAgo": int(days_ago),
                "postedAt": posted_at.isoformat(),
                "source": "seeded_fallback",
            }
        )
    return jobs


SEED_JOBS: List[Dict[str, Any]] = _build_seed_jobs()


# ---------------------------------------------------------------------------
# Adzuna connector (Phase 3A requirement 3) — optional, graceful fallback
# ---------------------------------------------------------------------------
# ``vyapardock_env`` currently ships ``httpx2`` (the API-identical fork FastAPI's
# TestClient uses); the ``httpx`` package is preferred when present so the
# module also works in a stock environment. When NEITHER is importable the
# connector simply reports "unconfigured" and the seeded fallback serves every
# request — Sandhaan never hard-depends on the upstream provider.
try:  # pragma: no cover - environment-dependent import shim
    import httpx as _httpx
except ModuleNotFoundError:  # pragma: no cover
    try:
        import httpx2 as _httpx  # type: ignore[no-redef]
    except ModuleNotFoundError:
        _httpx = None

ADZUNA_SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
ADZUNA_RESULTS_PER_PAGE = 30
ADZUNA_TIMEOUT_SECONDS = 8.0


def adzuna_credentials() -> Tuple[str, str, str]:
    """Return ``(app_id, app_key, country)`` read from the environment."""
    app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()
    country = ((os.getenv("ADZUNA_COUNTRY") or "in").strip().lower() or "in")
    return app_id, app_key, country


def adzuna_configured() -> bool:
    """True when BOTH Adzuna keys are present (country defaults to 'in')."""
    app_id, app_key, _ = adzuna_credentials()
    return bool(app_id and app_key)


def _adzuna_lpa(value: Any) -> Optional[float]:
    """Coerce an Adzuna annual-salary figure into LPA (None when absent)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return round(number / 100000.0, 2)


def _adzuna_posted_days(raw: Dict[str, Any]) -> int:
    """Days-since-posting for an Adzuna result (0 when unparseable)."""
    created = str(raw.get("created") or raw.get("created_iso") or "")[:10]
    if not created:
        return 0
    try:
        posted = datetime.strptime(created, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return 0
    return max(0, (datetime.now(timezone.utc) - posted).days)


def _normalize_adzuna_job(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map ONE Adzuna result onto the normalized Sandhaan job-card shape."""
    company_block = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    company = str(company_block.get("display_name") or raw.get("company") or "").strip()
    location_block = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    location = str(location_block.get("display_name") or "").strip()
    if not location and isinstance(location_block.get("area"), list) and location_block["area"]:
        location = str(location_block["area"][0] or "").strip()
    salary_min = _adzuna_lpa(raw.get("salary_min"))
    salary_max = _adzuna_lpa(raw.get("salary_max"))
    if raw.get("contract_time") == "full_time" or raw.get("full_time"):
        job_type = "Full-time"
    elif raw.get("contract_time") == "part_time" or raw.get("part_time"):
        job_type = "Part-time"
    elif raw.get("contract_time") == "contract" or raw.get("contract"):
        job_type = "Contract"
    else:
        job_type = "Full-time" if raw.get("permanent") else ""
    days_ago = _adzuna_posted_days(raw)
    return {
        "id": str(raw.get("id") or ""),
        "title": str(raw.get("title") or "").strip(),
        "company": company,
        "location": location,
        "workMode": "On-site" if not location.lower().startswith("remote") else "Remote",
        "jobType": job_type,
        "experienceLevel": "",
        "salaryMinLpa": salary_min if salary_min is not None else 0.0,
        "salaryMaxLpa": salary_max if salary_max is not None else 0.0,
        "salaryDisplay": (
            f"₹{salary_min:g}L - ₹{salary_max:g}L"
            if salary_min is not None and salary_max is not None
            else ""
        ),
        "description": str(raw.get("description") or "").strip(),
        "postedDaysAgo": days_ago,
        "postedAt": str(raw.get("created") or raw.get("created_iso") or ""),
        "applyUrl": str(raw.get("redirectUrl") or "").strip(),
        "source": "adzuna",
    }


async def _adzuna_search_page(
    app_id: str, app_key: str, country: str, page: int, params: Dict[str, Any]
) -> Optional[List[Dict[str, Any]]]:
    """Fetch ONE Adzuna search page — ``None`` on ANY failure (test seam).

    The single network seam of the connector: the Step-18 tests patch this
    instead of the network. Mapped parameters per the Adzuna API contract:
    ``what``, ``what_or``, ``where``, ``salary_min``, ``max_days_old``,
    ``full_time``, ``permanent`` and ``results_per_page=30``.
    """
    if _httpx is None:
        return None
    query: Dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": ADZUNA_RESULTS_PER_PAGE,
        "content-type": "application/json",
    }
    for key in ("what", "what_or", "where", "salary_min", "max_days_old",
                "full_time", "permanent"):
        value = params.get(key)
        if value not in (None, ""):
            query[key] = value
    url = ADZUNA_SEARCH_URL.format(country=country, page=max(1, int(page or 1)))
    try:
        async with _httpx.AsyncClient(timeout=ADZUNA_TIMEOUT_SECONDS) as client:
            response = await client.get(url, params=query)
            if response.status_code != 200:
                return None
            data = response.json()
    except Exception:
        return None
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return None
    return [_normalize_adzuna_job(item) for item in results if isinstance(item, dict)]


# ---------------------------------------------------------------------------
# Jooble connector (Phase 3B) — PRIMARY live provider
# ---------------------------------------------------------------------------
# ``POST https://jooble.org/api/{JOOBLE_API_KEY}`` with a JSON body
# ({"keywords", "location", "resultsPerPage", "page"}). Jooble's free tier
# allows ~100 requests/day, so the engine NEVER polls or pre-warms: the
# module-level ``job_search_cache`` (below) is an ON-DEMAND LAZY TTL cache
# keyed by normalized (query, location); a Jooble HTTP call fires ONLY on
# cache miss or once ``expiresAt`` (``SANDHAAN_CACHE_TTL_SECONDS``, default
# 1800s, clamped 900-3600s) has passed. Every skill-pill toggle, 80%+ match
# toggle, salary/experience/date/work-mode filter and sort option is applied
# IN-MEMORY against the cached batch — zero extra upstream calls.

JOOBLE_API_URL = "https://jooble.org/api/{api_key}"
JOOBLE_RESULTS_PER_PAGE = 20
JOOBLE_TIMEOUT_SECONDS = 8.0


def jooble_api_key() -> str:
    """Return the configured ``JOOBLE_API_KEY`` ('' when unconfigured)."""
    return (os.getenv("JOOBLE_API_KEY") or "").strip()


def jooble_configured() -> bool:
    """True when the Jooble key is present."""
    return bool(jooble_api_key())


def _jooble_salary_fields(salary: Any) -> Tuple[float, float, str]:
    """Best-effort INR annual -> LPA parsing for Jooble's free-text salary.

    Returns ``(min_lpa, max_lpa, display)``. Only two+ numeric tokens whose
    first is >= 50,000 are treated as annual currency ("₹5,00,000 -
    ₹8,00,000", "500000 - 800000 per year"); anything else keeps the raw
    string as the display and 0.0 LPA bounds (the salary filter then simply
    never prunes the listing — zero fabrication).
    """
    raw = str(salary or "").strip()
    numbers = [float(token.replace(",", "")) for token in re.findall(r"\d[\d,]*", raw)]
    if len(numbers) >= 2 and numbers[0] >= 50000:
        low = round(numbers[0] / 100000.0, 1)
        high = round(numbers[1] / 100000.0, 1)
        return low, high, f"₹{low:g}L - ₹{high:g}L"
    return 0.0, 0.0, raw[:120]


def _normalize_jooble_job(raw: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Map ONE Jooble result onto the normalized Sandhaan job-card shape.

    Jooble exposes no posting age or work-mode flag, so ``postedDaysAgo``
    stays 0 and the work mode is inferred from an explicit "remote" mention
    (title/location); the experience level is inferred ONLY from unambiguous
    title tokens ("intern"/"fresher" -> entry, seniority words -> senior).
    """
    title = str(raw.get("title") or "").strip()
    location = str(raw.get("location") or "").strip()
    description = str(raw.get("snippet") or raw.get("description") or "").strip()
    salary_min, salary_max, salary_display = _jooble_salary_fields(raw.get("salary"))
    job_type_raw = str(raw.get("type") or "").strip().lower()
    if "intern" in job_type_raw:
        job_type = "Internship"
    elif "contract" in job_type_raw or "temporary" in job_type_raw:
        job_type = "Contract"
    elif "part" in job_type_raw:
        job_type = "Part-time"
    else:
        job_type = "Full-time"
    work_mode = "Remote" if "remote" in f"{title} {location}".lower() else "On-site"
    title_lower = title.lower()
    if "intern" in title_lower or "fresher" in title_lower:
        experience = "entry"
    elif any(word in title_lower for word in (
        "senior", "sr.", "lead", "principal", "staff", "architect", "director", "head",
    )):
        experience = "senior"
    elif any(word in title_lower for word in ("junior", "jr.", "associate")):
        experience = "entry"
    else:
        experience = ""
    return {
        "id": f"jooble-{index + 1:03d}",
        "title": title,
        "company": str(raw.get("company") or "").strip(),
        "location": location,
        "workMode": work_mode,
        "jobType": job_type,
        "experienceLevel": experience,
        "salaryMinLpa": salary_min,
        "salaryMaxLpa": salary_max,
        "salaryDisplay": salary_display,
        "description": description,
        "postedDaysAgo": 0,
        "postedAt": "",
        "applyUrl": str(raw.get("jobUrl") or raw.get("link") or "").strip(),
        "source": "jooble",
    }


async def _jooble_search(
    api_key: str, keywords: str, location: str, page: int = 1
) -> Optional[List[Dict[str, Any]]]:
    """Fetch ONE Jooble page — ``None`` on ANY failure (single network seam).

    The Step-19 tests patch this seam instead of the network. Returns the
    RAW ``jobs`` list (un-normalized) or None for a missing key / network
    error / non-200 / rate limit / unparseable body.
    """
    if _httpx is None or not api_key:
        return None
    url = JOOBLE_API_URL.format(api_key=api_key)
    payload = {
        "keywords": keywords,
        "location": location,
        "resultsPerPage": JOOBLE_RESULTS_PER_PAGE,
        "page": max(1, int(page or 1)),
    }
    try:
        async with _httpx.AsyncClient(timeout=JOOBLE_TIMEOUT_SECONDS) as client:
            response = await client.post(url, json=payload)
            if response.status_code != 200:
                return None
            data = response.json()
    except Exception:
        return None
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, list):
        return None
    return [item for item in jobs if isinstance(item, dict)]


async def _fetch_jooble_batch(
    keywords: str, location: str, page: int = 1
) -> Optional[List[Dict[str, Any]]]:
    """Normalized Jooble batch for (keywords, location) — None on failure."""
    api_key = jooble_api_key()
    if not api_key:
        return None
    raw_jobs = await _jooble_search(api_key, keywords, location, page)
    if raw_jobs is None:
        return None
    return [_normalize_jooble_job(item, index) for index, item in enumerate(raw_jobs)]


# ---------------------------------------------------------------------------
# On-demand LAZY TTL cache (Phase 3B) — the ONLY fetch path of the pipeline
# ---------------------------------------------------------------------------
# ``job_search_cache`` maps the normalized (query, location) key to
# ``{ jobs, provider, fetchedAt, expiresAt }``. There is NO background cron,
# warm-up or polling: ``_get_job_batch`` fetches from the provider chain ONLY
# on a cache miss or once ``expiresAt`` (SANDHAAN_CACHE_TTL_SECONDS, default
# 1800s, clamped to 900-3600s by ``sandhaan_cache_ttl_seconds``) has passed.
# Skill-pill toggles, the 80%+ match toggle, salary/experience/date/work-mode
# filters, sorting and pagination all run downstream IN-MEMORY against the
# cached batch — they can never trigger a new Jooble HTTP call.
SANDHAAN_CACHE_TTL_DEFAULT = 1800
SANDHAAN_CACHE_TTL_MIN = 900
SANDHAAN_CACHE_TTL_MAX = 3600

job_search_cache: Dict[str, Dict[str, Any]] = {}


def sandhaan_cache_ttl_seconds() -> int:
    """Read ``SANDHAAN_CACHE_TTL_SECONDS`` at CALL TIME, clamped to 900-3600.

    Unset / malformed values fall back to the 1800s (30 min) default; the
    clamp keeps every deployment inside Jooble's daily request budget.
    """
    raw = (os.getenv("SANDHAAN_CACHE_TTL_SECONDS") or "").strip()
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return SANDHAAN_CACHE_TTL_DEFAULT
    return max(SANDHAAN_CACHE_TTL_MIN, min(value, SANDHAAN_CACHE_TTL_MAX))


def _search_cache_key(query: Any, location: Any) -> str:
    """Normalized (query, location) cache key — case/whitespace-insensitive."""

    def norm(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip().lower())

    return f"{norm(query)}|{norm(location)}"


def clear_job_search_cache() -> None:
    """Drop every cached batch (test seam / manual invalidation)."""
    job_search_cache.clear()


async def _get_job_batch(query: Any, location: Any) -> Tuple[List[Dict[str, Any]], str, bool]:
    """Lazy-TTL cache over the provider batch — returns ``(jobs, provider, cached)``.

    A provider HTTP call (Jooble → Adzuna) fires ONLY on cache miss or once
    the entry's ``expiresAt`` has passed. The cached batch is returned as a
    shallow copy so callers can never mutate the cache entry.
    """
    key = _search_cache_key(query, location)
    now = datetime.now(timezone.utc)
    entry = job_search_cache.get(key)
    if isinstance(entry, dict) and now < entry.get("expiresAt", now):
        return (
            list(entry.get("jobs") or []),
            str(entry.get("provider") or "seeded_fallback"),
            True,
        )
    jobs, provider = await fetch_job_listings(
        what=str(query or "").strip(),
        where=str(location or "").strip(),
        page=1,
    )
    job_search_cache[key] = {
        "jobs": jobs,
        "provider": provider,
        "fetchedAt": now,
        "expiresAt": now + timedelta(seconds=sandhaan_cache_ttl_seconds()),
    }
    return jobs, provider, False


async def fetch_job_listings(
    what: str = "", what_or: str = "", where: str = "",
    salary_min: Optional[int] = None, max_days_old: Optional[int] = None,
    full_time: bool = False, permanent: bool = False, page: int = 1,
) -> Tuple[List[Dict[str, Any]], str]:
    """RAW provider seam (UNCACHED): Jooble → Adzuna → seeded fallback.

    Returns ``(jobs, provider)`` where provider is ``"jooble"``, ``"adzuna"``
    or ``"seeded_fallback"``. Any missing key, network error, non-200, rate
    limit or unparseable body degrades SEAMLESSLY to the next provider and
    ultimately the seeded dataset. The search pipeline never calls this
    directly — it goes through the lazy-TTL ``_get_job_batch`` cache.
    """
    keywords = str(what or "").strip() or (
        str(what_or or "").strip().split(" ")[0] if str(what_or or "").strip() else ""
    )
    if keywords or str(where or "").strip():
        jooble_jobs = await _fetch_jooble_batch(
            keywords, str(where or "").strip(), page
        )
        if jooble_jobs:
            return jooble_jobs, "jooble"
    app_id, app_key, country = adzuna_credentials()
    if app_id and app_key:
        params = {
            "what": what,
            "what_or": what_or,
            "where": where,
            "salary_min": salary_min,
            "max_days_old": max_days_old,
            "full_time": "1" if full_time else None,
            "permanent": "1" if permanent else None,
        }
        adzuna_jobs = await _adzuna_search_page(app_id, app_key, country, page, params)
        if adzuna_jobs:
            return adzuna_jobs, "adzuna"
    return [dict(job) for job in SEED_JOBS], "seeded_fallback"


# ---------------------------------------------------------------------------
# Stage 2 — Spam & duplicate pruning
# ---------------------------------------------------------------------------
# Low-signal / scam markers scanned (case-insensitively) across a listing's
# title + company + description. A listing with a missing company name, a
# spam marker, or an expired posting age is dropped BEFORE any scoring.
_SPAM_KEYWORDS: Tuple[str, ...] = (
    "whatsapp",
    "telegram",
    "earn money online",
    "earn money from home",
    "work from home typing",
    "typing job",
    "get paid to",
    "urgent hiring",
    "immediate joining bonus",
    "no interview",
    "financial freedom",
    "multi level marketing",
    "mlm",
    "crypto trading signals",
    "work from home only",
)
_JOB_EXPIRY_DAYS = 90


def _job_posted_days(job: Dict[str, Any]) -> int:
    try:
        return max(0, int(job.get("postedDaysAgo") or 0))
    except (TypeError, ValueError):
        return 0


def is_spam_job(job: Dict[str, Any]) -> bool:
    """True for missing-company, spam-marker or expired listings."""
    if not isinstance(job, dict):
        return True
    if not str(job.get("company") or "").strip():
        return True
    if not str(job.get("title") or "").strip():
        return True
    if _job_posted_days(job) > _JOB_EXPIRY_DAYS:
        return True
    blob = f"{job.get('title') or ''} {job.get('company') or ''} {job.get('description') or ''}".lower()
    return any(marker in blob for marker in _SPAM_KEYWORDS)


def prune_job_listings(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop spam/expired listings + dedupe identical normalized (company, title).

    First-seen wins for duplicates (the provider order is already relevance-
    sorted). Deterministic and order-preserving.
    """
    pruned: List[Dict[str, Any]] = []
    seen: set = set()
    for job in jobs or []:
        if is_spam_job(job):
            continue
        key = (
            str(job.get("company") or "").strip().lower(),
            str(job.get("title") or "").strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        pruned.append(job)
    return pruned


# ---------------------------------------------------------------------------
# Stage 3 — Karman-o-Meter skill-match scoring
# ---------------------------------------------------------------------------
# Alignment with the existing Karman scoring model: the JD's required skills
# are the canonical dictionary hits in its title + description (never model-
# guessed), and matchScore is the coverage percentage the user's activeSkills
# already satisfy — the same "matched / total JD skills" ratio the /analyse
# endpoint reports as ``matched_skill_count / jd_skill_count``.
_MATCH_SKILL_SYNONYMS: Dict[str, str] = {
    "rest apis": "rest api",
    "apis": "rest api",
    "node": "node.js",
    "react.js": "react",
    "reactjs": "react",
}


def _skill_match_key(skill: Any) -> str:
    """Canonical comparison key for a skill pill / JD skill."""
    key = str(skill or "").strip().lower()
    return _MATCH_SKILL_SYNONYMS.get(key, key)


def extract_job_required_skills(job: Dict[str, Any]) -> List[str]:
    """Canonical skills explicitly mentioned in a job's title + description."""
    text = f"{job.get('title') or ''}\n{job.get('description') or ''}"
    return extract_canonical_skills_from_text(text)


def score_job_match(
    job: Dict[str, Any],
    active_skills: Any,
    skill_bags: Optional[Dict[str, List[str]]] = None,
    bag_labels: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Karman-o-Meter skill-match scoring for ONE job card.

    Returns ``{ matchScore, matchedSkills, missingSkills,
    sourceVaultEntries, sourceVaultEntryLabels }``:

    - ``matchScore`` — 0-100 integer coverage of the JD's extracted skills by
      the user's ``activeSkills`` (0 when the JD names no extractable skill).
    - ``matchedSkills`` — the user's own pill strings that match the JD.
    - ``missingSkills`` — canonical JD skills absent from ``activeSkills``
      (the "Add these skills to boost your match" list).
    - ``sourceVaultEntries`` / ``sourceVaultEntryLabels`` — the ``skillBags``
      entry ids (+ titles) that contributed to ``matchedSkills``, so the
      frontend can hand the context straight to /quick_craft.
    """
    required = extract_job_required_skills(job)
    active_map: Dict[str, str] = {}
    for skill in active_skills if isinstance(active_skills, list) else []:
        cleaned = str(skill or "").strip()
        if cleaned:
            active_map.setdefault(_skill_match_key(cleaned), cleaned)
    matched: List[str] = []
    matched_keys: set = set()
    missing: List[str] = []
    for skill in required:
        key = _skill_match_key(skill)
        if key in active_map:
            matched.append(active_map[key])
            matched_keys.add(key)
        else:
            missing.append(skill)
    match_score = (
        int(round(100.0 * len(matched) / len(required))) if required else 0
    )
    match_score = max(0, min(100, match_score))
    source_ids: List[str] = []
    if skill_bags and matched_keys:
        for vault_id, tags in skill_bags.items():
            if not isinstance(tags, list):
                continue
            if any(_skill_match_key(tag) in matched_keys for tag in tags):
                source_ids.append(str(vault_id))
    labels = bag_labels if isinstance(bag_labels, dict) else {}
    return {
        "matchScore": match_score,
        "matchedSkills": sorted(set(matched), key=str.lower),
        "missingSkills": sorted(set(missing), key=str.lower),
        "sourceVaultEntries": source_ids,
        "sourceVaultEntryLabels": [
            labels.get(vault_id, "") or vault_id for vault_id in source_ids
        ],
    }


# ---------------------------------------------------------------------------
# Stage 4 — Filtering, sorting, pagination + the search orchestrator
# ---------------------------------------------------------------------------


def apply_job_filters(jobs: List[Dict[str, Any]], request: Any) -> List[Dict[str, Any]]:
    """Apply experienceLevel / salaryMinLpa / datePostedDays / workMode /
    jobType / location / minMatchScore filters (all optional, all AND-ed)."""
    filtered: List[Dict[str, Any]] = []
    location = str(getattr(request, "location", "") or "").strip().lower()
    for job in jobs:
        level = str(getattr(request, "experienceLevel", None) or "").strip().lower()
        if level and str(job.get("experienceLevel") or "").strip().lower() != level:
            continue
        salary_min = getattr(request, "salaryMinLpa", None)
        if salary_min is not None and float(job.get("salaryMaxLpa") or 0) < float(salary_min):
            continue
        days = getattr(request, "datePostedDays", None)
        if days is not None and _job_posted_days(job) > int(days):
            continue
        work_mode = str(getattr(request, "workMode", None) or "").strip().lower()
        if work_mode and str(job.get("workMode") or "").strip().lower() != work_mode:
            continue
        job_type = str(getattr(request, "jobType", None) or "").strip().lower()
        if job_type and str(job.get("jobType") or "").strip().lower() != job_type:
            continue
        if location:
            job_location = str(job.get("location") or "").strip().lower()
            job_mode = str(job.get("workMode") or "").strip().lower()
            if location == "remote":
                if job_mode != "remote" and "remote" not in job_location:
                    continue
            elif location not in job_location and job_mode != location:
                continue
        min_match = int(getattr(request, "minMatchScore", 0) or 0)
        if min_match and int(job.get("matchScore") or 0) < min_match:
            continue
        filtered.append(job)
    return filtered


def sort_jobs(jobs: List[Dict[str, Any]], sort_by: Any) -> List[Dict[str, Any]]:
    """Sort by 'best_match' (default) | 'recent' | 'salary_high'."""
    mode = str(sort_by or "best_match").strip().lower()
    if mode == "recent":
        return sorted(
            jobs,
            key=lambda job: (_job_posted_days(job), -int(job.get("matchScore") or 0)),
        )
    if mode == "salary_high":
        return sorted(
            jobs,
            key=lambda job: (
                -float(job.get("salaryMaxLpa") or 0),
                -int(job.get("matchScore") or 0),
            ),
        )
    return sorted(
        jobs,
        key=lambda job: (
            -int(job.get("matchScore") or 0),
            _job_posted_days(job),
        ),
    )


def _job_relevance_blob(job: Dict[str, Any]) -> str:
    return " ".join(
        str(job.get(field) or "")
        for field in ("title", "company", "location", "description")
    ).lower()


async def run_sandhaan_search(request: Any, vault: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The full 4-stage Sandhaan retrieval pipeline (async).

    1. Query expansion (role aliases + active-skill blending) feeds the
       provider call (Adzuna when configured, seeded fallback otherwise).
    2. Spam & duplicate pruning runs BEFORE any scoring.
    3. Karman-o-Meter match scoring attributes matched skills back to the
       user's ``skillBags`` entries (``sourceVaultEntries``) when a vault is
       available (authenticated session or body-provided vault).
    4. Filters, sorting and pagination produce the final page.

    ``request`` is a ``SandhaanSearchRequest``; ``vault`` is the resolved
    Master Vault document (or None for guests). Returns the plain-dict
    ``{ jobs, total, page, pageSize, provider, cached }`` payload —
    ``cached`` is True when the job batch was served from the lazy-TTL
    ``job_search_cache`` instead of hitting Jooble/Adzuna.
    """
    tokens = expand_search_query(getattr(request, "query", ""), getattr(request, "activeSkills", []))
    location = str(getattr(request, "location", "") or "").strip()
    # Phase 3B — the ONLY provider path: the on-demand lazy TTL cache keyed by
    # normalized (query, location). A Jooble/Adzuna HTTP call fires ONLY on
    # cache miss or expiry; every skill-pill toggle, 80%+ match toggle,
    # salary/experience/date/work-mode filter, sort and page below is applied
    # IN-MEMORY against the cached batch — zero extra upstream calls.
    raw_jobs, provider, cached = await _get_job_batch(
        str(getattr(request, "query", "") or ""), location
    )
    jobs = prune_job_listings(raw_jobs)

    vault = vault if isinstance(vault, dict) else {}
    stored_bags = vault.get("skillBags")
    skill_bags = (
        stored_bags if isinstance(stored_bags, dict) else compute_skill_bags(vault)
    )
    bag_labels = compute_skill_bag_labels(vault) if vault else {}

    # Relevance: when expansion tokens exist, a listing must mention at least
    # one of them (title/company/location/description) — a blank query with no
    # active skills keeps everything.
    if tokens:
        jobs = [job for job in jobs if any(token.lower() in _job_relevance_blob(job) for token in tokens)]

    scored: List[Dict[str, Any]] = []
    active_skills = getattr(request, "activeSkills", []) or []
    for job in jobs:
        scored.append({**job, **score_job_match(job, active_skills, skill_bags, bag_labels)})

    scored = apply_job_filters(scored, request)
    scored = sort_jobs(scored, getattr(request, "sortBy", "best_match"))

    page = max(1, int(getattr(request, "page", 1) or 1))
    page_size = max(1, min(int(getattr(request, "pageSize", 15) or 15), 50))
    start = (page - 1) * page_size
    return {
        "jobs": scored[start : start + page_size],
        "total": len(scored),
        "page": page,
        "pageSize": page_size,
        "provider": provider,
        "cached": cached,
    }