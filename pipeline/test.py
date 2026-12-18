import json
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

# Ensure VyaparDock_Backend/ (parent of pipeline/) is on sys.path so `import main` works
PIPELINE_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = PIPELINE_DIR.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient
from main import app
from pydantic import ValidationError
from step1_pdfExtractor import extract_text_from_pdf
from step2_textCleaner import clean_text
from step3_scorer import compute_score, scale_score
from step4_keywordGap import analyze_keyword_gaps
from step5_schemas import (
    AnalyseResponse,
    DiagnosticScores,
    DiagnosticSummary,
    ErrorResponse,
    HealthResponse,
    ResumeDraftRequest,
    ResumeDraftResponse,
    SuggestedSkillGroup,
)
import step6_resumeGenerator as step6
from step6_resumeGenerator import (
    TOP_LEVEL_KEYS,
    VERIFY_TAG,
    sanitize_resume_draft,
)

sys.stdout.reconfigure(encoding="utf-8")

CV_PATH1 = "pipeline/testcv/Resume Anshuman updated.pdf"
CV_PATH2 = "pipeline/testcv/23CHB0A03-CV.pdf"
CV_PATH3 = "pipeline/testcv/my_resume (1).pdf"
# The file that i had made using my website does not have any recognisable text.

JD_TEXT = """
We are hiring a Data Analyst Intern. You will analyse business data using Python and SQL,
build interactive dashboards in Power BI, and present insights to stakeholders.

Requirements:
- Strong skills in Python (Pandas, NumPy, Matplotlib) and SQL (PostgreSQL or MySQL)
- Experience with Power BI or Tableau for dashboards
- Familiarity with scikit-learn and basic machine learning
- Excel for data cleaning and reporting
- Good communication and analytical thinking
- Git and GitHub for version control
"""


## Step 1: Extract the text from the PDF
with open(CV_PATH1, "rb") as f:
    file_bytes1 = f.read()

resume_text = extract_text_from_pdf(file_bytes1)
assert isinstance(resume_text, str) and resume_text.strip(), "Step 1 failed: no text extracted"

print("===== STEP 1: EXTRACTED TEXT =====")
print(f"chars: {len(resume_text)}")
print(resume_text)

# with open(CV_PATH2, "rb") as f:
#     file_bytes2 = f.read()

# resume_text = extract_text_from_pdf(file_bytes2)
# assert isinstance(resume_text, str) and resume_text.strip(), "Step 1 failed: no text extracted"

# print("===== STEP 1: EXTRACTED TEXT =====")
# print(f"chars: {len(resume_text)}")
# print(resume_text)

## Step 2: Clean the resume text and the job description with the same function
cleaned_resume = clean_text(resume_text)
cleaned_jd = clean_text(JD_TEXT)

assert isinstance(cleaned_resume, str) and cleaned_resume.strip(), "Step 2 failed: cleaned resume is empty"
assert isinstance(cleaned_jd, str) and cleaned_jd.strip(), "Step 2 failed: cleaned JD is empty"

print("\n===== STEP 2: CLEANED TEXT =====")
print(f"resume tokens: {len(cleaned_resume.split())}")
print(cleaned_resume)
print(f"\nJD tokens: {len(cleaned_jd.split())}")
print(cleaned_jd)

# import re

# for label, source, cleaned in [("resume", resume_text, cleaned_resume), ("JD", JD_TEXT, cleaned_jd)]:
#     baseline = set(re.findall(r"[a-z0-9]+", source.lower()))
#     unknown = sorted(t for t in set(cleaned.split()) if t not in baseline)
#     print(f"{label}: tokens not found as whole words in the raw text -> {unknown}")

## Step 3: Score the cleaned resume against the cleaned job description
score = compute_score(cleaned_resume, cleaned_jd)

assert isinstance(score, (int, float)), "Step 3 failed: score is not a number"
assert 0 <= score <= 10, "Step 3 failed: score is outside 0-10"

print("\n===== STEP 3: SCORE =====")
print(f"score (0-10): {score}")

## Step 4: Identify matched skills, missing skills, and missing keywords
gap_report = analyze_keyword_gaps(cleaned_resume, cleaned_jd)

assert isinstance(gap_report, dict), "Step 4 failed: output is not a dict"
for key in ("matched_skills", "missing_skills", "matched_keywords", "missing_keywords"):
    assert key in gap_report and isinstance(gap_report[key], list), f"Step 4 failed: invalid '{key}'"

print("\n===== STEP 4: KEYWORD & SKILL GAP =====")
print(f"matched_skills ({len(gap_report['matched_skills'])}): {gap_report['matched_skills']}")
print(f"missing_skills ({len(gap_report['missing_skills'])}): {gap_report['missing_skills']}")
print(f"missing_keywords ({len(gap_report['missing_keywords'])}): {gap_report['missing_keywords']}")


## Step 5: Validate Pydantic schemas against pipeline outputs
def test_step5_schemas(
    primary_score: float,
    secondary_score: float,
    gaps: dict[str, list[str]],
    raw_resume: str,
    raw_jd: str,
) -> None:
    matched = gaps["matched_skills"]
    missing = gaps["missing_skills"]

    response = AnalyseResponse(
        score=primary_score,
        secondary_score=secondary_score,
        scoring_method="cosine",
        matched_skills=matched,
        missing_skills=missing,
        matched_keywords=gaps.get("matched_keywords", []),
        missing_keywords=gaps["missing_keywords"],
        scores=DiagnosticScores(
            cosine=scale_score(primary_score),
            coverage=scale_score(secondary_score),
        ),
        summary_counts=DiagnosticSummary(
            total_jd_skills=len(matched) + len(missing),
            matched_jd_skills=len(matched),
        ),
        job_title="Data Analyst",
        jd_skill_count=len(matched) + len(missing),
        matched_skill_count=len(matched),
        resume_char_count=len(raw_resume),
        jd_char_count=len(raw_jd),
    )

    serialized = response.model_dump()
    assert serialized["score"] == primary_score, "Step 5 failed: score mismatch"
    assert serialized["secondary_score"] == secondary_score, "Step 5 failed: secondary_score mismatch"
    assert serialized["jd_skill_count"] == len(matched) + len(missing), "Step 5 failed: jd_skill_count mismatch"
    assert serialized["matched_skill_count"] == len(matched), "Step 5 failed: matched_skill_count mismatch"
    assert isinstance(serialized["matched_keywords"], list), "Step 5 failed: matched_keywords invalid"
    assert isinstance(serialized["missing_keywords"], list), "Step 5 failed: missing_keywords invalid"
    assert set(serialized["scores"]) == {"cosine", "coverage"}, "Step 5 failed: scores invalid"
    assert set(serialized["summary_counts"]) == {"total_jd_skills", "matched_jd_skills"}, "Step 5 failed: summary_counts invalid"
    assert serialized["job_title"] == "Data Analyst", "Step 5 failed: job_title mismatch"
    assert "extracted_resume_text" in serialized and serialized["extracted_resume_text"] == "", "Step 5 failed: extracted_resume_text default missing"

    health = HealthResponse(status="ok", skills_loaded=506)
    assert health.status == "ok" and health.skills_loaded == 506, "Step 5 failed: HealthResponse invalid"

    error = ErrorResponse(detail="Job description contains no recognised skills")
    assert error.detail, "Step 5 failed: ErrorResponse invalid"

    # Verify strict boundary enforcement (score > 10.0 must fail)
    try:
        AnalyseResponse(
            score=10.5,
            jd_skill_count=1,
            matched_skill_count=1,
        )
        raise AssertionError("Step 5 failed: AnalyseResponse accepted score > 10.0")
    except ValidationError:
        pass

    print("\n===== STEP 5: PYDANTIC SCHEMAS VALIDATED =====")
    print(response.model_dump_json(indent=2))


coverage_score = compute_score(cleaned_resume, cleaned_jd, method="coverage")
test_step5_schemas(score, coverage_score, gap_report, resume_text, JD_TEXT)


## Step 6: End-to-End FastAPI HTTP Verification via TestClient
def test_step6_fastapi_endpoints(pdf_bytes: bytes, jd_text: str) -> None:
    client = TestClient(app)

    # 1. Verify GET /health
    health_res = client.get("/health")
    assert health_res.status_code == 200, f"Step 6 failed: /health returned {health_res.status_code}"
    health_json = health_res.json()
    assert health_json["status"] == "ok", "Step 6 failed: /health status != 'ok'"
    assert health_json["skills_loaded"] > 0, "Step 6 failed: skills_loaded <= 0"

    # 2. Verify POST /analyse (default cosine mode)
    cosine_res = client.post(
        "/analyse",
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": jd_text, "scoring_method": "cosine"},
    )
    assert cosine_res.status_code == 200, f"Step 6 failed: /analyse (cosine) returned {cosine_res.status_code}: {cosine_res.text}"
    cosine_json = cosine_res.json()
    assert cosine_json["scoring_method"] == "cosine"
    assert cosine_json["score"] == score
    assert cosine_json["secondary_score"] == coverage_score
    assert set(cosine_json["scores"]) == {"cosine", "coverage"}
    assert cosine_json["scores"]["cosine"] == scale_score(score)
    assert cosine_json["scores"]["coverage"] == scale_score(coverage_score)
    assert isinstance(cosine_json["matched_keywords"], list)
    assert isinstance(cosine_json["missing_keywords"], list)
    assert cosine_json["summary_counts"]["total_jd_skills"] == cosine_json["jd_skill_count"]
    assert cosine_json["summary_counts"]["matched_jd_skills"] == cosine_json["matched_skill_count"]
    assert isinstance(cosine_json["job_title"], str)
    assert isinstance(cosine_json["extracted_resume_text"], str) and cosine_json["extracted_resume_text"].strip(), "Step 6 failed: extracted_resume_text missing from /analyse"
    assert cosine_json["extracted_resume_text"] == resume_text, "Step 6 failed: extracted_resume_text does not match the raw PDF text"

    # 3. Verify POST /analyse (coverage mode swaps primary and secondary scores)
    cov_res = client.post(
        "/analyse",
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": jd_text, "scoring_method": "coverage"},
    )
    assert cov_res.status_code == 200, f"Step 6 failed: /analyse (coverage) returned {cov_res.status_code}"
    cov_json = cov_res.json()
    assert cov_json["scoring_method"] == "coverage"
    assert cov_json["score"] == coverage_score
    assert cov_json["secondary_score"] == score

    # 4. Verify 400 error on non-PDF upload
    bad_file_res = client.post(
        "/analyse",
        files={"resume_file": ("resume.txt", b"plain text", "text/plain")},
        data={"job_description": jd_text},
    )
    assert bad_file_res.status_code == 400, f"Step 6 failed: expected 400 for .txt file, got {bad_file_res.status_code}"

    # 5. Verify 400 error on overly short JD
    short_jd_res = client.post(
        "/analyse",
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Too short"},
    )
    assert short_jd_res.status_code == 400, f"Step 6 failed: expected 400 for short JD, got {short_jd_res.status_code}"

    # 6. Verify CORS header for http://localhost:5173
    cors_res = client.options(
        "/analyse",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert cors_res.headers.get("access-control-allow-origin") == "http://localhost:5173", (
        "Step 6 failed: CORS origin header missing for http://localhost:5173"
    )

    print("\n===== STEP 6: FASTAPI ENDPOINTS VALIDATED =====")
    print(f"/health -> {health_json}")
    print(f"/analyse (cosine) -> score={cosine_json['score']}, secondary={cosine_json['secondary_score']}")
    print(f"/analyse (coverage) -> score={cov_json['score']}, secondary={cov_json['secondary_score']}")
    print("Error handling (400s) & CORS (http://localhost:5173) -> PASSED")


test_step6_fastapi_endpoints(file_bytes1, JD_TEXT)


## Step 7: Targeted NLP-quality assertions on the keyword/skill pipeline
def test_step7_keyword_quality(gaps: dict[str, list[str]], score: float, coverage: float) -> None:
    matched_keywords = gaps["matched_keywords"]
    missing_keywords = gaps["missing_keywords"]
    matched_skills = gaps["matched_skills"]
    missing_skills = gaps["missing_skills"]
    all_keywords = matched_keywords + missing_keywords
    all_skills = matched_skills + missing_skills

    # 1. No standalone fragments of compound terms when the phrase exists.
    for fragment in ("bi", "scikit", "learn"):
        assert fragment not in all_keywords, f"fragment {fragment!r} leaked into keywords"

    # 2. No cross-boundary / unnatural bigrams.
    for bad in (
        "dashboards power",
        "insights stakeholders",
        "analyse business",
        "communication analytical",
        "pandas numpy",
        "numpy matplotlib",
    ):
        assert bad not in all_keywords, f"cross-boundary bigram {bad!r} was generated"

    # 3. Strict skill vs keyword isolation: zero overlap.
    assert set(all_keywords).isdisjoint(set(all_skills)), "skills leaked into keywords"
    joined_skills = {s.replace(" ", "") for s in all_skills}
    assert joined_skills.isdisjoint({k.replace(" ", "") for k in all_keywords}), (
        "skill n-grams leaked into keywords"
    )

    # 4. Canonical compound phrases are kept whole (not split).
    for phrase in ("version control", "data analyst", "data cleaning"):
        assert phrase in all_keywords or phrase in all_skills, f"{phrase!r} missing entirely"

    # 5. Lemmatization dedup: analyse/analysis family not double-counted.
    from step4_keywordGap import lemmatize_token
    unigram_roots = [lemmatize_token(k) for k in all_keywords if " " not in k]
    assert unigram_roots.count("analysis") <= 1, "analyse/analysis double-counted"

    # 6. Accurate summary counts & scaled coverage after deduplication.
    total_jd_skills = len(matched_skills) + len(missing_skills)
    assert total_jd_skills == len(set(all_skills)), "summary_counts mismatch after dedup"
    assert 0.0 <= score <= 10.0 and 0.0 <= coverage <= 10.0
    assert scale_score(coverage) == round(coverage * 10.0, 1)

    print("\n===== STEP 7: KEYWORD/SKILL NLP QUALITY ASSERTIONS PASSED =====")
    print(f"keywords: {len(all_keywords)} (matched={len(matched_keywords)}, missing={len(missing_keywords)})")
    print(f"skills: {len(all_skills)} (matched={len(matched_skills)}, missing={len(missing_skills)})")
    print(f"scores: cosine={score}, coverage={coverage} -> scaled coverage={scale_score(coverage)}")


test_step7_keyword_quality(gap_report, score, coverage_score)


## Step 8: Deterministic sanitizer for the AI resume draft (step6_resumeGenerator)
def test_step8_sanitize_resume_draft() -> None:
    raw = {
        "firstname": "Ada",
        "lastname": None,
        "currRole": "Data Analyst Intern",
        "currOrg": "Open to Opportunities",
        "phone": "+91 98765 43210",
        "email": "ada@example.com",
        "education": [
            {
                "organisation": "MIT",
                "startDate": "2019-08",
                "endDate": "Present",
                "degree": "B.Tech",
                "cgpa": "9.12/10",
                "isCurrent": True,
            }
        ],
        "experiences": [
            {
                "jobtitle": "Data Intern",
                "employer": "Acme Corp",
                "startDate": "Jun 2023",
                "endDate": "2023-08-15",
                "jobdescription": "- Built dashboards [VERIFY]\n• Wrote SQL queries",
                "isCurrent": False,
            }
        ],
        "projects": [
            {
                "projecttitle": "Sales Dashboard",
                "projectdescription": "Did things",
                "skillstack": ["Python", "SQL", "Power BI", "Tableau", "Excel", "Docker"],
            }
        ],
        "technicalskills": [
            {"category": "Languages", "skillList": ["Python", "SQL"]},
            {"category": "EmptyCat", "skillList": []},
            {"category": "Suggested Skills [VERIFY]", "skillList": ["Power BI"]},
        ],
        "responsibilities": [
            {
                "position": "Club Lead",
                "organisation": "MIT",
                "startDate": "2024",
                "endDate": "not-a-date",
                "posdescription": "Led the team",
                "isCurrent": False,
            }
        ],
        "achievementsandcertifications": [{"achtitle": "Hackathon Winner", "achdesc": "Won 1st place"}],
        "extra_key_should_be_dropped": True,
    }

    draft, warnings, suggested_groups = sanitize_resume_draft(raw)

    # 1. Exactly the 19 contract keys, exact casing/order, zero None anywhere.
    assert list(draft.keys()) == list(TOP_LEVEL_KEYS), "Step 8 failed: top-level keys mismatch"
    assert "extra_key_should_be_dropped" not in draft, "Step 8 failed: unknown key not dropped"

    def assert_no_none(obj, path="draft") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert v is not None, f"Step 8 failed: null at {path}.{k}"
                assert_no_none(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                assert v is not None, f"Step 8 failed: null at {path}[{i}]"
                assert_no_none(v, f"{path}[{i}]")

    assert_no_none(draft)
    assert draft["lastname"] == "", "Step 8 failed: None should become ''"

    # 2. Date normalization.
    assert draft["education"][0]["startDate"] == "2019-08-01", "Step 8 failed: YYYY-MM not normalized to YYYY-MM-01"
    assert draft["education"][0]["endDate"] == "Present", "Step 8 failed: Present not preserved for isCurrent"
    assert draft["experiences"][0]["startDate"] == "2023-06-01", "Step 8 failed: 'Jun 2023' not normalized"
    assert draft["experiences"][0]["endDate"] == "2023-08-15", "Step 8 failed: full date changed"
    assert draft["responsibilities"][0]["startDate"] == "2024-01-01", "Step 8 failed: year-only not normalized"
    assert draft["responsibilities"][0]["endDate"] == "", "Step 8 failed: invalid date not blanked"

    # 3. Bullet formatting uses "\n– " separators.
    assert draft["experiences"][0]["jobdescription"] == "– Built dashboards [VERIFY]\n– Wrote SQL queries", "Step 8 failed: bullets not '\n– '-separated"

    # 4. skillstack capped at 5 valid tags (with a warning).
    stack = draft["projects"][0]["skillstack"]
    assert stack == ["Python", "SQL", "Power BI", "Tableau", "Excel"], f"Step 8 failed: skillstack not capped to 5: {stack}"
    assert any("capped to 5" in w for w in warnings), "Step 8 failed: no skillstack-cap warning"

    # 5. Empty skillList categories dropped; legacy "Suggested Skills [VERIFY]"
    #    categories stripped out of the CV and routed into suggested groups.
    cats = [t["category"] for t in draft["technicalskills"]]
    assert cats == ["Languages"], f"Step 8 failed: legacy [VERIFY] category survived on the CV: {cats}"
    assert all(t["skillList"] for t in draft["technicalskills"]), "Step 8 failed: empty skillList survived"
    assert any("EmptyCat" in w for w in warnings), "Step 8 failed: no empty-skillList warning"
    assert suggested_groups == [{"category": "Data & BI Tools", "skills": ["Power BI"]}], (
        f"Step 8 failed: suggested_skill_groups not semantically staged: {suggested_groups}"
    )
    assert all(SuggestedSkillGroup(**g) for g in suggested_groups), "Step 8 failed: group schema invalid"

    # 6. CGPA normalized to a 0.00-10.00 numeric string.
    assert draft["education"][0]["cgpa"] == "9.12", "Step 8 failed: cgpa normalization"

    # 7. [VERIFY] transparency warning emitted.
    assert any(VERIFY_TAG in w for w in warnings), "Step 8 failed: no [VERIFY] warning"

    # 8. Junk input -> valid empty skeleton + missing-required-field warnings.
    empty_draft, empty_warnings, empty_groups = sanitize_resume_draft(None)
    assert empty_groups == [], "Step 8 failed: empty skeleton produced suggested groups"
    assert list(empty_draft.keys()) == list(TOP_LEVEL_KEYS), "Step 8 failed: empty skeleton keys mismatch"
    for key in ("firstname", "lastname", "email", "phone", "currRole", "currOrg"):
        assert empty_draft[key] == "", f"Step 8 failed: empty skeleton {key} not ''"
    for key in ("education", "experiences", "projects", "technicalskills", "responsibilities", "achievementsandcertifications"):
        assert empty_draft[key] == [], f"Step 8 failed: empty skeleton {key} not []"
    assert_no_none(empty_draft)
    for field in ("firstname", "email", "phone", "currRole", "currOrg"):
        assert any(f"'{field}'" in w for w in empty_warnings), f"Step 8 failed: no missing-field warning for {field}"

    # 9. Sanitized draft round-trips through the response schema; request defaults hold.
    response = ResumeDraftResponse(
        draft=draft, warnings=warnings, iteration=1, suggested_skill_groups=suggested_groups
    )
    assert response.iteration == 1 and response.draft == draft
    assert [g.model_dump() for g in response.suggested_skill_groups] == suggested_groups
    request = ResumeDraftRequest(resume_text="Ada ...", job_description=JD_TEXT)
    assert request.current_draft is None and request.refinement_instruction is None
    # resume_text is OPTIONAL on refinement turns (current_draft is authoritative).
    refinement_request = ResumeDraftRequest(
        job_description=JD_TEXT,
        current_draft={"technicalskills": []},
        refinement_instruction="Polish bullets",
    )
    assert refinement_request.resume_text == "" and refinement_request.current_draft is not None

    print("\n===== STEP 8: RESUME DRAFT SANITIZER ASSERTIONS PASSED =====")
    print(f"warnings ({len(warnings)}): {warnings}")
    print(f"suggested_skill_groups: {suggested_groups}")


test_step8_sanitize_resume_draft()


## Step 9: Progressive state continuity & semantic skill staging (mocked NIM)
def _fake_completion(content: str) -> MagicMock:
    """Minimal stand-in for an OpenAI chat completion response."""
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    completion = MagicMock()
    completion.choices = [choice]
    return completion


def test_step9_progressive_staging() -> None:
    client = MagicMock()

    # --- Iteration 1: missing skills must NEVER reach draft.technicalskills ---
    # The model leaks "Power BI" into a real category despite the prompt rules;
    # the deterministic post-processor must strip and stage it instead.
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "firstname": "Ada",
                "lastname": "Lovelace",
                "currRole": "Data Analyst Intern",
                "currOrg": "MIT",
                "phone": "+91 98765 43210",
                "email": "ada@example.com",
                "technicalskills": [
                    {"category": "Languages", "skillList": ["Python", "SQL"]},
                    {"category": "Data & BI Tools", "skillList": ["Power BI"]},
                ],
            }
        )
    )
    initial_request = ResumeDraftRequest(
        resume_text="Ada Lovelace\nada@example.com\n+91 98765 43210\nB.Tech MIT — Python, SQL",
        job_description=JD_TEXT,
        job_title="Data Analyst Intern",
        matched_skills=["python", "sql"],
        missing_skills=["power bi", "tableau", "mysql"],
    )
    with patch.object(step6, "_create_nim_client", return_value=client):
        response = step6.generate_resume_draft(initial_request)

    assert response.iteration == 1, "Step 9 failed: initial iteration != 1"
    cv_skills = {s for cat in response.draft["technicalskills"] for s in cat["skillList"]}
    assert "Python" in cv_skills and "SQL" in cv_skills, "Step 9 failed: matched skills lost"
    assert "power bi" not in {s.lower() for s in cv_skills}, (
        "Step 9 failed: leaked missing skill reached the CV technicalskills"
    )
    assert not any(VERIFY_TAG in cat["category"] for cat in response.draft["technicalskills"]), (
        "Step 9 failed: [VERIFY] category pollution on the CV"
    )
    grouped = {g.category: g.skills for g in response.suggested_skill_groups}
    assert "power bi" in grouped.get("Data & BI Tools", []), f"Step 9 failed: staging {grouped}"
    assert "tableau" in grouped.get("Data & BI Tools", []), f"Step 9 failed: staging {grouped}"
    assert "mysql" in grouped.get("Databases", []), f"Step 9 failed: staging {grouped}"

    # --- Iteration 2+: current_draft is the sole authoritative state ---
    # Simulate the user accepting "Power BI" into Languages + a manual edit,
    # then have the model return a DEGRADED draft that drops SQL & Power BI.
    accepted_draft = json.loads(json.dumps(response.draft))
    accepted_draft["technicalskills"][0]["skillList"].append("Power BI")
    accepted_draft["firstname"] = "Adaa"  # manual user edit marker
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "firstname": "Ada",  # model tried to revert the manual edit
                "lastname": "Lovelace",
                "technicalskills": [{"category": "Languages", "skillList": ["Python"]}],
            }
        )
    )
    refine_request = ResumeDraftRequest(
        job_description=JD_TEXT,  # resume_text intentionally omitted (optional!)
        current_draft=accepted_draft,
        refinement_instruction="Make bullets sharper",
    )
    assert refine_request.resume_text in (None, ""), "Step 9 failed: resume_text default changed"
    with patch.object(step6, "_create_nim_client", return_value=client):
        response2 = step6.generate_resume_draft(refine_request)

    assert response2.iteration == 2, "Step 9 failed: refinement iteration != 2"
    refined_skills = {
        s for cat in response2.draft["technicalskills"] for s in cat["skillList"]
    }
    assert "Power BI" in refined_skills, "Step 9 failed: user-accepted skill was reverted"
    assert "SQL" in refined_skills, "Step 9 failed: prior CV skill was silently dropped"
    assert "Python" in refined_skills, "Step 9 failed: existing skill lost"
    # The refinement system prompt must declare current_draft authoritative.
    refine_kwargs = client.chat.completions.create.call_args.kwargs
    assert "SOLE AUTHORITATIVE STATE" in refine_kwargs["messages"][0]["content"], (
        "Step 9 failed: refinement system prompt lacks progressive-continuity rules"
    )
    assert "not provided for this turn" in refine_kwargs["messages"][1]["content"], (
        "Step 9 failed: empty resume_text not handled in refinement prompt"
    )

    print("\n===== STEP 9: PROGRESSIVE STAGING & MONOTONIC CONTINUITY PASSED =====")
    print(f"iteration 1 suggested_skill_groups: {[g.model_dump() for g in response.suggested_skill_groups]}")
    print(f"iteration 2 preserved CV skills: {sorted(refined_skills)}")


test_step9_progressive_staging()


## Step 10: Tag sanitizer, capitalization, Garud default dates, "Present"
## semantics & the manual-only missing-keyword guardrail
def test_step10_tag_sanitizer_dates_and_guardrail() -> None:
    import re
    from datetime import date as _date

    # --- 1. Invalid/compound tags split into valid smaller tags, deduped & capitalized.
    raw = {
        "projects": [
            {
                "projecttitle": "Portfolio Site",
                "skillstack": ["python, java", "fastAPI", "FASTAPI", "react&redux"],
            },
            {
                "projecttitle": "BI Dashboard",
                "skillstack": ["power bi;;tableau", "excel"],
            },
        ],
        "technicalskills": [
            {"category": "Languages", "skillList": ["python", "fastAPI", "Python"]},
        ],
    }
    draft, _warnings, _groups = sanitize_resume_draft(raw)

    stack_a = draft["projects"][0]["skillstack"]
    assert stack_a == ["Python", "Java", "FastAPI", "React", "Redux"], (
        f"Step 10 failed: tag splitting/capitalization: {stack_a}"
    )
    stack_b = draft["projects"][1]["skillstack"]
    # "power bi" resolves to its canonical industry casing "Power BI" via the
    # shared canonicalTags.json dictionary (see part 5 below).
    assert stack_b == ["Power BI", "Tableau", "Excel"], (
        f"Step 10 failed: disallowed-separator splitting: {stack_b}"
    )
    langs = draft["technicalskills"][0]["skillList"]
    assert langs == ["Python", "FastAPI"], (
        f"Step 10 failed: skillList dedupe/capitalization: {langs}"
    )

    # Every CV tag must match the frontend tag validation rule (<= 25 chars,
    # letters/digits/space/#/+/./-) and start with an uppercase first letter.
    tag_re = re.compile(r"^[\w\s+#./-]+$")
    for tag in stack_a + stack_b + langs:
        assert len(tag) <= 25 and tag_re.match(tag), f"Step 10 failed: invalid tag {tag!r}"
        assert tag[0].isupper(), f"Step 10 failed: tag not capitalized: {tag!r}"

    # --- 2. Garud default dates: null/empty start -> today; null/empty end ->
    #         "Present" when marked current, otherwise today.
    dated = sanitize_resume_draft(
        {
            "education": [
                {
                    "organisation": "MIT",
                    "degree": "B.Tech",
                    "startDate": None,
                    "endDate": None,
                    "isCurrent": True,
                },
            ],
            "experiences": [
                {
                    "jobtitle": "Intern",
                    "employer": "Acme",
                    "startDate": "",
                    "endDate": "",
                    "isCurrent": False,
                },
            ],
            "responsibilities": [
                {
                    "position": "Lead",
                    "startDate": "not-a-date",
                    "endDate": "also-bad",
                    "isCurrent": False,
                },
            ],
        }
    )[0]
    today = _date.today().isoformat()
    assert dated["education"][0]["startDate"] == today, (
        "Step 10 failed: null start date not defaulted to today"
    )
    assert dated["education"][0]["endDate"] == "Present", (
        "Step 10 failed: current entry end date not 'Present'"
    )
    assert dated["experiences"][0]["startDate"] == today, (
        "Step 10 failed: empty start date not defaulted"
    )
    assert dated["experiences"][0]["endDate"] == today, (
        "Step 10 failed: empty non-current end date not defaulted"
    )
    # Invalid NON-EMPTY dates still blank out for manual correction — they are
    # never silently replaced with today's date.
    assert dated["responsibilities"][0]["startDate"] == "", (
        "Step 10 failed: invalid start date should blank out"
    )
    assert dated["responsibilities"][0]["endDate"] == "", (
        "Step 10 failed: invalid end date should blank out"
    )

    # --- 3. "Present" semantics: present-words bypass the end-date comparison
    #         check and an empty current end date resolves to "Present".
    assert step6._normalize_date("till date") == "Present", "Step 10 failed: present-word not preserved"
    assert step6._normalize_date("ONGOING") == "Present", "Step 10 failed: present-word not preserved"
    assert step6._normalize_end_date_with_default(None, True) == "Present", (
        "Step 10 failed: empty current end date not 'Present'"
    )

    # --- 4. Manual-only guardrail: on refinement the model may NOT auto-insert
    #         missing-keyword skills into technicalskills.
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "technicalskills": [
                    {"category": "Data & BI Tools", "skillList": ["Power BI", "Python"]},
                ],
            }
        )
    )
    current_draft = {
        "technicalskills": [{"category": "Languages", "skillList": ["Python"]}]
    }
    guard_request = ResumeDraftRequest(
        job_description=JD_TEXT,
        current_draft=current_draft,
        refinement_instruction="Integrate missing JD keywords",
        missing_skills=["power bi", "tableau"],
    )
    with patch.object(step6, "_create_nim_client", return_value=client):
        guarded = step6.generate_resume_draft(guard_request)
    guarded_skills = {s for cat in guarded.draft["technicalskills"] for s in cat["skillList"]}
    assert "power bi" not in {s.lower() for s in guarded_skills}, (
        "Step 10 failed: AI auto-inserted a missing-keyword skill onto the CV"
    )
    assert "Python" in guarded_skills, "Step 10 failed: existing skill lost during guard"
    # The refinement system prompt must carry the manual-only rule.
    assert "MANUAL-ONLY RULE" in client.chat.completions.create.call_args.kwargs["messages"][0]["content"], (
        "Step 10 failed: refinement prompt lacks the manual-only guardrail rule"
    )

    # --- 5. Canonical casing for well-known technical terms via the shared
    #         canonicalTags.json dictionary (pure lookup — zero AI calls).
    canonical_cases = {
        "mysql": "MySQL",
        "POWER BI": "Power BI",
        "postgresql": "PostgreSQL",
        "mongodb": "MongoDB",
        "nodejs": "Node.js",
        "node.js": "Node.js",
        "github": "GitHub",
        "aws": "AWS",
    }
    for raw_tag, canonical in canonical_cases.items():
        assert step6._capitalize_skill(raw_tag) == canonical, (
            f"Step 10 failed: {raw_tag!r} != canonical {canonical!r} "
            f"(got {step6._capitalize_skill(raw_tag)!r})"
        )
    # Unknown/custom tags fall back to first-letter capitalization that
    # preserves internal user casing.
    assert step6._capitalize_skill("fastAPI") == "FastAPI", (
        "Step 10 failed: fallback capitalization lost internal casing"
    )
    assert step6._capitalize_skill("myCustomTool") == "MyCustomTool", (
        "Step 10 failed: fallback capitalization for custom tags"
    )
    # Splitting keeps dotted tech terms (Node.js / Next.js) and unpadded
    # slashes intact while still splitting , | & and padded " / " compounds.
    frags = step6._split_skill_fragments("Node.js, Next.js & mysql|MongoDB / Tableau / power bi")
    assert "Node.js" in frags and "Next.js" in frags, (
        f"Step 10 failed: dotted tech terms erroneously split: {frags}"
    )
    assert "MongoDB" in frags and "Tableau" in frags and "power bi" in frags, (
        f"Step 10 failed: compound separators not split: {frags}"
    )
    assert not any("/" in f for f in frags), f"Step 10 failed: padded slash not split: {frags}"
    # End-to-end through the sanitizer: canonical casing lands on the CV and
    # custom tags keep the fallback capitalization.
    canon = sanitize_resume_draft(
        {
            "technicalskills": [
                {"category": "Languages", "skillList": ["mysql", "nodejs", "github", "aws"]}
            ],
            "projects": [
                {"projecttitle": "P", "skillstack": ["power bi", "postgresql", "customTool"]}
            ],
        }
    )[0]
    assert canon["technicalskills"][0]["skillList"] == ["MySQL", "Node.js", "GitHub", "AWS"], (
        f"Step 10 failed: canonical CV skillList: {canon['technicalskills'][0]['skillList']}"
    )
    assert canon["projects"][0]["skillstack"] == ["Power BI", "PostgreSQL", "CustomTool"], (
        f"Step 10 failed: canonical CV skillstack: {canon['projects'][0]['skillstack']}"
    )

    print("\n===== STEP 10: TAG SANITIZER, DEFAULT DATES & MANUAL-ONLY GUARDRAIL PASSED =====")
    print(f"split skillstacks: {stack_a} / {stack_b}")
    print(f"capitalized skillList: {langs}")
    print(f"canonical casing: {canonical_cases}")
    print(f"default dates: start={today}, current end='Present'")
    print(f"guarded CV skills after blocked auto-insert: {sorted(guarded_skills)}")


test_step10_tag_sanitizer_dates_and_guardrail()
