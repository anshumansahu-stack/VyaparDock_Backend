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


def test_step11_google_auth_vault_and_completion():
    """Subphase 2B — Google OAuth auth, Master Profile Vault CRUD and the
    Naukri-style completion-ring model. Runs fully offline: the Google token
    verification seam and the MongoDB layer are patched; no network, no server."""
    import copy
    import os
    import uuid
    from unittest.mock import AsyncMock

    import auth_routes
    import auth_session
    import vault_store
    from auth_session import (
        PERSONAL_DETAILS_KEYS,
        SESSION_COOKIE_NAME,
        extract_personal_details_from_google,
    )
    from vault_store import (
        build_first_login_vault,
        compute_completion,
        completion_band,
        sanitize_vault_payload,
    )

    # Deterministic settings for this step (all are read AT CALL TIME).
    os.environ["JWT_SECRET_KEY"] = "step11-test-secret"
    os.environ["GOOGLE_CLIENT_ID"] = "step11-test-client-id.apps.googleusercontent.com"
    os.environ.pop("MONGODB_URI", None)  # never touch a real Mongo

    print("\n===== STEP 11: GOOGLE AUTH, MASTER VAULT & COMPLETION =====")

    # --- 1. First-login personalDetails baseline from a MOCKED Google payload
    google_payload = {
        "sub": "google-sub-ada-123",
        "email": "ada.lovelace@example.com",
        "given_name": "Ada",
        "family_name": "Lovelace",
        "name": "Ada Lovelace",
        "picture": "https://example.com/ada.png",
    }
    personal = extract_personal_details_from_google(google_payload)
    assert tuple(personal.keys()) == tuple(PERSONAL_DETAILS_KEYS), (
        "Step 11 failed: personalDetails keys != exact 14-key create_resume schema"
    )
    assert personal["firstname"] == "Ada", "Step 11 failed: given_name not mapped"
    assert personal["lastname"] == "Lovelace", "Step 11 failed: family_name not mapped"
    assert personal["email"] == "ada.lovelace@example.com", "Step 11 failed: email not mapped"
    # Zero fabrication: fields Google does not assert stay blank.
    assert all(personal[k] == "" for k in ("currRole", "phone", "city", "github")), (
        "Step 11 failed: unasserted personalDetails fields not blank"
    )
    # Full-name split fallback when given/family claims are absent.
    split = extract_personal_details_from_google(
        {"sub": "x", "email": "g@hopper.org", "name": "Grace Brewster Hopper"}
    )
    assert split["firstname"] == "Grace" and split["lastname"] == "Brewster Hopper", (
        "Step 11 failed: full-name split fallback broken"
    )

    # First-login vault baseline: personalDetails pre-seeded, sections empty.
    first_vault = build_first_login_vault(google_payload)
    assert first_vault["personalDetails"]["firstname"] == "Ada", (
        "Step 11 failed: first-login vault not seeded from Google payload"
    )
    assert first_vault["education"] == [] and first_vault["technicalSkills"] == [], (
        "Step 11 failed: first-login vault sections not empty"
    )
    # Phase 1 — the personal schema grew to 14 keys (organisationalEmail);
    # the Google baseline still fills exactly 3 (firstname/lastname/email).
    assert compute_completion(first_vault) == round(25 * 3 / len(PERSONAL_DETAILS_KEYS)), (
        "Step 11 failed: Google-baseline completion != 3-of-14 personal weight"
    )
    assert completion_band(compute_completion(first_vault)) == "red", (
        "Step 11 failed: Google-baseline completion not in the red band"
    )

    # --- 2. Vault sanitize: strict schema, unlimited entries, canonical casing
    raw_payload = {
        "personalDetails": {
            "firstname": "  Ada  ",
            "email": "ada@example.com",
            "bogusKey": "must be dropped",
        },
        "education": [{"organisation": f"Univ {i}", "degree": "B.Tech"} for i in range(5)],
        "experiences": [{"jobtitle": f"Role {i}", "employer": "Acme"} for i in range(4)],
        "projects": [
            {"projecttitle": "Vault P", "skillstack": ["mysql", "power bi", "postgresql"]}
        ],
        "technicalSkills": [
            {"category": "Languages", "skillList": ["mysql", "nodejs", "mysql", "github"]},
            {"category": "Empty Category", "skillList": []},  # dropped (canonical rule)
        ],
        "responsibilities": [{"position": "Lead", "organisation": "OCI"}],
        "achievements": [{"achtitle": "Winner", "achdesc": "Hackathon"}],
    }
    cleaned = sanitize_vault_payload(raw_payload)
    # Strict personalDetails schema — unknown keys dropped, values trimmed.
    assert set(cleaned["personalDetails"].keys()) == set(PERSONAL_DETAILS_KEYS), (
        "Step 11 failed: sanitized personalDetails keys not strict"
    )
    assert cleaned["personalDetails"]["firstname"] == "Ada", (
        "Step 11 failed: personalDetails value not trimmed"
    )
    # Unlimited entries preserved on every array section.
    assert len(cleaned["education"]) == 5 and len(cleaned["experiences"]) == 4, (
        "Step 11 failed: unlimited entries not preserved"
    )
    # Canonical skill casing through the EXISTING step6 pipeline (mysql → MySQL),
    # case-insensitive dedupe and the empty-skillList drop rule intact.
    assert cleaned["technicalSkills"][0]["skillList"] == ["MySQL", "Node.js", "GitHub"], (
        f"Step 11 failed: canonical skillList wrong: {cleaned['technicalSkills'][0]['skillList']}"
    )
    assert len(cleaned["technicalSkills"]) == 1, (
        "Step 11 failed: empty-skillList category not dropped"
    )
    assert cleaned["projects"][0]["skillstack"] == ["MySQL", "Power BI", "PostgreSQL"], (
        f"Step 11 failed: canonical skillstack wrong: {cleaned['projects'][0]['skillstack']}"
    )
    # Every item carries a stable vault_id UUID.
    all_items = [
        item
        for section in (
            "education", "experiences", "projects",
            "technicalSkills", "responsibilities", "achievements",
        )
        for item in cleaned[section]
    ]
    assert all_items and all(uuid.UUID(item["vault_id"]) for item in all_items), (
        "Step 11 failed: missing/invalid vault_id UUIDs"
    )
    # Idempotent round-trip: re-sanitizing keeps canonical skills + vault_ids stable.
    again = sanitize_vault_payload(cleaned)
    assert again["technicalSkills"][0]["skillList"] == cleaned["technicalSkills"][0]["skillList"], (
        "Step 11 failed: skill tags not stable across sanitize round-trips"
    )
    assert again["education"][0]["vault_id"] == cleaned["education"][0]["vault_id"], (
        "Step 11 failed: vault_id not stable across sanitize round-trips"
    )

    # --- 3. Completion percentage + Red/Yellow/Green ring bands
    assert compute_completion({}) == 0, "Step 11 failed: empty vault not 0%"
    assert completion_band(0) == "red" and completion_band(39) == "red", (
        "Step 11 failed: 0-39% not red"
    )
    assert completion_band(40) == "amber" and completion_band(79) == "amber", (
        "Step 11 failed: 40-79% not amber"
    )
    assert completion_band(80) == "green" and completion_band(100) == "green", (
        "Step 11 failed: 80-100% not green"
    )
    # FINAL v2 polish — the completion model awards a section's FULL weight at
    # >= 1 VALID entry, so one content-carrying entry per section (plus 13/13
    # personal keys) must score exactly 100%. The legacy `{}` ghost fixtures
    # and the min(entries, 3)/3 ramp are both gone — see Step 15 for the full
    # ghost-proof / proportional-scaling contract.
    full_payload = {
        "personalDetails": {key: f"val-{key}" for key in PERSONAL_DETAILS_KEYS},
        "education": [{"organisation": "IIT"}],
        "experiences": [{"jobtitle": "SWE", "employer": "Acme"}],
        "projects": [{"projecttitle": "Proj"}],
        "technicalSkills": [
            {"category": "A", "skillList": ["mysql"]},
            {"category": "B", "skillList": ["aws"]},
            {"category": "C", "skillList": ["github"]},
        ],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "Winner", "achdesc": "Hackathon"}],
    }
    assert compute_completion(sanitize_vault_payload(full_payload)) == 100, (
        "Step 11 failed: fully populated vault != 100%"
    )

    # --- 4. HTTP contract through the REAL app (fake MongoDB, mocked Google
    #         verify): full auth → vault CRUD round-trip → logout.
    fake_store: dict = {}
    fake_user = {
        "google_sub": google_payload["sub"],
        "email": google_payload["email"],
        "name": google_payload["name"],
        "avatar_url": google_payload["picture"],
        "created_at": None,
        "last_login_at": None,
    }

    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_store.get(("vault", query.get("user_id")))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_store[("vault", query["user_id"])] = copy.deepcopy(doc)
        return MagicMock()

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)

    client = TestClient(app)

    # Unauthenticated contract: 401 before any DB access; 422 on bad bodies.
    assert client.get("/api/auth/me").status_code == 401, "Step 11 failed: /me not 401"
    assert client.get("/api/vault").status_code == 401, "Step 11 failed: GET vault not 401"
    assert client.put("/api/vault", json={"personalDetails": {}}).status_code == 401, (
        "Step 11 failed: PUT vault not 401"
    )
    assert client.post("/api/auth/google", json={}).status_code == 422, (
        "Step 11 failed: empty Google body not 422"
    )

    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        # First login: user upsert + vault init + HTTP-only session cookie.
        login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login.status_code == 200, f"Step 11 failed: Google login {login.status_code}: {login.text}"
        session = login.json()
        assert session["user"]["google_sub"] == google_payload["sub"], (
            "Step 11 failed: login user shape"
        )
        assert session["vault"]["personalDetails"]["firstname"] == "Ada", (
            "Step 11 failed: first-login vault not Google-seeded over HTTP"
        )
        assert session["completion"] == compute_completion(session["vault"]), (
            "Step 11 failed: login completion mismatch"
        )
        assert session["band"] == completion_band(session["completion"]), (
            "Step 11 failed: login band mismatch"
        )
        assert SESSION_COOKIE_NAME in client.cookies, (
            "Step 11 failed: session cookie not set"
        )

        # READ: GET /api/vault round-trips the stored document.
        fetched = client.get("/api/vault")
        assert fetched.status_code == 200, "Step 11 failed: GET vault not 200"
        assert fetched.json()["vault"]["personalDetails"]["email"] == "ada.lovelace@example.com", (
            "Step 11 failed: fetched vault email mismatch"
        )

        # CREATE/UPDATE: PUT with UNLIMITED entries + canonical skill casing.
        put = client.put("/api/vault", json={
            "personalDetails": {
                "firstname": "Ada", "lastname": "Lovelace",
                "email": "ada@example.com", "phone": "+91 12345",
            },
            "education": [{"organisation": "XYZ", "degree": "B.Tech"} for _ in range(5)],
            "experiences": [{"jobtitle": "SWE"}],
            "projects": [{"projecttitle": "P", "skillstack": ["mysql", "power bi"]}],
            "technicalSkills": [{"category": "Languages", "skillList": ["mysql", "nodejs"]}],
            # Phase 1 — content-carrying POR entries need mandatory ISO dates.
            "responsibilities": [
                {"position": "Lead", "startDate": "2024-01-01", "endDate": "2024-06-30"}
            ],
            "achievements": [{"achtitle": "A", "achdesc": "B"}],
        })
        assert put.status_code == 200, f"Step 11 failed: PUT vault {put.status_code}: {put.text}"
        put_body = put.json()
        stored = put_body["vault"]
        assert len(stored["education"]) == 5, "Step 11 failed: HTTP PUT dropped unlimited entries"
        assert stored["technicalSkills"][0]["skillList"] == ["MySQL", "Node.js"], (
            f"Step 11 failed: HTTP PUT canonical casing: {stored['technicalSkills'][0]['skillList']}"
        )
        assert stored["projects"][0]["skillstack"] == ["MySQL", "Power BI"], (
            f"Step 11 failed: HTTP PUT canonical skillstack: {stored['projects'][0]['skillstack']}"
        )
        assert put_body["completion"] == compute_completion(stored), (
            "Step 11 failed: PUT completion mismatch"
        )
        assert put_body["band"] == completion_band(put_body["completion"]), (
            "Step 11 failed: PUT band mismatch"
        )

        # DELETE (via full-document replace): empty the sections back down.
        trimmed = client.put("/api/vault", json={
            "personalDetails": {"firstname": "Ada"},
            "technicalSkills": [{"category": "Languages", "skillList": ["mysql"]}],
        })
        assert trimmed.status_code == 200, "Step 11 failed: trimming PUT not 200"
        assert trimmed.json()["vault"]["education"] == [], (
            "Step 11 failed: sections not deletable via PUT"
        )
        assert trimmed.json()["vault"]["technicalSkills"][0]["skillList"] == ["MySQL"], (
            "Step 11 failed: trimmed PUT lost canonical casing"
        )

        # /api/auth/me returns the session shape with the cookie attached.
        me = client.get("/api/auth/me")
        assert me.status_code == 200, "Step 11 failed: /me not 200"
        assert me.json()["user"]["google_sub"] == google_payload["sub"], (
            "Step 11 failed: /me user shape"
        )

        # LOGOUT clears the cookie cleanly — the vault drops back to 401.
        out = client.post("/api/auth/logout")
        assert out.status_code == 200, "Step 11 failed: logout not 200"
        assert client.get("/api/vault").status_code == 401, (
            "Step 11 failed: vault still reachable after logout"
        )

    # --- 5. REDIRECT-FIX: POST /api/auth/google/redirect — the Google GIS
    #         ux_mode='redirect' form_post callback. Same verify/upsert/cookie
    #         pipeline as the JSON endpoint, but the credential rides as
    #         application/x-www-form-urlencoded and the answer is 303 →
    #         {FRONTEND_URL}/vault with the session cookie attached.
    os.environ["FRONTEND_URL"] = "https://vyapar-dock.vercel.app"
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        client.cookies.clear()
        # follow_redirects=False: the 303 target is a cross-origin SPA URL —
        # the contract under test is the redirect itself, never the landing GET.
        redirect = client.post(
            "/api/auth/google/redirect",
            data={"credential": "mocked-id-token"},
            follow_redirects=False,
        )
        assert redirect.status_code == 303, (
            f"Step 11 failed: redirect login {redirect.status_code}: {redirect.text}"
        )
        # SESSION-TOKEN — the landing URL also carries the #token=<jwt>
        # fragment (the strict-cookie-blocker fallback); assert the base
        # target and the fragment separately (section 6 verifies the rest).
        location = redirect.headers["location"]
        assert location.split("#", 1)[0] == "https://vyapar-dock.vercel.app/vault", (
            f"Step 11 failed: redirect location {location.split('#', 1)[0]!r}"
        )
        assert "#token=" in location, (
            f"Step 11 failed: redirect location missing #token fragment: {location!r}"
        )
        assert SESSION_COOKIE_NAME in client.cookies, (
            "Step 11 failed: redirect login did not set the session cookie"
        )
        # The form contract is real: a JSON body (the old endpoint's shape)
        # is NOT accepted here — FastAPI answers 422 for a missing form field.
        assert client.post(
            "/api/auth/google/redirect",
            json={"credential": "mocked-id-token"},
            follow_redirects=False,
        ).status_code == 422, "Step 11 failed: redirect endpoint accepted a JSON body"
    os.environ.pop("FRONTEND_URL", None)

    # --- 6. SESSION-TOKEN: cross-domain production cookie policy + the
    #         Authorization: Bearer fallback. An https:// FRONTEND_URL FORCES
    #         SameSite=None + Secure regardless of the optional JWT_COOKIE_*
    #         flags (they are unset here on purpose); the redirect endpoint
    #         carries a #token=<jwt> fragment; and get_current_user accepts
    #         the Bearer header when the cross-site cookie was DROPPED by a
    #         strict third-party-cookie browser (Safari ITP / Brave /
    #         Incognito). Localhost dev must KEEP the lax / non-secure
    #         defaults — the forced policy never leaks into development.
    os.environ["FRONTEND_URL"] = "https://vyapar-dock.vercel.app"
    os.environ.pop("JWT_COOKIE_SAMESITE", None)  # the forced policy must ignore these
    os.environ.pop("JWT_COOKIE_SECURE", None)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        client.cookies.clear()
        redirect2 = client.post(
            "/api/auth/google/redirect",
            data={"credential": "mocked-id-token"},
            follow_redirects=False,
        )
        assert redirect2.status_code == 303, (
            f"Step 11 failed: production redirect {redirect2.status_code}: {redirect2.text}"
        )
        location2 = redirect2.headers["location"]
        assert location2.startswith("https://vyapar-dock.vercel.app/vault#token="), (
            f"Step 11 failed: production redirect fragment: {location2.split('#', 1)[0]!r}"
        )
        cookie_header = "; ".join(redirect2.headers.get_list("set-cookie")).lower()
        assert "samesite=none" in cookie_header, (
            f"Step 11 failed: production cookie not SameSite=None: {cookie_header!r}"
        )
        assert "secure" in cookie_header, (
            f"Step 11 failed: production cookie missing Secure: {cookie_header!r}"
        )
        assert "httponly" in cookie_header and "path=/" in cookie_header, (
            f"Step 11 failed: production cookie attributes: {cookie_header!r}"
        )
        # Bearer fallback — the fragment JWT authenticates /api/auth/me with
        # NO cookie at all (the strict-third-party-cookie-browser path).
        client.cookies.clear()
        fragment_token = location2.split("#token=", 1)[1]
        me_bearer = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {fragment_token}"}
        )
        assert me_bearer.status_code == 200, (
            f"Step 11 failed: Bearer /me {me_bearer.status_code}: {me_bearer.text}"
        )
        assert me_bearer.json()["user"]["google_sub"] == google_payload["sub"], (
            "Step 11 failed: Bearer /me user shape"
        )
        # A garbage Bearer token still 401s — the fallback is not a bypass.
        assert client.get(
            "/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"}
        ).status_code == 401, "Step 11 failed: garbage Bearer accepted"
        # The Bearer path also gates the vault exactly like the cookie path.
        assert client.get(
            "/api/vault", headers={"Authorization": f"Bearer {fragment_token}"}
        ).status_code == 200, "Step 11 failed: Bearer GET vault"
    os.environ.pop("FRONTEND_URL", None)

    # Localhost dev (no https:// env) keeps lax / non-secure defaults.
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        client.cookies.clear()
        local_login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert local_login.status_code == 200, "Step 11 failed: localhost login"
        local_cookie = "; ".join(local_login.headers.get_list("set-cookie")).lower()
        assert "samesite=lax" in local_cookie, (
            f"Step 11 failed: localhost cookie not lax: {local_cookie!r}"
        )
        assert "secure" not in local_cookie, (
            f"Step 11 failed: localhost cookie forced Secure: {local_cookie!r}"
        )

    print(f"google baseline: firstname={personal['firstname']!r} lastname={personal['lastname']!r} "
          f"→ completion {compute_completion(first_vault)}% ({completion_band(compute_completion(first_vault))})")
    print(f"canonical vault skills: {cleaned['technicalSkills'][0]['skillList']} / "
          f"skillstack {cleaned['projects'][0]['skillstack']}")
    print(f"ring bands: 0→{completion_band(0)} · 40→{completion_band(40)} · "
          f"80→{completion_band(80)} · 100→{completion_band(100)}; full vault → "
          f"{compute_completion(sanitize_vault_payload(full_payload))}%")
    print(f"HTTP round-trip: login={login.status_code} get={fetched.status_code} "
          f"put={put.status_code} trim={trimmed.status_code} me={me.status_code} "
          f"logout={out.status_code} post-logout={client.get('/api/vault').status_code} "
          f"redirect={redirect.status_code} → "
          f"{redirect.headers['location'].split('#', 1)[0]}#token=<jwt> | "
          f"session-token: prod-cookie=none+secure "
          f"bearer-me={me_bearer.status_code} bearer-vault=200 "
          f"localhost-lax={'samesite=lax' in local_cookie}")


test_step11_google_auth_vault_and_completion()


## Step 12: Smart Project Ingestion (Subphase 2C) — Garud README/proof analysis with
##          zero-hallucination guardrails + canonical skill sanitization (mocked NIM)
def test_step12_project_ingest():
    import os

    # pipeline.* instance — the SAME module the app's vault_routes endpoint calls.
    import pipeline.step7_projectIngest as step7
    from auth_vault_schemas import ProjectIngestRequest
    from vault_store import sanitize_vault_payload

    README = (
        "# Netflix EDA Pipeline\n"
        "Built an EDA pipeline on the Netflix titles dataset using Python, Pandas and Matplotlib.\n"
        "Cleaned 8,800 records with NumPy and loaded results into PostgreSQL.\n"
        "Visualized trends with Power BI and tracked versions using Git and GitHub.\n"
    )

    print("\n===== STEP 12: SMART PROJECT INGESTION (GARUD README/PROOF) =====")

    # --- 1. Technical README parsing + canonical sanitization + zero hallucination
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "bullets": [
                    "Analyzed 8,800 Netflix records with Python to surface content trends.",
                    "Built PostgreSQL loading scripts and Power BI dashboards for stakeholders.",
                ],
                # 'kubernetes' is NOT in the README → the guardrail must drop it.
                "candidate_skills": ["python", "postgresql", "power bi", "kubernetes"],
            }
        )
    )
    request = ProjectIngestRequest(
        projectType="technical",
        title="Netflix EDA",
        rawText=README,
        existingSkills=["Git"],
    )
    with patch.object(step7, "_create_nim_client", return_value=client):
        result = step7.generate_project_ingest(request)
    assert 2 <= len(result.bullets) <= 4, "Step 12 failed: bullet-count contract broken"
    suggested = result.suggestedSkills
    # Deterministic dictionary scan finds every explicitly-present term with the
    # industry-standard casing (NumPy/PandAs come from the README text itself).
    assert "PostgreSQL" in suggested, f"Step 12 failed: PostgreSQL missing: {suggested}"
    assert "Power BI" in suggested, f"Step 12 failed: Power BI missing: {suggested}"
    assert "NumPy" in suggested, f"Step 12 failed: NumPy missing: {suggested}"
    # Zero hallucination: the AI-suggested 'kubernetes' is absent from the source
    # → dropped from suggestedSkills AND flagged in warnings.
    assert not any(skill.lower() == "kubernetes" for skill in suggested), (
        "Step 12 failed: hallucinated skill suggested"
    )
    assert any("kubernetes" in warning.lower() for warning in result.warnings), (
        "Step 12 failed: dropped-skill warning missing"
    )
    # Existing-skill dedupe: 'Git' is owned (existingSkills) → never re-suggested,
    # while 'GitHub' (a different dictionary key) still surfaces.
    assert "Git" not in suggested, "Step 12 failed: owned skill re-suggested"
    assert "GitHub" in suggested, f"Step 12 failed: GitHub missing: {suggested}"
    assert any("already in your vault" in warning for warning in result.warnings), (
        "Step 12 failed: existing-skill dedupe warning missing"
    )

    # --- 2. Fabricated metrics are FLAGGED (never silently accepted)
    client2 = MagicMock()
    client2.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "bullets": [
                    "Increased viewer retention by 42% through dashboards.",
                    "Cleaned 8,800 records with NumPy for the analysis.",
                ],
                "candidate_skills": [],
            }
        )
    )
    with patch.object(step7, "_create_nim_client", return_value=client2):
        result2 = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=README)
        )
    assert any("42" in warning for warning in result2.warnings), (
        f"Step 12 failed: fabricated metric not flagged: {result2.warnings}"
    )
    assert not any("8,800" in warning for warning in result2.warnings), (
        "Step 12 failed: source-present metric falsely flagged"
    )

    # --- 3. Canonical sanitizer enforcement on sloppy source text + ≤25-char rule
    sloppy = (
        "used PostGreSQL, powerbi, FASTAPI and mysql daily; also tried "
        "SuperLongAnalyticsToolSuite for one sprint"
    )
    client3 = MagicMock()
    client3.chat.completions.create.return_value = _fake_completion(
        json.dumps({"bullets": ["Automated reporting pipelines."], "candidate_skills": []})
    )
    with patch.object(step7, "_create_nim_client", return_value=client3):
        result3 = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=sloppy)
        )
    suggested3 = result3.suggestedSkills
    for canonical in ("PostgreSQL", "Power BI", "FastAPI", "MySQL"):
        assert canonical in suggested3, (
            f"Step 12 failed: {canonical} missing from {suggested3}"
        )
    assert not any("SuperLongAnalyticsToolSuite" in tag for tag in suggested3), (
        "Step 12 failed: >25-char tag slipped through the canonical rule"
    )

    # --- 4. HTTP contract: proof-URL validation, 400/422/502/503 mapping + 200 flows
    http = TestClient(app)
    ingest_url = "/api/vault/projects/ingest"

    # Non-http(s) proof URLs → 400 (mirrors the client-side validation).
    bad_url = http.post(ingest_url, json={
        "projectType": "non_technical", "proofUrl": "ftp://drive.google.com/x",
    })
    assert bad_url.status_code == 400, "Step 12 failed: ftp proofUrl not rejected"

    # Technical with empty rawText → 400; nothing to analyze → 400.
    empty_readme = http.post(ingest_url, json={"projectType": "technical", "rawText": ""})
    assert empty_readme.status_code == 400, "Step 12 failed: empty technical rawText not rejected"
    nothing = http.post(ingest_url, json={"projectType": "non_technical"})
    assert nothing.status_code == 400, "Step 12 failed: empty non-technical input not rejected"

    # Unknown projectType → 422 (Pydantic Literal).
    bad_type = http.post(ingest_url, json={"projectType": "banana"})
    assert bad_type.status_code == 422, "Step 12 failed: bad projectType not 422"

    # NIM key missing → 503 (house ConfigError mapping).
    with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
        no_key = http.post(ingest_url, json={"projectType": "technical", "rawText": README})
    assert no_key.status_code == 503, f"Step 12 failed: no-key status {no_key.status_code}"

    # Unparseable upstream output → 502.
    bad_client = MagicMock()
    bad_client.chat.completions.create.return_value = _fake_completion("not json at all")
    with patch.object(step7, "_create_nim_client", return_value=bad_client):
        bad_json = http.post(ingest_url, json={"projectType": "technical", "rawText": README})
    assert bad_json.status_code == 502, f"Step 12 failed: bad-json status {bad_json.status_code}"

    # Non-technical 200 flow: proof URL WITHOUT rawText → graceful metadata fallback.
    good_client = MagicMock()
    good_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Led a cultural committee to the successful execution of a flagship fest."],
            "candidate_skills": [],
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=good_client), \
         patch.object(step7, "_fetch_proof_metadata", return_value=""):
        fallback = http.post(ingest_url, json={
            "projectType": "non_technical",
            "title": "Spring Spree",
            "proofUrl": "https://drive.google.com/file/d/abc/view",
        })
    assert fallback.status_code == 200, f"Step 12 failed: fallback status {fallback.status_code}"
    body = fallback.json()
    # FINAL v2 polish — the response contract grew the three README-metadata
    # keys (extractedTitle / extractedStartDate / extractedEndDate); this
    # fixture's mocked completion returns none of them, so they default to "".
    # Phase 2 — the zero dead-end contract grew fallbackUsed / fallbackReason
    # (the healthy AI path answers fallbackUsed: false).
    assert set(body.keys()) == {
        "bullets", "suggestedSkills", "warnings",
        "extractedTitle", "extractedStartDate", "extractedEndDate",
        "fallbackUsed", "fallbackReason",
    }, "Step 12 failed: response contract keys"
    assert body["fallbackUsed"] is False, "Step 12 failed: healthy path flagged fallbackUsed"
    assert body["bullets"], "Step 12 failed: bullets empty on proof-URL flow"
    assert any("proof url" in w.lower() for w in body["warnings"]), (
        "Step 12 failed: fetch-fallback warning missing"
    )

    # Metadata available → no fallback warning.
    with patch.object(step7, "_create_nim_client", return_value=good_client), \
         patch.object(step7, "_fetch_proof_metadata", return_value="Page title: Spring Spree Fest"):
        with_meta = http.post(ingest_url, json={
            "projectType": "non_technical",
            "proofUrl": "https://drive.google.com/file/d/abc/view",
        })
    assert with_meta.status_code == 200, "Step 12 failed: metadata flow status"
    assert not any("Could not read the proof URL" in w for w in with_meta.json()["warnings"]), (
        "Step 12 failed: fallback warning fired despite usable metadata"
    )

    # --- 5. Vault persistence: extended project fields round-trip (backward compatible)
    cleaned = sanitize_vault_payload({"projects": [
        {"projecttitle": "P", "projectType": "non_technical",
         "proofUrl": " https://x.dev ", "sourceNotes": "notes", "skillstack": ["mysql"]},
        {"projecttitle": "Legacy"},
        {"projecttitle": "Weird", "projectType": "banana"},
    ]})
    p0, p1, p2 = cleaned["projects"]
    assert p0["projectType"] == "non_technical", "Step 12 failed: projectType not persisted"
    assert p0["proofUrl"] == "https://x.dev", "Step 12 failed: proofUrl not trimmed/persisted"
    assert p0["sourceNotes"] == "notes", "Step 12 failed: sourceNotes not persisted"
    assert p0["skillstack"] == ["MySQL"], "Step 12 failed: skillstack canonical casing regressed"
    assert p1["projectType"] == "technical" and p1["proofUrl"] == "" and p1["sourceNotes"] == "", (
        "Step 12 failed: legacy entry defaults broken"
    )
    assert p2["projectType"] == "technical", "Step 12 failed: unknown projectType not coerced"

    print(f"technical ingest bullets: {result.bullets}")
    print(f"suggested skills (canonical, source-verified): {suggested}")
    print(f"guardrail warnings: {result.warnings}")
    print(f"HTTP: bad-url={bad_url.status_code} empty={empty_readme.status_code} "
          f"nothing={nothing.status_code} bad-type={bad_type.status_code} "
          f"no-key={no_key.status_code} bad-json={bad_json.status_code} "
          f"fallback={fallback.status_code} meta={with_meta.status_code}")
    print(f"vault extensions: {p0['projectType']} | {p0['proofUrl']} | "
          f"legacy defaults -> {p1['projectType']}/{p1['proofUrl']!r}")


test_step12_project_ingest()


## Step 13: QuickCraft Garud JD Auto-Select (Subphase 2D) — vault-only selection,
##          strict cap clamping, zero hallucination + error handling (mocked NIM)
def test_step13_quickcraft_auto_select():
    import os

    # pipeline.* instance — the SAME module the app's vault_routes endpoint calls.
    import pipeline.step8_quickcraftAutoSelect as step8
    from auth_vault_schemas import QuickCraftAutoSelectRequest
    from vault_store import sanitize_vault_payload

    print("\n===== STEP 13: QUICKCRAFT GARUD JD AUTO-SELECT =====")

    # Vault fixture through the REAL sanitizer (real vault_id UUIDs everywhere).
    vault = sanitize_vault_payload({
        "personalDetails": {
            "firstname": "Anshuman", "lastname": "Sahu",
            "email": "a@b.c", "currRole": "Student",
        },
        "education": [{"organisation": f"Uni {i}", "degree": "B.Tech"} for i in range(4)],
        "experiences": [{"jobtitle": f"Role {i}", "employer": "Acme"} for i in range(3)],
        "projects": [{"projecttitle": f"Proj {i}"} for i in range(4)],
        "technicalSkills": [{"category": f"Cat {i}", "skillList": ["mysql"]} for i in range(6)],
        "responsibilities": [{"position": f"Lead {i}"} for i in range(6)],
        "achievements": [{"achtitle": f"Award {i}"} for i in range(6)],
    })
    jd = "We are hiring a data analyst intern. Python, SQL, Power BI dashboards."

    def ids_of(section):
        return [item["vault_id"] for item in vault[section]]

    edu_ids, exp_ids = ids_of("education"), ids_of("experiences")
    proj_ids, skill_ids = ids_of("projects"), ids_of("technicalSkills")
    resp_ids, ach_ids = ids_of("responsibilities"), ids_of("achievements")
    vault_universe = {"personalDetails"} | set(
        edu_ids + exp_ids + proj_ids + skill_ids + resp_ids + ach_ids
    )

    # --- 1. Valid selection + zero-hallucination pruning + strict caps
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "selectedIds": {
                    # 1 hallucinated id + 5 valid ids for a cap-3 section.
                    "education": [edu_ids[0], "hallucinated-id", edu_ids[1], edu_ids[2], edu_ids[3]],
                    "projects": [proj_ids[0]],
                    "technicalSkills": skill_ids,  # 6 valid ids for a cap-5 section
                    "achievements": ach_ids[:2],
                    "bogusSection": ["whatever"],  # unknown section → ignored
                },
                "matchSummary": "Strong overlap with the JD: analytics projects and SQL/BI skills.",
            }
        )
    )
    with patch.object(step8, "_create_nim_client", return_value=client):
        result = step8.generate_quickcraft_auto_select(
            QuickCraftAutoSelectRequest(jobDescription=jd, vault=vault), vault
        )
    sel = result.selectedIds
    # personalDetails sentinel: always included first when available.
    assert sel["personalDetails"] == ["personalDetails"], "Step 13 failed: sentinel missing"
    # Caps + vault-only ids (zero hallucination).
    assert sel["education"] == [edu_ids[0], edu_ids[1], edu_ids[2]], (
        f"Step 13 failed: education selection {sel['education']}"
    )
    assert len(sel["technicalSkills"]) == 5, "Step 13 failed: skills cap not enforced"
    assert sel["projects"] == [proj_ids[0]], "Step 13 failed: projects selection"
    assert sel["achievements"] == ach_ids[:2], "Step 13 failed: achievements selection"
    assert "bogusSection" not in sel, "Step 13 failed: unknown section echoed back"
    # Warnings: hallucinated id pruned + both cap clamps.
    assert any("not present in the Master Vault" in w for w in result.warnings), (
        "Step 13 failed: hallucinated-id warning missing"
    )
    assert sum(1 for w in result.warnings if w.startswith("Clamped")) == 2, (
        f"Step 13 failed: clamp warnings: {result.warnings}"
    )
    assert result.matchSummary.startswith("Strong overlap"), "Step 13 failed: summary passthrough"
    # Deterministic property: EVERY returned id exists in the vault (or is the sentinel).
    all_returned = [i for ids in sel.values() for i in ids]
    assert set(all_returned) <= vault_universe, "Step 13 failed: non-vault id returned"

    # --- 2. currentCanvasIds accounting (caps include placed) + min-1 backfill
    client2 = MagicMock()
    client2.chat.completions.create.return_value = _fake_completion(
        json.dumps(
            {
                "selectedIds": {
                    # edu0/edu1 already placed → only 1 free slot (edu2), edu3 clamped.
                    "education": [edu_ids[0], edu_ids[1], edu_ids[2], edu_ids[3]],
                    "projects": [proj_ids[1]],
                },
                "matchSummary": "",
            }
        )
    )
    with patch.object(step8, "_create_nim_client", return_value=client2):
        result2 = step8.generate_quickcraft_auto_select(
            QuickCraftAutoSelectRequest(
                jobDescription=jd, vault=vault,
                currentCanvasIds=[edu_ids[0], edu_ids[1]],
            ),
            vault,
        )
    sel2 = result2.selectedIds
    assert sel2["education"] == [edu_ids[2]], (
        f"Step 13 failed: placed-aware education selection {sel2['education']}"
    )
    assert sel2["personalDetails"] == ["personalDetails"], "Step 13 failed: sentinel on fresh canvas"
    # Sections the model omitted are backfilled with the FIRST vault entry (min 1).
    assert sel2["experiences"] == [exp_ids[0]], "Step 13 failed: experiences backfill"
    assert sel2["responsibilities"] == [resp_ids[0]], "Step 13 failed: POR backfill"
    assert any("deterministically" in w for w in result2.warnings), (
        "Step 13 failed: backfill warning missing"
    )
    # Empty matchSummary → deterministic fallback string.
    assert result2.matchSummary.startswith("Auto-selected"), (
        f"Step 13 failed: summary fallback: {result2.matchSummary!r}"
    )

    # --- 3. Empty AI selection → deterministic first-entry fill for every section
    client3 = MagicMock()
    client3.chat.completions.create.return_value = _fake_completion(
        json.dumps({"selectedIds": {}, "matchSummary": ""})
    )
    with patch.object(step8, "_create_nim_client", return_value=client3):
        result3 = step8.generate_quickcraft_auto_select(
            QuickCraftAutoSelectRequest(jobDescription=jd, vault=vault), vault
        )
    sel3 = result3.selectedIds
    expected3 = {
        "personalDetails": ["personalDetails"],
        "education": [edu_ids[0]],
        "experiences": [exp_ids[0]],
        "projects": [proj_ids[0]],
        "technicalSkills": [skill_ids[0]],
        "responsibilities": [resp_ids[0]],
        "achievements": [ach_ids[0]],
    }
    assert sel3 == expected3, f"Step 13 failed: deterministic fill {sel3}"

    # --- 4. HTTP contract: vault resolution, 400/502/503 mapping + 200 flow
    http = TestClient(app)
    url = "/api/vault/quickcraft/auto-select"

    # No vault anywhere (no cookie, no body vault) → 400.
    no_vault = http.post(url, json={"jobDescription": jd})
    assert no_vault.status_code == 400, f"Step 13 failed: no-vault status {no_vault.status_code}"
    assert "Master Vault" in no_vault.json().get("detail", ""), "Step 13 failed: no-vault detail"

    # Body vault + empty JD → 400 (generator ValueError).
    empty_jd = http.post(url, json={"jobDescription": "   ", "vault": vault})
    assert empty_jd.status_code == 400, "Step 13 failed: empty JD not rejected"

    # NIM key missing → 503 (house ConfigError mapping).
    with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
        no_key = http.post(url, json={"jobDescription": jd, "vault": vault})
    assert no_key.status_code == 503, f"Step 13 failed: no-key status {no_key.status_code}"

    # Unparseable upstream output → 502.
    bad_client = MagicMock()
    bad_client.chat.completions.create.return_value = _fake_completion("not json at all")
    with patch.object(step8, "_create_nim_client", return_value=bad_client):
        bad_json = http.post(url, json={"jobDescription": jd, "vault": vault})
    assert bad_json.status_code == 502, f"Step 13 failed: bad-json status {bad_json.status_code}"

    # 200 flow with the body-vault fallback (no session cookie in TestClient).
    good_client = MagicMock()
    good_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"selectedIds": {"projects": [proj_ids[0]]}, "matchSummary": "JD-fit."})
    )
    with patch.object(step8, "_create_nim_client", return_value=good_client):
        ok = http.post(url, json={"jobDescription": jd, "vault": vault})
    assert ok.status_code == 200, f"Step 13 failed: 200-flow status {ok.status_code}: {ok.text}"
    body = ok.json()
    assert set(body.keys()) == {
        "selectedIds", "matchSummary", "warnings", "fallbackUsed", "fallbackReason",
    }, "Step 13 failed: response contract keys"
    assert body["fallbackUsed"] is False, (
        "Step 13 failed: the healthy AI path must not flag the local fallback"
    )
    # Every HTTP-returned id is vault-only, caps hold, sentinel present.
    http_universe_ok = all(
        set(ids) <= vault_universe for ids in body["selectedIds"].values()
    )
    assert http_universe_ok, "Step 13 failed: HTTP response leaked a non-vault id"
    assert body["selectedIds"]["personalDetails"] == ["personalDetails"], (
        "Step 13 failed: HTTP sentinel missing"
    )
    assert len(body["selectedIds"]["technicalSkills"]) <= 5, "Step 13 failed: HTTP skills cap"

    print(f"selection (caps + pruning): education={sel['education']}")
    print(f"canvas-aware: education={sel2['education']} experiences-backfill={sel2['experiences']}")
    print(f"deterministic empty-AI fill: {sel3}")
    print(f"warnings sample: {result.warnings[:2]}")
    print(f"HTTP: no-vault={no_vault.status_code} empty-jd={empty_jd.status_code} "
          f"no-key={no_key.status_code} bad-json={bad_json.status_code} ok={ok.status_code}")


test_step13_quickcraft_auto_select()


## Step 14: Subphase 2E — tag-regex audit parity + POST /api/resume/refine-entry
##          (strict section-mode validation, passthrough merge, fabricated-metric
##          guards + NIM error mapping). FINAL v2.1: the education + skills
##          sections were REMOVED from the endpoint — they must 422 now.
def test_step14_entry_refine_and_tag_audit():
    import os

    # pipeline.* instance — the SAME module the app's resume_routes endpoint calls.
    import pipeline.step9_entryRefiner as step9
    from auth_vault_schemas import EntryRefineRequest
    from vault_store import sanitize_vault_payload

    print("\n===== STEP 14: ENTRY REFINER + TAG REGEX AUDIT =====")

    # --- 1. Tag regex & canonical edge cases (JS/Python parity audit)
    edge_symbols = step6._split_skill_fragments(
        "C++, C#, .NET, Node.js, Next.js, Vue.js, Scikit-learn, CI/CD, "
        "Power BI, MySQL, PostgreSQL, MongoDB, FastAPI"
    )
    assert edge_symbols == [
        "C++", "C#", ".NET", "Node.js", "Next.js", "Vue.js", "Scikit-learn",
        "CI/CD", "Power BI", "MySQL", "PostgreSQL", "MongoDB", "FastAPI",
    ], f"Step 14 failed: edge-case tech symbols mangled: {edge_symbols}"
    # Underscore is a DISALLOWED separator (Subphase 2E audit fix — the frontend
    # isValidTag rejects it, so the backend must split it too).
    assert step6._split_skill_fragments("front_end") == ["front", "end"], (
        "Step 14 failed: underscore not split (JS parity)"
    )
    # Parentheses + pipes split; dots/unpadded slashes stay intact.
    assert step6._split_skill_fragments("python (backend)") == ["python", "backend"], (
        "Step 14 failed: parenthesis split"
    )
    assert step6._split_skill_fragments("react|redux") == ["react", "redux"], (
        "Step 14 failed: pipe split"
    )
    assert step6._split_skill_fragments("C++/Java") == ["C++/Java"], (
        "Step 14 failed: unpadded slash compound split"
    )
    # ≤25-char rule: over-long compounds compress on whitespace; unsplittable
    # over-long words are dropped.
    assert step6._split_skill_fragments("Machine Learning Toolkit Suite 2024") == [
        "Machine", "Learning", "Toolkit", "Suite", "2024",
    ], "Step 14 failed: ≤25-char whitespace compression"
    assert step6._split_skill_fragments("SuperLongAnalyticsToolSuiteForVisionX") == [], (
        "Step 14 failed: unsplittable >25-char tag survived"
    )
    # Canonical dictionary overrides + first-letter fallback capitalization.
    for raw_tag, canonical in (
        ("mysql", "MySQL"), ("powerbi", "Power BI"), ("nodejs", "Node.js"),
        ("c++", "C++"), ("c#", "C#"), (".net", ".NET"), ("ci/cd", "CI/CD"),
        ("scikit-learn", "Scikit-learn"), ("postgresql", "PostgreSQL"),
        ("mongodb", "MongoDB"), ("fastapi", "FastAPI"),
        ("fastAPI", "FastAPI"), ("myCustomTool", "MyCustomTool"),
    ):
        assert step6._capitalize_skill(raw_tag) == canonical, (
            f"Step 14 failed: _capitalize_skill({raw_tag!r}) -> "
            f"{step6._capitalize_skill(raw_tag)!r}"
        )
    # Vault sanitizer parity (canonicalTags.json casing + underscore split).
    vault_tags = sanitize_vault_payload({
        "technicalSkills": [{
            "category": "Languages",
            "skillList": ["node.js", "powerbi", "c++", "c#", ".net", "ci/cd", "front_end"],
        }],
    })["technicalSkills"][0]["skillList"]
    assert vault_tags == ["Node.js", "Power BI", "C++", "C#", ".NET", "CI/CD", "Front", "End"], (
        f"Step 14 failed: vault skillList parity: {vault_tags}"
    )
    # AI-draft sanitizer parity (compound split + case-insensitive dedupe).
    draft_parity, _, _ = sanitize_resume_draft({
        "projects": [{
            "projecttitle": "P",
            "skillstack": ["python, java", "fastAPI", "FASTAPI", "react&redux"],
        }],
        "technicalskills": [{"category": "L", "skillList": ["mysql", "FASTAPI", "fastapi"]}],
    })
    assert draft_parity["projects"][0]["skillstack"] == [
        "Python", "Java", "FastAPI", "React", "Redux",
    ], f"Step 14 failed: draft skillstack parity: {draft_parity['projects'][0]['skillstack']}"
    assert draft_parity["technicalskills"][0]["skillList"] == ["MySQL", "FastAPI"], (
        f"Step 14 failed: draft skillList parity: {draft_parity['technicalskills'][0]['skillList']}"
    )

    # --- 2. Strict section-mode validation → HTTP 422 (Pydantic pairing).
    #        FINAL v2.1: education + skills are REMOVED sections (Literal 422);
    #        experiences/projects take brief/detailed/moderate/technical/plain_clear;
    #        positionsOfResponsibility/achievements take enhance_oneliner ONLY.
    try:
        EntryRefineRequest(section="skills", mode="detailed", entry={})
        raise AssertionError("Step 14 failed: skills section not rejected (removed in FINAL v2.1)")
    except ValidationError:
        pass
    try:
        EntryRefineRequest(section="education", mode="enhance_oneliner", entry={})
        raise AssertionError("Step 14 failed: education section not rejected (removed in FINAL v2.1)")
    except ValidationError:
        pass

    http = TestClient(app)
    url = "/api/resume/refine-entry"
    for section, mode in (
        ("education", "enhance_oneliner"),           # removed section → Literal 422
        ("skills", "detailed"),                      # removed section → Literal 422
        ("experiences", "spicy"),                    # unknown mode → Literal 422
        ("banana", "brief"),                         # unknown section → Literal 422
        ("experiences", "enhance_oneliner"),         # pairing 422
        ("projects", "enhance_oneliner"),            # pairing 422
        ("positionsOfResponsibility", "brief"),      # pairing 422
        ("positionsOfResponsibility", "technical"),  # pairing 422 (v2.1 mode)
        ("achievements", "moderate"),                # pairing 422
        ("achievements", "plain_clear"),             # pairing 422 (v2.1 mode)
    ):
        bad = http.post(url, json={"section": section, "mode": mode, "entry": {"organisation": "MIT"}})
        assert bad.status_code == 422, (
            f"Step 14 failed: {section}+{mode} not 422 (got {bad.status_code})"
        )

    # --- 3. Empty entry → 400
    empty = http.post(url, json={"section": "experiences", "mode": "detailed", "entry": {}})
    assert empty.status_code == 400, f"Step 14 failed: empty entry status {empty.status_code}"
    blank = http.post(url, json={"section": "projects", "mode": "brief", "entry": {"projecttitle": "   "}})
    assert blank.status_code == 400, "Step 14 failed: blank entry not rejected"
    # (The old empty-skills 400 case is gone — skills is a REMOVED section in
    # FINAL v2.1 and every skills request 422s at the schema layer, entry or not.)

    # --- 4. NIM error mapping: 503 (no key) / 502 (unparseable output)
    projects_entry = {
        "projecttitle": "P",
        "projectdescription": "Built an ETL pipeline.",
        "skillstack": ["Python", "MySQL"],
    }
    with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
        no_key = http.post(url, json={"section": "projects", "mode": "brief", "entry": projects_entry})
    assert no_key.status_code == 503, f"Step 14 failed: no-key status {no_key.status_code}"
    bad_client = MagicMock()
    bad_client.chat.completions.create.return_value = _fake_completion("not json at all")
    with patch.object(step9, "_create_nim_client", return_value=bad_client):
        bad_json = http.post(url, json={"section": "projects", "mode": "brief", "entry": projects_entry})
    assert bad_json.status_code == 502, f"Step 14 failed: bad-json status {bad_json.status_code}"

    # --- 5. Experiences (detailed): passthrough merge + fabricated-percent strip
    good_client = MagicMock()
    good_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "refinedEntry": {
                "jobtitle": "HACKED TITLE",  # must be IGNORED — passthrough wins
                "jobdescription": (
                    "– Led the data platform migration end to end.\n"
                    "– Improved customer retention by 42%.\n"
                    "– Automated 12 pipelines with Python."
                ),
            }
        })
    )
    exp_entry = {
        "jobtitle": "Data Engineer", "employer": "Acme", "startDate": "2024-01-01",
        "endDate": "Present", "isCurrent": True,
        "jobdescription": "Led data platform migration. Automated pipelines with Python. Improved retention.",
    }
    with patch.object(step9, "_create_nim_client", return_value=good_client):
        ok = http.post(url, json={"section": "experiences", "mode": "detailed", "entry": exp_entry})
    assert ok.status_code == 200, f"Step 14 failed: experiences status {ok.status_code}: {ok.text}"
    body = ok.json()
    # Phase 2 — the zero dead-end contract grew fallbackUsed / fallbackReason.
    assert set(body.keys()) == {
        "refinedEntry", "warnings", "fallbackUsed", "fallbackReason",
    }, "Step 14 failed: response keys"
    assert body["fallbackUsed"] is False, "Step 14 failed: healthy path flagged fallbackUsed"
    refined = body["refinedEntry"]
    assert refined["jobtitle"] == "Data Engineer", "Step 14 failed: model renamed the jobtitle"
    assert refined["employer"] == "Acme" and refined["endDate"] == "Present", (
        "Step 14 failed: passthrough keys altered"
    )
    assert "42" not in refined["jobdescription"], (
        f"Step 14 failed: fabricated percent survived: {refined['jobdescription']}"
    )
    assert any("42%" in w for w in body["warnings"]), "Step 14 failed: percent-strip warning missing"
    assert any("'12'" in w for w in body["warnings"]), "Step 14 failed: new-metric warning missing"
    assert "Python" in refined["jobdescription"], "Step 14 failed: existing tech term lost"

    # --- 6. Projects (moderate): skill-stack preservation (out-of-stack stripped)
    proj_client = MagicMock()
    proj_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "refinedEntry": {
                "projectdescription": "– Built an ETL pipeline with Python.",
                "skillstack": ["Python", "MySQL", "Kubernetes"],  # Kubernetes ∉ original
            }
        })
    )
    with patch.object(step9, "_create_nim_client", return_value=proj_client):
        proj_ok = http.post(url, json={"section": "projects", "mode": "moderate", "entry": projects_entry})
    assert proj_ok.status_code == 200, f"Step 14 failed: projects status {proj_ok.status_code}"
    proj_body = proj_ok.json()
    assert proj_body["refinedEntry"]["skillstack"] == ["Python", "MySQL"], (
        f"Step 14 failed: skill-stack guard: {proj_body['refinedEntry']['skillstack']}"
    )
    assert any("Kubernetes" in w for w in proj_body["warnings"]), (
        "Step 14 failed: out-of-stack skill warning missing"
    )

    # --- 7. Education was REMOVED from the refinement surface in FINAL v2.1 —
    #         a fully valid entry must still 422, and NIM is never reached.
    with patch.object(step9, "_create_nim_client", side_effect=AssertionError("education refine must never reach NIM")):
        edu_forbidden = http.post(url, json={
            "section": "education", "mode": "detailed",
            "entry": {"organisation": "IIT", "degree": "B.Tech", "edudescription": "Completed a B.Tech."},
        })
    assert edu_forbidden.status_code == 422, (
        f"Step 14 failed: education not 422 (got {edu_forbidden.status_code})"
    )

    # --- 8. PoR + Achievements (enhance_oneliner): descriptions refined
    por_client = MagicMock()
    por_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"posdescription": "– Spearheaded the analytics guild across 4 squads."}})
    )
    por_entry = {"position": "Tech Lead", "organisation": "Acme", "posdescription": "Led the analytics guild across four squads."}
    with patch.object(step9, "_create_nim_client", return_value=por_client):
        por_ok = http.post(url, json={"section": "positionsOfResponsibility", "mode": "enhance_oneliner", "entry": por_entry})
    assert por_ok.status_code == 200, f"Step 14 failed: PoR status {por_ok.status_code}"
    assert por_ok.json()["refinedEntry"]["position"] == "Tech Lead"
    assert por_ok.json()["refinedEntry"]["posdescription"].startswith("– Spearheaded")
    # "4" is NOT in the original entry (it says "four") → flagged as a new metric.
    assert any("'4'" in w for w in por_ok.json()["warnings"]), "Step 14 failed: PoR metric flag missing"

    ach_client = MagicMock()
    ach_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"achdesc": "– Won the national hackathon finals."}})
    )
    ach_entry = {"achtitle": "Hackathon Winner", "achdesc": "Won the national hackathon."}
    with patch.object(step9, "_create_nim_client", return_value=ach_client):
        ach_ok = http.post(url, json={"section": "achievements", "mode": "enhance_oneliner", "entry": ach_entry})
    assert ach_ok.status_code == 200, f"Step 14 failed: achievements status {ach_ok.status_code}"
    assert ach_ok.json()["refinedEntry"]["achtitle"] == "Hackathon Winner"
    assert ach_ok.json()["refinedEntry"]["achdesc"].startswith("– Won the national")

    # --- 9. Skills was REMOVED from the refinement surface in FINAL v2.1 —
    #         the deterministic canonicalization path is gone with it; every
    #         skills request 422s at the schema layer and NIM is never reached.
    with patch.object(step9, "_create_nim_client", side_effect=AssertionError("skills refine must never reach NIM")):
        skills_forbidden = http.post(url, json={
            "section": "skills", "mode": "enhance_oneliner",
            "entry": {"category": "Languages", "skillList": ["mysql", "nodejs", "FASTAPI", "power bi"]},
        })
    assert skills_forbidden.status_code == 422, (
        f"Step 14 failed: skills not 422 (got {skills_forbidden.status_code})"
    )

    # --- 10. Graceful degradation: no refined text → entry kept + warning;
    #         bullet-count deviation → soft warning.
    empty_text_client = MagicMock()
    empty_text_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {}})
    )
    with patch.object(step9, "_create_nim_client", return_value=empty_text_client):
        kept = http.post(url, json={"section": "experiences", "mode": "brief", "entry": exp_entry})
    assert kept.status_code == 200, "Step 14 failed: empty-refined-text status"
    assert kept.json()["refinedEntry"]["jobdescription"] == exp_entry["jobdescription"], (
        "Step 14 failed: entry not preserved on empty refined text"
    )
    assert any("no refined text" in w for w in kept.json()["warnings"]), (
        "Step 14 failed: empty-refined-text warning missing"
    )
    one_bullet_client = MagicMock()
    one_bullet_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"jobdescription": "– Led the migration."}})
    )
    with patch.object(step9, "_create_nim_client", return_value=one_bullet_client):
        thin = http.post(url, json={"section": "experiences", "mode": "detailed", "entry": exp_entry})
    assert any("contract is 3-4" in w for w in thin.json()["warnings"]), (
        f"Step 14 failed: bullet-count warning missing: {thin.json()['warnings']}"
    )

    print("tag audit: edge symbols intact | underscore split | vault+draft parity OK")
    print(f"validation: 422 pairings (+ removed education/skills sections) + 400 empty + "
          f"503/502 NIM mapping OK ({empty.status_code}/{blank.status_code}/"
          f"{edu_forbidden.status_code}/{skills_forbidden.status_code}/"
          f"{no_key.status_code}/{bad_json.status_code})")
    print(f"experiences refined: {refined['jobdescription']!r}")
    print(f"projects skill-stack guard: {proj_body['refinedEntry']['skillstack']}")
    print(f"warnings sample: {body['warnings'][:2]}")


test_step14_entry_refine_and_tag_audit()


## Step 15: FINAL v2 Vault polish — the 100%-reachable completion model (one
##          VALID entry per section, ghost-proof) + README title/date
##          auto-extraction with strict anti-fabrication guards (mocked NIM)
def test_step15_vault_completion_and_readme_metadata():
    import pipeline.step7_projectIngest as step7
    from auth_session import PERSONAL_DETAILS_KEYS
    from auth_vault_schemas import ProjectIngestRequest
    from vault_store import (
        compute_completion,
        completion_band,
        sanitize_vault_payload,
    )

    print("\n===== STEP 15: VAULT COMPLETION 100% + README METADATA EXTRACTION =====")

    # --- 1. 100% contract: personalDetails 14/14 + 1 VALID entry per section
    # (Phase 1 — the schema grew to 14 keys with the optional
    # organisationalEmail; the completion model scales filled/14.)
    personal_full = {key: f"value-{index}" for index, key in enumerate(PERSONAL_DETAILS_KEYS)}
    assert len(personal_full) == 14, "Step 15 failed: personalDetails keys != 14"
    one_entry_vault = sanitize_vault_payload({
        "personalDetails": personal_full,
        "education": [{"organisation": "IIT"}],
        "experiences": [{"jobtitle": "SWE", "employer": "Acme"}],
        "projects": [{"projecttitle": "Proj", "skillstack": ["mysql"]}],
        "technicalSkills": [{"category": "Languages", "skillList": ["python"]}],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "Winner", "achdesc": "Hackathon"}],
    })
    completion_100 = compute_completion(one_entry_vault)
    assert completion_100 == 100, (
        f"Step 15 failed: 1-valid-entry vault scored {completion_100}%, expected 100"
    )
    assert completion_band(completion_100) == "green", "Step 15 failed: 100% not green"

    # --- 2. Proportional partial scaling (the documented breakdown):
    #     13/14 personal keys (altphone blank — Phase 1's 14-key schema) +
    #     every section >= 1 valid entry = 25*13/14 + 75 = 98.
    personal_partial = {
        key: f"value-{index}"
        for index, key in enumerate(PERSONAL_DETAILS_KEYS)
        if key != "altphone"
    }
    partial_vault = sanitize_vault_payload({
        "personalDetails": personal_partial,
        "education": [{"organisation": "IIT"}],
        "experiences": [{"jobtitle": "SWE"}],
        "projects": [{"projecttitle": "Proj"}],
        "technicalSkills": [{"category": "L", "skillList": ["python"]}],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "A"}],
    })
    assert compute_completion(partial_vault) == round(
        25 * len(personal_partial) / len(PERSONAL_DETAILS_KEYS) + 75
    ), (
        f"Step 15 failed: 13/14+sections != 98: {compute_completion(partial_vault)}"
    )

    # --- 3. Ghost entries never count + per-section proportional loss:
    #     a blank education card drops exactly the 15-point education weight.
    ghost_vault = sanitize_vault_payload({
        "personalDetails": personal_full,
        "education": [{}],  # ghost — added but untouched
        "experiences": [{"jobtitle": "SWE"}],
        "projects": [{"projecttitle": "Proj"}],
        "technicalSkills": [{"category": "L", "skillList": ["python"]}],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "A"}],
    })
    assert compute_completion(ghost_vault) == 85, (
        f"Step 15 failed: ghost education entry counted: {compute_completion(ghost_vault)}"
    )
    # An isCurrent-only entry is still a ghost (the flag is not a fact).
    flag_only = sanitize_vault_payload({
        "personalDetails": personal_full,
        "education": [{"isCurrent": True}],
        "experiences": [{"jobtitle": "SWE"}],
        "projects": [{"projecttitle": "Proj"}],
        "technicalSkills": [{"category": "L", "skillList": ["python"]}],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "A"}],
    })
    assert compute_completion(flag_only) == 85, (
        f"Step 15 failed: isCurrent-only entry counted as content: "
        f"{compute_completion(flag_only)}"
    )
    # Empty vault stays 0% (unchanged contract).
    assert compute_completion(sanitize_vault_payload({})) == 0, (
        "Step 15 failed: empty vault != 0"
    )

    # --- 4. README metadata: explicit title + dates are extracted
    readme = (
        "# Netflix Content Analysis\n"
        "Duration: 2024-09-15 to 2024-11-30\n"
        "Built an EDA pipeline using Python and PostgreSQL.\n"
    )
    client = MagicMock()
    client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Analyzed Netflix content trends with Python."],
            "candidate_skills": [],
            "extracted_title": "Netflix Content Analysis",
            "extracted_start_date": "2024-09-15",
            "extracted_end_date": "2024-11-30",
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=client):
        result = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=readme)
        )
    assert result.extractedTitle == "Netflix Content Analysis", (
        f"Step 15 failed: title extraction: {result.extractedTitle!r}"
    )
    assert result.extractedStartDate == "2024-09-15", "Step 15 failed: start date extraction"
    assert result.extractedEndDate == "2024-11-30", "Step 15 failed: end date extraction"
    assert not any("Discarded" in warning for warning in result.warnings), (
        f"Step 15 failed: valid metadata warned: {result.warnings}"
    )

    # "Present" end date + YYYY-MM shapes are legal when explicitly stated;
    # an absent title stays "" (never guessed from the heading).
    ongoing_readme = "Movie Rec System\nOngoing since 2025-01 — Present.\nStreamlit app."
    present_client = MagicMock()
    present_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Developed a movie recommendation system."],
            "candidate_skills": [],
            "extracted_title": "",
            "extracted_start_date": "2025-01",
            "extracted_end_date": "Present",
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=present_client):
        ongoing = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=ongoing_readme)
        )
    assert ongoing.extractedStartDate == "2025-01", "Step 15 failed: YYYY-MM start"
    assert ongoing.extractedEndDate == "Present", "Step 15 failed: Present end date"
    assert ongoing.extractedTitle == "", "Step 15 failed: absent title must stay blank"

    # --- 5. Anti-fabrication: guessed title / dates / formats are blanked
    bare_readme = "Built an ETL pipeline with Python."
    guessing_client = MagicMock()
    guessing_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Built an ETL pipeline with Python."],
            "candidate_skills": [],
            # The model GUESSES a title + dates the source never states.
            "extracted_title": "Totally Made Up Project",
            "extracted_start_date": "2026-12-01",
            "extracted_end_date": "Present",
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=guessing_client):
        bare = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=bare_readme)
        )
    assert bare.extractedTitle == "", "Step 15 failed: fabricated title survived"
    assert bare.extractedStartDate == "", "Step 15 failed: fabricated start date survived"
    assert bare.extractedEndDate == "", "Step 15 failed: unfounded 'Present' survived"
    assert sum(1 for warning in bare.warnings if "Discarded" in warning) == 3, (
        f"Step 15 failed: discarded-metadata warnings: {bare.warnings}"
    )

    # Malformed date shapes ("Sep 2024" / "15-11-2024") are rejected even when
    # they appear verbatim in the source text.
    sloppy_readme = "Netflix EDA — Sep 2024 to 15-11-2024 sprint."
    sloppy_client = MagicMock()
    sloppy_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Analyzed Netflix content."],
            "candidate_skills": [],
            "extracted_title": "Netflix EDA",
            "extracted_start_date": "Sep 2024",
            "extracted_end_date": "15-11-2024",
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=sloppy_client):
        sloppy = step7.generate_project_ingest(
            ProjectIngestRequest(projectType="technical", rawText=sloppy_readme)
        )
    assert sloppy.extractedTitle == "Netflix EDA", "Step 15 failed: verbatim title lost"
    assert sloppy.extractedStartDate == "", "Step 15 failed: malformed start format accepted"
    assert sloppy.extractedEndDate == "", "Step 15 failed: malformed end format accepted"

    # --- 6. HTTP contract: the three extracted* keys ride the response
    http = TestClient(app)
    http_client = MagicMock()
    http_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "bullets": ["Analyzed Netflix content trends."],
            "candidate_skills": [],
            "extracted_title": "Netflix Content Analysis",
            "extracted_start_date": "2024-09",
            "extracted_end_date": "",
        })
    )
    with patch.object(step7, "_create_nim_client", return_value=http_client):
        ok = http.post("/api/vault/projects/ingest", json={
            "projectType": "technical", "rawText": readme,
        })
    assert ok.status_code == 200, f"Step 15 failed: ingest status {ok.status_code}"
    body = ok.json()
    # Phase 2 — the zero dead-end contract grew fallbackUsed / fallbackReason.
    assert set(body.keys()) == {
        "bullets", "suggestedSkills", "warnings",
        "extractedTitle", "extractedStartDate", "extractedEndDate",
        "fallbackUsed", "fallbackReason",
    }, f"Step 15 failed: response contract keys: {sorted(body.keys())}"
    assert body["extractedTitle"] == "Netflix Content Analysis", "Step 15 failed: HTTP title"
    assert body["extractedStartDate"] == "2024-09", "Step 15 failed: HTTP YYYY-MM start"
    assert body["extractedEndDate"] == "", "Step 15 failed: HTTP empty end date"

    print(f"completion: 13/13 + 1-valid-entry-per-section → {completion_100}% (green)")
    print(f"partial: 12/13 personal + sections → {compute_completion(partial_vault)}% · "
          f"ghost education entry → {compute_completion(ghost_vault)}% · "
          f"isCurrent-only → {compute_completion(flag_only)}%")
    print(f"metadata: {result.extractedTitle!r} {result.extractedStartDate!r} → "
          f"{result.extractedEndDate!r} · ongoing: {ongoing.extractedStartDate!r}/"
          f"{ongoing.extractedEndDate!r}")
    print("anti-fabrication: guessed title/dates blanked (3 discarded warnings) · "
          "malformed formats rejected · verbatim title kept")
    print(f"HTTP keys: {sorted(body.keys())}")


test_step15_vault_completion_and_readme_metadata()


## Step 16: FINAL v2 — Master Vault 10-slot artifact buckets (savedJDs /
##          savedResumes / savedCoverLetters): dedup bump-to-top, deterministic
##          [:10] FIFO caps, deletion by id, completion-percentage invariance
##          + the full authenticated HTTP contract (fake MongoDB, Step 11 pattern)
def test_step16_vault_artifact_buckets():
    import copy
    import uuid
    from unittest.mock import AsyncMock

    import auth_routes
    import auth_session
    import vault_store
    from auth_session import PERSONAL_DETAILS_KEYS
    from vault_store import (
        compute_completion,
        delete_artifact_item,
        derive_jd_title_company,
        sanitize_artifact_buckets,
        sanitize_vault_payload,
        upsert_saved_jd,
        upsert_saved_resume,
    )

    print("\n===== STEP 16: MASTER VAULT ARTIFACT BUCKETS (JD / RESUME / COVER LETTER) =====")

    # --- 1. Pure helper contracts (no DB)
    # 1a. Title/company derivation from the first line (deterministic, never invents).
    assert derive_jd_title_company("## Senior Data Analyst — Acme Corp\nWe are hiring…") == (
        "Senior Data Analyst", "Acme Corp"
    ), "Step 16 failed: em-dash derivation"
    assert derive_jd_title_company("Backend Engineer at Globex Inc.\nRemote role.") == (
        "Backend Engineer", "Globex Inc."
    ), "Step 16 failed: 'at' derivation"
    assert derive_jd_title_company("Data Analyst") == ("Data Analyst", ""), (
        "Step 16 failed: separator-less first line"
    )
    assert derive_jd_title_company("") == ("", ""), "Step 16 failed: empty text"

    # 1b. JD dedup + bump-to-top with a STABLE id + FIFO cap.
    items = []
    items = upsert_saved_jd(items, "JD one text", "One", "Alpha")
    items = upsert_saved_jd(items, "JD two text", "Two", "Beta")
    first_jd_id = items[1]["id"]
    assert len(items) == 2 and items[0]["title"] == "Two", "Step 16 failed: newest-first order"
    bumped = upsert_saved_jd(items, "  jd ONE   TEXT ", "", "")
    assert len(bumped) == 2 and bumped[0]["id"] == first_jd_id, (
        "Step 16 failed: duplicate JD created / bump lost the stable id"
    )
    assert bumped[0]["title"] == "One" and bumped[0]["company"] == "Alpha", (
        "Step 16 failed: bump overwrote title/company that were not re-provided"
    )
    fifo = []
    for i in range(11):
        fifo = upsert_saved_jd(fifo, f"JD number {i}", f"Title {i}", "")
    assert len(fifo) == 10, f"Step 16 failed: JD FIFO cap {len(fifo)} != 10"
    assert fifo[0]["title"] == "Title 10", "Step 16 failed: newest JD not at the front"
    assert all(item["title"] != "Title 0" for item in fifo), "Step 16 failed: oldest JD not dropped"

    # 1c. Resume save-or-update (case-insensitive label match) + FIFO cap.
    resumes = upsert_saved_resume([], "CV Alpha", "modern", {"firstname": "A"})
    resumes = upsert_saved_resume(resumes, "cv ALPHA", "classic", {"firstname": "B"})
    assert len(resumes) == 1 and resumes[0]["template"] == "classic", (
        "Step 16 failed: label-match resume update"
    )
    assert resumes[0]["resumeData"]["firstname"] == "B", "Step 16 failed: resumeData not refreshed"
    for i in range(11):
        resumes = upsert_saved_resume(resumes, f"CV {i}", "classic", {"n": i})
    assert len(resumes) == 10 and resumes[0]["label"] == "CV 10", (
        "Step 16 failed: resume FIFO cap/order"
    )

    # 1d. Deletion by item id.
    remaining, deleted = delete_artifact_item(resumes, resumes[0]["id"])
    assert deleted and len(remaining) == 9, "Step 16 failed: delete by id"
    _, deleted_again = delete_artifact_item(remaining, "no-such-id")
    assert not deleted_again and len(remaining) == 9, "Step 16 failed: unknown-id delete"

    # 1e. sanitize_artifact_buckets: deterministic [:10] cap + strict shapes.
    buckets = sanitize_artifact_buckets({
        "savedJDs": [{"id": "not-a-uuid", "text": "x", "bogus": 1}] * 12,
        "savedResumes": [{"label": "L", "template": "", "resumeData": "not-a-dict"}],
        "savedCoverLetters": "not-a-list",
    })
    assert len(buckets["savedJDs"]) == 10, "Step 16 failed: bucket cap"
    assert "bogus" not in buckets["savedJDs"][0], "Step 16 failed: unknown keys kept"
    uuid.UUID(buckets["savedJDs"][0]["id"])  # valid UUID minted for the invalid id
    assert buckets["savedResumes"][0]["template"] == "classic", "Step 16 failed: template default"
    assert buckets["savedResumes"][0]["resumeData"] == {}, "Step 16 failed: resumeData dict guard"
    assert buckets["savedCoverLetters"] == [], "Step 16 failed: non-list bucket guard"

    # 1f. Completion + 7-section contract INVARIANCE (buckets never leak in).
    full_profile = sanitize_vault_payload({
        "personalDetails": {key: f"value-{i}" for i, key in enumerate(PERSONAL_DETAILS_KEYS)},
        "education": [{"organisation": "IIT"}],
        "experiences": [{"jobtitle": "SWE"}],
        "projects": [{"projecttitle": "P"}],
        "technicalSkills": [{"category": "L", "skillList": ["python"]}],
        "responsibilities": [{"position": "Lead"}],
        "achievements": [{"achtitle": "A"}],
    })
    assert set(full_profile.keys()) == {
        "personalDetails", "education", "experiences", "projects",
        "technicalSkills", "responsibilities", "achievements",
    }, "Step 16 failed: sanitize_vault_payload contract changed"
    assert compute_completion(full_profile) == 100, "Step 16 failed: full profile != 100%"
    with_buckets = {**full_profile, **sanitize_artifact_buckets(buckets)}
    assert compute_completion(with_buckets) == 100, (
        "Step 16 failed: artifact buckets changed the completion percentage"
    )

    # --- 2. HTTP contract (fake MongoDB + mocked Google verify — Step 11 pattern)
    google_payload = {
        "sub": "google-sub-ada-artifacts", "email": "ada@example.com",
        "given_name": "Ada", "family_name": "Lovelace", "name": "Ada Lovelace", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        fake_doc_store[uid] = {**doc, **copy.deepcopy(update.get("$set", {}))}
        return MagicMock(modified_count=1)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    client = TestClient(app)

    # Unauthenticated contract: 401 on every artifact endpoint (no cookie).
    assert client.post("/api/vault/artifacts/jd", json={"text": "x"}).status_code == 401, (
        "Step 16 failed: unauthenticated JD save not 401"
    )
    assert client.post("/api/vault/artifacts/resume", json={"resumeData": {"a": 1}}).status_code == 401, (
        "Step 16 failed: unauthenticated resume save not 401"
    )
    assert client.delete("/api/vault/artifacts/jd/whatever").status_code == 401, (
        "Step 16 failed: unauthenticated delete not 401"
    )

    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login.status_code == 200, f"Step 16 failed: login {login.status_code}: {login.text}"

        # 2a. JD save (explicit title/company) + auto-derivation when omitted.
        jd_url = "/api/vault/artifacts/jd"
        saved = client.post(jd_url, json={
            "text": "Senior Data Analyst — Acme Corp\nPython + SQL role.",
            "title": "Senior Data Analyst", "company": "Acme Corp",
        })
        assert saved.status_code == 200, f"Step 16 failed: JD save {saved.status_code}: {saved.text}"
        jds = saved.json()["savedJDs"]
        assert len(jds) == 1 and jds[0]["title"] == "Senior Data Analyst" and jds[0]["company"] == "Acme Corp", (
            "Step 16 failed: JD save shape"
        )
        first_jd_id = jds[0]["id"]

        derived = client.post(jd_url, json={"text": "## Backend Engineer at Globex Inc.\nRemote."})
        assert derived.status_code == 200, f"Step 16 failed: derived JD save {derived.status_code}"
        derived_jds = derived.json()["savedJDs"]
        assert len(derived_jds) == 2, "Step 16 failed: second JD not appended"
        assert derived_jds[0]["title"] == "Backend Engineer" and derived_jds[0]["company"] == "Globex Inc.", (
            f"Step 16 failed: auto-derived title/company: {derived_jds[0]}"
        )

        # 2b. Identical text (case/whitespace variant) BUMPS — stable id, no duplicate.
        bumped = client.post(jd_url, json={"text": "  senior DATA   analyst — acme CORP\nPython + SQL role.  "})
        assert bumped.status_code == 200, f"Step 16 failed: JD bump {bumped.status_code}"
        bumped_jds = bumped.json()["savedJDs"]
        assert len(bumped_jds) == 2, "Step 16 failed: duplicate JD created over HTTP"
        assert bumped_jds[0]["id"] == first_jd_id, "Step 16 failed: HTTP bump lost the stable id"

        # 2c. FIFO cap over HTTP: 12 distinct saves → 10, newest first.
        for i in range(12):
            client.post(jd_url, json={"text": f"HTTP JD number {i} for FIFO testing {i}"})
        jds = client.get("/api/vault").json()["vault"]["savedJDs"]
        assert len(jds) == 10, f"Step 16 failed: HTTP FIFO cap {len(jds)} != 10"
        assert jds[0]["title"].startswith("HTTP JD number 11"), "Step 16 failed: newest JD not first"

        # 2d. Blank JD text → 400.
        assert client.post(jd_url, json={"text": "   "}).status_code == 400, (
            "Step 16 failed: blank JD text not rejected"
        )

        # 2e. Resume save / label-update / FIFO / 400.
        resume_url = "/api/vault/artifacts/resume"
        r1 = client.post(resume_url, json={
            "label": "CV Alpha", "template": "modern",
            "resumeData": {"firstname": "Ada", "lastname": "Lovelace"},
        })
        assert r1.status_code == 200, f"Step 16 failed: resume save {r1.status_code}: {r1.text}"
        assert len(r1.json()["savedResumes"]) == 1, "Step 16 failed: resume count"
        r2 = client.post(resume_url, json={
            "label": "cv alpha", "template": "classic", "resumeData": {"firstname": "Ada V2"},
        })
        assert r2.status_code == 200, f"Step 16 failed: resume update {r2.status_code}"
        resumes = r2.json()["savedResumes"]
        assert len(resumes) == 1 and resumes[0]["template"] == "classic", (
            "Step 16 failed: HTTP label-match resume update"
        )
        assert resumes[0]["resumeData"]["firstname"] == "Ada V2", (
            "Step 16 failed: HTTP resumeData not refreshed"
        )
        for i in range(11):
            client.post(resume_url, json={
                "label": f"Snapshot {i}", "template": "minimal", "resumeData": {"n": i},
            })
        resumed = client.get("/api/vault").json()["vault"]["savedResumes"]
        assert len(resumed) == 10 and resumed[0]["label"] == "Snapshot 10", (
            "Step 16 failed: HTTP resume FIFO cap/order"
        )
        assert client.post(resume_url, json={"label": "Empty", "resumeData": {}}).status_code == 400, (
            "Step 16 failed: empty resumeData not rejected"
        )

        # 2f. Cover letter save + blank-content 400.
        cl = client.post("/api/vault/artifacts/cover-letter", json={
            "title": "Letter", "company": "Acme", "role": "Analyst",
            "content": "Dear Hiring Manager…",
        })
        assert cl.status_code == 200 and len(cl.json()["savedCoverLetters"]) == 1, (
            "Step 16 failed: cover-letter save"
        )
        assert client.post("/api/vault/artifacts/cover-letter", json={"content": "  "}).status_code == 400, (
            "Step 16 failed: blank cover-letter not rejected"
        )

        # 2g. DELETE contract: unknown bucket 400, unknown id 404, valid deletes 200.
        target_id = cl.json()["savedCoverLetters"][0]["id"]
        assert client.delete("/api/vault/artifacts/banana/whatever").status_code == 400, (
            "Step 16 failed: unknown bucket not 400"
        )
        assert client.delete("/api/vault/artifacts/cover-letter/no-such-id").status_code == 404, (
            "Step 16 failed: unknown id not 404"
        )
        deleted = client.delete(f"/api/vault/artifacts/cover-letter/{target_id}")
        assert deleted.status_code == 200, f"Step 16 failed: delete {deleted.status_code}"
        del_body = deleted.json()
        assert del_body["bucket"] == "cover-letter" and del_body["deletedId"] == target_id, (
            "Step 16 failed: delete response shape"
        )
        assert del_body["savedCoverLetters"] == [] and del_body["savedResumes"] == [] and del_body["savedJDs"] == [], (
            "Step 16 failed: only the matching bucket key should be populated"
        )
        jd_target = client.get("/api/vault").json()["vault"]["savedJDs"][0]["id"]
        jd_deleted = client.delete(f"/api/vault/artifacts/jd/{jd_target}")
        assert jd_deleted.status_code == 200 and len(jd_deleted.json()["savedJDs"]) == 9, (
            "Step 16 failed: JD delete"
        )

        # 2h. GET contract: the ten keys (7 core sections + 3 artifact buckets)
        # are all present — the stored document's user_id/updated_at meta keys
        # ride along exactly as they always did (pre-existing behavior).
        vault_get = client.get("/api/vault").json()
        vault_keys = set(vault_get["vault"].keys())
        assert {
            "personalDetails", "education", "experiences", "projects",
            "technicalSkills", "responsibilities", "achievements",
            "savedJDs", "savedResumes", "savedCoverLetters",
        } <= vault_keys, f"Step 16 failed: GET vault keys: {sorted(vault_keys)}"
        put = client.put("/api/vault", json={
            "personalDetails": {key: f"v{i}" for i, key in enumerate(PERSONAL_DETAILS_KEYS)},
            "education": [{"organisation": "IIT"}],
            "experiences": [{"jobtitle": "SWE"}],
            "projects": [{"projecttitle": "P"}],
            "technicalSkills": [{"category": "L", "skillList": ["python"]}],
            # Phase 1 — content-carrying POR entries need mandatory ISO dates.
            "responsibilities": [
                {"position": "Lead", "startDate": "2024-01-01", "endDate": "2024-06-30"}
            ],
            "achievements": [{"achtitle": "A"}],
        })
        assert put.status_code == 200, f"Step 16 failed: profile PUT {put.status_code}: {put.text}"
        assert put.json()["completion"] == 100, (
            f"Step 16 failed: completion {put.json()['completion']} != 100 with artifacts present"
        )
        put_vault = put.json()["vault"]
        assert len(put_vault["savedJDs"]) == 9 and len(put_vault["savedResumes"]) == 10, (
            "Step 16 failed: profile PUT wiped the artifact buckets"
        )

    print("helpers: derive OK | bump-stable-id OK | FIFO caps OK | delete-by-id OK | sanitize caps OK")
    print(f"completion invariance: full profile → {compute_completion(full_profile)}% with AND without "
          "artifacts | sanitize contract still exactly 7 keys")
    print("HTTP: 401 unauth OK | JD save/derive/bump/FIFO/400 OK | resume save/update/FIFO/400 OK | "
          "cover-letter OK | DELETE 400/404/200 OK")
    print(f"GET vault keys: {sorted(vault_get['vault'].keys())}")
    print(f"PUT preserves buckets: JDs={len(put_vault['savedJDs'])} resumes={len(put_vault['savedResumes'])} | "
          f"completion={put.json()['completion']}")


test_step16_vault_artifact_buckets()
## Step 17: FINAL v2.1 — refine-entry mode matrix: experiences/projects accept
##          brief | detailed | moderate (alias) | technical | plain_clear;
##          PoR/achievements accept enhance_oneliner ONLY; education + skills
##          sections are REJECTED with 422; dedicated technical/plain_clear
##          prompts + the same zero-hallucination guardrails across all modes.
def test_step17_refine_mode_matrix():
    # pipeline.* instance — the SAME module the app's resume_routes endpoint calls.
    import pipeline.step9_entryRefiner as step9
    from auth_vault_schemas import ENTRY_SECTION_MODES, EntryRefineRequest

    print("\n===== STEP 17: REFINE MODE MATRIX (FINAL v2.1) =====")

    # --- 1. Schema matrix: the four surviving sections + their exact pairings.
    assert set(ENTRY_SECTION_MODES) == {
        "experiences", "projects", "positionsOfResponsibility", "achievements",
    }, f"Step 17 failed: ENTRY_SECTION_MODES sections: {sorted(ENTRY_SECTION_MODES)}"
    assert ENTRY_SECTION_MODES["experiences"] == (
        "brief", "detailed", "moderate", "technical", "plain_clear"
    ), f"Step 17 failed: experiences modes: {ENTRY_SECTION_MODES['experiences']}"
    assert ENTRY_SECTION_MODES["projects"] == ENTRY_SECTION_MODES["experiences"], (
        "Step 17 failed: projects modes differ from experiences"
    )
    assert ENTRY_SECTION_MODES["positionsOfResponsibility"] == ("enhance_oneliner",)
    assert ENTRY_SECTION_MODES["achievements"] == ("enhance_oneliner",)

    # Every valid pairing constructs cleanly …
    for section, mode in (
        ("experiences", "brief"), ("experiences", "detailed"), ("experiences", "moderate"),
        ("experiences", "technical"), ("experiences", "plain_clear"),
        ("projects", "brief"), ("projects", "detailed"), ("projects", "moderate"),
        ("projects", "technical"), ("projects", "plain_clear"),
        ("positionsOfResponsibility", "enhance_oneliner"),
        ("achievements", "enhance_oneliner"),
    ):
        EntryRefineRequest(section=section, mode=mode, entry={"x": "1"})  # must not raise
    # … and every invalid pairing (or removed section / unknown mode) raises.
    for section, mode in (
        ("education", "detailed"), ("education", "brief"),             # removed sections
        ("skills", "enhance_oneliner"), ("skills", "brief"),           # removed sections
        ("experiences", "enhance_oneliner"),                           # pairing 422
        ("projects", "plain"),                                         # typo mode → Literal
        ("positionsOfResponsibility", "technical"),                    # pairing 422
        ("positionsOfResponsibility", "plain_clear"),                  # pairing 422
        ("achievements", "detailed"),                                  # pairing 422
        ("experiences", "spicy"),                                      # unknown mode
    ):
        try:
            EntryRefineRequest(section=section, mode=mode, entry={"x": "1"})
            raise AssertionError(f"Step 17 failed: {section}+{mode} not rejected")
        except ValidationError:
            pass

    # --- 2. HTTP: removed sections 422 even with a fully valid entry.
    http = TestClient(app)
    url = "/api/resume/refine-entry"
    edu = http.post(url, json={
        "section": "education", "mode": "detailed",
        "entry": {"organisation": "IIT", "degree": "B.Tech", "edudescription": "B.Tech CSE."},
    })
    assert edu.status_code == 422, f"Step 17 failed: education not 422 (got {edu.status_code})"
    skills = http.post(url, json={
        "section": "skills", "mode": "enhance_oneliner",
        "entry": {"category": "Languages", "skillList": ["python"]},
    })
    assert skills.status_code == 422, f"Step 17 failed: skills not 422 (got {skills.status_code})"

    # --- 3. technical mode (experiences): dedicated prompt + guardrails intact.
    exp_entry = {
        "jobtitle": "Data Engineer", "employer": "Acme", "startDate": "2024-01-01",
        "endDate": "Present", "isCurrent": True,
        "jobdescription": "Led data platform migration. Automated pipelines with Python. Improved retention.",
    }
    tech_client = MagicMock()
    tech_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "refinedEntry": {
                "jobdescription": (
                    "– Architected the data-platform migration end to end.\n"
                    "– Automated 12 ingestion pipelines with Python.\n"
                    "– Cut manual reporting effort by 99%."  # fabricated percent → must strip
                ),
            }
        })
    )
    with patch.object(step9, "_create_nim_client", return_value=tech_client):
        tech_ok = http.post(url, json={"section": "experiences", "mode": "technical", "entry": exp_entry})
    assert tech_ok.status_code == 200, f"Step 17 failed: technical status {tech_ok.status_code}: {tech_ok.text}"
    tech_body = tech_ok.json()
    tech_refined = tech_body["refinedEntry"]
    assert tech_refined["jobtitle"] == "Data Engineer" and tech_refined["employer"] == "Acme", (
        "Step 17 failed: technical-mode passthrough broken"
    )
    assert "99" not in tech_refined["jobdescription"], (
        f"Step 17 failed: fabricated percent survived technical mode: {tech_refined['jobdescription']}"
    )
    assert any("99%" in w for w in tech_body["warnings"]), (
        "Step 17 failed: technical percent-strip warning missing"
    )
    assert any("'12'" in w for w in tech_body["warnings"]), (
        "Step 17 failed: technical new-metric flag missing"
    )
    # The dedicated technical prompt must have been sent (architecture/methodology
    # emphasis + the zero-hallucinated-skills rule).
    tech_messages = tech_client.chat.completions.create.call_args.kwargs["messages"]
    tech_user_prompt = tech_messages[1]["content"]
    assert "TASK (technical)" in tech_user_prompt and "architecture" in tech_user_prompt.lower(), (
        "Step 17 failed: technical task rule not in the prompt"
    )
    assert "NEVER add tools" in tech_user_prompt, (
        "Step 17 failed: technical no-new-tools rule not in the prompt"
    )

    # --- 4. plain_clear mode (projects): dedicated prompt + skill-stack guard.
    projects_entry = {
        "projecttitle": "P",
        "projectdescription": "Built an ETL pipeline with Python.",
        "skillstack": ["Python", "MySQL"],
    }
    plain_client = MagicMock()
    plain_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({
            "refinedEntry": {
                "projectdescription": "– Built an automated data pipeline using Python.",
                "skillstack": ["Python", "MySQL", "Terraform"],  # Terraform ∉ original → strip
            }
        })
    )
    with patch.object(step9, "_create_nim_client", return_value=plain_client):
        plain_ok = http.post(url, json={"section": "projects", "mode": "plain_clear", "entry": projects_entry})
    assert plain_ok.status_code == 200, f"Step 17 failed: plain_clear status {plain_ok.status_code}: {plain_ok.text}"
    plain_body = plain_ok.json()
    assert plain_body["refinedEntry"]["skillstack"] == ["Python", "MySQL"], (
        f"Step 17 failed: plain_clear skill-stack guard: {plain_body['refinedEntry']['skillstack']}"
    )
    assert any("Terraform" in w for w in plain_body["warnings"]), (
        "Step 17 failed: plain_clear out-of-stack skill warning missing"
    )
    plain_messages = plain_client.chat.completions.create.call_args.kwargs["messages"]
    plain_user_prompt = plain_messages[1]["content"]
    assert "TASK (plain_clear)" in plain_user_prompt and "jargon" in plain_user_prompt.lower(), (
        "Step 17 failed: plain_clear task rule not in the prompt"
    )
    assert "accessible" in plain_user_prompt.lower(), (
        "Step 17 failed: plain_clear accessibility rule not in the prompt"
    )

    # --- 5. moderate alias (backward compat) + brief on projects: 200 flows.
    alias_client = MagicMock()
    alias_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"jobdescription": "– Led the platform migration."}})
    )
    with patch.object(step9, "_create_nim_client", return_value=alias_client):
        alias_ok = http.post(url, json={"section": "experiences", "mode": "moderate", "entry": exp_entry})
    assert alias_ok.status_code == 200, f"Step 17 failed: moderate alias status {alias_ok.status_code}"
    assert "TASK (moderate)" in alias_client.chat.completions.create.call_args.kwargs["messages"][1]["content"], (
        "Step 17 failed: moderate alias task rule not in the prompt"
    )
    brief_client = MagicMock()
    brief_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"projectdescription": "– Built an ETL pipeline in Python."}})
    )
    with patch.object(step9, "_create_nim_client", return_value=brief_client):
        brief_ok = http.post(url, json={"section": "projects", "mode": "brief", "entry": projects_entry})
    assert brief_ok.status_code == 200, f"Step 17 failed: brief status {brief_ok.status_code}"
    assert "TASK (brief)" in brief_client.chat.completions.create.call_args.kwargs["messages"][1]["content"], (
        "Step 17 failed: brief task rule not in the prompt"
    )

    # --- 6. enhance_oneliner 200 flow still intact (achievements, mocked NIM).
    ach_client = MagicMock()
    ach_client.chat.completions.create.return_value = _fake_completion(
        json.dumps({"refinedEntry": {"achdesc": "– Won the national hackathon finals."}})
    )
    with patch.object(step9, "_create_nim_client", return_value=ach_client):
        ach_ok = http.post(url, json={
            "section": "achievements", "mode": "enhance_oneliner",
            "entry": {"achtitle": "Hackathon", "achdesc": "Won the national hackathon."},
        })
    assert ach_ok.status_code == 200, f"Step 17 failed: achievements enhance_oneliner {ach_ok.status_code}"
    assert ach_ok.json()["refinedEntry"]["achtitle"] == "Hackathon", (
        "Step 17 failed: achievements passthrough broken"
    )
    assert "TASK (enhance_oneliner)" in ach_client.chat.completions.create.call_args.kwargs["messages"][1]["content"], (
        "Step 17 failed: enhance_oneliner task rule not in the prompt"
    )

    print("matrix: 4 sections × exact pairings OK | valid 12/12 construct | invalid 9/9 reject")
    print("HTTP: education/skills 422 OK | technical+plain_clear 200 with dedicated prompts OK | "
          "moderate alias + brief OK | guardrails (percent-strip/metric-flag/skill-stack) intact")


test_step17_refine_mode_matrix()


# ===========================================================================
# Step 18 (Phase 3A): Sandhaan — skillBags on vault save, master skill
# library, seeded-fallback job search, spam dedupe, Karman match % and
# one-click save-to-JD-storage. Fully offline: fake motor DB (Step 16
# pattern) + the _adzuna_search_page network seam + empty ADZUNA_* env.
# ===========================================================================
def test_step18_sandhaan_phase3a():
    import asyncio
    import copy
    import os
    import uuid
    from unittest.mock import AsyncMock

    import auth_routes
    import auth_session
    import sandhaan_routes
    import vault_store
    from auth_session import PERSONAL_DETAILS_KEYS
    from pipeline import sandhaan_engine
    from pipeline.sandhaan_engine import (
        SEED_JOBS,
        aggregate_profile_skills,
        apply_job_filters,
        compute_skill_bags,
        expand_search_query,
        extract_canonical_skills_from_text,
        normalize_skill_tags,
        prune_job_listings,
        score_job_match,
        search_skill_library,
    )
    from sandhaan_schemas import SandhaanSearchRequest

    # Phase 3B fixture (one line, necessary): the real .env now carries a live
    # JOOBLE_API_KEY, and Step 18's provider assertions expect the seeded
    # fallback with NO network calls. Step 19 controls the Jooble env itself
    # via patch.dict (which always restores), so this stays scoped to Step 18.
    os.environ["JOOBLE_API_KEY"] = ""

    print("\n===== STEP 18: SANDHAAN PHASE 3A (SKILL BAGS / LIBRARY / SEARCH / SAVE-JD) =====")

    # --- 1. Zero-hallucination canonical scan -------------------------------
    scanned = extract_canonical_skills_from_text(
        "Built REST APIs with FastAPI and MongoDB, deployed on AWS using Docker. "
        "Go above and beyond the next rest of the team."
    )
    assert scanned == ["AWS", "Docker", "FastAPI", "MongoDB", "REST API"], (
        f"Step 18 failed: canonical scan / prose-homograph guard: {scanned}"
    )
    assert "REST API" in extract_canonical_skills_from_text("worked with REST APIs daily"), (
        "Step 18 failed: 'REST APIs' plural phrase not mapped to REST API"
    )

    # --- 2. Per-entry skillBags extraction (the four narrative sections) ----
    exp_id, proj_id, por_id, ach_id = (str(uuid.uuid4()) for _ in range(4))
    sample_vault = {
        "personalDetails": {key: f"value-{i}" for i, key in enumerate(PERSONAL_DETAILS_KEYS)},
        "experiences": [{
            "vault_id": exp_id, "jobtitle": "Backend Developer", "employer": "Acme",
            "jobdescription": "Built REST APIs with FastAPI and MongoDB, deployed on AWS with Docker.",
        }],
        "projects": [{
            "vault_id": proj_id, "projecttitle": "Chat App",
            "skillstack": ["mysql", "power bi"],
            "projectdescription": "Realtime chat with Node.js and Redis.",
        }],
        "responsibilities": [{
            "vault_id": por_id, "position": "Tech Lead", "organisation": "Coding Club",
            "posdescription": "Organised hackathons using Git and GitHub.",
        }],
        "achievements": [{
            "vault_id": ach_id, "achtitle": "Hackathon Winner",
            "achdesc": "Built a prototype on TensorFlow.",
        }],
        "technicalSkills": [{"category": "Languages", "skillList": ["python", "sql"]}],
    }
    bags = compute_skill_bags(sample_vault)
    assert bags.get(exp_id) == ["AWS", "Docker", "FastAPI", "MongoDB", "REST API"], (
        f"Step 18 failed: experiences bag: {bags.get(exp_id)}"
    )
    assert bags.get(proj_id) == ["MySQL", "Node.js", "Power BI", "Redis"], (
        f"Step 18 failed: projects bag (skillstack + text scan): {bags.get(proj_id)}"
    )
    assert bags.get(por_id) == ["Git", "GitHub"], f"Step 18 failed: POR bag: {bags.get(por_id)}"
    assert bags.get(ach_id) == ["TensorFlow"], f"Step 18 failed: achievements bag: {bags.get(ach_id)}"
    assert all(bag == sorted(bag, key=str.lower) for bag in bags.values()), (
        "Step 18 failed: skill bags not sorted"
    )
    aggregated = aggregate_profile_skills({**sample_vault, "skillBags": bags})
    aggregated_lower = {s.lower() for s in aggregated}
    assert {"python", "sql", "fastapi"} <= aggregated_lower, (
        f"Step 18 failed: aggregate missing technicalSkills or bag skills: {aggregated}"
    )
    assert len(aggregated) == len(aggregated_lower), (
        "Step 18 failed: aggregate not deduplicated"
    )

    # --- 3. Master skill library + normalization -----------------------------
    assert "Power BI" in search_skill_library("pow"), "Step 18 failed: prefix search 'pow'"
    assert "Node.js" in search_skill_library("nodejs"), "Step 18 failed: 'nodejs' -> Node.js"
    assert "Tailwind CSS" in search_skill_library("tailwind"), "Step 18 failed: 'tailwind'"
    top = search_skill_library("", 5)
    assert len(top) == 5 and top == sorted(top, key=str.lower), (
        "Step 18 failed: empty-query library not alphabetical/capped"
    )
    assert normalize_skill_tags(["python, java", "fastAPI", "FASTAPI", "power bi"]) == [
        "Python", "Java", "FastAPI", "Power BI",
    ], "Step 18 failed: tag normalization"

    # --- 4. Query expansion ---------------------------------------------------
    react_tokens = expand_search_query("React Dev", [])
    assert "React" in react_tokens and "Frontend" in react_tokens, (
        f"Step 18 failed: react dev expansion: {react_tokens}"
    )
    assert expand_search_query("", ["Python", "React"]) == ["Python", "React"], (
        "Step 18 failed: blank-query active-skill blending"
    )

    # --- 5. Seeded fallback dataset sanity (25+, clean, realistic) -------------
    assert len(SEED_JOBS) >= 25, f"Step 18 failed: only {len(SEED_JOBS)} seeded jobs"
    locations = " | ".join(job["location"] for job in SEED_JOBS)
    for city in ("Bengaluru", "Hyderabad", "Pune", "Mumbai", "Delhi NCR", "Remote"):
        assert city in locations, f"Step 18 failed: seeded dataset missing {city}"
    job_types = {job["jobType"] for job in SEED_JOBS}
    assert "Internship" in job_types and "Full-time" in job_types, (
        "Step 18 failed: seeded dataset missing internship/full-time coverage"
    )
    for job in SEED_JOBS:
        assert job["company"] and job["title"] and job["description"], (
            f"Step 18 failed: incomplete seed listing {job['id']}"
        )
        assert job["source"] == "seeded_fallback", "Step 18 failed: seed source flag"
        assert job["salaryDisplay"].startswith("₹") and "L" in job["salaryDisplay"], (
            f"Step 18 failed: seed salary display {job['salaryDisplay']}"
        )
        assert job["postedAt"], "Step 18 failed: seed postedAt timestamp"

    # --- 6. Spam & duplicate pruning ------------------------------------------
    synthetic = [
        {"id": "1", "title": "SDE", "company": "Acme", "location": "Pune",
         "description": "Python role", "postedDaysAgo": 2, "source": "x"},
        {"id": "2", "title": "sde", "company": "ACME", "location": "Pune",
         "description": "Python role", "postedDaysAgo": 1, "source": "x"},
        {"id": "3", "title": "Work", "company": "", "location": "Pune",
         "description": "Python", "postedDaysAgo": 1, "source": "x"},
        {"id": "4", "title": "Job", "company": "SpamCo", "location": "Pune",
         "description": "Earn money online via telegram", "postedDaysAgo": 1, "source": "x"},
        {"id": "5", "title": "Old", "company": "OldCo", "location": "Pune",
         "description": "Java", "postedDaysAgo": 120, "source": "x"},
        {"id": "6", "title": "Good", "company": "GoodCo", "location": "Pune",
         "description": "Java and SQL", "postedDaysAgo": 3, "source": "x"},
    ]
    pruned = prune_job_listings(synthetic)
    assert [job["id"] for job in pruned] == ["1", "6"], (
        f"Step 18 failed: pruning kept {[job['id'] for job in pruned]} (want ['1','6'])"
    )
    assert len(prune_job_listings(SEED_JOBS)) == len(SEED_JOBS), (
        "Step 18 failed: seeded dataset itself is not spam/duplicate-free"
    )

    # --- 7. Karman match scoring + sourceVaultEntries --------------------------
    karman_job = {
        "title": "Backend Engineer",
        "description": "Python, FastAPI, MongoDB, Docker, AWS",
    }
    partial = score_job_match(
        karman_job, ["Python", "FastAPI", "MongoDB"],
        {exp_id: ["AWS", "Docker", "FastAPI", "MongoDB", "REST API"]},
        {exp_id: "Backend Developer"},
    )
    assert partial["matchScore"] == 60, f"Step 18 failed: matchScore {partial['matchScore']} != 60"
    assert set(partial["matchedSkills"]) == {"Python", "FastAPI", "MongoDB"}, (
        f"Step 18 failed: matchedSkills {partial['matchedSkills']}"
    )
    assert "Docker" in partial["missingSkills"] and "AWS" in partial["missingSkills"], (
        "Step 18 failed: missingSkills incomplete"
    )
    assert partial["sourceVaultEntries"] == [exp_id], (
        f"Step 18 failed: sourceVaultEntries {partial['sourceVaultEntries']}"
    )
    assert partial["sourceVaultEntryLabels"] == ["Backend Developer"], (
        "Step 18 failed: sourceVaultEntryLabels"
    )
    full = score_job_match(karman_job, ["Python", "FastAPI", "MongoDB", "Docker", "AWS"])
    assert full["matchScore"] == 100 and full["missingSkills"] == [], (
        "Step 18 failed: full-coverage matchScore"
    )

    # --- 8. minMatchScore (80%+) filtering + salaryMinLpa filter ---------------
    four_of_five = {
        "title": "Backend Engineer",
        "description": "Python, FastAPI, MongoDB, Docker, AWS",
        "matchScore": 80, "salaryMaxLpa": 10.0, "postedDaysAgo": 1,
        "experienceLevel": "mid", "workMode": "Hybrid", "jobType": "Full-time",
        "location": "Pune",
    }
    three_of_five = {**four_of_five, "matchScore": 60}
    toggle_on = SandhaanSearchRequest(minMatchScore=80)
    kept = apply_job_filters([four_of_five, three_of_five], toggle_on)
    assert len(kept) == 1 and kept[0]["matchScore"] == 80, (
        "Step 18 failed: 80%+ toggle did not filter the 60% job"
    )
    salary_jobs = apply_job_filters(
        [{"salaryMaxLpa": 60.0}, {"salaryMaxLpa": 20.0}, {"salaryMaxLpa": 55.0}],
        SandhaanSearchRequest(salaryMinLpa=40),
    )
    assert len(salary_jobs) == 2, "Step 18 failed: salaryMinLpa filter"

    # --- 9. Adzuna provider seam: missing keys / upstream failure -> seeds -----
    with patch.dict(os.environ, {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": "", "ADZUNA_COUNTRY": "in"}):
        assert sandhaan_engine.adzuna_configured() is False, (
            "Step 18 failed: adzuna_configured with empty keys"
        )
        jobs, provider = asyncio.run(sandhaan_engine.fetch_job_listings(what="react"))
        assert provider == "seeded_fallback" and len(jobs) == len(SEED_JOBS), (
            "Step 18 failed: unconfigured provider did not fall back to seeds"
        )
    with patch.dict(os.environ, {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key",
                                 "ADZUNA_COUNTRY": "in"}):
        assert sandhaan_engine.adzuna_configured() is True, (
            "Step 18 failed: adzuna_configured with both keys"
        )
        # Upstream failure (rate limit / error / None) -> seamless seed fallback.
        with patch.object(sandhaan_engine, "_adzuna_search_page",
                          new=AsyncMock(return_value=None)):
            jobs, provider = asyncio.run(sandhaan_engine.fetch_job_listings(what="react"))
            assert provider == "seeded_fallback" and jobs, (
                "Step 18 failed: upstream failure did not fall back to seeds"
            )
        # Healthy upstream -> normalized Adzuna cards.
        fake_adzuna = [{
            "id": "az-1", "title": "React Developer",
            "company": {"display_name": "Acme Corp"},
            "location": {"display_name": "Bengaluru"},
            "description": "React and TypeScript role with REST APIs.",
            "salary_min": 800000, "salary_max": 1400000,
            "created": "2026-12-18T00:00:00Z", "contract_time": "full_time",
        }]
        normalized = [sandhaan_engine._normalize_adzuna_job(item) for item in fake_adzuna]
        with patch.object(sandhaan_engine, "_adzuna_search_page",
                          new=AsyncMock(return_value=normalized)):
            jobs, provider = asyncio.run(sandhaan_engine.fetch_job_listings(what="react"))
            assert provider == "adzuna" and len(jobs) == 1, "Step 18 failed: adzuna provider"
            card = jobs[0]
            assert card["source"] == "adzuna" and card["company"] == "Acme Corp", (
                "Step 18 failed: adzuna normalization"
            )
            assert card["salaryMinLpa"] == 8.0 and card["salaryMaxLpa"] == 14.0, (
                f"Step 18 failed: adzuna LPA conversion {card}"
            )
            assert card["jobType"] == "Full-time", "Step 18 failed: adzuna jobType mapping"

    # --- 10. HTTP contract (fake MongoDB + mocked Google verify — Step 16 pattern)
    google_payload = {
        "sub": "google-sub-ada-sandhaan", "email": "ada@example.com",
        "given_name": "Ada", "family_name": "Lovelace", "name": "Ada Lovelace", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        fake_doc_store[uid] = {**doc, **copy.deepcopy(update.get("$set", {}))}
        return MagicMock(modified_count=1)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    guest = TestClient(app)  # no session cookie — the guest search surface.
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(sandhaan_routes, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        # 10a. Guest gates: search works, profile-skills / save-jd are 401.
        guest_search = guest.post("/api/sandhaan/search", json={"query": "react"})
        assert guest_search.status_code == 200, (
            f"Step 18 failed: guest search {guest_search.status_code}: {guest_search.text}"
        )
        guest_body = guest_search.json()
        assert guest_body["provider"] == "seeded_fallback" and guest_body["jobs"], (
            "Step 18 failed: guest search shape"
        )
        assert all(job["source"] == "seeded_fallback" for job in guest_body["jobs"]), (
            "Step 18 failed: guest search source flag"
        )
        assert all(job["sourceVaultEntries"] == [] for job in guest_body["jobs"]), (
            "Step 18 failed: guest search leaked vault context"
        )
        assert guest.get("/api/sandhaan/profile-skills").status_code == 401, (
            "Step 18 failed: unauthenticated profile-skills not 401"
        )
        assert guest.post("/api/sandhaan/save-jd", json={"job": {"title": "X"}}).status_code == 401, (
            "Step 18 failed: unauthenticated save-jd not 401"
        )
        # 10b. Public skill library + normalize endpoints (no auth needed).
        lib = guest.get("/api/skills/library", params={"q": "react"})
        assert lib.status_code == 200 and "React" in lib.json()["results"], (
            f"Step 18 failed: skill library {lib.status_code}: {lib.text}"
        )
        lib_capped = guest.get("/api/skills/library", params={"q": "", "limit": 5})
        assert len(lib_capped.json()["results"]) == 5, "Step 18 failed: library limit"
        norm = guest.post("/api/skills/normalize",
                          json={"tags": ["python, java", "fastAPI", "FASTAPI"]})
        assert norm.status_code == 200 and norm.json()["tags"] == ["Python", "Java", "FastAPI"], (
            f"Step 18 failed: normalize endpoint {norm.status_code}: {norm.text}"
        )

        client_login = TestClient(app)
        login_res = client_login.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login_res.status_code == 200, f"Step 18 failed: login {login_res.status_code}"

        # 10c. PUT /api/vault auto-generates the hidden skillBags map — and a
        # client-injected skillBags/profileSkills is DROPPED (server recomputes).
        put_body = {
            "personalDetails": {key: f"value-{i}" for i, key in enumerate(PERSONAL_DETAILS_KEYS)},
            "education": [{
                "vault_id": str(uuid.uuid4()), "organisation": "IIT", "degree": "B.Tech",
                "edudescription": "B.Tech CSE.",
            }],
            "experiences": [{
                "vault_id": exp_id, "jobtitle": "Backend Developer", "employer": "Acme",
                "jobdescription": "Built REST APIs with FastAPI and MongoDB, deployed on AWS with Docker.",
            }],
            "projects": [{
                "vault_id": proj_id, "projecttitle": "Chat App",
                "skillstack": ["mysql", "power bi"],
                "projectdescription": "Realtime chat with Node.js and Redis.",
            }],
            "responsibilities": [{
                "vault_id": por_id, "position": "Tech Lead", "organisation": "Coding Club",
                "posdescription": "Organised hackathons using Git and GitHub.",
                # Phase 1 — mandatory ISO POR dates on content-carrying entries.
                "startDate": "2024-01-01", "endDate": "2024-12-31",
            }],
            "achievements": [{
                "vault_id": ach_id, "achtitle": "Hackathon Winner",
                "achdesc": "Built a prototype on TensorFlow.",
            }],
            "technicalSkills": [{"category": "Languages", "skillList": ["python", "sql"]}],
            "skillBags": {"hacked-id": ["FakeSkill"]},
            "profileSkills": ["Injected"],
        }
        put = client_login.put("/api/vault", json=put_body)
        assert put.status_code == 200, f"Step 18 failed: PUT vault {put.status_code}: {put.text}"
        put_vault = put.json()["vault"]
        assert put_vault["skillBags"][exp_id] == ["AWS", "Docker", "FastAPI", "MongoDB", "REST API"], (
            f"Step 18 failed: PUT skillBags: {put_vault.get('skillBags')}"
        )
        assert "hacked-id" not in put_vault["skillBags"], (
            "Step 18 failed: client-injected skillBags survived"
        )
        get_vault = client_login.get("/api/vault").json()["vault"]
        assert get_vault["skillBags"][proj_id] == ["MySQL", "Node.js", "Power BI", "Redis"], (
            "Step 18 failed: GET skillBags persistence"
        )
        assert "Python" in get_vault["profileSkills"] and "TensorFlow" in get_vault["profileSkills"], (
            "Step 18 failed: GET profileSkills read-only field"
        )
        assert put.json()["completion"] == 100, (
            "Step 18 failed: skillBags changed the completion math"
        )

        # 10d. profile-skills: aggregated + backfilled=True for a legacy doc.
        profile = client_login.get("/api/sandhaan/profile-skills").json()
        assert profile["backfilled"] is False and profile["entries"] == 4, (
            f"Step 18 failed: profile-skills shape {profile}"
        )
        assert "FastAPI" in profile["skills"] and "SQL" in profile["skills"], (
            "Step 18 failed: profile-skills aggregation"
        )
        fake_doc_store[google_payload["sub"]].pop("skillBags", None)
        backfill = client_login.get("/api/sandhaan/profile-skills").json()
        assert backfill["backfilled"] is True and "FastAPI" in backfill["skills"], (
            f"Step 18 failed: skillBags backfill {backfill}"
        )
        assert "skillBags" in fake_doc_store[google_payload["sub"]], (
            "Step 18 failed: backfill not persisted to the stored document"
        )

        # 10e. Authenticated search — Karman match + sourceVaultEntries context.
        search = client_login.post("/api/sandhaan/search", json={
            "query": "FastAPI",
            "activeSkills": ["Python", "FastAPI", "MongoDB", "Docker", "AWS"],
        })
        assert search.status_code == 200, f"Step 18 failed: search {search.status_code}"
        search_body = search.json()
        assert search_body["provider"] == "seeded_fallback"
        darwinbox = [job for job in search_body["jobs"] if job["company"] == "Darwinbox"]
        assert darwinbox, "Step 18 failed: FastAPI query did not return the Darwinbox job"
        card = darwinbox[0]
        assert card["matchScore"] > 0 and card["matchedSkills"], (
            f"Step 18 failed: Karman scoring empty for {card}"
        )
        assert card["missingSkills"], "Step 18 failed: missingSkills empty"
        assert exp_id in card["sourceVaultEntries"], (
            f"Step 18 failed: sourceVaultEntries missing the vault entry: {card}"
        )
        assert "Backend Developer" in card["sourceVaultEntryLabels"], (
            "Step 18 failed: sourceVaultEntryLabels"
        )

        # 10f. The 80%+ toggle over HTTP — every returned job scores >= 80 and
        # the single-skill 'Agile' JD (CRED PM role) surfaces at 100.
        toggle = client_login.post("/api/sandhaan/search", json={
            "activeSkills": ["Agile"], "minMatchScore": 80,
        })
        assert toggle.status_code == 200, f"Step 18 failed: toggle search {toggle.status_code}"
        toggle_jobs = toggle.json()["jobs"]
        assert all(job["matchScore"] >= 80 for job in toggle_jobs), (
            "Step 18 failed: 80%+ toggle returned a lower-scoring job"
        )
        cred = [job for job in toggle_jobs if job["company"] == "CRED"]
        assert cred and cred[0]["matchScore"] == 100, (
            f"Step 18 failed: CRED Agile job not at 100: {toggle_jobs}"
        )

        # 10g. One-click save-jd: save, dedupe bump, and availability in the
        # regular JD bucket (GET /api/vault savedJDs) + 400 empty card.
        job_card = {
            "id": "seed-004", "title": "Backend Engineer - Python/FastAPI",
            "company": "Darwinbox", "location": "Hyderabad, TS",
            "salaryDisplay": "₹14L - ₹22L",
            "description": "Build HR-tech APIs with FastAPI, MongoDB and Redis.",
        }
        saved = client_login.post("/api/sandhaan/save-jd", json={"job": job_card})
        assert saved.status_code == 200, f"Step 18 failed: save-jd {saved.status_code}: {saved.text}"
        saved_jds = saved.json()["savedJDs"]
        assert len(saved_jds) == 1 and saved_jds[0]["title"] == job_card["title"], (
            "Step 18 failed: save-jd shape"
        )
        assert saved_jds[0]["company"] == "Darwinbox" and "FastAPI" in saved_jds[0]["text"], (
            "Step 18 failed: save-jd composed text"
        )
        first_id = saved_jds[0]["id"]
        bumped = client_login.post("/api/sandhaan/save-jd", json={"job": job_card})
        bumped_jds = bumped.json()["savedJDs"]
        assert len(bumped_jds) == 1 and bumped_jds[0]["id"] == first_id, (
            "Step 18 failed: identical job card did not bump-to-top"
        )
        assert client_login.post(
            "/api/sandhaan/save-jd", json={"job": {"title": "  ", "description": ""}}
        ).status_code == 400, "Step 18 failed: empty job card not 400"
        vault_jds = client_login.get("/api/vault").json()["vault"]["savedJDs"]
        assert any(item["id"] == first_id for item in vault_jds), (
            "Step 18 failed: saved Sandhaan JD not visible in the regular savedJDs bucket"
        )

    print("scan+bags: 4 sections canonical-extracted & sorted | library/normalize OK | "
          "expansion OK | seeds 31 clean | pruning 6->2 | Karman 60/100 + sourceVaultEntries OK")
    print("HTTP: guest search 200 (seeded_fallback) / 401 gates OK | library+normalize OK | "
          "PUT skillBags + injected-key drop OK | backfill OK | 80%+ toggle OK | save-jd bump/400 OK")


test_step18_sandhaan_phase3a()


# ===========================================================================
# Step 19 (Phase 3B): Jooble provider + on-demand LAZY TTL cache. Fully
# offline: the _jooble_search network seam is mocked and JOOBLE_* /
# SANDHAAN_CACHE_TTL_SECONDS are controlled via patch.dict (always restored).
# ===========================================================================
def test_step19_sandhaan_jooble_lazy_cache():
    import asyncio
    import os
    from datetime import datetime, timedelta, timezone
    from unittest.mock import AsyncMock

    from pipeline import sandhaan_engine
    from pipeline.sandhaan_engine import (
        SANDHAAN_CACHE_TTL_DEFAULT,
        SANDHAAN_CACHE_TTL_MAX,
        SANDHAAN_CACHE_TTL_MIN,
        _normalize_jooble_job,
        _jooble_salary_fields,
        _search_cache_key,
        clear_job_search_cache,
        jooble_configured,
        run_sandhaan_search,
        sandhaan_cache_ttl_seconds,
    )
    from sandhaan_schemas import SandhaanSearchRequest, SandhaanSearchResponse

    print("\n===== STEP 19: SANDHAAN PHASE 3B (JOOBLE PROVIDER + LAZY TTL CACHE) =====")

    fake_raw_jobs = [
        {"title": "React Frontend Engineer", "company": "Acme Corp",
         "location": "Bengaluru", "snippet": "Build UIs with React, TypeScript and REST APIs.",
         "salary": "800000 - 1400000 per year", "type": "full-time",
         "jobUrl": "https://example.jobs/acme-react"},
        {"title": "Senior Python Backend Developer", "company": "Globex",
         "location": "Remote", "snippet": "Django and PostgreSQL APIs.",
         "salary": "₹18,00,000 - ₹26,00,000", "type": "permanent",
         "link": "https://example.jobs/globex-python"},
        {"title": "Data Intern", "company": "Initech",
         "location": "Pune", "snippet": "SQL and Excel dashboards.",
         "salary": "", "type": "internship", "jobUrl": ""},
    ]

    # --- 1. TTL helper: 1800 default + 900-3600 clamp + malformed fallback ---
    with patch.dict(os.environ):
        os.environ.pop("SANDHAAN_CACHE_TTL_SECONDS", None)
        assert sandhaan_cache_ttl_seconds() == SANDHAAN_CACHE_TTL_DEFAULT == 1800, (
            "Step 19 failed: default TTL != 1800"
        )
        os.environ["SANDHAAN_CACHE_TTL_SECONDS"] = "600"
        assert sandhaan_cache_ttl_seconds() == SANDHAAN_CACHE_TTL_MIN == 900, (
            "Step 19 failed: sub-900 TTL not clamped"
        )
        os.environ["SANDHAAN_CACHE_TTL_SECONDS"] = "99999"
        assert sandhaan_cache_ttl_seconds() == SANDHAAN_CACHE_TTL_MAX == 3600, (
            "Step 19 failed: over-3600 TTL not clamped"
        )
        os.environ["SANDHAAN_CACHE_TTL_SECONDS"] = "2000"
        assert sandhaan_cache_ttl_seconds() == 2000, "Step 19 failed: in-range TTL"
        os.environ["SANDHAAN_CACHE_TTL_SECONDS"] = "banana"
        assert sandhaan_cache_ttl_seconds() == 1800, "Step 19 failed: malformed TTL fallback"
        os.environ.pop("JOOBLE_API_KEY", None)
        assert jooble_configured() is False, "Step 19 failed: jooble_configured without key"
        os.environ["JOOBLE_API_KEY"] = "test-jooble-key"
        assert jooble_configured() is True, "Step 19 failed: jooble_configured with key"

    # --- 2. Cache key normalization (case / whitespace insensitive) -----------
    assert _search_cache_key("  React   Dev ", " Bengaluru ") == _search_cache_key(
        "react dev", "bengaluru"
    ), "Step 19 failed: cache key normalization"
    assert _search_cache_key("react", "") != _search_cache_key("react", "pune"), (
        "Step 19 failed: location must split cache keys"
    )

    # --- 3. Jooble normalization (salary LPA / type / applyUrl / work mode) ---
    card = _normalize_jooble_job(fake_raw_jobs[0], 0)
    assert card["source"] == "jooble" and card["id"] == "jooble-001", "Step 19 failed: jooble card basics"
    assert card["salaryMinLpa"] == 8.0 and card["salaryMaxLpa"] == 14.0, (
        f"Step 19 failed: jooble LPA conversion {card}"
    )
    assert card["salaryDisplay"] == "₹8L - ₹14L", "Step 19 failed: jooble salary display"
    assert card["jobType"] == "Full-time" and card["workMode"] == "On-site", (
        "Step 19 failed: jooble type/workMode"
    )
    assert card["applyUrl"] == "https://example.jobs/acme-react", "Step 19 failed: jobUrl mapping"
    card2 = _normalize_jooble_job(fake_raw_jobs[1], 1)
    assert card2["salaryMinLpa"] == 18.0 and card2["salaryMaxLpa"] == 26.0, (
        "Step 19 failed: ₹-formatted LPA conversion"
    )
    assert card2["workMode"] == "Remote" and card2["experienceLevel"] == "senior", (
        "Step 19 failed: remote/senior inference"
    )
    assert card2["applyUrl"] == "https://example.jobs/globex-python", (
        "Step 19 failed: 'link' fallback for applyUrl"
    )
    card3 = _normalize_jooble_job(fake_raw_jobs[2], 2)
    assert card3["jobType"] == "Internship" and card3["experienceLevel"] == "entry", (
        "Step 19 failed: internship mapping"
    )
    assert card3["salaryMinLpa"] == 0.0 and card3["salaryDisplay"] == "", (
        "Step 19 failed: empty salary guard"
    )
    assert _jooble_salary_fields("Negotiable")[0] == 0.0, (
        "Step 19 failed: non-numeric salary guard"
    )

    # --- 4. On-demand LAZY cache: one Jooble call, every toggle served free ---
    clear_job_search_cache()
    env_block = {
        "JOOBLE_API_KEY": "test-jooble-key",
        "ADZUNA_APP_ID": "",
        "ADZUNA_APP_KEY": "",
        "SANDHAAN_CACHE_TTL_SECONDS": "1800",
    }
    with patch.dict(os.environ, env_block):
        # The single network seam: an AsyncMock returning the raw Jooble job
        # list and counting every invocation (the cache contract is the count).
        seam = AsyncMock(return_value=fake_raw_jobs)
        with patch.object(sandhaan_engine, "_jooble_search", new=seam):
            first = asyncio.run(run_sandhaan_search(
                SandhaanSearchRequest(query="React", location="Bengaluru")
            ))
            assert seam.call_count == 1, "Step 19 failed: first search must fetch once"
            assert first["provider"] == "jooble" and first["cached"] is False, (
                f"Step 19 failed: first search shape {first['provider']}/{first['cached']}"
            )
            assert first["total"] >= 1, "Step 19 failed: React query returned nothing"

            # Normalized-identical (query, location) → cache HIT, zero HTTP.
            second = asyncio.run(run_sandhaan_search(
                SandhaanSearchRequest(query="  react  ", location="bengaluru")
            ))
            assert seam.call_count == 1 and second["cached"] is True, (
                "Step 19 failed: normalized cache miss / cached flag"
            )
            assert second["provider"] == "jooble", "Step 19 failed: cached provider flag"

            # Skill pills + 80%+ toggle + salary/experience/date/work-mode
            # filters + sort — ALL read from the cached batch, zero HTTP.
            toggled = asyncio.run(run_sandhaan_search(SandhaanSearchRequest(
                query="React", location="Bengaluru",
                activeSkills=["React", "TypeScript", "REST API"],
                minMatchScore=80, salaryMinLpa=5, datePostedDays=30,
                sortBy="salary_high",
            )))
            assert seam.call_count == 1 and toggled["cached"] is True, (
                "Step 19 failed: filter/pill toggles triggered a Jooble call"
            )
            assert toggled["total"] >= 1 and toggled["jobs"][0]["matchScore"] == 100, (
                f"Step 19 failed: cached re-score {toggled['jobs'][:1]}"
            )

            # A DIFFERENT location is a different cache key → fresh fetch.
            other = asyncio.run(run_sandhaan_search(
                SandhaanSearchRequest(query="React", location="Pune")
            ))
            assert seam.call_count == 2 and other["cached"] is False, (
                "Step 19 failed: location split cache"
            )

            # Expired entry → refetch on the ORIGINAL key (lazy, on-demand).
            key = _search_cache_key("React", "Bengaluru")
            sandhaan_engine.job_search_cache[key]["expiresAt"] = (
                datetime.now(timezone.utc) - timedelta(seconds=1)
            )
            expired = asyncio.run(run_sandhaan_search(
                SandhaanSearchRequest(query="React", location="Bengaluru")
            ))
            assert seam.call_count == 3 and expired["cached"] is False, (
                "Step 19 failed: expired entry not refetched"
            )

        # --- 5. Graceful degradation: Jooble failure -> Adzuna -> seeds -------
        clear_job_search_cache()
        with patch.object(sandhaan_engine, "_jooble_search",
                          new=AsyncMock(return_value=None)):
            jobs, provider = asyncio.run(sandhaan_engine.fetch_job_listings(
                what="react", where="Bengaluru"
            ))
            assert provider == "seeded_fallback" and jobs, (
                "Step 19 failed: Jooble failure did not degrade to seeds"
            )
            degraded = asyncio.run(run_sandhaan_search(
                SandhaanSearchRequest(query="React", location="Bengaluru")
            ))
            assert degraded["provider"] == "seeded_fallback", (
                "Step 19 failed: pipeline did not surface the fallback provider"
            )
        # The response model round-trips the new applyUrl + cached fields.
        model = SandhaanSearchResponse(**first)
        assert model.cached is False and model.provider == "jooble", (
            "Step 19 failed: SandhaanSearchResponse cached/provider"
        )
        assert model.jobs[0].applyUrl == "https://example.jobs/acme-react", (
            "Step 19 failed: SandhaanJobCard.applyUrl passthrough"
        )

    clear_job_search_cache()
    print("TTL: default 1800 · clamp 900/3600 · malformed fallback OK | cache key normalization OK")
    print("Jooble: LPA/₹ salary · type · applyUrl(jobUrl/link) · remote/senior inference OK")
    print("Lazy cache: 1 fetch → normalized-hit + pill/filter/sort toggles served free (call_count frozen) | "
          "location split · expiry refetch | Jooble failure → seeds | applyUrl+cached model round-trip OK")


test_step19_sandhaan_jooble_lazy_cache()
# ===========================================================================
# Step 20 (Purification): MongoDB Atlas cold-start resilience (client timeout
# + certifi tlsCAFile + retrying index bootstrap) AND the /vault save of
# Anshuman's consolidated master profile — the exact payload the frontend
# window.addAnshumanData() console helper PUTs to /api/vault
# (VyaparDock/src/components/Vault/vaultAnshumanLoader.js). Fully offline:
# the motor client, the index bootstrap and the Google verify seam are mocked
# (Step 16/18 fake-motor patterns).
# ===========================================================================
def _anshuman_vault_payload():
    """The canonical master_vault payload compiled from both uploaded CVs.

    Mirrors vaultAnshumanLoader.js content-for-content: 14-key strict
    personalDetails (Phase 1 — the PRIMARY email rides the single ``email``
    key while the NITW student mail moved to the new optional
    ``organisationalEmail`` key; roll no. preserved in the NITW education
    entry's edudescription — the schema has no roll-number key), 3 education /
    1 experience / 6 deduplicated projects / 5 technical-skill categories /
    3 POR / 8 merged achievements. Every skill tag rides the canonical
    pipeline (sanitizeSkillTagList on the frontend, _sanitize_skillstack /
    _sanitize_technical_skills here) — zero skill hallucination. Phase 1 —
    every date is strict ISO YYYY-MM-DD (year/month-precision CV facts use
    the house -01 convention; the missing school start years are inferred
    from the stated completion years; project timelines are documented
    deterministic demo-seed dates) so the builder's <input type="date">
    inputs and the mandatory POR-date contract validate with zero errors.
    """
    import uuid

    return {
        "personalDetails": {
            "firstname": "Anshuman",
            "lastname": "Parida",
            "currRole": "Bachelor of Technology in Chemical Engineering",
            "currOrg": "National Institute of Technology, Warangal",
            "phone": "+91-9078678052",
            "altphone": "",
            "email": "alfahunt61@gmail.com",
            "organisationalEmail": "ap23chb0b05@student.nitw.ac.in",
            "github": "https://github.com/Anshuman1606",
            "linkedin": "https://www.linkedin.com/in/anshuman-parida-184814275/",
            "city": "",
            "state": "",
            "country": "",
            "postalcode": "",
        },
        "education": [
            {
                "vault_id": str(uuid.uuid4()),
                "organisation": "National Institute of Technology Warangal",
                "degree": "B.Tech in Chemical Engineering",
                "studyboard": "NITW",
                "startDate": "2023-01-01",
                "endDate": "Present",
                "isCurrent": True,
                "cgpa": "6.15",
                "edudescription": "Roll No.: 23CHB0B05",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "organisation": "DAV Public School CDA Sector-6",
                "degree": "Senior Secondary (Class XII)",
                "studyboard": "CBSE, Odisha",
                "startDate": "2021-01-01",
                "endDate": "2022-01-01",
                "isCurrent": False,
                "cgpa": "10",
                "edudescription": "",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "organisation": "DAV Public School CDA Sector-6",
                "degree": "Secondary (Class X)",
                "studyboard": "CBSE, Odisha",
                "startDate": "2019-01-01",
                "endDate": "2020-01-01",
                "isCurrent": False,
                "cgpa": "10",
                "edudescription": "",
            },
        ],
        "experiences": [
            {
                "vault_id": str(uuid.uuid4()),
                "jobtitle": "Operations Intern",
                "employer": "National Aluminium Company Limited (NALCO)",
                "jobcity": "Damanjodi",
                "jobstate": "Odisha",
                "startDate": "2025-05-01",
                "endDate": "2025-06-01",
                "isCurrent": False,
                "jobdescription": (
                    "– Assisted in analysing operational data to identify trends and inefficiencies.\n"
                    "– Supported data collection and validation to ensure accuracy in operational reporting.\n"
                    "– Collaborated with the operations team to map and document processes and identify areas for automation and improvement."
                ),
            },
        ],
        "projects": [
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Briefly - GenAI Meeting and Video Assistant",
                "startDate": "2025-06-01",
                "endDate": "2025-09-30",
                "isCurrent": False,
                "projectdescription": (
                    "– Built a GenAI meeting and video assistant with RAG Q&A backed by verified source citations.\n"
                    "– Implemented schema checks, DB migrations and job retries with SQLAlchemy and Alembic.\n"
                    "– Added RBAC, password hashing and 78 automated tests; deployed on Streamlit Cloud."
                ),
                "skillstack": ["Python", "PostgreSQL", "Streamlit", "SQLAlchemy", "Whisper", "Mistral API"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "Live demo deployed on Streamlit Cloud.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Customer Shopping Behaviour Analysis",
                "startDate": "2024-11-01",
                "endDate": "2025-01-31",
                "isCurrent": False,
                "projectdescription": (
                    "– Analyzed 3,900 customer transactions using Python, PostgreSQL and Power BI.\n"
                    "– Designed SQL queries for customer segmentation, subscription trends, product performance, revenue distribution and discount effectiveness.\n"
                    "– Visualized findings through an interactive Power BI dashboard with business recommendations."
                ),
                "skillstack": ["Python", "PostgreSQL", "Power BI"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "GitHub repo business case study.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Spotify Listening Behavior Analysis",
                "startDate": "2025-02-01",
                "endDate": "2025-04-30",
                "isCurrent": False,
                "projectdescription": (
                    "– Built a Power BI dashboard to analyze Spotify listening trends.\n"
                    "– Created interactive dashboards using KPIs, heat maps and trend analysis to visualize album, artist and track performance."
                ),
                "skillstack": ["Power BI", "DAX", "Power Query", "Excel"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Netflix Content Analysis using Python (EDA)",
                "startDate": "2024-08-01",
                "endDate": "2024-10-31",
                "isCurrent": False,
                "projectdescription": (
                    "– Performed EDA on the Netflix dataset using Python to uncover content trends and viewing insights.\n"
                    "– Cleaned and analyzed the dataset to identify content distribution, release year trends, movie duration patterns, content ratings and top contributing countries through visualizations."
                ),
                "skillstack": ["Python", "Pandas", "NumPy", "Matplotlib", "Jupyter Notebook"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Movie Recommendation System",
                "startDate": "2025-03-01",
                "endDate": "2025-05-31",
                "isCurrent": False,
                "projectdescription": (
                    "– Developed a movie recommendation model using text feature engineering and cosine similarity.\n"
                    "– Engineered text features using CountVectorizer and built a content-based recommendation model for personalized movie suggestions.\n"
                    "– Deployed as a live Streamlit demo."
                ),
                "skillstack": ["Python", "Pandas", "Scikit-learn", "NLP", "Streamlit"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "Live demo.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "projecttitle": "Laptop Price Prediction",
                "startDate": "2024-06-01",
                "endDate": "2024-08-31",
                "isCurrent": False,
                "projectdescription": (
                    "– Built a machine learning regression model to predict laptop prices from hardware specifications.\n"
                    "– Engineered features such as PPI and storage configuration and trained a Random Forest Regressor.\n"
                    "– Deployed the model with Streamlit."
                ),
                "skillstack": ["Python", "Pandas", "Scikit-learn", "Streamlit"],
                "projectType": "technical",
                "proofUrl": "",
                "sourceNotes": "",
            },
        ],
        "technicalSkills": [
            {
                "category": "Languages & Libraries",
                "skillList": ["Python", "SQL", "R", "Pandas", "NumPy", "Scikit-Learn", "Matplotlib", "Seaborn"],
            },
            {
                "category": "Data & Analytics",
                "skillList": ["PostgreSQL", "MySQL", "Power BI", "MS Excel", "MS Word", "SQLAlchemy", "Alembic", "DAX", "Power Query"],
            },
            {
                "category": "GenAI & ML",
                # "RAG" is the canonical short form — the 25-char tag limit +
                # charset regex cannot carry "Retrieval-Augmented Generation (RAG)".
                "skillList": ["RAG", "NLP", "Whisper", "Mistral API", "Machine Learning", "Recommendation Systems"],
            },
            {
                "category": "Development Tools",
                "skillList": ["Streamlit", "Git", "GitHub", "GitHub Actions", "Streamlit Cloud", "Jupyter Notebook"],
            },
            {
                "category": "Business / Foundational",
                # "Data-Driven Decision Making" (27 chars) exceeds the 25-char
                # tag cap, so the canonical pipeline compresses it on
                # whitespace — asserted verbatim in section 3 below.
                # ("Stakeholder Communication" is exactly 25 chars — kept.)
                "skillList": ["Big Data", "Spark", "ETL", "Statistics", "Analytical Thinking",
                              "Data-Driven Decision Making", "Stakeholder Communication"],
            },
        ],
        "responsibilities": [
            {
                "vault_id": str(uuid.uuid4()),
                "position": "Student Coordinator, NSS",
                "organisation": "National Service Scheme (NSS), NIT Warangal",
                "startDate": "2024-09-01",
                "endDate": "2025-04-01",
                "isCurrent": False,
                "posdescription": "– Led a team of 50+ volunteers, coordinating events and stakeholder communication for the annual NSS drive.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "position": "Student Coordinator, Spring Spree",
                "organisation": "Spring Spree (Cultural Fest), NIT Warangal",
                "startDate": "2025-02-01",
                "endDate": "2025-03-01",
                "isCurrent": False,
                "posdescription": "– Managed end-to-end event operations with the PR and Content teams at NIT Warangal.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "position": "Student Coordinator, Technozion",
                "organisation": "Technozion (Technical Fest), NIT Warangal",
                "startDate": "2024-11-01",
                "endDate": "2024-12-01",
                "isCurrent": False,
                "posdescription": "– Managed technical event operations, hospitality and content support for keynote sessions.",
            },
        ],
        "achievements": [
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "HackerRank SQL Gold Badge",
                "achdesc": "Completed all 58 SQL challenges across Basic, Intermediate, and Advanced levels.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "CBSE Merit Certificate",
                "achdesc": "Ranked in the top 0.1 percent nationwide in Physics and Chemistry.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "Director's Certificate of Appreciation",
                "achdesc": "Recognized by the Director, NIT Warangal, for contributions to Spring Spree 2025 and Technozion 2024.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "Data Analysis and Visualization with Power BI",
                "achdesc": "Certification from Microsoft, August 2025.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "Introduction to R Programming for Data Science",
                "achdesc": "Certification from IBM, July 2025.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "SQL - A Practical Introduction for Querying Databases",
                "achdesc": "Certification from IBM, July 2025.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "Google Data Analytics",
                "achdesc": "Professional Certificate from Google, February 2025.",
            },
            {
                "vault_id": str(uuid.uuid4()),
                "achtitle": "Career Essentials in Data Analysis",
                "achdesc": "Certification from Microsoft and LinkedIn, November 2024.",
            },
        ],
    }


def test_step20_mongo_cold_start_and_anshuman_vault():
    import asyncio
    import copy
    import os
    import uuid
    from unittest.mock import AsyncMock, MagicMock, patch

    import certifi
    import database
    from pymongo.errors import ServerSelectionTimeoutError

    print("\n===== STEP 20: MONGODB COLD-START CONFIG + ANSHUMAN VAULT SAVE =====")

    # --- 1. Client timeout / TLS-CA configuration -----------------------------
    # The shipped defaults must leave room for Atlas DNS SRV discovery +
    # replica-set elections on Render cold starts (the old 3s window aborted
    # the bootstrap with ReplicaSetNoPrimary).
    assert database.DEFAULT_SERVER_SELECTION_TIMEOUT_MS >= 15000, (
        f"Step 20 failed: server-selection default "
        f"{database.DEFAULT_SERVER_SELECTION_TIMEOUT_MS} < 15000ms"
    )
    assert database.DEFAULT_CONNECT_TIMEOUT_MS >= 15000, (
        f"Step 20 failed: connect default {database.DEFAULT_CONNECT_TIMEOUT_MS} < 15000ms"
    )

    fake_client = MagicMock()
    saved_client, saved_database = database._client, database._database
    try:
        database._client = None
        database._database = None
        srv_uri = "mongodb+srv://user:pass@cluster0.abc.mongodb.net"
        with patch.dict(os.environ, {"MONGODB_URI": srv_uri, "MONGODB_DB_NAME": "vyapardock"},
                        clear=False), \
             patch("database.AsyncIOMotorClient", return_value=fake_client) as mock_ctor:
            db = database.get_database()
            assert db is not None, "Step 20 failed: get_database returned None with MONGODB_URI set"
            kwargs = mock_ctor.call_args.kwargs
            assert kwargs["serverSelectionTimeoutMS"] >= 15000, (
                f"Step 20 failed: serverSelectionTimeoutMS {kwargs['serverSelectionTimeoutMS']}"
            )
            assert kwargs["connectTimeoutMS"] >= 15000, (
                f"Step 20 failed: connectTimeoutMS {kwargs['connectTimeoutMS']}"
            )
            assert kwargs["uuidRepresentation"] == "standard", "Step 20 failed: uuidRepresentation"
            assert kwargs["tlsCAFile"] == certifi.where(), (
                "Step 20 failed: certifi.where() not passed as tlsCAFile for a TLS URI"
            )

        # Env overrides win; malformed / non-positive values fall back.
        database._client = None
        database._database = None
        with patch.dict(os.environ, {
            "MONGODB_URI": srv_uri,
            "MONGODB_SERVER_SELECTION_TIMEOUT_MS": "15000",
            "MONGODB_CONNECT_TIMEOUT_MS": "15000",
        }, clear=False), patch("database.AsyncIOMotorClient", return_value=fake_client) as mock_ctor:
            database.get_database()
            kwargs = mock_ctor.call_args.kwargs
            assert kwargs["serverSelectionTimeoutMS"] == 15000, "Step 20 failed: env override (server selection)"
            assert kwargs["connectTimeoutMS"] == 15000, "Step 20 failed: env override (connect)"

        database._client = None
        database._database = None
        with patch.dict(os.environ, {
            "MONGODB_URI": srv_uri,
            "MONGODB_SERVER_SELECTION_TIMEOUT_MS": "banana",
            "MONGODB_CONNECT_TIMEOUT_MS": "-5",
        }, clear=False), patch("database.AsyncIOMotorClient", return_value=fake_client) as mock_ctor:
            database.get_database()
            kwargs = mock_ctor.call_args.kwargs
            assert kwargs["serverSelectionTimeoutMS"] == database.DEFAULT_SERVER_SELECTION_TIMEOUT_MS, (
                "Step 20 failed: malformed timeout did not fall back to the default"
            )
            assert kwargs["connectTimeoutMS"] == database.DEFAULT_CONNECT_TIMEOUT_MS, (
                "Step 20 failed: non-positive timeout did not fall back to the default"
            )

        # Plain (non-TLS) local URIs must NOT get a tlsCAFile.
        database._client = None
        database._database = None
        with patch.dict(os.environ, {"MONGODB_URI": "mongodb://localhost:27017"}, clear=False), \
             patch("database.AsyncIOMotorClient", return_value=fake_client) as mock_ctor:
            database.get_database()
            assert mock_ctor.call_args.kwargs["tlsCAFile"] is None, (
                "Step 20 failed: tlsCAFile set for a plain local URI"
            )
    finally:
        database._client, database._database = saved_client, saved_database

    # --- 2. Retrying index bootstrap (ReplicaSetNoPrimary cold start) ---------
    # First attempt raises (the exact production symptom), the retry succeeds —
    # indexes are NEVER permanently skipped for the process lifetime.
    with patch.object(database, "ensure_indexes",
                      new=AsyncMock(side_effect=[
                          ServerSelectionTimeoutError("No replica set members found yet, Timeout: 20.0s"),
                          True,
                      ])), \
         patch.object(database.asyncio, "sleep", new=AsyncMock()):
        ready = asyncio.run(database.retry_index_bootstrap(attempts=3, delay_s=0))
        assert ready is True, "Step 20 failed: retry bootstrap did not recover"

    # Exhausted retries -> False (no crash, clear log path) + delay between tries.
    with patch.object(database, "ensure_indexes",
                      new=AsyncMock(side_effect=ServerSelectionTimeoutError("still no primary"))), \
         patch.object(database.asyncio, "sleep", new=AsyncMock()) as mock_sleep:
        ready = asyncio.run(database.retry_index_bootstrap(attempts=2, delay_s=0))
        assert ready is False, "Step 20 failed: exhausted retries did not return False"
        assert mock_sleep.await_count == 1, "Step 20 failed: no delay between retry attempts"

    # --- 3. PUT /api/vault with Anshuman's consolidated profile ---------------
    # Fake motor DB + mocked Google verify (Step 16/18 pattern): the full
    # addAnshumanData payload must round-trip through sanitize_vault_payload,
    # auto-compute skillBags and keep the canonical 7-section contract.
    import auth_routes
    import auth_session
    import vault_store
    from auth_session import PERSONAL_DETAILS_KEYS

    google_payload = {
        "sub": "google-sub-anshuman-parida", "email": "alfahunt61@gmail.com",
        "given_name": "Anshuman", "family_name": "Parida",
        "name": "Anshuman Parida", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        fake_doc_store[uid] = {**doc, **copy.deepcopy(update.get("$set", {}))}
        return MagicMock(modified_count=1)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    anshuman_payload = _anshuman_vault_payload()
    anshuman_exp_id = anshuman_payload["experiences"][0]["vault_id"]
    anshuman_briefly_id = anshuman_payload["projects"][0]["vault_id"]

    client_anshuman = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login_res = client_anshuman.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login_res.status_code == 200, f"Step 20 failed: login {login_res.status_code}"

        put = client_anshuman.put("/api/vault", json=anshuman_payload)
        assert put.status_code == 200, f"Step 20 failed: PUT vault {put.status_code}: {put.text}"
        put_body = put.json()
        stored = put_body["vault"]

        # 3a. Strict 14-key personalDetails — Anshuman's values intact.
        personal = stored["personalDetails"]
        assert set(personal.keys()) == set(PERSONAL_DETAILS_KEYS), (
            f"Step 20 failed: personalDetails keys {sorted(personal.keys())}"
        )
        assert personal["firstname"] == "Anshuman" and personal["lastname"] == "Parida", (
            "Step 20 failed: personal name"
        )
        assert personal["phone"] == "+91-9078678052", "Step 20 failed: phone"
        # Phase 1 — the email pair was SPLIT across the two canonical keys:
        # the primary mail rides `email`, the NITW student mail the optional
        # `organisationalEmail` (each a single strict-regex-clean address).
        assert personal["email"] == "alfahunt61@gmail.com", (
            f"Step 20 failed: primary email key: {personal['email']!r}"
        )
        assert personal["organisationalEmail"] == "ap23chb0b05@student.nitw.ac.in", (
            f"Step 20 failed: organisationalEmail key: "
            f"{personal['organisationalEmail']!r}"
        )
        assert personal["github"] == "https://github.com/Anshuman1606", "Step 20 failed: github"
        assert personal["linkedin"] == (
            "https://www.linkedin.com/in/anshuman-parida-184814275/"
        ), "Step 20 failed: linkedin"

        # 3b. Section counts — 3 / 1 / 6 / 5 / 3 / 8, every entry UUID-keyed.
        assert len(stored["education"]) == 3, "Step 20 failed: education count"
        assert len(stored["experiences"]) == 1, "Step 20 failed: experiences count"
        assert len(stored["projects"]) == 6, "Step 20 failed: projects count"
        assert len(stored["technicalSkills"]) == 5, "Step 20 failed: technicalSkills categories"
        assert len(stored["responsibilities"]) == 3, "Step 20 failed: responsibilities count"
        assert len(stored["achievements"]) == 8, "Step 20 failed: achievements count"
        assert stored["education"][0]["edudescription"] == "Roll No.: 23CHB0B05", (
            "Step 20 failed: roll no. lost"
        )
        for section in ("education", "experiences", "projects", "responsibilities", "achievements"):
            for item in stored[section]:
                uuid.UUID(item["vault_id"])  # raises on a malformed id
        # Phase 1 — strict ISO storage for Projects + POR dates (the
        # sanitize pass normalizes them; the Anshuman payload ships ISO).
        import re as _re
        _iso = _re.compile(r"^\d{4}-\d{2}-\d{2}$")
        for project in stored["projects"]:
            assert _iso.match(project["startDate"]) and _iso.match(project["endDate"]), (
                f"Step 20 failed: non-ISO project dates: {project['startDate']!r} / "
                f"{project['endDate']!r}"
            )
        for por in stored["responsibilities"]:
            assert _iso.match(por["startDate"]), (
                f"Step 20 failed: non-ISO POR startDate: {por['startDate']!r}"
            )
            assert _iso.match(por["endDate"]) or por["endDate"] == "Present", (
                f"Step 20 failed: non-ISO POR endDate: {por['endDate']!r}"
            )
        assert vault_store.validate_responsibility_dates(stored) == [], (
            "Step 20 failed: the stored Anshuman vault trips the strict POR "
            f"date validator: {vault_store.validate_responsibility_dates(stored)}"
        )
        # 3c. Canonical skillstack rules — 5-tag cap + canonicalTags casing.
        by_title = {p["projecttitle"]: p for p in stored["projects"]}
        briefly = by_title["Briefly - GenAI Meeting and Video Assistant"]
        assert briefly["skillstack"] == ["Python", "PostgreSQL", "Streamlit", "SQLAlchemy", "Whisper"], (
            f"Step 20 failed: Briefly skillstack cap/casing: {briefly['skillstack']}"
        )
        netflix = by_title["Netflix Content Analysis using Python (EDA)"]
        assert netflix["skillstack"] == ["Python", "Pandas", "NumPy", "Matplotlib", "Jupyter Notebook"], (
            f"Step 20 failed: Netflix skillstack: {netflix['skillstack']}"
        )
        for project in stored["projects"]:
            assert len(project["skillstack"]) <= 5, "Step 20 failed: skillstack over the 5-tag cap"

        # 3d. technicalSkills — canonical casing + the 25-char compression.
        groups = {group["category"]: group["skillList"] for group in stored["technicalSkills"]}
        assert "Scikit-learn" in groups["Languages & Libraries"], (
            f"Step 20 failed: 'Scikit-Learn' not canonicalized: {groups['Languages & Libraries']}"
        )
        assert {"PostgreSQL", "MySQL", "Power BI"} <= set(groups["Data & Analytics"]), (
            f"Step 20 failed: Data & Analytics group: {groups['Data & Analytics']}"
        )
        assert "RAG" in groups["GenAI & ML"] and "Whisper" in groups["GenAI & ML"], (
            f"Step 20 failed: GenAI & ML group: {groups['GenAI & ML']}"
        )
        assert "GitHub Actions" in groups["Development Tools"], (
            f"Step 20 failed: Development Tools group: {groups['Development Tools']}"
        )
        # "Data-Driven Decision Making" (27 chars) exceeds the 25-char tag cap
        # — the canonical pipeline compresses it on whitespace (never
        # truncates); "Stakeholder Communication" is exactly 25 and survives.
        business = groups["Business / Foundational"]
        assert {"Big Data", "Spark", "ETL", "Statistics"} <= set(business), (
            f"Step 20 failed: Business group: {business}"
        )
        assert {"Data-Driven", "Decision", "Making"} <= set(business), (
            f"Step 20 failed: over-long soft-skill phrase not compressed: {business}"
        )
        assert "Stakeholder Communication" in business, (
            f"Step 20 failed: 25-char tag wrongly split: {business}"
        )
        for skill_list in groups.values():
            for tag in skill_list:
                assert len(tag) <= 25, f"Step 20 failed: tag over 25 chars: {tag!r}"

        # 3e. skillBags auto-extraction rides the PUT (server-computed).
        bags = stored.get("skillBags") or {}
        assert "Python" in bags.get(anshuman_briefly_id, []), (
            f"Step 20 failed: Briefly skillBags: {bags.get(anshuman_briefly_id)}"
        )

        # 3f. GET /api/vault — aggregated profileSkills + completion band.
        get_body = client_anshuman.get("/api/vault").json()
        profile_skills = {s.lower() for s in get_body["vault"]["profileSkills"]}
        assert {"python", "power bi", "sql", "postgresql"} <= profile_skills, (
            f"Step 20 failed: profileSkills aggregation: {get_body['vault']['profileSkills']}"
        )
        completion = get_body["completion"]
        assert isinstance(completion, (int, float)) and 85 <= completion <= 100, (
            f"Step 20 failed: Anshuman completion {completion} outside the expected 85-100 band"
        )

    print(
        "Motor client: 20s server-selection / 15s connect defaults + env overrides + "
        "certifi tlsCAFile (TLS only) OK | retry_index_bootstrap: recover + exhaust OK | "
        "Anshuman vault: 14-key personal (email + organisationalEmail split) + "
        "3/1/6/5/3/8 sections + strict ISO dates + canonical skillBags OK"
    )


test_step20_mongo_cold_start_and_anshuman_vault()
# ===========================================================================
# Step 21 (Purification): dense multi-track JD latency + skill-cap behaviour
# (the /karman_o_meter analysis path), the strict NIM client timeout (25s max,
# zero SDK retries) and the QuickCraft auto-select oversized-output guard.
# Fully offline — the OpenAI seam is patched, no network calls.
# ===========================================================================
def test_step21_dense_jd_latency_and_skill_cap():
    import os
    import time
    from unittest.mock import MagicMock, patch

    import step4_keywordGap as step4
    import step6_resumeGenerator as step6
    import step8_quickcraftAutoSelect as step8
    from auth_vault_schemas import QuickCraftAutoSelectRequest
    from step3_scorer import APPROVED_SKILLS

    print("\n===== STEP 21: DENSE-JD LATENCY + SKILL CAP + NIM TIMEOUTS =====")

    # --- 1. NIM client: strict 25s-per-attempt timeout + ZERO SDK retries ----
    # The old client used the OpenAI SDK defaults (600s timeout × 3 attempts,
    # stacked with the app's fallback-model retry) — the 4-5 minute stall on
    # dense JDs. Each user request now costs at most 2 × 25s upstream.
    with patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=False), \
         patch.object(step6, "OpenAI") as mock_openai:
        step6._create_nim_client()
        kwargs = mock_openai.call_args.kwargs
        assert kwargs["timeout"] == step6.NIM_TIMEOUT_SECONDS == 25.0, (
            f"Step 21 failed: NIM timeout {kwargs['timeout']} != 25.0"
        )
        assert kwargs["max_retries"] == step6.NIM_MAX_RETRIES == 0, (
            f"Step 21 failed: SDK retries {kwargs['max_retries']} != 0"
        )

    # Env override clamped to the 25s max; malformed / non-positive fall back.
    for raw_value, expected in (("12", 12.0), ("999", 25.0), ("banana", 25.0), ("-3", 25.0)):
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key", "NIM_TIMEOUT_SECONDS": raw_value},
                        clear=False), patch.object(step6, "OpenAI") as mock_openai:
            step6._create_nim_client()
            assert mock_openai.call_args.kwargs["timeout"] == expected, (
                f"Step 21 failed: NIM_TIMEOUT_SECONDS={raw_value!r} -> "
                f"{mock_openai.call_args.kwargs['timeout']} != {expected}"
            )

    # --- 2. _nim_create_kwargs: parameterized max_tokens (draft vs auto-select)
    messages = [{"role": "user", "content": "x"}]
    draft_kwargs = step6._nim_create_kwargs("test-model", messages)
    assert draft_kwargs["max_tokens"] == step6.RESUME_MAX_TOKENS == 3500, (
        "Step 21 failed: draft max_tokens default changed"
    )
    select_kwargs = step6._nim_create_kwargs(
        "test-model", messages, max_tokens=step8.AUTO_SELECT_MAX_TOKENS
    )
    assert select_kwargs["max_tokens"] == step8.AUTO_SELECT_MAX_TOKENS == 900, (
        "Step 21 failed: auto-select max_tokens cap"
    )
    # --- 3. Auto-select rides the small output cap end-to-end (dense JD) -----
    dense_jd = (
        "We are hiring five engineering tracks. " + " ".join(
            sorted(s for s in APPROVED_SKILLS if len(s) >= 4)[:40]
        ) * 2 + " Fast delivery, strong ownership, collaboration and clear "
        "communication are expected across every track and squad daily."
    )
    fake_client = MagicMock()
    captured_kwargs = {}

    def fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        choice = MagicMock()
        choice.message.content = '{"selectedIds": {}, "matchSummary": "ok"}'
        completion = MagicMock()
        completion.choices = [choice]
        return completion

    fake_client.chat.completions.create = MagicMock(side_effect=fake_create)
    step8_vault = {
        "personalDetails": {"firstname": "Ada", "lastname": "L", "currRole": "Analyst"},
        "education": [{"vault_id": "edu-1", "organisation": "IIT", "degree": "B.Tech"}],
        "experiences": [{"vault_id": "exp-1", "jobtitle": "Analyst", "employer": "Acme"}],
        "projects": [{"vault_id": "proj-1", "projecttitle": "Dash"}],
        "technicalSkills": [{"vault_id": "skill-1", "category": "Languages", "skillList": ["Python"]}],
        "responsibilities": [{"vault_id": "por-1", "position": "Lead", "organisation": "Club"}],
        "achievements": [{"vault_id": "ach-1", "achtitle": "Winner"}],
    }
    select_request = QuickCraftAutoSelectRequest(jobDescription=dense_jd, currentCanvasIds=[])
    with patch.object(step8, "_create_nim_client", return_value=fake_client):
        select_response = step8.generate_quickcraft_auto_select(select_request, step8_vault)
    assert captured_kwargs.get("max_tokens") == step8.AUTO_SELECT_MAX_TOKENS, (
        f"Step 21 failed: auto-select create kwargs {captured_kwargs.get('max_tokens')}"
    )
    assert select_response.selectedIds.get("personalDetails") == ["personalDetails"], (
        "Step 21 failed: auto-select deterministic personalDetails sentinel"
    )

    # --- 4. Dense ~350-word multi-track JD: latency + top-25 skill cap -------
    # Fixture: 40 distinct canonical skills (each named twice — occurrence
    # signal) padded to >= 300 words of multi-track prose.
    dense_skills = sorted(s for s in APPROVED_SKILLS if len(s) >= 4)[:40]
    filler_sentence = (
        "the team will work together on projects across five engineering tracks "
        "with strong ownership and clear communication during daily standups "
        "sprint planning reviews and delivery checkins with stakeholders "
    )
    raw_jd = " ".join(dense_skills + dense_skills) + " " + filler_sentence * 13
    cleaned_jd = clean_text(raw_jd)
    cleaned_resume = clean_text("python sql power bi tableau")
    assert len(cleaned_jd.split()) >= 300, (
        f"Step 21 fixture is not dense enough: {len(cleaned_jd.split())} words"
    )
    started = time.perf_counter()
    gaps = analyze_keyword_gaps(cleaned_resume, cleaned_jd)
    elapsed = time.perf_counter() - started
    assert elapsed < 10.0, (
        f"Step 21 failed: dense-JD analysis took {elapsed:.2f}s (target < 10s)"
    )
    total_jd_skills = len(gaps["missing_skills"]) + len(gaps["matched_skills"])
    assert step4.JD_SKILL_CAP == 25, "Step 21 failed: JD_SKILL_CAP != 25"
    assert total_jd_skills <= step4.JD_SKILL_CAP, (
        f"Step 21 failed: {total_jd_skills} JD skills exceed the cap of 25"
    )
    assert total_jd_skills >= 10, (
        f"Step 21 fixture produced too few skills ({total_jd_skills}) — cap test inconclusive"
    )
    assert gaps["matched_keywords"] or gaps["missing_keywords"], (
        "Step 21 failed: keyword lists came back empty on a dense JD"
    )
    print(
        f"dense JD: {len(cleaned_jd.split())} words · analysis {elapsed:.2f}s (< 10s) · "
        f"JD skills {total_jd_skills} <= cap {step4.JD_SKILL_CAP} · "
        f"NIM timeout 25s/max_retries 0 · auto-select max_tokens {step8.AUTO_SELECT_MAX_TOKENS} OK"
    )


test_step21_dense_jd_latency_and_skill_cap()
# ===========================================================================
# Step 22 (Purification): ATOMIC FILE-LIKE saved resume units (POST create /
# PUT overwrite-in-place / PATCH rename / DELETE — no duplicate FIFO clones,
# strict 10-slot cap, legacy label/resumeData aliases preserved) AND the
# adaptive Garud retry helper (3 attempts, progressive 20s -> 35s -> 45s
# timeouts, 1s/2s backoff, fallback model on timeout/429/503/504, "[garud]"
# attempt logs, structured error only on total failure). Fully offline —
# fake motor DB + mocked Google verify + patched NIM seam (Step 16/18/20
# patterns).
# ===========================================================================
def test_step22_atomic_resume_units_and_garud_retry():
    import contextlib
    import copy
    import io
    import os
    import time
    import uuid
    from unittest.mock import AsyncMock, MagicMock, patch

    import auth_routes
    import auth_session
    import step6_resumeGenerator as step6
    import step8_quickcraftAutoSelect as step8
    import vault_store
    from auth_vault_schemas import QuickCraftAutoSelectRequest

    print("\n===== STEP 22: ATOMIC RESUME UNITS + GARUD ADAPTIVE RETRY =====")

    # --- Part A — atomic resume CRUD over HTTP (fake motor + mocked Google) ---
    google_payload = {
        "sub": "google-sub-resume-units", "email": "units@example.com",
        "given_name": "Ada", "family_name": "Lovelace", "name": "Ada Lovelace", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        merged = {**doc, **copy.deepcopy(update.get("$set", {}))}
        changed = bool(update.get("$set"))
        # Phase 3 — $pull support: drop list elements matching the
        # {"id": value} condition (mirrors real Mongo semantics for the
        # atomic single-resume / single-job delete routes). modified_count
        # stays faithful so no-match deletes map to HTTP 404.
        for field, condition in (update.get("$pull") or {}).items():
            current = merged.get(field)
            if isinstance(current, list) and isinstance(condition, dict):
                remaining = [
                    item
                    for item in current
                    if not (
                        isinstance(item, dict)
                        and str(item.get("id")) == str(condition.get("id"))
                    )
                ]
                if len(remaining) != len(current):
                    merged[field] = remaining
                    changed = True
        fake_doc_store[uid] = merged
        return MagicMock(modified_count=1 if changed else 0)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    client_units = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login_res = client_units.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login_res.status_code == 200, f"Step 22 failed: login {login_res.status_code}"

        vault_after_login = client_units.get("/api/vault").json()["vault"]
        personal_before = copy.deepcopy(vault_after_login["personalDetails"])
        assert vault_after_login["savedResumes"] == [], "Step 22 failed: savedResumes not empty at login"

        # A1. POST create — fresh resumeId + full unit contract.
        unit1_data = {
            "firstname": "Ada", "lastname": "Lovelace",
            "education": [{"organisation": "IIT", "degree": "B.Tech"}],
            "experiences": [], "projects": [], "technicalskills": [],
            "responsibilities": [], "achievementsandcertifications": [],
        }
        created1 = client_units.post("/api/vault/resumes", json={
            "title": "Data Analyst CV", "data": unit1_data, "template": "modern",
            "profileImage": "", "sectionOrder": ["education", "experiences"],
        })
        assert created1.status_code == 200, f"Step 22 failed: create {created1.status_code}: {created1.text}"
        unit1 = created1.json()["resume"]
        resume_id_1 = unit1["id"]
        uuid.UUID(resume_id_1)  # raises on a non-UUID resumeId
        assert unit1["title"] == "Data Analyst CV", "Step 22 failed: unit title"
        assert unit1["createdAt"] and unit1["createdAt"] == unit1["updatedAt"], (
            "Step 22 failed: createdAt/updatedAt at creation"
        )
        assert unit1["data"] == unit1_data, "Step 22 failed: isolated payload round-trip"
        assert unit1["template"] == "modern" and unit1["sectionOrder"] == ["education", "experiences"], (
            "Step 22 failed: template/sectionOrder"
        )
        assert len(created1.json()["savedResumes"]) == 1, "Step 22 failed: bucket after create"

        # A2. GET /api/vault serves the unit + the LEGACY label/resumeData
        # aliases (backward compatibility); STORAGE persists the strict unit
        # shape (no duplicated payload keys in the document).
        served = client_units.get("/api/vault").json()["vault"]["savedResumes"]
        assert len(served) == 1, "Step 22 failed: GET bucket length"
        assert served[0]["label"] == served[0]["title"] == "Data Analyst CV", (
            "Step 22 failed: legacy label alias"
        )
        assert served[0]["resumeData"] == served[0]["data"] == unit1_data, (
            "Step 22 failed: legacy resumeData alias"
        )
        stored_items = fake_doc_store[google_payload["sub"]]["savedResumes"]
        assert "resumeData" not in stored_items[0] and "label" not in stored_items[0], (
            "Step 22 failed: storage duplicates the payload under legacy alias keys"
        )
        assert stored_items[0]["data"] == unit1_data, "Step 22 failed: stored payload"

        # A3. Second unit — an independent file.
        created2 = client_units.post("/api/vault/resumes", json={
            "title": "Backend CV", "data": {"firstname": "Grace"}, "template": "classic",
        })
        assert created2.status_code == 200, f"Step 22 failed: create2 {created2.status_code}"
        resume_id_2 = created2.json()["resume"]["id"]
        assert resume_id_2 != resume_id_1, "Step 22 failed: resumeIds must be unique"
        assert len(client_units.get("/api/vault").json()["vault"]["savedResumes"]) == 2, (
            "Step 22 failed: bucket after second create"
        )

        # A4. PUT overwrite IN PLACE — same resumeId, NO duplicate, position +
        # createdAt + title preserved, payload/template replaced, updatedAt bumped.
        before_put = client_units.get("/api/vault").json()["vault"]["savedResumes"]
        pos_before = next(i for i, item in enumerate(before_put) if item["id"] == resume_id_1)
        created_at_before = before_put[pos_before]["createdAt"]
        updated_at_before = before_put[pos_before]["updatedAt"]
        time.sleep(0.01)  # guarantee a distinct ISO microsecond stamp for the PUT
        unit1_v2 = {"firstname": "Ada V2", "projects": [{"projecttitle": "RAG Assistant"}]}
        put1 = client_units.put(f"/api/vault/resumes/{resume_id_1}", json={
            "data": unit1_v2, "template": "minimal",
        })
        assert put1.status_code == 200, f"Step 22 failed: PUT {put1.status_code}: {put1.text}"
        after_put = client_units.get("/api/vault").json()["vault"]["savedResumes"]
        assert len(after_put) == 2, (
            f"Step 22 failed: PUT duplicated the unit (bucket now {len(after_put)})"
        )
        pos_after = next(i for i, item in enumerate(after_put) if item["id"] == resume_id_1)
        assert pos_after == pos_before, "Step 22 failed: PUT moved the unit out of place"
        put_unit = put1.json()["resume"]
        assert put_unit["id"] == resume_id_1 and put_unit["title"] == "Data Analyst CV", (
            "Step 22 failed: PUT identity/title (title is PATCH-only)"
        )
        assert put_unit["data"] == unit1_v2 and put_unit["template"] == "minimal", (
            "Step 22 failed: PUT payload/template overwrite"
        )
        assert put_unit["createdAt"] == created_at_before, "Step 22 failed: PUT touched createdAt"
        assert put_unit["updatedAt"] > updated_at_before, "Step 22 failed: PUT did not bump updatedAt"
        # Optional partial overrides: omitted fields PRESERVE their stored value.
        put2 = client_units.put(f"/api/vault/resumes/{resume_id_1}", json={"data": {"firstname": "Ada V3"}})
        assert put2.status_code == 200 and put2.json()["resume"]["template"] == "minimal", (
            "Step 22 failed: omitted template override must preserve the stored value"
        )
        # 404 on unknown resumeId · 400 on empty data.
        assert client_units.put("/api/vault/resumes/does-not-exist", json={"data": {"a": 1}}).status_code == 404, (
            "Step 22 failed: PUT unknown id"
        )
        assert client_units.put(f"/api/vault/resumes/{resume_id_1}", json={"data": {}}).status_code == 400, (
            "Step 22 failed: PUT empty data"
        )
        # A5. PATCH rename IN PLACE — title only; id/payload/timestamps stable.
        before_rename = client_units.get("/api/vault").json()["vault"]["savedResumes"]
        rename_target = next(item for item in before_rename if item["id"] == resume_id_1)
        patch1 = client_units.patch(
            f"/api/vault/resumes/{resume_id_1}", json={"title": "Renamed CV"}
        )
        assert patch1.status_code == 200, f"Step 22 failed: PATCH {patch1.status_code}: {patch1.text}"
        after_rename = client_units.get("/api/vault").json()["vault"]["savedResumes"]
        assert len(after_rename) == 2, "Step 22 failed: PATCH changed the bucket length"
        renamed = patch1.json()["resume"]
        assert renamed["title"] == "Renamed CV" and renamed["id"] == resume_id_1, (
            "Step 22 failed: PATCH rename identity"
        )
        assert renamed["data"] == rename_target["data"], "Step 22 failed: PATCH touched the payload"
        assert renamed["updatedAt"] == rename_target["updatedAt"], (
            "Step 22 failed: PATCH (rename) must not bump updatedAt"
        )
        assert client_units.patch("/api/vault/resumes/does-not-exist", json={"title": "X"}).status_code == 404, (
            "Step 22 failed: PATCH unknown id"
        )
        assert client_units.patch(f"/api/vault/resumes/{resume_id_1}", json={"title": "  "}).status_code == 400, (
            "Step 22 failed: PATCH blank title"
        )

        # A6. DELETE — removes ONLY that resumeId; the other unit AND the
        # Master Vault profile sections stay untouched.
        del1 = client_units.delete(f"/api/vault/resumes/{resume_id_1}")
        assert del1.status_code == 200, f"Step 22 failed: DELETE {del1.status_code}: {del1.text}"
        del_body = del1.json()
        assert del_body["deleted"] is True and del_body["deletedId"] == resume_id_1, (
            "Step 22 failed: DELETE response"
        )
        assert len(del_body["savedResumes"]) == 1, "Step 22 failed: DELETE bucket length"
        remaining = client_units.get("/api/vault").json()["vault"]
        assert [item["id"] for item in remaining["savedResumes"]] == [resume_id_2], (
            "Step 22 failed: DELETE removed the wrong unit"
        )
        assert remaining["personalDetails"] == personal_before, (
            "Step 22 failed: DELETE touched the Master Vault profile sections"
        )
        assert client_units.delete("/api/vault/resumes/does-not-exist").status_code == 404, (
            "Step 22 failed: DELETE unknown id"
        )

        # A7. Legacy FINAL v2 endpoint stays live on the same bucket — and the
        # legacy item is served with label/resumeData like always.
        legacy_post = client_units.post("/api/vault/artifacts/resume", json={
            "label": "Legacy CV", "template": "classic", "resumeData": {"firstname": "Old"},
        })
        assert legacy_post.status_code == 200, f"Step 22 failed: legacy POST {legacy_post.status_code}"
        assert len(legacy_post.json()["savedResumes"]) == 2, "Step 22 failed: legacy bucket length"
        legacy_item = next(
            item for item in client_units.get("/api/vault").json()["vault"]["savedResumes"]
            if item["label"] == "Legacy CV"
        )
        assert legacy_item["resumeData"] == {"firstname": "Old"}, (
            "Step 22 failed: legacy resumeData alias on the legacy endpoint item"
        )

        # A8. Clean 10-slot cap — the 11th atomic create is a 409 (never a
        # silent FIFO eviction of an existing file).
        for index in range(8):  # bucket currently holds 2 → fill to 10
            fill = client_units.post(
                "/api/vault/resumes",
                json={"title": f"Filler {index}", "data": {"n": index}},
            )
            assert fill.status_code == 200, f"Step 22 failed: filler {index} {fill.status_code}"
        assert len(client_units.get("/api/vault").json()["vault"]["savedResumes"]) == 10, (
            "Step 22 failed: bucket did not reach the 10-slot cap"
        )
        overflow = client_units.post(
            "/api/vault/resumes", json={"title": "One Too Many", "data": {"n": 99}}
        )
        assert overflow.status_code == 409, f"Step 22 failed: overflow status {overflow.status_code}"
        assert "full" in overflow.json()["detail"].lower(), (
            "Step 22 failed: overflow detail is not actionable"
        )
        assert len(client_units.get("/api/vault").json()["vault"]["savedResumes"]) == 10, (
            "Step 22 failed: the rejected create still evicted a file"
        )
    print(
        "Atomic resume units: POST create (resumeId + unit contract) · PUT overwrite IN PLACE "
        "(no duplicate, position/createdAt preserved) · PATCH rename · DELETE (profile + other units intact) · "
        "10-slot cap 409 · legacy label/resumeData aliases + legacy endpoint intact"
    )
    # --- Part B — adaptive Garud retry (progressive timeouts + backoff) --------
    # Duck-typed fake upstream errors (the helper detects timeouts by type name /
    # message and retryable statuses via .status_code — the same seam the real
    # openai SDK exceptions present to the wrapper).
    class FakeNimTimeoutError(Exception):
        """Type name contains 'Timeout' -> retryable, per _is_retryable_garud_error."""

    class FakeNimStatusError(Exception):
        def __init__(self, status_code):
            super().__init__(f"upstream status {status_code}")
            self.status_code = status_code

    assert step6.GARUD_RETRY_TIMEOUTS == (20.0, 35.0, 45.0), (
        "Step 22 failed: progressive timeout schedule"
    )
    assert step6.GARUD_RETRY_BACKOFFS == (0.8, 1.6), (
        "Step 22 failed: jittered backoff bases"
    )
    assert step6.GARUD_RETRYABLE_STATUSES == frozenset({429, 502, 503, 504}), (
        "Step 22 failed: retryable statuses (502 must be included)"
    )

    def _ok_completion(summary='{"selectedIds": {}, "matchSummary": "ok"}'):
        choice = MagicMock()
        choice.message.content = summary
        completion = MagicMock()
        completion.choices = [choice]
        return completion

    retry_messages = [{"role": "user", "content": "dense multi-track JD"}]
    model_env = {
        "NVIDIA_RESUME_MODEL": "qwen-test",
        "NVIDIA_FALLBACK_MODEL": "gemma-test",
        # Deterministic cascade: no secondary providers configured.
        "OPENROUTER_API_KEY": "",
        "GROQ_API_KEY": "",
        "GEMINI_API_KEY": "",
    }

    # B1. Two retryable failures (timeout, then 429) -> 3rd attempt succeeds on
    # the fallback model with the full progressive timeout schedule + backoff.
    fake_client_b1 = MagicMock()
    fake_client_b1.chat.completions.create = MagicMock(
        side_effect=[FakeNimTimeoutError("slow"), FakeNimStatusError(429), _ok_completion()]
    )
    log_buffer = io.StringIO()
    with patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep") as mock_sleep_b1, \
         contextlib.redirect_stdout(log_buffer):
        result_b1 = step6._garud_chat_completion(
            fake_client_b1, retry_messages, max_tokens=900
        )
    calls_b1 = fake_client_b1.chat.completions.create.call_args_list
    assert len(calls_b1) == 3, f"Step 22 failed: B1 attempt count {len(calls_b1)}"
    assert [c.kwargs["timeout"] for c in calls_b1] == [20.0, 35.0, 45.0], (
        "Step 22 failed: B1 progressive timeouts"
    )
    assert [c.kwargs["model"] for c in calls_b1] == [
        "qwen-test", "gemma-test", "gemma-test",
    ], "Step 22 failed: B1 primary -> fallback model switch"
    assert all(c.kwargs["max_tokens"] == 900 for c in calls_b1), (
        "Step 22 failed: B1 max_tokens passthrough"
    )
    sleep_values_b1 = [c.args[0] for c in mock_sleep_b1.call_args_list]
    assert len(sleep_values_b1) == 2, "Step 22 failed: B1 backoff count"
    assert 0.8 * 0.85 - 1e-9 <= sleep_values_b1[0] <= 0.8 * 1.15 + 1e-9, (
        f"Step 22 failed: B1 jittered 0.8s backoff {sleep_values_b1[0]}"
    )
    assert 1.6 * 0.85 - 1e-9 <= sleep_values_b1[1] <= 1.6 * 1.15 + 1e-9, (
        f"Step 22 failed: B1 jittered 1.6s backoff {sleep_values_b1[1]}"
    )
    logs_b1 = log_buffer.getvalue()
    assert "[garud] attempt 1/3 timed out after 20s" in logs_b1 and "retrying" in logs_b1, (
        f"Step 22 failed: B1 attempt logs: {logs_b1!r}"
    )
    assert "attempt 2/3" in logs_b1 and "attempt 3/3 succeeded" in logs_b1, (
        f"Step 22 failed: B1 later attempt logs: {logs_b1!r}"
    )
    # B2. Every attempt fails -> structured, actionable error ONLY after all 3.
    fake_client_b2 = MagicMock()
    fake_client_b2.chat.completions.create = MagicMock(side_effect=FakeNimTimeoutError("down"))
    with patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep") as mock_sleep_b2, \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            step6._garud_chat_completion(fake_client_b2, retry_messages)
            raise AssertionError("Step 22 failed: B2 total failure did not raise")
        except step6.GarudGatewayOverloadedError as exc:
            assert isinstance(exc, step6.ResumeGeneratorUpstreamError), (
                "Step 22 failed: B2 overloaded error must subclass the upstream error"
            )
            message = str(exc)
            assert "3 attempts" in message and "attempt 3/3" in message, (
                f"Step 22 failed: B2 structured message: {message!r}"
            )
            assert "20s" in message and "35s" in message and "45s" in message, (
                f"Step 22 failed: B2 schedule in message: {message!r}"
            )
            assert "retry" in message.lower(), f"Step 22 failed: B2 retry guidance: {message!r}"
    assert fake_client_b2.chat.completions.create.call_count == 3, (
        "Step 22 failed: B2 attempt count"
    )
    assert mock_sleep_b2.call_count == 2, "Step 22 failed: B2 backoff count"

    # B3. Non-retryable error (HTTP 400) -> FAILS FAST (1 attempt, no backoff).
    fake_client_b3 = MagicMock()
    fake_client_b3.chat.completions.create = MagicMock(side_effect=FakeNimStatusError(400))
    with patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep") as mock_sleep_b3, \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            step6._garud_chat_completion(fake_client_b3, retry_messages)
            raise AssertionError("Step 22 failed: B3 did not raise")
        except step6.ResumeGeneratorUpstreamError:
            pass
    assert fake_client_b3.chat.completions.create.call_count == 1, (
        "Step 22 failed: B3 must fail fast on a non-retryable status"
    )
    assert mock_sleep_b3.call_count == 0, "Step 22 failed: B3 slept on a non-retryable error"

    # B4. End-to-end through the QuickCraft auto-select entry point: the first
    # attempt times out, the fallback-model retry succeeds, the deterministic
    # pruning contract still holds.
    retry_vault = {
        "personalDetails": {"firstname": "Ada", "lastname": "L", "currRole": "Analyst"},
        "education": [{"vault_id": "edu-1", "organisation": "IIT", "degree": "B.Tech"}],
        "experiences": [], "projects": [], "technicalSkills": [],
        "responsibilities": [], "achievements": [],
    }
    fake_client_b4 = MagicMock()
    fake_client_b4.chat.completions.create = MagicMock(
        side_effect=[FakeNimTimeoutError("slow network"), _ok_completion()]
    )
    with patch.object(step8, "_create_nim_client", return_value=fake_client_b4), \
         patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        select_response = step8.generate_quickcraft_auto_select(
            QuickCraftAutoSelectRequest(
                jobDescription="Data analyst role with Python, SQL and Power BI.",
                currentCanvasIds=[],
            ),
            retry_vault,
        )
    calls_b4 = fake_client_b4.chat.completions.create.call_args_list
    assert len(calls_b4) == 2 and [c.kwargs["timeout"] for c in calls_b4] == [20.0, 35.0], (
        "Step 22 failed: B4 auto-select retry schedule"
    )
    assert select_response.selectedIds.get("personalDetails") == ["personalDetails"], (
        "Step 22 failed: B4 deterministic sentinel after retry"
    )

    print(
        "Garud adaptive retry: 3 attempts · 20s->35s->45s progressive timeouts · "
        "jittered 0.8s/1.6s backoff · fallback model on timeout/429/502 · "
        "fail-fast on 400 · structured overloaded error on total failure · "
        '"[garud] attempt N/3" logs OK'
    )


test_step22_atomic_resume_units_and_garud_retry()
def test_step23_provider_cascade_and_local_fallback():
    # Purification — multi-provider cascade (502 failover + empty-response
    # guard + OpenRouter/Groq/Gemini chain), JD payload compaction, the
    # one-shot stricter-JSON retry and the deterministic local fallback that
    # keeps QuickCraft alive when EVERY AI gateway is down.
    import contextlib
    import io
    import os
    from unittest.mock import patch

    # pipeline.* instances — the SAME module objects the app's routes call
    # (bare-module patches never reach the HTTP seam; see Step 13's note).
    import pipeline.step6_resumeGenerator as pipeline_step6
    import pipeline.step8_quickcraftAutoSelect as step8
    from auth_vault_schemas import QuickCraftAutoSelectResponse
    from garud_local_fallback import (
        LOCAL_FALLBACK_REASON,
        local_jd_skill_extraction,
        local_quickcraft_auto_select,
    )

    print("\n===== STEP 23: PROVIDER CASCADE + LOCAL FALLBACK =====")

    class FakeNimStatusError(Exception):
        """Duck-typed upstream status error (same seam as Step 22)."""

        def __init__(self, status_code):
            super().__init__(f"upstream status {status_code}")
            self.status_code = status_code

    def _completion(content='{"selectedIds": {}, "matchSummary": "ok"}'):
        choice = MagicMock()
        choice.message.content = content
        completion = MagicMock()
        completion.choices = [choice]
        return completion

    def _empty_completion():
        completion = MagicMock()
        completion.choices = []
        return completion

    cascade_env = {
        "NVIDIA_RESUME_MODEL": "qwen-test",
        "NVIDIA_FALLBACK_MODEL": "gemma-test",
        # Deterministic cascade: no secondary providers configured.
        "OPENROUTER_API_KEY": "",
        "GROQ_API_KEY": "",
        "GEMINI_API_KEY": "",
    }
    messages = [{"role": "user", "content": "dense multi-track JD"}]

    # --- C1. 502 is retryable; primary 502 -> automatic failover succeeds ----
    assert step6.GARUD_RETRYABLE_STATUSES == frozenset({429, 502, 503, 504}), (
        "Step 23 failed: 502 Bad Gateway must be a retryable status"
    )
    assert step6.GARUD_RETRY_BACKOFFS == (0.8, 1.6), (
        "Step 23 failed: jittered backoff bases"
    )
    fake_502 = MagicMock()
    fake_502.chat.completions.create = MagicMock(
        side_effect=[FakeNimStatusError(502), _completion('{"ok": 1}')]
    )
    with patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep") as mock_sleep_c1, \
         contextlib.redirect_stdout(io.StringIO()) as log_c1:
        step6._garud_chat_completion(fake_502, messages)
    calls_c1 = fake_502.chat.completions.create.call_args_list
    assert [c.kwargs["model"] for c in calls_c1] == ["qwen-test", "gemma-test"], (
        "Step 23 failed: C1 502 failover must switch to the secondary model"
    )
    assert mock_sleep_c1.call_count == 1, "Step 23 failed: C1 backoff count"
    assert 0.8 * 0.85 - 1e-9 <= mock_sleep_c1.call_args.args[0] <= 0.8 * 1.15 + 1e-9, (
        f"Step 23 failed: C1 jittered 0.8s backoff {mock_sleep_c1.call_args.args[0]}"
    )
    assert "retrying" in log_c1.getvalue().lower(), "Step 23 failed: C1 retry log"

    # --- C2. Empty content (missing choices) -> guard moves to next model ----
    fake_empty = MagicMock()
    fake_empty.chat.completions.create = MagicMock(
        side_effect=[_empty_completion(), _completion('{"ok": 2}')]
    )
    with patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()) as log_c2:
        step6._garud_chat_completion(fake_empty, messages)
    calls_c2 = fake_empty.chat.completions.create.call_args_list
    assert [c.kwargs["model"] for c in calls_c2] == ["qwen-test", "gemma-test"], (
        "Step 23 failed: C2 empty-response guard model switch"
    )
    assert "empty response" in log_c2.getvalue().lower(), (
        f"Step 23 failed: C2 empty-response log: {log_c2.getvalue()!r}"
    )

    # --- C3. Multi-PROVIDER cascade: NVIDIA dead -> OpenRouter model succeeds -
    provider_env = dict(
        cascade_env, OPENROUTER_API_KEY="sk-or-test", OPENROUTER_MODEL="or-test-model"
    )
    or_client = MagicMock()
    or_client.chat.completions.create = MagicMock(return_value=_completion('{"ok": 3}'))
    primary_client = MagicMock()
    primary_client.chat.completions.create = MagicMock(
        side_effect=[FakeNimStatusError(502), FakeNimStatusError(503)]
    )
    with patch.dict(os.environ, provider_env, clear=False), \
         patch("time.sleep"), \
         patch.object(step6, "OpenAI", side_effect=lambda **kwargs: or_client), \
         contextlib.redirect_stdout(io.StringIO()):
        chain_c3 = step6._garud_chain_for(primary_client)
        step6._garud_chat_completion(primary_client, messages, chain=chain_c3)
    assert [model for _client, model in chain_c3] == [
        "qwen-test", "gemma-test", "or-test-model",
    ], f"Step 23 failed: C3 chain order {[m for _c, m in chain_c3]}"
    assert chain_c3[2][0] is or_client, "Step 23 failed: C3 provider client wiring"
    assert or_client.chat.completions.create.call_count == 1, (
        "Step 23 failed: C3 attempt 3 must reach the OpenRouter endpoint"
    )
    assert [
        c.kwargs["model"] for c in primary_client.chat.completions.create.call_args_list
    ] == ["qwen-test", "gemma-test"], (
        "Step 23 failed: C3 cascade order on the primary client"
    )

    # --- C4. JD payload compaction: normalization + 5,000-char clean ceiling --
    assert step6.JD_PROMPT_MAX_CHARS == 5000, "Step 23 failed: JD ceiling band"
    assert step6._compact_jd_text("  short\n\n  JD  ") == "short JD", (
        "Step 23 failed: C4 whitespace normalization"
    )
    dense = "We are hiring a data analyst. " * 400  # ~12.4k chars
    messy = "  " + dense.replace(". ", ".\n\n   ") + "\n\n\n"
    compacted = step6._compact_jd_text(messy)
    assert len(compacted) <= 5000, f"Step 23 failed: C4 ceiling {len(compacted)}"
    assert "\n" not in compacted and "  " not in compacted, (
        "Step 23 failed: C4 normalization left whitespace runs"
    )
    assert compacted.endswith(".") and compacted == compacted.rstrip(), (
        "Step 23 failed: C4 clean sentence-boundary cut"
    )

    # --- C5. Stricter-JSON retry: fence/prose garbage -> reminder -> valid ----
    fake_json = MagicMock()
    fake_json.chat.completions.create = MagicMock(
        side_effect=[
            _completion("```json\nnot json at all\n```"),
            _completion('{"recovered": true}'),
        ]
    )
    with patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()) as log_c5:
        parsed_c5 = step6._garud_json_completion(fake_json, messages, max_tokens=900)
    assert parsed_c5 == {"recovered": True}, "Step 23 failed: C5 recovery payload"
    calls_c5 = fake_json.chat.completions.create.call_args_list
    assert len(calls_c5) == 2, "Step 23 failed: C5 retry count"
    retry_messages = calls_c5[1].kwargs["messages"]
    assert (
        retry_messages[-1]["role"] == "user"
        and retry_messages[-1]["content"] == step6.GARUD_JSON_STRICT_REMINDER
    ), "Step 23 failed: C5 stricter JSON reminder message"
    assert retry_messages[-2]["role"] == "assistant", (
        "Step 23 failed: C5 assistant turn"
    )
    assert "stricter" in log_c5.getvalue().lower(), "Step 23 failed: C5 log"
    # Both attempts unparseable -> plain 502-class error (NOT gateway-class).
    fake_bad = MagicMock()
    fake_bad.chat.completions.create = MagicMock(
        return_value=_completion("still not json")
    )
    with patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            step6._garud_json_completion(fake_bad, messages)
            raise AssertionError("Step 23 failed: C5b double-bad-json did not raise")
        except step6.GarudGatewayOverloadedError:
            raise AssertionError(
                "Step 23 failed: C5b parse failure must stay 502-class"
            )
        except step6.ResumeGeneratorUpstreamError:
            pass

    # --- C6. All gateways 502 -> QuickCraft auto-select degrades to the
    #        deterministic LOCAL matcher: 200 OK + fallbackUsed flags. --------
    cascade_vault = {
        "personalDetails": {"firstname": "Ada", "lastname": "L", "currRole": "Analyst",
                            "email": "ada@example.com"},
        "education": [{"vault_id": "edu-1", "organisation": "IIT", "degree": "B.Tech CSE"}],
        "experiences": [
            {"vault_id": "exp-1", "jobtitle": "Data Analyst Intern", "employer": "Acme",
             "jobdescription": "Built dashboards with – Power BI and – SQL"},
            {"vault_id": "exp-2", "jobtitle": "Barista", "employer": "Cafe",
             "jobdescription": "Made coffee"},
        ],
        "projects": [
            {"vault_id": "proj-1", "projecttitle": "Analytics Hub",
             "projectdescription": "React + Node.js app",
             "skillstack": ["React", "Node.js", "MongoDB"]},
            {"vault_id": "proj-2", "projecttitle": "Poem Site",
             "projectdescription": "HTML poems", "skillstack": ["HTML"]},
        ],
        "technicalSkills": [{"vault_id": "skill-1", "category": "Languages",
                             "skillList": ["Python", "SQL"]}],
        "responsibilities": [{"vault_id": "resp-1", "position": "Tech Lead",
                              "organisation": "Club"}],
        "achievements": [{"vault_id": "ach-1", "achtitle": "Winner",
                          "achdesc": "Hackathon"}],
    }
    cascade_jd = (
        "Hiring a React developer who knows Node.js, MongoDB, REST APIs, Python and SQL. "
        "Data dashboards and analytics experience required."
    )
    dead_client = MagicMock()
    dead_client.chat.completions.create = MagicMock(
        side_effect=[FakeNimStatusError(502)] * 3
    )
    http = TestClient(app)
    with patch.object(step8, "_create_nim_client", return_value=dead_client), \
         patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()) as log_c6:
        resp_c6 = http.post(
            "/api/vault/quickcraft/auto-select",
            json={"jobDescription": cascade_jd, "vault": cascade_vault},
        )
    assert resp_c6.status_code == 200, (
        f"Step 23 failed: C6 status {resp_c6.status_code}: {resp_c6.text}"
    )
    body_c6 = resp_c6.json()
    assert body_c6["fallbackUsed"] is True, "Step 23 failed: C6 fallbackUsed flag"
    assert body_c6["fallbackReason"] == LOCAL_FALLBACK_REASON, (
        f"Step 23 failed: C6 fallbackReason {body_c6['fallbackReason']!r}"
    )
    assert set(body_c6.keys()) == {
        "selectedIds", "matchSummary", "warnings", "fallbackUsed", "fallbackReason",
    }, "Step 23 failed: C6 response contract keys"
    sel_c6 = body_c6["selectedIds"]
    universe = {"personalDetails", "edu-1", "exp-1", "exp-2", "proj-1", "proj-2",
                "skill-1", "resp-1", "ach-1"}
    assert {i for ids in sel_c6.values() for i in ids} <= universe, (
        "Step 23 failed: C6 non-vault id returned"
    )
    assert sel_c6["personalDetails"] == ["personalDetails"], "Step 23 failed: C6 sentinel"
    assert sel_c6["projects"][0] == "proj-1", (
        f"Step 23 failed: C6 JD-matching project ranking {sel_c6['projects']}"
    )
    assert sel_c6["experiences"] == ["exp-1"], (
        f"Step 23 failed: C6 experience ranking {sel_c6['experiences']}"
    )
    assert sel_c6["technicalSkills"] == ["skill-1"], (
        "Step 23 failed: C6 skill-category ranking"
    )
    assert (
        sel_c6["education"] == ["edu-1"]
        and sel_c6["responsibilities"] == ["resp-1"]
        and sel_c6["achievements"] == ["ach-1"]
    ), "Step 23 failed: C6 min-1 backfills"
    assert body_c6["matchSummary"].startswith("Fast local matcher"), (
        f"Step 23 failed: C6 summary {body_c6['matchSummary']!r}"
    )
    assert any("local matcher" in w.lower() for w in body_c6["warnings"]), (
        "Step 23 failed: C6 fallback warning missing"
    )
    assert dead_client.chat.completions.create.call_count == 3, (
        "Step 23 failed: C6 cascade attempt count"
    )
    assert "local matcher engaged" in log_c6.getvalue().lower(), "Step 23 failed: C6 log"

    # --- C7. Generative exhaustion -> clean 503 (never a raw 502/HTML) -------
    dead_draft_client = MagicMock()
    dead_draft_client.chat.completions.create = MagicMock(
        side_effect=[FakeNimStatusError(502)] * 3
    )
    with patch.object(pipeline_step6, "_create_nim_client", return_value=dead_draft_client), \
         patch.dict(os.environ, cascade_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        draft_resp = http.post(
            "/generate-resume-draft",
            json={
                "resume_text": "Ada Lovelace. Data analyst. Python, SQL. Built dashboards.",
                "job_description": "Data analyst role. Python, SQL, Power BI.",
            },
        )
    assert draft_resp.status_code == 503, f"Step 23 failed: C7 status {draft_resp.status_code}"
    detail_c7 = draft_resp.json().get("detail", "")
    assert detail_c7.startswith("AI gateway temporarily overloaded on this network."), (
        f"Step 23 failed: C7 friendly 503 detail: {detail_c7!r}"
    )
    lowered_c7 = detail_c7.lower()
    assert "<html" not in lowered_c7 and "<!doctype" not in lowered_c7 and "<body" not in lowered_c7, (
        "Step 23 failed: C7 raw HTML leaked into the 503 detail"
    )

    # --- C8. Local matcher unit: determinism + canonical skill ranking -------
    assert LOCAL_FALLBACK_REASON == "AI gateway busy — used fast local matcher"
    jd_skills_c8 = local_jd_skill_extraction(
        "Needs Python, SQL, Power BI and scikit-learn experience."
    )
    assert {"Python", "SQL", "Power BI"} <= set(jd_skills_c8), (
        f"Step 23 failed: C8 JD skill extraction {jd_skills_c8}"
    )
    labels_c8 = step8._vault_entry_labels(cascade_vault)
    placed_c8 = {section: [] for section in labels_c8}
    sel_a, summary_a, _warn_a = local_quickcraft_auto_select(
        cascade_jd, cascade_vault, labels_c8, placed_c8, step8.QUICKCRAFT_SECTION_CAPS
    )
    sel_b, summary_b, _warn_b = local_quickcraft_auto_select(
        cascade_jd, cascade_vault, labels_c8, placed_c8, step8.QUICKCRAFT_SECTION_CAPS
    )
    assert sel_a == sel_b and summary_a == summary_b, "Step 23 failed: C8 determinism"
    assert sel_a["projects"][0] == "proj-1" and sel_a["experiences"] == ["exp-1"], (
        f"Step 23 failed: C8 ranking {sel_a}"
    )
    assert summary_a.startswith("Fast local matcher"), "Step 23 failed: C8 summary"

    # --- C9. Schema round-trip: fallback flags default False/"" --------------
    dumped_c9 = QuickCraftAutoSelectResponse(selectedIds={"a": ["b"]}).model_dump()
    assert dumped_c9["fallbackUsed"] is False and dumped_c9["fallbackReason"] == "", (
        "Step 23 failed: C9 healthy-path defaults"
    )
    assert set(dumped_c9.keys()) == {
        "selectedIds", "matchSummary", "warnings", "fallbackUsed", "fallbackReason",
    }, "Step 23 failed: C9 model keys"

    print(
        "Provider cascade: 502/503 failover · empty-content guard · "
        "OpenRouter/Groq/Gemini chain · jittered 0.8s/1.6s backoff · "
        "JD compaction <=5000 · stricter-JSON retry OK"
    )
    print(
        "Local fallback: all-gateways-502 -> 200 fallbackUsed=true (valid vault items) · "
        "generative exhaustion -> clean 503 · deterministic local ranking OK"
    )


test_step23_provider_cascade_and_local_fallback()
# ===========================================================================
# Step 24 (Phase 1): 60-char organisation cap · the optional
# organisationalEmail personal key · the strict ISO + mandatory POR date
# contract (validator unit + PUT /api/vault 422) · the /create_resume →
# /edit_resume route rename with the legacy <Navigate replace> redirect.
# Fully offline — the Google-verify seam and the MongoDB layer are patched.
# ===========================================================================
def test_step24_org_cap_orgemail_por_dates_edit_resume_route():
    import copy
    import os
    from unittest.mock import AsyncMock, MagicMock, patch

    import auth_routes
    import auth_session
    import vault_store
    from auth_session import PERSONAL_DETAILS_KEYS
    from pipeline.step6_resumeGenerator import TOP_LEVEL_KEYS, sanitize_resume_draft

    print("\n===== STEP 24: ORG CAP + ORGANISEMAILEMAIL + POR DATES + /EDIT_RESUME =====")

    # --- 1. 60-char organisation cap (step6 scalar limits + draft sanitize) --
    limits = dict(step6._SCALAR_FIELD_LIMITS)
    assert limits["currOrg"] == 60, f"Step 24 failed: currOrg cap {limits['currOrg']} != 60"
    org_60 = "A" * 60
    draft_ok, _w_ok, _s_ok = sanitize_resume_draft({"currOrg": org_60})
    assert draft_ok["currOrg"] == org_60, "Step 24 failed: a 60-char org was clamped"
    draft_over, _w_over, _s_over = sanitize_resume_draft({"currOrg": "A" * 61})
    assert draft_over["currOrg"] == "A" * 60, "Step 24 failed: 61-char org not clamped to 60"

    # --- 2. organisationalEmail — canonical key on BOTH schemas --------------
    assert "organisationalEmail" in PERSONAL_DETAILS_KEYS, (
        "Step 24 failed: vault personalDetails schema missing organisationalEmail"
    )
    assert "organisationalEmail" in TOP_LEVEL_KEYS, (
        "Step 24 failed: draft schema missing organisationalEmail"
    )
    cleaned_personal = vault_store.sanitize_vault_payload({
        "personalDetails": {
            "email": "primary@example.com",
            "organisationalEmail": "org@company.com",
            "bogusKey": "must be dropped",
        },
    })["personalDetails"]
    assert cleaned_personal["organisationalEmail"] == "org@company.com", (
        "Step 24 failed: organisationalEmail not preserved by the vault sanitize"
    )
    assert "bogusKey" not in cleaned_personal, (
        "Step 24 failed: strict personalDetails schema leak"
    )
    # Strict email regex warning: malformed non-empty value warns; a clean
    # address (and an empty one) stays silent.
    _d_bad, warns_bad, _g_bad = sanitize_resume_draft({"organisationalEmail": "not-an-email"})
    assert any("organisationalEmail" in w for w in warns_bad), (
        "Step 24 failed: no malformed-organisationalEmail warning"
    )
    _d_good, warns_good, _g_good = sanitize_resume_draft(
        {"organisationalEmail": "ap23chb0b05@student.nitw.ac.in"}
    )
    assert not any("organisationalEmail" in w for w in warns_good), (
        "Step 24 failed: valid organisationalEmail wrongly warned"
    )

    # --- 3. POR/Projects dates: strict ISO normalization + mandatory validator -
    normalized = vault_store.sanitize_vault_payload({
        "projects": [
            {"projecttitle": "P1", "startDate": "2024-09", "endDate": "2024-11-30"},
            {"projecttitle": "P2", "startDate": "Sep 2024", "endDate": ""},
        ],
        "responsibilities": [
            {"position": "Lead", "startDate": "2024-09", "endDate": "2025-04"},
            {"position": "Current Role", "startDate": "2024", "endDate": "", "isCurrent": True},
        ],
        # Education/experiences keep the store-as-entered policy (scoped rule).
        "education": [{"organisation": "IIT", "startDate": "2023"}],
    })
    assert normalized["projects"][0]["startDate"] == "2024-09-01", (
        "Step 24 failed: YYYY-MM project start not normalized"
    )
    assert normalized["projects"][1]["startDate"] == "2024-09-01", (
        "Step 24 failed: 'Sep 2024' project start not normalized"
    )
    assert normalized["responsibilities"][0]["startDate"] == "2024-09-01" and (
        normalized["responsibilities"][0]["endDate"] == "2025-04-01"
    ), "Step 24 failed: POR legacy dates not normalized"
    assert normalized["responsibilities"][1]["endDate"] == "Present", (
        "Step 24 failed: empty end date of a current entry not bound to 'Present'"
    )
    assert normalized["education"][0]["startDate"] == "2023", (
        "Step 24 failed: education dates must stay store-as-entered (scoped rule)"
    )
    assert vault_store.validate_responsibility_dates(normalized) == [], (
        f"Step 24 failed: valid normalized vault rejected: "
        f"{vault_store.validate_responsibility_dates(normalized)}"
    )
    # Mandatory + malformed errors; ghost entries never block.
    date_errors = vault_store.validate_responsibility_dates({
        "responsibilities": [
            {"position": "Lead", "startDate": "", "endDate": ""},
            {"position": "Bad", "startDate": "Sep 2024", "endDate": "2025-04"},
            {},  # ghost — added but untouched; never blocks a save
        ],
    })
    assert len(date_errors) == 4, f"Step 24 failed: expected 4 date errors, got {date_errors}"
    assert any("startDate is mandatory" in e for e in date_errors), (
        "Step 24 failed: missing blank-startDate error"
    )
    assert any("endDate is mandatory" in e for e in date_errors), (
        "Step 24 failed: missing blank-endDate error"
    )
    assert sum(1 for e in date_errors if "strict YYYY-MM-DD" in e) == 2, (
        "Step 24 failed: missing malformed-date errors"
    )
    # --- 4. PUT /api/vault enforces the contract with HTTP 422 ----------------
    os.environ["JWT_SECRET_KEY"] = "step24-test-secret"
    os.environ["GOOGLE_CLIENT_ID"] = "step24-test-client-id.apps.googleusercontent.com"
    google_payload = {
        "sub": "google-sub-step24", "email": "step24@example.com",
        "given_name": "Step", "family_name": "TwentyFour", "name": "Step TwentyFour",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        return copy.deepcopy(fake_user) if query.get("google_sub") == fake_user["google_sub"] else None

    async def fake_users_update_one(query, update, upsert=False):
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.setdefault(uid, {})
        doc.update(copy.deepcopy(update.get("$set", {})))
        return MagicMock(modified_count=1)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    client24 = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login24 = client24.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login24.status_code == 200, f"Step 24 failed: login {login24.status_code}"

        put_bad = client24.put("/api/vault", json={
            "responsibilities": [
                {"position": "Lead", "startDate": "", "endDate": ""},
                {"position": "Broken", "startDate": "Sep 2024", "endDate": "garbage"},
            ],
        })
        assert put_bad.status_code == 422, (
            f"Step 24 failed: invalid POR dates must 422, got {put_bad.status_code}"
        )
        detail24 = put_bad.json().get("detail", "")
        # sanitize_vault_payload normalizes/malformed-blanks the dates BEFORE
        # the validator runs ("Sep 2024" → valid ISO; "garbage" → ""), so the
        # HTTP-level 422 carries the MANDATORY-blank errors; the strict-format
        # branch is the defensive backstop asserted at the unit level above.
        assert "startDate is mandatory" in detail24 and "endDate is mandatory" in detail24, (
            f"Step 24 failed: 422 detail lacks the field errors: {detail24!r}"
        )

        put_good = client24.put("/api/vault", json={
            "personalDetails": {"organisationalEmail": "org@company.com"},
            "responsibilities": [
                {"position": "Lead", "startDate": "2024-09", "endDate": "Present", "isCurrent": True},
            ],
        })
        assert put_good.status_code == 200, (
            f"Step 24 failed: valid POR save rejected {put_good.status_code}: {put_good.text}"
        )
        stored24 = put_good.json()["vault"]
        assert stored24["personalDetails"]["organisationalEmail"] == "org@company.com", (
            "Step 24 failed: organisationalEmail lost on the HTTP round-trip"
        )
        assert stored24["responsibilities"][0]["startDate"] == "2024-09-01", (
            "Step 24 failed: HTTP save did not ISO-normalize the POR start date"
        )
        # Ghost POR cards never block a save (completion-model ghost rule).
        put_ghost = client24.put("/api/vault", json={"responsibilities": [{}]})
        assert put_ghost.status_code == 200, (
            f"Step 24 failed: ghost POR entry blocked the save: {put_ghost.status_code}"
        )

    # --- 5. /create_resume → /edit_resume route rename (frontend source) ------
    app_jsx_path = BACKEND_ROOT.parent / "VyaparDock" / "src" / "App.jsx"
    assert app_jsx_path.exists(), f"Step 24 failed: frontend App.jsx not found at {app_jsx_path}"
    app_jsx = app_jsx_path.read_text(encoding="utf-8")
    assert 'path: "/edit_resume"' in app_jsx, (
        "Step 24 failed: canonical /edit_resume route missing from App.jsx"
    )
    assert 'path: "/create_resume"' not in app_jsx, (
        "Step 24 failed: legacy /create_resume is still the canonical route"
    )
    assert "'/create_resume/*'" in app_jsx and "canonicalPrefix='/edit_resume'" in app_jsx, (
        "Step 24 failed: the /create_resume legacy redirect is missing"
    )
    assert "<Navigate to={`${canonicalPrefix}${subPath}`} replace" in app_jsx, (
        "Step 24 failed: the legacy redirect is not a <Navigate replace>"
    )

    print(
        "Org cap: currOrg 60 (clamp exact) OK | organisationalEmail: 14-key vault + "
        "20-key draft + strict email warning OK | POR dates: ISO normalization + "
        "mandatory validator + HTTP 422/200 + ghost-skip OK | /edit_resume canonical "
        "route + <Navigate replace> legacy redirect OK"
    )


test_step24_org_cap_orgemail_por_dates_edit_resume_route()
# ===========================================================================
# Step 25 (Phase 2): multi-provider failover + progressive retries + the
# deterministic LOCAL FALLBACK across every generative Garud endpoint —
# /api/resume/refine-entry and /api/vault/projects/ingest answer 200 OK +
# fallbackUsed when the full cascade (502 / empty-response) is exhausted,
# and the healthy AI path stays fallbackUsed: false. QuickCraft auto-pick's
# fallback is asserted in Step 23 (C6); /generate-resume-draft keeps its
# tested clean-503 contract (Step 23 C7); the Karman analysis is deterministic
# NLP with no LLM seam (immune by design). Fully offline — the OpenAI seam is
# patched, no network calls.
# ===========================================================================
def test_step25_garud_failover_and_local_fallback():
    import contextlib
    import io
    import json
    import os
    from unittest.mock import MagicMock, patch

    import pipeline.step7_projectIngest as pipeline_step7
    import pipeline.step9_entryRefiner as pipeline_step9
    from auth_vault_schemas import EntryRefineResponse, ProjectIngestResponse
    from pipeline.garud_local_fallback import LOCAL_FALLBACK_REASON

    print("\n===== STEP 25: GARUD FAILOVER + LOCAL FALLBACK (refine / ingest) =====")

    class FakeNimStatusError(Exception):
        """Duck-typed upstream status error (same seam as Step 22/23)."""

        def __init__(self, status_code):
            super().__init__(f"upstream status {status_code}")
            self.status_code = status_code

    def _ok_completion(content):
        choice = MagicMock()
        choice.message.content = content
        completion = MagicMock()
        completion.choices = [choice]
        return completion

    def _dead_client():
        """Every attempt answers a retryable 502 Bad Gateway."""
        client = MagicMock()
        client.chat.completions.create = MagicMock(
            side_effect=[FakeNimStatusError(502)] * 5
        )
        return client

    def _empty_client():
        """Every attempt answers 200 OK with a whitespace-only body."""
        client = MagicMock()
        client.chat.completions.create = MagicMock(return_value=_ok_completion("   "))
        return client

    def _healthy_client(content):
        client = MagicMock()
        client.chat.completions.create = MagicMock(return_value=_ok_completion(content))
        return client

    model_env = {
        "NVIDIA_RESUME_MODEL": "qwen-test",
        "NVIDIA_FALLBACK_MODEL": "gemma-test",
        # Deterministic cascade: no secondary providers configured.
        "OPENROUTER_API_KEY": "",
        "GROQ_API_KEY": "",
        "GEMINI_API_KEY": "",
    }
    http = TestClient(app)

    entry = {
        "jobtitle": "Data Analyst Intern",
        "employer": "Acme",
        "jobdescription": "– Built dashboards with Power BI\n– Wrote SQL queries",
    }

    # --- 1. refine-entry: 502 cascade exhaustion -> local fallback (200) -----
    with patch.object(pipeline_step9, "_create_nim_client", return_value=_dead_client()), \
         patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        resp = http.post("/api/resume/refine-entry", json={
            "section": "experiences", "mode": "moderate", "entry": entry,
        })
    assert resp.status_code == 200, (
        f"Step 25 failed: refine 502 fallback {resp.status_code}: {resp.text}"
    )
    body = resp.json()
    assert body["fallbackUsed"] is True, "Step 25 failed: refine fallbackUsed flag"
    assert body["fallbackReason"] == LOCAL_FALLBACK_REASON, (
        "Step 25 failed: refine fallbackReason"
    )
    # The entry's OWN text survives byte-faithfully (idempotent bullet format)
    # and every other key passes through — zero hallucination by construction.
    assert body["refinedEntry"]["jobdescription"] == entry["jobdescription"], (
        f"Step 25 failed: fallback rewrote the entry text: {body['refinedEntry']}"
    )
    assert body["refinedEntry"]["employer"] == "Acme", (
        "Step 25 failed: passthrough key lost"
    )
    assert any("gateway" in w.lower() for w in body["warnings"]), (
        f"Step 25 failed: no fallback warning: {body['warnings']}"
    )

    # --- 2. refine-entry: empty-response exhaustion -> same fallback ---------
    with patch.object(pipeline_step9, "_create_nim_client", return_value=_empty_client()), \
         patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        resp_empty = http.post("/api/resume/refine-entry", json={
            "section": "experiences", "mode": "moderate", "entry": entry,
        })
    assert resp_empty.status_code == 200 and resp_empty.json()["fallbackUsed"] is True, (
        "Step 25 failed: empty-response exhaustion did not fall back"
    )
    # --- 3. projects/ingest: 502 exhaustion -> deterministic local bullets ---
    readme = (
        "# Sales Dashboard\n"
        "- Built an ETL pipeline ingesting 50,000 events with Python and Airflow\n"
        "- Designed Power BI dashboards for 3 stakeholder teams\n"
        "Tech stack: Python, PostgreSQL, Power BI\n"
    )
    with patch.object(pipeline_step7, "_create_nim_client", return_value=_dead_client()), \
         patch.dict(os.environ, model_env, clear=False), \
         patch("time.sleep"), \
         contextlib.redirect_stdout(io.StringIO()):
        resp_ingest = http.post("/api/vault/projects/ingest", json={
            "projectType": "technical", "title": "", "rawText": readme,
            "proofUrl": "", "existingSkills": [],
        })
    assert resp_ingest.status_code == 200, (
        f"Step 25 failed: ingest 502 fallback {resp_ingest.status_code}: {resp_ingest.text}"
    )
    ingest_body = resp_ingest.json()
    assert ingest_body["fallbackUsed"] is True and (
        ingest_body["fallbackReason"] == LOCAL_FALLBACK_REASON
    ), "Step 25 failed: ingest fallback flags"
    assert 2 <= len(ingest_body["bullets"]) <= 4, (
        f"Step 25 failed: local bullet count {len(ingest_body['bullets'])}"
    )
    assert any("50,000" in b for b in ingest_body["bullets"]), (
        f"Step 25 failed: verbatim source bullet missing: {ingest_body['bullets']}"
    )
    assert {"Python", "PostgreSQL", "Power BI"} <= set(ingest_body["suggestedSkills"]), (
        f"Step 25 failed: dictionary-scan skills missing: {ingest_body['suggestedSkills']}"
    )
    # Metadata is NEVER guessed in fallback mode.
    assert ingest_body["extractedTitle"] == "" and (
        ingest_body["extractedStartDate"] == "" and ingest_body["extractedEndDate"] == ""
    ), "Step 25 failed: fallback guessed metadata"

    # --- 4. healthy AI path unaffected (fallbackUsed stays false) -------------
    refine_content = json.dumps({
        "refinedEntry": {
            "jobdescription": "– Built Power BI dashboards for 3 stakeholder teams",
        }
    })
    with patch.object(pipeline_step9, "_create_nim_client", return_value=_healthy_client(refine_content)), \
         patch.dict(os.environ, model_env, clear=False), \
         contextlib.redirect_stdout(io.StringIO()):
        resp_ok = http.post("/api/resume/refine-entry", json={
            "section": "experiences", "mode": "moderate", "entry": entry,
        })
    assert resp_ok.status_code == 200 and resp_ok.json()["fallbackUsed"] is False, (
        "Step 25 failed: healthy refine path flagged fallbackUsed"
    )
    assert resp_ok.json()["refinedEntry"]["jobdescription"].startswith("– Built Power BI"), (
        "Step 25 failed: healthy refine text not applied"
    )

    ingest_content = json.dumps({
        "bullets": ["Built an ETL pipeline with Python"],
        "candidate_skills": ["Python"],
        "extracted_title": "",
        "extracted_start_date": "",
        "extracted_end_date": "",
    })
    with patch.object(pipeline_step7, "_create_nim_client", return_value=_healthy_client(ingest_content)), \
         patch.dict(os.environ, model_env, clear=False), \
         contextlib.redirect_stdout(io.StringIO()):
        resp_ingest_ok = http.post("/api/vault/projects/ingest", json={
            "projectType": "technical", "title": "", "rawText": readme,
            "proofUrl": "", "existingSkills": [],
        })
    assert resp_ingest_ok.status_code == 200 and resp_ingest_ok.json()["fallbackUsed"] is False, (
        "Step 25 failed: healthy ingest path flagged fallbackUsed"
    )

    # --- 5. schema round-trip: fallback fields default False / "" ------------
    assert EntryRefineResponse().fallbackUsed is False and EntryRefineResponse().fallbackReason == ""
    assert ProjectIngestResponse().fallbackUsed is False and ProjectIngestResponse().fallbackReason == ""
    assert {"fallbackUsed", "fallbackReason"} <= set(EntryRefineResponse().model_dump())
    assert {"fallbackUsed", "fallbackReason"} <= set(ProjectIngestResponse().model_dump())

    print(
        "refine-entry: 502 + empty-response exhaustion -> 200 fallbackUsed (entry kept byte-faithful) | "
        "projects/ingest: 502 exhaustion -> 200 fallbackUsed (verbatim source bullets + dictionary-scan "
        "skills, metadata never guessed) | healthy paths fallbackUsed: false | schema defaults OK"
    )


test_step25_garud_failover_and_local_fallback()
def test_step26_storage_limits_atomic_delete_bulk_clears():
    """Phase 3 verification — parameterized per-user storage limits
    (maxStorageLimit default 10 / hard ceiling 20), the ATOMIC $pull
    single-resume delete (siblings + profile intact — the "delete wiped my
    resumes" regression), the bulk Clear-Storage endpoints, case-insensitive
    unique save names, the savedJobs bucket and the alias-shape response
    contract every storage mutation must serve.
    """
    import copy
    from unittest.mock import AsyncMock, MagicMock, patch

    import auth_routes
    import auth_session
    import vault_store

    print("\n===== STEP 26: STORAGE LIMITS + ATOMIC DELETE + BULK CLEARS =====")

    google_payload = {
        "sub": "google-sub-phase3-storage", "email": "storage@example.com",
        "given_name": "Priya", "family_name": "Storage", "name": "Priya Storage", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        merged = {**doc, **copy.deepcopy(update.get("$set", {}))}
        changed = bool(update.get("$set"))

        # $pull support — mirrors the real Mongo semantics the atomic
        # single-resume / single-job delete routes rely on, INCLUDING the
        # Phase 5 $or condition ({"$or": [{"jobId": t}, {"id": t}]}).
        def _pull_matches(item, condition):
            if not isinstance(item, dict) or not isinstance(condition, dict):
                return False
            if "$or" in condition:
                return any(_pull_matches(item, sub) for sub in condition["$or"])
            return all(
                str(item.get(key)) == str(value)
                for key, value in condition.items()
                if not key.startswith("$")
            )

        for field, condition in (update.get("$pull") or {}).items():
            current = merged.get(field)
            if isinstance(current, list) and isinstance(condition, dict):
                remaining = [item for item in current if not _pull_matches(item, condition)]
                if len(remaining) != len(current):
                    merged[field] = remaining
                    changed = True
        fake_doc_store[uid] = merged
        return MagicMock(modified_count=1 if changed else 0)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)

    client = TestClient(app)
    anon = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login.status_code == 200, f"Step 26 failed: login {login.status_code}"
        uid = google_payload["sub"]

        # --- 0. unauthenticated gates on every new surface -------------------
        for path in ("/api/vault/resumes", "/api/vault/jds", "/api/vault/jobs",
                     "/api/vault/jobs/whatever"):
            assert anon.delete(path).status_code == 401, (
                f"Step 26 failed: unauthenticated DELETE {path}"
            )
        assert anon.post("/api/vault/jobs", json={"title": "Sneaky"}).status_code == 401, (
            "Step 26 failed: unauthenticated job save"
        )

        # --- A. default maxStorageLimit = 10 (hard-ceiling base) -------------
        assert client.get("/api/vault").json()["maxStorageLimit"] == 10, (
            "Step 26 failed: default storage limit"
        )

        def make_unit(i):
            return client.post("/api/vault/resumes", json={
                "title": f"CV Number {i}", "data": {"firstname": f"P3-{i}"},
                "template": "classic",
            })

        ids = []
        for i in range(10):
            res = make_unit(i)
            assert res.status_code == 200, f"Step 26 failed: create {i}: {res.text}"
            ids.append(res.json()["resume"]["id"])
        overflow = make_unit(10)
        assert overflow.status_code == 409, "Step 26 failed: 11th create not 409"
        assert "full" in overflow.json()["detail"].lower(), (
            "Step 26 failed: full-bucket 409 message"
        )
        # "Save Resume to Vault" in-place PUT stays ALLOWED at the cap.
        at_cap_put = client.put(f"/api/vault/resumes/{ids[0]}",
                                json={"data": {"firstname": "CapPut"}})
        assert at_cap_put.status_code == 200, "Step 26 failed: PUT at cap rejected"
        # --- B. ATOMIC $pull delete — siblings + profile structurally intact -
        vault_before_del = client.get("/api/vault").json()["vault"]
        personal_before = copy.deepcopy(vault_before_del["personalDetails"])
        # Bucket order is NEWEST-FIRST — capture it so the post-delete sibling
        # comparison is order-faithful (not creation order).
        bucket_ids_before = [item["id"] for item in vault_before_del["savedResumes"]]
        victim = ids[3]
        del_res = client.delete(f"/api/vault/resumes/{victim}")
        assert del_res.status_code == 200, (
            f"Step 26 failed: atomic delete {del_res.status_code}: {del_res.text}"
        )
        del_body = del_res.json()
        assert del_body["deleted"] is True and del_body["deletedId"] == victim, (
            "Step 26 failed: delete response identity"
        )
        assert len(del_body["savedResumes"]) == 9, "Step 26 failed: delete bucket length"
        # REGRESSION GUARD — the response serves the FULL alias shape
        # (label/resumeData mirrors): the old strict-shape response overwrote
        # the client list with mirror-less items and blanked every sibling
        # thumbnail (the "delete wiped my resumes" regression).
        assert all(
            "label" in item and "resumeData" in item and "data" in item
            for item in del_body["savedResumes"]
        ), "Step 26 failed: delete response missing alias mirrors"
        remaining = client.get("/api/vault").json()["vault"]["savedResumes"]
        assert victim not in [item["id"] for item in remaining], (
            "Step 26 failed: victim still stored"
        )
        assert [i for i in bucket_ids_before if i != victim] == [
            item["id"] for item in remaining
        ], "Step 26 failed: sibling identity/order changed after $pull"
        vault_after_del = client.get("/api/vault").json()["vault"]
        assert vault_after_del["personalDetails"] == personal_before, (
            "Step 26 failed: delete touched the Master Vault profile"
        )
        assert client.delete("/api/vault/resumes/does-not-exist").status_code == 404, (
            "Step 26 failed: unknown-id delete"
        )

        # --- C. unique save names — case-insensitive collisions rejected -----
        exact_dup = client.post("/api/vault/resumes",
                                json={"title": "CV Number 1", "data": {"a": 1}})
        assert exact_dup.status_code == 409, "Step 26 failed: exact duplicate accepted"
        assert "unique" in exact_dup.json()["detail"].lower(), (
            "Step 26 failed: duplicate-name warning missing"
        )
        spaced_dup = client.post("/api/vault/resumes",
                                 json={"title": "  cv NUMBER 1  ", "data": {"a": 1}})
        assert spaced_dup.status_code == 409, (
            "Step 26 failed: case/whitespace duplicate accepted"
        )
        rename_clash = client.patch(f"/api/vault/resumes/{ids[4]}",
                                    json={"title": "cv number 0"})
        assert rename_clash.status_code == 409, "Step 26 failed: rename collision accepted"
        self_rename = client.patch(f"/api/vault/resumes/{ids[4]}",
                                   json={"title": "CV Number 4"})
        assert self_rename.status_code == 200, "Step 26 failed: self-rename rejected"
        ok_rename = client.patch(f"/api/vault/resumes/{ids[4]}",
                                 json={"title": "Fresh Name P3"})
        assert ok_rename.status_code == 200 and ok_rename.json()["resume"]["title"] == "Fresh Name P3", (
            "Step 26 failed: unique rename"
        )

        # --- D. per-user maxStorageLimit override + hard ceiling 20 ----------
        fake_doc_store[uid]["maxStorageLimit"] = 20
        assert client.get("/api/vault").json()["maxStorageLimit"] == 20, (
            "Step 26 failed: premium limit 20 not served"
        )
        # Auto-minted timestamp names stay unique (deterministic suffix —
        # two blank-title saves in the same minute never collide).
        auto1 = client.post("/api/vault/resumes", json={"title": "", "data": {"a": 1}})
        auto2 = client.post("/api/vault/resumes", json={"title": "", "data": {"a": 2}})
        assert auto1.status_code == 200 and auto2.status_code == 200, (
            "Step 26 failed: auto-minted name rejected at limit 20"
        )
        assert auto1.json()["resume"]["title"] != auto2.json()["resume"]["title"], (
            "Step 26 failed: same-minute auto-minted names collide"
        )
        # Fill to the ceiling (9 + 2 auto-minted = 11 → 9 more → 20).
        for i in range(9):
            res = client.post("/api/vault/resumes",
                              json={"title": f"Ceiling CV {i}", "data": {"n": i}})
            assert res.status_code == 200, f"Step 26 failed: fill to ceiling {i}: {res.text}"
        over = client.post("/api/vault/resumes",
                           json={"title": "One Too Many", "data": {"n": 99}})
        assert over.status_code == 409, "Step 26 failed: create past the 20 ceiling"
        # A profile PUT PRESERVES the stored cap (never client-influenced).
        put_vault = client.put("/api/vault", json={"personalDetails": {"firstname": "CeilingCheck"}})
        assert put_vault.status_code == 200 and put_vault.json()["maxStorageLimit"] == 20, (
            "Step 26 failed: PUT /api/vault wiped maxStorageLimit"
        )
        # Hard ceiling clamp (99 → 20) + malformed-value fallback (→ 10).
        fake_doc_store[uid]["maxStorageLimit"] = 99
        assert client.get("/api/vault").json()["maxStorageLimit"] == 20, (
            "Step 26 failed: ceiling clamp (99 → 20)"
        )
        fake_doc_store[uid]["maxStorageLimit"] = "premium-ish"
        assert client.get("/api/vault").json()["maxStorageLimit"] == 10, (
            "Step 26 failed: malformed limit fallback"
        )
        del fake_doc_store[uid]["maxStorageLimit"]

        # --- E. savedJobs bucket — compose / dedupe / single delete / 409 ----
        job_card = {
            "title": "Data Analyst", "company": "Acme Corp", "location": "Bengaluru",
            "applyUrl": "https://jobs.example.com/1", "source": "adzuna",
            "description": "Own the KPI dashboard suite.", "salary": "₹6L - ₹12L",
        }
        j1 = client.post("/api/vault/jobs", json=job_card)
        assert j1.status_code == 200, f"Step 26 failed: job save {j1.status_code}: {j1.text}"
        job = j1.json()["job"]
        assert job["title"] == "Data Analyst" and job["company"] == "Acme Corp", (
            "Step 26 failed: job identity"
        )
        # Deterministic JD text composition (the legacy save-jd recipe).
        assert job["text"].splitlines()[0] == "Data Analyst", "Step 26 failed: JD title line"
        assert "Acme Corp · Bengaluru · ₹6L - ₹12L" in job["text"], (
            "Step 26 failed: JD sub-line composition"
        )
        # Dedupe by apply URL — bump-to-top, STABLE jobId, length unchanged.
        j2 = client.post("/api/vault/jobs", json={**job_card, "description": "Updated scope."})
        assert j2.status_code == 200 and j2.json()["job"]["jobId"] == job["jobId"], (
            "Step 26 failed: applyUrl dedupe (stable jobId)"
        )
        assert len(j2.json()["savedJobs"]) == 1, "Step 26 failed: dedupe duplicated"
        # Second distinct job + 400 on a card with neither title nor description.
        j3 = client.post("/api/vault/jobs",
                         json={**job_card, "applyUrl": "https://jobs.example.com/2",
                               "title": "Data Engineer"})
        assert j3.status_code == 200 and len(j3.json()["savedJobs"]) == 2, (
            "Step 26 failed: second job"
        )
        assert client.post("/api/vault/jobs", json={"company": "NoTitle"}).status_code == 400, (
            "Step 26 failed: empty job card"
        )
        # Atomic single-job $pull delete — siblings intact.
        second_job_id = j3.json()["job"]["jobId"]
        jd = client.delete(f"/api/vault/jobs/{second_job_id}")
        assert jd.status_code == 200 and len(jd.json()["savedJobs"]) == 1, (
            "Step 26 failed: job delete"
        )
        assert client.delete("/api/vault/jobs/nope").status_code == 404, (
            "Step 26 failed: unknown job id"
        )
        # Full-bucket 409 (limit 2 — never a silent FIFO eviction). j4/j5 are
        # GENUINELY distinct jobs (unique title + description) so the text/URL
        # dedupe can't bump them into an existing entry.
        fake_doc_store[uid]["maxStorageLimit"] = 2
        j4 = client.post("/api/vault/jobs", json={
            **job_card, "applyUrl": "https://jobs.example.com/4",
            "title": "ML Engineer", "description": "Own the model serving stack.",
        })
        assert j4.status_code == 200, "Step 26 failed: job fill 1"
        j5 = client.post("/api/vault/jobs", json={
            **job_card, "applyUrl": "https://jobs.example.com/5",
            "title": "Data Engineer", "description": "Own the pipelines.",
        })
        assert j5.status_code == 409 and "full" in j5.json()["detail"].lower(), (
            "Step 26 failed: full savedJobs bucket"
        )
        del fake_doc_store[uid]["maxStorageLimit"]

        # --- F. bulk Clear-Storage endpoints ----------------------------------
        jd_save = client.post("/api/vault/artifacts/jd",
                              json={"text": "Phase 3 JD for bulk clear testing " * 3})
        assert jd_save.status_code == 200, "Step 26 failed: JD seed"
        cl_save = client.post("/api/vault/artifacts/cover-letter",
                              json={"title": "CL P3", "company": "Acme", "role": "Analyst",
                                    "content": "Dear Hiring Manager, ..."})
        assert cl_save.status_code == 200, "Step 26 failed: cover-letter seed"
        assert client.put("/api/vault", json={"personalDetails": {"firstname": "BulkClear"}}
                          ).status_code == 200, "Step 26 failed: profile seed PUT"
        before = client.get("/api/vault").json()["vault"]
        assert len(before["savedResumes"]) > 0 and len(before["savedJDs"]) == 1, (
            "Step 26 failed: bulk-clear seed state"
        )
        assert len(before["savedJobs"]) >= 1 and len(before["savedCoverLetters"]) == 1, (
            "Step 26 failed: bulk-clear seed jobs/letters"
        )

        # Clear JDs — ONLY savedJDs emptied; the other buckets untouched.
        c_jds = client.delete("/api/vault/jds")
        assert c_jds.status_code == 200, f"Step 26 failed: clear jds {c_jds.text}"
        body = c_jds.json()
        assert body["bucket"] == "jds" and body["cleared"] is True and body["savedJDs"] == [], (
            "Step 26 failed: clear-jds response"
        )
        assert len(body["savedResumes"]) == len(before["savedResumes"]), (
            "Step 26 failed: clear-jds touched resumes"
        )
        assert len(body["savedJobs"]) == len(before["savedJobs"]), (
            "Step 26 failed: clear-jds touched jobs"
        )
        assert len(body["savedCoverLetters"]) == 1, "Step 26 failed: clear-jds touched letters"

        # Clear jobs — ONLY savedJobs emptied.
        c_jobs = client.delete("/api/vault/jobs")
        body = c_jobs.json()
        assert body["bucket"] == "jobs" and body["savedJobs"] == [], (
            "Step 26 failed: clear-jobs response"
        )
        assert len(body["savedResumes"]) == len(before["savedResumes"]), (
            "Step 26 failed: clear-jobs touched resumes"
        )

        # Clear resumes — profile + every other bucket intact.
        c_res = client.delete("/api/vault/resumes")
        body = c_res.json()
        assert body["bucket"] == "resumes" and body["cleared"] is True and body["savedResumes"] == [], (
            "Step 26 failed: clear-resumes response"
        )
        after = client.get("/api/vault").json()["vault"]
        assert after["personalDetails"] == before["personalDetails"], (
            "Step 26 failed: clear-resumes touched the profile sections"
        )
        assert after["savedJDs"] == [] and after["savedJobs"] == [], (
            "Step 26 failed: later clears lost"
        )
        assert len(after["savedCoverLetters"]) == 1, (
            "Step 26 failed: clear-resumes touched cover letters"
        )

    print(
        "limits: default 10 + per-user 20 + ceiling clamp + PUT preservation OK | "
        "atomic $pull delete (siblings + profile intact, alias-mirror response regression guard) OK | "
        "unique names (exact / case / whitespace / rename collisions 409, self-rename + auto-mint suffix OK) | "
        "savedJobs compose/dedupe/409/single-delete OK | "
        "bulk clears: resumes + jds + jobs (one bucket each, profile + siblings intact) OK"
    )


test_step26_storage_limits_atomic_delete_bulk_clears()

def test_step27_saved_jobs_phase5():
    """Phase 5 verification — the savedJobs contract end-to-end: POST
    /api/vault/jobs (jobId / matchScore / matched+missingSkills / status /
    savedAt / appliedAt), the ATOMIC POST /api/sandhaan/save-both (job + JD
    text in one request), the full status pipeline (Saved → Applied →
    Interviewing → Rejected / Closed with first-Applied stamping), jobId
    dedupe (re-save never downgrades a tracked status), the atomic single-job
    $pull delete (Phase 5 jobId AND the legacy Phase 3 id), per-user
    maxStorageLimit enforcement and the bulk clear."""
    import copy
    from unittest.mock import AsyncMock, MagicMock, patch

    import auth_routes
    import auth_session
    import vault_store

    print("\n===== STEP 27: SAVED JOBS (PHASE 5) =====")

    google_payload = {
        "sub": "google-sub-phase5-jobs", "email": "jobs@example.com",
        "given_name": "Jo", "family_name": "Berger", "name": "Jo Berger", "picture": "",
    }
    fake_user = {
        "google_sub": google_payload["sub"], "email": google_payload["email"],
        "name": google_payload["name"], "avatar_url": "",
        "created_at": None, "last_login_at": None,
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == fake_user["google_sub"]:
            return copy.deepcopy(fake_user)
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        merged = {**doc, **copy.deepcopy(update.get("$set", {}))}
        changed = bool(update.get("$set"))

        # $pull support incl. the Phase 5 $or condition (jobId + legacy id).
        def _pull_matches(item, condition):
            if not isinstance(item, dict) or not isinstance(condition, dict):
                return False
            if "$or" in condition:
                return any(_pull_matches(item, sub) for sub in condition["$or"])
            return all(
                str(item.get(key)) == str(value)
                for key, value in condition.items()
                if not key.startswith("$")
            )

        for field, condition in (update.get("$pull") or {}).items():
            current = merged.get(field)
            if isinstance(current, list) and isinstance(condition, dict):
                remaining = [item for item in current if not _pull_matches(item, condition)]
                if len(remaining) != len(current):
                    merged[field] = remaining
                    changed = True
        fake_doc_store[uid] = merged
        return MagicMock(modified_count=1 if changed else 0)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)
    client = TestClient(app)
    anon = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login.status_code == 200, f"Step 27 failed: login {login.status_code}"
        uid = google_payload["sub"]

        # --- 0. unauthenticated gates on the Phase 5 surfaces ----------------
        assert anon.post("/api/vault/jobs", json={"title": "X"}).status_code == 401, (
            "Step 27 failed: unauthenticated job save"
        )
        assert anon.post("/api/sandhaan/save-both", json={"title": "X"}).status_code == 401, (
            "Step 27 failed: unauthenticated save-both"
        )
        assert anon.patch("/api/vault/jobs/x/status", json={"status": "Applied"}).status_code == 401, (
            "Step 27 failed: unauthenticated status patch"
        )

        # --- A. POST /api/vault/jobs — the Phase 5 contract ------------------
        card = {
            "jobId": "adzuna-999",  # provider-native id (NOT a UUID — kept verbatim)
            "title": "Data Analyst", "company": "Acme Corp", "location": "Bengaluru",
            "applyUrl": "https://jobs.example.com/a1", "source": "adzuna",
            "salary": "₹6L - ₹12L", "description": "Own the KPI dashboard suite.",
            "matchScore": 82, "matchedSkills": ["Python", "SQL"], "missingSkills": ["Power BI"],
        }
        r1 = client.post("/api/vault/jobs", json=card)
        assert r1.status_code == 200, f"Step 27 failed: job save {r1.status_code}: {r1.text}"
        job = r1.json()["job"]
        assert job["jobId"] == "adzuna-999", "Step 27 failed: provider jobId not kept verbatim"
        assert job["status"] == "Saved" and job["appliedAt"] == "", (
            "Step 27 failed: default status/appliedAt"
        )
        assert job["savedAt"], "Step 27 failed: savedAt missing"
        assert job["matchScore"] == 82 and job["source"] == "adzuna", "Step 27 failed: match/source"
        assert job["matchedSkills"] == ["Python", "SQL"] and job["missingSkills"] == ["Power BI"], (
            "Step 27 failed: matched/missing skills"
        )
        assert job["applyUrl"] == card["applyUrl"] and job["salary"] == "₹6L - ₹12L", (
            "Step 27 failed: applyUrl/salary"
        )
        # Deterministic JD text composition (the legacy save-jd recipe).
        assert job["text"].splitlines()[0] == "Data Analyst", "Step 27 failed: JD title line"
        assert "Acme Corp · Bengaluru · ₹6L - ₹12L" in job["text"], (
            "Step 27 failed: JD sub-line composition"
        )
        assert len(r1.json()["savedJobs"]) == 1, "Step 27 failed: bucket after save"
        served = client.get("/api/vault").json()
        assert served["maxStorageLimit"] == 10, "Step 27 failed: default cap served"
        assert len(served["vault"]["savedJobs"]) == 1, "Step 27 failed: GET serves savedJobs"
        # --- B. Apply Now tracking save — POST with status "Applied" ----------
        r3 = client.post("/api/vault/jobs", json={
            "jobId": "adzuna-777", "title": "ML Engineer", "company": "Initech",
            "location": "Remote", "applyUrl": "https://jobs.example.com/a3",
            "source": "adzuna", "description": "Own the model serving stack.",
            "matchScore": 64, "status": "Applied",
        })
        assert r3.status_code == 200, f"Step 27 failed: applied save {r3.text}"
        assert r3.json()["job"]["status"] == "Applied", "Step 27 failed: Applied status"
        assert r3.json()["job"]["appliedAt"], "Step 27 failed: appliedAt not stamped on Applied save"
        # Invalid status on save → 400 with the allowed list.
        bad_status = client.post("/api/vault/jobs", json={**card, "status": "Hired"})
        assert bad_status.status_code == 400, "Step 27 failed: invalid save status"
        assert "Saved" in bad_status.json()["detail"], "Step 27 failed: status error detail"

        # --- C. jobId dedupe — stable identity, tracked status survives -------
        # adzuna-999 is still "Saved"; a plain re-save (no status) refreshes
        # content but NEVER downgrades / resets the tracking fields.
        r2 = client.post("/api/vault/jobs", json={**card, "description": "Updated scope."})
        assert r2.status_code == 200, f"Step 27 failed: re-save {r2.text}"
        assert r2.json()["job"]["jobId"] == "adzuna-999", "Step 27 failed: jobId dedupe"
        assert len(r2.json()["savedJobs"]) == 2, "Step 27 failed: dedupe duplicated"
        assert r2.json()["job"]["status"] == "Saved", "Step 27 failed: re-save changed status"

        # --- D. status pipeline: Saved → Applied → Interviewing → Rejected ---
        patch_url = "/api/vault/jobs/adzuna-999/status"
        p_applied = client.patch(patch_url, json={"status": "Applied"})
        assert p_applied.status_code == 200, f"Step 27 failed: PATCH Applied {p_applied.text}"
        assert p_applied.json()["job"]["status"] == "Applied", "Step 27 failed: Applied stage"
        applied_stamp = p_applied.json()["job"]["appliedAt"]
        assert applied_stamp, "Step 27 failed: appliedAt not stamped on first Applied marking"
        p_interview = client.patch(patch_url, json={"status": "Interviewing"})
        assert p_interview.status_code == 200 and (
            p_interview.json()["job"]["status"] == "Interviewing"
        ), "Step 27 failed: Interviewing stage"
        assert p_interview.json()["job"]["appliedAt"] == applied_stamp, (
            "Step 27 failed: later stage cleared appliedAt"
        )
        p_rejected = client.patch(patch_url, json={"status": "Rejected / Closed"})
        assert p_rejected.status_code == 200 and (
            p_rejected.json()["job"]["status"] == "Rejected / Closed"
        ), "Step 27 failed: Rejected / Closed stage"
        assert p_rejected.json()["job"]["appliedAt"] == applied_stamp, (
            "Step 27 failed: Rejected stage cleared appliedAt"
        )
        # Position + jobId + savedAt survive the whole pipeline.
        final_job = next(
            item for item in p_rejected.json()["savedJobs"] if item["jobId"] == "adzuna-999"
        )
        assert final_job["savedAt"] == job["savedAt"], "Step 27 failed: savedAt drifted"
        # Invalid status → 400; unknown jobId → 404.
        assert client.patch(patch_url, json={"status": "Hired"}).status_code == 400, (
            "Step 27 failed: invalid PATCH status"
        )
        assert client.patch(
            "/api/vault/jobs/no-such-job/status", json={"status": "Applied"}
        ).status_code == 404, "Step 27 failed: unknown jobId PATCH"
        # Re-save AFTER the pipeline never downgrades the tracked status.
        r4 = client.post("/api/vault/jobs", json=card)
        assert r4.status_code == 200 and r4.json()["job"]["status"] == "Rejected / Closed", (
            "Step 27 failed: re-save downgraded the tracked status"
        )
        assert r4.json()["job"]["appliedAt"] == applied_stamp, (
            "Step 27 failed: re-save cleared appliedAt"
        )
        # --- E. POST /api/sandhaan/save-both — atomic job + JD save -----------
        both_card = {
            "jobId": "adzuna-555", "title": "Data Engineer", "company": "Globex",
            "location": "Pune", "applyUrl": "https://jobs.example.com/a5",
            "source": "adzuna", "salary": "₹10L - ₹16L",
            "description": "Own the pipelines.", "matchScore": 71,
            "matchedSkills": ["Python"], "missingSkills": ["Airflow"],
        }
        b1 = client.post("/api/sandhaan/save-both", json=both_card)
        assert b1.status_code == 200, f"Step 27 failed: save-both {b1.status_code}: {b1.text}"
        b_body = b1.json()
        assert b_body["job"]["jobId"] == "adzuna-555", "Step 27 failed: save-both job"
        assert b_body["job"]["status"] == "Saved", "Step 27 failed: save-both default status"
        assert len(b_body["savedJobs"]) == 3, "Step 27 failed: save-both bucket length"
        # The JD text landed in savedJDs (the legacy dedupe/bump rules).
        assert len(b_body["savedJDs"]) == 1, "Step 27 failed: save-both JD bucket"
        assert b_body["savedJDs"][0]["title"] == "Data Engineer", "Step 27 failed: JD title"
        assert "Globex · Pune · ₹10L - ₹16L" in b_body["savedJDs"][0]["text"], (
            "Step 27 failed: JD text composition"
        )
        # Re-save the EXACT same card — both buckets dedupe (no duplicates):
        # the job bumps on jobId, the JD text on its normalized identity.
        b2 = client.post("/api/sandhaan/save-both", json=dict(both_card))
        assert b2.status_code == 200 and len(b2.json()["savedJobs"]) == 3, (
            "Step 27 failed: save-both jobId dedupe"
        )
        assert len(b2.json()["savedJDs"]) == 1, "Step 27 failed: save-both JD dedupe"
        # 400 on an empty card.
        assert client.post("/api/sandhaan/save-both", json={"company": "NoTitle"}).status_code == 400, (
            "Step 27 failed: save-both empty card"
        )

        # --- F. atomic single-job $pull delete (jobId) — siblings intact ------
        personal_before = copy.deepcopy(
            client.get("/api/vault").json()["vault"]["personalDetails"]
        )
        before_ids = {item["jobId"] for item in client.get("/api/vault").json()["vault"]["savedJobs"]}
        d1 = client.delete("/api/vault/jobs/adzuna-555")
        assert d1.status_code == 200, f"Step 27 failed: job delete {d1.text}"
        assert d1.json()["deleted"] is True and d1.json()["deletedId"] == "adzuna-555", (
            "Step 27 failed: delete response"
        )
        after_ids = {item["jobId"] for item in d1.json()["savedJobs"]}
        assert after_ids == before_ids - {"adzuna-555"}, (
            "Step 27 failed: delete removed the wrong jobs"
        )
        after_vault = client.get("/api/vault").json()["vault"]
        assert after_vault["personalDetails"] == personal_before, (
            "Step 27 failed: job delete touched the profile"
        )
        assert len(after_vault["savedJDs"]) == 1, "Step 27 failed: job delete touched savedJDs"
        assert client.delete("/api/vault/jobs/no-such-job").status_code == 404, (
            "Step 27 failed: unknown jobId delete"
        )
        # LEGACY Phase 3 shape (stored under `id`) stays deletable ($or match).
        fake_doc_store[uid]["savedJobs"].append({
            "id": "legacy-job-1", "title": "Legacy Analyst", "company": "OldCo",
            "location": "Mumbai", "url": "https://jobs.example.com/legacy",
            "source": "seeded_fallback", "salary": "", "text": "Legacy JD text.",
            "updatedAt": "2026-12-24T00:00:00+00:00",
        })
        legacy_served = client.get("/api/vault").json()["vault"]["savedJobs"]
        assert any(item["jobId"] == "legacy-job-1" for item in legacy_served), (
            "Step 27 failed: legacy item not migrated to jobId on read"
        )
        d2 = client.delete("/api/vault/jobs/legacy-job-1")
        assert d2.status_code == 200 and len(d2.json()["savedJobs"]) == 2, (
            "Step 27 failed: legacy-id delete"
        )
        # --- G. maxStorageLimit enforcement (per-user override) ---------------
        # Bucket holds adzuna-999 + adzuna-777; override the cap to 3 → the
        # 3rd insert succeeds, the 4th is a CLEAN 409 (never a silent FIFO).
        fake_doc_store[uid]["maxStorageLimit"] = 3
        g1 = client.post("/api/vault/jobs", json={
            "jobId": "adzuna-666", "title": "Ceiling Job A", "company": "CapCo",
            "location": "Delhi", "applyUrl": "https://jobs.example.com/a6",
            "description": "Ceiling filler A.",
        })
        assert g1.status_code == 200 and len(g1.json()["savedJobs"]) == 3, (
            "Step 27 failed: fill to the per-user cap"
        )
        g2 = client.post("/api/vault/jobs", json={
            "jobId": "adzuna-667", "title": "Ceiling Job B", "company": "CapCo",
            "location": "Delhi", "applyUrl": "https://jobs.example.com/a7",
            "description": "Ceiling filler B.",
        })
        assert g2.status_code == 409 and "full" in g2.json()["detail"].lower(), (
            "Step 27 failed: full savedJobs bucket"
        )
        # A dedupe bump still works on a FULL bucket (match, not insert) —
        # adzuna-999 already exists, so this refreshes it without growing.
        g3 = client.post("/api/vault/jobs", json={**card, "description": "Bump on full."})
        assert g3.status_code == 200 and len(g3.json()["savedJobs"]) == 3, (
            "Step 27 failed: bump-on-full rejected"
        )
        del fake_doc_store[uid]["maxStorageLimit"]

        # --- H. bulk clear — ONLY savedJobs emptied ---------------------------
        c1 = client.delete("/api/vault/jobs")
        assert c1.status_code == 200, f"Step 27 failed: bulk clear {c1.text}"
        c_body = c1.json()
        assert c_body["bucket"] == "jobs" and c_body["cleared"] is True, (
            "Step 27 failed: bulk clear response"
        )
        assert c_body["savedJobs"] == [], "Step 27 failed: bulk clear bucket"
        assert len(c_body["savedJDs"]) == 1, "Step 27 failed: bulk clear touched savedJDs"
        assert c_body["savedResumes"] == [] and c_body["savedCoverLetters"] == [], (
            "Step 27 failed: unexpected other-bucket state"
        )
        final_vault = client.get("/api/vault").json()["vault"]
        assert final_vault["savedJobs"] == [], "Step 27 failed: clear not persisted"
        assert final_vault["personalDetails"] == personal_before, (
            "Step 27 failed: bulk clear touched the profile"
        )

    print(
        "POST /api/vault/jobs: Phase 5 contract (provider jobId verbatim, matchScore, matched/"
        "missingSkills, status Saved + savedAt/appliedAt defaults, deterministic JD text) OK | "
        "Apply-Now save (status Applied stamps appliedAt; invalid status 400) OK | "
        "jobId dedupe (stable identity, re-save never downgrades the tracked status) OK | "
        "status pipeline Saved → Applied → Interviewing → Rejected / Closed (first-Applied "
        "stamp survives later stages; 400 invalid / 404 unknown) OK | "
        "save-both: atomic job + JD write, dual dedupe, 400 empty card OK | "
        "atomic $pull delete (jobId + legacy id migration; siblings + profile + savedJDs intact) OK | "
        "maxStorageLimit per-user override (fill → clean 409, bump-on-full allowed) OK | "
        "bulk clear (one bucket only) OK"
    )


test_step27_saved_jobs_phase5()


def test_step28_saved_job_resume_provenance():
    """Phase 5 FINAL POLISH verification — resume-version provenance +
    the complete Phase 5 Saved Jobs surface sweep: POST /api/vault/jobs,
    the atomic POST /api/sandhaan/save-both, PATCH /api/vault/jobs/{jobId}/
    status attaching appliedResumeId + appliedResumeTitle (provenance
    survives later stages AND dedupe re-saves; omitted values never erase
    the stored record), the atomic single-job $pull delete, the bulk
    DELETE /api/vault/jobs clear and the maxStorageLimit enforcement
    (10 default / 20 hard ceiling). Fully offline (fake motor DB +
    mocked Google seam — the Step 27 harness pattern)."""
    import copy
    from unittest.mock import AsyncMock, MagicMock, patch

    import auth_routes
    import auth_session
    import vault_store

    print("\n===== STEP 28: SAVED JOB RESUME PROVENANCE (PHASE 5 POLISH) =====")

    google_payload = {
        "sub": "google-sub-phase5-provenance", "email": "prov@example.com",
        "given_name": "Prov", "family_name": "Enance", "name": "Prov Enance", "picture": "",
    }
    fake_user_store: dict = {}
    fake_doc_store: dict = {}
    fake_db = MagicMock()

    async def fake_users_find_one(query, projection=None):
        if query.get("google_sub") == google_payload["sub"]:
            return copy.deepcopy({
                "google_sub": google_payload["sub"], "email": google_payload["email"],
                "name": google_payload["name"], "avatar_url": "",
                "created_at": None, "last_login_at": None,
            })
        return None

    async def fake_users_update_one(query, update, upsert=False):
        merged = {**update.get("$setOnInsert", {}), **update.get("$set", {})}
        fake_user_store.setdefault(query["google_sub"], merged)
        return MagicMock()

    async def fake_vault_find_one(query, projection=None):
        doc = fake_doc_store.get(query.get("user_id"))
        return copy.deepcopy(doc) if doc else None

    async def fake_vault_replace_one(query, doc, upsert=False):
        fake_doc_store[query["user_id"]] = copy.deepcopy(doc)
        return MagicMock()

    async def fake_vault_update_one(query, update, upsert=False):
        uid = query.get("user_id")
        doc = fake_doc_store.get(uid)
        if doc is None:
            if not upsert:
                return MagicMock(modified_count=0)
            doc = {}
        merged = {**doc, **copy.deepcopy(update.get("$set", {}))}
        changed = bool(update.get("$set"))

        def _pull_matches(item, condition):
            if not isinstance(item, dict) or not isinstance(condition, dict):
                return False
            if "$or" in condition:
                return any(_pull_matches(item, sub) for sub in condition["$or"])
            return all(
                str(item.get(key)) == str(value)
                for key, value in condition.items()
                if not key.startswith("$")
            )

        for field, condition in (update.get("$pull") or {}).items():
            current = merged.get(field)
            if isinstance(current, list) and isinstance(condition, dict):
                remaining = [item for item in current if not _pull_matches(item, condition)]
                if len(remaining) != len(current):
                    merged[field] = remaining
                    changed = True
        fake_doc_store[uid] = merged
        return MagicMock(modified_count=1 if changed else 0)

    fake_db.users.find_one = AsyncMock(side_effect=fake_users_find_one)
    fake_db.users.update_one = AsyncMock(side_effect=fake_users_update_one)
    fake_db.master_vault.find_one = AsyncMock(side_effect=fake_vault_find_one)
    fake_db.master_vault.replace_one = AsyncMock(side_effect=fake_vault_replace_one)
    fake_db.master_vault.update_one = AsyncMock(side_effect=fake_vault_update_one)
    client = TestClient(app)
    with patch.object(auth_routes, "get_database", return_value=fake_db), \
         patch.object(auth_session, "get_database", return_value=fake_db), \
         patch.object(vault_store, "get_database", return_value=fake_db), \
         patch.object(auth_routes, "verify_google_id_token",
                      return_value=copy.deepcopy(google_payload)):
        login = client.post("/api/auth/google", json={"credential": "mocked-id-token"})
        assert login.status_code == 200, f"Step 28 failed: login {login.status_code}"
        uid = google_payload["sub"]

        # --- A. POST /api/vault/jobs — the base listing -----------------------
        card = {
            "jobId": "adzuna-prov-1", "title": "Product Analyst", "company": "Proven",
            "location": "Gurugram", "applyUrl": "https://jobs.example.com/prov1",
            "source": "adzuna", "salary": "₹8L - ₹14L",
            "description": "Own the product metrics stack.", "matchScore": 88,
            "matchedSkills": ["SQL", "Python"], "missingSkills": ["Tableau"],
        }
        r1 = client.post("/api/vault/jobs", json=card)
        assert r1.status_code == 200, f"Step 28 failed: job save {r1.status_code}: {r1.text}"
        job = r1.json()["job"]
        assert job["jobId"] == "adzuna-prov-1" and job["status"] == "Saved", (
            "Step 28 failed: base save contract"
        )
        # Provenance fields ship with the canonical contract — blank until
        # an explicit PATCH attaches them (never invented).
        assert job["appliedResumeId"] == "" and job["appliedResumeTitle"] == "", (
            "Step 28 failed: provenance should default to blank"
        )
        # --- B. POST /api/sandhaan/save-both — atomic job + JD write -----------
        both_card = {
            "jobId": "adzuna-prov-2", "title": "Growth Analyst", "company": "Atomic",
            "location": "Remote", "applyUrl": "https://jobs.example.com/prov2",
            "source": "adzuna", "description": "Own the growth loop.", "matchScore": 74,
        }
        b1 = client.post("/api/sandhaan/save-both", json=both_card)
        assert b1.status_code == 200, f"Step 28 failed: save-both {b1.status_code}: {b1.text}"
        assert len(b1.json()["savedJobs"]) == 2 and len(b1.json()["savedJDs"]) == 1, (
            "Step 28 failed: save-both dual write"
        )

        # --- C. PATCH status — appliedResumeId / appliedResumeTitle provenance -
        patch_url = "/api/vault/jobs/adzuna-prov-1/status"
        p1 = client.patch(patch_url, json={
            "status": "Applied",
            "appliedResumeId": "resume-unit-abc123",
            "appliedResumeTitle": "Final CV v2.pdf",
        })
        assert p1.status_code == 200, f"Step 28 failed: provenance PATCH {p1.text}"
        p_job = p1.json()["job"]
        assert p_job["status"] == "Applied" and p_job["appliedAt"], (
            "Step 28 failed: Applied stamp"
        )
        assert p_job["appliedResumeId"] == "resume-unit-abc123", (
            "Step 28 failed: appliedResumeId not recorded"
        )
        assert p_job["appliedResumeTitle"] == "Final CV v2.pdf", (
            "Step 28 failed: appliedResumeTitle not recorded"
        )
        # The provenance + first-Applied stamp SURVIVE a later stage.
        p2 = client.patch(patch_url, json={"status": "Interviewing"})
        assert p2.status_code == 200 and p2.json()["job"]["appliedResumeTitle"] == "Final CV v2.pdf", (
            "Step 28 failed: later stage erased the provenance"
        )
        assert p2.json()["job"]["appliedAt"] == p_job["appliedAt"], (
            "Step 28 failed: later stage cleared appliedAt"
        )
        # A DEDUPE RE-SAVE (no provenance in the body) keeps BOTH the tracked
        # status and the stored provenance record intact.
        r2 = client.post("/api/vault/jobs", json=card)
        assert r2.status_code == 200 and r2.json()["job"]["status"] == "Interviewing", (
            "Step 28 failed: re-save downgraded the tracked status"
        )
        assert r2.json()["job"]["appliedResumeId"] == "resume-unit-abc123", (
            "Step 28 failed: re-save erased the provenance"
        )
        # An explicit non-blank value OVERWRITES; a blank/omitted one never does.
        p3 = client.patch(patch_url, json={
            "status": "Applied",
            "appliedResumeId": "",
            "appliedResumeTitle": "Latest CV v3.pdf",
        })
        assert p3.status_code == 200 and (
            p3.json()["job"]["appliedResumeTitle"] == "Latest CV v3.pdf"
        ), "Step 28 failed: explicit provenance override"
        assert p3.json()["job"]["appliedResumeId"] == "resume-unit-abc123", (
            "Step 28 failed: blank appliedResumeId erased the stored record"
        )
        # The provenance round-trips through GET /api/vault (the SavedJobItem
        # response contract the /vault Saved Jobs tab reads).
        served = client.get("/api/vault").json()["vault"]["savedJobs"]
        assert any(
            item["jobId"] == "adzuna-prov-1"
            and item["appliedResumeTitle"] == "Latest CV v3.pdf"
            for item in served
        ), "Step 28 failed: GET /api/vault did not serve the provenance"
        # --- D. atomic single-job $pull delete — siblings intact ---------------
        personal_before = copy.deepcopy(
            client.get("/api/vault").json()["vault"]["personalDetails"]
        )
        d1 = client.delete("/api/vault/jobs/adzuna-prov-2")
        assert d1.status_code == 200 and len(d1.json()["savedJobs"]) == 1, (
            "Step 28 failed: atomic single-job delete"
        )
        after_vault = client.get("/api/vault").json()["vault"]
        assert after_vault["personalDetails"] == personal_before, (
            "Step 28 failed: delete touched the profile"
        )
        assert len(after_vault["savedJDs"]) == 1, "Step 28 failed: delete touched savedJDs"

        # --- E. maxStorageLimit — 10 default fill → 409, then the 20 ceiling --
        # Bucket holds adzuna-prov-1; fill to the DEFAULT cap of 10.
        for i in range(9):
            res = client.post("/api/vault/jobs", json={
                "jobId": f"adzuna-fill-{i}", "title": f"Filler {i}", "company": "FillCo",
                "location": "Delhi", "applyUrl": f"https://jobs.example.com/fill{i}",
                "description": f"Filler job {i}.",
            })
            assert res.status_code == 200, f"Step 28 failed: fill to default cap {i}: {res.text}"
        over10 = client.post("/api/vault/jobs", json={
            "jobId": "adzuna-over-10", "title": "One Too Many", "company": "FillCo",
            "location": "Delhi", "applyUrl": "https://jobs.example.com/over10",
            "description": "Eleventh filler.",
        })
        assert over10.status_code == 409 and "full" in over10.json()["detail"].lower(), (
            "Step 28 failed: 11th job past the default cap 10"
        )
        # Hard ceiling 20 — premium override fills to 20, the 21st is refused.
        fake_doc_store[uid]["maxStorageLimit"] = 20
        for i in range(10):
            res = client.post("/api/vault/jobs", json={
                "jobId": f"adzuna-ceil-{i}", "title": f"Ceiling {i}", "company": "CeilCo",
                "location": "Mumbai", "applyUrl": f"https://jobs.example.com/ceil{i}",
                "description": f"Ceiling filler {i}.",
            })
            assert res.status_code == 200, f"Step 28 failed: fill to ceiling {i}: {res.text}"
        over20 = client.post("/api/vault/jobs", json={
            "jobId": "adzuna-over-20", "title": "Way Too Many", "company": "CeilCo",
            "location": "Mumbai", "applyUrl": "https://jobs.example.com/over20",
            "description": "Twenty-first filler.",
        })
        assert over20.status_code == 409, "Step 28 failed: 21st job past the 20 ceiling"
        assert client.get("/api/vault").json()["maxStorageLimit"] == 20, (
            "Step 28 failed: ceiling limit not served"
        )
        # An out-of-range value clamps DOWN to the hard system ceiling.
        fake_doc_store[uid]["maxStorageLimit"] = 99
        assert client.get("/api/vault").json()["maxStorageLimit"] == 20, (
            "Step 28 failed: ceiling clamp (99 → 20)"
        )
        del fake_doc_store[uid]["maxStorageLimit"]
        # --- F. bulk DELETE /api/vault/jobs — ONLY savedJobs emptied -----------
        c1 = client.delete("/api/vault/jobs")
        assert c1.status_code == 200, f"Step 28 failed: bulk clear {c1.text}"
        c_body = c1.json()
        assert c_body["bucket"] == "jobs" and c_body["savedJobs"] == [], (
            "Step 28 failed: bulk clear bucket"
        )
        assert len(c_body["savedJDs"]) == 1 and c_body["savedResumes"] == [], (
            "Step 28 failed: bulk clear touched other buckets"
        )
        final_vault = client.get("/api/vault").json()["vault"]
        assert final_vault["savedJobs"] == [], "Step 28 failed: clear not persisted"
        assert final_vault["personalDetails"] == personal_before, (
            "Step 28 failed: bulk clear touched the profile"
        )

    print(
        "POST /api/vault/jobs (provenance defaults blank) OK | "
        "POST /api/sandhaan/save-both (atomic dual write) OK | "
        "PATCH status appliedResumeId/appliedResumeTitle provenance (recorded on Applied; "
        "survives later stages + dedupe re-saves; blank never erases; explicit wins; "
        "served by GET /api/vault) OK | "
        "atomic $pull delete (profile + savedJDs intact) OK | "
        "maxStorageLimit (default 10 fill → 409; ceiling 20 fill → 21st 409; 99 → 20 clamp) OK | "
        "bulk DELETE /api/vault/jobs (one bucket only) OK"
    )


test_step28_saved_job_resume_provenance()


def test_step29_dynamic_jd_title_extraction():
    """Phase 6 (Task 2) — dynamic JD title extraction on /analyse: the
    hardcoded 'Data Analyst' fallback is GONE. extractedJobTitle is filled
    deterministically from the JD text (heading-style first lines like the
    UIDAI 'Technical Executive — Young Professional Programme', explicit
    'Position:'/'Role:' label lines and 'we are hiring [X]' phrases) and
    stays a CLEAN None when no title can be reliably inferred (the frontend
    hides the Target Role badge instead of showing a fabricated role). An
    explicit job_title form override always wins."""
    from main import extract_job_title

    print("\n===== STEP 29: DYNAMIC JD TITLE EXTRACTION (PHASE 6) =====")
    client = TestClient(app)
    resume_text = (
        "Anshuman Sharma\nanshuman@example.com\n+91 9876543210\n"
        "Built data pipelines with Python and SQL.\n"
        "Led analytics projects with clear reporting."
    )

    def analyse(jd, job_title=None):
        data = {"resume_text": resume_text, "job_description": jd}
        if job_title is not None:
            data["job_title"] = job_title
        return client.post("/analyse", data=data)

    # --- A. heading-style first line (the UIDAI multi-track JD) --------------
    # (the JD carries real skill terms — /analyse 422s on a skill-less JD)
    uidai_jd = (
        "Technical Executive — Young Professional Programme\n"
        "The candidate will support the Office through data reporting,\n"
        "documentation and stakeholder coordination.\n"
        "Requirements: good communication skills and attention to detail.\n"
        "Working knowledge of Python and SQL is an added advantage."
    )
    r1 = analyse(uidai_jd)
    assert r1.status_code == 200, f"Step 29 failed: analyse {r1.status_code}: {r1.text}"
    b1 = r1.json()
    assert b1["extractedJobTitle"] == "Technical Executive — Young Professional Programme", (
        f"Step 29 failed: first-line heading extraction -> {b1.get('extractedJobTitle')!r}"
    )
    assert b1["job_title"] == b1["extractedJobTitle"], (
        "Step 29 failed: job_title should mirror the extracted title"
    )

    # --- B. explicit label line ("Position: X") ------------------------------
    b2 = analyse("Join our growing team.\nPosition: ML Engineer\n"
                 "You will own the model serving stack end to end.\n"
                 "Strong Python and Docker experience is required.").json()
    assert b2["extractedJobTitle"] == "ML Engineer", (
        f"Step 29 failed: label-line extraction -> {b2.get('extractedJobTitle')!r}"
    )
    # "Role: X" label variant on a mid-document line.
    b2b = analyse("About the opening below.\nRole: Backend Developer\n"
                  "You will build APIs for millions of users.\n"
                  "Proficiency in Python and SQL is expected.").json()
    assert b2b["extractedJobTitle"] == "Backend Developer", (
        f"Step 29 failed: Role: label extraction -> {b2b.get('extractedJobTitle')!r}"
    )

    # --- C. hiring phrase ("we are hiring a X in <city>") --------------------
    b3 = analyse("We are hiring a Data Analyst in Bengaluru.\n"
                 "You will own the KPI dashboard suite for the business team.\n"
                 "Strong SQL and Python skills are required.").json()
    assert b3["extractedJobTitle"] == "Data Analyst", (
        f"Step 29 failed: hiring-phrase extraction -> {b3.get('extractedJobTitle')!r}"
    )

    # --- D. CLEAN None fallback — body-only JD, nothing reliable -------------
    body_only_jd = (
        "The successful candidate will work on reporting, analysis and\n"
        "stakeholder communication with the analytics team and will be\n"
        "responsible for preparing dashboards, documentation and periodic\n"
        "reviews for the department leadership team every single week.\n"
        "The team builds its reports with SQL and Python every day."
    )
    b4 = analyse(body_only_jd).json()
    assert b4["extractedJobTitle"] is None, (
        f"Step 29 failed: expected clean None -> {b4.get('extractedJobTitle')!r}"
    )
    assert b4["job_title"] is None, (
        f"Step 29 failed: job_title must be None (no fake fallback) -> {b4.get('job_title')!r}"
    )
    assert b4["job_title"] != "Data Analyst", (
        "Step 29 failed: the hardcoded Data Analyst fallback is still present"
    )

    # --- E. explicit form override wins; extraction stays None ---------------
    b5 = analyse(uidai_jd, job_title="DevRel Specialist").json()
    assert b5["job_title"] == "DevRel Specialist", "Step 29 failed: override not honoured"
    assert b5["extractedJobTitle"] is None, (
        "Step 29 failed: extractedJobTitle should stay None under an override"
    )

    # --- F. unit level — garbage inputs degrade to "" (never invented) -------
    assert extract_job_title("") == "", "Step 29 failed: empty JD"
    assert extract_job_title("Contact us at jobs@company.com for more details.") == "", (
        "Step 29 failed: email line accepted as a title"
    )

    print(
        "extractedJobTitle: heading first line (UIDAI 'Technical Executive — Young "
        "Professional Programme') + label lines ('Position:' / 'Role:') + hiring "
        "phrases ('we are hiring a Data Analyst in …') OK | "
        "clean None fallback on body-only JDs (no hardcoded 'Data Analyst') OK | "
        "explicit override wins (extractedJobTitle None) OK"
    )


test_step29_dynamic_jd_title_extraction()


## Step 30: VECTOR-PDF round-trip — the frontend "Download PDF ↓" now emits a
##          TRUE vector PDF via @react-pdf/renderer (built-in Times-Roman /
##          Helvetica families → deterministic ToUnicode maps, zero
##          rasterization, zero window.print()). This step proves the backend
##          extraction chain reads such a document end-to-end: it synthesizes
##          an A4 resume PDF with real embedded text streams (PyMuPDF
##          insert_text — the same class of vector text layer
##          @react-pdf/renderer writes), runs it through the production
##          extract_text_from_pdf fallback chain and asserts the candidate
##          name, section titles, experience bullets, canonical skills and
##          contact links come back with ZERO garbled characters. Fully
##          offline — no network, no AI gateway.
def test_step30_vector_pdf_roundtrip_extraction():
    """VECTOR-PDF — generate → extract → assert, fully offline."""
    import unicodedata

    import pymupdf

    from step1_pdfExtractor import extract_text_from_pdf

    print("\n===== STEP 30: VECTOR PDF ROUND-TRIP EXTRACTION =====")

    # --- 1. Synthesize a vector resume PDF (A4 portrait, real text streams) --
    header_lines = [
        ("ADA LOVELACE", 16),
        ("Senior Software Engineer · Analytical Engines Ltd", 10),
        ("London | +91 9078678052 | ada.lovelace@example.com | GitHub | LinkedIn", 9),
    ]
    section_blocks = [
        ("Education", [
            "• NIT Warangal",
            "B.Tech Computer Science  CBSE",
            "Jul 2023 - Present",
            "CGPA: 6.15",
        ]),
        ("Experience", [
            "• NALCO Operations Intern",
            "Summer Intern",
            "May 2025 - Jun 2025",
            "Damanjodi , Odisha",
            "- Monitored boiler operations and logged shift telemetry",
            "- Drafted the daily production safety report",
        ]),
        ("Projects", [
            "• Briefly GenAI Assistant",
            "Python, FastAPI, PostgreSQL",
            "Jan 2025 - Mar 2025",
            "- Grounded RAG assistant over course material",
            "https://github.com/example/briefly-genai",
        ]),
        ("Technical Skills", [
            "Languages: Python, SQL, C++",
            "Tools: MySQL, Node.js, Power BI",
        ]),
        ("Positions of Responsibility", [
            "• General Secretary",
            "Spring Spree Cultural Fest",
            "Aug 2024 - Mar 2025",
            "- Led a 40-member organising committee",
        ]),
        ("Achievements", [
            "Smart India Hackathon : Finalist 2024",
            "IBM SQL Course : Completed with distinction",
        ]),
    ]

    document = pymupdf.open()
    page = document.new_page(width=595, height=842)  # A4 portrait, points
    y = 64.0
    for text, size in header_lines:
        page.insert_text((56, y), text, fontsize=size)
        y += size + 10
    y += 8
    for title, lines in section_blocks:
        page.insert_text((56, y), title, fontsize=12)
        y += 18
        for line in lines:
            page.insert_text((64, y), line, fontsize=9.5)
            y += 14
        y += 6
    pdf_bytes = document.tobytes()
    document.close()
    assert pdf_bytes.startswith(b"%PDF-"), "Step 30 failed: not a PDF"

    # --- 2. The production extraction chain (4-stage fallback) ---------------
    extracted = extract_text_from_pdf(pdf_bytes)

    # --- 3. Name, sections, bullets, canonical skills, contact links ---------
    required_fragments = [
        "ADA LOVELACE",
        "Senior Software Engineer",
        "ada.lovelace@example.com",
        "+91 9078678052",
        "Education",
        "Experience",
        "Projects",
        "Technical Skills",
        "Positions of Responsibility",
        "Achievements",
        "NIT Warangal",
        "B.Tech Computer Science",
        "CGPA: 6.15",
        "NALCO Operations Intern",
        "Monitored boiler operations",
        "Drafted the daily production safety report",
        "Briefly GenAI Assistant",
        "https://github.com/example/briefly-genai",
        "Python, SQL, C++",
        "MySQL, Node.js, Power BI",
        "General Secretary",
        "Smart India Hackathon",
    ]
    for fragment in required_fragments:
        assert fragment in extracted, (
            f"Step 30 failed: {fragment!r} missing from extracted text"
        )

    # --- 4. Zero garbled characters ------------------------------------------
    # No control / private-use / format glyphs anywhere (structural line breaks
    # and tabs — the extractor's OWN separators — excepted), no replacement or
    # FFFE sentinel: the ToUnicode text layer round-trips cleanly.
    for char in extracted:
        if char in "\n\t":
            continue  # structural whitespace emitted by the extractor itself
        category = unicodedata.category(char)
        assert category not in {"Cc", "Co", "Cf"}, (
            f"Step 30 failed: garbled glyph {char!r} (U+{ord(char):04X}, {category}) "
            "in extracted text"
        )
    assert "\ufffe" not in extracted and "\x00" not in extracted

    print(
        f"vector PDF round-trip: {len(pdf_bytes)} bytes → {len(extracted)} chars; "
        f"{len(required_fragments)} resume fragments verified "
        "(name · sections · bullets · canonical skills · links) with zero "
        "garbled glyphs"
    )


test_step30_vector_pdf_roundtrip_extraction()
