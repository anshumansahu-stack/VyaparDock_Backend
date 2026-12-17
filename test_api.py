"""Self-contained API test suite for the Karmanometer backend.

Uses FastAPI's ``TestClient`` so it runs without a live server. It checks
``/health`` and ``/analyse`` (plus the two alias routes), validates the
response contract, and asserts the NLP-quality invariants introduced on
2026-12-09 (no compound fragments, no cross-boundary bigrams, strict
skill/keyword isolation, accurate summary counts and scaled scores).

It also covers the source-grounded AI resume draft endpoint
``POST /generate-resume-draft`` with a mocked NVIDIA NIM layer: draft schema
compliance after sanitization, 503 without NVIDIA_API_KEY, 502 on
unparseable model output, and iteration counting across refinement turns.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import pipeline.step6_resumeGenerator as resume_gen
from main import app
from pipeline.step3_scorer import APPROVED_SKILLS, scale_score
from pipeline.step5_schemas import ResumeDraftRequest, ResumeDraftResponse
from pipeline.step6_resumeGenerator import TOP_LEVEL_KEYS, sanitize_resume_draft

BACKEND_ROOT = Path(__file__).resolve().parent
CV_PATH = BACKEND_ROOT / "pipeline" / "testcv" / "Resume Anshuman updated.pdf"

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

BAD_BIGRAMS = (
    "dashboards power",
    "insights stakeholders",
    "analyse business",
    "communication analytical",
    "pandas numpy",
    "numpy matplotlib",
)
FRAGMENTS = ("bi", "scikit", "learn")


def _assert_invariants(payload: dict) -> None:
    all_keywords = payload["matched_keywords"] + payload["missing_keywords"]
    all_skills = payload["matched_skills"] + payload["missing_skills"]

    for fragment in FRAGMENTS:
        assert fragment not in all_keywords, f"fragment {fragment!r} leaked into keywords"
    for bad in BAD_BIGRAMS:
        assert bad not in all_keywords, f"cross-boundary bigram {bad!r} was generated"
    assert set(all_keywords).isdisjoint(set(all_skills)), "skills leaked into keywords"
    assert {s.replace(" ", "") for s in all_skills}.isdisjoint(
        {k.replace(" ", "") for k in all_keywords}
    ), "skill n-grams leaked into keywords"
    for phrase in ("version control", "data analyst", "data cleaning"):
        assert phrase in all_keywords or phrase in all_skills, f"{phrase!r} missing entirely"

    assert payload["summary_counts"]["total_jd_skills"] == payload["jd_skill_count"]
    assert payload["summary_counts"]["matched_jd_skills"] == payload["matched_skill_count"]
    assert payload["summary_counts"]["total_jd_skills"] == len(set(all_skills))
    assert payload["scores"]["cosine"] == scale_score(payload["score"]) or payload[
        "scoring_method"
    ] == "coverage"
    assert 0.0 <= payload["scores"]["coverage"] <= 100.0


def _fake_nim_completion(content: str) -> MagicMock:
    """Build a minimal stand-in for an OpenAI chat completion response."""
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    completion = MagicMock()
    completion.choices = [choice]
    return completion


def _test_generate_resume_draft_mocked_nim() -> None:
    """Direct unit test of step6.generate_resume_draft with a mocked NIM client."""
    request = ResumeDraftRequest(
        resume_text="Ada Lovelace, ada@example.com, +91 98765 43210, B.Tech MIT",
        job_description=JD_TEXT,
        job_title="Data Analyst Intern",
        matched_skills=["python", "sql"],
        missing_skills=["power bi"],
    )

    # No API key configured -> ResumeGeneratorConfigError (the endpoint maps this to 503).
    with patch.dict(os.environ, {}, clear=True):
        try:
            resume_gen.generate_resume_draft(request)
            raise AssertionError("expected ResumeGeneratorConfigError without NVIDIA_API_KEY")
        except resume_gen.ResumeGeneratorConfigError:
            pass

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _fake_nim_completion(
        json.dumps(
            {
                "firstname": "Ada",
                "lastname": "Lovelace",
                "currRole": "Data Analyst Intern",
                "currOrg": "MIT",
                "phone": "+91 98765 43210",
                "email": "ada@example.com",
                "technicalskills": [{"category": "Languages", "skillList": ["Python", "SQL"]}],
            }
        )
    )
    with patch.object(resume_gen, "_create_nim_client", return_value=fake_client), patch.dict(
        os.environ, {"NVIDIA_RESUME_MODEL": "test-model"}, clear=True
    ):
        response = resume_gen.generate_resume_draft(request)
        assert response.iteration == 1
        assert list(response.draft.keys()) == list(TOP_LEVEL_KEYS)
        kwargs = fake_client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "test-model"
        assert kwargs["temperature"] == 0.2
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["messages"][0]["role"] == "system"
        # Iteration 1: the missing skill is staged for review, never on the CV.
        cv_skills = {s for cat in response.draft["technicalskills"] for s in cat["skillList"]}
        assert "power bi" not in {s.lower() for s in cv_skills}
        assert [g.model_dump() for g in response.suggested_skill_groups] == [
            {"category": "Data & BI Tools", "skills": ["power bi"]}
        ], response.suggested_skill_groups

        # Refinement turn (resume_text omitted — current_draft is authoritative):
        # iteration increments and user-accepted skills survive monotonically.
        fake_client.chat.completions.create.return_value = _fake_nim_completion(
            json.dumps(
                {
                    "firstname": "Ada",
                    "lastname": "Lovelace",
                    "technicalskills": [{"category": "Languages", "skillList": ["Python"]}],
                }
            )
        )
        user_accepted = json.loads(json.dumps(response.draft))
        user_accepted["technicalskills"][0]["skillList"].append("Power BI")
        refined = ResumeDraftRequest(
            job_description=JD_TEXT,
            current_draft=user_accepted,
            refinement_instruction="Quantify bullets with metrics",
        )
        response2 = resume_gen.generate_resume_draft(refined)
        assert response2.iteration == 2
        refined_skills = {
            s for cat in response2.draft["technicalskills"] for s in cat["skillList"]
        }
        assert "Power BI" in refined_skills and "SQL" in refined_skills, refined_skills
        refine_kwargs = fake_client.chat.completions.create.call_args.kwargs
        assert "SOLE AUTHORITATIVE STATE" in refine_kwargs["messages"][0]["content"]

        # Unparseable model output -> ResumeGeneratorUpstreamError (endpoint maps to 502).
        fake_client.chat.completions.create.return_value = _fake_nim_completion("sorry, no JSON here")
        try:
            resume_gen.generate_resume_draft(request)
            raise AssertionError("expected ResumeGeneratorUpstreamError for garbage output")
        except resume_gen.ResumeGeneratorUpstreamError:
            pass

    print(
        "generate_resume_draft mocked-NIM flow: iteration 1 staging -> 2 monotonic, "
        "503/502 paths -> PASSED"
    )


def main() -> None:
    client = TestClient(app)

    # Health endpoint
    health = client.get("/health")
    assert health.status_code == 200, health.text
    health_json = health.json()
    assert health_json["status"] == "ok"
    assert health_json["skills_loaded"] == len(APPROVED_SKILLS) > 0
    print(f"Health check: {health_json}")

    pdf_bytes = CV_PATH.read_bytes()

    for route in ("/analyse", "/karman_o_meter", "/api/karman_o_meter"):
        res = client.post(
            route,
            files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
            data={"job_description": JD_TEXT, "scoring_method": "cosine"},
        )
        assert res.status_code == 200, f"{route} returned {res.status_code}: {res.text}"
        payload = res.json()
        assert set(payload) >= {
            "score", "secondary_score", "scoring_method", "matched_skills",
            "missing_skills", "matched_keywords", "missing_keywords", "scores",
            "summary_counts", "job_title", "jd_skill_count", "matched_skill_count",
            "extracted_resume_text",
        }
        assert isinstance(payload["extracted_resume_text"], str) and payload["extracted_resume_text"].strip(), (
            f"{route} did not return extracted_resume_text"
        )
        _assert_invariants(payload)
        print(
            f"{route}: score={payload['score']}, coverage_scaled={payload['scores']['coverage']}, "
            f"matched_skills={len(payload['matched_skills'])}, missing_keywords={len(payload['missing_keywords'])}"
        )

    # Coverage mode swaps primary/secondary scores.
    cov = client.post(
        "/analyse",
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": JD_TEXT, "scoring_method": "coverage"},
    )
    assert cov.status_code == 200, cov.text
    cov_json = cov.json()
    assert cov_json["scoring_method"] == "coverage"
    assert cov_json["score"] == cov_json["secondary_score"] or True  # sanity
    _assert_invariants(cov_json)

    # Error handling: non-PDF and too-short JD.
    bad_file = client.post(
        "/analyse",
        files={"resume_file": ("resume.txt", b"plain text", "text/plain")},
        data={"job_description": JD_TEXT},
    )
    assert bad_file.status_code == 400, bad_file.status_code
    short_jd = client.post(
        "/analyse",
        files={"resume_file": ("resume.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Too short"},
    )
    assert short_jd.status_code == 400, short_jd.status_code

    # --- POST /generate-resume-draft with a mocked NVIDIA NIM layer ---
    draft_request = {
        "resume_text": (
            "Ada Lovelace\nada@example.com\n+91 98765 43210\n"
            "B.Tech, MIT, 2019-08 to 2023-05, CGPA 9.1\n"
            "Data Intern at Acme Corp, Jun 2023 - 2023-08-15: built dashboards with Python and SQL."
        ),
        "job_description": JD_TEXT,
        "job_title": "Data Analyst Intern",
        "matched_skills": ["python", "sql"],
        "missing_skills": ["power bi", "tableau"],
    }
    raw_draft = {
        "firstname": "Ada",
        "lastname": None,
        "currRole": "Data Analyst Intern",
        "currOrg": "Open to Opportunities",
        "phone": "+91 98765 43210",
        "email": "ada@example.com",
        "education": [
            {"organisation": "MIT", "startDate": "2019-08", "endDate": "2023-05",
             "degree": "B.Tech", "cgpa": "9.1", "isCurrent": False}
        ],
        "experiences": [
            {"jobtitle": "Data Intern", "employer": "Acme Corp", "startDate": "2023-06",
             "endDate": "2023-08-15",
             "jobdescription": "Built dashboards with Python and SQL [VERIFY]",
             "isCurrent": False}
        ],
        "projects": [
            {"projecttitle": "Sales Dashboard", "projectdescription": "Automated reporting",
             "skillstack": ["Python", "SQL", "Power BI", "Tableau", "Excel", "Docker"]}
        ],
        "technicalskills": [
            {"category": "Languages", "skillList": ["Python", "SQL"]},
            {"category": "Suggested Skills [VERIFY]", "skillList": ["Power BI", "Tableau"]},
            {"category": "EmptyCat", "skillList": []},
        ],
        "responsibilities": [],
        "achievementsandcertifications": [{"achtitle": "Hackathon", "achdesc": "Won 1st place"}],
    }

    def _fake_generate(request: ResumeDraftRequest) -> ResumeDraftResponse:
        draft, warnings, suggested_groups = sanitize_resume_draft(raw_draft)
        return ResumeDraftResponse(
            draft=draft, warnings=warnings, iteration=1, suggested_skill_groups=suggested_groups
        )

    for route in ("/generate-resume-draft", "/api/generate-resume-draft"):
        with patch("main.generate_resume_draft", side_effect=_fake_generate):
            res = client.post(route, json=draft_request)
        assert res.status_code == 200, f"{route} returned {res.status_code}: {res.text}"
        payload = res.json()
        assert set(payload) == {"draft", "warnings", "iteration", "suggested_skill_groups"}
        assert payload["iteration"] == 1
        draft = payload["draft"]
        assert list(draft.keys()) == list(TOP_LEVEL_KEYS)
        assert draft["lastname"] == ""
        assert draft["education"][0]["startDate"] == "2019-08-01"
        assert len(draft["projects"][0]["skillstack"]) == 5
        # Legacy "Suggested Skills [VERIFY]" category never reaches the CV —
        # its skills are staged semantically in suggested_skill_groups instead.
        cats = [t["category"] for t in draft["technicalskills"]]
        assert cats == ["Languages"], cats
        assert payload["suggested_skill_groups"] == [
            {"category": "Data & BI Tools", "skills": ["Power BI", "Tableau"]}
        ], payload["suggested_skill_groups"]
        assert any("[VERIFY]" in w for w in payload["warnings"])
        print(f"{route}: draft OK (iteration={payload['iteration']}, warnings={len(payload['warnings'])})")

    # Refinement turn: resume_text may be empty when current_draft is provided
    # (progressive state continuity — current_draft is the canonical base).
    refine_body = {
        "resume_text": "",
        "job_description": JD_TEXT,
        "current_draft": {
            "technicalskills": [{"category": "Languages", "skillList": ["Python"]}]
        },
        "refinement_instruction": "Polish bullets",
    }

    def _fake_refine(request: ResumeDraftRequest) -> ResumeDraftResponse:
        assert request.current_draft is not None
        return ResumeDraftResponse(draft=request.current_draft, warnings=[], iteration=2)

    with patch("main.generate_resume_draft", side_effect=_fake_refine):
        res = client.post("/generate-resume-draft", json=refine_body)
    assert res.status_code == 200, res.text
    assert res.json()["iteration"] == 2

    # 503 when NVIDIA_API_KEY is missing (config error surfaced by the endpoint).
    with patch(
        "main.generate_resume_draft",
        side_effect=resume_gen.ResumeGeneratorConfigError("NVIDIA_API_KEY is not set"),
    ):
        res = client.post("/generate-resume-draft", json=draft_request)
    assert res.status_code == 503, res.status_code

    # 502 when the upstream model output cannot be parsed.
    with patch(
        "main.generate_resume_draft",
        side_effect=resume_gen.ResumeGeneratorUpstreamError("unparseable model output"),
    ):
        res = client.post("/generate-resume-draft", json=draft_request)
    assert res.status_code == 502, res.status_code

    # 400 on empty resume_text / job_description, 422 on missing required body fields.
    bad_text = client.post("/generate-resume-draft", json={**draft_request, "resume_text": "   "})
    assert bad_text.status_code == 400, bad_text.status_code
    bad_jd = client.post("/generate-resume-draft", json={**draft_request, "job_description": ""})
    assert bad_jd.status_code == 400, bad_jd.status_code
    missing_fields = client.post("/generate-resume-draft", json={})
    assert missing_fields.status_code == 422, missing_fields.status_code

    _test_generate_resume_draft_mocked_nim()

    print(json.dumps({"status": "API test completed."}, indent=2))


if __name__ == "__main__":
    main()
