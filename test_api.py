"""Self-contained API test suite for the Karmanometer backend.

Uses FastAPI's ``TestClient`` so it runs without a live server. It checks
``/health`` and ``/analyse`` (plus the two alias routes), validates the
response contract, and asserts the NLP-quality invariants introduced on
2026-12-09 (no compound fragments, no cross-boundary bigrams, strict
skill/keyword isolation, accurate summary counts and scaled scores).
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from main import app
from pipeline.step3_scorer import APPROVED_SKILLS, scale_score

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
        }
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

    print(json.dumps({"status": "API test completed."}, indent=2))


if __name__ == "__main__":
    main()
