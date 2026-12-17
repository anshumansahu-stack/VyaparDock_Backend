# Changelog

All notable changes to this project will be documented in this file.

## 2026-12-01

### Changed
- `src/components/Karman_o_meter/KarmanOMeter.jsx`: Enhanced the KarmanOMeter component with new features and improvements for better user interaction and data handling. Added backend integration to analyse resume against job description.
- `src/components/ROMComps/InputFields/FileEntry.jsx`: Updated FileEntry component to support additional file input functionalities and improved validation.
- `src/components/ROMComps/InputFields/TextAreaEntry.jsx`: Refined TextAreaEntry component for better usability and text input handling.
- `src/components/Karman_o_meter/ROMComps/Submitted.jsx`: Fixed minor issues in the Submitted component to ensure proper rendering of submitted content. Enhanced to display analysis results from backend.
- `src/components/Karman_o_meter/ROMComps/Submitted/MissingKeywords.jsx`: Improved MissingKeywords component to provide clearer feedback when keywords are missing. Now properly consumes data from ROMContext.
- `src/components/Karman_o_meter/ROMComps/Submitted/MissingSkills.jsx`: Enhanced MissingSkills component to better highlight missing skills and guide users on how to address them. Now properly consumes data from ROMContext.
- `src/components/Navbar.jsx`: Updated Navbar component with new navigation options and improved styling for a more intuitive user experience.

## 2026-12-02

### UI Enhancements

#### Submitted Component
- **Scrollable Container**: Added a scrollable container with hidden scrollbars to prevent overflow issues. The container now has a maximum width and height to ensure proper layout on all screen sizes.
- **Button Layout**: Replaced the single button at the bottom with two buttons:
  - "Take me to Resume Builder" (redirects to `/create_resume/personal_details`)
  - "Share Output" (placeholder for sharing functionality)
- **State Management**: Implemented state management to track the analyzing process. The component now simulates a 3-second analysis delay for a smoother user experience.

#### StatusState Component
- **Buffering Symbol**: Added a buffering symbol that pulses during the analysis process to provide visual feedback to users.
- **Transitions**: Enhanced transitions with smooth animations for state changes (e.g., "Analysing..." to "Done!").

#### ResumeMeter Component
- **Animated Score Counter**: Implemented an animated score counter that increments smoothly from 0 to the calculated value. The animation runs over 2 seconds for a polished effect.
- **Needle Animation**: Enhanced the meter needle to rotate smoothly to its final position, providing visual feedback during the analysis process.
- **State Awareness**: The component now reacts to the analyzing state, resetting animations when analysis begins and playing them when analysis completes.

#### CSS Enhancements
- **Animations**: Added new CSS animations for buffering symbols and transitions. The `bufferingPulse` animation provides a smooth pulsing effect during analysis.
- **Transitions**: Enhanced global transition properties to ensure consistent and smooth animations across the application.
- **Scroll Behavior**: Improved scroll behavior with smooth scrolling enabled for better user experience.

### Technical Details
- **State Management**: Used React's `useState` and `useEffect` hooks to manage component state and lifecycle.
- **Animations**: Implemented CSS-based animations for smooth transitions and visual feedback.
- **Responsive Design**: Ensured the layout remains responsive across different screen sizes with proper alignment and spacing.

### User Experience Improvements
- **Visual Feedback**: Users now receive clear visual feedback during the analysis process, including a pulsing buffering symbol and animated meter needle.
- **Smooth Transitions**: All UI elements transition smoothly between states, reducing jarring visual changes.
- **Professional Appearance**: The overall design is more polished and professional, with attention to detail in animations and layouts.

### Backend Integration
- The backend API at `http://localhost:8000/analyse` is now fully integrated with the frontend. When the 'Analyse Resume' button is pressed, it sends the resume file and job description to the backend, which returns analysis results including:
  - Primary and secondary scores (cosine and coverage)
  - Matched skills
  - Missing skills
  - Missing keywords
- The frontend components now properly consume this data through the ROMContext and display relevant information to the user.

### Technical Details
- Backend uses FastAPI with CORS configured for localhost development
- Resume analysis pipeline includes PDF extraction, text cleaning, scoring, and keyword gap analysis
- Frontend handles form validation before submitting to backend
- Processing state is managed to provide feedback during analysis
- Analysis results are stored in context and displayed across multiple components

## [2026-12-06] - Backend: Expand Diagnostic Score & Skill/Keyword Gap Payload
- **Files Modified:** `main.py`, `pipeline\step5_schemas.py`, `pipeline\step3_scorer.py`, `pipeline\step4_keywordGap.py`, `pipeline\test.py`
- **Changes Made:**
  - `main.py`: Added optional `job_title` form field to `/analyse`; compute both cosine and coverage scores, matched/missing skills and keywords, summary counts, and job title (form override or heuristic extraction); return the expanded diagnostic payload in `AnalyseResponse`.
  - `pipeline\step5_schemas.py`: Added `DiagnosticScores` and `DiagnosticSummary` models; added `matched_keywords`, `scores`, `summary_counts`, and `job_title` fields to `AnalyseResponse` while keeping all existing fields for backward compatibility.
  - `pipeline\step3_scorer.py`: Added `scale_score` helper to scale 0-10 scores to 0-100 (clamped, rounded to one decimal).
  - `pipeline\step4_keywordGap.py`: `analyze_keyword_gaps` now also returns `matched_keywords`; keyword lists are deduplicated and complete (no top-k truncation).
  - `pipeline\test.py`: Updated stepwise assertions to validate the new diagnostic payload fields (scores, matched/missing skills and keywords, summary_counts, job_title) without creating new functions.

## [2026-12-08] - Backend: Expand Score & Skill Diagnostic Payload

- **Files Modified:** `main.py`, `pipeline\step5_schemas.py`, `pipeline\step3_scorer.py`, `pipeline\step4_keywordGap.py`, `pipeline\test.py`
- **Changes Made:**
  - Added dual `scores` (`cosine` and `coverage`), `matched_skills`, `matched_keywords`, and `summary_counts` to the response payload while keeping existing routes unchanged.

## [2026-12-09] - Backend: Refine Keyword Extraction, N-Gram Subsumption & Skill Isolation
- **Files Modified:** `pipeline\step2_textCleaner.py`, `pipeline\step3_scorer.py`, `pipeline\step4_keywordGap.py`, `pipeline\skillWords\skill_terms_extra.json` (new), `pipeline\test.py`, `test_api.py`
- **Changes Made:**
  - `pipeline\step2_textCleaner.py`: Added `split_clauses()` to split raw text on newlines, bullet markers (`• - * +`), pipes, semicolons, commas, and sentence-ending punctuation; `clean_text()` is now clause-aware and preserves `\n` between clauses so downstream n-gram generation can recover boundaries (all existing consumers use `str.split()`/regex tokenizers, which treat `\n` as whitespace, so behavior is backward compatible).
  - `pipeline\step3_scorer.py`: Repointed `_SKILL_TERMS_PATH`/`_EXTRA_SKILL_TERMS_PATH` into `pipeline/skillWords/` and load a new `skill_terms_extra.json` of obvious tool nouns (`tableau`, `excel`, `powerbi`, `scikitlearn`, `sklearn`, `pandas`, `numpy`, `matplotlib`, etc.) so tools are recognized as skills (506 → 545) instead of leaking into keywords.
  - `pipeline\step4_keywordGap.py`: Rewrote the keyword engine to be clause-boundary-aware (n-grams never cross clause boundaries), POS-filtered (rule-based `heuristic_pos` + `_valid_bigram` allows ADJ+NOUN, ADJ+gerund, and canonical NOUN+NOUN/NOUN+gerund; rejects VERB-first and NOUN+ADJ inversions), lemmatization-deduplicated (`lemmatize_token` collapses analyse/analysis/analyzing/analyst), subsumption-pruned via coverage-based greedy selection (canonical phrases locked first; constituent 1-grams suppressed unless they appear standalone), and strictly skill-isolated (`_skill_fragment_tokens` strips skill surfaces and non-generic skill fragments from keyword lists). No new dependencies — NLTK/spaCy data is unavailable, so POS/lemmatization are deterministic rule-based fallbacks using only already-installed libraries.
  - `pipeline\skillWords\skill_terms_extra.json`: New optional extension taxonomy of tool nouns merged into `APPROVED_SKILLS`.
  - `pipeline\test.py`: Added Step 7 targeted assertions (no `bi`/`scikit`/`learn` fragments, no cross-boundary bigrams, zero skill/keyword overlap, canonical phrases kept whole, analyse/analysis dedup, accurate `summary_counts` and scaled `scores.coverage`).
  - `test_api.py`: Rewrote as a self-contained `TestClient` suite covering `/health` and all three `/analyse` alias routes plus error handling, with the same NLP-quality invariant assertions.
- **Algorithm & Payload Impact:** `matched_keywords`/`missing_keywords` no longer contain compound fragments (`power`/`bi`, `scikit`/`learn`) or cross-boundary bigrams (`dashboards power`, `pandas numpy`); tool nouns moved exclusively to `matched_skills`/`missing_skills`; `summary_counts.total_jd_skills`/`jd_skill_count` now include tool skills (e.g. 14 for the Data Analyst JD) with zero double-counting in keywords; `scores.coverage` reflects the deduplicated skill set. The `AnalyseResponse` schema and all routes in `main.py`/`step5_schemas.py` are unchanged, so the frontend contract is fully preserved.

## [2026-12-09] - Backend: Add Grounded AI Resume Draft & Iterative Refinement Endpoint
- **Files Modified:** `main.py`, `pipeline\step5_schemas.py`, `pipeline\step6_resumeGenerator.py` (new), `requirements.txt`, `pipeline\test.py`, `test_api.py`
- **Changes Made:**
  - `pipeline\step5_schemas.py`: Added `extracted_resume_text: str = ""` to `AnalyseResponse` (fully backward-compatible) so the frontend can reuse the extracted PDF text without a second upload; added `ResumeDraftRequest` (`resume_text`, `job_description`, `job_title`, `matched_skills`, `missing_skills`, `current_draft`, `refinement_instruction`) and `ResumeDraftResponse` (`draft`, `warnings`, `iteration`) models for the new endpoint.
  - `pipeline\step6_resumeGenerator.py` (new): NVIDIA NIM integration via the OpenAI-compatible client (`OpenAI(base_url="https://nvidia.com")`, model `os.getenv("NVIDIA_RESUME_MODEL", "mistralai/mistral-large-4-1t-a52b")`, `temperature=0.2`, `response_format={"type": "json_object"}`, `python-dotenv` for `.env`); anti-hallucination prompting with a zero-fabrication rule for initial drafts (missing JD skills quarantined in a `"Suggested Skills [VERIFY]"` category, inferred bullet claims tagged `[VERIFY]`) and a surgical iterative-refinement mode (`current_draft` as source of truth + `refinement_instruction`); deterministic `sanitize_resume_draft(raw) -> (draft, warnings)` post-sanitizer guaranteeing all 19 top-level keys with exact casing and zero `null`s, `YYYY-MM` → `YYYY-MM-01` date normalization with `"Present"` preserved for current entries, `\n– ` bullet formatting with length clamps (job/posdescription ≤ 1000, projectdescription ≤ 500, achdesc ≤ 300), `skillstack` capped at 5 valid ≤ 25-char tags, empty `skillList` categories dropped, and `warnings` for `[VERIFY]` items plus missing required personal fields; `ResumeGeneratorConfigError` (→ HTTP 503) and `ResumeGeneratorUpstreamError` (→ HTTP 502).
  - `main.py`: `/analyse` (and both aliases) now returns `extracted_resume_text` (raw PDF text); new `POST /generate-resume-draft` endpoint plus `/api/generate-resume-draft` proxy alias with 400/502/503 error handling; CORS now supports a comma-separated `ALLOWED_ORIGINS` env var in addition to `FRONTEND_ORIGIN`, defaulting to `http://localhost:5173`, `http://127.0.0.1:5173` and the production Vercel origin — ready for Render + Vercel deployment; app version bumped to 1.1.0.
  - `requirements.txt`: added `openai==3.66.0` and `python-dotenv==1.2.4` (plus transitive `jiter`, `sniffio`).
  - `pipeline\test.py`: new Step 8 unit tests for `sanitize_resume_draft` (date normalization incl. `YYYY-MM`→`YYYY-MM-01` and invalid→`""`, 5-tag `skillstack` cap, empty `skillList` removal, null-free 19-key schema compliance, `[VERIFY]`/missing-required-field warnings) plus `extracted_resume_text` assertions on the `/analyse` TestClient response.
  - `test_api.py`: `extracted_resume_text` contract assertions on all three `/analyse` routes; mocked `POST /generate-resume-draft` tests (200 with full draft-schema validation on both routes, 503 without `NVIDIA_API_KEY`, 502 on unparseable upstream output, 400 on empty `resume_text`/`job_description`, 422 on missing body fields) and a mocked-NIM `generate_resume_draft` flow test verifying iteration 1 → 2 on refinement and `model`/`temperature`/`response_format` passthrough.
- **API Contract:** `POST /generate-resume-draft` accepts a `ResumeDraftRequest` JSON body and returns `{draft, warnings, iteration}` where `draft` matches the frontend `Create_Resume` schema 100% (19 top-level keys, exact casing, no `null` values) — ready for `methods.reset(aiResumeJson)` in the `Create_Resume` module.

## [2026-12-17] - Backend: Fix NVIDIA NIM Resume Model (Qwen Default + Gemma Fallback)

- **Files Modified:** `pipeline\step6_resumeGenerator.py`, `.env` (local), `.env.example` (new), `render.yaml` (new)
- **Changes Made:**
  - `pipeline\step6_resumeGenerator.py`:
    - `NVIDIA_BASE_URL` now defaults to `https://integrate.api.nvidia.com/v1` (explicit constant `DEFAULT_NVIDIA_BASE_URL`, unchanged behaviour, documented as the default).
    - Default `NVIDIA_RESUME_MODEL` switched from `mistralai/mistral-large-4-1t-a52b` to `qwen/qwen4-35b-a3b`; added `NVIDIA_FALLBACK_MODEL` (default `google/gemma-3-12b-it`) with automatic one-shot retry on the fallback model whenever the primary model raises an upstream error.
    - `max_tokens` lowered from 8192 to `3500` (`RESUME_MAX_TOKENS`); Qwen models now receive `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` (via `_nim_create_kwargs`) so NIM never returns `choices[0].message.content = None` (Qwen thinking mode otherwise consumes the whole completion budget); the `extra_body` is deliberately omitted on the Gemma fallback because NIM rejects the Qwen-only chat-template kwarg for non-Qwen models.
    - `ResumeGeneratorUpstreamError` (HTTP 502) now embeds the exact upstream exception text verbatim — e.g. `NVIDIA NIM request failed for model 'qwen/qwen4-35b-a3b': Error code: 502 - {...}` — and, when the fallback also fails, both upstream error texts appear in the message.
  - `.env` / `.env.example` (new): set `NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1`, `NVIDIA_RESUME_MODEL=qwen/qwen4-35b-a3b`, `NVIDIA_FALLBACK_MODEL=google/gemma-3-12b-it` (`.env.example` is the committable template; `.env` stays git-ignored with an empty `NVIDIA_API_KEY` to be filled locally).
  - `render.yaml` (new): Render Blueprint (`web` service, `uvicorn main:app --host 0.0.0.0 --port $PORT`) with `NVIDIA_RESUME_MODEL=qwen/qwen4-35b-a3b`, `NVIDIA_FALLBACK_MODEL=google/gemma-3-12b-it`, `NVIDIA_BASE_URL`, an `ALLOWED_ORIGINS` value for the production frontend, and `NVIDIA_API_KEY` marked `sync: false` (set in the Render dashboard, never committed).
- **Verification:** `.\vyapardock_env\Scripts\python.exe pipeline/test.py` (Steps 1–8) and `.\vyapardock_env\Scripts\python.exe test_api.py` both pass, plus additional mocked-NIM sanity checks confirming: Qwen default model gets `extra_body` + `max_tokens=3500`; a Qwen upstream error retries on `google/gemma-3-12b-it` without `extra_body`; and the exact upstream 502 exception detail is preserved inside `ResumeGeneratorUpstreamError`.

## [2026-12-17] - Backend: Multi-Stage PDF Extraction Fallback Chain for Browser-Generated (Skia/Chrome CID-Font) PDFs

- **Files Modified:** `pipeline\step1_pdfExtractor.py`
- **Changes Made:**
  - `extract_text_from_pdf` was rebuilt as a **multi-stage extraction fallback chain**: (1) layout-aware PyMuPDF (the existing region/column-ordered span geometry pass — MuPDF decodes Skia/Chrome subsetted-font CID `ToUnicode` maps natively), (2) plain PyMuPDF `fitz.open(stream=bytes, filetype="pdf")` + `page.get_text("text", sort=True)` reading-order text, (3) layout-aware pdfplumber/pdfminer.six character boxes through the same ordering, and (4) plain pdfplumber `pdfplumber.open(io.BytesIO(bytes))` + `page.extract_text()` joined per page. Each stage's output is normalized (`_normalize_extracted_text`: NFKC + space/tab/NBSP collapse + 3+-blank-line squeeze) and accepted only when `_readable_alnum_count(text) >= _MIN_READABLE_ALNUM_CHARS` (30) — the gate counts **only** `[A-Za-z0-9]`, so valid UTF-8 typography (–, •, ') never triggers a rejection.
  - New `_PdfStructureError(ValueError)` marks fatal structural problems (encrypted / password-protected / corrupted / zero pages); the chain re-raises those immediately instead of falling through, while any other per-stage exception (or text-poor output) silently advances to the next engine. Per-page read errors inside the layout passes no longer abort the whole document — remaining pages still contribute and later stages can recover skipped content. `_PdfStructureError` subclasses `ValueError`, so `main.py`'s HTTP 400 mapping and the CLI's `except (OSError, ValueError)` behave exactly as before.
  - Public API (`extract_text_from_pdf(pdf_bytes) -> str`), the CLI entry point, and every downstream pipeline module are unchanged; `requirements.txt` already pinned `pymupdf>=1.24.0` and `pdfplumber>=0.11.0`, so no dependency changes.
- **Diagnostic finding:** the bundled `pipeline/testcv/my_resume (1).pdf` sample (producer `jsPDF 4.0.0`) is **image-only** — both pages contain 0 text spans and 2 embedded raster images each (1588×2208, 1588×806), so no text extractor can read it and it is still (correctly) rejected with the "no extractable text … OCR is not enabled" message; supporting it would require an OCR step, which is intentionally out of scope. Genuine Chrome/Edge "Save as PDF" (Skia) exports with subsetted Google Fonts (`EB Garamond`, `Inter`) carry real CID `ToUnicode` text layers and are now recovered by whichever chain stage reads them.
- **Verification:** `.\vyapardock_env\Scripts\python.exe pipeline/test.py` (Steps 1–8) and `.\vyapardock_env\Scripts\python.exe test_api.py` both pass with exit code 0. Probe run over `pipeline/testcv`: `Resume Anshuman updated.pdf` → 4108 chars / 3392 alnum (stage 1, byte-identical output to before), `23CHB0A03-CV.pdf` → 3501 chars / 2836 alnum (stage 1, unchanged), `my_resume (1).pdf` → rejected after all four stages (image-only), empty bytes and non-PDF garbage → `ValueError` as before.
