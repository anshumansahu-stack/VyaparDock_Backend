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

## [2026-12-17] - Backend: Progressive State Continuity (current_draft as Single Source of Truth) & Interactive Semantic Staging of Suggested Skills (Zero Premature CV Injection)

- **Files Modified:** `pipeline\step5_schemas.py`, `pipeline\step6_resumeGenerator.py`, `main.py`, `pipeline\test.py`, `test_api.py`
- **Changes Made:**
  - `pipeline\step5_schemas.py`:
    - New `SuggestedSkillGroup(BaseModel)` — `category: str` (semantic category such as "Languages", "Frameworks & Libraries", "Databases", "Cloud & DevOps", "Data & BI Tools") + `skills: List[str]` — representing the interactive staging pool of unverified skill suggestions that never touches the rendered CV.
    - `ResumeDraftResponse` gains `suggested_skill_groups: List[SuggestedSkillGroup] = []` alongside the unchanged `draft` / `warnings` / `iteration` fields.
    - `ResumeDraftRequest.resume_text` is now `Optional[str] = ""` — **required only on the initial draft** (when `current_draft` is None); on refinement turns the frontend may omit it entirely because `current_draft` (the latest live `methods.getValues()` JSON) is the strict canonical base. All other request fields (`job_description`, `job_title`, `matched_skills`, `missing_skills`, `current_draft`, `refinement_instruction`) are unchanged.
  - `pipeline\step6_resumeGenerator.py`:
    - **Semantic skill taxonomy:** new ordered `_SKILL_CATEGORY_RULES` (Databases → Languages → Frameworks & Libraries → Cloud & DevOps → Data & BI Tools, fallback "Tools & Platforms") with word-boundary keyword matching (`_semantic_category_for_skill`), so e.g. "MySQL"/"SQL Server" land in Databases before the bare "sql" Languages rule and "git" never claims "digital marketing". Helpers `_make_group_index` / `_add_skill_to_group_index` / `_build_suggested_groups` normalize + dedupe staging groups (case-insensitive category collapsing and skill dedupe) and **exclude any skill already present case-insensitively in `draft.technicalskills`**.
    - **Sanitizer cleanup (`sanitize_resume_draft`)** now returns a 3-tuple `(draft, warnings, suggested_skill_groups)`: `_extract_legacy_suggested_skills` strips any legacy `"Suggested Skills [VERIFY]"` category (or any category name carrying a `[VERIFY]` marker) out of `draft.technicalskills` entirely and routes its skills into `suggested_skill_groups` — the CV preview starts 100% clean and verified; model-emitted `suggested_skill_groups` keys are merged in and normalized the same way.
    - **Progressive `current_draft` priority:** `_build_system_prompt(mode)` is now mode-aware — refinement mode declares the CURRENT DRAFT the "SOLE AUTHORITATIVE STATE", demands MONOTONIC evolution, forbids reverting to the original resume text or dropping user-accepted skills, and treats `resume_text` strictly as read-only background fact verification. `_build_refinement_user_prompt` labels the current draft accordingly and gracefully handles an omitted `resume_text` ("not provided for this turn — the current draft above is your only source of facts"). The initial-mode prompt/schema now explicitly forbids placing MISSING SKILLS into `technicalskills` or creating any `[VERIFY]`/"Suggested Skills" category.
    - **Deterministic iteration guarantees:** new `_stage_initial_missing_skills` (Iteration 1) strips any missing skills the model leaked into `draft.technicalskills` (case-insensitive, empty categories dropped) and stages them — plus sanitizer-produced groups — into semantically categorized `suggested_skill_groups`; new `_enforce_monotonic_skill_preservation` (Iteration 2+) re-injects any skill present in `current_draft.technicalskills` that the model dropped (under its matching category or a recreated one), so refinements can only ever ADD skills, never silently remove user progress. `generate_resume_draft` returns the groups as `SuggestedSkillGroup` models.
  - `main.py`: `POST /generate-resume-draft` (+ `/api/` alias) now rejects an empty `resume_text` with HTTP 400 **only when `current_draft` is None** (Iteration 1); refinement turns with an empty/absent `resume_text` but a provided `current_draft` proceed normally. All other error mappings (502/503) unchanged.
  - `pipeline\test.py`: Step 8 updated for the 3-tuple sanitizer contract — asserts the legacy `"Suggested Skills [VERIFY]"` category is stripped from `technicalskills` (CV cats `== ["Languages"]`), its "Power BI" skill is semantically staged as `{"category": "Data & BI Tools", "skills": ["Power BI"]}`, the `[VERIFY]` bullet-claim warning still fires, and `ResumeDraftRequest` accepts refinement turns without `resume_text`. New **Step 9** (mocked NIM client) verifies: Iteration 1 puts `missing_skills` into `suggested_skill_groups` under the right semantic categories (Data & BI Tools / Databases), strips a leaked "Power BI" from `technicalskills`, keeps zero `[VERIFY]` pollution on the CV; Iteration 2 (with `resume_text` omitted) increments the iteration, preserves user-accepted "Power BI" and prior "SQL" monotonically against a degraded model output, and the refinement system/user prompts carry the SOLE AUTHORITATIVE STATE / no-resume-text contract.
  - `test_api.py`: `/generate-resume-draft` contract assertions updated — response payload keys are now `{draft, warnings, iteration, suggested_skill_groups}`, the mocked legacy category is verified stripped from the CV and staged as `[{"category": "Data & BI Tools", "skills": ["Power BI", "Tableau"]}]`, and a new endpoint test POSTs a refinement body with **empty `resume_text` + `current_draft`** expecting 200 (iteration 2). The mocked-NIM unit test now asserts Iteration 1 staging (`power bi` → Data & BI Tools, never on the CV) and Iteration 2 monotonic skill preservation with the authoritative-state prompt contract.
- **API Contract:** `POST /generate-resume-draft` now returns `{draft, warnings, iteration, suggested_skill_groups}` where `suggested_skill_groups` is `[{category, skills[]}, ...]` — semantically categorized, CV-free staging pools the frontend renders in the Garud popover for 1-click accept/dismiss. `draft.technicalskills` is guaranteed free of `[VERIFY]` categories and of unverified missing skills on Iteration 1, and monotonic (never reverts user-accepted skills) on Iteration 2+.
- **Verification:** `.\vyapardock_env\Scripts\python.exe pipeline/test.py` (Steps 1–9) and `.\vyapardock_env\Scripts\python.exe test_api.py` both pass with exit code 0 — Step 9 prints `iteration 1 suggested_skill_groups: [{'category': 'Data & BI Tools', 'skills': ['power bi', 'tableau']}, {'category': 'Databases', 'skills': ['mysql']}]` and `iteration 2 preserved CV skills: ['Power BI', 'Python', 'SQL']`.

## [2026-12-18] - Backend: Garud Default Dates, Skill-Tag Sanitizer & Capitalization, Manual-Only Missing-Keyword Guardrail

- **Files Modified:** `pipeline\step6_resumeGenerator.py`, `pipeline\test.py`
- **Files Created:** None — **no new Python dependencies**, so nothing had to be installed into `vyapardock_env` (all work uses the standard library `datetime` plus the existing `re`/`json`).
- **Changes Made:**
  - **Garud default-date rule:** new `_today_iso()` (local `YYYY-MM-DD`), `_normalize_start_date_with_default()` and `_normalize_end_date_with_default()` helpers, now used by the `_sanitize_education` / `_sanitize_experiences` / `_sanitize_projects` / `_sanitize_responsibilities` sanitizers — when the model returns a **null/empty** date, a default is auto-filled: the current date for a missing start (or single) date, and `"Present"` for a missing end date when the entry is marked current (`isCurrent`), otherwise the current date. Invalid **non-empty** dates still blank out to `""` for manual correction, so the Step 8 invariant (`"not-a-date"` → `""`) is fully preserved.
  - **Skill-tag sanitizer & capitalization:** new `_capitalize_skill()` (`text[:1].upper() + text[1:]` — first letter uppercased while internal camelCase/acronyms are preserved, e.g. `fastAPI` → `FastAPI`) and `_split_skill_fragments()` (splits raw strings on every disallowed character per `_SKILL_BAD_CHARS_RE` — commas, semicolons, ampersands, etc. — and compresses over-long fragments on whitespace, dropping anything that still cannot match the frontend tag validation regex). `_sanitize_skillstack` and `_sanitize_technical_skills` now split invalid/compound tags into valid smaller tags (≤25 chars), capitalize every tag and deduplicate case-insensitively; the 5-tag skillstack cap + warning are unchanged. The suggested-skill staging pool deliberately keeps using `_clean_skill_text` verbatim, so the `suggested_skill_groups` contract (Steps 8–9 assertions) stays byte-identical.
  - **Manual-only missing-keyword guardrail:** new `_block_missing_skill_autoinsert(new_draft, old_draft, missing_skills)` — on refinement turns (Iteration 2+) any skill the model ADDS to `technicalskills` that is not already present in `current_draft` and that matches the request's `missing_skills` / missing keywords list is stripped (empty categories dropped); wired into `generate_resume_draft` BEFORE `_enforce_monotonic_skill_preservation`, so the AI can never create, modify or auto-insert skills from missing keywords — only skills the user already added (or explicitly accepted from the staging pool) survive. The refinement system prompt gained a STRICT "MANUAL-ONLY RULE" line forbidding missing-keyword skill insertion even when the refinement instruction asks for it.
  - `sanitize_resume_draft` docstring updated to document both new guarantees; all routes, request/response schemas (`ResumeDraftRequest`/`ResumeDraftResponse`/`SuggestedSkillGroup`) and the JSON circulation contract are 100% unchanged.
  - `pipeline\test.py`: appended sequential **Step 10** (`test_step10_tag_sanitizer_dates_and_guardrail`) covering — (1) tag splitting/capitalization/dedupe (`["python, java","fastAPI","FASTAPI","react&redux"]` → `["Python","Java","FastAPI","React","Redux"]`; `"power bi;;tableau"` → `["Power bi","Tableau","Excel"]`; `skillList` dedupe) plus a regex + leading-uppercase invariant over every emitted CV tag; (2) Garud default-date population (null start → today, null end + `isCurrent` → `"Present"`, empty non-current end → today, invalid non-empty → `""`); (3) "Present" semantics (present-words bypass the end-date comparison; empty current end date resolves to `"Present"` — the backend counterpart of the frontend's "Present" error-clearing/bypass rules); (4) the mocked-NIM refinement guard (an attempted `"Power BI"` auto-insert from `missing_skills` is blocked while the existing `"Python"` survives, and the refinement prompt carries the MANUAL-ONLY RULE).
- **Verification:** `.\vyapardock_env\Scripts\python.exe pipeline/test.py` (Steps 1–10) and `.\vyapardock_env\Scripts\python.exe test_api.py` both pass with exit code 0. Step 10 prints `split skillstacks: ['Python', 'Java', 'FastAPI', 'React', 'Redux'] / ['Power bi', 'Tableau', 'Excel']`, `default dates: start=2026-12-18, current end='Present'` and `guarded CV skills after blocked auto-insert: ['Python']`.

## [2026-12-18] - Backend: Canonical Skill-Tag Casing via Shared canonicalTags.json Dictionary (Zero AI Calls) & Padded-Slash Compound Splitting

- **Files Modified:** `pipeline\step6_resumeGenerator.py`, `pipeline\test.py`
- **Files Created:** `pipeline\skillWords\canonicalTags.json` — the canonical lowercase-key → industry-casing dictionary (~170 terms across databases, frameworks/libraries, cloud/DevOps, languages and BI/data tools: mysql → MySQL, postgresql → PostgreSQL, mongodb → MongoDB, power bi → Power BI, nodejs/node.js → Node.js, github → GitHub, aws → AWS, ci/cd → CI/CD, …). Byte-identical copy maintained at `VyaparDock/src/components/Create_Resume/utils/canonicalTags.json` (separate deployable repos — no cross-repo import). **No new Python dependencies** — `pathlib`/`json` only, nothing installed into `vyapardock_env`.
- **Changes Made:**
  - `_load_canonical_skill_tags()` loads the dictionary at import time (missing/corrupt file degrades gracefully to an empty lookup); `_capitalize_skill(text)` now (1) looks up `text.strip().lower()` in the dictionary and returns the exact canonical value when matched, and (2) otherwise falls back to `text[:1].upper() + text[1:]` preserving internal user casing (fastAPI → FastAPI) — **no AI model is called anywhere in this path**. Used by `_sanitize_skillstack` and `_sanitize_technical_skills`, so canonical casing lands on every sanitized CV tag.
  - New `_SKILL_PADDED_SLASH_RE` (`\s+/\s+`): `_split_skill_fragments` now also splits padded `" / "` compounds ("react / redux" → "React" + "Redux") while dots and UNPADDED slashes stay intact — `Node.js`, `Next.js` and `C++/Java` are never erroneously split; `,`/`;`/`&`/`|` splitting is unchanged. The suggested-skill staging pool still uses `_clean_skill_text` verbatim (Steps 8–9 contract untouched).
  - `pipeline\test.py` Step 10 extended: the `"power bi;;tableau"` skillstack expectation is updated to the canonical `["Power BI", "Tableau", "Excel"]`, and new part-5 assertions verify `mysql`→`MySQL`, `POWER BI`→`Power BI`, `postgresql`→`PostgreSQL`, `mongodb`→`MongoDB`, `nodejs`/`node.js`→`Node.js`, `github`→`GitHub`, `aws`→`AWS`, fallback capitalization (`fastAPI`→`FastAPI`, `myCustomTool`→`MyCustomTool`), dotted-term/padded-slash splitting behavior, and end-to-end canonical output through `sanitize_resume_draft` (`skillList` → `["MySQL", "Node.js", "GitHub", "AWS"]`, `skillstack` → `["Power BI", "PostgreSQL", "CustomTool"]`).
- **Verification:** `.\vyapardock_env\Scripts\python.exe pipeline/test.py` (Steps 1–10) and `.\vyapardock_env\Scripts\python.exe test_api.py` both pass with exit code 0. Frontend counterpart verified separately: `npm run build` exit 0 plus a Node ESM probe confirming identical canonical/splitting behavior (`VyaparDock/CHANGELOG.md` [2026-12-18] canonical-casing entry).
