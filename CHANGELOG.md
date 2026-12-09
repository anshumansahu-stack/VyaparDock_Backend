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
