# VyaparDock Backend

FastAPI backend for VyaparDock — resume-to-JD analysis (Karman-o-Meter), the
Google-OAuth Master Profile Vault (MongoDB / motor), Garud AI draft &
refinement (multi-provider cascade: NVIDIA NIM → OpenRouter → Groq → Gemini →
deterministic local fallback), and the Milestone 3A/3B **Sandhaan** job-search
surface (skill bags, master skill library, Jooble + Adzuna + seeded fallback
search, Karman job reranking, one-click save-to-JD / save-both).

> ℹ️ **Terminology:** internal engineering build labels are **Milestones**
> (Milestone 1 … Milestone 7 — see CHANGELOG.md); they are unrelated to any
> product-roadmap "phase". MIT licensed — see [LICENSE](./LICENSE).

## Directory tree

```text
VyaparDock_Backend/
├── main.py                     # FastAPI entry point — routers, /health, /analyse
│                               #   (+ /karman_o_meter, /api/karman_o_meter),
│                               #   /generate-resume-draft; .env + sys.path anchors
├── database.py                 # Lazy async motor singleton, index bootstrap, 503
│                               #   degradation when MONGODB_URI is missing
├── auth_session.py             # Google id_token verification, HS256 session JWT,
│                               #   vyapar_session cookie, get_current_user dependency
├── auth_routes.py              # POST /api/auth/google · GET /api/auth/me ·
│                               #   POST /api/auth/logout
├── auth_vault_schemas.py       # Pydantic contracts: auth, vault payload/response,
│                               #   project ingest, quickcraft auto-select,
│                               #   refine-entry, artifact-bucket models
├── vault_store.py              # master_vault sanitize + completion model + the
│                               #   artifact buckets (savedJDs / savedResumes /
│                               #   savedCoverLetters / savedJobs) under the
│                               #   per-user maxStorageLimit (default 10, hard
│                               #   ceiling 20) — dedupe/bump + atomic $pull deletes
├── vault_routes.py             # GET/PUT /api/vault (PUT auto-computes the hidden
│                               #   per-entry skillBags; both serve maxStorageLimit),
│                               #   project ingest, quickcraft auto-select, artifact
│                               #   endpoints, ATOMIC resume-unit CRUD
│                               #   (/api/vault/resumes), Saved Jobs
│                               #   (/api/vault/jobs) + bulk Clear-Storage endpoints
│                               #   (DELETE /api/vault/{resumes|jds|jobs})
├── resume_routes.py            # POST /api/resume/refine-entry (FINAL v2.1 matrix)
├── sandhaan_routes.py          # Milestone 3A: GET /api/sandhaan/profile-skills,
│                               #   GET /api/skills/library, POST /api/skills/normalize,
│                               #   POST /api/sandhaan/search, POST /api/sandhaan/save-jd
├── sandhaan_schemas.py         # Milestone 3A Pydantic contracts (search request/job card/
│                               #   response, profile-skills, library, normalize, save-jd)
├── requirements.txt            # Pinned runtime dependencies — httpx is the single
│                               #   HTTP client of the Sandhaan connectors; without it
│                               #   the connectors report "unconfigured" and the seeded
│                               #   dataset serves every request
├── .env.example                # Committable template (NIM, MongoDB, Google OAuth,
│                               #   JWT, JOOBLE_*, ADZUNA_*) — PLACEHOLDERS ONLY, no
│                               #   real credentials; copy to .env (git-ignored)
├── .gitignore                  # vyapardock_env/, __pycache__/, *.py[cod],
│                               #   tempCodeRunnerFile*, .env, .vscode/
├── LICENSE                     # MIT (+ third-party attribution notes)
├── render.yaml                 # Render Blueprint (uvicorn main:app)
├── CHANGELOG.md                # Full change history (house format)
├── test_api.py                 # Companion self-contained TestClient suite for the v1 surface
└── pipeline/
    ├── step1_pdfExtractor.py   # Multi-stage PDF text extraction fallback chain
    ├── step2_textCleaner.py    # Clause-aware text cleaning
    ├── step3_scorer.py         # Cosine / coverage scoring (APPROVED_SKILLS)
    ├── step4_keywordGap.py     # Keyword & skill gap analysis
    ├── step5_schemas.py        # Analyse/draft response schemas
    ├── step6_resumeGenerator.py# NVIDIA NIM grounded draft + canonical skill-tag
    │                           #   sanitizer family (canonicalTags.json casing)
    ├── step7_projectIngest.py  # Garud README/proof project ingestion
    ├── step8_quickcraftAutoSelect.py  # Garud JD auto-select for QuickCraft
    ├── garud_local_fallback.py       # Deterministic local matchers/synths — zero
    │                                 #   dead-end fallbacks when every AI gateway
    │                                 #   fails (QuickCraft auto-select + Milestone 2
    │                                 #   refine-entry & project-ingest synthesis)
    ├── step9_entryRefiner.py   # Per-entry granular refinement
    ├── sandhaan_engine.py      # Milestone 3A/3B engine: skillBags extractor, master skill
    │                           #   library, role-alias query expansion, Jooble connector
    │                           #   (primary live provider), Adzuna fallback, 31 seeded
    │                           #   Indian jobs, on-demand lazy TTL job_search_cache
    │                           #   (SANDHAAN_CACHE_TTL_SECONDS, 900–3600s clamp),
    │                           #   spam/dedupe pruner, Karman job scorer, search pipeline
    ├── test.py                 # Sequential Steps 1–29 test suite (run in vyapardock_env)
    ├── skillWords/
    │   ├── canonicalTags.json  # Canonical lowercase-key → industry-casing dictionary
    │   ├── taxonomy.json       # Skill taxonomy
    │   ├── skill_terms.json    # Approved skill terms (step3)
    │   ├── skill_terms_extra.json  # Tool-noun extensions (step3)
    │   └── wordCheck.py        # Skill-term helper
    └── testcv/                 # Sample resume PDF fixtures used by both test suites
```

## Running

```powershell
# from VyaparDock_Backend/
.\vyapardock_env\Scripts\Activate.ps1   # or activate however you prefer
uvicorn main:app --reload                # http://localhost:8000/docs

# Local verification gates (Steps 1–29, fully offline — fake motor DB + mocked
# NIM/Google seams). No CI workflow is committed in either repository — these
# gates run locally on every change.
.\vyapardock_env\Scripts\python.exe pipeline\test.py
.\vyapardock_env\Scripts\python.exe test_api.py
```

## Configuration (`.env`, see `.env.example`)

| Variable | Purpose |
| --- | --- |
| `NVIDIA_API_KEY` (+`NVIDIA_BASE_URL`/`NVIDIA_RESUME_MODEL`/`NVIDIA_FALLBACK_MODEL`) | Garud AI draft / ingest / auto-select / refine |
| `OPENROUTER_API_KEY` / `GROQ_API_KEY` / `GEMINI_API_KEY` (+`*_BASE_URL`/`*_MODEL` overrides) | Optional secondary AI providers — Garud cascades through every configured provider (OpenRouter → Groq → Gemini) on 502/503/504/429/timeouts/empty responses with jittered 0.8s/1.6s backoff; unconfigured = skipped |
| `MONGODB_URI` / `MONGODB_DB_NAME` | Master Profile Vault + auth (rest of the API runs without it) |
| `MONGODB_SERVER_SELECTION_TIMEOUT_MS` / `MONGODB_CONNECT_TIMEOUT_MS` | Optional MongoDB timeout overrides (defaults 20000 / 15000 ms — sized for Atlas cold starts; malformed values fall back to the defaults) |
| `GOOGLE_CLIENT_ID` / `JWT_SECRET_KEY` (+cookie tuning) | Google OAuth + session cookie |
| `JOOBLE_API_KEY` | Milestone 3B primary live job provider (`POST https://jooble.org/api/{key}`) — wrapped in the lazy cache so filter/pill toggles never burn quota |
| `SANDHAAN_CACHE_TTL_SECONDS` | On-demand lazy cache TTL (default 1800 = 30 min, clamped 900–3600); a Jooble call fires only on cache miss/expiry — zero background cron |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` / `ADZUNA_COUNTRY` | Optional secondary job provider — missing keys (or any provider failure) fall back seamlessly to the seeded Indian dataset |
| `ALLOWED_ORIGINS` / `FRONTEND_ORIGIN` | Extra CORS origins |

## MongoDB Atlas operations notes (cold starts)

- **IP allowlist:** set the Atlas **Network Access** allowlist to `0.0.0.0/0` —
  Render free-tier outbound IPs are dynamic, so a narrower allowlist silently
  drops the connection.
- **Paused clusters:** free-tier (M0) clusters pause after 60 days of
  inactivity; the first connection after a pause takes 30-60s to wake. The
  backend tolerates this: the motor client uses a 20s server-selection / 15s
  connect timeout (env-overridable via `MONGODB_SERVER_SELECTION_TIMEOUT_MS` /
  `MONGODB_CONNECT_TIMEOUT_MS`), pins `certifi.where()` as the TLS CA bundle,
  and `main.py` schedules a **background index-bootstrap retry** (3 attempts,
  10s apart) when the startup attempt hits `ReplicaSetNoPrimary` — indexes are
  never permanently skipped.
- **Health check:** Render's `healthCheckPath: /health` (render.yaml) only
  proves the API process is up; the `/health` payload reports API status +
  taxonomy size, not Mongo connectivity. A 503 from `/api/auth/*` or
  `/api/vault` while `/health` is `ok` means the database layer is still
  waking/retrying — check the `[database]` startup logs.

## Key API surface

- `POST /analyse` · `/karman_o_meter` · `/api/karman_o_meter` — resume-vs-JD analysis
- `POST /generate-resume-draft` (+ `/api/` alias) — grounded AI resume draft/refinement
- `POST /api/auth/google` · `GET /api/auth/me` · `POST /api/auth/logout`
- `GET/PUT /api/vault` — Master Profile Vault (PUT auto-extracts hidden `skillBags`; GET adds the read-only `profileSkills` + the per-user **`maxStorageLimit`** — Milestone 3: default **10**, hard system ceiling **20** for future premium tiers; the stored cap is PRESERVED across profile PUTs, never client-influenced. Milestone 1: the 14-key `personalDetails` schema adds the optional `organisationalEmail`; Projects/POR `startDate`/`endDate` are stored in strict ISO `YYYY-MM-DD`; `PUT` enforces the mandatory POR date contract — a blank/malformed date on a content-carrying entry answers **422** with field-path errors)
- `POST /api/vault/resumes` · `PUT / PATCH / DELETE /api/vault/resumes/{resumeId}` — **atomic file-like saved resume units** (create a new `resumeId` unit with a clean 409 on the per-user storage cap / overwrite a unit IN PLACE / rename its title / delete exactly one unit via a surgical MongoDB **`$pull: {"savedResumes": {"id": resumeId}}`** — profile sections and sibling units structurally untouched. Milestone 3: save names are **case-insensitively unique** (`title.trim().toLowerCase()` — duplicates answer 409 with a clear warning on both create and rename; auto-minted timestamp names get a deterministic `· 2` suffix) and EVERY unit response serves the full `label`/`resumeData` alias shape so clients never blank sibling previews; the legacy `artifacts/resume` endpoints stay live)
- **Milestone 3/5 — Saved Jobs + bulk Clear-Storage:** `POST /api/vault/jobs` (**Milestone 5 contract** — `jobId` (provider-native, kept verbatim) / `title` / `company` / `location` / `salary` / `source` / `applyUrl` / `matchScore` / `matchedSkills` / `missingSkills` / `status` / `savedAt` / `appliedAt` + the additive composed JD `text`; dedupe order jobId → applyUrl → text, bump-to-top; the Apply Now flow posts `status: "Applied"` which stamps `appliedAt`; clean 409 on a full bucket) · `PATCH /api/vault/jobs/{jobId}/status` (the 4-stage pipeline 'Saved' → 'Applied' → 'Interviewing' → 'Rejected / Closed' — 400 unknown stage, 404 unknown jobId; the first Applied marking stamps `appliedAt`, later stages preserve it) · `DELETE /api/vault/jobs/{jobId}` (atomic `$pull` on jobId AND the legacy Milestone 3 `id`, siblings untouched) · `DELETE /api/vault/jobs` · `DELETE /api/vault/jds` · `DELETE /api/vault/resumes` — each bulk clear `$set`s EXACTLY ONE bucket to `[]` (the 7 profile sections, the stored `maxStorageLimit` and the other buckets are never touched) and serves the full post-clear state
- **Milestone 5 — atomic Save Both:** `POST /api/sandhaan/save-both` — the job card into savedJobs AND the deterministically composed JD text into savedJDs in ONE request (a single surgical `$set`; both buckets honour the per-user `maxStorageLimit`; dual dedupe). The legacy `POST /api/sandhaan/save-jd` stays live
- `POST /api/vault/projects/ingest` · `POST /api/vault/quickcraft/auto-select` — Milestone 2: BOTH answer **200 OK + `fallbackUsed: true` + `fallbackReason`** (deterministic local synthesis — auto-select ranks Vault entries; ingest extracts verbatim source bullets + dictionary-scan skills, metadata never guessed) when every AI gateway is exhausted, never a dead-end 502. Only `POST /generate-resume-draft` returns a clean **503** "AI gateway temporarily overloaded on this network. Please retry in a few seconds." on total gateway exhaustion (a full CV draft cannot be faithfully synthesized from raw resume text without hallucinating). Every generative endpoint rides the SAME multi-provider cascade (NVIDIA primary → NVIDIA fallback → OpenRouter → Groq → Gemini) with progressive **20s → 35s → 45s** per-attempt timeouts, jittered backoff, and the empty-response guard (502/503/504/429/timeouts/empty bodies skip to the next endpoint immediately)
- `POST /api/vault/artifacts/jd|resume|cover-letter` · `DELETE /api/vault/artifacts/{bucket}/{id}`
- `POST /api/resume/refine-entry` — Milestone 2: total gateway exhaustion degrades to the deterministic local fallback (the entry's OWN description, bullet-normalized only — zero new facts) flagged **`fallbackUsed: true`** (200 OK, never a dead-end 503)
- **Milestone 3A (Sandhaan):** `GET /api/sandhaan/profile-skills` · `GET /api/skills/library` · `POST /api/skills/normalize` · `POST /api/sandhaan/search` · `POST /api/sandhaan/save-jd`

## 🔒 Privacy & Data Handling (backend truth)

- **Stateless analysis:** `/analyse` (and its `/karman_o_meter` aliases) parse the uploaded resume PDF **in memory only** — the raw file is never persisted. Scoring is deterministic and involves no LLM and no external calls.
- **Account-scoped storage:** `/api/auth/*` + `/api/vault/*` store the Master Profile Vault (profile sections, `savedResumes` atomic units, `savedJDs`, `savedCoverLetters`, `savedJobs`) in MongoDB Atlas **under the authenticated user's `google_sub`** — every route answers `401` without a valid session cookie.
- **External AI processing:** `/generate-resume-draft`, `/api/resume/refine-entry`, `/api/vault/projects/ingest` and `/api/vault/quickcraft/auto-select` send resume/JD text to the configured external providers (NVIDIA NIM → OpenRouter → Groq → Gemini). Auditing never does.
- **User deletion controls (frontend `/vault`):** single-item 🗑 deletes (atomic `$pull` per item) + per-bucket bulk Clear-Storage (`DELETE /api/vault/{resumes|jds|jobs}`, `$set` ONE bucket) + profile field edits. Full account/vault deletion is not yet self-serve — documented gap; erase via the controls above or by removing the Atlas documents for the user's `google_sub`.

## 🧲 Sandhaan provider caching & attribution compliance

- **Caching (verified in `pipeline/sandhaan_engine.py`):** an **on-demand lazy TTL cache** (`job_search_cache`) keyed by the normalized `(query, location)` pair, storing `{ jobs, provider, fetchedAt, expiresAt }`. TTL: `SANDHAAN_CACHE_TTL_SECONDS`, default **1800s (30 min)**, clamped **900–3600s**. An upstream Jooble/Adzuna HTTP call fires **only on cache miss or expiry** — filter/pill/sort toggles are served from cache and never burn quota (Jooble's free tier allows ~100 requests/day). There is **no background cron, warm-up or polling**.
- **Provider chain:** Jooble (primary, when `JOOBLE_API_KEY` is set) → Adzuna (when BOTH `ADZUNA_APP_ID`/`ADZUNA_APP_KEY` are set) → the built-in **31 seeded Indian jobs** (`source: "seeded_fallback"`). Any provider failure degrades seamlessly; the seeded data is clearly labeled, never passed off as live.
- **Attribution (frontend, verified):** job cards show a *"via Jooble"* source chip; the feed header shows a *"Live/Cached via Jooble"* or *"Live/Cached via Adzuna"* pill; every card links **directly to the source listing URL** (`applyUrl`). Compliance expectation: keep API results cached (per the TTL contract above) and keep source attribution + direct source links visible whenever live provider data is displayed.

## 📜 Third-Party Attribution & Licenses

- **Code:** MIT License — see [LICENSE](./LICENSE).
- **Skill taxonomy — Tanova (CC BY 4.0):** `pipeline/skillWords/taxonomy.json` (v1.4.11) is derived from the **Tanova skill taxonomy**, used and attributed under **CC BY 4.0** — https://creativecommons.org/licenses/by/4.0/.
- **Jooble / Adzuna:** job data under their respective API terms — attribution shown in the UI (see the caching & attribution section above).

## ⚠️ Limitations

- The canonical skill taxonomy is **tech/data-focused** — non-technical JDs score against a thinner dictionary.
- Karman-o-Meter scores measure **JD alignment only** — not hiring odds, callbacks, or guaranteed ATS passage.
- Free-tier external LLM latency depends on **upstream provider load / network conditions** (progressive 20s → 35s → 45s retries + deterministic local fallbacks mitigate it).
- **No CI workflow is committed** — `pipeline/test.py` (Steps 1–29), `test_api.py` and the frontend gates run **locally** on every change.