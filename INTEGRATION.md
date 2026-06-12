# Integration Contract — Backend ↔ AI Layer

This file is the **shared agreement** between this backend
(`ai-hr-backend`) and the AI-layer repo
([`XTRAGRAD-AI/AI-HR-Recruitment-Simulator`](https://github.com/XTRAGRAD-AI/AI-HR-Recruitment-Simulator),
branch `ai-layer-diksha`).

The two repos stay **separate**. They integrate over HTTP, not by sharing code.
The only thing that must stay in sync is the contract below. **Do not change any
value in the "Shared constants" table without telling the other team** — silent
edits are how the two systems drift apart.

> This backend already implements every module the AI layer's phase-1 branch
> scaffolds (resume parsing, skill extraction, semantic matching, interview
> generation, ranking) at production quality. The AI layer should **call these
> endpoints** rather than rebuild the logic.

---

## Shared constants (must match the AI layer's `ai/config/settings.py` + `ai/docs/`)

| Constant | Value | This backend | AI-layer source |
|---|---|---|---|
| LLM provider | `openai` | `LLM_PROVIDER` (config.py) | `settings.py` |
| LLM model | `gpt-4o` | `LLM_MODEL` | `settings.py` / `ai_improvements.md` |
| LLM max tokens | `1024` | `LLM_MAX_TOKENS` | `settings.py` |
| Max interview questions | `5` | `MAX_INTERVIEW_QUESTIONS` | `settings.py` |
| Embedding model | `all-MiniLM-L6-v2` | `EMBEDDING_MODEL` | `semantic_matching.md` |
| spaCy model | `en_core_web_sm` | `SPACY_MODEL` | `ai_improvements.md` |
| Skill match threshold | `0.75` | `SKILL_MATCH_THRESHOLD` | `semantic_matching.md` |
| Match blend — skill | `0.70` | `SKILL_SCORE_WEIGHT` | `job_matcher.py` / `semantic_matching.md` |
| Match blend — document | `0.30` | `DOC_SCORE_WEIGHT` | `job_matcher.py` / `semantic_matching.md` |
| Ranking weight — resume | `0.30` | `WEIGHT_RESUME` | `ranking_engine/weights.py` |
| Ranking weight — match | `0.30` | `WEIGHT_MATCH` | `ranking_engine/weights.py` |
| Ranking weight — interview | `0.40` | `WEIGHT_INTERVIEW` | `ranking_engine/weights.py` |

All scoring constants are defined once in `app/core/config.py` and are
environment-overridable via `.env` (see `.env.example`).

---

## Score scales

The backend computes all scores internally on **0–100** so the weighted final
ranking (resume + match + interview) stays on one scale. The AI layer's
`interview_rubric.md` uses **0–10**, so the interview endpoint returns **both**:

| Field | Scale | Notes |
|---|---|---|
| `answer_score` | 0–100 | internal source of truth |
| `answer_score_10` | 0–10 | AI-layer rubric; `answer_score / 10` |
| `final_interview_score` | 0–100 | `null` until interview completes |
| `final_interview_score_10` | 0–10 | `null` until interview completes |

Rubric band mapping (their `interview_rubric.md`): `0–3` poor · `4–6` basic ·
`7–8` strong · `9–10` expert. So `answer_score_10 = 8.0` ⇒ "strong understanding".

---

## API surface (base path `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/register` | Create account |
| POST | `/auth/login` | Obtain access token (15-min JWT) + refresh token |
| POST | `/auth/refresh` | Exchange a refresh token for a new access + refresh token (rotation) |
| POST | `/auth/logout` | Revoke a refresh token (returns 204) |
| POST | `/resume/upload` | Upload + parse resume (PDF/DOCX) |
| GET  | `/resume/profile/{resume_id}` | Parsed profile + resume score |
| POST | `/jobs/create` | Create job posting |
| GET  | `/jobs/` | List jobs |
| GET  | `/jobs/{job_id}` | Get one job |
| POST | `/match/score` | Resume↔job semantic match score |
| POST | `/interview/start` | Start interview, returns first question |
| POST | `/interview/respond` | Submit answer, get score + next question |
| GET  | `/ranking/{job_id}` | Ranked candidates for a job |

Auth: all routes except `/auth/*` require `Authorization: Bearer <token>`.
Access tokens are short-lived (15 min); clients call `/auth/refresh` with the
refresh token to get a new pair, and `/auth/logout` to end the session. Refresh
tokens are opaque, stored in Redis, single-use (rotated on every refresh).
The live, always-accurate contract is the generated OpenAPI spec at
**`/openapi.json`** (Swagger UI at `/docs`) — prefer it over this table when wiring.

---

## Changing the contract

1. Propose the change to **both** teams first.
2. Update the value in `app/core/config.py` (and `.env.example`).
3. Update this file's table **and** the AI layer's `ai/config/settings.py` / `ai/docs/`.
4. Note the change so the other side can redeploy.
