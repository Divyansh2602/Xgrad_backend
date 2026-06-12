"""
Audit edge-case suite.

Covers the seven edge cases mandated by the audit, plus regression tests for the
object-level authorization (IDOR) fixes added during the audit.

Run: pytest tests/test_audit.py -v --asyncio-mode=auto

Design notes:
  * Pure-logic cases (parser, ranker, security) are tested directly — no DB, no
    network, fully deterministic.
  * Route cases override `get_db` / `get_current_user` with in-memory fakes so they
    exercise real handler logic without a live Postgres/Redis.

Severity tags: [CRITICAL] [HIGH] [MEDIUM] [LOW]
"""
import asyncio
import uuid
from types import SimpleNamespace
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fastapi import HTTPException
from httpx import AsyncClient, ASGITransport

from app.main import app
from app.core.database import get_db
from app.core.security import (
    create_access_token,
    decode_access_token,
    get_current_user,
)


# ── Fixtures & fakes ───────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


class FakeDB:
    """Minimal async-session stand-in. `.get` returns a preset object."""

    def __init__(self, obj=None):
        self._obj = obj

    async def get(self, _model, _ident):
        return self._obj


def make_db_override(fake: FakeDB):
    async def _override():
        yield fake
    return _override


def override_user(user_id, role="candidate"):
    return lambda: {"sub": str(user_id), "role": role}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Corrupt PDF upload  [MEDIUM]
# ═══════════════════════════════════════════════════════════════════════════════

def test_corrupt_pdf_parses_to_error_profile():
    """A corrupt/unreadable PDF yields an error profile (score 0), never raises."""
    from app.services.parser import parse_resume

    corrupt = b"\x00\x01CORRUPT-NOT-A-PDF\xff\xfe"
    with patch("app.services.parser.read_file", return_value=corrupt):
        result = parse_resume("/tmp/corrupt.pdf")

    assert result["resume_score"] == 0.0
    assert result["skills"] == []
    assert result.get("error")  # error message populated


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Valid PDF with zero extractable text — image-only scan  [MEDIUM]
# ═══════════════════════════════════════════════════════════════════════════════

def test_image_only_pdf_zero_text_returns_error_profile():
    """Image-only PDF (pdfplumber + OCR both yield nothing) → error profile."""
    from app.services.parser import parse_resume

    with patch("app.services.parser.read_file", return_value=b"%PDF-1.4 scanned-image"), \
         patch("app.services.parser.extract_text", return_value=""):
        result = parse_resume("/tmp/scan.pdf")

    assert result["resume_score"] == 0.0
    assert result.get("error")
    assert ("image-only" in result["error"].lower()
            or "no extractable" in result["error"].lower())


# ═══════════════════════════════════════════════════════════════════════════════
# 3. /match/score before resume parsing is complete (pending)  [HIGH]
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_match_before_parse_complete_returns_400(client):
    owner = uuid.uuid4()
    pending_resume = SimpleNamespace(
        id=uuid.uuid4(), user_id=owner, parse_status="pending",
        parsed_data={}, resume_score=0.0,
    )
    app.dependency_overrides[get_db] = make_db_override(FakeDB(pending_resume))
    app.dependency_overrides[get_current_user] = override_user(owner)
    try:
        res = await client.post("/api/v1/match/score", json={
            "resume_id": str(pending_resume.id), "job_id": str(uuid.uuid4()),
        })
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 400
    assert "progress" in res.json()["detail"].lower()


# ═══════════════════════════════════════════════════════════════════════════════
# 4. /interview/respond with an empty string answer  [HIGH]
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_interview_respond_empty_answer_rejected(client):
    """Empty answer is rejected by Pydantic (min_length=1) → 422."""
    app.dependency_overrides[get_db] = make_db_override(FakeDB())
    app.dependency_overrides[get_current_user] = override_user(uuid.uuid4())
    try:
        res = await client.post("/api/v1/interview/respond", json={
            "interview_id": str(uuid.uuid4()), "answer": "",
        })
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 422


# ═══════════════════════════════════════════════════════════════════════════════
# 5. /ranking/{job_id} when no candidates have completed interviews  [MEDIUM]
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_ranking_no_candidates_returns_empty():
    """Ranking for a job with zero applicants returns an empty list, not an error."""
    from app.services.ranker import get_ranked_candidates

    job = SimpleNamespace(id=uuid.uuid4(), title="Backend Engineer")
    db = MagicMock()
    db.get = AsyncMock(return_value=job)
    empty_result = MagicMock()
    empty_result.all.return_value = []
    db.execute = AsyncMock(return_value=empty_result)

    out = await get_ranked_candidates(db, job.id)

    assert out["total_candidates"] == 0
    assert out["candidates"] == []
    assert out["job_title"] == "Backend Engineer"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. JWT used after expiry  [CRITICAL]
# ═══════════════════════════════════════════════════════════════════════════════

def test_expired_jwt_rejected():
    expired = create_access_token("user-1", "candidate", expires_delta=timedelta(seconds=-5))
    with pytest.raises(HTTPException) as exc:
        decode_access_token(expired)
    assert exc.value.status_code == 401


def test_tampered_jwt_rejected():
    """[HIGH] Modified payload fails signature verification."""
    token = create_access_token("user-1", "candidate")
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    with pytest.raises(HTTPException) as exc:
        decode_access_token(tampered)
    assert exc.value.status_code == 401


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Concurrent upload of the same resume file by the same user  [LOW]
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_concurrent_same_file_upload_creates_distinct_paths():
    """
    Two concurrent uploads of identical content by the same user must not clobber
    each other: the uuid-prefixed storage key guarantees distinct paths, so there
    is no write race / overwrite. (The system intentionally allows duplicates.)
    """
    from app.utils import file_handler

    content = b"%PDF-1.4 identical-bytes"
    with patch.object(file_handler, "_save_locally",
                      new=AsyncMock(side_effect=lambda c, p: p)):
        p1, p2 = await asyncio.gather(
            file_handler.save_file(content, "resume.pdf", "user-123"),
            file_handler.save_file(content, "resume.pdf", "user-123"),
        )

    assert p1 != p2
    assert p1.startswith("user-123/") and p2.startswith("user-123/")
    assert p1.endswith("_resume.pdf") and p2.endswith("_resume.pdf")


# ═══════════════════════════════════════════════════════════════════════════════
# Regression: object-level authorization (IDOR) fixes  [HIGH]
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_match_other_users_resume_forbidden(client):
    """A candidate cannot score a resume they do not own."""
    resume = SimpleNamespace(
        id=uuid.uuid4(), user_id=uuid.uuid4(), parse_status="done",
        parsed_data={}, resume_score=50.0,
    )
    app.dependency_overrides[get_db] = make_db_override(FakeDB(resume))
    app.dependency_overrides[get_current_user] = override_user(uuid.uuid4())  # different user
    try:
        res = await client.post("/api/v1/match/score", json={
            "resume_id": str(resume.id), "job_id": str(uuid.uuid4()),
        })
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 403


@pytest.mark.asyncio
async def test_respond_to_other_users_interview_forbidden(client):
    """A candidate cannot answer another candidate's interview session."""
    interview = SimpleNamespace(id=uuid.uuid4(), user_id=uuid.uuid4(), status="active")
    app.dependency_overrides[get_db] = make_db_override(FakeDB(interview))
    app.dependency_overrides[get_current_user] = override_user(uuid.uuid4())  # different user
    try:
        res = await client.post("/api/v1/interview/respond", json={
            "interview_id": str(interview.id), "answer": "A genuine answer.",
        })
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 403


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic enforcement of LLM output  [MEDIUM]
# ═══════════════════════════════════════════════════════════════════════════════

class TestLLMSchemaEnforcement:

    def test_evaluation_valid_output_normalizes_score(self):
        """Valid LLM JSON: 8/10 normalizes to 80.0 and fields pass through."""
        from app.services import interviewer as iv
        raw = '{"type":"evaluation","score":8,"feedback":"Solid.","next_question":"Next?"}'
        with patch.object(iv, "_get_llm_response", return_value=raw):
            r = iv.evaluate_answer_and_next(
                "Eng", ["python"], {"skills": ["python"]},
                [{"question": "Q1", "answer": "A1"}], "my answer",
            )
        assert r["answer_score"] == 80.0
        assert r["feedback"] == "Solid."
        assert r["next_question"] == "Next?"

    def test_evaluation_out_of_range_score_clamped(self):
        """A score of 99 is clamped to 10/10 → 100.0, not trusted blindly."""
        from app.services import interviewer as iv
        raw = '{"type":"evaluation","score":99,"feedback":"x","next_question":"Q"}'
        with patch.object(iv, "_get_llm_response", return_value=raw):
            r = iv.evaluate_answer_and_next(
                "Eng", ["python"], {}, [{"question": "Q1", "answer": "A1"}], "ans",
            )
        assert r["answer_score"] == 100.0

    def test_evaluation_malformed_output_falls_back(self):
        """Non-JSON / schema-invalid LLM output falls back to a safe 50.0."""
        from app.services import interviewer as iv
        with patch.object(iv, "_get_llm_response", return_value="not json at all"):
            r = iv.evaluate_answer_and_next(
                "Eng", ["python"], {}, [{"question": "Q1", "answer": "A1"}], "ans",
            )
        assert r["answer_score"] == 50.0

    def test_first_question_valid_output(self):
        from app.services import interviewer as iv
        raw = '{"type":"question","question":"Explain REST.","category":"technical"}'
        with patch.object(iv, "_get_llm_response", return_value=raw):
            q = iv.generate_first_question("Eng", ["python"], {})
        assert q["question"] == "Explain REST." and q["category"] == "technical"

    def test_first_question_malformed_falls_back(self):
        from app.services import interviewer as iv
        with patch.object(iv, "_get_llm_response", return_value="garbage"):
            q = iv.generate_first_question("Eng", ["python"], {})
        assert "Tell me about yourself" in q["question"]
        assert q["category"] == "general"


# ═══════════════════════════════════════════════════════════════════════════════
# Skill taxonomy + graded matching  [HIGH — drives ranking accuracy]
# ═══════════════════════════════════════════════════════════════════════════════

class TestSkillTaxonomy:

    def test_alias_normalization(self):
        from app.services.skills_taxonomy import normalize_skill
        assert normalize_skill("ReactJS") == "react"
        assert normalize_skill("Node.js") == "node"
        assert normalize_skill("K8s") == "kubernetes"
        assert normalize_skill("PostgreSQL") == "postgresql"
        assert normalize_skill("Golang") == "go"

    def test_unknown_skill_passes_through_lowercased(self):
        from app.services.skills_taxonomy import normalize_skill
        assert normalize_skill("  COBOL ") == "cobol"

    def test_no_ambiguous_duplicate_surface_forms(self):
        """A surface form must map to exactly one canonical skill."""
        from collections import Counter
        from app.services.skills_taxonomy import SKILL_ALIASES
        surfaces = [s for forms in SKILL_ALIASES.values() for s in forms]
        assert [s for s, n in Counter(surfaces).items() if n > 1] == []


class TestGradedMatching:

    def test_exact_plus_partial_credit(self):
        """One exact match + one partial (cosine 0.6) → graded 75.0, not binary 50."""
        import numpy as np
        from app.services import matcher as M
        model = MagicMock()
        model.encode.return_value = np.array([[1.0, 0.0], [0.6, 0.8]])  # uniq=[python, java]
        with patch.object(M, "load_embedding_model", return_value=model):
            r = M.compute_match_score(["python"], ["python", "java"], "", "")
        assert r["match_score"] == 75.0
        assert r["matched_skills"] == ["python"] and r["missing_skills"] == ["java"]

    def test_alias_normalized_exact_matches(self):
        """'ReactJS'/'Node.js' canonicalize and match 'react'/'node' → 100.0."""
        import numpy as np
        from app.services import matcher as M
        model = MagicMock()
        model.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])  # uniq=[react, node]
        with patch.object(M, "load_embedding_model", return_value=model):
            r = M.compute_match_score(["ReactJS", "Node.js"], ["react", "node"], "", "")
        assert r["match_score"] == 100.0
        assert set(r["matched_skills"]) == {"react", "node"}

    def test_below_floor_earns_no_credit(self):
        """A job skill below the partial floor contributes 0 to the score."""
        import numpy as np
        from app.services import matcher as M
        model = MagicMock()
        model.encode.return_value = np.array([[1.0, 0.0], [0.2, 0.98]])  # java≈0.2 vs python
        with patch.object(M, "load_embedding_model", return_value=model):
            r = M.compute_match_score(["python"], ["python", "java"], "", "")
        assert r["match_score"] == 50.0
