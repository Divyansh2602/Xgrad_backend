import logging
from typing import Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.services.skills_taxonomy import normalize_skill

logger = logging.getLogger(__name__)

# PERF [CRITICAL]: model loaded ONCE at startup, not per request
_model: Optional[SentenceTransformer] = None


def load_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info({"event": "embedding_model_loaded", "model": settings.EMBEDDING_MODEL})
    return _model


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_match_score(
    candidate_skills: list[str],
    job_skills: list[str],
    candidate_text: str = "",
    job_description: str = "",
) -> dict:
    """
    Semantic similarity between candidate profile and job requirements.
    Returns: {match_score (0-100), matched_skills, missing_skills}
    """
    model = load_embedding_model()

    # EDGE CASE: both inputs empty
    if not candidate_skills and not candidate_text:
        logger.warning({"event": "match_empty_candidate"})
        return {"match_score": 0.0, "matched_skills": [], "missing_skills": list(job_skills)}

    if not job_skills and not job_description:
        logger.warning({"event": "match_empty_job"})
        return {"match_score": 0.0, "matched_skills": [], "missing_skills": []}

    # ── Skill-level semantic matching ────────────────────────────────────────
    matched: list[str] = []
    missing: list[str] = []
    skill_score = 0.0

    if candidate_skills and job_skills:
        # Canonicalize both sides so HR's "ReactJS" lines up with a parsed "react".
        cand_norm = [normalize_skill(s) for s in candidate_skills]
        job_norm = [normalize_skill(s) for s in job_skills]
        cand_set = set(cand_norm)

        # PERF [HIGH]: encode each unique normalized skill once, in a single batch.
        uniq = list(dict.fromkeys(cand_norm + job_norm))
        emb = model.encode(
            uniq, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
        )
        pos = {s: i for i, s in enumerate(uniq)}

        threshold = settings.SKILL_MATCH_THRESHOLD
        floor = settings.SKILL_PARTIAL_FLOOR
        span = max(threshold - floor, 1e-6)

        # Graded credit removes the hard cliff at the threshold: a job skill earns full
        # credit on an exact/near match, partial credit in the [floor, threshold) band,
        # and nothing below the floor. Score is the mean credit across required skills.
        credits = []
        for j_raw, j in zip(job_skills, job_norm):
            if j in cand_set:
                best = 1.0
            else:
                jv = emb[pos[j]]
                best = max((float(jv @ emb[pos[c]]) for c in cand_norm), default=0.0)

            if best >= threshold:
                matched.append(j_raw)
                credit = 1.0
            elif best >= floor:
                missing.append(j_raw)
                credit = (best - floor) / span
            else:
                missing.append(j_raw)
                credit = 0.0
            credits.append(credit)

        skill_score = (sum(credits) / len(job_skills)) * 100

    # ── Document-level semantic matching ─────────────────────────────────────
    doc_score = 0.0
    if candidate_text and job_description:
        # PERF: single batch encode of 2 documents
        vecs = model.encode([candidate_text[:10_000], job_description[:10_000]],
                            convert_to_numpy=True, show_progress_bar=False)
        doc_score = _cosine_similarity(vecs[0], vecs[1]) * 100

    # ── Weighted blend ────────────────────────────────────────────────────────
    # REFACTOR: weights pulled from config
    sw = settings.SKILL_SCORE_WEIGHT
    dw = settings.DOC_SCORE_WEIGHT

    if candidate_skills and job_skills and candidate_text and job_description:
        final_score = round(skill_score * sw + doc_score * dw, 2)
    elif candidate_skills and job_skills:
        final_score = round(skill_score, 2)
    else:
        final_score = round(doc_score, 2)

    final_score = min(final_score, 100.0)

    logger.info({
        "event": "match_computed",
        "skill_score": round(skill_score, 2),
        "doc_score": round(doc_score, 2),
        "final_score": final_score,
        "matched": len(matched),
        "missing": len(missing),
    })

    return {
        "match_score": final_score,
        "matched_skills": matched,
        "missing_skills": missing,
    }
