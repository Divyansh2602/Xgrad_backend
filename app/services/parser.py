import io
import re
import logging
from typing import Optional
from datetime import datetime, timezone

import pdfplumber
import spacy
from spacy.language import Language
from spacy.matcher import PhraseMatcher

from app.core.config import settings
from app.utils.file_handler import read_file
from app.services.skills_taxonomy import SKILL_ALIASES, CANONICAL_SKILLS

logger = logging.getLogger(__name__)

# PERF [CRITICAL]: spaCy model loaded ONCE at startup, not per request
_nlp: Optional[Language] = None
# PERF: PhraseMatcher + taxonomy embeddings built once and cached
_skill_matcher: Optional[PhraseMatcher] = None
_taxonomy_embeddings = None  # (np.ndarray, list[str]) lazily computed


def load_spacy_model() -> Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(settings.SPACY_MODEL)
        logger.info({"event": "spacy_loaded", "model": settings.SPACY_MODEL})
    return _nlp


def _get_skill_matcher(nlp: Language) -> PhraseMatcher:
    """Build a case-insensitive PhraseMatcher from the taxonomy's surface forms once."""
    global _skill_matcher
    if _skill_matcher is None:
        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        for canonical, surfaces in SKILL_ALIASES.items():
            patterns = [nlp.make_doc(s) for s in surfaces]
            matcher.add(canonical, patterns)  # match label == canonical skill name
        _skill_matcher = matcher
        logger.info({"event": "skill_matcher_built", "skills": len(SKILL_ALIASES)})
    return _skill_matcher


EDUCATION_KEYWORDS = {
    "university", "college", "institute", "school", "bachelor", "master",
    "b.tech", "m.tech", "b.e", "m.e", "mba", "phd", "diploma", "degree",
}

CERT_KEYWORDS = {
    "certified", "certification", "certificate", "aws certified",
    "google certified", "microsoft certified", "pmp", "cpa", "cfa",
}


# ── Text extraction ───────────────────────────────────────────────────────────

def _extract_text_pdfplumber(content: bytes) -> str:
    """EDGE CASE: catches corrupt/truncated PDFs gracefully."""
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            # EDGE CASE: PDF with zero pages
            if not pdf.pages:
                logger.warning({"event": "pdf_no_pages"})
                return ""
            pages = []
            for page in pdf.pages:
                try:
                    text = page.extract_text()
                    if text:
                        pages.append(text)
                except Exception as page_err:
                    # EDGE CASE: single corrupt page — skip, continue with rest
                    logger.warning({"event": "pdf_page_extract_failed", "error": str(page_err)})
                    continue
            return "\n".join(pages).strip()
    except Exception as e:
        logger.warning({"event": "pdfplumber_failed", "error": str(e)})
        return ""


def _extract_text_ocr(content: bytes) -> str:
    """
    EDGE CASE: image-only (scanned) PDFs produce empty text from pdfplumber.
    Fallback: rasterize each page and run Tesseract OCR.
    """
    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image

        doc = fitz.open(stream=content, filetype="pdf")
        # EDGE CASE: fitz opens file but has 0 pages
        if doc.page_count == 0:
            logger.warning({"event": "ocr_empty_pdf"})
            return ""

        texts = []
        for page_num in range(doc.page_count):
            try:
                page = doc[page_num]
                pix = page.get_pixmap(dpi=200)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_text = pytesseract.image_to_string(img)
                if ocr_text.strip():
                    texts.append(ocr_text)
            except Exception as page_err:
                logger.warning({"event": "ocr_page_failed", "page": page_num, "error": str(page_err)})
                continue

        return "\n".join(texts).strip()
    except Exception as e:
        logger.warning({"event": "ocr_failed", "error": str(e)})
        return ""


def _extract_text_docx(content: bytes) -> str:
    """Extract text from a .docx (Office Open XML) document — paragraphs + tables."""
    try:
        from docx import Document

        doc = Document(io.BytesIO(content))
        parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        # EDGE CASE: a lot of resumes lay out contact info / skills inside tables
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" ".join(cells))
        return "\n".join(parts).strip()
    except Exception as e:
        logger.warning({"event": "docx_extract_failed", "error": str(e)})
        return ""


def extract_text(content: bytes) -> str:
    """
    Route by file signature, then extract text.
    DOCX is a ZIP container (PK\\x03\\x04); everything else is treated as PDF
    with an OCR fallback for image-only documents.
    """
    # EDGE CASE: DOCX magic bytes — pdfplumber/OCR cannot read these
    if content[:4] == b"PK\x03\x04":
        logger.info({"event": "extract_docx"})
        return _extract_text_docx(content)

    text = _extract_text_pdfplumber(content)
    if not text:
        logger.info({"event": "fallback_to_ocr"})
        text = _extract_text_ocr(content)
    return text


# ── Field extractors ──────────────────────────────────────────────────────────

def _extract_email(text: str) -> Optional[str]:
    match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text)
    return match.group(0) if match else None


def _extract_phone(text: str) -> Optional[str]:
    match = re.search(r"(\+?\d[\d\s\-().]{8,15}\d)", text)
    return match.group(0).strip() if match else None


def _extract_name(doc) -> Optional[str]:
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    return None


def _get_taxonomy_embeddings(model):
    """Embed and cache the canonical skill vocabulary once (normalized for cosine)."""
    global _taxonomy_embeddings
    if _taxonomy_embeddings is None:
        emb = model.encode(
            CANONICAL_SKILLS, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        _taxonomy_embeddings = (emb, CANONICAL_SKILLS)
        logger.info({"event": "taxonomy_embeddings_built", "count": len(CANONICAL_SKILLS)})
    return _taxonomy_embeddings


def _augment_skills_semantic(doc, already_found: set[str]) -> set[str]:
    """
    Recover skills that exact matching missed (spelling variants, spaced forms, etc.)
    by embedding candidate noun phrases and mapping each to its nearest canonical skill
    above a high threshold. Output is always a canonical taxonomy skill — never free text —
    so it cannot inject non-skills. Fails open (returns nothing) if the model is unavailable.
    """
    if not settings.SEMANTIC_SKILL_EXTRACTION:
        return set()
    try:
        import numpy as np
        from app.services.matcher import load_embedding_model

        # Candidate phrases: noun chunks + standalone nouns/proper-nouns, deduped.
        phrases: set[str] = set()
        for chunk in doc.noun_chunks:
            t = chunk.text.strip().lower()
            if 2 <= len(t) <= 40:
                phrases.add(t)
        for tok in doc:
            if tok.pos_ in ("PROPN", "NOUN") and 2 <= len(tok.text) <= 30:
                phrases.add(tok.text.strip().lower())

        candidates = [p for p in phrases if p and p not in already_found]
        if not candidates:
            return set()

        tax_emb, tax_labels = _get_taxonomy_embeddings(load_embedding_model())
        model = load_embedding_model()
        phrase_emb = model.encode(
            candidates, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        sims = phrase_emb @ tax_emb.T  # normalized vectors → dot product == cosine
        threshold = settings.SKILL_SEMANTIC_THRESHOLD

        recovered: set[str] = set()
        for i in range(len(candidates)):
            j = int(sims[i].argmax())
            if float(sims[i][j]) >= threshold:
                recovered.add(tax_labels[j])
        return recovered
    except Exception as e:
        logger.warning({"event": "semantic_skill_augment_failed", "error": str(e)})
        return set()


def _extract_skills(doc, nlp: Language) -> list[str]:
    """
    Exact taxonomy matching (PhraseMatcher) + optional embedding-based recovery.
    Returns canonical, deduplicated, sorted skill names.
    """
    matcher = _get_skill_matcher(nlp)
    found: set[str] = set()
    for match_id, _start, _end in matcher(doc):
        found.add(nlp.vocab.strings[match_id])  # label == canonical skill

    found |= _augment_skills_semantic(doc, found)
    return sorted(found)


def _extract_education(text: str) -> list[dict]:
    lines = text.split("\n")
    education = []
    for line in lines:
        if any(kw in line.lower() for kw in EDUCATION_KEYWORDS):
            entry = line.strip()
            if entry and len(entry) > 5:
                education.append({"raw": entry[:300]})
    return education[:5]


def _extract_experience(doc, text: str) -> list[dict]:
    lines = text.split("\n")
    date_pattern = re.compile(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|"
        r"march|april|june|july|august|september|october|november|december)"
        r"[\s,]*\d{4}",
        re.IGNORECASE,
    )
    experience = []
    for i, line in enumerate(lines):
        if date_pattern.search(line) or any(
            kw in line.lower()
            for kw in ("engineer", "developer", "analyst", "manager", "intern",
                       "lead", "architect", "consultant", "specialist")
        ):
            entry = " ".join(lines[max(0, i - 1): i + 2]).strip()
            if entry:
                experience.append({"raw": entry[:300]})
    return experience[:10]


def _extract_certifications(text: str) -> list[str]:
    certs = []
    for line in text.split("\n"):
        if any(kw in line.lower() for kw in CERT_KEYWORDS):
            cert = line.strip()
            if cert and len(cert) > 3:
                certs.append(cert[:200])
    return certs[:10]


def _score_resume(parsed: dict) -> float:
    """Heuristic quality score based on profile completeness."""
    score = 0.0
    if parsed.get("name"):       score += 10
    if parsed.get("email"):      score += 10
    if parsed.get("phone"):      score += 5
    score += min(len(parsed.get("skills", [])) * 3, 30)
    score += min(len(parsed.get("education", [])) * 10, 20)
    score += min(len(parsed.get("experience", [])) * 5, 20)
    if parsed.get("certifications"): score += 5
    return min(round(score, 2), 100.0)


# ── Main entry point ──────────────────────────────────────────────────────────

def parse_resume(file_path: str) -> dict:
    """
    Read file from storage, extract text, run NER pipeline,
    return structured profile dict including resume_score.
    """
    logger.info({"event": "parse_start", "file_path": file_path})

    # EDGE CASE: file missing from storage
    try:
        content = read_file(file_path)
    except (FileNotFoundError, Exception) as e:
        logger.error({"event": "parse_file_read_failed", "file_path": file_path, "error": str(e)})
        return _empty_profile(error=f"File read failed: {str(e)}")

    # EDGE CASE: empty file
    if not content:
        logger.warning({"event": "parse_empty_file", "file_path": file_path})
        return _empty_profile(error="File is empty")

    text = extract_text(content)

    # EDGE CASE: image-only PDF with no extractable or OCR-able text
    if not text or not text.strip():
        logger.warning({"event": "parse_no_text", "file_path": file_path})
        return _empty_profile(error="No extractable text found. Document may be image-only or corrupt.")

    nlp = load_spacy_model()
    # PERF: cap input length via config to prevent memory spikes on very large docs
    doc = nlp(text[:settings.SPACY_TEXT_CAP])

    parsed = {
        "name":             _extract_name(doc),
        "email":            _extract_email(text),
        "phone":            _extract_phone(text),
        "skills":           _extract_skills(doc, nlp),
        "education":        _extract_education(text),
        "experience":       _extract_experience(doc, text),
        "certifications":   _extract_certifications(text),
    }

    parsed["resume_score"] = _score_resume(parsed)

    logger.info({
        "event": "parse_complete",
        "file_path": file_path,
        "skills_found": len(parsed["skills"]),
        "resume_score": parsed["resume_score"],
    })

    return parsed


def _empty_profile(error: str = "") -> dict:
    return {
        "name": None, "email": None, "phone": None,
        "skills": [], "education": [], "experience": [],
        "certifications": [], "resume_score": 0.0,
        "error": error,
    }
