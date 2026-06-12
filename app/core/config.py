from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from typing import Literal


class Settings(BaseSettings):
    # Application
    APP_ENV: Literal["development", "production"] = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # Security
    SECRET_KEY: str = Field(..., min_length=32)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15      # short-lived; refresh token extends the session
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7         # opaque refresh token TTL (stored in Redis)

    # Database
    DATABASE_URL: str

    # Redis / Celery
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    # File Storage
    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    LOCAL_UPLOAD_DIR: str = "./uploads"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_S3_BUCKET: str = ""
    AWS_REGION: str = "us-east-1"

    # AI / LLM
    LLM_PROVIDER: Literal["anthropic", "openai"] = "openai"
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o"

    # NLP Models
    SPACY_MODEL: str = "en_core_web_sm"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    SPACY_TEXT_CAP: int = 100_000          # max chars fed to spaCy to avoid OOM

    # Scoring Weights
    WEIGHT_RESUME: float = 0.30
    WEIGHT_MATCH: float = 0.30
    WEIGHT_INTERVIEW: float = 0.40

    # Interview settings
    MAX_INTERVIEW_QUESTIONS: int = 5       # was hardcoded in interviewer.py
    LLM_MAX_TOKENS: int = 1024             # was hardcoded in _call_anthropic/_call_openai
    ANSWER_MAX_LENGTH: int = 2000          # max candidate answer chars before truncation

    # Semantic matching thresholds
    SKILL_MATCH_THRESHOLD: float = 0.75   # cosine sim at/above which a job skill counts as fully matched
    SKILL_PARTIAL_FLOOR: float = 0.45      # below this a job skill earns no credit; between → graded partial credit
    SKILL_SCORE_WEIGHT: float = 0.70       # blend weight: skill similarity vs doc similarity
    DOC_SCORE_WEIGHT: float = 0.30

    # Skill extraction (resume parsing)
    SEMANTIC_SKILL_EXTRACTION: bool = True  # augment exact taxonomy matches with embedding-based recovery
    SKILL_SEMANTIC_THRESHOLD: float = 0.62  # cosine sim for a resume phrase to be accepted as a taxonomy skill

    # Rate Limiting
    UPLOAD_RATE_LIMIT: str = "5/minute"
    LOGIN_RATE_LIMIT: str = "10/minute"
    RATE_LIMIT_ENABLED: bool = True            # set False in unit tests
    RATE_LIMIT_STORAGE_URI: str = ""           # empty → shared Redis store (see property below)

    # File Validation
    MAX_UPLOAD_SIZE_MB: int = 5
    ALLOWED_MIME_TYPES: str = "application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    @property
    def allowed_mime_types_list(self) -> list[str]:
        return [m.strip() for m in self.ALLOWED_MIME_TYPES.split(",")]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def rate_limit_storage(self) -> str:
        # PERF/SECURITY: shared Redis store so limits hold across workers & replicas;
        # in-memory ("memory://") only protects a single process.
        return self.RATE_LIMIT_STORAGE_URI or self.REDIS_URL

    model_config = {"env_file": ".env", "case_sensitive": True}


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
