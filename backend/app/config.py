from pydantic_settings import BaseSettings
from typing import List

# Well-known fallback secret — fine for local dev / CI, but must never be the
# effective secret when APP_ENV=production. See Settings.__init__ below.
_DEV_JWT_SECRET = "mindbridge-local-dev-secret-change-in-production"


class Settings(BaseSettings):
    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/mindbridge"

    # ── JWT Auth ──────────────────────────────────────────────────────────────
    # In production set a strong random value in .env.
    # The fallback here is ONLY for local development / CI where .env may be absent.
    JWT_SECRET_KEY: str = _DEV_JWT_SECRET
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30

    # ── Redis (conversation memory) ───────────────────────────────────────────
    # docker-compose adds Redis on port 6379 by default.
    # Override in .env if your Redis lives elsewhere.
    REDIS_URL: str = "redis://localhost:6380"
    MEMORY_TTL_SECONDS: int = 86_400          # 24 h — auto-expire idle sessions

    # ── App ───────────────────────────────────────────────────────────────────
    CORS_ORIGINS: str = "http://localhost:3000"
    CORPUS_PATH: str = "./corpus/mental_health_corpus.json"
    APP_ENV: str = "development"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Fail loudly instead of silently signing production tokens with a
        # publicly known secret. Local dev / CI (APP_ENV != "production")
        # are unaffected.
        if self.APP_ENV == "production" and self.JWT_SECRET_KEY == _DEV_JWT_SECRET:
            raise RuntimeError(
                "JWT_SECRET_KEY is unset and APP_ENV=production — refusing to "
                "start with the publicly known default secret. Set a strong "
                "random JWT_SECRET_KEY in your production environment "
                "(python -c \"import secrets; print(secrets.token_urlsafe(32))\")."
            )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
