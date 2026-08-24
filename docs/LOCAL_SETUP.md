# Local setup — environment variables

## Do you need `.env`?

| File | Required? | Notes |
|------|-----------|--------|
| `backend/.env` | **Yes** (file exists) | DB + JWT must match your Postgres. `GEMINI_API_KEY` is legacy/unused — leave it blank. |
| `frontend/.env.local` | **Yes** (already set) | Points to `http://localhost:8000` — no API keys on frontend. |

## Where to get each value

### `DATABASE_URL` (required)

**Default (no change if using Docker):**

```env
DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5435/mindbridge
```

- **Source:** `docker-compose.yml` (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`)
- **Start DB:** Open **Docker Desktop**, then run `docker compose up -d` from project root
- **Port 5435:** Used because Windows may already run PostgreSQL on 5432/5433

If you use local Postgres without Docker, set user/password/db to match your install.

---

### `JWT_SECRET_KEY` (required)

- **Local dev:** Already set in `.env` — you can keep it as-is.
- **Production:** Generate a long random string:
  ```bash
  python -c "import secrets; print(secrets.token_urlsafe(32))"
  ```

---

### `GEMINI_API_KEY` (legacy, unused)

The local response engine (`response_engine.py`) is the sole, primary response generator in production — there is no external LLM call in the pipeline. `GEMINI_API_KEY` is left over from an earlier architecture and is safe to leave blank in `.env`.

---

### Frontend (`frontend/.env.local`)

Already configured — no secrets:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_WS_URL=ws://localhost:8000
```

---

## Run order

```powershell
# 1. Start Docker Desktop, then:
cd c:\mindbridge
docker compose up -d

# 2. Backend
cd backend
.\venv\Scripts\activate
alembic upgrade head
uvicorn app.main:app --reload --port 8000

# 3. Frontend (new terminal)
cd frontend
npm run dev
```

Open http://localhost:3000
