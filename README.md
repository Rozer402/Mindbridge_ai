<div align="center">

<h1>🧠 MindBridge AI</h1>

<p><strong>An open-source, fully local AI mental health support tool — semantic retrieval, a custom PyTorch classifier, and a layered crisis-safety pipeline, with zero external LLM API dependency.</strong></p>

<p>
  <a href="#-features"><img src="https://img.shields.io/badge/status-stable-brightgreen" alt="Status: Stable"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"/></a>
  <a href="#-tech-stack"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+"/></a>
  <a href="#-tech-stack"><img src="https://img.shields.io/badge/node.js-18%2B-green" alt="Node.js 18+"/></a>
  <a href="#-api-docs"><img src="https://img.shields.io/badge/API-FastAPI-teal" alt="FastAPI"/></a>
  <img src="https://img.shields.io/badge/external%20LLM%20API-none-important" alt="No external LLM API required"/>
</p>

<p>
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-api-docs">API Docs</a> ·
  <a href="#-contributing">Contributing</a>
</p>

</div>

---

## 🌟 Overview

MindBridge AI is a full-stack support tool that offers empathetic, non-judgmental first-line conversation support around common mental-health themes. It combines a **Next.js frontend**, a **FastAPI backend**, and a layered, retrieval-grounded AI pipeline — every response is generated **entirely locally**, with no calls to any external LLM API.

**Key design principles:**

- **Safety first.** A three-layer crisis detection pipeline (keyword regex → embedding similarity → ML classifier, MC-Dropout gated) ensures that genuine crisis messages are never missed, with the keyword layer as an always-authoritative hard safety net.
- **Fully local, fully offline.** Category classification, semantic retrieval, and response generation all run locally — no API keys, no network dependency, no per-message cost, and deterministic, reproducible behavior.
- **Memory-driven conversations.** Redis-backed conversation memory persists across sessions, with PostgreSQL as a durable fallback.
- **Graceful degradation.** Redis unavailable? PostgreSQL takes over. Classifier weights missing? The pipeline falls back to pure cosine-similarity retrieval. The system never crashes silently.

> **This is a support tool, not a substitute for professional mental healthcare.** MindBridge AI does not diagnose, treat, or replace therapy — it offers first-line conversational support and always points users toward qualified professional help when needed.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 AI Chat | Fully local, deterministic response engine — retrieval-grounded, zero external API calls |
| 🧩 ML Classifier | Custom 2-layer PyTorch network (~28K params) over frozen embeddings, 10 mental-health categories |
| 🚨 Crisis Detection | 3-layer pipeline: keyword regex → cosine embedding → MC Dropout classifier |
| 🧠 Memory Engine | Redis-backed rolling window (20 messages / 24 hours TTL), PostgreSQL fallback |
| 📊 Mood Tracking | Log daily mood scores (1–10), view trends and statistics |
| 🔐 Auth | JWT access + refresh tokens, bcrypt password hashing |
| ⚡ Real-time | WebSocket chat support alongside REST API |
| 📖 Semantic Retrieval | `all-MiniLM-L6-v2` embeddings with category-aware few-shot retrieval, used for grounding local responses |
| 🛡️ Input Safety | Sanitisation, 1000-char message cap, relevance gating |

---

## 🏛️ Architecture

```
User Request
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                    Next.js Frontend                         │
│  Login → Chat → Mood Dashboard → Session History           │
└──────────────────────┬──────────────────────────────────────┘
                       │ REST / WebSocket
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Backend                          │
│                                                             │
│  ┌──────────┐  ┌────────────┐  ┌──────────┐  ┌─────────┐  │
│  │ /auth    │  │ /chat      │  │ /mood    │  │  /ws    │  │
│  └──────────┘  └─────┬──────┘  └──────────┘  └─────────┘  │
│                      │                                      │
│              ┌───────▼────────────────────────────────┐    │
│              │      AI Pipeline (ai_service.py)       │    │
│              │                                        │    │
│              │  1. Sanitise message (1000 char cap)   │    │
│              │  2. Embed  (all-MiniLM-L6-v2, 384-dim) │    │
│              │  3. Relevance gate  (cosine ≥ 0.25)    │    │
│              │  4. Crisis detection (3 layers)        │    │
│              │     ├── Keyword regex (100% recall)    │    │
│              │     ├── Embedding sim (cosine ≥ 0.70)  │    │
│              │     └── ML Classifier (MC Dropout,     │    │
│              │                 conf-gated, words ≥ 4) │    │
│              │  5. Few-shot retrieval (category-aware) │    │
│              │  6. Load Redis memory (last 6 turns)   │    │
│              │  7. Local Response Engine (fully        │    │
│              │     offline, deterministic generation)  │    │
│              │  8. Persist to Redis + PostgreSQL       │    │
│              └────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
          │                     │
          ▼                     ▼
    ┌──────────┐         ┌────────────┐
    │PostgreSQL│         │   Redis    │
    │(sessions,│         │ (memory,   │
    │ messages,│         │ TTL 24h)   │
    │ mood)    │         └────────────┘
    └──────────┘
```

**No external LLM API sits in this pipeline.** Response generation (step 7) is handled entirely by `response_engine.py`, running on-box.

---

## 🤖 AI Pipeline

### 1. Embedding Layer
`all-MiniLM-L6-v2` (384-dim) from Sentence Transformers is used for all semantic operations:
- **Relevance gating**: cosine similarity ≥ 0.25 to mental health corpus
- **Crisis embedding**: cosine similarity ≥ 0.70 to crisis-labeled examples
- **Few-shot retrieval**: top-K most semantically similar examples, used to ground local response generation

### 2. Crisis Detection Pipeline
Three independent checks run on every message. **Any one trigger activates the crisis protocol**, and crisis messages bypass response generation entirely, returning a fixed safety response with helpline numbers.

| Layer | Method | Notes |
|---|---|---|
| **Keyword** | Compiled regex with word boundaries | 100% recall on known phrases; always authoritative regardless of message length; word-boundary matching avoids substring false positives ("haircut myself" ≠ "cut myself") |
| **Embedding** | Cosine similarity to crisis corpus vectors | Catches novel phrasings not in the keyword list |
| **Classifier** | MC Dropout confidence + uncertainty gating | Only counts as an *additional* signal, never a replacement for the keyword layer; short messages (< 4 words) are never trusted, since confidence can look deceptively high on inputs like "yes" |

### 3. Trained Classifier
A lightweight 2-layer feed-forward network trained on frozen MiniLM embeddings:
- **Architecture**: `Linear(384→64) → ReLU → Dropout(0.5) → Linear(64→10)` (~28K parameters)
- **Categories**: anxiety, depression, stress, sleep, loneliness, self_esteem, grief, anger, relationships, crisis
- **Inference**: Monte Carlo Dropout (20 forward passes) for confidence + uncertainty estimation
- **Fallback**: If no trained weights exist, the pipeline falls back to pure cosine-similarity retrieval — the app never crashes for lack of a trained model

### 4. Local Response Engine
`response_engine.py` composes each non-crisis reply from four parts — **acknowledgement → theme reflection (grounded in the top retrieved corpus example) → practical guidance → follow-up question** — using category-aware templates rotated deterministically from the message text. It runs 100% offline: no external API calls, no network requirement, no per-message latency variance from a third-party service.

### 5. Memory Engine
Redis-backed rolling conversation window:
- Stores last 20 messages per session (10 turns) with an atomic RPUSH+LTRIM pipeline
- Loads the last 12 messages (6 turns) alongside each response, returned to the client as conversation context; the response *text* itself is generated from the current message, classifier output, and retrieved examples (see [Local Response Engine](#4-local-response-engine))
- 24-hour TTL, reset on every write — idle sessions auto-expire
- Falls back to PostgreSQL when Redis is unavailable — chat never breaks

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 14, TypeScript, Tailwind CSS, Zustand, Recharts |
| **Backend** | FastAPI, Python 3.11+, SQLAlchemy (async), Alembic |
| **Database** | PostgreSQL 16 |
| **Cache / Memory** | Redis 7 (AOF persistence) |
| **AI / ML** | Sentence Transformers, PyTorch — fully local response generation, no external LLM API |
| **Auth** | JWT (access + refresh), bcrypt |
| **Embeddings** | `all-MiniLM-L6-v2` (384-dim) via `sentence-transformers` |
| **Deployment** | Docker Compose |

---

## 🚀 Quick Start

### Prerequisites

- **Docker Desktop** (for PostgreSQL + Redis)
- **Python 3.11+**
- **Node.js 18+**
- No external API key is required — the AI pipeline runs entirely locally.

### 1. Start Infrastructure

```bash
git clone https://github.com/Rozer402/Mindbridge_ai.git
cd Mindbridge_ai
docker compose up -d
```

### 2. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux/macOS
venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env → set JWT_SECRET_KEY (a strong random value in production)

# Run database migrations
alembic upgrade head

# Start the API server
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Open **http://localhost:3000** — register an account and start chatting.

API docs are at **http://localhost:8000/docs**.

---

## ⚙️ Environment Variables

See [`backend/.env.example`](backend/.env.example) for the full reference.

| Variable | Required | Default | Description |
|---|---|---|---|
| `DATABASE_URL` | ✅ | *(docker value)* | PostgreSQL async connection string |
| `JWT_SECRET_KEY` | ✅ | — | Random 32+ character secret. In production, the app refuses to start if this is left at its local-dev default. |
| `REDIS_URL` | ✅ | `redis://localhost:6380` | Redis for conversation memory |
| `CORPUS_PATH` | ✅ | `./corpus/mental_health_corpus.json` | Mental health corpus for embeddings |
| `CORS_ORIGINS` | ✅ | `http://localhost:3000` | Comma-separated allowed origins |
| `MEMORY_TTL_SECONDS` | ❌ | `86400` (24h) | Redis session TTL |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | ❌ | `30` | JWT access token lifetime |

Generate a secure JWT secret:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## 🧪 Testing

### Unit Tests (no server required)
```bash
cd backend
python -m pytest tests/test_ai_pipeline.py -v
```

### Integration Tests (server + Docker required)
```bash
# Ensure server is running, then:
cd backend
python tests/e2e_test.py
```

The e2e suite covers: health check, multi-turn memory, crisis false-positive guard, genuine crisis detection, and enriched response fields.

---

## 📡 API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/v1/auth/register` | — | Register new user |
| `POST` | `/api/v1/auth/login` | — | Login, get tokens |
| `POST` | `/api/v1/auth/refresh` | — | Refresh access token |
| `GET` | `/api/v1/users/me` | ✅ | Get current user profile |
| `POST` | `/api/v1/chat/message` | ✅ | Send message, get AI response |
| `GET` | `/api/v1/chat/sessions` | ✅ | List chat sessions |
| `GET` | `/api/v1/chat/sessions/{id}/messages` | ✅ | Get messages in a session |
| `DELETE` | `/api/v1/chat/sessions/{id}` | ✅ | Delete session + clear Redis memory |
| `POST` | `/api/v1/mood/log` | ✅ | Log a mood entry |
| `GET` | `/api/v1/mood/history` | ✅ | Get mood history (up to 365 days) |
| `GET` | `/api/v1/mood/stats` | ✅ | Get mood statistics and trend |
| `GET` | `/health` | — | System health check |
| `WS` | `/ws/chat` | ✅ | WebSocket chat endpoint |

Full interactive docs: **http://localhost:8000/docs**

---

## 📁 Project Structure

```
Mindbridge_ai/
├── backend/
│   ├── app/
│   │   ├── api/v1/          # REST endpoints (auth, chat, mood, users)
│   │   ├── models/          # SQLAlchemy ORM models + classifier weights
│   │   ├── schemas/         # Pydantic request/response schemas
│   │   ├── services/        # AI pipeline, memory, auth, embeddings, local response engine
│   │   ├── ws/               # WebSocket handler
│   │   ├── config.py        # Pydantic settings (reads .env)
│   │   ├── database.py      # Async SQLAlchemy engine + session factory
│   │   ├── dependencies.py  # FastAPI dependency injection (JWT auth)
│   │   └── main.py          # App entry point, lifespan, CORS
│   ├── corpus/               # Mental health training corpus (JSON)
│   ├── datasets/             # Classifier training/eval datasets
│   ├── migrations/           # Alembic migrations
│   ├── scripts/               # Training, evaluation, and dataset-tooling scripts
│   ├── tests/                # Unit + e2e test suites
│   ├── alembic.ini
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── app/                 # Next.js 14 App Router pages
│   ├── components/          # React components (chat, dashboard, UI)
│   ├── lib/                 # API client, utilities
│   ├── store/                # Zustand global state
│   └── types/                # TypeScript type definitions
├── docs/                     # Additional documentation
├── evaluation/                # Pipeline evaluation scripts
├── docker-compose.yml         # PostgreSQL 16 + Redis 7
├── ARCHITECTURE.md            # Detailed system design + rationale
├── DEMO_GUIDE.md               # Step-by-step demo walkthrough
├── LICENSE
├── CONTRIBUTING.md
├── SECURITY.md
└── README.md
```

---

## 🗺️ Roadmap

See [ROADMAP.md](ROADMAP.md) for the full feature roadmap.

---

## 🔒 Safety & Ethics

MindBridge AI takes safety seriously:

- **Crisis detection** uses a layered approach with 100% recall on known crisis phrases
- **No diagnosis** — the system is a mental health conversation support and category-classification tool; it never claims to diagnose, treat, or replace professional care
- **Escalation** — all crisis responses include India-specific and international helplines
- **Data privacy** — conversations are stored server-side; Redis sessions auto-expire in 24 hours

Please read [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Sentence Transformers](https://www.sbert.net/) — `all-MiniLM-L6-v2` embeddings
- [FastAPI](https://fastapi.tiangolo.com/) — async Python web framework
- [PyTorch](https://pytorch.org/) — classifier training and inference
- [IEEE ICDSBS 2025](https://icdsbs.org/) — research methodology and evaluation framework

---

<div align="center">
  <sub>Built with ❤️ for better mental health support. Remember: you are not alone. 💙</sub>
</div>
