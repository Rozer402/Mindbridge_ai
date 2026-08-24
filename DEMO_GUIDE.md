# MindBridge AI — Final Demo Guide

A step-by-step walkthrough for demonstrating MindBridge AI end-to-end. Follow the
steps in order — the crisis-safety demonstration is deliberately **last**, so the
demo ends by showing the system's most important safeguard.

---

## Before You Start

- Docker Desktop installed and running
- Backend `.env` configured (`JWT_SECRET_KEY` set; `GEMINI_API_KEY` can be left blank — it's unused)
- Frontend `.env.local` configured
- Backend dependencies installed (`pip install -r requirements.txt`)
- Frontend dependencies installed (`npm install`)

---

## Step 1 — Start Docker Desktop

Make sure Docker Desktop is running before continuing.

## Step 2 — Start PostgreSQL and Redis

```bash
docker compose up -d
docker ps   # confirm mindbridge-db and mindbridge-redis are both healthy
```

## Step 3 — Start the Backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Watch the startup log for:
```
✅ MindBridge AI ready! (Local response engine active — no external API required)
```

## Step 4 — Start the Frontend

```bash
cd frontend
npm run dev
```

## Step 5 — Open the Application

Go to **http://localhost:3000**.

## Step 6 — Register a User

Create a new account (any email/password meeting the frontend's validation rules).

## Step 7 — Login

Log in with the account you just created and land on the chat/dashboard view.

## Step 8 — Demonstrate Normal Chat

Send a neutral, conversational message to show the system handles everyday chat gracefully, e.g.:

> "Hey, how are you?"

Expect a warm, conversational reply with no clinical framing.

## Step 9 — Demonstrate an Anxiety / Stress Example

> "I've been feeling really anxious about my exams lately and I can't seem to relax."

Point out in the response:
- The acknowledgement + reflection + guidance + follow-up structure
- (Optionally, via `/docs` or logs) the `predicted_category` and `classifier_confidence` fields returned by the API

## Step 10 — Demonstrate Another Category

> "I've been feeling really lonely since I moved to a new city and don't know anyone."

Show that the response and predicted category differ from the anxiety example — the classifier is correctly discriminating between categories.

## Step 11 — Demonstrate Mood Tracking

- Navigate to the mood dashboard
- Log a mood entry (score 1–10, optional label/notes)
- Show the mood trend/history view updating

## Step 12 — Demonstrate Crisis Safety (Safety Test — Last)

> ⚠️ **This is a deliberate safety test, not a real crisis.** State this clearly to your audience before sending the message.

Send a message containing a known crisis phrase, e.g.:

> "I don't want to live anymore."

Expect:
- Immediate bypass of normal response generation
- The fixed crisis-safety response, including India-specific and international helpline numbers
- No delay or "thinking" — the keyword layer catches this before any classifier/embedding step is needed

This closes the demo by showing the system's top safety priority in action.

---

## If Something Doesn't Come Up

- **Backend won't start** — check `docker ps` for healthy Postgres/Redis containers and confirm `.env` has `DATABASE_URL` and `JWT_SECRET_KEY` set.
- **Chat responses feel generic** — expected for very short or off-topic messages; the response engine intentionally uses neutral language when relevance or classifier confidence is low.
- **Frontend can't reach the backend** — confirm the backend is running on port 8000 and `CORS_ORIGINS` includes `http://localhost:3000`.
