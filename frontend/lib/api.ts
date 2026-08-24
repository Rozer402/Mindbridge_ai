/**
 * MindBridge API Client
 * =====================
 * Typed Axios wrapper with JWT auth, automatic token refresh,
 * and namespaced endpoints for auth, chat, mood, and user features.
 */

import axios from "axios";

// ---------------------------------------------------------------------------
// Base URL
// ---------------------------------------------------------------------------

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

// ---------------------------------------------------------------------------
// Token helpers
// ---------------------------------------------------------------------------

const TOKEN_KEY = "mb_access_token";
const REFRESH_KEY = "mb_refresh_token";

/** Store both tokens (called after login / register) */
export function setTokens(access: string, refresh: string): void {
  if (typeof window !== "undefined") {
    localStorage.setItem(TOKEN_KEY, access);
    localStorage.setItem(REFRESH_KEY, refresh);
  }
}

/** Remove both tokens (logout) */
export function clearTokens(): void {
  if (typeof window !== "undefined") {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(REFRESH_KEY);
  }
}

/** Read the current access token (or null if absent) */
export function getAccessToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(TOKEN_KEY);
}

function getRefreshToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(REFRESH_KEY);
}

// ---------------------------------------------------------------------------
// Axios instance
// ---------------------------------------------------------------------------

const api = axios.create({
  baseURL: BASE_URL,
  headers: { "Content-Type": "application/json" },
  timeout: 30_000,
});

// Inject access token on every request
api.interceptors.request.use((config) => {
  const token = getAccessToken();
  if (token && config.headers) {
    config.headers["Authorization"] = `Bearer ${token}`;
  }
  return config;
});

// Auto-refresh on 401
let _refreshing = false;
let _queue: Array<(token: string) => void> = [];

api.interceptors.response.use(
  (res) => res,
  async (err) => {
    const original = err.config;
    if (err.response?.status === 401 && !original._retry) {
      original._retry = true;

      if (_refreshing) {
        // Queue additional 401s while refresh is in-flight
        return new Promise((resolve) => {
          _queue.push((token: string) => {
            original.headers["Authorization"] = `Bearer ${token}`;
            resolve(api(original));
          });
        });
      }

      _refreshing = true;
      try {
        const rt = getRefreshToken();
        if (!rt) throw new Error("No refresh token");
        const { data } = await axios.post(`${BASE_URL}/auth/refresh`, {
          refresh_token: rt,
        });
        const newAccess: string = data.access_token;
        setTokens(newAccess, data.refresh_token ?? rt);
        _queue.forEach((cb) => cb(newAccess));
        _queue = [];
        original.headers["Authorization"] = `Bearer ${newAccess}`;
        return api(original);
      } catch {
        clearTokens();
        if (typeof window !== "undefined") {
          window.location.href = "/login";
        }
        return Promise.reject(err);
      } finally {
        _refreshing = false;
      }
    }
    return Promise.reject(err);
  }
);

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

export const authApi = {
  /** POST /auth/register */
  register: (body: { email: string; password: string; full_name?: string }) =>
    api.post<{ access_token: string; refresh_token: string; user: object }>(
      "/auth/register",
      body
    ),

  /** POST /auth/login */
  login: (body: { email: string; password: string }) =>
    api.post<{ access_token: string; refresh_token: string; user: object }>(
      "/auth/login",
      body
    ),

  /** POST /auth/logout */
  logout: () => api.post("/auth/logout"),
};

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

export const chatApi = {
  /**
   * POST /chat/message
   * Send a message and receive an AI response.
   */
  sendMessage: (message: string, sessionId?: string) =>
    api.post<{
      response: string;
      session_id: string;
      is_crisis: boolean;
      is_relevant: boolean;
      relevance_score: number;
      few_shot_count: number;
      predicted_category: string;
      classifier_confidence: number;
      uncertainty: number;
    }>("/chat/message", { message, session_id: sessionId }),

  /** GET /chat/sessions — list user's conversation sessions */
  getSessions: () =>
    api.get<
      Array<{
        id: string;
        title: string;
        message_count: number;
        crisis_flagged: boolean;
        started_at: string;
      }>
    >("/chat/sessions"),

  /** GET /chat/sessions/:id/messages — load full message history for a session */
  getMessages: (sessionId: string) =>
    api.get<
      Array<{
        role: "user" | "assistant";
        content: string;
        created_at: string;
      }>
    >(`/chat/sessions/${sessionId}/messages`),
};

// ---------------------------------------------------------------------------
// Mood
// ---------------------------------------------------------------------------

export const moodApi = {
  /** POST /mood — log a new mood entry */
  log: (body: { mood_score: number; mood_label?: string; notes?: string }) =>
    api.post("/mood", body),

  /** GET /mood/history?days=N */
  history: (days = 30) =>
    api.get<
      Array<{
        id: string;
        mood_score: number;
        mood_label: string | null;
        notes: string | null;
        logged_at: string;
      }>
    >("/mood/history", { params: { days } }),

  /** GET /mood/stats */
  stats: () =>
    api.get<{
      avg_score: number;
      trend: string;
      total_logs: number;
    }>("/mood/stats"),
};

// ---------------------------------------------------------------------------
// User / Profile
// ---------------------------------------------------------------------------

export const userApi = {
  /** GET /users/me */
  me: () =>
    api.get<{
      id: string;
      email: string;
      full_name: string | null;
      emergency_email: string | null;
    }>("/users/me"),

  /** PATCH /users/me */
  update: (body: { full_name?: string; emergency_email?: string }) =>
    api.patch("/users/me", body),
};

export default api;
