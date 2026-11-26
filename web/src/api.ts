import type { AgentRunView, AgentStatus, Conversation, ConversationDetail, FunctionId, LocationSource, SelectionKind, Status,
  TurnResult } from "./types";

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: init?.body ? { "Content-Type": "application/json", ...(init.headers as Record<string, string>) } : undefined,
    });
  } catch {
    throw new ApiError("Cannot reach the LocalCodePilot server. Is it still running?", 0);
  }
  if (response.status === 204) return undefined as T;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError((data && typeof data.error === "string" && data.error) || `Request failed (${response.status}).`, response.status);
  }
  return data as T;
}

const json = (body: unknown) => JSON.stringify(body);
// AI Agent writes carry this header: it forces a CORS preflight, which any other origin fails.
const AGENT = { "X-LCP-Agent": "1" };

export const api = {
  status: (refresh = false) => request<Status>(`/api/status${refresh ? "?refresh=1" : ""}`),
  conversations: () => request<Conversation[]>("/api/conversations"),
  create: () => request<Conversation>("/api/conversations", { method: "POST", body: json({}) }),
  get: (id: string) => request<ConversationDetail>(`/api/conversations/${id}`),
  rename: (id: string, title: string) =>
    request<Conversation>(`/api/conversations/${id}`, { method: "PATCH", body: json({ title }) }),
  remove: (id: string) => request<void>(`/api/conversations/${id}`, { method: "DELETE" }),
  // Only ids are sent: the server reads the location stored with that answer, never a browser path.
  location: (id: string, messageId: number, n: number) =>
    request<LocationSource>(`/api/conversations/${id}/messages/${messageId}/locations/${n}`),
  // Explain Selected Code: ids only; the server re-reads and re-checks the stored selection.
  explain: (id: string, messageId: number, kind: SelectionKind, n: number) =>
    request<TurnResult>(`/api/conversations/${id}/messages/${messageId}/${kind}/${n}/explain`, {
      method: "POST", body: json({}),
    }),
  // AI Agent (server/agent_bridge.py). The one-time token is only ever sent back with a decision.
  agentStatus: (probe = true, refresh = false) =>
    request<AgentStatus>(`/api/agent/status?probe=${probe ? 1 : 0}${refresh ? "&refresh=1" : ""}`),
  agentStart: (conversationId: string, content: string) =>
    request<{ run: AgentRunView; token: string }>("/api/agent/runs", {
      method: "POST", headers: AGENT, body: json({ conversation_id: conversationId, content }),
    }),
  agentRun: (runId: string) => request<AgentRunView>(`/api/agent/runs/${runId}`),
  agentDecide: (runId: string, body: { decision: "approve" | "deny"; token: string; digest: string; approval_code: string }) =>
    request<AgentRunView>(`/api/agent/runs/${runId}/decision`, { method: "POST", headers: AGENT, body: json(body) }),
  agentCancel: (runId: string) =>
    request<AgentRunView>(`/api/agent/runs/${runId}/cancel`, { method: "POST", headers: AGENT, body: json({}) }),
  send: (id: string, content: string, fn: FunctionId, model?: string) =>
    request<TurnResult>(`/api/conversations/${id}/messages`, {
      method: "POST",
      body: json({ content, function: fn, ...(fn === "general" && model ? { model } : {}) }),
    }),
};
