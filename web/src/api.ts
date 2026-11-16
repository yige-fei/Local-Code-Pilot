import type { Conversation, ConversationDetail, FunctionId, LocationSource, SelectionKind, Status, TurnResult } from "./types";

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
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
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
  send: (id: string, content: string, fn: FunctionId, model?: string) =>
    request<TurnResult>(`/api/conversations/${id}/messages`, {
      method: "POST",
      body: json({ content, function: fn, ...(fn === "general" && model ? { model } : {}) }),
    }),
};
