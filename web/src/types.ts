export type FunctionId = "general" | "search" | "investigate" | "debug";
export type Level = "success" | "info" | "warning" | "error" | null;

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Citation {
  citation?: string;
  status?: string;
}

/** Evidence report from tools/chat_service.py (shape varies by function). */
export interface Report {
  status?: string;
  level?: Level;
  summary?: string;
  detail?: string;
  citations?: Citation[] | null;
  traceback?: boolean; // on user messages: the text looks like a traceback
  truncated_report?: boolean;
  // search
  query?: string;
  search_mode?: string | null;
  terms?: string[] | null;
  truncated?: boolean;
  matches?: { path?: string; line?: number; text?: string }[];
  context?: {
    kind?: string; path?: string; start_line?: number; end_line?: number; anchor_line?: number; text?: string;
    name?: string | null; basis?: string; not_shown?: string; // source-first excerpts (identity for Explain)
  }[];
  others?: OtherLocation[]; // source-first "Other candidates", in answer order (source not read)
  // Explain Selected Code
  explain_selected?: boolean; // on the assistant message with the explanation
  explain_request?: { message_id: number; kind: "excerpt" | "location"; n: number }; // on its user message
  selection?: {
    message_id: number; kind: "excerpt" | "location"; n: number; name?: string | null; basis?: string;
    definition?: string | null; path: string; anchor_line: number; start_line: number; end_line: number;
    not_shown?: string; complete?: boolean;
  };
  search_calls?: number;
  reads?: number;
  // investigation
  investigation?: boolean;
  trace_text?: string;
  files?: string[];
  prose_notes?: string[];
  tool_calls?: number;
  model_calls?: number;
  steps?: {
    step: number; action?: string; query?: string; from?: string; origin?: string; status?: string;
    detail?: string; matches?: { path: string; line: number; text: string }[];
    context?: { path: string; start_line: number; end_line: number; text: string } | null;
  }[];
  // debugging
  debug?: boolean;
  facts_text?: string;
  causes?: string;
  fix?: string;
  unresolved?: string[];
  notes?: string[];
  fix_check?: string;
  exception?: { type: string; message: string } | null;
}

/** One "Other candidates" location of a stored Search Codebase answer. */
export interface OtherLocation {
  n: number;
  path: string;
  line: number;
  end_line?: number | null;
  name?: string | null;
  basis?: string;
  test?: boolean;
  mention?: boolean;
  unsupported_terms?: string[];
}

/** The server's answer to "View code" (tools/code_locator.py view_location). */
export interface LocationSource {
  status: "SOURCE_SHOWN" | "SOURCE_CHANGED" | "SOURCE_UNAVAILABLE";
  detail?: string;
  path?: string;
  anchor_line?: number;
  start_line?: number;
  end_line?: number;
  rows?: { line: number; text: string }[];
  not_shown?: string;
}

/** Where a selection lives in its stored answer (server routes /excerpts/{n} and /locations/{n}). */
export type SelectionKind = "excerpts" | "locations";
export type ExplainHandler = (messageId: number, kind: SelectionKind, n: number, label: string) => Promise<void>;

export interface Message {
  id: number;
  role: "user" | "assistant";
  content: string;
  function: FunctionId;
  model: string | null;
  status: string | null;
  level: Level;
  error: boolean;
  elapsed_ms: number | null;
  report: Report | null;
  created_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: Message[];
}

export interface ModelInfo {
  name: string;
  label: string;
  parameter_size?: string | null;
  quantization?: string | null;
  supported: boolean;
  coding: boolean;
}

export interface Status {
  ollama: { ok: boolean; detail: string };
  models: ModelInfo[];
  default_model: string;
  coding_model: string;
  coding_model_label: string;
  limits: Record<FunctionId, number>;
  storage: string;
}

export interface TurnResult {
  user: Message;
  assistant: Message;
  conversation: Conversation;
}
