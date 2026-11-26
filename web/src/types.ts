export type FunctionId = "general" | "search" | "investigate" | "debug" | "agent";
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
  // AI Agent
  agent_request?: boolean; // on the user message of an AI Agent request
  run_id?: string;
  agent_run?: AgentTrace; // on the assistant message: the stored trace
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

// ---------------------------------------------------------------- AI Agent (server/agent_bridge.py)

/** The approval card exactly as the supervisor checked and showed it. */
export interface AgentCard {
  type: "tool_approval_request";
  tool: "inspect_python" | "inspect_csv" | "wiki_search";
  arguments: { path?: string; query?: string };
  workspace: string;
  user_reference: string;
  request: string;
  proposal_id: string;
  thread_id: string;
  digest: string;
  approval_code: string;
  search_spec?: {
    provider?: string; hostname?: string; endpoint?: string; method?: string; params?: Record<string, unknown>;
    user_agent?: string; max_results?: number; timeout_s?: number; retries?: number; redirects?: string;
    transmitted?: string;
  };
}

export type AgentState =
  "starting" | "running" | "awaiting_approval" | "executing" | "stopping" | "done" | "cancelled" | "failed";

export interface AgentRunView {
  run_id: string;
  conversation_id: string;
  state: AgentState;
  state_text: string;
  request: string;
  card: AgentCard | null;
  approval_expires_in_s: number | null;
  decision: "approve" | "deny" | null;
  decided_via: string | null;
  elapsed_s: number;
  message_id: number | null;
  finished: boolean;
}

export interface SearchRow { title: string; url: string; snippet: string }

export type AgentKind =
  "direct" | "clarification" | "mcp" | "wikipedia" | "denied" | "resource_stop" | "failed" | "cancelled";

/** Stored with the answer: supervisor-verified and agent-reported parts are kept apart. */
export interface AgentTrace {
  run_id: string;
  request: string;
  state: AgentState;
  kind: AgentKind;
  notices?: string[]; // fixed sentence from the bridge: what the agent cannot do
  text_rule?: string | null; // Phase 6D: the harness rule that wrote the final text (else Qwen/tool)
  verified: {
    started?: { answer_mode?: string };
    card?: AgentCard;
    card_refused?: string;
    approval?: { decision: "approve" | "deny"; via: string; tool?: string; digest?: string };
    worker_started?: boolean;
    search?: { status?: string; http_status?: number | null; requests?: number | null; bytes?: number | null;
      seconds?: number | null; error?: string | null; reason?: string; query?: string; host?: string;
      results: SearchRow[] };
    result?: { agent_exit?: number | null; ended?: string; approval_requests?: number; searches?: number;
      cleanup?: { processes_killed?: number } };
  };
  reported: {
    decision?: { action?: string; path?: string; query?: string; message?: string } | null;
    validation?: { outcome?: string; action?: string; tool_path?: string; query?: string; user_reference?: string;
      structural_reasons?: string[]; intent_concerns?: string[] } | null;
    proposal?: { tool?: string; arguments?: Record<string, unknown>; proposal_id?: string } | null;
    approval?: { granted?: boolean; via?: string } | null;
    tool_result?: { status?: string; tool?: string; text?: string; search_status?: string; exception?: string;
      structured?: unknown } | null;
    events?: string[];
    final?: string;
    tool_calls_made?: number;
    mcp_executions?: number;
    search_handoffs?: number;
    seconds_to_decision?: number;
    seconds_after_approval?: number;
    disk_free_gib?: number[];
    memory_pressure_level?: number[];
  } | null;
  bridge: { decision_sent: string | null; decided_via: string | null; problems: string[]; processes_killed: number;
    elapsed_s: number };
}

export interface AgentStatus {
  ollama: { ok: boolean; detail: string };
  model: { name: string; label: string; installed: boolean };
  harness: null | {
    ok: boolean; error?: string; harness?: string; workspace?: string; sandbox_exec?: boolean; agent_sandbox?: string;
    approval?: string; answer_mode?: string;
    wikipedia?: { available: boolean; provider?: string; hostname?: string; endpoint?: string; user_agent?: string;
      max_results?: number; timeout_s?: number; retries?: number; transmitted?: string;
      rate_limit?: { readable: boolean; searches_last_hour?: number; max_per_hour?: number;
        seconds_until_allowed?: number; per_session?: number } };
    agent_probe?: { ok: boolean; error?: string; versions?: Record<string, string | null>;
      model?: { ok: boolean; model: string }; mcp?: { ok: boolean; server?: string; tools: string[]; error?: string };
      samtoolkit_web_search?: { exposed_to_agent: boolean; code_lock_closed: boolean | null } };
  };
  resources: { ok: boolean; readable?: boolean; warning?: boolean; free_gib?: number; memory_pressure_level?: number;
    detail: string };
  workspace: string;
  unavailable: string[];
  limits: { request_chars: number; approval_timeout_s: number; run_timeout_s: number };
  busy: boolean;
  active_run: AgentRunView | null;
}
