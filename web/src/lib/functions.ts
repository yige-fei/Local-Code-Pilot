import type { FunctionId } from "../types";

export interface FunctionInfo {
  id: FunctionId;
  label: string;
  short: string;
  description: string;
  placeholder: string;
}

/** The backend functions (server/api.py maps the first four to tools/chat_service.py; AI Agent goes to
 *  server/agent_bridge.py and the supervised agent harness). */
export const FUNCTIONS: FunctionInfo[] = [
  {
    id: "general",
    label: "General chat",
    short: "Chat",
    description: "Conversation with the selected local model. No repository access.",
    placeholder: "Message LocalCodePilot",
  },
  {
    id: "search",
    label: "Search codebase",
    short: "Search",
    description: "One read-only search of this repository, answered with cited source.",
    placeholder: "Ask where or how something works in this repository",
  },
  {
    id: "investigate",
    label: "Multi-file investigation",
    short: "Investigate",
    description: "Follows calls across files with bounded read-only searches. Slower.",
    placeholder: "Ask how components connect across files",
  },
  {
    id: "debug",
    label: "Debug traceback",
    short: "Debug",
    description: "Paste a Python traceback. Facts are checked by Python; nothing is run.",
    placeholder: "Paste a Python traceback, optionally with a question first",
  },
  {
    id: "agent",
    label: "AI Agent",
    short: "Agent",
    description: "Supervised local agent: answers, or proposes one SamToolkit file check or Wikipedia search for you to approve.",
    placeholder: "Ask a question, name a .py or .csv file in the workspace, or say “Search Wikipedia for …”",
  },
];

export const functionInfo = (id: FunctionId) => FUNCTIONS.find((f) => f.id === id) ?? FUNCTIONS[0];
