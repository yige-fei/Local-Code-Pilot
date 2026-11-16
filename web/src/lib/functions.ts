import type { FunctionId } from "../types";

export interface FunctionInfo {
  id: FunctionId;
  label: string;
  short: string;
  description: string;
  placeholder: string;
}

/** The four backend functions (server/api.py maps each to tools/chat_service.py). */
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
];

export const functionInfo = (id: FunctionId) => FUNCTIONS.find((f) => f.id === id) ?? FUNCTIONS[0];
