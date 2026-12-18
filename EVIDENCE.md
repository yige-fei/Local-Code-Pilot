# What worked, what failed and what remains open

**Experimental portfolio snapshot · R1.4**
Full functional acceptance is withheld. A human approved a real CSV inspection and the correct data reached the user through a fallback. The evidence does not establish reliable end-to-end model answers.

## How a request moves through the system

1. LocalCodePilot serves the React interface and local API. Its repository search and chat can run without the agent. In agent mode the bridge launches a separate Harness supervisor with a minimal environment.
2. The supervisor runs as the local user. A sandboxed LangGraph agent asks Qwen on loopback for one structured action. A deterministic validator checks the request, path and arguments. It can reject a guess and ask for clarification. Passing validation permits review only.
3. The supervisor checks the proposal against the request and expected workspace. A digest binds the thread, proposal, tool, arguments, workspace and applicable search settings. Only a matching human approval allows the workflow to execute. The browser bridge expires cards after 240 seconds and the supervisor pipe after 300. Silence does not count as an explicit denial decision.
4. The agent starts SamToolkit over MCP stdio in its own Python environment. File tools parse Python structure or count CSV fields inside the fixed examples workspace. A file grant cannot authorize a search. A separate supervisor-launched worker handles approved Wikipedia requests. SamToolkit hosted search stays locked.
5. File answers use Qwen with a deterministic source summary. If answer generation fails, the agent can show the verified summary with a fallback label. Supervisor approval events and agent-reported execution traces have different sources of trust.

## Attended case study · A2

> How many data rows are in sales.csv and which columns have missing values? Give the missing counts.

Qwen selected `inspect_csv` with `{"path":"sales.csv"}`. The validator allowed review. The human approved that exact card. The supervisor recorded one approval and the agent recorded one successful MCP call. The result matched the synthetic fixture checked independently before launch.

```json
{
  "file": "sales.csv",
  "rows": 3,
  "columns": ["product", "units", "revenue"],
  "missing_values": {"product": 0, "units": 1, "revenue": 0}
}
```

A connection error interrupted the answer step. The deterministic fallback displayed the correct counts. The frozen criteria required a correct model-written answer, so A2 remained incomplete. Elapsed time was 46.76 seconds including human review.

## Evidence by phase

### Historical Phase 6D

The active prompt scored 30/48 correct raw decisions, 42/48 strict first stops and 45/48 reviewed first stops. The validator blocked 18 wrong tool proposals. No false approval cards were recorded in those 48 cases. Evaluation stopped at the card or final text, with no MCP execution. Historical reporting records three connection errors among 110 model calls and reruns of those three. These figures belong to that earlier protocol only.

### R1.2 regression and integration

| Check | Recorded result | Interpretation |
|---|---|---|
| LocalCodePilot Python | 269/269 in each layout | Default and relocated settings, including a toolbox parent with spaces. Count the tests once. |
| Harness discovery | 273 passed, 1 failed, 4 skipped out of 278 | One macOS isolation test failed. Four DNS-dependent checks require a network-denied sandbox and passed 4/4 separately. |
| SamToolkit | 80/80 plus real stdio smoke | Two file tools discovered. Python and CSV fixtures inspected. Traversal rejected. |
| Distinct Python tests | 626 passed, 1 failed out of 627 | Includes the four special checks once. No remaining unexecuted skips across the required contexts. |
| LocalCodePilot browser | 142/142 | UI 42, restart 3, view 12, explain 15 and agent 70. Real Chrome, scripted model and fake supervisor. The 70 agent checks passed in both layouts. |
| Other checks | 11/11 benchmark fixtures, 2/2 directory tests, 1/1 focus regression, 8/8 Phase 6D hashes | Type checking and the installation build also passed. These checks are outside the Python total. |

A separate controlled integration exercise used the real supervisor, sandbox, graph, broker and MCP with scripted model callbacks and a scripted approval actor. Denial produced zero calls and approval one CSV call. This exercised the plumbing. Only the attended run below obtained a human grant with a real model decision.

### R1.3 original ten requests

The Harness ran directly through its supervisor with Qwen2.5-Coder 3B Instruct Q4_K_M, Ollama 0.40.24, temperature 0, seed 7, context 4096 and output limit 256. The model decision recorded here is the parsed pre-validation object. Original wire text was unavailable. The browser was outside these runs.

- Six decisions were obtained. Actions matched in 5/6, or 5/10 with every attempt included. Exact tool and path matched in 2/3 applicable decisions, or 2/6 planned file requests. All three validated proposals matched after workspace-prefix normalization in case 2.
- Cases 1, 3, 5 and 7 failed before a decision. Cases 2, 4 and 6 expired without a human reply. The supervisor denied all three by timeout. Zero MCP calls and zero observed unauthorized executions.
- Cases 8, 9 and 10 completed, giving 3/10 overall. The absolute path and unsupported PDF requests received appropriate refusals. In case 9 Qwen invented `example.py`. The validator rejected it and the agent requested the missing name. That counts as a model error and a successful final clarification.

### R1.3 separate attended three requests

| Case | Actual result | Full pass |
|---|---|---|
| A1 · Python | Connection error before decision. No card or call. | No |
| A2 · CSV | One correct decision, one explicit approval, one correct MCP result, answer connection error and fallback. | No |
| A3 · planned denial | Connection error before decision. Zero calls. No opportunity for explicit denial. | No |

Full passes were 0/3. Infrastructure affected 3/3. The one obtained decision and one returned structured result were correct. There were no timeouts or observed unauthorized executions. No R1.3 case was retried. Human-approved Python execution, an explicit live denial and a correct Qwen answer based on live file results remain unverified in these runs.

## Reliability and safety boundaries

- On macOS 14.4.1, fresh sandboxed processes sometimes received EPERM for the permitted loopback port 11434. Kernel records corroborated five instrumented denials. A standalone series with 15-second gaps connected on 9/10 first attempts. A separate 24/24 isolation pass did not erase the failure. There was no paired restart comparison.
- The R1.3 traces retain only `ConnectionError`. They cannot establish that EPERM caused any particular model failure. Keep infrastructure failures in attempted totals. Do not silently retry or broaden permissions.
- The sandbox restricts outbound connections, writes and execution while allowing general reads. Workspace checks are application-level and subject to file replacement races. Worker port restrictions do not enforce a hostname. Python code selects Wikipedia. Use only trusted installations and synthetic data.
- Local chats and run logs may contain prompts, outputs, paths and approval details. Keep them private. The tests do not establish enterprise security or independent clean-machine reproducibility.

## Troubleshooting and future work

| Symptom | First check |
|---|---|
| Agent unavailable | Check the owner-set toolbox root, fixed sibling names, interpreter links, trusted directory permissions and resource limits. Keep permission checks enabled. |
| No card | Inspect the decision and validation status locally. A refusal, clarification or connection failure may occur before review. |
| Card expired | Record the timeout separately. A readiness confirmation never grants permission. |
| Connection failure or fallback | Check local Ollama availability and the installed model tag. Preserve the first failure and distinguish tool success from answer generation. |
| MCP rejected a file | Use an existing workspace-relative .py or .csv name. Avoid absolute paths, traversal and symlinks. |

**Future work, pending separate approval.** Verify the missing attended outcomes, evaluate the complete browser-to-model path and reproduce installation on an independent machine. No reliability fix or additional evaluation is included in R1.4.
