# Astral Chat

Astral Chat is a Streamlit chatbot built around a **LangGraph agent with durable conversation memory**. On each turn, the agent can answer directly, call a tool, or use a tool result to decide what to do next. SQLite saves the graph’s progress. With tracing enabled, LangSmith shows the model calls, tool executions, and checkpoint operations behind the answer.

Three identifiers explain how the pieces fit together. A **thread ID** follows a conversation across turns and restarts. A **checkpoint ID** identifies a saved point in that thread’s execution. A **trace ID** identifies one attempt to answer one question. A retry keeps the thread, resumes its saved work, and opens a new trace.

## 1. How the LangGraph agent answers

The agent is a compiled `StateGraph(ChatState)`. Its state is a list of LangChain messages managed by the `add_messages` reducer. The graph has two nodes. `chat_node` prepares the conversation, invokes Groq’s `openai/gpt-oss-120b` with the tool definitions, and validates its response. `tools` is a LangGraph `ToolNode` that executes the calls the model requested. [Graph implementation](langgraph_backend.py) · [Tool definitions](chatbot_tools.py)

![LangGraph sequence showing message checkpoints, model calls, tool execution, and reply streaming](assets/langgraph-agent.png)

For example, ask **“Use the calculator to multiply 25 by 18.”** On the calculator path, the first model call selects `calculator` with `operation="mul"`. The tool computes `450`, and the model receives that result on its next call to compose the reply. The checkpoint retains both the call and its result. The chat history displays the question and final answer. The graph’s recursion limit is 16 steps.

| Tool | What the agent receives | Access |
| --- | --- | --- |
| `calculator` | An arithmetic result or a validation error, such as division by zero | Local computation |
| `duckduckgo_search` | Up to five results with titles, URLs, and snippets to cite | DuckDuckGo via `ddgs`, no key required |
| `get_stock_price` | The latest available Alpha Vantage quote and its trading day, or a provider error | Requires `ALPHAVANTAGE_API_KEY`. Freshness depends on the provider plan |

## 2. How LangSmith observes a turn

With tracing enabled, `ConversationStore.query()` opens one root run named **`chat_query`** per submission or retry. Its input is the current question. On success, its output is the final assistant message read back from SQLite. Nested runs expose the history passed to the model, the tools it selected, and the time spent generating and saving the response. [Query lifecycle](conversation_store.py) · [Trace scoping](query_observability.py) · [Checkpoint instrumentation](traced_checkpointer.py)

![LangSmith sequence showing the query root, model and tool spans, checkpoint operations, and outcomes](assets/langsmith-tracing.png)

The arrows to LangSmith represent recorded spans. To investigate a slow answer, open its `chat_query` in **Traces**, expand `run_chat_graph`, and compare the durations of `ChatGroq`, any named tool run, and `sqlite_checkpoint_write`. Inspect a tool’s output for structured errors such as a quote-provider quota limit. Those errors can still lead to a successful final reply explaining the limitation. In **Threads**, `metadata.thread_id` groups attempts from the same conversation.

Sidebar browsing and app initialization run outside the query trace. During a query, the checkpointer associates worker-thread writes with the active root so database events remain attributable to the question that caused them.

## Conversation memory and recovery

Each new chat gets a UUID. Selecting a saved chat restores its messages from `data/conversations.sqlite3`. A fresh browser visit starts at the welcome screen, and the sidebar lets you search saved threads by title or ID. This is a single-user local app. Browser sessions connected to the same server share its database. [Streamlit entry point](frontend.py) · [Conversation store](conversation_store.py)

| Stored in SQLite | Purpose |
| --- | --- |
| LangGraph checkpoints and pending writes | Preserve human messages, model tool calls, tool results, final answers, and execution progress. LangGraph loads this state for follow-ups and retries. |
| Application-owned `threads` table | Stores the UUID, first-prompt title, and last-updated timestamp used by the sidebar. |

The store saves the user message **before** asking the model to respond. It then resumes from the checkpoint with `stream(None, ..., durability='sync')`. If execution stops after a tool result has been checkpointed, **Retry response** resumes at the pending node with that result available. The original question appears once in history. The app requires the pending reply to finish before accepting another message on that thread.

On upgrade from the legacy SQLite message table, the store first backs up the database to `data/conversations.before-checkpoints.sqlite3`, then imports threads that lack checkpoint state. Migration preserves the original table and requires no model calls.

## Run locally

Use Python 3.11 or newer. From the repository root in PowerShell, create the environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a local `.env` file. Set the Groq key for chat and add the Alpha Vantage key if you want stock quotes.

```dotenv
GROQ_API_KEY=<your-groq-key>
ALPHAVANTAGE_API_KEY=<your-alpha-vantage-key>
```

To send traces to the **Astral Chat Query Tracing** destination, also set the following values in `.env`. Traces include conversation content, model inputs, and tool results. Use the endpoint and workspace ID for your LangSmith account if it requires explicit routing.

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your-langsmith-key>
```

Run the setup script once with a key that can create the destination. It registers or reuses `astral-chat-query-tracing`, sets `LANGSMITH_AGENT_ID` and `LANGSMITH_AGENT_ENVIRONMENT=local`, and removes conflicting project routing fields from `.env`. Restart Streamlit after changing these settings. [Destination setup script](scripts/configure_langsmith.py)

```powershell
.\.venv\Scripts\python.exe scripts/configure_langsmith.py
```

Start the app and open [localhost:8501](http://localhost:8501).

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend.py
```

## Verify the workflow

**Offline tests.** The suite uses a fake model and mocked providers to exercise tool routing, trace structure, thread isolation, restart persistence, migration, and recovery after an interrupted turn. [Conversation tests](tests/test_conversations.py) · [Tool tests](tests/test_tools.py)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Live trace verification.** With Groq and LangSmith configured, the verifier submits a question using a temporary conversation database, reads the trace back from LangSmith, and checks the root count and message payloads. The second command asks the agent to use all three tools and checks for each named tool span. A span confirms execution even when an external provider returns an error. [Verification script](scripts/verify_langsmith.py)

```powershell
.\.venv\Scripts\python.exe scripts/verify_langsmith.py
.\.venv\Scripts\python.exe scripts/verify_langsmith.py --tools
```

Open `data/langsmith_verification.json` or `data/langsmith_tools_verification.json` for the trace URL, thread ID, nested-run count, tool names, and final answer.
