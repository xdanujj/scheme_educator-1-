# Scheme Educator Microservice

AI-powered Financial Literacy and Government Scheme Educator backend.
Educates users using structured data, calculators, and LLM-powered
explanations. **Does not give financial advice.**

## Architecture

```
User → Planner Agent → Tool Router → [Government | Finance | Calculator]
     → Finance Educator → Responsible AI → Personalizer → Final Response
```

Orchestrated as a LangGraph state graph (`graph/graph.py`). The tool
router dynamically dispatches only the tools the Planner selects, running
them concurrently.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your LLM provider keys
```

## A note on the LLM roles

The spec names three LLM roles: **Qwen** (Planner), **FinanceParam**
(Finance Educator), and **KakushIN** (Personalization). "Qwen" maps to a
real published model family; "FinanceParam" and "KakushIN" aren't
publicly documented model APIs, so this codebase treats all three as
**configurable roles** — each is just a `base_url` + `api_key` + `model`
in `config.py` / `.env`, calling a standard OpenAI-compatible
`/chat/completions` endpoint (`services/llm.py`). Point each role's env
vars at whatever real, licensed model backs that name in your
infrastructure (self-hosted, DashScope, Together AI, a fine-tuned
endpoint, etc.) — no code changes needed.

The Responsible AI agent reuses the Personalizer (KakushIN) role for its
LLM-based rewrite step, since safety rewriting is a lightweight text task
and the spec's tech stack doesn't name a fourth model role for it. It is
backed in addition by a **deterministic regex safety net** that runs
regardless of LLM availability — see "Safety design" below.

## Running

```bash
uvicorn app:app --reload --port 8000
```

Swagger UI: http://localhost:8000/docs
ReDoc: http://localhost:8000/redoc

## Endpoints

| Method | Path                        | Description                          |
|--------|-----------------------------|---------------------------------------|
| GET    | `/`                         | Backend status                        |
| GET    | `/health`                   | Health check                          |
| POST   | `/chat`                     | Main educational chat endpoint        |
| GET    | `/profile/{user_id}`        | Fetch a user's profile                |
| PUT    | `/profile/{user_id}`        | Partially update a user's profile     |
| POST   | `/history/{user_id}/clear`  | Clear a user's in-memory chat history |

### `POST /chat`

Request:
```json
{ "user_id": "u123", "message": "What is a SIP?" }
```

Response:
```json
{ "answer": "...", "next_topics": ["SIP", "Mutual Funds", "..."] }
```

## Safety design

"The system should not generate financial advice" is treated as a hard
constraint, not a soft preference:

1. The Finance Educator's system prompt forbids advice/recommendations.
2. The Responsible AI agent runs a **deterministic regex check** for
   buy/sell recommendations and guaranteed-return language on every draft
   answer, independent of whether the LLM call succeeds. If the LLM
   rewrite is unavailable, a built-in deterministic rewriter still
   neutralizes the flagged language before the answer leaves the agent.
3. Tool outputs (calculator results) carry an explicit `disclaimer` field
   marking them as illustrative/educational, not guarantees.

This means even a total LLM provider outage cannot result in raw
financial-advice language reaching the user — verified in testing by
running the full pipeline with no API keys configured at all.

## Graceful degradation

Every agent (`agents/*.py`) catches LLM timeout/provider errors and
returns a safe fallback rather than raising, so a single model outage
degrades the answer quality but never 500s the `/chat` endpoint. Tool
failures (e.g. MFAPI timeout) are caught per-tool in
`graph/graph.py::tool_router_node` and recorded in `tool_errors`; the
Finance Educator is informed of which tools failed and can still answer
from general knowledge.

## In-memory state

Per the spec, both chat history (`services/history.py`) and user profiles
(`services/profile.py`) are in-memory for now, scoped to the running
process. Swap these modules for a database-backed implementation later
without touching any call sites — both expose the same small interface
(`get_*` / `add_message` / `upsert_profile` / `clear_history`).

## Testing

Every module is independently runnable. Examples:

```bash
# Calculator (pure functions, no network/LLM needed)
python3 -c "
from tools.calculator import calculate_sip
print(calculate_sip(monthly_investment=5000, annual_return_rate_percent=12, years=10))
"

# Government scheme search (local JSON, no network/LLM needed)
python3 -c "
import asyncio
from tools.government import run_government_tool
print(asyncio.run(run_government_tool('pension scheme for retirement')))
"

# Full LangGraph pipeline (works even with no LLM keys configured —
# degrades gracefully to fallback answers instead of crashing)
python3 -c "
import asyncio
from graph.graph import get_compiled_graph
graph = get_compiled_graph()
result = asyncio.run(graph.ainvoke({
    'user_id': 'u1', 'user_message': 'What is a SIP?',
    'user_profile': {'user_id': 'u1', 'preferred_language': 'en', 'accessibility_preference': 'none'},
    'chat_history': [],
}))
print(result['final_answer'])
"
```

## Known environment notes

- `MFAPI_BASE_URL` defaults to the public `https://api.mfapi.in/mf`. If
  your deployment network blocks outbound access to this host, the
  Finance tool will raise a structured `MFAPIError`/`MFAPITimeoutError`
  that the graph catches gracefully (see `graph/graph.py::_run_single_tool`).
- The sample `data/myscheme.json` ships with 7 representative Indian
  government schemes across insurance, pension, savings, agriculture, and
  credit categories, for development/testing. Replace with the full
  MyScheme dataset export for production use.
