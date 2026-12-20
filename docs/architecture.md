# Architecture

```mermaid
flowchart TD
  subgraph Browser["Browser: bot/static/index.html"]
    UI["Chat box, mic (MediaRecorder), speaker"]
  end
  subgraph Server["FastAPI: bot/server.py (entry: bot/app.py, settings: bot/config.py)"]
    CHAT["POST /api/chat"]
    VOICE["POST /api/voice"]
    TTS["POST /api/tts (optional)"]
    SESS["Sessions: history + pending confirmation"]
  end
  subgraph Agent["bot/agent.py"]
    DEC["decide: build prompt, call LLM, parse JSON"]
    VAL["bot/tools.py: validate against tool contract, one retry"]
    CONF{"Order-changing tool?"}
    EXEC["execute tool"]
    REPLY["compose grounded reply (templates as fallback)"]
  end
  UI --> CHAT
  UI --> VOICE
  UI <--> TTS
  VOICE --> STT["bot/speech.py: Transcriber (Whisper-style API)"]
  STT --> CHAT
  CHAT --> SESS --> DEC
  DEC <--> LLM["bot/llm.py: LLMClient (any OpenAI-compatible API)"]
  DEC --> VAL
  VAL -- "tool_call" --> CONF
  VAL -- "clarify / refuse" --> REPLY
  VAL -- "invalid twice" --> HAND["hand off to a human"]
  CONF -- "yes: ask 'haan?' first" --> SESS
  CONF -- "no, or confirmed" --> EXEC
  EXEC --> BACK["bot/backend.py: MockBackend (swap for a real system)"]
  BACK --> REPLY
  REPLY <--> LLM
  REPLY --> UI
  TTS --> EDGE["edge-tts (optional)"]

  subgraph Evals["evals/ (offline)"]
    GEN["make_data.py: templates + slots, splits by template"]
    NOISE["noise.py: typo noise"]
    RUN["run_eval.py: LLM decision step on test files"]
    SCORE["score.py: exact match, args, false-call rate, bootstrap"]
  end
  GEN --> NOISE
  GEN --> RUN --> SCORE
  RUN -. "uses" .-> DEC
  GEN -. "targets checked by" .-> VAL
```

## Layers
| Layer | Files | Role |
|---|---|---|
| UI | `bot/static/index.html` | Chat, voice recording, spoken replies |
| API | `bot/server.py`, `bot/app.py`, `bot/config.py` | Endpoints, size limits, session store, settings from env |
| Agent | `bot/agent.py` | Prompting, retry, confirmation, reply composition |
| Contract | `bot/tools.py` | The 8 tools, argument rules, output validator |
| Providers | `bot/llm.py`, `bot/speech.py` | Calls to the LLM and speech APIs |
| Backend | `bot/backend.py` | Mock order system |
| Evaluation | `evals/` | Verified data, noise, scorer, runner |
| Tests | `tests/` | Fake LLM and mock transports, no network |

## Trust boundaries
Customer text and model output are untrusted. Only validated tool calls reach the
backend, destructive ones only after confirmation. API keys exist only on the server.
