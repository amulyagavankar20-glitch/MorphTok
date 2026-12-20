# Hinglish support bot

A chat and voice assistant for retail support that understands messy Hinglish (Hindi in
Roman letters mixed with English), Hindi and English. It uses a pretrained LLM through
an API and validates everything the model proposes before acting on it.

Typical messages: "mera ord123456 kb tk ayega", "return karna hai, size chhota hai",
"coupon save10 lagao", "power bank stock me hai kya".

## How it works

```
text or voice ──> (speech to text) ──> LLM decides one JSON action ──> code validates it
                                                    │
        tool_call ─ backend runs the tool ──┐       ├─ clarify: asks for the missing detail
        (order-changing tools ask to        ├─> LLM writes a short grounded reply
         confirm first)                     │       └─ refuse / hand off to a human
```

- **Decision:** the LLM returns `tool_call`, `clarify` or `refuse` as JSON. The tool
  name, argument names, formats and allowed values are checked in code
  ([`bot/tools.py`](bot/tools.py)); one corrective retry, then handoff to a human.
- **Safety:** the model never executes anything. Cancel, return and address change wait
  for the customer's "haan". Customer text is treated as data, and unrelated or
  injection-style requests are refused.
- **Reply:** written by the LLM from the tool's returned facts only. If the LLM is down,
  fixed Hinglish templates answer instead.
- **Voice:** the browser records audio; the server transcribes it with a Whisper-style
  API and the same pipeline answers. Speech output uses the browser's voice (free) or
  optional edge-tts.
- **Memory:** the last few turns per session, so "ord123456" can answer a clarifying
  question.

## Run it

```
pip install -r requirements.txt
cp .env.example .env            # add your API key and model name
uvicorn bot.app:build_app --factory --env-file .env
```

Open http://localhost:8000. Any OpenAI-compatible API works (Groq, OpenAI, OpenRouter,
a local Ollama server): set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. For the
microphone also set `STT_MODEL` to a Whisper model your provider offers. Docker:

```
docker build -t hinglish-bot .
docker run --env-file .env -p 8000:8000 hinglish-bot
```

The order system is a deterministic mock ([`bot/backend.py`](bot/backend.py)); replace its
methods to connect a real one. API keys stay on the server.

## Measure it

Quality is measured on verified tool-calling data: every example has a known correct
tool and arguments, in clean, realistic-typo and heavy-typo versions. Test phrasings are
held out by template.

```
python -m evals.make_data                          # writes data/toolcall/ (not in Git)
python -m evals.run_eval --noise heavy --limit 100  # scores your configured model
pytest                                              # no network needed
```

Metrics: exact match, tool accuracy, argument accuracy, valid-JSON rate, and the
false-call rate (calling a tool on an out-of-domain message). See
[docs/eval-data.md](docs/eval-data.md). The test data is template-built; add your own
hand-written messages for a fairer picture.

## Layout

`bot/` the application · `evals/` data generator, noise, scorer, runner · `tests/` ·
`docs/` plan, handoff, evaluation notes, research archive.

## History

This repo began as research on a morphology-aware Hinglish tokenizer and adapted encoder.
That work is preserved on the [`research-archive`](../../tree/research-archive) branch and
summarised in [docs/research-archive.md](docs/research-archive.md).
