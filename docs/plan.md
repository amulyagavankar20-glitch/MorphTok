# Plan (v4, 21 Dec 2026)

Decision: drop training and research; build a Hinglish chat and voice support bot on a
pretrained LLM API. The research code lives on the `research-archive` branch.

## Scope
- Chat and voice, retail support, Hinglish / Hindi / English.
- Pretrained LLM (any OpenAI-compatible API) and Whisper-style speech to text.
- Tools: track order, cancel, return, refund status, coupon, change address, check stock,
  talk to a human. Backend is a mock.
- No model training or fine-tuning, no RAG.

## Done
| Item | Status |
|---|---|
| Tool contract and validator (`bot/tools.py`) | Done, tested |
| LLM client with retries (`bot/llm.py`) | Done, tested |
| Agent: decide, validate, retry, confirm destructive calls, grounded reply, templates | Done, tested |
| Voice input (STT API) and speech output (browser or edge-tts) | Done; STT tested with a mock |
| FastAPI server, session handling, limits | Done, tested |
| Web UI (chat, mic, speaker, suggestions) | Done; not yet tried in a real browser |
| Evaluation data, typo noise, scorer, runner (`evals/`) | Done, tested |
| Docker, `.env.example`, README | Done |

## Next
1. Add a real API key, run the app, and try it in a browser with typed and spoken
   Hinglish. Expect to tune the prompt in `bot/agent.py` for your chosen model.
2. Run `python -m evals.run_eval` on clean, realistic and heavy noise; compare two or
   three models; record the table in `docs/eval-results.md`.
3. Write 50-100 hand-written messy messages with expected tool calls
   (`gold/toolcall_human.jsonl`, same row format as `data/toolcall`) so results do not
   rest on template data alone.
4. Optional: per-IP rate limits, a real backend, deployment, a Hindi (Devanagari) voice.

## Known limits
- The mock backend returns fake data; the bot is a demo of the interaction, not of a
  live shop.
- Voice quality depends on the provider's speech model; Whisper may return Devanagari for
  Hindi speech, and the bot then replies in kind.
- Test data is template-built and small; hosted models can change behaviour over time.
- No authentication, logging of conversations, or rate limiting yet.
