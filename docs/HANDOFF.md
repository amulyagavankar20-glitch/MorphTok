# Project handoff

Read this, then `README.md` and `docs/plan.md`.

## What this is
A Hinglish chat and voice support bot for a retail shop, built on a pretrained LLM API.
Owner: Amulya (MBA.Tech AI). Style: terse, no fluff, structured output; text should not
read as AI-written; iterate in small steps. Credits are limited: keep changes small.

## Decisions
- 21 Dec 2026: removed the training and research work (tokenizer, adapted XLM-R, intent
  head, decoder fine-tune). Preserved on the `research-archive` branch.
- No fine-tuning; pretrained LLM and speech models through OpenAI-compatible APIs.
- The LLM only proposes JSON; code validates it; order-changing tools need confirmation.
- No RAG.

## Layout
- `bot/`: `tools.py` (contract, validator), `agent.py` (turn logic, prompts),
  `llm.py`, `speech.py`, `backend.py` (mock), `server.py` (FastAPI), `app.py` (entry),
  `static/index.html` (UI).
- `evals/`: `make_data.py` (template data, three noise levels, splits by template),
  `noise.py`, `score.py`, `run_eval.py`.
- `tests/`: 23 tests, no network (fake LLM and mock transports).

## Run and test
`pip install -r requirements-dev.txt && pytest`; run with `.env` (see `.env.example`):
`uvicorn bot.app:build_app --factory --env-file .env`.

## Rules
- Never commit `.env`, keys or `data/`.
- Do not tune prompts on the test files; use `validation.jsonl` and few examples.
- Research data licences (HingCorpus, L3Cube: CC BY-NC-SA 4.0) apply only to the archive.
- Check pytest's exit code before committing.

## Next steps
See "Next" in `docs/plan.md`: real key and browser test, model comparison with
`evals.run_eval`, hand-written test messages.
