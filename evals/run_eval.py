"""Score the configured LLM on the verified Hinglish tool-calling test sets.

    python -m evals.make_data                      # once; writes data/toolcall/
    python -m evals.run_eval --noise realistic --limit 100

Reads LLM_* settings from the environment. Only the decision step is evaluated (no
backend, no reply text). Predictions hold ids and raw outputs, not prompts.
"""
import argparse
import json
import time
from pathlib import Path

from bot.agent import Agent
from bot.backend import MockBackend
from bot.config import Settings
from bot.llm import LLMClient, LLMError
from evals.score import read_jsonl, score, summarize


def run(agent, rows, sleep=0.0):
    predictions = []
    for row in rows:
        started = time.perf_counter()
        try:
            parsed, attempts = agent.decide([], row["prompt"])
            output = attempts[-1]["raw"] if attempts else ""
        except LLMError as error:
            output = f"LLM_ERROR {error}"
        predictions.append({"id": row["id"], "output": output,
                            "latency_s": round(time.perf_counter() - started, 3)})
        if sleep:
            time.sleep(sleep)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/toolcall"))
    parser.add_argument("--noise", choices=("clean", "realistic", "heavy"), default="realistic")
    parser.add_argument("--limit", type=int, default=100, help="rows to score (0 = all)")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds between calls (rate limits)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    settings = Settings.from_env()
    agent = Agent(LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model), MockBackend())
    rows = read_jsonl(args.data / f"test_{args.noise}.jsonl")
    if args.limit:
        step = max(1, len(rows) // args.limit)
        rows = rows[::step][:args.limit]
    predictions = run(agent, rows, args.sleep)
    summary = summarize(rows, score(rows, predictions))
    latencies = sorted(p["latency_s"] for p in predictions)
    summary["latency_median_s"] = latencies[len(latencies) // 2]
    summary["model"] = settings.llm_model
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{settings.llm_model.replace('/', '_')}_{args.noise}"
    (args.out / f"{stem}_predictions.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
    (args.out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    print("median latency (s):", summary["latency_median_s"])


if __name__ == "__main__":
    main()
