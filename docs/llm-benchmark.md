# Pretrained-LLM tool-calling benchmark (W4)

Question: which pretrained model reads messy Roman Hinglish best and returns a valid
tool call, without any training? Uses `morphex/tools.py` (contract), `data/toolcall/`
(`scripts/make_toolcall_data.py`) and `scripts/eval_toolcall.py` (scorer).

## Candidates
Three to five, chosen before looking at test scores: one or two small open instruct
models that fit a Colab T4 in 4-bit (check each licence on the model card, pin the
revision), and optionally one stronger hosted model as an upper reference. Record model
id, revision, licence and parameter count in the report.

## Prompting (identical for every model)
- System prompt: the tool schema and output contract (`morphex.tools.TOOLS`), the rule
  "one compact JSON object, lowercase arguments, product as underscore slug".
- Few-shot: k = 0, 3, 8 exemplars drawn from `train.jsonl` (fixed by seed, balanced across
  tools and actions). Never from validation or test.
- Greedy decoding, max 128 new tokens, no sampling. Parse with `parse_model_output`.
- Optional second setting: JSON-constrained decoding, reported separately.

## Protocol
1. Choose the prompt format (k, wording) per model on `validation.jsonl` only.
2. Score `test_clean`, `test_realistic`, `test_heavy` and the human set
   (`gold/toolcall_human.jsonl`) once, after selection.
3. Metrics: `eval_toolcall.py` output, always including `false_call_rate`, plus latency
   per call and, for hosted models, cost per 1,000 calls.
4. Paired bootstrap between the top two models and between k settings.
5. Error analysis: the 20 worst failures per model, categorised (wrong tool, wrong
   argument, invalid JSON, unneeded call on out-of-domain text, no clarification).

## Output
`scripts/benchmark_toolcall.py` writes `results/toolcall/<model>_k<k>/predictions.jsonl`
(`{"id","output"}`, no gold text) and a metrics JSON; `scripts/aggregate_toolcall_bench.py`
writes `docs/llm-benchmark-results.md`.

## Using the winner in the agent
`morphex/agent.py` takes `generate(message)`. Wrap the chosen model, keep the validator,
one retry and the human handoff. The router (W3) gates calls by confidence.

## Limits to state
Template-built test data and a small human set; results describe this tool set, not
general ability; one prompt design per model.
