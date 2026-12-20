# Tool-calling data and scoring

Contract in `morphex/tools.py`; generator `scripts/make_toolcall_data.py`; scorer
`scripts/eval_toolcall.py`; agent loop `morphex/agent.py`. Tests in
`tests/test_toolcall.py`.

## Output contract
The model answers with exactly one JSON object:

    {"action":"tool_call","tool":"start_return","args":{"order_id":"ord123456","reason":"damaged"}}
    {"action":"clarify","tool":"start_return","missing":["reason"]}
    {"action":"refuse"}

Eight tools: `track_order`, `cancel_order`, `start_return`, `check_refund_status`,
`apply_coupon`, `change_address`, `check_stock`, `talk_to_human`. Required and
optional arguments, enums and formats are in `TOOLS`. **All argument values are
lowercase-canonical** because the MorpheX tokenizer casefolds its input; backends match
case-insensitively. Multi-word values are slugs (`phone_cover`): the project BPE
tokenizers cannot represent whether a space was present, so a space must never carry
meaning in an output. `clarify` may only name required arguments that the message lacks.

## Generation
`python scripts/make_toolcall_data.py` writes `data/toolcall/` (ignored by Git):
`train.jsonl` (few-shot exemplars only, no training), `validation.jsonl`, `test_clean.jsonl`, `test_realistic.jsonl`,
`test_heavy.jsonl`. Rows: `id`, `template_id`, `split`, `prompt`, `target`, `noise`.

- Every target is built from slots and checked with `validate_output` at generation time.
- **Splits are by template**, stratified by tool and by call/clarify, so validation and
  test contain phrasings never seen in training. No prompt appears in two splits.
- Noise uses `artifacts/noise_model.json` when present (learned from L3Cube-TN, not in
  Git), else a built-in rule mix. Realistic changes about 21.5% of words, heavy 45%.
  Order ids, coupon codes and pincodes are never noised; products and reason phrases are.
- Train rows are noised at random (40% clean, 40% realistic, 20% heavy). Test files hold
  the same examples at three noise levels.
- Deterministic from `--seed`. The script refuses to overwrite `test_clean.jsonl`
  without `--force`; record the test file hashes in `docs/manifest.json` once frozen.
- Slotless templates yield one example each; counts per template are therefore uneven.

## Metrics (`eval_toolcall.py`)
`json_valid`, `contract_valid`, `action_acc`, `tool_acc`, `args_exact` (tool calls),
`missing_exact` (clarifications), `exact` (whole output), and `false_call_rate`: the
share of out-of-domain messages where the model calls a tool. That last one is the
safety-critical error and is always reported. Results are broken down by noise level
and by tool. `--compare` gives a paired bootstrap of exact-match differences.

## Before benchmarking
1. Expand templates (reviewed paraphrases, more tools phrasing) beyond the current ~70.
2. Write the human test set (`gold/toolcall_human.jsonl`, same row format, `noise` =
   `human`), by hand, never AI-written, never trained on.
3. Freeze and hash the test files.
