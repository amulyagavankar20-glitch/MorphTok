# Tool-call W4/W5 results

**Status: pending the Colab experiment.** Only the local synthetic CPU smoke is
run during implementation; it is not an experimental result and is not included
as evidence for any tokenizer.

Run the W4/W5 commands in `docs/colab-workflow.md`, import the generated
`results/` outputs, and execute `scripts/aggregate_toolcall.py` to replace this
status with corpus-validation BPC, validation-selected tool-call results,
test-set false-call rates, paired bootstrap intervals, and inference costs.
Test sets must be evaluated only after all model selection is complete.
