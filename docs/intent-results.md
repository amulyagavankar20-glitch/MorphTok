# Intent-head results

No full W3 evaluation has been run yet. Do not fill this report with smoke-run
metrics. After the W1 seed-42 checkpoints are evaluated on Colab, run
`scripts/aggregate_intent.py` to generate the per-seed mean +/- SD and paired
bootstrap comparisons for the clean, realistic-noise, and heavy-noise test sets.

The test splits are held out: regularisation is selected on validation macro-F1
and temperature scaling is fitted on validation only. Paired bootstrap intervals
that include zero must be described as inconclusive.
