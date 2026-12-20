# Research archive

The first phase of this repo studied whether a morphology-aware tokenizer ("MorpheX")
helps Roman-script Hinglish. It ended on 21 Dec 2026 when the project became an
application on pretrained models. Everything (code, specs, docs, data scripts) is on the
`research-archive` branch.

## What was measured
- Tokenizer (corpus validation, 50K sentences): tokens per word, BPE 8K/16K/32K =
  1.197/1.105/1.055; MorpheX = 1.314/1.241/1.202 (10-14% more tokens).
- Word boundaries on 141 hand-marked test words (labelled by a separate Claude instance,
  human spot-check pending): boundary F1, BPE 17.6/12.7/3.4%; MorpheX 56.3/61.4/66.7% at
  8K/16K/32K.
- Retrieval pilot: XLM-R vocabulary swap plus contrastive training on PHINC pairs raised
  Recall@5 from 0.388 to 0.656 on test. Not attributable to the tokenizer: no control
  run was completed.
- Retail intent data: a leakage-cleaned synthetic set (13 intents) and noisy variants.

## Not done
The encoder ablation (original tokenizer vs BPE swap vs MorpheX, 3 seeds) and the
downstream intent evaluation were built but never run, so there is no verdict on whether
MorpheX helps downstream.

## Licences
The corpora used were CC BY-NC-SA 4.0 (non-commercial, share-alike). The archive branch
contains code only; data was never committed.
