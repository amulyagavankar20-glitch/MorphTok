# Phase 3: tokenizer results

Standard BPE and MorpheX use the same trainer, data (1M-sentence train-only sample),
settings and vocabulary sizes. They differ in one thing: MorpheX never merges across a
split proposed by the rules in `morphex/segment.py`.

## Boundary accuracy (141 hand-checked words, rules frozen before scoring)

| Vocab | | Precision | Recall | **F1** | Words exactly right |
|---|---|---|---|---|---|
| | No splitting | 0.0% | 0.0% | 0.0% | 64.5% |
| | Split rules alone | 64.3% | 70.6% | 67.3% | 80.1% |
| 8K | Standard BPE | 17.6% | 17.6% | 17.6% | 53.2% |
| 8K | **MorpheX** | 44.0% | 78.4% | **56.3%** | 66.7% |
| 16K | Standard BPE | 17.9% | 9.8% | 12.7% | 58.9% |
| 16K | **MorpheX** | 51.3% | 76.5% | **61.4%** | 73.0% |
| 32K | Standard BPE | 12.5% | 2.0% | 3.4% | 63.8% |
| 32K | **MorpheX** | 61.7% | 72.5% | **66.7%** | 78.7% |

## Cost: tokens per word on 50,000 held-out corpus sentences (942,795 words)

| Vocab | Standard BPE | MorpheX | MorpheX extra | Unknown rate BPE / MorpheX |
|---|---|---|---|---|
| 8K | 1.197 | 1.314 | +9.8% | 0.042% / 0.038% |
| 16K | 1.105 | 1.241 | +12.2% | 0.046% / 0.041% |
| 32K | 1.055 | 1.202 | +13.9% | 0.048% / 0.042% |

## Reading the results
- MorpheX finds far more real boundaries than standard BPE at every size (F1 56-67% against 3-18%).
- It costs 10-14% more tokens per word. The penalty grows with vocabulary size.
- Larger vocabularies make standard BPE learn whole words, so its boundary recall falls to 2%.
  MorpheX keeps its accuracy because the rules block those merges.
- At small vocabularies MorpheX is less precise (44% at 8K): BPE still cuts rare words
  inside a segment, adding cuts the rules did not ask for.
- Dev-set F1 (82% at 16K) was higher because the rules were written while looking at those
  words. The test numbers above are the ones to quote.
- "Words exactly right" is a weak metric: never splitting scores 64.5%.

## Limits
- 141 scored words, so differences of a few points are within noise (about ±6-8 points).
- Labels for the test words (`gold/gold_test.tsv`) were written by a separate Claude
  instance with no access to the rules, then reviewed by the author. The rules were also
  written with Claude's help, so a human-only label set could score lower.
- The test is for everyday Roman Hinglish. MorphTok's Devanagari word list covers only 3.5%
  of the corpus words (see phase 2 notes) and is not used for scoring.
- Nothing here shows that the better boundaries help a downstream task. That is phase 5.

## Reproduce
    python scripts/train_bpe_baseline.py --vocab-size N --out artifacts/bpe_Nk
    python scripts/train_bpe_baseline.py --morphex --vocab-size N --out artifacts/morphex_Nk
    python scripts/score_boundaries.py --gold gold/gold_test.tsv --baseline artifacts/bpe_Nk/tokenizer.json --morphex artifacts/morphex_Nk/tokenizer.json

Tokenizer hashes (first 12 characters of sha256):
BPE 8K 3e15860a93f0, 16K 24f71f5d8c03, 32K ff13c30fe798;
MorpheX 8K 4bd24e12f148, 16K aab5e0dc1b06, 32K 08dca2c79330.
