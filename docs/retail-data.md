# Retail domain: data choice

Candidate sources checked 15 Dec 2026. The selected Hinglish Retail intent set has since
been downloaded, inspected, and prepared locally under `data/retail/` (ignored by Git).

| Candidate | Language and script | Size | Labels | Origin | Licence | Use |
|---|---|---|---|---|---|---|
| [Hari5115/hinglish-retail-intent-dataset](https://huggingface.co/datasets/Hari5115/hinglish-retail-intent-dataset) | Hinglish, Roman | 2,865 rows (card also says about 2,400 train) | 13 intents | Synthetic: Claude rewrote English seeds; about 10% hand-checked | MIT | **Main train and dev set** |
| [Bitext retail e-commerce](https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset) | English | 44,884 rows | 46 intents, 13 categories, with reply text | Synthetic ("hybrid") | CDLA-Sharing 1.0 (attribution, share-alike) | Reply templates, English-to-Hinglish transfer check |
| [shivamgupta/hinglish-s2s-synthetic-calls](https://huggingface.co/datasets/shivamgupta/hinglish-s2s-synthetic-calls) | Hinglish, Roman transcripts and audio | 1,319 calls | No intent field | Synthetic dialogue and text-to-speech audio | Not decided | Voice sanity check at most, once the licence is settled |
| [Yugrathee28/Hinglish-dataset](https://huggingface.co/datasets/Yugrathee28/Hinglish-dataset) | Hinglish, Roman | 5,000-row sample | 9 comment types, not retail | Real YouTube comments, regex labels | Research only, all rights reserved | Not used |
| AbhiKesarwani complaint model | Hinglish, Roman | 2,080 | 8 intents | Synthetic | Data not released | Not used |

## Plan
1. Train and tune on the Hari5115 set.
2. Write about 100 held-out messages in natural, messy spelling. This is the real test.
3. Add realistic spelling noise learned from the L3Cube-TN pairs, and report both clean and noisy scores.
4. Use Bitext replies as a starting point for the 13 reply templates, translated and edited by hand.
5. Voice: pretrained Whisper, tested on about 50 self-recorded messages.

## Current preparation status

The leakage-filtered Retail splits contain 2,098 train, 208 validation, and 209 test
messages across 13 intents. The test-set generator creates deterministic noisy copies
while retaining each original label and clean text:

| Test input | Rows | Words changed | Character n-gram + logistic-regression accuracy (all train rows / 10 per intent) |
|---|---:|---:|---:|
| Clean | 209 | - | 95.7% / 84.4% |
| Measured noise | 209 | 20.9% | 96.2% / 82.2% |
| Heavy noise | 209 | 44.1% | 91.9% / 78.5% |

The measured change rate comes from 313,057 aligned words in the frozen
L3Cube-TN normalization **training** split: 67,189 changed words (21.46%). The
slightly higher all-data score on the realistic noisy set is a reminder that this small,
synthetically generated test is a robustness probe, not a substitute for the planned
human-written held-out messages or a final model comparison.

Recreate the noise model and test sets with:

```powershell
uv run --python .\.venv\Scripts\python.exe python scripts\learn_noise.py
uv run --python .\.venv\Scripts\python.exe python scripts\make_noisy_test.py
```

## Risks
- The main set is LLM-written, so it is likely cleaner than real chats and may contain
  near-copies across splits. `scripts/inspect_retail.py` checks both before any training.
- 13 intents and under 3K rows make small differences noisy. Report several seeds.
