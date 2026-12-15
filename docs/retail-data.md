# Retail domain: data choice

Checked 15 Dec 2026 from the dataset pages. Not yet downloaded or inspected.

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

## Risks
- The main set is LLM-written, so it is likely cleaner than real chats and may contain
  near-copies across splits. `scripts/inspect_retail.py` checks both before any training.
- 13 intents and under 3K rows make small differences noisy. Report several seeds.
