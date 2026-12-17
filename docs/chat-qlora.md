# Chat-model QLoRA run

`scripts/finetune_chat_qlora.py` fine-tunes a Qwen2.5-1.5B-Instruct adapter with
4-bit NF4 QLoRA. Full training is Colab-only. The default model revision is pinned;
the [model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) declares
Apache-2.0. Check the model and dataset licences before use.

## Prepare data

Create separate UTF-8 JSONL files on Drive, one JSON object per line:

```json
{"prompt":"<customer message>","completion":"<assistant reply>"}
```

Use about 2,000 synthetic training examples, with roughly 10% reviewed by a
person, and a separate validation split. The script applies the model's chat
template and trains loss on assistant completion tokens only. Identical prompts
across training and validation are rejected. There is deliberately no test-file
argument: keep the frozen/human test set out of training and model selection.
Do not use AI to write the human retail test messages. Avoid real customer
identifiers and payment data.

## Run on Colab

Use a T4 runtime, mount Drive, clone the latest repository revision, and place
the two JSONL files in a private Drive folder. Install the pinned training
dependencies and run:

```python
%cd /content/MorphTok
!python -m pip install -r requirements-colab-chat.txt
!python scripts/finetune_chat_qlora.py \
  --train-file /content/drive/MyDrive/MorpheX/chat-data/train.jsonl \
  --validation-file /content/drive/MyDrive/MorpheX/chat-data/validation.jsonl \
  --output-dir /content/drive/MyDrive/MorpheX/artifacts/chat-qlora/qwen2.5-1.5b-seed42 \
  --epochs 3 \
  --max-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --seed 42
```

The script requires CUDA, records the data hashes and training configuration,
checks that resumed runs use the same inputs/settings, and resumes the latest
checkpoint in the output directory. Completed output contains the LoRA adapter,
tokenizer, configuration, and train/validation metrics. It does not evaluate or
save predictions from the test set. Use a new output directory for a fresh run.

If Colab disconnects, rerun the same command with the same files and arguments.
The best checkpoint is selected by validation loss; this is a training smoke
procedure, not evidence that the assistant is safe or ready for deployment.
