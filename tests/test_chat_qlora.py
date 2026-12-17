import pytest

from scripts.finetune_chat_qlora import (
    SYSTEM_PROMPT,
    encode_example,
    read_jsonl,
    validate_split_separation,
)


class CharacterTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        del tokenize
        rendered = "".join(
            f"<{row['role']}>{row['content']}</{row['role']}>"
            for row in messages
        )
        if add_generation_prompt:
            return rendered + "<assistant>"
        return rendered + "<eos>"

    def __call__(self, text, **kwargs):
        del kwargs
        return {
            "input_ids": [2] * len(text) + [self.eos_token_id],
            "offset_mapping": [(index, index + 1) for index in range(len(text))]
            + [(0, 0)],
        }


def test_chat_encoding_masks_prompt_and_trains_assistant_eos():
    tokenizer = CharacterTokenizer()

    row = encode_example(tokenizer, "mera order?", "Order shipped hai.", 512)
    prompt_text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "mera order?"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    boundary = len(prompt_text)

    assert all(label == -100 for label in row["labels"][:boundary])
    assert all(label != -100 for label in row["labels"][boundary:-1])
    assert row["labels"][-1] == tokenizer.eos_token_id


def test_chat_encoding_rejects_overlength_example():
    with pytest.raises(ValueError, match="exceeding --max-length"):
        encode_example(CharacterTokenizer(), "question", "answer", 4)


def test_jsonl_loader_requires_prompt_and_completion(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt": "order status?", "completion": "share order ID"}\n')

    assert read_jsonl(path) == [
        {"prompt": "order status?", "completion": "share order ID"}
    ]

    path.write_text('{"prompt": "missing completion"}\n')
    with pytest.raises(ValueError, match="completion must be non-empty"):
        read_jsonl(path)


def test_train_validation_rejects_duplicate_prompts():
    train = [{"prompt": "Where is my order?", "completion": "Share the ID."}]
    validation = [{"prompt": "where is MY order?", "completion": "Please share ID."}]

    with pytest.raises(ValueError, match="identical prompts"):
        validate_split_separation(train, validation)
