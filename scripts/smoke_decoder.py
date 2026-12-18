"""Run a no-download D0-D3 CPU smoke through both training stages and generation."""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphex import bpe
from morphex.decoder import SYSTEM_PROMPT
from morphex.romanize import normalize_hinglish
from morphex.segment import Segmenter
from morphex.tools import serialize
from scripts.finetune_toolcall import run_stage2
from scripts.generate_toolcall_preds import generate_splits
from scripts.transplant_decoder import run_stage1


CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def _source_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: index for index, token in enumerate(alphabet)}
    vocab["<unk>"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_sep|>"],
        chat_template=CHAT_TEMPLATE,
    )


def _synthetic_rows():
    targets = [
        serialize({
            "action": "tool_call",
            "tool": "track_order",
            "args": {"order_id": "ord012345"},
        }),
        serialize({
            "action": "tool_call",
            "tool": "change_address",
            "args": {"order_id": "ord012345", "pincode": "678901"},
        }),
        serialize({
            "action": "clarify",
            "tool": "start_return",
            "missing": ["reason"],
        }),
        serialize({"action": "refuse"}),
    ]
    prompts = [
        "mera order ord012345 kahan hai",
        "address badalna hai ord012345 ka pincode 678901",
        "order return karna hai",
        "aaj mausam kaisa hai",
    ]
    return [
        {"id": f"synthetic-{index}", "prompt": prompt, "target": target}
        for index, (prompt, target) in enumerate(zip(prompts, targets))
    ]


def _write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_tokenizer_files(directory, texts):
    words = Counter()
    for text in texts:
        words.update(bpe.split_words(normalize_hinglish(text)))
    bpe_tokenizer = bpe.train(words, vocab_size=512, min_frequency=1)
    bpe_data = bpe_tokenizer.to_dict()
    bpe_data["variant"] = "bpe"
    bpe_path = directory / "bpe.json"
    bpe_path.write_text(json.dumps(bpe_data, ensure_ascii=False), encoding="utf-8")

    segmenter = Segmenter(words)
    morphex_tokenizer = bpe.train(
        words, vocab_size=512, min_frequency=1, segment=segmenter
    )
    morphex_data = morphex_tokenizer.to_dict()
    morphex_data["variant"] = "morphex"
    morphex_data["segmenter_words"] = sorted(segmenter.words)
    morphex_path = directory / "morphex.json"
    morphex_path.write_text(
        json.dumps(morphex_data, ensure_ascii=False), encoding="utf-8"
    )
    return bpe_path, morphex_path


def _write_model(directory, tokenizer):
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(directory)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(config)
    model.save_pretrained(directory, safe_serialization=True)


def run_smoke():
    torch.set_num_threads(1)
    rows = _synthetic_rows()
    train_rows = rows * 2
    validation_rows = rows[:2]
    tests = {
        "test_clean": rows[:2],
        "test_realistic": rows[1:3],
        "test_heavy": rows[2:],
    }

    with tempfile.TemporaryDirectory(prefix="morphex-decoder-smoke-") as temporary:
        root = Path(temporary)
        base_model = root / "tiny-qwen"
        source_tokenizer = _source_tokenizer()
        _write_model(base_model, source_tokenizer)

        toolcall_dir = root / "data" / "toolcall"
        train_path = toolcall_dir / "train.jsonl"
        validation_path = toolcall_dir / "validation.jsonl"
        _write_jsonl(train_path, train_rows)
        _write_jsonl(validation_path, validation_rows)
        for split, split_rows in tests.items():
            _write_jsonl(toolcall_dir / f"{split}.jsonl", split_rows)

        corpus_dir = root / "data" / "frozen"
        corpus_dir.mkdir(parents=True)
        corpus_train = corpus_dir / "train.parquet"
        corpus_validation = corpus_dir / "validation.parquet"
        corpus_texts = [row["prompt"] + " " + row["target"] for row in rows]
        pq.write_table(pa.table({"text": corpus_texts * 2}), corpus_train)
        pq.write_table(pa.table({"text": corpus_texts}), corpus_validation)

        tokenizer_texts = [
            SYSTEM_PROMPT,
            *corpus_texts,
            *(row["prompt"] for row in rows),
            *(row["target"] for row in rows),
        ]
        bpe_path, morphex_path = _write_tokenizer_files(root, tokenizer_texts)
        checkpoint_root = root / "artifacts" / "decoder"
        results_root = root / "results"

        for variant in ("d0", "d1", "d2"):
            kwargs = {
                "variant": variant,
                "seed": 42,
                "model_name": str(base_model),
                "revision": "local-smoke",
                "train_file": corpus_train,
                "validation_file": corpus_validation,
                "toolcall_train": train_path,
                "output_root": checkpoint_root,
                "results_dir": results_root / "decoder",
                "token_budget": 48,
                "max_length": 16,
                "sample_rows": 8,
                "checkpoint_every": 1,
            }
            if variant == "d1":
                kwargs["tokenizer_file"] = bpe_path
            elif variant == "d2":
                kwargs["tokenizer_file"] = morphex_path
            metrics = run_stage1(**kwargs)
            assert metrics["optimizer_steps"] == 3
            assert metrics["train_tokens"] == 48

        run_checkpoints = {}
        for variant in ("d0", "d1", "d2", "d3"):
            run_checkpoints[variant] = (
                checkpoint_root / f"{variant}_seed42"
                if variant != "d3"
                else base_model
            )
            metrics = run_stage2(
                variant=variant,
                seed=42,
                model_checkpoint=run_checkpoints[variant],
                model_name=str(base_model),
                revision="local-smoke",
                train_file=train_path,
                validation_file=validation_path,
                output_root=root / "artifacts" / "toolcall",
                results_dir=results_root / "toolcall",
                max_steps=3,
                max_length=2048,
                max_new_tokens=4,
                gradient_accumulation_steps=1,
                eval_every=1,
                checkpoint_every=1,
                quantized=False,
            )
            assert metrics["optimizer_steps"] == 3
            prediction_result = generate_splits(
                variant=variant,
                adapter_dir=root / "artifacts" / "toolcall" / f"{variant}_seed42",
                data_dir=toolcall_dir,
                output_dir=results_root / "toolcall" / f"{variant}_seed42" / "predictions",
                splits=list(tests),
                include_human=False,
                model_checkpoint=run_checkpoints[variant],
                revision="local-smoke",
                max_new_tokens=4,
                quantized=False,
            )
            assert set(prediction_result) == set(tests)
            for split in tests:
                output_path = Path(prediction_result[split]["path"])
                output_rows = [
                    json.loads(line)
                    for line in output_path.read_text(encoding="utf-8").splitlines()
                ]
                assert output_rows
                assert set(output_rows[0]) == {"id", "output"}
        return {
            "stage1_variants": 3,
            "stage2_variants": 4,
            "optimizer_steps_per_stage": 3,
            "generated_splits": list(tests),
            "model_downloads": 0,
        }


if __name__ == "__main__":
    print(json.dumps(run_smoke(), indent=2))
