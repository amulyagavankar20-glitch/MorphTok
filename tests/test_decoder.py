import json

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from morphex import bpe
from morphex.decoder import (
    DecoderTokenizer,
    initialize_decoder_vocabulary,
    prepare_lora_model,
    trainable_state_dict,
    load_trainable_state_dict,
    validate_toolcall_tokenizer,
)
from scripts.aggregate_toolcall import aggregate, paired_bootstrap_difference
from scripts.finetune_toolcall import encode_target_example
from scripts.smoke_decoder import _source_tokenizer
from morphex.tools import serialize


def _decoder_tokenizer(source):
    vocabulary = bpe.SPECIALS + ["a</w>", "b</w>"]
    base = bpe.Tokenizer(vocabulary, [], bpe.whole_word)
    specials = list(dict.fromkeys(bpe.SPECIALS + source.all_special_tokens))
    fallback = source.eos_token_id or source.unk_token_id
    source_ids = {
        token: source.convert_tokens_to_ids(token)
        for token in specials
        if source.convert_tokens_to_ids(token) is not None
    }
    for token, attribute in {
        "[PAD]": "pad_token_id", "[UNK]": "unk_token_id",
        "[CLS]": "bos_token_id", "[SEP]": "eos_token_id",
        "[MASK]": "unk_token_id",
    }.items():
        token_id = getattr(source, attribute, None) or fallback
        if token_id is not None:
            source_ids[token] = token_id
    result = DecoderTokenizer(base, "bpe", specials, source_ids)
    result.segmenter_words = None
    result.source_special_tokens = specials
    result.source_eos_token = source.eos_token
    result.eos_token_id = result.special_ids[source.eos_token]
    return result


def _tiny_model(source):
    config = Qwen2Config(
        vocab_size=len(source),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        bos_token_id=source.bos_token_id,
        eos_token_id=source.eos_token_id,
        pad_token_id=source.pad_token_id,
    )
    return Qwen2ForCausalLM(config)


def test_transplant_means_initialize_both_matrices_and_untie_head():
    source = _source_tokenizer()
    decoder = _decoder_tokenizer(source)
    model = _tiny_model(source)
    with torch.no_grad():
        values = torch.arange(model.get_input_embeddings().weight.numel()).reshape_as(
            model.get_input_embeddings().weight
        )
        model.get_input_embeddings().weight.copy_(values.float())
    old_input = model.get_input_embeddings().weight.detach().clone()
    old_output = model.get_output_embeddings().weight.detach().clone()
    char_id = source.encode("a", add_special_tokens=False)[0]
    im_start_id = source.convert_tokens_to_ids("<|im_start|>")

    initialize_decoder_vocabulary(model, source, decoder)

    new_input = model.get_input_embeddings().weight
    new_output = model.get_output_embeddings().weight
    assert new_input.data_ptr() != new_output.data_ptr()
    assert torch.equal(new_input[decoder.ids["a</w>"]], old_input[char_id])
    assert torch.equal(new_output[decoder.ids["a</w>"]], old_output[char_id])
    assert torch.equal(
        new_input[decoder.ids["<|im_start|>"]], old_input[im_start_id]
    )
    assert torch.equal(
        new_output[decoder.ids["<|im_start|>"]], old_output[im_start_id]
    )


def test_custom_tokenizer_rejects_missing_json_and_digit_symbols(tmp_path):
    decoder = _decoder_tokenizer(_source_tokenizer())
    target_file = tmp_path / "train.jsonl"
    target_file.write_text(
        json.dumps({"target": serialize({"action": "refuse"})}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required tool-call characters"):
        validate_toolcall_tokenizer(decoder, target_file)


def test_toolcall_loss_masks_prompt_and_keeps_only_target_labels():
    source = _source_tokenizer()
    decoder = source
    target = serialize({"action": "refuse"})
    inputs, labels = encode_target_example(
        {"id": "row-a", "prompt": "tell me a joke", "target": target},
        source,
        decoder,
        max_length=2048,
    )
    target_ids = source.encode(target, add_special_tokens=False)
    prompt_length = len(inputs) - len(target_ids)
    assert labels[:prompt_length] == [-100] * prompt_length
    assert labels[prompt_length:] == target_ids
    assert inputs[prompt_length:] == target_ids


def test_lora_adapters_are_trainable_and_round_trip_on_cpu():
    model = _tiny_model(_source_tokenizer())
    modules = prepare_lora_model(model, rank=4, alpha=8, dropout=0)
    assert modules
    trainable = [name for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    assert any("lora_A" in name for name in trainable)
    assert any("lora_B" in name for name in trainable)
    assert model.get_input_embeddings().weight.requires_grad
    assert model.get_output_embeddings().weight.requires_grad
    state = trainable_state_dict(model)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(1)
    load_trainable_state_dict(model, state)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert torch.equal(parameter, state[name])


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_toolcall_aggregation_reports_false_calls_and_paired_ci(tmp_path):
    gold_rows = [
        {
            "id": "call-1",
            "target": serialize({
                "action": "tool_call",
                "tool": "track_order",
                "args": {"order_id": "ord123456"},
            }),
            "noise": "clean",
        },
        {"id": "refuse-1", "target": serialize({"action": "refuse"}), "noise": "clean"},
    ]
    data_dir = tmp_path / "data" / "toolcall"
    splits = ("test_clean", "test_realistic", "test_heavy")
    for split in splits:
        _write_jsonl(data_dir / f"{split}.jsonl", gold_rows)

    results_dir = tmp_path / "results" / "toolcall"
    for variant in ("d0", "d1", "d2", "d3"):
        for seed in (42, 43, 44):
            run_dir = results_dir / f"{variant}_seed{seed}"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.json").write_text(json.dumps({
                "best_validation_exact_match": 0.5,
            }), encoding="utf-8")
            generation = {}
            for split in splits:
                false_call = variant == "d2"
                predictions = [
                    {"id": "call-1", "output": gold_rows[0]["target"]},
                    {
                        "id": "refuse-1",
                        "output": (
                            '{"action":"tool_call","tool":"talk_to_human","args":{}}'
                            if false_call else gold_rows[1]["target"]
                        ),
                    },
                ]
                prediction_dir = run_dir / "predictions"
                _write_jsonl(prediction_dir / f"{split}.jsonl", predictions)
                generation[split] = {
                    "mean_prompt_tokens": 10,
                    "mean_generated_tokens": 5,
                    "mean_latency_seconds": 0.1,
                }
            (run_dir / "generation_metrics.json").write_text(
                json.dumps(generation), encoding="utf-8"
            )

    output = tmp_path / "toolcall-results.md"
    aggregate(results_dir, data_dir, output, iterations=100)
    report = output.read_text(encoding="utf-8")
    assert "False-call rate" in report
    assert "D2 - D1" in report
    assert "Inference cost" in report

    interval = paired_bootstrap_difference([1, 0], [1, 1], iterations=100)
    assert interval["mean"] == -0.5
    assert interval["interpretation"] == "inconclusive"
