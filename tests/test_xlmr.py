import hashlib
import json
import pytest
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from types import SimpleNamespace

from morphex import bpe
from morphex.xlmr import (
    HinglishTokenizer,
    configure_trainable_parameters,
    initialize_xlmr_vocabulary,
    symmetric_contrastive_loss,
    mask_language_batch,
    retrieval_metrics,
    retrieval_ranks,
)
from scripts.adapt_xlmr import (
    OriginalTokenizerAdapter,
    extend_finished_run_with_test,
    load_pairs,
    sync_results,
    write_predictions,
)


def test_hinglish_encoder_tokenizer_adds_and_preserves_special_tokens():
    tokenizer = HinglishTokenizer(
        bpe.Tokenizer(
            bpe.SPECIALS + ["h", "i</w>", "hi</w>"],
            [("h", "i</w>")],
            bpe.whole_word,
        )
    )

    assert tokenizer.encode("HI", max_length=8) == [2, 7, 3]
    assert tokenizer.encode("unknown", max_length=2) == [2, 3]


def test_mlm_masking_never_selects_special_tokens():
    input_ids = torch.tensor([[2, 5, 6, 3, 0]])
    masked, labels = mask_language_batch(input_ids, vocab_size=10)

    assert labels[0, 0].item() == -100
    assert labels[0, 3].item() == -100
    assert labels[0, 4].item() == -100
    assert (labels[0, 1:3] != -100).any()
    assert masked[0, 0].item() == 2
    assert masked[0, 3].item() == 3
    assert masked[0, 4].item() == 0


def test_mlm_masking_excludes_nonstandard_special_token_ids():
    input_ids = torch.tensor([[2, 11, 5, 6]])
    masked, labels = mask_language_batch(
        input_ids,
        vocab_size=12,
        mask_id=11,
        probability=1.0,
        special_ids=(0, 1, 2, 3, 11),
    )

    assert labels[0, 0].item() == -100
    assert labels[0, 1].item() == -100
    assert (labels[0, 2:] != -100).all()
    assert masked[0, 0].item() == 2
    assert masked[0, 1].item() == 11


def test_original_tokenizer_adapter_normalizes_and_applies_special_tokens():
    class FakeTokenizer:
        def encode(self, text, **kwargs):
            self.received = (text, kwargs)
            return [0, 7, 2]

    tokenizer = FakeTokenizer()
    adapter = OriginalTokenizerAdapter(tokenizer)

    assert adapter.encode("  HI\u00a0there ", max_length=8) == [0, 7, 2]
    assert tokenizer.received == (
        "hi there",
        {"add_special_tokens": True, "truncation": True, "max_length": 8},
    )


def test_retrieval_metrics_use_diagonal_pair_matches():
    similarities = torch.tensor([
        [0.9, 0.2, 0.1],
        [0.8, 0.7, 0.1],
        [0.1, 0.2, 0.9],
    ])

    metrics = retrieval_metrics(similarities, k=1)
    assert metrics["recall_at_1"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 1) / 3)


def test_retrieval_ranks_are_one_based_per_query():
    similarities = torch.tensor([
        [0.9, 0.2, 0.1],
        [0.8, 0.7, 0.1],
        [0.1, 0.2, 0.9],
    ])

    assert retrieval_ranks(similarities).tolist() == [1, 2, 1]


def test_symmetric_contrastive_loss_prefers_matching_pairs():
    hinglish = torch.eye(3)
    aligned_english = torch.eye(3)
    mismatched_english = aligned_english[[1, 0, 2]]

    aligned = symmetric_contrastive_loss(hinglish, aligned_english)
    mismatched = symmetric_contrastive_loss(hinglish, mismatched_english)

    assert aligned < mismatched
    with pytest.raises(ValueError, match="at least two pairs"):
        symmetric_contrastive_loss(hinglish[:1], aligned_english[:1])


def test_retrieval_pairs_use_shared_hinglish_normalization(tmp_path):
    path = tmp_path / "pairs.parquet"
    pq.write_table(
        pa.table({"hinglish": ["HI\u00a0there"], "english": ["Good MORNING"]}),
        path,
    )

    assert load_pairs(path) == [("hi there", "good morning")]


def test_vocabulary_initialization_averages_source_subword_vectors():
    from transformers import XLMRobertaConfig, XLMRobertaForMaskedLM

    config = XLMRobertaConfig(
        vocab_size=8, hidden_size=4, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=8,
    )
    model = XLMRobertaForMaskedLM(config)
    input_embedding = model.roberta.embeddings.word_embeddings
    original = input_embedding.weight.detach().clone()

    class SourceTokenizer:
        pad_token_id = 0
        unk_token_id = 1
        bos_token_id = 2
        eos_token_id = 3
        mask_token_id = 4

        def get_vocab(self):
            return {"ab": 7}

        def encode(self, text, add_special_tokens=False):
            del text, add_special_tokens
            return [5, 6]

    initialize_xlmr_vocabulary(model, SourceTokenizer(), bpe.SPECIALS + ["ab</w>"])

    expected = original[[5, 6, 7]].mean(dim=0)
    input_embedding = model.roberta.embeddings.word_embeddings
    output_embedding = model.lm_head.decoder
    assert torch.allclose(input_embedding.weight[5], expected)
    assert input_embedding.weight.data_ptr() == output_embedding.weight.data_ptr()


def test_only_selected_final_encoder_layer_is_unfrozen():
    from transformers import XLMRobertaConfig, XLMRobertaForMaskedLM

    config = XLMRobertaConfig(
        vocab_size=8, hidden_size=4, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=8,
    )
    model = XLMRobertaForMaskedLM(config)

    trainable_count = configure_trainable_parameters(model, unfreeze_last_layers=1)
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }

    assert trainable_count > 0
    assert model.roberta.embeddings.word_embeddings.weight.requires_grad
    assert "roberta.encoder.layer.0.attention.self.query.weight" not in trainable_names
    assert "roberta.encoder.layer.1.attention.self.query.weight" in trainable_names
    assert model.lm_head.dense.weight.requires_grad
    with pytest.raises(ValueError, match="between 0 and 2"):
        configure_trainable_parameters(model, unfreeze_last_layers=3)


def test_contrastive_parameter_setup_freezes_mlm_transform():
    from transformers import XLMRobertaConfig, XLMRobertaForMaskedLM

    config = XLMRobertaConfig(
        vocab_size=8, hidden_size=4, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=8,
    )
    model = XLMRobertaForMaskedLM(config)

    configure_trainable_parameters(model, train_mlm_head=False)

    assert model.roberta.embeddings.word_embeddings.weight.requires_grad
    assert not model.lm_head.dense.weight.requires_grad
    assert not model.lm_head.layer_norm.weight.requires_grad


def test_result_export_copies_metrics_and_text_free_predictions(tmp_path):
    output_dir = tmp_path / "checkpoint-run"
    output_dir.mkdir()
    (output_dir / "metrics.json").write_text(
        '{"config_hash":"abc"}', encoding="utf-8"
    )
    write_predictions(
        output_dir / "predictions.csv",
        [{
            "split": "val",
            "row_index": 0,
            "gold_label": 0,
            "predicted_label": 1,
            "confidence": "0.75",
            "rank": 2,
        }],
    )

    sync_results(output_dir, tmp_path / "results", "run-42")
    result_dir = tmp_path / "results" / "run-42"

    assert (result_dir / "metrics.json").read_text(encoding="utf-8") == (
        '{"config_hash":"abc"}'
    )
    predictions = (result_dir / "predictions.csv").read_text(encoding="utf-8")
    assert "row_index,gold_label,predicted_label,confidence,rank" in predictions
    assert "text" not in predictions
    assert "hi there" not in predictions


def test_final_test_extension_records_test_split_hash(tmp_path, monkeypatch):
    import transformers
    import scripts.adapt_xlmr as adaptation

    class FakeEncoder:
        def to(self, device):
            del device
            return self

    class FakeModel:
        def __init__(self):
            self.base_model = FakeEncoder()

        @classmethod
        def from_pretrained(cls, path):
            del path
            return cls()

        def to(self, device):
            del device
            return self

    monkeypatch.setattr(transformers, "XLMRobertaForMaskedLM", FakeModel)
    monkeypatch.setattr(adaptation, "load_pairs", lambda path: [("hi", "hello")])
    monkeypatch.setattr(
        adaptation, "evaluate_retrieval",
        lambda *args, **kwargs: {"recall_at_5": 1.0, "mrr": 1.0},
    )
    monkeypatch.setattr(
        adaptation, "evaluate_retrieval_with_predictions",
        lambda *args, **kwargs: ({"recall_at_5": 1.0, "mrr": 1.0}, []),
    )
    monkeypatch.setattr(adaptation, "write_predictions", lambda *args: None)
    monkeypatch.setattr(adaptation, "sync_results", lambda *args: None)

    output_dir = tmp_path / "xlmr_seed42"
    output_dir.mkdir()
    semantics_dir = tmp_path / "semantics"
    semantics_dir.mkdir()
    test_file = semantics_dir / "test.parquet"
    test_file.write_bytes(b"frozen test fixture")
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps({
        "config_hash": "config-hash",
        "test_split_included": False,
        "semantics": {"validation": "validation-hash"},
        "retrieval": {"untouched_xlmr": {}, "adapted": {}},
    }), encoding="utf-8")
    args = SimpleNamespace(
        semantics_dir=semantics_dir,
        baseline_metrics=None,
        base_model="model",
        output_dir=output_dir,
        results_dir=tmp_path / "results",
        variant="xlmr",
    )

    extend_finished_run_with_test(
        metrics_path, "config-hash", args, object(), object(),
        SimpleNamespace(type="cpu"), 32,
    )

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["semantics"]["test"] == hashlib.sha256(
        test_file.read_bytes()
    ).hexdigest()
