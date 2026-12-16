"""Adapters between the project tokenizer and XLM-RoBERTa."""

import json
from pathlib import Path

import torch

from . import bpe
from .segment import Segmenter

SPECIAL_TOKEN_MAP = {
    "[PAD]": "pad_token_id",
    "[UNK]": "unk_token_id",
    "[CLS]": "bos_token_id",
    "[SEP]": "eos_token_id",
    "[MASK]": "mask_token_id",
}


class HinglishTokenizer:
    def __init__(self, tokenizer, variant="bpe", segmenter_words=None):
        self.tokenizer = tokenizer
        self.variant = variant
        self.segmenter_words = segmenter_words
        self.ids = tokenizer.ids

    def encode(self, text, max_length):
        if max_length < 2:
            raise ValueError("max_length must leave room for CLS and SEP tokens")
        tokens = self.tokenizer.tokenize(text)
        ids = [self.ids["[CLS]"]]
        ids.extend(self.ids.get(token, self.ids[bpe.UNK]) for token in tokens)
        ids.append(self.ids["[SEP]"])
        return ids[:max_length - 1] + [self.ids["[SEP]"]] if len(ids) > max_length else ids

    def save(self, path):
        data = self.tokenizer.to_dict()
        data["variant"] = self.variant
        if self.segmenter_words is not None:
            data["segmenter_words"] = sorted(self.segmenter_words)
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        variant = data.get("variant", "bpe")
        segmenter_words = data.get("segmenter_words")
        if variant == "morphex":
            if segmenter_words is None:
                raise ValueError("MorpheX tokenizer file is missing segmenter_words")
            segment = Segmenter({word: 3 for word in segmenter_words})
        else:
            segment = bpe.whole_word
        tokenizer = bpe.Tokenizer(data["vocab"], data["merges"], segment)
        return cls(tokenizer, variant, segmenter_words)


def initialize_xlmr_vocabulary(model, source_tokenizer, vocabulary):
    """Resize XLM-R and initialize each new vector from its old-tokenizer pieces."""
    if model.config.model_type != "xlm-roberta":
        raise ValueError(f"expected XLM-RoBERTa, got {model.config.model_type!r}")

    old_embeddings = model.get_input_embeddings().weight.detach()
    initial = torch.empty(
        (len(vocabulary), old_embeddings.shape[1]),
        dtype=old_embeddings.dtype,
        device=old_embeddings.device,
    )
    source_special_ids = {
        token: getattr(source_tokenizer, attribute)
        for token, attribute in SPECIAL_TOKEN_MAP.items()
    }
    source_vocab = source_tokenizer.get_vocab()

    for token_id, token in enumerate(vocabulary):
        if token in source_special_ids:
            piece_ids = [source_special_ids[token]]
        else:
            surface = token.removesuffix(bpe.END)
            piece_ids = source_tokenizer.encode(surface, add_special_tokens=False)
            continuation_id = source_vocab.get(surface)
            if continuation_id is not None and continuation_id != source_tokenizer.unk_token_id:
                piece_ids.append(continuation_id)
            piece_ids = list(dict.fromkeys(piece_ids))
            if not piece_ids:
                piece_ids = [source_tokenizer.unk_token_id]
        initial[token_id] = old_embeddings[piece_ids].mean(dim=0)

    model.resize_token_embeddings(len(vocabulary))
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(initial)

    model.config.vocab_size = len(vocabulary)
    model.config.pad_token_id = 0
    model.config.unk_token_id = 1
    model.config.bos_token_id = 2
    model.config.eos_token_id = 3
    model.config.mask_token_id = 4
    model.get_input_embeddings().padding_idx = 0
    model.tie_weights()
    return model


def configure_trainable_parameters(model, unfreeze_last_layers=1, train_mlm_head=True):
    """Train embeddings, the MLM transform, and only the requested final layers."""
    layers = model.roberta.encoder.layer
    if not 0 <= unfreeze_last_layers <= len(layers):
        raise ValueError(
            f"unfreeze_last_layers must be between 0 and {len(layers)}"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    model.get_input_embeddings().weight.requires_grad = True
    if train_mlm_head:
        model.lm_head.dense.requires_grad_(True)
        model.lm_head.layer_norm.requires_grad_(True)
    if unfreeze_last_layers:
        for layer in layers[-unfreeze_last_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return torch.nn.functional.normalize(pooled.float(), dim=1)


def symmetric_contrastive_loss(hinglish, english, temperature=0.05):
    """Cross-entropy in both directions with in-batch examples as negatives."""
    if hinglish.ndim != 2 or english.shape != hinglish.shape:
        raise ValueError("paired embeddings must have identical batch-by-hidden shapes")
    if hinglish.shape[0] < 2:
        raise ValueError("contrastive batches need at least two pairs")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    logits = hinglish @ english.T / temperature
    labels = torch.arange(hinglish.shape[0], device=hinglish.device)
    return (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.T, labels)
    ) / 2


def mask_language_batch(
    input_ids, vocab_size, mask_id=4, probability=0.15, special_ids=(0, 1, 2, 3, 4)
):
    """Apply BERT-style 80/10/10 MLM masking, excluding tokenizer special IDs."""
    special_ids = tuple(special_ids)
    excluded_set = set(special_ids)
    excluded = torch.tensor(special_ids, device=input_ids.device)
    eligible = ~torch.isin(input_ids, excluded)
    selected = (torch.rand(input_ids.shape, device=input_ids.device) < probability) & eligible
    if not selected.any() and eligible.any():
        candidates = eligible.nonzero(as_tuple=False)
        chosen = candidates[torch.randint(len(candidates), (1,), device=input_ids.device)[0]]
        selected[chosen[0], chosen[1]] = True

    labels = input_ids.clone()
    labels[~selected] = -100
    masked_inputs = input_ids.clone()
    replacements = torch.rand(input_ids.shape, device=input_ids.device)
    masked_inputs[selected & replacements.lt(0.8)] = mask_id

    random_mask = selected & replacements.ge(0.8) & replacements.lt(0.9)
    allowed_tokens = torch.tensor(
        [token_id for token_id in range(vocab_size) if token_id not in excluded_set],
        device=input_ids.device,
    )
    random_token_indices = torch.randint(
        len(allowed_tokens), input_ids.shape, device=input_ids.device
    )
    random_tokens = allowed_tokens[random_token_indices]
    masked_inputs[random_mask] = random_tokens[random_mask]
    return masked_inputs, labels


def retrieval_ranks(similarities):
    """Return the 1-based rank of each query's paired candidate."""
    if similarities.ndim != 2 or similarities.shape[0] != similarities.shape[1]:
        raise ValueError("similarities must be a square query-by-candidate matrix")
    order = similarities.argsort(dim=1, descending=True)
    expected = torch.arange(similarities.shape[0], device=similarities.device)
    return (order == expected[:, None]).nonzero(as_tuple=False)[:, 1] + 1


def retrieval_metrics(similarities, k=5):
    """Return one-way paired retrieval Recall@k and mean reciprocal rank."""
    ranks = retrieval_ranks(similarities)
    return {
        f"recall_at_{k}": (ranks <= k).float().mean().item(),
        "mrr": ranks.float().reciprocal().mean().item(),
    }
