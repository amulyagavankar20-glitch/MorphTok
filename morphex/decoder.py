"""Decoder-tokenizer and lightweight LoRA helpers for W4/W5."""

import json
import re
import time
from pathlib import Path

import torch
from torch import nn

from . import bpe
from .segment import Segmenter
from .tools import TOOLS
from .xlmr import HinglishTokenizer


CHAT_TOKEN_PATTERN = re.compile(r"<\|[^<>]+\|>")
BASE_SPECIAL_MAP = {
    "[PAD]": "pad_token_id",
    "[UNK]": "unk_token_id",
    "[CLS]": "bos_token_id",
    "[SEP]": "eos_token_id",
    "[MASK]": "mask_token_id",
}
TOOLCALL_REQUIRED_CHARACTERS = "{}\":,_0123456789"
LORA_TARGET_NAMES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}
SYSTEM_PROMPT = (
    "You are a retail-tool router. Read the user message and return exactly one "
    "compact JSON object with no prose or markdown. Use action tool_call when a "
    "tool can be called, clarify when required information is missing, and refuse "
    "for out-of-domain requests. Tool-call arguments must be lowercase-canonical. "
    "Available tools and argument rules: "
    + json.dumps(TOOLS, sort_keys=True, separators=(",", ":"))
    + ". Output contract: tool_call has action, tool, and args; clarify has action, "
    "tool, and missing; refuse has only action."
)


def _token_id(tokenizer, token, fallback=None):
    value = tokenizer.convert_tokens_to_ids(token)
    if value is None or value == tokenizer.unk_token_id and token != tokenizer.unk_token:
        value = fallback
    return value


class DecoderTokenizer:
    """Wrap a project BPE tokenizer while preserving source-model special tokens."""

    def __init__(self, base_tokenizer, variant, special_tokens, source_special_ids):
        if variant not in {"bpe", "morphex"}:
            raise ValueError(f"unsupported decoder tokenizer variant: {variant}")
        self.base_tokenizer = base_tokenizer
        self.variant = variant
        self.vocab = list(base_tokenizer.vocab)
        self.special_tokens = list(dict.fromkeys(special_tokens))
        for token in self.special_tokens:
            if token not in base_tokenizer.ids:
                self.vocab.append(token)
        self.ids = {token: index for index, token in enumerate(self.vocab)}
        self.special_ids = {
            token: self.ids[token]
            for token in self.special_tokens
            if token in self.ids
        }
        self.source_special_ids = dict(source_special_ids)
        self.special_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in
                           sorted(self.special_ids, key=len, reverse=True)) + ")"
        )
        self.unk_token_id = self.ids[bpe.UNK]
        self.pad_token_id = self.ids["[PAD]"]
        self.bos_token_id = self.ids["[CLS]"]
        self.eos_token_id = self.ids["[SEP]"]
        self.source_eos_token = self.source_special_ids.get("eos_token")
        if self.source_eos_token in self.special_ids:
            self.eos_token_id = self.special_ids[self.source_eos_token]

    @classmethod
    def from_hinglish(cls, tokenizer_path, source_tokenizer):
        hinglish = HinglishTokenizer.load(tokenizer_path)
        if hinglish.variant not in {"bpe", "morphex"}:
            raise ValueError(f"unsupported tokenizer file variant: {hinglish.variant}")
        source_special_tokens = list(
            token for token in getattr(source_tokenizer, "all_special_tokens", [])
            if token
        )
        template = getattr(source_tokenizer, "chat_template", None) or ""
        source_special_tokens.extend(CHAT_TOKEN_PATTERN.findall(template))
        source_special_tokens = list(dict.fromkeys(source_special_tokens))
        special_tokens = list(dict.fromkeys(bpe.SPECIALS + source_special_tokens))

        source_special_ids = {}
        for token in source_special_tokens:
            token_id = _token_id(source_tokenizer, token)
            if token_id is None:
                raise ValueError(
                    f"chat/special token {token!r} has no source-model token id"
                )
            source_special_ids[token] = token_id
        fallback = getattr(source_tokenizer, "eos_token_id", None)
        if fallback is None:
            fallback = getattr(source_tokenizer, "unk_token_id", None)
        for token, attribute in BASE_SPECIAL_MAP.items():
            token_id = getattr(source_tokenizer, attribute, None)
            if token_id is None:
                token_id = fallback
            if token_id is not None:
                source_special_ids[token] = token_id

        result = cls(
            hinglish.tokenizer,
            hinglish.variant,
            special_tokens,
            source_special_ids,
        )
        result.segmenter_words = hinglish.segmenter_words
        result.source_special_tokens = list(dict.fromkeys(special_tokens))
        result.source_eos_token = getattr(source_tokenizer, "eos_token", None)
        if result.source_eos_token in result.special_ids:
            result.eos_token_id = result.special_ids[result.source_eos_token]
        return result

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        variant = data["variant"]
        segmenter_words = data.get("segmenter_words")
        if variant == "morphex":
            if segmenter_words is None:
                raise ValueError("MorpheX decoder tokenizer is missing segmenter_words")
            segment = Segmenter({word: 3 for word in segmenter_words})
        else:
            segment = bpe.whole_word
        base = bpe.Tokenizer(data["base_vocab"], data["merges"], segment)
        result = cls(base, variant, data["special_tokens"], data["source_special_ids"])
        result.segmenter_words = segmenter_words
        result.source_special_tokens = data["source_special_tokens"]
        result.source_eos_token = data.get("source_eos_token")
        if result.source_eos_token and result.source_eos_token not in result.special_ids:
            raise ValueError("decoder tokenizer is missing its source EOS special token")
        if result.source_eos_token in result.special_ids:
            result.eos_token_id = result.special_ids[result.source_eos_token]
        return result

    def save(self, path):
        payload = {
            "variant": self.variant,
            "base_vocab": self.base_tokenizer.vocab,
            "merges": self.base_tokenizer.merges,
            "segmenter_words": self.segmenter_words,
            "special_tokens": self.special_tokens,
            "source_special_tokens": self.source_special_tokens,
            "source_special_ids": self.source_special_ids,
            "source_eos_token": self.source_eos_token,
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, add_special_tokens=False):
        result = []
        for part in self.special_pattern.split(text):
            if not part:
                continue
            special_id = self.special_ids.get(part)
            if special_id is not None:
                result.append(special_id)
            else:
                result.extend(
                    self.ids.get(token, self.unk_token_id)
                    for token in self.base_tokenizer.tokenize(part)
                )
        if add_special_tokens:
            result.append(self.eos_token_id)
        return result

    def decode(self, token_ids, skip_special_tokens=True):
        output = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"token id is outside the vocabulary: {token_id}")
            token = self.vocab[token_id]
            if token_id in self.special_ids.values():
                if not skip_special_tokens:
                    output.append(token)
                continue
            output.append(token.removesuffix(bpe.END))
        return "".join(output)

    def unknown_rate(self, text):
        token_ids = self.encode(text)
        if not token_ids:
            return 0.0
        return sum(token_id == self.unk_token_id for token_id in token_ids) / len(token_ids)


def validate_toolcall_tokenizer(tokenizer, train_path):
    lexical_tokens = [
        token for token in tokenizer.base_tokenizer.vocab
        if token not in bpe.SPECIALS
    ]
    missing = [
        character for character in TOOLCALL_REQUIRED_CHARACTERS
        if not any(character in token.removesuffix(bpe.END) for token in lexical_tokens)
    ]
    if missing:
        raise ValueError(
            "decoder vocabulary is missing required tool-call characters: "
            + ", ".join(repr(character) for character in missing)
        )
    prompt_unknown_rate = tokenizer.unknown_rate(SYSTEM_PROMPT)
    if prompt_unknown_rate:
        raise ValueError(
            f"decoder vocabulary has system-prompt unknown rate {prompt_unknown_rate:.6%}"
        )

    rows = 0
    unknown = 0
    total = 0
    for line_number, line in enumerate(
        Path(train_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        target = row.get("target")
        if not isinstance(target, str):
            raise ValueError(f"{train_path}:{line_number} has no string target")
        ids = tokenizer.encode(target)
        rows += 1
        total += len(ids)
        unknown += sum(token_id == tokenizer.unk_token_id for token_id in ids)
    if not rows:
        raise ValueError(f"no training targets found in {train_path}")
    if not total:
        raise ValueError(f"training targets contain no tokens in {train_path}")
    rate = unknown / total
    if rate > 0:
        raise ValueError(f"tool-call training-target unknown rate is {rate:.6%}")
    return {"target_rows": rows, "unknown_tokens": unknown, "unknown_rate": rate}


def format_toolcall_prompt(source_tokenizer, prompt):
    if not getattr(source_tokenizer, "chat_template", None):
        raise ValueError("the source tokenizer must define a chat template")
    return source_tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def encode_decoder_text(tokenizer, text):
    if isinstance(tokenizer, DecoderTokenizer):
        return tokenizer.encode(text)
    return tokenizer.encode(text, add_special_tokens=False)


def decode_decoder_tokens(tokenizer, token_ids):
    if isinstance(tokenizer, DecoderTokenizer):
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def generate_toolcall_output(
    model,
    source_tokenizer,
    decoder_tokenizer,
    prompt,
    device,
    max_new_tokens=128,
    return_details=False,
):
    formatted = format_toolcall_prompt(source_tokenizer, prompt)
    input_ids_list = encode_decoder_text(decoder_tokenizer, formatted)
    if not input_ids_list:
        raise ValueError("chat template produced an empty model input")
    maximum = getattr(model.config, "max_position_embeddings", None)
    if maximum is not None and len(input_ids_list) + max_new_tokens > maximum:
        raise ValueError(
            "chat prompt plus max_new_tokens exceeds model max_position_embeddings"
        )
    input_ids = torch.tensor(input_ids_list, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=decoder_tokenizer.eos_token_id,
            pad_token_id=decoder_tokenizer.pad_token_id,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    generated_ids = generated[0, input_ids.shape[1]:].tolist()
    text = decode_decoder_tokens(decoder_tokenizer, generated_ids).strip()
    if return_details:
        return text, len(input_ids_list), len(generated_ids), elapsed
    return text


def initialize_decoder_vocabulary(model, source_tokenizer, tokenizer):
    """Mean-initialize both resized matrices, copying every special row exactly."""
    old_input = model.get_input_embeddings().weight.detach().clone()
    output_module = model.get_output_embeddings()
    if output_module is None or not hasattr(output_module, "weight"):
        raise ValueError("causal LM has no resizable output embedding matrix")
    old_output = output_module.weight.detach().clone()
    old_bias = getattr(output_module, "bias", None)
    old_bias = old_bias.detach().clone() if old_bias is not None else None
    vocab_size = len(tokenizer)
    input_rows = torch.empty(
        (vocab_size, old_input.shape[1]), dtype=old_input.dtype, device=old_input.device
    )
    output_rows = torch.empty(
        (vocab_size, old_output.shape[1]),
        dtype=old_output.dtype,
        device=old_output.device,
    )
    output_bias = None
    if old_bias is not None:
        output_bias = torch.empty(
            (vocab_size,), dtype=old_bias.dtype, device=old_bias.device
        )

    for token_id, token in enumerate(tokenizer.vocab):
        source_id = tokenizer.source_special_ids.get(token)
        if source_id is None:
            surface = token.removesuffix(bpe.END)
            source_ids = source_tokenizer.encode(surface, add_special_tokens=False)
            if not source_ids:
                source_id = getattr(source_tokenizer, "unk_token_id", None)
                if source_id is None:
                    source_id = getattr(source_tokenizer, "eos_token_id", None)
                if source_id is None:
                    raise ValueError(f"source tokenizer cannot initialize {token!r}")
                source_ids = [source_id]
        else:
            source_ids = [source_id]
        if max(source_ids) >= old_input.shape[0] or max(source_ids) >= old_output.shape[0]:
            raise ValueError(f"source tokenizer id is out of model range for {token!r}")
        input_rows[token_id] = old_input[source_ids].mean(dim=0)
        output_rows[token_id] = old_output[source_ids].mean(dim=0)
        if output_bias is not None:
            output_bias[token_id] = old_bias[source_ids].mean()

    model.config.tie_word_embeddings = False
    model.resize_token_embeddings(vocab_size)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(input_rows)
        output_module = model.get_output_embeddings()
        if output_module.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
            output_module = nn.Linear(
                output_rows.shape[1],
                vocab_size,
                bias=output_bias is not None,
                device=output_rows.device,
                dtype=output_rows.dtype,
            )
            model.set_output_embeddings(output_module)
        output_module.weight.copy_(output_rows)
        if output_bias is not None:
            output_module.bias.copy_(output_bias)
    model.config.tie_word_embeddings = False
    model.config.vocab_size = vocab_size
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.get_input_embeddings().padding_idx = tokenizer.pad_token_id
    if model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
        raise RuntimeError("decoder output head is still tied after vocabulary transplant")
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.bos_token_id = tokenizer.bos_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
    return model


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        if not hasattr(base_layer, "in_features") or not hasattr(base_layer, "out_features"):
            raise TypeError("LoRA target must expose in_features and out_features")
        self.base_layer = base_layer
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        adapter_device = base_layer.weight.device
        self.lora_A.to(device=adapter_device, dtype=torch.float32)
        self.lora_B.to(device=adapter_device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, inputs):
        base_output = self.base_layer(inputs)
        adapter_inputs = self.dropout(inputs.to(dtype=self.lora_A.weight.dtype))
        adapter_output = self.lora_B(self.lora_A(adapter_inputs)) * self.scaling
        return base_output + adapter_output.to(dtype=base_output.dtype)


def prepare_lora_model(model, rank=16, alpha=32, dropout=0.05):
    """Freeze the base, wrap attention/MLP projections, then train embeddings/head."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    matches = []

    def visit(parent, prefix=""):
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if name in LORA_TARGET_NAMES and hasattr(child, "in_features"):
                setattr(parent, name, LoRALinear(child, rank, alpha, dropout))
                matches.append(full_name)
            else:
                visit(child, full_name)

    visit(model)
    if not matches:
        raise ValueError("no supported attention or MLP projection modules found for LoRA")
    model.get_input_embeddings().weight.requires_grad_(True)
    output_module = model.get_output_embeddings()
    if output_module is None or not hasattr(output_module, "weight"):
        raise ValueError("causal LM has no trainable output embedding matrix")
    output_module.weight.requires_grad_(True)
    return matches


def trainable_state_dict(model):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state_dict(model, state):
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(parameters) != set(state):
        missing = sorted(set(parameters) - set(state))
        extra = sorted(set(state) - set(parameters))
        raise ValueError(f"trainable-state mismatch; missing={missing[:3]}, extra={extra[:3]}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))
