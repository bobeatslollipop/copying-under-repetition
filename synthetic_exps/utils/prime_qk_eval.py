"""Memory-bounded teacher-forced evaluation for the prime-period Q/K control."""

from contextlib import nullcontext
import random
from types import MethodType

import numpy as np
import torch

from ..models.QK_prime_1_no_scalar import GPTPrimeQKAttention
from ..models.nope import GPTNoPEAttention
from .data_utils import sample_str


def _chunked_attention(self, query, key, value, attention_mask=None, head_mask=None):
    if self.training:
        raise RuntimeError("Query chunking is evaluation-only")
    query_length, key_length = query.size(-2), key.size(-2)
    columns = torch.arange(key_length, device=query.device)
    outputs = []
    for start in range(0, query_length, self.eval_query_chunk_size):
        stop = min(start + self.eval_query_chunk_size, query_length)
        scores = torch.matmul(query[..., start:stop, :], key.transpose(-2, -1)) * self.norm_factor
        # Align query positions to the right when keys include a cached prefix.
        rows = torch.arange(
            key_length - query_length + start, key_length - query_length + stop,
            device=query.device,
        )
        scores = scores.masked_fill(columns[None, :] > rows[:, None], torch.finfo(scores.dtype).min)
        if attention_mask is not None:
            mask = attention_mask if attention_mask.size(-2) == 1 else attention_mask[..., start:stop, :]
            scores = scores + mask
        weights = torch.softmax(scores / self.attention_temperature, dim=-1).to(value.dtype)
        if head_mask is not None:
            weights = weights * head_mask
        weights = self.attention_dropout(weights)
        outputs.append(torch.matmul(weights, value))
    return torch.cat(outputs, dim=-2), None


def install_chunked_attention(model, chunk_size=1024):
    """Use query blocks in both layers without materializing attention weights."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    attentions = [layer.attention for layer in model.layers]
    if not all(type(attn) in (GPTPrimeQKAttention, GPTNoPEAttention) for attn in attentions):
        raise ValueError("Query chunking requires prime-period Q/K or NoPE attention")
    for attention in attentions:
        attention.eval_query_chunk_size = chunk_size
        attention._attn = MethodType(_chunked_attention, attention)


def count_matches(prediction, target):
    """Return correct character count, whole-payload match, and final EOS match."""
    if len(prediction) != len(target) or len(target) < 2:
        raise ValueError("Expected aligned nonempty payloads followed by one EOS position")
    chars = sum(a == b for a, b in zip(prediction[:-1], target[:-1]))
    return chars, chars == len(target) - 1, prediction[-1] == target[-1]


@torch.inference_mode()
def evaluate_cell(model, tokenizer, *, seed, condition_index, block_parameter, length, samples):
    """Evaluate one length and condition, with one string per forward pass."""
    device = next(model.parameters()).device
    precision = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    chars = payloads = stops = exact = 0
    for sample in range(samples):
        # Keep the archived evaluator's per-example seed derivation so a
        # single-length run samples the same inputs as a full sweep.
        words = np.random.SeedSequence([seed, condition_index, length, sample, 20261107]).generate_state(2)
        np.random.seed(int(words[0]))
        random.seed(int(words[1]))
        text = sample_str(length, 0, L=block_parameter, separate_eoi_eos=True)
        tokens = tokenizer(text).tolist()
        x = torch.tensor([tokens[:-1]], device=device)
        autocast = torch.autocast("cuda", dtype=precision) if device.type == "cuda" else nullcontext()
        with autocast:
            logits = model(x, use_cache=False, output_attentions=False)["logits"]
        colon = length + 2
        prediction = logits[0, colon:].argmax(-1).tolist()
        n_chars, payload, eos = count_matches(prediction, tokens[colon + 1:])
        chars += n_chars
        payloads += payload
        stops += eos
        exact += payload and eos
    return {
        "string_accuracy": exact / samples,
        "character_accuracy": (chars + stops) / (samples * (length + 1)),
        "payload_char_accuracy": chars / (samples * length),
        "payload_exact_accuracy": payloads / samples,
        "eos_accuracy": stops / samples,
    }
