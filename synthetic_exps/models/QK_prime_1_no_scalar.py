# Copyright 2022 EleutherAI The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# See ../../licenses/Apache-2.0.txt for the license and warranty disclaimer.
# Modified for the copying experiments; see ../../THIRD_PARTY_NOTICES.md.
"""Prime-period Q/K control with the same backbone and periods as VO."""

import torch

from .VO_1_no_scalar import (
    GPTNoPENewAttention,
    GPTNoPENewLayer,
    GPTVO_1_NoScalarForCausalLM,
)
from .common import merge_heads, split_qkv
from .nope import GPTNoPEAttention


class GPTPrimeQKAttention(GPTNoPENewAttention):
    # The score and value aggregation are ordinary causal attention.
    _attn = GPTNoPEAttention._attn

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                head_mask=None, layer_past=None, use_cache=False,
                output_attentions=False):
        query, key, value = split_qkv(
            self.query_key_value(hidden_states), self.num_attention_heads, self.head_size
        )
        if position_ids is None:
            past_length = 0 if layer_past is None else layer_past[0].size(-2)
            position_ids = torch.arange(
                past_length, past_length + query.size(-2), device=query.device
            ).unsqueeze(0).expand(query.size(0), -1)
        if self.rotary_ndims:
            rope = self._get_rope_embeddings(position_ids, query.device)

            def rotate(tensor):
                rotary = self._apply_rope(tensor[..., :self.rotary_ndims], rope)
                return torch.cat((rotary, tensor[..., self.rotary_ndims:]), dim=-1)

            query, key = rotate(query), rotate(key)
        if layer_past is not None:
            # Cached keys are already rotated; cached values are not.
            key = torch.cat((layer_past[0], key), dim=-2)
            value = torch.cat((layer_past[1], value), dim=-2)
        present = (key, value) if use_cache else None
        output, weights = self._attn(query, key, value, attention_mask, head_mask)
        output = self.dense(merge_heads(output, self.num_attention_heads, self.head_size))
        outputs = (output, present)
        return outputs + (weights,) if output_attentions else outputs


class GPTPrimeQKLayer(GPTNoPENewLayer):
    modified_attention_class = GPTPrimeQKAttention


class GPTPrimeQKForCausalLM(GPTVO_1_NoScalarForCausalLM):
    """Rotate queries and keys instead of values and outputs in Layer 1."""

    layer_class = GPTPrimeQKLayer
