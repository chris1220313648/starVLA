"""Per-forward mask layouts for PIM PI05 joint FlashAttention2 training."""
from dataclasses import dataclass

import torch
from transformers.modeling_flash_attention_utils import _flash_attention_forward, _get_unpad_data, _index_first_axis


@dataclass(frozen=True)
class FlashMaskLayout:
    indices_k: torch.Tensor
    cu_k: torch.Tensor
    max_k: int
    cu_q: torch.Tensor
    max_q: int
    same_queries_and_keys: bool

    def attend(self, q, k, v, *, causal):
        """Run the same FA2 kernel with this batch's saved unpadding indices and lengths."""
        from flash_attn.bert_padding import pad_input

        b, heads, q_len, d = q.shape
        query = q.transpose(1, 2)
        if self.same_queries_and_keys:
            query = _index_first_axis(query, self.indices_k)
        else:
            # Every action query belongs to the unpadded suffix.
            query = query.reshape(-1, heads, d)
        key = _index_first_axis(k.to(q.dtype).transpose(1, 2), self.indices_k)
        value = _index_first_axis(v.to(q.dtype).transpose(1, 2), self.indices_k)
        out = _flash_attention_forward(
            query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), attention_mask=None,
            query_length=q_len, is_causal=causal, dropout=0.0, target_dtype=q.dtype,
            attn_implementation='flash_attention_2', cu_seq_lens_q=self.cu_q, cu_seq_lens_k=self.cu_k,
            max_length_q=self.max_q, max_length_k=self.max_k,
        ).squeeze(0)
        if self.same_queries_and_keys:
            return pad_input(out, self.indices_k, b, q_len).flatten(2)
        return out.reshape(b, q_len, -1)


@dataclass(frozen=True)
class JointFlashMasks:
    prefix: FlashMaskLayout
    action: FlashMaskLayout

    @classmethod
    def from_batch(cls, prefix, suffix_length, *, text_mask=None):
        """Use the public prefix for actions and optionally include answers in text self-attention."""
        batch_size = prefix.shape[0]
        action_keys = torch.cat((prefix, prefix.new_ones((batch_size, suffix_length))), dim=-1)
        prefix_indices, prefix_offsets, max_prefix = _get_unpad_data(prefix if text_mask is None else text_mask)
        action_indices, action_offsets, max_action = _get_unpad_data(action_keys)
        max_prefix = int(max_prefix)
        # With teacher forcing the longest answer and longest public prefix may be in different rows.
        max_action = max_prefix + suffix_length if text_mask is None else int(max_action)
        # Every row contributes exactly suffix_length action queries.
        query_offsets = torch.arange(batch_size + 1, dtype=torch.int32, device=prefix.device) * suffix_length
        return cls(
            prefix=FlashMaskLayout(prefix_indices, prefix_offsets, max_prefix, prefix_offsets, max_prefix,
                                   same_queries_and_keys=True),
            action=FlashMaskLayout(action_indices, action_offsets, max_action,
                                   query_offsets, suffix_length, same_queries_and_keys=False),
        )
