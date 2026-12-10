from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM


class MockOffsetTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.added_tokens_decoder: Dict[int, str] = {}
        self._word_to_id: Dict[str, int] = {}

    def _tok_id(self, word: str) -> int:
        low = word.lower()
        if low not in self._word_to_id:
            h = sum((i + 1) * ord(ch) for i, ch in enumerate(low))
            self._word_to_id[low] = 2 + (h % (self.vocab_size - 10))
        return self._word_to_id[low]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        return [self._tok_id(m.group(0)) for m in re.finditer(r"\S+", text)]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        del add_special_tokens
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for m in re.finditer(r"\S+", text):
            ids.append(self._tok_id(m.group(0)))
            offsets.append((m.start(), m.end()))
        if truncation and max_length is not None:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        out: Dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def make_tiny_qwen35_lm(
    num_hidden_layers: int = 24,
    full_attn_every: int = 4,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 256,
    attn_implementation: str = "eager",
    seed: int = 7,
) -> Qwen3_5ForCausalLM:
    """Instantiate a tiny 3:1 GDN/FullAttn Qwen3.5 model on CPU without network access."""
    torch.manual_seed(seed)
    layer_types = [
        "full_attention" if ((i + 1) % full_attn_every == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    ]
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
        tie_word_embeddings=True,
        attn_output_gate=True,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    cfg._attn_implementation = attn_implementation
    lm = Qwen3_5ForCausalLM(cfg)
    lm.eval()
    return lm


def make_synthetic_k20_pool(
    item_id: str = "syn_0",
    dropout_mode: str = "full",
    k: int = 20,
    n_hops: int = 2,
) -> Dict[str, Any]:
    candidates: List[Dict[str, Any]] = []
    bridge_ent = "Zorblax"
    final_ans = "Kryptonopolis"

    for i in range(k):
        title = f"Doc{i}"
        if i == 0:
            text = f"The founder of AlphaLab moved directly to {bridge_ent} in 1994."
        elif i == 1:
            text = f"{bridge_ent} is the regional capital of {final_ans} province."
        elif i == 2 and n_hops >= 3:
            text = f"{final_ans} sits beside Lake Vespera in northern Aurelia."
        else:
            text = f"Distractor passage {i} mentions ordinary topic alpha beta gamma {i}."
        formatted = f"{title}: {text}"
        candidates.append(
            {
                "cid": f"{item_id}_c{i}",
                "title": title,
                "text": text,
                "formatted": formatted,
                "is_gold": False,
                "hop_idx": None,
            }
        )

    gold_indices: List[int] = []
    gold_hop_order: List[int] = []
    sufficient = 0

    if dropout_mode == "full":
        gold_hop_order = list(range(n_hops))
        gold_indices = sorted(gold_hop_order)
        sufficient = 1
    elif dropout_mode == "drop_1_hop":
        gold_hop_order = [0]
        gold_indices = [0]
        candidates[1]["text"] = "Backfilled hard BM25 distractor passage without answer."
        candidates[1]["formatted"] = f"{candidates[1]['title']}: {candidates[1]['text']}"
        sufficient = 0
    elif dropout_mode == "drop_all_gold":
        for gi in range(n_hops):
            candidates[gi]["text"] = f"Backfilled hard BM25 distractor replacing gold {gi}."
            candidates[gi]["formatted"] = f"{candidates[gi]['title']}: {candidates[gi]['text']}"
        gold_hop_order = []
        gold_indices = []
        sufficient = 0
    elif dropout_mode == "1hop_pos":
        n_hops = 1
        gold_hop_order = [0]
        gold_indices = [0]
        sufficient = 1
    elif dropout_mode == "1hop_neg":
        n_hops = 1
        candidates[0]["text"] = "Backfilled 1-hop negative distractor."
        candidates[0]["formatted"] = f"{candidates[0]['title']}: {candidates[0]['text']}"
        gold_hop_order = []
        gold_indices = []
        sufficient = 0
    else:
        raise ValueError(f"Unknown dropout_mode={dropout_mode}")

    for hop_i, ci in enumerate(gold_hop_order):
        candidates[ci]["is_gold"] = True
        candidates[ci]["hop_idx"] = hop_i

    bridge_spans: List[Dict[str, Any]] = []
    if 0 in gold_indices:
        fmt0 = candidates[0]["formatted"]
        cs = fmt0.find(bridge_ent)
        if cs >= 0:
            bridge_spans.append(
                {
                    "cand_idx": 0,
                    "hop_idx": 0,
                    "answer": bridge_ent,
                    "char_start": cs,
                    "char_end": cs + len(bridge_ent),
                    "target_terms": [bridge_ent.lower()],
                }
            )

    return {
        "item_id": item_id,
        "dataset": "synthetic",
        "question": "Where is the province containing the city where the founder of AlphaLab moved?",
        "answer": final_ans,
        "aliases": [final_ans],
        "n_hops": n_hops,
        "candidates": candidates,
        "gold_indices": gold_indices,
        "gold_hop_order": gold_hop_order,
        "sufficient": sufficient,
        "dropout_mode": dropout_mode,
        "bridge_answers": [bridge_ent] if n_hops >= 2 else [],
        "bridge_spans": bridge_spans,
        "meta": {"title_disjoint_hotpot": True},
    }
