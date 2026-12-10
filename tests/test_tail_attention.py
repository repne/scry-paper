from __future__ import annotations

import copy

import pytest
import torch

from scry.models.tail_attention import (
    TailAttentionCollector,
    build_block_diag_4d_mask,
    build_block_diag_attention_mapping,
    compute_tail_attention_from_hidden,
    discover_qwen35_full_attn_layers,
    renormalize_tail_attention,
)
from tests.conftest import make_tiny_qwen35_lm


def test_tail_attention_forward_and_backward_exact_parity_unpadded() -> None:
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, attn_implementation="eager")
    lm.train()
    full_layers = discover_qwen35_full_attn_layers(lm)
    assert [idx for idx, _ in full_layers] == [3]
    attn_ref = copy.deepcopy(full_layers[0][1])
    attn_ref.train()

    bsz, seq_len, hidden = 2, 24, lm.config.hidden_size
    tail_positions = torch.tensor([[20, 21, 22, 23], [20, 21, 22, 23]], dtype=torch.long)

    torch.manual_seed(123)
    h_base = torch.randn(bsz, seq_len, hidden, dtype=torch.float32)
    pos_ids = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, bsz, seq_len)
    cos, sin = lm.model.rotary_emb(h_base, pos_ids)

    causal = torch.triu(torch.full((seq_len, seq_len), torch.finfo(torch.float32).min), diagonal=1)
    mask_4d = causal.view(1, 1, seq_len, seq_len).expand(bsz, 1, seq_len, seq_len)

    h_ref = h_base.clone().requires_grad_(True)
    _, eager_weights = attn_ref(h_ref, (cos, sin), attention_mask=mask_4d)
    assert eager_weights is not None
    ref_tail = eager_weights[:, :, 20:24, :]

    attn_hidden = copy.deepcopy(full_layers[0][1])
    attn_hidden.train()
    h_hid = h_base.clone().requires_grad_(True)
    a_tail_hid = compute_tail_attention_from_hidden(
        attn_hidden, h_hid, (cos, sin), tail_positions=tail_positions, attention_mask_2d=None
    )

    collector = TailAttentionCollector.attach(lm)
    h_col = h_base.clone().requires_grad_(True)
    collector.begin(tail_positions=tail_positions, attention_mask_2d=None)
    _, _ = full_layers[0][1](h_col, (cos, sin), attention_mask=mask_4d)
    a_tail_col = collector.finish()[0]
    collector.detach()

    torch.testing.assert_close(a_tail_hid, ref_tail, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(a_tail_col, ref_tail, atol=1e-6, rtol=1e-5)

    grad_probe = torch.randn_like(ref_tail)
    (ref_tail * grad_probe).sum().backward()
    (a_tail_hid * grad_probe).sum().backward()
    (a_tail_col * grad_probe).sum().backward()

    torch.testing.assert_close(h_hid.grad, h_ref.grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(h_col.grad, h_ref.grad, atol=1e-5, rtol=1e-4)
    for pname in ("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight"):
        p_ref = dict(attn_ref.named_parameters())[pname]
        p_hid = dict(attn_hidden.named_parameters())[pname]
        p_col = dict(full_layers[0][1].named_parameters())[pname]
        assert p_hid.grad is not None and p_col.grad is not None
        assert p_hid.grad.abs().sum().item() > 0.0
        torch.testing.assert_close(p_hid.grad, p_ref.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(p_col.grad, p_ref.grad, atol=1e-5, rtol=1e-4)


def test_tail_attention_intra_tail_causal_mask_and_padding() -> None:
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, attn_implementation="eager")
    _, attn_mod = discover_qwen35_full_attn_layers(lm)[0]
    bsz, seq_len, hidden = 2, 18, lm.config.hidden_size
    h = torch.randn(bsz, seq_len, hidden)
    pos_ids = torch.arange(seq_len).view(1, 1, -1).expand(3, bsz, seq_len)
    cos, sin = lm.model.rotary_emb(h, pos_ids)

    tail_pos = torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=torch.long)
    attn_mask_2d = torch.ones((bsz, seq_len), dtype=torch.long)
    attn_mask_2d[0, 14:] = 0

    a_tail = compute_tail_attention_from_hidden(
        attn_mod, h, (cos, sin), tail_positions=tail_pos, attention_mask_2d=attn_mask_2d
    )
    assert a_tail.shape == (bsz, lm.config.num_attention_heads, 4, seq_len)
    assert a_tail.dtype == torch.float32

    torch.testing.assert_close(a_tail.sum(dim=-1), torch.ones(bsz, lm.config.num_attention_heads, 4), atol=1e-6, rtol=1e-6)
    for b in range(bsz):
        for r_i in range(4):
            q_abs = int(tail_pos[b, r_i].item())
            if q_abs + 1 < seq_len:
                assert float(a_tail[b, :, r_i, q_abs + 1 :].abs().max().item()) == 0.0
    assert float(a_tail[0, :, :, 14:].abs().max().item()) == 0.0


def test_candidate_span_renormalization_excludes_non_candidate_tokens() -> None:
    bsz, n_heads, r_len, seq_len = 2, 8, 4, 30
    torch.manual_seed(42)
    a_layers = [torch.softmax(torch.randn(bsz, n_heads, r_len, seq_len), dim=-1) for _ in range(6)]

    cand_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    cand_mask[:, 0:5] = True
    cand_mask[:, 7:12] = True
    cand_mask[:, 14:20] = True

    r, _ = renormalize_tail_attention(a_layers, cand_mask)
    assert r.shape == (bsz, 48, seq_len)

    non_cand = ~cand_mask
    for b in range(bsz):
        assert float(r[b, :, non_cand[b]].abs().max().item()) == 0.0
        sums = r[b, :, cand_mask[b]].sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones(48), atol=1e-5, rtol=1e-5)


def test_block_diag_mask_isolates_candidates_and_allows_global_query_tail() -> None:
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, attn_implementation="eager")
    _, attn_mod = discover_qwen35_full_attn_layers(lm)[0]
    attn_mod.eval()

    # Layout: C0=[0..4), <sep>=[4..5), C1=[5..9), <q_sep>+Q+<read_*>=[9..15)
    seq_len, hidden = 15, lm.config.hidden_size
    token_to_cand = torch.tensor([[0, 0, 0, 0, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]], dtype=torch.long)
    query_starts = torch.tensor([9], dtype=torch.long)
    mask_4d = build_block_diag_4d_mask(token_to_cand, query_starts, dtype=torch.float32)

    assert (mask_4d[0, 0, 5:9, 0:5] < -1e30).all()
    assert (mask_4d[0, 0, 7, 5:8] == 0.0).all()
    assert (mask_4d[0, 0, 7, 8] < -1e30).item()
    assert (mask_4d[0, 0, 14, :15] == 0.0).all()
    assert (mask_4d[0, 0, 11, :12] == 0.0).all()
    assert (mask_4d[0, 0, 11, 12:] < -1e30).all()

    # Perturbing C0 must leave C1's hidden state unchanged while shifting the global tail readout.
    torch.manual_seed(99)
    h1 = torch.randn(1, seq_len, hidden)
    h2 = h1.clone()
    h2[0, 0:4, :] += 5.0

    pos_ids = torch.arange(seq_len).view(1, 1, -1).expand(3, 1, seq_len)
    cos, sin = lm.model.rotary_emb(h1, pos_ids)

    with torch.no_grad():
        out1, _ = attn_mod(h1, (cos, sin), attention_mask=mask_4d)
        out2, _ = attn_mod(h2, (cos, sin), attention_mask=mask_4d)

    torch.testing.assert_close(out1[0, 5:9], out2[0, 5:9], atol=1e-6, rtol=1e-6)
    assert float((out1[0, 11:15] - out2[0, 11:15]).abs().max().item()) > 1e-3

    am_2d = torch.ones((1, seq_len), dtype=torch.long)
    mapping = build_block_diag_attention_mapping(
        token_to_cand=token_to_cand,
        query_starts=query_starts,
        attention_mask_2d=am_2d,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    assert "full_attention" in mapping and "linear_attention" in mapping
    assert mapping["linear_attention"] is am_2d
