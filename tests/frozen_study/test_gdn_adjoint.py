from __future__ import annotations

import pytest
import torch

from scry.frozen_study.prefill.gdn import (
    causal_conv1d_compat,
    compute_gdn_exact_q_to_p_weights,
    pure_fp32_forward_gdn,
)


@pytest.mark.parametrize(
    "L,H_k,H_v,d_k,d_v",
    [
        (32, 16, 16, 16, 16),
        (64, 8, 16, 32, 32),
        (48, 16, 32, 24, 24),
    ],
)
def test_gdn_adjoint_matches_forward_recurrence(L: int, H_k: int, H_v: int, d_k: int, d_v: int) -> None:
    torch.manual_seed(1234 + L)
    q = torch.randn(L, H_k, d_k)
    k = torch.randn(L, H_k, d_k)
    v = torch.randn(L, H_v, d_v)
    g = -torch.rand(L, H_v) * 0.5
    beta = torch.sigmoid(torch.randn(L, H_v))

    q_positions = [0, L // 3, L - 1]
    out_fwd = pure_fp32_forward_gdn(q, k, v, g, beta)
    c_all, v_norm = compute_gdn_exact_q_to_p_weights(q, k, v, g, beta, q_positions=q_positions)

    assert c_all.shape == (H_v, len(q_positions), L)
    assert v_norm.shape == (H_v, L)

    for qi, qp in enumerate(q_positions):
        if qp + 1 < L:
            assert torch.all(c_all[:, qi, qp + 1 :] == 0.0)
        recon = torch.einsum("hl,lhd->hd", c_all[:, qi, : qp + 1], v[: qp + 1])
        ref = out_fwd[qp]
        rel_err = float((recon - ref).norm() / ref.norm().clamp(min=1e-8))
        assert rel_err < 1e-5, f"Rel error {rel_err} exceeded 1e-5 for q_pos={qp}"


def test_gdn_adjoint_p_indices_slicing() -> None:
    torch.manual_seed(7)
    L, H_k, H_v, d = 24, 4, 8, 16
    q = torch.randn(L, H_k, d)
    k = torch.randn(L, H_k, d)
    v = torch.randn(L, H_v, d)
    g = -torch.rand(L, H_v) * 0.3
    beta = torch.sigmoid(torch.randn(L, H_v))

    p_idx = torch.tensor([2, 5, 7, 11, 15], dtype=torch.long)
    c_full, vn_full = compute_gdn_exact_q_to_p_weights(q, k, v, g, beta, q_positions=[20, 23])
    c_sub, vn_sub = compute_gdn_exact_q_to_p_weights(q, k, v, g, beta, q_positions=[20, 23], p_indices=p_idx)

    assert torch.allclose(c_sub, c_full[:, :, p_idx], atol=1e-7)
    assert torch.allclose(vn_sub, vn_full[:, p_idx], atol=1e-7)


def test_causal_conv1d_compat_matches_full_and_stateful() -> None:
    torch.manual_seed(99)
    C, K, L = 16, 4, 20
    conv = torch.nn.Conv1d(C, C, kernel_size=K, groups=C, bias=True)
    x = torch.randn(1, C, L)

    zero_state = torch.zeros(1, C, K)
    y_full = causal_conv1d_compat(conv, x, conv_state=zero_state, activation="silu")
    y_auto = causal_conv1d_compat(conv, x, conv_state=None, activation="silu")
    assert y_full.shape == (1, C, L)
    assert torch.allclose(y_auto, y_full, atol=1e-5)

    conv_state = x[:, :, 12 - K : 12]
    y_cont = causal_conv1d_compat(conv, x[:, :, 12:], conv_state=conv_state, activation="silu")
    assert torch.allclose(y_cont, y_full[:, :, 12:], atol=1e-5)
