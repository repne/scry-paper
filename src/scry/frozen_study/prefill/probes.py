from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.frozen_study.config import resolve_weight_path, sha256_file
from scry.frozen_study.stats.noninferiority import compute_auroc


def fit_head_logistic(
    x_list: Sequence[torch.Tensor],
    y_list: Sequence[torch.Tensor],
    l2_wd: float = 0.05,
    use_log: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    x_all = torch.cat(list(x_list), dim=0).to(device=device, dtype=torch.float32)
    y_all = torch.cat(list(y_list), dim=0).to(device=device, dtype=torch.float32)
    h_dim = int(x_all.shape[1])
    x_feat = torch.log(x_all.clamp(min=1e-6)) if use_log else x_all
    mean = x_feat.mean(dim=0, keepdim=True)
    std = x_feat.std(dim=0, keepdim=True).clamp(min=1e-4)
    xn = (x_feat - mean) / std

    w = torch.zeros(h_dim, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(-3.0, device=device, dtype=torch.float32, requires_grad=True)
    pos_w = torch.tensor(20.0, device=device, dtype=torch.float32)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = xn @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_all, pos_weight=pos_w) + 0.5 * l2_wd * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return {
        "w": w.detach().cpu(),
        "b": float(b.detach().cpu().item()),
        "mean": mean.squeeze(0).detach().cpu(),
        "std": std.squeeze(0).detach().cpu(),
        "use_log": bool(use_log),
    }


def apply_head_logistic_np(rows_h_l: torch.Tensor, hm: Dict[str, Any]) -> np.ndarray:
    x = rows_h_l.float().T
    if hm.get("use_log", True):
        x = torch.log(x.clamp(min=1e-6))
    mu = hm["mean"] if "mean" in hm else hm["mu"]
    sd = hm["std"] if "std" in hm else hm["sd"]
    xn = (x - mu) / sd
    logits = xn @ hm["w"] + hm["b"]
    return F.softmax(logits, dim=-1).numpy().astype(np.float32)


def fit_head_listnet(
    x_list: Sequence[torch.Tensor],
    y_list: Sequence[torch.Tensor],
    l2_wd: float = 0.05,
    use_log: bool = True,
    steps: int = 250,
    lr: float = 0.08,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    feats: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    gids: List[torch.Tensor] = []
    q_idx = 0
    for xi, yi in zip(x_list, y_list):
        if yi.sum().item() <= 0:
            continue
        f = torch.log(xi.float().clamp(min=1e-7)) if use_log else xi.float()
        feats.append(f)
        p_y = yi.float() / yi.float().sum().clamp(min=1e-8)
        targets.append(p_y)
        gids.append(torch.full((f.shape[0],), q_idx, dtype=torch.long))
        q_idx += 1
    n_q = max(1, q_idx)
    all_f = torch.cat(feats, dim=0)
    mu = all_f.mean(dim=0, keepdim=True)
    sd = all_f.std(dim=0, keepdim=True).clamp(min=1e-4)
    X_flat = ((all_f - mu) / sd).to(device)
    py_flat = torch.cat(targets, dim=0).to(device)
    gid = torch.cat(gids, dim=0).to(device)

    h_dim = int(mu.shape[1])
    w = torch.zeros(h_dim, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad()
        lg = X_flat @ w
        max_per_q = torch.full((n_q,), -1e30, device=device, dtype=torch.float32)
        max_per_q.scatter_reduce_(0, gid, lg.detach(), reduce="amax", include_self=True)
        shifted = lg - max_per_q[gid]
        sum_exp = torch.zeros((n_q,), device=device, dtype=torch.float32)
        sum_exp.index_add_(0, gid, torch.exp(shifted))
        lse = max_per_q + torch.log(sum_exp.clamp(min=1e-30))
        log_p = lg - lse[gid]
        loss = -(py_flat * log_p).sum() / float(n_q) + 0.5 * l2_wd * w.pow(2).sum()
        loss.backward()
        opt.step()

    return {
        "w": w.detach().cpu(),
        "b": torch.tensor(0.0),
        "mu": mu.squeeze(0).cpu(),
        "sd": sd.squeeze(0).cpu(),
        "use_log": bool(use_log),
        "loss_type": "listnet",
    }


def apply_head_model_any(raw_h_l: torch.Tensor, hm: Dict[str, Any]) -> np.ndarray:
    if hm.get("loss_type") == "listnet":
        x = raw_h_l.T.float()
        if hm.get("use_log", True):
            x = torch.log(x.clamp(min=1e-7))
        xn = (x - hm["mu"]) / hm["sd"]
        lg = xn @ hm["w"]
        return F.softmax(lg, dim=-1).numpy().astype(np.float32)
    return apply_head_logistic_np(raw_h_l, hm)


def load_verified_head_weights(
    model_tag: str,
    verify_sha256: bool = True,
) -> Tuple[Dict[str, Any], str]:
    ckpt_p = resolve_weight_path(model_tag, verify_sha256=verify_sha256)
    digest = sha256_file(ckpt_p)
    hm = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    return hm, digest


def cv_l2_ridge_oof(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    groups: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)
    lambdas = np.logspace(-2, 5, 25)
    if groups is not None:
        uniq_g = np.unique(groups)
        g_to_fold = {int(g): idx % n_folds for idx, g in enumerate(uniq_g)}
        fold_ids = np.array([g_to_fold[int(g)] for g in groups], dtype=np.int64)
    else:
        fold_ids = np.arange(n, dtype=np.int64) % n_folds

    for fold in range(n_folds):
        val_mask = fold_ids == fold
        tr_mask = ~val_mask
        X_tr, y_tr = X[tr_mask], y[tr_mask].astype(np.float64)
        X_va = X[val_mask]
        mu = np.nanmean(X_tr, axis=0, keepdims=True)
        sd = np.nanstd(X_tr, axis=0, keepdims=True) + 1e-5
        X_tr_n = np.nan_to_num((X_tr - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        X_va_n = np.nan_to_num((X_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        y_mu = y_tr.mean()
        yc = y_tr - y_mu

        U, d, Vt = np.linalg.svd(X_tr_n, full_matrices=False)
        uty = U.T @ yc
        n_tr = len(yc)
        resid_perp = float(np.sum((yc - U @ uty) ** 2))
        best_lam, best_gcv = 100.0, 1e18
        for lam in lambdas:
            eff_df = 1.0 + float(np.sum(d ** 2 / (d ** 2 + n_tr * lam)))
            if eff_df >= n_tr - 1.0:
                continue
            shrink = (n_tr * lam) / (d ** 2 + n_tr * lam)
            num = (np.sum((shrink * uty) ** 2) + resid_perp) / n_tr
            denom = (1.0 - eff_df / n_tr) ** 2
            gcv = num / denom
            if gcv < best_gcv:
                best_gcv, best_lam = gcv, lam
        w = Vt.T @ ((d / (d ** 2 + n_tr * best_lam)) * uty)
        oof[val_mask] = y_mu + X_va_n @ w

    return oof, compute_auroc(y.astype(int), oof)
