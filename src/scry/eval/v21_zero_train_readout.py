"""Single-pass zero-training readout adapter (`M0..M9`) evaluated as a negative-result ablation.

Wraps each full-attention layer forward in read-only mode (restoring the original bound method on
`detach()` or context exit) so extra attention readouts reuse the live `q/k/v/norm/RoPE` tensors
without duplicating backbone projections or modifying `hidden_states`. Head 2 sufficiency logits
are evaluated from the hooked baseline attention tensor `r_orig` rather than the adapted variants,
though wrapping full-attention forward execution is not bit-identical to native fused `M0` in BF16
(up to `0.542` max abs `suff_logit` drift in the 3-seed `M9` audit).
"""

from __future__ import annotations

import math
import re
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from scry.models.heads import pool_candidates_top_m
from scry.models.tail_attention import (
    _get_leaf_compiled_flex_attention,
    compute_tail_attention_from_qk,
)
from scry.models.tokens import _tokenize_with_offsets, collate_packed_pools


@dataclass
class ZeroTrainConfig:
    """Hyperparameters selected on `v21_cal_val` for a zero-training readout variant."""

    stage: str = "M0"
    tau_sink: float = 0.05
    use_m1b_tail_temp: bool = False
    lambda_null: float = 0.50
    lambda_qp: float = 0.35
    word_scorer: str = "M3"
    use_m7_qr_bridge: bool = False
    use_m8_neumann: bool = False
    alpha_reg: float = 0.10


def compute_dynamic_eps_c(cand_token_mask: torch.Tensor) -> torch.Tensor:
    """Length-scaled log floor `eps_C(b) = 1e-6 * min(1.0, 2400.0 / N_C(b))` -> `[B]`."""
    n_c = cand_token_mask.sum(dim=-1).clamp(min=1).float()
    return 1e-6 * torch.clamp(2400.0 / n_c, max=1.0)


def compute_m1a_sink_calibrated_r(
    attn_all: torch.Tensor,
    cand_token_mask: torch.Tensor,
    tau_sink: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sink-mass renormalization over candidate tokens (`attn_all`: `[B, M, 4, L]`)."""
    mask_f = cand_token_mask.to(dtype=torch.float32)
    n_c = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    u = mask_f / n_c

    a_qmax = attn_all.float().max(dim=2).values
    a_cand = a_qmax * mask_f.unsqueeze(1)
    alpha = a_cand.sum(dim=-1, keepdim=True)
    s = (1.0 - alpha).clamp(min=0.0)

    ts = float(tau_sink)
    r_sink_cal = (a_cand + ts * s * u.unsqueeze(1)) / (alpha + ts * s + 1e-8)

    eps_c = compute_dynamic_eps_c(cand_token_mask).view(-1, 1, 1)
    ell = torch.log(torch.maximum(r_sink_cal, eps_c))
    return r_sink_cal, ell, alpha.squeeze(-1)


def compute_single_row_sink_log(
    attn_row: torch.Tensor,
    cand_token_mask: torch.Tensor,
    tau_sink: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-query-row sink-mass renormalization (`attn_row`: `[B, M, U, L]` or `[B, M, L]`)."""
    squeeze_u = attn_row.ndim == 3
    attn_4d = attn_row.float().unsqueeze(2) if squeeze_u else attn_row.float()

    mask_f = cand_token_mask.to(dtype=torch.float32)
    n_c = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    u = (mask_f / n_c).view(mask_f.shape[0], 1, 1, mask_f.shape[1])

    a_cand = attn_4d * mask_f.view(mask_f.shape[0], 1, 1, mask_f.shape[1])
    alpha = a_cand.sum(dim=-1, keepdim=True)
    s = (1.0 - alpha).clamp(min=0.0)

    ts = float(tau_sink)
    r_cal = (a_cand + ts * s * u) / (alpha + ts * s + 1e-8)
    eps_c = compute_dynamic_eps_c(cand_token_mask).view(-1, 1, 1, 1)
    ell = torch.log(torch.maximum(r_cal, eps_c))
    if squeeze_u:
        return r_cal.squeeze(2), ell.squeeze(2), alpha.squeeze(-1).squeeze(2)
    return r_cal, ell, alpha.squeeze(-1)


def compute_m2_centered_null_baseline(
    empty_tail_attn: torch.Tensor,
    cand_token_mask: torch.Tensor,
    tau_sink: float = 0.05,
) -> torch.Tensor:
    """Zero-mean centered null baseline over candidate token positions."""
    _, ell_empty, alpha_empty = compute_m1a_sink_calibrated_r(empty_tail_attn, cand_token_mask, tau_sink=tau_sink)
    mask_f64 = cand_token_mask.to(dtype=torch.float64).unsqueeze(1)
    n_c = mask_f64.sum(dim=-1, keepdim=True).clamp(min=1.0)
    ell_64 = ell_empty.to(dtype=torch.float64)
    mean_ic = (ell_64 * mask_f64).sum(dim=-1, keepdim=True) / n_c
    centered = ((ell_64 - mean_ic) * mask_f64).to(dtype=torch.float32)
    return torch.where((alpha_empty > 0.0).unsqueeze(-1), centered, torch.zeros_like(centered))


def group_query_subwords_into_words(
    tokenizer: Any,
    question: str,
    max_query_tokens: int,
) -> Tuple[List[int], List[List[int]]]:
    """Group post-pool query subwords into contiguous alphanumeric word index lists."""
    q_ids, q_offsets = _tokenize_with_offsets(tokenizer, question, max_tokens=max_query_tokens)
    n_tok = len(q_ids)
    if n_tok == 0:
        return [], []

    word_spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", question)]
    if not word_spans:
        return q_ids, [[i] for i in range(n_tok)]

    toks_per_word: List[List[int]] = [[] for _ in word_spans]
    for u, (ts, te) in enumerate(q_offsets):
        if te <= ts:
            continue
        seg = question[ts:te]
        s_eff = ts + (len(seg) - len(seg.lstrip()))
        e_eff = te - (len(seg) - len(seg.rstrip()))
        if e_eff <= s_eff or not any(ch.isalnum() for ch in question[s_eff:e_eff]):
            continue
        best_wi = -1
        best_ov = 0
        for wi, (ws, we, _) in enumerate(word_spans):
            ov = min(e_eff, we) - max(s_eff, ws)
            if ov > best_ov:
                best_ov = ov
                best_wi = wi
        if best_wi >= 0:
            toks_per_word[best_wi].append(u)

    groups: List[List[int]] = [idxs for idxs in toks_per_word if idxs]
    if not groups:
        groups = [[i] for i in range(n_tok)]
    return q_ids, groups


def compute_m3_shrinkage_baseline(
    ell_bar: torch.Tensor,
    ell_empty_qpost: torch.Tensor,
    n0: float = 3.0,
) -> torch.Tensor:
    """Shrinkage-anchored top-2-trimmed column baseline (`ell_bar`: `[M, W, L]`)."""
    w_cnt = int(ell_bar.shape[1])
    k_trim = min(2, w_cnt)
    t2_sum = torch.topk(ell_bar, k=k_trim, dim=1).values.sum(dim=1)
    total_sum = ell_bar.sum(dim=1)
    denom = float(n0) + float(max(w_cnt - 2, 0))
    return (float(n0) * ell_empty_qpost + (total_sum - t2_sum)) / denom


def compute_psi_and_self_idf(
    z_wt: torch.Tensor,
    alpha_bar_w: torch.Tensor,
    cand_spans: Sequence[Tuple[int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-4 log-mean-exp `psi [W, K]`, candidate softmax `p [W, K]`, and entropy weights `omega [W]`."""
    w_cnt = int(z_wt.shape[0])
    k_cnt = len(cand_spans)
    device = z_wt.device
    valid_cand = torch.tensor([(e > s) for s, e in cand_spans], dtype=torch.bool, device=device)
    n_valid = int(valid_cand.sum().item())
    if k_cnt == 0 or w_cnt == 0 or n_valid == 0:
        return (
            torch.full((w_cnt, k_cnt), -1e4, dtype=torch.float32, device=device),
            z_wt.new_zeros((w_cnt, k_cnt)),
            torch.full((w_cnt,), 1.0 / max(1, w_cnt), dtype=torch.float32, device=device),
            valid_cand,
        )

    psi = torch.full((w_cnt, k_cnt), -1e4, dtype=torch.float32, device=device)
    for k_idx, (s, e) in enumerate(cand_spans):
        if e > s:
            seg = z_wt[:, s:e]
            m_eff = min(4, e - s)
            top4 = torch.topk(seg, k=m_eff, dim=-1).values
            psi[:, k_idx] = torch.logsumexp(top4, dim=-1) - math.log(float(max(1, m_eff)))

    psi_masked = psi.masked_fill(~valid_cand.unsqueeze(0), float("-inf"))
    p_wk = F.softmax(psi_masked, dim=-1) * valid_cand.float().unsqueeze(0)
    ent = -(
        torch.where(valid_cand.unsqueeze(0), p_wk * torch.log(p_wk.clamp(min=1e-12)), torch.zeros_like(p_wk))
    ).sum(dim=-1)
    log_k = math.log(float(max(n_valid, 2)))
    omega = alpha_bar_w.float() * torch.clamp(1.0 - ent / log_k, min=0.0)
    w_sum = omega.sum()
    uniform_w = torch.full((w_cnt,), 1.0 / float(w_cnt), dtype=torch.float32, device=device)
    omega_tilde = torch.where(w_sum > 1e-12, omega / (w_sum + 1e-8), uniform_w)
    return psi, p_wk, omega_tilde, valid_cand


def compute_m4_upr_and_delta_comp(
    p_wk: torch.Tensor,
    omega_tilde: torch.Tensor,
    s_1a_cal: torch.Tensor,
    valid_cand: Optional[torch.Tensor] = None,
    eta: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """Query-word mixture scores `S_UPR [K]` and pairwise complementarity gain `Delta_comp >= 0`."""
    k_cnt = int(p_wk.shape[1])
    if k_cnt == 0:
        return p_wk.new_zeros((0,)), 0.0
    if valid_cand is None:
        valid_cand = torch.ones((k_cnt,), dtype=torch.bool, device=p_wk.device)
    n_valid = int(valid_cand.sum().item())
    if n_valid == 0:
        return torch.full((k_cnt,), -1e4, dtype=torch.float32, device=p_wk.device), 0.0

    floor = float(eta) / float(n_valid)
    one_minus_eta = 1.0 - float(eta)
    log_p_smooth = torch.log((one_minus_eta * p_wk + floor).clamp(min=1e-12))
    s_upr = (omega_tilde.unsqueeze(1) * log_p_smooth).sum(dim=0)
    s_upr = torch.where(valid_cand, s_upr, torch.full_like(s_upr, -1e4))

    m_top = min(8, n_valid)
    s_1a_masked = s_1a_cal.float().masked_fill(~valid_cand, float("-inf"))
    pi0 = torch.topk(s_1a_masked, k=m_top).indices
    m1 = float(s_upr[pi0].max().item())
    if m_top < 2:
        return s_upr, 0.0

    p_top = p_wk[:, pi0]
    pair_avg = 0.5 * (p_top.unsqueeze(2) + p_top.unsqueeze(1))
    pair_log = torch.log((one_minus_eta * pair_avg + floor).clamp(min=1e-12))
    pair_scores = (omega_tilde.view(-1, 1, 1) * pair_log).sum(dim=0)
    tri_mask = torch.triu(torch.ones((m_top, m_top), dtype=torch.bool, device=p_wk.device), diagonal=1)
    m2 = float(pair_scores[tri_mask].max().item())
    return s_upr, float(max(0.0, m2 - m1))


def compute_m5_ftz_tfc2(
    psi: torch.Tensor,
    omega_tilde: torch.Tensor,
    valid_cand: Optional[torch.Tensor] = None,
    k1: float = 1.5,
) -> torch.Tensor:
    """BM25-style saturating term-frequency candidate score `S_FTZ [K]`."""
    k_cnt = int(psi.shape[1])
    if k_cnt == 0:
        return psi.new_zeros((0,))
    if valid_cand is None:
        valid_cand = torch.ones((k_cnt,), dtype=torch.bool, device=psi.device)
    n_valid = max(1, int(valid_cand.sum().item()))

    e_wk = torch.where(valid_cand.unsqueeze(0), torch.exp(psi.clamp(min=-10.0, max=10.0)), torch.zeros_like(psi))
    mean_e = e_wk.sum(dim=-1, keepdim=True) / float(n_valid)
    tf_hat = e_wk / (mean_e + 1e-8)
    sat = (float(k1) + 1.0) * tf_hat / (float(k1) + tf_hat)
    s_ftz = (omega_tilde.unsqueeze(1) * sat).sum(dim=0)
    return torch.where(valid_cand, s_ftz, torch.full_like(s_ftz, -1e4))


def compute_m6_ot_scores(
    z_wt: torch.Tensor,
    omega_tilde: torch.Tensor,
    cand_spans: Sequence[Tuple[int, int]],
    max_tok: int = 16,
    margin_shift: float = 0.25,
    eps_ot: float = 0.5,
    n_iters: int = 3,
) -> torch.Tensor:
    """Batched 3-step inequality-capped Sinkhorn OT with a zero-score dustbin column."""
    k_cnt = len(cand_spans)
    w_cnt = int(z_wt.shape[0])
    dev = z_wt.device
    if k_cnt == 0 or w_cnt == 0:
        return torch.full((k_cnt,), -1e4, dtype=torch.float32, device=dev)

    m_max = int(max_tok)
    d = m_max + 1
    z_pad = torch.zeros((k_cnt, w_cnt, m_max), dtype=torch.float64, device=dev)
    tok_valid = torch.zeros((k_cnt, m_max), dtype=torch.bool, device=dev)
    cand_valid = torch.zeros((k_cnt,), dtype=torch.bool, device=dev)

    for k_idx, (s, e) in enumerate(cand_spans):
        ln = e - s
        if ln > 0:
            cand_valid[k_idx] = True
            m_eff = min(m_max, ln)
            seg = z_wt[:, s:e]
            top_idx = torch.topk(seg.max(dim=0).values, k=m_eff, dim=0).indices
            z_pad[k_idx, :, :m_eff] = seg[:, top_idx].to(dtype=torch.float64)
            tok_valid[k_idx, :m_eff] = True

    w_t = omega_tilde.to(dtype=torch.float64)
    w_t = w_t / w_t.sum().clamp(min=1e-12)
    kappa = torch.clamp(2.0 * w_t.max() + 1e-6, max=1.0)
    log_w = torch.log(w_t.clamp(min=1e-15)).view(1, w_cnt)
    log_k = torch.log(kappa)

    c_scaled = torch.zeros((k_cnt, w_cnt, d), dtype=torch.float64, device=dev)
    c_scaled[:, :, :m_max] = (z_pad - float(margin_shift)) / float(eps_ot)
    c_scaled[:, :, :m_max] = c_scaled[:, :, :m_max].masked_fill(~tok_valid.unsqueeze(1), -1e9)

    f = torch.zeros((k_cnt, w_cnt), dtype=torch.float64, device=dev)
    g = torch.zeros((k_cnt, d), dtype=torch.float64, device=dev)
    zeros_col = torch.zeros((k_cnt, m_max), dtype=torch.float64, device=dev)

    for _ in range(int(n_iters)):
        f = log_w - torch.logsumexp(c_scaled + g.unsqueeze(1), dim=2)
        col_log = torch.logsumexp(c_scaled[:, :, :m_max] + f.unsqueeze(2), dim=1)
        g[:, :m_max] = torch.minimum(zeros_col, log_k - col_log)
        g[:, m_max] = 0.0

    f = log_w - torch.logsumexp(c_scaled + g.unsqueeze(1), dim=2)
    p_tok = torch.exp(c_scaled[:, :, :m_max] + f.unsqueeze(2) + g[:, :m_max].unsqueeze(1)) * tok_valid.unsqueeze(1).to(
        dtype=torch.float64
    )
    col_sums = p_tok.sum(dim=1)
    scale = torch.where(col_sums > kappa, kappa / col_sums.clamp(min=1e-12), torch.ones_like(col_sums))
    p_tok = p_tok * scale.unsqueeze(1)
    scores = (p_tok * z_pad).sum(dim=(1, 2)).to(dtype=torch.float32)
    return torch.where(cand_valid, scores, torch.full_like(scores, -1e4))


def align_median_iqr(
    s_qp: torch.Tensor,
    s_ref: torch.Tensor,
    valid_cand: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Align auxiliary candidate scores to `s_ref` via median and IQR over valid candidates."""
    if s_qp.numel() <= 1:
        return s_ref.clone()
    if valid_cand is None:
        valid_cand = torch.ones_like(s_qp, dtype=torch.bool)
    if int(valid_cand.sum().item()) <= 1:
        return torch.where(valid_cand, s_ref.float(), torch.full_like(s_ref.float(), -1e4))

    x_v = s_qp.float()[valid_cand]
    r_v = s_ref.float()[valid_cand]
    med_r = torch.median(r_v)
    med_x = torch.median(x_v)
    iqr_r = torch.quantile(r_v, 0.75) - torch.quantile(r_v, 0.25)
    iqr_x = torch.quantile(x_v, 0.75) - torch.quantile(x_v, 0.25)
    std_r = r_v.std(unbiased=False)
    std_x = x_v.std(unbiased=False)
    scale_r = torch.where(iqr_r >= 1e-4, iqr_r, torch.where(std_r >= 1e-6, std_r, torch.ones_like(std_r)))
    scale_x = torch.where(iqr_x >= 1e-4, iqr_x, std_x)

    aligned = torch.where(
        scale_x >= 1e-6,
        med_r + (s_qp.float() - med_x) * (scale_r / (scale_x + 1e-5)),
        torch.full_like(s_ref.float(), med_r.item()),
    )
    return torch.where(valid_cand, aligned, torch.full_like(aligned, -1e4))


def select_hop_protected_top_m(
    s_final: torch.Tensor,
    s_1a_cal: torch.Tensor,
    delta_hop: torch.Tensor,
    m: int = 8,
    max_reserved: int = 2,
    hop_thresh: float = 0.35,
    top_1a_scope: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select top-`m` candidates for `LinkSetHead` while preserving high-hop-gain bridges."""
    k_cnt = int(s_final.shape[0])
    dev = s_final.device
    if k_cnt == 0:
        return torch.zeros((m,), dtype=torch.long, device=dev), torch.zeros((m,), dtype=torch.bool, device=dev)

    m_eff = min(int(m), k_cnt)
    sf_cpu = s_final.detach().float().cpu().tolist()
    s1_cpu = s_1a_cal.detach().float().cpu().tolist()
    dh_cpu = delta_hop.detach().float().cpu().tolist()

    order_final = sorted(range(k_cnt), key=lambda idx: (-sf_cpu[idx], idx))
    top_set = list(order_final[:m_eff])
    argmax_k = order_final[0]

    order_1a = sorted(range(k_cnt), key=lambda idx: (-s1_cpu[idx], idx))[: min(int(top_1a_scope), k_cnt)]
    hop_cands = [k for k in order_1a if dh_cpu[k] > float(hop_thresh) and k not in top_set][: int(max_reserved)]

    if hop_cands and m_eff > 1:
        keep = [k for k in top_set if k not in hop_cands]
        n_replace = min(len(hop_cands), m_eff - 1)
        new_selected = keep[: m_eff - n_replace] + hop_cands[:n_replace]
        if argmax_k not in new_selected:
            new_selected[-1] = argmax_k
    else:
        new_selected = top_set

    new_selected = sorted(new_selected, key=lambda idx: (-sf_cpu[idx], idx))
    pi = torch.zeros((m,), dtype=torch.long, device=dev)
    slot_valid = torch.zeros((m,), dtype=torch.bool, device=dev)
    for slot, c_idx in enumerate(new_selected):
        pi[slot] = int(c_idx)
        slot_valid[slot] = True
    return pi, slot_valid


def compute_causal_cone_bridge_matrix(
    bridge_qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    s_cal_row: torch.Tensor,
    cand_spans: Sequence[Tuple[int, int]],
    num_key_value_groups: int,
    scaling: float,
    top_tok: int = 6,
    z_thresh: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric causal-cone candidate bridge matrix `(G_causal [K, K], Z_bridge [K, K])`."""
    _ = num_key_value_groups
    k_cnt = len(cand_spans)
    dev = s_cal_row.device
    if k_cnt < 2 or not bridge_qk_layers:
        z_zero = torch.zeros((k_cnt, k_cnt), dtype=torch.float32, device=dev)
        return z_zero, z_zero

    t_k = int(top_tok)
    pos_mat = torch.zeros((k_cnt, t_k), dtype=torch.long, device=dev)
    valid_mat = torch.zeros((k_cnt, t_k), dtype=torch.bool, device=dev)
    cand_nonempty = torch.zeros((k_cnt,), dtype=torch.bool, device=dev)

    for c_i, (s, e) in enumerate(cand_spans):
        if e > s:
            cand_nonempty[c_i] = True
            m_eff = min(t_k, e - s)
            local_idx = torch.topk(s_cal_row[s:e].float(), k=m_eff).indices
            pos_mat[c_i, :m_eff] = local_idx + int(s)
            valid_mat[c_i, :m_eff] = True

    flat_pos = pos_mat.reshape(-1)
    pair_valid = valid_mat.view(k_cnt, t_k, 1, 1) & valid_mat.view(1, 1, k_cnt, t_k)
    e_dir_sum = torch.zeros((k_cnt, k_cnt), dtype=torch.float32, device=dev)
    n_heads_tot = 0

    for q_row, k_row in bridge_qk_layers:
        h_q = int(q_row.shape[0])
        h_kv = int(k_row.shape[0])
        g = max(1, h_q // h_kv)
        hd = int(q_row.shape[-1])
        q_sel = q_row[:, flat_pos, :].float().view(h_kv, g, k_cnt * t_k, hd)
        k_sel = k_row[:, flat_pos, :].float().unsqueeze(1)
        logits = (torch.matmul(q_sel, k_sel.transpose(-1, -2)) * float(scaling)).view(h_q, k_cnt, t_k, k_cnt, t_k)
        logits = logits.masked_fill(~pair_valid.unsqueeze(0), float("-inf"))
        max_per_pair = logits.amax(dim=(2, 4))
        any_v = pair_valid.any(dim=(1, 3)).unsqueeze(0)
        max_per_pair = torch.where(any_v, max_per_pair, torch.zeros_like(max_per_pair))
        e_dir_sum = e_dir_sum + max_per_pair.sum(dim=0)
        n_heads_tot += h_q

    e_dir = e_dir_sum / float(max(1, n_heads_tot))
    valid_pair_2d = cand_nonempty.unsqueeze(1) & cand_nonempty.unsqueeze(0)
    tril_valid = torch.tril(torch.ones((k_cnt, k_cnt), dtype=torch.bool, device=dev), diagonal=-1) & valid_pair_2d
    e_raw = torch.where(tril_valid, e_dir, torch.zeros_like(e_dir))
    e_raw = e_raw + e_raw.t()

    off_vals = e_raw[tril_valid]
    if off_vals.numel() == 0:
        z_zero = torch.zeros((k_cnt, k_cnt), dtype=torch.float32, device=dev)
        return z_zero, z_zero

    mu = off_vals.mean()
    sd = off_vals.std(unbiased=False)
    off_valid = (~torch.eye(k_cnt, dtype=torch.bool, device=dev)) & valid_pair_2d
    z_bridge = torch.where(off_valid, (e_raw - mu) / (sd + 1e-6), torch.zeros_like(e_raw))
    g_causal = torch.where(off_valid, (z_bridge - float(z_thresh)).clamp(min=0.0), torch.zeros_like(z_bridge))
    return g_causal, z_bridge


def compute_rank_hop_jsd(
    attn_bridge_layers: Sequence[torch.Tensor],
    cand_spans: Sequence[Tuple[int, int]],
) -> float:
    """Jensen-Shannon divergence between `<read_rank>` and `<read_hop>` candidate attention masses."""
    k_cnt = len(cand_spans)
    if k_cnt < 2 or not attn_bridge_layers:
        return 0.0
    dev = attn_bridge_layers[0].device
    valid_cand = torch.tensor([(e > s) for s, e in cand_spans], dtype=torch.bool, device=dev)
    if int(valid_cand.sum().item()) < 2:
        return 0.0

    m_rank_sum = torch.zeros((k_cnt,), dtype=torch.float32, device=dev)
    m_hop_sum = torch.zeros((k_cnt,), dtype=torch.float32, device=dev)
    n_heads_tot = 0
    for attn_slot in attn_bridge_layers:
        n_heads_tot += int(attn_slot.shape[0])
        for k_idx, (s, e) in enumerate(cand_spans):
            if e > s:
                m_rank_sum[k_idx] = m_rank_sum[k_idx] + attn_slot[:, 0, s:e].float().sum()
                m_hop_sum[k_idx] = m_hop_sum[k_idx] + attn_slot[:, 1, s:e].float().sum()

    m_rank = (m_rank_sum / float(max(1, n_heads_tot)))[valid_cand]
    m_hop = (m_hop_sum / float(max(1, n_heads_tot)))[valid_cand]
    if float(m_rank.sum().item()) <= 1e-12 or float(m_hop.sum().item()) <= 1e-12:
        return 0.0

    p = m_rank / m_rank.sum().clamp(min=1e-12)
    q = m_hop / m_hop.sum().clamp(min=1e-12)
    mid = 0.5 * (p + q)
    kl_p = torch.where(p > 0, p * torch.log(p.clamp(min=1e-12) / mid.clamp(min=1e-12)), torch.zeros_like(p)).sum()
    kl_q = torch.where(q > 0, q * torch.log(q.clamp(min=1e-12) / mid.clamp(min=1e-12)), torch.zeros_like(q)).sum()
    return float(max(0.0, 0.5 * float((kl_p + kl_q).item())))


def apply_m7_masked_tropical_relaxation(
    s_qp: torch.Tensor,
    g_causal: torch.Tensor,
    g_mhop: float,
    beta_link: float = 0.50,
    delta_hop: float = 0.50,
    n_steps: int = 2,
) -> torch.Tensor:
    """Two-step masked max-plus relaxation over positive `g_causal` edges, gated by `g_mhop`."""
    s0 = s_qp.float()
    if float(g_mhop) <= 0.0 or int(s0.shape[0]) < 2:
        return s0.clone()
    edge_mask = g_causal > 0.0
    if not bool(edge_mask.any()):
        return s0.clone()

    v_trop = s0.clone()
    has_nbr = edge_mask.any(dim=1)
    edge_gain = float(beta_link) * g_causal - float(delta_hop)
    for _ in range(int(n_steps)):
        cand_msg = (v_trop.unsqueeze(0) + edge_gain).masked_fill(~edge_mask, float("-inf"))
        v_trop = torch.where(has_nbr, torch.maximum(v_trop, cand_msg.max(dim=1).values), v_trop)
    return s0 + float(g_mhop) * (v_trop - s0)


def build_m8_mutual_knn_transition(
    z_bridge: torch.Tensor,
    k_nn: int = 5,
    z_min: float = 1.0,
    tau_g: float = 0.5,
) -> torch.Tensor:
    """Row-stochastic mutual-kNN transition matrix over bridge z-scores."""
    k_cnt = int(z_bridge.shape[0])
    dev = z_bridge.device
    if k_cnt == 0:
        return z_bridge.new_zeros((0, 0))
    if k_cnt == 1:
        return torch.ones((1, 1), dtype=torch.float32, device=dev)

    off_diag = ~torch.eye(k_cnt, dtype=torch.bool, device=dev)
    valid_edge = off_diag & (z_bridge > float(z_min))
    k_eff = min(int(k_nn), k_cnt - 1)

    top_vals, top_idx = torch.topk(z_bridge.masked_fill(~valid_edge, float("-inf")), k=k_eff, dim=1)
    knn_mask = torch.zeros((k_cnt, k_cnt), dtype=torch.bool, device=dev)
    knn_mask.scatter_(1, top_idx, torch.isfinite(top_vals))

    mutual = knn_mask & knn_mask.t()
    inv_tau = 1.0 / max(float(tau_g), 1e-4)
    w_mat = torch.where(mutual, torch.exp((z_bridge * inv_tau).clamp(max=20.0)), torch.zeros_like(z_bridge))
    diag_idx = torch.arange(k_cnt, device=dev)
    w_mat[diag_idx, diag_idx] = math.exp(1.0 * inv_tau)
    return w_mat / w_mat.sum(dim=1, keepdim=True).clamp(min=1e-12)


def apply_m8_neumann_smoother(
    s_m7_final: torch.Tensor,
    z_bridge: torch.Tensor,
    alpha_reg: float = 0.10,
    n_steps: int = 3,
    k_nn: int = 5,
    z_min: float = 1.0,
    tau_g: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Three-step row-stochastic mutual-kNN Neumann smoother for ranked IR scores."""
    p_mut = build_m8_mutual_knn_transition(z_bridge, k_nn=k_nn, z_min=z_min, tau_g=tau_g)
    f0 = s_m7_final.float()
    f = f0.clone()
    a = float(alpha_reg)
    for _ in range(int(n_steps)):
        f = (1.0 - a) * f0 + a * (p_mut @ f)
    return f, p_mut


class V21ZeroTrainReadoutAdapter:
    """Read-only readout adapter extracting `M0..M9` variants in one backbone pass."""

    def __init__(self, scry_model: Any) -> None:
        self.model = scry_model
        self.collector = scry_model.collector
        self.n_full = int(self.collector.num_full_layers)
        self.h_q = int(self.collector.num_attention_heads)
        self.num_kv_groups = int(self.collector.num_key_value_groups)
        self.scaling = float(self.collector.scaling)

        qp_lo = min(2, max(0, self.n_full - 2))
        qp_hi = max(qp_lo + 1, self.n_full - 1)
        self.qpost_slots: Tuple[int, ...] = tuple(range(qp_lo, qp_hi))
        br_lo = min(max(2, self.n_full - 3), max(0, self.n_full - 2))
        br_hi = max(br_lo + 1, self.n_full - 1)
        self.bridge_slots: Tuple[int, ...] = tuple(range(br_lo, br_hi))
        self.extra_bridge_slots: Tuple[int, ...] = tuple(
            s for s in self.bridge_slots if s not in tuple(self.collector.capture_qk_slots)
        )

        self._orig_forwards: Dict[int, Callable[..., Any]] = {}
        self._attached = False
        self._active = False
        self._need_m1b = False
        self._need_m2 = False
        self._need_qpost = False
        self._need_bridge = False

        self._batch_tail_pos: Optional[torch.Tensor] = None
        self._batch_attn_mask_2d: Optional[torch.Tensor] = None
        self._batch_gamma_tail: Optional[torch.Tensor] = None
        self._batch_qpost_pos: Optional[torch.Tensor] = None
        self._batch_qpost_valid: Optional[torch.Tensor] = None

        self._cap_m1b_tail: Dict[int, torch.Tensor] = {}
        self._cap_empty_tail_all: Dict[int, torch.Tensor] = {}
        self._cap_empty_qpost: Dict[int, torch.Tensor] = {}
        self._cap_qpost_attn: Dict[int, torch.Tensor] = {}
        self._extra_bridge_qk: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        self._empty_q_pre_rope: Dict[int, torch.Tensor] = self._capture_empty_template_queries()

    @torch.inference_mode()
    def _capture_empty_template_queries(self) -> Dict[int, torch.Tensor]:
        """Cache post-`q_norm`, pre-RoPE queries from a single empty-template probe."""
        packed = self.model.packer.pack_inference(question="", candidates=[""])
        t0_pos = int(packed.tail_positions[0])
        pos_5 = torch.tensor(
            [
                max(0, t0_pos - 1),
                int(packed.tail_positions[0]),
                int(packed.tail_positions[1]),
                int(packed.tail_positions[2]),
                int(packed.tail_positions[3]),
            ],
            dtype=torch.long,
            device=self.model.device,
        )
        captured: Dict[int, torch.Tensor] = {}
        tmp_handles: List[Any] = []

        def _make_init_hook(slot_idx: int, attn_mod: Any):
            def _pre(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                q_raw = attn_mod.q_proj(hs[:, pos_5, :])
                q_s, _ = torch.chunk(q_raw.view(1, 5, -1, attn_mod.head_dim * 2), 2, dim=-1)
                captured[slot_idx] = attn_mod.q_norm(q_s).transpose(1, 2).detach().float().contiguous()

            return _pre

        for slot_idx, layer_idx in enumerate(self.collector.full_layer_indices):
            attn_mod = self.collector._modules[layer_idx]
            tmp_handles.append(attn_mod.register_forward_pre_hook(_make_init_hook(slot_idx, attn_mod), with_kwargs=True))

        try:
            batch = collate_packed_pools([packed], pad_token_id=self.model.pad_token_id)
            dev = self.model.device
            self.model._run_backbone_core(
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                tail_positions=batch["tail_positions"].to(dev),
                cand_token_mask=batch["cand_token_mask"].to(dev),
                token_to_cand=batch["token_to_cand"].to(dev),
                query_starts=batch["query_starts"].to(dev),
            )
        finally:
            for h in tmp_handles:
                h.remove()
        return captured

    def attach(self) -> "V21ZeroTrainReadoutAdapter":
        if self._attached:
            return self
        for slot_idx, layer_idx in enumerate(self.collector.full_layer_indices):
            attn_mod = self.collector._modules[layer_idx]
            orig_fwd = attn_mod.forward
            self._orig_forwards[layer_idx] = orig_fwd
            attn_mod.forward = types.MethodType(self._make_wrapped_forward(slot_idx, orig_fwd), attn_mod)
        self._attached = True
        return self

    def detach(self) -> None:
        self._active = False
        self._clear_buffers()
        for layer_idx, orig_fwd in self._orig_forwards.items():
            self.collector._modules[layer_idx].forward = orig_fwd
        self._orig_forwards.clear()
        self._attached = False

    def __enter__(self) -> "V21ZeroTrainReadoutAdapter":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def _clear_buffers(self) -> None:
        self._cap_m1b_tail.clear()
        self._cap_empty_tail_all.clear()
        self._cap_empty_qpost.clear()
        self._cap_qpost_attn.clear()
        self._extra_bridge_qk.clear()

    def _gqa_softmax(
        self,
        q_states: torch.Tensor,
        k_states: torch.Tensor,
        q_abs_pos: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        logit_scale_per_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Grouped-query fp32 softmax `[B, H_q, Q, L]` with causal and pad masks."""
        bsz, h_q, q_len, hd = q_states.shape
        seq_len = int(k_states.shape[2])
        h_kv = int(k_states.shape[1])
        g = max(1, h_q // h_kv)

        q_g = q_states.float().view(bsz, h_kv, g, q_len, hd)
        k_g = k_states.float().unsqueeze(2)
        logits = (torch.matmul(q_g, k_g.transpose(-2, -1)) * self.scaling).view(bsz, h_q, q_len, seq_len)
        if logit_scale_per_b is not None:
            logits = logits * logit_scale_per_b.view(bsz, 1, 1, 1)

        k_abs = torch.arange(seq_len, device=logits.device, dtype=q_abs_pos.dtype).view(1, 1, 1, seq_len)
        disallowed = k_abs > q_abs_pos.view(bsz, 1, q_len, 1)
        if attention_mask_2d is not None:
            disallowed = disallowed | (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
        return F.softmax(logits.masked_fill(disallowed, float("-inf")), dim=-1, dtype=torch.float32)

    def _make_wrapped_forward(self, slot_idx: int, orig_fwd: Callable[..., Any]) -> Callable[..., Any]:
        adapter = self
        collector = self.collector

        def _wrapped_forward(
            self_attn: Qwen3_5Attention,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor],
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            need_any = adapter._active and (
                adapter._need_m1b
                or adapter._need_m2
                or (adapter._need_qpost and slot_idx in adapter.qpost_slots)
                or (adapter._need_bridge and slot_idx in adapter.extra_bridge_slots)
            )
            if not need_any:
                return orig_fwd(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

            input_shape = hidden_states.shape[:-1]
            bsz, seq_len = int(input_shape[0]), int(input_shape[1])
            hd = self_attn.head_dim
            hidden_shape = (*input_shape, -1, hd)

            query_states, gate = torch.chunk(
                self_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self_attn.k_norm(self_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, self_attn.layer_idx, kwargs=kwargs
                )

            if collector.active and collector.tail_positions is not None:
                collector.captured[slot_idx] = compute_tail_attention_from_qk(
                    query_states=query_states,
                    key_states=key_states,
                    num_key_value_groups=self_attn.num_key_value_groups,
                    scaling=self_attn.scaling,
                    tail_positions=collector.tail_positions,
                    attention_mask_2d=collector.attention_mask_2d,
                )
                if slot_idx in collector.capture_qk_slots:
                    collector.captured_qk[slot_idx] = (query_states, key_states)

            if adapter._need_bridge and slot_idx in adapter.extra_bridge_slots:
                adapter._extra_bridge_qk[slot_idx] = (query_states.detach(), key_states.detach())

            assert adapter._batch_tail_pos is not None
            tp = adapter._batch_tail_pos
            am2d = adapter._batch_attn_mask_2d

            if adapter._need_m1b and adapter._batch_gamma_tail is not None:
                g_idx = tp.view(bsz, 1, 4, 1).expand(bsz, adapter.h_q, 4, hd)
                q_tail = torch.gather(query_states, dim=2, index=g_idx)
                adapter._cap_m1b_tail[slot_idx] = adapter._gqa_softmax(
                    q_tail, key_states, tp, am2d, logit_scale_per_b=adapter._batch_gamma_tail
                )

            if adapter._need_m2:
                rot_dim = int(cos.shape[-1])
                cos_b = cos.expand(bsz, seq_len, rot_dim) if (cos.shape[0] == 1 and bsz > 1) else cos
                sin_b = sin.expand(bsz, seq_len, rot_dim) if (sin.shape[0] == 1 and bsz > 1) else sin
                p0 = (tp[:, 0:1] - 1).clamp(min=0)
                pos_5 = torch.cat([p0, tp], dim=1)
                r_idx5 = pos_5.view(bsz, 5, 1).expand(bsz, 5, rot_dim)
                q_emp = (
                    adapter._empty_q_pre_rope[slot_idx]
                    .to(device=hidden_states.device, dtype=key_states.dtype)
                    .expand(bsz, -1, -1, -1)
                )
                q_emp_rot, _ = apply_rotary_pos_emb(
                    q_emp, q_emp, torch.gather(cos_b, 1, r_idx5), torch.gather(sin_b, 1, r_idx5)
                )
                a_emp = adapter._gqa_softmax(q_emp_rot, key_states, pos_5, am2d)
                adapter._cap_empty_tail_all[slot_idx] = a_emp[:, :, 1:5, :]
                if slot_idx in adapter.qpost_slots:
                    adapter._cap_empty_qpost[slot_idx] = a_emp[:, :, 0, :]

            if adapter._need_qpost and slot_idx in adapter.qpost_slots and adapter._batch_qpost_pos is not None:
                qp_pos = adapter._batch_qpost_pos
                u_max = int(qp_pos.shape[1])
                if u_max > 0:
                    g_idx = qp_pos.view(bsz, 1, u_max, 1).expand(bsz, adapter.h_q, u_max, hd)
                    q_qp = torch.gather(query_states, dim=2, index=g_idx)
                    adapter._cap_qpost_attn[slot_idx] = adapter._gqa_softmax(q_qp, key_states, qp_pos, am2d)

            if type(attention_mask).__name__ == "BlockMask":
                flex_fn = _get_leaf_compiled_flex_attention()
                if flex_fn is None:
                    raise RuntimeError("BlockMask passed to FullAttn but flex_attention unavailable")
                attn_out_4d = flex_fn(
                    query_states,
                    key_states,
                    value_states,
                    block_mask=attention_mask,
                    scale=self_attn.scaling,
                    enable_gqa=(self_attn.num_key_value_groups > 1),
                )
                attn_output = attn_out_4d.transpose(1, 2)
                attn_weights = None
            else:
                attention_interface: Callable[..., Any] = ALL_ATTENTION_FUNCTIONS.get_interface(
                    self_attn.config._attn_implementation, eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self_attn.training else self_attn.attention_dropout,
                    scaling=self_attn.scaling,
                    **kwargs,
                )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self_attn.o_proj(attn_output)
            return attn_output, attn_weights

        return _wrapped_forward

    def _run_set_head_for_variant(
        self,
        *,
        last_hidden: torch.Tensor,
        h_suff: torch.Tensor,
        s_t: torch.Tensor,
        cand_scores: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        token_to_cand: torch.Tensor,
        qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        pi: Optional[torch.Tensor] = None,
        slot_valid: Optional[torch.Tensor] = None,
    ) -> Optional[Any]:
        if self.model.set_head is None:
            return None
        return self.model.set_head(
            h_last=last_hidden,
            h_suff=h_suff,
            s_t=s_t,
            cand_scores=cand_scores,
            cand_valid_mask=cand_valid_mask,
            token_to_cand=token_to_cand,
            qk_layers=qk_layers,
            num_key_value_groups=self.num_kv_groups,
            scaling=self.scaling,
            pi=pi,
            slot_valid=slot_valid,
        )

    def _pack_variant_row(
        self,
        scores_row: torch.Tensor,
        k_i: int,
        suff_logit: float,
        p_suff: float,
        set_out: Optional[Any],
        row_b: int,
        ranked_scores_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        sc_for_ir = ranked_scores_override if ranked_scores_override is not None else scores_row
        sc_ir_t = sc_for_ir[:k_i].detach().float()
        sc_set_t = scores_row[:k_i].detach().float()

        if sc_set_t.numel() > 0:
            max_s = sc_set_t.max()
            m_logits = (
                self.model.heads.alpha_0.detach().float() * sc_set_t
                + self.model.heads.alpha_1.detach().float() * (sc_set_t - max_s)
                + self.model.heads.beta_0.detach().float()
            )
            probs_list = [float(x) for x in torch.sigmoid(m_logits).cpu().tolist()]
        else:
            probs_list = []

        out: Dict[str, Any] = {
            "scores": [float(x) for x in sc_ir_t.cpu().tolist()],
            "scores_set_input": [float(x) for x in sc_set_t.cpu().tolist()],
            "probs": probs_list,
            "suff_logit": float(suff_logit),
            "p_sufficient": float(p_suff),
        }
        if set_out is not None and self.model.set_head is not None:
            dec = self.model.set_head.decode(set_out, row=row_b)
            out["raw_subset_logits_162"] = [
                float(x) for x in set_out.raw_subset_logits[row_b].detach().float().cpu().tolist()
            ]
            out["top8_indices"] = [int(x) for x in dec["set_top_m_cands"]]
            out["count_logits"] = [
                float(x) for x in set_out.count_logits[row_b].detach().float().cpu().tolist()
            ]
        return out

    @torch.inference_mode()
    def predict_pool_batch_variants(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        *,
        variants: Sequence[str] = ("M0",),
        configs: Optional[Mapping[str, ZeroTrainConfig]] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Run one backbone pass per batch chunk and extract all requested variants."""
        var_cfgs: Dict[str, ZeroTrainConfig] = {
            v: (configs[v] if (configs and v in configs) else _default_config_for_variant(v))
            for v in variants
        }
        n = len(questions)
        if n == 0:
            return {v: [] for v in variants}

        need_m1b = any(c.stage == "M1b" or c.use_m1b_tail_temp for c in var_cfgs.values())
        need_m2 = any(c.stage not in ("M0", "M1a", "M1b") for c in var_cfgs.values())
        need_qpost = any(c.stage not in ("M0", "M1a", "M1b", "M2") for c in var_cfgs.values())
        need_bridge = any(
            c.stage in ("M7", "M8") or c.use_m7_qr_bridge or c.use_m8_neumann for c in var_cfgs.values()
        )

        self.model.eval()
        dev = self.model.device
        prev_flex = bool(self.model.config.cand_bi_use_flex)
        if cand_bi_use_flex is not None:
            self.model.config.cand_bi_use_flex = bool(cand_bi_use_flex)

        was_attached = self._attached
        if not was_attached:
            self.attach()

        results: Dict[str, List[Optional[Dict[str, Any]]]] = {v: [None] * n for v in variants}
        try:
            packed_all = [
                self.model.packer.pack_inference(str(q), cands)
                for q, cands in zip(questions, candidates_list)
            ]
            word_groups_all = [
                group_query_subwords_into_words(self.model.tokenizer, str(q), self.model.packer.max_query_tokens)[1]
                if need_qpost
                else []
                for q in questions
            ]
            q_sep_len = len(self.model.packer.q_sep_ids)
            order = sorted(range(n), key=lambda i: (len(packed_all[i].input_ids), i))
            bs = max(1, int(batch_size))

            w_head1 = self.model.heads.w.detach().float().to(dev)
            b_head1 = self.model.heads.b.detach().float().to(dev)

            for st in range(0, n, bs):
                chunk_idx = order[st : st + bs]
                chunk_packed = [packed_all[i] for i in chunk_idx]
                batch = collate_packed_pools(chunk_packed, pad_token_id=self.model.pad_token_id)

                input_ids = batch["input_ids"].to(dev)
                attention_mask = batch["attention_mask"].to(dev)
                cand_token_mask = batch["cand_token_mask"].to(dev)
                tail_positions = batch["tail_positions"].to(dev)
                cand_valid_mask = batch["cand_valid_mask"].to(dev)
                token_to_cand = batch["token_to_cand"].to(dev)
                query_starts = batch["query_starts"].to(dev)
                cand_spans = batch["cand_spans"]
                bsz = len(chunk_idx)

                if need_qpost:
                    qp_ranges = [
                        (int(pk.query_start) + q_sep_len, int(pk.tail_positions[0])) for pk in chunk_packed
                    ]
                    u_max = max((max(0, e - s) for s, e in qp_ranges), default=0)
                    qp_pos = torch.zeros((bsz, u_max), dtype=torch.long, device=dev)
                    qp_valid = torch.zeros((bsz, u_max), dtype=torch.bool, device=dev)
                    for rb, (s_q, e_q) in enumerate(qp_ranges):
                        ln = max(0, e_q - s_q)
                        if ln > 0:
                            qp_pos[rb, :ln] = torch.arange(s_q, e_q, dtype=torch.long, device=dev)
                            qp_valid[rb, :ln] = True
                else:
                    qp_pos, qp_valid = None, None

                n_c_b = cand_token_mask.sum(dim=-1).clamp(min=16).float()
                gamma_tail = torch.log(n_c_b) / math.log(2400.0)

                self._clear_buffers()
                self._batch_tail_pos = tail_positions
                self._batch_attn_mask_2d = attention_mask
                self._batch_gamma_tail = gamma_tail
                self._batch_qpost_pos = qp_pos
                self._batch_qpost_valid = qp_valid
                self._need_m1b = need_m1b
                self._need_m2 = need_m2
                self._need_qpost = need_qpost
                self._need_bridge = need_bridge
                self._active = True

                try:
                    if self.model.set_head is not None:
                        r_orig, h_suff, attn_tail_layers, last_hidden, qk_layers = self.model._run_backbone_core(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            tail_positions=tail_positions,
                            cand_token_mask=cand_token_mask,
                            token_to_cand=token_to_cand,
                            query_starts=query_starts,
                            return_v2_extras=True,
                        )
                    else:
                        r_orig, h_suff, attn_tail_layers = self.model._run_backbone_core(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            tail_positions=tail_positions,
                            cand_token_mask=cand_token_mask,
                            token_to_cand=token_to_cand,
                            query_starts=query_starts,
                        )
                        last_hidden, qk_layers = None, []
                finally:
                    self._active = False

                head_out_m0 = self.model.heads(
                    r=r_orig,
                    h_suff=h_suff,
                    cand_token_mask=cand_token_mask,
                    cand_spans=cand_spans,
                    cand_valid_mask=cand_valid_mask,
                )
                suff_logits_cpu = head_out_m0.suff_logits.detach().float().cpu().tolist()
                suff_probs_cpu = head_out_m0.suff_probs.detach().float().cpu().tolist()

                attn_all_m0 = torch.cat(list(attn_tail_layers), dim=1)
                attn_all_m1b = (
                    torch.cat([self._cap_m1b_tail[s] for s in range(self.n_full)], dim=1) if need_m1b else None
                )
                empty_tail_all = (
                    torch.cat([self._cap_empty_tail_all[s] for s in range(self.n_full)], dim=1) if need_m2 else None
                )
                empty_qpost_all = (
                    torch.cat([self._cap_empty_qpost[s] for s in self.qpost_slots], dim=1)
                    if (need_qpost and need_m2 and self._cap_empty_qpost)
                    else None
                )
                qpost_attn_all = (
                    torch.cat([self._cap_qpost_attn[s] for s in self.qpost_slots], dim=1)
                    if (need_qpost and self._cap_qpost_attn)
                    else None
                )

                qk_by_slot: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                if need_bridge:
                    for slot_i, qk_pair in zip(self.collector.capture_qk_slots, qk_layers):
                        qk_by_slot[int(slot_i)] = qk_pair
                    for slot_i, qk_pair in self._extra_bridge_qk.items():
                        qk_by_slot[int(slot_i)] = qk_pair

                m1_cache: Dict[Tuple[bool, float], Tuple[torch.Tensor, torch.Tensor]] = {}
                m2_cache: Dict[Tuple[bool, float, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                qpost_word_cache: Dict[float, List[Optional[Dict[str, Any]]]] = {}

                def _get_m1(
                    use_m1b: bool,
                    tau_sink: float,
                    _m1_cache: Any = m1_cache,
                    _attn_m1b: Any = attn_all_m1b,
                    _attn_m0: Any = attn_all_m0,
                    _ctm: Any = cand_token_mask,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    key = (bool(use_m1b), float(tau_sink))
                    if key not in _m1_cache:
                        src = _attn_m1b if (use_m1b and _attn_m1b is not None) else _attn_m0
                        _, ell, _ = compute_m1a_sink_calibrated_r(src, _ctm, tau_sink=tau_sink)
                        s_t = torch.einsum("m,bml->bl", w_head1, ell) + b_head1
                        _m1_cache[key] = (ell, s_t)
                    return _m1_cache[key]

                def _get_m2(
                    use_m1b: bool,
                    tau_sink: float,
                    lam_null: float,
                    _m2_cache: Any = m2_cache,
                    _gm1: Any = _get_m1,
                    _emp_tail: Any = empty_tail_all,
                    _ctm: Any = cand_token_mask,
                    _cspans: Any = cand_spans,
                    _attn_m1b: Any = attn_all_m1b,
                    _attn_m0: Any = attn_all_m0,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    key = (bool(use_m1b), float(tau_sink), float(lam_null))
                    if key not in _m2_cache:
                        ell, _ = _gm1(use_m1b, tau_sink)
                        assert _emp_tail is not None
                        ell_null_tilde = compute_m2_centered_null_baseline(
                            _emp_tail, _ctm, tau_sink=tau_sink
                        )
                        s_cal = torch.einsum("m,bml->bl", w_head1, ell - float(lam_null) * ell_null_tilde) + b_head1
                        cand_cal = pool_candidates_top_m(
                            s_cal, _cspans, top_m=self.model.heads.top_m, tau=self.model.heads.pool_tau
                        )
                        src = _attn_m1b if (use_m1b and _attn_m1b is not None) else _attn_m0
                        _, ell_r0, _ = compute_m1a_sink_calibrated_r(
                            src[:, :, 0:1, :], _ctm, tau_sink=tau_sink
                        )
                        ell_null_r0 = compute_m2_centered_null_baseline(
                            _emp_tail[:, :, 0:1, :], _ctm, tau_sink=tau_sink
                        )
                        s_r0 = torch.einsum("m,bml->bl", w_head1, ell_r0 - float(lam_null) * ell_null_r0) + b_head1
                        cand_r0 = pool_candidates_top_m(
                            s_r0, _cspans, top_m=self.model.heads.top_m, tau=self.model.heads.pool_tau
                        )
                        _m2_cache[key] = (s_cal, cand_cal, cand_r0)
                    return _m2_cache[key]

                def _get_qpost_word_bundle(
                    tau_sink: float,
                    _qpw_cache: Any = qpost_word_cache,
                    _qp_attn: Any = qpost_attn_all,
                    _emp_qp: Any = empty_qpost_all,
                    _qp_pos: Any = qp_pos,
                    _bsz: int = bsz,
                    _ctm: Any = cand_token_mask,
                    _cidx: Any = chunk_idx,
                    _qp_val: Any = qp_valid,
                    _cspans: Any = cand_spans,
                ) -> List[Optional[Dict[str, Any]]]:
                    ts = float(tau_sink)
                    if ts in _qpw_cache:
                        return _qpw_cache[ts]
                    if _qp_attn is None or _emp_qp is None or _qp_pos is None or _qp_pos.shape[1] == 0:
                        _qpw_cache[ts] = [None] * _bsz
                        return _qpw_cache[ts]
                    _, ell_qp, alpha_qp = compute_single_row_sink_log(_qp_attn, _ctm, tau_sink=ts)
                    _, ell_emp_qp, _ = compute_single_row_sink_log(_emp_qp, _ctm, tau_sink=ts)
                    bundles: List[Optional[Dict[str, Any]]] = []
                    for rb, orig_i in enumerate(_cidx):
                        w_groups = word_groups_all[orig_i]
                        if not w_groups:
                            bundles.append(None)
                            continue
                        u_lim = int(_qp_val[rb].sum().item()) if _qp_val is not None else 0
                        valid_groups = [[u for u in g if u < u_lim] for g in w_groups]
                        valid_groups = [g for g in valid_groups if g]
                        if not valid_groups:
                            bundles.append(None)
                            continue
                        ell_bar = torch.stack([ell_qp[rb, :, g, :].mean(dim=1) for g in valid_groups], dim=1)
                        alpha_bar_mw = torch.stack([alpha_qp[rb, :, g].mean(dim=1) for g in valid_groups], dim=1)
                        beta_hat = compute_m3_shrinkage_baseline(ell_bar, ell_emp_qp[rb], n0=3.0)
                        mask_b = _ctm[rb].float().view(1, 1, -1)
                        ell_tilde = (ell_bar - beta_hat.unsqueeze(1)) * mask_b
                        z_wt = ell_tilde.mean(dim=0)
                        alpha_bar_w = alpha_bar_mw.mean(dim=0)
                        psi, p_wk, omega_tilde, valid_cand = compute_psi_and_self_idf(
                            z_wt, alpha_bar_w, _cspans[rb]
                        )
                        bundles.append(
                            {
                                "ell_tilde": ell_tilde,
                                "alpha_bar_mw": alpha_bar_mw,
                                "z_wt": z_wt,
                                "psi": psi,
                                "p_wk": p_wk,
                                "omega_tilde": omega_tilde,
                                "valid_cand": valid_cand,
                            }
                        )
                    _qpw_cache[ts] = bundles
                    return bundles

                for v_name in variants:
                    cfg = var_cfgs[v_name]
                    if cfg.stage == "M0":
                        set_out = self._run_set_head_for_variant(
                            last_hidden=last_hidden,
                            h_suff=h_suff,
                            s_t=head_out_m0.s_t,
                            cand_scores=head_out_m0.cand_scores,
                            cand_valid_mask=cand_valid_mask,
                            token_to_cand=token_to_cand,
                            qk_layers=qk_layers,
                        )
                        for rb, orig_i in enumerate(chunk_idx):
                            k_i = len(chunk_packed[rb].cand_texts)
                            results[v_name][orig_i] = self._pack_variant_row(
                                head_out_m0.cand_scores[rb], k_i, suff_logits_cpu[rb], suff_probs_cpu[rb], set_out, rb
                            )
                        continue

                    if cfg.stage in ("M1a", "M1b"):
                        _, s_t = _get_m1(cfg.use_m1b_tail_temp or cfg.stage == "M1b", cfg.tau_sink)
                        cand_sc = pool_candidates_top_m(
                            s_t, cand_spans, top_m=self.model.heads.top_m, tau=self.model.heads.pool_tau
                        )
                        set_out = self._run_set_head_for_variant(
                            last_hidden=last_hidden,
                            h_suff=h_suff,
                            s_t=s_t,
                            cand_scores=cand_sc,
                            cand_valid_mask=cand_valid_mask,
                            token_to_cand=token_to_cand,
                            qk_layers=qk_layers,
                        )
                        for rb, orig_i in enumerate(chunk_idx):
                            k_i = len(chunk_packed[rb].cand_texts)
                            results[v_name][orig_i] = self._pack_variant_row(
                                cand_sc[rb], k_i, suff_logits_cpu[rb], suff_probs_cpu[rb], set_out, rb
                            )
                        continue

                    s_cal, cand_cal, cand_r0 = _get_m2(cfg.use_m1b_tail_temp, cfg.tau_sink, cfg.lambda_null)
                    if cfg.stage == "M2":
                        set_out = self._run_set_head_for_variant(
                            last_hidden=last_hidden,
                            h_suff=h_suff,
                            s_t=s_cal,
                            cand_scores=cand_cal,
                            cand_valid_mask=cand_valid_mask,
                            token_to_cand=token_to_cand,
                            qk_layers=qk_layers,
                        )
                        for rb, orig_i in enumerate(chunk_idx):
                            k_i = len(chunk_packed[rb].cand_texts)
                            results[v_name][orig_i] = self._pack_variant_row(
                                cand_cal[rb], k_i, suff_logits_cpu[rb], suff_probs_cpu[rb], set_out, rb
                            )
                        continue

                    qp_bundles = _get_qpost_word_bundle(cfg.tau_sink)
                    s_final_batch = cand_cal.clone()
                    s_ir_batch = cand_cal.clone()
                    m_set = int(self.model.set_head.m) if self.model.set_head is not None else 8
                    pi_batch = torch.zeros((bsz, m_set), dtype=torch.long, device=dev)
                    sv_batch = torch.zeros((bsz, m_set), dtype=torch.bool, device=dev)

                    for rb in range(bsz):
                        k_i = len(chunk_packed[rb].cand_texts)
                        sc_1a_row = cand_cal[rb, :k_i]
                        sc_r0_row = cand_r0[rb, :k_i]
                        delta_hop = (sc_1a_row - sc_r0_row).clamp(min=0.0)
                        p_bridge = torch.sigmoid((delta_hop - 0.35) / 0.25)

                        wb = qp_bundles[rb]
                        if wb is None or k_i == 0 or not bool(wb["valid_cand"].any()):
                            s_final_row = sc_1a_row
                            s_ir_row = sc_1a_row
                        else:
                            z_use = wb["z_wt"]
                            psi_use = wb["psi"]
                            p_use = wb["p_wk"]
                            om_use = wb["omega_tilde"]
                            valid_cand = wb["valid_cand"]

                            if cfg.use_m7_qr_bridge:
                                alpha_m = (wb["alpha_bar_mw"] * om_use.unsqueeze(0)).sum(dim=1)
                                w_qr = (alpha_m - 0.10).clamp(min=0.0).pow(2) + 1e-4
                                w_qr = w_qr / w_qr.sum().clamp(min=1e-12)
                                z_use = (w_qr.view(-1, 1, 1) * wb["ell_tilde"]).sum(dim=0)
                                alpha_bar_w_qr = (w_qr.unsqueeze(1) * wb["alpha_bar_mw"]).sum(dim=0)
                                psi_use, p_use, om_use, valid_cand = compute_psi_and_self_idf(
                                    z_use, alpha_bar_w_qr, cand_spans[rb]
                                )

                            ws = cfg.word_scorer
                            s_upr_row, delta_comp = compute_m4_upr_and_delta_comp(
                                p_use, om_use, sc_1a_row, valid_cand=valid_cand, eta=0.05
                            )
                            if ws == "M3":
                                s_qp = torch.where(
                                    valid_cand,
                                    (om_use.unsqueeze(1) * psi_use).sum(dim=0),
                                    torch.full_like(sc_1a_row, -1e4),
                                )
                                g_1hop = 1.0
                            elif ws == "M4":
                                s_qp = s_upr_row
                                g_1hop = math.exp(-1.5 * delta_comp)
                            elif ws == "M5":
                                s_qp = compute_m5_ftz_tfc2(psi_use, om_use, valid_cand=valid_cand, k1=1.5)
                                g_1hop = 1.0
                            elif ws == "M6":
                                s_qp = compute_m6_ot_scores(z_use, om_use, cand_spans[rb])
                                g_1hop = 1.0
                            else:
                                raise ValueError(f"Unknown word_scorer={ws!r}")

                            z_bridge = None
                            if cfg.use_m7_qr_bridge or cfg.use_m8_neumann:
                                br_qk_row = [
                                    (qk_by_slot[s][0][rb], qk_by_slot[s][1][rb])
                                    for s in self.bridge_slots
                                    if s in qk_by_slot
                                ]
                                g_causal, z_bridge = compute_causal_cone_bridge_matrix(
                                    br_qk_row,
                                    s_cal[rb],
                                    cand_spans[rb],
                                    num_key_value_groups=self.num_kv_groups,
                                    scaling=self.scaling,
                                )
                                if cfg.use_m7_qr_bridge:
                                    br_attn_row = [attn_tail_layers[s][rb] for s in self.bridge_slots]
                                    jsd_rh = compute_rank_hop_jsd(br_attn_row, cand_spans[rb])
                                    g_1hop = math.exp(-1.5 * delta_comp - 2.0 * max(0.0, jsd_rh - 0.08))
                                    g_mhop = 1.0 - g_1hop
                                    s_qp = apply_m7_masked_tropical_relaxation(
                                        s_qp, g_causal, g_mhop=g_mhop, beta_link=0.50, delta_hop=0.50, n_steps=2
                                    )

                            s_qp_hat = align_median_iqr(s_qp, sc_1a_row, valid_cand=valid_cand)
                            s_final_row = torch.where(
                                valid_cand,
                                sc_1a_row
                                + float(cfg.lambda_qp) * float(g_1hop) * (1.0 - p_bridge) * (s_qp_hat - sc_1a_row),
                                torch.full_like(sc_1a_row, -1e4),
                            )
                            if cfg.use_m8_neumann and z_bridge is not None:
                                s_ir_row, _ = apply_m8_neumann_smoother(
                                    s_final_row, z_bridge, alpha_reg=cfg.alpha_reg, n_steps=3
                                )
                                s_ir_row = torch.where(valid_cand, s_ir_row, torch.full_like(s_ir_row, -1e4))
                            else:
                                s_ir_row = s_final_row

                        s_final_batch[rb, :k_i] = s_final_row
                        s_ir_batch[rb, :k_i] = s_ir_row
                        pi_r, sv_r = select_hop_protected_top_m(s_final_row, sc_1a_row, delta_hop, m=m_set)
                        pi_batch[rb] = pi_r
                        sv_batch[rb] = sv_r

                    set_out = self._run_set_head_for_variant(
                        last_hidden=last_hidden,
                        h_suff=h_suff,
                        s_t=s_cal,
                        cand_scores=s_final_batch,
                        cand_valid_mask=cand_valid_mask,
                        token_to_cand=token_to_cand,
                        qk_layers=qk_layers,
                        pi=pi_batch,
                        slot_valid=sv_batch,
                    )
                    for rb, orig_i in enumerate(chunk_idx):
                        k_i = len(chunk_packed[rb].cand_texts)
                        results[v_name][orig_i] = self._pack_variant_row(
                            s_final_batch[rb],
                            k_i,
                            suff_logits_cpu[rb],
                            suff_probs_cpu[rb],
                            set_out,
                            rb,
                            ranked_scores_override=s_ir_batch[rb],
                        )

                self._clear_buffers()
                del attn_tail_layers, qk_layers, last_hidden, r_orig, h_suff

            return {v: [r for r in results[v] if r is not None] for v in variants}
        finally:
            self._active = False
            self._clear_buffers()
            self.model.config.cand_bi_use_flex = prev_flex
            if not was_attached:
                self.detach()


def _default_config_for_variant(v_name: str) -> ZeroTrainConfig:
    if v_name == "M0":
        return ZeroTrainConfig(stage="M0")
    if v_name == "M1a":
        return ZeroTrainConfig(stage="M1a", tau_sink=0.05, use_m1b_tail_temp=False)
    if v_name == "M1b":
        return ZeroTrainConfig(stage="M1b", tau_sink=0.05, use_m1b_tail_temp=True)
    if v_name == "M2":
        return ZeroTrainConfig(stage="M2", tau_sink=0.05, lambda_null=0.50)
    if v_name == "M3":
        return ZeroTrainConfig(stage="M3", tau_sink=0.05, lambda_null=0.50, lambda_qp=0.35, word_scorer="M3")
    if v_name == "M4":
        return ZeroTrainConfig(stage="M4", tau_sink=0.05, lambda_null=0.50, lambda_qp=0.35, word_scorer="M4")
    if v_name == "M5":
        return ZeroTrainConfig(stage="M5", tau_sink=0.05, lambda_null=0.50, lambda_qp=0.35, word_scorer="M5")
    if v_name == "M6":
        return ZeroTrainConfig(stage="M6", tau_sink=0.05, lambda_null=0.50, lambda_qp=0.35, word_scorer="M6")
    if v_name == "M7":
        return ZeroTrainConfig(
            stage="M7", tau_sink=0.05, lambda_null=0.50, lambda_qp=0.35, word_scorer="M3", use_m7_qr_bridge=True
        )
    if v_name == "M8":
        return ZeroTrainConfig(
            stage="M8",
            tau_sink=0.05,
            lambda_null=0.50,
            lambda_qp=0.35,
            word_scorer="M3",
            use_m7_qr_bridge=True,
            use_m8_neumann=True,
            alpha_reg=0.10,
        )
    if v_name == "M9":
        raise ValueError("M9 requires an explicit ZeroTrainConfig entry in configs['M9']")
    return ZeroTrainConfig(stage="M0")
