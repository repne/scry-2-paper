"""Scry 2 Evaluation Harness: 3-Seed Item-Mean Paired CIs, Out-of-Fold Tune Calibration,
and Multi-Round Frontier Open-Corpus Retrieval (`BM25` and Dense `BGE-M3`).

Enforces:
  1. `assert_v2_locks` / `assert_pool_v2_locks` everywhere (zero sealed leakage).
  2. All thresholds (`tau_f1`, `T_set`, Platt `suff_temperature/suff_bias`, `tau_stop`, and
     open-corpus final-round policy) are fit strictly on `musique_dev_tune` (`N=1,208`) or
     `2wiki_varcard_dev` (`N=1,000`) — never on `musique_dev_eval`.
  3. 3-Seed Statistical Rule: computes per-item 3-seed means
     `y_bar_i = (1/3) sum_{s in {42,43,44}} y_{i,s}` across the `N` independent items (never pooling
     `3 * N` correlated rows) with deterministic paired two-sided 95% bootstrap CIs
     (`B = 10,000`, `seed = 20261211`) + paired studentized t-CI (and exact Tango CI when `S = 1`
     binary).
"""

from __future__ import annotations

import itertools
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.data.bm25 import FastSparseBM25
from scry.data.open_corpus import run_turn2_bm25_union
from scry.data.v2_locks import assert_pool_v2_locks
from scry.eval.metrics import (
    paired_binary_noninferiority,
    select_dynamic_indices,
    select_topk_indices,
)

SUBSETS_162: List[Tuple[int, ...]] = [
    s for c in range(1, 5) for s in itertools.combinations(range(8), c)
]
assert len(SUBSETS_162) == 162


def _build_fbeta_matrix_162(beta: float) -> np.ndarray:
    b2 = float(beta) ** 2
    mat = np.zeros((162, 162), dtype=np.float32)
    sets = [set(s) for s in SUBSETS_162]
    for i, si in enumerate(sets):
        for j, sj in enumerate(sets):
            tp = len(si & sj)
            if tp > 0:
                prec = tp / float(len(si))
                rec = tp / float(len(sj))
                mat[i, j] = (1.0 + b2) * prec * rec / (b2 * prec + rec)
    return mat


F1_MAT_162: np.ndarray = _build_fbeta_matrix_162(1.0)
F2_MAT_162: np.ndarray = _build_fbeta_matrix_162(2.0)

TAU_F1_GRID: np.ndarray = np.unique(
    np.round(np.concatenate([np.geomspace(1e-4, 0.1, 80), np.linspace(0.05, 0.99, 95)]), 6)
)


# ---------------------------------------------------------------------------
# 1. 3-Seed Per-Item-Mean Paired 95% Bootstrap + Studentized / Tango CIs
# ---------------------------------------------------------------------------


def paired_item_mean_ci(
    ref_per_seed: Sequence[Sequence[float]],
    cand_per_seed: Sequence[Sequence[float]],
    margin_pp: float = 0.0,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """Compute paired two-sided 95% CI on per-item means `y_bar_i = mean_s(y_{i,s})` across `N` independent items.

    `ref_per_seed` and `cand_per_seed` each have shape `[S, N]` (with `S >= 1`, e.g., `S=3` seeds
    or `S=1` single seed; values in `{0, 1}` or `[0, 1]`). Never pools `S * N` rows!
    """
    ref_arr = np.asarray(ref_per_seed, dtype=np.float64)
    cand_arr = np.asarray(cand_per_seed, dtype=np.float64)
    if ref_arr.ndim == 1:
        ref_arr = ref_arr[None, :]
    if cand_arr.ndim == 1:
        cand_arr = cand_arr[None, :]
    if ref_arr.shape[1] != cand_arr.shape[1]:
        raise ValueError(f"Item count mismatch: ref N={ref_arr.shape[1]} vs cand N={cand_arr.shape[1]}")

    n = int(ref_arr.shape[1])
    if n == 0:
        return {"n": 0}

    ref_bar = ref_arr.mean(axis=0)  # [N]
    cand_bar = cand_arr.mean(axis=0)  # [N]
    diff = (cand_bar - ref_bar) * 100.0  # in percentage points

    mean_ref = float(ref_bar.mean() * 100.0)
    mean_cand = float(cand_bar.mean() * 100.0)
    diff_pp = float(diff.mean())
    se_pp = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    # Normal/studentized 95% CI (for N >= 500, t_{0.975, N-1} = 1.960..1.965)
    t_crit = 1.959963984540054
    t_lo = diff_pp - t_crit * se_pp
    t_hi = diff_pp + t_crit * se_pp

    # Deterministic paired bootstrap over the N independent items
    rng = np.random.default_rng(int(seed))
    # Chunked bootstrap for low peak RAM at B=10,000, N=3,000
    boot_means = np.empty((n_boot,), dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        ed = min(n_boot, st + chunk)
        idx = rng.integers(0, n, size=(ed - st, n))
        boot_means[st:ed] = diff[idx].mean(axis=1)
    b_lo = float(np.quantile(boot_means, 0.025))
    b_hi = float(np.quantile(boot_means, 0.975))

    out: Dict[str, Any] = {
        "n": n,
        "n_seeds_ref": int(ref_arr.shape[0]),
        "n_seeds_cand": int(cand_arr.shape[0]),
        "reference_pct": round(mean_ref, 3),
        "candidate_pct": round(mean_cand, 3),
        "diff_pp": round(diff_pp, 3),
        "se_pp": round(se_pp, 4),
        "boot_95_ci_pp": [round(b_lo, 3), round(b_hi, 3)],
        "t_95_ci_pp": [round(t_lo, 3), round(t_hi, 3)],
        "superior_95": bool(b_lo > 0.0),
        "margin_pp": float(margin_pp),
        "noninferior_at_margin": bool(b_lo > -abs(float(margin_pp))),
    }

    # When both are single-seed binary vectors, also attach exact paired Tango 95% CI!
    if (
        ref_arr.shape[0] == 1
        and cand_arr.shape[0] == 1
        and set(np.unique(ref_arr)).issubset({0.0, 1.0})
        and set(np.unique(cand_arr)).issubset({0.0, 1.0})
    ):
        tango = paired_binary_noninferiority(
            [int(x) for x in ref_arr[0]],
            [int(x) for x in cand_arr[0]],
            margin_pp=float(margin_pp),
        )
        out["tango_95_ci_pp"] = tango["tango_95_ci_pp"]
        out["tango_superior_95"] = bool(tango["superior_95"])
    return out


# ---------------------------------------------------------------------------
# 2. Zero-`tau_sel` Head 1B Subset Decoders & Strict Tune-Only Calibration
# ---------------------------------------------------------------------------


def decode_head1b_modes(
    top8_orig_indices: Sequence[int],
    subset_logits_162: Sequence[float],
    temperature: float = 1.0,
    k_gold: int = 2,
    card_bias: Optional[Sequence[float]] = None,
    map_card_bias: Optional[Sequence[float]] = None,
    map_card_bias_delta: Optional[Sequence[float]] = None,
) -> Dict[str, List[int]]:
    """Decode `Head 1B`'s `162`-subset logits under all zero-`tau_sel` operating modes:
      - `fixed_k_gold`: `argmax_{|S| == min(4, k_gold)} F(S)`
      - `bayes_f1`: `argmax_S sum_{S'} P_full(S') F1(S, S')`
      - `bayes_f2`: `argmax_S sum_{S'} P_full(S') F2(S, S')`
      - `map`: exact 0-1 Bayes-optimal `argmax_S P_cal(S) = argmax_S (F(S) + set_card_bias[|S|-1])`
      - `map_debiased`: `argmax_S (F(S) + map_card_bias[|S|-1])` where
        `map_card_bias[c-1] = set_card_bias[c-1] - tau_prior * log(pi_tune(c))` (strictly tune-fit).

    NOTE on `card_bias`: pass `card_bias` ONLY when `subset_logits_162` are unshifted raw `F(S)`.
    When `subset_logits_162` already includes `set_card_bias[|S|-1]`, pass `card_bias=None` (and
    pass `map_card_bias_delta` for `map_debiased`) so `set_card_bias` is applied strictly once.
    """
    t = max(float(temperature), 1e-4)
    raw_logits = np.asarray(subset_logits_162, dtype=np.float64).copy()
    cal_logits = raw_logits.copy()
    if card_bias is not None:
        cb = np.asarray(card_bias, dtype=np.float64)
        if cb.shape[0] != 4:
            raise ValueError(f"Expected card_bias of length 4, got {cb.shape}")
        for si, s in enumerate(SUBSETS_162):
            cal_logits[si] += float(cb[len(s) - 1])
    scaled_logits = cal_logits / t
    probs = np.exp(scaled_logits - scaled_logits.max())
    probs /= probs.sum()

    k_tgt = max(1, min(4, int(k_gold)))
    valid_k = [si for si, s in enumerate(SUBSETS_162) if len(s) == k_tgt]
    si_kg = max(valid_k, key=lambda si: float(scaled_logits[si]))
    si_f1 = int(np.argmax(probs @ F1_MAT_162.T))
    si_f2 = int(np.argmax(probs @ F2_MAT_162.T))
    si_map = int(np.argmax(cal_logits))

    if map_card_bias is not None and card_bias is not None:
        mcb = np.asarray(map_card_bias, dtype=np.float64)
        if mcb.shape[0] != 4:
            raise ValueError(f"Expected map_card_bias of length 4, got {mcb.shape}")
        deb_logits = raw_logits.copy()
        for si, s in enumerate(SUBSETS_162):
            deb_logits[si] += float(mcb[len(s) - 1])
        si_map_deb = int(np.argmax(deb_logits))
    elif map_card_bias_delta is not None:
        dcb = np.asarray(map_card_bias_delta, dtype=np.float64)
        if dcb.shape[0] != 4:
            raise ValueError(f"Expected map_card_bias_delta of length 4, got {dcb.shape}")
        deb_logits = cal_logits.copy()
        for si, s in enumerate(SUBSETS_162):
            deb_logits[si] += float(dcb[len(s) - 1])
        si_map_deb = int(np.argmax(deb_logits))
    else:
        si_map_deb = si_map

    def _map(si: int) -> List[int]:
        return [int(top8_orig_indices[r]) for r in SUBSETS_162[si] if r < len(top8_orig_indices)]

    return {
        "fixed_k_gold": _map(si_kg),
        "bayes_f1": _map(si_f1),
        "bayes_f2": _map(si_f2),
        "map": _map(si_map),
        "map_debiased": _map(si_map_deb),
    }


def fit_head1b_map_prior_debiasing_on_tune(
    tune_items: Sequence[Dict[str, Any]],
    tune_preds: Sequence[Dict[str, Any]],
    set_card_bias: Optional[Sequence[float]] = None,
    tau_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fit `tau_prior in linspace(0, 1, 101)` strictly on `musique_dev_tune` Exact-Set EM (ZERO `2Wiki`/`eval` access).

    Computes empirical `pi_tune(c)` (`c in 1..4`) from `tune_items` gold cardinalities, evaluates
    `argmax_S (F(S) + set_card_bias[|S|-1] - tau_prior * log(pi_tune(|S|)))` across `tau_grid`,
    and selects `tau_prior` maximizing Exact-Set EM on `tune_items` (ties broken toward smaller `tau_prior`).
    """
    from scry.models.set_head import compute_map_card_bias

    assert_pool_v2_locks(tune_items, context="fit_head1b_map_prior_debiasing_on_tune")
    n = len(tune_items)
    if n == 0 or len(tune_preds) != n:
        return {}

    counts = [0, 0, 0, 0]
    for it in tune_items:
        g_len = len(it.get("gold_indices") or [])
        if 1 <= g_len <= 4:
            counts[g_len - 1] += 1
        elif g_len > 4:
            counts[3] += 1
    tot = max(1, sum(counts))
    pi_tune = [round(c / float(tot), 8) for c in counts]

    # Resolve base set_card_bias
    base_cb: List[float] = (
        [float(x) for x in set_card_bias]
        if set_card_bias is not None
        else [float(x) for x in (tune_preds[0].get("set_card_bias") or [0.0, 0.0, 0.0, 0.0])]
    )

    # Pre-extract calibrated logits `[N, 162]` (`F(S) + set_card_bias[|S|-1]`) and target gold subset indices
    sub_card_idx = np.array([len(s) - 1 for s in SUBSETS_162], dtype=np.int64)
    cal_logits_list: List[np.ndarray] = []
    gold_sub_idx: List[int] = []
    sub_to_idx = {s: i for i, s in enumerate(SUBSETS_162)}

    has_any_1b = False
    for it, pred in zip(tune_items, tune_preds):
        has_raw = pred.get("raw_subset_logits_162") is not None
        has_sub = pred.get("subset_logits_162") is not None
        if not (has_raw or has_sub):
            cal_logits_list.append(np.full(162, -1e4, dtype=np.float64))
            gold_sub_idx.append(-1)
            continue
        has_any_1b = True
        scores = [float(x) for x in pred["scores"]]
        top8 = list(pred.get("top8_indices") or select_topk_indices(scores, k=min(8, len(scores))))
        if has_raw:
            lg = np.asarray(pred["raw_subset_logits_162"], dtype=np.float64).copy()
            cb_use = set_card_bias if set_card_bias is not None else pred.get("set_card_bias")
            if cb_use is not None:
                cb_arr = np.asarray(cb_use, dtype=np.float64)
                lg = lg + cb_arr[sub_card_idx]
        else:
            lg = np.asarray(pred["subset_logits_162"], dtype=np.float64).copy()
        cal_logits_list.append(lg)

        gold = set(int(x) for x in it["gold_indices"])
        top8_map = {int(orig_i): slot for slot, orig_i in enumerate(top8)}
        if gold and all(g in top8_map for g in gold) and len(gold) <= 4:
            key = tuple(sorted(top8_map[g] for g in gold))
            gold_sub_idx.append(sub_to_idx.get(key, -1))
        else:
            gold_sub_idx.append(-1)

    if not has_any_1b:
        return {}

    cal_mat = np.stack(cal_logits_list, axis=0)  # [N, 162]
    y_arr = np.asarray(gold_sub_idx, dtype=np.int64)  # [N]
    grid = np.linspace(0.0, 1.0, 101) if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)

    best_tau = 0.0
    best_em = -1.0
    em_at_0 = 0.0
    for tp_val in grid:
        tp = float(tp_val)
        _, delta_b = compute_map_card_bias(base_cb, pi_tune, tp)
        delta_arr = np.asarray(delta_b, dtype=np.float64)[sub_card_idx]  # [162]
        preds_idx = np.argmax(cal_mat + delta_arr[None, :], axis=1)
        em = float(np.mean((y_arr >= 0) & (preds_idx == y_arr)))
        if abs(tp) < 1e-12:
            em_at_0 = em
        if em > best_em + 1e-12:
            best_em = em
            best_tau = round(tp, 6)

    best_map_cb, best_delta_cb = compute_map_card_bias(base_cb, pi_tune, best_tau)
    return {
        "tau_prior": best_tau,
        "pi_tune": pi_tune,
        "pi_tune_counts": counts,
        "set_card_bias": [round(float(x), 6) for x in base_cb],
        "map_card_bias": best_map_cb,
        "map_card_bias_delta": best_delta_cb,
        "tune_map_exact_set_pct": round(100.0 * em_at_0, 3),
        "tune_map_debiased_exact_set_pct": round(100.0 * best_em, 3),
    }


def fit_head1b_temperature_and_card_bias_on_tune(
    raw_subset_logits_list: Sequence[Sequence[float]],
    gold_subset_idx_list: Sequence[int],
    gold_ranks_list: Optional[Sequence[Sequence[int]]] = None,
    gold_totals_list: Optional[Sequence[int]] = None,
    init_card_bias: Optional[Sequence[float]] = None,
) -> Tuple[float, List[float]]:
    """Jointly fit `(T_set > 0, set_card_bias[0..3])` strictly on `musique_dev_tune` via L-BFGS.

    Optimizes untruncated subset NLL + `0.5 * (1 - expected_F1)` with gauge pinned at
    `b_card[1] = 0.0` (`|S| = 2` anchor) so importance-weighted Head 1B logits are debiased
    cleanly without touching `musique_dev_eval`.
    """
    n_all = len(raw_subset_logits_list)
    if n_all == 0:
        return 1.0, [0.0, 0.0, 0.0, 0.0]

    logits_np = np.stack([np.asarray(lg, dtype=np.float32) for lg in raw_subset_logits_list], axis=0)
    y_np = np.asarray([int(y) for y in gold_subset_idx_list], dtype=np.int64)
    has_y_mask = y_np >= 0
    if not np.any(has_y_mask):
        return 1.0, [0.0, 0.0, 0.0, 0.0]

    f1_targets = np.zeros((n_all, 162), dtype=np.float32)
    for i in range(n_all):
        if gold_ranks_list is not None and gold_totals_list is not None:
            g_r = set(int(r) for r in gold_ranks_list[i])
            g_tot = max(1, int(gold_totals_list[i]))
            for si, s in enumerate(SUBSETS_162):
                tp = len(g_r.intersection(s))
                f1_targets[i, si] = (2.0 * tp / (len(s) + g_tot)) if tp > 0 else 0.0
        elif y_np[i] >= 0:
            f1_targets[i] = F1_MAT_162[int(y_np[i])]

    sub_card_idx = torch.tensor([len(s) - 1 for s in SUBSETS_162], dtype=torch.long)
    logits_t = torch.from_numpy(logits_np)
    y_t = torch.from_numpy(y_np)
    has_y_t = torch.from_numpy(has_y_mask)
    f1_t = torch.from_numpy(f1_targets)

    init_b = np.zeros(4, dtype=np.float32) if init_card_bias is None else np.asarray(init_card_bias, dtype=np.float32)
    init_b = init_b - init_b[1]  # pin |S|=2 gauge at 0.0

    with torch.inference_mode(False), torch.enable_grad():
        log_t = torch.zeros((), dtype=torch.float32, requires_grad=True)
        # Optimize [b_1, b_3, b_4] with b_2 pinned to 0.0 for identifiable gauge
        free_b = torch.tensor([float(init_b[0]), float(init_b[2]), float(init_b[3])], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([log_t, free_b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

        def _full_bias() -> torch.Tensor:
            z = torch.zeros(1, dtype=torch.float32)
            return torch.cat([free_b[0:1], z, free_b[1:2], free_b[2:3]], dim=0)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_t).clamp(0.05, 20.0)
            cb = _full_bias()
            cal_logits = (logits_t + cb[sub_card_idx].unsqueeze(0)) / temp
            log_p = F.log_softmax(cal_logits, dim=-1)
            p = torch.exp(log_p)
            nll = torch.zeros((n_all,), dtype=torch.float32)
            nll[has_y_t] = -log_p[has_y_t, y_t[has_y_t]]
            exp_f1_loss = 1.0 - (p * f1_t).sum(dim=-1)
            loss = (nll + 0.5 * exp_f1_loss).mean() + 1e-4 * (free_b ** 2).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        t_out = round(float(torch.exp(log_t).clamp(0.05, 20.0).item()), 6)
        b_out = [round(float(x), 6) for x in _full_bias().detach().tolist()]
    return t_out, b_out


# Exact 4x4 expected F1 matrix for 1D prefix cardinality c in {1,2,3,4} vs true c' in {1,2,3,4}:
# F1(c, c') = 2 * min(c, c') / (c + c') under prefix nesting.
COUNT_F1_MAT_4X4: np.ndarray = np.array(
    [[2.0 * min(c, cp) / float(c + cp) for cp in range(1, 5)] for c in range(1, 5)],
    dtype=np.float64,
)


def fit_head1c_count_calibration_on_tune(
    count_logits_list: Sequence[Sequence[float]],
    gold_counts_list: Sequence[int],
) -> Tuple[float, List[float]]:
    """Fit `(T_count > 0, count_card_bias[0..3])` for `Head 1C` strictly on `musique_dev_tune` (`sufficient==1`).

    Pins gauge `count_card_bias[1] = 0.0` (`|S|=2` anchor) matching `Head 1B`'s `(T_set, set_card_bias)`
    so `Head 1B` vs `Head 1C` comparisons are 100% matched in post-hoc tune calibration.
    """
    n_all = len(count_logits_list)
    if n_all == 0:
        return 1.0, [0.0, 0.0, 0.0, 0.0]

    logits_t = torch.tensor(
        np.stack([np.asarray(lg, dtype=np.float32) for lg in count_logits_list], axis=0),
        dtype=torch.float32,
    )
    y_t = torch.tensor([max(1, min(4, int(c))) - 1 for c in gold_counts_list], dtype=torch.long)

    with torch.inference_mode(False), torch.enable_grad():
        log_t = torch.zeros((), dtype=torch.float32, requires_grad=True)
        free_b = torch.zeros((3,), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([log_t, free_b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

        def _full_bias() -> torch.Tensor:
            z = torch.zeros(1, dtype=torch.float32)
            return torch.cat([free_b[0:1], z, free_b[1:2], free_b[2:3]], dim=0)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_t).clamp(0.05, 20.0)
            cal_logits = (logits_t + _full_bias().unsqueeze(0)) / temp
            loss = F.cross_entropy(cal_logits, y_t) + 1e-4 * (free_b ** 2).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        t_out = round(float(torch.exp(log_t).clamp(0.05, 20.0).item()), 6)
        b_out = [round(float(x), 6) for x in _full_bias().detach().tolist()]
    return t_out, b_out


def decode_head1c_count(
    count_logits: Sequence[float],
    t_count: float = 1.0,
    count_card_bias: Optional[Sequence[float]] = None,
    bayes_f1: bool = True,
) -> int:
    """Decode calibrated `Head 1C` cardinality `c_hat in {1, 2, 3, 4}` (Bayes-F1 optimal or MAP)."""
    lg = np.asarray(count_logits, dtype=np.float64).copy()
    if count_card_bias is not None:
        cb = np.asarray(count_card_bias, dtype=np.float64)
        if cb.shape[0] == lg.shape[0]:
            lg = lg + cb
    t = max(float(t_count), 1e-4)
    lg = lg / t
    probs = np.exp(lg - lg.max())
    probs /= probs.sum()
    if bayes_f1 and probs.shape[0] == 4:
        exp_f1 = COUNT_F1_MAT_4X4 @ probs
        return int(np.argmax(exp_f1)) + 1
    return max(1, min(4, int(np.argmax(probs)) + 1))


def fit_head1b_temperature_on_tune(
    subset_logits_list: Sequence[Sequence[float]],
    gold_subset_idx_list: Sequence[int],
) -> float:
    """Fit scalar temperature `T_set > 0` minimizing NLL of `softmax(F(S) / T_set)` strictly on `musique_dev_tune`."""
    valid = [
        (np.asarray(lg, dtype=np.float64), int(y))
        for lg, y in zip(subset_logits_list, gold_subset_idx_list)
        if int(y) >= 0
    ]
    if not valid:
        return 1.0
    logits_t = torch.tensor(np.stack([v[0] for v in valid], axis=0), dtype=torch.float32)
    y_t = torch.tensor([v[1] for v in valid], dtype=torch.long)

    log_t = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50)

    def _closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.05, 20.0)
        loss = F.cross_entropy(logits_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(log_t).clamp(0.05, 20.0).item()), 6)


def fit_tau_f1_on_tune_records(
    tune_records: Sequence[Dict[str, Any]],
    clamped_2_4: bool = True,
) -> float:
    """Fit F1-optimal probability/normalized-score threshold strictly on `musique_dev_tune`."""
    assert_pool_v2_locks(tune_records, context="fit_tau_f1_on_tune")
    f1_sum = np.zeros(len(TAU_F1_GRID), dtype=np.float64)
    for it in tune_records:
        scores = [float(x) for x in it["scores"]]
        probs = it.get("probs")
        if probs is None:
            # Min-max normalize scores for score-only rankers (e.g. jina-v3 / QRRanker-4B)
            lo, hi = min(scores), max(scores)
            probs = [(s - lo) / max(hi - lo, 1e-8) for s in scores]
        else:
            probs = [float(x) for x in probs]
        gold = set(int(x) for x in it["gold_indices"])
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
        k_f1 = [0.0] * (len(order) + 1)
        tp = 0
        for k in range(1, len(order) + 1):
            if order[k - 1] in gold:
                tp += 1
            k_f1[k] = (2.0 * tp / (k + len(gold))) if tp > 0 else 0.0
        p_arr = np.asarray([probs[j] for j in order], dtype=np.float64)
        counts = (p_arr[:, None] >= TAU_F1_GRID[None, :]).sum(axis=0)
        ks = np.clip(counts, 2 if clamped_2_4 else 1, min(4, len(order)) if clamped_2_4 else len(order))
        for gi in range(len(TAU_F1_GRID)):
            f1_sum[gi] += k_f1[int(ks[gi])]
    return float(TAU_F1_GRID[int(np.argmax(f1_sum))])


# ---------------------------------------------------------------------------
# 3. `T = 3` Open-Corpus `MuSiQue` (`~102K` Bank) with `0.0x` Hard Term Exclusion
# ---------------------------------------------------------------------------


def _filter_unqueried_bridge_terms(
    bridge_terms: Sequence[Tuple[str, float]],
    queried_terms: set[str],
) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Apply `0.0x` exclusion of previously queried bridge terms across open-corpus rounds."""
    filtered: List[Tuple[str, float]] = []
    added_keys: List[str] = []
    for term, wt in bridge_terms or []:
        t_key = str(term).strip().lower()
        if not t_key or t_key in queried_terms or float(wt) <= 0.0:
            continue
        filtered.append((str(term), float(wt)))
        added_keys.append(t_key)
    return filtered, added_keys


def _select_final_pids_by_policy(
    pred: Dict[str, Any],
    pool_pids: Sequence[int],
    policy: str,
    tau_sel: float,
    tau_stop: float,
    t_set: float = 1.0,
    card_bias: Optional[Sequence[float]] = None,
    tau_f1_2_4: Optional[float] = None,
    tau_f1_1_4: Optional[float] = None,
) -> List[int]:
    """Select final open-corpus PIDs under dev-locked final-round policy:
      - `always_head1b_f2`: always use Head 1B `bayes_f2` (fallback to dynamic `tau_sel` if Head 1B absent)
      - `always_head1b_f1`: always use Head 1B `bayes_f1` ($F_1$-matched to `tau_f1_ext`)
      - `head2_gated_head1b_f2`: use Head 1B `bayes_f2` when `p_sufficient >= tau_stop`, else `Head1A_top4`
      - `head1a_tau_f1` / `v1_tau_f1`: Head 1A `[2,4]`-clamped using `musique_dev_tune`-fitted `tau_f1_2_4`
      - `head1a_tau_f1_1_4`: Head 1A `[1,4]`-clamped using `musique_dev_tune`-fitted `tau_f1_1_4`
      - `v1_tau_sel`: Stage-1 dynamic `[2,4]`-clamped `tau_sel`
      - `always_head1a_top4` / `top4`: fixed `Head1A_top4`
      - `tau_f1_ext` / `tau_f1_ext_2_4`: external ranker `[2,4]`-clamped using `tau_f1_2_4`
      - `tau_f1_ext_1_4`: external ranker `[1,4]`-clamped using `tau_f1_1_4`
      - `beam_native`: native variable-step `BEAM` selection (`pred["beam_selected"]`)
    """
    scores = [float(x) for x in pred["scores"]]
    probs = [float(x) for x in pred["probs"]] if pred.get("probs") is not None else None
    if probs is None and scores:
        lo, hi = min(scores), max(scores)
        probs_norm: Optional[List[float]] = [(s - lo) / max(hi - lo, 1e-8) for s in scores]
    else:
        probs_norm = probs
    top4_local = select_topk_indices(scores, k=4)

    if policy in ("always_head1a_top4", "top4"):
        return [int(pool_pids[j]) for j in top4_local]
    if policy == "beam_native":
        bsel = pred.get("beam_selected") or pred.get("selected_dynamic")
        if bsel:
            valid = [int(j) for j in bsel if 0 <= int(j) < len(pool_pids)]
            if valid:
                return [int(pool_pids[j]) for j in valid]
        t_use = float(tau_sel if tau_f1_2_4 is None else tau_f1_2_4)
        return [int(pool_pids[j]) for j in select_dynamic_indices(scores, probs=probs_norm, tau_sel=t_use, min_k=2, max_k=4)]
    if policy in ("tau_f1_ext", "tau_f1_ext_2_4", "head1a_tau_f1", "v1_tau_f1"):
        t_use = float(tau_sel if tau_f1_2_4 is None else tau_f1_2_4)
        sel_l = select_dynamic_indices(scores, probs=probs_norm, tau_sel=t_use, min_k=2, max_k=4)
        return [int(pool_pids[j]) for j in sel_l]
    if policy in ("tau_f1_ext_1_4", "head1a_tau_f1_1_4"):
        t_use = float(tau_sel if tau_f1_1_4 is None else tau_f1_1_4)
        sel_l = select_dynamic_indices(scores, probs=probs_norm, tau_sel=t_use, min_k=1, max_k=4)
        return [int(pool_pids[j]) for j in sel_l]

    has_raw = pred.get("raw_subset_logits_162") is not None
    has_sub = pred.get("subset_logits_162") is not None
    if policy == "v1_tau_sel" or (not has_raw and not has_sub):
        sel_l = select_dynamic_indices(scores, probs=probs_norm, tau_sel=tau_sel, min_k=2, max_k=4)
        return [int(pool_pids[j]) for j in sel_l]

    top8_local = list(pred.get("top8_indices") or select_topk_indices(scores, k=min(8, len(scores))))
    # Apply `set_card_bias` STRICTLY ONCE:
    #   - If `raw_subset_logits_162` is present, ALWAYS apply `card_bias` (or `pred["set_card_bias"]`) to raw logits.
    #   - Otherwise (`subset_logits_162` only), apply `card_bias` ONLY when `pred` does NOT carry `set_card_bias`.
    if has_raw:
        eff_cb = card_bias if card_bias is not None else pred.get("set_card_bias")
        dec = decode_head1b_modes(
            top8_local, pred["raw_subset_logits_162"], temperature=t_set, k_gold=2, card_bias=eff_cb
        )
    else:
        eff_cb = None if pred.get("set_card_bias") is not None else card_bias
        dec = decode_head1b_modes(
            top8_local,
            pred["subset_logits_162"],
            temperature=t_set,
            k_gold=2,
            card_bias=eff_cb,
        )
    if policy == "always_head1b_f1":
        return [int(pool_pids[j]) for j in dec["bayes_f1"]]
    if policy == "always_head1b_f2":
        return [int(pool_pids[j]) for j in dec["bayes_f2"]]
    if policy == "head2_gated_head1b_f2":
        ps = pred.get("p_sufficient")
        if (0.0 if ps is None else float(ps)) >= tau_stop:
            return [int(pool_pids[j]) for j in dec["bayes_f2"]]
        return [int(pool_pids[j]) for j in top4_local]
    raise ValueError(f"Unknown open-corpus final-round policy: {policy}")


def _passage_f1_pids(sel: Sequence[int], gold: Sequence[int]) -> float:
    s, g = set(int(x) for x in sel), set(int(x) for x in gold)
    if not s and not g:
        return 1.0
    if not s or not g:
        return 0.0
    tp = len(s & g)
    return (2.0 * tp / (len(s) + len(g))) if tp > 0 else 0.0


def run_t2_t3_2wiki_varcard_open_corpus(
    predictor: Any,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    top50_by_id: Dict[str, List[int]],
    meta_items: Sequence[Dict[str, Any]],
    policies: Sequence[str] = ("always_head1b_f2", "head2_gated_head1b_f2", "always_head1a_top4"),
    tau_sel: float = 0.25,
    tau_stop: float = 0.5,
    t_set: float = 1.0,
    card_bias: Optional[Sequence[float]] = None,
    k_pool: int = 20,
    log_every: int = 250,
) -> Dict[str, Any]:
    """Evaluate BOTH `T = 2` and `T = 3` (`0.0x` hard `queried_bridge_terms` mask) on `2wiki_varcard_dev` open-corpus BM25.

    Runs Turn-1, Turn-2, and Turn-3 `predict_pool` ONCE per item (carrying `keep_t = Head1A_top4`
    at `t < T` with hard `0.0x` exclusion of previously queried bridge terms across rounds) and
    scores every requested final-round policy at BOTH `T = 2` and `T = 3`, overall and stratified
    by `comparison` (`|Y+|=2`) vs `bridge_comparison` (`|Y+|=4`).
    """
    assert_pool_v2_locks(meta_items, context="t2_t3_2wiki_varcard_open_corpus")
    bp: List[str] = bank_pkg["bank_passages"]
    t0 = time.time()

    recs_t2: Dict[str, List[Dict[str, Any]]] = {pol: [] for pol in policies}
    recs_t3: Dict[str, List[Dict[str, Any]]] = {pol: [] for pol in policies}

    for idx, m in enumerate(meta_items):
        iid = str(m["item_id"])
        q = str(m["question"])
        qt = str(m["question_type"])
        gold = [int(x) for x in m["gold_bank_indices"]]
        g_set = set(gold)

        # Round 1
        r1_pool = [int(x) for x in top50_by_id[iid][:k_pool]]
        p1 = predictor.predict_pool(q, [bp[pid] for pid in r1_pool])
        keep1 = [r1_pool[j] for j in select_topk_indices(p1["scores"], k=4)]
        queried: set[str] = set()
        bt1, added1 = _filter_unqueried_bridge_terms(p1.get("bridge_terms") or [], queried)
        queried.update(added1)

        # Round 2 (`0.0x` hard mask on R1 queried terms, keep_1 carried)
        t2_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep1, bridge_terms=bt1, bm25=bm25, k_turn2=k_pool)
        k1_set = set(keep1)
        r2_pool = list(keep1) + [d for d in t2_new if d not in k1_set][: max(0, k_pool - len(keep1))]
        seen2 = set(r2_pool)
        for d in r1_pool:
            if len(r2_pool) >= k_pool:
                break
            if d not in seen2:
                r2_pool.append(d)
                seen2.add(d)
        p2 = predictor.predict_pool(q, [bp[pid] for pid in r2_pool])
        keep2 = [r2_pool[j] for j in select_topk_indices(p2["scores"], k=4)]
        bt2, added2 = _filter_unqueried_bridge_terms(p2.get("bridge_terms") or [], queried)
        queried.update(added2)

        # Round 3 (`0.0x` hard mask on R1+R2 queried terms, keep_2 carried)
        t3_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep2, bridge_terms=bt2, bm25=bm25, k_turn2=k_pool)
        k2_set = set(keep2)
        r3_pool = list(keep2) + [d for d in t3_new if d not in k2_set][: max(0, k_pool - len(keep2))]
        seen3 = set(r3_pool)
        for d in r2_pool:
            if len(r3_pool) >= k_pool:
                break
            if d not in seen3:
                r3_pool.append(d)
                seen3.add(d)
        p3 = predictor.predict_pool(q, [bp[pid] for pid in r3_pool])

        ps1 = 0.0 if p1.get("p_sufficient") is None else float(p1["p_sufficient"])
        ps2 = 0.0 if p2.get("p_sufficient") is None else float(p2["p_sufficient"])
        ps3 = 0.0 if p3.get("p_sufficient") is None else float(p3["p_sufficient"])

        for pol in policies:
            sel2 = _select_final_pids_by_policy(p2, r2_pool, pol, tau_sel, tau_stop, t_set, card_bias=card_bias)
            sel3 = _select_final_pids_by_policy(p3, r3_pool, pol, tau_sel, tau_stop, t_set, card_bias=card_bias)
            s2_set, s3_set = set(sel2), set(sel3)
            recs_t2[pol].append(
                {
                    "item_id": iid,
                    "question_type": qt,
                    "n_hops": int(m["n_hops"]),
                    "gold_bank_indices": gold,
                    "p_sufficient_t1": round(ps1, 6),
                    "p_sufficient_final": round(ps2, 6),
                    "head2_triggered": bool(ps2 >= tau_stop),
                    "pool_ceiling_hit": int(g_set.issubset(set(r2_pool))),
                    "chain_hit": int(g_set.issubset(s2_set)),
                    "exact_set_em": int(s2_set == g_set),
                    "passage_f1": round(_passage_f1_pids(sel2, gold), 6),
                    "selected_k": len(s2_set),
                    "selected_pids": sel2,
                }
            )
            recs_t3[pol].append(
                {
                    "item_id": iid,
                    "question_type": qt,
                    "n_hops": int(m["n_hops"]),
                    "gold_bank_indices": gold,
                    "p_sufficient_t1": round(ps1, 6),
                    "p_sufficient_final": round(ps3, 6),
                    "head2_triggered": bool(ps3 >= tau_stop),
                    "pool_ceiling_hit": int(g_set.issubset(set(r3_pool))),
                    "chain_hit": int(g_set.issubset(s3_set)),
                    "exact_set_em": int(s3_set == g_set),
                    "passage_f1": round(_passage_f1_pids(sel3, gold), 6),
                    "selected_k": len(s3_set),
                    "selected_pids": sel3,
                }
            )

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(meta_items)):
            p0 = policies[0]
            print(
                f"  [2Wiki VarCard T=2/T=3 BM25] {idx + 1}/{len(meta_items)} "
                f"T2={100.0 * np.mean([r['chain_hit'] for r in recs_t2[p0]]):.2f}% "
                f"T3={100.0 * np.mean([r['chain_hit'] for r in recs_t3[p0]]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    def _agg_vc(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "pool_ceiling_pct": round(100.0 * float(np.mean([r["pool_ceiling_hit"] for r in sub])), 3),
            "chain_recall_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in sub])), 3),
            "exact_set_em_pct": round(100.0 * float(np.mean([r["exact_set_em"] for r in sub])), 3),
            "passage_f1_pct": round(100.0 * float(np.mean([r["passage_f1"] for r in sub])), 3),
            "mean_k": round(float(np.mean([r["selected_k"] for r in sub])), 3),
            "head2_trigger_rate_pct": round(100.0 * float(np.mean([int(r["head2_triggered"]) for r in sub])), 3),
        }

    def _pack_round(rmap: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        return {
            pol: {
                "overall": _agg_vc(recs),
                "comparison": _agg_vc([r for r in recs if r["question_type"] == "comparison"]),
                "bridge_comparison": _agg_vc([r for r in recs if r["question_type"] == "bridge_comparison"]),
            }
            for pol, recs in rmap.items()
        }

    return {
        "dataset": "2wiki_varcard_dev_open_corpus_bm25",
        "elapsed_s": round(time.time() - t0, 2),
        "tau_stop": round(float(tau_stop), 6),
        "t2_summary_by_policy": _pack_round(recs_t2),
        "t3_summary_by_policy": _pack_round(recs_t3),
        "t2_items_by_policy": recs_t2,
        "t3_items_by_policy": recs_t3,
    }


def _extract_naive_prf_terms(
    question: str,
    kept_passages: Sequence[str],
    queried_terms: set[str],
    max_terms: int = 8,
    idf_bm25: Optional[FastSparseBM25] = None,
) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Extract top-`max_terms` novel non-stopword PRF terms scored by `tf * idf` (when `idf_bm25` provided)."""
    from collections import Counter
    from scry.data.bm25 import STOPWORDS, bm25_tokenize, bm25_word_idf

    q_toks = set(bm25_tokenize(question))
    counts: Counter[str] = Counter()
    for p in kept_passages:
        for tok in bm25_tokenize(p):
            t = tok.lower()
            if len(t) <= 2 or t in STOPWORDS or t in q_toks or t in queried_terms or t.isdigit():
                continue
            counts[t] += 1
    if not counts:
        return [], []
    scored: List[Tuple[str, float]] = []
    for t, tf in counts.items():
        idf_w = float(bm25_word_idf(idf_bm25, t)) if idf_bm25 is not None else 1.0
        w = float(tf) * max(idf_w, 0.0)
        if w > 0.0:
            scored.append((t, w))
    if not scored:
        return [], []
    scored.sort(key=lambda x: (-x[1], x[0]))
    top = scored[:max_terms]
    tot = float(sum(w for _, w in top))
    terms = [(t, float(w) / max(tot, 1e-12)) for t, w in top]
    return terms, [t for t, _ in top]


def run_naive_prf_varcard_t2_t3(
    predictor: Any,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    top50_by_id: Dict[str, List[int]],
    meta_items: Sequence[Dict[str, Any]],
    tau_f1_ext: float = 0.5,
    k_pool: int = 20,
    log_every: int = 250,
) -> Dict[str, Any]:
    """Matched `T = 2` & `T = 3` Naive-PRF (`0.0x` hard `queried_bridge_terms` exclusion) for score-only rankers (e.g. `jina-v3`)."""
    assert_pool_v2_locks(meta_items, context="naive_prf_varcard_t2_t3")
    bp: List[str] = bank_pkg["bank_passages"]
    t0 = time.time()
    policies = ("top4", "tau_f1_ext")
    recs_t2: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}
    recs_t3: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    def _sel_ext(pred: Dict[str, Any], pool_pids: Sequence[int], pol: str) -> List[int]:
        sc = [float(x) for x in pred["scores"]]
        lo, hi = min(sc), max(sc)
        pr = [(s - lo) / max(hi - lo, 1e-8) for s in sc]
        if pol == "top4":
            return [int(pool_pids[j]) for j in select_topk_indices(sc, k=4)]
        return [int(pool_pids[j]) for j in select_dynamic_indices(sc, probs=pr, tau_sel=tau_f1_ext, min_k=2, max_k=4)]

    for idx, m in enumerate(meta_items):
        iid = str(m["item_id"])
        q = str(m["question"])
        qt = str(m["question_type"])
        gold = [int(x) for x in m["gold_bank_indices"]]
        g_set = set(gold)

        r1_pool = [int(x) for x in top50_by_id[iid][:k_pool]]
        p1 = predictor.predict_pool(q, [bp[pid] for pid in r1_pool])
        keep1 = [r1_pool[j] for j in select_topk_indices(p1["scores"], k=4)]
        queried: set[str] = set()
        bt1, add1 = _extract_naive_prf_terms(q, [bp[pid] for pid in keep1], queried)
        queried.update(add1)

        t2_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep1, bridge_terms=bt1, bm25=bm25, k_turn2=k_pool)
        k1_set = set(keep1)
        r2_pool = list(keep1) + [d for d in t2_new if d not in k1_set][: max(0, k_pool - len(keep1))]
        seen2 = set(r2_pool)
        for d in r1_pool:
            if len(r2_pool) >= k_pool:
                break
            if d not in seen2:
                r2_pool.append(d)
                seen2.add(d)
        p2 = predictor.predict_pool(q, [bp[pid] for pid in r2_pool])
        keep2 = [r2_pool[j] for j in select_topk_indices(p2["scores"], k=4)]
        bt2, add2 = _extract_naive_prf_terms(q, [bp[pid] for pid in keep2], queried)
        queried.update(add2)

        t3_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep2, bridge_terms=bt2, bm25=bm25, k_turn2=k_pool)
        k2_set = set(keep2)
        r3_pool = list(keep2) + [d for d in t3_new if d not in k2_set][: max(0, k_pool - len(keep2))]
        seen3 = set(r3_pool)
        for d in r2_pool:
            if len(r3_pool) >= k_pool:
                break
            if d not in seen3:
                r3_pool.append(d)
                seen3.add(d)
        p3 = predictor.predict_pool(q, [bp[pid] for pid in r3_pool])

        for pol in policies:
            sel2 = _sel_ext(p2, r2_pool, pol)
            sel3 = _sel_ext(p3, r3_pool, pol)
            s2_set, s3_set = set(sel2), set(sel3)
            recs_t2[pol].append(
                {
                    "item_id": iid,
                    "question_type": qt,
                    "n_hops": int(m["n_hops"]),
                    "gold_bank_indices": gold,
                    "pool_ceiling_hit": int(g_set.issubset(set(r2_pool))),
                    "chain_hit": int(g_set.issubset(s2_set)),
                    "exact_set_em": int(s2_set == g_set),
                    "passage_f1": round(_passage_f1_pids(sel2, gold), 6),
                    "selected_k": len(s2_set),
                    "selected_pids": sel2,
                }
            )
            recs_t3[pol].append(
                {
                    "item_id": iid,
                    "question_type": qt,
                    "n_hops": int(m["n_hops"]),
                    "gold_bank_indices": gold,
                    "pool_ceiling_hit": int(g_set.issubset(set(r3_pool))),
                    "chain_hit": int(g_set.issubset(s3_set)),
                    "exact_set_em": int(s3_set == g_set),
                    "passage_f1": round(_passage_f1_pids(sel3, gold), 6),
                    "selected_k": len(s3_set),
                    "selected_pids": sel3,
                }
            )
        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(meta_items)):
            print(
                f"  [Naive-PRF VarCard T=2/T=3] {idx + 1}/{len(meta_items)} "
                f"T2_top4={100.0 * np.mean([r['chain_hit'] for r in recs_t2['top4']]):.2f}% "
                f"T3_top4={100.0 * np.mean([r['chain_hit'] for r in recs_t3['top4']]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    def _agg_vc(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "pool_ceiling_pct": round(100.0 * float(np.mean([r["pool_ceiling_hit"] for r in sub])), 3),
            "chain_recall_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in sub])), 3),
            "exact_set_em_pct": round(100.0 * float(np.mean([r["exact_set_em"] for r in sub])), 3),
            "passage_f1_pct": round(100.0 * float(np.mean([r["passage_f1"] for r in sub])), 3),
            "mean_k": round(float(np.mean([r["selected_k"] for r in sub])), 3),
        }

    def _pack(rmap: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        return {
            pol: {
                "overall": _agg_vc(recs),
                "comparison": _agg_vc([r for r in recs if r["question_type"] == "comparison"]),
                "bridge_comparison": _agg_vc([r for r in recs if r["question_type"] == "bridge_comparison"]),
            }
            for pol, recs in rmap.items()
        }

    return {
        "dataset": "2wiki_varcard_dev_open_corpus_bm25_naive_prf",
        "elapsed_s": round(time.time() - t0, 2),
        "tau_f1_ext": round(float(tau_f1_ext), 6),
        "t2_summary_by_policy": _pack(recs_t2),
        "t3_summary_by_policy": _pack(recs_t3),
        "t2_items_by_policy": recs_t2,
        "t3_items_by_policy": recs_t3,
    }


def run_t3_musique_open_corpus(
    predictor: Any,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    top50_by_id: Dict[str, List[int]],
    meta_items: Sequence[Dict[str, Any]],
    final_policy: str = "always_head1b_f2",
    tau_sel: float = 0.25,
    tau_stop: float = 0.5,
    t_set: float = 1.0,
    card_bias: Optional[Sequence[float]] = None,
    k_pool: int = 20,
    log_every: int = 200,
) -> Dict[str, Any]:
    """Run `T = 3` open-corpus `MuSiQue` (`~102K` bank) with `Head1A_top4` carry-over and `0.0x` hard bridge-term exclusion.

    Reports `always-escalate` `T=3` primary + `Head 2` `25% / 50% / 75%`-budget Pareto curves!
    """
    assert_pool_v2_locks(meta_items, context="t3_musique_open_corpus")
    bp: List[str] = bank_pkg["bank_passages"]
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for idx, m in enumerate(meta_items):
        iid = str(m["item_id"])
        q = str(m["question"])
        gold = [int(x) for x in m["gold_bank_indices"]]
        g_set = set(gold)
        n_hops = int(m["n_hops"])

        # Round 1
        r1_pool = [int(x) for x in top50_by_id[iid][:k_pool]]
        p1 = predictor.predict_pool(q, [bp[pid] for pid in r1_pool])
        keep1 = [r1_pool[j] for j in select_topk_indices(p1["scores"], k=4)]
        sel1_fin = _select_final_pids_by_policy(p1, r1_pool, final_policy, tau_sel, tau_stop, t_set, card_bias=card_bias)
        queried: set[str] = set()
        bt1, added1 = _filter_unqueried_bridge_terms(p1.get("bridge_terms") or [], queried)
        queried.update(added1)

        # Round 2 (`0.0x` excluded queried terms, keep_1 carried)
        t2_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep1, bridge_terms=bt1, bm25=bm25, k_turn2=k_pool)
        k1_set = set(keep1)
        r2_pool = list(keep1) + [d for d in t2_new if d not in k1_set][: max(0, k_pool - len(keep1))]
        seen2 = set(r2_pool)
        for d in r1_pool:
            if len(r2_pool) >= k_pool:
                break
            if d not in seen2:
                r2_pool.append(d)
                seen2.add(d)
        p2 = predictor.predict_pool(q, [bp[pid] for pid in r2_pool])
        keep2 = [r2_pool[j] for j in select_topk_indices(p2["scores"], k=4)]
        sel2_fin = _select_final_pids_by_policy(p2, r2_pool, final_policy, tau_sel, tau_stop, t_set, card_bias=card_bias)
        bt2, added2 = _filter_unqueried_bridge_terms(p2.get("bridge_terms") or [], queried)
        queried.update(added2)

        # Round 3 (`0.0x` excluded queried terms from R1 + R2, keep_2 carried)
        t3_new, _ = run_turn2_bm25_union(question=q, turn1_pids=keep2, bridge_terms=bt2, bm25=bm25, k_turn2=k_pool)
        k2_set = set(keep2)
        r3_pool = list(keep2) + [d for d in t3_new if d not in k2_set][: max(0, k_pool - len(keep2))]
        seen3 = set(r3_pool)
        for d in r2_pool:
            if len(r3_pool) >= k_pool:
                break
            if d not in seen3:
                r3_pool.append(d)
                seen3.add(d)
        p3 = predictor.predict_pool(q, [bp[pid] for pid in r3_pool])
        sel3_fin = _select_final_pids_by_policy(p3, r3_pool, final_policy, tau_sel, tau_stop, t_set, card_bias=card_bias)
        sel3_top4 = [r3_pool[j] for j in select_topk_indices(p3["scores"], k=4)]

        # Early-stop gated trajectory using tau_stop at R1 & R2
        ps1 = 0.0 if p1.get("p_sufficient") is None else float(p1["p_sufficient"])
        ps2 = 0.0 if p2.get("p_sufficient") is None else float(p2["p_sufficient"])
        if ps1 >= tau_stop:
            gated_sel, gated_rounds = sel1_fin, 1
        elif ps2 >= tau_stop:
            gated_sel, gated_rounds = sel2_fin, 2
        else:
            gated_sel, gated_rounds = sel3_fin, 3

        records.append(
            {
                "item_id": iid,
                "n_hops": n_hops,
                "gold_bank_indices": gold,
                "r1_pool_ceiling": int(g_set.issubset(set(r1_pool))),
                "r2_pool_ceiling": int(g_set.issubset(set(r2_pool))),
                "r3_pool_ceiling": int(g_set.issubset(set(r3_pool))),
                "r1_chain_hit": int(g_set.issubset(set(sel1_fin))),
                "r2_chain_hit": int(g_set.issubset(set(sel2_fin))),
                "r3_chain_hit": int(g_set.issubset(set(sel3_fin))),
                "r3_top4_chain_hit": int(g_set.issubset(set(sel3_top4))),
                "r3_exact_set_em": int(set(sel3_fin) == g_set),
                "gated_chain_hit": int(g_set.issubset(set(gated_sel))),
                "gated_rounds": gated_rounds,
                "p_sufficient_r1": round(ps1, 6),
                "p_sufficient_r2": round(ps2, 6),
                "r3_selected_pids": sel3_fin,
                "gated_selected_pids": gated_sel,
                "n_queried_terms": len(queried),
            }
        )
        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(meta_items)):
            print(
                f"  [T=3 MuSiQue Open-Corpus] {idx + 1}/{len(meta_items)} "
                f"R1={100.0 * np.mean([r['r1_chain_hit'] for r in records]):.2f}% "
                f"R2={100.0 * np.mean([r['r2_chain_hit'] for r in records]):.2f}% "
                f"R3={100.0 * np.mean([r['r3_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    def _agg_t3(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        # Budget Pareto curves at 25% / 50% / 75% extra-round budgets (ranking by min(p_suff_r1, p_suff_r2))
        n_s = len(sub)
        order_r1 = sorted(range(n_s), key=lambda i: (sub[i]["p_sufficient_r1"], i))
        pareto = {}
        for b_pct in (25, 50, 75):
            k_esc = int(round(n_s * b_pct / 100.0))
            esc_set = set(order_r1[:k_esc])
            hits_b = [sub[i]["r3_chain_hit"] if i in esc_set else sub[i]["r1_chain_hit"] for i in range(n_s)]
            rand_exp = (1.0 - b_pct / 100.0) * np.mean([r["r1_chain_hit"] for r in sub]) + (b_pct / 100.0) * np.mean(
                [r["r3_chain_hit"] for r in sub]
            )
            pareto[f"budget_{b_pct}pct"] = {
                "routed_chain_pct": round(100.0 * float(np.mean(hits_b)), 3),
                "random_expected_chain_pct": round(100.0 * float(rand_exp), 3),
                "gain_vs_random_pp": round(100.0 * (float(np.mean(hits_b)) - float(rand_exp)), 3),
            }
        return {
            "n": n_s,
            "r1_pool_ceiling_pct": round(100.0 * float(np.mean([r["r1_pool_ceiling"] for r in sub])), 3),
            "r2_pool_ceiling_pct": round(100.0 * float(np.mean([r["r2_pool_ceiling"] for r in sub])), 3),
            "r3_pool_ceiling_pct": round(100.0 * float(np.mean([r["r3_pool_ceiling"] for r in sub])), 3),
            "r1_chain_pct": round(100.0 * float(np.mean([r["r1_chain_hit"] for r in sub])), 3),
            "r2_chain_pct": round(100.0 * float(np.mean([r["r2_chain_hit"] for r in sub])), 3),
            "r3_always_chain_pct": round(100.0 * float(np.mean([r["r3_chain_hit"] for r in sub])), 3),
            "r3_top4_chain_pct": round(100.0 * float(np.mean([r["r3_top4_chain_hit"] for r in sub])), 3),
            "r3_exact_set_em_pct": round(100.0 * float(np.mean([r["r3_exact_set_em"] for r in sub])), 3),
            "gated_chain_pct": round(100.0 * float(np.mean([r["gated_chain_hit"] for r in sub])), 3),
            "mean_gated_rounds": round(float(np.mean([r["gated_rounds"] for r in sub])), 3),
            "budget_pareto": pareto,
        }

    return {
        "final_policy": final_policy,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": {
            "all": _agg_t3(records),
            "2_hop": _agg_t3([r for r in records if r["n_hops"] == 2]),
            "3_4_hop": _agg_t3([r for r in records if r["n_hops"] >= 3]),
        },
        "items": records,
    }


# ---------------------------------------------------------------------------
# 4. Frontier-Decomposed Multi-Round Open-Corpus Retrieval (BM25 AND Dense BGE-M3)
# ---------------------------------------------------------------------------


def _merge_qs_and_s_hits(
    qs_hits: Sequence[int],
    s_hits: Sequence[int],
    n_slots: int,
    exclude_pids: Sequence[int],
) -> List[int]:
    """Interleave `Q + s_c` and focused `s_c` hits cleanly up to `n_slots` unique PIDs (bit-exact)."""
    n_slots = max(0, int(n_slots))
    if n_slots == 0:
        return []
    k_qs = max(1, n_slots // 2)
    k_s = max(1, n_slots - k_qs)
    seen = set(int(x) for x in exclude_pids)
    out: List[int] = []
    i_qs, i_s = 0, 0
    taken_qs, taken_s = 0, 0
    while len(out) < n_slots and (i_qs < len(qs_hits) or i_s < len(s_hits)):
        progressed = False
        if taken_qs < k_qs and i_qs < len(qs_hits):
            d = int(qs_hits[i_qs])
            i_qs += 1
            if d not in seen:
                seen.add(d)
                out.append(d)
                taken_qs += 1
            progressed = True
        if len(out) >= n_slots:
            break
        if taken_s < k_s and i_s < len(s_hits):
            d = int(s_hits[i_s])
            i_s += 1
            if d not in seen:
                seen.add(d)
                out.append(d)
                taken_s += 1
            progressed = True
        if not progressed:
            for stream, idx_ref in ((qs_hits, i_qs), (s_hits, i_s)):
                for d in stream[idx_ref:]:
                    d = int(d)
                    if d not in seen:
                        seen.add(d)
                        out.append(d)
                        if len(out) >= n_slots:
                            break
                if len(out) >= n_slots:
                    break
            break
    return out[:n_slots]


def _build_dense_anchor_queries(
    question: str,
    kept_terms: Sequence[Tuple[str, float]],
    focused_span: str,
    max_terms: int = 8,
) -> Tuple[str, str]:
    """Return exact `(qs_query, s_query)` pair for dense `BGE-M3` frontier search (empty -> `('', '')`)."""
    span_clean = str(focused_span or "").strip()
    valid_terms = [(str(t).strip(), float(w)) for t, w in (kept_terms or []) if str(t).strip() and float(w) > 0.0]
    if span_clean:
        return f"{question} {span_clean}".strip(), span_clean
    if valid_terms:
        ordered = sorted(valid_terms, key=lambda x: (-float(x[1]), str(x[0])))[:max_terms]
        added = " ".join(w for w, _ in ordered).strip()
        if added:
            return f"{question} {added}".strip(), added
    return "", ""


def _search_frontier_single_anchor(
    retriever: Any,
    question: str,
    kept_terms: Sequence[Tuple[str, float]],
    focused_span: str,
    n_slots: int,
    exclude_pids: Sequence[int],
    beta_sparse: float = 0.70,
) -> List[int]:
    """Retrieve up to `n_slots` novel passages for ONE frontier anchor using BOTH `Search(Q + s_c)` and focused `Search(s_c)`.

    Works identically for `FastSparseBM25` and `DenseBGEM3Retriever`.
    CRITICAL: NEVER resets to Round-1 `Search(Q)` if both `kept_terms` and `focused_span` are empty!
    """
    from scry.data.adasparse import terms_from_kept
    from scry.data.bm25 import search_bm25_topL_scores

    n_slots = max(0, int(n_slots))
    if n_slots == 0:
        return []
    span_clean = str(focused_span or "").strip()
    valid_terms = [(str(t).strip(), float(w)) for t, w in (kept_terms or []) if str(t).strip() and float(w) > 0.0]
    if not span_clean and not valid_terms:
        # NEVER reset to Round-1 Search(Q)!
        return []

    k_qs = max(1, n_slots // 2)
    k_s = max(1, n_slots - k_qs)
    ex_list = [int(x) for x in exclude_pids]
    is_dense = getattr(retriever, "retriever_type", "") == "bge_m3"

    qs_hits: List[int] = []
    s_hits: List[int] = []

    if is_dense:
        qs_q, s_q = _build_dense_anchor_queries(question, valid_terms, span_clean)
        if qs_q:
            qs_hits = retriever.search_text_topk(qs_q, k=k_qs + 4, exclude=ex_list)
        if s_q:
            s_hits = retriever.search_text_topk(s_q, k=k_s + 4, exclude=ex_list)
    else:
        # FastSparseBM25: weighted `Q + AdaSparse(terms)` plus focused entity `Search(s_c)`
        if valid_terms:
            tot_w = sum(w for _, w in valid_terms)
            if tot_w > 1.5:
                tw_qs = terms_from_kept(question, valid_terms, beta=1.0)
            else:
                norm_k = [(t, w / max(tot_w, 1e-12)) for t, w in valid_terms]
                tw_qs = terms_from_kept(question, norm_k, beta=beta_sparse)
            qs_hits = [int(d) for d, _ in search_bm25_topL_scores(retriever, tw_qs, L=k_qs + 4, exclude=ex_list)]
        elif span_clean:
            qs_hits = retriever.search_text_topk(f"{question} {span_clean}", k=k_qs + 4, exclude=ex_list)

        if span_clean:
            s_hits = retriever.search_text_topk(span_clean, k=k_s + 4, exclude=ex_list)
        elif valid_terms:
            tw_s = {t.lower(): w for t, w in valid_terms}
            s_hits = [int(d) for d, _ in search_bm25_topL_scores(retriever, tw_s, L=k_s + 4, exclude=ex_list)]

    return _merge_qs_and_s_hits(qs_hits, s_hits, n_slots=n_slots, exclude_pids=ex_list)


def _predict_round_pools(
    predictor: Any,
    questions: Sequence[str],
    pools_texts: Sequence[Sequence[str]],
    batch_size: int = 16,
    decode_spans: bool = True,
    bridge_anchor_mode: str = "top4",
) -> List[Dict[str, Any]]:
    """Score all `N` pools for one open-corpus round, using `predict_pool_batch` whenever available."""
    import inspect

    if hasattr(predictor, "predict_pool_batch"):
        sig = inspect.signature(predictor.predict_pool_batch)
        kw: Dict[str, Any] = {}
        if "batch_size" in sig.parameters:
            kw["batch_size"] = int(batch_size)
        if "decode_spans" in sig.parameters:
            kw["decode_spans"] = bool(decode_spans)
        if decode_spans and "bridge_anchor_mode" in sig.parameters:
            kw["bridge_anchor_mode"] = str(bridge_anchor_mode)
        return list(predictor.predict_pool_batch(questions, pools_texts, **kw))

    sig_single = inspect.signature(predictor.predict_pool)
    kw_s: Dict[str, Any] = {}
    if "decode_spans" in sig_single.parameters:
        kw_s["decode_spans"] = bool(decode_spans)
    if decode_spans and "bridge_anchor_mode" in sig_single.parameters:
        kw_s["bridge_anchor_mode"] = str(bridge_anchor_mode)
    return [predictor.predict_pool(q, cands, **kw_s) for q, cands in zip(questions, pools_texts)]


def _extract_anchor_frontier_query(
    pred: Dict[str, Any],
    local_idx: int,
    passage_text: str,
    question: str,
    queried_terms: set[str],
    idf_bm25: Optional[FastSparseBM25] = None,
) -> Tuple[List[Tuple[str, float]], str, List[str], str]:
    """Extract per-anchor frontier `(kept_terms, focused_span, newly_queried_tokens, status)` with true corpus IDF.

    `status` is one of:
      - `"head3"`: extracted via Head-3 `per_cand_token_scores` / `top4_cand_token_weights`
      - `"empty"`: passage has 0 tokenizable BM25 words (NOT counted as a Head-3 bug / PRF fallback)
      - `"prf"`: extracted via BM25-IDF-weighted PRF (external rankers or fallback)
    """
    from scry.data.bm25 import bm25_tokenize

    per_cand = pred.get("per_cand_token_scores") or pred.get("top4_cand_token_weights")
    info = None
    if isinstance(per_cand, dict):
        info = per_cand.get(local_idx)
        if info is None:
            info = per_cand.get(str(local_idx))
    if info is None and isinstance(pred.get("top4_cand_token_weights"), dict):
        t4 = pred["top4_cand_token_weights"]
        info = t4.get(local_idx)
        if info is None:
            info = t4.get(str(local_idx))

    if info is not None and info.get("char_spans") and info.get("span_logits"):
        from scry.models.decoders import extract_cand_frontier_bridge

        kept_terms, focused_span = extract_cand_frontier_bridge(
            cand_text=str(info.get("text") or passage_text),
            char_spans=info["char_spans"],
            span_logits=info["span_logits"],
            queried_terms=queried_terms,
            question=question,
            bm25=idf_bm25,
        )
        added = [str(t).strip().lower() for t, w in kept_terms if str(t).strip() and float(w) > 0.0]
        if focused_span:
            added.extend(bm25_tokenize(focused_span))
        return kept_terms, focused_span, list(dict.fromkeys(added)), "head3"

    if len(bm25_tokenize(passage_text)) == 0:
        return [], "", [], "empty"

    # External PRF ranker (no Head 3): BM25-IDF-weighted PRF strictly from THIS unexpanded anchor!
    kept_terms, added = _extract_naive_prf_terms(
        question, [passage_text], queried_terms, max_terms=8, idf_bm25=idf_bm25
    )
    focused_span = " ".join(added[:5]).strip()
    return kept_terms, focused_span, added, "prf"


def _is_scry_head3_predictor(predictor: Any) -> bool:
    """Detect ScryModel / ScryMultiPermEnsemblePredictor / ScryRouter that MUST have 0 PRF fallbacks."""
    cname = type(predictor).__name__.lower()
    if "scry" in cname:
        return True
    if hasattr(predictor, "heads") and getattr(predictor, "heads", None) is not None:
        return True
    base = getattr(predictor, "base_model", None) or getattr(predictor, "model", None)
    if base is not None and "scry" in type(base).__name__.lower():
        return True
    return False


def run_frontier_open_corpus(
    predictor: Any,
    bank_pkg: Dict[str, Any],
    retriever: Any,
    top50_by_id: Dict[str, List[int]],
    meta_items: Sequence[Dict[str, Any]],
    dataset_name: str,
    policies: Sequence[str],
    report_rounds: Sequence[int] = (2, 3),
    tau_sel: float = 0.25,
    tau_stop: float = 0.5,
    t_set: float = 1.0,
    card_bias: Optional[Sequence[float]] = None,
    tau_f1_2_4: Optional[float] = None,
    tau_f1_1_4: Optional[float] = None,
    k_pool: int = 20,
    k_keep: int = 4,
    max_frontier_anchors: int = 2,
    batch_size: int = 16,
    idf_bm25: Optional[FastSparseBM25] = None,
    require_head3_zero_fallback: Optional[bool] = None,
    save_path: Optional[Path] = None,
    log_every: int = 250,
    verified_unseal_receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Round-synchronous frontier-decomposed multi-round open-corpus evaluator (`BM25` & Dense `BGE-M3`).

    Outer loop runs round-by-round (`for r_idx in range(1, max_t + 1):`):
      - Step A: Batched pool prediction across all `N` items (`decode_spans=(r_idx < max_t)`,
        `bridge_anchor_mode="top4"`).
      - Step B (`r_idx < max_t`): Anchor-synchronous expansion (`for fi in range(max_frontier_anchors):`),
        always passing true bank `idf_bm25` (NEVER `None` during `bge_m3`!) into Head-3 / IDF-PRF
        extraction, updating `expanded_pids`, `queried_terms`, `seen_next`, and `new_pids` for anchor `fi`
        across all `N` items BEFORE advancing to `fi + 1`.
      - Tracks cumulative `ever_retrieved_ceiling_pct`, per-round `pool_pids`, `n_head3_extractions` vs
        `n_prf_fallbacks` (hard-asserting `n_prf_fallbacks == 0` on Scry / ensemble arms!), and
        `answer_parse_rate_pct` (raising `RuntimeError` if `< 90.0%` on ReasonRank-7B when `N >= 10`).
    """
    if verified_unseal_receipt is not None:
        from scry.data.v2_unseal import (
            V2UnsealError,
            assert_permanent_sealed_locks,
            resolve_receipt_file_path,
        )

        rec_fp = verified_unseal_receipt.get("receipt_file_path")
        if (
            verified_unseal_receipt.get("stage") != "v2_sealed_2wiki_varcard"
            or not verified_unseal_receipt.get("reserve_half2_sealed_and_untouched")
            or not verified_unseal_receipt.get("swe_verified_minus_lite_sealed_and_untouched")
            or not rec_fp
            or not resolve_receipt_file_path(rec_fp).is_file()
        ):
            raise V2UnsealError("Invalid or missing live unseal receipt passed to run_frontier_open_corpus")
        assert_permanent_sealed_locks(
            [str(m["item_id"]) for m in meta_items],
            context=f"frontier_open_corpus_sealed:{dataset_name}",
        )
    else:
        assert_pool_v2_locks(meta_items, context=f"frontier_open_corpus:{dataset_name}")
    bp: List[str] = bank_pkg["bank_passages"]
    is_dense = getattr(retriever, "retriever_type", "") == "bge_m3"
    ret_name = "bge_m3" if is_dense else "bm25"
    # Critical BGE-M3 IDF fix: ALWAYS supply true corpus-IDF BM25 for Head-3 & IDF-PRF!
    if idf_bm25 is None:
        idf_bm25 = retriever if isinstance(retriever, FastSparseBM25) else FastSparseBM25(bp, verbose=False)
    enforce_zero_fb = (
        _is_scry_head3_predictor(predictor)
        if require_head3_zero_fallback is None
        else bool(require_head3_zero_fallback)
    )

    max_t = max(int(r) for r in report_rounds)
    rep_set = sorted(set(int(r) for r in report_rounds))
    n_items = len(meta_items)
    t0 = time.time()

    recs_by_round_policy: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        r: {pol: [] for pol in policies} for r in rep_set
    }
    ceilings_by_round: Dict[int, List[int]] = {r: [] for r in range(1, max_t + 1)}
    ever_ceilings_by_round: Dict[int, List[int]] = {r: [] for r in range(1, max_t + 1)}
    parse_ok_flags: List[bool] = []
    n_head3_extractions = 0
    n_empty_anchors = 0
    n_prf_fallbacks = 0

    item_ids = [str(m["item_id"]) for m in meta_items]
    questions = [str(m["question"]) for m in meta_items]
    q_types = [str(m.get("question_type", "")) for m in meta_items]
    golds = [[int(x) for x in (m.get("gold_bank_indices") or m.get("gold_bank_pair") or [])] for m in meta_items]
    gold_sets = [set(g) for g in golds]
    n_hops_list = [int(m.get("n_hops") or len(g)) for m, g in zip(meta_items, golds)]

    cur_pools: List[List[int]] = [[int(x) for x in top50_by_id[iid][:k_pool]] for iid in item_ids]
    ever_seen_pids_list: List[set[int]] = [set() for _ in range(n_items)]
    expanded_pids_list: List[set[int]] = [set() for _ in range(n_items)]
    queried_terms_list: List[set[str]] = [set() for _ in range(n_items)]
    ps_r1_list: List[float] = [0.0] * n_items

    for r_idx in range(1, max_t + 1):
        t_r = time.time()
        for idx in range(n_items):
            ever_seen_pids_list[idx].update(cur_pools[idx])
            ceilings_by_round[r_idx].append(int(bool(gold_sets[idx]) and gold_sets[idx].issubset(set(cur_pools[idx]))))
            ever_ceilings_by_round[r_idx].append(
                int(bool(gold_sets[idx]) and gold_sets[idx].issubset(ever_seen_pids_list[idx]))
            )

        # Step A: Score all `N` pools for round `r_idx` (explicit `bridge_anchor_mode="top4"` when decoding spans!)
        pools_texts = [[bp[pid] for pid in pool] for pool in cur_pools]
        preds = _predict_round_pools(
            predictor=predictor,
            questions=questions,
            pools_texts=pools_texts,
            batch_size=batch_size,
            decode_spans=(r_idx < max_t),
            bridge_anchor_mode="top4",
        )

        for idx, pred in enumerate(preds):
            if "answer_parse_ok" in pred:
                parse_ok_flags.append(bool(pred["answer_parse_ok"]))
            ps_cur = 0.0 if pred.get("p_sufficient") is None else float(pred["p_sufficient"])
            if r_idx == 1:
                ps_r1_list[idx] = ps_cur
            if r_idx in recs_by_round_policy:
                for pol in policies:
                    sel_pids = _select_final_pids_by_policy(
                        pred=pred,
                        pool_pids=cur_pools[idx],
                        policy=pol,
                        tau_sel=tau_sel,
                        tau_stop=tau_stop,
                        t_set=t_set,
                        card_bias=card_bias,
                        tau_f1_2_4=tau_f1_2_4,
                        tau_f1_1_4=tau_f1_1_4,
                    )
                    s_set = set(sel_pids)
                    recs_by_round_policy[r_idx][pol].append(
                        {
                            "item_id": item_ids[idx],
                            "question_type": q_types[idx],
                            "n_hops": n_hops_list[idx],
                            "gold_bank_indices": golds[idx],
                            "p_sufficient_t1": round(ps_r1_list[idx], 6),
                            "p_sufficient_final": round(ps_cur, 6),
                            "r1_pool_ceiling": ceilings_by_round[1][idx],
                            "pool_ceiling_hit": ceilings_by_round[r_idx][idx],
                            "ever_retrieved_ceiling_hit": ever_ceilings_by_round[r_idx][idx],
                            "pool_pids": list(cur_pools[idx]),
                            "chain_hit": int(bool(gold_sets[idx]) and gold_sets[idx].issubset(s_set)),
                            "exact_set_em": int(bool(gold_sets[idx]) and s_set == gold_sets[idx]),
                            "passage_f1": round(_passage_f1_pids(sel_pids, golds[idx]), 6),
                            "selected_k": len(s_set),
                            "selected_pids": sel_pids,
                            "n_expanded_pids": len(expanded_pids_list[idx]),
                            "n_queried_terms": len(queried_terms_list[idx]),
                        }
                    )

        if log_every > 0:
            ceil_r = 100.0 * float(np.mean(ceilings_by_round[r_idx])) if ceilings_by_round[r_idx] else 0.0
            ever_r = 100.0 * float(np.mean(ever_ceilings_by_round[r_idx])) if ever_ceilings_by_round[r_idx] else 0.0
            msg = f"  [Frontier {dataset_name} | {ret_name} | R{r_idx}/{max_t}] N={n_items} ceil={ceil_r:.2f}% ever={ever_r:.2f}%"
            if r_idx in recs_by_round_policy and policies:
                p0 = policies[0]
                c_r = 100.0 * float(np.mean([x["chain_hit"] for x in recs_by_round_policy[r_idx][p0]]))
                msg += f" {p0}={c_r:.2f}%"
            print(f"{msg} ({time.time() - t_r:.1f}s)", flush=True)

        if r_idx >= max_t:
            break

        # Step B: Anchor-synchronous frontier expansion (`fi = 0` across N, updating `seen_next` & `queried_terms`, then `fi = 1`!)
        keep_r_list: List[List[int]] = []
        frontier_pairs_list: List[List[Tuple[int, int]]] = []
        slot_budgets: List[int] = []
        seen_next_list: List[set[int]] = []
        new_pids_list: List[List[int]] = [[] for _ in range(n_items)]

        for idx, pred in enumerate(preds):
            pool = cur_pools[idx]
            top4_local = select_topk_indices(pred["scores"], k=min(k_keep, len(pool)))
            keep_r = [pool[j] for j in top4_local]
            f_pairs = [(j, pool[j]) for j in top4_local if pool[j] not in expanded_pids_list[idx]][
                :max_frontier_anchors
            ]
            keep_r_list.append(keep_r)
            frontier_pairs_list.append(f_pairs)
            slot_budgets.append(max(0, k_pool - len(keep_r)))
            seen_next_list.append(set(keep_r))

        for fi in range(max_frontier_anchors):
            if is_dense and hasattr(retriever, "search_text_topk_batch"):
                active_entries: List[Tuple[int, str, str, int, List[int]]] = []
                all_dense_qs: List[str] = []
                for idx in range(n_items):
                    f_pairs = frontier_pairs_list[idx]
                    sb = slot_budgets[idx]
                    if fi >= len(f_pairs) or sb <= 0:
                        continue
                    b_cnt = len(f_pairs)
                    n_s = (sb // b_cnt) + (1 if fi < (sb % b_cnt) else 0)
                    j_loc, pid = f_pairs[fi]
                    kept_t, foc_span, added_toks, ext_status = _extract_anchor_frontier_query(
                        pred=preds[idx],
                        local_idx=j_loc,
                        passage_text=bp[pid],
                        question=questions[idx],
                        queried_terms=queried_terms_list[idx],
                        idf_bm25=idf_bm25,
                    )
                    if ext_status == "head3":
                        n_head3_extractions += 1
                    elif ext_status == "empty":
                        n_empty_anchors += 1
                    elif ext_status == "prf":
                        n_prf_fallbacks += 1
                        if enforce_zero_fb:
                            raise RuntimeError(
                                f"Scry Head-3 0-fallback assertion FAILED immediately: "
                                f"dataset={dataset_name} retriever={ret_name} round={r_idx} "
                                f"item_id={item_ids[idx]} local_idx={j_loc} pid={pid}"
                            )
                    expanded_pids_list[idx].add(pid)
                    queried_terms_list[idx].update(added_toks)
                    qs_q, s_q = _build_dense_anchor_queries(questions[idx], kept_t, foc_span)
                    if qs_q or s_q:
                        ex_list = list(seen_next_list[idx])
                        active_entries.append((idx, qs_q, s_q, n_s, ex_list))
                        if qs_q:
                            all_dense_qs.append(qs_q)
                        if s_q:
                            all_dense_qs.append(s_q)

                if active_entries:
                    if hasattr(retriever, "prewarm_queries"):
                        retriever.prewarm_queries(all_dense_qs, batch_size=256)
                    by_k: Dict[Tuple[int, int], List[int]] = {}
                    for ei, (_, _, _, n_s, _) in enumerate(active_entries):
                        k_qs = max(1, n_s // 2) + 4
                        k_s = max(1, n_s - max(1, n_s // 2)) + 4
                        by_k.setdefault((k_qs, k_s), []).append(ei)
                    for (k_qs, k_s), e_indices in by_k.items():
                        qs_batch = [active_entries[ei][1] for ei in e_indices]
                        s_batch = [active_entries[ei][2] for ei in e_indices]
                        ex_batch = [active_entries[ei][4] for ei in e_indices]
                        qs_hits_all = retriever.search_text_topk_batch(qs_batch, k=k_qs, excludes=ex_batch, chunk_size=512)
                        s_hits_all = retriever.search_text_topk_batch(s_batch, k=k_s, excludes=ex_batch, chunk_size=512)
                        for ei, qh, sh in zip(e_indices, qs_hits_all, s_hits_all):
                            idx, _, _, n_s, ex_list = active_entries[ei]
                            hits = _merge_qs_and_s_hits(qh, sh, n_slots=n_s, exclude_pids=ex_list)
                            for d in hits:
                                if d not in seen_next_list[idx]:
                                    seen_next_list[idx].add(d)
                                    new_pids_list[idx].append(d)
            else:
                for idx in range(n_items):
                    f_pairs = frontier_pairs_list[idx]
                    sb = slot_budgets[idx]
                    if fi >= len(f_pairs) or sb <= 0:
                        continue
                    b_cnt = len(f_pairs)
                    n_s = (sb // b_cnt) + (1 if fi < (sb % b_cnt) else 0)
                    j_loc, pid = f_pairs[fi]
                    kept_t, foc_span, added_toks, ext_status = _extract_anchor_frontier_query(
                        pred=preds[idx],
                        local_idx=j_loc,
                        passage_text=bp[pid],
                        question=questions[idx],
                        queried_terms=queried_terms_list[idx],
                        idf_bm25=idf_bm25,
                    )
                    if ext_status == "head3":
                        n_head3_extractions += 1
                    elif ext_status == "empty":
                        n_empty_anchors += 1
                    elif ext_status == "prf":
                        n_prf_fallbacks += 1
                        if enforce_zero_fb:
                            raise RuntimeError(
                                f"Scry Head-3 0-fallback assertion FAILED immediately: "
                                f"dataset={dataset_name} retriever={ret_name} round={r_idx} "
                                f"item_id={item_ids[idx]} local_idx={j_loc} pid={pid}"
                            )
                    expanded_pids_list[idx].add(pid)
                    queried_terms_list[idx].update(added_toks)
                    hits = _search_frontier_single_anchor(
                        retriever=retriever,
                        question=questions[idx],
                        kept_terms=kept_t,
                        focused_span=foc_span,
                        n_slots=n_s,
                        exclude_pids=list(seen_next_list[idx]),
                    )
                    for d in hits:
                        if d not in seen_next_list[idx]:
                            seen_next_list[idx].add(d)
                            new_pids_list[idx].append(d)

        # Assemble next round's pools (backfilling ONLY from previous pool if frontier < k_pool; NEVER Search(Q)!)
        for idx in range(n_items):
            next_pool = list(keep_r_list[idx]) + new_pids_list[idx][: slot_budgets[idx]]
            for d in cur_pools[idx]:
                if len(next_pool) >= k_pool:
                    break
                if d not in seen_next_list[idx]:
                    seen_next_list[idx].add(d)
                    next_pool.append(d)
            cur_pools[idx] = next_pool

    answer_parse_rate_pct: Optional[float] = None
    if parse_ok_flags:
        answer_parse_rate_pct = round(100.0 * float(sum(1 for x in parse_ok_flags if x)) / float(len(parse_ok_flags)), 3)

    def _agg_sub(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "r1_pool_ceiling_pct": round(100.0 * float(np.mean([r["r1_pool_ceiling"] for r in sub])), 3),
            "pool_ceiling_pct": round(100.0 * float(np.mean([r["pool_ceiling_hit"] for r in sub])), 3),
            "ever_retrieved_ceiling_pct": round(100.0 * float(np.mean([r["ever_retrieved_ceiling_hit"] for r in sub])), 3),
            "chain_recall_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in sub])), 3),
            "exact_set_em_pct": round(100.0 * float(np.mean([r["exact_set_em"] for r in sub])), 3),
            "passage_f1_pct": round(100.0 * float(np.mean([r["passage_f1"] for r in sub])), 3),
            "mean_k": round(float(np.mean([r["selected_k"] for r in sub])), 3),
        }

    def _pack_round(rmap: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out_r: Dict[str, Any] = {}
        for pol, recs in rmap.items():
            entry: Dict[str, Any] = {"overall": _agg_sub(recs)}
            for qt in ("comparison", "bridge_comparison"):
                sub_q = [x for x in recs if x["question_type"] == qt]
                if sub_q:
                    entry[qt] = _agg_sub(sub_q)
            sub_2 = [x for x in recs if x["n_hops"] == 2]
            sub_34 = [x for x in recs if x["n_hops"] >= 3]
            if sub_2 and sub_34:
                entry["2_hop"] = _agg_sub(sub_2)
                entry["3_4_hop"] = _agg_sub(sub_34)
            out_r[pol] = entry
        return out_r

    out_payload: Dict[str, Any] = {
        "dataset": f"{dataset_name}_{ret_name}_frontier",
        "dataset_base": dataset_name,
        "retriever": ret_name,
        "elapsed_s": round(time.time() - t0, 2),
        "n_items": len(meta_items),
        "report_rounds": rep_set,
        "n_head3_extractions": int(n_head3_extractions),
        "n_empty_anchors": int(n_empty_anchors),
        "n_prf_fallbacks": int(n_prf_fallbacks),
        "answer_parse_rate_pct": answer_parse_rate_pct,
        "pool_ceilings_by_round_pct": {
            f"r{r}": round(100.0 * float(np.mean(ceilings_by_round[r])), 3) if ceilings_by_round[r] else 0.0
            for r in range(1, max_t + 1)
        },
        "ever_retrieved_ceilings_by_round_pct": {
            f"r{r}": round(100.0 * float(np.mean(ever_ceilings_by_round[r])), 3) if ever_ceilings_by_round[r] else 0.0
            for r in range(1, max_t + 1)
        },
        "summary_by_round": {f"t{r}": _pack_round(recs_by_round_policy[r]) for r in rep_set},
        "items_by_round": {f"t{r}": recs_by_round_policy[r] for r in rep_set},
    }
    # Write-First Guard: always persist JSON BEFORE raising any post-run diagnostic exception!
    if save_path is not None:
        from scry.config import write_json as _write_json

        _write_json(Path(save_path), out_payload)
    if enforce_zero_fb and n_prf_fallbacks > 0:
        raise RuntimeError(
            f"Scry Head-3 0-fallback assertion FAILED on {dataset_name}/{ret_name}: "
            f"n_prf_fallbacks={n_prf_fallbacks} (n_head3_extractions={n_head3_extractions})!"
        )
    if answer_parse_rate_pct is not None and n_items >= 10 and answer_parse_rate_pct < 90.0:
        raise RuntimeError(
            f"ReasonRank-7B answer parse rate FAILED on {dataset_name}/{ret_name}: "
            f"{answer_parse_rate_pct:.2f}% < 90.0% ({sum(parse_ok_flags)}/{len(parse_ok_flags)})!"
        )
    return out_payload
