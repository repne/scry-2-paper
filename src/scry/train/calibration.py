"""ID-only post-hoc calibration (Head-2 temperature scaling, tau_stop, tau_sel) and pure-NumPy metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from scry.models.heads import select_dynamic_k
from scry.models.set_head import fit_set_temperature_and_card_bias

# Unclipped log-spaced + linear tau_sel grid spanning [1e-5, 0.95] (165 points).
DEFAULT_TAU_SEL_GRID: np.ndarray = np.unique(
    np.concatenate([np.geomspace(1e-5, 0.05, 75), np.linspace(0.05, 0.95, 91)])
)


def compute_auroc(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    """Exact rank-based Mann-Whitney U AUROC (handles ties cleanly, zero scipy/sklearn deps)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Assign average ranks for ties (1-indexed).
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_ece(
    labels: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (ECE) over equal-width `[0, 1]` probability bins."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def fit_temperature_scaling(
    logits: Sequence[float] | np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    max_iter: int = 100,
    fit_bias: bool = True,
) -> Dict[str, float]:
    """Fit post-hoc ID-only calibration via PyTorch L-BFGS minimizing binary NLL.

    When `fit_bias=True` (default for prospective Stage-1b/2/3 runs), fits 2-parameter
    ID Platt scaling `sigmoid((z + suff_bias) / suff_temperature)` with `suff_temperature > 0`
    while ALSO logging 1-parameter `T`-only NLL/ECE for side-by-side comparison.
    When `fit_bias=False`, fits 1-parameter `T`-only scaling (`bias = 0.0`).
    """
    lg_np = np.asarray(
        logits.detach().cpu().numpy() if torch.is_tensor(logits) else logits, dtype=np.float64
    ).reshape(-1)
    y_np = np.asarray(
        labels.detach().cpu().numpy() if torch.is_tensor(labels) else labels, dtype=np.int64
    ).reshape(-1)
    if lg_np.size == 0:
        return {
            "temperature": 1.0,
            "bias": 0.0,
            "bias_post": 0.0,
            "nll_before": 0.0,
            "nll_after": 0.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
            "temp_only_temperature": 1.0,
            "temp_only_nll_after": 0.0,
            "temp_only_ece_after": 0.0,
            "auroc": 0.5,
        }

    with torch.inference_mode(False), torch.enable_grad():
        lg = torch.tensor(lg_np, dtype=torch.float64)
        yb = torch.tensor(y_np, dtype=torch.float64)

        with torch.no_grad():
            p_before = torch.sigmoid(lg).cpu().numpy()
            nll_before = float(F.binary_cross_entropy_with_logits(lg, yb).item())
            ece_before = compute_ece(y_np, p_before)
            auroc = compute_auroc(y_np, lg_np)

        # Always compute 1-param T-only baseline strictly on the same ID logits for comparison.
        log_t_only = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt_t = torch.optim.LBFGS(
            [log_t_only], lr=0.25, max_iter=int(max_iter), line_search_fn="strong_wolfe"
        )

        def _closure_t() -> torch.Tensor:
            opt_t.zero_grad()
            temp = torch.exp(log_t_only.clamp(min=-3.0, max=3.0))
            loss = F.binary_cross_entropy_with_logits(lg / temp, yb)
            loss.backward()
            return loss

        opt_t.step(_closure_t)
        with torch.no_grad():
            t_only_val = float(torch.exp(log_t_only.clamp(min=-3.0, max=3.0)).item())
            scaled_t = lg / t_only_val
            t_only_nll = float(F.binary_cross_entropy_with_logits(scaled_t, yb).item())
            t_only_ece = compute_ece(y_np, torch.sigmoid(scaled_t).cpu().numpy())

        if not fit_bias:
            return {
                "temperature": t_only_val,
                "bias": 0.0,
                "bias_post": 0.0,
                "nll_before": nll_before,
                "nll_after": t_only_nll,
                "ece_before": ece_before,
                "ece_after": t_only_ece,
                "temp_only_temperature": t_only_val,
                "temp_only_nll_after": t_only_nll,
                "temp_only_ece_after": t_only_ece,
                "auroc": auroc,
            }

        # 2-param ID Platt scaling: sigmoid((z + bias) / temp) == sigmoid(z / temp + bias_post).
        # Parameterize convexly in (a = 1/T > 0, b_post = bias/T) via log_t and b_post,
        # then convert exact bijection bias = temp * b_post for ScryHeads.
        log_t = torch.tensor(float(np.log(max(t_only_val, 1e-3))), dtype=torch.float64, requires_grad=True)
        b_post = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [log_t, b_post], lr=0.25, max_iter=int(max_iter), line_search_fn="strong_wolfe"
        )

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_t.clamp(min=-3.0, max=3.0))
            loss = F.binary_cross_entropy_with_logits(lg / temp + b_post, yb)
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            temp_val = float(torch.exp(log_t.clamp(min=-3.0, max=3.0)).item())
            b_post_val = float(b_post.item())
            bias_val = float(temp_val * b_post_val)
            scaled = (lg + bias_val) / temp_val
            nll_after = float(F.binary_cross_entropy_with_logits(scaled, yb).item())
            p_after = torch.sigmoid(scaled).cpu().numpy()
            ece_after = compute_ece(y_np, p_after)

    return {
        "temperature": temp_val,
        "bias": bias_val,
        "bias_post": b_post_val,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "temp_only_temperature": t_only_val,
        "temp_only_nll_after": t_only_nll,
        "temp_only_ece_after": t_only_ece,
        "auroc": auroc,
    }


def calibrate_tau_stop(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    grid_size: int = 99,
) -> Dict[str, float]:
    """Select `tau_stop` strictly on ID `MuSiQue-dev` maximizing balanced accuracy (Youden's J)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(p) == 0:
        return {"tau_stop": 0.5, "balanced_acc": 0.5, "f1": 0.0, "stop_rate": 0.5}

    best_tau = 0.5
    best_bal = -1.0
    best_f1 = 0.0
    best_stop_rate = 0.5

    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = max(1, int(np.sum(pos_mask)))
    n_neg = max(1, int(np.sum(neg_mask)))

    for tau in np.linspace(0.05, 0.95, int(grid_size)):
        pred = p >= tau
        tpr = float(np.sum(pred & pos_mask)) / n_pos
        tnr = float(np.sum((~pred) & neg_mask)) / n_neg
        bal = 0.5 * (tpr + tnr)
        tp = float(np.sum(pred & pos_mask))
        fp = float(np.sum(pred & neg_mask))
        fn = float(np.sum((~pred) & pos_mask))
        f1 = (2.0 * tp) / max(1e-9, 2.0 * tp + fp + fn)
        if bal > best_bal or (abs(bal - best_bal) < 1e-9 and f1 > best_f1):
            best_bal = bal
            best_f1 = f1
            best_tau = float(tau)
            best_stop_rate = float(np.mean(pred))

    return {
        "tau_stop": best_tau,
        "balanced_acc": best_bal,
        "f1": best_f1,
        "stop_rate": best_stop_rate,
    }


def calibrate_tau_sel(
    scores_list: Sequence[Sequence[float]],
    probs_list: Sequence[Sequence[float]],
    gold_indices_list: Sequence[Sequence[int]],
    min_k: int = 2,
    max_k: int = 4,
    grid_size: Optional[int] = None,
    grid: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Select dynamic-`k` threshold `tau_sel` strictly on ID `MuSiQue-dev` (`k in [2, 4]`).

    Uses the unclipped log-spaced + linear grid `0.002..0.95` by default so dynamic-`k`
    calibration is never clipped at `0.05`. Optimizes Chain Recall minus a small context-size
    tie-breaker (`0.01 * mean_k`).
    """
    if not scores_list:
        return {"tau_sel": 0.5, "chain_recall": 0.0, "mean_k": float(min_k)}

    if grid is not None:
        tau_grid = np.asarray(grid, dtype=np.float64)
    elif grid_size is not None:
        tau_grid = np.unique(
            np.concatenate([np.geomspace(1e-5, 0.05, 75), np.linspace(0.05, 0.95, int(grid_size))])
        )
    else:
        tau_grid = DEFAULT_TAU_SEL_GRID

    best_tau = 0.5
    best_obj = -1e9
    best_recall = 0.0
    best_mean_k = float(max_k)

    for tau in tau_grid:
        hits = 0
        total_k = 0
        n_valid = 0
        for sc, pr, gold in zip(scores_list, probs_list, gold_indices_list):
            gset = set(int(g) for g in gold)
            if not gset:
                continue
            n_valid += 1
            sel = select_dynamic_k(sc, pr, tau_sel=float(tau), min_k=min_k, max_k=max_k)
            total_k += len(sel)
            if gset.issubset(set(sel)):
                hits += 1
        recall = hits / max(1, n_valid)
        mean_k = total_k / max(1, n_valid)
        obj = recall - 0.01 * mean_k
        if obj > best_obj:
            best_obj = obj
            best_tau = float(tau)
            best_recall = float(recall)
            best_mean_k = float(mean_k)

    return {
        "tau_sel": best_tau,
        "chain_recall": best_recall,
        "mean_k": best_mean_k,
        "grid_min": float(tau_grid[0]),
        "grid_max": float(tau_grid[-1]),
        "grid_size": int(tau_grid.size),
    }


def calibrate_tau_f1(
    scores_list: Sequence[Sequence[float]],
    probs_list: Sequence[Sequence[float]],
    gold_indices_list: Sequence[Sequence[int]],
    min_k: int = 2,
    max_k: int = 4,
    grid: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Select F1-optimal probability threshold `tau_f1` strictly on ID `musique_dev_tune`."""
    if not scores_list:
        return {"tau_f1": 0.5, "passage_f1": 0.0, "exact_set": 0.0, "mean_k": float(min_k)}

    tau_grid = (
        np.asarray(grid, dtype=np.float64)
        if grid is not None
        else np.unique(np.concatenate([DEFAULT_TAU_SEL_GRID, np.linspace(0.95, 0.99, 5)]))
    )
    best_tau = 0.5
    best_f1 = -1.0
    best_exact = 0.0
    best_mean_k = float(min_k)

    for tau in tau_grid:
        f1_sum = 0.0
        exact_sum = 0
        total_k = 0
        n_valid = 0
        for sc, pr, gold in zip(scores_list, probs_list, gold_indices_list):
            gset = set(int(g) for g in gold)
            if not gset:
                continue
            n_valid += 1
            sel = select_dynamic_k(sc, pr, tau_sel=float(tau), min_k=min_k, max_k=max_k)
            sset = set(sel)
            total_k += len(sset)
            tp = len(sset & gset)
            if tp > 0:
                f1_sum += (2.0 * tp) / float(len(sset) + len(gset))
            if sset == gset:
                exact_sum += 1
        mean_f1 = f1_sum / max(1, n_valid)
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_tau = float(tau)
            best_exact = exact_sum / max(1, n_valid)
            best_mean_k = total_k / max(1, n_valid)

    return {
        "tau_f1": best_tau,
        "passage_f1": best_f1,
        "exact_set": best_exact,
        "mean_k": best_mean_k,
        "min_k": int(min_k),
        "max_k": int(max_k),
        "grid_min": float(tau_grid[0]),
        "grid_max": float(tau_grid[-1]),
        "grid_size": int(tau_grid.size),
    }


def _make_deterministic_folds(n: int, n_folds: int = 5, seed: int = 42) -> List[np.ndarray]:
    """Partition `[0..n-1]` into `n_folds` mutually disjoint folds deterministically."""
    if n <= 0:
        return []
    k = max(2, min(int(n_folds), int(n)))
    perm = np.random.default_rng(int(seed)).permutation(int(n))
    return [np.sort(chunk) for chunk in np.array_split(perm, k)]


def recover_raw_suff_logits(
    records: Sequence[Dict[str, Any]],
    saved_temperature: float = 1.0,
    saved_bias: float = 0.0,
) -> np.ndarray:
    """Recover exact raw `suff_logit` from saved records (`suff_logit` or inverse Platt/T transform)."""
    temp = max(float(saved_temperature), 1e-6)
    bias = float(saved_bias)
    out = np.empty(len(records), dtype=np.float64)
    for i, r in enumerate(records):
        if r.get("suff_logit") is not None:
            out[i] = float(r["suff_logit"])
        else:
            p = float(np.clip(float(r["p_sufficient"]), 1e-6, 1.0 - 1e-6))
            out[i] = temp * math.log(p / (1.0 - p)) - bias
    return out


def compute_bayes_prior_probs(
    p_cal: Sequence[float] | np.ndarray,
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> np.ndarray:
    """Closed-form Bayes base-rate prior adjustment: `logit(p_bayes) = logit(p_cal) + log_odds_shift`.

    For `pi_live = 0.25` vs `pi_cal = 0.50`, `log_odds_shift = log((1/3) / 1) = -log(3)`.
    """
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lo_live = math.log(float(pi_live) / (1.0 - float(pi_live)))
    lo_cal = math.log(float(pi_cal) / (1.0 - float(pi_cal)))
    logit_bayes = np.log(p / (1.0 - p)) + (lo_live - lo_cal)
    return 1.0 / (1.0 + np.exp(-logit_bayes))


def run_oof_musique_calibration(
    regime_a_items: Optional[Sequence[Dict[str, Any]]] = None,
    suff_items: Optional[Sequence[Dict[str, Any]]] = None,
    saved_temperature: float = 1.0,
    saved_bias: float = 0.0,
    n_folds: int = 5,
    seed: int = 42,
    min_k: int = 2,
    max_k: int = 4,
) -> Dict[str, Any]:
    """Strict 5-fold out-of-fold (OOF) `MuSiQue-dev` calibration on saved scores/probs/logits.

    Fits `tau_sel^(f)` (on unclipped `0.002..0.95`) and 2-param Platt `(T^(f), b^(f))` + 1-param
    `T^(f)`-only on each `4/5` split and evaluates strictly on the held-out `1/5` fold.
    """
    from scry.eval.metrics import (
        compute_chain_recall,
        compute_final_hop_hit,
        compute_fractional_gold_recall,
        summarize_regime_a_records,
    )

    result: Dict[str, Any] = {"n_folds": int(n_folds), "seed": int(seed)}

    # 1. Dynamic-k 5-fold OOF on Regime A MuSiQue-dev items.
    if regime_a_items:
        items_a = list(regime_a_items)
        n_a = len(items_a)
        folds_a = _make_deterministic_folds(n_a, n_folds=n_folds, seed=seed)
        oof_records: List[Optional[Dict[str, Any]]] = [None] * n_a
        fold_taus: List[float] = []

        for f_idx, val_idx in enumerate(folds_a):
            val_set = set(int(i) for i in val_idx.tolist())
            tr_idx = [i for i in range(n_a) if i not in val_set]
            # Verify strict fold disjointness.
            assert len(tr_idx) + len(val_set) == n_a and not (set(tr_idx) & val_set)

            tr_scores = [items_a[i]["scores"] for i in tr_idx if items_a[i].get("probs") is not None]
            tr_probs = [items_a[i]["probs"] for i in tr_idx if items_a[i].get("probs") is not None]
            tr_golds = [items_a[i]["gold_indices"] for i in tr_idx if items_a[i].get("probs") is not None]
            cal_f = calibrate_tau_sel(
                tr_scores, tr_probs, tr_golds, min_k=min_k, max_k=max_k
            )
            tau_f = float(cal_f["tau_sel"])
            fold_taus.append(tau_f)

            for i in val_idx.tolist():
                src = items_a[i]
                rec = dict(src)
                if src.get("probs") is not None:
                    sel_dyn = select_dynamic_k(
                        src["scores"], src["probs"], tau_sel=tau_f, min_k=min_k, max_k=max_k
                    )
                else:
                    sel_dyn = list(src["selected_dynamic"])
                gold = list(src["gold_indices"])
                hop_ord = list(src.get("gold_hop_order") or [])
                rec["selected_dynamic"] = sel_dyn
                rec["chain_hit_dynamic"] = compute_chain_recall(sel_dyn, gold)
                rec["fractional_gold_recall_dynamic"] = round(
                    compute_fractional_gold_recall(sel_dyn, gold), 6
                )
                rec["final_hop_hit_dynamic"] = compute_final_hop_hit(sel_dyn, hop_ord)
                rec["oof_fold"] = int(f_idx)
                rec["oof_tau_sel"] = tau_f
                oof_records[i] = rec

        oof_list = [r for r in oof_records if r is not None]
        assert len(oof_list) == n_a
        oof_summary = summarize_regime_a_records(oof_list)
        result["dynamic_k_oof"] = {
            "n": n_a,
            "fold_tau_sel": fold_taus,
            "mean_tau_sel": round(float(np.mean(fold_taus)), 6),
            "std_tau_sel": round(float(np.std(fold_taus)), 6),
            "summary": oof_summary,
        }

    # 2. Sufficiency 5-fold OOF (2-param Platt & 1-param T-only side-by-side) on MuSiQue-dev.
    if suff_items:
        items_s = [r for r in suff_items if r.get("p_sufficient") is not None or r.get("suff_logit") is not None]
        n_s = len(items_s)
        if n_s > 0:
            raw_z = recover_raw_suff_logits(
                items_s, saved_temperature=saved_temperature, saved_bias=saved_bias
            )
            y_all = np.asarray([int(r["sufficient"]) for r in items_s], dtype=np.int64)
            folds_s = _make_deterministic_folds(n_s, n_folds=n_folds, seed=seed)

            p_oof_platt = np.zeros(n_s, dtype=np.float64)
            p_oof_tonly = np.zeros(n_s, dtype=np.float64)
            z_oof_platt = np.zeros(n_s, dtype=np.float64)
            z_oof_tonly = np.zeros(n_s, dtype=np.float64)
            fold_params: List[Dict[str, float]] = []

            for f_idx, val_idx in enumerate(folds_s):
                val_mask = np.zeros(n_s, dtype=bool)
                val_mask[val_idx] = True
                tr_mask = ~val_mask
                assert int(val_mask.sum()) + int(tr_mask.sum()) == n_s

                cal_s = fit_temperature_scaling(raw_z[tr_mask], y_all[tr_mask], fit_bias=True)
                t_pl = max(float(cal_s["temperature"]), 1e-6)
                b_pl = float(cal_s["bias"])
                t_on = max(float(cal_s["temp_only_temperature"]), 1e-6)

                zp = (raw_z[val_mask] + b_pl) / t_pl
                zt = raw_z[val_mask] / t_on
                z_oof_platt[val_mask] = zp
                z_oof_tonly[val_mask] = zt
                p_oof_platt[val_mask] = 1.0 / (1.0 + np.exp(-zp))
                p_oof_tonly[val_mask] = 1.0 / (1.0 + np.exp(-zt))
                fold_params.append(
                    {
                        "fold": float(f_idx),
                        "platt_temperature": t_pl,
                        "platt_bias": b_pl,
                        "platt_bias_post": float(cal_s["bias_post"]),
                        "temp_only_temperature": t_on,
                    }
                )

            y_t = torch.tensor(y_all, dtype=torch.float64)
            nll_platt = float(
                F.binary_cross_entropy_with_logits(torch.tensor(z_oof_platt, dtype=torch.float64), y_t).item()
            )
            nll_tonly = float(
                F.binary_cross_entropy_with_logits(torch.tensor(z_oof_tonly, dtype=torch.float64), y_t).item()
            )
            brier_platt = float(np.mean((p_oof_platt - y_all.astype(np.float64)) ** 2))
            brier_tonly = float(np.mean((p_oof_tonly - y_all.astype(np.float64)) ** 2))

            result["sufficiency_oof"] = {
                "n": n_s,
                "platt_2param": {
                    "auroc": compute_auroc(y_all, p_oof_platt),
                    "ece": compute_ece(y_all, p_oof_platt),
                    "nll": nll_platt,
                    "brier": brier_platt,
                },
                "temp_only_1param": {
                    "auroc": compute_auroc(y_all, p_oof_tonly),
                    "ece": compute_ece(y_all, p_oof_tonly),
                    "nll": nll_tonly,
                    "brier": brier_tonly,
                },
                "fold_params": fold_params,
            }

    return result


def evaluate_regime_b_operating_points(
    records: Sequence[Dict[str, Any]],
    tau_stop_id: float,
    tau_stop_live: Optional[float] = None,
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> Dict[str, Any]:
    """Evaluate all 4 Regime-B operating points straight from saved per-item `turn1_*`/`turn2_*` fields.

    Operating points:
      1. `id_tau_stop_50_50`: escalate iff `p_cal < tau_stop_id`
      2. `bayes_prior_pi025`: escalate iff `p_bayes < tau_stop_id` (with `logit(p_bayes) = logit(p_cal) - log(3)`)
         (plus `bayes_prior_pi025_at_05`: escalate iff `p_bayes < 0.5`, i.e. `p_cal < 0.75`)
      3. `live_2wiki_cal_tau_stop`: escalate iff `p_cal < tau_stop_live` (when calibrated on `2Wiki[:500]`)
      4. `always_escalate`: escalate 100% of items (`final = turn2`).
    """
    n = len(records)
    if n == 0:
        return {"n": 0, "operating_points": {}}

    p_cal = np.asarray(
        [float(r["p_sufficient"]) if r.get("p_sufficient") is not None else 0.0 for r in records],
        dtype=np.float64,
    )
    p_bayes = compute_bayes_prior_probs(p_cal, pi_live=pi_live, pi_cal=pi_cal)

    t1_ch = np.asarray([int(r["turn1_chain_hit"]) for r in records], dtype=np.int64)
    t2_ch = np.asarray([int(r["turn2_chain_hit"]) for r in records], dtype=np.int64)
    has_em = all(r.get("turn1_em_hit") is not None and r.get("turn2_em_hit") is not None for r in records)
    t1_em = np.asarray([int(r["turn1_em_hit"]) for r in records], dtype=np.int64) if has_em else None
    t2_em = np.asarray([int(r["turn2_em_hit"]) for r in records], dtype=np.int64) if has_em else None
    has_f1 = all(r.get("turn1_f1") is not None and r.get("turn2_f1") is not None for r in records)
    t1_f1 = np.asarray([float(r["turn1_f1"]) for r in records], dtype=np.float64) if has_f1 else None
    t2_f1 = np.asarray([float(r["turn2_f1"]) for r in records], dtype=np.float64) if has_f1 else None
    has_toks = all(
        r.get("turn1_prompt_toks") is not None and r.get("turn2_prompt_toks") is not None for r in records
    )
    t1_tok = np.asarray([int(r["turn1_prompt_toks"]) for r in records], dtype=np.float64) if has_toks else None
    t2_tok = np.asarray([int(r["turn2_prompt_toks"]) for r in records], dtype=np.float64) if has_toks else None

    def _eval_mask(esc_mask: np.ndarray, threshold_val: Optional[float], desc: str) -> Dict[str, Any]:
        ch = np.where(esc_mask, t2_ch, t1_ch)
        out_pt: Dict[str, Any] = {
            "description": desc,
            "threshold": (round(float(threshold_val), 6) if threshold_val is not None else None),
            "n": n,
            "n_escalated": int(np.sum(esc_mask)),
            "escalation_rate_pct": round(100.0 * float(np.mean(esc_mask)), 3),
            "chain_recall_pct": round(100.0 * float(np.mean(ch)), 3),
        }
        if has_em and t1_em is not None and t2_em is not None:
            em = np.where(esc_mask, t2_em, t1_em)
            out_pt["e2e_em_pct"] = round(100.0 * float(np.mean(em)), 3)
        if has_f1 and t1_f1 is not None and t2_f1 is not None:
            f1 = np.where(esc_mask, t2_f1, t1_f1)
            out_pt["e2e_f1_pct"] = round(100.0 * float(np.mean(f1)), 3)
        if has_toks and t1_tok is not None and t2_tok is not None:
            toks = np.where(esc_mask, t2_tok, t1_tok)
            out_pt["mean_prompt_toks"] = round(float(np.mean(toks)), 1)
        return out_pt

    ops: Dict[str, Any] = {
        "id_tau_stop_50_50": _eval_mask(
            p_cal < float(tau_stop_id), float(tau_stop_id), "50/50 ID MuSiQue-dev tau_stop"
        ),
        "bayes_prior_pi025": _eval_mask(
            p_bayes < float(tau_stop_id),
            float(tau_stop_id),
            f"Closed-form Bayes prior (pi_live={pi_live} vs pi_cal={pi_cal}, p_bayes < tau_stop_id)",
        ),
        "bayes_prior_pi025_at_05": _eval_mask(
            p_bayes < 0.5,
            0.5,
            f"Closed-form Bayes prior (pi_live={pi_live} vs pi_cal={pi_cal}, p_bayes < 0.50)",
        ),
    }
    if tau_stop_live is not None:
        ops["live_2wiki_cal_tau_stop"] = _eval_mask(
            p_cal < float(tau_stop_live),
            float(tau_stop_live),
            "Disjoint 2Wiki[:500] live-calibrated tau_stop_live",
        )
    ops["always_escalate"] = _eval_mask(
        np.ones(n, dtype=bool), None, "Always escalate to Turn 2 (100% budget)"
    )

    return {
        "n": n,
        "pi_live": float(pi_live),
        "pi_cal": float(pi_cal),
        "tau_stop_id": float(tau_stop_id),
        "tau_stop_live": (float(tau_stop_live) if tau_stop_live is not None else None),
        "operating_points": ops,
    }


def calibrate_set_head_on_tune(
    model: Any,
    tune_items: Sequence[Dict[str, Any]],
    init_card_weights: Optional[Sequence[float]] = None,
    max_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit post-hoc `(T_set > 0, set_card_bias[0..3])` strictly on `sufficient == 1` tune items."""
    if getattr(model, "set_head", None) is None:
        return {}
    model.eval()
    eval_dev = list(tune_items[:max_items]) if max_items is not None else list(tune_items)
    subset_to_idx = {s: i for i, s in enumerate(model.set_head.tables.subsets)}
    m_slots = int(model.set_head.m)

    raw_logits_list: List[torch.Tensor] = []
    valid_list: List[torch.Tensor] = []
    gold_slot_list: List[torch.Tensor] = []
    n_gold_list: List[int] = []
    target_idx_list: List[int] = []

    active_items = [
        it
        for it in eval_dev
        if int(it.get("sufficient", 1) or 0) == 1 and bool(it.get("gold_indices"))
    ]
    if hasattr(model, "predict_pool_batch"):
        preds = model.predict_pool_batch(
            [str(it["question"]) for it in active_items],
            [it["candidates"] for it in active_items],
            batch_size=16,
            decode_spans=False,
            return_set_logits=True,
        )
    else:
        preds = [
            model.predict_pool(
                it["question"],
                it["candidates"],
                use_compiled=False,
                return_set_logits=True,
            )
            for it in active_items
        ]

    for it, pred in zip(active_items, preds):
        gold = [int(g) for g in (it.get("gold_indices") or [])]
        raw_lg = pred.get("set_raw_subset_logits", pred.get("set_subset_logits"))
        if raw_lg is None:
            continue
        g_set = set(gold)
        top_m = list(pred.get("top8_indices") or pred.get("set_top_m_cands") or [])
        g_slot = torch.zeros(m_slots, dtype=torch.float32)
        ranks_list: List[int] = []
        for r, ci in enumerate(top_m[:m_slots]):
            if int(ci) in g_set:
                g_slot[r] = 1.0
                ranks_list.append(r)
        ranks = tuple(ranks_list)
        tgt_idx = int(subset_to_idx[ranks]) if (len(ranks) == len(g_set) and ranks in subset_to_idx) else -1

        raw_logits_list.append(raw_lg)
        valid_list.append(pred["set_subset_valid"])
        gold_slot_list.append(g_slot)
        n_gold_list.append(len(g_set))
        target_idx_list.append(tgt_idx)

    set_cal = fit_set_temperature_and_card_bias(
        raw_subset_logits=raw_logits_list,
        subset_valid=valid_list,
        gold_slot_masks=gold_slot_list,
        n_gold_list=n_gold_list,
        target_indices=target_idx_list,
        tables=model.set_head.tables,
        init_card_weights=init_card_weights,
    )
    with torch.no_grad():
        model.set_head.set_temperature.fill_(float(set_cal["set_temperature"]))
        model.set_head.set_card_bias.copy_(
            torch.tensor(
                set_cal["set_card_bias"],
                dtype=model.set_head.set_card_bias.dtype,
                device=model.set_head.set_card_bias.device,
            )
        )
    return set_cal


def calibrate_scry_on_id_dev(
    model: Any,
    dev_items: Sequence[Dict[str, Any]],
    suff_dev_items: Optional[Sequence[Dict[str, Any]]] = None,
    max_items: Optional[int] = None,
    init_card_weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fit post-hoc ID-only calibration (`tau_sel`, `suff_temperature`, `tau_stop`, and V2 `T_set` + `set_card_bias`)."""
    model.eval()
    eval_dev = list(dev_items[:max_items]) if max_items is not None else list(dev_items)

    scores_list: List[List[float]] = []
    probs_list: List[List[float]] = []
    gold_list: List[List[int]] = []
    raw_logits_list: List[torch.Tensor] = []
    set_valid_list: List[torch.Tensor] = []
    gold_slot_list: List[torch.Tensor] = []
    n_gold_list: List[int] = []
    set_target_list: List[int] = []

    has_set_head = getattr(model, "set_head", None) is not None
    subset_to_idx = (
        {s: i for i, s in enumerate(model.set_head.tables.subsets)} if has_set_head else {}
    )
    m_slots = int(model.set_head.m) if has_set_head else 8

    if hasattr(model, "predict_pool_batch"):
        dev_preds = model.predict_pool_batch(
            [str(it["question"]) for it in eval_dev],
            [it["candidates"] for it in eval_dev],
            batch_size=16,
            decode_spans=False,
            return_set_logits=has_set_head,
        )
    else:
        dev_preds = [
            model.predict_pool(
                it["question"],
                it["candidates"],
                use_compiled=False,
                return_set_logits=has_set_head,
            )
            for it in eval_dev
        ]

    for it, pred in zip(eval_dev, dev_preds):
        scores_list.append(pred["scores"])
        probs_list.append(pred["probs"])
        gold = [int(g) for g in (it.get("gold_indices") or [])]
        gold_list.append(gold)
        if has_set_head and int(it.get("sufficient", 1) or 0) == 1 and gold:
            raw_lg = pred.get("set_raw_subset_logits", pred.get("set_subset_logits"))
            if raw_lg is not None:
                g_set = set(gold)
                top_m = list(pred.get("top8_indices") or pred.get("set_top_m_cands") or [])
                g_slot = torch.zeros(m_slots, dtype=torch.float32)
                ranks_list: List[int] = []
                for r, ci in enumerate(top_m[:m_slots]):
                    if int(ci) in g_set:
                        g_slot[r] = 1.0
                        ranks_list.append(r)
                ranks = tuple(ranks_list)
                tgt_idx = int(subset_to_idx[ranks]) if (len(ranks) == len(g_set) and ranks in subset_to_idx) else -1
                raw_logits_list.append(raw_lg)
                set_valid_list.append(pred["set_subset_valid"])
                gold_slot_list.append(g_slot)
                n_gold_list.append(len(g_set))
                set_target_list.append(tgt_idx)

    sel_cal = calibrate_tau_sel(
        scores_list=scores_list,
        probs_list=probs_list,
        gold_indices_list=gold_list,
        min_k=model.config.min_dynamic_k,
        max_k=model.config.max_dynamic_k,
    )
    tau_f1_2_4_cal = calibrate_tau_f1(
        scores_list=scores_list,
        probs_list=probs_list,
        gold_indices_list=gold_list,
        min_k=2,
        max_k=4,
    )
    tau_f1_1_4_cal = calibrate_tau_f1(
        scores_list=scores_list,
        probs_list=probs_list,
        gold_indices_list=gold_list,
        min_k=1,
        max_k=4,
    )
    with torch.no_grad():
        model.heads.tau_sel.fill_(float(sel_cal["tau_sel"]))

    set_cal: Dict[str, Any] = {}
    if has_set_head:
        set_cal = fit_set_temperature_and_card_bias(
            raw_subset_logits=raw_logits_list,
            subset_valid=set_valid_list,
            gold_slot_masks=gold_slot_list,
            n_gold_list=n_gold_list,
            target_indices=set_target_list,
            tables=model.set_head.tables,
            init_card_weights=init_card_weights,
        )
        with torch.no_grad():
            model.set_head.set_temperature.fill_(float(set_cal["set_temperature"]))
            model.set_head.set_card_bias.copy_(
                torch.tensor(
                    set_cal["set_card_bias"],
                    dtype=model.set_head.set_card_bias.dtype,
                    device=model.set_head.set_card_bias.device,
                )
            )

    suff_cal: Dict[str, Any] = {}
    stop_cal: Dict[str, Any] = {}
    if suff_dev_items:
        eval_suff = list(suff_dev_items[:max_items]) if max_items is not None else list(suff_dev_items)
        if hasattr(model, "predict_pool_batch"):
            suff_preds = model.predict_pool_batch(
                [str(it["question"]) for it in eval_suff],
                [it["candidates"] for it in eval_suff],
                batch_size=16,
                decode_spans=False,
            )
        else:
            suff_preds = [
                model.predict_pool(it["question"], it["candidates"], use_compiled=False)
                for it in eval_suff
            ]
        suff_logits: List[float] = [float(p["suff_logit"]) for p in suff_preds]
        suff_labels: List[int] = [int(it["sufficient"]) for it in eval_suff]

        suff_cal = fit_temperature_scaling(suff_logits, suff_labels, fit_bias=True)
        temp = float(suff_cal["temperature"])
        bias = float(suff_cal["bias"])
        with torch.no_grad():
            model.heads.suff_temperature.fill_(temp)
            model.heads.suff_bias.fill_(bias)

        cal_probs = 1.0 / (
            1.0 + np.exp(-(np.asarray(suff_logits, dtype=np.float64) + bias) / max(temp, 1e-3))
        )
        stop_cal = calibrate_tau_stop(cal_probs, suff_labels)
        with torch.no_grad():
            model.heads.tau_stop.fill_(float(stop_cal["tau_stop"]))

    out_cal: Dict[str, Any] = {
        "tau_sel_calibration": sel_cal,
        "tau_f1_2_4_calibration": tau_f1_2_4_cal,
        "tau_f1_1_4_calibration": tau_f1_1_4_cal,
        "tau_f1_2_4": float(tau_f1_2_4_cal["tau_f1"]),
        "tau_f1_1_4": float(tau_f1_1_4_cal["tau_f1"]),
        "suff_temperature_calibration": suff_cal,
        "tau_stop_calibration": stop_cal,
    }
    if has_set_head:
        out_cal["set_temperature_calibration"] = set_cal
        out_cal["set_temperature"] = float(set_cal["set_temperature"])
        out_cal["set_card_bias"] = list(set_cal["set_card_bias"])
    return out_cal


def recalibrate_v2_checkpoint_on_tune(
    ckpt_dir: str | Path,
    model: Optional[Any] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.bfloat16,
    max_items: Optional[int] = None,
    recalibrate_all_heads: bool = False,
    save: bool = True,
) -> Dict[str, Any]:
    """Post-hoc tune-only `(T_set, set_card_bias)` recalibration for any V2 checkpoint (`0` retraining).

    Strictly loads `musique_dev_tune` (`N=1,208`), enforces `assert_pool_v2_locks`, and hard-asserts
    `0` overlap with `musique_dev_eval` (`N=1,209`). Updates `model.set_head` buffers in place and
    persists `scry_set_head.pt` + byte-identical `id_calibration.json` into both `final/` and parent.
    """
    from scry.data.pools import build_controlled_sufficiency_eval_pool, load_musique_dev_tune_pools
    from scry.data.v2_locks import (
        assert_pool_v2_locks,
        get_musique_dev_eval_ids,
        get_musique_dev_tune_ids,
    )
    from scry.models.scry_model import ScryModel

    p = Path(ckpt_dir)
    if (p / "final" / "scry_config.json").is_file():
        run_dir, final_dir = p, p / "final"
    elif (p / "scry_config.json").is_file():
        final_dir = p
        run_dir = p.parent if p.name == "final" else p
    else:
        raise FileNotFoundError(f"Could not locate scry_config.json under {p}")

    # Load musique_dev_tune ONLY and hard-assert zero overlap with musique_dev_eval.
    msq_tune = load_musique_dev_tune_pools(seed=42, target_k=20)
    assert_pool_v2_locks(msq_tune, context="v2_recalibrate_musique_dev_tune")
    tune_expected = set(get_musique_dev_tune_ids())
    eval_forbidden = set(get_musique_dev_eval_ids())
    actual_ids = {str(it["item_id"]) for it in msq_tune}
    if actual_ids & eval_forbidden:
        raise RuntimeError("CRITICAL LEAK: musique_dev_eval IDs appeared in recalibration tune pool!")
    if actual_ids != tune_expected:
        raise RuntimeError(f"musique_dev_tune mismatch: got {len(actual_ids)} vs expected {len(tune_expected)}")

    # Recover training `head1b_card_weights` strictly as L-BFGS initialization if logged.
    init_card_weights: Optional[List[float]] = None
    for meta_p in (final_dir / "scry_config.json", run_dir / "train_summary.json"):
        if meta_p.is_file():
            raw = json.loads(meta_p.read_text(encoding="utf-8"))
            cw = raw.get("head1b_card_weights") or (raw.get("extra_meta") or {}).get("head1b_card_weights")
            if isinstance(cw, list) and len(cw) >= 4:
                init_card_weights = [float(x) for x in cw]
                break

    loaded_here = model is None
    if model is None:
        dev = device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        model = ScryModel.from_pretrained(final_dir, dtype=dtype, device=dev)

    existing_cal: Dict[str, Any] = {}
    for cal_p in (final_dir / "id_calibration.json", run_dir / "id_calibration.json"):
        if cal_p.is_file():
            existing_cal = json.loads(cal_p.read_text(encoding="utf-8"))
            break

    if recalibrate_all_heads or not existing_cal:
        msq_suff_tune = build_controlled_sufficiency_eval_pool(msq_tune, seed=12345, target_k=20)
        assert_pool_v2_locks(msq_suff_tune, context="v2_recalibrate_musique_suff_tune")
        cal = calibrate_scry_on_id_dev(
            model=model,
            dev_items=msq_tune,
            suff_dev_items=msq_suff_tune,
            max_items=max_items,
            init_card_weights=init_card_weights,
        )
    else:
        cal = dict(existing_cal)
        if getattr(model, "set_head", None) is not None:
            set_cal = calibrate_set_head_on_tune(
                model=model,
                tune_items=msq_tune,
                init_card_weights=init_card_weights,
                max_items=max_items,
            )
            cal["set_temperature_calibration"] = set_cal
            cal["set_temperature"] = float(set_cal["set_temperature"])
            cal["set_card_bias"] = list(set_cal["set_card_bias"])

    cal["calibration_split"] = "musique_dev_tune"
    cal["n_tune_items"] = len(msq_tune[:max_items]) if max_items is not None else len(msq_tune)
    cal["zero_musique_dev_eval_overlap"] = True

    if save:
        torch.save(model.heads.state_dict(), final_dir / "scry_heads.pt")
        if getattr(model, "set_head", None) is not None:
            torch.save(model.set_head.state_dict(), final_dir / "scry_set_head.pt")
        cal_text = json.dumps(cal, indent=2) + "\n"
        (final_dir / "id_calibration.json").write_text(cal_text, encoding="utf-8")
        if run_dir != final_dir:
            (run_dir / "id_calibration.json").write_text(cal_text, encoding="utf-8")
            ts_p = run_dir / "train_summary.json"
            if ts_p.is_file():
                ts = json.loads(ts_p.read_text(encoding="utf-8"))
                ts["id_calibration"] = cal
                ts_p.write_text(json.dumps(ts, indent=2) + "\n", encoding="utf-8")

    if loaded_here:
        del model
    return cal
