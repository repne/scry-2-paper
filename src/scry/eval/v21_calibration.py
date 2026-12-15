"""Scry 2.1 disjunctive-aware calibration, U_{1/4} composite Bayes decoding, and TREC/BEIR metrics.

Covers:
  - Linear-gain `trec_eval` `ndcg_cut_10`, pool-reachable ceilings, and binary `MRR@10`.
  - Unified 1-hop OR (`Singleton-EM`, `Disjunctive F1`) and multi-hop AND (`Exact-Set EM`,
    `Chain Recall`, `Passage F1`) closed-pool metrics.
  - Closed-form hedging-free composite Bayes utility `U_{1/4}(S, S') = 0.25 * I[S == S'] + 0.75 * F1(S, S')`
    for both 162-subset Head 1B and 4-cardinality Head 1C.
  - Cardinality-balanced unclamped float64 L-BFGS calibration (`||grad||_inf < 1e-4`) with
    T-scaled log-prior shift on `v21_cal_fit` / `v21_cal_val`.
  - Non-MS-MARCO-`suff=0` 60/40 stratum-weighted 5-fold OOF Platt scaling and dependency-free
    regularized incomplete beta (`betainc` / `betaincinv`) Kish-`N_eff` Clopper-Pearson LCB
    sufficiency threshold selection for both Head 2 and matched external rerankers.
  - Stratified equal-weight paired bootstrap confidence intervals (`H3`: FiQA + SCIDOCS).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.eval.metrics import select_dynamic_indices, select_topk_indices
from scry.eval.v2_eval import (
    COUNT_F1_MAT_4X4,
    F1_MAT_162,
    F2_MAT_162,
    SUBSETS_162,
    decode_head1b_modes,
    decode_head1c_count,
)

# Closed-form hedging-free composite Bayes utilities: U_{1/4} = 0.25 * I + 0.75 * F1.
# At lambda* = 1/4, the pair-over-singleton hedging threshold (1 + 2*lam) / (2*(1 - lam)) equals 1.
U_1_4_MAT_162: np.ndarray = 0.25 * np.eye(162, dtype=np.float64) + 0.75 * F1_MAT_162.astype(np.float64)
U_1_4_COUNT_MAT_4X4: np.ndarray = 0.25 * np.eye(4, dtype=np.float64) + 0.75 * COUNT_F1_MAT_4X4.astype(np.float64)

# Target 60/40 evaluation stratum probabilities across the 8 (hop in 1..4, suff in {0, 1}) cells.
TARGET_SUFF_STRATUM_PROB: Dict[Tuple[int, int], float] = {
    (1, 0): 0.30,
    (1, 1): 0.30,
    (2, 0): 0.10,
    (2, 1): 0.10,
    (3, 0): 0.04,
    (3, 1): 0.04,
    (4, 0): 0.06,
    (4, 1): 0.06,
}

# Target 60/40 mixed-traffic cardinality prior: 60% 1-hop + 40% MuSiQue-tune hop shares (626/380/202 of 1,208).
PI_60_40: Tuple[float, float, float, float] = (
    0.60,
    0.40 * (626.0 / 1208.0),
    0.40 * (380.0 / 1208.0),
    0.40 * (202.0 / 1208.0),
)
LOG_PI_60_40_REL_C2: Tuple[float, float, float, float] = tuple(
    math.log(p / PI_60_40[1]) for p in PI_60_40
)
TAU_PRIOR_GRID: Tuple[float, ...] = (0.0, 0.5, 1.0)
SUB_CARD_IDX_162: np.ndarray = np.array([len(s) - 1 for s in SUBSETS_162], dtype=np.int64)
SUB_TO_IDX_162: Dict[Tuple[int, ...], int] = {s: i for i, s in enumerate(SUBSETS_162)}

V21_TAU_GRID: np.ndarray = np.unique(
    np.round(
        np.concatenate(
            [
                np.geomspace(1e-5, 0.05, 60),
                np.linspace(0.05, 0.99, 189),
            ]
        ),
        6,
    )
)


# ---------------------------------------------------------------------------
# 1. Exact trec_eval / BEIR Ranking Metrics (Linear Gain)
# ---------------------------------------------------------------------------


def rank_candidates_trec_eval(
    doc_ids: Sequence[str],
    scores: Sequence[float],
) -> List[Tuple[str, float]]:
    """Sort `(doc_id, score)` matching `trec_eval` tie-breaking: `(score DESC, doc_id DESC)`."""
    if len(doc_ids) != len(scores):
        raise ValueError(f"doc_ids ({len(doc_ids)}) and scores ({len(scores)}) length mismatch")
    pairs = [(str(d), float(s)) for d, s in zip(doc_ids, scores)]
    pairs.sort(key=lambda t: (t[1], t[0]), reverse=True)
    return pairs


def linear_gain(rel: int) -> float:
    """Linear gain matching `trec_eval -m ndcg_cut.10`: `rel` for `rel > 0`, else `0.0`."""
    return float(rel) if int(rel) > 0 else 0.0


def compute_dcg_at_k(
    ranked_doc_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int = 10,
) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_doc_ids[: int(k)], start=1):
        rel = int(qrels.get(str(did), 0))
        if rel > 0:
            dcg += linear_gain(rel) / math.log2(float(rank + 1))
    return float(dcg)


def compute_idcg_at_k(qrels: Mapping[str, int], k: int = 10) -> float:
    pos_rels = sorted((int(r) for r in qrels.values() if int(r) > 0), reverse=True)
    idcg = 0.0
    for rank, rel in enumerate(pos_rels[: int(k)], start=1):
        idcg += linear_gain(rel) / math.log2(float(rank + 1))
    return float(idcg)


def compute_ndcg_cut_k(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    qrels: Mapping[str, int],
    k: int = 10,
) -> float:
    """Compute `trec_eval` `ndcg_cut_k` using linear gain and full-dataset `IDCG@k`."""
    idcg = compute_idcg_at_k(qrels, k=k)
    if idcg <= 0.0:
        return 0.0
    ranked = [did for did, _ in rank_candidates_trec_eval(doc_ids, scores)]
    return float(compute_dcg_at_k(ranked, qrels, k=k) / idcg)


def compute_pool_ceiling_ndcg_cut_k(
    pool_doc_ids: Sequence[str],
    qrels: Mapping[str, int],
    k: int = 10,
) -> float:
    """Oracle rerank of candidates present in the pool divided by full-dataset `IDCG@k`."""
    idcg = compute_idcg_at_k(qrels, k=k)
    if idcg <= 0.0:
        return 0.0
    seen = set()
    uniq_rels: List[int] = []
    for did in pool_doc_ids:
        s = str(did)
        if s in seen:
            continue
        seen.add(s)
        r = int(qrels.get(s, 0))
        if r > 0:
            uniq_rels.append(r)
    uniq_rels.sort(reverse=True)
    dcg = sum(linear_gain(r) / math.log2(float(rank + 1)) for rank, r in enumerate(uniq_rels[: int(k)], start=1))
    return float(dcg / idcg)


def compute_mrr_at_k(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    qrels: Mapping[str, int],
    k: int = 10,
    rel_threshold: int = 1,
) -> float:
    """Binary reciprocal rank truncated at `@k` (`rel >= rel_threshold`)."""
    ranked = [did for did, _ in rank_candidates_trec_eval(doc_ids, scores)]
    thr = int(rel_threshold)
    for rank, did in enumerate(ranked[: int(k)], start=1):
        if int(qrels.get(str(did), 0)) >= thr:
            return 1.0 / float(rank)
    return 0.0


# ---------------------------------------------------------------------------
# 2. Closed-Pool Set Metrics (1-Hop OR, Multi-Hop AND, Unified)
# ---------------------------------------------------------------------------


def singleton_em(selected_indices: Sequence[int], gold_indices: Sequence[int]) -> float:
    """1-hop OR Singleton-EM: `I[|S| == 1 and S subseteq Y+_qrel]`."""
    sel = list(dict.fromkeys(int(x) for x in selected_indices))
    g_set = {int(x) for x in gold_indices}
    return 1.0 if (len(sel) == 1 and sel[0] in g_set) else 0.0


def disjunctive_f1(selected_indices: Sequence[int], gold_indices: Sequence[int]) -> float:
    """1-hop OR Disjunctive F1: `2 * I[S intersect Y+_qrel != empty] / (1 + |S|)`."""
    sel = list(dict.fromkeys(int(x) for x in selected_indices))
    if not sel:
        return 0.0
    g_set = {int(x) for x in gold_indices}
    hit = any(s in g_set for s in sel)
    return (2.0 / float(1 + len(sel))) if hit else 0.0


def exact_set_em(selected_indices: Sequence[int], gold_indices: Sequence[int]) -> float:
    """Multi-hop AND Exact-Set EM: `I[S == Y+_chain]`."""
    s_set = {int(x) for x in selected_indices}
    g_set = {int(x) for x in gold_indices}
    return 1.0 if (bool(g_set) and s_set == g_set) else 0.0


def chain_recall(selected_indices: Sequence[int], gold_indices: Sequence[int]) -> float:
    """Multi-hop AND Chain Recall: `I[Y+_chain subseteq S]`."""
    s_set = {int(x) for x in selected_indices}
    g_set = {int(x) for x in gold_indices}
    return 1.0 if (bool(g_set) and g_set.issubset(s_set)) else 0.0


def passage_f1(selected_indices: Sequence[int], gold_indices: Sequence[int]) -> float:
    """Multi-hop AND Passage F1: `2 * |S intersect Y+| / (|S| + |Y+|)`."""
    s_set = {int(x) for x in selected_indices}
    g_set = {int(x) for x in gold_indices}
    tp = len(s_set & g_set)
    return (2.0 * float(tp) / float(len(s_set) + len(g_set))) if tp > 0 else 0.0


def unified_minimal_set_em(
    selected_indices: Sequence[int],
    gold_indices: Sequence[int],
    is_onehop: bool,
) -> float:
    return singleton_em(selected_indices, gold_indices) if is_onehop else exact_set_em(selected_indices, gold_indices)


def unified_passage_f1(
    selected_indices: Sequence[int],
    gold_indices: Sequence[int],
    is_onehop: bool,
) -> float:
    return disjunctive_f1(selected_indices, gold_indices) if is_onehop else passage_f1(selected_indices, gold_indices)


def apply_t_scaled_log_prior_shift(
    b_card_bal: Sequence[float],
    temperature: float,
    tau_prior: float,
    pi_target: Sequence[float] = PI_60_40,
) -> List[float]:
    """T-scaled log-prior shift: `b^(tau)[c-1] = b_bal[c-1] + T * tau_prior * log(pi(c) / pi(2))`."""
    if len(b_card_bal) != 4 or len(pi_target) != 4:
        raise ValueError("Expected length-4 b_card_bal and pi_target")
    t = float(temperature)
    tp = float(tau_prior)
    p2 = max(float(pi_target[1]), 1e-12)
    return [
        float(b_card_bal[c]) + t * tp * math.log(max(float(pi_target[c]), 1e-12) / p2)
        for c in range(4)
    ]


# ---------------------------------------------------------------------------
# 3. Float64 L-BFGS Optimizer (`||grad||_inf < 1e-4`)
# ---------------------------------------------------------------------------


def _run_lbfgs_float64(
    params: Sequence[torch.Tensor],
    loss_fn: Callable[[], torch.Tensor],
    grad_tol: float = 1e-4,
    max_iter: int = 200,
    label: str = "lbfgs",
) -> Tuple[float, float]:
    """Minimize `loss_fn()` in float64 using strong-Wolfe L-BFGS and check `||grad||_inf < grad_tol`."""
    grad_inf = float("inf")
    with torch.inference_mode(False), torch.enable_grad():
        for attempt in range(3):
            opt = torch.optim.LBFGS(
                list(params),
                lr=1.0 if attempt < 2 else 0.5,
                max_iter=int(max_iter),
                max_eval=int(max_iter * 2),
                tolerance_grad=1e-11,
                tolerance_change=1e-15,
                history_size=25,
                line_search_fn="strong_wolfe",
            )

            def _closure(_opt: torch.optim.Optimizer = opt) -> torch.Tensor:
                _opt.zero_grad()
                loss = loss_fn()
                loss.backward()
                return loss

            opt.step(_closure)

            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            final_loss = loss_fn()
            final_loss.backward()
            grad_inf = max(
                float(p.grad.detach().abs().max().item()) if p.grad is not None else float("inf")
                for p in params
            )
            if math.isfinite(grad_inf) and grad_inf < float(grad_tol):
                return float(final_loss.detach().item()), float(grad_inf)

        raise RuntimeError(
            f"[{label}] Float64 L-BFGS did not reach gradient tolerance: ||grad||_inf={grad_inf:.3e} >= {grad_tol:.1e}"
        )


def _cardinality_balanced_weights(items: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Compute equal per-cardinality weights over present `c in {1, 2, 3, 4}` summing to 1.0."""
    cards = np.array(
        [1 if bool(it.get("is_onehop")) else max(1, min(4, len(it["gold_indices"]))) for it in items],
        dtype=np.int64,
    )
    present_cards = sorted(set(int(c) for c in cards.tolist()))
    per_card_mass = 1.0 / float(len(present_cards))
    w = np.zeros(len(items), dtype=np.float64)
    for c in present_cards:
        mask = cards == c
        w[mask] = per_card_mass / float(np.sum(mask))
    return w


# ---------------------------------------------------------------------------
# 4. Head 1B Disjunctive-Aware Calibration & U_{1/4} Decoding
# ---------------------------------------------------------------------------


def fit_v21_head1b_on_fit(
    fit_items: Sequence[Mapping[str, Any]],
    fit_preds: Sequence[Mapping[str, Any]],
    l2_reg: float = 1e-4,
    grad_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Fit unclamped `(T_set > 0, b_card_bal[0..3])` on `v21_cal_fit` in float64 (`||grad||_inf < 1e-4`).

    Uses cardinality-balanced weights (`b_card_bal[1] = 0.0`):
      - Multi-hop (2..4h): conjunctive NLL + 0.5 * (1 - E[F1]).
      - 1-hop: marginal singleton NLL `-log sum_{S in T_i} P_cal(S) + 0.5 * (1 - E[Disjunctive-F1])`.
    """
    n = len(fit_items)
    if n == 0 or len(fit_preds) != n:
        raise ValueError(f"fit_items ({n}) and fit_preds ({len(fit_preds)}) mismatch or empty")

    weights_np = _cardinality_balanced_weights(fit_items)
    logits_np = np.stack(
        [np.asarray(p["raw_subset_logits_162"], dtype=np.float64) for p in fit_preds],
        axis=0,
    )  # [N, 162]

    target_mask_np = np.zeros((n, 162), dtype=np.bool_)
    has_target_np = np.zeros((n,), dtype=np.bool_)
    reward_f1_np = np.zeros((n, 162), dtype=np.float64)

    for i, (it, pred) in enumerate(zip(fit_items, fit_preds)):
        is_1h = bool(it.get("is_onehop"))
        gold_set = {int(x) for x in it["gold_indices"]}
        top8 = [int(x) for x in pred["top8_indices"]]
        top8_map = {orig_i: slot for slot, orig_i in enumerate(top8)}
        gold_slots = {top8_map[g] for g in gold_set if g in top8_map}

        if is_1h:
            for sl in sorted(gold_slots):
                s_idx = SUB_TO_IDX_162[(sl,)]
                target_mask_np[i, s_idx] = True
            has_target_np[i] = len(gold_slots) > 0
            for si, sub in enumerate(SUBSETS_162):
                if any(sl in gold_slots for sl in sub):
                    reward_f1_np[i, si] = 2.0 / float(1 + len(sub))
        else:
            g_tot = max(1, len(gold_set))
            if len(gold_slots) == len(gold_set) and 1 <= len(gold_slots) <= 4:
                key = tuple(sorted(gold_slots))
                if key in SUB_TO_IDX_162:
                    target_mask_np[i, SUB_TO_IDX_162[key]] = True
                    has_target_np[i] = True
            for si, sub in enumerate(SUBSETS_162):
                tp = sum(1 for sl in sub if sl in gold_slots)
                if tp > 0:
                    reward_f1_np[i, si] = 2.0 * float(tp) / float(len(sub) + g_tot)

    logits_t = torch.from_numpy(logits_np)
    weights_t = torch.from_numpy(weights_np)
    target_mask_t = torch.from_numpy(target_mask_np)
    has_target_t = torch.from_numpy(has_target_np)
    reward_t = torch.from_numpy(reward_f1_np)
    sub_card_t = torch.from_numpy(SUB_CARD_IDX_162)

    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    free_b = torch.zeros((3,), dtype=torch.float64, requires_grad=True)

    def _full_b() -> torch.Tensor:
        z = torch.zeros(1, dtype=torch.float64)
        return torch.cat([free_b[0:1], z, free_b[1:2], free_b[2:3]], dim=0)

    def _loss_fn() -> torch.Tensor:
        temp = torch.exp(log_t)
        cb = _full_b()
        cal_logits = (logits_t + cb[sub_card_t].unsqueeze(0)) / temp
        log_p = F.log_softmax(cal_logits, dim=-1)
        p = torch.exp(log_p)

        masked_lp = torch.where(target_mask_t, log_p, torch.full_like(log_p, -1e9))
        nll_raw = -torch.logsumexp(masked_lp, dim=-1)
        nll = torch.where(has_target_t, nll_raw, torch.zeros_like(nll_raw))

        exp_f1_loss = 1.0 - (p * reward_t).sum(dim=-1)
        item_loss = nll + 0.5 * exp_f1_loss
        return (weights_t * item_loss).sum() + float(l2_reg) * (free_b ** 2).sum()

    final_loss, grad_inf = _run_lbfgs_float64(
        [log_t, free_b],
        _loss_fn,
        grad_tol=grad_tol,
        max_iter=250,
        label="v21_head1b",
    )

    t_set = float(torch.exp(log_t).detach().item())
    b_bal = [float(x) for x in _full_b().detach().tolist()]
    by_tau = {
        str(tp): apply_t_scaled_log_prior_shift(b_bal, t_set, tp, PI_60_40)
        for tp in TAU_PRIOR_GRID
    }
    return {
        "t_set": t_set,
        "set_temperature": t_set,
        "b_card_bal": b_bal,
        "b_card_by_tau_prior": by_tau,
        "grad_inf": grad_inf,
        "final_loss": final_loss,
        "n_fit": n,
        "n_contained": int(has_target_np.sum()),
    }


def _weighted_60_40_val_metrics(
    val_items: Sequence[Mapping[str, Any]],
    per_seed_sel_lists: Sequence[Sequence[Sequence[int]]],
) -> Dict[str, float]:
    """Compute 3-seed per-item-mean `0.60 * 1h + 0.40 * mh` Unified Minimal-Set EM and Passage F1."""
    n_seeds = len(per_seed_sel_lists)
    em_1h, f1_1h, em_mh, f1_mh = [], [], [], []
    for i, it in enumerate(val_items):
        is_1h = bool(it.get("is_onehop"))
        gold = it["gold_indices"]
        em_i = float(np.mean([unified_minimal_set_em(per_seed_sel_lists[s][i], gold, is_1h) for s in range(n_seeds)]))
        f1_i = float(np.mean([unified_passage_f1(per_seed_sel_lists[s][i], gold, is_1h) for s in range(n_seeds)]))
        if is_1h:
            em_1h.append(em_i)
            f1_1h.append(f1_i)
        else:
            em_mh.append(em_i)
            f1_mh.append(f1_i)
    m_em_1h = float(np.mean(em_1h)) if em_1h else 0.0
    m_f1_1h = float(np.mean(f1_1h)) if f1_1h else 0.0
    m_em_mh = float(np.mean(em_mh)) if em_mh else 0.0
    m_f1_mh = float(np.mean(f1_mh)) if f1_mh else 0.0
    return {
        "weighted_unified_em": 0.60 * m_em_1h + 0.40 * m_em_mh,
        "weighted_unified_f1": 0.60 * m_f1_1h + 0.40 * m_f1_mh,
        "em_1h": m_em_1h,
        "f1_1h": m_f1_1h,
        "em_mh": m_em_mh,
        "f1_mh": m_f1_mh,
    }


def decode_head1b_v21_modes(
    top8_orig_indices: Sequence[int],
    subset_logits_162: Sequence[float],
    temperature: float = 1.0,
    k_gold: int = 2,
    card_bias: Optional[Sequence[float]] = None,
    utility: str = "u_1_4",
) -> Dict[str, List[int]]:
    """Decode Head 1B 162-subset logits using `"bayes_f1"` or `"u_1_4"` composite utility."""
    if utility == "bayes_f1":
        out = decode_head1b_modes(
            top8_orig_indices=top8_orig_indices,
            subset_logits_162=subset_logits_162,
            temperature=temperature,
            k_gold=k_gold,
            card_bias=card_bias,
        )
        out["u_1_4"] = list(out["bayes_f1"])
        return out
    if utility != "u_1_4":
        raise ValueError(f"Unknown Head 1B set decode utility: {utility!r}")

    t = max(float(temperature), 1e-4)
    raw_logits = np.asarray(subset_logits_162, dtype=np.float64)
    cal_logits = raw_logits.copy()
    if card_bias is not None:
        cb = np.asarray(card_bias, dtype=np.float64)
        if cb.shape[0] != 4:
            raise ValueError(f"Expected card_bias of length 4, got {cb.shape}")
        cal_logits = cal_logits + cb[SUB_CARD_IDX_162]
    scaled_logits = cal_logits / t
    probs = np.exp(scaled_logits - float(np.max(scaled_logits)))
    probs /= float(np.sum(probs))

    k_tgt = max(1, min(4, int(k_gold)))
    valid_k = np.flatnonzero(SUB_CARD_IDX_162 == (k_tgt - 1))
    si_kg = int(valid_k[int(np.argmax(scaled_logits[valid_k]))])
    si_u14 = int(np.argmax(probs @ U_1_4_MAT_162.T))
    si_f2 = int(np.argmax(probs @ F2_MAT_162.T))
    si_map = int(np.argmax(cal_logits))

    def _map(si: int) -> List[int]:
        return [int(top8_orig_indices[r]) for r in SUBSETS_162[si] if r < len(top8_orig_indices)]

    u14_sel = _map(si_u14)
    return {
        "fixed_k_gold": _map(si_kg),
        "bayes_f1": u14_sel,
        "u_1_4": list(u14_sel),
        "bayes_f2": _map(si_f2),
        "map": _map(si_map),
        "map_debiased": _map(si_map),
    }


def decode_head1c_v21_count(
    count_logits: Sequence[float],
    t_count: float = 1.0,
    count_card_bias: Optional[Sequence[float]] = None,
    utility: str = "u_1_4",
) -> int:
    """Decode Head 1C count `k in {1, 2, 3, 4}` using `"bayes_f1"` or matched `"u_1_4"`."""
    if utility == "bayes_f1":
        return int(
            decode_head1c_count(
                count_logits,
                t_count=t_count,
                count_card_bias=count_card_bias,
                bayes_f1=True,
            )
        )
    if utility != "u_1_4":
        raise ValueError(f"Unknown Head 1C count decode utility: {utility!r}")

    t = max(float(t_count), 1e-4)
    lg = np.asarray(count_logits, dtype=np.float64).copy()
    if lg.shape[0] != 4:
        raise ValueError(f"Expected count_logits of length 4, got {lg.shape}")
    if count_card_bias is not None:
        cb = np.asarray(count_card_bias, dtype=np.float64)
        if cb.shape[0] != 4:
            raise ValueError(f"Expected count_card_bias of length 4, got {cb.shape}")
        lg = lg + cb
    scaled = lg / t
    probs = np.exp(scaled - float(np.max(scaled)))
    probs /= float(np.sum(probs))
    return int(np.argmax(probs @ U_1_4_COUNT_MAT_4X4.T)) + 1


# ---------------------------------------------------------------------------
# 5. Dependency-Free Float64 Regularized Incomplete Beta & Clopper-Pearson
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float, max_iter: int = 400, eps: float = 3e-15) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function `I_x(a, b)` in float64 (`a > 0, b > 0, x in [0, 1]`)."""
    a_f = float(a)
    b_f = float(b)
    x_f = float(x)
    if a_f <= 0.0 or b_f <= 0.0:
        raise ValueError(f"betainc requires a > 0 and b > 0, got a={a_f}, b={b_f}")
    if x_f <= 0.0:
        return 0.0
    if x_f >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a_f + b_f)
        - math.lgamma(a_f)
        - math.lgamma(b_f)
        + a_f * math.log(x_f)
        + b_f * math.log(1.0 - x_f)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x_f < (a_f + 1.0) / (a_f + b_f + 2.0):
        val = bt * _betacf(a_f, b_f, x_f) / a_f
    else:
        val = 1.0 - bt * _betacf(b_f, a_f, 1.0 - x_f) / b_f
    return max(0.0, min(1.0, float(val)))


def betaincinv(p: float, a: float, b: float, tol: float = 1e-14) -> float:
    """Inverse regularized incomplete beta `I^{-1}_p(a, b)` via bisection (`< 1e-12` accuracy)."""
    p_f = float(p)
    a_f = float(a)
    b_f = float(b)
    if a_f <= 0.0 or b_f <= 0.0:
        raise ValueError(f"betaincinv requires a > 0 and b > 0, got a={a_f}, b={b_f}")
    if p_f <= 0.0:
        return 0.0
    if p_f >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        val = betainc(a_f, b_f, mid)
        if val < p_f:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


def clopper_pearson_lcb(k_eff: float, n_eff: float, alpha: float = 0.10) -> float:
    """One-sided `(1 - alpha)` Clopper-Pearson lower bound `Beta^{-1}(alpha; k_eff, n_eff - k_eff + 1)`."""
    n_f = float(n_eff)
    k_f = float(k_eff)
    a_f = float(alpha)
    if n_f <= 0.0 or k_f <= 0.0:
        return 0.0
    if k_f >= n_f:
        return float(a_f ** (1.0 / n_f))
    return betaincinv(a_f, k_f, n_f - k_f + 1.0)


def compute_60_40_stratum_weights(
    hop_counts: Sequence[int],
    sufficient_labels: Sequence[int],
) -> np.ndarray:
    """Importance weights targeting the 60/40 (`{2h:50%, 3h:20%, 4h:30%}`) 50/50 sufficiency mix."""
    n = len(hop_counts)
    if n == 0 or len(sufficient_labels) != n:
        raise ValueError("hop_counts and sufficient_labels mismatch or empty")
    hops = np.array([max(1, min(4, int(h))) for h in hop_counts], dtype=np.int64)
    ys = np.array([1 if int(y) > 0 else 0 for y in sufficient_labels], dtype=np.int64)
    w = np.zeros((n,), dtype=np.float64)
    for y_val in (0, 1):
        present_h = [h for h in (1, 2, 3, 4) if np.any((hops == h) & (ys == y_val))]
        if not present_h:
            continue
        p_sum = sum(TARGET_SUFF_STRATUM_PROB[(h, y_val)] for h in present_h)
        for h in present_h:
            mask = (hops == h) & (ys == y_val)
            p_cell = 0.5 * (TARGET_SUFF_STRATUM_PROB[(h, y_val)] / p_sum)
            w[mask] = p_cell / float(np.sum(mask))
    total = float(np.sum(w))
    if total > 0.0:
        w /= total
    return w


def make_stratified_5fold_ids(
    hop_counts: Sequence[int],
    sufficient_labels: Sequence[int],
    item_ids: Optional[Sequence[str]] = None,
    n_folds: int = 5,
    seed: int = 20261211,
) -> np.ndarray:
    """Deterministic stratified `n_folds` partition across the 8 `(hop in 1..4, suff in {0, 1})` cells."""
    n = len(hop_counts)
    if len(sufficient_labels) != n:
        raise ValueError("hop_counts and sufficient_labels length mismatch")
    folds = np.zeros((n,), dtype=np.int64)
    cells: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(n):
        key = (max(1, min(4, int(hop_counts[idx]))), 1 if int(sufficient_labels[idx]) > 0 else 0)
        cells.setdefault(key, []).append(idx)
    for key in sorted(cells.keys()):
        idxs = cells[key]
        idxs_sorted = sorted(
            idxs,
            key=lambda i: hashlib.sha256(
                f"{int(seed)}::{key[0]}::{key[1]}::{item_ids[i] if item_ids is not None else i}".encode("utf-8")
            ).hexdigest(),
        )
        for rank, orig_i in enumerate(idxs_sorted):
            folds[orig_i] = rank % int(n_folds)
    return folds


def select_shared_head1b_operating_point_on_val(
    val_items: Sequence[Mapping[str, Any]],
    val_preds_per_seed: Sequence[Sequence[Mapping[str, Any]]],
    fit_results_per_seed: Sequence[Mapping[str, Any]],
    tau_prior_grid: Sequence[float] = TAU_PRIOR_GRID,
    default_cal_per_seed: Optional[Sequence[Mapping[str, Any]]] = None,
    set_decode_utility: str = "u_1_4",
    max_mh_em_drop_pp: float = 1.5,
) -> Dict[str, Any]:
    """Select one shared `tau_prior` and reader decode mode across seeds on `v21_cal_val`."""
    _ = default_cal_per_seed
    n_seeds = len(val_preds_per_seed)
    grid_report: Dict[str, Dict[str, Any]] = {}
    ordered_taus = [float(tp) for tp in tau_prior_grid]

    for tp_f in ordered_taus:
        sel_f1_per_seed: List[List[List[int]]] = []
        sel_f2_per_seed: List[List[List[int]]] = []
        for s in range(n_seeds):
            t_set = float(fit_results_per_seed[s]["t_set"])
            b_shift = apply_t_scaled_log_prior_shift(fit_results_per_seed[s]["b_card_bal"], t_set, tp_f, PI_60_40)
            s_f1, s_f2 = [], []
            for pred in val_preds_per_seed[s]:
                dec = decode_head1b_v21_modes(
                    top8_orig_indices=pred["top8_indices"],
                    subset_logits_162=pred["raw_subset_logits_162"],
                    temperature=t_set,
                    k_gold=1,
                    card_bias=b_shift,
                    utility=set_decode_utility,
                )
                s_f1.append(dec["bayes_f1"])
                s_f2.append(dec["bayes_f2"])
            sel_f1_per_seed.append(s_f1)
            sel_f2_per_seed.append(s_f2)

        m_f1 = _weighted_60_40_val_metrics(val_items, sel_f1_per_seed)
        m_f2 = _weighted_60_40_val_metrics(val_items, sel_f2_per_seed)
        grid_report[str(tp_f)] = {"head1b_f1": m_f1, "head1b_f2": m_f2}

    ref_key = "0.0" if "0.0" in grid_report else str(ordered_taus[0])
    em_mh_tau0 = float(grid_report[ref_key]["head1b_f1"]["em_mh"])

    feasible: List[Tuple[Tuple[float, float, float], float]] = []
    fallback: List[Tuple[Tuple[float, float, float, float], float]] = []
    mh_drop_pp_by_tau: Dict[str, float] = {}

    for tp_f in ordered_taus:
        m_f1 = grid_report[str(tp_f)]["head1b_f1"]
        obj_key = (round(m_f1["weighted_unified_em"], 12), round(m_f1["weighted_unified_f1"], 12), -tp_f)
        drop_pp = 100.0 * (em_mh_tau0 - float(m_f1["em_mh"]))
        mh_drop_pp_by_tau[str(tp_f)] = round(drop_pp, 6)
        if drop_pp <= float(max_mh_em_drop_pp) + 1e-9:
            feasible.append((obj_key, tp_f))
        fallback.append(((-round(drop_pp, 12), obj_key[0], obj_key[1], obj_key[2]), tp_f))

    if feasible:
        best_tau = max(feasible, key=lambda pair: pair[0])[1]
        constraint_ok = True
    else:
        best_tau = max(fallback, key=lambda pair: pair[0])[1]
        constraint_ok = False

    chosen_entry = grid_report[str(best_tau)]
    f1_score = (chosen_entry["head1b_f1"]["weighted_unified_f1"], chosen_entry["head1b_f1"]["weighted_unified_em"])
    f2_score = (chosen_entry["head1b_f2"]["weighted_unified_f1"], chosen_entry["head1b_f2"]["weighted_unified_em"])
    locked_reader_mode = "head1b_f1" if f1_score >= f2_score else "head1b_f2"

    return {
        "locked_tau_prior": best_tau,
        "locked_reader_decode_mode": locked_reader_mode,
        "set_decode_utility": str(set_decode_utility),
        "ref_tau0_val_em_mh": em_mh_tau0,
        "default_val_em_mh": em_mh_tau0,
        "mh_em_drop_pp_by_tau": mh_drop_pp_by_tau,
        "max_mh_em_drop_pp": float(max_mh_em_drop_pp),
        "constraint_satisfied": bool(constraint_ok),
        "val_grid_report": grid_report,
    }


# ---------------------------------------------------------------------------
# 6. Matched Head 1C Calibration
# ---------------------------------------------------------------------------


def fit_v21_head1c_on_fit(
    fit_items: Sequence[Mapping[str, Any]],
    fit_preds: Sequence[Mapping[str, Any]],
    l2_reg: float = 1e-4,
    grad_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Fit unclamped float64 `(T_count > 0, count_card_bias_bal[0..3])` (`b[1]=0.0`)."""
    n = len(fit_items)
    if n == 0 or len(fit_preds) != n:
        raise ValueError("fit_items and fit_preds mismatch or empty")

    weights_np = _cardinality_balanced_weights(fit_items)
    logits_np = np.stack([np.asarray(p["count_logits"], dtype=np.float64) for p in fit_preds], axis=0)
    targets_np = np.array(
        [0 if bool(it.get("is_onehop")) else max(1, min(4, len(it["gold_indices"]))) - 1 for it in fit_items],
        dtype=np.int64,
    )

    logits_t = torch.from_numpy(logits_np)
    weights_t = torch.from_numpy(weights_np)
    targets_t = torch.from_numpy(targets_np)

    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    free_b = torch.zeros((3,), dtype=torch.float64, requires_grad=True)

    def _full_b() -> torch.Tensor:
        z = torch.zeros(1, dtype=torch.float64)
        return torch.cat([free_b[0:1], z, free_b[1:2], free_b[2:3]], dim=0)

    def _loss_fn() -> torch.Tensor:
        temp = torch.exp(log_t)
        cal_logits = (logits_t + _full_b().unsqueeze(0)) / temp
        ce = F.cross_entropy(cal_logits, targets_t, reduction="none")
        return (weights_t * ce).sum() + float(l2_reg) * (free_b ** 2).sum()

    final_loss, grad_inf = _run_lbfgs_float64(
        [log_t, free_b],
        _loss_fn,
        grad_tol=grad_tol,
        max_iter=250,
        label="v21_head1c",
    )

    t_count = float(torch.exp(log_t).detach().item())
    b_bal = [float(x) for x in _full_b().detach().tolist()]
    return {
        "t_count": t_count,
        "b_count_bal": b_bal,
        "b_count_by_tau_prior": {
            str(tp): apply_t_scaled_log_prior_shift(b_bal, t_count, tp, PI_60_40)
            for tp in TAU_PRIOR_GRID
        },
        "grad_inf": grad_inf,
        "final_loss": final_loss,
        "n_fit": n,
    }


def select_shared_head1c_tau_prior_on_val(
    val_items: Sequence[Mapping[str, Any]],
    val_preds_per_seed: Sequence[Sequence[Mapping[str, Any]]],
    fit_results_per_seed: Sequence[Mapping[str, Any]],
    tau_prior_grid: Sequence[float] = TAU_PRIOR_GRID,
    count_decode_utility: str = "u_1_4",
    max_mh_em_drop_pp: float = 1.5,
) -> Dict[str, Any]:
    """Select one shared `tau_prior_1c` across seeds on `v21_cal_val` symmetrically with Head 1B."""
    n_seeds = len(val_preds_per_seed)
    grid_report: Dict[str, Any] = {}
    ordered_taus = [float(tp) for tp in tau_prior_grid]

    for tp_f in ordered_taus:
        sel_per_seed: List[List[List[int]]] = []
        for s in range(n_seeds):
            t_cnt = float(fit_results_per_seed[s]["t_count"])
            b_shift = apply_t_scaled_log_prior_shift(fit_results_per_seed[s]["b_count_bal"], t_cnt, tp_f, PI_60_40)
            sels = []
            for pred in val_preds_per_seed[s]:
                k_hat = decode_head1c_v21_count(
                    pred["count_logits"],
                    t_count=t_cnt,
                    count_card_bias=b_shift,
                    utility=count_decode_utility,
                )
                sels.append(select_topk_indices(pred["scores"], k=k_hat))
            sel_per_seed.append(sels)
        grid_report[str(tp_f)] = _weighted_60_40_val_metrics(val_items, sel_per_seed)

    ref_key = "0.0" if "0.0" in grid_report else str(ordered_taus[0])
    em_mh_tau0 = float(grid_report[ref_key]["em_mh"])

    feasible: List[Tuple[Tuple[float, float, float], float]] = []
    fallback: List[Tuple[Tuple[float, float, float, float], float]] = []
    mh_drop_pp_by_tau: Dict[str, float] = {}

    for tp_f in ordered_taus:
        m = grid_report[str(tp_f)]
        obj_key = (round(m["weighted_unified_em"], 12), round(m["weighted_unified_f1"], 12), -tp_f)
        drop_pp = 100.0 * (em_mh_tau0 - float(m["em_mh"]))
        mh_drop_pp_by_tau[str(tp_f)] = round(drop_pp, 6)
        if drop_pp <= float(max_mh_em_drop_pp) + 1e-9:
            feasible.append((obj_key, tp_f))
        fallback.append(((-round(drop_pp, 12), obj_key[0], obj_key[1], obj_key[2]), tp_f))

    if feasible:
        best_tau = max(feasible, key=lambda pair: pair[0])[1]
        constraint_ok = True
    else:
        best_tau = max(fallback, key=lambda pair: pair[0])[1]
        constraint_ok = False

    return {
        "locked_tau_prior_1c": best_tau,
        "count_decode_utility": str(count_decode_utility),
        "ref_tau0_val_em_mh": em_mh_tau0,
        "mh_em_drop_pp_by_tau": mh_drop_pp_by_tau,
        "max_mh_em_drop_pp": float(max_mh_em_drop_pp),
        "constraint_satisfied": bool(constraint_ok),
        "val_grid_report": grid_report,
    }


# ---------------------------------------------------------------------------
# 7. Head 1A [1, 4] Threshold & Head 2 OOF Kish Clopper-Pearson Calibration
# ---------------------------------------------------------------------------


def fit_head1a_tau_f1_1_4_on_val(
    val_items: Sequence[Mapping[str, Any]],
    val_preds: Sequence[Mapping[str, Any]],
    tau_grid: Sequence[float] = V21_TAU_GRID,
) -> Dict[str, Any]:
    """Select `[1, 4]` probability threshold `tau_f1_1_4` maximizing 60/40 Unified Minimal-Set EM."""
    best_tau = 0.5
    best_key = (-1.0, -1.0)
    best_metrics: Dict[str, float] = {}
    for tau in tau_grid:
        t_val = float(tau)
        sels = [
            select_dynamic_indices(
                pred["scores"],
                probs=pred.get("probs"),
                tau_sel=t_val,
                min_k=1,
                max_k=4,
            )
            for pred in val_preds
        ]
        m = _weighted_60_40_val_metrics(val_items, [sels])
        key = (round(m["weighted_unified_em"], 12), round(m["weighted_unified_f1"], 12))
        if key > best_key:
            best_key = key
            best_tau = t_val
            best_metrics = m
    return {"tau_f1_1_4": float(best_tau), "val_metrics": best_metrics}


def select_tau_stop_with_recall_constraint(
    probs: Sequence[float],
    sufficient_labels: Sequence[int],
    min_suff0_recall: float = 0.90,
) -> Dict[str, Any]:
    """Select `tau_stop` maximizing balanced accuracy subject to `>= min_suff0_recall` on `suff=0` pools."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(sufficient_labels, dtype=np.int64)
    m1 = y == 1
    m0 = y == 0
    if not np.any(m1) or not np.any(m0):
        raise ValueError("Need both suff=1 and suff=0 items to select tau_stop")

    uniq = np.unique(p)
    eps_up = np.nextafter(uniq, np.inf)
    cand_taus = np.unique(np.concatenate([[0.0, 1.0 + 1e-9], uniq, eps_up]))

    best_feasible: Optional[Tuple[float, float, float, float]] = None
    best_fallback: Optional[Tuple[float, float, float, float]] = None

    for tau in cand_taus:
        t_val = float(tau)
        stop = p >= t_val
        tpr_1 = float(np.mean(stop[m1]))
        tnr_0 = float(np.mean(~stop[m0]))
        bal_acc = 0.5 * (tpr_1 + tnr_0)
        cand_tuple = (bal_acc, tnr_0, tpr_1, t_val)
        if tnr_0 >= float(min_suff0_recall) - 1e-12:
            if best_feasible is None or (cand_tuple[0], cand_tuple[1]) > (best_feasible[0], best_feasible[1]):
                best_feasible = cand_tuple
        if best_fallback is None or (tnr_0, bal_acc) > (best_fallback[1], best_fallback[0]):
            best_fallback = cand_tuple

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "tau_stop": float(chosen[3]),
        "val_balanced_acc": float(chosen[0]),
        "val_suff0_escalation_recall": float(chosen[1]),
        "val_suff1_stop_rate": float(chosen[2]),
        "constraint_satisfied": bool(best_feasible is not None),
        "min_suff0_recall_target": float(min_suff0_recall),
    }


def select_tau_stop_kish_clopper_pearson(
    probs: Sequence[float],
    sufficient_labels: Sequence[int],
    weights: Sequence[float],
    min_lcb: float = 0.90,
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Select `tau_stop` maximizing weighted balanced accuracy subject to Kish-`N_eff` Clopper-Pearson LCB."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(sufficient_labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    m1 = y == 1
    m0 = y == 0
    if not np.any(m1) or not np.any(m0):
        raise ValueError("Need both suff=1 and suff=0 items to select Kish Clopper-Pearson tau_stop")

    w1 = w[m1]
    w0 = w[m0]
    w1_sum = float(np.sum(w1))
    w0_sum = float(np.sum(w0))
    if w1_sum <= 0.0 or w0_sum <= 0.0:
        raise ValueError("Positive weights required on both suff=1 and suff=0 strata")
    n0_eff = float((w0_sum ** 2) / float(np.sum(w0 ** 2)))

    uniq = np.unique(p)
    eps_up = np.nextafter(uniq, np.inf)
    cand_taus = np.unique(np.concatenate([[0.0, 1.0 + 1e-9], uniq, eps_up]))

    best_feasible: Optional[Tuple[float, float, float, float, float, float]] = None
    best_fallback: Optional[Tuple[float, float, float, float, float, float]] = None

    p1 = p[m1]
    p0 = p[m0]
    for tau in cand_taus:
        t_val = float(tau)
        tpr_1_w = float(np.sum(w1[p1 >= t_val]) / w1_sum)
        r0_w = float(np.sum(w0[p0 < t_val]) / w0_sum)
        bal_w = 0.5 * (tpr_1_w + r0_w)
        k0_eff = n0_eff * r0_w
        lcb = clopper_pearson_lcb(k0_eff, n0_eff, alpha=alpha)
        rec = (bal_w, lcb, r0_w, tpr_1_w, k0_eff, t_val)
        if lcb >= float(min_lcb) - 1e-12:
            if best_feasible is None or (rec[0], rec[1], -rec[5]) > (best_feasible[0], best_feasible[1], -best_feasible[5]):
                best_feasible = rec
        if best_fallback is None or (rec[1], rec[0], -rec[5]) > (best_fallback[1], best_fallback[0], -best_fallback[5]):
            best_fallback = rec

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return {
        "tau_stop": float(chosen[5]),
        "oof_weighted_balanced_acc": float(chosen[0]),
        "clopper_pearson_90_lcb": float(chosen[1]),
        "oof_weighted_suff0_recall": float(chosen[2]),
        "oof_weighted_suff1_stop_rate": float(chosen[3]),
        "kish_n0_eff": float(n0_eff),
        "k0_eff": float(chosen[4]),
        "constraint_satisfied": bool(best_feasible is not None),
        "min_lcb_target": float(min_lcb),
        "alpha": float(alpha),
    }


def _fit_weighted_platt_float64(
    suff_logits: np.ndarray,
    suff_labels: np.ndarray,
    weights: np.ndarray,
    grad_tol: float = 1e-4,
    label: str = "v21_head2_weighted_platt",
) -> Tuple[float, float, float, float, float]:
    w_norm = weights / max(float(np.sum(weights)), 1e-12)
    lg_t = torch.from_numpy(np.asarray(suff_logits, dtype=np.float64))
    y_t = torch.from_numpy(np.asarray(suff_labels, dtype=np.float64))
    w_t = torch.from_numpy(np.asarray(w_norm, dtype=np.float64))

    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b_post = torch.zeros((), dtype=torch.float64, requires_grad=True)

    def _loss_fn() -> torch.Tensor:
        temp = torch.exp(log_t)
        bce = F.binary_cross_entropy_with_logits(lg_t / temp + b_post, y_t, reduction="none")
        return (w_t * bce).sum()

    final_loss, grad_inf = _run_lbfgs_float64(
        [log_t, b_post],
        _loss_fn,
        grad_tol=grad_tol,
        max_iter=200,
        label=label,
    )
    temp_val = float(torch.exp(log_t).detach().item())
    b_post_val = float(b_post.detach().item())
    suff_bias = float(temp_val * b_post_val)
    return temp_val, suff_bias, b_post_val, final_loss, grad_inf


def _is_msmarco_dataset(ds: Any) -> bool:
    return str(ds or "").lower().startswith("msmarco")


def fit_v21_head2_oof_kish_platt(
    suff_logits: Sequence[float],
    sufficient_labels: Sequence[int],
    hop_counts: Sequence[int],
    item_ids: Optional[Sequence[str]] = None,
    datasets: Optional[Sequence[str]] = None,
    exclude_msmarco_suff0: bool = True,
    n_folds: int = 5,
    min_lcb: float = 0.90,
    alpha: float = 0.10,
    grad_tol: float = 1e-4,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """60/40 stratum-weighted 5-fold OOF Platt scaling + Kish-`N_eff` Clopper-Pearson `tau_stop`."""
    lg_raw = np.asarray(suff_logits, dtype=np.float64)
    y_raw = np.asarray(sufficient_labels, dtype=np.int64)
    h_raw = list(hop_counts)
    n_raw = int(lg_raw.shape[0])
    if n_raw == 0 or y_raw.shape[0] != n_raw or len(h_raw) != n_raw:
        raise ValueError("suff_logits, sufficient_labels, and hop_counts length mismatch or empty")
    if datasets is not None and len(datasets) != n_raw:
        raise ValueError(f"datasets length ({len(datasets)}) != suff_logits length ({n_raw})")
    if item_ids is not None and len(item_ids) != n_raw:
        raise ValueError(f"item_ids length ({len(item_ids)}) != suff_logits length ({n_raw})")

    keep_idx: List[int] = []
    n_excluded = 0
    for i in range(n_raw):
        if exclude_msmarco_suff0 and datasets is not None and int(y_raw[i]) == 0 and _is_msmarco_dataset(datasets[i]):
            n_excluded += 1
            continue
        keep_idx.append(i)
    if not keep_idx:
        raise ValueError("No items left after filtering sparse-qrel MS MARCO suff=0")

    lg = lg_raw[keep_idx]
    y = y_raw[keep_idx]
    h_use = [h_raw[i] for i in keep_idx]
    ids_use = [str(item_ids[i]) for i in keep_idx] if item_ids is not None else None
    n = int(lg.shape[0])

    weights = compute_60_40_stratum_weights(h_use, y)
    folds = make_stratified_5fold_ids(h_use, y, item_ids=ids_use, n_folds=n_folds, seed=seed)

    oof_probs = np.zeros((n,), dtype=np.float64)
    fold_grad_infs: List[float] = []
    for f in range(int(n_folds)):
        val_m = folds == f
        tr_m = ~val_m
        t_f, b_f, _, _, g_f = _fit_weighted_platt_float64(
            lg[tr_m], y[tr_m], weights[tr_m], grad_tol=grad_tol, label=f"v21_head2_oof_f{f}"
        )
        fold_grad_infs.append(float(g_f))
        z = np.clip((lg[val_m] + b_f) / max(t_f, 1e-6), -60.0, 60.0)
        oof_probs[val_m] = 1.0 / (1.0 + np.exp(-z))

    t_full, b_full, b_post_full, final_loss, grad_inf = _fit_weighted_platt_float64(
        lg, y, weights, grad_tol=grad_tol, label="v21_head2_full_weighted_platt"
    )
    oof_summary = select_tau_stop_kish_clopper_pearson(
        oof_probs, y, weights, min_lcb=min_lcb, alpha=alpha
    )
    return {
        "suff_temperature": t_full,
        "suff_bias": b_full,
        "suff_bias_post": b_post_full,
        "tau_stop": float(oof_summary["tau_stop"]),
        "grad_inf": float(grad_inf),
        "max_fold_grad_inf": float(max(fold_grad_infs)),
        "fold_grad_infs": fold_grad_infs,
        "final_loss": float(final_loss),
        "kish_n0_eff": float(oof_summary["kish_n0_eff"]),
        "clopper_pearson_90_lcb": float(oof_summary["clopper_pearson_90_lcb"]),
        "n_view": int(n),
        "n_excluded_msmarco_suff0": int(n_excluded),
        "exclude_msmarco_suff0": bool(exclude_msmarco_suff0),
        "oof_summary": oof_summary,
    }


def apply_head2_platt(
    suff_logit: float,
    suff_temperature: float,
    suff_bias: float,
) -> float:
    z = (float(suff_logit) + float(suff_bias)) / max(float(suff_temperature), 1e-6)
    z = max(-60.0, min(60.0, z))
    return float(1.0 / (1.0 + math.exp(-z)))


# ---------------------------------------------------------------------------
# 8. Matched External 3-Param Affine-Sigmoid [1, 4] & Sufficiency Gate
# ---------------------------------------------------------------------------


def apply_external_affine_sigmoid(
    scores: Sequence[float],
    a0: float,
    a1: float,
    b0: float,
) -> List[float]:
    """Compute `p_k^ext = sigmoid(a_0 * S_k + a_1 * (S_k - max_j S_j) + b_0)`."""
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float64)
    s_rel = arr - float(np.max(arr))
    z = np.clip(float(a0) * arr + float(a1) * s_rel + float(b0), -60.0, 60.0)
    return [float(x) for x in (1.0 / (1.0 + np.exp(-z))).tolist()]


def _fit_external_affine_sigmoid_params(
    fit_items: Sequence[Mapping[str, Any]],
    fit_scores_list: Sequence[Sequence[float]],
    l2_reg: float = 1e-4,
    grad_tol: float = 1e-4,
    label: str = "v21_external_affine_sigmoid",
) -> Tuple[float, float, float, float, float]:
    n = len(fit_items)
    if n == 0 or len(fit_scores_list) != n:
        raise ValueError("fit_items and fit_scores_list mismatch or empty")

    weights_np = _cardinality_balanced_weights(fit_items)
    d_max = max((len(sc) for sc in fit_scores_list), default=0)
    if d_max <= 0:
        raise ValueError("All fit_scores_list pools are empty")
    s_mat = np.zeros((n, d_max), dtype=np.float64)
    s_rel_mat = np.zeros((n, d_max), dtype=np.float64)
    y_mat = np.zeros((n, d_max), dtype=np.float64)
    valid_mat = np.zeros((n, d_max), dtype=np.float64)

    for i, (it, sc) in enumerate(zip(fit_items, fit_scores_list)):
        arr = np.asarray(sc, dtype=np.float64)
        k_i = int(arr.shape[0])
        if k_i == 0:
            continue
        s_mat[i, :k_i] = arr
        s_rel_mat[i, :k_i] = arr - float(np.max(arr))
        valid_mat[i, :k_i] = 1.0
        gold = [int(x) for x in it["gold_indices"] if 0 <= int(x) < k_i]
        if bool(it.get("is_onehop")):
            if gold:
                k_star = max(gold, key=lambda idx: (float(arr[idx]), -idx))
                y_mat[i, k_star] = 1.0
        else:
            for g in gold:
                y_mat[i, g] = 1.0

    s_t = torch.from_numpy(s_mat)
    s_rel_t = torch.from_numpy(s_rel_mat)
    y_t = torch.from_numpy(y_mat)
    valid_t = torch.from_numpy(valid_mat)
    denom_t = valid_t.sum(dim=-1).clamp(min=1.0)
    w_t = torch.from_numpy(weights_np)

    a0 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    a1 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)

    def _loss_fn() -> torch.Tensor:
        logits = a0 * s_t + a1 * s_rel_t + b0
        bce_all = F.binary_cross_entropy_with_logits(logits, y_t, reduction="none")
        bce_pool = (bce_all * valid_t).sum(dim=-1) / denom_t
        return (w_t * bce_pool).sum() + float(l2_reg) * (a0 ** 2 + a1 ** 2 + b0 ** 2)

    final_loss, grad_inf = _run_lbfgs_float64(
        [a0, a1, b0],
        _loss_fn,
        grad_tol=grad_tol,
        max_iter=250,
        label=label,
    )
    return (
        float(a0.detach().item()),
        float(a1.detach().item()),
        float(b0.detach().item()),
        float(final_loss),
        float(grad_inf),
    )


def fit_external_oof_kish_tau_stop(
    all_intact_items: Sequence[Mapping[str, Any]],
    all_intact_scores_by_id: Mapping[str, Sequence[float]],
    suff1_item_ids: Sequence[str],
    suff0_items: Sequence[Mapping[str, Any]],
    suff0_scores_by_id: Mapping[str, Sequence[float]],
    exclude_msmarco_suff0: bool = True,
    n_folds: int = 5,
    l2_reg: float = 1e-4,
    min_lcb: float = 0.90,
    alpha: float = 0.10,
    grad_tol: float = 1e-4,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """Matched 60/40 stratum-weighted 5-fold OOF + Kish Clopper-Pearson `tau_stop^ext` on `max_k p_k^ext`."""
    intact_by_id = {str(it["item_id"]): it for it in all_intact_items}
    suff0_by_id = {str(it["item_id"]): it for it in suff0_items}

    view_ids: List[str] = []
    view_hops: List[int] = []
    view_labels: List[int] = []
    for iid in suff1_item_ids:
        sid = str(iid)
        it = intact_by_id[sid]
        h = 1 if bool(it.get("is_onehop")) else max(1, min(4, int(it.get("n_hops", len(it["gold_indices"])))))
        view_ids.append(sid)
        view_hops.append(h)
        view_labels.append(1)
    n_excluded = 0
    for it in suff0_items:
        if exclude_msmarco_suff0 and _is_msmarco_dataset(it.get("dataset", "")):
            n_excluded += 1
            continue
        sid = str(it["item_id"])
        h = 1 if bool(it.get("is_onehop")) else max(1, min(4, int(it.get("n_hops", len(it["gold_indices"])))))
        view_ids.append(sid)
        view_hops.append(h)
        view_labels.append(0)

    n = len(view_ids)
    weights = compute_60_40_stratum_weights(view_hops, view_labels)
    folds = make_stratified_5fold_ids(view_hops, view_labels, item_ids=view_ids, n_folds=n_folds, seed=seed)

    oof_max_p = np.zeros((n,), dtype=np.float64)
    fold_grad_infs: List[float] = []
    for f in range(int(n_folds)):
        tr_ids = [view_ids[i] for i in range(n) if folds[i] != f]
        tr_items = [intact_by_id[sid] for sid in tr_ids]
        tr_scores = [all_intact_scores_by_id[sid] for sid in tr_ids]
        a0_f, a1_f, b0_f, _, g_f = _fit_external_affine_sigmoid_params(
            tr_items, tr_scores, l2_reg=l2_reg, grad_tol=grad_tol, label=f"v21_ext_oof_f{f}"
        )
        fold_grad_infs.append(float(g_f))
        for i in range(n):
            if folds[i] != f:
                continue
            sid = view_ids[i]
            sc = all_intact_scores_by_id[sid] if view_labels[i] == 1 else suff0_scores_by_id[sid]
            probs = apply_external_affine_sigmoid(sc, a0_f, a1_f, b0_f)
            oof_max_p[i] = max(probs) if probs else 0.0

    oof_summary = select_tau_stop_kish_clopper_pearson(
        oof_max_p, view_labels, weights, min_lcb=min_lcb, alpha=alpha
    )
    return {
        "tau_stop_ext": float(oof_summary["tau_stop"]),
        "max_fold_grad_inf": float(max(fold_grad_infs)),
        "fold_grad_infs": fold_grad_infs,
        "kish_n0_eff": float(oof_summary["kish_n0_eff"]),
        "clopper_pearson_90_lcb": float(oof_summary["clopper_pearson_90_lcb"]),
        "oof_summary": oof_summary,
        "n_view": n,
        "n_suff0_seen": len(suff0_by_id),
        "n_excluded_msmarco_suff0": int(n_excluded),
        "exclude_msmarco_suff0": bool(exclude_msmarco_suff0),
    }


def fit_external_affine_sigmoid_and_gates(
    fit_items: Sequence[Mapping[str, Any]],
    fit_scores_list: Sequence[Sequence[float]],
    val_items: Sequence[Mapping[str, Any]],
    val_scores_list: Sequence[Sequence[float]],
    val_suff_scores_list: Sequence[Sequence[float]],
    val_suff_labels: Sequence[int],
    l2_reg: float = 1e-4,
    min_suff0_recall: float = 0.90,
    grad_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Fit matched 3-param affine-sigmoid `(a0, a1, b0)`, `[1, 4]` `tau_ext`, and `tau_stop^ext`."""
    a0_v, a1_v, b0_v, final_loss, grad_inf = _fit_external_affine_sigmoid_params(
        fit_items, fit_scores_list, l2_reg=l2_reg, grad_tol=grad_tol, label="v21_external_affine_sigmoid"
    )

    val_probs_list = [apply_external_affine_sigmoid(sc, a0_v, a1_v, b0_v) for sc in val_scores_list]
    best_tau_ext = 0.5
    best_key = (-1.0, -1.0)
    best_val_m: Dict[str, float] = {}
    for tau in V21_TAU_GRID:
        t_val = float(tau)
        sels = [
            select_dynamic_indices(sc, probs=pr, tau_sel=t_val, min_k=1, max_k=4)
            for sc, pr in zip(val_scores_list, val_probs_list)
        ]
        m = _weighted_60_40_val_metrics(val_items, [sels])
        key = (round(m["weighted_unified_em"], 12), round(m["weighted_unified_f1"], 12))
        if key > best_key:
            best_key = key
            best_tau_ext = t_val
            best_val_m = m

    val_max_p = [
        max(apply_external_affine_sigmoid(sc, a0_v, a1_v, b0_v)) if sc else 0.0
        for sc in val_suff_scores_list
    ]
    suff_res = select_tau_stop_with_recall_constraint(
        val_max_p, val_suff_labels, min_suff0_recall=min_suff0_recall
    )

    return {
        "a0": a0_v,
        "a1": a1_v,
        "b0": b0_v,
        "tau_ext": float(best_tau_ext),
        "tau_stop_ext": float(suff_res["tau_stop"]),
        "grad_inf": grad_inf,
        "final_loss": final_loss,
        "val_selection_metrics": best_val_m,
        "val_suff_summary": suff_res,
    }


# ---------------------------------------------------------------------------
# 9. Per-Checkpoint Calibration Profiles & Stratified Paired Bootstrap CI
# ---------------------------------------------------------------------------


def build_checkpoint_calibration_profiles(
    default_tune_cal: Mapping[str, Any],
    default_closure_cal: Mapping[str, Any],
    head1b_fit: Mapping[str, Any],
    locked_tau_prior: float,
    locked_reader_mode: str,
    head1c_fit: Mapping[str, Any],
    locked_tau_prior_1c: float,
    head1a_tau_f1_1_4: float,
    head2_fit: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build `calibration_profiles.json` containing `'default'`, `'mixed_1hop'`, and `'single_hop'`."""
    t_set_v21 = float(head1b_fit["t_set"])
    b_bal_1b = list(head1b_fit["b_card_bal"])
    b_mixed_1b = apply_t_scaled_log_prior_shift(b_bal_1b, t_set_v21, locked_tau_prior, PI_60_40)

    t_cnt_v21 = float(head1c_fit["t_count"])
    b_bal_1c = list(head1c_fit["b_count_bal"])
    b_mixed_1c = apply_t_scaled_log_prior_shift(b_bal_1c, t_cnt_v21, locked_tau_prior_1c, PI_60_40)

    pi_single_hop = (0.99, 0.005, 0.003, 0.002)
    b_single_1b = apply_t_scaled_log_prior_shift(b_bal_1b, t_set_v21, 1.0, pi_single_hop)
    b_single_1c = apply_t_scaled_log_prior_shift(b_bal_1c, t_cnt_v21, 1.0, pi_single_hop)

    return {
        "schema_version": "scry_v21_calibration_profiles_v1",
        "default": {
            "source": "frozen_v2_musique_dev_tune",
            "set_decode_utility": "bayes_f1",
            "count_decode_utility": "bayes_f1",
            "t_set": float(default_tune_cal["t_set"]),
            "set_temperature": float(default_tune_cal["set_temperature"]),
            "set_card_bias": [float(x) for x in default_closure_cal["set_card_bias"]],
            "t_count": float(default_tune_cal["t_count"]),
            "count_card_bias": [float(x) for x in default_tune_cal["count_card_bias"]],
            "tau_sel": float(default_tune_cal["tau_sel"]),
            "tau_f1_2_4": float(default_closure_cal["tau_f1_ext_clamped_2_4"]),
            "tau_f1_1_4": float(default_closure_cal["tau_f1_ext_clamped_1_4"]),
            "tau_stop": float(default_tune_cal["tau_stop"]),
            "min_dynamic_k": 2,
            "max_dynamic_k": 4,
        },
        "mixed_1hop": {
            "source": "v21_cal_fit_val_80_20",
            "set_decode_utility": "u_1_4",
            "count_decode_utility": "u_1_4",
            "t_set": t_set_v21,
            "set_temperature": t_set_v21,
            "b_card_bal": b_bal_1b,
            "tau_prior": float(locked_tau_prior),
            "set_card_bias": b_mixed_1b,
            "locked_reader_decode_mode": str(locked_reader_mode),
            "head1b_grad_inf": float(head1b_fit["grad_inf"]),
            "t_count": t_cnt_v21,
            "b_count_bal": b_bal_1c,
            "tau_prior_1c": float(locked_tau_prior_1c),
            "count_card_bias": b_mixed_1c,
            "head1c_grad_inf": float(head1c_fit["grad_inf"]),
            "tau_f1_1_4": float(head1a_tau_f1_1_4),
            "suff_temperature": float(head2_fit["suff_temperature"]),
            "suff_bias": float(head2_fit["suff_bias"]),
            "tau_stop": float(head2_fit["tau_stop"]),
            "head2_grad_inf": float(head2_fit["grad_inf"]),
            "head2_kish_n0_eff": head2_fit.get("kish_n0_eff"),
            "head2_clopper_pearson_90_lcb": head2_fit.get("clopper_pearson_90_lcb"),
            "min_dynamic_k": 1,
            "max_dynamic_k": 4,
        },
        "single_hop": {
            "source": "v21_cal_fit_val_single_hop_prior",
            "set_decode_utility": "u_1_4",
            "count_decode_utility": "u_1_4",
            "t_set": t_set_v21,
            "set_temperature": t_set_v21,
            "set_card_bias": b_single_1b,
            "t_count": t_cnt_v21,
            "count_card_bias": b_single_1c,
            "suff_temperature": float(head2_fit["suff_temperature"]),
            "suff_bias": float(head2_fit["suff_bias"]),
            "tau_stop": float(head2_fit["tau_stop"]),
            "min_dynamic_k": 1,
            "max_dynamic_k": 1,
        },
    }


def stratified_equal_weight_paired_ci(
    ref_a: Sequence[Sequence[float]],
    cand_a: Sequence[Sequence[float]],
    ref_b: Sequence[Sequence[float]],
    cand_b: Sequence[Sequence[float]],
    *,
    margin_pp: float = 3.0,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """Stratified paired bootstrap 95% CI for equal-weight 1/2 + 1/2 macro-average across two datasets."""
    ra = np.asarray(ref_a, dtype=np.float64)
    ca = np.asarray(cand_a, dtype=np.float64)
    rb = np.asarray(ref_b, dtype=np.float64)
    cb = np.asarray(cand_b, dtype=np.float64)
    if ra.ndim != 2 or ca.ndim != 2 or rb.ndim != 2 or cb.ndim != 2:
        raise ValueError("Expected 2D [n_seeds, n_items] matrices for stratified paired CI")
    if ra.shape[1] != ca.shape[1] or rb.shape[1] != cb.shape[1]:
        raise ValueError("Stratum item counts must match between reference and candidate")

    ra_bar, ca_bar = ra.mean(axis=0), ca.mean(axis=0)
    rb_bar, cb_bar = rb.mean(axis=0), cb.mean(axis=0)
    da = ca_bar - ra_bar
    db = cb_bar - rb_bar
    na, nb = int(da.shape[0]), int(db.shape[0])
    if na == 0 or nb == 0:
        raise ValueError("Both strata must be non-empty")

    ref_macro = 50.0 * (float(ra_bar.mean()) + float(rb_bar.mean()))
    cand_macro = 50.0 * (float(ca_bar.mean()) + float(cb_bar.mean()))
    diff_pp = cand_macro - ref_macro

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty((int(n_boot),), dtype=np.float64)
    chunk = 1000
    for start in range(0, int(n_boot), chunk):
        m = min(chunk, int(n_boot) - start)
        ia = rng.integers(0, na, size=(m, na))
        ib = rng.integers(0, nb, size=(m, nb))
        boot_diffs[start : start + m] = 50.0 * (da[ia].mean(axis=1) + db[ib].mean(axis=1))

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    se_pp = float(np.std(boot_diffs, ddof=1)) if int(n_boot) > 1 else 0.0
    return {
        "n_stratum_a": na,
        "n_stratum_b": nb,
        "n_seeds_ref": int(ra.shape[0]),
        "n_seeds_cand": int(ca.shape[0]),
        "reference_macro_pct": round(ref_macro, 3),
        "candidate_macro_pct": round(cand_macro, 3),
        "stratum_a_ref_pct": round(100.0 * float(ra_bar.mean()), 3),
        "stratum_a_cand_pct": round(100.0 * float(ca_bar.mean()), 3),
        "stratum_b_ref_pct": round(100.0 * float(rb_bar.mean()), 3),
        "stratum_b_cand_pct": round(100.0 * float(cb_bar.mean()), 3),
        "diff_pp": round(diff_pp, 3),
        "se_pp": round(se_pp, 4),
        "boot_95_ci_pp": [round(float(lo), 3), round(float(hi), 3)],
        "margin_pp": float(margin_pp),
        "noninferior_at_margin": bool(float(lo) > -float(margin_pp)),
        "superior_95": bool(float(lo) > 0.0),
    }
