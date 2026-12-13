#!/usr/bin/env python3
"""Scry-v2-4B Layer-Localization, Top-Block Truncation Probe, & Component Latency Breakdown.

Operates on musique_dev_tune (N=1,208 at d=20; stratified N=200 d=50 tune panel:
100 2h + 100 3-4h; warmup=10, N=50 tune latency panels at d=20, 50, 100).
Enforces assert_pool_v2_locks everywhere (0 sealed hits, 0 eval/2Wiki access).

Writes:
  - results/v2_closure/v2_4b_layer_probe.json
  - results/v2_closure/v2_4b_layer_probe_report.md
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn

from scry.config import (
    get_calibration_dir,
    get_ckpt_dir,
    is_within_power_band,
    resolve_physical_cuda_index,
)
from scry.data.pools import (
    load_2wiki_varcard_dev_pools,
    load_musique_dev_eval_pools,
    load_musique_dev_long_pools,
    load_musique_dev_tune_pools,
)
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.eval.metrics import select_dynamic_indices, select_topk_indices, summarize_latency_ms
from scry.config import write_json as _write_json
from scry.eval.v2_eval import (
    decode_head1b_modes,
    fit_tau_f1_on_tune_records,
    paired_item_mean_ci,
)
from scry.models.heads import ScryHeads, compute_multi_positive_set_loss, pool_candidates_top_m
from scry.models.scry_model import ScryModel
from scry.models.tokens import collate_packed_pools


QRRANKER_4B_REF_MS = {"d20": 57.28, "d50": 166.38, "d100": 411.25}


def _passage_f1(sel: Sequence[int], gold: Sequence[int]) -> float:
    s, g = set(int(x) for x in sel), set(int(x) for x in gold)
    if not s and not g:
        return 1.0
    if not s or not g:
        return 0.0
    tp = len(s & g)
    return (2.0 * tp / (len(s) + len(g))) if tp > 0 else 0.0


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact rank-based ROC-AUC (handles ties cleanly; no sklearn dependency required)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_s, kind="mergesort")
    sorted_s = y_s[order]
    sorted_y = y_t[order]
    n = len(sorted_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _query_gpu_status() -> List[Dict[str, Any]]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,power.limit,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        out: List[Dict[str, Any]] = []
        for ln in r.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 5:
                out.append(
                    {
                        "index": int(parts[0]),
                        "uuid": str(parts[1]),
                        "power_limit_w": float(parts[2]),
                        "memory_used_mib": float(parts[3]),
                        "util_pct": float(parts[4]),
                    }
                )
        return out
    except Exception:
        return []


def _query_gpu_compute_apps() -> List[Dict[str, Any]]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        apps: List[Dict[str, Any]] = []
        for ln in r.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                try:
                    used_mib = float(parts[2])
                except ValueError:
                    used_mib = 0.0
                apps.append(
                    {
                        "gpu_uuid": str(parts[0]),
                        "pid": int(parts[1]),
                        "used_memory_mib": used_mib,
                    }
                )
        return apps
    except Exception:
        return []


def _check_target_gpu_600w_and_idle(
    device: str,
    require_600w_idle: bool = True,
    *,
    self_cuda_initialized: Optional[bool] = None,
) -> Tuple[List[Dict[str, Any]], Optional[int], Optional[Dict[str, Any]]]:
    """Validate 600 +/- 5 W power cap and idle state on `device` without false-triggering on our own CUDA context."""
    gpus = _query_gpu_status()
    phys_idx = resolve_physical_cuda_index(device)
    target_gpu = next((g for g in gpus if phys_idx is not None and int(g["index"]) == phys_idx), None)
    if require_600w_idle and target_gpu is not None:
        if not is_within_power_band(target_gpu["power_limit_w"]):
            raise RuntimeError(
                f"Refusing solo latency probe on {device} (physical GPU {phys_idx}) at "
                f"power_limit={target_gpu['power_limit_w']:.2f} W (expected 600 +/- 5 W). "
                f"Restore 600 W or pass --allow-non-600w."
            )
        target_uuid = str(target_gpu.get("uuid") or "")
        my_pid = os.getpid()
        foreign_apps = [
            app
            for app in _query_gpu_compute_apps()
            if (not target_uuid or app["gpu_uuid"] == target_uuid) and int(app["pid"]) != my_pid
        ]
        if foreign_apps:
            raise RuntimeError(
                f"Refusing solo latency probe while foreign GPU compute processes are active on GPU {phys_idx} "
                f"({device}): {foreign_apps}. Wait for idle or pass --allow-non-600w."
            )
        cuda_active = torch.cuda.is_initialized() if self_cuda_initialized is None else bool(self_cuda_initialized)
        if not cuda_active and (target_gpu["util_pct"] > 5.0 or target_gpu["memory_used_mib"] > 500.0):
            raise RuntimeError(
                f"Refusing solo latency probe while target GPU {phys_idx} ({device}) is not idle: {target_gpu}. "
                f"Wait for idle or pass --allow-non-600w."
            )
    return gpus, phys_idx, target_gpu


def _stratified_tune_d50_panel(seed: int = 42, n_2h: int = 100, n_34h: int = 100) -> List[Dict[str, Any]]:
    full = load_musique_dev_long_pools(target_k=50, split="tune", seed=seed)
    assert_pool_v2_locks(full, context="layer_probe_tune_d50")
    h2 = [x for x in full if int(x["n_hops"]) == 2][:n_2h]
    h34 = [x for x in full if int(x["n_hops"]) >= 3][:n_34h]
    panel = h2 + h34
    assert_pool_v2_locks(panel, context="layer_probe_tune_d50_panel200")
    return panel


def _load_4b_tune_cal(cal_path: Path) -> Tuple[float, List[float]]:
    if cal_path.is_file():
        d = json.loads(cal_path.read_text(encoding="utf-8"))
        t_set = float(d.get("t_set", d.get("set_temperature", 1.0)))
        cb = [float(x) for x in d.get("set_card_bias", [0.0, 0.0, 0.0, 0.0])]
        return t_set, cb
    return 1.0, [0.0, 0.0, 0.0, 0.0]


def _compute_head_w_mass_by_layer(model: ScryModel) -> Dict[str, Any]:
    w = model.heads.w.detach().float().cpu().numpy()
    full_indices = list(model.collector.full_layer_indices)
    h_per_l = int(model.collector.num_attention_heads)
    assert len(w) == len(full_indices) * h_per_l, f"w len {len(w)} != {len(full_indices)}*{h_per_l}"
    l1_total = float(np.sum(np.abs(w)))
    l2_total = float(np.sum(w ** 2))
    rows: List[Dict[str, Any]] = []
    for slot, l_idx in enumerate(full_indices):
        sl = w[slot * h_per_l : (slot + 1) * h_per_l]
        l1 = float(np.sum(np.abs(sl)))
        l2 = float(np.sum(sl ** 2))
        rows.append(
            {
                "slot": slot,
                "layer_idx": int(l_idx),
                "l1_mass": round(l1, 6),
                "l1_share_pct": round(100.0 * l1 / max(l1_total, 1e-12), 3),
                "l2_share_pct": round(100.0 * l2 / max(l2_total, 1e-12), 3),
                "mean_w": round(float(np.mean(sl)), 6),
                "pos_sum": round(float(np.sum(sl[sl > 0])), 6),
                "neg_sum": round(float(np.sum(sl[sl < 0])), 6),
                "max_abs_w": round(float(np.max(np.abs(sl))), 6),
            }
        )
    return {
        "total_heads": int(len(w)),
        "num_full_layers": int(len(full_indices)),
        "num_heads_per_layer": h_per_l,
        "full_layer_indices": full_indices,
        "total_l1": round(l1_total, 6),
        "per_layer": rows,
    }


@torch.inference_mode()
def _head1b_knockout_logits_for_batch(
    model: ScryModel,
    last_hidden: torch.Tensor,
    h_suff: torch.Tensor,
    s_t: torch.Tensor,
    cand_scores: torch.Tensor,
    cand_valid_mask: torch.Tensor,
    token_to_cand: torch.Tensor,
    qk_last2: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Compute Head-1B raw subset logits under (full, l27_only, l31_only, zero_g) in both post-norm & pre-norm modes."""
    sh = model.set_head
    assert sh is not None
    pi, slot_valid, sorted_scores = sh.select_top_candidates(cand_scores, cand_valid_mask)
    u, tok_in_slot = sh.pool_candidate_vectors(last_hidden, s_t, token_to_cand, pi, slot_valid)
    g = sh.compute_link_features(
        qk_last2,
        s_t,
        tok_in_slot,
        num_key_value_groups=model.collector.num_key_value_groups,
        scaling=model.collector.scaling,
    )
    pair_slot_valid = slot_valid.unsqueeze(-1) & slot_valid.unsqueeze(-2)
    g = torch.where(pair_slot_valid.unsqueeze(-1), g, torch.zeros_like(g))

    tokens = torch.cat([sh.q_proj(h_suff.float()).unsqueeze(1), sh.u_proj(u)], dim=1)
    pad_mask = torch.cat([slot_valid.new_zeros((slot_valid.shape[0], 1)), ~slot_valid], dim=1)
    enc = sh.set_norm(sh.set_encoder(tokens, src_key_padding_mask=pad_mask))
    q_t = enc[:, 0, :]
    u_t = enc[:, 1:, :]

    bsz, m, d = u_t.shape
    q_exp = q_t.unsqueeze(1).expand(bsz, m, d)
    unary = sh.alpha_un * sorted_scores + sh.psi_un(torch.cat([u_t, q_exp, u_t * q_exp], dim=-1)).squeeze(-1)
    unary = torch.where(slot_valid, unary, torch.zeros_like(unary))

    tb = sh.tables
    memb = tb.memb.to(u_t.dtype)
    n_sub = memb.shape[0]
    sum_u = torch.einsum("sm,bmd->bsd", memb, u_t)
    member_mask = memb.bool().view(1, n_sub, m, 1)
    u_rep = u_t.unsqueeze(1).expand(bsz, n_sub, m, d)
    max_u = u_rep.masked_fill(~member_mask, float("-inf")).amax(dim=2)
    max_u = torch.where(torch.isfinite(max_u), max_u, torch.zeros_like(max_u))
    card_e = sh.card_emb(tb.card).unsqueeze(0).expand(bsz, n_sub, -1)
    q_sub = q_t.unsqueeze(1).expand(bsz, n_sub, d)
    set_pot = sh.psi_set(torch.cat([q_sub, card_e, sum_u, max_u], dim=-1)).squeeze(-1)

    base_no_pair = unary @ memb.t() + set_pot
    subset_valid = ((memb.view(1, n_sub, m) <= slot_valid.view(bsz, 1, m).to(memb.dtype))).all(dim=-1)
    neg_fill = torch.full_like(base_no_pair.float(), -1.0e4)

    ui = u_t.unsqueeze(2).expand(bsz, m, m, d)
    uj = u_t.unsqueeze(1).expand(bsz, m, m, d)
    u_cat = torch.cat([ui, uj, ui * uj], dim=-1)
    half = g.shape[-1] // 2

    def _eval_with_gn(g_n: torch.Tensor) -> torch.Tensor:
        g_t = g_n.transpose(1, 2)
        phi_dir = sh.phi(torch.cat([u_cat, g_n, g_t], dim=-1)).squeeze(-1)
        pair_sym = 0.5 * (phi_dir + phi_dir.transpose(1, 2))
        pair_vals = pair_sym[:, tb.pair_i, tb.pair_j]
        raw_lg = base_no_pair + pair_vals @ tb.pair_memb.to(pair_vals.dtype).t()
        return torch.where(subset_valid, raw_lg.float(), neg_fill)

    g_n_full = sh.link_norm(g)
    g_n_l27 = g_n_full.clone()
    g_n_l27[..., half:] = 0.0
    g_n_l31 = g_n_full.clone()
    g_n_l31[..., :half] = 0.0
    g_n_zero = torch.zeros_like(g_n_full)

    post_norm_out = {
        "full": _eval_with_gn(g_n_full),
        "l27_only": _eval_with_gn(g_n_l27),
        "l31_only": _eval_with_gn(g_n_l31),
        "zero_g": _eval_with_gn(g_n_zero),
    }

    g_pre_l27 = g.clone()
    g_pre_l27[..., half:] = 0.0
    g_pre_l31 = g.clone()
    g_pre_l31[..., :half] = 0.0
    g_pre_zero = torch.zeros_like(g)
    pre_norm_out = {
        "full": post_norm_out["full"],
        "l27_only": _eval_with_gn(sh.link_norm(g_pre_l27)),
        "l31_only": _eval_with_gn(sh.link_norm(g_pre_l31)),
        "zero_g": _eval_with_gn(sh.link_norm(g_pre_zero)),
    }
    return pi, post_norm_out, pre_norm_out


def _agg_knockout_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    def _sub(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0}
        out: Dict[str, Any] = {"n": len(rows)}
        for variant in ("full", "l27_only", "l31_only", "zero_g"):
            v_out: Dict[str, Any] = {}
            for metric_k in (
                "k_gold_chain",
                "bayes_f1_exact",
                "bayes_f1_f1",
                "bayes_f2_chain",
                "bayes_f2_exact",
                "map_exact",
                "map_f1",
            ):
                v_out[metric_k + "_pct"] = round(
                    100.0 * float(np.mean([r[variant][metric_k] for r in rows])), 3
                )
            v_out["bayes_f1_mean_k"] = round(float(np.mean([r[variant]["bayes_f1_k"] for r in rows])), 3)
            v_out["bayes_f2_mean_k"] = round(float(np.mean([r[variant]["bayes_f2_k"] for r in rows])), 3)
            v_out["map_mean_k"] = round(float(np.mean([r[variant]["map_k"] for r in rows])), 3)
            out[variant] = v_out
        return out

    return {
        "all": _sub(records),
        "2_hop": _sub([r for r in records if r["n_hops"] == 2]),
        "3_hop": _sub([r for r in records if r["n_hops"] == 3]),
        "4_hop": _sub([r for r in records if r["n_hops"] >= 4]),
    }


def _fit_and_eval_5fold_layer_probe(
    layer_cand_scores: np.ndarray,
    gold_masks: np.ndarray,
    valid_masks: np.ndarray,
    n_hops_arr: np.ndarray,
    cutoffs: Sequence[int] = (5, 6, 7, 8),
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """5-fold CV on musique_dev_tune fitting 1 linear weight per included FullAttn layer via exact ListNet+Margin."""
    n = layer_cand_scores.shape[0]
    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(n, dtype=np.int64)
    for h_val in sorted(set(int(x) for x in n_hops_arr)):
        idxs = np.where(n_hops_arr == h_val)[0]
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            fold_ids[idx] = pos % n_folds

    with torch.inference_mode(False):
        X_t = torch.tensor(layer_cand_scores.astype(np.float32), dtype=torch.float32)
        g_t = torch.tensor(gold_masks.astype(np.float32), dtype=torch.float32)
        v_t = torch.tensor(valid_masks.astype(bool), dtype=torch.bool)
    k_golds = gold_masks.sum(axis=1).astype(np.int64)

    results: Dict[str, Any] = {}
    for k_layers in cutoffs:
        oof_hits = np.zeros(n, dtype=np.float64)
        fold_weights: List[List[float]] = []
        for f in range(n_folds):
            tr_mask = fold_ids != f
            va_mask = fold_ids == f
            X_tr = X_t[tr_mask, :, :k_layers]
            g_tr = g_t[tr_mask]
            v_tr = v_t[tr_mask]
            X_va = X_t[va_mask, :, :k_layers]

            with torch.inference_mode(False), torch.enable_grad():
                w = torch.full((k_layers,), 1.0 / float(k_layers), dtype=torch.float32, requires_grad=True)
                opt = torch.optim.LBFGS([w], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

                def _closure(
                    _opt: torch.optim.Optimizer = opt,
                    _X_tr: torch.Tensor = X_tr,
                    _w: torch.Tensor = w,
                    _g_tr: torch.Tensor = g_tr,
                    _v_tr: torch.Tensor = v_tr,
                ) -> torch.Tensor:
                    _opt.zero_grad()
                    sc = torch.einsum("nkl,l->nk", _X_tr, _w)
                    loss, _, _ = compute_multi_positive_set_loss(sc, _g_tr, _v_tr, margin=1.0, margin_weight=0.5)
                    loss = loss + 1e-4 * (_w ** 2).sum()
                    loss.backward()
                    return loss

                opt.step(_closure)
                w_fit = w.detach().clone()
            fold_weights.append([round(float(x), 5) for x in w_fit.tolist()])

            sc_va = torch.einsum("nkl,l->nk", X_va, w_fit).numpy()
            va_indices = np.where(va_mask)[0]
            for local_i, glob_i in enumerate(va_indices):
                k_g = max(1, int(k_golds[glob_i]))
                valid_len = int(valid_masks[glob_i].sum())
                sel = select_topk_indices(sc_va[local_i, :valid_len].tolist(), k=k_g)
                gold_set = set(np.where(gold_masks[glob_i, :valid_len] > 0.5)[0].tolist())
                oof_hits[glob_i] = 1.0 if gold_set.issubset(set(sel)) else 0.0

        def _pct(mask: np.ndarray, _oof_hits: np.ndarray = oof_hits) -> Optional[float]:
            if int(mask.sum()) == 0:
                return None
            return round(100.0 * float(_oof_hits[mask].mean()), 3)

        tag = f"{k_layers * 4}L_{k_layers}FullAttn"
        results[tag] = {
            "n_layers": int(k_layers * 4),
            "n_full_layers": int(k_layers),
            "included_full_layers": [4 * i + 3 for i in range(k_layers)],
            "all_k_gold_pct": _pct(np.ones(n, dtype=bool)),
            "2_hop_k_gold_pct": _pct(n_hops_arr == 2),
            "3_hop_k_gold_pct": _pct(n_hops_arr == 3),
            "4_hop_k_gold_pct": _pct(n_hops_arr >= 4),
            "mean_fold_weights": [round(float(x), 5) for x in np.mean(fold_weights, axis=0).tolist()],
        }
    return results


@torch.no_grad()
def run_accuracy_probes(
    ckpt_4b: Path,
    cal_4b_path: Path,
    device: str,
    max_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute raw Q*K^T cross-candidate gold-bridge edge AUROC and ScryHeads.w L1 layer shares on musique_dev_tune."""
    print(f"[Layer Probe] Loading 4B checkpoint from {ckpt_4b} on {device}...", flush=True)
    model = ScryModel.from_pretrained(ckpt_4b, device=device, dtype=torch.bfloat16)
    model.eval()
    t_set, card_bias = _load_4b_tune_cal(cal_4b_path)
    print(f"[Layer Probe] Using tune calibration T_set={t_set}, card_bias={card_bias}", flush=True)

    w_mass = _compute_head_w_mass_by_layer(model)
    full_indices = list(model.collector.full_layer_indices)
    n_full = len(full_indices)
    h_per_l = int(model.collector.num_attention_heads)
    w_full = model.heads.w.detach().float()
    b_val = model.heads.b.detach().float()

    prev_qk_slots = model.collector.capture_qk_slots
    model.collector.capture_qk_slots = tuple(range(n_full))

    tune_d20 = load_musique_dev_tune_pools(seed=42, target_k=20)
    if max_items is not None:
        tune_d20 = tune_d20[:max_items]
    assert_pool_v2_locks(tune_d20, context="layer_probe_tune_d20")

    n20 = len(tune_d20)
    max_k20 = max(len(it["candidates"]) for it in tune_d20)
    layer_sum_cands = np.full((n20, max_k20, n_full), -1e4, dtype=np.float32)
    gold_masks_20 = np.zeros((n20, max_k20), dtype=np.float32)
    valid_masks_20 = np.zeros((n20, max_k20), dtype=bool)
    n_hops_20 = np.array([int(it["n_hops"]) for it in tune_d20], dtype=np.int64)

    cutoffs = (5, 6, 7, 8)
    zerofit_hits: Dict[int, List[int]] = {c: [0] * n20 for c in cutoffs}

    edge_y_by_stratum: Dict[str, List[np.ndarray]] = {"all": [], "2_hop": [], "3_hop": [], "4_hop": []}
    edge_s_max_by_l: Dict[str, List[List[np.ndarray]]] = {
        st: [[] for _ in range(n_full)] for st in ("all", "2_hop", "3_hop", "4_hop")
    }
    edge_s_mean_by_l: Dict[str, List[List[np.ndarray]]] = {
        st: [[] for _ in range(n_full)] for st in ("all", "2_hop", "3_hop", "4_hop")
    }
    per_item_auc_max: Dict[str, List[List[float]]] = {
        st: [[] for _ in range(n_full)] for st in ("all", "2_hop", "3_hop", "4_hop")
    }
    per_item_auc_mean: Dict[str, List[List[float]]] = {
        st: [[] for _ in range(n_full)] for st in ("all", "2_hop", "3_hop", "4_hop")
    }

    ko_d20_post: List[Dict[str, Any]] = []
    ko_d20_pre: List[Dict[str, Any]] = []

    dev = model.device
    bs_d20 = 8
    t0 = time.time()
    packed_all = [
        model.packer.pack_inference(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])
        for it in tune_d20
    ]
    order = sorted(range(n20), key=lambda i: (len(packed_all[i].input_ids), i))
    ko_d20_post_slots: List[Optional[Dict[str, Any]]] = [None] * n20
    ko_d20_pre_slots: List[Optional[Dict[str, Any]]] = [None] * n20

    for st in range(0, n20, bs_d20):
        chunk_idx = order[st : st + bs_d20]
        batch = collate_packed_pools([packed_all[i] for i in chunk_idx], pad_token_id=model.pad_token_id)
        input_ids = batch["input_ids"].to(dev)
        attention_mask = batch["attention_mask"].to(dev)
        cand_token_mask = batch["cand_token_mask"].to(dev)
        tail_positions = batch["tail_positions"].to(dev)
        cand_valid_mask = batch["cand_valid_mask"].to(dev)
        token_to_cand = batch["token_to_cand"].to(dev)
        query_starts = batch["query_starts"].to(dev)

        r, h_suff, _, last_hidden, qk_all = model._run_backbone_core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tail_positions=tail_positions,
            cand_token_mask=cand_token_mask,
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            return_v2_extras=True,
        )
        head_out = model.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=batch["cand_spans"],
            cand_valid_mask=cand_valid_mask,
        )

        pi, post_lg, pre_lg = _head1b_knockout_logits_for_batch(
            model=model,
            last_hidden=last_hidden,
            h_suff=h_suff,
            s_t=head_out.s_t,
            cand_scores=head_out.cand_scores,
            cand_valid_mask=cand_valid_mask,
            token_to_cand=token_to_cand,
            qk_last2=qk_all[-2:],
        )
        pi_cpu = pi.detach().cpu().tolist()
        post_cpu = {k: v.detach().cpu().numpy() for k, v in post_lg.items()}
        pre_cpu = {k: v.detach().cpu().numpy() for k, v in pre_lg.items()}

        log_r = torch.log(r.float().clamp(min=1e-6))
        for l_slot in range(n_full):
            s_l_sum = log_r[:, l_slot * h_per_l : (l_slot + 1) * h_per_l, :].sum(dim=1)
            c_l = pool_candidates_top_m(
                s_l_sum, batch["cand_spans"], top_m=model.heads.top_m, tau=model.heads.pool_tau
            ).detach().cpu().numpy()
            for rb, orig_i in enumerate(chunk_idx):
                k_i = len(tune_d20[orig_i]["candidates"])
                layer_sum_cands[orig_i, :k_i, l_slot] = c_l[rb, :k_i]

        for c_cut in cutoffs:
            w_mask = w_full.clone()
            if c_cut < n_full:
                w_mask[c_cut * h_per_l :] = 0.0
            s_cut = torch.einsum("m,bml->bl", w_mask, log_r) + b_val
            c_cut_sc = pool_candidates_top_m(
                s_cut, batch["cand_spans"], top_m=model.heads.top_m, tau=model.heads.pool_tau
            ).detach().cpu().numpy()
            for rb, orig_i in enumerate(chunk_idx):
                it = tune_d20[orig_i]
                k_i = len(it["candidates"])
                gold = set(int(x) for x in it["gold_indices"])
                sel = select_topk_indices(c_cut_sc[rb, :k_i].tolist(), k=max(1, len(gold)))
                zerofit_hits[c_cut][orig_i] = int(gold.issubset(set(sel)))

        s_t_cpu_b = head_out.s_t.detach().float()
        n_tok_link = 8
        ngrp = int(model.collector.num_key_value_groups)
        scale = float(model.collector.scaling)
        for rb, orig_i in enumerate(chunk_idx):
            it = tune_d20[orig_i]
            k_i = len(it["candidates"])
            gold = [int(x) for x in it["gold_indices"]]
            g_set = set(gold)
            k_gold = max(1, len(gold))
            gold_masks_20[orig_i, gold] = 1.0
            valid_masks_20[orig_i, :k_i] = True

            for target_slots, lg_dict in ((ko_d20_post_slots, post_cpu), (ko_d20_pre_slots, pre_cpu)):
                rec_ko: Dict[str, Any] = {"item_id": str(it["item_id"]), "n_hops": int(it["n_hops"])}
                top8_row = [int(x) for x in pi_cpu[rb][: min(8, k_i)]]
                for vname in ("full", "l27_only", "l31_only", "zero_g"):
                    dec = decode_head1b_modes(
                        top8_row, lg_dict[vname][rb], temperature=t_set, k_gold=k_gold, card_bias=card_bias
                    )
                    rec_ko[vname] = {
                        "k_gold_chain": int(g_set.issubset(set(dec["fixed_k_gold"]))),
                        "bayes_f1_exact": int(set(dec["bayes_f1"]) == g_set),
                        "bayes_f1_f1": _passage_f1(dec["bayes_f1"], gold),
                        "bayes_f1_k": len(set(dec["bayes_f1"])),
                        "bayes_f2_chain": int(g_set.issubset(set(dec["bayes_f2"]))),
                        "bayes_f2_exact": int(set(dec["bayes_f2"]) == g_set),
                        "bayes_f2_k": len(set(dec["bayes_f2"])),
                        "map_exact": int(set(dec["map"]) == g_set),
                        "map_f1": _passage_f1(dec["map"], gold),
                        "map_k": len(set(dec["map"])),
                    }
                target_slots[orig_i] = rec_ko

            gho = [int(x) for x in (it.get("gold_hop_order") or gold)]
            adj_gold_edges = set()
            for hi in range(len(gho) - 1):
                a, b = gho[hi], gho[hi + 1]
                if a != b:
                    adj_gold_edges.add((min(a, b), max(a, b)))
            if not adj_gold_edges:
                continue

            spans_b = batch["cand_spans"][rb]
            pos_list = torch.zeros((k_i, n_tok_link), dtype=torch.long, device=dev)
            val_list = torch.zeros((k_i, n_tok_link), dtype=torch.bool, device=dev)
            for ci in range(k_i):
                s_c, e_c = spans_b[ci]
                if e_c > s_c:
                    seg = s_t_cpu_b[rb, s_c:e_c]
                    ke = min(n_tok_link, e_c - s_c)
                    _, t_rel = torch.topk(seg, k=ke)
                    pos_list[ci, :ke] = s_c + t_rel
                    val_list[ci, :ke] = True
            flat_pos = pos_list.reshape(-1)
            flat_val = val_list.reshape(-1)
            pv6 = (flat_val.unsqueeze(-1) & flat_val.unsqueeze(-2)).view(k_i, n_tok_link, k_i, n_tok_link)
            tri_i, tri_j = np.triu_indices(k_i, k=1)
            y_edges = np.array(
                [1 if (int(a), int(b)) in adj_gold_edges else 0 for a, b in zip(tri_i, tri_j)],
                dtype=np.int64,
            )
            st_key = "2_hop" if int(it["n_hops"]) == 2 else ("3_hop" if int(it["n_hops"]) == 3 else "4_hop")
            edge_y_by_stratum["all"].append(y_edges)
            edge_y_by_stratum[st_key].append(y_edges)

            for l_slot in range(n_full):
                q_l, k_l = qk_all[l_slot]
                q_sel = q_l[rb, :, flat_pos, :].float()
                k_sel = k_l[rb, :, flat_pos, :].float()
                if ngrp > 1:
                    k_sel = k_sel.repeat_interleave(ngrp, dim=0)
                lg_m = torch.matmul(q_sel, k_sel.transpose(-1, -2)) * scale
                lg6 = lg_m.view(h_per_l, k_i, n_tok_link, k_i, n_tok_link)
                lg_tok_max = lg6.masked_fill(~pv6.unsqueeze(0), float("-inf")).amax(dim=(2, 4))
                lg_tok_max = torch.where(torch.isfinite(lg_tok_max), lg_tok_max, torch.zeros_like(lg_tok_max))
                sym_max_h = (0.5 * (lg_tok_max + lg_tok_max.transpose(1, 2))).amax(dim=0).cpu().numpy()
                sym_mean_h = (0.5 * (lg_tok_max + lg_tok_max.transpose(1, 2))).mean(dim=0).cpu().numpy()
                sc_max_e = sym_max_h[tri_i, tri_j]
                sc_mean_e = sym_mean_h[tri_i, tri_j]
                edge_s_max_by_l["all"][l_slot].append(sc_max_e)
                edge_s_max_by_l[st_key][l_slot].append(sc_max_e)
                edge_s_mean_by_l["all"][l_slot].append(sc_mean_e)
                edge_s_mean_by_l[st_key][l_slot].append(sc_mean_e)
                auc_i_max = _roc_auc_binary(y_edges, sc_max_e)
                auc_i_mean = _roc_auc_binary(y_edges, sc_mean_e)
                if auc_i_max is not None:
                    per_item_auc_max["all"][l_slot].append(auc_i_max)
                    per_item_auc_max[st_key][l_slot].append(auc_i_max)
                if auc_i_mean is not None:
                    per_item_auc_mean["all"][l_slot].append(auc_i_mean)
                    per_item_auc_mean[st_key][l_slot].append(auc_i_mean)

        if (st // bs_d20) % 25 == 0:
            print(f"  [Layer Probe d=20] {min(n20, st + bs_d20)}/{n20} ({time.time() - t0:.1f}s)", flush=True)

    ko_d20_post = [x for x in ko_d20_post_slots if x is not None]
    ko_d20_pre = [x for x in ko_d20_pre_slots if x is not None]

    qk_edge_auroc: Dict[str, Any] = {}
    for st_key in ("all", "2_hop", "3_hop", "4_hop"):
        y_cat = np.concatenate(edge_y_by_stratum[st_key]) if edge_y_by_stratum[st_key] else np.zeros(0, dtype=np.int64)
        rows_st: List[Dict[str, Any]] = []
        for l_slot, l_idx in enumerate(full_indices):
            s_max_cat = np.concatenate(edge_s_max_by_l[st_key][l_slot]) if edge_s_max_by_l[st_key][l_slot] else np.zeros(0)
            s_mean_cat = np.concatenate(edge_s_mean_by_l[st_key][l_slot]) if edge_s_mean_by_l[st_key][l_slot] else np.zeros(0)
            auc_pool_max = _roc_auc_binary(y_cat, s_max_cat) if len(y_cat) > 0 else None
            auc_pool_mean = _roc_auc_binary(y_cat, s_mean_cat) if len(y_cat) > 0 else None
            item_max = per_item_auc_max[st_key][l_slot]
            item_mean = per_item_auc_mean[st_key][l_slot]
            rows_st.append(
                {
                    "slot": l_slot,
                    "layer_idx": int(l_idx),
                    "pooled_auroc_max_head": round(auc_pool_max, 5) if auc_pool_max is not None else None,
                    "pooled_auroc_mean_head": round(auc_pool_mean, 5) if auc_pool_mean is not None else None,
                    "mean_item_auroc_max_head": round(float(np.mean(item_max)), 5) if item_max else None,
                    "mean_item_auroc_mean_head": round(float(np.mean(item_mean)), 5) if item_mean else None,
                    "n_items": len(item_max),
                }
            )
        qk_edge_auroc[st_key] = rows_st

    lin_probe_cv = _fit_and_eval_5fold_layer_probe(
        layer_cand_scores=layer_sum_cands,
        gold_masks=gold_masks_20,
        valid_masks=valid_masks_20,
        n_hops_arr=n_hops_20,
        cutoffs=cutoffs,
        n_folds=5,
        seed=42,
    )
    zerofit_masked_w: Dict[str, Any] = {}
    for c_cut in cutoffs:
        hits_arr = np.asarray(zerofit_hits[c_cut], dtype=np.float64)
        tag = f"{c_cut * 4}L_{c_cut}FullAttn"
        zerofit_masked_w[tag] = {
            "n_layers": int(c_cut * 4),
            "n_full_layers": int(c_cut),
            "included_full_layers": [4 * i + 3 for i in range(c_cut)],
            "all_k_gold_pct": round(100.0 * float(hits_arr.mean()), 3),
            "2_hop_k_gold_pct": round(100.0 * float(hits_arr[n_hops_20 == 2].mean()), 3) if np.any(n_hops_20 == 2) else None,
            "3_hop_k_gold_pct": round(100.0 * float(hits_arr[n_hops_20 == 3].mean()), 3) if np.any(n_hops_20 == 3) else None,
            "4_hop_k_gold_pct": round(100.0 * float(hits_arr[n_hops_20 >= 4].mean()), 3) if np.any(n_hops_20 >= 4) else None,
        }

    model.collector.capture_qk_slots = prev_qk_slots
    tune_d50_200 = _stratified_tune_d50_panel(seed=42, n_2h=100, n_34h=100)
    if max_items is not None:
        tune_d50_200 = tune_d50_200[:max_items]
    n50 = len(tune_d50_200)
    packed_50 = [
        model.packer.pack_inference(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])
        for it in tune_d50_200
    ]
    order50 = sorted(range(n50), key=lambda i: (len(packed_50[i].input_ids), i))
    ko_d50_post_slots: List[Optional[Dict[str, Any]]] = [None] * n50
    ko_d50_pre_slots: List[Optional[Dict[str, Any]]] = [None] * n50
    prev_flex = bool(model.config.cand_bi_use_flex)
    model.config.cand_bi_use_flex = True
    bs_d50 = 4
    t50 = time.time()
    try:
        for st in range(0, n50, bs_d50):
            chunk_idx = order50[st : st + bs_d50]
            batch = collate_packed_pools([packed_50[i] for i in chunk_idx], pad_token_id=model.pad_token_id)
            input_ids = batch["input_ids"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            cand_token_mask = batch["cand_token_mask"].to(dev)
            tail_positions = batch["tail_positions"].to(dev)
            cand_valid_mask = batch["cand_valid_mask"].to(dev)
            token_to_cand = batch["token_to_cand"].to(dev)
            query_starts = batch["query_starts"].to(dev)

            r, h_suff, _, last_hidden, qk_last2 = model._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                return_v2_extras=True,
            )
            head_out = model.heads(
                r=r,
                h_suff=h_suff,
                cand_token_mask=cand_token_mask,
                cand_spans=batch["cand_spans"],
                cand_valid_mask=cand_valid_mask,
            )
            pi, post_lg, pre_lg = _head1b_knockout_logits_for_batch(
                model=model,
                last_hidden=last_hidden,
                h_suff=h_suff,
                s_t=head_out.s_t,
                cand_scores=head_out.cand_scores,
                cand_valid_mask=cand_valid_mask,
                token_to_cand=token_to_cand,
                qk_last2=qk_last2,
            )
            pi_cpu = pi.detach().cpu().tolist()
            post_cpu = {k: v.detach().cpu().numpy() for k, v in post_lg.items()}
            pre_cpu = {k: v.detach().cpu().numpy() for k, v in pre_lg.items()}
            for rb, orig_i in enumerate(chunk_idx):
                it = tune_d50_200[orig_i]
                k_i = len(it["candidates"])
                gold = [int(x) for x in it["gold_indices"]]
                g_set = set(gold)
                k_gold = max(1, len(gold))
                top8_row = [int(x) for x in pi_cpu[rb][: min(8, k_i)]]
                for target_slots, lg_dict in ((ko_d50_post_slots, post_cpu), (ko_d50_pre_slots, pre_cpu)):
                    rec_ko = {"item_id": str(it["item_id"]), "n_hops": int(it["n_hops"])}
                    for vname in ("full", "l27_only", "l31_only", "zero_g"):
                        dec = decode_head1b_modes(
                            top8_row, lg_dict[vname][rb], temperature=t_set, k_gold=k_gold, card_bias=card_bias
                        )
                        rec_ko[vname] = {
                            "k_gold_chain": int(g_set.issubset(set(dec["fixed_k_gold"]))),
                            "bayes_f1_exact": int(set(dec["bayes_f1"]) == g_set),
                            "bayes_f1_f1": _passage_f1(dec["bayes_f1"], gold),
                            "bayes_f1_k": len(set(dec["bayes_f1"])),
                            "bayes_f2_chain": int(g_set.issubset(set(dec["bayes_f2"]))),
                            "bayes_f2_exact": int(set(dec["bayes_f2"]) == g_set),
                            "bayes_f2_k": len(set(dec["bayes_f2"])),
                            "map_exact": int(set(dec["map"]) == g_set),
                            "map_f1": _passage_f1(dec["map"], gold),
                            "map_k": len(set(dec["map"])),
                        }
                    target_slots[orig_i] = rec_ko
    finally:
        model.config.cand_bi_use_flex = prev_flex

    print(f"  [Layer Probe d=50 N={n50}] done ({time.time() - t50:.1f}s)", flush=True)
    ko_d50_post = [x for x in ko_d50_post_slots if x is not None]
    ko_d50_pre = [x for x in ko_d50_pre_slots if x is not None]

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "calibration_used": {"t_set": t_set, "set_card_bias": card_bias},
        "head1b_knockout": {
            "d20_tune_n1208_post_norm": _agg_knockout_records(ko_d20_post),
            "d20_tune_n1208_pre_norm": _agg_knockout_records(ko_d20_pre),
            "d50_tune_panel200_post_norm": _agg_knockout_records(ko_d50_post),
            "d50_tune_panel200_pre_norm": _agg_knockout_records(ko_d50_pre),
        },
        "scry_heads_w_mass_by_layer": w_mass,
        "raw_qk_gold_bridge_edge_auroc": qk_edge_auroc,
        "cumulative_hop_curve_5fold_cv_linear_probe": lin_probe_cv,
        "cumulative_hop_curve_zerofit_masked_w": zerofit_masked_w,
    }


@torch.inference_mode()
def _measure_component_breakdown_for_model(
    model: ScryModel,
    tune_pools_by_depth: Dict[int, List[Dict[str, Any]]],
    warmup: int = 10,
    n_bench: int = 50,
) -> Dict[str, Any]:
    """Synchronized bs=1 component latency breakdown (GDN, FullAttn, A_tail + ScryHeads + Head 1B) on cuda:0."""
    import scry.models.tail_attention as ta_mod

    dev = model.device
    full_set = set(model.collector.full_layer_indices)
    out_by_depth: Dict[str, Any] = {}

    for depth in (20, 50, 100):
        use_flex = depth >= 50
        items = tune_pools_by_depth[depth]
        warm_items = items[:warmup]
        bench_items = items[warmup : warmup + n_bench]
        if len(bench_items) < n_bench:
            bench_items = items[:n_bench]

        prev_flex = bool(model.config.cand_bi_use_flex)
        model.config.cand_bi_use_flex = use_flex
        try:
            for it in warm_items:
                model.predict_pool(
                    str(it["question"]),
                    [str(c["formatted"]) for c in it["candidates"]],
                    use_compiled=False,
                    decode_spans=False,
                )

            e2e_ms_list: List[float] = []
            for it in bench_items:
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                model.predict_pool(
                    str(it["question"]),
                    [str(c["formatted"]) for c in it["candidates"]],
                    use_compiled=False,
                    decode_spans=False,
                )
                torch.cuda.synchronize(dev)
                e2e_ms_list.append(1000.0 * (time.perf_counter() - t0))

            layer_events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
            atail_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

            handles = []
            for l_idx, layer in enumerate(model.backbone.layers):
                kind = "fullattn" if l_idx in full_set else "gdn"

                def _make_pre(k_str: str, _events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = layer_events):
                    def _pre(mod, inp):
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        _events.append((k_str, ev_s, ev_e))
                    return _pre

                def _make_post(_events: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = layer_events):
                    def _post(mod, inp, out):
                        _events[-1][2].record()
                    return _post

                handles.append(layer.register_forward_pre_hook(_make_pre(kind)))
                handles.append(layer.register_forward_hook(_make_post()))

            orig_atail_fn = ta_mod.compute_tail_attention_from_qk

            def _timed_atail(
                *args,
                _orig_fn: Any = orig_atail_fn,
                _events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = atail_events,
                **kwargs,
            ):
                es = torch.cuda.Event(enable_timing=True)
                ee = torch.cuda.Event(enable_timing=True)
                es.record()
                res = _orig_fn(*args, **kwargs)
                ee.record()
                _events.append((es, ee))
                return res

            ta_mod.compute_tail_attention_from_qk = _timed_atail

            gdn_ms_l, full_incl_ms_l, full_excl_ms_l, atail_ms_l, heads_1b_ms_l, readout_total_ms_l, total_ev_ms_l = (
                [], [], [], [], [], [], []
            )
            try:
                for it in bench_items:
                    cands = [str(c["formatted"]) for c in it["candidates"]]
                    packed = model.packer.pack_inference(str(it["question"]), cands)
                    batch = collate_packed_pools([packed], pad_token_id=model.pad_token_id)
                    input_ids = batch["input_ids"].to(dev)
                    attention_mask = batch["attention_mask"].to(dev)
                    cand_token_mask = batch["cand_token_mask"].to(dev)
                    tail_positions = batch["tail_positions"].to(dev)
                    cand_valid_mask = batch["cand_valid_mask"].to(dev)
                    token_to_cand = batch["token_to_cand"].to(dev)
                    query_starts = batch["query_starts"].to(dev)

                    layer_events.clear()
                    atail_events.clear()
                    ev_tot_s = torch.cuda.Event(enable_timing=True)
                    ev_bb_e = torch.cuda.Event(enable_timing=True)
                    ev_rd_e = torch.cuda.Event(enable_timing=True)

                    torch.cuda.synchronize(dev)
                    ev_tot_s.record()
                    r, h_suff, _, last_hidden, qk_layers = model._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                        return_v2_extras=True,
                    )
                    ev_bb_e.record()
                    head_out = model.heads(
                        r=r,
                        h_suff=h_suff,
                        cand_token_mask=cand_token_mask,
                        cand_spans=batch["cand_spans"],
                        cand_valid_mask=cand_valid_mask,
                    )
                    if model.set_head is not None:
                        _ = model.set_head(
                            h_last=last_hidden,
                            h_suff=h_suff,
                            s_t=head_out.s_t,
                            cand_scores=head_out.cand_scores,
                            cand_valid_mask=cand_valid_mask,
                            token_to_cand=token_to_cand,
                            qk_layers=qk_layers,
                            num_key_value_groups=model.collector.num_key_value_groups,
                            scaling=model.collector.scaling,
                        )
                    ev_rd_e.record()
                    torch.cuda.synchronize(dev)

                    g_ms = sum(es.elapsed_time(ee) for k, es, ee in layer_events if k == "gdn")
                    f_ms = sum(es.elapsed_time(ee) for k, es, ee in layer_events if k == "fullattn")
                    a_ms = sum(es.elapsed_time(ee) for es, ee in atail_events)
                    h_ms = ev_bb_e.elapsed_time(ev_rd_e)
                    tot_ms = ev_tot_s.elapsed_time(ev_rd_e)

                    gdn_ms_l.append(g_ms)
                    full_incl_ms_l.append(f_ms)
                    full_excl_ms_l.append(max(0.0, f_ms - a_ms))
                    atail_ms_l.append(a_ms)
                    heads_1b_ms_l.append(h_ms)
                    readout_total_ms_l.append(a_ms + h_ms)
                    total_ev_ms_l.append(tot_ms)
            finally:
                ta_mod.compute_tail_attention_from_qk = orig_atail_fn
                for h in handles:
                    h.remove()

            med_tot = float(np.median(total_ev_ms_l))
            med_gdn = float(np.median(gdn_ms_l))
            med_full_excl = float(np.median(full_excl_ms_l))
            med_full_incl = float(np.median(full_incl_ms_l))
            med_atail = float(np.median(atail_ms_l))
            med_heads_1b = float(np.median(heads_1b_ms_l))
            med_readout = float(np.median(readout_total_ms_l))
            med_other = max(0.0, med_tot - med_gdn - med_full_excl - med_readout)

            out_by_depth[f"d{depth}"] = {
                "pool_depth": depth,
                "runtime": "flex_leaf" if use_flex else "sdpa",
                "n_items": len(bench_items),
                "uninstrumented_e2e": summarize_latency_ms([round(x, 3) for x in e2e_ms_list]),
                "gpu_total_med_ms": round(med_tot, 3),
                "gdn_layers_med_ms": round(med_gdn, 3),
                "gdn_layers_share_pct": round(100.0 * med_gdn / max(med_tot, 1e-6), 2),
                "fullattn_layers_excl_atail_med_ms": round(med_full_excl, 3),
                "fullattn_layers_excl_atail_share_pct": round(100.0 * med_full_excl / max(med_tot, 1e-6), 2),
                "fullattn_layers_incl_atail_med_ms": round(med_full_incl, 3),
                "atail_med_ms": round(med_atail, 3),
                "heads_1a_1b_med_ms": round(med_heads_1b, 3),
                "readout_total_med_ms": round(med_readout, 3),
                "readout_total_share_pct": round(100.0 * med_readout / max(med_tot, 1e-6), 2),
                "embed_norm_mask_med_ms": round(med_other, 3),
                "embed_norm_mask_share_pct": round(100.0 * med_other / max(med_tot, 1e-6), 2),
            }
            print(
                f"  [Comp | {model.config.model_id} | d={depth}] e2e_med={out_by_depth[f'd{depth}']['uninstrumented_e2e']['med_ms']:.2f}ms "
                f"GDN={med_gdn:.2f}ms ({out_by_depth[f'd{depth}']['gdn_layers_share_pct']:.1f}%) "
                f"FullAttn={med_full_excl:.2f}ms ({out_by_depth[f'd{depth}']['fullattn_layers_excl_atail_share_pct']:.1f}%) "
                f"Readout={med_readout:.2f}ms ({out_by_depth[f'd{depth}']['readout_total_share_pct']:.1f}%)",
                flush=True,
            )
        finally:
            model.config.cand_bi_use_flex = prev_flex
    return out_by_depth


@torch.inference_mode()
def _measure_4b_truncation_latency(
    model: ScryModel,
    tune_pools_by_depth: Dict[int, List[Dict[str, Any]]],
    layer_counts: Sequence[int] = (24, 28, 32),
    warmup: int = 10,
    n_bench: int = 50,
) -> Dict[str, Any]:
    """Measure solo bs=1 latency for truncated 24L, 28L, and full 32L Scry-v2-4B at d=20, 50, 100."""
    dev = model.device
    orig_layers = list(model.backbone.layers)
    orig_full_indices = list(model.collector.full_layer_indices)
    orig_qk_slots = model.collector.capture_qk_slots
    orig_heads = model.heads
    h_per_l = int(model.collector.num_attention_heads)

    results: Dict[str, Any] = {}
    for n_l in layer_counts:
        n_full = sum(1 for idx in orig_full_indices if idx < n_l)
        assert n_full >= 2
        model.backbone.layers = nn.ModuleList(orig_layers[:n_l])
        model.collector.full_layer_indices = [idx for idx in orig_full_indices if idx < n_l]
        model.collector.captured = [None] * n_full
        model.collector.capture_qk_slots = (n_full - 2, n_full - 1)

        if n_l == len(orig_layers):
            model.heads = orig_heads
        else:
            trunc_heads = ScryHeads(
                hidden_size=model.hidden_size,
                num_full_layers=n_full,
                num_heads_per_layer=h_per_l,
                top_m=model.config.top_m,
                pool_tau=model.config.pool_tau,
                suff_hidden_dim=model.config.suff_hidden_dim,
                suff_dropout=model.config.suff_dropout,
            ).to(dev)
            trunc_heads.eval()
            trunc_heads.w.copy_(orig_heads.w[: n_full * h_per_l])
            trunc_heads.b.copy_(orig_heads.b)
            model.heads = trunc_heads

        res_l: Dict[str, Any] = {"n_layers": int(n_l), "n_full_layers": int(n_full), "depths": {}}
        for depth in (20, 50, 100):
            use_flex = depth >= 50
            items = tune_pools_by_depth[depth]
            warm_items = items[:warmup]
            bench_items = items[warmup : warmup + n_bench]
            if len(bench_items) < n_bench:
                bench_items = items[:n_bench]
            prev_flex = bool(model.config.cand_bi_use_flex)
            model.config.cand_bi_use_flex = use_flex
            try:
                for it in warm_items:
                    model.predict_pool(
                        str(it["question"]),
                        [str(c["formatted"]) for c in it["candidates"]],
                        use_compiled=False,
                        decode_spans=False,
                    )
                lats: List[float] = []
                for it in bench_items:
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    model.predict_pool(
                        str(it["question"]),
                        [str(c["formatted"]) for c in it["candidates"]],
                        use_compiled=False,
                        decode_spans=False,
                    )
                    torch.cuda.synchronize(dev)
                    lats.append(round(1000.0 * (time.perf_counter() - t0), 3))
                s = summarize_latency_ms(lats)
                res_l["depths"][f"d{depth}"] = {
                    "runtime": "flex_leaf" if use_flex else "sdpa",
                    **s,
                    "speedup_vs_qrranker_4b": round(QRRANKER_4B_REF_MS[f"d{depth}"] / max(s["med_ms"], 1e-6), 2),
                }
                print(
                    f"  [Trunc {n_l}L | d={depth}] med={s['med_ms']:.2f}ms mean={s['mean_ms']:.2f}ms p90={s['p90_ms']:.2f}ms",
                    flush=True,
                )
            finally:
                model.config.cand_bi_use_flex = prev_flex
        results[f"{n_l}L"] = res_l

    model.backbone.layers = nn.ModuleList(orig_layers)
    model.collector.full_layer_indices = orig_full_indices
    model.collector.captured = [None] * len(orig_full_indices)
    model.collector.capture_qk_slots = orig_qk_slots
    model.heads = orig_heads
    return results


def run_solo_latency_probes(
    ckpt_4b: Path,
    ckpt_08b: Path,
    device: str,
    warmup: int = 10,
    n_bench: int = 50,
    require_600w_idle: bool = True,
) -> Dict[str, Any]:
    gpus, phys_idx, target_gpu = _check_target_gpu_600w_and_idle(
        device=device,
        require_600w_idle=require_600w_idle,
    )

    tune_pools: Dict[int, List[Dict[str, Any]]] = {
        20: load_musique_dev_tune_pools(seed=42, target_k=20)[: warmup + n_bench],
        50: load_musique_dev_long_pools(target_k=50, split="tune", seed=42)[: warmup + n_bench],
        100: load_musique_dev_long_pools(target_k=100, split="tune", seed=42)[: warmup + n_bench],
    }
    for d, items in tune_pools.items():
        assert_pool_v2_locks(items, context=f"layer_probe_latency_tune_d{d}")

    print(f"[Latency Probe] Loading Scry-v2-0.8B from {ckpt_08b}...", flush=True)
    m08 = ScryModel.from_pretrained(ckpt_08b, device=device, dtype=torch.bfloat16)
    m08.eval()
    comp_08 = _measure_component_breakdown_for_model(m08, tune_pools, warmup=warmup, n_bench=n_bench)
    del m08
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Latency Probe] Loading Scry-v2-4B from {ckpt_4b}...", flush=True)
    m4 = ScryModel.from_pretrained(ckpt_4b, device=device, dtype=torch.bfloat16)
    m4.eval()
    comp_4 = _measure_component_breakdown_for_model(m4, tune_pools, warmup=warmup, n_bench=n_bench)
    trunc_4 = _measure_4b_truncation_latency(m4, tune_pools, layer_counts=(24, 28, 32), warmup=warmup, n_bench=n_bench)
    del m4
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "gpu_status_pre_run": gpus,
        "target_gpu_index": phys_idx,
        "verified_600w_solo": bool(target_gpu is not None and is_within_power_band(target_gpu["power_limit_w"])),
        "warmup": warmup,
        "n_bench": n_bench,
        "qrranker_4b_ref_ms": QRRANKER_4B_REF_MS,
        "component_breakdown": {
            "scry_v2_08b": comp_08,
            "scry_v2_4b": comp_4,
        },
        "scry_v2_4b_truncation_latency": trunc_4,
    }


def _fit_layer_weights_and_sigmoid_on_tune(
    layer_cands: np.ndarray,
    gold_masks: np.ndarray,
    valid_masks: np.ndarray,
    tune_items: Sequence[Dict[str, Any]],
    fixed_w: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit 1 weight per included FullAttn layer + Head-1A sigmoid (alpha_0, alpha_1, beta_0) + tau_f1 on tune."""
    assert_pool_v2_locks(tune_items, context="trunc_fit_tune")
    n, max_k, n_l = layer_cands.shape
    with torch.inference_mode(False), torch.enable_grad():
        X_t = torch.tensor(layer_cands.astype(np.float32), dtype=torch.float32)
        g_t = torch.tensor(gold_masks.astype(np.float32), dtype=torch.float32)
        v_t = torch.tensor(valid_masks.astype(bool), dtype=torch.bool)
        if fixed_w is None:
            w = torch.full((n_l,), 1.0 / float(n_l), dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([w], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

            def _closure_w() -> torch.Tensor:
                opt.zero_grad()
                sc = torch.einsum("nkl,l->nk", X_t, w)
                loss, _, _ = compute_multi_positive_set_loss(sc, g_t, v_t, margin=1.0, margin_weight=0.5)
                loss = loss + 1e-4 * (w ** 2).sum()
                loss.backward()
                return loss

            opt.step(_closure_w)
            w_fit = w.detach().clone()
        else:
            w_fit = torch.tensor(np.asarray(fixed_w, dtype=np.float32), dtype=torch.float32)

        sc_t = torch.einsum("nkl,l->nk", X_t, w_fit).detach()
        masked_sc = sc_t.masked_fill(~v_t, float("-inf"))
        max_sc = masked_sc.max(dim=-1, keepdim=True).values
        max_sc = torch.where(torch.isfinite(max_sc), max_sc, torch.zeros_like(max_sc))
        rel_sc = sc_t - max_sc

        a0 = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
        a1 = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
        b0 = torch.tensor(-1.0, dtype=torch.float32, requires_grad=True)
        opt_s = torch.optim.LBFGS([a0, a1, b0], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

        def _closure_s() -> torch.Tensor:
            opt_s.zero_grad()
            lg = a0 * sc_t + a1 * rel_sc + b0
            bce = torch.nn.functional.binary_cross_entropy_with_logits(lg[v_t], g_t[v_t])
            loss = bce + 1e-4 * (a0 ** 2 + a1 ** 2 + b0 ** 2)
            loss.backward()
            return loss

        opt_s.step(_closure_s)
        a0_f, a1_f, b0_f = float(a0.item()), float(a1.item()), float(b0.item())
        probs_t = torch.sigmoid(a0_f * sc_t + a1_f * rel_sc + b0_f).detach().numpy()
        sc_np = sc_t.numpy()

    tune_recs: List[Dict[str, Any]] = []
    for i, it in enumerate(tune_items):
        k_i = len(it["candidates"])
        tune_recs.append(
            {
                "item_id": str(it["item_id"]),
                "scores": sc_np[i, :k_i].tolist(),
                "probs": probs_t[i, :k_i].tolist(),
                "gold_indices": [int(x) for x in it["gold_indices"]],
            }
        )
    tau_f1 = fit_tau_f1_on_tune_records(tune_recs, clamped_2_4=True)
    return {
        "weights": [round(float(x), 6) for x in w_fit.tolist()],
        "alpha_0": round(a0_f, 6),
        "alpha_1": round(a1_f, 6),
        "beta_0": round(b0_f, 6),
        "tau_f1": round(float(tau_f1), 6),
    }


@torch.no_grad()
def _extract_7layer_cand_scores_truncated_28l(
    model: ScryModel,
    items: Sequence[Dict[str, Any]],
    use_flex: bool,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ONE forward pass up to layer 27 (28L, 7 FullAttn layers) to extract [N, max_K, 7] layer-summed A_tail candidate scores."""
    assert_pool_v2_locks(items, context="trunc_28l_extract")
    dev = model.device
    orig_layers = list(model.backbone.layers)
    orig_full_indices = list(model.collector.full_layer_indices)
    orig_qk_slots = model.collector.capture_qk_slots
    prev_flex = bool(model.config.cand_bi_use_flex)

    n_l = 28
    n_full = 7
    h_per_l = int(model.collector.num_attention_heads)
    n_items = len(items)
    max_k = max(len(it["candidates"]) for it in items)
    feat = np.full((n_items, max_k, n_full), -1e4, dtype=np.float32)
    gold_m = np.zeros((n_items, max_k), dtype=np.float32)
    valid_m = np.zeros((n_items, max_k), dtype=bool)

    model.backbone.layers = nn.ModuleList(orig_layers[:n_l])
    model.collector.full_layer_indices = [idx for idx in orig_full_indices if idx < n_l]
    model.collector.captured = [None] * n_full
    model.collector.capture_qk_slots = ()
    model.config.cand_bi_use_flex = bool(use_flex)

    try:
        packed_all = [
            model.packer.pack_inference(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])
            for it in items
        ]
        order = sorted(range(n_items), key=lambda i: (len(packed_all[i].input_ids), i))
        for st in range(0, n_items, batch_size):
            chunk_idx = order[st : st + batch_size]
            batch = collate_packed_pools([packed_all[i] for i in chunk_idx], pad_token_id=model.pad_token_id)
            r, _, _ = model._run_backbone_core(
                input_ids=batch["input_ids"].to(dev),
                attention_mask=batch["attention_mask"].to(dev),
                tail_positions=batch["tail_positions"].to(dev),
                cand_token_mask=batch["cand_token_mask"].to(dev),
                token_to_cand=batch["token_to_cand"].to(dev),
                query_starts=batch["query_starts"].to(dev),
                return_v2_extras=False,
            )
            log_r = torch.log(r.float().clamp(min=1e-6))
            for l_slot in range(n_full):
                s_l = log_r[:, l_slot * h_per_l : (l_slot + 1) * h_per_l, :].sum(dim=1)
                c_l = pool_candidates_top_m(
                    s_l, batch["cand_spans"], top_m=model.heads.top_m, tau=model.heads.pool_tau
                ).detach().cpu().numpy()
                for rb, orig_i in enumerate(chunk_idx):
                    k_i = len(items[orig_i]["candidates"])
                    feat[orig_i, :k_i, l_slot] = c_l[rb, :k_i]
            for orig_i in chunk_idx:
                it = items[orig_i]
                k_i = len(it["candidates"])
                valid_m[orig_i, :k_i] = True
                for g in it["gold_indices"]:
                    if 0 <= int(g) < k_i:
                        gold_m[orig_i, int(g)] = 1.0
    finally:
        model.backbone.layers = nn.ModuleList(orig_layers)
        model.collector.full_layer_indices = orig_full_indices
        model.collector.captured = [None] * len(orig_full_indices)
        model.collector.capture_qk_slots = orig_qk_slots
        model.config.cand_bi_use_flex = prev_flex

    return feat, gold_m, valid_m


def _eval_truncated_on_dataset(
    items: Sequence[Dict[str, Any]],
    feat_k: np.ndarray,
    cal: Dict[str, Any],
    qrranker_map: Optional[Dict[str, Dict[str, Any]]],
    ref_maps: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    w = np.asarray(cal["weights"], dtype=np.float64)
    a0, a1, b0, tau = float(cal["alpha_0"]), float(cal["alpha_1"]), float(cal["beta_0"]), float(cal["tau_f1"])
    sc_mat = np.einsum("nkl,l->nk", feat_k.astype(np.float64), w)

    rows: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        k_i = len(it["candidates"])
        sc = sc_mat[i, :k_i]
        mx = float(np.max(sc)) if k_i > 0 else 0.0
        lg = a0 * sc + a1 * (sc - mx) + b0
        pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
        gold = [int(x) for x in it["gold_indices"]]
        g_set = set(gold)
        sel_kg = select_topk_indices(sc.tolist(), k=max(1, len(gold)))
        sel_tf1 = select_dynamic_indices(sc.tolist(), probs=pr.tolist(), tau_sel=tau, min_k=2, max_k=4)
        rows.append(
            {
                "item_id": str(it["item_id"]),
                "n_hops": int(it["n_hops"]),
                "question_type": str((it.get("meta") or {}).get("question_type", "")),
                "chain_k_gold": int(g_set.issubset(set(sel_kg))),
                "exact_tau_f1": int(set(sel_tf1) == g_set),
                "f1_tau_f1": _passage_f1(sel_tf1, gold),
                "k_tau_f1": len(set(sel_tf1)),
            }
        )

    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "k_gold_chain_pct": round(100.0 * float(np.mean([r["chain_k_gold"] for r in sub])), 3),
            "tau_f1_exact_set_pct": round(100.0 * float(np.mean([r["exact_tau_f1"] for r in sub])), 3),
            "tau_f1_f1_pct": round(100.0 * float(np.mean([r["f1_tau_f1"] for r in sub])), 3),
            "tau_f1_mean_k": round(float(np.mean([r["k_tau_f1"] for r in sub])), 3),
        }

    summary: Dict[str, Any] = {"all": _agg(rows)}
    sub34 = [r for r in rows if r["n_hops"] >= 3]
    if sub34:
        summary["3_4_hop"] = _agg(sub34)
    for qt in ("comparison", "bridge_comparison"):
        sq = [r for r in rows if r["question_type"] == qt]
        if sq:
            summary[qt] = _agg(sq)

    by_id = {r["item_id"]: r for r in rows}
    all_ids = [r["item_id"] for r in rows]
    ids_34 = [r["item_id"] for r in sub34]

    paired_vs_qrranker: Dict[str, Any] = {}
    if qrranker_map and all(iid in qrranker_map for iid in all_ids):
        paired_vs_qrranker["all_k_gold"] = paired_item_mean_ci(
            [[float(qrranker_map[iid]["chain_head1a_k_gold"]) for iid in all_ids]],
            [[float(by_id[iid]["chain_k_gold"]) for iid in all_ids]],
            n_boot=10000,
            seed=20261211,
        )
        if ids_34:
            paired_vs_qrranker["3_4h_k_gold"] = paired_item_mean_ci(
                [[float(qrranker_map[iid]["chain_head1a_k_gold"]) for iid in ids_34]],
                [[float(by_id[iid]["chain_k_gold"]) for iid in ids_34]],
                n_boot=10000,
                seed=20261211,
            )
        paired_vs_qrranker["all_exact_tau_f1"] = paired_item_mean_ci(
            [[float(qrranker_map[iid]["exact_tau_f1_ext_2_4"]) for iid in all_ids]],
            [[float(by_id[iid]["exact_tau_f1"]) for iid in all_ids]],
            n_boot=10000,
            seed=20261211,
        )

    paired_vs_refs: Dict[str, Any] = {}
    for rname, rmap in ref_maps.items():
        if not rmap or not all(iid in rmap for iid in all_ids):
            continue
        kg_f = "chain_head1b_k_gold" if "chain_head1b_k_gold" in rmap[all_ids[0]] else "chain_head1a_k_gold"
        ex_f = "exact_head1b_f1" if "exact_head1b_f1" in rmap[all_ids[0]] else "exact_tau_f1_ext_2_4"
        paired_vs_refs[rname] = {
            "all_k_gold": paired_item_mean_ci(
                [[float(rmap[iid][kg_f]) for iid in all_ids]],
                [[float(by_id[iid]["chain_k_gold"]) for iid in all_ids]],
                n_boot=10000,
                seed=20261211,
            ),
            "all_exact": paired_item_mean_ci(
                [[float(rmap[iid][ex_f]) for iid in all_ids]],
                [[float(by_id[iid]["exact_tau_f1"]) for iid in all_ids]],
                n_boot=10000,
                seed=20261211,
            ),
        }

    return {
        "summary": summary,
        "paired_ci_minus_qrranker_4b": paired_vs_qrranker,
        "paired_ci_minus_refs": paired_vs_refs,
    }


@torch.no_grad()
def run_truncated_heldout_eval(
    ckpt_4b: Path,
    closure_dir: Path,
    device: str,
    max_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Zero-retraining held-out evaluation of truncated Scry-v2-4B-24L & 28L (tune-fitted)."""
    t0 = time.time()
    print(f"[Truncated Held-Out] Loading 4B checkpoint from {ckpt_4b} on {device}...", flush=True)
    model = ScryModel.from_pretrained(ckpt_4b, device=device, dtype=torch.bfloat16)
    model.eval()

    tune_d20 = load_musique_dev_tune_pools(seed=42, target_k=20)
    tune_d50 = load_musique_dev_long_pools(target_k=50, split="tune", seed=42)
    eval_d20 = load_musique_dev_eval_pools(seed=42, target_k=20)
    eval_d50 = load_musique_dev_long_pools(target_k=50, split="eval", seed=42)
    vc_d20 = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
    if max_items is not None:
        tune_d20, tune_d50 = tune_d20[:max_items], tune_d50[:max_items]
        eval_d20, eval_d50, vc_d20 = eval_d20[:max_items], eval_d50[:max_items], vc_d20[:max_items]
    for nm, ds in (
        ("tune_d20", tune_d20),
        ("tune_d50", tune_d50),
        ("eval_d20", eval_d20),
        ("eval_d50", eval_d50),
        ("vc_d20", vc_d20),
    ):
        assert_pool_v2_locks(ds, context=f"trunc_heldout:{nm}")

    print("[Truncated Held-Out] Extracting 7-FullAttn (28L) features across tune & held-out splits...", flush=True)
    f_t20, g_t20, v_t20 = _extract_7layer_cand_scores_truncated_28l(model, tune_d20, use_flex=False, batch_size=16)
    f_t50, g_t50, v_t50 = _extract_7layer_cand_scores_truncated_28l(model, tune_d50, use_flex=True, batch_size=8)
    f_e20, _, _ = _extract_7layer_cand_scores_truncated_28l(model, eval_d20, use_flex=False, batch_size=16)
    f_e50, _, _ = _extract_7layer_cand_scores_truncated_28l(model, eval_d50, use_flex=True, batch_size=8)
    f_vc20, _, _ = _extract_7layer_cand_scores_truncated_28l(model, vc_d20, use_flex=False, batch_size=16)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _load_ref_map(arm_sub: str, fname: str) -> Optional[Dict[str, Dict[str, Any]]]:
        p = closure_dir / arm_sub / fname
        if not p.is_file():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        its = d.get("items") or []
        assert_pool_v2_locks(its, context=str(p))
        return {str(r["item_id"]): r for r in its}

    refs_by_ds = {
        "msq_d20": {
            "qrranker_4b": _load_ref_map("qrranker_4b", "musique_dev_eval_d20.json"),
            "scry_v2_4b_32l": _load_ref_map("scry_v2_4b_seed42", "musique_dev_eval_d20.json"),
            "scry_v2_08b": _load_ref_map("scry_v2_08b_seed42", "musique_dev_eval_d20.json"),
        },
        "msq_d50": {
            "qrranker_4b": _load_ref_map("qrranker_4b", "musique_dev_eval_d50.json"),
            "scry_v2_4b_32l": _load_ref_map("scry_v2_4b_seed42", "musique_dev_eval_d50.json"),
            "scry_v2_08b": _load_ref_map("scry_v2_08b_seed42", "musique_dev_eval_d50.json"),
        },
        "varcard_d20": {
            "qrranker_4b": _load_ref_map("qrranker_4b", "2wiki_varcard_dev_d20.json"),
            "scry_v2_4b_32l": _load_ref_map("scry_v2_4b_seed42", "2wiki_varcard_dev_d20.json"),
            "scry_v2_08b": _load_ref_map("scry_v2_08b_seed42", "2wiki_varcard_dev_d20.json"),
        },
    }

    out_models: Dict[str, Any] = {}
    for tag, n_l, k_full in (("24L", 24, 6), ("28L", 28, 7)):
        cal_d20 = _fit_layer_weights_and_sigmoid_on_tune(f_t20[:, :, :k_full], g_t20, v_t20, tune_d20, fixed_w=None)
        cal_d50 = _fit_layer_weights_and_sigmoid_on_tune(
            f_t50[:, :, :k_full], g_t50, v_t50, tune_d50, fixed_w=cal_d20["weights"]
        )
        res_e20 = _eval_truncated_on_dataset(
            eval_d20,
            f_e20[:, :, :k_full],
            cal_d20,
            refs_by_ds["msq_d20"]["qrranker_4b"],
            {k: v for k, v in refs_by_ds["msq_d20"].items() if v is not None},
        )
        res_e50 = _eval_truncated_on_dataset(
            eval_d50,
            f_e50[:, :, :k_full],
            cal_d50,
            refs_by_ds["msq_d50"]["qrranker_4b"],
            {k: v for k, v in refs_by_ds["msq_d50"].items() if v is not None},
        )
        res_vc = _eval_truncated_on_dataset(
            vc_d20,
            f_vc20[:, :, :k_full],
            cal_d20,
            refs_by_ds["varcard_d20"]["qrranker_4b"],
            {k: v for k, v in refs_by_ds["varcard_d20"].items() if v is not None},
        )
        out_models[tag] = {
            "n_layers": n_l,
            "n_full_layers": k_full,
            "calibration_split": "musique_dev_tune (N=1,208) ONLY",
            "tune_cal_d20": cal_d20,
            "tune_cal_d50": cal_d50,
            "musique_dev_eval_d20": res_e20,
            "musique_dev_eval_d50": res_e50,
            "2wiki_varcard_dev_d20": res_vc,
        }
        print(
            f"  [Trunc Held-Out | {tag}] MSQ d20 kg={res_e20['summary']['all']['k_gold_chain_pct']:.2f}% "
            f"(3-4h={res_e20['summary']['3_4_hop']['k_gold_chain_pct']:.2f}%, ex={res_e20['summary']['all']['tau_f1_exact_set_pct']:.2f}%) | "
            f"MSQ d50 kg={res_e50['summary']['all']['k_gold_chain_pct']:.2f}% (3-4h={res_e50['summary']['3_4_hop']['k_gold_chain_pct']:.2f}%) | "
            f"VarCard kg={res_vc['summary']['all']['k_gold_chain_pct']:.2f}% ex={res_vc['summary']['all']['tau_f1_exact_set_pct']:.2f}%",
            flush=True,
        )

    ref_snaps: Dict[str, Any] = {}
    for arm_k, kg_f, ex_f in (
        ("qrranker_4b", "chain_head1a_k_gold", "exact_tau_f1_ext_2_4"),
        ("scry_v2_4b_32l", "chain_head1b_k_gold", "exact_head1b_f1"),
        ("scry_v2_08b", "chain_head1b_k_gold", "exact_head1b_f1"),
    ):
        snap_a: Dict[str, Any] = {}
        for ds_k in ("msq_d20", "msq_d50", "varcard_d20"):
            rm = refs_by_ds[ds_k].get(arm_k)
            if not rm:
                continue
            rows_r = list(rm.values())
            r34 = [r for r in rows_r if int(r.get("n_hops", 0)) >= 3]
            rc2 = [r for r in rows_r if r.get("question_type") == "comparison"]
            rc4 = [r for r in rows_r if r.get("question_type") == "bridge_comparison"]
            f1_f = ex_f.replace("exact_", "f1_")
            ent = {
                "all_kg_pct": round(100.0 * float(np.mean([float(r[kg_f]) for r in rows_r])), 3),
                "all_exact_pct": round(100.0 * float(np.mean([float(r[ex_f]) for r in rows_r])), 3),
                "all_f1_pct": round(100.0 * float(np.mean([float(r[f1_f]) for r in rows_r])), 3) if f1_f in rows_r[0] else None,
            }
            if r34:
                ent["3_4h_kg_pct"] = round(100.0 * float(np.mean([float(r[kg_f]) for r in r34])), 3)
            if rc2 and rc4:
                ent["comp_exact_pct"] = round(100.0 * float(np.mean([float(r[ex_f]) for r in rc2])), 3)
                ent["bcomp_exact_pct"] = round(100.0 * float(np.mean([float(r[ex_f]) for r in rc4])), 3)
            snap_a[ds_k] = ent
        ref_snaps[arm_k] = snap_a

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "models": out_models,
        "reference_comparators": ref_snaps,
    }


def render_report(payload: Dict[str, Any], out_md: Path) -> None:
    md: List[str] = [
        "# Scry-v2-4B Layer-Localization, Top-Block Truncation Probe, & Component Latency Breakdown",
        "",
        "> **Split Discipline:** Sections 1-3 and all weight/threshold fits run strictly on `musique_dev_tune` (`d=20` `N=1,208`; stratified `d=50` `N=200` tune panel; `warmup=10, N=50` tune latency slices). Section 4 evaluates those frozen tune-fit `24L/28L` probes zero-retraining on held-out `musique_dev_eval` (`d=20, 50`) and zero-shot `2wiki_varcard_dev` (`d=20`). **ZERO** fitting on `musique_dev_eval` or `2Wiki`, and **ZERO** sealed split access (`0` sealed hits).",
        "",
    ]

    acc = payload.get("accuracy_probes") or {}
    if acc:
        md += [
            "## 1. Head 1B `(G_ij, G_ji)` Layer Knock-Out (`L27` vs `L31` vs `Zero-G`)",
            "",
            f"- **Tune Calibration Used:** `T_set = {acc['calibration_used']['t_set']}`, `set_card_bias = {acc['calibration_used']['set_card_bias']}`",
            "",
        ]
        for label, key in (
            ("`musique_dev_tune` (`d=20`, `N=1,208`, Post-`link_norm` Knock-Out)", "d20_tune_n1208_post_norm"),
            ("`musique_dev_tune` (`d=50` Stratified `N=200`, Post-`link_norm` Knock-Out)", "d50_tune_panel200_post_norm"),
        ):
            ko = (acc.get("head1b_knockout") or {}).get(key) or {}
            if not ko:
                continue
            md += [
                f"### {label}",
                "",
                "| Stratum (`N`) | Variant | `k=gold` Chain | `bayes_f1` Exact-Set | `bayes_f1` F1 | `bayes_f2` Chain | `bayes_f2` Exact-Set | `MAP` Exact-Set |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for st_k, st_lbl in (("all", "All"), ("2_hop", "2-Hop"), ("3_hop", "3-Hop"), ("4_hop", "4-Hop")):
                blk = ko.get(st_k) or {}
                n_st = blk.get("n", 0)
                if n_st == 0:
                    continue
                for v_k, v_lbl in (
                    ("full", "Full `(L27, L31)`"),
                    ("l27_only", "`L27`-only (`L31` zeroed)"),
                    ("l31_only", "`L31`-only (`L27` zeroed)"),
                    ("zero_g", "`zero-G` (unary + set only)"),
                ):
                    ve = blk.get(v_k) or {}
                    md.append(
                        f"| {st_lbl} (`{n_st}`) | {v_lbl} | {ve.get('k_gold_chain_pct', 0.0):.2f}% | "
                        f"{ve.get('bayes_f1_exact_pct', 0.0):.2f}% | {ve.get('bayes_f1_f1_pct', 0.0):.2f}% | "
                        f"{ve.get('bayes_f2_chain_pct', 0.0):.2f}% | {ve.get('bayes_f2_exact_pct', 0.0):.2f}% | "
                        f"{ve.get('map_exact_pct', 0.0):.2f}% |"
                    )
            md.append("")

        w_mass = acc.get("scry_heads_w_mass_by_layer") or {}
        qk_auc = acc.get("raw_qk_gold_bridge_edge_auroc") or {}
        md += [
            "## 2. All-8-FullAttn-Layer (`{3, 7, 11, 15, 19, 23, 27, 31}`) Localization & Cumulative Hop Curve",
            "",
            "### 2a. Learned `ScryHeads.w` L1 Mass & Raw Per-Layer `Q·K^T` Gold-Bridge Edge AUROC (`musique_dev_tune` `d=20`)",
            "",
            "| FullAttn Layer | `ScryHeads.w` L1 Share (%) | Mean `w` | Raw `Q·K^T` Edge AUROC All (Max-H / Mean-H) | 2-Hop AUROC (Max-H) | 3-Hop AUROC (Max-H) | 4-Hop AUROC (Max-H) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        per_l = w_mass.get("per_layer") or []
        auc_all = {r["layer_idx"]: r for r in (qk_auc.get("all") or [])}
        auc_2 = {r["layer_idx"]: r for r in (qk_auc.get("2_hop") or [])}
        auc_3 = {r["layer_idx"]: r for r in (qk_auc.get("3_hop") or [])}
        auc_4 = {r["layer_idx"]: r for r in (qk_auc.get("4_hop") or [])}
        for r in per_l:
            li = int(r["layer_idx"])
            a_all = auc_all.get(li) or {}
            a2 = auc_2.get(li) or {}
            a3 = auc_3.get(li) or {}
            a4 = auc_4.get(li) or {}
            md.append(
                f"| `L{li}` | {r['l1_share_pct']:.2f}% | {r['mean_w']:+.4f} | "
                f"{(a_all.get('mean_item_auroc_max_head') or 0.0):.4f} / {(a_all.get('mean_item_auroc_mean_head') or 0.0):.4f} | "
                f"{(a2.get('mean_item_auroc_max_head') or 0.0):.4f} | "
                f"{(a3.get('mean_item_auroc_max_head') or 0.0):.4f} | "
                f"{(a4.get('mean_item_auroc_max_head') or 0.0):.4f} |"
            )

        cv_p = acc.get("cumulative_hop_curve_5fold_cv_linear_probe") or {}
        zf_p = acc.get("cumulative_hop_curve_zerofit_masked_w") or {}
        md += [
            "",
            "### 2b. Cumulative `L3..L_k` Truncation Curve (`musique_dev_tune` `d=20` `k=gold` Chain Recall)",
            "",
            "| Cutoff | Included FullAttn Layers | 5-Fold CV Probe All | 5-Fold CV 2h | 5-Fold CV 3h | 5-Fold CV 4h | Zero-Fit Masked `w` All | Zero-Fit 2h | Zero-Fit 3h | Zero-Fit 4h |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for tag in ("20L_5FullAttn", "24L_6FullAttn", "28L_7FullAttn", "32L_8FullAttn"):
            c_r = cv_p.get(tag) or {}
            z_r = zf_p.get(tag) or {}
            if not c_r and not z_r:
                continue
            lays = ", ".join(f"L{x}" for x in (c_r.get("included_full_layers") or []))
            md.append(
                f"| `{tag}` | `{lays}` | {c_r.get('all_k_gold_pct', 0.0):.2f}% | "
                f"{c_r.get('2_hop_k_gold_pct', 0.0):.2f}% | {c_r.get('3_hop_k_gold_pct', 0.0):.2f}% | "
                f"{c_r.get('4_hop_k_gold_pct', 0.0):.2f}% | {z_r.get('all_k_gold_pct', 0.0):.2f}% | "
                f"{z_r.get('2_hop_k_gold_pct', 0.0):.2f}% | {z_r.get('3_hop_k_gold_pct', 0.0):.2f}% | "
                f"{z_r.get('4_hop_k_gold_pct', 0.0):.2f}% |"
            )
        md.append("")

    lat = payload.get("solo_latency_probes") or {}
    if lat:
        gpus_pre = lat.get("gpu_status_pre_run") or []
        tgt_idx = lat.get("target_gpu_index")
        tgt_gpu = next(
            (g for g in gpus_pre if tgt_idx is not None and int(g.get("index", -1)) == int(tgt_idx)),
            gpus_pre[0] if gpus_pre else None,
        )
        pwr_str = (
            f"{float(tgt_gpu.get('power_limit_w', 0.0)):.2f} W"
            if tgt_gpu and tgt_gpu.get("power_limit_w") is not None
            else ("600.00 W" if lat.get("verified_600w_solo") else "recorded power cap")
        )
        md += [
            f"## 3. Solo `bs=1` Component Breakdown & Truncation Latency (`d = 20, 50, 100`, Measured at `{pwr_str}`)",
            "",
            f"- **Measured GPU Power Cap:** `{pwr_str}` (`verified_600w_solo={lat.get('verified_600w_solo')}`; `warmup={lat.get('warmup')}, N={lat.get('n_bench')}` on `musique_dev_tune`, both GPUs otherwise idle; existing saved `600.00 W` solo latency JSONs untouched)",
            "",
            "### 3a. Component Latency Breakdown (`GDN` vs `FullAttn` vs `A_tail + ScryHeads + Head 1B`)",
            "",
            "| Model | Depth (`Runtime`) | Uninst. E2E Med (ms) | `GDN` Layers (ms / %) | `FullAttn` Excl. `A_tail` (ms / %) | `A_tail + Heads + 1B` Readout (ms / %) | Embed/Norm/Mask (ms / %) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        cb = lat.get("component_breakdown") or {}
        for m_k, m_lbl in (("scry_v2_08b", "Scry-v2-0.8B (24L)"), ("scry_v2_4b", "Scry-v2-4B (32L)")):
            for dk in ("d20", "d50", "d100"):
                e = (cb.get(m_k) or {}).get(dk)
                if not e:
                    continue
                md.append(
                    f"| {m_lbl} | `{dk}` (`{e['runtime']}`) | {e['uninstrumented_e2e']['med_ms']:.2f} | "
                    f"{e['gdn_layers_med_ms']:.2f} ({e['gdn_layers_share_pct']:.1f}%) | "
                    f"{e['fullattn_layers_excl_atail_med_ms']:.2f} ({e['fullattn_layers_excl_atail_share_pct']:.1f}%) | "
                    f"{e['readout_total_med_ms']:.2f} ({e['readout_total_share_pct']:.1f}%) | "
                    f"{e['embed_norm_mask_med_ms']:.2f} ({e['embed_norm_mask_share_pct']:.1f}%) |"
                )

        tr = lat.get("scry_v2_4b_truncation_latency") or {}
        md += [
            "",
            "### 3b. Truncated `24L` / `28L` vs Full `32L` `Scry-v2-4B` Solo `bs=1` Latency vs `QRRanker-4B`",
            "",
            "| Config | `d=20` Med / Mean / P90 (ms) | `d=50` Med / Mean / P90 (ms) | `d=100` Med / Mean / P90 (ms) | Speedup vs `QRRanker-4B` (`d20 / d50 / d100`) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for tk, tlbl in (("24L", "Scry-v2-4B Truncated `24L` (`0..23`)"), ("28L", "Scry-v2-4B Truncated `28L` (`0..27`)"), ("32L", "Scry-v2-4B Full `32L` (`0..31`)")):
            te = tr.get(tk) or {}
            ds = te.get("depths") or {}
            if not ds:
                continue
            d20, d50, d100 = ds.get("d20") or {}, ds.get("d50") or {}, ds.get("d100") or {}
            md.append(
                f"| {tlbl} | {d20.get('med_ms', 0):.2f} / {d20.get('mean_ms', 0):.2f} / {d20.get('p90_ms', 0):.2f} | "
                f"{d50.get('med_ms', 0):.2f} / {d50.get('mean_ms', 0):.2f} / {d50.get('p90_ms', 0):.2f} | "
                f"{d100.get('med_ms', 0):.2f} / {d100.get('mean_ms', 0):.2f} / {d100.get('p90_ms', 0):.2f} | "
                f"{d20.get('speedup_vs_qrranker_4b', 0):.2f}x / {d50.get('speedup_vs_qrranker_4b', 0):.2f}x / {d100.get('speedup_vs_qrranker_4b', 0):.2f}x |"
            )
        md.append(
            f"| *Ref: `QRRanker-4B` (600W Solo)* | {QRRANKER_4B_REF_MS['d20']:.2f} / -- / -- | "
            f"{QRRANKER_4B_REF_MS['d50']:.2f} / -- / -- | {QRRANKER_4B_REF_MS['d100']:.2f} / -- / -- | 1.00x / 1.00x / 1.00x |"
        )
        md.append("")

    th = payload.get("truncated_heldout_eval") or {}
    if th and th.get("models"):
        tr_lat = (lat.get("scry_v2_4b_truncation_latency") or {}) if lat else {}
        refs = th.get("reference_comparators") or {}

        def _ci_str(c: Optional[Dict[str, Any]]) -> str:
            if not c or "diff_pp" not in c:
                return "--"
            lo, hi = c["boot_95_ci_pp"]
            return f"{c['diff_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

        def _lat_str(dmap: Optional[Dict[str, Any]]) -> str:
            if not dmap:
                return "--"
            return f"{(dmap.get('d20') or {}).get('med_ms', 0):.1f} / {(dmap.get('d50') or {}).get('med_ms', 0):.1f} / {(dmap.get('d100') or {}).get('med_ms', 0):.1f}"

        md += [
            "## 4. Held-Out `24L / 28L` vs. `QRRanker-4B` Equal-Latency Pareto Comparison (`0` Retraining, Strict Tune-Only Fit)",
            "",
            "| Model | Solo `d20/d50/d100` Med (ms) | MSQ d20 All / 3-4h `k=gold` | MSQ d20 Exact / F1 | MSQ d50 All / 3-4h `k=gold` | VarCard `k=gold` / Exact (`c=2` / `c=4`) | Delta vs `QRRanker-4B` MSQ d20 `k=gold` (95% CI pp) | Delta vs `QRRanker-4B` MSQ d50 3-4h `k=gold` (95% CI pp) | Delta vs `QRRanker-4B` VarCard Exact (95% CI pp) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for tk, tlbl in (("24L", "Scry-v2-4B-24L (`0..23`, 6 FullAttn)"), ("28L", "Scry-v2-4B-28L (`0..27`, 7 FullAttn)")):
            me = (th.get("models") or {}).get(tk) or {}
            if not me:
                continue
            m20 = (me.get("musique_dev_eval_d20") or {}).get("summary") or {}
            m50 = (me.get("musique_dev_eval_d50") or {}).get("summary") or {}
            mvc = (me.get("2wiki_varcard_dev_d20") or {}).get("summary") or {}
            c20 = (me.get("musique_dev_eval_d20") or {}).get("paired_ci_minus_qrranker_4b") or {}
            c50 = (me.get("musique_dev_eval_d50") or {}).get("paired_ci_minus_qrranker_4b") or {}
            cvc = (me.get("2wiki_varcard_dev_d20") or {}).get("paired_ci_minus_qrranker_4b") or {}
            d_lat = (tr_lat.get(tk) or {}).get("depths")
            md.append(
                f"| {tlbl} | {_lat_str(d_lat)} | "
                f"{(m20.get('all') or {}).get('k_gold_chain_pct', 0):.2f}% / {(m20.get('3_4_hop') or {}).get('k_gold_chain_pct', 0):.2f}% | "
                f"{(m20.get('all') or {}).get('tau_f1_exact_set_pct', 0):.2f}% / {(m20.get('all') or {}).get('tau_f1_f1_pct', 0):.2f}% | "
                f"{(m50.get('all') or {}).get('k_gold_chain_pct', 0):.2f}% / {(m50.get('3_4_hop') or {}).get('k_gold_chain_pct', 0):.2f}% | "
                f"{(mvc.get('all') or {}).get('k_gold_chain_pct', 0):.2f}% / {(mvc.get('all') or {}).get('tau_f1_exact_set_pct', 0):.2f}% "
                f"({(mvc.get('comparison') or {}).get('tau_f1_exact_set_pct', 0):.2f}% / {(mvc.get('bridge_comparison') or {}).get('tau_f1_exact_set_pct', 0):.2f}%) | "
                f"{_ci_str(c20.get('all_k_gold'))} | {_ci_str(c50.get('3_4h_k_gold'))} | {_ci_str(cvc.get('all_exact_tau_f1'))} |"
            )
        for rk, rlbl, lat_s in (
            ("scry_v2_4b_32l", "*Ref: Scry-v2-4B Full `32L` (Head 1B)*", _lat_str((tr_lat.get("32L") or {}).get("depths"))),
            ("scry_v2_08b", "*Ref: Scry-v2-0.8B `24L` (Seed 42, Head 1B)*", "--"),
            ("qrranker_4b", "*Ref: `QRRanker-4B` (`tau_f1_ext_2_4`)*", f"{QRRANKER_4B_REF_MS['d20']:.1f} / {QRRANKER_4B_REF_MS['d50']:.1f} / {QRRANKER_4B_REF_MS['d100']:.1f}"),
        ):
            rs = refs.get(rk) or {}
            r20, r50, rvc = rs.get("msq_d20") or {}, rs.get("msq_d50") or {}, rs.get("varcard_d20") or {}
            if not r20:
                continue
            md.append(
                f"| {rlbl} | {lat_s} | "
                f"{r20.get('all_kg_pct', 0):.2f}% / {r20.get('3_4h_kg_pct', 0):.2f}% | "
                f"{r20.get('all_exact_pct', 0):.2f}% / {(r20.get('all_f1_pct') or 0):.2f}% | "
                f"{r50.get('all_kg_pct', 0):.2f}% / {r50.get('3_4h_kg_pct', 0):.2f}% | "
                f"{rvc.get('all_kg_pct', 0):.2f}% / {rvc.get('all_exact_pct', 0):.2f}% "
                f"({rvc.get('comp_exact_pct', 0):.2f}% / {rvc.get('bcomp_exact_pct', 0):.2f}%) | "
                f"-- | -- | -- |"
            )
        md.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Scry-v2-4B Layer-Localization, Truncation Probe, & Component Latency")
    ap.add_argument(
        "--ckpt-4b",
        type=Path,
        default=None,
        help="Path to Scry2-4B checkpoint (defaults to <SCRY_CKPT_DIR>/scry_v2_4b_seed_42/final).",
    )
    ap.add_argument(
        "--ckpt-08b",
        type=Path,
        default=None,
        help="Path to Scry2-0.8B checkpoint (defaults to <SCRY_CKPT_DIR>/scry_v2_0_8b_seed_42/final).",
    )
    ap.add_argument(
        "--cal-4b",
        type=Path,
        default=None,
        help="Path to Scry2-4B tune_calibration.json (defaults to <closure-dir>/scry_v2_4b_seed42/tune_calibration.json, falling back to artifacts/calibration/).",
    )
    ap.add_argument("--out-json", type=Path, default=Path("results/v2_closure/v2_4b_layer_probe.json"))
    ap.add_argument("--out-md", type=Path, default=Path("results/v2_closure/v2_4b_layer_probe_report.md"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--only-latency", action="store_true")
    ap.add_argument("--eval-truncated-heldout", action="store_true")
    ap.add_argument("--only-truncated-heldout", action="store_true")
    ap.add_argument("--closure-dir", type=Path, default=Path("results/v2_closure"))
    ap.add_argument("--allow-non-600w", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n-bench", type=int, default=50)
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    closure_root = (Path(_REPO_ROOT) / "results" / "v2_closure").resolve()
    if args.max_items is not None:
        for flag, out_p in (("--out-json", args.out_json), ("--out-md", args.out_md)):
            resolved_p = out_p.resolve()
            if resolved_p == closure_root or closure_root in resolved_p.parents:
                raise ValueError(
                    f"Refusing to run with --max-items={args.max_items} writing {flag}={resolved_p} "
                    f"(inside {closure_root}). Pass --out-json and --out-md outside results/v2_closure for --max-items runs."
                )

    if args.ckpt_4b is None:
        args.ckpt_4b = get_ckpt_dir("scry_v2_4b_seed_42/final")
    if args.ckpt_08b is None:
        args.ckpt_08b = get_ckpt_dir("scry_v2_0_8b_seed_42/final")

    cal_4b = args.cal_4b
    if cal_4b is None:
        fresh_cal = args.closure_dir / "scry_v2_4b_seed42" / "tune_calibration.json"
        cal_4b = fresh_cal if fresh_cal.is_file() else (get_calibration_dir() / "scry_v2_4b_seed42" / "tune_calibration.json")

    will_run_latency = (not args.skip_latency) and (not args.only_truncated_heldout)
    if will_run_latency and not args.allow_non_600w:
        # Pre-flight power-cap and clean-GPU check before earlier stages initialize this process's CUDA context.
        _check_target_gpu_600w_and_idle(device=args.device, require_600w_idle=True)

    payload: Dict[str, Any] = {}
    if args.out_json.is_file():
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))

    if not args.only_latency and not args.only_truncated_heldout:
        payload["accuracy_probes"] = run_accuracy_probes(
            ckpt_4b=args.ckpt_4b,
            cal_4b_path=cal_4b,
            device=args.device,
            max_items=args.max_items,
        )

    if args.eval_truncated_heldout or args.only_truncated_heldout:
        payload["truncated_heldout_eval"] = run_truncated_heldout_eval(
            ckpt_4b=args.ckpt_4b,
            closure_dir=args.closure_dir,
            device=args.device,
            max_items=args.max_items,
        )

    if will_run_latency:
        payload["solo_latency_probes"] = run_solo_latency_probes(
            ckpt_4b=args.ckpt_4b,
            ckpt_08b=args.ckpt_08b,
            device=args.device,
            warmup=args.warmup,
            n_bench=args.n_bench,
            require_600w_idle=(not args.allow_non_600w),
        )

    payload["v2_lock_hygiene"] = get_v2_lock_hygiene_summary()
    _write_json(args.out_json, payload)
    render_report(payload, args.out_md)
    print(f"[Layer Probe Complete] -> {args.out_json} & {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
