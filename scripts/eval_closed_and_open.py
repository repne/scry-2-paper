#!/usr/bin/env python3
"""Closed-pool (d=20, d=50) and multi-anchor open-corpus evaluator for Scry 2.

Checks assert_v2_locks / assert_pool_v2_locks across loaded pools and fits all thresholds,
temperatures, and cardinality biases on musique_dev_tune (N=1,208) only:
  - Evaluates closed-pool selection modes (Oracle k=|Y+| 1A & 1B, Head 1A tau_f1,
    LinkSetHead bayes_f1/bayes_f2, calibrated & raw CountHead, and tune-fit tau_f1_ext / top4
    for external rerankers).
  - Runs multi-anchor open-corpus frontier retrieval across Scry, Scry 2, and external 2025-2026
    rerankers over both BM25 and dense BGE-M3 under a K=20 active pool cap.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from scry.models.scry_model import ScryModel

os.environ.setdefault("HF_HUB_OFFLINE", "1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.config import is_within_power_band, resolve_physical_cuda_index, to_portable_path
from scry.data.bm25 import FastSparseBM25, score_pool_bm25
from scry.data.open_corpus import (
    DenseBGEM3Retriever,
    build_or_load_2wiki_dev_bm25_top50,
    build_or_load_2wiki_varcard_dev_bm25_top50,
    build_or_load_musique_bm25_top50,
    get_2wiki_dev_slice,
    get_v2_bge_bank_paths,
    load_2wiki_dev_open_corpus_bank,
    load_2wiki_varcard_dev_open_corpus_bank,
    load_bge_top50_cache,
    load_musique_open_corpus_bank,
)
from scry.data.pools import (
    load_2wiki_dev_500_1500,
    load_2wiki_varcard_dev_pools,
    load_musique_dev_eval_latency_panel,
    load_musique_dev_eval_pools,
    load_musique_dev_long_pools,
    load_musique_dev_tune_pools,
)
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.metrics import (
    select_dynamic_indices,
    select_topk_indices,
    summarize_latency_ms,
)
from scry.eval.qrranker import fit_external_tau_f1_on_tune
from scry.eval.sota_rerankers import EXTERNAL_SOTA_ARMS, build_external_reranker
from scry.config import write_json as _write_json
from scry.eval.v2_eval import (
    SUBSETS_162,
    decode_head1b_modes,
    decode_head1c_count,
    fit_head1b_map_prior_debiasing_on_tune,
    fit_head1b_temperature_and_card_bias_on_tune,
    fit_head1c_count_calibration_on_tune,
    run_frontier_open_corpus,
)

SUBSET_TO_IDX = {s: i for i, s in enumerate(SUBSETS_162)}


def _passage_f1(sel: Sequence[int], gold: Sequence[int]) -> float:
    s, g = set(int(x) for x in sel), set(int(x) for x in gold)
    if not s and not g:
        return 1.0
    if not s or not g:
        return 0.0
    tp = len(s & g)
    return (2.0 * tp / (len(s) + len(g))) if tp > 0 else 0.0


def _slot_preserving_order(
    candidates: Sequence[Dict[str, Any]],
    gold_hop_order: Sequence[int],
    mode: str,
) -> Tuple[List[str], List[int]]:
    cands = list(candidates)
    if mode == "native" or len(gold_hop_order) < 2:
        return [str(c["formatted"]) for c in cands], [int(i) for i in gold_hop_order]
    slots = sorted(int(i) for i in gold_hop_order)
    ordered = [cands[int(i)] for i in gold_hop_order]
    if mode == "oracle_reverse":
        ordered = list(reversed(ordered))
    new_cands = list(cands)
    for slot_i, cand in zip(slots, ordered):
        new_cands[slot_i] = cand
    return [str(c["formatted"]) for c in new_cands], slots


def _query_power_limits() -> List[float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return [float(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
    except Exception:
        return []


def _extract_modes_from_pred(
    pred: Dict[str, Any],
    k_gold: int,
    tau_sel: float,
    t_set: float,
    card_bias_for_decode: Optional[Sequence[float]] = None,
    t_count: float = 1.0,
    count_card_bias: Optional[Sequence[float]] = None,
    model_has_cb_buf: bool = True,
    map_card_bias: Optional[Sequence[float]] = None,
    map_card_bias_delta: Optional[Sequence[float]] = None,
) -> Dict[str, List[int]]:
    """Extract all selection modes from a Scry-v1 or Scry-v2 predict_pool output dict.

    Applies (F(S) + b_card[|S|-1]) / T_set once:
      - When raw_subset_logits_162 is present in pred, decodes raw logits with
        card_bias = card_bias_for_decode if card_bias_for_decode is not None else pred.get("set_card_bias").
      - Only falls back to subset_logits_162 when raw_subset_logits_162 is absent, passing
        card_bias = None if model_has_cb_buf or pred.get("set_card_bias") is not None
        (already shifted inside model/ensemble), else card_bias_for_decode.
    Records both calibrated head1c_count (Bayes-F1 using (t_count, count_card_bias)) and
    uncalibrated head1c_count_raw (argmax(count_logits)), plus head1b_map and head1b_map_debiased.
    """
    scores = [float(x) for x in pred["scores"]]
    probs = [float(x) for x in pred["probs"]] if pred.get("probs") is not None else None
    top_kg_1a = select_topk_indices(scores, k=max(1, k_gold))
    top4_1a = select_topk_indices(scores, k=4)
    dyn_1a = select_dynamic_indices(scores, probs=probs, tau_sel=tau_sel, min_k=2, max_k=4)

    out: Dict[str, List[int]] = {
        "head1a_k_gold": top_kg_1a,
        "head1a_k4": top4_1a,
        "head1a_dyn": dyn_1a,
    }

    has_raw = pred.get("raw_subset_logits_162") is not None
    has_sub = pred.get("subset_logits_162") is not None
    if has_raw or has_sub:
        top8 = list(pred.get("top8_indices") or select_topk_indices(scores, k=min(8, len(scores))))
        if has_raw:
            eff_cb = card_bias_for_decode if card_bias_for_decode is not None else pred.get("set_card_bias")
            dec = decode_head1b_modes(
                top8,
                pred["raw_subset_logits_162"],
                temperature=t_set,
                k_gold=k_gold,
                card_bias=eff_cb,
                map_card_bias=map_card_bias,
                map_card_bias_delta=map_card_bias_delta,
            )
        else:
            already_shifted = bool(model_has_cb_buf or pred.get("set_card_bias") is not None)
            dec = decode_head1b_modes(
                top8,
                pred["subset_logits_162"],
                temperature=t_set,
                k_gold=k_gold,
                card_bias=None if already_shifted else card_bias_for_decode,
                map_card_bias=None if already_shifted else map_card_bias,
                map_card_bias_delta=map_card_bias_delta,
            )
        out["head1b_k_gold"] = dec["fixed_k_gold"]
        out["head1b_f1"] = dec["bayes_f1"]
        out["head1b_f2"] = dec["bayes_f2"]
        out["head1b_map"] = dec["map"]
        out["head1b_map_debiased"] = dec["map_debiased"]
    else:
        out["head1b_k_gold"] = top_kg_1a
        out["head1b_f1"] = dyn_1a
        out["head1b_f2"] = dyn_1a
        out["head1b_map"] = dyn_1a
        out["head1b_map_debiased"] = dyn_1a

    if pred.get("count_logits") is not None:
        c_raw = max(1, min(4, int(np.argmax(pred["count_logits"])) + 1))
        c_cal = decode_head1c_count(
            pred["count_logits"],
            t_count=t_count,
            count_card_bias=count_card_bias,
            bayes_f1=True,
        )
        out["head1c_count"] = select_topk_indices(scores, k=c_cal)
        out["head1c_count_raw"] = select_topk_indices(scores, k=c_raw)
    elif pred.get("count_pred") is not None:
        c_clamped = max(1, min(4, int(pred["count_pred"])))
        out["head1c_count"] = select_topk_indices(scores, k=c_clamped)
        out["head1c_count_raw"] = select_topk_indices(scores, k=c_clamped)
    else:
        out["head1c_count"] = dyn_1a
        out["head1c_count_raw"] = dyn_1a

    return out


def _ensure_head1b_tune_calibration(
    model: ScryModel,
    checkpoint_dir: Path,
    output_dir: Path,
    force_calibrate: bool = False,
    max_items: Optional[int] = None,
) -> Tuple[float, List[float], float, List[float]]:
    """Ensure Head 1B (T_set, set_card_bias) and Head 1C (T_count, count_card_bias) are calibrated
    on musique_dev_tune (N=1,208, zero musique_dev_eval access).

    Returns (t_set, set_card_bias, t_count, count_card_bias).
    Skips writing back to checkpoint_dir/id_calibration.json when max_items is not None.
    """
    set_head = getattr(model, "set_head", None)
    if set_head is None:
        return 1.0, [0.0, 0.0, 0.0, 0.0], 1.0, [0.0, 0.0, 0.0, 0.0]

    cal_p = checkpoint_dir / "id_calibration.json"
    cal_rec: Dict[str, Any] = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.is_file() else {}
    out_cal_p = output_dir / "tune_calibration.json"
    out_cal_rec: Dict[str, Any] = json.loads(out_cal_p.read_text(encoding="utf-8")) if out_cal_p.is_file() else {}

    has_saved_cb = isinstance(cal_rec.get("set_card_bias"), list) and len(cal_rec["set_card_bias"]) == 4
    has_saved_cnt = (
        isinstance(out_cal_rec.get("count_card_bias"), list)
        and len(out_cal_rec["count_card_bias"]) == 4
        and isinstance(out_cal_rec.get("t_count"), (int, float))
    )

    if has_saved_cb and not force_calibrate:
        t_set = float(cal_rec.get("set_temperature", getattr(model, "set_temperature", 1.0)))
        card_bias = [float(x) for x in cal_rec["set_card_bias"]]
    else:
        t_set, card_bias = 1.0, [0.0, 0.0, 0.0, 0.0]

    if has_saved_cnt and not force_calibrate:
        t_count = float(out_cal_rec["t_count"])
        count_card_bias = [float(x) for x in out_cal_rec["count_card_bias"]]
    else:
        t_count, count_card_bias = 1.0, [0.0, 0.0, 0.0, 0.0]

    need_head1b_fit = (not has_saved_cb) or force_calibrate
    need_head1c_fit = (not has_saved_cnt) or force_calibrate

    if need_head1b_fit or need_head1c_fit:
        used_mt_1b = False
        if need_head1b_fit and max_items is None:
            try:
                from scry.train import calibration as scry_cal

                fn = getattr(scry_cal, "recalibrate_v2_checkpoint_on_tune", None)
                if callable(fn):
                    res_cal = fn(
                        checkpoint_dir,
                        model=model,
                        device=str(model.device),
                        dtype=next(model.parameters()).dtype,
                        save=True,
                    )
                    if isinstance(res_cal, dict) and isinstance(res_cal.get("set_card_bias"), list):
                        t_set = float(res_cal.get("set_temperature", 1.0))
                        card_bias = [float(x) for x in res_cal["set_card_bias"]]
                        used_mt_1b = True
            except Exception:
                used_mt_1b = False

        if (need_head1b_fit and not used_mt_1b) or need_head1c_fit:
            tune_items = load_musique_dev_tune_pools(seed=42, target_k=20)
            if max_items is not None:
                tune_items = tune_items[:max_items]
            assert_pool_v2_locks(tune_items, context="head1b_1c_tune_calibration")
            raw_logits, gold_sub_idxs, gold_ranks_all, gold_totals_all = [], [], [], []
            cnt_logits_all, cnt_gold_all = [], []
            qs_tune = [str(it["question"]) for it in tune_items]
            cands_tune = [[str(c["formatted"]) for c in it["candidates"]] for it in tune_items]
            if hasattr(model, "predict_pool_batch"):
                preds_tune = model.predict_pool_batch(qs_tune, cands_tune, batch_size=16, decode_spans=False)
            else:
                preds_tune = [model.predict_pool(q, c) for q, c in zip(qs_tune, cands_tune)]
            for it, pred in zip(tune_items, preds_tune):
                g_set = set(int(x) for x in it["gold_indices"])
                if pred.get("count_logits") is not None:
                    cnt_logits_all.append(pred["count_logits"])
                    cnt_gold_all.append(len(g_set))
                if need_head1b_fit and not used_mt_1b:
                    lg = pred.get("raw_subset_logits_162")
                    if lg is None:
                        lg = pred.get("subset_logits_162")
                    if lg is not None:
                        top8 = list(pred.get("top8_indices") or select_topk_indices(pred["scores"], k=8))
                        ranks = tuple(r for r, ci in enumerate(top8) if ci in g_set)
                        raw_logits.append(lg)
                        gold_ranks_all.append(list(ranks))
                        gold_totals_all.append(len(g_set))
                        gold_sub_idxs.append(
                            SUBSET_TO_IDX[ranks] if (len(ranks) == len(g_set) and ranks in SUBSET_TO_IDX) else -1
                        )
            if need_head1b_fit and not used_mt_1b and raw_logits:
                t_set, card_bias = fit_head1b_temperature_and_card_bias_on_tune(
                    raw_logits, gold_sub_idxs, gold_ranks_list=gold_ranks_all, gold_totals_list=gold_totals_all
                )
            if need_head1c_fit and cnt_logits_all:
                t_count, count_card_bias = fit_head1c_count_calibration_on_tune(cnt_logits_all, cnt_gold_all)

        if checkpoint_dir.is_dir() and (not has_saved_cb) and (max_items is None):
            cal_rec["set_temperature"] = round(float(t_set), 6)
            cal_rec["set_card_bias"] = [round(float(x), 6) for x in card_bias]
            cal_rec["set_calibration_split"] = "musique_dev_tune"
            _write_json(cal_p, cal_rec)

    if hasattr(set_head, "set_temperature") and isinstance(set_head.set_temperature, torch.Tensor):
        with torch.no_grad():
            set_head.set_temperature.fill_(float(t_set))
    if hasattr(set_head, "set_card_bias") and isinstance(set_head.set_card_bias, torch.Tensor):
        with torch.no_grad():
            set_head.set_card_bias.copy_(
                torch.tensor(card_bias, dtype=set_head.set_card_bias.dtype, device=set_head.set_card_bias.device)
            )

    out_cal_rec.update(
        {
            "tau_sel": float(model.tau_sel),
            "tau_stop": float(model.tau_stop),
            "t_set": round(float(t_set), 6),
            "set_temperature": round(float(t_set), 6),
            "set_card_bias": [round(float(x), 6) for x in card_bias],
            "t_count": round(float(t_count), 6),
            "count_card_bias": [round(float(x), 6) for x in count_card_bias],
            "calibration_split": "musique_dev_tune",
        }
    )
    _write_json(out_cal_p, out_cal_rec)

    print(
        f"  [Head 1B/1C Tune Calibration] T_set={t_set:.4f} set_card_bias={[round(x, 4) for x in card_bias]} | "
        f"T_count={t_count:.4f} count_card_bias={[round(x, 4) for x in count_card_bias]}",
        flush=True,
    )
    return t_set, card_bias, t_count, count_card_bias


def _summarize_varcard_ans(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize Answer EM, Passage-Level Joint Exact-Set + Answer EM, & Chain-Verified Answer EM."""
    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "em_pct": round(100.0 * float(np.mean([int(r["em_hit"]) for r in sub])), 3),
            "joint_exact_set_answer_em_pct": round(
                100.0 * float(np.mean([int(r["em_hit"] and r["exact_set_em"]) for r in sub])), 3
            ),
            "chain_verified_answer_em_pct": round(
                100.0 * float(np.mean([int(r["em_hit"] and r["chain_hit"]) for r in sub])), 3
            ),
            "chain_recall_pct": round(100.0 * float(np.mean([int(r["chain_hit"]) for r in sub])), 3),
            "exact_set_em_pct": round(100.0 * float(np.mean([int(r["exact_set_em"]) for r in sub])), 3),
            "passage_f1_pct": round(100.0 * float(np.mean([float(r["passage_f1"]) for r in sub])), 3),
            "mean_prompt_toks": round(float(np.mean([int(r["prompt_toks"]) for r in sub])), 1),
        }

    return {
        "overall": _agg(records),
        "comparison": _agg([r for r in records if r["question_type"] == "comparison"]),
        "bridge_comparison": _agg([r for r in records if r["question_type"] == "bridge_comparison"]),
    }


CLOSURE_ARMS = (
    "scry_v1_pub_08b",
    "scry_v1_rebal_08b",
    "scry_v2_08b",
    "cand_bi_only",
    "set_head_only",
    "cand_bi_set_head_base_sched",
    "ablation_fp32_master_v2_08b",
    "scry_v1_4b",
    "scry_v2_4b",
    "ensemble_08b",
    "jina_v3_5_scry4b_qtransfer",
    *EXTERNAL_SOTA_ARMS,
)


def _safe_float(v: Any, default: float = 0.0) -> float:
    return float(default) if v is None else float(v)


def _call_predict_pool(
    predictor: Any,
    question: str,
    candidates: Sequence[str],
    use_flex: bool = False,
    decode_spans: Optional[bool] = None,
) -> Dict[str, Any]:
    sig = inspect.signature(predictor.predict_pool)
    kw: Dict[str, Any] = {}
    if "cand_bi_use_flex" in sig.parameters:
        kw["cand_bi_use_flex"] = use_flex
    if decode_spans is not None and "decode_spans" in sig.parameters:
        kw["decode_spans"] = bool(decode_spans)
    return predictor.predict_pool(question, candidates, **kw)


def _call_predict_pool_batch(
    predictor: Any,
    questions: Sequence[str],
    candidates_list: Sequence[Sequence[str]],
    use_flex: bool = False,
    batch_size: int = 16,
    decode_spans: bool = False,
) -> List[Dict[str, Any]]:
    """Batch-score a list of pools when predictor.predict_pool_batch is available, falling back cleanly."""
    if not questions:
        return []
    if hasattr(predictor, "predict_pool_batch"):
        sig = inspect.signature(predictor.predict_pool_batch)
        kw: Dict[str, Any] = {}
        if "cand_bi_use_flex" in sig.parameters:
            kw["cand_bi_use_flex"] = use_flex
        if "batch_size" in sig.parameters:
            kw["batch_size"] = int(batch_size)
        if "decode_spans" in sig.parameters:
            kw["decode_spans"] = bool(decode_spans)
        return list(predictor.predict_pool_batch(questions, candidates_list, **kw))
    return [
        _call_predict_pool(predictor, q, cands, use_flex=use_flex, decode_spans=decode_spans)
        for q, cands in zip(questions, candidates_list)
    ]


def _slot_preserving_perm(
    n_cands: int,
    gold_hop_order: Sequence[int],
    mode: str,
) -> Tuple[List[int], List[int]]:
    """Exact index permutation matching _slot_preserving_order for 0.0 ms pairwise directional dedup."""
    perm = list(range(n_cands))
    if mode == "native" or len(gold_hop_order) < 2:
        return perm, [int(i) for i in gold_hop_order]
    slots = sorted(int(i) for i in gold_hop_order)
    ordered_src = [int(i) for i in gold_hop_order]
    if mode == "oracle_reverse":
        ordered_src = list(reversed(ordered_src))
    for slot_i, src_i in zip(slots, ordered_src):
        perm[slot_i] = src_i
    return perm, slots


def _fit_tau_sel_on_tune_records(
    tune_records: Sequence[Dict[str, Any]],
) -> float:
    """Fit tau_sel on musique_dev_tune using extended 1e-5 grid (zero floor clipping)."""
    from scry.train.calibration import DEFAULT_TAU_SEL_GRID

    grid = np.asarray(DEFAULT_TAU_SEL_GRID, dtype=np.float64)
    best_tau = 0.25
    best_obj = -1e18
    for tau in grid:
        t_val = float(tau)
        hits = 0
        k_sum = 0
        for it in tune_records:
            sc = [float(x) for x in it["scores"]]
            pr = it.get("probs")
            if pr is None:
                lo, hi = min(sc), max(sc)
                pr = [(s - lo) / max(hi - lo, 1e-8) for s in sc]
            sel = select_dynamic_indices(sc, probs=pr, tau_sel=t_val, min_k=2, max_k=4)
            g_set = set(int(x) for x in it["gold_indices"])
            hits += int(g_set.issubset(set(sel)))
            k_sum += len(sel)
        n = max(1, len(tune_records))
        obj = (hits / n) - 0.01 * (k_sum / n)
        if obj > best_obj:
            best_obj = obj
            best_tau = t_val
    return round(best_tau, 6)


def _eval_closed_pool_closure(
    predictor: Any,
    items: Sequence[Dict[str, Any]],
    dataset_name: str,
    arm_kind: str,
    tau_sel: float,
    t_set: float,
    save_path: Path,
    use_flex: bool = False,
    eval_directional: bool = False,
    card_bias_for_decode: Optional[Sequence[float]] = None,
    t_count: float = 1.0,
    count_card_bias: Optional[Sequence[float]] = None,
    tau_f1_2_4: Optional[float] = None,
    tau_f1_1_4: Optional[float] = None,
    skip_existing: bool = False,
    map_card_bias: Optional[Sequence[float]] = None,
    map_card_bias_delta: Optional[Sequence[float]] = None,
    fit_map_prior: bool = False,
    verified_unseal_receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate any Closure arm on a closed pool (d=20 or d=50), persisting every side-by-side mode."""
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
            raise V2UnsealError("Invalid or missing live unseal receipt passed to _eval_closed_pool_closure")
        assert_permanent_sealed_locks([str(it["item_id"]) for it in items], context=f"unseal_closed:{arm_kind}:{dataset_name}")
    else:
        assert_pool_v2_locks(items, context=f"closure_closed:{arm_kind}:{dataset_name}")
    if skip_existing and (not fit_map_prior) and save_path.is_file() and save_path.stat().st_size > 100:
        prev = json.loads(save_path.read_text(encoding="utf-8"))
        if len(prev.get("items") or []) == len(items):
            print(f"  [Skip Existing | {arm_kind} | {dataset_name}] {save_path}", flush=True)
            return prev

    t0 = time.time()
    records: List[Dict[str, Any]] = []
    is_external = arm_kind in EXTERNAL_SOTA_ARMS
    is_strictly_pairwise = bool(getattr(predictor, "is_pairwise", False))
    set_head = getattr(predictor, "set_head", None)
    model_has_cb_buf = bool(set_head is not None and hasattr(set_head, "set_card_bias"))
    t24 = float(tau_sel if tau_f1_2_4 is None else tau_f1_2_4)
    t14 = float(tau_sel if tau_f1_1_4 is None else tau_f1_1_4)

    pool_d = len(items[0]["candidates"]) if items else 20
    if arm_kind == "reasonrank_7b":
        eff_bs = 32 if pool_d <= 20 else 16
    else:
        eff_bs = 8 if pool_d >= 50 else 16

    all_qs = [str(it["question"]) for it in items]
    all_cands = [[str(c["formatted"]) for c in it["candidates"]] for it in items]
    native_preds = _call_predict_pool_batch(
        predictor,
        all_qs,
        all_cands,
        use_flex=use_flex,
        batch_size=eff_bs,
        decode_spans=False,
    )

    fitted_map_cal: Optional[Dict[str, Any]] = None
    if fit_map_prior and (not is_external):
        base_cb_fit = (
            card_bias_for_decode
            if card_bias_for_decode is not None
            else getattr(predictor, "set_card_bias", None)
        )
        fitted_map_cal = fit_head1b_map_prior_debiasing_on_tune(
            tune_items=items,
            tune_preds=native_preds,
            set_card_bias=base_cb_fit,
        )
        if fitted_map_cal:
            map_card_bias = fitted_map_cal.get("map_card_bias")
            map_card_bias_delta = fitted_map_cal.get("map_card_bias_delta")

    dir_preds_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    dir_gslots_by_mode: Dict[str, List[List[int]]] = {}
    if eval_directional and not is_strictly_pairwise:
        for dmode in ("oracle_forward", "oracle_reverse"):
            d_cands_all: List[List[str]] = []
            d_gslots_all: List[List[int]] = []
            for it in items:
                gold = [int(x) for x in it["gold_indices"]]
                gho = [int(i) for i in (it.get("gold_hop_order") or gold)]
                c_ord, g_slots = _slot_preserving_order(it["candidates"], gho, dmode)
                d_cands_all.append(c_ord)
                d_gslots_all.append(g_slots)
            dir_preds_by_mode[dmode] = _call_predict_pool_batch(
                predictor,
                all_qs,
                d_cands_all,
                use_flex=use_flex,
                batch_size=eff_bs,
                decode_spans=False,
            )
            dir_gslots_by_mode[dmode] = d_gslots_all

    modes: Dict[str, List[int]] = {}
    for idx, (it, pred) in enumerate(zip(items, native_preds)):
        gold = [int(x) for x in it["gold_indices"]]
        g_set = set(gold)
        k_gold = max(1, len(gold))

        scores = [float(x) for x in pred["scores"]]
        probs = [float(x) for x in pred["probs"]] if pred.get("probs") is not None else None
        if probs is None and scores:
            lo, hi = min(scores), max(scores)
            probs = [(s - lo) / max(hi - lo, 1e-8) for s in scores]

        if is_external:
            sel_t24 = select_dynamic_indices(scores, probs=probs, tau_sel=t24, min_k=2, max_k=4)
            sel_t14 = select_dynamic_indices(scores, probs=probs, tau_sel=t14, min_k=1, max_k=4)
            modes = {
                "head1a_k_gold": select_topk_indices(scores, k=k_gold),
                "head1a_k4": select_topk_indices(scores, k=4),
                "head1a_dyn": sel_t24,
                "head1a_tau_f1": sel_t24,
                "head1a_tau_f1_1_4": sel_t14,
                "head1b_k_gold": select_topk_indices(scores, k=k_gold),
                "head1b_f1": sel_t24,
                "head1b_f2": select_topk_indices(scores, k=4),
                "head1c_count": sel_t14,
                "head1c_count_raw": sel_t14,
                "tau_f1_ext_2_4": sel_t24,
                "tau_f1_ext_1_4": sel_t14,
            }
        else:
            modes = _extract_modes_from_pred(
                pred,
                k_gold=k_gold,
                tau_sel=tau_sel,
                t_set=t_set,
                card_bias_for_decode=card_bias_for_decode,
                t_count=t_count,
                count_card_bias=count_card_bias,
                model_has_cb_buf=model_has_cb_buf,
                map_card_bias=map_card_bias,
                map_card_bias_delta=map_card_bias_delta,
            )
            modes["head1a_tau_sel"] = select_dynamic_indices(scores, probs=probs, tau_sel=tau_sel, min_k=2, max_k=4)
            modes["head1a_tau_f1"] = select_dynamic_indices(scores, probs=probs, tau_sel=t24, min_k=2, max_k=4)
            modes["head1a_tau_f1_1_4"] = select_dynamic_indices(scores, probs=probs, tau_sel=t14, min_k=1, max_k=4)

        rec: Dict[str, Any] = {
            "item_id": str(it["item_id"]),
            "dataset": dataset_name,
            "n_hops": int(it["n_hops"]),
            "question_type": str((it.get("meta") or {}).get("question_type", "")),
            "gold_indices": gold,
            "scores": [round(s, 5) for s in scores],
            "probs": [round(p, 5) for p in probs] if probs is not None else None,
            "p_sufficient": round(_safe_float(pred.get("p_sufficient"), 0.0), 6),
            "has_head1b": bool(
                (not is_external)
                and (pred.get("subset_logits_162") is not None or pred.get("raw_subset_logits_162") is not None)
            ),
            "has_head1c": bool(
                (not is_external)
                and (pred.get("count_pred") is not None or pred.get("count_logits") is not None)
            ),
            "latency_ms": round(_safe_float(pred.get("latency_ms"), 0.0), 3),
        }
        for mk, sel in modes.items():
            s_set = set(sel)
            rec[f"sel_{mk}"] = sel
            rec[f"chain_{mk}"] = int(g_set.issubset(s_set))
            rec[f"exact_{mk}"] = int(s_set == g_set)
            rec[f"f1_{mk}"] = round(_passage_f1(sel, gold), 6)
            rec[f"k_{mk}"] = len(s_set)

        raw_gho = it.get("gold_hop_order")
        if raw_gho:
            hop1_idx = int(raw_gho[0])
            top5_pred = set(select_topk_indices(scores, k=min(5, len(scores))))
            rec["hop1_r5"] = int(hop1_idx in top5_pred)
            bm25_scores = score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])
            top5_bm25 = set(select_topk_indices(bm25_scores, k=min(5, len(bm25_scores))))
            rec["inpool_bm25_hop1_r5"] = int(hop1_idx in top5_bm25)

        if eval_directional:
            gho = [int(i) for i in (it.get("gold_hop_order") or gold)]
            for dmode in ("oracle_forward", "oracle_reverse"):
                if is_strictly_pairwise:
                    perm, g_slots = _slot_preserving_perm(len(scores), gho, dmode)
                    p_scores = [scores[orig_i] for orig_i in perm]
                    gs = set(g_slots)
                    sel_kg_d = select_topk_indices(p_scores, k=k_gold)
                    rec[f"dir_{dmode}_1a_k_gold"] = int(gs.issubset(set(sel_kg_d)))
                    rec[f"dir_{dmode}_1b_k_gold"] = int(gs.issubset(set(sel_kg_d)))
                else:
                    p_dir = dir_preds_by_mode[dmode][idx]
                    gs = set(dir_gslots_by_mode[dmode][idx])
                    if is_external:
                        sel_kg_d = select_topk_indices(p_dir["scores"], k=k_gold)
                        rec[f"dir_{dmode}_1a_k_gold"] = int(gs.issubset(set(sel_kg_d)))
                        rec[f"dir_{dmode}_1b_k_gold"] = int(gs.issubset(set(sel_kg_d)))
                    else:
                        m_dir = _extract_modes_from_pred(
                            p_dir,
                            k_gold=k_gold,
                            tau_sel=tau_sel,
                            t_set=t_set,
                            card_bias_for_decode=card_bias_for_decode,
                            t_count=t_count,
                            count_card_bias=count_card_bias,
                            model_has_cb_buf=model_has_cb_buf,
                        )
                        rec[f"dir_{dmode}_1a_k_gold"] = int(gs.issubset(set(m_dir["head1a_k_gold"])))
                        rec[f"dir_{dmode}_1b_k_gold"] = int(gs.issubset(set(m_dir["head1b_k_gold"])))

        records.append(rec)
    if records:
        print(
            f"  [{arm_kind} | {dataset_name}] {len(records)}/{len(items)} "
            f"1a_kg={100.0 * np.mean([r['chain_head1a_k_gold'] for r in records]):.2f}% "
            f"1a_tf1_ex={100.0 * np.mean([r['exact_head1a_tau_f1'] for r in records]):.2f}% "
            f"1b_f1_ex={100.0 * np.mean([r['exact_head1b_f1'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
            flush=True,
        )

    mode_keys = list(modes.keys()) if records else []

    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        out: Dict[str, Any] = {
            "n": len(sub),
            "has_head1b": bool(sub[0].get("has_head1b", False)),
            "has_head1c": bool(sub[0].get("has_head1c", False)),
        }
        for mk in mode_keys:
            out[mk] = {
                "chain_pct": round(100.0 * float(np.mean([r[f"chain_{mk}"] for r in sub])), 3),
                "exact_set_pct": round(100.0 * float(np.mean([r[f"exact_{mk}"] for r in sub])), 3),
                "f1_pct": round(100.0 * float(np.mean([r[f"f1_{mk}"] for r in sub])), 3),
                "mean_k": round(float(np.mean([r[f"k_{mk}"] for r in sub])), 3),
            }
        h1_rows = [r for r in sub if "hop1_r5" in r and "inpool_bm25_hop1_r5" in r]
        if h1_rows:
            h1_pct = round(100.0 * float(np.mean([r["hop1_r5"] for r in h1_rows])), 3)
            bm25_h1_pct = round(100.0 * float(np.mean([r["inpool_bm25_hop1_r5"] for r in h1_rows])), 3)
            out["hop1_recall_at_5_pct"] = h1_pct
            out["inpool_bm25_hop1_recall_at_5_pct"] = bm25_h1_pct
            out["beats_bm25_hop1_r5"] = bool(h1_pct > bm25_h1_pct)
        if eval_directional:
            for tag in ("1a", "1b"):
                fwd = 100.0 * float(np.mean([r[f"dir_oracle_forward_{tag}_k_gold"] for r in sub]))
                rev = 100.0 * float(np.mean([r[f"dir_oracle_reverse_{tag}_k_gold"] for r in sub]))
                out[f"directional_{tag}_k_gold"] = {
                    "oracle_forward_pct": round(fwd, 3),
                    "oracle_reverse_pct": round(rev, 3),
                    "fwd_minus_rev_pp": round(fwd - rev, 3),
                    "abs_gap_pp": round(abs(fwd - rev), 3),
                }
        return out

    summary: Dict[str, Any] = {"all": _agg(records)}
    sub2 = [r for r in records if r["n_hops"] == 2]
    sub34 = [r for r in records if r["n_hops"] >= 3]
    if sub2 and sub34:
        summary["2_hop"] = _agg(sub2)
        summary["3_4_hop"] = _agg(sub34)
    for qt in ("comparison", "bridge_comparison"):
        sub_q = [r for r in records if r["question_type"] == qt]
        if sub_q:
            summary[qt] = _agg(sub_q)

    answer_parse_flags: List[bool] = [bool(p["answer_parse_ok"]) for p in native_preds if "answer_parse_ok" in p]
    answer_parse_rate_pct: Optional[float] = None
    if answer_parse_flags:
        answer_parse_rate_pct = round(
            100.0 * float(sum(1 for x in answer_parse_flags if x)) / float(len(answer_parse_flags)), 3
        )

    payload = {
        "arm": arm_kind,
        "dataset": dataset_name,
        "use_flex": bool(use_flex),
        "elapsed_s": round(time.time() - t0, 2),
        "tau_sel": round(float(tau_sel), 6),
        "t_set": round(float(t_set), 6),
        "tau_f1_2_4": round(float(t24), 6),
        "tau_f1_1_4": round(float(t14), 6),
        "answer_parse_rate_pct": answer_parse_rate_pct,
        "summary": summary,
        "items": records,
    }
    if fitted_map_cal:
        payload["fitted_map_cal"] = fitted_map_cal
    _write_json(save_path, payload)
    if (
        answer_parse_rate_pct is not None
        and arm_kind == "reasonrank_7b"
        and len(items) >= 10
        and answer_parse_rate_pct < 90.0
    ):
        raise RuntimeError(
            f"ReasonRank-7B answer parse rate FAILED on {dataset_name}: "
            f"{answer_parse_rate_pct:.2f}% < 90.0% ({sum(answer_parse_flags)}/{len(answer_parse_flags)})!"
        )
    return payload


def _bench_closure_solo_latency(
    predictor: Any,
    arm_kind: str,
    save_path: Path,
    tau_sel: float,
    t_set: float,
    card_bias_for_decode: Optional[Sequence[float]] = None,
    t_count: float = 1.0,
    count_card_bias: Optional[Sequence[float]] = None,
    warmup: int = 10,
    n_bench_d20: int = 100,
    require_600w: bool = True,
    max_items: Optional[int] = None,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Run 600.00 W solo bs=1 latency across d=20 (SDPA), d=50, and d=100 (stratified N=200 panel)."""
    target_dev = torch.device(device)
    power = _query_power_limits()
    phys_idx = resolve_physical_cuda_index(device)
    if require_600w and power and phys_idx is not None and 0 <= phys_idx < len(power):
        if not is_within_power_band(power[phys_idx]):
            raise RuntimeError(
                f"Refusing to run 600W solo latency on {device} (physical GPU {phys_idx}) at "
                f"power_limit={power[phys_idx]:.2f} W (expected 600 +/- 5 W). Restore 600 W or pass --allow-non-600w."
            )

    is_ext_arm = arm_kind in EXTERNAL_SOTA_ARMS
    if arm_kind == "reasonrank_7b":
        warmup = min(warmup, 2)
    arms_out: Dict[str, Any] = {}

    d20_warm = load_musique_dev_tune_pools(seed=42, target_k=20)[:warmup]
    d20_eval = load_musique_dev_eval_pools(seed=42, target_k=20)[: (max_items or n_bench_d20)]
    if arm_kind == "reasonrank_7b":
        d20_eval = d20_eval[:20]
    for it in d20_warm:
        _call_predict_pool(predictor, str(it["question"]), [str(c["formatted"]) for c in it["candidates"]], use_flex=False)
    lats_20: List[float] = []
    for it in d20_eval:
        if target_dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(target_dev)
        t0 = time.perf_counter()
        _call_predict_pool(predictor, str(it["question"]), [str(c["formatted"]) for c in it["candidates"]], use_flex=False)
        if target_dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(target_dev)
        lats_20.append(round(1000.0 * (time.perf_counter() - t0), 3))
    arms_out["bs1_d20_sdpa"] = {
        "pool_depth": 20,
        "runtime": "sdpa",
        "summary": summarize_latency_ms(lats_20),
        "latencies_ms": lats_20,
    }
    print(f"  [{arm_kind} Solo d=20] med={arms_out['bs1_d20_sdpa']['summary']['med_ms']:.2f} ms", flush=True)

    for depth in (50, 100):
        use_flex = bool(
            (not is_ext_arm)
            and getattr(getattr(predictor, "config", None), "order_mode", "") == "cand_bi_fullattn"
        )
        warm_pool = load_musique_dev_long_pools(target_k=depth, split="tune", seed=42)[:warmup]
        panel = load_musique_dev_eval_latency_panel(target_k=depth, n_2hop=100, n_34hop=100, seed=42)
        if arm_kind == "reasonrank_7b":
            p_2h = [x for x in panel if int(x["n_hops"]) == 2][:10]
            p_34h = [x for x in panel if int(x["n_hops"]) >= 3][:10]
            panel = (p_2h + p_34h) if (len(p_2h) + len(p_34h) == 20) else panel[:20]
        if max_items is not None:
            panel = panel[:max_items]
        for it in warm_pool:
            _call_predict_pool(predictor, str(it["question"]), [str(c["formatted"]) for c in it["candidates"]], use_flex=use_flex)

        lats: List[float] = []
        per_item: List[Dict[str, Any]] = []
        for it in panel:
            cands = [str(c["formatted"]) for c in it["candidates"]]
            if target_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(target_dev)
            t0 = time.perf_counter()
            pred = _call_predict_pool(predictor, str(it["question"]), cands, use_flex=use_flex)
            if target_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(target_dev)
            ms = round(1000.0 * (time.perf_counter() - t0), 3)
            lats.append(ms)
            if is_ext_arm:
                sel_primary = select_topk_indices(pred["scores"], k=4)
            else:
                modes = _extract_modes_from_pred(
                    pred,
                    k_gold=max(1, len(it["gold_indices"])),
                    tau_sel=tau_sel,
                    t_set=t_set,
                    card_bias_for_decode=card_bias_for_decode,
                    t_count=t_count,
                    count_card_bias=count_card_bias,
                )
                sel_primary = modes["head1b_f2"]
            per_item.append(
                {
                    "item_id": str(it["item_id"]),
                    "n_hops": int(it["n_hops"]),
                    "router_ms": ms,
                    "selected_indices": sel_primary,
                }
            )
        rt = "flex_leaf" if use_flex else "sdpa"
        arms_out[f"bs1_d{depth}_{rt}"] = {
            "pool_depth": depth,
            "runtime": rt,
            "summary": summarize_latency_ms(lats),
            "summary_2hop": summarize_latency_ms([x["router_ms"] for x in per_item if x["n_hops"] == 2]),
            "summary_3_4hop": summarize_latency_ms([x["router_ms"] for x in per_item if x["n_hops"] >= 3]),
            "latencies_ms": lats,
            "per_item": per_item,
        }
        print(f"  [{arm_kind} Solo d={depth} {rt}] med={arms_out[f'bs1_d{depth}_{rt}']['summary']['med_ms']:.2f} ms", flush=True)

    payload = {
        "arm": arm_kind,
        "power_limits_watts": power,
        "warmup": warmup,
        "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
        "arms": arms_out,
    }
    _write_json(save_path, payload)
    return payload


def _policies_for_arm(arm: str) -> Tuple[List[str], List[str]]:
    """Return (open_corpus_policies, varcard_4b_answerer_policies) for any Closure arm."""
    if arm in (
        "scry_v2_08b",
        "set_head_only",
        "cand_bi_set_head_base_sched",
        "ablation_fp32_master_v2_08b",
        "scry_v2_4b",
        "ensemble_08b",
    ):
        pols = ["always_head1b_f1", "always_head1b_f2", "head1a_tau_f1", "top4"]
        return pols, ["always_head1b_f1", "always_head1b_f2", "head1a_tau_f1", "top4"]
    if arm in ("scry_v1_pub_08b", "scry_v1_rebal_08b", "cand_bi_only", "scry_v1_4b"):
        pols = ["v1_tau_f1", "v1_tau_sel", "top4"]
        return pols, ["v1_tau_f1", "v1_tau_sel"]
    return ["tau_f1_ext", "top4"], ["tau_f1_ext", "top4"]


def _is_valid_oc_cache(
    path: Path,
    expected_n: int,
    expected_rounds: Sequence[int],
    expected_policies: Sequence[str],
) -> Optional[Dict[str, Any]]:
    if not (path.is_file() and path.stat().st_size > 100):
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    ibr = rec.get("items_by_round") or {}
    for r in expected_rounds:
        rmap = ibr.get(f"t{int(r)}") or {}
        for pol in expected_policies:
            rows = rmap.get(pol)
            if not isinstance(rows, list) or len(rows) != expected_n:
                return None
    return rec


def _is_valid_ans_cache(path: Path, expected_n: int) -> bool:
    if not (path.is_file() and path.stat().st_size > 100):
        return False
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(rec.get("items"), list) and len(rec["items"]) == expected_n
    except Exception:
        return False


def _run_jina_qtransfer_on_scry4b_pools(
    predictor: Any,
    scry4b_oc_json: Path,
    bank_pkg: Dict[str, Any],
    meta_vc: Sequence[Dict[str, Any]],
    ret_kind: str,
    tau_f1_2_4: float,
    out_path: Path,
) -> Dict[str, Any]:
    """Query-Transfer Control: rerank Scry-v2-4B's saved T=2/T=3 open-corpus pool_pids using jina_v3_5."""
    from scry.eval.v2_eval import _passage_f1_pids, _select_final_pids_by_policy

    if not scry4b_oc_json.is_file():
        raise FileNotFoundError(
            f"Query-transfer source Scry-v2-4B open-corpus file missing: {scry4b_oc_json}. "
            "Run `scry_v2_4b_seed42` open-corpus first!"
        )
    src = json.loads(scry4b_oc_json.read_text(encoding="utf-8"))
    bp: List[str] = bank_pkg["bank_passages"]
    policies = ("tau_f1_ext", "top4")
    recs_by_round: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"t2": {p: [] for p in policies}, "t3": {p: [] for p in policies}}
    t0 = time.time()

    src_ibr = src.get("items_by_round") or {}

    for r_key in ("t2", "t3"):
        r_map = src_ibr.get(r_key) or {}
        if not r_map:
            raise RuntimeError(f"Missing round {r_key} in {scry4b_oc_json}")
        src_rows_all = next(iter(r_map.values()))
        src_by_id = {str(r["item_id"]): r for r in src_rows_all}
        qs, pools_pids, pools_texts = [], [], []
        ordered_meta: List[Dict[str, Any]] = []
        for m in meta_vc:
            iid = str(m["item_id"])
            sr = src_by_id[iid]
            ppids = [int(x) for x in sr["pool_pids"]]
            qs.append(str(m["question"]))
            pools_pids.append(ppids)
            pools_texts.append([bp[pid] for pid in ppids])
            ordered_meta.append(m)

        preds = _call_predict_pool_batch(predictor, qs, pools_texts, batch_size=16, decode_spans=False)
        for m, ppids, pred in zip(ordered_meta, pools_pids, preds):
            iid = str(m["item_id"])
            sr = src_by_id[iid]
            gold = [int(x) for x in m["gold_bank_indices"]]
            g_set = set(gold)
            for pol in policies:
                sel = _select_final_pids_by_policy(
                    pred=pred,
                    pool_pids=ppids,
                    policy=pol,
                    tau_sel=tau_f1_2_4,
                    tau_stop=0.5,
                    tau_f1_2_4=tau_f1_2_4,
                )
                s_set = set(sel)
                recs_by_round[r_key][pol].append(
                    {
                        "item_id": iid,
                        "question_type": str(m.get("question_type", "")),
                        "n_hops": int(m.get("n_hops") or len(gold)),
                        "gold_bank_indices": gold,
                        "r1_pool_ceiling": int(sr.get("r1_pool_ceiling", 0)),
                        "pool_ceiling_hit": int(g_set.issubset(set(ppids))),
                        "ever_retrieved_ceiling_hit": int(sr.get("ever_retrieved_ceiling_hit", g_set.issubset(set(ppids)))),
                        "pool_pids": ppids,
                        "chain_hit": int(g_set.issubset(s_set)),
                        "exact_set_em": int(s_set == g_set),
                        "passage_f1": round(_passage_f1_pids(sel, gold), 6),
                        "selected_k": len(s_set),
                        "selected_pids": sel,
                    }
                )

    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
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

    def _pack(rmap: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        return {
            pol: {
                "overall": _agg(rows),
                "comparison": _agg([x for x in rows if x["question_type"] == "comparison"]),
                "bridge_comparison": _agg([x for x in rows if x["question_type"] == "bridge_comparison"]),
            }
            for pol, rows in rmap.items()
        }

    dataset_base = str(
        src.get("dataset_base")
        or ("sealed_v2_2wiki_varcard" if "sealed" in out_path.name else "2wiki_varcard_dev")
    )
    payload = {
        "dataset": f"{dataset_base}_{ret_kind}_qtransfer_from_scry4b",
        "dataset_base": dataset_base,
        "retriever": ret_kind,
        "source_scry4b_oc_json": to_portable_path(scry4b_oc_json, root=_REPO_ROOT),
        "elapsed_s": round(time.time() - t0, 2),
        "n_items": len(meta_vc),
        "report_rounds": [2, 3],
        "pool_ceilings_by_round_pct": src.get("pool_ceilings_by_round_pct", {}),
        "ever_retrieved_ceilings_by_round_pct": src.get("ever_retrieved_ceilings_by_round_pct", {}),
        "summary_by_round": {rk: _pack(recs_by_round[rk]) for rk in ("t2", "t3")},
        "items_by_round": recs_by_round,
    }
    _write_json(out_path, payload)
    return payload


def _eval_varcard_4b_reader_bounds(
    bounds_out_path: Path,
    answerer_model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "cuda:0",
    batch_size: int = 16,
    max_items: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute frozen Qwen3.5-4B no_context and oracle_gold bounds on 2wiki_varcard_dev."""
    bank_vc = load_2wiki_varcard_dev_open_corpus_bank()
    meta_vc = list(bank_vc["meta"])
    if max_items is not None:
        meta_vc = meta_vc[: int(max_items)]
    assert_pool_v2_locks(meta_vc, context="closure_varcard_4b_reader_bounds")
    bp = list(bank_vc["bank_passages"])

    dev = torch.device(device)
    ans_model, ans_tok = load_frozen_answerer(answerer_model_id, device=dev, dtype=torch.bfloat16)
    qs_all = [str(m["question"]) for m in meta_vc]
    als_all = [list(m.get("aliases") or [m["answer"]]) for m in meta_vc]

    bounds_out: Dict[str, Any] = {}
    try:
        for bname, ps_b, ex_v in (
            ("no_context", [[] for _ in meta_vc], 0),
            ("oracle_gold", [[bp[int(pid)] for pid in m["gold_bank_indices"]] for m in meta_vc], 1),
        ):
            arows = evaluate_answerer_on_selections(
                model=ans_model,
                tok=ans_tok,
                model_id=answerer_model_id,
                questions=qs_all,
                aliases_list=als_all,
                selected_passages_list=ps_b,
                device=dev,
                batch_size=int(batch_size),
                use_memo=True,
                persist_memo=True,
            )
            b_items = [
                {
                    "item_id": str(m["item_id"]),
                    "question_type": str(m["question_type"]),
                    "n_hops": int(m["n_hops"]),
                    "chain_hit": ex_v,
                    "exact_set_em": ex_v,
                    "passage_f1": float(ex_v),
                    **ar,
                }
                for m, ar in zip(meta_vc, arows)
            ]
            bounds_out[bname] = _summarize_varcard_ans(b_items)
    finally:
        del ans_model, ans_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "dataset": "2wiki_varcard_dev",
        "dedup_mode": "norm_alnum_v1",
        "n_items": len(meta_vc),
        "answerer_model_id": answerer_model_id,
        "bounds": bounds_out,
        "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
    }
    _write_json(bounds_out_path, payload)
    print(f"[VarCard 4B Reader Bounds] -> {bounds_out_path}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Scry 2 closed-pool and open-corpus evaluator")
    ap.add_argument("--arm", type=str, default=None, choices=list(CLOSURE_ARMS))
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--scry4b-oc-dir", type=Path, default=Path("results/v2_closure/scry_v2_4b_seed42"))
    ap.add_argument("--k-ens-d20", type=int, default=3)
    ap.add_argument("--k-ens-d50", type=int, default=4)
    ap.add_argument("--k-ens-d100", type=int, default=4)
    ap.add_argument("--eval-msq-tune", action="store_true", help="Evaluate musique_dev_tune (N=1,208) d=20 with directional checks (for 0.8B single-factor ablations).")
    ap.add_argument("--eval-msq-d20", action="store_true")
    ap.add_argument("--eval-msq-d50", action="store_true")
    ap.add_argument("--d50-panel200", action="store_true", help="Evaluate d=50 on stratified N=200 panel (auto for reasonrank_7b)")
    ap.add_argument("--eval-2wiki-dev", action="store_true")
    ap.add_argument("--eval-varcard", action="store_true")
    ap.add_argument("--eval-oc-2wiki-dev", action="store_true")
    ap.add_argument("--eval-oc-varcard", action="store_true")
    ap.add_argument("--eval-oc-msq", action="store_true")
    ap.add_argument(
        "--eval-oc-msq-tune",
        action="store_true",
        help="Evaluate open-corpus MuSiQue on musique_dev_tune (N=1,208) -> oc_musique_tune_{ret_kind}_t3_t4.json",
    )
    ap.add_argument(
        "--eval-varcard-4b-bounds",
        action="store_true",
        help="Compute Qwen3.5-4B no_context and oracle_gold bounds on 2wiki_varcard_dev -> results/v2_closure/varcard_4b_reader_bounds.json.",
    )
    ap.add_argument(
        "--bounds-out-path",
        type=Path,
        default=Path("results/v2_closure/varcard_4b_reader_bounds.json"),
    )
    ap.add_argument("--all-closed", action="store_true")
    ap.add_argument("--all-open-corpus", action="store_true")
    ap.add_argument("--all-eval", action="store_true")
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "bge_m3"], choices=["bm25", "bge_m3"])
    ap.add_argument("--bench-latency", action="store_true")
    ap.add_argument("--allow-non-600w", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--answerer-model-id", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--answerer-batch-size", type=int, default=16)
    ap.add_argument("--skip-answerer", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--enrich-map-modes",
        action="store_true",
        help="Fast decode_spans=False pass fitting tune MAP prior debiasing and enriching existing eval JSONs with head1b_map/head1b_map_debiased without altering existing modes.",
    )
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    closure_root = (Path(_REPO_ROOT) / "results" / "v2_closure").resolve()
    if args.eval_varcard_4b_bounds:
        bounds_resolved = args.bounds_out_path.resolve()
        if args.max_items is not None and (bounds_resolved == closure_root or closure_root in bounds_resolved.parents):
            raise ValueError(
                f"Refusing to run with --max-items={args.max_items} writing into {bounds_resolved}. "
                f"Use --bounds-out-path outside results/v2_closure for --max-items runs."
            )
        _eval_varcard_4b_reader_bounds(
            bounds_out_path=args.bounds_out_path,
            answerer_model_id=args.answerer_model_id,
            device=args.device,
            batch_size=args.answerer_batch_size,
            max_items=args.max_items,
        )
        if args.arm is None:
            return

    if args.arm is None or args.output_dir is None:
        raise ValueError("--arm and --output-dir are required unless running --eval-varcard-4b-bounds standalone.")

    out_resolved = args.output_dir.resolve()
    if args.max_items is not None and (out_resolved == closure_root or closure_root in out_resolved.parents):
        raise ValueError(
            f"Refusing to run with --max-items={args.max_items} writing into {out_resolved} "
            f"(inside {closure_root}). Use an --output-dir outside results/v2_closure for --max-items runs."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    is_qtransfer = args.arm == "jina_v3_5_scry4b_qtransfer"
    is_external = (args.arm in EXTERNAL_SOTA_ARMS) or is_qtransfer

    run_msq_tune = (not is_qtransfer) and bool(args.eval_msq_tune)
    run_msq_d20 = (not is_qtransfer) and (args.all_eval or args.all_closed or args.eval_msq_d20)
    run_msq_d50 = (not is_qtransfer) and (args.all_eval or args.all_closed or args.eval_msq_d50 or args.d50_panel200)
    run_w2_d20 = (not is_qtransfer) and (args.all_eval or args.all_closed or args.eval_2wiki_dev)
    run_vc_d20 = (not is_qtransfer) and (args.all_eval or args.all_closed or args.eval_varcard)
    run_oc_w2 = (not is_qtransfer) and (args.all_eval or args.all_open_corpus or args.eval_oc_2wiki_dev)
    run_oc_vc = is_qtransfer or args.all_eval or args.all_open_corpus or args.eval_oc_varcard
    run_oc_msq = (not is_qtransfer) and (args.all_eval or args.all_open_corpus or args.eval_oc_msq)
    run_oc_msq_tune = (not is_qtransfer) and args.eval_oc_msq_tune

    tau_sel, tau_stop, t_set, t_count = 0.25, 0.5, 1.0, 1.0
    card_bias_for_decode: Optional[List[float]] = None
    count_card_bias: Optional[List[float]] = None
    tau_f1_d20: Dict[str, float] = {}
    tau_f1_d50: Dict[str, float] = {}

    if is_qtransfer:
        predictor: Any = build_external_reranker("jina_v3_5", device=args.device, dtype=torch.bfloat16)
    elif is_external:
        predictor = build_external_reranker(args.arm, device=args.device, dtype=torch.bfloat16)
    else:
        if args.checkpoint_dir is None:
            raise ValueError(f"--checkpoint-dir is required for arm={args.arm}")
        from scry.models.scry_model import ScryModel

        base_model = ScryModel.from_pretrained(args.checkpoint_dir, device=args.device, dtype=torch.bfloat16)
        base_model.eval()
        tau_sel = float(base_model.tau_sel)
        tau_stop = float(base_model.tau_stop)
        t_set, card_bias_for_decode, t_count, count_card_bias = _ensure_head1b_tune_calibration(
            model=base_model,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
            force_calibrate=False,
            max_items=args.max_items,
        )
        if args.arm == "ensemble_08b":
            from scry.models.ensemble import ScryMultiPermEnsemblePredictor

            k_by_d = {20: args.k_ens_d20, 50: args.k_ens_d50, 100: args.k_ens_d100}
            predictor = ScryMultiPermEnsemblePredictor(base_model, k_ens_by_depth=k_by_d, seed=42)
            card_bias_for_decode = None
        else:
            predictor = base_model

    if args.enrich_map_modes:
        if is_external or getattr(predictor, "set_head", None) is None:
            raise ValueError(f"--enrich-map-modes requires a Scry-V2 / ensemble arm with Head 1B (got {args.arm})")
        base_cb_for_map = (
            card_bias_for_decode
            if card_bias_for_decode is not None
            else getattr(predictor, "set_card_bias", [0.0, 0.0, 0.0, 0.0])
        )
        use_flex_50 = bool(getattr(getattr(predictor, "config", None), "order_mode", "") == "cand_bi_fullattn")

        def _fit_and_persist_map_cal(
            pred_model: Any,
            depth: int,
            tune_items: Sequence[Dict[str, Any]],
            use_flex_d: bool,
        ) -> Dict[str, Any]:
            assert_pool_v2_locks(tune_items, context=f"enrich_map_tune:d{depth}")
            eff_bs = 8 if depth >= 50 else 16
            qs = [str(it["question"]) for it in tune_items]
            cs = [[str(c["formatted"]) for c in it["candidates"]] for it in tune_items]
            preds = _call_predict_pool_batch(pred_model, qs, cs, use_flex=use_flex_d, batch_size=eff_bs, decode_spans=False)
            mcal = fit_head1b_map_prior_debiasing_on_tune(tune_items, preds, set_card_bias=base_cb_for_map)
            cal_p = args.output_dir / f"closure_tune_cal_d{depth}.json"
            cal_obj = json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.is_file() else {
                "calibration_split": "musique_dev_tune" if depth == 20 else "musique_dev_tune_d50",
                "n_tune_items": len(tune_items),
            }
            cal_obj.update(mcal)
            _write_json(cal_p, cal_obj)
            print(
                f"  [MAP Cal | {args.arm} | d={depth}] tau_prior={mcal.get('tau_prior')} "
                f"tune_map_ex={mcal.get('tune_map_exact_set_pct')}% "
                f"tune_map_deb_ex={mcal.get('tune_map_debiased_exact_set_pct')}% -> {cal_p}",
                flush=True,
            )
            return mcal

        def _enrich_eval_json(
            pred_model: Any,
            json_path: Path,
            pool_items: Sequence[Dict[str, Any]],
            use_flex_d: bool,
            mcal: Dict[str, Any],
        ) -> None:
            if not json_path.is_file():
                print(f"  [Enrich Skip Missing] {json_path}", flush=True)
                return
            assert_pool_v2_locks(pool_items, context=f"enrich_map_eval:{json_path.name}")
            existing = json.loads(json_path.read_text(encoding="utf-8"))
            ex_items = existing.get("items") or []
            if len(ex_items) != len(pool_items):
                raise RuntimeError(f"Item count mismatch in {json_path}: {len(ex_items)} vs {len(pool_items)}")
            item_by_id = {str(it["item_id"]): it for it in pool_items}
            ordered_pool = [item_by_id[str(r["item_id"])] for r in ex_items]
            eff_bs = 8 if len(ordered_pool[0]["candidates"]) >= 50 else 16
            qs = [str(it["question"]) for it in ordered_pool]
            cs = [[str(c["formatted"]) for c in it["candidates"]] for it in ordered_pool]
            preds = _call_predict_pool_batch(pred_model, qs, cs, use_flex=use_flex_d, batch_size=eff_bs, decode_spans=False)
            mcb = mcal.get("map_card_bias")
            d_cb = mcal.get("map_card_bias_delta")
            set_head = getattr(pred_model, "set_head", None)
            has_cb_buf = bool(set_head is not None and hasattr(set_head, "set_card_bias"))

            for rec, it, pred in zip(ex_items, ordered_pool, preds):
                gold = [int(x) for x in it["gold_indices"]]
                g_set = set(gold)
                k_gold = max(1, len(gold))
                modes = _extract_modes_from_pred(
                    pred,
                    k_gold=k_gold,
                    tau_sel=tau_sel,
                    t_set=t_set,
                    card_bias_for_decode=card_bias_for_decode,
                    t_count=t_count,
                    count_card_bias=count_card_bias,
                    model_has_cb_buf=has_cb_buf,
                    map_card_bias=mcb,
                    map_card_bias_delta=d_cb,
                )
                for mk in ("head1b_map", "head1b_map_debiased"):
                    sel = modes[mk]
                    s_set = set(sel)
                    rec[f"sel_{mk}"] = sel
                    rec[f"chain_{mk}"] = int(g_set.issubset(s_set))
                    rec[f"exact_{mk}"] = int(s_set == g_set)
                    rec[f"f1_{mk}"] = round(_passage_f1(sel, gold), 6)
                    rec[f"k_{mk}"] = len(s_set)

            def _agg_map(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                out_m: Dict[str, Any] = {}
                for mk in ("head1b_map", "head1b_map_debiased"):
                    out_m[mk] = {
                        "chain_pct": round(100.0 * float(np.mean([r[f"chain_{mk}"] for r in sub])), 3),
                        "exact_set_pct": round(100.0 * float(np.mean([r[f"exact_{mk}"] for r in sub])), 3),
                        "f1_pct": round(100.0 * float(np.mean([r[f"f1_{mk}"] for r in sub])), 3),
                        "mean_k": round(float(np.mean([r[f"k_{mk}"] for r in sub])), 3),
                    }
                return out_m

            summ = existing.setdefault("summary", {})
            if "all" in summ and ex_items:
                summ["all"].update(_agg_map(ex_items))
            for k_sub, pred_fn in (
                ("2_hop", lambda r: int(r.get("n_hops", 0)) == 2),
                ("3_4_hop", lambda r: int(r.get("n_hops", 0)) >= 3),
                ("comparison", lambda r: r.get("question_type") == "comparison"),
                ("bridge_comparison", lambda r: r.get("question_type") == "bridge_comparison"),
            ):
                sub_rows = [r for r in ex_items if pred_fn(r)]
                if sub_rows and k_sub in summ:
                    summ[k_sub].update(_agg_map(sub_rows))
            existing["tau_prior"] = mcal.get("tau_prior")
            existing["map_card_bias"] = mcb
            _write_json(json_path, existing)
            all_s = summ.get("all") or {}
            print(
                f"  [Enriched MAP | {args.arm} | {json_path.name}] "
                f"map_ex={(all_s.get('head1b_map') or {}).get('exact_set_pct')}% "
                f"map_deb_ex={(all_s.get('head1b_map_debiased') or {}).get('exact_set_pct')}%",
                flush=True,
            )

        tune20 = load_musique_dev_tune_pools(seed=42, target_k=20)
        if args.max_items is not None:
            tune20 = tune20[: args.max_items]
        mcal20 = _fit_and_persist_map_cal(predictor, 20, tune20, use_flex_d=False)

        tune50 = load_musique_dev_long_pools(target_k=50, split="tune", seed=42)
        if args.max_items is not None:
            tune50 = tune50[: args.max_items]
        mcal50 = _fit_and_persist_map_cal(predictor, 50, tune50, use_flex_d=use_flex_50)

        ev20 = load_musique_dev_eval_pools(seed=42, target_k=20)
        ev50 = load_musique_dev_long_pools(target_k=50, split="eval", seed=42)
        vc20 = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
        if args.max_items is not None:
            ev20, ev50, vc20 = ev20[: args.max_items], ev50[: args.max_items], vc20[: args.max_items]
        _enrich_eval_json(predictor, args.output_dir / "musique_dev_eval_d20.json", ev20, use_flex_d=False, mcal=mcal20)
        _enrich_eval_json(predictor, args.output_dir / "musique_dev_eval_d50.json", ev50, use_flex_d=use_flex_50, mcal=mcal50)
        _enrich_eval_json(predictor, args.output_dir / "2wiki_varcard_dev_d20.json", vc20, use_flex_d=False, mcal=mcal20)
        return

    need_d20_cal = run_msq_tune or run_msq_d20 or run_w2_d20 or run_vc_d20 or run_oc_w2 or run_oc_vc or run_oc_msq or run_oc_msq_tune
    has_1b_arm = (not is_external) and (getattr(predictor, "set_head", None) is not None)
    if need_d20_cal:
        tune_d20 = load_musique_dev_tune_pools(seed=42, target_k=20)
        if args.max_items is not None:
            tune_d20 = tune_d20[: args.max_items]
        cal_p20 = args.output_dir / "closure_tune_cal_d20.json"
        if is_qtransfer and not cal_p20.is_file():
            shared_j = closure_root / "jina_v3_5" / "closure_tune_cal_d20.json"
            if shared_j.is_file():
                cal_p20 = shared_j
        cached_20 = json.loads(cal_p20.read_text(encoding="utf-8")) if cal_p20.is_file() else None
        cached_20_ok = (
            (not run_msq_tune)
            and cached_20 is not None
            and int(cached_20.get("n_tune_items", -1)) == len(tune_d20)
            and ((not has_1b_arm) or ("tau_prior" in cached_20 and "map_card_bias" in cached_20))
        )
        if cached_20_ok:
            assert cached_20 is not None
            tau_f1_d20 = cached_20
            if not is_external and "tau_sel_1e5" in tau_f1_d20:
                tau_sel = float(tau_f1_d20["tau_sel_1e5"])
        else:
            t_res20 = _eval_closed_pool_closure(
                predictor,
                tune_d20,
                "musique_dev_tune_d20",
                args.arm,
                tau_sel,
                t_set,
                args.output_dir / "musique_dev_tune_d20.json",
                use_flex=False,
                eval_directional=run_msq_tune,
                card_bias_for_decode=card_bias_for_decode,
                t_count=t_count,
                count_card_bias=count_card_bias,
                skip_existing=args.skip_existing,
                fit_map_prior=has_1b_arm,
            )
            tau_f1_d20 = fit_external_tau_f1_on_tune(t_res20["items"])
            if not is_external:
                tau_sel = _fit_tau_sel_on_tune_records(t_res20["items"])
                tau_f1_d20["tau_sel_1e5"] = tau_sel
            if t_res20.get("fitted_map_cal"):
                tau_f1_d20.update(t_res20["fitted_map_cal"])
            tau_f1_d20["calibration_split"] = "musique_dev_tune"
            tau_f1_d20["n_tune_items"] = len(tune_d20)
            _write_json(args.output_dir / "closure_tune_cal_d20.json", tau_f1_d20)

    use_panel200_d50 = bool(args.d50_panel200 or (args.arm == "reasonrank_7b"))
    if run_msq_d50 and not use_panel200_d50:
        tune_d50 = load_musique_dev_long_pools(target_k=50, split="tune", seed=42)
        if args.max_items is not None:
            tune_d50 = tune_d50[: args.max_items]
        cal_p50 = args.output_dir / "closure_tune_cal_d50.json"
        cached_50 = json.loads(cal_p50.read_text(encoding="utf-8")) if cal_p50.is_file() else None
        cached_50_ok = (
            cached_50 is not None
            and int(cached_50.get("n_tune_items", -1)) == len(tune_d50)
            and ((not has_1b_arm) or ("tau_prior" in cached_50 and "map_card_bias" in cached_50))
        )
        if cached_50_ok:
            assert cached_50 is not None
            tau_f1_d50 = cached_50
        else:
            use_flex_50 = bool(
                (not is_external)
                and getattr(getattr(predictor, "config", None), "order_mode", "") == "cand_bi_fullattn"
            )
            t_res50 = _eval_closed_pool_closure(
                predictor,
                tune_d50,
                "musique_dev_tune_d50",
                args.arm,
                tau_sel,
                t_set,
                args.output_dir / "musique_dev_tune_d50.json",
                use_flex=use_flex_50,
                card_bias_for_decode=card_bias_for_decode,
                t_count=t_count,
                count_card_bias=count_card_bias,
                skip_existing=args.skip_existing,
                fit_map_prior=has_1b_arm,
            )
            tau_f1_d50 = fit_external_tau_f1_on_tune(t_res50["items"])
            if not is_external:
                tau_f1_d50["tau_sel_1e5"] = _fit_tau_sel_on_tune_records(t_res50["items"])
            if t_res50.get("fitted_map_cal"):
                tau_f1_d50.update(t_res50["fitted_map_cal"])
            tau_f1_d50["calibration_split"] = "musique_dev_tune_d50"
            tau_f1_d50["n_tune_items"] = len(tune_d50)
            _write_json(cal_p50, tau_f1_d50)

    t24_d20 = tau_f1_d20.get("tau_f1_ext_clamped_2_4")
    t14_d20 = tau_f1_d20.get("tau_f1_ext_clamped_1_4")
    t24_d50 = tau_f1_d50.get("tau_f1_ext_clamped_2_4", t24_d20)
    t14_d50 = tau_f1_d50.get("tau_f1_ext_clamped_1_4", t14_d20)
    tau_sel_d50 = float(tau_f1_d50.get("tau_sel_1e5", tau_sel))
    map_cb_d20 = tau_f1_d20.get("map_card_bias")
    map_delta_d20 = tau_f1_d20.get("map_card_bias_delta")
    map_cb_d50 = tau_f1_d50.get("map_card_bias", map_cb_d20)
    map_delta_d50 = tau_f1_d50.get("map_card_bias_delta", map_delta_d20)
    use_flex_long = bool(
        (not is_external)
        and getattr(getattr(predictor, "config", None), "order_mode", "") == "cand_bi_fullattn"
    )

    if run_msq_d20:
        ev20 = load_musique_dev_eval_pools(seed=42, target_k=20)
        if args.max_items is not None:
            ev20 = ev20[: args.max_items]
        _eval_closed_pool_closure(
            predictor,
            ev20,
            "musique_dev_eval_d20",
            args.arm,
            tau_sel,
            t_set,
            args.output_dir / "musique_dev_eval_d20.json",
            use_flex=False,
            eval_directional=(args.arm != "reasonrank_7b"),
            card_bias_for_decode=card_bias_for_decode,
            t_count=t_count,
            count_card_bias=count_card_bias,
            tau_f1_2_4=t24_d20,
            tau_f1_1_4=t14_d20,
            skip_existing=args.skip_existing,
            map_card_bias=map_cb_d20,
            map_card_bias_delta=map_delta_d20,
        )

    if run_msq_d50:
        if use_panel200_d50:
            ev50 = load_musique_dev_eval_latency_panel(target_k=50, n_2hop=100, n_34hop=100, seed=42)
            d50_name = "musique_dev_eval_d50_panel200"
            d50_path = args.output_dir / "musique_dev_eval_d50_panel200.json"
        else:
            ev50 = load_musique_dev_long_pools(target_k=50, split="eval", seed=42)
            d50_name = "musique_dev_eval_d50"
            d50_path = args.output_dir / "musique_dev_eval_d50.json"
        if args.max_items is not None:
            ev50 = ev50[: args.max_items]
        _eval_closed_pool_closure(
            predictor,
            ev50,
            d50_name,
            args.arm,
            tau_sel_d50,
            t_set,
            d50_path,
            use_flex=use_flex_long,
            eval_directional=False,
            card_bias_for_decode=card_bias_for_decode,
            t_count=t_count,
            count_card_bias=count_card_bias,
            tau_f1_2_4=t24_d50,
            tau_f1_1_4=t14_d50,
            skip_existing=args.skip_existing,
            map_card_bias=map_cb_d50,
            map_card_bias_delta=map_delta_d50,
        )

    if run_w2_d20:
        w2_items = load_2wiki_dev_500_1500(seed=42, target_k=20)
        if args.max_items is not None:
            w2_items = w2_items[: args.max_items]
        _eval_closed_pool_closure(
            predictor,
            w2_items,
            "2wiki_dev_d20",
            args.arm,
            tau_sel,
            t_set,
            args.output_dir / "2wiki_dev_d20.json",
            use_flex=False,
            eval_directional=(args.arm != "reasonrank_7b"),
            card_bias_for_decode=card_bias_for_decode,
            t_count=t_count,
            count_card_bias=count_card_bias,
            tau_f1_2_4=t24_d20,
            tau_f1_1_4=t14_d20,
            skip_existing=args.skip_existing,
            map_card_bias=map_cb_d20,
            map_card_bias_delta=map_delta_d20,
        )

    if run_vc_d20:
        vc_items = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
        if args.max_items is not None:
            vc_items = vc_items[: args.max_items]
        _eval_closed_pool_closure(
            predictor,
            vc_items,
            "2wiki_varcard_dev_d20",
            args.arm,
            tau_sel,
            t_set,
            args.output_dir / "2wiki_varcard_dev_d20.json",
            use_flex=False,
            eval_directional=False,
            card_bias_for_decode=card_bias_for_decode,
            t_count=t_count,
            count_card_bias=count_card_bias,
            tau_f1_2_4=t24_d20,
            tau_f1_1_4=t14_d20,
            skip_existing=args.skip_existing,
            map_card_bias=map_cb_d20,
            map_card_bias_delta=map_delta_d20,
        )

    oc_policies, ans_varcard_policies = _policies_for_arm(args.arm)
    ans_varcard_targets: List[Tuple[str, str, int, str, List[Dict[str, Any]], List[Dict[str, Any]], List[str]]] = []

    bge_enc: Optional[Any] = None
    if ("bge_m3" in args.retrievers) and (run_oc_w2 or run_oc_vc or run_oc_msq or run_oc_msq_tune):
        from scry.eval.baselines import BGEM3PoolPredictor

        bge_enc = BGEM3PoolPredictor(device=args.device, dtype=torch.bfloat16, max_length=256)

    def _make_retriever_and_top50(ds_key: str, bank_pkg: Dict[str, Any], ret_kind: str) -> Tuple[Any, Dict[str, List[int]]]:
        if ret_kind == "bm25":
            bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)
            if ds_key == "2wiki_dev":
                fs = build_or_load_2wiki_dev_bm25_top50(pkg=bank_pkg, bm25=bm25)
            elif ds_key == "2wiki_varcard_dev":
                fs = build_or_load_2wiki_varcard_dev_bm25_top50(pkg=bank_pkg, bm25=bm25)
            elif ds_key == "musique_dev":
                fs = build_or_load_musique_bm25_top50(pkg=bank_pkg, bm25=bm25)
            else:
                raise ValueError(ds_key)
            return bm25, {str(iid): list(row) for iid, row in zip(fs["item_ids"], fs["top50_ids"])}

        assert bge_enc is not None
        emb_npy, _ = get_v2_bge_bank_paths(ds_key)
        fs = load_bge_top50_cache(ds_key, expected_bank_size=len(bank_pkg["bank_passages"]))
        dense_ret = DenseBGEM3Retriever(embeddings_path=emb_npy, encoder=bge_enc, device=args.device)
        return dense_ret, {str(iid): list(row) for iid, row in zip(fs["item_ids"], fs["top50_ids"])}

    if run_oc_w2:
        bank_w2 = load_2wiki_dev_open_corpus_bank()
        meta_w2 = get_2wiki_dev_slice(bank_w2, start=500, end=1500)
        if args.max_items is not None:
            meta_w2 = meta_w2[: args.max_items]
        idf_w2 = FastSparseBM25(bank_w2["bank_passages"], verbose=False)
        for ret_kind in args.retrievers:
            out_p = args.output_dir / f"oc_2wiki_dev_{ret_kind}_t2.json"
            if args.skip_existing and _is_valid_oc_cache(out_p, len(meta_w2), (2,), oc_policies) is not None:
                continue
            if ret_kind == "bm25":
                fs = build_or_load_2wiki_dev_bm25_top50(pkg=bank_w2, bm25=idf_w2)
                ret_obj: Any = idf_w2
                top50_map = {str(iid): list(row) for iid, row in zip(fs["item_ids"], fs["top50_ids"])}
            else:
                ret_obj, top50_map = _make_retriever_and_top50("2wiki_dev", bank_w2, ret_kind)
            run_frontier_open_corpus(
                predictor=predictor,
                bank_pkg=bank_w2,
                retriever=ret_obj,
                top50_by_id=top50_map,
                meta_items=meta_w2,
                dataset_name="2wiki_dev",
                policies=oc_policies,
                report_rounds=(2,),
                tau_sel=tau_sel,
                tau_stop=tau_stop,
                t_set=t_set,
                card_bias=card_bias_for_decode,
                tau_f1_2_4=t24_d20,
                tau_f1_1_4=t14_d20,
                idf_bm25=idf_w2,
                save_path=out_p,
            )
            if ret_kind != "bm25":
                del ret_obj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if run_oc_vc:
        bank_vc = load_2wiki_varcard_dev_open_corpus_bank()
        meta_vc = list(bank_vc["meta"])[: args.max_items] if args.max_items is not None else list(bank_vc["meta"])
        idf_vc = None if is_qtransfer else FastSparseBM25(bank_vc["bank_passages"], verbose=False)
        for ret_kind in args.retrievers:
            out_p = args.output_dir / f"oc_2wiki_varcard_{ret_kind}_t2_t3.json"
            cached_oc = _is_valid_oc_cache(out_p, len(meta_vc), (2, 3), oc_policies) if args.skip_existing else None
            if cached_oc is not None:
                res = cached_oc
            elif is_qtransfer:
                res = _run_jina_qtransfer_on_scry4b_pools(
                    predictor=predictor,
                    scry4b_oc_json=args.scry4b_oc_dir / f"oc_2wiki_varcard_{ret_kind}_t2_t3.json",
                    bank_pkg=bank_vc,
                    meta_vc=meta_vc,
                    ret_kind=ret_kind,
                    tau_f1_2_4=float(0.5 if t24_d20 is None else t24_d20),
                    out_path=out_p,
                )
            else:
                if ret_kind == "bm25":
                    fs = build_or_load_2wiki_varcard_dev_bm25_top50(pkg=bank_vc, bm25=idf_vc)
                    ret_obj = idf_vc
                    top50_map = {str(iid): list(row) for iid, row in zip(fs["item_ids"], fs["top50_ids"])}
                else:
                    ret_obj, top50_map = _make_retriever_and_top50("2wiki_varcard_dev", bank_vc, ret_kind)
                res = run_frontier_open_corpus(
                    predictor=predictor,
                    bank_pkg=bank_vc,
                    retriever=ret_obj,
                    top50_by_id=top50_map,
                    meta_items=meta_vc,
                    dataset_name="2wiki_varcard_dev",
                    policies=oc_policies,
                    report_rounds=(2, 3),
                    tau_sel=tau_sel,
                    tau_stop=tau_stop,
                    t_set=t_set,
                    card_bias=card_bias_for_decode,
                    tau_f1_2_4=t24_d20,
                    tau_f1_1_4=t14_d20,
                    idf_bm25=idf_vc,
                    save_path=out_p,
                )
                if ret_kind != "bm25":
                    del ret_obj
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            for r_num in (2, 3):
                r_key = f"t{r_num}"
                r_items_map = (res.get("items_by_round") or {}).get(r_key) or {}
                for pol in ans_varcard_policies:
                    if pol in r_items_map:
                        ans_varcard_targets.append(
                            (ret_kind, f"varcard_{ret_kind}_t{r_num}_{pol}", r_num, pol, meta_vc, r_items_map[pol], bank_vc["bank_passages"])
                        )

    if run_oc_msq or run_oc_msq_tune:
        bank_msq = load_musique_open_corpus_bank()
        idf_msq = FastSparseBM25(bank_msq["bank_passages"], verbose=False)
        msq_splits: List[Tuple[str, str]] = []
        if run_oc_msq_tune:
            msq_splits.append(("musique_dev_tune", "oc_musique_tune"))
        if run_oc_msq:
            msq_splits.append(("musique_dev_eval", "oc_musique_eval"))
        for ret_kind in args.retrievers:
            pending_splits: List[Tuple[str, Path, List[Dict[str, Any]]]] = []
            for split_name, file_prefix in msq_splits:
                meta_sub = [m for m in bank_msq["meta"] if m.get("v2_split") == split_name]
                if args.max_items is not None:
                    meta_sub = meta_sub[: args.max_items]
                out_p = args.output_dir / f"{file_prefix}_{ret_kind}_t3_t4.json"
                if args.skip_existing and _is_valid_oc_cache(out_p, len(meta_sub), (3, 4), oc_policies) is not None:
                    continue
                pending_splits.append((split_name, out_p, meta_sub))
            if not pending_splits:
                continue
            if ret_kind == "bm25":
                fs = build_or_load_musique_bm25_top50(pkg=bank_msq, bm25=idf_msq)
                ret_obj = idf_msq
                top50_map = {str(iid): list(row) for iid, row in zip(fs["item_ids"], fs["top50_ids"])}
            else:
                ret_obj, top50_map = _make_retriever_and_top50("musique_dev", bank_msq, ret_kind)
            for split_name, out_p, meta_sub in pending_splits:
                run_frontier_open_corpus(
                    predictor=predictor,
                    bank_pkg=bank_msq,
                    retriever=ret_obj,
                    top50_by_id=top50_map,
                    meta_items=meta_sub,
                    dataset_name=split_name,
                    policies=oc_policies,
                    report_rounds=(3, 4),
                    tau_sel=tau_sel,
                    tau_stop=tau_stop,
                    t_set=t_set,
                    card_bias=card_bias_for_decode,
                    tau_f1_2_4=t24_d20,
                    tau_f1_1_4=t14_d20,
                    idf_bm25=idf_msq,
                    save_path=out_p,
                )
            if ret_kind != "bm25":
                del ret_obj
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if bge_enc is not None:
        del bge_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.bench_latency:
        _bench_closure_solo_latency(
            predictor=predictor,
            arm_kind=args.arm,
            save_path=args.output_dir / "latency_closure_solo.json",
            tau_sel=tau_sel,
            t_set=t_set,
            card_bias_for_decode=card_bias_for_decode,
            t_count=t_count,
            count_card_bias=count_card_bias,
            require_600w=(not args.allow_non_600w),
            max_items=args.max_items,
            device=args.device,
        )

    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if (not args.skip_answerer) and ans_varcard_targets:
        pending_ans = [
            t for t in ans_varcard_targets
            if not (args.skip_existing and _is_valid_ans_cache(args.output_dir / f"ans_4b_{t[1]}.json", len(t[4])))
        ]
        if pending_ans:
            dev = torch.device(args.device)
            ans_model, ans_tok = load_frozen_answerer(args.answerer_model_id, device=dev, dtype=torch.bfloat16)
            for ret_kind, tag_name, r_num, pol, meta_vc, recs, bp_list in pending_ans:
                qs = [str(m["question"]) for m in meta_vc]
                als = [list(m.get("aliases") or [m["answer"]]) for m in meta_vc]
                passages = [[bp_list[int(pid)] for pid in r["selected_pids"]] for r in recs]
                arows = evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id=args.answerer_model_id,
                    questions=qs,
                    aliases_list=als,
                    selected_passages_list=passages,
                    device=dev,
                    batch_size=args.answerer_batch_size,
                    use_memo=True,
                    persist_memo=True,
                )
                out_items = [
                    {
                        "item_id": str(r["item_id"]),
                        "question_type": str(r["question_type"]),
                        "n_hops": int(r["n_hops"]),
                        "chain_hit": int(r["chain_hit"]),
                        "exact_set_em": int(r["exact_set_em"]),
                        "passage_f1": float(r["passage_f1"]),
                        "selected_pids": list(r["selected_pids"]),
                        **ar,
                    }
                    for r, ar in zip(recs, arows)
                ]
                _write_json(
                    args.output_dir / f"ans_4b_{tag_name}.json",
                    {
                        "arm": args.arm,
                        "dataset": tag_name,
                        "retriever": ret_kind,
                        "round": r_num,
                        "policy": pol,
                        "answerer_model_id": args.answerer_model_id,
                        "summary": _summarize_varcard_ans(out_items),
                        "items": out_items,
                    },
                )
            del ans_model, ans_tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _write_json(args.output_dir / "closure_lock_receipt.json", {"v2_lock_hygiene": get_v2_lock_hygiene_summary()})
    print(f"[Closure Eval Complete | {args.arm}] -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
