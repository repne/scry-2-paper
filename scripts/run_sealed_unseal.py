#!/usr/bin/env python3
"""Scry-V2 Sealed sealed_v2_2wiki_varcard (N = 3,000) Unseal Evaluator & Dev Parity Dry-Run / Rehearsal.

Supports three separated modes:
  1. --dry-run-dev (fast aggregation/CI parity verification mode, 0 sealed hits):
     - Verifies PRE_UNSEAL_MANIFEST.json via verify_v2_unseal_lock(..., write_receipt=False)
       (with --require-clean-git enforcing git status --porcelain == "").
     - Does not read sealed_v2_2wiki_varcard, reserve_half2, or SWE-bench_Verified \\ Lite,
       and never writes results/v2_unseal/v2_unseal_receipt.json.
     - Executes the exact unified evaluation/aggregation/per-seed-mean±SD/10,000-bootstrap-CI/report
       pipeline on 2wiki_varcard_dev (N=1,000), writes outputs to /tmp/v2_unseal_dry_run_dev/,
       and—when a reference summary JSON is provided via --reference-summary (or present at
       <closure_dir>/v2_closure_summary.json)—checks 0.000 pp reproduction (abs(diff) <= 1e-6)
       across Co-Primary 1, Co-Primary 2 (T=2), secondary diagnostics, and all comparators.
  2. --rehearse-dev (live GPU end-to-end inference rehearsal on 2wiki_varcard_dev[:32], 0 sealed hits):
     - Exercises the exact live model-loading, calibration-loading (T_set, set_card_bias, map_card_bias,
       tau_f1_ext), _eval_closed_pool_closure, run_frontier_open_corpus (bge_m3 T=2,3),
       _run_jina_qtransfer_on_scry4b_pools, and secondary Qwen3.5-4B reader loop on the first N=32 items
       of 2wiki_varcard_dev across scry_v2_08b_seed42, scry_v1_rebal_08b_seed42, jina_v3_5, and
       jina_v3_5_scry4b_qtransfer, writing to /tmp/v2_unseal_rehearse_dev/ (write_receipt=False)
       and hard-asserting exact per-item output parity (selected sets / chain_hit / exact_set_em) against
       stored results/v2_closure/ dev JSONs.
  3. --live-unseal --confirm-unseal-sealed-varcard (one-shot sealed evaluation mode):
     - Unconditionally enforces git status --porcelain == "" (filtering only results/v2_unseal/),
       verifies all 15+2 checkpoints & calibration JSON hashes against PRE_UNSEAL_MANIFEST.json
       (with --verify-runner-code optionally checking the legacy pre-packaging runner paths, and
       recording runner_code_verified_on_disk + packaged_runner_code_sha256 honestly in the receipt),
       writes results/v2_unseal/v2_unseal_receipt.json, reuses cached exact-string BGE-M3 embeddings
       on CPU, dispatches controller arms across dual GPUs (--devices cuda:0,cuda:1), and runs locked
       zero-sealed-calibration evaluation on sealed_v2_2wiki_varcard (N=3,000).
     - Checks for 0 hits on reserve_half2 (764c8d83) and SWE-bench_Verified \\ Lite (29fa3bfa).
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.config import get_ckpt_dir, get_pre_unseal_dir, to_portable_path
from scry.data.bm25 import FastSparseBM25
from scry.data.open_corpus import (
    DenseBGEM3Index,
    DenseBGEM3Retriever,
    get_data_cache_dir,
    get_v2_bge_bank_paths,
    load_2wiki_varcard_dev_open_corpus_bank,
    load_bge_top50_cache,
    save_first_stage_cache,
)
from scry.data.pools import load_2wiki_varcard_dev_pools
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.data.v2_unseal import (
    DEFAULT_UNSEAL_RECEIPT,
    V2UnsealError,
    assert_permanent_sealed_locks,
    build_pre_unseal_manifest,
    resolve_packaged_calibration_path,
    resolve_packaged_checkpoint_dir,
    sha256_file,
    unseal_v2_sealed_varcard_d20_pools,
    unseal_v2_sealed_varcard_open_corpus_bank,
    verify_v2_unseal_lock,
)
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.metrics import paired_binary_noninferiority
from scry.eval.sota_rerankers import EXTERNAL_SOTA_ARMS, build_external_reranker
from scry.config import write_json as _write_json
from scry.eval.v2_eval import paired_item_mean_ci, run_frontier_open_corpus
from scripts.eval_closed_and_open import (
    _summarize_varcard_ans,
    _eval_closed_pool_closure,
    _is_valid_ans_cache,
    _is_valid_oc_cache,
    _policies_for_arm,
    _run_jina_qtransfer_on_scry4b_pools,
)

OC_POLICIES_ALL: Tuple[str, ...] = (
    "always_head1b_f1",
    "always_head1b_f2",
    "head1a_tau_f1",
    "v1_tau_f1",
    "v1_tau_sel",
    "tau_f1_ext",
    "top4",
)

_SCRY_HEAD1A_ARMS = frozenset(
    {
        "scry_v2_4b",
        "scry_v2_08b",
        "ensemble_08b",
        "ablation_fp32_master_v2_08b",
        "scry_v1_4b",
        "scry_v1_rebal_08b",
        "scry_v1_pub_08b",
    }
)


def _arm_specs(base_dir: Path) -> List[Tuple[str, str, str, str, List[Path]]]:
    """Canonical arm specification for VarCard closed-pool, open-corpus, and reader aggregation."""
    return [
        (
            "scry_v2_4b",
            "Scry-v2-4B (rebal)",
            "head1b_k_gold",
            "head1b_f1",
            [base_dir / "scry_v2_4b_seed42", base_dir / "scry_v2_4b_seed43", base_dir / "scry_v2_4b_seed44"],
        ),
        (
            "scry_v1_4b",
            "Scry-v1-4B (V1_REBAL)",
            "head1a_k_gold",
            "head1a_tau_f1",
            [base_dir / "scry_v1_4b_seed42", base_dir / "scry_v1_4b_seed43", base_dir / "scry_v1_4b_seed44"],
        ),
        (
            "scry_v2_08b",
            "Scry-v2-0.8B (rebal)",
            "head1b_k_gold",
            "head1b_f1",
            [base_dir / "scry_v2_08b_seed42", base_dir / "scry_v2_08b_seed43", base_dir / "scry_v2_08b_seed44"],
        ),
        (
            "ablation_fp32_master_v2_08b",
            "Ablation FP32-Master Scry-v2-0.8B (Seed 42)",
            "head1b_k_gold",
            "head1b_f1",
            [base_dir / "ablation_fp32_master_v2_08b_seed42"],
        ),
        (
            "scry_v1_rebal_08b",
            "Scry-v1-0.8B (V1_REBAL sched-matched)",
            "head1a_k_gold",
            "head1a_tau_f1",
            [base_dir / "scry_v1_rebal_08b_seed42", base_dir / "scry_v1_rebal_08b_seed43", base_dir / "scry_v1_rebal_08b_seed44"],
        ),
        (
            "scry_v1_pub_08b",
            "Scry-v1-0.8B (Stage-1 Pub 5e8b4453)",
            "head1a_k_gold",
            "head1a_tau_f1",
            [base_dir / "scry_v1_pub_08b_seed42", base_dir / "scry_v1_pub_08b_seed43", base_dir / "scry_v1_pub_08b_seed44"],
        ),
        (
            "ensemble_08b",
            "Ensemble-0.8B (Equal-Lat K=3/4/4)",
            "head1b_k_gold",
            "head1b_f1",
            [base_dir / "ensemble_08b_seed42"],
        ),
        ("jina_v3_5", "jina-reranker-v3.5 (0.6B)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "jina_v3_5"]),
        (
            "jina_v3_5_scry4b_qtransfer",
            "jina-reranker-v3.5 (Query-Transfer from Scry-v2-4B)",
            "head1a_k_gold",
            "tau_f1_ext_2_4",
            [base_dir / "jina_v3_5_scry4b_qtransfer"],
        ),
        ("jina_v3", "jina-reranker-v3 (0.6B)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "jina_v3"]),
        ("qrranker_4b", "QRRanker-4B (EMNLP 2026)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "qrranker_4b"]),
        (
            "qwen3_reranker_4b",
            "Qwen3-Reranker-4B (4B)",
            "head1a_k_gold",
            "tau_f1_ext_2_4",
            [base_dir / "qwen3_reranker_4b"],
        ),
        ("bge_v2_m3", "bge-reranker-v2-m3 (568M)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "bge_v2_m3"]),
        ("blockrank_7b", "BlockRank-7B (NeurIPS 2025)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "blockrank_7b"]),
        ("reasonrank_7b", "ReasonRank-7B (ACL 2026)", "head1a_k_gold", "tau_f1_ext_2_4", [base_dir / "reasonrank_7b"]),
    ]


def _canonical_union_ids(
    maps_by_arm: Dict[str, List[Dict[str, Dict[str, Any]]]],
    priority_arms: Sequence[str] = ("scry_v2_4b", "scry_v2_08b", "jina_v3_5", "qrranker_4b"),
) -> List[str]:
    all_maps: List[Dict[str, Dict[str, Any]]] = []
    for ak in priority_arms:
        if ak in maps_by_arm:
            all_maps.extend(maps_by_arm[ak])
    for ak, mlist in maps_by_arm.items():
        if ak not in priority_arms:
            all_maps.extend(mlist)
    if not all_maps:
        return []
    largest = max(all_maps, key=len)
    seen = set(largest.keys())
    ordered = list(largest.keys())
    for m in all_maps:
        for iid in m.keys():
            if iid not in seen:
                seen.add(iid)
                ordered.append(iid)
    return ordered


def _extract_matrix(
    seed_maps: Sequence[Dict[str, Dict[str, Any]]],
    item_ids: Sequence[str],
    field: str,
) -> List[List[float]]:
    return [[float(m[iid][field]) for iid in item_ids] for m in seed_maps]


def _multi_seed_stats(
    seed_maps: Sequence[Dict[str, Dict[str, Any]]],
    item_ids: Sequence[str],
    field: str,
    scale: float = 100.0,
) -> Optional[Dict[str, Any]]:
    if not seed_maps or not item_ids:
        return None
    if any(field not in m[item_ids[0]] for m in seed_maps):
        return None
    mat = _extract_matrix(seed_maps, item_ids, field)
    raw_vals = [scale * float(np.mean(row)) for row in mat]
    mean_v = round(float(np.mean(raw_vals)), 3)
    sd_v = round(float(np.std(raw_vals, ddof=1)), 3) if len(raw_vals) > 1 else 0.0
    return {"mean": mean_v, "sd": sd_v, "per_seed": [round(v, 3) for v in raw_vals]}


def _paired_ci(
    ref_maps: Sequence[Dict[str, Dict[str, Any]]],
    cand_maps: Sequence[Dict[str, Dict[str, Any]]],
    item_ids: Sequence[str],
    ref_field: str,
    cand_field: str,
) -> Optional[Dict[str, Any]]:
    if not ref_maps or not cand_maps or not item_ids:
        return None
    if any(ref_field not in m[item_ids[0]] for m in ref_maps) or any(
        cand_field not in m[item_ids[0]] for m in cand_maps
    ):
        return None
    ref_mat = _extract_matrix(ref_maps, item_ids, ref_field)
    cand_mat = _extract_matrix(cand_maps, item_ids, cand_field)
    boot = paired_item_mean_ci(ref_mat, cand_mat, n_boot=10000, seed=20261211)
    out = dict(boot)
    if len(ref_maps) == 1 and len(cand_maps) == 1:
        r_bin = [int(round(x)) for x in ref_mat[0]]
        c_bin = [int(round(x)) for x in cand_mat[0]]
        if set(r_bin).issubset({0, 1}) and set(c_bin).issubset({0, 1}):
            tg = paired_binary_noninferiority(r_bin, c_bin, seed=20261211)
            out["tango_95_ci_pp"] = tg["tango_95_ci_pp"]
            out["tango_superior_95"] = bool(tg["superior_95"])
    return out


def _resolve_matched_comp_exact_field(
    comp_key: str,
    comp_ex: str,
    target_mode: str,
    comp_maps: Sequence[Dict[str, Dict[str, Any]]],
    item_ids: Sequence[str],
) -> Optional[str]:
    if not comp_maps or not item_ids:
        return None
    iid0 = item_ids[0]
    target_field = f"exact_{target_mode}"
    if target_mode in ("head1b_f1", "head1b_f2"):
        if all(bool(m[iid0].get("has_head1b", False)) and target_field in m[iid0] for m in comp_maps):
            return target_field
    elif target_mode == "head1a_tau_f1":
        if comp_key in _SCRY_HEAD1A_ARMS and all(target_field in m[iid0] for m in comp_maps):
            return target_field
    fallback = f"exact_{comp_ex}"
    if all(fallback in m[iid0] for m in comp_maps):
        return fallback
    return None


def _select_oc_comp_policy(comp_key: str, focus_pol: str, avail_pols: Sequence[str]) -> Optional[str]:
    avail = set(avail_pols)
    if not avail:
        return None
    if comp_key in ("scry_v1_4b", "scry_v1_rebal_08b", "scry_v1_pub_08b"):
        if focus_pol == "always_head1b_f2" and "v1_tau_sel" in avail:
            return "v1_tau_sel"
        for cand in ("v1_tau_f1", "v1_tau_sel", "top4"):
            if cand in avail:
                return cand
    if comp_key in ("ensemble_08b", "scry_v2_08b", "scry_v2_4b", "ablation_fp32_master_v2_08b"):
        if focus_pol in avail:
            return focus_pol
        for cand in ("always_head1b_f1", "always_head1b_f2", "head1a_tau_f1", "top4"):
            if cand in avail:
                return cand
    if focus_pol == "always_head1b_f2" and "top4" in avail:
        return "top4"
    for cand in ("tau_f1_ext", "top4"):
        if cand in avail:
            return cand
    return next(iter(avail_pols))


def _fmt(v: Optional[float], suffix: str = "%") -> str:
    return "--" if v is None else f"{float(v):.2f}{suffix}"


def _fmt_mean_sd(st: Optional[Dict[str, Any]], suffix: str = "%") -> str:
    if not st or st.get("mean") is None:
        return "--"
    ps = ", ".join(f"{float(x):.2f}" for x in (st.get("per_seed") or []))
    return f"{float(st['mean']):.2f} ± {float(st.get('sd', 0.0)):.2f}{suffix} ([{ps}])"


def _fmt_ci(ci: Optional[Dict[str, Any]]) -> str:
    if not ci or "diff_pp" not in ci or "boot_95_ci_pp" not in ci:
        return "--"
    lo, hi = ci["boot_95_ci_pp"]
    return f"{ci['diff_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _assert_gfm_equal_pipes(md_text: str) -> None:
    blocks: List[List[str]] = []
    cur: List[str] = []
    for ln in md_text.splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    for blk in blocks:
        counts = [ln.count("|") for ln in blk]
        if len(set(counts)) != 1:
            raise AssertionError(f"Markdown table column count mismatch {counts} in table: {blk[0]}")


def aggregate_varcard_suite_and_render(
    results_dir: Path,
    manifest: Dict[str, Any],
    split_name: str,
    closed_filename: str,
    oc_filename_tpl: str,
    ans_filename_tpl: str,
    bounds_path: Optional[Path],
    out_summary_json: Path,
    out_report_md: Path,
    enforce_dev_v2_locks: bool = True,
) -> Dict[str, Any]:
    """Unified VarCard evaluation aggregator, 10,000-bootstrap CI engine, & GFM report renderer.

    Identical code path used for both --dry-run-dev (2wiki_varcard_dev, N=1,000) and
    live unseal (sealed_v2_2wiki_varcard, N=3,000).
    """
    specs = _arm_specs(results_dir)
    cp1 = manifest["closed_pool_exact_set_primary"]
    cp2 = manifest["open_corpus_sealed_varcard_primary"]
    ex_prim_pol = str(cp2["exact_set_em_primary_policy"])
    ex_sec_pol = str(cp2["exact_set_em_secondary_policy"])
    ch_prim_pol = str(cp2["chain_recall_primary_policy"])

    def _lock_check(items: Sequence[Dict[str, Any]], ctx: str) -> None:
        if enforce_dev_v2_locks:
            assert_pool_v2_locks(items, context=ctx)
        else:
            ids = [str(it.get("item_id", "")) for it in items if it.get("item_id") is not None]
            assert_permanent_sealed_locks(ids, context=ctx)

    closed_maps: Dict[str, List[Dict[str, Dict[str, Any]]]] = {}
    for arm_key, _, _, _, s_dirs in specs:
        maps_s: List[Dict[str, Dict[str, Any]]] = []
        for sd in s_dirs:
            p = sd / closed_filename
            if p.is_file():
                raw = json.loads(p.read_text(encoding="utf-8"))
                items = raw.get("items") or []
                _lock_check(items, f"unseal_agg:closed:{arm_key}:{p}")
                maps_s.append({str(it["item_id"]): it for it in items})
        if maps_s:
            closed_maps[arm_key] = maps_s

    vc_ids = _canonical_union_ids(closed_maps)
    ref_c = next(iter(closed_maps.values()))[0] if closed_maps else {}
    vc_comp = [iid for iid in vc_ids if ref_c[iid].get("question_type") == "comparison"]
    vc_bcomp = [iid for iid in vc_ids if ref_c[iid].get("question_type") == "bridge_comparison"]

    closed_out: Dict[str, Any] = {}
    for arm_key, base_lbl, kg_mode, ex_mode, s_dirs in specs:
        ms = closed_maps.get(arm_key)
        if not ms or not vc_ids:
            continue
        iid0 = vc_ids[0]
        has_1b = bool(ms[0][iid0].get("has_head1b", False))
        has_1c = bool(ms[0][iid0].get("has_head1c", False))
        ex_f = f"exact_{ex_mode}"
        kg_st = _multi_seed_stats(ms, vc_ids, f"chain_{kg_mode}")
        ex_st = _multi_seed_stats(ms, vc_ids, ex_f)
        comp_st = _multi_seed_stats(ms, vc_comp, ex_f)
        bcomp_st = _multi_seed_stats(ms, vc_bcomp, ex_f)
        f1_st = _multi_seed_stats(ms, vc_ids, ex_f.replace("exact_", "f1_"))
        modes_out: Dict[str, Any] = {}
        for mk in ("head1a_k_gold", "head1b_k_gold", "head1a_tau_f1", "head1b_f1", "head1b_f2", "head1c_count", "tau_f1_ext_2_4"):
            if mk.startswith("head1b_") and not has_1b:
                continue
            if mk.startswith("head1c_") and not has_1c:
                continue
            if all(f"exact_{mk}" in mp[iid0] for mp in ms):
                modes_out[mk] = {
                    "chain_pct": (_multi_seed_stats(ms, vc_ids, f"chain_{mk}") or {}).get("mean"),
                    "exact_set_pct": (_multi_seed_stats(ms, vc_ids, f"exact_{mk}") or {}).get("mean"),
                    "f1_pct": (_multi_seed_stats(ms, vc_ids, f"f1_{mk}") or {}).get("mean"),
                    "mean_k": (_multi_seed_stats(ms, vc_ids, f"k_{mk}", scale=1.0) or {}).get("mean"),
                    "exact_set_stats": _multi_seed_stats(ms, vc_ids, f"exact_{mk}"),
                }
        closed_out[arm_key] = {
            "label": base_lbl,
            "n_seeds": len(ms),
            "expected_seeds": len(s_dirs),
            "varcard_d20_kg": kg_st["mean"] if kg_st else None,
            "varcard_d20_exact": ex_st["mean"] if ex_st else None,
            "varcard_d20_comp_exact": comp_st["mean"] if comp_st else None,
            "varcard_d20_bcomp_exact": bcomp_st["mean"] if bcomp_st else None,
            "varcard_d20_f1": f1_st["mean"] if f1_st else None,
            "per_seed_stats": {
                "varcard_d20_kg": kg_st,
                "varcard_d20_exact": ex_st,
                "varcard_d20_comp_exact": comp_st,
                "varcard_d20_bcomp_exact": bcomp_st,
            },
            "modes": modes_out,
        }

    closed_cis: Dict[str, Any] = {}
    for focus in ("scry_v2_4b", "scry_v2_08b"):
        if focus not in closed_maps or not vc_ids:
            continue
        f_out: Dict[str, Any] = {}
        fm = closed_maps[focus]
        for comp_key, _, _, comp_ex, _ in specs:
            if comp_key == focus or comp_key not in closed_maps:
                continue
            cm = closed_maps[comp_key]
            c_ent: Dict[str, Any] = {}
            for mtag in ("head1a_tau_f1", "head1b_f2", "head1b_f1"):
                cf = _resolve_matched_comp_exact_field(comp_key, comp_ex, mtag, cm, vc_ids)
                if cf is not None:
                    c_ent[f"varcard_d20_exact_{mtag}"] = _paired_ci(cm, fm, vc_ids, cf, f"exact_{mtag}")
            if "varcard_d20_exact_head1b_f1" in c_ent:
                c_ent["varcard_d20_exact"] = c_ent["varcard_d20_exact_head1b_f1"]
            if c_ent:
                f_out[comp_key] = c_ent
        closed_cis[focus] = f_out

    oc_out: Dict[str, Dict[str, Any]] = {"bm25": {}, "bge_m3": {}}
    oc_cis: Dict[str, Any] = {}
    oc_comparators: Tuple[str, ...] = (
        "scry_v1_4b",
        "scry_v1_rebal_08b",
        "scry_v1_pub_08b",
        "ensemble_08b",
        "jina_v3_5",
        "jina_v3_5_scry4b_qtransfer",
        "jina_v3",
        "qrranker_4b",
        "qwen3_reranker_4b",
        "bge_v2_m3",
    )
    oc_focus_pols: List[str] = []
    for p in (ex_prim_pol, ch_prim_pol, "always_head1b_f1", "head1a_tau_f1"):
        if p not in oc_focus_pols:
            oc_focus_pols.append(p)

    for ret_k in ("bm25", "bge_m3"):
        oc_fname = oc_filename_tpl.format(ret=ret_k)
        arm_rp_maps: Dict[str, Dict[str, Dict[str, List[Dict[str, Dict[str, Any]]]]]] = {}
        arm_ans_maps: Dict[str, Dict[str, List[Dict[str, Dict[str, Any]]]]] = {}
        all_maps_for_ids: Dict[str, List[Dict[str, Dict[str, Any]]]] = {}
        raw_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}

        for arm_key, _, _, _, s_dirs in specs:
            recs_s: List[Dict[str, Any]] = []
            for sd in s_dirs:
                p_oc = sd / oc_fname
                if p_oc.is_file():
                    recs_s.append(json.loads(p_oc.read_text(encoding="utf-8")))
            if not recs_s:
                continue
            raw_recs_by_arm[arm_key] = recs_s
            rp_m: Dict[str, Dict[str, List[Dict[str, Dict[str, Any]]]]] = {}
            for r_num in (2, 3):
                r_key = f"t{r_num}"
                pols: List[str] = []
                for d_oc in recs_s:
                    for pol in ((d_oc.get("items_by_round") or {}).get(r_key) or {}).keys():
                        if pol not in pols:
                            pols.append(pol)
                for pol in pols:
                    s_maps: List[Dict[str, Dict[str, Any]]] = []
                    for d_oc in recs_s:
                        rows = ((d_oc.get("items_by_round") or {}).get(r_key) or {}).get(pol)
                        if rows is None:
                            continue
                        _lock_check(rows, f"unseal_agg:oc:{ret_k}:{arm_key}:{r_key}:{pol}")
                        s_maps.append({str(r["item_id"]): r for r in rows})
                    if s_maps:
                        rp_m.setdefault(r_key, {})[pol] = s_maps
                        all_maps_for_ids.setdefault(arm_key, []).extend(s_maps)
            arm_rp_maps[arm_key] = rp_m

            for r_num in (2, 3):
                for pol in OC_POLICIES_ALL:
                    a_maps: List[Dict[str, Dict[str, Any]]] = []
                    for sd in s_dirs:
                        p_ans = sd / ans_filename_tpl.format(ret=ret_k, r=r_num, pol=pol)
                        if not p_ans.is_file():
                            continue
                        ad = json.loads(p_ans.read_text(encoding="utf-8"))
                        a_items = ad.get("items") or []
                        _lock_check(a_items, f"unseal_agg:ans:{ret_k}:{arm_key}:t{r_num}_{pol}")
                        mp_a: Dict[str, Dict[str, Any]] = {}
                        for r in a_items:
                            rc = dict(r)
                            rc["joint_hit"] = int(int(r.get("exact_set_em", 0)) == 1 and int(r.get("em_hit", 0)) == 1)
                            mp_a[str(r["item_id"])] = rc
                        a_maps.append(mp_a)
                    if a_maps:
                        arm_ans_maps.setdefault(arm_key, {})[f"t{r_num}_{pol}"] = a_maps

        oc_ids = _canonical_union_ids(all_maps_for_ids)
        if not oc_ids:
            continue
        ref_o = next(iter(all_maps_for_ids.values()))[0]
        oc_comp = [iid for iid in oc_ids if ref_o[iid].get("question_type") == "comparison"]
        oc_bcomp = [iid for iid in oc_ids if ref_o[iid].get("question_type") == "bridge_comparison"]

        def _agg_oc(ms: Sequence[Dict[str, Dict[str, Any]]], ids_s: Sequence[str]) -> Dict[str, Any]:
            if not ms or not ids_s:
                return {"n": 0, "n_seeds": len(ms)}
            pc = _multi_seed_stats(ms, ids_s, "pool_ceiling_hit")
            ch = _multi_seed_stats(ms, ids_s, "chain_hit")
            ex = _multi_seed_stats(ms, ids_s, "exact_set_em")
            return {
                "n": len(ids_s),
                "n_seeds": len(ms),
                "r1_pool_ceiling_pct": (_multi_seed_stats(ms, ids_s, "r1_pool_ceiling") or {}).get("mean"),
                "pool_ceiling_pct": pc["mean"] if pc else None,
                "ever_retrieved_ceiling_pct": (_multi_seed_stats(ms, ids_s, "ever_retrieved_ceiling_hit") or {}).get("mean"),
                "chain_recall_pct": ch["mean"] if ch else None,
                "exact_set_em_pct": ex["mean"] if ex else None,
                "passage_f1_pct": (_multi_seed_stats(ms, ids_s, "passage_f1") or {}).get("mean"),
                "mean_k": (_multi_seed_stats(ms, ids_s, "selected_k", scale=1.0) or {}).get("mean"),
                "pool_ceiling_stats": pc,
                "chain_recall_stats": ch,
                "exact_set_em_stats": ex,
            }

        def _agg_ans(ms: Sequence[Dict[str, Dict[str, Any]]], ids_s: Sequence[str]) -> Dict[str, Any]:
            if not ms or not ids_s:
                return {"n": 0, "n_seeds": len(ms)}
            em_s = _multi_seed_stats(ms, ids_s, "em_hit")
            jt_s = _multi_seed_stats(ms, ids_s, "joint_hit")
            return {
                "n": len(ids_s),
                "n_seeds": len(ms),
                "em_pct": em_s["mean"] if em_s else None,
                "joint_exact_set_answer_em_pct": jt_s["mean"] if jt_s else None,
                "exact_set_em_pct": (_multi_seed_stats(ms, ids_s, "exact_set_em") or {}).get("mean"),
                "chain_recall_pct": (_multi_seed_stats(ms, ids_s, "chain_hit") or {}).get("mean"),
                "em_stats": em_s,
                "joint_stats": jt_s,
            }

        for arm_key, base_lbl, _, _, s_dirs in specs:
            if arm_key not in arm_rp_maps:
                continue
            rp_m = arm_rp_maps[arm_key]
            pool_ceils: Dict[str, float] = {}
            sbr_out: Dict[str, Any] = {}
            for r_num in (2, 3):
                r_key = f"t{r_num}"
                r_out: Dict[str, Any] = {}
                for pol, s_maps in (rp_m.get(r_key) or {}).items():
                    ov = _agg_oc(s_maps, oc_ids)
                    if ov.get("r1_pool_ceiling_pct") is not None:
                        pool_ceils["r1"] = float(ov["r1_pool_ceiling_pct"])
                    if ov.get("pool_ceiling_pct") is not None:
                        pool_ceils[f"r{r_num}"] = float(ov["pool_ceiling_pct"])
                    r_out[pol] = {
                        "overall": ov,
                        "comparison": _agg_oc(s_maps, oc_comp),
                        "bridge_comparison": _agg_oc(s_maps, oc_bcomp),
                    }
                if r_out:
                    sbr_out[r_key] = r_out

            ans_out: Dict[str, Any] = {}
            for ap_k, a_maps in (arm_ans_maps.get(arm_key) or {}).items():
                ans_out[ap_k] = {
                    "n_seeds": len(a_maps),
                    "overall": _agg_ans(a_maps, oc_ids),
                    "comparison": _agg_ans(a_maps, oc_comp),
                    "bridge_comparison": _agg_ans(a_maps, oc_bcomp),
                }

            oc_out[ret_k][arm_key] = {
                "label": base_lbl,
                "n_seeds": len(raw_recs_by_arm[arm_key]),
                "expected_seeds": len(s_dirs),
                "pool_ceilings": pool_ceils,
                "summary_by_round": sbr_out,
                "ans_4b_by_round_policy": ans_out,
            }

        ret_ci: Dict[str, Any] = {}
        for focus in ("scry_v2_4b", "scry_v2_08b"):
            if focus not in arm_rp_maps:
                continue
            foc_ci: Dict[str, Any] = {}
            for r_num in (2, 3):
                r_key = f"t{r_num}"
                f_pols = arm_rp_maps[focus].get(r_key) or {}
                r_ci: Dict[str, Any] = {}
                for f_pol in oc_focus_pols:
                    if f_pol not in f_pols:
                        continue
                    f_maps = f_pols[f_pol]
                    ids_all = list(f_maps[0].keys())
                    p_ci: Dict[str, Any] = {}
                    for comp_key in oc_comparators:
                        if comp_key == focus or comp_key not in arm_rp_maps:
                            continue
                        c_pols = arm_rp_maps[comp_key].get(r_key) or {}
                        c_pol = _select_oc_comp_policy(comp_key, f_pol, list(c_pols.keys()))
                        if c_pol is None or c_pol not in c_pols:
                            continue
                        c_maps = c_pols[c_pol]
                        ent_c: Dict[str, Any] = {
                            "focus_policy": f_pol,
                            "comp_policy": c_pol,
                            "chain_hit": _paired_ci(c_maps, f_maps, ids_all, "chain_hit", "chain_hit"),
                            "exact_set_em": _paired_ci(c_maps, f_maps, ids_all, "exact_set_em", "exact_set_em"),
                        }
                        fa = (arm_ans_maps.get(focus) or {}).get(f"{r_key}_{f_pol}")
                        ca = (arm_ans_maps.get(comp_key) or {}).get(f"{r_key}_{c_pol}")
                        if fa is not None and ca is not None:
                            ent_c["em_hit"] = _paired_ci(ca, fa, ids_all, "em_hit", "em_hit")
                            ent_c["joint_hit"] = _paired_ci(ca, fa, ids_all, "joint_hit", "joint_hit")
                        p_ci[comp_key] = ent_c
                    if p_ci:
                        r_ci[f_pol] = p_ci
                if r_ci:
                    foc_ci[r_key] = r_ci
            if foc_ci:
                ret_ci[focus] = foc_ci
        if ret_ci:
            oc_cis[ret_k] = ret_ci

    bounds_data = json.loads(bounds_path.read_text(encoding="utf-8")) if (bounds_path and bounds_path.is_file()) else None

    summary_payload: Dict[str, Any] = {
        "split": split_name,
        "n_closed_items": len(vc_ids),
        "n_comparison": len(vc_comp),
        "n_bridge_comparison": len(vc_bcomp),
        "co_primary_1": cp1,
        "co_primary_2": cp2,
        "closed_pool": closed_out,
        "closed_paired_cis": closed_cis,
        "open_corpus": oc_out,
        "open_corpus_paired_cis": oc_cis,
        "varcard_4b_reader_bounds": bounds_data,
        "v2_lock_hygiene": get_v2_lock_hygiene_summary() if enforce_dev_v2_locks else {
            "sealed_v2_2wiki_varcard_unsealed": True,
            "reserve_half2_hits": 0,
            "swe_verified_minus_lite_hits": 0,
        },
    }
    _write_json(out_summary_json, summary_payload)

    md: List[str] = [
        f"# Scry-V2 Variable-Cardinality Evaluation Report (`{split_name}`, `N={len(vc_ids)}`)",
        "",
        f"> **Co-Primary 1 (Closed-Pool `d=20`):** `{cp1['metric']}` via `{cp1['mode']}` (zero-`2Wiki`-calibrated on `musique_dev_tune`); secondary columns: `{cp1['secondary_columns']}`.",
        f"> **Co-Primary 2 (Open-Corpus `BGE-M3` `T=2`):** `exact_set_em_primary_policy = {ex_prim_pol}` (secondary: `{ex_sec_pol}`), `chain_recall_primary_policy = {ch_prim_pol}` (secondary: `{cp2['chain_recall_secondary_policy']}`); secondary rounds/retrievers: `T=3`, `bm25`; binary-choice `Qwen3.5-4B` Answer/Joint EM strictly secondary.",
        "",
        "## 1. Co-Primary 1: Closed-Pool `d=20` Exact-Set EM & Secondary Columns",
        "",
        "| Arm | Seeds | Primary Exact-Set (`head1b_f1` / canon) | `comparison` (`card=2`) | `bridge_comparison` (`card=4`) | `k=gold` Chain | Per-Seed Mean ± SD (`[s42, s43, s44]`) | `Scry-v2-4B` minus Arm Exact-Set (95% CI pp) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ci_4b_cl = closed_cis.get("scry_v2_4b") or {}
    for arm_key, _, _, _, _ in specs:
        r = closed_out.get(arm_key)
        if not r:
            continue
        ci_s = "*(ref)*" if arm_key == "scry_v2_4b" else _fmt_ci((ci_4b_cl.get(arm_key) or {}).get("varcard_d20_exact"))
        md.append(
            f"| {r['label']} | {r['n_seeds']}/{r['expected_seeds']} | {_fmt(r.get('varcard_d20_exact'))} | "
            f"{_fmt(r.get('varcard_d20_comp_exact'))} | {_fmt(r.get('varcard_d20_bcomp_exact'))} | "
            f"{_fmt(r.get('varcard_d20_kg'))} | {_fmt_mean_sd((r.get('per_seed_stats') or {}).get('varcard_d20_exact'))} | {ci_s} |"
        )

    md += [
        "",
        "## 2. Co-Primary 2: Open-Corpus `BGE-M3` `T=2` Primary & `T=3` / `BM25` Secondary Diagnostics",
        "",
        "| Retriever | Arm | Policy | R1/R2/R3 Ceil | `T=2` Chain / Ex | `T=2` Exact-Set Mean ± SD | `T=3` Chain / Ex | `T=2` 4B EM / Joint (Sec.) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ret_k in ("bge_m3", "bm25"):
        for arm_key, _, _, _, _ in specs:
            ent = oc_out[ret_k].get(arm_key)
            if not ent:
                continue
            ceils = ent.get("pool_ceilings") or {}
            c_s = f"{_fmt(ceils.get('r1'))}/{_fmt(ceils.get('r2'))}/{_fmt(ceils.get('r3'))}"
            sbr = ent.get("summary_by_round") or {}
            ans_m = ent.get("ans_4b_by_round_policy") or {}
            pols = list((sbr.get("t2") or sbr.get("t3") or {}).keys())
            for pol in pols:
                t2_o = ((sbr.get("t2") or {}).get(pol) or {}).get("overall") or {}
                t3_o = ((sbr.get("t3") or {}).get(pol) or {}).get("overall") or {}
                a2_o = (ans_m.get(f"t2_{pol}") or {}).get("overall") or {}
                md.append(
                    f"| `{ret_k}` | {ent['label']} | `{pol}` | {c_s} | "
                    f"{_fmt(t2_o.get('chain_recall_pct'))} / {_fmt(t2_o.get('exact_set_em_pct'))} | "
                    f"{_fmt_mean_sd(t2_o.get('exact_set_em_stats'))} | "
                    f"{_fmt(t3_o.get('chain_recall_pct'))} / {_fmt(t3_o.get('exact_set_em_pct'))} | "
                    f"{_fmt(a2_o.get('em_pct'))} / {_fmt(a2_o.get('joint_exact_set_answer_em_pct'))} |"
                )

    if isinstance(bounds_data, dict) and (bounds_data.get("bounds") or {}):
        vb = bounds_data["bounds"]
        nc = vb.get("no_context") or {}
        og = vb.get("oracle_gold") or {}
        md += [
            "",
            "### 2b. Secondary `Qwen/Qwen3.5-4B` Lower/Upper Reader Bounds (`no_context` vs `oracle_gold`)",
            "",
            "| Bound | Overall EM / Joint | `comparison` (`card=2`) EM / Joint | `bridge_comparison` (`card=4`) EM / Joint |",
            "| :--- | :---: | :---: | :---: |",
            f"| `no_context` (`k=0`) | {_fmt((nc.get('overall') or {}).get('em_pct'))} / {_fmt((nc.get('overall') or {}).get('joint_exact_set_answer_em_pct'))} | "
            f"{_fmt((nc.get('comparison') or {}).get('em_pct'))} / {_fmt((nc.get('comparison') or {}).get('joint_exact_set_answer_em_pct'))} | "
            f"{_fmt((nc.get('bridge_comparison') or {}).get('em_pct'))} / {_fmt((nc.get('bridge_comparison') or {}).get('joint_exact_set_answer_em_pct'))} |",
            f"| `oracle_gold` (`exact_set=1`) | {_fmt((og.get('overall') or {}).get('em_pct'))} / {_fmt((og.get('overall') or {}).get('joint_exact_set_answer_em_pct'))} | "
            f"{_fmt((og.get('comparison') or {}).get('em_pct'))} / {_fmt((og.get('comparison') or {}).get('joint_exact_set_answer_em_pct'))} | "
            f"{_fmt((og.get('bridge_comparison') or {}).get('em_pct'))} / {_fmt((og.get('bridge_comparison') or {}).get('joint_exact_set_answer_em_pct'))} |",
        ]

    md_text = "\n".join(md) + "\n"
    _assert_gfm_equal_pipes(md_text)
    out_report_md.parent.mkdir(parents=True, exist_ok=True)
    out_report_md.write_text(md_text, encoding="utf-8")
    return summary_payload


def _assert_close(label: str, got: Any, expected: Any, tol: float = 1e-6) -> None:
    if expected is None and got is None:
        return
    if expected is None or got is None:
        raise AssertionError(f"Parity mismatch at {label}: got={got!r} vs expected={expected!r}")
    diff = abs(float(got) - float(expected))
    if diff > tol:
        raise AssertionError(
            f"Parity drift > {tol} at {label}: got={got:.6f} vs expected={expected:.6f} (|diff|={diff:.6f})"
        )


def verify_dry_run_dev_parity(
    dry_summary: Dict[str, Any],
    closure_summary: Dict[str, Any],
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Hard-assert 0.000 pp reproduction (<= 1e-6) across Co-Primary 1, Co-Primary 2, secondary diagnostics, & CIs."""
    n_checks = 0

    ref_cl = closure_summary.get("closed_pool") or {}
    for arm_key, got_row in (dry_summary.get("closed_pool") or {}).items():
        exp_row = ref_cl.get(arm_key) or {}
        for fld in ("varcard_d20_kg", "varcard_d20_exact", "varcard_d20_comp_exact", "varcard_d20_bcomp_exact", "varcard_d20_f1"):
            _assert_close(f"closed_pool.{arm_key}.{fld}", got_row.get(fld), exp_row.get(fld), tol=tol)
            n_checks += 1
        got_ps = (got_row.get("per_seed_stats") or {}).get("varcard_d20_exact")
        exp_ps = (exp_row.get("per_seed_stats") or {}).get("varcard_d20_exact")
        if exp_ps is not None:
            _assert_close(f"closed_pool.{arm_key}.ps.mean", (got_ps or {}).get("mean"), exp_ps.get("mean"), tol=tol)
            _assert_close(f"closed_pool.{arm_key}.ps.sd", (got_ps or {}).get("sd"), exp_ps.get("sd"), tol=tol)
            n_checks += 2
        ref_sbs = ((closure_summary.get("side_by_side_modes") or {}).get(arm_key) or {}).get("varcard_d20") or {}
        for mk, got_m in (got_row.get("modes") or {}).items():
            if mk in ref_sbs:
                _assert_close(f"sbs.{arm_key}.{mk}.exact", got_m.get("exact_set_pct"), ref_sbs[mk].get("exact_set_pct"), tol=tol)
                _assert_close(f"sbs.{arm_key}.{mk}.chain", got_m.get("chain_pct"), ref_sbs[mk].get("chain_pct"), tol=tol)
                n_checks += 2

    ref_cis = closure_summary.get("paired_cis") or {}
    for focus, f_map in (dry_summary.get("closed_paired_cis") or {}).items():
        ref_f = ref_cis.get(focus) or {}
        for comp_key, c_map in f_map.items():
            ref_c = ref_f.get(comp_key) or {}
            for mkey, got_ci in c_map.items():
                exp_ci = ref_c.get(mkey)
                if exp_ci is None:
                    continue
                _assert_close(f"closed_ci.{focus}.{comp_key}.{mkey}.diff", got_ci["diff_pp"], exp_ci["diff_pp"], tol=tol)
                _assert_close(f"closed_ci.{focus}.{comp_key}.{mkey}.lo", got_ci["boot_95_ci_pp"][0], exp_ci["boot_95_ci_pp"][0], tol=tol)
                _assert_close(f"closed_ci.{focus}.{comp_key}.{mkey}.hi", got_ci["boot_95_ci_pp"][1], exp_ci["boot_95_ci_pp"][1], tol=tol)
                n_checks += 3

    ref_oc_vc = (closure_summary.get("open_corpus_frontier") or {}).get("2wiki_varcard_dev") or {}
    for ret_k in ("bge_m3", "bm25"):
        ref_ret = ref_oc_vc.get(ret_k) or {}
        for arm_key, got_ent in (dry_summary.get("open_corpus", {}).get(ret_k) or {}).items():
            exp_ent = ref_ret.get(arm_key) or {}
            for rk_c in ("r1", "r2", "r3"):
                _assert_close(
                    f"oc.{ret_k}.{arm_key}.ceil.{rk_c}",
                    (got_ent.get("pool_ceilings") or {}).get(rk_c),
                    (exp_ent.get("pool_ceilings") or {}).get(rk_c),
                    tol=tol,
                )
                n_checks += 1
            for r_key in ("t2", "t3"):
                got_r = (got_ent.get("summary_by_round") or {}).get(r_key) or {}
                exp_r = (exp_ent.get("summary_by_round") or {}).get(r_key) or {}
                for pol, got_p in got_r.items():
                    exp_p = exp_r.get(pol) or {}
                    for stratum in ("overall", "comparison", "bridge_comparison"):
                        gs = got_p.get(stratum) or {}
                        es = exp_p.get(stratum) or {}
                        for fld in ("chain_recall_pct", "exact_set_em_pct", "passage_f1_pct", "pool_ceiling_pct"):
                            _assert_close(f"oc.{ret_k}.{arm_key}.{r_key}.{pol}.{stratum}.{fld}", gs.get(fld), es.get(fld), tol=tol)
                            n_checks += 1
            for ap_k, got_a in (got_ent.get("ans_4b_by_round_policy") or {}).items():
                exp_a = (exp_ent.get("ans_4b_by_round_policy") or {}).get(ap_k) or {}
                for stratum in ("overall", "comparison", "bridge_comparison"):
                    gs = got_a.get(stratum) or {}
                    es = exp_a.get(stratum) or {}
                    for fld in ("em_pct", "joint_exact_set_answer_em_pct"):
                        _assert_close(f"ans4b.{ret_k}.{arm_key}.{ap_k}.{stratum}.{fld}", gs.get(fld), es.get(fld), tol=tol)
                        n_checks += 1

    ref_oc_cis = ((closure_summary.get("paired_cis") or {}).get("open_corpus") or {}).get("2wiki_varcard_dev") or {}
    for ret_k, ret_blk in (dry_summary.get("open_corpus_paired_cis") or {}).items():
        exp_ret_ci = ref_oc_cis.get(ret_k) or {}
        for focus, f_blk in ret_blk.items():
            exp_f = exp_ret_ci.get(focus) or {}
            for r_key, r_blk in f_blk.items():
                exp_r = exp_f.get(r_key) or {}
                for f_pol, p_blk in r_blk.items():
                    exp_p = exp_r.get(f_pol) or {}
                    for comp_key, ce in p_blk.items():
                        exp_ce = exp_p.get(comp_key) or {}
                        for m_k in ("chain_hit", "exact_set_em", "em_hit", "joint_hit"):
                            if m_k in ce and m_k in exp_ce and ce[m_k] and exp_ce[m_k]:
                                _assert_close(f"oc_ci.{ret_k}.{focus}.{r_key}.{f_pol}.{comp_key}.{m_k}.diff", ce[m_k]["diff_pp"], exp_ce[m_k]["diff_pp"], tol=tol)
                                _assert_close(f"oc_ci.{ret_k}.{focus}.{r_key}.{f_pol}.{comp_key}.{m_k}.lo", ce[m_k]["boot_95_ci_pp"][0], exp_ce[m_k]["boot_95_ci_pp"][0], tol=tol)
                                _assert_close(f"oc_ci.{ret_k}.{focus}.{r_key}.{f_pol}.{comp_key}.{m_k}.hi", ce[m_k]["boot_95_ci_pp"][1], exp_ce[m_k]["boot_95_ci_pp"][1], tol=tol)
                                n_checks += 3

    got_b = (dry_summary.get("varcard_4b_reader_bounds") or {}).get("bounds") or {}
    exp_b = (closure_summary.get("varcard_4b_reader_bounds") or {}).get("bounds") or {}
    for bname in ("no_context", "oracle_gold"):
        if bname in exp_b:
            for stratum in ("overall", "comparison", "bridge_comparison"):
                _assert_close(f"bounds.{bname}.{stratum}.em", ((got_b.get(bname) or {}).get(stratum) or {}).get("em_pct"), ((exp_b.get(bname) or {}).get(stratum) or {}).get("em_pct"), tol=tol)
                n_checks += 1

    return {"parity_passed": True, "n_assertions_verified": n_checks, "tolerance_pp": tol}


def _resolve_devices(args: argparse.Namespace) -> List[str]:
    """Resolve list of CUDA/CPU devices for live unseal (--devices cuda:0,cuda:1 default when >=2 GPUs)."""
    raw = getattr(args, "devices", None)
    if raw is not None and str(raw).strip():
        devs = [d.strip() for d in str(raw).split(",") if d.strip()]
        if devs:
            return devs
    if "--device" in sys.argv:
        return [str(args.device)]
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        return ["cuda:0", "cuda:1"]
    return [str(args.device)]


def _encode_sealed_bge_bank_fp16_with_dev_reuse(
    enc: Any,
    passages: Sequence[str],
    out_npy: Path,
    *,
    dev_bank_pt: Optional[Path] = None,
    dev_emb_npy: Optional[Path] = None,
    batch_size: int = 512,
    max_length: int = 256,
    force: bool = False,
    label: str = "sealed_v2_2wiki_varcard",
) -> Dict[str, Any]:
    """Build FP16 BGE-M3 passage bank by reusing exact-string embeddings from 2wiki_varcard_dev_bank on CPU
    and GPU-encoding only the novel sealed context passages (100% bit-exact FP16 parity).
    """
    n = len(passages)
    if out_npy.exists() and not force:
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape == (n, 1024) and arr.dtype == np.float16:
            print(f"[BGE-M3 {label}] Reusing existing embeddings {out_npy} shape={arr.shape}", flush=True)
            return {
                "path": to_portable_path(out_npy, root=_REPO_ROOT),
                "total": n,
                "reused_from_cache": True,
                "reused_dev": n,
                "encoded_novel": 0,
            }

    t0 = time.time()
    eff_dev_pt = dev_bank_pt if dev_bank_pt is not None else (get_data_cache_dir("banks") / "2wiki_varcard_dev_bank.pt")
    if dev_emb_npy is not None:
        eff_dev_npy = dev_emb_npy
    else:
        eff_dev_npy, _ = get_v2_bge_bank_paths("2wiki_varcard_dev")

    dev_fp_to_idx: Dict[str, int] = {}
    dev_mmap: Optional[np.ndarray] = None
    if eff_dev_pt.is_file() and eff_dev_npy.is_file():
        dev_pkg = torch.load(eff_dev_pt, map_location="cpu", weights_only=False)
        assert_permanent_sealed_locks(
            [str(m["item_id"]) for m in (dev_pkg.get("meta") or [])],
            context="bge_dev_reuse_bank",
        )
        dev_bp = dev_pkg.get("bank_passages") or []
        cand_mmap = np.load(eff_dev_npy, mmap_mode="r")
        if cand_mmap.shape == (len(dev_bp), 1024) and cand_mmap.dtype == np.float16:
            dev_mmap = cand_mmap
            for idx_d, fp_d in enumerate(dev_bp):
                if fp_d not in dev_fp_to_idx:
                    dev_fp_to_idx[fp_d] = idx_d

    reused_dst: List[int] = []
    reused_src: List[int] = []
    novel_dst: List[int] = []
    novel_texts: List[str] = []
    for dst_i, fp in enumerate(passages):
        src_i = dev_fp_to_idx.get(fp)
        if src_i is not None and dev_mmap is not None:
            reused_dst.append(dst_i)
            reused_src.append(src_i)
        else:
            novel_dst.append(dst_i)
            novel_texts.append(fp)

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_npy.with_name(f".{out_npy.name}.tmp.{os.getpid()}.npy")
    mmap = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n, 1024))

    if dev_mmap is not None and reused_dst:
        for st in range(0, len(reused_dst), 16384):
            ed = min(len(reused_dst), st + 16384)
            mmap[reused_dst[st:ed]] = dev_mmap[reused_src[st:ed]]

    for st in range(0, len(novel_texts), batch_size):
        ed = min(len(novel_texts), st + batch_size)
        vecs = enc.encode_texts(novel_texts[st:ed], batch_size=batch_size, max_length=max_length)
        mmap[novel_dst[st:ed]] = np.asarray(vecs, dtype=np.float16)

    mmap.flush()
    del mmap
    os.replace(tmp_path, out_npy)
    final_arr = np.load(out_npy, mmap_mode="r")
    if final_arr.shape != (n, 1024) or final_arr.dtype != np.float16:
        raise RuntimeError(f"Unexpected BGE bank array shape/dtype at {out_npy}: {final_arr.shape} {final_arr.dtype}")

    dt = time.time() - t0
    print(
        f"[BGE-M3 {label}] Saved {out_npy} ({n:,} x 1024 fp16: reused={len(reused_dst):,} on CPU, "
        f"GPU-encoded novel={len(novel_texts):,}) in {dt:.1f}s",
        flush=True,
    )
    return {
        "path": to_portable_path(out_npy, root=_REPO_ROOT),
        "total": n,
        "reused_from_cache": False,
        "reused_dev": len(reused_dst),
        "encoded_novel": len(novel_texts),
        "elapsed_s": round(dt, 2),
    }


def _manifest_cal_kwargs(manifest_path: Path) -> Dict[str, Any]:
    mp = manifest_path.resolve()
    sib = mp.parent.parent / "calibration"
    if mp.parent.name == "pre_unseal" and sib.is_dir():
        return {"calibration_dir": sib, "prefer_packaged": True}
    return {}


def _resolve_ext_cal_dir(closure_dir: Path, ext_arm: str) -> Path:
    """Resolve an external reranker's calibration directory, falling back to bundled artifacts/calibration/."""
    arm_key = "jina_v3_5" if ext_arm == "jina_v3_5_scry4b_qtransfer" else ext_arm
    cand = closure_dir / arm_key / "closure_tune_cal_d20.json"
    if cand.is_file():
        return cand.parent
    return resolve_packaged_calibration_path(
        _REPO_ROOT, f"results/v2_closure/{arm_key}/closure_tune_cal_d20.json"
    ).parent


def _load_controller_predictor_and_cal(
    *,
    arm_k: str,
    ckpt_p: Optional[Path],
    cal_dir: Path,
    closure_dir: Path,
    device: str,
) -> Tuple[Any, Dict[str, Any]]:
    """Load frozen controller predictor and strict musique_dev_tune calibration (0 2Wiki / 0 sealed fit)."""
    from scry.models.ensemble import ScryMultiPermEnsemblePredictor
    from scry.models.scry_model import ScryModel

    is_qtr = arm_k == "jina_v3_5_scry4b_qtransfer"
    if is_qtr:
        cal_p20 = _resolve_ext_cal_dir(closure_dir, "jina_v3_5") / "closure_tune_cal_d20.json"
    else:
        cal_p20 = cal_dir / "closure_tune_cal_d20.json"
        if not cal_p20.is_file() and arm_k in EXTERNAL_SOTA_ARMS:
            cal_p20 = _resolve_ext_cal_dir(closure_dir, arm_k) / "closure_tune_cal_d20.json"
    cal20 = json.loads(cal_p20.read_text(encoding="utf-8"))
    t24 = cal20.get("tau_f1_ext_clamped_2_4")
    t14 = cal20.get("tau_f1_ext_clamped_1_4")
    tau_sel = float(cal20.get("tau_sel_1e5", 0.25))
    tau_stop, t_set, t_count = 0.5, 1.0, 1.0
    card_bias: Optional[List[float]] = None
    count_card_bias: Optional[List[float]] = None

    if is_qtr:
        pred: Any = build_external_reranker("jina_v3_5", device=device, dtype=torch.bfloat16)
    elif arm_k in EXTERNAL_SOTA_ARMS:
        pred = build_external_reranker(arm_k, device=device, dtype=torch.bfloat16)
    else:
        assert ckpt_p is not None
        base_m = ScryModel.from_pretrained(ckpt_p, device=device, dtype=torch.bfloat16)
        base_m.eval()
        tau_sel = float(cal20.get("tau_sel_1e5", float(base_m.tau_sel)))
        tau_stop = float(base_m.tau_stop)
        tcal_p = cal_dir / "tune_calibration.json"
        if tcal_p.is_file():
            tc = json.loads(tcal_p.read_text(encoding="utf-8"))
            t_set = float(tc.get("t_set", tc.get("set_temperature", 1.0)))
            card_bias = [float(x) for x in tc["set_card_bias"]] if tc.get("set_card_bias") is not None else None
            t_count = float(tc.get("t_count", 1.0))
            count_card_bias = [float(x) for x in tc["count_card_bias"]] if tc.get("count_card_bias") is not None else None
        elif (ckpt_p / "id_calibration.json").is_file():
            ic = json.loads((ckpt_p / "id_calibration.json").read_text(encoding="utf-8"))
            if isinstance(ic.get("set_card_bias"), list):
                t_set = float(ic.get("set_temperature", 1.0))
                card_bias = [float(x) for x in ic["set_card_bias"]]

        set_head = getattr(base_m, "set_head", None)
        if set_head is not None:
            if hasattr(set_head, "set_temperature") and isinstance(set_head.set_temperature, torch.Tensor):
                with torch.no_grad():
                    set_head.set_temperature.fill_(float(t_set))
            if (
                card_bias is not None
                and hasattr(set_head, "set_card_bias")
                and isinstance(set_head.set_card_bias, torch.Tensor)
            ):
                with torch.no_grad():
                    set_head.set_card_bias.copy_(
                        torch.tensor(card_bias, dtype=set_head.set_card_bias.dtype, device=set_head.set_card_bias.device)
                    )

        if arm_k == "ensemble_08b":
            pred = ScryMultiPermEnsemblePredictor(base_m, k_ens_by_depth={20: 3, 50: 4, 100: 4}, seed=42)
            card_bias = None
        else:
            pred = base_m

    return pred, {
        "cal20": cal20,
        "t24": t24,
        "t14": t14,
        "tau_sel": tau_sel,
        "tau_stop": tau_stop,
        "t_set": t_set,
        "card_bias": card_bias,
        "t_count": t_count,
        "count_card_bias": count_card_bias,
    }


def _eval_single_controller_arm(
    *,
    arm_k: str,
    slug: str,
    ckpt_p: Optional[Path],
    cal_dir: Path,
    run_oc: bool,
    closure_dir: Path,
    out_root: Path,
    device: str,
    d20_items: Sequence[Dict[str, Any]],
    closed_dataset_name: str,
    closed_filename: str,
    bank_pkg: Dict[str, Any],
    meta_items: Sequence[Dict[str, Any]],
    oc_dataset_name: str,
    oc_filename_tpl: str,
    retrievers_bundle: Sequence[Tuple[str, Any, Dict[str, List[int]]]],
    idf_bm25: Any,
    scry4b_oc_json_tpl: str,
    skip_existing: bool = True,
    verified_unseal_receipt: Optional[Dict[str, Any]] = None,
) -> None:
    """Evaluate one controller arm on closed d=20 + open-corpus T=2,3 (shared by live unseal & dev rehearsal)."""
    arm_out = out_root / slug
    arm_out.mkdir(parents=True, exist_ok=True)
    is_qtr = arm_k == "jina_v3_5_scry4b_qtransfer"
    oc_pols, _ = _policies_for_arm(arm_k)

    if skip_existing:
        closed_done = is_qtr or (
            (arm_out / closed_filename).is_file()
            and (arm_out / closed_filename).stat().st_size > 100
            and len(json.loads((arm_out / closed_filename).read_text(encoding="utf-8")).get("items") or []) == len(d20_items)
        )
        oc_done = (not run_oc) or all(
            _is_valid_oc_cache(arm_out / oc_filename_tpl.format(ret=ret_k), len(meta_items), (2, 3), oc_pols) is not None
            for ret_k, _, _ in retrievers_bundle
        )
        if closed_done and oc_done:
            print(f"  [Skip Cached Arm | {slug} | {device}]", flush=True)
            return

    t0 = time.time()
    pred, cal = _load_controller_predictor_and_cal(
        arm_k=arm_k,
        ckpt_p=ckpt_p,
        cal_dir=cal_dir,
        closure_dir=closure_dir,
        device=device,
    )
    cal20 = cal["cal20"]
    try:
        if not is_qtr:
            _eval_closed_pool_closure(
                predictor=pred,
                items=d20_items,
                dataset_name=closed_dataset_name,
                arm_kind=arm_k,
                tau_sel=cal["tau_sel"],
                t_set=cal["t_set"],
                save_path=arm_out / closed_filename,
                use_flex=False,
                eval_directional=False,
                card_bias_for_decode=cal["card_bias"],
                t_count=cal["t_count"],
                count_card_bias=cal["count_card_bias"],
                tau_f1_2_4=cal["t24"],
                tau_f1_1_4=cal["t14"],
                skip_existing=skip_existing,
                map_card_bias=cal20.get("map_card_bias"),
                map_card_bias_delta=cal20.get("map_card_bias_delta"),
                verified_unseal_receipt=verified_unseal_receipt,
            )

        if run_oc:
            for ret_k, ret_obj, t50_map in retrievers_bundle:
                oc_p = arm_out / oc_filename_tpl.format(ret=ret_k)
                if skip_existing and _is_valid_oc_cache(oc_p, len(meta_items), (2, 3), oc_pols) is not None:
                    continue
                if is_qtr:
                    _run_jina_qtransfer_on_scry4b_pools(
                        predictor=pred,
                        scry4b_oc_json=Path(scry4b_oc_json_tpl.format(ret=ret_k)),
                        bank_pkg=bank_pkg,
                        meta_vc=meta_items,
                        ret_kind=ret_k,
                        tau_f1_2_4=float(0.5 if cal["t24"] is None else cal["t24"]),
                        out_path=oc_p,
                    )
                else:
                    run_frontier_open_corpus(
                        predictor=pred,
                        bank_pkg=bank_pkg,
                        retriever=ret_obj,
                        top50_by_id=t50_map,
                        meta_items=meta_items,
                        dataset_name=oc_dataset_name,
                        policies=oc_pols,
                        report_rounds=(2, 3),
                        tau_sel=cal["tau_sel"],
                        tau_stop=cal["tau_stop"],
                        t_set=cal["t_set"],
                        card_bias=cal["card_bias"],
                        tau_f1_2_4=cal["t24"],
                        tau_f1_1_4=cal["t14"],
                        idf_bm25=idf_bm25,
                        save_path=oc_p,
                        verified_unseal_receipt=verified_unseal_receipt,
                    )
    finally:
        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"  [Done Arm | {slug} | {device}] in {time.time() - t0:.1f}s", flush=True)


def _live_unseal_gpu_worker(
    gpu_dev: str,
    job_queue: Any,
    result_queue: Any,
    worker_cfg: Dict[str, Any],
) -> None:
    """Spawned per-GPU worker process executing independent sealed controller arms on its dedicated GPU."""
    try:
        if gpu_dev.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(gpu_dev))
        from scry.eval.baselines import BGEM3PoolPredictor

        receipt = worker_cfg["receipt"]
        manifest_p = Path(worker_cfg["manifest_path"])
        receipt_p = Path(worker_cfg["receipt_path"])
        closure_dir = Path(worker_cfg["closure_dir"])
        out_root = Path(worker_cfg["out_root"])
        bge_emb_p = Path(worker_cfg["bge_emb_path"])
        bm25_top50_p = Path(worker_cfg["bm25_top50_path"])
        bge_top50_p = Path(worker_cfg["bge_top50_path"])

        bank_pkg = unseal_v2_sealed_varcard_open_corpus_bank(
            manifest_path=manifest_p,
            receipt_path=receipt_p,
            verified_receipt=receipt,
        )
        d20_items = unseal_v2_sealed_varcard_d20_pools(
            manifest_path=manifest_p,
            bank_pkg=bank_pkg,
            seed=42,
            target_k=20,
            receipt_path=receipt_p,
            verified_receipt=receipt,
        )
        meta_sealed = list(bank_pkg["meta"])
        bp = list(bank_pkg["bank_passages"])
        bm25 = FastSparseBM25(bp, verbose=False)
        fs_bm25 = json.loads(bm25_top50_p.read_text(encoding="utf-8"))
        bm25_top50_map = {str(iid): list(row) for iid, row in zip(fs_bm25["item_ids"], fs_bm25["top50_ids"])}
        fs_bge = json.loads(bge_top50_p.read_text(encoding="utf-8"))
        bge_top50_map = {str(iid): list(row) for iid, row in zip(fs_bge["item_ids"], fs_bge["top50_ids"])}

        bge_enc = BGEM3PoolPredictor(device=gpu_dev, dtype=torch.bfloat16, max_length=256)
        dense_ret = DenseBGEM3Retriever(embeddings_path=bge_emb_p, encoder=bge_enc, device=gpu_dev)
        ret_bundle = (("bge_m3", dense_ret, bge_top50_map), ("bm25", bm25, bm25_top50_map))
        scry4b_tpl = str(out_root / "scry_v2_4b_seed42" / "oc_sealed_varcard_{ret}_t2_t3.json")

        while True:
            job = job_queue.get()
            if job is None:
                break
            arm_k, slug, ckpt_raw, cal_raw, run_oc = job
            t_j = time.time()
            try:
                _eval_single_controller_arm(
                    arm_k=arm_k,
                    slug=slug,
                    ckpt_p=Path(ckpt_raw) if ckpt_raw else None,
                    cal_dir=Path(cal_raw),
                    run_oc=bool(run_oc),
                    closure_dir=closure_dir,
                    out_root=out_root,
                    device=gpu_dev,
                    d20_items=d20_items,
                    closed_dataset_name="sealed_v2_2wiki_varcard_d20",
                    closed_filename="sealed_v2_2wiki_varcard_d20.json",
                    bank_pkg=bank_pkg,
                    meta_items=meta_sealed,
                    oc_dataset_name="sealed_v2_2wiki_varcard",
                    oc_filename_tpl="oc_sealed_varcard_{ret}_t2_t3.json",
                    retrievers_bundle=ret_bundle,
                    idf_bm25=bm25,
                    scry4b_oc_json_tpl=scry4b_tpl,
                    skip_existing=True,
                    verified_unseal_receipt=receipt,
                )
                result_queue.put((slug, gpu_dev, "ok", round(time.time() - t_j, 2), ""))
            except Exception:
                result_queue.put((slug, gpu_dev, "error", round(time.time() - t_j, 2), traceback.format_exc()))
    except Exception:
        result_queue.put(("__worker_init__", gpu_dev, "error", 0.0, traceback.format_exc()))


def _supervise_live_unseal_workers(
    procs: Sequence[Any],
    res_q: Any,
    n_expected_jobs: int,
    poll_timeout_s: float = 1.0,
) -> List[str]:
    """Drain worker results without deadlocking if any worker dies fatally (OOM/SIGKILL) or fails init."""
    import queue

    errors: List[str] = []
    completed = 0
    seen_dead_pids: set[int] = set()
    abort_requested = False

    def _drain_nonblocking() -> None:
        nonlocal completed, abort_requested
        while True:
            try:
                slug, gdev, status, dt_s, err_tb = res_q.get_nowait()
            except queue.Empty:
                break
            if slug == "__worker_init__":
                errors.append(f"Worker init failed on {gdev}:\n{err_tb}")
                abort_requested = True
            else:
                completed += 1
                if status != "ok":
                    errors.append(f"Arm {slug} failed on {gdev} ({dt_s}s):\n{err_tb}")

    while completed < n_expected_jobs and not abort_requested:
        try:
            slug, gdev, status, dt_s, err_tb = res_q.get(timeout=poll_timeout_s)
            if slug == "__worker_init__":
                errors.append(f"Worker init failed on {gdev}:\n{err_tb}")
                abort_requested = True
            else:
                completed += 1
                if status != "ok":
                    errors.append(f"Arm {slug} failed on {gdev} ({dt_s}s):\n{err_tb}")
        except queue.Empty:
            pass

        alive = 0
        for p in procs:
            if p.is_alive():
                alive += 1
            elif p.exitcode not in (0, None) and p.pid not in seen_dead_pids:
                seen_dead_pids.add(int(p.pid or -1))
                errors.append(f"Worker process pid={p.pid} died fatally with exit code {p.exitcode}")
        if alive == 0:
            _drain_nonblocking()
            if completed < n_expected_jobs and not errors:
                errors.append(
                    f"All worker processes exited before finishing ({completed}/{n_expected_jobs} jobs)."
                )
            break

    if abort_requested:
        for p in procs:
            if p.is_alive():
                p.terminate()

    deadline = time.monotonic() + 30.0
    while any(p.is_alive() for p in procs):
        _drain_nonblocking()
        for p in procs:
            if p.is_alive():
                p.join(timeout=0.1)
        if time.monotonic() > deadline:
            for p in procs:
                if p.is_alive():
                    p.kill()
            break

    _drain_nonblocking()
    for p in procs:
        p.join(timeout=1.0)
        if p.exitcode not in (0, None) and p.pid not in seen_dead_pids and not abort_requested:
            seen_dead_pids.add(int(p.pid or -1))
            errors.append(f"Worker process pid={p.pid} exited with code {p.exitcode}")
    return errors


def _run_varcard_4b_answerer_and_bounds(
    *,
    out_root: Path,
    jobs: Sequence[Tuple[str, str, Optional[Path], Path, bool]],
    retrievers: Sequence[str],
    meta_items: Sequence[Dict[str, Any]],
    bank_passages: Sequence[str],
    oc_filename_tpl: str,
    ans_filename_tpl: str,
    bounds_path: Path,
    dataset_label: str,
    device: str,
    skip_existing: bool = True,
    persist_memo: bool = True,
) -> None:
    """Run secondary frozen Qwen/Qwen3.5-4B Answer/Joint EM + no_context / oracle_gold bounds."""
    ans_targets: List[Tuple[Path, str, str, int, str, List[Dict[str, Any]]]] = []
    for arm_k, slug, _, _, run_oc in jobs:
        if not run_oc:
            continue
        arm_out = out_root / slug
        _, ans_pols = _policies_for_arm(arm_k)
        for ret_k in retrievers:
            oc_p = arm_out / oc_filename_tpl.format(ret=ret_k)
            if not oc_p.is_file():
                continue
            res = json.loads(oc_p.read_text(encoding="utf-8"))
            for r_num in (2, 3):
                rmap = (res.get("items_by_round") or {}).get(f"t{r_num}") or {}
                for pol in ans_pols:
                    if pol in rmap:
                        out_a = arm_out / ans_filename_tpl.format(ret=ret_k, r=r_num, pol=pol)
                        if skip_existing and _is_valid_ans_cache(out_a, len(meta_items)):
                            continue
                        ans_targets.append((out_a, arm_k, ret_k, r_num, pol, rmap[pol]))

    need_bounds = not (skip_existing and bounds_path.is_file())
    if not ans_targets and not need_bounds:
        return

    dev = torch.device(device)
    ans_model, ans_tok = load_frozen_answerer("Qwen/Qwen3.5-4B", device=dev, dtype=torch.bfloat16)
    qs_all = [str(m["question"]) for m in meta_items]
    als_all = [list(m.get("aliases") or [m["answer"]]) for m in meta_items]
    try:
        for out_a, arm_k, ret_k, r_num, pol, recs in ans_targets:
            ps_list = [[bank_passages[int(pid)] for pid in r["selected_pids"]] for r in recs]
            arows = evaluate_answerer_on_selections(
                model=ans_model,
                tok=ans_tok,
                model_id="Qwen/Qwen3.5-4B",
                questions=qs_all,
                aliases_list=als_all,
                selected_passages_list=ps_list,
                device=dev,
                batch_size=16,
                use_memo=True,
                persist_memo=persist_memo,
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
                out_a,
                {
                    "arm": arm_k,
                    "retriever": ret_k,
                    "round": r_num,
                    "policy": pol,
                    "answerer_model_id": "Qwen/Qwen3.5-4B",
                    "summary": _summarize_varcard_ans(out_items),
                    "items": out_items,
                },
            )
        if need_bounds:
            b_out: Dict[str, Any] = {}
            for bname, ps_b, ex_v in (
                ("no_context", [[] for _ in meta_items], 0),
                ("oracle_gold", [[bank_passages[int(pid)] for pid in m["gold_bank_indices"]] for m in meta_items], 1),
            ):
                arows = evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id="Qwen/Qwen3.5-4B",
                    questions=qs_all,
                    aliases_list=als_all,
                    selected_passages_list=ps_b,
                    device=dev,
                    batch_size=16,
                    use_memo=bool(persist_memo),
                    persist_memo=persist_memo,
                )
                rows_b = [
                    {
                        "item_id": str(m["item_id"]),
                        "question_type": str(m["question_type"]),
                        "n_hops": int(m["n_hops"]),
                        "chain_hit": ex_v,
                        "exact_set_em": ex_v,
                        "passage_f1": float(ex_v),
                        **ar,
                    }
                    for m, ar in zip(meta_items, arows)
                ]
                b_out[bname] = _summarize_varcard_ans(rows_b)
            _write_json(bounds_path, {"dataset": dataset_label, "answerer_model_id": "Qwen/Qwen3.5-4B", "bounds": b_out})
    finally:
        del ans_model, ans_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _snapshot_receipt_state(receipt_path: Path) -> Tuple[bool, Optional[str]]:
    if receipt_path.is_file():
        return True, sha256_file(receipt_path)
    return receipt_path.exists(), None


def _assert_receipt_unchanged(
    receipt_path: Path,
    before_state: Tuple[bool, Optional[str]],
    mode_label: str,
) -> None:
    existed_before, sha_before = before_state
    if not existed_before:
        if receipt_path.exists():
            raise V2UnsealError(f"Unexpected live receipt created during {mode_label}: {receipt_path}")
    else:
        if not receipt_path.is_file() or sha256_file(receipt_path) != sha_before:
            raise V2UnsealError(f"Existing live receipt was modified during {mode_label}: {receipt_path}")


def _run_rehearse_dev(args: argparse.Namespace) -> None:
    """Live GPU end-to-end inference rehearsal on 2wiki_varcard_dev[:N] (0 sealed hits, write_receipt=False)."""
    t0 = time.time()
    rec_before = _snapshot_receipt_state(args.receipt_path)
    receipt = verify_v2_unseal_lock(
        manifest_path=args.manifest,
        check_git_clean=bool(args.require_clean_git),
        write_receipt=False,
        receipt_path=args.receipt_path,
        verify_checkpoints_on_disk=bool(args.verify_checkpoints),
        verify_runner_code_on_disk=bool(args.verify_runner_code),
        ckpt_dir=args.ckpt_dir,
    )
    _assert_receipt_unchanged(args.receipt_path, rec_before, "--rehearse-dev")

    out_dir = Path(args.rehearse_out_dir).resolve()
    repo_results_dir = (Path(_REPO_ROOT).resolve() / "results").resolve()
    if out_dir == repo_results_dir or repo_results_dir in out_dir.parents:
        raise ValueError(f"--rehearse-out-dir MUST point outside {repo_results_dir} (got {out_dir})")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_reh = int(args.rehearse_n)
    if n_reh <= 0:
        raise ValueError(f"--rehearse-n must be > 0 (got {n_reh})")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    devices = _resolve_devices(args)
    primary_dev = devices[0]

    d20_all = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
    d20_sub = list(d20_all[:n_reh])
    assert_pool_v2_locks(d20_sub, context="rehearse_dev_d20_sub")

    bank_vc = load_2wiki_varcard_dev_open_corpus_bank()
    meta_sub = list(bank_vc["meta"][:n_reh])
    assert_pool_v2_locks([{"item_id": str(m["item_id"])} for m in meta_sub], context="rehearse_dev_oc_sub")
    bp_vc = list(bank_vc["bank_passages"])

    idf_vc = FastSparseBM25(bp_vc, verbose=False)
    emb_npy, _ = get_v2_bge_bank_paths("2wiki_varcard_dev")
    fs_bge = load_bge_top50_cache("2wiki_varcard_dev", expected_bank_size=len(bp_vc))
    bge_top50_map = {str(iid): list(row) for iid, row in zip(fs_bge["item_ids"], fs_bge["top50_ids"])}

    from scry.eval.baselines import BGEM3PoolPredictor

    bge_enc = BGEM3PoolPredictor(device=primary_dev, dtype=torch.bfloat16, max_length=256)
    dense_ret = DenseBGEM3Retriever(embeddings_path=emb_npy, encoder=bge_enc, device=primary_dev)
    ret_bundle = (("bge_m3", dense_ret, bge_top50_map),)

    v2_08b_s42 = manifest["checkpoints"]["scry_v2_08b_3seed"][0]
    v1_rebal_grp = (
        manifest["checkpoints"].get("scry_v1_rebal_08b_3seed")
        or manifest["checkpoints"]["scry_v1_a4_08b_3seed"]
    )
    v1_rebal_s42 = v1_rebal_grp[0]
    cal_kw = _manifest_cal_kwargs(args.manifest)
    rehearse_jobs: List[Tuple[str, str, Optional[Path], Path, bool]] = [
        (
            "scry_v2_08b",
            "scry_v2_08b_seed42",
            resolve_packaged_checkpoint_dir(_REPO_ROOT, v2_08b_s42["checkpoint_dir"], ckpt_dir=args.ckpt_dir),
            resolve_packaged_calibration_path(_REPO_ROOT, v2_08b_s42["closure_tune_cal_d20_path"], **cal_kw).parent,
            True,
        ),
        (
            "scry_v1_rebal_08b",
            "scry_v1_rebal_08b_seed42",
            resolve_packaged_checkpoint_dir(_REPO_ROOT, v1_rebal_s42["checkpoint_dir"], ckpt_dir=args.ckpt_dir),
            resolve_packaged_calibration_path(_REPO_ROOT, v1_rebal_s42["closure_tune_cal_d20_path"], **cal_kw).parent,
            True,
        ),
        ("jina_v3_5", "jina_v3_5", None, _resolve_ext_cal_dir(args.closure_dir, "jina_v3_5"), True),
        (
            "jina_v3_5_scry4b_qtransfer",
            "jina_v3_5_scry4b_qtransfer",
            None,
            _resolve_ext_cal_dir(args.closure_dir, "jina_v3_5_scry4b_qtransfer"),
            True,
        ),
    ]
    scry4b_dev_tpl = str(args.closure_dir / "scry_v2_4b_seed42" / "oc_2wiki_varcard_{ret}_t2_t3.json")

    try:
        for arm_k, slug, ckpt_p, cal_dir, run_oc in rehearse_jobs:
            _eval_single_controller_arm(
                arm_k=arm_k,
                slug=slug,
                ckpt_p=ckpt_p,
                cal_dir=cal_dir,
                run_oc=run_oc,
                closure_dir=args.closure_dir,
                out_root=out_dir,
                device=primary_dev,
                d20_items=d20_sub,
                closed_dataset_name="2wiki_varcard_dev_d20",
                closed_filename="2wiki_varcard_dev_d20.json",
                bank_pkg=bank_vc,
                meta_items=meta_sub,
                oc_dataset_name="2wiki_varcard_dev",
                oc_filename_tpl="oc_2wiki_varcard_{ret}_t2_t3.json",
                retrievers_bundle=ret_bundle,
                idf_bm25=idf_vc,
                scry4b_oc_json_tpl=scry4b_dev_tpl,
                skip_existing=False,
                verified_unseal_receipt=None,
            )
    finally:
        del dense_ret, bge_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.skip_answerer:
        _run_varcard_4b_answerer_and_bounds(
            out_root=out_dir,
            jobs=rehearse_jobs,
            retrievers=("bge_m3",),
            meta_items=meta_sub,
            bank_passages=bp_vc,
            oc_filename_tpl="oc_2wiki_varcard_{ret}_t2_t3.json",
            ans_filename_tpl="ans_4b_varcard_{ret}_t{r}_{pol}.json",
            bounds_path=out_dir / "varcard_4b_reader_bounds.json",
            dataset_label="2wiki_varcard_dev_rehearse",
            device=primary_dev,
            skip_existing=False,
            persist_memo=False,
        )

    closed_modes_by_arm: Dict[str, Tuple[str, ...]] = {
        "scry_v2_08b_seed42": (
            "head1b_f1",
            "head1b_f2",
            "head1b_k_gold",
            "head1b_map",
            "head1b_map_debiased",
            "head1a_tau_f1",
            "head1a_k_gold",
            "head1c_count",
        ),
        "scry_v1_rebal_08b_seed42": ("head1a_tau_f1", "head1a_tau_sel", "head1a_k_gold", "head1a_k4"),
        "jina_v3_5": ("tau_f1_ext_2_4", "head1a_k_gold", "head1a_k4"),
    }
    strict_zero_tie_oc: Tuple[Tuple[str, str], ...] = (
        ("jina_v3_5_scry4b_qtransfer", "tau_f1_ext"),
        ("jina_v3_5_scry4b_qtransfer", "top4"),
        ("jina_v3_5", "tau_f1_ext"),
        ("scry_v1_rebal_08b_seed42", "v1_tau_f1"),
    )
    calibrated_oc_pols = frozenset({"always_head1b_f1", "always_head1b_f2", "head1a_tau_f1", "v1_tau_f1", "tau_f1_ext"})
    max_bf16_pool_ties = max(3, int(round(0.10 * n_reh)))
    max_bf16_ans_ties = max(2, int(round(0.07 * n_reh)))

    n_item_assertions = 0
    bf16_tie_notes: List[str] = []
    for arm_k, slug, _, _, _ in rehearse_jobs:
        if slug in closed_modes_by_arm:
            got_cl = json.loads((out_dir / slug / "2wiki_varcard_dev_d20.json").read_text(encoding="utf-8"))
            exp_cl = json.loads((args.closure_dir / slug / "2wiki_varcard_dev_d20.json").read_text(encoding="utf-8"))
            exp_by_id = {str(r["item_id"]): r for r in exp_cl["items"]}
            assert len(got_cl["items"]) == n_reh
            for got_r in got_cl["items"]:
                iid = str(got_r["item_id"])
                exp_r = exp_by_id[iid]
                for mk in closed_modes_by_arm[slug]:
                    if (
                        set(got_r[f"sel_{mk}"]) != set(exp_r[f"sel_{mk}"])
                        or int(got_r[f"chain_{mk}"]) != int(exp_r[f"chain_{mk}"])
                        or int(got_r[f"exact_{mk}"]) != int(exp_r[f"exact_{mk}"])
                    ):
                        raise AssertionError(
                            f"[Rehearse Closed Parity Mismatch] arm={slug} item={iid} mode={mk}: "
                            f"got sel={got_r[f'sel_{mk}']} (ch={got_r[f'chain_{mk}']}, ex={got_r[f'exact_{mk}']}) vs "
                            f"exp sel={exp_r[f'sel_{mk}']} (ch={exp_r[f'chain_{mk}']}, ex={exp_r[f'exact_{mk}']})"
                        )
                    n_item_assertions += 3
                if slug == "scry_v2_08b_seed42":
                    if (
                        int(got_r["chain_head1a_k4"]) != int(exp_r["chain_head1a_k4"])
                        or int(got_r["exact_head1a_k4"]) != int(exp_r["exact_head1a_k4"])
                    ):
                        raise AssertionError(f"[Rehearse Closed k4 Hit Mismatch] arm={slug} item={iid}")
                    n_item_assertions += 2

        oc_pols, ans_pols = _policies_for_arm(arm_k)
        got_oc = json.loads((out_dir / slug / "oc_2wiki_varcard_bge_m3_t2_t3.json").read_text(encoding="utf-8"))
        exp_oc = json.loads((args.closure_dir / slug / "oc_2wiki_varcard_bge_m3_t2_t3.json").read_text(encoding="utf-8"))
        if slug in ("scry_v2_08b_seed42", "scry_v1_rebal_08b_seed42"):
            if int(got_oc.get("n_prf_fallbacks", 0)) != 0:
                raise AssertionError(f"[Rehearse Head-3 Fallback] arm={slug} had n_prf_fallbacks={got_oc.get('n_prf_fallbacks')}")
            n_item_assertions += 1

        for r_num in (2, 3):
            rk = f"t{r_num}"
            for pol in oc_pols:
                got_rows = got_oc["items_by_round"][rk][pol]
                exp_map = {str(r["item_id"]): r for r in exp_oc["items_by_round"][rk][pol]}
                assert len(got_rows) == n_reh
                n_pool_ties = 0
                for got_r in got_rows:
                    iid = str(got_r["item_id"])
                    exp_r = exp_map[iid]
                    same_pool = list(got_r["pool_pids"]) == list(exp_r["pool_pids"])
                    sel_match = (
                        set(got_r["selected_pids"]) == set(exp_r["selected_pids"])
                        and int(got_r["chain_hit"]) == int(exp_r["chain_hit"])
                        and int(got_r["exact_set_em"]) == int(exp_r["exact_set_em"])
                    )
                    if same_pool or (slug, pol) in strict_zero_tie_oc:
                        if not sel_match:
                            raise AssertionError(
                                f"[Rehearse OC Parity Mismatch] arm={slug} round={rk} pol={pol} item={iid} (same_pool={same_pool}): "
                                f"got pids={got_r['selected_pids']} (ch={got_r['chain_hit']}, ex={got_r['exact_set_em']}) vs "
                                f"exp pids={exp_r['selected_pids']} (ch={exp_r['chain_hit']}, ex={exp_r['exact_set_em']})"
                            )
                    elif not sel_match:
                        n_pool_ties += 1
                    n_item_assertions += 3
                if pol in calibrated_oc_pols and n_pool_ties > max_bf16_pool_ties:
                    raise AssertionError(
                        f"[Rehearse OC Excessive BF16 Batch-Pad Drift] arm={slug} round={rk} pol={pol}: "
                        f"{n_pool_ties}/{n_reh} > {max_bf16_pool_ties}"
                    )
                if n_pool_ties > 0:
                    bf16_tie_notes.append(f"{slug}:{rk}:{pol}={n_pool_ties}/{n_reh}")

            if not args.skip_answerer:
                for pol in ans_pols:
                    ans_fn = f"ans_4b_varcard_bge_m3_t{r_num}_{pol}.json"
                    got_a = json.loads((out_dir / slug / ans_fn).read_text(encoding="utf-8"))
                    exp_a = json.loads((args.closure_dir / slug / ans_fn).read_text(encoding="utf-8"))
                    exp_amap = {str(r["item_id"]): r for r in exp_a["items"]}
                    oc_rmap = {str(r["item_id"]): r for r in got_oc["items_by_round"][rk][pol]}
                    assert len(got_a["items"]) == n_reh
                    ans_ties = 0
                    for got_r in got_a["items"]:
                        iid = str(got_r["item_id"])
                        exp_r = exp_amap[iid]
                        if int(got_r["exact_set_em"]) != int(oc_rmap[iid]["exact_set_em"]):
                            raise AssertionError(f"[Rehearse 4B Reader exact_set_em Mismatch] {slug} {rk} {pol} {iid}")
                        if set(got_r["selected_pids"]) == set(exp_r["selected_pids"]):
                            if int(got_r["em_hit"]) != int(exp_r["em_hit"]):
                                ans_ties += 1
                        n_item_assertions += 2
                    if ans_ties > max_bf16_ans_ties:
                        raise AssertionError(
                            f"[Rehearse 4B Reader Excessive BF16 Decode Ties] arm={slug} round={rk} pol={pol}: "
                            f"{ans_ties}/{n_reh} > {max_bf16_ans_ties}"
                        )

    if not args.skip_answerer:
        bounds_rec = json.loads((out_dir / "varcard_4b_reader_bounds.json").read_text(encoding="utf-8"))
        for b_k in ("no_context", "oracle_gold"):
            assert int(((bounds_rec.get("bounds") or {}).get(b_k) or {}).get("overall", {}).get("n", 0)) == n_reh
            n_item_assertions += 1

    hyg = get_v2_lock_hygiene_summary()
    if (
        int(hyg.get("sealed_v2_2wiki_varcard_hits", -1)) != 0
        or int(hyg.get("reserve_half2_hits", -1)) != 0
        or int(hyg.get("swe_verified_minus_lite_hits", -1)) != 0
    ):
        raise V2UnsealError(f"Holdout hygiene violation after --rehearse-dev: {hyg}")
    _assert_receipt_unchanged(args.receipt_path, rec_before, "--rehearse-dev")

    _write_json(
        out_dir / "rehearse_dev_parity_receipt.json",
        {
            "mode": "rehearse_dev",
            "rehearse_n": n_reh,
            "arms_verified": [slug for _, slug, _, _, _ in rehearse_jobs],
            "n_per_item_assertions_verified": n_item_assertions,
            "bf16_n32_vs_n1000_pool_pad_ties": bf16_tie_notes,
            "sealed_splits_touched": 0,
            "git_clean_checked": bool(args.require_clean_git),
            "git_head_sha": receipt.get("git_head_sha"),
            "elapsed_s": round(time.time() - t0, 2),
            "v2_lock_hygiene": hyg,
        },
    )
    print(
        f"[V2 UNSEAL REHEARSE-DEV PASSED] 100% closed-pool & same-pool OC per-item parity across {n_item_assertions} assertions "
        f"(N={n_reh}, arms={len(rehearse_jobs)}, bf16_pool_pad_ties={len(bf16_tie_notes)}, "
        f"git_clean_checked={args.require_clean_git}, 0 sealed hits) in {time.time() - t0:.2f}s -> {out_dir}",
        flush=True,
    )


def _run_live_unseal(args: argparse.Namespace) -> None:
    """One-shot live unseal execution on sealed_v2_2wiki_varcard (N = 3,000)."""
    if not args.confirm_unseal_sealed_varcard:
        raise V2UnsealError("Refusing live unseal without explicit --confirm-unseal-sealed-varcard flag!")

    devices = _resolve_devices(args)
    primary_dev = devices[0]

    receipt = verify_v2_unseal_lock(
        manifest_path=args.manifest,
        check_git_clean=True,
        write_receipt=True,
        receipt_path=args.receipt_path,
        verify_checkpoints_on_disk=True,
        verify_runner_code_on_disk=bool(args.verify_runner_code),
        live_out_dir=args.live_out_dir,
        ckpt_dir=args.ckpt_dir,
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    bank_pkg = unseal_v2_sealed_varcard_open_corpus_bank(
        manifest_path=args.manifest,
        receipt_path=args.receipt_path,
        verified_receipt=receipt,
    )
    d20_items = unseal_v2_sealed_varcard_d20_pools(
        manifest_path=args.manifest,
        bank_pkg=bank_pkg,
        seed=42,
        target_k=20,
        receipt_path=args.receipt_path,
        verified_receipt=receipt,
    )
    meta_sealed = list(bank_pkg["meta"])
    bp = list(bank_pkg["bank_passages"])
    assert_permanent_sealed_locks([m["item_id"] for m in meta_sealed], context="live_unseal_meta")

    sealed_cache_dir = get_data_cache_dir("v2_sealed")
    bm25 = FastSparseBM25(bp, verbose=False)
    bm25_top50_p = sealed_cache_dir / "sealed_v2_2wiki_varcard_bm25_top50.json"
    if not bm25_top50_p.is_file():
        top50_bm25 = [bm25.search_text_topk(str(m["question"]), k=50) for m in meta_sealed]
        save_first_stage_cache(
            bm25_top50_p, meta=meta_sealed, top50_ids=top50_bm25, retriever_name="bm25", extra={"bank_size": len(bp)}
        )
    fs_bm25 = json.loads(bm25_top50_p.read_text(encoding="utf-8"))
    bm25_top50_map = {str(iid): list(row) for iid, row in zip(fs_bm25["item_ids"], fs_bm25["top50_ids"])}

    from scry.eval.baselines import BGEM3PoolPredictor

    bge_enc = BGEM3PoolPredictor(device=primary_dev, dtype=torch.bfloat16, max_length=256)
    bge_emb_p = sealed_cache_dir / "sealed_v2_2wiki_varcard_bank_bge_m3_fp16.npy"
    bge_top50_p = sealed_cache_dir / "sealed_v2_2wiki_varcard_bge_m3_top50.json"
    _encode_sealed_bge_bank_fp16_with_dev_reuse(
        bge_enc,
        bp,
        bge_emb_p,
        batch_size=512,
        max_length=256,
        label="sealed_v2_2wiki_varcard",
    )
    if not bge_top50_p.is_file():
        q_vecs = bge_enc.encode_texts([str(m["question"]) for m in meta_sealed], batch_size=256, max_length=256)
        d_idx = DenseBGEM3Index(embeddings_path=bge_emb_p, device=primary_dev)
        t50_ids, _ = d_idx.search_vectors_topk(q_vecs, k=50)
        del d_idx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save_first_stage_cache(
            bge_top50_p, meta=meta_sealed, top50_ids=t50_ids, retriever_name="bge_m3", extra={"bank_size": len(bp)}
        )
    fs_bge = json.loads(bge_top50_p.read_text(encoding="utf-8"))
    bge_top50_map = {str(iid): list(row) for iid, row in zip(fs_bge["item_ids"], fs_bge["top50_ids"])}
    dense_ret = DenseBGEM3Retriever(embeddings_path=bge_emb_p, encoder=bge_enc, device=primary_dev)

    out_root = args.live_out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    scry4b_tpl = str(out_root / "scry_v2_4b_seed42" / "oc_sealed_varcard_{ret}_t2_t3.json")
    ret_bundle = (("bge_m3", dense_ret, bge_top50_map), ("bm25", bm25, bm25_top50_map))

    live_jobs: List[Tuple[str, str, Optional[Path], Path, bool]] = []
    v1_rebal_key = (
        "scry_v1_rebal_08b_3seed"
        if "scry_v1_rebal_08b_3seed" in manifest["checkpoints"]
        else "scry_v1_a4_08b_3seed"
    )
    grp_arm_map = [
        ("scry_v2_4b_3seed", "scry_v2_4b"),
        ("scry_v1_4b_3seed", "scry_v1_4b"),
        ("scry_v2_08b_3seed", "scry_v2_08b"),
        (v1_rebal_key, "scry_v1_rebal_08b"),
        ("scry_v1_pub_08b_3seed", "scry_v1_pub_08b"),
    ]
    cal_kw = _manifest_cal_kwargs(args.manifest)
    for grp_k, arm_k in grp_arm_map:
        for seed, ent in zip((42, 43, 44), manifest["checkpoints"][grp_k]):
            slug = f"{arm_k}_seed{seed}"
            live_jobs.append(
                (
                    arm_k,
                    slug,
                    resolve_packaged_checkpoint_dir(_REPO_ROOT, ent["checkpoint_dir"], ckpt_dir=args.ckpt_dir),
                    resolve_packaged_calibration_path(_REPO_ROOT, ent["closure_tune_cal_d20_path"], **cal_kw).parent,
                    True,
                )
            )
    ens_ent = manifest["checkpoints"]["additional_controls"][0]
    live_jobs.append(
        (
            "ensemble_08b",
            "ensemble_08b_seed42",
            resolve_packaged_checkpoint_dir(_REPO_ROOT, ens_ent["checkpoint_dir"], ckpt_dir=args.ckpt_dir),
            resolve_packaged_calibration_path(_REPO_ROOT, ens_ent["closure_tune_cal_d20_path"], **cal_kw).parent,
            True,
        )
    )
    for ext_arm in ("qrranker_4b", "qwen3_reranker_4b", "jina_v3_5", "jina_v3_5_scry4b_qtransfer", "jina_v3", "bge_v2_m3"):
        live_jobs.append((ext_arm, ext_arm, None, _resolve_ext_cal_dir(args.closure_dir, ext_arm), True))
    live_jobs.append(("blockrank_7b", "blockrank_7b", None, _resolve_ext_cal_dir(args.closure_dir, "blockrank_7b"), False))

    first_job = next(j for j in live_jobs if j[1] == "scry_v2_4b_seed42")
    _eval_single_controller_arm(
        arm_k=first_job[0],
        slug=first_job[1],
        ckpt_p=first_job[2],
        cal_dir=first_job[3],
        run_oc=first_job[4],
        closure_dir=args.closure_dir,
        out_root=out_root,
        device=primary_dev,
        d20_items=d20_items,
        closed_dataset_name="sealed_v2_2wiki_varcard_d20",
        closed_filename="sealed_v2_2wiki_varcard_d20.json",
        bank_pkg=bank_pkg,
        meta_items=meta_sealed,
        oc_dataset_name="sealed_v2_2wiki_varcard",
        oc_filename_tpl="oc_sealed_varcard_{ret}_t2_t3.json",
        retrievers_bundle=ret_bundle,
        idf_bm25=bm25,
        scry4b_oc_json_tpl=scry4b_tpl,
        skip_existing=True,
        verified_unseal_receipt=receipt,
    )

    remaining_jobs = [j for j in live_jobs if j[1] != "scry_v2_4b_seed42"]
    heavy_priority = {
        "scry_v2_4b": 0,
        "scry_v1_4b": 1,
        "qwen3_reranker_4b": 2,
        "qrranker_4b": 3,
        "blockrank_7b": 4,
        "ensemble_08b": 5,
    }
    remaining_jobs.sort(key=lambda j: (heavy_priority.get(j[0], 10), j[1]))

    if len(devices) <= 1:
        for arm_k, slug, ckpt_p, cal_dir, run_oc in remaining_jobs:
            _eval_single_controller_arm(
                arm_k=arm_k,
                slug=slug,
                ckpt_p=ckpt_p,
                cal_dir=cal_dir,
                run_oc=run_oc,
                closure_dir=args.closure_dir,
                out_root=out_root,
                device=primary_dev,
                d20_items=d20_items,
                closed_dataset_name="sealed_v2_2wiki_varcard_d20",
                closed_filename="sealed_v2_2wiki_varcard_d20.json",
                bank_pkg=bank_pkg,
                meta_items=meta_sealed,
                oc_dataset_name="sealed_v2_2wiki_varcard",
                oc_filename_tpl="oc_sealed_varcard_{ret}_t2_t3.json",
                retrievers_bundle=ret_bundle,
                idf_bm25=bm25,
                scry4b_oc_json_tpl=scry4b_tpl,
                skip_existing=True,
                verified_unseal_receipt=receipt,
            )
        del dense_ret, bge_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        del dense_ret, bge_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[LIVE UNSEAL PARALLEL DISPATCH] {len(remaining_jobs)} arms across {devices}", flush=True)
        mp_ctx = mp.get_context("spawn")
        job_q = mp_ctx.Queue()
        res_q = mp_ctx.Queue()
        for arm_k, slug, ckpt_p, cal_dir, run_oc in remaining_jobs:
            job_q.put((arm_k, slug, str(ckpt_p) if ckpt_p is not None else None, str(cal_dir), bool(run_oc)))
        for _ in devices:
            job_q.put(None)

        worker_cfg = {
            "receipt": receipt,
            "manifest_path": str(args.manifest.resolve()),
            "receipt_path": str(args.receipt_path.resolve()),
            "closure_dir": str(args.closure_dir.resolve()),
            "out_root": str(out_root.resolve()),
            "bge_emb_path": str(bge_emb_p.resolve()),
            "bm25_top50_path": str(bm25_top50_p.resolve()),
            "bge_top50_path": str(bge_top50_p.resolve()),
        }
        procs = [
            mp_ctx.Process(target=_live_unseal_gpu_worker, args=(gdev, job_q, res_q, worker_cfg), daemon=False)
            for gdev in devices
        ]
        for p in procs:
            p.start()

        errors = _supervise_live_unseal_workers(procs, res_q, n_expected_jobs=len(remaining_jobs))
        if errors:
            raise RuntimeError("Parallel live unseal worker failures:\n" + "\n\n".join(errors))

    bounds_p = out_root / "sealed_varcard_4b_reader_bounds.json"
    if not args.skip_answerer:
        _run_varcard_4b_answerer_and_bounds(
            out_root=out_root,
            jobs=live_jobs,
            retrievers=("bge_m3", "bm25"),
            meta_items=meta_sealed,
            bank_passages=bp,
            oc_filename_tpl="oc_sealed_varcard_{ret}_t2_t3.json",
            ans_filename_tpl="ans_4b_sealed_varcard_{ret}_t{r}_{pol}.json",
            bounds_path=bounds_p,
            dataset_label="sealed_v2_2wiki_varcard",
            device=primary_dev,
            skip_existing=True,
            persist_memo=True,
        )

    aggregate_varcard_suite_and_render(
        results_dir=out_root,
        manifest=manifest,
        split_name="sealed_v2_2wiki_varcard",
        closed_filename="sealed_v2_2wiki_varcard_d20.json",
        oc_filename_tpl="oc_sealed_varcard_{ret}_t2_t3.json",
        ans_filename_tpl="ans_4b_sealed_varcard_{ret}_t{r}_{pol}.json",
        bounds_path=bounds_p if bounds_p.is_file() else None,
        out_summary_json=out_root / "v2_unseal_summary.json",
        out_report_md=out_root / "V2_UNSEAL_REPORT.md",
        enforce_dev_v2_locks=False,
    )
    print(f"[LIVE UNSEAL COMPLETE] receipt={receipt['git_head_sha']} -> {out_root / 'V2_UNSEAL_REPORT.md'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Scry-V2 Sealed VarCard Unseal Evaluator & Dev Parity Dry-Run / Rehearsal")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to PRE_UNSEAL_MANIFEST.json (defaults to <SCRY_ARTIFACTS_DIR>/pre_unseal/PRE_UNSEAL_MANIFEST.json).",
    )
    ap.add_argument("--closure-dir", type=Path, default=Path("results/v2_closure"))
    ap.add_argument(
        "--create-manifest",
        action="store_true",
        help="Hash freshly trained checkpoints and calibration JSONs into a new pre-unseal manifest JSON.",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Checkpoint root directory (defaults to SCRY_CKPT_DIR or ./checkpoints).",
    )
    ap.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("results/v2_closure/PRE_UNSEAL_MANIFEST.json"),
        help="Destination path when --create-manifest is specified.",
    )
    ap.add_argument("--dry-run-dev", action="store_true", help="Run exact aggregation/CI parity check on 2wiki_varcard_dev (0 sealed hits)")
    ap.add_argument("--rehearse-dev", action="store_true", help="Run live-model GPU end-to-end rehearsal on 2wiki_varcard_dev[:N] (0 sealed hits)")
    ap.add_argument("--rehearse-n", type=int, default=32, help="Number of 2wiki_varcard_dev items for --rehearse-dev")
    ap.add_argument("--rehearse-out-dir", type=Path, default=Path("/tmp/v2_unseal_rehearse_dev"))
    ap.add_argument("--require-clean-git", action="store_true", help="Enforce git status --porcelain == '' even on --dry-run-dev / --rehearse-dev")
    ap.add_argument(
        "--verify-checkpoints",
        action="store_true",
        help="Require all 17 checkpoints on disk during --dry-run-dev / --rehearse-dev (always enforced on --live-unseal).",
    )
    ap.add_argument(
        "--verify-runner-code",
        action="store_true",
        help="Verify legacy pre-packaging runner paths (scry/data/v2_unseal.py, scripts/v2_unseal_eval.py) on disk.",
    )
    ap.add_argument(
        "--reference-summary",
        type=Path,
        default=None,
        help="Optional reference summary JSON to assert 1e-6 parity against during --dry-run-dev.",
    )
    ap.add_argument("--dry-run-out-dir", type=Path, default=Path("/tmp/v2_unseal_dry_run_dev"))
    ap.add_argument("--live-unseal", action="store_true", help="Unseal and evaluate sealed_v2_2wiki_varcard (N=3,000)")
    ap.add_argument("--confirm-unseal-sealed-varcard", action="store_true", help="Explicit confirmation flag for live unseal")
    ap.add_argument("--live-out-dir", type=Path, default=Path("results/v2_unseal"))
    ap.add_argument(
        "--receipt-path",
        type=Path,
        default=None,
        help="Path to write/read v2_unseal_receipt.json (defaults to <live-out-dir>/v2_unseal_receipt.json).",
    )
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--devices",
        type=str,
        default=None,
        help="Comma-separated devices for parallel live unseal (defaults to 'cuda:0,cuda:1' when >=2 GPUs, else --device)",
    )
    ap.add_argument("--skip-answerer", action="store_true")
    args = ap.parse_args()
    if args.manifest is None:
        args.manifest = get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json"
    if args.receipt_path is None:
        args.receipt_path = args.live_out_dir / DEFAULT_UNSEAL_RECEIPT.name

    n_modes = (
        int(bool(args.create_manifest))
        + int(bool(args.dry_run_dev))
        + int(bool(args.rehearse_dev))
        + int(bool(args.live_unseal))
    )
    if n_modes > 1:
        raise ValueError("Specify at most ONE of --create-manifest, --dry-run-dev, --rehearse-dev, or --live-unseal!")
    if n_modes == 0:
        raise ValueError(
            "Specify --create-manifest (lock freshly trained checkpoints), --dry-run-dev (safe dev summary parity), "
            "--rehearse-dev (N=32 live GPU rehearsal), or --live-unseal --confirm-unseal-sealed-varcard"
        )

    if args.create_manifest:
        m = build_pre_unseal_manifest(
            out_path=args.out_manifest,
            ckpt_dir=args.ckpt_dir if args.ckpt_dir is not None else get_ckpt_dir(),
            cal_dir=args.closure_dir,
            template_manifest_path=args.manifest,
        )
        print(
            f"[PRE-UNSEAL MANIFEST CREATED] sha256={sha256_file(args.out_manifest)} "
            f"groups={len(m['checkpoints'])} -> {args.out_manifest}",
            flush=True,
        )
        return

    if args.dry_run_dev:
        t0 = time.time()
        rec_before = _snapshot_receipt_state(args.receipt_path)
        receipt = verify_v2_unseal_lock(
            manifest_path=args.manifest,
            check_git_clean=bool(args.require_clean_git),
            write_receipt=False,
            receipt_path=args.receipt_path,
            verify_checkpoints_on_disk=bool(args.verify_checkpoints),
            verify_runner_code_on_disk=bool(args.verify_runner_code),
            ckpt_dir=args.ckpt_dir,
        )
        _assert_receipt_unchanged(args.receipt_path, rec_before, "--dry-run-dev")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        out_dir = args.dry_run_out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        dry_summary = aggregate_varcard_suite_and_render(
            results_dir=args.closure_dir,
            manifest=manifest,
            split_name="2wiki_varcard_dev",
            closed_filename="2wiki_varcard_dev_d20.json",
            oc_filename_tpl="oc_2wiki_varcard_{ret}_t2_t3.json",
            ans_filename_tpl="ans_4b_varcard_{ret}_t{r}_{pol}.json",
            bounds_path=args.closure_dir / "varcard_4b_reader_bounds.json",
            out_summary_json=out_dir / "dry_run_dev_summary.json",
            out_report_md=out_dir / "DRY_RUN_DEV_REPORT.md",
            enforce_dev_v2_locks=True,
        )
        if args.reference_summary is not None and not args.reference_summary.is_file():
            raise FileNotFoundError(f"--reference-summary not found: {args.reference_summary}")
        ref_path = args.reference_summary or (args.closure_dir / "v2_closure_summary.json")
        if ref_path.is_file():
            closure_summary = json.loads(ref_path.read_text(encoding="utf-8"))
            parity: Dict[str, Any] = verify_dry_run_dev_parity(dry_summary, closure_summary, tol=1e-6)
        else:
            parity = {"reference_summary_checked": False, "n_assertions_verified": 0, "tolerance_pp": 1e-6}
        _write_json(
            out_dir / "dry_run_parity_receipt.json",
            {
                "mode": "dry_run_dev",
                "sealed_splits_touched": 0,
                "git_clean_checked": bool(args.require_clean_git),
                "git_head_sha": receipt.get("git_head_sha"),
                "n_multi_seed_checkpoints_verified": receipt["n_multi_seed_checkpoints_verified"],
                "n_control_checkpoints_verified": receipt["n_control_checkpoints_verified"],
                "parity": parity,
                "elapsed_s": round(time.time() - t0, 2),
                "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
            },
        )
        parity_note = (
            f"0.000 pp parity across {parity['n_assertions_verified']} assertions (tol={parity['tolerance_pp']})"
            if parity.get("reference_summary_checked", True)
            else "dev summary generated cleanly (pass --reference-summary for 1e-6 parity cross-check)"
        )
        _assert_receipt_unchanged(args.receipt_path, rec_before, "--dry-run-dev")
        print(
            f"[V2 UNSEAL DRY-RUN DEV PASSED] {parity_note} "
            f"(git_clean_checked={args.require_clean_git}, "
            f"ckpts={receipt['n_multi_seed_checkpoints_verified']}+{receipt['n_control_checkpoints_verified']}, "
            f"0 sealed hits) in {time.time() - t0:.2f}s -> {out_dir}",
            flush=True,
        )
        return

    if args.rehearse_dev:
        _run_rehearse_dev(args)
        return

    _run_live_unseal(args)


if __name__ == "__main__":
    main()
