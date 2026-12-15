#!/usr/bin/env python3
"""Pre-unseal calibrator, lock builder, verifier, and one-shot unseal runner for Scry 2.1.

Modes:
  - `--calibrate-arms` (`0` sealed touches): scores `v21_cal_tune` across all 15 Scry checkpoints
    and 4 external rerankers, fitting joint 3-seed `calibration_profiles*.json`, external
    `affine_sigmoid_cal.json`, and `stage4_external_oof_kish_cal.json`.
  - `--create-manifest` (`0` sealed touches): hashes all 15 checkpoints, 26 locked calibration JSONs,
    5 packaged runner/lock files, and 4 split manifests into a freshly locked `V21_PRE_UNSEAL_MANIFEST.json`.
  - `--verify-only` (default, CPU-safe, `0` sealed touches): verifies `V21_PRE_UNSEAL_MANIFEST.json`,
    all 26 calibration JSONs, all 4 split manifests, and `H1..H8` schema (plus checkpoint weights on
    disk when `--verify-checkpoints` is passed).
  - `--live-unseal --confirm-unseal-v21-sealed`: enforces a clean git working tree, writes
    `v21_unseal_receipt.json`, materializes `v21_sealed_eval` (`N = 4,702`) offline, resumably scores
    all arms into `raw_preds/`, and evaluates `H1..H8` with 10,000-draw paired bootstrap CIs into
    `v21_unseal_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.config import get_calibration_dir, get_ckpt_dir, get_data_cache_dir, write_json
from scry.data.v21_locks import assert_pool_v21_locks, get_v21_lock_hygiene_summary
from scry.data.v21_pools import get_verified_suff_view_slices, load_v21_eval_pools_bundle, strip_pred_record
from scry.data.v21_unseal import (
    DEFAULT_V21_UNSEAL_RECEIPT,
    EXPECTED_V21_MANIFEST_SHA256,
    REQUIRED_V21_CHECKPOINT_GROUPS,
    REQUIRED_V21_EXTERNAL_ARMS,
    V21UnsealError,
    build_v21_pre_unseal_manifest,
    get_default_v21_pre_unseal_manifest,
    resolve_packaged_v21_calibration_path,
    resolve_packaged_v21_checkpoint_dir,
    sha256_file,
    unseal_v21_sealed_pools,
    verify_v21_unseal_lock,
)
from scry.eval.metrics import select_dynamic_indices, select_topk_indices
from scry.eval.sota_rerankers import build_external_reranker
from scry.eval.v2_eval import decode_head1b_modes, paired_item_mean_ci
from scry.eval.v21_calibration import (
    apply_external_affine_sigmoid,
    apply_head2_platt,
    build_checkpoint_calibration_profiles,
    chain_recall,
    compute_ndcg_cut_k,
    decode_head1b_v21_modes,
    decode_head1c_v21_count,
    exact_set_em,
    fit_external_affine_sigmoid_and_gates,
    fit_external_oof_kish_tau_stop,
    fit_head1a_tau_f1_1_4_on_val,
    fit_v21_head1b_on_fit,
    fit_v21_head1c_on_fit,
    fit_v21_head2_oof_kish_platt,
    select_shared_head1b_operating_point_on_val,
    select_shared_head1c_tau_prior_on_val,
    stratified_equal_weight_paired_ci,
    unified_minimal_set_em,
    unified_passage_f1,
)
from scry.models.scry_model import ScryModel

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261211
SEEDS = (42, 43, 44)


def _write_json_compact(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _call_external_batch(predictor: Any, qs: Sequence[str], cs: Sequence[Sequence[str]], batch_size: int = 16) -> List[Dict[str, Any]]:
    if hasattr(predictor, "predict_pool_batch"):
        return list(predictor.predict_pool_batch(qs, cs, batch_size=batch_size))
    return [predictor.predict_pool(q, c) for q, c in zip(qs, cs)]


def load_locked_v21_calibrations(manifest: Mapping[str, Any], root: Path = _REPO_ROOT) -> Dict[str, Any]:
    """Load all locked Scry and external calibration dictionaries referenced by `manifest`."""
    ck = manifest["checkpoints"]
    scry_cals: Dict[str, Dict[int, Dict[str, Any]]] = {}
    v2_4b_default_cals: Dict[int, Dict[str, Any]] = {}
    for grp, fam_key in (
        ("scry_v21_4b_3seed", "scry_v21_4b"),
        ("scry_v21_08b_3seed", "scry_v21_08b"),
        ("scry_v2_4b_3seed", "scry_v2_4b"),
        ("scry_v2_08b_3seed", "scry_v2_08b"),
        ("scry_v1_4b_3seed", "scry_v1_4b"),
    ):
        scry_cals[fam_key] = {}
        for ent in ck[grp]:
            sd = int(ent["seed"])
            cal_p = resolve_packaged_v21_calibration_path(root, ent["calibration_json_path"])
            raw_cal = json.loads(cal_p.read_text(encoding="utf-8"))
            scry_cals[fam_key][sd] = raw_cal.get("profiles", raw_cal) if isinstance(raw_cal, dict) else raw_cal
            if grp == "scry_v2_4b_3seed":
                tc_p = resolve_packaged_v21_calibration_path(root, ent["v2_default_tune_cal_path"])
                cc_p = resolve_packaged_v21_calibration_path(root, ent["v2_default_closure_cal_d20_path"])
                tc = json.loads(tc_p.read_text(encoding="utf-8"))
                cc = json.loads(cc_p.read_text(encoding="utf-8"))
                v2_4b_default_cals[sd] = {
                    "t_set": float(tc["t_set"]),
                    "set_card_bias": [float(x) for x in cc["set_card_bias"]],
                }
    ext_oof_p = resolve_packaged_v21_calibration_path(
        root, manifest["external_calibrations"]["stage4_external_oof_kish_cal_path"]
    )
    ext_oof_all = json.loads(ext_oof_p.read_text(encoding="utf-8"))
    ext_cals: Dict[str, Dict[str, Any]] = {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        p1_p = resolve_packaged_v21_calibration_path(
            root, manifest["external_calibrations"]["phase1_affine_sigmoid_cal"][ea]["path"]
        )
        p1_ec = json.loads(p1_p.read_text(encoding="utf-8"))
        ext_cals[ea] = {
            **p1_ec,
            "tau_stop_ext_oof_kish": float(ext_oof_all[ea]["tau_stop_ext_oof_kish"]),
            "oof_kish_lcb": float(ext_oof_all[ea]["oof_kish"]["clopper_pearson_90_lcb"]),
        }
    return {"scry": scry_cals, "v2_4b_default": v2_4b_default_cals, "external": ext_cals}


def calibrate_all_v21_unseal_arms(
    *,
    eval_pools_dir: Path,
    cal_out_dir: Path,
    ckpt_dir: Optional[Path] = None,
    v2_closure_dir: Path = Path("results/v2_closure"),
    device: str = "cuda:0",
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Score `v21_cal_tune` and fit joint 3-seed Scry + external calibrations (`0` sealed touches)."""
    bundle = load_v21_eval_pools_bundle(eval_pools_dir)
    cal_intact = bundle["v21_cal_tune_intact_d20"]
    cal_suff_view = bundle["v21_cal_tune_suff_view_d20"]
    cal_suff0 = cal_suff_view["suff0_items"]
    assert_pool_v21_locks(cal_intact, context="calibrate_arms:intact")
    assert_pool_v21_locks(cal_suff0, context="calibrate_arms:suff0")

    fit_items = [it for it in cal_intact if str(it.get("cal_split")) == "fit"]
    val_items = [it for it in cal_intact if str(it.get("cal_split")) == "val"]
    suff1_id_set = {str(x) for x in cal_suff_view["suff1_item_ids"]}
    val_s1_items = [it for it in val_items if str(it["item_id"]) in suff1_id_set]
    val_s0_items = [it for it in cal_suff0 if str(it.get("cal_split")) == "val"]

    suff1_all, suff0_all = get_verified_suff_view_slices(cal_intact, cal_suff_view, exclude_msmarco=False)
    suff_items_all = list(suff1_all) + list(suff0_all)
    suff_labels_all = [1] * len(suff1_all) + [0] * len(suff0_all)
    suff_hops_all = [
        1 if bool(it.get("is_onehop")) else max(1, min(4, int(it.get("n_hops", len(it.get("gold_indices") or [1])))))
        for it in suff_items_all
    ]
    suff_ids_all = [str(it["item_id"]) for it in suff_items_all]
    suff_ds_all = [str(it.get("dataset", "")) for it in suff_items_all]

    ckpt_base = Path(ckpt_dir).resolve() if ckpt_dir is not None else get_ckpt_dir()
    cal_out_dir = Path(cal_out_dir).resolve()
    raw_cal_preds = cal_out_dir / "_raw_cal_preds"
    raw_cal_preds.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32

    def _find_ckpt(cands: Sequence[str], lbl: str) -> Path:
        for sub in cands:
            c = ckpt_base / sub
            if (c / "scry_heads.pt").is_file():
                return c
            if (c / "final" / "scry_heads.pt").is_file():
                return c / "final"
        raise V21UnsealError(f"Missing checkpoint for {lbl} under {ckpt_base}: tried {list(cands)}")

    def _score_or_load_scry(tag: str, cdir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        p_int = raw_cal_preds / tag / "intact.json"
        p_s0 = raw_cal_preds / tag / "suff0.json"
        if not (p_int.is_file() and p_s0.is_file()):
            model = ScryModel.from_checkpoint(cdir, device=device, dtype=dtype)
            model.eval()
            try:
                r_int = model.predict_pool_batch(
                    [str(it["question"]) for it in cal_intact],
                    [[str(c["formatted"]) for c in it["candidates"]] for it in cal_intact],
                    cand_bi_use_flex=False,
                    batch_size=int(batch_size),
                    decode_spans=False,
                )
                r_s0 = model.predict_pool_batch(
                    [str(it["question"]) for it in cal_suff0],
                    [[str(c["formatted"]) for c in it["candidates"]] for it in cal_suff0],
                    cand_bi_use_flex=False,
                    batch_size=int(batch_size),
                    decode_spans=False,
                )
            finally:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _write_json_compact(p_int, {"items": [strip_pred_record(it, pr, True) for it, pr in zip(cal_intact, r_int)]})
            _write_json_compact(p_s0, {"items": [strip_pred_record(it, pr, True) for it, pr in zip(cal_suff0, r_s0)]})
        m_int = {str(r["item_id"]): r for r in json.loads(p_int.read_text(encoding="utf-8"))["items"]}
        m_s0 = {str(r["item_id"]): r for r in json.loads(p_s0.read_text(encoding="utf-8"))["items"]}
        return m_int, m_s0

    def _load_v2_defaults(scale: str, sd: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        arm_t = f"scry_v2_{scale}_seed{sd}"
        for base in (_REPO_ROOT / v2_closure_dir / arm_t, get_calibration_dir() / arm_t):
            if (base / "tune_calibration.json").is_file() and (base / "closure_tune_cal_d20.json").is_file():
                return (
                    json.loads((base / "tune_calibration.json").read_text(encoding="utf-8")),
                    json.loads((base / "closure_tune_cal_d20.json").read_text(encoding="utf-8")),
                )
        raise V21UnsealError(f"Missing v2 tune_calibration.json / closure_tune_cal_d20.json for {arm_t}")

    fam_specs = (
        ("scry_v21_4b", "4b", True, "calibration_profiles_3seed.json", lambda s: (f"scry_v21_4b_seed{s}", f"scry_v21_4b_seed_{s}")),
        ("scry_v21_08b", "08b", True, "calibration_profiles_3seed.json", lambda s: (f"scry_v21_08b_seed{s}", f"scry_v21_0_8b_seed_{s}")),
        ("scry_v2_4b", "4b", True, "calibration_profiles.json", lambda s: (f"scry_v2_4b_seed_{s}", f"scry_v2_4b_seed{s}")),
        ("scry_v2_08b", "08b", True, "calibration_profiles.json", lambda s: (f"scry_v2_0_8b_seed_{s}", f"scry_v2_08b_seed{s}")),
        ("scry_v1_4b", "4b", False, "calibration_profiles.json", lambda s: (f"scry_v1_4b_seed_{s}", f"scry_v1_4b_seed{s}")),
    )

    lock_hyg = get_v21_lock_hygiene_summary()
    for fam, scale, has_set, out_fname, cand_fn in fam_specs:
        fit_1b_l, fit_1c_l, fit_1a_l, fit_h2_l, val_preds_l, def_cals_l = [], [], [], [], [], []
        for sd in SEEDS:
            tag = f"{fam}_seed{sd}"
            cdir = _find_ckpt(cand_fn(sd), tag)
            m_int, m_s0 = _score_or_load_scry(tag, cdir)
            f_p = [m_int[str(it["item_id"])] for it in fit_items]
            v_p = [m_int[str(it["item_id"])] for it in val_items]
            val_preds_l.append(v_p)
            fit_1a_l.append(fit_head1a_tau_f1_1_4_on_val(val_items, v_p))
            s_logits = [float(m_int[str(it["item_id"])]["suff_logit"]) for it in suff1_all] + [
                float(m_s0[str(it["item_id"])]["suff_logit"]) for it in suff0_all
            ]
            fit_h2_l.append(
                fit_v21_head2_oof_kish_platt(
                    s_logits, suff_labels_all, suff_hops_all, item_ids=suff_ids_all, datasets=suff_ds_all, exclude_msmarco_suff0=True
                )
            )
            if has_set:
                fit_1b_l.append(fit_v21_head1b_on_fit(fit_items, f_p))
                fit_1c_l.append(fit_v21_head1c_on_fit(fit_items, f_p))
                def_cals_l.append(_load_v2_defaults(scale, sd))

        if has_set:
            sel_1b = select_shared_head1b_operating_point_on_val(val_items, val_preds_l, fit_1b_l)
            sel_1c = select_shared_head1c_tau_prior_on_val(val_items, val_preds_l, fit_1c_l)
            for idx, sd in enumerate(SEEDS):
                tag = f"{fam}_seed{sd}"
                d_tune, d_clos = def_cals_l[idx]
                prof = build_checkpoint_calibration_profiles(
                    default_tune_cal=d_tune,
                    default_closure_cal=d_clos,
                    head1b_fit=fit_1b_l[idx],
                    locked_tau_prior=float(sel_1b["locked_tau_prior"]),
                    locked_reader_mode=str(sel_1b["locked_reader_decode_mode"]),
                    head1c_fit=fit_1c_l[idx],
                    locked_tau_prior_1c=float(sel_1c["locked_tau_prior_1c"]),
                    head1a_tau_f1_1_4=float(fit_1a_l[idx]["tau_f1_1_4"]),
                    head2_fit=fit_h2_l[idx],
                )
                prof["tag"] = tag
                prof["v21_lock_hygiene"] = lock_hyg
                write_json(cal_out_dir / tag / out_fname, prof)
        else:
            for idx, sd in enumerate(SEEDS):
                tag = f"{fam}_seed{sd}"
                prof_v1 = {
                    "schema_version": "scry_v21_v1_calibration_v1",
                    "tag": tag,
                    "v21_lock_hygiene": lock_hyg,
                    "mixed_1hop": {
                        "tau_f1_1_4": float(fit_1a_l[idx]["tau_f1_1_4"]),
                        "suff_temperature": float(fit_h2_l[idx]["suff_temperature"]),
                        "suff_bias": float(fit_h2_l[idx]["suff_bias"]),
                        "tau_stop": float(fit_h2_l[idx]["tau_stop"]),
                        "head2_grad_inf": float(fit_h2_l[idx]["grad_inf"]),
                        "head2_kish_n0_eff": fit_h2_l[idx].get("kish_n0_eff"),
                        "head2_clopper_pearson_90_lcb": fit_h2_l[idx].get("clopper_pearson_90_lcb"),
                    },
                }
                write_json(cal_out_dir / tag / out_fname, prof_v1)

    ext_oof_out: Dict[str, Any] = {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        p_int = raw_cal_preds / ea / "intact.json"
        p_s0 = raw_cal_preds / ea / "suff0.json"
        if not (p_int.is_file() and p_s0.is_file()):
            pred = build_external_reranker(ea, device=device, dtype=dtype)
            try:
                r_int = _call_external_batch(
                    pred,
                    [str(it["question"]) for it in cal_intact],
                    [[str(c["formatted"]) for c in it["candidates"]] for it in cal_intact],
                    batch_size=batch_size,
                )
                r_s0 = _call_external_batch(
                    pred,
                    [str(it["question"]) for it in cal_suff0],
                    [[str(c["formatted"]) for c in it["candidates"]] for it in cal_suff0],
                    batch_size=batch_size,
                )
            finally:
                del pred
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _write_json_compact(p_int, {"items": [strip_pred_record(it, pr, False) for it, pr in zip(cal_intact, r_int)]})
            _write_json_compact(p_s0, {"items": [strip_pred_record(it, pr, False) for it, pr in zip(cal_suff0, r_s0)]})
        m_int = {str(r["item_id"]): r for r in json.loads(p_int.read_text(encoding="utf-8"))["items"]}
        m_s0 = {str(r["item_id"]): r for r in json.loads(p_s0.read_text(encoding="utf-8"))["items"]}

        val_suff_sc = [m_int[str(it["item_id"])]["scores"] for it in val_s1_items] + [
            m_s0[str(it["item_id"])]["scores"] for it in val_s0_items
        ]
        val_suff_y = [1] * len(val_s1_items) + [0] * len(val_s0_items)
        aff = fit_external_affine_sigmoid_and_gates(
            fit_items=fit_items,
            fit_scores_list=[m_int[str(it["item_id"])]["scores"] for it in fit_items],
            val_items=val_items,
            val_scores_list=[m_int[str(it["item_id"])]["scores"] for it in val_items],
            val_suff_scores_list=val_suff_sc,
            val_suff_labels=val_suff_y,
        )
        aff["arm"] = ea
        aff["v21_lock_hygiene"] = lock_hyg
        write_json(cal_out_dir / ea / "affine_sigmoid_cal.json", aff)

        oof_res = fit_external_oof_kish_tau_stop(
            all_intact_items=cal_intact,
            all_intact_scores_by_id={k: v["scores"] for k, v in m_int.items()},
            suff1_item_ids=[str(x) for x in cal_suff_view["suff1_item_ids"]],
            suff0_items=cal_suff0,
            suff0_scores_by_id={k: v["scores"] for k, v in m_s0.items()},
            exclude_msmarco_suff0=True,
        )
        ext_oof_out[ea] = {
            "tau_stop_ext_oof_kish": float(oof_res["tau_stop_ext"]),
            "oof_kish": oof_res,
        }

    write_json(cal_out_dir / "stage4_external_oof_kish_cal.json", ext_oof_out)
    return {"cal_out_dir": str(cal_out_dir), "n_scry_calibrated": 15, "n_external_calibrated": len(REQUIRED_V21_EXTERNAL_ARMS)}


def evaluate_v21_sealed_summary(
    sealed: Mapping[str, Any],
    raw_root: Path,
    cals: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute `v21_unseal_summary.json` (`H1..H8` 10,000-draw paired bootstrap CIs + overlap slices)."""
    d50_pool_names = (
        "nq_sealed_d50",
        "msmarco_sealed_d50",
        "fiqa_sealed_d50",
        "scidocs_sealed_d50",
        "trec_dl20_sealed_d50",
    )
    mixed_intact = sealed["mixed_1h_4h_sealed_intact_d20"]
    ms_view = sealed["mixed_1h_4h_sealed_suff_view_d20"]
    dl20_nonrel = sealed["trec_dl20_verified_nonrel_d20"]
    overlap = sealed["overlap_hygiene"]

    def _pm(tag: str, pn: str) -> Dict[str, Dict[str, Any]]:
        return {str(r["item_id"]): r for r in json.loads((raw_root / tag / f"{pn}.json").read_text(encoding="utf-8"))["items"]}

    def _nd_mat(tags: Sequence[str], pn: str) -> List[List[float]]:
        items = sealed[pn]
        out_m = []
        for tg in tags:
            pm = _pm(tg, pn)
            out_m.append(
                [
                    compute_ndcg_cut_k(
                        [str(c["doc_id"]) for c in it["candidates"]], pm[str(it["item_id"])]["scores"], it["full_qrels"], k=10
                    )
                    for it in items
                ]
            )
        return out_m

    d50_mats: Dict[str, Dict[str, List[List[float]]]] = {}
    d50_table: Dict[str, Dict[str, float]] = {}
    for pn in d50_pool_names:
        d50_mats[pn] = {
            "scry_v21_4b": _nd_mat([f"scry_v21_4b_seed{sd}" for sd in SEEDS], pn),
            "scry_v21_08b": _nd_mat([f"scry_v21_08b_seed{sd}" for sd in SEEDS], pn),
            "scry_v2_4b": _nd_mat([f"scry_v2_4b_seed{sd}" for sd in SEEDS], pn),
            "scry_v2_08b": _nd_mat([f"scry_v2_08b_seed{sd}" for sd in SEEDS], pn),
            "scry_v1_4b": _nd_mat([f"scry_v1_4b_seed{sd}" for sd in SEEDS], pn),
            **{ea: _nd_mat([ea], pn) for ea in REQUIRED_V21_EXTERNAL_ARMS},
        }
        d50_table[pn] = {k: round(100.0 * float(np.asarray(v).mean()), 3) for k, v in d50_mats[pn].items()}

    h1_cis = {
        ea: paired_item_mean_ci(
            d50_mats["nq_sealed_d50"][ea], d50_mats["nq_sealed_d50"]["scry_v21_4b"], margin_pp=2.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
        )
        for ea in ("qwen3_reranker_4b", "jina_v3_5")
    }
    h1_pass = all(h1_cis[ea]["boot_95_ci_pp"][0] > -2.5 for ea in ("qwen3_reranker_4b", "jina_v3_5"))

    h2_cis = {
        ea: paired_item_mean_ci(
            d50_mats["msmarco_sealed_d50"][ea], d50_mats["msmarco_sealed_d50"]["scry_v21_4b"], margin_pp=3.0, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
        )
        for ea in ("qwen3_reranker_4b", "jina_v3_5")
    }
    h2_pass = all(h2_cis[ea]["boot_95_ci_pp"][0] > -3.0 for ea in ("qwen3_reranker_4b", "jina_v3_5"))

    h3_cis = {
        ea: stratified_equal_weight_paired_ci(
            d50_mats["fiqa_sealed_d50"][ea],
            d50_mats["fiqa_sealed_d50"]["scry_v21_4b"],
            d50_mats["scidocs_sealed_d50"][ea],
            d50_mats["scidocs_sealed_d50"]["scry_v21_4b"],
            margin_pp=3.0,
            n_boot=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        )
        for ea in REQUIRED_V21_EXTERNAL_ARMS
    }
    h3_pass = bool(h3_cis["qwen3_reranker_4b"]["boot_95_ci_pp"][0] > -3.0)

    mixed_eval_items = [it for it in mixed_intact if (not bool(it.get("is_onehop"))) or len(it["gold_indices"]) >= 1]
    all_1h_items = [it for it in mixed_intact if bool(it.get("is_onehop"))]
    mixed_by_id = {str(it["item_id"]): it for it in mixed_intact}

    nq_mask = np.asarray([str(it["dataset"]) == "nq" for it in mixed_eval_items], dtype=np.bool_)
    ms_mask = np.asarray([str(it["dataset"]) == "msmarco" for it in mixed_eval_items], dtype=np.bool_)
    nq_ms_mask = np.asarray([str(it["dataset"]) in ("nq", "msmarco") for it in mixed_eval_items], dtype=np.bool_)
    is_1h_eval = np.asarray([bool(it.get("is_onehop")) for it in mixed_eval_items], dtype=np.bool_)

    def _eval_scry_mixed(fam: str) -> Dict[str, Any]:
        em_m, f1_m, k_m, t1_m, em1c_m, f11c_m, uf1_m = [], [], [], [], [], [], []
        for sd in SEEDS:
            pm = _pm(f"{fam}_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
            cm = cals["scry"][fam][sd]["mixed_1hop"]
            e1, f1_v, k1, t1, e1c, f1c = [], [], [], [], [], []
            for it in mixed_eval_items:
                pr = pm[str(it["item_id"])]
                is_1h = bool(it.get("is_onehop"))
                sel = decode_head1b_v21_modes(
                    pr["top8_indices"], pr["raw_subset_logits_162"], temperature=cm["t_set"], k_gold=1, card_bias=cm["set_card_bias"], utility="u_1_4"
                )["bayes_f1"]
                e1.append(unified_minimal_set_em(sel, it["gold_indices"], is_1h))
                f1_v.append(unified_passage_f1(sel, it["gold_indices"], is_1h))
                k1.append(float(len(sel)))
                t1.append(unified_minimal_set_em(select_topk_indices(pr["scores"], k=1), it["gold_indices"], is_1h))
                k1c = decode_head1c_v21_count(
                    pr["count_logits"], t_count=cm["t_count"], count_card_bias=cm["count_card_bias"], utility="u_1_4"
                )
                s1c = select_topk_indices(pr["scores"], k=k1c)
                e1c.append(unified_minimal_set_em(s1c, it["gold_indices"], is_1h))
                f1c.append(unified_passage_f1(s1c, it["gold_indices"], is_1h))
            em_m.append(e1)
            f1_m.append(f1_v)
            k_m.append(k1)
            t1_m.append(t1)
            em1c_m.append(e1c)
            f11c_m.append(f1c)
            uf1 = [
                unified_passage_f1(
                    decode_head1b_v21_modes(
                        pm[str(it["item_id"])]["top8_indices"],
                        pm[str(it["item_id"])]["raw_subset_logits_162"],
                        temperature=cm["t_set"],
                        k_gold=1,
                        card_bias=cm["set_card_bias"],
                        utility="u_1_4",
                    )["bayes_f1"],
                    it["gold_indices"],
                    True,
                )
                for it in all_1h_items
            ]
            uf1_m.append(uf1)
        return {"em": em_m, "f1": f1_m, "k": k_m, "t1": t1_m, "em_1c": em1c_m, "f1_1c": f11c_m, "unfilt_1h_f1": uf1_m}

    v21_4b_mix = _eval_scry_mixed("scry_v21_4b")
    v21_08b_mix = _eval_scry_mixed("scry_v21_08b")
    v21_em, v21_f1, v21_k, v21_t1 = v21_4b_mix["em"], v21_4b_mix["f1"], v21_4b_mix["k"], v21_4b_mix["t1"]
    v21_1c_em, v21_1c_f1, v21_unfilt_1h_f1 = v21_4b_mix["em_1c"], v21_4b_mix["f1_1c"], v21_4b_mix["unfilt_1h_f1"]

    v2_def_1h_sing, v2_def_nq_ms_sing, v2_def_1h_k = [], [], []
    for sd in SEEDS:
        pm2 = _pm(f"scry_v2_4b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        dc2 = cals["v2_4b_default"][sd]
        s_1h, s_nqms, k_1h_v = [], [], []
        for it in mixed_eval_items:
            if not bool(it.get("is_onehop")):
                continue
            pr = pm2[str(it["item_id"])]
            sel = decode_head1b_modes(
                pr["top8_indices"], pr["raw_subset_logits_162"], temperature=dc2["t_set"], k_gold=1, card_bias=dc2["set_card_bias"]
            )["bayes_f1"]
            hit = 1.0 if len(sel) == 1 else 0.0
            s_1h.append(hit)
            k_1h_v.append(float(len(sel)))
            if str(it["dataset"]) in ("nq", "msmarco"):
                s_nqms.append(hit)
        v2_def_1h_sing.append(s_1h)
        v2_def_nq_ms_sing.append(s_nqms)
        v2_def_1h_k.append(k_1h_v)

    v1_em, v1_f1 = [], []
    for sd in SEEDS:
        pm = _pm(f"scry_v1_4b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        tau_v1 = float(cals["scry"]["scry_v1_4b"][sd]["mixed_1hop"]["tau_f1_1_4"])
        ev, fv = [], []
        for it in mixed_eval_items:
            pr = pm[str(it["item_id"])]
            sel = select_dynamic_indices(pr["scores"], probs=pr["probs"], tau_sel=tau_v1, min_k=1, max_k=4)
            ev.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            fv.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
        v1_em.append(ev)
        v1_f1.append(fv)

    ext_em, ext_f1 = {}, {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        ec = cals["external"][ea]
        pm = _pm(ea, "mixed_1h_4h_sealed_intact_d20")
        er, fr = [], []
        for it in mixed_eval_items:
            sc = pm[str(it["item_id"])]["scores"]
            sel = select_dynamic_indices(
                sc, probs=apply_external_affine_sigmoid(sc, ec["a0"], ec["a1"], ec["b0"]), tau_sel=ec["tau_ext"], min_k=1, max_k=4
            )
            er.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            fr.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
        ext_em[ea] = [er]
        ext_f1[ea] = [fr]

    em_bar = np.asarray(v21_em).mean(axis=0)
    t1_bar = np.asarray(v21_t1).mean(axis=0)
    k_bar = np.asarray(v21_k).mean(axis=0)
    sing_nq = float(em_bar[nq_mask].mean())
    top1_nq = float(t1_bar[nq_mask].mean())
    sing_ms = float(em_bar[ms_mask].mean())
    top1_ms = float(t1_bar[ms_mask].mean())
    sing_nq_ms = float(em_bar[nq_ms_mask].mean())
    top1_nq_ms = float(t1_bar[nq_ms_mask].mean())
    mean_k_1h = float(k_bar[is_1h_eval].mean())

    h4_set_ci = paired_item_mean_ci(v21_1c_em, v21_em, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h4_f1_ci = paired_item_mean_ci(v21_1c_f1, v21_f1, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h4_pass = bool(
        h4_set_ci["boot_95_ci_pp"][0] > 0.0
        and h4_f1_ci["boot_95_ci_pp"][0] > 0.0
        and sing_nq_ms >= 0.85 * top1_nq_ms
        and mean_k_1h <= 1.30
    )

    h5_set_ci = paired_item_mean_ci(ext_em["qwen3_reranker_4b"], v21_em, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h5_f1_ci = paired_item_mean_ci(ext_f1["qwen3_reranker_4b"], v21_f1, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h5_pass = bool(h5_set_ci["boot_95_ci_pp"][0] > 0.0 and h5_f1_ci["boot_95_ci_pp"][0] > 0.0)

    h6_comp_em = {"jina_v3_5": ext_em["jina_v3_5"], "qrranker_4b": ext_em["qrranker_4b"], "scry_v1_4b": v1_em}
    h6_comp_f1 = {"jina_v3_5": ext_f1["jina_v3_5"], "qrranker_4b": ext_f1["qrranker_4b"], "scry_v1_4b": v1_f1}
    h6_set_cis = {k: paired_item_mean_ci(v, v21_em, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for k, v in h6_comp_em.items()}
    h6_f1_cis = {k: paired_item_mean_ci(v, v21_f1, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for k, v in h6_comp_f1.items()}
    h6_pass = all(h6_set_cis[k]["boot_95_ci_pp"][0] > 0.0 and h6_f1_cis[k]["boot_95_ci_pp"][0] > 0.0 for k in h6_comp_em)

    ver_s1_items, ver_s0_items = get_verified_suff_view_slices(mixed_intact, ms_view, exclude_msmarco=True)
    ver_s1_ids = [str(it["item_id"]) for it in ver_s1_items]

    def _eval_scry_h7(fam: str) -> Dict[str, Any]:
        h7_ver, h7_full, h7_1h_stop, h7_rec0, fp_dl20 = [], [], [], [], []
        for sd in SEEDS:
            pm1 = _pm(f"{fam}_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
            pm0 = _pm(f"{fam}_seed{sd}", "mixed_1h_4h_sealed_suff0_d20")
            pmdl = _pm(f"{fam}_seed{sd}", "trec_dl20_verified_nonrel_d20")
            cm = cals["scry"][fam][sd]["mixed_1hop"]
            va, vr1, vr0 = [], [], []
            for sid in ver_s1_ids:
                hit = 1.0 if apply_head2_platt(pm1[sid]["suff_logit"], cm["suff_temperature"], cm["suff_bias"]) >= cm["tau_stop"] else 0.0
                va.append(hit)
                if bool(mixed_by_id[sid].get("is_onehop")):
                    vr1.append(hit)
            for it in ver_s0_items:
                hit = 1.0 if apply_head2_platt(pm0[str(it["item_id"])]["suff_logit"], cm["suff_temperature"], cm["suff_bias"]) < cm["tau_stop"] else 0.0
                va.append(hit)
                vr0.append(hit)
            h7_ver.append(va)
            h7_1h_stop.append(vr1)
            h7_rec0.append(vr0)
            fa = [1.0 if apply_head2_platt(pm1[str(sid)]["suff_logit"], cm["suff_temperature"], cm["suff_bias"]) >= cm["tau_stop"] else 0.0 for sid in ms_view["suff1_item_ids"]]
            fa.extend(1.0 if apply_head2_platt(pm0[str(it["item_id"])]["suff_logit"], cm["suff_temperature"], cm["suff_bias"]) < cm["tau_stop"] else 0.0 for it in ms_view["suff0_items"])
            h7_full.append(fa)
            fp_dl20.extend(
                1.0 if apply_head2_platt(pmdl[str(it["item_id"])]["suff_logit"], cm["suff_temperature"], cm["suff_bias"]) >= cm["tau_stop"] else 0.0
                for it in dl20_nonrel
            )
        return {"ver": h7_ver, "full": h7_full, "r1_1h_stop": h7_1h_stop, "rec0": h7_rec0, "dl20_fp": fp_dl20}

    v21_4b_h7 = _eval_scry_h7("scry_v21_4b")
    v21_08b_h7 = _eval_scry_h7("scry_v21_08b")
    v21_h7_ver, v21_h7_full, v21_h7_1h_stop, v21_h7_rec0, dl20_fp = (
        v21_4b_h7["ver"],
        v21_4b_h7["full"],
        v21_4b_h7["r1_1h_stop"],
        v21_4b_h7["rec0"],
        v21_4b_h7["dl20_fp"],
    )

    ext_h7_ver, ext_h7_full = {}, {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        ec = cals["external"][ea]
        tau_s = float(ec["tau_stop_ext_oof_kish"])
        pm1 = _pm(ea, "mixed_1h_4h_sealed_intact_d20")
        pm0 = _pm(ea, "mixed_1h_4h_sealed_suff0_d20")
        vav = [1.0 if max(apply_external_affine_sigmoid(pm1[sid]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0.0 for sid in ver_s1_ids]
        vav.extend(1.0 if max(apply_external_affine_sigmoid(pm0[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) < tau_s else 0.0 for it in ver_s0_items)
        ext_h7_ver[ea] = [vav]
        fav = [1.0 if max(apply_external_affine_sigmoid(pm1[str(sid)]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0.0 for sid in ms_view["suff1_item_ids"]]
        fav.extend(1.0 if max(apply_external_affine_sigmoid(pm0[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) < tau_s else 0.0 for it in ms_view["suff0_items"])
        ext_h7_full[ea] = [fav]

    h7_cis = {ea: paired_item_mean_ci(ext_h7_ver[ea], v21_h7_ver, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for ea in REQUIRED_V21_EXTERNAL_ARMS}
    h7_full_cis = {ea: paired_item_mean_ci(ext_h7_full[ea], v21_h7_full, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for ea in REQUIRED_V21_EXTERNAL_ARMS}
    h7_oof_ok = all(float(cals["scry"]["scry_v21_4b"][sd]["mixed_1hop"].get("head2_clopper_pearson_90_lcb", 0.0)) >= 0.90 - 1e-9 for sd in SEEDS)
    h7_pass = bool(h7_oof_ok and h7_cis["qwen3_reranker_4b"]["boot_95_ci_pp"][0] > 0.0 and h7_cis["jina_v3_5"]["boot_95_ci_pp"][0] > 0.0)

    mh_sealed_items = list(sealed["hotpotqa_sealed_d20"]) + list(sealed["2wiki_sealed_d20"])
    v21_mh_kg, v21_mh_f1, v21_mh_f2, v2_mh_kg, v2_mh_f1, v2_mh_f2 = [], [], [], [], [], []
    v21_08_mh_kg, v21_08_mh_f1, v21_08_mh_f2, v2_08_mh_kg, v2_08_mh_f1, v2_08_mh_f2 = [], [], [], [], [], []
    for sd in SEEDS:
        pm21 = _pm(f"scry_v21_4b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        pm2 = _pm(f"scry_v2_4b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        cm21 = cals["scry"]["scry_v21_4b"][sd]["mixed_1hop"]
        dc2 = cals["v2_4b_default"][sd]
        ak, af1, af2, bk, bf1, bf2 = [], [], [], [], [], []

        pm21_08 = _pm(f"scry_v21_08b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        pm2_08 = _pm(f"scry_v2_08b_seed{sd}", "mixed_1h_4h_sealed_intact_d20")
        cm21_08 = cals["scry"]["scry_v21_08b"][sd]["mixed_1hop"]
        dc2_08 = cals["scry"]["scry_v2_08b"][sd]["default"]
        ak8, af18, af28, bk8, bf18, bf28 = [], [], [], [], [], []

        for it in mh_sealed_items:
            iid = str(it["item_id"])
            k_g = max(1, min(4, len(it["gold_indices"])))
            d21 = decode_head1b_v21_modes(pm21[iid]["top8_indices"], pm21[iid]["raw_subset_logits_162"], temperature=cm21["t_set"], k_gold=k_g, card_bias=cm21["set_card_bias"], utility="u_1_4")
            d2 = decode_head1b_modes(pm2[iid]["top8_indices"], pm2[iid]["raw_subset_logits_162"], temperature=dc2["t_set"], k_gold=k_g, card_bias=dc2["set_card_bias"])
            ak.append(exact_set_em(d21["fixed_k_gold"], it["gold_indices"]))
            af1.append(exact_set_em(d21["bayes_f1"], it["gold_indices"]))
            af2.append(chain_recall(d21["bayes_f2"], it["gold_indices"]))
            bk.append(exact_set_em(d2["fixed_k_gold"], it["gold_indices"]))
            bf1.append(exact_set_em(d2["bayes_f1"], it["gold_indices"]))
            bf2.append(chain_recall(d2["bayes_f2"], it["gold_indices"]))

            d21_8 = decode_head1b_v21_modes(pm21_08[iid]["top8_indices"], pm21_08[iid]["raw_subset_logits_162"], temperature=cm21_08["t_set"], k_gold=k_g, card_bias=cm21_08["set_card_bias"], utility="u_1_4")
            d2_8 = decode_head1b_modes(pm2_08[iid]["top8_indices"], pm2_08[iid]["raw_subset_logits_162"], temperature=dc2_08["t_set"], k_gold=k_g, card_bias=dc2_08["set_card_bias"])
            ak8.append(exact_set_em(d21_8["fixed_k_gold"], it["gold_indices"]))
            af18.append(exact_set_em(d21_8["bayes_f1"], it["gold_indices"]))
            af28.append(chain_recall(d21_8["bayes_f2"], it["gold_indices"]))
            bk8.append(exact_set_em(d2_8["fixed_k_gold"], it["gold_indices"]))
            bf18.append(exact_set_em(d2_8["bayes_f1"], it["gold_indices"]))
            bf28.append(chain_recall(d2_8["bayes_f2"], it["gold_indices"]))

        v21_mh_kg.append(ak)
        v21_mh_f1.append(af1)
        v21_mh_f2.append(af2)
        v2_mh_kg.append(bk)
        v2_mh_f1.append(bf1)
        v2_mh_f2.append(bf2)
        v21_08_mh_kg.append(ak8)
        v21_08_mh_f1.append(af18)
        v21_08_mh_f2.append(af28)
        v2_08_mh_kg.append(bk8)
        v2_08_mh_f1.append(bf18)
        v2_08_mh_f2.append(bf28)

    h8_kg_ci = paired_item_mean_ci(v2_mh_kg, v21_mh_kg, margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h8_f2_ci = paired_item_mean_ci(v2_mh_f2, v21_mh_f2, margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h8_f1_ci = paired_item_mean_ci(v2_mh_f1, v21_mh_f1, margin_pp=2.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
    h8_pass = bool(h8_f2_ci["boot_95_ci_pp"][0] > -1.5 and h8_f1_ci["boot_95_ci_pp"][0] > -2.5)

    em08_bar = np.asarray(v21_08b_mix["em"]).mean(axis=0)
    t108_bar = np.asarray(v21_08b_mix["t1"]).mean(axis=0)
    k08_bar = np.asarray(v21_08b_mix["k"]).mean(axis=0)
    secondary_08b: Dict[str, Any] = {
        "H4": {
            "set_em_ci": paired_item_mean_ci(v21_08b_mix["em_1c"], v21_08b_mix["em"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "f1_ci": paired_item_mean_ci(v21_08b_mix["f1_1c"], v21_08b_mix["f1"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "nq_singleton_pct": round(100.0 * float(em08_bar[nq_mask].mean()), 3),
            "nq_top1_pct": round(100.0 * float(t108_bar[nq_mask].mean()), 3),
            "msmarco_singleton_pct": round(100.0 * float(em08_bar[ms_mask].mean()), 3),
            "msmarco_top1_pct": round(100.0 * float(t108_bar[ms_mask].mean()), 3),
            "nq_ms_singleton_pct": round(100.0 * float(em08_bar[nq_ms_mask].mean()), 3),
            "nq_ms_top1_pct": round(100.0 * float(t108_bar[nq_ms_mask].mean()), 3),
            "mean_k_1h": round(float(k08_bar[is_1h_eval].mean()), 4),
            "unfiltered_1500_1h_disj_f1_pct": round(100.0 * float(np.asarray(v21_08b_mix["unfilt_1h_f1"]).mean()), 3),
        },
        "H5": {
            "set_em_ci": paired_item_mean_ci(ext_em["qwen3_reranker_4b"], v21_08b_mix["em"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "f1_ci": paired_item_mean_ci(ext_f1["qwen3_reranker_4b"], v21_08b_mix["f1"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
        },
        "H6": {
            "set_em_cis": {k: paired_item_mean_ci(v, v21_08b_mix["em"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for k, v in h6_comp_em.items()},
            "f1_cis": {k: paired_item_mean_ci(v, v21_08b_mix["f1"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for k, v in h6_comp_f1.items()},
        },
        "H7": {
            "ver_bal_acc_pct": round(100.0 * float(np.asarray(v21_08b_h7["ver"]).mean()), 3),
            "ver_1h_r1_stop_pct": round(100.0 * float(np.asarray(v21_08b_h7["r1_1h_stop"]).mean()), 3),
            "ver_suff0_esc_recall_pct": round(100.0 * float(np.asarray(v21_08b_h7["rec0"]).mean()), 3),
            "trec_dl20_rel0_false_stop_pct": round(100.0 * float(np.mean(v21_08b_h7["dl20_fp"])), 3) if v21_08b_h7["dl20_fp"] else 0.0,
            "cis_verified_all4": {ea: paired_item_mean_ci(ext_h7_ver[ea], v21_08b_h7["ver"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED) for ea in REQUIRED_V21_EXTERNAL_ARMS},
            "full_marco_secondary_bal_acc_pct": round(100.0 * float(np.asarray(v21_08b_h7["full"]).mean()), 3),
        },
        "H8": {
            "f2_cr_ci": paired_item_mean_ci(v2_08_mh_f2, v21_08_mh_f2, margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "f1_ex_ci": paired_item_mean_ci(v2_08_mh_f1, v21_08_mh_f1, margin_pp=2.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "k_gold_ci": paired_item_mean_ci(v2_08_mh_kg, v21_08_mh_kg, margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
        },
    }

    def _mask_mat(mat: Sequence[Sequence[float]], mask: Sequence[bool]) -> List[List[float]]:
        idx = [i for i, keep in enumerate(mask) if keep]
        return [[row[i] for i in idx] for row in mat]

    sensitivity_rows: Dict[str, Any] = {}
    for sp_k, marg in (("nq_sealed_d50", 2.5), ("msmarco_sealed_d50", 3.0)):
        dm = overlap["splits"][sp_k]["disjoint_mask"]
        if any(dm):
            sensitivity_rows[sp_k] = {
                "n_disjoint": sum(1 for x in dm if x),
                "n_overlap_excluded": sum(1 for x in dm if not x),
                "ci_vs_qwen3": paired_item_mean_ci(
                    _mask_mat(d50_mats[sp_k]["qwen3_reranker_4b"], dm), _mask_mat(d50_mats[sp_k]["scry_v21_4b"], dm), margin_pp=marg, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
                ),
                "ci_vs_jina": paired_item_mean_ci(
                    _mask_mat(d50_mats[sp_k]["jina_v3_5"], dm), _mask_mat(d50_mats[sp_k]["scry_v21_4b"], dm), margin_pp=marg, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
                ),
            }
    mh_disjoint_mask = list(overlap["splits"]["hotpotqa_sealed_d20"]["disjoint_mask"]) + list(overlap["splits"]["2wiki_sealed_d20"]["disjoint_mask"])
    if any(mh_disjoint_mask):
        sensitivity_rows["sealed_multihop_disjoint"] = {
            "n_disjoint": sum(1 for x in mh_disjoint_mask if x),
            "n_overlap_excluded": sum(1 for x in mh_disjoint_mask if not x),
            "f2_cr_ci": paired_item_mean_ci(_mask_mat(v2_mh_f2, mh_disjoint_mask), _mask_mat(v21_mh_f2, mh_disjoint_mask), margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "f1_ex_ci": paired_item_mean_ci(_mask_mat(v2_mh_f1, mh_disjoint_mask), _mask_mat(v21_mh_f1, mh_disjoint_mask), margin_pp=2.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
            "k_gold_ci": paired_item_mean_ci(_mask_mat(v2_mh_kg, mh_disjoint_mask), _mask_mat(v21_mh_kg, mh_disjoint_mask), margin_pp=1.5, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED),
        }

    verdicts = {"H1": h1_pass, "H2": h2_pass, "H3": h3_pass, "H4": h4_pass, "H5": h5_pass, "H6": h6_pass, "H7": h7_pass, "H8": h8_pass}
    n_pass = sum(1 for v in verdicts.values() if v)
    return {
        "stage": "v21_sealed_unseal_summary",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "receipt": dict(receipt),
        "verdicts": verdicts,
        "n_hypotheses_passed": n_pass,
        "all_8_passed": bool(n_pass == 8),
        "d50_ndcg10_pct": d50_table,
        "hypotheses": {
            "H1": {"pass": h1_pass, "cis": h1_cis},
            "H2": {"pass": h2_pass, "cis": h2_cis},
            "H3": {"pass": h3_pass, "cis_all4": h3_cis},
            "H4": {
                "pass": h4_pass,
                "set_em_ci": h4_set_ci,
                "f1_ci": h4_f1_ci,
                "nq_singleton_pct": round(100.0 * sing_nq, 3),
                "nq_top1_pct": round(100.0 * top1_nq, 3),
                "msmarco_singleton_pct": round(100.0 * sing_ms, 3),
                "msmarco_top1_pct": round(100.0 * top1_ms, 3),
                "nq_ms_singleton_pct": round(100.0 * sing_nq_ms, 3),
                "nq_ms_top1_pct": round(100.0 * top1_nq_ms, 3),
                "mean_k_1h": round(mean_k_1h, 4),
                "unfiltered_1500_1h_disj_f1_pct": round(100.0 * float(np.asarray(v21_unfilt_1h_f1).mean()), 3),
                "v2_default_1h_singleton_rate_pct": round(100.0 * float(np.asarray(v2_def_1h_sing).mean()), 3),
                "v2_default_nq_ms_singleton_rate_pct": round(100.0 * float(np.asarray(v2_def_nq_ms_sing).mean()), 3),
                "v2_default_mean_k_1h": round(float(np.asarray(v2_def_1h_k).mean()), 4),
            },
            "H5": {"pass": h5_pass, "set_em_ci": h5_set_ci, "f1_ci": h5_f1_ci},
            "H6": {"pass": h6_pass, "set_em_cis": h6_set_cis, "f1_cis": h6_f1_cis},
            "H7": {
                "pass": h7_pass,
                "oof_kish_90_lcb_ok": h7_oof_ok,
                "ver_bal_acc_pct": round(100.0 * float(np.asarray(v21_h7_ver).mean()), 3),
                "ver_1h_r1_stop_pct": round(100.0 * float(np.asarray(v21_h7_1h_stop).mean()), 3),
                "ver_suff0_esc_recall_pct": round(100.0 * float(np.asarray(v21_h7_rec0).mean()), 3),
                "trec_dl20_rel0_false_stop_pct": round(100.0 * float(np.mean(dl20_fp)), 3) if dl20_fp else 0.0,
                "cis_verified_all4": h7_cis,
                "full_marco_secondary": {"bal_acc_pct": round(100.0 * float(np.asarray(v21_h7_full).mean()), 3), "cis": h7_full_cis},
            },
            "H8": {"pass": h8_pass, "f2_cr_ci": h8_f2_ci, "f1_ex_ci": h8_f1_ci, "k_gold_ci": h8_kg_ci},
        },
        "secondary_scry_v21_08b": secondary_08b,
        "overlap_hygiene": {
            "stage1_1hop_gold_doc_counts": overlap["stage1_1hop_gold_doc_counts"],
            "stage1_multihop_gold_para_count": overlap["stage1_multihop_gold_para_count"],
            "stage1_multihop_gold_title_count": overlap["stage1_multihop_gold_title_count"],
            "splits": {k: {fk: fv for fk, fv in v.items() if fk != "disjoint_mask"} for k, v in overlap["splits"].items()},
        },
        "overlap_excluded_sensitivity": sensitivity_rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate, lock, verify, or run one-shot Scry 2.1 sealed unseal.")
    p.add_argument("--calibrate-arms", action="store_true", help="Fit joint 3-seed Scry + external calibrations on v21_cal_tune (0 sealed touches).")
    p.add_argument("--create-manifest", action="store_true", help="Hash freshly trained checkpoints and calibrations into a locked V21_PRE_UNSEAL_MANIFEST.json.")
    p.add_argument("--verify-only", action="store_true", help="Verify lock offline without touching sealed data.")
    p.add_argument("--verify-checkpoints", action="store_true", help="Also hash checkpoint safetensors/heads on disk during --verify-only.")
    p.add_argument("--live-unseal", action="store_true", help="Execute live one-shot unseal on GPU.")
    p.add_argument("--confirm-unseal-v21-sealed", action="store_true", help="Explicit confirmation flag for live unseal.")
    p.add_argument("--allow-dirty-git", action="store_true", help="Skip git clean check (debugging only).")
    p.add_argument("--manifest", type=Path, default=None, help="Path to V21_PRE_UNSEAL_MANIFEST.json to verify or unseal.")
    p.add_argument("--out-manifest", type=Path, default=Path("results/v21_closure/V21_PRE_UNSEAL_MANIFEST.json"), help="Output path for --create-manifest.")
    p.add_argument("--eval-pools-dir", type=Path, default=None, help="Directory of dev/cal pools for --calibrate-arms (default: <SCRY_DATA_CACHE>/v21_eval_pools).")
    p.add_argument("--cal-out-dir", type=Path, default=Path("results/v21_closure/calibration"), help="Calibration directory for --calibrate-arms and --create-manifest.")
    p.add_argument("--v2-closure-dir", type=Path, default=Path("results/v2_closure"), help="Scry 2 closure directory containing default profile calibrations.")
    p.add_argument("--ckpt-dir", type=Path, default=None, help="Override directory containing trained checkpoints.")
    p.add_argument("--out-dir", type=Path, default=Path("results/v21_unseal"), help="Output directory for live unseal.")
    p.add_argument("--device", type=str, default="cuda:0")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.calibrate_arms:
        ep_dir = args.eval_pools_dir if args.eval_pools_dir is not None else (get_data_cache_dir() / "v21_eval_pools")
        t0 = time.time()
        cal_res = calibrate_all_v21_unseal_arms(
            eval_pools_dir=ep_dir,
            cal_out_dir=args.cal_out_dir,
            ckpt_dir=args.ckpt_dir,
            v2_closure_dir=args.v2_closure_dir,
            device=args.device,
        )
        cal_res["elapsed_sec"] = round(time.time() - t0, 2)
        print(json.dumps({"status": "CALIBRATED_V21_ARMS", **cal_res}, indent=2))
        if not (args.create_manifest or args.live_unseal or args.verify_only):
            return

    if args.create_manifest:
        build_v21_pre_unseal_manifest(
            out_path=args.out_manifest,
            ckpt_dir=args.ckpt_dir,
            v21_cal_dir=args.cal_out_dir,
            v2_closure_dir=args.v2_closure_dir,
        )
        print(
            json.dumps(
                {
                    "status": "CREATED_AND_VERIFIED_V21_MANIFEST",
                    "manifest_path": str(args.out_manifest),
                    "manifest_sha256": sha256_file(args.out_manifest),
                },
                indent=2,
            )
        )
        if not (args.live_unseal or args.verify_only):
            return

    manifest_p = args.manifest if args.manifest is not None else (
        args.out_manifest if args.create_manifest else get_default_v21_pre_unseal_manifest()
    )

    if not args.live_unseal:
        receipt = verify_v21_unseal_lock(
            manifest_path=manifest_p,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=bool(args.verify_checkpoints),
            verify_runner_code_on_disk=False,
            ckpt_dir=args.ckpt_dir,
        )
        print(
            json.dumps(
                {
                    "status": "VERIFIED_OFFLINE",
                    "manifest_sha256": receipt["manifest_sha256"],
                    "matches_archived_manifest": receipt["manifest_sha256"] == EXPECTED_V21_MANIFEST_SHA256,
                    "checkpoints_verified_on_disk": receipt["checkpoints_verified_on_disk"],
                    "n_checkpoints_verified": receipt["n_checkpoints_verified"],
                    "n_calibration_files_hashed": receipt["n_calibration_files_hashed"],
                    "v21_sealed_eval_count": receipt["v21_sealed_eval_count"],
                },
                indent=2,
            )
        )
        return

    if not args.confirm_unseal_v21_sealed:
        raise V21UnsealError("Refusing live unseal without explicit --confirm-unseal-v21-sealed flag.")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_p = out_dir / DEFAULT_V21_UNSEAL_RECEIPT.name
    receipt = verify_v21_unseal_lock(
        manifest_path=manifest_p,
        check_git_clean=not bool(args.allow_dirty_git),
        write_receipt=True,
        receipt_path=receipt_p,
        verify_checkpoints_on_disk=True,
        verify_runner_code_on_disk=False,
        live_out_dir=out_dir,
        ckpt_dir=args.ckpt_dir,
    )
    pools = unseal_v21_sealed_pools(
        manifest_path=manifest_p,
        verified_receipt=receipt,
        device=args.device,
        cache_dir=out_dir / "sealed_pools",
        receipt_path=receipt_p,
    )

    manifest = json.loads(Path(manifest_p).read_text(encoding="utf-8"))
    cals = load_locked_v21_calibrations(manifest, root=_REPO_ROOT)
    raw_root = out_dir / "raw_preds"
    d50_pool_names = (
        "nq_sealed_d50",
        "msmarco_sealed_d50",
        "fiqa_sealed_d50",
        "scidocs_sealed_d50",
        "trec_dl20_sealed_d50",
    )
    d20_pool_specs = (
        ("mixed_1h_4h_sealed_intact_d20", pools["mixed_1h_4h_sealed_intact_d20"]),
        ("mixed_1h_4h_sealed_suff0_d20", pools["mixed_1h_4h_sealed_suff_view_d20"]["suff0_items"]),
        ("trec_dl20_verified_nonrel_d20", pools["trec_dl20_verified_nonrel_d20"]),
    )
    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32

    for grp in REQUIRED_V21_CHECKPOINT_GROUPS:
        for ent in manifest["checkpoints"][grp]:
            tag = str(ent["label"])
            cdir = resolve_packaged_v21_checkpoint_dir(_REPO_ROOT, ent["checkpoint_dir"], ckpt_dir=args.ckpt_dir)
            bs20 = int(ent.get("bs_d20", 16))
            bs50 = int(ent.get("bs_d50", 8))
            arm_dir = raw_root / tag
            arm_dir.mkdir(parents=True, exist_ok=True)
            todo: List[Tuple[str, Sequence[Mapping[str, Any]], bool, int]] = []
            for pn in d50_pool_names:
                if not (arm_dir / f"{pn}.json").is_file():
                    todo.append((pn, pools[pn], True, bs50))
            for pn, plist in d20_pool_specs:
                if not (arm_dir / f"{pn}.json").is_file():
                    todo.append((pn, plist, False, bs20))
            if todo:
                model = ScryModel.from_checkpoint(cdir, device=args.device, dtype=dtype)
                model.eval()
                try:
                    for pn, items, use_flex, bs in todo:
                        preds = model.predict_pool_batch(
                            [str(it["question"]) for it in items],
                            [[str(c["formatted"]) for c in it["candidates"]] for it in items],
                            cand_bi_use_flex=bool(use_flex),
                            batch_size=int(bs),
                            decode_spans=False,
                        )
                        recs = [strip_pred_record(it, pr, True) for it, pr in zip(items, preds)]
                        _write_json_compact(arm_dir / f"{pn}.json", {"pool_name": pn, "tag": tag, "item_count": len(recs), "items": recs})
                finally:
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        arm_dir = raw_root / ea
        arm_dir.mkdir(parents=True, exist_ok=True)
        todo_e: List[Tuple[str, Sequence[Mapping[str, Any]]]] = []
        for pn in d50_pool_names:
            if not (arm_dir / f"{pn}.json").is_file():
                todo_e.append((pn, pools[pn]))
        for pn, plist in d20_pool_specs:
            if not (arm_dir / f"{pn}.json").is_file():
                todo_e.append((pn, plist))
        if todo_e:
            ext = build_external_reranker(ea, device=args.device, dtype=dtype)
            try:
                for pn, items in todo_e:
                    preds = _call_external_batch(
                        ext,
                        [str(it["question"]) for it in items],
                        [[str(c["formatted"]) for c in it["candidates"]] for it in items],
                        batch_size=16,
                    )
                    recs = [strip_pred_record(it, pr, False) for it, pr in zip(items, preds)]
                    _write_json_compact(arm_dir / f"{pn}.json", {"pool_name": pn, "arm": ea, "item_count": len(recs), "items": recs})
            finally:
                del ext
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    summary = evaluate_v21_sealed_summary(pools, raw_root, cals, receipt)
    out_summary = out_dir / "v21_unseal_summary.json"
    write_json(out_summary, summary)
    print(f"[run_v21_sealed_unseal] Saved live unseal summary ({summary['n_hypotheses_passed']}/8 PASS) -> {out_summary}")


if __name__ == "__main__":
    main()
