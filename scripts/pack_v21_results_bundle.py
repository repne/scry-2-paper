#!/usr/bin/env python3
"""Pack raw Scry 2.1 GPU outputs into compact per-item `artifacts/v21_results/*.json.gz` bundles.

Reads raw per-item predictions and calibration files from a completed Scry 2.1 run directory
(`results/v21_*`, `data_cache/v21/`) and writes three deterministic gzip-compressed JSON bundles:
  1. `artifacts/v21_results/v21_sealed.json.gz`
  2. `artifacts/v21_results/v21_dev.json.gz`
  3. `artifacts/v21_results/v21_ablations_and_systems.json.gz`

When authoritative summary files (`v21_unseal_summary.json`, `v21_phase2_summary.json`) are
present in the source directory, verifies 0.000 pp drift (`<= 1e-6`) on every headline metric
and 10,000-draw paired bootstrap 95% CI before writing `artifacts/SHA256SUMS.json`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scry.artifacts import generate_sha256_manifest
from scry.config import sha256_file
from scry.data.v21_pools import get_verified_suff_view_slices
from scry.data.v21_unseal import resolve_packaged_v21_calibration_path
from scry.eval.metrics import select_dynamic_indices, select_topk_indices
from scry.eval.v2_eval import decode_head1b_modes, paired_item_mean_ci
from scry.eval.v21_calibration import (
    apply_external_affine_sigmoid,
    apply_head2_platt,
    chain_recall,
    compute_mrr_at_k,
    compute_ndcg_cut_k,
    compute_pool_ceiling_ndcg_cut_k,
    decode_head1b_v21_modes,
    decode_head1c_v21_count,
    exact_set_em,
    stratified_equal_weight_paired_ci,
    unified_minimal_set_em,
    unified_passage_f1,
)

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261211
EXTERNAL_ARMS = ("bge_v2_m3", "jina_v3_5", "qwen3_reranker_4b", "qrranker_4b")
SEEDS = (42, 43, 44)


def _write_gzip_json(path: Path, payload: Mapping[str, Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_f, mtime=0) as gz:
            gz.write(raw)
    return path.stat().st_size


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pm(path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(r["item_id"]): r for r in _load_json(path)["items"]}


def _resolve_cal_json(src_root: Path, raw_rel: str) -> Any:
    cand = src_root / raw_rel
    if cand.is_file():
        return _load_json(cand)
    pkg = resolve_packaged_v21_calibration_path(src_root, raw_rel)
    if pkg.is_file():
        return _load_json(pkg)
    pkg_repo = resolve_packaged_v21_calibration_path(_REPO_ROOT, raw_rel)
    return _load_json(pkg_repo)


def _load_cals(manifest: Mapping[str, Any], src_root: Path) -> Dict[str, Any]:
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
            cal_doc = _resolve_cal_json(src_root, ent["calibration_json_path"])
            scry_cals[fam_key][sd] = cal_doc.get("profiles", cal_doc) if isinstance(cal_doc, dict) else cal_doc
            if grp == "scry_v2_4b_3seed":
                tc = _resolve_cal_json(src_root, ent["v2_default_tune_cal_path"])
                cc = _resolve_cal_json(src_root, ent["v2_default_closure_cal_d20_path"])
                v2_4b_default_cals[sd] = {
                    "t_set": float(tc["t_set"]),
                    "set_card_bias": [float(x) for x in cc["set_card_bias"]],
                }
    ext_oof_all = _resolve_cal_json(src_root, manifest["external_calibrations"]["stage4_external_oof_kish_cal_path"])
    ext_cals: Dict[str, Dict[str, Any]] = {}
    for ea in EXTERNAL_ARMS:
        p1_ec = _resolve_cal_json(src_root, manifest["external_calibrations"]["phase1_affine_sigmoid_cal"][ea]["path"])
        ext_cals[ea] = {
            **p1_ec,
            "tau_stop_ext_oof_kish": float(ext_oof_all[ea]["tau_stop_ext_oof_kish"]),
            "oof_kish_lcb": float(ext_oof_all[ea]["oof_kish"]["clopper_pearson_90_lcb"]),
        }
    return {"scry": scry_cals, "v2_4b_default": v2_4b_default_cals, "external": ext_cals}


def _compute_d50_vecs(
    items: Sequence[Mapping[str, Any]],
    scores_by_item: Mapping[str, Sequence[float]],
    rel_thresh_mrr: int,
) -> Tuple[List[float], List[float]]:
    ndcgs, mrrs = [], []
    for it in items:
        dids = [str(c["doc_id"]) for c in it["candidates"]]
        sc = scores_by_item[str(it["item_id"])]
        ndcgs.append(compute_ndcg_cut_k(dids, sc, it["full_qrels"], k=10))
        mrrs.append(compute_mrr_at_k(dids, sc, it["full_qrels"], rel_threshold=rel_thresh_mrr, k=10))
    return ndcgs, mrrs


def _stage1_d50_baselines(items: Sequence[Mapping[str, Any]], rel_thresh_mrr: int) -> Dict[str, Any]:
    bm25_scores = {str(it["item_id"]): [float(c.get("bm25_score", 0.0)) for c in it["candidates"]] for it in items}
    bge_scores = {str(it["item_id"]): [float(c.get("bge_m3_score", 0.0)) for c in it["candidates"]] for it in items}
    bm_nd, bm_mr = _compute_d50_vecs(items, bm25_scores, rel_thresh_mrr)
    bg_nd, bg_mr = _compute_d50_vecs(items, bge_scores, rel_thresh_mrr)
    ceil = [
        compute_pool_ceiling_ndcg_cut_k([str(c["doc_id"]) for c in it["candidates"]], it["full_qrels"], k=10)
        for it in items
    ]
    return {
        "bm25": {"ndcg10": [bm_nd], "mrr10": [bm_mr]},
        "bge_m3": {"ndcg10": [bg_nd], "mrr10": [bg_mr]},
        "pool_ceiling_ndcg10": ceil,
    }


def _extract_wall_clock_sec(metrics_jsonl: Path, target_step: int) -> float | None:
    if not metrics_jsonl.is_file():
        return None
    by_chunk: Dict[int, float] = {}
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        step = int(row.get("step", -1))
        if step <= target_step:
            chunk_k = int(row.get("target_step", target_step))
            val = row.get("elapsed_s")
            if val is not None:
                by_chunk[chunk_k] = max(by_chunk.get(chunk_k, 0.0), float(val))
    return round(sum(by_chunk.values()), 2) if by_chunk else None


def pack_v21_sealed(src_root: Path, cals: Mapping[str, Any], unseal_dir: Optional[Path] = None) -> Dict[str, Any]:
    eff_unseal = Path(unseal_dir) if unseal_dir is not None else (src_root / "results" / "v21_unseal")
    pools_dir = eff_unseal / "sealed_pools"
    raw_dir = eff_unseal / "raw_preds"
    ref_summary = _load_json(eff_unseal / "v21_unseal_summary.json")

    d50_splits = (
        ("nq_sealed_d50", 1),
        ("msmarco_sealed_d50", 1),
        ("fiqa_sealed_d50", 1),
        ("scidocs_sealed_d50", 1),
        ("trec_dl20_sealed_d50", 2),
    )

    d50_out: Dict[str, Any] = {}
    for pk, rel_th in d50_splits:
        items = _load_json(pools_dir / f"{pk}.json")
        split_blk: Dict[str, Any] = {
            "item_ids": [str(it["item_id"]) for it in items],
            "n_items": len(items),
            "rel_thresh_mrr": rel_th,
            "arms": {},
        }
        s1 = _stage1_d50_baselines(items, rel_th)
        split_blk["pool_ceiling_ndcg10"] = s1["pool_ceiling_ndcg10"]
        split_blk["arms"]["bm25"] = s1["bm25"]
        split_blk["arms"]["bge_m3"] = s1["bge_m3"]

        for fam in ("scry_v21_4b", "scry_v21_08b", "scry_v2_4b", "scry_v2_08b", "scry_v1_4b"):
            nds, mrs = [], []
            for sd in SEEDS:
                pm = _load_pm(raw_dir / f"{fam}_seed{sd}" / f"{pk}.json")
                nd, mr = _compute_d50_vecs(items, {k: v["scores"] for k, v in pm.items()}, rel_th)
                nds.append(nd)
                mrs.append(mr)
            split_blk["arms"][fam] = {"ndcg10": nds, "mrr10": mrs}
        for ea in EXTERNAL_ARMS:
            pm = _load_pm(raw_dir / ea / f"{pk}.json")
            nd, mr = _compute_d50_vecs(items, {k: v["scores"] for k, v in pm.items()}, rel_th)
            split_blk["arms"][ea] = {"ndcg10": [nd], "mrr10": [mr]}
        d50_out[pk] = split_blk

    mixed_intact = _load_json(pools_dir / "mixed_1h_4h_sealed_intact_d20.json")
    mixed_suff_view = _load_json(pools_dir / "mixed_1h_4h_sealed_suff_view_d20.json")
    dl20_nonrel = _load_json(pools_dir / "trec_dl20_verified_nonrel_d20.json")
    hp_items = _load_json(pools_dir / "hotpotqa_sealed_d20.json")
    w2_items = _load_json(pools_dir / "2wiki_sealed_d20.json")
    overlap = _load_json(pools_dir / "overlap_hygiene.json")

    mixed_eval = [it for it in mixed_intact if (not bool(it.get("is_onehop"))) or len(it["gold_indices"]) >= 1]
    all_1h = [it for it in mixed_intact if bool(it.get("is_onehop"))]
    mixed_by_id = {str(it["item_id"]): it for it in mixed_intact}

    mixed_arms: Dict[str, Any] = {}
    for fam in ("scry_v21_4b", "scry_v21_08b"):
        em_m, f1_m, k_m, t1_m, em1c_m, f11c_m, k1c_m, uf1_m = [], [], [], [], [], [], [], []
        for sd in SEEDS:
            pm = _load_pm(raw_dir / f"{fam}_seed{sd}" / "mixed_1h_4h_sealed_intact_d20.json")
            cm = cals["scry"][fam][sd]["mixed_1hop"]
            e1, f1_v, k1, t1, e1c, f1c, k1c = [], [], [], [], [], [], []
            for it in mixed_eval:
                pr = pm[str(it["item_id"])]
                is_1h = bool(it.get("is_onehop"))
                sel = decode_head1b_v21_modes(
                    pr["top8_indices"],
                    pr["raw_subset_logits_162"],
                    temperature=cm["t_set"],
                    k_gold=1,
                    card_bias=cm["set_card_bias"],
                    utility="u_1_4",
                )["bayes_f1"]
                e1.append(unified_minimal_set_em(sel, it["gold_indices"], is_1h))
                f1_v.append(unified_passage_f1(sel, it["gold_indices"], is_1h))
                k1.append(len(sel))
                t1.append(unified_minimal_set_em(select_topk_indices(pr["scores"], k=1), it["gold_indices"], is_1h))
                kc = decode_head1c_v21_count(
                    pr["count_logits"], t_count=cm["t_count"], count_card_bias=cm["count_card_bias"], utility="u_1_4"
                )
                sc1c = select_topk_indices(pr["scores"], k=kc)
                e1c.append(unified_minimal_set_em(sc1c, it["gold_indices"], is_1h))
                f1c.append(unified_passage_f1(sc1c, it["gold_indices"], is_1h))
                k1c.append(len(sc1c))
            em_m.append(e1)
            f1_m.append(f1_v)
            k_m.append(k1)
            t1_m.append(t1)
            em1c_m.append(e1c)
            f11c_m.append(f1c)
            k1c_m.append(k1c)
            uf1 = []
            for it in all_1h:
                pr = pm[str(it["item_id"])]
                sel = decode_head1b_v21_modes(
                    pr["top8_indices"],
                    pr["raw_subset_logits_162"],
                    temperature=cm["t_set"],
                    k_gold=1,
                    card_bias=cm["set_card_bias"],
                    utility="u_1_4",
                )["bayes_f1"]
                uf1.append(unified_passage_f1(sel, it["gold_indices"], True))
            uf1_m.append(uf1)
        mixed_arms[f"{fam}__head1b_f1"] = {
            "em": em_m,
            "f1": f1_m,
            "k": k_m,
            "top1": t1_m,
            "unfilt_1h_f1": uf1_m,
        }
        mixed_arms[f"{fam}__head1c_cal"] = {"em": em1c_m, "f1": f11c_m, "k": k1c_m}

    v2_def_em, v2_def_f1, v2_def_k = [], [], []
    for sd in SEEDS:
        pm2 = _load_pm(raw_dir / f"scry_v2_4b_seed{sd}" / "mixed_1h_4h_sealed_intact_d20.json")
        dc2 = cals["v2_4b_default"][sd]
        e2, f2, k2 = [], [], []
        for it in mixed_eval:
            pr = pm2[str(it["item_id"])]
            is_1h = bool(it.get("is_onehop"))
            sel = decode_head1b_modes(
                pr["top8_indices"],
                pr["raw_subset_logits_162"],
                temperature=dc2["t_set"],
                k_gold=1,
                card_bias=dc2["set_card_bias"],
            )["bayes_f1"]
            e2.append(unified_minimal_set_em(sel, it["gold_indices"], is_1h))
            f2.append(unified_passage_f1(sel, it["gold_indices"], is_1h))
            k2.append(len(sel))
        v2_def_em.append(e2)
        v2_def_f1.append(f2)
        v2_def_k.append(k2)
    mixed_arms["scry_v2_4b__default"] = {"em": v2_def_em, "f1": v2_def_f1, "k": v2_def_k}

    v1_em, v1_f1, v1_k = [], [], []
    for sd in SEEDS:
        pm = _load_pm(raw_dir / f"scry_v1_4b_seed{sd}" / "mixed_1h_4h_sealed_intact_d20.json")
        tau_v1 = float(cals["scry"]["scry_v1_4b"][sd]["mixed_1hop"]["tau_f1_1_4"])
        ev, fv, kv = [], [], []
        for it in mixed_eval:
            pr = pm[str(it["item_id"])]
            sel = select_dynamic_indices(pr["scores"], probs=pr["probs"], tau_sel=tau_v1, min_k=1, max_k=4)
            ev.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            fv.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            kv.append(len(sel))
        v1_em.append(ev)
        v1_f1.append(fv)
        v1_k.append(kv)
    mixed_arms["scry_v1_4b__tau_f1_1_4"] = {"em": v1_em, "f1": v1_f1, "k": v1_k}

    for ea in EXTERNAL_ARMS:
        ec = cals["external"][ea]
        pm = _load_pm(raw_dir / ea / "mixed_1h_4h_sealed_intact_d20.json")
        er, fr, kr = [], [], []
        for it in mixed_eval:
            sc = pm[str(it["item_id"])]["scores"]
            sel = select_dynamic_indices(
                sc, probs=apply_external_affine_sigmoid(sc, ec["a0"], ec["a1"], ec["b0"]), tau_sel=ec["tau_ext"], min_k=1, max_k=4
            )
            er.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            fr.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            kr.append(len(sel))
        mixed_arms[ea] = {"em": [er], "f1": [fr], "k": [kr]}

    # H7 sufficiency vectors (exact ordering matching v21_unseal_eval.py)
    ver_s1_items, ver_s0_items = get_verified_suff_view_slices(mixed_intact, mixed_suff_view, exclude_msmarco=True)
    ver_s1_ids = [str(it["item_id"]) for it in ver_s1_items]
    full_s1_ids = [str(sid) for sid in mixed_suff_view["suff1_item_ids"]]
    full_s0_items = list(mixed_suff_view["suff0_items"])

    h7_arms: Dict[str, Any] = {}
    for fam in ("scry_v21_4b", "scry_v21_08b"):
        ver_m, full_m, dl20_m = [], [], []
        for sd in SEEDS:
            pm1 = _load_pm(raw_dir / f"{fam}_seed{sd}" / "mixed_1h_4h_sealed_intact_d20.json")
            pm0 = _load_pm(raw_dir / f"{fam}_seed{sd}" / "mixed_1h_4h_sealed_suff0_d20.json")
            pmdl = _load_pm(raw_dir / f"{fam}_seed{sd}" / "trec_dl20_verified_nonrel_d20.json")
            cm = cals["scry"][fam][sd]["mixed_1hop"]
            st, sb, ts = cm["suff_temperature"], cm["suff_bias"], cm["tau_stop"]
            va = [1 if apply_head2_platt(pm1[sid]["suff_logit"], st, sb) >= ts else 0 for sid in ver_s1_ids]
            va.extend(1 if apply_head2_platt(pm0[str(it["item_id"])]["suff_logit"], st, sb) < ts else 0 for it in ver_s0_items)
            fa = [1 if apply_head2_platt(pm1[sid]["suff_logit"], st, sb) >= ts else 0 for sid in full_s1_ids]
            fa.extend(1 if apply_head2_platt(pm0[str(it["item_id"])]["suff_logit"], st, sb) < ts else 0 for it in full_s0_items)
            dl = [1 if apply_head2_platt(pmdl[str(it["item_id"])]["suff_logit"], st, sb) >= ts else 0 for it in dl20_nonrel]
            ver_m.append(va)
            full_m.append(fa)
            dl20_m.append(dl)
        h7_arms[fam] = {
            "ver_acc": ver_m,
            "full_acc": full_m,
            "dl20_false_stop": dl20_m,
            "oof_kish_90_lcbs": [
                float(cals["scry"][fam][sd]["mixed_1hop"]["head2_clopper_pearson_90_lcb"]) for sd in SEEDS
            ],
        }

    for ea in EXTERNAL_ARMS:
        ec = cals["external"][ea]
        tau_s = float(ec["tau_stop_ext_oof_kish"])
        pm1 = _load_pm(raw_dir / ea / "mixed_1h_4h_sealed_intact_d20.json")
        pm0 = _load_pm(raw_dir / ea / "mixed_1h_4h_sealed_suff0_d20.json")
        pmdl = _load_pm(raw_dir / ea / "trec_dl20_verified_nonrel_d20.json")
        va = [
            1 if max(apply_external_affine_sigmoid(pm1[sid]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0
            for sid in ver_s1_ids
        ]
        va.extend(
            1 if max(apply_external_affine_sigmoid(pm0[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) < tau_s else 0
            for it in ver_s0_items
        )
        fa = [
            1 if max(apply_external_affine_sigmoid(pm1[sid]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0
            for sid in full_s1_ids
        ]
        fa.extend(
            1 if max(apply_external_affine_sigmoid(pm0[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) < tau_s else 0
            for it in full_s0_items
        )
        dl = [
            1 if max(apply_external_affine_sigmoid(pmdl[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0
            for it in dl20_nonrel
        ]
        h7_arms[ea] = {
            "ver_acc": [va],
            "full_acc": [fa],
            "dl20_false_stop": [dl],
            "oof_kish_90_lcb": float(ec["oof_kish_lcb"]),
        }

    # H8 sealed multi-hop (HotpotQA 500 + 2Wiki 500)
    mh_items = list(hp_items) + list(w2_items)
    h8_arms: Dict[str, Any] = {}
    for fam, mode_key in (
        ("scry_v21_4b", "mixed_1hop"),
        ("scry_v2_4b", "v2_default"),
        ("scry_v21_08b", "mixed_1hop"),
        ("scry_v2_08b", "v2_default"),
    ):
        kg_m, f1_m, f2_m = [], [], []
        for sd in SEEDS:
            pm = _load_pm(raw_dir / f"{fam}_seed{sd}" / "mixed_1h_4h_sealed_intact_d20.json")
            kg_v, f1_v, f2_v = [], [], []
            for it in mh_items:
                iid = str(it["item_id"])
                k_g = max(1, min(4, len(it["gold_indices"])))
                if mode_key == "mixed_1hop":
                    cm = cals["scry"][fam][sd]["mixed_1hop"]
                    dec = decode_head1b_v21_modes(
                        pm[iid]["top8_indices"],
                        pm[iid]["raw_subset_logits_162"],
                        temperature=cm["t_set"],
                        k_gold=k_g,
                        card_bias=cm["set_card_bias"],
                        utility="u_1_4",
                    )
                else:
                    dc = cals["v2_4b_default"][sd] if fam == "scry_v2_4b" else cals["scry"][fam][sd]["default"]
                    dec = decode_head1b_modes(
                        pm[iid]["top8_indices"],
                        pm[iid]["raw_subset_logits_162"],
                        temperature=dc["t_set"],
                        k_gold=k_g,
                        card_bias=dc["set_card_bias"],
                    )
                kg_v.append(int(exact_set_em(dec["fixed_k_gold"], it["gold_indices"])))
                f1_v.append(int(exact_set_em(dec["bayes_f1"], it["gold_indices"])))
                f2_v.append(int(chain_recall(dec["bayes_f2"], it["gold_indices"])))
            kg_m.append(kg_v)
            f1_m.append(f1_v)
            f2_m.append(f2_v)
        out_k = f"{fam}__{mode_key}"
        h8_arms[out_k] = {"k_gold": kg_m, "f1_ex": f1_m, "f2_cr": f2_m}

    for ea in EXTERNAL_ARMS:
        pm = _load_pm(raw_dir / ea / "mixed_1h_4h_sealed_intact_d20.json")
        kg_v = [
            int(exact_set_em(select_topk_indices(pm[str(it["item_id"])]["scores"], k=len(it["gold_indices"])), it["gold_indices"]))
            for it in mh_items
        ]
        h8_arms[ea] = {"k_gold": [kg_v]}

    # Assert 0.000 pp drift vs authoritative v21_unseal_summary.json!
    def _chk(lbl: str, a: float, b: float) -> None:
        if abs(float(a) - float(b)) > 1e-6:
            raise AssertionError(f"[v21_sealed drift] {lbl}: {a} != {b}")

    for pk, _ in d50_splits:
        for arm_k, ref_v in ref_summary["d50_ndcg10_pct"][pk].items():
            got = round(100.0 * float(np.asarray(d50_out[pk]["arms"][arm_k]["ndcg10"]).mean()), 3)
            _chk(f"d50.{pk}.{arm_k}", got, ref_v)

    for ea in ("qwen3_reranker_4b", "jina_v3_5"):
        c1 = paired_item_mean_ci(
            d50_out["nq_sealed_d50"]["arms"][ea]["ndcg10"],
            d50_out["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
            margin_pp=2.5,
            n_boot=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        )
        _chk(f"H1.{ea}.lo", c1["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H1"]["cis"][ea]["boot_95_ci_pp"][0])
        c2 = paired_item_mean_ci(
            d50_out["msmarco_sealed_d50"]["arms"][ea]["ndcg10"],
            d50_out["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
            margin_pp=3.0,
            n_boot=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        )
        _chk(f"H2.{ea}.lo", c2["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H2"]["cis"][ea]["boot_95_ci_pp"][0])

    c3 = stratified_equal_weight_paired_ci(
        d50_out["fiqa_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50_out["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50_out["scidocs_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50_out["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("H3.lo", c3["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H3"]["cis_all4"]["qwen3_reranker_4b"]["boot_95_ci_pp"][0])

    c4 = paired_item_mean_ci(
        mixed_arms["scry_v21_4b__head1c_cal"]["em"],
        mixed_arms["scry_v21_4b__head1b_f1"]["em"],
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("H4.em.lo", c4["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H4"]["set_em_ci"]["boot_95_ci_pp"][0])
    c7 = paired_item_mean_ci(
        h7_arms["jina_v3_5"]["ver_acc"], h7_arms["scry_v21_4b"]["ver_acc"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
    )
    _chk("H7.jina.lo", c7["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H7"]["cis_verified_all4"]["jina_v3_5"]["boot_95_ci_pp"][0])
    c8 = paired_item_mean_ci(
        h8_arms["scry_v2_4b__v2_default"]["f1_ex"],
        h8_arms["scry_v21_4b__mixed_1hop"]["f1_ex"],
        margin_pp=2.5,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("H8.f1.lo", c8["boot_95_ci_pp"][0], ref_summary["hypotheses"]["H8"]["f1_ex_ci"]["boot_95_ci_pp"][0])

    return {
        "schema_version": 1,
        "bootstrap_n": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "d50": d50_out,
        "mixed_1h_4h_sealed": {
            "item_ids": [str(it["item_id"]) for it in mixed_eval],
            "datasets": [str(it["dataset"]) for it in mixed_eval],
            "is_onehop": [bool(it.get("is_onehop")) for it in mixed_eval],
            "n_gold": [len(it["gold_indices"]) for it in mixed_eval],
            "n_unfiltered_1h": len(all_1h),
            "arms": mixed_arms,
        },
        "head2_sufficiency": {
            "n_ver_suff1": len(ver_s1_ids),
            "n_ver_suff0": len(ver_s0_items),
            "ver_suff1_is_onehop": [bool(mixed_by_id[sid].get("is_onehop")) for sid in ver_s1_ids],
            "n_full_suff1": len(full_s1_ids),
            "n_full_suff0": len(full_s0_items),
            "n_dl20_nonrel": len(dl20_nonrel),
            "arms": h7_arms,
        },
        "multihop_sealed": {
            "item_ids": [str(it["item_id"]) for it in mh_items],
            "datasets": ["hotpotqa"] * len(hp_items) + ["2wiki"] * len(w2_items),
            "n_gold": [len(it["gold_indices"]) for it in mh_items],
            "arms": h8_arms,
        },
        "overlap_hygiene": {
            "stage1_1hop_gold_doc_counts": overlap["stage1_1hop_gold_doc_counts"],
            "stage1_multihop_gold_para_count": overlap["stage1_multihop_gold_para_count"],
            "stage1_multihop_gold_title_count": overlap["stage1_multihop_gold_title_count"],
            "splits": {
                k: {
                    "n_total": int(v["n_total"]),
                    "n_overlap": int(v["n_overlap"]),
                    "n_disjoint": int(v["n_disjoint"]),
                    "overlap_pct": float(v["overlap_pct"]),
                    "disjoint_mask": [bool(x) for x in v["disjoint_mask"]],
                }
                for k, v in overlap["splits"].items()
            },
        },
    }


def pack_v21_dev(src_root: Path, cals: Mapping[str, Any]) -> Dict[str, Any]:
    p0_dir = src_root / "data_cache" / "v21" / "phase0_pools"
    p1_dir = src_root / "results" / "v21_phase1"
    p2_dir = src_root / "results" / "v21_phase2"
    ref_summary = _load_json(p2_dir / "v21_phase2_summary.json")
    s2 = _load_json(p2_dir / "stage2_selection.json")
    s3 = _load_json(p2_dir / "stage3_selection.json")

    eval_dirs = {
        "scry_v21_4b": {
            42: p2_dir / "stage3_4b_seed42" / "eval_step_1200" / "raw_preds",
            43: p2_dir / "stage4_replicates" / "scry_v21_4b_seed43" / "eval_final" / "raw_preds",
            44: p2_dir / "stage4_replicates" / "scry_v21_4b_seed44" / "eval_final" / "raw_preds",
        },
        "scry_v21_08b": {
            42: p2_dir / "stage2_08b" / "screen_r30_seed42" / "eval_step_800" / "raw_preds",
            43: p2_dir / "stage4_replicates" / "scry_v21_08b_seed43" / "eval_final" / "raw_preds",
            44: p2_dir / "stage4_replicates" / "scry_v21_08b_seed44" / "eval_final" / "raw_preds",
        },
    }

    d50_splits = (
        ("nq_dev", "nq_dev_d50", 1),
        ("msmarco_dev", "msmarco_dev_d50", 1),
        ("scifact_dev", "scifact_dev_d50", 1),
        ("trec_dl19_dev", "trec_dl19_dev_d50", 2),
    )
    d50_out: Dict[str, Any] = {}
    for sp_name, pk, rel_th in d50_splits:
        items = _load_json(p0_dir / f"{pk}.json")
        s1 = _stage1_d50_baselines(items, rel_th)
        arms: Dict[str, Any] = {"bm25": s1["bm25"], "bge_m3": s1["bge_m3"]}
        for fam in ("scry_v21_4b", "scry_v21_08b"):
            nds, mrs = [], []
            for sd in SEEDS:
                pm = _load_pm(eval_dirs[fam][sd] / f"{pk}.json")
                nd, mr = _compute_d50_vecs(items, {k: v["scores"] for k, v in pm.items()}, rel_th)
                nds.append(nd)
                mrs.append(mr)
            arms[fam] = {"ndcg10": nds, "mrr10": mrs}
        for fam in ("scry_v2_4b", "scry_v2_08b", "scry_v1_4b"):
            nds, mrs = [], []
            for sd in SEEDS:
                pm = _load_pm(p1_dir / "raw_preds" / f"{fam}_seed{sd}" / f"{pk}.json")
                nd, mr = _compute_d50_vecs(items, {k: v["scores"] for k, v in pm.items()}, rel_th)
                nds.append(nd)
                mrs.append(mr)
            arms[fam] = {"ndcg10": nds, "mrr10": mrs}
        for ea in EXTERNAL_ARMS:
            pm = _load_pm(p1_dir / "raw_preds" / ea / f"{pk}.json")
            nd, mr = _compute_d50_vecs(items, {k: v["scores"] for k, v in pm.items()}, rel_th)
            arms[ea] = {"ndcg10": [nd], "mrr10": [mr]}
        d50_out[sp_name] = {
            "n_items": len(items),
            "pool_ceiling_ndcg10": s1["pool_ceiling_ndcg10"],
            "arms": arms,
        }

    # Mixed-1h-4h-dev set selection (N=2,000) & Head 2 verified sufficiency (N=1,500)
    mixed_items = _load_json(p0_dir / "mixed_1h_4h_dev_intact_d20.json")
    ms_view = _load_json(p0_dir / "mixed_1h_4h_dev_suff_view_d20.json")
    ver_s1_items, ver_s0_items = get_verified_suff_view_slices(mixed_items, ms_view, exclude_msmarco=True)
    ver_s1_ids = [str(it["item_id"]) for it in ver_s1_items]
    mixed_by_id = {str(it["item_id"]): it for it in mixed_items}

    mixed_arms: Dict[str, Any] = {}
    h2_arms: Dict[str, Any] = {}
    for fam in ("scry_v21_4b", "scry_v21_08b"):
        em_m, f1_m, k_m, t1_m, e1c_m, f1c_m, h2_m = [], [], [], [], [], [], []
        for sd in SEEDS:
            pm1 = _load_pm(eval_dirs[fam][sd] / "mixed_1h_4h_dev_intact_d20.json")
            pm0 = _load_pm(eval_dirs[fam][sd] / "mixed_1h_4h_dev_suff0_d20.json")
            cm = cals["scry"][fam][sd]["mixed_1hop"]
            e1, f1v, k1, t1, e1c, f1c = [], [], [], [], [], []
            for it in mixed_items:
                pr = pm1[str(it["item_id"])]
                is_1h = bool(it.get("is_onehop"))
                sel = decode_head1b_v21_modes(
                    pr["top8_indices"],
                    pr["raw_subset_logits_162"],
                    temperature=cm["t_set"],
                    k_gold=1,
                    card_bias=cm["set_card_bias"],
                    utility="u_1_4",
                )["bayes_f1"]
                e1.append(unified_minimal_set_em(sel, it["gold_indices"], is_1h))
                f1v.append(unified_passage_f1(sel, it["gold_indices"], is_1h))
                k1.append(len(sel))
                t1.append(unified_minimal_set_em(select_topk_indices(pr["scores"], k=1), it["gold_indices"], is_1h))
                kc = decode_head1c_v21_count(
                    pr["count_logits"], t_count=cm["t_count"], count_card_bias=cm["count_card_bias"], utility="u_1_4"
                )
                sc1c = select_topk_indices(pr["scores"], k=kc)
                e1c.append(unified_minimal_set_em(sc1c, it["gold_indices"], is_1h))
                f1c.append(unified_passage_f1(sc1c, it["gold_indices"], is_1h))
            em_m.append(e1)
            f1_m.append(f1v)
            k_m.append(k1)
            t1_m.append(t1)
            e1c_m.append(e1c)
            f1c_m.append(f1c)
            st, sb, ts = cm["suff_temperature"], cm["suff_bias"], cm["tau_stop"]
            va = [1 if apply_head2_platt(pm1[sid]["suff_logit"], st, sb) >= ts else 0 for sid in ver_s1_ids]
            va.extend(1 if apply_head2_platt(pm0[str(it["item_id"])]["suff_logit"], st, sb) < ts else 0 for it in ver_s0_items)
            h2_m.append(va)
        mixed_arms[f"{fam}__head1b_f1"] = {"em": em_m, "f1": f1_m, "k": k_m, "top1": t1_m}
        mixed_arms[f"{fam}__head1c_cal"] = {"em": e1c_m, "f1": f1c_m}
        h2_arms[fam] = {"ver_acc": h2_m}

    for ea in EXTERNAL_ARMS:
        ec = cals["external"][ea]
        pm1 = _load_pm(p1_dir / "raw_preds" / ea / "mixed_1h_4h_dev_intact_d20.json")
        pm0 = _load_pm(p1_dir / "raw_preds" / ea / "mixed_1h_4h_dev_suff0_d20.json")
        er, fr, kr = [], [], []
        for it in mixed_items:
            sc = pm1[str(it["item_id"])]["scores"]
            sel = select_dynamic_indices(
                sc, probs=apply_external_affine_sigmoid(sc, ec["a0"], ec["a1"], ec["b0"]), tau_sel=ec["tau_ext"], min_k=1, max_k=4
            )
            er.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            fr.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
            kr.append(len(sel))
        mixed_arms[ea] = {"em": [er], "f1": [fr], "k": [kr]}
        tau_s = float(ec["tau_stop_ext_oof_kish"])
        va = [
            1 if max(apply_external_affine_sigmoid(pm1[sid]["scores"], ec["a0"], ec["a1"], ec["b0"])) >= tau_s else 0
            for sid in ver_s1_ids
        ]
        va.extend(
            1 if max(apply_external_affine_sigmoid(pm0[str(it["item_id"])]["scores"], ec["a0"], ec["a1"], ec["b0"])) < tau_s else 0
            for it in ver_s0_items
        )
        h2_arms[ea] = {"ver_acc": [va]}

    # Reader EM on Mixed-1h-4h-dev (Qwen3.5-4B)
    def _load_reader_ems(path: Path) -> Tuple[List[str], List[int], List[int]]:
        doc = _load_json(path)
        items_r = doc.get("items") or doc.get("per_item") or []
        prim_ids, prim_em, all_em = [], [], []
        for r in items_r:
            iid = str(r["item_id"])
            ev = int(round(float(r.get("em_hit", r.get("em", 0)))))
            all_em.append(ev)
            ds = str(r.get("dataset", mixed_by_id.get(iid, {}).get("dataset", ""))).lower()
            if not ds.startswith("2wiki"):
                prim_ids.append(iid)
                prim_em.append(ev)
        return prim_ids, prim_em, all_em

    reader_em_out: Dict[str, Any] = {}
    for arm_lbl, files in (
        ("scry_v21_4b__head1b_f1", [p2_dir / "reader_em" / f"scry_v2_4b_v21_seed{s}__head1b_f1.json" for s in SEEDS]),
        ("scry_v21_4b__head1b_f2", [p2_dir / "reader_em" / f"scry_v2_4b_v21_seed{s}__head1b_f2.json" for s in SEEDS]),
        ("scry_v21_4b__head1c_cal", [p2_dir / "reader_em" / f"scry_v2_4b_v21_seed{s}__head1c_cal.json" for s in SEEDS]),
        ("scry_v21_08b__head1b_f1", [p2_dir / "reader_em" / f"scry_v2_08b_v21_seed{s}__head1b_f1.json" for s in SEEDS]),
        ("scry_v2_4b__head1b_f1", [p1_dir / "reader_em" / f"scry_v2_4b_seed{s}__head1b_f1.json" for s in SEEDS]),
        ("scry_v1_4b__tau_f1_1_4", [p1_dir / "reader_em" / f"scry_v1_4b_seed{s}__head1a_tau_f1_1_4.json" for s in SEEDS]),
        ("bge_v2_m3", [p1_dir / "reader_em" / "bge_v2_m3__affine_sigmoid_1_4.json"]),
        ("jina_v3_5", [p1_dir / "reader_em" / "jina_v3_5__affine_sigmoid_1_4.json"]),
        ("qwen3_reranker_4b", [p1_dir / "reader_em" / "qwen3_reranker_4b__affine_sigmoid_1_4.json"]),
        ("qrranker_4b", [p1_dir / "reader_em" / "qrranker_4b__affine_sigmoid_1_4.json"]),
    ):
        prim_m, all_m = [], []
        for fp in files:
            _, pm_v, al_v = _load_reader_ems(fp)
            prim_m.append(pm_v)
            all_m.append(al_v)
        reader_em_out[arm_lbl] = {"primary_em": prim_m, "all_em": all_m}

    # G4 multi-hop dev splits (MuSiQue d20, MuSiQue d50, 2Wiki-VarCard d20)
    # Load canonical item_id and gold_indices directly from the bundled v2 artifacts.
    from scry.artifacts import load_v2_bundle

    g4_pools = {
        "musique_dev_eval_d20": load_v2_bundle("closed_pool_d20").get_items("scry_v2_4b_seed42/musique_dev_eval_d20"),
        "musique_dev_eval_d50": load_v2_bundle("closed_pool_d50").get_items("scry_v2_4b_seed42/musique_dev_eval_d50"),
        "2wiki_varcard_dev_d20": load_v2_bundle("ablation_08b").get_items("full_v2_rebal_seed42/2wiki_varcard_dev"),
    }
    g4_out: Dict[str, Any] = {}
    for sp_k, items in g4_pools.items():
        v21_kg, v21_f1, v21_f2, v2_kg, v2_f1, v2_f2 = [], [], [], [], [], []
        for sd in SEEDS:
            pm21 = _load_pm(eval_dirs["scry_v21_4b"][sd] / f"{sp_k}.json")
            pm2 = _load_pm(p1_dir / "raw_preds" / f"scry_v2_4b_seed{sd}" / f"{sp_k}.json")
            cm21 = cals["scry"]["scry_v21_4b"][sd]["mixed_1hop"]
            dc2 = cals["v2_4b_default"][sd]
            ak, af1, af2, bk, bf1, bf2 = [], [], [], [], [], []
            for it in items:
                iid = str(it["item_id"])
                k_g = max(1, min(4, len(it["gold_indices"])))
                d21 = decode_head1b_v21_modes(
                    pm21[iid]["top8_indices"],
                    pm21[iid]["raw_subset_logits_162"],
                    temperature=cm21["t_set"],
                    k_gold=k_g,
                    card_bias=cm21["set_card_bias"],
                    utility="u_1_4",
                )
                d2 = decode_head1b_modes(
                    pm2[iid]["top8_indices"],
                    pm2[iid]["raw_subset_logits_162"],
                    temperature=dc2["t_set"],
                    k_gold=k_g,
                    card_bias=dc2["set_card_bias"],
                )
                ak.append(int(exact_set_em(d21["fixed_k_gold"], it["gold_indices"])))
                af1.append(int(exact_set_em(d21["bayes_f1"], it["gold_indices"])))
                af2.append(int(chain_recall(d21["bayes_f2"], it["gold_indices"])))
                bk.append(int(exact_set_em(d2["fixed_k_gold"], it["gold_indices"])))
                bf1.append(int(exact_set_em(d2["bayes_f1"], it["gold_indices"])))
                bf2.append(int(chain_recall(d2["bayes_f2"], it["gold_indices"])))
            v21_kg.append(ak)
            v21_f1.append(af1)
            v21_f2.append(af2)
            v2_kg.append(bk)
            v2_f1.append(bf1)
            v2_f2.append(bf2)
        g4_out[sp_k] = {
            "n_items": len(items),
            "scry_v21_4b": {"k_gold": v21_kg, "f1_ex": v21_f1, "f2_cr": v21_f2},
            "scry_v2_4b_default": {"k_gold": v2_kg, "f1_ex": v2_f1, "f2_cr": v2_f2},
        }

    # Verify 0.000 pp drift against v21_phase2_summary.json!
    def _chk(lbl: str, a: float, b: float) -> None:
        if abs(float(a) - float(b)) > 1e-6:
            raise AssertionError(f"[v21_dev drift] {lbl}: {a} != {b}")

    for sp_name, _, _ in d50_splits:
        for arm_k, ref_v in ref_summary["d50_ndcg10_pct"][sp_name].items():
            got = round(100.0 * float(np.asarray(d50_out[sp_name]["arms"][arm_k]["ndcg10"]).mean()), 3)
            _chk(f"dev.d50.{sp_name}.{arm_k}", got, ref_v)

    c_g2_em = paired_item_mean_ci(
        mixed_arms["scry_v21_4b__head1c_cal"]["em"],
        mixed_arms["scry_v21_4b__head1b_f1"]["em"],
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("G2.1c.lo", c_g2_em["boot_95_ci_pp"][0], ref_summary["gates_v21_4b"]["G2"]["set_em_cis"]["head1c_cal"]["boot_95_ci_pp"][0])
    c_g2_rd = paired_item_mean_ci(
        reader_em_out["qwen3_reranker_4b"]["primary_em"],
        reader_em_out["scry_v21_4b__head1b_f1"]["primary_em"],
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("G2.reader.qwen3.lo", c_g2_rd["boot_95_ci_pp"][0], ref_summary["gates_v21_4b"]["G2"]["reader_em_cis"]["qwen3_reranker_4b"]["boot_95_ci_pp"][0])
    c_g3 = paired_item_mean_ci(
        h2_arms["jina_v3_5"]["ver_acc"], h2_arms["scry_v21_4b"]["ver_acc"], n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
    )
    _chk("G3.jina.lo", c_g3["boot_95_ci_pp"][0], ref_summary["gates_v21_4b"]["G3"]["bal_acc_cis"]["jina_v3_5"]["boot_95_ci_pp"][0])
    c_g4_w = paired_item_mean_ci(
        g4_out["2wiki_varcard_dev_d20"]["scry_v2_4b_default"]["f1_ex"],
        g4_out["2wiki_varcard_dev_d20"]["scry_v21_4b"]["f1_ex"],
        margin_pp=2.5,
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    _chk("G4.2wiki.f1.lo", c_g4_w["boot_95_ci_pp"][0], ref_summary["gates_v21_4b"]["G4"]["splits"]["2wiki_varcard_dev_d20"]["f1_ex_vs_v2_default_ci"]["boot_95_ci_pp"][0])

    wall_clock = {
        "scry_v21_08b_800steps_sec": {
            "seed42": _extract_wall_clock_sec(p2_dir / "stage2_08b" / "screen_r30_seed42" / "train_metrics.jsonl", 800),
            "seed43": _extract_wall_clock_sec(p2_dir / "stage4_replicates" / "scry_v21_08b_seed43" / "train_metrics.jsonl", 800),
            "seed44": _extract_wall_clock_sec(p2_dir / "stage4_replicates" / "scry_v21_08b_seed44" / "train_metrics.jsonl", 800),
        },
        "scry_v21_4b_1200steps_sec": {
            "seed42": _extract_wall_clock_sec(p2_dir / "stage3_4b_seed42" / "train_metrics.jsonl", 1200),
            "seed43": _extract_wall_clock_sec(p2_dir / "stage4_replicates" / "scry_v21_4b_seed43" / "train_metrics.jsonl", 1200),
            "seed44": _extract_wall_clock_sec(p2_dir / "stage4_replicates" / "scry_v21_4b_seed44" / "train_metrics.jsonl", 1200),
        },
    }

    return {
        "schema_version": 1,
        "bootstrap_n": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "d50": d50_out,
        "mixed_1h_4h_dev": {
            "datasets": [str(it["dataset"]) for it in mixed_items],
            "is_onehop": [bool(it.get("is_onehop")) for it in mixed_items],
            "arms": mixed_arms,
        },
        "reader_em_dev": reader_em_out,
        "head2_sufficiency_dev": {
            "n_ver_suff1": len(ver_s1_ids),
            "n_ver_suff0": len(ver_s0_items),
            "ver_suff1_is_onehop": [bool(mixed_by_id[sid].get("is_onehop")) for sid in ver_s1_ids],
            "arms": h2_arms,
            "within_dataset_auc": ref_summary["head2_within_dataset_auc"]["before_refit"]["families"],
        },
        "multihop_g4_dev": g4_out,
        "secondary_diagnostics": ref_summary["secondary_diagnostics"],
        "stage2_selection_diag": {
            "r_star": s2["r_star"],
            "s_star_08b": s2["s_star_08b"],
            "ratio_screen_diag": s2.get("ratio_screen_diag"),
        },
        "stage3_selection_diag": s3["stage3_selection_diag"],
        "wall_clock_sec": wall_clock,
    }


def pack_v21_ablations_and_systems(src_root: Path) -> Dict[str, Any]:
    s00 = _load_json(src_root / "results" / "v21_step00" / "step00_summary.json")
    p1 = _load_json(src_root / "results" / "v21_phase1" / "v21_phase1_summary.json")
    zt = _load_json(src_root / "results" / "v21_phase1" / "zero_train_ablation" / "zero_train_summary.json")
    zt_ov = _load_json(src_root / "results" / "v21_phase1" / "zero_train_ablation" / "m9_vs_m0_overhead.json")
    step0_p = src_root / "results" / "v21_phase2" / "step0_calibration_check.json"
    step0 = _load_json(step0_p) if step0_p.is_file() else {}
    lat = _load_json(src_root / "results" / "v21_phase2" / "stage5_latency_600w.json")
    q4b = _load_json(src_root / "results" / "v21_quant" / "scry_v21_4b_seed43_w4w8_compact" / "quant_parity_report.json")
    q08b = _load_json(src_root / "results" / "v21_quant" / "scry_v21_08b_seed43_w4w8" / "quant_parity_report.json")

    def _strip_quant_paths(q: Mapping[str, Any]) -> Dict[str, Any]:
        drop = {"source_checkpoint", "export_dir", "calibration_profiles_source", "v21_lock_hygiene"}
        return {k: v for k, v in q.items() if k not in drop}

    mh_lad = zt.get("seed42_multihop_ladder") or {}
    m4_wiki_ex = {
        fam: {
            var: float(mh_lad[fam][var]["2wiki_d20"]["mixed_1hop_head1b_f1_ex_pct"])
            for var in ("M0", "M4", "M9")
            if var in mh_lad.get(fam, {}) and "2wiki_d20" in mh_lad[fam][var]
        }
        for fam in ("scry_v2_4b", "scry_v2_08b")
        if fam in mh_lad
    }
    m9_h2_shift = float(((zt.get("gates_m9_4b") or {}).get("G3") or {}).get("max_head2_suff_logit_shift_vs_m0", 0.0))

    step0_u14: Dict[str, Any] = {}
    for fam in ("scry_v2_4b", "scry_v2_08b"):
        sf = (step0.get("scry_families") or {}).get(fam)
        if sf:
            step0_u14[fam] = {
                "mixed_head1b_u14_unified_em_pct": float(sf["mixed_head1b_u14_unified_em_pct"]),
                "mixed_head1b_u14_unified_f1_pct": float(sf["mixed_head1b_u14_unified_f1_pct"]),
                "mixed_head1c_u14_unified_em_pct": float(sf["mixed_head1c_u14_unified_em_pct"]),
                "mean_k_1h": float(sf["mean_k_1h"]),
                "head1b_vs_head1c_em_diff_pp": float(sf["head1b_vs_head1c_em_ci"]["diff_pp"]),
                "2wiki_f1_ex_vs_default_diff_pp": float(sf["g4_cis"]["2wiki_varcard_dev_d20"]["f1_ex_vs_default_ci"]["diff_pp"]),
            }

    return {
        "schema_version": 1,
        "step00_preflight": {
            "scifact_pool_count": s00.get("datasets", {}).get("scifact", {}).get("item_count", 300),
            "trec_dl19_pool_count": s00.get("datasets", {}).get("trec_dl19", {}).get("item_count", 43),
            "summary": s00.get("metrics") or s00.get("results") or s00,
        },
        "phase1_frozen_baseline": {
            "slot_position_bias_d20": p1["slot_position_bias"],
            "mixed_1h_4h_dev": {
                k: p1["mixed_1h_4h_dev"][k]
                for k in (
                    "scry_v2_4b__default__head1b_f1",
                    "scry_v2_4b__mixed_1hop__head1b_f1",
                    "scry_v2_08b__default__head1b_f1",
                    "scry_v2_08b__mixed_1hop__head1b_f1",
                )
                if k in p1["mixed_1h_4h_dev"]
            },
            "sufficiency_gate": {
                k: p1["sufficiency_gate"][k]
                for k in ("scry_v2_4b", "scry_v2_08b")
                if k in p1["sufficiency_gate"]
            },
        },
        "step0_u14_calibration_check": step0_u14,
        "zero_train_ablation": {
            "seed42_ladder": zt["seed42_ladder"],
            "m4_2wiki_ex_pct": m4_wiki_ex,
            "m9_max_head2_suff_logit_shift": m9_h2_shift,
            "m9_vs_m0_d50": zt.get("m9_vs_m0_d50") or {},
            "adapter_overhead_ms": zt_ov,
        },
        "stage5_latency_600w": {
            **lat,
            "pool_word_length_context": {
                "d20_nq_words": 1757,
                "d50_nq_words": 4301,
                "d100_scifact_words": 22612,
                "v2_musique_d20_words": 1358,
                "v2_musique_d50_words": 3344,
                "v2_musique_d100_words": 6686,
            },
        },
        "quant_w4w8_parity": {
            "scry_v21_4b_w4w8": _strip_quant_paths(q4b),
            "scry_v21_08b_w4w8": _strip_quant_paths(q08b),
        },
    }


def sync_v21_supporting_artifacts(
    *,
    out_artifacts_dir: Path,
    src_root: Path,
    manifest: Mapping[str, Any],
    manifest_path: Path,
    unseal_dir: Path,
    copy_calibration: bool = False,
) -> Dict[str, int]:
    """Populate `splits/`, `pre_unseal/`, and `calibration_v21/` in a custom `--artifacts-dir`."""
    src_art = _REPO_ROOT / "artifacts"
    out_art = Path(out_artifacts_dir).resolve()
    copied = {"splits": 0, "pre_unseal": 0, "calibration_v21": 0, "v21_results_fallback": 0}

    src_splits = src_art / "splits"
    dst_splits = out_art / "splits"
    if src_splits.is_dir():
        dst_splits.mkdir(parents=True, exist_ok=True)
        for sp in sorted(src_splits.glob("*.json")):
            dst = dst_splits / sp.name
            if sp.resolve() != dst.resolve() and not dst.exists():
                shutil.copy2(sp, dst)
                copied["splits"] += 1

    dst_pre = out_art / "pre_unseal"
    dst_pre.mkdir(parents=True, exist_ok=True)
    dst_m = dst_pre / "V21_PRE_UNSEAL_MANIFEST.json"
    if manifest_path.resolve() != dst_m.resolve():
        shutil.copy2(manifest_path, dst_m)
        copied["pre_unseal"] += 1
    man_sha = sha256_file(manifest_path)

    rec_candidates = (unseal_dir / "v21_unseal_receipt.json", src_art / "pre_unseal" / "v21_unseal_receipt.json")
    dst_r = dst_pre / "v21_unseal_receipt.json"
    chosen_rec = next(
        (rp for rp in rec_candidates if rp.is_file() and _load_json(rp).get("manifest_sha256") == man_sha),
        None,
    )
    if chosen_rec is not None and chosen_rec.resolve() != dst_r.resolve():
        shutil.copy2(chosen_rec, dst_r)
        copied["pre_unseal"] += 1

    if copy_calibration:
        dst_cal = out_art / "calibration_v21"
        dst_cal.mkdir(parents=True, exist_ok=True)
        for grp in (
            "scry_v21_4b_3seed",
            "scry_v21_08b_3seed",
            "scry_v2_4b_3seed",
            "scry_v2_08b_3seed",
            "scry_v1_4b_3seed",
        ):
            out_fname = "calibration_profiles_3seed.json" if grp.startswith("scry_v21_") else "calibration_profiles.json"
            for ent in manifest["checkpoints"][grp]:
                raw_p = ent["calibration_json_path"]
                src_p = (src_root / raw_p) if (src_root / raw_p).is_file() else resolve_packaged_v21_calibration_path(_REPO_ROOT, raw_p)
                dst_p = dst_cal / str(ent["label"]) / out_fname
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                if src_p.resolve() != dst_p.resolve():
                    shutil.copy2(src_p, dst_p)
                    copied["calibration_v21"] += 1

        oof_raw = manifest["external_calibrations"]["stage4_external_oof_kish_cal_path"]
        oof_src = (src_root / oof_raw) if (src_root / oof_raw).is_file() else resolve_packaged_v21_calibration_path(_REPO_ROOT, oof_raw)
        oof_dst = dst_cal / "stage4_external_oof_kish_cal.json"
        if oof_src.resolve() != oof_dst.resolve():
            shutil.copy2(oof_src, oof_dst)
            copied["calibration_v21"] += 1

        for ea in EXTERNAL_ARMS:
            ea_raw = manifest["external_calibrations"]["phase1_affine_sigmoid_cal"][ea]["path"]
            ea_src = (src_root / ea_raw) if (src_root / ea_raw).is_file() else resolve_packaged_v21_calibration_path(_REPO_ROOT, ea_raw)
            ea_dst = dst_cal / ea / "affine_sigmoid_cal.json"
            ea_dst.parent.mkdir(parents=True, exist_ok=True)
            if ea_src.resolve() != ea_dst.resolve():
                shutil.copy2(ea_src, ea_dst)
                copied["calibration_v21"] += 1

        # Ensure v2 default calibration files referenced by scry_v2_4b_3seed also exist in <out_art>/calibration/.
        dst_v2_cal = out_art / "calibration"
        for ent in manifest["checkpoints"]["scry_v2_4b_3seed"]:
            for k_path, fname in (
                ("v2_default_tune_cal_path", "tune_calibration.json"),
                ("v2_default_closure_cal_d20_path", "closure_tune_cal_d20.json"),
            ):
                raw_v2 = ent[k_path]
                src_v2 = (src_root / raw_v2) if (src_root / raw_v2).is_file() else resolve_packaged_v21_calibration_path(_REPO_ROOT, raw_v2)
                dst_v2 = dst_v2_cal / str(ent["label"]) / fname
                if src_v2.is_file() and not dst_v2.is_file():
                    dst_v2.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_v2, dst_v2)

    for bname in ("v21_dev.json.gz", "v21_ablations_and_systems.json.gz"):
        src_b = src_art / "v21_results" / bname
        dst_b = out_art / "v21_results" / bname
        if src_b.is_file() and not dst_b.is_file():
            dst_b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_b, dst_b)
            copied["v21_results_fallback"] += 1

    return copied


def main() -> None:
    p = argparse.ArgumentParser(description="Pack Scry 2.1 per-item results into artifacts/v21_results/*.json.gz.")
    p.add_argument("--src-root", type=Path, default=_REPO_ROOT, help="Source root containing results/v21_* (default: repo root).")
    p.add_argument("--unseal-dir", type=Path, default=None, help="Directory containing v21_unseal_summary.json, sealed_pools/, and raw_preds/.")
    p.add_argument("--manifest", type=Path, default=None, help="Path to V21_PRE_UNSEAL_MANIFEST.json.")
    p.add_argument("--artifacts-dir", type=Path, default=None, help="Optional destination artifacts root (e.g. artifacts_repro).")
    p.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory for v21_*.json.gz (overrides --artifacts-dir/v21_results).")
    p.add_argument("--sealed-only", action="store_true", help="Pack only v21_sealed.json.gz (skipping dev/ablation repack).")
    p.add_argument("--copy-calibration", action="store_true", help="Copy locked v2.1 calibrations and pre-unseal files into --artifacts-dir.")
    p.add_argument("--update-sha256sums", action="store_true", help="Regenerate SHA256SUMS.json in the target artifacts directory.")
    args = p.parse_args()

    src_root = Path(args.src_root).resolve()
    eff_unseal = Path(args.unseal_dir).resolve() if args.unseal_dir is not None else (src_root / "results" / "v21_unseal")
    art_dir = Path(args.artifacts_dir).resolve() if args.artifacts_dir is not None else (_REPO_ROOT / "artifacts")
    out_dir = Path(args.out_dir).resolve() if args.out_dir is not None else (art_dir / "v21_results")

    manifest_candidates = [
        args.manifest,
        src_root / "results" / "v21_closure" / "V21_PRE_UNSEAL_MANIFEST.json",
        _REPO_ROOT / "artifacts" / "pre_unseal" / "V21_PRE_UNSEAL_MANIFEST.json",
    ]
    manifest_p = next((Path(mp).resolve() for mp in manifest_candidates if mp is not None and Path(mp).is_file()), None)
    if manifest_p is None:
        raise FileNotFoundError("Could not locate V21_PRE_UNSEAL_MANIFEST.json; pass --manifest explicitly.")

    manifest = _load_json(manifest_p)
    cals = _load_cals(manifest, src_root)

    sealed = pack_v21_sealed(src_root, cals, unseal_dir=eff_unseal)
    sz_s = _write_gzip_json(out_dir / "v21_sealed.json.gz", sealed)
    print(f"[pack_v21] v21_sealed.json.gz: {sz_s / 1024:.1f} KiB (0.000 pp drift verified)")

    has_dev_tree = (src_root / "results" / "v21_phase2" / "v21_phase2_summary.json").is_file()
    has_ab_tree = (src_root / "results" / "v21_step00" / "step00_summary.json").is_file()

    if not args.sealed_only and has_dev_tree:
        dev = pack_v21_dev(src_root, cals)
        sz_d = _write_gzip_json(out_dir / "v21_dev.json.gz", dev)
        print(f"[pack_v21] v21_dev.json.gz: {sz_d / 1024:.1f} KiB (0.000 pp drift verified)")

    if not args.sealed_only and has_ab_tree:
        ab = pack_v21_ablations_and_systems(src_root)
        sz_a = _write_gzip_json(out_dir / "v21_ablations_and_systems.json.gz", ab)
        print(f"[pack_v21] v21_ablations_and_systems.json.gz: {sz_a / 1024:.1f} KiB")

    if args.artifacts_dir is not None or args.copy_calibration:
        copied = sync_v21_supporting_artifacts(
            out_artifacts_dir=art_dir,
            src_root=src_root,
            manifest=manifest,
            manifest_path=manifest_p,
            unseal_dir=eff_unseal,
            copy_calibration=bool(args.copy_calibration),
        )
        print(f"[pack_v21] Synced supporting artifacts into {art_dir}: {copied}")

    if args.update_sha256sums:
        manifest_sha = generate_sha256_manifest(art_dir)
        print(
            f"[pack_v21] Updated {art_dir / 'SHA256SUMS.json'} "
            f"({manifest_sha['file_count']} files, {manifest_sha['total_bytes'] / (1024 * 1024):.2f} MiB)"
        )


if __name__ == "__main__":
    main()
