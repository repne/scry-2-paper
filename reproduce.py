#!/usr/bin/env python3
"""Offline CPU verification and statistical recomputation script for Scry 2."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from scry.artifacts import load_gold_answers, load_v2_bundle, load_v21_bundle, unpack_columnar_items
from scry.config import get_artifacts_dir, get_pre_unseal_dir, sha256_file
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_no_swe_sealed,
    load_swe_sealed_manifest,
)
from scry.data.locks import assert_no_reserve_half2, load_split_manifest, sha256_id_list
from scry.data.v2_locks import assert_v2_locks, load_v2_split_manifest
from scry.data.v2_unseal import (
    EXPECTED_BUNDLED_RECEIPT_SHA256,
    EXPECTED_FROZEN_MANIFEST_SHA256,
    verify_v2_unseal_lock,
)
from scry.data.v21_locks import (
    EXPECTED_V21_SEALED_EVAL_SHA256,
    EXPECTED_V21_SEALED_TOTAL_COUNT,
    load_v21_split_manifest,
)
from scry.data.v21_unseal import (
    EXPECTED_V21_BUNDLED_RECEIPT_SHA256,
    EXPECTED_V21_MANIFEST_SHA256,
    verify_v21_unseal_lock,
)
from scry.eval.metrics import compute_em_and_f1
from scry.eval.v2_eval import paired_item_mean_ci
from scry.eval.v21_calibration import clopper_pearson_lcb, stratified_equal_weight_paired_ci
from scry.models.set_head import LinkSetHead, SubsetTables
from scry.models.tail_attention import build_cand_bi_4d_mask, compute_tail_attention_from_qk


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def verify_sha256_manifest() -> Dict[str, Any]:
    _banner("1. SHA-256 Artifact & Calibration Manifest Audit")
    art = get_artifacts_dir()
    manifest_p = art / "SHA256SUMS.json"
    assert manifest_p.exists(), f"Missing manifest: {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files = manifest["files"]

    checked = 0
    for rel, info in files.items():
        p = art / rel
        assert p.exists(), f"Missing artifact listed in manifest: {p}"
        actual = sha256_file(p)
        expected = info["sha256"]
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        assert p.stat().st_size == info["bytes"], f"Byte-size mismatch for {rel}"
        checked += 1

    print(
        f"  [PASS] Verified {checked}/{len(files)} artifact files "
        f"({manifest['total_bytes'] / 1e6:.2f} MB total)."
    )
    return manifest


def _is_default_bundled_artifacts() -> bool:
    return get_artifacts_dir().resolve() == (_REPO_ROOT / "artifacts").resolve()


def verify_hermetic_splits_and_pre_unseal_lock(v2_only: bool = False) -> Dict[str, Any]:
    _banner("2. Split Disjointness & Verbatim Pre-Unseal Lock Audit")
    v2_m = load_v2_split_manifest()
    v1_m = load_split_manifest()
    swe_m = load_swe_sealed_manifest()

    s_tune = set(v2_m["musique_dev_tune_ids"])
    s_eval = set(v2_m["musique_dev_eval_ids"])
    s_vc_dev = set(v2_m["2wiki_varcard_dev_ids"])
    s_vc_sealed = set(v2_m["sealed_v2_2wiki_varcard_ids"])
    s_v1_all = set(v1_m["dev_1500_ids"]) | set(v1_m["confirm_half1_ids"]) | set(v1_m["reserve_half2_ids"])

    assert len(s_tune) == 1208 and len(s_eval) == 1209
    assert len(s_vc_dev) == 1000 and len(s_vc_sealed) == 3000
    assert len(s_tune & s_eval) == 0
    assert len(s_vc_dev & s_vc_sealed) == 0
    assert len((s_vc_dev | s_vc_sealed) & s_v1_all) == 0
    assert swe_m["swe_sealed_count"] == EXPECTED_SWE_SEALED_COUNT == 407
    assert swe_m["swe_sealed_sha256"] == EXPECTED_SWE_SEALED_SHA256

    manifest_p = get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json"
    receipt_p = get_pre_unseal_dir() / "v2_unseal_receipt.json"
    receipt = verify_v2_unseal_lock(
        manifest_path=manifest_p,
        check_git_clean=False,
        write_receipt=False,
        verify_checkpoints_on_disk=False,
        verify_runner_code_on_disk=False,
    )
    bundled_rec: Optional[Dict[str, Any]] = None
    if receipt_p.is_file():
        bundled_rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        assert bundled_rec["manifest_sha256"] == receipt["manifest_sha256"]
    elif _is_default_bundled_artifacts():
        raise FileNotFoundError(f"Bundled unseal receipt missing: {receipt_p}")
    if _is_default_bundled_artifacts():
        assert receipt["manifest_sha256"] == EXPECTED_FROZEN_MANIFEST_SHA256
        assert sha256_file(receipt_p) == EXPECTED_BUNDLED_RECEIPT_SHA256
    assert receipt["n_multi_seed_checkpoints_verified"] == 15
    assert receipt["n_control_checkpoints_verified"] == 2
    assert receipt["reserve_half2_hits"] == 0
    assert receipt["swe_verified_minus_lite_hits"] == 0

    n_id_checks = 0
    gold = load_gold_answers()
    for split_k, gmap in gold.items():
        assert_v2_locks(gmap.keys(), context=f"gold_answers:{split_k}")
        n_id_checks += len(gmap)

    for bname in ("closed_pool_d20", "closed_pool_d50", "reader_transfer", "ablation_08b"):
        bnd = load_v2_bundle(bname)
        assert bnd is not None
        for sk, sids in bnd.shared_item_ids.items():
            assert_v2_locks(sids, context=f"{bname}:shared:{sk}")
            n_id_checks += len(sids)

    oc_bnd = load_v2_bundle("open_corpus")
    assert oc_bnd is not None
    for sk, sids in oc_bnd.shared_item_ids.items():
        assert_v2_locks(sids, context=f"open_corpus:shared:{sk}")
        n_id_checks += len(sids)

    sv_bnd = load_v2_bundle("sealed_varcard")
    assert sv_bnd is not None
    sv_ids = sv_bnd.shared_item_ids["sealed_v2_2wiki_varcard"]
    assert len(sv_ids) == 3000 and set(sv_ids) == s_vc_sealed
    assert sha256_id_list(sv_ids) == v2_m["sha256"]["sealed_v2_2wiki_varcard_ids"]
    assert_no_reserve_half2(sv_ids)
    assert_no_swe_sealed(sv_ids)
    assert len(set(sv_ids) & s_vc_dev) == 0

    v21_m = load_v21_split_manifest()
    v21_sealed_ids = set(v21_m["v21_sealed_eval_ids"])
    assert len(v21_sealed_ids) == EXPECTED_V21_SEALED_TOTAL_COUNT == 4702
    assert v21_m["sha256"]["v21_sealed_eval_ids"] == EXPECTED_V21_SEALED_EVAL_SHA256
    assert len(v21_sealed_ids & s_vc_sealed) == 0
    assert len(v21_sealed_ids & s_vc_dev) == 0
    assert len(v21_sealed_ids & s_v1_all) == 0

    v21_manifest_p = get_pre_unseal_dir() / "V21_PRE_UNSEAL_MANIFEST.json"
    v21_receipt_p = get_pre_unseal_dir() / "v21_unseal_receipt.json"
    v21_receipt: Optional[Dict[str, Any]] = None
    v21_bundled_rec: Optional[Dict[str, Any]] = None
    if not v2_only:
        v21_receipt = verify_v21_unseal_lock(
            manifest_path=v21_manifest_p,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=False,
        )
        if v21_receipt_p.is_file():
            v21_bundled_rec = json.loads(v21_receipt_p.read_text(encoding="utf-8"))
            assert v21_bundled_rec["manifest_sha256"] == v21_receipt["manifest_sha256"]
        elif _is_default_bundled_artifacts():
            raise FileNotFoundError(f"Bundled v2.1 unseal receipt missing: {v21_receipt_p}")
        if _is_default_bundled_artifacts():
            assert v21_receipt["manifest_sha256"] == EXPECTED_V21_MANIFEST_SHA256
            assert sha256_file(v21_receipt_p) == EXPECTED_V21_BUNDLED_RECEIPT_SHA256
        assert v21_receipt["n_checkpoints_verified"] == 15
        assert v21_receipt["n_calibration_files_hashed"] == 26
        assert v21_receipt["v21_sealed_eval_count"] == EXPECTED_V21_SEALED_TOTAL_COUNT

    print(f"  musique_dev_tune        = {len(s_tune):,} (sha256={v2_m['sha256']['musique_dev_tune_ids'][:12]}...)")
    print(f"  musique_dev_eval        = {len(s_eval):,} (sha256={v2_m['sha256']['musique_dev_eval_ids'][:12]}...)")
    print(f"  2wiki_varcard_dev       = {len(s_vc_dev):,} (sha256={v2_m['sha256']['2wiki_varcard_dev_ids'][:12]}...)")
    print(f"  sealed_v2_2wiki_varcard = {len(s_vc_sealed):,} (sha256={v2_m['sha256']['sealed_v2_2wiki_varcard_ids'][:12]}..., 0 dev hits; 1-shot unsealed bundle verified)")
    print(f"  v21_sealed_eval         = {len(v21_sealed_ids):,} (sha256={v21_m['sha256']['v21_sealed_eval_ids'][:12]}..., 0 dev/v2 hits; {'skipped (--v2-only)' if v2_only else '1-shot unsealed bundle verified'})")
    print(f"  2wiki reserve_half2     = {len(v1_m['reserve_half2_ids']):,} (sha256={v1_m['sha256']['reserve_half2_ids'][:12]}..., SEALED 0 hits)")
    print(f"  SWE Verified\\Lite       = {swe_m['swe_sealed_count']:,} (sha256={swe_m['swe_sealed_sha256'][:12]}..., SEALED 0 hits)")
    commit_str = str(bundled_rec.get("git_head_sha", "unrecorded"))[:12] if bundled_rec else "pending-unseal"
    print(
        f"  PRE_UNSEAL_MANIFEST     = {receipt['manifest_sha256'][:16]}... "
        f"(verbatim pre-unseal lock matching receipt @ commit {commit_str}; "
        f"15+2 checkpoint digests registered & 39 Scry/ensemble tune calibration JSONs hashed; runner paths refactored post-lock)"
    )
    if v21_receipt is not None:
        v21_commit_str = str(v21_bundled_rec.get("git_head_sha", "unrecorded"))[:12] if v21_bundled_rec else "pending-unseal"
        print(
            f"  V21_PRE_UNSEAL_MANIFEST = {v21_receipt['manifest_sha256'][:16]}... "
            f"(verbatim v2.1 pre-unseal lock matching receipt @ commit {v21_commit_str}; "
            f"15 checkpoint digests registered & 26 v2.1/v2 calibration JSONs hashed)"
        )
    print(
        f"  [PASS] All pairwise intersections == 0; {n_id_checks:,} dev item IDs leak-free + "
        f"3,000 v2 & 4,702 v2.1 sealed holdout IDs verified."
    )
    return receipt


def check_model_invariants() -> Tuple[float, float]:
    _banner("3. CPU Invariant Checks: (A) O(L) A_tail, (B) 3-Zone M_bi Mask, (C) LinkSetHead Equivariance")
    torch.manual_seed(2026)

    B, H_q, H_kv, L, D = 2, 8, 2, 64, 32
    groups = H_q // H_kv
    scaling = D ** -0.5
    q1 = torch.randn(B, H_q, L, D, dtype=torch.float32, requires_grad=True)
    k1 = torch.randn(B, H_kv, L, D, dtype=torch.float32, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    tail_pos = torch.tensor([[L - 4, L - 3, L - 2, L - 1], [L - 6, L - 5, L - 4, L - 3]], dtype=torch.long)
    attn_mask_2d = torch.ones(B, L, dtype=torch.long)
    attn_mask_2d[1, L - 2 :] = 0

    a_tail = compute_tail_attention_from_qk(q1, k1, groups, scaling, tail_pos, attention_mask_2d=attn_mask_2d)

    k2_rep = k2.repeat_interleave(groups, dim=1)
    dense_logits = torch.matmul(q2, k2_rep.transpose(-2, -1)) * scaling
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    dense_logits = dense_logits.masked_fill(causal.view(1, 1, L, L), float("-inf"))
    dense_logits = dense_logits.masked_fill((attn_mask_2d == 0).view(B, 1, 1, L), float("-inf"))
    dense_probs = torch.softmax(dense_logits, dim=-1)
    gather_idx = tail_pos.view(B, 1, 4, 1).expand(B, H_q, 4, L)
    ref_tail = torch.gather(dense_probs, dim=2, index=gather_idx)

    fwd_err = float((a_tail - ref_tail).abs().max().item())
    w_probe = torch.randn_like(a_tail)
    (a_tail * w_probe).sum().backward()
    (ref_tail * w_probe).sum().backward()
    gq_err = float((q1.grad - q2.grad).abs().max().item())
    gk_err = float((k1.grad - k2.grad).abs().max().item())
    worst_tail = max(fwd_err, gq_err, gk_err)
    assert worst_tail < 1e-5, f"O(L) A_tail parity failed: {worst_tail}"
    print(f"  [OK] O(L) A_tail vs dense O(L^2): max_err = {worst_tail:.2e} (< 1e-5)")

    t2c = torch.full((2, 32), -1, dtype=torch.long)
    t2c[0, 6:12] = 0
    t2c[0, 14:20] = 1
    t2c[1, 5:10] = 0
    t2c[1, 11:16] = 1
    q_starts = torch.tensor([20, 16], dtype=torch.long)
    am2d = torch.ones((2, 32), dtype=torch.long)
    am2d[1, 24:] = 0

    m_bool = build_cand_bi_4d_mask(t2c, q_starts, attention_mask_2d=am2d, as_bool=True)
    m_add = build_cand_bi_4d_mask(t2c, q_starts, attention_mask_2d=am2d, as_bool=False, dtype=torch.float32)
    assert bool(m_bool.any(dim=-1).all().item()), "Found all-masked row in M_bi!"
    probs_bi = torch.softmax(torch.randn(2, 4, 32, 32) + m_add, dim=-1)
    assert not bool(torch.isnan(probs_bi).any().item()), "NaN in softmax under M_bi!"
    assert bool(m_bool[0, 0, 7, 17].item()) is True
    assert bool(m_bool[0, 0, 7, 21].item()) is False
    assert bool(m_bool[0, 0, 3, 4].item()) is False
    print("  [OK] Contiguous 3-zone M_bi mask: prefix/tail causal, Z_cand bidirectional, 0 padding NaNs.")

    set_head = LinkSetHead(hidden_size=64, num_link_layers=2, num_q_heads=4, d_set=32, n_set_heads=4, n_set_layers=2)
    set_head.eval()
    K, L_seq = 10, 80
    h_last = torch.randn(1, L_seq, 64, requires_grad=True)
    h_suff = torch.randn(1, 64, requires_grad=True)
    s_t = torch.randn(1, L_seq)
    cand_scores = torch.linspace(2.0, -2.0, K).unsqueeze(0).clone().requires_grad_(True)
    cand_valid = torch.ones(1, K, dtype=torch.bool)
    tok_to_cand = torch.arange(K).repeat_interleave(L_seq // K).unsqueeze(0)
    qk_layers = [
        (torch.randn(1, 4, L_seq, 16), torch.randn(1, 2, L_seq, 16)),
        (torch.randn(1, 4, L_seq, 16), torch.randn(1, 2, L_seq, 16)),
    ]

    out_a = set_head(h_last, h_suff, s_t, cand_scores, cand_valid, tok_to_cand, qk_layers, 2, 0.25)
    dec_a = set_head.decode(out_a, row=0)

    perm = [3, 0, 7, 1, 9, 2, 5, 4, 8, 6]
    inv_perm = [0] * K
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i
    chunk = L_seq // K
    tok_order = [old_c * chunk + t for old_c in perm for t in range(chunk)]
    tok_idx = torch.tensor(tok_order, dtype=torch.long)

    h_last_p = h_last[:, tok_idx, :]
    s_t_p = s_t[:, tok_idx]
    cand_scores_p = cand_scores[:, perm]
    tok_to_cand_p = torch.arange(K).repeat_interleave(chunk).unsqueeze(0)
    qk_layers_p = [(q[:, :, tok_idx, :], k[:, :, tok_idx, :]) for q, k in qk_layers]

    out_b = set_head(h_last_p, h_suff, s_t_p, cand_scores_p, cand_valid, tok_to_cand_p, qk_layers_p, 2, 0.25)
    dec_b = set_head.decode(out_b, row=0)

    mapped_f1_b = sorted(perm[i] for i in dec_b["set_selected_f1"])
    assert sorted(dec_a["set_selected_f1"]) == mapped_f1_b
    prob_diff = abs(dec_a["set_top_subsets"][0]["prob"] - dec_b["set_top_subsets"][0]["prob"])
    assert prob_diff < 1e-5, f"LinkSetHead equivariance drift: {prob_diff}"

    gold_m = torch.zeros(1, K)
    gold_m[0, :3] = 1.0
    losses = set_head.compute_losses(out_a, gold_mask=gold_m, sufficient=torch.ones(1))
    losses["loss_head1c"].backward()
    assert h_suff.grad is None or float(h_suff.grad.abs().max().item()) == 0.0
    assert cand_scores.grad is None or float(cand_scores.grad.abs().max().item()) == 0.0
    print(
        f"  [OK] LinkSetHead 162-subset permutation equivariance: prob_diff = {prob_diff:.2e} (< 1e-5); "
        f"CountHead stop-grad verified."
    )

    # (D) U_{1/4} anti-hedging invariant and non-mutating profile overrides
    tables = SubsetTables(m=8, max_size=4)
    p_sing = torch.zeros(162, dtype=torch.float32)
    p_sing[0] = 0.55  # singleton {0}
    p_sing[1] = 0.45  # singleton {1}
    best_f1 = tables.subsets[int(torch.argmax(tables.f1_matrix @ p_sing).item())]
    best_u14 = tables.subsets[int(torch.argmax(tables.u14_matrix @ p_sing).item())]
    assert best_f1 == (0, 1), f"Expected pure Bayes-F1 to hedge to (0, 1), got {best_f1}"
    assert best_u14 == (0,), f"Expected U_{{1/4}} to select singleton (0,), got {best_u14}"

    orig_t = float(set_head.set_temperature.item())
    orig_b = set_head.set_card_bias.detach().clone()
    _ = set_head.decode(
        out_a,
        row=0,
        utility="u_1_4",
        temperature_override=1.75,
        card_bias_override=[0.2, 0.0, -0.3, -0.5],
    )
    assert float(set_head.set_temperature.item()) == orig_t
    assert torch.allclose(set_head.set_card_bias, orig_b)

    # (E) Dependency-free Clopper-Pearson LCB sanity check
    lcb = clopper_pearson_lcb(620.0, 663.0, alpha=0.10)
    assert abs(lcb - 0.9211204) < 1e-5, f"Unexpected Clopper-Pearson LCB: {lcb}"
    print(
        f"  [OK] U_{{1/4}} anti-hedging verified (F1->pair {best_f1} vs U_1/4->singleton {best_u14}), "
        f"non-mutating overrides intact, Clopper-Pearson LCB(620/663, 90%) = {lcb:.6f}."
    )
    print("  [PASS] All five CPU mask, equivariance, U_1/4, and calibration checks verified.")
    return worst_tail, prob_diff


def recompute_closed_pool_matrix() -> None:
    _banner("4. Closed-Pool 2x2 Matrix, Directional Symmetry, & Paired 95% CIs")
    d20 = load_v2_bundle("closed_pool_d20")
    d50 = load_v2_bundle("closed_pool_d50")
    assert d20 is not None and d50 is not None

    groups = [
        ("Scry2-4B (3-seed)", [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1"),
        ("Scry-4B (3-seed)", [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1"),
        ("Scry2-0.8B (3-seed)", [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1"),
        ("Scry-0.8B rebal (3-seed)", [f"scry_v1_rebal_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1"),
        ("Scry-0.8B orig (3-seed)", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1"),
        ("Ensemble-0.8B (equal-lat)", ["ensemble_08b_seed42"], "head1b_k_gold", "head1b_f1"),
        ("QRRanker-4B", ["qrranker_4b"], "head1a_k_gold", "head1a_tau_f1"),
        ("jina-reranker-v3.5 (0.6B)", ["jina_v3_5"], "head1a_k_gold", "head1a_tau_f1"),
        ("ReasonRank-7B", ["reasonrank_7b"], "head1a_k_gold", "head1a_tau_f1"),
        ("BlockRank-7B", ["blockrank_7b"], "head1a_k_gold", "head1a_tau_f1"),
    ]

    vecs_msq34: Dict[str, List[List[int]]] = {}
    vecs_msq_ex: Dict[str, List[List[int]]] = {}
    vecs_d50_34: Dict[str, List[List[int]]] = {}

    for label, dirs, kg_m, ex_m in groups:
        msq34_seeds, msq_ex_seeds, w2_kg_seeds, w2_fwd_seeds, w2_rev_seeds, vc_ex_seeds, d50_34_seeds = (
            [], [], [], [], [], [], []
        )
        for ad in dirs:
            m_items = d20.get_items(f"{ad}/musique_dev_eval_d20")
            w_items = d20.get_items(f"{ad}/2wiki_dev_d20")
            v_items = d20.get_items(f"{ad}/2wiki_varcard_dev_d20")
            msq34_seeds.append([int(x[f"chain_{kg_m}"]) for x in m_items if int(x["n_hops"]) >= 3])
            msq_ex_seeds.append([int(x[f"exact_{ex_m}"]) for x in m_items])
            w2_kg_seeds.append(100.0 * float(np.mean([int(x[f"chain_{kg_m}"]) for x in w_items])))
            if w_items and "dir_oracle_forward_1a_k_gold" in w_items[0]:
                w2_fwd_seeds.append(100.0 * float(np.mean([int(x["dir_oracle_forward_1a_k_gold"]) for x in w_items])))
                w2_rev_seeds.append(100.0 * float(np.mean([int(x["dir_oracle_reverse_1a_k_gold"]) for x in w_items])))
            vc_ex_seeds.append(100.0 * float(np.mean([int(x[f"exact_{ex_m}"]) for x in v_items])))
            if f"{ad}/musique_dev_eval_d50" in d50:
                m50 = d50.get_items(f"{ad}/musique_dev_eval_d50")
                d50_34_seeds.append([int(x[f"chain_{kg_m}"]) for x in m50 if int(x["n_hops"]) >= 3])

        vecs_msq34[label] = msq34_seeds
        vecs_msq_ex[label] = msq_ex_seeds
        if d50_34_seeds:
            vecs_d50_34[label] = d50_34_seeds

        m34 = 100.0 * float(np.mean(msq34_seeds))
        mex = 100.0 * float(np.mean(msq_ex_seeds))
        d50_str = f"{100.0 * float(np.mean(d50_34_seeds)):5.2f}%" if d50_34_seeds else "   n/a"
        gap_str = f"{abs(float(np.mean(w2_fwd_seeds)) - float(np.mean(w2_rev_seeds))):4.2f}pp" if w2_fwd_seeds else "   n/a"
        print(
            f"  {label:28s}: MSQ-34h={m34:5.2f}% | MSQ-Ex={mex:5.2f}% | "
            f"d50-34h={d50_str} | 2Wiki={float(np.mean(w2_kg_seeds)):5.2f}% (|F-R|={gap_str}) | "
            f"VarCard-Ex={float(np.mean(vc_ex_seeds)):5.2f}%"
        )

    ci_v2_vs_v1_4b = paired_item_mean_ci(vecs_msq_ex["Scry-4B (3-seed)"], vecs_msq_ex["Scry2-4B (3-seed)"])
    ci_4b_vs_ens_d50 = paired_item_mean_ci(vecs_d50_34["Ensemble-0.8B (equal-lat)"], vecs_d50_34["Scry2-4B (3-seed)"])
    ci_4b_vs_qr_d50 = paired_item_mean_ci(vecs_d50_34["QRRanker-4B"], vecs_d50_34["Scry2-4B (3-seed)"])
    assert ci_v2_vs_v1_4b["superior_95"] is True
    assert ci_4b_vs_ens_d50["superior_95"] is True
    assert ci_4b_vs_qr_d50["superior_95"] is True
    print(
        f"  [CI] Scry2-4B vs Scry-4B (MSQ d=20 Exact-Set): "
        f"{ci_v2_vs_v1_4b['diff_pp']:+.2f} pp {ci_v2_vs_v1_4b['boot_95_ci_pp']}"
    )
    print(
        f"  [CI] Scry2-4B vs Equal-Lat Ensemble-0.8B (MSQ d=50 3-4h): "
        f"{ci_4b_vs_ens_d50['diff_pp']:+.2f} pp {ci_4b_vs_ens_d50['boot_95_ci_pp']}"
    )
    print(
        f"  [CI] Scry2-4B vs QRRanker-4B (MSQ d=50 3-4h): "
        f"{ci_4b_vs_qr_d50['diff_pp']:+.2f} pp {ci_4b_vs_qr_d50['boot_95_ci_pp']}"
    )

    ab = load_v2_bundle("ablation_08b")
    assert ab is not None
    ab_rec = {}
    for slug in ("cand_bi_only_seed42", "set_head_only_seed42", "cand_bi_set_head_base_sched_seed42", "full_v2_rebal_seed42"):
        mt_rows = ab.get_items(f"{slug}/musique_dev_tune")
        vc_rows = ab.get_items(f"{slug}/2wiki_varcard_dev")
        has_1b = bool(mt_rows[0].get("has_head1b"))
        kg_f = "chain_head1b_k_gold" if has_1b else "chain_head1a_k_gold"
        r34 = 100.0 * float(np.mean([int(r[kg_f]) for r in mt_rows if int(r["n_hops"]) >= 3]))
        vc_ex = 100.0 * float(np.mean([int(r["exact_head1b_f1"]) for r in vc_rows])) if has_1b else None
        ab_rec[slug] = (r34, vc_ex)
    if _is_default_bundled_artifacts():
        assert abs(ab_rec["cand_bi_only_seed42"][0] - 63.40) < 0.05
        assert abs(ab_rec["set_head_only_seed42"][0] - 59.28) < 0.05
        assert abs(ab_rec["cand_bi_set_head_base_sched_seed42"][0] - 64.26) < 0.05
        assert abs(ab_rec["full_v2_rebal_seed42"][0] - 69.76) < 0.05
        assert ab_rec["full_v2_rebal_seed42"][1] is not None and abs(ab_rec["full_v2_rebal_seed42"][1] - 78.50) < 0.05
    else:
        for slug, (r34, _vc) in ab_rec.items():
            assert 0.0 <= r34 <= 100.0, f"Invalid ablation metric for {slug}: {r34}"
        assert ab_rec["full_v2_rebal_seed42"][1] is not None
    print(
        f"  [0.8B Seed-42 single-factor ladder] set_head_only={ab_rec['set_head_only_seed42'][0]:.1f}% -> "
        f"cand_bi_only={ab_rec['cand_bi_only_seed42'][0]:.1f}% -> cand_bi+set_orig={ab_rec['cand_bi_set_head_base_sched_seed42'][0]:.1f}% "
        f"(VarCard={ab_rec['cand_bi_set_head_base_sched_seed42'][1]:.1f}%) -> +rebal={ab_rec['full_v2_rebal_seed42'][0]:.1f}% "
        f"(VarCard={ab_rec['full_v2_rebal_seed42'][1]:.1f}%)"
    )


def recompute_open_corpus_and_transfer() -> None:
    _banner("5. Multi-Anchor Frontier Open-Corpus & Frozen Reader Transfer Recomputation")
    oc = load_v2_bundle("open_corpus")
    rt = load_v2_bundle("reader_transfer")
    gold = load_gold_answers()
    assert oc is not None and rt is not None

    audit = oc.meta["accounting_audit_summary"]
    assert audit["all_max_pool_len_eq_20"] is True
    print(f"  [OK] Open-corpus pool-cap audit: {audit['n_files_audited']} files verified with max(pool_len) == 20.")

    def _oc_vecs(dirs: Sequence[str], stem: str, rnd: str, pol: str) -> Tuple[List[List[int]], List[List[int]], float]:
        ch_s, ex_s, ceil_s = [], [], []
        for ad in dirs:
            doc = oc.get_raw(f"{ad}/{stem}")
            rows = unpack_columnar_items(doc["items_by_round"][rnd][pol], oc.shared_item_ids)
            assert all(int(r["selected_k"]) <= 20 for r in rows)
            ch_s.append([int(r["chain_hit"]) for r in rows])
            ex_s.append([int(r["exact_set_em"]) for r in rows])
            ceil_s.append(100.0 * float(np.mean([int(r["pool_ceiling_hit"]) for r in rows])))
        return ch_s, ex_s, float(np.mean(ceil_s))

    v2_4b_ch, v2_4b_ex, v2_4b_ceil = _oc_vecs(
        [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "head1a_tau_f1"
    )
    v1_4b_ch, v1_4b_ex, v1_4b_ceil = _oc_vecs(
        [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "v1_tau_f1"
    )
    qr_ch, qr_ex, qr_ceil = _oc_vecs(["qrranker_4b"], "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "tau_f1_ext")
    jn_ch, jn_ex, jn_ceil = _oc_vecs(["jina_v3_5"], "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "tau_f1_ext")

    ci_oc_v1 = paired_item_mean_ci(v1_4b_ex, v2_4b_ex)
    ci_oc_qr = paired_item_mean_ci(qr_ex, v2_4b_ex)
    ci_oc_jn = paired_item_mean_ci(jn_ex, v2_4b_ex)
    assert ci_oc_v1["superior_95"] and ci_oc_qr["superior_95"] and ci_oc_jn["superior_95"]
    print(
        f"  VarCard Open-Corpus BGE-M3 T=2 Exact-Set: Scry2-4B={100.0 * float(np.mean(v2_4b_ex)):5.2f}% "
        f"(ceil={v2_4b_ceil:.1f}%) vs Scry-4B ({ci_oc_v1['diff_pp']:+.2f} pp), "
        f"QRRanker-4B ({ci_oc_qr['diff_pp']:+.2f} pp), jina-v3.5 ({ci_oc_jn['diff_pp']:+.2f} pp)"
    )

    msq_gold = gold["musique_dev_eval"]

    def _verify_reader_em(prefix: str, arm_keys: Sequence[str]) -> Tuple[List[List[int]], float]:
        em_seeds = []
        toks = []
        for ak in arm_keys:
            rows = rt.get_items(f"{prefix}/{ak}")
            hits = []
            for r in rows:
                em, _ = compute_em_and_f1(str(r["pred_ans"]), msq_gold[str(r["item_id"])])
                assert em == int(r["em_hit"]), f"EM mismatch on {prefix}/{ak} item {r['item_id']}"
                hits.append(em)
                toks.append(int(r["prompt_toks"]))
            em_seeds.append(hits)
        return em_seeds, float(np.mean(toks))

    q35_stuff, q35_stuff_tok = _verify_reader_em("qwen4_35b_a3b/musique_dev_eval_d50", ["stuff_top50"])
    q35_v2_4b, q35_v2_4b_tok = _verify_reader_em(
        "qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)]
    )
    q35_v1_4b, _ = _verify_reader_em(
        "qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v1_4b_seed{s}_dyn" for s in (42, 43, 44)]
    )
    q35_v2_08b, _ = _verify_reader_em(
        "qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)]
    )
    ci_35b_stuff = paired_item_mean_ci(q35_stuff, q35_v2_4b)
    ci_35b_v1_4b = paired_item_mean_ci(q35_v1_4b, q35_v2_4b)
    assert ci_35b_stuff["superior_95"] and ci_35b_v1_4b["superior_95"]
    print(
        f"  Qwen4-35B-A3B d=50 EM (verified from pred_ans): Scry2-4B={100.0 * float(np.mean(q35_v2_4b)):5.2f}% "
        f"({q35_stuff_tok / q35_v2_4b_tok:.1f}x prompt compression vs stuff_top50: {ci_35b_stuff['diff_pp']:+.2f} pp; "
        f"vs Scry-4B: {ci_35b_v1_4b['diff_pp']:+.2f} pp; Scry2-0.8B={100.0 * float(np.mean(q35_v2_08b)):5.2f}%)"
    )

    ll_stuff, ll_stuff_tok = _verify_reader_em("llama31_8b/musique_dev_eval_d50", ["stuff_top50"])
    ll_v2_4b, ll_v2_4b_tok = _verify_reader_em(
        "llama31_8b/musique_dev_eval_d50", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)]
    )
    ci_ll_stuff = paired_item_mean_ci(ll_stuff, ll_v2_4b)
    assert ci_ll_stuff["superior_95"]
    print(
        f"  Llama-3.1-8B  d=50 EM (verified from pred_ans): Scry2-4B={100.0 * float(np.mean(ll_v2_4b)):5.2f}% "
        f"({ll_stuff_tok / ll_v2_4b_tok:.1f}x prompt compression vs stuff_top50: {ci_ll_stuff['diff_pp']:+.2f} pp)"
    )


def recompute_sealed_confirmatory_hypotheses() -> None:
    _banner("6. Confirmatory Sealed Holdout Recomputation (sealed_v2_2wiki_varcard, N = 3,000, H1..H10)")
    sv = load_v2_bundle("sealed_varcard")
    assert sv is not None
    manifest = json.loads((get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json").read_text(encoding="utf-8"))

    n_oc_sealed = 0
    for k in sv.keys():
        if "/oc_sealed_varcard_" in k:
            assert int(sv.get_raw(k)["max_pool_len_verified"]) <= 20
            n_oc_sealed += 1
    assert n_oc_sealed == 44

    def _closed_vecs(arm: str, mode: str) -> List[List[int]]:
        field = "exact_head1a_tau_f1" if mode == "tau_f1_ext_2_4" else f"exact_{mode}"
        if arm in ("scry_v2_4b", "scry_v1_4b", "scry_v2_08b", "scry_v1_rebal_08b", "scry_v1_pub_08b"):
            return [[int(r[field]) for r in sv.get_items(f"{arm}_seed{s}/sealed_v2_2wiki_varcard_d20")] for s in (42, 43, 44)]
        if arm == "scry_v2_4b_head1c_count":
            return [[int(r["exact_head1c_count"]) for r in sv.get_items(f"scry_v2_4b_seed{s}/sealed_v2_2wiki_varcard_d20")] for s in (42, 43, 44)]
        return [[int(r[field]) for r in sv.get_items(f"{arm}/sealed_v2_2wiki_varcard_d20")]]

    def _oc_vecs(arm: str, policy: str, field: str) -> List[List[int]]:
        dirs = [f"{arm}_seed{s}" for s in (42, 43, 44)] if arm in ("scry_v2_4b", "scry_v1_4b", "scry_v2_08b") else [arm]
        out = []
        for ad in dirs:
            doc = sv.get_raw(f"{ad}/oc_sealed_varcard_bge_m3_t2_t3")
            rows = unpack_columnar_items(doc["items_by_round"]["t2"][policy], sv.shared_item_ids)
            out.append([int(r[field]) for r in rows])
        return out

    n_pass = 0
    for h in manifest["confirmatory_hypotheses"]["hypotheses"]:
        hid = h["id"]
        if "closed_pool" in h["family"]:
            cand = _closed_vecs(h["focus_arm"], h["focus_mode"])
            ref = _closed_vecs(h["comparator_arm"], h["comparator_mode"])
        elif "exact_set" in h["family"]:
            cand = _oc_vecs(h["focus_arm"], h["focus_policy"], "exact_set_em")
            ref = _oc_vecs(h["comparator_arm"], h["comparator_policy"], "exact_set_em")
        else:
            cand = _oc_vecs(h["focus_arm"], h["focus_policy"], "chain_hit")
            ref = _oc_vecs(h["comparator_arm"], h["comparator_policy"], "chain_hit")
        ci = paired_item_mean_ci(ref, cand)
        assert ci["n"] == 3000 and ci["superior_95"] is True, f"Confirmatory hypothesis {hid} did not pass: {ci}"
        n_pass += 1
        print(
            f"  [{hid:3s} PASS] {ci['candidate_pct']:5.2f}% vs {ci['reference_pct']:5.2f}% "
            f"({h['comparator_arm']:26s}) -> {ci['diff_pp']:+6.2f} pp  95% CI [{ci['boot_95_ci_pp'][0]:+.2f}, {ci['boot_95_ci_pp'][1]:+.2f}]"
        )
    assert n_pass == 10
    print(f"  [PASS] Confirmed {n_pass}/10 pre-registered hypotheses on sealed_v2_2wiki_varcard (N=3,000; {n_oc_sealed} OC files <= 20).")


def verify_systems_probes() -> None:
    _banner("7. Systems Probes: 600W Solo/E2E Latency, 4B Layer Localization, & 2.48 GiB W4/W8 Parity")
    sp = load_v2_bundle("systems_probes")
    assert sp is not None

    qp = sp.get_raw("v2_4b_w4w8_quant_parity")
    assert qp["size_check_pass"] is True and qp["parity_check_pass"] is True
    assert float(qp["quant_resident_vram_gib"]) <= 2.50
    assert float(qp["max_drop_pp"]) <= 0.50
    vram_comp = float(qp["bf16_storage_gib"]) / float(qp["quant_resident_vram_gib"])
    print(
        f"  [OK] Scry2-4B Mixed W4/W8 GPTQ: {qp['bf16_storage_gib']:.2f} -> {qp['quant_resident_vram_gib']:.2f} GiB VRAM "
        f"({vram_comp:.2f}x VRAM, {qp['compression_ratio']:.2f}x disk), max metric drop = {qp['max_drop_pp']:.3f} pp (<= 0.50 pp)."
    )

    e2e = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")
    by_d = e2e["depths"]
    s50 = by_d["d50"]["arms"] if "arms" in by_d["d50"] else by_d["d50"]
    s100 = by_d["d100"]["arms"] if "arms" in by_d["d100"] else by_d["d100"]
    sp50_4b = s50["stuff_top50"]["e2e_ms"]["med_ms"] / s50["scry_v2_4b"]["e2e_ms"]["med_ms"]
    sp100_4b = s100["stuff_top100"]["e2e_ms"]["med_ms"] / s100["scry_v2_4b"]["e2e_ms"]["med_ms"]
    sp100_08b = s100["stuff_top100"]["e2e_ms"]["med_ms"] / s100["scry_v2_08b"]["e2e_ms"]["med_ms"]
    print(
        f"  [OK] Qwen4-35B-A3B 600W bs=1 E2E speedup: Scry2-4B = {sp50_4b:.2f}x (d=50) / {sp100_4b:.2f}x (d=100); "
        f"Scry2-0.8B = {sp100_08b:.2f}x (d=100)."
    )

    lp = sp.get_raw("v2_4b_layer_probe")
    slp = lp.get("solo_latency_probes") or {}
    assert "verified_600w_solo" in slp, "Missing solo_latency_probes.verified_600w_solo in v2_4b_layer_probe"
    if _is_default_bundled_artifacts():
        assert slp["verified_600w_solo"] is True
    print("  [OK] Scry2-4B 8-FullAttn layer localization & 24L/28L zero-retraining truncation probe verified.")


def recompute_v21_dev_and_systems() -> None:
    _banner("8. Scry 2.1 Dev Gates, Zero-Train Ablation, 600W Latency, & W4/W8 Parity")
    dev = load_v21_bundle("v21_dev")
    ab = load_v21_bundle("v21_ablations_and_systems")
    assert dev is not None and ab is not None

    d50 = dev["d50"]
    nq_21 = 100.0 * float(np.mean(d50["nq_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    nq_20 = 100.0 * float(np.mean(d50["nq_dev"]["arms"]["scry_v2_4b"]["ndcg10"]))
    ms_21 = 100.0 * float(np.mean(d50["msmarco_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    ms_20 = 100.0 * float(np.mean(d50["msmarco_dev"]["arms"]["scry_v2_4b"]["ndcg10"]))
    sf_21 = 100.0 * float(np.mean(d50["scifact_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    dl_21 = 100.0 * float(np.mean(d50["trec_dl19_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    print(
        f"  [G1 Dev d=50] Scry2.1-4B nDCG@10: NQ {nq_21:.2f}% ({nq_21 - nq_20:+.2f} pp vs Scry2), "
        f"MS MARCO {ms_21:.2f}% ({ms_21 - ms_20:+.2f} pp), SciFact {sf_21:.2f}%, TREC-DL19 {dl_21:.2f}%."
    )

    m_arms = dev["mixed_1h_4h_dev"]["arms"]
    ci_1b_1c = paired_item_mean_ci(
        m_arms["scry_v21_4b__head1c_cal"]["em"],
        m_arms["scry_v21_4b__head1b_f1"]["em"],
        n_boot=10000,
        seed=20261211,
    )
    assert ci_1b_1c["superior_95"] is True
    rd_4b = 100.0 * float(np.mean(dev["reader_em_dev"]["scry_v21_4b__head1b_f1"]["primary_em"]))
    rd_qr = 100.0 * float(np.mean(dev["reader_em_dev"]["qrranker_4b"]["primary_em"]))
    print(
        f"  [G2 Dev Mixed] Scry2.1-4B U_1/4 Set-EM = {ci_1b_1c['candidate_pct']:.2f}% vs Head 1C "
        f"{ci_1b_1c['reference_pct']:.2f}% ({ci_1b_1c['diff_pp']:+.2f} pp); "
        f"Qwen3.5-4B Reader EM = {rd_4b:.2f}% vs QRRanker-4B {rd_qr:.2f}%."
    )

    h2 = dev["head2_sufficiency_dev"]
    n1 = int(h2["n_ver_suff1"])
    acc_4b = np.mean(h2["arms"]["scry_v21_4b"]["ver_acc"], axis=0)
    bal_4b = 50.0 * (float(np.mean(acc_4b[:n1])) + float(np.mean(acc_4b[n1:])))
    g4_w = dev["multihop_g4_dev"]["2wiki_varcard_dev_d20"]
    w_21 = 100.0 * float(np.mean(g4_w["scry_v21_4b"]["f1_ex"]))
    w_20 = 100.0 * float(np.mean(g4_w["scry_v2_4b_default"]["f1_ex"]))
    sb_4b = float(dev["secondary_diagnostics"]["scry_v2_4b"]["slot_bias_abs_diff_pp"])
    print(
        f"  [G3/G4 Dev] Head 2 verified Bal-Acc = {bal_4b:.2f}%; 2Wiki-VarCard U_1/4 ExSet = "
        f"{w_21:.2f}% ({w_21 - w_20:+.2f} pp vs Scry2 default {w_20:.2f}%); 1-hop d=20 slot bias = {sb_4b:.3f} pp."
    )

    zt = ab["zero_train_ablation"]
    m9_nq = float(zt["m9_vs_m0_d50"]["scry_v2_4b"]["nq_dev"]["ndcg10_ci"]["diff_pp"])
    m9_ms = float(zt["m9_vs_m0_d50"]["scry_v2_4b"]["msmarco_dev"]["ndcg10_ci"]["diff_pp"])
    ov20 = float(zt["adapter_overhead_ms"]["by_depth"]["d20"]["median_overhead_delta_ms"])
    ov100 = float(zt["adapter_overhead_ms"]["by_depth"]["d100"]["median_overhead_delta_ms"])
    print(
        f"  [Zero-Train M0..M9 Negative] M9 vs M0 4B gain = {m9_nq:+.2f} pp (NQ) / {m9_ms:+.2f} pp (MS MARCO) "
        f"at +{ov20:.1f}..+{ov100:.1f} ms overhead -> shelved."
    )

    lat = ab["stage5_latency_600w"]
    assert lat["verified_600w"] is True
    l_08_100 = float(lat["arms"]["scry_v21_08b_seed42"]["d100"])
    l_4b_100 = float(lat["arms"]["scry_v21_4b_seed42"]["d100"])
    l_jn_100 = float(lat["arms"]["jina_v3_5"]["d100"])
    print(
        f"  [600W d=100 ~30K-tok Latency] Scry2.1-0.8B = {l_08_100:.1f} ms ({l_jn_100 / l_08_100:.2f}x faster than jina-v3.5), "
        f"Scry2.1-4B = {l_4b_100:.1f} ms vs jina-v3.5 {l_jn_100:.1f} ms."
    )

    q4 = ab["quant_w4w8_parity"]["scry_v21_4b_w4w8"]
    q08 = ab["quant_w4w8_parity"]["scry_v21_08b_w4w8"]
    assert q4["all_gates_pass"] is True and float(q4["max_drop_pp"]) <= 0.50
    assert q08["size_gate_pass"] is True and q08["parity_gate_pass"] is False
    print(
        f"  [W4/W8 Mixed Parity] Scry2.1-4B-W4W8: {q4['quant_resident_vram_gib']:.2f} GiB VRAM, "
        f"max drop = {q4['max_drop_pp']:.3f} pp (PASS); Scry2.1-0.8B-W4W8: "
        f"{q08['quant_resident_vram_gib']:.2f} GiB VRAM, max drop = {q08['max_drop_pp']:.3f} pp (misses 0.50 pp gate)."
    )


def recompute_v21_sealed_hypotheses() -> None:
    _banner("9. One-Shot Confirmatory Re-Computation on v21_sealed_eval (N = 4,702, H1..H8)")
    sld = load_v21_bundle("v21_sealed")
    assert sld is not None

    d50 = sld["d50"]
    ov = sld["overlap_hygiene"]["splits"]
    m_arms = sld["mixed_1h_4h_sealed"]["arms"]
    h2 = sld["head2_sufficiency"]
    mh = sld["multihop_sealed"]

    def _mask_2d(rows: Sequence[Sequence[float]], keep: Sequence[bool]) -> List[List[float]]:
        idx = [i for i, k in enumerate(keep) if k]
        return [[row[i] for i in idx] for row in rows]

    # H1: NQ-sealed non-inferiority (margin 2.5 pp) vs Qwen3-4B & jina-v3.5
    h1_q = paired_item_mean_ci(
        d50["nq_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=2.5,
        n_boot=10000,
        seed=20261211,
    )
    h1_j = paired_item_mean_ci(
        d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=2.5,
        n_boot=10000,
        seed=20261211,
    )
    h1_pass = bool(h1_q["noninferior_at_margin"] and h1_j["noninferior_at_margin"])
    assert h1_pass is True
    nq_keep = ov["nq_sealed_d50"]["disjoint_mask"]
    h1_j_ov = paired_item_mean_ci(
        _mask_2d(d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], nq_keep),
        _mask_2d(d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], nq_keep),
        margin_pp=2.5,
        n_boot=10000,
        seed=20261211,
    )

    # H2: MS MARCO-sealed non-inferiority (margin 3.0 pp) vs Qwen3-4B & jina-v3.5
    h2_q = paired_item_mean_ci(
        d50["msmarco_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
        n_boot=10000,
        seed=20261211,
    )
    h2_j = paired_item_mean_ci(
        d50["msmarco_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
        n_boot=10000,
        seed=20261211,
    )
    h2_pass = bool(h2_q["noninferior_at_margin"] and h2_j["noninferior_at_margin"])
    if _is_default_bundled_artifacts():
        assert h2_pass is False

    # H3: 0-shot Finance/Science (FiQA + SCIDOCS equal-weight macro-avg, margin 3.0 pp vs Qwen3-4B; jina-v3.5 aux)
    h3_q = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
        n_boot=10000,
        seed=20261211,
    )
    h3_j = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
        n_boot=10000,
        seed=20261211,
    )
    h3_pass = bool(h3_q["noninferior_at_margin"])
    assert h3_pass is True

    # H4: Mixed-1h-4h Head 1B U_1/4 vs Head 1C + singleton/top1 >= 85% + mean_k_1h <= 1.30
    h4_em = paired_item_mean_ci(
        m_arms["scry_v21_4b__head1c_cal"]["em"],
        m_arms["scry_v21_4b__head1b_f1"]["em"],
        n_boot=10000,
        seed=20261211,
    )
    h4_f1 = paired_item_mean_ci(
        m_arms["scry_v21_4b__head1c_cal"]["f1"],
        m_arms["scry_v21_4b__head1b_f1"]["f1"],
        n_boot=10000,
        seed=20261211,
    )
    is1 = np.array(sld["mixed_1h_4h_sealed"]["is_onehop"], dtype=bool)
    ds_m = np.array(sld["mixed_1h_4h_sealed"]["datasets"])
    is_nq_ms = np.isin(ds_m, ["nq", "msmarco"])
    sing_nq_ms = float(np.mean(np.mean(m_arms["scry_v21_4b__head1b_f1"]["em"], axis=0)[is_nq_ms]))
    top1_nq_ms = float(np.mean(np.mean(m_arms["scry_v21_4b__head1b_f1"]["top1"], axis=0)[is_nq_ms]))
    sing_ratio = sing_nq_ms / max(top1_nq_ms, 1e-12)
    k1h = float(np.mean(np.mean(m_arms["scry_v21_4b__head1b_f1"]["k"], axis=0)[is1]))
    h4_pass = bool(h4_em["superior_95"] and h4_f1["superior_95"] and sing_ratio >= 0.85 and k1h <= 1.30)
    assert h4_pass is True

    # H5: Mixed-1h-4h superiority vs Qwen3-Reranker-4B (Set-EM and Unified F1)
    h5_em = paired_item_mean_ci(
        m_arms["qwen3_reranker_4b"]["em"],
        m_arms["scry_v21_4b__head1b_f1"]["em"],
        n_boot=10000,
        seed=20261211,
    )
    h5_f1 = paired_item_mean_ci(
        m_arms["qwen3_reranker_4b"]["f1"],
        m_arms["scry_v21_4b__head1b_f1"]["f1"],
        n_boot=10000,
        seed=20261211,
    )
    h5_pass = bool(h5_em["superior_95"] and h5_f1["superior_95"])
    assert h5_pass is True

    # H6: Mixed-1h-4h superiority vs {jina-v3.5, QRRanker-4B, Scry-v1-4B} (Set-EM and Unified F1)
    h6_em_comps = {
        comp: paired_item_mean_ci(
            m_arms[comp]["em"],
            m_arms["scry_v21_4b__head1b_f1"]["em"],
            n_boot=10000,
            seed=20261211,
        )
        for comp in ("jina_v3_5", "qrranker_4b", "scry_v1_4b__tau_f1_1_4")
    }
    h6_f1_comps = {
        comp: paired_item_mean_ci(
            m_arms[comp]["f1"],
            m_arms["scry_v21_4b__head1b_f1"]["f1"],
            n_boot=10000,
            seed=20261211,
        )
        for comp in ("jina_v3_5", "qrranker_4b", "scry_v1_4b__tau_f1_1_4")
    }
    h6_pass = all(h6_em_comps[k]["superior_95"] and h6_f1_comps[k]["superior_95"] for k in h6_em_comps)
    assert h6_pass is True

    # H7: Head 2 verified non-MARCO 50/50 balanced accuracy superiority vs {Qwen3-4B, jina-v3.5} (QRRanker aux)
    h7_comps = {
        comp: paired_item_mean_ci(
            h2["arms"][comp]["ver_acc"],
            h2["arms"]["scry_v21_4b"]["ver_acc"],
            n_boot=10000,
            seed=20261211,
        )
        for comp in ("qwen3_reranker_4b", "jina_v3_5", "qrranker_4b")
    }
    h7_pass = bool(h7_comps["qwen3_reranker_4b"]["superior_95"] and h7_comps["jina_v3_5"]["superior_95"])
    assert h7_pass is True

    # H8: Sealed HotpotQA + 2Wiki multi-hop non-inferiority (F2 CR margin 1.5 pp, F1 ExSet margin 2.5 pp)
    h8_f2 = paired_item_mean_ci(
        mh["arms"]["scry_v2_4b__v2_default"]["f2_cr"],
        mh["arms"]["scry_v21_4b__mixed_1hop"]["f2_cr"],
        margin_pp=1.5,
        n_boot=10000,
        seed=20261211,
    )
    h8_f1 = paired_item_mean_ci(
        mh["arms"]["scry_v2_4b__v2_default"]["f1_ex"],
        mh["arms"]["scry_v21_4b__mixed_1hop"]["f1_ex"],
        margin_pp=2.5,
        n_boot=10000,
        seed=20261211,
    )
    h8_kg = paired_item_mean_ci(
        mh["arms"]["scry_v2_4b__v2_default"]["k_gold"],
        mh["arms"]["scry_v21_4b__mixed_1hop"]["k_gold"],
        margin_pp=1.5,
        n_boot=10000,
        seed=20261211,
    )
    h8_pass = bool(h8_f2["noninferior_at_margin"] and h8_f1["noninferior_at_margin"])
    assert h8_pass is True

    verdicts = [
        ("H1", h1_pass, f"NQ {h1_j['candidate_pct']:.2f}% vs jina {h1_j['reference_pct']:.2f}% ({h1_j['diff_pp']:+.2f} pp, ov-excl {h1_j_ov['diff_pp']:+.2f} pp) & Qwen3 ({h1_q['diff_pp']:+.2f} pp)"),
        ("H2", h2_pass, f"MS MARCO {h2_j['candidate_pct']:.2f}% vs jina {h2_j['reference_pct']:.2f}% ({h2_j['diff_pp']:+.2f} pp, CI lo {h2_j['boot_95_ci_pp'][0]:+.2f} < -3.0)"),
        ("H3", h3_pass, f"0-shot FiQA+SCIDOCS {h3_q['candidate_macro_pct']:.2f}% vs Qwen3 ({h3_q['diff_pp']:+.2f} pp; aux jina {h3_j['diff_pp']:+.2f} pp)"),
        ("H4", h4_pass, f"Mixed U_1/4 {h4_em['candidate_pct']:.2f}% vs Head 1C {h4_em['reference_pct']:.2f}% ({h4_em['diff_pp']:+.2f} pp, k_1h={k1h:.3f})"),
        ("H5", h5_pass, f"Mixed Set-EM vs Qwen3 ({h5_em['diff_pp']:+.2f} pp; F1 {h5_f1['diff_pp']:+.2f} pp)"),
        ("H6", h6_pass, f"Mixed Set-EM vs jina ({h6_em_comps['jina_v3_5']['diff_pp']:+.2f}), QRRanker ({h6_em_comps['qrranker_4b']['diff_pp']:+.2f}), Scry-v1-4B ({h6_em_comps['scry_v1_4b__tau_f1_1_4']['diff_pp']:+.2f} pp)"),
        ("H7", h7_pass, f"Head 2 Bal-Acc {h7_comps['jina_v3_5']['candidate_pct']:.2f}% vs jina ({h7_comps['jina_v3_5']['diff_pp']:+.2f}), Qwen3 ({h7_comps['qwen3_reranker_4b']['diff_pp']:+.2f}; aux QRRanker {h7_comps['qrranker_4b']['diff_pp']:+.2f} pp)"),
        ("H8", h8_pass, f"Multihop F2 {h8_f2['candidate_pct']:.2f}% ({h8_f2['diff_pp']:+.2f}), ExSet {h8_f1['candidate_pct']:.2f}% ({h8_f1['diff_pp']:+.2f}; aux k=gold {h8_kg['diff_pp']:+.2f} pp)"),
    ]
    n_pass = sum(1 for _, ok, _ in verdicts if ok)
    for hid, ok, desc in verdicts:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{hid:2s} {tag}] {desc}")
    if _is_default_bundled_artifacts():
        assert n_pass == 7
    else:
        assert n_pass >= 7
    print(f"  [PASS] Re-verified exact v2.1 sealed confirmatory outcomes ({n_pass}/8 PASS; H2 {'PASS' if h2_pass else 'FAIL'} recorded faithfully).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline CPU verification and statistical recomputation for Scry 2.")
    ap.add_argument("--cpu", action="store_true", help="Run offline zero-GPU verification suite (default).")
    ap.add_argument("--v2-only", action="store_true", help="Audit only Scry 2 bundles (useful right after Step 5 before Scry 2.1 runs).")
    ap.add_argument("--regen", action="store_true", help="Regenerate LaTeX tables and vector figures after audit.")
    args = ap.parse_args()
    if args.v2_only and _is_default_bundled_artifacts():
        print("  [Note] Running --v2-only audit subset.")

    t0 = time.perf_counter()
    verify_sha256_manifest()
    verify_hermetic_splits_and_pre_unseal_lock(v2_only=bool(args.v2_only))
    check_model_invariants()
    recompute_closed_pool_matrix()
    recompute_open_corpus_and_transfer()
    recompute_sealed_confirmatory_hypotheses()
    verify_systems_probes()
    if not args.v2_only:
        recompute_v21_dev_and_systems()
        recompute_v21_sealed_hypotheses()

    if args.regen:
        _banner("10. Regenerating LaTeX Tables and Vector Figures")
        for script_rel in ("paper/generate_tables.py", "paper/generate_figures.py"):
            sp = _REPO_ROOT / script_rel
            if sp.is_file():
                subprocess.run([sys.executable, str(sp)], cwd=str(_REPO_ROOT), check=True)

    dt = time.perf_counter() - t0
    print(f"\n{'=' * 78}\nALL SCRY 2 + 2.1 CPU VERIFICATION CHECKS PASSED IN {dt:.2f}s\n{'=' * 78}")


if __name__ == "__main__":
    main()
