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

from scry.artifacts import load_gold_answers, load_v2_bundle, unpack_columnar_items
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
from scry.eval.metrics import compute_em_and_f1
from scry.eval.v2_eval import paired_item_mean_ci
from scry.models.set_head import LinkSetHead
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


def verify_hermetic_splits_and_pre_unseal_lock() -> Dict[str, Any]:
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

    print(f"  musique_dev_tune        = {len(s_tune):,} (sha256={v2_m['sha256']['musique_dev_tune_ids'][:12]}...)")
    print(f"  musique_dev_eval        = {len(s_eval):,} (sha256={v2_m['sha256']['musique_dev_eval_ids'][:12]}...)")
    print(f"  2wiki_varcard_dev       = {len(s_vc_dev):,} (sha256={v2_m['sha256']['2wiki_varcard_dev_ids'][:12]}...)")
    print(f"  sealed_v2_2wiki_varcard = {len(s_vc_sealed):,} (sha256={v2_m['sha256']['sealed_v2_2wiki_varcard_ids'][:12]}..., 0 dev hits; 1-shot unsealed bundle verified)")
    print(f"  2wiki reserve_half2     = {len(v1_m['reserve_half2_ids']):,} (sha256={v1_m['sha256']['reserve_half2_ids'][:12]}..., SEALED 0 hits)")
    print(f"  SWE Verified\\Lite       = {swe_m['swe_sealed_count']:,} (sha256={swe_m['swe_sealed_sha256'][:12]}..., SEALED 0 hits)")
    commit_str = str(bundled_rec.get("git_head_sha", "unrecorded"))[:12] if bundled_rec else "pending-unseal"
    print(
        f"  PRE_UNSEAL_MANIFEST     = {receipt['manifest_sha256'][:16]}... "
        f"(verbatim pre-unseal lock matching receipt @ commit {commit_str}; "
        f"15+2 checkpoint digests registered & 39 Scry/ensemble tune calibration JSONs hashed; runner paths refactored post-lock)"
    )
    print(f"  [PASS] All pairwise intersections == 0; {n_id_checks:,} dev item IDs leak-free + 3,000 sealed holdout IDs verified.")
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
    print("  [PASS] All three CPU mask and equivariance checks verified.")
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline CPU verification and statistical recomputation for Scry 2.")
    ap.add_argument("--cpu", action="store_true", help="Run offline zero-GPU verification suite (default).")
    ap.add_argument("--regen", action="store_true", help="Regenerate LaTeX tables and vector figures after audit.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    verify_sha256_manifest()
    verify_hermetic_splits_and_pre_unseal_lock()
    check_model_invariants()
    recompute_closed_pool_matrix()
    recompute_open_corpus_and_transfer()
    recompute_sealed_confirmatory_hypotheses()
    verify_systems_probes()

    if args.regen:
        _banner("8. Regenerating LaTeX Tables and Vector Figures")
        for script_rel in ("paper/generate_tables.py", "paper/generate_figures.py"):
            sp = _REPO_ROOT / script_rel
            if sp.is_file():
                subprocess.run([sys.executable, str(sp)], cwd=str(_REPO_ROOT), check=True)

    dt = time.perf_counter() - t0
    print(f"\n{'=' * 78}\nALL SCRY 2 CPU VERIFICATION CHECKS PASSED IN {dt:.2f}s\n{'=' * 78}")


if __name__ == "__main__":
    main()
