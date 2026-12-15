from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from conftest import MockOffsetTokenizer, make_tiny_qwen35_lm
from scry.config import resolve_split_manifest_path, sha256_file
from scry.data.code_locks import get_swe_sealed_ids
from scry.data.locks import get_reserve_half2_ids
from scry.data.v2_locks import get_sealed_v2_2wiki_varcard_ids
from scry.data.v21_locks import (
    EXPECTED_V21_SEALED_EVAL_SHA256,
    EXPECTED_V21_SEALED_TOTAL_COUNT,
    V21HoldoutLockError,
    _verify_v21_manifest_dict,
    assert_pool_v21_locks,
    assert_v21_locks,
    get_v21_sealed_eval_ids,
    load_v21_split_manifest,
)
from scry.data.v21_unseal import (
    DEFAULT_V21_BUNDLED_UNSEAL_RECEIPT,
    DEFAULT_V21_PRE_UNSEAL_MANIFEST,
    EXPECTED_V21_BUNDLED_RECEIPT_SHA256,
    EXPECTED_V21_MANIFEST_SHA256,
    REQUIRED_V21_EXTERNAL_ARMS,
    V21UnsealError,
    build_v21_pre_unseal_manifest,
    verify_v21_unseal_lock,
)
from scry.eval.v21_calibration import (
    betainc,
    betaincinv,
    clopper_pearson_lcb,
    compute_mrr_at_k,
    compute_ndcg_cut_k,
    decode_head1b_v21_modes,
    stratified_equal_weight_paired_ci,
)
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.set_head import LinkSetHead, SubsetTables
from scry.sdk.router import ScryRouter


def test_v21_four_holdout_locks_fail_closed_and_disjoint(monkeypatch: pytest.MonkeyPatch) -> None:
    v21_m = load_v21_split_manifest()
    v21_sealed = get_v21_sealed_eval_ids()
    v2_sealed = get_sealed_v2_2wiki_varcard_ids()
    res_sealed = get_reserve_half2_ids()
    swe_sealed = get_swe_sealed_ids()

    assert len(v21_sealed) == EXPECTED_V21_SEALED_TOTAL_COUNT == 4702
    assert v21_m["sha256"]["v21_sealed_eval_ids"] == EXPECTED_V21_SEALED_EVAL_SHA256
    assert len(v21_sealed & v2_sealed) == 0
    assert len(v21_sealed & res_sealed) == 0
    assert len(v21_sealed & swe_sealed) == 0

    assert_v21_locks(["clean_v21_dev_0", "clean_v21_dev_1"])

    for bad_id in (
        next(iter(v21_sealed)),
        next(iter(v2_sealed)),
        next(iter(res_sealed)),
        next(iter(swe_sealed)),
    ):
        with pytest.raises(V21HoldoutLockError):
            assert_v21_locks([bad_id])

    with pytest.raises(V21HoldoutLockError):
        assert_pool_v21_locks([{"item_id": "ok_0", "meta": {"source_id": next(iter(v21_sealed))}}])

    monkeypatch.setenv("SCRY_BYPASS_LOCKS", "1")
    monkeypatch.setenv("SCRY_UNSEAL", "1")
    with pytest.raises(V21HoldoutLockError):
        assert_v21_locks([next(iter(v21_sealed))])


def test_v21_split_and_pre_unseal_manifest_tamper_rejection(tmp_path: Path) -> None:
    raw = json.loads(resolve_split_manifest_path("v21_split_manifest.json").read_text(encoding="utf-8"))
    _verify_v21_manifest_dict(raw)

    tampered = copy.deepcopy(raw)
    tampered["nq_sealed_ids"][0] = "tampered_nq_id"
    with pytest.raises(V21HoldoutLockError):
        _verify_v21_manifest_dict(tampered)

    receipt = verify_v21_unseal_lock(
        manifest_path=DEFAULT_V21_PRE_UNSEAL_MANIFEST,
        check_git_clean=False,
        write_receipt=False,
        verify_checkpoints_on_disk=False,
        verify_runner_code_on_disk=False,
    )
    assert receipt["manifest_sha256"] == EXPECTED_V21_MANIFEST_SHA256
    assert receipt["n_checkpoints_verified"] == 15
    assert receipt["n_calibration_files_hashed"] == 26
    assert receipt["v21_sealed_eval_count"] == 4702
    assert sha256_file(DEFAULT_V21_BUNDLED_UNSEAL_RECEIPT) == EXPECTED_V21_BUNDLED_RECEIPT_SHA256

    bad_manifest = json.loads(DEFAULT_V21_PRE_UNSEAL_MANIFEST.read_text(encoding="utf-8"))
    bad_manifest["split_manifests"]["v21_sealed_eval_count"] = 999
    bad_p = tmp_path / "BAD_V21_MANIFEST.json"
    bad_p.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(V21UnsealError):
        verify_v21_unseal_lock(
            manifest_path=bad_p,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=False,
        )


def test_u14_anti_hedging_and_v21_calibration_math() -> None:
    tb = SubsetTables(m=8, max_size=4)
    assert tb.u14_matrix.shape == (162, 162)
    assert torch.allclose(torch.diag(tb.u14_matrix), torch.ones(162))

    # Pure singleton posterior p_0 = 0.55, p_1 = 0.45:
    # pure F1 hedges to pair (0, 1) because (2/3)*(0.55 + 0.45) = 0.667 > 0.55;
    # U_{1/4} picks singleton (0,) because 0.75*(2/3)*(0.55 + 0.45) = 0.50 < 0.55.
    p_sing = torch.zeros(162, dtype=torch.float32)
    p_sing[0] = 0.55
    p_sing[1] = 0.45
    assert tb.subsets[int(torch.argmax(tb.f1_matrix @ p_sing).item())] == (0, 1)
    assert tb.subsets[int(torch.argmax(tb.u14_matrix @ p_sing).item())] == (0,)

    # Verify decode_head1b_v21_modes agrees with SubsetTables.u14_matrix
    logits = [-40.0] * 162
    logits[0] = math.log(0.55)
    logits[1] = math.log(0.45)
    dec_f1 = decode_head1b_v21_modes(list(range(8)), logits, temperature=1.0, utility="bayes_f1")
    dec_u14 = decode_head1b_v21_modes(list(range(8)), logits, temperature=1.0, utility="u_1_4")
    assert sorted(dec_f1["bayes_f1"]) == [0, 1]
    assert dec_u14["bayes_f1"] == [0]

    # Beta incomplete / inverse roundtrip and Clopper-Pearson LCB accuracy
    for a, b, q in ((2.5, 5.0, 0.10), (15.0, 3.0, 0.05), (620.0, 44.0, 0.10)):
        x = betaincinv(q, a, b)
        assert abs(betainc(a, b, x) - q) < 1e-9
    lcb = clopper_pearson_lcb(620.0, 663.0, alpha=0.10)
    assert abs(lcb - 0.9211204) < 1e-5
    assert clopper_pearson_lcb(0.0, 100.0, alpha=0.10) == 0.0

    # Linear-gain trec_eval nDCG@10 and MRR@10
    ndcg_perf = compute_ndcg_cut_k(["d0", "d1", "d2"], [3.0, 1.0, 0.0], {"d0": 2, "d1": 1}, k=10)
    assert abs(ndcg_perf - 1.0) < 1e-9
    ndcg_swapped = compute_ndcg_cut_k(["d0", "d1", "d2"], [0.0, 1.0, 3.0], {"d0": 2, "d1": 1}, k=10)
    assert 0.0 < ndcg_swapped < 1.0
    assert abs(compute_mrr_at_k(["d0", "d1", "d2"], [0.1, 2.0, 0.5], {"d1": 2, "d2": 1}, k=10, rel_threshold=2) - 1.0) < 1e-9

    # Stratified equal-weight paired CI
    ci = stratified_equal_weight_paired_ci(
        [[0.2, 0.3, 0.4]], [[0.4, 0.5, 0.6]],
        [[0.1, 0.2]], [[0.2, 0.3]],
        margin_pp=3.0,
        n_boot=200,
        seed=42,
    )
    assert abs(ci["diff_pp"] - 15.0) < 1e-6
    assert ci["superior_95"] is True


def test_calibration_profiles_non_mutating_and_router_u14(tmp_path: Path) -> None:
    torch.manual_seed(7)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    model.calibration_profiles = {
        "default": {
            "set_temperature": 1.0,
            "set_card_bias": [-6.0, 0.0, 0.5, 1.0],
            "set_decode_utility": "bayes_f1",
            "min_dynamic_k": 2,
        },
        "mixed_1hop": {
            "set_temperature": 1.4,
            "set_card_bias": [0.3, 0.0, -0.2, -0.4],
            "set_decode_utility": "u_1_4",
            "min_dynamic_k": 1,
            "suff_temperature": 1.1,
            "suff_bias": -0.2,
            "tau_stop": 0.65,
        },
    }

    assert isinstance(model.set_head, LinkSetHead)
    orig_t = float(model.set_head.set_temperature.item())
    orig_b = model.set_head.set_card_bias.detach().clone()

    cands = [f"Doc {i}: fact about entity {i}." for i in range(6)]
    p_def = model.predict_pool("Which entity?", cands, calibration_profile="default")
    p_mix = model.predict_pool("Which entity?", cands, calibration_profile="mixed_1hop")
    assert p_def["calibration_profile"] == "default"
    assert p_mix["calibration_profile"] == "mixed_1hop"
    assert float(model.set_head.set_temperature.item()) == orig_t
    assert torch.allclose(model.set_head.set_card_bias, orig_b)

    # Save and reload with calibration_profiles.json through ScryRouter
    ckpt_dir = tmp_path / "tiny_v21_ckpt"
    model.save_checkpoint(ckpt_dir)
    (ckpt_dir / "calibration_profiles.json").write_text(
        json.dumps(model.calibration_profiles, indent=2), encoding="utf-8"
    )

    router = ScryRouter(model, calibration_profile="auto")
    assert router.calibration_profile == "mixed_1hop"
    res = router.route("Which entity?", cands)
    assert res["calibration_profile"] == "mixed_1hop"
    assert res["set_decode_utility"] == "u_1_4"
    assert 1 <= len(res["selected_indices"]) <= 4
    assert isinstance(res["stop_search"], bool)


def test_build_fresh_v21_pre_unseal_manifest_and_verify_roundtrip(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "checkpoints"
    specs = (
        ("scry_v21_4b_seed{s}", True),
        ("scry_v21_08b_seed{s}", True),
        ("scry_v2_4b_seed_{s}", True),
        ("scry_v2_0_8b_seed_{s}", True),
        ("scry_v1_4b_seed_{s}", False),
    )
    first_safetensor: Path | None = None
    for tpl, has_set in specs:
        for s in (42, 43, 44):
            cdir = ckpt_root / tpl.format(s=s) / "final"
            (cdir / "backbone").mkdir(parents=True, exist_ok=True)
            sf_p = cdir / "backbone" / "model.safetensors"
            sf_p.write_bytes(f"safetensors::{tpl}::{s}".encode("utf-8"))
            if first_safetensor is None:
                first_safetensor = sf_p
            (cdir / "scry_heads.pt").write_bytes(f"heads::{tpl}::{s}".encode("utf-8"))
            if has_set:
                (cdir / "scry_set_head.pt").write_bytes(f"set_head::{tpl}::{s}".encode("utf-8"))

    out_manifest = tmp_path / "V21_PRE_UNSEAL_MANIFEST.json"
    built = build_v21_pre_unseal_manifest(
        out_path=out_manifest,
        ckpt_dir=ckpt_root,
        v21_cal_dir=tmp_path / "empty_v21_cals",
        v2_closure_dir=tmp_path / "empty_v2_cals",
    )
    assert built["status"] == "V21_PRE_UNSEAL_FROZEN_SINGLE_OPERATING_POINT_LOCK"
    assert "packaged_runner_code_sha256" in built

    rec = verify_v21_unseal_lock(
        manifest_path=out_manifest,
        check_git_clean=False,
        write_receipt=True,
        receipt_path=tmp_path / "v21_unseal_receipt.json",
        verify_checkpoints_on_disk=True,
        ckpt_dir=ckpt_root,
    )
    assert rec["checkpoints_verified_on_disk"] is True
    assert rec["runner_code_verified_on_disk"] is True
    assert rec["n_checkpoints_verified"] == 15
    assert rec["n_calibration_files_hashed"] == 26

    # Tampering with a locked safetensors file must fail closed.
    assert first_safetensor is not None
    first_safetensor.write_bytes(b"tampered_weights")
    with pytest.raises(V21UnsealError):
        verify_v21_unseal_lock(
            manifest_path=out_manifest,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=True,
            ckpt_dir=ckpt_root,
        )


def test_evaluate_v21_sealed_summary_and_pack_bundle_roundtrip(tmp_path: Path) -> None:
    from scripts.pack_v21_results_bundle import _load_cals, pack_v21_sealed, sync_v21_supporting_artifacts
    from scripts.run_v21_sealed_unseal import evaluate_v21_sealed_summary, load_locked_v21_calibrations

    manifest = json.loads(DEFAULT_V21_PRE_UNSEAL_MANIFEST.read_text(encoding="utf-8"))
    repo_root = Path(__file__).resolve().parents[1]
    cals_eval = load_locked_v21_calibrations(manifest, root=repo_root)
    cals_pack = _load_cals(manifest, repo_root)

    def _mk_1h_item(ds: str, idx: int) -> dict:
        return {
            "item_id": f"{ds}:q{idx}",
            "dataset": ds,
            "question": f"Question {idx}?",
            "is_onehop": True,
            "n_hops": 1,
            "gold_indices": [0],
            "full_qrels": {"d0": 2, "d1": 0, "d2": 0, "d3": 0},
            "candidates": [{"doc_id": f"d{j}", "bm25_score": float(4 - j), "bge_m3_score": float(4 - j) * 0.2} for j in range(4)],
        }

    def _mk_mh_item(ds: str, idx: int) -> dict:
        return {
            "item_id": f"{ds}_mh_{idx}",
            "dataset": ds,
            "question": f"Multi-hop {idx}?",
            "is_onehop": False,
            "n_hops": 2,
            "gold_indices": [0, 1],
            "candidates": [{"doc_id": f"m{j}"} for j in range(4)],
        }

    unseal_dir = tmp_path / "v21_unseal"
    pools_dir = unseal_dir / "sealed_pools"
    raw_dir = unseal_dir / "raw_preds"
    pools_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    nq_d50 = [_mk_1h_item("nq", i) for i in range(4)]
    ms_d50 = [_mk_1h_item("msmarco", i) for i in range(4)]
    fq_d50 = [_mk_1h_item("fiqa", i) for i in range(4)]
    sd_d50 = [_mk_1h_item("scidocs", i) for i in range(4)]
    dl_d50 = [_mk_1h_item("trec_dl20", i) for i in range(2)]
    dl_nonrel = [{**_mk_1h_item("trec_dl20", 10 + i), "gold_indices": []} for i in range(2)]
    hp_d20 = [_mk_mh_item("hotpotqa_sealed", i) for i in range(2)]
    w2_d20 = [_mk_mh_item("2wiki_sealed", i) for i in range(2)]
    mixed_intact = [_mk_1h_item("nq", 100 + i) for i in range(2)] + [_mk_1h_item("msmarco", 200 + i) for i in range(2)] + hp_d20 + w2_d20
    mixed_suff0 = [{**_mk_1h_item("nq", 300 + i), "gold_indices": []} for i in range(2)] + [
        {**_mk_mh_item("hotpotqa_sealed", 400 + i), "gold_indices": [0]} for i in range(2)
    ]
    mixed_suff_view = {
        "suff1_item_ids": [mixed_intact[0]["item_id"], mixed_intact[2]["item_id"], hp_d20[0]["item_id"], w2_d20[0]["item_id"]],
        "suff0_items": mixed_suff0,
    }
    overlap = {
        "stage1_1hop_gold_doc_counts": {"nq": 10, "msmarco": 20},
        "stage1_multihop_gold_para_count": 30,
        "stage1_multihop_gold_title_count": 15,
        "splits": {
            "nq_sealed_d50": {"n_total": 4, "n_overlap": 1, "n_disjoint": 3, "overlap_pct": 25.0, "disjoint_mask": [True, False, True, True]},
            "msmarco_sealed_d50": {"n_total": 4, "n_overlap": 0, "n_disjoint": 4, "overlap_pct": 0.0, "disjoint_mask": [True, True, True, True]},
            "hotpotqa_sealed_d20": {"n_total": 2, "n_overlap": 0, "n_disjoint": 2, "overlap_pct": 0.0, "disjoint_mask": [True, True]},
            "2wiki_sealed_d20": {"n_total": 2, "n_overlap": 1, "n_disjoint": 1, "overlap_pct": 50.0, "disjoint_mask": [True, False]},
        },
    }

    sealed_bundle = {
        "nq_sealed_d50": nq_d50,
        "msmarco_sealed_d50": ms_d50,
        "fiqa_sealed_d50": fq_d50,
        "scidocs_sealed_d50": sd_d50,
        "trec_dl20_sealed_d50": dl_d50,
        "trec_dl20_verified_nonrel_d20": dl_nonrel,
        "hotpotqa_sealed_d20": hp_d20,
        "2wiki_sealed_d20": w2_d20,
        "mixed_1h_4h_sealed_intact_d20": mixed_intact,
        "mixed_1h_4h_sealed_suff_view_d20": mixed_suff_view,
        "overlap_hygiene": overlap,
    }
    for k, v in sealed_bundle.items():
        (pools_dir / f"{k}.json").write_text(json.dumps(v), encoding="utf-8")

    scry_tags = [
        f"{fam}_seed{sd}"
        for fam in ("scry_v21_4b", "scry_v21_08b", "scry_v2_4b", "scry_v2_08b", "scry_v1_4b")
        for sd in (42, 43, 44)
    ]
    pool_map = {
        "nq_sealed_d50": nq_d50,
        "msmarco_sealed_d50": ms_d50,
        "fiqa_sealed_d50": fq_d50,
        "scidocs_sealed_d50": sd_d50,
        "trec_dl20_sealed_d50": dl_d50,
        "trec_dl20_verified_nonrel_d20": dl_nonrel,
        "mixed_1h_4h_sealed_intact_d20": mixed_intact,
        "mixed_1h_4h_sealed_suff0_d20": mixed_suff0,
    }
    for tag in [*scry_tags, *REQUIRED_V21_EXTERNAL_ARMS]:
        is_scry = tag in scry_tags
        tdir = raw_dir / tag
        tdir.mkdir(parents=True)
        bias = 1.0 if tag.startswith("scry_v21_") else 0.2
        for pn, items in pool_map.items():
            recs = []
            for it in items:
                is_suff0 = pn in ("mixed_1h_4h_sealed_suff0_d20", "trec_dl20_verified_nonrel_d20")
                scores = [3.0 + bias, 2.0 + bias, -1.0, -2.0] if not is_suff0 else [-2.0, -2.5, -3.0, -3.5]
                r = {"item_id": it["item_id"], "scores": scores, "probs": [0.85, 0.70, 0.05, 0.02]}
                if is_scry:
                    sub_logits = [-8.0] * 162
                    if len(it.get("gold_indices") or []) >= 2:
                        sub_logits[8] = 6.0  # subset (0, 1)
                    else:
                        sub_logits[0] = 6.0  # singleton (0,)
                    r["raw_subset_logits_162"] = sub_logits
                    r["top8_indices"] = [0, 1, 2, 3]
                    r["count_logits"] = [4.0, 0.0, -2.0, -3.0] if len(it.get("gold_indices") or []) <= 1 else [-2.0, 4.0, -2.0, -3.0]
                    r["suff_logit"] = 3.5 if not is_suff0 else -4.0
                recs.append(r)
            (tdir / f"{pn}.json").write_text(json.dumps({"items": recs}), encoding="utf-8")

    receipt = {"stage": "v21_sealed_eval", "manifest_sha256": EXPECTED_V21_MANIFEST_SHA256}
    (unseal_dir / "v21_unseal_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    summary = evaluate_v21_sealed_summary(sealed_bundle, raw_dir, cals_eval, receipt)
    (unseal_dir / "v21_unseal_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # pack_v21_sealed asserts <= 1e-6 parity against v21_unseal_summary.json across d50 and H1..H8 CIs.
    packed = pack_v21_sealed(repo_root, cals_pack, unseal_dir=unseal_dir)
    assert packed["schema_version"] == 1
    assert len(packed["d50"]["nq_sealed_d50"]["item_ids"]) == 4

    art_repro = tmp_path / "artifacts_repro"
    copied = sync_v21_supporting_artifacts(
        out_artifacts_dir=art_repro,
        src_root=repo_root,
        manifest=manifest,
        manifest_path=DEFAULT_V21_PRE_UNSEAL_MANIFEST,
        unseal_dir=unseal_dir,
        copy_calibration=True,
    )
    assert copied["calibration_v21"] == 20
    assert (art_repro / "pre_unseal" / "V21_PRE_UNSEAL_MANIFEST.json").is_file()
    assert (art_repro / "pre_unseal" / "v21_unseal_receipt.json").is_file()


def test_v21_continuation_config_defaults_and_scale_lrs() -> None:
    from scripts.train_scry_v21 import ContinuationConfig, compute_step_lrs

    cfg08 = ContinuationConfig(lr_head=2e-4, lr_scale=1.0)
    assert cfg08.span_weight == 0.5
    assert cfg08.span_pos_weight == 20.0
    assert cfg08.ablation_1a_weight == 0.5
    assert cfg08.head1b_weight == 1.0
    assert cfg08.head1c_weight == 1.0
    assert cfg08.head1b_f1_weight == 0.5
    assert math.isclose(compute_step_lrs(19, cfg08)["lr_head"], 2e-4, rel_tol=1e-6)
    assert math.isclose(compute_step_lrs(140, cfg08)["lr_backbone"], 5e-6, rel_tol=1e-6)
    assert math.isclose(compute_step_lrs(140, cfg08)["lr_w"], 3e-5, rel_tol=1e-6)

    cfg4b = ContinuationConfig(lr_head=1.2e-4, lr_scale=0.5)
    assert math.isclose(compute_step_lrs(19, cfg4b)["lr_head"], 6e-5, rel_tol=1e-6)
    assert math.isclose(compute_step_lrs(140, cfg4b)["lr_backbone"], 2.5e-6, rel_tol=1e-6)
    assert math.isclose(compute_step_lrs(140, cfg4b)["lr_w"], 1.5e-5, rel_tol=1e-6)


def test_router_per_call_profile_tau_stop_and_export_calibration_profiles(tmp_path: Path) -> None:
    torch.manual_seed(11)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    # Set sharply separated tau_stop values between default (0.05) and mixed_1hop (0.99).
    with torch.no_grad():
        model.heads.tau_stop.fill_(0.05)
    model.calibration_profiles = {
        "default": {"set_decode_utility": "bayes_f1", "min_dynamic_k": 2, "tau_stop": 0.05},
        "mixed_1hop": {
            "set_temperature": 1.2,
            "set_card_bias": [0.1, 0.0, -0.1, -0.2],
            "set_decode_utility": "u_1_4",
            "min_dynamic_k": 1,
            "suff_temperature": 1.0,
            "suff_bias": 0.0,
            "tau_stop": 0.99,
        },
    }
    router = ScryRouter(model, calibration_profile="auto")
    assert router.calibration_profile == "mixed_1hop"
    cands = [f"Doc {i}: fact about entity {i}." for i in range(6)]

    # Verify route, predict_pool, and predict_pool_batch all honor per-call profile tau_stop.
    r_mix = router.route("Which entity?", cands)
    r_def = router.route("Which entity?", cands, calibration_profile="default")
    p_def = router.predict_pool("Which entity?", cands, calibration_profile="default")
    b_def = router.predict_pool_batch(["Which entity?"], [cands], calibration_profile="default")[0]
    assert 0.05 < r_def["p_sufficient"] < 0.99
    assert r_def["stop_search"] is True
    assert r_mix["stop_search"] is False
    assert p_def["calibration_profile"] == "default"
    assert p_def["stop_search"] is True
    assert b_def["calibration_profile"] == "default"
    assert b_def["stop_search"] is True

    # Verify export_bf16 and export_int4 both persist calibration_profiles.json.
    exp_bf16 = router.export_bf16(tmp_path / "exp_bf16")
    assert (exp_bf16 / "calibration_profiles.json").is_file()
    loaded_bf16_cal = json.loads((exp_bf16 / "calibration_profiles.json").read_text(encoding="utf-8"))
    assert "mixed_1hop" in loaded_bf16_cal

    exp_int4 = router.export_int4(tmp_path / "exp_int4", quant_preset="int4_rtn", group_size=16, embed_group_size=16)
    assert (exp_int4 / "calibration_profiles.json").is_file()
    loaded_int4_cal = json.loads((exp_int4 / "calibration_profiles.json").read_text(encoding="utf-8"))
    assert "mixed_1hop" in loaded_int4_cal


def test_v21_scripts_runtime_call_signatures(tmp_path: Path) -> None:
    from scripts.eval_v21_zero_train_ablation import DEFAULT_VARIANTS
    from scry.sdk.quantization import (
        compute_module_storage_bytes,
        quantize_scry_model_int4,
        save_quantized_scry_checkpoint,
    )
    from scry.train.schedule import assert_constant_k, per_step_permutation_rng

    assert "M9" in DEFAULT_VARIANTS

    # Verify exact train_scry_v21 helper call signatures.
    dummy_items = [{"item_id": "ex1", "candidates": [f"c{i}" for i in range(20)]}]
    assert_constant_k(dummy_items, expected_k=20)
    rng = per_step_permutation_rng(42, 0, 7)
    assert isinstance(rng.random(), float)

    # Verify exact export_v21_quant_w4w8 quantization + save + storage_bytes sequence on tiny CPU model.
    torch.manual_seed(13)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    cal_items = [{"question": "q?", "candidates": [f"doc {i}" for i in range(4)]}]
    qmeta = quantize_scry_model_int4(
        model,
        quant_preset="gptq_w4w8",
        group_size=16,
        embed_group_size=16,
        cal_items=cal_items,
        gptq_max_cal_items=len(cal_items),
    )
    out_dir = save_quantized_scry_checkpoint(
        model,
        save_dir=tmp_path / "tiny_quant_export",
        quant_meta=qmeta,
        extra_manifest={"source_ckpt_dir": "tiny"},
    )
    assert (out_dir / "quantized_backbone.safetensors").is_file()
    storage_stats = compute_module_storage_bytes(model)
    assert isinstance(storage_stats, dict) and storage_stats["total_bytes"] > 0


