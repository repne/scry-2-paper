from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scry.config import resolve_split_manifest_path
from scry.data.code_locks import get_swe_sealed_ids
from scry.data.locks import get_reserve_half2_ids
from scry.data.v2_locks import (
    EXPECTED_2WIKI_VARCARD_DEV_COUNT,
    EXPECTED_MUSIQUE_DEV_EVAL_COUNT,
    EXPECTED_MUSIQUE_DEV_TUNE_COUNT,
    EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
    V2HoldoutLockError,
    _verify_v2_manifest_dict,
    assert_pool_v2_locks,
    assert_v2_locks,
    get_2wiki_varcard_dev_ids,
    get_musique_dev_eval_ids,
    get_musique_dev_tune_ids,
    get_sealed_v2_2wiki_varcard_ids,
)
from scry.data.v2_unseal import (
    DEFAULT_BUNDLED_UNSEAL_RECEIPT,
    DEFAULT_PRE_UNSEAL_MANIFEST,
    EXPECTED_BUNDLED_RECEIPT_SHA256,
    EXPECTED_FROZEN_MANIFEST_SHA256,
    REPO_ROOT,
    V2UnsealError,
    _validate_provided_unseal_receipt,
    build_pre_unseal_manifest,
    resolve_packaged_calibration_path,
    resolve_packaged_checkpoint_dir,
    resolve_receipt_file_path,
    sha256_file,
    verify_v2_unseal_lock,
)


def test_triple_holdout_locks_fail_closed_and_disjoint(monkeypatch: pytest.MonkeyPatch) -> None:
    tune_ids = get_musique_dev_tune_ids()
    eval_ids = get_musique_dev_eval_ids()
    vc_dev_ids = get_2wiki_varcard_dev_ids()
    vc_sealed = get_sealed_v2_2wiki_varcard_ids()
    res_sealed = get_reserve_half2_ids()
    swe_sealed = get_swe_sealed_ids()

    assert len(tune_ids) == EXPECTED_MUSIQUE_DEV_TUNE_COUNT == 1208
    assert len(eval_ids) == EXPECTED_MUSIQUE_DEV_EVAL_COUNT == 1209
    assert len(vc_dev_ids) == EXPECTED_2WIKI_VARCARD_DEV_COUNT == 1000
    assert len(vc_sealed) == EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT == 3000

    assert_v2_locks(tune_ids[:10] + eval_ids[:10] + vc_dev_ids[:10])

    with pytest.raises(V2HoldoutLockError):
        assert_v2_locks([next(iter(vc_sealed))])
    with pytest.raises(V2HoldoutLockError):
        assert_v2_locks([next(iter(res_sealed))])
    with pytest.raises(V2HoldoutLockError):
        assert_v2_locks([next(iter(swe_sealed))])

    with pytest.raises(V2HoldoutLockError):
        assert_pool_v2_locks([{"item_id": "clean_0", "meta": {"instance_id": next(iter(swe_sealed))}}])

    monkeypatch.setenv("SCRY_BYPASS_LOCKS", "1")
    monkeypatch.setenv("SCRY_UNSEAL", "1")
    with pytest.raises(V2HoldoutLockError):
        assert_v2_locks([next(iter(vc_sealed))])


def test_v2_manifest_tamper_detection() -> None:
    raw = json.loads(resolve_split_manifest_path("v2_split_manifest.json").read_text(encoding="utf-8"))
    _verify_v2_manifest_dict(raw)

    tampered = copy.deepcopy(raw)
    tampered["musique_dev_tune_ids"][0] = "tampered_id"
    with pytest.raises(V2HoldoutLockError):
        _verify_v2_manifest_dict(tampered)


def test_pre_unseal_manifest_verification_and_tamper_rejection(tmp_path: Path) -> None:
    manifest_p = DEFAULT_PRE_UNSEAL_MANIFEST
    receipt = verify_v2_unseal_lock(
        manifest_path=manifest_p,
        check_git_clean=False,
        write_receipt=False,
        verify_checkpoints_on_disk=False,
    )
    assert receipt["manifest_sha256"] == EXPECTED_FROZEN_MANIFEST_SHA256
    assert receipt["runner_code_verified_on_disk"] is False
    assert receipt["sealed_runner_code_sha256"] is None
    assert receipt["packaged_runner_code_sha256"]["src/scry/data/v2_unseal.py"] == sha256_file(
        REPO_ROOT / "src/scry/data/v2_unseal.py"
    )
    assert receipt["packaged_runner_code_sha256"]["scripts/run_sealed_unseal.py"] == sha256_file(
        REPO_ROOT / "scripts/run_sealed_unseal.py"
    )
    assert sha256_file(DEFAULT_BUNDLED_UNSEAL_RECEIPT) == EXPECTED_BUNDLED_RECEIPT_SHA256
    bundled_rec = json.loads(DEFAULT_BUNDLED_UNSEAL_RECEIPT.read_text(encoding="utf-8"))
    assert bundled_rec["manifest_sha256"] == EXPECTED_FROZEN_MANIFEST_SHA256
    assert receipt["n_multi_seed_checkpoints_verified"] == 15
    assert receipt["n_control_checkpoints_verified"] == 2
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest_data["confirmatory_hypotheses"]["hypotheses"]) == 10

    for grp, entries in manifest_data["checkpoints"].items():
        for ent in entries:
            ckpt_p = resolve_packaged_checkpoint_dir(REPO_ROOT, ent["checkpoint_dir"])
            assert "checkpoints/" in ckpt_p.as_posix(), f"Unmapped checkpoint_dir for {grp}: {ckpt_p}"
            for pk in ("tune_calibration_json_path", "closure_tune_cal_d20_path", "closure_tune_cal_d50_path"):
                if ent.get(pk):
                    cal_p = resolve_packaged_calibration_path(REPO_ROOT, ent[pk])
                    assert cal_p.is_file(), f"Missing packaged calibration file: {cal_p}"

    bad_cand = json.loads(manifest_p.read_text(encoding="utf-8"))
    bad_cand["locked_open_corpus_config"]["candidates"] = ["bm25", "bge_m3"]
    p_cand = tmp_path / "bad_cand.json"
    p_cand.write_text(json.dumps(bad_cand), encoding="utf-8")
    with pytest.raises(V2UnsealError, match="candidates"):
        verify_v2_unseal_lock(
            manifest_path=p_cand,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=False,
        )

    bad_cal = json.loads(manifest_p.read_text(encoding="utf-8"))
    bad_cal["checkpoints"]["scry_v2_4b_3seed"][0]["closure_tune_cal_d20_sha256"] = "0" * 64
    p_cal = tmp_path / "bad_cal.json"
    p_cal.write_text(json.dumps(bad_cal), encoding="utf-8")
    with pytest.raises(V2UnsealError, match="Calibration SHA-256 mismatch"):
        verify_v2_unseal_lock(
            manifest_path=p_cal,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=False,
        )

    bad_runner = json.loads(manifest_p.read_text(encoding="utf-8"))
    bad_runner["sealed_runner_code_sha256"]["scripts/v2_unseal_eval.py"] = "invalid_digest"
    p_runner = tmp_path / "bad_runner.json"
    p_runner.write_text(json.dumps(bad_runner), encoding="utf-8")
    with pytest.raises(V2UnsealError, match="Invalid or missing 64-char SHA-256 digest"):
        verify_v2_unseal_lock(
            manifest_path=p_runner,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=False,
        )

    with pytest.raises(V2UnsealError):
        verify_v2_unseal_lock(
            manifest_path=manifest_p,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
            verify_runner_code_on_disk=True,
        )

    with pytest.raises(V2UnsealError, match="Checkpoint dir missing"):
        verify_v2_unseal_lock(
            manifest_path=manifest_p,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=True,
            verify_runner_code_on_disk=False,
        )


def test_build_fresh_pre_unseal_manifest_and_verify_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_root = tmp_path / "checkpoints"
    cal_root = tmp_path / "results" / "v2_closure"
    ckpt_specs = [
        ("scry_v2_0_8b_seed_{s}", "scry_v2_08b_seed{s}", True),
        ("scry_v2_4b_seed_{s}", "scry_v2_4b_seed{s}", True),
        ("scry_v1_4b_seed_{s}", "scry_v1_4b_seed{s}", False),
        ("scry_v1_rebal_0_8b_seed_{s}", "scry_v1_rebal_08b_seed{s}", False),
        ("scry_v1_pub_0_8b_seed_{s}", "scry_v1_pub_08b_seed{s}", False),
    ]
    for ckpt_tpl, cal_tpl, has_set in ckpt_specs:
        for s in (42, 43, 44):
            cdir = ckpt_root / ckpt_tpl.format(s=s) / "final"
            (cdir / "backbone").mkdir(parents=True, exist_ok=True)
            (cdir / "backbone" / "model.safetensors").write_bytes(f"bb-{ckpt_tpl}-{s}".encode())
            (cdir / "scry_heads.pt").write_bytes(f"heads-{ckpt_tpl}-{s}".encode())
            if has_set:
                (cdir / "scry_set_head.pt").write_bytes(f"set-{ckpt_tpl}-{s}".encode())
            adir = cal_root / cal_tpl.format(s=s)
            adir.mkdir(parents=True, exist_ok=True)
            (adir / "closure_tune_cal_d20.json").write_text(json.dumps({"seed": s}), encoding="utf-8")

    (cal_root / "ensemble_08b_seed42").mkdir(parents=True, exist_ok=True)
    (cal_root / "ensemble_08b_seed42" / "closure_tune_cal_d20.json").write_text(
        json.dumps({"tau_f1_ext_clamped_2_4": 0.5}), encoding="utf-8"
    )
    fp32_cdir = ckpt_root / "ablation_fp32_master_v2_0_8b_seed_42" / "final"
    (fp32_cdir / "backbone").mkdir(parents=True, exist_ok=True)
    (fp32_cdir / "backbone" / "model.safetensors").write_bytes(b"bb-fp32")
    (fp32_cdir / "scry_heads.pt").write_bytes(b"heads-fp32")
    (fp32_cdir / "scry_set_head.pt").write_bytes(b"set-fp32")

    for ext_arm in ("qrranker_4b", "jina_v3_5"):
        (cal_root / ext_arm).mkdir(parents=True, exist_ok=True)
        (cal_root / ext_arm / "closure_tune_cal_d20.json").write_text(
            json.dumps({"tau_f1_ext_clamped_2_4": 0.42, "arm": ext_arm}), encoding="utf-8"
        )

    # Mirror packaged runner files into tmp_path repo root so verify_v2_unseal_lock checks them on disk.
    for rel_pkg in ("src/scry/data/v2_unseal.py", "scripts/run_sealed_unseal.py"):
        dst = tmp_path / rel_pkg
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((REPO_ROOT / rel_pkg).read_bytes())

    out_manifest = tmp_path / "results" / "v2_closure" / "PRE_UNSEAL_MANIFEST.json"
    built = build_pre_unseal_manifest(
        out_path=out_manifest,
        ckpt_dir=ckpt_root,
        cal_dir=cal_root,
        repo_root=tmp_path,
        template_manifest_path=DEFAULT_PRE_UNSEAL_MANIFEST,
    )
    assert "packaged_runner_code_sha256" in built
    assert "qrranker_4b" in built["external_calibrations"]
    assert "jina_v3_5" in built["external_calibrations"]
    receipt_p = tmp_path / "results" / "v2_unseal" / "v2_unseal_receipt.json"
    rec = verify_v2_unseal_lock(
        manifest_path=out_manifest,
        repo_root=tmp_path,
        check_git_clean=False,
        write_receipt=True,
        receipt_path=receipt_p,
        verify_checkpoints_on_disk=True,
    )
    assert rec["runner_code_verified_on_disk"] is True
    assert rec["n_multi_seed_checkpoints_verified"] == 15
    assert rec["n_control_checkpoints_verified"] == 2
    assert rec["manifest_path"] == "results/v2_closure/PRE_UNSEAL_MANIFEST.json"
    assert rec["receipt_file_path"] == "results/v2_unseal/v2_unseal_receipt.json"
    assert receipt_p.is_file()

    # Verify repo-relative receipt resolution succeeds even when CWD is outside repo_root.
    elsewhere = tmp_path / "other_cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert resolve_receipt_file_path(rec["receipt_file_path"], repo_root=tmp_path) == receipt_p.resolve()
    validated = _validate_provided_unseal_receipt(rec, root=tmp_path)
    assert Path(validated["receipt_file_path"]) == receipt_p.resolve()

    # Tampering with a locked external reranker calibration must fail closed.
    (cal_root / "jina_v3_5" / "closure_tune_cal_d20.json").write_text(
        json.dumps({"tau_f1_ext_clamped_2_4": 0.99}), encoding="utf-8"
    )
    with pytest.raises(V2UnsealError, match="External calibration SHA-256 mismatch"):
        verify_v2_unseal_lock(
            manifest_path=out_manifest,
            repo_root=tmp_path,
            check_git_clean=False,
            write_receipt=False,
            verify_checkpoints_on_disk=False,
        )
    # Restore valid external calibration before CLI check.
    (cal_root / "jina_v3_5" / "closure_tune_cal_d20.json").write_text(
        json.dumps({"tau_f1_ext_clamped_2_4": 0.42, "arm": "jina_v3_5"}), encoding="utf-8"
    )

    # Also verify the CLI `--create-manifest` entrypoint runs end-to-end cleanly against external
    # paths outside REPO_ROOT and that the resulting manifest + external receipt verify cleanly.
    cli_manifest = tmp_path / "cli_manifest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_sealed_unseal.py"),
            "--create-manifest",
            "--ckpt-dir",
            str(ckpt_root),
            "--closure-dir",
            str(cal_root),
            "--out-manifest",
            str(cli_manifest),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PRE-UNSEAL MANIFEST CREATED]" in proc.stdout
    assert cli_manifest.is_file()

    ext_receipt_p = tmp_path / "ext_out" / "v2_unseal_receipt.json"
    ext_rec = verify_v2_unseal_lock(
        manifest_path=cli_manifest,
        repo_root=REPO_ROOT,
        check_git_clean=False,
        write_receipt=True,
        receipt_path=ext_receipt_p,
        verify_checkpoints_on_disk=True,
    )
    assert ext_receipt_p.is_file()
    assert resolve_receipt_file_path(ext_rec["receipt_file_path"], repo_root=REPO_ROOT) == ext_receipt_p.resolve()
    ext_validated = _validate_provided_unseal_receipt(ext_rec, root=REPO_ROOT)
    assert Path(ext_validated["receipt_file_path"]) == ext_receipt_p.resolve()

    # Verify offline verification of a packaged bundle (`artifacts_repro/pre_unseal/`) stays isolated
    # from newly retrained checkpoints under `checkpoints/` and calibrations under `results/v2_closure/`.
    pkg_art = tmp_path / "artifacts_repro"
    pkg_pre = pkg_art / "pre_unseal"
    pkg_cal = pkg_art / "calibration"
    pkg_pre.mkdir(parents=True, exist_ok=True)
    for arm_d in cal_root.iterdir():
        if arm_d.is_dir():
            dst_arm = pkg_cal / arm_d.name
            dst_arm.mkdir(parents=True, exist_ok=True)
            for jf in arm_d.glob("*.json"):
                dst_arm.joinpath(jf.name).write_bytes(jf.read_bytes())
    pkg_manifest = pkg_pre / "PRE_UNSEAL_MANIFEST.json"
    pkg_manifest.write_bytes(out_manifest.read_bytes())

    # Mutate local retrain directories (`checkpoints/` and `results/v2_closure/`): offline verification
    # of `pkg_manifest` with `verify_checkpoints_on_disk=False` must still pass using `pkg_cal`.
    (ckpt_root / "scry_v2_4b_seed_42" / "final" / "scry_heads.pt").write_bytes(b"retrained-heads")
    (cal_root / "scry_v2_4b_seed42" / "closure_tune_cal_d20.json").write_text(
        json.dumps({"seed": 999}), encoding="utf-8"
    )
    (cal_root / "jina_v3_5" / "closure_tune_cal_d20.json").write_text(
        json.dumps({"tau_f1_ext_clamped_2_4": 0.99}), encoding="utf-8"
    )
    pkg_rec = verify_v2_unseal_lock(
        manifest_path=pkg_manifest,
        repo_root=tmp_path,
        check_git_clean=False,
        write_receipt=False,
        verify_checkpoints_on_disk=False,
    )
    assert pkg_rec["n_multi_seed_checkpoints_verified"] == 15
    assert pkg_rec["n_control_checkpoints_verified"] == 2

    # Verify SCRY_ARTIFACTS_DIR is respected by resolve_packaged_calibration_path even without results/.
    monkeypatch.setenv("SCRY_ARTIFACTS_DIR", str(pkg_art))
    resolved_custom_cal = resolve_packaged_calibration_path(
        REPO_ROOT,
        "results/v2_closure/scry_v2_4b_seed42/closure_tune_cal_d20.json",
        prefer_packaged=True,
    )
    assert resolved_custom_cal == pkg_cal / "scry_v2_4b_seed42" / "closure_tune_cal_d20.json"


def test_run_sealed_unseal_receipt_coupling_and_immutability_guard(tmp_path: Path) -> None:
    """Verify --receipt-path tracks --live-out-dir and dry-run/rehearsal guards allow existing untouched receipts."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_sealed_unseal", REPO_ROOT / "scripts" / "run_sealed_unseal.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rec_p = tmp_path / "custom_unseal" / "v2_unseal_receipt.json"
    # Case 1: absent before -> stays absent (passes); newly created (raises).
    st_absent = mod._snapshot_receipt_state(rec_p)
    mod._assert_receipt_unchanged(rec_p, st_absent, "--dry-run-dev")
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text('{"stage": "v2_sealed_2wiki_varcard"}', encoding="utf-8")
    with pytest.raises(V2UnsealError, match="Unexpected live receipt created"):
        mod._assert_receipt_unchanged(rec_p, st_absent, "--dry-run-dev")

    # Case 2: already exists before -> untouched passes; mutated raises.
    st_present = mod._snapshot_receipt_state(rec_p)
    mod._assert_receipt_unchanged(rec_p, st_present, "--rehearse-dev")
    rec_p.write_text('{"stage": "mutated"}', encoding="utf-8")
    with pytest.raises(V2UnsealError, match="Existing live receipt was modified"):
        mod._assert_receipt_unchanged(rec_p, st_present, "--rehearse-dev")


def test_scry_ckpt_dir_dynamic_manifest_and_custom_live_out_dir_git_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SCRY_CKPT_DIR, dynamic SCRY_ARTIFACTS_DIR manifest lookup, and custom live-unseal git prefixes."""
    from scry.data.v2_unseal import (
        _is_allowed_live_unseal_porcelain_line,
        get_default_pre_unseal_manifest,
    )

    ext_ckpts = tmp_path / "ext_checkpoints"
    c4 = ext_ckpts / "scry_v2_4b_seed_42" / "final"
    c4.mkdir(parents=True)
    monkeypatch.setenv("SCRY_CKPT_DIR", str(ext_ckpts))
    assert resolve_packaged_checkpoint_dir(REPO_ROOT, "results/v2_closure/scry_v2_4b_seed42/final") == c4.resolve()
    assert resolve_packaged_checkpoint_dir(REPO_ROOT, "checkpoints/scry_v2_4b_seed_42/final") == c4.resolve()
    # SCRY_CKPT_DIR must also apply when repo_root != REPO_ROOT.
    assert resolve_packaged_checkpoint_dir(tmp_path, "results/v2_closure/scry_v2_4b_seed42/final") == c4.resolve()

    # Explicit ckpt_dir override takes precedence over SCRY_CKPT_DIR and repo checkpoints/.
    override_ckpts = tmp_path / "override_ckpts"
    c4_ovr = override_ckpts / "scry_v2_4b_seed_42" / "final"
    c4_ovr.mkdir(parents=True)
    assert (
        resolve_packaged_checkpoint_dir(
            REPO_ROOT, "results/v2_closure/scry_v2_4b_seed42/final", ckpt_dir=override_ckpts
        )
        == c4_ovr.resolve()
    )

    custom_art = tmp_path / "custom_art"
    (custom_art / "pre_unseal").mkdir(parents=True)
    monkeypatch.setenv("SCRY_ARTIFACTS_DIR", str(custom_art))
    assert get_default_pre_unseal_manifest() == (custom_art / "pre_unseal" / "PRE_UNSEAL_MANIFEST.json").resolve()

    prefixes = ("results/v2_unseal", "results/v2_unseal_repro")
    assert _is_allowed_live_unseal_porcelain_line("?? results/v2_unseal/v2_unseal_receipt.json", prefixes)
    assert _is_allowed_live_unseal_porcelain_line("?? results/v2_unseal_repro/arm/out.json", prefixes)
    assert not _is_allowed_live_unseal_porcelain_line(" M src/scry/data/v2_unseal.py", prefixes)
    assert not _is_allowed_live_unseal_porcelain_line("?? results/v2_unseal_other/out.json", prefixes)


def _worker_fatal_die(res_q) -> None:
    import os

    os._exit(137)


def _worker_init_error(res_q) -> None:
    res_q.put(("__worker_init__", "cuda:0", "error", 0.0, "simulated init failure"))


def _worker_sleep_and_push(res_q) -> None:
    import time

    for i in range(4):
        time.sleep(0.05)
        res_q.put((f"arm_{i}", "cuda:1", "ok", 0.05, ""))


def test_parallel_live_unseal_supervisor_handles_fatal_worker_crash_and_init_abort() -> None:
    """Verify _supervise_live_unseal_workers never deadlocks on fatal worker crash (SIGKILL/OOM) or init failure."""
    import importlib.util
    import multiprocessing as mp

    spec = importlib.util.spec_from_file_location(
        "run_sealed_unseal", REPO_ROOT / "scripts" / "run_sealed_unseal.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ctx = mp.get_context("spawn")

    # 1. Fatal worker exit without posting to res_q must terminate promptly and report exit code 137.
    q1 = ctx.Queue()
    p_dead = ctx.Process(target=_worker_fatal_die, args=(q1,))
    p_dead.start()
    errs1 = mod._supervise_live_unseal_workers([p_dead], q1, n_expected_jobs=3, poll_timeout_s=0.05)
    assert any("137" in e for e in errs1), f"Expected exit code 137 in errors, got {errs1}"

    # 2. __worker_init__ failure while sibling is pushing results must abort cleanly without pipe deadlock.
    q2 = ctx.Queue()
    p_fail = ctx.Process(target=_worker_init_error, args=(q2,))
    p_sib = ctx.Process(target=_worker_sleep_and_push, args=(q2,))
    p_fail.start()
    p_sib.start()
    errs2 = mod._supervise_live_unseal_workers([p_fail, p_sib], q2, n_expected_jobs=4, poll_timeout_s=0.05)
    assert any("Worker init failed" in e for e in errs2), f"Expected init error, got {errs2}"
    assert not p_fail.is_alive() and not p_sib.is_alive()
