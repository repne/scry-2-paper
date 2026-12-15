from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scry.config import resolve_model_id, sha256_file, to_portable_path
from scry.data.v2_unseal import EXPECTED_BUNDLED_RECEIPT_SHA256
from scry.data.v21_unseal import EXPECTED_V21_BUNDLED_RECEIPT_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_cli_scripts_respond_to_help() -> None:
    scripts_dir = REPO_ROOT / "scripts"
    scripts = sorted(p for p in scripts_dir.glob("*.py") if p.name != "__init__.py")
    assert len(scripts) >= 7
    for sp in scripts:
        r = subprocess.run(
            [sys.executable, str(sp), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode == 0, f"{sp.name} --help failed:\n{r.stderr}"
        assert "usage:" in r.stdout.lower()

    r_rep = subprocess.run(
        [sys.executable, str(REPO_ROOT / "reproduce.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_rep.returncode == 0


def test_no_hardcoded_local_paths() -> None:
    skip_dirs = {
        ".venv",
        ".git",
        ".cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "release",
        "results",
        "checkpoints",
        "data_cache",
        "artifacts_repro",
    }
    text_exts = {".py", ".md", ".tex", ".bib", ".json", ".toml", ".yml", ".yaml", ".cff", ".txt", ".sh"}
    immutable_receipts = {
        "artifacts/pre_unseal/v2_unseal_receipt.json": EXPECTED_BUNDLED_RECEIPT_SHA256,
        "artifacts/pre_unseal/v21_unseal_receipt.json": EXPECTED_V21_BUNDLED_RECEIPT_SHA256,
    }

    scan_files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in skip_dirs for part in p.relative_to(REPO_ROOT).parts):
            continue
        if p.suffix.lower() in text_exts or p.name in {"Makefile", "LICENSE"}:
            scan_files.append(p)

    local_pat = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
    exempt_checked: set[str] = set()
    for p in scan_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel in immutable_receipts:
            assert sha256_file(p) == immutable_receipts[rel]
            exempt_checked.add(rel)
            continue
        txt = p.read_text(encoding="utf-8")
        m = local_pat.search(txt)
        assert m is None, f"Hardcoded local path {m.group(0)!r} found in {rel}"
    assert exempt_checked == set(immutable_receipts.keys())


def test_columnar_artifact_pack_unpack_roundtrip() -> None:
    from scry.artifacts import pack_columnar_items, unpack_columnar_items

    shared = {"ids": ["q1", "q2", "q3"]}
    rows = [
        {"item_id": "q1", "const_flag": True, "score": 0.9},
        {"item_id": "q2", "const_flag": True, "score": 0.4},
        {"item_id": "q3", "const_flag": True, "score": 0.7},
    ]
    packed = pack_columnar_items(rows, shared_item_ids=shared, id_ref_key="ids")
    assert packed["cols"]["item_id"] == {"_ref": "ids"}
    assert packed["cols"]["const_flag"] == {"_const": True}
    assert unpack_columnar_items(packed, shared) == rows


def test_e2e_bs1_latency_bench_executes_with_paired_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute run_e2e_bs1_latency_bench end-to-end on synthetic d=50 and d=100 panels."""
    spec = importlib.util.spec_from_file_location(
        "eval_qwen35b_routing", REPO_ROOT / "scripts" / "eval_qwen35b_routing.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _make_panel(target_k: int, n_items: int) -> list[dict]:
        out = []
        for idx in range(n_items):
            out.append(
                {
                    "item_id": f"syn_lat_d{target_k}_{idx}",
                    "n_hops": 2 if idx % 2 == 0 else 3,
                    "question": f"Synthetic question {idx}?",
                    "answer": "Paris",
                    "aliases": ["Paris"],
                    "gold_indices": [0, 1],
                    "candidates": [{"formatted": f"Doc {j}: text {j}"} for j in range(target_k)],
                }
            )
        return out

    closure_dir = tmp_path / "closure"
    v2_4b_dir = closure_dir / "scry_v2_4b_seed42"
    v2_4b_dir.mkdir(parents=True, exist_ok=True)
    panels = {50: _make_panel(50, 4), 100: _make_panel(100, 4)}
    solo_arms = {}
    for depth, p_items in panels.items():
        solo_arms[f"bs1_d{depth}_flex_leaf"] = {
            "pool_depth": depth,
            "runtime": "flex_leaf",
            "per_item": [
                {
                    "item_id": it["item_id"],
                    "n_hops": it["n_hops"],
                    "router_ms": float(200.0 + depth + i * 10.0),
                    "selected_indices": [0, 1, 2],
                }
                for i, it in enumerate(p_items)
            ],
        }
    (v2_4b_dir / "latency_closure_solo.json").write_text(
        json.dumps({"arm": "scry_v2_4b", "arms": solo_arms}), encoding="utf-8"
    )

    seen_load_kwargs: list[dict] = []

    def _fake_load(*args, **kwargs):
        seen_load_kwargs.append(dict(kwargs))
        return object(), object()

    monkeypatch.setattr(mod, "load_frozen_answerer", _fake_load)
    monkeypatch.setattr(mod, "load_musique_dev_long_pools", lambda target_k, split="tune", seed=42: _make_panel(target_k, 2))
    monkeypatch.setattr(mod, "load_musique_dev_eval_latency_panel", lambda target_k, n_2hop=100, n_34hop=100, seed=42: panels[int(target_k)])
    monkeypatch.setattr(
        mod,
        "evaluate_answerer_on_selections",
        lambda **kw: [
            {
                "pred_ans": "Paris",
                "em_hit": 1,
                "f1": 1.0,
                "prompt_toks": 120 * max(1, len(kw["selected_passages_list"][0])),
                "gen_toks": 2,
                "answerer_ms": 1.0,
            }
        ],
    )

    # Device placement must honor explicit cpu / cuda:N instead of forcing device_map="auto".
    dev_cpu, dm_cpu, _, multi_cpu = mod._resolve_answerer_placement("cpu")
    assert dev_cpu.type == "cpu" and dm_cpu is None and multi_cpu is False
    dev_c1, dm_c1, _, multi_c1 = mod._resolve_answerer_placement("cuda:1")
    assert str(dev_c1) == "cuda:1" and dm_c1 == {"": "cuda:1"} and multi_c1 is False

    out_path = tmp_path / "qwen4_35b_e2e_latency_d50_d100.json"
    # Missing required routers must fail fast BEFORE loading the 35B reader.
    with pytest.raises(FileNotFoundError, match="Missing paired solo router latency files"):
        mod.run_e2e_bs1_latency_bench(
            closure_dir=closure_dir,
            out_path=out_path,
            device="cpu",
            depths=(50, 100),
            warmup=1,
            require_600w=False,
            require_all_routers=True,
        )
    assert len(seen_load_kwargs) == 0

    # Zero routers must fail even when require_all_routers=False.
    with pytest.raises(FileNotFoundError, match="No paired solo router latency files found"):
        mod.run_e2e_bs1_latency_bench(
            closure_dir=tmp_path / "empty_closure",
            out_path=out_path,
            device="cpu",
            depths=(50, 100),
            warmup=1,
            require_600w=False,
            require_all_routers=False,
        )

    res = mod.run_e2e_bs1_latency_bench(
        closure_dir=closure_dir,
        out_path=out_path,
        device="cpu",
        depths=(50, 100),
        warmup=1,
        require_600w=False,
        require_all_routers=False,
    )
    assert len(seen_load_kwargs) == 1 and seen_load_kwargs[0]["device_map"] is None
    assert out_path.is_file()
    for depth in (50, 100):
        arms = res["depths"][f"d{depth}"]["arms"]
        assert f"stuff_top{depth}" in arms
        assert "scry_v2_4b" in arms
        arm_4b = arms["scry_v2_4b"]
        for req_k in ("router_ms", "answerer_ms", "e2e_ms", "e2e_ms_2hop", "e2e_ms_3_4hop", "mean_prompt_toks", "speedup_vs_stuff_med_x", "speedup_vs_stuff_mean_x"):
            assert req_k in arm_4b, f"Missing {req_k} at d={depth}"
        for row in arm_4b["per_item"]:
            assert abs(row["e2e_ms"] - round(row["router_ms"] + row["answerer_ms"], 3)) < 1e-6


def test_pack_results_bundle_roundtrip(tmp_path: Path) -> None:
    """Verify scripts/pack_results_bundle.py packs all bundles (including Llama suites & supporting artifacts)."""
    spec = importlib.util.spec_from_file_location(
        "pack_results_bundle", REPO_ROOT / "scripts" / "pack_results_bundle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    closure = tmp_path / "results" / "v2_closure"
    arm_dir = closure / "scry_v2_4b_seed42"
    arm_dir.mkdir(parents=True, exist_ok=True)
    items = [
        {"item_id": "q1", "n_hops": 3, "chain_head1b_k_gold": 1, "exact_head1b_f1": 1},
        {"item_id": "q2", "n_hops": 3, "chain_head1b_k_gold": 0, "exact_head1b_f1": 0},
    ]
    (arm_dir / "musique_dev_eval_d20.json").write_text(
        json.dumps({"arm": "scry_v2_4b", "dataset": "musique_dev_eval_d20", "summary": {"all": {}}, "items": items}),
        encoding="utf-8",
    )
    (arm_dir / "closure_tune_cal_d20.json").write_text(json.dumps({"tau_sel": 0.25}), encoding="utf-8")

    # Match exact eval_qwen35b_routing.py and eval_llama_transfer.py schemas (`llama31_8b_transfer_em.json` -> `suites`).
    q35_items = [
        {"item_id": "q1", "n_hops": 3, "pred_ans": "Paris", "em_hit": 1, "prompt_toks": 500, "selected_k": 3},
        {"item_id": "q2", "n_hops": 3, "pred_ans": "Lyon", "em_hit": 0, "prompt_toks": 520, "selected_k": 3},
    ]
    (closure / "qwen4_35b_eval_d50_em.json").write_text(
        json.dumps({"arms": {"stuff_top50": {"summary": {"all": {}}, "items": q35_items}}}),
        encoding="utf-8",
    )
    ll_items = [
        {"item_id": "q1", "n_hops": 3, "pred_ans": "Paris", "em_hit": 1, "prompt_toks": 480, "selected_k": 3},
        {"item_id": "q2", "n_hops": 3, "pred_ans": "Nice", "em_hit": 0, "prompt_toks": 490, "selected_k": 3},
    ]
    (closure / "llama31_8b_transfer_em.json").write_text(
        json.dumps(
            {
                "benchmark": "v2_closure_llama31_8b_transfer_em",
                "suites": {
                    "musique_dev_eval_d50": {
                        "stuff_top50": {"summary": {"all": {}}, "items": ll_items},
                        "scry_v2_4b_seed42_f2": {"summary": {"all": {}}, "items": ll_items},
                    },
                    "2wiki_varcard_dev_closed_d20": {
                        "oracle_gold": {"summary": {"all": {}}, "items": ll_items},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    art_out = tmp_path / "artifacts_out"
    rc = mod.main(
        [
            "--closure-dir",
            str(closure),
            "--unseal-dir",
            str(tmp_path / "results" / "v2_unseal"),
            "--artifacts-dir",
            str(art_out),
            "--copy-calibration",
            "--update-sha256",
        ]
    )
    assert rc == 0
    assert (art_out / "v2_results" / "closed_pool_d20.json.gz").is_file()
    assert (art_out / "v2_results" / "reader_transfer.json.gz").is_file()
    assert (art_out / "v2_results" / "gold_answers.json.gz").is_file()
    assert (art_out / "splits" / "v2_split_manifest.json").is_file()
    assert (art_out / "pre_unseal" / "PRE_UNSEAL_MANIFEST.json").is_file()
    assert (art_out / "pre_unseal" / "v2_unseal_receipt.json").is_file()
    assert (art_out / "calibration" / "scry_v2_4b_seed42" / "closure_tune_cal_d20.json").is_file()
    assert (art_out / "SHA256SUMS.json").is_file()

    import gzip
    from scry.artifacts import V2Bundle

    bnd = V2Bundle(json.load(gzip.open(art_out / "v2_results" / "closed_pool_d20.json.gz", "rt", encoding="utf-8")))
    assert bnd.get_items("scry_v2_4b_seed42/musique_dev_eval_d20") == items

    rt = V2Bundle(json.load(gzip.open(art_out / "v2_results" / "reader_transfer.json.gz", "rt", encoding="utf-8")))
    assert rt.get_items("qwen4_35b_a3b/musique_dev_eval_d50/stuff_top50") == q35_items
    assert rt.get_items("llama31_8b/musique_dev_eval_d50/stuff_top50") == ll_items
    assert rt.get_items("llama31_8b/musique_dev_eval_d50/scry_v2_4b_seed42_f2") == ll_items
    assert rt.get_items("llama31_8b/2wiki_varcard_dev_closed_d20/oracle_gold") == ll_items

    # Default --artifacts-dir must target artifacts_repro (never overwrite tracked artifacts/).
    assert mod.build_parser().parse_args([]).artifacts_dir == Path("artifacts_repro")

    # Verify a fresh manifest without a matching receipt is NOT paired with the mismatched legacy receipt,
    # AND removes any stale v2_unseal_receipt.json already present in an existing --artifacts-dir.
    (closure / "PRE_UNSEAL_MANIFEST.json").write_text(json.dumps({"status": "FRESH_TEST"}), encoding="utf-8")
    assert (art_out / "pre_unseal" / "v2_unseal_receipt.json").is_file()
    rc2 = mod.main(
        [
            "--closure-dir",
            str(closure),
            "--unseal-dir",
            str(tmp_path / "results" / "v2_unseal"),
            "--artifacts-dir",
            str(art_out),
        ]
    )
    assert rc2 == 0
    assert (art_out / "pre_unseal" / "PRE_UNSEAL_MANIFEST.json").is_file()
    assert not (art_out / "pre_unseal" / "v2_unseal_receipt.json").exists()

    # Verify to_portable_path removes /home/<user>/ prefixes.
    rel_p = to_portable_path(REPO_ROOT / "results" / "v2_closure" / "test.json", root=REPO_ROOT)
    assert rel_p == "results/v2_closure/test.json"


def test_resolve_model_id_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SCRY_MODEL_<TAG> and SCRY_MODEL_DIR resolve both short tags and Hub IDs."""
    local_q4 = tmp_path / "custom_qwen4"
    local_q4.mkdir()
    monkeypatch.setenv("SCRY_MODEL_QWEN4_35B_A3B", str(local_q4))
    assert resolve_model_id("qwen4_35b_a3b") == str(local_q4.resolve())
    assert resolve_model_id("Qwen/Qwen4-35B-A3B") == str(local_q4.resolve())

    model_root = tmp_path / "models_root"
    qr_dir = model_root / "QRRanker"
    qr_dir.mkdir(parents=True)
    monkeypatch.delenv("SCRY_MODEL_QRRANKER_4B", raising=False)
    monkeypatch.setenv("SCRY_MODEL_DIR", str(model_root))
    assert resolve_model_id("qrranker_4b") == str(qr_dir.resolve())
    assert resolve_model_id("MindscapeRAG/QRRanker") == str(qr_dir.resolve())

    from scry.eval.qrranker import _resolve_qrranker_snapshot_dir

    assert _resolve_qrranker_snapshot_dir("MindscapeRAG/QRRanker") == qr_dir.resolve()


def test_answerer_family_detection_for_opaque_local_paths() -> None:
    """Verify Qwen/Qwen4/35B-MoE detection works via model.config even for opaque local directory paths."""
    from types import SimpleNamespace

    from scry.eval.answerer import _detect_answerer_family, get_chat_parts

    calls: list[dict] = []

    class _FakeTok:
        name_or_path = "/mnt/weights/reader_moe"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
            calls.append(dict(kwargs))
            return "<|user|>X<|assistant|>"

    qwen4_model = SimpleNamespace(
        config=SimpleNamespace(
            architectures=["Qwen4MoeForConditionalGeneration"],
            model_type="qwen4_moe",
            num_experts=128,
        )
    )
    fam4 = _detect_answerer_family("/mnt/weights/reader_moe", model=qwen4_model, tok=_FakeTok())
    assert fam4 == {"is_qwen": True, "is_qwen4": True, "is_large_moe": True}
    u_hdr, a_hdr, extra = get_chat_parts(_FakeTok(), "/mnt/weights/reader_moe", model=qwen4_model)
    assert u_hdr == "<|user|>"
    assert a_hdr == "<|assistant|>Answer:"
    assert extra == {"enable_thinking": False}
    assert calls[-1] == {"enable_thinking": False}

    qwen35_model = SimpleNamespace(
        config=SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            model_type="qwen3_5",
        )
    )
    fam35 = _detect_answerer_family("/mnt/weights/reader_4b", model=qwen35_model, tok=_FakeTok())
    assert fam35 == {"is_qwen": True, "is_qwen4": False, "is_large_moe": False}
    _, a_hdr35, extra35 = get_chat_parts(_FakeTok(), "/mnt/weights/reader_4b", model=qwen35_model)
    assert a_hdr35 == "<|assistant|>"
    assert extra35 == {"enable_thinking": False}


def test_sync_cuda_for_model_targets_only_mapped_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _sync_cuda_for_model syncs only the CUDA device(s) in hf_device_map rather than all visible GPUs."""
    from types import SimpleNamespace

    import torch

    from scry.eval.answerer import _sync_cuda_for_model

    synced: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))

    # Single-GPU hf_device_map pinned to cuda:1 must sync ONLY index 1 (never cuda:0).
    _sync_cuda_for_model(SimpleNamespace(hf_device_map={"": "cuda:1"}), torch.device("cuda:1"))
    assert synced == [1]

    # Multi-GPU sharded hf_device_map syncs exactly the occupied indices.
    synced.clear()
    _sync_cuda_for_model(SimpleNamespace(hf_device_map={"a": 0, "b": "cuda:2", "c": "cpu"}), torch.device("cuda:0"))
    assert synced == [0, 2]

    # CPU-only hf_device_map or CPU inp_dev syncs nothing.
    synced.clear()
    _sync_cuda_for_model(SimpleNamespace(hf_device_map={"": "cpu"}), torch.device("cpu"))
    _sync_cuda_for_model(SimpleNamespace(hf_device_map=None), torch.device("cpu"))
    assert synced == []


def test_build_or_load_2wiki_dev_bm25_top50(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify build_or_load_2wiki_dev_bm25_top50 creates and reloads 2wiki_500_1500_bm25_top50.json cleanly."""
    import scry.data.open_corpus as oc

    syn_pkg = {
        "bank_passages": [
            "Title: Bologna\nBologna is the capital of Modena.",
            "Title: Modena\nModena is located along the Parma coast.",
            "Title: Distractor\nAn unrelated passage about gardening tools.",
        ],
        "meta": [
            {"item_id": "2wiki_syn_500", "question": "Where is Bologna?", "gold_pids": [0, 1]},
            {"item_id": "2wiki_syn_501", "question": "What coast is Modena on?", "gold_pids": [1]},
        ],
    }
    monkeypatch.setattr(oc, "get_2wiki_dev_slice", lambda pkg, start=500, end=1500: list(pkg["meta"]))
    cache_p = tmp_path / "2wiki_500_1500_bm25_top50.json"
    rec1 = oc.build_or_load_2wiki_dev_bm25_top50(pkg=syn_pkg, cache_path=cache_p)
    assert cache_p.is_file()
    assert rec1["item_ids"] == ["2wiki_syn_500", "2wiki_syn_501"]
    assert len(rec1["top50_ids"]) == 2 and rec1["top50_ids"][0][0] == 0
    rec2 = oc.build_or_load_2wiki_dev_bm25_top50(pkg=syn_pkg, cache_path=cache_p)
    assert rec2 == rec1


def test_max_items_guards_reject_canonical_closure_outputs() -> None:
    """Verify eval_llama_transfer.py and probe_4b_layers.py refuse --max-items into results/v2_closure/."""
    for script_name in ("eval_llama_transfer.py", "probe_4b_layers.py"):
        r = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--max-items", "4"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode != 0, f"{script_name} unexpectedly succeeded with --max-items targeting canonical output"
        assert "Refusing to run with --max-items=4" in r.stderr


def test_solo_latency_alias_resolution_and_power_band_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify paper generators accept freshly packed 0.8B latency keys and GPU power-band helpers match spec."""
    from scry.artifacts import V2Bundle
    from scry.config import is_within_power_band, resolve_physical_cuda_index

    def _load_script_mod(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    gt = _load_script_mod("generate_tables", "paper/generate_tables.py")
    gf = _load_script_mod("generate_figures", "paper/generate_figures.py")
    eq = _load_script_mod("export_quant_w4w8", "scripts/export_quant_w4w8.py")

    fresh_sp = V2Bundle(
        {
            "shared_item_ids": {},
            "files": {
                "solo_controller_latencies": {
                    "scry_v1_pub_08b_seed42": {"arms": {"bs1_d20_sdpa": {"summary": {"med_ms": 20.5}}, "bs1_d50_sdpa": {"summary": {"med_ms": 58.0}}}},
                    "scry_v1_rebal_08b_seed42": {"arms": {"bs1_d20_sdpa": {"summary": {"med_ms": 21.1}}, "bs1_d50_sdpa": {"summary": {"med_ms": 59.2}}}},
                }
            },
            "meta": {},
        }
    )
    assert gt._solo_med_ms(fresh_sp, "scry_v1_pub_08b_seed42", "d20") == 20.5
    assert gt._solo_med_ms(fresh_sp, "scry_v1_rebal_08b_seed42", "d20") == 21.1
    assert gt._solo_med_ms(fresh_sp, "scry_v1_08b_seed42", "d50") == 58.0
    assert gf._solo_med(fresh_sp, "scry_v1_pub_08b_seed42", "d20") == 20.5
    assert gf._solo_med(fresh_sp, "scry_v1_pub_08b_seed42", "d50") == 58.0

    # export_quant_w4w8 parser must accept --allow-non-600w cleanly.
    parsed = eq.build_parser().parse_args(
        ["--checkpoint-dir", "c", "--output-dir", "o", "--bench-latency", "--allow-non-600w"]
    )
    assert parsed.allow_non_600w is True

    # Power band (600 +/- 5 W) and physical GPU index mapping.
    assert is_within_power_band(595.0) and is_within_power_band(600.0) and is_within_power_band(605.0)
    assert not is_within_power_band(594.9) and not is_within_power_band(605.1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_physical_cuda_index("cpu") is None
    assert resolve_physical_cuda_index("cuda") == 0
    assert resolve_physical_cuda_index("cuda:1") == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert resolve_physical_cuda_index("cuda:0") == 2
    assert resolve_physical_cuda_index("cuda:1") == 3


def test_probe_4b_layers_idle_check_allows_own_cuda_context_and_blocks_foreign_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify probe_4b_layers idle check distinguishes our own CUDA context from foreign GPU processes."""
    import os

    spec = importlib.util.spec_from_file_location("probe_4b_layers", REPO_ROOT / "scripts" / "probe_4b_layers.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    fake_gpus = [
        {"index": 0, "uuid": "GPU-AAA", "power_limit_w": 600.0, "memory_used_mib": 1900.0, "util_pct": 18.0},
        {"index": 1, "uuid": "GPU-BBB", "power_limit_w": 300.0, "memory_used_mib": 0.0, "util_pct": 0.0},
    ]
    monkeypatch.setattr(mod, "_query_gpu_status", lambda: fake_gpus)

    # 1. Own process CUDA context after Stages 1-2 must NOT trigger a false-positive non-idle failure.
    monkeypatch.setattr(
        mod,
        "_query_gpu_compute_apps",
        lambda: [{"gpu_uuid": "GPU-AAA", "pid": os.getpid(), "used_memory_mib": 1850.0}],
    )
    _, phys_idx, tgt = mod._check_target_gpu_600w_and_idle("cuda:0", require_600w_idle=True, self_cuda_initialized=True)
    assert phys_idx == 0 and tgt is not None

    # 2. Before CUDA init (pre-flight), high memory/util on target GPU must fail closed.
    with pytest.raises(RuntimeError, match="is not idle"):
        mod._check_target_gpu_600w_and_idle("cuda:0", require_600w_idle=True, self_cuda_initialized=False)

    # 3. A foreign PID on the target GPU must fail closed even after self CUDA init.
    monkeypatch.setattr(
        mod,
        "_query_gpu_compute_apps",
        lambda: [
            {"gpu_uuid": "GPU-AAA", "pid": os.getpid(), "used_memory_mib": 1200.0},
            {"gpu_uuid": "GPU-AAA", "pid": os.getpid() + 99999, "used_memory_mib": 700.0},
        ],
    )
    with pytest.raises(RuntimeError, match="foreign GPU compute processes"):
        mod._check_target_gpu_600w_and_idle("cuda:0", require_600w_idle=True, self_cuda_initialized=True)
