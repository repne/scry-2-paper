from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm
from scry.eval.metrics import paired_binary_noninferiority
from scry.eval.v2_eval import paired_item_mean_ci
from scry.models.scry_model import ScryConfig, ScryModel
from scry.sdk.quantization import (
    dequantize_int4_asym,
    load_quantized_scry_checkpoint,
    quantize_scry_model_int4,
    quantize_tensor_int4_asym,
    resolve_default_quant_params,
    save_quantized_scry_checkpoint,
)


def test_paired_item_mean_ci_antisymmetry_and_no_row_pooling() -> None:
    rng = np.random.default_rng(123)
    ref = rng.integers(0, 2, size=(3, 400)).tolist()
    cand = rng.integers(0, 2, size=(3, 400)).tolist()

    fwd = paired_item_mean_ci(ref, cand, n_boot=2000, seed=20261211)
    rev = paired_item_mean_ci(cand, ref, n_boot=2000, seed=20261211)

    assert fwd["n"] == 400
    assert fwd["n_seeds_ref"] == 3 and fwd["n_seeds_cand"] == 3
    assert abs(fwd["diff_pp"] + rev["diff_pp"]) < 1e-6
    assert abs(fwd["boot_95_ci_pp"][0] + rev["boot_95_ci_pp"][1]) < 1e-6
    assert abs(fwd["boot_95_ci_pp"][1] + rev["boot_95_ci_pp"][0]) < 1e-6

    s1 = paired_item_mean_ci([ref[0]], [cand[0]], n_boot=1000, seed=42)
    t1 = paired_binary_noninferiority(ref[0], cand[0])
    assert s1["tango_95_ci_pp"] == t1["tango_95_ci_pp"]


def test_int4_asym_tensor_and_v2_checkpoint_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(77)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.05
    qw, sc, zr, eff_g = quantize_tensor_int4_asym(w, group_size=32)
    assert eff_g == 32
    assert qw.shape == (64, 4, 16) and qw.dtype == torch.uint8
    deq = dequantize_int4_asym(qw, sc, zr).float()
    rel_err = float((w - deq).norm() / w.norm())
    assert rel_err < 0.16

    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256).to(torch.bfloat16)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    assert model.set_head is not None
    with torch.no_grad():
        model.set_head.set_temperature.fill_(2.25)
        model.set_head.set_card_bias.copy_(torch.tensor([-5.0, 0.0, 0.5, 3.0]))

    qmeta = quantize_scry_model_int4(
        model,
        group_size=16,
        quant_preset="gptq_w4w8_compact",
        min_linear_features=16,
        cal_items=None,
    )
    assert qmeta["n_quantized_int4_linears"] > 0
    assert qmeta["n_skipped_bf16_linears"] > 0

    out_dir = tmp_path / "tiny_v2_w4w8"
    save_quantized_scry_checkpoint(model, out_dir, quant_meta=qmeta)
    reloaded = load_quantized_scry_checkpoint(out_dir, device="cpu", tokenizer=tok)
    assert abs(reloaded.set_temperature - 2.25) < 1e-5
    assert reloaded.set_card_bias == [-5.0, 0.0, 0.5, 3.0]
    assert (out_dir / "quant_config.json").is_file()

    from transformers import AutoTokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: tok))
    reloaded_auto = ScryModel.from_pretrained(out_dir, device="cpu")
    assert reloaded_auto.config.use_set_head is True
    assert abs(reloaded_auto.set_temperature - 2.25) < 1e-5

    item = make_synthetic_k20_pool("syn_q", dropout_mode="full", k=8, n_hops=2)
    pred = reloaded.predict_pool(item["question"], [c["formatted"] for c in item["candidates"]])
    assert len(pred["scores"]) == 8
    assert pred["set_selected_f1"] is not None


def test_default_quant_preset_matches_backbone_scale() -> None:
    from types import SimpleNamespace

    m_08b = SimpleNamespace(backbone=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=24, hidden_size=1024)))
    m_4b = SimpleNamespace(backbone=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=32, hidden_size=2560)))

    assert resolve_default_quant_params(m_08b) == ("gptq_w4w8", 32, 64)
    assert resolve_default_quant_params(m_4b) == ("gptq_w4w8_compact", 128, 128)
    assert resolve_default_quant_params(m_4b, quant_preset="gptq_w4w8", group_size=256, embed_group_size=256) == (
        "gptq_w4w8",
        256,
        256,
    )
