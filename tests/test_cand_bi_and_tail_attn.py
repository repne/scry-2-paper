from __future__ import annotations

import pytest
import torch

from conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tail_attention import (
    build_cand_bi_4d_mask,
    compute_tail_attention_from_qk,
    renormalize_tail_attention,
)


def test_tail_attention_forward_and_backward_parity() -> None:
    torch.manual_seed(17)
    B, H_q, H_kv, L, D = 2, 8, 2, 48, 16
    groups = H_q // H_kv
    scaling = D ** -0.5

    q1 = torch.randn(B, H_q, L, D, dtype=torch.float32, requires_grad=True)
    k1 = torch.randn(B, H_kv, L, D, dtype=torch.float32, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)

    tail_pos = torch.tensor([[L - 4, L - 3, L - 2, L - 1], [L - 7, L - 6, L - 5, L - 4]], dtype=torch.long)
    attn_mask = torch.ones(B, L, dtype=torch.long)
    attn_mask[1, L - 3 :] = 0

    a_tail = compute_tail_attention_from_qk(q1, k1, groups, scaling, tail_pos, attention_mask_2d=attn_mask)

    k_rep = k2.repeat_interleave(groups, dim=1)
    dense = torch.matmul(q2, k_rep.transpose(-2, -1)) * scaling
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    dense = dense.masked_fill(causal.view(1, 1, L, L), float("-inf"))
    dense = dense.masked_fill((attn_mask == 0).view(B, 1, 1, L), float("-inf"))
    ref_probs = torch.softmax(dense, dim=-1)
    gather_idx = tail_pos.view(B, 1, 4, 1).expand(B, H_q, 4, L)
    ref_tail = torch.gather(ref_probs, dim=2, index=gather_idx)

    assert float((a_tail - ref_tail).abs().max().item()) < 1e-5
    probe = torch.randn_like(a_tail)
    (a_tail * probe).sum().backward()
    (ref_tail * probe).sum().backward()
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-5
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-5

    cand_mask = torch.zeros(B, L, dtype=torch.bool)
    cand_mask[:, 4:32] = True
    r, _ = renormalize_tail_attention([a_tail], cand_mask)
    assert torch.allclose(r.sum(dim=-1), torch.ones(B, H_q), atol=1e-5)
    assert float(r[:, :, :4].abs().max().item()) == 0.0


def test_contiguous_three_zone_cand_bi_mask_zones_and_padding() -> None:
    B, L = 2, 30
    tok_to_cand = torch.full((B, L), -1, dtype=torch.long)
    tok_to_cand[0, 5:10] = 0
    tok_to_cand[0, 12:18] = 1
    tok_to_cand[1, 4:8] = 0
    tok_to_cand[1, 10:14] = 1
    query_starts = torch.tensor([18, 14], dtype=torch.long)
    attn_mask = torch.ones((B, L), dtype=torch.long)
    attn_mask[1, 20:] = 0

    m_bool = build_cand_bi_4d_mask(tok_to_cand, query_starts, attention_mask_2d=attn_mask, as_bool=True)
    m_float = build_cand_bi_4d_mask(tok_to_cand, query_starts, attention_mask_2d=attn_mask, as_bool=False)

    assert bool(m_bool[0, 0, 2, 2].item()) is True
    assert bool(m_bool[0, 0, 2, 3].item()) is False

    assert bool(m_bool[0, 0, 6, 15].item()) is True
    assert bool(m_bool[0, 0, 11, 16].item()) is True
    assert bool(m_bool[0, 0, 6, 2].item()) is True
    assert bool(m_bool[0, 0, 6, 19].item()) is False

    assert bool(m_bool[0, 0, 22, 15].item()) is True
    assert bool(m_bool[0, 0, 22, 23].item()) is False

    for pad_pos in range(20, L):
        row = m_bool[1, 0, pad_pos]
        assert int(row.sum().item()) == 1
        assert bool(row[pad_pos].item()) is True

    probs = torch.softmax(torch.randn(B, 4, L, L) + m_float, dim=-1)
    assert not bool(torch.isnan(probs).any().item())


def test_scry_v2_tiny_model_forward_backward_and_predict_pool() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        selective_gdn_mlp_ckpt=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    model.train()

    item_a = make_synthetic_k20_pool("syn_a", dropout_mode="full", k=10, n_hops=3)
    item_b = make_synthetic_k20_pool("syn_b", dropout_mode="prefix_h1", k=10, n_hops=3)
    p_a = model.packer.pack_training_item(item_a, permute=False, frontier_only_head3=True)
    p_b = model.packer.pack_training_item(item_b, permute=True, frontier_only_head3=True)

    from scry.models.tokens import collate_packed_pools

    batch = collate_packed_pools([p_a, p_b], pad_token_id=model.pad_token_id)
    out = model(**batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    assert model.heads.w.grad is not None and torch.isfinite(model.heads.w.grad).all()
    assert model.set_head is not None
    assert model.set_head.alpha_un.grad is not None and torch.isfinite(model.set_head.alpha_un.grad)

    model.eval()
    cands = [c["formatted"] for c in item_a["candidates"]]
    pred = model.predict_pool(item_a["question"], cands)
    assert len(pred["scores"]) == 10
    assert pred.get("set_selected_f1") is not None
    assert pred.get("set_selected_f2") is not None


def test_cand_bi_compiled_core_and_warmup_for_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compile_for_inference / warmup_compiled_buckets / predict_pool(use_compiled=True) on both cand_bi_only and full Scry 2."""
    compile_calls = {"n": 0}

    def _counting_compile(fn, *args, **kwargs):
        def _wrapped(*f_args, **f_kwargs):
            compile_calls["n"] += 1
            return fn(*f_args, **f_kwargs)

        return _wrapped

    monkeypatch.setattr(torch, "compile", _counting_compile)

    tok = MockOffsetTokenizer(vocab_size=256)
    item = make_synthetic_k20_pool("syn_comp", dropout_mode="full", k=8, n_hops=2)
    cands = [c["formatted"] for c in item["candidates"]]

    # 1. cand_bi_only (set_head is None): predict_pool(use_compiled=True) executes compiled_fn directly.
    lm_only = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg_only = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=False,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    m_only = ScryModel(lm_only, tok, cfg_only, init_sentinels=True).eval()
    eager_pred = m_only.predict_pool(item["question"], cands, use_compiled=False, decode_spans=False)

    m_only.compile_for_inference(mode="default", buckets=(64, 128, 256), batch_sizes=(1,))
    m_only.warmup_compiled_buckets([64, 128], batch_size=1, n_iters=1)
    before_only = compile_calls["n"]
    comp_pred = m_only.predict_pool(item["question"], cands, use_compiled=True, decode_spans=False)
    assert compile_calls["n"] == before_only + 1
    assert max(abs(a - b) for a, b in zip(eager_pred["scores"], comp_pred["scores"])) < 1e-4

    # 2. Full Scry 2 (set_head is active): predict_pool(use_compiled=True) must execute compiled_fn with exact parity.
    lm_v2 = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg_v2 = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    m_v2 = ScryModel(lm_v2, tok, cfg_v2, init_sentinels=True).eval()
    eager_v2 = m_v2.predict_pool(item["question"], cands, use_compiled=False, decode_spans=False)

    m_v2.compile_for_inference(mode="default", buckets=(64, 128, 256), batch_sizes=(1,))
    m_v2.warmup_compiled_buckets([64, 128], batch_size=1, n_iters=1)
    before_v2 = compile_calls["n"]
    comp_v2 = m_v2.predict_pool(item["question"], cands, use_compiled=True, decode_spans=False)
    assert compile_calls["n"] == before_v2 + 1
    assert max(abs(a - b) for a, b in zip(eager_v2["scores"], comp_v2["scores"])) < 1e-4
    assert max(abs(a - b) for a, b in zip(eager_v2["subset_logits_162"], comp_v2["subset_logits_162"])) < 1e-4
    assert max(abs(a - b) for a, b in zip(eager_v2["count_logits"], comp_v2["count_logits"])) < 1e-4
    assert eager_v2["set_selected_f1"] == comp_v2["set_selected_f1"]
    assert eager_v2["set_selected_f2"] == comp_v2["set_selected_f2"]


def test_empty_candidate_pool_and_all_masked_set_head() -> None:
    """Verify candidates=[] never crashes ScryModel / ScryRouter and all-masked decode_from_log_probs has 0 NaNs."""
    from scry.models.set_head import SubsetTables, decode_from_log_probs
    from scry.sdk.router import ScryRouter

    tb = SubsetTables(m=8, max_size=4)
    n_sub = len(tb.subsets)
    dec = decode_from_log_probs(
        log_probs=torch.full((n_sub,), -1e4),
        subset_valid=torch.zeros((n_sub,), dtype=torch.bool),
        pi=torch.zeros((8,), dtype=torch.long),
        slot_valid=torch.zeros((8,), dtype=torch.bool),
        count_logits=torch.zeros((4,)),
        tables=tb,
    )
    assert dec["set_selected_f1"] == []
    assert dec["set_selected_f2"] == []
    assert dec["set_selected_map"] == []
    assert dec["count_selected"] == []
    assert dec["set_expected_f1_best"] == 0.0

    tok = MockOffsetTokenizer(vocab_size=256)
    item = make_synthetic_k20_pool("syn_nonempty", dropout_mode="full", k=6, n_hops=2)
    nonempty_cands = [c["formatted"] for c in item["candidates"]]

    for use_set in (False, True):
        lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
        cfg = ScryConfig(
            model_id="tiny-qwen35",
            order_mode="cand_bi_fullattn",
            use_set_head=use_set,
            sentinel_ids=(252, 253, 254, 255),
            attn_implementation="eager",
        )
        model = ScryModel(lm, tok, cfg, init_sentinels=True).eval()
        for bidir in (False, True):
            pred = model.predict_pool("empty?", [], bidir_ensemble=bidir)
            assert pred["scores"] == [] and pred["selected_dynamic"] == []
            if use_set:
                assert pred["set_selected_f1"] == [] and pred["set_selected_f2"] == []

        router = ScryRouter.from_model(model, mode="order_invariant")
        r_empty = router.route("empty?", [])
        assert r_empty["selected_indices"] == [] and r_empty["selected_texts"] == []

        mixed = router.predict_pool_batch(["empty?", item["question"]], [[], nonempty_cands], decode_spans=False)
        assert len(mixed) == 2
        assert mixed[0]["selected_indices"] == [] and mixed[0]["selected_texts"] == []
        assert len(mixed[1]["scores"]) == len(nonempty_cands)
