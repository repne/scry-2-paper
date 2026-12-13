from __future__ import annotations

import torch

from conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm
from scry.models.ensemble import ScryMultiPermEnsemblePredictor, generate_deterministic_permutations
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.set_head import (
    LinkSetHead,
    SubsetTables,
    compute_hop_balanced_card_weights,
    compute_map_card_bias,
    enumerate_subsets,
    fit_set_temperature_and_card_bias,
)
from scry.sdk.router import ScryRouter


def test_subset_enumeration_and_bayes_matrices() -> None:
    subs = enumerate_subsets(m=8, max_size=4)
    assert len(subs) == 162
    tb = SubsetTables(m=8, max_size=4)
    assert tb.f1_matrix.shape == (162, 162)
    assert tb.f2_matrix.shape == (162, 162)
    assert torch.allclose(torch.diag(tb.f1_matrix), torch.ones(162))
    assert torch.allclose(torch.diag(tb.f2_matrix), torch.ones(162))


def test_link_set_head_equivariance_stop_grad_and_tune_debiasing() -> None:
    torch.manual_seed(99)
    sh = LinkSetHead(hidden_size=48, num_link_layers=2, num_q_heads=4, d_set=32, n_set_heads=4, n_set_layers=2)
    sh.eval()

    K, L_seq = 10, 60
    chunk = L_seq // K
    h_last = torch.randn(1, L_seq, 48, requires_grad=True)
    h_suff = torch.randn(1, 48, requires_grad=True)
    s_t = torch.randn(1, L_seq)
    cand_scores = torch.linspace(3.0, -1.5, K).unsqueeze(0).clone().requires_grad_(True)
    cand_valid = torch.ones(1, K, dtype=torch.bool)
    tok_to_cand = torch.arange(K).repeat_interleave(chunk).unsqueeze(0)
    qk_layers = [
        (torch.randn(1, 4, L_seq, 12), torch.randn(1, 2, L_seq, 12)),
        (torch.randn(1, 4, L_seq, 12), torch.randn(1, 2, L_seq, 12)),
    ]

    out1 = sh(h_last, h_suff, s_t, cand_scores, cand_valid, tok_to_cand, qk_layers, 2, 12 ** -0.5)
    dec1 = sh.decode(out1, row=0)

    perm = [4, 1, 8, 0, 2, 9, 3, 7, 5, 6]
    tok_idx = torch.tensor([old_c * chunk + t for old_c in perm for t in range(chunk)], dtype=torch.long)
    out2 = sh(
        h_last[:, tok_idx, :],
        h_suff,
        s_t[:, tok_idx],
        cand_scores[:, perm],
        cand_valid,
        tok_to_cand,
        [(q[:, :, tok_idx, :], k[:, :, tok_idx, :]) for q, k in qk_layers],
        2,
        12 ** -0.5,
    )
    dec2 = sh.decode(out2, row=0)
    assert sorted(dec1["set_selected_f1"]) == sorted(perm[i] for i in dec2["set_selected_f1"])
    assert sorted(dec1["set_selected_f2"]) == sorted(perm[i] for i in dec2["set_selected_f2"])

    gold_mask = torch.zeros(1, K)
    gold_mask[0, [0, 1, 2]] = 1.0
    losses = sh.compute_losses(out1, gold_mask=gold_mask, sufficient=torch.ones(1))
    losses["loss_head1c"].backward()
    assert h_suff.grad is None or float(h_suff.grad.abs().max().item()) == 0.0
    assert cand_scores.grad is None or float(cand_scores.grad.abs().max().item()) == 0.0

    raw_list = [torch.randn(162) for _ in range(16)]
    val_list = [torch.ones(162, dtype=torch.bool) for _ in range(16)]
    g_slots = [torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32) for _ in range(16)]
    fit = fit_set_temperature_and_card_bias(
        raw_subset_logits=raw_list,
        subset_valid=val_list,
        gold_slot_masks=g_slots,
        n_gold_list=[2] * 16,
        target_indices=[8] * 16,
        tables=sh.tables,
        init_card_weights=[1.5, 0.7, 1.1, 2.0],
    )
    assert fit["set_temperature"] > 0.0
    assert abs(fit["set_card_bias"][1]) < 1e-6

    map_b, delta_b = compute_map_card_bias(fit["set_card_bias"], [0.0, 0.5, 0.3, 0.2], tau_prior=0.5)
    assert delta_b[0] == 0.0
    assert len(map_b) == 4

    items = [
        {"sufficient": 1, "gold_indices": [0, 1]},
        {"sufficient": 1, "gold_indices": [0, 1]},
        {"sufficient": 1, "gold_indices": [0, 1, 2]},
        {"sufficient": 0, "gold_indices": [0]},
    ]
    cw = compute_hop_balanced_card_weights(items)
    assert cw[2] > cw[1]


def test_multi_permutation_ensemble_predictor() -> None:
    perms = generate_deterministic_permutations(k=10, k_ens=4, seed=42)
    assert len(perms) == 4
    assert perms[0] == list(range(10))
    assert perms[1] == list(reversed(range(10)))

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
    ens = ScryMultiPermEnsemblePredictor(model, k_ens=3, k_ens_by_depth={10: 3, 20: 4})
    assert ens.resolve_k_ens(10) == 3
    assert ens.resolve_k_ens(20) == 4

    item = make_synthetic_k20_pool("syn_ens", dropout_mode="full", k=10, n_hops=2)
    cands = [c["formatted"] for c in item["candidates"]]
    pred = ens.predict_pool(item["question"], cands)
    assert len(pred["scores"]) == 10
    assert pred["set_selected_f1"] is not None

    # Batched ensemble latency_ms must report per-pool amortized latency (not cumulative batch elapsed time).
    import time

    t_b = time.perf_counter()
    batch_preds = ens.predict_pool_batch([item["question"]] * 3, [cands] * 3, batch_size=3, decode_spans=False)
    total_batch_ms = 1000.0 * (time.perf_counter() - t_b)
    assert len(batch_preds) == 3
    for bp in batch_preds:
        assert bp["latency_ms"] >= 0.0
        assert bp["latency_ms"] <= total_batch_ms + 50.0
    assert sum(bp["latency_ms"] for bp in batch_preds) <= total_batch_ms * 1.5 + 50.0


def test_bidir_ensemble_link_set_head_and_router_sdk_batch() -> None:
    """Verify bidir_ensemble averages LinkSetHead/CountHead symmetrically and ScryRouter honors mode & LinkSetHead."""
    torch.manual_seed(123)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True).eval()

    item1 = make_synthetic_k20_pool("syn_sdk_1", dropout_mode="full", k=8, n_hops=2)
    item2 = make_synthetic_k20_pool("syn_sdk_2", dropout_mode="full", k=8, n_hops=3)
    cands1 = [c["formatted"] for c in item1["candidates"]]
    cands2 = [c["formatted"] for c in item2["candidates"]]
    k = len(cands1)

    # 1. bidir_ensemble must be symmetric under candidate reversal for Head 1A, LinkSetHead, and CountHead.
    p_fwd = model.predict_pool(item1["question"], cands1, bidir_ensemble=True, decode_spans=False)
    p_rev = model.predict_pool(item1["question"], list(reversed(cands1)), bidir_ensemble=True, decode_spans=False)
    assert max(abs(a - b) for a, b in zip(p_fwd["count_logits"], p_rev["count_logits"])) < 1e-4
    assert sorted(p_fwd["set_selected_f1"]) == sorted((k - 1) - i for i in p_rev["set_selected_f1"])
    assert sorted(p_fwd["set_selected_f2"]) == sorted((k - 1) - i for i in p_rev["set_selected_f2"])

    # 2. ScryRouter.route() uses LinkSetHead by default on Scry 2 checkpoints and supports selection_policy.
    router = ScryRouter.from_model(model, mode="order_invariant")
    r_auto = router.route(item1["question"], cands1, operating_point="always_escalate", decode_spans=False)
    assert r_auto["selection_policy"] == "bayes_f1"
    assert r_auto["selected_indices"] == r_auto["set_selected_f1"]
    assert r_auto["selected_texts"] == [cands1[i] for i in r_auto["selected_indices"]]
    assert r_auto["stop_search"] is False
    assert r_auto["operating_point"] == "always_escalate"
    assert r_auto["mode"] == "order_invariant"

    r_f2 = router.route(item1["question"], cands1, selection_policy="bayes_f2", decode_spans=False)
    assert r_f2["selected_indices"] == r_f2["set_selected_f2"]
    r_dyn = router.route(item1["question"], cands1, selection_policy="dynamic", decode_spans=False)
    assert r_dyn["selected_indices"] == r_dyn["selected_dynamic"]

    # 3. ScryRouter.predict_pool_batch() must honor mode="order_invariant", operating_point, and LinkSetHead.
    batch_out = router.predict_pool_batch(
        [item1["question"], item2["question"]],
        [cands1, cands2],
        operating_point="always_escalate",
        decode_spans=False,
    )
    assert len(batch_out) == 2
    for single_cands, b_res in zip((cands1, cands2), batch_out):
        assert b_res["mode"] == "order_invariant"
        assert b_res["operating_point"] == "always_escalate"
        assert b_res["stop_search"] is False
        assert "p_sufficient_operating" in b_res
        assert b_res["selected_indices"] == b_res["set_selected_f1"]
        assert b_res["selected_texts"] == [single_cands[i] for i in b_res["selected_indices"]]
    assert max(abs(a - b) for a, b in zip(batch_out[0]["count_logits"], r_auto["count_logits"])) < 1e-5

    # 4. CountHead must be invariant to explicit non-descending pi orderings (always sorts valid scores descending).
    sh = model.set_head
    assert sh is not None
    h_last = torch.randn(1, 24, model.hidden_size)
    h_suff = torch.randn(1, model.hidden_size)
    s_t = torch.rand(1, 24)
    cand_scores = torch.tensor([[3.5, -1.0, 2.0, 0.5, 1.0, -2.0]])
    cand_valid = torch.ones((1, 6), dtype=torch.bool)
    t2c = torch.tensor([[-1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, -1, -1, -1, -1, -1]])
    h_q = int(model.collector.num_attention_heads)
    n_grp = int(model.collector.num_key_value_groups)
    h_kv = h_q // n_grp
    qk_dummy = [(torch.randn(1, h_q, 24, 16), torch.randn(1, h_kv, 24, 16)) for _ in range(2)]
    pi_desc = torch.tensor([[0, 2, 4, 3, 1, 5, 0, 0]])
    pi_unsorted = torch.tensor([[5, 1, 3, 4, 2, 0, 0, 0]])
    svalid = torch.tensor([[True, True, True, True, True, True, False, False]])
    out_desc = sh(h_last, h_suff, s_t, cand_scores, cand_valid, t2c, qk_dummy, n_grp, 0.25, pi=pi_desc, slot_valid=svalid)
    out_uns = sh(h_last, h_suff, s_t, cand_scores, cand_valid, t2c, qk_dummy, n_grp, 0.25, pi=pi_unsorted, slot_valid=svalid)
    assert torch.allclose(out_desc.count_logits, out_uns.count_logits, atol=1e-6)


def test_empty_candidate_handling_heads_ensemble_and_baselines() -> None:
    """Verify empty candidate pools work across ScryHeads.forward, ScryModel.forward, ensemble, and baselines."""
    from scry.eval.baselines import BGEM3PoolPredictor, JinaRerankerV3Predictor

    torch.manual_seed(77)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=8, full_attn_every=4, vocab_size=256)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode="cand_bi_fullattn",
        use_set_head=True,
        sentinel_ids=(252, 253, 254, 255),
        attn_implementation="eager",
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True).eval()

    # 1. Direct ScryHeads.forward, ScryModel(**batch) inference (gold_mask=None), and empty-pool loss/gather paths.
    from scry.models.tokens import collate_packed_pools

    packed_empty = model.packer.pack_inference("Empty pool question?", [])
    batch_empty = collate_packed_pools([packed_empty], pad_token_id=model.pad_token_id)
    assert batch_empty["gold_mask"] is None
    seq_len = int(batch_empty["input_ids"].shape[1])
    out_fwd = model(**batch_empty)
    assert "loss" not in out_fwd
    assert out_fwd["cand_scores"].shape == (1, 0)
    assert out_fwd["member_logits"].shape == (1, 0)
    assert out_fwd["s_t"].shape == (1, seq_len)
    assert not bool(torch.isnan(out_fwd["suff_probs"]).any().item())
    assert "subset_logits" in out_fwd and not bool(torch.isnan(out_fwd["subset_logits"]).any().item())

    # Empty-pool training forward (gold_mask shape [1, 0]) and explicit pi/slot_valid on [1, 0] must not OOB-gather.
    batch_empty_train = dict(batch_empty)
    batch_empty_train["gold_mask"] = torch.zeros((1, 0), dtype=torch.float32)
    out_empty_loss = model(**batch_empty_train)
    assert "loss" in out_empty_loss and torch.isfinite(out_empty_loss["loss"])
    assert torch.isfinite(out_empty_loss["loss_head1b"])

    sh = model.set_head
    assert sh is not None
    h_q = int(model.collector.num_attention_heads)
    n_grp = int(model.collector.num_key_value_groups)
    h_kv = h_q // n_grp
    out_sh_empty = sh(
        h_last=torch.randn(1, seq_len, model.hidden_size),
        h_suff=torch.randn(1, model.hidden_size),
        s_t=torch.zeros(1, seq_len),
        cand_scores=torch.zeros((1, 0), dtype=torch.float32),
        cand_valid_mask=torch.zeros((1, 0), dtype=torch.bool),
        token_to_cand=batch_empty["token_to_cand"],
        qk_layers=[(torch.randn(1, h_q, seq_len, 16), torch.randn(1, h_kv, seq_len, 16)) for _ in range(2)],
        num_key_value_groups=n_grp,
        scaling=0.25,
        pi=torch.zeros((1, sh.m), dtype=torch.long),
        slot_valid=torch.zeros((1, sh.m), dtype=torch.bool),
    )
    assert not bool(out_sh_empty.slot_valid.any().item())
    assert not bool(torch.isnan(out_sh_empty.subset_logits).any().item())

    # 2. ScryMultiPermEnsemblePredictor matches ScryModel empty-pool Head 1B/1C schema.
    single_empty = model.predict_pool("Empty pool question?", [], decode_spans=False)
    ens = ScryMultiPermEnsemblePredictor(model, k_ens=2, seed=42, batched_perms=True)
    ens_empty = ens.predict_pool("Empty pool question?", [], decode_spans=False)
    ens_batch_empty = ens.predict_pool_batch(["Empty pool question?"], [[]], decode_spans=False)[0]
    req_set_keys = (
        "set_selected_f1",
        "set_selected_f2",
        "set_selected_map",
        "set_selected_by_k",
        "subset_logits_162",
        "top8_indices",
        "count_pred",
        "count_logits",
    )
    for res in (single_empty, ens_empty, ens_batch_empty):
        assert res["scores"] == []
        assert res["probs"] == []
        assert res["selected_dynamic"] == []
        for k in req_set_keys:
            assert k in res, f"Missing Head 1B/1C key {k!r} on empty pool"
        assert res["set_selected_f1"] == []
        assert res["set_selected_f2"] == []
        assert res["set_selected_map"] == []
        assert res["set_selected_by_k"] == {}
        assert res["top8_indices"] == []
        assert res["count_pred"] is None
        assert len(res["subset_logits_162"]) == 162

    # 3. JinaRerankerV3Predictor and BGEM3PoolPredictor return empty outputs without calling backbone.
    class _FailModel:
        def rerank(self, *args, **kwargs):
            raise AssertionError("rerank() must not be called for empty candidate lists")

        def __call__(self, *args, **kwargs):
            raise AssertionError("model() must not be called for empty candidate lists")

    j3 = JinaRerankerV3Predictor.__new__(JinaRerankerV3Predictor)
    j3.device = torch.device("cpu")
    j3.model = _FailModel()
    j3.max_doc_length = 512
    j3_out = j3.predict_pool("Empty question?", [])
    assert j3_out["scores"] == [] and j3_out["latency_ms"] == 0.0

    bge = BGEM3PoolPredictor.__new__(BGEM3PoolPredictor)
    bge.device = torch.device("cpu")
    bge.model = _FailModel()
    bge.max_length = 256
    bge_out = bge.predict_pool("Empty question?", [])
    assert bge_out["scores"] == [] and bge_out["latency_ms"] == 0.0
