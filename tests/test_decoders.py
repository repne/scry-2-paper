from __future__ import annotations

import numpy as np

from scry.data.adasparse import decode_glr_text_span_multi, decode_glr_viterbi_span_multi
from scry.models.decoders import decode_glr_spans_per_candidate, extract_cand_frontier_bridge


def test_decode_glr_text_span_multi_prob_and_log_parity() -> None:
    passage = "Christopher Nolan directed Inception in London."
    tokens = ["Christopher", "Nolan", "directed", "Inception", "in", "London"]
    char_spans = []
    pos = 0
    for tok in tokens:
        start = passage.index(tok, pos)
        end = start + len(tok)
        char_spans.append((start, end))
        pos = end

    probs = np.array([0.02, 0.02, 0.02, 0.45, 0.04, 0.45], dtype=np.float32)
    probs = probs / probs.sum()
    log_probs = np.log(probs)

    span_prob = decode_glr_text_span_multi(
        [passage], [char_spans], [probs], tau0=0.5, already_log=False
    )
    span_log = decode_glr_text_span_multi(
        [passage], [char_spans], [log_probs], tau0=0.5, already_log=True
    )
    assert span_prob
    assert span_prob == span_log

    res_prob = decode_glr_viterbi_span_multi([probs], tau0=0.5, already_log=False)
    res_log = decode_glr_viterbi_span_multi([log_probs], tau0=0.5, already_log=True)
    assert res_prob[:3] == res_log[:3]
    assert abs(res_prob[3] - res_log[3]) < 1e-5


def test_decode_glr_spans_per_candidate_and_frontier_bridge() -> None:
    passage = "Christopher Nolan directed Inception in Westminster."
    char_spans = [(0, 11), (12, 17), (18, 26), (27, 36), (37, 39), (40, 51)]
    logits = np.array([0.1, 0.1, 0.1, 5.0, 0.1, 4.5], dtype=np.float32)
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()

    spans = decode_glr_spans_per_candidate([passage], [char_spans], [probs], tau0=0.5)
    assert len(spans) == 1
    assert spans[0]["text"]

    kept, span_str = extract_cand_frontier_bridge(
        cand_text=passage,
        char_spans=char_spans,
        span_logits=logits,
        queried_terms=["inception"],
        question="Where was Inception filmed?",
    )
    kept_words = {w for w, _ in kept}
    assert "inception" not in kept_words
    assert "westminster" in kept_words
    assert "inception" not in span_str.lower()
