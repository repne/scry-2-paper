from __future__ import annotations

from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    BM25PoolPredictor,
    JinaRerankerV3Predictor,
)
from scry.eval.metrics import (
    compute_auroc,
    compute_ece,
    compute_em_and_f1,
    normalize_qa_answer,
    paired_binary_noninferiority,
    select_dynamic_indices,
    select_topk_indices,
)
from scry.eval.qrranker import QRRanker4BPredictor
from scry.eval.sota_rerankers import (
    BGERerankerV2M3ClosurePredictor,
    BlockRank7BPredictor,
    EXTERNAL_SOTA_ARMS,
    JinaRerankerV35Predictor,
    Qwen3Reranker4BPredictor,
    ReasonRank7BPredictor,
    build_external_reranker,
)
from scry.eval.v2_eval import (
    F1_MAT_162,
    F2_MAT_162,
    SUBSETS_162,
    TAU_F1_GRID,
    decode_head1b_modes,
    fit_head1b_map_prior_debiasing_on_tune,
    paired_item_mean_ci,
    run_frontier_open_corpus,
)

__all__ = [
    "BGEM3PoolPredictor",
    "BGERerankerV2M3ClosurePredictor",
    "BGERerankerV2M3Predictor",
    "BM25PoolPredictor",
    "BlockRank7BPredictor",
    "EXTERNAL_SOTA_ARMS",
    "F1_MAT_162",
    "F2_MAT_162",
    "JinaRerankerV35Predictor",
    "JinaRerankerV3Predictor",
    "QRRanker4BPredictor",
    "Qwen3Reranker4BPredictor",
    "ReasonRank7BPredictor",
    "SUBSETS_162",
    "TAU_F1_GRID",
    "build_external_reranker",
    "compute_auroc",
    "compute_ece",
    "compute_em_and_f1",
    "decode_head1b_modes",
    "evaluate_answerer_on_selections",
    "fit_head1b_map_prior_debiasing_on_tune",
    "load_frozen_answerer",
    "normalize_qa_answer",
    "paired_binary_noninferiority",
    "paired_item_mean_ci",
    "run_frontier_open_corpus",
    "select_dynamic_indices",
    "select_topk_indices",
]
