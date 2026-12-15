# Scry 2

**Zero-Decode Subset Routing for Single- and Multi-Hop Retrieval**

[Paper (PDF, Latest Release)](../../releases/latest) · [Paper (LaTeX)](paper/main.tex) · [Reproduction Guide](docs/REPRODUCTION.md) · [Scry Router SDK](https://github.com/repne/scry-router) · [Scry Paper](https://github.com/repne/scry-paper)

![Scry 2.1 sealed unified 1-4-hop routing, 30K-token linear scaling, and mixed 1-4-hop frozen reader Exact Match](paper/figures/readme_hero_v2.png)

## Overview

Routing both single-hop search and multi-hop QA through one pipeline forces an awkward trade-off across 20 to 100 candidate passages. Dumping all 50 retrieved chunks into a reader LLM burns ~6,500 prompt tokens, adds over a second of prefill latency even on a 600 W workstation GPU, and lowers answer accuracy as distractors crowd out bridge facts. Pairwise and block-diagonal rerankers score passages in isolation, dropping intermediate bridge hops that share no words with the question. Multi-hop controllers trained only on chained QA degrade on standard single-hop benchmarks and over-select pairs when hop count is unknown.

In [Scry](https://github.com/repne/scry-paper), we moved retrieval control into a 0.8B hybrid $3{:}1$ Gated DeltaNet / Full-Attention prefill sidecar that scores candidates, predicts sufficiency, and extracts next-hop bridge terms in one pass without decoding a single token. **Scry 2** and its unified continuation **Scry 2.1** extend that single-pass architecture across 1- to 4-hop retrieval, deeper pools ($d = 20\text{--}100$, up to ~30K+ tokens), and both `0.8B` and `4B` scales:

1. **Candidate-bidirectional Full-Attention (`cand_bi_fullattn`):** Unmasks a contiguous candidate zone inside the 25% Full-Attention layers while keeping all 75% Gated DeltaNet recurrent kernels causal. Single-pass passage-order bias drops from 11.9 pp to 0.07 pp on out-of-domain 2Wiki and 0.03 pp on single-hop pools.
2. **Combinatorial top-8 subset head (`LinkSetHead`) with $U_{1/4}$ composite Bayes decoding:** Scores all 162 non-empty subsets of size $1\dots 4$ in ~2 ms. Replacing pure Bayes-$F_1$ with parameter-free $U_{1/4}(S, S') = \frac{1}{4}\mathbb{I}[S{=}S'] + \frac{3}{4}F_1(S, S')$ provably eliminates singleton-to-pair hedging and, paired with neutral cardinality weights, fixes Scry 2's out-of-domain cardinality-prior shift on `2Wiki-VarCard` (78.2% -> 96.8% matched bs=16 dev; **97.9%** sealed).
3. **Out-of-fold Kish Clopper-Pearson sufficiency calibration and progressive continuation:** Continuing from converged Scry 2 checkpoints with noise-isolated sufficiency loss (excluding unjudged `MS MARCO` negatives) unifies single-hop ranking, mixed 1-4-hop subset selection, and Round-1 early stopping inside one checkpoint with zero latency overhead.
4. **Linear-dominated scaling and 2.48 GiB Mixed W4/W8 serving:** On 100 full `SciFact` PubMed abstracts (~30K+ tokens), `Scry2.1-0.8B` finishes in **511 ms** (**4.01x faster** than 0.6B `jina-reranker-v3.5` at 2,053 ms), and 32-layer `Scry2.1-4B` (1,487 ms) runs faster than `jina-v3.5`, 25-layer `QRRanker-4B` (1,493 ms), and `Qwen3-Reranker-4B` (2,391 ms). Cholesky-GPTQ Mixed W4/W8 shrinks `Scry2.1-4B` to **2.48 GiB VRAM** with <= 0.50 pp worst-case drop across 12 dev metrics.

Ahead of frozen `Qwen4-35B-A3B` MoE or `Llama-3.1-8B-Instruct` on 50-passage `MuSiQue` pools, `Scry2-4B` cuts prompts **11.3x** (6,495 -> 574 tokens), raises Exact Match by **+13.4 pp** (35B) and **+21.9 pp** (8B), closes 71-83% of oracle headroom, and speeds up single-query responses **1.75x** at $d{=}50$ (**2.27x** at $d{=}100$); `Scry2-0.8B` pushes end-to-end speedups to **2.40x-3.82x**.

<p align="center">
  <img src="paper/figures/readme_pipeline_and_proof.png" width="84%" alt="Deep-pool recall, 397K open-corpus exact-set, and Qwen4-35B-A3B end-to-end speedup and prompt compression">
</p>

## Quickstart and Pretrained Checkpoints

All seven checkpoints are published on Hugging Face Hub with pinned commit SHAs. `Scry2.1-*` checkpoints ship with `calibration_profiles.json` so `ScryRouter` automatically activates the unified `mixed_1hop` ($U_{1/4}$) profile while keeping `default` available for backward-compatible multi-hop decoding.

| Checkpoint | Hugging Face Repo | Commit SHA | Precision / Footprint | Solo d=20 / d=50 / d=100 (600 W) |
| :--- | :--- | :--- | :---: | :---: |
| `Scry2.1-4B-W4W8` | [`repne/Scry2.1-4B-W4W8`](https://huggingface.co/repne/Scry2.1-4B-W4W8) | `aeb64a3771c21f0875c6c2226ad1a72afc19c4e6` | Mixed W4/W8 GPTQ (2.48 GiB VRAM, PASS <= 0.50 pp) | 113.6 ms (d=20 mixed; BF16 94.7 ms) |
| `Scry2.1-4B` | [`repne/Scry2.1-4B`](https://huggingface.co/repne/Scry2.1-4B) | `a3996c9926753613485bbdaca06367c52fa211d8` | BF16 (7.85 GiB) | 84.3 / 230.9 / 1,486.7 ms |
| `Scry2.1-0.8B` | [`repne/Scry2.1-0.8B`](https://huggingface.co/repne/Scry2.1-0.8B) | `c7617a1bc64895c4df833466a657f5602b9f2378` | BF16 (1.41 GiB) | **30.0** / **72.1** / **511.4 ms** |
| `Scry2.1-0.8B-W4W8` | [`repne/Scry2.1-0.8B-W4W8`](https://huggingface.co/repne/Scry2.1-0.8B-W4W8) | `030ac15f5fe169ffc144dbe399b403b9aceab57e` | Mixed W4/W8 GPTQ (0.50 GiB VRAM, 0.80 pp max drop) | 33.8 ms (d=20 mixed; BF16 33.9 ms) |
| `Scry2-4B-W4W8` | [`repne/Scry2-4B-W4W8`](https://huggingface.co/repne/Scry2-4B-W4W8) | `fe484971ce9747d5d7bea207339bedf09e133bc4` | Mixed W4/W8 GPTQ (2.48 GiB VRAM, 0.17 pp drop) | 82.1 ms (d=20 MSQ) / -- / -- |
| `Scry2-4B` | [`repne/Scry2-4B`](https://huggingface.co/repne/Scry2-4B) | `b7fe7a911e1e2fd8c6438941c2d679c15545b946` | BF16 (7.85 GiB) | 79.4 / 229.6 ms (MSQ) |
| `Scry2-0.8B` | [`repne/Scry2-0.8B`](https://huggingface.co/repne/Scry2-0.8B) | `8a687a3bfb6e968403e7f9c0e37ef6f868cb9680` | BF16 (1.41 GiB) | 25.0 / 64.3 ms (MSQ) |

```python
from scry.sdk import ScryRouter

# Works directly with Hugging Face Hub IDs (auto-detects W4/W8 & mixed_1hop U_{1/4} profile)
router = ScryRouter.from_pretrained("repne/Scry2.1-4B-W4W8", device="cuda")

out = router.route(
    question="Where was the director of the film 'Inception' born?",
    candidates=retrieved_passages,  # list of 20-100 passage strings
)
selected_idx = out["selected_indices"]   # U_{1/4} exact subset indices (1..4 passages)
stop_round1  = out["stop_search"]        # Head 2 calibrated sufficiency stop decision
next_queries = out["bridge_terms"]       # AdaSparse-IDF bridge terms if stop_search is False
```

## Main Results

### 1. Sealed Unified Single- and Multi-Hop Routing (`v21_sealed_eval`, N = 4,702, 7/8 Passed)

Evaluated once under the locked operating points in [`V21_PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/V21_PRE_UNSEAL_MANIFEST.json) (`9fc1a421...`). Single-hop pools are uninjected top-50 `BGE-M3` rerankings of top-100 BM25 hits (`nDCG@10`, linear gain `trec_eval`). `FiQA`, `SCIDOCS`, and `2Wiki` are zero-shot out-of-domain for all Scry checkpoints. Bold indicates column best among rerankers (lowest for latency and 1-hop mean $k$).

| Controller (Locked Policy) | NQ d=50 (%) | MS MARCO d=50 (%) | FiQA+SCIDOCS 0-shot Macro (%) | Mixed 1-4h Set-EM (%) | Head 2 Bal-Acc (%) | MH k=\|Y+\| / ExSet (%) | Solo d=100 ~30K tok (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Scry2.1-4B` (`LinkSet` $U_{1/4}$, 3-seed) | **63.4** | 37.8 | 30.4 | **74.3** | **79.7** | **95.9 / 91.9** | 1,486.7 |
| `Scry2.1-4B` (`CountHead` prefix, 3-seed) | -- | -- | -- | 69.6 | -- | -- | 1,486.7 |
| `Scry2.1-0.8B` (`LinkSet` $U_{1/4}$, 3-seed) | 57.6 | 35.6 | 27.2 | 65.8 | 73.5 | 93.9 / 84.8 | 511.4 |
| `Scry2-4B` (frozen `default`, 3-seed) | 56.9 | 33.8 | 28.2 | 55.2 | -- | 95.0 / 83.7 | 1,513.0 |
| `Scry-4B` (causal `tau_f1`, 3-seed) | 56.2 | 33.2 | 28.2 | 51.0 | -- | -- | 1,108.9 |
| `QRRanker-4B` (25L, affine sig.) | 57.1 | 35.0 | 27.6 | 37.4 | 52.5 | 78.5 / 31.2 | 1,493.4 |
| `jina-reranker-v3.5` (0.6B, affine sig.) | 62.4 | 40.3 | 31.7 | 30.5 | 57.6 | 65.5 / 2.0 | 2,052.9 |
| `Qwen3-Reranker-4B` (pairwise, affine sig.) | 59.4 | 38.8 | **32.6** | 26.5 | 50.0 | 57.5 / 0.4 | 2,391.0 |
| `bge-reranker-v2-m3` (0.6B, affine sig.) | 60.0 | **40.8** | 27.5 | 26.8 | 50.0 | 60.7 / 0.0 | **151.1** |
| *Stage-1 `BGE-M3` / Pool Ceiling* | *54.9 / 74.8* | *35.8 / 63.2* | *27.3 / 47.7* | -- | -- | -- | -- |

**Sealed hypothesis summary (`H1..H8`, `All-8-Must-Pass` rule missed solely on `H2`; `B=10,000` paired bootstrap):**
- **1-hop ranking (`H1` PASS, `H2` FAIL, `H3` PASS):** On `NQ`, `Scry2.1-4B` leads `Qwen3-Rerank-4B` (+4.0 pp) and `jina-v3.5` (+1.0 pp; overlap-excluded N=951: +1.1 pp, CI [+0.05, +2.10]). On zero-shot `FiQA+SCIDOCS`, it clears `H3` (-2.2 pp vs. `Qwen3-Rerank-4B`; aux -1.4 pp vs. `jina-v3.5`). On `MS MARCO`, it misses `H2`'s -3.0 pp non-inferiority margin against `jina-v3.5` (-2.5 pp, CI [-3.76, -1.17]).
- **Mixed 1-4-hop subset selection (`H4`--`H6` PASS):** Under $U_{1/4}$, `Scry2.1-4B` beats matched `CountHead` by +4.6 pp (`H4`), `Qwen3-Rerank-4B` by +47.8 pp (`H5`), and `jina-v3.5` / `QRRanker-4B` / `Scry-4B` by +43.8 / +36.9 / +23.3 pp (`H6`).
- **Sufficiency and multi-hop retention (`H7`--`H8` PASS):** `Head 2` leads `jina-v3.5` (+22.1 pp) and `Qwen3-Rerank-4B` (+29.7 pp; aux +27.2 pp vs. `QRRanker-4B`). On sealed `HotpotQA+2Wiki`, `Scry2.1-4B` gains +0.4 pp Bayes-$F_2$ recall and +8.1 pp Exact-Set (**97.9%** on zero-shot sealed `2Wiki-VarCard`).
- **Mixed-hop dev reader EM (`N=835` `NQ+MuSiQue`, frozen `Qwen3.5-4B`):** `Scry2.1-4B` reaches **51.8%** EM vs. `QRRanker-4B` (38.4%), `Qwen3-Rerank-4B` (31.0%), `jina-v3.5` (28.3%), and `bge-v2-m3` (27.4%).

### 2. Multi-Hop Closed-Pool 2x2 Matrix (`MuSiQue` and `2Wiki`)

All base Scry 2 parameters are calibrated on `MuSiQue-tune` (N=1,208) with no fitting on `MuSiQue-eval` (N=1,209) or `2Wiki` (N=1,000 standard + N=1,000 variable-cardinality {2, 4}). Bold indicates column best (lowest for `|Fwd-Rev|` and latency).

| Controller | MSQ d=20 3-4h (%) | MSQ d=20 Exact-Set (%) | MSQ d=50 3-4h (%) | 2Wiki OOD (%) | 2Wiki \|Fwd-Rev\| (pp) | VarCard OOD Exact-Set (`bayes_f1` / `tau_f1`) | Solo d=20 / d=50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Scry2-4B` (3-seed) | **78.0** | **75.0** | **65.5** | **95.2** | 0.1 | 78.0 / **89.2** | 79.4 / 229.6 |
| `Scry-4B` (3-seed, matched sched) | 72.3 | 65.1 | 57.7 | 91.1 | 5.3 | 69.6 | 71.7 / 202.5 |
| `Scry2-0.8B` (3-seed) | 66.3 | 64.0 | 48.7 | 90.8 | 0.9 | **82.5** / 88.0 | 25.0 / 64.3 |
| `Scry-0.8B` (3-seed, matched sched) | 57.3 | 51.0 | 39.7 | 81.7 | 8.3 | 70.2 | 20.8 / 49.0 |
| `Scry-0.8B` (3-seed, orig. sched) | 56.3 | 50.2 | 36.9 | 80.2 | 11.9 | 64.8 | 20.8 / 49.0 |
| `Ensemble-0.8B` (Seed 42, K=3/4/4) | 68.8 | 66.5 | 51.3 | 92.3 | 0.3 | 81.0 / 85.4 | 77.7 / 261.4 |
| `QRRanker-4B` (25L) | 49.4 | 44.4 | 26.6 | 76.0 | 5.8 | 48.0 | 57.3 / 166.4 |
| `jina-reranker-v3.5` (0.6B, 2026) | 20.8 | 20.8 | 10.1 | 36.4 | 28.2 | 41.1 | 32.3 / 117.0 |
| `jina-reranker-v3` (0.6B) | 18.4 | 20.9 | 12.2 | 37.3 | 30.7 | 42.6 | 23.6 / 63.1 |
| `Qwen3-Reranker-4B` (pairwise) | 15.6 | 16.0 | 8.2 | 22.0 | **0.0** | 20.9 | 220.8 / 559.9 |
| `bge-reranker-v2-m3` (0.6B) | 14.8 | 15.8 | 7.4 | 25.2 | **0.0** | 28.8 | **15.6 / 44.2** |
| `BlockRank-7B` (L20 readout, NeurIPS 2025) | 6.3 | 12.4 | 1.9 | 15.5 | 0.2 | 32.3 | 129.5 / 439.9 |
| `ReasonRank-7B` (CoT) | 26.9 | 31.1 | 21.0* | 76.2 | -- | 43.4 | 6.5 s / 35.4 s |

*\*`ReasonRank-7B` at d=50 evaluated on an N=200 panel. Under `Scry2.1-4B` ($U_{1/4}$ + neutral cardinality weights), `2Wiki-VarCard` dev Exact-Set rises from 78.2% (matched `bs=16` re-scoring of frozen `Scry2-4B`, vs. 78.0% above under V2 `bs=1` closure) to **96.8%** (+18.6 pp), while `MuSiQue-eval` $d{=}20$ trades -1.5 pp (73.4% ExSet). On `sealed_v2_2wiki_varcard` (N=3,000, [`PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json)), `Scry2-4B` passes all **10/10** pre-registered hypotheses (`H1..H10`), reaching 97.9% known-k recall, 90.5% closed `tau_f1` Exact-Set, and 64.6% two-round `BGE-M3` open-corpus Exact-Set (67.4% at $T{=}3$).*

### 3. Frozen Reader Transfer and End-to-End Speedup (`MuSiQue` d=50 and d=100)

Bold indicates column best among non-oracle routers. End-to-end speedups sum per-item separately measured solo BF16 router and solo reader timings (`N=200` stratified panel).

| Routing Policy (`MuSiQue-eval` d=50, N=1,209) | Mean k | Prompt Tokens (Comp.) | `Qwen4-35B-A3B` EM (All / 3-4h) | `Llama-3.1-8B` EM (All / 3-4h) | 35B Single-Query E2E Speedup (d=50 / d=100) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `stuff_top50` (no routing) | 50.00 | 6,495 (1.0x) | 40.1 / 35.0 | 21.6 / 18.4 | 1.00x / 1.00x |
| `jina-reranker-v3.5` (top-4) | 4.00 | 733 (8.9x) | 33.4 / 26.2 | 25.2 / 21.3 | -- |
| `QRRanker-4B` (top-4) | 4.00 | 720 (9.0x) | 44.4 / 36.5 | 32.8 / 29.5 | 1.92x / 2.69x |
| `Scry-0.8B` (orig. sched, 3-seed) | 3.75 | 684 (9.5x) | 45.4 / 36.7 | 34.9 / 29.1 | -- |
| `Scry2-0.8B` (`LinkSet bayes_f2`, 3-seed) | 3.19 | 595 (10.9x) | 49.2 / 40.8 | 38.0 / 33.0 | **2.40x / 3.82x** |
| `Scry-4B` (3-seed) | 3.75 | 676 (9.6x) | 49.7 / 43.9 | 39.3 / 36.5 | 1.80x / 2.50x |
| `Scry2-4B` (top-4, 3-seed) | 4.00 | 714 (9.1x) | 50.6 / 45.3 | 39.9 / 38.5 | -- |
| `Scry2-4B` (marginal `tau_f1`, 3-seed) | 2.67 | 515 (12.6x) | 51.9 / 44.0 | -- | -- |
| `Scry2-4B` (`LinkSet bayes_f1`, 3-seed) | 2.67 | 515 (12.6x) | 53.1 / 45.9 | 42.4 / 37.5 | -- |
| `Scry2-4B` (`LinkSet bayes_f2`, 3-seed) | 3.02 | 574 (11.3x) | **53.5 / 46.9** | **43.5 / 39.3** | 1.75x / 2.27x |
| *Oracle gold passages* | *2.65* | *515 (12.6x)* | *59.1 / 51.8* | *47.8 / 43.6* | -- |

<p align="center">
  <img src="paper/figures/readme_cliff_and_quadrant.png" width="84%" alt="Pool-depth recall scaling from 20 to 50 passages and Qwen4-35B-A3B end-to-end latency versus exact match">
</p>

### 4. Post-Unseal Zero-Cost Multi-Round Inference Upgrade (`v1.2.0` Dev Analysis)

All pre-registered blind unseal tables above (`sealed_v2_2wiki_varcard`, N=3,000; `v21_sealed_eval`, N=4,702) remain frozen at their locked one-shot $U_{1/4} = U_{0.25, 1.00}$ unseal values and were not re-run. In `v1.2.0`, we generalize $U_{1/4}$ to the recall-weighted Bayes utility family $U_{\lambda,\beta}(S, S') = \lambda\,\mathbb{I}[S{=}S'] + (1-\lambda)\,F_\beta(S, S')$ (`0` parameters, `0.00 ms` latency delta) and pair $U_{0.25, 1.50}$ with Anchor-Pinned Round-Robin multi-round pool merging (`Anchor-RR`), now shipped as the default multi-round preset in [`scry-router`](https://github.com/repne/scry-router).

Measured strictly on topology-stratified `musique_dev_tune` 3-4-hop subsets over the `102.0K`-passage `BGE-M3` corpus (`T=3, K=20`, distinct from full `musique_dev_eval` and `v21_sealed_eval`; note `musique_dev_tune` also supplied MuSiQue items for Phase-2 calibration) with frozen Seed-42 `Scry2.1-0.8B` (`0` weight updates, `0.00 ms` latency overhead; single-pass `T=1` routing remains on $U_{0.25, 1.00}$):

| Frozen `Scry2.1-0.8B` Policy (`musique_dev_tune` 3-4h, `T=3, K=20`) | R3 Active Ceil (`N=200`) | 3-4h Exact-Set EM (`N=200`) | Passage F1 (`N=200`) | Frozen `Qwen3.5-4B` Reader EM (`N=150`) | Reader Token F1 (`N=150`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *No context (`k=0`)* | -- | -- | -- | *3.3%* | *8.9%* |
| Head 1A top-4 (final $U_{0.25, 1.00}$, `v1.1.0`) | 16.0% | 3.5% | 44.6% | 20.0% | 27.2% |
| Head 1A top-4 (final $U_{0.25, 1.50}$) | 16.0% | 2.5% | 44.2% | -- | -- |
| `Anchor-RR` $S_r^*$ [$U_{0.25, 1.00}$] (final $U_{0.25, 1.00}$) | **17.0%** | **7.5%** | **44.8%** | -- | -- |
| `Anchor-RR` $S_r^*$ [$U_{0.25, 1.50}$] (final $U_{0.25, 1.50}$, `v1.2.0`) | **17.0%** | 7.0% (+3.5 pp / +4.5 pp*) | 44.7% | **23.3%** (**+3.3 pp**) | **28.9%** (**+1.7 pp**) |
| *Oracle gold passages* | -- | -- | -- | *46.0%* | *58.5%* |

*\*Exact-Set EM improves `+3.5 pp` vs. true all-round $U_{0.25, 1.00}$ (`3.5% -> 7.0%`), `+4.5 pp` at matched final $U_{0.25, 1.50}$ (`2.5% -> 7.0%`), and `+4.0 pp` at matched final $U_{0.25, 1.00}$ (`3.5% -> 7.5%`).*

### 5. Empirical Negative Results and Boundaries

- **Zero-training readout adapters (`M0..M9`) dropped:** Ten read-only readout adapters over frozen `Scry2-4B` gained at most +0.35 pp (`NQ-dev`) and +0.53 pp (`MS MARCO-dev`) while adding +8.9 to +38.3 ms overhead across $d{=}20\text{--}100$ (measured at 400 W on the same GPU) and perturbing `Head 2` logits.
- **Sealed `MS MARCO` non-inferiority miss (`H2`):** `Scry2.1-4B` lifts frozen `Scry2-4B` by +4.1 pp (33.8% -> 37.8%) and clears non-inferiority against `Qwen3-Reranker-4B` (-1.0 pp), but trails `jina-reranker-v3.5` by -2.5 pp (CI [-3.76, -1.17]), failing `H2`'s -3.0 pp margin.
- **Sub-billion quantization boundary:** `Scry2.1-4B-W4W8` (2.48 GiB VRAM) passes all 12 mixed dev parity checks (<= 0.50 pp drop), whereas `Scry2.1-0.8B-W4W8` (0.50 GiB VRAM) drops 0.80 pp on `2Wiki-VarCard` ExSet and misses the 0.50 pp gate (serve `0.8B` in BF16 at 1.41 GiB for multi-hop accuracy).
- **Redundant top-layer link features (`zero-G`), BM25 anchor dilution, and `MuSiQue` Hop-1 ceilings:** Zeroing explicit $(G_{ij}, G_{ji})$ inside `LinkSetHead` shifts `MuSiQue-tune` ExSet by -0.16 pp (`d=20`) and 0.00 pp (`d=50`); multi-anchor splitting trades -8.7 pp on single-chain lexical BM25; and 3-round open-corpus `MuSiQue` 3-4-hop recall remains Hop-1 bounded at 16.2% (`BGE-M3`).

## Offline CPU Verification and Tests

```bash
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -e ".[dev,int4]"
CUDA_VISIBLE_DEVICES="" .venv/bin/python reproduce.py --cpu
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v
```

`reproduce.py --cpu` runs in ~6 seconds with no GPU or network access. It verifies SHA-256 digests for all 91 bundled files in [`artifacts/SHA256SUMS.json`](artifacts/SHA256SUMS.json), enforces four-holdout split disjointness, validates both [`PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json) (`1f01112a...`) and [`V21_PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/V21_PRE_UNSEAL_MANIFEST.json) (`9fc1a421...`) against their archived unseal receipts plus all 39 v2 and 26 v2.1 calibration JSONs (checkpoint weight digests are registered in the manifests for post-download verification), tests CPU invariants ($O(L)$ tail attention, 3-zone `M_bi`, `LinkSetHead` equivariance, $U_{1/4}$ anti-hedging, and float64 Clopper-Pearson bounds), and recomputes every Scry 2 (`H1..H10`, 10/10 PASS) and Scry 2.1 (`H1..H8`, 7/8 PASS) paired bootstrap confidence interval from bundled per-item outputs.

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`src/scry/`](src/scry/) | `ScryModel` (0.8B/4B), `cand_bi_fullattn`, `LinkSetHead` ($F_\beta$ and $U_{1/4}$), `calibration_profiles.json` routing, 4-holdout locks, v2/v2.1 pre-unseal verifiers, OOF Kish Clopper-Pearson calibration, `M0..M9` readout adapters, and Mixed W4/W8 GPTQ |
| [`scripts/`](scripts/) | GPU training (Scry 2 and Scry 2.1 progressive continuation), open-corpus bank building, closed/open and zero-train ablation evals, reader transfer, 4B layer probes, Mixed W4/W8 exporters, one-shot sealed holdout runners, and result bundlers |
| [`artifacts/`](artifacts/) | Split manifests (v1, v2, v2.1, SWE), calibration JSONs (`calibration/`, `calibration_v21/`), verbatim pre-unseal manifests and receipts (`pre_unseal/`), compressed per-item outputs (`v2_results/`, `v21_results/`), and [`SHA256SUMS.json`](artifacts/SHA256SUMS.json) |
| [`reproduce.py`](reproduce.py) | Standalone offline CPU verification and statistical recomputation script (`python3 reproduce.py --cpu`) |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, and programmatic table/figure generators |
| [`tests/`](tests/) | Unit tests covering 3-zone masks, `LinkSetHead` equivariance, $U_{1/4}$ anti-hedging, Clopper-Pearson bounds, 4-holdout locks, manifest tamper rejection, `ScryRouter` profiles, W4/W8 roundtrip, and CLI/path hygiene |
| [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) | End-to-end GPU reproduction for Scry 2 and Scry 2.1, sealed holdout unseal protocols, and PDF builds |

## Revision History

- **`v1.2.0`:** Added the generalized recall-weighted Bayes utility family $U_{\lambda, \beta}$, Anchor-Pinned Round-Robin multi-round merging (`Anchor-RR`), and the post-unseal zero-training `musique_dev_tune` open-corpus analysis (`+3.5 pp` end-to-end / `+4.5 pp` matched-decoder 3-4h Exact-Set EM and `+3.3 pp` frozen `Qwen3.5-4B` Reader EM on frozen `Scry2.1-0.8B` at `0.00 ms` overhead). All pre-registered sealed holdout tables remain frozen at their locked `v1.1.0` one-shot $U_{1/4}$ values. Default multi-round inference preset shipped in [`scry-router`](https://github.com/repne/scry-router).
- **`v1.1.0`:** Added Scry 2.1 unified single- and multi-hop routing ($U_{1/4}$, out-of-fold Kish Clopper-Pearson sufficiency calibration, progressive continuation, `v21_sealed_eval` one-shot holdout, 30K+ token scaling, and 2.48 GiB Mixed W4/W8 parity).
- **`v1.0.0`:** Initial Scry 2 multi-hop architecture (`cand_bi_fullattn`, `LinkSetHead`, 4B scaling, multi-anchor open-corpus search, `sealed_v2_2wiki_varcard` holdout, and frozen reader transfer).

## Citation and License

```bibtex
@misc{fiumano2026scry2,
  title        = {Scry 2: Zero-Decode Subset Routing for Single- and Multi-Hop Retrieval},
  author       = {Fiumano, Antonio},
  year         = {2026},
  howpublished = {Preprint and reproduction package}
}
```

Released under the [Apache License 2.0](LICENSE).
