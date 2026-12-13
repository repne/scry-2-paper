# Scry 2

**Zero-Decode Subset Routing for Multi-Hop Retrieval**

[Paper (PDF, Latest Release)](../../releases/latest) · [Paper (LaTeX)](paper/main.tex) · [Reproduction Guide](docs/REPRODUCTION.md) · [Scry Paper](https://github.com/repne/scry-paper)

![Scry 2 deep-pool recall, 2026 reranker head-to-head, and frozen LLM sidecar routing](paper/figures/readme_hero_v2.png)

## Overview

When a question requires piecing together three or four separate chunks buried inside 50 to 100 first-stage search results, standard RAG pipelines end up choosing between bad options. Dumping all 50 chunks straight into the reader LLM burns ~6,500 prompt tokens, adds over a second of prefill latency even on a 600 W workstation GPU, and hurts answer accuracy as 46-48 distractors drown out the bridge facts. Pairwise and block-diagonal rerankers score each chunk in isolation, so they regularly throw away an intermediate hop whenever it shares no surface words with the user's original question. Agentic search loops avoid long contexts, but pay seconds of serial token generation per hop.

In [Scry](https://github.com/repne/scry-paper), we moved retrieval control into a dedicated 0.8B hybrid Gated DeltaNet / Full-Attention prefill sidecar that reads a candidate pool in ~20 ms and emits passage scores, a stop signal, and next-hop search terms without decoding a single token. Pushing that controller onto deeper 50–100-chunk pools, three- and four-hop chains, and two-branch comparison questions exposed where causal single-pass reading breaks down:
- **Order lottery under causal attention:** Because earlier chunks could not attend to chunks placed later in the prompt, flipping passage order swung single-pass recall by 12 pp on 2Wiki, and most shuffled 3- and 4-hop training pools hid prerequisite hops behind dependent ones.
- **Cutting subsets when hop count is unknown:** Even when all gold hops landed inside the top 8 ranked chunks (~88% of 3-4-hop MuSiQue pools), slicing with a single scalar score cutoff struggled to separate true intermediate bridges from high-overlap distractors.
- **Parallel branches and deep pools:** Merging extracted bridge terms into one query stalled on two-branch comparison questions, and 0.8B capacity degraded sharply once pools grew from 20 to 50 chunks.

**Scry 2** fixes these issues while staying a single-pass, zero-decode sidecar (`Scry2-0.8B` at 25 ms, or `Scry2-4B` in 2.48 GiB VRAM under Mixed W4/W8 GPTQ):
1. **Candidate-bidirectional Full-Attention (`cand_bi_fullattn`)** unmasks cross-passage attention inside the 25% Full-Attention layers while leaving all 75% Gated DeltaNet recurrent kernels causal. Single-pass order sensitivity drops below 1 pp, and `Scry2-4B` at 50 passages (65.5%) beats every external 2025–2026 reranker we tested at 20 passages (<= 49.4%).
2. **Combinatorial top-8 subset decoding (`LinkSetHead`)** scores all 162 non-empty subsets of size 1..4 over the top 8 chunks under Bayes-$F_1$ or Bayes-$F_2$ utility (~2 ms overhead) instead of slicing marginal scores one passage at a time.
3. **Multi-anchor frontier expansion** splits second-round search across active anchors while excluding previously queried terms, recovering parallel branches on two-branch `bridge_comparison` questions over 397K-passage open corpora under a 20-chunk active pool cap.

Dropped in front of frozen `Qwen4-35B-A3B` or `Llama-3.1-8B-Instruct` on 50-chunk pools without touching reader weights, `Scry2-4B` trims prompts by **11.3x** (6,495 -> 574 tokens), lifts Exact Match by **+13.4 pp** on `Qwen4-35B` and **+21.9 pp** on `Llama-3.1-8B` (closing 71-83% of the gap to oracle gold passages), and speeds up single-query responses **1.75x** at d=50 (**2.27x** at d=100); `Scry2-0.8B` pushes end-to-end speedups to **2.40x–3.82x** while lifting EM by **+9.1 pp** (35B) and **+16.5 pp** (8B).

<p align="center">
  <img src="paper/figures/readme_pipeline_and_proof.png" width="84%" alt="Deep-pool recall, 397K open-corpus exact-set, and Qwen4-35B-A3B end-to-end speedup">
</p>

## Quickstart and Pretrained Checkpoints

| Checkpoint | Hugging Face Repo | Commit SHA | Precision / Footprint | Solo d=20 / d=50 (600 W) |
| :--- | :--- | :--- | :---: | :---: |
| **`Scry2-0.8B`** | [`repne/Scry2-0.8B`](https://huggingface.co/repne/Scry2-0.8B) | `8a687a3bfb6e968403e7f9c0e37ef6f868cb9680` | BF16 (~1.5 GiB) | 25.0 ms / 64.3 ms |
| **`Scry2-4B`** | [`repne/Scry2-4B`](https://huggingface.co/repne/Scry2-4B) | `b7fe7a911e1e2fd8c6438941c2d679c15545b946` | BF16 (7.85 GiB) | 79.4 ms / 229.6 ms |
| **`Scry2-4B-W4W8`** | [`repne/Scry2-4B-W4W8`](https://huggingface.co/repne/Scry2-4B-W4W8) | `fe484971ce9747d5d7bea207339bedf09e133bc4` | Mixed W4/W8 GPTQ (2.48 GiB VRAM) | 82.1 ms / -- |

```python
from huggingface_hub import snapshot_download
from scry.models import ScryModel

ckpt_dir = snapshot_download("repne/Scry2-4B-W4W8")  # or "repne/Scry2-4B" / "repne/Scry2-0.8B"
model = ScryModel.from_pretrained(ckpt_dir, device="cuda")

pred = model.predict_pool(
    question="Where was the director of the film 'Inception' born?",
    candidates=retrieved_passages,  # list of 20-100 passage strings
)
selected_for_exact_set = pred["set_selected_f1"]   # Bayes-F1 in-domain exact-set (use set_selected_f2 under OOD hop-prior shift)
selected_for_reader    = pred["set_selected_f2"]   # Bayes-F2 subset indices (downstream LLM routing & closed-pool OOD exact-set)
```

## Main Results

### 1. Closed-Pool 2x2 Matrix and External Reranker Comparison

All thresholds, temperatures, and cardinality biases are calibrated on `MuSiQue-tune` (N=1,208) with no fitting on `MuSiQue-eval` (N=1,209) or 2Wiki (N=1,000 standard + N=1,000 variable-cardinality {2, 4}). Bold indicates column best (lowest for `|Fwd-Rev|` and latency); `--` indicates directional gap not run on `ReasonRank-7B` due to CoT decode cost. Latencies are solo `bs=1` medians at 600 W.

| Controller | MSQ d=20 3-4h (%) | MSQ d=20 Exact-Set (%) | MSQ d=50 3-4h (%) | 2Wiki OOD (%) | 2Wiki \|Fwd-Rev\| (pp) | VarCard OOD Exact-Set (`bayes_f1` / `tau_f1`) | Solo d=20 / d=50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Scry2-4B` (3-seed) | **78.0** | **75.0** | **65.5** | **95.2** | 0.1 | 78.0 / **89.2** | 79.4 / 229.6 |
| `Scry-4B` (3-seed, matched sched) | 72.3 | 65.1 | 57.7 | 91.1 | 5.3 | 69.6 | 71.7 / 202.5 |
| `Scry2-0.8B` (3-seed) | 66.3 | 64.0 | 48.7 | 90.8 | 0.9 | **82.5** / 88.0 | 25.0 / 64.3 |
| `Scry-0.8B` (3-seed, matched sched) | 57.3 | 51.0 | 39.7 | 81.7 | 8.3 | 70.2 | 20.8 / 49.0 |
| `Scry-0.8B` (3-seed, orig. sched) | 56.3 | 50.2 | 36.9 | 80.2 | 11.9 | 64.8 | 20.8 / 49.0 |
| `Ensemble-0.8B` (Seed 42, K=3/4/4) | 68.8 | 66.5 | 51.3 | 92.3 | 0.3 | 81.0 / 85.4 | 77.7 / 261.4 |
| `QRRanker-4B` (25L, EMNLP 2026) | 49.4 | 44.4 | 26.6 | 76.0 | 5.8 | 48.0 | 57.3 / 166.4 |
| `jina-reranker-v3.5` (0.6B, 2026) | 20.8 | 20.8 | 10.1 | 36.4 | 28.2 | 41.1 | 32.3 / 117.0 |
| `jina-reranker-v3` (0.6B) | 18.4 | 20.9 | 12.2 | 37.3 | 30.7 | 42.6 | 23.6 / 63.1 |
| `Qwen3-Reranker-4B` (pairwise) | 15.6 | 16.0 | 8.2 | 22.0 | **0.0** | 20.9 | 220.8 / 559.9 |
| `bge-reranker-v2-m3` (0.6B) | 14.8 | 15.8 | 7.4 | 25.2 | **0.0** | 28.8 | **15.6 / 44.2** |
| `BlockRank-7B` (L20 readout, NeurIPS 2025) | 6.3 | 12.4 | 1.9 | 15.5 | 0.2 | 32.3 | 129.5 / 439.9 |
| `ReasonRank-7B` (CoT, ACL 2026) | 26.9 | 31.1 | 21.0* | 76.2 | -- | 43.4 | 6.5 s / 35.4 s |

*\*`ReasonRank-7B` at d=50 evaluated on an N=200 panel (100 2-hop + 100 3-hop, reusing the tune d=20 threshold; 0.0% Exact-Set). Truncating Seed-42 `Scry2-4B` to 24 layers (`Scry2-4B-24L`, no backbone retraining; `LinkSetHead` bypassed) runs in 60.6 / 162.5 ms while retaining 81.2% overall (77.0% 3-4-hop) at d=20 and 66.6% 3-4-hop recall at d=50 on `MuSiQue-eval` (vs. 82.0% / 77.7% and 66.9% for matched Seed-42 32L).*

### 2. Frozen Reader Transfer and End-to-End Speedup (d=50 and d=100)

Bold indicates best non-oracle router in each column. End-to-end speedups sum per-item separately measured solo BF16 router and solo reader timings (`N=200` stratified panel); `--` indicates policies not run on `Llama-3.1-8B` or the E2E latency panel.

| Routing Policy (`MuSiQue-eval` d=50, N=1,209) | Mean k | Prompt Tokens (Comp.) | `Qwen4-35B-A3B` EM (All / 3-4h) | `Llama-3.1-8B` EM (All / 3-4h) | 35B Single-Query E2E Speedup (d=50 / d=100) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `stuff_top50` (no routing) | 50.00 | 6,495 (1.0x) | 40.1 / 35.0 | 21.6 / 18.4 | 1.00x / 1.00x |
| `jina-reranker-v3.5` (top-4) | 4.00 | 733 (8.9x) | 33.4 / 26.2 | 25.2 / 21.3 | -- |
| `QRRanker-4B` (top-4) | 4.00 | 720 (9.0x) | 44.4 / 36.5 | 32.8 / 29.5 | 1.92x / 2.69x |
| `Scry-0.8B` (orig. sched, 3-seed) | 3.75 | 684 (9.5x) | 45.4 / 36.7 | 34.9 / 29.1 | -- |
| `Scry2-0.8B` (`LinkSet bayes_f2`, 3-seed) | 3.19 | 595 (10.9x) | 49.2 / 40.8 | 38.0 / 33.0 | **2.40x / 3.82x** |
| `Scry-4B` (3-seed) | 3.75 | 676 (9.6x) | 49.7 / 43.9 | 39.3 / 36.5 | 1.80x / 2.50x |
| `Scry2-4B` (top-4, 3-seed) | 4.00 | 714 (9.1x) | 50.6 / 45.3 | 39.9 / 38.5 | -- |
| `Scry2-4B` (marginal `tau_f1`, 3-seed) | **2.67** | **515 (12.6x)** | 51.9 / 44.0 | -- | -- |
| `Scry2-4B` (`LinkSet bayes_f1`, 3-seed) | **2.67** | **515 (12.6x)** | 53.1 / 45.9 | 42.4 / 37.5 | -- |
| `Scry2-4B` (`LinkSet bayes_f2`, 3-seed) | 3.02 | 574 (11.3x) | **53.5 / 46.9** | **43.5 / 39.3** | 1.75x / 2.27x |
| Oracle gold passages | 2.65 | 515 (12.6x) | 59.1 / 51.8 | 47.8 / 43.6 | -- |

<p align="center">
  <img src="paper/figures/readme_cliff_and_quadrant.png" width="84%" alt="Pool-depth recall scaling from 20 to 50 passages and Qwen4-35B-A3B end-to-end latency versus exact match">
</p>

### 3. One-Shot Confirmatory Holdout (`sealed_v2_2wiki_varcard`, N = 3,000, 10/10 Passed)

Evaluated once on `sealed_v2_2wiki_varcard` (1,500 `|Y+|=2` + 1,500 `|Y+|=4`, SHA-256 `ebc2ae33b48c...`) under the operating points locked in [`PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json) (`1f01112a...`) with zero `2Wiki` training or calibration (`Scry2-4B` closed `tau_f1`: **90.5%**, `bayes_f2`: **90.6%**, known-$k$ recall: **97.9%**; `BGE-M3` `T=2` pool ceiling: **84.9%**):

| ID | Endpoint (N = 3,000) | `Scry2-4B` (Locked Policy) | Comparator (Locked Policy) | $\Delta$ (pp) | 95% Paired Bootstrap CI | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `H1` | Closed d=20 Exact-Set EM | **80.2%** (`bayes_f1`) | `Scry-4B`: 71.0% (`tau_f1`) | **+9.2** | [+8.1, +10.3] | **PASS** |
| `H2` | Closed d=20 Exact-Set EM | **80.2%** (`bayes_f1`) | `Scry2-4B CountHead`: 64.0% | **+16.2** | [+15.1, +17.2] | **PASS** |
| `H3` | Closed d=20 Exact-Set EM | **80.2%** (`bayes_f1`) | `QRRanker-4B`: 47.3% | **+32.9** | [+31.0, +34.8] | **PASS** |
| `H4` | Closed d=20 Exact-Set EM | **80.2%** (`bayes_f1`) | `jina-reranker-v3.5`: 40.9% | **+39.3** | [+37.7, +40.9] | **PASS** |
| `H5` | Open-Corpus BGE-M3 T=2 Ex | **64.6%** (`tau_f1`) | `Scry-4B`: 61.0% (`tau_f1`) | **+3.6** | [+2.5, +4.6] | **PASS** |
| `H6` | Open-Corpus BGE-M3 T=2 Ex | **64.6%** (`tau_f1`) | `QRRanker-4B`: 31.8% | **+32.8** | [+31.2, +34.3] | **PASS** |
| `H7` | Open-Corpus BGE-M3 T=2 Ex | **64.6%** (`tau_f1`) | `jina-reranker-v3.5`: 43.8% | **+20.8** | [+19.4, +22.2] | **PASS** |
| `H8` | Open-Corpus BGE-M3 T=2 Ex | **64.6%** (`tau_f1`) | `jina-v3.5` (`Scry2-4B` S42 pools): 44.2% | **+20.4** | [+18.9, +21.8] | **PASS** |
| `H9` | Open-Corpus BGE-M3 T=2 Rec | **70.2%** (`bayes_f2`) | `QRRanker-4B`: 49.9% (top-4) | **+20.3** | [+19.0, +21.6] | **PASS** |
| `H10` | Open-Corpus BGE-M3 T=2 Rec | **70.2%** (`bayes_f2`) | `jina-reranker-v3.5`: 49.3% (top-4) | **+20.9** | [+19.6, +22.1] | **PASS** |

### 4. Negative Results and Scope Boundaries

- **Post-training link-feature knock-out (`zero-G`).** Zeroing out explicit top-2-layer attention dot products $(G_{ij}, G_{ji})$ inside `LinkSetHead` at inference changes MuSiQue Exact-Set EM by -0.16 pp at d=20 and 0.00 pp at d=50. Once bidirectional candidate Full-Attention is trained end-to-end, cross-passage links are already encoded in the pooled final-layer vectors $u_{1:8}$.
- **Cardinality-prior shift under `bayes_f1`.** `set_card_bias` is fit within [-6, +6] on `MuSiQue-tune` (16.7% 4-hop pools; `set_card_bias[4]` hits +6.0 on 2 of 3 4B and 2 of 3 0.8B seeds). Under `2Wiki-VarCard`'s 50.0% 4-passage rate, `Scry2-4B` `bayes_f1` (78.0% dev; 80.2% sealed N=3,000) under-selects 4-passage subsets, trailing its own marginal `tau_f1` (89.2% dev; 90.5% sealed) and `Scry2-0.8B` (82.5% dev; 84.3% sealed).
- **Multi-anchor splitting vs. single-chain lexical BM25.** Splitting 16 Turn-2 slots across two anchors lifts two-branch VarCard (65.7% Exact-Set / 85.2% ceiling on BGE-M3) and single-chain 2Wiki dense BGE-M3 (81.7% top-4 / 87.6% ceiling), but trails `Scry-0.8B`'s unsplit 16-slot query on single-chain lexical BM25 (62.6% vs. 71.3%).
- **Open-corpus 3-4-hop MuSiQue index ceiling.** Three rounds over the 102K-passage MuSiQue bank reach 16.2% (BGE-M3) and 8.9% (BM25) top-4 3-4-hop chain recall (<0.8 pp additional gain at T=4), bounded by first-stage Hop-1 misses.

## Offline CPU Verification and Tests

```bash
uv venv --python 3.12 --seed .venv
.venv/bin/pip install -e ".[dev,int4]"
.venv/bin/python reproduce.py --cpu
.venv/bin/pytest -v
```

`reproduce.py --cpu` verifies SHA-256 digests for all 65 files in [`artifacts/SHA256SUMS.json`](artifacts/SHA256SUMS.json), checks split disjointness, and validates [`artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json`](artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json) (`1f01112a...`) against [`v2_unseal_receipt.json`](artifacts/pre_unseal/v2_unseal_receipt.json) along with all 39 bundled Scry and ensemble calibration JSONs. It then runs CPU PyTorch checks for $O(L)$ sentinel tail attention, contiguous 3-zone `M_bi` masking, and `LinkSetHead` permutation equivariance, and recomputes all closed-pool, single-factor 0.8B ablation, open-corpus, SQuAD reader EM, quantization parity, and `H1..H10` 10,000-draw paired bootstrap confidence intervals (N=3,000) from the bundled per-item outputs.

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`src/scry/`](src/scry/) | `ScryModel` (0.8B and 4B), 3-zone `cand_bi_fullattn`, `LinkSetHead`, multi-permutation ensemble, holdout split guards, pre-unseal manifest verifier, external reranker wrappers, and Mixed W4/W8 GPTQ |
| [`scripts/`](scripts/) | GPU training, open-corpus bank construction, closed/open evaluation, frozen reader transfer, 4B layer-localization and truncation probe, Mixed W4/W8 export, one-shot sealed holdout runner, and columnar result bundler |
| [`artifacts/`](artifacts/) | Split manifests, `MuSiQue-tune` calibration JSONs, verbatim `PRE_UNSEAL_MANIFEST.json` & `v2_unseal_receipt.json`, compressed per-item outputs, and [`SHA256SUMS.json`](artifacts/SHA256SUMS.json) |
| [`reproduce.py`](reproduce.py) | Standalone offline CPU audit and statistical recomputation script (`python3 reproduce.py --cpu`) |
| [`paper/`](paper/) | LaTeX manuscript (`main.tex`), `references.bib`, `Makefile`, and table/figure generators |
| [`tests/`](tests/) | Unit tests for 3-zone attention masks, `LinkSetHead` equivariance, holdout locks, pre-unseal tamper rejection, paired 3-seed CIs, W4/W8 roundtrip, and CLI/path checks |
| [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) | End-to-end GPU reproduction, holdout unseal protocol, and PDF build instructions |

## Citation and License

```bibtex
@misc{fiumano2026scry2,
  title        = {Scry 2: Zero-Decode Subset Routing for Multi-Hop Retrieval},
  author       = {Fiumano, Antonio},
  year         = {2026},
  howpublished = {Preprint and reproduction package}
}
```

Released under the [Apache License 2.0](LICENSE).
