# Scry

**Zero-Decode Prefill Control for Multi-Hop Retrieval**

[Paper (PDF, Latest Release)](../../releases/latest) · [Paper (LaTeX)](paper/main.tex) · [Reproduction Guide](docs/REPRODUCTION.md)

![Scry-0.8B speed-vs-recall comparison and open-corpus 2Wiki evaluation](paper/figures/readme_hero_sota.png)

## Overview

When a question requires piecing together two to four separate documents, standard RAG pipelines end up making an awkward tradeoff. Stuffing 20 to 50 retrieved passages straight into the answering LLM slows down prefill and buries relevant facts in distractors. Having an LLM generate follow-up search queries or passage IDs token by token avoids long contexts, but spends 70–180 ms of serial decoding on every hop, and small models frequently emit broken queries.

This repository comes out of two empirical observations about what happens during the initial reading pass (*prefill*):

1. **Prefill attention already surfaces multi-hop links before any token is generated.** Across frozen models from 0.8B to 9B, query-to-passage attention exposes missing bridge entities and context sufficiency in a single forward pass. In hybrid 3:1 Gated DeltaNet / Full-Attention models (Qwen3.5), verbatim look-back lives entirely inside the 25% full-attention layers; masking their document KV cache drops open-book QA straight to the closed-book floor (3.6–4.0% EM), even with all recurrent states intact.
2. **Frozen prefill reading hits a hard ceiling.** Left frozen, a 0.8B reader lags behind a standard dense bi-encoder, a 4B reader barely ties plain context stuffing, and scaling frozen reading to 9B flattens out as autoregressive query generation catches up.

**Scry** breaks past that ceiling by moving retrieval control out of the answering LLM into a dedicated 0.8B prefill controller (`Scry-0.8B`, 533 MiB in mixed W4/W8 GPTQ). Trained end-to-end on MuSiQue with repeated-query framing and exact $O(L)$ tail-attention readouts over the six full-attention layers, Scry makes three decisions in a single ~19 ms pass with zero generated tokens: selecting a linked subset of passages (Head 1), estimating whether another retrieval hop is needed (Head 2), and scoring bridge tokens for a second search round (Head 3).

Unlike pairwise or candidate-isolated rerankers, Scry keeps cross-passage attention open across candidates: masking cross-passage edges inside those six full-attention layers drops 3–4-hop MuSiQue recall by 15.5 pp and zero-shot 2Wiki recall by 25.1 pp. And because Scry outputs plain passage indices and search terms rather than altering hidden states, a single checkpoint drops seamlessly in front of any frozen local or API model without touching answerer weights.

## Why a Prefill Sidecar?

In a typical RAG pipeline over internal docs, medical/legal records, a codebase, or web search, first-stage retrieval grabs 20 to 50 candidate chunks. Single-hop queries only need one chunk. Multi-hop queries need **Chunk A** (*"Inception was directed by Christopher Nolan"*) just to identify **Chunk B** (*"Christopher Nolan was born in London"*), and Chunk B often misses the initial top-20 results altogether.

Standard RAG setups handle this poorly:
- **Context stuffing (dumping all 50 chunks into the reader LLM)** burns API tokens, inflates prefill latency, and hurts accuracy when 2 useful chunks sit inside 48 distractors.
- **Agentic search loops** decode follow-up queries or reflection traces token by token, adding hundreds of milliseconds (or seconds) per hop because autoregressive decoding is memory-bandwidth-bound.
- **Pairwise cross-encoders** score each chunk independently against the user query, discarding the paragraph about Nolan's birthplace because it never mentions *Inception*.

Scry exploits the gap between parallel prefill and serial decoding. Running as a ~533 MiB local sidecar ahead of any frozen local model (Llama, Qwen, Mistral) or commercial API (OpenAI, Anthropic, Gemini), Scry reads 20–50 retrieved chunks together in **~19 ms** with zero generated tokens:
1. **Selects the 2–4 mutually linked chunks**, trimming ~90% of prompt noise before the downstream LLM reads or bills for it.
2. **Flags whether a hop is still missing**, so single-hop queries return immediately instead of firing redundant searches.
3. **Extracts next-hop search terms directly from attention scores** (e.g., pulling *"Christopher Nolan"* from Chunk A to fetch Chunk B), completing a full two-round BM25 search loop in **~41 ms**.

Across five frozen reader LLMs, that gives **2.1–3.3x faster single-query responses**, **~10x smaller prompts**, and **+4.7 to +24.5 pp higher Exact Match** on multi-hop queries without modifying the reader.

### Where It Fits in Production

We benchmark on Wikipedia QA and code datasets because they have clean multi-hop ground truth, but in practice a 533 MiB / ~20 ms prefill sidecar is mostly useful wherever retrieved snippets only make sense together:

- **Pre-filtering before paid frontier APIs:** Trim 50 fetched web pages or RAG chunks down to the 3–4 linked ones locally in 20 ms before paying per-token API rates, or follow entity chains across two search rounds in ~41 ms instead of waiting seconds for an agent loop to decode follow-up queries.
- **Schema & tool routing (Text-to-SQL / MCP):** Pick out joinable table DDLs or connected API/MCP tool schemas instead of stuffing dozens of unrelated definitions into context, while flagging missing foreign-key tables for a second lookup.
- **Incident triage & multi-record review:** Link a timeout alert to a downstream DB error and a recent deploy diff (pulling out the service name or error code for the next log query), or gate compliance/clinical answers via Head 2 when required supporting records are missing.
- **Multi-file code navigation:** Single-file bug matching gets no lift from cross-chunk attention (see Limitations below), whereas chasing *caller → callee → type definition* chains across files and naming the missing symbol to fetch next fits Scry's inductive bias directly.

## Quickstart

```python
from huggingface_hub import snapshot_download
from scry import ScryRouter

ckpt_dir = snapshot_download("repne/scry-0.8b-omni-w4w8", revision="v1.0.0")
router = ScryRouter.from_pretrained(ckpt_dir, quantization="auto", mode="fast", device="cuda")

out = router.route(
    question="Where was the director of the film 'Inception' born?",
    candidates=retrieved_passages,      # list of 20-50 passage strings
    operating_point="always_escalate",  # or "id_tau_stop" / "bayes_prior_pi025" for high-latency search
)
selected_passages = out["selected_texts"]
if not out["stop_search"]:
    turn2_query_terms = out["bridge_terms"]
```

Every checkpoint supports two inference modes without retraining:
- **`mode="fast"` (`bs=1`):** 18.6–19.5 ms per 20-passage pass (41.2 ms for a full two-round BM25 search loop). Best for rank-ordered pools in iterative retrieval.
- **`mode="order_invariant"` (`bs=2` bidirectional):** 31.3–31.8 ms at 20 passages. Runs forward and reversed candidate orders in one batch of 2 and averages aligned scores, cutting directional order bias to 0.5–1.3 pp on unordered pools.

## Main Results

### 1. Single-Round Multi-Hop Selection (20-Passage Pools)

Stage-1 `Scry-0.8B` and matched controls (`Pairwise-CE-0.8B` and `Decoded-SFT-0.8B`) are trained on the exact same MuSiQue-train batch schedules, then evaluated in-domain on MuSiQue-dev and zero-shot on 2WikiMultihopQA and HotpotQA.

| Controller | MuSiQue All (%) | MuSiQue 3–4h (%) | MuSiQue 4B / 9B EM | 2Wiki ZS (%) | 2Wiki 4B / 9B EM | Hotpot ZS (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-reranker-v2-m3` (0.6B) | 26.2 | 14.8 | 34.0 / 36.9 | 25.3 | 21.9 / 24.6 | 71.6 | 14.8 |
| `jina-reranker-v3` (0.6B, listwise) | 33.4 | 20.3 | 34.6 / 38.2 | 37.3 | 28.0 / 30.6 | 74.2 | 21.5 |
| Frozen Qwen3.5-4B (`B2`) | 35.2 | 23.9 | 34.8 / 38.4 | 37.9 | 28.9 / 31.3 | 56.0 | 67.3 |
| Zero-Shot Decoded Listwise 4B | 43.6 | 29.1 | 37.1 / 41.7 | 71.7 | 36.1 / 41.2 | 70.0 | 180.4 |
| `stuff_top20` (no routing) | -- | -- | 37.7 / 42.9 | -- | 28.8 / 33.4 | -- | -- |
| `Pairwise-CE-0.8B` (3-seed, matched) | 47.8 | 37.9 | 33.3 / 36.2 | 35.5 | 22.9 / 24.4 | 59.5 | 33.1 |
| `Decoded-SFT-0.8B` (Seed 42, matched) | 55.6 | 42.0 | 40.0 / 43.2 | 65.0 | 32.2 / 34.1 | 63.2 | 178.6 / 70.0 |
| **`Scry-0.8B` qrepeat (`bs=1`, 3-seed)** | **66.1** | **55.5** | **42.2 / 45.7** | **80.2** | **40.2 / 45.1** | **81.1** | **19.1** |
| **`Scry-0.8B` qrepeat (`bidir`, 3-seed)** | **68.7** | **58.6** | **42.7 / 46.2** | **84.6** | **41.3 / 45.9** | **84.2** | **31.3** |
| `Scry-0.8B-Omni` (Seed 42, QA+Code, `bs=1`) | 67.3 | 56.6 | 42.8 / 46.5 | 79.1 | 41.1 / 44.7 | 81.2 | 18.6 |

Recall columns above use fixed cardinality $k = |Y^+|$ for apples-to-apples ranking comparison; Table 1 (Panel B) in the paper also reports dynamic-threshold Passage F1 and Exact-Set EM without knowing $|Y^+|$.

### 2. Transfer Across Five Frozen Answering LLMs

Placing a single `Scry-0.8B` checkpoint in front of five frozen answerers (4B to 35B MoE) compresses 50-passage MuSiQue prompts by 10.1x (12.3x on passage tokens alone), speeds up single-query end-to-end inference by 2.1x–3.3x (4.3x–7.5x under batched serving), and improves Exact Match across every model.

| Frozen Answerer | MuSiQue `d=50` Stuffed EM | MuSiQue `d=50` + Scry EM | Gain (pp) | Prompt Compression (Total / Passage) | Single-Query Speedup | 398.5K 2Wiki BM25 (`top20` → Scry) EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-4B | 31.4 | **38.4** | +7.0 | 10.1x / 12.3x | 2.12x | 12.4 → **33.4** (+21.0) |
| Mistral-7B-v0.3 | 13.4 | **23.4** | +10.0 | 10.1x / 12.3x | 3.29x | 9.7 → **29.7** (+20.0) |
| Llama-3.1-8B | 21.8 | **35.7** | +13.9 | 10.1x / 12.3x | 2.87x | 12.5 → **37.0** (+24.5) |
| Qwen3.5-9B | 34.9 | **41.4** | +6.5 | 10.1x / 12.3x | 3.03x | 14.5 → **38.2** (+23.7) |
| Qwen4-35B-A3B MoE | 42.8 | **47.5** | +4.7 | 10.1x / 12.3x | 2.46x | 22.3 → **42.5** (+20.2) |

### 3. Open-Corpus Two-Round Search, Quantization, and Limitations

- **Held-out open-corpus evaluation (2,643 questions, 398.5K-passage 2Wiki corpus):** Running two zero-decode passes with BM25 in 41.2 ms total, `Scry-0.8B-Omni` reaches **74.1% Chain Recall** and **38.8% EM** with Qwen3.5-4B (42.0% with 9B, 38.5% with Llama-3.1-8B) while shrinking answerer prompts 3.7x versus 20-passage stuffing. That improves over our frozen 4B attention probe by +28.7 pp recall (+13.4 pp EM), single-round `jina-reranker-v3` by +53.2 pp recall (+25.1 pp EM), and two-round PRF `jina-reranker-v3` (56.3 ms) by +32.2 pp recall.
- **Mixed W4/W8 GPTQ quantization (532.9 MiB resident, 21.0 ms at 20 passages):** Quantizing MLPs and embeddings to 4-bit, value/output projections to 8-bit, and keeping the 57 MiB full-attention Q/K routing projections in BF16 cuts memory 2.7x without `bitsandbytes`, tracking BF16 within 0.57 pp recall and 0.45 pp downstream EM on the held-out test split.
- **Where Scry does not help:**
  - *Fast local indices vs. early stopping:* Head 2 is well calibrated out-of-domain (0.93–0.94 AUROC on 2Wiki) and beats random escalation by 9–10 pp at a 50% query budget, making it useful when queries mix 1-hop and multi-hop traffic or hit a slow remote search API. On purely 2-hop queries over fast in-RAM BM25 (2.2 ms), however, skipping the second round saves only ~10 ms while giving up 14.5 pp recall, so `always_escalate` is the better default.
  - *Single-hop and zero-shot code retrieval:* Because Scry's inductive bias is cross-passage multi-hop linking, it merely ties a matched pairwise cross-encoder on 1-hop `RepoBench-R` (52.2% vs. 52.6% Top-1) and trails `jina-reranker-v3` (-23.7 pp) and `bge-m3` (-8.0 pp) on zero-shot 500-token `SWE-bench_Lite` hunk localization. Full fine-tuning also degrades the base model's zero-shot omission/contradiction probing accuracy (Section 6 of the paper).

## Verification & Pretrained Weights

### Offline CPU Audit & Tests (< 15 s, No GPU)

```bash
pip install -e ".[dev]"
python3 reproduce.py --cpu
pytest -v
```

`reproduce.py --cpu` checks artifact checksums in [`artifacts/SHA256SUMS.json`](artifacts/SHA256SUMS.json), verifies dataset split disjointness, runs FP32 exactness checks for the Gated DeltaNet backward adjoint and $O(L)$ tail attention, and recomputes the paper's tables, calibration metrics, and confidence intervals from bundled per-item outputs.

### Checkpoints (Hugging Face, `v1.0.0`)

| Checkpoint | Hugging Face Repo (`v1.0.0`) | Commit SHA | Memory Footprint |
| :--- | :--- | :--- | :--- |
| BF16 | [`repne/scry-0.8b-omni`](https://huggingface.co/repne/scry-0.8b-omni) | `f9e83366b2e33154bf59a3c8a3cd37bc7d77f5b9` | 1,436.2 MiB resident |
| GPTQ Mixed W4/W8 | [`repne/scry-0.8b-omni-w4w8`](https://huggingface.co/repne/scry-0.8b-omni-w4w8) | `a59f133a95231720ebff85612749cb4fbaaab3ef` | 532.9 MiB resident (538.0 MiB CUDA) |

End-to-end GPU training and evaluation commands, environment variables, and LaTeX build instructions are in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`src/scry/`](src/scry/) | `ScryRouter` inference SDK, `ScryModel` and $O(L)$ tail attention, training, evaluation, statistics, and frozen-model probes |
| [`scripts/`](scripts/) | GPU training, evaluation, GPTQ quantization export, and frozen-model experiment runners |
| [`artifacts/`](artifacts/) | Split manifests, frozen probe weights, evaluation outputs, and [`SHA256SUMS.json`](artifacts/SHA256SUMS.json) |
| [`reproduce.py`](reproduce.py) | Standalone CPU verification script (`python3 reproduce.py --cpu`) |
| [`paper/`](paper/) | LaTeX source (`main.tex`), `references.bib`, and table/figure generators |
| [`tests/`](tests/) | Unit tests for model heads, tail attention, GDN adjoint, split hygiene, quantization, and CLI entrypoints |
| [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) | Full GPU reproduction and PDF build instructions |

## Citation & License

```bibtex
@article{fiumano2026scry,
  title   = {Scry: Zero-Decode Prefill Control for Multi-Hop Retrieval},
  author  = {Fiumano, Antonio},
  year    = {2026},
  note    = {Preprint and reproduction package}
}
```

Released under the [Apache License 2.0](LICENSE).
