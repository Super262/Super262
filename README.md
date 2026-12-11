# Fengwei Zhang

I design and build Oracle Database kernel features in C and C++, including transaction log processing, shared metadata for CDC (change data capture) startup, and incremental feeds to Amazon Redshift. I led the design of event-driven transaction log skipping in Oracle RAC (Real Application Clusters) with 800+ tenant databases, cutting benchmark CDC lag from 30 minutes to under 10 minutes.

I contribute to LLM (large language model) inference and AI infrastructure, focusing on paged attention, speculative decoding, GPU memory management, and caching for model weights and inference state.

## Selected open-source contributions

### KV cache and GPU memory

- **vLLM · AMD paged attention.** Reused the native AMD paged attention kernel to speed up decode for mixed BF16/FP8 KV (key-value) cache pages written by Triton. Median decode time fell from 65.69 to 4.12 ms/token versus upstream (Qwen2.5-7B-Instruct, one MI325X, 32K context, five single-request runs after warmup, first token excluded). [PR #70220](https://github.com/vllm-project/vllm/pull/70220)
- **vLLM · Memory budgeting for CUDA Graph capture.** Fixed CUDA Graph out-of-memory errors by reserving FlashInfer's all-reduce workspace before KV cache sizing. Qwen3-8B passed capture and generation at a 98% GPU memory budget on four RTX PRO 6000 Blackwell GPUs. [PR #68138](https://github.com/vllm-project/vllm/pull/68138)
- **LMCache · Prefix retention after prefetch.** Preserved KV cache prefixes under memory pressure with chunk-ordered LRU (least recently used) updates after prefetch. With four of eight objects retained in both runs, each of two groups kept two prefix chunks, up from zero. [PR #6551](https://github.com/LMCache/LMCache/pull/6551)
- **PyTorch · CUDA memory-pool propagation.** Fixed GPU allocations that went to the wrong CUDA memory pool in compiled subgraphs. Updated TorchInductor's Python lowering code to preserve the caller's pool. [PR #207433](https://github.com/pytorch/pytorch/pull/207433)

### Inference execution

- **SGLang · Speculative decoding state.** Fixed stale state in Qwen4 pipeline-parallel speculative decoding by indexing intermediate states by request. With Qwen3.8-Flash-Next-NVFP4 across four pipeline stages on four B200 GPUs, matched unfused GSM8K accuracy (97.5% on 1,319 questions) and increased output throughput by 4.2% over the initial fused patch at eight concurrent requests. [PR #51216](https://github.com/sgl-project/sglang/pull/51216)
- **SGLang · NVFP4 expert backend.** Designed and built an opt-in NVFP4 MoE (mixture of experts) backend to support inference on Blackwell SM12x GPUs. Used FlashInfer cuTile and 8,192-token chunks to limit workspace use. MiniMax-M3.1-Flash completed 512 requests across 32 cases on four RTX PRO 6000 Blackwell GPUs with no reported request errors. [PR #49795](https://github.com/sgl-project/sglang/pull/49795)
- **TensorRT-LLM · Sampling and context logits after prefix replay.** Fixed sampling and context logits during prefix replay by tracking replay lengths per request. On one B200, the initial fix cut max absolute context-logit error from 4.45 to zero (small, randomly initialized DeepSeek-V4.1). [PR #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)

### Model weights and cache storage

- **NVIDIA Dynamo · Reuse of streamed model weights.** Published streamed ModelExpress weights to the Hugging Face cache in Rust for reuse after shutdown. Across 14 tests, fresh processes loaded default-revision snapshots with zero IPv4/IPv6 network calls. [PR #19358](https://github.com/ai-dynamo/dynamo/pull/19358)
- **Mooncake · File offload under quota pressure.** Kept files awaiting registration out of quota eviction to prevent false file-per-key offload success. [PR #6238](https://github.com/kvcache-ai/Mooncake/pull/6238)
- **llama.cpp · Huge pages for cache saves.** Added opt-in Linux transparent huge pages to cut faults on checkpoint and prompt cache saves. Mean minor page faults per request fell from 257,743 to 4,688 (Qwen3.8-27B, one H100, 16 clients, 256 requests per setting). [PR #32758](https://github.com/ggml-org/llama.cpp/pull/32758)

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
