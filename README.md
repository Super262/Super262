# Fengwei Zhang

I design and build CDC (change data capture) features in the Oracle Database kernel using C and C++. My work includes coordinating transaction log readers across Oracle RAC (Real Application Clusters) and using performance profiling to guide optimizations such as parallel decryption.

I also contribute to LLM (large language model) inference and AI infrastructure, with a focus on GPU memory, caching, and decoding performance.

## Selected open-source contributions

### KV cache and GPU memory

- **vLLM · AMD paged attention.** Reused the native AMD paged attention kernel to speed up decode for mixed BF16/FP8 KV (key-value) cache pages written by Triton. Median decode time fell from 65.69 to 4.12 ms/token versus upstream (Qwen2.5-7B-Instruct, one MI325X, 32K context, five single-request runs after warmup, first token excluded). [PR #70220](https://github.com/vllm-project/vllm/pull/70220)
- **vLLM · Memory budgeting for CUDA Graph capture.** Fixed CUDA Graph out-of-memory errors by reserving FlashInfer's all-reduce workspace before KV cache sizing. Qwen3-8B passed capture and generation at a 98% GPU memory budget on four RTX PRO 6000 Blackwell GPUs. [PR #68138](https://github.com/vllm-project/vllm/pull/68138)
- **LMCache · Prefix retention after prefetch.** Preserved reusable prompt prefixes under eviction pressure by reordering LRU (least recently used) updates after KV cache prefetch. In a two-group test, prefix coverage rose from 0% to 50% with four entries retained in both runs. [PR #6551](https://github.com/LMCache/LMCache/pull/6551)
- **PyTorch · CUDA memory-pool propagation.** Fixed incorrect CUDA memory pool selection in lifted TorchInductor graphs by carrying the caller's pool metadata through lowering. On one RTX A6000, 23 tests passed and one multi-GPU test was skipped. [PR #207433](https://github.com/pytorch/pytorch/pull/207433)

### Inference execution

- **SGLang · Speculative decoding state.** Prevented stale commits in the Qwen4 pipeline-parallel speculative decoding path with request-indexed states. On four B200s with Qwen3.8-Flash-Next-NVFP4, matched unfused GSM8K accuracy (97.5%, 1,319 questions) and raised output throughput by 4.2% over the initial fused patch at eight concurrent requests. [PR #51216](https://github.com/sgl-project/sglang/pull/51216)
- **SGLang · NVFP4 expert backend.** Designed and built an opt-in NVFP4 MoE (mixture of experts) backend to support inference on Blackwell SM12x GPUs. Used FlashInfer cuTile and 8,192-token chunks to limit workspace use. MiniMax-M3.1-Flash completed 512 requests across 32 cases on four RTX PRO 6000 Blackwell GPUs with no reported request errors. [PR #49795](https://github.com/sgl-project/sglang/pull/49795)
- **TensorRT-LLM · Sampling and context logits after prefix replay.** Fixed sampling and context logits during prefix replay by tracking replay lengths per request. On one B200, the initial fix cut max absolute context-logit error from 4.45 to zero (small, randomly initialized DeepSeek-V4.1). [PR #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)

### Model weights and cache storage

- **NVIDIA Dynamo · Reuse of streamed model weights.** Published streamed ModelExpress weights to the Hugging Face cache in Rust for reuse after shutdown. Across 14 tests, fresh processes loaded default-revision snapshots with zero IPv4/IPv6 network calls. [PR #19358](https://github.com/ai-dynamo/dynamo/pull/19358)
- **Mooncake · File offload under quota pressure.** Prevented false success reports for file-per-key offloads by protecting newly written files from quota eviction until registration completed. All 168 CPU storage backend tests passed. [PR #6238](https://github.com/kvcache-ai/Mooncake/pull/6238)
- **llama.cpp · Huge pages for cache saves.** Added opt-in Linux transparent huge pages to cut faults on checkpoint and prompt cache saves. Mean minor page faults per request fell from 257,743 to 4,688 (Qwen3.8-27B, one H100, 16 clients, 256 requests per setting). [PR #32758](https://github.com/ggml-org/llama.cpp/pull/32758)

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
