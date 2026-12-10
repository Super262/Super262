# Fengwei Zhang

I design and build CDC (change data capture) features in the Oracle Database kernel using C and C++. My work includes coordinating transaction log readers across Oracle RAC (Real Application Clusters) and using performance profiling to guide optimizations such as parallel decryption.

I also contribute to LLM (large language model) inference and AI infrastructure, with a focus on GPU memory, caching, and decoding performance.

## Selected open-source contributions

### KV cache and GPU memory

- **vLLM · AMD paged attention.** Restored native AMD paged attention for mixed BF16/FP8 KV (key-value) cache pages written by Triton. Median decode time fell from 65.69 to 4.12 ms/token versus upstream (Qwen2.5-7B-Instruct, one MI325X, 32K context, five single-request runs after warmup, first token excluded). [PR #70220](https://github.com/vllm-project/vllm/pull/70220)
- **vLLM · Memory budgeting for CUDA Graph capture.** Fixed CUDA Graph out-of-memory errors by reserving FlashInfer's all-reduce workspace before KV cache sizing. Qwen3-8B passed capture and generation at a 98% GPU memory budget on four RTX PRO 6000 Blackwell GPUs. [PR #68138](https://github.com/vllm-project/vllm/pull/68138)
- **LMCache · Prefix retention after prefetch.** Reordered LRU (least recently used) updates after KV cache prefetch to retain earlier chunks. Reusable prefix coverage rose from 0% to 50% in a two-group test with four entries retained in both runs. [PR #6551](https://github.com/LMCache/LMCache/pull/6551)
- **PyTorch · CUDA memory-pool propagation.** Preserved the caller's CUDA memory pool in lifted TorchInductor graphs by carrying pool metadata through graph transformations and lowering. On one RTX A6000, 23 tests passed and one multi-GPU test was skipped. [PR #207433](https://github.com/pytorch/pytorch/pull/207433)

### Inference execution

- **SGLang · Speculative decoding state.** Indexed Qwen4 intermediate states by request to prevent stale commits during pipeline-parallel speculative decoding. On four B200s, matched unfused GSM8K accuracy (97.5% across 1,319 questions) and raised output throughput by 4.2% over the initial fused patch at eight concurrent requests. [PR #51216](https://github.com/sgl-project/sglang/pull/51216)
- **SGLang · NVFP4 expert backend.** Designed and built an opt-in NVFP4 MoE (mixture of experts) backend with FlashInfer cuTile and 8,192-token chunks to limit workspace use. On four RTX PRO 6000 Blackwell GPUs, MiniMax-M3.1-Flash completed 512 requests across 32 cases with no reported request errors. [PR #49795](https://github.com/sgl-project/sglang/pull/49795)
- **TensorRT-LLM · Sampling and context logits after prefix replay.** Tracked cached-prefix replay rows to correct sampling and context logits. The initial fix cut maximum absolute context-logit error from 4.45 to zero on one B200 with a small, randomly initialized DeepSeek-V4.1 model. [PR #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)

### Model weights and cache storage

- **NVIDIA Dynamo · Reuse of streamed model weights.** Built a Rust cache for streamed ModelExpress weights. In 14 stream-and-shutdown tests, fresh processes reused cached weights without IP network calls. [PR #19358](https://github.com/ai-dynamo/dynamo/pull/19358)
- **Mooncake · File offload under quota pressure.** Protected newly offloaded files from eviction until registration completed, preventing false success reports under quota pressure. All 168 CPU storage backend tests passed. [PR #6238](https://github.com/kvcache-ai/Mooncake/pull/6238)
- **llama.cpp · Huge pages for cache saves.** Added opt-in Linux transparent huge pages for checkpoint and prompt cache saves. In a 16-client Qwen3.8-27B replay on one H100, mean minor page faults fell from 257,743 to 4,688 per request (256 requests per setting). [PR #32758](https://github.com/ggml-org/llama.cpp/pull/32758)

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
