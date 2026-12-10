# Fengwei Zhang

I design and build Oracle Database kernel features in C and C++. I work on CDC (change data capture) and restart recovery, from coordinating transaction log readers across a cluster to profiling bottlenecks and parallelizing log decryption.

I also contribute to LLM (large language model) inference and AI infrastructure, with a focus on GPU memory, caching, and decoding performance.

## Selected open-source contributions

### KV cache and GPU memory

- **vLLM · AMD paged attention.** Restored native paged attention for mixed BF16/FP8 KV (key-value) cache pages written by Triton. Median decode time fell from 65.69 to 4.12 ms/token versus upstream on one MI325X (Qwen2.5-7B-Instruct, 32K context, five single-request runs after warmup, first token excluded). [PR #70220](https://github.com/vllm-project/vllm/pull/70220)
- **vLLM · Memory budgeting for CUDA Graph capture.** Reserved FlashInfer’s all-reduce workspace before sizing the KV cache to prevent capture from running out of memory. Qwen3-8B completed capture and generated 32 tokens on four RTX PRO 6000 Blackwell GPUs at a 98% GPU memory budget. [PR #68138](https://github.com/vllm-project/vllm/pull/68138)
- **LMCache · Prefix retention after prefetch.** Reordered LRU (least recently used) updates to keep earlier KV cache chunks under eviction pressure. In a two-group test, reusable prefix coverage rose from 0% to 50%, with four entries retained in each run. [PR #6551](https://github.com/LMCache/LMCache/pull/6551)
- **PyTorch · CUDA memory-pool propagation.** Preserved the caller’s memory pool in lifted TorchInductor graphs by carrying pool metadata through graph transformations and lowering. On one RTX A6000, 23 tests passed and one multi-GPU test was skipped. [PR #207433](https://github.com/pytorch/pytorch/pull/207433)

### Inference execution

- **SGLang · Speculative decoding state.** Indexed Qwen4 intermediate states by request to prevent stale commits across pipeline stages. On four B200s, the fused path matched unfused GSM8K accuracy at 97.5% across 1,319 questions and delivered 4.2% higher output throughput than the initial fused patch at eight concurrent requests. [PR #51216](https://github.com/sgl-project/sglang/pull/51216)
- **SGLang · NVFP4 expert backend.** Designed and built an opt-in MoE (mixture of experts) backend using FlashInfer cuTile and 8,192-token chunks to limit workspace use. MiniMax-M3.1-Flash completed 512 requests across 32 cases on four RTX PRO 6000 Blackwell GPUs with no reported request errors. [PR #49795](https://github.com/sgl-project/sglang/pull/49795)
- **TensorRT-LLM · Sampling and context logits after prefix replay.** Tracked physical batch rows when replaying cached prefixes to select the right logits. The initial fix reduced maximum absolute context-logit error from 4.45 to zero on one B200 with a small, randomly initialized DeepSeek-V4.1 model. [PR #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)

### Model weights and cache storage

- **NVIDIA Dynamo · Reuse of streamed model weights.** Built a Rust cache for ModelExpress weight streams. In 14 stream-and-shutdown tests, fresh processes reused cached weights without IP network calls. [PR #19358](https://github.com/ai-dynamo/dynamo/pull/19358)
- **Mooncake · File offload under quota pressure.** Protected newly offloaded files from eviction until registration completed, preventing false success reports. All 168 CPU storage backend tests passed. [PR #6238](https://github.com/kvcache-ai/Mooncake/pull/6238)
- **llama.cpp · Huge pages for cache saves.** Added opt-in Linux transparent huge pages for checkpoint and prompt cache saves. In a 16-client Qwen3.8-27B replay on one H100, mean minor page faults fell from 257,743 to 4,688 per request (256 requests per setting). [PR #32758](https://github.com/ggml-org/llama.cpp/pull/32758)

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
