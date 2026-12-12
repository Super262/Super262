# Fengwei Zhang

I design and build database kernel features at Oracle in C and C++. I work on CDC (change data capture), from transaction log processing and metadata sharing to incremental feeds for Amazon Redshift.

I led the design of event-driven transaction log skipping to reduce interference between tenants in Oracle RAC (Real Application Clusters) environments with 800+ tenant databases. In benchmarks, CDC lag fell from 30 minutes to under 10 minutes.

My open-source work focuses on LLM (large language model) inference and AI infrastructure. I optimize GPU kernels, fix correctness issues in distributed inference, and improve how compilers and serving frameworks manage memory.

## Selected open-source contributions

### Attention and quantization

- **[vLLM #70220](https://github.com/vllm-project/vllm/pull/70220)** · Sped up decoding by using AMD’s native paged attention kernel for mixed BF16/FP8 KV (key-value) cache pages written by Triton. Median decode time fell from 65.69 to 4.12 ms/token versus upstream on one MI325X (Qwen2.5-7B-Instruct, 32K context, five single-request runs after warmup, first token excluded).

- **[SGLang #49795](https://github.com/sgl-project/sglang/pull/49795)** · Designed and built an opt-in NVFP4 MoE (mixture of experts) backend for Blackwell SM12x GPUs. Integrated FlashInfer cuTile and limited each call to 8,192 tokens to bound workspace use. MiniMax-M3.1-Flash completed 512 requests across 32 test cases on four RTX PRO 6000 Blackwell GPUs without reported request errors.

- **[TensorRT-LLM #23011](https://github.com/NVIDIA/TensorRT-LLM/pull/23011)** · Fixed a CUDA pre-quantization kernel to process only valid rows and reuse expert lookups within each thread block. Per-expert scaling latency fell from 14.6 to 12.4 µs in a B200 FP16 microbenchmark with eight rows per block. Other tested configurations showed no consistent speedup.

### Distributed inference and GPU memory

- **[SGLang #51216](https://github.com/sgl-project/sglang/pull/51216)** · Fixed stale state in Qwen4 pipeline-parallel speculative decoding by updating the fused Triton kernel to index intermediate states by request. On four B200 GPUs across four pipeline stages, Qwen3.8-Flash-Next-NVFP4 matched the unfused implementation’s GSM8K accuracy (97.5% on 1,319 questions). Output throughput rose 4.2% over the initial fused patch at eight concurrent requests.

- **[vLLM #68138](https://github.com/vllm-project/vllm/pull/68138)** · Prevented out-of-memory errors during CUDA Graph capture by reserving FlashInfer’s all-reduce workspace before sizing the KV cache. Qwen3-8B completed capture and generated 32 tokens with a 98% GPU memory budget on four RTX PRO 6000 Blackwell GPUs.

- **[PyTorch #207433](https://github.com/pytorch/pytorch/pull/207433)** · Fixed compiled subgraphs that allocated GPU memory from the wrong CUDA pool. Preserved the caller’s pool through AOT (ahead-of-time) retracing, graph partitioning, and TorchInductor lowering in Python.

### KV cache and model weights

- **[LMCache #6551](https://github.com/LMCache/LMCache/pull/6551)** · Reordered LRU (least recently used) updates after KV prefetch to prioritize earlier chunks across groups. With the cache limited to four of eight objects, each of two groups retained two reusable prefix chunks, up from zero.

- **[TensorRT-LLM #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)** · Tracked replay lengths per request to fix sampling and context logits in batches with cached prefixes. On one B200, the initial fix reduced the maximum absolute context-logit error from 4.45 to zero on a small, randomly initialized DeepSeek-V4.1 model.

- **[NVIDIA Dynamo #19358](https://github.com/ai-dynamo/dynamo/pull/19358)** · Updated Dynamo’s Rust model loader to save weights streamed by ModelExpress in the Hugging Face cache. Across 14 tests, fresh processes loaded default-revision snapshots after ModelExpress shut down without making any IPv4 or IPv6 network calls.

- **[llama.cpp #32758](https://github.com/ggml-org/llama.cpp/pull/32758)** · Added opt-in Linux transparent huge pages for checkpoint and prompt cache saves. Mean minor page faults per request fell from 257,743 to 4,688 (Qwen3.8-27B, one H100, 16 clients, 256 requests per setting).

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
