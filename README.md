# Fengwei Zhang

**Database Kernel Engineer at Oracle | ML Systems & AI Infrastructure**

I design and build CDC (change data capture) features in C and C++ for Oracle Database, from transaction log processing and metadata sharing to incremental feeds for Amazon Redshift.

I led the design of event-driven transaction log skipping to reduce interference between tenants in Oracle RAC (Real Application Clusters) environments with 800+ tenant databases. In benchmarks, CDC lag fell from 30 minutes to under 10 minutes.

My open-source work on LLM (large language model) inference covers distributed execution, GPU kernels, memory management, and PyTorch compilation.

## Selected open-source contributions

### Distributed inference and decoding

- **[vLLM #74741](https://github.com/vllm-project/vllm/pull/74741)** · Fixed a stall in pipeline-parallel n-gram speculative decoding with structured output. Posted deferred NCCL (NVIDIA Collective Communications Library) receives when fetching draft tokens so the final pipeline stage could complete its broadcast. On four H100s, a reconstructed Qwen3.6-35B-A3B workload timed out before the fix and completed five rounds afterward.

- **[SGLang #51216](https://github.com/sgl-project/sglang/pull/51216)** · Fixed stale state in Qwen4 pipeline-parallel speculative decoding by indexing intermediate states by request in the fused Triton kernel. On four B200 GPUs across four pipeline stages, Qwen3.8-Flash-Next-NVFP4 matched the unfused implementation’s GSM8K accuracy (97.5% on 1,319 questions). At eight concurrent requests, median output throughput was 4.2% higher than with the initial fused patch.

- **[vLLM #70220](https://github.com/vllm-project/vllm/pull/70220)** · Routed mixed BF16/FP8 KV (key-value) cache pages written by Triton to AMD’s native paged attention kernel. Median decode time fell from 65.69 to 4.12 ms/token versus upstream on one MI325X (Qwen2.5-7B-Instruct, 32K context, five single-request runs after warmup, first token excluded).

### Quantization and mixture of experts

- **[TensorRT-LLM #23011](https://github.com/NVIDIA/TensorRT-LLM/pull/23011)** · Updated a CUDA pre-quantization kernel to skip invalid rows and reuse expert lookups within each thread block. Per-expert scaling latency fell from 14.6 to 12.4 µs in a B200 FP16 microbenchmark with eight rows per block. Other tested configurations showed no consistent speedup.

- **[SGLang #49795](https://github.com/sgl-project/sglang/pull/49795)** · Designed and built an opt-in NVFP4 MoE (mixture of experts) backend for Blackwell SM12x GPUs. Reordered quantized weights and scales for FlashInfer cuTile and processed up to 8,192 tokens per call to limit workspace use. MiniMax-M3.1-Flash completed 512 requests across 32 test cases on four RTX PRO 6000 Blackwell GPUs with no reported request errors.

### Compilers and GPU memory

- **[PyTorch #207433](https://github.com/pytorch/pytorch/pull/207433)** · Fixed CUDA memory pool selection in compiled subgraphs. Preserved the caller’s pool through AOT (ahead-of-time) retracing, graph partitioning, and TorchInductor lowering in Python.

- **[vLLM #68138](https://github.com/vllm-project/vllm/pull/68138)** · Prevented out-of-memory errors during CUDA Graph capture by reserving FlashInfer’s all-reduce workspace before sizing the KV cache. Qwen3-8B completed capture and generated 32 tokens with a 98% GPU memory budget on four RTX PRO 6000 Blackwell GPUs.

- **[FlashAttention #3161](https://github.com/Dao-AILab/flash-attention/pull/3161)** · Fixed C++ kernel launch guards in two FlashAttention-3 APIs to prevent out-of-bounds reads and incorrect results for empty KV page tables. All 75 checks passed on one H100. Compute Sanitizer reported zero memory errors.

### Prefix reuse and model loading

- **[LMCache #6551](https://github.com/LMCache/LMCache/pull/6551)** · Reordered LRU (least recently used) updates after KV cache prefetch to prioritize earlier chunks across groups. With space for four of eight objects, each of two groups retained two reusable prefix chunks, up from zero.

- **[TensorRT-LLM #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)** · Tracked prefix replay lengths per request to fix sampling and context logits in mixed batches. On one B200, the initial fix reduced the maximum absolute context-logit error from 4.45 to zero on a small, randomly initialized DeepSeek-V4.1 model.

- **[NVIDIA Dynamo #19358](https://github.com/ai-dynamo/dynamo/pull/19358)** · Updated Dynamo’s Rust model loader to save weights streamed by ModelExpress in the Hugging Face cache. In 16 independent process pairs, the second process reused the default-revision snapshot after ModelExpress shut down. Network traces showed no IPv4 or IPv6 traffic from those clients.

[All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
