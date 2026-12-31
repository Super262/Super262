# Fengwei Zhang

I build database kernel features in C and C++ at Oracle. I led the design of event-driven transaction log skipping for clusters with 800+ tenant databases. In benchmarks, it cut change data capture lag from 30 minutes to under 10.

I contribute to open-source LLM inference and ML systems, including [distributed quota management in llm-d](https://github.com/llm-d/llm-d-async/pull/627), [CUDA kernels in TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pull/23011), and [CUDA memory pools in PyTorch](https://github.com/pytorch/pytorch/pull/207433).

[LinkedIn](https://www.linkedin.com/in/fengweiz/) · [All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests)

## Selected inference work

**[vLLM #70220](https://github.com/vllm-project/vllm/pull/70220) · Faster decoding on AMD GPUs**

Split KV (key-value) cache layout checks for reads and writes so mixed BF16/FP8 decoding could use AMD’s HIP paged attention kernel. **Median decode time fell from 65.59 ms/token on the Triton fallback to 4.20 ms/token on HIP** (one MI325X, Qwen2.5-7B-Instruct, 32,640 input and 128 output tokens per request, five serial requests after warmup, first token excluded).

**[SMG #14804](https://github.com/smg-project/smg/pull/14804) · Scheduling for disaggregated inference**

Moved O(N) preemption scans off the request thread in SMG’s Rust scheduler and blocked stale evictions after leader changes. When first-fit preemption failed, **median time to defer the request fell 83% (8.23 to 1.39 µs)** in a CPU microbenchmark with 512 simulated prefill workers. Including one maintenance poll on the same thread raised total time by 4.6%.

**[SGLang #61868](https://github.com/sgl-project/sglang/pull/61868) · Fixing a Triton attention regression on A100**

Traced a slowdown to register spills by toggling one `ptxas` flag on identical PTX. With `ptxas` 13.4.59, smaller query tiles (128 to 32 rows) and fewer warps (eight to four) cut static spill-store bytes by 98% for full attention. In earlier tests with that version, **median time to first token fell from 24.78 to 4.18 s** (one A100, Inkling-2-Mini, three sequential 32K-token prompts).

**[SGLang #49795](https://github.com/sgl-project/sglang/pull/49795) · NVFP4 MoE inference on NVIDIA Blackwell**

Designed and built an opt-in MiniMax MoE (mixture of experts) backend for SM12x GPUs. Repacked NVFP4 weights and scales for FlashInfer cuTile and profiled register and shared memory use with CUPTI. On an earlier build, two 8,192-token calls **cut peak extra GPU memory by 36%** versus one 16,384-token call (cold 128-expert layer, one RTX PRO 6000). MiniMax-M3.1-Flash completed 512 requests on four RTX PRO 6000 GPUs.

**[KVCR #280](https://github.com/ai-dynamo/kvcr/pull/280) · KV cache expiry across failover**

Implemented idle KV expiry in DRAM and on disk while protecting active transfers. Replayed pending renewals before eviction during failover. Replacement workers honored deadlines extended by UCX peer reads in **all eight failover tests** on [revision a93d1f0](https://github.com/Super262/kvcr/commit/a93d1f03c9fe9b767c77f11e3f919d62e2306c29). Each of 300 stress cycles reclaimed all three slots (38,400 renewals total).

**[vLLM #74741](https://github.com/vllm-project/vllm/pull/74741) · Deadlock prevention in speculative decoding**

Resolved a pipeline deadlock by posting deferred NCCL (NVIDIA Collective Communications Library) receives while fetching draft tokens. In an [independent n-gram replay](https://github.com/vllm-project/vllm/issues/74711#issuecomment-7828088720) on four H200s, the baseline stalled after 15 of 46 requests. With the backported fix, **all 46 requests finished in each of three runs**.

## More contributions

<details>
<summary><strong>Distributed serving and model loading</strong> · vLLM, SGLang, llm-d, NVIDIA Dynamo</summary>

- **[vLLM #77616](https://github.com/vllm-project/vllm/pull/77616)** · Replaced spin limits with GPU timers in CUDA and CuTe DSL to prevent false timeouts in decode context parallelism. With a 60 s peer delay on two B200s, CUDA Graph replay went from error 719 to correct results on both ranks (120 s timeout). In separate tests with a 3 s timeout, the GPU flagged the missing peer and kept polling to avoid invalid reads until the host monitor stopped the worker.
- **[vLLM #70702](https://github.com/vllm-project/vllm/pull/70702)** · Added weight checksum verification to Ray and local Python clients. In a test with two CPU Ray actors and simulated engines, a draft model conflict blocked both actors from finalizing an update. Checksums detected a separate mismatch after finalization.
- **[SGLang #51216](https://github.com/sgl-project/sglang/pull/51216)** · Fixed stale state in pipeline-parallel speculative decoding by indexing fused Triton writes by request. On four B200s, Qwen3.8-Flash-Next-NVFP4 matched unfused GSM8K accuracy at 97.5% on 1,319 questions. With eight concurrent requests, median output throughput rose 4.2% over the initial fused patch.
- **[SGLang #51433](https://github.com/sgl-project/sglang/pull/51433)** · Processed eligible prefill results before scheduling the next batch after idle periods. Median latency for the lone request in the first batch fell 28.2% (121.61 to 87.36 ms). Median latency for the slowest request per round rose 0.8% (290.22 to 292.50 ms). Tested Qwen3-30B-A3B BF16 on one MI325X over six rounds of four concurrent 4,096-token prompts with one non-streamed output token each.
- **[llm-d #627](https://github.com/llm-d/llm-d-async/pull/627)** · Designed idempotent quota rollback in Go and Lua for cases where Redis reserved a slot but the client received an error. In three-node Redis tests with injected client failures, reservation tokens kept retries from releasing other clients’ slots.
- **[NVIDIA Dynamo #19358](https://github.com/ai-dynamo/dynamo/pull/19358)** · Enabled cross-process reuse of streamed model weights in Rust by validating snapshots and serializing writes to the Hugging Face cache. In all 16 tests, a second process loaded the default revision offline after ModelExpress stopped.

</details>

<details>
<summary><strong>Compilers and kernels</strong> · PyTorch, TensorRT-LLM, FlashAttention</summary>

- **[PyTorch #207433](https://github.com/pytorch/pytorch/pull/207433)** · Changed TorchInductor’s Python lowering so reused subgraphs inherit the current caller’s CUDA memory pool unless explicitly overridden. Preserved pool selection through AOT (ahead-of-time) retracing and graph partitioning. On an RTX 3090, all eight outputs used the expected pools across seven scenarios with comprehensive padding disabled by default. Outputs and input gradients matched eager execution exactly in 13 CUDA replay checks.
- **[NVIDIA TensorRT-LLM #23011](https://github.com/NVIDIA/TensorRT-LLM/pull/23011)** · Checked row and valid-token bounds to prevent invalid reads in CUDA pre-quantization. Reusing expert lookups cut per-expert scaling latency from 14.6 to 12.4 µs in a B200 FP16 microbenchmark with eight rows per block. Other tested configurations showed no consistent speedup.
- **[FlashAttention #3161](https://github.com/Dao-AILab/flash-attention/pull/3161)** · Fixed C++ launch guards in two APIs to prevent out-of-bounds reads and incorrect results for empty KV page tables. All 75 checks passed on an H100 with no memory errors reported by Compute Sanitizer.
- **[PyTorch #205278](https://github.com/pytorch/pytorch/pull/205278)** · Switched to unaligned loads to prevent crashes in BF16/INT8 matrix multiplication. Used C++ template specialization to handle partial vectors with a scalar loop, preventing out-of-bounds reads while keeping the full-vector path free of tail handling. AVX2 and AVX-512 each passed 156 regression cases and 1,152 randomized checks.

</details>

<details>
<summary><strong>Memory and cache management</strong> · vLLM, KVCR, Mooncake, LMCache, llama.cpp, TensorRT-LLM</summary>

- **[vLLM #68138](https://github.com/vllm-project/vllm/pull/68138)** · Prevented out-of-memory errors at startup by including FlashInfer’s preallocated PCIe all-reduce workspace in GPU memory profiling. The fixed-size KV cache budget fell by 178 MiB per GPU, allowing Qwen3-8B to complete warmup and generate 32 tokens (two RTX PRO 6000 GPUs, BF16, 98.78% memory limit, cold IPC tuning cache).
- **[KVCR #282](https://github.com/ai-dynamo/kvcr/pull/282)** · Added opt-in disk invalidation for KV caches, keeping DRAM-only invalidation as the default. With `include_g3` enabled, invalidated disk entries disappear immediately from new lookups. Existing readers keep their slots until they finish, and in-flight spills cannot restore stale copies. Tested on CPU with NIXL’s POSIX backend.
- **[Mooncake #6238](https://github.com/kvcache-ai/Mooncake/pull/6238)** · Prevented stale disk replicas by protecting offloaded files from eviction until registration completed. Preserved FIFO eviction order when an RPC failed. All 340 tests passed in a CPU-only build.
- **[LMCache #6551](https://github.com/LMCache/LMCache/pull/6551)** · Reordered LRU (least recently used) updates after KV prefetch to favor earlier chunks. With space for four of eight objects, reusable prefix coverage rose from 0% to 50% in both groups (two of four chunks each).
- **[llama.cpp #32758](https://github.com/ggml-org/llama.cpp/pull/32758)** · Added opt-in Linux huge pages for cache saves. Mean minor page faults per server request fell 98.2% versus regular pages on one H100 with Qwen3.8-27B `Q4_K_M`, 16 clients and 256 requests per setting.
- **[NVIDIA TensorRT-LLM #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)** · Corrected sampling and context logits after cached prefix replay by tracking replay lengths in packed batch order. In a two-request B200 test (FP8 KV cache, small randomly initialized DeepSeek-V4.1), the initial fix reduced sampler input from 144 rows to two, restored both expected token IDs and eliminated the second request’s context logit error.

</details>
