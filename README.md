# Fengwei Zhang

I build database kernel features in C and C++ at Oracle. I led the design of event-driven transaction log skipping for clusters with 800+ tenant databases. In benchmarks, it cut change data capture lag from 30 minutes to under 10.

I contribute to open-source LLM inference and ML systems, including [distributed quota management in llm-d](https://github.com/llm-d/llm-d-async/pull/627), [CUDA kernels in TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pull/23011), and [CUDA memory pools in PyTorch](https://github.com/pytorch/pytorch/pull/207433).

[LinkedIn](https://www.linkedin.com/in/fengweiz/) · [All pull requests](https://github.com/search?q=is%3Apr+author%3ASuper262&type=pullrequests)

## Selected inference work

**[vLLM #70220](https://github.com/vllm-project/vllm/pull/70220) · Faster decoding on AMD GPUs**

Routed dense pages in mixed BF16/FP8 KV (key-value) caches to AMD’s native HIP paged attention kernel. Median decode time fell from **65.69 to 4.12 ms/token** versus upstream on one MI325X (Qwen2.5-7B-Instruct, 32,640 input and 128 output tokens, five single-request runs after warmup, first token excluded).

**[SMG #14804](https://github.com/smg-project/smg/pull/14804) · Scheduling for disaggregated inference**

Moved O(N) preemption scans off the request thread in SMG’s Rust scheduler and prevented stale evictions after leader changes. When first-fit preemption failed, **median placement decision time fell 83% (8.23 to 1.39 µs)** in a CPU microbenchmark with 512 simulated prefill workers. Including one background poll on the same thread raised combined time by 4.6%.

**[SGLang #61868](https://github.com/sgl-project/sglang/pull/61868) · Fixing a Triton attention regression on A100**

Traced a long-context slowdown to register spills after a compiler upgrade. Reduced the query tile from 128 to 32 rows and the warp count from eight to four. With ptxas 13.4.59, **median time to first token fell from 24.78 to 4.18 s** on one A100 (Inkling-2-Mini, three 32K-token prompts, concurrency 1).

**[SGLang #49795](https://github.com/sgl-project/sglang/pull/49795) · NVFP4 MoE inference on NVIDIA Blackwell**

Built an opt-in MoE backend for MiniMax on SM12x GPUs. Repacked NVFP4 weights and scales for FlashInfer cuTile and profiled registers and shared memory with CUPTI. Splitting one 16,384-token call into two 8,192-token calls **cut peak additional GPU memory by 36%** in a cold 128-expert layer test on one RTX PRO 6000. MiniMax-M3.1-Flash also completed 512 requests on four RTX PRO 6000 GPUs.

**[vLLM #74741](https://github.com/vllm-project/vllm/pull/74741) · Deadlock prevention in speculative decoding**

Resolved a pipeline deadlock by posting deferred NCCL (NVIDIA Collective Communications Library) receives while fetching draft tokens. In an [independent n-gram replay](https://github.com/vllm-project/vllm/issues/74711#issuecomment-7828088720) on four H200s, the baseline stalled after 15 of 46 requests. With the backported fix, **all 46 requests finished in each of three runs**.

**[KVCR #280](https://github.com/ai-dynamo/kvcr/pull/280) · KV cache expiry across failover**

Implemented idle KV expiry in DRAM and on disk while protecting active transfers. Replayed pending renewals before eviction during failover. Replacement workers honored deadlines extended by UCX peer reads in **all eight failover tests** on [revision a93d1f0](https://github.com/Super262/kvcr/commit/a93d1f03c9fe9b767c77f11e3f919d62e2306c29). Each of 300 stress cycles reclaimed all three slots (38,400 renewals total).

## More contributions

<details>
<summary><strong>Distributed serving and model loading</strong> · vLLM, SGLang, llm-d, NVIDIA Dynamo</summary>

- **[vLLM #77616](https://github.com/vllm-project/vllm/pull/77616)** · Replaced spin limits with GPU timers in CUDA and CuTe DSL to prevent false timeouts in decode context parallelism. On two B200s with a 60 s peer delay, CUDA Graph replay hit error 719 before the fix. With a 120 s timeout, both ranks returned the expected result.
- **[SGLang #51216](https://github.com/sgl-project/sglang/pull/51216)** · Fixed stale state in pipeline-parallel speculative decoding by indexing fused Triton writes by request. On four B200s, Qwen3.8-Flash-Next-NVFP4 matched unfused GSM8K accuracy at 97.5% on 1,319 questions. With eight concurrent requests, median output throughput rose 4.2% over the initial fused patch.
- **[SGLang #51433](https://github.com/sgl-project/sglang/pull/51433)** · Processed eligible prefill results before scheduling the next batch after idle periods. On one MI325X with Qwen3-30B-A3B BF16, median first-request latency fell from 119.76 to 86.02 ms. The median for the slowest request per round changed from 287.79 to 287.98 ms. Each of six rounds used four concurrent 4,096-token prompts and one non-streamed output token per request.
- **[llm-d #627](https://github.com/llm-d/llm-d-async/pull/627)** · Fixed a quota leak when Redis reserved a slot but the client received an error. Guarding rollback with the original request token kept retries from releasing other requests’ slots in three-node Redis tests.
- **[NVIDIA Dynamo #19358](https://github.com/ai-dynamo/dynamo/pull/19358)** · Validated streamed weights in Rust and serialized writes to the local Hugging Face cache so readers only saw complete snapshots. In 16 independent process pairs, the second process reused the default revision with zero IPv4 or IPv6 traffic after ModelExpress stopped.

</details>

<details>
<summary><strong>Compilers and kernels</strong> · PyTorch, TensorRT-LLM, FlashAttention</summary>

- **[PyTorch #207433](https://github.com/pytorch/pytorch/pull/207433)** · Preserved CUDA memory pool metadata through AOT (ahead-of-time) retracing, graph partitioning and TorchInductor lowering in Python. Allocations in reused subgraphs inherit the current caller’s pool unless explicitly overridden. All eight output allocations used the expected pools on an RTX A6000. In separate tests, outputs and gradients matched eager execution exactly.
- **[NVIDIA TensorRT-LLM #23011](https://github.com/NVIDIA/TensorRT-LLM/pull/23011)** · Checked row and valid-token bounds to prevent invalid reads in CUDA pre-quantization. Reusing expert lookups cut per-expert scaling latency from 14.6 to 12.4 µs in a B200 FP16 microbenchmark with eight rows per block. Other tested configurations showed no consistent speedup.
- **[FlashAttention #3161](https://github.com/Dao-AILab/flash-attention/pull/3161)** · Fixed C++ launch guards in two APIs to prevent out-of-bounds reads and incorrect results for empty KV page tables. All 75 checks passed on an H100 with no memory errors reported by Compute Sanitizer.
- **[PyTorch #205278](https://github.com/pytorch/pytorch/pull/205278)** · Fixed BF16/INT8 matrix multiplication crashes and invalid reads with unaligned loads and a scalar loop for the remaining elements. AVX2 and AVX-512 each passed 156 regression cases and 1,152 randomized checks.

</details>

<details>
<summary><strong>Memory and cache management</strong> · vLLM, KVCR, LMCache, llama.cpp, TensorRT-LLM</summary>

- **[vLLM #68138](https://github.com/vllm-project/vllm/pull/68138)** · Reserved FlashInfer’s PCIe all-reduce buffer before sizing the KV cache to prevent out-of-memory errors during CUDA Graph capture. With a cold tuning cache, this corrected a 1.57 GiB overestimate in rank 0’s KV cache budget. Qwen3-8B completed capture and generated 32 tokens with both cold and warm tuning caches on four RTX PRO 6000 GPUs at a 98% memory budget.
- **[KVCR #282](https://github.com/ai-dynamo/kvcr/pull/282)** · Extended KV cache invalidation to disk. New reads miss immediately, existing readers keep their slots until they finish, and in-flight spills cannot restore stale copies. Tested on CPU with NIXL’s POSIX backend.
- **[LMCache #6551](https://github.com/LMCache/LMCache/pull/6551)** · Reordered LRU (least recently used) updates after KV prefetch to favor earlier chunks. With space for four of eight objects, reusable prefix coverage rose from 0% to 50% in both groups (two of four chunks each).
- **[llama.cpp #32758](https://github.com/ggml-org/llama.cpp/pull/32758)** · Added opt-in Linux huge pages for cache saves. Mean minor page faults per server request fell 98.2% versus regular pages on one H100 with Qwen3.8-27B `Q4_K_M`, 16 clients and 256 requests per setting.
- **[NVIDIA TensorRT-LLM #22742](https://github.com/NVIDIA/TensorRT-LLM/pull/22742)** · Fixed sampling after cached prefix replay by tracking replay lengths in packed batch order. In a two-request B200 test with a small, randomly initialized DeepSeek-V4.1 model, the initial fix sent two rows instead of 144 to the sampler and restored both expected token IDs.

</details>
