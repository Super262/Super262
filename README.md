# Fengwei Zhang

I build database kernel features at Oracle in C and C++, focusing on CDC (change data capture) and performance.

I’m interested in LLM (large language model) inference and AI infrastructure, and I contribute to projects such as vLLM, SGLang, NVIDIA Dynamo, NVIDIA TensorRT-LLM, Mooncake, LMCache, llama.cpp, PyTorch, FlashAttention, and llm-d. My open-source work spans attention kernels, GPU memory management, and caching for model weights and inference state.

## Selected contributions

| Project | What I worked on |
| --- | --- |
| **SGLang** | Redesigned [state management for speculative decoding](https://github.com/sgl-project/sglang/pull/51216) across pipeline stages and built an [NVFP4 mixture-of-experts backend](https://github.com/sgl-project/sglang/pull/49795) for NVIDIA Blackwell GPUs. |
| **vLLM** | Restored [native AMD paged attention](https://github.com/vllm-project/vllm/pull/70220) for mixed-precision KV caches and fixed [GPU memory budgeting](https://github.com/vllm-project/vllm/pull/68138) for CUDA Graph capture. |
| **LMCache** | Changed [cache eviction priorities after prefetching](https://github.com/LMCache/LMCache/pull/6551) to preserve reusable prompt prefixes under memory pressure. |
| **TensorRT-LLM** | Fixed [sampling and context logits](https://github.com/NVIDIA/TensorRT-LLM/pull/22742) when replaying cached prefixes in a batch. |
| **NVIDIA Dynamo** | Built [model weight caching in Rust](https://github.com/ai-dynamo/dynamo/pull/19358) so new processes could reuse streamed weights after the streaming service shut down. |

[All pull requests](https://github.com/pulls/search?utf8=✓&q=author%3ASuper262+) · [LinkedIn](https://www.linkedin.com/in/fengweiz/)
