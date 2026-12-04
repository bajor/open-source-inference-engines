# Technique categories

Every candidate commit and every technique gets one category id, so reports on
different engines can be compared and later aggregated. Pick the category of
the mechanism, not of the file it touches. Typical commit signals are hints.

| Id | What belongs here | Typical signals |
| --- | --- | --- |
| `kernels` | Operator implementations and fusion: GEMM/GEMV tiling, fused norm/activation/quantize kernels, SIMD (NEON, AVX, SVE, AMX), Triton, CUTLASS, Metal/Vulkan/WGSL shaders | kernel, fuse, simd, neon, avx, gemm, matmul, shader |
| `attention` | Attention algorithms and implementations: FlashAttention-style tiling, paged attention kernels, MLA, sliding window, linear and recurrent attention (Mamba, Gated DeltaNet, RWKV) | flash, sdpa, attention, mla, ssm, delta |
| `kv-cache` | Storing and reusing attention or recurrent state: paging, prefix caching, eviction, KV quantization, offloading the cache, state copy between sequences | kv, cache, prefix, paged, radix |
| `batching-scheduling` | Request batching and scheduling: continuous batching, chunked prefill, priorities, preemption, overlap of scheduling with compute | batch, schedul, chunked, preempt |
| `speculative-decoding` | Producing several tokens per step: draft models, EAGLE, Medusa, n-gram and lookahead decoding, multi-token prediction | speculative, draft, eagle, medusa, mtp |
| `quantization` | Low-precision weights or activations and their kernels: int8/int4, FP8, FP4, k-quants, AWQ, GPTQ, Marlin | quant, int4, fp8, awq, gptq, q4 |
| `parallelism` | Splitting a model across devices: tensor, pipeline, expert, sequence and context parallelism, all-reduce and communication overlap | parallel, nccl, allreduce, tp, pp, ep |
| `disaggregation` | Separating prefill and decode or serving across nodes: KV transfer, routers that place requests by cache contents | disaggregat, pd, transfer, rdma |
| `memory` | Memory footprint and allocation outside the KV cache: allocators, buffer reuse, graph memory planning, mmap, weight offloading and streaming | memory, alloc, mmap, offload, oom |
| `graphs-compilation` | Capturing or compiling the model: CUDA Graphs, torch.compile, AOT compilation, autotuning, graph rewrites | graph, compile, autotun, capture |
| `cpu-overhead` | Host-side overhead on the critical path: Python and scheduler loop costs, async execution, threading, IPC, detokenization off the hot path | overhead, async, thread, latency |
| `loading-startup` | Getting to the first token faster: model loading, file formats, warmup, caching compiled artifacts | load, startup, warmup, safetensors, gguf |
| `sampling-output` | Sampling and output processing: GPU sampling, logits processors, structured output and grammar acceleration | sampl, logits, grammar, json |
| `serving-io` | The serving front end: HTTP/gRPC, streaming, tokenization, request parsing | server, http, stream, tokeniz |
| `hardware-backends` | Bringing up or tuning a backend for a platform: CUDA, ROCm, Metal, Vulkan, NPU, WebGPU, WASM, Accelerate/BLAS | backend, metal, rocm, vulkan, npu, wasm |
| `model-architecture` | Speedups specific to a model family: MoE routing, shared experts, special layers, architecture-aware weight layouts | moe, expert, rope, layer |
| `build` | Compiler flags, LTO, PGO, binary size, dependency trimming | cmake, flags, lto, size |
| `tooling` | Benchmarks and profilers that drove optimizations (not speedups themselves; list them when they explain a technique) | bench, profil, trace |
