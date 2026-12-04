# Open-source inference engines

A curated catalog of open-source software that runs machine-learning models:
LLM serving engines, local and on-device runtimes, inference libraries,
compilers, model servers, and engines for speech, image, embedding and
decision models.

**Browse and search it at <https://bajor.github.io/open-source-inference-engines/>**,
with stars, last commits and statuses from GitHub, refreshed weekly.

Every entry meets the [inclusion criteria](#inclusion-criteria). The data
lives in [`data/`](data/), one TOML file per category, and the list below is
generated from it.

<!-- catalog:start -->
## Contents

- [Local CPU and GPU inference](#local-cpu-and-gpu-inference)
- [GPU servers](#gpu-servers)
- [CPU/GPU memory offloading](#cpugpu-memory-offloading)
- [Inference across multiple computers](#inference-across-multiple-computers)
- [Apple silicon](#apple-silicon)
- [Mobile and embedded](#mobile-and-embedded)
- [Browsers](#browsers)
- [Inference libraries](#inference-libraries)
- [Hardware-specific runtimes](#hardware-specific-runtimes)
- [Model-specific engines](#model-specific-engines)
- [Packaged local runners](#packaged-local-runners)
- [Research and educational implementations](#research-and-educational-implementations)
- [Distributed serving infrastructure](#distributed-serving-infrastructure)
- [Model servers and serving frameworks](#model-servers-and-serving-frameworks)
- [General-purpose inference runtimes](#general-purpose-inference-runtimes)
- [Inference compilers](#inference-compilers)
- [Speech and audio](#speech-and-audio)
- [Image and video generation](#image-and-video-generation)
- [Embeddings and reranking](#embeddings-and-reranking)
- [Decision models](#decision-models)
- [Not included](#not-included)

## Local CPU and GPU inference

Engines that run models on a single machine, on CPUs and consumer or workstation GPUs.

| Engine | Description | License |
| --- | --- | --- |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) | C++ inference engine based on llama.cpp with a native engine for Inkling 2 Mini checkpoints and GGUF support, aimed at consumer NVIDIA GPUs. | MIT |
| [Candle-vLLM](https://github.com/EricLBuehler/candle-vllm) | Rust platform for inference and serving of local LLMs with an OpenAI-compatible API server, built-in web UI and MCP tool calling, with CUDA and Metal builds. | MIT |
| [ChatLLM.cpp](https://github.com/foldl/chatllm.cpp) | Pure C++ inference of models from under 1B to over 300B parameters for real-time multimodal chat with RAG on CPU and GPU, built on ggml. | MIT |
| [crabml](https://github.com/crabml/crabml) | llama.cpp-compatible inference engine written in Rust that focuses solely on inference, with SIMD acceleration, mmap loading, quantization and WebGPU support. | Apache-2.0 |
| [Crane](https://github.com/lucasjinreal/Crane) | Rust inference framework on Candle for LLMs, VLMs, TTS and OCR models on CPU or NVIDIA CUDA, with an OpenAI-compatible crane-serve server. | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | C++ and Python library for inference of Transformer models with a custom runtime using weight quantization and layer fusion, plus converters from several frameworks. | MIT |
| [dotLLM](https://github.com/kkokosa/dotLLM) | LLM inference engine written in pure C#/.NET with SIMD CPU compute and CUDA kernels, an OpenAI-compatible server, speculative decoding, paged KV-cache and constrained decoding. | GPL-3.0 |
| [eLLM](https://github.com/lucienhuangfu/eLLM) | LLM inference framework for CPU servers that uses large DDR memory to run long-prompt prefill and decode on CPUs. | AGPL-3.0 |
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2) | Inference library for running quantized LLMs on consumer GPUs with the EXL2 quantization format. Superseded by [ExLlamaV3](https://github.com/turboderp-org/exllamav3). | MIT |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | Inference library for running local LLMs on consumer GPUs, with EXL3 quantization based on QTIP and tensor- and expert-parallel inference. | MIT |
| [FastLLM](https://github.com/ztxz16/fastllm) | C++ inference engine without PyTorch for running and serving LLMs, image and video generation models, with GPU/CPU/NUMA/disk hybrid inference and OpenAI-compatible APIs. | Apache-2.0 |
| [ik\_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Fork of llama.cpp that adds extra quantization types and faster CPU and CUDA paths, including graph-parallel multi-GPU inference and hybrid CPU/GPU inference for MoE models. | MIT |
| [Inferflow](https://github.com/inferflow/inferflow) | Configuration-driven inference engine for transformer LLMs with mixture-of-experts support, able to serve 34B and 40B models on a single 24GB GPU. | MIT |
| [InferLLM](https://github.com/MegEngine/InferLLM) | Lightweight LLM inference framework that borrows from llama.cpp, separating the framework from the kernels and defining a dedicated KV storage type. | Apache-2.0 |
| [Janas](https://github.com/prabanta-dev/janas) | C engine and tools that run large language models, especially mixture-of-experts, on CPU or Vulkan GPU, with a terminal chat, a server and a desktop app. | GPL-3.0 |
| [Jlama](https://github.com/tjake/Jlama) | LLM inference engine for Java supporting Llama, Gemma, Mistral, Qwen2, Granite, GPT-2 and BERT models, with paged attention, MoE, embeddings and distributed inference. | Apache-2.0 |
| [Kronk](https://github.com/ardanlabs/kronk) | Go SDK and model server for hardware-accelerated local inference of text, vision, embedding, reranking, decision and text-to-speech models through llama.cpp and yzma. | Apache-2.0 |
| [LARQL](https://github.com/chrishayuk/larql) | Rust model runtime that chats with, serves over an OpenAI-compatible API and inspects Hugging Face models using its VINDEX3 executable model format. | Apache-2.0 |
| [llama-modchip](https://github.com/synchopate/llama-modchip) | CPU inference engine rebased onto llama.cpp for large mixture-of-experts models on machines with 16, 32 or 64 GB of RAM, with Linux, macOS and Windows setup. | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | LLM and multimodal inference in C/C++ with minimal setup on a wide range of hardware, GGUF quantization and an OpenAI-compatible server. | MIT |
| [llama.go](https://github.com/gotzmann/llama.go) | LLaMA inference in pure Go with tensor math written in Go, based on ggml; the author points to the FastTensors and Booster projects for newer work. | MIT |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | Rust inference engine for text, vision, video and audio models with GGUF loading, paged attention, a CLI, SDKs and OpenAI-compatible endpoints. | MIT |
| [NightRun](https://github.com/hardrave/NIGHTRUN) | Local LLM runtime written in Rust that boots from USB via UEFI and runs quantized models with no operating system underneath. | MIT |
| [NobodyWho](https://github.com/nobodywho-ooo/nobodywho) | Inference engine for running chat LLMs locally and offline, with tool calling, multimodal input, speech-to-text, text-to-speech and bindings for Flutter, Python and Godot. | EUPL-1.2 |
| [openset-llm](https://github.com/opensetlabs/openset-llm) | LLM inference engine for plain CPUs that serves an OpenAI-compatible API and runs a 27B model in 8 GB of RAM with no GPU. | MIT |
| [quant.cpp](https://github.com/quantumaikr/quant.cpp) | Pure C LLM inference engine and embeddable library for GGUF models with KV cache compression, an Ollama-style CLI and a Python package. | Apache-2.0 |
| [Shimmy](https://github.com/Michael-A-Kuykendall/shimmy) | Local GGUF inference server and CLI written in Rust and WGSL, with an OpenAI-compatible API. | Apache-2.0 |
| [TabbyAPI](https://github.com/theroyallab/tabbyAPI) | FastAPI server that generates text with LLMs through the ExLlamaV3 backend and serves as its official API backend. | AGPL-3.0 |
| [TensorFold](https://github.com/ashhart/TensorFold) | Zig inference engine that serves language models on Apple Silicon (Metal) and NVIDIA GPUs (CUDA) without a Python or MLX installation. | Apache-2.0 |
| [TensorSharp](https://github.com/zhongkaifu/TensorSharp) | .NET inference engine for local GGUF models with CLI, browser chat and Ollama/OpenAI-compatible APIs, using managed CPU kernels or CUDA, Metal and Vulkan backends. | BSD-3-Clause |
| [TinyChatEngine](https://github.com/mit-han-lab/TinyChatEngine) | From-scratch C/C++ on-device LLM and VLM inference library for x86, ARM (Apple M1/M2, Raspberry Pi) and CUDA GPUs, using SmoothQuant and AWQ models. | MIT |
| [torchchat](https://github.com/pytorch/torchchat) | Small codebase for running LLMs from Python, in C/C++ desktop or server apps, and on iOS and Android; no longer actively developed. | BSD-3-Clause |
| [uzu](https://github.com/trymirai/uzu) | Rust inference engine for AI models with a CLI and OpenAI-compatible server, running on Apple Silicon (Metal), Linux and Windows (Vulkan) and Android. | MIT |
| [xInfer](https://github.com/guoqingbao/xinfer) | Pure Rust LLM inference engine with no PyTorch or Python runtime, for CUDA and Metal, with OpenAI and Anthropic APIs, web UI, speculative decoding and MoE expert offloading. | MIT |
| [ZINC](https://github.com/zolotukhin/zinc) | Zig inference engine that runs GGUF language models on AMD GPUs and Apple Silicon through a CLI and OpenAI-compatible API in one native binary. | MIT |

## GPU servers

High-throughput engines for serving LLMs on datacenter GPUs and other accelerators.

| Engine | Description | License |
| --- | --- | --- |
| [Atlas](https://github.com/Avarok-Cybersecurity/atlas) | LLM inference engine in pure Rust and CUDA serving OpenAI, Anthropic and Responses APIs from a single binary without Python or PyTorch; also sold under a commercial license. | AGPL-3.0 |
| [Chitu](https://github.com/thu-pacman/chitu) | LLM inference framework with multi-node, multi-instance and prefill/decode disaggregated deployment on Ascend, NVIDIA, MetaX, Hygon and Moore Threads GPUs. | Apache-2.0 |
| [DashInfer](https://github.com/modelscope/dash-infer) | C++ LLM inference engine with C++ and Python interfaces for CUDA, x86 and ARMv9, offering prefix caching, guided decoding and optimized GQA attention. | Apache-2.0 |
| [DeepSpeed-MII](https://github.com/deepspeedai/DeepSpeed-MII) | Python library for LLM inference on DeepSpeed with blocked KV caching, continuous batching, Dynamic SplitFuse and tensor parallelism. | Apache-2.0 |
| [FastDeploy](https://github.com/PaddlePaddle/FastDeploy) | PaddlePaddle-based toolkit for deploying LLMs and VLMs with prefill/decode disaggregation and a vLLM-compatible OpenAI API, on NVIDIA GPUs and several Chinese accelerators. | Apache-2.0 |
| [FasterTransformer](https://github.com/NVIDIA/FasterTransformer) | NVIDIA library of optimized transformer encoder and decoder components such as BERT and GPT. Superseded by [TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM). | Apache-2.0 |
| [KsanaLLM](https://github.com/Tencent/KsanaLLM) | Engine for LLM inference and serving using optimized CUDA kernels and PagedAttention for key-value memory. | Apache-2.0 |
| [LightLLM](https://github.com/ModelTC/LightLLM) | Python framework for LLM inference and serving with a lightweight design, with support for prefix KV cache transfer between data-parallel ranks. | Apache-2.0 |
| [LMDeploy](https://github.com/InternLM/lmdeploy) | Toolkit for compressing, deploying and serving LLMs with TurboMind and PyTorch engines, using persistent batching, blocked KV cache and tensor parallelism. | Apache-2.0 |
| [LoRAX](https://github.com/predibase/lorax) | Multi-LoRA inference server that serves thousands of fine-tuned LLMs on a single GPU; the repository is archived. | Apache-2.0 |
| [OmniServe](https://github.com/mit-han-lab/omniserve) | LLM inference framework that unifies QServe low-bit quantization and LServe long-sequence optimizations for large-scale serving. | Apache-2.0 |
| [PegaInfer](https://github.com/pegainfer-project/pegainfer) | Pure Rust and CUDA LLM inference engine with an OpenAI-compatible API, serving models from Qwen3 to Kimi-K2 without PyTorch or Python. | Apache-2.0 |
| [PPL LLM Serving](https://github.com/OpenPPL/ppl.llm.serving) | gRPC server built on ppl.nn for serving LLMs such as LLaMA, part of the PPL.LLM system, for CUDA and CPU. | Apache-2.0 |
| [RTP-LLM](https://github.com/alibaba/rtp-llm) | LLM inference acceleration engine from Alibaba that supports prefill/decode separation and runs Qwen and BERT embedding models, including on ARM CPUs. | Apache-2.0 |
| [ScaleLLM](https://github.com/vectorch-ai/ScaleLLM) | LLM inference system installable from PyPI, with CUDA graph, prefix cache, chunked prefill and speculative decoding for popular open models; the repository is archived. | Apache-2.0 |
| [SGLang](https://github.com/sgl-project/sglang) | Inference framework for large language, vision-language and diffusion models, aimed at agentic workloads, large-scale serving and RL rollouts. | Apache-2.0 |
| [SGLang-Omni](https://github.com/sgl-project/sglang-omni) | Multi-stage serving runtime for omni, speech and TTS models that composes with SGLang and exposes an OpenAI-compatible serving surface. | Apache-2.0 |
| [Sonar](https://github.com/dphnAI/sonar) | vLLM-based inference engine, formerly Aphrodite Engine, for Hugging Face-compatible language and multimodal models, with continuous batching, quantization and speculative decoding. | AGPL-3.0 |
| [TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM) | Python API and runtime for LLM and visual generation inference on NVIDIA GPUs; mostly Apache-2.0, with some kernel binaries under the NVIDIA Software License Agreement. | Apache-2.0 |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Hugging Face's production LLM server with continuous batching, tensor parallelism and quantization; Hugging Face now recommends vLLM, SGLang, llama.cpp or MLX instead. | Apache-2.0 |
| [TileRT](https://github.com/tile-ai/TileRT) | Tile-level runtime engine for serving LLMs in ultra-low-latency scenarios, with multi-token prediction and prefill-decode disaggregation. | MIT |
| [TokenSpeed](https://github.com/lightseekorg/tokenspeed) | LLM inference engine for agentic workloads with a C++ scheduler, pluggable kernels and a Rust entrypoint, used on NVIDIA Blackwell and AMD Instinct GPUs. | MIT |
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput, memory-efficient LLM inference and serving engine with PagedAttention, continuous batching and an OpenAI-compatible API. | Apache-2.0 |
| [vLLM-Omni](https://github.com/vllm-project/vllm-omni) | Serving framework extending vLLM to omni-modality models (text, image, audio, video, action), including diffusion transformers and non-autoregressive architectures. | Apache-2.0 |
| [vllm.cpp](https://github.com/localai-org/vllm.cpp) | Community C++ port of vLLM with continuous batching and paged KV cache, built as a single binary without Python and embeddable through a versioned C ABI. | Apache-2.0 |
| [xLLM](https://github.com/xLLM-AI/xllm) | LLM inference framework for LLM, VLM and DiT models optimized for Chinese AI accelerators such as Ascend NPU, Cambricon MLU and Moore Threads GPU. | Apache-2.0 |
| [ZhiLight](https://github.com/zhihu/ZhiLight) | LLM inference engine from Zhihu and ModelBest for Llama and its variants, including DeepSeek-V3/R1 and DeepSeek-VL2 support. | Apache-2.0 |

## CPU/GPU memory offloading

Engines that run models larger than GPU memory by offloading weights, activations or KV cache to CPU memory or disk.

| Engine | Description | License |
| --- | --- | --- |
| [AirLLM](https://github.com/lyogavin/airllm) | Python library that cuts inference memory so large language models run on a single low-memory GPU without quantization, distillation or pruning. | Apache-2.0 |
| [Basalt](https://github.com/jesdga95/basalt) | Local LLM inference engine for NVIDIA Blackwell GPUs that keeps mixture-of-experts weights that do not fit in VRAM in system RAM, with OpenAI and Anthropic APIs. | MIT |
| [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) | Engine built on llama.cpp that runs Mixture-of-Experts GGUF models larger than device memory by keeping hot experts in memory and reading the rest from flash. | Apache-2.0 |
| [colibri](https://github.com/JustVugg/colibri) | Pure C engine for very large mixture-of-experts models that keeps active experts in RAM and reads the rest from disk, with CPU, Vulkan and CUDA backends and GGUF support. | Apache-2.0 |
| [FlexLLMGen](https://github.com/FMInference/FlexLLMGen) | Throughput-oriented LLM generation on a single GPU with limited memory, using IO-efficient offloading to CPU and disk plus compression; formerly FlexGen. | Apache-2.0 |
| [FreeToken](https://github.com/FlashML-org/FreeToken) | Edge-native Mixture-of-Experts serving engine that runs large open-weight MoE models on consumer hardware with CPU-GPU co-execution and expert caching. | Apache-2.0 |
| [InferSSD](https://github.com/wici-ai/inferssd) | Runs large mixture-of-experts models from SSD on top of llama.cpp using standard GGUF files, with browser chat and an OpenAI-compatible API. | Apache-2.0 |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Framework for LLM inference and fine-tuning through CPU-GPU heterogeneous computing, with CPU expert offload for large MoE models. | Apache-2.0 |
| [KVMem](https://github.com/kvmem/kvmem) | Keeps full KV history in system RAM or SSD and bounds the GPU working set for long-context inference on consumer GPUs, behind one OpenAI-compatible API over several backends. | Apache-2.0 |
| [LvLLM](https://github.com/guqiong96/Lvllm) | vLLM extended with lk\_moe, a NUMA-aware CPU+GPU hybrid MoE engine, plus SM80/86/89 adaptation and SM120 fixes for recent models. | Apache-2.0 |
| [Magnitude](https://github.com/magnitudedev/magnitude) | Inference engine that spreads models across GPU, RAM and SSD; runs on Apple Silicon, NVIDIA, AMD, Intel or CPU and connects to coding agents. | Apache-2.0 |
| [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | Library for Mixture-of-Experts inference that offloads expert weights to host memory and SSD, with an activation-aware GPU expert cache. | Apache-2.0 |
| [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | CPU/GPU hybrid LLM inference engine that exploits activation locality to run large models on consumer-grade GPUs. | MIT |
| [Project Maya](https://github.com/mw00/project-maya) | Engine for running very large MoE models such as GLM-5.3 and DeepSeek-V4.1-Flash across GPU, RAM and NVMe SSD, with an OpenAI- and Anthropic-compatible API. | MIT |
| [Strata](https://github.com/Niko1221/Strata) | Desktop app and CLI that runs large GGUF models locally on NVIDIA, AMD, Intel Arc and Apple Silicon hardware, with OpenAI- and Anthropic-compatible APIs. | MIT |
| [WARP](https://github.com/sqliteai/warp) | Embeddable C inference engine that keeps the model trunk in RAM and streams mixture-of-experts experts from disk with a RAM cache, to run very large models on consumer hardware. | Apache-2.0 |
| [Xolotl](https://github.com/Indras-Mirror/Xolotl) | Engine for running large MoE models such as DeepSeek-V4.1-Flash on one gaming PC by tiering experts across GPU and system RAM, built on the Strata engine. | MIT |

## Inference across multiple computers

Split one model across several machines or consumer devices connected over a network.

| Engine | Description | License |
| --- | --- | --- |
| [Distributed Llama](https://github.com/b4rtaz/distributed-llama) | Connects home devices into a cluster for LLM inference using tensor parallelism over Ethernet, on ARM and x86\_64 CPUs under Linux, macOS and Windows, with optional Vulkan GPU support. | MIT |
| [exo](https://github.com/exo-explore/exo) | Connects your devices into one AI cluster with automatic discovery, so models too large for one device run across several. | Apache-2.0 |
| [Parallax](https://github.com/GradientHQ/parallax) | Decentralized inference engine that shards a model across distributed nodes with pipeline parallelism, using SGLang and vLLM on GPUs and MLX LM on Macs. | Apache-2.0 |
| [Petals](https://github.com/bigscience-workshop/petals) | Runs large language models such as Llama 3.1, Mixtral, Falcon and BLOOM by spreading model layers over a community swarm of GPUs, with a Transformers-style Python API. | MIT |
| [Pooled](https://github.com/Nehanth/pooled) | Browser-based peer-to-peer inference that splits one open model's layers across several devices connected over WebRTC and runs them on each device's GPU with WGSL kernels. | MIT |
| [prima.cpp](https://github.com/OpenCPIL/prima.cpp) | Distributed implementation of llama.cpp that runs 70B-class models across everyday devices such as laptops, desktops, phones and tablets. | MIT |

## Apple silicon

Engines built for Macs and other Apple devices, using Metal, MLX or the Neural Engine.

| Engine | Description | License |
| --- | --- | --- |
| [AFM](https://github.com/scouzi1966/maclocal-api) | macOS server and CLI that runs Apple Foundation Models and MLX models locally on Apple Silicon through an OpenAI-compatible API. | MIT |
| [ANEMLL](https://github.com/Anemll/Anemll) | Project for porting LLMs to tensor processors and running them there, starting with the Apple Neural Engine; MIT-licensed according to its README. | MIT |
| [Espetero](https://github.com/JarJarFran/espetero) | Native Metal engine in C++20 for Apple silicon that serves MLX-format models behind OpenAI, Anthropic and Ollama APIs and batches chats, images and classifications in one GPU pass. | MIT |
| [Kapitsa](https://github.com/nace-ai/kapitsa) | Inference engine for Apple silicon that runs Qwen, Nemotron and Flint models locally and launches coding agents such as Claude Code and Codex on them. | Apache-2.0 |
| [lithos-metal](https://github.com/lithos-ai/lithos-metal) | Inference engine that generates Metal megakernels for LLMs on Apple silicon, with local serving and DSpark speculative decoding. | Apache-2.0 |
| [LLM.swift](https://github.com/eastriverlee/LLM.swift) | Swift library for running large language models locally on macOS, iOS, watchOS, tvOS and visionOS. | MIT |
| [MLX LM](https://github.com/ml-explore/mlx-lm) | Python package for generating text with and fine-tuning LLMs on Apple silicon using MLX. | MIT |
| [MLX Omni Server](https://github.com/madroidmaq/mlx-omni-server) | Local inference server for Apple Silicon built on MLX, with OpenAI- and Anthropic-compatible APIs. | MIT |
| [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm) | Swift package for building apps with large language models and vision language models on MLX Swift. | MIT |
| [mlx-engine](https://github.com/lmstudio-ai/mlx-engine) | MLX inference engine used by LM Studio, built on mlx-lm and mlx-vlm with Outlines for structured output. | MIT |
| [mlx-llm](https://github.com/riccardomusmeci/mlx-llm) | Python package of LLM applications and tools that run in real time on Apple Silicon with Apple MLX, installable with pip. | MIT |
| [mlx-openai-server](https://github.com/cubist38/mlx-openai-server) | OpenAI-compatible API server for MLX models on Apple Silicon that serves text, multimodal, image, embedding and Whisper models. | MIT |
| [MLX-Serve](https://github.com/ddalcu/mlx-serve) | Native Mac app and local server for open models on Apple Silicon that speaks the OpenAI, Anthropic and Ollama APIs; the MIT terms cover its own code, with third-party parts under their own licenses. | MIT |
| [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) | Package for running and fine-tuning vision-language and multimodal models on Apple Silicon Macs using MLX, with a CLI and speculative decoding. | MIT |
| [mlxcel](https://github.com/lablup/mlxcel) | Rust CLI and model server that runs MLX SafeTensors LLM, VLM, embedding, reranking, image and audio models on Apple Silicon, NVIDIA CUDA and AMD ROCm, with OpenAI-compatible APIs. | Apache-2.0 |
| [MTPLX](https://github.com/youssofal/MTPLX) | Mac app and command line that run local language models on Apple Silicon using the models' own multi-token prediction heads, with an mtplx serve server. | Apache-2.0 |
| [oMLX](https://github.com/jundot/omlx) | LLM inference server for Apple Silicon with continuous batching and tiered KV caching, an OpenAI-compatible API and a macOS menu bar app. | Apache-2.0 |
| [PMetal](https://github.com/Epistates/pmetal) | Rust framework for LLM inference, serving and LoRA fine-tuning on Apple Silicon GPU and Neural Engine, with CLI, TUI, GUI and Python bindings. | Apache-2.0 |
| [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) | Local LLM server for Apple Silicon built on MLX, with OpenAI- and Anthropic-compatible APIs and launchers for coding agents such as Claude Code and Codex. | Apache-2.0 |
| [Splash](https://github.com/incoai/splash) | Local inference engine for Apple silicon with DFlash 2 speculative decoding, Metal kernels, vision, tool calling and OpenAI or Anthropic compatible APIs. | Apache-2.0 |
| [Swama](https://github.com/Trans-N-ai/swama) | Swift runtime on MLX for Apple Silicon Macs that runs language, vision, embedding, speech and text-to-speech models behind an OpenAI-compatible API, a CLI and a menu bar app. | MIT |
| [SwiftLM](https://github.com/SharpAI/SwiftLM) | Native Swift inference server for MLX models on Apple Silicon with a strict OpenAI-compatible API, shipped as a single binary without Python. | MIT |
| [vLLM Metal](https://github.com/vllm-project/vllm-metal) | Community-maintained plugin that runs vLLM on Apple Silicon Macs with MLX as the main compute backend. | Apache-2.0 |
| [vllm-mlx](https://github.com/waybarrios/vllm-mlx) | vLLM-style inference server for Apple Silicon Macs with continuous batching, paged and prefix KV caches, and OpenAI and Anthropic compatible APIs. | Apache-2.0 |
| [vMLX](https://github.com/jjang-ai/vmlx) | Self-hosted inference server for LLMs, VLMs and image generation on Apple Silicon with OpenAI, Anthropic and Ollama compatible HTTP APIs. | Apache-2.0 |

## Mobile and embedded

Run models on phones, single-board computers, robots, wearables and microcontrollers.

| Engine | Description | License |
| --- | --- | --- |
| [AubAI](https://github.com/BrutalCoding/aub.ai) | Flutter and Dart package for running generative AI models on-device and offline inside apps across platforms. | AGPL-3.0 |
| [BitNetMCU](https://github.com/cpldcpu/BitNetMCU) | Training pipeline and ANSI-C inference engine for low-bit quantized neural networks on low-end microcontrollers such as the CH32V003. | GPL-3.0 |
| [Cactus](https://github.com/cactus-compute/cactus) | Python package that runs text, speech and vision models locally on consumer devices, with tool calling, structured extraction and transcription. | Apache-2.0 |
| [CosmoEdge](https://github.com/cosmo-wander-ai/cosmo-edge) | C++ edge AI engine for video analytics and VLM workloads on Sophon, Rockchip and x86 devices, with model import and an alarm console; some preset models are separately licensed. | Apache-2.0 |
| [dabnn](https://github.com/JDAI-CV/dabnn) | Inference framework for binary neural networks on mobile platforms, with binary convolutions implemented in ARM assembly. | BSD-3-Clause |
| [deepC](https://github.com/ai-techsystems/deepC) | Vendor-independent deep learning library, compiler and inference framework for microcontrollers, IoT and edge devices that compiles ONNX models. | Apache-2.0 |
| [emlearn](https://github.com/emlearn/emlearn) | Machine learning inference engine for microcontrollers and embedded systems: train in Python, then run on any device with a C99 compiler. | MIT |
| [ExecuTorch](https://github.com/pytorch/executorch) | PyTorch's stack for running models on phones, wearables, embedded systems and microcontrollers: export with torch.export, then run from C++, Python, Swift, Kotlin or JavaScript. | BSD-3-Clause |
| [libonnx](https://github.com/xboot/libonnx) | Lightweight portable pure C99 ONNX inference engine for embedded devices with hardware acceleration support. | MIT |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | Google's open-source orchestration layer for running LLMs with LiteRT on edge devices across platforms, with NPU executor support. | Apache-2.0 |
| [llama.rn](https://github.com/mybigday/llama.rn) | React Native binding of llama.cpp with Metal on iOS, experimental Hexagon NPU on Android, multimodal input, parallel decoding and experimental text-to-speech. | MIT |
| [MACE](https://github.com/XiaoMi/mace) | Mobile AI Compute Engine, a deep learning inference framework for Android, iOS, Linux and Windows devices, optimized with NEON, OpenCL and Hexagon. | Apache-2.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Cross-platform framework of on-device ML solutions for Android, iOS, web, desktop, edge and IoT, with task APIs for vision, audio, text and LLM inference. | Apache-2.0 |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Machine learning compiler and deployment engine for large language models that targets AMD, NVIDIA, Apple and Intel GPUs on many platforms. | Apache-2.0 |
| [mllm](https://github.com/UbiquitousLearning/mllm) | Multimodal LLM inference engine for mobile and edge devices, with ARM CPU, Qualcomm QNN, Ascend NPU and NVIDIA Jetson support. | MIT |
| [MNN](https://github.com/alibaba/MNN) | Lightweight deep learning framework for on-device inference, with MNN-LLM and MNN-Diffusion runtimes for phones, PCs and IoT devices. | Apache-2.0 |
| [OlliteRT](https://github.com/NightMean/OlliteRT) | Android app that turns a phone into an OpenAI-compatible LLM server, running models on the mobile GPU or CPU through Google's LiteRT-LM runtime. | Apache-2.0 |
| [ONE](https://github.com/Samsung/ONE) | On-device neural network inference framework from Samsung with a runtime for Linux, Tizen and Android and a compiler toolchain, targeting CPU, GPU, DSP and NPU. | Apache-2.0 |
| [OnnxStream](https://github.com/vitoplantamura/OnnxStream) | Lightweight C++ inference library for ONNX files that runs Stable Diffusion on a Raspberry Pi Zero 2 and also TinyLlama and Mistral 7B, with WebAssembly support. | MIT |
| [Paddle Lite](https://github.com/PaddlePaddle/Paddle-Lite) | Lightweight deep learning inference framework from PaddlePaddle for mobile, embedded and edge hardware, with release libraries for Android, iOS, x86 and macOS. | Apache-2.0 |
| [PicoLM](https://github.com/RightNow-AI/picolm) | Pure C inference runtime with no dependencies that runs GGUF language models on low-cost boards with 256 MB of RAM. | MIT |
| [PowerServe](https://github.com/powerserve-project/PowerServe) | LLM serving framework for local deployment on phones, with NPU speculative inference and support for Android and HarmonyOS NEXT. | Apache-2.0 |
| [React Native ExecuTorch](https://github.com/software-mansion/react-native-executorch) | On-device inference library for React Native on top of ExecuTorch, with hooks for LLMs, vision, speech and embeddings and XNNPACK, Core ML, Vulkan and QNN backends. | MIT |
| [react-native-fast-tflite](https://github.com/margelo/react-native-fast-tflite) | React Native library for running TensorFlow Lite models with zero-copy ArrayBuffers and GPU-accelerated delegates such as CoreML, Metal and OpenGL. | MIT |
| [Tengine](https://github.com/OAID/Tengine) | Modular inference engine for deploying deep learning models on embedded devices, with CPU, GPU and NPU backend reference code and a tmfile model parser. | Apache-2.0 |
| [TensorFlow Lite for Microcontrollers](https://github.com/tensorflow/tflite-micro) | Runtime for deep learning models on bare-metal systems, DSPs and microcontrollers with tens to hundreds of kilobytes of memory, running models converted via LiteRT. | Apache-2.0 |
| [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) | NVIDIA C++ inference runtime for text, vision, audio, speech and action models on Jetson, DRIVE and DGX Spark. | Apache-2.0 |
| [TinyEngine](https://github.com/mit-han-lab/tinyengine) | Memory-efficient neural network inference library for microcontrollers, part of MCUNet, with patch-based inference for tiny deep learning. | MIT |
| [Z-Ant](https://github.com/ZantFoundation/Z-Ant) | Inference engine and compiler framework written in Zig that deploys ONNX neural networks to microcontrollers such as ARM Cortex-M and RISC-V. | Apache-2.0 |

## Browsers

Run models inside a web browser with WebGPU or WebAssembly, without a server.

| Engine | Description | License |
| --- | --- | --- |
| [BrowserAI](https://github.com/sauravpanda/BrowserAI) | TypeScript SDK that runs LLMs in the browser with WebGPU, switching between MLC, Transformers and Flare (GGUF via WASM) engines. | MIT |
| [Paddle.js](https://github.com/PaddlePaddle/Paddle.js) | Browser deep learning framework for PaddlePaddle that loads pre-trained models or converted Paddle Hub models, with WebGL and WebAssembly backends. | Apache-2.0 |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | JavaScript library for training and running machine learning models in the browser and Node.js, with hardware acceleration and converters for existing TensorFlow models. | Apache-2.0 |
| [Transformers.js](https://github.com/huggingface/transformers.js) | JavaScript library that runs Hugging Face Transformers models in the browser through ONNX Runtime, covering NLP, vision, audio and multimodal tasks. | Apache-2.0 |
| [Web-RWKV](https://github.com/cryscan/web-rwkv) | Inference engine for the RWKV language model in pure WebGPU and Rust, with no CUDA or Python dependency and WASM support for running in the browser. | MIT OR Apache-2.0 |
| [WebDNN](https://github.com/mil-tokyo/webdnn) | Runs ONNX neural network models in the web browser with WebGPU, WebGL and WebAssembly backends. | MIT |
| [WebLLM](https://github.com/mlc-ai/web-llm) | In-browser LLM inference engine accelerated with WebGPU, with an OpenAI-style JavaScript API. | Apache-2.0 |
| [wllama](https://github.com/ngxson/wllama) | WebAssembly binding for llama.cpp that runs LLM inference in the browser, with WebGPU support, speculative decoding and LoRA adapters. | MIT |

## Inference libraries

Libraries for loading and running pretrained models from your own code.

| Engine | Description | License |
| --- | --- | --- |
| [candle](https://github.com/huggingface/candle) | Minimalist ML framework for Rust with CPU and GPU support, with examples that run Whisper, LLaMA2, T5, YOLO and Segment Anything. | Apache-2.0 OR MIT |
| [cppflow](https://github.com/serizba/cppflow) | C++ library that runs TensorFlow saved models without Bazel or a TensorFlow installation, with eager execution and tensor manipulation. | MIT |
| [go-tflite](https://github.com/mattn/go-tflite) | Go binding for TensorFlow Lite for running TFLite models from Go programs. | MIT |
| [jitLLM](https://github.com/beehive-lab/jitllm) | JVM-native LLM inference and serving engine in Java that compiles transformer kernels for GPUs through TornadoVM. | Apache-2.0 |
| [Kalosm](https://github.com/floneum/kalosm) | Rust crates for running local pre-trained language, audio and image models behind a simple interface, plus Fusor, a compiler-backed runtime for quantized inference on CPUs and WebGPU. | Apache-2.0 |
| [LightSeq](https://github.com/bytedance/lightseq) | Library for training and inference of Transformer sequence models with an inference server; the repository is archived. | Apache-2.0 |
| [Lite.Ai.ToolKit](https://github.com/xlite-dev/lite.ai.toolkit) | C++ toolkit of 100+ pretrained vision models for detection, segmentation and generation, run through MNN, ONNX Runtime or TensorRT. | GPL-3.0 |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Library of from-scratch implementations of over 20 LLMs with recipes to pretrain, finetune and deploy them, including inference and serving. | Apache-2.0 |
| [llama-node](https://github.com/Atome-FE/llama-node) | Archived Node.js library for inferencing LLaMA, RWKV and derived models, built on llm (llama-rs), llama.cpp and rwkv.cpp. | Apache-2.0 |
| [LLamaSharp](https://github.com/SciSharp/LLamaSharp) | Cross-platform C#/.NET library for running LLaMA-family models locally on CPU and GPU, based on llama.cpp. | MIT |
| [LLM for Unity](https://github.com/undreamai/LLMUnity) | Unity package that runs LLMs locally inside the game engine through LlamaLib, a C++ and C# library built on llama.cpp, with a RAG system. | Apache-2.0 |
| [node-llama-cpp](https://github.com/withcatai/node-llama-cpp) | Node.js bindings for llama.cpp that run models locally with Metal, CUDA and Vulkan, with JSON-schema constrained output, function calling and embeddings. | MIT |
| [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | Generative AI extension for ONNX Runtime that runs the generation loop for LLMs, including sampling and KV-cache management. **Repository unavailable:** Microsoft made its ONNX Runtime repositories private around 2026-11-18 while investigating malicious content. | MIT |
| [onnxruntime-rs](https://github.com/nbigaouette/onnxruntime-rs) | Rust wrapper for the ONNX Runtime 1.8 C API, split into a low-level sys crate and a safe wrapper crate. | Apache-2.0 |
| [onnxruntime\_go](https://github.com/yalue/onnxruntime_go) | Go library wrapping Microsoft ONNX Runtime for loading and executing neural networks from Go code. | MIT |
| [ort](https://github.com/pykeio/ort) | Rust interface for hardware-accelerated inference and training of ONNX models, primarily a wrapper around Microsoft's ONNX Runtime. | Apache-2.0 |
| [rust-llama.cpp](https://github.com/mdrokz/rust-llama.cpp) | Rust bindings for llama.cpp, based on go-llama.cpp. | MIT |
| [Transformers](https://github.com/huggingface/transformers) | Model-definition library in PyTorch for text, vision, audio, video and multimodal models, used for both inference and training. | Apache-2.0 |
| [usls](https://github.com/jamjamjon/usls) | Rust library on ONNX Runtime for inference of vision and vision-language models, with CUDA, TensorRT, CoreML and OpenVINO execution providers. | MIT |
| [Xybrid](https://github.com/xybrid-ai/xybrid) | Cross-platform SDK for running LLMs, speech recognition and text-to-speech offline in apps and games, with bindings for Flutter, Swift, Kotlin, React Native, Unity and Rust. | Apache-2.0 |
| [yzma](https://github.com/hybridgroup/yzma) | Go library that integrates llama.cpp without CGo for local LLM and VLM inference with CUDA, Metal, OpenVINO or Vulkan acceleration on Linux, macOS and Windows. | Apache-2.0 |
| [ZML](https://github.com/zml/zml) | Inference stack written in Zig, MLIR and Bazel that compiles models for NVIDIA, AMD, Intel, TPU and Trainium accelerators from one codebase. | Apache-2.0 |

## Hardware-specific runtimes

Runtimes built for one vendor's accelerators.

| Engine | Description | License |
| --- | --- | --- |
| [1Cat-LLM](https://github.com/1CatAI/1Cat-vLLM) | LLM inference engine for NVIDIA Tesla V100 (SM70) GPUs with GGUF checkpoint support; the project is being renamed from 1Cat-vLLM to 1Cat-LLM. | Apache-2.0 |
| [AMD MIGraphX](https://github.com/ROCm/AMDMIGraphX) | AMD graph inference engine that accelerates machine learning model inference on ROCm. | MIT |
| [Arm NN](https://github.com/ARM-software/armnn) | Legacy, no longer maintained ML inference SDK for Android and Linux that runs models on Arm Cortex-A CPUs, Mali GPUs and Ethos-N NPUs. | MIT |
| [ATOM](https://github.com/ROCm/ATOM) | AMD's lightweight vLLM-like engine built on AITER for Instinct GPUs, with an OpenAI-compatible server, speculative decoding and prefill/decode disaggregation. | MIT |
| [Forward](https://github.com/Tencent/Forward) | Tencent GPU inference framework that loads TensorFlow, PyTorch, Keras and ONNX models and converts them into TensorRT engines. | Apache-2.0 |
| [GenieX](https://github.com/qualcomm/GenieX) | On-device runtime that runs GGUF LLMs and VLMs on Qualcomm Snapdragon NPU, GPU and CPU through CLI, Python, Java, Docker and OpenAI-compatible server interfaces. | BSD-3-Clause |
| [Gufo](https://github.com/gufo-org/gufo) | Inference engine for AMD Strix Halo that serves text, embedding, speech, image and video models over OpenAI-compatible APIs from a single binary. | MIT |
| [hipfire](https://github.com/warpfront/hipfire) | Rust inference engine for AMD GPUs with its own runtime, HIP kernels and quantization formats, plus a CLI to pull, run, chat and serve models. | Apache-2.0 AND MIT |
| [IPEX-LLM](https://github.com/intel/ipex-llm) | Archived LLM acceleration library for Intel GPUs and NPUs, with integrations for llama.cpp, Ollama and vLLM. | Apache-2.0 |
| [jetson-inference](https://github.com/dusty-nv/jetson-inference) | Vision DNN inference library and tutorial for NVIDIA Jetson devices using TensorRT, covering classification, detection and segmentation. | MIT |
| [JetStream](https://github.com/AI-Hypercomputer/JetStream) | Throughput and memory optimized LLM inference engine for XLA devices, starting with TPUs, with reference engines for Jax and PyTorch models; archived in favor of tpu-inference. Superseded by [tpu-inference](https://github.com/vllm-project/tpu-inference). | Apache-2.0 |
| [LLM-TPU](https://github.com/sophgo/LLM-TPU) | Deploys LLMs and vision-language models on SOPHGO BM1684X, BM1688 and CV186X TPUs with a model compilation flow and single-command run. | BSD-2-Clause |
| [Lucebox](https://github.com/Luce-Org/lucebox) | Inference engine for AMD R9700 and Ryzen AI MAX+ that runs Qwen, DeepSeek and other models with speculative decoding, paged attention and OpenAI-compatible APIs, plus a CUDA build. | Apache-2.0 |
| [NanoLLM](https://github.com/dusty-nv/NanoLLM) | Local LLM inference library with HuggingFace-like APIs for NVIDIA Jetson, covering quantization, vision-language models, speech, vector databases and RAG. | MIT |
| [Neural Speed](https://github.com/intel/neural-speed) | Library for LLM inference on Intel platforms using low-bit quantization and optimized CPU kernels; no longer maintained by Intel. | Apache-2.0 |
| [NeuronX Distributed Inference](https://github.com/aws-neuron/neuronx-distributed-inference) | Model hub for running LLM inference on AWS Neuron through NeuronX Distributed (NxD) Inference, with examples such as a Llama generation demo. | Apache-2.0 |
| [nncase](https://github.com/kendryte/nncase) | Neural network compiler for Kendryte AI accelerators such as the K230. | Apache-2.0 |
| [OpenArc](https://github.com/SearchSavior/OpenArc) | Inference engine for Intel devices that serves LLMs, VLMs, Whisper, Kokoro-TTS, embedding and reranker models over OpenAI-compatible endpoints using OpenVINO. | Apache-2.0 |
| [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) | Library of generative AI pipelines for LLMs, vision-language, speech and image models on OpenVINO Runtime, for Intel CPUs, GPUs and NPUs. | Apache-2.0 |
| [OpenVINO Model Server](https://github.com/openvinotoolkit/model_server) | C++ inference server built on OpenVINO for Intel CPUs, GPUs and NPUs, with OpenAI-compatible and KServe APIs for generative AI and classic models. | Apache-2.0 |
| [Optimum Intel](https://github.com/huggingface/optimum-intel) | Interface between Transformers, Diffusers, Sentence Transformers and timm and OpenVINO for running inference on Intel CPUs, GPUs and accelerators. | Apache-2.0 |
| [PS5LM](https://github.com/cobanov/PS5LM) | Model server for jailbroken PS5 consoles that loads a GGUF model onto the console GPU through llama.cpp and serves OpenAI and Anthropic compatible APIs. | GPL-3.0 |
| [RKLLama](https://github.com/NotPunchnox/rkllama) | LLM server and client for Rockchip RK3588 and RK3576 NPUs. | GPL-3.0 |
| [SGL-JAX](https://github.com/sgl-project/sglang-jax) | JAX-based LLM inference engine for Google TPUs with continuous batching, radix-tree KV cache, tensor parallelism and an OpenAI-compatible API. | Apache-2.0 |
| [tkDNN](https://github.com/ceccocats/tkDNN) | Deep neural network library built on cuDNN and TensorRT primitives for inference on NVIDIA Jetson boards and discrete GPUs; it does not support training. | GPL-2.0 |
| [tpu-inference](https://github.com/vllm-project/tpu-inference) | TPU backend for vLLM with unified JAX and PyTorch support, being renamed vLLM JAX and moving to vllm-project/vllm-jax. | Apache-2.0 |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | MLIR-based compiler that converts PyTorch, ONNX, TFLite and Caffe models and Hugging Face LLMs into bmodel files that run on Sophgo TPUs. | BSD-2-Clause |
| [TrnRT](https://github.com/RunanywhereAI/trnrt) | Inference engine for large language models on AWS Trainium that serves an OpenAI-compatible API from one trn2.48xlarge instance using NKI kernels. | Apache-2.0 |
| [TT Transformers](https://github.com/tenstorrent/tt-transformers) | Developer-preview package of TTNN transformer modules, LLM runtime components, sampling utilities and model implementations for Tenstorrent hardware. | Apache-2.0 |
| [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) | Community-maintained hardware plugin that runs vLLM on Huawei Ascend NPUs. | Apache-2.0 |
| [xFasterTransformer](https://github.com/intel/xFasterTransformer) | LLM inference solution for x86 CPUs that can run in distributed mode across multiple sockets and nodes; the project is archived by Intel. | Apache-2.0 |

## Model-specific engines

Engines written for one model or model family.

| Engine | Description | License |
| --- | --- | --- |
| [AI00 RWKV Server](https://github.com/Ai00-X/ai00_server) | Inference API server for RWKV language models built on the web-rwkv engine, running on any Vulkan GPU with an OpenAI-compatible interface. | MIT |
| [Backburner](https://github.com/StayLameBro/backburner) | Splits Qwen3.8-27B layers between a Mac and an iPhone connected by USB-C to speed up prefill and extend context, using a llama.cpp fork as engine. | MIT |
| [bitnet.cpp](https://github.com/microsoft/BitNet) | Official inference framework for 1-bit LLMs such as BitNet b1.58, with optimized kernels for CPU and GPU. | MIT |
| [ByteTransformer](https://github.com/bytedance/ByteTransformer) | Inference library for BERT-like transformers on NVIDIA GPUs with padding-free optimizations, Python and C++ APIs and a PyTorch plugin. | Apache-2.0 |
| [cuBERT](https://github.com/zhihu/cuBERT) | BERT inference implementation directly on NVIDIA CUDA/cuBLAS or Intel MKL without TensorFlow. | MIT |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Inference framework used for DeepSeek production serving, offering offline inference for DeepSeek-V4.1-Flash with MoE parallelism, speculative decoding and structured outputs. | Apache-2.0 |
| [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) | Rust inference stack for DeepSeek-OCR, PaddleOCR-VL and DotsOCR with a CLI and an OpenAI-compatible HTTP server, built on Candle. | Apache-2.0 |
| [Deltafin](https://github.com/gavamedia/deltafin) | Single native binary that runs the full Kimi K3 2.8T MoE model on consumer hardware, with macOS arm64 and Linux x86-64/aarch64 builds using Metal, CUDA or CPU. | MIT |
| [dInfer](https://github.com/inclusionAI/dInfer) | Inference framework for diffusion LLMs such as LLaDA, LLaDA-MoE and LLaDA2, with a modular diffusion iteration manager, decoder and KV-cache manager and batched inference. | Apache-2.0 |
| [DwarfStar](https://github.com/antirez/ds4) | Native inference engine for DeepSeek V4 Flash and a few GLM and Qwen models on consumer hardware, with Metal, CUDA and ROCm backends and its own GGUF files. | MIT |
| [Edge0](https://github.com/Edge0-AI/Edge0) | GGML-based inference engine with CLI and local API server, plus latent MoE models that stream weights from SSD, for macOS, iOS, Android, Windows and Linux. | Apache-2.0 |
| [gemma.cpp](https://github.com/google/gemma.cpp) | Lightweight, standalone C++ inference engine for Google's Gemma models. | Apache-2.0 |
| [Infernix](https://github.com/Wallawalla47/Infernix) | C++/CUDA inference engine for agentic workloads on a single NVIDIA RTX 5090, running Qwen models and Inkling 2 Mini; forked from NInfer. | Apache-2.0 |
| [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) | Portable C99 inference engine for the Kimi K3 model with no BLAS, framework or GPU requirement, streaming weights from disk on small-RAM machines. | Apache-2.0 |
| [LLaMA\_MPS](https://github.com/jankais3r/LLaMA_MPS) | Archived project that runs LLaMA and Stanford Alpaca inference on Apple Silicon GPUs through PyTorch MPS. | GPL-3.0 |
| [Mistral Inference](https://github.com/mistralai/mistral-inference) | Archived official library with minimal code to run Mistral AI models. | Apache-2.0 |
| [mojo-dllm](https://github.com/dllm-labs/mojo-dllm) | Mojo engine for local inference of diffusion language models such as LLaDA and Dream from quantized GGUF files, on CPU with optional NVIDIA GPU. | Apache-2.0 |
| [rec](https://github.com/recursive-oss/rec) | Custom inference engine that runs Recursive's language models locally, for single-session use. | Apache-2.0 |
| [rwkv.cpp](https://github.com/RWKV/rwkv.cpp) | Port of RWKV to ggml for CPU-focused FP16 and INT4, INT5 and INT8 inference with optional cuBLAS, a C library and a Python wrapper, supporting RWKV v4 to v7. | MIT |
| [slotstream](https://github.com/carloslfu/slotstream) | Native Swift engine on MLX and Metal that runs Qwen3.8-Flash-Next on 16 to 64 GB Apple Silicon Macs by streaming experts from SSD into a RAM cache. | MIT |
| [Swiftlet](https://github.com/leonickson1/Swiftlet) | Swift and Metal runtime for the Qwen3-Next and Qwen3.5/3.6 MoE model family on Apple devices that keeps the dense core in memory and streams expert weights from storage. | Apache-2.0 |
| [vit.cpp](https://github.com/staghado/vit.cpp) | Plain C/C++ implementation of Vision Transformer (ViT) model inference on ggml with no extra dependencies. | MIT |
| [YoloDotNet](https://github.com/NickSwardh/YoloDotNet) | .NET library for real-time YOLO inference covering YOLOv5u through YOLOv26, YOLO-World, YOLO-E and RT-DETR, built on ONNX Runtime. | MIT |
| [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP) | C++ inference engine for YOLO models covering detection, segmentation and depth estimation, with batch inference and in-memory model loading. | AGPL-3.0 |

## Packaged local runners

Applications and servers that bundle an engine, download models and run them locally with little setup.

| Engine | Description | License |
| --- | --- | --- |
| [AI Runner](https://github.com/Capsize-Games/airunner) | Headless Python service with model workers and HTTP and WebSocket APIs for local LLM, speech-to-text, text-to-speech and image generation. | Apache-2.0 |
| [Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat) | Desktop app and inference engine that runs open-weight LLMs locally and serves an OpenAI-compatible API on localhost:1337. | Apache-2.0 |
| [biniou](https://github.com/Woolverine94/biniou) | Self-hosted web UI that installs its own engines to run chatbot, image and other generative models on your own computer, even without a dedicated GPU. | GPL-3.0 |
| [CatAI](https://github.com/withcatai/catai) | Runs GGUF models on your computer with a chat UI and a local API for Node.js, built on node-llama-cpp. | MIT |
| [Cortex](https://github.com/janhq/cortex.cpp) | Local AI server with a CLI to pull models from Hugging Face, run them and serve an HTTP API; the repository is archived. | Apache-2.0 |
| [Docker Model Runner](https://github.com/docker/model-runner) | Docker tool for pulling, running and serving AI models through Docker Desktop, Docker Engine or a standalone dmr binary, with llama.cpp integration. | Apache-2.0 |
| [Edgen](https://github.com/edgenai/edgen) | Local GenAI server with an OpenAI-compatible API for chat completions and Whisper speech-to-text, running without a GPU requirement. | Apache-2.0 |
| [GPT4All](https://github.com/nomic-ai/gpt4all) | Desktop application that runs large language models privately on laptops and desktops without API calls or a GPU. | MIT |
| [Jan](https://github.com/janhq/jan) | Desktop app that downloads and runs open LLMs such as Llama, Gemma and Qwen from Hugging Face locally, and can also connect to cloud model providers. | Apache-2.0 |
| [KoboldCpp](https://github.com/LostRuins/koboldcpp) | Single-file app for running GGUF models locally, built on llama.cpp, with a web UI and KoboldAI-, OpenAI- and Ollama-compatible APIs. | AGPL-3.0 |
| [Kolosal](https://github.com/KolosalAI/Kolosal) | Open-source desktop application for running LLMs on your own device on AVX2 CPUs and AMD or NVIDIA GPUs, positioned as a lightweight alternative to LM Studio. | Apache-2.0 |
| [Lemonade](https://github.com/lemonade-sdk/lemonade) | Local AI server for chat, coding, speech and image models on GPUs and NPUs, exposing OpenAI, Anthropic and Ollama APIs, with AMD Ryzen AI optimizations. | Apache-2.0 |
| [Llama](https://github.com/ggml-org/Llama-macOS) | macOS menu bar app that runs a local llama.cpp server with an OpenAI-compatible API and built-in web UI, installing GGUF models from Hugging Face. | MIT |
| [Llama for Windows](https://github.com/ggml-org/Llama-Windows) | Windows 11 tray app that runs llama.cpp models locally, using an existing llama.exe or downloading one. | MIT |
| [LlamaEdge](https://github.com/LlamaEdge/LlamaEdge) | Project for running LLM inference apps and OpenAI-compatible API services for open-source LLMs locally or on the edge, covering text, embedding, speech-to-text and text-to-speech models. | Apache-2.0 |
| [llamafile](https://github.com/mozilla-ai/llamafile) | Combines llama.cpp with Cosmopolitan Libc into single-file executables that run LLMs locally on most operating systems and CPU architectures, and includes whisperfile for speech-to-text. | Apache-2.0 |
| [LocalAI](https://github.com/mudler/LocalAI) | Self-hosted server that runs open models for chat, images, speech and video behind OpenAI- and Anthropic-compatible APIs on NVIDIA, AMD, Intel, Apple Silicon, Vulkan or CPU. | MIT |
| [Ollama](https://github.com/ollama/ollama) | Runs open models from a model library with one command, behind a CLI and a REST API, on macOS, Windows and Linux. | MIT |
| [Portable Local Studio](https://github.com/techjarves/Portable-Local-Studio) | Portable GUI that bundles llama.cpp, stable-diffusion.cpp and whisper.cpp engines for local LLM chat, image generation and speech-to-text, plus Kokoro text-to-speech. | MIT |
| [QVAC](https://github.com/tetherto/qvac) | Local-first AI SDK for JavaScript, TypeScript and Python with an OpenAI-compatible HTTP server, running open models offline on Linux, macOS, Windows, Android and iOS. | Apache-2.0 |
| [RamaLama](https://github.com/containers/ramalama) | Tool that serves and chats with AI models locally in OCI containers, pulling a container image matched to the host GPU. | MIT |

## Research and educational implementations

Research prototypes from papers and compact implementations written for learning.

| Engine | Description | License |
| --- | --- | --- |
| [calm](https://github.com/zeux/calm) | Archived minimal, dependency-free implementation of CUDA/Metal language model inference aimed at single-GPU, single-batch utilization for experimentation and prototyping. | MIT |
| [deepseek.cpp](https://github.com/andrewkchan/deepseek.cpp) | CPU-only C++ inference implementation for the DeepSeek model family, kept small and hackable for learning. | MIT |
| [DistServe](https://github.com/LLMServe/DistServe) | Research LLM serving system that disaggregates prefill and decoding onto separate GPUs and handles KV-cache transfer, using the SwiftTransformer C++ library as backend. | Apache-2.0 |
| [flex-nano-vllm](https://github.com/changjonathanc/flex-nano-vllm) | Minimal vLLM-style inference engine for Gemma 2 built only on FlexAttention, with no flash-attn dependency or custom Triton kernel. | MIT |
| [FlexFlow Serve](https://github.com/flexflow/flexflow-serve) | Open-source compiler and distributed system for LLM serving, covering single-node multi-GPU and multi-node multi-GPU inference. | Apache-2.0 |
| [gpt-fast](https://github.com/meta-pytorch/gpt-fast) | PyTorch-native text generation for LLaMA-family and Mixtral models in under 1000 lines of Python, with int8/int4 quantization, speculative decoding and tensor parallelism. | BSD-3-Clause |
| [Jev Visual](https://github.com/hr98w/jev-visual) | Small runnable project for learning vision-language model inference on Apple Silicon, scoring candidate answers about an image with Qwen3.5-0.8B on MLX. | MIT |
| [KuiperInfer](https://github.com/zjhellofss/KuiperInfer) | Open course project that builds a C++ inference framework from scratch, with CPU and CUDA backends for Llama and Qwen2.5 and CNN models such as ResNet, UNet and YOLOv5. | MIT |
| [layer](https://github.com/cloudkj/layer) | Command-line program that runs neural network inference Unix-style, with each layer type a subcommand and numeric text streams chained through pipes. | MIT |
| [llama2.c](https://github.com/karpathy/llama2.c) | Educational single-file C program of about 700 lines that runs Llama 2 architecture models, from small TinyStories checkpoints to fp32 Meta Llama 2 models. | MIT |
| [llama2.mojo](https://github.com/tairov/llama2.mojo) | Pure Mojo port of llama2.c that runs small Llama 2 models such as the stories checkpoints and TinyLlama 1.1B on CPU. | MIT |
| [Llama3.java](https://github.com/mukel/llama3.java) | Single-file Java implementation of Llama 3, 3.1 and 3.2 inference with a GGUF parser and no dependencies, intended for education and JVM compiler tuning. | MIT |
| [llm.asm](https://github.com/alesha-pro/llm.asm) | Qwen3 inference engines written in x86-64 assembly, from a small static ELF to a bare-metal GPU engine and UEFI OS, with zero libc dependencies. | MIT |
| [lm.rs](https://github.com/samuel-vitorino/lm.rs) | Minimal Rust implementation for running language models on the CPU, including Llama 3.2 and the Phi-3.5 mini and vision models. | MIT |
| [LoongServe](https://github.com/LoongServe/LoongServe) | Research implementation of LoongServe, which serves long-context LLMs using elastic sequence parallelism. | Apache-2.0 |
| [Mini-SGLang](https://github.com/sgl-project/mini-sglang) | Compact Python implementation of SGLang, about 5,000 lines, built to explain LLM serving with radix cache and chunked prefill. | MIT |
| [Mirage Persistent Kernel](https://github.com/mirage-project/mirage) | Compiler and runtime that transforms multi-GPU LLM inference into a single fused megakernel. | Apache-2.0 |
| [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) | vLLM-style engine written from scratch in about 1,200 lines of Python, with prefix caching, tensor parallelism and CUDA graphs. | MIT |
| [PainlessInferenceAcceleration](https://github.com/alipay/PainlessInferenceAcceleration) | Toolkit with the FLOOD pipeline-parallel inference framework and the LOOKAHEAD trie-cache speculative decoding framework for LLMs. | MIT |
| [Punica](https://github.com/punica-ai/punica) | Research system for serving many LoRA-finetuned LLMs on one shared pretrained model using a segmented gather matrix-vector CUDA kernel; the repository is archived. | Apache-2.0 |
| [qwen600.cu](https://github.com/yassa9/qwen600) | Educational static single-batch CUDA inference engine for the Qwen3-0.6B instruct model in bf16. | MIT |
| [RedKnot](https://github.com/rednote-machine-learning/RedKnot) | Research project on long-context LLM serving with head-aware KV reuse, with development branches built on DeepInfer, SGLang and vLLM. | Apache-2.0 |
| [Resin](https://github.com/ekzhang/resin) | Experimental library of building blocks for LLM inference engines: a Rust scheduler, KV cache and metrics server paired with Python runners holding model-specific kernels. | Apache-2.0 |
| [Sarathi-Serve](https://github.com/microsoft/sarathi-serve) | LLM serving framework from an OSDI 2024 paper, tested on H100 and A100 GPUs. | Apache-2.0 |
| [ShadowKV](https://github.com/ByteDance-Seed/ShadowKV) | Research code for training-free long-context LLM inference that keeps compressed KV cache on GPU and offloads the rest. | Apache-2.0 |
| [SSD](https://github.com/tanishqkumar/ssd) | Lightweight inference engine with a reference implementation of speculative speculative decoding, which runs drafting and verification in parallel on separate hardware. | MIT |
| [SwiftInfer](https://github.com/hpcaitech/SwiftInfer) | Implementation of Streaming-LLM with attention sinks for long-input inference, built on the TensorRT-LLM API with a Llama example. | Apache-2.0 |
| [SwiftLLM](https://github.com/interestingLSY/swiftLLM) | Compact LLM inference system in about 2k lines of Python, built for systems research. | Apache-2.0 |
| [tiny-llm](https://github.com/skyzh/tiny-llm) | Hands-on course and implementation of LLM inference on Apple Silicon that loads a Qwen3 model and generates text, adding kernels and serving components step by step. | Apache-2.0 |
| [tiny-vllm](https://github.com/jmaczan/tiny-vllm) | Educational LLM inference server in C++ and CUDA, a smaller sibling of vLLM, together with a course that walks through implementing it. | Apache-2.0 |
| [vAttention](https://github.com/microsoft/vattention) | Research KV-cache memory manager for LLM serving that uses CUDA virtual memory APIs, shipped with a modified Sarathi-Serve for comparison with PagedAttention. | MIT |

## Distributed serving infrastructure

Orchestration, request routing, disaggregated prefill and decode, and KV-cache layers that run engines across many GPUs and nodes.

| Engine | Description | License |
| --- | --- | --- |
| [AI Horde](https://github.com/Haidra-Org/AI-Horde) | Community-run service that distributes image and text generation requests to volunteer GPU workers, with a REST API and an OpenAI-compatible endpoint. | AGPL-3.0 |
| [AIBrix](https://github.com/vllm-project/aibrix) | Kubernetes control plane for LLM inference that routes requests from live engine state to vLLM, SGLang or TensorRT-LLM and handles autoscaling and LoRA adapters. | Apache-2.0 |
| [CacheRoute](https://github.com/AstraNetLab/CacheRoute) | LLM scheduling framework built on vLLM and LMCache for flexible KV cache reuse across LLM systems. | Apache-2.0 |
| [GPUStack](https://github.com/gpustack/gpustack) | GPU cluster manager that configures inference engines such as vLLM, SGLang and TensorRT-LLM across clusters, with prefill/decode disaggregation and APIs for LLM, voice, image and video models. | Apache-2.0 |
| [InfiniStore](https://github.com/bytedance/InfiniStore) | KV store for LLM inference clusters that transfers and reuses KV cache between prefill and decode nodes or acts as an extra cache pool, integrated with vLLM through LMCache. | Apache-2.0 |
| [KubeAI](https://github.com/kubeai-project/kubeai) | Kubernetes operator that deploys and scales LLM, embedding, reranking and speech-to-text model servers, operating vLLM, Ollama and FasterWhisper. | Apache-2.0 |
| [kvcached](https://github.com/ovg-project/kvcached) | KV cache library for LLM serving on shared GPUs that gives elastic, demand-driven KV allocation via virtual memory; integrates with vLLM and SGLang. | Apache-2.0 |
| [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) | Kubernetes APIs LeaderWorkerSet and DisaggregatedSet for deploying multi-host and disaggregated LLM inference workloads, co-designed with llm-d. | Apache-2.0 |
| [llm-d](https://github.com/llm-d/llm-d) | Kubernetes serving stack above vLLM and SGLang with prefix-cache-aware routing, tiered KV-cache management and prefill/decode disaggregation. | Apache-2.0 |
| [llmaz](https://github.com/InftyAI/llmaz) | Alpha inference platform for LLMs on Kubernetes that integrates with inference backends such as vLLM, SGLang and llama.cpp. | Apache-2.0 |
| [Llumnix (Ray-based v0)](https://github.com/llumnix-project/llumnix-ray) | Multi-instance LLM serving system with a Ray-based architecture for scheduling requests across instances, suited to local deployments and scheduling experiments. | Apache-2.0 |
| [LMCache](https://github.com/LMCache/LMCache) | KV cache management layer for scalable LLM inference that plugs into LLM serving engines. | Apache-2.0 |
| [ModelSphere](https://github.com/modelsphere/modelsphere) | LLM inference platform that deploys SGLang and vLLM on Kubernetes across heterogeneous accelerators, with auto scaling, prefill/decode disaggregation and a shared KV cache pool. | Apache-2.0 |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | KVCache-centric disaggregated architecture for LLM serving from Moonshot AI, with a transfer engine published on PyPI for CUDA, non-CUDA and NPU builds. | Apache-2.0 |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Datacenter-scale orchestration layer that turns SGLang, TensorRT-LLM or vLLM into a multi-node service with KV-aware routing and disaggregated prefill and decode. | Apache-2.0 |
| [NVIDIA Personal AI Router](https://github.com/NVIDIA/Personal-AI-Router) | Local router that discovers computers on a network, manages their inference engines and sends each request to a suitable node via Ollama, OpenAI and Anthropic APIs. | Apache-2.0 |
| [OME](https://github.com/ome-projects/ome) | Kubernetes operator for LLM serving that manages models, selects runtimes and deploys engines such as SGLang with prefill-decode disaggregation and multi-node inference. | Apache-2.0 |
| [Paddler](https://github.com/intentee/paddler) | LLM load balancer and serving platform with a built-in llama.cpp engine, dynamically added agents for autoscaling, request buffering and model swapping. | Apache-2.0 |
| [ServerlessLLM](https://github.com/ServerlessLLM/ServerlessLLM) | System for deploying multiple LLMs on shared GPUs with fast model loading, run as a cluster with a deploy CLI and a store for torch checkpoints. | Apache-2.0 |
| [Unified Cache Manager](https://github.com/ModelEngine-Group/unified-cache-management) | KV cache layer between inference engines and storage that manages reuse, placement and movement of cache, including prefill/decode transfer. | MIT |
| [vLLM Production Stack](https://github.com/vllm-project/production-stack) | Reference implementation of a Kubernetes inference stack on top of vLLM, with request routing, KV cache offloading and a metrics dashboard. | Apache-2.0 |

## Model servers and serving frameworks

General-purpose servers and frameworks that put models from many frameworks behind an API.

| Engine | Description | License |
| --- | --- | --- |
| [BentoML](https://github.com/bentoml/BentoML) | Python library for building online serving systems and inference APIs for any AI model, with dynamic batching, multi-model pipelines and Docker or Kubernetes deployment. | Apache-2.0 |
| [BlindAI](https://github.com/mithril-security/blindai) | Server and Python client for querying and deploying AI models inside hardware Trusted Execution Environments to keep inputs confidential; the project is no longer actively maintained. | Apache-2.0 |
| [DeepDetect](https://github.com/jolibrain/deepdetect) | Deep learning runtime, CLI and REST server for Torch and TensorRT that serves models for images, text, tabular data, time series and segmentation. | LGPL-3.0 |
| [dl\_inference](https://github.com/wuba/dl_inference) | Inference service from 58.com that serves TensorFlow, PyTorch and Caffe models, including TensorRT-optimized ones, from a model directory with multi-node load balancing and a unified RPC interface. | Apache-2.0 |
| [Flama](https://github.com/vortico/flama) | Python framework that serves predictive and generative models as production APIs on a Rust-powered core. | Apache-2.0 |
| [Inference](https://github.com/roboflow/inference) | Self-hosted computer vision inference server with Workflows for cameras and edge devices; enterprise directories and bundled models use separate licenses. | Apache-2.0 |
| [KServe](https://github.com/kserve/kserve) | Kubernetes platform for serving generative and predictive models from multiple frameworks, with vLLM and llm-d backends and an OpenAI-compatible inference protocol. | Apache-2.0 |
| [LitServe](https://github.com/Lightning-AI/LitServe) | Minimal Python framework for building custom AI inference servers with control over batching, routing, streaming and multi-GPU autoscaling, usable with any PyTorch model or vLLM. | Apache-2.0 |
| [MLServer](https://github.com/SeldonIO/MLServer) | Inference server for machine learning models over REST and gRPC, compatible with the KFServing V2 Dataplane, with multi-model serving and parallel inference workers. | Apache-2.0 |
| [Mosec](https://github.com/mosecorg/mosec) | Model serving framework with a Rust web layer and Python interface, offering dynamic batching and pipelined CPU/GPU stages for any ML framework. | Apache-2.0 |
| [Multi Model Server](https://github.com/awslabs/multi-model-server) | Archived tool for serving deep learning models trained in any framework over HTTP endpoints, with a server CLI and prebuilt Docker images. | Apache-2.0 |
| [OpenLLM](https://github.com/bentoml/OpenLLM) | CLI that runs open-source or custom LLMs as OpenAI-compatible API endpoints with a single command, with a built-in chat UI. | Apache-2.0 |
| [Pinferencia](https://github.com/underneathall/pinferencia) | Python model inference server that serves any model, even a single function, with a few extra lines of code. | Apache-2.0 |
| [PyTriton](https://github.com/triton-inference-server/pytriton) | Flask/FastAPI-like Python framework for serving models and Python functions through NVIDIA Triton Inference Server. | Apache-2.0 |
| [Ray Serve](https://github.com/ray-project/ray) | Model serving library built on Ray with model composition, autoscaling and LLM serving APIs; the repository covers all of Ray. | Apache-2.0 |
| [SIE](https://github.com/superlinked/sie) | Inference server that exposes embedding, retrieval, document conversion, structured output and chat models through one OpenAI-compatible API, with Kubernetes and Helm configs. | Apache-2.0 |
| [TensorFlow Serving](https://github.com/tensorflow/serving) | Serving system that manages versions of trained models and exposes gRPC and HTTP inference endpoints, with TensorFlow integration and support for other model types. | Apache-2.0 |
| [TorchServe](https://github.com/pytorch/serve) | Tool for serving and scaling PyTorch models in production; the README states it is no longer actively maintained. | Apache-2.0 |
| [transformer-deploy](https://github.com/ELS-RD/transformer-deploy) | Command-line tool that optimizes Hugging Face Transformer models and deploys them for production using ONNX Runtime, TensorRT and Triton Inference Server. | Apache-2.0 |
| [Triton Inference Server](https://github.com/triton-inference-server/server) | Inference server that deploys models from TensorRT, PyTorch, ONNX, OpenVINO, Python and other frameworks on NVIDIA GPUs, x86 and ARM CPUs, or AWS Inferentia. | BSD-3-Clause |
| [Truss](https://github.com/basetenlabs/truss) | CLI and Python model-serving framework that packages model code and dependencies and serves models built with transformers, diffusers, vLLM, SGLang or TensorRT-LLM. | MIT |
| [Xinference](https://github.com/xorbitsai/inference) | Distributed inference platform that runs built-in language, vision, embedding, reranking, image, audio and video models on hardware from a laptop to a cluster. | Apache-2.0 |

## General-purpose inference runtimes

Run trained neural networks from formats such as ONNX and TFLite on servers, PCs and edge devices.

| Engine | Description | License |
| --- | --- | --- |
| [Adlik](https://github.com/Adlik/Adlik) | End-to-end framework that compiles deep learning models and deploys them with an inference engine in cloud containers and on embedded devices. | Apache-2.0 |
| [Anakin](https://github.com/PaddlePaddle/Anakin) | Cross-platform inference engine from Baidu for neural networks on GPU, x86 and ARM, with graph fusion, memory reuse and NVIDIA TensorRT integration; the repository is archived. | Apache-2.0 |
| [Bolt](https://github.com/huawei-noah/bolt) | Light-weight deep learning library for deploying neural networks, automating the deployment pipeline across heterogeneous devices. | MIT |
| [FlashRT](https://github.com/flashrt-project/FlashRT) | Realtime inference engine for small-batch latency-sensitive workloads such as robot policies and driving models, with CUDA, HIP and AscendC backends. | Apache-2.0 |
| [frugally-deep](https://github.com/Dobiasd/frugally-deep) | Header-only C++ library that runs Keras models for inference without linking TensorFlow. | MIT |
| [InfiniTensor](https://github.com/InfiniTensor/InfiniTensor) | Runtime that imports ONNX computation graphs and executes them on a native CPU runtime or on accelerators through InfiniOps and InfiniRT. | Apache-2.0 |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) | Google's on-device runtime for ML and GenAI on edge platforms with GPU and NPU acceleration, successor to TensorFlow Lite. | Apache-2.0 |
| [Msnhnet](https://github.com/msnh2012/Msnhnet) | C++ mini inference framework inspired by darknet and PyTorch, with optional OpenBLAS and support for Windows, Linux and macOS. | MIT |
| [ncnn](https://github.com/Tencent/ncnn) | Neural network inference framework for mobile, embedded and desktop with CPU and Vulkan GPU backends and pnnx for converting PyTorch and ONNX models. | BSD-3-Clause |
| [Neuropod](https://github.com/uber/neuropod) | Library with a uniform interface for running deep learning models from TensorFlow, PyTorch, TorchScript, Keras and Ludwig in C++ and Python. | Apache-2.0 |
| [nndeploy](https://github.com/nndeploy/nndeploy) | AI deployment framework with visual workflows that integrates 13 inference frameworks for desktop, mobile and edge devices. | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Cross-platform inference and training accelerator for ONNX models, with execution providers for CPUs, GPUs and NPUs and bindings for many languages. **Repository unavailable:** Microsoft made its ONNX Runtime repositories private around 2026-11-18 while investigating malicious content. | MIT |
| [onnx-go](https://github.com/oramasearch/onnx-go) | Go library that decodes ONNX models into a computation backend such as Gorgonia so they can be run from Go code. | MIT |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Toolkit for optimizing and deploying deep learning inference for models from PyTorch, TensorFlow, ONNX and other frameworks on x86 and ARM CPUs, Intel GPUs and AI accelerators. | Apache-2.0 |
| [PPLNN](https://github.com/OpenPPL/ppl.nn) | Deep-learning inference engine from OpenPPL that runs ONNX models and includes LLM features. | Apache-2.0 |
| [RTen](https://github.com/robertknight/rten) | Machine learning runtime written in Rust that runs ONNX models trained in frameworks such as PyTorch. | Apache-2.0 |
| [RTNeural](https://github.com/jatinchowdhury18/RTNeural) | Lightweight C++ neural network inference engine designed for real-time systems, especially real-time audio processing. | BSD-3-Clause |
| [TNN](https://github.com/Tencent/TNN) | Neural network inference framework from Tencent Youtu Lab for mobile, desktop and server, with ARM, OpenCL, Metal, NPU, X86 and CUDA backends. | BSD-3-Clause |
| [tract](https://github.com/sonos/tract) | Rust inference engine that loads ONNX and NNEF models and runs them on embedded ARM CPUs, NVIDIA and Apple GPUs, WebAssembly and desktop systems. | Apache-2.0 OR MIT |
| [TurboTransformers](https://github.com/Tencent/TurboTransformers) | Runtime for transformer encoder and decoder inference on CPU and GPU with Python and C++ APIs, variable-length inputs and smart batching. | BSD-3-Clause |
| [Wonnx](https://github.com/webonnx/wonnx) | GPU-accelerated ONNX inference runtime written in Rust that runs natively through Vulkan, Metal and DX12 and on the web; the repository is archived. | Apache-2.0 |

## Inference compilers

Compile models into optimized code or kernels for a target device.

| Engine | Description | License |
| --- | --- | --- |
| [AITemplate](https://github.com/facebookincubator/AITemplate) | Python framework that renders neural networks into CUDA or HIP C++ code for inference on NVIDIA and AMD GPUs, compiling each model into a self-contained binary. | Apache-2.0 |
| [Apache TVM](https://github.com/apache/tvm) | Open machine learning compilation framework that optimizes models and generates code for CPUs, GPUs and other accelerators. | Apache-2.0 |
| [BladeDISC](https://github.com/alibaba/BladeDISC) | Dynamic shape compiler for machine learning workloads with TensorFlow and PyTorch front ends. | Apache-2.0 |
| [Buddy MLIR](https://github.com/buddy-compiler/buddy-mlir) | MLIR-based compiler framework bridging domain-specific languages to domain-specific architectures. | Apache-2.0 |
| [Hidet](https://github.com/hidet-org/hidet) | Python deep learning compiler that compiles PyTorch and ONNX models end to end into CUDA kernels, targeting inference on NVIDIA GPUs. | Apache-2.0 |
| [hls4ml](https://github.com/fastmachinelearning/hls4ml) | Python package that translates trained machine learning models into FPGA firmware through high-level synthesis for ultra-low-latency inference. | Apache-2.0 |
| [Hummingbird](https://github.com/microsoft/hummingbird) | Library that compiles trained traditional ML models (scikit-learn, LightGBM, XGBoost) into tensor computations for PyTorch, ONNX or TVM execution. | MIT |
| [IREE](https://github.com/iree-org/iree) | MLIR-based end-to-end compiler and runtime that lowers ML models to a unified IR for datacenter, mobile and edge deployment. | Apache-2.0 WITH LLVM-exception |
| [Luminal](https://github.com/luminal-ai/luminal) | General-purpose inference compiler written in Rust, with a reference runtime. | Apache-2.0 |
| [MagiCompiler](https://github.com/SandAI-org/MagiCompiler) | Compiler and runtime framework on top of torch.compile that does whole-graph compilation for multi-modality inference and FSDP-aware training. | Apache-2.0 |
| [nGraph](https://github.com/NervanaSystems/ngraph) | Archived graph library for running models from popular frameworks with Python wheels; development moved to OpenVINO. Superseded by [OpenVINO](https://github.com/openvinotoolkit/openvino). | Apache-2.0 |
| [ONNX-MLIR](https://github.com/onnx/onnx-mlir) | Compiler that lowers ONNX graphs through MLIR to LLVM bytecode and C or Java libraries, with Python, C, C++ and Java runtimes and support for IBM Telum accelerators. | Apache-2.0 |
| [Timber](https://github.com/kossisoroyce/timber) | Ahead-of-time compiler that turns XGBoost, LightGBM, scikit-learn, CatBoost and ONNX tree and linear models into native C99 inference code. | Apache-2.0 |
| [Torch-TensorRT](https://github.com/pytorch/TensorRT) | Compiler that brings NVIDIA TensorRT to PyTorch, usable through torch.compile or as a model export path for NVIDIA GPUs. | BSD-3-Clause |
| [XLA](https://github.com/openxla/xla) | Machine learning compiler that optimizes models from PyTorch, TensorFlow and JAX for execution on GPUs, CPUs and ML accelerators. | Apache-2.0 |

## Speech and audio

Engines for speech recognition, text-to-speech and other audio models.

| Engine | Description | License |
| --- | --- | --- |
| [Argmax Open-Source SDK](https://github.com/argmaxinc/argmax-oss-swift) | Swift SDK of on-device inference frameworks: WhisperKit for speech-to-text, SpeakerKit for speaker diarization and TTSKit for text-to-speech. | MIT |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | C++ audio inference framework built on ggml that runs TTS, ASR, music generation, voice cloning and other audio models locally through a CLI, server API and WebUI. | Apache-2.0 |
| [bark.cpp](https://github.com/PABannier/bark.cpp) | Plain C/C++ inference of Suno's Bark text-to-speech model with AVX support and CPU and GPU backends, built on ggml. | MIT |
| [Coqui STT](https://github.com/coqui-ai/STT) | Speech-to-text toolkit for training and deploying models across platforms, with pre-trained models; no longer actively maintained. | MPL-2.0 |
| [Coqui TTS](https://github.com/coqui-ai/TTS) | Text-to-speech library with pretrained models in 1100+ languages and XTTS streaming, plus tools for training and fine-tuning. | MPL-2.0 |
| [DeepSpeech](https://github.com/mozilla/DeepSpeech) | Open-source speech-to-text engine based on Baidu's Deep Speech paper and TensorFlow; the project is discontinued. | MPL-2.0 |
| [DragonianVoice](https://github.com/PriesiaMioShirakana/DragonianVoice) | ONNX-based C and C++ inference framework for TTS, singing voice conversion and singing voice synthesis models such as VITS, RVC and DiffSinger. | AGPL-3.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Reimplementation of OpenAI's Whisper speech recognition on the CTranslate2 engine, with 8-bit quantization on CPU and GPU. | MIT |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) | Swift SDK for local audio AI on Apple devices, running Core ML models for transcription, text-to-speech, voice activity detection and speaker diarization on the Neural Engine. | Apache-2.0 |
| [FunASR](https://github.com/modelscope/FunASR) | Speech recognition toolkit for offline, streaming and edge deployment, with VAD, punctuation, speaker pipelines and OpenAI-compatible serving. | MIT |
| [GENIE](https://github.com/High-Logic/Genie-TTS) | Inference engine for GPT-SoVITS text-to-speech (V2 and V2ProPlus) with ONNX model conversion and an API server, running on CPU. | MIT |
| [IndexTTS-vLLM](https://github.com/Ksuriuri/index-tts-vllm) | Reimplements the IndexTTS GPT model inference with vLLM for faster text-to-speech, with IndexTTS2 web UI and API support. | Apache-2.0 |
| [Izwi](https://github.com/izwi-ai/izwi) | Runs speech recognition, text-to-speech, voice chat and chat models locally, with a desktop app, web UI, CLI and an OpenAI-compatible server. | Apache-2.0 |
| [Julius](https://github.com/julius-speech/julius) | Large vocabulary continuous speech recognition decoder using word N-gram language models and HMM acoustic models, for Linux, Windows, Mac and Android. | BSD-3-Clause |
| [MaryTTS](https://github.com/marytts/marytts) | Multilingual client-server text-to-speech platform written in pure Java. | LGPL-3.0 |
| [MLX-Audio](https://github.com/Neywa-Labs/mlx-audio) | Library for running text-to-speech, speech-to-text, speech-to-speech, music generation and video-to-audio models on Apple Silicon using MLX. | MIT |
| [MLXAudio](https://github.com/Neywa-Labs/mlx-audio-swift) | Modular Swift SDK for audio models on Apple Silicon using MLX, including text-to-speech, speech-to-text and audio codec models. | MIT |
| [Moonshine Voice](https://github.com/moonshine-ai/moonshine) | On-device speech-to-text and text-to-speech toolkit with Python, JavaScript/WASM, iOS, Android, desktop and Raspberry Pi libraries; some non-English models are non-commercial. | MIT |
| [OuteTTS](https://github.com/edwko/OuteTTS) | Python interface for running OuteTTS text-to-speech models with several inference backends. | Apache-2.0 |
| [parakeet.cpp](https://github.com/Frikallo/parakeet.cpp) | C++ speech recognition engine for NVIDIA Parakeet models, built on the axiom tensor library with Metal GPU acceleration. | MIT |
| [Phonon](https://github.com/fermionresearch/phonon) | Speech recognition engine that runs Phonon models on Apple silicon via MLX, on CPUs and on NVIDIA GPUs, with a CLI, live microphone mode and OpenAI-compatible server. | Apache-2.0 |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | Fast, local neural text-to-speech engine that embeds espeak-ng for phonemization, installable as the piper-tts Python package. | GPL-3.0 |
| [Piper (rhasspy)](https://github.com/rhasspy/piper) | Original fast, local neural text-to-speech system. Superseded by [Piper](https://github.com/OHF-Voice/piper1-gpl). | MIT |
| [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) | Small speaker-independent continuous speech recognition engine from Carnegie Mellon University, built with CMake for Linux and Windows. | BSD-2-Clause |
| [pocketsphinx-go](https://github.com/xlab/pocketsphinx-go) | Go bindings for the CMU PocketSphinx speech recognition engine. | MIT |
| [Rapid ASR](https://github.com/RapidAI/RapidASR) | Cross-platform Paraformer speech recognition converted for ONNX Runtime. Superseded by [FunASR](https://github.com/modelscope/FunASR). | MIT |
| [sherpa](https://github.com/k2-fsa/sherpa) | Speech-to-text inference framework on PyTorch for transducer and CTC models, with C++ and Python APIs. | Apache-2.0 |
| [sherpa-ncnn](https://github.com/k2-fsa/sherpa-ncnn) | Real-time speech recognition and voice activity detection with next-gen Kaldi on ncnn, offline, on all platforms ncnn supports. | Apache-2.0 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Speech toolkit for recognition, synthesis, speaker diarization, VAD, enhancement and source separation that runs on Android, iOS, Windows, macOS, Linux and HarmonyOS. | Apache-2.0 |
| [Speaches](https://github.com/speaches-ai/speaches) | OpenAI API-compatible server for streaming transcription, translation and speech generation, using faster-whisper for speech-to-text. | MIT |
| [Speech Swift](https://github.com/soniqo/speech-swift) | Swift package for on-device speech recognition, synthesis and understanding on Apple Silicon using MLX Swift and CoreML; some bundled model weights are non-commercial. | Apache-2.0 |
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | C++ command and library on ggml for speech synthesis, speech recognition, voice activity detection and speaker diarization on CPU, Metal and Vulkan. | MIT |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) | C/C++ speech-to-text library that runs 16 model families from GGUF files on the ggml runtime, with Metal, Vulkan, CUDA and CPU backends. | MIT |
| [Useful Transformers](https://github.com/moonshine-ai/useful-transformers) | Library for running Transformer models on low-cost edge processors, with an initial implementation of OpenAI Whisper transcription on the Rockchip RK3588 NPU. | GPL-3.0 |
| [Vosk](https://github.com/alphacep/vosk-api) | Offline speech recognition toolkit with small models for 20+ languages, a streaming API and bindings for Python, Java, Node.js, C#, Rust, Go and others. | Apache-2.0 |
| [Voxtral Mini 4B Realtime (Rust)](https://github.com/TrevorS/voxtral-mini-realtime-rs) | Pure Rust implementation of Mistral's Voxtral Mini 4B Realtime for streaming speech recognition and text-to-speech, running natively and in the browser. | Apache-2.0 |
| [WeNet](https://github.com/wenet-e2e/wenet) | End-to-end speech recognition toolkit with a Python package and a runtime for production deployment. | Apache-2.0 |
| [Whisper (Const-me)](https://github.com/Const-me/Whisper) | Windows port of whisper.cpp with GPU-accelerated Whisper speech recognition via Direct3D; unmaintained since 2023. | MPL-2.0 |
| [Whisper ASR Webservice](https://github.com/ahmetoner/whisper-asr-webservice) | Self-hosted REST API in Docker for speech recognition, translation and language identification with Whisper, Faster Whisper and WhisperX engines on CPU or NVIDIA GPU. | MIT |
| [Whisper JAX](https://github.com/sanchit-gandhi/whisper-jax) | JAX implementation of OpenAI Whisper for CPU, GPU and TPU, runnable standalone or as an inference endpoint. | Apache-2.0 |
| [Whisper Turbo](https://github.com/FL33TW00D/whisper-turbo) | Cross-platform Whisper implementation that runs client-side in the browser or in Electron apps on WebGPU, built on the Ratchet Rust library. | Apache-2.0 |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Dependency-free C/C++ inference of OpenAI's Whisper speech recognition model, optimized for Apple silicon, x86 and GPUs. | MIT |
| [WhisperLive](https://github.com/collabora/WhisperLive) | Real-time transcription server and client based on OpenAI Whisper, for live microphone audio and recorded files. | MIT |
| [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | Local real-time speech-to-text with streaming ASR, speaker diarization and translation, serving OpenAI- and Deepgram-compatible APIs. | Apache-2.0 |
| [WhisperS2T](https://github.com/shashikg/WhisperS2T) | Speech-to-text pipeline for Whisper models with multiple inference backends including CTranslate2 and TensorRT-LLM, plus transcript export to txt, json, tsv, srt and vtt. | MIT |
| [WhisperX](https://github.com/m-bain/whisperX) | Speech recognition pipeline on faster-whisper with batched inference, word-level timestamps from wav2vec2 alignment and speaker diarization. | BSD-2-Clause |
| [Willow Inference Server](https://github.com/toverainc/willow-inference-server) | Self-hosted inference server for Whisper speech recognition, text-to-speech and LLMs on CUDA GPUs or CPU, reachable over REST, WebRTC and WebSockets. | Apache-2.0 |
| [xn-ptts](https://github.com/gradium-ai/xn-ptts) | Rust text-to-speech runtime for the Phonon model that runs on phones, laptops, browsers and local services without PyTorch. | Apache-2.0 |

## Image and video generation

Engines for diffusion and other image and video generation models.

| Engine | Description | License |
| --- | --- | --- |
| [ADI](https://github.com/Windsander/ADI-Stable-Diffusion) | C++17 library and CLI that runs Stable Diffusion, SD3.5, FLUX and SVD ONNX models through ONNXRuntime without Python at inference time. | GPL-3.0 |
| [Cache-DiT](https://github.com/vipshop/cache-dit) | PyTorch-native inference engine for diffusion transformers with caching, parallelism, quantization and CPU offload. | Apache-2.0 |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Node-graph engine and GUI for running diffusion models locally for image, video, 3D and audio generation, with weight streaming for low-VRAM GPUs. | GPL-3.0 |
| [Diffusers](https://github.com/huggingface/diffusers) | Library of pretrained diffusion pipelines for generating images, audio and 3D molecular structures, with interchangeable noise schedulers and few-line inference. | Apache-2.0 |
| [DistriFusion](https://github.com/mit-han-lab/distrifuser) | Research code for a training-free method that runs diffusion model inference in parallel across multiple GPUs for high-resolution images. | MIT |
| [FastVideo](https://github.com/hao-ai-lab/FastVideo) | Unified post-training and real-time inference framework for video generation, supporting full and LoRA finetuning, distillation and sparse attention. | Apache-2.0 |
| [h3-metal](https://github.com/antirez/h3.c) | Native Metal inference for the MiniMax-H3 model on Apple Silicon, supporting prompt-to-video/audio and first/last-frame conditioning. | MIT |
| [InvokeAI](https://github.com/invoke-ai/InvokeAI) | Creative engine and web UI for generating images with diffusion models locally, with workflows and node-based pipelines. | Apache-2.0 |
| [LightX2V](https://github.com/ModelTC/LightX2V) | Inference framework for image, video and multimodal models covering generation, editing, restoration and super-resolution. | Apache-2.0 |
| [Maple Diffusion](https://github.com/madebyollin/maple-diffusion) | Swift implementation that runs Stable Diffusion locally on macOS and iOS using MPSGraph instead of Python. | MIT |
| [MFLUX](https://github.com/mflux-community/mflux) | Line-by-line MLX ports of generative image models from Hugging Face Diffusers and Transformers that run locally on Macs. | MIT |
| [MLX-Video](https://github.com/Blaizzy/mlx-video) | Python package for inference and finetuning of image, video and audio generation models on Macs using MLX. | MIT |
| [Mochi Diffusion](https://github.com/MochiDiffusion/MochiDiffusion) | Native macOS app that generates images locally and offline using Apple's Core ML Stable Diffusion implementation. | GPL-3.0 |
| [Native Diffusion](https://github.com/mortenjust/native-diffusion) | Swift package that runs Stable Diffusion locally on macOS and iOS with MPSGraph, adding image-to-image generation to the Maple Diffusion pipeline. | MIT |
| [Nunchaku](https://github.com/nunchux-ai/nunchaku) | Inference engine for 4-bit quantized diffusion models based on SVDQuant, with Python APIs and ComfyUI nodes with LoRA support. | Apache-2.0 |
| [OneDiff](https://github.com/siliconflow/onediff) | Acceleration library for diffusion models with PyTorch compilation tools and optimized GPU kernels, integrating with Hugging Face diffusers and ComfyUI. | Apache-2.0 |
| [SD.Next](https://github.com/vladmandic/sdnext) | Web interface that runs diffusion models for image and video generation and editing on NVIDIA, AMD, Intel, Apple Silicon or CPU setups. | Apache-2.0 |
| [Stable Diffusion web UI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) | Gradio web interface for running Stable Diffusion locally, with txt2img, img2img, inpainting, outpainting and extension support. | AGPL-3.0 |
| [Stable Diffusion-NCNN](https://github.com/EdVince/Stable-Diffusion-NCNN) | C++ implementation of Stable Diffusion on the ncnn framework that supports text-to-image and image-to-image. | BSD-3-Clause |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | Pure C/C++ inference for diffusion models such as Stable Diffusion, Flux and Wan. | MIT |
| [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion) | Research framework that accelerates video diffusion generation with sparse-linear attention and step distillation, with checkpoints for Wan models. | Apache-2.0 |
| [Web Stable Diffusion](https://github.com/mlc-ai/web-stable-diffusion) | Research prototype that runs Stable Diffusion entirely in the browser with no server support. | Apache-2.0 |
| [WorldFoundry](https://github.com/OpenEnvision/WorldFoundry) | Inference and evaluation framework that runs many world models, including video generation, through one CLI, Python API and browser workspace. | Apache-2.0 |
| [xDiT](https://github.com/xdit-project/xDiT) | Inference engine for image, video and audiovisual diffusion transformers on one or more devices, with a CLI that configures parallel execution. | Apache-2.0 |

## Embeddings and reranking

Servers and libraries optimized for embedding, reranking and classification models.

| Engine | Description | License |
| --- | --- | --- |
| [CLIP-as-service](https://github.com/jina-ai/clip-as-service) | Embedding server and client for images and sentences using CLIP models, as the separate clip-server and clip-client Python packages. | Apache-2.0 |
| [EmbedAnything](https://github.com/StarlightSearch/EmbedAnything) | Rust embedding pipeline for text, images, audio and PDFs that runs models through Candle or ONNX backends without PyTorch, with GPU support. | Apache-2.0 |
| [FastEmbed](https://github.com/qdrant/fastembed) | Python library for generating text embeddings with ONNX Runtime, usable without a GPU and with an optional GPU package. | Apache-2.0 |
| [FastEmbed-rs](https://github.com/anush008/fastembed-rs) | Rust library for generating vector embeddings and reranking locally with ONNX Runtime. | Apache-2.0 |
| [Infinity](https://github.com/michaelfeil/infinity) | Server for embeddings, reranking, classification and typed decision models through a REST API; the v3 server is written in Rust on LibTorch and a Python v2 server also exists. | MIT |
| [Sentence Transformers](https://github.com/huggingface/sentence-transformers) | Framework for computing embeddings and reranking scores with over 15,000 pretrained models, and for training embedding and reranker models. | Apache-2.0 |
| [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) | Hugging Face's high-throughput server for text embedding, reranking and sequence classification models. | Apache-2.0 |

## Decision models

Engines for typed-decision models that return calibrated probabilities over a fixed set of answers instead of generating text.

| Engine | Description | License |
| --- | --- | --- |
| [@receptron/laya](https://github.com/receptron/laya) | Node.js and TypeScript runner for the Laya decision model on ONNX Runtime that returns calibrated probabilities for typed questions in one forward pass. | MIT |
| [AnyJev](https://github.com/nokia-applied-research/AnyJev) | Turns an LLM into a decision model that returns a typed answer with option probabilities in one forward pass, running on transformers or vLLM. | Apache-2.0 |
| [basal](https://github.com/rkinas/basal) | Server for basal typed-decision models that answer choice, yes/no and score questions about Polish or English input with calibrated probabilities, on NVIDIA GPUs and Apple silicon. | Apache-2.0 |
| [Flide](https://github.com/OmniJev/Flide) | Inference server for Jev-style decision models using state forking, running on NVIDIA and AMD Instinct GPUs and Apple silicon Macs. | Apache-2.0 |
| [jevos](https://github.com/feder-cr/jev) | CPU decision-model server that answers yes/no, multiple-choice and score questions about a text with a probability per answer, via a Jev-compatible API. | MIT |
| [Laya-CoreML](https://github.com/mizorewww/laya-coreml) | Runs Laya typed-decision weights as Core ML programs on the CPU, GPU or Neural Engine, returning calibrated probabilities for constrained questions without generating tokens. | Apache-2.0 |
| [Laya-MLX](https://github.com/mizorewww/laya-mlx) | MLX runtime for Laya typed decision models on Apple Silicon that returns calibrated probabilities for constrained questions without generating tokens. | Apache-2.0 |
| [Ollaya](https://github.com/ollaya-dev/ollaya) | Local daemon and CLI that pulls and serves open decision models behind a self-hosted, Jev-compatible API, returning calibrated probabilities for typed questions. | Apache-2.0 |
| [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision) | Inference engine and HTTP server for open decision models that return a probability for every option of typed choice, yes/no and score questions. | Apache-2.0 |
| [vegaml](https://github.com/NandhaKishorM/vegaml) | Python decision engine that returns calibrated probabilities, conformal answer sets and abstain flags over fixed answers, using a frozen language model as reader. | Apache-2.0 |

## Not included

Projects often described as inference engines that do not meet the [inclusion criteria](#inclusion-criteria).

| Project | Reason |
| --- | --- |
| [Burn](https://github.com/tracel-ai/burn) | General deep learning framework for training and inference, not a dedicated inference engine. |
| [Cactus engine](https://github.com/cactus-compute/engine) | Released under a custom Cactus Compute license that is not OSI-approved; the Cactus runtime is listed. |
| [Cake](https://github.com/evilsocket/cake) | Released under the FAIR license, which limits use to individuals and researchers. |
| [DeepSparse](https://github.com/neuralmagic/deepsparse) | Released under the Neural Magic DeepSparse Community License, which is not OSI-approved. |
| [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | Training-focused optimization library; its inference engine is listed as DeepSpeed-MII. |
| [FastFlowLM](https://github.com/ROCm/FastFlowLM) | Its only license covers the NPU kernel binaries and engine libraries, which it states are not open source. |
| [Fish Speech](https://github.com/fishaudio/fish-speech) | Released under the Fish Audio Community License, which is not OSI-approved. |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Kernel library that LLM serving engines build on, not an engine itself. |
| [ggml](https://github.com/ggml-org/ggml) | Tensor library underneath llama.cpp and whisper.cpp, not an engine itself. |
| [IndexTTS](https://github.com/index-tts/index-tts) | Released under the bilibili Model Use License Agreement, which is not OSI-approved; the index-tts-vllm reimplementation is listed. |
| [Kaldi](https://github.com/kaldi-asr/kaldi) | Speech recognition toolkit for research and training; Vosk, which builds offline recognition on Kaldi, is listed. |
| [Krasis](https://github.com/brontoguana/krasis) | Released under the Server Side Public License, which is not OSI-approved. |
| [LiteLLM](https://github.com/BerriAI/litellm) | Gateway that forwards requests to model APIs; it does not run models. |
| LM Studio | Closed-source desktop application. |
| [MLX](https://github.com/ml-explore/mlx) | General array framework for Apple silicon; engines built on it, such as MLX LM, are listed instead. |
| [Modular MAX](https://github.com/modular/modular) | Parts of MAX are licensed under the MAX License, which is not OSI-approved. |
| [NanoFlow](https://github.com/efeslab/Nanoflow) | The repository publishes no license. |
| [NVIDIA TensorRT](https://github.com/NVIDIA/TensorRT) | Only the plugins, ONNX parser and samples are open source; the core inference library is proprietary. |
| [Open WebUI](https://github.com/open-webui/open-webui) | Self-hosted chat platform that connects to engines such as Ollama rather than running LLMs itself. |
| [picoLLM](https://github.com/Picovoice/picollm) | The SDKs are Apache-2.0, but running models requires a Picovoice AccessKey. |
| [PyTorch](https://github.com/pytorch/pytorch) | General tensor framework; its deployment stacks, such as ExecuTorch, are listed instead. |
| [RunAnywhere SDKs](https://github.com/RunanywhereAI/runanywhere-sdks) | Released under the custom RunAnywhere License, which is not OSI-approved. |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | Released under the custom RustingStrata License, which reserves rights that OSI-approved licenses grant. |
| [Seldon Core 2](https://github.com/SeldonIO/seldon-core) | Licensed under the Business Source License 1.1 since version 2, which is not OSI-approved. |
| [StartLux Prism](https://github.com/StartLuxLabs/StartLux-Prism) | The repository publishes no license; StartLux-Decision is listed. |
| [TheWhisper](https://github.com/TheStageAI/TheWhisper) | Its optimized NVIDIA engines need a commercial license beyond a free tier for small organizations. |
| [Triton](https://github.com/triton-lang/triton) | Language and compiler for writing GPU kernels, not a model inference engine; Triton Inference Server is listed. |
| [Unsloth](https://github.com/unslothai/unsloth) | Fine-tuning library and studio that runs models through llama.cpp, which is listed. |
<!-- catalog:end -->

## Inclusion criteria

An entry must meet all of these:

1. **It runs inference.** Its main job is running trained machine-learning
   models: an engine, runtime, inference library, compiler, model server,
   packaged local runner, or a system that distributes inference across
   devices or servers.
2. **It is open source.** The code is public under an
   [OSI-approved license](https://opensource.org/licenses) (accepted ids:
   `OSI_LICENSES` in `scripts/catalog.py`, extended on demand), checked against
   the project's LICENSE file. When a project is also offered under other
   terms, such as a commercial license, the entry lists only its OSI-approved
   licenses.
3. **It is reusable.** It ships as software you can install and point at
   models through a CLI, an API or a library. Out of scope: courses and lists,
   chat front ends that call another engine, agents, API gateways, model
   converters, quantization toolkits, kernel and tensor libraries, and general
   tensor frameworks.
4. **It is notable.** The repository has at least 300 GitHub stars
   (`MIN_STARS` in `scripts/policy.py`). An entry listed below that floor
   says why in `notable_because`.

Archived and inactive projects stay listed while they meet the criteria. A
project whose repository becomes temporarily unavailable stays listed with the
reason shown, as ONNX Runtime has been since its repositories went private
around 2026-11-18. Notable projects that fail a criterion are listed with the
reason under [Not included](#not-included). Rule-based inference
engines (expert systems) and probabilistic programming are outside the scope
of this list.

## Contributing

1. Create a virtual environment with the pinned tools, using the Python version
   in `.python-version`:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`.
   `make` uses `.venv` when it exists.
2. Add or edit an `[[engine]]` entry in `data/engines/<category>.toml`, or a
   `[[project]]` entry in `data/excluded.toml`. The fields and their rules are
   defined once, in `scripts/catalog.py` (`ENGINE_SCHEMA` and the record
   classes); `make check` reports the entries that break them.
3. Run `make readme` to regenerate the list above, then `make check` and
   `GITHUB_TOKEN=$(gh auth token) make online`, which checks that every
   repository exists under that name, that its license matches and that it is
   notable, and open a pull request.

## License

[MIT](LICENSE)
