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
| [MLX LM](https://github.com/ml-explore/mlx-lm) | Python package for generating text with and fine-tuning LLMs on Apple silicon using MLX. | MIT |

## Mobile and embedded

Run models on phones, single-board computers, robots, wearables and microcontrollers.

| Engine | Description | License |
| --- | --- | --- |
| [ExecuTorch](https://github.com/pytorch/executorch) | PyTorch's stack for running models on phones, wearables, embedded systems and microcontrollers: export with torch.export, then run from C++, Python, Swift, Kotlin or JavaScript. | BSD-3-Clause |

## Browsers

Run models inside a web browser with WebGPU or WebAssembly, without a server.

| Engine | Description | License |
| --- | --- | --- |
| [WebLLM](https://github.com/mlc-ai/web-llm) | In-browser LLM inference engine accelerated with WebGPU, with an OpenAI-style JavaScript API. | Apache-2.0 |

## Inference libraries

Libraries for loading and running pretrained models from your own code.

| Engine | Description | License |
| --- | --- | --- |
| [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | Generative AI extension for ONNX Runtime that runs the generation loop for LLMs, including sampling and KV-cache management. **Repository unavailable:** Microsoft made its ONNX Runtime repositories private around 2026-11-18 while investigating malicious content. | MIT |

## Hardware-specific runtimes

Runtimes built for one vendor's accelerators.

| Engine | Description | License |
| --- | --- | --- |
| [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) | Library of generative AI pipelines for LLMs, vision-language, speech and image models on OpenVINO Runtime, for Intel CPUs, GPUs and NPUs. | Apache-2.0 |

## Model-specific engines

Engines written for one model or model family.

| Engine | Description | License |
| --- | --- | --- |
| [gemma.cpp](https://github.com/google/gemma.cpp) | Lightweight, standalone C++ inference engine for Google's Gemma models. | Apache-2.0 |

## Packaged local runners

Applications and servers that bundle an engine, download models and run them locally with little setup.

| Engine | Description | License |
| --- | --- | --- |
| [KoboldCpp](https://github.com/LostRuins/koboldcpp) | Single-file app for running GGUF models locally, built on llama.cpp, with a web UI and KoboldAI-, OpenAI- and Ollama-compatible APIs. | AGPL-3.0 |
| [Ollama](https://github.com/ollama/ollama) | Runs open models from a model library with one command, behind a CLI and a REST API, on macOS, Windows and Linux. | MIT |

## Research and educational implementations

Research prototypes from papers and compact implementations written for learning.

| Engine | Description | License |
| --- | --- | --- |
| [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) | vLLM-style engine written from scratch in about 1,200 lines of Python, with prefix caching, tensor parallelism and CUDA graphs. | MIT |

## Distributed serving infrastructure

Orchestration, request routing, disaggregated prefill and decode, and KV-cache layers that run engines across many GPUs and nodes.

| Engine | Description | License |
| --- | --- | --- |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Datacenter-scale orchestration layer that turns SGLang, TensorRT-LLM or vLLM into a multi-node service with KV-aware routing and disaggregated prefill and decode. | Apache-2.0 |

## Model servers and serving frameworks

General-purpose servers and frameworks that put models from many frameworks behind an API.

| Engine | Description | License |
| --- | --- | --- |
| [Ray Serve](https://github.com/ray-project/ray) | Model serving library built on Ray with model composition, autoscaling and LLM serving APIs; the repository covers all of Ray. | Apache-2.0 |

## General-purpose inference runtimes

Run trained neural networks from formats such as ONNX and TFLite on servers, PCs and edge devices.

| Engine | Description | License |
| --- | --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Cross-platform inference and training accelerator for ONNX models, with execution providers for CPUs, GPUs and NPUs and bindings for many languages. **Repository unavailable:** Microsoft made its ONNX Runtime repositories private around 2026-11-18 while investigating malicious content. | MIT |

## Inference compilers

Compile models into optimized code or kernels for a target device.

| Engine | Description | License |
| --- | --- | --- |
| [Apache TVM](https://github.com/apache/tvm) | Open machine learning compilation framework that optimizes models and generates code for CPUs, GPUs and other accelerators. | Apache-2.0 |

## Speech and audio

Engines for speech recognition, text-to-speech and other audio models.

| Engine | Description | License |
| --- | --- | --- |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Dependency-free C/C++ inference of OpenAI's Whisper speech recognition model, optimized for Apple silicon, x86 and GPUs. | MIT |

## Image and video generation

Engines for diffusion and other image and video generation models.

| Engine | Description | License |
| --- | --- | --- |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | Pure C/C++ inference for diffusion models such as Stable Diffusion, Flux and Wan. | MIT |

## Embeddings and reranking

Servers and libraries optimized for embedding, reranking and classification models.

| Engine | Description | License |
| --- | --- | --- |
| [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) | Hugging Face's high-throughput server for text embedding, reranking and sequence classification models. | Apache-2.0 |

## Decision models

Engines for typed-decision models that return calibrated probabilities over a fixed set of answers instead of generating text.

| Engine | Description | License |
| --- | --- | --- |
| [basal](https://github.com/rkinas/basal) | Server for basal typed-decision models that answer choice, yes/no and score questions about Polish or English input with calibrated probabilities, on NVIDIA GPUs and Apple silicon. | Apache-2.0 |

## Not included

Projects often described as inference engines that do not meet the [inclusion criteria](#inclusion-criteria).

| Project | Reason |
| --- | --- |
| [DeepSparse](https://github.com/neuralmagic/deepsparse) | Released under the Neural Magic DeepSparse Community License, which is not OSI-approved. |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Kernel library that LLM serving engines build on, not an engine itself. |
| [ggml](https://github.com/ggml-org/ggml) | Tensor library underneath llama.cpp and whisper.cpp, not an engine itself. |
| [LiteLLM](https://github.com/BerriAI/litellm) | Gateway that forwards requests to model APIs; it does not run models. |
| LM Studio | Closed-source desktop application. |
| [MLX](https://github.com/ml-explore/mlx) | General array framework for Apple silicon; engines built on it, such as MLX LM, are listed instead. |
| [Modular MAX](https://github.com/modular/modular) | Parts of MAX are licensed under the MAX License, which is not OSI-approved. |
| [NVIDIA TensorRT](https://github.com/NVIDIA/TensorRT) | Only the plugins, ONNX parser and samples are open source; the core inference library is proprietary. |
| [Open WebUI](https://github.com/open-webui/open-webui) | Self-hosted chat platform that connects to engines such as Ollama rather than running LLMs itself. |
| [PyTorch](https://github.com/pytorch/pytorch) | General tensor framework; its deployment stacks, such as ExecuTorch, are listed instead. |
| [Seldon Core 2](https://github.com/SeldonIO/seldon-core) | Licensed under the Business Source License 1.1 since version 2, which is not OSI-approved. |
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
