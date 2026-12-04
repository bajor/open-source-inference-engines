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
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2) | Inference library for running quantized LLMs on consumer GPUs with the EXL2 quantization format. Superseded by [ExLlamaV3](https://github.com/turboderp-org/exllamav3). | MIT |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | Inference library for running local LLMs on consumer GPUs, with EXL3 quantization based on QTIP and tensor- and expert-parallel inference. | MIT |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | LLM and multimodal inference in C/C++ with minimal setup on a wide range of hardware, GGUF quantization and an OpenAI-compatible server. | MIT |

## GPU servers

High-throughput engines for serving LLMs on datacenter GPUs and other accelerators.

| Engine | Description | License |
| --- | --- | --- |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Hugging Face's production LLM server with continuous batching, tensor parallelism and quantization; Hugging Face now recommends vLLM, SGLang, llama.cpp or MLX instead. | Apache-2.0 |
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput, memory-efficient LLM inference and serving engine with PagedAttention, continuous batching and an OpenAI-compatible API. | Apache-2.0 |

## CPU/GPU memory offloading

Engines that run models larger than GPU memory by offloading weights, activations or KV cache to CPU memory or disk.

| Engine | Description | License |
| --- | --- | --- |
| [FlexLLMGen](https://github.com/FMInference/FlexLLMGen) | Throughput-oriented LLM generation on a single GPU with limited memory, using IO-efficient offloading to CPU and disk plus compression; formerly FlexGen. | Apache-2.0 |

## Inference across multiple computers

Split one model across several machines or consumer devices connected over a network.

| Engine | Description | License |
| --- | --- | --- |
| [exo](https://github.com/exo-explore/exo) | Connects your devices into one AI cluster with automatic discovery, so models too large for one device run across several. | Apache-2.0 |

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
