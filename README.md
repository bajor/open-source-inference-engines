# Silniki inference open source

Wybrany ręcznie katalog oprogramowania open source, które uruchamia modele
machine learning: silniki do servingu LLM, lokalne runtime'y i inference na
urządzeniu, biblioteki inference, kompilatory, serwery modeli oraz silniki dla
modeli mowy, obrazu, embeddingów i modeli decyzyjnych.

**Przeglądaj i przeszukuj go na <https://bajor.github.io/open-source-inference-engines/>**,
z gwiazdkami, ostatnimi commitami i statusami z GitHuba, odświeżanymi co tydzień.

Każdy wpis spełnia [kryteria włączenia](#kryteria-włączenia). Dane są
w [`data/`](data/), po jednym pliku TOML na kategorię, a poniższa lista jest
z nich generowana.

<!-- catalog:start -->
## Spis treści

- [Lokalne inference na CPU i GPU](#lokalne-inference-na-cpu-i-gpu)
- [Serwery GPU](#serwery-gpu)
- [Offloading pamięci CPU/GPU](#offloading-pamięci-cpugpu)
- [Inference na wielu komputerach](#inference-na-wielu-komputerach)
- [Apple silicon](#apple-silicon)
- [Urządzenia mobilne i embedded](#urządzenia-mobilne-i-embedded)
- [Przeglądarki](#przeglądarki)
- [Biblioteki inference](#biblioteki-inference)
- [Runtime'y dla konkretnego sprzętu](#runtimey-dla-konkretnego-sprzętu)
- [Silniki dla konkretnych modeli](#silniki-dla-konkretnych-modeli)
- [Gotowe lokalne runnery](#gotowe-lokalne-runnery)
- [Implementacje badawcze i edukacyjne](#implementacje-badawcze-i-edukacyjne)
- [Distributed serving infrastructure](#distributed-serving-infrastructure)
- [Model servers and serving frameworks](#model-servers-and-serving-frameworks)
- [General-purpose inference runtimes](#general-purpose-inference-runtimes)
- [Inference compilers](#inference-compilers)
- [Speech and audio](#speech-and-audio)
- [Image and video generation](#image-and-video-generation)
- [Embeddings and reranking](#embeddings-and-reranking)
- [Decision models](#decision-models)
- [Projekty spoza katalogu](#projekty-spoza-katalogu)

## Lokalne inference na CPU i GPU

Silniki uruchamiające modele na jednej maszynie, na CPU oraz na konsumenckich GPU lub GPU do stacji roboczych.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) | Silnik inference w C++ oparty na llama.cpp, z natywnym silnikiem dla checkpointów Inkling 2 Mini i obsługą GGUF, przeznaczony dla konsumenckich GPU NVIDIA. | MIT |
| [Candle-vLLM](https://github.com/EricLBuehler/candle-vllm) | Platforma w Rust do inference i servingu lokalnych modeli LLM z serwerem API zgodnym z OpenAI, wbudowanym web UI i tool calling przez MCP, z buildami dla CUDA i Metal. | MIT |
| [ChatLLM.cpp](https://github.com/foldl/chatllm.cpp) | Inference w czystym C++, oparte na ggml, dla modeli od poniżej 1B do ponad 300B parametrów, do multimodalnego czatu z RAG w czasie rzeczywistym na CPU i GPU. | MIT |
| [crabml](https://github.com/crabml/crabml) | Zgodny z llama.cpp silnik inference napisany w Rust, skupiony wyłącznie na inference, z akceleracją SIMD, ładowaniem przez mmap, kwantyzacją i obsługą WebGPU. | Apache-2.0 |
| [Crane](https://github.com/lucasjinreal/Crane) | Framework inference w Rust oparty na Candle, dla modeli LLM, VLM, TTS i OCR na CPU lub NVIDIA CUDA, z serwerem crane-serve zgodnym z OpenAI. | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | Biblioteka dla C++ i Pythona do inference modeli Transformer z własnym runtime'em stosującym kwantyzację wag i fuzję warstw, a także konwerterami z kilku frameworków. | MIT |
| [dotLLM](https://github.com/kkokosa/dotLLM) | Silnik inference LLM napisany w czystym C#/.NET, z obliczeniami SIMD na CPU i kernelami CUDA, serwerem zgodnym z OpenAI, speculative decoding, paged KV cache i constrained decoding. | GPL-3.0 |
| [eLLM](https://github.com/lucienhuangfu/eLLM) | Framework inference LLM dla serwerów CPU, który wykorzystuje dużą pamięć DDR do wykonywania prefill i decode długich promptów na CPU. | AGPL-3.0 |
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2) | Biblioteka inference do uruchamiania skwantyzowanych modeli LLM na konsumenckich GPU w formacie kwantyzacji EXL2. Następca: [ExLlamaV3](https://github.com/turboderp-org/exllamav3). | MIT |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | Biblioteka inference do uruchamiania lokalnych modeli LLM na konsumenckich GPU, z kwantyzacją EXL3 opartą na QTIP oraz inference z tensor parallelism i expert parallelism. | MIT |
| [FastLLM](https://github.com/ztxz16/fastllm) | Silnik inference w C++ bez PyTorcha do uruchamiania i servingu modeli LLM oraz modeli generowania obrazów i wideo, z hybrydowym inference GPU/CPU/NUMA/dysk i API zgodnymi z OpenAI. | Apache-2.0 |
| [ik\_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Fork llama.cpp, który wprowadza dodatkowe typy kwantyzacji i szybsze ścieżki CPU i CUDA, w tym inference multi-GPU z równoległością grafu oraz hybrydowe inference CPU/GPU dla modeli MoE. | MIT |
| [Inferflow](https://github.com/inferflow/inferflow) | Sterowany konfiguracją silnik inference dla transformerowych modeli LLM z obsługą mixture-of-experts, zdolny do servingu modeli 34B i 40B na jednym GPU 24GB. | MIT |
| [InferLLM](https://github.com/MegEngine/InferLLM) | Lekki framework inference LLM czerpiący z llama.cpp, który oddziela framework od kerneli i definiuje dedykowany typ do przechowywania KV. | Apache-2.0 |
| [Janas](https://github.com/prabanta-dev/janas) | Silnik w C i narzędzia do uruchamiania dużych modeli językowych, zwłaszcza mixture-of-experts, na CPU lub GPU przez Vulkan, z czatem w terminalu, serwerem i aplikacją desktopową. | GPL-3.0 |
| [Jlama](https://github.com/tjake/Jlama) | Silnik inference LLM dla Javy obsługujący modele Llama, Gemma, Mistral, Qwen2, Granite, GPT-2 i BERT, z paged attention, MoE, embeddingami i rozproszonym inference. | Apache-2.0 |
| [Kronk](https://github.com/ardanlabs/kronk) | SDK w Go i serwer modeli do lokalnego inference z akceleracją sprzętową dla modeli tekstowych, wizyjnych, embeddingowych, rerankingowych, decyzyjnych i text-to-speech przez llama.cpp i yzma. | Apache-2.0 |
| [LARQL](https://github.com/chrishayuk/larql) | Runtime modeli w Rust, który czatuje z modelami Hugging Face, serwuje je przez API zgodne z OpenAI i je analizuje, używając własnego wykonywalnego formatu modeli VINDEX3. | Apache-2.0 |
| [llama-modchip](https://github.com/synchopate/llama-modchip) | Silnik inference na CPU przeniesiony na bazę llama.cpp, dla dużych modeli mixture-of-experts na maszynach z 16, 32 lub 64 GB RAM, z setupem dla Linuksa, macOS i Windowsa. | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Inference modeli LLM i multimodalnych w C/C++ przy minimalnej konfiguracji na szerokiej gamie sprzętu, z kwantyzacją GGUF i serwerem zgodnym z OpenAI. | MIT |
| [llama.go](https://github.com/gotzmann/llama.go) | Inference LLaMA w czystym Go, oparte na ggml, z obliczeniami tensorowymi napisanymi w Go; jako nowsze prace autor wskazuje projekty FastTensors i Booster. | MIT |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | Silnik inference w Rust dla modeli tekstowych, wizyjnych, wideo i audio, z ładowaniem GGUF, paged attention, CLI, SDK-ami i endpointami zgodnymi z OpenAI. | MIT |
| [NightRun](https://github.com/hardrave/NIGHTRUN) | Lokalny runtime LLM napisany w Rust, który bootuje się z USB przez UEFI i uruchamia skwantyzowane modele bez systemu operacyjnego pod spodem. | MIT |
| [NobodyWho](https://github.com/nobodywho-ooo/nobodywho) | Silnik inference do uruchamiania czatowych modeli LLM lokalnie i offline, z tool calling, wejściem multimodalnym, speech-to-text, text-to-speech i bindingami dla Fluttera, Pythona i Godota. | EUPL-1.2 |
| [openset-llm](https://github.com/opensetlabs/openset-llm) | Silnik inference LLM dla zwykłych CPU, który wystawia API zgodne z OpenAI i uruchamia model 27B w 8 GB RAM bez GPU. | MIT |
| [quant.cpp](https://github.com/quantumaikr/quant.cpp) | Silnik inference LLM w czystym C i osadzalna biblioteka dla modeli GGUF, z kompresją KV cache, CLI w stylu Ollamy i pakietem dla Pythona. | Apache-2.0 |
| [Shimmy](https://github.com/Michael-A-Kuykendall/shimmy) | Lokalny serwer inference GGUF i CLI napisane w Rust i WGSL, z API zgodnym z OpenAI. | Apache-2.0 |
| [TabbyAPI](https://github.com/theroyallab/tabbyAPI) | Serwer FastAPI, który generuje tekst za pomocą modeli LLM przez backend ExLlamaV3 i pełni rolę jego oficjalnego backendu API. | AGPL-3.0 |
| [TensorFold](https://github.com/ashhart/TensorFold) | Silnik inference w Zig, który serwuje modele językowe na Apple Silicon (Metal) i GPU NVIDIA (CUDA) bez instalacji Pythona ani MLX. | Apache-2.0 |
| [TensorSharp](https://github.com/zhongkaifu/TensorSharp) | Silnik inference w .NET dla lokalnych modeli GGUF z CLI, czatem w przeglądarce i API zgodnymi z Ollama/OpenAI, korzystający z zarządzanych kerneli CPU lub backendów CUDA, Metal i Vulkan. | BSD-3-Clause |
| [TinyChatEngine](https://github.com/mit-han-lab/TinyChatEngine) | Napisana od zera w C/C++ biblioteka do inference LLM i VLM na urządzeniu dla x86, ARM (Apple M1/M2, Raspberry Pi) i GPU CUDA, korzystająca z modeli SmoothQuant i AWQ. | MIT |
| [torchchat](https://github.com/pytorch/torchchat) | Niewielka baza kodu do uruchamiania modeli LLM z Pythona, w aplikacjach desktopowych lub serwerowych w C/C++ oraz na iOS i Androidzie; nie jest już aktywnie rozwijana. | BSD-3-Clause |
| [uzu](https://github.com/trymirai/uzu) | Silnik inference w Rust dla modeli AI z CLI i serwerem zgodnym z OpenAI, działający na Apple Silicon (Metal), Linuksie i Windowsie (Vulkan) oraz Androidzie. | MIT |
| [xInfer](https://github.com/guoqingbao/xinfer) | Silnik inference LLM w czystym Rust bez runtime'u PyTorcha ani Pythona, dla CUDA i Metal, z API OpenAI i Anthropic, web UI, speculative decoding i offloadingiem ekspertów MoE. | MIT |
| [ZINC](https://github.com/zolotukhin/zinc) | Silnik inference w Zig, który uruchamia modele językowe GGUF na GPU AMD i Apple Silicon przez CLI i API zgodne z OpenAI w jednym natywnym pliku binarnym. | MIT |

## Serwery GPU

Silniki z wysokim throughputem do servingu modeli LLM na GPU w centrach danych i innych akceleratorach.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [Atlas](https://github.com/Avarok-Cybersecurity/atlas) | Silnik inference LLM w czystym Rust i CUDA, który wystawia API OpenAI, Anthropic i Responses z jednego pliku binarnego bez Pythona ani PyTorcha; sprzedawany też na licencji komercyjnej. | AGPL-3.0 |
| [Chitu](https://github.com/thu-pacman/chitu) | Framework inference LLM obsługujący wdrożenia wielowęzłowe, wieloinstancyjne i z rozdzielonym prefill/decode na GPU Ascend, NVIDIA, MetaX, Hygon i Moore Threads. | Apache-2.0 |
| [DashInfer](https://github.com/modelscope/dash-infer) | Silnik inference LLM w C++ na CUDA, x86 i ARMv9, z interfejsami dla C++ i Pythona, prefix caching, guided decoding i zoptymalizowanym attention GQA. | Apache-2.0 |
| [DeepSpeed-MII](https://github.com/deepspeedai/DeepSpeed-MII) | Biblioteka w Pythonie do inference LLM na DeepSpeed z blokowym KV cache, continuous batching, Dynamic SplitFuse i tensor parallelism. | Apache-2.0 |
| [FastDeploy](https://github.com/PaddlePaddle/FastDeploy) | Oparty na PaddlePaddle toolkit do wdrażania modeli LLM i VLM z rozdzieleniem prefill/decode i API OpenAI zgodnym z vLLM, na GPU NVIDIA i kilku chińskich akceleratorach. | Apache-2.0 |
| [FasterTransformer](https://github.com/NVIDIA/FasterTransformer) | Biblioteka NVIDIA ze zoptymalizowanymi komponentami transformerowych enkoderów i dekoderów, takich jak BERT i GPT. Następca: [TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM). | Apache-2.0 |
| [KsanaLLM](https://github.com/Tencent/KsanaLLM) | Silnik do inference i servingu LLM, korzystający ze zoptymalizowanych kerneli CUDA i PagedAttention dla pamięci key-value. | Apache-2.0 |
| [LightLLM](https://github.com/ModelTC/LightLLM) | Framework w Pythonie o lekkiej architekturze do inference i servingu LLM, z obsługą przesyłania KV cache prefiksów między rankami data-parallel. | Apache-2.0 |
| [LMDeploy](https://github.com/InternLM/lmdeploy) | Toolkit do kompresji, wdrażania i servingu modeli LLM z silnikami TurboMind i PyTorch, wykorzystujący persistent batching, blokowy KV cache i tensor parallelism. | Apache-2.0 |
| [LoRAX](https://github.com/predibase/lorax) | Serwer inference multi-LoRA, który serwuje tysiące modeli LLM po fine-tuningu na jednym GPU; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [OmniServe](https://github.com/mit-han-lab/omniserve) | Framework inference LLM, który łączy niskobitową kwantyzację QServe i optymalizacje długich sekwencji LServe na potrzeby servingu na dużą skalę. | Apache-2.0 |
| [PegaInfer](https://github.com/pegainfer-project/pegainfer) | Silnik inference LLM w czystym Rust i CUDA z API zgodnym z OpenAI, serwujący modele od Qwen3 po Kimi-K2 bez PyTorcha ani Pythona. | Apache-2.0 |
| [PPL LLM Serving](https://github.com/OpenPPL/ppl.llm.serving) | Serwer gRPC zbudowany na ppl.nn do servingu modeli LLM, takich jak LLaMA, będący częścią systemu PPL.LLM, dla CUDA i CPU. | Apache-2.0 |
| [RTP-LLM](https://github.com/alibaba/rtp-llm) | Silnik akceleracji inference LLM od Alibaby, który obsługuje rozdzielenie prefill/decode i uruchamia modele Qwen oraz modele embeddingowe BERT, także na CPU ARM. | Apache-2.0 |
| [ScaleLLM](https://github.com/vectorch-ai/ScaleLLM) | System inference LLM instalowany z PyPI, z CUDA graph, prefix cache, chunked prefill i speculative decoding dla popularnych otwartych modeli; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [SGLang](https://github.com/sgl-project/sglang) | Framework inference dla dużych modeli językowych, wizyjno-językowych i dyfuzyjnych, nastawiony na workloady agentowe, serving na dużą skalę i rollouty RL. | Apache-2.0 |
| [SGLang-Omni](https://github.com/sgl-project/sglang-omni) | Wieloetapowy runtime do servingu modeli omni, mowy i TTS, który współpracuje z SGLang i wystawia interfejs servingu zgodny z OpenAI. | Apache-2.0 |
| [Sonar](https://github.com/dphnAI/sonar) | Silnik inference oparty na vLLM, dawniej Aphrodite Engine, dla modeli językowych i multimodalnych zgodnych z Hugging Face, z continuous batching, kwantyzacją i speculative decoding. | AGPL-3.0 |
| [TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM) | API w Pythonie i runtime do inference LLM i generowania treści wizualnych na GPU NVIDIA; głównie Apache-2.0, a część binarnych kerneli na warunkach NVIDIA Software License Agreement. | Apache-2.0 |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | Produkcyjny serwer LLM od Hugging Face z continuous batching, tensor parallelism i kwantyzacją; Hugging Face zaleca teraz zamiast niego vLLM, SGLang, llama.cpp lub MLX. | Apache-2.0 |
| [TileRT](https://github.com/tile-ai/TileRT) | Silnik runtime działający na poziomie kafelków (tile) do servingu LLM w scenariuszach ultra-low-latency, z multi-token prediction i rozdzieleniem prefill-decode. | MIT |
| [TokenSpeed](https://github.com/lightseekorg/tokenspeed) | Silnik inference LLM dla workloadów agentowych ze schedulerem w C++, wymiennymi kernelami i entrypointem w Rust, używany na GPU NVIDIA Blackwell i AMD Instinct. | MIT |
| [vLLM](https://github.com/vllm-project/vllm) | Oszczędny pamięciowo silnik inference i servingu LLM z wysokim throughputem, PagedAttention, continuous batching i API zgodnym z OpenAI. | Apache-2.0 |
| [vLLM-Omni](https://github.com/vllm-project/vllm-omni) | Framework do servingu rozszerzający vLLM o modele omni-modalne (tekst, obraz, audio, wideo, akcja), w tym transformery dyfuzyjne i architektury nieautoregresyjne. | Apache-2.0 |
| [vllm.cpp](https://github.com/localai-org/vllm.cpp) | Społecznościowy port vLLM do C++ z continuous batching i paged KV cache, budowany jako jeden plik binarny bez Pythona i osadzalny przez wersjonowane C ABI. | Apache-2.0 |
| [xLLM](https://github.com/xLLM-AI/xllm) | Framework inference LLM dla modeli LLM, VLM i DiT, zoptymalizowany pod chińskie akceleratory AI, takie jak NPU Ascend, MLU Cambricon i GPU Moore Threads. | Apache-2.0 |
| [ZhiLight](https://github.com/zhihu/ZhiLight) | Silnik inference LLM od Zhihu i ModelBest dla Llamy i jej wariantów, w tym z obsługą DeepSeek-V3/R1 i DeepSeek-VL2. | Apache-2.0 |

## Offloading pamięci CPU/GPU

Silniki uruchamiające modele większe niż pamięć GPU dzięki offloadingowi wag, aktywacji lub KV cache do pamięci CPU albo na dysk.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AirLLM](https://github.com/lyogavin/airllm) | Biblioteka w Pythonie, która zmniejsza zużycie pamięci przy inference, dzięki czemu duże modele językowe działają na jednym GPU z małą pamięcią bez kwantyzacji, destylacji ani pruningu. | Apache-2.0 |
| [Basalt](https://github.com/jesdga95/basalt) | Lokalny silnik inference LLM dla GPU NVIDIA Blackwell, który trzyma niemieszczące się w VRAM wagi mixture-of-experts w RAM systemu, z API OpenAI i Anthropic. | MIT |
| [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) | Silnik oparty na llama.cpp, który uruchamia modele Mixture-of-Experts w GGUF większe niż pamięć urządzenia, trzymając gorących ekspertów w pamięci i czytając resztę z pamięci flash. | Apache-2.0 |
| [colibri](https://github.com/JustVugg/colibri) | Silnik w czystym C dla bardzo dużych modeli mixture-of-experts, który trzyma aktywnych ekspertów w RAM i czyta resztę z dysku, z backendami CPU, Vulkan i CUDA oraz obsługą GGUF. | Apache-2.0 |
| [FlexLLMGen](https://github.com/FMInference/FlexLLMGen) | Nastawione na throughput generowanie z modeli LLM na jednym GPU z ograniczoną pamięcią, z efektywnym pod kątem IO offloadingiem na CPU i dysk oraz kompresją; dawniej FlexGen. | Apache-2.0 |
| [FreeToken](https://github.com/FlashML-org/FreeToken) | Natywny dla edge silnik servingu Mixture-of-Experts, który uruchamia duże modele MoE z otwartymi wagami na sprzęcie konsumenckim, ze wspólnym wykonywaniem na CPU i GPU oraz cache'owaniem ekspertów. | Apache-2.0 |
| [InferSSD](https://github.com/wici-ai/inferssd) | Uruchamia duże modele mixture-of-experts z dysku SSD na bazie llama.cpp, korzystając ze standardowych plików GGUF, z czatem w przeglądarce i API zgodnym z OpenAI. | Apache-2.0 |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Framework do inference i fine-tuningu LLM z wykorzystaniem heterogenicznych obliczeń CPU-GPU, z offloadingiem ekspertów na CPU dla dużych modeli MoE. | Apache-2.0 |
| [KVMem](https://github.com/kvmem/kvmem) | Trzyma pełną historię KV w RAM systemu lub na SSD i ogranicza zbiór roboczy GPU przy inference z długim kontekstem na konsumenckich GPU, z jednym API zgodnym z OpenAI dla kilku backendów. | Apache-2.0 |
| [LvLLM](https://github.com/guqiong96/Lvllm) | vLLM rozszerzony o lk\_moe, hybrydowy silnik MoE na CPU+GPU uwzględniający NUMA, oraz o adaptację do SM80/86/89 i poprawki SM120 dla nowszych modeli. | Apache-2.0 |
| [Magnitude](https://github.com/magnitudedev/magnitude) | Silnik inference, który rozkłada modele na GPU, RAM i SSD; działa na Apple Silicon, NVIDIA, AMD, Intel lub CPU i łączy się z agentami kodującymi. | Apache-2.0 |
| [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | Biblioteka do inference Mixture-of-Experts z offloadingiem wag ekspertów do pamięci hosta i na SSD oraz cache'em ekspertów na GPU uwzględniającym aktywacje. | Apache-2.0 |
| [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | Hybrydowy silnik inference LLM na CPU/GPU, który wykorzystuje lokalność aktywacji, aby uruchamiać duże modele na konsumenckich GPU. | MIT |
| [Project Maya](https://github.com/mw00/project-maya) | Silnik do uruchamiania bardzo dużych modeli MoE, takich jak GLM-5.3 i DeepSeek-V4.1-Flash, rozłożonych na GPU, RAM i SSD NVMe, z API zgodnym z OpenAI i Anthropic. | MIT |
| [Strata](https://github.com/Niko1221/Strata) | Aplikacja desktopowa i CLI do lokalnego uruchamiania dużych modeli GGUF na sprzęcie NVIDIA, AMD, Intel Arc i Apple Silicon, z API zgodnymi z OpenAI i Anthropic. | MIT |
| [WARP](https://github.com/sqliteai/warp) | Osadzalny silnik inference w C, który trzyma trzon modelu w RAM i strumieniuje ekspertów mixture-of-experts z dysku z cache'em w RAM, by uruchamiać bardzo duże modele na sprzęcie konsumenckim. | Apache-2.0 |
| [Xolotl](https://github.com/Indras-Mirror/Xolotl) | Silnik do uruchamiania dużych modeli MoE, takich jak DeepSeek-V4.1-Flash, na jednym PC do gier dzięki wielopoziomowemu rozmieszczeniu ekspertów na GPU i w RAM systemu, oparty na silniku Strata. | MIT |

## Inference na wielu komputerach

Rozkładanie jednego modelu na kilka maszyn lub urządzeń konsumenckich połączonych siecią.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [Distributed Llama](https://github.com/b4rtaz/distributed-llama) | Łączy domowe urządzenia w klaster do inference LLM z tensor parallelism przez Ethernet, na CPU ARM i x86\_64 pod Linuksem, macOS i Windowsem, z opcjonalną obsługą GPU przez Vulkan. | MIT |
| [exo](https://github.com/exo-explore/exo) | Łączy twoje urządzenia w jeden klaster AI z automatycznym wykrywaniem, dzięki czemu modele zbyt duże dla jednego urządzenia działają na kilku. | Apache-2.0 |
| [Parallax](https://github.com/GradientHQ/parallax) | Zdecentralizowany silnik inference, który dzieli model między rozproszone węzły z pipeline parallelism, używając SGLang i vLLM na GPU oraz MLX LM na Macach. | Apache-2.0 |
| [Petals](https://github.com/bigscience-workshop/petals) | Uruchamia duże modele językowe, takie jak Llama 3.1, Mixtral, Falcon i BLOOM, rozkładając warstwy modelu na społecznościowy rój GPU, z API w Pythonie w stylu Transformers. | MIT |
| [Pooled](https://github.com/Nehanth/pooled) | Inference peer-to-peer w przeglądarce, które dzieli warstwy jednego otwartego modelu między kilka urządzeń połączonych przez WebRTC i uruchamia je na GPU każdego z nich z kernelami WGSL. | MIT |
| [prima.cpp](https://github.com/OpenCPIL/prima.cpp) | Rozproszona implementacja llama.cpp, która uruchamia modele klasy 70B na zwykłych urządzeniach, takich jak laptopy, komputery stacjonarne, telefony i tablety. | MIT |

## Apple silicon

Silniki stworzone dla Maców i innych urządzeń Apple, korzystające z Metal, MLX lub Neural Engine.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AFM](https://github.com/scouzi1966/maclocal-api) | Serwer i CLI dla macOS, które lokalnie uruchamiają Apple Foundation Models i modele MLX na Apple Silicon przez API zgodne z OpenAI. | MIT |
| [ANEMLL](https://github.com/Anemll/Anemll) | Projekt portowania modeli LLM na procesory tensorowe i uruchamiania ich tam, począwszy od Apple Neural Engine; według README na licencji MIT. | MIT |
| [Kapitsa](https://github.com/nace-ai/kapitsa) | Silnik inference dla Apple silicon, który lokalnie uruchamia modele Qwen, Nemotron i Flint, a na nich agentów kodujących, takich jak Claude Code i Codex. | Apache-2.0 |
| [lithos-metal](https://github.com/lithos-ai/lithos-metal) | Silnik inference, który generuje megakernele Metal dla modeli LLM na Apple silicon, z lokalnym servingiem i speculative decoding DSpark. | Apache-2.0 |
| [LLM.swift](https://github.com/eastriverlee/LLM.swift) | Biblioteka w Swift do lokalnego uruchamiania dużych modeli językowych na macOS, iOS, watchOS, tvOS i visionOS. | MIT |
| [MLX LM](https://github.com/ml-explore/mlx-lm) | Pakiet w Pythonie do generowania tekstu za pomocą modeli LLM i ich fine-tuningu na Apple silicon z użyciem MLX. | MIT |
| [MLX Omni Server](https://github.com/madroidmaq/mlx-omni-server) | Lokalny serwer inference dla Apple Silicon zbudowany na MLX, z API zgodnymi z OpenAI i Anthropic. | MIT |
| [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm) | Pakiet Swift do budowania aplikacji z dużymi modelami językowymi i modelami wizyjno-językowymi na MLX Swift. | MIT |
| [mlx-engine](https://github.com/lmstudio-ai/mlx-engine) | Silnik inference MLX używany przez LM Studio, zbudowany na mlx-lm i mlx-vlm z Outlines do structured output. | MIT |
| [mlx-llm](https://github.com/riccardomusmeci/mlx-llm) | Pakiet w Pythonie z aplikacjami i narzędziami LLM działającymi w czasie rzeczywistym na Apple Silicon z Apple MLX, instalowany przez pip. | MIT |
| [mlx-openai-server](https://github.com/cubist38/mlx-openai-server) | Serwer API zgodny z OpenAI dla modeli MLX na Apple Silicon, który serwuje modele tekstowe, multimodalne, obrazowe, embeddingowe i Whisper. | MIT |
| [MLX-Serve](https://github.com/ddalcu/mlx-serve) | Natywna aplikacja na Maca i lokalny serwer otwartych modeli na Apple Silicon z API OpenAI, Anthropic i Ollama; warunki MIT obejmują własny kod projektu, a części stron trzecich mają swoje licencje. | MIT |
| [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) | Pakiet do uruchamiania i fine-tuningu modeli wizyjno-językowych i multimodalnych na Macach z Apple Silicon z użyciem MLX, z CLI i speculative decoding. | MIT |
| [mlxcel](https://github.com/lablup/mlxcel) | CLI i serwer modeli w Rust, które uruchamiają modele MLX SafeTensors: LLM, VLM, embeddingowe, rerankingowe, obrazowe i audio, na Apple Silicon, NVIDIA CUDA i AMD ROCm, z API zgodnymi z OpenAI. | Apache-2.0 |
| [MTPLX](https://github.com/youssofal/MTPLX) | Aplikacja na Maca i narzędzie wiersza poleceń, które uruchamiają lokalne modele językowe na Apple Silicon z użyciem własnych głowic multi-token prediction tych modeli, z serwerem mtplx serve. | Apache-2.0 |
| [oMLX](https://github.com/jundot/omlx) | Serwer inference LLM dla Apple Silicon z continuous batching i wielopoziomowym KV cache, API zgodnym z OpenAI i aplikacją w pasku menu macOS. | Apache-2.0 |
| [PMetal](https://github.com/Epistates/pmetal) | Framework w Rust do inference, servingu i fine-tuningu LoRA modeli LLM na GPU i Neural Engine w Apple Silicon, z CLI, TUI, GUI i bindingami dla Pythona. | Apache-2.0 |
| [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) | Lokalny serwer LLM dla Apple Silicon zbudowany na MLX, z API zgodnymi z OpenAI i Anthropic oraz launcherami agentów kodujących, takich jak Claude Code i Codex. | Apache-2.0 |
| [Splash](https://github.com/incoai/splash) | Lokalny silnik inference dla Apple silicon ze speculative decoding DFlash 2, kernelami Metal, vision, tool calling i API zgodnymi z OpenAI lub Anthropic. | Apache-2.0 |
| [Swama](https://github.com/Trans-N-ai/swama) | Runtime w Swift na MLX dla Maców z Apple Silicon, który uruchamia modele językowe, wizyjne, embeddingowe, mowy i text-to-speech, dostępne przez API zgodne z OpenAI, CLI i aplikację w pasku menu. | MIT |
| [SwiftLM](https://github.com/SharpAI/SwiftLM) | Natywny serwer inference w Swift dla modeli MLX na Apple Silicon z API ściśle zgodnym z OpenAI, dostarczany jako jeden plik binarny bez Pythona. | MIT |
| [vLLM Metal](https://github.com/vllm-project/vllm-metal) | Utrzymywany przez społeczność plugin, który uruchamia vLLM na Macach z Apple Silicon z MLX jako głównym backendem obliczeniowym. | Apache-2.0 |
| [vllm-mlx](https://github.com/waybarrios/vllm-mlx) | Serwer inference w stylu vLLM dla Maców z Apple Silicon z continuous batching, paged i prefix KV cache oraz API zgodnymi z OpenAI i Anthropic. | Apache-2.0 |
| [vMLX](https://github.com/jjang-ai/vmlx) | Samodzielnie hostowany serwer inference dla modeli LLM, VLM i generowania obrazów na Apple Silicon z API HTTP zgodnymi z OpenAI, Anthropic i Ollama. | Apache-2.0 |

## Urządzenia mobilne i embedded

Uruchamianie modeli na telefonach, komputerach jednopłytkowych, robotach, wearables i mikrokontrolerach.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AubAI](https://github.com/BrutalCoding/aub.ai) | Pakiet dla Fluttera i Darta do uruchamiania generatywnych modeli AI na urządzeniu i offline, w aplikacjach na różnych platformach. | AGPL-3.0 |
| [BitNetMCU](https://github.com/cpldcpu/BitNetMCU) | Pipeline treningowy i silnik inference w ANSI-C dla niskobitowo skwantyzowanych sieci neuronowych na mikrokontrolerach z niskiej półki, takich jak CH32V003. | GPL-3.0 |
| [Cactus](https://github.com/cactus-compute/cactus) | Pakiet Pythona, który lokalnie uruchamia modele tekstowe, mowy i wizyjne na urządzeniach konsumenckich, z obsługą tool calling, ekstrakcji ustrukturyzowanych danych i transkrypcji. | Apache-2.0 |
| [CosmoEdge](https://github.com/cosmo-wander-ai/cosmo-edge) | Silnik edge AI w C++ do analityki wideo i zadań VLM na urządzeniach Sophon, Rockchip i x86, z importem modeli i konsolą alarmową; część predefiniowanych modeli jest licencjonowana osobno. | Apache-2.0 |
| [dabnn](https://github.com/JDAI-CV/dabnn) | Framework inference dla binarnych sieci neuronowych na platformach mobilnych, z binarnymi konwolucjami zaimplementowanymi w asemblerze ARM. | BSD-3-Clause |
| [deepC](https://github.com/ai-techsystems/deepC) | Niezależna od producenta biblioteka do deep learningu, kompilator i framework inference dla mikrokontrolerów, IoT i urządzeń edge, kompilujące modele ONNX. | Apache-2.0 |
| [emlearn](https://github.com/emlearn/emlearn) | Silnik inference modeli uczenia maszynowego dla mikrokontrolerów i systemów embedded: trening w Pythonie, a potem uruchomienie na dowolnym urządzeniu z kompilatorem C99. | MIT |
| [ExecuTorch](https://github.com/pytorch/executorch) | Stack PyTorcha do uruchamiania modeli na telefonach, wearables, systemach embedded i mikrokontrolerach: eksport przez torch.export, potem uruchamianie z C++, Pythona, Swifta, Kotlina lub JavaScriptu. | BSD-3-Clause |
| [libonnx](https://github.com/xboot/libonnx) | Lekki, przenośny silnik inference ONNX w czystym C99 dla urządzeń embedded, z obsługą akceleracji sprzętowej. | MIT |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | Warstwa orkiestracji open source od Google do wieloplatformowego uruchamiania modeli LLM z LiteRT na urządzeniach edge, z obsługą executora NPU. | Apache-2.0 |
| [llama.rn](https://github.com/mybigday/llama.rn) | Binding llama.cpp dla React Native z obsługą Metal na iOS i eksperymentalnie Hexagon NPU na Androidzie, wejściem multimodalnym, równoległym dekodowaniem i eksperymentalną syntezą mowy. | MIT |
| [MACE](https://github.com/XiaoMi/mace) | Mobile AI Compute Engine, framework do inference modeli deep learning na urządzenia z Androidem, iOS, Linuksem i Windowsem, zoptymalizowany z użyciem NEON, OpenCL i Hexagon. | Apache-2.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Wieloplatformowy framework rozwiązań ML działających na urządzeniu, dla Androida, iOS, weba, desktopu, edge i IoT, z API do zadań wizyjnych, audio, tekstowych i inference LLM. | Apache-2.0 |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm) | Kompilator ML i silnik do wdrażania dużych modeli językowych na GPU AMD, NVIDIA, Apple i Intel na wielu platformach. | Apache-2.0 |
| [mllm](https://github.com/UbiquitousLearning/mllm) | Silnik inference multimodalnych modeli LLM dla urządzeń mobilnych i edge, z obsługą CPU ARM, Qualcomm QNN, NPU Ascend i NVIDIA Jetson. | MIT |
| [MNN](https://github.com/alibaba/MNN) | Lekki framework deep learning do inference na urządzeniu, z runtime'ami MNN-LLM i MNN-Diffusion na telefony, komputery PC i urządzenia IoT. | Apache-2.0 |
| [OlliteRT](https://github.com/NightMean/OlliteRT) | Aplikacja na Androida, która zamienia telefon w serwer LLM zgodny z OpenAI, uruchamiając modele na mobilnym GPU lub CPU przez runtime LiteRT-LM od Google. | Apache-2.0 |
| [ONE](https://github.com/Samsung/ONE) | Framework od Samsunga do inference sieci neuronowych na urządzeniu, z runtime'em na Linuksa, Tizena i Androida oraz toolchainem kompilatora, przeznaczony dla CPU, GPU, DSP i NPU. | Apache-2.0 |
| [OnnxStream](https://github.com/vitoplantamura/OnnxStream) | Lekka biblioteka inference w C++ dla plików ONNX, która uruchamia Stable Diffusion na Raspberry Pi Zero 2, a także TinyLlama i Mistral 7B, z obsługą WebAssembly. | MIT |
| [Paddle Lite](https://github.com/PaddlePaddle/Paddle-Lite) | Lekki framework od PaddlePaddle do inference modeli deep learning na sprzęt mobilny, embedded i edge, z wydaniami bibliotek na Androida, iOS, x86 i macOS. | Apache-2.0 |
| [PicoLM](https://github.com/RightNow-AI/picolm) | Runtime inference w czystym C bez zależności, który uruchamia modele językowe GGUF na tanich płytkach z 256 MB RAM. | MIT |
| [PowerServe](https://github.com/powerserve-project/PowerServe) | Framework do servingu modeli LLM, przeznaczony do lokalnego wdrażania na telefonach, ze speculative inference na NPU i obsługą Androida oraz HarmonyOS NEXT. | Apache-2.0 |
| [React Native ExecuTorch](https://github.com/software-mansion/react-native-executorch) | Biblioteka inference na urządzeniu dla React Native, zbudowana na ExecuTorch, z hookami do LLM-ów, wizji, mowy i embeddingów oraz backendami XNNPACK, Core ML, Vulkan i QNN. | MIT |
| [react-native-fast-tflite](https://github.com/margelo/react-native-fast-tflite) | Biblioteka React Native do uruchamiania modeli TensorFlow Lite z buforami ArrayBuffer bez kopiowania i delegatami z akceleracją GPU, takimi jak CoreML, Metal i OpenGL. | MIT |
| [Tengine](https://github.com/OAID/Tengine) | Modułowy silnik inference do wdrażania modeli deep learning na urządzeniach embedded, z referencyjnym kodem backendów CPU, GPU i NPU oraz parserem modeli tmfile. | Apache-2.0 |
| [TensorFlow Lite for Microcontrollers](https://github.com/tensorflow/tflite-micro) | Runtime dla modeli deep learning na systemach bare-metal, DSP i mikrokontrolerach z pamięcią od kilkudziesięciu do kilkuset kilobajtów, uruchamiający modele skonwertowane przez LiteRT. | Apache-2.0 |
| [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) | Runtime inference w C++ od NVIDIA dla modeli tekstowych, wizyjnych, audio, mowy i akcji na platformach Jetson, DRIVE i DGX Spark. | Apache-2.0 |
| [TinyEngine](https://github.com/mit-han-lab/tinyengine) | Oszczędna pamięciowo biblioteka inference sieci neuronowych dla mikrokontrolerów, wchodząca w skład MCUNet, z patch-based inference na potrzeby tiny deep learning. | MIT |
| [Z-Ant](https://github.com/ZantFoundation/Z-Ant) | Silnik inference i framework kompilatora napisany w Zig, który wdraża sieci neuronowe ONNX na mikrokontrolery, takie jak ARM Cortex-M i RISC-V. | Apache-2.0 |

## Przeglądarki

Uruchamianie modeli w przeglądarce internetowej z użyciem WebGPU lub WebAssembly, bez serwera.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [BrowserAI](https://github.com/sauravpanda/BrowserAI) | SDK w TypeScripcie, które uruchamia modele LLM w przeglądarce z użyciem WebGPU, przełączając się między silnikami MLC, Transformers i Flare (GGUF przez WASM). | MIT |
| [Paddle.js](https://github.com/PaddlePaddle/Paddle.js) | Framework do deep learningu w przeglądarce dla PaddlePaddle, który ładuje pretrenowane modele lub skonwertowane modele z Paddle Hub, z backendami WebGL i WebAssembly. | Apache-2.0 |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | Biblioteka JavaScript do trenowania i uruchamiania modeli uczenia maszynowego w przeglądarce i Node.js, z akceleracją sprzętową i konwerterami istniejących modeli TensorFlow. | Apache-2.0 |
| [Transformers.js](https://github.com/huggingface/transformers.js) | Biblioteka JavaScript, która uruchamia modele Hugging Face Transformers w przeglądarce przez ONNX Runtime i obsługuje zadania NLP, wizyjne, audio oraz multimodalne. | Apache-2.0 |
| [Web-RWKV](https://github.com/cryscan/web-rwkv) | Silnik inference modelu językowego RWKV w czystym WebGPU i Rust, bez zależności od CUDA ani Pythona, z obsługą WASM do uruchamiania w przeglądarce. | MIT OR Apache-2.0 |
| [WebDNN](https://github.com/mil-tokyo/webdnn) | Uruchamia modele sieci neuronowych ONNX w przeglądarce internetowej z backendami WebGPU, WebGL i WebAssembly. | MIT |
| [WebLLM](https://github.com/mlc-ai/web-llm) | Silnik inference modeli LLM działający w przeglądarce, akcelerowany przez WebGPU, z API JavaScript w stylu OpenAI. | Apache-2.0 |
| [wllama](https://github.com/ngxson/wllama) | Binding WebAssembly dla llama.cpp, który uruchamia inference modeli LLM w przeglądarce, z obsługą WebGPU, speculative decoding i adapterów LoRA. | MIT |

## Biblioteki inference

Biblioteki do ładowania i uruchamiania pretrenowanych modeli z poziomu własnego kodu.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [candle](https://github.com/huggingface/candle) | Minimalistyczny framework ML dla Rusta z obsługą CPU i GPU oraz przykładami, które uruchamiają Whisper, LLaMA2, T5, YOLO i Segment Anything. | Apache-2.0 OR MIT |
| [cppflow](https://github.com/serizba/cppflow) | Biblioteka C++, która uruchamia modele TensorFlow w formacie SavedModel bez Bazela ani instalacji TensorFlow, z eager execution i manipulacją tensorami. | MIT |
| [go-tflite](https://github.com/mattn/go-tflite) | Binding Go dla TensorFlow Lite do uruchamiania modeli TFLite z programów w Go. | MIT |
| [jitLLM](https://github.com/beehive-lab/jitllm) | Natywny dla JVM silnik inference i servingu modeli LLM w Javie, który kompiluje kernele transformerów na GPU za pomocą TornadoVM. | Apache-2.0 |
| [Kalosm](https://github.com/floneum/kalosm) | Crate'y Rusta do lokalnego uruchamiania pretrenowanych modeli językowych, audio i obrazowych przez prosty interfejs oraz Fusor, runtime z kompilatorem do skwantyzowanego inference na CPU i WebGPU. | Apache-2.0 |
| [LightSeq](https://github.com/bytedance/lightseq) | Biblioteka do treningu i inference modeli sekwencyjnych typu Transformer, z serwerem inference; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [Lite.Ai.ToolKit](https://github.com/xlite-dev/lite.ai.toolkit) | Toolkit C++ z ponad 100 pretrenowanymi modelami wizyjnymi do detekcji, segmentacji i generowania, uruchamianymi przez MNN, ONNX Runtime lub TensorRT. | GPL-3.0 |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Biblioteka napisanych od zera implementacji ponad 20 modeli LLM, z przepisami na ich pretrenowanie, fine-tuning i wdrażanie, w tym inference i serving. | Apache-2.0 |
| [llama-node](https://github.com/Atome-FE/llama-node) | Zarchiwizowana biblioteka Node.js do inference modeli LLaMA, RWKV i pochodnych, zbudowana na llm (llama-rs), llama.cpp i rwkv.cpp. | Apache-2.0 |
| [LLamaSharp](https://github.com/SciSharp/LLamaSharp) | Wieloplatformowa biblioteka C#/.NET do lokalnego uruchamiania modeli z rodziny LLaMA na CPU i GPU, oparta na llama.cpp. | MIT |
| [LLM for Unity](https://github.com/undreamai/LLMUnity) | Pakiet Unity, który uruchamia modele LLM lokalnie w silniku gier przez LlamaLib, bibliotekę C++ i C# zbudowaną na llama.cpp, z systemem RAG. | Apache-2.0 |
| [node-llama-cpp](https://github.com/withcatai/node-llama-cpp) | Bindingi Node.js dla llama.cpp, które lokalnie uruchamiają modele z użyciem Metal, CUDA i Vulkan, z obsługą wyjścia ograniczonego schematem JSON, function calling i embeddingów. | MIT |
| [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | Rozszerzenie ONNX Runtime do generatywnej AI, które wykonuje pętlę generowania dla modeli LLM, w tym sampling i zarządzanie KV cache. **Repozytorium niedostępne:** Microsoft ustawił swoje repozytoria ONNX Runtime jako prywatne około 2026-11-18, w trakcie badania złośliwej zawartości. | MIT |
| [onnxruntime-rs](https://github.com/nbigaouette/onnxruntime-rs) | Wrapper w Rust na C API ONNX Runtime 1.8, podzielony na niskopoziomowy crate sys i crate z bezpiecznym wrapperem. | Apache-2.0 |
| [onnxruntime\_go](https://github.com/yalue/onnxruntime_go) | Biblioteka Go opakowująca Microsoft ONNX Runtime do ładowania i wykonywania sieci neuronowych z kodu w Go. | MIT |
| [ort](https://github.com/pykeio/ort) | Interfejs w Rust do inference i treningu modeli ONNX z akceleracją sprzętową, głównie wrapper na ONNX Runtime od Microsoftu. | Apache-2.0 |
| [rust-llama.cpp](https://github.com/mdrokz/rust-llama.cpp) | Bindingi Rust dla llama.cpp, oparte na go-llama.cpp. | MIT |
| [Transformers](https://github.com/huggingface/transformers) | Biblioteka definicji modeli tekstowych, wizyjnych, audio, wideo i multimodalnych w PyTorchu, używana zarówno do inference, jak i do treningu. | Apache-2.0 |
| [usls](https://github.com/jamjamjon/usls) | Biblioteka w Rust oparta na ONNX Runtime do inference modeli wizyjnych i wizyjno-językowych, z execution providerami CUDA, TensorRT, CoreML i OpenVINO. | MIT |
| [Xybrid](https://github.com/xybrid-ai/xybrid) | Wieloplatformowe SDK do uruchamiania offline modeli LLM, rozpoznawania mowy i syntezy mowy w aplikacjach i grach, z bindingami dla Fluttera, Swifta, Kotlina, React Native, Unity i Rusta. | Apache-2.0 |
| [yzma](https://github.com/hybridgroup/yzma) | Biblioteka Go integrująca llama.cpp bez CGo do lokalnego inference modeli LLM i VLM z akceleracją CUDA, Metal, OpenVINO lub Vulkan na Linuksie, macOS i Windowsie. | Apache-2.0 |
| [ZML](https://github.com/zml/zml) | Stack inference napisany w Zig, MLIR i Bazel, który kompiluje modele na akceleratory NVIDIA, AMD, Intel, TPU i Trainium z jednej bazy kodu. | Apache-2.0 |

## Runtime'y dla konkretnego sprzętu

Runtime'y zbudowane dla akceleratorów jednego producenta.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [1Cat-LLM](https://github.com/1CatAI/1Cat-vLLM) | Silnik inference modeli LLM dla GPU NVIDIA Tesla V100 (SM70) z obsługą checkpointów GGUF; projekt zmienia nazwę z 1Cat-vLLM na 1Cat-LLM. | Apache-2.0 |
| [AMD MIGraphX](https://github.com/ROCm/AMDMIGraphX) | Grafowy silnik inference od AMD, który przyspiesza inference modeli uczenia maszynowego na ROCm. | MIT |
| [Arm NN](https://github.com/ARM-software/armnn) | Przestarzałe, nieutrzymywane już SDK do inference ML na Androida i Linuksa, które uruchamia modele na CPU Arm Cortex-A, GPU Mali i NPU Ethos-N. | MIT |
| [ATOM](https://github.com/ROCm/ATOM) | Lekki silnik od AMD w stylu vLLM, zbudowany na AITER dla GPU Instinct, z serwerem zgodnym z OpenAI, speculative decoding i dezagregacją prefill/decode. | MIT |
| [Forward](https://github.com/Tencent/Forward) | Framework od Tencentu do inference na GPU, który ładuje modele TensorFlow, PyTorch, Keras i ONNX oraz konwertuje je na silniki TensorRT. | Apache-2.0 |
| [GenieX](https://github.com/qualcomm/GenieX) | Runtime działający na urządzeniu, który uruchamia modele LLM i VLM w formacie GGUF na NPU, GPU i CPU Qualcomm Snapdragon przez interfejsy CLI, Python, Java, Docker i serwer zgodny z OpenAI. | BSD-3-Clause |
| [Gufo](https://github.com/gufo-org/gufo) | Silnik inference dla AMD Strix Halo, który z jednej binarki serwuje przez API zgodne z OpenAI modele tekstowe, embeddingowe, mowy, obrazu i wideo. | MIT |
| [hipfire](https://github.com/warpfront/hipfire) | Silnik inference w Rust dla GPU AMD z własnym runtime'em, kernelami HIP i formatami kwantyzacji oraz CLI do pobierania i uruchamiania modeli, czatowania z nimi i ich servingu. | Apache-2.0 AND MIT |
| [IPEX-LLM](https://github.com/intel/ipex-llm) | Zarchiwizowana biblioteka do akceleracji modeli LLM na GPU i NPU Intela, z integracjami dla llama.cpp, Ollama i vLLM. | Apache-2.0 |
| [jetson-inference](https://github.com/dusty-nv/jetson-inference) | Biblioteka i tutorial do inference wizyjnych sieci DNN na urządzeniach NVIDIA Jetson z użyciem TensorRT, obejmujące klasyfikację, detekcję i segmentację. | MIT |
| [JetStream](https://github.com/AI-Hypercomputer/JetStream) | Silnik inference modeli LLM zoptymalizowany pod throughput i pamięć dla urządzeń XLA, począwszy od TPU, z referencyjnymi silnikami dla modeli Jax i PyTorch; zarchiwizowany na rzecz tpu-inference. Następca: [tpu-inference](https://github.com/vllm-project/tpu-inference). | Apache-2.0 |
| [LLM-TPU](https://github.com/sophgo/LLM-TPU) | Wdraża LLM-y i modele wizyjno-językowe na TPU SOPHGO BM1684X, BM1688 i CV186X, z procesem kompilacji modeli i uruchamianiem jednym poleceniem. | BSD-2-Clause |
| [Lucebox](https://github.com/Luce-Org/lucebox) | Silnik inference dla AMD R9700 i Ryzen AI MAX+, który uruchamia Qwen, DeepSeek i inne modele ze speculative decoding, paged attention i API zgodnymi z OpenAI, z dodatkowym buildem CUDA. | Apache-2.0 |
| [NanoLLM](https://github.com/dusty-nv/NanoLLM) | Biblioteka do lokalnego inference modeli LLM z API w stylu HuggingFace dla NVIDIA Jetson, obejmująca kwantyzację, modele wizyjno-językowe, mowę, wektorowe bazy danych i RAG. | MIT |
| [Neural Speed](https://github.com/intel/neural-speed) | Biblioteka do inference modeli LLM na platformach Intela z użyciem niskobitowej kwantyzacji i zoptymalizowanych kerneli CPU; nie jest już utrzymywana przez Intela. | Apache-2.0 |
| [nncase](https://github.com/kendryte/nncase) | Kompilator sieci neuronowych dla akceleratorów AI Kendryte, takich jak K230. | Apache-2.0 |
| [OpenArc](https://github.com/SearchSavior/OpenArc) | Silnik inference dla urządzeń Intela oparty na OpenVINO, który serwuje LLM-y, VLM-y, Whisper, Kokoro-TTS, modele embeddingowe i rerankery przez endpointy zgodne z OpenAI. | Apache-2.0 |
| [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) | Biblioteka pipeline'ów generatywnej AI dla LLM-ów oraz modeli wizyjno-językowych, mowy i obrazu na OpenVINO Runtime, przeznaczona dla CPU, GPU i NPU Intela. | Apache-2.0 |
| [OpenVINO Model Server](https://github.com/openvinotoolkit/model_server) | Serwer inference w C++ zbudowany na OpenVINO dla CPU, GPU i NPU Intela, z API zgodnymi z OpenAI i KServe, do generatywnej AI i klasycznych modeli. | Apache-2.0 |
| [Optimum Intel](https://github.com/huggingface/optimum-intel) | Interfejs łączący Transformers, Diffusers, Sentence Transformers i timm z OpenVINO, do uruchamiania inference na CPU, GPU i akceleratorach Intela. | Apache-2.0 |
| [PS5LM](https://github.com/cobanov/PS5LM) | Serwer modeli dla konsol PS5 po jailbreaku, który ładuje model GGUF na GPU konsoli przez llama.cpp i udostępnia API zgodne z OpenAI i Anthropic. | GPL-3.0 |
| [RKLLama](https://github.com/NotPunchnox/rkllama) | Serwer i klient LLM dla NPU Rockchip RK3588 i RK3576. | GPL-3.0 |
| [SGL-JAX](https://github.com/sgl-project/sglang-jax) | Silnik inference modeli LLM oparty na JAX, dla TPU Google, z continuous batching, KV cache na bazie radix tree, tensor parallelism i API zgodnym z OpenAI. | Apache-2.0 |
| [tkDNN](https://github.com/ceccocats/tkDNN) | Biblioteka głębokich sieci neuronowych zbudowana na prymitywach cuDNN i TensorRT do inference na płytkach NVIDIA Jetson i dedykowanych GPU; nie obsługuje treningu. | GPL-2.0 |
| [tpu-inference](https://github.com/vllm-project/tpu-inference) | Backend TPU dla vLLM z ujednoliconą obsługą JAX i PyTorch, w trakcie zmiany nazwy na vLLM JAX i przenoszenia do vllm-project/vllm-jax. | Apache-2.0 |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | Kompilator oparty na MLIR, który konwertuje modele PyTorch, ONNX, TFLite i Caffe oraz LLM-y z Hugging Face na pliki bmodel uruchamiane na TPU Sophgo. | BSD-2-Clause |
| [TrnRT](https://github.com/RunanywhereAI/trnrt) | Silnik inference dużych modeli językowych na AWS Trainium, który udostępnia API zgodne z OpenAI z jednej instancji trn2.48xlarge, używając kerneli NKI. | Apache-2.0 |
| [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) | Utrzymywany przez społeczność plugin sprzętowy, który uruchamia vLLM na NPU Huawei Ascend. | Apache-2.0 |
| [xFasterTransformer](https://github.com/intel/xFasterTransformer) | Rozwiązanie do inference modeli LLM na CPU x86, które może działać w trybie rozproszonym na wielu socketach i węzłach; Intel zarchiwizował projekt. | Apache-2.0 |

## Silniki dla konkretnych modeli

Silniki napisane dla jednego modelu lub jednej rodziny modeli.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AI00 RWKV Server](https://github.com/Ai00-X/ai00_server) | Serwer API do inference modeli językowych RWKV oparty na silniku web-rwkv, z interfejsem zgodnym z OpenAI, działający na dowolnym GPU z obsługą Vulkan. | MIT |
| [Backburner](https://github.com/StayLameBro/backburner) | Dzieli warstwy Qwen3.8-27B między Maca i iPhone'a połączone przez USB-C, aby przyspieszyć prefill i wydłużyć kontekst, a jako silnika używa forka llama.cpp. | MIT |
| [bitnet.cpp](https://github.com/microsoft/BitNet) | Oficjalny framework inference dla 1-bitowych modeli LLM, takich jak BitNet b1.58, ze zoptymalizowanymi kernelami dla CPU i GPU. | MIT |
| [ByteTransformer](https://github.com/bytedance/ByteTransformer) | Biblioteka inference dla transformerów typu BERT na GPU NVIDIA, z optymalizacjami bez paddingu, API dla Pythona i C++ oraz pluginem do PyTorcha. | Apache-2.0 |
| [cuBERT](https://github.com/zhihu/cuBERT) | Implementacja inference BERT bezpośrednio na NVIDIA CUDA/cuBLAS lub Intel MKL, bez TensorFlow. | MIT |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Framework inference używany w produkcyjnym servingu DeepSeek, oferujący inference offline dla DeepSeek-V4.1-Flash z MoE parallelism, speculative decoding i structured outputs. | Apache-2.0 |
| [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) | Stack inference w Rust dla DeepSeek-OCR, PaddleOCR-VL i DotsOCR z CLI i serwerem HTTP zgodnym z OpenAI, zbudowany na Candle. | Apache-2.0 |
| [Deltafin](https://github.com/gavamedia/deltafin) | Pojedyncza natywna binarka, która uruchamia pełny model Kimi K3 2.8T MoE na sprzęcie konsumenckim, z buildami na macOS arm64 i Linux x86-64/aarch64, używającymi Metal, CUDA lub CPU. | MIT |
| [dInfer](https://github.com/inclusionAI/dInfer) | Framework inference dla dyfuzyjnych modeli LLM, takich jak LLaDA, LLaDA-MoE i LLaDA2, z modułowym menedżerem iteracji dyfuzji, dekoderem i menedżerem KV cache oraz inference w batchach. | Apache-2.0 |
| [DwarfStar](https://github.com/antirez/ds4) | Natywny silnik inference dla DeepSeek V4 Flash i kilku modeli GLM i Qwen na sprzęcie konsumenckim, z backendami Metal, CUDA i ROCm oraz własnymi plikami GGUF. | MIT |
| [Edge0](https://github.com/Edge0-AI/Edge0) | Silnik inference oparty na GGML, z CLI i lokalnym serwerem API oraz modelami latent MoE, które strumieniują wagi z SSD, na macOS, iOS, Androida, Windowsa i Linuksa. | Apache-2.0 |
| [gemma.cpp](https://github.com/google/gemma.cpp) | Lekki, samodzielny silnik inference w C++ dla modeli Gemma od Google. | Apache-2.0 |
| [Infernix](https://github.com/Wallawalla47/Infernix) | Silnik inference w C++/CUDA do zadań agentowych na pojedynczej karcie NVIDIA RTX 5090, uruchamiający modele Qwen i Inkling 2 Mini; powstał jako fork NInfer. | Apache-2.0 |
| [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) | Przenośny silnik inference w C99 dla modelu Kimi K3, niewymagający BLAS, frameworka ani GPU, który strumieniuje wagi z dysku na maszynach z małą ilością RAM. | Apache-2.0 |
| [LLaMA\_MPS](https://github.com/jankais3r/LLaMA_MPS) | Zarchiwizowany projekt, który uruchamia inference LLaMA i Stanford Alpaca na GPU Apple Silicon przez PyTorch MPS. | GPL-3.0 |
| [Mistral Inference](https://github.com/mistralai/mistral-inference) | Zarchiwizowana oficjalna biblioteka z minimalnym kodem do uruchamiania modeli Mistral AI. | Apache-2.0 |
| [mojo-dllm](https://github.com/dllm-labs/mojo-dllm) | Silnik w Mojo do lokalnego inference dyfuzyjnych modeli językowych, takich jak LLaDA i Dream, ze skwantyzowanych plików GGUF, na CPU z opcjonalnym GPU NVIDIA. | Apache-2.0 |
| [rec](https://github.com/recursive-oss/rec) | Autorski silnik inference, który lokalnie uruchamia modele językowe od Recursive, do użytku w pojedynczej sesji. | Apache-2.0 |
| [rwkv.cpp](https://github.com/RWKV/rwkv.cpp) | Port RWKV na ggml do inference FP16 oraz INT4, INT5 i INT8 głównie na CPU, z opcjonalnym cuBLAS, biblioteką C i wrapperem w Pythonie, obsługujący RWKV od v4 do v7. | MIT |
| [slotstream](https://github.com/carloslfu/slotstream) | Natywny silnik w Swift na MLX i Metal, który uruchamia Qwen3.8-Flash-Next na Macach z Apple Silicon i pamięcią od 16 do 64 GB, strumieniując ekspertów z SSD do cache w RAM. | MIT |
| [Swiftlet](https://github.com/leonickson1/Swiftlet) | Runtime w Swift i Metal dla rodziny modeli MoE Qwen3-Next i Qwen3.5/3.6 na urządzeniach Apple, który trzyma gęsty rdzeń w pamięci, a wagi ekspertów strumieniuje z pamięci masowej. | Apache-2.0 |
| [vit.cpp](https://github.com/staghado/vit.cpp) | Implementacja inference modelu Vision Transformer (ViT) w czystym C/C++ na ggml, bez dodatkowych zależności. | MIT |
| [YoloDotNet](https://github.com/NickSwardh/YoloDotNet) | Biblioteka .NET do inference YOLO w czasie rzeczywistym, obejmująca modele od YOLOv5u do YOLOv26, YOLO-World, YOLO-E i RT-DETR, zbudowana na ONNX Runtime. | MIT |
| [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP) | Silnik inference w C++ dla modeli YOLO, obejmujący detekcję, segmentację i estymację głębi, z inference w batchach i ładowaniem modeli z pamięci. | AGPL-3.0 |

## Gotowe lokalne runnery

Aplikacje i serwery z wbudowanym silnikiem, które pobierają modele i uruchamiają je lokalnie bez większej konfiguracji.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AI Runner](https://github.com/Capsize-Games/airunner) | Usługa headless w Pythonie z workerami modeli i API HTTP oraz WebSocket do lokalnych LLM, speech-to-text, text-to-speech i generowania obrazów. | Apache-2.0 |
| [Atomic Chat](https://github.com/AtomicBot-ai/Atomic-Chat) | Aplikacja desktopowa i silnik inference: lokalnie uruchamia modele LLM z otwartymi wagami i udostępnia API zgodne z OpenAI na localhost:1337. | Apache-2.0 |
| [biniou](https://github.com/Woolverine94/biniou) | Self-hostowane web UI, które instaluje własne silniki do uruchamiania chatbotów, modeli obrazowych i innych modeli generatywnych na własnym komputerze, nawet bez dedykowanego GPU. | GPL-3.0 |
| [CatAI](https://github.com/withcatai/catai) | Uruchamia modele GGUF na własnym komputerze, z UI do czatu i lokalnym API dla Node.js; bazuje na node-llama-cpp. | MIT |
| [Cortex](https://github.com/janhq/cortex.cpp) | Lokalny serwer AI z CLI do pobierania modeli z Hugging Face, uruchamiania ich i udostępniania API HTTP; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [Docker Model Runner](https://github.com/docker/model-runner) | Narzędzie Dockera do pobierania, uruchamiania i servingu modeli AI przez Docker Desktop, Docker Engine lub samodzielną binarkę dmr, z integracją llama.cpp. | Apache-2.0 |
| [Edgen](https://github.com/edgenai/edgen) | Lokalny serwer GenAI niewymagający GPU, z API zgodnym z OpenAI do chat completions i speech-to-text opartego na Whisper. | Apache-2.0 |
| [GPT4All](https://github.com/nomic-ai/gpt4all) | Aplikacja desktopowa, która prywatnie uruchamia duże modele językowe na laptopach i komputerach stacjonarnych, bez wywołań API i bez GPU. | MIT |
| [Jan](https://github.com/janhq/jan) | Aplikacja desktopowa, która pobiera z Hugging Face i lokalnie uruchamia otwarte modele LLM, takie jak Llama, Gemma i Qwen, a także może łączyć się z chmurowymi dostawcami modeli. | Apache-2.0 |
| [KoboldCpp](https://github.com/LostRuins/koboldcpp) | Jednoplikowa aplikacja do lokalnego uruchamiania modeli GGUF, zbudowana na llama.cpp, z web UI oraz API zgodnymi z KoboldAI, OpenAI i Ollama. | AGPL-3.0 |
| [Kolosal](https://github.com/KolosalAI/Kolosal) | Aplikacja desktopowa open source do uruchamiania modeli LLM na własnym urządzeniu, na CPU z AVX2 i GPU AMD lub NVIDIA, pozycjonowana jako lekka alternatywa dla LM Studio. | Apache-2.0 |
| [Lemonade](https://github.com/lemonade-sdk/lemonade) | Lokalny serwer AI dla modeli do czatu, kodowania, mowy i obrazów na GPU i NPU, udostępniający API OpenAI, Anthropic i Ollama, z optymalizacjami pod AMD Ryzen AI. | Apache-2.0 |
| [Llama](https://github.com/ggml-org/Llama-macOS) | Aplikacja w pasku menu macOS, która uruchamia lokalny serwer llama.cpp z API zgodnym z OpenAI i wbudowanym web UI oraz instaluje modele GGUF z Hugging Face. | MIT |
| [Llama for Windows](https://github.com/ggml-org/Llama-Windows) | Aplikacja w zasobniku systemowym Windows 11, która lokalnie uruchamia modele llama.cpp, korzystając z istniejącego llama.exe lub pobierając go. | MIT |
| [LlamaEdge](https://github.com/LlamaEdge/LlamaEdge) | Projekt do uruchamiania aplikacji inference LLM i usług API zgodnych z OpenAI dla otwartych modeli LLM lokalnie lub na edge, obejmujący modele tekstowe, embeddingowe, speech-to-text i text-to-speech. | Apache-2.0 |
| [llamafile](https://github.com/mozilla-ai/llamafile) | Łączy llama.cpp z Cosmopolitan Libc w pojedyncze pliki wykonywalne uruchamiające LLM-y lokalnie na większości systemów operacyjnych i architektur CPU; zawiera też whisperfile do speech-to-text. | Apache-2.0 |
| [LocalAI](https://github.com/mudler/LocalAI) | Self-hostowany serwer, który uruchamia otwarte modele do czatu, obrazów, mowy i wideo, udostępniając je przez API zgodne z OpenAI i Anthropic, na NVIDIA, AMD, Intel, Apple Silicon, Vulkan lub CPU. | MIT |
| [Ollama](https://github.com/ollama/ollama) | Uruchamia jedną komendą otwarte modele z biblioteki modeli i udostępnia je przez CLI i REST API w systemach macOS, Windows i Linux. | MIT |
| [Portable Local Studio](https://github.com/techjarves/Portable-Local-Studio) | Przenośne GUI z wbudowanymi silnikami llama.cpp, stable-diffusion.cpp i whisper.cpp do lokalnego czatu z LLM, generowania obrazów i speech-to-text oraz Kokoro do text-to-speech. | MIT |
| [QVAC](https://github.com/tetherto/qvac) | SDK AI typu local-first dla JavaScriptu, TypeScriptu i Pythona, z serwerem HTTP zgodnym z OpenAI, które uruchamia otwarte modele offline w systemach Linux, macOS, Windows, Android i iOS. | Apache-2.0 |
| [RamaLama](https://github.com/containers/ramalama) | Narzędzie do lokalnego servingu modeli AI i czatu z nimi w kontenerach OCI, pobierające obraz kontenera dopasowany do GPU hosta. | MIT |

## Implementacje badawcze i edukacyjne

Prototypy badawcze z publikacji i zwięzłe implementacje napisane do nauki.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [calm](https://github.com/zeux/calm) | Zarchiwizowana, minimalna implementacja inference modeli językowych w CUDA/Metal bez zależności, nastawiona na wykorzystanie jednego GPU przy pojedynczym batchu, do eksperymentów i prototypowania. | MIT |
| [deepseek.cpp](https://github.com/andrewkchan/deepseek.cpp) | Implementacja inference w C++ działająca wyłącznie na CPU, dla rodziny modeli DeepSeek, celowo mała i łatwa do przerabiania, z myślą o nauce. | MIT |
| [DistServe](https://github.com/LLMServe/DistServe) | Badawczy system servingu LLM, który rozdziela prefill i decoding na osobne GPU i obsługuje transfer KV cache, z biblioteką C++ SwiftTransformer jako backendem. | Apache-2.0 |
| [flex-nano-vllm](https://github.com/changjonathanc/flex-nano-vllm) | Minimalny silnik inference w stylu vLLM dla Gemma 2, zbudowany wyłącznie na FlexAttention, bez zależności od flash-attn i bez własnego kernela Triton. | MIT |
| [gpt-fast](https://github.com/meta-pytorch/gpt-fast) | Generowanie tekstu natywnie w PyTorch dla modeli z rodziny LLaMA i Mixtral, w mniej niż 1000 liniach Pythona, z kwantyzacją int8/int4, speculative decoding i tensor parallelism. | BSD-3-Clause |
| [Jev Visual](https://github.com/hr98w/jev-visual) | Mały, gotowy do uruchomienia projekt do nauki inference modeli vision-language na Apple Silicon, który ocenia kandydujące odpowiedzi dotyczące obrazu za pomocą Qwen3.5-0.8B na MLX. | MIT |
| [KuiperInfer](https://github.com/zjhellofss/KuiperInfer) | Projekt otwartego kursu, który od zera buduje framework inference w C++, z backendami CPU i CUDA dla Llama i Qwen2.5 oraz modeli CNN, takich jak ResNet, UNet i YOLOv5. | MIT |
| [layer](https://github.com/cloudkj/layer) | Program wiersza poleceń wykonujący inference sieci neuronowych w stylu Uniksa: każdy typ warstwy to podkomenda, a tekstowe strumienie liczb łączy się potokami. | MIT |
| [llama2.c](https://github.com/karpathy/llama2.c) | Edukacyjny, jednoplikowy program w C liczący około 700 linii, który uruchamia modele o architekturze Llama 2, od małych checkpointów TinyStories po modele Meta Llama 2 w fp32. | MIT |
| [llama2.mojo](https://github.com/tairov/llama2.mojo) | Port llama2.c w czystym Mojo, który uruchamia na CPU małe modele Llama 2, takie jak checkpointy stories i TinyLlama 1.1B. | MIT |
| [Llama3.java](https://github.com/mukel/llama3.java) | Jednoplikowa implementacja inference Llama 3, 3.1 i 3.2 w Javie, z parserem GGUF i bez zależności, przeznaczona do edukacji i tuningu kompilatora JVM. | MIT |
| [llm.asm](https://github.com/alesha-pro/llm.asm) | Silniki inference Qwen3 napisane w asemblerze x86-64, od małego statycznego pliku ELF po silnik GPU typu bare-metal i system operacyjny UEFI, bez żadnych zależności od libc. | MIT |
| [lm.rs](https://github.com/samuel-vitorino/lm.rs) | Minimalna implementacja w Rust do uruchamiania modeli językowych na CPU, w tym Llama 3.2 oraz modeli Phi-3.5 mini i vision. | MIT |
| [LoongServe](https://github.com/LoongServe/LoongServe) | Badawcza implementacja LoongServe, który serwuje modele LLM z długim kontekstem, wykorzystując elastic sequence parallelism. | Apache-2.0 |
| [Mini-SGLang](https://github.com/sgl-project/mini-sglang) | Zwięzła implementacja SGLang w Pythonie licząca około 5000 linii, napisana, by objaśnić serving LLM z radix cache i chunked prefill. | MIT |
| [Mirage Persistent Kernel](https://github.com/mirage-project/mirage) | Kompilator i runtime przekształcający inference LLM na wielu GPU w jeden scalony megakernel. | Apache-2.0 |
| [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) | Silnik w stylu vLLM napisany od zera w około 1200 liniach Pythona, z prefix caching, tensor parallelism i CUDA graphs. | MIT |
| [PainlessInferenceAcceleration](https://github.com/alipay/PainlessInferenceAcceleration) | Toolkit dla modeli LLM z frameworkiem FLOOD do inference z pipeline parallelism i frameworkiem LOOKAHEAD do speculative decoding z trie cache. | MIT |
| [Punica](https://github.com/punica-ai/punica) | Badawczy system do servingu wielu modeli LLM po fine-tuningu LoRA na jednym współdzielonym modelu pretrenowanym, z kernelem CUDA segmented gather matrix-vector; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [qwen600.cu](https://github.com/yassa9/qwen600) | Edukacyjny, statyczny silnik inference w CUDA z pojedynczym batchem dla modelu Qwen3-0.6B instruct w bf16. | MIT |
| [RedKnot](https://github.com/rednote-machine-learning/RedKnot) | Projekt badawczy dotyczący servingu LLM z długim kontekstem, wykorzystującego head-aware KV reuse, z branchami deweloperskimi opartymi na DeepInfer, SGLang i vLLM. | Apache-2.0 |
| [Resin](https://github.com/ekzhang/resin) | Eksperymentalna biblioteka elementów składowych silników inference LLM: scheduler, KV cache i serwer metryk w Rust, współpracujące z runnerami w Pythonie z kernelami specyficznymi dla modeli. | Apache-2.0 |
| [Sarathi-Serve](https://github.com/microsoft/sarathi-serve) | Framework do servingu LLM z publikacji na OSDI 2024, testowany na GPU H100 i A100. | Apache-2.0 |
| [ShadowKV](https://github.com/ByteDance-Seed/ShadowKV) | Kod badawczy do training-free inference LLM z długim kontekstem, który trzyma skompresowany KV cache na GPU, a resztę offloaduje. | Apache-2.0 |
| [SSD](https://github.com/tanishqkumar/ssd) | Lekki silnik inference z referencyjną implementacją speculative speculative decoding, w którym drafting i weryfikacja działają równolegle na osobnym sprzęcie. | MIT |
| [SwiftInfer](https://github.com/hpcaitech/SwiftInfer) | Implementacja Streaming-LLM z attention sinks do inference na długich wejściach, zbudowana na API TensorRT-LLM, z przykładem dla Llama. | Apache-2.0 |
| [SwiftLLM](https://github.com/interestingLSY/swiftLLM) | Zwięzły system inference LLM w około 2k liniach Pythona, zbudowany do badań nad systemami. | Apache-2.0 |
| [tiny-llm](https://github.com/skyzh/tiny-llm) | Praktyczny kurs i implementacja inference LLM na Apple Silicon, która ładuje model Qwen3 i generuje tekst, krok po kroku dodając kernele i komponenty servingu. | Apache-2.0 |
| [tiny-vllm](https://github.com/jmaczan/tiny-vllm) | Edukacyjny serwer inference LLM w C++ i CUDA, mniejszy brat vLLM, wraz z kursem, który przeprowadza przez jego implementację. | Apache-2.0 |
| [vAttention](https://github.com/microsoft/vattention) | Badawczy menedżer pamięci KV cache do servingu LLM, korzystający z API pamięci wirtualnej CUDA, dostarczany ze zmodyfikowanym Sarathi-Serve do porównania z PagedAttention. | MIT |

## Distributed serving infrastructure

Orchestration, request routing, disaggregated prefill and decode, and KV-cache layers that run engines across many GPUs and nodes.

| Silnik | Opis | Licencja |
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

| Silnik | Opis | Licencja |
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

| Silnik | Opis | Licencja |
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
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Cross-platform inference and training accelerator for ONNX models, with execution providers for CPUs, GPUs and NPUs and bindings for many languages. **Repozytorium niedostępne:** Microsoft made its ONNX Runtime repositories private around 2026-11-18 while investigating malicious content. | MIT |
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

| Silnik | Opis | Licencja |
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
| [nGraph](https://github.com/NervanaSystems/ngraph) | Archived graph library for running models from popular frameworks with Python wheels; development moved to OpenVINO. Następca: [OpenVINO](https://github.com/openvinotoolkit/openvino). | Apache-2.0 |
| [ONNX-MLIR](https://github.com/onnx/onnx-mlir) | Compiler that lowers ONNX graphs through MLIR to LLVM bytecode and C or Java libraries, with Python, C, C++ and Java runtimes and support for IBM Telum accelerators. | Apache-2.0 |
| [Timber](https://github.com/kossisoroyce/timber) | Ahead-of-time compiler that turns XGBoost, LightGBM, scikit-learn, CatBoost and ONNX tree and linear models into native C99 inference code. | Apache-2.0 |
| [Torch-TensorRT](https://github.com/pytorch/TensorRT) | Compiler that brings NVIDIA TensorRT to PyTorch, usable through torch.compile or as a model export path for NVIDIA GPUs. | BSD-3-Clause |
| [XLA](https://github.com/openxla/xla) | Machine learning compiler that optimizes models from PyTorch, TensorFlow and JAX for execution on GPUs, CPUs and ML accelerators. | Apache-2.0 |

## Speech and audio

Engines for speech recognition, text-to-speech and other audio models.

| Silnik | Opis | Licencja |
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
| [Piper (rhasspy)](https://github.com/rhasspy/piper) | Original fast, local neural text-to-speech system. Następca: [Piper](https://github.com/OHF-Voice/piper1-gpl). | MIT |
| [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) | Small speaker-independent continuous speech recognition engine from Carnegie Mellon University, built with CMake for Linux and Windows. | BSD-2-Clause |
| [pocketsphinx-go](https://github.com/xlab/pocketsphinx-go) | Go bindings for the CMU PocketSphinx speech recognition engine. | MIT |
| [Rapid ASR](https://github.com/RapidAI/RapidASR) | Cross-platform Paraformer speech recognition converted for ONNX Runtime. Następca: [FunASR](https://github.com/modelscope/FunASR). | MIT |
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

| Silnik | Opis | Licencja |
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

| Silnik | Opis | Licencja |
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

| Silnik | Opis | Licencja |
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

## Projekty spoza katalogu

Projekty często nazywane silnikami inference, które nie spełniają [kryteriów włączenia](#kryteria-włączenia).

| Projekt | Powód |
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

## Kryteria włączenia

Wpis musi spełniać wszystkie te warunki:

1. **Uruchamia inference.** Jego głównym zadaniem jest uruchamianie
   wytrenowanych modeli machine learning: to silnik, runtime, biblioteka
   inference, kompilator, serwer modeli, gotowy lokalny runner albo system,
   który rozkłada inference na wiele urządzeń lub serwerów.
2. **Jest open source.** Kod jest publiczny na
   [licencji zatwierdzonej przez OSI](https://opensource.org/licenses)
   (akceptowane identyfikatory: `OSI_LICENSES` w `scripts/catalog.py`,
   rozszerzane w razie potrzeby), sprawdzonej w pliku LICENSE projektu. Gdy
   projekt jest dostępny także na innych warunkach, np. na licencji
   komercyjnej, wpis podaje tylko licencje zatwierdzone przez OSI.
3. **Da się go użyć jako narzędzia.** To oprogramowanie, które można
   zainstalować i wskazać mu modele przez CLI, API albo bibliotekę. Poza
   zakresem: kursy i listy, czatowe front-endy, które wywołują inny silnik,
   agenci AI, API gateway'e, konwertery modeli, narzędzia do kwantyzacji,
   biblioteki kerneli i tensorów oraz ogólne frameworki tensorowe.
4. **Jest rozpoznawalny.** Repozytorium ma co najmniej 300 gwiazdek na GitHubie
   (`MIN_STARS` w `scripts/policy.py`). Wpis poniżej tego progu podaje powód
   w `notable_because`.

Zarchiwizowane i nieaktywne projekty zostają na liście, dopóki spełniają
kryteria. Projekt, którego repozytorium jest chwilowo niedostępne, zostaje na
liście z podanym powodem, jak ONNX Runtime od czasu, gdy jego repozytoria stały
się prywatne około 2026-11-18. Rozpoznawalne projekty, które nie spełniają
któregoś kryterium, są wymienione z powodem w sekcji
[Projekty spoza katalogu](#projekty-spoza-katalogu). Silniki inference oparte
na regułach (systemy ekspertowe) i programowanie probabilistyczne są poza
zakresem tej listy.

## Jak dodać lub zmienić wpis

1. Utwórz środowisko wirtualne z przypiętymi wersjami narzędzi, używając wersji
   Pythona z `.python-version`:
   `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`.
   `make` używa `.venv`, jeśli istnieje.
2. Dodaj albo popraw wpis `[[engine]]` w `data/engines/<category>.toml` albo
   wpis `[[project]]` w `data/excluded.toml`. Pola i ich reguły są zdefiniowane
   w jednym miejscu, w `scripts/catalog.py` (`ENGINE_SCHEMA` i klasy
   rekordów); `make check` zgłasza wpisy, które je łamią.
3. Uruchom `make readme`, żeby wygenerować listę powyżej od nowa, potem
   `make check` i `GITHUB_TOKEN=$(gh auth token) make online`, które sprawdza,
   czy każde repozytorium istnieje pod tą nazwą, czy licencja się zgadza i czy
   projekt jest rozpoznawalny, i otwórz pull request.

## Licencja

[MIT](LICENSE)
