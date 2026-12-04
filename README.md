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
- [Infrastruktura rozproszonego servingu](#infrastruktura-rozproszonego-servingu)
- [Serwery modeli i frameworki do servingu](#serwery-modeli-i-frameworki-do-servingu)
- [Uniwersalne runtime'y inference](#uniwersalne-runtimey-inference)
- [Kompilatory inference](#kompilatory-inference)
- [Mowa i audio](#mowa-i-audio)
- [Generowanie obrazów i wideo](#generowanie-obrazów-i-wideo)
- [Embeddingi i reranking](#embeddingi-i-reranking)
- [Modele decyzyjne](#modele-decyzyjne)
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

## Infrastruktura rozproszonego servingu

Orkiestracja, routing requestów, disaggregated prefill/decode oraz warstwy KV cache do uruchamiania silników na wielu GPU i węzłach.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AI Horde](https://github.com/Haidra-Org/AI-Horde) | Prowadzona przez społeczność usługa, która rozsyła requesty generowania obrazów i tekstu do wolontariackich workerów GPU, z REST API i endpointem zgodnym z OpenAI. | AGPL-3.0 |
| [AIBrix](https://github.com/vllm-project/aibrix) | Control plane Kubernetes dla inference LLM, który kieruje requesty do vLLM, SGLang lub TensorRT-LLM na podstawie bieżącego stanu silników i obsługuje autoscaling oraz adaptery LoRA. | Apache-2.0 |
| [CacheRoute](https://github.com/AstraNetLab/CacheRoute) | Framework do schedulingu LLM zbudowany na vLLM i LMCache, umożliwiający elastyczne ponowne wykorzystanie KV cache między systemami LLM. | Apache-2.0 |
| [GPUStack](https://github.com/gpustack/gpustack) | Menedżer klastrów GPU, który konfiguruje w klastrach silniki inference, takie jak vLLM, SGLang i TensorRT-LLM, z prefill/decode disaggregation i API dla modeli LLM, głosowych, obrazowych i wideo. | Apache-2.0 |
| [InfiniStore](https://github.com/bytedance/InfiniStore) | KV store dla klastrów inference LLM, który przesyła i ponownie wykorzystuje KV cache między węzłami prefill i decode lub służy jako dodatkowa pula cache, zintegrowany z vLLM przez LMCache. | Apache-2.0 |
| [KubeAI](https://github.com/kubeai-project/kubeai) | Operator Kubernetes, który wdraża i skaluje serwery modeli LLM, embeddingowych, rerankingowych i speech-to-text, obsługując vLLM, Ollama i FasterWhisper. | Apache-2.0 |
| [kvcached](https://github.com/ovg-project/kvcached) | Biblioteka KV cache do servingu LLM na współdzielonych GPU, zapewniająca elastyczną alokację KV zależną od zapotrzebowania dzięki pamięci wirtualnej; integruje się z vLLM i SGLang. | Apache-2.0 |
| [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) | API Kubernetes LeaderWorkerSet i DisaggregatedSet do wdrażania workloadów inference LLM typu multi-host i disaggregated, projektowane wspólnie z llm-d. | Apache-2.0 |
| [llm-d](https://github.com/llm-d/llm-d) | Stack do servingu na Kubernetes działający nad vLLM i SGLang, z routingiem uwzględniającym prefix cache, wielopoziomowym zarządzaniem KV cache i prefill/decode disaggregation. | Apache-2.0 |
| [llmaz](https://github.com/InftyAI/llmaz) | Platforma inference w fazie alfa dla modeli LLM na Kubernetes, integrująca się z backendami inference, takimi jak vLLM, SGLang i llama.cpp. | Apache-2.0 |
| [Llumnix (Ray-based v0)](https://github.com/llumnix-project/llumnix-ray) | Wieloinstancyjny system servingu LLM z architekturą opartą na Ray do schedulingu requestów między instancjami, nadający się do lokalnych wdrożeń i eksperymentów ze schedulingiem. | Apache-2.0 |
| [LMCache](https://github.com/LMCache/LMCache) | Warstwa zarządzania KV cache dla skalowalnego inference LLM, którą podłącza się do silników servingu LLM. | Apache-2.0 |
| [ModelSphere](https://github.com/modelsphere/modelsphere) | Platforma inference LLM, która wdraża SGLang i vLLM na Kubernetes, na heterogenicznych akceleratorach, z autoscalingiem, prefill/decode disaggregation i współdzieloną pulą KV cache. | Apache-2.0 |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Architektura servingu LLM typu disaggregated od Moonshot AI, zbudowana wokół KVCache, z transfer engine opublikowanym na PyPI w buildach dla CUDA, bez CUDA i dla NPU. | Apache-2.0 |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Warstwa orkiestracji w skali centrum danych, która zamienia SGLang, TensorRT-LLM lub vLLM w usługę wielowęzłową z routingiem uwzględniającym KV cache i disaggregated prefill and decode. | Apache-2.0 |
| [NVIDIA Personal AI Router](https://github.com/NVIDIA/Personal-AI-Router) | Lokalny router, który wykrywa komputery w sieci, zarządza ich silnikami inference i kieruje każdy request do odpowiedniego węzła przez API Ollama, OpenAI i Anthropic. | Apache-2.0 |
| [OME](https://github.com/ome-projects/ome) | Operator Kubernetes do servingu LLM, który zarządza modelami, dobiera runtime'y i wdraża silniki, takie jak SGLang, z prefill-decode disaggregation i inference na wielu węzłach. | Apache-2.0 |
| [Paddler](https://github.com/intentee/paddler) | Load balancer i platforma servingu LLM z wbudowanym silnikiem llama.cpp, dynamicznie dodawanymi agentami do autoscalingu, buforowaniem requestów i podmianą modeli. | Apache-2.0 |
| [ServerlessLLM](https://github.com/ServerlessLLM/ServerlessLLM) | System do wdrażania wielu modeli LLM na współdzielonych GPU z szybkim ładowaniem modeli, działający jako klaster z CLI do deployu i magazynem checkpointów torch. | Apache-2.0 |
| [Unified Cache Manager](https://github.com/ModelEngine-Group/unified-cache-management) | Warstwa KV cache, która między silnikami inference a pamięcią masową zarządza ponownym użyciem, rozmieszczeniem i przenoszeniem cache, w tym transferem prefill/decode. | MIT |
| [vLLM Production Stack](https://github.com/vllm-project/production-stack) | Referencyjna implementacja stacku inference na Kubernetes opartego na vLLM, z routingiem requestów, offloadingiem KV cache i dashboardem metryk. | Apache-2.0 |

## Serwery modeli i frameworki do servingu

Uniwersalne serwery i frameworki, które udostępniają przez API modele z wielu frameworków.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [BentoML](https://github.com/bentoml/BentoML) | Biblioteka w Pythonie do budowania systemów servingu online i API inference dla dowolnych modeli AI, z dynamicznym batchingiem, pipeline'ami wielomodelowymi i wdrażaniem na Docker lub Kubernetes. | Apache-2.0 |
| [BlindAI](https://github.com/mithril-security/blindai) | Serwer i klient w Pythonie do odpytywania i wdrażania modeli AI w sprzętowych Trusted Execution Environments, by zachować poufność danych wejściowych; projekt nie jest już aktywnie utrzymywany. | Apache-2.0 |
| [DeepDetect](https://github.com/jolibrain/deepdetect) | Runtime do deep learningu, CLI i serwer REST dla Torch i TensorRT, serwujący modele do obrazów, tekstu, danych tabelarycznych, szeregów czasowych i segmentacji. | LGPL-3.0 |
| [dl\_inference](https://github.com/wuba/dl_inference) | Usługa inference od 58.com serwująca modele TensorFlow, PyTorch i Caffe, w tym zoptymalizowane w TensorRT, z katalogu modeli, z wielowęzłowym load balancingiem i ujednoliconym interfejsem RPC. | Apache-2.0 |
| [Flama](https://github.com/vortico/flama) | Framework w Pythonie, który serwuje modele predykcyjne i generatywne jako produkcyjne API na rdzeniu w Rust. | Apache-2.0 |
| [Inference](https://github.com/roboflow/inference) | Self-hostowany serwer inference do computer vision z Workflows dla kamer i urządzeń edge; katalogi enterprise i dołączone modele mają osobne licencje. | Apache-2.0 |
| [KServe](https://github.com/kserve/kserve) | Platforma na Kubernetes do servingu modeli generatywnych i predykcyjnych z wielu frameworków, z backendami vLLM i llm-d oraz protokołem inference zgodnym z OpenAI. | Apache-2.0 |
| [LitServe](https://github.com/Lightning-AI/LitServe) | Minimalny framework w Pythonie do budowy własnych serwerów inference AI z kontrolą nad batchingiem, routingiem, streamingiem i autoscalingiem multi-GPU, działający z dowolnym modelem PyTorch lub vLLM. | Apache-2.0 |
| [MLServer](https://github.com/SeldonIO/MLServer) | Serwer inference dla modeli uczenia maszynowego przez REST i gRPC, zgodny z KFServing V2 Dataplane, z servingiem wielu modeli i równoległymi workerami inference. | Apache-2.0 |
| [Mosec](https://github.com/mosecorg/mosec) | Framework do servingu modeli z warstwą webową w Rust i interfejsem w Pythonie, oferujący dynamiczny batching i etapy CPU/GPU w pipeline dla dowolnego frameworka ML. | Apache-2.0 |
| [Multi Model Server](https://github.com/awslabs/multi-model-server) | Zarchiwizowane narzędzie do servingu modeli deep learning wytrenowanych w dowolnym frameworku przez endpointy HTTP, z CLI serwera i gotowymi obrazami Docker. | Apache-2.0 |
| [OpenLLM](https://github.com/bentoml/OpenLLM) | CLI, które jedną komendą uruchamia otwarte lub własne modele LLM jako endpointy API zgodne z OpenAI, z wbudowanym UI do czatu. | Apache-2.0 |
| [Pinferencia](https://github.com/underneathall/pinferencia) | Serwer inference modeli w Pythonie, który serwuje dowolny model, nawet pojedynczą funkcję, za pomocą kilku dodatkowych linii kodu. | Apache-2.0 |
| [PyTriton](https://github.com/triton-inference-server/pytriton) | Framework w Pythonie w stylu Flask/FastAPI do servingu modeli i funkcji Pythona przez NVIDIA Triton Inference Server. | Apache-2.0 |
| [Ray Serve](https://github.com/ray-project/ray) | Biblioteka do servingu modeli zbudowana na Ray, z kompozycją modeli, autoscalingiem i API do servingu LLM; repozytorium obejmuje cały Ray. | Apache-2.0 |
| [SIE](https://github.com/superlinked/sie) | Serwer inference, który udostępnia modele do embeddingów, retrievalu, konwersji dokumentów, structured output i czatu przez jedno API zgodne z OpenAI, z konfiguracjami Kubernetes i Helm. | Apache-2.0 |
| [TensorFlow Serving](https://github.com/tensorflow/serving) | System servingu, który zarządza wersjami wytrenowanych modeli i udostępnia endpointy inference gRPC i HTTP, z integracją z TensorFlow i obsługą innych typów modeli. | Apache-2.0 |
| [TorchServe](https://github.com/pytorch/serve) | Narzędzie do servingu i skalowania modeli PyTorch na produkcji; według README nie jest już aktywnie utrzymywane. | Apache-2.0 |
| [transformer-deploy](https://github.com/ELS-RD/transformer-deploy) | Narzędzie wiersza poleceń, które optymalizuje modele Hugging Face Transformer i wdraża je na produkcję z użyciem ONNX Runtime, TensorRT i Triton Inference Server. | Apache-2.0 |
| [Triton Inference Server](https://github.com/triton-inference-server/server) | Serwer inference, który wdraża modele z TensorRT, PyTorch, ONNX, OpenVINO, Python i innych frameworków na GPU NVIDIA, CPU x86 i ARM lub AWS Inferentia. | BSD-3-Clause |
| [Truss](https://github.com/basetenlabs/truss) | CLI i framework do servingu modeli w Pythonie, który pakuje kod modelu i zależności oraz serwuje modele zbudowane z użyciem transformers, diffusers, vLLM, SGLang lub TensorRT-LLM. | MIT |
| [Xinference](https://github.com/xorbitsai/inference) | Rozproszona platforma inference, która uruchamia wbudowane modele językowe, wizyjne, embeddingowe, rerankingowe, obrazowe, audio i wideo na sprzęcie od laptopa po klaster. | Apache-2.0 |

## Uniwersalne runtime'y inference

Uruchamiają wytrenowane sieci neuronowe z formatów takich jak ONNX i TFLite na serwerach, komputerach PC i urządzeniach edge.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [Adlik](https://github.com/Adlik/Adlik) | Framework end-to-end, który kompiluje modele deep learning i wdraża je z silnikiem inference w kontenerach w chmurze i na urządzeniach embedded. | Apache-2.0 |
| [Anakin](https://github.com/PaddlePaddle/Anakin) | Wieloplatformowy silnik inference od Baidu dla sieci neuronowych na GPU, x86 i ARM, z fuzją grafu, ponownym użyciem pamięci i integracją NVIDIA TensorRT; repozytorium jest zarchiwizowane. | Apache-2.0 |
| [Bolt](https://github.com/huawei-noah/bolt) | Lekka biblioteka deep learning do wdrażania sieci neuronowych, automatyzująca pipeline wdrożeniowy na heterogenicznych urządzeniach. | MIT |
| [FlashRT](https://github.com/flashrt-project/FlashRT) | Silnik inference czasu rzeczywistego dla workloadów z małym batchem wrażliwych na latency, takich jak polityki robotów i modele do prowadzenia pojazdów, z backendami CUDA, HIP i AscendC. | Apache-2.0 |
| [frugally-deep](https://github.com/Dobiasd/frugally-deep) | Biblioteka C++ typu header-only, która wykonuje inference modeli Keras bez linkowania TensorFlow. | MIT |
| [InfiniTensor](https://github.com/InfiniTensor/InfiniTensor) | Runtime, który importuje grafy obliczeniowe ONNX i wykonuje je na natywnym runtime CPU lub na akceleratorach przez InfiniOps i InfiniRT. | Apache-2.0 |
| [LiteRT](https://github.com/google-ai-edge/LiteRT) | Runtime od Google do ML i GenAI na urządzeniu, na platformach edge z akceleracją GPU i NPU; następca TensorFlow Lite. | Apache-2.0 |
| [Msnhnet](https://github.com/msnh2012/Msnhnet) | Mini framework inference w C++ inspirowany przez darknet i PyTorch, z opcjonalnym OpenBLAS i obsługą systemów Windows, Linux i macOS. | MIT |
| [ncnn](https://github.com/Tencent/ncnn) | Framework inference sieci neuronowych na platformy mobilne, embedded i desktopowe, z backendami CPU i Vulkan GPU oraz pnnx do konwersji modeli PyTorch i ONNX. | BSD-3-Clause |
| [Neuropod](https://github.com/uber/neuropod) | Biblioteka z jednolitym interfejsem do uruchamiania modeli deep learning z TensorFlow, PyTorch, TorchScript, Keras i Ludwig w C++ i Pythonie. | Apache-2.0 |
| [nndeploy](https://github.com/nndeploy/nndeploy) | Framework do wdrażania AI z wizualnymi workflowami, który integruje 13 frameworków inference dla urządzeń desktopowych, mobilnych i edge. | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Wieloplatformowy akcelerator inference i treningu dla modeli ONNX, z execution providerami dla CPU, GPU i NPU oraz bindingami dla wielu języków. **Repozytorium niedostępne:** Microsoft około 2026-11-18 zmienił swoje repozytoria ONNX Runtime na prywatne w trakcie badania złośliwej zawartości. | MIT |
| [onnx-go](https://github.com/oramasearch/onnx-go) | Biblioteka w Go, która dekoduje modele ONNX do backendu obliczeniowego, takiego jak Gorgonia, aby można je było uruchamiać z kodu w Go. | MIT |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Toolkit do optymalizacji i wdrażania inference deep learning dla modeli z PyTorch, TensorFlow, ONNX i innych frameworków na CPU x86 i ARM, GPU Intel i akceleratorach AI. | Apache-2.0 |
| [PPLNN](https://github.com/OpenPPL/ppl.nn) | Silnik inference deep learning od OpenPPL, który uruchamia modele ONNX i zawiera funkcje dla LLM. | Apache-2.0 |
| [RTen](https://github.com/robertknight/rten) | Runtime uczenia maszynowego napisany w Rust, który uruchamia modele ONNX wytrenowane we frameworkach takich jak PyTorch. | Apache-2.0 |
| [RTNeural](https://github.com/jatinchowdhury18/RTNeural) | Lekki silnik inference sieci neuronowych w C++, zaprojektowany dla systemów czasu rzeczywistego, zwłaszcza do przetwarzania audio w czasie rzeczywistym. | BSD-3-Clause |
| [TNN](https://github.com/Tencent/TNN) | Framework inference sieci neuronowych od Tencent Youtu Lab na platformy mobilne, desktopowe i serwerowe, z backendami ARM, OpenCL, Metal, NPU, X86 i CUDA. | BSD-3-Clause |
| [tract](https://github.com/sonos/tract) | Silnik inference napisany w Rust, który ładuje modele ONNX i NNEF i uruchamia je na CPU ARM klasy embedded, GPU NVIDIA i Apple, WebAssembly i systemach desktopowych. | Apache-2.0 OR MIT |
| [TurboTransformers](https://github.com/Tencent/TurboTransformers) | Runtime do inference enkoderów i dekoderów transformerowych na CPU i GPU, z API w Pythonie i C++, wejściami o zmiennej długości i smart batchingiem. | BSD-3-Clause |
| [Wonnx](https://github.com/webonnx/wonnx) | Runtime inference ONNX z akceleracją GPU, napisany w Rust, działający natywnie przez Vulkan, Metal i DX12 oraz w przeglądarce; repozytorium jest zarchiwizowane. | Apache-2.0 |

## Kompilatory inference

Kompilują modele do zoptymalizowanego kodu lub kerneli dla urządzenia docelowego.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [AITemplate](https://github.com/facebookincubator/AITemplate) | Framework w Pythonie, który przekłada sieci neuronowe na kod CUDA lub HIP C++ do inference na GPU NVIDIA i AMD, kompilując każdy model do samodzielnego pliku binarnego. | Apache-2.0 |
| [Apache TVM](https://github.com/apache/tvm) | Otwarty framework kompilatorowy dla uczenia maszynowego, który optymalizuje modele i generuje kod dla CPU, GPU i innych akceleratorów. | Apache-2.0 |
| [BladeDISC](https://github.com/alibaba/BladeDISC) | Kompilator z obsługą dynamicznych kształtów dla obciążeń uczenia maszynowego, z frontendami dla TensorFlow i PyTorch. | Apache-2.0 |
| [Buddy MLIR](https://github.com/buddy-compiler/buddy-mlir) | Framework kompilatorowy oparty na MLIR, który łączy języki dziedzinowe z architekturami dziedzinowymi. | Apache-2.0 |
| [Hidet](https://github.com/hidet-org/hidet) | Kompilator do deep learningu w Pythonie, który kompiluje modele PyTorch i ONNX w całości do kerneli CUDA, z myślą o inference na GPU NVIDIA. | Apache-2.0 |
| [hls4ml](https://github.com/fastmachinelearning/hls4ml) | Pakiet Pythona, który przekłada wytrenowane modele uczenia maszynowego na firmware FPGA przez syntezę wysokiego poziomu, z myślą o inference z ultraniskim latency. | Apache-2.0 |
| [Hummingbird](https://github.com/microsoft/hummingbird) | Biblioteka, która kompiluje wytrenowane klasyczne modele ML (scikit-learn, LightGBM, XGBoost) do obliczeń tensorowych wykonywanych w PyTorch, ONNX lub TVM. | MIT |
| [IREE](https://github.com/iree-org/iree) | Kompilator end-to-end i runtime oparte na MLIR, które sprowadzają modele ML do ujednoliconego IR na potrzeby wdrożeń w centrach danych, na urządzeniach mobilnych i edge. | Apache-2.0 WITH LLVM-exception |
| [Luminal](https://github.com/luminal-ai/luminal) | Kompilator inference ogólnego przeznaczenia napisany w Rust, z referencyjnym runtime'em. | Apache-2.0 |
| [MagiCompiler](https://github.com/SandAI-org/MagiCompiler) | Framework kompilatora i runtime'u zbudowany na torch.compile, który kompiluje cały graf na potrzeby multimodalnego inference i treningu uwzględniającego FSDP. | Apache-2.0 |
| [nGraph](https://github.com/NervanaSystems/ngraph) | Zarchiwizowana biblioteka grafowa do uruchamiania modeli z popularnych frameworków, z pakietami wheel dla Pythona; rozwój przeniesiono do OpenVINO. Następca: [OpenVINO](https://github.com/openvinotoolkit/openvino). | Apache-2.0 |
| [ONNX-MLIR](https://github.com/onnx/onnx-mlir) | Kompilator, który przez MLIR sprowadza grafy ONNX do bytecode'u LLVM i bibliotek w C lub Javie, z runtime'ami dla Pythona, C, C++ i Javy oraz obsługą akceleratorów IBM Telum. | Apache-2.0 |
| [Timber](https://github.com/kossisoroyce/timber) | Kompilator ahead-of-time, który zamienia drzewiaste i liniowe modele XGBoost, LightGBM, scikit-learn, CatBoost i ONNX w natywny kod inference w C99. | Apache-2.0 |
| [Torch-TensorRT](https://github.com/pytorch/TensorRT) | Kompilator, który wprowadza NVIDIA TensorRT do PyTorch, do użycia przez torch.compile lub jako ścieżka eksportu modeli na GPU NVIDIA. | BSD-3-Clause |
| [XLA](https://github.com/openxla/xla) | Kompilator dla uczenia maszynowego, który optymalizuje modele z PyTorch, TensorFlow i JAX do uruchamiania na GPU, CPU i akceleratorach ML. | Apache-2.0 |

## Mowa i audio

Silniki do rozpoznawania mowy (ASR), syntezy mowy (TTS) i innych modeli audio.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [Argmax Open-Source SDK](https://github.com/argmaxinc/argmax-oss-swift) | SDK w Swifcie z frameworkami do inference na urządzeniu: WhisperKit do zamiany mowy na tekst, SpeakerKit do diaryzacji mówców i TTSKit do syntezy mowy. | MIT |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | Framework do inference audio w C++ oparty na ggml, który lokalnie uruchamia modele TTS, ASR, generowania muzyki, klonowania głosu i inne modele audio przez CLI, API serwera i WebUI. | Apache-2.0 |
| [bark.cpp](https://github.com/PABannier/bark.cpp) | Implementacja inference modelu syntezy mowy Bark od Suno w czystym C/C++, z obsługą AVX i backendami CPU oraz GPU, oparta na ggml. | MIT |
| [Coqui STT](https://github.com/coqui-ai/STT) | Zestaw narzędzi do zamiany mowy na tekst, służący do trenowania i wdrażania modeli na wielu platformach, z pretrenowanymi modelami; nie jest już aktywnie utrzymywany. | MPL-2.0 |
| [Coqui TTS](https://github.com/coqui-ai/TTS) | Biblioteka do syntezy mowy z pretrenowanymi modelami w ponad 1100 językach i streamingiem XTTS, a także z narzędziami do trenowania i fine-tuningu. | MPL-2.0 |
| [DeepSpeech](https://github.com/mozilla/DeepSpeech) | Silnik open source do zamiany mowy na tekst oparty na publikacji Deep Speech od Baidu i na TensorFlow; projekt został zakończony. | MPL-2.0 |
| [DragonianVoice](https://github.com/PriesiaMioShirakana/DragonianVoice) | Framework inference w C i C++ oparty na ONNX, dla modeli TTS oraz konwersji i syntezy głosu śpiewającego, takich jak VITS, RVC i DiffSinger. | AGPL-3.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Reimplementacja rozpoznawania mowy Whisper od OpenAI na silniku CTranslate2, z 8-bitową kwantyzacją na CPU i GPU. | MIT |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) | SDK w Swifcie do lokalnej AI dla audio na urządzeniach Apple, które uruchamia modele Core ML do transkrypcji, syntezy mowy, wykrywania aktywności głosowej i diaryzacji mówców na Neural Engine. | Apache-2.0 |
| [FunASR](https://github.com/modelscope/FunASR) | Zestaw narzędzi do rozpoznawania mowy przeznaczony do wdrożeń offline, strumieniowych i edge, z VAD, interpunkcją, pipeline'ami do analizy mówców i servingiem zgodnym z OpenAI. | MIT |
| [GENIE](https://github.com/High-Logic/Genie-TTS) | Silnik inference dla syntezy mowy GPT-SoVITS (V2 i V2ProPlus) z konwersją modeli do ONNX i serwerem API, działający na CPU. | MIT |
| [IndexTTS-vLLM](https://github.com/Ksuriuri/index-tts-vllm) | Reimplementuje inference modelu GPT z IndexTTS z użyciem vLLM dla szybszej syntezy mowy, z obsługą web UI i API dla IndexTTS2. | Apache-2.0 |
| [Izwi](https://github.com/izwi-ai/izwi) | Uruchamia lokalnie modele rozpoznawania mowy, syntezy mowy, czatu głosowego i czatu, z aplikacją desktopową, web UI, CLI i serwerem zgodnym z OpenAI. | Apache-2.0 |
| [Julius](https://github.com/julius-speech/julius) | Dekoder do rozpoznawania mowy ciągłej z dużym słownikiem, korzystający ze słownych modeli językowych N-gram i modeli akustycznych HMM, na platformy Linux, Windows, Mac i Android. | BSD-3-Clause |
| [MaryTTS](https://github.com/marytts/marytts) | Wielojęzyczna platforma syntezy mowy w architekturze klient-serwer, napisana w czystej Javie. | LGPL-3.0 |
| [MLX-Audio](https://github.com/Neywa-Labs/mlx-audio) | Biblioteka do uruchamiania modeli syntezy mowy, zamiany mowy na tekst, zamiany mowy na mowę, generowania muzyki i generowania audio z wideo na Apple Silicon z użyciem MLX. | MIT |
| [MLXAudio](https://github.com/Neywa-Labs/mlx-audio-swift) | Modułowe SDK w Swifcie dla modeli audio na Apple Silicon z użyciem MLX, w tym modeli syntezy mowy, zamiany mowy na tekst i kodeków audio. | MIT |
| [Moonshine Voice](https://github.com/moonshine-ai/moonshine) | Toolkit do zamiany mowy na tekst i syntezy mowy na urządzeniu z bibliotekami dla Pythona, JavaScript/WASM, iOS, Androida, desktopu i Raspberry Pi; część nieanglojęzycznych modeli jest niekomercyjna. | MIT |
| [OuteTTS](https://github.com/edwko/OuteTTS) | Interfejs w Pythonie do uruchamiania modeli syntezy mowy OuteTTS z kilkoma backendami inference. | Apache-2.0 |
| [parakeet.cpp](https://github.com/Frikallo/parakeet.cpp) | Silnik rozpoznawania mowy w C++ dla modeli NVIDIA Parakeet, zbudowany na bibliotece tensorowej axiom z akceleracją GPU przez Metal. | MIT |
| [Phonon](https://github.com/fermionresearch/phonon) | Silnik rozpoznawania mowy, który uruchamia modele Phonon na Apple silicon przez MLX, na CPU i na GPU NVIDIA, z CLI, trybem mikrofonu na żywo i serwerem zgodnym z OpenAI. | Apache-2.0 |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | Szybki, lokalny neuronowy silnik syntezy mowy z wbudowanym espeak-ng do fonemizacji, instalowany jako pakiet Pythona piper-tts. | GPL-3.0 |
| [Piper (rhasspy)](https://github.com/rhasspy/piper) | Oryginalny szybki, lokalny neuronowy system syntezy mowy. Następca: [Piper](https://github.com/OHF-Voice/piper1-gpl). | MIT |
| [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) | Mały, niezależny od mówcy silnik rozpoznawania mowy ciągłej z Carnegie Mellon University, budowany przez CMake na systemy Linux i Windows. | BSD-2-Clause |
| [pocketsphinx-go](https://github.com/xlab/pocketsphinx-go) | Bindingi Go do silnika rozpoznawania mowy CMU PocketSphinx. | MIT |
| [Rapid ASR](https://github.com/RapidAI/RapidASR) | Wieloplatformowe rozpoznawanie mowy Paraformer przekonwertowane dla ONNX Runtime. Następca: [FunASR](https://github.com/modelscope/FunASR). | MIT |
| [sherpa](https://github.com/k2-fsa/sherpa) | Framework inference do zamiany mowy na tekst oparty na PyTorch, dla modeli transducer i CTC, z API w C++ i Pythonie. | Apache-2.0 |
| [sherpa-ncnn](https://github.com/k2-fsa/sherpa-ncnn) | Rozpoznawanie mowy i wykrywanie aktywności głosowej w czasie rzeczywistym z next-gen Kaldi na ncnn, offline, na wszystkich platformach obsługiwanych przez ncnn. | Apache-2.0 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Zestaw narzędzi do rozpoznawania i syntezy mowy, diaryzacji mówców, VAD, poprawy jakości i separacji źródeł, działający na systemach Android, iOS, Windows, macOS, Linux i HarmonyOS. | Apache-2.0 |
| [Speaches](https://github.com/speaches-ai/speaches) | Serwer zgodny z API OpenAI do strumieniowej transkrypcji, tłumaczenia i generowania mowy, używający faster-whisper do zamiany mowy na tekst. | MIT |
| [Speech Swift](https://github.com/soniqo/speech-swift) | Pakiet Swift do rozpoznawania, syntezy i rozumienia mowy na urządzeniu z Apple Silicon przy użyciu MLX Swift i CoreML; część dołączonych wag modeli jest niekomercyjna. | Apache-2.0 |
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | Komenda i biblioteka w C++ oparte na ggml do syntezy mowy, rozpoznawania mowy, wykrywania aktywności głosowej i diaryzacji mówców na CPU, Metal i Vulkan. | MIT |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) | Biblioteka do zamiany mowy na tekst w C/C++, która uruchamia 16 rodzin modeli z plików GGUF przez runtime ggml, z backendami Metal, Vulkan, CUDA i CPU. | MIT |
| [Useful Transformers](https://github.com/moonshine-ai/useful-transformers) | Biblioteka do uruchamiania modeli Transformer na tanich procesorach edge, z pierwszą implementacją transkrypcji OpenAI Whisper na NPU Rockchip RK3588. | GPL-3.0 |
| [Vosk](https://github.com/alphacep/vosk-api) | Zestaw narzędzi do rozpoznawania mowy offline z małymi modelami dla ponad 20 języków, strumieniowym API i bindingami dla Pythona, Javy, Node.js, C#, Rust, Go i innych. | Apache-2.0 |
| [Voxtral Mini 4B Realtime (Rust)](https://github.com/TrevorS/voxtral-mini-realtime-rs) | Implementacja Voxtral Mini 4B Realtime od Mistral w czystym Rust do strumieniowego rozpoznawania mowy i syntezy mowy, działająca natywnie i w przeglądarce. | Apache-2.0 |
| [WeNet](https://github.com/wenet-e2e/wenet) | Zestaw narzędzi do rozpoznawania mowy end-to-end z pakietem Pythona i runtime'em do wdrożeń produkcyjnych. | Apache-2.0 |
| [Whisper (Const-me)](https://github.com/Const-me/Whisper) | Port whisper.cpp na system Windows z rozpoznawaniem mowy Whisper przyspieszanym na GPU przez Direct3D; nieutrzymywany od 2023 roku. | MPL-2.0 |
| [Whisper ASR Webservice](https://github.com/ahmetoner/whisper-asr-webservice) | Samodzielnie hostowane REST API w Dockerze do rozpoznawania mowy, tłumaczenia i identyfikacji języka z silnikami Whisper, Faster Whisper i WhisperX na CPU lub GPU NVIDIA. | MIT |
| [Whisper JAX](https://github.com/sanchit-gandhi/whisper-jax) | Implementacja OpenAI Whisper w JAX na CPU, GPU i TPU, którą można uruchomić samodzielnie lub jako endpoint inference. | Apache-2.0 |
| [Whisper Turbo](https://github.com/FL33TW00D/whisper-turbo) | Wieloplatformowa implementacja Whisper działająca po stronie klienta w przeglądarce lub w aplikacjach Electron na WebGPU, zbudowana na bibliotece Ratchet w Rust. | Apache-2.0 |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Implementacja inference modelu rozpoznawania mowy Whisper od OpenAI w C/C++ bez zależności, zoptymalizowana pod kątem Apple silicon, x86 i GPU. | MIT |
| [WhisperLive](https://github.com/collabora/WhisperLive) | Serwer i klient do transkrypcji w czasie rzeczywistym oparte na OpenAI Whisper, dla dźwięku z mikrofonu na żywo i nagranych plików. | MIT |
| [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | Lokalna zamiana mowy na tekst w czasie rzeczywistym ze strumieniowym ASR, diaryzacją mówców i tłumaczeniem, udostępniająca API zgodne z OpenAI i Deepgram. | Apache-2.0 |
| [WhisperS2T](https://github.com/shashikg/WhisperS2T) | Pipeline zamiany mowy na tekst dla modeli Whisper z wieloma backendami inference, w tym CTranslate2 i TensorRT-LLM, oraz eksportem transkrypcji do txt, json, tsv, srt i vtt. | MIT |
| [WhisperX](https://github.com/m-bain/whisperX) | Pipeline rozpoznawania mowy oparty na faster-whisper z inference w batchach, znacznikami czasu na poziomie słów z wyrównania wav2vec2 i diaryzacją mówców. | BSD-2-Clause |
| [Willow Inference Server](https://github.com/toverainc/willow-inference-server) | Samodzielnie hostowany serwer inference do rozpoznawania mowy Whisper, syntezy mowy i modeli LLM na GPU z CUDA lub CPU, dostępny przez REST, WebRTC i WebSockets. | Apache-2.0 |
| [xn-ptts](https://github.com/gradium-ai/xn-ptts) | Runtime syntezy mowy w Rust dla modelu Phonon, który działa na telefonach, laptopach, w przeglądarkach i w lokalnych usługach bez PyTorch. | Apache-2.0 |

## Generowanie obrazów i wideo

Silniki do modeli dyfuzyjnych i innych modeli generujących obrazy i wideo.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [ADI](https://github.com/Windsander/ADI-Stable-Diffusion) | Biblioteka i CLI w C++17, które uruchamiają modele ONNX Stable Diffusion, SD3.5, FLUX i SVD przez ONNXRuntime, bez Pythona w czasie inference. | GPL-3.0 |
| [Cache-DiT](https://github.com/vipshop/cache-dit) | Silnik inference natywny dla PyTorch, przeznaczony do transformerów dyfuzyjnych, z cache'owaniem, równoległością, kwantyzacją i offloadem na CPU. | Apache-2.0 |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Silnik i GUI oparte na grafie węzłów do lokalnego uruchamiania modeli dyfuzyjnych do generowania obrazów, wideo, 3D i audio, ze streamingiem wag dla GPU z małą ilością VRAM. | GPL-3.0 |
| [Diffusers](https://github.com/huggingface/diffusers) | Biblioteka pretrenowanych pipeline'ów dyfuzyjnych do generowania obrazów, audio i struktur molekularnych 3D, z wymiennymi schedulerami szumu i inference w kilku linijkach kodu. | Apache-2.0 |
| [DistriFusion](https://github.com/mit-han-lab/distrifuser) | Kod badawczy metody niewymagającej treningu, która równolegle uruchamia inference modeli dyfuzyjnych na wielu GPU dla obrazów w wysokiej rozdzielczości. | MIT |
| [FastVideo](https://github.com/hao-ai-lab/FastVideo) | Ujednolicony framework do post-trainingu i inference w czasie rzeczywistym dla generowania wideo, z obsługą pełnego finetuningu i LoRA, destylacji oraz sparse attention. | Apache-2.0 |
| [h3-metal](https://github.com/antirez/h3.c) | Natywna implementacja inference w Metal dla modelu MiniMax-H3 na Apple Silicon, z obsługą generowania wideo/audio z promptu i warunkowania pierwszą/ostatnią klatką. | MIT |
| [InvokeAI](https://github.com/invoke-ai/InvokeAI) | Silnik kreatywny i web UI do lokalnego generowania obrazów modelami dyfuzyjnymi, z workflowami i pipeline'ami opartymi na węzłach. | Apache-2.0 |
| [LightX2V](https://github.com/ModelTC/LightX2V) | Framework inference dla modeli obrazu, wideo i multimodalnych, obejmujący generowanie, edycję, restaurację i super-resolution. | Apache-2.0 |
| [Maple Diffusion](https://github.com/madebyollin/maple-diffusion) | Implementacja w Swifcie, która uruchamia Stable Diffusion lokalnie na macOS i iOS przez MPSGraph zamiast Pythona. | MIT |
| [MFLUX](https://github.com/mflux-community/mflux) | Porty generatywnych modeli obrazu z Hugging Face Diffusers i Transformers do MLX, przepisane linijka po linijce i działające lokalnie na Macach. | MIT |
| [MLX-Video](https://github.com/Blaizzy/mlx-video) | Pakiet Pythona do inference i finetuningu modeli generowania obrazów, wideo i audio na Macach z użyciem MLX. | MIT |
| [Mochi Diffusion](https://github.com/MochiDiffusion/MochiDiffusion) | Natywna aplikacja na macOS, która generuje obrazy lokalnie i offline przy użyciu implementacji Stable Diffusion w Core ML od Apple. | GPL-3.0 |
| [Native Diffusion](https://github.com/mortenjust/native-diffusion) | Pakiet Swift, który uruchamia Stable Diffusion lokalnie na macOS i iOS przez MPSGraph, dodając generowanie obrazu z obrazu do pipeline'u Maple Diffusion. | MIT |
| [Nunchaku](https://github.com/nunchux-ai/nunchaku) | Silnik inference dla modeli dyfuzyjnych skwantyzowanych do 4 bitów w oparciu o SVDQuant, z API w Pythonie i węzłami ComfyUI z obsługą LoRA. | Apache-2.0 |
| [OneDiff](https://github.com/siliconflow/onediff) | Biblioteka do przyspieszania modeli dyfuzyjnych z narzędziami do kompilacji PyTorch i zoptymalizowanymi kernelami GPU, integrująca się z Hugging Face diffusers i ComfyUI. | Apache-2.0 |
| [SD.Next](https://github.com/vladmandic/sdnext) | Interfejs webowy, który uruchamia modele dyfuzyjne do generowania i edycji obrazów i wideo na konfiguracjach z NVIDIA, AMD, Intel, Apple Silicon lub CPU. | Apache-2.0 |
| [Stable Diffusion web UI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) | Interfejs webowy w Gradio do lokalnego uruchamiania Stable Diffusion, z obsługą txt2img, img2img, inpaintingu, outpaintingu i rozszerzeń. | AGPL-3.0 |
| [Stable Diffusion-NCNN](https://github.com/EdVince/Stable-Diffusion-NCNN) | Implementacja Stable Diffusion w C++ na frameworku ncnn, która obsługuje generowanie obrazu z tekstu i z obrazu. | BSD-3-Clause |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | Implementacja inference w czystym C/C++ dla modeli dyfuzyjnych, takich jak Stable Diffusion, Flux i Wan. | MIT |
| [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion) | Framework badawczy, który przyspiesza dyfuzyjne generowanie wideo dzięki sparse-linear attention i destylacji kroków, z checkpointami dla modeli Wan. | Apache-2.0 |
| [Web Stable Diffusion](https://github.com/mlc-ai/web-stable-diffusion) | Prototyp badawczy, który uruchamia Stable Diffusion w całości w przeglądarce, bez wsparcia serwera. | Apache-2.0 |
| [WorldFoundry](https://github.com/OpenEnvision/WorldFoundry) | Framework do inference i ewaluacji, który uruchamia wiele modeli świata, w tym modele generowania wideo, przez jedno CLI, API w Pythonie i przestrzeń roboczą w przeglądarce. | Apache-2.0 |
| [xDiT](https://github.com/xdit-project/xDiT) | Silnik inference dla transformerów dyfuzyjnych do obrazu, wideo i treści audiowizualnych na jednym lub wielu urządzeniach, z CLI, które konfiguruje wykonanie równoległe. | Apache-2.0 |

## Embeddingi i reranking

Serwery i biblioteki zoptymalizowane dla modeli embeddingów, rerankingu i klasyfikacji.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [CLIP-as-service](https://github.com/jina-ai/clip-as-service) | Serwer i klient embeddingów dla obrazów i zdań z użyciem modeli CLIP, w postaci osobnych pakietów Pythona clip-server i clip-client. | Apache-2.0 |
| [EmbedAnything](https://github.com/StarlightSearch/EmbedAnything) | Pipeline embeddingów w Rust dla tekstu, obrazów, audio i PDF-ów, który uruchamia modele przez backendy Candle lub ONNX bez PyTorch, z obsługą GPU. | Apache-2.0 |
| [FastEmbed](https://github.com/qdrant/fastembed) | Biblioteka Pythona do generowania embeddingów tekstu z ONNX Runtime, działająca bez GPU, z opcjonalnym pakietem dla GPU. | Apache-2.0 |
| [FastEmbed-rs](https://github.com/anush008/fastembed-rs) | Biblioteka w Rust do lokalnego generowania embeddingów wektorowych i do rerankingu z użyciem ONNX Runtime. | Apache-2.0 |
| [Infinity](https://github.com/michaelfeil/infinity) | Serwer embeddingów, rerankingu, klasyfikacji i typowanych modeli decyzyjnych przez REST API; serwer v3 jest napisany w Rust na LibTorch, istnieje też serwer v2 w Pythonie. | MIT |
| [Sentence Transformers](https://github.com/huggingface/sentence-transformers) | Framework do obliczania embeddingów i wyników rerankingu, oferujący ponad 15 000 pretrenowanych modeli, a także do trenowania modeli embeddingów i rerankerów. | Apache-2.0 |
| [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) | Serwer od Hugging Face nastawiony na wysoki throughput, dla modeli embeddingów tekstu, rerankingu i klasyfikacji sekwencji. | Apache-2.0 |

## Modele decyzyjne

Silniki dla typowanych modeli decyzyjnych, które zamiast generować tekst zwracają skalibrowane prawdopodobieństwa dla ustalonego zbioru odpowiedzi.

| Silnik | Opis | Licencja |
| --- | --- | --- |
| [@receptron/laya](https://github.com/receptron/laya) | Runner w Node.js i TypeScript dla modelu decyzyjnego Laya na ONNX Runtime, który zwraca skalibrowane prawdopodobieństwa dla typowanych pytań w jednym forward passie. | MIT |
| [AnyJev](https://github.com/nokia-applied-research/AnyJev) | Zamienia LLM w model decyzyjny, który w jednym forward passie zwraca typowaną odpowiedź z prawdopodobieństwami opcji, działając na transformers lub vLLM. | Apache-2.0 |
| [basal](https://github.com/rkinas/basal) | Serwer typowanych modeli decyzyjnych basal, odpowiadających skalibrowanymi prawdopodobieństwami na pytania wyboru, tak/nie i o ocenę do wejścia po polsku lub angielsku, na GPU NVIDIA i Apple silicon. | Apache-2.0 |
| [Flide](https://github.com/OmniJev/Flide) | Serwer inference dla modeli decyzyjnych w stylu Jev, wykorzystujący forkowanie stanu, działający na GPU NVIDIA i AMD Instinct oraz Macach z Apple silicon. | Apache-2.0 |
| [jevos](https://github.com/feder-cr/jev) | Serwer modeli decyzyjnych na CPU, który odpowiada na pytania tak/nie, wielokrotnego wyboru i o ocenę dotyczące tekstu, z prawdopodobieństwem dla każdej odpowiedzi, przez API zgodne z Jev. | MIT |
| [Laya-CoreML](https://github.com/mizorewww/laya-coreml) | Uruchamia wagi Laya do typowanych decyzji jako programy Core ML na CPU, GPU lub Neural Engine i zwraca skalibrowane prawdopodobieństwa dla pytań z ograniczonymi odpowiedziami bez generowania tokenów. | Apache-2.0 |
| [Laya-MLX](https://github.com/mizorewww/laya-mlx) | Runtime MLX dla typowanych modeli decyzyjnych Laya na Apple Silicon, który zwraca skalibrowane prawdopodobieństwa dla pytań z ograniczonymi odpowiedziami bez generowania tokenów. | Apache-2.0 |
| [Ollaya](https://github.com/ollaya-dev/ollaya) | Lokalny daemon i CLI, które pobierają i serwują otwarte modele decyzyjne przez samodzielnie hostowane API zgodne z Jev, zwracając skalibrowane prawdopodobieństwa dla typowanych pytań. | Apache-2.0 |
| [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision) | Silnik inference i serwer HTTP dla otwartych modeli decyzyjnych, które zwracają prawdopodobieństwo dla każdej opcji typowanych pytań wyboru, tak/nie i o ocenę. | Apache-2.0 |
| [vegaml](https://github.com/NandhaKishorM/vegaml) | Silnik decyzyjny w Pythonie zwracający skalibrowane prawdopodobieństwa, konformalne zbiory odpowiedzi i flagi wstrzymania się dla ustalonych odpowiedzi, z zamrożonym modelem językowym jako readerem. | Apache-2.0 |

## Projekty spoza katalogu

Projekty często nazywane silnikami inference, które nie spełniają [kryteriów włączenia](#kryteria-włączenia).

| Projekt | Powód |
| --- | --- |
| [Burn](https://github.com/tracel-ai/burn) | Ogólny framework do deep learningu, służący do treningu i inference, a nie dedykowany silnik inference. |
| [Cactus engine](https://github.com/cactus-compute/engine) | Udostępniony na własnej licencji Cactus Compute, która nie jest zatwierdzona przez OSI; na liście jest runtime Cactus. |
| [Cake](https://github.com/evilsocket/cake) | Udostępniony na licencji FAIR, która ogranicza użycie do osób indywidualnych i badaczy. |
| [DeepSparse](https://github.com/neuralmagic/deepsparse) | Udostępniony na licencji Neural Magic DeepSparse Community License, która nie jest zatwierdzona przez OSI. |
| [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | Biblioteka optymalizacyjna skupiona na treningu; jej silnik inference jest na liście jako DeepSpeed-MII. |
| [FastFlowLM](https://github.com/ROCm/FastFlowLM) | Jego jedyna licencja obejmuje pliki binarne kerneli NPU i biblioteki silnika, które, jak sama zaznacza, nie są open source. |
| [Fish Speech](https://github.com/fishaudio/fish-speech) | Udostępniony na licencji Fish Audio Community License, która nie jest zatwierdzona przez OSI. |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Biblioteka kerneli, na której opierają się silniki do servingu LLM, a nie silnik sam w sobie. |
| [ggml](https://github.com/ggml-org/ggml) | Biblioteka tensorowa leżąca u podstaw llama.cpp i whisper.cpp, a nie silnik sam w sobie. |
| [IndexTTS](https://github.com/index-tts/index-tts) | Udostępniony na podstawie umowy bilibili Model Use License Agreement, która nie jest zatwierdzona przez OSI; na liście jest reimplementacja index-tts-vllm. |
| [Kaldi](https://github.com/kaldi-asr/kaldi) | Zestaw narzędzi do rozpoznawania mowy przeznaczony do badań i treningu; na liście jest Vosk, który opiera rozpoznawanie offline na Kaldi. |
| [Krasis](https://github.com/brontoguana/krasis) | Udostępniony na licencji Server Side Public License, która nie jest zatwierdzona przez OSI. |
| [LiteLLM](https://github.com/BerriAI/litellm) | Gateway, który przekazuje żądania do API modeli; nie uruchamia modeli. |
| LM Studio | Aplikacja desktopowa o zamkniętym kodzie źródłowym. |
| [MLX](https://github.com/ml-explore/mlx) | Ogólny framework do operacji na tablicach dla Apple silicon; zamiast niego na liście są zbudowane na nim silniki, takie jak MLX LM. |
| [Modular MAX](https://github.com/modular/modular) | Części MAX są udostępniane na licencji MAX License, która nie jest zatwierdzona przez OSI. |
| [NanoFlow](https://github.com/efeslab/Nanoflow) | Repozytorium nie publikuje żadnej licencji. |
| [NVIDIA TensorRT](https://github.com/NVIDIA/TensorRT) | Tylko pluginy, parser ONNX i przykłady są open source; główna biblioteka inference jest własnościowa. |
| [Open WebUI](https://github.com/open-webui/open-webui) | Samodzielnie hostowana platforma czatu, która łączy się z silnikami takimi jak Ollama, zamiast sama uruchamiać modele LLM. |
| [picoLLM](https://github.com/Picovoice/picollm) | SDK są na licencji Apache-2.0, ale uruchamianie modeli wymaga klucza Picovoice AccessKey. |
| [PyTorch](https://github.com/pytorch/pytorch) | Ogólny framework tensorowy; zamiast niego na liście są jego stacki wdrożeniowe, takie jak ExecuTorch. |
| [RunAnywhere SDKs](https://github.com/RunanywhereAI/runanywhere-sdks) | Udostępnione na własnej licencji RunAnywhere License, która nie jest zatwierdzona przez OSI. |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata) | Udostępniony na własnej licencji RustingStrata License, która zastrzega prawa, jakie przyznają licencje zatwierdzone przez OSI. |
| [Seldon Core 2](https://github.com/SeldonIO/seldon-core) | Od wersji 2 udostępniany na licencji Business Source License 1.1, która nie jest zatwierdzona przez OSI. |
| [StartLux Prism](https://github.com/StartLuxLabs/StartLux-Prism) | Repozytorium nie publikuje żadnej licencji; na liście jest StartLux-Decision. |
| [TheWhisper](https://github.com/TheStageAI/TheWhisper) | Jego silniki zoptymalizowane pod NVIDIA wymagają licencji komercyjnej poza bezpłatnym planem dla małych organizacji. |
| [Triton](https://github.com/triton-lang/triton) | Język i kompilator do pisania kerneli GPU, a nie silnik inference modeli; na liście jest Triton Inference Server. |
| [Unsloth](https://github.com/unslothai/unsloth) | Biblioteka i studio do fine-tuningu, które uruchamiają modele przez llama.cpp; llama.cpp jest na liście. |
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
