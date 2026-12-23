# Silniki inference open source

Wybrany ręcznie katalog silników open source do inference na jednym
urządzeniu: lokalnie na CPU i GPU, na Apple silicon, na telefonach
i urządzeniach embedded, w przeglądarce, a także silników modeli decyzyjnych.
Zakres odpowiada potrzebom projektu [unpolar](https://bajor.github.io/unpolar/),
który uruchamia model na iPhonie, iPadzie i Macu. Od 2026-12-04 katalog nie
obejmuje serwerów GPU, rozproszonego servingu, kompilatorów ani silników
mowy, obrazu i embeddingów.

**Przeglądaj i przeszukuj go na <https://bajor.github.io/open-source-inference-engines/>**,
z gwiazdkami, ostatnimi commitami i statusami z GitHuba, odświeżanymi co tydzień.

Każdy wpis spełnia [kryteria włączenia](#kryteria-włączenia). Dane są
w [`data/`](data/), po jednym pliku TOML na kategorię, a poniższa lista jest
z nich generowana.

<!-- catalog:start -->
## Spis treści

- [Lokalne inference na CPU i GPU](#lokalne-inference-na-cpu-i-gpu)
- [Apple silicon](#apple-silicon)
- [Urządzenia mobilne i embedded](#urządzenia-mobilne-i-embedded)
- [Przeglądarki](#przeglądarki)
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
| [SIE](https://github.com/superlinked/sie) | Silnik inference w Pythonie, który przez API zgodne z OpenAI serwuje modele decyzyjne, embeddingi, rerankery, OCR i LLM, ładując je na żądanie, na GPU NVIDIA, CPU i Apple silicon. | Apache-2.0 |
| [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision) | Silnik inference i serwer HTTP dla otwartych modeli decyzyjnych, które zwracają prawdopodobieństwo dla każdej opcji typowanych pytań wyboru, tak/nie i o ocenę. | Apache-2.0 |
| [vegaml](https://github.com/NandhaKishorM/vegaml) | Silnik decyzyjny w Pythonie zwracający skalibrowane prawdopodobieństwa, konformalne zbiory odpowiedzi i flagi wstrzymania się dla ustalonych odpowiedzi, z zamrożonym modelem językowym jako readerem. | Apache-2.0 |

## Projekty spoza katalogu

Projekty często nazywane silnikami inference, które nie spełniają [kryteriów włączenia](#kryteria-włączenia).

| Projekt | Powód |
| --- | --- |
| [Burn](https://github.com/tracel-ai/burn) | Ogólny framework do deep learningu, służący do treningu i inference, a nie dedykowany silnik inference. |
| [Cactus engine](https://github.com/cactus-compute/engine) | Udostępniony na własnej licencji Cactus Compute, która nie jest zatwierdzona przez OSI; na liście jest runtime Cactus. |
| [FastFlowLM](https://github.com/ROCm/FastFlowLM) | Jego jedyna licencja obejmuje pliki binarne kerneli NPU i biblioteki silnika, które, jak sama zaznacza, nie są open source. |
| [ggml](https://github.com/ggml-org/ggml) | Biblioteka tensorowa leżąca u podstaw llama.cpp i whisper.cpp, a nie silnik sam w sobie. |
| [MLX](https://github.com/ml-explore/mlx) | Ogólny framework do operacji na tablicach dla Apple silicon; zamiast niego na liście są zbudowane na nim silniki, takie jak MLX LM. |
| [picoLLM](https://github.com/Picovoice/picollm) | SDK są na licencji Apache-2.0, ale uruchamianie modeli wymaga klucza Picovoice AccessKey. |
| [PyTorch](https://github.com/pytorch/pytorch) | Ogólny framework tensorowy; zamiast niego na liście są jego stacki wdrożeniowe, takie jak ExecuTorch. |
| [RunAnywhere SDKs](https://github.com/RunanywhereAI/runanywhere-sdks) | Udostępnione na własnej licencji RunAnywhere License, która nie jest zatwierdzona przez OSI. |
| [StartLux Prism](https://github.com/StartLuxLabs/StartLux-Prism) | Repozytorium nie publikuje żadnej licencji; na liście jest StartLux-Decision. |
| [Unsloth](https://github.com/unslothai/unsloth) | Biblioteka i studio do fine-tuningu, które uruchamiają modele przez llama.cpp; llama.cpp jest na liście. |
<!-- catalog:end -->

## Kryteria włączenia

Wpis musi spełniać wszystkie te warunki:

1. **Uruchamia inference na jednym urządzeniu.** Jego głównym zadaniem jest
   uruchamianie wytrenowanych modeli machine learning lokalnie: na CPU lub GPU
   jednej maszyny, na Apple silicon, na telefonie, komputerze jednopłytkowym
   lub mikrokontrolerze albo w przeglądarce; albo jest silnikiem modeli
   decyzyjnych.
2. **Jest open source.** Kod jest publiczny na
   [licencji zatwierdzonej przez OSI](https://opensource.org/licenses)
   (akceptowane identyfikatory: `OSI_LICENSES` w `scripts/catalog.py`,
   rozszerzane w razie potrzeby), sprawdzonej w pliku LICENSE projektu. Gdy
   projekt jest dostępny także na innych warunkach, np. na licencji
   komercyjnej, wpis podaje tylko licencje zatwierdzone przez OSI.
3. **Da się go użyć jako narzędzia.** To oprogramowanie, które można
   zainstalować i wskazać mu modele przez CLI, API albo bibliotekę. Poza
   zakresem: kursy i listy, czatowe front-endy i gotowe aplikacje, które
   opakowują inny silnik, serwery modeli i rozproszony serving, agenci AI,
   API gateway'e, kompilatory, konwertery modeli, narzędzia do kwantyzacji,
   biblioteki kerneli i tensorów oraz ogólne frameworki tensorowe.
4. **Jest rozpoznawalny.** Repozytorium ma co najmniej 300 gwiazdek na GitHubie
   (`MIN_STARS` w `scripts/policy.py`). Wpis poniżej tego progu podaje powód
   w `notable_because`.

Zarchiwizowane i nieaktywne projekty zostają na liście, dopóki spełniają
kryteria. Projekt, którego repozytorium jest chwilowo niedostępne, zostaje na
liście z podanym powodem. Rozpoznawalne projekty, które nie spełniają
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
