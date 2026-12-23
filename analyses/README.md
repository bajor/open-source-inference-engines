# Analizy optymalizacji inference

Kolejka analiz historii commitów silników z katalogu pod kątem optymalizacji
inference. Skill `inference-engine-analysis` bierze pierwszą niezaznaczoną
pozycję, zapisuje raport `<owner>--<repo>.md` z rysunkami w katalogu
`<owner>--<repo>/` i zaznacza pozycję. Kolejność można zmieniać ręcznie; nowe
silniki z katalogu dopisują się na końcu swojej kategorii.

## Najpierw: silniki najbliżej ścieżki unpolar

Od 2026-12-06 kolejka służy programowi optymalizacji inferencji unpolar
([sekcja 34 architektury](https://entire.com/et/unpolar/unpolar-architecture/files/docs/34-inference-optimization.md),
karty O01–O15), dlatego te silniki idą przed resztą: llama.cpp, który unpolar
uruchamia (`b12110`), i ik_llama.cpp z szybszymi ścieżkami CPU na ARM; MNN, mllm,
ExecuTorch, Cactus, LiteRT-LM, uzu, MLC LLM i PowerServe, które liczą na
telefonach; InferLLM, quant.cpp i TinyChatEngine, małe silniki w C i C++, jako
wzór dla własnego silnika z bramki G1; MLX Swift LM i ANEMLL po stronie Apple.
SIE, serwer modeli decyzyjnych, embeddingów i LLM, dopisany 2026-12-23
z wysokim priorytetem. Pozostałe silniki zostają w swoich kategoriach w dawnej
kolejności.

- [x] [llama.cpp](ggml-org--llama.cpp.md) — `ggml-org/llama.cpp` — 2026-12-09, HEAD `a4e4ef8`
- [x] [ik_llama.cpp](ikawrakow--ik_llama.cpp.md) — `ikawrakow/ik_llama.cpp` — 2026-12-09, HEAD `6b7f597`
- [x] [MNN](alibaba--mnn.md) — `alibaba/MNN` — 2026-12-09, HEAD `4f88699`
- [x] [mllm](ubiquitouslearning--mllm.md) — `UbiquitousLearning/mllm` — 2026-12-10, HEAD `beb579b`
- [x] [ExecuTorch](pytorch--executorch.md) — `pytorch/executorch` — 2026-12-10, HEAD `8710ed3`
- [x] [Cactus](cactus-compute--cactus.md) — `cactus-compute/cactus` — 2026-12-10, HEAD `f16bf49`
- [x] [LiteRT-LM](google-ai-edge--litert-lm.md) — `google-ai-edge/LiteRT-LM` — 2026-12-10, HEAD `30b731c`
- [x] [uzu](trymirai--uzu.md) — `trymirai/uzu` — 2026-12-11, HEAD `ae8c876`
- [x] [MLC LLM](mlc-ai--mlc-llm.md) — `mlc-ai/mlc-llm` — 2026-12-11, HEAD `ca62748`
- [ ] PowerServe — `powerserve-project/PowerServe`
- [ ] InferLLM — `MegEngine/InferLLM`
- [ ] quant.cpp — `quantumaikr/quant.cpp`
- [ ] TinyChatEngine — `mit-han-lab/TinyChatEngine`
- [ ] MLX Swift LM — `ml-explore/mlx-swift-lm`
- [ ] ANEMLL — `Anemll/Anemll`
- [ ] SIE — `superlinked/sie`

## Lokalne inference na CPU i GPU

- [x] [Betelgeuse](betelgeuse-ai--betelgeuse.md) — `Betelgeuse-AI/Betelgeuse` — 2026-12-04, HEAD `163208c`
- [x] [Candle-vLLM](ericlbuehler--candle-vllm.md) — `EricLBuehler/candle-vllm` — 2026-12-04, HEAD `b1055ec`
- [x] [ChatLLM.cpp](foldl--chatllm.cpp.md) — `foldl/chatllm.cpp` — 2026-12-04, HEAD `1898550`
- [x] [crabml](crabml--crabml.md) — `crabml/crabml` — 2026-12-05, HEAD `db55e53`
- [x] [Crane](lucasjinreal--crane.md) — `lucasjinreal/Crane` — 2026-12-05, HEAD `5583518`
- [x] [CTranslate2](opennmt--ctranslate2.md) — `OpenNMT/CTranslate2` — 2026-12-05, HEAD `270f605`
- [x] [dotLLM](kkokosa--dotllm.md) — `kkokosa/dotLLM` — 2026-12-05, HEAD `90ef5ad`
- [x] [eLLM](lucienhuangfu--ellm.md) — `lucienhuangfu/eLLM` — 2026-12-05, HEAD `5df8de2`
- [x] [ExLlamaV2](turboderp-org--exllamav2.md) — `turboderp-org/exllamav2` — 2026-12-05, HEAD `7dc12af`
- [x] [ExLlamaV3](turboderp-org--exllamav3.md) — `turboderp-org/exllamav3` — 2026-12-06, HEAD `1a57275`
- [ ] FastLLM — `ztxz16/fastllm`
- [ ] Inferflow — `inferflow/inferflow`
- [ ] Janas — `prabanta-dev/janas`
- [ ] Jlama — `tjake/Jlama`
- [ ] Kronk — `ardanlabs/kronk`
- [ ] LARQL — `chrishayuk/larql`
- [ ] llama-modchip — `synchopate/llama-modchip`
- [ ] llama.go — `gotzmann/llama.go`
- [ ] mistral.rs — `EricLBuehler/mistral.rs`
- [ ] NightRun — `hardrave/NIGHTRUN`
- [ ] NobodyWho — `nobodywho-ooo/nobodywho`
- [ ] openset-llm — `opensetlabs/openset-llm`
- [ ] Shimmy — `Michael-A-Kuykendall/shimmy`
- [ ] TabbyAPI — `theroyallab/tabbyAPI`
- [ ] TensorFold — `ashhart/TensorFold`
- [ ] TensorSharp — `zhongkaifu/TensorSharp`
- [ ] torchchat — `pytorch/torchchat`
- [ ] xInfer — `guoqingbao/xinfer`
- [ ] ZINC — `zolotukhin/zinc`

## Apple silicon

- [ ] AFM — `scouzi1966/maclocal-api`
- [ ] Kapitsa — `nace-ai/kapitsa`
- [ ] lithos-metal — `lithos-ai/lithos-metal`
- [ ] LLM.swift — `eastriverlee/LLM.swift`
- [ ] MLX LM — `ml-explore/mlx-lm`
- [ ] MLX Omni Server — `madroidmaq/mlx-omni-server`
- [ ] mlx-engine — `lmstudio-ai/mlx-engine`
- [ ] mlx-llm — `riccardomusmeci/mlx-llm`
- [ ] mlx-openai-server — `cubist38/mlx-openai-server`
- [ ] MLX-Serve — `ddalcu/mlx-serve`
- [ ] MLX-VLM — `Neywa-Labs/mlx-vlm`
- [ ] mlxcel — `lablup/mlxcel`
- [ ] MTPLX — `youssofal/MTPLX`
- [ ] oMLX — `jundot/omlx`
- [ ] PMetal — `Epistates/pmetal`
- [ ] Rapid-MLX — `raullenchai/Rapid-MLX`
- [ ] Splash — `incoai/splash`
- [ ] Swama — `Trans-N-ai/swama`
- [ ] SwiftLM — `SharpAI/SwiftLM`
- [ ] vLLM Metal — `vllm-project/vllm-metal`
- [ ] vllm-mlx — `waybarrios/vllm-mlx`
- [ ] vMLX — `jjang-ai/vmlx`

## Urządzenia mobilne i embedded

- [ ] AubAI — `BrutalCoding/aub.ai`
- [ ] BitNetMCU — `cpldcpu/BitNetMCU`
- [ ] CosmoEdge — `cosmo-wander-ai/cosmo-edge`
- [ ] dabnn — `JDAI-CV/dabnn`
- [ ] deepC — `ai-techsystems/deepC`
- [ ] emlearn — `emlearn/emlearn`
- [ ] libonnx — `xboot/libonnx`
- [ ] llama.rn — `mybigday/llama.rn`
- [ ] MACE — `XiaoMi/mace`
- [ ] MediaPipe — `google-ai-edge/mediapipe`
- [ ] OlliteRT — `NightMean/OlliteRT`
- [ ] ONE — `Samsung/ONE`
- [ ] OnnxStream — `vitoplantamura/OnnxStream`
- [ ] Paddle Lite — `PaddlePaddle/Paddle-Lite`
- [ ] PicoLM — `RightNow-AI/picolm`
- [ ] React Native ExecuTorch — `software-mansion/react-native-executorch`
- [ ] react-native-fast-tflite — `margelo/react-native-fast-tflite`
- [ ] Tengine — `OAID/Tengine`
- [ ] TensorFlow Lite for Microcontrollers — `tensorflow/tflite-micro`
- [ ] TensorRT Edge-LLM — `NVIDIA/TensorRT-Edge-LLM`
- [ ] TinyEngine — `mit-han-lab/tinyengine`
- [ ] Z-Ant — `ZantFoundation/Z-Ant`

## Przeglądarki

- [ ] BrowserAI — `sauravpanda/BrowserAI`
- [ ] Paddle.js — `PaddlePaddle/Paddle.js`
- [ ] TensorFlow.js — `tensorflow/tfjs`
- [ ] Transformers.js — `huggingface/transformers.js`
- [ ] Web-RWKV — `cryscan/web-rwkv`
- [ ] WebDNN — `mil-tokyo/webdnn`
- [ ] WebLLM — `mlc-ai/web-llm`
- [ ] wllama — `ngxson/wllama`

## Modele decyzyjne

- [ ] @receptron/laya — `receptron/laya`
- [ ] AnyJev — `nokia-applied-research/AnyJev`
- [ ] basal — `rkinas/basal`
- [ ] Flide — `OmniJev/Flide`
- [ ] jevos — `feder-cr/jev`
- [ ] Laya-CoreML — `mizorewww/laya-coreml`
- [ ] Laya-MLX — `mizorewww/laya-mlx`
- [ ] Ollaya — `ollaya-dev/ollaya`
- [ ] StartLux-Decision — `StartLuxLabs/StartLux-Decision`
- [ ] vegaml — `NandhaKishorM/vegaml`
