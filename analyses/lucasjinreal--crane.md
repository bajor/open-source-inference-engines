# Crane: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [lucasjinreal/Crane](https://github.com/lucasjinreal/Crane) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`55835189af08`](https://github.com/lucasjinreal/Crane/commit/55835189af0848a180e6ed70313d59272e7c92a1) z 2026-11-16 |
| Historia | 2025-03-19 – 2026-11-16: 220 commitów w historii głównej (first-parent) |
| Przegląd | 202 przejrzane po opisie, 18 pominiętych automatycznie (tylko docs, CI, testy), 68 związanych z wydajnością, 68 przeczytanych w całości |
| Data analizy | 2026-12-05 |

## Najważniejsze wnioski

- Najwięcej szybkości Crane zyskał na rekurencji Gated DeltaNet (GDN) w Qwen 3.5, liczonej jednym fuzowanym kernelem, w którym kolumna stanu siedzi w rejestrach przez całą sekwencję ([T1. Fuzowana sekwencyjna rekurencja Gated DeltaNet ze stanem w rejestrach](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach)). PR [#37](https://github.com/lucasjinreal/Crane/pull/37) podaje „~5×” dla prefillu 512 tokenów na RTX 3090, a README dla Metal na M3 Pro: dekodowanie „from ~28 to **~90 tok/s**”.
- Dekodowanie na GPU było ograniczone przez zlecanie kerneli, a nie przez obliczenia. Profiler `CRANE_PROF` pokazał, że CPU spędzał „21.8 ms of a 26.9 ms token” na samym zlecaniu. Zwinięcie łańcuchów normalizacji w pojedyncze `rms_norm` dało na RX 7800 XT „decode 35.7 -> 63.0 t/s” ([T3. Mniej zleceń kerneli w dekodowaniu Qwen3.5](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35)). Dalsza fuzja i CUDA Graphs zeszły z 881 do 293 launchy na token ([T4. Fuzja etapów dekodowania GDN i CUDA Graphs](#t4-fuzja-etapów-dekodowania-gdn-i-cuda-graphs)).
- Forma blokowa (chunked, UT) rekurencji GDN wygrała tylko tam, gdzie GPU stało bezczynnie w krokach sekwencyjnych, czyli na CUDA i ROCm. Na Metal kernel sekwencyjny jest szybszy „2.5–2.8x per layer from 64 to 4096 tokens”, a na CPU Crane nigdy jej nie włączył ([T2. Chunked prefill Gated DeltaNet w formie UT i port kernela FLA](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla)). Dla unpolar to jedyna technika, która trafia w prefill 18 z 24 warstw `qwen35`; ocena jest częściowa, bo zysku na CPU nikt nie zmierzył.
- Dwie lekcje pamięciowe przenoszą się na każdy silnik GGUF. Tablica embeddingów może zostać skwantyzowana, a tied `lm_head` może używać tego samego bufora: „1772 MiB saved” na Qwen 3.8-27B ([T8. Skwantyzowana tablica embeddingów i tied lm_head na tym samym buforze](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze)). Natomiast `mmap` niczego nie oszczędza, jeśli silnik i tak kopiuje każdy tensor z mapowania; tak jest w Crane z Candle 0.11.1 ([T10. mmap pliku GGUF jako źródło odczytu wag](#t10-mmap-pliku-gguf-jako-źródło-odczytu-wag)).
- Od września 2026 historia to głównie MoE ([T13. Batched kernel MoE na CPU ze wspólną kwantyzacją aktywacji](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji), [T14. Grupowany dispatch ekspertów MoE na GPU](#t14-grupowany-dispatch-ekspertów-moe-na-gpu), [T15. Rozmieszczenie ekspertów MoE między CPU i GPU w budżecie VRAM](#t15-rozmieszczenie-ekspertów-moe-między-cpu-i-gpu-w-budżecie-vram)) i serwer ([T11. Scheduler serwera z wymianą KV, wywłaszczaniem i przeplataniem prefillu](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu)). Te techniki są dobrze zmierzone, ale nie dotyczą gęstego modelu unpolar ani jego jednego elementu na wywołanie.
- Dla unpolar: dwie oceny częściowe ([T2](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla), [T9](#t9-kv-cache-warstw-attention-z-zapasem-256-pozycji-i-kwantyzacją-int8-lub-int4)), reszta „brak”. Większość mechanizmów, które Crane dopisał do Candle, llama.cpp b12110 już ma: fuzowany operator GDN na CPU i Metal, L2 norm jako `rms_norm`, skwantyzowany `token_embd`, wagi w miejscu w `mmap`, flash attention na CPU.

## Architektura w skrócie

Crane to silnik inference w Rust zbudowany na Candle (od 2026-11-10 w wersji 0.11.1). Obsługuje modele językowe (Qwen 2.5, 3, 3.5, 3.6, 3.8, Hunyuan, Gemma 4, MiniCPM), wizyjne, TTS, ASR i OCR. Workspace ma cztery crate'y:

- **`crane-core`**: modele (`src/models/*`), własne operatory (`src/ops/*`: `gdn/`, `fused_ops/`, `quant_iq/`, `quant_ternary/`, `float_math/`), kernele (`kernels/cuda/*.cu`, `kernels/metal/*.metal`, `kernels/sycl/*.cpp`), loader GGUF (`src/quantized/`), interpreter ONNX (`src/onnx/`) i fasada wybierająca wariant Candle (`src/candle_backend.rs`).
- **`crane`**: SDK dla aplikacji (czat, ASR, TTS, OCR).
- **`crane-serve`** (wcześniej `crane-oai`): serwer zgodny z OpenAI i SGLang. Silnik działa w osobnym wątku (`src/engine/`) ze schedulerem, budżetem pamięci i samplingiem.
- **`example`**: programy demonstracyjne i benchmarki.

Hot path dla Qwen 3.5, czyli modelu tej samej architektury co `basal-omni-pico` (hybryda: 3 z 4 warstw to GDN, co czwarta to pełne attention):

1. `prefill.rs::forward_inner` dzieli długi prompt na porcje ([T6](#t6-prefill-modelu-w-porcjach-z-ograniczoną-macierzą-wyników-attention)) i woła `forward_layers`.
2. Warstwa GDN: projekcje wejścia, causal conv1d z jądrem 4, przygotowanie Q, K, V z L2 norm i bramkami β i g, rekurencja delta rule, gated RMSNorm, projekcja wyjścia.
3. `ops/gdn/backend.rs` wybiera implementację według urządzenia. CUDA i ROCm mają fuzowaną rekurencję i formę blokową, Metal fuzowaną ścieżkę pięciu dispatchy, SYCL własny kernel. **CPU liczy łańcuchem operacji Candle token po tokenie, w F32**, tak samo jak w pierwszej wersji z czerwca 2026.
4. Warstwa attention: projekcje, RoPE, KV cache ([T9](#t9-kv-cache-warstw-attention-z-zapasem-256-pozycji-i-kwantyzacją-int8-lub-int4)), SDPA.
5. `lm_head` tylko na ostatniej pozycji, potem sampling ([T12](#t12-sampling-na-gpu-z-odczytem-samego-indeksu-tokenu)).

Historia ma dwie fazy. Od marca 2025 do stycznia 2026 jeden autor dodawał modele, z kilkoma zmianami typu danych na Macu. Od lutego 2026 większość optymalizacji przychodzi jako pull requesty współautorów, z dokładnymi opisami i pomiarami w commitach wewnątrz PR-ów. Dlatego raport cytuje często commity z drugiego rodzica merge'a, a nie sam merge z historii głównej.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Fuzowana sekwencyjna rekurencja Gated DeltaNet ze stanem w rejestrach](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach) | brak | llama.cpp b12110 ma fuzowany operator `ggml_gated_delta_net` na CPU (`ops.cpp`) i Metal (`gated_delta_net.metal`), włączony domyślnie |
| [T2. Chunked prefill Gated DeltaNet w formie UT i port kernela FLA](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla) | częściowa | dotyczy prefillu 18 z 24 warstw `qwen35`; b12110 ma ścieżkę blokową, ale jej nie wybiera, a Crane zmierzył przewagę ścieżki sekwencyjnej na Apple GPU i nic na CPU |
| [T3. Mniej zleceń kerneli w dekodowaniu Qwen3.5](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35) | brak | b12110 już liczy L2 norm jako `rms_norm` ze skalą (`build_gdn_l2_norm`), `ssm_a` jest w GGUF przeliczone, a CPU nie płaci za zlecanie kerneli |
| [T4. Fuzja etapów dekodowania GDN i CUDA Graphs](#t4-fuzja-etapów-dekodowania-gdn-i-cuda-graphs) | brak | dekodowanie na CUDA; unpolar nic nie generuje |
| [T5. Zgodność numeryczna z PyTorch i FLA wewnątrz fuzowanych kerneli](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli) | brak | kernele CUDA BF16; unpolar liczy Q8_0 na CPU i mierzy dryf względem własnej referencji |
| [T6. Prefill modelu w porcjach z ograniczoną macierzą wyników attention](#t6-prefill-modelu-w-porcjach-z-ograniczoną-macierzą-wyników-attention) | brak | llama.cpp już dzieli prefill na ubatche (`n_ubatch` 64 lub 128 na iOS), a prompty mają do ok. 1 000 tokenów |
| [T7. Ponowne użycie stanu modelu hybrydowego przy przedłużonym prompcie](#t7-ponowne-użycie-stanu-modelu-hybrydowego-przy-przedłużonym-prompcie) | brak | w obrębie elementu unpolar już kopiuje stan (`llama_memory_seq_cp`); migawka między elementami to ok. 20 MB stanu F32 przy marginesie 11,1 MB |
| [T8. Skwantyzowana tablica embeddingów i tied lm_head na tym samym buforze](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze) | brak | llama.cpp trzyma `token_embd` w Q8_0 w zmapowanym pliku, pobiera wiersze `ggml_get_rows` i używa go jako `output`, gdy osobnego tensora brak |
| [T9. KV cache warstw attention z zapasem 256 pozycji i kwantyzacją int8 lub int4](#t9-kv-cache-warstw-attention-z-zapasem-256-pozycji-i-kwantyzacją-int8-lub-int4) | częściowa | KV w 6 warstwach attention to 12,6 MB; 8 bitów zdjęłoby ok. 5,5 MB, ale llama.cpp ma na to natywny typ `q8_0`, a dryf musi zmieścić się w 0,01 |
| [T10. mmap pliku GGUF jako źródło odczytu wag](#t10-mmap-pliku-gguf-jako-źródło-odczytu-wag) | brak | Crane kopiuje tensory z mapowania; unpolar już używa wag w miejscu (zmapowane wagi to 1,0 MB budżetu iOS) |
| [T11. Scheduler serwera z wymianą KV, wywłaszczaniem i przeplataniem prefillu](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu) | brak | jedna sekwencja na `llama_decode`, element po elemencie |
| [T12. Sampling na GPU z odczytem samego indeksu tokenu](#t12-sampling-na-gpu-z-odczytem-samego-indeksu-tokenu) | brak | unpolar nie sampluje; liczy softmax float32 po logitach kodów opcji |
| [T13. Batched kernel MoE na CPU ze wspólną kwantyzacją aktywacji](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji) | brak | `basal-omni-pico` jest modelem gęstym, bez ekspertów |
| [T14. Grupowany dispatch ekspertów MoE na GPU](#t14-grupowany-dispatch-ekspertów-moe-na-gpu) | brak | MoE na GPU |
| [T15. Rozmieszczenie ekspertów MoE między CPU i GPU w budżecie VRAM](#t15-rozmieszczenie-ekspertów-moe-między-cpu-i-gpu-w-budżecie-vram) | brak | MoE i budżet VRAM |
| [T16. Łączenie projekcji o wspólnym wejściu w jedną macierz](#t16-łączenie-projekcji-o-wspólnym-wejściu-w-jedną-macierz) | brak | sklejenie `wqkv` z `wqkv_gate` wymaga kopii wag poza `mmap` albo nowego układu GGUF, a na CPU oszczędza jedną kwantyzację aktywacji na warstwę |
| [T17. Fuzowane operacje elementwise SwiGLU, Snake i Atan2](#t17-fuzowane-operacje-elementwise-swiglu-snake-i-atan2) | brak | ggml ma fuzowany SwiGLU (`ggml_swiglu_split`) na CPU; Snake i Atan2 dotyczą modeli audio |
| [T18. Depthwise conv1d jako K przesuniętych mnożeń](#t18-depthwise-conv1d-jako-k-przesuniętych-mnożeń) | brak | llama.cpp liczy konwolucję GDN operatorem `ggml_ssm_conv`, bez grupowej conv1d |
| [T19. Attention na CPU bez macierzy wyników i z pulą wątków Candle](#t19-attention-na-cpu-bez-macierzy-wyników-i-z-pulą-wątków-candle) | brak | b12110 włącza flash attention na CPU w trybie `auto` (`FLASH_ATTN_EXT` w ggml-cpu) i ma własną pulę wątków |
| [T20. Formaty wag nieobsługiwane przez Candle: i-quants i ternary](#t20-formaty-wag-nieobsługiwane-przez-candle-i-quants-i-ternary) | brak | unpolar używa tylko Q8_0 |
| [T21. Kwantyzacja wag przy ładowaniu z pominięciem wrażliwych tensorów](#t21-kwantyzacja-wag-przy-ładowaniu-z-pominięciem-wrażliwych-tensorów) | brak | unpolar ładuje gotowy GGUF Q8_0 przez `mmap`; kwantyzacja przy ładowaniu wymaga gęstych wag w pamięci |
| [T22. Optymalizator grafu ONNX przy ładowaniu](#t22-optymalizator-grafu-onnx-przy-ładowaniu) | brak | unpolar nie używa ONNX |
| [T23. Batchowanie niezależnych sekwencji w potokach audio i OCR](#t23-batchowanie-niezależnych-sekwencji-w-potokach-audio-i-ocr) | brak | jeden element na wywołanie; więcej sekwencji na `llama_decode` jest wykluczone (PERF-08) |
| [T24. Batched CFG i stałe poza pętlą w samplerach flow matching](#t24-batched-cfg-i-stałe-poza-pętlą-w-samplerach-flow-matching) | brak | nie ma pętli samplera; jeden forward pass na pytanie |
| [T25. DSpark speculative decoding z adaptacyjnym wyłączaniem](#t25-dspark-speculative-decoding-z-adaptacyjnym-wyłączaniem) | brak | speculative decoding; nic nie jest generowane |
| [T26. Backend i typ danych na Apple Silicon](#t26-backend-i-typ-danych-na-apple-silicon) | brak | wagi Q8_0 liczy ggml, nie Candle; pomiary Crane na Apple dotyczą dekodowania wag F32 i F16 |
| [T27. Backendy CUDA, ROCm i SYCL z jednym źródłem kerneli](#t27-backendy-cuda-rocm-i-sycl-z-jednym-źródłem-kerneli) | brak | urządzenia Apple nie mają CUDA, ROCm ani SYCL |

## Oś czasu optymalizacji

| Okres | Kierunek | Kluczowe commity |
| --- | --- | --- |
| 2025-03 | Pierwsza wersja (Qwen 2.5 na Candle). F16 na CPU Maca i wybór backendu po platformie docelowej ([T26](#t26-backend-i-typ-danych-na-apple-silicon)); flagi `cuda`, `flash-attn`, `mkl` ([T27](#t27-backendy-cuda-rocm-i-sycl-z-jednym-źródłem-kerneli)) | [`7c3c7597353a`](https://github.com/lucasjinreal/Crane/commit/7c3c7597353a86087b7a8ca4b8a58a5a01bef23e), [`53443752d5d9`](https://github.com/lucasjinreal/Crane/commit/53443752d5d9bf698e5ca86f970d6860f8c739aa), [`8d7df993f55f`](https://github.com/lucasjinreal/Crane/commit/8d7df993f55f78c60bf7912a4b2a4d4048a8e559) |
| 2025-06 – 2026-01 | Nowe modele (Qwen3-VL, PaddleOCR-VL, VAD, ASR). Wydajności dotyczy tylko mniejszy limit pikseli w PaddleOCR-VL | [`0d3a2e4bcfd0`](https://github.com/lucasjinreal/Crane/commit/0d3a2e4bcfd00ef2a994ffbbc5f4124f54f1f38d) |
| 2026-02 | Pierwszy serwer z continuous batchingiem, fuzowane kernele CUDA, argmax na GPU, budżet pamięci GPU ([T11](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu), [T12](#t12-sampling-na-gpu-z-odczytem-samego-indeksu-tokenu), [T17](#t17-fuzowane-operacje-elementwise-swiglu-snake-i-atan2), [T16](#t16-łączenie-projekcji-o-wspólnym-wejściu-w-jedną-macierz), [T9](#t9-kv-cache-warstw-attention-z-zapasem-256-pozycji-i-kwantyzacją-int8-lub-int4)) | [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029), [`179fec899212`](https://github.com/lucasjinreal/Crane/commit/179fec899212054328f6eb39a77923306a3a49f8) |
| 2026-06 – 2026-07 | Qwen 3.5: fuzowana rekurencja GDN na CUDA, KV int8 i int4 ([T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach), [T9](#t9-kv-cache-warstw-attention-z-zapasem-256-pozycji-i-kwantyzacją-int8-lub-int4)); kwantyzacja przy ładowaniu ([T21](#t21-kwantyzacja-wag-przy-ładowaniu-z-pominięciem-wrażliwych-tensorów)); attention na CPU w Qwen3-ASR ([T19](#t19-attention-na-cpu-bez-macierzy-wyników-i-z-pulą-wątków-candle)); interpreter ONNX z optymalizatorem ([T22](#t22-optymalizator-grafu-onnx-przy-ładowaniu)) | [`86cc5350f792`](https://github.com/lucasjinreal/Crane/commit/86cc5350f7921d0e3f6a2d792cd95ef6e9b6b206), [`2995a22dbd03`](https://github.com/lucasjinreal/Crane/commit/2995a22dbd03a12d93c3dce09ffcf71f14821484), [`46ea9d924fb4`](https://github.com/lucasjinreal/Crane/commit/46ea9d924fb46f154a79539de02266920182f0b2), [`654046e25bdc`](https://github.com/lucasjinreal/Crane/commit/654046e25bdcd8668701321b54efe573a3efc570) |
| 2026-08 | ROCm z tym samym źródłem kerneli ([T27](#t27-backendy-cuda-rocm-i-sycl-z-jednym-źródłem-kerneli)), mniej zleceń w dekodowaniu ([T3](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35)), prefill w porcjach ([T6](#t6-prefill-modelu-w-porcjach-z-ograniczoną-macierzą-wyników-attention)), skwantyzowane embeddingi ([T8](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze)), F16 domyślnie na Metal ([T26](#t26-backend-i-typ-danych-na-apple-silicon)) | [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e), [`3354ffe8557f`](https://github.com/lucasjinreal/Crane/commit/3354ffe8557f9fc1d436cad8485b48ea985975db), [`4a54872afe74`](https://github.com/lucasjinreal/Crane/commit/4a54872afe7428fa77bc93e1a191d9695b9c41ff) |
| 2026-09 | MoE na CPU i GPU ([T13](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji), [T14](#t14-grupowany-dispatch-ekspertów-moe-na-gpu), [T15](#t15-rozmieszczenie-ekspertów-moe-między-cpu-i-gpu-w-budżecie-vram)), `mmap` GGUF ([T10](#t10-mmap-pliku-gguf-jako-źródło-odczytu-wag)), i-quants i ternary ([T20](#t20-formaty-wag-nieobsługiwane-przez-candle-i-quants-i-ternary)), SYCL, ponowne użycie stanu przy przedłużonym prompcie ([T7](#t7-ponowne-użycie-stanu-modelu-hybrydowego-przy-przedłużonym-prompcie)) | [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560), [`1fd9c4c3017d`](https://github.com/lucasjinreal/Crane/commit/1fd9c4c3017debf385bfa2318d06dc1da46991bd), [`e18aabb0f586`](https://github.com/lucasjinreal/Crane/commit/e18aabb0f5864b48707a37152f0230af3e607bbb), [`6a11f55f3c50`](https://github.com/lucasjinreal/Crane/commit/6a11f55f3c509417d983d6eab4a8b9f92064a7ab), [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5) |
| 2026-10 | Forma blokowa GDN i port FLA ([T2](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla)), zgodność z PyTorch ([T5](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli)), fuzowana ścieżka GDN na Metal i DSpark ([T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach), [T25](#t25-dspark-speculative-decoding-z-adaptacyjnym-wyłączaniem)), fuzja dekodowania i CUDA Graphs ([T4](#t4-fuzja-etapów-dekodowania-gdn-i-cuda-graphs)) | [`a3753e760c7c`](https://github.com/lucasjinreal/Crane/commit/a3753e760c7c8f43414d6c0a6b5df57023c8d682), [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f), [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10), [`3c32fbdd2906`](https://github.com/lucasjinreal/Crane/commit/3c32fbdd2906ddcd4b87252fea744adaf386f7ee), [`3f593c045d6b`](https://github.com/lucasjinreal/Crane/commit/3f593c045d6b0606697f222ed2ddb3b0d365658f) |
| 2026-11 | Serwer: przeplatanie porcji prefillu z dekodowaniem, metryki kolejki i TPOT ([T11](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu)) | [`55835189af08`](https://github.com/lucasjinreal/Crane/commit/55835189af0848a180e6ed70313d59272e7c92a1), [`81b200d0cd61`](https://github.com/lucasjinreal/Crane/commit/81b200d0cd61eb69cfba4966549d9c5c6786bdc7) |

## Techniki

### T1. Fuzowana sekwencyjna rekurencja Gated DeltaNet ze stanem w rejestrach

![T1: Fuzowana sekwencyjna rekurencja Gated DeltaNet ze stanem w rejestrach](lucasjinreal--crane/t1.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`e4aa13181c40`](https://github.com/lucasjinreal/Crane/commit/e4aa13181c4027a42f2a4871ad4b4182c59ce9e7) wprowadzenie (kernel CUDA, w PR [#37](https://github.com/lucasjinreal/Crane/pull/37)), [`3670c2a5578b`](https://github.com/lucasjinreal/Crane/commit/3670c2a5578b6ca74348689c4337169a802aa6f4) specjalizacja K=128 w rejestrach, [`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51) ten sam kernel na ROCm, [`89ce412a1967`](https://github.com/lucasjinreal/Crane/commit/89ce412a1967a106bb775aad2dca19649b692f0e) kernel SYCL, [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e) fuzowana ścieżka Metal; merge'e w historii głównej: [`86cc5350f792`](https://github.com/lucasjinreal/Crane/commit/86cc5350f7921d0e3f6a2d792cd95ef6e9b6b206), [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e), [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5), [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10); [`4eac59909a66`](https://github.com/lucasjinreal/Crane/commit/4eac59909a664ed581a6ecef3e79b51bfba1c60b) martwy plik `gdn.metal` |
| PR | [#37](https://github.com/lucasjinreal/Crane/pull/37), [#83](https://github.com/lucasjinreal/Crane/pull/83), [#132](https://github.com/lucasjinreal/Crane/pull/132), [#193](https://github.com/lucasjinreal/Crane/pull/193) |
| unpolar | **brak**: llama.cpp b12110 ma fuzowany operator `ggml_gated_delta_net` dla CPU i Metal, włączony domyślnie |

**Problem.**
- Warstwa Gated DeltaNet trzyma stan S o wymiarze `K × V` na głowę (dla Qwen3.5-0.8B: 16 głów, K = V = 128). Dla każdego tokenu: `S ← S·e^g`, `δ = β(v − Sᵀk)`, `S ← S + k δᵀ`, `y = Sᵀq`.
- Pierwsza wersja w Crane ([`e4aa13181c40`](https://github.com/lucasjinreal/Crane/commit/e4aa13181c4027a42f2a4871ad4b4182c59ce9e7), przeniesiona z mistral.rs) liczy to łańcuchem operacji Candle w pętli po tokenach. Każdy krok tworzy kilka pełnych tensorów stanu (mnożenie przez zanik, iloczyn z k, iloczyn zewnętrzny, suma, iloczyn z q). Na GPU każdy z nich to osobny launch.
- Dokument `data/docs/qwen35_speed.md` z [`4eac59909a66`](https://github.com/lucasjinreal/Crane/commit/4eac59909a664ed581a6ecef3e79b51bfba1c60b) (M1 Pro, Metal, Qwen3.5-2B VL, F16) mierzy prefill „34.6 t/s” w Crane wobec „149.9 t/s” w PyTorch MPS, czyli „Crane 慢 ~4.3×” (4,3× wolniej). Przyczyna według dokumentu: na Metal rekurencja szła łańcuchem operacji.

**Mechanizm.**
- CUDA (`kernels/cuda/gdn.cu`, `gdn_run<KT>`, launcher `ops/gdn/cuda_backend.rs::gdn_recurrence_cuda`):
  - jeden blok wątków na parę (batch, głowa wartości), jeden wątek na kolumnę wartości;
  - wątek trzyma w rejestrach całą kolumnę `S[:, v]` (K liczb) i przechodzi przez wszystkie tokeny; stan jest czytany raz na wejściu i zapisywany raz na wyjściu;
  - w każdym kroku `k_t` i `q_t` lądują w pamięci współdzielonej, a obie redukcje po K używają czterech niezależnych akumulatorów;
  - [`3670c2a5578b`](https://github.com/lucasjinreal/Crane/commit/3670c2a5578b6ca74348689c4337169a802aa6f4) ustala K = 128 w czasie kompilacji, dzięki czemu kolumna nie wycieka do pamięci lokalnej.
- ROCm ([`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51)): ten sam plik `.cu` kompilowany przez `hipcc` przy pierwszym użyciu ([T27](#t27-backendy-cuda-rocm-i-sycl-z-jednym-źródłem-kerneli)).
- Metal ([`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e), `kernels/metal/gdn_fused.metal`, `ops/gdn/metal_backend.rs`): cała warstwa GDN między projekcjami to pięć dispatchy:
  1. `gdn_conv_silu`: konwolucja z jądrem 4 i SiLU, nowy stan konwolucji;
  2. `gdn_prep`: Q, K, V wprost z wyjścia konwolucji, L2 norm przez `simd_sum`, `1/√K`, bramki `g = −exp(A_log)·softplus(a + dt_bias)` i `β = sigmoid(b)`;
  3. `gdn_recurrence_f32_k{64,128}`: kolumna stanu rozdzielona na 4 sąsiednie lane'y SIMD po 32 liczby (`float4`), redukcje przez dwa `simd_shuffle_xor`, bez barier w pętli czasu, 32 kolumny na threadgroup;
  4. i 5. `gdn_post_norm`: gated RMSNorm z `silu(z)`.
- SYCL ([`89ce412a1967`](https://github.com/lucasjinreal/Crane/commit/89ce412a1967a106bb775aad2dca19649b692f0e)): `kernels/sycl/gdn.cpp`, kompilowany `icpx`, „a naive v0 (no shared-memory staging)”.
- Plik `kernels/metal/gdn.metal` z [`4eac59909a66`](https://github.com/lucasjinreal/Crane/commit/4eac59909a664ed581a6ecef3e79b51bfba1c60b) nigdy nie jest kompilowany ani wywoływany; komentarze odsyłają do innego projektu („ratatoskr”). Działająca ścieżka Metal to dopiero [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e).

**Efekt.**
- PR [#37](https://github.com/lucasjinreal/Crane/pull/37) (RTX 3090, Qwen3.5-0.8B, jedna sekwencja), względem łańcucha operacji: „Fused CUDA `gdn_recurrence_f32_k<K>` | ~1.8× | ~3.0×”, „Fused + register-resident K=128 | ~5× | ~7.8×” (kolumny: prefill 512 tokenów, sama rekurencja). Mikrobenchmark: „BH=16 S=512 K=128 V=128 -> 0.32 ms/iter”.
- README po [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e) (M3 Pro, MiniCPM-V-4.7-1B z dekoderem Qwen 3.5, Q8_0): dekodowanie „from ~28 to **~90 tok/s**”; „Per GDN layer the fused path is 5.4x faster than the op chain on a decode step and ~33x on a 16-token verification block”.
- README po [`89ce412a1967`](https://github.com/lucasjinreal/Crane/commit/89ce412a1967a106bb775aad2dca19649b692f0e) (Intel Arc): fuzowany kernel SYCL jest „~15% faster at decode”.
- ROCm (README z PR [#83](https://github.com/lucasjinreal/Crane/pull/83), RX 7800 XT, Qwen3.5-2B-Q8_0): „prefill **183 → ~1600 t/s**”, łącznie z przepisaniem konwolucji ([T18](#t18-depthwise-conv1d-jako-k-przesuniętych-mnożeń)) i typem F16 dla tensorów pomocniczych.

**Koszty i ograniczenia.**
- Pętla po tokenach zostaje sekwencyjna. Przy długim prefillu GPU jest słabo wykorzystane, co motywuje formę blokową ([T2](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla)).
- Kernel CUDA obsługuje K ≤ 256 (powyżej wraca do łańcucha operacji), stan zawsze w F32.
- Zgodność: „CUDA numerics are bit-identical between the portable and fused paths (same argmax + top-k)” (PR [#37](https://github.com/lucasjinreal/Crane/pull/37)); na Metal test `tests/gdn_fused.rs` dopuszcza różnicę stanu `< 1e-3`.
- CPU nie dostał żadnej z tych ścieżek. W HEAD liczy łańcuchem operacji z mistral.rs (`ops/gdn/backend.rs::gated_delta_rule_recurrence`).

**Jak przenieść do innych silników.** Silnik z linear attention (Gated DeltaNet, Mamba-2, RWKV-7) potrzebuje jednego operatora, który bierze całą sekwencję i stan i zwraca wyjście z nowym stanem. Na GPU: jeden wątek lub kilka lane'ów na kolumnę stanu, kolumna w rejestrach, redukcje przez shuffle. Na CPU ten sam podział (głowa × kolumna) daje pętlę bez alokacji tymczasowych tensorów. Łańcuch operacji ogólnego frameworka nadaje się tylko jako referencja numeryczna.

**Przydatność dla unpolar.** Brak. W llama.cpp b12110 ten mechanizm już jest:
- `llm_build_delta_net_base::build_delta_net` wybiera fuzowany operator, bo `llama-context.cpp` ustawia `cparams.fused_gdn_ar = true; cparams.fused_gdn_ch = true;`;
- kernel CPU `ggml_compute_forward_gated_delta_net_one_chunk` (`ggml/src/ggml-cpu/ops.cpp`) liczy rekurencję w pętli po tokenach dla każdej głowy, bez tymczasowych tensorów;
- build na Maca ma kernel `ggml/src/ggml-metal/kernels/gated_delta_net.metal`.
Crane dogonił tu llama.cpp, a nie go wyprzedził.

### T2. Chunked prefill Gated DeltaNet w formie UT i port kernela FLA

![T2: Chunked prefill Gated DeltaNet w formie UT i port kernela FLA](lucasjinreal--crane/t2.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`b70db38f0846`](https://github.com/lucasjinreal/Crane/commit/b70db38f084696e15148aa336d4bff6ad6fb3e86) wprowadzenie formy blokowej (merge [`a3753e760c7c`](https://github.com/lucasjinreal/Crane/commit/a3753e760c7c8f43414d6c0a6b5df57023c8d682)), [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f) kernel CUDA przeniesiony z FLA, [`e30d3caba944`](https://github.com/lucasjinreal/Crane/commit/e30d3caba94403c4767bbf09f310ba2c095d9f51) FLA domyślnie dla CUDA BF16, [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e) kernel odwrotności trójkątnej na Metal i włączanie opcjonalne (merge [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10)) |
| PR | [#185](https://github.com/lucasjinreal/Crane/pull/185) (w merge'u [`a3753e760c7c`](https://github.com/lucasjinreal/Crane/commit/a3753e760c7c8f43414d6c0a6b5df57023c8d682)), [#193](https://github.com/lucasjinreal/Crane/pull/193) |
| unpolar | **częściowa**: dotyczy prefillu 18 z 24 warstw `qwen35`; llama.cpp b12110 ma ścieżkę blokową, ale jej nie wybiera, a Crane zmierzył przewagę ścieżki sekwencyjnej na Apple GPU |

**Problem.** Kernel sekwencyjny z [T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach) robi dla porcji 2048 tokenów 2048 zależnych kroków. Opis [`b70db38f0846`](https://github.com/lucasjinreal/Crane/commit/b70db38f084696e15148aa336d4bff6ad6fb3e86): „a 2048-token prefill chunk is 2048 fully serial steps with the GPU mostly idle. Measured against llama.cpp this made Qwen 3.5 prefill 2.6x slower, with the recurrence alone costing 132ms out of a 1091ms layer pass”. Sprzętu i modelu commit nie podaje.

**Mechanizm.**
- Forma blokowa (`ops/gdn/chunked.rs`, `chunked_recurrence`), według commita „matching llama.cpp's build_delta_net_chunking and HF's torch_chunk_gated_delta_rule”. Na każdą głowę, z blokiem CS = 64 (`CRANE_GDN_CHUNK_SIZE`; na CUDA i ROCm co najwyżej 78, limit pamięci współdzielonej):
  1. dopełnia sekwencję do wielokrotności CS; dopełnione wiersze mają β = 0 i g = 0, więc nie zmieniają stanu;
  2. w bloku liczy `g_cum = cumsum(g)` i macierz zaniku `D[i,j] = exp(g_cum[i] − g_cum[j])`, maskując wykładnik przed `exp`;
  3. `kb = ((β·K)·Kᵀ) ⊙ D` poniżej przekątnej i `kq = (Q·Kᵀ) ⊙ D` z przekątną;
  4. `T = (I + kb)⁻¹` przez podstawienie w przód; na CUDA i ROCm kernel `gdn_chunk_tri_inverse_f32` (jeden blok na macierz, jeden wątek na kolumnę);
  5. `U = T·(β·V)` i `W = T·(β·K·e^{g_cum})`;
  6. sekwencyjnie po blokach: `v_new = U − W·S`, `y = (Q·e^{g_cum})·S + kq·v_new`, `S ← S·e^{g_last} + (K·e^{g_last − g_cum})ᵀ·v_new`.
- Wszystko poza odwróceniem macierzy trójkątnej to batched matmul (cuBLAS, rocBLAS). Stan jest czytany i zapisywany S/64 razy zamiast S razy.
- Port FLA ([`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f), `kernels/cuda/gdn_chunk_fla.cu`, 603 linie z nagłówkiem MIT projektu FLA): pięć launchy na wywołanie:
  1. L2 norm Q i K;
  2. `gdn_fla_intra_scan`: cumsum bramek, `K·Kᵀ` w kaflach 16×16, odwrotność trójkątna z łączeniem bloków przez TF32 `mma.sync`;
  3. rekompozycja `w` i `u`;
  4. rekurencja między blokami: stan F32 kolumnami po 16 w rejestrach przez całą sekwencję, migawka BF16 stanu na blok;
  5. wyjście.
  Wymaga GPU sm_80 lub nowszego.
- Wybór ścieżki (`ops/gdn/backend.rs::use_chunked_recurrence`): `seq_len > 1` na CUDA, ROCm i SYCL. Na Metal tylko z `CRANE_GDN_CHUNKED=1`. Na CPU nigdy. Uzasadnienie z [`b70db38f0846`](https://github.com/lucasjinreal/Crane/commit/b70db38f084696e15148aa336d4bff6ad6fb3e86): „CPU and Metal never enter this path either: their serial per-timestep recurrence pays a plain function-call cost per step, not a GPU kernel-launch/sync cost, so there is no idle-GPU problem for chunking to fix there”.

**Efekt.**
- Pierwsza wersja odwrotności, budowana przez hosta pętlą 63 operacji Candle na blok, „measured 2.4x *slower* than the serial kernel it was meant to replace” (komentarz w `chunked.rs`). Dopiero kernel odwrotności dał zysk.
- Temat [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f): „per float aligned with torch+flashattn2+causalconv1d, 2x speed improvement”, bez sprzętu, modelu i punktu odniesienia; commit zawiera też zmiany z [T5](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli).
- Metal (README po [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e), M3 Pro): „The serial recurrence kernel beats the chunked formulation at every prompt length on Metal (2.5–2.8x per layer from 64 to 4096 tokens), so prefill uses it too”.
- Prefillu po zmianie w liczbach bezwzględnych na CUDA commity nie podają.

**Koszty i ograniczenia.**
- Dopełnienie do 64 tokenów marnuje do 63 wierszy w ostatnim bloku.
- `chunked.rs` materializuje macierze `[CS, CS]` i operandy `[CS, K]` dla wszystkich bloków naraz, więc pamięć rośnie jak `O(głowy · S · (CS + K + V))`.
- Inna kolejność sumowania niż w rekurencji. Testy dopuszczają `< 1e-3` dla wyjścia i stanu wobec referencji; ścieżka FLA w BF16 dopuszcza `< 0.05` dla wyjścia i `< 0.01` dla stanu wobec ścieżki przenośnej.
- Interpretacja: `exp(g_cum)` może zejść do zera przy silnym zaniku w obrębie 64 tokenów; tak samo jest w referencji HF.

**Jak przenieść do innych silników.** Silnik z linear attention może mieć dwie ścieżki: rekurencyjną (decode i backendy, które nie stoją bezczynnie) i blokową (prefill tam, gdzie batched matmul jest tani, a kroki sekwencyjne drogie). Crane pokazuje, że wybór trzeba zmierzyć osobno dla każdego backendu. Na CUDA wygrała forma blokowa, na Metal sekwencyjna. Odwrotność trójkątną trzeba zrobić jednym kernelem, bo pętla operacji po wierszach zjada zysk.

**Przydatność dla unpolar.** Częściowa.
- Fakty z llama.cpp b12110:
  - `build_delta_net` wybiera `build_delta_net_fused`, gdy `cparams.fused_gdn_ch` jest prawdą (`src/models/delta-net-base.cpp`); inaczej bierze `build_delta_net_chunking` z blokiem 64 i `ggml_solve_tri`;
  - `llama-context.cpp` ustawia `cparams.fused_gdn_ch = true;` i `cparams.auto_fgdn = false;`, więc na iPhonie prefill 18 warstw GDN idzie ścieżką sekwencyjną.
- Ta sama ocena padła dla ChatLLM.cpp ([T2 w raporcie ChatLLM.cpp](foldl--chatllm.cpp.md#t2-chunked-prefill-gated-deltanet-w-qwen35)), z zaleceniem, żeby zmierzyć wariant `fused_gdn_ch = false`. Crane dokłada dwa dowody, które studzą oczekiwania:
  - na Apple GPU ścieżka sekwencyjna wygrywa 2,5–2,8× na warstwę w całym zakresie 64–4096 tokenów;
  - autorzy uznali, że CPU nie ma problemu, który forma blokowa rozwiązuje.
- Interpretacja: na CPU forma blokowa zamienia pracę na GEMM po blokach 64 × 128, co dla NEON i Accelerate może się opłacić, ale dokłada pośrednie macierze i odwrotność trójkątną. Wynik jest nieprzesądzony.
- Następny krok:
  1. W buildzie llama.cpp dla `BasalRuntime` zmienić `cparams.fused_gdn_ch` na `false`.
  2. Na iPhonie Air, w trzech świeżych procesach, zmierzyć ms na element, szczyt `phys_footprint` przy `n_ubatch` 64 i 128 oraz odczyty względem referencji (≤ 0,01).
  3. Jeśli forma blokowa przegra, jak na Metal w Crane, zamknąć temat dla iOS.

### T3. Mniej zleceń kerneli w dekodowaniu Qwen3.5

![T3: Mniej zleceń kerneli w dekodowaniu Qwen3.5](lucasjinreal--crane/t3.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`184cd740bc5b`](https://github.com/lucasjinreal/Crane/commit/184cd740bc5bea152ee7a561f07ba36e085ae415) profiler `CRANE_PROF`, [`f11d6da2c8e1`](https://github.com/lucasjinreal/Crane/commit/f11d6da2c8e11c32d2cccd9873b0fa641ecbbf83) normalizacje jako pojedyncze `rms_norm` i stałe bramek przy ładowaniu (oba w merge'u [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e)), [`36e2059b1593`](https://github.com/lucasjinreal/Crane/commit/36e2059b159337f0e4eb2da9c913034ca7a7a334) `expand` zamiast `repeat` i ponowne użycie `mixed_qkv` (merge [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5)), [`111ca2149029`](https://github.com/lucasjinreal/Crane/commit/111ca214902968da2077e4d98273cb77a2210cfb) konwolucja dla jednego tokenu i grupowane SDPA (merge [`3354ffe8557f`](https://github.com/lucasjinreal/Crane/commit/3354ffe8557f9fc1d436cad8485b48ea985975db)), [`c25d4d62d6f5`](https://github.com/lucasjinreal/Crane/commit/c25d4d62d6f5ca4cf0d82f17dd899ac811357aa8) i [`d83c05884594`](https://github.com/lucasjinreal/Crane/commit/d83c05884594a8ad48ccfde40a56370ffd2fab95) profiler w Qwen3 (merge'e [`89e687d3b476`](https://github.com/lucasjinreal/Crane/commit/89e687d3b476f2f593da3ff7e7581d13279922fb), [`37186c160865`](https://github.com/lucasjinreal/Crane/commit/37186c1608655ef8c7a165bdaa9e54b572b10868)) |
| PR | [#83](https://github.com/lucasjinreal/Crane/pull/83), [#100](https://github.com/lucasjinreal/Crane/pull/100), [#132](https://github.com/lucasjinreal/Crane/pull/132) |
| unpolar | **brak**: llama.cpp b12110 już liczy L2 norm jako `rms_norm` ze skalą, `ssm_a` jest w GGUF przeliczone, a CPU nie płaci za zlecanie kerneli |

**Problem.** Opis [`f11d6da2c8e1`](https://github.com/lucasjinreal/Crane/commit/f11d6da2c8e11c32d2cccd9873b0fa641ecbbf83): „`CRANE_PROF=1` showed decode was dispatch-bound: the CPU spent 21.8 ms of a 26.9 ms token submitting work, so no kernel change could have helped”. Każda normalizacja w Qwen 3.5 była łańcuchem kilku do kilkunastu operacji Candle, a przy jednym tokenie liczy się tylko liczba launchy.

**Mechanizm.**
- Profiler ([`184cd740bc5b`](https://github.com/lucasjinreal/Crane/commit/184cd740bc5bea152ee7a561f07ba36e085ae415)): mierzy czas zlecania (submission) obok czasu ściany po synchronizacji urządzenia. Licznik zajętości `rocm-smi` tych dwóch rzeczy nie odróżnia.
- `Qwen35RmsNorm`: przesunięcie `1 + weight` wliczone w skalę przy ładowaniu, potem jedno `candle_nn::ops::rms_norm`. Opis: „~10 candle ops and runs 48x per token”.
- L2 norm Q i K jako tożsamość z RMSNorm: `x / sqrt(Σx² + ε) = rms_norm(x, α = 1/√K, ε/K)`, „No approximation, just the constant K moved between the mean and the scale”.
- `-exp(A_log)` i `dt_bias` liczone raz przy ładowaniu (`GdnGateConsts`), wcześniej „rebuilt per layer per token”.
- `RmsNormGated` jako jedno `rms_norm` plus `silu(z)` i mnożenie; Q od razu w układzie `[B, H, S, D]`; `softplus` przez `affine`.
- [`36e2059b1593`](https://github.com/lucasjinreal/Crane/commit/36e2059b159337f0e4eb2da9c913034ca7a7a334): rozszerzenie głów przez `unsqueeze + expand + contiguous` zamiast `Tensor::repeat` (które jest `cat` wielu kopii); wyjście `in_proj_qkv` używane wprost jako wejście konwolucji zamiast ponownego sklejania Q, K, V.
- [`111ca2149029`](https://github.com/lucasjinreal/Crane/commit/111ca214902968da2077e4d98273cb77a2210cfb): dla `seq_len == 1` konwolucja jako jedno mnożenie i jedna suma (z 7 launchy na 2); attention dla GQA składa głowy zapytań dzielące głowę KV w wymiar wierszy matmul, bez rozszerzania K i V. Komentarz: „the CPU spends ~41 ms of a 53 ms token merely submitting work on Qwen3.8-27B”.

**Efekt.**
- [`f11d6da2c8e1`](https://github.com/lucasjinreal/Crane/commit/f11d6da2c8e11c32d2cccd9873b0fa641ecbbf83) (RX 7800 XT, Qwen3.5-2B-Q8_0), czas zlecania na token: `Qwen35RmsNorm` „6.24 -> 0.19 ms/token”, L2 norm ze stałymi bramek „6.02 -> 0.64 ms/token”, `RmsNormGated` „2.22 -> 0.38 ms/token”.
- Ten sam commit: „Submission time 21.8 -> 6.9 ms/token; decode is now GPU-bound”, „decode 35.7 -> 63.0 t/s at depth 0, 31.7 -> 55.6 at 2048, 28.8 -> 49.2 at 4096; prefill 2257 -> 2726 t/s”.
- PR [#83](https://github.com/lucasjinreal/Crane/pull/83) porównuje cztery rundy z ollamą na tych samych wagach: dekodowanie przy głębokości 0 „16.28 | 27.61 | 35.71 | 59.64 | 105.73” (ostatnia kolumna: ollama), prefill „183 | 1571 | 2347 | 2664 | 5958”.
- PR [#100](https://github.com/lucasjinreal/Crane/pull/100) (RTX 3090, Qwen3.8-27B Q4_K_M): prefill 512 tokenów „583” t/s w Crane wobec „346” w ollamie i „318” w LM Studio; liczby obejmują cały stan PR, nie tylko [`111ca2149029`](https://github.com/lucasjinreal/Crane/commit/111ca214902968da2077e4d98273cb77a2210cfb).

**Koszty i ograniczenia.**
- Później [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38) ([T5](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli)) przywrócił dla F16 i BF16 osobne ścieżki z zaokrągleniami jak w PyTorch. Szybka ścieżka `rms_norm` została dla F32, czyli dla CPU.
- Interpretacja: `RmsNormGated` po [`f11d6da2c8e1`](https://github.com/lucasjinreal/Crane/commit/f11d6da2c8e11c32d2cccd9873b0fa641ecbbf83) liczył `silu(z)` w typie aktywacji, a nie w F32, więc w F16 i BF16 zaokrąglał inaczej; testy `tests/qwen3_5_norms.rs` porównują nową i starą formułę na CPU i na urządzeniu.

**Jak przenieść do innych silników.** Najpierw zmierzyć stosunek czasu zlecania do czasu ściany. Jeśli zlecanie dominuje, szukać łańcuchów elementwise i normalizacji, które da się zastąpić jednym istniejącym operatorem (tożsamość L2 → RMSNorm działa w każdym frameworku z RMSNorm), oraz stałych liczonych z wag w każdym kroku. Dotyczy silników GPU z dynamicznym grafem; silnik z grafem budowanym raz (ggml, CUDA Graphs) płaci za to mniej.

**Przydatność dla unpolar.** Brak.
- `src/models/models.h` w b12110 ma `build_gdn_l2_norm`: `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))`, czyli tę samą tożsamość (odnośnik w kodzie do PR 28068 llama.cpp).
- `ssm_a` w GGUF jest już `-exp(A_log)`; `qwen35.cpp` mnoży przez nie wprost („-A_log.exp() * softplus”). Crane nadział się na to w [`e2c0226f3c56`](https://github.com/lucasjinreal/Crane/commit/e2c0226f3c5664b713fae8861454a90592ccc82d), gdzie loader GGUF liczył `-exp` drugi raz, co psuło długie prompty.
- Backend CPU ggml fuzuje `RMS_NORM + MUL` (`ggml_cpu_try_fuse_ops`), a graf jest budowany raz na ubatch, więc koszt zlecania z Crane nie istnieje na iOS.

### T4. Fuzja etapów dekodowania GDN i CUDA Graphs

![T4: Fuzja etapów dekodowania GDN i CUDA Graphs](lucasjinreal--crane/t4.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`7020d563ea91`](https://github.com/lucasjinreal/Crane/commit/7020d563ea91bf751444d5ecdf361dc4da8d76f3) fuzja etapów dekodowania BF16, [`8fb9f5c49a5b`](https://github.com/lucasjinreal/Crane/commit/8fb9f5c49a5beb0999684e857692c2d58e692d69) zgodność z prefillem FLA (merge [`3c32fbdd2906`](https://github.com/lucasjinreal/Crane/commit/3c32fbdd2906ddcd4b87252fea744adaf386f7ee)); [`73cfd5e170ee`](https://github.com/lucasjinreal/Crane/commit/73cfd5e170ee21471ae276f58f267a7e6e5d617e) i [`d1a6b6deddd2`](https://github.com/lucasjinreal/Crane/commit/d1a6b6deddd2aad195a674af4eb61bd87b292f63) wersje F32 dla GGUF (merge [`a70955d5901b`](https://github.com/lucasjinreal/Crane/commit/a70955d5901b98159b2f377c76fe6105f04dc681)); [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f) mechanizm `GraphPlan`, [`95ed2457ac1c`](https://github.com/lucasjinreal/Crane/commit/95ed2457ac1c6203945ccff747df9d458e6ddb9f) CUDA Graphs dla ciągów warstw GDN, [`57b75c3fcb39`](https://github.com/lucasjinreal/Crane/commit/57b75c3fcb39f35f7b2b53d10d946e6300bd0680) próba przechwycenia tylko na początku ciągu (merge [`3f593c045d6b`](https://github.com/lucasjinreal/Crane/commit/3f593c045d6b0606697f222ed2ddb3b0d365658f)) |
| PR | [#194](https://github.com/lucasjinreal/Crane/pull/194), [#199](https://github.com/lucasjinreal/Crane/pull/199), [#201](https://github.com/lucasjinreal/Crane/pull/201) |
| unpolar | **brak**: dekodowanie na CUDA; unpolar nic nie generuje |

**Problem.** Po [T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach) i [T3](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35) pojedynczy token Qwen 3.5 nadal przechodził przez warstwę GDN łańcuchem operacji: konwolucja, podział, L2 norm, bramki, zmiana układu, gated norm. Fuzowane kernele działały tylko dla `S > 1`.

**Mechanizm.**
- [`7020d563ea91`](https://github.com/lucasjinreal/Crane/commit/7020d563ea91bf751444d5ecdf361dc4da8d76f3) (z `CRANE_GDN_FUSED=1`, batch 1, BF16, głowa 128, jądro konwolucji 4), krok dekodowania to cztery launche:
  1. `gdn_decode_conv_silu_bf16`: wątek na kanał czyta 3 zapisane próbki i nowy token, liczy konwolucję z SiLU i przesuwa stan;
  2. `gdn_prep_bf16`: podział Q, K, V, L2 norm, `1/√K`, β, g;
  3. rekurencja z [T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach);
  4. `gdn_post_norm_bf16`.
- [`d1a6b6deddd2`](https://github.com/lucasjinreal/Crane/commit/d1a6b6deddd2aad195a674af4eb61bd87b292f63): te same kernele jako szablony dla `float` i `__nv_bfloat16` (`gdn_act.cuh`), bo GGUF na CUDA dekoduje w F32 („candle's quantized matvec only takes F32”); w F32 „every bf16 rounding point becomes a no-op”.
- CUDA Graphs ([`95ed2457ac1c`](https://github.com/lucasjinreal/Crane/commit/95ed2457ac1c6203945ccff747df9d458e6ddb9f), `ops/cuda_graph.rs::GraphPlan`, `model.rs::replay_gdn_run`, `CRANE_QWEN35_CUDA_GRAPH=1`):
  - jeden graf na każdy maksymalny ciąg warstw GDN między warstwami attention (w Qwen3.5-0.8B 6 ciągów po 3 warstwy);
  - wejścia (`xs` i stany każdej warstwy) kopiowane do buforów należących do planu, dwa przebiegi rozgrzewające, przechwycenie, potem tylko `replay`;
  - warstwy attention zostają poza grafem (interpretacja: ich KV cache rośnie co token, a graf ma stały kształt);
  - powrót do trybu eager przy prefillu, batch > 1, profilerze, oczekującym punkcie kontrolnym speculative decoding albo nieudanym przechwyceniu.

**Efekt.** Wszystko na RTX 2000 Ada Laptop, Qwen3.5-0.8B:
- PR [#194](https://github.com/lucasjinreal/Crane/pull/194) (BF16): „median end-to-end output speed of 62.4 → 89.4 tok/s”, „Nsight launches fell from 1,235 to 659 per token, and all output text matched”.
- PR [#199](https://github.com/lucasjinreal/Crane/pull/199) (GGUF): Q8_0 „76.6 -> 99.1 (+29.7%)”, Q4_K_M „81.2 -> 107.5 (+30.2%)”, launche na token „881 -> 647” i „917 -> 683”.
- PR [#201](https://github.com/lucasjinreal/Crane/pull/201) (z `CRANE_GDN_FUSED=1` w obu trybach): Q8_0 „128.4 -> 137.5 (+8.2%)”, Q4_K_M „132.2 -> 157.8 (+18.8%)”, BF16 „89.1 -> 90.7 (+2.2%)”; launche „647 -> 293”, „683 -> 293”, „659 -> 359”. Autor: „The gain tracks how idle the GPU was before: BF16 reads the most weight bytes per token, so it was already busy most of the time and gains least”.

**Koszty i ograniczenia.**
- Obie ścieżki są opcjonalne (zmienne środowiskowe) i działają tylko na CUDA.
- `replay` dodaje „84 device-to-device copies per token” (7 wejść i 7 wyjść na ciąg).
- Przechwycenie musi być na wątku, który żyje dłużej niż model, bo cache parametrów Candle jest per wątek.
- Zgodność: PR [#201](https://github.com/lucasjinreal/Crane/pull/201): „hidden, logits and every conv/recurrent state match eager bit for bit”; PR [#199](https://github.com/lucasjinreal/Crane/pull/199): dekodowanie bitowo zgodne do pierwszej różnicy zaokrąglenia w attention, potem „about 3% hidden rel-L2”, ale „The greedy token matches on 256/256 steps”.

**Jak przenieść do innych silników.** Silnik GPU z dynamicznym grafem, który dekoduje po jednym tokenie: (1) zfuzować etapy warstwy recurrent w kilka kerneli, (2) przechwycić ciągi warstw o stałym kształcie (warstwy recurrent, nie attention) do CUDA Graphs, z buforami wejść i wyjść należącymi do planu. Zysk jest największy przy małych modelach i niskiej precyzji wag, gdzie GPU najczęściej czeka na CPU.

**Przydatność dla unpolar.** Brak. Obie techniki dotyczą dekodowania kolejnych tokenów na CUDA. unpolar wykonuje jeden forward pass na prompt i nie generuje; iOS liczy na CPU, Mac na Metal.

### T5. Zgodność numeryczna z PyTorch i FLA wewnątrz fuzowanych kerneli

![T5: Zgodność numeryczna z PyTorch i FLA wewnątrz fuzowanych kerneli](lucasjinreal--crane/t5.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38) zgodność z grafem HF Transformers w BF16, [`d374baddb4fa`](https://github.com/lucasjinreal/Crane/commit/d374baddb4fa417215f2082d4c6c476cdb79b02b) adapter FlashAttention-2 `flash_split` i LayerNorm Welforda, [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f) drugi cel (FLA, causal-conv1d, FA2) i fuzowane kernele „ordered”, [`e30d3caba944`](https://github.com/lucasjinreal/Crane/commit/e30d3caba94403c4767bbf09f310ba2c095d9f51) cel FLA domyślnie, [`8fb9f5c49a5b`](https://github.com/lucasjinreal/Crane/commit/8fb9f5c49a5beb0999684e857692c2d58e692d69) poprawka zaokrągleń L2 norm w dekodowaniu |
| PR | Brak (commity bezpośrednio na `main`), poza [#194](https://github.com/lucasjinreal/Crane/pull/194) |
| unpolar | **brak**: kernele CUDA BF16; unpolar liczy Q8_0 na CPU i mierzy dryf względem własnej referencji |

**Problem.** Wyniki Qwen 3.5 w BF16 z Crane różniły się od PyTorch, bo Candle zaokrągla w innych miejscach niż autocast PyTorch, FLA i FlashAttention-2. Pierwsza wersja zgodności ([`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38)) odtwarzała zaokrąglenia łańcuchami rzutowań (BF16 → F32 → BF16 wokół każdej normalizacji, SDPA w F32, SwiGLU w czterech launchach), czyli kupowała zgodność szybkością.

**Mechanizm.**
- [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38): `rms_norm_f32_ordered` z czterema akumulatorami i jawnymi `__fmul_rn`/`__fadd_rn`, żeby kompilator nie łączył ich w FMA; przesunięcie `+1` w skali liczone w F32 („Folding in BF16 changes the learned scale by a full low-precision ULP”); prefiks `cumsum` kernelem Sklansky'ego w kolejności PyTorch; konwolucja akumulowana w F32 i zaokrąglana raz („Rounding every product and partial sum changes the recurrent state throughout the entire prompt”); biased linear przez cuBLASLt z biasem w epilogu.
- [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f): drugi cel, „current Transformers” z kernelami FLA, causal-conv1d i FA2 (`fla_numerics`): FMA w konwolucji, szybki SiLU, bramki w domenie `exp2`, TF32 przy łączeniu bloków odwrotności. Te same punkty zaokrągleń przeniesione do fuzowanych kerneli `rms_norm_bf16_ordered` i `swiglu_bf16_ordered`: „F32 intermediates with BF16/F16 IO preserve the ordered normalization graph while eliminating materialized cast tensors”.
- `flash_split` ([`d374baddb4fa`](https://github.com/lucasjinreal/Crane/commit/d374baddb4fa417215f2082d4c6c476cdb79b02b)): adapter wywołujący szablony FlashAttention-2 z nagłówków `candle-flash-attn` 0.11.0, ze split-KV i heurystyką liczby podziałów z FA2 v2.6.3, żeby kolejność redukcji była jak w PyTorch.

**Efekt.** Liczbą jest tylko temat [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f): „2x speed improvement”, bez sprzętu, modelu i bazy. Interpretacja: najpewniej względem łańcucha rzutowań z [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38). Testy: ścieżka FLA wobec przenośnej `< 0.05` dla wyjścia i `< 0.01` dla stanu; PR [#194](https://github.com/lucasjinreal/Crane/pull/194) „integrate FLA-prefilled decode with exact parity”.

**Koszty i ograniczenia.**
- Zgodność zależy od tego, którą referencję się wybierze: przenośny graf Torch i graf FLA różnią się między sobą bardziej, niż Crane różni się od każdego z nich.
- Wymaga kontroli kompilatora (`__fmul_rn`, `#define UNFUSE_FMA`), a każda fuzja musi zachować te same punkty zaokrągleń.
- `flash_split` i ścieżka FA dla tekstu nie mają wywołań w Crane (interpretacja: dla zewnętrznych użytkowników biblioteki).

**Jak przenieść do innych silników.** Jeśli silnik ma się zgadzać z referencją co do bitu, punkty zaokrągleń trzeba traktować jak specyfikację: wypisać je dla referencji, a potem zaimplementować wewnątrz fuzowanych kerneli z F32 w środku i niską precyzją tylko na wejściu i wyjściu. Rzutowania jako osobne operacje kosztują pamięć i launche.

**Przydatność dla unpolar.** Brak. To kernele CUDA dla BF16. unpolar liczy Q8_0 na CPU (iOS) i Metal (Mac), a budżet 0,01 mierzy względem własnej referencji, nie PyTorch. Ogólna lekcja zgadza się z doświadczeniem unpolar: kolejność sumowania (np. `n_ubatch` 64 wobec 128 przesuwa odczyty o 1,781e-03) jest częścią budżetu numerycznego.

### T6. Prefill modelu w porcjach z ograniczoną macierzą wyników attention

![T6: Prefill modelu w porcjach z ograniczoną macierzą wyników attention](lucasjinreal--crane/t6.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`cb789d2e6be8`](https://github.com/lucasjinreal/Crane/commit/cb789d2e6be86f3fd85106dc81b6af00aceaa6d6) wprowadzenie, [`76ddc4de84d0`](https://github.com/lucasjinreal/Crane/commit/76ddc4de84d01ce2afd18ae6c6e1f6d66cdac6c5) pomiary w README (merge [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e)), [`e7df170b47b0`](https://github.com/lucasjinreal/Crane/commit/e7df170b47b0c60de20790179d370681268cd574) porcje 2048 w silniku serwera (merge [`2b851e2a8829`](https://github.com/lucasjinreal/Crane/commit/2b851e2a88295515010ffec2c30a94b09062263f)), [`05a85111d29d`](https://github.com/lucasjinreal/Crane/commit/05a85111d29dd74667de74bc6c4005e0ec077c13) domyślna porcja 2048, [`f28dc1113a3f`](https://github.com/lucasjinreal/Crane/commit/f28dc1113a3f59b82471e9c96b0519248f35ff77) wyrównanie porcji modelu i serwera |
| PR | [#83](https://github.com/lucasjinreal/Crane/pull/83), [#89](https://github.com/lucasjinreal/Crane/pull/89), [#169](https://github.com/lucasjinreal/Crane/pull/169) |
| unpolar | **brak**: llama.cpp już dzieli prefill na ubatche (`n_ubatch` 64 lub 128 na iOS), a prompty mają do ok. 1 000 tokenów |

**Problem.** Opis [`cb789d2e6be8`](https://github.com/lucasjinreal/Crane/commit/cb789d2e6be86f3fd85106dc81b6af00aceaa6d6): „A single pass over the whole prompt makes the full-attention layers materialise a `[B, heads, S, S]` score matrix, so peak VRAM grew with S²”. Zgłoszenie #88 opisywało śmieci na wyjściu przy promptach powyżej 8 tysięcy tokenów.

**Mechanizm.**
- `prefill.rs::forward_inner`: prompt dłuższy niż `CRANE_PREFILL_CHUNK` (najpierw 512, od [`05a85111d29d`](https://github.com/lucasjinreal/Crane/commit/05a85111d29dd74667de74bc6c4005e0ec077c13) 2048) idzie porcjami przez `forward_layers(ids[offset..], start_pos + offset)`.
- Stan przechodzi między porcjami przez KV cache, stany konwolucji i rekurencji GDN oraz wycinek tablic RoPE z absolutnymi pozycjami.
- Maska przyczynowa ma dokładnie `[seq_q, start_pos + seq_q]`; poprzednia wersja budowała `total × total`, co „both reintroduces the quadratic allocation chunking exists to avoid and silently drops `start_pos`”.
- Z każdej porcji zostaje tylko ostatnia pozycja, skopiowana („a view would keep the whole chunk's hidden states alive across the next chunk's forward pass”).
- Warunek wstępny: konwolucja musi kontynuować z zapisanego stanu ([`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51)), bo wariant z dopełnianiem zerami „is exactly what makes chunked prefill silently wrong”.

**Efekt.** README z [`76ddc4de84d0`](https://github.com/lucasjinreal/Crane/commit/76ddc4de84d01ce2afd18ae6c6e1f6d66cdac6c5) (RX 7800 XT 16 GB, Qwen3.5-2B-Q8_0), szczyt VRAM i prefill bez porcji wobec porcji 512:
- 4 165 tokenów: „8.02 GiB · 2249 t/s” wobec „6.95 GiB · 2257 t/s”;
- 8 253: „11.51 GiB · 2177 t/s” wobec „8.91 GiB · 2212 t/s”;
- 12 341: „15.95 GiB (99.8%) · 1423 t/s” wobec „11.58 GiB · 2139 t/s”;
- 16 429: „out of memory” wobec „completes · 1979 t/s”.
Większa porcja oszczędza dekwantyzację wag: „Ornith-1.5-35B-A3B on an Arc Pro B70 prefills 8.7k tokens 1.7x faster in 2048-token chunks than in 512-token ones” (komentarz w `prefill.rs` z [`05a85111d29d`](https://github.com/lucasjinreal/Crane/commit/05a85111d29dd74667de74bc6c4005e0ec077c13)).

**Koszty i ograniczenia.** Więcej przebiegów przez model (każdy dekwantyzuje wagi na GPU); szczyt pamięci attention liniowy, ale macierz `[porcja, kontekst]` nadal istnieje: „a fused (flash-style) attention kernel is what would remove the score matrix altogether”.

**Jak przenieść do innych silników.** Każdy silnik z pełnym attention i jednym przebiegiem prefillu powinien mieć porcje z poprawnym offsetem pozycji i maską o szerokości kontekstu. Wielkość porcji to kompromis: mniejsza ogranicza pamięć, większa amortyzuje koszt przebiegu przez wagi.

**Przydatność dla unpolar.** Brak. llama.cpp dzieli batch na ubatche od dawna; unpolar ustawia `n_ubatch` 64 lub 128 na iOS i 512 na Macu, a najdłuższy prompt ma ok. 957 tokenów. Ta technika już działa w unpolar w lepszej formie.

### T7. Ponowne użycie stanu modelu hybrydowego przy przedłużonym prompcie

![T7: Ponowne użycie stanu modelu hybrydowego przy przedłużonym prompcie](lucasjinreal--crane/t7.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`f28dc1113a3f`](https://github.com/lucasjinreal/Crane/commit/f28dc1113a3f59b82471e9c96b0519248f35ff77) wprowadzenie (merge [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5)) |
| PR | [#132](https://github.com/lucasjinreal/Crane/pull/132) (commit przyszedł z gałęzią SYCL) |
| unpolar | **brak**: w obrębie elementu unpolar już kopiuje stan (`llama_memory_seq_cp`); migawka między elementami to ok. 20 MB stanu F32 przy marginesie 11,1 MB |

**Problem.** Klient agentowy wysyła przy każdej turze całą rozmowę od nowa. Opis: „An agentic client replaying a growing conversation hits this on every turn after the first”. Dla Qwen 3.5 nie da się po prostu przyciąć cache do wspólnego prefiksu, bo stan GDN streszcza wszystko, co do tej pory weszło.

**Mechanizm.**
- Silnik trzyma jedną migawkę `PrefixCache { tokens, snapshot, bytes }`.
- Trafienie wymaga dokładnego prefiksu: zapisane tokeny są ściśle krótsze od nowego promptu i równe jego początkowi. Komentarz: „the hybrid GDN layers carry a recurrent state summarising everything fed so far, so it resumes only at the position it actually reached — unlike an attention KV cache there is no truncating it back to an arbitrary shorter prefix”.
- Migawka (`Qwen3_5TextModel::snapshot_state`): klony tensorów stanu każdej warstwy GDN (zwiększenie licznika referencji; rekurencja przypisuje nowe tensory, nie pisze w miejscu, więc stare zostają nietknięte) i poziom wypełnienia KV każdej warstwy attention. Przywrócenie: klony wracają, a KV jest przycinany `KvCache::truncate(len)`.
- Migawka powstaje o jeden token przed końcem promptu: „BPE re-tokenizes across the generation-prompt join and the last token is not the token at that index next turn”. Prefill liczy `prompt_len − 1` tokenów, robi migawkę, a ostatni token idzie osobnym przebiegiem.
- Zapisywany jest tylko prompt poprzedniego żądania, bez odpowiedzi, bo szablon czatu i tak przepisuje turę asystenta.
- `CRANE_PREFIX_CACHE=0` wyłącza mechanizm.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Jedna migawka: dwóch klientów na zmianę wypiera się nawzajem (interpretacja). Migawka trzyma dodatkową kopię stanu GDN i KV zakończonego żądania. Każda zmiana w historii rozmowy daje pełny prefill.

**Jak przenieść do innych silników.** Silnik z warstwami recurrent (Mamba, GDN, RWKV) może cache'ować prefiksy tylko w punktach, w których zapisano stan. Najtańszy punkt to granica poprzedniego promptu minus jeden token. W silniku, w którym stan jest aktualizowany w miejscu, migawka wymaga osobnej kopii (osobnej sekwencji).

**Przydatność dla unpolar.** Brak.
- W obrębie elementu unpolar robi to samo: stan elementu jest liczony raz i kopiowany dla pytania (`llama_memory_seq_cp`).
- Między elementami wspólny jest tylko szablon z system promptem i nagłówkiem `State:`, czyli 37 tokenów.
- W llama.cpp stan recurrent jest aktualizowany w miejscu, więc migawka wymaga trzeciej sekwencji. Interpretacja: 40,4 MB stanu w budżecie iOS przypada na dwie sekwencje, czyli ok. 20 MB na sekwencję, przy marginesie 11,1 MB.
- Zapisany stan sekwencji na iOS jest wykluczony (PERF-08).

### T8. Skwantyzowana tablica embeddingów i tied lm_head na tym samym buforze

![T8: Skwantyzowana tablica embeddingów i tied lm_head na tym samym buforze](lucasjinreal--crane/t8.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`4aed9053dbc6`](https://github.com/lucasjinreal/Crane/commit/4aed9053dbc6781d46896ddfc8a7a67a1f65f9ad) wprowadzenie (merge [`3354ffe8557f`](https://github.com/lucasjinreal/Crane/commit/3354ffe8557f9fc1d436cad8485b48ea985975db)), [`111ca2149029`](https://github.com/lucasjinreal/Crane/commit/111ca214902968da2077e4d98273cb77a2210cfb) poprawka typu dla gęstego tied `lm_head`, [`6712ffc27222`](https://github.com/lucasjinreal/Crane/commit/6712ffc272220d26dfd846b3c586b0ccc059aaf3) Qwen3 i Hunyuan, cofnięte razem z `mmap` przez [`3cd4cbded179`](https://github.com/lucasjinreal/Crane/commit/3cd4cbded179d56bc41fa1d603e0b75b1f9bf3af) (merge [`dcbefc4de4ee`](https://github.com/lucasjinreal/Crane/commit/dcbefc4de4ee3a79a27ef2b8643825bd7e63ad44)), [`371c472f7de5`](https://github.com/lucasjinreal/Crane/commit/371c472f7de56039fe2394b70ecde7d7b4b13c08) ponowne wprowadzenie (merge [`e18aabb0f586`](https://github.com/lucasjinreal/Crane/commit/e18aabb0f5864b48707a37152f0230af3e607bbb)), [`25444056123d`](https://github.com/lucasjinreal/Crane/commit/25444056123d584b17e8231e90f35105a0e6604b) Gemma 4 na ROCm (merge [`a3753e760c7c`](https://github.com/lucasjinreal/Crane/commit/a3753e760c7c8f43414d6c0a6b5df57023c8d682)) |
| PR | [#100](https://github.com/lucasjinreal/Crane/pull/100), [#123](https://github.com/lucasjinreal/Crane/pull/123), [#125](https://github.com/lucasjinreal/Crane/pull/125), [#126](https://github.com/lucasjinreal/Crane/pull/126) |
| unpolar | **brak**: llama.cpp trzyma `token_embd` w Q8_0 w zmapowanym pliku, pobiera wiersze `ggml_get_rows` i używa go jako `output`, gdy osobnego tensora brak |

**Problem.** Loader GGUF dekwantyzował całą tablicę embeddingów przy ładowaniu. Komentarz w `embedding.rs`: „modern Qwen checkpoints carry a 248320-row table: on Qwen 3.8-27B it is 0.67 GiB of `Q4_K` on disk and **2.37 GiB** once expanded to BF16 — more than the KV cache, spent entirely on rows that are never read”.

**Mechanizm.**
- `EmbeddingLayer::{Dense, Quantized, Ternary}` w `models/modules/embedding.rs`.
- `from_qtensor` zostawia tablicę w formacie GGUF, jeśli jednowierszowa próba `weight.embedding(&zeros(1))` się uda; inaczej dekwantyzuje całość przy ładowaniu (zamiast błędu przy pierwszym tokenie).
- `forward` dekoduje tylko pobrane wiersze (`QTensor::embedding`: kernele `get_rows_*` na CUDA i Metal, dekoder bloków na CPU), wynik w F32, potem rzutowanie.
- `tied_output()` zwraca `QMatMul::from_arc(weight.clone())`, czyli ten sam bufor: „no second copy, which is the other half of the memory saving on tied models”.
- `CRANE_EMBED_DENSE=1` przywraca starą ścieżkę.

**Efekt.**
- README z [`4aed9053dbc6`](https://github.com/lucasjinreal/Crane/commit/4aed9053dbc6781d46896ddfc8a7a67a1f65f9ad): „**1772 MiB saved** on Qwen 3.8-27B Q4_K_M (peak 22007 → 20235 MiB), bit-exact on untied checkpoints (prefill logits cosine `1.000000000`). Qwen 3.8-27B Q4_K_M runs text-only on a single 24 GB RTX 3090”.
- [`25444056123d`](https://github.com/lucasjinreal/Crane/commit/25444056123d584b17e8231e90f35105a0e6604b): tablica `per_layer_token_embd` Gemmy 4 „inflated … to ~9.4GB dense, exhausting a 16GB ROCm card partway through loading”; po zmianie model się ładuje.

**Koszty i ograniczenia.** Dla tied checkpointów `lm_head` staje się `QMatMul` z kwantyzacją aktywacji, więc logity przesuwają się „by a hair and greedy decoding can flip a near-tie”; test dla Qwen3.5-0.8B Q8_0 wymaga kosinusa logitów `> 0.9999`. Dla untied wynik jest bitowo identyczny.

**Jak przenieść do innych silników.** Każdy silnik GGUF powinien trzymać tablicę embeddingów w formacie pliku i dekwantyzować tylko pobrane wiersze; tied `lm_head` powinien czytać ten sam bufor. Przy dużych słownikach (150–250 tysięcy wierszy) to często największa pojedyncza oszczędność pamięci po samych wagach.

**Przydatność dla unpolar.** Brak. llama.cpp robi to od dawna:
- `qwen35.cpp` tworzy `tok_embd` w typie z pliku, a `build_inp_embd` pobiera wiersze przez `ggml_get_rows`;
- komentarz „if output is NULL, init from the input tok embed” oznacza ten sam tensor dla `output`;
- wagi są zmapowane, a nie kopiowane.

### T9. KV cache warstw attention z zapasem 256 pozycji i kwantyzacją int8 lub int4

![T9: KV cache warstw attention z zapasem 256 pozycji i kwantyzacją int8 lub int4](lucasjinreal--crane/t9.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`16c7b2747568`](https://github.com/lucasjinreal/Crane/commit/16c7b27475682433c364944d26f2aef49055a9d0) prealokacja w Hunyuan (merge [`391d31ea8a0a`](https://github.com/lucasjinreal/Crane/commit/391d31ea8a0a2d372fa4642caf6f0e4c94ed225d)), [`f34d66ee7565`](https://github.com/lucasjinreal/Crane/commit/f34d66ee756560113ebdbd719f419d2dbe77842f) w Qwen3 (merge [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029)), [`1863cbe61f9c`](https://github.com/lucasjinreal/Crane/commit/1863cbe61f9c342d75a7b5a094dc6eed5184bfb1) stały zapas 256 zamiast podwajania (merge [`179fec899212`](https://github.com/lucasjinreal/Crane/commit/179fec899212054328f6eb39a77923306a3a49f8)), [`0f99c153d8fe`](https://github.com/lucasjinreal/Crane/commit/0f99c153d8fe26525948db392dda63c362f37848) wspólny moduł i GQA bez rozszerzania K i V (merge [`3cf57298337c`](https://github.com/lucasjinreal/Crane/commit/3cf57298337c021aa75a434bd43bf83a993753ca)), [`3670c2a5578b`](https://github.com/lucasjinreal/Crane/commit/3670c2a5578b6ca74348689c4337169a802aa6f4) KV int8 i int4 (merge [`86cc5350f792`](https://github.com/lucasjinreal/Crane/commit/86cc5350f7921d0e3f6a2d792cd95ef6e9b6b206)) |
| PR | [#17](https://github.com/lucasjinreal/Crane/pull/17), [#18](https://github.com/lucasjinreal/Crane/pull/18), [#19](https://github.com/lucasjinreal/Crane/pull/19), [#37](https://github.com/lucasjinreal/Crane/pull/37), [#53](https://github.com/lucasjinreal/Crane/pull/53) |
| unpolar | **częściowa**: KV w 6 warstwach attention to 12,6 MB; 8 bitów zdjęłoby ok. 5,5 MB, ale llama.cpp ma na to natywny typ `q8_0`, a dryf musi zmieścić się w 0,01 |

**Problem.** Pierwsze modele powiększały KV cache przez `Tensor::cat` w każdym kroku dekodowania: „grew its KV cache via Tensor::cat (O(cache_len) copy per decode step)” ([`0f99c153d8fe`](https://github.com/lucasjinreal/Crane/commit/0f99c153d8fe26525948db392dda63c362f37848)). Przy długim kontekście KV warstw attention dominuje nad stałym stanem GDN.

**Mechanizm.**
- Prealokacja (`models/modules/kv_cache.rs`): na warstwę bufory `[batch, głowy KV, seq + ROOM, head_dim]`, nowe tokeny zapisywane w miejscu przez `slice_set`, attention dostaje widok `narrow`. Przy przepełnieniu nowy bufor `total + ROOM`.
- [`1863cbe61f9c`](https://github.com/lucasjinreal/Crane/commit/1863cbe61f9c342d75a7b5a094dc6eed5184bfb1): `ROOM = 256` zamiast podwajania pojemności („fixed small room — avoids 2x over-allocation”).
- [`0f99c153d8fe`](https://github.com/lucasjinreal/Crane/commit/0f99c153d8fe26525948db392dda63c362f37848): przy dekodowaniu z GQA zapytanie jest przekształcane w `[B, głowy KV, n_rep, D]`, więc K i V nie są powielane `repeat_kv`.
- Kwantyzacja ([`3670c2a5578b`](https://github.com/lucasjinreal/Crane/commit/3670c2a5578b6ca74348689c4337169a802aa6f4), `models/qwen3_5/kv_cache.rs`, `CRANE_KV_QUANT=int8|int4`): na token i głowę skala `amax / qmax`, kody jako `u8`, int4 po dwa w bajcie, skale F32 `[B, H, S, 1]`.
- Przy każdym `append` cały zapisany zakres jest dekwantyzowany do typu obliczeń: „Read dequantizes the whole filled cache each step — trading decode bandwidth for the memory win”. Kernela z dekwantyzacją w attention nie ma w HEAD.

**Efekt.** PR [#37](https://github.com/lucasjinreal/Crane/pull/37) (architektura Qwen3.5-0.8B, 4K tokenów, wyliczone funkcją `attn_cache_bytes()`, a nie zmierzone): „fp16 / bf16 ~112 MiB 1.0×”, „int8 (per-token) ~63 MiB ~0.56×”, „int4 (nibble-packed) ~35 MiB ~0.31×”. Commit: „this is what lets a single Ornith-9B instance hold its full 262K-token window locally on a 24 GB GPU”. Pomiaru dokładności dla int8 i int4 nie ma.

**Koszty i ograniczenia.**
- Dekwantyzacja całego cache co krok kosztuje czas proporcjonalny do kontekstu i tymczasowy bufor w pełnej precyzji.
- Zapas 256 pozycji to najwyżej 256 pustych pozycji na warstwę; realokacja kopiuje cały cache co 256 tokenów.

**Jak przenieść do innych silników.** Prealokacja z zapisem w miejscu to podstawa każdego KV cache. Kwantyzacja KV na token i głowę jest prosta i działa na każdym backendzie, ale opłaca się tylko z kernelem attention, który czyta kody wprost; bez tego oszczędza pamięć kosztem czasu.

**Przydatność dla unpolar.** Częściowa.
- KV cache w budżecie iOS to 12,6 MB, bo cache mają tylko 6 warstw attention. 8 bitów na wartość (z kodami i skalami) daje ok. 0,53–0,56 rozmiaru F16, czyli ok. 5,5–5,9 MB marginesu przy dzisiejszych 11,1 MB.
- Kodu Crane nie ma po co przenosić: llama.cpp ma natywne typy K i V (`type_k`, `type_v` = `q8_0`) z attention czytającym je wprost, bez dekwantyzacji całości co krok.
- Prealokacja jest w llama.cpp od zawsze; zysk z braku zerowania opisuje [T5 w raporcie crabml](crabml--crabml.md#t5-kv-cache-prealokowany-bez-zerowania-pamięci).
- Następny krok, wspólny z [T5 w raporcie ChatLLM.cpp](foldl--chatllm.cpp.md#t5-wybór-typu-kv-cache-i-kwantyzacja-samego-k): w `BasalRuntime` ustawić `type_k = GGML_TYPE_Q8_0` (a potem także `type_v`, co wymaga flash attention), zmierzyć szczyt `phys_footprint` i odczyty względem referencji w granicy 0,01 na iPhonie Air.

### T10. mmap pliku GGUF jako źródło odczytu wag

![T10: mmap pliku GGUF jako źródło odczytu wag](lucasjinreal--crane/t10.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`0791847d8746`](https://github.com/lucasjinreal/Crane/commit/0791847d874632c750068ceb444924e1975a7f9a) pierwsza wersja, [`3cd4cbded179`](https://github.com/lucasjinreal/Crane/commit/3cd4cbded179d56bc41fa1d603e0b75b1f9bf3af) cofnięcie (oba w merge'u [`dcbefc4de4ee`](https://github.com/lucasjinreal/Crane/commit/dcbefc4de4ee3a79a27ef2b8643825bd7e63ad44)), [`371c472f7de5`](https://github.com/lucasjinreal/Crane/commit/371c472f7de56039fe2394b70ecde7d7b4b13c08) ponowne wprowadzenie (merge [`e18aabb0f586`](https://github.com/lucasjinreal/Crane/commit/e18aabb0f5864b48707a37152f0230af3e607bbb)), [`5f44ef92178b`](https://github.com/lucasjinreal/Crane/commit/5f44ef92178b7d2e3680c7dc2032315e45534790) tablica PLE czytana wprost z mapowania (merge [`496e01ec8be4`](https://github.com/lucasjinreal/Crane/commit/496e01ec8be4465048c9dfcc18f3b500a065952e)) |
| PR | [#123](https://github.com/lucasjinreal/Crane/pull/123), [#125](https://github.com/lucasjinreal/Crane/pull/125), [#126](https://github.com/lucasjinreal/Crane/pull/126), [#165](https://github.com/lucasjinreal/Crane/pull/165) |
| unpolar | **brak**: Crane kopiuje tensory z mapowania; unpolar już używa wag w miejscu (zmapowane wagi to 1,0 MB budżetu iOS) |

**Problem.** Loader GGUF czytał każdy tensor przez `seek` i `read_exact` z pliku.

**Mechanizm.**
- `quantized/gguf_file.rs::mmap_gguf_file`: `memmap2::Mmap::map` (tylko do odczytu, `MAP_SHARED`, bez `MAP_POPULATE` i `madvise`), potem `Cursor` nad mapowaniem jako źródło `Read + Seek` dla parsera Candle.
- Candle 0.11.1 w `TensorInfo::read` alokuje `vec![0u8; size]` i kopiuje do niego bajty tensora, a `ggml_file::from_raw_data` kopiuje je drugi raz do `Vec<Block>` na CPU albo do bufora urządzenia na GPU. Mapowanie jest zmienną lokalną konstruktora modelu i znika po załadowaniu.
- Wyjątek: [`5f44ef92178b`](https://github.com/lucasjinreal/Crane/commit/5f44ef92178b7d2e3680c7dc2032315e45534790) trzyma tablicę `per_layer_token_embd` Qwen4-Exp jako `TableBytes::Mapped(Mmap)` i dekoduje wiersze wprost z mapowania; `CRANE_PLE_RAM=auto|1|0` decyduje, czy skopiować ją do RAM.

**Efekt.** Komentarze autora w PR [#123](https://github.com/lucasjinreal/Crane/pull/123) (bez sprzętu, z gałęzi, która miała też skwantyzowane embeddingi z [T8](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze)):
- „~26% faster load for 532MB/320-tensor, Qwen3.5-0.8B-Q4_K_M.gguf ~0% faster for Qwen3.5-9B-Q4_K_M.gguf, at 9B the CPU-bound dequantization work dominates and the syscall savings vanish into noise”;
- „Total load-to-ready: ~12.4s (previously ~70s) for MoE now”. Interpretacja: ta liczba pochodzi głównie z embeddingów i ekspertów trzymanych w formie skwantyzowanej, bo `mmap` nie zmienia tego, co trafia do pamięci.

**Koszty i ograniczenia.**
- Szczyt pamięci się nie zmienia: wszystkie wagi i tak lądują w pamięci Candle. W czasie ładowania największy tensor jest przez chwilę trzymany dwa razy.
- Obcięcie lub podmiana pliku podczas mapowania kończy proces sygnałem SIGBUS (komentarz `SAFETY`).
- Pierwsza wersja ([#123](https://github.com/lucasjinreal/Crane/pull/123)) została cofnięta ([#125](https://github.com/lucasjinreal/Crane/pull/125)) cztery minuty po merge'u. Przyczyna nie była techniczna: właściciel pytał, dlaczego `mmap_gguf_file` siedzi w `hunyuan_dense`. [#126](https://github.com/lucasjinreal/Crane/pull/126) przeniósł kod do `quantized/gguf_file.rs`.

**Jak przenieść do innych silników.** `mmap` oszczędza pamięć tylko wtedy, gdy tensory wskazują na mapowanie i są używane w miejscu (jak w llama.cpp z `use_mmap`). Jeśli framework zawsze kopiuje dane do własnych buforów, `mmap` skraca tylko ładowanie małych modeli, bo zastępuje wywołania systemowe kopiowaniem w przestrzeni użytkownika. Na zunifikowanej pamięci Apple bufor Metal można utworzyć bez kopii (`newBufferWithBytesNoCopy`) nad wyrównanym mapowaniem; Crane tego nie robi.

**Przydatność dla unpolar.** Brak. unpolar ładuje wagi w trybie `load_mode = MMAP` bez przepakowania (`use_extra_bufts = false`). Zmapowane wagi to 1,0 MB budżetu iOS, czyli robi to lepiej niż Crane.

### T11. Scheduler serwera z wymianą KV, wywłaszczaniem i przeplataniem prefillu

![T11: Scheduler serwera z wymianą KV, wywłaszczaniem i przeplataniem prefillu](lucasjinreal--crane/t11.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`da2c4974dc9e`](https://github.com/lucasjinreal/Crane/commit/da2c4974dc9e5c13377e4aab2cb60e80b7338b4d) continuous batching, [`f34d66ee7565`](https://github.com/lucasjinreal/Crane/commit/f34d66ee756560113ebdbd719f419d2dbe77842f) batched decode w Qwen3 (merge [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029)); [`0ae1b8dda36e`](https://github.com/lucasjinreal/Crane/commit/0ae1b8dda36e6d1bdaedfc99dfa4b4831deda3a7) przeplatanie i [`36263e7d7d5f`](https://github.com/lucasjinreal/Crane/commit/36263e7d7d5f2100e396134bddaa84fe1fdcc692) jego cofnięcie, [`3cbe966587e6`](https://github.com/lucasjinreal/Crane/commit/3cbe966587e6d3c776fd37f92c552ce88e9eabf8) limit pamięci GPU, [`7b773bafe103`](https://github.com/lucasjinreal/Crane/commit/7b773bafe103e17c61fd66962c0b423da5d5327e) wywłaszczanie, [`23c97cd35bd6`](https://github.com/lucasjinreal/Crane/commit/23c97cd35bd6b2808716003ef93533c4d10fcf79) współczynnik 6 (merge [`179fec899212`](https://github.com/lucasjinreal/Crane/commit/179fec899212054328f6eb39a77923306a3a49f8)); [`8a7f64b322bd`](https://github.com/lucasjinreal/Crane/commit/8a7f64b322bdab4474c9d790888cc387de029195) kontrola budżetu w dekodowaniu (merge [`3ff438a7f098`](https://github.com/lucasjinreal/Crane/commit/3ff438a7f098e8c7840738e9c39a5151355a9814)); [`92401f4f1360`](https://github.com/lucasjinreal/Crane/commit/92401f4f1360c77570bd3cc239b0f2aecbc2395d) zachowanie wygenerowanych tokenów (merge [`f28295ec1318`](https://github.com/lucasjinreal/Crane/commit/f28295ec13183bed9dfa803e5a54c383e56b482a)); [`e09e4392e70f`](https://github.com/lucasjinreal/Crane/commit/e09e4392e70f7ed607f59e217c46b77f1e02f1b2) przeplatanie porcji prefillu (merge [`55835189af08`](https://github.com/lucasjinreal/Crane/commit/55835189af0848a180e6ed70313d59272e7c92a1)); [`35bc1b05627d`](https://github.com/lucasjinreal/Crane/commit/35bc1b05627d295f469fc5fcf953246837b43e17) metryki kolejki i TPOT (merge [`81b200d0cd61`](https://github.com/lucasjinreal/Crane/commit/81b200d0cd61eb69cfba4966549d9c5c6786bdc7)); [`268d030ac711`](https://github.com/lucasjinreal/Crane/commit/268d030ac71125c6af3834e906f72139fe46c6d7) kontekst ograniczony do `max_position_embeddings` |
| PR | [#18](https://github.com/lucasjinreal/Crane/pull/18), [#19](https://github.com/lucasjinreal/Crane/pull/19), [#137](https://github.com/lucasjinreal/Crane/pull/137), [#175](https://github.com/lucasjinreal/Crane/pull/175), [#215](https://github.com/lucasjinreal/Crane/pull/215), [#216](https://github.com/lucasjinreal/Crane/pull/216), [#218](https://github.com/lucasjinreal/Crane/pull/218) |
| unpolar | **brak**: jedna sekwencja na `llama_decode`, element po elemencie |

**Problem.** Serwer obsługujący wiele żądań musi zdecydować, czy w danym kroku robić prefill nowego promptu, czy krok dekodowania dla wszystkich działających sekwencji, oraz co zrobić, gdy KV przestaje mieścić się w VRAM.

**Mechanizm.**
- Silnik ([`da2c4974dc9e`](https://github.com/lucasjinreal/Crane/commit/da2c4974dc9e5c13377e4aab2cb60e80b7338b4d)) działa w osobnym wątku. Scheduler FIFO ma dwie kolejki; krok prefillu liczy cały prompt jednej sekwencji, krok dekodowania obejmuje wszystkie działające (domyślnie do 16, `--max-concurrent`).
- Wymiana KV („swap”) to wymiana uchwytów tensorów na GPU: sekwencja trzyma swoje `(K, V)` na warstwę, a model ładuje aktywną. Batched decode dopełnia KV do najdłuższej sekwencji i liczy do 16 rund na krok (`--decode-tokens-per-seq`). Dla jednej sekwencji ścieżka batch jest pomijana.
- Budżet ([`3cbe966587e6`](https://github.com/lucasjinreal/Crane/commit/3cbe966587e6d3c776fd37f92c552ce88e9eabf8), [`23c97cd35bd6`](https://github.com/lucasjinreal/Crane/commit/23c97cd35bd6b2808716003ef93533c4d10fcf79)): `kv_budget = (limit − baseline) / 6`. Komentarz: „`tracked_kv_bytes` only captures live per-sequence KV cache tensors, which is roughly 15-20% of the *real* GPU memory consumed … Empirically the ratio … is 5-8×. We use 6×”.
- Wywłaszczanie ([`7b773bafe103`](https://github.com/lucasjinreal/Crane/commit/7b773bafe103e17c61fd66962c0b423da5d5327e)): ofiarą jest sekwencja z najdłuższym wyjściem („mirrors sglang's retraction strategy”); jej KV znika, a ona wraca na koniec kolejki i liczy prefill od nowa. Do [`92401f4f1360`](https://github.com/lucasjinreal/Crane/commit/92401f4f1360c77570bd3cc239b0f2aecbc2395d) gubiła przy tym wygenerowane tokeny.
- Polityka kroków: [`0ae1b8dda36e`](https://github.com/lucasjinreal/Crane/commit/0ae1b8dda36e6d1bdaedfc99dfa4b4831deda3a7) dodał regułę „po prefillu zawsze dekodowanie”, a 27 minut później [`36263e7d7d5f`](https://github.com/lucasjinreal/Crane/commit/36263e7d7d5f2100e396134bddaa84fe1fdcc692) wrócił do priorytetu prefillu („This maximizes GPU utilization since larger batch decodes are more efficient”). [`e09e4392e70f`](https://github.com/lucasjinreal/Crane/commit/e09e4392e70f7ed607f59e217c46b77f1e02f1b2) wraca do pomysłu na poziomie porcji: prompt dłuższy niż 2048 tokenów robi jedną porcję na krok, a między porcjami idzie krok dekodowania (test: kroki „PDPDPD” dla 5000 tokenów).
- Backendy bez wymiany KV (w tym Qwen 3.5) mają wymuszone `max_concurrent = 1`.

**Efekt.**
- PR [#18](https://github.com/lucasjinreal/Crane/pull/18): „实测单卡4090 CUDA12.4下，`Qwen3-1.7B BF16` 最高吞吐量为 `2500tokens/s`” (zmierzono na jednej RTX 4090 z CUDA 12.4: szczytowa przepustowość Qwen3-1.7B BF16 to 2500 tokenów/s), bez podanej współbieżności.
- PR [#218](https://github.com/lucasjinreal/Crane/pull/218) (Qwen3-0.6B, dwa strumienie dekodują): „8k prompt freeze 4.76 s -> 2.10 s, 6k 3.01 s -> 1.58 s, long-prompt TTFT +13-14%, greedy output identical”.
- PR [#216](https://github.com/lucasjinreal/Crane/pull/216) (Qwen3-0.6B, 8 strumieni, 5 wywłaszczeń): przed poprawką „main streamed 201-393 chunks for evicted requests; with this change all 8 stream exactly 200”.
- PR [#215](https://github.com/lucasjinreal/Crane/pull/215): „Qwen3.5-0.8B with 4 parallel requests gave avg_queue_ms 2264, avg_ttft_ms 2296, avg_tpot_ms 22.3 (~45 tok/s), batch size 1.0”. Interpretacja: metryka pokazuje, że Qwen 3.5 jest obsługiwany szeregowo.

**Koszty i ograniczenia.** Prefill nigdy nie jest batchowany między żądaniami; każdy krok batched decode kopiuje i dopełnia cały KV; współczynnik 6 jest empiryczny; przeplatanie podnosi TTFT długiego promptu o 13–14%, bo między porcje wchodzą 16-rundowe kroki dekodowania.

**Jak przenieść do innych silników.** Dla lokalnego serwera bez paged attention to rozsądny zestaw: wymiana uchwytów KV zamiast kopii, budżet z zapasem na alokator i bufory pośrednie, wywłaszczanie przez ponowne przeliczenie (jak tryb „recompute” w vLLM) z zachowaniem już wysłanych tokenów, porcje prefillu przeplatane z dekodowaniem.

**Przydatność dla unpolar.** Brak. unpolar przetwarza jeden element na raz na szeregowym executorze, z jedną sekwencją na `llama_decode` (`n_seq_max` 2: stan i pytanie).

### T12. Sampling na GPU z odczytem samego indeksu tokenu

![T12: Sampling na GPU z odczytem samego indeksu tokenu](lucasjinreal--crane/t12.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`cfd977f944e4`](https://github.com/lucasjinreal/Crane/commit/cfd977f944e4da0d0d6dcbd239600b2d40263124) kernele `gpu_argmax` i `topk`, [`da2c4974dc9e`](https://github.com/lucasjinreal/Crane/commit/da2c4974dc9e5c13377e4aab2cb60e80b7338b4d) Gumbel-max i top-p przez matmul, [`c875b1c39235`](https://github.com/lucasjinreal/Crane/commit/c875b1c39235d533473d1c60ccbf62b3830ec8e9) fallback na CPU dla dużych słowników (merge [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029)); [`046d87af38d3`](https://github.com/lucasjinreal/Crane/commit/046d87af38d37b6b787af340ee74528dd6e5d14e) ścieżka GPU na ROCm (merge [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e)); [`47c5c2391067`](https://github.com/lucasjinreal/Crane/commit/47c5c23910671344f1fb08289a46b28308e555c8) poprawka dla logitów F32 i ostatnich bloków słownika (merge [`2a39b723813a`](https://github.com/lucasjinreal/Crane/commit/2a39b723813a713f077900389e52ad453b136e4d)); [`9355da298b9f`](https://github.com/lucasjinreal/Crane/commit/9355da298b9f85818d9c89fa664f5d64025f29c8) maski tokenów na GPU w Qwen3-TTS (merge [`1f261eb2daee`](https://github.com/lucasjinreal/Crane/commit/1f261eb2daee210109954c47a403580e2afb4953)) |
| PR | [#18](https://github.com/lucasjinreal/Crane/pull/18), [#21](https://github.com/lucasjinreal/Crane/pull/21), [#83](https://github.com/lucasjinreal/Crane/pull/83), [#198](https://github.com/lucasjinreal/Crane/pull/198) |
| unpolar | **brak**: unpolar nie sampluje; liczy softmax float32 po logitach kodów opcji |

**Problem.** Po każdym tokenie silnik kopiował cały wektor logitów na hosta i tam wybierał token. Przy słowniku Qwen 3.5 (248 320 pozycji) to około 1 MB na token.

**Mechanizm.**
- Greedy bez kar: `gpu_argmax` w dwóch fazach (bloki po 256 wątków liczą maksimum fragmentu, jeden blok redukuje wyniki), na host wraca 4-bajtowy indeks. Komentarz: „replaces 303KB DtoH + CPU argmax with a single scalar (4 bytes) DtoH”.
- Sampling: top-k na GPU (k ≤ 64), w nim top-p przez skumulowaną sumę liczoną mnożeniem przez macierz trójkątną jedynek `[k, k]`, potem Gumbel-max: `argmax(logits/T − log(−log U))`. Bufory pomocnicze cache'owane na k.
- Dla słownika powyżej 65 536 z aktywnym top-p i bez top-k sampling idzie na CPU (`LogitsProcessor`), żeby uniknąć drogiego top-k na GPU.
- [`9355da298b9f`](https://github.com/lucasjinreal/Crane/commit/9355da298b9f85818d9c89fa664f5d64025f29c8): zamiast `to_vec1()`, edycji na hoście i ponownego wysłania, dwie maski addytywne (0 lub −inf) tworzone raz na generację.

**Efekt.** [`046d87af38d3`](https://github.com/lucasjinreal/Crane/commit/046d87af38d37b6b787af340ee74528dd6e5d14e): ścieżka hosta kosztowała „~1 MB and ~24 ms per decoded token at Qwen 3.5's 250K vocabulary” (bez podanego sprzętu); liczby po zmianie brak.

**Koszty i ograniczenia.** Top-p liczone tylko wewnątrz 64 kandydatów (przybliżenie), `top_k > 64` obcinane do 64. Interpretacja: szum Gumbela pochodzi z RNG urządzenia, więc ziarno żądania nie daje powtarzalności. [`47c5c2391067`](https://github.com/lucasjinreal/Crane/commit/47c5c23910671344f1fb08289a46b28308e555c8) naprawił błąd, przez który identyfikatory od 228 928 w górę, w tym `<|im_end|>`, nigdy nie wygrywały: „a partial last warp was dropped”.

**Jak przenieść do innych silników.** Każdy silnik GPU z dużym słownikiem powinien wybierać token na urządzeniu i kopiować tylko indeks; dla nucleus sampling wystarczy top-k z niewielkim k i prawdopodobieństwami policzonymi wewnątrz.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów. Odczytuje logity kodów opcji na ostatniej pozycji i liczy softmax w float32 z kalibracją temperatury, na CPU.

### T13. Batched kernel MoE na CPU ze wspólną kwantyzacją aktywacji

![T13: Batched kernel MoE na CPU ze wspólną kwantyzacją aktywacji](lucasjinreal--crane/t13.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`fb705649f293`](https://github.com/lucasjinreal/Crane/commit/fb705649f2938c981f02669c7e6ad6426bdbf24a) przycięcie do ostatniej pozycji przed ostatnią warstwą MoE, [`4b17b7783307`](https://github.com/lucasjinreal/Crane/commit/4b17b77833076190864221922088b2ced36beb3b) kopiowanie ekspertów na GPU (merge [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560)); [`1c2ebc3f856c`](https://github.com/lucasjinreal/Crane/commit/1c2ebc3f856c608427b2fe4d303e2f0a5ab15d07) przez granicę urządzeń tylko aktywacje (wycofuje poprzednie), [`c062055dd04e`](https://github.com/lucasjinreal/Crane/commit/c062055dd04eac816252b1ef54ce61daa0a205f2) bez rzutowań przez BF16, [`d3d4528fbedb`](https://github.com/lucasjinreal/Crane/commit/d3d4528fbedb011d1f2fb70266a964ab6c24074a) kernel `cpu_indexed_moe_forward`, [`5745bdd78ac9`](https://github.com/lucasjinreal/Crane/commit/5745bdd78ac9411bcf76bac0d9ea7324bfcd722d) podłączenie, [`d24f185d4325`](https://github.com/lucasjinreal/Crane/commit/d24f185d43251d150be0b2af42fcaeaf1c089b8d) kolejność quad-major (merge [`1fd9c4c3017d`](https://github.com/lucasjinreal/Crane/commit/1fd9c4c3017debf385bfa2318d06dc1da46991bd)) |
| PR | [#120](https://github.com/lucasjinreal/Crane/pull/120), [#157](https://github.com/lucasjinreal/Crane/pull/157) |
| unpolar | **brak**: `basal-omni-pico` jest modelem gęstym, bez ekspertów |

**Problem.** Opis [`d3d4528fbedb`](https://github.com/lucasjinreal/Crane/commit/d3d4528fbedb011d1f2fb70266a964ab6c24074a): „The per-expert loop in SparseMoeBlock::forward serializes up to 672 BarrierPool dispatches per decode token (one per routed expert per projection, across 42 CPU-resident layers), which measured as the dominant cost in a CPU-offloaded MoE decode step”.

**Mechanizm** (`models/modules/moe.rs`):
1. Routing raz na warstwę: identyfikatory top-K kopiowane do bufora na hoście, pary (token, slot) grupowane po ekspertach, sumy prefiksowe par; bufory zachowują pojemność między wywołaniami.
2. Aktywacja każdego tokenu jest kwantyzowana raz do typu iloczynu skalarnego wag (np. Q8_K dla K-quants) i współdzielona przez wszystkich jego ekspertów dla projekcji gate+up; kwantyzacja wierszy idzie równolegle w puli wątków.
3. Jeden równoległy dispatch na projekcję: przestrzeń pracy to „pary × grupy po 4 kolumny”, dzielona po równo między wątki, więc nierówny routing nie psuje balansu. Każdy element woła `vec_dot_4` (4 wiersze wag eksperta wobec jednej aktywacji; w Candle wersje NEON dla Q4_K i Q6_K).
4. [`d24f185d4325`](https://github.com/lucasjinreal/Crane/commit/d24f185d43251d150be0b2af42fcaeaf1c089b8d): kolejność quad-major, czyli wszystkie pary eksperta dla tych samych 4 wierszy wag po kolei: „the working set for one quad is a handful of KB, small enough to stay in L1 across those pairs”.
5. [`fb705649f293`](https://github.com/lucasjinreal/Crane/commit/fb705649f2938c981f02669c7e6ad6426bdbf24a): w prefillu ostatnia warstwa liczy attention dla wszystkich pozycji, ale MoE, normę i `lm_head` tylko dla ostatniej.
6. [`1c2ebc3f856c`](https://github.com/lucasjinreal/Crane/commit/1c2ebc3f856c608427b2fe4d303e2f0a5ab15d07): wcześniej ([`4b17b7783307`](https://github.com/lucasjinreal/Crane/commit/4b17b77833076190864221922088b2ced36beb3b)) kopiowano wagi wybranych ekspertów na GPU przy każdym wywołaniu; teraz przez granicę przechodzi tylko aktywacja.

**Efekt.**
- [`5745bdd78ac9`](https://github.com/lucasjinreal/Crane/commit/5745bdd78ac9411bcf76bac0d9ea7324bfcd722d): „decode_tok_s rose from a 7.7-8.5 tok/s baseline to 17.0” (pomiar z `crane-serve.log`, bez sprzętu i modelu; interpretacja: Qwen3-Coder-30B-A3B z 42 z 48 warstw ekspertów na CPU obok GPU ROCm).
- [`d24f185d4325`](https://github.com/lucasjinreal/Crane/commit/d24f185d43251d150be0b2af42fcaeaf1c089b8d): „The expert span … dropped ~7% on the sub-32-token CPU prefill path”.
- [`c062055dd04e`](https://github.com/lucasjinreal/Crane/commit/c062055dd04eac816252b1ef54ce61daa0a205f2): „With top-8 routing across 42 CPU-resident layers that is 1344 wasted dtype conversions per decode token”.

**Koszty i ograniczenia.** Routing wymaga synchronizacji z hostem; to nie jest GEMM, tylko iloczyny skalarne po pełnej szerokości wejścia, więc ponowne użycie wag zależy od L1. Pomiarów MoE na samym CPU w historii nie ma.

**Jak przenieść do innych silników.** Silnik z MoE na CPU: grupować pary po ekspertach, kwantyzować aktywację raz na token, dzielić pracę po parach, a nie po ekspertach, i przechodzić przez wiersze wag tak, żeby wszystkie tokeny eksperta użyły ich, zanim wypadną z L1.

**Przydatność dla unpolar.** Brak. Model `qwen35` w unpolar jest gęsty: 18 warstw GDN i 6 attention, bez ekspertów.

### T14. Grupowany dispatch ekspertów MoE na GPU

![T14: Grupowany dispatch ekspertów MoE na GPU](lucasjinreal--crane/t14.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`66507501962e`](https://github.com/lucasjinreal/Crane/commit/66507501962e2f0ef375ac3a5ffcd906f6da1ce9) eksperci w pakiecie zostają skwantyzowani, [`7682af12983e`](https://github.com/lucasjinreal/Crane/commit/7682af12983e0e73c4018b57d5e63d6a4f191736) fuzowany routing top-K, [`49907c8e9a11`](https://github.com/lucasjinreal/Crane/commit/49907c8e9a11b511874238a0ecbc89388cd62b96) `indexed_moe_forward` (merge [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560)); [`5f44ef92178b`](https://github.com/lucasjinreal/Crane/commit/5f44ef92178b7d2e3680c7dc2032315e45534790) kernele według identyfikatora eksperta i GEMM dla prefillu (merge [`496e01ec8be4`](https://github.com/lucasjinreal/Crane/commit/496e01ec8be4465048c9dfcc18f3b500a065952e)); [`3384f8759333`](https://github.com/lucasjinreal/Crane/commit/3384f8759333fea16ba04f490868828ab43d0461) plan GEMM i `moe_combine`, [`71e1d9f2fa53`](https://github.com/lucasjinreal/Crane/commit/71e1d9f2fa5394e89fb8960bce87a44f02ddb84b) GEMM dla K-quants na CUDA (merge [`4b5f8e797f65`](https://github.com/lucasjinreal/Crane/commit/4b5f8e797f6563fcb8e5415122e03430f77770c8)); [`9761c747372d`](https://github.com/lucasjinreal/Crane/commit/9761c747372dc2edba7ee236f86a705c162cc48d) grupowany matvec CUDA (merge [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10)) |
| PR | [#120](https://github.com/lucasjinreal/Crane/pull/120), [#165](https://github.com/lucasjinreal/Crane/pull/165), [#169](https://github.com/lucasjinreal/Crane/pull/169), [#193](https://github.com/lucasjinreal/Crane/pull/193) |
| unpolar | **brak**: MoE na GPU |

**Problem.** Pętla po ekspertach to dziesiątki małych matmuli na warstwę; `indexed_moe_forward` z Candle robi jeden launch, ale „launches one thread block per (output row, token-expert pair), so an expert routed by several tokens of the batch is streamed from memory once per pair” ([`9761c747372d`](https://github.com/lucasjinreal/Crane/commit/9761c747372dc2edba7ee236f86a705c162cc48d)).

**Mechanizm.** Ścieżka zależy od liczby par (token, ekspert):
- routing top-K jednym warpem na token (softmax, top-K, normalizacja w rejestrach; CUDA, ROCm, SYCL, Metal), zamiast sześciu operacji Candle;
- mało par: grupowany matvec (`moe_grouped.cu`) — pary grupowane po ekspertach na urządzeniu, jeden warp na (wiersz wyjścia, użyty ekspert) dekoduje blok wag raz i mnoży go przez wszystkie aktywacje tego eksperta (`dp4a` na int8), sześć launchy na warstwę;
- dużo par (prefill): dekwantyzacja wybranych ekspertów do F16 i jeden batched GEMM na grupę do 32 ekspertów (cuBLAS, oneMKL, Candle na Metal), łączenie wyników jednym kernelem `moe_combine`;
- eksperci i-quants: kernele według identyfikatora eksperta na SYCL, Metal i CUDA.

**Efekt.**
- [`71e1d9f2fa53`](https://github.com/lucasjinreal/Crane/commit/71e1d9f2fa5394e89fb8960bce87a44f02ddb84b): „CUDA support with prefill speedup 390 → 935 tok/s and decode from 54 to 64tok/s”; komentarz: „On an RTX 3090 at Ornith-1.5-35B-A3B shapes that is 32 ms instead of 101 ms per layer for a 2048-token chunk”.
- [`3384f8759333`](https://github.com/lucasjinreal/Crane/commit/3384f8759333fea16ba04f490868828ab43d0461): „Decode on the B70 is now 43 tok/s, up from ~29.7” (Intel Arc Pro B70, SYCL).
- [`9761c747372d`](https://github.com/lucasjinreal/Crane/commit/9761c747372dc2edba7ee236f86a705c162cc48d) (RTX 3090, kształty MiniCPM-V-4.7-35B-A3B): „0.117 -> 0.048 ms at 1 token, 0.77 -> 0.49 ms at a 16-token speculative verify block, 21 -> 3.3 ms at 256 tokens”.
- PR [#165](https://github.com/lucasjinreal/Crane/pull/165): Qwen3.8-Flash-Next na SYCL „reducing decode time from roughly 1 tok/s to 15 tok/s” (łącznie z innymi zmianami).

**Koszty i ograniczenia.** Progi przełączania między ścieżkami są stałymi z pojedynczych pomiarów („not tuned on NVIDIA yet”); GEMM liczy w F16 i potrzebuje tymczasowych wag F16.

**Jak przenieść do innych silników.** Silnik GPU z MoE: grupować pary po ekspertach na urządzeniu, czytać wagi eksperta raz dla wszystkich jego tokenów, a przy dużym prefillu przejść na batched GEMM po dekwantyzacji; próg przełączenia zmierzyć na docelowym GPU.

**Przydatność dla unpolar.** Brak. Model unpolar nie ma ekspertów, a iOS liczy tylko na CPU.

### T15. Rozmieszczenie ekspertów MoE między CPU i GPU w budżecie VRAM

![T15: Rozmieszczenie ekspertów MoE między CPU i GPU w budżecie VRAM](lucasjinreal--crane/t15.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`58e00725d45a`](https://github.com/lucasjinreal/Crane/commit/58e00725d45a676dc8be1b3297274edd5ae9908c) `promote_experts_to_gpu`, [`80240063b040`](https://github.com/lucasjinreal/Crane/commit/80240063b040711afaa6ffcfd84d184daf197354) `--offload-experts` (merge [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560)); [`c3ed9661939a`](https://github.com/lucasjinreal/Crane/commit/c3ed9661939a58b04d03250cd1363b6c81ceff32) `gpu_offload_forward`, [`ed9cf7653d6c`](https://github.com/lucasjinreal/Crane/commit/ed9cf7653d6c05e4d0548c0fee705827a76ad05c) próg 32 tokenów, [`e56b46f1123c`](https://github.com/lucasjinreal/Crane/commit/e56b46f1123cb51f3dabf0a540085a05656fcd86) rezerwa KV dla jednej sekwencji (merge [`1fd9c4c3017d`](https://github.com/lucasjinreal/Crane/commit/1fd9c4c3017debf385bfa2318d06dc1da46991bd)); [`716d7abdc59c`](https://github.com/lucasjinreal/Crane/commit/716d7abdc59ca3155a1e701ad866e674caf473f8) koszt eksperta z rozmiaru skwantyzowanego, [`aafdfb734855`](https://github.com/lucasjinreal/Crane/commit/aafdfb7348555c85294f8c638ff948c036a4c42f) pominięcie przy braku wolnej VRAM, [`7e4f8989eae3`](https://github.com/lucasjinreal/Crane/commit/7e4f8989eae3ac087366c0ff27ac104c0bd3e621) rezerwa na chwilowe przesyłki (merge [`c78fae5f1b71`](https://github.com/lucasjinreal/Crane/commit/c78fae5f1b713a8cd03fd132842d8566801bb836)) |
| PR | [#120](https://github.com/lucasjinreal/Crane/pull/120), [#157](https://github.com/lucasjinreal/Crane/pull/157), [#172](https://github.com/lucasjinreal/Crane/pull/172) |
| unpolar | **brak**: MoE i budżet VRAM |

**Problem.** Model MoE 30B w Q4 nie mieści się w 16 GB VRAM. Część warstw ekspertów musi zostać na CPU, a pytanie brzmi, które i ile.

**Mechanizm.**
- Eksperci ładują się na CPU. `promote_experts_to_gpu` robi przebieg próbny na 3 tokenach („to force GPU backends' lazy first-use library initialization”), odczytuje wolną VRAM, odejmuje rezerwę na KV i chwilowe przesyłki, po czym przenosi warstwy w kolejności indeksów, póki się mieszczą.
- Przeniesienie jednej projekcji to jedna alokacja dla wszystkich ekspertów, bo przesyłki pojedynczych ekspertów „measured a fixed ~1MB overhead per allocation on `ROCm`”.
- Warstwa ekspertów na CPU przy prefillu od 32 tokenów (`CRANE_MOE_OFFLOAD_MIN_BATCH`) jest chwilowo przesyłana na GPU i liczona tam, a potem zwalniana; dekodowanie zostaje na CPU ([T13](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji)).

**Efekt.**
- [`716d7abdc59c`](https://github.com/lucasjinreal/Crane/commit/716d7abdc59ca3155a1e701ad866e674caf473f8): „Verified on Qwen3-Coder-30B-A3B Q4K on a 16GB ROCm card: per-layer cost dropped from 1.1G to 324M (3.56x, as predicted), and promoted MoE layers rose from 5/48 to 19/48 on the same 6.1G budget, with no OOM”.
- [`e56b46f1123c`](https://github.com/lucasjinreal/Crane/commit/e56b46f1123cb51f3dabf0a540085a05656fcd86): „On a 16 GB card with --max-concurrent 2 --context 128K, the old formula reserved ~25.5 GB, leaving zero VRAM for MoE expert placement”.
- [`7e4f8989eae3`](https://github.com/lucasjinreal/Crane/commit/7e4f8989eae3ac087366c0ff27ac104c0bd3e621): wcześniej „a 15780-token prefill pushed VRAM to 97-98% of a 15.9G card and crashed the engine”.

**Koszty i ograniczenia.** Próg 32 tokenów „is based on a single data point” ([`7ba3d5a0fcc4`](https://github.com/lucasjinreal/Crane/commit/7ba3d5a0fcc4ff7b2a6a0c59174b083eaa7946ab)); zapytanie o wolną VRAM działa tylko na CUDA i ROCm.

**Jak przenieść do innych silników.** Koszt warstwy liczyć z rozmiaru w pliku, a nie z typu obliczeń; budżet liczyć po rozgrzaniu bibliotek GPU; zostawić rezerwę na chwilowe przesyłki.

**Przydatność dla unpolar.** Brak. unpolar nie ma ekspertów ani VRAM; na iOS liczy tylko CPU, a na Macu wszystkie warstwy są na GPU.

### T16. Łączenie projekcji o wspólnym wejściu w jedną macierz

![T16: Łączenie projekcji o wspólnym wejściu w jedną macierz](lucasjinreal--crane/t16.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`cfd977f944e4`](https://github.com/lucasjinreal/Crane/commit/cfd977f944e4da0d0d6dcbd239600b2d40263124) QKV i gate+up w Qwen3 (merge [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029)), [`5a6ba13a1dbf`](https://github.com/lucasjinreal/Crane/commit/5a6ba13a1dbf4d5fd76d71e115790540edac6189) gate+up bez oryginałów (merge [`179fec899212`](https://github.com/lucasjinreal/Crane/commit/179fec899212054328f6eb39a77923306a3a49f8)), [`7b571f1e187d`](https://github.com/lucasjinreal/Crane/commit/7b571f1e187db490ba37108589a9c42b1903818e) gate+up ekspertów przez sklejenie bajtów (merge [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560)), [`71e1d9f2fa53`](https://github.com/lucasjinreal/Crane/commit/71e1d9f2fa5394e89fb8960bce87a44f02ddb84b) `Gguf::linear_fused` i bramka shared expert w routerze (merge [`4b5f8e797f65`](https://github.com/lucasjinreal/Crane/commit/4b5f8e797f6563fcb8e5415122e03430f77770c8)), [`9674ef1794b0`](https://github.com/lucasjinreal/Crane/commit/9674ef1794b056f8613221ebfff56c527dfe61c9) tolerancja testu (merge [`0b2e3e615f48`](https://github.com/lucasjinreal/Crane/commit/0b2e3e615f488447f62f777f0900db61a92c478a)), [`ac8daa2df107`](https://github.com/lucasjinreal/Crane/commit/ac8daa2df107445047c87aad4819391db6e8f90d) QKV w enkoderze audio (merge [`46ea9d924fb4`](https://github.com/lucasjinreal/Crane/commit/46ea9d924fb46f154a79539de02266920182f0b2)) |
| PR | [#18](https://github.com/lucasjinreal/Crane/pull/18), [#19](https://github.com/lucasjinreal/Crane/pull/19), [#52](https://github.com/lucasjinreal/Crane/pull/52), [#120](https://github.com/lucasjinreal/Crane/pull/120), [#169](https://github.com/lucasjinreal/Crane/pull/169), [#173](https://github.com/lucasjinreal/Crane/pull/173) |
| unpolar | **brak**: sklejenie `wqkv` z `wqkv_gate` wymaga kopii wag poza `mmap` albo nowego układu GGUF, a na CPU oszczędza jedną kwantyzację aktywacji na warstwę |

**Problem.** Projekcje czytające to samo wejście (Q, K, V; gate i up; `qkv` i `z` w GDN) to osobne matvec przy dekodowaniu, a na CUDA także osobne kwantyzacje aktywacji.

**Mechanizm.**
- Wagi w pełnej precyzji: `Tensor::cat([q, k, v])` i `cat([gate, up])` przy ładowaniu, jeden matmul, potem widoki `narrow`. [`5a6ba13a1dbf`](https://github.com/lucasjinreal/Crane/commit/5a6ba13a1dbf4d5fd76d71e115790540edac6189) zwalnia oryginały gate i up.
- Wagi skwantyzowane ([`7b571f1e187d`](https://github.com/lucasjinreal/Crane/commit/7b571f1e187db490ba37108589a9c42b1903818e), [`71e1d9f2fa53`](https://github.com/lucasjinreal/Crane/commit/71e1d9f2fa5394e89fb8960bce87a44f02ddb84b)): „A row-major quantized matrix is its rows' blocks back to back, so stacking rows is concatenating bytes”. `linear_fused` skleja bajty projekcji o tym samym typie GGML i tej samej szerokości wejścia w jeden `QMatMul` (MoE gate+up, GDN `qkv` + `z`).
- Bramka shared expert Qwen 3.5 MoE (`[1, hidden]`) doklejona pod wagę routera, więc jeden GEMV daje oba wyniki.

**Efekt.** [`5a6ba13a1dbf`](https://github.com/lucasjinreal/Crane/commit/5a6ba13a1dbf4d5fd76d71e115790540edac6189): „Merge gate+up into a single weight, then drop the originals to save ~1.2 GB VRAM” (bez modelu i GPU). [`7b571f1e187d`](https://github.com/lucasjinreal/Crane/commit/7b571f1e187db490ba37108589a9c42b1903818e): „halves the matmul kernel launches for that step”. Pomiarów czasu brak.

**Koszty i ograniczenia.**
- W HEAD `hunyuan_dense`, `qwen3` i `minicpm5` nadal trzymają `q_proj`, `k_proj`, `v_proj` obok `qkv_proj`, więc wagi wejścia attention zajmują podwójną pamięć (z notatek do kodu w HEAD).
- Na CPU wynik połączonej i osobnych projekcji nie jest bitowo identyczny, bo Candle wybiera przepakowane kernele SIMD zależnie od liczby wierszy (PR [#173](https://github.com/lucasjinreal/Crane/pull/173): „assert_eq!(diff, 0.0) only ever held by accident”).
- Przy ładowaniu przez chwilę istnieją obie kopie.

**Jak przenieść do innych silników.** Łączyć projekcje o wspólnym wejściu przy konwersji modelu (jeden tensor w pliku), a nie w pamięci przy ładowaniu. Zysk jest największy przy dekodowaniu ograniczonym przez launche.

**Przydatność dla unpolar.** Brak.
- W llama.cpp b12110 `qwen35.cpp::build_qkvz` liczy `wqkv` i `wqkv_gate` jako dwa `mul_mat` na tym samym wejściu, a obok idą jeszcze `ssm_beta` i `ssm_alpha`.
- Backend CPU ggml każdemu z nich osobno kwantyzuje aktywację do Q8_0 i nie łączy takich operacji (fuzja na CPU obejmuje tylko `RMS_NORM + MUL`).
- Sklejenie przy ładowaniu oznacza kopię wag poza mapowaniem, a reguły unpolar zabraniają przepakowania wag w pamięci. Wariant offline wymaga nowego układu GGUF i zmiany kodu modelu.
- Interpretacja: przy prefillu na CPU zysk to jedna kwantyzacja wektora 1 024 liczb na token i jedna bariera wątków na warstwę, czyli mało.

### T17. Fuzowane operacje elementwise SwiGLU, Snake i Atan2

![T17: Fuzowane operacje elementwise SwiGLU, Snake i Atan2](lucasjinreal--crane/t17.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`cfd977f944e4`](https://github.com/lucasjinreal/Crane/commit/cfd977f944e4da0d0d6dcbd239600b2d40263124) `fused_silu_mul` i `fused_rmsnorm` na CUDA (merge [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029)), [`62c1097d46e6`](https://github.com/lucasjinreal/Crane/commit/62c1097d46e61cc914c29e64291710409f0b944e) operator SwiGLU z CPU i CUDA (merge [`d017eb8e13a7`](https://github.com/lucasjinreal/Crane/commit/d017eb8e13a7a36117b4c63471c369287d62a48f)), [`5904a2a9415e`](https://github.com/lucasjinreal/Crane/commit/5904a2a9415e01465c42bc8256defb133e9a03c9) SwiGLU i Snake na Metal (merge [`134a48e0a164`](https://github.com/lucasjinreal/Crane/commit/134a48e0a1645fc88754690408f9e76d21f320aa)), [`d456f822cb4f`](https://github.com/lucasjinreal/Crane/commit/d456f822cb4fb2e75c8ceaa42f837a30925fedaa) SwiGLU w ścieżkach MoE (merge [`1fd9c4c3017d`](https://github.com/lucasjinreal/Crane/commit/1fd9c4c3017debf385bfa2318d06dc1da46991bd)), [`eca8119d09ee`](https://github.com/lucasjinreal/Crane/commit/eca8119d09eee3dbb77039140c27563d641f89d0) Snake i [`2f248427362e`](https://github.com/lucasjinreal/Crane/commit/2f248427362e83c6996004b8d4b7517277add944) Atan2 z CPU i CUDA (merge [`559c9788cf1e`](https://github.com/lucasjinreal/Crane/commit/559c9788cf1e08f467185b6d8646ccb6de7974ec)) |
| PR | [#18](https://github.com/lucasjinreal/Crane/pull/18), [#79](https://github.com/lucasjinreal/Crane/pull/79), [#152](https://github.com/lucasjinreal/Crane/pull/152), [#157](https://github.com/lucasjinreal/Crane/pull/157), [#161](https://github.com/lucasjinreal/Crane/pull/161) |
| unpolar | **brak**: ggml ma fuzowany SwiGLU (`ggml_swiglu_split`) na CPU; Snake i Atan2 dotyczą modeli audio |

**Problem.** `silu(gate) * up` to w Candle dwa przebiegi przez pamięć i jeden tymczasowy tensor; aktywacja Snake z dekodera audio to pięć operacji (Mul, Sin, Pow, Mul, Add).

**Mechanizm.** Jeden przebieg na element: `out = g / (1 + e^{−g}) · u`; Snake `x + sin²(αx)/α`. Kernele GPU: jeden wątek na element, F16 i BF16 rozszerzane do F32 w środku. Ścieżka CPU: `binary_map` Candle, który przechodzi po krokach (strides) wejść, więc widoki `narrow` ze wspólnego `gate_up` nie są kopiowane.

**Efekt.** Komentarz w CUDA z [`cfd977f944e4`](https://github.com/lucasjinreal/Crane/commit/cfd977f944e4da0d0d6dcbd239600b2d40263124): „Saves 2 kernel launches (separate silu + mul) and 1 intermediate tensor allocation”. Jedyny pomiar ([`9b5f52805314`](https://github.com/lucasjinreal/Crane/commit/9b5f5280531420858cfe0f23dc26c3105eff5f0c), ROCm): „swiglu costs ~0.3-0.4ms per 2048-token prefill chunk against a ~6000ms fused span”, czyli w MoE aktywacja jest pomijalna. Kokoro po fuzji Snake: „1.6-4.3x faster synthesis” wobec implementacji C++ Moonshine (README, bez sprzętu, łącznie z [T22](#t22-optymalizator-grafu-onnx-przy-ładowaniu)).

**Koszty i ograniczenia.** Interpretacja z kodu Candle 0.11.1: CPU `binary_map` jest jednowątkową pętlą bez SIMD, a fuzowane zamknięcie liczy `exp` w f64, więc na CPU fuzja oszczędza przebieg pamięci, ale może tracić na obliczeniach; commity tego nie mierzą. #152 zepsuł SYCL i Metal („no sycl implementation for swiglu”), naprawione w [#161](https://github.com/lucasjinreal/Crane/pull/161).

**Jak przenieść do innych silników.** Każdy łańcuch elementwise na dużym tensorze warto zastąpić jednym przebiegiem; po stronie CPU fuzja powinna być wielowątkowa i w SIMD, inaczej oszczędność przepustowości przepada.

**Przydatność dla unpolar.** Brak. llama.cpp b12110 buduje FFN z `ggml_swiglu_split` (`llama-graph.cpp`), a ggml-cpu liczy GLU jednym operatorem (`GGML_GLU_OP_SWIGLU`). Snake i Atan2 występują tylko w modelach audio.

### T18. Depthwise conv1d jako K przesuniętych mnożeń

![T18: Depthwise conv1d jako K przesuniętych mnożeń](lucasjinreal--crane/t18.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51) konwolucja GDN jako przesunięte mnożenia z kontynuacją stanu (merge [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e)), [`5845d689e9a3`](https://github.com/lucasjinreal/Crane/commit/5845d689e9a399259197b63d63358f1d82355dc9) VoxCPM2 (merge [`dcbefc4de4ee`](https://github.com/lucasjinreal/Crane/commit/dcbefc4de4ee3a79a27ef2b8643825bd7e63ad44)), [`cdadff7597f5`](https://github.com/lucasjinreal/Crane/commit/cdadff7597f559c7dafb8d94820e77546c3bf8ac) KugelAudio (merge [`48ac8fd99263`](https://github.com/lucasjinreal/Crane/commit/48ac8fd99263208ae1118faf7abf5124bfe7a9c6)) |
| PR | [#83](https://github.com/lucasjinreal/Crane/pull/83), [#128](https://github.com/lucasjinreal/Crane/pull/128) |
| unpolar | **brak**: llama.cpp liczy konwolucję GDN operatorem `ggml_ssm_conv`, bez grupowej conv1d |

**Problem.** Candle 0.11 liczy `conv1d` z `groups > 1` jako `chunk` wejścia i jądra na grupy, osobną konwolucję na grupę i `Tensor::cat`. Dla warstwy depthwise z 2048 kanałami to 2048 konwolucji (komentarz VoxCPM2: „runs one GPU conv per channel for depthwise groups”). Pierwsza konwolucja GDN w Crane była liczona oknem na każdy krok czasu.

**Mechanizm.** `y = Σ_k x[:, :, k·dil : k·dil + L_out] ⊙ w[:, k] (+ bias)`: K operacji `narrow`, `broadcast_mul` i `add` na całym tensorze `[B, C, T]`. Dla GDN ([`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51)) wejście zaczyna się od zapisanego stanu konwolucji, co jest warunkiem poprawnego prefillu w porcjach ([T6](#t6-prefill-modelu-w-porcjach-z-ograniczoną-macierzą-wyników-attention)).

**Efekt.** Temat [`cdadff7597f5`](https://github.com/lucasjinreal/Crane/commit/cdadff7597f559c7dafb8d94820e77546c3bf8ac): „aproximately 10 tiumes speedup on cuda” (bez sprzętu i rozbicia). Komentarz w `ops/gdn/conv.rs` o wersji przed [`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51): „~4 candle ops per token per layer, so a 1024-token prefill across 18 GDN layers is ~73 000 kernel launches”.

**Koszty i ograniczenia.** K tymczasowych tensorów, czyli ruch pamięci `O(K·C·T)`; dobre dla krótkich jąder (4 w GDN).

**Jak przenieść do innych silników.** Gdy framework nie ma natywnej konwolucji depthwise, rozpisać ją na K przesuniętych mnożeń całego tensora albo napisać jeden kernel; nigdy nie liczyć jej oknem na krok czasu.

**Przydatność dla unpolar.** Brak. `qwen35.cpp` w b12110 liczy konwolucję operatorem `ggml_ssm_conv` na wejściu doklejonym do stanu (`build_conv_state`), jednym przebiegiem dla całego ubatcha.

### T19. Attention na CPU bez macierzy wyników i z pulą wątków Candle

![T19: Attention na CPU bez macierzy wyników i z pulą wątków Candle](lucasjinreal--crane/t19.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`879c737f60f1`](https://github.com/lucasjinreal/Crane/commit/879c737f60f16c217cb6732f669292fbf467da70) flash attention Candle w dekodowaniu, [`e885e170bb84`](https://github.com/lucasjinreal/Crane/commit/e885e170bb84039dc2ee74886b88616df6c8b131) w prefillu, [`fd1eec09a87a`](https://github.com/lucasjinreal/Crane/commit/fd1eec09a87a7eebcdd0b865a9057febdf586c71) QK-norm i RoPE w układzie BSHD, [`5846980f43f1`](https://github.com/lucasjinreal/Crane/commit/5846980f43f189299197e5efc69cfacfe80acd4f) pula rayon Candle w wątkach silnika, [`c5d87ed16ca2`](https://github.com/lucasjinreal/Crane/commit/c5d87ed16ca2d4e4b4e75449ba04963aede60977) attention varlen w enkoderze audio (merge [`46ea9d924fb4`](https://github.com/lucasjinreal/Crane/commit/46ea9d924fb46f154a79539de02266920182f0b2)); [`0f99c153d8fe`](https://github.com/lucasjinreal/Crane/commit/0f99c153d8fe26525948db392dda63c362f37848) wspólne `GqaAttention` (merge [`3cf57298337c`](https://github.com/lucasjinreal/Crane/commit/3cf57298337c021aa75a434bd43bf83a993753ca)); [`bb515abc1208`](https://github.com/lucasjinreal/Crane/commit/bb515abc1208aec848b01afd1e2f23d7344b5b83) rzutowanie wyniku F32 (merge [`637efc5c3aa5`](https://github.com/lucasjinreal/Crane/commit/637efc5c3aa53e9654c061afb306b463623fc9f0)) |
| PR | [#52](https://github.com/lucasjinreal/Crane/pull/52), [#53](https://github.com/lucasjinreal/Crane/pull/53), [#92](https://github.com/lucasjinreal/Crane/pull/92) |
| unpolar | **brak**: b12110 włącza flash attention na CPU w trybie `auto` (`FLASH_ATTN_EXT` w ggml-cpu) i ma własną pulę wątków |

**Problem.** Attention Qwen3 na CPU liczyło trzy przebiegi (matmul, softmax, matmul), materializowało macierz wyników `H × S × S` i kopiowało K i V `n_rep` razy dla GQA. Opis [`e885e170bb84`](https://github.com/lucasjinreal/Crane/commit/e885e170bb84039dc2ee74886b88616df6c8b131): usunięto „the unsqueeze/expand/reshape GQA-repeat copy that duplicated K/V n_rep times per prefill call, and the O(H * S_q * S_kv) score-tensor materialization”.

**Mechanizm.**
- `candle_nn::attention::flash_attn` (Candle 0.11, czysty Rust): jeden wiersz wyjścia na (głowę, pozycję zapytania), dla każdej pozycji KV iloczyn skalarny i krok online softmax; GQA przez indeks głowy, bez kopii.
- Prefill z `AttnMask::Causal { kv_offset }`: maska przez granicę pętli. W F32: `f32::vec_dot` (NEON na aarch64) i prefetch następnych wierszy K i V, wiersze dzielone po równo w `barrier_pool` Candle.
- Wejście w układzie BSHD: [`fd1eec09a87a`](https://github.com/lucasjinreal/Crane/commit/fd1eec09a87a7eebcdd0b865a9057febdf586c71) liczy QK-norm i `rope_thd` przed transpozycją, więc Q nie jest kopiowane.
- [`5846980f43f1`](https://github.com/lucasjinreal/Crane/commit/5846980f43f189299197e5efc69cfacfe80acd4f): `Device::with_context` instaluje pulę rayon Candle w wątkach silnika: „keeping worker threads warm across the many short parallel gemm calls in a forward pass, but was never called anywhere in the workspace”. Interpretacja z kodu Candle: w 0.11.1 pula na Linuksie z big.LITTLE ma tyle wątków, ile dużych rdzeni.
- Enkoder audio ([`c5d87ed16ca2`](https://github.com/lucasjinreal/Crane/commit/c5d87ed16ca2d4e4b4e75449ba04963aede60977)): wszystkie okna przez jedno `flash_attn_varlen_cpu`, bo „candle's batched CPU matmul dispatches one gemm call per (head, block) slice in a serial loop”.

**Efekt.** [`879c737f60f1`](https://github.com/lucasjinreal/Crane/commit/879c737f60f16c217cb6732f669292fbf467da70): „Measured ~28% decode throughput improvement on a 45s audio clip (12.5 -> 16.0 tok/s), now exceeding PyTorch's blended tok/s on the same input”; model, typ i sprzęt niepodane. Dla prefillu brak liczb.

**Koszty i ograniczenia.**
- Kernel zwraca zawsze F32, co psuło modele F16 do czasu [`bb515abc1208`](https://github.com/lucasjinreal/Crane/commit/bb515abc1208aec848b01afd1e2f23d7344b5b83).
- Interpretacja: przy kontynuowanym prefillu kernel kopiuje cały K i V do układu ciągłego w każdej warstwie.
- Przy długich promptach brak kafelkowania GEMM ogranicza arytmetykę do szybkości iloczynu skalarnego.
- Szybka ścieżka tylko dla batch 1.

**Jak przenieść do innych silników.** Na CPU attention z online softmax po wierszach, z GQA przez indeks i maską przez granicę pętli, usuwa macierz wyników i kopie K i V; dla długich promptów warto dodać kafelkowanie (wiele zapytań na kafel K i V).

**Przydatność dla unpolar.** Brak.
- llama.cpp b12110 ma `ggml_compute_forward_flash_attn_ext` (z wariantem kafelkowym) w `ggml-cpu/ops.cpp`.
- Domyślne `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO` jest rozstrzygane sondą na włączenie, gdy backend obsługuje operator.
- Pulą wątków steruje ggml (unpolar: 4 wątki).
- Jedyna rzecz do sprawdzenia: czy `BasalRuntime` nie wyłącza flash attention jawnie. Profil unpolar tego nie mówi.

### T20. Formaty wag nieobsługiwane przez Candle: i-quants i ternary

![T20: Formaty wag nieobsługiwane przez Candle: i-quants i ternary](lucasjinreal--crane/t20.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`8f87169d4231`](https://github.com/lucasjinreal/Crane/commit/8f87169d4231f88bf1b256963f266c820d3f4b16) wagi ternarne PTQ1_0 i PQ2_0 z obrotem Hadamarda i łataniem nagłówka GGUF, [`7ae2f9b10980`](https://github.com/lucasjinreal/Crane/commit/7ae2f9b10980d0097cde372b78949be8ed551af3) warp na wiersz i kernele batch-4; [`dd241d70f694`](https://github.com/lucasjinreal/Crane/commit/dd241d70f6945f6bce22890d45f515dd330bb8e5) kernele ternarne na ROCm (merge [`2ee897a08e7b`](https://github.com/lucasjinreal/Crane/commit/2ee897a08e7b1df1c7cd2beca2aedd5dfe2e774d)); [`c07bb402b593`](https://github.com/lucasjinreal/Crane/commit/c07bb402b593544a1ec93c8f0b7cf432f13bc528) i-quants przez rekwantyzację przy ładowaniu, [`ab5cd0ea7a92`](https://github.com/lucasjinreal/Crane/commit/ab5cd0ea7a92d02aea756342f4f3fcca01c7cede) natywne IQ4_XS na CUDA z `dp4a`, [`4cee8959651e`](https://github.com/lucasjinreal/Crane/commit/4cee8959651eb574f96a7fa78dcfe2019e45fa3b) SYCL, [`ed547853830a`](https://github.com/lucasjinreal/Crane/commit/ed547853830ae0e6ab3070c9c883c089603a1bd5) Metal (merge [`6a11f55f3c50`](https://github.com/lucasjinreal/Crane/commit/6a11f55f3c509417d983d6eab4a8b9f92064a7ab)); [`b769ce059fea`](https://github.com/lucasjinreal/Crane/commit/b769ce059feaafa65e3ffa81cc621e6b07b1e933) wszystkie i-quants na ROCm (merge [`322052be722e`](https://github.com/lucasjinreal/Crane/commit/322052be722ecacc8ba36b224baf9d77c3f3ecf4)) |
| PR | [#160](https://github.com/lucasjinreal/Crane/pull/160), [#164](https://github.com/lucasjinreal/Crane/pull/164), [#171](https://github.com/lucasjinreal/Crane/pull/171) |
| unpolar | **brak**: unpolar używa tylko Q8_0 |

**Problem.** Candle 0.11 nie zna typów GGML dla i-quants (IQ4_XS, IQ4_NL) ani ternarnych formatów Prism (typy 142 i 143), więc pliki GGUF z nimi w ogóle się nie wczytywały.

**Mechanizm.**
- `quantized/extended_gguf.rs::probe` parsuje nagłówek GGUF samodzielnie, zapamiętuje przesunięcia tensorów o nieznanych typach i podmienia ich pole typu na BF16 (`PatchedReader`), żeby parser Candle przeszedł bez zmian; bajty tych tensorów czyta Crane.
- Ternary: bloki po 128 wag z jedną skalą f16 (PQ2_0: 2 bity na wagę, PTQ1_0: kodowanie trójkowe w bajtach). Wagi są zapisane w bazie obróconej transformatą Hadamarda, więc aktywacja przechodzi przez znaki i szybką transformatę Walsha-Hadamarda przed matvec. CPU ma własną skalarną ścieżkę; CUDA i ROCm kernele z warpem na wiersz wyjścia i wariantem batch-4, który dekoduje wagę raz dla czterech wierszy wejścia.
- i-quants, krok 1 ([`c07bb402b593`](https://github.com/lucasjinreal/Crane/commit/c07bb402b593544a1ec93c8f0b7cf432f13bc528)): dekodowanie na CPU i rekwantyzacja do typu Candle (domyślnie Q5_K, `CRANE_IQ_REQUANT`).
- i-quants, krok 2 ([`ab5cd0ea7a92`](https://github.com/lucasjinreal/Crane/commit/ab5cd0ea7a92d02aea756342f4f3fcca01c7cede)): surowe bajty na GPU. Aktywacje kwantyzowane do int8, nibble mapowane na wartości słownika przez `__byte_perm`, iloczyn przez `__dp4a`. Przy prefillu powyżej 8 wierszy dekwantyzacja porcjami po 256 MiB i zwykły matmul.

**Efekt.** PR [#160](https://github.com/lucasjinreal/Crane/pull/160) („OrcaSAQ 27B on the 3090”), krok 1 wobec kroku 2: VRAM „19.8 GB” wobec „16.7 GB”, ładowanie „~87 s” wobec „13 s”, dekodowanie „24.5 tok/s” wobec „24.6 tok/s”, TTFT dla 3 676 tokenów „4.8 s” wobec „5.0 s”. Nagłówek `quant_iq4.cu`: „Compared with a float dot product this cuts activation traffic ~4x”. PR [#164](https://github.com/lucasjinreal/Crane/pull/164) o ternary na ROCm: „It works, but the model is quite slow” i „12min vs 1min” (bez nazwy GPU i zadania).

**Koszty i ograniczenia.** CPU nie ma natywnego kernela i-quants, tylko rekwantyzację; ścieżka ternarna na CPU jest skalarna i tworzy wątki przy każdym wywołaniu (interpretacja z kodu); i-quants na SYCL i Metal liczą bez int8.

**Jak przenieść do innych silników.** Gdy biblioteka nie zna typu tensora, można przechwycić nagłówek pliku zamiast forkować bibliotekę. Dla 4-bitowych formatów ze słownikiem kwantyzacja aktywacji do int8 i `dp4a` zmniejsza ruch pamięci względem iloczynu na float.

**Przydatność dla unpolar.** Brak. unpolar dopuszcza tylko Q8_0 (D20 MODEL-04).

### T21. Kwantyzacja wag przy ładowaniu z pominięciem wrażliwych tensorów

![T21: Kwantyzacja wag przy ładowaniu z pominięciem wrażliwych tensorów](lucasjinreal--crane/t21.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`9d05b3dbcc5a`](https://github.com/lucasjinreal/Crane/commit/9d05b3dbcc5a1b4d1b9631f6648ff5618292b1da) kwantyzacja Qwen 3.5 przy ładowaniu i ładowanie GGUF `qwen35` (merge [`2995a22dbd03`](https://github.com/lucasjinreal/Crane/commit/2995a22dbd03a12d93c3dce09ffcf71f14821484)), [`6fa60801f1fd`](https://github.com/lucasjinreal/Crane/commit/6fa60801f1fdb26eca8846dd3e967463b31d5688) to samo dla MuScriptor (merge [`b647934d09d7`](https://github.com/lucasjinreal/Crane/commit/b647934d09d7a8949a64d623f4b099032029b162)) |
| PR | [#50](https://github.com/lucasjinreal/Crane/pull/50) (w merge'u [`2995a22dbd03`](https://github.com/lucasjinreal/Crane/commit/2995a22dbd03a12d93c3dce09ffcf71f14821484)), [#98](https://github.com/lucasjinreal/Crane/pull/98) |
| unpolar | **brak**: unpolar ładuje gotowy GGUF Q8_0 przez `mmap`; kwantyzacja przy ładowaniu wymaga gęstych wag w pamięci |

**Problem.** Checkpointy safetensors w F16 lub BF16 zajmują kilka razy więcej pamięci niż ich wersje skwantyzowane, a konwersja do GGUF to osobny krok dla użytkownika.

**Mechanizm.**
- `ops/linear.rs::LinearLayer { Standard, Quantized(QMatMul) }`; `--quant q4k|q8_0|…` lub `CRANE_ISQ` kwantyzuje każdą warstwę liniową zaraz po wczytaniu i zwalnia gęstą kopię („keeping peak memory near the quantized size when loading from mmaped safetensors”).
- K-quants wymagają szerokości wejścia podzielnej przez 256; inaczej Q8_0, a gdy i to się nie dzieli, pełna precyzja.
- Nie są kwantyzowane: `in_proj_b` i `in_proj_a` GDN („tiny … and feed the numerically sensitive β/decay path — never quantized”), konwolucja, `A_log`, `dt_bias`, normy, embeddingi i tied `lm_head` („Quantizing a tied lm_head would only ADD memory”). W MuScriptor warstwy warunkujące zawsze w F32 („log-mel of quiet passages genuinely underflows in fp16”).

**Efekt.**
- README z [`9d05b3dbcc5a`](https://github.com/lucasjinreal/Crane/commit/9d05b3dbcc5a1b4d1b9631f6648ff5618292b1da): „Qwen3.5-0.8B serves in ~1.2 GB from a Q4_0 GGUF vs ~3.7 GB full precision on Apple Silicon”.
- README MuScriptor (RTX 3090, model `large`, 48 s audio): „f32 (default) | ≈7.1 GB | ≈27 s”, „f16 | ≈3.9 GB | ≈24 s”, „f16 + `q4k` | ≈2.2 GB | ≈51 s”. Komentarz: „at this model's single-token (`T_q == 1`) decode steps the per-step dequant/cast overhead dominates and generation gets *slower*, not faster”.

**Koszty i ograniczenia.** `QMatMul` w Candle rzutuje aktywacje do F32 i z powrotem przy każdym wywołaniu; na GPU przy dekodowaniu to może spowolnić generowanie (jak w MuScriptor).

**Jak przenieść do innych silników.** Kwantyzacja przy ładowaniu jest wygodna dla użytkownika, ale trzeba wyłączyć z niej małe tensory na ścieżkach numerycznie wrażliwych (bramki, zanik, normy) i nie kwantyzować tied `lm_head`, jeśli tablica embeddingów i tak zostaje gęsta.

**Przydatność dla unpolar.** Brak. unpolar ładuje artefakt Q8_0 przygotowany offline (`pico-t`: 575 619 136 bajtów) przez `mmap`; kwantyzacja przy ładowaniu wymagałaby wczytania gęstych wag do pamięci, czego limit 130 MB nie zniesie.

### T22. Optymalizator grafu ONNX przy ładowaniu

![T22: Optymalizator grafu ONNX przy ładowaniu](lucasjinreal--crane/t22.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`654046e25bdc`](https://github.com/lucasjinreal/Crane/commit/654046e25bdcd8668701321b54efe573a3efc570) constant folding i usuwanie martwych węzłów, [`ea0e81ac95d6`](https://github.com/lucasjinreal/Crane/commit/ea0e81ac95d69a4e1ae2b1fa3717f8ae2fadfe2f) `Session` dekodująca wagi raz, [`f0d6fefb9ddc`](https://github.com/lucasjinreal/Crane/commit/f0d6fefb9ddc31a775a03a7de4bef855d531c4d2) fuzja wzorca Atan2 (merge [`5fa15b05a266`](https://github.com/lucasjinreal/Crane/commit/5fa15b05a266a66aecf82a6086448020be3fbcd4)), [`5fe7d889bac3`](https://github.com/lucasjinreal/Crane/commit/5fe7d889bac39e3c77a20ba3c21cc1c27f9bb12a) fuzja wzorca Snake (merge [`559c9788cf1e`](https://github.com/lucasjinreal/Crane/commit/559c9788cf1e08f467185b6d8646ccb6de7974ec)), [`db1e73a38823`](https://github.com/lucasjinreal/Crane/commit/db1e73a38823a2f6fbc31491410716be58016950) `Session::run` w pętli dekodowania G2P, [`a80c91638a94`](https://github.com/lucasjinreal/Crane/commit/a80c91638a945f03c6e90482d8aa6380d598c8e1) optymalizator dla Kokoro (merge [`f4a9feec1244`](https://github.com/lucasjinreal/Crane/commit/f4a9feec1244f1a6b4f51dab3012a2d7d774a55d)) |
| PR | [#62](https://github.com/lucasjinreal/Crane/pull/62), [#67](https://github.com/lucasjinreal/Crane/pull/67), [#79](https://github.com/lucasjinreal/Crane/pull/79) |
| unpolar | **brak**: unpolar nie używa ONNX |

**Problem.** Crane ma własną kopię interpretera `candle-onnx`. Jego `simple_eval` przy każdym wywołaniu dekoduje wszystkie wagi z protobuf, a potem interpretuje graf węzeł po węźle. Temat [`654046e25bdc`](https://github.com/lucasjinreal/Crane/commit/654046e25bdcd8668701321b54efe573a3efc570): „candle onnx kernel is fucking slow, we need fucking accelerate onnx kernels!”.

**Mechanizm.**
1. `Session::new` dekoduje wagi raz do `HashMap<String, Tensor>`, a `run()` dokłada uchwyty do wejść. Opis [`db1e73a38823`](https://github.com/lucasjinreal/Crane/commit/db1e73a38823a2f6fbc31491410716be58016950): „a decode loop with N steps now pays that cost once instead of N times”.
2. Optymalizator (`onnx/optimizer/`), raz przy ładowaniu, w pamięci:
   - usuwa aliasy (`Identity`, `Concat` z jednym wejściem, `Transpose` z permutacją tożsamościową);
   - zwija stałe dla 16 operatorów, jeśli wszystkie wejścia są stałe, z limitem 1 000 000 elementów wyniku;
   - powtarza oba kroki do punktu stałego, najwyżej 8 przebiegów;
   - usuwa martwe węzły i nieużywane wagi.
3. Fuzja wzorców: `Where(Less(x,0), …, Atan(Div(y,x)))` → `Atan2(y, x)`; `Add(x, Mul(inv_alpha, Pow(Sin(Mul(alpha, x)), 2)))` → `Snake(x, alpha)` z kernelem z [T17](#t17-fuzowane-operacje-elementwise-swiglu-snake-i-atan2). Komentarz: „Each op is a full read-and-write pass over the whole tensor; on the decoder's largest resblocks this becomes memory-bandwidth-bound once the intermediate tensors exceed cache”.

**Efekt.** README z PR [#79](https://github.com/lucasjinreal/Crane/pull/79): Kokoro-82M „**1.6-4.3x faster synthesis**” wobec implementacji C++ Moonshine na tym samym modelu ONNX, bez sprzętu i rozbicia na techniki. Wcześniej [`c2bff17c98e4`](https://github.com/lucasjinreal/Crane/commit/c2bff17c98e45fee0729907a5140946889e6afae): „the OOV ONNX path is ~110x slower than Moonshine's C++ baseline”.

**Koszty i ograniczenia.** Dłuższe ładowanie (jeden przebieg interpretera na zwijany węzeł); zwinięte stałe zajmują pamięć. Moonshine, Silero VAD i SNAC w HEAD nadal wołają `simple_eval`, czyli płacą dekodowanie wag przy każdym kroku (z notatek do kodu w HEAD).

**Jak przenieść do innych silników.** Interpreter grafu powinien dekodować wagi raz, zwijać stałe i rozpoznawać rozłożone wzorce, które eksportery emitują zamiast fuzowanych operatorów (Snake, Atan2, LayerNorm).

**Przydatność dla unpolar.** Brak. unpolar nie wykonuje modeli ONNX.

### T23. Batchowanie niezależnych sekwencji w potokach audio i OCR

![T23: Batchowanie niezależnych sekwencji w potokach audio i OCR](lucasjinreal--crane/t23.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`ea0e81ac95d6`](https://github.com/lucasjinreal/Crane/commit/ea0e81ac95d69a4e1ae2b1fa3717f8ae2fadfe2f) wycinki PaddleOCR v6 posortowane po szerokości, [`1bb7b43651e1`](https://github.com/lucasjinreal/Crane/commit/1bb7b43651e12a1cdc3fc61f9188480ae10c590e) słowa spoza słownika G2P w jednej pętli dekodowania, [`e89f601d134c`](https://github.com/lucasjinreal/Crane/commit/e89f601d134c800764d3e1b5a466a3f0c6e0e6e8) cache LRU wyników G2P (merge [`f4a9feec1244`](https://github.com/lucasjinreal/Crane/commit/f4a9feec1244f1a6b4f51dab3012a2d7d774a55d)); [`a54d0586d855`](https://github.com/lucasjinreal/Crane/commit/a54d0586d855ea26330833643bf56eecf4464db0) okna enkodera Qwen3-ASR bez gęstej maski, [`118ea1d6c920`](https://github.com/lucasjinreal/Crane/commit/118ea1d6c9202036356e4f9243691b0b83ab7f95) równe okna w jednym matmul, [`2dd17faa3299`](https://github.com/lucasjinreal/Crane/commit/2dd17faa3299ff7d20e867decfccc38f01a6793b) filtry mel jednym matmul (merge [`46ea9d924fb4`](https://github.com/lucasjinreal/Crane/commit/46ea9d924fb46f154a79539de02266920182f0b2)) |
| PR | [#52](https://github.com/lucasjinreal/Crane/pull/52), [#62](https://github.com/lucasjinreal/Crane/pull/62) |
| unpolar | **brak**: jeden element na wywołanie; więcej sekwencji na `llama_decode` jest wykluczone (PERF-08) |

**Problem.** Potoki z wieloma krótkimi niezależnymi sekwencjami (wycinki tekstu na stronie, słowa spoza słownika, okna audio) wołały model osobno dla każdej z nich.

**Mechanizm.**
- PaddleOCR v6: wszystkie wycinki skalowane do wysokości 48, sortowane po szerokości, dopełniane do najszerszego i liczone jednym wywołaniem; `CRANE_PADDLEOCR_REC_BATCH_SIZE` dzieli je na mniejsze paczki.
- G2P: słowa dopełnione do najdłuższego, jedno wywołanie interpretera na krok dekodowania dla wszystkich; „this is `M` total `simple_eval()` calls instead of up to `N × M`”. Wyniki w cache LRU na 10 000 słów.
- Qwen3-ASR: każde ok. 8-sekundowe okno patrzy tylko na siebie (pętla po oknach zamiast gęstej maski `total × total`), równe okna jednym matmul (GPU), na CPU jedno `flash_attn_varlen_cpu` ([T19](#t19-attention-na-cpu-bez-macierzy-wyników-i-z-pulą-wątków-candle)). Filtry mel: widma wszystkich ramek razy macierz filtrów jednym matmul zamiast pętli skalarnej.

**Efekt.**
- [`a54d0586d855`](https://github.com/lucasjinreal/Crane/commit/a54d0586d855ea26330833643bf56eecf4464db0): gęsta maska „allocated a full total_tokens x total_tokens tensor … ~3.4GB per layer for a 10-minute clip”, po zmianie „cost scales O(n) with clip length”.
- [`118ea1d6c920`](https://github.com/lucasjinreal/Crane/commit/118ea1d6c9202036356e4f9243691b0b83ab7f95): „Reduces N separate kernel launches to 1 for the common case on GPU (e.g. ~75 blocks for 10min audio across 18-28 encoder layers)”.
- [`3165bfd9d812`](https://github.com/lucasjinreal/Crane/commit/3165bfd9d812a2d3ae2aac361e2dc073902995ea): trafienie w cache G2P „~76 ns, ~28,500x faster than the uncached OOV path”.

**Koszty i ograniczenia.** Dopełnianie marnuje obliczenia (sortowanie po szerokości to ogranicza) i podnosi szczyt pamięci z liczbą sekwencji.

**Jak przenieść do innych silników.** Krótkie niezależne sekwencje sortować po długości i liczyć paczkami; dla attention w oknach używać kernela varlen zamiast maski blokowo-diagonalnej.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden element na wywołanie, a więcej niż jedna sekwencja na `llama_decode` jest wykluczona (PERF-08).

### T24. Batched CFG i stałe poza pętlą w samplerach flow matching

![T24: Batched CFG i stałe poza pętlą w samplerach flow matching](lucasjinreal--crane/t24.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`ed1108adfb1d`](https://github.com/lucasjinreal/Crane/commit/ed1108adfb1d653d245890a72feed1a47302eca9) CFG w jednym batchu w Voxtral-TTS (merge [`0e3e9cca07f8`](https://github.com/lucasjinreal/Crane/commit/0e3e9cca07f82146c2c8252d2e4c084159532441)), [`96ffe59223b7`](https://github.com/lucasjinreal/Crane/commit/96ffe59223b71f218798a1d94f41257f4aff5528) stałe i embeddingi kroku poza pętlą Eulera w VoxCPM2, [`5845d689e9a3`](https://github.com/lucasjinreal/Crane/commit/5845d689e9a399259197b63d63358f1d82355dc9) odwrotność `alpha` Snake przy ładowaniu (merge [`dcbefc4de4ee`](https://github.com/lucasjinreal/Crane/commit/dcbefc4de4ee3a79a27ef2b8643825bd7e63ad44)) |
| PR | [#41](https://github.com/lucasjinreal/Crane/pull/41) |
| unpolar | **brak**: nie ma pętli samplera; jeden forward pass na pytanie |

**Problem.** Modele TTS z flow matching liczą w każdym kroku solvera dwa przebiegi sieci (z warunkiem i bez, dla classifier-free guidance) i za każdym razem przeliczają stałe zależne tylko od wag lub od kroku.

**Mechanizm.**
- Voxtral-TTS: predykcje z warunkiem i bez jako jeden batch `[2, 3, dim]` przez 3-warstwowy transformer akustyczny; szum i token czasu liczone raz.
- VoxCPM2: baza batcha CFG budowana raz przed pętlą; przy zerowym `dt` (każdy wydany checkpoint) embedding kroku liczony raz; flaga stopu czytana na hosta co 4 łatki zamiast co krok; konfigurowalna liczba kroków (`cfm_steps`).

**Efekt.** [`ed1108adfb1d`](https://github.com/lucasjinreal/Crane/commit/ed1108adfb1d653d245890a72feed1a47302eca9): „This halves acoustic transformer passes per frame from 14 to 7”. Dla VoxCPM2 brak liczb.

**Koszty i ograniczenia.** Batch dwa razy większy w jednym przebiegu; sprawdzanie stopu co 4 łatki może policzyć do 3 łatek za dużo.

**Jak przenieść do innych silników.** W każdym samplerze iteracyjnym (dyfuzja, flow matching) batchować gałęzie CFG i wyciągać przed pętlę wszystko, co nie zależy od stanu.

**Przydatność dla unpolar.** Brak. unpolar wykonuje jeden forward pass na pytanie i nie ma pętli samplera.

### T25. DSpark speculative decoding z adaptacyjnym wyłączaniem

![T25: DSpark speculative decoding z adaptacyjnym wyłączaniem](lucasjinreal--crane/t25.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`6e05ed593d2e`](https://github.com/lucasjinreal/Crane/commit/6e05ed593d2e4c331f60e6acf2a602d6c287cbc7) DSpark na CUDA, [`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e) Metal, [`459e569fea61`](https://github.com/lucasjinreal/Crane/commit/459e569fea61dba440a484d0e7d12a9b8d36866f) SYCL, [`9761c747372d`](https://github.com/lucasjinreal/Crane/commit/9761c747372dc2edba7ee236f86a705c162cc48d) kernel `dspark.cu` (wszystkie w merge'u [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10)) |
| PR | [#193](https://github.com/lucasjinreal/Crane/pull/193) |
| unpolar | **brak**: speculative decoding; nic nie jest generowane |

**Problem.** Dekodowanie małego modelu (MiniCPM-V 4.7 1B) jest ograniczone kosztem jednego kroku; sprawdzenie wielu tokenów naraz kosztuje niewiele więcej niż jeden krok.

**Mechanizm.** Pięciowarstwowy drafter czyta stany ukryte modelu docelowego i ma głowę Markowa. README: „Crane drafts 15 tokens per round, verifies them with the target in one pass, and accepts the matching prefix — **greedy output is unchanged**”. Wyłączanie adaptacyjne: „it times a plain decode step once, compares the measured acceptance (tokens per round) to the break-even `round cost / plain-step cost`, and while speculation is losing it decodes plainly in stretches of 32–128 tokens”. Weryfikacja bloku 16 tokenów korzysta z fuzowanej ścieżki GDN ([T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach)).

**Efekt.** README (MiniCPM-V 4.7 1B):
- RTX 3090: BF16 „~245 (2.1–2.2x)”, GGUF Q8_0 „~245 (1.3x)”, Q4_K_M „~277 (1.44x)”;
- M3 Pro: Q8_0 plain „~90”, kod „1.18x”, matematyka „1.9–2.2x”, proza „0.85x (adaptive)”;
- Arc Pro B70: F16 kod „2.3x”, matematyka „4.3x”.
„A round costs ~10 ms (BF16) / ~11 ms (GGUF) to verify and ~3 ms to draft; a plain quantized decode step is only ~5 ms”.

**Koszty i ograniczenia.** Na wagach skwantyzowanych spekulacja opłaca się dopiero od ok. 3 zaakceptowanych tokenów na rundę; na prozie bywa wolniejsza od zwykłego dekodowania.

**Jak przenieść do innych silników.** Spekulacja z drafterem na stanach ukrytych celu i z pomiarem progu opłacalności w trakcie działania; bez progu potrafi spowolnić generowanie.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów.

### T26. Backend i typ danych na Apple Silicon

![T26: Backend i typ danych na Apple Silicon](lucasjinreal--crane/t26.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`7c3c7597353a`](https://github.com/lucasjinreal/Crane/commit/7c3c7597353a86087b7a8ca4b8a58a5a01bef23e) `metal` na aarch64 macOS i `accelerate` na x86 przez `target.cfg`, [`53443752d5d9`](https://github.com/lucasjinreal/Crane/commit/53443752d5d9bf698e5ca86f970d6860f8c739aa) F16 na CPU Maca, [`337cfe2f780a`](https://github.com/lucasjinreal/Crane/commit/337cfe2f780a509f2267b3676dcefd123d82c93c) `metal` dla `candle-nn` (merge [`bb3de24bba68`](https://github.com/lucasjinreal/Crane/commit/bb3de24bba681453f6e4e1851be749605ff9ec92)), [`5f78df0c0c15`](https://github.com/lucasjinreal/Crane/commit/5f78df0c0c15bc5aebcdef565926bb744bfe9a4a) jawne cechy `metal` i `accelerate`, [`c2da58288fba`](https://github.com/lucasjinreal/Crane/commit/c2da58288fbae6447699f0d1155f0f3233b69fcf) F16 domyślnie dla Qwen 3.5 na Metal (merge [`2995a22dbd03`](https://github.com/lucasjinreal/Crane/commit/2995a22dbd03a12d93c3dce09ffcf71f14821484)), [`4a54872afe74`](https://github.com/lucasjinreal/Crane/commit/4a54872afe7428fa77bc93e1a191d9695b9c41ff) F16 domyślnie dla wszystkich modeli na Metal, [`4a3f703075d7`](https://github.com/lucasjinreal/Crane/commit/4a3f703075d710c4cfc3452f143e3446b2397005) `lm_head` w F32 przy obliczeniach F16 (merge [`c4f7574197e2`](https://github.com/lucasjinreal/Crane/commit/c4f7574197e2106df5d02c955cb117fcb4879c08)), [`70ad5aa8b373`](https://github.com/lucasjinreal/Crane/commit/70ad5aa8b373c01e06548197305024deeebf659b) bez F16 dla Qwen3-ASR na ROCm (merge [`37186c160865`](https://github.com/lucasjinreal/Crane/commit/37186c1608655ef8c7a165bdaa9e54b572b10868)) |
| PR | [#27](https://github.com/lucasjinreal/Crane/pull/27) |
| unpolar | **brak**: wagi Q8_0 liczy ggml, nie Candle; pomiary Crane na Apple dotyczą dekodowania wag F32 i F16 |

**Problem.** Pierwsza wersja Crane włączała `accelerate` bezwarunkowo i liczyła w F32.

**Mechanizm.**
- [`7c3c7597353a`](https://github.com/lucasjinreal/Crane/commit/7c3c7597353a86087b7a8ca4b8a58a5a01bef23e): trzy tabele `[target.'cfg(...)'.dependencies]`: na aarch64 macOS `candle-core` z cechą `metal`, na x86 macOS z `accelerate`, poza macOS bez cech. Interpretacja z kodu Candle 0.11.1: na Apple Silicon bez `accelerate` matmul na CPU idzie przez crate `gemm` (wielowątkowy, obsługuje F16).
- [`53443752d5d9`](https://github.com/lucasjinreal/Crane/commit/53443752d5d9bf698e5ca86f970d6860f8c739aa): `DType::F16` zamiast F32 w programie demonstracyjnym, nadal na `Device::Cpu`.
- [`5f78df0c0c15`](https://github.com/lucasjinreal/Crane/commit/5f78df0c0c15bc5aebcdef565926bb744bfe9a4a): `install.sh` i CI na macOS budują z `--features "metal,accelerate"`. Candle z `accelerate` odrzuca matmul F16 na CPU („the accelerate backend does not support f16 matmul”), więc przepis z README z 2025 r. (F16 na CPU) przestał pasować do domyślnego buildu (interpretacja; serwer na CPU używa F32).
- [`4a54872afe74`](https://github.com/lucasjinreal/Crane/commit/4a54872afe7428fa77bc93e1a191d9695b9c41ff): F16 domyślnie dla wszystkich modeli na Metal. Usunięty komentarz ostrzegał, że F16 „has less range than the BF16 most checkpoints are trained in, and models with large intermediate activations (e.g. Gemma) can overflow to inf/NaN”.
- [`4a3f703075d7`](https://github.com/lucasjinreal/Crane/commit/4a3f703075d710c4cfc3452f143e3446b2397005): przy obliczeniach F16 `lm_head` liczy w F32, bo logity „routinely exceed F16's ~65504 max, overflowing to Inf”.

**Efekt.** README z [`7c3c7597353a`](https://github.com/lucasjinreal/Crane/commit/7c3c7597353a86087b7a8ca4b8a58a5a01bef23e) i [`53443752d5d9`](https://github.com/lucasjinreal/Crane/commit/53443752d5d9bf698e5ca86f970d6860f8c739aa) (M1, Qwen2.5-0.5B, dekodowanie): F32 „mac M1 metal 17.5 t/s” i „mac M1 cpu 14 t/s”, F16 „mac M1 metal 16 **35 t/s**”, PyTorch „6.9 t/s”. Fakt z kodu: oba commity liczą na `Device::Cpu`, więc kolumna „metal” to CPU przez crate `gemm`, a kolumna „cpu” to CPU przez Accelerate `sgemm_`. README z [`9d05b3dbcc5a`](https://github.com/lucasjinreal/Crane/commit/9d05b3dbcc5a1b4d1b9631f6648ff5618292b1da): Qwen3.5-0.8B na Apple Silicon „~2.0 GB (F16, new default) / ~3.7 GB (old F32 default)”.

**Koszty i ograniczenia.** F16 na Metal zwiększa ryzyko przepełnienia (stąd poprawki `lm_head` i wyjątek dla Qwen3-ASR na ROCm); na Metal skwantyzowany matmul Candle wymaga wejścia F32, więc warstwy GGUF płacą rzutowania F16↔F32 (interpretacja z kodu Candle).

**Jak przenieść do innych silników.** Wybór backendu przez `target.cfg` daje działający build bez flag, ale łatwo przy nim po cichu zgubić BLAS dla CPU; tabele szybkości trzeba opisywać faktycznym urządzeniem i typem obliczeń.

**Przydatność dla unpolar.** Brak.
- Wagi Q8_0 liczy ggml: kernele Q8_0 na CPU, a w prefillu z `GGML_BLAS=ON` także `cblas_sgemm` z Accelerate, gdy wszystkie wymiary `mul_mat` mają co najmniej 32 (`ggml-blas.cpp` dekwantyzuje wtedy wagi do F32 przez `to_float`). Candle i crate `gemm` nie biorą w tym udziału.
- Pomiary Crane na M1 dotyczą dekodowania wag F32 i F16, a unpolar nie dekoduje i nie używa wag F16.

### T27. Backendy CUDA, ROCm i SYCL z jednym źródłem kerneli

![T27: Backendy CUDA, ROCm i SYCL z jednym źródłem kerneli](lucasjinreal--crane/t27.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`8d7df993f55f`](https://github.com/lucasjinreal/Crane/commit/8d7df993f55f78c60bf7912a4b2a4d4048a8e559) cechy `cuda`, `cudnn`, `flash-attn`, `mkl`; [`317f70fc3ce5`](https://github.com/lucasjinreal/Crane/commit/317f70fc3ce53ebbea81e284270ddd273df5064b) eksperymentalny build ROCm, [`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51) kernele `.cu` przez `hipcc` przy pierwszym użyciu, [`1d05d6624077`](https://github.com/lucasjinreal/Crane/commit/1d05d6624077ef282baf93303bcd53f2ecd96131) TTS i ASR przestają być zmuszane do CPU na buildach GPU innych niż CUDA (merge [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e)); [`0114299fb332`](https://github.com/lucasjinreal/Crane/commit/0114299fb3323262c48f4e4aed63c4ff16e1be76) fasada `candle_backend.rs` (merge [`99a60887bdca`](https://github.com/lucasjinreal/Crane/commit/99a60887bdca16b4852b7bc953ca03c1df374e88)); [`89ce412a1967`](https://github.com/lucasjinreal/Crane/commit/89ce412a1967a106bb775aad2dca19649b692f0e) backend SYCL (merge [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5)) |
| PR | [#83](https://github.com/lucasjinreal/Crane/pull/83), [#132](https://github.com/lucasjinreal/Crane/pull/132), [#134](https://github.com/lucasjinreal/Crane/pull/134) |
| unpolar | **brak**: urządzenia Apple nie mają CUDA, ROCm ani SYCL |

**Problem.** Własne kernele Crane były tylko dla CUDA; na AMD i Intel GPU modele hybrydowe wracały do łańcuchów operacji Candle, „costing ~10 candle ops per timestep per layer” ([`4b2e32491512`](https://github.com/lucasjinreal/Crane/commit/4b2e32491512bb144a16f8e3ead6fb6ee6ff3f51)).

**Mechanizm.**
- ROCm: te same pliki `kernels/cuda/*.cu`; dla CUDA `build.rs` kompiluje je do PTX, a fork Candle dla ROCm kompiluje tekst źródła `hipcc` przy pierwszym użyciu i trzyma wynik w cache na dysku.
- Fasada ([`0114299fb332`](https://github.com/lucasjinreal/Crane/commit/0114299fb3323262c48f4e4aed63c4ff16e1be76)): workspace deklaruje `candle-core` trzy razy pod różnymi nazwami (zwykły, fork SYCL, fork ROCm), a `candle_backend.rs` wybiera `extern crate … as candle_core` według cechy, więc kod modeli się nie zmienia.
- SYCL ([`89ce412a1967`](https://github.com/lucasjinreal/Crane/commit/89ce412a1967a106bb775aad2dca19649b692f0e)): kernele `kernels/sycl/*.cpp` kompilowane `icpx` do `libcrane_gdn_sycl.so`.
- [`1d05d6624077`](https://github.com/lucasjinreal/Crane/commit/1d05d6624077ef282baf93303bcd53f2ecd96131): wcześniej na buildach Metal i ROCm modele TTS, ASR i VLM w serwerze zawsze liczyły na CPU, bo warunek brzmiał `#[cfg(not(feature = "cuda"))] { true }`.

**Efekt.** README z PR [#83](https://github.com/lucasjinreal/Crane/pull/83) (RX 7800 XT, Qwen3.5-2B-Q8_0): „prefill **183 → ~1600 t/s**, decode @ depth 2048 **15.4 → 30.6 t/s**, and peak VRAM on a 3800-token prompt drops from 99% to 69% of 16 GB” (łącznie z [T18](#t18-depthwise-conv1d-jako-k-przesuniętych-mnożeń)). SYCL: fuzowany GDN „~15% faster at decode” (Intel Arc).

**Koszty i ograniczenia.** Trzy kopie Candle w grafie zależności; buildy ROCm i SYCL wymagają `--no-default-features`; API dostępne tylko w forkach wymaga bramek `#[cfg]`.

**Jak przenieść do innych silników.** Jedno źródło kerneli w dialekcie CUDA, kompilowane do PTX lub przez `hipcc` w czasie działania, daje AMD prawie za darmo; fasada nad forkami frameworka pozwala dodać eksperymentalny backend bez zmian w kodzie modeli.

**Przydatność dla unpolar.** Brak. unpolar działa na iPhonie, iPadzie i Macu, które nie mają CUDA, ROCm ani SYCL.

## Ślepe zaułki i regresje

- **Forma blokowa GDN przegrywa poza CUDA.** Pierwsza wersja odwrotności trójkątnej (pętla 63 operacji Candle na blok) była „2.4x *slower* than the serial kernel it was meant to replace”; dopiero kernel ją uratował ([T2](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla)). Na Metal ścieżka sekwencyjna wygrywa 2,5–2,8× i forma blokowa jest tam tylko opcją. Lekcja: forma blokowa zastępuje kroki sekwencyjne matmulami i opłaca się tylko tam, gdzie kroki sekwencyjne są drogie.
- **Martwy kernel Metal.** [`4eac59909a66`](https://github.com/lucasjinreal/Crane/commit/4eac59909a664ed581a6ecef3e79b51bfba1c60b) dodał `kernels/metal/gdn.metal` z komentarzami z innego projektu; żaden kod go nie kompiluje. Działająca ścieżka Metal przyszła dwa miesiące później ([`ea65226ce41c`](https://github.com/lucasjinreal/Crane/commit/ea65226ce41ceb8e78892d006f3cd1640ae17d7e)) ([T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach)).
- **Szybkość kontra zgodność z PyTorch.** Zwinięcie normalizacji w `rms_norm` ([`f11d6da2c8e1`](https://github.com/lucasjinreal/Crane/commit/f11d6da2c8e11c32d2cccd9873b0fa641ecbbf83)) przyspieszyło dekodowanie 1,77×, a [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38) dla F16 i BF16 wrócił do łańcuchów z zaokrągleniami PyTorch. Szybkość odzyskano dopiero kernelami „ordered” z [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f) ([T3](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35), [T5](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli)).
- **`mmap` cofnięte po 4 minutach.** [#123](https://github.com/lucasjinreal/Crane/pull/123) zmergowano, a [#125](https://github.com/lucasjinreal/Crane/pull/125) cofnął go z powodu nierozwiązanych uwag o umiejscowieniu kodu; razem z nim zniknęły skwantyzowane embeddingi dla Qwen3 ([`3cd4cbded179`](https://github.com/lucasjinreal/Crane/commit/3cd4cbded179d56bc41fa1d603e0b75b1f9bf3af)). [#126](https://github.com/lucasjinreal/Crane/pull/126) wprowadził oba ponownie ([T10](#t10-mmap-pliku-gguf-jako-źródło-odczytu-wag), [T8](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze)).
- **Kopiowanie ekspertów na GPU przy każdym wywołaniu.** [`4b17b7783307`](https://github.com/lucasjinreal/Crane/commit/4b17b77833076190864221922088b2ced36beb3b) przenosił wagi wybranych ekspertów na GPU w każdym kroku; [`1c2ebc3f856c`](https://github.com/lucasjinreal/Crane/commit/1c2ebc3f856c608427b2fe4d303e2f0a5ab15d07) to wycofał: „Only the small per-expert activation slice needs to cross the device boundary” ([T13](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji)).
- **Regresja prefillu po kernelu MoE na CPU.** [`8108fb991f11`](https://github.com/lucasjinreal/Crane/commit/8108fb991f11e43e1ade965f290fa3d39ca58556): „8499 tokens took 280s (prefill_tok_s=30.3), well below the pre-batched-kernel baseline (48-55 tok/s)”; odpowiedzią było chwilowe przenoszenie warstwy na GPU przy prefillu ([T15](#t15-rozmieszczenie-ekspertów-moe-między-cpu-i-gpu-w-budżecie-vram)), z progiem „based on a single data point”.
- **Przeplatanie w schedulerze wprowadzone i cofnięte w 27 minut.** [`0ae1b8dda36e`](https://github.com/lucasjinreal/Crane/commit/0ae1b8dda36e6d1bdaedfc99dfa4b4831deda3a7) → [`36263e7d7d5f`](https://github.com/lucasjinreal/Crane/commit/36263e7d7d5f2100e396134bddaa84fe1fdcc692); ten sam pomysł wrócił w listopadzie na poziomie porcji prefillu ([`e09e4392e70f`](https://github.com/lucasjinreal/Crane/commit/e09e4392e70f7ed607f59e217c46b77f1e02f1b2)) i podniósł TTFT długiego promptu o 13–14% ([T11](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu)).
- **„Bezstratne” wywłaszczanie gubiło tokeny.** README z PR [#19](https://github.com/lucasjinreal/Crane/pull/19) twierdziło „KV eviction is lossless”, a kod obcinał sekwencję do promptu; klient dostawał do dwóch razy `max_tokens`. Naprawione w [#216](https://github.com/lucasjinreal/Crane/pull/216) ([T11](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu)).
- **Kopie KV przy wymianie.** [`1863cbe61f9c`](https://github.com/lucasjinreal/Crane/commit/1863cbe61f9c342d75a7b5a094dc6eed5184bfb1) zamienił widoki na kopie `.contiguous()`, żeby zwalniać pamięć; [`f15ce78656ba`](https://github.com/lucasjinreal/Crane/commit/f15ce78656baf7581b7b2002252162bd6fda248f) wrócił do widoków bez kopii i zwalnia referencje po przygotowaniu batcha ([T11](#t11-scheduler-serwera-z-wymianą-kv-wywłaszczaniem-i-przeplataniem-prefillu)).
- **Kwantyzacja przy ładowaniu spowolniła dekodowanie.** MuScriptor z `q4k`: „≈51 s” wobec „≈24 s” w F16, bo rzutowania przy każdym kroku dominują ([T21](#t21-kwantyzacja-wag-przy-ładowaniu-z-pominięciem-wrażliwych-tensorów)).
- **Ternary na ROCm.** PR [#164](https://github.com/lucasjinreal/Crane/pull/164): „It works, but the model is quite slow”, „12min vs 1min” ([T20](#t20-formaty-wag-nieobsługiwane-przez-candle-i-quants-i-ternary)).
- **Podwójne `-exp(A_log)`.** [`e2c0226f3c56`](https://github.com/lucasjinreal/Crane/commit/e2c0226f3c5664b713fae8861454a90592ccc82d): konwerter llama.cpp zapisuje `ssm_a` jako `-exp(A_log)`, a loader Crane liczył `-exp` drugi raz, przez co stan GDN zanikał za szybko: „negligible for short prompts but compounding catastrophically with length” ([T3](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35)).
- **Tabele szybkości z 2025 r.** Kolumna „mac M1 metal” w README była mierzona na CPU, a przepis F16 na CPU przestał działać po włączeniu `accelerate` w `install.sh` ([T26](#t26-backend-i-typ-danych-na-apple-silicon)).
- **`gpu_argmax` gubił koniec słownika.** [`47c5c2391067`](https://github.com/lucasjinreal/Crane/commit/47c5c23910671344f1fb08289a46b28308e555c8): „a partial last warp was dropped”, więc tokeny od 228 928, w tym `<|im_end|>`, nigdy nie wygrywały ([T12](#t12-sampling-na-gpu-z-odczytem-samego-indeksu-tokenu)).

## Lekcje dla innych silników

1. **Zmierzyć czas zlecania osobno od czasu ściany** (wszystkie silniki GPU z dynamicznym grafem). `CRANE_PROF` pokazał, że dekodowanie było ograniczone przez CPU (21,8 z 26,9 ms), a zwinięcie łańcuchów normalizacji dało 1,77× bez nowych kerneli ([T3](#t3-mniej-zleceń-kerneli-w-dekodowaniu-qwen35)). Następne kroki to fuzja etapów warstwy i CUDA Graphs dla ciągów warstw o stałym kształcie ([T4](#t4-fuzja-etapów-dekodowania-gdn-i-cuda-graphs)).
2. **Rekurencja linear attention jako jeden operator ze stanem w rejestrach** (wszystkie silniki z GDN, Mamba, RWKV). Na GPU daje kilkukrotne przyspieszenie wobec łańcucha operacji; formę blokową trzeba zmierzyć osobno dla każdego backendu, bo na Metal przegrywa ([T1](#t1-fuzowana-sekwencyjna-rekurencja-gated-deltanet-ze-stanem-w-rejestrach), [T2](#t2-chunked-prefill-gated-deltanet-w-formie-ut-i-port-kernela-fla)).
3. **Tablica embeddingów w formacie pliku i tied `lm_head` na tym samym buforze** (silniki GGUF z dużym słownikiem). 1,7 GiB mniej na Qwen 3.8-27B ([T8](#t8-skwantyzowana-tablica-embeddingów-i-tied-lm_head-na-tym-samym-buforze)).
4. **`mmap` liczy się tylko z tensorami używanymi w miejscu** (silniki lokalne i mobilne). Inaczej skraca jedynie ładowanie małych modeli ([T10](#t10-mmap-pliku-gguf-jako-źródło-odczytu-wag)).
5. **Cache prefiksu dla modeli hybrydowych tylko na dokładnej granicy** (serwery z Qwen 3.5, Jamba, Mamba). Stanu recurrent nie da się przyciąć, więc migawkę robi się na końcu poprzedniego promptu minus jeden token (ze względu na BPE) ([T7](#t7-ponowne-użycie-stanu-modelu-hybrydowego-przy-przedłużonym-prompcie)).
6. **Porcje prefillu z maską o szerokości kontekstu** (silniki z pełnym attention). Szczyt pamięci rośnie liniowo zamiast kwadratowo; większe porcje amortyzują dekwantyzację wag na GPU ([T6](#t6-prefill-modelu-w-porcjach-z-ograniczoną-macierzą-wyników-attention)).
7. **MoE na CPU: kwantyzacja aktywacji raz na token i podział pracy po parach** (lokalne silniki z offloadem ekspertów). Ponad dwukrotnie szybsze dekodowanie przy ekspertach na CPU ([T13](#t13-batched-kernel-moe-na-cpu-ze-wspólną-kwantyzacją-aktywacji)).
8. **Zgodność numeryczną zapisać jako listę punktów zaokrągleń i wbudować w fuzowane kernele** (silniki, które muszą zgadzać się z PyTorch). Osobne rzutowania kosztują pamięć i launche ([T5](#t5-zgodność-numeryczna-z-pytorch-i-fla-wewnątrz-fuzowanych-kerneli)).
9. **Interpreter grafu: wagi dekodowane raz, zwijanie stałych, rozpoznawanie rozłożonych wzorców** (silniki z ONNX) ([T22](#t22-optymalizator-grafu-onnx-przy-ładowaniu)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `55835189af08`; jednostką jest commit squash albo zmergowany pull request.
- Pominięte automatycznie: 18 commitów zmieniających tylko docs, CI lub testy. Pozostałe 202 przejrzane po opisie i katalogach.
- Większość commitów historii głównej to merge'e PR-ów („Merge pull request”, „Merge branch 'main'”), których tematy mało mówią. Dlatego przejrzano też tematy wszystkich 728 commitów wnoszonych przez merge'e (`<merge>^1..<merge>^2`). W raporcie linkowane są często te commity wewnętrzne; każdy z nich należy do repozytorium Crane i jest podany przy swoim merge'u z historii głównej.
- Przeczytane w całości (diff, opis PR i commity wewnętrzne): 68 z 68 kandydatów, w ośmiu przeglądach tematycznych (GDN prefill i CPU, GDN na CUDA, MoE, kwantyzacja, pamięć, serwer, ONNX i audio, backendy). Kluczowe cytaty, na których opierają się oceny dla unpolar, sprawdzono ponownie u źródła.
- Liczby pochodzą z commitów, PR-ów, README i komentarzy w kodzie; żadnej nie powtórzono. Wiele z nich nie podaje sprzętu albo modelu, co zaznaczono przy cytacie. Tabele z README z 2025 r. dotyczą CPU, mimo etykiety „metal”.
- Twierdzenia o Candle sprawdzono w źródłach `candle-core` 0.11.1 z crates.io (`quantized/gguf_file.rs`, `cpu_backend/mod.rs`).
- Do ocen dla unpolar sprawdzono pliki llama.cpp w tagu b12110: `src/llama-context.cpp`, `src/models/delta-net-base.cpp`, `src/models/qwen35.cpp`, `src/models/models.h`, `src/llama-graph.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.cpp`, listę kerneli `ggml/src/ggml-metal/kernels/`.
- Poza analizą: kod modeli bez intencji wydajnościowej (TTS, ASR, OCR, VLM), interfejs webowy serwera, zmiany w danych i skryptach pobierania.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2025-03-20 | [`7c3c7597353a`](https://github.com/lucasjinreal/Crane/commit/7c3c7597353a86087b7a8ca4b8a58a5a01bef23e) | `hardware-backends` | update speed comparasion | T26 |
| 2025-03-20 | [`53443752d5d9`](https://github.com/lucasjinreal/Crane/commit/53443752d5d9bf698e5ca86f970d6860f8c739aa) | `hardware-backends` | now mac is extremly fast! | T26 |
| 2025-03-23 | [`8d7df993f55f`](https://github.com/lucasjinreal/Crane/commit/8d7df993f55f78c60bf7912a4b2a4d4048a8e559) | `build` | update Cargo.toml support more platform | T27 |
| 2026-01-27 | [`d97c9c8b2cf3`](https://github.com/lucasjinreal/Crane/commit/d97c9c8b2cf3bcd201bba40b1d8a283d317fadba) | `tooling` | add load_img_and_resize to tensor | — |
| 2026-01-28 | [`0d3a2e4bcfd0`](https://github.com/lucasjinreal/Crane/commit/0d3a2e4bcfd00ef2a994ffbbc5f4124f54f1f38d) | `model-architecture` | add some test images, now a little bit faster! | — |
| 2026-01-28 | [`772d31530682`](https://github.com/lucasjinreal/Crane/commit/772d31530682e06f29567e4078b7d784a659b311) | `model-architecture` | extremly fast paddleocr-vl! streaming support! | — |
| 2026-02-19 | [`cafb7b1d9b4f`](https://github.com/lucasjinreal/Crane/commit/cafb7b1d9b4fc1daf23a142449fd4886f366d029) | `kernels` | feat: 加入初步的Serving支持、优化Qwen3、HunYuanDense模型推理速度 (#18) | T9, T11, T12, T16, T17 |
| 2026-02-21 | [`179fec899212`](https://github.com/lucasjinreal/Crane/commit/179fec899212054328f6eb39a77923306a3a49f8) | `memory` | feat: 完善crane-oai内存管理 (#19) | T9, T11, T16 |
| 2026-02-24 | [`1f261eb2daee`](https://github.com/lucasjinreal/Crane/commit/1f261eb2daee210109954c47a403580e2afb4953) | `sampling-output` | feat: 加入了Qwen3-TTS支持 (#21) | T12 |
| 2026-05-01 | [`bb3de24bba68`](https://github.com/lucasjinreal/Crane/commit/bb3de24bba681453f6e4e1851be749605ff9ec92) | `hardware-backends` | added support for qwen3 to the llm (#27) | T26 |
| 2026-06-30 | [`86cc5350f792`](https://github.com/lucasjinreal/Crane/commit/86cc5350f7921d0e3f6a2d792cd95ef6e9b6b206) | `attention` | Qwen3.5 / Ornith: CUDA kernel opt, K/V cache quant, tool-calling (#37) | T1, T9 |
| 2026-07-02 | [`0e3e9cca07f8`](https://github.com/lucasjinreal/Crane/commit/0e3e9cca07f82146c2c8252d2e4c084159532441) | `model-architecture` | Add support for Voxtral-TTS (#41) | T24 |
| 2026-07-13 | [`2995a22dbd03`](https://github.com/lucasjinreal/Crane/commit/2995a22dbd03a12d93c3dce09ffcf71f14821484) | `quantization` | update some utils | T21, T26 |
| 2026-07-13 | [`33cff2c713b2`](https://github.com/lucasjinreal/Crane/commit/33cff2c713b233e08fddfbb8acb519ffe5dbf94a) | `attention` | update some utils | — |
| 2026-07-20 | [`6c5e08cf844b`](https://github.com/lucasjinreal/Crane/commit/6c5e08cf844ba951d605933025f64017e60992dd) | `serving-io` | Decode ASR audio in memory (#54) | — |
| 2026-07-20 | [`3cf57298337c`](https://github.com/lucasjinreal/Crane/commit/3cf57298337c021aa75a434bd43bf83a993753ca) | `kv-cache` | crane-core: port pre-allocated KV cache to shared GqaAttention (#53) | T9 |
| 2026-07-20 | [`46ea9d924fb4`](https://github.com/lucasjinreal/Crane/commit/46ea9d924fb46f154a79539de02266920182f0b2) | `cpu-overhead` | Implement support for Qwen3-ASR (#52) | T19, T23 |
| 2026-07-31 | [`654046e25bdc`](https://github.com/lucasjinreal/Crane/commit/654046e25bdcd8668701321b54efe573a3efc570) | `graphs-compilation` | candle onnx kernel is fucking slow, we need fucking accelerate onnx kernels! | T22 |
| 2026-07-31 | [`ea0e81ac95d6`](https://github.com/lucasjinreal/Crane/commit/ea0e81ac95d69a4e1ae2b1fa3717f8ae2fadfe2f) | `cpu-overhead` | fix onnx simple_eval every single time | T22, T23 |
| 2026-07-31 | [`82409a2f15a5`](https://github.com/lucasjinreal/Crane/commit/82409a2f15a5eedac97c7954c6d8d045b9e93350) | `quantization` | Origin quantisation (#64) | — |
| 2026-08-01 | [`5fa15b05a266`](https://github.com/lucasjinreal/Crane/commit/5fa15b05a266a66aecf82a6086448020be3fbcd4) | `graphs-compilation` | Extend and modularize ONNX evaluator ops (#67) | T22 |
| 2026-08-01 | [`5f78df0c0c15`](https://github.com/lucasjinreal/Crane/commit/5f78df0c0c15bc5aebcdef565926bb744bfe9a4a) | `build` | add gguf run result | T26 |
| 2026-08-03 | [`f4a9feec1244`](https://github.com/lucasjinreal/Crane/commit/f4a9feec1244f1a6b4f51dab3012a2d7d774a55d) | `graphs-compilation` | Add support for G2P and Kokoro TTS (#62) | T22, T23 |
| 2026-08-07 | [`559c9788cf1e`](https://github.com/lucasjinreal/Crane/commit/559c9788cf1e08f467185b6d8646ccb6de7974ec) | `graphs-compilation` | ONNX optimization for Kokoro (#79) | T17, T22 |
| 2026-08-11 | [`e7a611613ff1`](https://github.com/lucasjinreal/Crane/commit/e7a611613ff18063a8696fd94176ce524a40ad1e) | `hardware-backends` | Feat/rocm support (#83) | T3, T6, T12, T18, T27 |
| 2026-08-11 | [`2b851e2a8829`](https://github.com/lucasjinreal/Crane/commit/2b851e2a88295515010ffec2c30a94b09062263f) | `batching-scheduling` | feat: chunk prefill input on inference engine (#89) | T6 |
| 2026-08-11 | [`1a499f937af8`](https://github.com/lucasjinreal/Crane/commit/1a499f937af8a4e668f25b830a5d438df1bd492b) | `memory` | added text-onlu switch to qwen3.5 vision model (#90) | — |
| 2026-08-11 | [`637efc5c3aa5`](https://github.com/lucasjinreal/Crane/commit/637efc5c3aa53e9654c061afb306b463623fc9f0) | `attention` | Fixes Voxtral running on GPU (#92) | T19 |
| 2026-08-16 | [`3354ffe8557f`](https://github.com/lucasjinreal/Crane/commit/3354ffe8557f9fc1d436cad8485b48ea985975db) | `attention` | qwen 3.8 support added (#100) | T3, T8 |
| 2026-08-17 | [`b647934d09d7`](https://github.com/lucasjinreal/Crane/commit/b647934d09d7a8949a64d623f4b099032029b162) | `quantization` | added muscriptor support (#98) | T21 |
| 2026-08-26 | [`4a54872afe74`](https://github.com/lucasjinreal/Crane/commit/4a54872afe7428fa77bc93e1a191d9695b9c41ff) | `hardware-backends` | defaults metal in f16 | T26 |
| 2026-08-29 | [`4eac59909a66`](https://github.com/lucasjinreal/Crane/commit/4eac59909a664ed581a6ecef3e79b51bfba1c60b) | `hardware-backends` | add Qwen3.5 & Qwen3.8 used GatedDeltaNetwork macOS metal kernel | T1 |
| 2026-09-14 | [`dcbefc4de4ee`](https://github.com/lucasjinreal/Crane/commit/dcbefc4de4ee3a79a27ef2b8643825bd7e63ad44) | `memory` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T8, T10, T18, T24 |
| 2026-09-15 | [`e18aabb0f586`](https://github.com/lucasjinreal/Crane/commit/e18aabb0f5864b48707a37152f0230af3e607bbb) | `memory` | crane-core: mmap GGUF weight files instead of per-tensor read_exact (#126) | T8, T10 |
| 2026-09-18 | [`48ac8fd99263`](https://github.com/lucasjinreal/Crane/commit/48ac8fd99263208ae1118faf7abf5124bfe7a9c6) | `model-architecture` | Add KugelAudio support (#128) | T18 |
| 2026-09-20 | [`3ff438a7f098`](https://github.com/lucasjinreal/Crane/commit/3ff438a7f098e8c7840738e9c39a5151355a9814) | `memory` | Fixes for crane-serve and VRAM tracing (#137) | T11 |
| 2026-09-21 | [`7ae2f9b10980`](https://github.com/lucasjinreal/Crane/commit/7ae2f9b10980d0097cde372b78949be8ed551af3) | `quantization` | ad | T20 |
| 2026-09-21 | [`8f87169d4231`](https://github.com/lucasjinreal/Crane/commit/8f87169d4231f88bf1b256963f266c820d3f4b16) | `quantization` | Boson Tenary 2 27B supported!!! | T20 |
| 2026-09-21 | [`c4f7574197e2`](https://github.com/lucasjinreal/Crane/commit/c4f7574197e2106df5d02c955cb117fcb4879c08) | `quantization` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T26 |
| 2026-09-21 | [`89e687d3b476`](https://github.com/lucasjinreal/Crane/commit/89e687d3b476f2f593da3ff7e7581d13279922fb) | `tooling` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T3 |
| 2026-09-22 | [`99a60887bdca`](https://github.com/lucasjinreal/Crane/commit/99a60887bdca16b4852b7bc953ca03c1df374e88) | `hardware-backends` | candle multiple backend support (#134) | T27 |
| 2026-09-24 | [`319b90e1bf96`](https://github.com/lucasjinreal/Crane/commit/319b90e1bf966982a32b226ef524fadcb6ff1560) | `model-architecture` | Mixture of experts (MoE) support for Crane (Qwen3 Coder) (#120) | T13, T14, T15, T16 |
| 2026-09-25 | [`d017eb8e13a7`](https://github.com/lucasjinreal/Crane/commit/d017eb8e13a7a36117b4c63471c369287d62a48f) | `kernels` | Add fused SwiGLU op with CPU and CUDA/ROCm dispatch (#152) | T17 |
| 2026-09-25 | [`37186c160865`](https://github.com/lucasjinreal/Crane/commit/37186c1608655ef8c7a165bdaa9e54b572b10868) | `tooling` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T3, T26 |
| 2026-09-26 | [`af2950a0b2ae`](https://github.com/lucasjinreal/Crane/commit/af2950a0b2ae7de3542a7d050186349f3e565cc5) | `kernels` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T3, T7, T27 |
| 2026-09-28 | [`6a11f55f3c50`](https://github.com/lucasjinreal/Crane/commit/6a11f55f3c509417d983d6eab4a8b9f92064a7ab) | `quantization` | IQ4_XS GGUFs now load through every GGUF loader in Crane (#160) | T20 |
| 2026-09-28 | [`134a48e0a164`](https://github.com/lucasjinreal/Crane/commit/134a48e0a1645fc88754690408f9e76d21f320aa) | `kernels` | SwiGLU fix (#161) | T17 |
| 2026-09-30 | [`2ee897a08e7b`](https://github.com/lucasjinreal/Crane/commit/2ee897a08e7b1df1c7cd2beca2aedd5dfe2e774d) | `quantization` | Add ROCm support for Bonsai2 Qwen3.8 27B model (#164) | T20 |
| 2026-10-01 | [`1fd9c4c3017d`](https://github.com/lucasjinreal/Crane/commit/1fd9c4c3017debf385bfa2318d06dc1da46991bd) | `model-architecture` | Speedup MoE (#157) | T13, T15, T17 |
| 2026-10-02 | [`496e01ec8be4`](https://github.com/lucasjinreal/Crane/commit/496e01ec8be4465048c9dfcc18f3b500a065952e) | `model-architecture` | Added end-to-end Qwen4-Exp/Qwen3.8-Flash-Next support (#165) | T10, T14 |
| 2026-10-04 | [`0b2e3e615f48`](https://github.com/lucasjinreal/Crane/commit/0b2e3e615f488447f62f777f0900db61a92c478a) | `quantization` | crane-core: Relax linear_fused's bit-exact tolerance to a relative one (#173) | T16 |
| 2026-10-04 | [`c78fae5f1b71`](https://github.com/lucasjinreal/Crane/commit/c78fae5f1b713a8cd03fd132842d8566801bb836) | `memory` | Fix MoE GPU-offload VRAM accounting (#172) | T15 |
| 2026-10-04 | [`322052be722e`](https://github.com/lucasjinreal/Crane/commit/322052be722ecacc8ba36b224baf9d77c3f3ecf4) | `quantization` | Add native i-quant support for RCOm (#171) | T20 |
| 2026-10-04 | [`4b5f8e797f65`](https://github.com/lucasjinreal/Crane/commit/4b5f8e797f6563fcb8e5415122e03430f77770c8) | `model-architecture` | Support for Ornith-1.5-35B MoE (#169) | T14, T16 |
| 2026-10-04 | [`268d030ac711`](https://github.com/lucasjinreal/Crane/commit/268d030ac71125c6af3834e906f72139fe46c6d7) | `memory` | crane-serve: Clamp --context to the model's native max_position_embeddings (#175) | T11 |
| 2026-10-16 | [`4c01785ac90f`](https://github.com/lucasjinreal/Crane/commit/4c01785ac90f76d20fe1bc8ea2c9d1feb103fb38) | `kernels` | strictly align qwen3.5 with torch | T5 |
| 2026-10-16 | [`a3753e760c7c`](https://github.com/lucasjinreal/Crane/commit/a3753e760c7c8f43414d6c0a6b5df57023c8d682) | `attention` | Merge branch 'main' of https://github.com/lucasjinreal/Crane | T2, T8 |
| 2026-10-18 | [`8eb918335937`](https://github.com/lucasjinreal/Crane/commit/8eb91833593751beafe9cab8dbccea505d149f10) | `model-architecture` | Minicpm-v-4.7 support (#193) | T1, T2, T14, T25 |
| 2026-10-19 | [`d374baddb4fa`](https://github.com/lucasjinreal/Crane/commit/d374baddb4fa417215f2082d4c6c476cdb79b02b) | `kernels` | add | T5 |
| 2026-10-20 | [`e30d3caba944`](https://github.com/lucasjinreal/Crane/commit/e30d3caba94403c4767bbf09f310ba2c095d9f51) | `attention` | gdn path, fla default, but need further polish single-token path for decode accelerating | T2 |
| 2026-10-20 | [`c9640623cda9`](https://github.com/lucasjinreal/Crane/commit/c9640623cda94709606188f48176c31b8355260f) | `attention` | per float aligned with torch+flashattn2+causalconv1d, 2x speed improvement | T2, T4, T5 |
| 2026-10-22 | [`3c32fbdd2906`](https://github.com/lucasjinreal/Crane/commit/3c32fbdd2906ddcd4b87252fea744adaf386f7ee) | `kernels` | perf(cuda): fuse single-token GDN decode stages (#194) | T4 |
| 2026-10-23 | [`2a39b723813a`](https://github.com/lucasjinreal/Crane/commit/2a39b723813a713f077900389e52ad453b136e4d) | `sampling-output` | fix(cuda): gpu_argmax for F32 logits and the last vocabulary blocks (#198) | T12 |
| 2026-10-24 | [`a70955d5901b`](https://github.com/lucasjinreal/Crane/commit/a70955d5901b98159b2f377c76fe6105f04dc681) | `kernels` | perf(cuda): fuse FP32 single-token GDN decode for GGUF (#199) | T4 |
| 2026-10-26 | [`3f593c045d6b`](https://github.com/lucasjinreal/Crane/commit/3f593c045d6b0606697f222ed2ddb3b0d365658f) | `graphs-compilation` | perf(qwen3_5): replay GDN layer runs as CUDA graphs in single-token decode (#201) | T4 |
| 2026-11-02 | [`81b200d0cd61`](https://github.com/lucasjinreal/Crane/commit/81b200d0cd61eb69cfba4966549d9c5c6786bdc7) | `tooling` | feat(serve): report queue time, TPOT, decode batch size and preemptions in /v1/stats (#215) | T11 |
| 2026-11-02 | [`f28295ec1318`](https://github.com/lucasjinreal/Crane/commit/f28295ec13183bed9dfa803e5a54c383e56b482a) | `batching-scheduling` | fix(serve): keep generated tokens across KV eviction and re-prefill them (#216) | T11 |
| 2026-11-16 | [`55835189af08`](https://github.com/lucasjinreal/Crane/commit/55835189af0848a180e6ed70313d59272e7c92a1) | `batching-scheduling` | perf(serve): interleave prefill chunks with decode so long prompts don't freeze running streams (#218) | T11 |
