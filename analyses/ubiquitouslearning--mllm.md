# mllm: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [UbiquitousLearning/mllm](https://github.com/UbiquitousLearning/mllm) |
| Kategoria w katalogu | Urządzenia mobilne i embedded |
| Przeanalizowany HEAD | [`beb579bcaece`](https://github.com/UbiquitousLearning/mllm/commit/beb579bcaecee1015d0d31d3a8069ed061f25e29) z 2026-12-04 |
| Historia | 2023-09-07 – 2026-12-04: 444 commity w historii głównej (first-parent) |
| Przegląd | 392 przejrzane po opisie, 52 pominięte automatycznie (51 tylko docs, CI albo testy, 1 pusty), 156 związanych z wydajnością, 156 przeczytanych w całości |
| Data analizy | 2026-12-10 |

## Najważniejsze wnioski

- Tożsamością mllm jest NPU w telefonie. Backend QNN z 2024 roku realizuje pomysł z artykułu „Fast On-device LLM Inference with NPUs” (ASPLOS 2025), który README cytuje jako pierwszy: prefill liczy się na Hexagonie Qualcomma w int8, decode na CPU, a oba modele dzielą KV cache ([T1. Prefill na NPU Qualcomm i decode na CPU ze wspólnym KV cache](#t1-prefill-na-npu-qualcomm-i-decode-na-cpu-ze-wspólnym-kv-cache)). Statyczne skale int8 wymagały naprawiania outlierów na CPU ([T2](#t2-kwantyzacja-dla-htp-statyczne-w8a8-per-tensor-z-profilowania-aktywacji-i-shadow-outliers-na-cpu-potem-w8a16-z-rotacją)) i własnych fused kerneli HTP ([T3](#t3-własne-fused-kernele-htp-rmsnorm-do-int8-supersilu-i-dequantizeadd)). Od 2026 roku cały model kompiluje się na hoście x86 do statycznych grafów HTP ([T4. QNN AOT: cały model jako statyczne grafy HTP kompilowane na hoście x86](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86)): PR [#624](https://github.com/UbiquitousLearning/mllm/pull/624) podaje dla Qwen3 1.7B na SM8650 „Prefill: 758.28 tps”.
- Produkcyjna ścieżka CPU to KleidiAI W4A8: wagi int4 spakowane offline i mapowane z pliku, aktywacje kwantyzowane dynamicznie do int8 ([T6. KleidiAI W4A8 na CPU: kafel i8mm w prefillu i wspólna kwantyzacja aktywacji projekcji](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji)). Przejście prefillu z kafla dotprod 1x8 na i8mm 4x8 dało MiniCPM5-1B na OnePlus 13T „Prefill +82.23%, TTFT -47.33%” ([#700](https://github.com/UbiquitousLearning/mllm/pull/700)). Wykrywanie i8mm działa jednak tylko na Linuksie, więc na urządzeniach Apple ta ścieżka jest wyłączona.
- W 2026 roku mllm dostał Qwen3.5 0.8B na mobilne CPU, czyli ten sam model bazowy co `basal-omni-pico`. Rekurencja Gated DeltaNet przechodzi dwa razy po każdym wierszu stanu, liczy się równolegle po głowicach, a q i k są normalizowane raz na token ([T7. Gated DeltaNet na CPU: dwa przejścia po wierszu stanu i równoległość po głowicach](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach)). Konwolucja przyczynowa przeszła na NEON i dała +30–35% prefillu na OnePlus 13T ([T8](#t8-konwolucja-przyczynowa-gdn-na-neon-cztery-kanały-naraz-historia-przesuwana-w-rejestrach)).
- Pomiary z 2026 roku mają rzadko spotykaną dyscyplinę: kolejność ABBA z przerwą, mediana, „bitwise oracle” dla każdego portu kernela i progi akceptacji zapisane przed pomiarem ([T26. Metodyka pomiarów: ABBA, bitwise oracle, benchmark harness i tracing](#t26-metodyka-pomiarów-abba-bitwise-oracle-benchmark-harness-i-tracing)). Dzięki temu PR-y zapisują też odrzucone kandydaty, np. pulę wątków budzoną zdarzeniami, która dodała do decode 10–30% ([T15](#t15-wątki-na-cpu-hpcthreadpool-z-aktywnym-czekaniem-gcd-na-apple-openmp-i-limity-wątków)).
- Historia to dwa silniki. v1 (2023–2025) w dużej części skopiował kernele ggml i llamafile ([T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)) i miał algorytmy badawcze (T22–T25). Przepisanie [#302](https://github.com/UbiquitousLearning/mllm/pull/302) w lipcu 2025 usunęło v1 w całości. W v2 sporo kodu nie ma wywołań: kafelkowy FA2 ([T13](#t13-flashattention-2-na-cpu-kafelki-fp16-z-fmlal-wariant-wierszowy-z-online-softmax-i-swa-z-sinkami)), I8GEMM z bitspack ([T11](#t11-własne-gemm-int8-per-tensor-sdot-w-v1-oraz-i8gemm-z-bitspack-u1-u7-w-v2)) i kernele SME2 ([T12](#t12-gemm-fp32-mllm_blas-accelerate-cblas_sgemm-kai-sgemm-i-nieużywane-sme2)).
- pymllm na Jetson Orin z W8A8 (CUTLASS INT8) liczy prefill 1.32–3.12 razy szybciej niż llama.cpp z Q8_0 ([T18](#t18-pymllm-na-jetsonie-w8a8-z-cutlass-int8-w4a16-marlin-scalone-projekcje-i-cuda-graphs-w-decode)).
- Ocena dla unpolar (llama.cpp b12110 na CPU iPhone'a z Accelerate i na Metalu Maca):
  - **wysoka (1):** kernel GDN z dwoma przejściami po wierszu stanu zamiast czterech pełnych przejść w b12110 (karta O08, T7).
  - **częściowa (4):** kafel i8mm w prefillu i wspólna kwantyzacja aktywacji (O06, O07, T6), wektoryzacja konwolucji GDN (O08, T8), eksperymenty z wątkami (O05, T15) oraz protokół ABBA z oracle (T26).
  - **brak (21):** cała ścieżka NPU, backendy GPU i NPU, kernele skopiowane z llama.cpp, attention i KV cache, które b12110 już ma, oraz algorytmy zmieniające model.
  - Interpretacja: mllm nie nadaje się na silnik z karty O12, bo nie ma Q8_0 w produkcyjnej ścieżce CPU i nie wykrywa i8mm na Apple. Jego wartość dla unpolar to krótki, czytelny kernel GDN na licencji MIT i pomiary na tym samym modelu.

## Architektura w skrócie

mllm to silnik inference w C++ na licencji MIT z organizacji UbiquitousLearning, której README cytuje artykuł o mllm-NPU. Historia główna ma dwie warstwy kodu:

- **v1 (`src/`, 2023–2025).** Pierwszy commit „Init” z 2023-09-07 zawiera tylko README. Kod v1 trafił do `main` jednym merge'em [#59](https://github.com/UbiquitousLearning/mllm/pull/59) (2024-01-23, 264 pliki), więc wcześniejsza historia jest niewidoczna. v1 to statyczny graf warstw z dwoma przebiegami (planowanie, potem wykonanie), formaty i kernele ggml na CPU ([T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)), backend QNN z prefillem na NPU ([T1](#t1-prefill-na-npu-qualcomm-i-decode-na-cpu-ze-wspólnym-kv-cache)), backend XNNPACK i algorytmy badawcze (T22–T25). Własny plik `.mllm` trzyma nazwy tensorów, typy i offsety.
- **v2 (`mllm/`, od [#302](https://github.com/UbiquitousLearning/mllm/pull/302) z 2025-07-21).** Przepisanie od zera: wykonanie eager z API wzorowanym na PyTorch, IR z passami i ścieżką kompilacji dla NPU ([T4](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86)), dispatcher zadań na puli stdexec, menedżer pamięci z pulą buddy ([T16](#t16-pamięć-hosta-zwalnianie-aktywacji-po-liczniku-konsumentów-pula-buddy-i-asynchroniczne-io-z-dyskiem)), plik modelu v2 mapowany przez `mmap`. Backendy: CPU (ARM NEON i KleidiAI, x86 przez Highway), QNN, OpenCL, Ascend, zalążek CUDA. Obok jest **pymllm**: część w Pythonie z serwowaniem na CUDA (Jetson Orin), zbudowana na wzór SGLang ([T18](#t18-pymllm-na-jetsonie-w8a8-z-cutlass-int8-w4a16-marlin-scalone-projekcje-i-cuda-graphs-w-decode)), oraz konwerter i quantizer modeli.

Hot path LLM na CPU w v2, w kolejności wagi:

1. Warstwy liniowe: kernel wybiera konfiguracja modelu (`linear_impl_type`), a w produkcyjnych modelach jest to KleidiAI W4A8 z dynamiczną kwantyzacją aktywacji ([T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji)). Z `MLLM_USE_BLAS` (Apple) wagi F32 idą przez Accelerate ([T12](#t12-gemm-fp32-mllm_blas-accelerate-cblas_sgemm-kai-sgemm-i-nieużywane-sme2)).
2. Warstwy GDN w Qwen3.5: konwolucja przyczynowa i rekurencja jako opy `CausalDepthwiseConv1D` i `GatedDeltaRule` ([T7](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach), [T8](#t8-konwolucja-przyczynowa-gdn-na-neon-cztery-kanały-naraz-historia-przesuwana-w-rejestrach)).
3. Attention: wierszowy FA2 (`fa2_1`) w Qwen3 albo jawne `matmul` z softmax w Qwen3.5 ([T13](#t13-flashattention-2-na-cpu-kafelki-fp16-z-fmlal-wariant-wierszowy-z-online-softmax-i-swa-z-sinkami)), KV cache `StaticCache` albo `KVHeadStaticCache` ([T9](#t9-kv-cache-w-natywnych-głowicach-kv-kernel-gqa-dla-decode-i-projekcje-zapisywane-prosto-do-cache)).
4. Wątki: makra `Parallel.hpp` z GCD na Apple, OpenMP na Androidzie i własną pulą jako domyślną w CMake ([T15](#t15-wątki-na-cpu-hpcthreadpool-z-aktywnym-czekaniem-gcd-na-apple-openmp-i-limity-wątków)).

W repozytorium jest katalog `.claude/` z instrukcjami dla agentów AI (dodany w [#640](https://github.com/UbiquitousLearning/mllm/pull/640)), a opisy PR-ów z 2026 roku są bardzo rozbudowane: tabele walidacji, mapy przeglądu, odrzucone kandydaty. Liczby w tym raporcie pochodzą z tych opisów i są cytowane z urządzeniem i modelem, które podają.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Prefill na NPU Qualcomm i decode na CPU ze wspólnym KV cache](#t1-prefill-na-npu-qualcomm-i-decode-na-cpu-ze-wspólnym-kv-cache) | brak | to ścieżka dla Hexagon NPU Qualcomma; iPhone liczy na CPU, a Neural Engine i Core ML są odrzucone dla R1 (jednostki GPU Core ML zajmowały 124 do 187 MB i liczyły wolniej niż CPU) |
| [T2. Kwantyzacja dla HTP: statyczne W8A8 per tensor z profilowania aktywacji i shadow outliers na CPU, potem W8A16 z rotacją](#t2-kwantyzacja-dla-htp-statyczne-w8a8-per-tensor-z-profilowania-aktywacji-i-shadow-outliers-na-cpu-potem-w8a16-z-rotacją) | brak | Q8_0 ma skale na bloki po 32 wartości, a ggml kwantyzuje aktywacje dynamicznie, więc nie ma nasycenia, które naprawiają warstwy shadow; statyczne skale i wagi per tensor łamią zasadę „tylko Q8_0, bez rekwantyzacji” |
| [T3. Własne fused kernele HTP: RMSNorm do int8, SuperSiLU i DequantizeAdd](#t3-własne-fused-kernele-htp-rmsnorm-do-int8-supersilu-i-dequantizeadd) | brak | kernele HVX dla Hexagona; jedyny odpowiednik na CPU (norma zapisująca wynik od razu w blokach Q8_0) ma sens dopiero po przejściu z Accelerate na iloczyny int8 (karta O07) |
| [T4. QNN AOT: cały model jako statyczne grafy HTP kompilowane na hoście x86](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86) | brak | artefakt kompilowany pod jeden Snapdragon (HTP V75, SM8650), bez odpowiednika na iPhonie, gdzie jedyną drogą do NPU byłby odrzucony Core ML |
| [T5. Recipe kwantyzacji AOT: W4A16 z LPBQ, Linear jako Conv2D 1x1, przepisania pod kwantyzację i Single Head Attention](#t5-recipe-kwantyzacji-aot-w4a16-z-lpbq-linear-jako-conv2d-1x1-przepisania-pod-kwantyzację-i-single-head-attention) | brak | wagi int4 i statyczne aktywacje 16-bitowe dla HTP, a unpolar ma tylko Q8_0 bez rekwantyzacji; podział na głowice i Conv2D zamiast Linear obchodzą zachowanie kompilatora HTP, którego CPU nie ma |
| [T6. KleidiAI W4A8 na CPU: kafel i8mm w prefillu i wspólna kwantyzacja aktywacji projekcji](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji) | częściowa | kernele biorą tylko wagi 4-bitowe, a wykrywanie i8mm działa tylko na Linuksie; zostaje pomiar, że kafel i8mm 4x8 w prefillu dał MiniCPM5-1B „Prefill +82.23%” wobec kafla dotprod 1x8, co wspiera karty O06 i O07 |
| [T7. Gated DeltaNet na CPU: dwa przejścia po wierszu stanu i równoległość po głowicach](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach) | wysoka | to op 18 z 24 warstw `qwen35`; mllm liczy krok tokenu dwoma przejściami po każdym wierszu stanu (512 B w L1) z q i k znormalizowanymi raz na token, a b12110 przechodzi cztery razy po całym stanie głowicy i normalizuje q i k osobnym opem (karta O08) |
| [T8. Konwolucja przyczynowa GDN na NEON: cztery kanały naraz, historia przesuwana w rejestrach](#t8-konwolucja-przyczynowa-gdn-na-neon-cztery-kanały-naraz-historia-przesuwana-w-rejestrach) | częściowa | konwolucja jest w każdej z 18 warstw GDN, ale zysk +30–35% mllm liczy względem własnej jednowątkowej pętli skalarnej, a `SSM_CONV` w b12110 już dzieli kanały między wątki i nie przesuwa historii; przenosi się tylko wektoryzacja po kanałach (karta O08) |
| [T9. KV cache w natywnych głowicach KV, kernel GQA dla decode i projekcje zapisywane prosto do cache](#t9-kv-cache-w-natywnych-głowicach-kv-kernel-gqa-dla-decode-i-projekcje-zapisywane-prosto-do-cache) | brak | llama.cpp od zawsze trzyma KV w `n_head_kv` głowicach i rozgłasza je w attention, kernel GQA działa tylko w decode, a kopia K/V do cache dotyczy 6 z 24 warstw `qwen35` |
| [T10. Kernele z ggml i llamafile: bloki Q4_0 i Q8_0, tinyBLAS Q8_0 x Q8_0 i przeplatany GEMM Q4_0](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0) | brak | to kopie kerneli llama.cpp (PR [#104](https://github.com/UbiquitousLearning/mllm/pull/104): „copied from” llama.cpp), więc b12110 ma je w nowszej postaci; problem unpolar to Accelerate z dekwantyzacją, a nie brak kernela Q8_0 |
| [T11. Własne GEMM int8: per-tensor sdot w v1 oraz I8GEMM z bitspack u1-u7 w v2](#t11-własne-gemm-int8-per-tensor-sdot-w-v1-oraz-i8gemm-z-bitspack-u1-u7-w-v2) | brak | kernel v1 ma jedną skalę na tensor i nie liczy bloków Q8_0, a I8GEMM w HEAD nie jest podłączony do żadnego opu i ma kafel jednowierszowy (`mr = 1`), więc w prefillu nie dzieli wag między tokeny |
| [T12. GEMM FP32: mllm_blas, Accelerate cblas_sgemm, KAI SGEMM i nieużywane SME2](#t12-gemm-fp32-mllm_blas-accelerate-cblas_sgemm-kai-sgemm-i-nieużywane-sme2) | brak | ścieżka Accelerate w mllm przyjmuje tylko wagi F32 i nie ma pomysłu na Q8_0, KAI SGEMM przepakowuje wagi przy ładowaniu, kernele SME2 są tylko kompilowane, a własne `mllm_blas` README nazywa „still relatively slow” |
| [T13. FlashAttention-2 na CPU: kafelki FP16 z FMLAL, wariant wierszowy z online softmax i SWA z sinkami](#t13-flashattention-2-na-cpu-kafelki-fp16-z-fmlal-wariant-wierszowy-z-online-softmax-i-swa-z-sinkami) | brak | b12110 ma na CPU kafelkowy FA 64×64 z pomijaniem zamaskowanych kafli, a wariant wierszowy mllm odpowiada jego ścieżce `one_chunk`; własny Qwen3.5 w mllm w ogóle nie używa FA |
| [T14. Prefix cache: radix tree po tokenach, ZenFS na mmap i radix attention ze wskaźnikami na tokeny](#t14-prefix-cache-radix-tree-po-tokenach-zenfs-na-mmap-i-radix-attention-ze-wskaźnikami-na-tokeny) | brak | zapisany stan sekwencji na iOS jest wykluczony (PERF-08), unpolar kopiuje stan elementu w pamięci przez `llama_memory_seq_cp`, a cache mllm w C++ przechowuje tylko KV, bez stanu GDN |
| [T15. Wątki na CPU: HpcThreadPool z aktywnym czekaniem, GCD na Apple, OpenMP i limity wątków](#t15-wątki-na-cpu-hpcthreadpool-z-aktywnym-czekaniem-gcd-na-apple-openmp-i-limity-wątków) | częściowa | mllm nie mierzy niczego na Apple, ale jego pomiary z telefonów (więcej lane'ów pomaga tam, gdzie są małe rdzenie; pula na zdarzeniach dodała do decode 10–30%) i domyślne GCD `dispatch_apply` na Apple to tanie eksperymenty dla karty O05 |
| [T16. Pamięć hosta: zwalnianie aktywacji po liczniku konsumentów, pula buddy i asynchroniczne I/O z dyskiem](#t16-pamięć-hosta-zwalnianie-aktywacji-po-liczniku-konsumentów-pula-buddy-i-asynchroniczne-io-z-dyskiem) | brak | ggml-alloc już planuje bufor obliczeń według czasu życia tensorów (`n_children`), a pula buddy mllm rezerwuje na start segment 128 MB i nigdy nie oddaje pamięci, co przy limicie 130 MB na iOS jest ryzykiem, nie oszczędnością |
| [T17. Kernele element-wise: szablony NEON, aproksymacje exp i sigmoid oraz Highway z dispatchem na x86](#t17-kernele-element-wise-szablony-neon-aproksymacje-exp-i-sigmoid-oraz-highway-z-dispatchem-na-x86) | brak | dispatch Highway jest w mllm wyłączony na ARM, a element-wise na NEON i aproksymacje exp to rutyna, którą ggml-cpu ma w swojej postaci (`ggml_v_expf`, `ggml_v_silu`) |
| [T18. pymllm na Jetsonie: W8A8 z CUTLASS INT8, W4A16 Marlin, scalone projekcje i CUDA graphs w decode](#t18-pymllm-na-jetsonie-w8a8-z-cutlass-int8-w4a16-marlin-scalone-projekcje-i-cuda-graphs-w-decode) | brak | kernele CUDA dla GPU NVIDIA (SM80–SM89); jedyna lekcja dla Q8_0, czyli jedna kwantyzacja aktywacji na scaloną projekcję, jest już w [T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji) |
| [T19. Chunkwise prefill GDN na CUDA w reprezentacji WY](#t19-chunkwise-prefill-gdn-na-cuda-w-reprezentacji-wy) | brak | kernel CUDA dla Jetson Orin bez pomiarów, a PR sam zaleca dla krótkich sekwencji kernel sekwencyjny; prompty unpolar mają do ok. 1000 tokenów na CPU, gdzie b12110 liczy rekurencję sekwencyjnie po tokenach |
| [T20. Backend Ascend: grafy ATB na warstwę, plugin attention z KV cache i statyczne W8A8](#t20-backend-ascend-grafy-atb-na-warstwę-plugin-attention-z-kv-cache-i-statyczne-w8a8) | brak | NPU Huawei Ascend (domyślnie Ascend310B1), którego nie ma w żadnym urządzeniu Apple |
| [T21. OpenCL i XNNPACK: kernele Q4_0 na GPU i statyczne podgrafy z wagami jako wejściami](#t21-opencl-i-xnnpack-kernele-q4_0-na-gpu-i-statyczne-podgrafy-z-wagami-jako-wejściami) | brak | OpenCL nie działa na urządzeniach Apple w ścieżce unpolar, a XNNPACK zniknął z mllm razem z v1; problem „frozen weights” (pakowanie wag przy każdej przebudowie runtime) w ggml nie występuje |
| [T22. lazy_vlm: przycinanie tokenów obrazu według uwagi i leniwe przeliczanie w decode](#t22-lazy_vlm-przycinanie-tokenów-obrazu-według-uwagi-i-leniwe-przeliczanie-w-decode) | brak | przycina tylko tokeny obrazu i zmienia wynik modelu, a unpolar ma model tekstowy z odczytami w granicy 0,01 i zakazem skracania treści elementu |
| [T23. Speculative decoding z suffix automaton i weryfikacją drzewa](#t23-speculative-decoding-z-suffix-automaton-i-weryfikacją-drzewa) | brak | unpolar niczego nie generuje (jeden prefill, softmax nad logitami opcji w ostatniej pozycji), więc nie ma kroków decode do przyspieszenia |
| [T24. MoE na telefonie: grupowanie tokenów po ekspertach i MobiMoE z prefetchem ekspertów](#t24-moe-na-telefonie-grupowanie-tokenów-po-ekspertach-i-mobimoe-z-prefetchem-ekspertów) | brak | `qwen35` ma gęste FFN we wszystkich 24 warstwach, więc nie ma ekspertów do grupowania ani ładowania |
| [T25. Rzadkie FFN dla modeli z ReLU i elastyczna szerokość warstw](#t25-rzadkie-ffn-dla-modeli-z-relu-i-elastyczna-szerokość-warstw) | brak | oba mechanizmy wymagają innego modelu (aktywacja ReLU albo checkpoint uczony pod cięcie szerokości), a basal ma SiLU i stałą architekturę |
| [T26. Metodyka pomiarów: ABBA, bitwise oracle, benchmark harness i tracing](#t26-metodyka-pomiarów-abba-bitwise-oracle-benchmark-harness-i-tracing) | częściowa | nic nie przyspiesza, ale kolejność ABBA z przerwą, mediana i test „bitwise oracle” dla każdego portu kernela to gotowy protokół dla kart O05–O08, uzupełniający trzy świeże procesy i granicę 0,01 |

## Oś czasu optymalizacji

- **2023-09 – 2024-01: start.** „Init” z samym README, potem [#59](https://github.com/UbiquitousLearning/mllm/pull/59) z kodem v1 (formaty i iloczyny ggml, KV cache F16, quantizer).
- **2024-03 – 2024-08: v1 na CPU i pierwsze NPU.** Nowy frontend ([#68](https://github.com/UbiquitousLearning/mllm/pull/68)), rzadkie FFN ([#86](https://github.com/UbiquitousLearning/mllm/pull/86)), MLA ([#90](https://github.com/UbiquitousLearning/mllm/pull/90)), Elastic LLaMA ([#98](https://github.com/UbiquitousLearning/mllm/pull/98)), GEMM Q4_0 i tinyBLAS z llama.cpp ([#104](https://github.com/UbiquitousLearning/mllm/pull/104)), bias w epilogu ([#109](https://github.com/UbiquitousLearning/mllm/pull/109), [#111](https://github.com/UbiquitousLearning/mllm/pull/111)), backend QNN ([#112](https://github.com/UbiquitousLearning/mllm/pull/112), 2024-08-09).
- **2024-10 – 2025-03: QNN w Module API i XNNPACK.** Profilowanie aktywacji ([#154](https://github.com/UbiquitousLearning/mllm/pull/154), [#250](https://github.com/UbiquitousLearning/mllm/pull/250)), prefill end-to-end „500+tokens/s” ([#170](https://github.com/UbiquitousLearning/mllm/pull/170)), chunki ([#191](https://github.com/UbiquitousLearning/mllm/pull/191)), potok chunków i `HeadLinear` ([#219](https://github.com/UbiquitousLearning/mllm/pull/219)), XNNPACK ([#152](https://github.com/UbiquitousLearning/mllm/pull/152)–[#177](https://github.com/UbiquitousLearning/mllm/pull/177)), GEMM int8 per tensor ([#187](https://github.com/UbiquitousLearning/mllm/pull/187)), KV cache Q8_0 ([#197](https://github.com/UbiquitousLearning/mllm/pull/197), nigdy nie włączony), MiniCPM-MoE z MobiMoE ([#217](https://github.com/UbiquitousLearning/mllm/pull/217)).
- **2025-05 – 2025-06: ostatnie zmiany v1.** Wykonanie eager na CPU z Q2_K, Q3_K i `smmla` ([#287](https://github.com/UbiquitousLearning/mllm/pull/287)), speculative decoding z suffix automaton ([#254](https://github.com/UbiquitousLearning/mllm/pull/254)).
- **2025-07 – 2025-11: przepisanie na v2.** [#302](https://github.com/UbiquitousLearning/mllm/pull/302) usuwa v1; alokator i dispatcher ([#310](https://github.com/UbiquitousLearning/mllm/pull/310)–[#325](https://github.com/UbiquitousLearning/mllm/pull/325)), element-wise na NEON ([#342](https://github.com/UbiquitousLearning/mllm/pull/342)–[#345](https://github.com/UbiquitousLearning/mllm/pull/345)), FA2 ([#357](https://github.com/UbiquitousLearning/mllm/pull/357)–[#363](https://github.com/UbiquitousLearning/mllm/pull/363), [#483](https://github.com/UbiquitousLearning/mllm/pull/483)), Accelerate i `mllm_blas` ([#364](https://github.com/UbiquitousLearning/mllm/pull/364)–[#384](https://github.com/UbiquitousLearning/mllm/pull/384)), KleidiAI ([#379](https://github.com/UbiquitousLearning/mllm/pull/379), [#380](https://github.com/UbiquitousLearning/mllm/pull/380)), lazy_vlm ([#402](https://github.com/UbiquitousLearning/mllm/pull/402)–[#441](https://github.com/UbiquitousLearning/mllm/pull/441)), bitspack i I8GEMM ([#437](https://github.com/UbiquitousLearning/mllm/pull/437), [#438](https://github.com/UbiquitousLearning/mllm/pull/438)), prefix cache z ZenFS ([#457](https://github.com/UbiquitousLearning/mllm/pull/457), [#459](https://github.com/UbiquitousLearning/mllm/pull/459), [#516](https://github.com/UbiquitousLearning/mllm/pull/516)–[#524](https://github.com/UbiquitousLearning/mllm/pull/524)), QNN w v2 ([#463](https://github.com/UbiquitousLearning/mllm/pull/463)–[#555](https://github.com/UbiquitousLearning/mllm/pull/555)), `HpcThreadPool` i powrót do GCD i OpenMP ([#531](https://github.com/UbiquitousLearning/mllm/pull/531), [#540](https://github.com/UbiquitousLearning/mllm/pull/540)), SME2 włączone i wyłączone ([#533](https://github.com/UbiquitousLearning/mllm/pull/533), [#536](https://github.com/UbiquitousLearning/mllm/pull/536)), OpenCL ([#558](https://github.com/UbiquitousLearning/mllm/pull/558)).
- **2025-12 – 2026-03: kompilacja AOT dla NPU i nowe backendy.** QNN AOT od [#562](https://github.com/UbiquitousLearning/mllm/pull/562) do [#624](https://github.com/UbiquitousLearning/mllm/pull/624) z LPBQ, Conv2D i SHA; Ascend ([#564](https://github.com/UbiquitousLearning/mllm/pull/564), [#621](https://github.com/UbiquitousLearning/mllm/pull/621)); x86 przez Highway ([#561](https://github.com/UbiquitousLearning/mllm/pull/561), [#619](https://github.com/UbiquitousLearning/mllm/pull/619), [#641](https://github.com/UbiquitousLearning/mllm/pull/641)); `mllm-kernel` ([#634](https://github.com/UbiquitousLearning/mllm/pull/634)); infrastruktura CUDA w pymllm ([#640](https://github.com/UbiquitousLearning/mllm/pull/640)).
- **2026-04 – 2026-06: Jetson i Ascend.** W8A8 i W4A16 na Jetsonie ([#670](https://github.com/UbiquitousLearning/mllm/pull/670), [#680](https://github.com/UbiquitousLearning/mllm/pull/680)), Qwen3 na Ascend z grafami ATB ([#671](https://github.com/UbiquitousLearning/mllm/pull/671)), chunkwise GDN na CUDA ([#682](https://github.com/UbiquitousLearning/mllm/pull/682)).
- **2026-07 – 2026-09: mobilne CPU.** Qwen3.5 0.8B i 4B na CPU ([#690](https://github.com/UbiquitousLearning/mllm/pull/690), [#691](https://github.com/UbiquitousLearning/mllm/pull/691)), konwolucja GDN na NEON ([#693](https://github.com/UbiquitousLearning/mllm/pull/693)), 8 lane'ów w GDN ([#694](https://github.com/UbiquitousLearning/mllm/pull/694)), natywne GQA i kafel I8MM w prefillu ([#700](https://github.com/UbiquitousLearning/mllm/pull/700)), LFM2.5 ze wspólnym LHS ([#701](https://github.com/UbiquitousLearning/mllm/pull/701)), op `GatedDeltaRule` ([#704](https://github.com/UbiquitousLearning/mllm/pull/704)). Ostatni commit przed HEAD to poprawka bezpieczeństwa konwertera ([#712](https://github.com/UbiquitousLearning/mllm/pull/712), 2026-12-04).

## Techniki

### T1. Prefill na NPU Qualcomm i decode na CPU ze wspólnym KV cache

![T1: Prefill na NPU Qualcomm i decode na CPU ze wspólnym KV cache](ubiquitouslearning--mllm/t1.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`83d65df0669d`](https://github.com/UbiquitousLearning/mllm/commit/83d65df0669d9be866741da8e94fe146cc49f3b7) wprowadzenie backendu QNN i executora z potokiem chunków, [`adfbdfbc51e2`](https://github.com/UbiquitousLearning/mllm/commit/adfbdfbc51e22642d569ad7c44b6c9b4db5141bb) przepływ end-to-end w Module API i warmup grafów, [`c2c3c68191c3`](https://github.com/UbiquitousLearning/mllm/commit/c2c3c68191c3e4e4626c48776bf36330f267e1a6) PhoneLM i bufory bez kopii między grafami QNN i CPU, [`11a2fb2ab72b`](https://github.com/UbiquitousLearning/mllm/commit/11a2fb2ab72b55cf89427ac3832b7e4f83513bfd) prefill w wielu chunkach, [`5bc706147625`](https://github.com/UbiquitousLearning/mllm/commit/5bc706147625691b836b4944184f7c3f55e1a692) potok chunków w Module API i `HeadLinear`, [`3e186115dffc`](https://github.com/UbiquitousLearning/mllm/commit/3e186115dffcfaf5f7b76df85bc39f2daf16b39e) budowanie grafów QNN z IR w v2, [`67951819dc57`](https://github.com/UbiquitousLearning/mllm/commit/67951819dc5747d4e5487b8760a31065b291be92) prefill QNN w v2, [`58da27e235e9`](https://github.com/UbiquitousLearning/mllm/commit/58da27e235e9b961abbb3cc685330f75430bb56f) chunki po 128 tokenów i porządki w rejestracji pamięci, [`6cf710e2437a`](https://github.com/UbiquitousLearning/mllm/commit/6cf710e2437aae78963208d8e296bde7cd374ea1) prefill na NPU i decode na CPU w v2 |
| PR | [#112](https://github.com/UbiquitousLearning/mllm/pull/112), [#170](https://github.com/UbiquitousLearning/mllm/pull/170), [#179](https://github.com/UbiquitousLearning/mllm/pull/179), [#191](https://github.com/UbiquitousLearning/mllm/pull/191), [#219](https://github.com/UbiquitousLearning/mllm/pull/219), [#463](https://github.com/UbiquitousLearning/mllm/pull/463), [#485](https://github.com/UbiquitousLearning/mllm/pull/485), [#537](https://github.com/UbiquitousLearning/mllm/pull/537), [#555](https://github.com/UbiquitousLearning/mllm/pull/555) |
| unpolar | **brak**: to ścieżka dla Hexagon NPU Qualcomma; iPhone liczy na CPU, a Neural Engine i Core ML są odrzucone dla R1 (jednostki GPU Core ML zajmowały 124 do 187 MB i liczyły wolniej niż CPU) |

**Problem.** Prefill długiego promptu na CPU telefonu jest ograniczony mocą obliczeniową: mnożenia macierzy rosną z liczbą tokenów, a NPU (Hexagon Tensor Processor, HTP, w Snapdragonach) liczy mnożenia int8 znacznie taniej. NPU ma jednak kompilator statycznych grafów (stałe kształty), kwantyzację o stałych skalach i drogi start grafu, więc decode po jednym tokenie nie pasuje do niego dobrze. To jest główna teza artykułu grupy autorów „Fast On-device LLM Inference with NPUs” (ASPLOS 2025), na który powołuje się README i PR [#112](https://github.com/UbiquitousLearning/mllm/pull/112) („Empowering 1000 tokens/second on-device LLM prefilling with mllm-NPU”).

**Mechanizm.** Jedno zapytanie obsługują dwa modele z tymi samymi wagami w różnej postaci:

1. Prefill: model z wagami int8 na HTP (w v1 `qwen-1.5-1.8b-chat-int8.mllm`). Każda warstwa jest pocięta na grafy: projekcje q/k/v na NPU, potem RoPE, KV cache, QKᵀ, softmax i ·V na CPU we float, potem o_proj, residual, RMSNorm i całe FFN znowu na NPU. Embedding, końcowa norma i lm_head liczą się na CPU, przy czym lm_head tylko dla ostatniego prawdziwego tokenu (`HeadLinear` w [#219](https://github.com/UbiquitousLearning/mllm/pull/219): „only do 1 seq lm_head”).
2. Grafy QNN mają stałe kształty, więc prompt jest dopełniany do wielokrotności chunka (32, 64 albo 256 tokenów w v1, 128 w [#537](https://github.com/UbiquitousLearning/mllm/pull/537)). Grafy QNN budują się raz przy pierwszym chunku, a moduły CPU (attention z rosnącym KV cache) planują się od nowa co chunk ([#191](https://github.com/UbiquitousLearning/mllm/pull/191): „the QNN modules will not reshape & setUp in following chunks, while CPU modules still reshape & setUp”).
3. W v1 executor potokowy nakładał chunki na siebie: gdy chunk k liczył attention warstwy L na CPU, chunk k+1 mógł liczyć wcześniejszy graf na NPU (pula 4 wątków, mutex na graf, jeden graf CPU naraz).
4. Decode: osobny model CPU z wagami Q4_K albo Q4_0. Attention od początku działa na CPU, więc KV cache jest zwykłym buforem CPU, który oba modele dzielą bez kopiowania między urządzeniami. Po prefillu operacje stanowe (KV cache, RoPE, maska) przełączają się z długości dopełnionej na prawdziwą, a pierwszy token decode nadpisuje wiersze KV zapisane dla dopełnienia.
5. Wejścia i wyjścia grafów leżą w pamięci współdzielonej z DSP (`rpcmem_alloc` z `libcdsprpc.so`, rejestracja przez `memRegister` jako `QNN_MEM_TYPE_ION`), więc wyjście grafu QNN jest wejściem następnej operacji CPU bez kopii ([#179](https://github.com/UbiquitousLearning/mllm/pull/179)).

Przepisanie na v2 (2025) zachowało podział: `model.trace()` tworzy IR, moduły oznaczone jako `kQNN` stają się podgrafami (`QNNGraphBuildPass`, `QNNGraphIOTensorPass`), a [#555](https://github.com/UbiquitousLearning/mllm/pull/555) wiąże `QwenForCausalLM` (NPU, prefill) i `QwenForCausalLMCPU` (decode, Q4_0) z jednym `nn::StaticCache`. Przykład w HEAD (`examples/qwen_npu/main.cpp`) buduje graf QNN dokładnie pod długość promptu, bez chunków. Pełną kompilację całego modelu na NPU opisuje [T4](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86).

**Efekt.** Jedyna liczba w commitach: PR [#170](https://github.com/UbiquitousLearning/mllm/pull/170), „Improve QNN OP performance, which has up to 500+tokens/s prefilling speed in main_qwen_npu.cpp”, dla Qwen1.5-1.8B z prefillem na QNN i decode Q4_K na CPU. PR nie podaje urządzenia; skrypty wgrywają biblioteki `libQnnHtpV75Skel.so`, czyli HTP V75 (interpretacja: klasa Snapdragon 8 Gen 3). PR [#219](https://github.com/UbiquitousLearning/mllm/pull/219) przyznaje, że potok w Module API „is still slower than the old frontend as it splits too many graphs”.

**Koszty i ograniczenia.** Na telefonie leżą dwie pełne kopie wag (int8 dla NPU i Q4 dla CPU); README z [#250](https://github.com/UbiquitousLearning/mllm/pull/250) wymaga telefonu z co najmniej 16 GB pamięci. Prefill i decode liczą się różnie skwantyzowanymi wagami, więc KV cache z prefillu pochodzi z innego modelu numerycznego niż decode. Na warstwę przypadają dwa przejścia NPU↔CPU (48 grafów QNN dla 24 warstw w v2), attention zostaje na CPU, a dopełnianie marnuje pracę (prompt 65 tokenów przy chunku 64 liczy 128 pozycji). PR [#537](https://github.com/UbiquitousLearning/mllm/pull/537) trafił na limit pamięci rejestrowanej dla HTP: „QNN HTP device memory exhausted (~2.5GB limit)”.

**Jak przenieść do innych silników.** Wymaga drugiego układu, który mnoży int8 szybciej niż CPU i ma kompilator grafów (NPU Qualcomma, MediaTeka, Huawei). Kontrakt przekazania jest ogólny: prefill zapisuje KV cache w układzie, który decoder czyta bez konwersji, a stan wznawia się od prawdziwej długości promptu. Silniki tylko na CPU nie mają czego przenosić poza `HeadLinear`, który llama.cpp już ma (`inp_out_ids` wybiera wiersze przed lm_head).

**Przydatność dla unpolar.** Brak. iPhone nie ma HTP, a jedyny akcelerator Apple dla int8, Neural Engine, jest dla R1 odrzucony razem z Core ML: Gated DeltaNet nie ma eksportu, a jednostki GPU Core ML zajmowały 124 do 187 MB i liczyły wolniej niż CPU (M24, D30 §30.1). Na iOS jest tylko CPU, więc nie ma drugiego układu, z którym można dzielić warstwy.

### T2. Kwantyzacja dla HTP: statyczne W8A8 per tensor z profilowania aktywacji i shadow outliers na CPU, potem W8A16 z rotacją

![T2: Kwantyzacja dla HTP: statyczne W8A8 per tensor z profilowania aktywacji i shadow outliers na CPU, potem W8A16 z rotacją](ubiquitouslearning--mllm/t2.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`83d65df0669d`](https://github.com/UbiquitousLearning/mllm/commit/83d65df0669d9be866741da8e94fe146cc49f3b7) W8A8 per tensor i warstwy shadow, [`293f6d238ea6`](https://github.com/UbiquitousLearning/mllm/commit/293f6d238ea652aaffe10f89cab1917ead127ad6) skrypty profilowania aktywacji, [`adfbdfbc51e2`](https://github.com/UbiquitousLearning/mllm/commit/adfbdfbc51e22642d569ad7c44b6c9b4db5141bb) korekta shadow w NEON i próg 127×1.5, [`c2c3c68191c3`](https://github.com/UbiquitousLearning/mllm/commit/c2c3c68191c3e4e4626c48776bf36330f267e1a6) shadow tylko jako op CPU, [`ddf188bc6bd7`](https://github.com/UbiquitousLearning/mllm/commit/ddf188bc6bd764505fc24539bb440c75ae0518d4) narzędzia eksportu int8 i opis „Shadow Outlier Execution”, [`a7e3c58a1c1f`](https://github.com/UbiquitousLearning/mllm/commit/a7e3c58a1c1f4636c27d0bd9d916d17c13484b99) poprawki symulatora i progi, [`67951819dc57`](https://github.com/UbiquitousLearning/mllm/commit/67951819dc5747d4e5487b8760a31065b291be92) W8A16 per tensor z wagami po rotacji w v2 |
| PR | [#112](https://github.com/UbiquitousLearning/mllm/pull/112), [#154](https://github.com/UbiquitousLearning/mllm/pull/154), [#170](https://github.com/UbiquitousLearning/mllm/pull/170), [#179](https://github.com/UbiquitousLearning/mllm/pull/179), [#250](https://github.com/UbiquitousLearning/mllm/pull/250), [#256](https://github.com/UbiquitousLearning/mllm/pull/256), [#485](https://github.com/UbiquitousLearning/mllm/pull/485) |
| unpolar | **brak**: Q8_0 ma skale na bloki po 32 wartości, a ggml kwantyzuje aktywacje dynamicznie, więc nie ma nasycenia, które naprawiają warstwy shadow; statyczne skale i wagi per tensor łamią zasadę „tylko Q8_0, bez rekwantyzacji” |

**Problem.** HTP liczy szybko tylko na liczbach stałoprzecinkowych o stałej skali zapisanej w grafie. Aktywacje LLM mają kanały z wartościami odstającymi (outliers): jedna skala na tensor dobrana do maksimum zostawia zwykłym wartościom kilka poziomów int8, a skala dobrana do typowych wartości obcina outliery.

**Mechanizm.** v1 (2024) liczy każdą warstwę liniową jako QNN `Conv2d` z wagami int8 (jedna skala na tensor, offset 0) oraz wejściem i wyjściem int8 o stałych skalach `input_scale/127` i `output_scale/127`. Skale pochodzą z offline'owego profilowania ([#154](https://github.com/UbiquitousLearning/mllm/pull/154), [#250](https://github.com/UbiquitousLearning/mllm/pull/250)):

1. Hooki na każdym `nn.Linear` zbierają aktywacje wejść i wyjść na próbkach Pile-val (512 tokenów), a dla każdej warstwy liczą maksimum i 99,9. percentyl.
2. Jeśli maksimum jest mniejsze niż `próg × percentyl`, warstwa jest „clip”: skala = maksimum. W przeciwnym razie jest „no-clip”: skala = 99,9. percentyl, a wartości poza zakresem int8 naprawia w czasie działania warstwa shadow. Domyślny próg eksportu to 152; `eval_quantize_threshold.py` dobiera go po dokładności na LAMBADA.
3. Warstwa shadow (`CPULinearINT8Shadow`) po wyjściu grafu NPU poprawia wynik na CPU: dla każdego elementu wejścia, który przekroczył próg, dodaje poprawkę rzędu 1 `(q − clamp(q))·s_in·s_w·W[k,:]` do wszystkich kolumn wyjścia (NEON, 4 wątki); dla każdego wyjścia, które nasyciło się w int8, liczy cały iloczyn od nowa we float i podmienia wartość. W modelu Qwen1.5-1.8B shadow dostały `down_proj` warstw 1, 2 i 6.

v2 ([#485](https://github.com/UbiquitousLearning/mllm/pull/485), 2025) porzuca shadow: aktywacje idą w int16 (`W8A16`, skala wyjścia `output_scale/(2^15−1)`), a model jest zapisany „po rotacji” (`qwen1.5-1.8b-chat-rot-qnn.mllm`; README z 2025-07-30 wspomina „Rotation Quantization method for QNN backend”), co wygładza outliery przed kwantyzacją.

**Efekt.** Commity i PR nie podają pomiarów: ani dokładności W8A8 z shadow wobec bez shadow, ani kosztu korekty. README z [#154](https://github.com/UbiquitousLearning/mllm/pull/154) podaje tylko wymagania profilowania: „> 100 GB Memory Volume is suggested”.

**Koszty i ograniczenia.** Skale zależą od korpusu kalibracyjnego. Statystyka liczona na wartościach ze znakiem pomija duże ujemne outliery (interpretacja z kodu: taka warstwa może zostać „clip” i się nasycić). Każda warstwa shadow trzyma na CPU pełną macierz int8 w dwóch układach; interpretacja z wymiarów: `down_proj` Qwen1.5-1.8B to 5504×2048 int8, czyli ok. 22,5 MB na warstwę w obu kopiach. Koszt korekty zależy od danych, a każda warstwa shadow dodaje punkt synchronizacji NPU→CPU.

**Jak przenieść do innych silników.** Ma sens tam, gdzie akcelerator wymusza statyczne skale aktywacji per tensor (NPU, niektóre GEMM int8). Ogólny wzorzec „mnożenie w niskiej precyzji plus rzadka korekta w wysokiej precyzji dla outlierów” nie zależy od silnika, ale mllm nie zostawił dowodu jego dokładności. Silniki z dynamiczną kwantyzacją aktywacji na małe bloki tego problemu nie mają.

**Przydatność dla unpolar.** Brak. W ggml-cpu iloczyn z wagami Q8_0 kwantyzuje aktywacje do Q8_0 dynamicznie, z osobną skalą na każde 32 wartości, a na iOS ubatche od 32 tokenów liczy Accelerate w F32, więc outlier psuje co najwyżej swój blok i nic się nie nasyca. Wagi per tensor i stałe skale aktywacji byłyby rekwantyzacją modelu, której reguły nie dopuszczają (D20 MODEL-04).

### T3. Własne fused kernele HTP: RMSNorm do int8, SuperSiLU i DequantizeAdd

![T3: Własne fused kernele HTP: RMSNorm do int8, SuperSiLU i DequantizeAdd](ubiquitouslearning--mllm/t3.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`83d65df0669d`](https://github.com/UbiquitousLearning/mllm/commit/83d65df0669d9be866741da8e94fe146cc49f3b7) pakiet opów `LLaMAPackage` dla HTP, [`64dd7b6e78ca`](https://github.com/UbiquitousLearning/mllm/commit/64dd7b6e78cae5301b8394e16f27c3e6bac6490b) `LLaMASuperSiLU` i RMSNorm z wyjściem int8, [`c2c3c68191c3`](https://github.com/UbiquitousLearning/mllm/commit/c2c3c68191c3e4e4626c48776bf36330f267e1a6) `IRoPE` z tablicami int8, [`67951819dc57`](https://github.com/UbiquitousLearning/mllm/commit/67951819dc5747d4e5487b8760a31065b291be92) `DequantizeAdd` w v2, [`091ee540fe40`](https://github.com/UbiquitousLearning/mllm/commit/091ee540fe40fbd963c1284bb56e182dae8f75c1) przeniesienie pakietu do v2 |
| PR | [#112](https://github.com/UbiquitousLearning/mllm/pull/112), [#158](https://github.com/UbiquitousLearning/mllm/pull/158), [#179](https://github.com/UbiquitousLearning/mllm/pull/179), [#485](https://github.com/UbiquitousLearning/mllm/pull/485), [#539](https://github.com/UbiquitousLearning/mllm/pull/539) |
| unpolar | **brak**: kernele HVX dla Hexagona; jedyny odpowiednik na CPU (norma zapisująca wynik od razu w blokach Q8_0) ma sens dopiero po przejściu z Accelerate na iloczyny int8 (karta O07) |

**Problem.** Między dwoma mnożeniami na HTP aktywacja przechodzi przez kilka małych opów: dekwantyzację, aktywację, mnożenie, ponowną kwantyzację, dodanie biasu. Każdy op to osobny przebieg po tensorze `[tokeny, hidden]` w pamięci NPU, a wbudowane opy QNN nie łączą tych kroków.

**Mechanizm.** mllm dostarcza własny pakiet opów HTP (`LLaMAPackage`, budowany dla Hexagona v68 do v81 z `-mhvx -mhmx`):

- `LLaMASuperSiLU(gate int8, up int8)`: w jednym przebiegu HVX dekwantyzuje oba wejścia do fp16, liczy SiLU bramki wielomianem odcinkowym (5 tablic współczynników wybieranych przez `vlut16`, schemat Hornera w qf32), mnoży przez `up` i kwantyzuje z powrotem do int8 ze skalą `a·b·o`. Gate i up nie opuszczają int8 między dwoma Conv2d a `down_proj`.
- `RMSNorm` z wyjściem `QUInt8` zapisuje od razu wartości skwantyzowane skalą następnej warstwy, więc znika osobny op `Quantize` po normie (w `main_qwen_npu.hpp` z [#158](https://github.com/UbiquitousLearning/mllm/pull/158) zakomentowany).
- `IRoPE` trzyma tablice sin i cos w int8 i wlicza skalę poprzedniej dekwantyzacji do skali tablicy.
- `LLaMADequantizeAdd` (v2) dekwantyzuje wyjście Conv2d i dodaje bias per kanał w jednym kernelu, zamiast Conv2d z biasem.

W HEAD pakiet leży w `mllm/backends/qnn/custom-op-package/LLaMAPackage/src/ops/`. Model Qwen w v2 używa z niego RMSNorm, SiLU, kwantyzacji i `DequantizeAdd`, ale SiLU i mnożenie liczy osobno w fp32, bez SuperSiLU.

**Efekt.** Commity i PR nie podają pomiarów; „500+tokens/s” z [#170](https://github.com/UbiquitousLearning/mllm/pull/170) dotyczy całego potoku, nie pojedynczych opów.

**Koszty i ograniczenia.** Potrzebne są Qualcomm QNN SDK i Hexagon SDK, a pakiet trzeba zbudować pod każdą wersję HTP. SiLU wielomianem jest przybliżeniem bez podanej granicy błędu w kodzie.

**Jak przenieść do innych silników.** Wzorzec „operacja elementowa zapisuje wynik od razu w formacie wejścia następnego mnożenia” przenosi się na każdy backend z kwantyzowanymi aktywacjami. W ggml-cpu kwantyzacja `src1` do `vec_dot_type` dzieje się osobnym przebiegiem wewnątrz każdego `mul_mat`; norma albo SwiGLU zapisująca bloki Q8_0 zaoszczędziłaby jeden odczyt i zapis tensora F32 na warstwę (interpretacja).

**Przydatność dla unpolar.** Brak. Kernele są pisane w HVX dla Hexagona. Odpowiednik na CPU, czyli RMSNorm albo SwiGLU zapisujące bloki Q8_0, niczego dziś nie oszczędza, bo na iOS prefill od 32 tokenów idzie przez Accelerate w F32 i aktywacje w ogóle nie są kwantyzowane. Wraca dopiero jako dodatek do karty O07, jeśli unpolar przejdzie na iloczyny int8.

### T4. QNN AOT: cały model jako statyczne grafy HTP kompilowane na hoście x86

![T4: QNN AOT: cały model jako statyczne grafy HTP kompilowane na hoście x86](ubiquitouslearning--mllm/t4.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`439e3cc4bed3`](https://github.com/UbiquitousLearning/mllm/commit/439e3cc4bed39ec0c6bb3afc5de8257a8324e13a) środowisko AOT z x86 `libQnnHtp.so`, [`b13908e61573`](https://github.com/UbiquitousLearning/mllm/commit/b13908e6157304fdae86083109c212cbdee1bb20) tryb AOT dla Qwen3, opis maszyny docelowej i pierwsze passy, [`6fbccd0ce958`](https://github.com/UbiquitousLearning/mllm/commit/6fbccd0ce958cbff95c55c7abab830c64f5d431b) `LLM2QnnLoweringPass`, `SplitLLMGraphPass` i kontekst ze współdzieleniem wag, [`545677e548d8`](https://github.com/UbiquitousLearning/mllm/commit/545677e548d8f6204ee32c6fc55db70209afdc1f) wzorce lowering dla opów, [`c91c54a424af`](https://github.com/UbiquitousLearning/mllm/commit/c91c54a424af8878126d9e66e67ffaadf4712d6a) brakujące opy, [`def35d4aac4c`](https://github.com/UbiquitousLearning/mllm/commit/def35d4aac4cddcff91d23ea1904fc76313ca740) runner z grafem prefill i decode, [`bd64a2c37534`](https://github.com/UbiquitousLearning/mllm/commit/bd64a2c3753421e79642875a3132c23d6dcf3eae) zapis kontekstu i wiązanie wejść z buforami KV, [`d0a5be6f8e96`](https://github.com/UbiquitousLearning/mllm/commit/d0a5be6f8e96234adc3de63c2a83550fd838cb36) opcje finalizacji grafu HTP, [`081f408bcfc0`](https://github.com/UbiquitousLearning/mllm/commit/081f408bcfc06ba6e21f891ccaab6f7c07a62dc0) poprawki maski i pomiary |
| PR | [#562](https://github.com/UbiquitousLearning/mllm/pull/562), [#567](https://github.com/UbiquitousLearning/mllm/pull/567), [#577](https://github.com/UbiquitousLearning/mllm/pull/577), [#584](https://github.com/UbiquitousLearning/mllm/pull/584), [#596](https://github.com/UbiquitousLearning/mllm/pull/596), [#603](https://github.com/UbiquitousLearning/mllm/pull/603), [#606](https://github.com/UbiquitousLearning/mllm/pull/606), [#613](https://github.com/UbiquitousLearning/mllm/pull/613), [#624](https://github.com/UbiquitousLearning/mllm/pull/624) |
| unpolar | **brak**: artefakt kompilowany pod jeden Snapdragon (HTP V75, SM8650), bez odpowiednika na iPhonie, gdzie jedyną drogą do NPU byłby odrzucony Core ML |

**Problem.** Podział z [T1](#t1-prefill-na-npu-qualcomm-i-decode-na-cpu-ze-wspólnym-kv-cache) wraca na CPU dwa razy na warstwę, a budowanie grafów QNN na telefonie przy każdej długości promptu jest drogie. Żeby NPU stało się całym silnikiem, cały model musi być jednym grafem o znanych z góry kształtach, przygotowanym przed uruchomieniem.

**Mechanizm.** Opis w `docs/qnn_backend/aot_execute.rst` (HEAD) dzieli pracę na trzy etapy, wzorowane na „Hybrid Execution Mode” z ExecuTorcha:

1. Host, Python: kalibracja modelu PyTorch z fake-quant (QDQ), wyliczenie skal wag i zapis `.safetensors`, potem konwersja do `.mllm` (szczegóły kwantyzacji w [T5](#t5-recipe-kwantyzacji-aot-w4a16-z-lpbq-linear-jako-conv2d-1x1-przepisania-pod-kwantyzację-i-single-head-attention)).
2. Host, C++ na x86: śledzenie modelu do MLLM IR przy stałych kształtach (32 tokeny i 1 token, kontekst 1024) i passy w kolejności `MarkQnnGraph` → `OpNaming` → `MergeLLMHeadIntoMainGraph` (lm_head wchodzi do grafu NPU) → `LLMQuantRecipe` → `PTQ` → `SplitLLMGraph` → `MarkTensorIO` → `LLM2QnnLowering`. Ostatni pass emituje po jednym opie QNN na op IR i finalizuje graf x86-ową biblioteką `libQnnHtp.so` z opisem docelowego chipu (`socModel`, `arch`, VTCM 8 MB, tryb `HtpBurst`). Wynikiem jest jeden plik kontekstu QNN (`qwen3-1.7B-lpbq.bin`).
3. Telefon: `contextCreateFromBinary`, potem dwa grafy z jednego kontekstu: `model.0.s32` do prefillu (prompt w chunkach po 32 tokeny, ostatni dopełniony) i `model.0.s1` do decode. Kontekst ma włączone współdzielenie wag między grafami. Embedding (Gather na tablicy uint16), tablice RoPE, normy, attention i lm_head są w grafie NPU; CPU robi tokenizację, aktualizację maski, kopie KV i argmax.

KV cache ma układ dobrany pod statyczne kształty: K jest trzymane transponowane jako `[D, S]` (QKᵀ bez transpozycji w grafie), graf zwraca tylko nowe wpisy, a CPU dopisuje je `memcpy` do buforów w pamięci współdzielonej i ustawia nowe kolumny maski na 65535. Przy przejściu z prefillu na decode `rearrangeCache` przesuwa wszystkie wiersze, bo zmienia się ich długość (`CL − 32` na `CL − 1`). Podział modelu na kilka grafów po warstwach jest zaprojektowany, ale w HEAD działa tylko dla jednego grafu (`MLLM_RT_ASSERT_EQ(__global_split_graphs, 1)` z „FIXME: currently only support one graph!”).

**Efekt.** PR [#624](https://github.com/UbiquitousLearning/mllm/pull/624), cytat: „SM8650, chunk=32. Qwen3 1.7B, prefill 640 tokens, decode 128 tokens. w4a16kv8. Prefill: 758.28 tps, Decode: 25.84 tps”; dla Qwen2.5 3B „Prefill: 512.75 tps, Decode: 18.29 tps” (256 tokenów promptu) i „Prefill: 545.62 tps, Decode: 18.11 tps” (512 tokenów). PR nie mówi, czy to wariant z podziałem na głowice (Single Head Attention), czy bez. Interpretacja z tych liczb: 32-tokenowe wywołanie prefillu trwa ok. 42 ms, a jednotokenowe wywołanie decode ok. 38,7 ms, więc na HTP koszt wywołania prawie nie rośnie od 1 do 32 tokenów. Opcja `SHORT_DEPTH_CONV_ON_HMX_OFF` została zakomentowana z uwagą „The code below will make llm inference slow!!!” ([#616](https://github.com/UbiquitousLearning/mllm/pull/616)), bez liczb.

**Koszty i ograniczenia.** Plik kontekstu jest związany z jedną architekturą HTP i jednym SoC; długość kontekstu, rozmiar chunka i kształt modelu są zamrożone, a każda zmiana wymaga ponownej kompilacji. Ostatni chunk prefillu marnuje do 31 pozycji. Runner obsługuje tylko greedy sampling i ma zaszyte identyfikatory EOS. Ścieżka SDK QNN jest zaszyta jako domyślna (`2.41.0.251128`).

**Jak przenieść do innych silników.** Dotyczy silników z backendem NPU, który kompiluje grafy offline (QNN, NeuroPilot, Ascend). Przenośne pomysły: dwa grafy o stałych kształtach w jednym kontekście ze wspólnymi wagami, K w układzie `[D, S]`, graf zwracający tylko nowe wpisy KV i prefill w krótkich chunkach dobranych tak, żeby koszt wywołania był prawie stały. Na CPU żaden z nich nie daje zysku: ggml buduje graf dla rzeczywistej liczby tokenów w ubatchu i niczego nie dopełnia.

**Przydatność dla unpolar.** Brak. Plik kontekstu działa tylko na Hexagonie, a na iPhonie odpowiednikiem byłby model Core ML dla Neural Engine, odrzucony dla R1 (brak eksportu Gated DeltaNet, D30 §30.1). Wniosek z pomiaru (koszt wywołania prawie stały od 1 do 32 tokenów) dotyczy tylko HTP: na CPU czas prefillu rośnie z liczbą tokenów, więc nie podpowiada wyboru `n_ubatch`.

### T5. Recipe kwantyzacji AOT: W4A16 z LPBQ, Linear jako Conv2D 1x1, przepisania pod kwantyzację i Single Head Attention

![T5: Recipe kwantyzacji AOT: W4A16 z LPBQ, Linear jako Conv2D 1x1, przepisania pod kwantyzację i Single Head Attention](ubiquitouslearning--mllm/t5.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`7c7c10ca9d9a`](https://github.com/UbiquitousLearning/mllm/commit/7c7c10ca9d9a4704ccab44ea1fa55fab3779cdc6) `LLMQuantRecipePass` i specyfikacje kwantyzacji, [`35b29114dd9e`](https://github.com/UbiquitousLearning/mllm/commit/35b29114dd9ec7bbad28ebeeb0ebe7b192bb1d1e) kalibracja QDQ w PyTorch, aktywacje uint16, KV uint8 i LPBQ po stronie Pythona, [`dc57c1685704`](https://github.com/UbiquitousLearning/mllm/commit/dc57c1685704b8e45c8738c8c2bf3a2f85b7aa0b) PTQ stałych skalarnych, [`68c7c6cb3733`](https://github.com/UbiquitousLearning/mllm/commit/68c7c6cb3733fd51a109d314ef24d960eaf382fe) stałe jako tensory uint16 w IR, [`44a773661555`](https://github.com/UbiquitousLearning/mllm/commit/44a773661555f7b7b38091005d35d11a05757309) Linear zastąpiony przez Conv2D 1x1 z wagami HWIO, [`42c4c700297a`](https://github.com/UbiquitousLearning/mllm/commit/42c4c700297a68aa7241b68570d69e0560451ab0) obserwatory dla concat i stałe qparams, [`705f161ce546`](https://github.com/UbiquitousLearning/mllm/commit/705f161ce5469d7db0924191d755027ee80dc918) ponowne liczenie skal po kalibracji, [`d0a5be6f8e96`](https://github.com/UbiquitousLearning/mllm/commit/d0a5be6f8e96234adc3de63c2a83550fd838cb36) osobne specyfikacje wyjść i lm_head w LPBQ, [`fe6c4810bc02`](https://github.com/UbiquitousLearning/mllm/commit/fe6c4810bc020ded0da2a1a1c23cfe46ba81ec8d) Single Head Attention |
| PR | [#572](https://github.com/UbiquitousLearning/mllm/pull/572), [#579](https://github.com/UbiquitousLearning/mllm/pull/579), [#593](https://github.com/UbiquitousLearning/mllm/pull/593), [#594](https://github.com/UbiquitousLearning/mllm/pull/594), [#600](https://github.com/UbiquitousLearning/mllm/pull/600), [#607](https://github.com/UbiquitousLearning/mllm/pull/607), [#611](https://github.com/UbiquitousLearning/mllm/pull/611), [#613](https://github.com/UbiquitousLearning/mllm/pull/613), [#616](https://github.com/UbiquitousLearning/mllm/pull/616) |
| unpolar | **brak**: wagi int4 i statyczne aktywacje 16-bitowe dla HTP, a unpolar ma tylko Q8_0 bez rekwantyzacji; podział na głowice i Conv2D zamiast Linear obchodzą zachowanie kompilatora HTP, którego CPU nie ma |

**Problem.** W grafie, który w całości liczy się w stałym przecinku, każdy tensor potrzebuje znanej z góry skali: wagi, aktywacje, KV cache, a nawet stałe skalarne (`1/sqrt(d)`, przesunięcie maski). Do tego HTP najlepiej obsługuje wybrane opy i układy wag, więc graf trzeba zapisać tak, żeby kompilator trafił w szybkie ścieżki.

**Mechanizm.** `LLMQuantRecipePass` przypisuje każdemu tensorowi specyfikację z konfiguracji (`fallback` plus nadpisania kluczowane wyrażeniami regularnymi). Dla Qwen3-1.7B w HEAD:

- wagi projekcji i lm_head: LPBQ (Low-Power Blockwise Quantization), czyli int4 w zakresie [−7, 7] z 4-bitową skalą bloku i skalą fp32 na wiersz wyjścia; skala bloku to `scale1[o,b]·scale2[o]`, gdzie `scale2[o] = max_b(skala bloku)/16`, a `scale1 ∈ [1, 16]` (blok 16 w Qwen3-1.7B, 32 w konfiguracji Qwen2 3B);
- wszystkie aktywacje: uint16 asymetrycznie, jedna statyczna skala na tensor z kalibracji MinMax na wikitext-103;
- KV cache: uint8 z punktem zerowym 128, jedna skala na warstwę dla K i dla V;
- stałe skalarne: kwantyzowane w C++ przez `PTQPass` do jednoelementowych tensorów uint16 ([#593](https://github.com/UbiquitousLearning/mllm/pull/593)).

Przepisania grafu pod kwantyzację ([#567](https://github.com/UbiquitousLearning/mllm/pull/567), [#579](https://github.com/UbiquitousLearning/mllm/pull/579)): maska jako `where(mask, attn, rowmin(attn) − 20)` zamiast dodawania `−inf`, żeby zamaskowane wartości zostały w skalibrowanym zakresie uint16; RoPE z tablic sin i cos wybieranych `Gather` po pozycji; SiLU jako `x·sigmoid(x)`, bo sigmoid ma stałe qparams (skala 1/65536). [#600](https://github.com/UbiquitousLearning/mllm/pull/600) zastępuje każde `Linear` splotem `Conv2D` 1×1 na aktywacji `[1, 1, seq, in]` z wagami w układzie HWIO, bo kodowanie LPBQ w QNN jest „for Conv2D Only”. [#616](https://github.com/UbiquitousLearning/mllm/pull/616) dzieli attention na głowice (Single Head Attention): projekcje q/k/v stają się osobnymi Conv2D `hidden → head_dim`, każda głowica ma własną normę, RoPE, wycinek KV cache i softmax, a GQA nie powiela K i V.

**Efekt.** Commity i PR nie podają pomiarów dla recipe, LPBQ, Conv2D ani SHA. Komentarz w `compile_sha.cpp` wymienia korzyści SHA bez liczb: „Reduces QNN AOT compilation time”, „Improves HTP runtime performance”, „Enables better memory locality per head”. Pomiary całego potoku są w [T4](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86).

**Koszty i ograniczenia.** Kalibracja i konwersja wymagają PyTorcha, a model jest napisany dwa razy (Python i C++), bo nazwy punktów QDQ muszą się zgadzać. Statyczne skale aktywacji zależą od danych kalibracyjnych. Skala bloku ma tylko 16 poziomów względem maksimum wiersza, więc bloki dużo mniejsze od maksimum tracą precyzję (interpretacja z kodu: `scale1` jest obcięte do co najmniej 1). SHA mnoży liczbę opów attention przez liczbę głowic.

**Jak przenieść do innych silników.** Recipe z nadpisaniami regex i przepisania maski oraz SiLU przydają się każdemu backendowi NPU ze statycznymi skalami (ExecuTorch dla Qualcomma robi to samo z Conv2D 1×1). Na CPU: `−inf` w softmaksie F32 jest dokładne, Conv2D 1×1 to ten sam GEMM co Linear, a podział GEMM na głowice zmniejsza mnożenia i dodaje narzut wywołań.

**Przydatność dla unpolar.** Brak. unpolar ma wyłącznie wagi Q8_0 bez rekwantyzacji (D20 MODEL-04), więc LPBQ i int4 odpadają; statyczne aktywacje 16-bitowe nie mają kernela NEON (`sdot` i `smmla` biorą int8) i przesunęłyby odczyty poza kontrolę granicy 0,01. Conv2D 1×1 i SHA obchodzą zachowanie kompilatora HTP, którego ggml-cpu nie ma.

### T6. KleidiAI W4A8 na CPU: kafel i8mm w prefillu i wspólna kwantyzacja aktywacji projekcji

![T6: KleidiAI W4A8 na CPU: kafel i8mm w prefillu i wspólna kwantyzacja aktywacji projekcji](ubiquitouslearning--mllm/t6.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`80359b165043`](https://github.com/UbiquitousLearning/mllm/commit/80359b1650438dd97b547edfe8046f106bf09665) submoduł KleidiAI, [`f3c76b68e29b`](https://github.com/UbiquitousLearning/mllm/commit/f3c76b68e29b8f8a58f70c795db4ad6d37e4cfd7) kernele i pakowanie wag w quantizerze, [`585c9702de92`](https://github.com/UbiquitousLearning/mllm/commit/585c9702de928688b85c6b8699470a8c26ce6d24) ścieżka w `CPULinearOp` i `linear_impl_type`, [`d96be44dcfbf`](https://github.com/UbiquitousLearning/mllm/commit/d96be44dcfbfeeec03c00713d1d24dacdaaeecbe) kafel 1x8x32 dla Qwen2-VL, [`72f292ec635b`](https://github.com/UbiquitousLearning/mllm/commit/72f292ec635bcc71e7f7371d8b1616176228e051) konfiguracja i8mm dla Qwen3-0.6B i powrót do kafla dotprod przy M = 1, [`c44ed8017fc3`](https://github.com/UbiquitousLearning/mllm/commit/c44ed8017fc30d3a0bce1d4b1c812bc4564a9185) podział pracy na siatkę kafli (M, N), [`2c889d9073d8`](https://github.com/UbiquitousLearning/mllm/commit/2c889d9073d8b968f667eac033a15947e920b330) konfiguracja Qwen3.5-4B, [`50ad5a9b6fbe`](https://github.com/UbiquitousLearning/mllm/commit/50ad5a9b6fbea742e38b5b31776c187e50319c8e) kafel I8MM tylko w prefillu, [`ea8fa362a902`](https://github.com/UbiquitousLearning/mllm/commit/ea8fa362a902b98b92c6c022f3b8565d4e2be0b6) wspólny LHS dla q/k/v i gate/up, osobne limity wątków dla prefillu i decode |
| PR | [#344](https://github.com/UbiquitousLearning/mllm/pull/344), [#379](https://github.com/UbiquitousLearning/mllm/pull/379), [#380](https://github.com/UbiquitousLearning/mllm/pull/380), [#390](https://github.com/UbiquitousLearning/mllm/pull/390), [#482](https://github.com/UbiquitousLearning/mllm/pull/482), [#533](https://github.com/UbiquitousLearning/mllm/pull/533), [#691](https://github.com/UbiquitousLearning/mllm/pull/691), [#700](https://github.com/UbiquitousLearning/mllm/pull/700), [#701](https://github.com/UbiquitousLearning/mllm/pull/701) |
| unpolar | **częściowa**: kernele biorą tylko wagi 4-bitowe, a wykrywanie i8mm działa tylko na Linuksie; zostaje pomiar, że kafel i8mm 4x8 w prefillu dał MiniCPM5-1B „Prefill +82.23%” wobec kafla dotprod 1x8, co wspiera karty O06 i O07 |

**Problem.** Produkcyjne modele mllm na CPU (README: „w4a8” dla Qwen3, Qwen3.5, MiniCPM5, LFM2.5) mają wagi 4-bitowe. Mnożenie ich w float wymaga dekwantyzacji całej macierzy, a mnożenie int8 × int4 wymaga aktywacji w int8 i kernela, który dobrze wykorzystuje instrukcje `sdot` (dotprod) i `smmla` (i8mm).

**Mechanizm.** mllm używa mikrokerneli Arm KleidiAI `f32_qai8dxp_qsi4c32p`:

1. Wagi: offline, w `mllm-quantizer`, int4 ze skalą bf16 na blok 32 wartości, spakowane pod konkretny kafel (`kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0`) i zapisane w pliku modelu, który silnik mapuje przez `mmap`. Przy ładowaniu nic się nie przepakowuje.
2. Aktywacje: przy każdym wywołaniu kwantyzowane dynamicznie do int8 asymetrycznie, z jedną skalą i punktem zerowym na wiersz (token), i pakowane (`kai_run_lhs_quant_pack_qai8dxp_f32`). Nazwa „W4A32” w konfiguracji oznacza wejście i wyjście F32 na poziomie API; PR [#691](https://github.com/UbiquitousLearning/mllm/pull/691): „KAI Linear dynamically quantizes activations to INT8 and uses packed INT4 weights while retaining FP32 operator inputs and outputs”.
3. Kafle: dotprod `1x8` (jeden wiersz aktywacji naraz) albo i8mm `4x8` (cztery wiersze naraz, `smmla`). Od [#700](https://github.com/UbiquitousLearning/mllm/pull/700) prefill przełącza się na kafel i8mm, gdy `m >= 4` i CPU ma i8mm (`shouldUseI8mmPrefill` w `kai_w4a32_dispatch.hpp`); decode zostaje na dotprod.
4. Podział pracy: [#533](https://github.com/UbiquitousLearning/mllm/pull/533) zamienił pętlę równoległą po samych wierszach M na siatkę kafli (M, N), bo przy M = 1 cały decode liczył jeden wątek.
5. Wspólny LHS ([#701](https://github.com/UbiquitousLearning/mllm/pull/701), `ParallelLinear`): projekcje na tym samym wejściu (gate/up w FFN, q/k/v w attention) kwantyzują i pakują aktywacje raz, a wątki dzielą wspólną siatkę kafli M×N wszystkich projekcji, w prefillu i w decode. Z commita: „Generalize matmul_shared_input_m1 into matmul_shared_input with an M dimension so gate/up and q/k/v projections share one packed LHS during prefill as well as decode”. Bufor roboczy prefillu jest zwalniany, gdy M ≠ 1, bo inaczej każda z 38 scalonych projekcji LFM2.5 trzymałaby bufor prefillu do końca procesu.
6. Osobne limity wątków dla decode i prefillu (`kai_w4a32_decode_thread_cap`, `kai_w4a32_prefill_thread_cap`); dla LFM2.5 „decode 4 / prefill 6” na 8-rdzeniowym telefonie.

**Efekt.**

- [#700](https://github.com/UbiquitousLearning/mllm/pull/700), MiniCPM5-1B, OnePlus 13T: przejście „C14 → C19, Prefill-only I8MM Linear tile” dało „Prefill +82.23%, TTFT -47.33%, total duration -31.70%” (decode bez zmian, M = 1 idzie starą ścieżką). PR zastrzega, że to pomiar wcześniejszego artefaktu z tym samym kernelem, nie HEAD.
- [#701](https://github.com/UbiquitousLearning/mllm/pull/701), LFM2.5-2.6B, OnePlus 13T: dopasowane A/B po połączeniu natywnego KV cache, GQA, KAI z I8MM, planowania bez alokacji i OpenMP tylko dla KAI: prefill 16.86 → 34.32 tok/s dla 28 tokenów i 17.73 → 38.30 tok/s dla 225 tokenów („prefill +103.6% / +116.1%; decode approximately flat”). Udziału samego wspólnego LHS PR nie wydziela.
- [#693](https://github.com/UbiquitousLearning/mllm/pull/693) odrzucił dla Qwen3.5-4B „sequence-aware I8MM projection candidate”: „PP69 prefill +4.30% regression vs the ≤2% gate” (szczegóły w „Ślepe zaułki i regresje”).

**Koszty i ograniczenia.** Tylko wagi 4-bitowe: w `MLLM_KAI_SOURCES` nie ma żadnego kernela z wagami 8-bitowymi (`qsi8cx`). Wagi trzeba skwantyzować własnym quantizerem z F32 i spakować pod kafel; zmiana kafla wymaga ponownej konwersji. Kwantyzacja i pakowanie aktywacji idą szeregowo przed pętlą równoległą. `cpuSupportsI8mm()` czyta `getauxval(AT_HWCAP2)` tylko pod `__linux__`, a na iOS i macOS zwraca `false`, więc na urządzeniach Apple prefill zostaje na kafelku dotprod 1x8, chyba że konfiguracja modelu wprost poda kafel i8mm.

**Jak przenieść do innych silników.** Trzy elementy są niezależne od formatu wag: (a) w prefillu kafel, który ładuje wagi raz dla kilku tokenów (i8mm `smmla` liczy blok 2×2 iloczynów int8, kafel 4x8 bierze 4 wiersze aktywacji), zamiast kernela GEMV powtarzanego dla każdego tokenu; (b) wykrywanie i8mm w czasie działania, także na Apple (`sysctl hw.optional.arm.FEAT_I8MM`), z ręcznym kodowaniem instrukcji tam, gdzie kompilator ich nie włącza; (c) jedna kwantyzacja aktywacji na grupę projekcji czytających to samo wejście. W ggml-cpu `mul_mat` kwantyzuje `src1` do `wdata` osobno w każdym wywołaniu, więc warstwa GDN `qwen35` kwantyzuje to samo wejście cztery razy (`wqkv`, `wqkv_gate`, `ssm_beta`, `ssm_alpha`), a FFN dwa razy.

**Przydatność dla unpolar.** Częściowa. Samych kerneli nie da się użyć, bo unpolar ma tylko Q8_0, a KleidiAI w mllm nie ma wag 8-bitowych. Zostaje dowód kierunku: na Snapdragonie przejście prefillu z kafla jednowierszowego (dotprod) na czterowierszowy (i8mm) skróciło prefill MiniCPM5-1B prawie o połowę (TTFT −47.33%). Na iOS b12110 jest budowany z `GGML_NATIVE=OFF` bez `GGML_CPU_ARM_ARCH`, więc ścieżka `vec_dot_q8_0_q8_0` z `smmla` się nie kompiluje, a ubatche od 32 tokenów i tak idą przez Accelerate z dekwantyzacją do F32 (26,9 MB scratch). Kolejność kroków:

1. Karta O06: build iOS z i8mm i wyborem wariantu w czasie działania (brak i8mm na M1 to założenie, które O06 sprawdza), pomiar ms na element przy wyłączonym BLAS dla Q8_0.
2. Karta O07: porównanie iloczynów int8 z Accelerate F32 na podłogowym iPhonie, w trzech świeżych procesach, ze szczytem `phys_footprint` i odczytami w granicy 0,01 względem stock b12110.
3. Dopiero gdy O07 wygra: wspólna kwantyzacja `src1` dla czterech projekcji GDN i dwóch FFN (zmiana w grafie `qwen35` albo w `ggml_compute_forward_mul_mat`), mierzona tak samo.

### T7. Gated DeltaNet na CPU: dwa przejścia po wierszu stanu i równoległość po głowicach

![T7: Gated DeltaNet na CPU: dwa przejścia po wierszu stanu i równoległość po głowicach](ubiquitouslearning--mllm/t7.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`bd7bcf7a71b3`](https://github.com/UbiquitousLearning/mllm/commit/bd7bcf7a71b312fa427b331e3a64118ff5cae01d) ścieżka Qwen3.5-0.8B na CPU z kernelem GDN (w nim [`0310517ce242`](https://github.com/UbiquitousLearning/mllm/commit/0310517ce24236adbf7f8b7348e72ebea51192b5) wstępna normalizacja q/k w prefillu, [`2972a134492a`](https://github.com/UbiquitousLearning/mllm/commit/2972a134492a5aaed82eed146fbcd083c2567556) szybsze kopie wierszy w `ContiguousOp`, [`e2492f22bfd5`](https://github.com/UbiquitousLearning/mllm/commit/e2492f22bfd552ef1c327efb4e01e5e4c9d1bd5b) równoległość po głowicach), [`e68ad648c6a2`](https://github.com/UbiquitousLearning/mllm/commit/e68ad648c6a2a00f629a1b57aa22e5469fb39f8d) limit lane'ów 4 → 8 i poprawka use-after-free w `HpcThreadPool`, [`eef7dc2be28f`](https://github.com/UbiquitousLearning/mllm/commit/eef7dc2be28f54d5ee5d8079a8d3d1989878d31d) rekurencja jako op `GatedDeltaRule` (refaktor bez zmiany wydajności) |
| PR | [#690](https://github.com/UbiquitousLearning/mllm/pull/690), [#694](https://github.com/UbiquitousLearning/mllm/pull/694), [#704](https://github.com/UbiquitousLearning/mllm/pull/704) |
| unpolar | **wysoka**: to op 18 z 24 warstw `qwen35`; mllm liczy krok tokenu dwoma przejściami po każdym wierszu stanu (512 B w L1) z q i k znormalizowanymi raz na token, a b12110 przechodzi cztery razy po całym stanie głowicy i normalizuje q i k osobnym opem (karta O08) |

**Problem.** Warstwa Gated DeltaNet (GDN) w Qwen3.5 trzyma dla każdej głowicy macierz stanu S o wymiarze 128 × 128 (64 KiB w F32) i aktualizuje ją po każdym tokenie: S ← decay·S + k ⊗ δ, gdzie δ = β·(v − decay·Sᵀk), a wyjście to Sᵀq. Rekurencja ma niską intensywność arytmetyczną (kilka FMA na element stanu), więc czas zależy od tego, ile razy kernel przechodzi po S i czy dane są w L1. W Qwen3.5-0.8B 18 z 24 warstw to GDN, z 16 głowicami po 128 wymiarów.

**Mechanizm.** Kernel `gatedDeltaRuleF32` (`mllm/backends/cpu/kernels/common/gdn/gated_delta_net.cpp`, MIT) od pierwszej wersji w [#690](https://github.com/UbiquitousLearning/mllm/pull/690) liczy token wiersz po wierszu stanu (wiersz j to 128 floatów, 512 B):

1. `decayAndDotNormalized`: jedno przejście po wierszu mnoży go przez decay, zapisuje i liczy iloczyn z k̂; δ = β·(v[j] − iloczyn) zostaje w rejestrze.
2. `updateAndDotNormalized`: drugie przejście po tym samym wierszu, który jest jeszcze w L1, dodaje δ·k̂, zapisuje i od razu liczy iloczyn z q̂, czyli wyjście out[j].

Cały stan przechodzi więc przez L1 raz na token, z dwoma dostępami do każdego wiersza zaraz po sobie. Bramka liczy się w kernelu (g = −exp(A_log)·softplus(a + dt_bias), decay = exp(g), β = sigmoid(b)). Commit [`0310517ce242`](https://github.com/UbiquitousLearning/mllm/commit/0310517ce24236adbf7f8b7348e72ebea51192b5) („pre-normalize Qwen3.5 GDN prefill heads”) liczy normalizację L2 q i k ze skalą 1/√d raz na token i głowicę klucza: we wspólnym buforze, gdy kilka głowic wartości dzieli głowicę klucza (Hk < Hv, Qwen3.5-4B), albo w buforze na stosie lane'u, gdy S > 1. Wcześniej skale mnożyły k i q przy każdym ze 128 wierszy.

Równoległość dodał [`e2492f22bfd5`](https://github.com/UbiquitousLearning/mllm/commit/e2492f22bfd552ef1c327efb4e01e5e4c9d1bd5b): zadania to pary (batch, value_head), lane'ów jest `min(wątki, zadania, rdzenie dostępne przez sched_getaffinity, limit)`, zadanie t idzie na lane t mod lanes, a warstwa kończy się jedną barierą. Równoległość działa tylko w prefillu (S > 1) i przy pracy ≥ 65 536 elementów stanu; decode liczy się szeregowo. [#694](https://github.com/UbiquitousLearning/mllm/pull/694) podniósł limit z 4 do 8 lane'ów; wynik jest bit w bit ten sam, bo zadania mają rozłączne stany.

Dla porównania b12110 (`ggml_compute_forward_gated_delta_net_one_chunk` w `ggml-cpu/ops.cpp`) robi na token i głowicę cztery osobne przejścia po całym stanie 64 KiB: `ggml_vec_scale_f32`, 128 × `ggml_vec_dot_f32` z k, 128 × `ggml_vec_mad_f32` i 128 × `ggml_vec_dot_f32` z q. Normalizację L2 q i k liczy wcześniej osobny op grafu (`build_gdn_l2_norm`), a bramkę łańcuch add, softplus i mul. Głowice dzieli między wszystkie wątki dynamicznie (4 kawałki na wątek), więc limit lane'ów z mllm nie ma tam odpowiednika.

**Efekt.**

- [#690](https://github.com/UbiquitousLearning/mllm/pull/690), Pixel 9 Pro XL, Qwen3.5-0.8B, pomiar przypięty do commita równoległości po głowicach: „prefill median: 2,839,778 us → 2,238,819.5 us (`1.2684x`, 21.16% lower)”, z identycznymi tokenami wyjścia. PR nie nazywa bazy; interpretacja: to stan sprzed `e2492f22`, czyli rekurencja bez równoległości po głowicach.
- [#694](https://github.com/UbiquitousLearning/mllm/pull/694), prefill Qwen3.5-0.8B w ms, kolejność ABBA, mediana: OnePlus 13T (SM8750) 21 tokenów 198 → 193 (−2.5%), 56 tokenów 507 → 480 (−5.3%); Pixel 9 Pro XL (Tensor G4) 21 tokenów 416 → 353 (−15.1%), 56 tokenów 1087 → 927 (−14.8%). PR tłumaczy różnicę: Pixel ma „4× Cortex-A520 small cores; with 4 lanes only 4 cores ran”, a OnePlus 8 jednakowych rdzeni Oryon.
- Samego schematu dwóch przejść mllm nie zmierzył osobno, bo był w kernelu od początku. Ten sam schemat zmierzył MNN na Qwen3.5-0.8B (macOS arm64, 4 wątki, prompt 265 tokenów): prefill +10.36% w FP32 ([raport MNN, T10](alibaba--mnn.md#t10-gated-deltanet-na-cpu-fused-kernel-mnnfusedgateddelta-z-dwoma-przejściami-po-stanie)).

**Koszty i ograniczenia.** Stan jest w F32 i tak zostaje (MNN ma wersję FP16, [raport MNN, T11](alibaba--mnn.md#t11-cała-warstwa-gated-deltanet-w-fp16-na-armv82-łącznie-ze-stanem-rekurencyjnym)). Kernel jest pisany w intrinsics NEON tylko dla AArch64; reszta idzie pętlą skalarną. Równoległość jest po głowicach, więc przy 16 głowicach i 8 lane'ach każdy lane ma 2 głowice, a więcej rdzeni nie pomoże. [#694](https://github.com/UbiquitousLearning/mllm/pull/694) odrzucił też „recurrence algebraic rewrites (rejected tolerance track)”, czyli przepisania algebraiczne, które zmieniały wynik ponad tolerancję.

**Jak przenieść do innych silników.** Każdy silnik z rekurencyjnym GDN na CPU może przepisać krok tokenu tak, jak mllm: pętla po wierszach stanu w układzie, w którym wiersz jest ciągły w pamięci, dwa przejścia po wierszu zaraz po sobie, q i k znormalizowane raz na token. To prostsza wersja niż kawałki kolumn w asm MNN i działa przy dowolnym d_k podzielnym przez 4. ik_llama.cpp zrobił to samo niezależnie ([raport ik_llama.cpp, T11](ikawrakow--ik_llama.cpp.md#t11-fused-delta-net-na-cpu-rekurencja-gated-deltanet-w-dwóch-przejściach-po-stanie)).

**Przydatność dla unpolar.** Wysoka. 18 z 24 warstw `qwen35` liczy ten op w każdym prefillu stanu elementu (256 tokenów, ok. 1,1 s na podłogowym iPhonie) i pytania. Stan w b12110 jest już transponowany (`s_out[j*S_v + i]`), więc wiersz j jest ciągły tak jak w mllm, a przepisanie jest lokalne. Interpretacja: jeśli stan głowicy (64 KiB) mieści się w L1D rdzenia, zysk z mniejszej liczby przejść może być mniejszy niż na rdzeniach z mniejszym L1, dlatego zaczyna się od profilu. Kroki (karta O08):

1. Profil per op na iPhone Air: udział `GATED_DELTA_NET` i `L2_NORM` w czasie elementu.
2. W `ggml_compute_forward_gated_delta_net_one_chunk` zastąpić cztery pętle jedną pętlą po wierszach j z dwoma przejściami (`vfmaq_f32`, akumulacja w rejestrach), przy niezmienionym układzie stanu i wątkowaniu po głowicach.
3. Opcjonalnie wciągnąć normalizację L2 q i k do kernela (jak `0310517c`), co usuwa dwa opy grafu na warstwę GDN.
4. Zmierzyć ms na element w trzech świeżych procesach i odczyty w granicy 0,01 względem stock b12110; inna kolejność sumowania zmieni odczyty, więc granicę trzeba sprawdzić, a nie zakładać.

### T8. Konwolucja przyczynowa GDN na NEON: cztery kanały naraz, historia przesuwana w rejestrach

![T8: Konwolucja przyczynowa GDN na NEON: cztery kanały naraz, historia przesuwana w rejestrach](ubiquitouslearning--mllm/t8.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`bd7bcf7a71b3`](https://github.com/UbiquitousLearning/mllm/commit/bd7bcf7a71b312fa427b331e3a64118ff5cae01d) pierwsza, skalarna wersja `depthwiseCausalConvF32`, [`9a0a21ded856`](https://github.com/UbiquitousLearning/mllm/commit/9a0a21ded8567076c37edb17f91f639a031500a3) ścieżka NEON dla K = 4, [`ea8fa362a902`](https://github.com/UbiquitousLearning/mllm/commit/ea8fa362a902b98b92c6c022f3b8565d4e2be0b6) przeniesienie do `kernels/common/causal_conv` i wariant K = 3 dla LFM2 |
| PR | [#690](https://github.com/UbiquitousLearning/mllm/pull/690), [#693](https://github.com/UbiquitousLearning/mllm/pull/693), [#701](https://github.com/UbiquitousLearning/mllm/pull/701) |
| unpolar | **częściowa**: konwolucja jest w każdej z 18 warstw GDN, ale zysk +30–35% mllm liczy względem własnej jednowątkowej pętli skalarnej, a `SSM_CONV` w b12110 już dzieli kanały między wątki i nie przesuwa historii; przenosi się tylko wektoryzacja po kanałach (karta O08) |

**Problem.** Przed rekurencją każda warstwa GDN liczy konwolucję depthwise 1D z jądrem K = 4 po kanałach q, k i v (6144 kanały w 0.8B) i trzyma historię 3 ostatnich wartości na kanał. Pierwsza wersja w mllm szła pętlą skalarną po tokenach i kanałach w jednym wątku, a po każdym tokenie przesuwała historię kanału w pamięci.

**Mechanizm.** [#693](https://github.com/UbiquitousLearning/mllm/pull/693) dodaje ścieżkę AArch64 dla K = 4. Historia ma układ `[B, C, 3]`, a wagi `[C, 4]`, czyli wartości kolejnych kanałów leżą obok siebie z krokiem 3 albo 4. `vld3q_f32` rozplata historię czterech sąsiednich kanałów na trzy rejestry (h0, h1, h2, każdy z 4 kanałami), a `vld4q_f32` wagi na cztery. Wyjście to `x·w3`, potem trzy `vfmaq_f32` z h0·w0, h1·w1, h2·w2, w tej samej kolejności co w pętli skalarnej, więc wynik jest bit w bit identyczny (test „bitwise oracle” to sprawdza). Nowa historia (h1, h2, x) wraca do pamięci jednym `vst3q_f32`. Kanały poza wielokrotnością 4 i K ≠ 4 idą starą pętlą. Funkcja nadal działa w jednym wątku. [#701](https://github.com/UbiquitousLearning/mllm/pull/701) przeniósł ją do `kernels/common/causal_conv` i dodał wariant K = 3 dla krótkich konwolucji LFM2.

**Efekt.** [#693](https://github.com/UbiquitousLearning/mllm/pull/693), OnePlus 13T (SM8750), 8 wątków, mediana z 3 przebiegów, prefill Qwen3.5-0.8B: 121.4 → 163.6 tok/s dla promptu 64 tokenów (+35%), 125.3 → 163.8 dla 128 (+31%), 131.2 → 171.0 dla 256 (+30%); Qwen3.5-4B +18%, +32%, +36%. Sam op na macOS arm64 (C = 8192, S = 517): „+69–84%” mediana. Decode bez zmian w granicach szumu.

**Koszty i ograniczenia.** Tylko AArch64 i K = 4 (oraz K = 3 po #701). Zysk end-to-end jest duży, bo baza była jednowątkowa i skalarna w modelu, który poza tym liczy na 8 wątkach; dalsze przyspieszenie dałoby podzielenie kanałów między wątki, czego mllm w HEAD nie robi.

**Jak przenieść do innych silników.** Gdy historia konwolucji leży kanał po kanale, `vld3`/`vld4` (albo ich odpowiedniki w innych ISA) pozwalają liczyć kilka kanałów naraz bez transpozycji. Ważniejsza lekcja jest ogólna: op, który został jednowątkowy i skalarny w modelu liczonym na wielu wątkach, potrafi zająć jedną czwartą prefillu.

**Przydatność dla unpolar.** Częściowa. Op jest w ścieżce unpolar (18 warstw GDN, każdy prefill), ale b12110 nie ma problemu, który mllm rozwiązał: `ggml_compute_forward_ssm_conv_f32` dzieli kanały (`dr = (nr + nth − 1)/nth`) między wątki i liczy okno przesuwne po złączonym tensorze `[stan | x]` (`d_conv − 1 + n_t` wartości na kanał), więc historii nie przesuwa po każdym tokenie. Zostaje wektoryzacja: wewnętrzna pętla b12110 to skalarny iloczyn 4 wartości na kanał. Interpretacja: w układzie b12110 wiersz kanału jest ciągły w czasie, więc wektoryzacja po kanałach wymaga odczytów z krokiem `ncs`, a prostsza jest wektoryzacja po czterech kolejnych tokenach tego samego kanału. Najpierw profil (karta O08): jeśli `SSM_CONV` zajmuje mniej niż kilka procent czasu elementu na iPhone Air, zmiana nie jest warta portu; jeśli więcej, kernel NEON po tokenach i pomiar ms na element oraz odczytów w granicy 0,01.

### T9. KV cache w natywnych głowicach KV, kernel GQA dla decode i projekcje zapisywane prosto do cache

![T9: KV cache w natywnych głowicach KV, kernel GQA dla decode i projekcje zapisywane prosto do cache](ubiquitouslearning--mllm/t9.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`4761eb610d8e`](https://github.com/UbiquitousLearning/mllm/commit/4761eb610d8e0c2995e7ea17a82329cf5144d31a) KV cache Q8_0 w v1 (nigdy nie włączony), [`c0cc606d71ee`](https://github.com/UbiquitousLearning/mllm/commit/c0cc606d71ee10142c496e68d389434b4ecb63c4) `DynamicCache`, [`cc6401b78d94`](https://github.com/UbiquitousLearning/mllm/commit/cc6401b78d941161f448a28c97675a327568e320) `StaticCache`, [`50de914abbac`](https://github.com/UbiquitousLearning/mllm/commit/50de914abbacaa1dc2e3bbf0a59056bec434a71e) `StaticCache` w Qwen2-VL, [`d503125c0b9d`](https://github.com/UbiquitousLearning/mllm/commit/d503125c0b9db89cb90eae75f1862cba65052c7a) atrybut in-place dla warstw, [`3401c622040b`](https://github.com/UbiquitousLearning/mllm/commit/3401c622040bae1f291e52c9deb326e82ffcc8d1) RMSNorm in-place i projekcje K/V zapisywane prosto do cache, [`50ad5a9b6fbe`](https://github.com/UbiquitousLearning/mllm/commit/50ad5a9b6fbea742e38b5b31776c187e50319c8e) `KVHeadStaticCache` i kernel GQA dla decode |
| PR | [#351](https://github.com/UbiquitousLearning/mllm/pull/351), [#368](https://github.com/UbiquitousLearning/mllm/pull/368), [#373](https://github.com/UbiquitousLearning/mllm/pull/373), [#429](https://github.com/UbiquitousLearning/mllm/pull/429), [#483](https://github.com/UbiquitousLearning/mllm/pull/483), [#700](https://github.com/UbiquitousLearning/mllm/pull/700) |
| unpolar | **brak**: llama.cpp od zawsze trzyma KV w `n_head_kv` głowicach i rozgłasza je w attention, kernel GQA działa tylko w decode, a kopia K/V do cache dotyczy 6 z 24 warstw `qwen35` |

**Problem.** Modele z grouped-query attention (GQA) mają mniej głowic K/V niż Q. Prosty KV cache, który powiela każdą głowicę K/V do liczby głowic Q, mnoży pamięć i zapisy przez `H_Q/H_KV`, a w decode attention czyta te same dane wielokrotnie.

**Mechanizm.** Historia KV cache w v2 to trzy kroki:

1. `DynamicCache` ([#351](https://github.com/UbiquitousLearning/mllm/pull/351)) dokleja K i V przez `concat` przy każdej aktualizacji (cały cache kopiowany co krok) i bez FA2 powiela głowice (`k.repeat(q_heads/kv_heads)`). `StaticCache` ([#368](https://github.com/UbiquitousLearning/mllm/pull/368)) rezerwuje cache z góry, ale w trybie eager trzyma `[1, H_Q, max_len, D]` i kopiuje każdą głowicę KV `H_Q/H_KV` razy.
2. Tryb FA2 `StaticCache` trzyma `[1, max_len, H_KV, D]` (BSHD), a [#483](https://github.com/UbiquitousLearning/mllm/pull/483) dodaje `preGetKVWriteLocation`: widok na kolejne S wierszy cache, do którego projekcje `k_proj` i `v_proj` zapisują wynik GEMM wprost („redirect”), a RMSNorm i RoPE K działają in-place w cache. Komentarz w kodzie: „Only for Batch = 1”.
3. [#700](https://github.com/UbiquitousLearning/mllm/pull/700) dodaje `KVHeadStaticCache` w układzie `[batch, kv_heads, sequence, head_dim]` i kernel `GroupedQueryAttentionDecode` (`gqa_decode/fwd_bhsd.hpp`), który czyta cache z natywnymi krokami i mapuje głowicę Q na głowicę KV (`kv_head = query_head / group_size`). Kolejne wersje kernela (w opisie PR: C10, C14) dodały SIMD i wspólne `P @ V` dla 8 głowic Q jednej grupy. Szybka ścieżka działa tylko dla F32 i jednego tokenu zapytania; prefill zostaje przy dotychczasowej kompozycji opów.

Wcześniej, w v1, [`4761eb610d8e`](https://github.com/UbiquitousLearning/mllm/commit/4761eb610d8e0c2995e7ea17a82329cf5144d31a) dodał KV cache w Q8_0 czytany wprost przez matmul Q8_0 × Q8_0, ale nigdy go nie włączono („TODO: Q8_0 KVCache can not use!!”) i zniknął razem z v1.

**Efekt.** [#700](https://github.com/UbiquitousLearning/mllm/pull/700), MiniCPM5-1B (16 głowic Q, 2 głowice KV, 24 warstwy): cache FP32 na 2048 tokenów spada „from approximately 768 MiB to 96 MiB”. Profil starej ścieżki: „81.4% of decode time to GQA and 13.8% to KAI Linear”. Pomiary na OnePlus 13T (artefakty historyczne, kernel w HEAD bajtowo ten sam): „C09/C10 decode +49.73%” (stride-aware SIMD GQA), „C10/C14 decode +24.66%” (wspólne `P @ V`). Dla redirect i RMSNorm in-place commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Kernel GQA obsługuje tylko decode w F32. Redirect wymaga batch 1 i układu BSHD. Własny hybryd mllm, Qwen3.5, w HEAD nadal używa trybu eager `StaticCache`: cache tylko dla 6 warstw pełnej attention (`numFullAttentionLayers()`), ale z głowicami KV powielonymi do 8 głowic Q, w FP32.

**Jak przenieść do innych silników.** Silnik, który powiela głowice KV, powinien przejść na natywny układ z rozgłaszaniem w kernelu attention (oszczędność `H_Q/H_KV` razy). Zapis wyniku projekcji wprost do slotu cache oszczędza jedną kopię K/V na warstwę, o ile cache ma układ token-major i nie jest kwantyzowany.

**Przydatność dla unpolar.** Brak. llama.cpp trzyma KV w `n_head_kv` głowicach i rozgłasza je w kernelu (`rk2 = neq2/nek2` w CPU FA), więc oszczędność z #700 już tam jest. Kernel GQA przyspiesza tylko decode, którego unpolar nie ma. Kopia K/V do cache przez `ggml_set_rows` dotyczy 6 z 24 warstw `qwen35` (KV cache 12,6 MB w ledgerze iOS) i jest mała wobec GEMM-ów; mllm nie podaje dla niej pomiarów.

### T10. Kernele z ggml i llamafile: bloki Q4_0 i Q8_0, tinyBLAS Q8_0 x Q8_0 i przeplatany GEMM Q4_0

![T10: Kernele z ggml i llamafile: bloki Q4_0 i Q8_0, tinyBLAS Q8_0 x Q8_0 i przeplatany GEMM Q4_0](ubiquitouslearning--mllm/t10.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`a872e200b3a6`](https://github.com/UbiquitousLearning/mllm/commit/a872e200b3a692dabbb3c7afb56d9e2868304f45) kod v1 z formatami Q4_0, Q4_K, Q6_K, Q8_0 i iloczynami `vec_dot`, [`affe9466cc4e`](https://github.com/UbiquitousLearning/mllm/commit/affe9466cc4e8f39935354d91cc20cc6027a5f30) tinyBLAS z llamafile i przeplatany GEMM Q4_0 z llama.cpp, [`85a3f5554712`](https://github.com/UbiquitousLearning/mllm/commit/85a3f55547123dc8055a051f3ad7f0230eeb2571) warianty z biasem, [`a1b451eb69bb`](https://github.com/UbiquitousLearning/mllm/commit/a1b451eb69bb0b62676e3100011ff598e951543f) bias w epilogu tinyBLAS, [`41853d72c415`](https://github.com/UbiquitousLearning/mllm/commit/41853d72c415d0d889b75de651b88e8866fa305b) Q2_K, Q3_K, IQ2_XXS i `vec_dot_q8_0_q8_0` na i8mm, [`ca6334df4288`](https://github.com/UbiquitousLearning/mllm/commit/ca6334df42887ca6d709bde52f71d886a9950c4e) port do v2, [`4c2e990142da`](https://github.com/UbiquitousLearning/mllm/commit/4c2e990142da9110856dd12e426414838e1dcb82) `vec_dot` ggml w v2, [`5b301ca41777`](https://github.com/UbiquitousLearning/mllm/commit/5b301ca41777a38e2949fdbe1b5ba6e985650e8c) poprawka: tinyBLAS dostawał F32 zamiast skwantyzowanych aktywacji, [`6cdd5818ba6a`](https://github.com/UbiquitousLearning/mllm/commit/6cdd5818ba6ac3c1e483f1f98a26cb2540d2c550) quantizer v2 dla formatów ggml, [`88d9d4a612cb`](https://github.com/UbiquitousLearning/mllm/commit/88d9d4a612cb8a88792b494e61f67d7478669254) schemat GGUF w quantizerze |
| PR | [#59](https://github.com/UbiquitousLearning/mllm/pull/59), [#104](https://github.com/UbiquitousLearning/mllm/pull/104), [#109](https://github.com/UbiquitousLearning/mllm/pull/109), [#111](https://github.com/UbiquitousLearning/mllm/pull/111), [#287](https://github.com/UbiquitousLearning/mllm/pull/287), [#350](https://github.com/UbiquitousLearning/mllm/pull/350), [#358](https://github.com/UbiquitousLearning/mllm/pull/358), [#439](https://github.com/UbiquitousLearning/mllm/pull/439), [#501](https://github.com/UbiquitousLearning/mllm/pull/501), [#502](https://github.com/UbiquitousLearning/mllm/pull/502) |
| unpolar | **brak**: to kopie kerneli llama.cpp (PR [#104](https://github.com/UbiquitousLearning/mllm/pull/104): „copied from” llama.cpp), więc b12110 ma je w nowszej postaci; problem unpolar to Accelerate z dekwantyzacją, a nie brak kernela Q8_0 |

**Problem.** v1 potrzebował kwantyzowanych mnożeń na CPU dla modeli 4- i 8-bitowych. Zamiast pisać je od zera, mllm wziął formaty i kernele z ggml i z llamafile.

**Mechanizm.** Kod v1 ([#59](https://github.com/UbiquitousLearning/mllm/pull/59)) ma formaty bloków ggml (Q4_0, Q4_K, Q6_K, Q8_0, Q8_K) i mechanizm `vec_dot_type`: aktywacje F32 są kwantyzowane wiersz po wierszu do Q8_0 albo Q8_K, a iloczyn liczy się w int8 (`vdotq_s32`) z jedną skalą fp32 na blok. Pierwsza pętla była GEMV-em po tokenach: każdy wiersz wag czytany raz na token. [#104](https://github.com/UbiquitousLearning/mllm/pull/104) dodał dwie kopie z llama.cpp:

- tinyBLAS z llamafile (`tinyBLAS_Q0_ARM`): Q8_0 × Q8_0 i Q4_0 × Q8_0 na `sdot`, kafle rejestrów do 3×3 (wiersze wag × tokeny), wagi czytane w układzie z pliku, bez przepakowania;
- przeplatany GEMM Q4_0 (Q4_0_4x4 na dotprod, 4x8 na i8mm, 8x8 na SVE-256) z wagami przepakowanymi offline i aktywacjami przeplatanymi po 4 wiersze, tak że jedno załadowanie wag obsługuje 4 tokeny (asm: 16).

[#287](https://github.com/UbiquitousLearning/mllm/pull/287) dodał Q2_K, Q3_K, IQ2_XXS i `vec_dot_q8_0_q8_0` na `smmla`; w v2 kod przeniesiono w [#350](https://github.com/UbiquitousLearning/mllm/pull/350) i [#439](https://github.com/UbiquitousLearning/mllm/pull/439). [#502](https://github.com/UbiquitousLearning/mllm/pull/502) naprawił błąd v2: po kwantyzacji aktywacji do tinyBLAS szły nadal dane F32, a po udanym GEMM wykonanie przechodziło jeszcze do ścieżki `vec_dot`.

**Efekt.** Commity i PR nie podają pomiarów. [#109](https://github.com/UbiquitousLearning/mllm/pull/109): „Tested on 8Gen3 device using Qwenv1.5 0.5B q4_0_4_4, passed” (test poprawności).

**Koszty i ograniczenia.** tinyBLAS ma tylko `sdot` (bez `smmla`) i kafle do 3×3, więc jedno załadowanie bloku aktywacji obsługuje co najwyżej 3 wiersze wag. Przeplatany GEMM działa tylko dla Q4_0 i w v2 HEAD nikt go nie wywołuje. Interpretacja z kodu (bez uruchomienia): `vec_dot_q8_0_q8_0` na `smmla` wołany jest z zerowymi krokami, więc liczy ten sam iloczyn cztery razy i zapisuje dwa floaty pod adres jednej zmiennej; to tylko ścieżka zapasowa za tinyBLAS.

**Jak przenieść do innych silników.** To dobry przykład taniego startu: formaty i kernele ggml są na licencji MIT i działają w obcym silniku po dopisaniu warstwy typów. Lekcja z [#502](https://github.com/UbiquitousLearning/mllm/pull/502): przy kopiowaniu dispatchera trzeba testować, czy szybka ścieżka naprawdę dostaje dane w oczekiwanym formacie, bo zły format nie wywraca programu, tylko po cichu zmienia ścieżkę.

**Przydatność dla unpolar.** Brak. tinyBLAS, `vec_dot_q8_0_q8_0` i przeplatany GEMM pochodzą z llama.cpp i są w b12110 w nowszych wersjach (z repackiem Q8_0 4x4 i 4x8, którego unpolar nie używa, bo wyklucza przepakowanie wag). W unpolar Q8_0 na iOS idzie przez Accelerate z dekwantyzacją do F32 dla ubatchy od 32 tokenów, więc wybór kernela int8 to pytanie kart O06 i O07, a mllm nie dodaje tu niczego ponad llama.cpp.

### T11. Własne GEMM int8: per-tensor sdot w v1 oraz I8GEMM z bitspack u1-u7 w v2

![T11: Własne GEMM int8: per-tensor sdot w v1 oraz I8GEMM z bitspack u1-u7 w v2](ubiquitouslearning--mllm/t11.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`57893c833479`](https://github.com/UbiquitousLearning/mllm/commit/57893c83347901a561c21028ea64246016c9bd51) GEMM int8 × int8 → fp32 z kaflem 4x4 na `sdot`, [`7aaddb184266`](https://github.com/UbiquitousLearning/mllm/commit/7aaddb184266e99bd2304fd25807fab88cef0c1b) wektorowe pakowanie u1 i u2, [`ca6334df4288`](https://github.com/UbiquitousLearning/mllm/commit/ca6334df42887ca6d709bde52f71d886a9950c4e) przeniesienie bitspack, [`d093c6cb3c3a`](https://github.com/UbiquitousLearning/mllm/commit/d093c6cb3c3affa01888a9a673d69d7345fefc40) bitspack u1–u7, przeplatanie wag i kwantyzacja aktywacji, [`02bbfac8b3f4`](https://github.com/UbiquitousLearning/mllm/commit/02bbfac8b3f441c210755db8fde5527156f56a68) kernele I8GEMM 1x1x32, 1x4x16 i 1x8x16 |
| PR | [#187](https://github.com/UbiquitousLearning/mllm/pull/187), [#348](https://github.com/UbiquitousLearning/mllm/pull/348), [#350](https://github.com/UbiquitousLearning/mllm/pull/350), [#437](https://github.com/UbiquitousLearning/mllm/pull/437), [#438](https://github.com/UbiquitousLearning/mllm/pull/438) |
| unpolar | **brak**: kernel v1 ma jedną skalę na tensor i nie liczy bloków Q8_0, a I8GEMM w HEAD nie jest podłączony do żadnego opu i ma kafel jednowierszowy (`mr = 1`), więc w prefillu nie dzieli wag między tokeny |

**Problem.** Ścieżki z ggml ([T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)) obsługują tylko formaty ggml. Dla wag W8A8 z NPU ([T2](#t2-kwantyzacja-dla-htp-statyczne-w8a8-per-tensor-z-profilowania-aktywacji-i-shadow-outliers-na-cpu-potem-w8a16-z-rotacją)) i dla wag o dowolnej szerokości bitowej mllm próbował własnych kerneli int8.

**Mechanizm.**

- v1, [#187](https://github.com/UbiquitousLearning/mllm/pull/187) („boost i8 * i8 -> fp32 matmul”): A (M × K int8) razy Bᵀ (N × K int8), po jednej skali na tensor. Kafel 4×4 trzyma 16 akumulatorów `int32x4` i robi 16 `sdot` na krok 16 wartości K; GEMV dla M = 1; OpenMP na 4 wątki tylko przy M > 64. Komentarz w kodzie: „Using SDOT. The throughput will increase 4 times compared to fp32 version” (twierdzenie bez pomiaru).
- v2, [#437](https://github.com/UbiquitousLearning/mllm/pull/437) i [#438](https://github.com/UbiquitousLearning/mllm/pull/438), kod z torchao: wagi 1–8-bitowe w grupach (bitspack u1–u7 przesuwa wartości o 2^(n−1) i pakuje je bez dziur, np. u3 to 8 wartości w 3 bajtach), skale i sumy kontrolne na grupę i kolumnę, aktywacje int8 asymetryczne ze skalą na wiersz. Kernel 1x8x16 rozpakowuje 128 wag, mnoży je przez 8 bajtów aktywacji (`vdotq_s32`) i odejmuje poprawki zerowych punktów na grupę.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** W v1 nie znaleziono wywołania `mat_mul_i8`; zniknął z v1. W v2 pliki I8GEMM są w `mllm/backends/cpu/kernels/arm/mllm_blas/`, ale żaden op ich nie używa (produkcyjną ścieżką int8 jest KleidiAI z [T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji)). Kafle mają `mr = 1`, więc każdy wiersz aktywacji od nowa czyta i rozpakowuje wagi; nie ma `smmla`.

**Jak przenieść do innych silników.** Bitspack z przeplataniem wag pod kształt kernela (`interleave_data`, „Inspired by torchao's valpack”) przydaje się silnikom z formatami poniżej 8 bitów. Lekcja z tej historii: kernel bez wywołującego i bez pomiaru zostaje w repozytorium jako martwy kod przez dwie wersje silnika.

**Przydatność dla unpolar.** Brak. Kernel v1 ma jedną skalę na tensor, więc nie policzy bloków Q8_0 bez rekwantyzacji, której reguły zabraniają. I8GEMM przyjąłby wagi 8-bitowe z grupą 32 (interpretacja z kodu), ale nie jest podłączony, nie ma pomiarów, a kafel jednowierszowy nie daje w prefillu ponownego użycia wag między tokenami, czyli właśnie tego, czego potrzebuje karta O07.

### T12. GEMM FP32: mllm_blas, Accelerate cblas_sgemm, KAI SGEMM i nieużywane SME2

![T12: GEMM FP32: mllm_blas, Accelerate cblas_sgemm, KAI SGEMM i nieużywane SME2](ubiquitouslearning--mllm/t12.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`4f711c13122d`](https://github.com/UbiquitousLearning/mllm/commit/4f711c13122d900b93983676e6116b7faa5a0f52) build na Apple Silicon, [`ae34f2189a73`](https://github.com/UbiquitousLearning/mllm/commit/ae34f2189a733611a7b34c4404d2394d75810a2f) szkielet BLAS i GEMV dla decode, [`9d12d9e7c6e5`](https://github.com/UbiquitousLearning/mllm/commit/9d12d9e7c6e51dec732b083b0be21c8521fc19ed) GEMV wsadowy po głowicach, [`a6818f116240`](https://github.com/UbiquitousLearning/mllm/commit/a6818f116240d8659be90d1fbd21a8f816b74010) `mllm_blas` zamiast `hpc_sgemm`, [`e2507d415a82`](https://github.com/UbiquitousLearning/mllm/commit/e2507d415a8214a7205f87aca70b432e186db5de) Accelerate `cblas_sgemm` dla Linear i MatMul, [`b32bf9957001`](https://github.com/UbiquitousLearning/mllm/commit/b32bf9957001716fdb14cca794f6696b65a4c932) Conv3D na NEON, [`b0f3cdadc04c`](https://github.com/UbiquitousLearning/mllm/commit/b0f3cdadc04c5893a01427217c179504b321da2e) tinyBLAS dla MatMul, [`c2710e9dc498`](https://github.com/UbiquitousLearning/mllm/commit/c2710e9dc49884a3fb0c5332c5147164ade7af5c) GCD w pętlach GEMM, [`5d81b0fc7b8c`](https://github.com/UbiquitousLearning/mllm/commit/5d81b0fc7b8c467723ad24773a897970fb5a8095) GEMM NT-NT z kaflami 8x16, [`5a346b36c4ee`](https://github.com/UbiquitousLearning/mllm/commit/5a346b36c4ee9824033acd329af1c034df07b9aa) regiony O3 i fast-math, [`9f406d2101a4`](https://github.com/UbiquitousLearning/mllm/commit/9f406d2101a45a465a1aa82e8a10f05bff312ccf) GEMM NT-T z biasem, [`73b0f1fafcfe`](https://github.com/UbiquitousLearning/mllm/commit/73b0f1fafcfe5ef763928cc78277a9aff54066b3) `mllm_blas_linear`, [`a1b2032ec984`](https://github.com/UbiquitousLearning/mllm/commit/a1b2032ec984d86bcc128a24931db021c5821600) KAI SGEMM 6x8 z przepakowaniem przy ładowaniu i opcja mmap, [`c44ed8017fc3`](https://github.com/UbiquitousLearning/mllm/commit/c44ed8017fc30d3a0bce1d4b1c812bc4564a9185) przełącznik SME2 i SVE2, [`31ab2ff5fd43`](https://github.com/UbiquitousLearning/mllm/commit/31ab2ff5fd43dcccc4ce58e3ea252ee3f9e4967b) SME2 domyślnie wyłączone na macOS, [`87e5d92cd03c`](https://github.com/UbiquitousLearning/mllm/commit/87e5d92cd03ca37b79643b4ee5fc78d4b64f35bf) SGEMM na x86 |
| PR | [#338](https://github.com/UbiquitousLearning/mllm/pull/338), [#364](https://github.com/UbiquitousLearning/mllm/pull/364), [#365](https://github.com/UbiquitousLearning/mllm/pull/365), [#367](https://github.com/UbiquitousLearning/mllm/pull/367), [#375](https://github.com/UbiquitousLearning/mllm/pull/375), [#376](https://github.com/UbiquitousLearning/mllm/pull/376), [#377](https://github.com/UbiquitousLearning/mllm/pull/377), [#378](https://github.com/UbiquitousLearning/mllm/pull/378), [#384](https://github.com/UbiquitousLearning/mllm/pull/384), [#431](https://github.com/UbiquitousLearning/mllm/pull/431), [#436](https://github.com/UbiquitousLearning/mllm/pull/436), [#503](https://github.com/UbiquitousLearning/mllm/pull/503), [#533](https://github.com/UbiquitousLearning/mllm/pull/533), [#536](https://github.com/UbiquitousLearning/mllm/pull/536), [#641](https://github.com/UbiquitousLearning/mllm/pull/641) |
| unpolar | **brak**: ścieżka Accelerate w mllm przyjmuje tylko wagi F32 i nie ma pomysłu na Q8_0, KAI SGEMM przepakowuje wagi przy ładowaniu, kernele SME2 są tylko kompilowane, a własne `mllm_blas` README nazywa „still relatively slow” |

**Problem.** v2 zaczął od modeli F32 i FP16 (wizja, audio, małe LLM) i potrzebował GEMM i GEMV na ARM i x86 bez zależności od ggml.

**Mechanizm.** Kilka równoległych ścieżek, wybieranych przez `linear_impl_type` w konfiguracji modelu albo domyślnie przez opcję builda:

- Accelerate ([#375](https://github.com/UbiquitousLearning/mllm/pull/375)): jedno wywołanie `cblas_sgemm(RowMajor, NoTrans, Trans)` na wagach N × K bez kopii, bias osobnym `cblas_saxpy` na wiersz, attention jednym `cblas_sgemm` na głowicę (także w decode). Z `MLLM_USE_BLAS` to domyślna ścieżka Linear i MatMul na Apple; op wymaga, żeby wagi były F32.
- `mllm_blas`: GEMV dla decode z 8 akumulatorami po 32 floaty i prefetchem (tylko M = 1, D podzielne przez 32), GEMM NT-NT z ręcznymi mikrokernelami NEON 8×16 i 4×16 bez pakowania i bez blokowania cache, GEMM NT-T (A × Bᵀ, układ wag jak w ggml) z generycznym kernelem wektoryzowanym przez kompilator w regionie `O3` i `fast-math`.
- KAI SGEMM ([#503](https://github.com/UbiquitousLearning/mllm/pull/503)): mikrokernel KleidiAI F32 6×8 z wagami przepakowanymi przy ładowaniu (druga pełna kopia F32 w pamięci anonimowej); opcjonalny.
- tinyBLAS z llamafile dla MatMul przy M ≥ 4 (patrz [T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)).
- SME2 ([#533](https://github.com/UbiquitousLearning/mllm/pull/533)): źródła KleidiAI SME2 (`sme2_mopa`, `sme2_dot`) budowane z opcją `MLLM_CPU_BACKEND_USE_SME2`, ale bez żadnego wywołania (`kai_sme.cpp` to pusta przestrzeń nazw). [#536](https://github.com/UbiquitousLearning/mllm/pull/536) wyłączył SME2 w zadaniach macOS bez podania powodu.

**Efekt.** Commity i PR nie podają pomiarów. Benchmark Google dla GEMV ([#364](https://github.com/UbiquitousLearning/mllm/pull/364)) przegląda D ∈ {64, 96, 128} i S do 1024 przy 1 i 4 wątkach, ale wyniki nie zostały zapisane (`benchmarks/cpu/README.md` jest pusty). README `mllm_blas` w HEAD: „These kernels are still relatively slow, use with caution.”

**Koszty i ograniczenia.** Accelerate działa tylko dla wag F32 (4 bajty na wagę w pliku), a kwantyzowane warstwy omijają BLAS. GEMM NT-NT czyta pełne K w każdym kaflu, bez pakowania. KAI SGEMM podwaja pamięć wag. [#447](https://github.com/UbiquitousLearning/mllm/pull/447) naprawił w pierwszej wersji NT-T trzy błędy, w tym warunek `ldb < n`, przez który kernel po cichu odmawiał wielu kształtów.

**Jak przenieść do innych silników.** Wzorzec wywołania Accelerate (wagi N × K przekazane jako `Trans`, bez kopii) jest ten sam co w ggml-blas. Komentarz w kodzie GEMV warto zapamiętać: na macOS `#pragma omp parallel for if (...)` generował nieefektywny kod, więc wątkowanie jest parametrem szablonu.

**Przydatność dla unpolar.** Brak. Problem unpolar to dekwantyzacja Q8_0 do F32 przed `cblas_sgemm` (26,9 MB przejściowego scratch w ledgerze iOS), a mllm tego problemu nie rozwiązuje: trzyma wagi F32 w pliku albo omija BLAS dla wag kwantyzowanych. Przepakowanie przy ładowaniu jest wykluczone (PERF-08), a SME2 nie ma tu ani działającego kodu, ani pomiaru.

### T13. FlashAttention-2 na CPU: kafelki FP16 z FMLAL, wariant wierszowy z online softmax i SWA z sinkami

![T13: FlashAttention-2 na CPU: kafelki FP16 z FMLAL, wariant wierszowy z online softmax i SWA z sinkami](ubiquitouslearning--mllm/t13.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`9d18d3daeb5b`](https://github.com/UbiquitousLearning/mllm/commit/9d18d3daeb5b5ed86aa9562aebb897d3ce4950f3) naiwne MLA w v1, [`47c3e1608fa3`](https://github.com/UbiquitousLearning/mllm/commit/47c3e1608fa3e1214288f5518f3ea743ccb5c7d3) szkielet i `MMA0` na NEON, [`2aa97c3ae097`](https://github.com/UbiquitousLearning/mllm/commit/2aa97c3ae097be662c86faa6eebfadc7f8814363) kafelkowy kernel FA2 (Br = Bc = 4), [`8c128f90c66c`](https://github.com/UbiquitousLearning/mllm/commit/8c128f90c66c666b977d0c64a942df7877f0f42c) op `FlashAttention2` w FP16, [`574d85d7bfab`](https://github.com/UbiquitousLearning/mllm/commit/574d85d7bfab65aaa4b946ee4a3607d6c985860d) poprawki workspace, [`3401c622040b`](https://github.com/UbiquitousLearning/mllm/commit/3401c622040bae1f291e52c9deb326e82ffcc8d1) wierszowy kernel `fa2_1` w FP32 i model `qwen3_fa2`, [`c6c000e26e6a`](https://github.com/UbiquitousLearning/mllm/commit/c6c000e26e6a66c5ceec066b857c8ca9279160ea) prymitywy SIMD w Highway dla x86, [`f4e2db6af690`](https://github.com/UbiquitousLearning/mllm/commit/f4e2db6af6905f808bcf5bb4f85aab9dc9daf3f5) zalążek SWA z sinkami, [`7a16b55c7e53`](https://github.com/UbiquitousLearning/mllm/commit/7a16b55c7e5310f6036724f5e18960a5f571448c) działający kernel SWA z sinkami dla GPT-OSS, [`b3113a8b70ec`](https://github.com/UbiquitousLearning/mllm/commit/b3113a8b70ec391bba116639945e862f7806f54c) opy attention w głównym zestawie i `schedule(auto)` |
| PR | [#90](https://github.com/UbiquitousLearning/mllm/pull/90), [#357](https://github.com/UbiquitousLearning/mllm/pull/357), [#361](https://github.com/UbiquitousLearning/mllm/pull/361), [#362](https://github.com/UbiquitousLearning/mllm/pull/362), [#363](https://github.com/UbiquitousLearning/mllm/pull/363), [#483](https://github.com/UbiquitousLearning/mllm/pull/483), [#484](https://github.com/UbiquitousLearning/mllm/pull/484), [#512](https://github.com/UbiquitousLearning/mllm/pull/512), [#514](https://github.com/UbiquitousLearning/mllm/pull/514), [#553](https://github.com/UbiquitousLearning/mllm/pull/553) |
| unpolar | **brak**: b12110 ma na CPU kafelkowy FA 64×64 z pomijaniem zamaskowanych kafli, a wariant wierszowy mllm odpowiada jego ścieżce `one_chunk`; własny Qwen3.5 w mllm w ogóle nie używa FA |

**Problem.** Attention w prefillu liczy macierz wyników S × S na głowicę. Materializacja tej macierzy w F32 kosztuje pamięć i przepustowość; FlashAttention liczy softmax „online” po kafelkach kluczy, bez trzymania całej macierzy.

**Mechanizm.** mllm ma dwa kernele i wariant z oknem:

- `fa2/` ([#357](https://github.com/UbiquitousLearning/mllm/pull/357)–[#363](https://github.com/UbiquitousLearning/mllm/pull/363)): kafle 4 zapytania × 4 klucze w układzie BSHD, QKᵀ jako iloczyny skalarne po całym D w FP16 z akumulacją FP32 przez `vfmlalq_low_f16`/`vfmlalq_high_f16`, P rzutowane do FP16 przed P·V, online softmax w FP32. Kafle w całości nad przekątną są pomijane, kafel na przekątnej maskowany. GQA bez powielania K i V (`kv_head = q_head / grupa`). W HEAD to martwy kod.
- `fa2_1/` ([#483](https://github.com/UbiquitousLearning/mllm/pull/483)): FP32, jedno zapytanie i jeden klucz naraz; pętla po kluczach kończy się na `S_KV − S_Q + s_q`, więc maska przyczynowa to granica pętli i przyszłe klucze nie są czytane. Iloczyn `vfmaq_f32` po 16 floatów, `exp2` z `log2(e)/√D` w skali, wątki po głowicach Q. Tego kernela używają Qwen3 (`modeling_qwen3_fa2.hpp`), Qwen3-MoE i DeepSeek-OCR.
- SWA z sinkami ([#514](https://github.com/UbiquitousLearning/mllm/pull/514), [#553](https://github.com/UbiquitousLearning/mllm/pull/553)): ten sam wierszowy kernel dla okna przesuwnego, z uczonym logitem `s_aux[h]` na głowicę dołączonym do online softmax jako wirtualny token bez V (GPT-OSS). Żaden model w HEAD go nie wywołuje.

W v1 [#90](https://github.com/UbiquitousLearning/mllm/pull/90) dodał Multi-Head Latent Attention w postaci naiwnej (dekompresja K i V przed zwykłą attention); zniknęło razem z v1.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Kafel 4 × 4 z iloczynami po całym D to sformułowanie wektorowe, nie mikro-GEMM: każda para (q, k) kończy się redukcją `vaddvq_f32`. Interpretacja z kodu: maska kafla na przekątnej zakłada, że przekątna wypada na granicy kafli, więc przy doklejaniu do historii o długości niepodzielnej przez 4 część kluczy za przekątną nie byłaby zamaskowana. Wariant wierszowy nie ma blokowania zapytań, więc wiersz K i V jest czytany raz na zapytanie, a akumulator przeskalowuje się przy każdym kluczu. Qwen3.5 w mllm liczy attention jawnie: `matmul(Q, Kᵀ)`, maska, softmax, `matmul(attn, V)` z macierzą S × S w FP32.

**Jak przenieść do innych silników.** Granica pętli zamiast tensora maski i pomijanie kafli nad przekątną to tanie, uniwersalne zabiegi dla attention przyczynowej. Sink jako wirtualny token w online softmax to wzór dla modeli w stylu GPT-OSS. Kafle 4 × 4 są za małe, żeby dorównać dobrze zablokowanemu GEMM; llama.cpp używa kafli 64 × 64.

**Przydatność dla unpolar.** Brak. b12110 ma na CPU kafelkowy FA (`GGML_FA_TILE_Q = 64`, `GGML_FA_TILE_KV = 64`) z pomijaniem kafli zamaskowanych w całości, a dla krótszych promptów wierszową ścieżkę `one_chunk`, która robi to samo co `fa2_1`. Attention liczy tylko 6 z 24 warstw `qwen35`; ewentualne usprawnienia FA w b12110 opisuje [raport MNN, T8](alibaba--mnn.md#t8-attention-na-cpu-fused-op-kafelki-kv-po-64-z-online-softmax-i-maska-causal-bez-tensora).

### T14. Prefix cache: radix tree po tokenach, ZenFS na mmap i radix attention ze wskaźnikami na tokeny

![T14: Prefix cache: radix tree po tokenach, ZenFS na mmap i radix attention ze wskaźnikami na tokeny](ubiquitouslearning--mllm/t14.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`eaa1f4d772db`](https://github.com/UbiquitousLearning/mllm/commit/eaa1f4d772dbccff400bd022367e104856457eb6) xxHash, TLB i adresy `[blob, page, lane]`, [`74b02d1b7290`](https://github.com/UbiquitousLearning/mllm/commit/74b02d1b72903bfc5a14cae3ac970145bf19c634) ZenFS z blobami na mmap, radix tree i kernel attention po wskaźnikach, [`0a97dfd7c7c8`](https://github.com/UbiquitousLearning/mllm/commit/0a97dfd7c7c8dd4e7ddc85c14e3eeb587b26f7fa) `RadixAttnSwaSink` i `CpuPrefixCache` z warstwami SWA, [`830cebaacae3`](https://github.com/UbiquitousLearning/mllm/commit/830cebaacae35df704c6fb8de8c4bd4854f541fe) usuwanie tokenów spoza okna i przykład hybrydowy, [`9501d010456b`](https://github.com/UbiquitousLearning/mllm/commit/9501d010456b36ec54bb90861ed5cfa3467d8afa) wariant dla D_QK ≠ D_V, [`a9e8c6fecef8`](https://github.com/UbiquitousLearning/mllm/commit/a9e8c6fecef832f42927ea863c543fc62af74455) osobne ścieżki prefill i decode |
| PR | [#457](https://github.com/UbiquitousLearning/mllm/pull/457), [#459](https://github.com/UbiquitousLearning/mllm/pull/459), [#516](https://github.com/UbiquitousLearning/mllm/pull/516), [#517](https://github.com/UbiquitousLearning/mllm/pull/517), [#520](https://github.com/UbiquitousLearning/mllm/pull/520), [#524](https://github.com/UbiquitousLearning/mllm/pull/524) |
| unpolar | **brak**: zapisany stan sekwencji na iOS jest wykluczony (PERF-08), unpolar kopiuje stan elementu w pamięci przez `llama_memory_seq_cp`, a cache mllm w C++ przechowuje tylko KV, bez stanu GDN |

**Problem.** W usłudze czatu kolejne zapytania powtarzają długi prefiks (system prompt, historia rozmowy). Bez cache prefiksów każde zapytanie liczy jego prefill od nowa, a przy wielu sesjach KV wszystkich prefiksów nie zmieści się w RAM telefonu.

**Mechanizm.** Trzy warstwy w `mllm/engine/prefix_cache/` i `mllm/nn/lmcache/`:

1. Adres slotu to 32 bity `[blob | page | lane]` (domyślnie 20/7/5, czyli 4096 slotów na blob); slot trzyma K albo V jednego tokenu jednej warstwy. Strona ma dokładnie 1 token.
2. ZenFS: blob 0 to tensor w RAM, kolejne bloby powstają na żądanie jako anonimowe `mmap` albo pliki `blob_<id>.kv` mapowane do odczytu i zapisu, z `madvise(MADV_WILLNEED)` i `MADV_DONTNEED` jako podpowiedziami. Komentarz w nagłówku: „ZenFS will keep top 4K pages in memory and left others in disk”. Wolne sloty śledzi bitmapa (`__builtin_ctzll`), a `index.json` pozwala odtworzyć stan.
3. Radix tree po identyfikatorach tokenów (klucze haszowane XXH64) trzyma dla każdego węzła tablice adresów slotów K i V na warstwę. Zapytanie liczy tylko sufiks za najdłuższym dopasowanym prefiksem. Kernel radix attention ([#459](https://github.com/UbiquitousLearning/mllm/pull/459), [#516](https://github.com/UbiquitousLearning/mllm/pull/516)) czyta K i V przez tablicę wskaźników `char*` na token i liczy wierszowy online softmax jak `fa2_1` ([T13](#t13-flashattention-2-na-cpu-kafelki-fp16-z-fmlal-wariant-wierszowy-z-online-softmax-i-swa-z-sinkami)).

[#517](https://github.com/UbiquitousLearning/mllm/pull/517) dodał układ hybrydowy: warstwy z oknem przesuwnym dostają bloby o pojemności W i po każdym `promote()` zwalniają tokeny starsze niż W, a warstwy pełnej attention trzymają wszystko.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Alokacja z bitmapy i przeliczenie adresu przez mapę haszującą dla każdego tokenu w każdej warstwie przy każdym forward. LRU i kompresja ścieżek są oznaczone „Not support yet”. Interpretacja z kodu (bez uruchomienia): `free()` i podpowiedzi `madvise` liczą offset inaczej niż `malloc()` i `access()`, więc dla stron > 0 trafiałyby w złe sloty. Cache w C++ nie ma miejsca na stan rekurencyjny; dla hybryd GDN istnieje tylko pythonowy `mamba_radix_cache.py` w pymllm.

**Jak przenieść do innych silników.** Radix tree po tokenach z adresami KV w węzłach to wzorzec z SGLang; nowością mllm jest warstwa przechowywania na mmap, która przenosi rzadko używane prefiksy z RAM na plik. Dla modeli hybrydowych trzeba zapisywać stan rekurencyjny na granicy dopasowania, bo KV nie wystarczy.

**Przydatność dla unpolar.** Brak. unpolar liczy stan elementu raz i kopiuje go dla pytania w pamięci (`llama_memory_seq_cp`), prefiks wspólny między elementami (szablon i system message, 37 tokenów) jest krótki, a zapisany stan sekwencji na iOS jest wykluczony (PERF-08). Stan 18 warstw GDN jest tu ważniejszy niż KV 6 warstw attention, a cache mllm w C++ go nie obsługuje.

### T15. Wątki na CPU: HpcThreadPool z aktywnym czekaniem, GCD na Apple, OpenMP i limity wątków

![T15: Wątki na CPU: HpcThreadPool z aktywnym czekaniem, GCD na Apple, OpenMP i limity wątków](ubiquitouslearning--mllm/t15.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`d721b36bafaa`](https://github.com/UbiquitousLearning/mllm/commit/d721b36bafaa05a18088d93f3a6385dd1c689c74) OpenMP wyłączony na macOS w v1, [`9790abebcf90`](https://github.com/UbiquitousLearning/mllm/commit/9790abebcf90c325412d2fca1985e36ad68b8ec2) dispatcher zadań na puli stdexec, [`ce0a213d9fde`](https://github.com/UbiquitousLearning/mllm/commit/ce0a213d9fde3893584a282c9ef9e6b31ea7ba8b) opy wykonywane na wątku wywołującym i asynchroniczne moduły, [`5df88e307375`](https://github.com/UbiquitousLearning/mllm/commit/5df88e30737516d34c421f298665dcda3425f934) wiele zadań naraz, [`b4957b3a3f0d`](https://github.com/UbiquitousLearning/mllm/commit/b4957b3a3f0d0044240c61fb5ff92bc724040d7b) szkielet auto-tuningu liczby wątków, [`c2710e9dc498`](https://github.com/UbiquitousLearning/mllm/commit/c2710e9dc49884a3fb0c5332c5147164ade7af5c) `Parallel.hpp` z backendem GCD, [`962e386ebbd2`](https://github.com/UbiquitousLearning/mllm/commit/962e386ebbd2da53f244d4b350ca26bffe8dec74) poprawki OpenMP i liczby wątków, [`ca341cc8d45f`](https://github.com/UbiquitousLearning/mllm/commit/ca341cc8d45f2778a585380eeec5aa6fc8525966) `HpcThreadPool` jako domyślny backend, [`44018f1be8d7`](https://github.com/UbiquitousLearning/mllm/commit/44018f1be8d76a9430740d988a3424d30ee502a6) powrót do GCD na macOS i OpenMP na Androidzie, [`b3113a8b70ec`](https://github.com/UbiquitousLearning/mllm/commit/b3113a8b70ec391bba116639945e862f7806f54c) `schedule(auto)` w OpenMP, [`e68ad648c6a2`](https://github.com/UbiquitousLearning/mllm/commit/e68ad648c6a2a00f629a1b57aa22e5469fb39f8d) poprawka use-after-free w puli i 8 slotów zadań, [`ea8fa362a902`](https://github.com/UbiquitousLearning/mllm/commit/ea8fa362a902b98b92c6c022f3b8565d4e2be0b6) osobne limity wątków dla prefillu i decode, OpenMP tylko dla KAI |
| PR | [#110](https://github.com/UbiquitousLearning/mllm/pull/110), [#321](https://github.com/UbiquitousLearning/mllm/pull/321), [#352](https://github.com/UbiquitousLearning/mllm/pull/352), [#353](https://github.com/UbiquitousLearning/mllm/pull/353), [#356](https://github.com/UbiquitousLearning/mllm/pull/356), [#378](https://github.com/UbiquitousLearning/mllm/pull/378), [#398](https://github.com/UbiquitousLearning/mllm/pull/398), [#531](https://github.com/UbiquitousLearning/mllm/pull/531), [#540](https://github.com/UbiquitousLearning/mllm/pull/540), [#553](https://github.com/UbiquitousLearning/mllm/pull/553), [#694](https://github.com/UbiquitousLearning/mllm/pull/694), [#701](https://github.com/UbiquitousLearning/mllm/pull/701) |
| unpolar | **częściowa**: mllm nie mierzy niczego na Apple, ale jego pomiary z telefonów (więcej lane'ów pomaga tam, gdzie są małe rdzenie; pula na zdarzeniach dodała do decode 10–30%) i domyślne GCD `dispatch_apply` na Apple to tanie eksperymenty dla karty O05 |

**Problem.** Małe modele na telefonie wykonują tysiące krótkich pętli równoległych na token. Koszt budzenia wątków i barier jest wtedy porównywalny z samą pracą, a na procesorach z rdzeniami różnej wielkości (big.LITTLE) równy statyczny podział czeka na najwolniejszy rdzeń.

**Mechanizm.** Kernele mllm v2 używają makr z `mllm/core/Parallel.hpp` (`MLLM_CONDITIONAL_PARALLEL_FOR`), a backend wybiera build:

- GCD na Apple: `dispatch_apply(count, dispatch_get_global_queue(HIGH))`; liczba wątków jest ignorowana („Apple GCD does not need explicit thread count setting”), a komentarz w kodzie mówi „Do not use openmp on iOS/OSX”.
- OpenMP na Androidzie: `#pragma omp parallel for num_threads(n) schedule(auto)` ([#553](https://github.com/UbiquitousLearning/mllm/pull/553)).
- `HpcThreadPool` ([#531](https://github.com/UbiquitousLearning/mllm/pull/531)): `n − 1` wątków roboczych, wątek wywołujący jako lane 0, flaga „jest praca” na lane, statyczny podział round-robin. Wątek wywołujący czeka na flagi pętlą z `std::this_thread::yield()`, a robotnicy kręcą się tak samo, dopóki sesja nie wywoła `idle()`; dopiero wtedy zasypiają na zmiennej warunkowej. Komentarz: „Static dispatch may have performance issues in bit.LITTLE CPU Arch.” Domyślna liczba wątków opów to 8 (`cpu_op_threads_`).

[#531](https://github.com/UbiquitousLearning/mllm/pull/531) uczynił własną pulę domyślną na macOS i Androidzie, a cztery dni później [#540](https://github.com/UbiquitousLearning/mllm/pull/540) przywrócił w plikach zadań GCD na macOS i OpenMP na Androidzie, bez podanego powodu. Zmiany z 2026 roku dotyczą liczby wątków per op: lane'y rekurencji GDN ([T7](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach)) i osobne limity wątków KleidiAI dla prefillu i decode ([#701](https://github.com/UbiquitousLearning/mllm/pull/701), dla LFM2.5 „decode 4 / prefill 6” na 8 rdzeniach).

**Efekt.** Commity z 2025 roku nie podają pomiarów. Liczby są w PR-ach z 2026 roku: [#694](https://github.com/UbiquitousLearning/mllm/pull/694) mierzy 8 lane'ów zamiast 4 w GDN (Pixel 9 Pro XL z czterema rdzeniami Cortex-A520: prefill 56 tokenów 1087 → 927 ms; OnePlus 13T z ośmioma rdzeniami Oryon: 507 → 480 ms) i zapisuje odrzuconą pulę na zdarzeniach: „an event-driven rewrite that eliminated it was tried and reverted because it added decode latency (+10–30% on frequent short GEMM pushes)”. [#701](https://github.com/UbiquitousLearning/mllm/pull/701) zapisuje odrzucony „backend-wide OpenMP”: „decode slower and less stable”.

**Koszty i ograniczenia.** Aktywne czekanie pali energię między żądaniami, chyba że kod sesji wywoła `idle()` (robią to tylko serwisy Qwen3). GCD nie pozwala ustawić liczby wątków ani przypiąć ich do rdzeni wydajnościowych. Pula stdexec z 3 wątkami powstaje zawsze, nawet nieużywana. [#694](https://github.com/UbiquitousLearning/mllm/pull/694) wspomina, że w puli został znany wyścig przy ponownym użyciu slotów („latent at 4 lanes, never observed to crash”).

**Jak przenieść do innych silników.** Trzy wnioski z pomiarów mllm: na procesorach z małymi rdzeniami więcej lane'ów przy drobnym podziale pracy daje więcej niż na jednorodnych; budzenie wątków przez zdarzenia (futex, zmienna warunkowa) przy każdym krótkim GEMM kosztuje w decode 10–30%, więc pule dla LLM na telefonie czekają aktywnie; najlepsza liczba wątków bywa różna dla prefillu i decode. ggml ma już czekanie hybrydowe: `poll = 50` rund aktywnych, potem zmienna warunkowa.

**Przydatność dla unpolar.** Częściowa. unpolar liczy na 4 wątkach w rozszerzeniu Safari, a b12110 dzieli pracę dynamicznie na kawałki (4 na wątek w GDN), więc problem statycznego podziału mllm go nie dotyczy. Zostają eksperymenty karty O05, każdy mierzony w ms na element na iPhone Air w trzech świeżych procesach, z odczytami porównanymi ze stock b12110 (w opach ggml-cpu jeden element wyniku liczy jeden wątek, ale Accelerate ma własne wątkowanie, więc identyczność trzeba sprawdzić):

1. Liczba wątków osobno dla prefillu stanu i dla pytania (3, 4, 5, 6), bo mllm znalazł różne optima dla prefillu i decode.
2. `poll` puli ggml (0, 50, 100): krótsze kawałki pracy w małym modelu mogą zyskać na dłuższym aktywnym czekaniu, kosztem energii (karta energii M27e).
3. Opcjonalnie prototyp `ggml_graph_compute` z `dispatch_apply` w miejscu puli, porównany z pulą ggml; mllm używa GCD na Apple domyślnie, ale nie publikuje porównania.

### T16. Pamięć hosta: zwalnianie aktywacji po liczniku konsumentów, pula buddy i asynchroniczne I/O z dyskiem

![T16: Pamięć hosta: zwalnianie aktywacji po liczniku konsumentów, pula buddy i asynchroniczne I/O z dyskiem](ubiquitouslearning--mllm/t16.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`df557bd851d1`](https://github.com/UbiquitousLearning/mllm/commit/df557bd851d1bba3473bbcdc401b08055e7207a3) dwa przebiegi v1: planowanie, potem wykonanie, [`56a0603c7d09`](https://github.com/UbiquitousLearning/mllm/commit/56a0603c7d09fd53f8783526ff59443807a2af2a) rejestr aktywacji na `shared_ptr`, [`722d27de3a5f`](https://github.com/UbiquitousLearning/mllm/commit/722d27de3a5f96ae2ea4545ca21dd5b046080782) aktywacje należą do `Module`, [`c921e906e4a9`](https://github.com/UbiquitousLearning/mllm/commit/c921e906e4a9d38eae85cc1e21f6fd456bffcd46) zwalnianie aktywacji po liczniku konsumentów, [`31979a3b1cef`](https://github.com/UbiquitousLearning/mllm/commit/31979a3b1cef8483f1da4fa13155efb25b975415) zwalnianie tymczasowego bufora aktywacji w matmul, [`833f5a0c42b5`](https://github.com/UbiquitousLearning/mllm/commit/833f5a0c42b558dabafcf836bd11acac86d1b89b) usunięcie v1, [`4a8c7b269972`](https://github.com/UbiquitousLearning/mllm/commit/4a8c7b269972a8622f1e3a36e4dac442e20e0e4d) alokator z wyrównaniem, [`9790abebcf90`](https://github.com/UbiquitousLearning/mllm/commit/9790abebcf90c325412d2fca1985e36ad68b8ec2) menedżer pamięci z pulą buddy, [`1978f3ce3617`](https://github.com/UbiquitousLearning/mllm/commit/1978f3ce3617e19f51b3e17eec8f00ef827a306a) wyrównanie per architektura, [`b039cbbbf845`](https://github.com/UbiquitousLearning/mllm/commit/b039cbbbf845d5a0d3de6929134b6dc206a9098b) uproszczony alokator CPU, [`41583205126b`](https://github.com/UbiquitousLearning/mllm/commit/41583205126b2c1e2b455d064bce1aa6d2ff703c) alokacja przez zadania, [`8e81356e590a`](https://github.com/UbiquitousLearning/mllm/commit/8e81356e590a353254dfcf6e5f35007b2a43bacb) asynchroniczne kopie i ładowanie z pliku |
| PR | [#69](https://github.com/UbiquitousLearning/mllm/pull/69), [#101](https://github.com/UbiquitousLearning/mllm/pull/101), [#164](https://github.com/UbiquitousLearning/mllm/pull/164), [#201](https://github.com/UbiquitousLearning/mllm/pull/201), [#210](https://github.com/UbiquitousLearning/mllm/pull/210), [#302](https://github.com/UbiquitousLearning/mllm/pull/302), [#310](https://github.com/UbiquitousLearning/mllm/pull/310), [#321](https://github.com/UbiquitousLearning/mllm/pull/321), [#323](https://github.com/UbiquitousLearning/mllm/pull/323), [#324](https://github.com/UbiquitousLearning/mllm/pull/324), [#325](https://github.com/UbiquitousLearning/mllm/pull/325), [#497](https://github.com/UbiquitousLearning/mllm/pull/497) |
| unpolar | **brak**: ggml-alloc już planuje bufor obliczeń według czasu życia tensorów (`n_children`), a pula buddy mllm rezerwuje na start segment 128 MB i nigdy nie oddaje pamięci, co przy limicie 130 MB na iOS jest ryzykiem, nie oszczędnością |

**Problem.** Silnik w trybie eager (bez planu grafu) alokuje każdy tensor pośredni osobno. Bez zwalniania po ostatnim użyciu prefill długiego promptu trzyma wszystkie aktywacje naraz; z częstym `malloc`/`free` traci czas na alokator.

**Mechanizm.**

- v1 ([#201](https://github.com/UbiquitousLearning/mllm/pull/201), [#210](https://github.com/UbiquitousLearning/mllm/pull/210)): pierwszy przebieg grafu liczy konsumentów każdego tensora, drugi po każdym opie zmniejsza licznik wejść i zwalnia bufor, gdy licznik spada do zera, ale tylko w prefillu (`sequence() > 1`). [#210](https://github.com/UbiquitousLearning/mllm/pull/210) naprawił wyciek: tymczasowa kopia aktywacji skwantyzowanej do `vec_dot_type` nie była zwalniana w żadnym matmul.
- v2 ([#321](https://github.com/UbiquitousLearning/mllm/pull/321)): `MemoryManager` z pulą buddy dla małych i średnich buforów: pierwszy segment 128 MB rezerwowany od razu, bloki zaokrąglane do potęgi dwójki (minimum 16 KB), pamięć nie wraca do systemu, a tensory od 128 MB idą prosto do systemu. Tensory v2 to uchwyty do `TensorStorage` z licznikiem referencji, więc zwolnienie następuje, gdy znika ostatni uchwyt.
- [#497](https://github.com/UbiquitousLearning/mllm/pull/497): prymitywy asynchroniczne na puli dispatchera: `copy`, kopia tensora z mmap do pamięci anonimowej i ładowanie tensora z pliku modelu; nikt w silniku ich nie wywołuje poza testem.

**Efekt.** Commity i PR nie podają pomiarów (#101 ma w tytule „perf:”, ale bez liczb).

**Koszty i ograniczenia.** Licznik konsumentów w v1 był kluczowany nazwą tensora, więc działał tylko przy spójnym nazewnictwie powtarzanych bloków. Pula buddy zaokrągla do potęgi dwójki (do 2× marnotrawstwa na bloku) i trzyma szczytowe zużycie do końca procesu. Interpretacja z kodu: `loadAnonymousMemoryTensorFromDisk` w HEAD ma źle ustawiony typ zadania i kopiuje tensor sam na siebie zamiast ładować go z pliku.

**Jak przenieść do innych silników.** Zwalnianie po liczniku konsumentów jest właściwą zasadą dla silników eager; silniki z planem grafu robią to lepiej w czasie planowania, w jednym buforze. Pule z zaokrąglaniem do potęgi dwójki bez zwracania pamięci nadają się na serwer, nie do procesu z twardym limitem pamięci.

**Przydatność dla unpolar.** Brak. ggml-alloc (`ggml_gallocr`) liczy `n_children` w czasie planowania, zwalnia rodzica do alokatora, gdy liczniki spadną do zera, i używa go w miejscu, gdy ma jednego konsumenta; bufor obliczeń 9,9 MB w ledgerze iOS już z tego korzysta. Pula buddy mllm z segmentem 128 MB przekroczyłaby sam limit szczytu 130 MB.

### T17. Kernele element-wise: szablony NEON, aproksymacje exp i sigmoid oraz Highway z dispatchem na x86

![T17: Kernele element-wise: szablony NEON, aproksymacje exp i sigmoid oraz Highway z dispatchem na x86](ubiquitouslearning--mllm/t17.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`d298d73d89c2`](https://github.com/UbiquitousLearning/mllm/commit/d298d73d89c22beb181a9121361b454c11e77804) SIMD `+ − × ÷` w v1, [`21d993000ee2`](https://github.com/UbiquitousLearning/mllm/commit/21d993000ee2af09f1fffc51728045bc7c880348) szablonowe pętle element-wise na NEON, [`4e32b80cc84c`](https://github.com/UbiquitousLearning/mllm/commit/4e32b80cc84c46d0c6296d29829e8505b504d13b) biblioteka cech NEON i redukcje, [`cc7e4784bad1`](https://github.com/UbiquitousLearning/mllm/commit/cc7e4784bad1c21b923a44c063d69d1b55bf31b0) transpozycje i permutacje, [`761c43b63589`](https://github.com/UbiquitousLearning/mllm/commit/761c43b635892ad34af660fed4a766b5700079d8) FFT Bluesteina dla STFT, [`d503125c0b9d`](https://github.com/UbiquitousLearning/mllm/commit/d503125c0b9db89cb90eae75f1862cba65052c7a) jądra Highway `-inl.hpp` i atrybut in-place, [`0c945f3b6e0e`](https://github.com/UbiquitousLearning/mllm/commit/0c945f3b6e0ea93af313cd4feb210c6bb73b1131) dispatch Highway w czasie działania na x86, [`4fd29d00fddf`](https://github.com/UbiquitousLearning/mllm/commit/4fd29d00fddf03942633f3ffceed4886df55840e) redukcje i element-wise dla Qwen3-MoE na x86, [`c67485a3f1e1`](https://github.com/UbiquitousLearning/mllm/commit/c67485a3f1e19e39654a88011aaa0a007bd6446e) `mllm-kernel` z JIT przez tvm-ffi |
| PR | [#122](https://github.com/UbiquitousLearning/mllm/pull/122), [#342](https://github.com/UbiquitousLearning/mllm/pull/342), [#343](https://github.com/UbiquitousLearning/mllm/pull/343), [#345](https://github.com/UbiquitousLearning/mllm/pull/345), [#389](https://github.com/UbiquitousLearning/mllm/pull/389), [#429](https://github.com/UbiquitousLearning/mllm/pull/429), [#561](https://github.com/UbiquitousLearning/mllm/pull/561), [#619](https://github.com/UbiquitousLearning/mllm/pull/619), [#634](https://github.com/UbiquitousLearning/mllm/pull/634) |
| unpolar | **brak**: dispatch Highway jest w mllm wyłączony na ARM, a element-wise na NEON i aproksymacje exp to rutyna, którą ggml-cpu ma w swojej postaci (`ggml_v_expf`, `ggml_v_silu`) |

**Problem.** Poza GEMM-ami model liczy dziesiątki opów elementowych na warstwę (dodawanie residualu, SiLU, softmax, normy, transpozycje). Każdy to przebieg po pamięci, więc liczy się wektoryzacja i rozwinięcie pętli, a na x86 dodatkowo wybór zestawu instrukcji (SSE4, AVX2, AVX-512) w czasie działania.

**Mechanizm.**

- ARM: szablon `__ew_loop<ST, VT, ScalarOp, VectorOp, 4>` z cechami `__VectorAdd/Sub/Mul/Div/Max/Min` dla `int8x16_t` do `float16x8_t`; pętla rozwinięta 4×, potem pojedyncze wektory, potem ogon skalarny, a całość dzielona między wątki makrem `MLLM_AUTO_PARALLEL_FOR` (GCD na Apple). Redukcje z czterema niezależnymi akumulatorami, transpozycje 4×4 przez `vtrnq`.
- Aproksymacje w `arm/math.hpp`: exp z cephes („ref from ncnn”), sigmoid jako `1/(1+exp(−x))` z odwrotnością przez `vrecpeq_f32` i dwa kroki Newtona, tanh wymierną funkcją z ncnn, GELU w postaci tanh.
- x86: jądra Highway w plikach `-inl.hpp` kompilowane raz na każdy cel SIMD przez `foreach_target.h`, z tablicą wskaźników `HWY_EXPORT` i wyborem `HWY_DYNAMIC_DISPATCH` przy pierwszym wywołaniu ([#561](https://github.com/UbiquitousLearning/mllm/pull/561), [#619](https://github.com/UbiquitousLearning/mllm/pull/619)). Cała jednostka dispatchu jest otoczona `#if !(defined(MLLM_HOST_ARCH_ARM64) || ...)`, więc na ARM (także iOS) się nie kompiluje.
- `mllm-kernel` ([#634](https://github.com/UbiquitousLearning/mllm/pull/634)): dekorator Pythona generuje przy pierwszym wywołaniu źródło C++ ze specjalizacją szablonu i kompiluje je przez tvm-ffi; na CPU jest tylko demonstracyjny `add_constant`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Opy elementowe są osobnymi przebiegami bez fuzji. Interpretacja z kodu w HEAD (bez uruchomienia): pętla NEON w zwykłym `rmsnorm_fp32` ma krok `++d` zamiast 4, więc robi czterokrotnie więcej pracy przy poprawnym wyniku; transpozycja w jednym z przypadków ma `batch = 0` i niczego nie przetwarza; stała `C1` w x86 `vexpq_fast_f32` daje błąd względny do ok. 2,7% dla dużych ujemnych argumentów. Highwayowe sigmoid i GELU nie są eksportowane, więc to martwy kod.

**Jak przenieść do innych silników.** Highway z `foreach_target` to dojrzały sposób na jedną binarkę z kernelami dla wielu poziomów x86; na ARM w obrębie jednego SoC wszystkie rdzenie mają ten sam zestaw instrukcji, więc dispatch funkcji ma sens dopiero przy dystrybucji jednej binarki na różne chipy. Błędy wykryte w kodzie mllm pokazują wartość testów poprawności dla każdego wariantu SIMD z osobna.

**Przydatność dla unpolar.** Brak. ggml-cpu ma własne wektorowe exp i SiLU (`ggml_v_expf`, `ggml_v_silu`) i fused SwiGLU, a commity mllm nie pokazują, że aproksymacje cephes są szybsze albo dokładniejsze. Dispatch w czasie działania jest w mllm wyłączony na ARM; problem wyboru wariantu ISA na iOS (karta O06) rozwiązuje raczej wzorzec z [raportu MNN, T7](alibaba--mnn.md#t7-jedna-binarka-ze-wszystkimi-wariantami-isa-i-wykrywanie-cech-cpu-w-czasie-działania).

### T18. pymllm na Jetsonie: W8A8 z CUTLASS INT8, W4A16 Marlin, scalone projekcje i CUDA graphs w decode

![T18: pymllm na Jetsonie: W8A8 z CUTLASS INT8, W4A16 Marlin, scalone projekcje i CUDA graphs w decode](ubiquitouslearning--mllm/t18.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`63783246bf3a`](https://github.com/UbiquitousLearning/mllm/commit/63783246bf3abdfa60b8111a2e340471b69c37cc) infrastruktura CUDA w pymllm, Marlin W4A16, fused RMSNorm i SiLU·mul, CUDA graphs w decode, [`729ca4c9f28d`](https://github.com/UbiquitousLearning/mllm/commit/729ca4c9f28dae314beee77e15362be159918827) W8A8 z kwantyzacją aktywacji per token w Triton i CUTLASS `int8_scaled_mm`, `MergedLinear` dla QKV i gate/up, [`4f3ed3144b12`](https://github.com/UbiquitousLearning/mllm/commit/4f3ed3144b12170b74f4757084508ca7d53563d2) fused M-RoPE w Triton, usunięcie synchronizacji w decode i wykresy porównawcze z llama.cpp |
| PR | [#640](https://github.com/UbiquitousLearning/mllm/pull/640), [#670](https://github.com/UbiquitousLearning/mllm/pull/670), [#680](https://github.com/UbiquitousLearning/mllm/pull/680) |
| unpolar | **brak**: kernele CUDA dla GPU NVIDIA (SM80–SM89); jedyna lekcja dla Q8_0, czyli jedna kwantyzacja aktywacji na scaloną projekcję, jest już w [T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji) |

**Problem.** Na Jetson Orin (GPU Ampere z pamięcią współdzieloną z CPU) prefill dużych promptów multimodalnych jest ograniczony mocą obliczeniową, a dekwantyzacja wag do FP16 przed GEMM nie korzysta z rdzeni tensorowych INT8.

**Mechanizm.** pymllm (Pythonowa część mllm, struktura wzorowana na SGLang) dostał w 2026 roku trzy ścieżki:

- W8A8 ([#670](https://github.com/UbiquitousLearning/mllm/pull/670)): kernel Triton kwantyzuje aktywacje do int8 z jedną skalą na token (`absmax/127`), CUTLASS `int8_scaled_mm` mnoży int8 × int8 z akumulacją int32 na rdzeniach tensorowych i w epilogu mnoży przez `scale_a[m]·scale_b[n]` (dekwantyzacja w zapisie wyniku). Wagi int8 z jedną skalą na kanał wyjścia są widokiem `[K, N]` column-major na tych samych bajtach co `[N, K]` row-major, bez kopii. Kafel CUTLASS dobierany po M i N; długie prefille dostają 128×128×64.
- W4A16 Marlin ([#640](https://github.com/UbiquitousLearning/mllm/pull/640)): kod Marlin skopiowany z SGLang, wagi AWQ przepakowane raz przy ładowaniu, dekwantyzacja w kernelu.
- Fuzje: `MergedLinear` liczy q/k/v i gate/up jednym GEMM, więc aktywacje kwantyzują się raz na scaloną warstwę; FlashInfer `fused_add_rmsnorm` i `silu_and_mul`; Triton M-RoPE dla Q i K jednego tokenu w jednym przebiegu ([#680](https://github.com/UbiquitousLearning/mllm/pull/680)); CUDA graphs tylko dla decode, z kubełkami rozmiarów batcha; usunięte synchronizacje host-GPU przy samplingu.

**Efekt.** README (z [#680](https://github.com/UbiquitousLearning/mllm/pull/680)): „For `input_len=2048` and `output_len=128`, `pymllm` shows strong prefill gains over llama.cpp on Jetson Orin. Qwen3-VL-2B W8A8 reaches up to 3.12x prefill speedup on AGX Orin 32GB and about 12243 tok/s prefill throughput.” Wykres `assets/jetson/pymllm-jetson-speedup-summary-2048.jpg` (W8A8 wobec Q8_0 llama.cpp, prefill): Orin NX 16GB Qwen3.5-2B 1.36x, Qwen3.5-4B 1.32x, Qwen3-VL-2B 2.65x, Qwen3-VL-4B 2.55x; AGX Orin 32GB 1.34x, 1.32x, 3.12x, 3.04x; decode od 0.96x do 1.14x. W4A16 wobec Q4_0: prefill 1.16x do 1.93x. Wykresy nie podają builda ani flag llama.cpp. pymllm/README: pierwsze wywołanie kernela CUTLASS kompiluje go JIT i „may take about 100 seconds”.

**Koszty i ograniczenia.** Tylko SM80–SM89, walidacja tylko na Jetson Orin (SM87). Kwantyzacja aktywacji to osobne uruchomienie kernela na każdą warstwę liniową, a jedna skala na cały wiersz tokenu pozwala jednemu outlierowi zgrubić cały token. Interpretacja z wykresu: przyspieszenie prefillu dla Qwen3.5 (1.32–1.36x) jest dużo mniejsze niż dla Qwen3-VL (2.55–3.12x), bo warstwy GDN nie są GEMM-ami int8.

**Jak przenieść do innych silników.** W8A8 z kwantyzacją aktywacji per token i dekwantyzacją w epilogu to standard serwerowy (vLLM, SGLang); pymllm pokazuje, że ten sam stos daje duży zysk w prefillu na Jetsonie wobec llama.cpp. Dla llama.cpp na GPU NVIDIA najbliższa lekcja to scalanie projekcji czytających to samo wejście, żeby aktywacje kwantyzować raz.

**Przydatność dla unpolar.** Brak. Kernele są tylko dla CUDA, a unpolar liczy na CPU iPhone'a i na Metalu Maca. Mnożenie Q8_0 na Metalu w b12110 dekwantyzuje wagi do half w pamięci threadgroup (`mul_mm.metal`), a skala per kanał z pymllm nie pasuje do bloków Q8_0 bez rekwantyzacji. Wspólna kwantyzacja aktywacji dla projekcji na tym samym wejściu jest opisana dla CPU w [T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji).

### T19. Chunkwise prefill GDN na CUDA w reprezentacji WY

![T19: Chunkwise prefill GDN na CUDA w reprezentacji WY](ubiquitouslearning--mllm/t19.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`b9c307020b2e`](https://github.com/UbiquitousLearning/mllm/commit/b9c307020b2e200ea43cd67747d1581e4eba85fd) hybryda GDN i pełnej attention dla Qwen3.5 w pymllm, chunkwise prefill w PyTorch i kernel CUDA JIT |
| PR | [#682](https://github.com/UbiquitousLearning/mllm/pull/682) |
| unpolar | **brak**: kernel CUDA dla Jetson Orin bez pomiarów, a PR sam zaleca dla krótkich sekwencji kernel sekwencyjny; prompty unpolar mają do ok. 1000 tokenów na CPU, gdzie b12110 liczy rekurencję sekwencyjnie po tokenach |

**Problem.** Rekurencja GDN liczona token po tokenie to sekwencyjne skanowanie, które w prefillu słabo wykorzystuje GPU: tysiące wątków czeka na poprzedni krok stanu.

**Mechanizm.** [#682](https://github.com/UbiquitousLearning/mllm/pull/682) dzieli prompt na chunki po C tokenów i w każdym chunku używa reprezentacji WY z artykułu o Gated DeltaNet. Wzory z PR:

```text
WY:     wᵢ = βᵢkᵢ − K_<i (W_<iᵀ (βᵢkᵢ))
        ũᵢ = (βᵢ/γᵢ) vᵢ − Ũ_<i (K_<iᵀ (βᵢkᵢ))
Output: O      = γ · (S₀Q − (S₀W)·triu(KᵀQ) + Ũ·triu(KᵀQ))
State:  S_new  = γ_C · (S₀ − (S₀W)Kᵀ + ŨᵀK)
```

γᵢ to skumulowany zanik w chunku, a `triu` to maska przyczynowa. Wewnątrz chunka wyjście i aktualizacja stanu stają się mnożeniami macierzy, a sekwencyjne zostaje tylko przekazanie stanu między chunkami: iteracji jest `ceil(T/C)` zamiast T. Kernel CUDA (`gdn_extend_chunkwise.cuh`, kompilowany JIT) trzyma K i W w pamięci współdzielonej. Jest też backend w PyTorch (`gdn_chunkwise.py`) i zabezpieczenie przed denormalnym `gam_t`.

**Efekt.** Commity i PR nie podają pomiarów. PR stwierdza jakościowo: „For long sequences (T ≳ 512) the in-SMEM K/W reuse pays off; for very short sequences the sequential kernel is preferred (selected automatically).”

**Koszty i ograniczenia.** Tylko CUDA (Jetson Orin, SM87). Forma chunkwise zmienia kolejność obliczeń, więc wynik różni się numerycznie od rekurencji; PR wspomina poprawkę stabilności („Tightened the OPT-3 numerical guard to prevent denormal `gam_t` overflow”).

**Jak przenieść do innych silników.** Silniki GPU z modelami GDN (Qwen3-Next, Qwen3.5) zyskują na formie chunkwise przy długich promptach; to samo robią kernele FLA (flash-linear-attention). Próg długości, od którego chunkwise wygrywa, trzeba zmierzyć na danym sprzęcie.

**Przydatność dla unpolar.** Brak. To kernel CUDA, a unpolar liczy na CPU iPhone'a (formę chunked na Metalu, czyli dla builda na Maca, opisuje [raport MNN, T19](alibaba--mnn.md#t19-gated-deltanet-poza-cpu-arm-chunked-prefill-na-metalu-opencl-i-risc-v)). Na CPU szybszy krok tokenu daje [T7](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach), a forma chunkwise zmieniłaby odczyty bardziej niż przepisanie kroku.

### T20. Backend Ascend: grafy ATB na warstwę, plugin attention z KV cache i statyczne W8A8

![T20: Backend Ascend: grafy ATB na warstwę, plugin attention z KV cache i statyczne W8A8](ubiquitouslearning--mllm/t20.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`77054cbea3e7`](https://github.com/UbiquitousLearning/mllm/commit/77054cbea3e75cec77bf841f0aba74bfe01ed9dc) pierwszy zarys backendu Ascend w trybach NPU i CPU, [`4b414f656ecb`](https://github.com/UbiquitousLearning/mllm/commit/4b414f656ecb1b393cbfd8cd06ef022e281da5f3) pula pamięci urządzenia i op Add przez ATB, [`b77f0afe7147`](https://github.com/UbiquitousLearning/mllm/commit/b77f0afe7147c578fa0097aa517ea52a4f3f57ab) kolejne opy FP16 przez ATB, [`d1615d271844`](https://github.com/UbiquitousLearning/mllm/commit/d1615d2718441ff68f10897dcfbe01d9da9de340) Concat i Slice, [`4942dd17719a`](https://github.com/UbiquitousLearning/mllm/commit/4942dd17719a0cfe9f5d082c502a95480897d3f5) Qwen3 na Ascend: graf ATB na warstwę dekodera, plugin attention z KV cache i W8A8 |
| PR | [#564](https://github.com/UbiquitousLearning/mllm/pull/564), [#621](https://github.com/UbiquitousLearning/mllm/pull/621), [#629](https://github.com/UbiquitousLearning/mllm/pull/629), [#671](https://github.com/UbiquitousLearning/mllm/pull/671) |
| unpolar | **brak**: NPU Huawei Ascend (domyślnie Ascend310B1), którego nie ma w żadnym urządzeniu Apple |

**Problem.** Wywoływanie NPU Ascend pojedynczymi opami (utworzenie operacji ATB, `Setup`, `Execute`, synchronizacja strumienia, zniszczenie) kosztuje na każdym opie narzut hosta i synchronizację.

**Mechanizm.** [#671](https://github.com/UbiquitousLearning/mllm/pull/671) buduje przy pierwszym użyciu jeden graf ATB na warstwę dekodera Qwen3 (RMSNorm, projekcje, normy q i k, RoPE, attention, o_proj, residual, FFN) i trzyma go w cache; embedding, końcowa norma i lm_head zostają w trybie eager. Bufor roboczy grafu tylko rośnie. Plugin attention trzyma KV cache `[1, kv_heads, max_len, head_dim]` w FP16 i składa grupę GQA w wymiar M (Q jako `[kv_heads, grupy·seq_q, head_dim]`), więc K i V nie są powielane. Opcjonalne kubełki długości ograniczają liczbę różnych kształtów widzianych przez `Setup`. Warstwy liniowe W8A8 mają wagi int8 ze skalą na kanał i jedną statyczną skalą aktywacji z kalibracji (`scale_x`); przed każdym mnożeniem graf liczy `x·(1/scale_x)`, zaokrąglenie, obcięcie i rzut do int8. Pula pamięci urządzenia: jedna alokacja (1 GiB domyślnie w HEAD) z wyborem best-fit, bez łączenia wolnych bloków.

**Efekt.** Commity i PR nie podają pomiarów; dokumentacja ostrzega tylko, żeby oddzielać zimny start pierwszego prefillu od stanu ustalonego.

**Koszty i ograniczenia.** Synchronizacja hosta po każdej warstwie i ponowny `Setup` przy każdym wywołaniu. Plugin attention przy każdym kroku i warstwie kopiuje cały ważny prefiks KV do ciągłego bufora i materializuje macierz wyników. Statyczna skala aktywacji wymaga kalibracji i pliku modelu w formacie mllm. Dokumentacja: „Ascend graph 主要服务 Qwen decoder，不是通用 graph compiler” (graf służy dekoderowi Qwen, to nie ogólny kompilator grafów).

**Jak przenieść do innych silników.** Graf na warstwę z buforem roboczym, który tylko rośnie, to tani kompromis między trybem eager a kompilacją całego modelu dla backendów z drogim wywołaniem opu. Złożenie grupy GQA w wymiar M jednego mnożenia nie zależy od sprzętu.

**Przydatność dla unpolar.** Brak. Ascend to NPU Huawei, niedostępne na iPhonie ani Macu. Złożenie GQA w M nie dotyczy b12110, które rozgłasza głowice KV bez kopii.

### T21. OpenCL i XNNPACK: kernele Q4_0 na GPU i statyczne podgrafy z wagami jako wejściami

![T21: OpenCL i XNNPACK: kernele Q4_0 na GPU i statyczne podgrafy z wagami jako wejściami](ubiquitouslearning--mllm/t21.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`d1359b276194`](https://github.com/UbiquitousLearning/mllm/commit/d1359b276194d0fd7b3fe7cfb7128944cf8eb7e5) backend XNNPACK w v1, [`fb4203a85cea`](https://github.com/UbiquitousLearning/mllm/commit/fb4203a85cea39ad011520b382482a8d1e429f22) opy XNNPACK z SDPA i KV cache, [`a5aa83b9a99a`](https://github.com/UbiquitousLearning/mllm/commit/a5aa83b9a99a072b7f51382cdc710e9307393d1e) wagi jako zewnętrzne wejścia XNNPACK („frozen weights”), [`6ef3c5a59f0f`](https://github.com/UbiquitousLearning/mllm/commit/6ef3c5a59f0fa2868a2438da85a33a4bfd26e569) wspólny `pthreadpool` i KV cache po stronie CPU, [`9813a0626756`](https://github.com/UbiquitousLearning/mllm/commit/9813a0626756ebe1fa1df47e0bb085cc58a09fa1) zalążek backendu OpenCL w v2, [`919b7ab845e5`](https://github.com/UbiquitousLearning/mllm/commit/919b7ab845e57665082a31a00123364f27b9937c) backend OpenCL z kernelami Q4_0 i pulą `cl_mem` |
| PR | [#152](https://github.com/UbiquitousLearning/mllm/pull/152), [#159](https://github.com/UbiquitousLearning/mllm/pull/159), [#174](https://github.com/UbiquitousLearning/mllm/pull/174), [#177](https://github.com/UbiquitousLearning/mllm/pull/177), [#354](https://github.com/UbiquitousLearning/mllm/pull/354), [#558](https://github.com/UbiquitousLearning/mllm/pull/558) |
| unpolar | **brak**: OpenCL nie działa na urządzeniach Apple w ścieżce unpolar, a XNNPACK zniknął z mllm razem z v1; problem „frozen weights” (pakowanie wag przy każdej przebudowie runtime) w ggml nie występuje |

**Problem.** Dwa poboczne backendy: XNNPACK (v1, 2024) miał dać zoptymalizowane kernele F32 Google na CPU bez pisania ich od zera, a OpenCL (v2, 2025) liczenie na GPU Adreno i Mali.

**Mechanizm.**

- XNNPACK: każdy op mllm zamiast liczyć dopisuje węzeł do podgrafu XNNPACK, a na końcu modułu powstaje runtime (`xnn_create_runtime_v4`, `xnn_reshape_runtime`, `xnn_setup_runtime_v2`, `xnn_invoke_runtime`). Do [#177](https://github.com/UbiquitousLearning/mllm/pull/177) runtime i `pthreadpool` powstawały od nowa przy każdym forward. [#174](https://github.com/UbiquitousLearning/mllm/pull/174) („Boost xnnpack backend inference speed by freeze tensor weight”) definiuje wagi jako zewnętrzne wejścia (`XNN_VALUE_FLAG_EXTERNAL_INPUT`) z wskaźnikiem na bufor mllm, zamiast stałych podgrafu; komentarz: „in order to avoid extra alloc each epoch in xnnpack”. [#177](https://github.com/UbiquitousLearning/mllm/pull/177) dzieli jeden `pthreadpool` między grafy i przenosi KV cache na CPU.
- OpenCL ([#558](https://github.com/UbiquitousLearning/mllm/pull/558)): GEMV Q4_0 z jedną grupą 128 wątków na wiersz wyjścia i redukcją w pamięci lokalnej, GEMM Q4_0 z jednym wątkiem na element wyjścia (bez kafli w pamięci lokalnej), GEMM F32 z kaflami 16×16, pula `cl_mem` kluczowana rozmiarem, która niczego nie zwalnia. Demo: TinyLlama-1.1B w Q4_0.

**Efekt.** Commity i PR nie podają pomiarów. Dokumentacja OpenCL: „This is an initial implementation. Significant optimizations in memory management and inference speed are planned for future updates.” Od [#558](https://github.com/UbiquitousLearning/mllm/pull/558) żaden commit nie zmienia backendu OpenCL.

**Koszty i ograniczenia.** Interpretacja z kodu: wagi jako wejścia zewnętrzne kierują warstwy w pełni połączone XNNPACK na ścieżkę z dynamicznymi wagami, która pakuje je w trakcie przygotowania runtime, więc pakowanie nie znika, znika tylko trwała alokacja na krok. GEMM Q4_0 w OpenCL czyta i dekwantyzuje każdą wagę raz na wiersz tokenu. XNNPACK działał tylko w F32 i z powielonymi głowicami KV („FIXME: memory waste if n_rep_ > 1”).

**Jak przenieść do innych silników.** Lekcja z XNNPACK: jeśli zewnętrzna biblioteka buduje runtime z grafu, trzeba go budować raz na kształt i trzymać, bo przebudowa przy każdym kroku kosztuje więcej niż kernele oszczędzają. Lekcja z OpenCL: kernel GEMM bez kafli w pamięci lokalnej nie ponownie używa wag w prefillu.

**Przydatność dla unpolar.** Brak. unpolar liczy na CPU iPhone'a i na Metalu Maca; OpenCL nie jest w tej ścieżce, a XNNPACK nie ma w mllm od [#302](https://github.com/UbiquitousLearning/mllm/pull/302). ggml używa wag w miejscu (mmap) i nie przebudowuje runtime co krok.

### T22. lazy_vlm: przycinanie tokenów obrazu według uwagi i leniwe przeliczanie w decode

![T22: lazy_vlm: przycinanie tokenów obrazu według uwagi i leniwe przeliczanie w decode](ubiquitouslearning--mllm/t22.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`dfcc150d2cac`](https://github.com/UbiquitousLearning/mllm/commit/dfcc150d2cac95b96d096e1cd80b8adebb00285c) szkielet `algorithms/lazy_vlm` i `HKVCache`, [`e98125610dbe`](https://github.com/UbiquitousLearning/mllm/commit/e98125610dbe502d8e124af4e80ce2e7878b59ca) harmonogram przycinania i stan wybranych pozycji, [`03b89589ff88`](https://github.com/UbiquitousLearning/mllm/commit/03b89589ff88d2a4b68ef23a01f31c6a118ff211) przycinanie w prefillu i ponowny wybór w decode dla Qwen2.5-VL, [`df4b32addb66`](https://github.com/UbiquitousLearning/mllm/commit/df4b32addb66b55135a0130d017a4517d9d979b9) osobna oś sekwencji cache i stopień 0.2, [`78a3149d696f`](https://github.com/UbiquitousLearning/mllm/commit/78a3149d696f43df5fca465ef4d913ce5dbaafd6) zarządzanie KV cache i stanami ukrytymi, [`7332a8787b4b`](https://github.com/UbiquitousLearning/mllm/commit/7332a8787b4bfb8c8a96dccaa41bdbce4adc6d13) sortowanie opóźnionych pozycji, [`f628546173e8`](https://github.com/UbiquitousLearning/mllm/commit/f628546173e80c835b6026ccb2472c447e0f9c58) op `PagedAttn` zwracający wagi uwagi, [`f6ae3906e659`](https://github.com/UbiquitousLearning/mllm/commit/f6ae3906e65933b7250c17d0d5a759f45c5d7482) `HKVCacheFast` |
| PR | [#402](https://github.com/UbiquitousLearning/mllm/pull/402), [#420](https://github.com/UbiquitousLearning/mllm/pull/420), [#423](https://github.com/UbiquitousLearning/mllm/pull/423), [#424](https://github.com/UbiquitousLearning/mllm/pull/424), [#427](https://github.com/UbiquitousLearning/mllm/pull/427), [#428](https://github.com/UbiquitousLearning/mllm/pull/428), [#440](https://github.com/UbiquitousLearning/mllm/pull/440), [#441](https://github.com/UbiquitousLearning/mllm/pull/441) |
| unpolar | **brak**: przycina tylko tokeny obrazu i zmienia wynik modelu, a unpolar ma model tekstowy z odczytami w granicy 0,01 i zakazem skracania treści elementu |

**Problem.** W modelach wizualno-językowych obraz to setki albo tysiące tokenów, z których wiele po kilku warstwach nie wpływa na odpowiedź, a każdy przechodzi przez wszystkie warstwy w prefillu.

**Mechanizm.** Po warstwach 3, 6, 9, 12, 15 i 18 Qwen2.5-VL (`LazyVLMConfig`, w HEAD stopień 0.2 na każdej) lazy_vlm odrzuca 20% pozostałych tokenów obrazu. Ocena tokenu to uwaga, jaką tekst po obrazie kieruje na ten token, uśredniona po głowicach; przycięte tokeny nie dostają w głębszych warstwach Q, K, V, attention ani MLP. Stany ukryte wybranych tokenów z warstwy przycinania trafiają do cache. W decode wybór powtarza się co krok według uwagi nowego tokenu; token, który w prefillu został odrzucony, a teraz jest potrzebny, jest „leniwie” przeliczany ze stanu ukrytego zapisanego w cache przez kolejne warstwy aż do następnej warstwy przycinania. `HKVCache` adresuje KV pozycją tokenu (różne warstwy trzymają różne podzbiory), a op `PagedAttn` czyta K i V przez listę indeksów i zwraca wagi uwagi potrzebne do oceny.

**Efekt.** Commity i PR nie podają pomiarów. Z konfiguracji (nie z pomiaru): przy 0.2 na sześciu warstwach do warstw od 19. dochodzi najwyżej 0.8⁶ ≈ 26% tokenów obrazu.

**Koszty i ograniczenia.** Stratne z założenia: wynik różni się od gęstego modelu. Wymaga prawdopodobieństw uwagi w warstwach przycinania, co wyklucza kernele FlashAttention, które ich nie zwracają. Interpretacja z kodu (bez uruchomienia): bufor stanów ukrytych jest alokowany na tokeny obrazu, a zapisywany pod pozycjami wszystkich tokenów, a w decode indeksy są mylone z pozycjami.

**Jak przenieść do innych silników.** Dotyczy silników z modelami VLM: przycinanie tokenów obrazu według uwagi tekst→obraz nie wymaga treningu. Potrzebny jest KV cache z dziurami per warstwa (różne zbiory pozycji) albo osobne cache na warstwę, a llama.cpp dzieli komórki KV między warstwy.

**Przydatność dla unpolar.** Brak. Basal to model tekstowy bez tokenów obrazu. Odpowiednik dla tekstu, czyli pomijanie tokenów treści elementu, zmienia wynik i łamie REQ-RUNTIME-PROMPTS (zakaz skracania treści elementu albo pytania dla szybkości).

### T23. Speculative decoding z suffix automaton i weryfikacją drzewa

![T23: Speculative decoding z suffix automaton i weryfikacją drzewa](ubiquitouslearning--mllm/t23.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`a6a67052442e`](https://github.com/UbiquitousLearning/mllm/commit/a6a67052442e7e716a0952b6b271a96d32ea5694) wyszukiwanie draftu w suffix automaton, maska i RoPE dla drzewa oraz porządkowanie KV cache po akceptacji (Qwen 1.5 na CPU) |
| PR | [#254](https://github.com/UbiquitousLearning/mllm/pull/254) |
| unpolar | **brak**: unpolar niczego nie generuje (jeden prefill, softmax nad logitami opcji w ostatniej pozycji), więc nie ma kroków decode do przyspieszenia |

**Problem.** Decode generuje jeden token na przebieg modelu i jest ograniczony przepustowością pamięci. W zadaniach, gdzie odpowiedź powtarza fragmenty promptu (podsumowania, kod, RAG), kolejne tokeny często da się przewidzieć bez modelu draftu.

**Mechanizm.** [#254](https://github.com/UbiquitousLearning/mllm/pull/254) buduje suffix automaton z promptu i dotychczasowego wyjścia. Draft to do `n − 1` tokenów, które w tekście następowały po najwcześniejszym wystąpieniu najdłuższego dopasowanego sufiksu; kilka śladów tworzy drzewo. Weryfikacja to jeden przebieg modelu po `[ostatni zaakceptowany token, draft…]` z `CausalTreeMask` (wiersz draftu kopiuje maskę przodka i odsłania siebie) i `RoPETree` (pozycja = pozycja rodzica + 1). Akceptacja zachłanna: najdłuższy prefiks, w którym token draftu równa się argmax poprzedniej pozycji. Po akceptacji KV cache cofa się o odrzucone pozycje, a zaakceptowane wiersze są kopiowane do kolejnych slotów.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Bezstratne tylko przy samplingu zachłannym; przyspiesza wyłącznie decode. Globalny zmienny stan backendu wiąże model, KV cache i opy RoPE. Kod zniknął razem z v1 w [#302](https://github.com/UbiquitousLearning/mllm/pull/302).

**Jak przenieść do innych silników.** Drafty z suffix automaton (wyszukiwanie w już widzianym tekście) to tani wariant prompt lookup bez modelu draftu; llama.cpp ma własne drafty n-gramowe i lookup.

**Przydatność dla unpolar.** Brak. unpolar robi jeden przebieg prefillu i czyta logity opcji w ostatniej pozycji, bez generowania tokenów.

### T24. MoE na telefonie: grupowanie tokenów po ekspertach i MobiMoE z prefetchem ekspertów

![T24: MoE na telefonie: grupowanie tokenów po ekspertach i MobiMoE z prefetchem ekspertów](ubiquitouslearning--mllm/t24.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`9839c570fd7c`](https://github.com/UbiquitousLearning/mllm/commit/9839c570fd7ca5faef25f16aee6b9377bdced4f4) MiniCPM-MoE 8x2B z grupowaniem tokenów po ekspertach i wariant „mbm” z ładowaniem ekspertów na żądanie oraz prefetchem, [`4fd29d00fddf`](https://github.com/UbiquitousLearning/mllm/commit/4fd29d00fddf03942633f3ffceed4886df55840e) Qwen3-MoE na x86 |
| PR | [#217](https://github.com/UbiquitousLearning/mllm/pull/217), [#619](https://github.com/UbiquitousLearning/mllm/pull/619) |
| unpolar | **brak**: `qwen35` ma gęste FFN we wszystkich 24 warstwach, więc nie ma ekspertów do grupowania ani ładowania |

**Problem.** Model MoE ma wielokrotnie więcej wag niż aktywuje na token. Na telefonie wszystkie eksperty mogą się nie zmieścić w RAM, a liczenie każdego eksperta osobno dla każdego tokenu marnuje ponowne użycie wag.

**Mechanizm.** [#217](https://github.com/UbiquitousLearning/mllm/pull/217) dodał dwa mechanizmy dla MiniCPM-MoE 8x2B:

1. Grupowanie: router (softmax, top-k, renormalizacja wag) daje identyfikatory ekspertów, `argsort` i `bincount` grupują tokeny po ekspertach, a każdy aktywny ekspert liczy MLP raz na swojej grupie tokenów.
2. „mbm” (MobiMoE): w pamięci najwyżej 4 z 8 ekspertów na warstwę, wyrzucanie FIFO. W decode osobny wątek przypięty do rdzenia 6 („assume the little core is CPU 6”) wczytuje z wyprzedzeniem eksperty następnej warstwy według zaszytej tabeli profilowanej offline (ok. 4,6 tys. linii, klucz to para ekspertów wybranych w bieżącej warstwie). W prefillu każdy użyty ekspert jest zwalniany zaraz po obliczeniu.

[#619](https://github.com/UbiquitousLearning/mllm/pull/619) przeniósł Qwen3-MoE na x86 z kernelami Highway ([T17](#t17-kernele-element-wise-szablony-neon-aproksymacje-exp-i-sigmoid-oraz-highway-z-dispatchem-na-x86)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Tabela przewidywań jest specyficzna dla jednego modelu. Prefetch działa tylko w decode z top-2 i batchem 1. Zaszyty numer rdzenia, globalny stan i wątek ładujący czekający aktywnie. Kod MobiMoE zniknął z v1.

**Jak przenieść do innych silników.** Grupowanie tokenów po ekspertach to standard (llama.cpp ma `mul_mat_id`). Prefetch ekspertów następnej warstwy według profilu współaktywacji to sposób na MoE większe niż RAM; zamiast tabeli zaszytej w kodzie lepiej trzymać ją w pliku modelu.

**Przydatność dla unpolar.** Brak. `qwen35` jest gęsty (b12110: `GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr)`), więc żaden z mechanizmów nie ma zastosowania.

### T25. Rzadkie FFN dla modeli z ReLU i elastyczna szerokość warstw

![T25: Rzadkie FFN dla modeli z ReLU i elastyczna szerokość warstw](ubiquitouslearning--mllm/t25.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`40544f9149cf`](https://github.com/UbiquitousLearning/mllm/commit/40544f9149cf657d0111acd9c81fa9a576206868) rzadkie FFN w stylu PowerInfer dla ReLULlama, [`ca6b2a8d8d20`](https://github.com/UbiquitousLearning/mllm/commit/ca6b2a8d8d20f06aae37b81ae61b2cb7b6926162) Elastic LLaMA z szerokością warstw wybieraną przy wywołaniu |
| PR | [#86](https://github.com/UbiquitousLearning/mllm/pull/86), [#98](https://github.com/UbiquitousLearning/mllm/pull/98) |
| unpolar | **brak**: oba mechanizmy wymagają innego modelu (aktywacja ReLU albo checkpoint uczony pod cięcie szerokości), a basal ma SiLU i stałą architekturę |

**Problem.** W FFN z aktywacją ReLU duża część neuronów daje zero, więc wiersze `up` i `down` dla tych neuronów nic nie wnoszą. Osobny pomysł: jeden model, który w czasie działania liczy się węższymi warstwami, gdy brakuje czasu albo baterii.

**Mechanizm.**

- [#86](https://github.com/UbiquitousLearning/mllm/pull/86) („add sparse inference like powerinfer”): `gate_proj` liczy się gęsto, ReLU zeruje część neuronów, a `up_proj` i `down_proj` liczą tylko wiersze, dla których przed-aktywacja bramki jest dodatnia (`sparse_mat_mul_id`). W dostarczonym modelu „predyktorem” jest sama bramka; op `Predictor` i konwerter predyktorów z PyTorch istnieją, ale model ich nie używa.
- [#98](https://github.com/UbiquitousLearning/mllm/pull/98): `ElasticLinear(x, activate_input_dim, activate_output_dim)` bierze prefiks wierszy i kolumn wag; dla każdej warstwy wywołujący podaje parę `{attn_dim, ffn_dim}`. Demo liczy pełną szerokość, a kodu wybierającego szerokość nie ma.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Rzadkie FFN jest dokładne tylko dla modeli z ReLU (ReLULlama); ścieżka NEON ma komentarz „TODO: generated by GPT-4, not tested yet”. Węższa szerokość to inna, mniejsza sieć, której wynik się zmienia; interpretacja: sensowne wyniki wymagają checkpointu uczonego pod takie cięcie. Oba mechanizmy zniknęły z v1.

**Jak przenieść do innych silników.** Rzadkość aktywacji opłaca się tylko przy modelach z ReLU albo po „ReLU-fikacji” i z kernelami, które naprawdę pomijają wiersze. Elastyczna szerokość potrzebuje modelu uczonego tak jak Matryoshka i polityki wyboru szerokości.

**Przydatność dla unpolar.** Brak. `qwen35` ma SiLU w FFN, a SiLU ujemnej przed-aktywacji nie daje dokładnego zera, więc każde pominięcie wierszy zmienia odczyty. Węższy model to inny model, a dozwolone pochodne basal to tylko przycięcie słownictwa i destylowany uczeń o tej samej architekturze (D20 MODEL-04).

### T26. Metodyka pomiarów: ABBA, bitwise oracle, benchmark harness i tracing

![T26: Metodyka pomiarów: ABBA, bitwise oracle, benchmark harness i tracing](ubiquitouslearning--mllm/t26.svg)

| | |
| --- | --- |
| Kategoria | `tooling` |
| Commity | [`ec3360dc7ab5`](https://github.com/UbiquitousLearning/mllm/commit/ec3360dc7ab55210ac6d917fdb5fc7682210bef2) pomiar tokenów na sekundę w v1, [`a319ec1d761e`](https://github.com/UbiquitousLearning/mllm/commit/a319ec1d761e932967f67173db7524edf920053b) licznik mocy z sysfs baterii Androida, [`64d046cae785`](https://github.com/UbiquitousLearning/mllm/commit/64d046cae785c4f063e79336be216ec361910a3e) Perfetto, [`73b960c83235`](https://github.com/UbiquitousLearning/mllm/commit/73b960c83235fa82773debfb36daf62317190919) zalążek narzędzia ARM PMU, [`99446d3b23fb`](https://github.com/UbiquitousLearning/mllm/commit/99446d3b23fb2057ed475223b7fcca21698814fc) `mllm-llm-benchmark`, [`886988eb314b`](https://github.com/UbiquitousLearning/mllm/commit/886988eb314bf31723398fa58ed0cd0d258e0c81) benchmark Qwen3 W4A32-KAI, [`04ddf7ae89d2`](https://github.com/UbiquitousLearning/mllm/commit/04ddf7ae89d2eb8254c8196075c533654d130fad) Tracy ze śledzeniem alokacji, [`9a0a21ded856`](https://github.com/UbiquitousLearning/mllm/commit/9a0a21ded8567076c37edb17f91f639a031500a3) harness benchmarku Qwen3.5 z telemetrią i oracle konwolucji, [`e68ad648c6a2`](https://github.com/UbiquitousLearning/mllm/commit/e68ad648c6a2a00f629a1b57aa22e5469fb39f8d) oracle bitowe dla 1, 4 i 8 wątków |
| PR | [#91](https://github.com/UbiquitousLearning/mllm/pull/91), [#293](https://github.com/UbiquitousLearning/mllm/pull/293), [#382](https://github.com/UbiquitousLearning/mllm/pull/382), [#442](https://github.com/UbiquitousLearning/mllm/pull/442), [#481](https://github.com/UbiquitousLearning/mllm/pull/481), [#487](https://github.com/UbiquitousLearning/mllm/pull/487), [#498](https://github.com/UbiquitousLearning/mllm/pull/498), [#693](https://github.com/UbiquitousLearning/mllm/pull/693), [#694](https://github.com/UbiquitousLearning/mllm/pull/694) |
| unpolar | **częściowa**: nic nie przyspiesza, ale kolejność ABBA z przerwą, mediana i test „bitwise oracle” dla każdego portu kernela to gotowy protokół dla kart O05–O08, uzupełniający trzy świeże procesy i granicę 0,01 |

**Problem.** Zmiany kerneli o kilka procent giną w szumie telefonu (dławienie termiczne, zegary, rdzenie różnej wielkości), a przepisanie kernela łatwo zmienia wynik bez wywracania programu.

**Mechanizm.** Narzędzia z lat 2024–2025: pomiar tokenów na sekundę w v1 ([#91](https://github.com/UbiquitousLearning/mllm/pull/91)), Perfetto ([#382](https://github.com/UbiquitousLearning/mllm/pull/382)) i Tracy ([#498](https://github.com/UbiquitousLearning/mllm/pull/498)) ze spanami per op i czasem życia tensorów, licznik mocy z `voltage_now` i `current_now` baterii Androida ([#293](https://github.com/UbiquitousLearning/mllm/pull/293), usunięty z v1), `mllm-llm-benchmark` z trzema przebiegami i 5 s przerwy ([#487](https://github.com/UbiquitousLearning/mllm/pull/487)). Narzędzie ARM PMU ([#442](https://github.com/UbiquitousLearning/mllm/pull/442)) to w HEAD sam tytuł README.

W 2026 roku PR-y z optymalizacjami Qwen3.5 ustaliły protokół ([#690](https://github.com/UbiquitousLearning/mllm/pull/690), [#693](https://github.com/UbiquitousLearning/mllm/pull/693), [#694](https://github.com/UbiquitousLearning/mllm/pull/694), [#700](https://github.com/UbiquitousLearning/mllm/pull/700), [#701](https://github.com/UbiquitousLearning/mllm/pull/701)):

1. Kolejność ABBA (baza, kandydat, kandydat, baza) z 5 s przerwy, ten sam plik modelu i ten sam zestaw binarek, mediana; telemetria zegarów zapisywana obok (OnePlus: „stable 2.4 GHz”).
2. „Bitwise oracle”: niezależna implementacja referencyjna i asercja identyczności wyjścia i stanu bit w bit, osobno dla każdego toolchaina, dla 1, 4 i 8 wątków; [#693](https://github.com/UbiquitousLearning/mllm/pull/693) dobrał kolejność FMA w NEON tak, żeby była zgodna z pętlą skalarną.
3. Progi akceptacji zapisane z góry: regresja ≤ 2% i zysk ≥ 10% na połowach PP517 ([#693](https://github.com/UbiquitousLearning/mllm/pull/693)); wynik przypięty do konkretnego commita i sumy kontrolnej artefaktu.

**Efekt.** Narzędzia nie przyspieszają. Jedyne liczby z samego benchmarku to przykład z README `mllm-llm-benchmark`: „Average Prefill Speed: 140.24936 tokens/s”, „Average Decode Speed: 77.4008 tokens/s” (Qwen3 W4A32 KAI, ARM64, pp = 128) bez nazwy urządzenia; flaga `-t` jest parsowana, ale nieużywana. Wartość protokołu z 2026 roku widać w odrzuconych kandydatach, które bez niego mogłyby wejść (patrz „Ślepe zaułki i regresje”).

**Koszty i ograniczenia.** Bitwise oracle wymaga zachowania kolejności sumowania, więc wyklucza przepisania algebraiczne, które zmieniają wynik w granicach tolerancji; mllm świadomie odrzucił taką ścieżkę („rejected tolerance track”). Pomiary z jednego urządzenia nie mówią nic o innym („single-device real-model measurement, not an official benchmark”).

**Jak przenieść do innych silników.** ABBA z przerwą i medianą, telemetria zegarów i progi zapisane przed pomiarem kosztują tylko dyscyplinę i nadają się do każdego silnika na telefonach. Oracle bitowe dla portu kernela pozwala oddzielić zmianę wydajności od zmiany numeryki.

**Przydatność dla unpolar.** Częściowa. unpolar ma już protokół (trzy świeże procesy, szczyt `phys_footprint`, ms na element, odczyty w granicy 0,01 względem stock b12110 na tym samym urządzeniu) i nie potrzebuje narzędzi mllm. Do przejęcia są trzy elementy: kolejność ABBA z przerwą przy porównaniu dwóch buildów, bo podłogowy iPhone zwalnia 1,30 do 1,37 razy w ciągłej pętli (M27e); oracle bitowe przy portach kerneli z kart O07 i O08 tam, gdzie kolejność sumowania da się zachować; progi akceptacji zapisane w karcie przed pomiarem.

## Ślepe zaułki i regresje

- **Całe v1 usunięte jednym commitem.** [#302](https://github.com/UbiquitousLearning/mllm/pull/302) (2025-07-21) skasował `src/` razem z XNNPACK ([T21](#t21-opencl-i-xnnpack-kernele-q4_0-na-gpu-i-statyczne-podgrafy-z-wagami-jako-wejściami)), rzadkim FFN i Elastic LLaMA ([T25](#t25-rzadkie-ffn-dla-modeli-z-relu-i-elastyczna-szerokość-warstw)), speculative decoding ([T23](#t23-speculative-decoding-z-suffix-automaton-i-weryfikacją-drzewa)), MobiMoE ([T24](#t24-moe-na-telefonie-grupowanie-tokenów-po-ekspertach-i-mobimoe-z-prefetchem-ekspertów)) i warstwami shadow ([T2](#t2-kwantyzacja-dla-htp-statyczne-w8a8-per-tensor-z-profilowania-aktywacji-i-shadow-outliers-na-cpu-potem-w8a16-z-rotacją)). Żaden z tych mechanizmów nie zostawił w commitach pomiaru, więc nie wiadomo, które coś dawały. Lekcja: technika bez zapisanego pomiaru znika przy pierwszym przepisaniu.
- **KV cache Q8_0, który nigdy nie działał.** [`4761eb610d8e`](https://github.com/UbiquitousLearning/mllm/commit/4761eb610d8e0c2995e7ea17a82329cf5144d31a) dodał kwantyzację K i V do Q8_0, ale kod został wyłączony z komentarzem „TODO: Q8_0 KVCache can not use!!” i zniknął z v1 ([T9](#t9-kv-cache-w-natywnych-głowicach-kv-kernel-gqa-dla-decode-i-projekcje-zapisywane-prosto-do-cache)). Interpretacja z kodu: układ V wzdłuż sekwencji kwantyzował bloki 32 tokenów, a cache dopisywał tokeny pojedynczo.
- **Własna pula wątków domyślna przez cztery dni.** [#531](https://github.com/UbiquitousLearning/mllm/pull/531) włączył `HpcThreadPool` na macOS i Androidzie, [#540](https://github.com/UbiquitousLearning/mllm/pull/540) przywrócił GCD i OpenMP w plikach zadań bez podania powodu ([T15](#t15-wątki-na-cpu-hpcthreadpool-z-aktywnym-czekaniem-gcd-na-apple-openmp-i-limity-wątków)). W 2026 roku [#694](https://github.com/UbiquitousLearning/mllm/pull/694) odrzucił przepisanie puli na zdarzenia: „reverted because it added decode latency (+10–30% on frequent short GEMM pushes)”.
- **SME2 włączone i wyłączone.** [#533](https://github.com/UbiquitousLearning/mllm/pull/533) dodał SME2 do zadań na macOS, [#536](https://github.com/UbiquitousLearning/mllm/pull/536) je wyłączył bez uzasadnienia; kernele SME2 KleidiAI nigdy nie dostały wywołania ([T12](#t12-gemm-fp32-mllm_blas-accelerate-cblas_sgemm-kai-sgemm-i-nieużywane-sme2)).
- **Opcja HTP, która spowalniała.** [#616](https://github.com/UbiquitousLearning/mllm/pull/616) zakomentował `SHORT_DEPTH_CONV_ON_HMX_OFF` z uwagą „The code below will make llm inference slow!!!” ([T4](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86)). Wyłączenie projekcji Conv2D 1×1 z jednostki macierzowej HMX odbierało NPU najszybszą ścieżkę.
- **Wygodniejsze API wolniejsze od starego.** [#219](https://github.com/UbiquitousLearning/mllm/pull/219): potok QNN w Module API „is still slower than the old frontend as it splits too many graphs” ([T1](#t1-prefill-na-npu-qualcomm-i-decode-na-cpu-ze-wspólnym-kv-cache)). Każdy dodatkowy podział grafu to powrót na CPU.
- **Odrzucone kandydaty z protokołem pomiarowym.** [#693](https://github.com/UbiquitousLearning/mllm/pull/693): „sequence-aware I8MM projection candidate” dla Qwen3.5-4B dał „PP69 prefill +4.30% regression vs the ≤2% gate” i nie wszedł. [#694](https://github.com/UbiquitousLearning/mllm/pull/694): przepisania algebraiczne rekurencji GDN odrzucone jako „rejected tolerance track”. [#701](https://github.com/UbiquitousLearning/mllm/pull/701): „backend-wide OpenMP” odrzucony („decode slower and less stable”), a ponowne użycie kernela GQA decode z MiniCPM5 w LFM2.5 odrzucone, bo tokeny rozjeżdżały się od 12. tokenu ([T26](#t26-metodyka-pomiarów-abba-bitwise-oracle-benchmark-harness-i-tracing)).
- **Szybka ścieżka, która dostawała złe dane.** [#502](https://github.com/UbiquitousLearning/mllm/pull/502): v2 przekazywał do tinyBLAS aktywacje F32 zamiast skwantyzowanych i po udanym GEMM liczył jeszcze raz ścieżką `vec_dot` ([T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)). [#447](https://github.com/UbiquitousLearning/mllm/pull/447) naprawił w GEMM NT-T warunek `ldb < n`, przez który kernel po cichu odmawiał wielu kształtów.
- **Martwy kod i błędy w HEAD (interpretacja z kodu, bez uruchomienia).** Kafelkowy `fa2/` bez wywołań, I8GEMM i SME2 bez podłączenia, `loadAnonymousMemoryTensorFromDisk` kopiujący tensor sam na siebie, pętla NEON w `rmsnorm_fp32` z krokiem 1 zamiast 4, offsety `free()` i `madvise` w ZenFS liczone inaczej niż w `malloc()`. README `mllm_blas` przyznaje: „These kernels are still relatively slow, use with caution.”

## Lekcje dla innych silników

1. **Protokół pomiarowy przed optymalizacją** (wszystkie silniki na telefonach). ABBA z przerwą, mediana, telemetria zegarów, oracle bitowe dla portu kernela i progi akceptacji zapisane przed pomiarem pozwoliły mllm odrzucić kilka kandydatów, które bez tego mogłyby wejść ([T26](#t26-metodyka-pomiarów-abba-bitwise-oracle-benchmark-harness-i-tracing)).
2. **Każdy op hybrydy GDN w profilu** (silniki CPU z Qwen3.5 i Qwen3-Next). Krok rekurencji z dwoma przejściami po wierszu stanu i normalizacją q, k raz na token ([T7](#t7-gated-deltanet-na-cpu-dwa-przejścia-po-wierszu-stanu-i-równoległość-po-głowicach)) to oczywista poprawka. Mniej oczywiste jest to, że zapomniana jednowątkowa konwolucja zajmowała ok. jednej czwartej prefillu ([T8](#t8-konwolucja-przyczynowa-gdn-na-neon-cztery-kanały-naraz-historia-przesuwana-w-rejestrach)).
3. **Kafel i8mm w prefillu i wykrywanie ISA także na Apple** (silniki CPU ARM). Przejście z kafla jednowierszowego na czterowierszowy dało MiniCPM5-1B +82% prefillu ([T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji)). Wykrywanie ograniczone do `getauxval` po cichu wyłącza tę ścieżkę na iOS i macOS; potrzebny jest odczyt `sysctl hw.optional.arm.FEAT_I8MM`.
4. **Jedna kwantyzacja aktywacji na grupę projekcji** (silniki z iloczynami int8 na CPU i GPU). q/k/v i gate/up czytają to samo wejście; mllm na CPU ([T6](#t6-kleidiai-w4a8-na-cpu-kafel-i8mm-w-prefillu-i-wspólna-kwantyzacja-aktywacji-projekcji)) i pymllm na GPU ([T18](#t18-pymllm-na-jetsonie-w8a8-z-cutlass-int8-w4a16-marlin-scalone-projekcje-i-cuda-graphs-w-decode)) kwantyzują je raz.
5. **Wątki na telefonach z rdzeniami różnej wielkości** (silniki mobilne). Drobniejszy podział pracy pomaga tam, gdzie są małe rdzenie (Pixel: −15% czasu prefillu, OnePlus: −2.5 do −5.3%). Pula z aktywnym czekaniem wygrywa z budzeniem przez zdarzenia przy krótkich GEMM-ach, a prefill i decode mają różne optima liczby wątków ([T15](#t15-wątki-na-cpu-hpcthreadpool-z-aktywnym-czekaniem-gcd-na-apple-openmp-i-limity-wątków)).
6. **NPU: statyczne grafy całego modelu, krótkie chunki prefillu** (silniki z backendem NPU). Na HTP koszt wywołania prawie nie rośnie od 1 do 32 tokenów (interpretacja z pomiarów [#624](https://github.com/UbiquitousLearning/mllm/pull/624)), więc chunk 32 jest tam rozsądny. Przepisania pod statyczną kwantyzację (maska `rowmin − 20`, sigmoid ze stałymi qparams, Conv2D 1×1 zamiast Linear) przenoszą się na inne NPU ([T4](#t4-qnn-aot-cały-model-jako-statyczne-grafy-htp-kompilowane-na-hoście-x86), [T5](#t5-recipe-kwantyzacji-aot-w4a16-z-lpbq-linear-jako-conv2d-1x1-przepisania-pod-kwantyzację-i-single-head-attention)).
7. **Kopiowanie kerneli ggml to tani start, ale dispatch trzeba testować** (nowe silniki). Formaty i kernele ggml są na MIT i działają w obcym silniku, ale [#502](https://github.com/UbiquitousLearning/mllm/pull/502) pokazuje, że zły format danych nie wywraca programu, tylko zmienia ścieżkę ([T10](#t10-kernele-z-ggml-i-llamafile-bloki-q4_0-i-q8_0-tinyblas-q8_0-x-q8_0-i-przeplatany-gemm-q4_0)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`beb579bcaece`](https://github.com/UbiquitousLearning/mllm/commit/beb579bcaecee1015d0d31d3a8069ed061f25e29); jednostką jest commit squash albo zmergowany pull request porównany z pierwszym rodzicem. Większość wpisów to merge commity „Merge pull request #N”, więc diff obejmuje cały PR.
- Pominięte automatycznie: 52 commity (51 zmienia tylko docs, CI albo testy, 1 pusty). Pozostałe 392 przejrzane po opisie i katalogach; 156 uznanych za związane z wydajnością.
- Przeczytane w całości (diff i opis PR): wszystkie 156. Kandydatów z grupy Qwen3.5 i GDN przeczytał autor analizy; pozostałe dziewięć grup tematycznych przeczytali subagenci (ok. 15–20 commitów na grupę) i zapisali notatki z pełnymi SHA i cytatami, które autor scalił i sprawdził wyrywkowo w kodzie. Dodatkowo: commity składowe [#690](https://github.com/UbiquitousLearning/mllm/pull/690) (`0310517c`, `2972a134`, `e2492f22`), pełne opisy PR-ów [#690](https://github.com/UbiquitousLearning/mllm/pull/690), [#693](https://github.com/UbiquitousLearning/mllm/pull/693), [#694](https://github.com/UbiquitousLearning/mllm/pull/694), [#700](https://github.com/UbiquitousLearning/mllm/pull/700) i [#701](https://github.com/UbiquitousLearning/mllm/pull/701) przez `gh api` oraz wykres `assets/jetson/pymllm-jetson-speedup-summary-2048.jpg` obejrzany przez autora.
- Porównania z llama.cpp odnoszą się do tagu `b12110` (`ggml-cpu/ops.cpp`, `ggml-cpu.c`, `src/models/qwen35.cpp`, `src/models/delta-net-base.cpp`) w lokalnym klonie.
- Czego analiza nie obejmuje: historii v1 sprzed [#59](https://github.com/UbiquitousLearning/mllm/pull/59) (niewidoczna w `main`); kodu vendorowanego (KleidiAI, XNNPACK, Highway, CUTLASS, Marlin, FlashInfer), ocenianego tylko przez sposób użycia; zewnętrznego „Technical Report” o QNN AOT, do którego linkuje README; pomiarów, których autor analizy nie powtórzył. Wnioski o błędach w kodzie HEAD są interpretacją z lektury, bez uruchomienia.
- Profil unpolar pochodzi z `et/unpolar/unpolar-architecture` w commicie `555d3a9` z 2026-12-06, czyli sprzed 4 dni.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2024-01-23 | [`a872e200b3a6`](https://github.com/UbiquitousLearning/mllm/commit/a872e200b3a692dabbb3c7afb56d9e2868304f45) | `kernels` | feat: New Model LLaVA (#59) | T10 |
| 2024-03-19 | [`df557bd851d1`](https://github.com/UbiquitousLearning/mllm/commit/df557bd851d1bba3473bbcdc401b08055e7207a3) | `cpu-overhead` | Feat: Optimize the operation process (#69) | T16 |
| 2024-07-14 | [`9d18d3daeb5b`](https://github.com/UbiquitousLearning/mllm/commit/9d18d3daeb5b5ed86aa9562aebb897d3ce4950f3) | `attention` | feat: Add  Multi-Head Latent Attention(MLA) support. (#90) | T13 |
| 2024-07-15 | [`40544f9149cf`](https://github.com/UbiquitousLearning/mllm/commit/40544f9149cf657d0111acd9c81fa9a576206868) | `model-architecture` | feat: add sparse inference like powerinfer (#86) | T25 |
| 2024-07-15 | [`ec3360dc7ab5`](https://github.com/UbiquitousLearning/mllm/commit/ec3360dc7ab55210ac6d917fdb5fc7682210bef2) | `tooling` | feat: Inference speed(tokens/s) profiling (#91) | T26 |
| 2024-07-18 | [`ca6b2a8d8d20`](https://github.com/UbiquitousLearning/mllm/commit/ca6b2a8d8d20f06aae37b81ae61b2cb7b6926162) | `model-architecture` | feat: add elastic llama (#98) | T25 |
| 2024-07-22 | [`56a0603c7d09`](https://github.com/UbiquitousLearning/mllm/commit/56a0603c7d09fd53f8783526ff59443807a2af2a) | `memory` | perf: Use `vector shared_ptr Tensor   Tensor::graphs` (#101) | T16 |
| 2024-07-30 | [`affe9466cc4e`](https://github.com/UbiquitousLearning/mllm/commit/affe9466cc4e8f39935354d91cc20cc6027a5f30) | `quantization` | perf: add AArch64 GEMM/GEMV for q4_0. (#104) | T10 |
| 2024-08-05 | [`85a3f5554712`](https://github.com/UbiquitousLearning/mllm/commit/85a3f55547123dc8055a051f3ad7f0230eeb2571) | `kernels` | GEMV + Bias mixed precision support for ARM Devices (#109) | T10 |
| 2024-08-06 | [`a1b451eb69bb`](https://github.com/UbiquitousLearning/mllm/commit/a1b451eb69bb0b62676e3100011ff598e951543f) | `kernels` | feat: llamafile_sgemm bias support (#111) | T10 |
| 2024-08-06 | [`d721b36bafaa`](https://github.com/UbiquitousLearning/mllm/commit/d721b36bafaa05a18088d93f3a6385dd1c689c74) | `cpu-overhead` | Disable OpenMP. (#110) | T15 |
| 2024-08-09 | [`83d65df0669d`](https://github.com/UbiquitousLearning/mllm/commit/83d65df0669d9be866741da8e94fe146cc49f3b7) | `hardware-backends` | Preliminary implementation on Qualcomm NPU (QNN) backend. (#112) | T1 |
| 2024-08-20 | [`d298d73d89c2`](https://github.com/UbiquitousLearning/mllm/commit/d298d73d89c22beb181a9121361b454c11e77804) | `kernels` | perf:  CPU Function: +-*/ (#122) | T17 |
| 2024-10-09 | [`d1359b276194`](https://github.com/UbiquitousLearning/mllm/commit/d1359b276194d0fd7b3fe7cfb7128944cf8eb7e5) | `hardware-backends` | Xnnpack backend support (#152) | T21 |
| 2024-10-18 | [`293f6d238ea6`](https://github.com/UbiquitousLearning/mllm/commit/293f6d238ea652aaffe10f89cab1917ead127ad6) | `quantization` | feat: add_profilling_activation (#154) | T2 |
| 2024-10-23 | [`722d27de3a5f`](https://github.com/UbiquitousLearning/mllm/commit/722d27de3a5f96ae2ea4545ca21dd5b046080782) | `memory` | fix: mv `Tensor::graph` to `Module.activation_tensors`; (#164) | T16 |
| 2024-10-26 | [`64dd7b6e78ca`](https://github.com/UbiquitousLearning/mllm/commit/64dd7b6e78cae5301b8394e16f27c3e6bac6490b) | `hardware-backends` | QNN Module API(new frontend) Preliminary Support (#158) | T3 |
| 2024-10-29 | [`adfbdfbc51e2`](https://github.com/UbiquitousLearning/mllm/commit/adfbdfbc51e22642d569ad7c44b6c9b4db5141bb) | `hardware-backends` | QNN New Frontend End to End Inference (#170) | T1 |
| 2024-10-31 | [`fb4203a85cea`](https://github.com/UbiquitousLearning/mllm/commit/fb4203a85cea39ad011520b382482a8d1e429f22) | `hardware-backends` | feat: Xnnpack backend support (#159) | T21 |
| 2024-11-01 | [`a5aa83b9a99a`](https://github.com/UbiquitousLearning/mllm/commit/a5aa83b9a99a072b7f51382cdc710e9307393d1e) | `hardware-backends` | feat: Boost xnnpack backend inference speed by freeze tensor weight. (#174) | T21 |
| 2024-11-05 | [`6ef3c5a59f0f`](https://github.com/UbiquitousLearning/mllm/commit/6ef3c5a59f0fa2868a2438da85a33a4bfd26e569) | `hardware-backends` | feat: drop xnn wrapper and move xnnwrapper to new front-end (#177) | T21 |
| 2024-11-07 | [`c2c3c68191c3`](https://github.com/UbiquitousLearning/mllm/commit/c2c3c68191c3e4e4626c48776bf36330f267e1a6) | `hardware-backends` | feat: QNN New Frontend Phonelm Support and Refactors (#179) | T1 |
| 2024-11-14 | [`11a2fb2ab72b`](https://github.com/UbiquitousLearning/mllm/commit/11a2fb2ab72b55cf89427ac3832b7e4f83513bfd) | `batching-scheduling` | feat: QNN Multi Chunk Execution in New Frontend (#191) | T1 |
| 2024-11-22 | [`57893c833479`](https://github.com/UbiquitousLearning/mllm/commit/57893c83347901a561c21028ea64246016c9bd51) | `kernels` | perf: i8 * i8 -  fp32 GEMM Boost && feat: conv2d im2cal (#187) | T11 |
| 2024-11-24 | [`4761eb610d8e`](https://github.com/UbiquitousLearning/mllm/commit/4761eb610d8e0c2995e7ea17a82329cf5144d31a) | `kv-cache` | feat: Q80 KV cache | T9 |
| 2024-11-27 | [`c921e906e4a9`](https://github.com/UbiquitousLearning/mllm/commit/c921e906e4a9d38eae85cc1e21f6fd456bffcd46) | `memory` | feat add `dealloc` for  `activation_tensors` for only CPU Backend. (#201) | T16 |
| 2024-12-05 | [`31979a3b1cef`](https://github.com/UbiquitousLearning/mllm/commit/31979a3b1cef8483f1da4fa13155efb25b975415) | `memory` | fix: free `to` Tensor in Matmul files. (#210) | T16 |
| 2025-01-03 | [`9839c570fd7c`](https://github.com/UbiquitousLearning/mllm/commit/9839c570fd7ca5faef25f16aee6b9377bdced4f4) | `model-architecture` | feat: Add MiniCPM MoE  8x2B. (#217) | T24 |
| 2025-01-08 | [`5bc706147625`](https://github.com/UbiquitousLearning/mllm/commit/5bc706147625691b836b4944184f7c3f55e1a692) | `hardware-backends` | feat: QNN New Frontend Pipeline (#219) | T1 |
| 2025-03-03 | [`ddf188bc6bd7`](https://github.com/UbiquitousLearning/mllm/commit/ddf188bc6bd764505fc24539bb440c75ae0518d4) | `quantization` | refactor: QNN Refactor (#250) | T2 |
| 2025-03-21 | [`a7e3c58a1c1f`](https://github.com/UbiquitousLearning/mllm/commit/a7e3c58a1c1f4636c27d0bd9d916d17c13484b99) | `quantization` | fix: qnn profile quant bugs (#256) | T2 |
| 2025-05-27 | [`41853d72c415`](https://github.com/UbiquitousLearning/mllm/commit/41853d72c415d0d889b75de651b88e8866fa305b) | `cpu-overhead` | feat: set Eager Execution for CPU Backend;  (#287) | T10 |
| 2025-06-10 | [`a6a67052442e`](https://github.com/UbiquitousLearning/mllm/commit/a6a67052442e7e716a0952b6b271a96d32ea5694) | `speculative-decoding` | feat: Add retrieval-based speculative decoding support to Qwen 1.5 for CPU backend (#254) | T23 |
| 2025-06-14 | [`a319ec1d761e`](https://github.com/UbiquitousLearning/mllm/commit/a319ec1d761e932967f67173db7524edf920053b) | `tooling` | feat: Power Counter (#293) | T26 |
| 2025-07-21 | [`833f5a0c42b5`](https://github.com/UbiquitousLearning/mllm/commit/833f5a0c42b558dabafcf836bd11acac86d1b89b) | `memory` | refactor:  A journey of a thousand miles begins with a single step. (#302) | T16 |
| 2025-07-23 | [`4a8c7b269972`](https://github.com/UbiquitousLearning/mllm/commit/4a8c7b269972a8622f1e3a36e4dac442e20e0e4d) | `memory` | feat(core, x86, compile): X86 Backend Allocator, Compiler IR README. (#310) | T16 |
| 2025-07-26 | [`1978f3ce3617`](https://github.com/UbiquitousLearning/mllm/commit/1978f3ce3617e19f51b3e17eec8f00ef827a306a) | `memory` | fix(cpu): adjust memory alignment for different CPU architectures (#323) | T16 |
| 2025-07-26 | [`9790abebcf90`](https://github.com/UbiquitousLearning/mllm/commit/9790abebcf90c325412d2fca1985e36ad68b8ec2) | `memory` | feat(core): implement basic task dispatching and memory management (#321) | T15 |
| 2025-07-26 | [`b039cbbbf845`](https://github.com/UbiquitousLearning/mllm/commit/b039cbbbf845d5a0d3de6929134b6dc206a9098b) | `memory` | refactor(cpu): remove x86-specific memory operations and simplify all… (#324) | T16 |
| 2025-07-27 | [`41583205126b`](https://github.com/UbiquitousLearning/mllm/commit/41583205126b2c1e2b455d064bce1aa6d2ff703c) | `memory` | feat(core): implement FillOp and optimize CPU allocation (#325) | T16 |
| 2025-07-31 | [`21d993000ee2`](https://github.com/UbiquitousLearning/mllm/commit/21d993000ee2af09f1fffc51728045bc7c880348) | `kernels` | feat(cpu): add support for element-wise operations (#342) | T17 |
| 2025-07-31 | [`4e32b80cc84c`](https://github.com/UbiquitousLearning/mllm/commit/4e32b80cc84c46d0c6296d29829e8505b504d13b) | `kernels` | refactor(arm): remove unused code and add CPU architecture checks (#343) | T17 |
| 2025-07-31 | [`4f711c13122d`](https://github.com/UbiquitousLearning/mllm/commit/4f711c13122d900b93983676e6116b7faa5a0f52) | `build` | feat(cpu arm backend): add apple silicon support (#338) | T12 |
| 2025-07-31 | [`80359b165043`](https://github.com/UbiquitousLearning/mllm/commit/80359b1650438dd97b547edfe8046f106bf09665) | `kernels` | feat(cpu arm backend): add kleidiai submodule for CPU backend (#344) | T6 |
| 2025-08-01 | [`7aaddb184266`](https://github.com/UbiquitousLearning/mllm/commit/7aaddb184266e99bd2304fd25807fab88cef0c1b) | `quantization` | feat(cpu): add layer normalization and optimize bit-packing (#348) | T11 |
| 2025-08-01 | [`cc7e4784bad1`](https://github.com/UbiquitousLearning/mllm/commit/cc7e4784bad1c21b923a44c063d69d1b55bf31b0) | `kernels` | feat(cpu): add support for transpose and permute operations (#345) | T17 |
| 2025-08-02 | [`ca6334df4288`](https://github.com/UbiquitousLearning/mllm/commit/ca6334df42887ca6d709bde52f71d886a9950c4e) | `quantization` | feat(arm cpu): move ggml things from v1 to v2 (#350) | T10 |
| 2025-08-03 | [`5df88e307375`](https://github.com/UbiquitousLearning/mllm/commit/5df88e30737516d34c421f298665dcda3425f934) | `cpu-overhead` | feat(async): add support for multiple concurrent tasks and improve lo… (#353) | T15 |
| 2025-08-03 | [`c0cc606d71ee`](https://github.com/UbiquitousLearning/mllm/commit/c0cc606d71ee10142c496e68d389434b4ecb63c4) | `kv-cache` | feat(core, lmcache): Dynamic Cache. (#351) | T9 |
| 2025-08-03 | [`ce0a213d9fde`](https://github.com/UbiquitousLearning/mllm/commit/ce0a213d9fde3893584a282c9ef9e6b31ea7ba8b) | `cpu-overhead` | feat(engine): add support for async execution of Modules (#352) | T15 |
| 2025-08-04 | [`9813a0626756`](https://github.com/UbiquitousLearning/mllm/commit/9813a0626756ebe1fa1df47e0bb085cc58a09fa1) | `hardware-backends` | feat(backends): add OpenCL backend support (#354) | T21 |
| 2025-08-04 | [`b4957b3a3f0d`](https://github.com/UbiquitousLearning/mllm/commit/b4957b3a3f0d0044240c61fb5ff92bc724040d7b) | `graphs-compilation` | feat(auto_tune): implement auto tuning functionality for CPU operations (#356) | T15 |
| 2025-08-05 | [`47c3e1608fa3`](https://github.com/UbiquitousLearning/mllm/commit/47c3e1608fa3e1214288f5518f3ea743ccb5c7d3) | `attention` | feat(cpu): add flash attention 2 implementation for CPU (#357) | T13 |
| 2025-08-05 | [`6cdd5818ba6a`](https://github.com/UbiquitousLearning/mllm/commit/6cdd5818ba6ac3c1e483f1f98a26cb2540d2c550) | `quantization` | feat(quantizer): add quantization tool for MLLM parameters (#358) | T10 |
| 2025-08-08 | [`2aa97c3ae097`](https://github.com/UbiquitousLearning/mllm/commit/2aa97c3ae097be662c86faa6eebfadc7f8814363) | `attention` | feat(cpu): implement FlashAttention2 kernel for CPU (#361) | T13 |
| 2025-08-08 | [`8c128f90c66c`](https://github.com/UbiquitousLearning/mllm/commit/8c128f90c66c666b977d0c64a942df7877f0f42c) | `attention` | feat(cpu): add flash attention2 operator support (#362) | T13 |
| 2025-08-09 | [`574d85d7bfab`](https://github.com/UbiquitousLearning/mllm/commit/574d85d7bfab65aaa4b946ee4a3607d6c985860d) | `attention` | refactor(cpu): optimize FlashAttention2 implementation and update doc… (#363) | T13 |
| 2025-08-10 | [`9d12d9e7c6e5`](https://github.com/UbiquitousLearning/mllm/commit/9d12d9e7c6e51dec732b083b0be21c8521fc19ed) | `kernels` | feat(arm): add HPC SGEMV kernel support for MLLM (#365) | T12 |
| 2025-08-10 | [`ae34f2189a73`](https://github.com/UbiquitousLearning/mllm/commit/ae34f2189a733611a7b34c4404d2394d75810a2f) | `kernels` | feat(cpu): add BLAS support and ARM optimization (#364) | T12 |
| 2025-08-13 | [`a6818f116240`](https://github.com/UbiquitousLearning/mllm/commit/a6818f116240d8659be90d1fbd21a8f816b74010) | `kernels` | refactor(cpu): replace hpc_sgemm with mllm_blas_sgemm (#367) | T12 |
| 2025-08-13 | [`cc6401b78d94`](https://github.com/UbiquitousLearning/mllm/commit/cc6401b78d941161f448a28c97675a327568e320) | `kv-cache` | feat(core): add support for SliceOp and implement StaticCache (#368) | T9 |
| 2025-08-14 | [`50de914abbac`](https://github.com/UbiquitousLearning/mllm/commit/50de914abbacaa1dc2e3bbf0a59056bec434a71e) | `kv-cache` | feat(qwen2vl): implement KV cache and reshape op (#373) | T9 |
| 2025-08-15 | [`e2507d415a82`](https://github.com/UbiquitousLearning/mllm/commit/e2507d415a8214a7205f87aca70b432e186db5de) | `kernels` | feat(core): add support for BLAS and optimize linear operations (#375) | T12 |
| 2025-08-16 | [`b0f3cdadc04c`](https://github.com/UbiquitousLearning/mllm/commit/b0f3cdadc04c5893a01427217c179504b321da2e) | `kernels` | feat(cpu/arm): Add LlamaFile SGEMM kernel and corresponding unit tests (#377) | T12 |
| 2025-08-16 | [`b32bf9957001`](https://github.com/UbiquitousLearning/mllm/commit/b32bf9957001716fdb14cca794f6696b65a4c932) | `kernels` | feat(qwen2vl): add text generation and optimize conv3d operation (#376) | T12 |
| 2025-08-17 | [`c2710e9dc498`](https://github.com/UbiquitousLearning/mllm/commit/c2710e9dc49884a3fb0c5332c5147164ade7af5c) | `kernels` | fix(cpu/arm): some llama file bugs. (#378) | T12 |
| 2025-08-17 | [`f3c76b68e29b`](https://github.com/UbiquitousLearning/mllm/commit/f3c76b68e29b8f8a58f70c795db4ad6d37e4cfd7) | `kernels` | feat(arm): add KLEIDIAI support for ARM backend (#379) | T6 |
| 2025-08-18 | [`585c9702de92`](https://github.com/UbiquitousLearning/mllm/commit/585c9702de928688b85c6b8699470a8c26ce6d24) | `quantization` | feat(qwen2_vl): add model support and quantization for Qwen-2VL (#380) | T6 |
| 2025-08-19 | [`64d046cae785`](https://github.com/UbiquitousLearning/mllm/commit/64d046cae785c4f063e79336be216ec361910a3e) | `tooling` | feat(perf): integrate Perfetto for performance tracing (#382) | T26 |
| 2025-08-20 | [`5d81b0fc7b8c`](https://github.com/UbiquitousLearning/mllm/commit/5d81b0fc7b8c467723ad24773a897970fb5a8095) | `kernels` | fix(NDK): compile error. Add mllm_blas_sgemm (#384) | T12 |
| 2025-08-21 | [`761c43b63589`](https://github.com/UbiquitousLearning/mllm/commit/761c43b635892ad34af660fed4a766b5700079d8) | `kernels` | feat(audio): implement Bluestein's algorithm for non-power-of-2 FFT (… (#389) | T17 |
| 2025-08-22 | [`d96be44dcfbf`](https://github.com/UbiquitousLearning/mllm/commit/d96be44dcfbfeeec03c00713d1d24dacdaaeecbe) | `quantization` | perf(qwen2_vl): update quantization config and improve ARGeneration (#390) | T6 |
| 2025-08-23 | [`5a346b36c4ee`](https://github.com/UbiquitousLearning/mllm/commit/5a346b36c4ee9824033acd329af1c034df07b9aa) | `kernels` | fix(x86 backend): optimize performance and fix issues | T12 |
| 2025-08-25 | [`962e386ebbd2`](https://github.com/UbiquitousLearning/mllm/commit/962e386ebbd2da53f244d4b350ca26bffe8dec74) | `cpu-overhead` | fix(mllm): update OpenMP settings and optimize CPU operations (#398) | T15 |
| 2025-08-26 | [`dfcc150d2cac`](https://github.com/UbiquitousLearning/mllm/commit/dfcc150d2cac95b96d096e1cd80b8adebb00285c) | `model-architecture` | feat(algorithms): add lazy_vlm algorithm and update related files (#402) | T22 |
| 2025-09-02 | [`e98125610dbe`](https://github.com/UbiquitousLearning/mllm/commit/e98125610dbe502d8e124af4e80ce2e7878b59ca) | `model-architecture` | feat(lazy_vlm, nn::sequential): add lazy VLM support for Qwen-2.5VL. Add 🍬🍬🍬 nn::sequential (#420) | T22 |
| 2025-09-04 | [`03b89589ff88`](https://github.com/UbiquitousLearning/mllm/commit/03b89589ff88d2a4b68ef23a01f31c6a118ff211) | `model-architecture` | feat(lazy_vlm): implement pruning for Qwen-2.5VL decoder layers (#423) | T22 |
| 2025-09-04 | [`df4b32addb66`](https://github.com/UbiquitousLearning/mllm/commit/df4b32addb66b55135a0130d017a4517d9d979b9) | `model-architecture` | feat(lazy_vlm): implement normal prefill and decode logic (#424) | T22 |
| 2025-09-05 | [`7332a8787b4b`](https://github.com/UbiquitousLearning/mllm/commit/7332a8787b4bfb8c8a96dccaa41bdbce4adc6d13) | `model-architecture` | perf(lazy_vlm): optimize model performance and debugging (#428) | T22 |
| 2025-09-05 | [`78a3149d696f`](https://github.com/UbiquitousLearning/mllm/commit/78a3149d696f43df5fca465ef4d913ce5dbaafd6) | `kv-cache` | refactor(lazy_vlm): optimize KV cache management and update process (#427) | T22 |
| 2025-09-06 | [`d503125c0b9d`](https://github.com/UbiquitousLearning/mllm/commit/d503125c0b9db89cb90eae75f1862cba65052c7a) | `kernels` | docs(roadmap): update roadmap with new features and improvements (#429) | T9 |
| 2025-09-07 | [`9f406d2101a4`](https://github.com/UbiquitousLearning/mllm/commit/9f406d2101a45a465a1aa82e8a10f05bff312ccf) | `kernels` | feat(arm): add NT-T matmul kernel and optimize lazy VLM performance (#431) | T12 |
| 2025-09-09 | [`02bbfac8b3f4`](https://github.com/UbiquitousLearning/mllm/commit/02bbfac8b3f441c210755db8fde5527156f56a68) | `quantization` | refactor(mllm_blas): implement I8GEMM using bitspack (#438) | T11 |
| 2025-09-09 | [`73b0f1fafcfe`](https://github.com/UbiquitousLearning/mllm/commit/73b0f1fafcfe5ef763928cc78277a9aff54066b3) | `kernels` | feat(cpu): add mllm_blas_linear kernel for ARM CPUs (#436) | T12 |
| 2025-09-09 | [`d093c6cb3c3a`](https://github.com/UbiquitousLearning/mllm/commit/d093c6cb3c3affa01888a9a673d69d7345fefc40) | `quantization` | feat(cpu): u1-u7 bitspack packing (#437) | T11 |
| 2025-09-10 | [`4c2e990142da`](https://github.com/UbiquitousLearning/mllm/commit/4c2e990142da9110856dd12e426414838e1dcb82) | `quantization` | V2 (#439) | T10 |
| 2025-09-10 | [`f628546173e8`](https://github.com/UbiquitousLearning/mllm/commit/f628546173e80c835b6026ccb2472c447e0f9c58) | `kv-cache` | feat(core): add PagedAttnOp implementation (#440) | T22 |
| 2025-09-12 | [`f6ae3906e659`](https://github.com/UbiquitousLearning/mllm/commit/f6ae3906e65933b7250c17d0d5a759f45c5d7482) | `kv-cache` | fix(lazy_vlm): update HKVCacheFast and Qwen2.5VL model implementations (#441) | T22 |
| 2025-09-14 | [`73b960c83235`](https://github.com/UbiquitousLearning/mllm/commit/73b960c83235fa82773debfb36daf62317190919) | `tooling` | feat(build): Move FFI and auto tune to experiments. Add mllm-arm-pmu tool (#442) | T26 |
| 2025-09-24 | [`eaa1f4d772db`](https://github.com/UbiquitousLearning/mllm/commit/eaa1f4d772dbccff400bd022367e104856457eb6) | `kv-cache` | feat(xxHash): integrate xxHash library for hashing functionality (#457) | T14 |
| 2025-10-06 | [`74b02d1b7290`](https://github.com/UbiquitousLearning/mllm/commit/74b02d1b72903bfc5a14cae3ac970145bf19c634) | `kv-cache` | feat(lmcache, paged_attn): implement ZenFS with mmap-based blob storage and recovery. Coworks with special paged_attn ke | T14 |
| 2025-10-10 | [`3e186115dffc`](https://github.com/UbiquitousLearning/mllm/commit/3e186115dffcfaf5f7b76df85bc39f2daf16b39e) | `hardware-backends` | QNN Graph Building Core Features (#463) | T1 |
| 2025-10-14 | [`e19bf81a68cd`](https://github.com/UbiquitousLearning/mllm/commit/e19bf81a68cd13ffecd6a7e91eaae93b4f4af1a5) | `hardware-backends` | feat(cuda): add CUDA backend initialization and device info test (#478) | — |
| 2025-10-15 | [`99446d3b23fb`](https://github.com/UbiquitousLearning/mllm/commit/99446d3b23fb2057ed475223b7fcca21698814fc) | `tooling` | feat(cli): add mllm-llm-benchmark tool for performance testing (#481) | T26 |
| 2025-10-16 | [`72f292ec635b`](https://github.com/UbiquitousLearning/mllm/commit/72f292ec635bcc71e7f7371d8b1616176228e051) | `quantization` | feat(qwen3): add config and quantization files for 0.6B model (#482) | T6 |
| 2025-10-18 | [`3401c622040b`](https://github.com/UbiquitousLearning/mllm/commit/3401c622040bae1f291e52c9deb326e82ffcc8d1) | `kernels` | feat(cpu): add inplace rmsnorm implementations for fp32 and fp16 (#483) | T9 |
| 2025-10-22 | [`c6c000e26e6a`](https://github.com/UbiquitousLearning/mllm/commit/c6c000e26e6a66c5ceec066b857c8ca9279160ea) | `kernels` | feat(cpu-kernels): add SIMD-based vector operations for flash attention (#484) | T13 |
| 2025-10-24 | [`67951819dc57`](https://github.com/UbiquitousLearning/mllm/commit/67951819dc5747d4e5487b8760a31065b291be92) | `hardware-backends` | Basic QNN Prefill on v2 (#485) | T1 |
| 2025-10-24 | [`886988eb314b`](https://github.com/UbiquitousLearning/mllm/commit/886988eb314bf31723398fa58ed0cd0d258e0c81) | `tooling` | feat: Add benchmark for Qwen3 and update readme about benchmark (#487) | T26 |
| 2025-10-31 | [`04ddf7ae89d2`](https://github.com/UbiquitousLearning/mllm/commit/04ddf7ae89d2eb8254c8196075c533654d130fad) | `tooling` | feat(tracy): integrate Tracy performance profiling support (#498) | T26 |
| 2025-10-31 | [`8e81356e590a`](https://github.com/UbiquitousLearning/mllm/commit/8e81356e590a353254dfcf6e5f35007b2a43bacb) | `memory` | feat(engine): add Tracy profiler support and CPU memory-disk async I/O (#497) | T16 |
| 2025-11-03 | [`5b301ca41777`](https://github.com/UbiquitousLearning/mllm/commit/5b301ca41777a38e2949fdbe1b5ba6e985650e8c) | `kernels` | fix ggml op (#502) | T10 |
| 2025-11-03 | [`a1b2032ec984`](https://github.com/UbiquitousLearning/mllm/commit/a1b2032ec984d86bcc128a24931db021c5821600) | `kernels` | feat(cpu, smollm3-tokenizer): add KAI SGEMM NEON implementation for ARM (#503) | T12 |
| 2025-11-04 | [`88d9d4a612cb`](https://github.com/UbiquitousLearning/mllm/commit/88d9d4a612cb8a88792b494e61f67d7478669254) | `quantization` | feat: add GGUF quantization support (#501) | T10 |
| 2025-11-05 | [`77054cbea3e7`](https://github.com/UbiquitousLearning/mllm/commit/77054cbea3e75cec77bf841f0aba74bfe01ed9dc) | `hardware-backends` | feat(ascend-backend): add initial support for Ascend backend with NPU and CPU modes | T20 |
| 2025-11-10 | [`f4e2db6af690`](https://github.com/UbiquitousLearning/mllm/commit/f4e2db6af6905f808bcf5bb4f85aab9dc9daf3f5) | `attention` | feat(compile-stack, cpu): MLIR, flash attention's swa support. (#512) | T13 |
| 2025-11-11 | [`7a16b55c7e53`](https://github.com/UbiquitousLearning/mllm/commit/7a16b55c7e5310f6036724f5e18960a5f571448c) | `attention` | fix(cpu ops extension): flash attention swa with sink bugs for GPT-OSS model. (#514) | T13 |
| 2025-11-12 | [`0a97dfd7c7c8`](https://github.com/UbiquitousLearning/mllm/commit/0a97dfd7c7c8dd4e7ddc85c14e3eeb587b26f7fa) | `attention` | feat(cpu): implement RadixAttnSwaSink with sliding window attention support (#516) | T14 |
| 2025-11-13 | [`830cebaacae3`](https://github.com/UbiquitousLearning/mllm/commit/830cebaacae35df704c6fb8de8c4bd4854f541fe) | `kv-cache` | feat(examples): add paged attention hybrid example with sliding window support (#517) | T14 |
| 2025-11-13 | [`9501d010456b`](https://github.com/UbiquitousLearning/mllm/commit/9501d010456b36ec54bb90861ed5cfa3467d8afa) | `attention` | feat(mllm-ext-opset): add radix attention relax implementation for flexible tensor dims (#520) | T14 |
| 2025-11-17 | [`a9e8c6fecef8`](https://github.com/UbiquitousLearning/mllm/commit/a9e8c6fecef832f42927ea863c543fc62af74455) | `attention` | feat(radix-attn): implement pattern-based forwarding for Radix Attent… (#524) | T14 |
| 2025-11-19 | [`ca341cc8d45f`](https://github.com/UbiquitousLearning/mllm/commit/ca341cc8d45f2778a585380eeec5aa6fc8525966) | `cpu-overhead` | feat(thread-pool): implement HpcThreadPool for efficient CPU task management and update build configurations (#531) | T15 |
| 2025-11-20 | [`31ab2ff5fd43`](https://github.com/UbiquitousLearning/mllm/commit/31ab2ff5fd43dcccc4ce58e3ea252ee3f9e4967b) | `build` | refactor: update ARM backend compile options and disable SME2 support for OSX by default (#536) | T12 |
| 2025-11-20 | [`58da27e235e9`](https://github.com/UbiquitousLearning/mllm/commit/58da27e235e9b961abbb3cc685330f75430bb56f) | `hardware-backends` | feat: Implement Qwen NPU Decoding Support with Memory Management Fixes (#537) | T1 |
| 2025-11-20 | [`c44ed8017fc3`](https://github.com/UbiquitousLearning/mllm/commit/c44ed8017fc30d3a0bce1d4b1c812bc4564a9185) | `build` | feat(cpu-backend): add support for SME2 and SVE2 in ARM backend configurations (#533) | T6 |
| 2025-11-21 | [`091ee540fe40`](https://github.com/UbiquitousLearning/mllm/commit/091ee540fe40fbd963c1284bb56e182dae8f75c1) | `hardware-backends` | QNN Op Package Migrate to v2 (#539) | T3 |
| 2025-11-23 | [`44018f1be8d7`](https://github.com/UbiquitousLearning/mllm/commit/44018f1be8d76a9430740d988a3424d30ee502a6) | `cpu-overhead` | feat(build): update threading options for Apple GCD support in build  configurations (#540) | T15 |
| 2025-11-26 | [`b3113a8b70ec`](https://github.com/UbiquitousLearning/mllm/commit/b3113a8b70ec391bba116639945e862f7806f54c) | `attention` | feat(cpu): add support for new attention ops and improve parallel scheduling (#553) | T13 |
| 2025-11-29 | [`6cf710e2437a`](https://github.com/UbiquitousLearning/mllm/commit/6cf710e2437aae78963208d8e296bde7cd374ea1) | `hardware-backends` | feat: qwen2 cpu model and connection with npu prefill (#555) | T1 |
| 2025-12-10 | [`919b7ab845e5`](https://github.com/UbiquitousLearning/mllm/commit/919b7ab845e57665082a31a00123364f27b9937c) | `hardware-backends` | OpenCL Backend (Merge pull request #558 from oreomaker/v2) | T21 |
| 2025-12-11 | [`439e3cc4bed3`](https://github.com/UbiquitousLearning/mllm/commit/439e3cc4bed39ec0c6bb3afc5de8257a8324e13a) | `graphs-compilation` | feat(qnn): add Qualcomm QNN AOT support on x86 platforms (#562) | T4 |
| 2025-12-13 | [`0c945f3b6e0e`](https://github.com/UbiquitousLearning/mllm/commit/0c945f3b6e0ea93af313cd4feb210c6bb73b1131) | `kernels` | feat(qwen3, cpu): add support for Qwen3 model on x86 architecture (#561) | T17 |
| 2025-12-23 | [`4b414f656ecb`](https://github.com/UbiquitousLearning/mllm/commit/4b414f656ecb1b393cbfd8cd06ef022e281da5f3) | `hardware-backends` | feat(ascend): initial Ascend backend and add elementwise add op (#564) | T20 |
| 2025-12-23 | [`b13908e61573`](https://github.com/UbiquitousLearning/mllm/commit/b13908e6157304fdae86083109c212cbdee1bb20) | `hardware-backends` | feat(Qnn AOT): AOT and AOT Runtime. Qwen3 AOT Mode. (#567) | T4 |
| 2025-12-29 | [`7c7c10ca9d9a`](https://github.com/UbiquitousLearning/mllm/commit/7c7c10ca9d9a4704ccab44ea1fa55fab3779cdc6) | `quantization` | feat(Qnn AOT): Implement LLMQuantRecipePass and associated patterns for quantization (#572) | T5 |
| 2025-12-30 | [`6fbccd0ce958`](https://github.com/UbiquitousLearning/mllm/commit/6fbccd0ce958cbff95c55c7abab830c64f5d431b) | `graphs-compilation` | feat: add LLM2QnnLoweringPass and update graph splitting logic (#577) | T4 |
| 2026-01-05 | [`35b29114dd9e`](https://github.com/UbiquitousLearning/mllm/commit/35b29114dd9ec7bbad28ebeeb0ebe7b192bb1d1e) | `quantization` | fix: Qualcomm QNN AOT Pass (#579) | T5 |
| 2026-01-07 | [`545677e548d8`](https://github.com/UbiquitousLearning/mllm/commit/545677e548d8f6204ee32c6fc55db70209afdc1f) | `graphs-compilation` | feat(qualcomm): Qnn AOT Lowering Passes (#584) | T4 |
| 2026-01-09 | [`68c7c6cb3733`](https://github.com/UbiquitousLearning/mllm/commit/68c7c6cb3733fd51a109d314ef24d960eaf382fe) | `quantization` | feat: PTQPass will modify the tensor ir constant! (#594) | T5 |
| 2026-01-09 | [`c91c54a424af`](https://github.com/UbiquitousLearning/mllm/commit/c91c54a424af8878126d9e66e67ffaadf4712d6a) | `graphs-compilation` | feat(qualcomm): Qnn AOT Lowering passes (#596) | T4 |
| 2026-01-09 | [`dc57c1685704`](https://github.com/UbiquitousLearning/mllm/commit/dc57c1685704b8e45c8738c8c2bf3a2f85b7aa0b) | `quantization` | feat(qualcomm): PTQPass add constant ptq impl. (#593) | T5 |
| 2026-01-12 | [`44a773661555`](https://github.com/UbiquitousLearning/mllm/commit/44a773661555f7b7b38091005d35d11a05757309) | `hardware-backends` | fix(Qualcomm): Replace linear op with conv2d in Qualcomm backend (#600) | T5 |
| 2026-01-17 | [`def35d4aac4c`](https://github.com/UbiquitousLearning/mllm/commit/def35d4aac4cddcff91d23ea1904fc76313ca740) | `hardware-backends` | feat(qualcomm): Qnn aot runner (#603) | T4 |
| 2026-01-20 | [`42c4c700297a`](https://github.com/UbiquitousLearning/mllm/commit/42c4c700297a68aa7241b68570d69e0560451ab0) | `quantization` | fix(qualcomm): Enhance quantization modules. (#607) | T5 |
| 2026-01-20 | [`bd64a2c37534`](https://github.com/UbiquitousLearning/mllm/commit/bd64a2c3753421e79642875a3132c23d6dcf3eae) | `hardware-backends` | feat(qualcomm): Qnn AOT Runtime (#606) | T4 |
| 2026-01-23 | [`705f161ce546`](https://github.com/UbiquitousLearning/mllm/commit/705f161ce5469d7db0924191d755027ee80dc918) | `quantization` | feat(qwen3): Add configuration files and enhance Qwen3 model with layer indexing and quantization improvements. (#611) | T5 |
| 2026-01-26 | [`d0a5be6f8e96`](https://github.com/UbiquitousLearning/mllm/commit/d0a5be6f8e96234adc3de63c2a83550fd838cb36) | `quantization` | feat(qnn): Update quantization handling in LLM passes and improve logging in QNN runtime. (#613) | T4 |
| 2026-01-29 | [`fe6c4810bc02`](https://github.com/UbiquitousLearning/mllm/commit/fe6c4810bc020ded0da2a1a1c23cfe46ba81ec8d) | `hardware-backends` | feat(qwen3): Introduce Single Head Attention (SHA) optimization for Qualcomm qwen model (#616) | T5 |
| 2026-01-31 | [`b77f0afe7147`](https://github.com/UbiquitousLearning/mllm/commit/b77f0afe7147c578fa0097aa517ea52a4f3f57ab) | `hardware-backends` | feat(Ascend): Add some new Ascend Ops (#621) | T20 |
| 2026-02-01 | [`081f408bcfc0`](https://github.com/UbiquitousLearning/mllm/commit/081f408bcfc06ba6e21f891ccaab6f7c07a62dc0) | `hardware-backends` | mileston(qnn): Qnn AOT (#624) | T4 |
| 2026-02-03 | [`d1615d271844`](https://github.com/UbiquitousLearning/mllm/commit/d1615d2718441ff68f10897dcfbe01d9da9de340) | `hardware-backends` | [Ascend] Implement Concat and Slice operators (#629) | T20 |
| 2026-02-16 | [`c67485a3f1e1`](https://github.com/UbiquitousLearning/mllm/commit/c67485a3f1e19e39654a88011aaa0a007bd6446e) | `kernels` | feat(mllm_kernel): add initial implementation of mllm-kernel with CPU and JIT utilities (#634) | T17 |
| 2026-02-17 | [`4fd29d00fddf`](https://github.com/UbiquitousLearning/mllm/commit/4fd29d00fddf03942633f3ffceed4886df55840e) | `kernels` | feat(x86,cpu) add support for Qwen3 MoE model on x86 (#619) | T17 |
| 2026-02-20 | [`87e5d92cd03c`](https://github.com/UbiquitousLearning/mllm/commit/87e5d92cd03ca37b79643b4ee5fc78d4b64f35bf) | `kernels` | feat: x86 matmul and transpose support (SDPA llama runnable) (#641) | T12 |
| 2026-03-18 | [`63783246bf3a`](https://github.com/UbiquitousLearning/mllm/commit/63783246bf3abdfa60b8111a2e340471b69c37cc) | `hardware-backends` | feat(pymllm): VocabParallelEmbedding & pymllm's cuda infra init (#640) | T18 |
| 2026-04-28 | [`4942dd17719a`](https://github.com/UbiquitousLearning/mllm/commit/4942dd17719a0cfe9f5d082c502a95480897d3f5) | `hardware-backends` | feat(Ascend): Support Qwen3 on Ascend Backend (#671) | T20 |
| 2026-04-30 | [`729ca4c9f28d`](https://github.com/UbiquitousLearning/mllm/commit/729ca4c9f28dae314beee77e15362be159918827) | `quantization` | feat(pymllm): support Qwen3 Jetson BF16, W4A16, and W8A8 serving (#670) | T18 |
| 2026-06-09 | [`4f3ed3144b12`](https://github.com/UbiquitousLearning/mllm/commit/4f3ed3144b12170b74f4757084508ca7d53563d2) | `hardware-backends` | perf(pymllm): speed up Qwen3-VL Jetson decode/prefill and refine benchmarking (#680) | T18 |
| 2026-06-09 | [`b9c307020b2e`](https://github.com/UbiquitousLearning/mllm/commit/b9c307020b2e200ea43cd67747d1581e4eba85fd) | `attention` | feat(qwen3.5): hybrid GDN/full-attention inference with chunkwise-parallel prefill (#682) | T19 |
| 2026-07-29 | [`bd7bcf7a71b3`](https://github.com/UbiquitousLearning/mllm/commit/bd7bcf7a71b312fa427b331e3a64118ff5cae01d) | `attention` | feat(cpu): add Qwen3.5 0.8B mobile CPU support (#690) | T7 |
| 2026-07-31 | [`2c889d9073d8`](https://github.com/UbiquitousLearning/mllm/commit/2c889d9073d8b968f667eac033a15947e920b330) | `quantization` | feat(cpu): add Qwen3.5 4B mobile CPU support (#691) | T6 |
| 2026-08-07 | [`9a0a21ded856`](https://github.com/UbiquitousLearning/mllm/commit/9a0a21ded8567076c37edb17f91f639a031500a3) | `kernels` | perf(cpu): vectorize the GDN depthwise causal convolution on AArch64 (#693) | T8 |
| 2026-08-09 | [`e68ad648c6a2`](https://github.com/UbiquitousLearning/mllm/commit/e68ad648c6a2a00f629a1b57aa22e5469fb39f8d) | `attention` | perf(cpu): raise GDN recurrence lane cap 4 -  8 (#694) | T7 |
| 2026-08-13 | [`50ad5a9b6fbe`](https://github.com/UbiquitousLearning/mllm/commit/50ad5a9b6fbea742e38b5b31776c187e50319c8e) | `attention` | feat(cpu): add MiniCPM5-1B with native KV-head GQA (#700) | T6 |
| 2026-09-01 | [`ea8fa362a902`](https://github.com/UbiquitousLearning/mllm/commit/ea8fa362a902b98b92c6c022f3b8565d4e2be0b6) | `model-architecture` | feat(model): Add LFM2.5-2.6B text generation on ARM CPU (#701) | T6 |
| 2026-09-02 | [`eef7dc2be28f`](https://github.com/UbiquitousLearning/mllm/commit/eef7dc2be28f54d5ee5d8079a8d3d1989878d31d) | `attention` | refactor(qwen3.5): register stateful GDN runtime ops (#704) | T7 |
