# ExLlamaV2: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [turboderp-org/exllamav2](https://github.com/turboderp-org/exllamav2) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`7dc12af3a81f`](https://github.com/turboderp-org/exllamav2/commit/7dc12af3a81f34ac3f27cd7602ed539b638933ca) z 2026-03-04 |
| Historia | 2023-08-30 – 2026-03-04: 1042 commity w historii głównej (first-parent) |
| Przegląd | 910 przejrzanych po opisie, 132 pominięte automatycznie (tylko docs, CI, testy), 208 związanych z wydajnością (w tym 15 z gałęzi `dev` wniesionych merge'ami), 213 przeczytanych w całości |
| Data analizy | 2026-12-05 |

## Najważniejsze wnioski

- Rdzeniem ExLlamaV2 jest format EXL2: wiersze macierzy (kanały wejściowe) posortowane według ważności i pocięte na ciągłe segmenty po 8, 6, 5, 4, 3 i 2 bity, a przydział bitów wybiera optymalizator na podstawie zmierzonego błędu całych modułów ([T1. Format EXL2: segmenty od 2 do 8 bitów w kolejności act-order i skale na siatce kwadratowej](#t1-format-exl2-segmenty-od-2-do-8-bitów-w-kolejności-act-order-i-skale-na-siatce-kwadratowej), [T2. Pomiar błędu modułów i optymalizator budżetu bitów](#t2-pomiar-błędu-modułów-i-optymalizator-budżetu-bitów)). Dzięki segmentom kernel nie rozgałęzia się na każdym elemencie. W końcowej tabeli README Llama2 7B daje 217, 185 i 164 t/s przy 3,0, 4,0 i 5,0 bpw na RTX 3090Ti ([`373bcc187e59`](https://github.com/turboderp-org/exllamav2/commit/373bcc187e59fffb0ae97dd7cf812306a43cea96)).
- Mnożenie macierzy ma dwie ścieżki: do 32 wierszy aktywacji kernel dekwantyzuje wagi w locie ([T3. Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty), [T4. Przetasowanie wag przy ładowaniu i dekwantyzacja przez mantysę FP16](#t4-przetasowanie-wag-przy-ładowaniu-i-dekwantyzacja-przez-mantysę-fp16)), a powyżej odtwarza całą macierz w FP16 i woła cuBLAS, z buforem ograniczonym do 512 mln elementów ([T5. Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji)). llama.cpp ma ten sam podział: od 32 tokenów backend BLAS dekwantyzuje całą macierz Q8_0 do F32, ale bez limitu bufora. To najcenniejsza lekcja dla unpolar.
- W 2024 r. walka szła z narzutem GPU i hosta, nie z samą arytmetyką. Autotune rozmiaru bloku GEMM ([T6. Autotune rozmiaru bloku GEMM na żywym ruchu](#t6-autotune-rozmiaru-bloku-gemm-na-żywym-ruchu)) zbiegł się z aktualizacją README, w której Llama2 7B 3,0 bpw przyspiesza z 195/224 do 211/245 t/s (3090Ti/4090, [`ef5ca7bce889`](https://github.com/turboderp-org/exllamav2/commit/ef5ca7bce88986bf237fd9283a1273ef78bbeb4f)). CUDA graphs z łataniem parametrów węzłów ([T7. CUDA graphs dla QAttn i QMLP z łataniem parametrów węzłów](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów)) dały w README od 0 do 8,6%, ale jako skumulowaną różnicę marzec–sierpień.
- Od maja 2024 silnik obsługuje wielu użytkowników: dynamic generator na paged attention z flash-attn ([T8. Dynamic generator: kolejka jobów i batchowany decode na paged KV cache](#t8-dynamic-generator-kolejka-jobów-i-batchowany-decode-na-paged-kv-cache)), prompt cache przez łańcuchowe hashe stron po 256 tokenów ([T9. Prompt cache i deduplikacja stron przez łańcuchowe hashe prefiksu](#t9-prompt-cache-i-deduplikacja-stron-przez-łańcuchowe-hashe-prefiksu)) i defragmentację ([T10. Bezpośredni zapis K/V do ciągłych stron i defragmentacja cache](#t10-bezpośredni-zapis-kv-do-ciągłych-stron-i-defragmentacja-cache)). Repozytorium nie zawiera ani jednego pomiaru tych mechanizmów.
- KV cache Q4 z grupową rotacją Hadamarda ([T11. KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)) zajmuje 4,5 bitu na element. Przy Llama2 7B 4,0 bpw ma perplexity 11.60 wobec 11.43 dla FP16 i 11.92 dla wcześniejszego cache FP8 ([T12. KV cache FP8 E5M2 przez obcięcie młodszego bajtu FP16](#t12-kv-cache-fp8-e5m2-przez-obcięcie-młodszego-bajtu-fp16)). llama.cpp b12110 ma już taką rotację dla kwantyzowanego KV cache.
- Historia uczy też na porażkach. Kernel-bariera między GPU okazała się „unstable” ([T15. Tensor parallelism z kolektywami przez pinned pamięć hosta](#t15-tensor-parallelism-z-kolektywami-przez-pinned-pamięć-hosta)), row split z all-reduce okazał się „not faster”, `cudaMallocAsync` wycofano po jednym dniu, a akumulację FP32 w GEMM cofnięto i zostawiono tylko tam, gdzie grozi przepełnienie FP16 ([T3. Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty)). Commity mają jednolinijkowe opisy, a jedyne liczby pochodzą z tabel README i `doc/qcache_eval.md`.
- Dla unpolar pasują cztery techniki. **Wysoka:** limit bufora dekwantyzacji ([T5. Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji)), bo `ggml-blas` w b12110 trzyma kopię F32 największej macierzy wag przez cały czas życia kontekstu. **Częściowa:** kwantyzowany KV cache z rotacją ([T11. KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)), cache stanu wspólnego prefiksu ([T9. Prompt cache i deduplikacja stron przez łańcuchowe hashe prefiksu](#t9-prompt-cache-i-deduplikacja-stron-przez-łańcuchowe-hashe-prefiksu)) i leniwa inicjalizacja tokenizera ([T26. Leniwa inicjalizacja i krótszy start](#t26-leniwa-inicjalizacja-i-krótszy-start)). Reszta dotyczy CUDA, batchowania, samplingu albo dekodowania.

## Architektura w skrócie

ExLlamaV2 to biblioteka Pythona na PyTorch z rozszerzeniem C++/CUDA `exllamav2_ext`. Rozszerzenie jest kompilowane pod konkretną wersję Torcha: w locie (JIT) albo z gotowych kół ([T26. Leniwa inicjalizacja i krótszy start](#t26-leniwa-inicjalizacja-i-krótszy-start)). Celem są konsumenckie GPU NVIDIA (flash-attn od Ampere) i AMD przez ROCm ([T28. Port ROCm/HIP jednego drzewa kodu CUDA](#t28-port-rocmhip-jednego-drzewa-kodu-cuda)). CPU robi sampling, tokenizację i planowanie. Projekt jest zarchiwizowany od 2026-03 na rzecz ExLlamaV3.

- **Konwersja** (`convert.py`, `exllamav2/conversion/`): kwantyzator GPTQ z act-order mierzy błąd każdego modułu dla wielu ustawień i wybiera przydział bitów pod docelowe bpw ([T1. Format EXL2: segmenty od 2 do 8 bitów w kolejności act-order i skale na siatce kwadratowej](#t1-format-exl2-segmenty-od-2-do-8-bitów-w-kolejności-act-order-i-skale-na-siatce-kwadratowej), [T2. Pomiar błędu modułów i optymalizator budżetu bitów](#t2-pomiar-błędu-modułów-i-optymalizator-budżetu-bitów)).
- **Ładowanie**: safetensors czyta loader C++ z 8 wątkami ([T25. Wielowątkowy loader safetensors w C++ zamiast O_DIRECT](#t25-wielowątkowy-loader-safetensors-w-c-zamiast-o_direct)). Wagi EXL2 i GPTQ są przy ładowaniu tasowane pod szybką dekwantyzację ([T4. Przetasowanie wag przy ładowaniu i dekwantyzacja przez mantysę FP16](#t4-przetasowanie-wag-przy-ładowaniu-i-dekwantyzacja-przez-mantysę-fp16)), a permutacja `down_proj` trafia do kolumn `gate`/`up` ([T16. Permutacja wejścia down_proj wpisana w kolumny gate i up](#t16-permutacja-wejścia-down_proj-wpisana-w-kolumny-gate-i-up)). Warstwy mogą być rozłożone na kilka GPU automatycznie ([T27. Automatyczny podział warstw między GPU przez próbne ładowanie](#t27-automatyczny-podział-warstw-między-gpu-przez-próbne-ładowanie)) albo w trybie tensor parallel ([T15. Tensor parallelism z kolektywami przez pinned pamięć hosta](#t15-tensor-parallelism-z-kolektywami-przez-pinned-pamięć-hosta)).
- **Forward** (`ExLlamaV2.forward`): prompt jest dzielony na kawałki `max_input_len` ze wspólnym scratch na GPU ([T23. Prefill w kawałkach ze wspólnym scratch i mniejsze bufory pomocnicze](#t23-prefill-w-kawałkach-ze-wspólnym-scratch-i-mniejsze-bufory-pomocnicze)). W każdej warstwie C++ `QAttn` liczy normę, projekcje QKV i RoPE (opcjonalnie jako CUDA graph, [T7. CUDA graphs dla QAttn i QMLP z łataniem parametrów węzłów](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów)). Attention z Pythona idzie przez flash-attn, SDPA albo xformers ([T13. Backendy attention: flash-attn, SDPA z maską lower-right, xformers, okno przesuwne i softcap](#t13-backendy-attention-flash-attn-sdpa-z-maską-lower-right-xformers-okno-przesuwne-i-softcap)). Potem `o_proj` z residual i `QMLP` (albo `QMoEMLP`, [T17. Częściowo sfuzowane MoE MLP z wagami routingu w kernelu GEMM](#t17-częściowo-sfuzowane-moe-mlp-z-wagami-routingu-w-kernelu-gemm)). Każda warstwa liniowa wybiera kernel Q-GEMM ([T3. Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty)) albo rekonstrukcję i cuBLAS ([T5. Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji)).
- **Cache**: `ExLlamaV2Cache` FP16, `_8bit` ([T12. KV cache FP8 E5M2 przez obcięcie młodszego bajtu FP16](#t12-kv-cache-fp8-e5m2-przez-obcięcie-młodszego-bajtu-fp16)), `_Q4`, `_Q6`, `_Q8` ([T11. KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)) i `_TP`.
- **Generatory**: base, streaming (ze speculative decoding, [T14. Speculative decoding z draft model i z n-gramów](#t14-speculative-decoding-z-draft-model-i-z-n-gramów)) i dynamic ([T8. Dynamic generator: kolejka jobów i batchowany decode na paged KV cache](#t8-dynamic-generator-kolejka-jobów-i-batchowany-decode-na-paged-kv-cache)–[T10](#t10-bezpośredni-zapis-kv-do-ciągłych-stron-i-defragmentacja-cache)). Logity wracają na CPU, gdzie sampling liczy C++ z AVX2 ([T18. Softmax AVX2 z wielomianowym exp i wyborem ISA w runtime](#t18-softmax-avx2-z-wielomianowym-exp-i-wyborem-isa-w-runtime)–[T21](#t21-wielowątkowy-sampling-bez-gil-i-krótsza-pętla-generatora)).

Hot path to decode przy batchu od 1 do kilkudziesięciu sekwencji. Jest ograniczony przepustowością pamięci (GEMV na skwantyzowanych wagach), a przy małych modelach narzutem Pythona i uruchamiania kerneli. Dlatego tyle prac dotyczy grafów, streamów i przenoszenia pętli do C++.

ExLlamaV2 nie uruchamia GGUF, nie działa na CPU ani Metalu i nie zna `qwen35`. Oceny dla unpolar porównują więc mechanizm ExLlamaV2 z tym, co robi llama.cpp b12110, na którym działa `BasalRuntime`.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Format EXL2: segmenty od 2 do 8 bitów w kolejności act-order i skale na siatce kwadratowej](#t1-format-exl2-segmenty-od-2-do-8-bitów-w-kolejności-act-order-i-skale-na-siatce-kwadratowej) | brak | unpolar dopuszcza tylko Q8_0 (MODEL-04); EXL2 to format CUDA poniżej 8 bitów |
| [T2. Pomiar błędu modułów i optymalizator budżetu bitów](#t2-pomiar-błędu-modułów-i-optymalizator-budżetu-bitów) | brak | optymalizator rozdziela bity poniżej 8 na warstwę; unpolar nie kwantyzuje niżej niż Q8_0 |
| [T3. Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty) | brak | kernel CUDA dla GEMV przy decode; na iOS prefill od 32 tokenów i tak idzie przez Accelerate |
| [T4. Przetasowanie wag przy ładowaniu i dekwantyzacja przez mantysę FP16](#t4-przetasowanie-wag-przy-ładowaniu-i-dekwantyzacja-przez-mantysę-fp16) | brak | sztuczka z mantysą FP16 służy dekwantyzacji na GPU; Q8_0 na ARM mnoży int8 przez `sdot` albo konwertuje w `to_float` |
| [T5. Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji) | wysoka | `ggml-blas` b12110 dekwantyzuje każdą macierz Q8_0 do F32 w buforze o rozmiarze największej macierzy wag, trzymanym przez cały kontekst; dekwantyzacja panelami ograniczyłaby szczyt pamięci bez zmiany wag i reguł |
| [T6. Autotune rozmiaru bloku GEMM na żywym ruchu](#t6-autotune-rozmiaru-bloku-gemm-na-żywym-ruchu) | brak | autotune wybiera blok kernela CUDA; w ggml-cpu nie ma takiego wyboru, a `n_ubatch` unpolar mierzy offline (M27i) |
| [T7. CUDA graphs dla QAttn i QMLP z łataniem parametrów węzłów](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów) | brak | CUDA graphs usuwają koszt uruchamiania kerneli GPU przy decode; unpolar nie dekoduje, a na iOS liczy na CPU |
| [T8. Dynamic generator: kolejka jobów i batchowany decode na paged KV cache](#t8-dynamic-generator-kolejka-jobów-i-batchowany-decode-na-paged-kv-cache) | brak | unpolar liczy jeden element naraz, jedną sekwencję na `llama_decode` |
| [T9. Prompt cache i deduplikacja stron przez łańcuchowe hashe prefiksu](#t9-prompt-cache-i-deduplikacja-stron-przez-łańcuchowe-hashe-prefiksu) | częściowa | wszystkie elementy zaczynają się tymi samymi 37 tokenami; stan po prefiksie dla trzeciej sekwencji (ok. 20 MB stanu rekurencyjnego) mieści się na Macu (330,6 z 730 MB), na iOS nie (margines 11,1 MB) |
| [T10. Bezpośredni zapis K/V do ciągłych stron i defragmentacja cache](#t10-bezpośredni-zapis-kv-do-ciągłych-stron-i-defragmentacja-cache) | brak | llama.cpp zapisuje K/V wprost do komórek cache, a unpolar nie trzyma puli stron między elementami |
| [T11. KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda) | częściowa | KV cache to tylko 12,6 MB (6 warstw attention); q8_0 z rotacją oszczędza ok. 6 MB przy `n_ctx` 1024, a przy 2048 więcej niż brakujące 8,94 MB, ale dryf odczytów trzeba zmieścić w 0,01 |
| [T12. KV cache FP8 E5M2 przez obcięcie młodszego bajtu FP16](#t12-kv-cache-fp8-e5m2-przez-obcięcie-młodszego-bajtu-fp16) | brak | FP8 bez skal przegrywa z Q4 w tabeli samego ExLlamaV2; llama.cpp ma q8_0 i q4_0 ze skalami |
| [T13. Backendy attention: flash-attn, SDPA z maską lower-right, xformers, okno przesuwne i softcap](#t13-backendy-attention-flash-attn-sdpa-z-maską-lower-right-xformers-okno-przesuwne-i-softcap) | brak | flash-attn i xformers to CUDA, SDPA to PyTorch; llama.cpp ma własny flash attention na CPU i Metal |
| [T14. Speculative decoding z draft model i z n-gramów](#t14-speculative-decoding-z-draft-model-i-z-n-gramów) | brak | unpolar nic nie generuje |
| [T15. Tensor parallelism z kolektywami przez pinned pamięć hosta](#t15-tensor-parallelism-z-kolektywami-przez-pinned-pamięć-hosta) | brak | jedno urządzenie, brak wielu GPU |
| [T16. Permutacja wejścia down_proj wpisana w kolumny gate i up](#t16-permutacja-wejścia-down_proj-wpisana-w-kolumny-gate-i-up) | brak | GGUF Q8_0 nie ma permutacji act-order, aktywacje i tak są czytane po kolei |
| [T17. Częściowo sfuzowane MoE MLP z wagami routingu w kernelu GEMM](#t17-częściowo-sfuzowane-moe-mlp-z-wagami-routingu-w-kernelu-gemm) | brak | `qwen35` 0.8B nie jest modelem MoE |
| [T18. Softmax AVX2 z wielomianowym exp i wyborem ISA w runtime](#t18-softmax-avx2-z-wielomianowym-exp-i-wyborem-isa-w-runtime) | brak | unpolar liczy softmax tylko po logitach kodów opcji; ggml ma własne `exp` na NEON |
| [T19. Sampler bez pełnego sortowania: kopiec, odcięcie małych prawdopodobieństw i szybkie ścieżki](#t19-sampler-bez-pełnego-sortowania-kopiec-odcięcie-małych-prawdopodobieństw-i-szybkie-ścieżki) | brak | unpolar nie sampluje |
| [T20. Ograniczone dekodowanie: filtry liczone w tle podczas forward i tańsze maski](#t20-ograniczone-dekodowanie-filtry-liczone-w-tle-podczas-forward-i-tańsze-maski) | brak | brak gramatyk i filtrów; wynik to rozkład po kodach opcji |
| [T21. Wielowątkowy sampling bez GIL i krótsza pętla generatora](#t21-wielowątkowy-sampling-bez-gil-i-krótsza-pętla-generatora) | brak | jeden element naraz, bez Pythona i GIL |
| [T22. Mniejszy narzut hosta w forward: stream o wysokim priorytecie, jeden wątek PyTorch i kopie non-blocking](#t22-mniejszy-narzut-hosta-w-forward-stream-o-wysokim-priorytecie-jeden-wątek-pytorch-i-kopie-non-blocking) | brak | narzut Pythona i PyTorch; `BasalRuntime` to Swift i C z 4 stałymi wątkami |
| [T23. Prefill w kawałkach ze wspólnym scratch i mniejsze bufory pomocnicze](#t23-prefill-w-kawałkach-ze-wspólnym-scratch-i-mniejsze-bufory-pomocnicze) | brak | llama.cpp już dzieli prompt na `n_ubatch`, planuje jeden compute buffer i liczy logity tylko dla oznaczonych tokenów |
| [T24. Małe kernele: RoPE dla Q i K w jednym uruchomieniu, normy half2, GeLU z przybliżonym tanh, bias w GEMM i GEMM dla LoRA](#t24-małe-kernele-rope-dla-q-i-k-w-jednym-uruchomieniu-normy-half2-gelu-z-przybliżonym-tanh-bias-w-gemm-i-gemm-dla-lora) | brak | zyski z mniejszej liczby uruchomień kerneli GPU; na CPU takiego kosztu nie ma |
| [T25. Wielowątkowy loader safetensors w C++ zamiast O_DIRECT](#t25-wielowątkowy-loader-safetensors-w-c-zamiast-o_direct) | brak | unpolar mapuje GGUF (`load_mode = MMAP`) i niczego nie kopiuje na urządzenie |
| [T26. Leniwa inicjalizacja i krótszy start](#t26-leniwa-inicjalizacja-i-krótszy-start) | częściowa | llama.cpp przy każdym ładowaniu buduje `cache_token_to_piece` dla 40 000 tokenów `pico-t`, czyli ok. 1 MB, którego unpolar nie potrzebuje, bo nie detokenizuje |
| [T27. Automatyczny podział warstw między GPU przez próbne ładowanie](#t27-automatyczny-podział-warstw-między-gpu-przez-próbne-ładowanie) | brak | jedno urządzenie |
| [T28. Port ROCm/HIP jednego drzewa kodu CUDA](#t28-port-rocmhip-jednego-drzewa-kodu-cuda) | brak | port na GPU AMD |

## Oś czasu optymalizacji

- **2023-09 (start).** Pierwszy commit wnosi format EXL2, kwantyzator i kernele ([`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58)). Przez pierwszy tydzień kernele dostają przetasowanie wag i dekwantyzację przez mantysę FP16 ([`92ce76dec181`](https://github.com/turboderp-org/exllamav2/commit/92ce76dec181eed83e597d0b3c5516e5bcf4ecff)) oraz szerokie odczyty int4 ([`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b)), a obok przychodzi obsługa GPTQ ([`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21)). W tym samym miesiącu: flash-attn ([`dbb0c7809ca9`](https://github.com/turboderp-org/exllamav2/commit/dbb0c7809ca9a837aad5f782578a08963fc618d6)), speculative decoding ([`10899838ea81`](https://github.com/turboderp-org/exllamav2/commit/10899838ea81d3487a5f1ed5958b7d50ac4f2f34)), forward w kawałkach ([`0af5c8a4132d`](https://github.com/turboderp-org/exllamav2/commit/0af5c8a4132db8070a21df11c7fff349b4e739bd)), ROCm ([#5](https://github.com/turboderp-org/exllamav2/pull/5)), gotowe koła ([#61](https://github.com/turboderp-org/exllamav2/pull/61)) i sampler z kopcem ([`92a9828450ee`](https://github.com/turboderp-org/exllamav2/commit/92a9828450ee9351078d00f33c741b6b47967afc)).
- **2023-10 – 2023-12.** Pojawia się 8-bitowy KV cache, najpierw E4M3 ([#112](https://github.com/turboderp-org/exllamav2/pull/112)), potem E5M2 ([`e9c0cd8145ac`](https://github.com/turboderp-org/exllamav2/commit/e9c0cd8145aca04dc2928ac3f3c3875d8bc33e82)). Do tego GEMM dla LoRA, automatyczny podział na GPU ([`eb2cae6c52ac`](https://github.com/turboderp-org/exllamav2/commit/eb2cae6c52acc5d5637a49a970c80d038eb72073)), leniwe ładowanie modułów CUDA i nowy optymalizator bitów z częściowo sfuzowanym MoE dla Mixtrala ([#228](https://github.com/turboderp-org/exllamav2/pull/228)). W grudniu kernel zyskuje wydajność dla batchy ([`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493)).
- **2024-01 – 2024-04.** Próbowany jest loader `fasttensors` z O_DIRECT. `cudaMallocAsync` zostaje włączony i po dniu wycofany. Wchodzi Q4 cache ([`bafe53972840`](https://github.com/turboderp-org/exllamav2/commit/bafe53972840cb0d0673bbd85a3afdeab360a9ab)), a w kwietniu dostaje rotację Hadamarda ([`324404ebe4e3`](https://github.com/turboderp-org/exllamav2/commit/324404ebe4e3c4dd0447ffc1290c312de1df02be)). W marcu: drobne fuzje kerneli, autotune GEMM ([`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0)), softmax AVX2 ([`789d916df6a5`](https://github.com/turboderp-org/exllamav2/commit/789d916df6a5657f27a07a2a53e31c31714d0463)) i n-gram decoding. Dalej limit bufora dekwantyzacji ([`bfae7de3b4e8`](https://github.com/turboderp-org/exllamav2/commit/bfae7de3b4e8d66e604b1a7d1a81ac2729d27b5c)) i symulowane wyżarzanie w optymalizatorze ([`740a19a27c79`](https://github.com/turboderp-org/exllamav2/commit/740a19a27c79793e291541953a53e64720db1918)).
- **2024-05 – 2024-06.** Powstaje paged attention i dynamic generator ([`affc3508c1d1`](https://github.com/turboderp-org/exllamav2/commit/affc3508c1d18e4294a5062f794f44112a8b07c5), [`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0)) z prompt cache, deduplikacją i defragmentacją. Q4 cache trafia do trybu paged, dochodzą Q8 i Q6. Do tego SDPA z maską lower-right, xformers ([#452](https://github.com/turboderp-org/exllamav2/pull/452)), wielowątkowy sampling i dekwantyzacja cache pod L2.
- **2024-07 – 2024-09.** Wchodzą streamy o wysokim priorytecie i CUDA graphs ([`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9)), a autotune zostaje dopracowany. SWA i softcap działają teraz przez flash-attn. Sierpień to tensor parallelism ([`3f80e1249622`](https://github.com/turboderp-org/exllamav2/commit/3f80e1249622465fa5e80ab6042da1558ddc009d) i ok. 40 commitów) i permutacja MLP ([`b120d89b6ac7`](https://github.com/turboderp-org/exllamav2/commit/b120d89b6ac760fb5d7468931bafce3e6ee5aed1)). Wrzesień przynosi asynchroniczne filtry i nowy loader C++ ([`b25210778caa`](https://github.com/turboderp-org/exllamav2/commit/b25210778caa242d697f4b78d0f858001881d84f)).
- **2024-10 – 2026-03.** Głównie nowe architektury i poprawki. Jedyna optymalizacja to przyspieszona defragmentacja cache ([`a811641c3ba2`](https://github.com/turboderp-org/exllamav2/commit/a811641c3ba247f605f095d2776aed8fe25cd1a0), maj 2025). README z 2026-03-04 ([`7dc12af3a81f`](https://github.com/turboderp-org/exllamav2/commit/7dc12af3a81f34ac3f27cd7602ed539b638933ca)) ogłasza archiwizację na rzecz ExLlamaV3.

## Techniki

### T1. Format EXL2: segmenty od 2 do 8 bitów w kolejności act-order i skale na siatce kwadratowej

![T1: Format EXL2: segmenty od 2 do 8 bitów w kolejności act-order i skale na siatce kwadratowej](turboderp-org--exllamav2/t1.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58) wprowadzenie (format, packer, kernele), [`714a19ca8f06`](https://github.com/turboderp-org/exllamav2/commit/714a19ca8f06524c5823c63b678707819c15e8a9) rozmiar grupy zależny od liczby bitów i tablica `q_group_map`, [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd) grupy 2-bitowe co 16 wierszy |
| PR | [#228](https://github.com/turboderp-org/exllamav2/pull/228) (merge gałęzi `experimental`, przez który wszedł [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd)) |
| unpolar | **brak**: unpolar dopuszcza tylko Q8_0 (MODEL-04), a EXL2 to format CUDA z wagami poniżej 8 bitów |

**Problem.** GPTQ daje jedną szerokość bitową całej macierzy, więc budżet bitów rozkłada się równo między ważne i nieważne kanały wejściowe. ExLlama V1 umiała już czytać modele GPTQ z act-order (wiersze w kolejności ważności) bez straty szybkości. EXL2 wykorzystuje ten sam remapping do mieszania szerokości bitowych w jednej macierzy.

**Mechanizm.** Wagę `W[K, N]` (K kanałów wejściowych, N wyjściowych) koduje się tak:

1. Wiersze są permutowane przez `argsort(diag(H))` malejąco, gdzie `H = Σ x xᵀ` po danych kalibracyjnych (`AdaptiveGPTQ.prepare`). Kanały o największej energii trafiają na początek.
2. Po permutacji wiersze dzielą się na ciągłe segmenty o malejącej liczbie bitów: 8, 6, 5, 4, 3, 2. Ustawienie macierzy to `QParams(group_size, bits[], bits_prop[], scale_bits=4)`, np. `QParams(32, [4, 3, 2], [0.1, 0.4, 0.5], 4)`: 10% wierszy w 4 bitach, 40% w 3, 50% w 2, grupy po 32 wiersze. Od [`714a19ca8f06`](https://github.com/turboderp-org/exllamav2/commit/714a19ca8f06524c5823c63b678707819c15e8a9) rozmiar grupy może zależeć od szerokości (`{bits: group_size}`), a kernel czyta granice grup z `q_group_map` zamiast liczyć `k / groupsize`.
3. Na dysku są: `q_weight` (int32, grupy upakowane wzdłuż K, kolumny sąsiadują w pamięci), `q_groups` (szerokość i początek każdej grupy), `q_scale` (4-bitowy kod skali na grupę i kolumnę, 8 kodów w int32), `q_scale_max` (FP16, maksimum skali w grupie) i `q_invperm`.
4. Dekwantyzacja: `w = (q − 2^(b−1)) · s² · q_scale_max / 256`, gdzie `s ∈ [1, 16]`. Siatka skal jest kwadratowa, więc małe skale mają drobniejsze kroki. Zero point nie jest zapisywany (kwantyzacja symetryczna).
5. Kernel przechodzi segmenty w stałej kolejności, jedną pętlą na szerokość, a aktywacje zbiera przez `q_perm` (szczegóły w [T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty)). Nie ma więc rozgałęzień na element.

README z pierwszej wersji ([`ddaf503e984e`](https://github.com/turboderp-org/exllamav2/commit/ddaf503e984ef90397f5e4c950e14a7e15837624)): „supporting 2, 3, 4, 5, 6 and 8-bit quantization. Most notably, by mixing them you can target any *average* bitrate from 2 up to 8 bits.” Warstwa `lm_head` ma osobną tabelę opcji (`-hb`, domyślnie 6, co według `doc/convert.md` daje „about 6.3 bits”).

**Efekt.** Pierwsza tabela README ([`ddaf503e984e`](https://github.com/turboderp-org/exllamav2/commit/ddaf503e984ef90397f5e4c950e14a7e15837624), decode jednego strumienia, t/s na RTX 3090 / RTX 4090): Llama2 7B EXL2 3,0 bpw 195 / 224, 4,0 bpw 164 / 197, 5,0 bpw 144 / 160; Llama2 70B 2,5 bpw 30 / 35. Tabela końcowa ([`373bcc187e59`](https://github.com/turboderp-org/exllamav2/commit/373bcc187e59fffb0ae97dd7cf812306a43cea96), 3090Ti / 4090): 217 / 257, 185 / 211, 164 / 179 i 33 / 38. Interpretacja: decode jest ograniczony przepustowością pamięci, więc t/s maleje prawie proporcjonalnie do bpw, a mieszanie szerokości pozwala trafić w dowolny punkt tej krzywej, np. 70B w 24 GB VRAM przy 2,5 bpw.

**Koszty i ograniczenia.** Narzut skal to `4/group_size` bpw (0,125 przy grupach po 32), plus 48 bitów na grupę i 32 bity na wiersz (`q_invperm`). Bity przydziela się kanałom wejściowym, więc format nie chroni pojedynczych kolumn wyjściowych z outlierami (interpretacja). Aktywacje trzeba zbierać przez permutację (pośredni odczyt na blok wątków), co później częściowo usunięto ([T16](#t16-permutacja-wejścia-down_proj-wpisana-w-kolumny-gate-i-up)). Konwersja wymaga przebiegu pomiarowego ([T2](#t2-pomiar-błędu-modułów-i-optymalizator-budżetu-bitów)).

**Jak przenieść do innych silników.** Wymaga kernela, który zna segmenty: dla każdej szerokości osobna pętla rozpakowania nad ciągłym zakresem K, wspólna akumulacja. Permutację act-order trzeba zastosować do aktywacji albo wpisać w poprzednią warstwę. Silniki z typami per tensor (np. typy K-quant w llama.cpp) mieszają precyzję między macierzami, nie wewnątrz macierzy, więc przeniesienie oznacza nowy typ i nowe kernele na każdą platformę.

**Przydatność dla unpolar.** Brak. unpolar dopuszcza tylko Q8_0, bez pochodnych o niższej precyzji (MODEL-04), a EXL2 ma kernele wyłącznie na CUDA i ROCm. Nawet zmiana reguły wymagałaby nowego typu ggml i kernela ARM, a zysk dotyczyłby głównie decode, którego unpolar nie robi.

### T2. Pomiar błędu modułów i optymalizator budżetu bitów

![T2: Pomiar błędu modułów i optymalizator budżetu bitów](turboderp-org--exllamav2/t2.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58) pomiar każdej warstwy liniowej i wyszukiwanie binarne po maksymalnym błędzie, [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd) eksperymentalny knapsack po tabeli KL-divergence (usunięty), [`0d63d6479cc9`](https://github.com/turboderp-org/exllamav2/commit/0d63d6479cc9822bb2556dbf5d45b6dc71727811) pomiar całych modułów attention i MLP, solver zachłanny z lokalnym przeszukiwaniem, wspólny Hessian dla k/v i up, [`a89d85a8034e`](https://github.com/turboderp-org/exllamav2/commit/a89d85a8034e700d23dbc95b76db295389849709) szybsza konwersja, [`740a19a27c79`](https://github.com/turboderp-org/exllamav2/commit/740a19a27c79793e291541953a53e64720db1918) symulowane wyżarzanie w C++, [`d302fa3d374c`](https://github.com/turboderp-org/exllamav2/commit/d302fa3d374c11712e4d81fa9997fcafab4e2f62) wydanie niewykorzystanego budżetu |
| PR | [#228](https://github.com/turboderp-org/exllamav2/pull/228), [#416](https://github.com/turboderp-org/exllamav2/pull/416) |
| unpolar | **brak**: optymalizator rozdziela szerokości poniżej 8 bitów; unpolar nie kwantyzuje niżej niż Q8_0 |

**Problem.** Mając sześć szerokości i trzy rozmiary grup, każda macierz ma kilkanaście możliwych ustawień. Trzeba wybrać ustawienie każdej warstwy tak, żeby średnie bpw modelu było równe docelowemu, a utrata jakości jak najmniejsza.

**Mechanizm.** Kwantyzator to GPTQ (OBQ z leniwą aktualizacją blokami równymi grupie): po każdej grupie błąd jest rozprowadzany na pozostałe wiersze przez `H⁻¹` (`quantize_range`, `fused_quantize_adjust_cuda`, `vv_mul_sub_cuda`). Dla każdej grupy przeszukiwana jest siatka mnożnika skal (w HEAD `p ∈ [0,70; 1,2]`, 96 kroków), minimalizując `Σ |W − Q(W)|^3,5`. Wybór ustawień ewoluował:

1. [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58): każda warstwa liniowa jest kwantyzowana w 15 wariantach; błąd to względna norma Frobeniusa wyjścia warstwy na danych kalibracyjnych. Wyszukiwanie binarne progu T: każda warstwa bierze najtańszy wariant z błędem ≤ T, aż średnie bpw trafi w cel z dokładnością 1e-3 (README: „minimizes the maximum quantization error while meeting a target average bitrate”).
2. [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd) dodał tryb `-kld`: knapsack po zaszytej tabeli szacunków KL-divergence dla 6 pozycji warstw, bez przebiegu kalibracyjnego. [`0d63d6479cc9`](https://github.com/turboderp-org/exllamav2/commit/0d63d6479cc9822bb2556dbf5d45b6dc71727811) usunął go po 5 dniach.
3. [`0d63d6479cc9`](https://github.com/turboderp-org/exllamav2/commit/0d63d6479cc9822bb2556dbf5d45b6dc71727811): jednostką pomiaru jest cały moduł (q, k, v, o razem; gate, up, down razem), w HEAD 19 kombinacji dla attention i 17 dla MLP. Wynik to `accuracy = 1 − średni błąd wyjścia modułu`. Ten sam commit używa Hessianu `q_proj` dla `k_proj` i `v_proj` oraz `gate_proj` dla `up_proj` (to samo wejście). Solver maksymalizuje `Σ log(accuracy)` przy budżecie `numel × target_bpw`.
4. [`740a19a27c79`](https://github.com/turboderp-org/exllamav2/commit/740a19a27c79793e291541953a53e64720db1918): symulowane wyżarzanie w C++ (`ext_c.sim_anneal`): losowe zamiany wariantu w slocie, temperatura od 2 do 1e-4, chłodzenie 0,995, 1000 propozycji na krok, 3 etapy po 80 przebiegów z przeszukaniem wykładnika normy błędu (1,5–3,5). Ziarno z `std::random_device`, więc wynik nie jest powtarzalny.
5. [`d302fa3d374c`](https://github.com/turboderp-org/exllamav2/commit/d302fa3d374c11712e4d81fa9997fcafab4e2f62): po wyżarzaniu podnosi sloty do następnego wariantu, dopóki mieści się w budżecie.

[`a89d85a8034e`](https://github.com/turboderp-org/exllamav2/commit/a89d85a8034e700d23dbc95b76db295389849709) przyspieszył samą konwersję: przebieg diagnostyczny po kwantyzacji tylko z `-d`, stany ukryte zapisywane co 10 warstw zamiast po każdej.

**Efekt.** Commity i PR nie podają pomiarów jakości ani czasu. `doc/convert.md` ([`02e2cb4d4a8c`](https://github.com/turboderp-org/exllamav2/commit/02e2cb4d4a8cfb35abdecd7585a56e776ff10dc0)) zmienia opis z „quantizes the model about 20 times over” na „quantizes the entire model about 12 times over (albeit with a less comprehensive sample of the calibration dataset)” i podaje wymagania: „about 64 GB or RAM and 24 GB of VRAM to convert a 70B model”.

**Koszty i ograniczenia.** Pomiar modułów uwzględnia interakcję macierzy w module kosztem wielu przebiegów forward na warstwę; budżet przydziela się modułom, nie pojedynczym macierzom. Rozwiązanie wyżarzania jest losowe. Szybki tryb z tabelą KL-divergence nie przetrwał, więc pomiar jest obowiązkowy.

**Jak przenieść do innych silników.** Dla każdego formatu z wariantami precyzji per warstwa: zmierzyć błąd wyjścia całego bloku dla każdego wariantu, potem rozwiązać plecak (zachłannie albo wyżarzaniem) przy budżecie bitów. llama.cpp ma podobny mechanizm w narzędziach kwantyzacji (wybór typu per tensor), ale bez pomiaru całych bloków.

**Przydatność dla unpolar.** Brak. unpolar używa Q8_0 bez wariantów, a dozwolone pochodne to tylko przycięcie słownika i destylowany student (MODEL-04). Pomiar błędu bloku przydałby się dopiero przy zmianie tej reguły.

### T3. Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty

![T3: Kernel Q-GEMM dla małych M: kolumny na wątek, split-K i szerokie odczyty](turboderp-org--exllamav2/t3.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58) szkielet kernela, [`92ce76dec181`](https://github.com/turboderp-org/exllamav2/commit/92ce76dec181eed83e597d0b3c5516e5bcf4ecff) instancje m = 1..4 i zerowanie wyjścia w kernelu, [`f259fafda969`](https://github.com/turboderp-org/exllamav2/commit/f259fafda969c41b71454f0e7ecb21d4e15ebd63), [`c2f62e1f1fdf`](https://github.com/turboderp-org/exllamav2/commit/c2f62e1f1fdfdd5e398cd7bc780ffe7de252b81f), [`1075b7514f84`](https://github.com/turboderp-org/exllamav2/commit/1075b7514f842bee9a14c9cc32fe1e034878bb49) odczyty int2, potem int4 w kernelu GPTQ, [`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b) odczyty int4 w kernelu EXL2, [`54e3cf9a0929`](https://github.com/turboderp-org/exllamav2/commit/54e3cf9a0929800ad55b43b1bcff7b2a5a05d413) akumulacja FP32, [`3588ab832882`](https://github.com/turboderp-org/exllamav2/commit/3588ab8328826cbad6d162dd506a792cb403eb52) powrót do FP16 i osobne bloki EXL2 (64) i GPTQ (128), [`91e35b8ce517`](https://github.com/turboderp-org/exllamav2/commit/91e35b8ce517f466c0ed0497eddea3e6e6d1cbec) FP32 tylko w iloczynach 8-elementowych, [`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493) specjalizacja po zestawie szerokości i jedno uruchomienie na całe M, [`30fe6e7a7cfc`](https://github.com/turboderp-org/exllamav2/commit/30fe6e7a7cfc33d554de31c55e3b1f046e13740f) przywrócone instancje m = 1..4 |
| PR | [#228](https://github.com/turboderp-org/exllamav2/pull/228) (merge z [`91e35b8ce517`](https://github.com/turboderp-org/exllamav2/commit/91e35b8ce517f466c0ed0497eddea3e6e6d1cbec)) |
| unpolar | **brak**: kernel CUDA dla GEMV przy decode; prefill unpolar od 32 tokenów idzie na iOS przez Accelerate |

**Problem.** Przy decode jednego tokenu mnożenie to GEMV: każda waga jest czytana raz, a obliczeń jest mało. O czasie decyduje to, jak szybko kernel przeczyta skwantyzowane wagi i rozpakuje je bez kosztownych konwersji. Przy M = 1 trzeba też zapełnić GPU wystarczającą liczbą bloków.

**Mechanizm.**

1. Szkielet ([`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58)): wątek odpowiada za kolumnę wyjścia; siatka `(N / blok, M / m_count, K / blok)`, czyli split-K: każdy blok w osi z liczy kawałek K i dodaje wynik do C przez `atomicAdd`. Blok ładuje swój wycinek aktywacji do `__shared__ half block_a[m][blok]` przez permutację (`a[q_perm[k]]`), więc wagi czyta po kolei, bez przestawiania.
2. Szerokie odczyty (7 września 2023): wątek liczy 4 kolumny i czyta 16 bajtów naraz (`int4`); warp pokrywa 128 kolumn, czyli 512 ciągłych bajtów na wiersz słów. W EXL2 segment b-bitowy czyta b słów `int4` na 32 wiersze ([`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b)).
3. Rozmiar bloku wzdłuż K i N: 512 → 128 → 256 → 128, a od [`3588ab832882`](https://github.com/turboderp-org/exllamav2/commit/3588ab8328826cbad6d162dd506a792cb403eb52) EXL2 ma 64, GPTQ 128 (później 32 albo 64 wybierane przez autotune, [T6](#t6-autotune-rozmiaru-bloku-gemm-na-żywym-ruchu)).
4. Specjalizacja ([`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493)): maska `kernel_p` z bitem dla każdej szerokości obecnej w macierzy; kernel jest szablonem z `if constexpr (kernel_p & maska)`, więc pętle i rejestry nieużywanych szerokości znikają z kodu. W HEAD 21 masek × 4 wartości m × 2 rozmiary bloku.
5. Precyzja akumulacji: [`54e3cf9a0929`](https://github.com/turboderp-org/exllamav2/commit/54e3cf9a0929800ad55b43b1bcff7b2a5a05d413) liczył iloczyny w FP32; [`3588ab832882`](https://github.com/turboderp-org/exllamav2/commit/3588ab8328826cbad6d162dd506a792cb403eb52) („Optimize matmul somewhat”) wrócił do FP16; [`91e35b8ce517`](https://github.com/turboderp-org/exllamav2/commit/91e35b8ce517f466c0ed0497eddea3e6e6d1cbec) zostawił FP32 tylko w 8-elementowych iloczynach ścieżek 8- i 4-bitowej, z komentarzem „Use FP32 accumulator to avoid potential overflow since unscaled weights are in the range -128..127”.

**Efekt.** Commity i PR nie podają pomiarów. Pierwsza tabela README ([`ddaf503e984e`](https://github.com/turboderp-org/exllamav2/commit/ddaf503e984ef90397f5e4c950e14a7e15837624)) porównuje V1 i V2 na modelach GPTQ (t/s, RTX 3090 / RTX 4090): Llama 7B 143 / 173 wobec 175 / 195; Llama 13B 84 / 102 wobec 105 / 110; OpenLlama 3B 194 / 226 wobec 295 / 321. Interpretacja: ta różnica łączy cały wrześniowy kernel ([T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty), [T4](#t4-przetasowanie-wag-przy-ładowaniu-i-dekwantyzacja-przez-mantysę-fp16)), nie pojedynczy commit.

**Koszty i ograniczenia.** `atomicAdd` w FP16 sprawia, że kolejność sumowania zależy od harmonogramu, więc wynik nie jest deterministyczny co do bitu. Wiele instancji szablonu wydłuża kompilację (kod podzielono na `comp_units/`). Szerokie odczyty wymagają N podzielnego przez 4. Flaga `-maxrregcount=128` z [`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b) została później usunięta.

**Jak przenieść do innych silników.** Wzorzec dla GEMV na skwantyzowanych wagach na GPU: wątek na kilka kolumn, 16-bajtowe odczyty, split-K z atomikami przy małym M, aktywacje w shared memory, szablony per kombinacja formatu. FP32 tylko tam, gdzie zakres wartości grozi przepełnieniem FP16.

**Przydatność dla unpolar.** Brak. To kernel CUDA zoptymalizowany pod decode (M ≤ 32). unpolar liczy prefill na CPU, a ubatche 64 i 128 tokenów spełniają warunek `ne1 ≥ 32` w `ggml_backend_blas_device_supports_op`, więc idą przez Accelerate, nie przez kernel Q8_0.

### T4. Przetasowanie wag przy ładowaniu i dekwantyzacja przez mantysę FP16

![T4: Przetasowanie wag przy ładowaniu i dekwantyzacja przez mantysę FP16](turboderp-org--exllamav2/t4.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`92ce76dec181`](https://github.com/turboderp-org/exllamav2/commit/92ce76dec181eed83e597d0b3c5516e5bcf4ecff) wprowadzenie (2-, 3- i 4-bit, `shuffle_kernel` przy ładowaniu), [`2a2cc16119bc`](https://github.com/turboderp-org/exllamav2/commit/2a2cc16119bc52045f1441a9b620742575dcc8fc) 5-bit, [`4570f6ee174f`](https://github.com/turboderp-org/exllamav2/commit/4570f6ee174fec9db6fe83daa86afa2373398065) usunięcie starej ścieżki dekwantyzacji, [`f9dc978e01ad`](https://github.com/turboderp-org/exllamav2/commit/f9dc978e01ad72ab897e8b991dab5c4cb8a3092c) naprawa ścieżki zapasowej, [`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21) GPTQ z zero pointem w stałej, [`d6fb70ab4124`](https://github.com/turboderp-org/exllamav2/commit/d6fb70ab4124edc076fe55c930ea6a727837f0ad) 6-bit |
| PR | Brak. |
| unpolar | **brak**: sztuczka służy konwersji int → FP16 na GPU; ggml na ARM mnoży Q8_0 przez iloczyny int8 albo dekwantyzuje do F32 |

**Problem.** Konwersja liczby całkowitej na FP16 instrukcją `__int2half_rn` dla każdej wagi kosztuje w pętli dekwantyzacji więcej niż samo mnożenie.

**Mechanizm.**

1. `0x6400` to FP16 o wartości 1024,0 z zerową 10-bitową mantysą. OR liczby całkowitej `q < 1024` w mantysę daje dokładnie `1024 + q`.
2. Przy ładowaniu (`QMatrix`, `shuffle_kernel`) bity wag przestawia się tak, żeby dwie wartości jednej pary `half2` leżały na pozycjach `i` oraz `i + 16` słowa 32-bitowego. Wtedy jeden AND z maską i jeden OR z `0x64006400` dają `half2(1024 + q_i, 1024 + q_j)`.
3. 4-bit: permutacja `77775555 33331111 66664444 22220000`; dolne nibble poprawia `__hadd2(x, −1024 − 8)`, górne `__hfma2(x, 1/16, −64 − 8)`. Osiem wag to cztery `half2` bez żadnej konwersji, a zero point `2^(b−1)` siedzi w stałej.
4. Podobne układy mają 2-bit (mnożniki 1, 1/4, 1/16, 1/64), 3-bit (32 wartości w 3 słowach), 5-bit i od [`d6fb70ab4124`](https://github.com/turboderp-org/exllamav2/commit/d6fb70ab4124edc076fe55c930ea6a727837f0ad) 6-bit. 8-bit w HEAD dalej używa ścieżki skalarnej.
5. GPTQ ([`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21)): zero point jest OR-owany w stałą `0xE400` (−1024,0), a act-order GPTQ (`g_idx`) zamienia się przy ładowaniu w ciągłe grupy (`make_sequential`) i permutację aktywacji jak w EXL2.
6. Skala jest stosowana raz na iloczyn 8, 16 albo 32 elementów, nie na wagę.

**Efekt.** Commity i PR nie podają pomiarów; wpływ na t/s zawiera tabela V1/V2 w [T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty).

**Koszty i ograniczenia.** Jeden przebieg po wszystkich wagach przy ładowaniu; układ w pamięci różni się od układu na dysku. Wartości 8-bitowe bez skali mieszczą się w −128..127, co przy sumowaniu w FP16 groziło przepełnieniem (stąd FP32 w [T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty)).

**Jak przenieść do innych silników.** Każdy silnik GPU z wagami ≤ 8 bitów może dekwantyzować przez OR w mantysę FP16 i jedną poprawkę FMA, o ile przestawi bity przy ładowaniu. Ta sama sztuczka działa dla BF16 (stała 128,0 = `0x4300`) i FP32 (`0x4B000000`).

**Przydatność dla unpolar.** Brak. Kernel Q8_0 w ggml-cpu mnoży wagi int8 przez aktywacje skwantyzowane do Q8_0 (`vdotq_s32`), bez konwersji na liczby zmiennoprzecinkowe, a ścieżka BLAS dekwantyzuje do F32 w `to_float`, gdzie NEON ma natywną konwersję int → float. Unpolar nie używa FP16 na CPU.

### T5. Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji

![T5: Rekonstrukcja wag do FP16 i cuBLAS powyżej 32 wierszy z limitem bufora dekwantyzacji](turboderp-org--exllamav2/t5.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58) rekonstrukcja + `cublasHgemm` od 8 wierszy, [`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21) próg 200 i flaga `force_cuda`, [`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b) próg 50, [`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493) próg 32, [`ce09254345b9`](https://github.com/turboderp-org/exllamav2/commit/ce09254345b91b5b8dc2f9df360126aa31a6d045) mniejsza siatka rekonstrukcji GPTQ, [`bfae7de3b4e8`](https://github.com/turboderp-org/exllamav2/commit/bfae7de3b4e8d66e604b1a7d1a81ac2729d27b5c) limit bufora dekwantyzacji, [`dafb508db43d`](https://github.com/turboderp-org/exllamav2/commit/dafb508db43da3faaeee7f08377410e1f9cd39ce) merge z [`bfae7de3b4e8`](https://github.com/turboderp-org/exllamav2/commit/bfae7de3b4e8d66e604b1a7d1a81ac2729d27b5c), [`5b1b8d4169ed`](https://github.com/turboderp-org/exllamav2/commit/5b1b8d4169ede6d74f75aad9ae0ca4bc776200bf) `beta = 1` przy biasie |
| PR | [#58](https://github.com/turboderp-org/exllamav2/pull/58), [#403](https://github.com/turboderp-org/exllamav2/pull/403) |
| unpolar | **wysoka**: `ggml-blas` w b12110 dekwantyzuje każdą macierz Q8_0 do F32 w buforze o rozmiarze największej macierzy wag, trzymanym przez cały czas życia kontekstu; dekwantyzacja panelami ograniczyłaby szczyt pamięci bez zmiany wag i reguł |

**Problem.** Kernel z dekwantyzacją w locie ([T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty)) dekwantyzuje całą macierz na nowo dla każdego bloku 4 wierszy aktywacji. Przy prefillu setek tokenów lepiej raz odtworzyć macierz w FP16 i użyć cuBLAS na tensor cores. Bufor na odtworzoną macierz ma jednak rozmiar największej warstwy, a przy dużych słownikach `lm_head` sięga gigabajtów.

**Mechanizm.**

1. W `gemm_half_q_half_cuda` (HEAD): jeśli `size_m > MAX_Q_GEMM_ROWS` (32), nie ma `force_cuda` i `size_k ≤ row_step`, `QMatrix::reconstruct` zapisuje macierz FP16 do `temp_dq` (wiersze wracają do pierwotnej kolejności przez permutację), a potem `cublasHgemm`. W przeciwnym razie działa kernel z [T3](#t3-kernel-q-gemm-dla-małych-m-kolumny-na-wątek-split-k-i-szerokie-odczyty).
2. Próg wierszy schodził: 8 → 200 ([`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21)) → 50 ([`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b)) → 32 ([`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493)). Interpretacja: im szybszy kernel w locie, tym później opłaca się rekonstrukcja.
3. [`bfae7de3b4e8`](https://github.com/turboderp-org/exllamav2/commit/bfae7de3b4e8d66e604b1a7d1a81ac2729d27b5c) („Limit size of DQ buffer for very large linear layers”): `config.max_dq_size = 512·1024²` elementów (1 GiB FP16); bufor ma `2 · min(K·N, max_dq_size)` bajtów, `max_dq_rows = max_dq_size // out_features`, `row_step = (max_dq_rows / 128) · 128`. Macierz, która się nie mieści, idzie przez kernel w locie także przy dużym M. Komentarz w kodzie: „Here we force CUDA matmul for matrices that are too big to dequantize. This is necessary for the extremely large output layers of some models. Splitting along K and dequantizing/multiplying in chunks would work also except the remapping of EXL2 matrices complicates it.” Funkcja `reconstruct` dostała zakres wierszy, ale pętla po kawałkach ma „TODO: Finish the chunking stuff”.
4. [`5b1b8d4169ed`](https://github.com/turboderp-org/exllamav2/commit/5b1b8d4169ede6d74f75aad9ae0ca4bc776200bf): gdy warstwa ma bias, C jest najpierw wypełniane biasem, a cuBLAS dostaje `beta = 1` zamiast osobnego dodawania po GEMM.
5. [#58](https://github.com/turboderp-org/exllamav2/pull/58) (GPTQ): „each `reconstruct_gptq_kernel` thread reconstructs 4-columns, so it suffices to use fewer blocks”; siatka `N / (128·4)` zamiast `N / 128`.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja (arytmetyka): dla `lm_head` 256 000 × 8192 bufor bez limitu miałby ok. 4,2 GB; z limitem 1 GiB na każdym GPU, bo scratch jest maksimum po modułach.

**Koszty i ograniczenia.** Rekonstrukcja zapisuje i ponownie czyta `K·N·2` bajtów przy każdym wywołaniu. Duże macierze powyżej limitu liczą prefill wolniejszym kernelem. Dzielenie wzdłuż K komplikuje permutacja EXL2, więc autor wybrał przełączenie ścieżki zamiast pętli po kawałkach.

**Jak przenieść do innych silników.** Każdy silnik, który przed BLAS dekwantyzuje całą macierz, powinien (1) mieć jawny próg liczby wierszy aktywacji, poniżej którego liczy kernelem w locie, i (2) ograniczać bufor dekwantyzacji. Bez permutacji najprościej dzielić wzdłuż wymiaru wyjściowego: panel wierszy wag → dekwantyzacja do stałego bufora → GEMM zapisujący odpowiadające kolumny wyniku (`ldc` = pełna szerokość). Wynik każdej kolumny liczy się z tym samym K, więc dzielenie nie zmienia matematyki.

**Przydatność dla unpolar.** Wysoka. llama.cpp b12110 ma dokładnie ten wzorzec bez limitu. `ggml_backend_blas_device_supports_op` przyjmuje `MUL_MAT`, gdy `ne0`, `ne1` i `ne10` ≥ 32, więc każda projekcja w ubatchu 64 albo 128 tokenów trafia do `ggml_backend_blas_mul_mat`. Ta funkcja:

- alokuje `work_data` o rozmiarze `ne03·ne02·ne01·ne00·sizeof(float)`, czyli całej macierzy wag w F32;
- powiększa bufor tylko w górę i trzyma go w kontekście backendu przez cały czas życia kontekstu;
- dekwantyzuje w nim całą macierz przy każdym wywołaniu, a potem woła jedno `cblas_sgemm`.

Bufor ma więc rozmiar największej macierzy liczonej przez BLAS, po 4 bajty na wagę: przy hidden 1024 macierz 1024 × n zajmuje 4 MiB na każde 1024 elementy n (`lm_head` nie wchodzi, bo liczy jeden token). Interpretacja: dla projekcji o szerokości 3000–7000 to 12–29 MB, czyli rząd wielkości pozycji „Accelerate scratch 26,9 MB” z ledgera iOS (D29 §29.4). Tego związku nikt nie zmierzył. Dekwantyzacja panelami po np. 256 wierszy macierzy wag do stałego bufora 1 MiB i `cblas_sgemm` na panel z `ldc = ne01` ograniczyłyby ten bufor:

- wagi zostają w Q8_0 i w `mmap`, nic nie jest repakowane;
- każda kolumna wyniku dalej sumuje pełne K;
- różnice mogą wyjść tylko z innego blokowania wewnątrz Accelerate, rzędu zaokrągleń float, czyli daleko poniżej 0,01.

Odzyskany margines można zamienić na szybkość: `n_ubatch` 128 jest o 13% szybszy od 64, ale zostawia tylko 2,32 MB marginesu (M27i). Kolejne kroki:

1. W `BasalRuntime` zalogować `work_size` backendu BLAS (albo policzyć go z kształtów GGUF `pico-t`) i potwierdzić udział w szczycie 118,93 MB.
2. W kopii llama.cpp zmienić `ggml_backend_blas_mul_mat` na pętlę po panelach `ne01`, z tą samą pulą wątków dekwantyzacji.
3. Zmierzyć na iPhone Air trzy świeże procesy przy `n_ubatch` 64 i 128: pik `phys_footprint`, ms na element i odczyty w granicy 0,01.

### T6. Autotune rozmiaru bloku GEMM na żywym ruchu

![T6: Autotune rozmiaru bloku GEMM na żywym ruchu](turboderp-org--exllamav2/t6.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0) wprowadzenie (autotune wyłączony, heurystyka `max(k, n) < 12000 ? 32 : 64`), [`476b80e79b75`](https://github.com/turboderp-org/exllamav2/commit/476b80e79b75f5634b895a0f315afb7ba4093a3e) włączenie, [`bb4ffa80b6b2`](https://github.com/turboderp-org/exllamav2/commit/bb4ffa80b6b250b40626dc74fc52ad3903a32bac) porządki, [`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9) przypadkowe odwrócenie warunku, [`1f3c687fe48e`](https://github.com/turboderp-org/exllamav2/commit/1f3c687fe48e404105d73267c17d12378cc5dc29) naprawa, [`de51eb8f3fcc`](https://github.com/turboderp-org/exllamav2/commit/de51eb8f3fcce0e57ad04e0ae7b6f44de4fd91c6) więcej pomiarów, [`94277ad8dba9`](https://github.com/turboderp-org/exllamav2/commit/94277ad8dba9687a5cf263a58b47caa0fc984444) eventy na właściwym streamie, [`09d15e74d260`](https://github.com/turboderp-org/exllamav2/commit/09d15e74d260a994db0a38f10360177a2a92d584) wyłączenie na ROCm, [`072d11f16318`](https://github.com/turboderp-org/exllamav2/commit/072d11f163184ca5217b66f044b3a6e7f0ef6f53) 200 pomiarów, rozgrzewka i progi szumu |
| PR | Brak. |
| unpolar | **brak**: autotune wybiera blok kernela CUDA; w ggml-cpu nie ma takiego wyboru, a `n_ubatch` unpolar mierzy offline (M27i) |

**Problem.** Kernel EXL2 ma blok 32 albo 64 wierszy K. Mniejszy daje więcej bloków (lepsze wypełnienie GPU przy małych macierzach), większy mniej atomików. Najlepszy wybór zależy od kształtu macierzy, M i karty.

**Mechanizm.**

1. [`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0) zrobił z `block_kn_size` parametr szablonu i skompilował obie wersje; [`476b80e79b75`](https://github.com/turboderp-org/exllamav2/commit/476b80e79b75f5634b895a0f315afb7ba4093a3e) włączył pomiar.
2. Pomiar odbywa się na prawdziwych wywołaniach, bez osobnego benchmarku. Dla klucza `(urządzenie, m ≤ 4, k, n)` kolejne wywołania na przemian używają bloku 32 i 64, a CUDA events z `cudaEventSynchronize` mierzą każde. Po 200 próbkach (20 na rozgrzewkę) `at_select` porównuje średnie z środkowego przedziału (IQM) i zapisuje wybór w mapie w pamięci procesu.
3. Od [`072d11f16318`](https://github.com/turboderp-org/exllamav2/commit/072d11f163184ca5217b66f044b3a6e7f0ef6f53) wraca do heurystyki, gdy pomiary 32 są zaszumione (`max > min · 1,15`) albo średnie różnią się o mniej niż 2,5%. Dla m od 5 do 32 używa wyniku największego zmierzonego m.
4. Na ROCm autotune jest wyłączony („Autotune seems unreliable on ROCm”), blok 64.
5. Próg capture CUDA graphs ([T7](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów)) zawsze ustawiano tuż powyżej liczby pomiarów (50/40, 125/120, 205/200), bo `cudaEventSynchronize` jest zabronione w trakcie capture (interpretacja na podstawie historii progów).

**Efekt.** Commity nie podają pomiarów. README zmieniono 13 s po [`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0) ([`ef5ca7bce889`](https://github.com/turboderp-org/exllamav2/commit/ef5ca7bce88986bf237fd9283a1273ef78bbeb4f)); zmieniły się tylko wiersze EXL2 (3090Ti / 4090): Llama2 7B 3,0 bpw 195 / 224 → 211 / 245 t/s, 4,0 bpw 171 / 200 → 179 / 207, TinyLlama 3,0 bpw 592 / 690 → 623 / 730; Llama2 70B bez zmian (33 / 37), GPTQ bez zmian. Interpretacja: w samym [`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0) autotune był wyłączony, więc ten zysk (do +9%) to heurystyka: macierze 7B (< 12000) przeszły z bloku 64 na 32, a macierze 70B zostały przy 64.

**Koszty i ograniczenia.** Pierwsze ok. 100 wywołań na kształt płaci dodatkową synchronizację hosta. Pomiar na żywym ruchu jest podatny na szum innych procesów. Wynik nie jest zapisywany między uruchomieniami. Historia ma błąd: [`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9) odwrócił warunek i przez ok. 14 godzin autotune był wyłączony, dopóki [`1f3c687fe48e`](https://github.com/turboderp-org/exllamav2/commit/1f3c687fe48e404105d73267c17d12378cc5dc29) („Fix some typos”) tego nie naprawił.

**Jak przenieść do innych silników.** Gdy kernel ma kilka wariantów kafelkowania, mierzyć je na pierwszych prawdziwych wywołaniach danego kształtu, z rozgrzewką, IQM i progiem minimalnej różnicy, a przy szumie zostawać przy heurystyce. Jeśli silnik używa przechwytywania grafów, pomiar musi się skończyć przed capture.

**Przydatność dla unpolar.** Brak. Kernele ggml-cpu mają stałe kafelkowanie, a prefill unpolar idzie przez Accelerate. Jedyny strojony parametr, `n_ubatch`, unpolar już wybiera pomiarem na urządzeniu (64 albo 128, M27i).

### T7. CUDA graphs dla QAttn i QMLP z łataniem parametrów węzłów

![T7: CUDA graphs dla QAttn i QMLP z łataniem parametrów węzłów](turboderp-org--exllamav2/t7.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`2de443c4c6cb`](https://github.com/turboderp-org/exllamav2/commit/2de443c4c6cb359800c3d3d93e3aa5d15678b538) argument `stream` w każdej funkcji CUDA, [`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9) grafy dla QAttn i QMLP, [`10c58561285e`](https://github.com/turboderp-org/exllamav2/commit/10c58561285e7f1ac2ce8724571d4786d792f9aa) poprawny indeks argumentu RMSNorm, [`de51eb8f3fcc`](https://github.com/turboderp-org/exllamav2/commit/de51eb8f3fcce0e57ad04e0ae7b6f44de4fd91c6) próg 125, [`cde4e9558c5c`](https://github.com/turboderp-org/exllamav2/commit/cde4e9558c5cbd46acab5d56f5f9b0c65254c7c9) łatanie norm Q/K, [`a0043e258faf`](https://github.com/turboderp-org/exllamav2/commit/a0043e258faf8828a2af40a9de75c9b7711609dd) grafy przypadkowo wyłączone, [`1f3c687fe48e`](https://github.com/turboderp-org/exllamav2/commit/1f3c687fe48e404105d73267c17d12378cc5dc29) włączone z powrotem, [`7c5f7132f056`](https://github.com/turboderp-org/exllamav2/commit/7c5f7132f056f6516551e6a1b6f9c3e1dd488500) przełącznik `EXLLAMA_NO_GRAPHS`, [`0372b31b20cf`](https://github.com/turboderp-org/exllamav2/commit/0372b31b20cff1b151ade02842e4865f0d1a4d34) kompilacja na ROCm, [`072d11f16318`](https://github.com/turboderp-org/exllamav2/commit/072d11f163184ca5217b66f044b3a6e7f0ef6f53) próg 205, [`4112225e804d`](https://github.com/turboderp-org/exllamav2/commit/4112225e804d84ee956d32d26fe7abeeff610806) wyłączenie w trybie TP, [`7319b6ea3123`](https://github.com/turboderp-org/exllamav2/commit/7319b6ea31234eff132e1c91c4869a315a2e1563) poprawka dla post-layernorm |
| PR | Brak. |
| unpolar | **brak**: CUDA graphs usuwają koszt uruchamiania kerneli GPU przy decode; unpolar nie dekoduje, a na iOS liczy na CPU |

**Problem.** Przy decode małego modelu każda warstwa to kilkanaście krótkich kerneli, a czas CPU na ich uruchomienie z Pythona i C++ jest porównywalny z czasem GPU.

**Mechanizm.**

1. [`2de443c4c6cb`](https://github.com/turboderp-org/exllamav2/commit/2de443c4c6cb359800c3d3d93e3aa5d15678b538) dodał `cudaStream_t` do każdej funkcji CUDA, a [`036506f27310`](https://github.com/turboderp-org/exllamav2/commit/036506f27310153ddd35701013c87608eeb15e17) uruchomił forward na osobnym streamie o wysokim priorytecie ([T22](#t22-mniejszy-narzut-hosta-w-forward-stream-o-wysokim-priorytecie-jeden-wątek-pytorch-i-kopie-non-blocking)). Capture nie działa na domyślnym streamie, więc to był warunek wstępny.
2. Graf obejmuje pierwszą połowę `QAttn` (norma, GEMM Q, K, V z biasem, normy Q/K, RoPE) i cały `QMLP` (norma, gate, up, aktywacja, down, opcjonalna post-norma). Sama attention (flash-attn z Pythona) i `o_proj` zostają poza grafem.
3. Klucz: `{batch_size, q_len}` dla QAttn, `{rows, columns}` dla QMLP, osobno dla każdej warstwy. `Graph::count()` zwraca prawdę przy wywołaniu numer `MIN_GRAPH_INSTANCES` (w HEAD 205). Wtedy `cudaStreamBeginCapture`, przebieg jak zwykle, `cudaGraphInstantiate`.
4. Łatanie zamiast ponownego capture: każde uruchomienie kernela w trakcie capture dostaje etykietę (`NORM`, `Q`, `K`, `V`, `Q_NORM`, `K_NORM`, `ROPE`; `GATE`, `UP`, `DOWN`). Przed każdym odtworzeniem `Graph::update_param` podmienia argumenty, które się zmieniają (wskaźnik wejścia, wyjścia Q/K/V, `past_len`, `past_lens`), a `cudaGraphExecKernelNodeSetParams` zapisuje je tylko w zmienionych węzłach. Bufory scratch są stałe, więc ich nie łata.
5. Grafy są pomijane przy LoRA, przy więcej niż 32 wierszach (ścieżka cuBLAS z [T5](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji) nie jest przechwytywana), w MoE i w trybie TP. Wyłącza je też `EXLLAMA_NO_GRAPHS` albo `-ng`.

**Efekt.** Commity nie podają pomiarów. README [`61e30923e69e`](https://github.com/turboderp-org/exllamav2/commit/61e30923e69e3695f8c2d846fca1d03743e9c5d1) („Update benchmarks after graphs”, 3090Ti / 4090): Llama2 7B EXL2 3,0 bpw 211 / 245 → 214 / 252 t/s, TinyLlama 4,0 bpw 560 / 643 → 600 / 698 (+7,1% / +8,6%), Llama 13B GPTQ 109 / 111 → 110 / 114, modele 33B–70B bez zmian albo +1. Interpretacja: wartości „przed” pochodzą z marca 2024, więc różnica obejmuje też priorytetowy stream, `torch.set_num_threads(1)` i poprawki autotune; największy zysk na najmniejszym modelu pasuje do usunięcia kosztu uruchomień.

**Koszty i ograniczenia.** 204 wywołania bez grafu na każdą parę (warstwa, kształt), zanim zysk się pojawi; dynamic batching z wieloma rozmiarami batcha tworzy wiele grafów. Indeksy argumentów kerneli są zaszyte w kodzie, co dało dwa błędy ([`10c58561285e`](https://github.com/turboderp-org/exllamav2/commit/10c58561285e7f1ac2ce8724571d4786d792f9aa), [`7319b6ea3123`](https://github.com/turboderp-org/exllamav2/commit/7319b6ea31234eff132e1c91c4869a315a2e1563)). [`a0043e258faf`](https://github.com/turboderp-org/exllamav2/commit/a0043e258faf8828a2af40a9de75c9b7711609dd) przez dzień wyłączał grafy przez niezgodną nazwę makra.

**Jak przenieść do innych silników.** Warunki: własny stream, stałe adresy scratch, pomiary autotune zakończone przed capture, etykiety węzłów do łatania argumentów zmieniających się między krokami (wejście, pozycja). Przechwytywać części warstwy bez zewnętrznych bibliotek, które nie wspierają capture.

**Przydatność dla unpolar.** Brak. Zysk pochodzi z kosztu uruchamiania kerneli GPU przy decode po jednym tokenie. unpolar nie dekoduje, na iOS liczy na CPU, a jeden ubatch 64–128 tokenów trwa setki milisekund, więc narzut budowy grafu ggml jest względnie mały.

### T8. Dynamic generator: kolejka jobów i batchowany decode na paged KV cache

![T8: Dynamic generator: kolejka jobów i batchowany decode na paged KV cache](turboderp-org--exllamav2/t8.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`6d576b3e562c`](https://github.com/turboderp-org/exllamav2/commit/6d576b3e562cd4fd9e0c77cb23adedc5ce94cf3b) pierwszy batching: lewy padding i osobne cache na sekwencję, [`c771d6362c23`](https://github.com/turboderp-org/exllamav2/commit/c771d6362c23a45c0c6f8e12095836b1fbc12dd5) usunięcie trybu wielu cache i przygotowanie, [`affc3508c1d1`](https://github.com/turboderp-org/exllamav2/commit/affc3508c1d18e4294a5062f794f44112a8b07c5) paged forward przez `flash_attn_with_kvcache` z `block_table`, [`cfdfa981999f`](https://github.com/turboderp-org/exllamav2/commit/cfdfa981999f512b5fb172e39dbb114289cb3ec0) cache jako strony po 256 tokenów, [`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0) dynamic generator, [`5f3378f43001`](https://github.com/turboderp-org/exllamav2/commit/5f3378f4300165f88a7d4a92f358c1e99c174bb8) tryb bez stronicowania, [`052f06048d46`](https://github.com/turboderp-org/exllamav2/commit/052f06048d46f08f9aecded870628d18df43b54d) `max_batch_size` liczony z `max_input_len` |
| PR | Brak. |
| unpolar | **brak**: unpolar liczy jeden element naraz, jedną sekwencję na `llama_decode` |

**Problem.** Wcześniejsze generatory batchowały przez lewy padding: wspólne `current_seq_len`, maska paddingu i brak flash-attn przy masce. `doc/dynamic.md`: „the padding is wasted space, and attention functions that support left padding (which do *not* currently include Flash Attention) will still waste time attending to the padding tokens”. Serwer potrzebuje sekwencji o różnych długościach, które dochodzą i kończą się w dowolnym momencie.

**Mechanizm.**

1. Flash-attn od 2.5.7 przyjmuje tablicę bloków. [`affc3508c1d1`](https://github.com/turboderp-org/exllamav2/commit/affc3508c1d18e4294a5062f794f44112a8b07c5) dodał `PagedParams(batch_size, block_index, cache_seqlens)` i `forward_paged`, a [`cfdfa981999f`](https://github.com/turboderp-org/exllamav2/commit/cfdfa981999f512b5fb172e39dbb114289cb3ec0) traktuje zwykły cache batch 1 o kształcie `(1, max_seq_len, heads, dim)` jako `(max_seq_len / 256, 256, heads, dim)` stron. RoPE dostaje pozycję każdego wiersza z `cache_seqlens`.
2. `ExLlamaV2DynamicGenerator` ([`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0)): `enqueue` haszuje pełne strony promptu ([T9](#t9-prompt-cache-i-deduplikacja-stron-przez-łańcuchowe-hashe-prefiksu)) i rezerwuje strony na cały `prompt + max_new_tokens` przy starcie joba, więc nie ma wywłaszczania ani braku pamięci w trakcie generacji.
3. Dopuszczanie: dopóki są wolne strony i miejsce w batchu, startuje pierwszy pasujący job z kolejki. Mniejszy job może przeskoczyć większy najwyżej `max_skips` = 4 razy; potem duży job blokuje kolejkę i startuje następny.
4. Jedna iteracja: (a) start jobów; (b) każdy job w prefillu liczy jeden kawałek `max_chunk_size` jako osobny forward batch 1; (c) jeden wspólny forward decode dla wszystkich jobów po prefillu (`q_len` 1 albo 1 + liczba tokenów draftu, tablica bloków dopełniona zerami); (d) sampling na CPU ([T21](#t21-wielowątkowy-sampling-bez-gil-i-krótsza-pętla-generatora)); (e) zwolnienie stron skończonych jobów i defragmentacja przy pustej kolejce ([T10](#t10-bezpośredni-zapis-kv-do-ciągłych-stron-i-defragmentacja-cache)).
5. Prefill i decode nie są łączone w jeden forward, jak w vLLM; łączony jest tylko decode. Docstring: `max_chunk_size` „can be lowered to trade off prompt speed for a shorter interruption to ongoing jobs when a new job is started”.
6. [`5f3378f43001`](https://github.com/turboderp-org/exllamav2/commit/5f3378f4300165f88a7d4a92f358c1e99c174bb8): tryb `paged=False` z jedną stroną równą całemu cache, batch 1, dla GPU bez flash-attn 2.5.7.

**Efekt.** Commity, README i `doc/dynamic.md` nie podają pomiarów. Dokumentacja podaje przykład pojemności: „the 64k-token cache could hold 8 full-length sequences at 8k tokens each, or 64 sequences of 1k tokens”, i obiecuje „maybe with some performance benchmarks or something”, czego historia nie dopełniła.

**Koszty i ograniczenia.** Rezerwacja na cały `max_new_tokens` marnuje cache przy hojnych limitach. Strony po 256 tokenów dają do 255 tokenów straty na sekwencję. Gdy w jednej iteracji startuje kilka jobów, ich pierwsze kawałki prefillu liczą się przed decode, więc trwające strumienie stoją (interpretacja). Haszowanie i budowa tablicy bloków działają w Pythonie przy każdym kroku. Tryb stronicowany wymaga flash-attn ≥ 2.5.7, czyli NVIDIA od Ampere.

**Jak przenieść do innych silników.** Najtańsza droga do continuous batching w silniku z flash-attn: zinterpretować istniejący ciągły cache jako pulę stron i przekazać tablicę bloków do kernela attention. Rezerwacja całej długości joba upraszcza planowanie kosztem pojemności.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden element naraz na szeregowym executorze, z jedną sekwencją na `llama_decode` i `n_seq_max` 2 (D30 §30.2–30.3).

### T9. Prompt cache i deduplikacja stron przez łańcuchowe hashe prefiksu

![T9: Prompt cache i deduplikacja stron przez łańcuchowe hashe prefiksu](turboderp-org--exllamav2/t9.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0) strony z hashem blake2b i LRU, [`f47059f6c1fa`](https://github.com/turboderp-org/exllamav2/commit/f47059f6c1fa7c1da40bcba171d4bb48b80dddf4) deduplikacja przy zapełnieniu strony, [`5c326be9132f`](https://github.com/turboderp-org/exllamav2/commit/5c326be9132fcba49a2dc50aadfe7fd000d80e6f) częściowe strony, [`d7b19c09b991`](https://github.com/turboderp-org/exllamav2/commit/d7b19c09b991c5d69491154fed5cece7493e3281) dopasowanie w C++ (`count_match`), [`d99ee94f770a`](https://github.com/turboderp-org/exllamav2/commit/d99ee94f770a620f7169e4f2468832f82e699494), [`89b4af6a6070`](https://github.com/turboderp-org/exllamav2/commit/89b4af6a60707dcdd8b1518badd77e98a9eb5dd6) poprawki liczników i kolizji, [`3e36068773fd`](https://github.com/turboderp-org/exllamav2/commit/3e36068773fdfe267f45ba8f2716e34a461e753a) hasher xxh128 dodany jako wyłączony, [`0c8d9783e7c9`](https://github.com/turboderp-org/exllamav2/commit/0c8d9783e7c9e611b17b18499324b36e4e1b5c83) dopasowanie dopiero od 2 tokenów |
| PR | Brak. |
| unpolar | **częściowa**: wszystkie elementy zaczynają się tymi samymi 37 tokenami; stan po prefiksie dla trzeciej sekwencji (ok. 20 MB stanu rekurencyjnego) mieści się na Macu (330,6 z 730 MB), na iOS nie (margines 11,1 MB) |

**Problem.** Czat i serwer wielokrotnie liczą ten sam prefiks: system prompt, historię rozmowy, wspólny początek zapytań w batchu.

**Mechanizm.**

1. Hash strony i to `blake2b(prev_hash ‖ tokeny strony)` (16 bajtów), więc identyfikuje cały prefiks do końca tej strony, nie samą stronę. Hash dostają tylko pełne strony; ostatni token promptu nigdy nie trafia do strony z hashem (`context_pages = (len − 1) // 256`), bo jego logity są potrzebne.
2. Przy alokacji (`allocate_pages`) dla każdego hasha promptu: (a) strona używana przez inny job z tym hashem jest współdzielona (licznik referencji); (b) strona nieużywana z tym hashem to trafienie w prompt cache; (c) inaczej bierze się najstarszą nieużywaną stronę według `access_serial` (LRU).
3. Gdy strona zapełnia się w trakcie generacji, dostaje hash; jeśli identyczna strona już istnieje, job przełącza się na nią, a swoją zwalnia ([`f47059f6c1fa`](https://github.com/turboderp-org/exllamav2/commit/f47059f6c1fa7c1da40bcba171d4bb48b80dddf4)).
4. Częściowe strony ([`5c326be9132f`](https://github.com/turboderp-org/exllamav2/commit/5c326be9132fcba49a2dc50aadfe7fd000d80e6f), [`d7b19c09b991`](https://github.com/turboderp-org/exllamav2/commit/d7b19c09b991c5d69491154fed5cece7493e3281)): na granicy strony job szuka wśród wszystkich stron takich, których `prev_hash` pasuje, liczy najdłuższe wspólne dopasowanie tokenów w C++ (`count_match`) i kopiuje tyle wierszy K/V (i skal Q-cache) do swojej nowej strony. Od [`0c8d9783e7c9`](https://github.com/turboderp-org/exllamav2/commit/0c8d9783e7c9e611b17b18499324b36e4e1b5c83) dopasowanie 1 tokenu jest ignorowane.
5. Strona zwolniona przez job zachowuje hash i dane w `unreferenced_pages`, więc następne zapytanie z tym samym prefiksem ją znajdzie, dopóki LRU jej nie nadpisze.

**Efekt.** Commity nie podają pomiarów. README: „New generator with dynamic batching, smart prompt caching, K/V cache deduplication and simplified API”; `doc/dynamic.md`: „if the next job received shares a prefix with any of the most recently finished jobs, the cached data can still be reused”.

**Koszty i ograniczenia.** Dopasowanie pełnych stron ma ziarno 256 tokenów; częściowe strony kosztują kopię K/V przez wszystkie warstwy. Wyszukiwanie częściowych dopasowań to liniowe przejście po wszystkich stronach w Pythonie. Hash blake2b liczony na CPU w Pythonie dla każdej strony.

**Jak przenieść do innych silników.** Łańcuchowy hash (hash poprzedniej strony + tokeny) pozwala znaleźć wspólny prefiks bez drzewa: wystarczy słownik hash → strona i licznik referencji. Działa w każdym silniku ze stronicowanym KV cache, także lokalnym (system prompt i historia czatu).

**Przydatność dla unpolar.** Częściowa. Sam mechanizm stron nie pasuje: 37 wspólnych tokenów (szablon, system, nagłówek `State:`) to mniej niż jedna strona 256 tokenów, a stanu rekurencyjnego Gated DeltaNet nie da się uciąć w dowolnym miejscu jak wierszy K/V. Przenosi się idea klucza po hashu tokenów prefiksu: stan po 37 tokenach liczony raz i kopiowany na początek każdego elementu przez `llama_memory_seq_cp`. Wymaga trzeciej sekwencji: około 20 MB stanu rekurencyjnego (połowa z 40,4 MB dla dwóch sekwencji) i 37 wierszy KV. Na Macu się mieści (330,6 z 730 MB), na iOS nie (margines 11,1 MB), a zapisany stan sekwencji na iOS jest zabroniony (PERF-08). Zysk to prefill 37 tokenów na element. Kolejny krok: na Macu zmierzyć ms na element z kopią stanu prefiksu i bez niej (trzy świeże procesy, odczyty w granicy 0,01).

### T10. Bezpośredni zapis K/V do ciągłych stron i defragmentacja cache

![T10: Bezpośredni zapis K/V do ciągłych stron i defragmentacja cache](turboderp-org--exllamav2/t10.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`d00c03ea6953`](https://github.com/turboderp-org/exllamav2/commit/d00c03ea6953b218143f131fae63f928e437a46e) zapis K/V wprost do cache przy batch 1, [`a658ca8f1e97`](https://github.com/turboderp-org/exllamav2/commit/a658ca8f1e9726fc3d7532fea97070cecd21b4f6) to samo w trybie stronicowanym, gdy strony są ciągłe, [`1d7f9833ef0f`](https://github.com/turboderp-org/exllamav2/commit/1d7f9833ef0f17bc4609d1e0e06ec22be1fbf7f7) licznik `access_serial` na stronę, [`b2eaedd8cad7`](https://github.com/turboderp-org/exllamav2/commit/b2eaedd8cad79a5788ec16c8bbadb1d317bb9b82) defragmentacja przy pustej kolejce, [`1b45e1b9ccb2`](https://github.com/turboderp-org/exllamav2/commit/1b45e1b9ccb25f1dc7e0eab929a65a5627bc46bd), [`bedc965a9b26`](https://github.com/turboderp-org/exllamav2/commit/bedc965a9b26ead7b2816af603d9952313922c6e) minimalny odstęp między defragmentacjami, [`d053e9ea80d9`](https://github.com/turboderp-org/exllamav2/commit/d053e9ea80d958062a5218206cff22a423b17801) poprawka dla Q4, [`e7053198badd`](https://github.com/turboderp-org/exllamav2/commit/e7053198badd0059f950f16200e6fe8ece1b7f3b) defragmentacja w TP, [`a811641c3ba2`](https://github.com/turboderp-org/exllamav2/commit/a811641c3ba247f605f095d2776aed8fe25cd1a0) szybsza defragmentacja (kernel `cache_rotate`), [`2b20c24dcd65`](https://github.com/turboderp-org/exllamav2/commit/2b20c24dcd65077bd26203b2815d19e912be9c32) merge z [`a811641c3ba2`](https://github.com/turboderp-org/exllamav2/commit/a811641c3ba247f605f095d2776aed8fe25cd1a0) |
| PR | Brak. |
| unpolar | **brak**: llama.cpp zapisuje K/V wprost do komórek cache, a unpolar nie trzyma puli stron między elementami |

**Problem.** Projekcja QKV zapisywała K/V do tymczasowego tensora, a potem kopiowała je do cache. W trybie stronicowanym flash-attn sam dopisuje nowe K/V do stron, co też jest kopią. Gdy strony sekwencji leżą w puli na przemian z innymi, nie da się pisać do nich jednym ciągłym widokiem.

**Mechanizm.**

1. [`d00c03ea6953`](https://github.com/turboderp-org/exllamav2/commit/d00c03ea6953b218143f131fae63f928e437a46e): przy batch 1 `k_states` i `v_states` są widokami `cache[:, past_len : past_len + q_len]`, więc kernel QKV/RoPE pisze wprost do cache (dla Q-cache do bufora FP16, [T11](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)).
2. [`a658ca8f1e97`](https://github.com/turboderp-org/exllamav2/commit/a658ca8f1e9726fc3d7532fea97070cecd21b4f6): `PagedParams` sprawdza na CPU, czy strony pokrywające `[cache_seqlen, cache_seqlen + q_len)` mają kolejne indeksy fizyczne. Jeśli tak, projekcja pisze wprost do puli, a flash-attn dostaje `k = v = None` i `cache_seqlens + q_len`.
3. Strony mają pozostać ciągłe: [`1d7f9833ef0f`](https://github.com/turboderp-org/exllamav2/commit/1d7f9833ef0f17bc4609d1e0e06ec22be1fbf7f7) zwiększa `access_serial` dla każdej strony (nie raz na sekwencję), a reset tablicy ustawia `access_serial = indeks`, więc kolejność LRU wolnych stron jest równa ich kolejności fizycznej.
4. Defragmentacja ([`b2eaedd8cad7`](https://github.com/turboderp-org/exllamav2/commit/b2eaedd8cad79a5788ec16c8bbadb1d317bb9b82)): tylko przy pustej kolejce i najwyżej raz na `max_pages` alokacji ([`1b45e1b9ccb2`](https://github.com/turboderp-org/exllamav2/commit/1b45e1b9ccb25f1dc7e0eab929a65a5627bc46bd)). Buduje las stron połączonych `prev_hash` (drzewo zapisanych promptów), przechodzi od najstarszego korzenia i nadaje kolejne indeksy.
5. [`a811641c3ba2`](https://github.com/turboderp-org/exllamav2/commit/a811641c3ba247f605f095d2776aed8fe25cd1a0) (maj 2025): dzieci sortowane raz zamiast `min()` przy każdym kroku; najczęstsze przesunięcie indeksu stosowane globalnie, żeby przenieść jak najmniej stron; pominięcie, gdy przesunąć trzeba co najwyżej 10% stron („Don't bother if less than 10% of cache is fragmented”); permutacja rozkładana na cykle i obracana jednym kernelem `cache_rotate` (128 bloków × 512 wątków, kopie 16-bajtowe, bufor jednej strony) zamiast trzech `copy_` na stronę i tensor.

**Efekt.** Commity i dokumentacja nie podają pomiarów. `doc/dynamic.md`: „for smoother operation the generator will only defragment unreferenced pages, when the queue is empty”.

**Koszty i ograniczenia.** Bezpośredni zapis działa tylko przy batch 1 i ciągłych stronach. Defragmentacja nie działa na stale zajętym serwerze (kolejka nigdy nie jest pusta) i przenosi strony przez wszystkie warstwy.

**Jak przenieść do innych silników.** Gdy wyjście kernela projekcji może być widokiem w cache, wyeliminować tymczasowy tensor i kopię. Przy stronicowanym cache przydzielać wolne strony w kolejności fizycznej i defragmentować w czasie bezczynności, obracając cykle permutacji z buforem jednej strony.

**Przydatność dla unpolar.** Brak. llama.cpp już pisze K/V do komórek cache przez widoki (`ggml_set_rows`), a unpolar liczy jeden element naraz, z dwiema sekwencjami, bez długo żyjącej puli stron do fragmentacji.

### T11. KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda

![T11: KV cache Q4, Q6 i Q8 z grupową rotacją Hadamarda](turboderp-org--exllamav2/t11.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`bafe53972840`](https://github.com/turboderp-org/exllamav2/commit/bafe53972840cb0d0673bbd85a3afdeab360a9ab) Q4: grupy po 32, absmax, 4,5 bitu na element, [`554f6c39d8bf`](https://github.com/turboderp-org/exllamav2/commit/554f6c39d8bf883d5665b6364398b295e6441860) K i V w jednym kernelu, [`65fcb5205cbb`](https://github.com/turboderp-org/exllamav2/commit/65fcb5205cbb76dc1e040d256aa6da96a959eff9) tańsza redukcja absmax, [`324404ebe4e3`](https://github.com/turboderp-org/exllamav2/commit/324404ebe4e3c4dd0447ffc1290c312de1df02be) rotacja Hadamarda, [`fb61a817ec75`](https://github.com/turboderp-org/exllamav2/commit/fb61a817ec7585bb88ae66d109ce687dbbc92cb1) Q8 i kernele z parametrem szerokości, [`f3596fc0d928`](https://github.com/turboderp-org/exllamav2/commit/f3596fc0d92820573b6457e1bbbb28ad58829351) Q6 (K 8 bitów, V 4 bity), [`cd94f5b10f46`](https://github.com/turboderp-org/exllamav2/commit/cd94f5b10f46df20abd46202e4d73b72e8f09669) Q4 w trybie stronicowanym, [`5136f6e1b1da`](https://github.com/turboderp-org/exllamav2/commit/5136f6e1b1da55797334f355678d2c2d29691322), [`80769af4e803`](https://github.com/turboderp-org/exllamav2/commit/80769af4e803c7652432695092004299db173abe) kernele stronicowane, [`9f53341cbc5e`](https://github.com/turboderp-org/exllamav2/commit/9f53341cbc5ef273628f42eacecd391b93a4e662) dekwantyzacja po projekcji QKV dla trafień w L2, [`8a4e0ce12d58`](https://github.com/turboderp-org/exllamav2/commit/8a4e0ce12d581765aca4d37bfb24fa902710385d) wskazówki cache przy zapisie, [`f5981e96154b`](https://github.com/turboderp-org/exllamav2/commit/f5981e96154b3d3691f52304d2aa9b90f62cb136) pominięcie pustej dekwantyzacji, [`f2c53efd3492`](https://github.com/turboderp-org/exllamav2/commit/f2c53efd3492fd22ad741ee838c5f7f206528b4b) usunięcie nieukończonej kalibracji |
| PR | [#416](https://github.com/turboderp-org/exllamav2/pull/416) (rotacja Hadamarda) |
| unpolar | **częściowa**: KV cache to tylko 12,6 MB (6 warstw attention); q8_0 z rotacją oszczędza ok. 6 MB przy `n_ctx` 1024, a przy 2048 więcej niż brakujące 8,94 MB, ale dryf odczytów trzeba zmieścić w 0,01 |

**Problem.** Przy długim kontekście KV cache w FP16 zajmuje więcej VRAM niż wagi 4-bitowe. Wcześniejszy cache FP8 ([T12](#t12-kv-cache-fp8-e5m2-przez-obcięcie-młodszego-bajtu-fp16)) nie miał skal i tracił jakość.

**Mechanizm.**

1. Q4 ([`bafe53972840`](https://github.com/turboderp-org/exllamav2/commit/bafe53972840cb0d0673bbd85a3afdeab360a9ab)): grupy po 32 kolejne elementy, symetryczny absmax, `q = clamp(rint(x / absmax · 8 + 8), 0, 15)`, skala FP16 `absmax / 8` na grupę, czyli 4 + 16/32 = 4,5 bitu na element. Q8: `q = clamp(rint(x / absmax · 128 + 128), 0, 255)`, 8,5 bitu. Q6 ([`f3596fc0d928`](https://github.com/turboderp-org/exllamav2/commit/f3596fc0d92820573b6457e1bbbb28ad58829351)) to K w 8 bitach i V w 4 bitach (średnio 6,5).
2. Rotacja ([`324404ebe4e3`](https://github.com/turboderp-org/exllamav2/commit/324404ebe4e3c4dd0447ffc1290c312de1df02be)): przed absmax każdy warp (32 wątki × `half2` = 64 elementy) wykonuje 32-punktowy motylek Walsha–Hadamarda przez `__shfl_xor_sync` (5 rund). Dekwantyzacja wykonuje ten sam motylek i mnoży przez 1/32 (H·H = 32·I). Rotacja rozkłada kanały z outlierami na całą grupę przed kwantyzacją.
3. Miejsce w forward: `get_kv_state` dekwantyzuje przeszłe pozycje `[0, past_len)` do bufora FP16 jednej warstwy na urządzenie, projekcja dopisuje do niego nowe K/V, attention działa na FP16, a `store_kv_state` kwantyzuje tylko nowe pozycje. W trybie stronicowanym bufor ma kształt całej puli stron, więc flash-attn używa tej samej tablicy bloków ([`cd94f5b10f46`](https://github.com/turboderp-org/exllamav2/commit/cd94f5b10f46df20abd46202e4d73b72e8f09669)).
4. Pod L2 ([`9f53341cbc5e`](https://github.com/turboderp-org/exllamav2/commit/9f53341cbc5ef273628f42eacecd391b93a4e662), [`8a4e0ce12d58`](https://github.com/turboderp-org/exllamav2/commit/8a4e0ce12d581765aca4d37bfb24fa902710385d)): dekwantyzacja przeniesiona za projekcję QKV, tuż przed flash-attn, a zapisy FP16 z `__stcg` (cache w L2), żeby attention czytała świeżo zdekwantyzowane dane z L2. [`f5981e96154b`](https://github.com/turboderp-org/exllamav2/commit/f5981e96154b3d3691f52304d2aa9b90f62cb136) pomija kernel, gdy żadna sekwencja nie ma przeszłych tokenów.
5. Kalibracja per kanał ([`fb61a817ec75`](https://github.com/turboderp-org/exllamav2/commit/fb61a817ec7585bb88ae66d109ce687dbbc92cb1)) nigdy nie została włączona (linia `# self.calibrated = True`) i [`f2c53efd3492`](https://github.com/turboderp-org/exllamav2/commit/f2c53efd3492fd22ad741ee838c5f7f206528b4b) ją usunął.

**Efekt.** Pomiarów szybkości i pamięci nie ma. `doc/qcache_eval.md` (perplexity na The Pile, 10 wierszy × 512 tokenów, sprzęt nie podany), kolumny FP16 / FP8 / Q4 bez rotacji / Q4 z rotacją:

| Model | Wagi | FP16 | FP8 | Q4 (stary) | Q4 |
| --- | --- | --- | --- | --- | --- |
| Mistral 7B Instruct | 3,0 bpw | 13.33 | 13.43 | 13.41 | 13.37 |
| Mixtral 8x7B | 5,0 bpw | 10.02 | 10.16 | 10.15 | 10.04 |
| Llama2 7B | 4,0 bpw | 11.43 | 11.92 | 11.74 | 11.60 |
| Llama2 7B | FP16 | 10.91 | 11.24 | 11.16 | 11.05 |

tl;dr dokumentu: „Q4 is, perhaps suprisingly, more accurate than FP8” i „Any loss of performance from Q4 on HumanEval is within the margin of error” (testy HumanEval sprzed rotacji).

**Koszty i ograniczenia.** Bufor FP16 jednej warstwy (w trybie stronicowanym: całej puli jednej warstwy) zostaje, więc oszczędność dotyczy pozostałych L−1 warstw. Każdy krok dekwantyzuje całą przeszłość każdej warstwy. Rotacja to stała macierz bez losowych znaków, liczona w FP16.

**Jak przenieść do innych silników.** Grupowa kwantyzacja KV ze skalą na 32 elementy i tania rotacja Hadamarda przed kwantyzacją: motylek w rejestrach/warpie, bez macierzy w pamięci. Dekwantyzować tuż przed attention, żeby dane zostały w cache.

**Przydatność dla unpolar.** Częściowa. llama.cpp b12110 ma już ten mechanizm: przy kwantyzowanym `type_k`/`type_v` i wymiarze głowy podzielnym przez 64 `llama_kv_cache` tworzy macierze Walsha–Hadamarda i obraca K/V (`attn_rot_k`, `attn_rot_v`, wyłączane `LLAMA_ATTN_ROT_DISABLE`), a dla kwantyzowanego V sam włącza flash attention. Do zrobienia jest więc konfiguracja, nie port. Zysk jest mały, bo KV cache unpolar to 12,6 MB (tylko 6 warstw attention):

- q8_0 (8,5 bitu zamiast 16) daje ok. 6 MB przy `n_ctx` 1024;
- przy `n_ctx` 2048 (25,2 MB) daje ok. 11,8 MB, czyli więcej niż 8,94 MB brakujące w przypadku iPada (wniosek z M24 i M26-7);
- dryf odczytów musi zostać w granicy 0,01 (dziś różnica między platformami zużywa 9,675e-03).

Kroki:

1. Ustawić `type_k = type_v = q8_0` w `BasalRuntime`.
2. Zmierzyć na iPadzie i iPhonie przy `n_ctx` 1024 i 2048: pik `phys_footprint`, ms na element (flash attention na CPU zmienia ścieżkę attention) i maksymalną różnicę odczytów względem FP16.

### T12. KV cache FP8 E5M2 przez obcięcie młodszego bajtu FP16

![T12: KV cache FP8 E5M2 przez obcięcie młodszego bajtu FP16](turboderp-org--exllamav2/t12.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`2766cceab7f1`](https://github.com/turboderp-org/exllamav2/commit/2766cceab7f1da492fffac37ee2fbec9daeaf4bb) cache 8-bitowy E4M3 z konwersją całego cache, [`1ad17785c6b9`](https://github.com/turboderp-org/exllamav2/commit/1ad17785c6b93ca422d12fc206cf669c62996fae) klasy cache i 512 wątków, [`3d2592b4a3ba`](https://github.com/turboderp-org/exllamav2/commit/3d2592b4a3bad4a47cbafe185cc0deb1aae62e51) domyślnie z powrotem FP16, [`e9c0cd8145ac`](https://github.com/turboderp-org/exllamav2/commit/e9c0cd8145aca04dc2928ac3f3c3875d8bc33e82) E5M2 przez obcięcie bajtu, [`bf8aa1d612bf`](https://github.com/turboderp-org/exllamav2/commit/bf8aa1d612bf61c79056272e9dad27ca6d944c5c) konwersja tylko dotkniętych pozycji |
| PR | [#112](https://github.com/turboderp-org/exllamav2/pull/112) |
| unpolar | **brak**: FP8 bez skal przegrywa z Q4 w tabeli samego ExLlamaV2; llama.cpp ma q8_0 i q4_0 ze skalami |

**Problem.** W październiku 2023 KV cache FP16 ograniczał długość kontekstu na kartach 24 GB.

**Mechanizm.**

1. [#112](https://github.com/turboderp-org/exllamav2/pull/112) (kontrybutor zewnętrzny): cache w `uint8`, konwersja E4M3 przez `__nv_cvt_halfraw_to_fp8`; przed attention cała warstwa była konwertowana do tymczasowego FP16, a po attention cała z powrotem.
2. [`e9c0cd8145ac`](https://github.com/turboderp-org/exllamav2/commit/e9c0cd8145aca04dc2928ac3f3c3875d8bc33e82): E5M2 to górny bajt FP16, więc kompresja to obcięcie młodszego bajtu, a dekompresja dopisanie zera; 8 elementów na wątek (odczyt `int4`, zapis `int2`); znika wymóg CUDA 11.8. Komentarz w `cache.cu`: „over 80% of values in the cache tensors fall within the range of -1..1, where E5M2 produces about a 25% lower MSE”.
3. [`bf8aa1d612bf`](https://github.com/turboderp-org/exllamav2/commit/bf8aa1d612bf61c79056272e9dad27ca6d944c5c): konwersja tylko pozycji `[0, past_len)` do FP16 i z powrotem tylko nowych pozycji; jeden bufor FP16 na urządzenie.

**Efekt.** README ([`30ab940bd99a`](https://github.com/turboderp-org/exllamav2/commit/30ab940bd99ad5ea75e025916238c95271005e6b)): „Big VRAM savings for CodeLlama-13B, at least.” (bez liczb). Perplexity z [T11](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda): Llama2 7B 4,0 bpw 11.92 z FP8 wobec 11.43 z FP16 i 11.60 z Q4.

**Koszty i ograniczenia.** Obcięcie zaokrągla w stronę zera, bez skal; 2 bity mantysy. Dynamic generator odrzuca ten cache: „FP8 support not been adapted to the dynamic generator since it performs worse in every respect than Q4” (`doc/dynamic.md`).

**Jak przenieść do innych silników.** E5M2 przez obcięcie FP16 to najtańszy możliwy kod 8-bitowy, ale grupowa kwantyzacja całkowitoliczbowa ze skalą ([T11](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)) daje lepszą jakość przy podobnym rozmiarze.

**Przydatność dla unpolar.** Brak. Wybór typu KV w llama.cpp obejmuje q8_0 i q4_0 ze skalami i rotacją ([T11](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)); FP8 bez skal byłby gorszy przy tym samym rozmiarze.

### T13. Backendy attention: flash-attn, SDPA z maską lower-right, xformers, okno przesuwne i softcap

![T13: Backendy attention: flash-attn, SDPA z maską lower-right, xformers, okno przesuwne i softcap](turboderp-org--exllamav2/t13.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`6d576b3e562c`](https://github.com/turboderp-org/exllamav2/commit/6d576b3e562cd4fd9e0c77cb23adedc5ce94cf3b) podział `QAttn` na część przed attention i po niej, [`dbb0c7809ca9`](https://github.com/turboderp-org/exllamav2/commit/dbb0c7809ca9a837aad5f782578a08963fc618d6) autodetekcja flash-attn ≥ 2.2.1, [`6940f1f225b8`](https://github.com/turboderp-org/exllamav2/commit/6940f1f225b8184668c3b7cbcd1926c876e3f363) przy flash-attn kawałki ograniczone tylko `max_input_len`, [`cd754389a7e2`](https://github.com/turboderp-org/exllamav2/commit/cd754389a7e2c82d7ac81b2bef9b16fd9e17fe0f) SDPA z maską `causal_lower_right`, [`fceb4fd13ef9`](https://github.com/turboderp-org/exllamav2/commit/fceb4fd13ef9cb0ea32c11675be4bad3f539af0a), [`067fb9d09d5e`](https://github.com/turboderp-org/exllamav2/commit/067fb9d09d5e8172ee6f4c2d4c77e39d4417ee38) xformers, [`66c4a9c8498c`](https://github.com/turboderp-org/exllamav2/commit/66c4a9c8498ce5d292aaff91fd885eaa10c7e3f5) okno przesuwne przez `window_size`, [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc) softcap przez flash-attn, [`ca9aecff6ee1`](https://github.com/turboderp-org/exllamav2/commit/ca9aecff6ee1880c538a2c5c4b285e7225c6632d) merge z [`66c4a9c8498c`](https://github.com/turboderp-org/exllamav2/commit/66c4a9c8498ce5d292aaff91fd885eaa10c7e3f5) i [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc) |
| PR | [#452](https://github.com/turboderp-org/exllamav2/pull/452) |
| unpolar | **brak**: flash-attn i xformers to CUDA, SDPA to PyTorch; llama.cpp ma własny flash attention na CPU i Metal |

**Problem.** Attention liczone mnożeniem macierzy materializuje macierz wag `(past + q) × q`, co ogranicza długość kawałków prefillu i zużywa pamięć. Różne GPU i modele potrzebują różnych implementacji.

**Mechanizm.**

1. [`6d576b3e562c`](https://github.com/turboderp-org/exllamav2/commit/6d576b3e562cd4fd9e0c77cb23adedc5ce94cf3b) podzielił fused attention w C++ na `q_attn_forward_1` (norma, QKV, RoPE) i `q_attn_forward_2` (`o_proj`, residual), a samą attention przeniósł do Pythona. Dzięki temu backendy są wymienne.
2. Kolejność w HEAD: flash-attn (gdy attention jest przyczynowa), potem xformers, potem `_attn_torch`, czyli SDPA albo matmul. Każda maska wejścia (padding) wyłącza flash-attn.
3. Flash-attn ([`dbb0c7809ca9`](https://github.com/turboderp-org/exllamav2/commit/dbb0c7809ca9a837aad5f782578a08963fc618d6)) zmniejsza szacowany scratch attention (komentarz: „based on supposed memory savings listed in flash-attn repo + some fudging”), a od [`6940f1f225b8`](https://github.com/turboderp-org/exllamav2/commit/6940f1f225b8184668c3b7cbcd1926c876e3f363) kawałki prefillu ogranicza tylko `max_input_len`.
4. SDPA ([`cd754389a7e2`](https://github.com/turboderp-org/exllamav2/commit/cd754389a7e2c82d7ac81b2bef9b16fd9e17fe0f)): od torch 2.3 maska `causal_lower_right` jest poprawna przy `q_len < k_len` (kawałek promptu albo decode na cache). Na ROCm można wyłączyć (`EXLLAMA_NO_SDPA`, „seems to be unreliable on ROCm (?)”).
5. xformers ([#452](https://github.com/turboderp-org/exllamav2/pull/452)) dla GPU sprzed Ampere: „could be beneficial if your device's architecture is less than <sm_80 [...] xformer does not expand the kv automatically, we need to do it manually, and the martix operation make this implemention much slower”.
6. Okno przesuwne i softcap przez flash-attn ([`66c4a9c8498c`](https://github.com/turboderp-org/exllamav2/commit/66c4a9c8498ce5d292aaff91fd885eaa10c7e3f5), [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc)): Gemma2 nie musi już używać eager attention (wcześniej wymuszone przez „Insist on eager attn for Gemma2”).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Flash-attn 2 wymaga NVIDIA od Ampere i kruchych kół. SDPA i xformers rozwijają głowy KV dla GQA (`repeat_kv`). Okno przesuwne nie skraca cache (strony trzymają cały kontekst).

**Jak przenieść do innych silników.** Oddzielić projekcje i RoPE od rdzenia attention, żeby rdzeń był wymienny; wybierać backend według możliwości GPU, obecności maski i wymagań modelu (okno, softcap).

**Przydatność dla unpolar.** Brak. Wszystkie backendy działają na GPU przez PyTorch. llama.cpp ma własny flash attention na CPU i Metal, a `qwen35` ma tylko 6 warstw pełnej attention, bez okna przesuwnego i softcap.

### T14. Speculative decoding z draft model i z n-gramów

![T14: Speculative decoding z draft model i z n-gramów](turboderp-org--exllamav2/t14.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`10899838ea81`](https://github.com/turboderp-org/exllamav2/commit/10899838ea81d3487a5f1ed5958b7d50ac4f2f34) generator z draft model, [`90d29b0fb182`](https://github.com/turboderp-org/exllamav2/commit/90d29b0fb182112305db0653b1707c58b3713dd3) dostosowanie do nowego samplera, [`723bce44d0a3`](https://github.com/turboderp-org/exllamav2/commit/723bce44d0a3e23c48ee541eb83ca37c00c80948) przeniesienie do streaming generatora, [`0716deafba0b`](https://github.com/turboderp-org/exllamav2/commit/0716deafba0b0e069e78c0fc096c5231b6bf8381) n-gram decoding, [`7019a1b6b3b6`](https://github.com/turboderp-org/exllamav2/commit/7019a1b6b3b65f8c16dcc33dd10a5d619eafc156) poprawka przepełnienia kontekstu, [`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0) batchowany draft w dynamic generatorze |
| PR | [#75](https://github.com/turboderp-org/exllamav2/pull/75) |
| unpolar | **brak**: unpolar nic nie generuje |

**Problem.** Decode przy batch 1 jest ograniczony przepustowością pamięci, więc weryfikacja kilku tokenów kosztuje prawie tyle samo co jednego.

**Mechanizm.**

1. Draft model ([`10899838ea81`](https://github.com/turboderp-org/exllamav2/commit/10899838ea81d3487a5f1ed5958b7d50ac4f2f34)): mały model zachłannie proponuje do 5 tokenów i przerywa, gdy jego prawdopodobieństwo spada poniżej progu (0,15; w streaming generatorze 0,25). Duży model liczy wszystkie w jednym forward; tokeny są akceptowane, dopóki token wylosowany z rozkładu dużego modelu równa się zaproponowanemu, a oba cache cofa się o odrzucone pozycje. Interpretacja: przy zachłannym drafcie ta reguła jest dokładnie regułą speculative sampling, więc rozkład wyjścia się nie zmienia.
2. N-gramy ([`0716deafba0b`](https://github.com/turboderp-org/exllamav2/commit/0716deafba0b0e069e78c0fc096c5231b6bf8381)): `NgramCache` mapuje sufiksy kontekstu długości 1–5 na liczniki następnego tokenu; najdłuższy pasujący sufiks z licznikiem ≥ progu daje propozycję. Tabelę można wstępnie wypełnić zewnętrznym tekstem (`ngram_preload`).
3. Dynamic generator ([`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0)): draft dla wszystkich jobów naraz, `num_draft_tokens` (domyślnie 4) kroków batchowych, draft cache dzieli tablicę stron z głównym; n-gramy jako drzewo `NGramTrie` na job.

**Efekt.** Commity, README i dokumentacja nie podają pomiarów; przykłady drukują t/s i skuteczność tylko w czasie działania. Ocena autora w `examples/dynamic_gen.py`: „N-gram or draft model speculative decoding. Largely detrimental to performance at higher batch sizes.”

**Koszty i ograniczenia.** Drugi model i drugi cache z tym samym słownikiem. Przy większym batchu weryfikacja mnoży liczbę tokenów decode i przestaje być darmowa. N-gramy działają tylko przy powtarzalnym tekście (kod, cytowanie promptu).

**Jak przenieść do innych silników.** Dla lokalnych silników batch 1: draft zachłanny z progiem prawdopodobieństwa i akceptacja przez porównanie z próbką dużego modelu. W serwerach wyłączać przy dużym batchu.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden forward po prompcie i softmax po logitach kodów opcji; nic nie jest generowane.

### T15. Tensor parallelism z kolektywami przez pinned pamięć hosta

![T15: Tensor parallelism z kolektywami przez pinned pamięć hosta](turboderp-org--exllamav2/t15.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`3f80e1249622`](https://github.com/turboderp-org/exllamav2/commit/3f80e1249622465fa5e80ab6042da1558ddc009d) `TPContext`, broadcast i gather przez hosta, [`9b2186e86b40`](https://github.com/turboderp-org/exllamav2/commit/9b2186e86b40d69a557b9186eb0915df17f0a03d) podział kolumnowy warstw liniowych, [`c26c832b3506`](https://github.com/turboderp-org/exllamav2/commit/c26c832b35065a6f8c10183a91474e788ba87c63) MLP, [`f6331e0642ac`](https://github.com/turboderp-org/exllamav2/commit/f6331e0642acb86c80ce82a6eabe0f89583c582a) attention po głowach, [`dc50e2a90495`](https://github.com/turboderp-org/exllamav2/commit/dc50e2a90495e9d1f28c7f7aa9778a7d0075a46c) cache po głowach KV, [`68d3771f000a`](https://github.com/turboderp-org/exllamav2/commit/68d3771f000a37373363fa41afa3d5daa124402b) embedding na CPU, [`5f61e0998a2a`](https://github.com/turboderp-org/exllamav2/commit/5f61e0998a2a1f7bffd0cabd1e7e447f9e3c1001) RMSNorm powielony, [`509ed5b040f7`](https://github.com/turboderp-org/exllamav2/commit/509ed5b040f766321579b874004831352f18d7ef) loader, [`652a03b0c865`](https://github.com/turboderp-org/exllamav2/commit/652a03b0c8650dcc3b5464979ac0d5acf0710943) forward, [`b30f796690a9`](https://github.com/turboderp-org/exllamav2/commit/b30f796690a958ac0a854db5f823a5376b2f6f9e) attention bez stronicowania, [`666e9aa892b9`](https://github.com/turboderp-org/exllamav2/commit/666e9aa892b9069e10cfd18457d6c1883817a07f) allgather, [`c9e471a1bf15`](https://github.com/turboderp-org/exllamav2/commit/c9e471a1bf15bfd4115692ae7a6ef400a95c5885), [`3bd50d85bf49`](https://github.com/turboderp-org/exllamav2/commit/3bd50d85bf49f2ebbc187002139078cfeb0af5aa), [`c86ca3316653`](https://github.com/turboderp-org/exllamav2/commit/c86ca3316653608ba7d8bc95282b327dd9f6f63d), [`b418950df416`](https://github.com/turboderp-org/exllamav2/commit/b418950df416653ba556a3908ff6b60bd54aceea), [`f686e87f98cb`](https://github.com/turboderp-org/exllamav2/commit/f686e87f98cb54d5d4836901f04c2c568d0ef1b3), [`c185d3fc68b1`](https://github.com/turboderp-org/exllamav2/commit/c185d3fc68b1dd4af28344baf98adb3dafc87d25) funkcje C++ na cały blok, [`9adf7bf7c417`](https://github.com/turboderp-org/exllamav2/commit/9adf7bf7c417b6820b799ed2e537dd1f38f77e4f) uchwyt cuBLAS per urządzenie, [`bef04b9b3079`](https://github.com/turboderp-org/exllamav2/commit/bef04b9b30791858de4d3915acd3381fef9ca52b) ścieżka zapasowa bez cache, [`4112225e804d`](https://github.com/turboderp-org/exllamav2/commit/4112225e804d84ee956d32d26fe7abeeff610806) statyczny scratch dla warstw TP, [`2175f67606fc`](https://github.com/turboderp-org/exllamav2/commit/2175f67606fcc6bd8c8bdfba2943f675ff211cb9) trzeci bufor przeciw wyścigowi, [`c9a5ac6e9975`](https://github.com/turboderp-org/exllamav2/commit/c9a5ac6e997573c9dca0974d70b7a298a56ab91e) dwa bufory pinned, [`65b9e17c4f72`](https://github.com/turboderp-org/exllamav2/commit/65b9e17c4f72abee5ee3b0973b2e6f5222dc4a7e) kernel-bariera, [`96ebec1d8bb7`](https://github.com/turboderp-org/exllamav2/commit/96ebec1d8bb762543ecb98168aa4811c437e78db) powrót do eventów, [`507ce60d7ae8`](https://github.com/turboderp-org/exllamav2/commit/507ce60d7ae846fb3ffebbcf43157f3a28380e18) `cudaEventDisableTiming`, [`56e423b22234`](https://github.com/turboderp-org/exllamav2/commit/56e423b22234ab595d69ee53ea62138be60a9b8a) wątek na GPU (wyłączony), [`f17feb8345d5`](https://github.com/turboderp-org/exllamav2/commit/f17feb8345d59e0b58981a5ad6310746d7ad2883) row split z all-reduce (wyłączony), [`c19e9f200202`](https://github.com/turboderp-org/exllamav2/commit/c19e9f200202f5ba4ffe05a5a37d8cd7ae593adc) balansowanie podziału, [`15d39896f41d`](https://github.com/turboderp-org/exllamav2/commit/15d39896f41de4a3484497440793e4074bf97821) Q-cache w TP i rozmiar cache w balansie |
| PR | Brak. |
| unpolar | **brak**: jedno urządzenie, brak wielu GPU |

**Problem.** Podział warstw między GPU (pipeline, [T27](#t27-automatyczny-podział-warstw-między-gpu-przez-próbne-ładowanie)) daje pamięć, ale nie szybkość: przy batch 1 pracuje jedno GPU naraz. Konsumenckie płyty często nie mają P2P ani NVLink, więc NCCL bywa niedostępne albo wolne.

**Mechanizm.**

1. Podział (HEAD `tensor_p.py`): wszystkie warstwy liniowe EXL2 dzielone kolumnowo. Q dzielone po głowach Q, K/V po głowach KV (cache też, `ExLlamaV2Cache_TP`), `gate`/`up` po wymiarze pośrednim w jednostkach 128, `down` i `o_proj` po wymiarze hidden w jednostkach 32, `lm_head` po słowniku. RMSNorm liczy każde GPU na pełnym stanie, embedding zostaje na CPU.
2. Kolektywy bez NCCL: broadcast to kopia D2H do pinned bufora hosta i H2D do każdego GPU; gather to `cudaMemcpy2DAsync` wycinka kolumn każdego GPU wprost na jego miejsce w buforze hosta. Allgather to gather i broadcast w jednym wywołaniu ([`666e9aa892b9`](https://github.com/turboderp-org/exllamav2/commit/666e9aa892b9069e10cfd18457d6c1883817a07f)). Residual między blokami zostaje w pamięci hosta.
3. Każdy blok: broadcast (bufor 0) → lokalne obliczenia → allgather (bufor 1) → lokalny GEMM i residual → gather (bufor 0). Dwa bufory pinned ([`c9a5ac6e9975`](https://github.com/turboderp-org/exllamav2/commit/c9a5ac6e997573c9dca0974d70b7a298a56ab91e)) usuwają hazard zapisu po odczycie bez dodatkowej bariery (interpretacja).
4. Synchronizacja: N × `cudaEventRecord` i N × (N − 1) `cudaStreamWaitEvent`, z eventami bez pomiaru czasu ([`507ce60d7ae8`](https://github.com/turboderp-org/exllamav2/commit/507ce60d7ae846fb3ffebbcf43157f3a28380e18), „for faster sync”). Kernel-bariera spin-wait na zmapowanej pamięci hosta ([`65b9e17c4f72`](https://github.com/turboderp-org/exllamav2/commit/65b9e17c4f72abee5ee3b0973b2e6f5222dc4a7e)) wycofano po dniu: „Revert to event sync (barrier kernel is unstable)” ([`96ebec1d8bb7`](https://github.com/turboderp-org/exllamav2/commit/96ebec1d8bb762543ecb98168aa4811c437e78db)).
5. Cały blok attention i MLP jest jedną funkcją C++ (`tp_attn_forward_paged_`, `tp_mlp_forward_`), z flash-attn wołanym z C++. Scratch jest statyczny i wspólny dla warstw ([`4112225e804d`](https://github.com/turboderp-org/exllamav2/commit/4112225e804d84ee956d32d26fe7abeeff610806)). CUDA graphs są w TP wyłączone.
6. Balansowanie ([`c19e9f200202`](https://github.com/turboderp-org/exllamav2/commit/c19e9f200202f5ba4ffe05a5a37d8cd7ae593adc), [`15d39896f41d`](https://github.com/turboderp-org/exllamav2/commit/15d39896f41de4a3484497440793e4074bf97821)): najpierw głowy KV według wolnej VRAM, potem odjęcie udziału KV cache (bajty na element zależne od typu cache) i wag attention, a resztę (MLP, słownik) dzieli się z minimalnymi kawałkami, więc małe GPU może nie dostać nic.

**Efekt.** Commity, README i przykłady nie podają pomiarów TP. [`f17feb8345d5`](https://github.com/turboderp-org/exllamav2/commit/f17feb8345d59e0b58981a5ad6310746d7ad2883) opisuje row split z all-reduce jako „not faster”.

**Koszty i ograniczenia.** Każdy kolektyw przechodzi PCIe dwa razy; allgather MLP przesyła pełną szerokość pośrednią do każdego GPU. RMSNorm liczony nadmiarowo. Każda bariera czeka na najwolniejsze GPU, a podział balansuje pamięć, nie czas.

**Jak przenieść do innych silników.** Dla lokalnych silników na kartach bez P2P: kolektywy przez pinned pamięć hosta z `cudaMemcpy2DAsync`, podział kolumnowy (allgather zamiast all-reduce), synchronizacja eventami bez pomiaru czasu i całe bloki w C++, żeby Python nie iterował po urządzeniach.

**Przydatność dla unpolar.** Brak. unpolar działa na jednym urządzeniu, a na iOS na CPU.

### T16. Permutacja wejścia down_proj wpisana w kolumny gate i up

![T16: Permutacja wejścia down_proj wpisana w kolumny gate i up](turboderp-org--exllamav2/t16.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`b120d89b6ac7`](https://github.com/turboderp-org/exllamav2/commit/b120d89b6ac760fb5d7468931bafce3e6ee5aed1) wprowadzenie, [`d3fe9f25d2f1`](https://github.com/turboderp-org/exllamav2/commit/d3fe9f25d2f1955a19b5f3015d50e5872a55cf1e) przestawianie na CPU w C++ przy ładowaniu |
| PR | Brak. |
| unpolar | **brak**: GGUF Q8_0 nie ma permutacji act-order, aktywacje i tak są czytane po kolei |

**Problem.** Macierz EXL2 z act-order wymaga zbierania aktywacji przez `q_perm` (`a_ptr[b_q_perm[offset_k + t]]`), czyli pośredniego odczytu przy każdym ładowaniu kafla.

**Mechanizm.** `down_proj` ładuje się pierwsza z `unmap = True`: jej permutacja wejścia jest usuwana i zwracana. `gate_proj` i `up_proj` ładują się z `output_map` równym tej permutacji: ich kolumny `q_weight` i spakowane 4-bitowe kolumny `q_scale` są przestawiane. `act(gate) · up` wychodzi wtedy od razu w kolejności, której oczekuje `down_proj`, a kernel idzie gałęzią `b_q_perm == NULL`. [`d3fe9f25d2f1`](https://github.com/turboderp-org/exllamav2/commit/d3fe9f25d2f1955a19b5f3015d50e5872a55cf1e) przeniósł przestawianie na CPU (`tensor_remap`, `tensor_remap_4bit`), bo przestawianie na GPU tworzyło tymczasowe kopie w VRAM. Mechanizm jest też warunkiem row split w TP (asercja „Tensor not prepared for row split”).

**Efekt.** Commit nie podaje pomiarów. README zmieniono 73 s później ([`373bcc187e59`](https://github.com/turboderp-org/exllamav2/commit/373bcc187e59fffb0ae97dd7cf812306a43cea96), rodzicem jest [`b120d89b6ac7`](https://github.com/turboderp-org/exllamav2/commit/b120d89b6ac760fb5d7468931bafce3e6ee5aed1)); zmieniły się tylko wiersze EXL2 (3090Ti / 4090): Llama2 7B 3,0 bpw 214 / 252 → 217 / 257, 4,0 bpw 184 / 210 → 185 / 211, TinyLlama 3,0 bpw 650 / 761 → 656 / 770. Interpretacja: od +0,3% do +2%, przypisane tej zmianie na podstawie kolejności commitów (pozostałe commity od poprzedniej tabeli dotyczą tylko TP).

**Koszty i ograniczenia.** Praca przy ładowaniu (rozpakowanie i ponowne spakowanie 4-bitowych skal na CPU). Działa tylko dla osobnych tensorów `gate`, `up`, `down`.

**Jak przenieść do innych silników.** Gdy warstwa B wymaga permutacji wejścia, a jej wejście jest wyjściem warstwy A, permutację można wpisać w kolumny A (i każdą operację elementową między nimi) raz przy ładowaniu.

**Przydatność dla unpolar.** Brak. Wagi Q8_0 w GGUF nie mają permutacji act-order, więc nie ma czego usuwać.

### T17. Częściowo sfuzowane MoE MLP z wagami routingu w kernelu GEMM

![T17: Częściowo sfuzowane MoE MLP z wagami routingu w kernelu GEMM](turboderp-org--exllamav2/t17.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`620a6ecfdbb5`](https://github.com/turboderp-org/exllamav2/commit/620a6ecfdbb515248bc6bd25a0f98a989b43aeb8) sfuzowane MoE MLP i kernel softmax + top-k dla 8 ekspertów, [`3c6ee1bb612a`](https://github.com/turboderp-org/exllamav2/commit/3c6ee1bb612a2716de3252be5f8bbeba11388409) merge z [`620a6ecfdbb5`](https://github.com/turboderp-org/exllamav2/commit/620a6ecfdbb515248bc6bd25a0f98a989b43aeb8), [`a77a051025f0`](https://github.com/turboderp-org/exllamav2/commit/a77a051025f0950f5071a91c9570b5594ae02702) 4 ekspertów, [`ad67790e732f`](https://github.com/turboderp-org/exllamav2/commit/ad67790e732f954c32743b33ae83d38471a13033) 16 ekspertów |
| PR | [#228](https://github.com/turboderp-org/exllamav2/pull/228) |
| unpolar | **brak**: `qwen35` 0.8B nie jest modelem MoE |

**Problem.** Mixtral przy decode wybiera 2 z 8 ekspertów na token. Zbieranie tokenów dla ekspertów, synchronizacja hosta i dynamiczne kształty kosztowały więcej niż same GEMV (commit „Preliminary support for Mixtral (still slow)”).

**Mechanizm.** Dla co najwyżej 4 wierszy (`MAX_Q_GEMM_WEIGHTS`):

1. Logity routera jednym `cublasHgemm`.
2. Jeden kernel na wiersz (wątek na token) robi softmax, top-k przez eliminację najmniejszych i renormalizację. Wynik to gęsta macierz wag routingu z zerami dla niewybranych ekspertów. Komentarz w kodzie: „This is awful but surely faster than synchronizing or launching more kernels (??)”.
3. Dla każdego eksperta kernele `w1`/`w3` czytają do 4 wag routingu i kończą się od razu, gdy wszystkie są zerem; aktywacja pomija wiersze z wagą zero.
4. `w2` mnoży wynik przez wagę routingu i dodaje przez `atomicAdd` wprost do residual.

Dla 4, 8 i 16 ekspertów nie ma synchronizacji hosta ani scatter/gather. Późniejsza ścieżka dla 128 ekspertów (Qwen3MoE) kopiuje wagi routingu na hosta i woła `cudaStreamSynchronize`, żeby uruchomić tylko wybrane eksperty; komentarz w HEAD: „This is not optimal but the kernel launch overhead is very severe otherwise. Really needs a graph”. Większe batche idą ścieżką PyTorch.

**Efekt.** Commity i [#228](https://github.com/turboderp-org/exllamav2/pull/228) nie podają pomiarów.

**Koszty i ograniczenia.** Uruchamia `3 · liczba_ekspertów + 1` kerneli na warstwę niezależnie od top-k. Prefill i LoRA idą wolniejszą ścieżką. Liczba ekspertów musi być jedną z obsługiwanych (4, 8, 16, później 128).

**Jak przenieść do innych silników.** Przy decode MoE uruchamiać kernele wszystkich ekspertów z wczesnym wyjściem przy zerowej wadze routingu, a mnożenie przez wagę i dodanie do residual wpisać w epilog ostatniego GEMM. To zastępuje synchronizację i dynamiczne kształty stałą liczbą krótkich kerneli.

**Przydatność dla unpolar.** Brak. `qwen35` 0.8B to model gęsty.

### T18. Softmax AVX2 z wielomianowym exp i wyborem ISA w runtime

![T18: Softmax AVX2 z wielomianowym exp i wyborem ISA w runtime](turboderp-org--exllamav2/t18.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`d8da2a6d77f3`](https://github.com/turboderp-org/exllamav2/commit/d8da2a6d77f321560fc925d922acc8f89ae83e51) profiler etapów samplingu, [`789d916df6a5`](https://github.com/turboderp-org/exllamav2/commit/789d916df6a5657f27a07a2a53e31c31714d0463) softmax AVX2, [`ef161116dd32`](https://github.com/turboderp-org/exllamav2/commit/ef161116dd32c5e92d52126d67f84a32d3523ddc) włączenie, [`d9cc1b850c37`](https://github.com/turboderp-org/exllamav2/commit/d9cc1b850c370aa0ae471b1cf86d96f8951cc3c7) wykrywanie AVX2 w runtime, [`dd540ec13aa0`](https://github.com/turboderp-org/exllamav2/commit/dd540ec13aa0d66a9c0e00cf4a6a1dec729f2528) atrybuty `target` i `target_clones` zamiast globalnego `-mavx2`, [`67c270c72425`](https://github.com/turboderp-org/exllamav2/commit/67c270c7242515c753ceb36059d8535fe799f982) szybsze przybliżenie `exp`, [`ec804a0291c1`](https://github.com/turboderp-org/exllamav2/commit/ec804a0291c162d6cb8cbbc48cc16d6cef39a328) pętla bez mnożenia przez 1/T przy T = 1, [`cf864726c4fa`](https://github.com/turboderp-org/exllamav2/commit/cf864726c4fa4a58339da6d78e37a8d8bca5d32e) `-Ofast` w buildzie JIT, [`fb5000ac6250`](https://github.com/turboderp-org/exllamav2/commit/fb5000ac6250533be44a0870e4b2ed1040f1ac44), [`b010cb950f26`](https://github.com/turboderp-org/exllamav2/commit/b010cb950f26a1979fb178fb74034f5b8cab0ce8) build bez AVX2 i na aarch64 |
| PR | [#403](https://github.com/turboderp-org/exllamav2/pull/403) (merge z [`dd540ec13aa0`](https://github.com/turboderp-org/exllamav2/commit/dd540ec13aa0d66a9c0e00cf4a6a1dec729f2528)) |
| unpolar | **brak**: unpolar liczy softmax tylko po logitach kodów opcji; ggml ma własne `exp` na NEON |

**Problem.** Sampling działa na CPU po każdym kroku, na wektorze długości słownika (32k–256k). README: „speeds will vary across GPUs, with slow CPUs still being a potential bottleneck”. Skalarny `expf` po całym słowniku był największym etapem.

**Mechanizm.**

1. [`789d916df6a5`](https://github.com/turboderp-org/exllamav2/commit/789d916df6a5657f27a07a2a53e31c31714d0463) dodał `avx_mathfun.h` (port `sse_mathfun.h`, wielomiany Cephes) i softmax: skalarny przebieg z filtrem, maksimum i jego indeksem; przebieg AVX2 po 8 floatów `exp256_ps((l − max) · 1/T)` z 8 akumulatorami sumy; przebieg normalizacji. Wariant z wykładnikiem 2 obsługuje smoothing factor ([T19](#t19-sampler-bez-pełnego-sortowania-kopiec-odcięcie-małych-prawdopodobieństw-i-szybkie-ścieżki)).
2. `exp256_ps` w HEAD ([`67c270c72425`](https://github.com/turboderp-org/exllamav2/commit/67c270c7242515c753ceb36059d8535fe799f982)): `exp(x) = 2^n · exp(r)`, `n = round(x · log2 e)`, `r = x − n · ln 2` z jedną stałą ln 2 zamiast dwóch (Cody–Waite), wielomian stopnia 7 w schemacie Hornera, `2^n` przez wpisanie `n + 127` w pole wykładnika; górny clamp usunięty, bo wejście jest zawsze ≤ 0. Komentarz: „This modified code is not thoroughly tested!”.
3. Przenośność ([`d9cc1b850c37`](https://github.com/turboderp-org/exllamav2/commit/d9cc1b850c370aa0ae471b1cf86d96f8951cc3c7), [`dd540ec13aa0`](https://github.com/turboderp-org/exllamav2/commit/dd540ec13aa0d66a9c0e00cf4a6a1dec729f2528)): `__builtin_cpu_supports("avx2")` (Linux) albo `__cpuidex` (Windows) wybiera `softmax_cpu_avx2` lub skalarny `softmax_cpu_nonavx2`. Ręczny kod AVX2 ma `__attribute__((target("avx2")))`, a reszta samplera `target_clones("avx2", "default")`, więc jedna binarka działa na CPU bez AVX2. Ścieżki NEON nie ma; na aarch64 zostaje skalarny softmax ([`b010cb950f26`](https://github.com/turboderp-org/exllamav2/commit/b010cb950f26a1979fb178fb74034f5b8cab0ce8): „aarch64-linux apparently has no mm_malloc, but it would only be needed for AVX2 anyway”).
4. [`cf864726c4fa`](https://github.com/turboderp-org/exllamav2/commit/cf864726c4fa4a58339da6d78e37a8d8bca5d32e): `-Ofast` dla C++ w buildzie JIT (koła z `setup.py` dalej mają `-O3`).

**Efekt.** Commity nie podają pomiarów.

**Koszty i ograniczenia.** Jedna stała ln 2 zwiększa błąd względny dla dużych |x| (interpretacja z kodu); dotyczy tokenów o prawdopodobieństwie rzędu e^−40, więc nie zmienia wyniku samplingu. `-Ofast` zakłada brak nieskończoności, a sampler używa `-inf` w maskach; koła i build JIT liczą z różnymi flagami.

**Jak przenieść do innych silników.** Softmax po słowniku: maksimum i argmax w jednym przebiegu, `exp` wielomianowy na SIMD, wybór ISA w runtime przez `target_clones`, żeby jedna binarka działała wszędzie.

**Przydatność dla unpolar.** Brak. unpolar liczy softmax float32 tylko po logitach kilku kodów opcji, a pełny `soft_max` ggml ma własne `ggml_v_expf` na NEON.

### T19. Sampler bez pełnego sortowania: kopiec, odcięcie małych prawdopodobieństw i szybkie ścieżki

![T19: Sampler bez pełnego sortowania: kopiec, odcięcie małych prawdopodobieństw i szybkie ścieżki](turboderp-org--exllamav2/t19.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`dcd1791313d4`](https://github.com/turboderp-org/exllamav2/commit/dcd1791313d46469d420a6dd133d68ef6dc69203) stabilny softmax i odcięcie prawdopodobieństw < 1e-8 przed sortowaniem, [`92a9828450ee`](https://github.com/turboderp-org/exllamav2/commit/92a9828450ee9351078d00f33c741b6b47967afc) top-k i top-p przez kopiec, [`28755f6704b9`](https://github.com/turboderp-org/exllamav2/commit/28755f6704b923a0691a8f04914a748d9f1a93de) pomijanie etapów bez efektu, [`f8a91c289b10`](https://github.com/turboderp-org/exllamav2/commit/f8a91c289b10131c1b7e60dcacc006d5086eb719) Mirostat bez `log2`, [`a3904e217042`](https://github.com/turboderp-org/exllamav2/commit/a3904e217042f437cf1f357a179ccab5b7cf4441) T < 0,01 jako top-k = 1, [`bf2710f008e0`](https://github.com/turboderp-org/exllamav2/commit/bf2710f008e08462d6ec43b266668fe546c2bed0) mniej narzutu Pythona przy batchu, [`480e706342d0`](https://github.com/turboderp-org/exllamav2/commit/480e706342d0e2ce36e0a148f9e870e227506c33) smoothing factor w przebiegu softmax, [`d7eddbaee07c`](https://github.com/turboderp-org/exllamav2/commit/d7eddbaee07c2bef110cd1f8d0934fbe31fb73e5) typical sampling po odcięciu, [`4dc5ad127b2a`](https://github.com/turboderp-org/exllamav2/commit/4dc5ad127b2a8afc47d9f95650310fb79b42a71c) argmax z softmaxu, [`3f805f511a87`](https://github.com/turboderp-org/exllamav2/commit/3f805f511a87eef0cd0caa076722b32f5e4a9890) bufory logitów bez pinned memory, [`1b580ce15f8a`](https://github.com/turboderp-org/exllamav2/commit/1b580ce15f8a83115cf31e3ea6deef5219e36d64) minimum kopca w zmiennej lokalnej, [`318435db8165`](https://github.com/turboderp-org/exllamav2/commit/318435db81650c2ca7a7b0f294ae72d1a55f9716) usunięcie zdublowanego odcięcia, [`3486f9eb71b4`](https://github.com/turboderp-org/exllamav2/commit/3486f9eb71b48ad229e77fe6310f60f252010bda) merge z [`318435db8165`](https://github.com/turboderp-org/exllamav2/commit/318435db81650c2ca7a7b0f294ae72d1a55f9716) |
| PR | Brak. |
| unpolar | **brak**: unpolar nie sampluje |

**Problem.** Top-k i top-p sortowały cały słownik na każdym kroku, a przy niskiej temperaturze prawie cały słownik ma prawdopodobieństwo zero.

**Mechanizm.**

1. Odcięcie ([`dcd1791313d4`](https://github.com/turboderp-org/exllamav2/commit/dcd1791313d46469d420a6dd133d68ef6dc69203)): `pre_sort_descending` przesuwa prawdopodobieństwa ≥ 1e-8 na początek tablicy, a częściowy quicksort sortuje tylko je (komentarz: „Discard tiny probabilities, improves performance when temperature is very low”).
2. Kopiec ([`92a9828450ee`](https://github.com/turboderp-org/exllamav2/commit/92a9828450ee9351078d00f33c741b6b47967afc)): top-k dla k ≤ 500 przez min-kopiec (O(V log k), zwykle jedno porównanie na token), dla większych dalej quicksort („For larger values, quicksort is still faster”); top-p jednym przebiegiem z kopcem, pomijając p < 1e-6.
3. Szybkie ścieżki: etapy bez efektu (top-k ≥ V, top-p = 1) są pomijane razem z normalizacją ([`28755f6704b9`](https://github.com/turboderp-org/exllamav2/commit/28755f6704b923a0691a8f04914a748d9f1a93de)); T < 0,01 zamienia się w top-k = 1 ([`a3904e217042`](https://github.com/turboderp-org/exllamav2/commit/a3904e217042f437cf1f357a179ccab5b7cf4441)); softmax zwraca indeks maksimum, więc top-k = 1 to zamiana O(1) ([`4dc5ad127b2a`](https://github.com/turboderp-org/exllamav2/commit/4dc5ad127b2a8afc47d9f95650310fb79b42a71c)); smoothing factor liczony w tym samym przebiegu co softmax ([`480e706342d0`](https://github.com/turboderp-org/exllamav2/commit/480e706342d0e2ce36e0a148f9e870e227506c33)); Mirostat porównuje prawdopodobieństwo z `2^−μ` zamiast liczyć `log2` ([`f8a91c289b10`](https://github.com/turboderp-org/exllamav2/commit/f8a91c289b10131c1b7e60dcacc006d5086eb719)).
4. Python: bez `clone()`, maska przez `memset` w C++, `token_bias` dodawany w C++ ([`bf2710f008e0`](https://github.com/turboderp-org/exllamav2/commit/bf2710f008e08462d6ec43b266668fe546c2bed0)).

**Efekt.** Commity nie podają pomiarów. [`3f805f511a87`](https://github.com/turboderp-org/exllamav2/commit/3f805f511a87eef0cd0caa076722b32f5e4a9890): „pinning doesn't improve performance and is potentially problematic”.

**Koszty i ograniczenia.** Prawdopodobieństwa poniżej 1e-8 nie biorą udziału w sortowaniu i typical sampling. Próg 500 dla kopca nie ma pomiaru w commicie. Top-p odrzuca token przekraczający próg (surowiej niż Hugging Face).

**Jak przenieść do innych silników.** Przed sortowaniem odciąć zera (partycja O(V)), top-k przez kopiec, argmax przy okazji softmaxu i pomijanie etapów, które niczego nie obcinają.

**Przydatność dla unpolar.** Brak. unpolar nie losuje tokenów; czyta prawdopodobieństwa kodów opcji.

### T20. Ograniczone dekodowanie: filtry liczone w tle podczas forward i tańsze maski

![T20: Ograniczone dekodowanie: filtry liczone w tle podczas forward i tańsze maski](turboderp-org--exllamav2/t20.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`22d6823f98ef`](https://github.com/turboderp-org/exllamav2/commit/22d6823f98ef62a171493eaec1e6e33aa5e77aa9) lista stop tokenów konwertowana raz, [`0978ba5f860e`](https://github.com/turboderp-org/exllamav2/commit/0978ba5f860e7793ab29db60370c8ccee103720b) maska filtra tylko gdy potrzebna, `threading.local`, `py::list` bez kopii, [`547135cc43f4`](https://github.com/turboderp-org/exllamav2/commit/547135cc43f495490d92cb62cf9ec708bb84e527) pominięcie samplingu, gdy filtr dopuszcza jeden token, [`0d5c0bcc8dd3`](https://github.com/turboderp-org/exllamav2/commit/0d5c0bcc8dd303da3fd1505f03c80ed488ff026b) filtry w tle podczas forward, [`a372fe124194`](https://github.com/turboderp-org/exllamav2/commit/a372fe124194065d012351a43611204e71ccb533) mniej konwersji zbiorów, [`22cbff66cf62`](https://github.com/turboderp-org/exllamav2/commit/22cbff66cf625d710c926094d0eaa823c9c590d5) tryb maski logitów, [`acccc930cc71`](https://github.com/turboderp-org/exllamav2/commit/acccc930cc71f0b4065894f47631ca9c71a37b1f) bez `time.sleep(0)` |
| PR | Brak. |
| unpolar | **brak**: brak gramatyk i filtrów; wynik to rozkład po kodach opcji |

**Problem.** Filtry gramatyk (np. JSON) liczą dozwolone tokeny w Pythonie na CPU, a GPU w tym czasie czeka.

**Mechanizm.**

1. [`0d5c0bcc8dd3`](https://github.com/turboderp-org/exllamav2/commit/0d5c0bcc8dd303da3fd1505f03c80ed488ff026b): po `forward_chunk` (kernele są tylko zakolejkowane) generator uruchamia `f.background_next(pool)` dla każdego filtra w puli 16 wątków. Główny wątek czeka na kopię logitów, zwalniając GIL, a wątki filtrów liczą. Docstring: „Try to overlap filter evaluation with model forward pass. This should generally have no downside since filters are evaluated by the CPU which will otherwise be busywaiting after CUDA workload is scheduled.”
2. [`22cbff66cf62`](https://github.com/turboderp-org/exllamav2/commit/22cbff66cf625d710c926094d0eaa823c9c590d5): filtry mogą w tle przygotować od razu maskę logitów.
3. [`0978ba5f860e`](https://github.com/turboderp-org/exllamav2/commit/0978ba5f860e7793ab29db60370c8ccee103720b): bez filtrów maska nie jest tworzona; z filtrami pochodzi z `threading.local`; lista dozwolonych tokenów przechodzi do C++ jako `py::list` bez kopiowania.
4. [`547135cc43f4`](https://github.com/turboderp-org/exllamav2/commit/547135cc43f495490d92cb62cf9ec708bb84e527): gdy filtr dopuszcza dokładnie jeden token, sampler zwraca go od razu z prawdopodobieństwem 1.

**Efekt.** [`acccc930cc71`](https://github.com/turboderp-org/exllamav2/commit/acccc930cc71f0b4065894f47631ca9c71a37b1f): „Don't yield thread early for background filter evaluation (benchmarks slightly faster in some cases)”. Liczb brak.

**Koszty i ograniczenia.** Filtr wyprzedza stan o krok, więc trzeba go cofać przy zakończeniu (`background_drop`). Przejście po liście dozwolonych tokenów w C++ trzyma GIL.

**Jak przenieść do innych silników.** Każdą pracę CPU, która nie zależy od bieżących logitów (stan gramatyki po poprzednim tokenie), uruchamiać zaraz po zakolejkowaniu forward na GPU.

**Przydatność dla unpolar.** Brak. unpolar nie ma gramatyk ani filtrów, a na iOS forward liczy ten sam CPU, więc nie ma czego nakładać.

### T21. Wielowątkowy sampling bez GIL i krótsza pętla generatora

![T21: Wielowątkowy sampling bez GIL i krótsza pętla generatora](turboderp-org--exllamav2/t21.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`b72a8f681b40`](https://github.com/turboderp-org/exllamav2/commit/b72a8f681b40ad1b792ef0dc50523788794949c4) cache kodowania napisów w serwerze, [`3fe6ca8010b8`](https://github.com/turboderp-org/exllamav2/commit/3fe6ca8010b8bf04e5a1161fd16399786ba80e5a) dopasowanie stop strings w C++, [`eaf542672a9d`](https://github.com/turboderp-org/exllamav2/commit/eaf542672a9d643bdfa10f84b04a63ce25f5c689) logity zachowane przy cofaniu po zakazanym napisie, [`19ade2f31dbb`](https://github.com/turboderp-org/exllamav2/commit/19ade2f31dbb42c57bde6240da37e0ca89fe903e) sampling wielowątkowy, [`cf834cccdf34`](https://github.com/turboderp-org/exllamav2/commit/cf834cccdf34f4cf044eb281ac555737991c8f7f) krótsza pętla dynamic generatora |
| PR | Brak. |
| unpolar | **brak**: jeden element naraz, bez Pythona i GIL |

**Problem.** Przy batchu kilkudziesięciu jobów sampling każdego na CPU po kolei w Pythonie wydłuża krok decode.

**Mechanizm.**

1. [`19ade2f31dbb`](https://github.com/turboderp-org/exllamav2/commit/19ade2f31dbb42c57bde6240da37e0ca89fe903e): przy co najmniej 3 aktywnych jobach (`min_sampling_threads`) sampling każdego joba idzie do `ThreadPoolExecutor` (do 16 wątków). Funkcje C++ samplera zwalniają GIL (`Py_BEGIN_ALLOW_THREADS`), a globalny bufor kar za powtórzenia stał się alokacją per wywołanie. Docstring: „If the batch size for an iteration is lower than this number, use single-threaded sampling instead to eliminate multithreading overhead.”
2. [`cf834cccdf34`](https://github.com/turboderp-org/exllamav2/commit/cf834cccdf34f4cf044eb281ac555737991c8f7f): flaga `prefill_complete` pozwala pętli pomijać joby po prefillu bez ponownego przechodzenia stron.
3. [`3fe6ca8010b8`](https://github.com/turboderp-org/exllamav2/commit/3fe6ca8010b8bf04e5a1161fd16399786ba80e5a): stop strings i zakazane napisy porównywane w C++ na UTF-32 zamiast pętli `str.find` po każdym napisie.
4. [`eaf542672a9d`](https://github.com/turboderp-org/exllamav2/commit/eaf542672a9d643bdfa10f84b04a63ce25f5c689): przy cofaniu po zakazanym napisie generator używa zapisanych logitów zamiast liczyć ten sam forward.

**Efekt.** Commity nie podają pomiarów.

**Koszty i ograniczenia.** Narzut puli wątków poniżej 3 jobów; alokacja bufora o rozmiarze słownika na każde wywołanie.

**Jak przenieść do innych silników.** Gorące funkcje CPU w rozszerzeniu natywnym zwalniają GIL, a pętla w Pythonie rozdziela joby na wątki dopiero powyżej progu.

**Przydatność dla unpolar.** Brak. `BasalRuntime` nie ma Pythona, liczy jeden element naraz i nie sampluje.

### T22. Mniejszy narzut hosta w forward: stream o wysokim priorytecie, jeden wątek PyTorch i kopie non-blocking

![T22: Mniejszy narzut hosta w forward: stream o wysokim priorytecie, jeden wątek PyTorch i kopie non-blocking](turboderp-org--exllamav2/t22.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`5834f3a96886`](https://github.com/turboderp-org/exllamav2/commit/5834f3a96886f38a97a309e7dea26e0755cef8c0) cały forward w `torch.inference_mode()`, [`843cec520601`](https://github.com/turboderp-org/exllamav2/commit/843cec5206018bf379389d94bc599c326ae6d467) kopie host–urządzenie bez blokowania, [`522cab53fa93`](https://github.com/turboderp-org/exllamav2/commit/522cab53fa938c01222987cb5ebd647f5e6e3f86) bez `.view` przed QMLP, [`c2aac982e4e2`](https://github.com/turboderp-org/exllamav2/commit/c2aac982e4e2b01ae022e9d6a8a4cd908afb4e4b) `torch.set_num_threads(1)`, [`a2b2684e9a47`](https://github.com/turboderp-org/exllamav2/commit/a2b2684e9a476b95a0c07cda377e6e29c6c2bf19) wywołanie `fwd_kvcache` z pominięciem wrappera (cofnięte w [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc)), [`036506f27310`](https://github.com/turboderp-org/exllamav2/commit/036506f27310153ddd35701013c87608eeb15e17) stream o wysokim priorytecie, [`15e54046ba3d`](https://github.com/turboderp-org/exllamav2/commit/15e54046ba3d4c431e4c2b3f11abf27d1516fe80) kopie na zarejestrowanych streamach |
| PR | Brak. |
| unpolar | **brak**: narzut Pythona i PyTorch; `BasalRuntime` to Swift i C z 4 stałymi wątkami |

**Problem.** Przy małym modelu i batch 1 każdy op PyTorch, kopia metadanych i wywołanie Pythona jest porównywalny z czasem kernela.

**Mechanizm.**

1. [`036506f27310`](https://github.com/turboderp-org/exllamav2/commit/036506f27310153ddd35701013c87608eeb15e17): `ExLlamaV2DeviceContext` tworzy jeden stream na GPU z priorytetem −100 (PyTorch przycina do najwyższego dostępnego), a wszystkie funkcje C++ uruchamiają kernele na bieżącym streamie. To też warunek CUDA graphs ([T7](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów)).
2. [`c2aac982e4e2`](https://github.com/turboderp-org/exllamav2/commit/c2aac982e4e2b01ae022e9d6a8a4cd908afb4e4b): `torch.set_num_threads(1)` przy imporcie. Komentarz: „PyTorch, especially v2.3.1, gets confused when working with small CPU tensors and likes to use way too many worker threads for small operations, adding considerable overhead.”
3. [`843cec520601`](https://github.com/turboderp-org/exllamav2/commit/843cec5206018bf379389d94bc599c326ae6d467): metadane (`cache_seqlens`, `block_index`) kopiowane z `non_blocking=True` i raz na urządzenie, a stan ukryty przenoszony tylko przy zmianie GPU. [`15e54046ba3d`](https://github.com/turboderp-org/exllamav2/commit/15e54046ba3d4c431e4c2b3f11abf27d1516fe80) przywrócił synchronizację po kopiach host–urządzenie dla poprawności między streamami.
4. Drobne: `inference_mode` zamiast `no_grad` ([`5834f3a96886`](https://github.com/turboderp-org/exllamav2/commit/5834f3a96886f38a97a309e7dea26e0755cef8c0)), brak `.view` przed QMLP ([`522cab53fa93`](https://github.com/turboderp-org/exllamav2/commit/522cab53fa938c01222987cb5ebd647f5e6e3f86)). Bezpośrednie wywołanie `flash_attn_2_cuda.fwd_kvcache` ([`a2b2684e9a47`](https://github.com/turboderp-org/exllamav2/commit/a2b2684e9a476b95a0c07cda377e6e29c6c2bf19)) cofnięto, bo prywatna sygnatura zmieniała się między wersjami flash-attn (interpretacja).

**Efekt.** Commity nie podają pomiarów; zbiorczy wpływ na t/s jest częścią różnicy w README opisanej w [T7](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów).

**Koszty i ograniczenia.** `set_num_threads(1)` działa globalnie na cały proces aplikacji. Każdy wątek, który uruchamia forward, musi ustawić stream ([`affdc0d16c45`](https://github.com/turboderp-org/exllamav2/commit/affdc0d16c45ac785ccf97278731219260dbc281)).

**Jak przenieść do innych silników.** W silnikach na PyTorch: własny stream, ograniczenie wątków intra-op przy małych tensorach CPU, metadane kopiowane raz na krok.

**Przydatność dla unpolar.** Brak. `BasalRuntime` nie ma Pythona ani PyTorch, a ggml liczy z 4 stałymi wątkami.

### T23. Prefill w kawałkach ze wspólnym scratch i mniejsze bufory pomocnicze

![T23: Prefill w kawałkach ze wspólnym scratch i mniejsze bufory pomocnicze](turboderp-org--exllamav2/t23.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`0af5c8a4132d`](https://github.com/turboderp-org/exllamav2/commit/0af5c8a4132db8070a21df11c7fff349b4e739bd) forward w kawałkach (z ExLlama V1), [`18fe5d5a5ad8`](https://github.com/turboderp-org/exllamav2/commit/18fe5d5a5ad8cc4f9b8a532bf8092ced8052839e) poprawka, [`3175f4728dd8`](https://github.com/turboderp-org/exllamav2/commit/3175f4728dd878c4cb8b3102954a66dacdeb126e) mniej stanów pośrednich w trybie `intermediates`, [`65ed84406071`](https://github.com/turboderp-org/exllamav2/commit/65ed84406071b677f5e7fdfeb7fb057db1f02016) `max_output_len` dla `lm_head`, [`51e9663ce013`](https://github.com/turboderp-org/exllamav2/commit/51e9663ce01378ebdd26ebe150b9e53b133ceb08) brak rezerwacji logitów dla wszystkich pozycji, [`d6177d568f46`](https://github.com/turboderp-org/exllamav2/commit/d6177d568f464ea5f6a195166f0573871c721e7e) osadzenia obrazów w RAM |
| PR | Brak. |
| unpolar | **brak**: llama.cpp już dzieli prompt na `n_ubatch`, planuje jeden compute buffer i liczy logity tylko dla oznaczonych tokenów |

**Problem.** Pamięć aktywacji rośnie z długością promptu, a `lm_head` z dużym słownikiem dla każdej pozycji to gigabajty.

**Mechanizm.**

1. [`0af5c8a4132d`](https://github.com/turboderp-org/exllamav2/commit/0af5c8a4132db8070a21df11c7fff349b4e739bd): `forward` dzieli prompt na kawałki `max_input_len · max_batch_size / bsz` (domyślnie 2048; `set_low_mem` 1024). Bez flash-attn kawałek jest dodatkowo ograniczony tak, by `(past_len + kawałek) · kawałek ≤ max_attention_size`. Kawałki przed ostatnim liczą się bez `lm_head`.
2. Każdy moduł raportuje potrzebny scratch dla tych limitów; `ExLlamaV2DeviceContext` alokuje jeden tensor na GPU o rozmiarze maksimum po modułach, a każdy moduł bierze wycinki od offsetu 0, więc wszystkie warstwy dzielą ten sam bufor.
3. [`65ed84406071`](https://github.com/turboderp-org/exllamav2/commit/65ed84406071b677f5e7fdfeb7fb057db1f02016) i [`51e9663ce013`](https://github.com/turboderp-org/exllamav2/commit/51e9663ce01378ebdd26ebe150b9e53b133ceb08): `lm_head` nie rezerwuje scratch na logity FP32 dla wszystkich pozycji (`out_features · max_len · max_batch_size · 4` B), bo wynik i tak jest alokowany osobno. Przykład w [`65ed84406071`](https://github.com/turboderp-org/exllamav2/commit/65ed84406071b677f5e7fdfeb7fb057db1f02016): „We're only generating one token at a time, so no need to allocate VRAM for bsz*max_seq_len*vocab_size logits”.
4. [`d6177d568f46`](https://github.com/turboderp-org/exllamav2/commit/d6177d568f464ea5f6a195166f0573871c721e7e): osadzenia obrazów trzymane w RAM i kopiowane na GPU przy użyciu.

**Efekt.** Commity nie podają pomiarów. Interpretacja (arytmetyka): dla słownika 128 256 i `max_input_len` 2048 rezerwacja logitów to ok. 1,05 GB na GPU.

**Koszty i ograniczenia.** `max_input_len` i `max_batch_size` trzeba ustalić przed ładowaniem; z `max_output_len` nie da się pobrać logitów wszystkich pozycji jednym forward (np. perplexity).

**Jak przenieść do innych silników.** Scratch dzielony przez warstwy wykonywane po kolei i logity tylko dla pozycji, które ich potrzebują.

**Przydatność dla unpolar.** Brak. llama.cpp dzieli prompt na `n_ubatch`, `ggml_gallocr` planuje jeden compute buffer dla grafu (9,9 MB w ledgerze iOS), a `llama_batch` oznacza tylko ostatni token do logitów (bufor wyjścia 0,3 MB).

### T24. Małe kernele: RoPE dla Q i K w jednym uruchomieniu, normy half2, GeLU z przybliżonym tanh, bias w GEMM i GEMM dla LoRA

![T24: Małe kernele: RoPE dla Q i K w jednym uruchomieniu, normy half2, GeLU z przybliżonym tanh, bias w GEMM i GEMM dla LoRA](turboderp-org--exllamav2/t24.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`f9b45afc05b7`](https://github.com/turboderp-org/exllamav2/commit/f9b45afc05b7281ff8c11119e7af5534d6ed7b28) GEMM FP16 dla kształtów wysokich i szerokich (LoRA), [`217d3f6251da`](https://github.com/turboderp-org/exllamav2/commit/217d3f6251daefb0a971770477b7ebcfcd6a5069) strojenie, [`4c9ba8975ff2`](https://github.com/turboderp-org/exllamav2/commit/4c9ba8975ff2a8b95d89482bb0f8b5801438efa2) poprawka, [`0ec29dba1801`](https://github.com/turboderp-org/exllamav2/commit/0ec29dba180111baf7f29759abb26e2053b40110) bias przez odczyty `int4`, [`31ef9cfa7b2f`](https://github.com/turboderp-org/exllamav2/commit/31ef9cfa7b2f964e13f1ae52f1a26278dda10ddc) RMSNorm i LayerNorm na `half2`, [`f33262f490e1`](https://github.com/turboderp-org/exllamav2/commit/f33262f490e1d99db500e5eab796b265d6d9dbf0) GeLU bez `powf` i z `tanh.approx`, [`19bea25c5ad1`](https://github.com/turboderp-org/exllamav2/commit/19bea25c5ad1a2f0587f47b6c1d498b6f0465788) RoPE dla Q i K jednym kernelem, [`b892cb0f87f4`](https://github.com/turboderp-org/exllamav2/commit/b892cb0f87f4ad0300b5b9465baf187b3cf0b298) instancje norm do 16, [`5b1b8d4169ed`](https://github.com/turboderp-org/exllamav2/commit/5b1b8d4169ede6d74f75aad9ae0ca4bc776200bf) bias jako wartość początkowa GEMM, [`91299902ff85`](https://github.com/turboderp-org/exllamav2/commit/91299902ff85e967db8ca6a903476db70dc6e741) residual w FP32 (tryb precyzji) |
| PR | [#403](https://github.com/turboderp-org/exllamav2/pull/403) |
| unpolar | **brak**: zyski z mniejszej liczby uruchomień kerneli GPU; na CPU takiego kosztu nie ma |

**Problem.** Poza GEMM każda warstwa ma kilka krótkich kerneli, których koszt to głównie uruchomienie i liczba instrukcji ładowania.

**Mechanizm.**

1. RoPE ([`19bea25c5ad1`](https://github.com/turboderp-org/exllamav2/commit/19bea25c5ad1a2f0587f47b6c1d498b6f0465788)): `rope_cuda_qk_kernel` obraca Q i K w jednym uruchomieniu, 2 kolumny na wątek przez `half2`.
2. Normy ([`31ef9cfa7b2f`](https://github.com/turboderp-org/exllamav2/commit/31ef9cfa7b2f964e13f1ae52f1a26278dda10ddc)): wiersze czytane i zapisywane jako `half2`, obliczenia w FP32; instancje do 16 bloków na warp pokrywają wymiar do 32 768.
3. GeLU ([`f33262f490e1`](https://github.com/turboderp-org/exllamav2/commit/f33262f490e1d99db500e5eab796b265d6d9dbf0)): `x·x·x` zamiast `powf`, `tanh.approx.f32` w PTX od sm 7.5.
4. Bias ([`0ec29dba1801`](https://github.com/turboderp-org/exllamav2/commit/0ec29dba180111baf7f29759abb26e2053b40110), [`5b1b8d4169ed`](https://github.com/turboderp-org/exllamav2/commit/5b1b8d4169ede6d74f75aad9ae0ca4bc776200bf)): najpierw dodawanie przez 16-bajtowe odczyty, potem bias wpisywany do C przed GEMM, który wtedy tylko akumuluje (w cuBLAS `beta = 1`).
5. LoRA ([`f9b45afc05b7`](https://github.com/turboderp-org/exllamav2/commit/f9b45afc05b7281ff8c11119e7af5534d6ed7b28)): własne GEMM FP16 dla `M ≤ 16` i rangi ≤ 32 (kształty, w których cuBLAS jest nieefektywny); powyżej limitów cuBLAS.
6. [`91299902ff85`](https://github.com/turboderp-org/exllamav2/commit/91299902ff85e967db8ca6a903476db70dc6e741): residual w FP32 dla Gemma2 i Gemma3, z normą czytającą FP32; to wymiana szybkości na zakres liczb, nie optymalizacja.

**Efekt.** Commity nie podają pomiarów. README zmieniono 38 s po [`19bea25c5ad1`](https://github.com/turboderp-org/exllamav2/commit/19bea25c5ad1a2f0587f47b6c1d498b6f0465788) ([`5080cbbff2b8`](https://github.com/turboderp-org/exllamav2/commit/5080cbbff2b83dc6da3c818ba1f654fc421bc8b1)), tego samego dnia co zmiany norm, GeLU i biasu: TinyLlama 3,0 bpw 536 / 635 → 592 / 690 t/s (3090Ti / 4090), ale OpenLlama 3B GPTQ spadła z 295 / 321 do 252 / 283, czego repozytorium nie wyjaśnia. Interpretacja: tabela łączy kilka zmian i nie przypisuje zysku żadnej.

**Koszty i ograniczenia.** `tanh.approx` jest mniej dokładny, ale wynik i tak jest zaokrąglany do FP16. [`31ef9cfa7b2f`](https://github.com/turboderp-org/exllamav2/commit/31ef9cfa7b2f964e13f1ae52f1a26278dda10ddc) usunął obcinanie wejścia do ±65504, które dzień później wróciło („Fix potential overflow/nan in norm kernels”).

**Jak przenieść do innych silników.** Łączyć uruchomienia o tym samym kształcie (Q i K), czytać FP16 parami, wpisywać bias w inicjalizację wyjścia GEMM.

**Przydatność dla unpolar.** Brak. Zyski pochodzą z mniejszej liczby uruchomień kerneli GPU i szerszych odczytów FP16; na CPU ggml liczy RoPE i normy w F32 bez kosztu uruchomienia.

### T25. Wielowątkowy loader safetensors w C++ zamiast O_DIRECT

![T25: Wielowątkowy loader safetensors w C++ zamiast O_DIRECT](turboderp-org--exllamav2/t25.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`ed3067fee10d`](https://github.com/turboderp-org/exllamav2/commit/ed3067fee10dd061ff89420eb94da833f8af10a1), [`23fc4737ae42`](https://github.com/turboderp-org/exllamav2/commit/23fc4737ae4254f2eade363a3814cf882b3b0fa6) `fasttensors`: O_DIRECT, AIO i pinned bufor, [`3fcaa6fca712`](https://github.com/turboderp-org/exllamav2/commit/3fcaa6fca7125127c4a537499f0310022fe1d9d7) tylko Linux, [`7a226d039e23`](https://github.com/turboderp-org/exllamav2/commit/7a226d039e232261adad28a91accbd88a9002cbf) cache uchwytów `safe_open`, [`b25210778caa`](https://github.com/turboderp-org/exllamav2/commit/b25210778caa242d697f4b78d0f858001881d84f) loader C++ z 8 wątkami zamiast `fasttensors`, [`144c576bdb46`](https://github.com/turboderp-org/exllamav2/commit/144c576bdb468996b710c058d743d42b87b2f115) mapa grup w C++, [`9946f45f1c25`](https://github.com/turboderp-org/exllamav2/commit/9946f45f1c2505b65a836e320e0fbab682514f73), [`15e54046ba3d`](https://github.com/turboderp-org/exllamav2/commit/15e54046ba3d4c431e4c2b3f11abf27d1516fe80) ładowanie na streamie o wysokim priorytecie |
| PR | Brak. |
| unpolar | **brak**: unpolar mapuje GGUF (`load_mode = MMAP`) i niczego nie kopiuje na urządzenie |

**Problem.** Ładowanie dziesiątek GB wag z safetensors przez `safe_open` w Pythonie jest jednowątkowe i dubluje dane w page cache.

**Mechanizm.**

1. `fasttensors` ([`23fc4737ae42`](https://github.com/turboderp-org/exllamav2/commit/23fc4737ae4254f2eade363a3814cf882b3b0fa6), opcja `-fst`): O_DIRECT, `aio_read` do 4 stron po 16 MiB w pinned buforze `cudaMallocHost`, `cudaMemcpyAsync` z bufora na GPU, globalny cache stron z licznikiem blokad zwalnianym callbackiem po kopii. Tylko Linux ([`3fcaa6fca712`](https://github.com/turboderp-org/exllamav2/commit/3fcaa6fca7125127c4a537499f0310022fe1d9d7)); później zapasowa ścieżka `fread` dla Windows. Opis w configu: „Not always faster but can address excessive use of system RAM in some situations”.
2. [`b25210778caa`](https://github.com/turboderp-org/exllamav2/commit/b25210778caa242d697f4b78d0f858001881d84f) zastąpił go loaderem C++ (`ext_stloader.cpp`): 8 wątków czyta co ósmy blok 1 MiB (`pread`), osobny wątek łączy sąsiednie zakresy i wysyła `cudaMemcpyAsync` na stream urządzenia, więc odczyt z dysku nakłada się na kopie PCIe; GIL zwolniony.
3. [`144c576bdb46`](https://github.com/turboderp-org/exllamav2/commit/144c576bdb468996b710c058d743d42b87b2f115): mapa grup EXL2 (`make_group_map`) liczona w C++ zamiast pętli Pythona po wierszach, a automatyczny podział przestał kopiować stan ukryty na CPU przed każdym modułem.
4. [`9946f45f1c25`](https://github.com/turboderp-org/exllamav2/commit/9946f45f1c2505b65a836e320e0fbab682514f73), [`15e54046ba3d`](https://github.com/turboderp-org/exllamav2/commit/15e54046ba3d4c431e4c2b3f11abf27d1516fe80): kopie i kernele przetasowania przy ładowaniu idą na ten sam stream o wysokim priorytecie co forward (głównie poprawność).

**Efekt.** Commity nie podają czasów ładowania; skrypt `tests/test_stloader.py` drukuje GB/s tylko w czasie działania.

**Koszty i ograniczenia.** O_DIRECT omija page cache (brak zysku z ciepłego cache), wymaga wyrównania i działał tylko na Linuksie, co skończyło się usunięciem („Fasttensors loader removed in v0.2.3”). Nowy loader alokuje bufor hosta wielkości tensora.

**Jak przenieść do innych silników.** Gdy wagi trzeba skopiować na GPU: kilka wątków czytających bloki, jeden wątek wysyłający kopie, nakładanie odczytu i transferu, zwykłe buforowane I/O zamiast O_DIRECT.

**Przydatność dla unpolar.** Brak. unpolar mapuje GGUF w pamięć i liczy na CPU bez kopii (iOS) albo przez Metal na pamięci współdzielonej (Mac).

### T26. Leniwa inicjalizacja i krótszy start

![T26: Leniwa inicjalizacja i krótszy start](turboderp-org--exllamav2/t26.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`2a70028fd7f3`](https://github.com/turboderp-org/exllamav2/commit/2a70028fd7f34d0ea11fefe2a52c7ee5d95b274c) koła z prekompilowanymi kernelami CUDA i ROCm, [`31f31e1b08ee`](https://github.com/turboderp-org/exllamav2/commit/31f31e1b08eeccf4a5ab31fd202ef3100dce8d22) `CUDA_MODULE_LOADING=LAZY`, [`ee6f9e989f53`](https://github.com/turboderp-org/exllamav2/commit/ee6f9e989f5304bb1f9c277cd6e854d0f594b59d) rozgrzewka 32 zamiast 200 tokenów, [`55f70504fb53`](https://github.com/turboderp-org/exllamav2/commit/55f70504fb5389a1cc3cc70485acd1e2c2b4d5ee) leniwa inicjalizacja tokenizera |
| PR | [#61](https://github.com/turboderp-org/exllamav2/pull/61) |
| unpolar | **częściowa**: llama.cpp przy każdym ładowaniu buduje `cache_token_to_piece` dla 40 000 tokenów `pico-t`, czyli ok. 1 MB, którego unpolar nie potrzebuje, bo nie detokenizuje |

**Problem.** Pierwsze użycie biblioteki kompilowało rozszerzenie (JIT), kontekst CUDA ładował wszystkie moduły Torcha, a tokenizer budował od razu słowniki potrzebne tylko filtrom.

**Mechanizm.**

1. [#61](https://github.com/turboderp-org/exllamav2/pull/61): `setup.py` buduje `exllamav2_ext` jako `CUDAExtension`, a `ext.py` najpierw importuje gotowy moduł i dopiero przy jego braku kompiluje w locie. Koła dla CUDA i ROCm budowane w GitHub Actions.
2. [`31f31e1b08ee`](https://github.com/turboderp-org/exllamav2/commit/31f31e1b08eeccf4a5ab31fd202ef3100dce8d22): `os.environ["CUDA_MODULE_LOADING"] = "LAZY"` przed importem Torcha; komentarz: „Set CUDA context to lazy loading since we won't need 95% of the modules in Torch”.
3. [`55f70504fb53`](https://github.com/turboderp-org/exllamav2/commit/55f70504fb5389a1cc3cc70485acd1e2c2b4d5ee): `ExLlamaV2Tokenizer(lazy_init = True)` domyślnie; listy id → kawałek, słowniki kawałek → id, prefiksy i drzewa znaków powstają przy pierwszym użyciu (filtry, stop strings, token healing). Docstring: „Defer initialization of some data structures to speed up loading”.
4. [`ee6f9e989f53`](https://github.com/turboderp-org/exllamav2/commit/ee6f9e989f5304bb1f9c277cd6e854d0f594b59d): rozgrzewka dynamic generatora generuje 32 zamiast 200 tokenów (cel: „making sure kernel autotune has time to complete”).

**Efekt.** Commity i [#61](https://github.com/turboderp-org/exllamav2/pull/61) nie podają czasów startu.

**Koszty i ograniczenia.** Koła muszą pasować do platformy, Pythona, CUDA i dokładnej wersji PyTorch. Leniwe struktury przenoszą koszt na pierwsze użycie. `CUDA_MODULE_LOADING` nie działa, gdy aplikacja już zainicjowała CUDA.

**Jak przenieść do innych silników.** Budować w trakcie ładowania tylko to, czego wymaga pierwszy forward; reszta (tablice detokenizacji, struktury gramatyk) przy pierwszym użyciu.

**Przydatność dla unpolar.** Częściowa. llama.cpp b12110 w `llama_vocab::impl::load` zawsze buduje `cache_token_to_piece`: `std::vector<std::string>` z tekstem każdego tokenu (logowany jako „token to piece cache size”). unpolar tylko tokenizuje i czyta logity kodów opcji. Tokenizacja korzysta z `token_to_id` i rang BPE, a ten cache służy detokenizacji (`token_to_piece`). Interpretacja: dla 40 000 tokenów `pico-t` to ok. 40 000 × 24 B nagłówków `std::string` w libc++ plus tekst dłuższy niż 22 bajty, czyli ok. 1 MB ze słownika 14,7 MB. Leniwe budowanie przy pierwszym `token_to_piece` dałoby ten megabajt marginesu i skróciło ładowanie, ale zysk jest mały wobec 11,1 MB marginesu.

Kroki:

1. W logu ładowania `BasalRuntime` odczytać „token to piece cache size” i sprawdzić, czy aplikacja woła `llama_token_to_piece`.
2. W kopii llama.cpp budować cache przy pierwszym użyciu.
3. Zmierzyć pik `phys_footprint` i czas ładowania w trzech świeżych procesach.

### T27. Automatyczny podział warstw między GPU przez próbne ładowanie

![T27: Automatyczny podział warstw między GPU przez próbne ładowanie](turboderp-org--exllamav2/t27.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`826ca7bc3c90`](https://github.com/turboderp-org/exllamav2/commit/826ca7bc3c90c107d240794ff6ebe44c5cc1fb1f) test kopii peer-to-peer tylko dla używanych GPU, [`eb2cae6c52ac`](https://github.com/turboderp-org/exllamav2/commit/eb2cae6c52acc5d5637a49a970c80d038eb72073) automatyczny podział, [`69bfbea7b143`](https://github.com/turboderp-org/exllamav2/commit/69bfbea7b1436f468a35832aafbe62d15db3a085) rozpoznanie OOM po klasie wyjątku |
| PR | Brak. |
| unpolar | **brak**: jedno urządzenie |

**Problem.** Ręczne `gpu_split` w GB wymagało zgadywania, ile pamięci zajmą scratch, cache i aktywacje na każdym GPU.

**Mechanizm.** `load_autosplit` ([`eb2cae6c52ac`](https://github.com/turboderp-org/exllamav2/commit/eb2cae6c52acc5d5637a49a970c80d038eb72073)) nie pyta o wolną pamięć. Idzie po modułach i dla każdego:

1. Tworzy na bieżącym GPU jego cache (cache leniwy).
2. Ładuje wagi.
3. Przepuszcza najgorszy przypadek, stan ukryty `(1, max_input_len)`.
4. Przy OOM zwalnia moduł i rezerwę, przechodzi na następne GPU i powtarza.

W HEAD rezerwa to 192 MiB na pierwszym GPU i 64 MiB na pozostałych, plus 256 MiB minimum. [`826ca7bc3c90`](https://github.com/turboderp-org/exllamav2/commit/826ca7bc3c90c107d240794ff6ebe44c5cc1fb1f): test kopii między GPU tylko dla par faktycznie używanych, żeby nie tworzyć kontekstu CUDA na nieużywanych kartach.

**Efekt.** Commity nie podają pomiarów.

**Koszty i ograniczenia.** Pełny forward próbnego wejścia przy ładowaniu; poleganie na wyjątkach OOM (różny tekst na CUDA, ROCm i przy `cudaMallocAsync`).

**Jak przenieść do innych silników.** Mierzyć rzeczywisty szczyt warstwy próbnym przebiegiem zamiast szacować wzorem.

**Przydatność dla unpolar.** Brak. unpolar ma jedno urządzenie i stały budżet mierzony offline (D29).

### T28. Port ROCm/HIP jednego drzewa kodu CUDA

![T28: Port ROCm/HIP jednego drzewa kodu CUDA](turboderp-org--exllamav2/t28.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`b2d0e818bcf1`](https://github.com/turboderp-org/exllamav2/commit/b2d0e818bcf1efe713de452fd916da63f1cbed8c) kompilacja i działanie na ROCm, [`898a5b909cdd`](https://github.com/turboderp-org/exllamav2/commit/898a5b909cdd733974f1fe5acc0ba8df3ae1d001) `HIPBLAS_USE_HIP_HALF`, [`87085771e52a`](https://github.com/turboderp-org/exllamav2/commit/87085771e52a192bb224cfdbaed376026ffc1b43) zapasowe zapisy bez wskazówek cache, [`6feebfb56e96`](https://github.com/turboderp-org/exllamav2/commit/6feebfb56e96ce1a28d7827bccd3e1ee4a81a79b) normy na wavefront 64, [`0372b31b20cf`](https://github.com/turboderp-org/exllamav2/commit/0372b31b20cff1b151ade02842e4865f0d1a4d34) CUDA graphs na ROCm |
| PR | [#5](https://github.com/turboderp-org/exllamav2/pull/5), [#154](https://github.com/turboderp-org/exllamav2/pull/154) |
| unpolar | **brak**: port na GPU AMD |

**Problem.** Ten sam kod CUDA miał działać na kartach AMD przez hipify PyTorcha.

**Mechanizm.** `compat.cuh` emuluje `atomicAdd` dla `half` i `half2` pętlą `atomicCAS`, mapuje `__shfl_xor_sync` na `__shfl_xor` i `h2rcp` na intrinsic AMD ([#5](https://github.com/turboderp-org/exllamav2/pull/5)). [#154](https://github.com/turboderp-org/exllamav2/pull/154) przeszedł na `HIPBLAS_USE_HIP_HALF` (ROCm 5.5). Poprawki: zapisy `__stwb`/`__stcg` bez wskazówek na HIP ([`87085771e52a`](https://github.com/turboderp-org/exllamav2/commit/87085771e52a192bb224cfdbaed376026ffc1b43)), redukcja w normach dla 64 wątków w wavefront ([`6feebfb56e96`](https://github.com/turboderp-org/exllamav2/commit/6feebfb56e96ce1a28d7827bccd3e1ee4a81a79b)), API grafów jako `hipGraph*` ([`0372b31b20cf`](https://github.com/turboderp-org/exllamav2/commit/0372b31b20cff1b151ade02842e4865f0d1a4d34)). Autotune na ROCm jest wyłączony ([T6](#t6-autotune-rozmiaru-bloku-gemm-na-żywym-ruchu)).

**Efekt.** [#5](https://github.com/turboderp-org/exllamav2/pull/5): „I only tested with a GPTQ model, haven't tested EXL2 yet.” Pomiarów brak.

**Koszty i ograniczenia.** Emulowane atomiki są wolniejsze (interpretacja); część optymalizacji (wskazówki cache, autotune, SDPA) jest na ROCm wyłączona.

**Jak przenieść do innych silników.** Jedno drzewo kodu z warstwą zgodności i warunkami na rozmiar warpu zamiast osobnych kerneli.

**Przydatność dla unpolar.** Brak. unpolar nie używa GPU AMD.

## Ślepe zaułki i regresje

- **Kernel-bariera między GPU.** [`65b9e17c4f72`](https://github.com/turboderp-org/exllamav2/commit/65b9e17c4f72abee5ee3b0973b2e6f5222dc4a7e) zastąpił eventy jednowątkowym kernelem, który kręci się na zmapowanej pamięci hosta. Następnego dnia: „Revert to event sync (barrier kernel is unstable)” ([`96ebec1d8bb7`](https://github.com/turboderp-org/exllamav2/commit/96ebec1d8bb762543ecb98168aa4811c437e78db)), a potem „Not used atm, disabled for compatibility” ([`4c6dc5812a1f`](https://github.com/turboderp-org/exllamav2/commit/4c6dc5812a1fe08bd9a25e16dc022831581a4bde)). Lekcja: kernel czekający na inne GPU blokuje swój stream i zależy od kolejności planowania na wszystkich urządzeniach.
- **Row split z all-reduce w TP.** [`f17feb8345d5`](https://github.com/turboderp-org/exllamav2/commit/f17feb8345d59e0b58981a5ad6310746d7ad2883): „Row split + all_reduce for MLP (not faster, disabled)”. Łańcuch przez hosta jest sekwencyjny po GPU, a allgather kopiuje równolegle (interpretacja). Wariant NCCL został zakomentowany.
- **Wątek CPU na GPU w TP.** [`56e423b22234`](https://github.com/turboderp-org/exllamav2/commit/56e423b22234ab595d69ee53ea62138be60a9b8a) („Multithreaded streams (disabled)”), komentarz: „seems libtorch in-place operations are not threadsafe?”.
- **`cudaMallocAsync` jako domyślny alokator.** [`c29f42626e6d`](https://github.com/turboderp-org/exllamav2/commit/c29f42626e6de4eef85b5abf54a36eacba396ae3) („appears slightly more memory efficient”), [`3424e70cae74`](https://github.com/turboderp-org/exllamav2/commit/3424e70cae74caadc027ffe09e139ed0d34c9956) (tylko gdy Torch nie jest jeszcze zaimportowany, „changing the allocator would cause it to crash”), dzień później [`75f969a6d3ef`](https://github.com/turboderp-org/exllamav2/commit/75f969a6d3efd28fcb521100669ba2594f3ba14c) wyłączył go („Disabled for 0.0.13.post2”).
- **Pinned tablica embeddingu.** [`9ec561f06680`](https://github.com/turboderp-org/exllamav2/commit/9ec561f06680057d7b1d4f9b26178c18810d28f7) i odwrócenie [`1fbf3643f102`](https://github.com/turboderp-org/exllamav2/commit/1fbf3643f102cffa662441f423943efa7a5d3b60): „Don't pin embedding tensor since it uses VRAM for some reason (?)”. Interpretacja: `Tensor.pin_memory()` zwraca kopię, a wynik był wyrzucany, więc tablica nigdy nie była przypięta.
- **Pinned bufory logitów.** [`3f805f511a87`](https://github.com/turboderp-org/exllamav2/commit/3f805f511a87eef0cd0caa076722b32f5e4a9890): „pinning doesn't improve performance and is potentially problematic”.
- **Akumulacja FP32 w GEMM.** [`54e3cf9a0929`](https://github.com/turboderp-org/exllamav2/commit/54e3cf9a0929800ad55b43b1bcff7b2a5a05d413) wprowadził, [`3588ab832882`](https://github.com/turboderp-org/exllamav2/commit/3588ab8328826cbad6d162dd506a792cb403eb52) cofnął dla szybkości, [`91e35b8ce517`](https://github.com/turboderp-org/exllamav2/commit/91e35b8ce517f466c0ed0497eddea3e6e6d1cbec) przywrócił tylko w iloczynach 8-elementowych. Lekcja: precyzję podnosić tam, gdzie grozi przepełnienie, nie wszędzie.
- **Optymalizator po tabeli KL-divergence.** Tryb `-kld` z [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd) usunięty po 5 dniach w [`0d63d6479cc9`](https://github.com/turboderp-org/exllamav2/commit/0d63d6479cc9822bb2556dbf5d45b6dc71727811) na rzecz pomiaru każdego modelu.
- **Kalibracja Q-cache.** Dodana wyłączona w [`fb61a817ec75`](https://github.com/turboderp-org/exllamav2/commit/fb61a817ec7585bb88ae66d109ce687dbbc92cb1) („Unfinished”), usunięta w [`f2c53efd3492`](https://github.com/turboderp-org/exllamav2/commit/f2c53efd3492fd22ad741ee838c5f7f206528b4b) bez podania powodu.
- **`fasttensors`.** O_DIRECT i AIO zastąpione zwykłym wielowątkowym I/O w [`b25210778caa`](https://github.com/turboderp-org/exllamav2/commit/b25210778caa242d697f4b78d0f858001881d84f) ([T25](#t25-wielowątkowy-loader-safetensors-w-c-zamiast-o_direct)).
- **FP8 cache.** Zastąpiony przez Q4, który według `doc/dynamic.md` „performs worse in every respect” ([T12](#t12-kv-cache-fp8-e5m2-przez-obcięcie-młodszego-bajtu-fp16)).
- **`load_in_q4`.** [`efb786e15fc3`](https://github.com/turboderp-org/exllamav2/commit/efb786e15fc3a760cd3d709747ce9e4736b07553) trzyma niekwantyzowane warstwy w 4 bitach i dekwantyzuje przy każdym użyciu; komentarz w configu: „for test/dev purposes, not performant”.
- **Wywołanie flash-attn z pominięciem wrappera.** [`a2b2684e9a47`](https://github.com/turboderp-org/exllamav2/commit/a2b2684e9a476b95a0c07cda377e6e29c6c2bf19) cofnięte w [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc), gdy trzeba było przekazać `window_size` i `softcap`.
- **Regresje przez literówki.** [`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9) odwrócił warunek autotune, a [`a0043e258faf`](https://github.com/turboderp-org/exllamav2/commit/a0043e258faf8828a2af40a9de75c9b7711609dd) wyłączył CUDA graphs niezgodną nazwą makra (`USE_GRAPH` wobec `USE_GRAPHS`). Oba naprawił [`1f3c687fe48e`](https://github.com/turboderp-org/exllamav2/commit/1f3c687fe48e404105d73267c17d12378cc5dc29) („Fix some typos”). Bez testów wydajności takie błędy wychodzą tylko w benchmarku.
- **Niewyjaśniony spadek.** W README [`5080cbbff2b8`](https://github.com/turboderp-org/exllamav2/commit/5080cbbff2b83dc6da3c818ba1f654fc421bc8b1) OpenLlama 3B GPTQ spada z 295 / 321 do 252 / 283 t/s; commity tego nie komentują.

## Lekcje dla innych silników

1. **Dwie ścieżki GEMM z jawnym progiem i ograniczonym buforem dekwantyzacji** ([T5](#t5-rekonstrukcja-wag-do-fp16-i-cublas-powyżej-32-wierszy-z-limitem-bufora-dekwantyzacji)). Dotyczy każdego silnika, który przed BLAS dekwantyzuje wagi: lokalne CPU z Accelerate, OpenBLAS albo MKL (w tym `ggml-blas`) i GPU z cuBLAS. Warunek: dzielić wzdłuż wymiaru wyjściowego, gdzie nie ma permutacji.
2. **Rotacja Hadamarda przed kwantyzacją KV** ([T11](#t11-kv-cache-q4-q6-i-q8-z-grupową-rotacją-hadamarda)). Tania (motylek w warpie albo mała macierz) i w tabeli ExLlamaV2 zmniejsza stratę Q4 o połowę wobec FP16. Dla serwerów i lokalnych GPU z długim kontekstem; llama.cpp ma to już dla CPU i Metal.
3. **Przydział bitów według zmierzonego błędu całych bloków** ([T2](#t2-pomiar-błędu-modułów-i-optymalizator-budżetu-bitów)). Dla każdego formatu z mieszaną precyzją; pomiar bloku uwzględnia interakcję macierzy.
4. **Łańcuchowy hash prefiksu jako klucz cache** ([T9](#t9-prompt-cache-i-deduplikacja-stron-przez-łańcuchowe-hashe-prefiksu)). Dla serwerów i lokalnych czatów; wystarczy słownik i licznik referencji, bez drzewa.
5. **Grafy GPU z łataniem argumentów** ([T7](#t7-cuda-graphs-dla-qattn-i-qmlp-z-łataniem-parametrów-węzłów)). Dla silników GPU z decode po jednym tokenie; warunki: własny stream, stałe bufory, autotune przed capture.
6. **Praca CPU w cieniu GPU** ([T20](#t20-ograniczone-dekodowanie-filtry-liczone-w-tle-podczas-forward-i-tańsze-maski), [T21](#t21-wielowątkowy-sampling-bez-gil-i-krótsza-pętla-generatora)). Dla silników z GPU i logiką na CPU (gramatyki, sampling): uruchamiać ją zaraz po zakolejkowaniu kerneli.
7. **Kolektywy przez pinned pamięć hosta** ([T15](#t15-tensor-parallelism-z-kolektywami-przez-pinned-pamięć-hosta)). Dla lokalnych multi-GPU bez P2P; mierzyć bariery, bo kernel-bariera okazała się niestabilna.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`7dc12af3a81f`](https://github.com/turboderp-org/exllamav2/commit/7dc12af3a81f34ac3f27cd7602ed539b638933ca); jednostką jest commit squash albo zmergowany pull request. Autor commituje głównie bezpośrednio na `master` albo merguje gałąź `dev`. Wśród 910 przejrzanych commitów jest 73 merge'y; dla 12 z nich, które wnosiły większe zmiany z gałęzi `dev`, przejrzano listy commitów drugiego rodzica, a 15 commitów z tych gałęzi, które niosą techniki, przeczytano i zacytowano osobno.
- Pominięte automatycznie: 132 commity (129 tylko docs, CI lub testy, 3 puste). Pozostałe 910 przejrzane po opisie i katalogach.
- Przeczytane w całości (diff i opis PR): 213 kandydatów, w tym 15 z gałęzi `dev`. Głęboką lekturę wykonało 7 subagentów, po jednym na grupę kategorii; kluczowe twierdzenia o kodzie llama.cpp b12110 (`ggml-blas.cpp`, `llama-kv-cache.cpp`, `llama-vocab.cpp`) sprawdzono w źródle. 5 kandydatów okazało się niezwiązanych z wydajnością i nie ma ich w tabeli niżej: [`a35afecaa199`](https://github.com/turboderp-org/exllamav2/commit/a35afecaa199f398763016262f504f958c306a05) (binding tylko do testów), [`aef7bd125a7b`](https://github.com/turboderp-org/exllamav2/commit/aef7bd125a7bc6b4ab72d8edf12e164606ee32be) (biblioteka macierzy Hadamarda nieużywana przez Q-cache), [`8817f130f5dd`](https://github.com/turboderp-org/exllamav2/commit/8817f130f5dd862001710a8d386ffd0794b20b07) (aliasy nazw tensorów), [`a7a9bf661139`](https://github.com/turboderp-org/exllamav2/commit/a7a9bf661139d56b41e11a5f263f1635b525c42b) (kompilacja na P100), [`32bee3ea9756`](https://github.com/turboderp-org/exllamav2/commit/32bee3ea97560e0b8a70107f51f0ced5d5f56a17) (`inference_mode` tylko przy ładowaniu).
- Liczby pochodzą wyłącznie z tabel README (decode jednego strumienia, t/s na RTX 3090/3090Ti i RTX 4090; batch i długość kontekstu niepodane) i z `doc/qcache_eval.md` (perplexity, sprzęt niepodany). Commity mają jednolinijkowe opisy, a PR merge'ujące gałąź `dev` ([#403](https://github.com/turboderp-org/exllamav2/pull/403), [#416](https://github.com/turboderp-org/exllamav2/pull/416)) mają puste opisy. Przypisanie zmian w tabelach README konkretnym commitom wynika z kolejności i znaczników czasu i jest oznaczone jako interpretacja.
- Analiza nie obejmuje ExLlamaV3, TabbyAPI ani wnętrza flash-attn. Nie powtarzano żadnego pomiaru.
- Profil unpolar (`references/unpolar.md`) pochodzi z 2026-12-03, czyli jest aktualny.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2025-05-27 | [`a811641c3ba2`](https://github.com/turboderp-org/exllamav2/commit/a811641c3ba247f605f095d2776aed8fe25cd1a0) | `kv-cache` | Optimize paged cache defrag (gałąź dev, merge `2b20c24dcd`) | T10 |
| 2025-05-27 | [`2b20c24dcd65`](https://github.com/turboderp-org/exllamav2/commit/2b20c24dcd65077bd26203b2815d19e912be9c32) | `kv-cache` | Merge branch 'dev' | T10 |
| 2025-02-08 | [`3486f9eb71b4`](https://github.com/turboderp-org/exllamav2/commit/3486f9eb71b48ad229e77fe6310f60f252010bda) | `sampling-output` | Merge branch 'refs/heads/dev' | T19 |
| 2025-01-09 | [`d302fa3d374c`](https://github.com/turboderp-org/exllamav2/commit/d302fa3d374c11712e4d81fa9997fcafab4e2f62) | `quantization` | Optimizer: Ensure weight budget is fully used up (gałąź dev, merge `3486f9eb71`) | T2 |
| 2025-01-09 | [`318435db8165`](https://github.com/turboderp-org/exllamav2/commit/318435db81650c2ca7a7b0f294ae72d1a55f9716) | `sampling-output` | Sampler: Remove superfluous pre-sort pass (gałąź dev, merge `3486f9eb71`) | T19 |
| 2024-12-29 | [`fb5000ac6250`](https://github.com/turboderp-org/exllamav2/commit/fb5000ac6250533be44a0870e4b2ed1040f1ac44) | `build` | Don't compile AVX2 functions when building without AVX2 support | T18 |
| 2024-12-29 | [`b010cb950f26`](https://github.com/turboderp-org/exllamav2/commit/b010cb950f26a1979fb178fb74034f5b8cab0ce8) | `build` | Fix compilation errors on aarch64 | T18 |
| 2024-11-18 | [`d6177d568f46`](https://github.com/turboderp-org/exllamav2/commit/d6177d568f464ea5f6a195166f0573871c721e7e) | `memory` | Add grid def etc. MM embedding, keep embeddings in system RAM by default | T23 |
| 2024-10-03 | [`acccc930cc71`](https://github.com/turboderp-org/exllamav2/commit/acccc930cc71f0b4065894f47631ca9c71a37b1f) | `cpu-overhead` | Don't yield thread early for background filter evaluation (benchmarks slightly faster in some cases) | T20 |
| 2024-09-30 | [`1b580ce15f8a`](https://github.com/turboderp-org/exllamav2/commit/1b580ce15f8a83115cf31e3ea6deef5219e36d64) | `sampling-output` | Sampling: Fix inefficient top-K when most probs are zero | T19 |
| 2024-09-23 | [`15e54046ba3d`](https://github.com/turboderp-org/exllamav2/commit/15e54046ba3d4c431e4c2b3f11abf27d1516fe80) | `loading-startup` | More stream gymnastics | T25 |
| 2024-09-20 | [`9946f45f1c25`](https://github.com/turboderp-org/exllamav2/commit/9946f45f1c2505b65a836e320e0fbab682514f73) | `loading-startup` | Force tensor loading onto priority stream | T25 |
| 2024-09-17 | [`b25210778caa`](https://github.com/turboderp-org/exllamav2/commit/b25210778caa242d697f4b78d0f858001881d84f) | `loading-startup` | Remove fasttensors, add platform-agnostic multithreaded ST loader | T25 |
| 2024-09-17 | [`144c576bdb46`](https://github.com/turboderp-org/exllamav2/commit/144c576bdb468996b710c058d743d42b87b2f115) | `loading-startup` | Fix bottlenecks in quantized tensor loading | T25 |
| 2024-09-14 | [`a372fe124194`](https://github.com/turboderp-org/exllamav2/commit/a372fe124194065d012351a43611204e71ccb533) | `sampling-output` | Skip superfluous set creation when possible, even if multiple filters used | T20 |
| 2024-09-08 | [`f2c53efd3492`](https://github.com/turboderp-org/exllamav2/commit/f2c53efd3492fd22ad741ee838c5f7f206528b4b) | `kv-cache` | Remove (experimental) Q-cache calibration feature | T11 |
| 2024-08-31 | [`0d5c0bcc8dd3`](https://github.com/turboderp-org/exllamav2/commit/0d5c0bcc8dd303da3fd1505f03c80ed488ff026b) | `cpu-overhead` | Asynchronous filter evaluation | T20 |
| 2024-08-27 | [`7319b6ea3123`](https://github.com/turboderp-org/exllamav2/commit/7319b6ea31234eff132e1c91c4869a315a2e1563) | `graphs-compilation` | Fix graph update for MLP with post layernorm | T7 |
| 2024-08-25 | [`d3fe9f25d2f1`](https://github.com/turboderp-org/exllamav2/commit/d3fe9f25d2f1955a19b5f3015d50e5872a55cf1e) | `memory` | Unmap tensors on CPU to reduce temp VRAM overhead while loading | T16 |
| 2024-08-22 | [`547135cc43f4`](https://github.com/turboderp-org/exllamav2/commit/547135cc43f495490d92cb62cf9ec708bb84e527) | `sampling-output` | Skip sampling if only one token allowed by filters | T20 |
| 2024-08-22 | [`0978ba5f860e`](https://github.com/turboderp-org/exllamav2/commit/0978ba5f860e7793ab29db60370c8ccee103720b) | `sampling-output` | Optimize logit filtering in sampler | T20 |
| 2024-08-20 | [`f17feb8345d5`](https://github.com/turboderp-org/exllamav2/commit/f17feb8345d59e0b58981a5ad6310746d7ad2883) | `parallelism` | Row split + all_reduce for MLP (not faster, disabled) | T15 |
| 2024-08-20 | [`e7053198badd`](https://github.com/turboderp-org/exllamav2/commit/e7053198badd0059f950f16200e6fe8ece1b7f3b) | `kv-cache` | Enable defrag for paged TP cache | T10 |
| 2024-08-20 | [`15d39896f41d`](https://github.com/turboderp-org/exllamav2/commit/15d39896f41de4a3484497440793e4074bf97821) | `parallelism` | Fix Q cache for TP mode | T15 |
| 2024-08-17 | [`b120d89b6ac7`](https://github.com/turboderp-org/exllamav2/commit/b120d89b6ac760fb5d7468931bafce3e6ee5aed1) | `parallelism` | Permute output features of MLP up+gate with input map of MLP down | T16 |
| 2024-08-17 | [`507ce60d7ae8`](https://github.com/turboderp-org/exllamav2/commit/507ce60d7ae846fb3ffebbcf43157f3a28380e18) | `parallelism` | Add cudaEventDisableTiming for faster sync | T15 |
| 2024-08-15 | [`c19e9f200202`](https://github.com/turboderp-org/exllamav2/commit/c19e9f200202f5ba4ffe05a5a37d8cd7ae593adc) | `parallelism` | Balance automatic tensor split more intelligently | T15 |
| 2024-08-15 | [`c185d3fc68b1`](https://github.com/turboderp-org/exllamav2/commit/c185d3fc68b1dd4af28344baf98adb3dafc87d25) | `parallelism` | Extension function for TP attn (unpaged) | T15 |
| 2024-08-15 | [`bef04b9b3079`](https://github.com/turboderp-org/exllamav2/commit/bef04b9b30791858de4d3915acd3381fef9ca52b) | `parallelism` | Use non-optimized unpaged TP forward when no cache provided | T15 |
| 2024-08-15 | [`96ebec1d8bb7`](https://github.com/turboderp-org/exllamav2/commit/96ebec1d8bb762543ecb98168aa4811c437e78db) | `parallelism` | Revert to event sync (barrier kernel is unstable) | T15 |
| 2024-08-14 | [`b30f796690a9`](https://github.com/turboderp-org/exllamav2/commit/b30f796690a958ac0a854db5f823a5376b2f6f9e) | `parallelism` | TP mode for attn layer, non-paged | T15 |
| 2024-08-14 | [`65b9e17c4f72`](https://github.com/turboderp-org/exllamav2/commit/65b9e17c4f72abee5ee3b0973b2e6f5222dc4a7e) | `parallelism` | Add cross-device barrier kernel, remove event-based sync | T15 |
| 2024-08-12 | [`c9a5ac6e9975`](https://github.com/turboderp-org/exllamav2/commit/c9a5ac6e997573c9dca0974d70b7a298a56ab91e) | `parallelism` | Double-buffered broadcast/gather | T15 |
| 2024-08-11 | [`9adf7bf7c417`](https://github.com/turboderp-org/exllamav2/commit/9adf7bf7c417b6820b799ed2e537dd1f38f77e4f) | `parallelism` | Use correct (per-device) cuBLAS handle in TP matmul | T15 |
| 2024-08-11 | [`56e423b22234`](https://github.com/turboderp-org/exllamav2/commit/56e423b22234ab595d69ee53ea62138be60a9b8a) | `cpu-overhead` | Multithreaded streams (disabled) | T15 |
| 2024-08-10 | [`f686e87f98cb`](https://github.com/turboderp-org/exllamav2/commit/f686e87f98cb54d5d4836901f04c2c568d0ef1b3) | `parallelism` | Extension function for TP attn (paged) | T15 |
| 2024-08-10 | [`4112225e804d`](https://github.com/turboderp-org/exllamav2/commit/4112225e804d84ee956d32d26fe7abeeff610806) | `memory` | Use shared static tensors for TP layers | T15 |
| 2024-08-10 | [`2175f67606fc`](https://github.com/turboderp-org/exllamav2/commit/2175f67606fcc6bd8c8bdfba2943f675ff211cb9) | `parallelism` | Add third broadcast buffer to prevent race condition | T15 |
| 2024-08-09 | [`c86ca3316653`](https://github.com/turboderp-org/exllamav2/commit/c86ca3316653608ba7d8bc95282b327dd9f6f63d) | `parallelism` | QMLP: Add function to invoke act_mul kernel from TP MLP func | T15 |
| 2024-08-09 | [`b418950df416`](https://github.com/turboderp-org/exllamav2/commit/b418950df416653ba556a3908ff6b60bd54aceea) | `parallelism` | Extension function for TP MLP | T15 |
| 2024-08-07 | [`f6331e0642ac`](https://github.com/turboderp-org/exllamav2/commit/f6331e0642acb86c80ce82a6eabe0f89583c582a) | `parallelism` | Parallelize Attention (paged only) | T15 |
| 2024-08-07 | [`dc50e2a90495`](https://github.com/turboderp-org/exllamav2/commit/dc50e2a90495e9d1f28c7f7aa9778a7d0075a46c) | `parallelism` | Parallelize cache | T15 |
| 2024-08-07 | [`c9e471a1bf15`](https://github.com/turboderp-org/exllamav2/commit/c9e471a1bf15bfd4115692ae7a6ef400a95c5885) | `parallelism` | Extension function for TP RMSNorm | T15 |
| 2024-08-07 | [`c26c832b3506`](https://github.com/turboderp-org/exllamav2/commit/c26c832b35065a6f8c10183a91474e788ba87c63) | `parallelism` | Parallelize MLP | T15 |
| 2024-08-07 | [`9b2186e86b40`](https://github.com/turboderp-org/exllamav2/commit/9b2186e86b40d69a557b9186eb0915df17f0a03d) | `parallelism` | Parallelize linear layer | T15 |
| 2024-08-07 | [`68d3771f000a`](https://github.com/turboderp-org/exllamav2/commit/68d3771f000a37373363fa41afa3d5daa124402b) | `parallelism` | Parallelize Embedding | T15 |
| 2024-08-07 | [`666e9aa892b9`](https://github.com/turboderp-org/exllamav2/commit/666e9aa892b9069e10cfd18457d6c1883817a07f) | `parallelism` | Add allgather | T15 |
| 2024-08-07 | [`652a03b0c865`](https://github.com/turboderp-org/exllamav2/commit/652a03b0c8650dcc3b5464979ac0d5acf0710943) | `parallelism` | Support TP in model.forward | T15 |
| 2024-08-07 | [`5f61e0998a2a`](https://github.com/turboderp-org/exllamav2/commit/5f61e0998a2a1f7bffd0cabd1e7e447f9e3c1001) | `parallelism` | Parallelize RMSNorm | T15 |
| 2024-08-07 | [`55f70504fb53`](https://github.com/turboderp-org/exllamav2/commit/55f70504fb5389a1cc3cc70485acd1e2c2b4d5ee) | `loading-startup` | Tokenizer: Change default to lazy init | T26 |
| 2024-08-07 | [`509ed5b040f7`](https://github.com/turboderp-org/exllamav2/commit/509ed5b040f766321579b874004831352f18d7ef) | `parallelism` | Tensor P model loader | T15 |
| 2024-08-07 | [`3f80e1249622`](https://github.com/turboderp-org/exllamav2/commit/3f80e1249622465fa5e80ab6042da1558ddc009d) | `parallelism` | Tensor P context and broadcast/gather functions | T15 |
| 2024-08-07 | [`3bd50d85bf49`](https://github.com/turboderp-org/exllamav2/commit/3bd50d85bf49f2ebbc187002139078cfeb0af5aa) | `parallelism` | Extension function for TP q GEMM | T15 |
| 2024-08-06 | [`0c8d9783e7c9`](https://github.com/turboderp-org/exllamav2/commit/0c8d9783e7c9e611b17b18499324b36e4e1b5c83) | `kv-cache` | Don't match single tokens to prompt cache | T9 |
| 2024-07-30 | [`94277ad8dba9`](https://github.com/turboderp-org/exllamav2/commit/94277ad8dba9687a5cf263a58b47caa0fc984444) | `graphs-compilation` | Record autotune events on correct stream | T6 |
| 2024-07-30 | [`09d15e74d260`](https://github.com/turboderp-org/exllamav2/commit/09d15e74d260a994db0a38f10360177a2a92d584) | `graphs-compilation` | Disable autotune for ROCm and default to large blocks | T6 |
| 2024-07-30 | [`072d11f16318`](https://github.com/turboderp-org/exllamav2/commit/072d11f163184ca5217b66f044b3a6e7f0ef6f53) | `graphs-compilation` | Improve autotune | T6 |
| 2024-07-30 | [`0372b31b20cf`](https://github.com/turboderp-org/exllamav2/commit/0372b31b20cff1b151ade02842e4865f0d1a4d34) | `hardware-backends` | Make graphs stuff compile on ROCm | T7 |
| 2024-07-29 | [`7c5f7132f056`](https://github.com/turboderp-org/exllamav2/commit/7c5f7132f056f6516551e6a1b6f9c3e1dd488500) | `graphs-compilation` | Add flag/switch/env variable to disable graphs | T7 |
| 2024-07-28 | [`de51eb8f3fcc`](https://github.com/turboderp-org/exllamav2/commit/de51eb8f3fcce0e57ad04e0ae7b6f44de4fd91c6) | `graphs-compilation` | Adjust autotune and graph capture thresholds | T7 |
| 2024-07-28 | [`cde4e9558c5c`](https://github.com/turboderp-org/exllamav2/commit/cde4e9558c5cbd46acab5d56f5f9b0c65254c7c9) | `graphs-compilation` | Add graph node update for QK norms | T7 |
| 2024-07-28 | [`a0043e258faf`](https://github.com/turboderp-org/exllamav2/commit/a0043e258faf8828a2af40a9de75c9b7711609dd) | `graphs-compilation` | Adjust autotune and graph capture thresholds | T7 |
| 2024-07-28 | [`28ff6180e012`](https://github.com/turboderp-org/exllamav2/commit/28ff6180e01206b0c9a016aa05ed2e26b88ee0d9) | `graphs-compilation` | Initial graph impl for QAttn and QMLP | T7 |
| 2024-07-28 | [`10c58561285e`](https://github.com/turboderp-org/exllamav2/commit/10c58561285e7f1ac2ce8724571d4786d792f9aa) | `graphs-compilation` | Fix graph update for RMS norm node | T7 |
| 2024-07-27 | [`2de443c4c6cb`](https://github.com/turboderp-org/exllamav2/commit/2de443c4c6cb359800c3d3d93e3aa5d15678b538) | `graphs-compilation` | Add stream argument to all CUDA functions | T7 |
| 2024-07-27 | [`036506f27310`](https://github.com/turboderp-org/exllamav2/commit/036506f27310153ddd35701013c87608eeb15e17) | `cpu-overhead` | Use high priority stream for forward pass | T22 |
| 2024-07-11 | [`ca9aecff6ee1`](https://github.com/turboderp-org/exllamav2/commit/ca9aecff6ee1880c538a2c5c4b285e7225c6632d) | `attention` | Merge branch 'refs/heads/dev' | T13 |
| 2024-07-09 | [`f121a1ff1dba`](https://github.com/turboderp-org/exllamav2/commit/f121a1ff1dbacea31ed847e4d8d2621fcab909dc) | `attention` | Support softcap via flash-attn when available (gałąź dev, merge `ca9aecff6e`) | T13 |
| 2024-07-09 | [`052f06048d46`](https://github.com/turboderp-org/exllamav2/commit/052f06048d46f08f9aecded870628d18df43b54d) | `batching-scheduling` | Dynamic Gen: compute max_batch_size automatically by default (gałąź dev, merge `ca9aecff6e`) | T8 |
| 2024-07-08 | [`91299902ff85`](https://github.com/turboderp-org/exllamav2/commit/91299902ff85e967db8ca6a903476db70dc6e741) | `quantization` | Add FP32 residual mode (gałąź dev, merge `ca9aecff6e`) | T24 |
| 2024-07-04 | [`66c4a9c8498c`](https://github.com/turboderp-org/exllamav2/commit/66c4a9c8498ce5d292aaff91fd885eaa10c7e3f5) | `attention` | Support (alternating) SWA (gałąź dev, merge `ca9aecff6e`) | T13 |
| 2024-06-24 | [`6feebfb56e96`](https://github.com/turboderp-org/exllamav2/commit/6feebfb56e96ce1a28d7827bccd3e1ee4a81a79b) | `hardware-backends` | Fix layernorm kernels for wave64 GPUs | T28 |
| 2024-06-17 | [`c2aac982e4e2`](https://github.com/turboderp-org/exllamav2/commit/c2aac982e4e2b01ae022e9d6a8a4cd908afb4e4b) | `cpu-overhead` | Globally set Torch number of threads to 1 | T22 |
| 2024-06-17 | [`a2b2684e9a47`](https://github.com/turboderp-org/exllamav2/commit/a2b2684e9a476b95a0c07cda377e6e29c6c2bf19) | `cpu-overhead` | Paged attn: Skip some flash-attn wrapper code | T22 |
| 2024-06-17 | [`5b1b8d4169ed`](https://github.com/turboderp-org/exllamav2/commit/5b1b8d4169ede6d74f75aad9ae0ca4bc776200bf) | `kernels` | Q GEMM: Initialize with bias when possible | T24 |
| 2024-06-16 | [`ec804a0291c1`](https://github.com/turboderp-org/exllamav2/commit/ec804a0291c162d6cb8cbbc48cc16d6cef39a328) | `sampling-output` | Don't apply temperature in AVX2 softmax when temperature == 1 | T18 |
| 2024-06-16 | [`cf864726c4fa`](https://github.com/turboderp-org/exllamav2/commit/cf864726c4fa4a58339da6d78e37a8d8bca5d32e) | `build` | Use -Ofast for gcc | T18 |
| 2024-06-16 | [`843cec520601`](https://github.com/turboderp-org/exllamav2/commit/843cec5206018bf379389d94bc599c326ae6d467) | `cpu-overhead` | Non-blocking host-device copies in forward pass | T22 |
| 2024-06-16 | [`67c270c72425`](https://github.com/turboderp-org/exllamav2/commit/67c270c7242515c753ceb36059d8535fe799f982) | `sampling-output` | Improve AVX2 softmax approximation | T18 |
| 2024-06-16 | [`522cab53fa93`](https://github.com/turboderp-org/exllamav2/commit/522cab53fa938c01222987cb5ebd647f5e6e3f86) | `cpu-overhead` | QMLP: Skip .view | T22 |
| 2024-06-16 | [`4dc5ad127b2a`](https://github.com/turboderp-org/exllamav2/commit/4dc5ad127b2a8afc47d9f95650310fb79b42a71c) | `sampling-output` | Propagate max logit from softmax to top-K sampler to skip search when top_k==1 | T19 |
| 2024-06-16 | [`3f805f511a87`](https://github.com/turboderp-org/exllamav2/commit/3f805f511a87eef0cd0caa076722b32f5e4a9890) | `sampling-output` | Unpin logit/ID buffers (pinning doesn't improve performance and is potentially problematic) | T19 |
| 2024-06-16 | [`22d6823f98ef`](https://github.com/turboderp-org/exllamav2/commit/22d6823f98ef62a171493eaec1e6e33aa5e77aa9) | `sampling-output` | Only convert blocked_tokens set to list once | T20 |
| 2024-06-15 | [`87085771e52a`](https://github.com/turboderp-org/exllamav2/commit/87085771e52a192bb224cfdbaed376026ffc1b43) | `hardware-backends` | HIP: Add fallback for __stwb and __stcg | T28 |
| 2024-06-10 | [`f5981e96154b`](https://github.com/turboderp-org/exllamav2/commit/f5981e96154b3d3691f52304d2aa9b90f62cb136) | `kv-cache` | Q cache: Skip kernel launch when no sequences in paged batch have past tokens | T11 |
| 2024-06-10 | [`9f53341cbc5e`](https://github.com/turboderp-org/exllamav2/commit/9f53341cbc5ef273628f42eacecd391b93a4e662) | `kv-cache` | Q cache: Dequant after QKV projection to increase L2 cache hits in attn | T11 |
| 2024-06-10 | [`8a4e0ce12d58`](https://github.com/turboderp-org/exllamav2/commit/8a4e0ce12d581765aca4d37bfb24fa902710385d) | `kv-cache` | Q cache: Add cache hints | T11 |
| 2024-06-09 | [`f3596fc0d928`](https://github.com/turboderp-org/exllamav2/commit/f3596fc0d92820573b6457e1bbbb28ad58829351) | `kv-cache` | Add Q6 cache mode | T11 |
| 2024-06-08 | [`fb61a817ec75`](https://github.com/turboderp-org/exllamav2/commit/fb61a817ec7585bb88ae66d109ce687dbbc92cb1) | `kv-cache` | Add Q8 cache mode | T11 |
| 2024-06-07 | [`cd754389a7e2`](https://github.com/turboderp-org/exllamav2/commit/cd754389a7e2c82d7ac81b2bef9b16fd9e17fe0f) | `attention` | Enable SDPA for torch)=2.3.0 since it now supports lower-right masking | T13 |
| 2024-06-06 | [`d053e9ea80d9`](https://github.com/turboderp-org/exllamav2/commit/d053e9ea80d958062a5218206cff22a423b17801) | `kv-cache` | Fix defrag for Q4 cache | T10 |
| 2024-06-06 | [`bedc965a9b26`](https://github.com/turboderp-org/exllamav2/commit/bedc965a9b26ead7b2816af603d9952313922c6e) | `kv-cache` | Add minimum interval between defrags | T10 |
| 2024-06-06 | [`b2eaedd8cad7`](https://github.com/turboderp-org/exllamav2/commit/b2eaedd8cad79a5788ec16c8bbadb1d317bb9b82) | `kv-cache` | Periodically defragment paged cache | T10 |
| 2024-06-06 | [`1b45e1b9ccb2`](https://github.com/turboderp-org/exllamav2/commit/1b45e1b9ccb25f1dc7e0eab929a65a5627bc46bd) | `kv-cache` | Add minimum interval between defrags | T10 |
| 2024-06-01 | [`3e36068773fd`](https://github.com/turboderp-org/exllamav2/commit/3e36068773fdfe267f45ba8f2716e34a461e753a) | `kv-cache` | Add xxhash hasher (disabled for now because it confuses the debugger) | T9 |
| 2024-05-30 | [`1fbf3643f102`](https://github.com/turboderp-org/exllamav2/commit/1fbf3643f102cffa662441f423943efa7a5d3b60) | `memory` | Don't pin embedding tensor since it uses VRAM for some reason (?) | — (ślepy zaułek) |
| 2024-05-29 | [`a658ca8f1e97`](https://github.com/turboderp-org/exllamav2/commit/a658ca8f1e9726fc3d7532fea97070cecd21b4f6) | `kv-cache` | Paged attn: Write K and V directly to cache when pages are sequential | T10 |
| 2024-05-29 | [`1d7f9833ef0f`](https://github.com/turboderp-org/exllamav2/commit/1d7f9833ef0f17bc4609d1e0e06ec22be1fbf7f7) | `kv-cache` | Dynamic gen: Increment serial for every page to discourage fragmentation | T10 |
| 2024-05-27 | [`fceb4fd13ef9`](https://github.com/turboderp-org/exllamav2/commit/fceb4fd13ef9cb0ea32c11675be4bad3f539af0a) | `attention` | Merge branch 'fork/xformer' into dev | T13 |
| 2024-05-27 | [`80769af4e803`](https://github.com/turboderp-org/exllamav2/commit/80769af4e803c7652432695092004299db173abe) | `kv-cache` | Q4 cache: Optimize paged mode a bit more | T11 |
| 2024-05-27 | [`5136f6e1b1da`](https://github.com/turboderp-org/exllamav2/commit/5136f6e1b1da55797334f355678d2c2d29691322) | `kv-cache` | Q4 cache: Optimize paged mode | T11 |
| 2024-05-27 | [`067fb9d09d5e`](https://github.com/turboderp-org/exllamav2/commit/067fb9d09d5e8172ee6f4c2d4c77e39d4417ee38) | `attention` | Finish up xformers merge | T13 |
| 2024-05-26 | [`cf834cccdf34`](https://github.com/turboderp-org/exllamav2/commit/cf834cccdf34f4cf044eb281ac555737991c8f7f) | `cpu-overhead` | Dynamic gen: Reduce CPU overhead | T21 |
| 2024-05-25 | [`89b4af6a6070`](https://github.com/turboderp-org/exllamav2/commit/89b4af6a60707dcdd8b1518badd77e98a9eb5dd6) | `kv-cache` | Dynamic gen: Fix page caching logic | T9 |
| 2024-05-24 | [`d99ee94f770a`](https://github.com/turboderp-org/exllamav2/commit/d99ee94f770a620f7169e4f2468832f82e699494) | `kv-cache` | Dynamic gen: Tidy up page caching | T9 |
| 2024-05-22 | [`5f3378f43001`](https://github.com/turboderp-org/exllamav2/commit/5f3378f4300165f88a7d4a92f358c1e99c174bb8) | `batching-scheduling` | Dynamic gen: add unpaged fallback mode | T8 |
| 2024-05-21 | [`ee6f9e989f53`](https://github.com/turboderp-org/exllamav2/commit/ee6f9e989f5304bb1f9c277cd6e854d0f594b59d) | `loading-startup` | Smaller warmup job | T26 |
| 2024-05-21 | [`51e9663ce013`](https://github.com/turboderp-org/exllamav2/commit/51e9663ce01378ebdd26ebe150b9e53b133ceb08) | `memory` | Don't reserve (unused) space for all output logits | T23 |
| 2024-05-20 | [`cd94f5b10f46`](https://github.com/turboderp-org/exllamav2/commit/cd94f5b10f46df20abd46202e4d73b72e8f09669) | `kv-cache` | Support Q4 cache in paged attn | T11 |
| 2024-05-20 | [`19ade2f31dbb`](https://github.com/turboderp-org/exllamav2/commit/19ade2f31dbb42c57bde6240da37e0ca89fe903e) | `cpu-overhead` | Dynamic gen: Multithreaded sampling | T21 |
| 2024-05-19 | [`d7b19c09b991`](https://github.com/turboderp-org/exllamav2/commit/d7b19c09b991c5d69491154fed5cece7493e3281) | `kv-cache` | Dynamic gen: Faster partial page matching | T9 |
| 2024-05-19 | [`5c326be9132f`](https://github.com/turboderp-org/exllamav2/commit/5c326be9132fcba49a2dc50aadfe7fd000d80e6f) | `kv-cache` | Dynamic gen: Partial page caching | T9 |
| 2024-05-18 | [`f47059f6c1fa`](https://github.com/turboderp-org/exllamav2/commit/f47059f6c1fa7c1da40bcba171d4bb48b80dddf4) | `kv-cache` | Bugfix: Avoid allocating multiple pages with same hash | T9 |
| 2024-05-18 | [`cd5865ec0787`](https://github.com/turboderp-org/exllamav2/commit/cd5865ec0787a3c1b5a0836cec2a1135d2b900f0) | `batching-scheduling` | Add dynamic batching generator (unfinished) | T8 |
| 2024-05-17 | [`9ec561f06680`](https://github.com/turboderp-org/exllamav2/commit/9ec561f06680057d7b1d4f9b26178c18810d28f7) | `memory` | Pin embedding table | — (ślepy zaułek) |
| 2024-05-15 | [`cfdfa981999f`](https://github.com/turboderp-org/exllamav2/commit/cfdfa981999f512b5fb172e39dbb114289cb3ec0) | `kv-cache` | Attn: Shape KV cache for paged attn | T8 |
| 2024-05-14 | [`c771d6362c23`](https://github.com/turboderp-org/exllamav2/commit/c771d6362c23a45c0c6f8e12095836b1fbc12dd5) | `attention` | Tidy up attn forward, remove multiple caches mode and example, prep for paged attn | T8 |
| 2024-05-14 | [`affc3508c1d1`](https://github.com/turboderp-org/exllamav2/commit/affc3508c1d18e4294a5062f794f44112a8b07c5) | `attention` | Attn: Add paged mode for forward pass | T8 |
| 2024-05-11 | [`eaf542672a9d`](https://github.com/turboderp-org/exllamav2/commit/eaf542672a9d643bdfa10f84b04a63ce25f5c689) | `cpu-overhead` | Skip first forward pass when rewinding after banned string | T21 |
| 2024-05-11 | [`3fe6ca8010b8`](https://github.com/turboderp-org/exllamav2/commit/3fe6ca8010b8bf04e5a1161fd16399786ba80e5a) | `cpu-overhead` | Add C++ function for partial string matching in generator | T21 |
| 2024-04-12 | [`324404ebe4e3`](https://github.com/turboderp-org/exllamav2/commit/324404ebe4e3c4dd0447ffc1290c312de1df02be) | `kv-cache` | Q4 cache: Add groupwise Hadamard transform | T11 |
| 2024-04-09 | [`740a19a27c79`](https://github.com/turboderp-org/exllamav2/commit/740a19a27c79793e291541953a53e64720db1918) | `quantization` | Optimize: More robust solver | T2 |
| 2024-04-07 | [`dafb508db43d`](https://github.com/turboderp-org/exllamav2/commit/dafb508db43da3faaeee7f08377410e1f9cd39ce) | `kernels` | Merge pull request #403 from turboderp/dev | T5 |
| 2024-04-05 | [`bfae7de3b4e8`](https://github.com/turboderp-org/exllamav2/commit/bfae7de3b4e8d66e604b1a7d1a81ac2729d27b5c) | `memory` | Limit size of DQ buffer for very large linear layers (gałąź dev, merge `dafb508db4`) | T5 |
| 2024-04-04 | [`b892cb0f87f4`](https://github.com/turboderp-org/exllamav2/commit/b892cb0f87f4ad0300b5b9465baf187b3cf0b298) | `kernels` | Layernorm: add kernel instances for up to dim=16k (gałąź dev, merge `dafb508db4`) | T24 |
| 2024-04-01 | [`dd540ec13aa0`](https://github.com/turboderp-org/exllamav2/commit/dd540ec13aa0d66a9c0e00cf4a6a1dec729f2528) | `sampling-output` | Rework AVX2 optimizations (gałąź dev, merge `dafb508db4`) | T18 |
| 2024-03-30 | [`ad67790e732f`](https://github.com/turboderp-org/exllamav2/commit/ad67790e732f954c32743b33ae83d38471a13033) | `model-architecture` | softmax+topk kernel for 16 experts | T17 |
| 2024-03-27 | [`d9cc1b850c37`](https://github.com/turboderp-org/exllamav2/commit/d9cc1b850c370aa0ae471b1cf86d96f8951cc3c7) | `build` | Detect AVX2 support | T18 |
| 2024-03-19 | [`bb4ffa80b6b2`](https://github.com/turboderp-org/exllamav2/commit/bb4ffa80b6b250b40626dc74fc52ad3903a32bac) | `graphs-compilation` | Autotune: tidying up | T6 |
| 2024-03-17 | [`efb786e15fc3`](https://github.com/turboderp-org/exllamav2/commit/efb786e15fc3a760cd3d709747ce9e4736b07553) | `quantization` | Add load_in_q4 mode | — (ślepy zaułek) |
| 2024-03-16 | [`7019a1b6b3b6`](https://github.com/turboderp-org/exllamav2/commit/7019a1b6b3b65f8c16dcc33dd10a5d619eafc156) | `speculative-decoding` | Fix context overflow for n-gram decode | T14 |
| 2024-03-16 | [`65ed84406071`](https://github.com/turboderp-org/exllamav2/commit/65ed84406071b677f5e7fdfeb7fb057db1f02016) | `memory` | Option to limit scratch space for output layer | T23 |
| 2024-03-15 | [`ef161116dd32`](https://github.com/turboderp-org/exllamav2/commit/ef161116dd32c5e92d52126d67f84a32d3523ddc) | `sampling-output` | Enable AVX2 | T18 |
| 2024-03-15 | [`d8da2a6d77f3`](https://github.com/turboderp-org/exllamav2/commit/d8da2a6d77f321560fc925d922acc8f89ae83e51) | `tooling` | Sampling instrumentation | T18 |
| 2024-03-15 | [`789d916df6a5`](https://github.com/turboderp-org/exllamav2/commit/789d916df6a5657f27a07a2a53e31c31714d0463) | `sampling-output` | Use AVX2 for softmax | T18 |
| 2024-03-13 | [`0716deafba0b`](https://github.com/turboderp-org/exllamav2/commit/0716deafba0b0e069e78c0fc096c5231b6bf8381) | `speculative-decoding` | Add ngram spec. decoding | T14 |
| 2024-03-11 | [`476b80e79b75`](https://github.com/turboderp-org/exllamav2/commit/476b80e79b75f5634b895a0f315afb7ba4093a3e) | `graphs-compilation` | Enable autotune | T6 |
| 2024-03-11 | [`17cfba5423df`](https://github.com/turboderp-org/exllamav2/commit/17cfba5423df2b794e44c3e71c4cb67199e071d0) | `graphs-compilation` | GEMM kernel autotune | T6 |
| 2024-03-10 | [`f33262f490e1`](https://github.com/turboderp-org/exllamav2/commit/f33262f490e1d99db500e5eab796b265d6d9dbf0) | `kernels` | GeLU: eliminate powf, approx tanh | T24 |
| 2024-03-10 | [`31ef9cfa7b2f`](https://github.com/turboderp-org/exllamav2/commit/31ef9cfa7b2f964e13f1ae52f1a26278dda10ddc) | `kernels` | RMSnorm + Layernorm: half2 optimization | T24 |
| 2024-03-10 | [`19bea25c5ad1`](https://github.com/turboderp-org/exllamav2/commit/19bea25c5ad1a2f0587f47b6c1d498b6f0465788) | `kernels` | RoPE: fuse Q, K kernels | T24 |
| 2024-03-10 | [`0ec29dba1801`](https://github.com/turboderp-org/exllamav2/commit/0ec29dba180111baf7f29759abb26e2053b40110) | `kernels` | Bias: int4 optimization | T24 |
| 2024-03-09 | [`65fcb5205cbb`](https://github.com/turboderp-org/exllamav2/commit/65fcb5205cbb76dc1e040d256aa6da96a959eff9) | `kv-cache` | Q4 cache: eliminate __hmax2 | T11 |
| 2024-03-09 | [`554f6c39d8bf`](https://github.com/turboderp-org/exllamav2/commit/554f6c39d8bf883d5665b6364398b295e6441860) | `kv-cache` | Q4 cache: fuse K and V kernels | T11 |
| 2024-03-03 | [`bafe53972840`](https://github.com/turboderp-org/exllamav2/commit/bafe53972840cb0d0673bbd85a3afdeab360a9ab) | `kv-cache` | Add Q4 cache mode | T11 |
| 2024-02-24 | [`d6fb70ab4124`](https://github.com/turboderp-org/exllamav2/commit/d6fb70ab4124edc076fe55c930ea6a727837f0ad) | `kernels` | Faster dequant for 6-bit groups | T4 |
| 2024-02-15 | [`75f969a6d3ef`](https://github.com/turboderp-org/exllamav2/commit/75f969a6d3efd28fcb521100669ba2594f3ba14c) | `memory` | Disable cudaMallocAsync for post2 release | — (ślepy zaułek) |
| 2024-02-14 | [`c29f42626e6d`](https://github.com/turboderp-org/exllamav2/commit/c29f42626e6de4eef85b5abf54a36eacba396ae3) | `memory` | Use cudaMallocAsync allocator by default | — (ślepy zaułek) |
| 2024-02-14 | [`69bfbea7b143`](https://github.com/turboderp-org/exllamav2/commit/69bfbea7b1436f468a35832aafbe62d15db3a085) | `memory` | Allow autosplit to work with cudaMallocAsync backend | T27 |
| 2024-02-10 | [`d7eddbaee07c`](https://github.com/turboderp-org/exllamav2/commit/d7eddbaee07c2bef110cd1f8d0934fbe31fb73e5) | `sampling-output` | Optimize typical sampling | T19 |
| 2024-02-02 | [`480e706342d0`](https://github.com/turboderp-org/exllamav2/commit/480e706342d0e2ce36e0a148f9e870e227506c33) | `sampling-output` | Merge quad sampling into softmax Combine temperature and smoothing factor (still separate args to sample_basic) Allow arbitrary exponent | T19 |
| 2024-01-30 | [`30fe6e7a7cfc`](https://github.com/turboderp-org/exllamav2/commit/30fe6e7a7cfc33d554de31c55e3b1f046e13740f) | `kernels` | Restore kernel instances for m = 1..4 | T3 |
| 2024-01-20 | [`7a226d039e23`](https://github.com/turboderp-org/exllamav2/commit/7a226d039e232261adad28a91accbd88a9002cbf) | `loading-startup` | Cache safetensors context managers | T25 |
| 2024-01-19 | [`3fcaa6fca712`](https://github.com/turboderp-org/exllamav2/commit/3fcaa6fca7125127c4a537499f0310022fe1d9d7) | `loading-startup` | Restrict fasttensors to Linux | T25 |
| 2024-01-18 | [`ed3067fee10d`](https://github.com/turboderp-org/exllamav2/commit/ed3067fee10dd061ff89420eb94da833f8af10a1) | `loading-startup` | Fast safetensors load functions, experimental (not used yet) | T25 |
| 2024-01-18 | [`23fc4737ae42`](https://github.com/turboderp-org/exllamav2/commit/23fc4737ae4254f2eade363a3814cf882b3b0fa6) | `loading-startup` | Fast safetensors mode with direct IO and pinned buffer | T25 |
| 2024-01-07 | [`3175f4728dd8`](https://github.com/turboderp-org/exllamav2/commit/3175f4728dd878c4cb8b3102954a66dacdeb126e) | `memory` | Drop superfluous intermediate states | T23 |
| 2023-12-23 | [`bf2710f008e0`](https://github.com/turboderp-org/exllamav2/commit/bf2710f008e08462d6ec43b266668fe546c2bed0) | `sampling-output` | Optimizer batched sampling | T19 |
| 2023-12-23 | [`87225fe0c198`](https://github.com/turboderp-org/exllamav2/commit/87225fe0c1986f1ee09b853c47eb80bed9feb493) | `kernels` | Optimize kernel batch performance | T3 |
| 2023-12-17 | [`a77a051025f0`](https://github.com/turboderp-org/exllamav2/commit/a77a051025f0950f5071a91c9570b5594ae02702) | `model-architecture` | Enable fused MoE kernels for num_experts = 4 | T17 |
| 2023-12-16 | [`3c6ee1bb612a`](https://github.com/turboderp-org/exllamav2/commit/3c6ee1bb612a2716de3252be5f8bbeba11388409) | `model-architecture` | Merge pull request #228 from turboderp/experimental | T17 |
| 2023-12-15 | [`620a6ecfdbb5`](https://github.com/turboderp-org/exllamav2/commit/620a6ecfdbb515248bc6bd25a0f98a989b43aeb8) | `model-architecture` | Optimized/partially fused MoE MLP (GPTQ only for now) (gałąź dev, merge `3c6ee1bb61`) | T17 |
| 2023-12-13 | [`0d63d6479cc9`](https://github.com/turboderp-org/exllamav2/commit/0d63d6479cc9822bb2556dbf5d45b6dc71727811) | `quantization` | Rework quantization and optimization (gałąź dev, merge `3c6ee1bb61`) | T2 |
| 2023-12-10 | [`a89d85a8034e`](https://github.com/turboderp-org/exllamav2/commit/a89d85a8034e700d23dbc95b76db295389849709) | `quantization` | Faster and more stable quant (gałąź dev, merge `3c6ee1bb61`) | T2 |
| 2023-12-10 | [`91e35b8ce517`](https://github.com/turboderp-org/exllamav2/commit/91e35b8ce517f466c0ed0497eddea3e6e6d1cbec) | `kernels` | Use FP32 accumulator to prevent overflow for 8-bit weights (gałąź dev, merge `3c6ee1bb61`) | T3 |
| 2023-12-08 | [`2e9123957141`](https://github.com/turboderp-org/exllamav2/commit/2e912395714196eb1cde0ea15d533ed568a3a4bd) | `quantization` | New quant optimization procedure (gałąź dev, merge `3c6ee1bb61`) | T2 |
| 2023-12-03 | [`3588ab832882`](https://github.com/turboderp-org/exllamav2/commit/3588ab8328826cbad6d162dd506a792cb403eb52) | `kernels` | Different block sizes for GPTQ and EXL2 kernels Optimize matmul somewhat | T3 |
| 2023-11-29 | [`a3904e217042`](https://github.com/turboderp-org/exllamav2/commit/a3904e217042f437cf1f357a179ccab5b7cf4441) | `sampling-output` | Disable sampling when temperature ~= 0 | T19 |
| 2023-11-26 | [`714a19ca8f06`](https://github.com/turboderp-org/exllamav2/commit/714a19ca8f06524c5823c63b678707819c15e8a9) | `quantization` | Allow irregular group sizes | T1 |
| 2023-11-25 | [`4c9ba8975ff2`](https://github.com/turboderp-org/exllamav2/commit/4c9ba8975ff2a8b95d89482bb0f8b5801438efa2) | `kernels` | Fix bug in wide h_gemm kernel for odd shapes | T24 |
| 2023-11-12 | [`f8a91c289b10`](https://github.com/turboderp-org/exllamav2/commit/f8a91c289b10131c1b7e60dcacc006d5086eb719) | `sampling-output` | Optimize Mirostat slightly | T19 |
| 2023-11-10 | [`898a5b909cdd`](https://github.com/turboderp-org/exllamav2/commit/898a5b909cdd733974f1fe5acc0ba8df3ae1d001) | `hardware-backends` | Merge pull request #154 from ardfork/rocm | T28 |
| 2023-10-22 | [`eb2cae6c52ac`](https://github.com/turboderp-org/exllamav2/commit/eb2cae6c52acc5d5637a49a970c80d038eb72073) | `memory` | Add auto GPU split feature | T27 |
| 2023-10-22 | [`5834f3a96886`](https://github.com/turboderp-org/exllamav2/commit/5834f3a96886f38a97a309e7dea26e0755cef8c0) | `cpu-overhead` | Make sure all inference is done in torch.inference_mode() | T22 |
| 2023-10-16 | [`31f31e1b08ee`](https://github.com/turboderp-org/exllamav2/commit/31f31e1b08eeccf4a5ab31fd202ef3100dce8d22) | `loading-startup` | Set CUDA lazy loading by default | T26 |
| 2023-10-15 | [`e9c0cd8145ac`](https://github.com/turboderp-org/exllamav2/commit/e9c0cd8145aca04dc2928ac3f3c3875d8bc33e82) | `kv-cache` | Change 8-bit cache dtype to E5M2, remove CUDA 11.8 requirement, optimize FP16(-)FP8 conversion | T12 |
| 2023-10-15 | [`bf8aa1d612bf`](https://github.com/turboderp-org/exllamav2/commit/bf8aa1d612bf61c79056272e9dad27ca6d944c5c) | `kv-cache` | Refactor ExLlamaV2Cache Change 8-bit mode from config option to cache subclass Limit 8-bit cache updates to affected positions only | T12 |
| 2023-10-14 | [`3d2592b4a3ba`](https://github.com/turboderp-org/exllamav2/commit/3d2592b4a3bad4a47cbafe185cc0deb1aae62e51) | `kv-cache` | Set default cache to FP16 | T12 |
| 2023-10-14 | [`2766cceab7f1`](https://github.com/turboderp-org/exllamav2/commit/2766cceab7f1da492fffac37ee2fbec9daeaf4bb) | `kv-cache` | The kv cache is forced to be an 8bit float, temporarily converted to half float when taken out for use. | T12 |
| 2023-10-14 | [`1ad17785c6b9`](https://github.com/turboderp-org/exllamav2/commit/1ad17785c6b93ca422d12fc206cf669c62996fae) | `kv-cache` | add 8bit config | T12 |
| 2023-10-09 | [`826ca7bc3c90`](https://github.com/turboderp-org/exllamav2/commit/826ca7bc3c90c107d240794ff6ebe44c5cc1fb1f) | `memory` | Only test peer copies between devices in use. Avoids creating CUDA context on inactive devices | T27 |
| 2023-10-07 | [`f9b45afc05b7`](https://github.com/turboderp-org/exllamav2/commit/f9b45afc05b7281ff8c11119e7af5534d6ed7b28) | `kernels` | Faster GEMM kernels for tall/wide matrices | T24 |
| 2023-10-07 | [`217d3f6251da`](https://github.com/turboderp-org/exllamav2/commit/217d3f6251daefb0a971770477b7ebcfcd6a5069) | `kernels` | Tune tall/wide kernel parameters | T24 |
| 2023-10-05 | [`28755f6704b9`](https://github.com/turboderp-org/exllamav2/commit/28755f6704b923a0691a8f04914a748d9f1a93de) | `sampling-output` | Special case for no-op sampling params | T19 |
| 2023-09-30 | [`b72a8f681b40`](https://github.com/turboderp-org/exllamav2/commit/b72a8f681b40ad1b792ef0dc50523788794949c4) | `cpu-overhead` | Add tokenizer cache | T21 |
| 2023-09-30 | [`90d29b0fb182`](https://github.com/turboderp-org/exllamav2/commit/90d29b0fb182112305db0653b1707c58b3713dd3) | `speculative-decoding` | Merge pull request #75 from SinanAkkoyun/fix-speculative-gen | T14 |
| 2023-09-26 | [`92a9828450ee`](https://github.com/turboderp-org/exllamav2/commit/92a9828450ee9351078d00f33c741b6b47967afc) | `sampling-output` | Optimize top_k, top_p samplers (min-heap) | T19 |
| 2023-09-26 | [`2a70028fd7f3`](https://github.com/turboderp-org/exllamav2/commit/2a70028fd7f34d0ea11fefe2a52c7ee5d95b274c) | `loading-startup` | Merge pull request #61 from jllllll/pr | T26 |
| 2023-09-25 | [`ce09254345b9`](https://github.com/turboderp-org/exllamav2/commit/ce09254345b91b5b8dc2f9df360126aa31a6d045) | `kernels` | Merge pull request #58 from chu-tianxiang/reconstruct_fix | T5 |
| 2023-09-21 | [`dcd1791313d4`](https://github.com/turboderp-org/exllamav2/commit/dcd1791313d46469d420a6dd133d68ef6dc69203) | `sampling-output` | Fix overflow in softmax with low temp, optimize logit sorting for low temp | T19 |
| 2023-09-16 | [`dbb0c7809ca9`](https://github.com/turboderp-org/exllamav2/commit/dbb0c7809ca9a837aad5f782578a08963fc618d6) | `attention` | Autodetect and use flash-attn, with config/cmdline option to override | T13 |
| 2023-09-16 | [`54e3cf9a0929`](https://github.com/turboderp-org/exllamav2/commit/54e3cf9a0929800ad55b43b1bcff7b2a5a05d413) | `kernels` | Improve numerical precision in GPTQ dequant, do partial FP32 accum in GTPQ and EXL2 kernels | T3 |
| 2023-09-13 | [`b2d0e818bcf1`](https://github.com/turboderp-org/exllamav2/commit/b2d0e818bcf1efe713de452fd916da63f1cbed8c) | `hardware-backends` | Merge pull request #5 from ardfork/rocm | T28 |
| 2023-09-10 | [`10899838ea81`](https://github.com/turboderp-org/exllamav2/commit/10899838ea81d3487a5f1ed5958b7d50ac4f2f34) | `speculative-decoding` | Add speculative generator and example | T14 |
| 2023-09-08 | [`d00c03ea6953`](https://github.com/turboderp-org/exllamav2/commit/d00c03ea6953b218143f131fae63f928e437a46e) | `kv-cache` | Optimization: write K/V directly into cache when possible | T10 |
| 2023-09-08 | [`18fe5d5a5ad8`](https://github.com/turboderp-org/exllamav2/commit/18fe5d5a5ad8cc4f9b8a532bf8092ced8052839e) | `memory` | Forward pass chunking adapted from V1 | T23 |
| 2023-09-08 | [`0af5c8a4132d`](https://github.com/turboderp-org/exllamav2/commit/0af5c8a4132db8070a21df11c7fff349b4e739bd) | `memory` | Forward pass chunking adapted from V1 | T23 |
| 2023-09-07 | [`f9dc978e01ad`](https://github.com/turboderp-org/exllamav2/commit/f9dc978e01ad72ab897e8b991dab5c4cb8a3092c) | `kernels` | Fix and test fallback matmul mode | T4 |
| 2023-09-07 | [`f79e16c5d068`](https://github.com/turboderp-org/exllamav2/commit/f79e16c5d0684c0ad59aa0dcbc0a0de33fc13f4b) | `kernels` | Optimization, wider loads in EXL2 kernel (int4) | T3 |
| 2023-09-07 | [`f259fafda969`](https://github.com/turboderp-org/exllamav2/commit/f259fafda969c41b71454f0e7ecb21d4e15ebd63) | `kernels` | Optimization, wider loads in GPTQ kernel (int2) | T3 |
| 2023-09-07 | [`c2f62e1f1fdf`](https://github.com/turboderp-org/exllamav2/commit/c2f62e1f1fdfdd5e398cd7bc780ffe7de252b81f) | `kernels` | Optimization, wider loads in GPTQ kernel (int2) working | T3 |
| 2023-09-07 | [`1075b7514f84`](https://github.com/turboderp-org/exllamav2/commit/1075b7514f842bee9a14c9cc32fe1e034878bb49) | `kernels` | Optimization, wider loads in GPTQ kernel (int4) | T3 |
| 2023-09-05 | [`3c80d4123498`](https://github.com/turboderp-org/exllamav2/commit/3c80d41234987b3aa92ad4594c5267bb7f770b21) | `quantization` | Add 4-bit GPTQ support | T4 |
| 2023-09-03 | [`6d576b3e562c`](https://github.com/turboderp-org/exllamav2/commit/6d576b3e562cd4fd9e0c77cb23adedc5ce94cf3b) | `batching-scheduling` | Reworking attention, allow for batched inference with independent cache per sequence | T8 |
| 2023-09-02 | [`92ce76dec181`](https://github.com/turboderp-org/exllamav2/commit/92ce76dec181eed83e597d0b3c5516e5bcf4ecff) | `kernels` | Kernel optimizations WIP | T4 |
| 2023-09-02 | [`4570f6ee174f`](https://github.com/turboderp-org/exllamav2/commit/4570f6ee174fec9db6fe83daa86afa2373398065) | `kernels` | Tidying up | T4 |
| 2023-09-02 | [`2a2cc16119bc`](https://github.com/turboderp-org/exllamav2/commit/2a2cc16119bc52045f1441a9b620742575dcc8fc) | `kernels` | More kernel optimizin | T4 |
| 2023-08-30 | [`bb834695741c`](https://github.com/turboderp-org/exllamav2/commit/bb834695741c4d420c25b3d1f7b6d5302c98ce58) | `quantization` | Initial commit | T1 |
