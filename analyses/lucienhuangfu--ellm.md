# eLLM: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [lucienhuangfu/eLLM](https://github.com/lucienhuangfu/eLLM) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`5df8de26ed42`](https://github.com/lucienhuangfu/eLLM/commit/5df8de26ed42f550ccd53f05309928192eb1cbde) z 2026-09-05 |
| Historia | 2025-06-30 – 2026-09-05: 121 commitów w historii głównej (first-parent) |
| Przegląd | 77 przejrzanych po opisie, 44 pominięte automatycznie (tylko docs, CI, testy), 37 związanych z wydajnością, 37 przeczytanych w całości |
| Data analizy | 2026-12-05 |

## Najważniejsze wnioski

- Rdzeń projektu to „pamięć za obliczenia”: jeden statyczny graf operatorów zbudowany raz na maksymalny rozmiar i prefill całego promptu w jednym przebiegu, bez dzielenia na chunki ([T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu)). Własny `benchmark.md` pokazuje, że w TTFT eLLM jest 1,13–1,73 raza szybszy niż SGLang CPU z chunkami po 23 000 tokenów („12%–73% faster”), ale wobec SGLang bez chunków różnica to od 12% na korzyść eLLM do 1% na korzyść SGLang. Hasło z README o „dwóch rzędach wielkości” nie ma w repozytorium pomiaru. Ceną są bufory na pełną długość: test 40 000 i 60 000 tokenów kończył się OOM killerem.
- Największy zmierzony zysk dało attention w prefillu. Backend BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V skrócił TTFT dla 10 000 tokenów z 45,193 s do 38,309 s ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)). Zadania (głowa Q, blok wierszy) z przydziałem LPT i przycinaniem kolumn causal zeszły do 32,786 s ([T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](#t3-zadania-attention-po-głowie-q-i-bloku-wierszy-przydział-lpt-i-przycinanie-kolumn-causal)), bloki pod L2 do 31,920 s ([T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2)), poniżej 37,600 s SGLang na tej samej maszynie.
- Na ścieżce natywnej kernel GQA8 czyta każdy wiersz K i V raz dla ośmiu głów Q. Przy 4 000 tokenów kolejne poprawki skróciły TTFT z 15,624 s do 13,307 s ([T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q)).
- Fuzje wokół GEMM-ów są małe, ale dobrze udokumentowane. Residual jako start akumulatora w pierwszym panelu K skrócił `MatMulAdd` o 7,4% ([T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k)). Pierwszy panel bez zerowania przyspieszył `MatMul3` o 2,8% ([T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze)).
- Program redukcji szczytu pamięci (zwalnianie oryginałów wag po prepacku, ładowanie z `MADV_DONTNEED`, mniejsze indeksy routingu MoE) obniżył peak RSS dla 10 001 tokenów ze 175 684 040 KiB do 72 908 220 KiB, a TTFT o 8,0% ([T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](#t6-szczyt-pamięci-przy-długich-promptach-zwalnianie-wag-po-prepacku-ładowanie-z-madv_dontneed-węższe-indeksy)).
- Cały gęsty GEMM na ścieżce AVX-512 akumuluje w FP16 ([T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli)). Tolerancje testów poluzowano z 0,5 do 2,0, prototyp AMX z akumulacją FP32 nie jest podłączony do żadnego operatora.
- Dla unpolar nic nie przenosi się wprost: eLLM to x86 (AVX-512 FP16, AMX), wagi FP16, model MoE i serwer. Częściowo pasują cztery pomysły: lekcja o liczbie przejść po wagach w prefillu ([T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu)), fuzja residualu z GEMM ([T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k)), sprawdzenie, czy XCFramework jest zbudowany z `dotprod` i `i8mm` ([T21. Flagi kompilacji pod procesor docelowy, fat LTO i jeden codegen unit](#t21-flagi-kompilacji-pod-procesor-docelowy-fat-lto-i-jeden-codegen-unit)), i pomiar „praca kontra czekanie na barierze” dla każdego operatora ([T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](#t22-profil-czasu-pracy-i-czekania-na-barierze-dla-każdego-operatora-oraz-dziennik-pomiarów)).

## Architektura w skrócie

eLLM to silnik inference w Rust (nightly, typ `f16`, `specialization`) dla serwerowych CPU x86: Xeon z AVX-512 FP16 (zalecana 4. generacja i nowsze), opcjonalnie AMX-FP16. Nie ma GPU ani kwantyzacji: wagi i aktywacje są w FP16. Jedyny docelowy model w HEAD to Qwen3-Coder-30B-A3B-Instruct (48 warstw, hidden 2048, 32 głowy Q i 4 głowy KV, 128 ekspertów, top-8). Od pierwszego commita repozytorium miało plik `LICENSE` z Apache-2.0; 2026-09-04 zastąpiono go AGPL-3.0 ([`e0ec1619b4ac`](https://github.com/lucienhuangfu/eLLM/commit/e0ec1619b4ac2aec4dae1f7b49a24192f09bc0a0), w mainline jako [`6b97185c535f`](https://github.com/lucienhuangfu/eLLM/commit/6b97185c535fee019ea6804e47b39616dc7597e5)). Serwer ma API zgodne z OpenAI.

Przebieg w HEAD:

1. Start: `SafeTensorsLoader` mapuje pliki safetensors i kopiuje wagi do pamięci FP16 ([T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](#t6-szczyt-pamięci-przy-długich-promptach-zwalnianie-wag-po-prepacku-ładowanie-z-madv_dontneed-węższe-indeksy)). `Model::forward()` wywołany raz buduje graf: każda metoda `Tensor` alokuje wynik z `MemPool` i dopisuje do globalnej kolejki operator z surowymi wskaźnikami ([T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu)). Konstruktory operatorów GEMM przepakowują wagi do paneli ([T9. Prepacking wag do paneli przy budowie grafu](#t9-prepacking-wag-do-paneli-przy-budowie-grafu)).
2. Pętla: `BatchScheduler` planuje rundę samego prefillu albo samego decode. `ServingRunner` na stałych, przypiętych wątkach odtwarza całą kolejkę z barierą po każdym operatorze ([T20. Bariera po każdym operatorze, stałe wątki robocze i liczba wątków](#t20-bariera-po-każdym-operatorze-stałe-wątki-robocze-i-liczba-wątków)).
3. Warstwa: `LookupRMSMap` (embedding i RMSNorm, tylko w warstwie 0) lub `RMSMap`, potem `MatMul3` (Q, K, V, QK-norm, RoPE, zapis K i V do cache, [T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze)), `Attention` ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)–[T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q), [T18. Podział prefill attention między wątki: wiersze ważone trójkątem albo głowy](#t18-podział-prefill-attention-między-wątki-wiersze-ważone-trójkątem-albo-głowy), [T19. Kernel decode attention: online softmax w blokach po 32 klucze](#t19-kernel-decode-attention-online-softmax-w-blokach-po-32-klucze)), `MatMulAdd` (o_proj z residualem, [T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k)), RMSNorm, router i potok MoE ([T11. Potok MoE: gate, up i SiLU w jednym kernelu, down z wagą routingu, scalanie z residualem](#t11-potok-moe-gate-up-i-silu-w-jednym-kernelu-down-z-wagą-routingu-scalanie-z-residualem)–[T14. Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach](#t14-top-k-routera-bitonic-sort-w-rejestrach-kopiec-i-softmax-tylko-po-wybranych-ekspertach)). W ostatniej warstwie dalej liczony jest tylko ostatni token ([T16. Ostatnia warstwa, final norm i LM head tylko dla ostatniego tokenu](#t16-ostatnia-warstwa-final-norm-i-lm-head-tylko-dla-ostatniego-tokenu)).
4. Wyjście: final norm, `MatMulTopK` (LM head z top-k, [T15. LM head z top-k w kopcach wątków bez tensora logitów](#t15-lm-head-z-top-k-w-kopcach-wątków-bez-tensora-logitów)), `TopKSoftmax` z samplingiem.

Pomiary w repozytorium pochodzą prawie wyłącznie z dziennika `docs/design/operators/prefill-decode-jason.md` (po chińsku). Prowadzono go od [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) do sub-commitów merge'a [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3). Główna maszyna to „24 物理核 / 48 逻辑线程” bez nazwy modelu CPU. Druga to „单路 Intel Xeon 6982P-C，32 个物理核、64 个逻辑线程，每核 2 MiB L2”. Typowy test to batch 1, 48 wątków, 4 000 albo 10 001 tokenów wejścia. Opisy commitów i PR prawie nie mają liczb; wyjątki to [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4), [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) i [`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae). Dziennik miejscami rozjeżdża się z kodem: nadal opisuje natywne attention jako domyślne, choć od [`bf9617376382`](https://github.com/lucienhuangfu/eLLM/commit/bf96173763821247e1dc2d60dcfd5b31dcd74fe8) domyślny jest BRGEMM.

## Przydatność dla unpolar

HEAD eLLM jest na AGPL-3.0, więc z niego do unpolar (llama.cpp na MIT, basal na Apache-2.0, aplikacja w App Store) można przenosić pomysły, nie kod (D14). Interpretacja: commity sprzed 2026-09-04 były publikowane z plikiem `LICENSE` Apache-2.0, więc ich kod mógłby przejść kryterium D14; o tym musi zdecydować właściciel, a w praktyce nic z eLLM nie nadaje się do przeniesienia wprost. Profil unpolar pochodzi z 2026-12-03, czyli jest aktualny.

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu) | częściowa | unpolar dzieli prompt na `n_ubatch` 64 albo 128; przy 128 jest o 13% szybszy, ale szczyt rośnie z 118,93 MB do 127,68 MB przy limicie 130 MB (M27i), więc lekcja „mniej przejść po wagach” rozbija się o pamięć |
| [T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v) | brak | AMX-FP16 i `libtorch_cpu.so` istnieją tylko na x86; iOS liczy na ARM CPU |
| [T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](#t3-zadania-attention-po-głowie-q-i-bloku-wierszy-przydział-lpt-i-przycinanie-kolumn-causal) | brak | `flash_attn_ext_tiled` w ggml b12110 już pomija kafle w pełni zamaskowane i rozdziela kawałki dynamicznie |
| [T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2) | brak | dotyczy kafli BRGEMM na x86; w `qwen35` attention ma tylko 6 z 24 warstw |
| [T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q) | brak | kernel x86 FP16; K i V jednej warstwy unpolar to ok. 2,1 MB (12,6 MB na 6 warstw przy `n_ctx` 1 024), więc ponowne odczyty i tak trafiają w cache |
| [T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](#t6-szczyt-pamięci-przy-długich-promptach-zwalnianie-wag-po-prepacku-ładowanie-z-madv_dontneed-węższe-indeksy) | brak | unpolar mapuje GGUF bez kopii i bez repackingu, nie ma MoE, a ggml na Apple już oddaje bufory przez `vm_deallocate` |
| [T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k) | częściowa | ggml-cpu b12110 fuzuje tylko `RMS_NORM + MUL`; residual po każdej projekcji to osobny węzeł `ADD`, ale zysk szacunkowo poniżej 1% czasu elementu |
| [T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze) | brak | QK-norm i RoPE dotyczą 6 z 24 warstw, a prefill unpolar liczy GEMM w Accelerate, gdzie nie ma miejsca na epilog |
| [T9. Prepacking wag do paneli przy budowie grafu](#t9-prepacking-wag-do-paneli-przy-budowie-grafu) | brak | repacking wag w pamięci jest wykluczony (PERF-08, `use_extra_bufts = false`) |
| [T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli) | brak | kernel x86 z akumulacją FP16, a odczyty unpolar muszą zostać w 0,01 od referencji |
| [T11. Potok MoE: gate, up i SiLU w jednym kernelu, down z wagą routingu, scalanie z residualem](#t11-potok-moe-gate-up-i-silu-w-jednym-kernelu-down-z-wagą-routingu-scalanie-z-residualem) | brak | `basal-omni-pico` ma architekturę `qwen35`, model gęsty bez ekspertów |
| [T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](#t12-kolejka-tokenów-dla-każdego-eksperta-i-płaska-przestrzeń-zadań) | brak | model gęsty, nie ma routingu |
| [T13. Gather wierszy A po identyfikatorze tokenu zamiast pakowania kafla A](#t13-gather-wierszy-a-po-identyfikatorze-tokenu-zamiast-pakowania-kafla-a) | brak | gather dotyczy tokenów rozesłanych do ekspertów MoE |
| [T14. Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach](#t14-top-k-routera-bitonic-sort-w-rejestrach-kopiec-i-softmax-tylko-po-wybranych-ekspertach) | brak | model gęsty, nie ma routera |
| [T15. LM head z top-k w kopcach wątków bez tensora logitów](#t15-lm-head-z-top-k-w-kopcach-wątków-bez-tensora-logitów) | brak | unpolar nic nie generuje i potrzebuje softmaxu po logitach kodów opcji, nie top-k |
| [T16. Ostatnia warstwa, final norm i LM head tylko dla ostatniego tokenu](#t16-ostatnia-warstwa-final-norm-i-lm-head-tylko-dla-ostatniego-tokenu) | brak | llama.cpp wybiera wiersze wyjścia przez `inp_out_ids` przed final norm i LM head |
| [T17. Statyczny KV cache na warstwę bez stronicowania](#t17-statyczny-kv-cache-na-warstwę-bez-stronicowania) | brak | llama.cpp też prealokuje KV cache na warstwę; zapis stanu sekwencji na iOS jest zabroniony (PERF-08) |
| [T18. Podział prefill attention między wątki: wiersze ważone trójkątem albo głowy](#t18-podział-prefill-attention-między-wątki-wiersze-ważone-trójkątem-albo-głowy) | brak | ggml dzieli attention na kawałki pobierane dynamicznie przez wątki |
| [T19. Kernel decode attention: online softmax w blokach po 32 klucze](#t19-kernel-decode-attention-online-softmax-w-blokach-po-32-klucze) | brak | dotyczy decode, a unpolar liczy tylko prefill |
| [T20. Bariera po każdym operatorze, stałe wątki robocze i liczba wątków](#t20-bariera-po-każdym-operatorze-stałe-wątki-robocze-i-liczba-wątków) | brak | pula wątków ggml już kręci się na barierze; 2× w eLLM to naprawa wykonania szeregowego, a Apple nie ma SMT |
| [T21. Flagi kompilacji pod procesor docelowy, fat LTO i jeden codegen unit](#t21-flagi-kompilacji-pod-procesor-docelowy-fat-lto-i-jeden-codegen-unit) | częściowa | skrypt XCFramework w llama.cpp buduje z `GGML_NATIVE=OFF` bez `GGML_CPU_ARM_ARCH`; czy kernel Q8_0 ma `dotprod` i `i8mm`, trzeba sprawdzić, ale GEMM-y prefillu idą głównie przez Accelerate |
| [T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](#t22-profil-czasu-pracy-i-czekania-na-barierze-dla-każdego-operatora-oraz-dziennik-pomiarów) | częściowa | podział czasu operatora na pracę i czekanie na barierze pokazałby, ile tracą 4 wątki na rdzeniach P i E iPhone'a |

## Oś czasu optymalizacji

- **2025-06 – 2025-09: szkielet.** [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) publikuje kod ze statycznym grafem, alokatorem i barierą spin, a do tego niedokończone kernele AVX-512 FP16 z flash attention dla decode. Kernel `matmul_block` z tego commitu jest opisany jako nieprzetestowany. PR [#7](https://github.com/lucienhuangfu/eLLM/pull/7) ([`4db3c28a6d27`](https://github.com/lucienhuangfu/eLLM/commit/4db3c28a6d2738ee5b8db664c9d12bac2cffbd9a)) usuwa wskaźniki dzielone na chunki przy budowie i wprowadza mikrokernel 3×32 typu broadcast ([T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli)). PR [#10](https://github.com/lucienhuangfu/eLLM/pull/10) ([`f0a7ea3058ac`](https://github.com/lucienhuangfu/eLLM/commit/f0a7ea3058acccb7430833305c38a492334930ad)) dodaje blocking w stylu GotoBLAS.
- **2025-10 – 2025-12: operatory MoE i fuzje.** PR [#14](https://github.com/lucienhuangfu/eLLM/pull/14) ([`4c9bc928cdd6`](https://github.com/lucienhuangfu/eLLM/commit/4c9bc928cdd67c9cfea00dd0c59d533ae198bd7b)) zarysowuje `MatMul3`, `MatMulAdd`, `MatMulTopK` i kernel gate+up+SiLU. PR [#16](https://github.com/lucienhuangfu/eLLM/pull/16) i [#17](https://github.com/lucienhuangfu/eLLM/pull/17) dodają top-k routera z bitonic sort i kopcem ([T14. Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach](#t14-top-k-routera-bitonic-sort-w-rejestrach-kopiec-i-softmax-tylko-po-wybranych-ekspertach)), PR [#20](https://github.com/lucienhuangfu/eLLM/pull/20) ([`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db)) pierwsze działające `MatMulAdd`, `MatMulTopK` i down MoE.
- **2026-01 – 2026-04: prepacking i scheduler.** PR [#28](https://github.com/lucienhuangfu/eLLM/pull/28) usuwa transpozycję wag. Merge [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca) przenosi pakowanie wag do konstruktorów ([T9. Prepacking wag do paneli przy budowie grafu](#t9-prepacking-wag-do-paneli-przy-budowie-grafu)) i ustawia flagi `target-cpu=native` w profilu release ([T21. Flagi kompilacji pod procesor docelowy, fat LTO i jeden codegen unit](#t21-flagi-kompilacji-pod-procesor-docelowy-fat-lto-i-jeden-codegen-unit)). Merge [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4) wnosi `BatchScheduler`, podział attention ważony trójkątem ([T18. Podział prefill attention między wątki: wiersze ważone trójkątem albo głowy](#t18-podział-prefill-attention-między-wątki-wiersze-ważone-trójkątem-albo-głowy)) i `LiftVector` ([T16. Ostatnia warstwa, final norm i LM head tylko dla ostatniego tokenu](#t16-ostatnia-warstwa-final-norm-i-lm-head-tylko-dla-ostatniego-tokenu)).
- **2026-05: porządkowanie pamięci i poprawność.** PR [#38](https://github.com/lucienhuangfu/eLLM/pull/38) wprowadza `MemPool`, PR [#34](https://github.com/lucienhuangfu/eLLM/pull/34) kolejkę routingu ([T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](#t12-kolejka-tokenów-dla-każdego-eksperta-i-płaska-przestrzeń-zadań)), PR [#36](https://github.com/lucienhuangfu/eLLM/pull/36) prototyp AMX (nieużywany). PR [#40](https://github.com/lucienhuangfu/eLLM/pull/40) dodaje kernel block flash attention, a PR [#41](https://github.com/lucienhuangfu/eLLM/pull/41) naprawia KV cache współdzielony przez wszystkie warstwy ([T17. Statyczny KV cache na warstwę bez stronicowania](#t17-statyczny-kv-cache-na-warstwę-bez-stronicowania)).
- **2026-06: przyspieszanie prefillu z profilem.** [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4) naprawia wykonanie szeregowe w runtime tokio (1,40 s → 694 ms, [T20. Bariera po każdym operatorze, stałe wątki robocze i liczba wątków](#t20-bariera-po-każdym-operatorze-stałe-wątki-robocze-i-liczba-wątków)). [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) („Prefill accelerate”) dodaje kernel GQA8 ([T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q)), szybką ścieżkę `MatMul3` i profil operatorów ([T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](#t22-profil-czasu-pracy-i-czekania-na-barierze-dla-każdego-operatora-oraz-dziennik-pomiarów)). [`a77bf0dae089`](https://github.com/lucienhuangfu/eLLM/commit/a77bf0dae0890bd21dfa0e766d2fefb50e14d542), [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) i [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) usuwają pakowanie A w MoE ([T13. Gather wierszy A po identyfikatorze tokenu zamiast pakowania kafla A](#t13-gather-wierszy-a-po-identyfikatorze-tokenu-zamiast-pakowania-kafla-a)) i zerowanie akumulatorów ([T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k), [T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze)) oraz zakładają dziennik pomiarów.
- **2026-06-23 – 2026-09-03 (w mainline jako merge [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)): attention i pamięć.** Strojenie GQA8 ([`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)) i backend BRGEMM ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v), [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc)). Potem LPT i przycinanie causal ([T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](#t3-zadania-attention-po-głowie-q-i-bloku-wierszy-przydział-lpt-i-przycinanie-kolumn-causal)) oraz bloki pod L2 ([T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2)) w [`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13). Na koniec redukcja szczytu RSS ([T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](#t6-szczyt-pamięci-przy-długich-promptach-zwalnianie-wag-po-prepacku-ładowanie-z-madv_dontneed-węższe-indeksy), [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b), [`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae)) i BRGEMM domyślnie włączony ([`bf9617376382`](https://github.com/lucienhuangfu/eLLM/commit/bf96173763821247e1dc2d60dcfd5b31dcd74fe8)).
- **2026-09-04 – 2026-09-05:** wydanie v0.0.3, zmiana licencji na AGPL-3.0 i aktualizacja dokumentacji, bez zmian w kodzie wydajności.

## Techniki

### T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu

![T1: Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](lucienhuangfu--ellm/t1.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) wprowadzenie (kolejka operatorów, pula buforów po nazwie), [`4db3c28a6d27`](https://github.com/lucienhuangfu/eLLM/commit/4db3c28a6d2738ee5b8db664c9d12bac2cffbd9a) zakresy wierszy liczone w czasie wykonania, [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4) `BatchScheduler` i plasterki sekwencji, [`562dc24a60c5`](https://github.com/lucienhuangfu/eLLM/commit/562dc24a60c58aeef962e9a0faa78825172b53be) `chunk_size` oddzielony od `sequence_length`, [`aedbc0e95301`](https://github.com/lucienhuangfu/eLLM/commit/aedbc0e9530134fbcdbbd1eed76795292690efa8) pomiar w `benchmark.md` |
| PR | [#7](https://github.com/lucienhuangfu/eLLM/pull/7), [#38](https://github.com/lucienhuangfu/eLLM/pull/38) |
| unpolar | **częściowa**: `n_ubatch` 128 jest o 13% szybszy niż 64, ale zostawia 2,32 MB zapasu pod 130 MB (M27i) |

**Problem.** Silniki serwerowe dzielą długi prompt na chunki (SGLang CPU domyślnie po 23 000 tokenów). Każdy chunk to osobny przebieg przez wszystkie warstwy, więc wagi są czytane z pamięci tyle razy, ile jest chunków, a graf jest planowany od nowa.

**Mechanizm.** `Model::forward()` wywołuje się raz przy starcie i nic nie liczy. Każda metoda `Tensor` (`src/tensor/matmul.rs`, `moe.rs`, `ops.rs`) alokuje wynik przez `Tensor::from_mem_pool(shape, name)` i dopisuje do globalnej kolejki `GLOBAL_OPERATOR_QUEUE_F16` operator z surowymi wskaźnikami do wejść, wag i wyjść. `ServingRunner` odtwarza tę samą kolejkę w każdej rundzie i podaje operatorom tylko liczby aktywnych tokenów (`prefill_size`, `decode_size`) oraz listy plasterków (`SequenceSlice`). Aktywacje to płaski widok `[chunk_size, hidden]`, a KV cache ma układ `[sequence_length, batch, kv_dim]`, w którym para (pozycja, slot) ma zawsze ten sam adres. README nazywa to „dimension-first layout”. Dzięki temu jeden graf obsługuje każdą długość wejścia do maksimum. `MemPool` przydziela bufory po nazwie: pośrednie tensory warstw o tej samej nazwie bez prefiksu warstwy (`model.layers.N.`) dostają jeden bufor wspólny dla 48 warstw, a wagi i KV cache mają własne. Binarny `qwen3_coder_30b_a3b` ustawia `chunk_size = total_input + batch_size * max_output_tokens`, więc cały prompt idzie w jednej rundzie. Serwer domyślnie ma `ELLM_CHUNK_SIZE` i `ELLM_SEQUENCE_LENGTH` równe 50 100.

**Efekt.** `benchmark.md` ([`aedbc0e95301`](https://github.com/lucienhuangfu/eLLM/commit/aedbc0e9530134fbcdbbd1eed76795292690efa8)): Xeon 6982P-C, VM z 48 rdzeniami, Qwen3-Coder-30B-A3B FP16, batch 1, eLLM z „`chunk size = 200,000`”, SGLang CPU z „`chunk size = 23,000` (default)” albo bez chunków. TTFT dla 10 000 … 50 000 tokenów: eLLM „[30.438, 71.072, 118.110, 184.809, 249.337]”, SGLang z chunkami „[34.250, 90.689, 139.259, 251.849, 430.946]”, SGLang bez chunków „[34.114, 75.433, 123.519, 182.629, 255.085]”. Tekst: „**12%–73% faster** than the chunked CPU baseline”, a wobec wersji bez chunków „maximum gap of about 12%” i przewaga SGLang o ok. 1% przy 40 000. README obiecuje „roughly **two orders of magnitude** of performance improvement over existing CPU inference frameworks”, ale żaden plik w repozytorium tego nie mierzy. Interpretacja: największą część przewagi nad SGLang z chunkami daje brak skoków na granicach chunków (430,9 s wobec 249,3 s przy 50 000), a nie sam statyczny graf.

**Koszty i ograniczenia.** Bufory są zwymiarowane na maksimum ustalone przy starcie, nie na żądanie. Dziennik ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)): „40000 input / 512 output 已经确认不是命令行长度问题，而是静态图 / sequence 相关内存压力导致进程在 build / prefill 前后被 OOM kill”. Na maszynie z 64 wątkami ([`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda)): „60k 测试被 OOM killer 终止”. Budowa grafu bez ładowania wag trwała 24,588 s przy 10 001 tokenów ([`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b)), więc projekt zakłada długo żyjący serwer. Współdzielenie buforów po nazwie jest kruche. Przed [`29738e0f8215`](https://github.com/lucienhuangfu/eLLM/commit/29738e0f8215948b4b8903519924822475500832) K i V wszystkich warstw trafiały do jednego bufora, bo ich nazwy pasowały do klasy współdzielonej ([T17. Statyczny KV cache na warstwę bez stronicowania](#t17-statyczny-kv-cache-na-warstwę-bez-stronicowania)). Prefill całego promptu blokuje decode innych sekwencji na cały czas trwania rundy, bo runda nie miesza trybów.

**Jak przenieść do innych silników.** Wzór pasuje do serwerów z przewidywalną maksymalną długością i dużą pamięcią: zbuduj graf raz na maksimum, adresuj tokeny przez plasterki, a nie przez kształt grafu, i nie dziel promptu, jeśli aktywacje dla całości mieszczą się w RAM. Na urządzeniach mobilnych warto przenieść samą obserwację: każdy dodatkowy `ubatch` w prefillu to kolejne przejście po wszystkich wagach.

**Przydatność dla unpolar.** Częściowa. Element unpolar to do ok. 1 000 tokenów liczonych w `ubatch` po 64 albo 128 tokenów. llama.cpp z `GGML_BLAS=ON` oddaje `MUL_MAT` z co najmniej 32 tokenami do Accelerate, a `ggml-blas` przed każdym `cblas_sgemm` dekwantyzuje macierz Q8_0 do FP32 w `work_data` (kod b12110). Interpretacja: liczba takich dekwantyzacji i przejść po wagach rośnie z liczbą `ubatch`-y, co tłumaczy zmierzone przyspieszenie 13% przy `n_ubatch` 128 (M27i). eLLM rozwiązuje to pamięcią, której unpolar nie ma: 128 daje szczyt 127,68 MB przy limicie 130 MB. Kolejny krok to nie kopiowanie eLLM, tylko odzyskanie marginesu gdzie indziej (słownik 14,7 MB, alokator 10 MB) i pomiar `n_ubatch` 128 oraz 256 na iPhonie Air: trzy świeże procesy, szczyt `phys_footprint`, ms na element.

### T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V

![T2: Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](lucienhuangfu--ellm/t2.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc) wprowadzenie backendu i wspólnego prepacku, [`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda) wyszukiwanie `libtorch_cpu.so`, [`bf9617376382`](https://github.com/lucienhuangfu/eLLM/commit/bf96173763821247e1dc2d60dcfd5b31dcd74fe8) domyślnie włączony (wszystkie w mainline jako [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | brak (merge gałęzi `develop`) |
| unpolar | **brak**: AMX-FP16 i LibTorch tylko na x86 |

**Problem.** Natywne attention eLLM liczy iloczyny QK i P×V instrukcjami AVX-512 FP16 wiersz po wierszu. Przy 10 000 tokenów attention było największym kosztem prefillu, a SGLang na tej samej maszynie był szybszy dzięki kernelom BRGEMM na AMX.

**Mechanizm.** `src/kernel/x86_64/f16_512/brgemm_attention.rs` ładuje `libtorch_cpu.so` przez `dlopen` i pobiera przez `dlsym` symbol `_ZN2at6native7cpublas6brgemmEllllllbPKN3c104HalfES5_Pfb` (`at::native::cpublas::brgemm` dla `c10::Half`). Backend działa, gdy procesor ma AMX-FP16, a zmienne `ONEDNN_MAX_CPU_ISA` i `DNNL_MAX_CPU_ISA` go nie ograniczają; inaczej `Attention::new` wypisuje ostrzeżenie i wraca do kernela natywnego. Dla bloku wierszy (tylko `row_count > 1`) pierwsze wywołanie BRGEMM liczy `Q × packedK` do wyników FP32, `softmax_row` robi online softmax w FP32 z wielomianowym `exp` wziętym z `vec.h` SGLang i zapisuje prawdopodobieństwa jako FP16, drugie wywołanie liczy `P × packedV` do akumulatora FP32. Na końcu wynik jest dzielony przez mianownik i zapisany jako FP16. K i V jednej głowy KV są pakowane do układu VNNI raz dla całego widocznego zakresu i współdzielone: `SharedCache` trzyma `Arc<OnceLock<Arc<PackedKv>>>`, pierwszy wątek głowy Q pakuje, siedem pozostałych z tej samej grupy GQA czeka na wynik. Klucz cache to wskaźniki, strides, długość, `head_size` i odcisk z 8 wartości FP16. Gdy kluczy jest 8, mapa jest czyszczona.

**Efekt.** Dziennik ([`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc)), 10 000 tokenów, 16 tokenów wyjścia, batch 1, 48 wątków, Qwen3-Coder-30B-A3B. TTFT i attention (run, barrier, suma):

- „BRGEMM 初版”: 40.909s, 13.5625s, 2.1743s, 15.7368s;
- „完整 K/V prepack”: 39.400s, 6.4131s, 7.7852s, 14.1983s;
- „GQA8 共享 prepack”: **38.309s**, 11.8797s, 1.5539s, **13.4336s**.

Podsumowanie: „从原生 eLLM 45.193s 到共享 prepack 38.309s，10k TTFT 累计下降约 15.2%”. Rozkład czasu wątków przy 20 000 tokenów ([`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda)): „PV BRGEMM 约 42%、QK BRGEMM 约 35%、online softmax 约 20%、packed KV/cache 约 3%”.

**Koszty i ograniczenia.** Pamięć: „RSS 增加约 824 MiB，符合每层保留 4 个 KV head packed K/V 的预期” (174 949 372 KiB → 175 792 968 KiB). Wymaga AMX-FP16 i zainstalowanego PyTorcha, a symbol C++ wołany przez `dlsym` zepsuje się przy zmianie ABI LibTorch. Precyzja jest lepsza niż w reszcie silnika: wyniki QK, maksimum, mianownik i akumulator P×V są w FP32, test porównuje z referencją FP32 z tolerancją `8e-4`. Interpretacja z kodu: odcisk z 8 wartości nie wykryje zmiany treści pod tym samym adresem i długością, a każdy nowy chunk prefillu ma inną długość, więc pakuje K i V od pozycji 0. Odrzucone warianty są w sekcji „Ślepe zaułki i regresje”.

**Jak przenieść do innych silników.** Na x86 z AMX opłaca się delegować dwa GEMM-y attention do gotowego mikrokernela BRGEMM, a softmax, maskę i harmonogram zostawić u siebie. Wspólny prepack dla grupy GQA zmniejsza pakowanie z 8 do 1 razy na głowę KV. Ma sens, gdy pamięć na kopię K i V jest tania.

**Przydatność dla unpolar.** Brak. AMX-FP16 i LibTorch istnieją tylko na x86, a iOS liczy attention na ARM CPU. Mac używa Metalu. W `qwen35` attention ma tylko 6 z 24 warstw.

### T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal

![T3: Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](lucienhuangfu--ellm/t3.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13) zadania (głowa Q, blok wierszy), LPT, przycinanie causal; [`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda) rotacja głów; [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) rotacja wyłączona (oba w [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | brak |
| unpolar | **brak**: ggml b12110 już pomija kafle w pełni zamaskowane i rozdziela pracę dynamicznie |

**Problem.** Pierwsza wersja BRGEMM szła ścieżką „head split”, bo przy blokach 512 wierszy 10 008 tokenów daje 20 bloków, mniej niż 48 wątków. Pracowało co najwyżej 32 wątki (32 głowy Q). Do tego BRGEMM liczył QK i P×V aż do końca sekwencji, choć maska causal zerowała połowę trójkąta.

**Mechanizm.** `run_head_row_split` w `src/operators/attention/attention.rs` tworzy zadania `ceil(len / row_step)` bloków wierszy × 32 głowy Q. Przydział LPT (longest processing time): bloki od ostatniego do pierwszego, waga zadania `rows × key_end`, każde zadanie trafia do wątku z najmniejszym dotychczasowym obciążeniem. Każdy wątek powtarza tę samą deterministyczną pętlę i wykonuje tylko swoje zadania, bez wspólnej kolejki. Przycinanie kolumn: `key_end = min(sequence_index + visible_row_end, col_end)`, czyli blok kończy się na ostatnim kluczu widocznym dla ostatniego wiersza bloku (jak `min(m + m_size, seqlen_k)` w SGLang). Dokładną maskę wiersz po wierszu nadal stosuje `softmax_row` przez `valid_cols`.

**Efekt.** Dziennik ([`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13)), batch 1, 48 wątków, 16 tokenów wyjścia, TTFT i attention run+barrier:

- 5 000 tokenów: „共享 prepack、纯 head-split | 17.452s | 3.784955s” → „`Q head × row block` | 16.975s | 3.066401s” → „causal 裁剪和负载均衡，旧 `512×768` | 15.299s | 1.751839s”;
- 10 000 tokenów: „旧共享 prepack、纯 head-split | 38.309s | 13.4336s” → „causal 裁剪和负载均衡，旧 `512×768` | 32.786s | 6.155484s”;
- „Attention barrier 从 1.875085s 降至 0.150176s，减少约 92.0%”.

Rotacja kolejności głów między blokami ([`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda)) dała na 32-rdzeniowym Xeonie 6982P-C przy 20 000 tokenów 15.836207s → 14.919573s (razem z blokiem 160×448). Na maszynie 24/48 ([`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b)): „没有可测收益。组合 TTFT 均值则从 30.518s 上升到 31.509s”, więc domyślnie jest wyłączona.

**Koszty i ograniczenia.** Waga LPT to prostokąt, nie dokładny trójkąt w bloku. Osiem głów Q jednej głowy KV może trafić do ośmiu wątków, więc ponowne użycie K i V opiera się na wspólnej kopii w L3. Najlepsze ustawienie zależy od maszyny, co pokazuje rotacja.

**Jak przenieść do innych silników.** Dla attention causal na CPU: zadania o drobnym ziarnie (głowa × blok wierszy), przycinanie zakresu kluczy na poziomie bloku i statyczny przydział od najcięższych zadań. Statyczny LPT jest dobry, gdy wątki są jednakowe; na rdzeniach heterogenicznych (P i E) lepsza jest dynamiczna kolejka.

**Przydatność dla unpolar.** Brak. `ggml_compute_forward_flash_attn_ext_tiled` w b12110 sprawdza, czy maska całego kafla to `-INFINITY`, i pomija taki kafel (`can_skip`). Kawałki pracy rozdziela licznik `ggml_threadpool_chunk_add`; Interpretacja: dynamiczny podział z natury lepiej znosi rdzenie o różnej szybkości (P i E w iPhonie) niż statyczny LPT.

### T4. Rozmiar bloków BRGEMM dobrany do budżetu L2

![T4: Rozmiar bloków BRGEMM dobrany do budżetu L2](lucienhuangfu--ellm/t4.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc) przedziały długości z SGLang, [`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13) 160×384, [`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda) 160×448 dla maszyny 32-rdzeniowej, [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) powrót do 160×384 (wszystkie w [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | brak |
| unpolar | **brak**: dotyczy kafli BRGEMM na x86 |

**Problem.** Bloki wzięte z SGLang (512 wierszy × 768 kolumn dla długich sekwencji) potrzebowały ok. 2,5 MiB przestrzeni roboczej na wątek, więcej niż 2 MiB L2 na rdzeń. Dwa wątki SMT na jednym rdzeniu wypychały sobie dane.

**Mechanizm.** Dziennik podaje wzór na przestrzeń roboczą jednego wątku: „workspace_bytes = M × (8 + 6N + 4Kv)” (wynik QK w FP32, prawdopodobieństwo w FP16, akumulator FP32, maksimum i mianownik). Cel to ok. 25% L2 na wątek, żeby zostało miejsce na drugi wątek SMT, blok Q i bieżący blok K i V. `Attention::new` wybiera `(row_step, col_step)` z pojemności KV (`sequence_length`); zmienne `ELLM_ATTENTION_BRGEMM_ROW_STEP` i `ELLM_ATTENTION_BRGEMM_COL_STEP` nadpisują wybór.

**Efekt.** Przegląd dla 5 000 tokenów ([`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13)), TTFT i attention run+barrier: „`512×768` | 约 2.50 MiB | 15.299s | 1.751839s”, „`128×512` | 约 449 KiB | 15.505s | 1.591302s”, „`160×384` | 约 441 KiB | 15.475s | **1.541649s**”, „`256×256` | 约 514 KiB | 15.563s | 1.831801s”. Dla 10 000 tokenów: „TTFT 从 32.786s 降至 31.920s，减少 0.866s，约 2.6%”, attention „相对 6.155484s 减少约 8.3%”. Narastająco od czystego head split: „最终 TTFT 累计减少约 16.7%，Attention wall time 累计减少约 58.0%”. SGLang na tej maszynie: „37.600s | 5.467619s”. Mniejsze bloki zmieniły też wynik dla SMT: „48线程 wall 为5.645829s，反而比24核的 5.900723s快约4.3%”.

**Koszty i ograniczenia.** „缓存预算只是候选生成规则，不能替代实际 AMX/BRGEMM 测量”: najlepsze N to 384 na maszynie 24/48 i 448 na 32/64. Interpretacja z kodu: rozmiar bloku zależy od pojemności KV, nie od długości promptu, więc w serwerze (pojemność 50 100) każdy prefill używa 160×384.

**Jak przenieść do innych silników.** Licz przestrzeń roboczą kafla z typów danych i rozmiaru L2 na wątek, generuj z tego kandydatów i wybieraj pomiarem, osobno dla każdej maszyny docelowej.

**Przydatność dla unpolar.** Brak. Bloki dotyczą BRGEMM na x86. ggml ma stałe kafle `ggml_fa_tile_config`, a attention to 6 z 24 warstw `qwen35`, więc strojenie ich dla iPhone'a dałoby mały zysk na całym elemencie.

### T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q

![T5: Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](lucienhuangfu--ellm/t5.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) wprowadzenie `block_flash_attention_gqa8`, [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56) Q w rejestrach, akumulacja V blokami, wagi w układzie per głowa (w [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | brak |
| unpolar | **brak**: kernel x86 FP16, a K i V jednej warstwy unpolar mieszczą się w cache |

**Problem.** Qwen3-Coder-30B-A3B ma 32 głowy Q i 4 głowy KV (GQA 8). Kernel liczący każdą głowę Q osobno czytał każdy wiersz K i V osiem razy dla tego samego wiersza zapytania.

**Mechanizm.** `block_flash_attention_gqa8` (`src/kernel/x86_64/f16_512/flash_attention.rs`) dla wiersza zapytania i głowy KV: wiersz K jest ładowany raz, konwertowany do FP32 i mnożony z ośmioma głowami Q (`dot_product_gqa8_preloaded_q128_avx512`, Q osiem głów × 128 skonwertowane do FP32 raz na wiersz). Dla każdej głowy `exp512` na 32 wynikach i normalizacja, wagi w tablicy `weights_by_head[head][32]`. Potem dla każdego z czterech kawałków 32 wymiarów głowy wyjścia ośmiu głów siedzą w rejestrach, a pętla po 32 wierszach V robi jeden odczyt V i osiem FMA. `run_sequence_split` wybiera ten kernel, gdy `attention_heads_per_kv == 8`.

**Efekt.** Dziennik ([`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)), 4 000 tokenów, 16 tokenów wyjścia, 48 wątków; first token, attention run, attention barrier, generate(16):

- „优化前参考 | 15.624s | 4.263051s | 1.067415s | 18.894s”;
- „Q preload 后 | 13.763s | 3.038789s | 0.870444s | 17.064s”;
- „Q preload + value block | 13.279s | 2.681648s | 0.630918s | 16.673s”;
- „+ softmax head-major weights | 13.307s | 2.474897s | 0.526439s | 16.607s”.

Profil kernela przed strojeniem: „GQA8 QK | 135.643291s | 60.5%”, „GQA8 softmax | 27.366722s | 12.2%”, „GQA8 value accumulate | 61.001012s | 27.2%”. Sam [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) nie podaje liczb.

**Koszty i ograniczenia.** Tylko dla GQA dokładnie 8, ścieżki z Q w rejestrach tylko dla `head_dim` 128. Precyzja: iloczyn QK w FP32, reszta (wyniki, `exp`, mianownik, wyjście przeskalowywane co 32 klucze) w FP16. Od [`bf9617376382`](https://github.com/lucienhuangfu/eLLM/commit/bf96173763821247e1dc2d60dcfd5b31dcd74fe8) długi prefill idzie przez BRGEMM ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)), więc ten kernel działa tylko bez AMX-FP16 albo bez LibTorch. Odpowiednik dla decode był wolniejszy: „单纯 GQA8 decode group 让 attention 从约 `0.0385s` 变为约 `0.0482s`。原因是它只暴露 4 个 `kv_head` task” (dziennik, [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)).

**Jak przenieść do innych silników.** W GQA licz wszystkie głowy Q grupy w jednym przejściu po K i V, gdy wymiar wierszy (prefill) daje dość równoległości. W decode ta sama fuzja zmniejsza liczbę zadań do liczby głów KV i może przegrać z równoległością.

**Przydatność dla unpolar.** Brak. Kernel jest na AVX-512 FP16. W unpolar KV cache to 12,6 MB na 6 warstw przy `n_ctx` 1 024, czyli ok. 2,1 MB na warstwę (K i V razem), więc kolejne głowy Q czytają K i V z cache, a nie z DRAM.

### T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy

![T6: Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](lucienhuangfu--ellm/t6.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`87cb7392daca`](https://github.com/lucienhuangfu/eLLM/commit/87cb7392daca86d6a4d99e9b87886e3f84596737) równoległe ładowanie plików (w [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728)), [`621782ed1f22`](https://github.com/lucienhuangfu/eLLM/commit/621782ed1f22457333298b6af977afac7948426b) zwalnianie oryginałów po prepacku, `alloc_zeroed`, `MADV_HUGEPAGE`; [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) ładowanie wyrównane, `MADV_DONTNEED`, mapowania tymczasowe, pomiar; [`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae) indeksy `u32` i `u8` (trzy ostatnie w [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | [#44](https://github.com/lucienhuangfu/eLLM/pull/44) |
| unpolar | **brak**: unpolar mapuje GGUF bez kopii i bez repackingu, a ggml na Apple już oddaje bufory przez `vm_deallocate` |

**Problem.** Przy 10 001 tokenów proces miał peak RSS 175 684 040 KiB (ok. 167,5 GiB) przy wagach FP16 rzędu 57 GiB. Interpretacja: w szczycie żyły jednocześnie wektory z loadera, kopie w puli, przepakowane panele i strony pliku zmapowanego do procesu.

**Mechanizm.**

1. Loader (`src/runtime/io/safetensors_loader.rs`) mapuje pliki safetensors i kopiuje każdy tensor do pamięci FP16. Pliki ładują osobne wątki, po jednym na plik (`ELLM_LOAD_THREADS`, domyślnie 16).
2. Od [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) tensory trafiają wprost do `AlignedBox` z anonimowego `mmap` (`allocate_transient`). Po skopiowaniu tensora `release_consumed_mapping()` woła `madvise(MADV_DONTNEED)` na zużytym zakresie pliku (od 1 MiB), a `MemPool::new_strict_aligned` przejmuje bufory bez kopii.
3. Konstruktory GEMM pakują wagi ([T9. Prepacking wag do paneli przy budowie grafu](#t9-prepacking-wag-do-paneli-przy-budowie-grafu)), po czym `pool.remove(&weight.tensor_name)` zwalnia oryginał ([`621782ed1f22`](https://github.com/lucienhuangfu/eLLM/commit/621782ed1f22457333298b6af977afac7948426b)).
4. W MoE ([`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae)) prywatne bufory routingu każdego wątku zmieniają typ indeksu tokenu z `usize` na `u32`, slotu z `usize` na `u8`, a rozmiar z `num_experts × capacity` na `num_tokens × num_topk`.

**Efekt.** Opis [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) (`ELLM_ATTENTION_BACKEND=brgemm`, 48 wątków, batch 1, 10 001 tokenów):

- „Peak RSS: 175,684,040 KiB -> 72,908,220 KiB -98.0 GiB / -58.5%”;
- „Graph construction excluding weight loading: 42.216s -> 24.588s -17.628s / -41.8%”;
- „First token: 32.102s -> 29.524s -2.578s / -8.0%”;
- „Minor page faults: 59,927,705 -> 36,881,785 -38.5%”.

Etapy: „After releasing original Expert weights and fixing Down routing scratch: approximately 117,272,808 KiB”, potem „After aligned loading, incremental mmap reclamation, and transient mappings: 72,908,220 KiB”. Opis [`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae): „Reduce peak memory by approximately 1.89 GiB at 10K tokens”. Interpretacja: 11 B oszczędności na wpis × 80 008 wpisów × 48 wątków × 48 warstw daje 1,89 GiB, więc zysk wynika z tego, że każdy wątek trzymał własną kopię listy.

**Koszty i ograniczenia.** Autorzy zastrzegają: „The baseline run included cold file reads and major page faults, while the final run used warm file cache”, więc czasy ładowania nie są porównywalne. Ładowanie 57 GiB nadal trwało 144,631 s (dziennik, [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)). Wagi są zawsze kopiowane z `mmap`, nigdy z niego czytane. `u32` i `u8` ograniczają liczbę tokenów i top-k (asercje przy konstrukcji).

**Jak przenieść do innych silników.** Gdy silnik kopiuje lub przepakowuje wagi, zwalniaj źródło zaraz po użyciu (`MADV_DONTNEED` na przeczytanym zakresie pliku, `free` oryginału po pakowaniu). Bufory tymczasowe bierz z `mmap`, żeby po zwolnieniu wróciły do systemu, a nie do areny `malloc`. Prywatne kopie per wątek mnożą każdy bajt przez liczbę wątków i warstw, więc dobieraj typy indeksów do zakresu.

**Przydatność dla unpolar.** Brak. unpolar mapuje GGUF (`load_mode = MMAP`) i czyta wagi wprost z mapowania, bez kopii i bez repackingu (mapped weights to 1,0 MB w bilansie iOS). Model nie ma MoE. `ggml_aligned_malloc` w b12110 na Apple już używa `vm_allocate`, z komentarzem „libmalloc can keep freed pages in the process footprint, vm_deallocate returns them at once”.

### T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K

![T7: MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](lucienhuangfu--ellm/t7.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db) `MatMulAdd` jako kopia residualu i GEMM, [`e2d16fdce0f3`](https://github.com/lucienhuangfu/eLLM/commit/e2d16fdce0f32a917dda9855b2e1a9993de2aa03) zwykłe nadpisanie zamiast `tile_copy_3x32`, [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) residual w pierwszym panelu K (pomiar), [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) rozwinięcie dla 3 wierszy |
| PR | [#20](https://github.com/lucienhuangfu/eLLM/pull/20) |
| unpolar | **częściowa**: residual to w ggml osobny węzeł `ADD`, ale zysk szacunkowo poniżej 1% czasu elementu |

**Problem.** Projekcja wyjścia attention (o_proj) kończy się dodaniem residualu. `MatMulAdd` najpierw kopiował residual do bufora wyjścia, a potem GEMM dodawał do niego wynik. Pierwszy panel K czytał więc z powrotem dane, które przed chwilą zapisała kopia.

**Mechanizm.** Od [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) `MatMulAdd::run` (`src/operators/matmul/matmul_add.rs`) dla pierwszego panelu redukcji (`reduction_col_start == 0`) woła `compute_init` albo `compute_rows_init`. Te funkcje ładują akumulatory wprost z kafla residualu, robią FMA po KC i zapisują wynik do wyjścia. Kolejne panele wołają zwykłe `compute`, które czyta wyjście, dodaje i zapisuje. Osobnej pętli kopiującej residual i osobnego operatora dodawania nie ma. Dziennik opisuje to tak: „把 residual 初始化融合进第一个 reduction panel，减少一次独立 copy pass 和一轮 output 读写”.

**Efekt.** Dziennik ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)), 4 000 tokenów, 16 wyjścia, 48 wątków: „MatMulAdd run=1.744402s” wobec „上一轮 `MatMulAdd run=1.883375s`，该算子约下降 `7.4%`”. Autorzy dodają: „同轮 `ExpertsMatMulSilu` 有运行抖动，因此 first token 不能只用这一轮单独判断整体收益”. Po rundzie z [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) czas run+barrier: „2.010s | 1.87-2.01s | ↓ 波动大”.

**Koszty i ograniczenia.** Wyjście i residual to osobne bufory, więc alokacja wyjścia zostaje. Interpretacja: akumulator FP16 startuje od wartości residualu, więc małe składniki GEMM tracą młodsze bity; zestawienie z Hugging Face podaje dla tego operatora „max_err=0.009，f16 合理范围”. Próba cyklicznego przydziału kafli ([`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)) zmniejszyła barierę, ale wydłużyła pracę: run+barrier 1.859852s → 1.950946s, wycofana.

**Jak przenieść do innych silników.** W każdym GEMM, po którym jest dodawanie (residual, bias, LoRA), zainicjuj akumulator drugim składnikiem zamiast zera. W BLAS odpowiada temu `C = residual` i `beta = 1`. W ggml wymaga to fuzji węzłów `MUL_MAT` i `ADD`, jak istniejąca fuzja `RMS_NORM + MUL`.

**Przydatność dla unpolar.** Częściowa. `ggml_cpu_try_fuse_ops` w b12110 zna tylko `RMS_NORM + MUL`, więc każdy residual po projekcji wyjścia i po FFN jest osobnym węzłem `ADD`: dwa na każdą z 24 warstw. Interpretacja i szacunek: przy `n_ubatch` 64 jeden `ADD` działa na tensorach 64 × 1 024 × 4 B = 256 KB, które zwykle są jeszcze w cache; dla promptu 1 000 tokenów to 48 węzłów na każdy z ok. 16 `ubatch`-y, każdy czyta 512 KB i zapisuje 256 KB. Zysk z usunięcia tych przebiegów to raczej poniżej 1% z 1 339 ms. W ścieżce Accelerate fuzja oznaczałaby wywołanie `cblas_sgemm` z `beta = 1` na buforze wstępnie wypełnionym residualem, w `ggml-blas` i w planie grafu. Kolejny krok tylko jeśli tańsze cele się wyczerpią: prototyp fuzji `MUL_MAT + ADD` w `ggml-blas` i pomiar ms na element na iPhonie Air, z kontrolą odczytów w 0,01.

### T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze

![T8: MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](lucienhuangfu--ellm/t8.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`4c9bc928cdd6`](https://github.com/lucienhuangfu/eLLM/commit/4c9bc928cdd67c9cfea00dd0c59d533ae198bd7b) wprowadzenie (kernel 3×128 z RMSNorm i RoPE), [`7d2988b280bc`](https://github.com/lucienhuangfu/eLLM/commit/7d2988b280bca665578136188ed0ed39ed55abdc) tablica RoPE liczona przy budowie, [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db) kernel 3×32, [`7781177b3b93`](https://github.com/lucienhuangfu/eLLM/commit/7781177b3b93ab466c363294db23f1427997690f) zadania (wiersz, głowa) i zapis K i V wprost do cache, [`8c86c4bfaac2`](https://github.com/lucienhuangfu/eLLM/commit/8c86c4bfaac2410a290c45ce921329e2afdf365f) wagi QK-norm i RoPE rotate-half, [`9abf3e0536c9`](https://github.com/lucienhuangfu/eLLM/commit/9abf3e0536c94b3a1b300ae8d03e85d341596b1c) poprawka `sqrt(mean + eps)`, [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) szybka ścieżka prefillu, [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) pierwszy panel bez zerowania i RoPE w AVX-512 |
| PR | [#14](https://github.com/lucienhuangfu/eLLM/pull/14), [#20](https://github.com/lucienhuangfu/eLLM/pull/20), [#38](https://github.com/lucienhuangfu/eLLM/pull/38), [#41](https://github.com/lucienhuangfu/eLLM/pull/41) |
| unpolar | **brak**: QK-norm i RoPE dotyczą 6 z 24 warstw, a GEMM prefillu liczy Accelerate |

**Problem.** Bez fuzji projekcje Q, K i V zapisują 5 120 wartości FP16 na token, potem osobne operacje czytają Q i K do QK-norm, znowu do RoPE, a K i V są kopiowane do KV cache. Każdy krok to przebieg po pamięci i bariera.

**Mechanizm.** `MatMul3` (`src/operators/matmul/matmul3.rs`) dzieli pracę na zadania (kafel 3 wierszy, głowa); na token jest 8 zadań K i V (4 głowy KV) i 32 zadania Q. Zadanie liczy całą głowę 128 kolumn po pełnym K=2048 z przepakowanych paneli, więc RMSNorm widzi wszystkie 128 wartości, gdy są jeszcze w L1. Potem `compute_norm_rope` robi RMSNorm z wagą i RoPE (`rotate_half_rope_avx512`, mnożenie zespolone `_mm512_fmul_pch`) w miejscu. Wiersze K i V trafiają od razu pod adres `(sequence_index * batch_size + batch_index) * stride + head * head_dim` w KV cache, bez osobnego operatora kopiującego. Od [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) pierwszy panel K woła `matmul_update_inplace_3x32_first`, w którym akumulatory startują od zera w rejestrach, więc znika skalarne zerowanie głowy przed GEMM.

**Efekt.** Dziennik ([`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922)): „**MatMul3 wall clock**：Baseline 2.829s → 2.750s（-2.8%），多轮 profile 一致”. Fuzji jako całości nikt nie porównał z wersją bez fuzji. W decode przy 10 001 tokenów `MatMul3` to „0.941823s | 9.418ms | 7.50%” czasu operatorów ([`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193)). Dziennik twierdzi, że RoPE w AVX-512 trafia w prefillu tylko w końcówki („仅命中 1-row tail tile”). Interpretacja z kodu HEAD: `compute_norm_rope` jest wołane dla każdego wiersza pełnych kafli Q i K, gdy `use_qk_norm` jest włączone, więc ta uwaga wygląda na nieaktualną.

**Koszty i ograniczenia.** Zadanie musi obejmować całą głowę (`head_dim % 32 == 0`), więc bloki N nie mogą być szersze niż głowa. Szybka ścieżka działa tylko dla batch 1 z ciągłymi wierszami. Pierwsza próba usunięcia zerowania ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)) skończyła się „输出为 0 和 segfault” i została wycofana przed commitem. Akumulacja w FP16 ([T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli)).

**Jak przenieść do innych silników.** Gdy norma działa na pojedynczej głowie (QK-norm w Qwen3), opłaca się liczyć GEMM głowa po głowie i nakładać normę oraz RoPE jako epilog na wyniku w L1, a K i V pisać od razu w układzie cache. Wymaga własnego GEMM z epilogiem.

**Przydatność dla unpolar.** Brak. W `qwen35` QK-norm i RoPE mają tylko 6 warstw pełnej uwagi, a są to operacje elementwise na małych tensorach. Prefill unpolar liczy GEMM w Accelerate (`cblas_sgemm` w `ggml-blas`), który nie przyjmuje własnego epilogu, więc fuzja wymagałaby rezygnacji z Accelerate.

### T9. Prepacking wag do paneli przy budowie grafu

![T9: Prepacking wag do paneli przy budowie grafu](lucienhuangfu--ellm/t9.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`f0a7ea3058ac`](https://github.com/lucienhuangfu/eLLM/commit/f0a7ea3058acccb7430833305c38a492334930ad) transpozycja całego B w każdym `run()`, [`dcec3da753be`](https://github.com/lucienhuangfu/eLLM/commit/dcec3da753be30330dcfcba7ab0f4ff9b0d31fe6) transpozycja w konstruktorze (w [`4c9bc928cdd6`](https://github.com/lucienhuangfu/eLLM/commit/4c9bc928cdd67c9cfea00dd0c59d533ae198bd7b)), [`166b113f1bfa`](https://github.com/lucienhuangfu/eLLM/commit/166b113f1bfaee732ae5ab67295bd1006e38e4b4) prywatny bufor paneli na wątek (w [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db)), [`5059f7ae0299`](https://github.com/lucienhuangfu/eLLM/commit/5059f7ae0299bb7dccf4b2c27cb039df1ee31869) wagi od razu jako N×K (w [`96df4e18e008`](https://github.com/lucienhuangfu/eLLM/commit/96df4e18e00835dd938fb92918d39779af91311d)), [`26c5b8fac9e2`](https://github.com/lucienhuangfu/eLLM/commit/26c5b8fac9e29a87b0d56724676a48efe6e44a26) i [`4448ef41d96c`](https://github.com/lucienhuangfu/eLLM/commit/4448ef41d96c8d7a58edf6263c08046880520930) pełny prepack w `new()` (w [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca)), [`621782ed1f22`](https://github.com/lucienhuangfu/eLLM/commit/621782ed1f22457333298b6af977afac7948426b) pakowanie równoległe i zwalnianie oryginałów (w [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3)) |
| PR | [#10](https://github.com/lucienhuangfu/eLLM/pull/10), [#14](https://github.com/lucienhuangfu/eLLM/pull/14), [#20](https://github.com/lucienhuangfu/eLLM/pull/20), [#28](https://github.com/lucienhuangfu/eLLM/pull/28) |
| unpolar | **brak**: repacking wag w pamięci jest wykluczony |

**Problem.** Mikrokernel czyta wagi panelami KC × 32 (32 kolumny wyjścia na jedną instrukcję). W pierwszej wersji każdy wątek przy każdym wywołaniu transponował całą macierz B i pakował panele do nowo alokowanego `Vec`. Autor sam to zapisał w [`b92501fda8bc`](https://github.com/lucienhuangfu/eLLM/commit/b92501fda8bca7ec8b457ca1cde9e1ee31452b1d): „the transpose of the B matrix is in each thread, we can make another function to do the transpose before call the run function to reduce the time”.

**Mechanizm.** Pięć kroków od września 2025 do marca 2026: transpozycja w `run()`, transpozycja w konstruktorze, prywatna pula paneli na wątek, wagi wczytywane od razu w układzie `[out_features, in_features]` (bez transpozycji), wreszcie `pack_b_panels` w konstruktorach `MatMul`, `MatMulAdd`, `MatMul3`, `MatMulTopK` i operatorów ekspertów. Układ to `[panele K][panele N][kc × 32]`, a `run()` liczy tylko adres panelu (`packed_panel_ptr(n0, k0)`). Od [`621782ed1f22`](https://github.com/lucienhuangfu/eLLM/commit/621782ed1f22457333298b6af977afac7948426b) panele pochodzą z `alloc_zeroed` (strony zerowe z systemu), Q i K w `MatMul3` pakują dwa dodatkowe wątki, a oryginał wagi jest usuwany z puli.

**Efekt.** Brak pomiaru przed i po. Dziennik ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)) potwierdza stan: „这些算子的 B / weight panel 都是在构造阶段预 pack，运行时只读取 packed panel”. Budowa grafu (głównie pakowanie) trwała 42,216 s, a po zmianach z [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) 24,588 s przy 10 001 tokenów.

**Koszty i ograniczenia.** Czas startu: każdy proces pakuje wszystkie wagi od nowa, nic nie jest zapisywane na dysk. Do [`621782ed1f22`](https://github.com/lucienhuangfu/eLLM/commit/621782ed1f22457333298b6af977afac7948426b) przepakowana kopia i oryginał istniały jednocześnie. Panele zakładają `N % 32 == 0` i `K % KC == 0`. Kod pakowania jest skopiowany w każdym operatorze.

**Jak przenieść do innych silników.** Pakuj stałe wagi raz, przy ładowaniu, w układzie czytanym przez mikrokernel, i zwalniaj oryginał. Opłaca się, gdy proces żyje długo, a pamięć pozwala na tymczasową drugą kopię. llama.cpp robi to samo przez `extra_bufts` (repack) w ggml-cpu.

**Przydatność dla unpolar.** Brak. Repacking w pamięci jest wykluczony (PERF-08, `use_extra_bufts = false`), bo wagi mają zostać zmapowane, a budżet to 130 MB. Interpretacja: najbliższym odpowiednikiem w unpolar jest dekwantyzacja Q8_0 do FP32 w `ggml-blas` przed każdym `cblas_sgemm`, czyli praca, którą eLLM usunął z pętli. W unpolar można ją tylko amortyzować większym `n_ubatch` ([T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu)).

### T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli

![T10: Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](lucienhuangfu--ellm/t10.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`06d81af43fa6`](https://github.com/lucienhuangfu/eLLM/commit/06d81af43fa615079fcb6a1460f835e96e261fb1) kernel 3×32 typu broadcast (w [`4db3c28a6d27`](https://github.com/lucienhuangfu/eLLM/commit/4db3c28a6d2738ee5b8db664c9d12bac2cffbd9a)), [`f0a7ea3058ac`](https://github.com/lucienhuangfu/eLLM/commit/f0a7ea3058acccb7430833305c38a492334930ad) blocking MB, NB, KC, MR, NR, [`ff44a2cc5232`](https://github.com/lucienhuangfu/eLLM/commit/ff44a2cc5232140b28c6a95a0e61d6481b328ab1) i [`26c5b8fac9e2`](https://github.com/lucienhuangfu/eLLM/commit/26c5b8fac9e29a87b0d56724676a48efe6e44a26) tolerancja testu 0,5 → 1,0 → 2,0, [`8c86c4bfaac2`](https://github.com/lucienhuangfu/eLLM/commit/8c86c4bfaac2410a290c45ce921329e2afdf365f) chwilowy powrót do pętli skalarnej (w [`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7)), [`f47f0c9b44b6`](https://github.com/lucienhuangfu/eLLM/commit/f47f0c9b44b6d0550d3c57214c9825954ffbbd9d) powrót SIMD i [`003bb1674d10`](https://github.com/lucienhuangfu/eLLM/commit/003bb1674d10befd0a25ba1ec3f05cd3b62441d9) maskowane końcówki (w [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728)), [`b78561a46bd0`](https://github.com/lucienhuangfu/eLLM/commit/b78561a46bd02ceeab2245c32564e1e0c0fa5838) prototyp AMX-FP16 (w [`3627c28a1691`](https://github.com/lucienhuangfu/eLLM/commit/3627c28a16918e29b57f61c5bf3d9692f22e9e05)) |
| PR | [#7](https://github.com/lucienhuangfu/eLLM/pull/7), [#10](https://github.com/lucienhuangfu/eLLM/pull/10), [#36](https://github.com/lucienhuangfu/eLLM/pull/36), [#41](https://github.com/lucienhuangfu/eLLM/pull/41), [#44](https://github.com/lucienhuangfu/eLLM/pull/44) |
| unpolar | **brak**: x86 i akumulacja w FP16 |

**Problem.** Kernel z publikacji (3×2, sumy poziome na końcu) był błędny: „matmul_block原版本 无累加k导致运算错误” (komentarz w [`06d81af43fa6`](https://github.com/lucienhuangfu/eLLM/commit/06d81af43fa615079fcb6a1460f835e96e261fb1)).

**Mechanizm.** `matmul_block` (`src/kernel/x86_64/f16_512/matmul_block.rs`) liczy kafel 3 wiersze × 32 kolumny w trzech rejestrach zmm. Na każdy krok k: jeden odczyt 32 wag FP16 z panelu, trzy skalarne odczyty A rozgłaszane przez `_mm512_set1_ph` i trzy `_mm512_fmadd_ph`. Akumulatory ładowane są z C na wejściu i zapisywane na wyjściu, więc C w FP16 przenosi sumę częściową między panelami KC. Parametry w HEAD: MB = MR = 3, NB od 64 do 256, KC 64 albo 128, NR = 32. Kafle są dzielone statycznie przez `assign()` na ciągłe zakresy, a scratch jest prywatny dla wątku. Prototyp AMX-FP16 (`src/kernel/x86_64/f16_amx/`) akumuluje w FP32 w kaflach `_tile_dpfp16ps`, ale żaden operator go nie woła (`git grep f16_amx` poza modułem kerneli nic nie znajduje).

**Efekt.** Brak pomiaru samego kernela. Dziennik pokazuje nierówny podział pracy przy 4 000 tokenów ([`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)): „MatMulAdd | 1.662207s | 0.268381s | 1.039637s - 1.887386s（1.82x）” (praca lidera, bariera lidera, rozrzut pracy między wątkami).

**Koszty i ograniczenia.** Precyzja: sumy częściowe są zaokrąglane do FP16 po każdym FMA. Tolerancję `test_matmul_block_kernel` poluzowano z `epsilon = 0.5` do `1.0` ([`ff44a2cc5232`](https://github.com/lucienhuangfu/eLLM/commit/ff44a2cc5232140b28c6a95a0e61d6481b328ab1)) i `2.0` ([`26c5b8fac9e2`](https://github.com/lucienhuangfu/eLLM/commit/26c5b8fac9e29a87b0d56724676a48efe6e44a26)). Interpretacja według symulacji w notatkach analizy: dla K = 2048 i dodatnich wejść błąd względny ok. 2%. Wydajność: tylko trzy niezależne łańcuchy FMA, co według tej samej interpretacji ogranicza kernel latencją, a przy MB = 3 każdy panel wag służy tylko trzem wierszom. Przez cztery dni na mainline ([`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7) do [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728)) każdy gęsty GEMM liczyła pętla skalarna FP32 bez podanego powodu.

**Jak przenieść do innych silników.** Kernel broadcast z kaflem MR × NR jest prosty i przenośny, ale do pełnej przepustowości FMA potrzeba ok. 8 niezależnych akumulatorów (więcej wierszy lub kolumn na kafel). Akumulacja FP16 jest tania tylko tam, gdzie model toleruje błąd rzędu procentów.

**Przydatność dla unpolar.** Brak. Kernel działa tylko na x86 z AVX-512 FP16, wagi są FP16, a akumulacja w FP16 łamałaby budżet 0,01 na odczytach (różnica między platformami zajmuje już 9,675e-03).

### T11. Potok MoE: gate, up i SiLU w jednym kernelu, down z wagą routingu, scalanie z residualem

![T11: Potok MoE: gate, up i SiLU w jednym kernelu, down z wagą routingu, scalanie z residualem](lucienhuangfu--ellm/t11.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`4c9bc928cdd6`](https://github.com/lucienhuangfu/eLLM/commit/4c9bc928cdd67c9cfea00dd0c59d533ae198bd7b) szkic potoku i kernel gate+up+SiLU, [`a612f4cca9d6`](https://github.com/lucienhuangfu/eLLM/commit/a612f4cca9d69a393aac0481a18ebf748f2ecf45) podział down i scalania, [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db) kernele `moe_down`, `moe_merge`, [`ffdbb81622a0`](https://github.com/lucienhuangfu/eLLM/commit/ffdbb81622a0559b21f2885c605b1441b1001fb5) `moe_silu` dla tokenów rozesłanych |
| PR | [#14](https://github.com/lucienhuangfu/eLLM/pull/14), [#16](https://github.com/lucienhuangfu/eLLM/pull/16), [#20](https://github.com/lucienhuangfu/eLLM/pull/20), [#22](https://github.com/lucienhuangfu/eLLM/pull/22) |
| unpolar | **brak**: model gęsty |

**Problem.** Każdy token idzie do 8 ze 128 ekspertów, a każdy ekspert ma trzy macierze (gate, up, down). Wersja z osobnymi operatorami dla gate, up, SiLU, mnożenia, down, ważenia i sumy zapisywałaby i czytała pośrednie wyniki kilka razy.

**Mechanizm.** `SparseMoeBlock::forward` (`src/transformer/sparse_moe/layer.rs`) składa cztery operatory:

1. GEMM routera i `ExpertsSoftmaxNorm` ([T14. Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach](#t14-top-k-routera-bitonic-sort-w-rejestrach-kopiec-i-softmax-tylko-po-wybranych-ekspertach)).
2. `ExpertMatMulSilu` liczy gate i up jednym kernelem. Kafel 3 tokeny × 32 kolumny ma sześć akumulatorów, a każda rozgłoszona wartość A zasila FMA gate i up. Po ostatnim panelu kernel zapisuje `SiLU(g) * u`.
3. `ExpertMatMulDown` mnoży przez down i od razu przez wagę routingu, zapisując wiersz do bufora `[B, K, H]` pod slotem (token, pozycja w top-k).
4. `ExpertMergeAdd` liczy `residual + suma K wierszy`.

Każdy wiersz (token, slot) zapisuje dokładnie jeden ekspert, więc nie ma atomików ani blokad.

**Efekt.** Brak porównania z wersją bez fuzji. Udział w czasie (dziennik, [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740), 4 000 tokenów): „ExpertsMatMulSilu run=2.849049s barrier=1.415314s”, „ExpertsMatMulDown run=1.326205s barrier=0.235847s” wobec „Attention run=4.240147s”. W decode przy 10 001 tokenów ([`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193)) eksperci to 13,46% i 8,02% czasu operatorów.

**Koszty i ograniczenia.** Bariera między etapami jest duża: „ExpertsMatMulSilu barrier ~= 1.4s”, przypisana nierównemu rozkładowi tokenów między ekspertów. Domyślny układ wyniku gate+up `[E, B, I]` rezerwuje 16 razy więcej wierszy niż potrzeba; zwarty układ `ELLM_COMPACT_MOE` jest eksperymentalny i domyślnie wyłączony. Akumulacja w FP16.

**Jak przenieść do innych silników.** Dla MoE na CPU: gate i up w jednym kernelu z jednym odczytem aktywacji, waga routingu jako epilog down i zapis do slotów, które mają jednego właściciela, zamiast scatter-add z atomikami.

**Przydatność dla unpolar.** Brak. `basal-omni-pico` ma architekturę GGUF `qwen35`, czyli model gęsty bez ekspertów (wariant MoE to `qwen35moe`).

### T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań

![T12: Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](lucienhuangfu--ellm/t12.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`a612f4cca9d6`](https://github.com/lucienhuangfu/eLLM/commit/a612f4cca9d69a393aac0481a18ebf748f2ecf45) gęsta maska bool `[E, T]`, [`8081b02ebabc`](https://github.com/lucienhuangfu/eLLM/commit/8081b02ebabc39fb3cffb1fd8d5d1ebb4320869a) kolejka `expert_counts`, `index_tensor`, `score_tensor` i „mini routing” (w [`0ba8c39157ed`](https://github.com/lucienhuangfu/eLLM/commit/0ba8c39157edcad24d07f945e3fdccaf97cd5a9b)), [`8db1138c712d`](https://github.com/lucienhuangfu/eLLM/commit/8db1138c712da08e1f4b14db5f9f674c7f9cb4da) mini routing usunięty, wspólne `ExpertTaskMeta` (w [`bbcd2f201897`](https://github.com/lucienhuangfu/eLLM/commit/bbcd2f201897badfdf059a9fca2b4c2d65c03fef)), [`8c86c4bfaac2`](https://github.com/lucienhuangfu/eLLM/commit/8c86c4bfaac2410a290c45ce921329e2afdf365f) router na jednym wątku (w [`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7)) |
| PR | [#16](https://github.com/lucienhuangfu/eLLM/pull/16), [#34](https://github.com/lucienhuangfu/eLLM/pull/34), [#39](https://github.com/lucienhuangfu/eLLM/pull/39), [#41](https://github.com/lucienhuangfu/eLLM/pull/41) |
| unpolar | **brak**: model gęsty |

**Problem.** W pierwszej wersji router zapisywał gęstą maskę `[128 ekspertów, T tokenów]`, a każde zadanie GEMM eksperta przeglądało całą maskę, żeby znaleźć swoje tokeny: O(E × T) na zadanie.

**Mechanizm.** `ExpertRouting` (`src/operators/expert/expert_routing.rs`) ma licznik `expert_counts[e]` (atomowy) i tablice `index_tensor[e, pozycja]`, `score_tensor[e, pozycja]`. Router dla każdej pary (token, ekspert) robi `pos = expert_counts[e].fetch_add(1)` i zapisuje token oraz wagę pod `pos`. Operatory ekspertów budują płaską przestrzeń zadań: każdy ekspert z `count > 0` dostaje `ceil(count / 3) × ceil(N / 128)` zadań, `assign()` daje wątkowi ciągły zakres numerów, a `task_assign` mapuje numer na (ekspert, kafel tokenów, kafel kolumn) wyszukiwaniem binarnym. W HEAD router działa na wątku 0 (`if thread_id != 0 { return; }`), co daje deterministyczną kolejność tokenów.

**Efekt.** Dziennik ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)) o wariancie z prywatnymi listami wątków: „已尝试过 mini routing / parallel routing 变体，但在当前 batch=1、长 prefill 的测试下收益不明显，甚至略慢”, bo „`ExpertsSoftmaxNorm` 当前只有约 `0.095s`，不是主热点”. W decode router to głównie czekanie: 0,010012 s pracy i 0,098534 s bariery na 100 kroków ([`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193)).

**Koszty i ograniczenia.** Pojemność na eksperta to wszystkie tokeny × top-k, bo „the current Top-K implementation may emit repeated expert ids for a token” (komentarz z [`05de2a5dac59`](https://github.com/lucienhuangfu/eLLM/commit/05de2a5dac599ae19cb157af1154bb28596e1fae)). Bufory są 128 razy większe niż liczba ważnych wpisów. Router na jednym wątku każe 47 wątkom czekać.

**Jak przenieść do innych silników.** Licznik na eksperta z `fetch_add` daje zwartą listę tokenów bez sortowania. Przy małym batchu router jest mały i można go zostawić jednemu wątkowi; przy dużym warto liczyć przesunięcia prefix-sumą.

**Przydatność dla unpolar.** Brak. Model gęsty nie ma routingu.

### T13. Gather wierszy A po identyfikatorze tokenu zamiast pakowania kafla A

![T13: Gather wierszy A po identyfikatorze tokenu zamiast pakowania kafla A](lucienhuangfu--ellm/t13.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`a77bf0dae089`](https://github.com/lucienhuangfu/eLLM/commit/a77bf0dae0890bd21dfa0e766d2fefb50e14d542) gather 3 wierszy w gate+up, [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) gather 3 wierszy w down (pomiar), [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) gather 2 wierszy w down, gather 2 wierszy w gate+up odrzucony |
| PR | brak |
| unpolar | **brak**: dotyczy tokenów rozesłanych do ekspertów |

**Problem.** Wagi da się przepakować raz ([T9. Prepacking wag do paneli przy budowie grafu](#t9-prepacking-wag-do-paneli-przy-budowie-grafu)), ale wiersze aktywacji A zależą od routingu. Kernel kopiował 3 wiersze tokenów rozesłanych do eksperta (kc wartości każdy) do zwartego kafla `a_tile` przy każdym kroku KC.

**Mechanizm.** Dla pełnego kafla 3 tokenów `compute1_gather_rows` liczy adres `input + token_r * H + k0` dla każdego z trzech identyfikatorów z `idx_buf` i rozgłasza wartości wprost z tych wierszy. Wiersz pojedynczy idzie ścieżką `compute1_single`, a niepełne kafle w gate+up dalej pakują A.

**Efekt.** Dziennik: down po zmianie „ExpertsMatMulDown run=1.326205s barrier=0.235847s” ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740), §5.3) wobec 1.870797s w poprzednim profilu (§5.2). To dwa osobne uruchomienia, nie kontrolowane A/B. Gather 2 wierszy w gate+up ([`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922)): „wall clock 从 4.798s 退化为 5.012s（+4.5%）”, wycofany.

**Koszty i ograniczenia.** Wyjaśnienie porażki z dziennika: „旧路径的 `pack_a_tile + matmul_block×2` 中 pack 后的连续 buffer 被两次 matmul_block 共享 L1 cache。直接 gather 的 cache 行为更差”. Lekcja: „**多 weight gather kernel（Silu gate+up）不宜替换 pack 路径**”, „**单 weight gather kernel（Down）可以替换**”. Działa tylko, gdy ekspert ma co najmniej 2 lub 3 tokeny, więc w decode nie daje nic.

**Jak przenieść do innych silników.** Pakowanie A opłaca się, gdy jeden spakowany kafel zasila kilka macierzy wag (gate i up). Gdy macierz jest jedna, czytanie wierszy wprost oszczędza kopię.

**Przydatność dla unpolar.** Brak. To optymalizacja tokenów rozesłanych do ekspertów MoE.

### T14. Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach

![T14: Top-k routera: bitonic sort w rejestrach, kopiec i softmax tylko po wybranych ekspertach](lucienhuangfu--ellm/t14.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`c7d02834e1b0`](https://github.com/lucienhuangfu/eLLM/commit/c7d02834e1b0924a9c7741233a4a26496a3caef4) bitonic sort, [`b5067589e63e`](https://github.com/lucienhuangfu/eLLM/commit/b5067589e63e137373387330ff3532c8663aaf81) kopiec (oba w [`a612f4cca9d6`](https://github.com/lucienhuangfu/eLLM/commit/a612f4cca9d69a393aac0481a18ebf748f2ecf45)), [`9d624c5a53a5`](https://github.com/lucienhuangfu/eLLM/commit/9d624c5a53a58ac2f10e08057d4d5a5cbc72d7ec) renormalizacja top-k (w [`0841b088eb14`](https://github.com/lucienhuangfu/eLLM/commit/0841b088eb14d65cd33c4836125dca0b860fbfa1)), [`8ab291e31666`](https://github.com/lucienhuangfu/eLLM/commit/8ab291e316665ae4b1c54c65cf12acce7d011073) zakres `exp` w FP16, [`763d1b02de76`](https://github.com/lucienhuangfu/eLLM/commit/763d1b02de76875dc68d193a92b56a1fc054528b) softmax tylko po top-k (w [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4)) |
| PR | [#16](https://github.com/lucienhuangfu/eLLM/pull/16), [#17](https://github.com/lucienhuangfu/eLLM/pull/17) |
| unpolar | **brak**: model gęsty |

**Problem.** Router wybiera 8 ze 128 ekspertów na każdy token i liczy znormalizowane wagi (`norm_topk_prob=true` w Qwen3 MoE).

**Mechanizm.** `get_topk` (`src/kernel/x86_64/f16_512/experts_topk_softmax_norm.rs`) dzieli 128 logitów na 4 kawałki po 32, każdy sortuje malejąco bitonic sortem w rejestrze zmm (`_mm512_permutexvar_ph`, `_mm512_cmp_ph_mask`, `_mm512_mask_blend_ph`) i wrzuca pierwsze 8 do kopca `FixedMinHeap` o rozmiarze 8. Od [`763d1b02de76`](https://github.com/lucienhuangfu/eLLM/commit/763d1b02de76875dc68d193a92b56a1fc054528b) przy `norm_topk_prob` softmax liczony jest tylko na 8 wybranych logitach, bo mianownik z całych 128 i tak się skraca: exp(x_i) / suma po top-k. `exp512` ([`8ab291e31666`](https://github.com/lucienhuangfu/eLLM/commit/8ab291e316665ae4b1c54c65cf12acce7d011073)) obcina wejście do [-17, 11,088], bo „f16 max is ~65504, ln(65504) ~= 11.09”, i rozdziela ln 2 na część dokładną w FP16 i resztę.

**Efekt.** Commity i PR nie podają pomiarów. Cały router to ok. 0,095 s przy 4 000 tokenów ([T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](#t12-kolejka-tokenów-dla-każdego-eksperta-i-płaska-przestrzeń-zadań)).

**Koszty i ograniczenia.** Logity, porównania i wybrane wartości są w FP16, więc bliskie remisy rozstrzyga zaokrąglenie. Kod przyznaje, że top-k może zwrócić powtórzonego eksperta ([T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](#t12-kolejka-tokenów-dla-każdego-eksperta-i-płaska-przestrzeń-zadań)).

**Jak przenieść do innych silników.** Dla top-k z małego wektora: sortowanie sieciowe w rejestrach i mały kopiec bez skoków. Gdy wagi są renormalizowane po top-k, pełny softmax jest zbędny.

**Przydatność dla unpolar.** Brak. Model gęsty nie ma routera.

### T15. LM head z top-k w kopcach wątków bez tensora logitów

![T15: LM head z top-k w kopcach wątków bez tensora logitów](lucienhuangfu--ellm/t15.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db) kopiec na (wiersz, wątek) w `MatMulTopK`, [`4448ef41d96c`](https://github.com/lucienhuangfu/eLLM/commit/4448ef41d96c8d7a58edf6263c08046880520930) przepakowane panele słownika i szybszy kopiec (w [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca)), [`87cb7392daca`](https://github.com/lucienhuangfu/eLLM/commit/87cb7392daca86d6a4d99e9b87886e3f84596737) sloty wątków wypełniane `-inf` (w [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728)), [`9aabb5876c14`](https://github.com/lucienhuangfu/eLLM/commit/9aabb5876c14355a29e0f3345b0dbe210196f12a) `top_k_simd`, suma w f32 (w [`d3f5e1766ee5`](https://github.com/lucienhuangfu/eLLM/commit/d3f5e1766ee5f7310712b006cf3e8233c4330581)) |
| PR | [#20](https://github.com/lucienhuangfu/eLLM/pull/20), [#44](https://github.com/lucienhuangfu/eLLM/pull/44) |
| unpolar | **brak**: unpolar potrzebuje softmaxu po kodach opcji, nie top-k |

**Problem.** LM head Qwen3 to 151 936 × 2048. Zapis pełnego wiersza logitów FP16 i osobne przejście top-k to dodatkowy przebieg po pamięci na każdy wygenerowany token.

**Mechanizm.** `MatMulTopK::run` dzieli (wiersze × kolumny słownika) statycznie między wątki. Po każdym kafelku 3 × 32 32 logity każdego wiersza trafiają do kopca wątku (`heap_for(row, thread_id)`), a nie do pamięci. `TopKSoftmax` scala `thread_num × top_k` kandydatów, stosuje temperaturę, liczy softmax po kandydatach i losuje (top-p, min-p). Poprawka [`87cb7392daca`](https://github.com/lucienhuangfu/eLLM/commit/87cb7392daca86d6a4d99e9b87886e3f84596737) wypełnia sloty `-inf`, bo wątek bez kafli wygrywał nieaktualnymi wartościami.

**Efekt.** W decode przy 10 001 tokenów ([`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193)): „MatMulTopK | 0.344035s | 0.038635s | 0.382670s | 3.827ms | 3.05%”. Brak porównania z wersją bez fuzji.

**Koszty i ograniczenia.** Sampling widzi tylko top-k kandydatów, softmax po całym słowniku nie istnieje. Skalarne wstawianie do kopca dla każdego kafla.

**Jak przenieść do innych silników.** Gdy sampling i tak obcina do top-k, wybór kandydatów można zrobić w epilogu GEMM LM head i nie materializować logitów.

**Przydatność dla unpolar.** Brak. unpolar nic nie generuje: bierze logity kodów opcji na ostatniej pozycji i liczy z nich softmax float32 z temperaturą kalibracji (D30 §30.4). Bufor wyjścia to 0,3 MB w bilansie iOS.

### T16. Ostatnia warstwa, final norm i LM head tylko dla ostatniego tokenu

![T16: Ostatnia warstwa, final norm i LM head tylko dla ostatniego tokenu](lucienhuangfu--ellm/t16.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`6ff1cbce3d20`](https://github.com/lucienhuangfu/eLLM/commit/6ff1cbce3d20a83361ccabe31555e1715fc24ed1) operator `LiftVector`, [`eadd07c7e2b0`](https://github.com/lucienhuangfu/eLLM/commit/eadd07c7e2b01fe487386e27ba38b0ca04b88c4b) plasterki prefillu z flagą ostatniego tokenu (oba w [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4)), [`29738e0f8215`](https://github.com/lucienhuangfu/eLLM/commit/29738e0f8215948b4b8903519924822475500832) `LiftVector` także w prefillu, przed final norm i LM head (w [`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7)) |
| PR | [#41](https://github.com/lucienhuangfu/eLLM/pull/41) |
| unpolar | **brak**: llama.cpp ma `inp_out_ids` |

**Problem.** Po prefillu potrzebny jest tylko ukryty stan ostatniego tokenu każdej sekwencji. Bez tego ostatnia warstwa, final norm i LM head liczyłyby wszystkie tokeny promptu.

**Mechanizm.** W ostatniej warstwie (`decode_only_flag = i == layers.len() - 1` w `src/transformer/model.rs`) `Attention::forward` wywołuje `lift_vector()` po attention. `LiftVector::run` (`src/operators/left_vector.rs`) kopiuje wiersz `token_start_index + length - 1` każdego plasterka z `last_token_flag` na początek bufora. o_proj, norma i MoE ostatniej warstwy, final norm i `MatMulTopK` liczą już tylko `decode_size` wierszy.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja: dla 10 000 tokenów LM head bez tego to ok. 10 000 × 151 936 × 2 048 mnożeń zamiast jednego wiersza.

**Koszty i ograniczenia.** Kopiowanie w miejscu działa tylko dlatego, że cel nigdy nie wyprzedza nieprzeczytanego źródła. Graf musi wiedzieć, która warstwa jest ostatnia.

**Jak przenieść do innych silników.** Wybierz wiersze wyjścia tak wcześnie, jak się da: po attention ostatniej warstwy, bo dalej nie ma mieszania między tokenami.

**Przydatność dla unpolar.** Brak. llama.cpp robi to samo przez `inp_out_ids` w ostatniej warstwie `qwen35`.

### T17. Statyczny KV cache na warstwę bez stronicowania

![T17: Statyczny KV cache na warstwę bez stronicowania](lucienhuangfu--ellm/t17.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) KV osobny dla warstwy w `Cache`, [`24a53e2d1da5`](https://github.com/lucienhuangfu/eLLM/commit/24a53e2d1da5484a53d10a66f4346c1d9584247d) odczyt przez strides widoku, [`7781177b3b93`](https://github.com/lucienhuangfu/eLLM/commit/7781177b3b93ab466c363294db23f1427997690f) zapis K i V z `MatMul3` (oba w [`f5113a9e6aaa`](https://github.com/lucienhuangfu/eLLM/commit/f5113a9e6aaa8ec38812730ce30fa290cac08cd4)), [`3723e9c8b04c`](https://github.com/lucienhuangfu/eLLM/commit/3723e9c8b04cd938ade2c4c1bb6ec3534ac56a18) i [`29738e0f8215`](https://github.com/lucienhuangfu/eLLM/commit/29738e0f8215948b4b8903519924822475500832) KV wyłączony ze współdzielenia i liczony z `sequence_length` (w [`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7)) |
| PR | [#38](https://github.com/lucienhuangfu/eLLM/pull/38), [#41](https://github.com/lucienhuangfu/eLLM/pull/41) |
| unpolar | **brak**: llama.cpp też prealokuje KV na warstwę |

**Problem.** Paged KV cache (bloki, tablice bloków) dodaje metadane i pośrednie adresowanie. README eLLM argumentuje, że przy jednym długim żądaniu na serwer i TB pamięci to zbędny koszt.

**Mechanizm.** Dla każdej warstwy K i V to bufory FP16 `[sequence_length, batch_size, kv_heads × head_dim]` z `MemPool`, alokowane i zerowane przy budowie grafu. Pozycja p slotu b to wiersz `p * batch_size + b`. `MatMul3` pisze K i V w miejscu ([T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze)), attention czyta przez permutowany widok ze strides. Nie ma tablicy bloków, eviction ani kwantyzacji.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja z konfiguracji modelu: 2 × 4 × 128 × 2 B = 2 KiB na token na warstwę, 96 KiB na token przy 48 warstwach, ok. 4,6 GiB na slot przy domyślnej pojemności serwera 50 100.

**Koszty i ograniczenia.** Do [`29738e0f8215`](https://github.com/lucienhuangfu/eLLM/commit/29738e0f8215948b4b8903519924822475500832) nazwy K i V pasowały do klasy buforów współdzielonych przez warstwy, więc wszystkie 48 warstw pisało do jednego bufora. Opis poprawki: „exclude k_proj/v_proj output from cross-layer sharing (pattern 2) so each layer retains its own KV cache during decode”. Pamięć jest rezerwowana na pełną pojemność od startu. README obiecuje „Session Cache” („Keep KV state across multi-turn interactions and Prefill only the new input incrementally”). Interpretacja z kodu HEAD: `chat_handlers.rs` ustawia `record.sequence_index = 0; record.kv_index = 0` dla każdego żądania, więc kolejna tura liczy cały prompt od zera i ta funkcja nie jest zaimplementowana.

**Jak przenieść do innych silników.** Dla jednego żądania naraz i znanej maksymalnej długości ciągły KV na warstwę jest najprostszy i ma najlepszą lokalność. Nazwy i klasy buforów warto weryfikować testem, który sprawdza, że dwie warstwy dostają różne adresy KV.

**Przydatność dla unpolar.** Brak. llama.cpp już prealokuje KV cache na warstwę (w unpolar 12,6 MB tylko w 6 warstwach pełnej uwagi). Reużycie stanu w obrębie elementu unpolar ma przez `llama_memory_seq_cp`, a zapisany stan sekwencji na iOS jest zabroniony (PERF-08).

### T18. Podział prefill attention między wątki: wiersze ważone trójkątem albo głowy

![T18: Podział prefill attention między wątki: wiersze ważone trójkątem albo głowy](lucienhuangfu--ellm/t18.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`6fbc4601ef67`](https://github.com/lucienhuangfu/eLLM/commit/6fbc4601ef67f89d1b86b9d2f2a0c3bd29563e4b) `split_sequence_by_triangle`, [`45ae396ec17c`](https://github.com/lucienhuangfu/eLLM/commit/45ae396ec17c9d00bc9fd97ee96177333dcb248e) head split z falami głów KV i reguła wyboru (oba w [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4)), [`24a53e2d1da5`](https://github.com/lucienhuangfu/eLLM/commit/24a53e2d1da5484a53d10a66f4346c1d9584247d) końcowe wiersze liczone zamiast zerowane (w [`f5113a9e6aaa`](https://github.com/lucienhuangfu/eLLM/commit/f5113a9e6aaa8ec38812730ce30fa290cac08cd4)) |
| PR | [#38](https://github.com/lucienhuangfu/eLLM/pull/38) |
| unpolar | **brak**: ggml rozdziela kawałki attention dynamicznie |

**Problem.** W attention causal wiersz r ma r + 1 kluczy, więc równy podział wierszy daje ostatniemu wątkowi prawie dwa razy więcej pracy niż średnio. Przy krótkich plasterkach wierszy jest za mało dla 48 wątków.

**Mechanizm.** `Attention::run` stosuje regułę `use_head_split = ceil(len / row_step) < thread_num`. Długie plasterki: `split_sequence_by_triangle` daje wątkowi t ciągły zakres wierszy, których skumulowana praca (suma r + 1) mieści się w [total × t / T, total × (t + 1) / T). Interpretacja dla 4 000 wierszy i 48 wątków: wątek 0 dostaje wiersze 0–577, wątek 47 tylko 41 wierszy. Krótkie plasterki i decode: `run_head_split` dzieli głowy Q w falach głów KV.

**Efekt.** Commity nie podają pomiarów. Dziennik ([`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56)): „Attention | 4.267898s | 1.092722s | 4.267898s - 5.340467s（1.25x）” i „Attention 仍然是最大 run hotspot，但线程 spread 不算最坏”.

**Koszty i ograniczenia.** Head split zatrzymuje się na 32 głowach Q, więc 16 z 48 wątków stoi. Interpretacja: waga trójkąta używa indeksu wiersza w plasterku, więc dla kontynuacji (`sequence_index > 0`) podział jest tylko przybliżony. W [`2aed6b680a20`](https://github.com/lucienhuangfu/eLLM/commit/2aed6b680a20edfca366c9fc4f3aae10176cd150) końcowe wiersze poza wielokrotnością `row_step` zostawały wyzerowane (błąd poprawności), poprawione w [`24a53e2d1da5`](https://github.com/lucienhuangfu/eLLM/commit/24a53e2d1da5484a53d10a66f4346c1d9584247d).

**Jak przenieść do innych silników.** Dziel wiersze attention causal po skumulowanej pracy, nie po liczbie wierszy. Gdy wierszy jest za mało, przełączaj się na podział po głowach.

**Przydatność dla unpolar.** Brak. ggml dzieli attention na kawałki pobierane przez wątki z licznika (`ggml_threadpool_chunk_add`), co równoważy pracę bez znajomości trójkąta.

### T19. Kernel decode attention: online softmax w blokach po 32 klucze

![T19: Kernel decode attention: online softmax w blokach po 32 klucze](lucienhuangfu--ellm/t19.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) jednoprzebiegowy online softmax w FP16, [`0d2179316930`](https://github.com/lucienhuangfu/eLLM/commit/0d2179316930636fdb555f4c4f559fe75927ee62) blokowy kernel AVX-512 FP16 (w [`bd33e869bfd8`](https://github.com/lucienhuangfu/eLLM/commit/bd33e869bfd859d47e7544e14b90a67ae95c1ac4)), [`1bedbff8671c`](https://github.com/lucienhuangfu/eLLM/commit/1bedbff8671c757fba02967ef454fd3f3928f243) bloki 32 kluczy i wektorowy `exp` |
| PR | [#40](https://github.com/lucienhuangfu/eLLM/pull/40) |
| unpolar | **brak**: dotyczy decode |

**Problem.** W decode każdy token czyta cały KV cache. Przy 10 001 tokenów attention to ponad połowa czasu kroku.

**Mechanizm.** `block_flash_attention` (`src/kernel/x86_64/f16_512/flash_attention.rs`): każdy wątek dostaje jedną głowę Q, przechodzi po kluczach blokami po 32 (od [`1bedbff8671c`](https://github.com/lucienhuangfu/eLLM/commit/1bedbff8671c757fba02967ef454fd3f3928f243), wcześniej 8), liczy 32 iloczyny z akumulacją FP32, jeden `exp512` na 32 wartości FP16, przeskalowuje wiersz wyjścia FP16 i dodaje ważone wiersze V. Mimo tytułu commita („kv cache optimization”) układ KV się nie zmienił; Interpretacja: większy blok to 4 razy mniej aktualizacji online softmax i przeskalowań wyjścia.

**Efekt.** [`1bedbff8671c`](https://github.com/lucienhuangfu/eLLM/commit/1bedbff8671c757fba02967ef454fd3f3928f243) nie podaje liczb. Profil decode ([`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193), 10 001 tokenów wejścia, 100 wyjścia, 48 wątków): „Attention | 5.797467s | 0.671987s | 6.469454s | 64.695ms | 51.50%”, „decode 吞吐 | 约 6.49 token/s”, „decode主要问题仍是约 58ms/token 的 Attention run 和偶发 barrier 长尾”.

**Koszty i ograniczenia.** 48 wątków, a głów Q 32, więc 16 wątków nie ma pracy w attention decode. Brak podziału KV między wątki z łączeniem częściowych softmaxów; dziennik wymienia to jako następny krok. Mianownik i wyjście w FP16.

**Jak przenieść do innych silników.** Dla decode na CPU z długim kontekstem podział po długości KV z łączeniem częściowych wyników daje równoległość niezależną od liczby głów.

**Przydatność dla unpolar.** Brak. unpolar nie dekoduje: jeden forward po prompcie i odczyt logitów.

### T20. Bariera po każdym operatorze, stałe wątki robocze i liczba wątków

![T20: Bariera po każdym operatorze, stałe wątki robocze i liczba wątków](lucienhuangfu--ellm/t20.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) bariera spin i wątki przypięte do rdzeni, [`cadd23fb76c1`](https://github.com/lucienhuangfu/eLLM/commit/cadd23fb76c14527c02ca4f83031f1cd0f6b05c5) bariera z polami wyrównanymi do linii cache i zapisem generacji przez `store` (w [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca), utracona w [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4)), [`43b90cbde2df`](https://github.com/lucienhuangfu/eLLM/commit/43b90cbde2df4f3c3042b4676bfcb532766661d7) `SpinBarrier` (w [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728)), [`e1e9523d35af`](https://github.com/lucienhuangfu/eLLM/commit/e1e9523d35af43636ad643d28744330c54f0607d) runtime na zadaniach tokio (w [`a2499c1568ed`](https://github.com/lucienhuangfu/eLLM/commit/a2499c1568ed9762122f05dae53ee1fe55e51643)), [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4) naprawa wykonania szeregowego, [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) jedna bariera na operator, [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56) domyślnie wątki logiczne |
| PR | [#44](https://github.com/lucienhuangfu/eLLM/pull/44) |
| unpolar | **brak**: ggml już czeka na barierze w pętli spin, a Apple nie ma SMT |

**Problem.** Graf z 486 operatorami na rundę prefillu ([T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](#t22-profil-czasu-pracy-i-czekania-na-barierze-dla-każdego-operatora-oraz-dziennik-pomiarów)) wymaga synchronizacji wszystkich wątków po każdym operatorze. Każda bariera kosztuje, a najwolniejszy wątek wyznacza czas.

**Mechanizm.** W HEAD `ServingRunner::start` (`src/runtime/runner.rs`) ma N stałych zadań tokio na N przypiętych wątkach roboczych (`worker_threads(thread_num)`, `on_thread_start`). Każde zadanie odbiera `ScheduleTask` z kanału `broadcast`, a po każdym operatorze woła `SpinBarrier::wait_with(n)`. Ostatni przybyły zeruje licznik i podbija generację, pozostali kręcą się na `generation.load(Acquire)` ze `spin_loop()`. Między rundami wątki czekają w `recv().await`. Historia: najpierw własna bariera spin, potem `std::sync::Barrier`, wersja z wyrównaniem do 64 B i zapisem przez `store` ([`cadd23fb76c1`](https://github.com/lucienhuangfu/eLLM/commit/cadd23fb76c14527c02ca4f83031f1cd0f6b05c5)) usunięta przypadkiem przy merge'u, `SpinBarrier`, a w [`a2499c1568ed`](https://github.com/lucienhuangfu/eLLM/commit/a2499c1568ed9762122f05dae53ee1fe55e51643) runtime tokio `new_current_thread` z jedną barierą na całą kolejkę.

**Efekt.** Opis [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4): „Replace tokio new_current_thread with new_multi_thread across all binaries … for true barrier-synchronized parallel operator execution”, „Add per-operator barrier synchronization in ServingRunner: all workers sync before and after each operator, eliminating race conditions between layers”, pomiar „Benchmark (Qwen3-0.6B, batch=3, 4 physical / 8 logical Xeon): Before (new_current_thread, serial): 1.40s After (new_multi_thread, 4 workers): 694ms (~2x faster)”. Ten sam commit ograniczył wątki do rdzeni fizycznych („avoiding hyperthread contention on memory-bound f16 matmul workloads”). Po zmniejszeniu bloków attention ([T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2)) pomiar odwrócił tę decyzję: „48线程 wall 为5.645829s，反而比24核的 5.900723s快约4.3%” ([`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13)). Udział bariery w prefillu ([`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740)): „total_ops=486 run_sum=13.186794s barrier_sum=3.197010s”, czyli według interpretacji ok. 19,5% czasu operatorów.

**Koszty i ograniczenia.** Regresja z [`a2499c1568ed`](https://github.com/lucienhuangfu/eLLM/commit/a2499c1568ed9762122f05dae53ee1fe55e51643) pokazuje ryzyko: barierę spin w zadaniach async da się bezpiecznie stosować tylko wtedy, gdy każde zadanie ma własny wątek systemowy. Inaczej zadania wykonują się po kolei, a z jedną barierą na kolejkę późniejsze operatory czytały wiersze, których inne zadanie jeszcze nie policzyło. Dokument projektowy z [`772d8a2ddc2c`](https://github.com/lucienhuangfu/eLLM/commit/772d8a2ddc2cd9de9ab2a313fc6006c2a06d01e0) ostrzega: „不建议只优化 barrier 原子实现，而不改粒度” i proponuje łączenie operatorów, ale tego nie zrobiono.

**Jak przenieść do innych silników.** Stałe wątki przypięte do rdzeni i bariera spin na operator to standard dla grafów CPU. Liczbę barier zmniejsza się fuzją operatorów, nie szybszym atomikiem. Liczbę wątków (fizyczne czy logiczne) trzeba mierzyć po każdej zmianie rozmiaru kafli.

**Przydatność dla unpolar.** Brak. Pula wątków ggml już synchronizuje operatory barierą z aktywnym czekaniem (`ggml_barrier`), a zysk 2× w eLLM to naprawa błędu, w którym wątki wykonywały się szeregowo. Procesory Apple nie mają SMT, więc wybór wątków logicznych nie istnieje.

### T21. Flagi kompilacji pod procesor docelowy, fat LTO i jeden codegen unit

![T21: Flagi kompilacji pod procesor docelowy, fat LTO i jeden codegen unit](lucienhuangfu--ellm/t21.svg)

| | |
| --- | --- |
| Kategoria | `build` |
| Commity | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) `target-cpu=native`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`; [`2ff5042dd885`](https://github.com/lucienhuangfu/eLLM/commit/2ff5042dd885a5c598db2fda3d2708842bc2543f) profil release w `Cargo.toml` (w [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca)) |
| PR | brak |
| unpolar | **częściowa**: trzeba sprawdzić, czy XCFramework ma `dotprod` i `i8mm`; GEMM-y prefillu idą głównie przez Accelerate |

**Problem.** Kernele eLLM wybiera kompilator, nie kod w czasie działania. Ścieżki AVX-512 FP16 są za `#[cfg(all(target_arch = "x86_64", target_feature = "avx512fp16"))]`, więc bez flag procesora docelowego zostają wersje skalarne.

**Mechanizm.** `.cargo/config.toml`: `rustflags = ["-C", "target-cpu=native"]`. Profil release: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = "symbols"`, bez sprawdzania przepełnień. Opis [`2ff5042dd885`](https://github.com/lucienhuangfu/eLLM/commit/2ff5042dd885a5c598db2fda3d2708842bc2543f): „Use the host CPU's ISA when building for Linux so the generated binary can take full advantage of AVX2/AVX-512/FMA/etc. on the deployment machine.”

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Binarka zbudowana z `native` nie jest przenośna na procesory bez tych rozszerzeń. Nie ma wyboru kernela w czasie działania, więc jeden plik wykonywalny obsługuje jedną klasę procesorów.

**Jak przenieść do innych silników.** Przy dystrybucji binarnej ustaw ISA na najsłabszy wspierany procesor, a szybsze ścieżki wybieraj w czasie działania. Fat LTO i jeden codegen unit pozwalają inline'ować małe kernele między modułami.

**Przydatność dla unpolar.** Częściowa. ggml-cpu też wybiera kernele w czasie kompilacji. `ggml_vec_dot_q8_0_q8_0` w b12110 używa `vdotq_s32` tylko przy `__ARM_FEATURE_DOTPROD`, inaczej emuluje go przez `vmull_s8`. Dwa wiersze naraz przez `vmmlaq_s32` liczy tylko przy `__ARM_FEATURE_MATMUL_INT8`. Skrypt `build-xcframework.sh` w llama.cpp buduje z `-DGGML_NATIVE=OFF` i bez `GGML_CPU_ARM_ARCH`, a CMake ggml-cpu nie dodaje wtedy żadnego `-march`, więc o cechach decyduje domyślny procesor kompilatora dla targetu iOS. Profil unpolar nie podaje flag `BasalRuntime`. Zysk jest niepewny z dwóch powodów: `MUL_MAT` z co najmniej 32 tokenami w prefillu idzie przez Accelerate, a jedna gałąź XCFramework musi działać na najstarszym urządzeniu wpuszczanym przez App Store (iPady z M1). Według mojej wiedzy M1 nie ma `i8mm`, ale ma `dotprod`; to trzeba potwierdzić. Kolejny krok: sprawdzić makra w buildzie (`clang -target arm64-apple-ios26.0 -E -dM` z flagami `BasalRuntime`). Jeśli brakuje `dotprod`, zbudować z `GGML_CPU_ARM_ARCH` na poziomie M1 i zmierzyć ms na element na iPhonie Air oraz odczyty w 0,01.

### T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów

![T22: Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](lucienhuangfu--ellm/t22.svg)

| | |
| --- | --- |
| Kategoria | `tooling` |
| Commity | [`85086a0889e1`](https://github.com/lucienhuangfu/eLLM/commit/85086a0889e14b8ce448ae8fecfc70ba3f2156e2) znaczniki czasu `load_weights`, `build_graph`, `first_token`, [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) `ELLM_PROFILE_OPS` (praca i bariera lidera dla operatora), [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56) `ELLM_PROFILE_OP_THREADS` (każdy wątek osobno), [`b9a7fe1483a1`](https://github.com/lucienhuangfu/eLLM/commit/b9a7fe1483a179996fc920f32bf83473791a5193) profil wszystkich kroków decode, dziennik od [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) |
| PR | brak |
| unpolar | **częściowa**: metoda pomiaru, nie przyspieszenie |

**Problem.** Czas operatora mierzony na jednym wątku nie mówi, czy operator jest wolny, czy źle podzielony. W eLLM `run` pojedynczego wątku wahał się o ponad 30%.

**Mechanizm.** Lider zapisuje dla każdego rodzaju operatora sumę pracy (`run`) i czekania na barierze (`barrier`); `ELLM_PROFILE_OP_THREADS=1` dodaje te same wartości dla każdego wątku, więc widać rozrzut („1.25x” w attention, „1.82x” w `MatMulAdd`). Każda zmiana w dzienniku ma tabelę przed i po, zapis odrzuconych prób i zasady oceny, np. „**per-thread `run` 波动 ±30%+**，必须用 wall clock（R+B）或 first_token 判断” i „kernel 改动需要确认热路径是否命中”.

**Efekt.** Profil wskazał cele kolejnych zmian: barierę `ExpertsMatMulSilu` (1,4 s), rozrzut `MatMulAdd` i attention jako największy koszt. Te same tabele pozwoliły odrzucić kilkanaście prób opisanych w sekcji „Ślepe zaułki i regresje”.

**Koszty i ograniczenia.** `load_weights` i `build_graph` liczone są od startu programu, więc łatwo je odczytać jako czasy osobnych faz. Dziennik jest po chińsku, miejscami nieaktualny (domyślny backend attention, data „2025-06-11” zamiast 2026) i nie podaje modelu CPU głównej maszyny.

**Jak przenieść do innych silników.** Dla grafu z barierą po operatorze mierz dla każdego operatora pracę i czekanie osobno, na każdym wątku. Decyzje podejmuj na czasie ściany (praca + bariera), nie na pracy jednego wątku, i zapisuj odrzucone próby z liczbami.

**Przydatność dla unpolar.** Częściowa. unpolar liczy 4 wątkami na iPhonie z rdzeniami P i E, a czas elementu na pętli ciągłej jest 1,30–1,37 razy dłuższy niż w świeżym procesie (M27i, M27e). Podział czasu `ggml_graph_compute` na pracę i czekanie w `ggml_barrier`, osobno dla operatorów i wątków, pokazałby, ile kosztuje wolniejszy rdzeń w każdym operatorze. Kolejny krok to instrumentacja w buildzie testowym `BasalRuntime`: liczniki czasu wokół `ggml_barrier` i sprawdzenie, czy 3 albo 4 wątki dają lepszy czas na element.

## Ślepe zaułki i regresje

| Próba | Gdzie | Wynik i powód (cytat) | Lekcja |
| --- | --- | --- | --- |
| Gather 2 wierszy A w gate+up MoE | dziennik w [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) | „wall clock 从 4.798s 退化为 5.012s（+4.5%）”; pakowany A dzielił L1 między dwie macierze | pakowanie opłaca się, gdy jeden kafel zasila kilka macierzy ([T13. Gather wierszy A po identyfikatorze tokenu zamiast pakowania kafla A](#t13-gather-wierszy-a-po-identyfikatorze-tokenu-zamiast-pakowania-kafla-a)) |
| Zerowanie akumulatora MoE przez metodę traitu `zero_acc` | dziennik w [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) | „Silu wall clock 4.063s → 4.245s（+4.5%）”, „vtable dispatch 开销大于 96 次标量写入的节省” | Interpretacja: w Rust generyki są zwykle monomorfizowane, a +4,5% mieści się w szumie ±30%, który dziennik sam opisuje |
| Pierwsze usunięcie zerowania w `MatMul3` | dziennik w [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) | „release 单测出现输出为 0 和 segfault，已撤回” | druga próba z osobnym kernelem `_first` dała −2,8% ([T8. MatMul3: projekcje Q, K, V z QK-norm, RoPE i zapisem do KV cache w jednym operatorze](#t8-matmul3-projekcje-q-k-v-z-qk-norm-rope-i-zapisem-do-kv-cache-w-jednym-operatorze)) |
| Cykliczny przydział kafli w `MatMulAdd` | dziennik w [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56) | run+barrier 1.859852s → 1.950946s; „cyclic 降低了 barrier，但 MatMulAdd 自身 run 变慢” | mniejsza bariera nie musi znaczyć krótszego czasu ([T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k)) |
| Fuzja GQA8 w decode (`ELLM_ATTENTION_DECODE_GQA8`) | [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b), dziennik w [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) | „0.0385s 变为约 0.0482s”, tylko 4 zadania na 48 wątków | w decode równoległość wygrywa z ponownym użyciem K i V ([T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q)) |
| Podział hybrydowy (głowa KV, część wierszy) | dziennik w [`cd4eddfdc489`](https://github.com/lucienhuangfu/eLLM/commit/cd4eddfdc48927358ee555469b1f736e00f9dd56) | first token szybszy o 0,17 s, ale attention run wolniejszy; tylko jako zmienna środowiskowa | — |
| BRGEMM z 8 głowami Q w jednym zadaniu (48 zadań) | dziennik w [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc) | „TTFT: 53.701s”, „破坏了 AMX 大 M block 的吞吐和缓存局部性” | AMX potrzebuje dużych bloków M na zadanie ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)) |
| Pakowanie K i V przez transpozycję AVX-512 z SGLang | dziennik w [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc) | 39.111s wobec 38.309s, „packing 已不再是足够大的热点” | — |
| Wektorowy zapis FP32 → FP16 na końcu attention | dziennik w [`a747be6832e2`](https://github.com/lucienhuangfu/eLLM/commit/a747be6832e244b4ac01755b3a3756774b69f1dc) | 39.836s, bez zysku | — |
| Wątkowa kopia uchwytów packed-KV (omijanie mutexu) | dziennik w [`8358f0d10aad`](https://github.com/lucienhuangfu/eLLM/commit/8358f0d10aad684bb118fc863b1e4f82b2c30f13) | „5k 结果退化为 TTFT 15.363s、Attention wall 1.928098s”, „不要再默认增加线程本地 HashMap” | — |
| Dwie głowy Q w jednym zadaniu, przypięcie głowy do rdzenia, lokalne pakowanie kafli | dziennik w [`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda) | 28.573757s, 15.241747s, 16.306520s i 16.705130s przy 20 000 tokenów (wobec 14,9–15,8 s) | lokalne pakowanie dubluje pracę, gdy jest już wspólna pełna kopia |
| Rotacja głów i bloki 160×448 jako domyślne | [`3f733bd20706`](https://github.com/lucienhuangfu/eLLM/commit/3f733bd207061d490c01affa3e87f7abbfbd6eda), wycofane w [`3f1a4e51374a`](https://github.com/lucienhuangfu/eLLM/commit/3f1a4e51374a9b06ffa439c3c068af4da4c32b3b) | zysk na Xeonie 32/64, na maszynie 24/48 „慢 0.06%，没有可测收益” | strojenie jest per maszyna ([T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](#t3-zadania-attention-po-głowie-q-i-bloku-wierszy-przydział-lpt-i-przycinanie-kolumn-causal), [T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2)) |
| „Mini routing” z prywatnymi listami wątków | [`8081b02ebabc`](https://github.com/lucienhuangfu/eLLM/commit/8081b02ebabc39fb3cffb1fd8d5d1ebb4320869a), usunięty w [`8db1138c712d`](https://github.com/lucienhuangfu/eLLM/commit/8db1138c712da08e1f4b14db5f9f674c7f9cb4da) | „收益不明显，甚至略慢”, router to 0,095 s | nie optymalizuj operatora, który nie jest gorący ([T12. Kolejka tokenów dla każdego eksperta i płaska przestrzeń zadań](#t12-kolejka-tokenów-dla-każdego-eksperta-i-płaska-przestrzeń-zadań)) |
| Mikrokernel `matmul_block` zastąpiony pętlą skalarną FP32 | [`8c86c4bfaac2`](https://github.com/lucienhuangfu/eLLM/commit/8c86c4bfaac2410a290c45ce921329e2afdf365f), przywrócony w [`f47f0c9b44b6`](https://github.com/lucienhuangfu/eLLM/commit/f47f0c9b44b6d0550d3c57214c9825954ffbbd9d) | brak podanego powodu; przez cztery dni na mainline każdy gęsty GEMM był skalarny | regresje wydajności bez testu wydajności przechodzą niezauważone ([T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli)) |
| Bariera z polami wyrównanymi do linii cache i `store` generacji | [`cadd23fb76c1`](https://github.com/lucienhuangfu/eLLM/commit/cadd23fb76c14527c02ca4f83031f1cd0f6b05c5), usunięta przy merge'u [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4) | brak pomiaru, nie wróciła | — |
| Runtime tokio `new_current_thread` z jedną barierą na kolejkę | [`a2499c1568ed`](https://github.com/lucienhuangfu/eLLM/commit/a2499c1568ed9762122f05dae53ee1fe55e51643), naprawione w [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4) | wykonanie szeregowe i wyścigi między warstwami; po naprawie 1,40 s → 694 ms | bariera spin wymaga osobnego wątku systemowego dla każdego zadania ([T20. Bariera po każdym operatorze, stałe wątki robocze i liczba wątków](#t20-bariera-po-każdym-operatorze-stałe-wątki-robocze-i-liczba-wątków)) |
| Gęsta fuzja gate+up+SiLU dla MLP | [`69fbdb6aa4c7`](https://github.com/lucienhuangfu/eLLM/commit/69fbdb6aa4c7aa40079e93817aa13c4c3d713c29), plik usunięty w [`4cf2df98eebd`](https://github.com/lucienhuangfu/eLLM/commit/4cf2df98eebd8dd71d501aa0e734b442bcac2b86) | brak powodu; kernel przetrwał tylko w MoE ([T11. Potok MoE: gate, up i SiLU w jednym kernelu, down z wagą routingu, scalanie z residualem](#t11-potok-moe-gate-up-i-silu-w-jednym-kernelu-down-z-wagą-routingu-scalanie-z-residualem)) | — |
| Prototyp AMX-FP16 dla GEMM | [`3627c28a1691`](https://github.com/lucienhuangfu/eLLM/commit/3627c28a16918e29b57f61c5bf3d9692f22e9e05) | nigdy niepodłączony; 3 z 16 wierszy kafla zajęte, pakowanie skalarne w każdym kroku | AMX dostał się do silnika dopiero przez gotowy BRGEMM z LibTorch ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)) |

Powtarzający się wzór: zmiany, które ograniczały powtórną pracę na danych (wspólny prepack, przycinanie causal, residual w pierwszym panelu), dawały zysk. Zmiany oparte na modelu kosztu bez pomiaru (bariera z wyrównaniem, rotacja głów, gather w gate+up) były wycofywane albo okazywały się zależne od maszyny.

## Lekcje dla innych silników

1. **Licz przejścia po wagach w prefillu** (lokalne CPU, mobilne). Każdy chunk albo `ubatch` to kolejne przejście przez wszystkie wagi, a przy wagach kwantyzowanych i BLAS także kolejna dekwantyzacja. eLLM pokazuje górną granicę: jeden przebieg, jeśli pamięć na aktywacje pozwala ([T1. Statyczny graf operatorów i prefill całego promptu w jednym przebiegu](#t1-statyczny-graf-operatorów-i-prefill-całego-promptu-w-jednym-przebiegu)). Na urządzeniach z limitem pamięci szukaj największego `ubatch`, który mieści się w budżecie.
2. **Zainicjuj akumulator drugim składnikiem** (wszystkie silniki z własnym GEMM). Residual albo bias jako start akumulatora w pierwszym panelu K usuwa przebieg kopiowania i osobny operator ([T7. MatMulAdd: residual jako początkowa wartość akumulatora w pierwszym panelu K](#t7-matmuladd-residual-jako-początkowa-wartość-akumulatora-w-pierwszym-panelu-k)).
3. **W attention causal tnij pracę na poziomie bloku i dziel ją drobno** (CPU serwerowe). Zadania (głowa, blok wierszy), zakres kluczy ucięty do widocznych i przydział od najcięższych zadań dały w eLLM spadek bariery o 92% ([T3. Zadania attention po głowie Q i bloku wierszy, przydział LPT i przycinanie kolumn causal](#t3-zadania-attention-po-głowie-q-i-bloku-wierszy-przydział-lpt-i-przycinanie-kolumn-causal)).
4. **Dziel kosztowne przygotowanie danych między konsumentów** (CPU i GPU z GQA). Jedno pakowanie K i V na głowę KV dla ośmiu głów Q zamiast ośmiu ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)); w decode fuzja głów przegrywa z równoległością ([T5. Natywny kernel GQA8: jeden odczyt K i V dla ośmiu głów Q](#t5-natywny-kernel-gqa8-jeden-odczyt-k-i-v-dla-ośmiu-głów-q)).
5. **Dobieraj kafle z budżetu cache, a wybieraj pomiarem** (CPU z SMT). Wzór na przestrzeń roboczą daje kandydatów, najlepszy różnił się między dwiema maszynami ([T4. Rozmiar bloków BRGEMM dobrany do budżetu L2](#t4-rozmiar-bloków-brgemm-dobrany-do-budżetu-l2)).
6. **Zwalniaj źródło zaraz po kopiowaniu lub pakowaniu** (silniki, które kopiują wagi). `MADV_DONTNEED` na przeczytanym zakresie pliku, `free` oryginału po prepacku, mapowania tymczasowe dla buforów, które mają wrócić do systemu ([T6. Szczyt pamięci przy długich promptach: zwalnianie wag po prepacku, ładowanie z MADV_DONTNEED, węższe indeksy](#t6-szczyt-pamięci-przy-długich-promptach-zwalnianie-wag-po-prepacku-ładowanie-z-madv_dontneed-węższe-indeksy)).
7. **Mierz pracę i czekanie osobno i zapisuj porażki** (wszystkie). Dziennik eLLM z tabelami przed i po oraz listą odrzuconych prób jest wart więcej niż pojedyncze liczby w opisach PR ([T22. Profil czasu pracy i czekania na barierze dla każdego operatora oraz dziennik pomiarów](#t22-profil-czasu-pracy-i-czekania-na-barierze-dla-każdego-operatora-oraz-dziennik-pomiarów)).
8. **Uważaj na precyzję akumulacji** (silniki FP16 na CPU). Akumulacja FP16 w GEMM daje błędy rzędu procentów i zmusza do luzowania testów ([T10. Mikrokernel 3x32 AVX-512 FP16 z akumulacją w FP16 i statyczny podział kafli](#t10-mikrokernel-3x32-avx-512-fp16-z-akumulacją-w-fp16-i-statyczny-podział-kafli)); BRGEMM z akumulatorem FP32 był w eLLM i szybszy, i dokładniejszy ([T2. Prefill attention przez BRGEMM z LibTorch na AMX-FP16 ze wspólnym prepackiem K i V](#t2-prefill-attention-przez-brgemm-z-libtorch-na-amx-fp16-ze-wspólnym-prepackiem-k-i-v)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `5df8de26ed42`; jednostką jest commit squash albo zmergowany pull request. 42 z 121 commitów to merge'e (PR albo gałąź `develop`), które wnoszą łącznie kilkaset pod-commitów; opisy pod-commitów czytano dla wszystkich kandydatów, a najważniejsze pod-commity cytowane są w raporcie wprost.
- Pominięte automatycznie: 44 commity zmieniające tylko docs, CI lub testy. Pozostałe 77 przejrzane po opisie i `diffstat`.
- Przeczytane w całości (diff i opis PR): 37 z 37 kandydatów. W dużych merge'ach (np. [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4) z 200 plikami, [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3) z 13 pod-commitami) czytano pliki i pod-commity związane z wydajnością; refaktory, serwer HTTP i testy przejrzano tylko po opisie.
- Liczby pochodzą z `benchmark.md`, dziennika `docs/design/operators/prefill-decode-jason.md` (przy każdej liczbie podany commit, który dodał fragment) i z opisów trzech commitów. Pomiary są pojedynczymi uruchomieniami autorów, zwykle bez rozrzutu; dziennik sam ostrzega o wahaniach ±30% pracy wątku. Żadnej liczby nie powtórzono.
- Szacunki oznaczone „Interpretacja” (rozmiary KV, ruch pamięci przy residualu w unpolar, cechy ARM procesora M1) nie pochodzą z repozytorium i wymagają sprawdzenia.
- Kod `third_party/sglang` jest w repozytorium tylko linkiem do lokalnej kopii autora; nie analizowano go. Porównania z llama.cpp dotyczą tagu b12110, z którego korzysta unpolar.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2026-09-03 | [`4224c91ab26d`](https://github.com/lucienhuangfu/eLLM/commit/4224c91ab26d02cec30f19661a53c3f75ac712b3) | `attention` | Merge branch 'develop' of https://github.com/lucienhuangfu/eLLM into develop | T2, T3, T4, T5, T6, T9 |
| 2026-06-11 | [`a77bf0dae089`](https://github.com/lucienhuangfu/eLLM/commit/a77bf0dae0890bd21dfa0e766d2fefb50e14d542) | `model-architecture` | Gate/Up Moe optimization | T13 |
| 2026-06-11 | [`73549e84a327`](https://github.com/lucienhuangfu/eLLM/commit/73549e84a327edd7ea8e5e016c85e153006b1740) | `kernels` | Left Matrix pack optimization 1 | T7, T13, T22 |
| 2026-06-11 | [`0623c3c97f32`](https://github.com/lucienhuangfu/eLLM/commit/0623c3c97f324c5ee210e769183a7c3f79d14922) | `kernels` | Moe operator optimization | T7, T8, T13 |
| 2026-06-10 | [`d54c044672c6`](https://github.com/lucienhuangfu/eLLM/commit/d54c044672c62d435915558405ea5e1eb4521a6b) | `attention` | Prefill accelerate | T5, T8, T20, T22 |
| 2026-06-10 | [`1bedbff8671c`](https://github.com/lucienhuangfu/eLLM/commit/1bedbff8671c757fba02967ef454fd3f3928f243) | `attention` | Decode accelerate by kv cache optimization and kernel optimization | T19 |
| 2026-06-09 | [`85086a0889e1`](https://github.com/lucienhuangfu/eLLM/commit/85086a0889e14b8ce448ae8fecfc70ba3f2156e2) | `tooling` | Add the first token time | T22 |
| 2026-06-09 | [`583152a8edcd`](https://github.com/lucienhuangfu/eLLM/commit/583152a8edcd3903f3c7c456e7e41d44d7d737a4) | `cpu-overhead` | fix: enable true multi-threaded parallelism, fix scheduling, improve alignment | T20 |
| 2026-06-08 | [`a2499c1568ed`](https://github.com/lucienhuangfu/eLLM/commit/a2499c1568ed9762122f05dae53ee1fe55e51643) | `cpu-overhead` | Merge remote-tracking branch 'origin/feature/serve' into develop | T20 |
| 2026-06-02 | [`75b762c227ea`](https://github.com/lucienhuangfu/eLLM/commit/75b762c227ead749d0690dd9ed1ef49fcbc5b728) | `cpu-overhead` | Feature/runtest (#44) | T6, T10, T15, T20 |
| 2026-05-29 | [`d3f5e1766ee5`](https://github.com/lucienhuangfu/eLLM/commit/d3f5e1766ee5f7310712b006cf3e8233c4330581) | `sampling-output` | Merge feature/sample: keep our fixes, add sampling + new modules | T15 |
| 2026-05-29 | [`1e01f61eecb7`](https://github.com/lucienhuangfu/eLLM/commit/1e01f61eecb70d3344d7a054b3d48423614477b7) | `kv-cache` | Feature/runtest (#41) | T10, T16, T17 |
| 2026-05-22 | [`bd33e869bfd8`](https://github.com/lucienhuangfu/eLLM/commit/bd33e869bfd859d47e7544e14b90a67ae95c1ac4) | `attention` | Block Flash Attention Beta Version (#40) | T19 |
| 2026-05-21 | [`f5113a9e6aaa`](https://github.com/lucienhuangfu/eLLM/commit/f5113a9e6aaa8ec38812730ce30fa290cac08cd4) | `memory` | Feature/prefill (#38) | T1, T17, T18 |
| 2026-05-21 | [`bbcd2f201897`](https://github.com/lucienhuangfu/eLLM/commit/bbcd2f201897badfdf059a9fca2b4c2d65c03fef) | `kernels` | Refactor MoE routing and matmul operator internals (#39) | T12 |
| 2026-05-18 | [`3627c28a1691`](https://github.com/lucienhuangfu/eLLM/commit/3627c28a16918e29b57f61c5bf3d9692f22e9e05) | `hardware-backends` | Feature/amx (#36) | T10 |
| 2026-05-18 | [`0ba8c39157ed`](https://github.com/lucienhuangfu/eLLM/commit/0ba8c39157edcad24d07f945e3fdccaf97cd5a9b) | `model-architecture` | Moe_Routing Related (#34) | T12 |
| 2026-05-15 | [`9abf3e0536c9`](https://github.com/lucienhuangfu/eLLM/commit/9abf3e0536c94b3a1b300ae8d03e85d341596b1c) | `kernels` | For multiply basic change | T8 |
| 2026-04-29 | [`3a6574452552`](https://github.com/lucienhuangfu/eLLM/commit/3a657445255239639e0b84a5c7c297a59425c6b4) | `batching-scheduling` | Merge branch 'feature/m2_5' into develop | T1, T14, T16, T18, T20 |
| 2026-04-10 | [`5dd0e3e4475d`](https://github.com/lucienhuangfu/eLLM/commit/5dd0e3e4475db1d1fab499aad81fdd9240ac4fca) | `kernels` | Merge branch 'develop' of https://github.com/lucienhuangfu/eLLM into develop | T9, T20, T21, T22 |
| 2026-01-26 | [`96df4e18e008`](https://github.com/lucienhuangfu/eLLM/commit/96df4e18e00835dd938fb92918d39779af91311d) | `graphs-compilation` | Beta version (#28) | T9 |
| 2025-12-22 | [`e2d16fdce0f3`](https://github.com/lucienhuangfu/eLLM/commit/e2d16fdce0f32a917dda9855b2e1a9993de2aa03) | `kernels` | The part of compiler finished (#25) | T7 |
| 2025-12-22 | [`9dab2b087d29`](https://github.com/lucienhuangfu/eLLM/commit/9dab2b087d2919e5a4705a35209ecdb4e80c587f) | `kernels` | Mul test3 (#26) | — |
| 2025-12-19 | [`5dfe6c3f3af2`](https://github.com/lucienhuangfu/eLLM/commit/5dfe6c3f3af2b2a03b3397a8a67242f8a09e4622) | `kernels` | Mul test2 (#24) | — |
| 2025-12-17 | [`ffdbb81622a0`](https://github.com/lucienhuangfu/eLLM/commit/ffdbb81622a0559b21f2885c605b1441b1001fb5) | `kernels` | Change the expert_silu part (#22) | T11 |
| 2025-12-17 | [`e9fbf8898da2`](https://github.com/lucienhuangfu/eLLM/commit/e9fbf8898da21a35519223c9d20512d4075db3a2) | `kernels` | add test for matmul3 (#23) | — |
| 2025-12-16 | [`5206d0d9edcb`](https://github.com/lucienhuangfu/eLLM/commit/5206d0d9edcb63b7c2d791c204533a0f25023792) | `kernels` | Mul test (#21) | — |
| 2025-12-15 | [`1255a61c4736`](https://github.com/lucienhuangfu/eLLM/commit/1255a61c47369aaf8c148fe7baf29a95d7a875db) | `kernels` | Multiply (#20) | T7, T9, T11, T15 |
| 2025-12-12 | [`8ab291e31666`](https://github.com/lucienhuangfu/eLLM/commit/8ab291e316665ae4b1c54c65cf12acce7d011073) | `kernels` | update exp | T14 |
| 2025-11-25 | [`0841b088eb14`](https://github.com/lucienhuangfu/eLLM/commit/0841b088eb14d65cd33c4836125dca0b860fbfa1) | `kernels` | Integration (#17) | T14 |
| 2025-11-19 | [`a612f4cca9d6`](https://github.com/lucienhuangfu/eLLM/commit/a612f4cca9d69a393aac0481a18ebf748f2ecf45) | `model-architecture` | Softmax (#16) | T12, T14, T15 |
| 2025-10-09 | [`4c9bc928cdd6`](https://github.com/lucienhuangfu/eLLM/commit/4c9bc928cdd67c9cfea00dd0c59d533ae198bd7b) | `kernels` | Moe (#14) | T8, T9, T11 |
| 2025-09-14 | [`f0a7ea3058ac`](https://github.com/lucienhuangfu/eLLM/commit/f0a7ea3058acccb7430833305c38a492334930ad) | `kernels` | Fix the matrix multiplication (#10) | T9, T10 |
| 2025-09-05 | [`4db3c28a6d27`](https://github.com/lucienhuangfu/eLLM/commit/4db3c28a6d2738ee5b8db664c9d12bac2cffbd9a) | `graphs-compilation` | Sequence (#7) | T1, T10 |
| 2025-07-03 | [`7d2988b280bc`](https://github.com/lucienhuangfu/eLLM/commit/7d2988b280bca665578136188ed0ed39ed55abdc) | `model-architecture` | Rotate (#2) | T8 |
| 2025-07-01 | [`5638e593eda7`](https://github.com/lucienhuangfu/eLLM/commit/5638e593eda78cb4defd27746d9492137ffef175) | `kernels` | Invert sqrt (#1) | — |
| 2025-06-30 | [`34449089a5ea`](https://github.com/lucienhuangfu/eLLM/commit/34449089a5ea647f82f2ab40903d88f87e99b2b4) | `graphs-compilation` | publish | T1, T17, T19, T20, T21 |
