# llama.cpp: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`a4e4ef8d00c4`](https://github.com/ggml-org/llama.cpp/commit/a4e4ef8d00c417297e100ffa6a021b2f77b66663) z 2026-12-09 |
| Historia | 2023-03-10 – 2026-12-09: 13123 commity w historii głównej (first-parent) |
| Przegląd | 11695 przejrzanych po opisie, 1428 pominiętych automatycznie (tylko docs, CI, testy), 3448 związanych z wydajnością, ok. 325 przeczytanych w całości |
| Data analizy | 2026-12-09 |

## Najważniejsze wnioski

- Fundamentem llama.cpp jest kwantyzacja blokowa wag z kwantyzacją aktywacji do 8 bitów w locie, dzięki której wewnętrzna pętla mnożeń liczy na liczbach całkowitych ([T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). Kolejne generacje formatów zmniejszały liczbę bitów na wagę: k-quants, i-quants z importance matrix, a w 2026 roku MXFP4, NVFP4 i FP8 ([T2. K-quants: super-bloki po 256 wag z kwantyzowanymi skalami i mieszanki typów](#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów), [T3. I-quants i importance matrix: kraty E8, nieliniowy IQ4_NL i statystyki aktywacji](#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji), [T4. Nowe formaty: ternarne TQ1_0 i TQ2_0, MXFP4, NVFP4, FP8 E4M3 i polityka precyzji W4A4](#t4-nowe-formaty-ternarne-tq1_0-i-tq2_0-mxfp4-nvfp4-fp8-e4m3-i-polityka-precyzji-w4a4)).
- Pamięć: wagi mapowane z pliku ([T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)) i jeden bufor obliczeń planowany według czasu życia tensorów ([T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów); PR #2411: „398 MB” → „153 MB”) pozwalają uruchamiać modele większe niż pamięć procesu. Bufor wyjściowy i rezerwacja grafu tylko dla żądanych logitów ([T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)) i ograniczenie rezydentnych stron hosta ([T11. Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)) to dalsze kroki w tym samym kierunku.
- Na GPU największe skoki dały cały graf z KV cache w VRAM (PR #1827: prefill 7B „452 | 990 | 2.19”, [T23. Offload na GPU: od cuBLAS przez -ngl do całego grafu i KV cache w VRAM](#t23-offload-na-gpu-od-cublas-przez--ngl-do-całego-grafu-i-kv-cache-w-vram)) i kwantyzowany GEMM na int8 tensor cores (PR #7676: „1.84” przy ubatchu 64, [T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)), a potem FlashAttention, CUDA graphs i fuzje ([T26. Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv), [T27. CUDA graphs: graf tokenu nagrany raz i odtwarzany, potem dzielony na kawałki](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki), [T28. Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu)). Pipeline parallelism podniósł prefill 7B „from 7113 t/s to 22931 t/s with 8 GPUs” ([T30. Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)).
- Prefill na CPU przyspieszały kolejno llamafile tinyBLAS ([T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)), instrukcje int8 na ARM ([T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)), przepakowanie wag ([T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)) i KleidiAI ([T18. KleidiAI: mikrokernele Arm z wyborem w czasie działania (dotprod, i8mm, SME2)](#t18-kleidiai-mikrokernele-arm-z-wyborem-w-czasie-działania-dotprod-i8mm-sme2)). Najmocniejsze pomiary na Apple (repack Q8_0 3,57–3,72× na M4 Max, KleidiAI z SME2 504 wobec 44 t/s na M4) porównują się jednak ze ścieżką CPU bez BLAS-u, a nie z Accelerate.
- Serwowanie i generowanie: parallel decoding na wspólnym KV cache, continuous batching z ponownym użyciem prefiksu i speculative decoding od modeli draft po MTP, EAGLE3, DFlash i DSpark ([T34. API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq), [T69. Serwer: sloty, continuous batching, ponowne użycie prefiksu i prompt cache w RAM](#t69-serwer-sloty-continuous-batching-ponowne-użycie-prefiksu-i-prompt-cache-w-ram), [T71. Speculative decoding z modelem draft: od PoC przez serwer do probabilistycznego draftowania](#t71-speculative-decoding-z-modelem-draft-od-poc-przez-serwer-do-probabilistycznego-draftowania), [T73. Drafting z cech modelu docelowego: MTP, EAGLE3, DFlash i DSpark](#t73-drafting-z-cech-modelu-docelowego-mtp-eagle3-dflash-i-dspark)).
- Modele hybrydowe z Gated DeltaNet (Qwen3-Next, Qwen3.5) dostały w 2026 roku jeden op fused na warstwę ([T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)) i pamięć hybrydową z kopią sekwencji jako copy-on-write ([T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)). Szybkie wersje chunked tego opu istnieją tylko na GPU; na CPU op liczy rekurencję token po tokenie, a jedyna forma chunked na CPU zniknęła z kodu po b12110.
- Dla unpolar (llama.cpp b12110 na CPU iPhone'a z Accelerate jako BLAS-em i na Metalu Maca) 12 technik ma ocenę wysoką, 34 częściową (w tym backendy dla Windowsa, Linuksa, Androida i przeglądarek), 29 żadnej:
  - **wysoka, bez patcha w llama.cpp:** `n_outputs_max = 1`, bo rezerwacja grafu przewiduje dziś logity dla całego ubatcha, 10,24 MB przy 64 tokenach ([T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)); na iOS pytanie na sekwencji 0 z `n_seq_max = 1` (ok. 20 MB mniej stanu rekurencyjnego, [T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)) albo, zamiast tego, wspólny 37-tokenowy początek promptu na sekwencji 0 (ok. 155–160 ms mniej na element, [T34. API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq)); trwała pula wątków podpięta przez `llama_attach_threadpool` ([T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)); `GGML_CPU_ARM_ARCH` z `dotprod`, bo slice iOS prawdopodobnie kompiluje emulację iloczynów int8 ([T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). Wszystkie wymagają pomiaru na iPhone Air.
  - **wysoka, z eksperymentem albo patchem:** ścieżka int8 zamiast dekwantyzacji do F32 dla Accelerate, która zdejmuje bufor 26,9 MB ([T16. Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów), [T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag), [T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)); prefill Gated DeltaNet na CPU, gdzie op liczy rekurencję token po tokenie, a formę chunked na mnożeniach da się przetestować tylko na b12110 ([T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)); metadane grafu bez zerowania ([T11. Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)).
  - **wysoka, już w użyciu:** mmap ([T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)) i alokator grafu ([T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)).
  - **częściowa:** m.in. kwantyzowany KV dla karty O11, który oszczędza ok. 5,9 MB, ale odbiera CPU kafelkowy FlashAttention ([T35. Typy i układ KV cache: F16, kwantyzowane K i V oraz FP8](#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8), [T40. Rotacja Hadamarda przed kwantyzacją KV cache](#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache), [T33. FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)), `SSM_CONV` na CPU ([T45. SSM_CONV i SSM_SCAN: rekurencja Mamby w jednym opie, równe podziały ubatcha i konwolucja na CPU](#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu)) oraz siedem technik Metal dla Maca, w tym fuzje zmierzone na modelu unpolar ([T53. Fuzje operacji w backendzie Metal: SSM_CONV z SiLU, GDN z kopią stanu, normy i łańcuchy dodawań](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)).
  - **brak:** backendy dla sprzętu spoza platform docelowych, formaty poniżej 8 bitów, speculative decoding, sampling i serwowanie wielu użytkowników.

## Architektura w skrócie

llama.cpp to biblioteka C/C++ (`libllama`, katalog `src/`) z narzędziami (`llama-cli`, `llama-server`, `llama-bench`) zbudowana na bibliotece tensorowej ggml, utrzymywanej w tym samym repozytorium (`ggml/`). Model to plik GGUF. `llama_model_loader` mapuje go do pamięci ([T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)) i rozkłada wagi na bufory backendów, a użytkownik może to rozmieszczenie nadpisać ([T10. Rozmieszczanie tensorów między urządzeniami: override buforów, eksperci MoE w RAM i automatyczne dopasowanie parametrów](#t10-rozmieszczanie-tensorów-między-urządzeniami-override-buforów-eksperci-moe-w-ram-i-automatyczne-dopasowanie-parametrów)).

Przy każdym `llama_decode` biblioteka dzieli batch na ubatche (`n_ubatch`), buduje graf ggml z klasy architektury (`src/models/<arch>.cpp`) albo używa poprzedniego ([T9. Ponowne użycie grafu obliczeń między ubatchami](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami)), a `ggml_backend_sched` tnie graf na fragmenty dla backendów ([T7. Scheduler backendów: podział grafu na splity, kopie wejść i synchronizacje](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje)) i planuje bufory alokatorem grafu ([T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)). Backendy to CPU (z kernelami per ISA, [T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych), [T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)), BLAS ([T16. Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), CUDA z portami HIP i MUSA, Metal, Vulkan, SYCL, OpenCL, CANN, Hexagon, WebGPU, OpenVINO, RPC i kilka mniejszych. Pamięć sekwencji (`llama_memory`) to KV cache (zunifikowany albo strumienie, z oknem przesuwnym lub bez), pamięć rekurencyjna i hybrydowa łącząca oba rodzaje ([T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)).

Hot path ma cztery części: mnożenia na skwantyzowanych wagach (przy prefillu GEMM ograniczony mocą obliczeniową, przy decode GEMV ograniczony przepustowością pamięci), attention i rekurencje modeli hybrydowych, narzut hosta przy decode (budowa grafu, uruchamianie kerneli, synchronizacje) oraz ładowanie modelu. `llama-server` dodaje sloty, continuous batching, cache promptów i speculative decoding.

unpolar uruchamia b12110 (`cd959bae99ff`, 2026-11-04), który jest 1014 commitów za analizowanym HEAD. Na iOS i iPadOS liczy tylko na CPU, z Accelerate jako backendem BLAS, a na macOS na Metalu. Sekcje technik mówią, co jest w b12110, a co przyszło później.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych) | wysoka | Q8_0 to jedyny format wag unpolar; na iOS iloczyny Q8_0 × Q8_0 liczą LM head i ubatche poniżej 32 tokenów, a po wyłączeniu BLAS-u (karta O07) cały prefill, z aktywacjami zaokrąglanymi do 8 bitów zamiast dzisiejszego F32 |
| [T2. K-quants: super-bloki po 256 wag z kwantyzowanymi skalami i mieszanki typów](#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów) | brak | unpolar używa wyłącznie Q8_0, a kwantyzacja poniżej Q8_0 jest zakazana (MODEL-04); w pliku Q8_0 reguły mieszanek nic nie zmieniają |
| [T3. I-quants i importance matrix: kraty E8, nieliniowy IQ4_NL i statystyki aktywacji](#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji) | brak | unpolar używa wyłącznie Q8_0, a w b12110 `quantize_q8_0` ignoruje importance matrix, więc ani i-quants, ani imatrix nie zmieniają jego pliku |
| [T4. Nowe formaty: ternarne TQ1_0 i TQ2_0, MXFP4, NVFP4, FP8 E4M3 i polityka precyzji W4A4](#t4-nowe-formaty-ternarne-tq1_0-i-tq2_0-mxfp4-nvfp4-fp8-e4m3-i-polityka-precyzji-w4a4) | brak | unpolar ma tylko Q8_0; te formaty służą modelom ternarnym i checkpointom FP4/FP8 producentów, a polityka W4A4/W4A8 dotyczy wag 4-bitowych na CUDA |
| [T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów) | wysoka | mmap jest podstawą budżetu iOS (575 MB wag `pico-t`, a w ledgerze tylko 1,0 MB „mapped weights”); unpolar już go używa (`load_mode = MMAP`), a direct I/O i leniwe odczyty nie dotyczą iOS ani `qwen35` |
| [T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów) | wysoka | to bufor obliczeń 9,9 MB z ledgera iOS; jego rozmiar zależy od `n_ubatch` i od liczby rezerwowanych wierszy logitów ([T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)), więc to główna dźwignia karty O10 |
| [T7. Scheduler backendów: podział grafu na splity, kopie wejść i synchronizacje](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje) | częściowa | na iOS każdy split CPU to osobne wywołanie `ggml_graph_compute` (z jednorazową pulą wątków, [T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)), a splity CPU ↔ BLAS niczego nie kopiują; zmiany synchronizacji dotyczą GPU |
| [T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max) | wysoka | unpolar czyta jeden wiersz logitów, a przy domyślnym `n_outputs_max = 0` rezerwacja grafu w b12110 przewiduje `n_ubatch` wierszy (40 000 × 64 × 4 B = 10,24 MB); `n_outputs_max = 1` w `llama_context_params` to zmiana bez patcha, do zmierzenia (karta O10) |
| [T9. Ponowne użycie grafu obliczeń między ubatchami](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami) | częściowa | działa w b12110, ale unpolar między wywołaniami zmienia `n_tokens`, sekwencję i rozmiar widoku KV, więc graf powtarza się co najwyżej między pełnymi ubatchami promptu elementu |
| [T10. Rozmieszczanie tensorów między urządzeniami: override buforów, eksperci MoE w RAM i automatyczne dopasowanie parametrów](#t10-rozmieszczanie-tensorów-między-urządzeniami-override-buforów-eksperci-moe-w-ram-i-automatyczne-dopasowanie-parametrów) | brak | na iOS jest jedno urządzenie (CPU), a BLAS przyjmuje każdy bufor hosta, więc wagi i tak zostają w mapowaniu; na Macu wszystkie warstwy już są na GPU |
| [T11. Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania) | wysoka | #31437 (w b12110) sprawia, że zwolnione bufory ggml znikają z `phys_footprint` na iOS, a #32043 (po b12110) przestaje zerować trzy bufory metadanych grafu, co jest kandydatem do pozycji „allocator 10,0 MB” w ledgerze |
| [T12. Warmup i koszty pierwszego uruchomienia procesu](#t12-warmup-i-koszty-pierwszego-uruchomienia-procesu) | częściowa | warmup przenosi koszt pierwszego przebiegu, a nie go usuwa; w b12110 żyje w `common`, a nie w `libllama`, i dekoduje 2 tokeny, więc nie rozgrzewa ścieżki BLAS (karta O13) |
| [T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag) | wysoka | `tinyBLAS_Q0_ARM<block_q8_0>` liczy Q8_0 × Q8_0 na int8 prosto ze zmapowanych wag, bez bufora F32; w unpolar zadziała dopiero bez BLAS-u i z `__ARM_FEATURE_DOTPROD` w buildzie (karty O06 i O07) |
| [T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych) | wysoka | A19 ma SDOT i i8mm, ale slice iOS budowany bez `-march` prawdopodobnie kompiluje emulację przez `vmull_s8`; `GGML_CPU_ARM_ARCH` z `dotprod`, wspólnym dla wszystkich dopuszczonych urządzeń, włącza szybkie iloczyny Q8_0 bez zmiany wag (karta O06) |
| [T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora) | brak | repack przepisuje wagi do pamięci anonimowej (GGUF `pico-t` ma 575 MB przy limicie 130 MB na iOS), a reguły unpolar wykluczają repacking (PERF-08); unpolar ustawia `use_extra_bufts = false` |
| [T16. Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów) | wysoka | to dzisiejsza ścieżka prefillu na iOS; każdy MUL_MAT wag w ubatchu od 32 tokenów dekwantyzuje całą macierz Q8_0 do F32 (pozycja „Accelerate scratch” 26,9 MB w ledgerze), więc zmiany tej ścieżki to karty O07 i O12 |
| [T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza) | wysoka | build iOS nie ma OpenMP, więc bez `llama_attach_threadpool` każdy split CPU każdego `llama_decode` tworzy i kończy 3 wątki pthread; trwała pula z pauzą po decode to karta O05 |
| [T18. KleidiAI: mikrokernele Arm z wyborem w czasie działania (dotprod, i8mm, SME2)](#t18-kleidiai-mikrokernele-arm-z-wyborem-w-czasie-działania-dotprod-i8mm-sme2) | brak | KleidiAI pakuje wagi do własnej kopii w pamięci anonimowej, czyli to też repack (PERF-08, limit 130 MB), a Q8_0 dostaje jedną skalę na wiersz zamiast skali na blok 32 wartości |
| [T19. Warianty backendu CPU i wykrywanie cech procesora w czasie działania](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania) | częściowa | wybór wariantu w czasie działania wymaga bibliotek współdzielonych (`GGML_BACKEND_DL`), niedostępnych w statycznym XCFrameworku rozszerzenia; dla iOS zostaje stały `GGML_CPU_ARM_ARCH` (karta O06) |
| [T20. Dynamiczny podział pracy w MUL_MAT na CPU: kafelki pobierane atomowo przez wątki](#t20-dynamiczny-podział-pracy-w-mul_mat-na-cpu-kafelki-pobierane-atomowo-przez-wątki) | częściowa | działa już w b12110 i pomaga na mieszanych rdzeniach, ale w unpolar obejmuje tylko mnożenia, których nie bierze BLAS (LM head, końcówki ubatchy poniżej 32 tokenów); stanie się ważny, gdy karta O07 przeniesie prefill na CPU |
| [T21. Operacje poza mnożeniem macierzy na CPU: fuzja RMSNorm, wektorowy expf, cache RoPE i FP16](#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16) | częściowa | wszystko działa już w b12110 na samym NEON; przy BLAS-ie biorącym mnożenia normy, RoPE, SiLU i softmax zostają na CPU, a fuzja RMSNorm + MUL to jedyna fuzja CPU, więc kolejne (np. gated RMSNorm w 18 warstwach GDN) trzeba by dopisać |
| [T22. Ścieżki macierzowe x86: Intel AMX i kafelkowany mul_mat dla k-quants](#t22-ścieżki-macierzowe-x86-intel-amx-i-kafelkowany-mul_mat-dla-k-quants) | brak | obie ścieżki działają tylko na x86 (AMX, AVX2 i AVX-512 VNNI), a kafelkowany mul_mat nie obsługuje Q8_0 |
| [T23. Offload na GPU: od cuBLAS przez -ngl do całego grafu i KV cache w VRAM](#t23-offload-na-gpu-od-cublas-przez--ngl-do-całego-grafu-i-kv-cache-w-vram) | częściowa | Offload całego grafu na GPU działa na Windowsie i Linuksie z backendem CUDA; to najprostsza droga do szybszego prefillu na komputerach z GPU NVIDIA, do sprawdzenia wobec limitu odczytów 0,01. |
| [T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów) | częściowa | MMQ liczy GEMM na int8 na GPU NVIDIA pod Windowsem i Linuksem; unpolar dostaje go z backendem CUDA, a zysk i odczyty dla Q8_0 przy ubatchach 64 i 128 trzeba zmierzyć. |
| [T25. MMVQ: mnożenie macierz-wektor na wagach skwantyzowanych i aktywacjach q8_1](#t25-mmvq-mnożenie-macierz-wektor-na-wagach-skwantyzowanych-i-aktywacjach-q8_1) | brak | kernel CUDA dla decode (1–8 tokenów), a unpolar liczy tylko prefill na CPU i Metalu |
| [T26. Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv) | częściowa | Kernele FlashAttention działają w backendzie CUDA na Windowsie i Linuksie; obejmują tylko 6 warstw attention, więc zysk przy promptach do ok. 1000 tokenów trzeba zmierzyć. |
| [T27. CUDA graphs: graf tokenu nagrany raz i odtwarzany, potem dzielony na kawałki](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki) | brak | mechanizm CUDA dla decode; unpolar nie generuje tokenów, a jeden prefill na element wykonuje setki kerneli dużych, nie tysiące małych |
| [T28. Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu) | częściowa | Fuzje RMSNorm i gate/up działają w backendzie CUDA na Windowsie i Linuksie; unpolar dostaje je bez patcha, ale zysk dla qwen35 0.8B przy batchu 1 nie jest zmierzony. |
| [T29. Nakładanie kerneli na GPU: współbieżne streamy w grafie i Programmatic Dependent Launch](#t29-nakładanie-kerneli-na-gpu-współbieżne-streamy-w-grafie-i-programmatic-dependent-launch) | brak | mechanizmy CUDA dla decode, gdzie pojedyncze kernele nie zapełniają GPU; unpolar liczy prefill na CPU i Metalu |
| [T30. Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism) | brak | unpolar liczy na jednym urządzeniu; z tej linii pochodzi tylko podział batcha na ubatche (`n_ubatch`), który unpolar stroi |
| [T31. Jedno źródło CUDA dla HIP/ROCm i MUSA: makra producentów i strojenie per architektura](#t31-jedno-źródło-cuda-dla-hiprocm-i-musa-makra-producentów-i-strojenie-per-architektura) | częściowa | To droga do GPU AMD (HIP/ROCm) na Windowsie i Linuksie z tego samego kodu co CUDA; prefill i odczyty Q8_0 na takim GPU trzeba zmierzyć. |
| [T32. Pula VRAM na pamięci wirtualnej (VMM) dla buforów tymczasowych](#t32-pula-vram-na-pamięci-wirtualnej-vmm-dla-buforów-tymczasowych) | brak | dotyczy VRAM w CUDA; na CPU podobną rolę gra planowanie bufora obliczeń w [T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów) |
| [T33. FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv) | częściowa | w b12110 sześć warstw attention `qwen35` liczy już FA na CPU, co usuwa macierz KQ z bufora obliczeń; zmierzone zyski czasu pojawiają się dopiero przy kontekście od 1024 tokenów, a kwantyzowany KV traci kafelki |
| [T34. API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq) | wysoka | na tym mechanizmie stoi przepływ unpolar (`seq_cp` prefiksu kosztuje w KV tylko metadane), a na iOS druga sekwencja mogłaby trzymać wspólne 37 tokenów szablonu zamiast stanu elementu, którego przy 0–1 pytaniu nikt nie czyta ponownie |
| [T35. Typy i układ KV cache: F16, kwantyzowane K i V oraz FP8](#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8) | częściowa | KV trzyma tylko 6 warstw attention (12,6 MB w F16); K i V w Q8_0 zdjęłyby ok. 5,9 MB, ale na CPU zabierają prefillowi kafelkowy kernel FA i dodają dryf, który musi zmieścić się w 0,01 (karta O11) |
| [T36. Zapisy KV przez ggml_set_rows, wyrównanie n_kv i stały kształt grafu](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu) | brak | w b12110 to jedyna ścieżka zapisu KV na CPU i w Metalu i nie ma czego włączać; `n_ctx` 1024 i 2048 są wielokrotnościami 256, więc bufor nie traci miejsca na dopełnienie |
| [T37. Zunifikowany KV cache kontra osobne strumienie sekwencji (high-throughput mode)](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode) | brak | strumienie przyspieszają wiele niezależnych sekwencji; unpolar potrzebuje `kv_unified` (i go ma), bo ze strumieniami `seq_cp` kopiowałby cały strumień K i V, a sekwencja dostawałaby na iOS tylko 512 komórek |
| [T38. Cache okna przesuwnego: SWA i iSWA](#t38-cache-okna-przesuwnego-swa-i-iswa) | brak | `qwen35` nie ma warstw z oknem przesuwnym (`swa_type` zostaje `LLAMA_SWA_TYPE_NONE`), więc dostaje zwykłe `llama_memory_hybrid` bez cache SWA |
| [T39. K-shift i defragmentacja KV cache](#t39-k-shift-i-defragmentacja-kv-cache) | brak | unpolar niczego nie generuje i nie zapełnia kontekstu, defragmentacji w b12110 już nie ma, a KV cache `qwen35` (IMROPE) w ogóle nie obsługuje K-shiftu |
| [T40. Rotacja Hadamarda przed kwantyzacją KV cache](#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache) | częściowa | działa tylko z kwantyzowanym KV (karta O11); dla Q8_0 w `qwen35` (głowa 256) włącza się sama w b12110 i na iOS liczy się jako FWHT na CPU, a w PR #21038 przywraca PPL Qwen3 0.6B z cache q8_0 do poziomu F16 |
| [T41. flash_attn_ext_rows: lista wierszy KV dla zunifikowanego cache wielu sekwencji](#t41-flash_attn_ext_rows-lista-wierszy-kv-dla-zunifikowanego-cache-wielu-sekwencji) | częściowa | działa w b12110 (`kv_unified` i FA na CPU), ale przy jednej sekwencji na decode i komórkach elementu współdzielonych po `seq_cp` lista wierszy obejmuje prawie cały zajęty cache, a dopełnienie do 256 wierszy może dodać zamaskowane wiersze |
| [T42. Attention DeepSeek: MLA z KV cache z samego latentu i sparse attention z indekserem top-k](#t42-attention-deepseek-mla-z-kv-cache-z-samego-latentu-i-sparse-attention-z-indekserem-top-k) | brak | `qwen35` ma w warstwach attention zwykłe GQA, bez latentnego KV i bez sparse attention |
| [T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu) | wysoka | ten op liczy 18 z 24 warstw `qwen35` w każdym prefillu na iOS; na CPU to szeregowa rekurencja F32 po tokenach, równoległa tylko po 16 głowach, bez GEMM i bez Accelerate (karta O08) |
| [T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie) | wysoka | stan rekurencyjny (40,4 MB) skaluje się z `n_seq_max`, a nie z `n_ctx`; na iOS element ma 0 albo 1 pytanie, więc pytanie na sekwencji 0 i `n_seq_max = 1` zdjęłyby ok. 20 MB i kopię stanu |
| [T45. SSM_CONV i SSM_SCAN: rekurencja Mamby w jednym opie, równe podziały ubatcha i konwolucja na CPU](#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu) | częściowa | każda z 18 warstw GDN `qwen35` liczy `SSM_CONV` na CPU skalarnie w F32 i tworzy transponowany concat [3+T, 6144]; b12110 ma już szybki concat, ale nie ma fuzji z SiLU ani wersji NEON samej konwolucji |
| [T46. Porządki w grafie Qwen3-Next i Qwen3.5: mniej kopii, transpozycji i powtórzeń](#t46-porządki-w-grafie-qwen3-next-i-qwen35-mniej-kopii-transpozycji-i-powtórzeń) | częściowa | zmiany są w b12110, ale większość dotyczyła ścieżek non-fused, nieosiągalnych w b12110; na CPU w prefillu `qwen35` zostają tylko reshape alfy i rozgłaszanie Q/K w opie fused, a `SSM_A_NOSCAN` ma znaczenie dla Metalu na Macu |
| [T47. Kopie stanu rekurencyjnego w grafie: jeden gather, mniej splitów i odczyt w miejscu](#t47-kopie-stanu-rekurencyjnego-w-grafie-jeden-gather-mniej-splitów-i-odczyt-w-miejscu) | częściowa | w b12110 każda warstwa GDN przenosi stan 1 MiB do trzech razy na ubatch; #30139 (po b12110) usuwa gather dla ubatchy 2..N, ale w PR prefill się nie zmienił (pp512 ×1,001), a bufor obliczeń nie maleje |
| [T48. Scalone projekcje przy konwersji GGUF: QKV z bramką i beta z alfa w jednym GEMM](#t48-scalone-projekcje-przy-konwersji-gguf-qkv-z-bramką-i-beta-z-alfa-w-jednym-gemm) | częściowa | wymaga przesunięcia pinu i GGUF przekonwertowanego konwerterem z HEAD, a przy dzisiejszym BLAS-ie scalona macierz QKV+Z (8192 × 1024) stałaby się największą wagą, więc powiększyłaby bufor F32 Accelerate |
| [T49. Rollback stanu rekurencyjnego dla speculative decoding: snapshoty stanu, potem replay](#t49-rollback-stanu-rekurencyjnego-dla-speculative-decoding-snapshoty-stanu-potem-replay) | brak | unpolar nie generuje tokenów, więc nie wycofuje draftów (`n_rs_seq = 0`); w b12110 i HEAD ta ścieżka jest nieaktywna i nic nie kosztuje |
| [T50. Backend Metal: cały graf na GPU Apple i bufory współdzielone bez kopii wag](#t50-backend-metal-cały-graf-na-gpu-apple-i-bufory-współdzielone-bez-kopii-wag) | częściowa | na Macu Metal liczy cały graf `qwen35` z KV cache na zmapowanych wagach bez drugiej kopii, a częściowy graf był już 1,5 raza szybszy od buildu bez Metalu (M24); na iOS Metal jest wyłączony (74–76 MB za samo linkowanie) |
| [T51. Mnożenia macierzy na Metalu: simdgroup mul_mm, few-row MMA, mat-vec i kernele Q8_0](#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0) | częściowa | na Macu każde mnożenie wag Q8_0 w prefillu elementu i pytania (powyżej 16 tokenów) liczy `kernel_mul_mm_q8_0_f32`; na iOS te kernele nie działają, bo Metal jest wyłączony |
| [T52. Wysyłanie pracy na Metalu: asynchroniczne command buffery i współbieżne dispatche](#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche) | częściowa | w b12110 współbieżność i przestawianie grafu są domyślnie włączone i dały na najbliższym zmierzonym modelu (qwen3 0.6B Q8_0, pp512) 1,04 i 1,02; dotyczy tylko buildu macOS |
| [T53. Fuzje operacji w backendzie Metal: SSM_CONV z SiLU, GDN z kopią stanu, normy i łańcuchy dodawań](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań) | częściowa | PR #28948 zmierzył model unpolar (qwen35 0.8B Q8_0, pp2048): 1,01 na M2 Ultra i 1,02 na M5 Max; fuzje dla `qwen35` są w b12110, ale działają tylko w buildzie macOS |
| [T54. FlashAttention na Metalu: pomijanie zamaskowanych bloków i strojenie FA-vec dla rodzin GPU Apple](#t54-flashattention-na-metalu-pomijanie-zamaskowanych-bloków-i-strojenie-fa-vec-dla-rodzin-gpu-apple) | brak | przy promptach unpolar (do ok. 1000 tokenów, FA tylko w 6 z 24 warstw) pomijanie bloków dało 0,99–1,02 (qwen3 0.6B Q8_0, pp512–pp2048), a FA-vec działa tylko poniżej 20 wierszy zapytań; na iOS Metal jest wyłączony |
| [T55. Residency sets i heartbeat: wagi utrzymywane w pamięci GPU między żądaniami](#t55-residency-sets-i-heartbeat-wagi-utrzymywane-w-pamięci-gpu-między-żądaniami) | częściowa | elementy przychodzą na Macu z przerwami, a bez działających residency sets pierwszy graf po ponad ok. 1 s bezczynności płaci za ponowne przypięcie pamięci GPU (setki ms na M2 Ultra); mechanizm jest w b12110, ale wygasa po 180 s bez obliczeń |
| [T56. Biblioteka shaderów Metal: kompilacja przy starcie i pipeline'y przy pierwszym użyciu](#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu) | częściowa | domyślny build b12110 kompiluje źródło shaderów przy starcie każdego procesu (sekundy przy pustym cache shaderów), a pipeline'y tworzy w pierwszym prefillu; na Macu to koszt pierwszego elementu świeżego procesu (karta O13), na iOS nie dotyczy |
| [T57. Metal 4 tensor API na M5+ i A19+](#t57-metal-4-tensor-api-na-m5-i-a19) | brak | podłogowy Mac ma M4 (rodzina Apple9), na którym tensor API jest domyślnie wyłączone w b12110 i HEAD („M4, M4 Max: no significant difference”); A19 jest na liście, ale iOS działa bez Metalu |
| [T58. SSM_CONV i fused GATED_DELTA_NET na Metalu](#t58-ssm_conv-i-fused-gated_delta_net-na-metalu) | częściowa | na Macu ten kernel liczy 18 z 24 warstw `qwen35`, szeregowo po tokenach i bez wersji chunked także w HEAD; fused GDN dał na Metalu 1,12 dla qwen35 27B Q8_0 (pp512), ale dla 0,8B pomiaru prefillu nie ma |
| [T59. Backend Vulkan: shadery SPIR-V, lżejsze bariery, fuzje i mat-vec na iloczynach int8](#t59-backend-vulkan-shadery-spir-v-lżejsze-bariery-fuzje-i-mat-vec-na-iloczynach-int8) | częściowa | Vulkan obejmuje GPU różnych producentów na Windowsie, Linuksie i Androidzie, więc to główny kandydat na backend GPU poza Apple; prefill Q8_0 i odczyty w granicy 0,01 trzeba zmierzyć. |
| [T60. Vulkan cooperative matrix: coopmat1 i coopmat2 dla mnożeń i FlashAttention](#t60-vulkan-cooperative-matrix-coopmat1-i-coopmat2-dla-mnożeń-i-flashattention) | częściowa | Cooperative matrix przyspiesza w Vulkanie mnożenia i FlashAttention na GPU z tym rozszerzeniem pod Windowsem, Linuksem i Androidem; wymaga pomiaru prefillu i dryfu odczytów. |
| [T61. Backend SYCL dla GPU Intel: migracja z CUDA, reorder wag, ESIMD, oneMKL i nagrywanie grafów](#t61-backend-sycl-dla-gpu-intel-migracja-z-cuda-reorder-wag-esimd-onemkl-i-nagrywanie-grafów) | częściowa | SYCL to ścieżka dla GPU Intela pod Windowsem i Linuksem; reorder wag kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pamięć i porównać z Vulkanem. |
| [T62. Backend Hexagon dla NPU Qualcomma: HVX, VTCM, macierze HMX i potoki DMA](#t62-backend-hexagon-dla-npu-qualcomma-hvx-vtcm-macierze-hmx-i-potoki-dma) | częściowa | Backend Hexagon celuje w NPU telefonów z Androidem na Snapdragonie; kernele HMX liczą w fp16, więc trzeba zmierzyć obsługę qwen35 w Q8_0, czas na element i dryf odczytów. |
| [T63. OpenCL dla Adreno: wagi jako struct-of-arrays w image1d_buffer i prefill na int8](#t63-opencl-dla-adreno-wagi-jako-struct-of-arrays-w-image1d_buffer-i-prefill-na-int8) | częściowa | OpenCL dla Adreno to ścieżka GPU na Androidzie z prefillem na int8; konwersja wag przy ładowaniu kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pik pamięci i porównać z Vulkanem. |
| [T64. Backend CANN dla Ascend: aclnn, graf ACL z cache LRU i układ wag NZ](#t64-backend-cann-dla-ascend-aclnn-graf-acl-z-cache-lru-i-układ-wag-nz) | brak | NPU Huawei Ascend; unpolar nie używa NPU, a konwersja wag do formatu NZ przy ładowaniu to repack |
| [T65. Backend WebGPU: Dawn natywnie i przeglądarka przez Emscripten](#t65-backend-webgpu-dawn-natywnie-i-przeglądarka-przez-emscripten) | częściowa | WebGPU to droga do inference w Chrome, Edge, Firefox i Safari bez natywnej aplikacji; PR nie mierzy prefillu Q8_0 w rozszerzeniu, więc trzeba zmierzyć czas, pamięć i dryf odczytów. |
| [T66. Backend RPC: zdalny offload przez TCP i RDMA oraz tensor parallelism między serwerami](#t66-backend-rpc-zdalny-offload-przez-tcp-i-rdma-oraz-tensor-parallelism-między-serwerami) | brak | to inferencja poza urządzeniem i na wielu maszynach; unpolar liczy lokalnie, jeden element naraz na jednym urządzeniu |
| [T67. Backend OpenVINO: tłumaczenie całego grafu i cache skompilowanych modeli](#t67-backend-openvino-tłumaczenie-całego-grafu-i-cache-skompilowanych-modeli) | częściowa | OpenVINO obejmuje CPU, GPU i NPU Intela pod Windowsem i Linuksem; backend kopiuje wagi do własnego modelu, co kłóci się z regułą mapowanych wag, więc liczy się pomiar pamięci. |
| [T68. Backend ET dla Esperanto ET-SoC-1: uberkernel po stronie urządzenia](#t68-backend-et-dla-esperanto-et-soc-1-uberkernel-po-stronie-urządzenia) | brak | akcelerator RISC-V ET-SoC-1, którego nie ma w urządzeniach Apple; autorzy piszą, że w wydajności bezwzględnej przegrywa nawet z CPU |
| [T69. Serwer: sloty, continuous batching, ponowne użycie prefiksu i prompt cache w RAM](#t69-serwer-sloty-continuous-batching-ponowne-użycie-prefiksu-i-prompt-cache-w-ram) | brak | to funkcje serwera wielu użytkowników; unpolar woła libllama z jednym elementem naraz, prefiks elementu współdzieli już przez `seq_cp`, a dla `qwen35` (IMROPE) serwer i tak wyłącza `--cache-reuse` |
| [T70. Zapis i odtwarzanie stanu: pliki sesji, llama_state_seq i context checkpoints](#t70-zapis-i-odtwarzanie-stanu-pliki-sesji-llama_state_seq-i-context-checkpoints) | brak | dla `qwen35` każdy checkpoint albo zapisany stan zawiera komórkę stanu rekurencyjnego, ok. 20 MB, czyli więcej niż margines 11,1 MB, a zapisany stan sekwencji na iOS jest wykluczony (PERF-08); fork i wspólny prefiks robi taniej `seq_cp` |
| [T71. Speculative decoding z modelem draft: od PoC przez serwer do probabilistycznego draftowania](#t71-speculative-decoding-z-modelem-draft-od-poc-przez-serwer-do-probabilistycznego-draftowania) | brak | unpolar niczego nie generuje; po prefillu czyta logity kodów opcji na ostatniej pozycji, więc nie ma tokenów do zgadywania |
| [T72. Speculative decoding bez modelu draft: lookup n-gramów, lookahead i self-speculative](#t72-speculative-decoding-bez-modelu-draft-lookup-n-gramów-lookahead-i-self-speculative) | brak | draft z n-gramów przyspiesza tylko generowanie tekstu, który się powtarza, a unpolar niczego nie generuje |
| [T73. Drafting z cech modelu docelowego: MTP, EAGLE3, DFlash i DSpark](#t73-drafting-z-cech-modelu-docelowego-mtp-eagle3-dflash-i-dspark) | brak | te metody przyspieszają generowanie tokenów, a unpolar niczego nie generuje; opcjonalne tensory MTP grafu `qwen35` b12110 pomija przy domyślnym `load_mtp = false` |
| [T74. Sampling: łańcuch samplerów na CPU i sampling na backendzie](#t74-sampling-łańcuch-samplerów-na-cpu-i-sampling-na-backendzie) | brak | unpolar nie próbkuje; czyta kilka logitów kodów opcji na ostatniej pozycji i sam liczy po nich softmax float32, więc samplery llama.cpp nie są na jego ścieżce |
| [T75. Tokenizer i słownik: szybsze ładowanie słownika i tokenizacja](#t75-tokenizer-i-słownik-szybsze-ładowanie-słownika-i-tokenizacja) | częściowa | szybsze ładowanie słownika już jest w b12110, przyspieszenia tokenizacji z HEAD mierzono na 145–180 KB tekstu, a pozycji „vocabulary” 14,7 MB z ledgera iOS żaden commit nie zmniejsza |

## Oś czasu optymalizacji

- **2023-03 – 2023-06: CPU, formaty i pierwsze GPU.** Format Q4_0 z kwantyzacją aktywacji do 8 bitów ([#951](https://github.com/ggml-org/llama.cpp/pull/951)) i Q8_0 jako format wag ([#1179](https://github.com/ggml-org/llama.cpp/pull/1179)), [T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych). Wagi mapowane z pliku w formacie ggjt ([#613](https://github.com/ggml-org/llama.cpp/pull/613), [T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). K-quants ([#1684](https://github.com/ggml-org/llama.cpp/pull/1684), [T2. K-quants: super-bloki po 256 wag z kwantyzowanymi skalami i mieszanki typów](#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów)). Na GPU kolejno cuBLAS dla dużych mnożeń ([#1044](https://github.com/ggml-org/llama.cpp/pull/1044)), `-ngl` ([#1412](https://github.com/ggml-org/llama.cpp/pull/1412)) i cały graf z KV cache w VRAM ([#1827](https://github.com/ggml-org/llama.cpp/pull/1827), [T23. Offload na GPU: od cuBLAS przez -ngl do całego grafu i KV cache w VRAM](#t23-offload-na-gpu-od-cublas-przez--ngl-do-całego-grafu-i-kv-cache-w-vram)), Metal ([#1642](https://github.com/ggml-org/llama.cpp/pull/1642), [T50. Backend Metal: cały graf na GPU Apple i bufory współdzielone bez kopii wag](#t50-backend-metal-cały-graf-na-gpu-apple-i-bufory-współdzielone-bez-kopii-wag)) i podział mnożeń między GPU ([#1703](https://github.com/ggml-org/llama.cpp/pull/1703)).
- **2023-07 – 2023-12: kernele int8 na GPU, alokator i równoległe sekwencje.** MMVQ i MMQ na `__dp4a` ([#2067](https://github.com/ggml-org/llama.cpp/pull/2067), [#2160](https://github.com/ggml-org/llama.cpp/pull/2160), [T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)), alokator grafu ([#2411](https://github.com/ggml-org/llama.cpp/pull/2411), [T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)), GGUF ([#2398](https://github.com/ggml-org/llama.cpp/pull/2398)), port ROCm ([#1087](https://github.com/ggml-org/llama.cpp/pull/1087)), parallel decoding na wspólnym KV cache ([#3228](https://github.com/ggml-org/llama.cpp/pull/3228), [T34. API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq)), pierwszy speculative decoding ([#2926](https://github.com/ggml-org/llama.cpp/pull/2926)) i pula VRAM na pamięci wirtualnej ([#4606](https://github.com/ggml-org/llama.cpp/pull/4606)).
- **2024-01 – 2024-06: nowe backendy, FlashAttention i prefill na CPU.** I-quants z importance matrix ([#4773](https://github.com/ggml-org/llama.cpp/pull/4773), [T3. I-quants i importance matrix: kraty E8, nieliniowy IQ4_NL i statystyki aktywacji](#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji)), kernele i8mm ([#4966](https://github.com/ggml-org/llama.cpp/pull/4966)), backendy Vulkan i SYCL ([T59. Backend Vulkan: shadery SPIR-V, lżejsze bariery, fuzje i mat-vec na iloczynach int8](#t59-backend-vulkan-shadery-spir-v-lżejsze-bariery-fuzje-i-mat-vec-na-iloczynach-int8), [T61. Backend SYCL dla GPU Intel: migracja z CUDA, reorder wag, ESIMD, oneMKL i nagrywanie grafów](#t61-backend-sycl-dla-gpu-intel-migracja-z-cuda-reorder-wag-esimd-onemkl-i-nagrywanie-grafów)), pipeline parallelism i podział batcha na ubatche ([#6017](https://github.com/ggml-org/llama.cpp/pull/6017)), bufor wyjściowy tylko dla żądanych logitów ([#6122](https://github.com/ggml-org/llama.cpp/pull/6122)), op FlashAttention ([#5021](https://github.com/ggml-org/llama.cpp/pull/5021), [T33. FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)), llamafile sgemm ([#6414](https://github.com/ggml-org/llama.cpp/pull/6414)), CUDA graphs ([#6766](https://github.com/ggml-org/llama.cpp/pull/6766)), BLAS jako osobny backend ([#6210](https://github.com/ggml-org/llama.cpp/pull/6210)), MMQ na int8 tensor cores ([#7676](https://github.com/ggml-org/llama.cpp/pull/7676)) i OpenMP zamiast tworzenia wątków na każdy graf ([#7606](https://github.com/ggml-org/llama.cpp/pull/7606)).
- **2024-07 – 2024-12: przepakowanie wag i pula wątków.** Kernele Arm dla przeplecionych bloków ([#5780](https://github.com/ggml-org/llama.cpp/pull/5780)) i repack przy ładowaniu ([#9921](https://github.com/ggml-org/llama.cpp/pull/9921), [T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)), API `ggml_threadpool` ([#8672](https://github.com/ggml-org/llama.cpp/pull/8672), [T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)), AMX ([#8998](https://github.com/ggml-org/llama.cpp/pull/8998)), wybór wariantu CPU w czasie działania ([#10606](https://github.com/ggml-org/llama.cpp/pull/10606), [T19. Warianty backendu CPU i wykrywanie cech procesora w czasie działania](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania)), speculative decoding w serwerze ([#10455](https://github.com/ggml-org/llama.cpp/pull/10455)) i cooperative matrix w Vulkanie ([#10597](https://github.com/ggml-org/llama.cpp/pull/10597)).
- **2025-01 – 2025-06: FlashAttention na tensor cores, KleidiAI i nowe pamięci.** FA na PTX `mma` ([#11583](https://github.com/ggml-org/llama.cpp/pull/11583), [T26. Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv)), KleidiAI ([#11390](https://github.com/ggml-org/llama.cpp/pull/11390)), nadpisywanie buforów tensorów `-ot` ([#11397](https://github.com/ggml-org/llama.cpp/pull/11397)), MLA ([#12801](https://github.com/ggml-org/llama.cpp/pull/12801)), cache okna przesuwnego ([#13194](https://github.com/ggml-org/llama.cpp/pull/13194), [T38. Cache okna przesuwnego: SWA i iSWA](#t38-cache-okna-przesuwnego-swa-i-iswa)) i pamięć hybrydowa ([#13979](https://github.com/ggml-org/llama.cpp/pull/13979), [T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)).
- **2025-07 – 2025-12: narzut hosta, fuzje i modele hybrydowe.** Ponowne użycie grafu ([#14482](https://github.com/ggml-org/llama.cpp/pull/14482)), fuzje w CUDA ([#14800](https://github.com/ggml-org/llama.cpp/pull/14800), [#16130](https://github.com/ggml-org/llama.cpp/pull/16130), [T28. Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu)), FA domyślnie `AUTO` ([#15434](https://github.com/ggml-org/llama.cpp/pull/15434)), współbieżne streamy ([#16991](https://github.com/ggml-org/llama.cpp/pull/16991)), sampling na backendzie ([#17004](https://github.com/ggml-org/llama.cpp/pull/17004)), Qwen3-Next ([#16095](https://github.com/ggml-org/llama.cpp/pull/16095)), backend Hexagon ([#16547](https://github.com/ggml-org/llama.cpp/pull/16547)), automatyczne dopasowanie parametrów ([#16653](https://github.com/ggml-org/llama.cpp/pull/16653)) i repack Q8_0 ([#18096](https://github.com/ggml-org/llama.cpp/pull/18096)).
- **2026-01 – 2026-06: Gated DeltaNet, tensor parallelism i drafting z cech modelu.** Kafelkowany FA na CPU ([#19012](https://github.com/ggml-org/llama.cpp/pull/19012)), Qwen3.5 ([#19468](https://github.com/ggml-org/llama.cpp/pull/19468)) i op `GATED_DELTA_NET` ([#19504](https://github.com/ggml-org/llama.cpp/pull/19504), [T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)), tensor parallelism ([#19378](https://github.com/ggml-org/llama.cpp/pull/19378), [T30. Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)), NVFP4 ([#19769](https://github.com/ggml-org/llama.cpp/pull/19769)), rotacja aktywacji dla kwantyzowanego KV ([#21038](https://github.com/ggml-org/llama.cpp/pull/21038)), EAGLE3 ([#18039](https://github.com/ggml-org/llama.cpp/pull/18039)), DFlash ([#22105](https://github.com/ggml-org/llama.cpp/pull/22105)), PDL ([#22522](https://github.com/ggml-org/llama.cpp/pull/22522)) i MTP ([#22673](https://github.com/ggml-org/llama.cpp/pull/22673), [T73. Drafting z cech modelu docelowego: MTP, EAGLE3, DFlash i DSpark](#t73-drafting-z-cech-modelu-docelowego-mtp-eagle3-dflash-i-dspark)).
- **2026-07 – 2026-12: konsolidacja i pamięć hosta.** Kafelkowany mul_mat dla k-quants ([#27851](https://github.com/ggml-org/llama.cpp/pull/27851)), leniwe odczyty tensorów ([#27794](https://github.com/ggml-org/llama.cpp/pull/27794)), Metal 4 tensor API ([#27461](https://github.com/ggml-org/llama.cpp/pull/27461)), fused GDN wymuszony ([#27877](https://github.com/ggml-org/llama.cpp/pull/27877)), `kv_rows` dla zunifikowanego KV ([#29510](https://github.com/ggml-org/llama.cpp/pull/29510)), `vm_allocate` na wszystkich platformach Apple ([#31437](https://github.com/ggml-org/llama.cpp/pull/31437)) i tensor parallelism między węzłami ([#28967](https://github.com/ggml-org/llama.cpp/pull/28967)). Po b12110 (2026-11-04), na którym działa unpolar: usunięcie ścieżek non-fused GDN ([#32078](https://github.com/ggml-org/llama.cpp/pull/32078)), odczyt stanu rekurencyjnego w miejscu ([#30139](https://github.com/ggml-org/llama.cpp/pull/30139)), pauza puli wątków ([#32378](https://github.com/ggml-org/llama.cpp/pull/32378)), Hexagon 2.0 ([#32582](https://github.com/ggml-org/llama.cpp/pull/32582)), a w grudniu ponowne użycie rodziców-widoków w alokatorze grafu ([#34030](https://github.com/ggml-org/llama.cpp/pull/34030), [T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)) i zwalnianie blobów stanu do systemu na Apple ([#34106](https://github.com/ggml-org/llama.cpp/pull/34106), [T11. Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)).

## Techniki

### T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych

![T1: Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](ggml-org--llama.cpp/t1.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`e95b6554b493`](https://github.com/ggml-org/llama.cpp/commit/e95b6554b493e71a0275764342e09bd5784a7026) aktywacje kwantyzowane do 8 bitów przed iloczynem z wagami Q4_0, [`884e7d7a2bfd`](https://github.com/ggml-org/llama.cpp/commit/884e7d7a2bfd7325b107442d6758983f5886ed3d) to samo dla Q4_1, [`7a32fcb3b29f`](https://github.com/ggml-org/llama.cpp/commit/7a32fcb3b29f4db8aed8a85dc58eb958fb118153) Q8_0 jako format wag i `vec_dot_type`, [`04aaae1d7948`](https://github.com/ggml-org/llama.cpp/commit/04aaae1d79482cad2564412f3b32e70298ac7789) AVX2 dla Q8_0 × Q8_0, [`799fdc1b5d88`](https://github.com/ggml-org/llama.cpp/commit/799fdc1b5d888b8a8682baf112e1c2a2df0df1c4) wektorowa kwantyzacja wiersza do Q8_0, [`2d5db4837105`](https://github.com/ggml-org/llama.cpp/commit/2d5db48371052087a83974abda3767d1aedec598) skala bloku w F16, [`12ab5979869a`](https://github.com/ggml-org/llama.cpp/commit/12ab5979869aecdf3593de260a99ca91263bf5a1) aktywacje dla wag F16 w F32 |
| PR | [#951](https://github.com/ggml-org/llama.cpp/pull/951), [#1047](https://github.com/ggml-org/llama.cpp/pull/1047), [#1179](https://github.com/ggml-org/llama.cpp/pull/1179), [#1211](https://github.com/ggml-org/llama.cpp/pull/1211), [#1508](https://github.com/ggml-org/llama.cpp/pull/1508), [#31854](https://github.com/ggml-org/llama.cpp/pull/31854) |
| unpolar | **wysoka**: Q8_0 to jedyny format wag unpolar; na iOS iloczyny Q8_0 × Q8_0 liczą LM head i ubatche poniżej 32 tokenów, a po wyłączeniu BLAS-u (karta O07) cały prefill, z aktywacjami zaokrąglanymi do 8 bitów zamiast dzisiejszego F32 |

**Problem.** Wczesne kernele mnożyły wagi Q4 przez aktywacje F32, czyli w każdym iloczynie skalarnym dekwantyzowały blok wag do float. Wewnętrzna pętla była zmiennoprzecinkowa, a wagi rozpakowywane wielokrotnie.

**Mechanizm.**

1. [#951](https://github.com/ggml-org/llama.cpp/pull/951): przed iloczynem z wagami Q4_0 każdy wiersz aktywacji (`src1`) jest raz kwantyzowany do 8-bitowego formatu blokowego, a wewnętrzna pętla liczy na int8. Cel z opisu: „quantize the intermediate results to 8-bits, instead of 4-bits to gain accuracy **without any performance degradation**”. [#1047](https://github.com/ggml-org/llama.cpp/pull/1047) zrobił to samo dla Q4_1.
2. [#1179](https://github.com/ggml-org/llama.cpp/pull/1179): Q8_0 staje się formatem wag (dawny format aktywacji z sumami dostał nazwę Q8_1), a cechy każdego typu dostają pole `vec_dot_type`, czyli format, do którego kwantyzuje się aktywacje dla tego typu wag.
3. [#1211](https://github.com/ggml-org/llama.cpp/pull/1211) dodał wersję AVX2 iloczynu Q8_0 × Q8_0, a [`799fdc1b5d88`](https://github.com/ggml-org/llama.cpp/commit/799fdc1b5d888b8a8682baf112e1c2a2df0df1c4) zwektoryzował `quantize_row_q8_0` na NEON i AVX (maksimum przez `vmaxq_f32`, zaokrąglenie `vcvtnq_s32_f32`). Kolejne porty na x86, NEON, WASM, POWER, RISC-V, LoongArch i s390x to po jednym kernelu na parę (typ, ISA) z ogólnym fallbackiem w C (`arch-fallback.h`); są w tabeli commitów na końcu raportu.
4. [#1508](https://github.com/ggml-org/llama.cpp/pull/1508): skala bloku zapisana w F16 zamiast F32 (`LLAMA_FILE_VERSION` 3).
5. [#31854](https://github.com/ggml-org/llama.cpp/pull/31854) (po b12110): dla wag F16 aktywacje zostają w F32 zamiast zaokrąglenia do F16.

W b12110 i HEAD (`ggml-common.h`) `block_q8_0` to `ggml_half d` i `int8_t qs[32]`: 34 bajty na 32 wagi, 8,5 bita na wagę, format symetryczny (w = d·q). `quantize_row_q8_0_ref` liczy `d = amax/127` i zaokrągla `x/d`; `quantize_q8_0` ignoruje importance matrix (`(void)quant_weights; // not used`). Na CPU `type_traits_cpu[GGML_TYPE_Q8_0]` to `from_float = quantize_row_q8_0`, `vec_dot = ggml_vec_dot_q8_0_q8_0`, `vec_dot_type = GGML_TYPE_Q8_0` i `nrows = 2` tylko z i8mm ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). `ggml_compute_forward_mul_mat` konwertuje każdy wiersz aktywacji raz do bufora roboczego, a potem każdy wiersz wag liczy z nim iloczyn int8 × int8 → int32, mnożony przez `d_x·d_y`. Q4_0, Q5_0, MXFP4 i NVFP4 też dostają aktywacje Q8_0, a Q4_1 i Q5_1 aktywacje Q8_1 z gotową sumą bloku. Metal trzyma aktywacje w F32 i dekwantyzuje wagi w kernelu.

**Efekt.**

- PR #951 (M1 Pro, LLaMA-7B Q4_0, 8 wątków, perplexity na wikitext): „(with BLAS) [655]6.2838 (i.e. reference)”, „(without BLAS) [655]6.2897 (impl 1)”, „[655]6.2895 (impl 2)”; prompt eval „14.88 ms per token” z BLAS-em wobec „36.02 ms per token” bez.
- [`884e7d7a2bfd`](https://github.com/ggml-org/llama.cpp/commit/884e7d7a2bfd7325b107442d6758983f5886ed3d): „56 ms/token with Q4_1 !”.
- PR #1179: perplexity 7B Q8_0 „5.9563”.
- PR #1508 (7B): Q8_0 perplexity 5.9070 wobec 5.9069, plik 6.7G wobec 7.1G, 8.5 wobec 9.0 bita na wagę, „ms/tok @ 8th” 67 wobec 72.
- PR #31854 (M5 Ultra, GFLOPS mnożenia F16 × F32): „m=4096, n=512, k=14336: 65.6 -> 770.2”.

**Koszty i ograniczenia.** Każdy ubatch płaci za przejście kwantyzujące aktywacje, a aktywacje tracą precyzję do 8 bitów (perplexity 6.2838 → 6.2895 w #951). Wagi Q8_0 zajmują dwa razy więcej bajtów niż Q4_0, więc decode jest ograniczony przepustowością pamięci.

**Jak przenieść do innych silników.** Aktywacje warto kwantyzować raz na wiersz do bloków tej samej długości co wagi. Wtedy wewnętrzna pętla to int8 × int8 → int32 z jednym mnożeniem skal na blok. Tabela „typ wag → format aktywacji” pozwala dobrać format do typu: dla formatów symetrycznych Q8_0, dla formatów z minimum Q8_1 z gotową sumą bloku.

**Przydatność dla unpolar.** Wysoka. Q8_0 to jedyny dopuszczony format wag (MODEL-04). Interpretacja: na iPhonie w b12110 działają trzy ścieżki. BLAS bierze mnożenia od 32 wierszy z aktywacjami F32 ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Ścieżka z tej techniki, z aktywacjami Q8_0, liczy LM head (jeden wiersz, 40 000 × 1024 wag), końcówki ubatchy poniżej 32 tokenów i małe projekcje warstw GDN (beta i alfa mają po 16 wyjść, poniżej progu BLAS-u). Logity opcji na iPhonie powstają więc z iloczynów int8, a na Macu z aktywacji F32. To zachowanie stockowego buildu i część bazy 0,01. Karta O07 przeniosłaby na tę ścieżkę cały prefill. Kroki:

1. Dla wariantu z `GGML_BLAS=OFF` zmierzyć odczyty wobec stockowego b12110 na tym samym iPhonie (trzy świeże procesy, maksymalna różnica prawdopodobieństw ≤ 0,01), bo budżet zużywa już różnica platform (9,675e-03).
2. Jeśli dryf przekroczy budżet, karta O07 wymaga zostawienia aktywacji F32 dla części mnożeń, czyli części pracy w Accelerate.

### T2. K-quants: super-bloki po 256 wag z kwantyzowanymi skalami i mieszanki typów

![T2: K-quants: super-bloki po 256 wag z kwantyzowanymi skalami i mieszanki typów](ggml-org--llama.cpp/t2.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`99009e72f807`](https://github.com/ggml-org/llama.cpp/commit/99009e72f8072fa552eb02efee436be596c71cdd) typy Q2_K–Q6_K, aktywacje Q8_K i mieszanki typów, [`6769e944c727`](https://github.com/ggml-org/llama.cpp/commit/6769e944c727c63612dcafbef52009d21ae00fff) opcjonalne super-bloki po 64 wagi, [`66d575c45c5a`](https://github.com/ggml-org/llama.cpp/commit/66d575c45c5a370d668f9c3283cdf348e2329fa2) mieszanka Q3_K_XS, [`30ec35ae2e27`](https://github.com/ggml-org/llama.cpp/commit/30ec35ae2e27f1eca486af02b9d3d53fa7a26950) `llama-quantize --target-bpw/--target-size` (po b12110) |
| PR | [#1684](https://github.com/ggml-org/llama.cpp/pull/1684), [#2001](https://github.com/ggml-org/llama.cpp/pull/2001), [#5060](https://github.com/ggml-org/llama.cpp/pull/5060), [#15550](https://github.com/ggml-org/llama.cpp/pull/15550) |
| unpolar | **brak**: unpolar używa wyłącznie Q8_0, a kwantyzacja poniżej Q8_0 jest zakazana (MODEL-04); w pliku Q8_0 reguły mieszanek nic nie zmieniają |

**Problem.** Q4_0–Q8_0 ([T1](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)) mają skalę FP16 na 32 wagi (0,5 bitu skali na wagę, dużo przy 2–3 bitach), a jeden typ na model nie daje więcej bitów tensorom wrażliwym.

**Mechanizm.**

1. [#1684](https://github.com/ggml-org/llama.cpp/pull/1684): bloki „type-0” (`w = d * q`) i „type-1” (`w = d * q + m`) w super-bloku `QK_K = 256`: 16 bloków po 16 wag albo 8 po 32 (Q4_K, Q5_K), ze skalami i minimami bloków kwantyzowanymi do 4, 6 albo 8 bitów względem `d`/`dmin` FP16. `ggml-common.h` (b12110): 2,625, 3,4375, 4,5, 5,5 i 6,5625 bpw dla Q2_K…Q6_K. Aktywacje CPU idą do `block_q8_K` (`float d; int8_t qs[256]; int16_t bsums[16]`), więc `vec_dot_type = GGML_TYPE_Q8_K`, a sumy `bsums` dają wkład minimów bez rozpakowywania wag.
2. Mieszanki (b12110, `llama_tensor_get_type_impl`): Q4_K_M i Q5_K_M dają Q6_K tensorom `attn_v` i `ffn_down` w warstwach `use_more_bits` (pierwsza i ostatnia ósma część oraz co trzecia pomiędzy), a `output.weight` (przy wspólnych embeddingach też `token_embd`) dostaje Q6_K, chyba że plik jest Q8_0. [#5060](https://github.com/ggml-org/llama.cpp/pull/5060) dodał Q3_K_XS.
3. [#2001](https://github.com/ggml-org/llama.cpp/pull/2001): opcjonalne super-bloki po 64 wagi; w b12110 `QK_K` jest na stałe 256, a tensory o wierszach niepodzielnych przez 256 spadają na typy blokowe 32.
4. [#15550](https://github.com/ggml-org/llama.cpp/pull/15550), po b12110: `target_bpw_type()` dobiera typy tensorów pod docelowy rozmiar według błędu ważonego imatrix ([T3](#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji)).

**Efekt.**

- PR #1684 (LLaMA 7B, wikitext): perplexity F16 5.9066, Q2_K 6.7764 (2.67G), Q3_K_M 6.1503 (3.06G), Q4_K_S 6.0215 (3.56G), Q6_K 5.9110 (5.15G); Q6_K „within `0.1%` or better” od `fp16`; „ms/tok@8th, M2 Max”: F16 111, Q4_K_S 36, Q6_K 51.
- Commit #1684 o Q6_K: „Performance is ~40% lower compared to Q4_K on the CPU.”
- PR #15550: „matched or exceeded the quality of standard quantization in **93%** of cases”, a kwantyzacja „can take 5x-10x longer”.

**Koszty i ograniczenia.** Rozpakowanie skal kosztuje: Q3_K na ARM_NEON „is 22% slower than Q4_K, despite the smaller model size”. Reguły mieszanek to ręczne heurystyki z wyjątkami (Falcon, 70B, 8 ekspertów).

**Jak przenieść do innych silników.** Dwupoziomowe skale obniżają narzut metadanych, a sumy grup aktywacji int8 liczą bloki z minimum na liczbach całkowitych. Bity lepiej rozdzielać per tensor według zmierzonego błędu.

**Przydatność dla unpolar.** Brak. unpolar ma tylko Q8_0, a niższa kwantyzacja jest zakazana (MODEL-04).

### T3. I-quants i importance matrix: kraty E8, nieliniowy IQ4_NL i statystyki aktywacji

![T3: I-quants i importance matrix: kraty E8, nieliniowy IQ4_NL i statystyki aktywacji](ggml-org--llama.cpp/t3.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`dd5ae06405c5`](https://github.com/ggml-org/llama.cpp/commit/dd5ae06405c5565b99889bdb3f168f4351252cfb) IQ2_XXS z kodami z kraty E8, [`326b418b59b6`](https://github.com/ggml-org/llama.cpp/commit/326b418b59b6d48d854c4461a2303e8ac0a311e6) narzędzie `imatrix`, [`147b17ac94a2`](https://github.com/ggml-org/llama.cpp/commit/147b17ac94a24d524e367cda26a9ff6245689f34) kwantyzator IQ2_XXS/IQ2_XS i Q2_K z imatrix, [`467a882fd2e5`](https://github.com/ggml-org/llama.cpp/commit/467a882fd2e5b6172897b49aa45aa29bd3f27685) imatrix dla wszystkich k-quants, [`a14679cc30c7`](https://github.com/ggml-org/llama.cpp/commit/a14679cc30c785e75d38028bae6ec39c6209ddef) IQ4_NL z blokami po 32 |
| PR | [#4773](https://github.com/ggml-org/llama.cpp/pull/4773), [#4861](https://github.com/ggml-org/llama.cpp/pull/4861), [#4897](https://github.com/ggml-org/llama.cpp/pull/4897), [#4930](https://github.com/ggml-org/llama.cpp/pull/4930), [#5590](https://github.com/ggml-org/llama.cpp/pull/5590) |
| unpolar | **brak**: unpolar używa wyłącznie Q8_0, a w b12110 `quantize_q8_0` ignoruje importance matrix, więc ani i-quants, ani imatrix nie zmieniają jego pliku |

**Problem.** Poniżej 3 bitów k-quants ([T2](#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów)) tracą za dużo jakości: poziomy są równe, a kwantyzator nie widzi aktywacji.

**Mechanizm.**

1. [#4773](https://github.com/ggml-org/llama.cpp/pull/4773): IQ2_XXS (`block_iq2_xxs`, `uint16_t qs[QK_K/8]`), 2,0625 bpw. Grupa 8 wag dostaje 8-bitowy indeks do siatki 256 punktów z kraty E8 (wartości 1/2, 3/2, 5/2) i 7 bitów znaku; 4-bitowa skala bloku zajmuje pozostałe bity. Z QuIP# pochodzi parzystość znaków (odwrócenie znaku wagi z minimalnym `w * x^2`), bez transformacji Hadamarda.
2. [#4861](https://github.com/ggml-org/llama.cpp/pull/4861): narzędzie `imatrix`: wagi błędu `<a_j a_j>` (średni kwadrat aktywacji kolumny wejścia) wynikają z `F = [Sum_j (q_j - w_j) a_j]^2` po uśrednieniu po danych i pominięciu wyrazów pozadiagonalnych.
3. [#4897](https://github.com/ggml-org/llama.cpp/pull/4897) dodał kwantyzatory IQ2_XXS i IQ2_XS i zablokował je bez imatrix; [#4930](https://github.com/ggml-org/llama.cpp/pull/4930) objął imatrix wszystkie k-quants.
4. [#5590](https://github.com/ggml-org/llama.cpp/pull/5590): IQ4_NL: bloki 32 wag ze skalą FP16 jak Q4_0, ale 16 nieliniowych poziomów `kvalues_iq4nl` (od −127 do 113), jako typ zastępczy, gdy bloki 256 nie pasują. NEON zamienia kody na poziomy przez `vqtbl1q_s8`.

**Efekt.**

- PR #4773 (7B LLaMA, TG-128): IQ2_XXS „155 t/s on an RTX-4080 using CUDA, 54 t/s on a 30-core M2 Max using Metal, and 24.3 t/s on a Ryzen 5975WX CPU”, Q4_0 „130 t/s (CUDA), 63.5 t/s (Metal), and 15.4 t/s (Ryzen)”.
- PR #4930 (Mistral-7B, PPL fp16 5.6924): z imatrix Q2_K 6.7580 → 6.4268, Q4_K_M 5.7539 → 5.7353.
- PR #5590 (LLaMA-v2-7B, bez imatrix): fp16 5.7891, Q4_K_S 5.8855, Q4_0 5.9633, IQ4_NL 5.8842; szybkość „almost the same as `Q4_0` except on Metal, where it is 8% (prompt processing) or 20% (token generation) slower”.

**Koszty i ograniczenia.** Zebranie imatrix to „~10 minutes to gather data for 50k tokens ... for a 7B model” (Ryzen-5975WX), a jakość typów 1–3-bitowych zależy od kalibracji. Na Metalu decode IQ2_XXS i IQ4_NL przegrywa z Q4_0; Interpretacja: kernel czyta siatkę albo tabelę poziomów zamiast samych przesunięć bitowych.

**Jak przenieść do innych silników.** Statystyka `<a_j a_j>` z kalibracji poprawia każdy kwantyzator z błędem ważonym, a nieliniowa tabela 16 poziomów daje jakość bliską Q4_K_S przy układzie Q4_0. Kody z kraty opłacają się dopiero poniżej 3 bitów.

**Przydatność dla unpolar.** Brak. unpolar ma tylko Q8_0 (MODEL-04), a `quantize_q8_0` w b12110 ignoruje imatrix.

### T4. Nowe formaty: ternarne TQ1_0 i TQ2_0, MXFP4, NVFP4, FP8 E4M3 i polityka precyzji W4A4

![T4: Nowe formaty: ternarne TQ1_0 i TQ2_0, MXFP4, NVFP4, FP8 E4M3 i polityka precyzji W4A4](ggml-org--llama.cpp/t4.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`9bc6db28d011`](https://github.com/ggml-org/llama.cpp/commit/9bc6db28d011d47a5f318dc4aebbe7927fac4629) ternarne TQ1_0 i TQ2_0, [`fd1234cb4689`](https://github.com/ggml-org/llama.cpp/commit/fd1234cb468935ea087d6929b2487926c3afff4b) typ MXFP4 razem z gpt-oss, [`5eae9cb1d9ec`](https://github.com/ggml-org/llama.cpp/commit/5eae9cb1d9ecf0bbe031352da61b8b22a3e10bbb) NVFP4 z kernelem NEON, [`e9f824d8c0f0`](https://github.com/ggml-org/llama.cpp/commit/e9f824d8c0f011662a742c9d15d4aa18a41e32c0) `llama_prec_policy` i W4A8 dla wskazanych warstw, [`68d20b884c38`](https://github.com/ggml-org/llama.cpp/commit/68d20b884c3878217de79eade0a249efde96ab38) FP8 E4M3, [`a386950136a8`](https://github.com/ggml-org/llama.cpp/commit/a386950136a817a6e0368446922a48431920103c) tensory skal jako wejście MUL_MAT (po b12110) |
| PR | [#8151](https://github.com/ggml-org/llama.cpp/pull/8151), [#15091](https://github.com/ggml-org/llama.cpp/pull/15091), [#19769](https://github.com/ggml-org/llama.cpp/pull/19769), [#24364](https://github.com/ggml-org/llama.cpp/pull/24364), [#27512](https://github.com/ggml-org/llama.cpp/pull/27512), [#28898](https://github.com/ggml-org/llama.cpp/pull/28898) |
| unpolar | **brak**: unpolar ma tylko Q8_0; te formaty służą modelom ternarnym i checkpointom FP4/FP8 producentów, a polityka W4A4/W4A8 dotyczy wag 4-bitowych na CUDA |

**Problem.** Wagi ternarne i checkpointy producentów nie pasują do bloku z jedną skalą FP16, a rekwantyzacja obniża jakość.

**Mechanizm.**

1. [#8151](https://github.com/ggml-org/llama.cpp/pull/8151): TQ1_0 pakuje 5 tritów w bajt („3^5 == 243 < 256 == 2^8”, 1,6875 bpw), TQ2_0 ma 2 bity na tryt (2,0625 bpw). Kernel mnoży tryty 0..2 z Q8_K i odejmuje `bsums` („offsetting the sum instead of the weights”).
2. MXFP4 ([#15091](https://github.com/ggml-org/llama.cpp/pull/15091)): wykładnik E8M0 na 32 wartości E2M1 (4,25 bpw); NVFP4 ([#19769](https://github.com/ggml-org/llama.cpp/pull/19769)): skala UE4M3 na 16 wartości E2M1, bloki po 64 (4,5 bpw) i skala tensora w osobnym tensorze.
3. F8_E4M3 ([#27512](https://github.com/ggml-org/llama.cpp/pull/27512)): typ elementowy z saturacją, bez NaN; CPU mnoży go z F32 przez LUT.
4. [#24364](https://github.com/ggml-org/llama.cpp/pull/24364), w b12110: `llama_prec_policy::load` czyta z GGUF listę wag `prec_a4` i przez `ggml_prec_set_src` ustawia im `GGML_PREC_Q8`; na Blackwellu (CUDA) idą one W4A8, reszta NVFP4 natywnie W4A4; Vulkan i CPU tego nie rozróżniają.
5. [#28898](https://github.com/ggml-org/llama.cpp/pull/28898), po b12110: skale są wejściem MUL_MAT.

**Efekt.**

- PR #8151 (`vec_dot_q`, GB/s): Core m3-8100Y (AVX2) Q8_0 67.03, Q4_K 64.17, TQ2_0 141.83.
- Commit #19769 (Apple M5): „NVFP4 requantization now produces PPL = 15.25 (vs F16 = 14.33), comparable to Q4_1 (PPL = 15.81) at slightly lower BPW (4.70 vs 5.15)”; kernel NEON z LUT „tg128: 8.1 -> 31.0 t/s (3.8x speedup, 77% of Q4_1 speed)”.
- PR #24364 (nvidia/Qwen3.6-35B-A3B-NVFP4): W4A8 na wskazanych warstwach: PPL „6.0264 +/- 0.03777” wobec „6.1234 +/- 0.03851”, pp512 4492.20 wobec 5486.02 t/s, tg128 148.25 wobec 155.60 t/s.

**Koszty i ograniczenia.** Na CPU FP4 i FP8 mnożą z Q8_0 albo F32; zyskiem jest rozmiar pliku. Interpretacja: A8 odzyskuje 0,097 PPL za ok. 18% pp512 i 5% tg128.

**Jak przenieść do innych silników.** Wagi producenta warto wczytywać bez rekwantyzacji, ze skalami jako wejściem mnożenia i precyzją aktywacji per tensor.

**Przydatność dla unpolar.** Brak. unpolar ma tylko Q8_0 (MODEL-04).

### T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów

![T5: Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](ggml-org--llama.cpp/t5.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`78ca9838ee36`](https://github.com/ggml-org/llama.cpp/commit/78ca9838ee36660a776e97e3391b6fb5dcaacf7f) format ggjt i `mmap()`, [`6381d4e110bd`](https://github.com/ggml-org/llama.cpp/commit/6381d4e110bd0ec02843a60bbeb8b6fc37a9ace9) format GGUF, [`4d4f4cacd1c1`](https://github.com/ggml-org/llama.cpp/commit/4d4f4cacd1c18975e5a97f20369fc30a225dc51f) direct I/O na Linuksie, [`c5c64f72ac45`](https://github.com/ggml-org/llama.cpp/commit/c5c64f72ac452b4be8335631ac9269f10355b597) direct I/O domyślnie wyłączone, [`153d324bcf86`](https://github.com/ggml-org/llama.cpp/commit/153d324bcf86d220b235ca010eeb11213f32b5d1) `load_mode = AUTO`, [`fac889fb38fd`](https://github.com/ggml-org/llama.cpp/commit/fac889fb38fd0e267636bd95bf096555e45b2270) leniwe odczyty tensorów (`TENSOR_READ_LAZY`), [`5ec4eab69edb`](https://github.com/ggml-org/llama.cpp/commit/5ec4eab69edbfaa4b01bcf1ee1123bb885b8d892) ładowanie bez mmap od największego tensora |
| PR | [#613](https://github.com/ggml-org/llama.cpp/pull/613), [#2398](https://github.com/ggml-org/llama.cpp/pull/2398), [#18012](https://github.com/ggml-org/llama.cpp/pull/18012), [#19109](https://github.com/ggml-org/llama.cpp/pull/19109), [#26081](https://github.com/ggml-org/llama.cpp/pull/26081), [#27794](https://github.com/ggml-org/llama.cpp/pull/27794), [#27483](https://github.com/ggml-org/llama.cpp/pull/27483) |
| unpolar | **wysoka**: mmap jest podstawą budżetu iOS (575 MB wag `pico-t`, a w ledgerze tylko 1,0 MB „mapped weights”); unpolar już go używa (`load_mode = MMAP`), a direct I/O i leniwe odczyty nie dotyczą iOS ani `qwen35` |

**Problem.** Pierwsze wersje czytały plik modelu przez `read()` do bufora i kopiowały wagi. Ładowanie kosztowało czas, a proces trzymał wagi w pamięci anonimowej, której system nie może zwolnić bez swapu.

**Mechanizm.**

1. [#613](https://github.com/ggml-org/llama.cpp/pull/613): nowy format `ggjt` z danymi tensorów wyrównanymi do 32 bajtów, więc `llama.cpp` mapuje plik przez `mmap()` zamiast czytać go i kopiować. Konwerter scala wieloczęściowe checkpointy w jeden plik.
2. [#2398](https://github.com/ggml-org/llama.cpp/pull/2398): format GGUF z elastycznymi metadanymi i wyrównanymi danymi tensorów, który zastąpił ggjt.
3. W b12110 `llama_mmap::impl` (`src/llama-mmap.cpp`) mapuje cały GGUF z `PROT_READ` i `MAP_SHARED`. Wagi w buforze CPU wskazują w głąb mapowania, więc strony są powiązane z plikiem i wczytywane przy pierwszym dotknięciu. Na Apple prefetch to `posix_madvise(..., POSIX_MADV_WILLNEED)` na zakresach nie-leniwych; `MAP_POPULATE` działa tylko na Linuksie.
4. Direct I/O ([#18012](https://github.com/ggml-org/llama.cpp/pull/18012)): na Linuksie `O_DIRECT`, asynchroniczne odczyty do buforów z pominięciem page cache. [#19109](https://github.com/ggml-org/llama.cpp/pull/19109) wyłączył je domyślnie; dziś to `LLAMA_LOAD_MODE_DIRECT_IO`. Po b12110 [#34038](https://github.com/ggml-org/llama.cpp/pull/34038) dodał odczyty z `F_NOCACHE` na iOS, ale tylko w czytniku ekspertów MoE cache (`llama-moe-cache.cpp`), nie w loaderze.
5. [#26081](https://github.com/ggml-org/llama.cpp/pull/26081): domyślne `load_mode = AUTO` wybiera mmap, chyba że urządzenie zgłasza `caps.mmap_support = false` (CUDA/ROCm, iGPU Vulkan, OpenCL), żeby nie trzymać modelu dwa razy.
6. [#27794](https://github.com/ggml-org/llama.cpp/pull/27794): tensory oznaczone przez architekturę (embeddingi per warstwa) dostają `POSIX_MADV_RANDOM` i są czytane wierszami na żądanie przez mapowanie. [#27483](https://github.com/ggml-org/llama.cpp/pull/27483): bez mmap tensory ładują się od największego, a bufor pośredni żyje tylko dla jednego tensora.

**Efekt.**

- PR #613: „Your inference commands should load 100x faster”, „You may be able to safely load models 2x larger” (bez sprzętu, modelu i tabeli).
- PR #18012 (DGX Spark, GPT-OSS-120B-MXFP4): „using mmap takes ~110s, in the following loads ~67s. With these changes it takes consistently ~10.5s.”
- PR #27794 (gemma-4-E4B Q4_K_M, leniwy tensor PLE 1,94 GB): pamięć rezydentna „4.6 G” → „2.8 G”, szczytowy RSS 7.37 → 6.16 GB, tg o 10,7% wolniej.

**Koszty i ograniczenia.** Pierwszy decode płaci za błędy stron przy każdej stronie wag, której dotyka (przy zimnym page cache to odczyty z dysku). Zmapowane strony są czyste, więc system może je zwolnić pod presją pamięci i wczytać ponownie przy następnym użyciu. Direct I/O jest szybkie raz, ale traci ponowne użycie page cache, dzięki któremu kolejne ładowania przez mmap są tanie. Leniwe wiersze kosztują opóźnienie przy każdym decode.

**Jak przenieść do innych silników.** Format pliku z danymi wyrównanymi do granic stron (albo przynajmniej do wymagań SIMD) pozwala mapować wagi bez kopii, a wtedy limit pamięci procesu nie obejmuje wag. Prefetch (`MADV_WILLNEED`) warto stosować świadomie: przyspiesza pierwszy decode, ale czyta cały plik.

**Przydatność dla unpolar.** Wysoka. To mechanizm, dzięki któremu model 575 MB działa w budżecie 130 MB. Interpretacja: pozycja „mapped weights 1,0 MB” w ledgerze odpowiada temu, że `phys_footprint` nie liczy czystych stron mapowanych z pliku. unpolar już ustawia `load_mode = MMAP`, a direct I/O loadera (tylko Linux; `F_NOCACHE` z #34038 czyta na iOS wyłącznie eksperty MoE, których `qwen35` nie ma) i leniwe odczyty (w b12110 oznaczone tylko w gemma4, qwen4exp i deepseek41) nie dotyczą jego ścieżki. Dla karty O13 (pierwszy element świeżego procesu) przydatny jest jeden pomiar: czas pierwszego elementu z prefetchem `WILLNEED` i bez niego, bo prefetch czyta cały plik 575 MB przy starcie, a pierwszy decode i tak dotyka wszystkich wag.

### T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów

![T6: Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](ggml-org--llama.cpp/t6.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`a11368957142`](https://github.com/ggml-org/llama.cpp/commit/a113689571420fb4d6540f1a324d12965781356a) graph tensor allocator, [`3470a5c891dc`](https://github.com/ggml-org/llama.cpp/commit/3470a5c891dcc94363e492a3760af92b6b07241c) wybór wolnego bloku według możliwości ponownego użycia, [`866dc60a3b37`](https://github.com/ggml-org/llama.cpp/commit/866dc60a3b378e4e40460cddd2fd59deb2e79205) wynik w miejscu rodzica, który jest widokiem (po b12110) |
| PR | [#2411](https://github.com/ggml-org/llama.cpp/pull/2411), [#16788](https://github.com/ggml-org/llama.cpp/pull/16788), [#34030](https://github.com/ggml-org/llama.cpp/pull/34030) |
| unpolar | **wysoka**: to bufor obliczeń 9,9 MB z ledgera iOS; jego rozmiar zależy od `n_ubatch` i od liczby rezerwowanych wierszy logitów ([T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)), więc to główna dźwignia karty O10 |

**Problem.** Wcześniej każdy pośredni tensor dostawał miejsce w buforach scratch przydzielanych ręcznie per model. Bufory były za duże, a pamięć tensorów, które już nie są potrzebne, nie wracała do użytku w tym samym grafie.

**Mechanizm.** [#2411](https://github.com/ggml-org/llama.cpp/pull/2411) dodał `ggml-alloc.c`. Przebieg pomiarowy przechodzi po grafie, zwalnia blok tensora, gdy policzy się jego ostatni konsument (tablica haszująca `n_children` i `n_views`), i zapamiętuje najwyższy poziom zajętości. Prawdziwy bufor ma dokładnie ten rozmiar, a pośrednie tensory dostają w nim przesunięcia. W b12110 `ggml-alloc.c` ma `MAX_FREE_BLOCKS 256` i do `GGML_VBUFFER_MAX_CHUNKS 16` chunków (tylko dla backendów z limitem rozmiaru bufora). Od [#16788](https://github.com/ggml-org/llama.cpp/pull/16788) `ggml_dyn_tallocr_alloc` wybiera blok według `reuse_factor`, czyli woli blok, który nie powiększa chunka. Bufor jest planowany na najgorszy zarezerwowany graf (`n_ubatch` tokenów), a większy graf przy decode wymusza ponowny przydział. Op, który może działać w miejscu (`ggml_op_can_inplace`), a czyta widok (np. `reshape`) bez innych konsumentów, może zapisać wynik w miejscu źródła tego widoku. W b12110 ta gałąź `ggml_gallocr_allocate_node` nie działa: sprawdza własność widoku zamiast jego źródła i porównuje wskaźniki danych, które przy rezerwacji są jeszcze `NULL`, więc taki op zawsze dostaje nowy blok. Naprawił to [#34030](https://github.com/ggml-org/llama.cpp/pull/34030) (po b12110).

**Efekt.**

- PR #2411: „reduces the size of the compute buffers usually by 2x, up to 10x when using a lower batch size”; „for 7B with `n_ctx=2048`, `n_batch=512` is `398 MB`. With this change, it is `153 MB` instead, or `38 MB` with `n_batch=128`.”
- PR #16788 (Vulkan, llama-2-7b Q4_0, ubatch 512): „`--n-prompt 12500` | **1711.19 MiB** | **1026.94 MiB**”.
- PR #34030 (CUDA i Metal, syntetyczny deepseek41, kontekst 768K, `-ub 512`): bufor obliczeń „5003 -> 3467 MiB, with no change in pp or tg on Qwen4-35B-A3B and Qwen3.8-27B”.

**Koszty i ograniczenia.** Rozmiar bufora rośnie z `n_ubatch` (aktywacje), a dla attention bez FlashAttention z iloczynem `n_ctx × n_ubatch`. Planowanie jest statyczne: graf większy od zarezerwowanego oznacza nowy przydział w trakcie działania.

**Jak przenieść do innych silników.** Planowanie pamięci pośrednich tensorów według czasu życia w grafie (liveness analysis) to tani sposób na kilkukrotnie mniejszy bufor. Warunek: graf musi być znany przed wykonaniem, a rezerwacja powinna przyjąć najgorszy kształt, jakiego użyje aplikacja, i nie większy.

**Przydatność dla unpolar.** Wysoka. To pozycja „compute buffer 9,9 MB” z ledgera iOS i jedyne miejsce, gdzie `n_ubatch` zmienia pamięć wprost. Różnica piku między `n_ubatch` 64 i 128 to 8,75 MB (118,93 wobec 127,68 MB, M27i), a 128 jest o 13% szybsze przy dziesięciu pytaniach, ale tylko o 5,4% przy jednym pytaniu, które zadaje iOS (M27i, D34 §34.3). Interpretacja: w rezerwacji b12110 dominują wiersze logitów, nie aktywacje warstw ([T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)), więc pierwszy krok to `n_outputs_max = 1`, a nie mniejszy `n_ubatch`. FlashAttention na CPU ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)) już usuwa macierz KQ z bufora dla 6 warstw attention. Kroki:

1. Przed pomiarem na iPhonie wypisać rozmiary buforów z logu `compute buffer size` na Macu w buildzie CPU dla `n_ubatch` 64 i 128 oraz `n_outputs_max` 0 i 1.
2. Przenieść do kopii b12110 dwulinijkową poprawkę z #34030 i porównać `compute buffer size` dla `pico-t` z nią i bez niej; jeśli maleje, zmierzyć pik `phys_footprint` w trzech świeżych procesach (karta O10). Interpretacja: zysk zależy od tego, czy graf `qwen35` ma op bez jawnego `_inplace`, który czyta przekształcony tensor; analiza tego nie sprawdziła. Zmienia się tylko adres wyniku, więc odczyty nie powinny się przesunąć.

### T7. Scheduler backendów: podział grafu na splity, kopie wejść i synchronizacje

![T7: Scheduler backendów: podział grafu na splity, kopie wejść i synchronizacje](ggml-org--llama.cpp/t7.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`f578b86b2123`](https://github.com/ggml-org/llama.cpp/commit/f578b86b2123d0f92afbaa98a031df4d4464e582) operacje odrzucone przez backend idą na CPU, [`2cd20b72ed35`](https://github.com/ggml-org/llama.cpp/commit/2cd20b72ed3565ac6935911ca0d9b5d73ae70d0d) asynchroniczne kopie wejść i mniej synchronizacji, [`3fc4e1052791`](https://github.com/ggml-org/llama.cpp/commit/3fc4e105279105106b08a133a4e3e483116e621f) ponowna próba ograniczenia synchronizacji, [`86b94708f224`](https://github.com/ggml-org/llama.cpp/commit/86b94708f22478f900b76ca02e316f4f3418faff) jej revert |
| PR | [#6210](https://github.com/ggml-org/llama.cpp/pull/6210), [#17795](https://github.com/ggml-org/llama.cpp/pull/17795), [#20793](https://github.com/ggml-org/llama.cpp/pull/20793), [#25138](https://github.com/ggml-org/llama.cpp/pull/25138) |
| unpolar | **częściowa**: na iOS każdy split CPU to osobne wywołanie `ggml_graph_compute` (z jednorazową pulą wątków, [T17](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)), a splity CPU ↔ BLAS niczego nie kopiują; zmiany synchronizacji dotyczą GPU |

**Problem.** Jeden graf może liczyć się na kilku backendach (GPU, BLAS, CPU). Trzeba go podzielić na fragmenty dla poszczególnych backendów, przenieść wejścia tam, gdzie będą potrzebne, i zsynchronizować backendy tak, żeby nie czekać dłużej, niż wymaga zależność danych.

**Mechanizm.** `ggml_backend_sched` (`ggml/src/ggml-backend.cpp`) przypisuje każdy węzeł do pierwszego backendu, który go obsługuje, i tnie graf na splity przy każdej zmianie backendu. Wejście splitu z innego backendu jest kopiowane, chyba że `ggml_backend_sched_buffer_supported` stwierdzi, że docelowy backend przyjmie jego bufor. Od [#6210](https://github.com/ggml-org/llama.cpp/pull/6210) operacje, których backend nie obsługuje, liczy CPU, a kopie są pomijane, gdy następny backend przyjmuje typ bufora. [#17795](https://github.com/ggml-org/llama.cpp/pull/17795) zastąpił kopie wejść `ggml_backend_tensor_copy_async` i usunął jawne synchronizacje przed kopiami i po nich tam, gdzie stream backendu i tak porządkuje kopie przed grafem. Druga próba ograniczenia synchronizacji ([#20793](https://github.com/ggml-org/llama.cpp/pull/20793): jedna synchronizacja przed kopiami i jedna przed grafem) przetrwała 4 dni: [#25138](https://github.com/ggml-org/llama.cpp/pull/25138) ją wycofał, bo „the perf regressions are not restriced to EOL AMD HW”. W b12110 urządzenie BLAS (typ ACCEL) stoi przed CPU, przyjmuje każdy bufor hosta i nie ma interfejsu asynchronicznego, więc przejścia CPU ↔ BLAS nie kopiują danych, a synchronizacje są puste.

**Efekt.**

- PR #17795 (RTX Pro 6000 Blackwell, `llama-bench -p 0 -n 128,256,512 -fa 1`): „around 1% improvement, with `gpt-oss-20b` gaining up to 1.4%”. Mechanizm z Nsight: „If async operations are immediately followed by synchronization calls, they are executed synchronously.”
- PR #20793 (bez tabeli): „Removing some superfluous synchronizations improved performance, especially on windows”.

**Koszty i ograniczenia.** Mniej synchronizacji psuło pipeline parallelism i dawało regresje na AMD/HIP, stąd revert. Każdy split to osobne wywołanie backendu z własnym narzutem.

**Jak przenieść do innych silników.** Kopie wejść powinny iść tą samą uporządkowaną kolejką co obliczenia, a czekać warto raz na wywołanie (na wynik), nie po każdym przesłaniu. Liczba splitów to koszt sam w sobie: backend, który bierze tylko część operacji, tnie graf wokół każdej z nich.

**Przydatność dla unpolar.** Częściowa. Na iOS synchronizacje są puste, ale liczba splitów ma znaczenie. Przy ubatchu od 32 tokenów graf jest cięty wokół każdego mnożenia, które bierze BLAS ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), a każdy split CPU to osobne `ggml_graph_compute` z barierami i, bez podpiętej puli, z tworzeniem wątków ([T17](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)). Interpretacja: liczbę splitów na element widać w logu schedulera (`GGML_SCHED_DEBUG`) i warto ją zapisać przy pomiarach kart O05 i O07. Na Macu z Metalem cały graf jest jednym backendem, a zmiany synchronizacji są w b12110 wycofane.

### T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max

![T8: Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](ggml-org--llama.cpp/t8.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`557410b8f063`](https://github.com/ggml-org/llama.cpp/commit/557410b8f06380560155ac7fcb8316d71ddc9837) logity tylko dla tokenów z `batch.logits`, [`de6f727aaec7`](https://github.com/ggml-org/llama.cpp/commit/de6f727aaec7dc477629946d80c803a0bb7af0a1) parametr `n_outputs_max`, [`ed019cd8b94a`](https://github.com/ggml-org/llama.cpp/commit/ed019cd8b94a8194881e3d2448075156939d32a1) bez bufora logitów przy embeddingach, [`3bf411934ca8`](https://github.com/ggml-org/llama.cpp/commit/3bf411934ca8e79759b8dd676dfdf0cf6aad3f73) przycięcie wierszy przed bramką i `wo` ostatniej warstwy (inne modele) |
| PR | [#6122](https://github.com/ggml-org/llama.cpp/pull/6122), [#23861](https://github.com/ggml-org/llama.cpp/pull/23861), [#30255](https://github.com/ggml-org/llama.cpp/pull/30255), [#33734](https://github.com/ggml-org/llama.cpp/pull/33734) |
| unpolar | **wysoka**: unpolar czyta jeden wiersz logitów, a przy domyślnym `n_outputs_max = 0` rezerwacja grafu w b12110 przewiduje `n_ubatch` wierszy (40 000 × 64 × 4 B = 10,24 MB); `n_outputs_max = 1` w `llama_context_params` to zmiana bez patcha, do zmierzenia (karta O10) |

**Problem.** Przy prefillu logity potrzebne są zwykle tylko dla ostatniego tokenu. Liczenie projekcji LM head (słownik × hidden) dla wszystkich tokenów marnuje obliczenia, a trzymanie wszystkich wierszy logitów zajmuje pamięć proporcjonalną do batcha i słownika.

**Mechanizm.**

1. [#6122](https://github.com/ggml-org/llama.cpp/pull/6122): logity i embeddingi są zapisywane tylko dla tokenów z `batch.logits[i]` i indeksowane przez `output_ids`. Graf odrzuca niepotrzebne wiersze przed ostatnimi operacjami: `inp_out_ids` i `ggml_get_rows` stoją przed końcową normą i LM head (w `qwen35.cpp` także przed resztą ostatniej warstwy).
2. [#23861](https://github.com/ggml-org/llama.cpp/pull/23861): parametr kontekstu `n_outputs_max` (0 oznacza `n_batch`). `sched_reserve` rezerwuje graf promptu z `n_outputs_pp = min(n_tokens, n_outputs_max)` zamiast `n_tokens`.
3. [#30255](https://github.com/ggml-org/llama.cpp/pull/30255): bez bufora logitów, gdy włączone są embeddingi, a zarezerwowany graf nie ma tensora logitów.
4. [#33734](https://github.com/ggml-org/llama.cpp/pull/33734) (po b12110, inne architektury niż `qwen35`): `inp_out_ids` przycina wiersze zaraz po `build_attn` w ostatniej warstwie, przed bramką i projekcją `wo`. `qwen35` w b12110 i HEAD przycina dopiero po całym bloku attention warstwy 23, więc jej FFN i LM head liczą tylko wiersze wyjściowe, ale QKV, bramka i `wo` tej warstwy liczą wszystkie tokeny.

W b12110 `output_reserve` przydziela bufor hosta na `n_vocab * max(n_outputs, n_seq_max())` floatów i tylko go powiększa („TODO: also consider shrinking the buffer”). `build_inp_out_ids` zawsze tworzy wejście z `n_outputs` wierszami, więc mnożenie LM head i tensor logitów w buforze obliczeń mają tyle wierszy, ile zarezerwowano. `n_outputs_max` i `n_outputs_max_per_seq` są w `llama_context_params` w b12110 (`llama.h:373`: „max outputs in a ubatch (0 = n_batch)”).

**Efekt.**

- PR #6122: „storing the state of Tinyllama with a batch size of `512` previously used at least `63 MiB`, but now the equivalent session file takes only `1 MiB`”.
- PR #23861: „With `-ub 2048` and MTP, this saves another 1.2GB of VRAM for me.”
- PR #30255 (CPU, RssAnon, Q8_0, `-ub 2048`): bge-m3 „+26 MB / +1939 MB” (master) wobec „+1 MB / +81 MB (~1.85 GB saved)”.
- PR #33734 (Intel Arc B580, Vulkan): „+0.2% to +1.6% in pp512/pp2048”, bo „the last-layer gate and wo matmuls drop from n=512 to n=1”.

**Koszty i ograniczenia.** Batch, który zażąda więcej wyjść, niż zarezerwowano, zmusza alokator do powiększenia bufora obliczeń w trakcie decode. Bufor wyjściowy nigdy nie maleje.

**Jak przenieść do innych silników.** Wiersze, których wynik nie będzie czytany, trzeba odrzucić jak najwcześniej w grafie, najpóźniej przed projekcją na słownik. Rezerwacja pamięci powinna przyjmować realną liczbę wyjść, a nie rozmiar batcha, bo przy dużym słowniku to ona dominuje w buforze.

**Przydatność dla unpolar.** Wysoka. unpolar czyta logity tylko na ostatniej pozycji. Wycinanie wierszy z #6122 już działa: przy decode LM head liczy jeden wiersz. Rezerwacja w b12110 (`llama-context.cpp:1074–1076`) przyjmuje jednak `min(n_ubatch, n_outputs_max)` wierszy, a przy domyślnym 0 to `n_batch`. Interpretacja: bufor obliczeń jest więc planowany na tensor logitów 40 000 × 64 × 4 B = 10,24 MB przy `n_ubatch` 64 i 20,48 MB przy 128. To rząd wielkości pozycji „compute buffer 9,9 MB” i różnicy piku 8,75 MB między 64 a 128 (M27i). Ile z tego naprawdę trafia do `phys_footprint`, zależy od tego, które strony bufora graf faktycznie dotyka, więc to hipoteza do pomiaru. Kroki:

1. W `BasalRuntime` ustawić `n_outputs_max = 1` (każde wywołanie `llama_decode` ma jedną sekwencję i jeden token oznaczony jako wyjście).
2. Porównać log `compute buffer size` i pik `phys_footprint` w trzech świeżych procesach dla `n_ubatch` 64 i 128 oraz `n_outputs_max` 0 i 1; odczyty muszą być identyczne, bo zmienia się tylko rezerwacja.
3. Jeśli margines urośnie o kilka MB, przetestować `n_ubatch` 128, który dziś zostawia tylko 2,32 MB marginesu, a jest o 13% szybszy przy dziesięciu pytaniach i tylko o 5,4% przy jednym pytaniu, które zadaje iOS (karta O10).

### T9. Ponowne użycie grafu obliczeń między ubatchami

![T9: Ponowne użycie grafu obliczeń między ubatchami](ggml-org--llama.cpp/t9.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`01612b74090d`](https://github.com/ggml-org/llama.cpp/commit/01612b74090df592663cfa01f661c9628f403b59) ponowne użycie grafu przy tej samej topologii, [`c56031644092`](https://github.com/ggml-org/llama.cpp/commit/c560316440925e03d3ba006eb5710f6678802ce8) ponowne użycie także dla grafów rekurencyjnych i hybrydowych |
| PR | [#14482](https://github.com/ggml-org/llama.cpp/pull/14482), [#16490](https://github.com/ggml-org/llama.cpp/pull/16490) |
| unpolar | **częściowa**: działa w b12110, ale unpolar między wywołaniami zmienia `n_tokens`, sekwencję i rozmiar widoku KV, więc graf powtarza się co najwyżej między pełnymi ubatchami promptu elementu |

**Problem.** Każde `llama_decode` budowało graf ggml od nowa, przydzielało pamięć w schedulerze i ustawiało wejścia. Przy generowaniu tokenów, gdzie każdy graf ma ten sam kształt, ta praca hosta stawała się zauważalną częścią czasu tokenu.

**Mechanizm.** [#14482](https://github.com/ggml-org/llama.cpp/pull/14482): `llm_graph_result::can_reuse` zatrzymuje poprzedni graf razem z jego przydziałem, gdy nowe `llm_graph_params` dają tę samą topologię. Scheduler nie jest już resetowany po każdym batchu, a ponownie wykonuje się tylko `set_inputs`. W b12110 (`src/llama-graph.h`, `allow_reuse`) warunki to: te same `n_tokens`, `n_seq_tokens`, `n_seqs` i `n_seqs_unq`, te same identyfikatory sekwencji przy podziale równym, to samo `n_outputs` i samplery oraz `can_reuse` każdego wejścia (np. rozmiar widoku KV). Pamiętane są dwa wyniki, `gf_res_prev[n_outputs > 0]`. `LLAMA_GRAPH_REUSE_DISABLE` wyłącza mechanizm. Ponowne użycie wymagało wcześniej zapisu KV przez `ggml_set_rows`, które ustala kształt grafu ([T36](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu)). [#16490](https://github.com/ggml-org/llama.cpp/pull/16490) dodał `can_reuse()` dla wejść pamięci rekurencyjnej i hybrydowej (sprawdza `n_rs`, `n_seqs`, `head`, `rs_z`, rozmiar `k_idxs` i kształt maski KQ), więc modele SSM i hybrydowe też omijają budowę grafu.

**Efekt.** PR #14482 (M2 Ultra, `-t 1`, tg32): „qwen2 1.5B Q8_0 | tg32 | 174.63 | 180.79 | 1.04”, „gemma3 4B Q4_0 | tg32 | 113.56 | 116.19 | 1.02”. PR #16490 (Metal, 1 wątek, `-fa 1`): mamba 0.1B F16 „tg32 322.74” → „348.83”, granitehybrid Q8_0 „tg32 77.17” → „82.26”; pp512 bez zmian („8415.73” → „8453.65”).

**Koszty i ograniczenia.** Pomaga tylko przy ciągu identycznych kształtów, czyli głównie przy generowaniu. Zmiana `n_tokens`, sekwencji albo rozmiaru KV oznacza przebudowę i nowy przydział.

**Jak przenieść do innych silników.** Graf dla stałego kształtu warto zbudować raz i aktualizować tylko wejścia. Warunkiem jest kształt niezależny od pozycji w kontekście: zapis do cache przez indeksy zamiast widoku zależnego od pozycji i rozmiar widoku KV zmieniający się skokowo.

**Przydatność dla unpolar.** Częściowa. Mechanizm działa w b12110. Interpretacja: unpolar nie generuje tokenów, a między swoimi wywołaniami zmienia `n_tokens`, sekwencję i rozmiar KV (najpierw stan elementu, potem pytanie na skopiowanej sekwencji), więc graf może się powtórzyć najwyżej między kolejnymi pełnymi ubatchami promptu elementu. Przy ubatchu 64–128 tokenów koszt budowy grafu jest mały wobec obliczeń. Do zmierzenia jest tylko jedno: udział budowy grafu w czasie decode pytania (38–80 tokenów), np. przez porównanie z `LLAMA_GRAPH_REUSE_DISABLE`.

### T10. Rozmieszczanie tensorów między urządzeniami: override buforów, eksperci MoE w RAM i automatyczne dopasowanie parametrów

![T10: Rozmieszczanie tensorów między urządzeniami: override buforów, eksperci MoE w RAM i automatyczne dopasowanie parametrów](ggml-org--llama.cpp/t10.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`e0e912f49b31`](https://github.com/ggml-org/llama.cpp/commit/e0e912f49b3195ef9d0c51378629ba03c9b972da) `tensor_buft_overrides` (`-ot`), [`b1f3a6e5db7b`](https://github.com/ggml-org/llama.cpp/commit/b1f3a6e5db7b782ef077bd0e8253ce03283b1f37) `llama_params_fit`, [`d6cf9acb25e6`](https://github.com/ggml-org/llama.cpp/commit/d6cf9acb25e6c657d6c6a4645ab7b69fce119995) cache GPU dla ekspertów MoE trzymanych w RAM (tylko z opisu commita) |
| PR | [#11397](https://github.com/ggml-org/llama.cpp/pull/11397), [#16653](https://github.com/ggml-org/llama.cpp/pull/16653), [#29887](https://github.com/ggml-org/llama.cpp/pull/29887) |
| unpolar | **brak**: na iOS jest jedno urządzenie (CPU), a BLAS przyjmuje każdy bufor hosta, więc wagi i tak zostają w mapowaniu; na Macu wszystkie warstwy już są na GPU |

**Problem.** Duże modele, zwłaszcza MoE, nie mieszczą się w VRAM. Domyślny podział po warstwach (`-ngl`, [T23](#t23-offload-na-gpu-od-cublas-przez--ngl-do-całego-grafu-i-kv-cache-w-vram)) nie pozwala zostawić np. ekspertów w RAM przy attention na GPU ani dobrać parametrów do pamięci urządzenia.

**Mechanizm.**

1. [#11397](https://github.com/ggml-org/llama.cpp/pull/11397): `llama_model_params.tensor_buft_overrides` (`--override-tensor`, wyrażenie regularne `<wzorzec>=<typ bufora>`) wybiera typ bufora dla każdej wagi; `llama_model_loader` sprawdza nadpisania przed domyślną listą typów buforów dla warstwy. Typowe użycie: `-ngl 99 -ot exps=CPU` zostawia ekspertów MoE w pamięci hosta. Na tym zbudowano `--cpu-moe`, `--n-cpu-moe`, `--no-repack` i `--n-cpu-ffn`.
2. [#16653](https://github.com/ggml-org/llama.cpp/pull/16653): `llama_params_fit` tworzy atrapy modelu i kontekstu z `llama_model_params.no_alloc` (ggml-alloc i ggml-backend liczą rozmiary bez przydziału) i zmniejsza kontekst albo przenosi wagi do RAM, aż każde urządzenie zachowa margines (`--fit`, `--fit-ctx` 4096, `--fit-margin` 1024 MiB). W b12110 to `common/fit.cpp`.
3. [#29887](https://github.com/ggml-org/llama.cpp/pull/29887) dodał cache GPU dla ekspertów MoE trzymanych w RAM; commit ma tylko tytuł.

**Efekt.** PR #16653: „The overhead in the simplest case where the initial parameters do not need to be changed is ~0.1 s with the creation of a single dummy model and context”. PR #11397 nie podaje pomiarów.

**Koszty i ograniczenia.** Operacja, której waga leży w buforze nieobsługiwanym przez jej backend, wymusza kopię wagi; PR #6210 nazywa to „very costly”.

**Jak przenieść do innych silników.** Reguły rozmieszczenia na poziomie nazw tensorów dają użytkownikowi kontrolę bez zmian w kodzie modelu, a przebieg „bez przydziału”, który tylko liczy rozmiary buforów, pozwala dobrać parametry przed ładowaniem.

**Przydatność dla unpolar.** Brak. Na iOS jest jedno urządzenie, a BLAS przyjmuje każdy bufor hosta; Interpretacja: przebieg `no_alloc` pozwala jednak na Macu wypisać rozmiary bufora obliczeń, wyjścia i KV przed pomiarem na iPhonie (karta O10, [T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)).

### T11. Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania

![T11: Rezydentna pamięć hosta: vm_allocate na Apple i metadane grafu bez zerowania](ggml-org--llama.cpp/t11.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`be8e3d951587`](https://github.com/ggml-org/llama.cpp/commit/be8e3d9515870a63b250c203d263f9dd2232eb3c) warmup bez ponownej rezerwacji schedulera, [`ea24b952cd21`](https://github.com/ggml-org/llama.cpp/commit/ea24b952cd21a3c00ecffa23b328a6037a8692eb) `vm_allocate` na wszystkich platformach Apple, [`3e86ce2c2dd1`](https://github.com/ggml-org/llama.cpp/commit/3e86ce2c2dd11ae084fa435c11ea99cfd035988e) scheduler zachowany przy tym samym `max_nodes`, [`cb44fdb1892e`](https://github.com/ggml-org/llama.cpp/commit/cb44fdb1892eebca072e0949875a60c11245a8bb) wyniki grafu tworzone raz, [`4fffab623eb3`](https://github.com/ggml-org/llama.cpp/commit/4fffab623eb37ca13a220489970b8915d5a5233c) metadane grafu bez zerowania, [`7750660a9334`](https://github.com/ggml-org/llama.cpp/commit/7750660a933495cf730681049e9e030855de319b) bloby stanu w `common` przez `mmap` na Apple (po b12110) |
| PR | [#18867](https://github.com/ggml-org/llama.cpp/pull/18867), [#31437](https://github.com/ggml-org/llama.cpp/pull/31437), [#32009](https://github.com/ggml-org/llama.cpp/pull/32009), [#32089](https://github.com/ggml-org/llama.cpp/pull/32089), [#32043](https://github.com/ggml-org/llama.cpp/pull/32043), [#34106](https://github.com/ggml-org/llama.cpp/pull/34106) |
| unpolar | **wysoka**: #31437 (w b12110) sprawia, że zwolnione bufory ggml znikają z `phys_footprint` na iOS, a #32043 (po b12110) przestaje zerować trzy bufory metadanych grafu, co jest kandydatem do pozycji „allocator 10,0 MB” w ledgerze |

**Problem.** Limit pamięci na iOS liczy `phys_footprint`, czyli strony faktycznie rezydentne i brudne, a nie rozmiar przydziałów. Dwa zachowania zawyżały go bez potrzeby: libmalloc zatrzymuje duże zwolnione bloki, a zerowanie bufora przy przydziale czyni rezydentnymi strony, których nikt potem nie używa.

**Mechanizm.**

1. [#31437](https://github.com/ggml-org/llama.cpp/pull/31437): `ggml_aligned_malloc` i `ggml_aligned_free` używają `vm_allocate` i `vm_deallocate` na wszystkich platformach Apple (wcześniej tylko na macOS; iOS używał `posix_memalign` i `free`). Bufory ggml hosta (bufor obliczeń, KV cache, bufor wyjściowy) oddają więc strony systemowi przy zwolnieniu.
2. [#32043](https://github.com/ggml-org/llama.cpp/pull/32043) (po b12110): rezerwa metadanych grafu jest przydzielana jako `new uint8_t[meta_size]` zamiast `std::vector::resize`, który ją zerował i „makes otherwise unused pages resident”. W b12110 kontekst trzyma trzy takie bufory (`gf_res_prev[2]` i `gf_res_reserve`), każdy o rozmiarze `ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes)`, gdzie dla `QWEN35` `max_nodes = max(n_tokens*40, 32*n_tensors)`.
3. Rezerwacje schedulera: [#18867](https://github.com/ggml-org/llama.cpp/pull/18867) przestał ponownie rezerwować scheduler przy warmupie („Fixes an increased compute buffer after the changes in #18547”). [#32009](https://github.com/ggml-org/llama.cpp/pull/32009) i [#32089](https://github.com/ggml-org/llama.cpp/pull/32089) (oba po b12110) zachowują scheduler i obiekty wyników grafu, zamiast tworzyć je od nowa przy każdej rezerwacji.
4. [#34106](https://github.com/ggml-org/llama.cpp/pull/34106) (po b12110) usuwa ten sam problem w `common`: bloby stanu sekwencji, które `llama-server` trzyma w prompt cache i checkpointach kontekstu (dziesiątki do setek MiB każdy), `common_no_init_allocator` przydziela na Apple przez `mmap` i zwalnia przez `munmap`. `mmap` zamiast `vm_allocate`, „because the thread sanitizer intercepts it”.

**Efekt.**

- PR #31437 (Mac Catalyst, M3 Ultra, macOS 27.0.1, bufor 256 MiB, `phys_footprint` przed i po zwolnieniu): „master | 260.5 -> 260.5 MiB”, „this PR | 260.5 -> 4.4 MiB”. Opis: „On iOS 27, after a model is freed, `phys_footprint` still includes the memory that ggml has just freed”.
- PR #32043 (Windows, RTX 5090, Qwen3.8-27B Q4_K_M, ubatch 2048, kontekst 65536): „peak working set drops about 52 MiB on plain master (0.3%)”.
- PR #34106 (M5 Max, Qwen4-35B-A3B UD-Q8_K_XL, 6 rozmów agentowych po 8 tur): „The freed blocks kept by libmalloc go from 3.1 GB to zero, the footprint from 12.9 to 9.8 GB and the peak from 14.8 to 10.0 GB. Speed is unchanged”.

**Koszty i ograniczenia.** Zmiany obniżają tylko liczbę rezydentnych stron, nie pojemność buforów. Dwa duże przydziały w b12110 omijają `ggml_aligned_malloc`: bufor roboczy BLAS-u (`new char[]`, [T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)) i bufor roboczy backendu CPU (`new uint8_t[]`), więc nadal trafiają do libmalloc.

**Jak przenieść do innych silników.** Na platformach z limitem pamięci liczonym po stronach rezydentnych trzeba unikać zerowania dużych buforów, których większość może zostać nieużyta, i przydzielać duże bufory tak, żeby zwolnienie oddawało strony systemowi (`vm_allocate`/`mmap` zamiast `malloc`).

**Przydatność dla unpolar.** Wysoka. #31437 jest w b12110, więc bufory ggml już oddają strony. #34106 dotyczy serwera, a unpolar nie zapisuje stanu sekwencji na iOS (PERF-08), ale ten sam pomiar pokazuje, ile libmalloc potrafi zatrzymać w footprincie po zwolnieniu dużych bloków. Interpretacja: każdy z trzech buforów metadanych to ok. 368 B na węzeł razy `max_nodes`, czyli przy kilkuset tensorach modelu kilka MB zerowanych, a więc rezydentnych stron. To kandydat do pozycji „allocator 10,0 MB” w ledgerze. Kroki:

1. Przenieść do kopii b12110 jednolinijkową zmianę z #32043 i zmierzyć pik `phys_footprint` w trzech świeżych procesach (karta O10).
2. Przepiąć bufor roboczy BLAS-u na `ggml_aligned_malloc`, żeby korzystał z `vm_allocate`.

### T12. Warmup i koszty pierwszego uruchomienia procesu

![T12: Warmup i koszty pierwszego uruchomienia procesu](ggml-org--llama.cpp/t12.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`2347e45e7bdb`](https://github.com/ggml-org/llama.cpp/commit/2347e45e7bdb09c9a7d74b2c0bc86c2b65f0c343) warmup jednym przebiegiem przed pomiarem, [`be8e3d951587`](https://github.com/ggml-org/llama.cpp/commit/be8e3d9515870a63b250c203d263f9dd2232eb3c) warmup bez ponownej rezerwacji schedulera, [`826539ce590f`](https://github.com/ggml-org/llama.cpp/commit/826539ce590fe294642db0acd54ea5e0a2fcd739) równoległe budowanie tabel IQ2 i IQ3 |
| PR | [#1824](https://github.com/ggml-org/llama.cpp/pull/1824), [#18867](https://github.com/ggml-org/llama.cpp/pull/18867), [#23595](https://github.com/ggml-org/llama.cpp/pull/23595) |
| unpolar | **częściowa**: warmup przenosi koszt pierwszego przebiegu, a nie go usuwa; w b12110 żyje w `common`, a nie w `libllama`, i dekoduje 2 tokeny, więc nie rozgrzewa ścieżki BLAS (karta O13) |

**Problem.** Pierwszy przebieg w świeżym procesie jest wolniejszy niż kolejne: dochodzą błędy stron przy wagach z mmap ([T5](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)), przydziały buforów, kompilacja shaderów na GPU i pierwsze wywołania bibliotek. PR #1824 wskazuje: „especially for Metal since the first run takes extra time”.

**Mechanizm.** [#1824](https://github.com/ggml-org/llama.cpp/pull/1824) dodał jeden przebieg z samym BOS przed pomiarem czasu. W b12110 warmup żyje w `common/common.cpp` (`common_init_from_params`): przy `params.warmup` dekoduje BOS i EOS (2 tokeny), czyści pamięć (`llama_memory_clear`) i zeruje liczniki wydajności. [#18867](https://github.com/ggml-org/llama.cpp/pull/18867) sprawił, że warmup nie zmusza schedulera do ponownej rezerwacji, co wcześniej powiększało bufor obliczeń ([T11](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)). [#23595](https://github.com/ggml-org/llama.cpp/pull/23595) zrównoleglił przez OpenMP budowanie tabel `iq2xs_init_impl` i `iq3xs_init_impl`. Na Macu osobnym kosztem startu jest kompilacja biblioteki shaderów Metal ([T56](#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu)).

**Efekt.** PR #1824 i #18867 nie podają pomiarów czasu. PR #23595: „a 20x improvement”, np. „type=19 took 10040.430 ms” → „512.606 ms” (tylko typy wag IQ2 i IQ3).

**Koszty i ograniczenia.** Warmup kosztuje jeden decode przy starcie. Partia 2 tokenów przechodzi tylko ścieżką CPU (BLAS bierze dopiero 32+ tokeny), więc nie rozgrzewa bufora BLAS-u ani pierwszego `cblas_sgemm` w Accelerate. Bez OpenMP (iOS) tabele IQ nadal budują się szeregowo, ale Q8_0 ich nie potrzebuje.

**Jak przenieść do innych silników.** Warmup musi przejść tymi samymi ścieżkami co prawdziwe żądanie, czyli mieć batch tego samego rzędu wielkości, żeby uruchomić te same kernele i przydziały. Ma sens tylko wtedy, gdy da się go wykonać przed pierwszym żądaniem, np. przy starcie usługi.

**Przydatność dla unpolar.** Częściowa. Świeży proces jest o ok. 14% wolniejszy od rozgrzanego (M27i), a karta O13 dotyczy właśnie pierwszego elementu. Interpretacja: warmup z `common` nie trafia do `BasalRuntime`, który używa samej `libllama`, a nawet przeniesiony rozgrzałby tylko ścieżkę CPU. Kroki:

1. W `BasalRuntime` po utworzeniu kontekstu wykonać decode atrapy o długości co najmniej 32 tokenów (żeby objąć BLAS), wyczyścić pamięć i dopiero potem przyjąć pierwszy element.
2. Zmierzyć czas pierwszego elementu w trzech świeżych procesach z warmupem i bez. Zysk liczy się tylko wtedy, gdy rozszerzenie może wykonać warmup przed pierwszym żądaniem z content scriptu.

### T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag

![T13: llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](ggml-org--llama.cpp/t13.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`8cc91dc63c0d`](https://github.com/ggml-org/llama.cpp/commit/8cc91dc63c0df397d644a581b2cbeea74eb51ae0) `sgemm.cpp` z llamafile, [`3b8f1ec4b187`](https://github.com/ggml-org/llama.cpp/commit/3b8f1ec4b18770531d0b1d792f3edf08254e4f0c) tymczasowe wyłączenie, [`192090bae479`](https://github.com/ggml-org/llama.cpp/commit/192090bae47960f0d38d4967abe398a5d190057e) ponowne włączenie i szablony kafelków, [`ea5d7478b1ed`](https://github.com/ggml-org/llama.cpp/commit/ea5d7478b1edcfc83f8ea8f9f0934585cc0b92e3) kafelki 4×N i M×4 dla Q4_0 i Q8_0 na x86, [`e536426ded3f`](https://github.com/ggml-org/llama.cpp/commit/e536426ded3fb4a8cd13626e53508cd92928d6c2) sgemm tylko dla prefillu |
| PR | [#6414](https://github.com/ggml-org/llama.cpp/pull/6414), [#6716](https://github.com/ggml-org/llama.cpp/pull/6716), [#6796](https://github.com/ggml-org/llama.cpp/pull/6796), [#8908](https://github.com/ggml-org/llama.cpp/pull/8908), [#9330](https://github.com/ggml-org/llama.cpp/pull/9330) |
| unpolar | **wysoka**: `tinyBLAS_Q0_ARM<block_q8_0>` liczy Q8_0 × Q8_0 na int8 prosto ze zmapowanych wag, bez bufora F32; w unpolar zadziała dopiero bez BLAS-u i z `__ARM_FEATURE_DOTPROD` w buildzie (karty O06 i O07) |

**Problem.** Pętla `vec_dot` liczy każde wyjście jako iloczyn jednego wiersza wag i jednego wiersza aktywacji. Przy prefillu z wieloma wierszami każdy wczytany blok wag jest więc używany raz na przejście, a rejestry procesora prawie się nie powtarzają.

**Mechanizm.** [#6414](https://github.com/ggml-org/llama.cpp/pull/6414) wniósł `sgemm.cpp` z projektu llamafile (Mozilla, MIT). `ggml_compute_forward_mul_mat` przed pętlą `vec_dot` woła `llamafile_sgemm(params, m=ne01, n=ne11, k, A=wagi, B=aktywacje, C)`. Funkcja zwraca `false` dla nieobsługiwanego typu, ISA albo kształtu, a wtedy ggml liczy po staremu. `mnpack` rekurencyjnie pokrywa wynik największym kafelkiem rejestrów, który się mieści, więc każdy wczytany wektor A lub B jest użyty RM albo RN razy. Kafelki dzielą się między wątki. Dla wag skwantyzowanych B musi być już w `vec_dot_type`, dlatego drugie wywołanie następuje po kwantyzacji aktywacji. W b12110 gałąź Q8_0/Q4_0 na ARM to `#elif defined(__ARM_FEATURE_DOTPROD)` → `tinyBLAS_Q0_ARM` (kafel 3×3, `vdotq_s32`). F32 idzie przez `tinyBLAS<4, float32x4_t>` przy `n ≥ 4`, a F16 przez `float16x8_t` tylko z arytmetyką FP16. `GGML_LLAMAFILE` jest domyślnie włączone.

Historia: [#6716](https://github.com/ggml-org/llama.cpp/pull/6716) wyłączył sgemm „until MoE is fixed”, [#6796](https://github.com/ggml-org/llama.cpp/pull/6796) włączył go ponownie (poza Androidem) z szablonowymi kafelkami `gemm<RM, RN>`, [#8908](https://github.com/ggml-org/llama.cpp/pull/8908) dodał kafelki 4×N i M×4 dla Q4_0 i Q8_0 na x86, a [#9330](https://github.com/ggml-org/llama.cpp/pull/9330) wprowadził `if (n < 2) return false;`, czyli „only enable sgemm for prompt processing”. Powód z #8049: „sgemm has faster prompt processing while `ggml_vec_dot` has faster inference”.

**Efekt.**

- PR #6414: „Q4_0 and Q8_0 weights should go ~40% faster on CPU”, „f16 / f32, which process prompts 2x faster”. Na Intel Core i9-14900K prompt F16 przyspieszył z „13 tok/sec” do „52 tok/sec” (Mistral 7B f16, prompt 215 tokenów).
- PR #8908 (AMD Ryzen 5 7600X, 6 wątków): Llama-2 7B Q8_0 pp512 56.87 → 68.03 t/s (+19,69%), Q4_0 pp512 43.79 → 59.37 t/s (+35,58%); tg128 bez zmian.

**Koszty i ograniczenia.** Układ wag się nie zmienia, więc tinyBLAS działa na zmapowanych wagach, ale kafelki skwantyzowane i tak rozpakowują bloki przy każdym użyciu. Dla `n = 1` jest wyłączony, więc decode zostaje przy `vec_dot`. Pokrycie zależy od ISA: ścieżka Q8_0 na ARM wymaga dotprod.

**Jak przenieść do innych silników.** GEMM z kafelkami w rejestrach napisany wprost na istniejącym formacie bloków kwantyzacji, z doborem kafelka do pozostałego kształtu, i wpięty jako „spróbuj szybkiej ścieżki, w razie odmowy licz po staremu”. Taki kernel nie wymaga kopii wag, więc pasuje do silników ładujących wagi przez mmap.

**Przydatność dla unpolar.** Wysoka. To wbudowana w llama.cpp droga do karty O07: iloczyny int8 zamiast dekwantyzacji do F32 i SGEMM, bez repacku i bez bufora F32 z pozycji „Accelerate scratch” 26,9 MB ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). W b12110 potrzebne są dwa warunki: BLAS nie może przejąć mnożenia (`GGML_BLAS=OFF` albo wyższy `min_batch`), a build musi mieć `__ARM_FEATURE_DOTPROD` ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)), którego domyślny slice iOS prawdopodobnie nie ma. Najważniejszego porównania, tinyBLAS_Q0_ARM kontra Accelerate na A19, nie mierzy żaden commit. Komentarz w HEAD (z [`f20c5907c00c`](https://github.com/ggml-org/llama.cpp/commit/f20c5907c00c1a7edc32209aa97df992152b10b8)) twierdzi bez pomiaru: „not on Apple: repacked weights cannot go to BLAS (Accelerate), which is faster there for large batches”. Bez BLAS-u aktywacje są kwantyzowane do Q8_0, więc dryf odczytów wobec stockowego buildu trzeba zmierzyć osobno. Kroki: zbudować wariant z `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` i `GGML_BLAS=OFF`, a potem zmierzyć na iPhone Air trzy świeże procesy (ms na element, pik `phys_footprint`, odczyty w granicy 0,01) przy `n_ubatch` 64 i 128.

### T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych

![T14: Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](ggml-org--llama.cpp/t14.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`113a9e83ebc0`](https://github.com/ggml-org/llama.cpp/commit/113a9e83ebc0f788f861394437087bf3ca0e019b) SDOT w `ggml_vec_dot_q4_0`, [`c80e2a8f2ade`](https://github.com/ggml-org/llama.cpp/commit/c80e2a8f2adeda202cbffe76ef800f134e51f03f) revert po SIGILL, [`84d9015c4a91`](https://github.com/ggml-org/llama.cpp/commit/84d9015c4a91ab586ba65d5bd31a8482baf46ba1) SDOT z powrotem, [`a07d0fee1f05`](https://github.com/ggml-org/llama.cpp/commit/a07d0fee1f05c5c1dc49948ae1a3293db017275f) i8mm: kafel 2×2 (`nrows = 2`), [`5ab5d5fb256a`](https://github.com/ggml-org/llama.cpp/commit/5ab5d5fb256aa23f8ab4de8463515ea627f43006) i8mm dla q6_K, [`faa0e6979a11`](https://github.com/ggml-org/llama.cpp/commit/faa0e6979a11dcb731e9d778ad42ceaa0302015e) SVE dla q8_0 i q4_0, [`5fac4d57643b`](https://github.com/ggml-org/llama.cpp/commit/5fac4d57643b1de8e9ab746f14d2fc4e319ae0c2) SVE dla dowolnej długości wektora, [`660be5506b15`](https://github.com/ggml-org/llama.cpp/commit/660be5506b15eae512f0df3ae0cc168712555319) dwa strumienie wag w pętli i8mm |
| PR | [#67](https://github.com/ggml-org/llama.cpp/pull/67), [#4966](https://github.com/ggml-org/llama.cpp/pull/4966), [#13519](https://github.com/ggml-org/llama.cpp/pull/13519), [#7433](https://github.com/ggml-org/llama.cpp/pull/7433), [#9290](https://github.com/ggml-org/llama.cpp/pull/9290), [#30846](https://github.com/ggml-org/llama.cpp/pull/30846) |
| unpolar | **wysoka**: A19 ma SDOT i i8mm, ale slice iOS budowany bez `-march` prawdopodobnie kompiluje emulację przez `vmull_s8`; `GGML_CPU_ARM_ARCH` z `dotprod`, wspólnym dla wszystkich dopuszczonych urządzeń, włącza szybkie iloczyny Q8_0 bez zmiany wag (karta O06) |

**Problem.** Iloczyn skalarny int8 na samym NEON wymaga mnożeń rozszerzających (`vmull_s8`) i sumowania par (`vpaddlq_s16`), czyli kilku instrukcji na każde 8 par. ARMv8.2 dodał SDOT (`vdotq_s32`: cztery pary int8 sumowane do każdej 32-bitowej linii w jednej instrukcji), ARMv8.6 dodał SMMLA (i8mm: iloczyn macierzy int8 2×8 i 8×2 do kafla 2×2 int32), a rdzenie serwerowe SVE z wektorami dłuższymi niż 128 bitów.

**Mechanizm.**

1. SDOT: [`113a9e83ebc0`](https://github.com/ggml-org/llama.cpp/commit/113a9e83ebc0f788f861394437087bf3ca0e019b) zastąpił łańcuch `vmull_s8` + `vaddq_s16` w `ggml_vec_dot_q4_0` instrukcją `vdotq_s32` („10% performance boost on ARM”). Tego samego dnia commit wycofano („There are some reports for illegal instruction”) i wprowadzono ponownie w [#67](https://github.com/ggml-org/llama.cpp/pull/67) z komentarzem „assume that vdotq_s32 is always available, if not, should check for __ARM_FEATURE_DOTPROD”. W b12110 większość kerneli NEON, w tym `ggml_vec_dot_q8_0_q8_0`, woła `ggml_vdotq_s32` (68 wywołań w `arch/arm/quants.c`). `ggml-cpu-impl.h` definiuje je jako `vdotq_s32` przy `__ARM_FEATURE_DOTPROD`, a w przeciwnym razie jako `vmull_s8` (dolna i górna połowa), `vpaddlq_s16` i `vaddq_s32`.
2. i8mm ([#4966](https://github.com/ggml-org/llama.cpp/pull/4966)): kernele `vmmlaq_s32` dla q8_0×q8_0, q4_0×q8_0 i q4_1×q8_1. Sygnatura `vec_dot` dostała parametry `bs, bx, by, nrc`, a `type_traits_cpu[].nrows = 2`. Jedno wywołanie liczy kafel 2 wiersze wag × 2 wiersze aktywacji: bloki obu wierszy są przeplatane po 64 bity (`vzip1q_s64`, `vzip2q_s64`), na każdy blok 32 wartości przypadają 4 instrukcje `vmmlaq_s32`, a wynik jest skalowany wektorem `d_x*d_y`. `ggml_compute_forward_mul_mat` korzysta z tego tylko przy parzystych `nr0`, `ne11` i rozmiarach chunków. [#13519](https://github.com/ggml-org/llama.cpp/pull/13519) przeniósł ten schemat na q6_K.
3. SVE ([#7433](https://github.com/ggml-org/llama.cpp/pull/7433), [#9290](https://github.com/ggml-org/llama.cpp/pull/9290)): `svdot_s32` na ładowaniach z predykatami o długości wektora odczytanej w czasie działania (128, 256 albo 512 bitów).
4. Dwa strumienie wag ([#30846](https://github.com/ggml-org/llama.cpp/pull/30846), po b12110): drugi wiersz w dwuwierszowym `vec_dot` to `ir0 + nr0_split` zamiast `ir0 + 1`, więc prefetcher sprzętowy widzi dwa odległe strumienie („performance is enhanced more efficiently when accesses are spread across multiple streams”).

Wszystkie gałęzie wybiera kompilator (`__ARM_FEATURE_DOTPROD`, `__ARM_FEATURE_MATMUL_INT8`, `__ARM_FEATURE_SVE`). O tym, czy dany build w ogóle je zawiera, decydują flagi z [T19](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania).

**Efekt.**

- PR #67: „I observe 10% performance improvement on M1 Pro with 8 threads”.
- PR #4966: „On AWS Graviton3 processors this kernel resulted up to 1.5x improvement for prompt evaluation throughput compared to the default sdot kernel”.
- PR #13519 (Neoverse-N2, Llama-3 8B Q6_K, 64 wątki): „40% ~ 54% S_PP uplift for all batch sizes”; przy B=1 S_PP 78.52 → 109.18 t/s.
- PR #7433 (Graviton3E, Llama-2-7B, decode, NEON → SVE): Q8_0 na 2 wątkach 3.14 → 4.60 t/s (1,46×), na 32 wątkach 24.72 → 26.01 (1,05×).
- PR #30846 (Grace, gemma-4-31B, 2 sekwencje, bez repacku): 4 wątki 3.31 → 4.18 t/s (20,81%), „maximum performance improvement of 23% on the Grace CPU”.

**Koszty i ograniczenia.** Wybór przy kompilacji działa w obie strony: binarka z dotprod pada z SIGILL na rdzeniu bez tej instrukcji (PR #67: „it seems to cause illegal instruction on M1 Air”), a binarka bez niego nie używa SDOT nawet tam, gdzie jest. i8mm wykorzystuje każdy wczytany blok wag tylko dla 2 wierszy aktywacji, więc decode jednego tokenu nic nie zyskuje. Zyski z SVE maleją wraz z liczbą wątków, bo zaczyna ograniczać przepustowość pamięci. Interpretacja: rdzenie Apple udostępniają SME w trybie streaming, ale nie zwykłe SVE, więc kernele SVE nie działają na A19.

**Jak przenieść do innych silników.** Każdy silnik liczący iloczyny int8 na ARM powinien mieć kernel z SDOT, kafel 2×2 z SMMLA dla co najmniej dwóch wierszy aktywacji i zapasową ścieżkę NEON dającą te same sumy. Poziom instrukcji trzeba wybrać przy budowaniu dla każdej platformy albo w czasie działania przez wskaźniki funkcji ustawiane po odczycie cech procesora.

**Przydatność dla unpolar.** Wysoka. A19 ma SDOT i i8mm, ale w b12110 wybór kerneli ARM odbywa się wyłącznie przy kompilacji, a slice iOS z `build-xcframework.sh` dostaje tylko `-DGGML_NATIVE=OFF`, bez `-march` i `-mcpu`. Interpretacja: jeśli Apple clang dla `arm64-apple-ios` domyślnie celuje w bazowy ARMv8.0 (upstream LLVM wybiera `apple-a7`), to `__ARM_FEATURE_DOTPROD` i `__ARM_FEATURE_MATMUL_INT8` są niezdefiniowane. Wtedy każdy iloczyn Q8_0 na CPU używa emulacji przez `vmull_s8`, a Q8_0 ma `nrows = 1`. W unpolar te ścieżki liczą projekcję LM head (jeden wiersz), końcówki ubatchy poniżej 32 tokenów i wszystkie mnożenia, gdyby wyłączyć BLAS (karta O07, [T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)). Kroki:

1. Sprawdzić makra: `xcrun -sdk iphoneos clang -arch arm64 -dM -E - </dev/null | grep ARM_FEATURE` oraz napis `system_info` (`DOTPROD`, `MATMUL_INT8`) w logu `BasalRuntime`.
2. Zbudować slice iOS z `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`. Dotprod mają wszystkie dopuszczone urządzenia, a i8mm wykluczyłby iPady z M1 (założenie karty O06).
3. Zmierzyć na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego b12110. To samo powtórzyć z `GGML_BLAS=OFF`, bo wtedy prefill przechodzi przez te kernele w całości.

### T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora

![T15: Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](ggml-org--llama.cpp/t15.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`0f1a39f34398`](https://github.com/ggml-org/llama.cpp/commit/0f1a39f3439825acf7e3a1663566d410be152170) typy plików Q4_0_4_4, Q4_0_4_8 i Q4_0_8_8 z kernelami Arm, [`1607a5e5b08f`](https://github.com/ggml-org/llama.cpp/commit/1607a5e5b08f4e55f118af3d7de325949d8f1835) repack przy ładowaniu, [`19d8762ab61d`](https://github.com/ggml-org/llama.cpp/commit/19d8762ab61df8286367588a80b9c7db4cb568db) API dodatkowych typów buforów, [`af04481e6b3b`](https://github.com/ggml-org/llama.cpp/commit/af04481e6b3b8dcdf5c1cc7d84bc7ece5658e9ab) extra bufts pomijane przy GPU, [`2776db6c810c`](https://github.com/ggml-org/llama.cpp/commit/2776db6c810cc08b44b68326204a6c6a228ad4ff) revert obsługi tensorów 3D, [`dbb852b549ad`](https://github.com/ggml-org/llama.cpp/commit/dbb852b549adf29609ec53b518f7922a982f14b9) repack Q4_K (i8mm), [`669696e00d60`](https://github.com/ggml-org/llama.cpp/commit/669696e00d60e7ffa0223ee61242318a51f33a79) repack Q8_0 (dotprod i i8mm), [`f20c5907c00c`](https://github.com/ggml-org/llama.cpp/commit/f20c5907c00c1a7edc32209aa97df992152b10b8) repack bez dotprod dla ARMv8.0 |
| PR | [#5780](https://github.com/ggml-org/llama.cpp/pull/5780), [#9921](https://github.com/ggml-org/llama.cpp/pull/9921), [#10446](https://github.com/ggml-org/llama.cpp/pull/10446), [#12498](https://github.com/ggml-org/llama.cpp/pull/12498), [#17233](https://github.com/ggml-org/llama.cpp/pull/17233), [#16739](https://github.com/ggml-org/llama.cpp/pull/16739), [#18096](https://github.com/ggml-org/llama.cpp/pull/18096), [#32142](https://github.com/ggml-org/llama.cpp/pull/32142) |
| unpolar | **brak**: repack przepisuje wagi do pamięci anonimowej (GGUF `pico-t` ma 575 MB przy limicie 130 MB na iOS), a reguły unpolar wykluczają repacking (PERF-08); unpolar ustawia `use_extra_bufts = false` |

**Problem.** Nawet z SDOT i i8mm ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)) bloki Q4_0 i Q8_0 zapisane wiersz po wierszu zmuszają kernel do rozproszonych ładowań, a mikrokernel GEMM potrzebuje bloków kilku wierszy obok siebie.

**Mechanizm.** Przy ładowaniu bufor przepisuje każde 4 (albo 8) wiersze wag w przepleciony blok: `block_q8_0x4` to 4 skale, a po nich kwanty 4 wierszy przeplatane po 4 albo 8 bajtów. `forward_mul_mat` (`repack.cpp`) kwantyzuje aktywacje po 4 wiersze do pasującego układu Q8 (`ggml_quantize_mat_t`), liczy `gemm<>` (4 aktywacje × 4 wiersze wag: SDOT dla 4×4, SMMLA dla 4×8) i `gemv<>` na reszcie `ne11 % 4`; wiersze wag dzielą się na chunki z licznikiem atomowym.

[#5780](https://github.com/ggml-org/llama.cpp/pull/5780) dodał przeplecione typy plików, [#9921](https://github.com/ggml-org/llama.cpp/pull/9921) przepisuje Q4_0 przy ładowaniu, a [#10446](https://github.com/ggml-org/llama.cpp/pull/10446) usunął te typy z formatu pliku i wprowadził API „extra buffer type”. [#12498](https://github.com/ggml-org/llama.cpp/pull/12498) pomija dodatkowe bufory, gdy istnieje GPU. [#18096](https://github.com/ggml-org/llama.cpp/pull/18096) dodał repack Q8_0: w b12110 wariant 4×8 przy i8mm, 4×4 przy dotprod, tylko gdy `ne[1] % 4 == 0`, a oba sprawdzenia działają w czasie kompilacji. [#32142](https://github.com/ggml-org/llama.cpp/pull/32142) dodał w HEAD wersję bez dotprod, wyłączoną na Apple, bo wagi po repacku nie trafią do Accelerate, szybszego tam przy dużych batchach. Pierwszą obsługę tensorów 3D wycofano ([#17233](https://github.com/ggml-org/llama.cpp/pull/17233)).

**Efekt.**

- PR #18096 (M4 Max z i8mm, Q8_0, repack kontra brak repacku, bez Accelerate): lfm2 1.2B pp256 1085.44 wobec 303.67 t/s (3,57×), tg128 1,07×; qwen3 8B pp256 160.03 wobec 43.03 t/s (3,72×), tg128 1,00×. „Repack vs no-repack has the same values” (perplexity).
- PR #32142 (Cortex-A53, Qwen3.5-0.8B Q8_0): prompt 11.84 → 23.98 t/s.

**Koszty i ograniczenia.** Kopia to pamięć anonimowa bez mmap (pamięć i czas ładowania), a wag z bufora repack nie przejmie BLAS ani GPU. Zysk przy decode jest mały albo żaden („Token generation/decode is mixed”).

**Jak przenieść do innych silników.** Silnik CPU, który zniesie drugą kopię wag, powinien przeplatać bloki N wierszy i kwantyzować aktywacje do pasującego układu.

**Przydatność dla unpolar.** Brak. PERF-08 wyklucza repacking, a przeszkoda jest fizyczna: przepleciona kopia wag byłaby brudną pamięcią anonimową, a GGUF `pico-t` waży 575 619 136 bajtów przy limicie piku 130 MB na iOS.

### T16. Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów

![T16: Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów](ggml-org--llama.cpp/t16.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`8406b0924bf3`](https://github.com/ggml-org/llama.cpp/commit/8406b0924bf323f37d536dee8b8165c1f3d9d11d) BLAS znowu dla wag nie-F32, [`c1d7cb28d3fe`](https://github.com/ggml-org/llama.cpp/commit/c1d7cb28d3fed97fbc95fc3c43f0c5e2113e546c) wątki nie wołają `sched_yield` w czasie BLAS, [`780e24a22eb5`](https://github.com/ggml-org/llama.cpp/commit/780e24a22eb595b705cbe8284771e9ceff1c4dd2) równoległa konwersja wag do FP32, [`f578b86b2123`](https://github.com/ggml-org/llama.cpp/commit/f578b86b2123d0f92afbaa98a031df4d4464e582) BLAS jako osobny backend, [`11fd0a6fb756`](https://github.com/ggml-org/llama.cpp/commit/11fd0a6fb756b9d3f387b4901aa1ce8173c03170) mnożenia z podpowiedzią Hadamarda zostają na CPU |
| PR | [#4240](https://github.com/ggml-org/llama.cpp/pull/4240), [#4761](https://github.com/ggml-org/llama.cpp/pull/4761), [#5045](https://github.com/ggml-org/llama.cpp/pull/5045), [#6210](https://github.com/ggml-org/llama.cpp/pull/6210), [#25710](https://github.com/ggml-org/llama.cpp/pull/25710) |
| unpolar | **wysoka**: to dzisiejsza ścieżka prefillu na iOS; każdy MUL_MAT wag w ubatchu od 32 tokenów dekwantyzuje całą macierz Q8_0 do F32 (pozycja „Accelerate scratch” 26,9 MB w ledgerze), więc zmiany tej ścieżki to karty O07 i O12 |

**Problem.** W 2023 roku kernele CPU dla skwantyzowanych mnożeń przegrywały przy dużych batchach z BLAS-em producenta (Accelerate, OpenBLAS). BLAS przyjmuje jednak tylko liczby zmiennoprzecinkowe, więc wagi Q4/Q8 trzeba przed nim zamienić na F32.

**Mechanizm.**

1. Pierwsza wersja siedziała w `ggml.c`: `ggml_compute_forward_mul_mat_use_blas` brał mnożenia z `ne0`, `ne1` i `ne10` ≥ 32. [#4240](https://github.com/ggml-org/llama.cpp/pull/4240) naprawił przypadkowe wyłączenie BLAS-u dla wag nie-F32 („We accidentally disabled BLAS when `src0->type != F32`”).
2. [#4761](https://github.com/ggml-org/llama.cpp/pull/4761): czekające wątki ggml przestały wołać `sched_yield()`, chyba że czekały na MUL_MAT, i usunięto martwy hack `n_tasks = 1` („this actually is doing nothing / the threads are still spinning”).
3. [#5045](https://github.com/ggml-org/llama.cpp/pull/5045): dekwantyzacja wag do F32 przed `cblas_sgemm` dzieli wiersze między wątki, a bufor roboczy mieści całą zdekwantyzowaną macierz.
4. [#6210](https://github.com/ggml-org/llama.cpp/pull/6210): BLAS wyprowadzony z `ggml.c` do osobnego backendu `ggml-blas.cpp`. Operacje, których backend nie przyjmuje, `ggml_backend_sched` liczy na CPU ([T7](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje)). Na macOS BLAS jest domyślnie włączony przez Accelerate.
5. [#25710](https://github.com/ggml-org/llama.cpp/pull/25710): mnożenia z podpowiedzią `GGML_HINT_SRC0_IS_HADAMARD` zostają na szybszej ścieżce CPU.

W b12110 `ggml_backend_blas_device_supports_op` przyjmuje MUL_MAT, gdy oba wejścia są ciągłe, `src1` jest F32, `ne0`, `ne1` i `ne10` ≥ `min_batch = 32` („TODO: find the optimal value”), a typ wag ma `to_float`. `ggml_backend_blas_mul_mat` dekwantyzuje całą macierz wag do `ctx->work_data`. To `std::unique_ptr<char[]>`, który tylko rośnie (`work_data.reset(new char[desired_wsize])`) i żyje tyle co backend. Bez OpenMP każde wywołanie uruchamia `n_threads-1` zadań `std::async` (co najmniej 4096 kolumn na wątek) i czeka na nie, a potem woła jedno `cblas_sgemm` na płaszczyznę 2D. Liczbę wątków ustawia dla OpenBLAS, BLIS, NVPL i MKL, nigdy dla Accelerate. Urządzenie BLAS (typ ACCEL) stoi przed CPU i przyjmuje każdy bufor hosta, więc przejścia CPU ↔ BLAS niczego nie kopiują.

**Efekt.**

- PR #951 (M1 Pro, LLaMA-7B Q4_0, 8 wątków): prompt eval „14.88 ms per token” z BLAS-em wobec „36.02 ms per token” bez niego.
- PR #6210 (bez tabeli): „Threads are no longer spinning while BLAS is running, potentially improving performance, and batch processing is no longer limited to 4 threads when using BLAS”.
- PR #25710 cytuje zgłoszenie #25565 (DeepSeek-V4-Flash, AMD EPYC 9V45, 32 wątki, OpenBLAS, tg128 i pp512): „GGML_BLAS=ON (OpenBLAS) | 7.00 t/s | 23.3 t/s” wobec „**GGML_BLAS=OFF (same source, same flags otherwise)** | **9.33 t/s** | **70.4 t/s**”, przy „~62% of cycles in libgomp spinlocks + kernel scheduler”.
- Żaden commit nie mierzy Accelerate wobec kerneli CPU ggml.

**Koszty i ograniczenia.** Każde mnożenie BLAS-em dekwantyzuje swoją macierz od nowa, bez cache wag F32. Q8_0 → F32 zapisuje 4/1,0625 = 3,76 raza więcej bajtów, niż czyta. Bufor ma rozmiar największej macierzy w F32 i nigdy nie maleje. Graf jest cięty na splity CPU/BLAS wokół każdego takiego mnożenia, a wątki BLAS-u tworzą drugą pulę obok puli ggml (w #25565 to „wojna wątków” OpenBLAS i OpenMP). Aktywacje zostają w F32, więc ta ścieżka jest dokładniejsza niż kwantyzacja aktywacji do Q8_0 ([T1](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)).

**Jak przenieść do innych silników.** BLAS producenta warto wołać tylko powyżej progu liczby wierszy, a dekwantyzację rozdzielić na wątki. Bufor dekwantyzacji powinien mieć stały rozmiar: dekwantyzacja i GEMM w plastrach kolumn wyjścia daje ten sam wynik, bo każda kolumna sumuje pełne K. llama.cpp tego nie zrobił, a gotowe rozwiązanie opisuje raport ExLlamaV3 (T6). Trzeba też pilnować, żeby pule wątków BLAS-u i silnika się nie dublowały.

**Przydatność dla unpolar.** Wysoka, bo to ścieżka prefillu na iOS. Interpretacja: pozycja „Accelerate scratch 26,9 MB” to głównie `work_data` tego backendu, czyli największa macierz Q8_0 modelu w F32, a nie pamięć wewnątrz Accelerate. Kandydatem jest `wqkv` warstw GDN (1024 → 6144 wyjść): 6144 × 1024 × 4 B = 25,2 MB, jeśli FFN nie jest szerszy. To bliskie 26,9 MB z ledgera i wyjaśnia, dlaczego scalanie projekcji ([T48](#t48-scalone-projekcje-przy-konwersji-gguf-qkv-z-bramką-i-beta-z-alfa-w-jednym-gemm)) powiększyłoby ten bufor. Z kodu b12110 wynikają trzy dodatkowe koszty. Po pierwsze, `reset(new ...)` przydziela nowy, większy bufor przed zwolnieniem starego, więc przy każdym wzroście oba istnieją przez chwilę jednocześnie. Po drugie, bufor przydziela libmalloc, więc poprawka `vm_allocate` z [T11](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania) go nie obejmuje. Po trzecie, każde mnożenie BLAS-em w statycznym buildzie bez OpenMP tworzy 3 wątki systemowe przez `std::async` ([T17](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)). Kroki:

1. Karta O07: zbudować wariant z `GGML_BLAS=OFF` i `dotprod` ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych), [T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)) i zmierzyć na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01. Bez BLAS-u aktywacje będą kwantyzowane do Q8_0, więc dryf odczytów to osobny punkt pomiaru.
2. Karta O12: w kopii llama.cpp zmienić `ggml_backend_blas_mul_mat` na dekwantyzację i `cblas_sgemm` w plastrach `ne01` ze stałym buforem (`ldc` równy pełnej szerokości), zwalniać stary bufor przed przydziałem nowego, a konwersję liczyć na puli ggml zamiast `std::async`. Zmierzyć pik przy `n_ubatch` 64 i 128.

### T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza

![T17: Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](ggml-org--llama.cpp/t17.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`b853d456018b`](https://github.com/ggml-org/llama.cpp/commit/b853d456018b10820686362af41b2f2f75f1eec6) wątki przypięte do węzłów NUMA, [`a5735e4426b1`](https://github.com/ggml-org/llama.cpp/commit/a5735e4426b19a3ebd0c653ad8ac01420458ee95) OpenMP zamiast `pthread_create` na każdy graf, [`42c76d135802`](https://github.com/ggml-org/llama.cpp/commit/42c76d1358021ccdbe8ba89109c143dd7ae166df) API `ggml_threadpool` i `llama_attach_threadpool`, [`f0c7b5edf82a`](https://github.com/ggml-org/llama.cpp/commit/f0c7b5edf82aa200656fd88c11ae3a805d7130bf) liczniki bariery w osobnych liniach cache, [`395e286bc9bc`](https://github.com/ggml-org/llama.cpp/commit/395e286bc9bc67f45f01dc951e2a408cca2a6b29) puste węzły bez bariery, [`a94d563ed801`](https://github.com/ggml-org/llama.cpp/commit/a94d563ed801d1da1b8c2432946de07d0231bb3d) trwałe pule we wszystkich narzędziach, [`04b569142da2`](https://github.com/ggml-org/llama.cpp/commit/04b569142da23d91beca090a99098d592d3f3c80) jedna pula dla `-t` i `-tb`, [`3e7344670adf`](https://github.com/ggml-org/llama.cpp/commit/3e7344670adf63ce28527a4d42f2d71eca27c41e) jej revert, [`d3c257a493b3`](https://github.com/ggml-org/llama.cpp/commit/d3c257a493b31cf06a4e724ab4648d6f1a3e5e1e) pauza puli po grafie z wieloma splitami |
| PR | [#1556](https://github.com/ggml-org/llama.cpp/pull/1556), [#7606](https://github.com/ggml-org/llama.cpp/pull/7606), [#8672](https://github.com/ggml-org/llama.cpp/pull/8672), [#9598](https://github.com/ggml-org/llama.cpp/pull/9598), [#17133](https://github.com/ggml-org/llama.cpp/pull/17133), [#27026](https://github.com/ggml-org/llama.cpp/pull/27026), [#27138](https://github.com/ggml-org/llama.cpp/pull/27138), [#27337](https://github.com/ggml-org/llama.cpp/pull/27337), [#32378](https://github.com/ggml-org/llama.cpp/pull/32378) |
| unpolar | **wysoka**: build iOS nie ma OpenMP, więc bez `llama_attach_threadpool` każdy split CPU każdego `llama_decode` tworzy i kończy 3 wątki pthread; trwała pula z pauzą po decode to karta O05 |

**Problem.** Graf liczy się na kilku wątkach, a między węzłami potrzebne są bariery. Tworzenie wątków przy każdym grafie kosztuje, aktywne czekanie (spin) zużywa CPU i energię, a uśpienie na zmiennej warunkowej wydłuża wybudzenie.

**Mechanizm.**

1. [#7606](https://github.com/ggml-org/llama.cpp/pull/7606): region równoległy OpenMP zamiast `pthread_create` i `pthread_join` przy każdym grafie, z wyjątkiem macOS („disable openmp on macos”).
2. [#8672](https://github.com/ggml-org/llama.cpp/pull/8672): API `ggml_threadpool` z trwałymi wątkami, maską CPU, ścisłym rozmieszczeniem, priorytetem i pauzą, plus `llama_attach_threadpool`. Hybrydowe odpytywanie: „poll=0 means no polling, 1 means poll for 128K rounds then wait ... The default value of 50”. Zachowanie bez puli opisuje sam PR: „If a llama_decode is called with a llama_context that doesn't have a threadpool attached, a disposable threadpool is created (same as the current behavior)”.
3. [#9598](https://github.com/ggml-org/llama.cpp/pull/9598): `n_barrier` i `n_barrier_passed` w osobnych liniach cache (`GGML_CACHE_LINE 64`), a ostatni wątek zwalnia resztę jednym `fetch_add`. [#17133](https://github.com/ggml-org/llama.cpp/pull/17133): węzły puste (`VIEW`, `RESHAPE`, `PERMUTE`, `TRANSPOSE`, `NONE`) nie kosztują już bariery.
4. [#27026](https://github.com/ggml-org/llama.cpp/pull/27026): wszystkie narzędzia z `common` same tworzą i podpinają trwałe pule. Próba jednej puli dla `-t` i `-tb` ([#27138](https://github.com/ggml-org/llama.cpp/pull/27138)) została cofnięta ([#27337](https://github.com/ggml-org/llama.cpp/pull/27337)) z komentarzem „each pool needs to match the respective n_threads exactly”.
5. [#32378](https://github.com/ggml-org/llama.cpp/pull/32378) (po b12110): `llama_context::graph_compute` pauzuje podpiętą pulę po grafie z więcej niż jednym splitem, więc wątki nie odpytują w przerwach.
6. Wcześniej [#1556](https://github.com/ggml-org/llama.cpp/pull/1556) dodał rozpoznawanie węzłów NUMA na Linuksie i przypinanie do nich wątków.

W b12110 `ggml_graph_compute` (`ggml-cpu.c`) przy `cplan->threadpool == NULL` buduje jednorazową pulę z `ggml_threadpool_params_default` (poll 50), tworzy `n_threads-1` wątków pthread, liczy graf i łączy je w `ggml_threadpool_free`. Pracownicy czekają w `ggml_graph_compute_poll_for_work` (`1024*128*poll` obrotów `ggml_thread_cpu_relax`, czyli `yield` na aarch64), a potem na zmiennej warunkowej. `GGML_USE_OPENMP` jest ustawiane tylko wtedy, gdy CMake znajdzie OpenMP.

**Efekt.**

- PR #7606 (Xeon 8488, llama-2-7b Q4_0, t/s dla pthread / OpenMP / OpenMP z OMP_PROC_BIND): „6 | 11.07 | 11.24 | 7.11”, „48 | 25.18 | 26.72 | 30.97”.
- PR #8672: „With all the bells and whistles enabled, we generally see a minor improvement vs OMP. Without polling, threadpool runs on par with OMP”.
- PR #9598: „boost the performance by 21% on a 80-core ARM server compared to the no-openmp version, and by 3% compared to the openmp version”.
- PR #17133 (M4 Pro, Qwen3-0.6B Q4_0, 8 wątków): „pp128 | 1889.64 | 1907.99 | 1.01”, „tg64 | 315.90 | 331.45 | 1.05”.
- PR #32378 (MacBook Pro M1, t/s, czas CPU, czas ściany, moc CPU): „LFM3-1.7B Q8_0 | master | 27.0 | 32.8 s | 15.5 s | 6.1 W” wobec „patch | 30.0 | 1.48 s | 13.3 s | 0.7 W”. Dla Qwen3-0.6B przepustowość spadła (96.4 → 82.8 t/s), bo „macOS moved the almost idle main thread to E-core”.
- PR #1556 (2× Xeon E5-2690v1, 7B q4_0, 32 wątki): eval „174.84 ms per token” → „99.25 ms per token”.

**Koszty i ograniczenia.** Odpytywanie kupuje krótsze wybudzenie za czas CPU i energię, a pauza pozwala systemowi przenieść prawie bezczynny wątek na wolniejszy rdzeń. OpenMP „ignores `poll`, and `ggml_threadpool_pause` is a no-op there”. Pule z różną liczbą wątków nie mogą być współdzielone.

**Jak przenieść do innych silników.** Trwała pula tworzona raz na proces, czekanie hybrydowe (krótki spin, potem uśpienie), pauza w przerwach między żądaniami, liczniki bariery w osobnych liniach cache (na Apple linia ma 128 bajtów) i pomijanie barier dla węzłów, które niczego nie liczą.

**Przydatność dla unpolar.** Wysoka. Interpretacja: Apple clang nie dostarcza libomp, więc build iOS używa puli pthread z ggml. Jeśli `BasalRuntime` nie woła `llama_attach_threadpool` (trzeba to sprawdzić), każdy split CPU każdego `llama_decode` tworzy i łączy 3 wątki. Przy BLAS-ie graf ubatcha od 32 tokenów jest pocięty na splity CPU między mnożeniami Accelerate ([T7](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje)), więc decode stanu elementu płaci ten koszt wiele razy, a każde mnożenie BLAS-em dokłada 3 wątki `std::async` ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Pula w stanie bezczynnym nadal odpytuje, co konkuruje z Accelerate o rdzenie. Kroki karty O05:

1. Utworzyć jedną `ggml_threadpool` (4 wątki) przy starcie rozszerzenia, podpiąć przez `llama_attach_threadpool` i pauzować po każdym `llama_decode` (logika z #32378 w kopii b12110).
2. Porównać `poll` 0 i 50 oraz 2, 4 i 6 wątków.
3. Zmierzyć na iPhone Air ms na element w świeżym i rozgrzanym procesie, czas CPU na element i zużycie energii w pętli nasyconej (dziś 30,8 punktu baterii na godzinę, M27e).

### T18. KleidiAI: mikrokernele Arm z wyborem w czasie działania (dotprod, i8mm, SME2)

![T18: KleidiAI: mikrokernele Arm z wyborem w czasie działania (dotprod, i8mm, SME2)](ggml-org--llama.cpp/t18.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`c5d91a74006c`](https://github.com/ggml-org/llama.cpp/commit/c5d91a74006c49376590ef2b67420bc7ce206397) integracja KleidiAI dla Q4_0, [`8c583242adfe`](https://github.com/ggml-org/llama.cpp/commit/8c583242adfe09cbf35e41353aa01fb96da301a0) kernele dla Q8_0 ze skalą na wiersz, [`0cd4f4720b71`](https://github.com/ggml-org/llama.cpp/commit/0cd4f4720b71dd7eb5fb3e3e86ffdd8ec5ac7c9f) kernele SME i NEON równolegle, [`dfeea5200588`](https://github.com/ggml-org/llama.cpp/commit/dfeea520058802ef3528d7a262d3fc4a91268cf9) kernele SVE dla Q8_0 |
| PR | [#11390](https://github.com/ggml-org/llama.cpp/pull/11390), [#16993](https://github.com/ggml-org/llama.cpp/pull/16993), [#20070](https://github.com/ggml-org/llama.cpp/pull/20070), [#30808](https://github.com/ggml-org/llama.cpp/pull/30808) |
| unpolar | **brak**: KleidiAI pakuje wagi do własnej kopii w pamięci anonimowej, czyli to też repack (PERF-08, limit 130 MB), a Q8_0 dostaje jedną skalę na wiersz zamiast skali na blok 32 wartości |

**Problem.** KleidiAI to mikrokernele Arm (dotprod, i8mm, SME2) wybierane w czasie działania, więc jedna binarka używa najlepszej jednostki ([T19](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania)).

**Mechanizm.** [#11390](https://github.com/ggml-org/llama.cpp/pull/11390) dodał `GGML_CPU_KLEIDIAI` (domyślnie wyłączone) z pakowaniem wag Q4_0 przy ładowaniu, [#16993](https://github.com/ggml-org/llama.cpp/pull/16993) dodał Q8_0. W b12110 kod dekwantyzuje każdy wiersz Q8_0 (`d * qs`), bierze maksimum |w| w wierszu i kwantyzuje go od nowa do int8 z jedną skalą (`scale = max_abs / 127`, `lround`, obcięcie do ±127), potem woła `kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon`. Aktywacje: qai8dx, per wiersz, asymetrycznie. Kernel wybiera `ggml_feats_get_arch64_runtime()` (na Apple `sysctlbyname("hw.optional.arm.FEAT_DotProd")` itd., na Linuksie hwcaps): `FEAT_SME2` → SME2, `FEAT_I8MM` → i8mm 4×8, `FEAT_DotProd` → dotprod 1×4, 4×4, 1×8. [#20070](https://github.com/ggml-org/llama.cpp/pull/20070) liczy kernele SME i NEON równolegle (`sme_thread_cap`), a [#30808](https://github.com/ggml-org/llama.cpp/pull/30808) dodał SVE dla Q8_0.

**Efekt.**

- PR #16993 (MacBook M4, Llama-3.2-1B Q8_0, `-ngl 0`, backend CPU bez BLAS-u): KleidiAI z SME na 1 wątku pp512 504.01 t/s, tg128 93.68 t/s; KleidiAI bez SME na 4 wątkach pp512 692.11 t/s; bez KleidiAI na 1 wątku pp512 44.39 t/s, na 4 wątkach 156.83 t/s.
- PR #20070 (M4 Pro, Llama-3.2-1B Q4_0, pp512, bez i z podziałem hybrydowym): 4 wątki 483.73 → 725.07 t/s, 8 wątków 556.80 → 1048.19 t/s.

**Koszty i ograniczenia.** Spakowana kopia wag leży w pamięci anonimowej. Q8_0 traci skale per blok 32 wartości, a #16993 nie podaje perplexity.

**Jak przenieść do innych silników.** Biblioteka mikrokerneli producenta daje SME2 i i8mm bez własnych kerneli, o ile format wag nie traci dokładności.

**Przydatność dla unpolar.** Brak: spakowana kopia to repack zabroniony przez PERF-08 (575 MB wag `pico-t` ponad limit 130 MB), a skala na wiersz zmienia liczby względem Q8_0. Na M4 prefill 1B Q8_0 na jednym wątku z SME2 to 504 wobec 44 t/s, ale porównania z Accelerate (`cblas_sgemm` też używa jednostki macierzowej) nikt nie zmierzył.

### T19. Warianty backendu CPU i wykrywanie cech procesora w czasie działania

![T19: Warianty backendu CPU i wykrywanie cech procesora w czasie działania](ggml-org--llama.cpp/t19.svg)

| | |
| --- | --- |
| Kategoria | `build` |
| Commity | [`6a0f77948472`](https://github.com/ggml-org/llama.cpp/commit/6a0f7794847244fb3b99a983e03137d7e832b585) wykrywanie NEON, i8mm i SVE w czasie działania, [`5931c1f233c6`](https://github.com/ggml-org/llama.cpp/commit/5931c1f233c616083d64e41a228249d58e039aa5) `GGML_BACKEND_DL` i ładowanie backendów z bibliotek, [`3420909dffa5`](https://github.com/ggml-org/llama.cpp/commit/3420909dffa50e70660524797a1e715a717684d2) wybór najlepszego wariantu CPU przez `ggml_backend_score`, [`ef035803eb9d`](https://github.com/ggml-org/llama.cpp/commit/ef035803eb9dbc306ea9a8ff82e30af12b567cf7) warianty Apple (`apple_m1`, `apple_m2_m3`, `apple_m4`), [`24a6734daf69`](https://github.com/ggml-org/llama.cpp/commit/24a6734daf6932ff29ba8c1ff0245c51d76f783e) bez i8mm, gdy maszyna go nie ma, [`7c23f3f0d4b9`](https://github.com/ggml-org/llama.cpp/commit/7c23f3f0d4b9f5d6ea140756eb694b562d5acebb) `-march=native` zamiast `-mcpu=native`, [`9eb9a1331dec`](https://github.com/ggml-org/llama.cpp/commit/9eb9a1331dec83098c858150cd0a8ad9f6d8f46c) jego revert |
| PR | [#9331](https://github.com/ggml-org/llama.cpp/pull/9331), [#10469](https://github.com/ggml-org/llama.cpp/pull/10469), [#10606](https://github.com/ggml-org/llama.cpp/pull/10606), [#14258](https://github.com/ggml-org/llama.cpp/pull/14258), [#15922](https://github.com/ggml-org/llama.cpp/pull/15922), [#16239](https://github.com/ggml-org/llama.cpp/pull/16239), [#17084](https://github.com/ggml-org/llama.cpp/pull/17084) |
| unpolar | **częściowa**: wybór wariantu w czasie działania wymaga bibliotek współdzielonych (`GGML_BACKEND_DL`), niedostępnych w statycznym XCFrameworku rozszerzenia; dla iOS zostaje stały `GGML_CPU_ARM_ARCH` (karta O06) |

**Problem.** Jedna binarka trafia na procesory z różnymi rozszerzeniami. Jeśli kernele są wybierane przez `#if defined(__ARM_FEATURE_*)` albo `__AVX2__`, trzeba wybrać między najmniejszym wspólnym mianownikiem a ryzykiem SIGILL.

**Mechanizm.**

1. [#9331](https://github.com/ggml-org/llama.cpp/pull/9331): `ggml_init_arm_arch_features()` przy `ggml_init` odczytuje cechy procesora: na Linuksie `getauxval(AT_HWCAP/HWCAP2)`, na Apple `sysctlbyname("hw.optional.AdvSIMD")` i `"hw.optional.arm.FEAT_I8MM"`.
2. [#10469](https://github.com/ggml-org/llama.cpp/pull/10469) i [#10606](https://github.com/ggml-org/llama.cpp/pull/10606): backendy można ładować z bibliotek (`ggml_backend_load_all`). Każda biblioteka eksportuje `ggml_backend_score`, a loader próbuje wszystkich `libggml-cpu-*.so` i bierze tę z najwyższym wynikiem („A score of 0 means that the backend cannot be used”).
3. [#14258](https://github.com/ggml-org/llama.cpp/pull/14258): warianty Apple dla `GGML_CPU_ALL_VARIANTS`: `apple_m1` (DOTPROD), `apple_m2_m3` (DOTPROD, MATMUL_INT8), `apple_m4` (DOTPROD, MATMUL_INT8, NOSVE, SME).
4. [#15922](https://github.com/ggml-org/llama.cpp/pull/15922): gdy test przy konfiguracji stwierdzi brak i8mm na maszynie, CMake dodaje `-U__ARM_FEATURE_MATMUL_INT8`. [#16239](https://github.com/ggml-org/llama.cpp/pull/16239) zmienił sondę natywnych cech z `-mcpu=native` na `-march=native`, a [#17084](https://github.com/ggml-org/llama.cpp/pull/17084) cofnął to tego samego dnia bez podania powodu.

W b12110 (`ggml/src/ggml-cpu/CMakeLists.txt`) ARM z `GGML_NATIVE=ON` sonduje `-mcpu=native` i każdą cechę osobno. Z `GGML_CPU_ARM_ARCH` dostaje `-march=<wartość>`. Z `GGML_CPU_ALL_VARIANTS` buduje warianty, co wymaga `GGML_BACKEND_DL`, a to z kolei `BUILD_SHARED_LIBS` (w przeciwnym razie `FATAL_ERROR`). Bez żadnej z tych opcji `ARCH_FLAGS` zawiera tylko `-mfp16-format=ieee`. Wykrywanie w czasie działania (`ggml_feats_get_arch64_runtime`, na Apple `sysctlbyname("hw.optional.arm.FEAT_*")`) zasila już tylko `ggml_backend_cpu_aarch64_score` i KleidiAI ([T18](#t18-kleidiai-mikrokernele-arm-z-wyborem-w-czasie-działania-dotprod-i8mm-sme2)). `ggml_cpu_has_dotprod()` zwraca wartość z czasu kompilacji.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wybór w czasie działania istnieje tylko jako całe warianty backendu ładowane z bibliotek współdzielonych. Statyczny build ma jeden poziom instrukcji na całe życie. Każdy wariant to osobna kopia backendu CPU w paczce.

**Jak przenieść do innych silników.** Dwie drogi: kilka kopii gorących kerneli skompilowanych dla różnych poziomów ISA i wybór przy ładowaniu przez funkcję oceny (jak tu), albo wskaźniki funkcji ustawiane per kernel po odczycie cech procesora (jak w KleidiAI). Druga droga działa też w statycznych binarkach.

**Przydatność dla unpolar.** Częściowa. Sam mechanizm wariantów nie zadziała w statycznym XCFrameworku ładowanym przez rozszerzenie aplikacji. Przenoszą się dwie rzeczy. Po pierwsze, definicje wariantów Apple mówią, które zestawy cech są bezpieczne dla jakich chipów: najsłabsze dopuszczone urządzenie (iPad z M1) ma DOTPROD, ale nie MATMUL_INT8. Po drugie, statyczna droga do kart O06: stały `GGML_CPU_ARM_ARCH` z `dotprod` dla wszystkich urządzeń ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). Wybór i8mm w czasie działania wymagałby dwóch statycznie linkowanych kopii ggml z rozdzielonymi symbolami. To duża zmiana, więc najpierw warto zmierzyć zysk z samego `dotprod`.

### T20. Dynamiczny podział pracy w MUL_MAT na CPU: kafelki pobierane atomowo przez wątki

![T20: Dynamiczny podział pracy w MUL_MAT na CPU: kafelki pobierane atomowo przez wątki](ggml-org--llama.cpp/t20.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`e1b40ac3b948`](https://github.com/ggml-org/llama.cpp/commit/e1b40ac3b94824d761b5e26ea1bc5692706029d9) chunki pobierane przez licznik atomowy, [`65c9b1582451`](https://github.com/ggml-org/llama.cpp/commit/65c9b1582451bc2033101a7459b2263ff57fd407) rozmiar chunka zaokrąglany do parzystej liczby wierszy dla kerneli i8mm (po b12110) |
| PR | [#6915](https://github.com/ggml-org/llama.cpp/pull/6915), [#33541](https://github.com/ggml-org/llama.cpp/pull/33541) |
| unpolar | **częściowa**: działa już w b12110 i pomaga na mieszanych rdzeniach, ale w unpolar obejmuje tylko mnożenia, których nie bierze BLAS (LM head, końcówki ubatchy poniżej 32 tokenów); stanie się ważny, gdy karta O07 przeniesie prefill na CPU |

**Problem.** Przy podziale statycznym każdy wątek dostaje 1/n wierszy, a całość kończy się dopiero z najwolniejszym wątkiem. Na rdzeniach o różnej szybkości albo przy zakłóceniach od systemu wątki kończyły „up to 4000us apart”.

**Mechanizm.** [#6915](https://github.com/ggml-org/llama.cpp/pull/6915) dodał `ggml_compute_forward_mul_mat_one_chunk` i licznik `current_chunk`. W b12110 (`ggml-cpu.c`) wynik dzieli się na kafelki `nchunk0 × nchunk1` po wierszach wag i wierszach aktywacji, o rozmiarze `chunk_size = 16` (64, gdy jeden z wymiarów ma 1 wiersz). Jeśli kafelków jest mniej niż 4 na wątek albo działa NUMA, podział wraca do jednego chunka na wątek wzdłuż większego wymiaru. Wątek `ith` zaczyna od kafelka `ith`, a potem bierze kolejne przez `atomic_fetch_add`. Kafel i8mm 2 × 2 ([T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)) działa tylko w chunku o parzystej liczbie wierszy. Przy podziale na jeden chunk na wątek rozmiar chunka bywał nieparzysty, więc całe mnożenie liczyło się kernelem jednowierszowym; [#33541](https://github.com/ggml-org/llama.cpp/pull/33541) (po b12110) zaokrągla `dr0` i `dr1` w górę do wielokrotności `vec_dot_num_rows`.

**Efekt.** PR #6915 (Ryzen 7600, Windows, bez BLAS-u i llamafile): przed zmianą „PP timings varied between 21.46 to 32.42 t/s. TG was between 11.59 to 12.86 t/s”, po zmianie „PP between 20.83-35.12 t/s and TG between 12.82-13.47 t/s”. Wątki „previously finishing up to 4000us apart ... are now finishing within about 20us of each other”. Tester z dwoma gniazdami NUMA zgłosił „about a 20% speedup in the naive case, but ... a 15% performance regression with numa flags”, stąd powrót do podziału statycznego przy NUMA. PR #33541 (Graviton3E, `mul_mat` Q4_K × F32, K = 3072, bez repacku, 2 i 4 wątki): 1.12x–1.38x w kształtach z nieparzystym chunkiem na wątek, „Shapes where the chunk size is already even ...: 0.97-1.02x”; end-to-end na Graviton4 (Llama-3-8B Q8_0 i Q4_K_M) „All cells are within 0.991-1.004x of master”, bo „With repack on, the weight matmuls do not take the per-thread chunking path”.

**Koszty i ograniczenia.** Jedna operacja atomowa na kafelek. Małe macierze wracają do podziału statycznego.

**Jak przenieść do innych silników.** Wspólny licznik atomowy nad kafelkami stałej wielkości daje prosty work stealing. Rozmiar kafelka warto dobrać tak, żeby było ich co najmniej kilka na wątek.

**Przydatność dla unpolar.** Częściowa. Mechanizm działa już w b12110. W dzisiejszej konfiguracji unpolar obejmuje jednak tylko mnożenia, których nie bierze BLAS ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)): projekcję LM head (jeden wiersz, 40 000 × 1024 wag Q8_0), końcówki ubatchy poniżej 32 tokenów i małe projekcje warstw GDN. Gdyby karta O07 przeniosła prefill z Accelerate na kernele CPU ([T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)), ten podział stanie się główną dźwignią na mieszanych rdzeniach A19. Wtedy w karcie O05 warto porównać 2, 4 i 6 wątków. Poprawka #33541 ma znaczenie tylko w buildzie z i8mm, a tego rozszerzenia nie mają dopuszczone urządzenia z M1, więc wymaga ono wyboru w czasie działania (karta O06). Interpretacja: przy 4 wątkach plan wraca do jednego chunka na wątek tylko dla bardzo małych macierzy, a LM head z jednym wierszem wyjścia i tak liczy się kernelem jednowierszowym (nieparzyste `ne11`), więc zysk dla unpolar byłby mały.

### T21. Operacje poza mnożeniem macierzy na CPU: fuzja RMSNorm, wektorowy expf, cache RoPE i FP16

![T21: Operacje poza mnożeniem macierzy na CPU: fuzja RMSNorm, wektorowy expf, cache RoPE i FP16](ggml-org--llama.cpp/t21.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`c71d608ce7a1`](https://github.com/ggml-org/llama.cpp/commit/c71d608ce7a1584bf5072f197919dd24f3a6163f) cache sin/cos dla RoPE, [`934266c0e0b2`](https://github.com/ggml-org/llama.cpp/commit/934266c0e0b2aa9781fdba2deb112c161ff038a9) wektorowy `expf` dla SiLU i softmax, [`ba2fd11cdf2a`](https://github.com/ggml-org/llama.cpp/commit/ba2fd11cdf2ac70093ec4287e34dcfffa004f171) cache RoPE bez zbędnych aktualizacji, [`f08f20a0e330`](https://github.com/ggml-org/llama.cpp/commit/f08f20a0e330da9530ded3e800dff9fbb05a3288) fuzja RMS_NORM + MUL, [`119f68d7d441`](https://github.com/ggml-org/llama.cpp/commit/119f68d7d441d66bdf8ebd117ca0deee2119fbcc) właściwa konwersja FP32 → FP16 na NEON |
| PR | [#4908](https://github.com/ggml-org/llama.cpp/pull/4908), [#7154](https://github.com/ggml-org/llama.cpp/pull/7154), [#20149](https://github.com/ggml-org/llama.cpp/pull/20149), [#22423](https://github.com/ggml-org/llama.cpp/pull/22423), [#30505](https://github.com/ggml-org/llama.cpp/pull/30505) |
| unpolar | **częściowa**: wszystko działa już w b12110 na samym NEON; przy BLAS-ie biorącym mnożenia normy, RoPE, SiLU i softmax zostają na CPU, a fuzja RMSNorm + MUL to jedyna fuzja CPU, więc kolejne (np. gated RMSNorm w 18 warstwach GDN) trzeba by dopisać |

**Problem.** Gdy mnożenia macierzy przejmie szybszy backend, na CPU zostają operacje elementwise: normy, RoPE, SiLU, softmax i konwersje typów. Każda z nich czyta i zapisuje cały tensor aktywacji, a ich udział w czasie prefillu rośnie.

**Mechanizm.**

1. [#4908](https://github.com/ggml-org/llama.cpp/pull/4908): każdy wątek liczy parę sin/cos raz na parę kolumn, a nie dla każdego wiersza głowy. [#20149](https://github.com/ggml-org/llama.cpp/pull/20149): wątki nie aktualizują cache dla pozycji, które liczą inne wątki.
2. [#7154](https://github.com/ggml-org/llama.cpp/pull/7154): `ggml_v_expf` i `ggml_v_silu` z llamafile (NEON `float32x4_t`, SSE2+FMA, AVX2, AVX512) zastąpiły tablice FP16 `ggml_table_silu_f16` i `ggml_table_exp_f16` po 64K pozycji.
3. [#22423](https://github.com/ggml-org/llama.cpp/pull/22423): `ggml_cpu_try_fuse_ops` w `ggml-cpu.c`. Gdy `ggml_can_fuse(cgraph, node_n, {RMS_NORM, MUL})`, `ggml_compute_forward_rms_norm_mul_fused` zapisuje `norm(x) * w` w jednym przejściu; `GGML_CPU_DISABLE_FUSION` to wyłącza. W b12110 to jedyna fuzja w backendzie CPU.
4. [#30505](https://github.com/ggml-org/llama.cpp/pull/30505): gałąź `__ARM_NEON` w `simd-mappings.h` nigdy nie wybierała `GGML_CPU_COMPUTE_FP32_TO_FP16`, więc konwersja FP32 → FP16 szła przenośną ścieżką na operacjach bitowych. Poprawka dodała też `#error` przeciw niewybranym makrom.

**Efekt.**

- PR #4908 (Ryzen 3700X + RTX 3090, 7B q4_0): tylko CPU pp512 13.33 → 13.28 t/s (bez zmian); z mnożeniami na CUDA, 1 wątek pp512 175.54 → 199.13 t/s (1,13×).
- PR #20149 (Llama-3.2-3B Q4_0): Snapdragon Gen5 prompt 187.85 → 198.40 t/s.
- PR #7154: SOFT_MAX „1.5x faster for SSE2+FMA, 1.9x faster for AVX2+FMA and 2.1x on AVX512”, „worst case rounding error of 2ulp”; brak liczby dla ARM.
- PR #22423 (MacBook Air M2, 1 wątek, `test-backend-ops perf -o RMS_NORM_MUL_ADD`, ne=[1024,512]): „1116.29 us/run ... 14.00 GB/s” → „538.98 us/run ... 28.99 GB/s”.
- PR #30505 (16M elementów): Apple M1 2751.7 → 9811.2 Melem/s (3,6×), ale „It does not make inference faster”: pp512 F16 „+0.13 %”.

**Koszty i ograniczenia.** Każda fuzja na CPU to ręcznie dopasowany wzorzec węzłów. Wektorowy `expf` ma błąd do 2 ulp. Zysk end-to-end z pojedynczej operacji bywa znikomy (#30505).

**Jak przenieść do innych silników.** Pomiar z #4908 pokazuje regułę ogólną: optymalizacje operacji elementwise na CPU zaczynają się opłacać dopiero, gdy mnożenia przejmie szybszy backend, bo wtedy reszta staje się większą częścią czasu. Fuzja normy z mnożeniem przez wagę podwaja przepustowość pamięci przy pojedynczym przejściu.

**Przydatność dla unpolar.** Częściowa. Wszystkie te zmiany są w b12110 i działają na samym NEON, bez dodatkowych flag. W unpolar BLAS przejmuje duże mnożenia ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), więc normy, RoPE, SiLU, softmax i operacje Gated DeltaNet ([T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)) liczą się na CPU w każdej z 24 warstw. To dokładnie sytuacja z #4908. Interpretacja: kolejne fuzje, np. gated RMSNorm z SiLU, która w `qwen35` to trzy osobne węzły w każdej z 18 warstw GDN, dałyby podobny zysk przepustowości jak #22423. Ich udział w czasie elementu trzeba jednak najpierw zmierzyć profilem per op (`GGML_SCHED_DEBUG` albo własny callback `cb_eval`).

### T22. Ścieżki macierzowe x86: Intel AMX i kafelkowany mul_mat dla k-quants

![T22: Ścieżki macierzowe x86: Intel AMX i kafelkowany mul_mat dla k-quants](ggml-org--llama.cpp/t22.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`60ce97c9d809`](https://github.com/ggml-org/llama.cpp/commit/60ce97c9d809f4b040e90b597468b839df5728d0) kernele AMX z prepackingiem wag, [`7cc2d2c88908`](https://github.com/ggml-org/llama.cpp/commit/7cc2d2c88908fc92b97b28acafb82f7d6e425b85) AMX jako dodatkowy typ bufora CPU, [`37a77fb0579b`](https://github.com/ggml-org/llama.cpp/commit/37a77fb0579be9d71e2c73da0553cfd42b7b103a) kwantyzacja aktywacji na wszystkich wątkach, [`d834d44e6436`](https://github.com/ggml-org/llama.cpp/commit/d834d44e643681f7b046a22d357335f6f4ff6107) kafelkowany mul_mat dla k-quants |
| PR | [#8998](https://github.com/ggml-org/llama.cpp/pull/8998), [#10570](https://github.com/ggml-org/llama.cpp/pull/10570), [#24806](https://github.com/ggml-org/llama.cpp/pull/24806), [#27851](https://github.com/ggml-org/llama.cpp/pull/27851) |
| unpolar | **brak**: obie ścieżki działają tylko na x86 (AMX, AVX2 i AVX-512 VNNI), a kafelkowany mul_mat nie obsługuje Q8_0 |

**Problem.** Na x86 ogólne kernele nie używają jednostki macierzowej AMX (Intel od Sapphire Rapids), a kernele k-quants rozpakowują bloki wag w każdym `vec_dot`, czyli raz na wiersz aktywacji.

**Mechanizm.**

1. [#8998](https://github.com/ggml-org/llama.cpp/pull/8998): kernele na kafelkach AMX dla Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K i IQ4_XS, kernel VNNI dla GEMV i prepacking wag w `set_tensor`. [`7cc2d2c88908`](https://github.com/ggml-org/llama.cpp/commit/7cc2d2c88908fc92b97b28acafb82f7d6e425b85) przeniósł AMX do backendu CPU jako dodatkowy typ bufora (to samo API co w [T15](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)). [#24806](https://github.com/ggml-org/llama.cpp/pull/24806) kwantyzuje aktywacje na wszystkich wątkach.
2. Kafelkowany mul_mat ([#27851](https://github.com/ggml-org/llama.cpp/pull/27851), `ggml-cpu/tiled/`): okno 256 wartości K wag jest rozpakowywane do int8 raz na makrokafel 256×256 w buforze wątku („amortizes the unpacking work 256x”), a po kafelku przechodzi mikrokernel int8 16×16 (AVX2 albo AVX512-VNNI). Chunki maleją 256 → 128 → 64, by każdy wątek miał pracę; kopia wag nie jest trwała. W b12110 obsługuje tylko k-quants i i-quants, od 8 wierszy aktywacji.

**Efekt.**

- PR #24806 (Xeon Platinum 8488C, qwen35 0.8B, pp512): Q4_0 820.51 → 924.05 t/s (1,13×), Q4_K_S 732.29 → 1077.29 t/s (1,47×).
- PR #27851 (AMD 9950X3D, 8 wątków): „3-7x performance gain (2x compared to repack)”, „break-even at 32 rows”, „80% of stock performance at pure GEMV”; dla 8192³ q4_K: zwykła ścieżka 1.064 TF, repack 2.474 TF, kafelki 4.973 TF; błąd „5e-04 for max single scalar error, 6e-05 for RMSE”.

**Koszty i ograniczenia.** AMX potrzebuje spakowanej kopii wag, a kafelkowany mul_mat bufora wielkości L2 na wątek i opłaca się od kilkudziesięciu wierszy aktywacji.

**Jak przenieść do innych silników.** Kafelkowany mul_mat daje zysk repacku bez trwałej kopii; autor: „we could expand the approach to ARM ... with minimal code addition”.

**Przydatność dla unpolar.** Brak: obie ścieżki są tylko dla x86. Interpretacja: dla Q8_0 rozpakowanie jest trywialne, a kafelkowanie w rejestrach robi już `tinyBLAS_Q0_ARM` ([T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)).

### T23. Offload na GPU: od cuBLAS przez -ngl do całego grafu i KV cache w VRAM

![T23: Offload na GPU: od cuBLAS przez -ngl do całego grafu i KV cache w VRAM](ggml-org--llama.cpp/t23.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`8944a1329648`](https://github.com/ggml-org/llama.cpp/commit/8944a1329648c57bb7d66851170938230587a52c) cuBLAS dla dużych mnożeń, [`905d87b70aa1`](https://github.com/ggml-org/llama.cpp/commit/905d87b70aa189623d500a28602d7a3a755a4769) `-ngl` i wagi warstw w VRAM, [`254a7a7a5ff4`](https://github.com/ggml-org/llama.cpp/commit/254a7a7a5ff4c874ff8488f1f5cbdd7e9c89d682) wszystkie operacje i KV cache w VRAM |
| PR | [#1044](https://github.com/ggml-org/llama.cpp/pull/1044), [#1412](https://github.com/ggml-org/llama.cpp/pull/1412), [#1827](https://github.com/ggml-org/llama.cpp/pull/1827) |
| unpolar | **częściowa**: Offload całego grafu na GPU działa na Windowsie i Linuksie z backendem CUDA; to najprostsza droga do szybszego prefillu na komputerach z GPU NVIDIA, do sprawdzenia wobec limitu odczytów 0,01. |

**Problem.** Wiosną 2023 llama.cpp liczył wszystko na CPU, a wagi i KV cache leżały w RAM, więc każde mnożenie na GPU wymagało przesłania danych przez PCIe.

**Mechanizm.** Offload przeszedł trzy etapy:

1. [#1044](https://github.com/ggml-org/llama.cpp/pull/1044): `cublasSgemm` wewnątrz `ggml_compute_forward_mul_mat_f32` dla dużych mnożeń. Każde wywołanie robi `cudaMalloc`, kopię wag i aktywacji z hosta, GEMM, kopię wyniku i synchronizację, a resztę grafu liczy CPU.
2. [#1412](https://github.com/ggml-org/llama.cpp/pull/1412): `-ngl N` („number of layers to store in VRAM”) wczytuje wagi N warstw do VRAM, a generowanie liczą kernele `dequantize_mul_mat_vec`.
3. [#1827](https://github.com/ggml-org/llama.cpp/pull/1827): „GPU acceleration for all remaining ggml tensors” i KV cache w VRAM; przy pełnym offloadzie przez magistralę przechodzą tylko logity.

W HEAD `ggml_backend_cuda_device_offload_op` wysyła na GPU także op, którego wagi leżą w RAM, gdy batch ma co najmniej `GGML_OP_OFFLOAD_MIN_BATCH` (domyślnie 32) wierszy.

**Efekt.**

- PR #1044, i9 9900k i RTX 3080, 7B q4_0, sekundy na przebieg perplexity: „cuBLAS 8.92”, „OpenBLAS 22.64”, „No BLAS 26.39”.
- PR #1412: „I can now get 14.53 t/s with a GTX 1070 for 7b which is 16% faster than with the old quantization method”.
- PR #1827, RTX 3090, q4_0, master → PR: PP 7b „452 | 990 | 2.19”, TG 1024 7b „31.08 | 56.34 | 1.81”.

**Koszty i ograniczenia.** Częściowy offload zostawia transfery PCIe na ścieżce krytycznej każdego tokenu. Według PR #1827 na master „the KV cache is still CPU only ... and gets larger as the context fills up”.

**Jak przenieść do innych silników.** Cały graf z attention i KV cache powinien liczyć się na jednym urządzeniu, z którego wychodzą tylko logity, a duże batche opłaca się wysyłać na akcelerator nawet z wagami w RAM hosta.

**Przydatność dla unpolar.** Częściowa. Offload całego grafu na GPU działa na Windowsie i Linuksie z backendem CUDA; to najprostsza droga do szybszego prefillu na komputerach z GPU NVIDIA, do sprawdzenia wobec limitu odczytów 0,01.

### T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów

![T24: MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](ggml-org--llama.cpp/t24.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`11f3ca06b8c6`](https://github.com/ggml-org/llama.cpp/commit/11f3ca06b8c66b0427aab0a472479da22553b472) MMQ na `__dp4a`, [`1f0dabda8d5c`](https://github.com/ggml-org/llama.cpp/commit/1f0dabda8d5c131f9d4632aa41de74317cdd61fb) int8 tensor cores przez PTX `mma`, [`d50f8897a797`](https://github.com/ggml-org/llama.cpp/commit/d50f8897a797a5a03f31228d1b5a7b8130ee1bc2) stream-k, [`9a590c82262d`](https://github.com/ggml-org/llama.cpp/commit/9a590c82262dd518137f85406e65e452fdf2aca3) większe kafelki i `ldmatrix`, [`a818f3028d14`](https://github.com/ggml-org/llama.cpp/commit/a818f3028d1497a51cb2b8eb7d993ad58784940e) MMQ domyślnie zamiast cuBLAS, [`2b5621094ef3`](https://github.com/ggml-org/llama.cpp/commit/2b5621094ef383cdcd8428ef6d22efe5df976532) progi MMVQ → MMQ per GPU i typ |
| PR | [#2160](https://github.com/ggml-org/llama.cpp/pull/2160), [#7676](https://github.com/ggml-org/llama.cpp/pull/7676), [#8018](https://github.com/ggml-org/llama.cpp/pull/8018), [#8062](https://github.com/ggml-org/llama.cpp/pull/8062), [#8075](https://github.com/ggml-org/llama.cpp/pull/8075), [#26079](https://github.com/ggml-org/llama.cpp/pull/26079) |
| unpolar | **częściowa**: MMQ liczy GEMM na int8 na GPU NVIDIA pod Windowsem i Linuksem; unpolar dostaje go z backendem CUDA, a zysk i odczyty dla Q8_0 przy ubatchach 64 i 128 trzeba zmierzyć. |

**Problem.** Prefill na GPU dekwantyzował przy każdym wywołaniu całą macierz wag do bufora FP16/FP32 w VRAM dla cuBLAS.

**Mechanizm.**

1. [#2160](https://github.com/ggml-org/llama.cpp/pull/2160): `mul_mat_q` mnoży kafelki wag i aktywacji q8_1 w shared memory przez `__dp4a`; kwanty i skale osobno, bo struktury bloków „had terrible performance (most likely due to memory bank conflicts)”.
2. [#7676](https://github.com/ggml-org/llama.cpp/pull/7676): int8 tensor cores przez PTX `mma` od Turinga; WMMA nie daje układu danych potrzebnego do nałożenia skal.
3. [#8018](https://github.com/ggml-org/llama.cpp/pull/8018): stream-k: częściowe kafelki liczą kolejne SM-y, osobny kernel scala wyniki. [#8062](https://github.com/ggml-org/llama.cpp/pull/8062) dodał większe kafelki i `ldmatrix`.
4. Od [#8075](https://github.com/ggml-org/llama.cpp/pull/8075) MMQ jest domyślne poza kartami z FP16 tensor cores bez int8 MMQ (V100, RDNA3) i kartami bez `__dp4a` (P100 i starsze). W HEAD `ggml_cuda_mul_mat` sprawdza kolejno few-row MMQ, MMVF, MMF, MMVQ ([T25](#t25-mmvq-mnożenie-macierz-wektor-na-wagach-skwantyzowanych-i-aktywacjach-q8_1)), MMQ, FP8 i cuBLAS; progi MMVQ → MMQ per GPU i typ dał [#26079](https://github.com/ggml-org/llama.cpp/pull/26079), domyślnie 8.

**Efekt.**

- PR #2160, q4_0, prefill, cuBLAS → MMQ: RTX 3090 7b „1042 | 924 | 0.89”, P40 7b „426 | 516 | 1.21”.
- PR #7676, RTX 4090, llama 8B Q8_0, pp4096, cuBLAS → int8 MMQ: ub 64 „1688.32 | 3107.57 | 1.84”, ub 512 „7095.77 | 9458.58 | 1.33”, ub 4096 „8593.86 | 9127.01 | 1.06”.
- PR #8018, RTX 4090, llama 8B Q3_K_S: ub 32 „2615.77 | 2986.33 | 1.14”, ub 1024–2048 bez zmian (0,99–1,01). PR #26079: „measured +23-41% at B=8 on RTX 5090 for Q4_K dense”.

**Koszty i ograniczenia.** Każdy typ i architektura to osobna instancja szablonu. MMQ na `__dp4a` przegrywa z FP16 cuBLAS przy dużych batchach, a stream-k dodaje uruchomienia kerneli.

**Jak przenieść do innych silników.** Nie dekwantyzuj wag do bufora przed GEMM-em: kwantyzuj aktywacje do int8, licz wewnętrzną pętlę na liczbach całkowitych, skale nakładaj w epilogu.

**Przydatność dla unpolar.** Częściowa. MMQ liczy GEMM na int8 na GPU NVIDIA pod Windowsem i Linuksem; unpolar dostaje go z backendem CUDA, a zysk i odczyty dla Q8_0 przy ubatchach 64 i 128 trzeba zmierzyć.

### T25. MMVQ: mnożenie macierz-wektor na wagach skwantyzowanych i aktywacjach q8_1

![T25: MMVQ: mnożenie macierz-wektor na wagach skwantyzowanych i aktywacjach q8_1](ggml-org--llama.cpp/t25.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`924dd22fd3ba`](https://github.com/ggml-org/llama.cpp/commit/924dd22fd3ba93e097f8d19ba5cda919ca2fe2fb) wprowadzenie `mul_mat_vec_q` z `__dp4a` |
| PR | [#2067](https://github.com/ggml-org/llama.cpp/pull/2067) |
| unpolar | **brak**: kernel CUDA dla decode (1–8 tokenów), a unpolar liczy tylko prefill na CPU i Metalu |

**Problem.** Decode jednego tokenu to mnożenie macierz-wektor ograniczone przepustowością pamięci. Pierwsze kernele CUDA (DMMV) dekwantyzowały każdą wagę do float i mnożyły w FP16 lub FP32, czyli płaciły za konwersję każdej wagi przy każdym tokenie.

**Mechanizm.** Od [#2067](https://github.com/ggml-org/llama.cpp/pull/2067) wektor aktywacji jest raz kwantyzowany do q8_1 (`quantize_row_q8_1_cuda`, bloki 32 wartości ze skalą i sumą). Kernel `mul_mat_vec_q` (`mmvq.cu`) przechodzi grupą wątków po wierszu wag, rozpakowuje 4-bitowe lub k-quant dane do 32-bitowych liczb całkowitych i liczy iloczyny instrukcją `__dp4a`, czyli czterema mnożeniami int8 z akumulacją w jednej instrukcji. Skale bloków nakłada w float. W HEAD MMVQ działa, dopóki liczba tokenów `ne11` nie przekroczy `MMVQ_MAX_BATCH_SIZE` = 8 albo progu dla danego typu (`ggml_cuda_should_use_mmvq`). Liczbę warpów i wierszy na blok biorą tabele `mmvq_parameter_table_id` per architektura (GENERIC, PASCAL_DP4A, TURING, GCN, RDNA1–4, GB10, ORIN).

**Efekt.** PR #2067, RTX 3090, tg128, DMMV_F16 → MMVQ: 7b q4_0 „91.06 | 101.39 | 1.11”, 13b „51.88 | 57.95 | 1.12”, 33b „22.83 | 25.71 | 1.13”. Ten sam PR ostrzega, że instrukcje całkowite „have very poor performance on Pascal cards”, dlatego `LLAMA_CUDA_FORCE_DMMV` zostawił starą ścieżkę.

**Koszty i ograniczenia.** `__dp4a` wymaga compute capability ≥ 6.1. Kwantyzacja aktywacji do q8_1 to dodatkowy kernel i dodatkowy błąd zaokrąglenia. PR #26079 zauważa, że MMVQ „re-decodes the weights for every output column”, więc koszt rośnie z liczbą tokenów. Powyżej progu wygrywa MMQ ([T24](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)).

**Jak przenieść do innych silników.** To ten sam wzorzec, którego llama.cpp używa na CPU: aktywacje kwantyzowane do 8 bitów i iloczyny skalarne int8 (`SDOT` i `SMMLA` na ARM, VNNI na x86; [T1](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). Na GPU bez sprzętowego iloczynu int8 (np. Apple) zysk bierze się głównie z jednokrotnego odczytu spakowanych wag i z nakładania skal per blok, a nie z samej instrukcji.

**Przydatność dla unpolar.** Brak. To kernel CUDA dla decode, a unpolar nie generuje tokenów: liczy jeden prefill na element na CPU (iOS) albo Metalu (Mac).

### T26. Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV

![T26: Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV](ggml-org--llama.cpp/t26.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`9b596417af11`](https://github.com/ggml-org/llama.cpp/commit/9b596417af11c9ac44fcae0fcfbc6f3665089083) kwantyzowany KV czytany przez kernele vec, [`864a0b67a6c8`](https://github.com/ggml-org/llama.cpp/commit/864a0b67a6c8f648c43ce8271f9cb2e12dd5df6e) kernel mma zamiast WMMA, [`5fa07c2f93c7`](https://github.com/ggml-org/llama.cpp/commit/5fa07c2f93c73161bf09ef0b23b5d2686f9a073e) pakowanie GQA i asynchroniczne maski, [`2e1c9cd81422`](https://github.com/ggml-org/llama.cpp/commit/2e1c9cd814227c576da56379d79b15d7dfd199b2) uogólniony kernel mma i Volta |
| PR | [#7527](https://github.com/ggml-org/llama.cpp/pull/7527), [#11583](https://github.com/ggml-org/llama.cpp/pull/11583), [#12014](https://github.com/ggml-org/llama.cpp/pull/12014), [#17505](https://github.com/ggml-org/llama.cpp/pull/17505) |
| unpolar | **częściowa**: Kernele FlashAttention działają w backendzie CUDA na Windowsie i Linuksie; obejmują tylko 6 warstw attention, więc zysk przy promptach do ok. 1000 tokenów trzeba zmierzyć. |

**Problem.** `GGML_OP_FLASH_ATTN_EXT` ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)) ma dwa reżimy: decode ogranicza odczyt KV cache, prefill moc tensor cores; dochodzą kwantyzowany KV i GQA.

**Mechanizm.** W HEAD `ggml_cuda_get_best_fattn_kernel` (`fattn.cu`) wybiera kernel:

1. VEC (`fattn-vec.cuh`): jedna kolumna zapytań; K i V czyta wprost jako BF16 albo (od [#7527](https://github.com/ggml-org/llama.cpp/pull/7527)) q4_0…q8_0, iloczyny z K przez `__dp4a`.
2. TILE (`fattn-tile.cu`): bez tensor cores (Pascal i starsze karty AMD).
3. MMA_F16 (`fattn-mma-f16.cuh`): [#11583](https://github.com/ggml-org/llama.cpp/pull/11583) zastąpił WMMA przez PTX `mma` o znanym układzie danych; [#12014](https://github.com/ggml-org/llama.cpp/pull/12014) dodał pakowanie GQA (głowy Q jednej głowy K/V w jednym bloku) i maski przez `cp.async`; [#17505](https://github.com/ggml-org/llama.cpp/pull/17505) zamienił szablony na konfigurację i dodał Voltę.

Na Turingu i nowszych 1–2 tokeny idą do vec (zależnie od generacji, kwantyzacji KV i GQA), reszta do mma. Pracę dzieli stream-k albo split-KV.

**Efekt.**

- PR #7527: „Performance stays mostly the same with a quantized KV cache”; pary typów od „K=f16, V=f16, 16.0 BPV” do „K=q4_0, V=q4_0, 4.75 BPV”.
- PR #12014, RTX 3090, gemma 2B F16 pp16384: ub 64 „3779.50 | 6000.23 | 1.59”, ub 1 „1.06”; binarka „from 465 MiB to 499 MiB”.
- PR #11583, RTX 3090, gemma 2B F16 pp16384, WMMA → mma: ub 512 „8378.34 | 11162.57 | 1.33”, ub 64 „5460.72 | 3931.72 | 0.72”; PR #17505, V100, deepseek2 16B Q4_0, pp512, kontekst 32768: ub 32 „208.08 | 340.50 | 1.64”, ub 256 „227.55 | 408.51 | 1.80”.

**Koszty i ograniczenia.** Każda kombinacja rozmiaru głowy, typów K/V, `ncols1` i `ncols2` to instancja szablonu. Ścieżka mma konwertuje kwantyzowany KV do FP16 w całości przy każdym wywołaniu (`need_f16_K`).

**Jak przenieść do innych silników.** Pakowanie GQA pomaga na każdym GPU, a dekwantyzacja K/V w rejestrach kernela decode pasuje do urządzeń ograniczonych przepustowością pamięci.

**Przydatność dla unpolar.** Częściowa. Kernele FlashAttention działają w backendzie CUDA na Windowsie i Linuksie; obejmują tylko 6 warstw attention, więc zysk przy promptach do ok. 1000 tokenów trzeba zmierzyć.

### T27. CUDA graphs: graf tokenu nagrany raz i odtwarzany, potem dzielony na kawałki

![T27: CUDA graphs: graf tokenu nagrany raz i odtwarzany, potem dzielony na kawałki](ggml-org--llama.cpp/t27.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`bc4bba364fb9`](https://github.com/ggml-org/llama.cpp/commit/bc4bba364fb96d908f2698e908648df5e6f55e02) wprowadzenie CUDA graphs, [`280141e6d476`](https://github.com/ggml-org/llama.cpp/commit/280141e6d4769b1e4424de999437cc72ffac33d6) graf dzielony na kawałki po 512 węzłów |
| PR | [#6766](https://github.com/ggml-org/llama.cpp/pull/6766), [#30804](https://github.com/ggml-org/llama.cpp/pull/30804) |
| unpolar | **brak**: mechanizm CUDA dla decode; unpolar nie generuje tokenów, a jeden prefill na element wykonuje setki kerneli dużych, nie tysiące małych |

**Problem.** Decode jednego tokenu to kilkaset do kilku tysięcy krótkich kerneli, a według zgłoszenia NVIDIA #6763 odstępy między nimi „are actually mostly due to GPU-side launch overheads rather than CPU API calls”.

**Mechanizm.**

1. [#6766](https://github.com/ggml-org/llama.cpp/pull/6766): `ggml_backend_cuda_graph_compute` nagrywa kernele tokenu (`cudaStreamBeginCapture`, tryb `cudaStreamCaptureModeRelaxed`), raz tworzy instancję grafu i odtwarza ją przez `cudaGraphLaunch`. Przy kolejnym tokenie porównuje węzły (op, wskaźniki, `ne`, `nb`) z poprzednimi i łata tylko cel kopii do KV cache (`kernelParams[1]`).
2. [#30804](https://github.com/ggml-org/llama.cpp/pull/30804): graf jest nagrywany w kawałkach po `GGML_CUDA_GRAPH_CHUNK_SIZE` (domyślnie 512) węzłów, „so the GPU can run one chunk while the next is enqueued”; cięcie nigdy nie rozdziela fuzji ani otwartego regionu współbieżnych streamów.

W HEAD grafy są cache'owane per kontekst (klucz: wskaźnik pierwszego węzła) i usuwane po 10 s bez użycia. Limitu batcha nie ma: graphs wyłącza tylko GPU starsze niż Volta, zmienna środowiskowa albo MoE z synchronizacją z hostem.

**Efekt.** Zgłoszenie #6763: llama-2-7b.Q4_K_M na H100-PCIe „goes from **143.35** to **163.83** tokens per second (**14% speedup**)”; „The execution of the graph itself is actually around 40% faster with CUDA graphs. This overall speedup is lower (14%) largely due to overheads associated with creating and launching the graph”. PR #30804: „This provides a 1-2% TG speed-up”.

**Koszty i ograniczenia.** Poprawność zależy od wykrycia każdej zmiany utrwalonej w grafie (wskaźników, kształtów, nawet wymiarów klastra kerneli cuBLAS na sm90), a synchronizacje z hostem w środku grafu blokują nagrywanie.

**Jak przenieść do innych silników.** Gdy topologia grafu tokenu i adresy buforów są stabilne między tokenami ([T9](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami)), sekwencję uruchomień można nagrać raz i odtwarzać, a długie nagranie dzielić na kawałki.

**Przydatność dla unpolar.** Brak: zysk daje decode z krótkimi kernelami, a unpolar nie generuje tokenów; jego prefill to duże mnożenia.

### T28. Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU

![T28: Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU i shared experts](ggml-org--llama.cpp/t28.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`8c988fa41db4`](https://github.com/ggml-org/llama.cpp/commit/8c988fa41db4d9dbc05abfd666c04def1259c645) dopasowywanie wzorców i RMSNorm + MUL, [`077c94d0caf8`](https://github.com/ggml-org/llama.cpp/commit/077c94d0caf87fbd3cf3288dbb5c0fd9670294cf) router MoE w jednym kernelu, [`f77c13b91f4d`](https://github.com/ggml-org/llama.cpp/commit/f77c13b91f4d25754b6a0b857f98a6bc922a0aa7) gate/up z GLU w MMVQ i MMVF, [`4146d6a1a622`](https://github.com/ggml-org/llama.cpp/commit/4146d6a1a6228711a487a1e3e9ddd120f8d027d7) kernel redukcji ekspertów, [`64fe17fbb84f`](https://github.com/ggml-org/llama.cpp/commit/64fe17fbb84f493dbc33e4c13042953c4f5bfaeb) jego revert, [`3466812d1f06`](https://github.com/ggml-org/llama.cpp/commit/3466812d1f06728effe7c0f3c0671117f461672d) redukcja ekspertów na nowo, [`bed0a856606e`](https://github.com/ggml-org/llama.cpp/commit/bed0a856606ee4a24a164066f73d2379447033f5) shared expert w tym samym uruchomieniu MMVQ, [`c49edf0963a7`](https://github.com/ggml-org/llama.cpp/commit/c49edf0963a76d5e78b2a7278c9bd5b71d26c84f) gate/up z GLU w MMQ dla prefillu |
| PR | [#14800](https://github.com/ggml-org/llama.cpp/pull/14800), [#16130](https://github.com/ggml-org/llama.cpp/pull/16130), [#16715](https://github.com/ggml-org/llama.cpp/pull/16715), [#16857](https://github.com/ggml-org/llama.cpp/pull/16857), [#17100](https://github.com/ggml-org/llama.cpp/pull/17100), [#25952](https://github.com/ggml-org/llama.cpp/pull/25952), [#29184](https://github.com/ggml-org/llama.cpp/pull/29184), [#29948](https://github.com/ggml-org/llama.cpp/pull/29948) |
| unpolar | **częściowa**: Fuzje RMSNorm i gate/up działają w backendzie CUDA na Windowsie i Linuksie; unpolar dostaje je bez patcha, ale zysk dla qwen35 0.8B przy batchu 1 nie jest zmierzony. |

**Problem.** Każdy węzeł (RMSNorm, MUL, router MoE, gate, up, GLU) to osobny kernel i tensor pośredni w VRAM, co dominuje przy decode.

**Mechanizm.** `ggml_cuda_try_fuse` (`fusion.cu`) dopasowuje wzorce węzłów niezależnie od batcha, więc topologia grafu jest stała (CUDA graphs).

1. [#14800](https://github.com/ggml-org/llama.cpp/pull/14800): RMS_NORM + MUL (`rms_norm_f32` z `do_multiply`), wyłącznik `GGML_CUDA_DISABLE_FUSION`.
2. [#16130](https://github.com/ggml-org/llama.cpp/pull/16130): router MoE (softmax, top-k, get_rows) w `topk-moe.cu` zamiast 5 lub 9 węzłów.
3. [#16715](https://github.com/ggml-org/llama.cpp/pull/16715): gate i up z GLU w jednym MMVQ ([T25](#t25-mmvq-mnożenie-macierz-wektor-na-wagach-skwantyzowanych-i-aktywacjach-q8_1)) lub MMVF, aktywacja czytana raz.
4. Redukcję ekspertów dodał [#16857](https://github.com/ggml-org/llama.cpp/pull/16857), wycofał [#17100](https://github.com/ggml-org/llama.cpp/pull/17100) 2025-11-08 („causes some weird perplexity behavior which I can't explain”), a [#25952](https://github.com/ggml-org/llama.cpp/pull/25952) przywrócił w innej postaci 2026-09-01.
5. [#29184](https://github.com/ggml-org/llama.cpp/pull/29184): shared expert w tym samym uruchomieniu MMVQ co eksperci routowani (6 węzłów → 1).
6. [#29948](https://github.com/ggml-org/llama.cpp/pull/29948): gate/up + GLU w MMQ dla prefillu ([T24](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)), wiersze up i gate przeplecione po 8.

**Efekt.**

- PR #14800, RTX 3090, llama 7B Q5_K_M: pp512 „4114.28 | 4610.30 | 1.12”, tg128 „1.02”; PR #16130, qwen3moe 30B.A3B Q4_K_M: tg128 „194.63 | 207.75 | 1.07”.
- PR #16715, 6× RTX 4090, qwen3 0.6B F16: tg32 „310.61 | 333.92 | 1.08”; PR #29184, Qwen3.5-35B-A3B-Q8_0, RTX Pro 6000: mb 1 „268.96 | 275.05 | +2.26%”, mb 5 „+5.06%”.
- PR #29948, pp16384, ub 2048: GB10 Llama-3.1-8B IQ4_XS „2933.9 | 3249.0 | +10.7%”, RTX 5090 od „+1.9%” do „+4.7%”.

**Koszty i ograniczenia.** Każda fuzja to ręczny wzorzec z wieloma warunkami; może numerycznie odbiegać od wersji bez fuzji.

**Jak przenieść do innych silników.** Wzorce nie zależą od backendu; przeplot wierszy gate/up pasuje do każdego kafelkowanego GEMM-u.

**Przydatność dla unpolar.** Częściowa. Fuzje RMSNorm i gate/up działają w backendzie CUDA na Windowsie i Linuksie; unpolar dostaje je bez patcha, ale zysk dla qwen35 0.8B przy batchu 1 nie jest zmierzony.

### T29. Nakładanie kerneli na GPU: współbieżne streamy w grafie i Programmatic Dependent Launch

![T29: Nakładanie kerneli na GPU: współbieżne streamy w grafie i Programmatic Dependent Launch](ggml-org--llama.cpp/t29.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`c7af376c298b`](https://github.com/ggml-org/llama.cpp/commit/c7af376c298b7d09c280233548668ba6fcc17deb) współbieżne streamy dla gałęzi Q/K/V, [`e94722822214`](https://github.com/ggml-org/llama.cpp/commit/e947228222147356bc7e64154d3439e142481632) PDL na Hopperze i nowszych, [`241cbd41d21f`](https://github.com/ggml-org/llama.cpp/commit/241cbd41d21fca058c5ce900502e5d6d8d5b041b) FA wyjęte z PDL po race condition |
| PR | [#16991](https://github.com/ggml-org/llama.cpp/pull/16991), [#22522](https://github.com/ggml-org/llama.cpp/pull/22522), [#23825](https://github.com/ggml-org/llama.cpp/pull/23825) |
| unpolar | **brak**: mechanizmy CUDA dla decode, gdzie pojedyncze kernele nie zapełniają GPU; unpolar liczy prefill na CPU i Metalu |

**Problem.** Małe kernele decode nie zapełniają GPU, a kolejny kernel w streamie czeka na koniec poprzedniego, więc część GPU stoi nawet przy CUDA graphs ([T27](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)).

**Mechanizm.**

1. [#16991](https://github.com/ggml-org/llama.cpp/pull/16991): `ggml_backend_cuda_graph_optimize` szuka gałęzi, które nie zapisują nakładającej się pamięci (np. Q, K i V), i wysyła je do osobnych streamów ze zdarzeniami `cudaEvent` (`ggml_cuda_concurrent_event`). Węzły są przeplatane tak, żeby fuzje ([T28](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu)) działały w obrębie streamu. Opcjonalne (`GGML_CUDA_GRAPH_OPT=1`) i tylko z CUDA graphs, także w HEAD.
2. [#22522](https://github.com/ggml-org/llama.cpp/pull/22522): Programmatic Dependent Launch. Kernele startują przez `ggml_cuda_kernel_launch` z `cudaLaunchAttributeProgrammaticStreamSerialization`; bariera `GGML_CUDA_PDL_SYNC` stoi przed pierwszym odczytem wejścia, a sygnał `GGML_CUDA_PDL_LC` pozwala ruszyć następnemu, więc prolog kolejnego kernela nakłada się na koniec poprzedniego. Domyślnie od compute capability 9.0 (Hopper i nowsze); Ada wypadła po regresji.
3. [#23825](https://github.com/ggml-org/llama.cpp/pull/23825): kernele FA wyjęte z PDL po race condition na DGX Spark, kosztem „~0.2% perf loss”.

**Efekt.**

- PR #16991, tg128: RTX 5090 qwen3moe 30B.A3B Q4_K_M „306.84 | 334.19 | 1.09”, gpt-oss 20B MXFP4 „1.06”, llama 8B Q8_0 „1.05”; pp512 „1.00” wszędzie.
- PR #22522, RTX PRO 6000, tg128: gpt-oss 20B MXFP4 „332.05 | 376.31 | 1.13”, llama 3B Q4_K_M „405.95 | 437.33 | 1.08”, llama 70B Q4_K_M „29.85 | 29.98 | 1.00”; pp512 0,98–1,01. „The benefits of both are additive (PDL + CG > CG > PDL)”.

**Koszty i ograniczenia.** Oba pomagają tylko przy decode, a bariery PDL trzeba stawiać ręcznie: zbyt późna synchronizacja to cichy race condition („no tooling like memcheck”).

**Jak przenieść do innych silników.** Niezależne małe kernele decode warto uruchamiać równolegle (na Metalu: współbieżne dispatche w jednym enkoderze, [T52](#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)).

**Przydatność dla unpolar.** Brak: to mechanizmy CUDA dla decode, którego unpolar nie wykonuje.

### T30. Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism

![T30: Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism](ggml-org--llama.cpp/t30.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`17366df842e3`](https://github.com/ggml-org/llama.cpp/commit/17366df842e358768c0df7024484fffecfc7865b) mnożenia dzielone po wierszach między GPU, [`f30ea47a87ed`](https://github.com/ggml-org/llama.cpp/commit/f30ea47a87ed4446ad55adb265755dc9102956a2) pipeline parallelism i ubatche, [`d6f3030047f8`](https://github.com/ggml-org/llama.cpp/commit/d6f3030047f85a98b009189e76f441fe818ea44d) tensor parallelism przez meta backend, [`f3c3e0e9a087`](https://github.com/ggml-org/llama.cpp/commit/f3c3e0e9a087835639733485b8900b195ba4ca47) własny kernel AllReduce bez NCCL, [`74976e1aefd8`](https://github.com/ggml-org/llama.cpp/commit/74976e1aefd8d64845ae5510674b36079c855c0c) usunięcie `-sm row`, [`71efc559a00b`](https://github.com/ggml-org/llama.cpp/commit/71efc559a00b236851f6ba00a629d776f2416d2b) tensor parallelism między węzłami przez NCCL |
| PR | [#1703](https://github.com/ggml-org/llama.cpp/pull/1703), [#6017](https://github.com/ggml-org/llama.cpp/pull/6017), [#19378](https://github.com/ggml-org/llama.cpp/pull/19378), [#22299](https://github.com/ggml-org/llama.cpp/pull/22299), [#24216](https://github.com/ggml-org/llama.cpp/pull/24216), [#28967](https://github.com/ggml-org/llama.cpp/pull/28967) |
| unpolar | **brak**: unpolar liczy na jednym urządzeniu; z tej linii pochodzi tylko podział batcha na ubatche (`n_ubatch`), który unpolar stroi |

**Problem.** Model większy niż VRAM karty trzeba rozłożyć na kilka GPU liczących naraz, a nie po kolei.

**Mechanizm.**

1. [#1703](https://github.com/ggml-org/llama.cpp/pull/1703) (`-sm row`): główne GPU liczy wszystko poza mnożeniami, dzielonymi po wierszach; [#24216](https://github.com/ggml-org/llama.cpp/pull/24216) usunął ten tryb z CUDA.
2. [#6017](https://github.com/ggml-org/llama.cpp/pull/6017): pipeline parallelism dla `-sm layer`. `llama_decode` dzieli batch na ubatche (`n_ubatch`, `-ub`, domyślnie 512) i działa asynchronicznie, a `ggml_backend_sched` trzyma `GGML_SCHED_MAX_COPIES` (4) kopie wejść każdego fragmentu grafu i synchronizuje je zdarzeniami. Interpretacja: GPU liczą więc różne ubatche naraz.
3. [#19378](https://github.com/ggml-org/llama.cpp/pull/19378): `-sm tensor` przez meta backend (`ggml-backend-meta.cpp`), który sam wyprowadza podział z grafu i „only schedules a synchronization at the necessary points”, a `-sm row` „required a synchronization after every single operation”. AllReduce: NCCL/RCCL albo kernel `allreduce.cu` ([#22299](https://github.com/ggml-org/llama.cpp/pull/22299)), a [#28967](https://github.com/ggml-org/llama.cpp/pull/28967) objął inne maszyny przez RPC ([T66](#t66-backend-rpc-zdalny-offload-przez-tcp-i-rdma-oraz-tensor-parallelism-między-serwerami)).

**Efekt.**

- PR #6017 (8× A100): „7B F16 pp 2048 improved from 7113 t/s to 22931 t/s with 8 GPUs”.
- PR #19378, 2× RTX 4090, `-sm layer` → `-sm tensor`: gemma4 31B Q8_0 tg128 „26.74 | 40.98 | 1.53”; ale gemma4 26B A4B Q4_0 pp512 „8682.29 | 3428.43 | 0.39”. PR #22299, 2× RTX 5090 (Windows): llama 70B Q4_K_M tg128 z „34.85” do „55.94” („+60.5%”); llama 3B Q8_0 pp512 „-41.1%”.
- PR #28967, DGX Spark, Qwen3.8-27B Q4_K_M, dwa węzły zamiast jednego: NCCL pp512 „1.59x”, tg128 „1.81x”.

**Koszty i ograniczenia.** Pipelining nie przyspiesza pojedynczego strumienia decode, a tensor parallelism przegrywa przy prefillu małych modeli i MoE.

**Jak przenieść do innych silników.** Meta backend nie zależy od CUDA, a pipelining ubatchy pasuje też do par CPU + akcelerator.

**Przydatność dla unpolar.** Brak: unpolar liczy na jednym urządzeniu i stroi tylko `n_ubatch` z PR #6017.

### T31. Jedno źródło CUDA dla HIP/ROCm i MUSA: makra producentów i strojenie per architektura

![T31: Jedno źródło CUDA dla HIP/ROCm i MUSA: makra producentów i strojenie per architektura](ggml-org--llama.cpp/t31.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`6bbc598a6325`](https://github.com/ggml-org/llama.cpp/commit/6bbc598a632560cb45dd2c51ad403bda8723b629) port HIP/ROCm przez makra, [`e54c35e4fb57`](https://github.com/ggml-org/llama.cpp/commit/e54c35e4fb5777c76316a50671640e6e144c9538) port MUSA tą samą metodą, [`becade5de776`](https://github.com/ggml-org/llama.cpp/commit/becade5de77674696539163dfbaf5c041a1a8e97) FA przez rocWMMA, [`66906cd82a4a`](https://github.com/ggml-org/llama.cpp/commit/66906cd82a4a1fd10151707cee3f66cb61fc4055) MMQ na MFMA dla CDNA3, [`fa72aeccb239`](https://github.com/ggml-org/llama.cpp/commit/fa72aeccb23947074c12b5fec25f5b6ced28cbfe) usunięcie FA rocWMMA |
| PR | [#1087](https://github.com/ggml-org/llama.cpp/pull/1087), [#8383](https://github.com/ggml-org/llama.cpp/pull/8383), [#12032](https://github.com/ggml-org/llama.cpp/pull/12032), [#14624](https://github.com/ggml-org/llama.cpp/pull/14624), [#26046](https://github.com/ggml-org/llama.cpp/pull/26046) |
| unpolar | **częściowa**: To droga do GPU AMD (HIP/ROCm) na Windowsie i Linuksie z tego samego kodu co CUDA; prefill i odczyty Q8_0 na takim GPU trzeba zmierzyć. |

**Problem.** Osobne kernele dla NVIDIA, AMD i Moore Threads potroiłyby pracę małego zespołu, a większość kodu CUDA różni się od HIP i MUSA tylko nazwami funkcji API.

**Mechanizm.** [#1087](https://github.com/ggml-org/llama.cpp/pull/1087) przyjął zasadę „I just define all the `cudaXxx` functions to `hipXxx`”: cuBLAS zastąpił hipBLAS, a `__dp4a` na AMD dostał zamiennik przez `__builtin_amdgcn_sdot4` i `__builtin_amdgcn_sudot4`. [#8383](https://github.com/ggml-org/llama.cpp/pull/8383) dodał tak samo Moore Threads MUSA. W HEAD `ggml/src/ggml-hip` i `ggml/src/ggml-musa` zawierają prawie tylko CMake i kompilują `ggml-cuda/*.cu`, a API mapują nagłówki `vendors/{cuda,hip,musa}.h`. Architektury wszystkich producentów dzielą jedną przestrzeń liczb (`GGML_CUDA_CC_OFFSET_AMD`, `GGML_CUDA_CC_OFFSET_MTHREADS`), więc każda heurystyka to porównanie `cc`. `mma.cuh` mapuje kafelki na mma NVIDIA, MFMA (CDNA) albo WMMA (RDNA3/4), a konfiguracje MMQ są w nagłówkach per rodzina. [#14624](https://github.com/ggml-org/llama.cpp/pull/14624) (zespół AMD) dodał MMQ na MFMA tylko dla CDNA3, bo gdzie indziej „fails to outperform blas in all cases”. FA przez rocWMMA z [#12032](https://github.com/ggml-org/llama.cpp/pull/12032) usunięto w [#26046](https://github.com/ggml-org/llama.cpp/pull/26046): „all relevant AMD hardware can use the better kernel in `fattn-mma-f16.cuh`”.

**Efekt.** Commity i PR nie podają pomiarów, które dałoby się zacytować.

**Koszty i ograniczenia.** Każda stała strojona pod NVIDIA wymaga audytu na AMD: PR #14624 usunął zaszyty `WARP_SIZE`, bo AMD ma wavefront 64. Na CDNA3 rocBLAS „performs very poorly”, a gfx900 zostaje przy hipBLAS dla gęstego prefillu. Flagi fast-math na HIP włączano i wycofywano kilka razy.

**Jak przenieść do innych silników.** Jedno źródło kerneli, cienka warstwa makr producenta i liczba opisująca możliwości urządzenia pozwalają małemu zespołowi obsłużyć trzech producentów GPU.

**Przydatność dla unpolar.** Częściowa. To droga do GPU AMD (HIP/ROCm) na Windowsie i Linuksie z tego samego kodu co CUDA; prefill i odczyty Q8_0 na takim GPU trzeba zmierzyć.

### T32. Pula VRAM na pamięci wirtualnej (VMM) dla buforów tymczasowych

![T32: Pula VRAM na pamięci wirtualnej (VMM) dla buforów tymczasowych](ggml-org--llama.cpp/t32.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`d6069051de71`](https://github.com/ggml-org/llama.cpp/commit/d6069051de7165a4e06662c89257f5d2905bb156) pula `cudaMallocAsync`, [`48ade94538fa`](https://github.com/ggml-org/llama.cpp/commit/48ade94538fa509465d71023e49d07aab0ec8cd5) jej revert, [`5bf3953d7e98`](https://github.com/ggml-org/llama.cpp/commit/5bf3953d7e9831ea22b0bc017ce97409b801ccf1) pula VMM |
| PR | [#3903](https://github.com/ggml-org/llama.cpp/pull/3903), [#3944](https://github.com/ggml-org/llama.cpp/pull/3944), [#4606](https://github.com/ggml-org/llama.cpp/pull/4606) |
| unpolar | **brak**: dotyczy VRAM w CUDA; na CPU podobną rolę gra planowanie bufora obliczeń w [T6](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów) |

**Problem.** Kernele CUDA potrzebują buforów tymczasowych zależnych od kształtu: aktywacji q8_1 dla MMQ i MMVQ, wyników częściowych FA, list identyfikatorów ekspertów MoE. Osobne `cudaMalloc` przy każdym wywołaniu są drogie, a pula z listą wolnych bloków się fragmentuje.

**Mechanizm.** [#3903](https://github.com/ggml-org/llama.cpp/pull/3903) zastąpił własną pulę pulą `cudaMallocAsync` porządkowaną przez stream, ale po trzech dniach [#3944](https://github.com/ggml-org/llama.cpp/pull/3944) ją wycofał (PR nie podaje powodu). [#4606](https://github.com/ggml-org/llama.cpp/pull/4606): „Reserves a large amount of contiguous virtual memory space, and maps new allocations into it when the pool needs to grow. In this way, no memory is wasted. The pool is effectively a stack now, so all deallocations must be done in reverse order of the allocations”. W HEAD `ggml_cuda_pool_vmm` rezerwuje `CUDA_POOL_VMM_MAX_SIZE` (32 GB) przestrzeni adresowej przez `cuMemAddressReserve` i mapuje fizyczne fragmenty przy wzroście. `ggml_cuda_pool_leg` (lista buforów best-fit) zostaje jako zapas. Na HIP VMM jest domyślnie wyłączone (`GGML_HIP_NO_VMM`), bo „it dosent work in some configurations”.

**Efekt.** PR #4606, 7B Q4_0, `-ngl 30`, prompty od 8 do 512 tokenów: „the pool size dropped from 710 MB to 460 MB”.

**Koszty i ograniczenia.** Zwalnianie tylko w kolejności odwrotnej do przydziału (stos). Obsługa VMM różni się między sterownikami, stąd osobne ustawienie dla HIP.

**Jak przenieść do innych silników.** Każdy backend z buforami tymczasowymi per operacja (sterty Metal, Vulkan, CPU) może zarezerwować jeden zakres adresów i dokładać strony na żądanie. Wtedy pamięć tymczasowa się nie fragmentuje, a jej rozmiar odpowiada faktycznemu szczytowi zamiast sumie największych przydziałów.

**Przydatność dla unpolar.** Brak. To mechanizm VRAM w CUDA. Na CPU pamięć tymczasową planuje alokator grafu ([T6](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)), a bufor BLAS-u ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)) ma własną, prostszą politykę.

### T33. FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV

![T33: FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV](ggml-org--llama.cpp/t33.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`9c67c2773d4b`](https://github.com/ggml-org/llama.cpp/commit/9c67c2773d4b706cf71d70ecf4aa180b62501960) op `GGML_OP_FLASH_ATTN_EXT`, [`ec68e84c3232`](https://github.com/ggml-org/llama.cpp/commit/ec68e84c32325a3417fbcd2e60d4bda6adb4e4bc) rozgłaszanie maski, [`e81b8e4b7f5a`](https://github.com/ggml-org/llama.cpp/commit/e81b8e4b7f5ab870836fad26d154a7507b341b36) FA domyślnie `AUTO`, [`dcca0d3ab840`](https://github.com/ggml-org/llama.cpp/commit/dcca0d3ab840ebe9b2ccd4719033d408eeb758d7) dynamiczne chunki na CPU, [`bcb43163aed6`](https://github.com/ggml-org/llama.cpp/commit/bcb43163aed6a8986cf3d66e90848c9c258d4936) kafelkowany FA dla prefillu, [`9f682fb64076`](https://github.com/ggml-org/llama.cpp/commit/9f682fb640765ff79ee13a7a00cdbaa15c1ed07a) podział KV między wątki przy decode, [`684b36101c9e`](https://github.com/ggml-org/llama.cpp/commit/684b36101c9eeb7e89c9e602f9ded05f1353a0c6) mikrokernel `simd_gemm`, [`2ed3c1abbb8e`](https://github.com/ggml-org/llama.cpp/commit/2ed3c1abbb8e155226b0b2cbeb9e9efad77fbb02) maski F16, [`eeae28b67e94`](https://github.com/ggml-org/llama.cpp/commit/eeae28b67e94cbce01f016576803509dbad11d09) szybsza konwersja V z F16, [`ab4a77b9ad21`](https://github.com/ggml-org/llama.cpp/commit/ab4a77b9ad2198e4d1cf9359e3218660937e969a) kafel 4×4 na AArch64 z Linuksem |
| PR | [#5021](https://github.com/ggml-org/llama.cpp/pull/5021), [#14435](https://github.com/ggml-org/llama.cpp/pull/14435), [#15434](https://github.com/ggml-org/llama.cpp/pull/15434), [#16829](https://github.com/ggml-org/llama.cpp/pull/16829), [#19012](https://github.com/ggml-org/llama.cpp/pull/19012), [#19209](https://github.com/ggml-org/llama.cpp/pull/19209), [#19422](https://github.com/ggml-org/llama.cpp/pull/19422), [#25370](https://github.com/ggml-org/llama.cpp/pull/25370), [#26947](https://github.com/ggml-org/llama.cpp/pull/26947), [#32128](https://github.com/ggml-org/llama.cpp/pull/32128) |
| unpolar | **częściowa**: w b12110 sześć warstw attention `qwen35` liczy już FA na CPU, co usuwa macierz KQ z bufora obliczeń; zmierzone zyski czasu pojawiają się dopiero przy kontekście od 1024 tokenów, a kwantyzowany KV traci kafelki |

**Problem.** Attention złożona z ogólnych operacji (mnożenie QKᵀ, softmax z maską, mnożenie przez V, permutacja, kopia) materializuje macierz wyników n_kv × n_tokens × głowy w buforze obliczeń i czyta ją kilka razy.

**Mechanizm.**

1. [#5021](https://github.com/ggml-org/llama.cpp/pull/5021): jeden op `GGML_OP_FLASH_ATTN_EXT` zamiast łańcucha `mul_mat → soft_max_ext → mul_mat → permute → cont`. Referencja na CPU („CPU implementation (slow, just for testing)”) liczy online softmax po jednym wierszu zapytania i głowie, pomija pozycje maski `-INF` i trzyma V bez transpozycji. Maska KQ jest w F16 i dopełniona (`GGML_KQ_MASK_PAD`). Od początku były też kernele CUDA i Metal ([T26](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv), [T54](#t54-flashattention-na-metalu-pomijanie-zamaskowanych-bloków-i-strojenie-fa-vec-dla-rodzin-gpu-apple)) oraz flaga `-fa`.
2. [#14435](https://github.com/ggml-org/llama.cpp/pull/14435): rozgłaszanie maski po wymiarach 2 i 3, potrzebne dla osobnych strumieni KV ([T37](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode)). [#15434](https://github.com/ggml-org/llama.cpp/pull/15434): domyślne `flash_attn_type = AUTO`; sonda przy rezerwacji wyłącza FA, jeśli węzeł FA trafi na inne urządzenie niż jego warstwa („FlashAttention is I think by now mature enough where it is the better choice for most combinations”). Ten wzorzec sondy przejęły później Gated DeltaNet i `kv_rows`. [#25370](https://github.com/ggml-org/llama.cpp/pull/25370): wszystkie maski KQ w F16 przy FA.
3. Kernele CPU: [#16829](https://github.com/ggml-org/llama.cpp/pull/16829) dzieli pracę na `n_threads * 4` chunki pobierane dynamicznie. [#19012](https://github.com/ggml-org/llama.cpp/pull/19012) dodał kafelkowany FA dla prefillu (kafel Q × kafel KV, online softmax, pomijanie w pełni zamaskowanych kafli). [#19209](https://github.com/ggml-org/llama.cpp/pull/19209) przy decode dzieli długość KV między wątki (flash-decoding: częściowe maksimum, suma i VKQ na chunk, potem redukcja). [#19422](https://github.com/ggml-org/llama.cpp/pull/19422) dodał mikrokernel `simd_gemm` (F32, bloki rejestrów; na ARM RM=4) dla QKᵀ i PV, kafle 64×64 i konwersję kafla K/V do F32. [#26947](https://github.com/ggml-org/llama.cpp/pull/26947) przyspieszył konwersję wierszy V z F16 na x86 (na ARM w b12110 to pętla po elementach). [#32128](https://github.com/ggml-org/llama.cpp/pull/32128) (po b12110) poprawił warunek `__ARM_NEON__` → `__ARM_NEON`, żeby kafel 4×4 działał na AArch64 z Linuksem.

W b12110 `ggml_compute_forward_flash_attn_ext_f16` wybiera: ścieżkę z podziałem KV dla jednego wiersza zapytania, K/V w F32 lub F16 i co najmniej 512 wierszy KV; w przeciwnym razie chunki po 4 na wątek, a w chunku kernel kafelkowy, jeśli Q jest F32, K i V mają ten sam typ F32 lub F16, zapytań jest co najmniej `GGML_FA_TILE_Q` (64) i `DV` dzieli się przez szerokość wektora; inaczej kernel wektorowy `one_chunk`.

**Efekt.**

- PR #16829 (Snapdragon Gen5, Llama-3.2 3B Q4_0, „most Ops but FA are disabled”): prompt 793.61 → 948.60 t/s, eval 126.24 → 131.93 t/s.
- PR #19012 (EPYC, 64 rdzenie, llama 8B Q4_K_M): pp512 201.83 → 199.66 (0,99×), przy kontekście 4096 57.76 → 130.85 (2,27×), przy 16384 14.24 → 62.50 (4,39×); „TODO: perf tuning on ARM”.
- PR #19422 (EPYC): pp512 przy kontekście 1024 170.39 → 182.02 (1,07×), przy 16384 56.15 → 79.88 (1,42×).
- PR #19209: „>2x speed-ups as context size grows” (tylko wykres).
- PR #32128 (Arduino UNO Q, Cortex-A53): „Measured a 7/8% improvement”.

**Koszty i ograniczenia.** Kafelkowany FA konwertuje kafle K/V z F16 do F32, co kosztuje pracę i bufor na wątek. Zysk rośnie z długością kontekstu i przy krótkim jest bliski zeru. Kwantyzowany KV cache nie dostaje ani kafli, ani podziału KV, bo obie ścieżki wymagają K/V w F32 lub F16.

**Jak przenieść do innych silników.** Jeden op attention z online softmax usuwa macierz wyników z pamięci na każdym backendzie. Na CPU warto kafelkować Q i KV, liczyć je mikrokernelem GEMM w rejestrach, pomijać w pełni zamaskowane kafle i przy pojedynczym zapytaniu dzielić KV między wątki.

**Przydatność dla unpolar.** Częściowa. Na urządzeniu z samym CPU `AUTO` włącza FA, więc w b12110 sześć warstw attention `qwen35` liczy FA na CPU, z listą wierszy z [T41](#t41-flash_attn_ext_rows-lista-wierszy-kv-dla-zunifikowanego-cache-wielu-sekwencji). Przy ubatchach 64 i 128 działa ścieżka kafelkowa. Interpretacja: FA jest powodem, dla którego bufor obliczeń nie trzyma macierzy KQ (1024 × n_ubatch × liczba głów × 4 B na warstwę), a przy promptach do ok. 1000 tokenów zmierzone zyski czasu prawie nie występują. Ważna zależność dla karty O11: kwantyzacja KV ([T35](#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8)) przeniosłaby te 6 warstw na wolniejszy kernel `one_chunk`. Kroki:

1. W profilu per op (karta O08) zmierzyć udział FA w czasie elementu.
2. Przy pomiarze kwantyzowanego KV dla karty O11 mierzyć ms na element, a nie tylko pik pamięci.

### T34. API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ

![T34: API batch i komórki KV z seq_id: parallel decoding na wspólnym cache z maską KQ](ggml-org--llama.cpp/t34.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`ec893798b7a2`](https://github.com/ggml-org/llama.cpp/commit/ec893798b7a2a803466cc8f063051499ec3d96f7) `llama_batch`, `llama_decode`, komórki KV z pozycją i zbiorem `seq_id`, własna maska KQ, [`81713121ee56`](https://github.com/ggml-org/llama.cpp/commit/81713121ee56755ba4a147d1a1e3fa248ec31a66) indeksy zajętych komórek i pozycji sekwencji, [`4c9fdfbe1580`](https://github.com/ggml-org/llama.cpp/commit/4c9fdfbe1580a66fd7d77c77418ce2c606a29fdd) `llama_batch_allocr` i nowy podział na ubatche, [`379ac6673b5c`](https://github.com/ggml-org/llama.cpp/commit/379ac6673b5cd75c7b4e07d1521c50f1e093878c) komórki współdzielone bez kopii w `apply_ubatch`, [`21fa9c043f0e`](https://github.com/ggml-org/llama.cpp/commit/21fa9c043f0e4f574b36cd06cff4b4bce64ec76f) `seq_rm` po indeksie pozycji (po b12110) |
| PR | [#3228](https://github.com/ggml-org/llama.cpp/pull/3228), [#13808](https://github.com/ggml-org/llama.cpp/pull/13808), [#14217](https://github.com/ggml-org/llama.cpp/pull/14217), [#24277](https://github.com/ggml-org/llama.cpp/pull/24277), [#32380](https://github.com/ggml-org/llama.cpp/pull/32380) |
| unpolar | **wysoka**: na tym mechanizmie stoi przepływ unpolar (`seq_cp` prefiksu kosztuje w KV tylko metadane), a na iOS druga sekwencja mogłaby trzymać wspólne 37 tokenów szablonu zamiast stanu elementu, którego przy 0–1 pytaniu nikt nie czyta ponownie |

**Problem.** Do września 2023 `llama_eval` dekodował jeden ciąg tokenów z ciągłym KV cache i maską trójkątną `ggml_diag_mask_inf`. Kilku sekwencji nie dało się zdekodować w jednym wywołaniu ani współdzielić ich promptu, a pełny kontekst wymagał ponownego liczenia jego części („context swap”).

**Mechanizm.**

1. [#3228](https://github.com/ggml-org/llama.cpp/pull/3228): `llama_batch` i `llama_decode`. Każdy token ma pozycję, listę `seq_id` i flagę wyjścia (`batch.logits[i]`). Komórka KV pamięta pozycję i zbiór sekwencji, a maska KQ budowana na hoście ma `-INFINITY` tam, gdzie komórka nie należy do sekwencji tokenu albo ma późniejszą pozycję. Wiele sekwencji dzieli więc jeden bufor, a wspólny prefiks jest zapisany raz. `llama_kv_cache_seq_cp` od początku zmieniał tylko metadane (`cache.cells[i].seq_id.insert(seq_id_dst)`).
2. [#13808](https://github.com/ggml-org/llama.cpp/pull/13808): zajęte komórki i pozycje każdej sekwencji są indeksowane zamiast skanowania całego cache („To amortize the cost, we utilize `std::set`”).
3. [#14217](https://github.com/ggml-org/llama.cpp/pull/14217): `llama_batch_allocr` sprawdza batch i dzieli go na ubatche.
4. [#24277](https://github.com/ggml-org/llama.cpp/pull/24277): cache dzielący komórki innego cache trzyma do nich `shared_ptr` zamiast kopii w każdym `apply_ubatch`.
5. [#32380](https://github.com/ggml-org/llama.cpp/pull/32380) (po b12110): `seq_rm` idzie po indeksie pozycji od `p0` zamiast po wszystkich komórkach.

W b12110 (`src/llama-kv-cells.h`) komórka ma `pos`, `shift` i `std::bitset<LLAMA_MAX_SEQ>` właścicieli (256 sekwencji), a każda sekwencja `std::set` par (pozycja, komórka) i mapę bitową `seq_bits`. `llama_decode` przyjmuje najwyżej `n_batch` tokenów, a pamięć hybrydowa tnie je przez `split_equal(n_ubatch, !unified, ...)`, co dla jednej sekwencji daje kolejne ubatche po `n_ubatch` tokenów, każdy liczony jednym grafem.

Część KV wywołania `llama_memory_seq_cp(mem, 0, 1, -1, -1)` przy `kv_unified`: `llama_kv_cache::seq_cp` („since both sequences are in the same stream, no data copy is necessary”) przechodzi po wszystkich komórkach (1 024 na iOS) i dla każdej komórki sekwencji 0 woła `seq_add(i, 1)`: bit w bitsecie, para w `seq_pos[1]`, bit w `seq_bits[1]`. Żaden tensor nie jest kopiowany, a tokeny pytania widzą prefiks przez maskę KQ. Koszt to O(n_cells + P log P) pracy hosta dla prefiksu P tokenów. Część rekurencyjną opisuje [T44](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie), kopię między strumieniami [T37](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode).

**Efekt.**

- PR #3228, `./batched ./models/llama-7b-v2/ggml-model-f16.gguf "Hello my name is" 8` (8 sekwencji z jednego promptu; sprzęt nienazwany, w logu `ggml_metal`): „main: decoded 216 tokens in 1.52 s, speed: 141.83 t/s”.
- PR #32380, Ryzen 7 5800X, cofnięcie ostatnich 4 pozycji, mediana z 2000 przebiegów (komórki, zajęte, master µs, PR µs): „32768 | 24576 | 22.77 | 0.70”, „262144 | 8192 | 233.08 | 0.60”.

**Koszty i ograniczenia.** Maska KQ kosztuje O(n_tokens × n_kv) pracy hosta na ubatch. Komórki różnych sekwencji przeplatają się w jednym buforze, co najpierw wymagało defragmentacji ([T39](#t39-k-shift-i-defragmentacja-kv-cache)), a potem dało tryb strumieni. W b12110 `seq_cp`, `seq_rm` i `seq_keep` nadal przechodzą po wszystkich komórkach. Mniejszy `n_ubatch` to więcej obliczeń grafu na prompt, większy to większy bufor obliczeń ([T6](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)).

**Jak przenieść do innych silników.** Slot KV opisać pozycją i zbiorem sekwencji, z tego budować maskę attention, a fork sekwencji robić przez dopisanie identyfikatora do komórek prefiksu. Prawdziwej kopii wymaga tylko pamięć, której nie da się współdzielić, np. stan rekurencyjny kopiowany przy pierwszym zapisie.

**Przydatność dla unpolar.** Wysoka. unpolar dekoduje stan elementu na sekwencji 0, woła `llama_memory_seq_cp` i dekoduje pytanie na sekwencji 1 z logitem tylko dla ostatniego tokenu ([T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)). Interpretacja: część KV tej kopii to mikrosekundy pracy hosta (PR #32380 mierzy 22,77 µs dla skanu 32 768 komórek, unpolar ma 1 024). Na iOS element ma 0 albo 1 pytanie, więc stanu elementu nikt nie czyta ponownie. Interpretacja: na sekwencji 0 można zamiast niego trzymać wspólny początek promptu (szablon, system i nagłówek `State:`, 37 tokenów, takich samych dla każdego elementu) i liczyć 37 tokenów prefillu mniej na element; przy 230–240 tokenach na sekundę z D34 to ok. 155–160 ms z 1 339 ms. Granice ubatchy przesuną się o 37 tokenów, więc zysk i dryf trzeba zmierzyć. Pamięć się nie zmienia (dalej 2 komórki stanu rekurencyjnego), bo `seq_rm` sekwencji 1 zwalnia tylko komórki elementu. To alternatywa dla kroku z [T44](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie) (`n_seq_max = 1`, ok. 20 MB mniej, karta O10): obie zmiany zużywają tę samą drugą komórkę stanu. Kroki:

1. W wariancie iOS `BasalRuntime` raz na proces zdekodować 37 tokenów prefiksu na sekwencji 0 bez logitów, a dla każdego elementu wołać `llama_memory_seq_rm(mem, 1, -1, -1)` i `llama_memory_seq_cp(mem, 0, 1, -1, -1)`, po czym dekodować resztę promptu (pozycje od 37) i pytanie na sekwencji 1. Prefiks pomijać tylko wtedy, gdy pierwsze 37 tokenów całego promptu równa się zapamiętanym.
2. Na iPhone Air zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` (bez zmian) i odczyty w granicy 0,01 od stockowego b12110. Na Macu (do 3 pytań) ten układ wymaga trzeciej sekwencji (`n_seq_max = 3`, ok. 20 MB więcej przy limicie 730 MB).

### T35. Typy i układ KV cache: F16, kwantyzowane K i V oraz FP8

![T35: Typy i układ KV cache: F16, kwantyzowane K i V oraz FP8](ggml-org--llama.cpp/t35.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`0b366e735729`](https://github.com/ggml-org/llama.cpp/commit/0b366e735729327476ec31da02de3c9c9771ddfb) przełącznik F16 dla `memory_k` i `memory_v`, [`986b6ce9f995`](https://github.com/ggml-org/llama.cpp/commit/986b6ce9f99503c51ec5afd8a10baa32359434c6) K po RoPE i transponowane V w cache, [`5ea433927310`](https://github.com/ggml-org/llama.cpp/commit/5ea43392731040b454c293123839b90e159cbb99) F16 domyślnie w API, [`bcc0eb4591be`](https://github.com/ggml-org/llama.cpp/commit/bcc0eb4591bec5ec02fad3f2bdcb1b265052ea56) tensory K i V per warstwa, `type_k`/`type_v` i kwantyzowany K, [`76aa30a26353`](https://github.com/ggml-org/llama.cpp/commit/76aa30a26353f597e4fbe3cf776772ae812af89a) Q5_0, Q5_1 i IQ4_NL dla K na CUDA i Metalu, [`202c1a229f5a`](https://github.com/ggml-org/llama.cpp/commit/202c1a229f5a83d1c9d758ed0f2d43760fa4bab0) FP8 E4M3 ze skalami per tensor (po b12110) |
| PR | [#294](https://github.com/ggml-org/llama.cpp/pull/294), [#775](https://github.com/ggml-org/llama.cpp/pull/775), [#1517](https://github.com/ggml-org/llama.cpp/pull/1517), [#4309](https://github.com/ggml-org/llama.cpp/pull/4309), [#6183](https://github.com/ggml-org/llama.cpp/pull/6183), [#28392](https://github.com/ggml-org/llama.cpp/pull/28392) |
| unpolar | **częściowa**: KV trzyma tylko 6 warstw attention (12,6 MB w F16); K i V w Q8_0 zdjęłyby ok. 5,9 MB, ale na CPU zabierają prefillowi kafelkowy kernel FA i dodają dryf, który musi zmieścić się w 0,01 (karta O11) |

**Problem.** KV cache rośnie liniowo z kontekstem, liczbą warstw i głów KV. W F32 zajmował dwa razy więcej niż w F16, a transpozycja V przy każdym tokenie była kosztowną operacją pamięciową.

**Mechanizm.**

1. [#294](https://github.com/ggml-org/llama.cpp/pull/294): przełącznik F16 dla `memory_k` i `memory_v` (połowa pamięci F32); [#1517](https://github.com/ggml-org/llama.cpp/pull/1517) zrobił F16 domyślnym w API.
2. [#775](https://github.com/ggml-org/llama.cpp/pull/775): cache trzyma K już po RoPE i V transponowane, więc V nie jest transponowane przy każdym tokenie („store transposed V in the KV cache (significant speed-up)”).
3. [#4309](https://github.com/ggml-org/llama.cpp/pull/4309): osobne tensory K i V dla każdej warstwy (można je zostawić na CPU przez `-nkvo`), parametry `type_k` i `type_v` zamiast `f16_kv` oraz kwantyzowany K (kopie F32 → Q8_0/Q4_0/Q4_1 na Metalu i CUDA). Ograniczenia z PR: „Context shift does not work with quantum K cache”, „V cache quantization is not yet supported”.
4. [#6183](https://github.com/ggml-org/llama.cpp/pull/6183): Q5_0, Q5_1 i IQ4_NL dla K na CUDA i Metalu („CPU worked before this PR”).
5. [#28392](https://github.com/ggml-org/llama.cpp/pull/28392) (po b12110): `F8_E4M3` (OCP FP8) z opcjonalnymi skalami per tensor (`k_cache_s`, `v_cache_s`). Graf składa skalę K w Q, a wynik attention mnoży przez skalę V (`build_attn_scale_kv_inputs` w `llama-graph.cpp`); modele czytające cache bezpośrednio są wykluczone.

W b12110 `llama_kv_cache` ma jeden tensor K i jeden V na warstwę attention, w typach z `llama_context_params.type_k/type_v` (`-ctk`, `-ctv`). `common/arg.cpp` dopuszcza F32, F16, BF16, Q8_0, Q4_0, Q4_1, IQ4_NL, Q5_0 i Q5_1. Zapis kwantyzuje w locie (`ggml_set_rows` do typu cache, [T36](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu)). Kwantyzowany V wymaga FlashAttention: `llama_init_from_model` włącza je przy `AUTO`, a przy `DISABLED` odrzuca kontekst. Blok typu musi dzielić rozmiar głowy. V jest transponowane tylko bez FA (`attn_v_trans = !cparams.flash_attn`). Typ kwantyzowany włącza rotację Hadamarda ([T40](#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache)). Na CPU kafelkowy kernel FA i podział KV wymagają K i V w F32 albo F16 (`kv_is_f32_or_f16` w `ops.cpp`), więc kwantyzowany cache idzie przez `one_chunk`, który kwantyzuje też Q do typu iloczynu K (`q_to_vec_dot`, dla Q8_0 to Q8_0) ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)).

**Efekt.**

- PR #6183, LLaMA-v2-7B Q4_K_S, K cache dla 4096 tokenów (typ, rozmiar, PPL; sprzęt nienazwany): „fp16 | 1024 MB | 5.8671”, „Q8_0 | 544 MB | 5.8681”, „Q5_0 | 352 MB | 5.8920”, „Q4_0 | 288 MB | 5.9790”.
- PR #775: „store transposed V in the KV cache (significant speed-up)”, bez liczby.
- PR #4309 i PR #28392 nie podają pomiarów wydajności (FP8 ma tylko testy poprawności).

**Koszty i ograniczenia.** Kwantyzowany V wymusza FA. Kwantyzacja zmienia logity (tabela z #6183; wpływ rotacji opisuje [T40](#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache)). Na CPU kwantyzowany cache traci kafelki FA w prefillu. Przesunięcie kwantyzowanego K wymaga dekwantyzacji, RoPE i ponownej kwantyzacji ([T39](#t39-k-shift-i-defragmentacja-kv-cache)). FP8 jest dopiero po b12110.

**Jak przenieść do innych silników.** Typ KV warto wybierać per tensor i per warstwę, z kwantyzacją przy zapisie i dekwantyzacją w kernelu attention. Jeśli kernel attention ma szybką ścieżkę tylko dla F16, kwantyzacja KV oszczędza pamięć kosztem czasu, więc trzeba mierzyć jedno i drugie. Skale per tensor (FP8) da się złożyć w Q i w wynik attention zamiast zmieniać kernel.

**Przydatność dla unpolar.** Częściowa. KV trzyma tylko 6 warstw attention `qwen35` (12,6 MB w ledgerze iOS). Interpretacja: to zgadza się z F16, 2 głowami KV × 256 × 2 B × (K + V) × 6 warstw × 1 024 komórki = 12 582 912 B. Q8_0 kosztuje 1,0625 B na wartość, więc K i V w Q8_0 to ok. 6,7 MB (5,9 MB mniej), a sam K w Q8_0 ok. 9,6 MB. Przy `n_ubatch` 128 margines wzrósłby z 2,32 MB do ok. 8,2 MB (karta O10). Ceną jest dryf, bo kwantyzowane są cache i Q w attention, a odczyty muszą zostać w 0,01 (karta O11). Drugą ceną jest czas: prefill 6 warstw attention przechodzi z kafelkowego FA na `one_chunk`. FP8 (1 B na wartość, ok. 6,3 MB) jest po b12110, a jego ścieżki CPU na ARM nikt nie mierzył. Kroki:

1. W `BasalRuntime` ustawić `type_k = type_v = GGML_TYPE_Q8_0` (FA zostaje w `AUTO`) i sprawdzić w logu `llama_kv_cache: size = ...` rozmiar oraz `n_rot_k = 256`, `n_rot_v = 64`, czyli włączoną rotację.
2. Na iPhone Air zmierzyć trzy świeże procesy przy `n_ubatch` 64 i 128: pik `phys_footprint`, ms na element i odczyty w granicy 0,01 od stockowego b12110.
3. Jeśli dryf albo czas przekroczą limit, powtórzyć pomiar z samym K w Q8_0 (`type_v` F16, ok. 3 MB mniej).

### T36. Zapisy KV przez ggml_set_rows, wyrównanie n_kv i stały kształt grafu

![T36: Zapisy KV przez ggml_set_rows, wyrównanie n_kv i stały kształt grafu](ggml-org--llama.cpp/t36.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`614d3b914e1c`](https://github.com/ggml-org/llama.cpp/commit/614d3b914e1c3e02596f869649eb4f1d3b68614d) mniejsze dopełnienie KV bez FA, [`8d94219a4a7f`](https://github.com/ggml-org/llama.cpp/commit/8d94219a4a7f2da72ee542019ca01f36af93d1d6) op `ggml_set_rows`, [`a70c8a0c4b4c`](https://github.com/ggml-org/llama.cpp/commit/a70c8a0c4b4c1606cd9a0ba889ce61aa88610095) zapis K i V przez `ggml_set_rows` pod indeksy komórek, [`a4569c41fd22`](https://github.com/ggml-org/llama.cpp/commit/a4569c41fd2253c89ef52fc2378687bdbf42f61a) ścieżka set_rows domyślnie, [`85a7d8677bf2`](https://github.com/ggml-org/llama.cpp/commit/85a7d8677bf2200981e52f744a21d5267964ffcf) bufor KV bez dopełnienia, dopełnione tylko `n_kv`, [`16bcc1259d31`](https://github.com/ggml-org/llama.cpp/commit/16bcc1259d311d0fd37fe00fefcc7900324d38cb) `n_ctx` znowu dopełniane do 256 |
| PR | [#7257](https://github.com/ggml-org/llama.cpp/pull/7257), [#14274](https://github.com/ggml-org/llama.cpp/pull/14274), [#14285](https://github.com/ggml-org/llama.cpp/pull/14285), [#14959](https://github.com/ggml-org/llama.cpp/pull/14959), [#16812](https://github.com/ggml-org/llama.cpp/pull/16812), [#17046](https://github.com/ggml-org/llama.cpp/pull/17046) |
| unpolar | **brak**: w b12110 to jedyna ścieżka zapisu KV na CPU i w Metalu i nie ma czego włączać; `n_ctx` 1024 i 2048 są wielokrotnościami 256, więc bufor nie traci miejsca na dopełnienie |

**Problem.** Zapis przez widok `[head, head + n_tokens)` i `ggml_cpy` wymagał ciągłego bloku wolnych komórek, więc dziury trzeba było defragmentować, a graf zależał od `head` i zmieniał się co ubatch.

**Mechanizm.**

1. [#14274](https://github.com/ggml-org/llama.cpp/pull/14274): `ggml_set_rows(a, b, c)` kopiuje wiersze `b` do `a` pod indeksy I64 z `c`, z kwantyzacją do typu celu.
2. [#14285](https://github.com/ggml-org/llama.cpp/pull/14285): K i V trafiają przez `ggml_set_rows` pod indeksy komórek (wejścia grafu `self_k_idxs`, `self_v_idxs`): „Make the graph static with respect to the KV cells `head` offset”. [#14959](https://github.com/ggml-org/llama.cpp/pull/14959) włączył tę ścieżkę domyślnie.
3. Dopełnienie: [#7257](https://github.com/ggml-org/llama.cpp/pull/7257) zmniejszył je z 256 do 32 bez FA, [#16812](https://github.com/ggml-org/llama.cpp/pull/16812) zostawił je tylko dla `n_kv` (szerokości widoków K i V w grafie), a [#17046](https://github.com/ggml-org/llama.cpp/pull/17046) znowu dopełnia `n_ctx` do 256, bo to „friendly for the CUDA backend”.

W b12110 to jedyna ścieżka: `find_slot` może rozłożyć tokeny po dziurach (bez defragmentacji, [T39](#t39-k-shift-i-defragmentacja-kv-cache)), a `get_n_kv` zwraca `min(size, max(256, PAD(used_max_p1, 256)))`, żeby graf był stały ([T9](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami)).

**Efekt.**

- PR #17046, RTX 5090, gpt-oss 20B MXFP4, ubatch 512 (t/s stanu sprzed #16812, t/s z PR, przyspieszenie): „tg32@d16384 | 265.66 | 304.90 | 1.15”, „pp512@d4096 | 9702.25 | 9724.85 | 1.00”.

**Koszty i ograniczenia.** Każdy backend potrzebuje kernela SET_ROWS dla każdego typu cache. Dopełnione `n_kv` dokłada do szerokości attention do 255 zamaskowanych kolumn.

**Jak przenieść do innych silników.** Zapis pod listę indeksów uniezależnia kształt grafu od miejsca w cache i usuwa potrzebę ciągłych slotów, a szerokość attention warto zaokrąglać do stałego kroku.

**Przydatność dla unpolar.** Brak. W b12110 `ggml_set_rows` działa na CPU i w Metalu bez ustawień; Interpretacja: przy `n_ctx` 1024 (iOS) prefiks 300 tokenów daje `n_kv` 512, ale przy 6 warstwach attention i FA ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)) to drobny koszt.

### T37. Zunifikowany KV cache kontra osobne strumienie sekwencji (high-throughput mode)

![T37: Zunifikowany KV cache kontra osobne strumienie sekwencji (high-throughput mode)](ggml-org--llama.cpp/t37.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`225e7a1438f4`](https://github.com/ggml-org/llama.cpp/commit/225e7a1438f4ea85eaa7b5ef3ab3b266ee4d9c06) strumienie KV per sekwencja i `kv_unified`, [`11a3811164ef`](https://github.com/ggml-org/llama.cpp/commit/11a3811164ef2d75393c6b0a632f4c608e3e3dd2) pamięć hybrydowa przekazuje `kv_unified`, [`1bded5a3b337`](https://github.com/ggml-org/llama.cpp/commit/1bded5a3b3376b2aa3ba2f11ade5910c550f354b) `n_kv` tylko ze strumieni bieżącego ubatcha, [`cd5e3b57541e`](https://github.com/ggml-org/llama.cpp/commit/cd5e3b57541ecc52421130742f4d89acbcf77cd4) serwer: wspólny kontekst slotów przy `-kvu`, [`bb96bfd36122`](https://github.com/ggml-org/llama.cpp/commit/bb96bfd36122aa491a4572afe92991ac89942328) rozmiar KV modeli hybrydowych z `n_ctx_seq` |
| PR | [#14363](https://github.com/ggml-org/llama.cpp/pull/14363), [#15050](https://github.com/ggml-org/llama.cpp/pull/15050), [#15610](https://github.com/ggml-org/llama.cpp/pull/15610), [#16736](https://github.com/ggml-org/llama.cpp/pull/16736), [#19559](https://github.com/ggml-org/llama.cpp/pull/19559) |
| unpolar | **brak**: strumienie przyspieszają wiele niezależnych sekwencji; unpolar potrzebuje `kv_unified` (i go ma), bo ze strumieniami `seq_cp` kopiowałby cały strumień K i V, a sekwencja dostawałaby na iOS tylko 512 komórek |

**Problem.** W zunifikowanym buforze attention przechodzi przez komórki wszystkich sekwencji; PR #14363: „we end up computing large potions of "cross-sequence attention" which we then simply discard”.

**Mechanizm.**

1. [#14363](https://github.com/ggml-org/llama.cpp/pull/14363): bez `kv_unified` K i V dzielą się na `n_stream` strumieni, po jednym na sekwencję; attention i FA liczą 4D po strumieniach.
2. [#15050](https://github.com/ggml-org/llama.cpp/pull/15050) i [#19559](https://github.com/ggml-org/llama.cpp/pull/19559) dostosowały pamięć hybrydową (`kv_unified`, rozmiar z `n_ctx_seq`).
3. [#15610](https://github.com/ggml-org/llama.cpp/pull/15610): `get_n_kv` bierze tylko strumienie ubatcha, więc maska i widoki K/V maleją.
4. [#16736](https://github.com/ggml-org/llama.cpp/pull/16736): serwer domyślnie startuje z 4 slotami i zunifikowanym KV (`-kvu`).

W b12110 `n_stream = unified ? 1 : n_seq_max`, a strumień ma `n_ctx / n_seq_max` komórek. `seq_cp` między strumieniami kolejkuje kopię K i V każdej warstwy, którą następne `update()` wykonuje po `llama_synchronize`. `llama_context_default_params()` ma `kv_unified = false`.

**Efekt.**

- PR #14363, M2 Ultra, Qwen 2.5 Coder 3B Q8_0, `llama-batched-bench ... -npl 32 -fa`, PP 4096, TG 32, B 32 (T_PP s, S_PP t/s, T_TG s, S_TG t/s): master „71.549 | 1831.92 | 6.664 | 153.66”, PR „46.713 | 2805.91 | 2.107 | 486.09”.

**Koszty i ograniczenia.** Strumienie nie współdzielą prefiksu, więc fork to kopia całego bufora. W trybie zunifikowanym koszt cudzych komórek ogranicza w b12110 [T41](#t41-flash_attn_ext_rows-lista-wierszy-kv-dla-zunifikowanego-cache-wielu-sekwencji).

**Jak przenieść do innych silników.** Osobne pule KV opłacają się przy wielu niezależnych sekwencjach, a wspólna przy forkach ze wspólnym prefiksem; obsługa obu wymaga dwóch trybów albo stronicowania z listą bloków na sekwencję.

**Przydatność dla unpolar.** Brak. unpolar ma włączone `kv_unified`; Interpretacja: ze strumieniami każdy element płaciłby `llama_synchronize` i kopię strumienia sekwencji 0 (połowa z 12,6 MB), a prompt dostałby na iOS tylko 512 komórek, choć najdłuższy ma 957 tokenów; zunifikowany `seq_cp` zmienia tylko metadane ([T34](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq)).

### T38. Cache okna przesuwnego: SWA i iSWA

![T38: Cache okna przesuwnego: SWA i iSWA](ggml-org--llama.cpp/t38.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`e298d2fbd082`](https://github.com/ggml-org/llama.cpp/commit/e298d2fbd082a52c0f6ed02729f94e9bf630cf17) osobne cache dla warstw SWA i pełnych, [`3600cc288695`](https://github.com/ggml-org/llama.cpp/commit/3600cc2886956fc0a07ef6ad2f4128ccfdbc8c6f) SWA cache o rozmiarze `n_swa*n_seq_max + n_ubatch`, [`ce94c097bc2e`](https://github.com/ggml-org/llama.cpp/commit/ce94c097bc2e6d8023728ce9f85de8247264d8b7) ponowne użycie komórek SWA współdzielonych po `seq_cp` (po b12110) |
| PR | [#13194](https://github.com/ggml-org/llama.cpp/pull/13194), [#13833](https://github.com/ggml-org/llama.cpp/pull/13833), [#32309](https://github.com/ggml-org/llama.cpp/pull/32309) |
| unpolar | **brak**: `qwen35` nie ma warstw z oknem przesuwnym (`swa_type` zostaje `LLAMA_SWA_TYPE_NONE`), więc dostaje zwykłe `llama_memory_hybrid` bez cache SWA |

**Problem.** Modele z sliding window attention (np. Gemma 3) w części warstw patrzą tylko na ostatnie `n_swa` tokenów, a pełny cache tych warstw trzymał komórki, których maska nigdy nie pokaże.

**Mechanizm.**

1. [#13194](https://github.com/ggml-org/llama.cpp/pull/13194): `llama_kv_cache_unified_iswa` (w b12110 `llama_kv_cache_iswa`) to osobne cache dla warstw pełnych i SWA; cache SWA po udanym batchu usuwa tokeny spoza okna, a `swa_full` przywraca mu pełny rozmiar.
2. [#13833](https://github.com/ggml-org/llama.cpp/pull/13833): cache SWA ma `n_swa*n_seq_max + n_ubatch` komórek (wcześniej `+ n_batch`), z ostrzeżeniem przy `n_seq_max > 1` bez `swa_full`. W b12110 rozmiar to `GGML_PAD(min(size_base, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256)`.
3. [#32309](https://github.com/ggml-org/llama.cpp/pull/32309) (po b12110): w zunifikowanym cache komórkę SWA współdzieloną przez kilka sekwencji (np. po `llama_memory_seq_cp`) można nadpisać, gdy okno maskuje ją dla wszystkich właścicieli; wcześniej zostawała zajęta na zawsze.

W b12110 `llama_kv_cache_iswa` przekazuje operacje na sekwencjach do obu cache (`kv_base->seq_cp` i `kv_swa->seq_cp`), a `find_slot` może nadpisać komórkę zamaskowaną przez okno dla jej jedynego właściciela.

**Efekt.**

- PR #13833, gemma3 4B Q8_0, tg32@d8192 (sprzęt nienazwany): bez FA przy batchu 8192 „54.37 | 76.00 | 1.40”, przy batchu 4096 „62.43 | 75.92 | 1.22”; z FA przy batchu 8192 „73.25 | 75.11 | 1.03”.
- PR #32309, błąd przed poprawką (gemma-4-E2B, `-kvu`): „decode: failed to find a memory slot for batch of size 8”.

**Koszty i ograniczenia.** Po przycięciu okna nie da się usunąć tokenów ani przesunąć pozycji, więc powrót wymaga checkpointu ([T70](#t70-zapis-i-odtwarzanie-stanu-pliki-sesji-llama_state_seq-i-context-checkpoints)) albo `swa_full`.

**Jak przenieść do innych silników.** Warstwy z oknem potrzebują osobnej puli KV (okno razy liczba sekwencji plus największy ubatch), odzyskującej sloty ukryte maską okna przed wszystkimi właścicielami.

**Przydatność dla unpolar.** Brak. `qwen35` nie ustawia okna, więc `swa_type` zostaje `LLAMA_SWA_TYPE_NONE`, a `create_memory` tworzy zwykłe `llama_memory_hybrid` bez cache SWA.

### T39. K-shift i defragmentacja KV cache

![T39: K-shift i defragmentacja KV cache](ggml-org--llama.cpp/t39.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`ec893798b7a2`](https://github.com/ggml-org/llama.cpp/commit/ec893798b7a2a803466cc8f063051499ec3d96f7) przesunięcie KV zamiast ponownego liczenia kontekstu, [`bf08e00643fd`](https://github.com/ggml-org/llama.cpp/commit/bf08e00643fd529f748f0a858fd79f3061e3fa18) K-shift jako osobny graf, `seq_add` i pierwsza defragmentacja, [`2c4fb6924683`](https://github.com/ggml-org/llama.cpp/commit/2c4fb69246834503db7b78bcbedcef506bbc60c4) limit przeniesień przy defragmentacji, [`9ebebef62fd0`](https://github.com/ggml-org/llama.cpp/commit/9ebebef62fd0adf8685874f154e227ea87b7c6f4) usunięcie defragmentacji, [`0c74f3263273`](https://github.com/ggml-org/llama.cpp/commit/0c74f3263273cf0d95d1f10930a12cad94c375af) przesunięcie kontekstu dla modeli hybrydowych |
| PR | [#3228](https://github.com/ggml-org/llama.cpp/pull/3228), [#5691](https://github.com/ggml-org/llama.cpp/pull/5691), [#6037](https://github.com/ggml-org/llama.cpp/pull/6037), [#15473](https://github.com/ggml-org/llama.cpp/pull/15473), [#17009](https://github.com/ggml-org/llama.cpp/pull/17009) |
| unpolar | **brak**: unpolar niczego nie generuje i nie zapełnia kontekstu, defragmentacji w b12110 już nie ma, a KV cache `qwen35` (IMROPE) w ogóle nie obsługuje K-shiftu |

**Problem.** Przy zapełnionym kontekście `main` liczył od nowa jego część („context swap”, na CPU długo), a dziury po usuniętych sekwencjach blokowały ciągły zapis ubatcha.

**Mechanizm.**

1. [#3228](https://github.com/ggml-org/llama.cpp/pull/3228): przy przepełnieniu wystarczy usunąć najstarsze tokeny, przesunąć pozycje reszty w metadanych komórek i obrócić K przez RoPE o różnicę pozycji.
2. [#5691](https://github.com/ggml-org/llama.cpp/pull/5691): K-shift jako osobny graf na żądanie i defragmentacja grafem rozłącznych przeniesień widoków K i V. [#6037](https://github.com/ggml-org/llama.cpp/pull/6037) ograniczył liczbę przeniesień do `LLAMA_MAX_NODES/(6*n_layer)`.
3. [#15473](https://github.com/ggml-org/llama.cpp/pull/15473) usunął defragmentację, bo z `ggml_set_rows()` „the batch data is now placed non-contiguously into the KV buffers” ([T36](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu)).
4. [#17009](https://github.com/ggml-org/llama.cpp/pull/17009): przesunięcie kontekstu dla modeli hybrydowych.

W b12110 `seq_add` zmienia `pos` komórek i sumuje przesunięcie w `shift`, a `update()` obraca K w miejscu (`build_rope_shift`; kwantyzowany K przechodzi przez F32 i odwrócenie rotacji Hadamarda). `get_can_shift()` zwraca false dla M-RoPE i IMROPE, a `seq_add` ma wtedy asercję. Pamięć rekurencyjna przesuwa pozycje, ale bez snapshotów ([T49](#t49-rollback-stanu-rekurencyjnego-dla-speculative-decoding-snapshoty-stanu-potem-replay)) `seq_rm` nie usunie końca sekwencji.

**Efekt.**

- PR #5691 (test passkey, llama-7b-v2 F16, sprzęt nienazwany): „(tmp log) KV defrag cell moves: 512”, „(tmp log) KV defrag time: 8.020 ms”.

**Koszty i ograniczenia.** Przesunięcie kwantyzowanego K wymaga dekwantyzacji i ponownej kwantyzacji. Przy przyciętym SWA cache „removing tokens or shifting their positions are not possible” (PR #13194), chyba że z `swa_full` ([T38](#t38-cache-okna-przesuwnego-swa-i-iswa)).

**Jak przenieść do innych silników.** Pozycję tokenu warto trzymać w metadanych slotu, nie w indeksie, a dla RoPE wielowymiarowego i stanów rekurencyjnych przesunięcie jawnie wyłączać (`get_can_shift()`).

**Przydatność dla unpolar.** Brak. unpolar nie zapełnia kontekstu, a KV cache `qwen35` (IMROPE) w b12110 nie przyjmuje `seq_add`.

### T40. Rotacja Hadamarda przed kwantyzacją KV cache

![T40: Rotacja Hadamarda przed kwantyzacją KV cache](ggml-org--llama.cpp/t40.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`744c0c7310aa`](https://github.com/ggml-org/llama.cpp/commit/744c0c7310aad90e99a29c5739e4ee317fb6a748) rotacja Q, K i V macierzą Hadamarda, [`17193cce3403`](https://github.com/ggml-org/llama.cpp/commit/17193cce34036a6488b092ca79313d4ee1f895f5) SWA cache zostaje w F16, [`39b27f0da027`](https://github.com/ggml-org/llama.cpp/commit/39b27f0da0271c06986cb31b68bc0fe68e780616) wycofanie poprzedniej zmiany, [`4eb19514dd29`](https://github.com/ggml-org/llama.cpp/commit/4eb19514dd2984662f13aacbb052c559c8fde3b1) osobne macierze dla warstw SWA i pełnych, [`a817a22bc664`](https://github.com/ggml-org/llama.cpp/commit/a817a22bc66465ae0c08a69fc1571b0ec69570ad) FWHT na CPU przez podpowiedź `GGML_HINT_SRC0_IS_HADAMARD`, [`a09d8abf8c92`](https://github.com/ggml-org/llama.cpp/commit/a09d8abf8c926be74c040674e86c69955deac09f) rotacja w grafie MiniMax-M3, [`fb5997274ec0`](https://github.com/ggml-org/llama.cpp/commit/fb5997274ec0d0b4d8fe067eb55f87c0ad405478) macierze rotacji raz w buforach backendu |
| PR | [#21038](https://github.com/ggml-org/llama.cpp/pull/21038), [#21277](https://github.com/ggml-org/llama.cpp/pull/21277), [#21332](https://github.com/ggml-org/llama.cpp/pull/21332), [#21513](https://github.com/ggml-org/llama.cpp/pull/21513), [#22631](https://github.com/ggml-org/llama.cpp/pull/22631), [#26180](https://github.com/ggml-org/llama.cpp/pull/26180), [#31073](https://github.com/ggml-org/llama.cpp/pull/31073) |
| unpolar | **częściowa**: działa tylko z kwantyzowanym KV (karta O11); dla Q8_0 w `qwen35` (głowa 256) włącza się sama w b12110 i na iOS liczy się jako FWHT na CPU, a w PR #21038 przywraca PPL Qwen3 0.6B z cache q8_0 do poziomu F16 |

**Problem.** Wektory K i V mają pojedyncze duże składowe. Kwantyzacja blokowa z jedną skalą na blok traci wtedy precyzję pozostałych wartości bloku, co w małych modelach widać w perplexity już przy q8_0.

**Mechanizm.**

1. [#21038](https://github.com/ggml-org/llama.cpp/pull/21038): Q, K i V są mnożone przez ortonormalną macierz Hadamarda, do cache trafiają obrócone K i V, a wynik attention jest obracany z powrotem, bo „Rotation does not affect the dot product of 2 vectors” i „The output vector is a linear combination of rotated vectors”. MLA nie jest obsługiwane.
2. [#21277](https://github.com/ggml-org/llama.cpp/pull/21277) zostawiał SWA cache w F16, a [#21332](https://github.com/ggml-org/llama.cpp/pull/21332) dzień później to wycofał („In some cases the SWA cache actually takes significant portion of memory”). [#21513](https://github.com/ggml-org/llama.cpp/pull/21513) i [#26180](https://github.com/ggml-org/llama.cpp/pull/26180) objęły rotacją modele z różnymi głowami w warstwach SWA (Gemma 4) i MiniMax-M3.
3. [#22631](https://github.com/ggml-org/llama.cpp/pull/22631): `llama_mul_mat_hadamard` (`src/llama-impl.h`) oznacza mnożenie podpowiedzią `GGML_HINT_SRC0_IS_HADAMARD`, a CPU liczy je wtedy szybką transformatą Walsha-Hadamarda O(N log N) (`ggml_compute_forward_fwht`) zamiast mnożenia O(N²).
4. [#31073](https://github.com/ggml-org/llama.cpp/pull/31073): macierze rotacji są przydzielane raz w buforach backendu (`init_rotation`), a nie przesyłane jako wejścia grafu.

W b12110 konstruktor `llama_kv_cache` włącza rotację K, gdy `type_k` jest kwantyzowany, rozmiar głowy dzieli się przez 64 i nie wyłącza jej ani `LLAMA_ATTN_ROT_DISABLE`, ani `llama_model_set_attn_rot` (roboczy nagłówek `src/llama-ext.h`, „Useful for testing purposes”); tak samo dla V. Rotacja K ma rozmiar największej potęgi dwójki dzielącej rozmiar głowy, rotacja V zawsze 64 („using smaller rotation matrices for V seems beneficial”). `build_attn` mnoży `q_cur` i `k_cur` przez `k_rot`, `v_cur` przez `v_rot`, a wynik attention znowu przez `v_rot`. Podpowiedź obsługują m.in. CPU i Metal (`ggml_metal_op_mul_mat_use_fwht`), a backend BLAS ją odrzuca ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Cache F16, BF16 i F32 działa bez rotacji.

**Efekt.**

- PR #21038, `llama-perplexity ... wiki.test.raw --chunks 128`, PPL master → PR (sprzęt nienazwany): Qwen3 0.6B BF16, „Baseline F16 cache: PPL = 13.6711 +/- 0.21422”, „q8_0 | 13.9115 | 13.6713”, „q4_0 | 62.0161 | 46.2503”; Qwen3.5 4B F16, „Baseline F16 cache: PPL = 8.3266 +/- 0.11623”, „q8_0 | 8.3272 | 8.3261”.
- PR #21513, Gemma 4 26B-A4B Q8_0: „PPL = 5.6225 +/- 0.03484 f16”, „PPL = 5.6237 +/- 0.03485 q8_0”, „PPL = 5.6219 +/- 0.03484 q8_0 rot”.
- PR #22631, „Apple Silicon M-series, N=128, M=4096, 8 Threads”: „Baseline (`mul_mat`): 1285.84 ms”, „FWHT (SIMD): 303.66 ms”.
- PR #31073, RTX 3090, Qwen3.5 9B Q4_K_M, K i V w Q8_0: „pp512 | 2228.14 | 2216.04 | -0.54%”, „tg128 | 71.23 | 77.43 | +8.70%”.

**Koszty i ograniczenia.** Cztery dodatkowe mnożenia na warstwę attention (Q, K, V i wynik); PR #21038 nazywa to „almost 0 cost”, ale nie podaje czasu. Bez FWHT rotacja jest zwykłym mnożeniem O(N²). Stan zapisany z rotacją da się odtworzyć tylko w kontekście z tą samą rotacją (`state_read` porównuje `n_rot_k` i `n_rot_v`).

**Jak przenieść do innych silników.** Rotacja nie zmienia formatu cache ani kernela attention: Q i K mnoży się przez jedną macierz ortonormalną, V i wynik attention przez drugą, bo dla znormalizowanej macierzy Hadamarda H·H = I. Transformata Walsha-Hadamarda liczy to w O(N log N).

**Przydatność dla unpolar.** Częściowa. Rotacja działa tylko z kwantyzowanym KV, więc zależy od decyzji z [T35](#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8) (karta O11). Dla K i V w Q8_0 `qwen35` (głowa 256) dostaje ją w b12110 automatycznie: `n_rot_k = 256`, `n_rot_v = 64`, na iOS liczoną przez FWHT na CPU, a na Macu kernelem FWHT w Metalu. Najbliższe dane z PR #21038 to Qwen3 0.6B (podobny rozmiar) i Qwen3.5 4B (ta sama rodzina hybrydowa). Interpretacja: dla Qwen3.5 4B q8_0 bez rotacji zmienia PPL o mniej niż 0,001, dla Qwen3 0.6B o 0,24; kryterium unpolar to jednak odczyty, nie PPL. Kroki:

1. W pomiarze karty O11 (K i V w Q8_0) potwierdzić w logu `n_rot_k = 256` i `n_rot_v = 64`.
2. Powtórzyć pomiar z `llama_model_set_attn_rot(model, false)`, bo w rozszerzeniu iOS nie ma zmiennych środowiskowych (na Macu w buildzie CPU wystarczy `LLAMA_ATTN_ROT_DISABLE=1`).
3. Na iPhone Air w trzech świeżych procesach porównać odczyty (granica 0,01 od stockowego b12110) i ms na element; rotację zostawić, jeśli zmniejsza dryf bardziej, niż kosztuje czasu.

### T41. flash_attn_ext_rows: lista wierszy KV dla zunifikowanego cache wielu sekwencji

![T41: flash_attn_ext_rows: lista wierszy KV dla zunifikowanego cache wielu sekwencji](ggml-org--llama.cpp/t41.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`1b6935b227b9`](https://github.com/ggml-org/llama.cpp/commit/1b6935b227b9f9aa89deea8016c0e208f547446f) wejście `kv_rows` dla `FLASH_ATTN_EXT` |
| PR | [#29510](https://github.com/ggml-org/llama.cpp/pull/29510) |
| unpolar | **częściowa**: działa w b12110 (`kv_unified` i FA na CPU), ale przy jednej sekwencji na decode i komórkach elementu współdzielonych po `seq_cp` lista wierszy obejmuje prawie cały zajęty cache, a dopełnienie do 256 wierszy może dodać zamaskowane wiersze |

**Problem.** W zunifikowanym KV cache ([T37](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode)) wszystkie sekwencje dzielą jeden bufor. Attention liczona po całym cache z gęstą maską przechodzi przez komórki innych sekwencji, więc przy wielu długich sekwencjach większość pracy idzie na zamaskowane pozycje.

**Mechanizm.** [#29510](https://github.com/ggml-org/llama.cpp/pull/29510) dodał do `FLASH_ATTN_EXT` opcjonalne wejście `src[5] = kv_rows`: listę indeksów komórek I32 dla każdego wycinka. Maska KQ ma wtedy wymiary [n_kv_rows, n_tokens/n_slices, 1, n_slices] i obejmuje tylko wymienione komórki. `llama_kv_cells` utrzymuje mapy bitowe komórek per sekwencja (`seq_pos_inc`, `seq_pos_dec`), a komórki ukryte przez okno przesuwne są pomijane. Każdy ubatch zunifikowanego cache używa list wierszy, bez gęstej ścieżki zapasowej, więc graf zachowuje topologię z rezerwacji. W b12110 `cparams.auto_fkvr = cparams.kv_unified` (zmienna `LLAMA_KV_ROWS_DISABLE` to wyłącza), `fused_kv_rows` przyjmuje wartość `flash_attn`, a potem przechodzi tę samą sondę urządzenia co FA. `llama_kv_cache::get_n_kv_rows()` liczy komórki sekwencji ubatcha i dopełnia do 256 („pad like n_kv so that the graph can be reused”). Kernele FA na CPU czytają K i V przez `kv_rows` (ścieżka kafelkowa i `one_chunk`).

**Efekt.** PR #29510 (RTX Pro 6000, `-kvu`, 4 sekwencje po 99 936 tokenów, `-ub 2048`): Gemma-4-26B-A4B Q8_0 „S_PP t/s 2982.14” → „8625.75”, „S_TG 273.42” → „288.11”; Qwen3.8-27B Q8_0 „1106.13” → „2778.22”, „90.29” → „102.08”. Wynik jest „approximately on par with the non-unified kv cache (-nkvu)”.

**Koszty i ograniczenia.** Dodatkowe wejście I32 na graf i lista wierszy budowana na hoście przy każdym ubatchu. Ścieżka CPU z podziałem KV przy decode ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)) nie obsługuje `kv_rows`.

**Jak przenieść do innych silników.** Silnik ze wspólnym buforem KV dla wielu sekwencji powinien przekazywać kernelowi attention listę komórek danej sekwencji zamiast maskować cały bufor. Dopełnienie listy do stałego kroku pozwala zachować kształt grafu między ubatchami.

**Przydatność dla unpolar.** Częściowa. W b12110 mechanizm jest włączony, bo unpolar ma `kv_unified` i FA na CPU. Interpretacja: po `seq_cp` komórki elementu należą do obu sekwencji, a cache trzyma tylko element i pytanie, więc lista wierszy pokrywa prawie cały zajęty bufor i zysk wobec gęstej maski jest mały. Dopełnienie do 256 może natomiast kazać pytaniu przejść przez nawet 255 zamaskowanych wierszy. Krok: w buildzie CPU na Macu porównać czas elementu z `LLAMA_KV_ROWS_DISABLE=1` i bez (zmiennych środowiskowych nie da się ustawić w rozszerzeniu iOS), a jeśli różnica jest mierzalna, ustawić `auto_fkvr` w kopii llama.cpp.

### T42. Attention DeepSeek: MLA z KV cache z samego latentu i sparse attention z indekserem top-k

![T42: Attention DeepSeek: MLA z KV cache z samego latentu i sparse attention z indekserem top-k](ggml-org--llama.cpp/t42.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`daa422881a0e`](https://github.com/ggml-org/llama.cpp/commit/daa422881a0ec7944771bcc8ff8de34d11f5bd3b) MLA dla DeepSeek V2/V3, [`1f0aa2a69640`](https://github.com/ggml-org/llama.cpp/commit/1f0aa2a6964091c33827b1daae1e2b74118c6fa7) DeepSeek Sparse Attention w ogólnym ggml, [`00f5442cc4e8`](https://github.com/ggml-org/llama.cpp/commit/00f5442cc4e805293280c8f85d21d8f9d4aad206) fused op `LIGHTNING_INDEXER` |
| PR | [#12801](https://github.com/ggml-org/llama.cpp/pull/12801), [#23346](https://github.com/ggml-org/llama.cpp/pull/23346), [#24231](https://github.com/ggml-org/llama.cpp/pull/24231) |
| unpolar | **brak**: `qwen35` ma w warstwach attention zwykłe GQA, bez latentnego KV i bez sparse attention |

**Problem.** DeepSeek V2/V3 kompresuje K i V do wspólnego latentu (MLA), a V3.2 i V4 wybierają dla każdego zapytania tylko część kluczy (sparse attention). Silnik, który traktuje to jak zwykłą attention, trzyma pełne K i V w cache i liczy attention po wszystkich kluczach.

**Mechanizm.**

1. [#12801](https://github.com/ggml-org/llama.cpp/pull/12801): metadane GGUF przedstawiają MLA jak MQA (`n_head_kv = 1`, głowa K = `kv_lora_rank` + wymiar RoPE = 576, głowa V = 512). Waga `wk_b` jest wchłaniana do Q, a `wv_b` („v_mla”) nakładana po attention, żeby „rozpakować” MQA z powrotem do MHA. KV cache trzyma tylko latent. FA było wtedy wyłączone dla DEEPSEEK2 („embedding too large”).
2. [#23346](https://github.com/ggml-org/llama.cpp/pull/23346): DeepSeek Sparse Attention bez nowego opu. Indekser („lightning indexer”) ocenia klucze w cache, a niewybrane tokeny są maskowane w masce KQ. `llama_kv_cache_dsa` łączy cache latentu MLA i cache kluczy indeksera.
3. [#24231](https://github.com/ggml-org/llama.cpp/pull/24231): `GGML_OP_LIGHTNING_INDEXER` łączy einsum, ReLU i ważoną sumę po głowach, więc tymczasowy tensor [ubatch × kv × 64 głowy] przestaje istnieć.

**Efekt.**

- PR #23346 (wiki.test.raw, chunki 4k, Q8_0): dense „PPL = 2.9115 +/- 0.0146”, sparse „PPL = 2.9126 +/- 0.01466”.
- PR #24231 (DeepSeek-V3.2 Q8_0, `-ub 2048`, CPU): „CPU compute buffer size = 168368.12 MiB” → „5808.12 MiB”; CPU 32 wątki „pp512 25.21” → „25.51”, „tg32 6.29” → „6.52”.
- PR #12801 nie podaje pomiarów (tylko „reduced KV-cache size MLA gives”).

**Koszty i ograniczenia.** Maskowana forma sparse attention nadal liczy gęstą attention po wszystkich kluczach, więc oszczędza pamięć, nie obliczenia. Jakość wyboru zależy od indeksera.

**Jak przenieść do innych silników.** MLA da się obsłużyć bez nowego kernela, przedstawiając latent jako jedną głowę KV i wchłaniając projekcje w Q i wyjście. Lekcja z #24231 jest ta sama co przy Gated DeltaNet ([T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)): op fused zmniejsza bufor obliczeń o rozmiar tensora pośredniego, którego nigdy nie tworzy.

**Przydatność dla unpolar.** Brak. Warstwy attention `qwen35` to zwykłe GQA bez latentnego KV i bez wyboru kluczy.

### T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu

![T43: Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](ggml-org--llama.cpp/t43.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`c5a778891ba0`](https://github.com/ggml-org/llama.cpp/commit/c5a778891ba0ddbd4cbb507c823f970595b1adc2) op `GGML_OP_GATED_DELTA_NET` (CPU i CUDA), [`d28961d81e73`](https://github.com/ggml-org/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda) wersja fused także dla prefillu i kernel Metal, [`e30f1fdf74ea`](https://github.com/ggml-org/llama.cpp/commit/e30f1fdf74ea9238ff562901aa974c75aab6619b) stan przechowywany w transpozycji, [`a93c0ef0fa9a`](https://github.com/ggml-org/llama.cpp/commit/a93c0ef0fa9ad7b6afed0ac5245d854870b8685e) kernel SYCL, [`86632248188c`](https://github.com/ggml-org/llama.cpp/commit/86632248188c106d749fad34a1dcd237c95863d4) fused wymuszony na wszystkich backendach, [`ccd360f060a0`](https://github.com/ggml-org/llama.cpp/commit/ccd360f060a0f17b87ee0d4c5d91ee84cfdff484) usunięcie ścieżek non-fused |
| PR | [#19504](https://github.com/ggml-org/llama.cpp/pull/19504), [#20340](https://github.com/ggml-org/llama.cpp/pull/20340), [#20443](https://github.com/ggml-org/llama.cpp/pull/20443), [#20455](https://github.com/ggml-org/llama.cpp/pull/20455), [#27877](https://github.com/ggml-org/llama.cpp/pull/27877), [#32078](https://github.com/ggml-org/llama.cpp/pull/32078) |
| unpolar | **wysoka**: ten op liczy 18 z 24 warstw `qwen35` w każdym prefillu na iOS; na CPU to szeregowa rekurencja F32 po tokenach, równoległa tylko po 16 głowach, bez GEMM i bez Accelerate (karta O08) |

**Problem.** Gated DeltaNet to liniowa attention z macierzowym stanem rekurencyjnym (per głowa S_v × S_v). Zapisana z ogólnych operacji ggml warstwa dawała tysiące węzłów grafu, kopie i transpozycje stanu, a graf rósł z liczbą tokenów ubatcha.

**Mechanizm.** [#19504](https://github.com/ggml-org/llama.cpp/pull/19504) dodał `ggml_gated_delta_net(q, k, v, g, beta, state)` z kernelami CPU i CUDA. Wynik to jeden tensor F32: wyjście attention, a za nim stan końcowy. [#20340](https://github.com/ggml-org/llama.cpp/pull/20340) pozwolił backendom liczyć tym samym opem także prefill i zmienił rozgłaszanie głów Q/K, więc Q i K nie są już kopiowane przez `ggml_repeat`. [#20443](https://github.com/ggml-org/llama.cpp/pull/20443) zapisał stan w transpozycji, żeby każdy backend czytał wiersze ciągle; kernel CPU przeszedł z przemiatania kolumn (`ggml_vec_mad_f32`) na iloczyny wierszy (`ggml_vec_dot_f32`). [#27877](https://github.com/ggml-org/llama.cpp/pull/27877) ustawił `auto_fgdn = false`: w b12110 `llama-context.cpp` (linie 348–350) wpisuje na sztywno `fused_gdn_ar = fused_gdn_ch = true`, a sonda urządzenia nigdy się nie wykonuje. Stara ścieżka `build_delta_net_chunking` (bloki po 64 tokeny liczone mnożeniami macierzy) jest w b12110 martwym kodem, a [#32078](https://github.com/ggml-org/llama.cpp/pull/32078) (po b12110) ją usunął.

Kernel CPU w b12110 (`ops.cpp`, `ggml_compute_forward_gated_delta_net_f32`) przyjmuje tylko F32. Dzieli pracę po parach (głowa, sekwencja), po 4 chunki na wątek pobierane dynamicznie; tokenów nie zrównolegla. Dla każdego tokenu i głowy: skalowanie całego stanu przez `exp(g)` (`vDSP_vsmul` przy Accelerate), S_v iloczynów `ggml_vec_dot_f32` (delta = v − Sᵀk), S_v aktualizacji `ggml_vec_mad_f32` i S_v iloczynów na wyjście. Wektory NEON, bez GEMM, BLAS i SME. W HEAD pętla po tokenach jest identyczna; doszedł tylko prolog replay, nieaktywny przy `n_rs_seq = 0`.

**Efekt.**

- PR #19504: liczba węzłów grafu przy batchu 1 spadła z „6242” do „5342” (przy 512 bez zmian, „14990”).
- [`d28961d81e73`](https://github.com/ggml-org/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda) (kernel Metal z #20361): „Qwen3.5-0.8B Q4_K_M on M4 Max tg128: 170 -> 213 t/s (+25%)”.
- [`e30f1fdf74ea`](https://github.com/ggml-org/llama.cpp/commit/e30f1fdf74ea9238ff562901aa974c75aab6619b): dostęp do stanu po kolumnach „produced a 39% regression on Qwen3.5-9B (Metal, M4 Max) compared to the unfused path”, co naprawił układ w transpozycji.
- PR #20455 (SYCL, op nie spada już na CPU): Arc770 PP „90.83 -> 339.22” t/s.
- PR #32078: „With fused GDN, the graph topology is independent of the ubatch size again.”

**Koszty i ograniczenia.** Rekurencja jest szeregowa po tokenach: praca O(T · S_v²) na głowę bez równoległości wewnątrz ubatcha i bez użycia jednostek macierzowych. Wersja chunked non-fused zamieniała rekurencję na mnożenia macierzy, które mógłby wziąć BLAS, ale kosztem wielu węzłów, kopii i budżetu węzłów rosnącego z `n_tokens`. Projekt wybrał op fused wszędzie. Szybkie wersje chunked istnieją tylko na GPU (CUDA, Vulkan, Hexagon i inne, z innych grup).

**Jak przenieść do innych silników.** Rekurencję liniowej attention warto zamknąć w jednym opie, który zwraca wyjście i tylko stan końcowy, z kernelami per backend. Na CPU dla długich promptów opłaca się wewnątrz opu forma chunked (blok tokenów jako małe GEMM-y plus korekta międzyblokowa), która daje równoległość po tokenach i pracę dla jednostek macierzowych.

**Przydatność dla unpolar.** Wysoka. W b12110 każda warstwa GDN `qwen35`, w prefillu elementu i pytania, liczy ten kernel na CPU (16 głów na 4 wątki). Interpretacja z notatek: to ok. 18 G mnożeń z dodawaniem na element 960 tokenów, ok. 10% operacji projekcji warstw GDN. Ponieważ to szeregowy kod wektorowy, a projekcje idą przez Accelerate, jego udział w czasie może być dużo większy niż udział w operacjach. Kroki karty O08:

1. Zmierzyć czas per op na iPhone Air (GDN, `SSM_CONV`, projekcje BLAS).
2. Na b12110 (przed #32078, który usunął tę ścieżkę) zmienić jedną linię `llama-context.cpp:349` na `fused_gdn_ch = false` i zmierzyć ścieżkę `build_delta_net_chunking`, której mnożenia od 32 wierszy weźmie Accelerate: ms na element, pik (więcej węzłów i większy bufor obliczeń) i odczyty w granicy 0,01.
3. Jeśli forma chunked wygra czasem, ale nie pamięcią: napisać chunked kernel CPU wewnątrz opu (karta O12).

### T44. Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie

![T44: Pamięć hybrydowa i seq_cp: KV dla attention i stan rekurencyjny kopiowany przy zapisie](ggml-org--llama.cpp/t44.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`c2101a2e909a`](https://github.com/ggml-org/llama.cpp/commit/c2101a2e909ac7c08976d414e64e96c90ee5fa9e) stan rekurencyjny Mamby w komórkach cache i `seq_cp` przez `ggml_get_rows`, [`edc4a29effe7`](https://github.com/ggml-org/llama.cpp/commit/edc4a29effe716956fdfd2bc5b9cba2a6d8492f8) pamięć hybrydowa: KV i cache rekurencyjny w jednym obiekcie |
| PR | [#5328](https://github.com/ggml-org/llama.cpp/pull/5328), [#13979](https://github.com/ggml-org/llama.cpp/pull/13979) |
| unpolar | **wysoka**: stan rekurencyjny (40,4 MB) skaluje się z `n_seq_max`, a nie z `n_ctx`; na iOS element ma 0 albo 1 pytanie, więc pytanie na sekwencji 0 i `n_seq_max = 1` zdjęłyby ok. 20 MB i kopię stanu |

**Problem.** Modele hybrydowe mają dwa rodzaje pamięci: KV cache warstw attention rośnie z kontekstem, a warstwy rekurencyjne trzymają stały stan na sekwencję. Jeden typ cache nie obsłuży obu, a stanu rekurencyjnego nie da się obciąć do wcześniejszej pozycji.

**Mechanizm.** [#5328](https://github.com/ggml-org/llama.cpp/pull/5328) wprowadził dla Mamby jedną komórkę stanu na sekwencję i `seq_cp` przez `ggml_get_rows` („Using ggml_get_rows is a nice way to do copies”). [#13979](https://github.com/ggml-org/llama.cpp/pull/13979) dodał pamięć hybrydową (dziś `llama_memory_hybrid`): dwie pamięci podrzędne z filtrem warstw. Graf `qwen35` bierze `build_inp_mem_hybrid()`, a potem `get_attn()` dla 6 warstw attention i `get_recr()` dla 18 warstw GDN. W b12110 (`llama-memory-recurrent.cpp`) `seq_cp(src, dst)` zmienia tylko metadane: dopisuje sekwencję docelową do komórki źródłowej. Przy następnym `find_slot` dla tej sekwencji komórka jest współdzielona, więc dostaje nową komórkę z `src` wskazującym starą, a stan kopiuje gather w grafie pierwszego ubatcha (copy-on-write). Po stronie KV z `kv_unified` kopia to też tylko metadane komórek.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Komórek rekurencyjnych nie da się częściowo usunąć (`seq_rm` sufiksu wymaga snapshotów albo checkpointów). Cały model hybrydowy musi dzielić batch funkcją `split_equal`. Pamięć stanu rośnie liniowo z `n_seq_max`.

**Jak przenieść do innych silników.** Silnik dla modeli hybrydowych potrzebuje dwóch pamięci z jednym interfejsem sekwencji i kopii sekwencji przez metadane, z faktyczną kopią stanu odłożoną do pierwszego zapisu.

**Przydatność dla unpolar.** Wysoka. To układ pamięci z ledgera: 12,6 MB KV dla 6 warstw attention i 40,4 MB stanu rekurencyjnego dla 18 warstw GDN razy `n_seq_max` 2. Interpretacja: jedna komórka to ok. 1,07 MiB na warstwę (stan 128 × 128 × 16 głów w F32 plus stan konwolucji), czyli ok. 20,2 MB na sekwencję. `llama_memory_seq_cp` nic nie kosztuje w chwili wywołania, ale pierwszy ubatch pytania kopiuje 18 stanów, a druga sekwencja istnieje tylko po to. Na iOS element ma 0 albo 1 pytanie (D30 §30.5, A45), więc stan elementu nie jest używany ponownie. Kroki:

1. W wariancie iOS `BasalRuntime` dekodować pytanie bezpośrednio na sekwencji 0 i ustawić `n_seq_max = 1`.
2. Zmierzyć w trzech świeżych procesach pik `phys_footprint` (oczekiwany spadek o ok. 20 MB, co da miejsce na `n_ubatch` 128) i ms na element. Odczyty powinny być identyczne, bo zmienia się tylko miejsce stanu, a nie arytmetyka.
3. Porównać z alternatywą z [T34](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq), która zużywa tę samą drugą komórkę na wspólny 37-tokenowy początek promptu: tam zysk to czas (ok. 155–160 ms na element), tu pamięć (ok. 20 MB). Obu naraz nie da się mieć przy dwóch komórkach stanu.

### T45. SSM_CONV i SSM_SCAN: rekurencja Mamby w jednym opie, równe podziały ubatcha i konwolucja na CPU

![T45: SSM_CONV i SSM_SCAN: rekurencja Mamby w jednym opie, równe podziały ubatcha i konwolucja na CPU](ggml-org--llama.cpp/t45.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`c2101a2e909a`](https://github.com/ggml-org/llama.cpp/commit/c2101a2e909ac7c08976d414e64e96c90ee5fa9e) ops `ggml_ssm_conv` i `ggml_ssm_scan` dla Mamby, [`a1631e53f676`](https://github.com/ggml-org/llama.cpp/commit/a1631e53f6763e17da522ba219b030d8932900bd) `split_equal` i uproszczone ops, [`0123ff38f53d`](https://github.com/ggml-org/llama.cpp/commit/0123ff38f53d34752f29239a29d0e40a6dc4110f) sekwencyjne równe podziały dla pamięci rekurencyjnej, [`d43375ff7f73`](https://github.com/ggml-org/llama.cpp/commit/d43375ff7f73e5098837c20512aa58f4bc8edb02) podział wątków po głowach w RWKV i GLA, [`4d71b42fd87d`](https://github.com/ggml-org/llama.cpp/commit/4d71b42fd87db24b8b7c808c151b713aa4459cfd) przepisany concat na CPU |
| PR | [#5328](https://github.com/ggml-org/llama.cpp/pull/5328), [#8526](https://github.com/ggml-org/llama.cpp/pull/8526), [#16442](https://github.com/ggml-org/llama.cpp/pull/16442), [#21226](https://github.com/ggml-org/llama.cpp/pull/21226), [#31179](https://github.com/ggml-org/llama.cpp/pull/31179) |
| unpolar | **częściowa**: każda z 18 warstw GDN `qwen35` liczy `SSM_CONV` na CPU skalarnie w F32 i tworzy transponowany concat [3+T, 6144]; b12110 ma już szybki concat, ale nie ma fuzji z SiLU ani wersji NEON samej konwolucji |

**Problem.** Rekurencja SSM zapisana z ogólnych operacji ggml daje ogromne grafy (#5328: „at least 24*512=12288 nodes” dla Mamby-130M przy batchu 512) i trzyma stany pośrednie każdego tokenu w buforze obliczeń.

**Mechanizm.**

1. [#5328](https://github.com/ggml-org/llama.cpp/pull/5328): ops `ggml_ssm_conv` i `ggml_ssm_scan`. Scan to jeden op po wszystkich tokenach ubatcha, który zapisuje wyjście i tylko stan końcowy. Stan trzymany jest w komórkach cache, po jednej na sekwencję, i musi być F32 („other types than f32 ... don't [work], because of the operators used”).
2. [#8526](https://github.com/ggml-org/llama.cpp/pull/8526): `split_equal`, czyli każda sekwencja w ubatchu ma tyle samo nowych tokenów, ciągłe sloty stanu i uproszczone ops, które to zakładają. [#16442](https://github.com/ggml-org/llama.cpp/pull/16442): pamięć rekurencyjna i hybrydowa używają sekwencyjnych identyfikatorów w równym podziale („Split KV cache requires the sequence ids in an ubatch to be sequential”).
3. [#21226](https://github.com/ggml-org/llama.cpp/pull/21226): `RWKV_WKV6`, `GATED_LINEAR_ATTN` i `RWKV_WKV7` dostają `n_tasks = MIN(n_threads, n_heads)` i równy podział głów („The logic was incorrectly handling `nth > HEADS`”). Wszystkie rekurencyjne ops na CPU dzielą pracę po głowach albo kanałach, żaden po tokenach.
4. [#31179](https://github.com/ggml-org/llama.cpp/pull/31179): concat na CPU przepisany jako jeden kernel wierszowy na wszystkich wątkach, z kaflami po 32 wiersze dla transponowanych źródeł, czyli właśnie dla wejścia konwolucji delta-net.

W b12110 i HEAD `ggml_compute_forward_ssm_conv_f32` jest identyczny: tylko F32, statyczny podział kanałów między wątki, skalarny iloczyn 4 współczynników (komentarz: „not using ggml_vec_dot_f32, because its sum is in double precision”). W grafie `qwen35` przed nim stoi `ggml_concat(conv_states, ggml_transpose(qkv_mixed))`, który materializuje [3+T, 6144] w F32, potem kopia ostatnich 3 kolumn do cache i osobny `ggml_silu`. Fuzji `SSM_CONV` z SiLU nie ma na CPU nawet w HEAD, mają ją CUDA, Metal ([T53](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)), Vulkan i SYCL.

**Efekt.**

- [`c2101a2e909a`](https://github.com/ggml-org/llama.cpp/commit/c2101a2e909ac7c08976d414e64e96c90ee5fa9e) (Mamba, CPU, laptop autora): „fuse more steps of the SSM scan in the ggml_ssm_scan operator. This increases performance on CPU by around 30% for prompt processing, and by around 20% for text generation”; „reduce memory usage of ggml_ssm_scan. From 290.37 MiB to 140.68 MiB of CPU compute buffer size with Mamba 3B with a batch size of 512”; `ggml_ssm_conv` „further reduces the size of the CPU compute buffer from 140.68 MiB to 103.20 MiB”.
- PR #31179 (CPU 32 wątki): „the delta-net conv input concat goes from 22.4 ms to 0.14 ms”, „Qwen3.6-35B-A3B Q8_0 CPU only: pp512 125 -> 146 t/s”.

**Koszty i ograniczenia.** Każda rekurencja to ręcznie pisany kernel na każdy backend. Równe podziały ograniczają kształt ubatchy. Podział po głowach lub kanałach ogranicza użyteczną liczbę wątków do liczby głów.

**Jak przenieść do innych silników.** Jeden op na rekurencję, zwracający tylko wyjście i stan końcowy, utrzymuje mały graf i mały bufor obliczeń. Konwolucja przyczynowa (causal conv) powinna czytać okno wejścia wprost, bez materializacji transpozycji, i łączyć się z aktywacją w tym samym przejściu.

**Przydatność dla unpolar.** Częściowa. `SSM_CONV` działa w każdej z 18 warstw GDN w prefillu elementu i pytania. Interpretacja: concat [3+T, 6144] w F32 to ok. 1,6 MB przy T = 64 i 3,2 MB przy T = 128 na warstwę, czytany potem przez skalarną pętlę, a SiLU przechodzi po wyniku jeszcze raz. Udziału tych operacji w czasie elementu nikt nie zmierzył. Kroki:

1. W profilu per op (karta O08) zmierzyć `CONCAT`, `SSM_CONV` i `SILU` w warstwach GDN.
2. Jeśli ich udział jest wyraźny, w kopii llama.cpp (karta O12) napisać kernel CPU `SSM_CONV` z SiLU, który czyta okno z `qkv_mixed` bez transponowanego concatu i liczy kanały wektorami NEON. Zmierzyć ms na element i odczyty w granicy 0,01.

### T46. Porządki w grafie Qwen3-Next i Qwen3.5: mniej kopii, transpozycji i powtórzeń

![T46: Porządki w grafie Qwen3-Next i Qwen3.5: mniej kopii, transpozycji i powtórzeń](ggml-org--llama.cpp/t46.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`746f9ee88941`](https://github.com/ggml-org/llama.cpp/commit/746f9ee88941c2f259268c484fe8278375387081) `SSM_A_NOSCAN` jako zwykłe mnożenie, bez splitów, [`a5251ca11d23`](https://github.com/ggml-org/llama.cpp/commit/a5251ca11d2317d93a7b6da4217483f4e83beb3d) osobna ścieżka autoregresywna, [`506bb6e01009`](https://github.com/ggml-org/llama.cpp/commit/506bb6e01009058f35558474cf987eeb56361782) kolejność QKVZ ustalana przy konwersji i mniej kopii, [`1725e316c1a7`](https://github.com/ggml-org/llama.cpp/commit/1725e316c1a780759ec134ca5a2999f4d53ce273) widoki zamiast `ggml_cont`, [`3c8521c4f59a`](https://github.com/ggml-org/llama.cpp/commit/3c8521c4f59a07302076dc5d41424bb3a25777d8) reshape zamiast kopii dla alfy, [`839a572a4cde`](https://github.com/ggml-org/llama.cpp/commit/839a572a4cdecdb80d211297b8e7d7323a6e99d2) wyjście GDN jako macierz 2D |
| PR | [#17587](https://github.com/ggml-org/llama.cpp/pull/17587), [#17996](https://github.com/ggml-org/llama.cpp/pull/17996), [#18683](https://github.com/ggml-org/llama.cpp/pull/18683), [#19375](https://github.com/ggml-org/llama.cpp/pull/19375), [#20640](https://github.com/ggml-org/llama.cpp/pull/20640), [#30823](https://github.com/ggml-org/llama.cpp/pull/30823) |
| unpolar | **częściowa**: zmiany są w b12110, ale większość dotyczyła ścieżek non-fused, nieosiągalnych w b12110; na CPU w prefillu `qwen35` zostają tylko reshape alfy i rozgłaszanie Q/K w opie fused, a `SSM_A_NOSCAN` ma znaczenie dla Metalu na Macu |

**Problem.** Pierwszy graf Qwen3-Next przepisywał referencję z PyTorcha: dużo `ggml_cont`, transpozycji, `ggml_repeat` i konkatenacji wokół matematyki delta-net. Każda taka operacja to pełna kopia tensora i osobne miejsce w buforze obliczeń. Do tego jedna waga trafiała na CPU i dzieliła graf na wiele splitów.

**Mechanizm.**

1. [#17587](https://github.com/ggml-org/llama.cpp/pull/17587): `LLM_TENSOR_SSM_A_NOSCAN` mapowany na `GGML_OP_MUL`, więc waga `ssm_a` trafia na GPU („otherwise it's put on the CPU which recursively poisons all other layers, leading to splits”). `qwen35` też jej używa.
2. [#17996](https://github.com/ggml-org/llama.cpp/pull/17996): osobny `build_delta_net_autoregressive` dla jednego tokenu, który „short circuits all the recurrent computations”.
3. [#18683](https://github.com/ggml-org/llama.cpp/pull/18683): wagi QKVZ ułożone w potrzebnej kolejności już przy konwersji (bez permutacji w czasie działania), usunięte zbędne `ggml_repeat`, transpozycje i `ggml_cont`, `mul_mat(k, q)` wyciągnięte przed pętlę po chunkach.
4. [#19375](https://github.com/ggml-org/llama.cpp/pull/19375): „Rewording the ggml compute graph to avoid too many unnecessary copies”: widoki permutacji zamiast `ggml_cont_4d`, bez konkatenacji w chunkowaniu, maski budowane raz.
5. [#20640](https://github.com/ggml-org/llama.cpp/pull/20640): w `qwen35` `ggml_cont_3d(alpha)` → `ggml_reshape_3d(alpha)`, czyli jeden węzeł kopii mniej na warstwę GDN. [#30823](https://github.com/ggml-org/llama.cpp/pull/30823): wyjście GDN jako macierz 2D, żeby `ssm_out` był jednym mnożeniem 2D przy decode wielu sekwencji.

Większość tych zmian dotyczyła budowniczych non-fused, które w b12110 są martwym kodem, bo prefill i decode idą przez op fused ([T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)).

**Efekt.**

- PR #18683 (Mac Studio M3, „Metal,BLAS”, 24 wątki, qwen3next 80B.A3B F16): „pp512 790.87” → „965.15”, „tg128 22.33” → „28.87”. Sama zmiana kolejności QKVZ dała „only 1% improvement in pp512”.
- PR #19375 (M2 Ultra, qwen3next 80B.A3B): Q4_0 „pp512 930.70 -> 1125.73 (1.21)”, „pp2048 1049.91 -> 1352.31 (1.29)”, „tg32 38.02 -> 50.39 (1.33)”; Q8_0 „pp512 928.72 -> 1113.64 (1.20)”; DGX Spark Q8_0 „pp2048 1009.43 -> 1246.61 (1.23)”.
- PR #17996: „roughly a 40% bump in token generation speed” (bez sprzętu). PR #20640: „Gives a small TG boost ~1%”. PR #17587: „massively reduces the number of splits” (bez liczb).

**Koszty i ograniczenia.** Widoki zamiast kopii wymagają operacji, które przyjmują wejścia nieciągłe; nie wszystkie backendy to potrafią (#18683 przywrócił `ggml_concat`, bo „may not work on other backend”).

**Jak przenieść do innych silników.** Przy przenoszeniu modelu z PyTorcha warto policzyć węzły kopii (`cont`, transpozycje, powtórzenia, konkatenacje) i zastąpić je widokami albo ustalić układ wag przy konwersji. Jedna waga przypisana do złego urządzenia potrafi pociąć cały graf na splity.

**Przydatność dla unpolar.** Częściowa. Wszystko jest w b12110, ale prefill `qwen35` na CPU korzysta tylko z reshape alfy (mały tensor: liczba głów × T) i z rozgłaszania Q/K w opie fused bez `ggml_repeat`. `SSM_A_NOSCAN` ma znaczenie na Macu, gdzie waga na CPU pocięłaby graf Metal; na iPhonie niczego nie zmienia. Krok: w profilu per op (karta O08) policzyć węzły `CPY`, `CONT` i `CONCAT` w warstwie GDN. Największy pozostały kandydat to transponowany concat wejścia konwolucji ([T45](#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu)).

### T47. Kopie stanu rekurencyjnego w grafie: jeden gather, mniej splitów i odczyt w miejscu

![T47: Kopie stanu rekurencyjnego w grafie: jeden gather, mniej splitów i odczyt w miejscu](ggml-org--llama.cpp/t47.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`66625a59a54d`](https://github.com/ggml-org/llama.cpp/commit/66625a59a54d0a7504eda4c4e83abfcd83ba1cf8) widoki `s_copy` budowane raz na graf, [`436f6f89e1e5`](https://github.com/ggml-org/llama.cpp/commit/436f6f89e1e581249900b37a5b8a12a36a6d0912) jeden gather wszystkich stanów, [`7b74cb92d673`](https://github.com/ggml-org/llama.cpp/commit/7b74cb92d67384373e87512f4ffd2dbef756b944) odczyt stanu w miejscu zamiast kopii |
| PR | [#14825](https://github.com/ggml-org/llama.cpp/pull/14825), [#29856](https://github.com/ggml-org/llama.cpp/pull/29856), [#30139](https://github.com/ggml-org/llama.cpp/pull/30139) |
| unpolar | **częściowa**: w b12110 każda warstwa GDN przenosi stan 1 MiB do trzech razy na ubatch; #30139 (po b12110) usuwa gather dla ubatchy 2..N, ale w PR prefill się nie zmienił (pp512 ×1,001), a bufor obliczeń nie maleje |

**Problem.** Każda warstwa rekurencyjna musi na początku ubatcha wczytać stan swojej sekwencji z cache, a na końcu zapisać nowy. Gdy ten odczyt jest kopią (gather do bufora obliczeń), a każda warstwa buduje go osobno, graf ma dodatkowe kopie i splity.

**Mechanizm.**

1. [#14825](https://github.com/ggml-org/llama.cpp/pull/14825): dwa widoki `s_copy` (`s_copy_main`, `s_copy_extra`) powstają raz na graf w `llm_graph_input_rs`, a nie w każdym `build_rs`. Wcześniej każdy widok wejścia hosta w każdej warstwie był osobnym wejściem splitu.
2. [#29856](https://github.com/ggml-org/llama.cpp/pull/29856): jeden `ggml_get_rows(states, s_copy)` zbiera wszystkie potrzebne stany, a stany ubatcha i dodatkowe są jego widokami, więc rezerwacja na najgorszy przypadek obejmuje każdy split. Wcześniej nieciągły układ komórek „forced a graph reallocation at an unchanged node count, which aborts under GGML_SCHED_NO_REALLOC”.
3. [#30139](https://github.com/ggml-org/llama.cpp/pull/30139) (po b12110): gdy stany już leżą we właściwych komórkach (`get_rs_in_place()`), czytający dostają `ggml_view_2d` wierszy cache zamiast zebranej kopii. Węzły gather i move zostają, ale z zerową liczbą wierszy, więc „graph shape is maintained throughout”. `get_rs_in_place()` zwraca fałsz przy rezerwacji, przy snapshotach, dla nowej sekwencji (komórka do wyzerowania) i zaraz po copy-on-write z `seq_cp` ([T44](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)).

W b12110 `build_rs()` zawsze robi `ggml_get_rows(states, state_copy)`, a warstwa GDN czyta widok tej kopii. Na warstwę i ubatch stan 1 MiB przechodzi więc przez trzy kopie: gather z cache do bufora obliczeń, `memcpy` stanu do wyjścia wewnątrz opu GDN i `ggml_cpy` nowego stanu z powrotem do cache. Do tego dochodzi gather stanu konwolucji 72 KiB.

**Efekt.**

- PR #30139 (RTX 5090, CUDA, `-p 512 -n 128 -fa on`): „Qwen3.5-0.8B Q8_0 | pp512 | 45565.10 | 45624.47 | 1.001”, „tg128 | 696.31 | 714.91 | 1.027”. Koszt usuniętej kopii: „Per token, this copy act took 209 microseconds on a 27B model, 108 microseconds on 35B-A3B, and 53 microseconds on a 0.8B model”.
- PR #29856: „The output is bit-exact and decode speed is unchanged.”
- PR #14825 (RTX 3080, Granite-4.0-Tiny Q8_0): „graph splits = 17” → „3”, S_TG „90.22” → „100.49” t/s przy PP 128.

**Koszty i ograniczenia.** Odczyt w miejscu wymaga, żeby wszyscy czytający stary stan policzyli się przed zapisem nowego, co jest ograniczeniem kolejności w grafie. Węzeł gather i jego miejsce w buforze zostają (rezerwacja przyjmuje najgorszy przypadek), więc zmiana oszczędza przepustowość pamięci, nie pamięć.

**Jak przenieść do innych silników.** Stan rekurencyjny powinien być czytany wprost z cache, a kopia potrzebna tylko wtedy, gdy sekwencja zmienia komórkę (nowa sekwencja, rozgałęzienie). Kształt grafu można zachować, zmniejszając kopię do zera wierszy zamiast usuwać węzeł.

**Przydatność dla unpolar.** Częściowa. Interpretacja: przy 18 warstwach #30139 oszczędza ok. 19 MiB odczytu i 19 MiB zapisu na każdy ubatch elementu poza pierwszym, czyli przy przepustowości pamięci telefonu znacznie poniżej 1 ms na ubatch. Pomiar z PR potwierdza, że prefill tego nie odczuwa. Kopia po `seq_cp` w pierwszym ubatchu pytania zostaje także w HEAD. Krok: brak osobnego. Zmiana przyjdzie z przesunięciem pinu, a jeśli iOS przejdzie na pytanie na sekwencji 0 z `n_seq_max = 1` ([T44](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)), pytanie także będzie czytać stan w miejscu.

### T48. Scalone projekcje przy konwersji GGUF: QKV z bramką i beta z alfa w jednym GEMM

![T48: Scalone projekcje przy konwersji GGUF: QKV z bramką i beta z alfa w jednym GEMM](ggml-org--llama.cpp/t48.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`2280f0fd163b`](https://github.com/ggml-org/llama.cpp/commit/2280f0fd163b03d4331d49e08460f66502e35854) scalanie wag czytających te same aktywacje (qwen4exp), [`3ba1ce0e28d9`](https://github.com/ggml-org/llama.cpp/commit/3ba1ce0e28d991800e1585b7d3533f77213939d6) to samo dla Qwen3.5 |
| PR | [#31028](https://github.com/ggml-org/llama.cpp/pull/31028), [#32102](https://github.com/ggml-org/llama.cpp/pull/32102) |
| unpolar | **częściowa**: wymaga przesunięcia pinu i GGUF przekonwertowanego konwerterem z HEAD, a przy dzisiejszym BLAS-ie scalona macierz QKV+Z (8192 × 1024) stałaby się największą wagą, więc powiększyłaby bufor F32 Accelerate |

**Problem.** Kilka projekcji czyta te same aktywacje: w warstwie GDN `qwen35` QKV i bramka Z oraz beta i alfa. Osobne mnożenia to osobne uruchomienia kernela i osobne przejścia po aktywacjach, a bardzo małe macierze (16 wyjść) słabo wykorzystują sprzęt.

**Mechanizm.** [#31028](https://github.com/ggml-org/llama.cpp/pull/31028) (dla qwen4exp) i [#32102](https://github.com/ggml-org/llama.cpp/pull/32102) (dla Qwen3.5, po b12110): konwerter skleja wagi czytające te same aktywacje. Dla Qwen3.5 powstają `blk.N.attn_qkv_gate` = [QKV | Z] (`{n_embd, 2*key_dim + 2*value_dim}`) i `blk.N.ssm_beta_alpha` = [beta | alfa] (`{n_embd, 2*n_v_heads}`). `qwen35.cpp` w HEAD liczy wtedy jedno `build_lora_mm` i bierze wyniki przez widoki, bez kopii. Ze starym GGUF używa osobnych tensorów jak w b12110.

**Efekt.** PR #31028: „Using the new GGUF is +7% TG and +5% prefill for me on my setup” (sprzęt nie podany). PR #32102 nie podaje pomiarów.

**Koszty i ograniczenia.** Zysk wymaga ponownej konwersji modelu. Jedna szersza macierz wag to też większa porcja pamięci tam, gdzie backend przetwarza całe macierze naraz.

**Jak przenieść do innych silników.** Projekcje z tego samego wejścia warto skleić w jedną macierz przy konwersji i rozdzielać wynik widokami. Silnik, który dekwantyzuje całe macierze przed GEMM-em, musi wtedy przeliczyć rozmiar bufora roboczego.

**Przydatność dla unpolar.** Częściowa. Interpretacja: w warstwie GDN pary to 1024 → 6144 (QKV) z 1024 → 2048 (Z) oraz 1024 → 16 z 1024 → 16 (beta i alfa). Dziś beta i alfa mają po 16 wyjść, więc liczy je CPU poniżej progu BLAS-u; po scaleniu 32 wyjścia spełnią próg `min_batch = 32` i trafią do Accelerate. Scalone QKV+Z ma 8192 × 1024 wag, czyli 33,6 MB w F32 wobec 25,2 MB dla dzisiejszego `wqkv` (6144 × 1024). Bufor roboczy BLAS-u rośnie do największej wagi ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), więc przy dzisiejszym buildzie pik na iOS wzrósłby o ok. 8,4 MB przy marginesie 11,1 MB. Scalenie zmienia tylko układ wag, nie ich wartości. Kroki:

1. Rozważać je tylko razem z kartą O07 (bez BLAS-u, [T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)) albo z BLAS-em liczonym w plastrach (karta O12).
2. Wtedy przekonwertować `pico-t` konwerterem z HEAD (przycięcie słownika jest dozwoloną pochodną) i zmierzyć ms na element, pik `phys_footprint` i odczyty w granicy 0,01.

### T49. Rollback stanu rekurencyjnego dla speculative decoding: snapshoty stanu, potem replay

![T49: Rollback stanu rekurencyjnego dla speculative decoding: snapshoty stanu, potem replay](ggml-org--llama.cpp/t49.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`230ea9d21432`](https://github.com/ggml-org/llama.cpp/commit/230ea9d214320c5e79cc8166ed708ac60514c71e) `n_keep_tail` w `split_equal`, [`1692f9e50bb2`](https://github.com/ggml-org/llama.cpp/commit/1692f9e50bb20fd96b963af38a282daf78feea64) snapshoty stanu w `ggml_ssm_scan`, [`b74298c109c1`](https://github.com/ggml-org/llama.cpp/commit/b74298c109c107494b792c30af4bb8fa0ce1eb2f) okna konwolucji zapisywane jednym `set_rows`, [`d35dc4d9e682`](https://github.com/ggml-org/llama.cpp/commit/d35dc4d9e6827db8e08426a2340d8a71ea863cd9) replay zamiast rollbacku w GDN |
| PR | [#25278](https://github.com/ggml-org/llama.cpp/pull/25278), [#26623](https://github.com/ggml-org/llama.cpp/pull/26623), [#30878](https://github.com/ggml-org/llama.cpp/pull/30878), [#31669](https://github.com/ggml-org/llama.cpp/pull/31669) |
| unpolar | **brak**: unpolar nie generuje tokenów, więc nie wycofuje draftów (`n_rs_seq = 0`); w b12110 i HEAD ta ścieżka jest nieaktywna i nic nie kosztuje |

**Problem.** W speculative decoding ([T73](#t73-drafting-z-cech-modelu-docelowego-mtp-eagle3-dflash-i-dspark)) odrzucone tokeny draftu wystarczy w warstwach attention usunąć z KV cache, ale stanu rekurencyjnego nie da się obciąć do wcześniejszej pozycji.

**Mechanizm.**

1. [#25278](https://github.com/ggml-org/llama.cpp/pull/25278): `n_keep_tail` w `split_equal`, żeby ostatnie `n_rs_seq + 1` tokenów każdej sekwencji trafiło do jednego ubatcha.
2. [#26623](https://github.com/ggml-org/llama.cpp/pull/26623) (Mamba, Nemotron): `ggml_ssm_scan` zapisuje K snapshotów stanu, po jednym na token draftu, więc można wrócić do ostatniego przyjętego.
3. [#30878](https://github.com/ggml-org/llama.cpp/pull/30878): okna konwolucji do rollbacku zapisywane jednym `ggml_set_rows` z indeksem slotu wypełnianym na hoście.
4. [#31669](https://github.com/ggml-org/llama.cpp/pull/31669) (po b12110): Gated DeltaNet trzyma jeden zatwierdzony stan i wejścia (k, v, g, beta, kolumny konwolucji) ostatniego krótkiego ubatcha. Następne `ggml_gated_delta_net_ext` najpierw odtwarza zachowane tokeny wewnątrz opu, a potem liczy nowe.

W b12110 op GDN ma parametr K (liczbę slotów snapshotów). Przy `n_rs_seq = 0` K = 1 i kernel zapisuje od razu stan końcowy.

**Efekt.**

- PR #31669 (RTX PRO 6000, Qwen3.8-27B Q8_0): stan rekurencyjny na sekwencję „n_rs_seq 3 | 598.5 MiB | 163.2 MiB | 73%”, „7 | 1197.0 MiB | 176.8 MiB | 85%”; weryfikacja 32 sekwencji naraz „+34.5%”; „Prefill | pp512 / pp2048 | -0.1 / -0.3%”.
- #30878: „Provides a 1-2% speed-up due to less copying of the conv state” (bez sprzętu).

**Koszty i ograniczenia.** Snapshoty mnożą pamięć stanu przez liczbę tokenów draftu, a replay przenosi koszt do następnego wywołania, bo zatwierdzone tokeny liczy się drugi raz.

**Jak przenieść do innych silników.** Zamiast K kopii stanu tańsze jest zachowanie wejść ostatnich tokenów i odtworzenie ich w następnym kroku: pamięć rośnie wtedy z liczbą tokenów razy szerokość wejścia, a nie razy rozmiar stanu.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów i ma `n_rs_seq = 0`, więc ta ścieżka nic nie kosztuje (w HEAD kernel CPU pomija prolog replay bez wejść replay).

### T50. Backend Metal: cały graf na GPU Apple i bufory współdzielone bez kopii wag

![T50: Backend Metal: cały graf na GPU Apple i bufory współdzielone bez kopii wag](ggml-org--llama.cpp/t50.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`ecb217db4fcf`](https://github.com/ggml-org/llama.cpp/commit/ecb217db4fcfa3880300ad08531a5fb6bb142d45) pierwszy backend Metal: graf w jednym command bufferze, [`9d0693bce380`](https://github.com/ggml-org/llama.cpp/commit/9d0693bce38013364b1042568d9083353bfff48f) bufory współdzielone przez `newBufferWithBytesNoCopy` zamiast kopii wag, [`bf83bff6742c`](https://github.com/ggml-org/llama.cpp/commit/bf83bff6742c0f1795b4c18695a13a34ac7adf62) prefill na Metalu zamiast na CPU i Accelerate, [`0f0a3c285113`](https://github.com/ggml-org/llama.cpp/commit/0f0a3c2851134d49955f3c85afbb0b1bb47c3e07) typy buforów Shared, Private i Mapped, [`9dcd200d57bc`](https://github.com/ggml-org/llama.cpp/commit/9dcd200d57bc6f05a59a6a8df361d5d183af4124) scratch opów w buforze obliczeń zamiast pul `MTLHeap`, [`915dc6d38c9b`](https://github.com/ggml-org/llama.cpp/commit/915dc6d38c9b7545745f7ef71d7f6bd4103103bb) `@autoreleasepool` przy inicjalizacji, [`fe2120bc9db2`](https://github.com/ggml-org/llama.cpp/commit/fe2120bc9db242c4349a6f71810af1cd52ee8580) `@autoreleasepool` przy zwalnianiu buforów, [`13b4d7135a63`](https://github.com/ggml-org/llama.cpp/commit/13b4d7135a6351f81e1eccf6361a4eafd50350eb) zwalnianie tymczasowych buforów transferu |
| PR | [#1642](https://github.com/ggml-org/llama.cpp/pull/1642), [#1696](https://github.com/ggml-org/llama.cpp/pull/1696), [#2615](https://github.com/ggml-org/llama.cpp/pull/2615), [#15906](https://github.com/ggml-org/llama.cpp/pull/15906), [#15966](https://github.com/ggml-org/llama.cpp/pull/15966), [#27758](https://github.com/ggml-org/llama.cpp/pull/27758), [#27883](https://github.com/ggml-org/llama.cpp/pull/27883), [#29777](https://github.com/ggml-org/llama.cpp/pull/29777) |
| unpolar | **częściowa**: na Macu Metal liczy cały graf `qwen35` z KV cache na zmapowanych wagach bez drugiej kopii, a częściowy graf był już 1,5 raza szybszy od buildu bez Metalu (M24); na iOS Metal jest wyłączony (74–76 MB za samo linkowanie) |

**Problem.** Na Apple Silicon llama.cpp liczył początkowo wszystko na CPU. GPU Apple dzieli z CPU jedną pamięć (unified memory), ale backend GPU potrzebuje kerneli dla każdego opu i sposobu na podanie wag bez drugiej kopii modelu obok stron zmapowanych przez mmap ([T5](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)).

**Mechanizm.**

1. [#1642](https://github.com/ggml-org/llama.cpp/pull/1642): `ggml_metal_graph_compute()` liczy cały `ggml_cgraph` w jednym command bufferze i czeka na koniec (`waitUntilCompleted`). Były tylko kernele mat-vec Q4_0 i F16, wagi były kopiowane (`newBufferWithBytes`), a dla mnożeń macierz × macierz, czyli promptu, „we don't have an efficient implementation yet, so we fallback to the CPU / ANE”.
2. [#1696](https://github.com/ggml-org/llama.cpp/pull/1696): `newBufferWithBytesNoCopy(..., MTLResourceStorageModeShared, deallocator:nil)` owija istniejącą pamięć zamiast ją kopiować; znika synchronizacja KV cache między CPU i GPU przy każdym przebiegu.
3. [#2615](https://github.com/ggml-org/llama.cpp/pull/2615): własny `kernel_mul_mm` ([T51](#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)) i koniec warunku `N == 1`, więc prefill też idzie na Metal.
4. [#15906](https://github.com/ggml-org/llama.cpp/pull/15906): backend asynchroniczny ([T52](#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)) i typy buforów Shared (pamięć hosta), Private (GPU bez unified memory) i Mapped (zmapowany plik).
5. [#15966](https://github.com/ggml-org/llama.cpp/pull/15966): zamiast pul `MTLHeap` „we expand the `dst` tensors with enough space to write the necessary scratch data”, więc scratch opów mieści się w buforze obliczeń planowanym przy tworzeniu kontekstu ([T6](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)).
6. [#27758](https://github.com/ggml-org/llama.cpp/pull/27758), [#27883](https://github.com/ggml-org/llama.cpp/pull/27883) i [#29777](https://github.com/ggml-org/llama.cpp/pull/29777) usunęły wycieki: obiekty „autoreleased with no pool in place - just leaking” i bufory transferu ścieżki Private.

W b12110 (`ggml-metal-device.m`) `use_shared_buffers = has_unified_memory`. `ggml_metal_buffer_map` owija zmapowany GGUF przez `newBufferWithBytesNoCopy` z `MTLResourceStorageModeShared`, a mapowanie większe niż `maxBufferLength` dzieli na nakładające się widoki. KV cache, stan rekurencyjny i bufor obliczeń to `vm_allocate` plus `NoCopy`. Rejestracja backendu (`ggml_backend_metal_reg`) od razu wywołuje `ggml_metal_device_init`, które kompiluje biblioteki shaderów ([T56](#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu)) i uruchamia residency sets ([T55](#t55-residency-sets-i-heartbeat-wagi-utrzymywane-w-pamięci-gpu-między-żądaniami)). HEAD działa tak samo.

**Efekt.**

- PR #1696 (bez pomiarów czasu): „With this change, I'm no longer seeing any swapping or odd/corrupted output.”
- PR #15906 (starsza rewizja, układ niepodany), wymuszone bufory Private na Apple Silicon: „gemma3 4B Q4_0 | tg64 | 124.07 | 94.34 | 0.76”.

**Koszty i ograniczenia.** `newBufferWithBytesNoCopy` wymaga wyrównania do strony (PR #1696: „newBufferWithBytesNoCopy requires a page-aligned source buffer. This seems to be the case with mmap”), a pojedynczy bufor ma limit `maxBufferLength`. Przed #27758 i #27883 inicjalizacja i zwalnianie buforów zostawiały wycieki, co szkodziło aplikacjom wielokrotnie tworzącym i zwalniającym konteksty. Urządzenie inicjalizuje się przy rejestracji backendu, także gdy żadna warstwa nie trafia na GPU.

**Jak przenieść do innych silników.** Na GPU z unified memory zmapowany plik modelu można owinąć buforem GPU bez kopii, jeśli dane tensorów są wyrównane do stron. Scratch opów lepiej wliczyć w bufor obliczeń planowany przed pierwszym przebiegiem, a prefill też liczyć na GPU, żeby nie synchronizować KV cache między urządzeniami.

**Przydatność dla unpolar.** Częściowa, bo pomaga tylko buildowi macOS, w którym Metal liczy wszystkie warstwy i KV cache i musi pobić build CPU w p95 w granicach 730 MB i 0,01 (D30). M24: footprint 330,6 MB, a Metal z częściowym grafem był 1,5 raza szybszy od buildu bez Metalu. W b12110 na M4 GGUF Q8_0 (811 843 104 bajty) zostaje w stronach mmap, a Metal dokłada tylko KV cache, stan rekurencyjny i bufor obliczeń. Na iOS Metal jest wyłączony: samo linkowanie kosztowało 74–76 MB przy zerze warstw na GPU, a na iPadzie Metal nie zwrócił pierwszych logitów. Interpretacja: w b12110 już rejestracja backendu kompiluje wszystkie biblioteki shaderów i uruchamia heartbeat residency sets, niezależnie od liczby warstw na GPU; żaden commit nie mierzy pamięci tych obiektów, więc nie wiadomo, jaką część 74–76 MB wyjaśniają. Kroki:

1. Na MacBooku Air M4 z buildem Metal b12110 sprawdzić w logu startu, że żaden op `qwen35` nie spada na CPU (`splits` w linii `graph:` oraz „KV buffer”, „RS buffer” i „compute buffer” dla Metal); M24 mierzył jeszcze częściowy graf.
2. W trzech świeżych procesach zmierzyć p95 czasu elementu wobec buildu CPU, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01.

### T51. Mnożenia macierzy na Metalu: simdgroup mul_mm, few-row MMA, mat-vec i kernele Q8_0

![T51: Mnożenia macierzy na Metalu: simdgroup mul_mm, few-row MMA, mat-vec i kernele Q8_0](ggml-org--llama.cpp/t51.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`bf83bff6742c`](https://github.com/ggml-org/llama.cpp/commit/bf83bff6742c0f1795b4c18695a13a34ac7adf62) `kernel_mul_mm` na macierzach simdgroup zamiast MPS, [`d67777c202c0`](https://github.com/ggml-org/llama.cpp/commit/d67777c202c03bcb74372690599ef3c03affb3ba) kernele Q8_0, [`f31b6f4e2d6d`](https://github.com/ggml-org/llama.cpp/commit/f31b6f4e2d6def3c0bd7c75f75c0c1e8698e0589) kernel f16 × f32 i strojenie prefillu, [`8ef78e644f55`](https://github.com/ggml-org/llama.cpp/commit/8ef78e644f559db4e8716b59bf76b8e11619337d) `dequantize_q8_0` na `packed_char4`, [`a3a1c4747fdc`](https://github.com/ggml-org/llama.cpp/commit/a3a1c4747fdc0dcad40b3946108b89375d9a7d0e) few-row MMA dla 2–16 wierszy |
| PR | [#2615](https://github.com/ggml-org/llama.cpp/pull/2615), [#2763](https://github.com/ggml-org/llama.cpp/pull/2763), [#3084](https://github.com/ggml-org/llama.cpp/pull/3084), [#27370](https://github.com/ggml-org/llama.cpp/pull/27370), [#29869](https://github.com/ggml-org/llama.cpp/pull/29869) |
| unpolar | **częściowa**: na Macu każde mnożenie wag Q8_0 w prefillu elementu i pytania (powyżej 16 tokenów) liczy `kernel_mul_mm_q8_0_f32`; na iOS te kernele nie działają, bo Metal jest wyłączony |

**Problem.** Prefill to mnożenia wag przez setki wierszy aktywacji. Kernel mat-vec czyta każdą wagę osobno dla każdego wiersza, więc przy wielu tokenach potrzebny jest GEMM z kafelkami, który używa wczytanej wagi wielokrotnie. Do sierpnia 2023 Metal liczył tylko pojedyncze tokeny (mnożenia F32 × F32 przez MPS), a prompty szły na CPU ([T50](#t50-backend-metal-cały-graf-na-gpu-apple-i-bufory-współdzielone-bez-kopii-wag)).

**Mechanizm.**

1. [#2615](https://github.com/ggml-org/llama.cpp/pull/2615) usunął MPS i dodał `kernel_mul_mm` dla F16 i wszystkich typów kwantyzacji na `simdgroup_half8x8`/`simdgroup_float8x8`: kafelek 64 × 32 wyjść, krok K 32, 128 wątków, kafelki w pamięci threadgroup. Działa od rodziny Apple7 (M1, A14) przy `ne00 % 32 == 0` i więcej niż jednym wierszu.
2. [#2763](https://github.com/ggml-org/llama.cpp/pull/2763): `block_q8_0` w MSL, `dequantize_q8_0`, mat-vec `kernel_mul_mat_q8_0_f32`, `kernel_mul_mm_q8_0_f32` i `get_rows_q8_0`.
3. [#3084](https://github.com/ggml-org/llama.cpp/pull/3084): kernel f16 × f32 dla nieciągłego K × Q i drobniejsze strojenie; „For PP the lion share of the speedup comes from the new `f16 x f32` matrix multiplication kernel”.
4. [#27370](https://github.com/ggml-org/llama.cpp/pull/27370): `dequantize_q8_0` i `dequantize_q8_0_t4` czytają `packed_char4` i zamieniają 4 bajty int8 naraz zamiast 16 pojedynczych odczytów.
5. [#29869](https://github.com/ggml-org/llama.cpp/pull/29869): few-row MMA (`kernels/mul_mv_mma.metal`) dla 2–16 wierszy aktywacji na macierzach 8 × 8: każda waga jest dekwantyzowana raz dla wszystkich wierszy, a simdgroups dzielą K; osobne kernele dla Q4_0, Q8_0 i Q5_K, plus fuzja MUL_MAT + ADD.

W b12110 `ggml_metal_op_mul_mat` wybiera kolejno: podpowiedź FWHT, few-row MMA (`has_simdgroup_mm` i 2–16 wierszy dla Q8_0; kernel BLK do 8 wierszy, ścieżka ogólna dla 9–16), `mul_mv_ext` (dla Q8_0 przesłonięte przez MMA), `mul_mm` (`ne00 >= 64`, więcej niż 8 wierszy, bez transpozycji) i mat-vec. `kernel_mul_mm` ma nadal kafelek 64 × 32 i krok K 32. W `kernel_mul_mm_q8_0_f32` wagi trafiają do pamięci threadgroup jako `half`, aktywacje F32 są przy zapisie zamieniane na `half`, a sumy idą do 8 akumulatorów `simdgroup_float8x8`. HEAD ma te same kernele i dodatkowo ścieżkę tensor API dla M5 ([T57](#t57-metal-4-tensor-api-na-m5-i-a19)).

**Efekt.**

- PR #2615 (M1 Max, 32 rdzenie GPU): „llama 7B f16 | 316 tok/s”, „llama 7B q4_0 | 297 tok/s”; „our custom kernel demonstrates an utilization of approximately 88% of the hardware ALU. However, when profiling the llama.cpp code using a 256-tok evaluation, the avg utilization stands at around 40%.”
- PR #2763 (M2 Ultra, LLaMA v2 7B, pp 512): Q8_0 „630.26 ± 0.11”, F16 „664.05 ± 0.22”, Q4_0 „632.16 ± 0.47” t/s.
- PR #3084 (M2 Max, 30 rdzeni): „LLaMA 7B mostly Q8_0 | Metal | pp 512 | 445.27 ± 0.13 | 486.91 ± 0.18 | 1.094”.
- PR #27370 (M2 Ultra, qwen35moe 35B.A3B Q8_0, KV q8_0): „pp512 | 1976.83 | 1989.83 | 1.01”, „tg32@d65536 | 20.42 | 23.98 | 1.17”.
- PR #29869 (M3 Ultra, `test-backend-ops perf -o MUL_MAT`, czas PR/master dla 2, 3, 4, 5 i 8 wierszy): „Q8_0 | 0.86 | 0.59 | 0.46 | 0.38 | 0.24”; „n=1 and n=512 are unchanged (0.99 to 1.01)”.

**Koszty i ograniczenia.** #2615 ograniczył pojedynczą macierz do ok. 4 GB (32-bitowe offsety, bo „64-bit divides are extremely slow”). `mul_mm` i few-row MMA wymagają Apple7+, starsze GPU mają tylko mat-vec. Progi few-row MMA zmierzono tylko na M3 Ultra; opis PR mówi o pracy bez tensor API, ale scalony kod porzucił ten warunek („cont : drop has_tensor gate”). Interpretacja: zaokrąglanie aktywacji do `half` w `mul_mm` to jedno ze źródeł różnic odczytów między Metalem a CPU, gdzie aktywacje zostają w F32 ([T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)).

**Jak przenieść do innych silników.** Na GPU bez mnożeń int8 dekwantyzuje się kafelek wag do pamięci lokalnej, a nie całą macierz do bufora, i mnoży na jednostkach macierzowych z akumulatorami float. Kernel warto wybierać według liczby wierszy: mat-vec dla jednego, osobny kernel dla kilku (waga dekwantyzowana raz dla wszystkich wierszy) i GEMM z kafelkami dla reszty; progi najlepiej mierzyć per układ. Wektorowe odczyty int8 (`char4`) to darmowy zysk.

**Przydatność dla unpolar.** Częściowa. Na Macu (`n_ubatch` 512) element ma 37–960 tokenów, a pytanie 38–80, więc mnożenia wag w warstwach idą przez `kernel_mul_mm_q8_0_f32`; projekcja wyjściowa liczy logity tylko ostatniej pozycji ([T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)), więc dostaje mat-vec. Few-row MMA dostaje tylko ogon 2–16 tokenów po podziale na ubatche 512, a mat-vec ogon jednego tokenu. Wszystko to jest w b12110; dla prefillu Q8_0 wersja `packed_char4` dała 1,01, a Q8_0 był już w 2023 roku blisko F16 (630 wobec 664 t/s). Interpretacja: bez patcha llama.cpp nie ma tu czego przełączać, za to warto wiedzieć, ile czasu elementu zajmują te kernele, zanim zacznie się strojenie (karta O12). Kroki:

1. Na MacBooku Air M4 porównać na tych samych elementach build Metal i build CPU w trzech świeżych procesach: p95 czasu elementu, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01.
2. Nagrać ślad GPU jednego elementu (`GGML_METAL_CAPTURE_COMPUTE` z `METAL_CAPTURE_ENABLED=1`) i policzyć udział `kernel_mul_mm_q8_0_f32` wobec kerneli GDN ([T58](#t58-ssm_conv-i-fused-gated_delta_net-na-metalu)).

### T52. Wysyłanie pracy na Metalu: asynchroniczne command buffery i współbieżne dispatche

![T52: Wysyłanie pracy na Metalu: asynchroniczne command buffery i współbieżne dispatche](ggml-org--llama.cpp/t52.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`4bfcc855abdb`](https://github.com/ggml-org/llama.cpp/commit/4bfcc855abdb2c9fcc3c5a84747974521909fa41) kilka command bufferów kodowanych równolegle, [`1aa18ef994a6`](https://github.com/ggml-org/llama.cpp/commit/1aa18ef994a6a2b531434eb13251ef48e56d345b) pierwsza lista współbieżnych węzłów, [`1a941869cbef`](https://github.com/ggml-org/llama.cpp/commit/1a941869cbef8e9cc351a6c6987e4ae3b0f021f7) jej wyłączenie po błędzie, [`0f0a3c285113`](https://github.com/ggml-org/llama.cpp/commit/0f0a3c2851134d49955f3c85afbb0b1bb47c3e07) backend asynchroniczny, [`f161463a54d9`](https://github.com/ggml-org/llama.cpp/commit/f161463a54d9f93d41246286aa4a9569a91d804d) współbieżne dispatche ze śledzeniem zakresów pamięci i przestawianie grafu, [`22cae832188a`](https://github.com/ggml-org/llama.cpp/commit/22cae832188a1f08d18bd0a707a4ba5cd03c7349) pierwszy command buffer zależny od liczby węzłów, [`0644baefde6a`](https://github.com/ggml-org/llama.cpp/commit/0644baefde6afc8d2fee8d0ce7770b6485aa4c06) więcej przestawialnych opów i okno 64 węzłów, [`52f6e0247a5a`](https://github.com/ggml-org/llama.cpp/commit/52f6e0247a5a7b0aecaa8e70ac128f6942899c4c) graf wysyłany kawałkami po 256 węzłów (po b12110) |
| PR | [#1860](https://github.com/ggml-org/llama.cpp/pull/1860), [#2358](https://github.com/ggml-org/llama.cpp/pull/2358), [#15906](https://github.com/ggml-org/llama.cpp/pull/15906), [#15929](https://github.com/ggml-org/llama.cpp/pull/15929), [#19369](https://github.com/ggml-org/llama.cpp/pull/19369), [#19555](https://github.com/ggml-org/llama.cpp/pull/19555), [#32947](https://github.com/ggml-org/llama.cpp/pull/32947) |
| unpolar | **częściowa**: w b12110 współbieżność i przestawianie grafu są domyślnie włączone i dały na najbliższym zmierzonym modelu (qwen3 0.6B Q8_0, pp512) 1,04 i 1,02; dotyczy tylko buildu macOS |

**Problem.** GPU stoi z dwóch powodów: czeka, aż CPU zakoduje komendy grafu, a enkoder Metal domyślnie wykonuje dispatche po kolei, nawet gdy węzły są niezależne (np. projekcje Q, K i V z jednego wejścia). Oba przestoje ważą najwięcej przy krótkich batchach, gdzie dispatch ma mało pracy.

**Mechanizm.**

1. [#1860](https://github.com/ggml-org/llama.cpp/pull/1860): kilka `MTLCommandBuffer` kolejkowanych z góry i kodowanych równolegle w kilku wątkach.
2. [#2358](https://github.com/ggml-org/llama.cpp/pull/2358): `ggml_metal_graph_find_concurrency` budował listę węzłów do wysłania współbieżnie; `1a941869cbef` wyłączył to dwa dni później („TODO: disabled until #2413 is resolved”).
3. [#15906](https://github.com/ggml-org/llama.cpp/pull/15906): backend asynchroniczny. `ggml_metal_graph_compute` wraca bez `waitUntilCompleted`, a synchronizacja następuje w `ggml_metal_synchronize`; jedna `MTLCommandQueue` na urządzenie.
4. [#15929](https://github.com/ggml-org/llama.cpp/pull/15929): enkoder `MTLDispatchTypeConcurrent` i `ggml_mem_ranges` (`ggml-metal-common.cpp`), które zapisują zakresy czytane i pisane. Węzeł idzie współbieżnie, chyba że czyta zakres, do którego ktoś pisze, albo pisze do zakresu w użyciu; wtedy wchodzi bariera `memoryBarrierWithScope:MTLBarrierScopeBuffers`. `ggml_graph_optimize` stawia niezależne węzły obok siebie. Wyłączniki: `GGML_METAL_CONCURRENCY_DISABLE`, `GGML_METAL_GRAPH_OPTIMIZE_DISABLE`.
5. [#19369](https://github.com/ggml-org/llama.cpp/pull/19369): wątek wywołujący koduje `n_main = MAX(64, 0.1*n_nodes)` węzłów zamiast stałych 64. [#19555](https://github.com/ggml-org/llama.cpp/pull/19555) pozwolił przestawiać m.in. L2_NORM, SSM_CONV, SSM_SCAN, UNARY, SET i CONT oraz poszerzył okno z 8 do 64 węzłów (`N_FORWARD`).

W b12110 domyślne `n_cb = 1`: wątek wywołujący koduje i od razu wysyła pierwsze `n_main` węzłów, `dispatch_apply` koduje resztę do drugiego command buffera, a funkcja nie czeka na wynik („we leave the graph to compute asynchronously”). W HEAD [#32947](https://github.com/ggml-org/llama.cpp/pull/32947) zastępuje to przy `n_cb == 1` wysyłaniem co 256 węzłów, a kawałek kończy się na granicy grupy fuzji.

**Efekt.**

- PR #15929 (układ niepodany): „qwen3 0.6B Q8_0 | pp512 | 13398.86 | 13937.51 | 1.04”, „qwen3 0.6B Q8_0 | tg128 | 245.57 | 274.48 | 1.12”; „The benefits are large for TG and decent for PP.”
- PR #19369: „qwen3 0.6B Q8_0 | pp512 | 14197.99 | 14173.35 | 1.00”. PR #19555: „qwen3 0.6B Q8_0 | pp512 | 14326.00 | 14602.23 | 1.02”.
- PR #32947 (M3 Ultra, po b12110): „Qwen3.5-0.8B Q4_K_M | pp512 | 9156, 9143 | 9278, 9177”; „Prefill graphs keep the GPU busy while the next chunk is encoded, so they do not change.”

**Koszty i ograniczenia.** Pierwszą wersję współbieżności wyłączono z powodu błędu; obecna jest zachowawcza (nakładanie się adresów zamiast grafu zależności), a zysk maleje wraz z ubatchem. Przestawienie węzłów przesuwa granicę command buffera, której fuzja nie może przekroczyć ([T53](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)). W b12110 GPU czeka, aż CPU zakoduje pozostałe 90% węzłów; PR #32947 szacuje to na „several ms per token” dla grafu decode z ok. 7 tys. węzłów.

**Jak przenieść do innych silników.** Zamiast grafu zależności wystarczy śledzić podczas kodowania zakresy pamięci, stawiać barierę tylko przy konflikcie i przestawiać niezależne węzły w oknie kilkudziesięciu pozycji. Graf warto wysyłać kawałkami, żeby GPU ruszył przed końcem kodowania. Na CUDA odpowiadają temu współbieżne streamy ([T29](#t29-nakładanie-kerneli-na-gpu-współbieżne-streamy-w-grafie-i-programmatic-dependent-launch)).

**Przydatność dla unpolar.** Częściowa. Na Macu w b12110 wszystko jest domyślnie włączone: współbieżne dispatche, przestawianie w oknie 64 węzłów (także SSM_CONV i L2_NORM z warstw GDN `qwen35`) i dwa command buffery. Najbliższy zmierzony model (qwen3 0.6B Q8_0, pp512) zyskał 4% i 2%; dla `qwen35` pomiaru nie ma. Interpretacja: pytanie ma 38–80 tokenów, więc jego graf ma mało pracy na węzeł i przestój kodowania waży tu więcej niż w prefillu 512 tokenów; PR #32947 mierzył tylko pp512 i decode. Kroki:

1. Na MacBooku Air M4 zmierzyć p95 elementu i czas pytania w buildzie domyślnym oraz z `GGML_METAL_CONCURRENCY_DISABLE=1` i `GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1` (trzy świeże procesy, wobec buildu CPU, pik `phys_footprint` do 730 MB, odczyty w granicy 0,01).
2. W kopii b12110 przenieść `52f6e0247a5a` razem z [`44f91a02b2df`](https://github.com/ggml-org/llama.cpp/commit/44f91a02b2dfea240610851cdc2fd691e8e8205c) (oba zmieniają tylko `ggml-metal-context.m`, karta O12) i powtórzyć pomiar czasu pytania; nowe bufory nie dochodzą, więc footprint nie powinien się zmienić.

### T53. Fuzje operacji w backendzie Metal: SSM_CONV z SiLU, GDN z kopią stanu, normy i łańcuchy dodawań

![T53: Fuzje operacji w backendzie Metal: SSM_CONV z SiLU, GDN z kopią stanu, normy i łańcuchy dodawań](ggml-org--llama.cpp/t53.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`bf9087f59aab`](https://github.com/ggml-org/llama.cpp/commit/bf9087f59aab940cf312b85a67067ce33d9e365a) łańcuchy ADD i MUL oraz RMS_NORM + MUL + ADD, [`dfcd53f7ecb9`](https://github.com/ggml-org/llama.cpp/commit/dfcd53f7ecb9bb897a9d752d09c59d10be47237a) NORM + MUL + ADD, [`5b59b83f4e21`](https://github.com/ggml-org/llama.cpp/commit/5b59b83f4e2101ea173d4f853a0522d9971f48c6) SSM_CONV + SiLU, RMS_NORM + SCALE i routing MoE, [`44f91a02b2df`](https://github.com/ggml-org/llama.cpp/commit/44f91a02b2dfea240610851cdc2fd691e8e8205c) granice command bufferów na końcu grup fuzji (po b12110) |
| PR | [#14596](https://github.com/ggml-org/llama.cpp/pull/14596), [#16220](https://github.com/ggml-org/llama.cpp/pull/16220), [#28948](https://github.com/ggml-org/llama.cpp/pull/28948), [#31688](https://github.com/ggml-org/llama.cpp/pull/31688) |
| unpolar | **częściowa**: PR #28948 zmierzył model unpolar (qwen35 0.8B Q8_0, pp2048): 1,01 na M2 Ultra i 1,02 na M5 Max; fuzje dla `qwen35` są w b12110, ale działają tylko w buildzie macOS |

**Problem.** Każdy węzeł grafu to osobny dispatch oraz zapis i odczyt tensora pośredniego. Warstwy `qwen35` mają krótkie łańcuchy, które można policzyć jednym kernelem: RMS_NORM z mnożeniem przez wagę normy, dodawania residuali, SSM_CONV z SiLU i GATED_DELTA_NET z kopią stanu do cache.

**Mechanizm.**

1. [#14596](https://github.com/ggml-org/llama.cpp/pull/14596): łańcuchy ADD i MUL, RMS_NORM + MUL + ADD, wyłącznik i statystyki fuzji (`GGML_METAL_FUSION_DEBUG`).
2. [#16220](https://github.com/ggml-org/llama.cpp/pull/16220): NORM + MUL + ADD i normy wierszy o długości niepodzielnej przez 4.
3. [#28948](https://github.com/ggml-org/llama.cpp/pull/28948): routing top-k MoE, ważona redukcja ekspertów, RMS_NORM + SCALE i SSM_CONV + SiLU (SiLU liczone w kernelu SSM_CONV przez function constant). Fuzję MUL_MAT + UNARY dodano i wycofano w tym samym PR: „The mat-vec activation fusion regressed decode throughput on Qwen3.6-35B-A3B by ~8% (tg32 81.5 vs 88.5 t/s). The regression is caused by loss of concurrency”.
4. [#31688](https://github.com/ggml-org/llama.cpp/pull/31688), po b12110: granica command buffera przesuwa się na koniec grupy fuzji, bo „A fusion cannot span two command buffers, so when a boundary falls inside a fusable group, that group runs unfused and its rounding changes, and where the boundary falls depends on the node count.”

W b12110 `ggml-metal-fusion.{h,cpp}` trzyma jedną tabelę fuzji, z której korzystają enkoder i przestawianie grafu: NORM_MUL, NORM_MUL_ADD, NORM_SCALE, ADD_CHAIN (2–7 dodawań), SNAKE, GDN_CACHE (kernel GATED_DELTA_NET zapisuje stan wprost do cache rekurencyjnego, a CPY znika), TOPK_MOE, MOE_REDUCE, SSM_CONV_SILU i MUL_MAT_ADD (tylko few-row MMA, [T51](#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)). Grupa ma najwyżej 16 węzłów (`GGML_METAL_FUSION_MAX`), `ggml_graph_optimize` ustawia grupy obok siebie, a `GGML_METAL_FUSION_DISABLE` wyłącza wszystko przy inicjalizacji urządzenia.

**Efekt.**

- PR #14596 (układ niepodany): „gemma3 4B Q8_0 | pp512 | 2444.84 | 2494.63 | 1.02”, „qwen3moe 30B.A3B Q8_0 | pp512 | 1362.92 | 1420.74 | 1.04”.
- PR #28948, Apple M2 Ultra, wobec b10809: „qwen35 0.8B Q8_0 | pp2048 | 11945.80 | 12102.35 | 1.01”, „qwen35 0.8B Q8_0 | tg32 | 254.20 | 265.53 | 1.04”. Apple M5 Max: „qwen35 0.8B Q8_0 | pp2048 | 16298.60 | 16699.48 | 1.02”.
- PR #31688: „No change in speed or output quality”.

**Koszty i ograniczenia.** Fuzja może zabrać współbieżność, jak w wycofanym MUL_MAT + UNARY. Każdy wzorzec to ręcznie pisane warunki (typy, ciągłość, aliasy), a wersje z fuzją i bez niej różnią się zaokrągleniami. W b12110 granica drugiego command buffera wypada po `MAX(64, 0.1*n_nodes)` węzłach, więc to, czy fuzja danej grupy dojdzie do skutku, zależy od liczby węzłów grafu.

**Jak przenieść do innych silników.** Jedna tabela wzorców dla optymalizatora grafu i enkodera pilnuje, żeby oba widziały te same grupy. Najprostsze wzorce to norma z wagą lub skalą, konwolucja z aktywacją i op rekurencyjny piszący stan wprost do cache. Każdą fuzję trzeba mierzyć także pod kątem utraty współbieżności, a granice podziału grafu wyrównywać do grup, żeby wynik nie zależał od kształtu grafu.

**Przydatność dla unpolar.** Częściowa. W b12110 `qwen35` na Metalu dostaje SSM_CONV_SILU i GDN_CACHE w 18 warstwach GDN oraz NORM_MUL, NORM_MUL_ADD i ADD_CHAIN tam, gdzie pasuje wzorzec. PR #28948 mierzył dokładnie ten typ modelu: +1% (M2 Ultra) i +2% (M5 Max) dla pp2048, przy czym punkt odniesienia b10809 miał już wcześniejsze fuzje. iOS z tego nie korzysta. Interpretacja: przed #31688 odczyty buildu Metal mogą się różnić na ostatnich bitach między grafami o różnej liczbie węzłów; to różnica zaokrągleń, ale przy porównaniu patcha ze stockowym b12110 może wyglądać jak skutek patcha. Kroki:

1. Na MacBooku Air M4 zmierzyć p95 elementu z fuzjami i z `GGML_METAL_FUSION_DISABLE=1` (ustawionym przed utworzeniem rejestru backendów), w trzech świeżych procesach, wobec buildu CPU; footprint nie powinien się zmienić (limit 730 MB), odczyty w obu wariantach w granicy 0,01.
2. Przy porównaniach patchy Metal z kartą O12 przenieść `44f91a02b2df` (jeden plik, `ggml-metal-context.m`), żeby różnice odczytów nie wynikały z miejsca podziału grafu.

### T54. FlashAttention na Metalu: pomijanie zamaskowanych bloków i strojenie FA-vec dla rodzin GPU Apple

![T54: FlashAttention na Metalu: pomijanie zamaskowanych bloków i strojenie FA-vec dla rodzin GPU Apple](ggml-org--llama.cpp/t54.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`b2c08c9ec4cd`](https://github.com/ggml-org/llama.cpp/commit/b2c08c9ec4cd59ed88c1ebdd94f109af5ccc978e) przebieg po masce oznaczający bloki z samym `-INF`, [`f280b26983ad`](https://github.com/ggml-org/llama.cpp/commit/f280b26983ad0fdb705a0d9ebf0503e76f2899b0) strojone (Q, NE) dla FA-vec i tuner `tools/tuning`, [`f5e85d43a048`](https://github.com/ggml-org/llama.cpp/commit/f5e85d43a048f3d5adefb4c5e29867d8077fba62) wiersze tabeli dla M4, [`ee3ecce05ca9`](https://github.com/ggml-org/llama.cpp/commit/ee3ecce05ca9f3b77927a145b4ef4e3abea81316) tabela kluczowana rodziną GPU zamiast modelu układu |
| PR | [#16372](https://github.com/ggml-org/llama.cpp/pull/16372), [#26570](https://github.com/ggml-org/llama.cpp/pull/26570), [#27875](https://github.com/ggml-org/llama.cpp/pull/27875), [#29075](https://github.com/ggml-org/llama.cpp/pull/29075) |
| unpolar | **brak**: przy promptach unpolar (do ok. 1000 tokenów, FA tylko w 6 z 24 warstw) pomijanie bloków dało 0,99–1,02 (qwen3 0.6B Q8_0, pp512–pp2048), a FA-vec działa tylko poniżej 20 wierszy zapytań; na iOS Metal jest wyłączony |

**Problem.** Przy masce przyczynowej część bloków KV jest w całości zamaskowana (`-INF`), a kernel FlashAttention i tak je liczy. Kernel vec dla kilku wierszy zapytań potrzebuje innych parametrów na każdym GPU.

**Mechanizm.**

1. [#16372](https://github.com/ggml-org/llama.cpp/pull/16372): przebieg po masce oznacza bloki z samym `-INF` w buforze `blk`, a kernel FA je pomija.
2. [#26570](https://github.com/ggml-org/llama.cpp/pull/26570): strojone (Q, NE) dla FA-vec per urządzenie (`fa_vec_pick`) i tuner offline `tools/tuning`.
3. [#27875](https://github.com/ggml-org/llama.cpp/pull/27875): wiersze dla „Apple M4, 10 core GPU”; pełny sweep trwał „about 9.5 hours”.
4. [#29075](https://github.com/ggml-org/llama.cpp/pull/29075): „3884 rows across 19 SKUs become 1033 rows across 4 Apple GPU families”; nieznane rodziny dostają wartości bazowe.

W b12110 `ggml_metal_op_flash_attn_ext_use_vec` wybiera FA-vec przy mniej niż 20 zapytaniach i głowie podzielnej przez 32. Inaczej działa kernel simdgroup `half8x8` z przebiegiem po masce, a kwantyzowany KV jest dekwantyzowany do F16 z góry od 32 wierszy. M4 bierze (Q, NE) z segmentu Apple9.

**Efekt.**

- PR #16372 (układ niepodany): „qwen3 0.6B Q8_0 | pp512 | 14391.06 | 14314.24 | 0.99”, „pp2048 | 13826.28 | 14158.68 | 1.02”, „pp16384 | 5162.65 | 5460.53 | 1.06”; „gemma3 4B Q4_0 | pp2048 | 2659.50 | 2969.56 | 1.12”; „Most gains observed for larger head sizes and bigger contexts.”

**Koszty i ograniczenia.** Przebieg po masce to dodatkowy kernel i bufor, rezerwowany zawsze, także dla FA-vec („always reserve the blk buffer to avoid graph reallocations”). Strojenie obejmuje tylko wymienione rodziny GPU, typy KV i rozmiary głów.

**Jak przenieść do innych silników.** Przebieg po masce pasuje do każdego kafelkowanego kernela attention, a parametry kerneli małych batchy można trzymać w tabeli per rodzina GPU z wartościami bazowymi.

**Przydatność dla unpolar.** Brak. Prompty unpolar idą na Macu kernelem bez vec, dla którego pomijanie bloków dało na qwen3 0.6B przy pp512 „0.99”, a na iOS attention liczy kernel CPU ([T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)).

### T55. Residency sets i heartbeat: wagi utrzymywane w pamięci GPU między żądaniami

![T55: Residency sets i heartbeat: wagi utrzymywane w pamięci GPU między żądaniami](ggml-org--llama.cpp/t55.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`178a7eb952d2`](https://github.com/ggml-org/llama.cpp/commit/178a7eb952d211b8d4232d5e50ae1b64519172a9) `MTLResidencySet` dla każdego bufora (macOS 15+), [`534c46b53c23`](https://github.com/ggml-org/llama.cpp/commit/534c46b53c23613628d72e93c63ea01ea4d1e2ac) także iOS i tvOS 18+ oraz visionOS 2+, [`c41bde6fbda1`](https://github.com/ggml-org/llama.cpp/commit/c41bde6fbda169b504a37e590798be6cd058f60f) heartbeat `requestResidency` i keep-alive 180 s, [`3d1998634e62`](https://github.com/ggml-org/llama.cpp/commit/3d1998634e62b3a9920ea549c920bfc356ac599e) heartbeat co 5 ms zamiast 500 ms |
| PR | [#11427](https://github.com/ggml-org/llama.cpp/pull/11427), [#11648](https://github.com/ggml-org/llama.cpp/pull/11648), [#17766](https://github.com/ggml-org/llama.cpp/pull/17766), [#24074](https://github.com/ggml-org/llama.cpp/pull/24074) |
| unpolar | **częściowa**: elementy przychodzą na Macu z przerwami, a bez działających residency sets pierwszy graf po ponad ok. 1 s bezczynności płaci za ponowne przypięcie pamięci GPU (setki ms na M2 Ultra); mechanizm jest w b12110, ale wygasa po 180 s bez obliczeń |

**Problem.** macOS odpina (unwire) pamięć GPU procesu, który przez ok. sekundę nic nie liczy. Następny graf musi ją przypiąć od nowa, więc żądanie po przerwie bywa wielokrotnie wolniejsze niż żądania liczone jedno po drugim. Benchmarki typu llama-bench tego nie widzą, bo nie robią przerw.

**Mechanizm.**

1. [#11427](https://github.com/ggml-org/llama.cpp/pull/11427): każdy bufor Metal dostaje `MTLResidencySet` (`addAllocation` dla każdego `MTLBuffer`, `commit`, `requestResidency`), tylko na macOS 15+. „It seems it is not necessary to attach the residency sets to the command queue and buffers”. Wyłącznik `GGML_METAL_NO_RESIDENCY`.
2. [#11648](https://github.com/ggml-org/llama.cpp/pull/11648): to samo na iOS i tvOS 18+ oraz visionOS 2+.
3. [#17766](https://github.com/ggml-org/llama.cpp/pull/17766): „something changed in MacOS recently because the fix from #11427 no longer works ... Maybe this happened with the update to MacOS Tahoe”. Wątek w tle co 500 ms woła `requestResidency` na wszystkich zbiorach i przestaje po `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` (domyślnie 180 s) bez obliczeń grafu. Dochodzi przykład `llama-idle` (przerwa, potem decode jednego tokenu).
4. [#24074](https://github.com/ggml-org/llama.cpp/pull/24074): okres heartbeatu 500 ms → 5 ms, „helpful for reducing the time for exiting a ggml application on macos”.

W b12110 (`ggml-metal-device.m`) `struct ggml_metal_rsets` trzyma listę zbiorów, `NSLock`, `keep_alive_s`, `time_per_loop_ms = 5` i atomowy licznik pętli. Każdy bufor z `ggml_metal_buffer_init` i `ggml_metal_buffer_map`, także zmapowane wagi, dodaje swój zbiór (`ggml_metal_device_rsets_add`), a `ggml_metal_graph_compute` przy każdym grafie odnawia licznik (`ggml_metal_device_rsets_keep_alive`). Kod kompiluje się tylko z SDK macOS 15 lub iOS 18 (`GGML_METAL_HAS_RESIDENCY_SETS`) i działa tylko na tych systemach lub nowszych (`@available`). Dołączania zbiorów do kolejki z #17766 nie ma już w kodzie b12110; zostały zbiory per bufor i heartbeat. HEAD jest identyczny.

**Efekt.**

- PR #11427 (M2 Ultra): „using 7B Q8_0 model the requests are ~250ms faster thanks to this change”; llama-bench bez zmian: „llama 3B Q8_0 | pp512 | 2958.32 | 2960.69 | 1.00”.
- PR #17766 (M2 Ultra, llama-3.1-70b F16, `llama-idle` przed poprawką): „pause: 800 ms, avg decode time: 192.01 +/- 0.69 ms” wobec „pause: 1400 ms, avg decode time: 1115.37 +/- 72.44 ms”.
- PR #24074 nie podaje pomiarów czasu żądań.

**Koszty i ograniczenia.** Pamięć zostaje przypięta do 180 s po ostatnim grafie, więc system nie może w tym czasie zwolnić stron zmapowanych wag pod presją pamięci. Dopóki licznik nie spadnie do zera, wątek budzi się co 5 ms. Starsze systemy i buildy ze starszym SDK płacą karę za bezczynność, a `GGML_METAL_NO_RESIDENCY` ją przywraca.

**Jak przenieść do innych silników.** Silnik na GPU Apple obsługujący żądania z przerwami powinien trzymać wszystkie bufory w residency sets i odnawiać je heartbeatem z limitem czasu. Mierzyć trzeba testem z przerwami (pauza, potem jedno żądanie), a nie seriami żądań bez przerw.

**Przydatność dla unpolar.** Częściowa. Mechanizm dotyczy tylko Maca, ale tam wprost wpływa na p95: element powstaje przy przewijaniu strony, więc przerwy dłuższe niż 1 s są normalne. Podłogowy Mac ma macOS 26.5.2, czyli linię Tahoe, w której według PR #17766 same zbiory przestały wystarczać; w b12110 działa heartbeat. Po 180 s bez elementów heartbeat staje i następny element płaci za ponowne przypięcie wag; ile to kosztuje dla modelu 0,8B, żaden commit nie mierzy. Interpretacja: jeśli Safari zamyka proces handlera w czasie bezczynności, następny element trafia do świeżego procesu (karta O13) i residency nic nie zmienia. Żaden commit nie mówi też, czy przypięte strony mmap wliczają się do `phys_footprint`. Kroki:

1. Na MacBooku Air M4 zmierzyć czas elementu po przerwach 0, 2, 60 i 200 s w stylu `llama-idle`, w trzech świeżych procesach: build domyślny, `GGML_METAL_NO_RESIDENCY=1` i dłuższy `GGML_METAL_RESIDENCY_KEEP_ALIVE_S`, każdy wobec p95 buildu CPU; odczyty muszą zostać identyczne, bo arytmetyka się nie zmienia.
2. W tych samych przebiegach porównać pik `phys_footprint` z residency i bez (limit 730 MB).
3. Jeśli elementy po przerwach powyżej 180 s są częste i wolne, ustawić w `BasalRuntime` dłuższy keep-alive przez `setenv` przed inicjalizacją backendu i zmierzyć koszt energii wątku budzonego co 5 ms.

### T56. Biblioteka shaderów Metal: kompilacja przy starcie i pipeline'y przy pierwszym użyciu

![T56: Biblioteka shaderów Metal: kompilacja przy starcie i pipeline'y przy pierwszym użyciu](ggml-org--llama.cpp/t56.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`381da2d9f094`](https://github.com/ggml-org/llama.cpp/commit/381da2d9f0940d7009e3e918bed36338c8ff2fbb) CMake zawsze buduje `default.metallib`, poprawione osadzanie źródła, [`b615f5b4bd99`](https://github.com/ggml-org/llama.cpp/commit/b615f5b4bd9903206f5e8dcb67bdf2fd5d88efea) podział na biblioteki per op kompilowane równolegle, [`b96806d96061`](https://github.com/ggml-org/llama.cpp/commit/b96806d96061049a5b574269b049bf6241d63d46) `default.metallib` w XCFramework przy `GGML_METAL_EMBED_LIBRARY=OFF`, [`5a75f14c0f0f`](https://github.com/ggml-org/llama.cpp/commit/5a75f14c0f0fd643e3629b48b297cb44a7361f94) kernele FA w osobnych bibliotekach per typ |
| PR | [#6015](https://github.com/ggml-org/llama.cpp/pull/6015), [#26561](https://github.com/ggml-org/llama.cpp/pull/26561), [#28163](https://github.com/ggml-org/llama.cpp/pull/28163), [#29329](https://github.com/ggml-org/llama.cpp/pull/29329) |
| unpolar | **częściowa**: domyślny build b12110 kompiluje źródło shaderów przy starcie każdego procesu (sekundy przy pustym cache shaderów), a pipeline'y tworzy w pierwszym prefillu; na Macu to koszt pierwszego elementu świeżego procesu (karta O13), na iOS nie dotyczy |

**Problem.** Shadery Metal można dostarczyć jako źródło MSL, kompilowane przy starcie przez `newLibraryWithSource`, albo jako prekompilowany `.metallib`. Źródło miało według PR #24021 ok. 10 tys. linii („10k-line file”), a jego kompilacja przy pustym cache shaderów trwała kilka sekund. Do tego każdy pipeline (kernel wyspecjalizowany function constants) powstaje dopiero przy pierwszym użyciu.

**Mechanizm.**

1. [#6015](https://github.com/ggml-org/llama.cpp/pull/6015): CMake zawsze buduje `default.metallib`; naprawione osadzanie źródła (`LLAMA_METAL_EMBED_LIBRARY`).
2. [#26561](https://github.com/ggml-org/llama.cpp/pull/26561), odtworzenie [#24021](https://github.com/ggml-org/llama.cpp/pull/24021): monolityczny `ggml-metal.metal` podzielony na biblioteki `kernels/*.metal`. W trybie osadzonym i przy kompilacji ze źródeł biblioteki kompilują się równolegle przez GCD; tryb prekompilowany łączy wszystkie `.air` w jeden `default.metallib`.
3. [#28163](https://github.com/ggml-org/llama.cpp/pull/28163): `build-xcframework.sh` obsługuje `GGML_METAL_EMBED_LIBRARY=OFF` i kopiuje `*.metallib` do frameworka (na macOS do `Versions/A/Resources/`); `ggml-tensor.metallib` powstaje tylko z SDK 26+.
4. [#29329](https://github.com/ggml-org/llama.cpp/pull/29329): `fa.metal` rozbity na biblioteki FA i FA-vec per typ KV, żeby nie czekać na jedną dużą kompilację.

W b12110 `GGML_METAL_EMBED_LIBRARY` ma domyślnie wartość `${GGML_METAL}`. Domyślny build osadza więc źródła w binarce (`.incbin`), a `ggml_metal_library_compile_all` kompiluje 36 bibliotek przez `dispatch_group_async` z `newLibraryWithSource`. Dzieje się to w `ggml_metal_device_init`, czyli przy rejestracji backendu, niezależnie od liczby warstw na GPU. Pipeline'y powstają leniwie: `ggml_metal_library_compile_pipeline` woła `newComputePipelineStateWithFunction` przy pierwszym użyciu danej specjalizacji i zapamiętuje wynik po nazwie. Z `GGML_METAL_EMBED_LIBRARY=OFF` biblioteka to `newLibraryWithURL` na `default.metallib` (plus `ggml-tensor.metallib` przy `has_tensor`).

**Efekt.**

- PR #24021 (Apple M4 Max, macOS 26.1, wyczyszczony cache shaderów Metal): „embed | 6.05 s | 4.52 s | 1.34×”; najwolniejsza biblioteka „fa | 4.517 | ← bottleneck”. „Embed binary size (test-backend-ops, static link)”: „2.93 MB” → „6.09 MB”, bo „shared headers being duplicated across sources”.
- PR #29329 (M2 Ultra): „cold-start compile dropped from 16.856 sec (max single = fa) to 2.609 sec (max single = fa_vec_f16)”.
- PR #28163: na iPhone Air (A19 Pro) „the `default.metallib` and `ggml-tensor.metallib` did load”, bez pomiarów czasu.

**Koszty i ograniczenia.** Kompilacja przy starcie kosztuje sekundy przy pustym cache (pierwsza instalacja, aktualizacja systemu, wyczyszczony cache); żaden commit nie mierzy startu z ciepłym cache ani pamięci skompilowanych bibliotek. Osadzone źródło powiększa binarkę, bo wspólne nagłówki powtarzają się w każdej bibliotece. Prekompilowany metallib musi pasować do SDK i systemu docelowego (flaga `-mtargetos` z #28163). W obu trybach pierwszy graf płaci za tworzenie pipeline'ów.

**Jak przenieść do innych silników.** Najtańszy start daje prekompilowana biblioteka GPU w paczce aplikacji. Jeśli kompilacja przy starcie jest konieczna, źródło warto podzielić na niezależne biblioteki kompilowane równolegle i rozbić największą. Pipeline'y dla znanego zestawu kerneli lepiej tworzyć w rozgrzewce niż w pierwszym żądaniu użytkownika.

**Przydatność dla unpolar.** Częściowa. Na Macu każdy świeży proces handlera rozszerzenia kompiluje w domyślnym buildzie b12110 36 bibliotek, a pipeline'y tworzy w pierwszym prefillu, więc oba koszty mogą trafić do pierwszego elementu (karta O13) i do p95. Liczby z commitów pochodzą z M4 Max i M2 Ultra przy pustym cache; dla MacBooka Air M4 i ciepłego cache pomiaru nie ma. Na iOS Metal jest wyłączony. Interpretacja: XCFramework unpolar powstaje ze źródeł, więc przejście na prekompilowany `default.metallib` to zmiana builda i pakowania (ggml szuka pliku w zasobach paczki, a potem obok pliku wykonywalnego), a nie patch llama.cpp. Kroki:

1. Zbudować XCFramework macOS z `GGML_METAL_EMBED_LIBRARY=OFF` (od [`b96806d96061`](https://github.com/ggml-org/llama.cpp/commit/b96806d96061049a5b574269b049bf6241d63d46) skrypt kopiuje `default.metallib` do frameworka) i porównać z buildem domyślnym na MacBooku Air M4: czas od startu procesu do wyniku pierwszego elementu w trzech świeżych procesach, p95 wobec buildu CPU, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01 (kompilator offline może inaczej optymalizować).
2. Dodać w `BasalRuntime` rozgrzewkę o długościach typowych dla elementów i pytań ([T12](#t12-warmup-i-koszty-pierwszego-uruchomienia-procesu); nazwa pipeline'u zależy od kształtu mnożenia), wykonaną przed pierwszym żądaniem, i zmierzyć, ile czasu pierwszego elementu przenosi.

### T57. Metal 4 tensor API na M5+ i A19+

![T57: Metal 4 tensor API na M5+ i A19+](ggml-org--llama.cpp/t57.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`5b180c3d60f3`](https://github.com/ggml-org/llama.cpp/commit/5b180c3d60f3df61cd9955bc5c69e64537958f92) ścieżka `matmul2d` w `mul_mm` tylko od M5, [`c27efd2bd1f2`](https://github.com/ggml-org/llama.cpp/commit/c27efd2bd1f27b1ad2f0b7cb417dbb9b62b57d44) A19 i A20 na liście, [`d1649047a33d`](https://github.com/ggml-org/llama.cpp/commit/d1649047a33d436142c9d496e190742992c08942) osobny kernel tensor API z kafelkiem 64 × 128, [`d5d993a0938d`](https://github.com/ggml-org/llama.cpp/commit/d5d993a0938ddc0d2a4328632b8dcfbfa64b63e6) Metal 4.0 w opcjach kompilacji i osobny `ggml-tensor.metallib`, [`06fa894b15f7`](https://github.com/ggml-org/llama.cpp/commit/06fa894b15f744d952df69357d4d2591cddac0d3) wybór po rodzinie `MTLGPUFamilyApple10` zamiast nazw układów (po b12110) |
| PR | [#16634](https://github.com/ggml-org/llama.cpp/pull/16634), [#17087](https://github.com/ggml-org/llama.cpp/pull/17087), [#20962](https://github.com/ggml-org/llama.cpp/pull/20962), [#27461](https://github.com/ggml-org/llama.cpp/pull/27461), [#33272](https://github.com/ggml-org/llama.cpp/pull/33272) |
| unpolar | **brak**: podłogowy Mac ma M4 (rodzina Apple9), na którym tensor API jest domyślnie wyłączone w b12110 i HEAD („M4, M4 Max: no significant difference”); A19 jest na liście, ale iOS działa bez Metalu |

**Problem.** Jednostki macierzowe GPU M5 i A19 (Neural Accelerators) obsługuje tensor API Metal 4 (`matmul2d`), a kernele simdgroup 8 × 8 ([T51](#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)) z nich nie korzystają.

**Mechanizm.**

1. [#16634](https://github.com/ggml-org/llama.cpp/pull/16634): gałąź `matmul2d` w kernelu mat-mat pod `GGML_METAL_HAS_TENSOR`, tylko od M5; [#17087](https://github.com/ggml-org/llama.cpp/pull/17087) dodał A19 i A20.
2. [#20962](https://github.com/ggml-org/llama.cpp/pull/20962): osobny kernel z kafelkiem 64 × 128 (wcześniej 64 × 32); B wprost z pamięci urządzenia, w threadgroup tylko A.
3. [#27461](https://github.com/ggml-org/llama.cpp/pull/27461) naprawił `has_tensor` wyłączone wszędzie: kompilacja jako Metal 4.0, osobny `ggml-tensor.metallib`, zerowanie flagi bez tych kerneli w `default.metallib` (inaczej „MUL_MAT returns garbage”).

W b12110 `ggml_metal_device_init` włącza `has_tensor` dla `MTLGPUFamilyMetal4` tylko, gdy nazwa zawiera „M5”, „M6”, „A19” lub „A20” albo ustawiono `GGML_METAL_TENSOR_ENABLE`, bo „M2 Ultra: ~5% slower - M4, M4 Max: no significant difference”; nieudana próbna kompilacja `matmul2d` też je wyłącza. HEAD ([#33272](https://github.com/ggml-org/llama.cpp/pull/33272)) wybiera po `MTLGPUFamilyApple10`.

**Efekt.**

- PR #20962 (M5 Max, wobec poprzedniego kernela tensor API; pp512–pp4096, średnia): „TL-Q8_0 | +17.1% | +17.1% | +15.4% | +11.9% | +15.4%”, „Overall GeoMean | | | | | +26.4%”.
- Dyskusja PR #16634: „The marketing claimed ~3.5x pp when comparing `M5 + NA` vs `M4`. My estimates are that we are not there atm - probably closer to ~2.5x”.

**Koszty i ograniczenia.** Wymaga systemu 26 i SDK z Metal 4; pipeline z tensor ops tworzy się „1 to 2 seconds per PSO” (PR #16634), co obciąża start ([T56](#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu)).

**Jak przenieść do innych silników.** Jednostki macierzowe włączaj po rodzinie GPU i próbnej kompilacji, z kernelem zapasowym; kernele dla nowego SDK trzymaj osobno.

**Przydatność dla unpolar.** Brak: podłogowy Mac ma M4 (Apple9) z tensor API wyłączonym w b12110 i HEAD, więc prefill zostaje na `kernel_mul_mm_q8_0_f32`, a iOS (A19) liczy bez Metalu.

### T58. SSM_CONV i fused GATED_DELTA_NET na Metalu

![T58: SSM_CONV i fused GATED_DELTA_NET na Metalu](ggml-org--llama.cpp/t58.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`fc18425b6a8a`](https://github.com/ggml-org/llama.cpp/commit/fc18425b6a8ad03847383ce2b69d52edfd49b0ff) pierwsze kernele SSM_CONV i SSM_SCAN na Metalu, [`086a63e3a5d2`](https://github.com/ggml-org/llama.cpp/commit/086a63e3a5d2dbbb7183a74db453459e544eb55a) batched SSM_CONV dla prefillu, [`d28961d81e73`](https://github.com/ggml-org/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda) kernel `GATED_DELTA_NET` na Metalu dla 1 i wielu tokenów |
| PR | [#8546](https://github.com/ggml-org/llama.cpp/pull/8546), [#17876](https://github.com/ggml-org/llama.cpp/pull/17876), [#20340](https://github.com/ggml-org/llama.cpp/pull/20340), [#20361](https://github.com/ggml-org/llama.cpp/pull/20361) |
| unpolar | **częściowa**: na Macu ten kernel liczy 18 z 24 warstw `qwen35`, szeregowo po tokenach i bez wersji chunked także w HEAD; fused GDN dał na Metalu 1,12 dla qwen35 27B Q8_0 (pp512), ale dla 0,8B pomiaru prefillu nie ma |

**Problem.** Warstwa Gated DeltaNet ([T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)) po projekcjach wejściowych liczy krótką konwolucję przyczynową (SSM_CONV) z SiLU, a potem aktualizuje macierzowy stan S_v × S_v na głowę, token po tokenie. Pierwszy kernel SSM_CONV na Metalu uruchamiał osobną threadgroupę z jednym wątkiem dla każdej pary kanał–token, a rekurencję GDN przed #20361 liczył podgraf z wieloma węzłami.

**Mechanizm.**

1. [#8546](https://github.com/ggml-org/llama.cpp/pull/8546): pierwsze kernele SSM_CONV i SSM_SCAN na Metalu (dla Mamby), „using single-threaded kernels, mimicking the CPU implementation”.
2. [#17876](https://github.com/ggml-org/llama.cpp/pull/17876): batched SSM_CONV dla prefillu: wątek na token w threadgroupach do 256 tokenów, wariant float4, rozmiar batcha jako function constant; do tego oszczędniejszy SSM_SCAN.
3. [#20340](https://github.com/ggml-org/llama.cpp/pull/20340) z wcielonym [#20361](https://github.com/ggml-org/llama.cpp/pull/20361): kernel Metal dla `GATED_DELTA_NET` („Add fused GDN recurrent kernel. Use both for BS == 1 and BS > 1.”), z bramkami GDA i KDA; llama używa fused opu dla jednego tokenu i dla wielu.

W b12110 `ggml_metal_op_ssm_conv` przy więcej niż jednym tokenie wybiera `kernel_ssm_conv_*_batched` (BATCH_SIZE 256 powyżej 128 tokenów, mniejszy dla krótszych), a SiLU liczy w tym samym kernelu, gdy pasuje fuzja SSM_CONV_SILU ([T53](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)). `GATED_DELTA_NET` działa na Metalu, gdy `S_v % 32 == 0`. `kernel_gated_delta_net_impl<NSG>` (`kernels/gated_delta_net.metal`, NSG = S_v/32) uruchamia siatkę (S_v/NSG, H, n_seqs) threadgroup po (32, NSG) wątków. Każda simdgroup trzyma w rejestrach jeden wiersz stanu (zapisanego w transpozycji), a pętla `for (short t = 0; t < args.ne22; t++)` przechodzi po tokenach kolejno, z redukcjami `simd_sum`. Przy fuzji GDN_CACHE kernel zapisuje stan wprost do cache rekurencyjnego. Wersji chunked ani MMA dla GDN na Metalu nie ma ani w b12110, ani w HEAD (HEAD dodaje tylko przebieg replay z [`d35dc4d9e682`](https://github.com/ggml-org/llama.cpp/commit/d35dc4d9e6827db8e08426a2340d8a71ea863cd9)). Mamba-2 dostała na Metalu chunked SSD na MMA ([`11cd98842874`](https://github.com/ggml-org/llama.cpp/commit/11cd98842874cc1b87ac274bd2d5cceb38102bb2)), a GDN w wersji chunked mają CUDA ([`62df1815bc05`](https://github.com/ggml-org/llama.cpp/commit/62df1815bc053066761f4eac58e288f23778e164)) i Vulkan ([`16f80bd0c0fa`](https://github.com/ggml-org/llama.cpp/commit/16f80bd0c0fa6b27e7d0ec7fcb5a0e0dc5f3fd47), po b12110).

**Efekt.**

- PR #17876 (układ niepodany), granite-4.0-h-1b Q8_0, `llama-batched-bench -ub 512`, PP 1024, B 1: „1423.52” t/s → batched SSM_CONV „2240.26” → z SSM_SCAN „2345.00”.
- PR #20361 (fused GDN wobec wcześniejszego grafu na Metalu, układ niepodany): „qwen35 27B Q8_0 | pp512 | 349.12 | 390.39 | 1.12”, „qwen3next 80B.A3B Q4_K_M | pp512 | 1002.26 | 1172.08 | 1.17”, „kimi-linear 48B.A3B Q4_K_M | pp512 | 613.65 | 1529.10 | 2.49”.
- [`d28961d81e73`](https://github.com/ggml-org/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda), tylko decode: „Qwen3.5-0.8B Q4_K_M on M4 Max tg128: 170 -> 213 t/s (+25%)”.

**Koszty i ograniczenia.** Rekurencja jest szeregowa po tokenach: równoległość to H × S_v wierszy stanu, niezależnie od długości promptu, więc czas rośnie liniowo z liczbą tokenów, a jednostki macierzowe stoją. Kernel wymaga `S_v % 32 == 0`.

**Jak przenieść do innych silników.** Kernel z wierszem stanu w rejestrach jednej simdgroup i szeregową pętlą po tokenach jest dobry dla decode i krótkich promptów. Dla dłuższych promptów lepsza jest forma chunked: blok tokenów liczony małymi mnożeniami macierzy plus korekta między blokami, jak w kernelach CUDA i Vulkan albo w SSD dla Mamby-2 na Metalu.

**Przydatność dla unpolar.** Częściowa, bo dotyczy tylko Maca. Tam w b12110 wszystkie 18 warstw GDN `qwen35` liczy GPU: batched SSM_CONV z SiLU i fused GDN, bez powrotu na CPU. Interpretacja: przy promptach do ok. 1000 tokenów GDN to łańcuch do ok. 1000 kroków na warstwę, który nie skaluje się z szerokością GPU, więc przewaga Metalu nad CPU może być dla `qwen35` mniejsza niż dla transformera tej samej wielkości; nikt tego nie zmierzył. Kernel CPU dla iPhone’a opisuje [T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu) (karta O08). Kroki:

1. Na MacBooku Air M4 nagrać ślad GPU jednego elementu (`GGML_METAL_CAPTURE_COMPUTE=1` z `METAL_CAPTURE_ENABLED=1`, plik `/tmp/perf-metal-<pid>.gputrace`) i policzyć udział `kernel_gated_delta_net_*` oraz `kernel_ssm_conv_*` w czasie elementu.
2. Jeśli GDN dominuje, napisać chunked kernel GDN dla Metalu jako patch llama.cpp (karta O12, wzorem kernela CUDA) i zmierzyć w trzech świeżych procesach p95 elementu wobec buildu CPU, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01.

### T59. Backend Vulkan: shadery SPIR-V, lżejsze bariery, fuzje i mat-vec na iloczynach int8

![T59: Backend Vulkan: shadery SPIR-V, bariery zamiast pełnej synchronizacji, fuzje i mat-vec na iloczynach int8](ggml-org--llama.cpp/t59.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`2307523d322a`](https://github.com/ggml-org/llama.cpp/commit/2307523d322af762ae06648b29ec5a9eb1c73032) backend i shadery SPIR-V wbudowane w bibliotekę, [`7c5bfd57f83f`](https://github.com/ggml-org/llama.cpp/commit/7c5bfd57f83fd3630934cfa70892aa4022d3faf7) bariery zamiast pełnej synchronizacji potoku, [`02c181351741`](https://github.com/ggml-org/llama.cpp/commit/02c1813517412f3e00aa6ca7c0273fea64edb492) mat-vec na iloczynach int8, [`e68aa10d8f3d`](https://github.com/ggml-org/llama.cpp/commit/e68aa10d8f3d26fdad5b912540362d79de5460e3) `graph_optimize` grupuje niezależne węzły, [`b4e335d8dc50`](https://github.com/ggml-org/llama.cpp/commit/b4e335d8dc503ec0adf76fa4053ab7094b6310dd) fuzja rms_norm + mul + rope + set_rows, [`067b8d7af3f4`](https://github.com/ggml-org/llama.cpp/commit/067b8d7af3f4775b1ad39470d1860696a8a7b3a3) revert wymuszonych pełnych subgroup w FA |
| PR | [#2059](https://github.com/ggml-org/llama.cpp/pull/2059), [#8943](https://github.com/ggml-org/llama.cpp/pull/8943), [#14903](https://github.com/ggml-org/llama.cpp/pull/14903), [#15850](https://github.com/ggml-org/llama.cpp/pull/15850), [#16977](https://github.com/ggml-org/llama.cpp/pull/16977), [#18831](https://github.com/ggml-org/llama.cpp/pull/18831) |
| unpolar | **częściowa**: Vulkan obejmuje GPU różnych producentów na Windowsie, Linuksie i Androidzie, więc to główny kandydat na backend GPU poza Apple; prefill Q8_0 i odczyty w granicy 0,01 trzeba zmierzyć. |

**Problem.** Przy małych modelach i decode większość czasu idzie na pracę hosta (nagrywanie command bufferów) i synchronizację między op.

**Mechanizm.**

1. [#2059](https://github.com/ggml-org/llama.cpp/pull/2059): shadery GLSL wbudowane jako SPIR-V i „single command buffer for multiple ops, whole graph if possible”.
2. [#8943](https://github.com/ggml-org/llama.cpp/pull/8943): bariery zamiast pełnej synchronizacji w `ggml_vk_sync_buffer`.
3. [#15850](https://github.com/ggml-org/llama.cpp/pull/15850): `graph_optimize` grupuje niezależne węzły, więc potrzeba mniej barier.
4. [#16977](https://github.com/ggml-org/llama.cpp/pull/16977): fuzja rms_norm+mul+rope+set_rows w jeden dispatch.
5. [#14903](https://github.com/ggml-org/llama.cpp/pull/14903): `mul_mat_vecq.comp`: mat-vec na iloczynach int8, aktywacje raz kwantyzowane do `q8_1_x4`.

W b12110 graf idzie do GPU porcjami co ok. 200 GFLOP (próg skalowany rozmiarem grafu) i co najmniej co 100 węzłów; host śpi na `almost_ready_fence`, aż zostanie < 20% węzłów, potem odpytuje końcowy fence.

**Efekt.**

- PR #8943: „Performance of the Vulkan backend increases by 2x on Geforce 4090 class GPUs for stable-code-instruct-3b-Q8_0.”
- RTX 5090, tg128: PR #15850 llama 1B Q2_K 647.11 → 702.48, llama 8B Q4_K_M 217.89 → 226.14, „deci 70B Q4_K - Small” 49.02 → 49.93; PR #16977 Qwen3-14B Q4_K_M 133.57 → 138.56.
- PR #14903: pierwsza wersja int8 przyspieszyła q4_1 i q5_1, „but reduce it with q4_0, q5_0 and q8_0”, bo te typy czytają wagi 16-bitowo.

**Koszty i ograniczenia.** Pipeline'ów jest tyle, ile kombinacji typu, głowy i kafelka. Zysk z hosta maleje z rozmiarem modelu: +8,6% dla 1B i +1,9% dla deci 70B w #15850. #18831 cofnął obejście crasha z #17356, które po cichu kosztowało do 4× na iGPU Intela.

**Jak przenieść do innych silników.** Przy decode małych modeli: bariera tylko przy zależności, niezależne op grupowane przed nagraniem (Metal ma ten sam hook, [T52](#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)), pierwsze porcje grafu wysyłane wcześnie.

**Przydatność dla unpolar.** Częściowa. Vulkan obejmuje GPU różnych producentów na Windowsie, Linuksie i Androidzie, więc to główny kandydat na backend GPU poza Apple; prefill Q8_0 i odczyty w granicy 0,01 trzeba zmierzyć.

### T60. Vulkan cooperative matrix: coopmat1 i coopmat2 dla mnożeń i FlashAttention

![T60: Vulkan cooperative matrix: coopmat1 i coopmat2 dla mnożeń i FlashAttention](ggml-org--llama.cpp/t60.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`c9c6e01daeda`](https://github.com/ggml-org/llama.cpp/commit/c9c6e01daedac542b174c235872569fce5385982) coopmat2 (NVIDIA) dla mul_mat i FlashAttention2, [`3df784b3050f`](https://github.com/ggml-org/llama.cpp/commit/3df784b3050f657ea681f804187ce5bddb433e88) `VK_KHR_cooperative_matrix` w `mul_mm.comp`, [`dc1d2adfc0f4`](https://github.com/ggml-org/llama.cpp/commit/dc1d2adfc0f4de84da7923866d00781ec5c4e666) skalarna FA dla każdego urządzenia, [`24e86cae7219`](https://github.com/ggml-org/llama.cpp/commit/24e86cae7219b0f3ede1d5abdf5bf3ad515cccb8) FA z Q·Kᵀ na coopmat1, [`4f41ee11d6a4`](https://github.com/ggml-org/llama.cpp/commit/4f41ee11d6a4ddb02e4644922bf0b56880ee6f55) skalarna FA zamiast coopmat2 przy N==1 |
| PR | [#10206](https://github.com/ggml-org/llama.cpp/pull/10206), [#10597](https://github.com/ggml-org/llama.cpp/pull/10597), [#13324](https://github.com/ggml-org/llama.cpp/pull/13324), [#13506](https://github.com/ggml-org/llama.cpp/pull/13506), [#13554](https://github.com/ggml-org/llama.cpp/pull/13554) |
| unpolar | **częściowa**: Cooperative matrix przyspiesza w Vulkanie mnożenia i FlashAttention na GPU z tym rozszerzeniem pod Windowsem, Linuksem i Androidem; wymaga pomiaru prefillu i dryfu odczytów. |

**Problem.** Prefill na GPU potrzebuje tensor cores, matrix cores albo XMX, a Vulkan długo nie miał do nich przenośnego dostępu.

**Mechanizm.**

1. [#10206](https://github.com/ggml-org/llama.cpp/pull/10206): `VK_NV_cooperative_matrix2` (tylko NVIDIA) z shaderem mul_mat (także MoE) i FlashAttention2. Kwanty dekoduje callback w `coopMatLoadTensorNV` (`dequant_funcs_cm2`), po jednym elemencie do fp16, „whereas I believe the CUDA path converts to int8” ([T24](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)).
2. [#10597](https://github.com/ggml-org/llama.cpp/pull/10597): `VK_KHR_cooperative_matrix` (coopmat1) w `mul_mm.comp` dla NVIDIA, AMD i Intela, wyłączany na AMD proprietary i przez `GGML_VK_DISABLE_COOPMAT`.
3. FA w b12110: `get_fa_tuning_params` wybiera `FA_COOPMAT2` (`flash_attn_cm2.comp`) → `FA_COOPMAT1` ([#13506](https://github.com/ggml-org/llama.cpp/pull/13506): tylko Q·Kᵀ, kształt 16×16×16, subgroup 32) → `FA_SCALAR` ([#13324](https://github.com/ggml-org/llama.cpp/pull/13324): fp32, 1 albo 8 wierszy na workgroup, KV też q4_0/q8_0), schodząc niżej przy BF16, nieobsługiwanym kształcie, bez pamięci współdzielonej albo na Turingu. Jeden wiersz Q zawsze idzie skalarnie: „scalar is faster than coopmat when N==1” ([#13554](https://github.com/ggml-org/llama.cpp/pull/13554)).

**Efekt.**

- PR #10206: „The coopmat2 path helps significantly with prompt processing. FA helps a little bit in token gen, but only a few percent here and there.”
- PR #13506: FA na coopmat1 jest „around 2.5x better than for the scalar shader when doing prompt processing”; na RTX 4070 FA jest „a few percent faster than no FA now (rather than being several percent slower)”.

**Koszty i ograniczenia.** „AMD's and Intel's drivers like to pretend they support this extension” (#10597), stąd listy dozwolonych i zablokowanych urządzeń. coopmat2 wymaga nowego Vulkan SDK i sterownika NVIDIA.

**Jak przenieść do innych silników.** Callback dekodujący jeden element oddziela format kwantyzacji od kafelka MMA.

**Przydatność dla unpolar.** Częściowa. Cooperative matrix przyspiesza w Vulkanie mnożenia i FlashAttention na GPU z tym rozszerzeniem pod Windowsem, Linuksem i Androidem; wymaga pomiaru prefillu i dryfu odczytów.

### T61. Backend SYCL dla GPU Intel: migracja z CUDA, reorder wag, ESIMD, oneMKL i nagrywanie grafów

![T61: Backend SYCL dla GPU Intel: migracja z CUDA, reorder wag, ESIMD, oneMKL i nagrywanie grafów](ggml-org--llama.cpp/t61.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`0f648573dde6`](https://github.com/ggml-org/llama.cpp/commit/0f648573dde61c510560f68244f70ece7e60d8c1) backend przeniesiony z CUDA przez SYCLomatic, [`08d5986290cc`](https://github.com/ggml-org/llama.cpp/commit/08d5986290cc42d2c52739e046642b8252f97e4b) reorder bloków Q4_0, [`35cae5ba05a5`](https://github.com/ggml-org/llama.cpp/commit/35cae5ba05a5292dc3108636a71ec59fa2f80ab7) grafy SYCL za opcją i zmienną, [`e2f560175a19`](https://github.com/ggml-org/llama.cpp/commit/e2f560175a195f63c3276972a3d1caec0bd13e05) reorder wyłączony, [`1e333d5bba18`](https://github.com/ggml-org/llama.cpp/commit/1e333d5bba18e99bc328bb87ac1ee6a4e6260e0e) reorder ponownie domyślnie wyłączony, [`0988accf824e`](https://github.com/ggml-org/llama.cpp/commit/0988accf824e817d0e3db55c05f5f2954fbfe505) reorder Q8_0, [`9d9a6d29f6b9`](https://github.com/ggml-org/llama.cpp/commit/9d9a6d29f6b981cc7f41983d26e56485c6af1811) FA prefillu na GEMM oneMKL, [`8efbf65dbd55`](https://github.com/ggml-org/llama.cpp/commit/8efbf65dbd55bc2387d9632ce2f3cd66d33b3813) DMMV ESIMD dla Q3_K, [`7377bada8c22`](https://github.com/ggml-org/llama.cpp/commit/7377bada8c22bce1b234f4b435ee69012f0300a9) nagrywanie grafów przeniesione z CUDA |
| PR | [#2690](https://github.com/ggml-org/llama.cpp/pull/2690), [#12035](https://github.com/ggml-org/llama.cpp/pull/12035), [#12371](https://github.com/ggml-org/llama.cpp/pull/12371), [#12560](https://github.com/ggml-org/llama.cpp/pull/12560), [#13254](https://github.com/ggml-org/llama.cpp/pull/13254), [#21527](https://github.com/ggml-org/llama.cpp/pull/21527), [#25025](https://github.com/ggml-org/llama.cpp/pull/25025), [#26251](https://github.com/ggml-org/llama.cpp/pull/26251), [#28725](https://github.com/ggml-org/llama.cpp/pull/28725) |
| unpolar | **częściowa**: SYCL to ścieżka dla GPU Intela pod Windowsem i Linuksem; reorder wag kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pamięć i porównać z Vulkanem. |

**Problem.** Na GPU Intela „Q8_0's 34-byte blocks (not power-of-2) cause poor cache line utilization and non-coalesced memory access patterns” (PR #21527).

**Mechanizm.**

1. [#2690](https://github.com/ggml-org/llama.cpp/pull/2690): backend CUDA przeniesiony przez SYCLomatic do `ggml-sycl.cpp`, z oneMKL do GEMM.
2. Reorder: [#12035](https://github.com/ggml-org/llama.cpp/pull/12035) rozdziela w Q4_0 kwanty i skale raz, przy liczeniu grafu; dwa razy go wyłączano ([#12560](https://github.com/ggml-org/llama.cpp/pull/12560), [#13254](https://github.com/ggml-org/llama.cpp/pull/13254)), a [#21527](https://github.com/ggml-org/llama.cpp/pull/21527) dodał Q8_0. W b12110 wymaga MUL_MAT z `src1->ne[1] <= 8`; `GGML_SYCL_ENABLE_OPT` domyślnie 1.
3. ESIMD: DMMV dla Q4_K, Q6_K i Q3_K ([#26251](https://github.com/ggml-org/llama.cpp/pull/26251)).
4. [#25025](https://github.com/ggml-org/llama.cpp/pull/25025): FA prefillu jako dwa GEMM oneMKL na XMX z online softmax przy `Q->ne[1] >= 32` i `K->ne[1] >= 1024`; decode i drafty MTP zostają na kernelu VEC, „where fused kernel beats MKL launch overhead”.
5. [#28725](https://github.com/ggml-org/llama.cpp/pull/28725): grafy z CUDA ([T27](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)); GEMM-ów z bibliotek nie da się nagrać, co „effectively limits the feature to decode”; `GGML_SYCL_ENABLE_GRAPH` domyślnie 0.

**Efekt.**

- PR #12035 (llama-2-7b Q4_0, t/s): PVC 1550 39 → 73, Arc770 42 → 55, MTL 13 → 16; PR #21527 (Arc Pro B70, Qwen3.5-27B Q8_0): tg128 4.88 → 15.24 t/s („3.1x faster”), pp512 295 → 698.
- PR #26251 (B70, Qwen3-14B Q3_K_M, tg128): 28.62 bez DMMV i ESIMD, 53.61 z ESIMD.
- Commit `9d9a6d29f6b9` (B70, 32K, KV q8_0, prefill): „Gemma-4-26B:  1473 t/s MKL vs 746 TILE (1.97x)”.

**Koszty i ograniczenia.** Reorder przepisuje wagi na urządzeniu, dwa razy zepsuł poprawność i spowodował regresję prefillu (#30374). FA na MKL wymaga synchronizacji z hostem.

**Jak przenieść do innych silników.** Oddzielne skale i kwanty dają wyrównane odczyty, zwłaszcza w 34-bajtowym bloku Q8_0.

**Przydatność dla unpolar.** Częściowa. SYCL to ścieżka dla GPU Intela pod Windowsem i Linuksem; reorder wag kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pamięć i porównać z Vulkanem.

### T62. Backend Hexagon dla NPU Qualcomma: HVX, VTCM, macierze HMX i potoki DMA

![T62: Backend Hexagon dla NPU Qualcomma: HVX, VTCM, macierze HMX i potoki DMA](ggml-org--llama.cpp/t62.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`63d2fc46e17a`](https://github.com/ggml-org/llama.cpp/commit/63d2fc46e17a06be5b4b5823a5ada088317f1f0a) eksperymentalny backend `ggml-hexagon`, [`3eb2be1ca5f3`](https://github.com/ggml-org/llama.cpp/commit/3eb2be1ca5f37480aeb16102970d9e65f43347fe) odpowiedzi dspqueue obsługiwane w miejscu, [`74c42ee1f4f0`](https://github.com/ggml-org/llama.cpp/commit/74c42ee1f4f0fa3609c8aef543edb6f307826063) matmul na HMX dla prefillu, [`1a03cf47f67b`](https://github.com/ggml-org/llama.cpp/commit/1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e) FlashAttention na HMX, [`e0f884d4058d`](https://github.com/ggml-org/llama.cpp/commit/e0f884d4058d7acc117eb768a0a1c5290d0a8b94) „ggml-hexagon 2.0”: HMX w8a8, lowering f32 → f16 i DMA dla wszystkich op (po b12110) |
| PR | [#16547](https://github.com/ggml-org/llama.cpp/pull/16547), [#16820](https://github.com/ggml-org/llama.cpp/pull/16820), [#20693](https://github.com/ggml-org/llama.cpp/pull/20693), [#22347](https://github.com/ggml-org/llama.cpp/pull/22347), [#32582](https://github.com/ggml-org/llama.cpp/pull/32582) |
| unpolar | **częściowa**: Backend Hexagon celuje w NPU telefonów z Androidem na Snapdragonie; kernele HMX liczą w fp16, więc trzeba zmierzyć obsługę qwen35 w Q8_0, czas na element i dryf odczytów. |

**Problem.** Hexagon to osobny procesor (DSP) z wektorowym HVX, macierzowym HMX i małą pamięcią VTCM zarządzaną programowo; każdy op to komunikat, a dane trzeba tam przenieść.

**Mechanizm.**

1. [#16547](https://github.com/ggml-org/llama.cpp/pull/16547): op idzie przez FastRPC (bufory `rpcmem`) do kerneli HVX; wagi Q4_0, Q8_0 i MXFP4 leżą w buforze „HTP-REPACK”, a raz skwantyzowana aktywacja zostaje w VTCM („basically a SW managed cache”) dla MUL_MAT ze wspólnym wejściem (Q/K/V).
2. [#16820](https://github.com/ggml-org/llama.cpp/pull/16820): odpowiedzi dspqueue obsługiwane w miejscu, bez wątków odczytu i odpytywania.
3. [#20693](https://github.com/ggml-org/llama.cpp/pull/20693): HMX mnoży kafelki 32×32 fp16, dekwantyzowane w czasie liczenia w VTCM (podbloki wag ładuje DMA).
4. [#22347](https://github.com/ggml-org/llama.cpp/pull/22347): FA prefillu na HMX; exp zajmuje „about 40% of total FA runtime”, stąd opcjonalny exp w fp16, który „yields an additional ~10% performance gain”.
5. Po b12110 [#32582](https://github.com/ggml-org/llama.cpp/pull/32582): HMX w8a8, lowering f32 → f16 „where safe” i DMA dla wszystkich wejść i wyjść op.

**Efekt.**

- PR #20693 (OnePlus 15, Snapdragon 8 Elite Gen 5, Hexagon v81, qwen3 4B, t/s): Q4_0 pp512 i tg128: HMX „176.32 ± 1.84” i „14.30 ± 0.90”, HVX „44.29 ± 0.36” i „13.25 ± 0.29”, CPU (8 wątków) „69.31 ± 0.29” i „18.20 ± 0.21”. Q8_0: HMX „201.21 ± 1.27” i „9.20 ± 0.07”, CPU „85.41 ± 5.62” i „12.11 ± 0.41”. PPL Q4_0: HMX 11.7285, CPU 11.7021.
- PR #32582 (Q4_0, KV F16, fa 1, przed → po): Galaxy S26+ (v81) Qwen3.5-0.8B pp1024 4334.68 → 6430.10 („+48.3%”), tg128 78.02 → 99.16; S24 Ultra (v75) Qwen3.5-4B tg128 14.39 → 14.01 („-2.6%”).

**Koszty i ograniczenia.** HMX liczy w fp16, co przesuwa PPL, a decode na NPU bywa wolniejszy niż na CPU.

**Jak przenieść do innych silników.** Jednostka macierzowa przyspiesza prefill, nie decode ograniczony pasmem pamięci.

**Przydatność dla unpolar.** Częściowa. Backend Hexagon celuje w NPU telefonów z Androidem na Snapdragonie; kernele HMX liczą w fp16, więc trzeba zmierzyć obsługę qwen35 w Q8_0, czas na element i dryf odczytów.

### T63. OpenCL dla Adreno: wagi jako struct-of-arrays w image1d_buffer i prefill na int8

![T63: OpenCL dla Adreno: wagi jako struct-of-arrays w image1d_buffer i prefill na int8](ggml-org--llama.cpp/t63.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`a76c56fa1a3d`](https://github.com/ggml-org/llama.cpp/commit/a76c56fa1a3d27467eb97468d8c3b2fe1243b61a) nowy backend OpenCL dla Adreno, [`1d1d9a9ed7a4`](https://github.com/ggml-org/llama.cpp/commit/1d1d9a9ed7a4f09c4225ea4cc8fd3bd1cf2c940f) GEMM prefillu na int8 (dp4a) i kernele MoE, [`86a9c79f8667`](https://github.com/ggml-org/llama.cpp/commit/86a9c79f866799eb0e7e89c03578ccfbcc5d808e) GEMM MoE z binarnej biblioteki kerneli |
| PR | [#10693](https://github.com/ggml-org/llama.cpp/pull/10693), [#25537](https://github.com/ggml-org/llama.cpp/pull/25537), [#25797](https://github.com/ggml-org/llama.cpp/pull/25797) |
| unpolar | **częściowa**: OpenCL dla Adreno to ścieżka GPU na Androidzie z prefillem na int8; konwersja wag przy ładowaniu kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pik pamięci i porównać z Vulkanem. |

**Problem.** Mobilne GPU Adreno czytają przez obrazy (tekstury) z własnym cache i mają iloczyny int8, a blok ggml trzyma kwanty i skalę razem, co nie pasuje do wyrównanych odczytów; prefill w f16 nie używa int8.

**Mechanizm.**

1. [#10693](https://github.com/ggml-org/llama.cpp/pull/10693) (autorzy z Qualcommu): backend OpenCL dla Snapdragonów z F32, F16, Q4_0 i Q6_K. Przy `set_tensor` kernele `kernel_convert_block_*` rozdzielają bloki na bufory kwantów i skal (struct-of-arrays), widoczne też jako obrazy `CL_MEM_OBJECT_IMAGE1D_BUFFER` (`q_img`, `d_img`), więc osobne dla każdego typu kernele GEMV/GEMM „noshuffle” czytają je ścieżką tekstur.
2. [#25537](https://github.com/ggml-org/llama.cpp/pull/25537): prefill na int8 obok GEMM-ów f16: „activations quantized to q8_1 once”, a wagi są „re-quantized to int8 if needed”; kernele MoE pomijają kafelki ekspertów złożone w całości z dopełnienia. Ścieżka jest „default-on for Adreno X2E”, a X1 zostaje głównie przy f16.
3. [#25797](https://github.com/ggml-org/llama.cpp/pull/25797): opcjonalna binarna biblioteka kerneli Qualcommu dla X2 na osobnej licencji; bez niej działają kernele wbudowane.

**Efekt.**

- PR #25537 (Adreno X2-90, pp512, int8 włączone wobec wyłączonego, ta sama binarka, bez binarnych kerneli): „Qwen3-30B Q4_K +66.7%”, „gpt-oss MXFP4 +54.5%”, „Qwen3-30B Q4_0 +70.2%”, „Token generation neutral (prefill only)”. Na X1-85: „q4_K/q6_K MoE X1 gate wins +20–23%, dense tile +56%”.

**Koszty i ograniczenia.** Konwersja do struct-of-arrays i obrazy powstają przy ładowaniu, a każdy kernel musi znać ten układ. int8 regresuje na X1 („narrower ALU / lower occupancy”).

**Jak przenieść do innych silników.** Na mobilnym GPU z cache tekstur: kwanty i skale w osobnych buforach widocznych jako obrazy, aktywacje kwantyzowane raz na GEMM prefillu z iloczynami int8 i pomijanie dopełnionych kafelków MoE.

**Przydatność dla unpolar.** Częściowa. OpenCL dla Adreno to ścieżka GPU na Androidzie z prefillem na int8; konwersja wag przy ładowaniu kłóci się z regułą mapowanych wag, więc trzeba zmierzyć pik pamięci i porównać z Vulkanem.

### T64. Backend CANN dla Ascend: aclnn, graf ACL z cache LRU i układ wag NZ

![T64: Backend CANN dla Ascend: aclnn, graf ACL z cache LRU i układ wag NZ](ggml-org--llama.cpp/t64.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`1bdd8ae19f50`](https://github.com/ggml-org/llama.cpp/commit/1bdd8ae19f50bc6f108fa247e90688e5c60559fc) backend na bibliotece aclnn i kernelach AscendC, [`14c28dfc50a2`](https://github.com/ggml-org/llama.cpp/commit/14c28dfc50a2e3915e697122cd3c5343224009be) wagi matmul w formacie NZ na Ascend 310P, [`224145325214`](https://github.com/ggml-org/llama.cpp/commit/2241453252147bb7362a286977ee9f9a92130062) opcjonalne wykonanie grafu ACL, [`28b5f190ef1d`](https://github.com/ggml-org/llama.cpp/commit/28b5f190ef1dbea5edf82dbc8b4407b721fadd13) cache LRU grafów ACL, [`c0389dba43d5`](https://github.com/ggml-org/llama.cpp/commit/c0389dba43d50695f9d3f57dd1f1a14cbefc100c) grafy wyłączone dla prefillu |
| PR | [#6035](https://github.com/ggml-org/llama.cpp/pull/6035), [#14407](https://github.com/ggml-org/llama.cpp/pull/14407), [#15065](https://github.com/ggml-org/llama.cpp/pull/15065), [#15814](https://github.com/ggml-org/llama.cpp/pull/15814), [#15933](https://github.com/ggml-org/llama.cpp/pull/15933) |
| unpolar | **brak**: NPU Huawei Ascend; unpolar nie używa NPU, a konwersja wag do formatu NZ przy ładowaniu to repack |

**Problem.** Ascend to NPU z biblioteką operatorów producenta (aclnn): każdy op ggml to co najmniej jedno uruchomienie operatora na strumieniu, a matmul działa szybciej na wagach w natywnym, kafelkowanym układzie NZ.

**Mechanizm.**

1. [#6035](https://github.com/ggml-org/llama.cpp/pull/6035): `ggml-cann` mapuje op ggml na wywołania aclnn.
2. [#14407](https://github.com/ggml-org/llama.cpp/pull/14407): przy ładowaniu wagi matmul są zamieniane na format NZ. W b12110 `set_tensor` robi to dla wag niekwantyzowanych i nie BF16, gdy `GGML_CANN_WEIGHT_NZ` jest włączone (domyślnie „on”).
3. [#15065](https://github.com/ggml-org/llama.cpp/pull/15065): graf ggml nagrywany jako graf ACL (`aclmdlRICaptureBegin`, potem odtwarzanie), z „Tensor property matching to determine whether graph update is required”. [#15814](https://github.com/ggml-org/llama.cpp/pull/15814): `ggml_cann_graph_lru_cache` trzyma kilka grafów i usuwa najdawniej używany (`GGML_CANN_GRAPH_CACHE_CAPACITY`, domyślnie 12).
4. [#15933](https://github.com/ggml-org/llama.cpp/pull/15933): „Since the prefill length is not fixed, graphs constructed for the prefill stage cannot be reused”. W b12110 graf jest używany, gdy Q w FA ma jeden token (`ne[1] == 1`); `GGML_CANN_PREFILL_USE_GRAPH` włącza go także dla prefillu.

**Efekt.**

- PR #14407 (Qwen2-7B-Instruct FP16, Ascend 310P, bez NZ → z NZ): decode „2.62” → „6.33 tokens per second”, prompt „47.62” → „88.57 tokens per second”, ale load time „7106.60 ms” → „16101.54 ms”.
- PR #15065, #15814 i #15933 nie podają pomiarów.

**Koszty i ograniczenia.** Konwersja NZ ponad dwukrotnie wydłużyła ładowanie. Graf trzeba nagrać od nowa dla każdego nowego kształtu, więc pomaga głównie decode o stałym kształcie.

**Jak przenieść do innych silników.** Wagi raz przy ładowaniu w natywnym układzie kafelków urządzenia; nagrywanie grafu jak w CUDA ([T27](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)) z cache LRU grafów rozpoznawanych po właściwościach tensorów.

**Przydatność dla unpolar.** Brak. unpolar nie używa NPU (Neural Engine jest wykluczony), a konwersja do NZ to repack wag przy ładowaniu ([T15](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)).

### T65. Backend WebGPU: Dawn natywnie i przeglądarka przez Emscripten

![T65: Backend WebGPU: Dawn natywnie i przeglądarka przez Emscripten](ggml-org--llama.cpp/t65.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`21c021745d78`](https://github.com/ggml-org/llama.cpp/commit/21c021745d781edf9c44b4972ef6cbbf53b0ecff) backend na Dawn i shadery WGSL, [`647b960bd801`](https://github.com/ggml-org/llama.cpp/commit/647b960bd8017ee882d6633bc2e43e2ae82ee85c) matmul z register tiling i subgroup matrices, [`7ca5991d2b72`](https://github.com/ggml-org/llama.cpp/commit/7ca5991d2b7238ab04bc3dca9c2a9b92f4548238) buildy przeglądarkowe przez Emscripten, [`82764c341a18`](https://github.com/ggml-org/llama.cpp/commit/82764c341a182218f9c391774e2013400e5f4b29) bloki kwantów jako `u32`, [`957d717ce544`](https://github.com/ggml-org/llama.cpp/commit/957d717ce54401a28591c265d19c53ba620f4c46) throttling na iOS, [`82677a6ede79`](https://github.com/ggml-org/llama.cpp/commit/82677a6ede7927d2286ef1c9e481ce4caf52866f) wiele op w jednym compute pass |
| PR | [#14521](https://github.com/ggml-org/llama.cpp/pull/14521), [#17031](https://github.com/ggml-org/llama.cpp/pull/17031), [#17184](https://github.com/ggml-org/llama.cpp/pull/17184), [#21046](https://github.com/ggml-org/llama.cpp/pull/21046), [#21533](https://github.com/ggml-org/llama.cpp/pull/21533), [#21873](https://github.com/ggml-org/llama.cpp/pull/21873) |
| unpolar | **częściowa**: WebGPU to droga do inference w Chrome, Edge, Firefox i Safari bez natywnej aplikacji; PR nie mierzy prefillu Q8_0 w rozszerzeniu, więc trzeba zmierzyć czas, pamięć i dryf odczytów. |

**Problem.** Jeden backend GPU dla Dawn i przeglądarki (WebAssembly + WebGPU), która ma mniej funkcji.

**Mechanizm.**

1. [#14521](https://github.com/ggml-org/llama.cpp/pull/14521): `ggml-webgpu` na Dawn ze shaderami WGSL; CI na Vulkanie i Metalu (M-series).
2. [#17031](https://github.com/ggml-org/llama.cpp/pull/17031): matmul na „subgroup matrices”, z register tiling jako fallbackiem.
3. [#17184](https://github.com/ggml-org/llama.cpp/pull/17184): buildy Emscripten (memory64, memory growth, JSPI); bez pthreads CPU w wasm ma jeden wątek, subgroup matrices są wyłączone.
4. [#21046](https://github.com/ggml-org/llama.cpp/pull/21046): bloki kwantów jako płaskie `u32`, bo Firefox nie ma `bitcast`.
5. [#21533](https://github.com/ggml-org/llama.cpp/pull/21533): na iOS 26 backend się wywracał, więc na iPhonie (`navigator.userAgent`, bo WebGPU podaje tylko „apple”) działa 1 partia w locie i 16 op na partię (domyślnie 32); WebKit bug 311598.
6. [#21873](https://github.com/ggml-org/llama.cpp/pull/21873): wiele op w jednym compute pass „does seem to be stable”, więc throttling usunięto; w b12110 partia ma 64 kernele bez limitu partii w locie.

**Efekt.**

- PR #17031 (Apple M3, natywny Dawn, Llama-3.2-1B-Instruct Q4_0, t/s): WebGPU pp512 „960.52 ± 6.05”, tg128 „41.76 ± 0.62”; Metal „1346.68 ± 1.21” i „103.92 ± 0.37”. Interpretacja: prefill 71% Metalu, decode 40%, sprzed batchowania.
- PR #21046: odczyty `u32` „slow down decode speed about 10% in some cases”, gdy bloki nie są wyrównane do 4 bajtów (Interpretacja: jak 34-bajtowy blok Q8_0).
- PR #21873: „much faster decode speeds on Safari and iOS devices (30-54 t/s for small models and q4-ish quantizations)”.

**Koszty i ograniczenia.** Profilowanie wyłącza batchowanie („profiling won't work on iOS right now”).

**Jak przenieść do innych silników.** Na WebKit jeden compute pass na partię op daje stabilność i szybkość.

**Przydatność dla unpolar.** Częściowa. WebGPU to droga do inference w Chrome, Edge, Firefox i Safari bez natywnej aplikacji; PR nie mierzy prefillu Q8_0 w rozszerzeniu, więc trzeba zmierzyć czas, pamięć i dryf odczytów. Kroki na iPhonie:

1. Build b12110 (Emscripten, WebGPU) z `pico-t` Q8_0 (575 619 136 B): WebGPU w kontekście rozszerzenia, żaden op `qwen35` na CPU wasm.
2. Element jak w B0, trzy świeże procesy: ms na element wobec 1 339 ms natywnego CPU, osobno pierwszy element (ładowanie wag, kompilacja shaderów).
3. Pik pamięci Safari z buforami GPU, odczyty w granicy 0,01 od b12110 CPU na tym iPhonie, pętla ciągła bez awarii i `thermalState`.

### T66. Backend RPC: zdalny offload przez TCP i RDMA oraz tensor parallelism między serwerami

![T66: Backend RPC: zdalny offload przez TCP i RDMA oraz tensor parallelism między serwerami](ggml-org--llama.cpp/t66.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`5e31828d3e35`](https://github.com/ggml-org/llama.cpp/commit/5e31828d3e35c76ecfee665bc23771a4bec1d130) backend RPC przekazujący op do zdalnego serwera, [`ab6ab8f809bd`](https://github.com/ggml-org/llama.cpp/commit/ab6ab8f809bd514d88e02a63869b4d619f13fa86) hash zamiast danych dużych tensorów, [`15d2b46b4dec`](https://github.com/ggml-org/llama.cpp/commit/15d2b46b4dec7747ca50c2f950f6f482ea0d6198) serwer reużywa graf, GRAPH_COMPUTE bez odpowiedzi, [`adb541a6ad07`](https://github.com/ggml-org/llama.cpp/commit/adb541a6ad077d037edcdca346c6c9624b2aac66) transport RDMA (RoCEv2), [`b114b47397c2`](https://github.com/ggml-org/llama.cpp/commit/b114b47397c287f969e8d02053c880e83e8c40c3) RDMA Apple przez Thunderbolt, [`a46709b683ab`](https://github.com/ggml-org/llama.cpp/commit/a46709b683aba9274d8ab29f5b42f7e551d1dff6) `-sm tensor` z all-reduce między serwerami |
| PR | [#6829](https://github.com/ggml-org/llama.cpp/pull/6829), [#12496](https://github.com/ggml-org/llama.cpp/pull/12496), [#15405](https://github.com/ggml-org/llama.cpp/pull/15405), [#20590](https://github.com/ggml-org/llama.cpp/pull/20590), [#26421](https://github.com/ggml-org/llama.cpp/pull/26421), [#26610](https://github.com/ggml-org/llama.cpp/pull/26610) |
| unpolar | **brak**: to inferencja poza urządzeniem i na wielu maszynach; unpolar liczy lokalnie, jeden element naraz na jednym urządzeniu |

**Problem.** Gdy model przerasta jedną maszynę, każdy token wymaga wymiany danych między hostami, więc liczą się round tripy i pasmo łącza.

**Mechanizm.**

1. [#6829](https://github.com/ggml-org/llama.cpp/pull/6829): backend RPC „proxies all backend operations to a remote server which runs a regular backend (CPU, CUDA, Metal, etc)”; warstwy dzielone między serwery jak w [T30](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism).
2. [#12496](https://github.com/ggml-org/llama.cpp/pull/12496) wysyła hash zamiast danych (w b12110 bufory wag powyżej `HASH_THRESHOLD` = 10 MiB), a serwer bierze dane z lokalnego cache. [#15405](https://github.com/ggml-org/llama.cpp/pull/15405): GRAPH_COMPUTE bez odpowiedzi, czyli jeden round trip mniej; w b12110 graf jest w cache po `uid`.
3. [#20590](https://github.com/ggml-org/llama.cpp/pull/20590) dodał RDMA RoCEv2 negocjowane w HELLO, a [#26421](https://github.com/ggml-org/llama.cpp/pull/26421) RDMA Apple przez Thunderbolt: kolejka UC, krok 128 KiB, 2 MiB przypiętej pamięci na kierunek.
4. [#26610](https://github.com/ggml-org/llama.cpp/pull/26610): `-sm tensor` przez RPC, graf dzielony na granicach redukcji. Klient wysyła do każdego ranku GRAPH_COMPUTE, potem COMM_ALLREDUCE, bez odpowiedzi, a ranki wymieniają częściowe wyniki wprost i dodają je asynchronicznie; F32 z `ne >= 32768` idą jako BF16.

**Efekt.**

- PR #20590 (2 węzły, ConnectX 25GbE, Qwen3-Coder-Next 80B Q8_K_XL, podział warstw): pp2048 TCP 651.48 wobec RDMA 678.42 („+4.1%”), tg256 30.19 wobec 32.16 („+6.5%”).
- PR #26421 (M3 Ultra, Qwen3-0.6B-UD-Q4_K_XL, podział warstw), decode t/s TCP → RDMA Apple: 1 węzeł 304.8; 2 węzły 115.6 → 261.3; 4 węzły 87.7 → 133.5.

**Koszty i ograniczenia.** Nawet z RDMA decode małego modelu na 2 węzłach był wolniejszy niż na 1. RDMA wymaga przypiętych buforów, a `-sm tensor` robi jeden all-reduce na każdy punkt podziału w każdym kroku.

**Jak przenieść do innych silników.** Najpierw usuwać round tripy (komendy bez odpowiedzi, cache grafu, hashe wag), potem przyspieszać transport.

**Przydatność dla unpolar.** Brak: unpolar liczy lokalnie (REQ-LOCAL-INFERENCE), a inferencja na wielu maszynach jest wykluczona.

### T67. Backend OpenVINO: tłumaczenie całego grafu i cache skompilowanych modeli

![T67: Backend OpenVINO: tłumaczenie całego grafu i cache skompilowanych modeli](ggml-org--llama.cpp/t67.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`9789c4ecdc01`](https://github.com/ggml-org/llama.cpp/commit/9789c4ecdc01d571331c14e5197514b53839de4b) backend tłumaczący cgraph na model OpenVINO, [`aee56b3abfeb`](https://github.com/ggml-org/llama.cpp/commit/aee56b3abfeb134218fe5c496c329a1faac1ef28) Qwen3.5 na CPU i GPU oraz cache skompilowanych modeli na dysku |
| PR | [#15307](https://github.com/ggml-org/llama.cpp/pull/15307), [#26952](https://github.com/ggml-org/llama.cpp/pull/26952) |
| unpolar | **częściowa**: OpenVINO obejmuje CPU, GPU i NPU Intela pod Windowsem i Linuksem; backend kopiuje wagi do własnego modelu, co kłóci się z regułą mapowanych wag, więc liczy się pomiar pamięci. |

**Problem.** Backendy ggml liczą graf op po op. Kompilator producenta może zrobić fuzję i dobór kerneli dla całego grafu, ale potrzebuje modelu w swoim formacie, a kompilacja przy każdym nowym kształcie kosztuje sekundy.

**Mechanizm.**

1. [#15307](https://github.com/ggml-org/llama.cpp/pull/15307): `ggml-openvino` tłumaczy cgraph ggml na model OpenVINO: `GgmlOvDecoder` zasila frontend OpenVINO, a potem woła `compile_model` dla CPU, GPU albo NPU Intela. Wagi są requantyzowane pod urządzenie: na CPU Q6_K → int8 gs16, na GPU Q6_K → int8 gs32, na NPU Q4_0/Q4_1 → „int4 gs128 sym”, a Q6_K → fp16.
2. W b12110 skompilowane modele leżą w pamięci (`infer_request_cache`) pod kluczem `compiled_graph_key`: urządzenie, flagi static i stateful, rozmiar porcji prefillu, topologia, typy, kształty, strides, parametry op i tożsamości buforów wag. Q8_0 jest rozkładane na wagi, skale i zero point.
3. [#26952](https://github.com/ggml-org/llama.cpp/pull/26952) dodał opcjonalny cache na dysku (`GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`). Klucz to 64-bitowy FNV-1a topologii, próbkowanych odcisków wag i konfiguracji wpływającej na blob; przed importem sprawdza manifest z odciskami wszystkich wag, więc trafienie pomija requantyzację, konwersję i kompilację.

**Efekt.**

- Commit `aee56b3abfeb` (8B Q4_K_M, GPU): „full requant+convert+compile 15.3s -> import 6.3s (~2.4x faster compile phase)”. Osobna opcja ograniczenia pamięci kompilacji: „flag off -> peak RSS 2800 MB (original), flag on -> 1810 MB”.

**Koszty i ograniczenia.** Requantyzacja zmienia numerykę wobec innych backendów. NPU liczy na stałych kształtach, a każdy nowy kształt grafu to nowa kompilacja, stąd oba cache. Backend dokłada zależność od runtime'u OpenVINO.

**Jak przenieść do innych silników.** Oddanie całego grafu kompilatorowi producenta wymaga cache skompilowanych modeli kluczowanego kształtem i tożsamością wag, a cache na dysku musi przed importem weryfikować manifest wag.

**Przydatność dla unpolar.** Częściowa. OpenVINO obejmuje CPU, GPU i NPU Intela pod Windowsem i Linuksem; backend kopiuje wagi do własnego modelu, co kłóci się z regułą mapowanych wag, więc liczy się pomiar pamięci.

### T68. Backend ET dla Esperanto ET-SoC-1: uberkernel po stronie urządzenia

![T68: Backend ET dla Esperanto ET-SoC-1: uberkernel po stronie urządzenia](ggml-org--llama.cpp/t68.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`082b326fc76f`](https://github.com/ggml-org/llama.cpp/commit/082b326fc76f6e9bbb835b3920a3022bfdb6691c) backend ET z kernelami RISC-V, matmul na TensorFMA i eksperymentalnym uberkernelem |
| PR | [#24179](https://github.com/ggml-org/llama.cpp/pull/24179) |
| unpolar | **brak**: akcelerator RISC-V ET-SoC-1, którego nie ma w urządzeniach Apple; autorzy piszą, że w wydajności bezwzględnej przegrywa nawet z CPU |

**Problem.** ET-SoC-1 to wielordzeniowy akcelerator RISC-V o niskim poborze mocy. Graf ggml to wiele małych op, a każde uruchomienie kernela z hosta kosztuje opóźnienie.

**Mechanizm.** [#24179](https://github.com/ggml-org/llama.cpp/pull/24179) dodał `ggml-et` (jest w b12110):

1. Kernele RISC-V osadzane w bibliotece przy budowaniu (z zapasowym ładowaniem z plików), uruchamiane domyślnie asynchronicznie.
2. MUL_MAT f32, f16 i Q4_0 na silniku macierzowym TensorFMA, FlashAttention f16 i fuzja RMS_NORM+MUL. Op są dzielone między rdzenie „across cacheline instead of row”, a mnożenie Q4_0 dla N < 53 idzie przez vecdot („for better prefill latency”).
3. Eksperymentalny uberkernel („the in-kernel version of device side dispatch”): host wgrywa plan wielu op, a jeden kernel na urządzeniu sam rozdziela kolejne op, zamiast osobnego uruchomienia z hosta na każdy op. Według PR jest „good-to-have if the model supports it”.

**Efekt.** Commity i PR nie podają pomiarów. Tabela wyników jest w PR tylko jako obraz, a tekst mówi: „the absolute performance is not impressive compared to even CPUs. But it still provides better performance per watt”.

**Koszty i ograniczenia.** Sprzęt jest niszowy (karty dopiero planowane). Poprawność op sprawdzano bisekcją op po op (log: „bisect gemma4: disable rms_norm_mul_f32 -- BREAKS OUTPUT”), a testy przechodzą „with minimal modification to loosen bounds a bit”. Uberkernel obsługuje tylko część modeli.

**Jak przenieść do innych silników.** Dispatch po stronie urządzenia: jedno uruchomienie wykonuje cały plan op, co ukrywa opóźnienie startu kerneli z hosta. Ten sam cel mają nagrywane grafy w CUDA ([T27](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)) i ponowne użycie grafu między ubatchami ([T9](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami)).

**Przydatność dla unpolar.** Brak. ET-SoC-1 nie występuje w żadnym urządzeniu unpolar, a sami autorzy piszą, że przegrywa z CPU w wydajności bezwzględnej.

### T69. Serwer: sloty, continuous batching, ponowne użycie prefiksu i prompt cache w RAM

![T69: Serwer: sloty, continuous batching, ponowne użycie prefiksu i prompt cache w RAM](ggml-org--llama.cpp/t69.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`438c2ca83045`](https://github.com/ggml-org/llama.cpp/commit/438c2ca83045a00ef244093d27e9ed41a8cb4ea9) sloty `-np` dekodowane razem i continuous batching `-cb`, [`68e210b3543e`](https://github.com/ggml-org/llama.cpp/commit/68e210b3543e0cc71268bee0920441747679ee13) continuous batching domyślnie, [`7a16ce7db2a7`](https://github.com/ggml-org/llama.cpp/commit/7a16ce7db2a74a223f0f3b9cee66d4539c5bce8f) wybór slotu po najdłuższym wspólnym prefiksie, [`c7181bd29475`](https://github.com/ggml-org/llama.cpp/commit/c7181bd294757dd80a7904e3dd0fea2d0be914e7) `--cache-reuse`: przesuwanie zgodnych fragmentów KV, [`47f931c8f9a2`](https://github.com/ggml-org/llama.cpp/commit/47f931c8f9a26c072d71224bc8013cc66ea9e445) `cache_prompt` domyślnie, [`d00cbea63c67`](https://github.com/ggml-org/llama.cpp/commit/d00cbea63c671cd85a57adaa50abf60b3b87d86f) prompt cache w RAM hosta (`--cache-ram`), [`6c487e2f79de`](https://github.com/ggml-org/llama.cpp/commit/6c487e2f79dea747d70325250121e750ed364b2b) egzekwowany limit RAM prompt cache, [`429460dc0e0c`](https://github.com/ggml-org/llama.cpp/commit/429460dc0e0c52fcf108cd72aadb10e308e4ffa9) `server_slot_sched` i hasz promptu (po b12110) |
| PR | [#3677](https://github.com/ggml-org/llama.cpp/pull/3677), [#6231](https://github.com/ggml-org/llama.cpp/pull/6231), [#7728](https://github.com/ggml-org/llama.cpp/pull/7728), [#9866](https://github.com/ggml-org/llama.cpp/pull/9866), [#10501](https://github.com/ggml-org/llama.cpp/pull/10501), [#16391](https://github.com/ggml-org/llama.cpp/pull/16391), [#25070](https://github.com/ggml-org/llama.cpp/pull/25070), [#32154](https://github.com/ggml-org/llama.cpp/pull/32154) |
| unpolar | **brak**: to funkcje serwera wielu użytkowników; unpolar woła libllama z jednym elementem naraz, prefiks elementu współdzieli już przez `seq_cp`, a dla `qwen35` (IMROPE) serwer i tak wyłącza `--cache-reuse` |

**Problem.** Osobne `llama_decode` na klienta nie wykorzystują sprzętu, a wspólny początek zapytań (system prompt, historia czatu) liczy się od nowa.

**Mechanizm.**

1. [#3677](https://github.com/ggml-org/llama.cpp/pull/3677): sloty `-np`, każdy z sekwencją; w każdym kroku jedno `llama_decode` liczy token każdego generującego slotu i fragmenty nowych promptów (continuous batching, domyślnie od [#6231](https://github.com/ggml-org/llama.cpp/pull/6231)).
2. Z `cache_prompt` (domyślnie od [#10501](https://github.com/ggml-org/llama.cpp/pull/10501)) slot zachowuje tokeny i KV, a nowe zapytanie liczy tylko część za prefiksem; [#7728](https://github.com/ggml-org/llama.cpp/pull/7728) wybiera slot o najdłuższym wspólnym prefiksie. [#9866](https://github.com/ggml-org/llama.cpp/pull/9866) (`--cache-reuse N`) przesuwa zgodne fragmenty za prefiksem przez `seq_rm` i `seq_add` ([T39](#t39-k-shift-i-defragmentacja-kv-cache)) zamiast je liczyć.
3. [#16391](https://github.com/ggml-org/llama.cpp/pull/16391): stany slotów idą do RAM hosta (`llama_state_seq_get_data_ext`, odczyt `llama_state_seq_set_data_ext`, [T70](#t70-zapis-i-odtwarzanie-stanu-pliki-sesji-llama_state_seq-i-context-checkpoints)), a nowe zapytanie dostaje najbardziej podobny prompt. Limity: `--cache-ram` (domyślnie 8192 MiB) i budżet tokenów; [#25070](https://github.com/ggml-org/llama.cpp/pull/25070) egzekwuje limit RAM.

W b12110 `-np -1` daje 4 sloty i zunifikowany KV ([T37](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode)). Przy `can_shift` = false (`qwen35`, IMROPE) serwer wyłącza `--cache-reuse`, a dla modeli decyzyjnych prompt cache w RAM jest domyślnie wyłączony.

**Efekt.**

- PR #9866: pierwsze zapytanie „computes 519 tokens”, drugie „reuses 516 tokens and computes just 1 token”.
- PR #3677, #6231 i #16391 nie podają pomiarów.

**Koszty i ograniczenia.** `--cache-reuse` wymaga K-shiftu i jest przybliżeniem, a prompt cache w RAM kopiuje całe stany sekwencji w obie strony.

**Jak przenieść do innych silników.** Wspólny krok dekodowania, wybór slotu po prefiksie i zrzut bezczynnych stanów do tańszej pamięci nie zależą od llama.cpp.

**Przydatność dla unpolar.** Brak: unpolar woła libllama z jednym elementem naraz, a prefiks elementu współdzieli przez `seq_cp` ([T34](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq)).

### T70. Zapis i odtwarzanie stanu: pliki sesji, llama_state_seq i context checkpoints

![T70: Zapis i odtwarzanie stanu: pliki sesji, llama_state_seq i context checkpoints](ggml-org--llama.cpp/t70.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`1481a9cf25ea`](https://github.com/ggml-org/llama.cpp/commit/1481a9cf25ea2e4abef6b13a57660a35f3e66af1) plik sesji i `--session`, [`beea6e1b16e7`](https://github.com/ggml-org/llama.cpp/commit/beea6e1b16e783a0886e78dec01002a8c00db24d) zapis i odczyt stanu jednej sekwencji, [`d32e03f4495d`](https://github.com/ggml-org/llama.cpp/commit/d32e03f4495d3efa1c5126f53b449f1d429c5664) checkpointy części SWA i API `llama_state_seq_*_ext` z flagami, [`f6dcda390004`](https://github.com/ggml-org/llama.cpp/commit/f6dcda390004b627ef30af378d0c01ad2519289e) checkpointy dla modeli rekurencyjnych i hybrydowych, [`f5ddcd1696ec`](https://github.com/ggml-org/llama.cpp/commit/f5ddcd1696eca5069dc7915f4d4c03c9a709afea) checkpointy co N batchy prefillu, [`0754b7b6fe61`](https://github.com/ggml-org/llama.cpp/commit/0754b7b6fe6109909786bdaa763111167b7410c8) mniej kopii hosta przy checkpointach, [`2d8d612e4c68`](https://github.com/ggml-org/llama.cpp/commit/2d8d612e4c68d3801e556a1b4a028f55ec33ecbb) odtwarzanie do nieciągłych komórek blokami, [`e152332a1598`](https://github.com/ggml-org/llama.cpp/commit/e152332a15986f4b15f79396df1980276b984001) checkpointy przez `std::shared_ptr` (po b12110) |
| PR | [#1169](https://github.com/ggml-org/llama.cpp/pull/1169), [#6341](https://github.com/ggml-org/llama.cpp/pull/6341), [#15293](https://github.com/ggml-org/llama.cpp/pull/15293), [#16382](https://github.com/ggml-org/llama.cpp/pull/16382), [#20087](https://github.com/ggml-org/llama.cpp/pull/20087), [#22558](https://github.com/ggml-org/llama.cpp/pull/22558), [#27991](https://github.com/ggml-org/llama.cpp/pull/27991), [#30137](https://github.com/ggml-org/llama.cpp/pull/30137) |
| unpolar | **brak**: dla `qwen35` każdy checkpoint albo zapisany stan zawiera komórkę stanu rekurencyjnego, ok. 20 MB, czyli więcej niż margines 11,1 MB, a zapisany stan sekwencji na iOS jest wykluczony (PERF-08); fork i wspólny prefiks robi taniej `seq_cp` |

**Problem.** Po restarcie albo zmianie slotu prefill się powtarza, a stanu rekurencyjnego i przyciętego okna SWA nie cofnie `seq_rm`.

**Mechanizm.**

1. [#1169](https://github.com/ggml-org/llama.cpp/pull/1169): plik sesji (hparams, tokeny wejścia, stan kontekstu) pozwala pominąć zgodny prefiks; [#6341](https://github.com/ggml-org/llama.cpp/pull/6341): stan jednej sekwencji, `/slot/save` i `/slot/restore`.
2. Context checkpoints ([#15293](https://github.com/ggml-org/llama.cpp/pull/15293), [#16382](https://github.com/ggml-org/llama.cpp/pull/16382), [#20087](https://github.com/ggml-org/llama.cpp/pull/20087)): z flagą `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` checkpoint to tylko stan SWA albo rekurencyjny. Serwer odtwarza najnowszy checkpoint nie dalej niż wspólny prefiks i usuwa KV attention za nim (domyślnie `--ctx-checkpoints` 32 na slot, `--checkpoint-min-step` 8192 tokeny).
3. Mniej kopii: [#22558](https://github.com/ggml-org/llama.cpp/pull/22558), [#27991](https://github.com/ggml-org/llama.cpp/pull/27991) i [#30137](https://github.com/ggml-org/llama.cpp/pull/30137) (po b12110, `std::shared_ptr`).

**Efekt.**

- PR #1169 (M2, 30B q4_0, prompt z `chat-13B.sh`): bez sesji „prompt eval time = 34721.95 ms / 508 tokens”, z sesją „prompt eval time = 2148.04 ms / 14 tokens”; łącznie „36766.42 ms” wobec „4657.45 ms”.
- #27991 (CUDA): „1,363,616 copies / 25-63 s -> 224 copies / 221-424 ms for the same restores (42,603 cells, 4 runs)”.
- PR #30137 (3× Arc Pro B60): „Grown history, 8-9 retained checkpoints | Cache update | 1039.985 ms | 244.963 ms | 76.4%”.

**Koszty i ograniczenia.** Wrócić można tylko do zapisanej pozycji, checkpoint modelu rekurencyjnego to pełna kopia stanu w RAM, a „Session files are ~GBs large and don't leverage mmap”.

**Jak przenieść do innych silników.** Zapis samego stanu SWA albo rekurencyjnego pozwala modelom hybrydowym wracać do wcześniejszych pozycji.

**Przydatność dla unpolar.** Brak. Interpretacja: checkpoint `qwen35` to ok. 20 MB stanu rekurencyjnego, ponad margines 11,1 MB na iOS (zapisany stan sekwencji wykluczony, PERF-08), a fork taniej robi `seq_cp` ([T44](#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)).

### T71. Speculative decoding z modelem draft: od PoC przez serwer do probabilistycznego draftowania

![T71: Speculative decoding z modelem draft: od PoC przez serwer do probabilistycznego draftowania](ggml-org--llama.cpp/t71.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`47068e517004`](https://github.com/ggml-org/llama.cpp/commit/47068e517004d90f13c16352bb3b4cafd53a00cd) PoC `examples/speculative`, [`6d341ab6c53c`](https://github.com/ggml-org/llama.cpp/commit/6d341ab6c53cd51f2921d986d0090cc8b049b39a) stochastyczna weryfikacja w przykładzie, [`d9d54e498d38`](https://github.com/ggml-org/llama.cpp/commit/d9d54e498d38ec99bbc0031022f9c92711e97bbc) logika w `common/speculative`, [`9ca2e677626f`](https://github.com/ggml-org/llama.cpp/commit/9ca2e677626fce759d5d95c407c03677b9c87a26) model draft w `llama-server`, [`f896d2c34f7b`](https://github.com/ggml-org/llama.cpp/commit/f896d2c34f7bb502c13986830b3ed7d85aac67d9) tokeny draftu we wspólnym batchu serwera, [`68e7ea3eabef`](https://github.com/ggml-org/llama.cpp/commit/68e7ea3eabef29a3e222681c81e0cc7ed070c09d) równoległe drafty wielu sekwencji, [`1fb7ef3e3327`](https://github.com/ggml-org/llama.cpp/commit/1fb7ef3e3327f18f1e99d294115b8493d54e196a) probabilistyczny draft i rejection sampling |
| PR | [#2926](https://github.com/ggml-org/llama.cpp/pull/2926), [#5625](https://github.com/ggml-org/llama.cpp/pull/5625), [#10362](https://github.com/ggml-org/llama.cpp/pull/10362), [#10455](https://github.com/ggml-org/llama.cpp/pull/10455), [#17808](https://github.com/ggml-org/llama.cpp/pull/17808), [#22838](https://github.com/ggml-org/llama.cpp/pull/22838), [#27694](https://github.com/ggml-org/llama.cpp/pull/27694) |
| unpolar | **brak**: unpolar niczego nie generuje; po prefillu czyta logity kodów opcji na ostatniej pozycji, więc nie ma tokenów do zgadywania |

**Problem.** Decode daje jeden token na przebieg i jest ograniczony odczytem wag; mały model (draft) proponuje kilka tokenów, a duży (target) sprawdza je w jednym batchu.

**Mechanizm.**

1. [#2926](https://github.com/ggml-org/llama.cpp/pull/2926): przykład `speculative`; target sprawdza N tokenów draftu (`--draft N`) jednym batchem z logitami na każdej pozycji i przyjmuje zgodny prefiks.
2. [#10362](https://github.com/ggml-org/llama.cpp/pull/10362) przeniósł logikę do `common/speculative`, a [#10455](https://github.com/ggml-org/llama.cpp/pull/10455) do `llama-server` (kontekst draftu na slot, `--draft-max`, `--draft-min`). [#17808](https://github.com/ggml-org/llama.cpp/pull/17808): tokeny draftu we wspólnym batchu serwera; [#22838](https://github.com/ggml-org/llama.cpp/pull/22838): drafty wielu sekwencji dekodowane razem.
3. Weryfikacja probabilistyczna: [#5625](https://github.com/ggml-org/llama.cpp/pull/5625) w przykładzie, [#27694](https://github.com/ggml-org/llama.cpp/pull/27694) jako `--spec-draft-sampling probabilistic` (domyślnie greedy). Target przyjmuje token z `min(1, p/q)`, a po odrzuceniu losuje z `norm(max(0, p - q))`, więc rozkład wyjścia się nie zmienia (Leviathan et al.).

W b12110 greedy (`common_sampler_sample_and_accept_n`) kończy na pierwszej niezgodności i dokłada jeden token targetu.

**Efekt.**

- PR #2926 (Code Llama 34B F16, draft 7B Q4_1, `--top_k 1`, `--draft 16`): „a factor of x2 speed-up” i „~25 t/s for a full-precision F16 34B model on M2 Ultra”, „accept = 82.744%”.
- PR #27694 (RTX 5090, Llama-3.1-8B z draftem 3B Q8_0): przy temperaturze 1.0 accepted length „+15.34%” i throughput „+15.19%”; przy temperaturze 0 „+0.00%”.

**Koszty i ograniczenia.** Draft wymaga zgodnego słownika albo universal assisted decoding, a drugi model zajmuje pamięć na wagi i KV cache. Przy temperaturze > 0 draft greedy traci akceptację („acceptance falls away as temperature rises”), co poprawia dopiero #27694. Modele rekurencyjne wymagają cofania stanu ([T49](#t49-rollback-stanu-rekurencyjnego-dla-speculative-decoding-snapshoty-stanu-potem-replay)).

**Jak przenieść do innych silników.** Potrzebny jest batch z logitami na każdej pozycji i tanie cofanie KV cache.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc nie ma czego zgadywać.

### T72. Speculative decoding bez modelu draft: lookup n-gramów, lookahead i self-speculative

![T72: Speculative decoding bez modelu draft: lookup n-gramów, lookahead i self-speculative](ggml-org--llama.cpp/t72.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`922754a8d600`](https://github.com/ggml-org/llama.cpp/commit/922754a8d60080e956891f6cee1fb03aa48d57c6) przykład lookahead decoding, [`7082d24cec35`](https://github.com/ggml-org/llama.cpp/commit/7082d24cec35e9ce9147535a2224dfc67ee0a78c) prompt lookup decoding, [`50ccaf5eacb5`](https://github.com/ggml-org/llama.cpp/commit/50ccaf5eacb50a2ca378a4ef0dc7aeb45fead652) n-gramy z kontekstu uzupełnione statystykami korpusu, [`72d3b1898a9c`](https://github.com/ggml-org/llama.cpp/commit/72d3b1898a9c81152710cc37dd1dfd26764055d9) self-speculative decoding w serwerze, [`dabaa2e77a9d`](https://github.com/ggml-org/llama.cpp/commit/dabaa2e77a9d94ee1466ce55f9ff47d5c1daae43) `ngram-mod` z rolling hashem |
| PR | [#4207](https://github.com/ggml-org/llama.cpp/pull/4207), [#4484](https://github.com/ggml-org/llama.cpp/pull/4484), [#5479](https://github.com/ggml-org/llama.cpp/pull/5479), [#18471](https://github.com/ggml-org/llama.cpp/pull/18471), [#19164](https://github.com/ggml-org/llama.cpp/pull/19164) |
| unpolar | **brak**: draft z n-gramów przyspiesza tylko generowanie tekstu, który się powtarza, a unpolar niczego nie generuje |

**Problem.** Model draft ([T71](#t71-speculative-decoding-z-modelem-draft-od-poc-przez-serwer-do-probabilistycznego-draftowania)) zajmuje pamięć, a w wielu zadaniach (edycja kodu, streszczenie) następne tokeny już wystąpiły w prompcie albo wyjściu, więc da się je zgadnąć bez drugiej sieci.

**Mechanizm.** Weryfikacja jest ta sama co przy modelu draft.

1. Lookahead ([#4207](https://github.com/ggml-org/llama.cpp/pull/4207)): jeden `llama_batch` zawiera token wejściowy, okno lookahead (W, N) i G n-gramów do weryfikacji.
2. Prompt lookup ([#4484](https://github.com/ggml-org/llama.cpp/pull/4484)) szuka n-gramów w tokenach wejścia, a [#5479](https://github.com/ggml-org/llama.cpp/pull/5479) dokłada statystyki korpusu; `ngram-cache` w b12110 ma trzy cache: kontekstu, wcześniejszych generacji i korpusu.
3. Self-speculative w serwerze ([#18471](https://github.com/ggml-org/llama.cpp/pull/18471), `ngram-map`): wzorzec długości `draft-min` jest szukany w historii tokenów, a kolejne `draft-max` tokenów staje się draftem.
4. `ngram-mod` ([#19164](https://github.com/ggml-org/llama.cpp/pull/19164)): hash LCG n-gramu wskazuje następny token, a rolling hash ostatnich `n` tokenów wybiera kolejne; jedna pula, „Lightweight (~16 MB)”, jest wspólna dla wszystkich slotów.

**Efekt.**

- PR #18471, gpt-oss-120b w VRAM, korzystny przypadek: eval „181.24 tokens per second” → „445.75 tokens per second”, „draft acceptance rate = 0.76827”; Qwen3-235B z dużym offloadem: „11.77” → „21.00 tokens per second”, akceptacja 0.86304. Autor: „This speedup factor (from ~12 to ~21 tokens/s) occurs only in favorable cases with large repeated sections!”
- PR #5479 (3x P40, Miqu q5_K_M): end-to-end „up to ~1.11”.

**Koszty i ograniczenia.** Zysk jest tylko przy powtórzeniach wejścia albo wcześniejszego wyjścia. Lookahead „requires large batches to be decoded, which in turn requires a lot of FLOPS even for single stream”, a `lookup.bin` z 541 MiB tekstu ma 352 MiB.

**Jak przenieść do innych silników.** Hash ostatnich n tokenów daje draft bez drugiego modelu i przy stałej pamięci.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc nie ma czego zgadywać z historii.

### T73. Drafting z cech modelu docelowego: MTP, EAGLE3, DFlash i DSpark

![T73: Drafting z cech modelu docelowego: MTP, EAGLE3, DFlash i DSpark](ggml-org--llama.cpp/t73.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`255582687b8d`](https://github.com/ggml-org/llama.cpp/commit/255582687b8dd211fdbc582e43ab842491554e94) głowa MTP jako drafter i częściowe `seq_rm` dla Gated DeltaNet, [`88a39274ecf8`](https://github.com/ggml-org/llama.cpp/commit/88a39274ecf88ba11686acd357b59685b1cbf03d) EAGLE3, [`d1b34251bc57`](https://github.com/ggml-org/llama.cpp/commit/d1b34251bc57b696a5c91968069f8a0e6be13ef4) DFlash, [`84075273c82f`](https://github.com/ggml-org/llama.cpp/commit/84075273c82f7681d43436b692073cbd4ab15fe9) DSpark, [`b10f9ca58c89`](https://github.com/ggml-org/llama.cpp/commit/b10f9ca58c89ccfc3653ac01e979dd085d582b76) DFlash2 |
| PR | [#22673](https://github.com/ggml-org/llama.cpp/pull/22673), [#18039](https://github.com/ggml-org/llama.cpp/pull/18039), [#22105](https://github.com/ggml-org/llama.cpp/pull/22105), [#25173](https://github.com/ggml-org/llama.cpp/pull/25173), [#27816](https://github.com/ggml-org/llama.cpp/pull/27816) |
| unpolar | **brak**: te metody przyspieszają generowanie tokenów, a unpolar niczego nie generuje; opcjonalne tensory MTP grafu `qwen35` b12110 pomija przy domyślnym `load_mtp = false` |

**Problem.** Osobny model draft ([T71](#t71-speculative-decoding-z-modelem-draft-od-poc-przez-serwer-do-probabilistycznego-draftowania)) nie widzi stanu targetu; drafter czytający jego ukryte stany może być mniejszy i trafniejszy.

**Mechanizm.**

1. MTP ([#22673](https://github.com/ggml-org/llama.cpp/pull/22673)): głowa multi-token prediction (`blk.N.nextn.*`: `enorm`, `hnorm`, `eh_proj`, blok i głowa) z tego samego GGUF to osobny model z własnym kontekstem; stany targetu dostaje przez hook.
2. EAGLE3 ([#18039](https://github.com/ggml-org/llama.cpp/pull/18039)): fuzja cech z wybranych warstw targetu (8B: 12288 → 4096), 1 warstwa dekodera i `d2t` ze słownika draftu na targetu.
3. DFlash ([#22105](https://github.com/ggml-org/llama.cpp/pull/22105)): kilka warstw transformera z cechami targetu w KV cache daje cały blok jednym forwardem zamiast K kroków draftu („an independent argmax at each block position”).
4. DSpark ([#25173](https://github.com/ggml-org/llama.cpp/pull/25173)) dodaje liczony na urządzeniu bias logitów `markov_w2 · markov_w1[prev]` i próbkuje blok od lewej; [#27816](https://github.com/ggml-org/llama.cpp/pull/27816) (z #27342) dodał DFlash2.

**Efekt.**

- PR #22673 (DGX Spark, `qwen3.6-q8_0`, `--spec-draft-n-max 3`): 7.0–7.7 → 13.9–21.6 tok/s, „aggregate_accept_rate”: 0.7218, „wall_s_total”: 201.07 → 83.8.
- PR #18039: LLaMA3.1-8B BF16, RTX A6000 44.5 → 146.2 t/s, „3.28x”; GPT-OSS-20B, DGX Spark 61.4 → 54.50 t/s, „0.89x”. PR #22105 (Qwen3.6-27B Q4_K_M): coding „3.11x”, rag „4.07x”, qa „2.20x”.
- PR #25173 (RTX 4090, Qwen3-8B bf16, greedy): 58.15 → 109.10 t/s, „1.88×”; sam DFlash 90.00 t/s. PR #27342 (M5 Pro, Qwen3.8-27B Q4_K_M, temperatura 1.0): DFlash2 10.42 → 19.31 TPS, „1.85×”.

**Koszty i ograniczenia.** Draft musi być wytrenowany pod target albo głowa MTP w checkpoincie; EAGLE3 spowalnia GPT-OSS-20B (MoE), a MTP prefill (kopie D2H embeddingów).

**Jak przenieść do innych silników.** Potrzebny jest hook na stany warstw bez kopii na hosta, kontekst draftu z własnym KV cache i cofanie stanu ([T49](#t49-rollback-stanu-rekurencyjnego-dla-speculative-decoding-snapshoty-stanu-potem-replay)).

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, a b12110 pomija tensory `nextn` grafu `qwen35` (`load_mtp = false`).

### T74. Sampling: łańcuch samplerów na CPU i sampling na backendzie

![T74: Sampling: łańcuch samplerów na CPU i sampling na backendzie](ggml-org--llama.cpp/t74.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`1182cf4d4f6e`](https://github.com/ggml-org/llama.cpp/commit/1182cf4d4f6ee383b92695c2e3fe438086dcdba7) bucket sort dla top-k, [`b0f27361f353`](https://github.com/ggml-org/llama.cpp/commit/b0f27361f3539a81d983a8b045f3c61e682d9fc0) greedy bez softmaksu po całym słowniku, [`e92d53b29e39`](https://github.com/ggml-org/llama.cpp/commit/e92d53b29e393fc4c0f9f1f7c3fe651be8d36faa) bucket sort w top-p i min-p, `dist` bez sortowania, [`d3dce4e0a5f2`](https://github.com/ggml-org/llama.cpp/commit/d3dce4e0a5f2fd497a312a3152f2eab939f0d519) sampling na backendzie w grafie modelu, [`dd1ea524333b`](https://github.com/ggml-org/llama.cpp/commit/dd1ea524333b1e697489067d7a4c39c60d32beee) wiele wyjść na sekwencję, [`d0b490f25ede`](https://github.com/ggml-org/llama.cpp/commit/d0b490f25edec147b4dcd69cce31c7d1099dff1d) argmax dla łańcuchów z temperaturą 0 |
| PR | [#5109](https://github.com/ggml-org/llama.cpp/pull/5109), [#9605](https://github.com/ggml-org/llama.cpp/pull/9605), [#15665](https://github.com/ggml-org/llama.cpp/pull/15665), [#17004](https://github.com/ggml-org/llama.cpp/pull/17004), [#25532](https://github.com/ggml-org/llama.cpp/pull/25532), [#29797](https://github.com/ggml-org/llama.cpp/pull/29797) |
| unpolar | **brak**: unpolar nie próbkuje; czyta kilka logitów kodów opcji na ostatniej pozycji i sam liczy po nich softmax float32, więc samplery llama.cpp nie są na jego ścieżce |

**Problem.** Sortowanie albo softmax po słowniku rzędu 150–260 tys. tokenów kosztuje przy każdym tokenie, a na GPU dochodzi kopia wiersza logitów na hosta.

**Mechanizm.**

1. Łańcuch CPU (`src/llama-sampler.cpp`): top-k z [#5109](https://github.com/ggml-org/llama.cpp/pull/5109) liczy histogram 128 kubełków na [−10, 10] i sortuje tylko kubełki potrzebne do k (w b12110 `llama_token_data_array_partial_sort`, dla k ≤ 128 `std::partial_sort`). [#9605](https://github.com/ggml-org/llama.cpp/pull/9605): przy temperaturze ≤ 0 największy logit bez softmaksu po słowniku (w b12110 jednym przejściem). [#15665](https://github.com/ggml-org/llama.cpp/pull/15665): bucket sort także w top-p i min-p, `dist` nie sortuje, a softmax sortuje tylko na żądanie (`do_sort`).
2. Sampling na backendzie ([#17004](https://github.com/ggml-org/llama.cpp/pull/17004)): samplery trafiają do grafu modelu (`build_sampling`), więc z urządzenia wraca tylko token albo przefiltrowane logity; argsort na CUDA przeszedł na CUB `DeviceRadixSort` i `DeviceSegmentedSort`. W b12110 `backend_sampling` ma domyślnie `false`, dla draftów `true`.
3. [#25532](https://github.com/ggml-org/llama.cpp/pull/25532): wiele wyjść na sekwencję, czyli weryfikacja draftów na urządzeniu. [#29797](https://github.com/ggml-org/llama.cpp/pull/29797): łańcuchy z temperaturą 0 kończą się argmaxem.

**Efekt.**

- PR #5109 (Ryzen-5975WX i RTX-4080, t/s): `--top-k 1000` „3353” → „6075” (1.812), `--top-k 8000` „783” → „2292” (2.927).
- #17004 (RTX PRO 6000): `ARGSORT(type=f32,ne=[200000,1,1,1])` „861.34 us/run” → „63.48 us/run”; gpt-oss-20b-mxfp4 z `--backend-sampling` przed tą zmianą i po niej: eval „278.40” → „373.50 tokens per second”.
- PR #25532 (RTX 5090, `draft-mtp`): „perf improvement of ~8%”; PR #29797 (RTX PRO 6000 Blackwell): „+6.6%”.

**Koszty i ograniczenia.** Sampling na backendzie był przy wprowadzeniu „Not compatible with grammar sampling”.

**Jak przenieść do innych silników.** Filtr przed softmaksem (top-k przez histogram, min-p bez sortowania), a na GPU redukcja w grafie i kopia samego wyniku.

**Przydatność dla unpolar.** Brak. unpolar nie próbkuje, tylko liczy softmax float32 po kilku logitach kodów opcji.

### T75. Tokenizer i słownik: szybsze ładowanie słownika i tokenizacja

![T75: Tokenizer i słownik: szybsze ładowanie słownika i tokenizacja](ggml-org--llama.cpp/t75.svg)

| | |
| --- | --- |
| Kategoria | `serving-io` |
| Commity | [`e37e69dcc3d5`](https://github.com/ggml-org/llama.cpp/commit/e37e69dcc3d52f21222a63cafed2a71b3f6b53c6) iterator regexu w pre-tokenizerze BPE, [`824eaecf486f`](https://github.com/ggml-org/llama.cpp/commit/824eaecf486f5ce0070f71501094b60f3cd70864) szybsze ładowanie słownika (w b12110), [`2a487782f2f2`](https://github.com/ggml-org/llama.cpp/commit/2a487782f2f218bc6c01e1f366a7e73f002faf08) pętla merge'ów BPE bez tymczasowych napisów (po b12110), [`a43d06ef9059`](https://github.com/ggml-org/llama.cpp/commit/a43d06ef90598b075210208f4f21a2a6f00e05d4) kodowanie bajtów i UTF-8 bez zbędnych konwersji (po b12110) |
| PR | [#2876](https://github.com/ggml-org/llama.cpp/pull/2876), [#30679](https://github.com/ggml-org/llama.cpp/pull/30679), [#32859](https://github.com/ggml-org/llama.cpp/pull/32859), [#33164](https://github.com/ggml-org/llama.cpp/pull/33164) |
| unpolar | **częściowa**: szybsze ładowanie słownika już jest w b12110, przyspieszenia tokenizacji z HEAD mierzono na 145–180 KB tekstu, a pozycji „vocabulary” 14,7 MB z ledgera iOS żaden commit nie zmniejsza |

**Problem.** Tokenizer BPE działa na CPU przy każdym prompcie, a słownik ładuje się przy każdym starcie procesu. Ładowanie słownika rzędu 150–260 tys. tokenów i do 515 tys. merge'ów trwało setki milisekund, a tokenizacja traciła czas na regex, kopie napisów i powtórne konwersje UTF-8.

**Mechanizm.**

1. [#2876](https://github.com/ggml-org/llama.cpp/pull/2876): pre-tokenizer BPE przechodzi po dopasowaniach `std::sregex_iterator` zamiast `regex_search` z kopią reszty tekstu (`m.suffix()`) po każdym słowie, bo „most of the time is being spent in processing a regular expression”. W b12110 Qwen3.5 całkiem omija `std::regex`: dostaje `LLAMA_VOCAB_PRE_TYPE_QWEN35` i ręcznie pisany `unicode_regex_split_custom_qwen35` (`src/unicode.cpp`).
2. [#30679](https://github.com/ggml-org/llama.cpp/pull/30679), w b12110: `gguf_kv_to_str` nie buduje pełnych napisów metadanych (dla dużego słownika „up to 2MB data”) tylko po to, by wypisać 40 znaków w logu; pętla merge'ów czyta C-stringi zamiast tworzyć `std::string` dla każdego wpisu; `llama_decode_text` zamienia kod punktowy na bajty bezpośrednio.
3. [#32859](https://github.com/ggml-org/llama.cpp/pull/32859), tylko HEAD: pętla merge'ów nie tworzy tymczasowych `std::string`. Test nieaktualnego bigramu porównuje długości, a klucze `bpe_ranks` to `pair<string_view, string_view>` wskazujące napisy w `std::deque<std::string>` wypełnianej przy ładowaniu.
4. [#33164](https://github.com/ggml-org/llama.cpp/pull/33164), tylko HEAD: `unicode_byte_encoding_process()` koduje bajty od razu zamiast dekodować i kodować ponownie, `unicode_regex_split()` dopisuje UTF-8 bez tymczasowego napisu na każdy kod punktowy, a `unicode_byte_to_utf8()` zwraca `const &`.

W b12110 słownik trzyma tekst każdego tokenu w `id_to_token[i].text` i drugi raz jako klucz `token_to_id` (`std::unordered_map<std::string, llama_token>`). Przy ładowaniu buduje też `cache_token_to_piece` dla wszystkich tokenów, a `bpe_ranks` przechowuje parę napisów dla każdego merge'a.

**Efekt.**

- PR #2876: „tokenization now runs 10X faster” (dane perplexity Falcona, bez tabeli).
- PR #30679, czas ładowania słownika (sprzęt niepodany): qwen2 (151 936 tokenów, 151 387 merge'ów) 265.1 → 173.8 ms „-34%”, deepseek-llm (102 400 tokenów) 162.3 → 114.8 ms „-29%”, gemma-4 (262 144 tokenów, 514 906 merge'ów) 760.5 → 482.3 ms „-37%”.
- PR #32859, tokenizacja 145.8 KB tekstu syntetycznego: qwen2 35.4 → 18.2 ms „-49%”, gemma-4 71.6 → 34.4 ms „-52%”; „Token id sequences are identical before and after on all vocabs”.
- PR #33164, ok. 180 KB tekstu: qwen2 20.00 → 16.39 ms „-18%”, llama-bpe 9.98 → 5.99 ms „-40%”.
- Żaden z tych PR nie mierzy pamięci.

**Koszty i ograniczenia.** To poprawki narzutu CPU bez zmiany wyników (`test-tokenizer-0` przechodzi). Interpretacja: #32859 nie zmniejsza pamięci słownika. Dwa napisy merge'a (2 × 24 B w libc++) przechodzą z klucza mapy do `std::deque`, a klucz dostaje dwa `std::string_view` (2 × 16 B), więc przybywa ok. 32 B na merge. Modele bez własnego splittera nadal używają `std::regex`, który na długich powtórzeniach przepełniał stos; dla Qwen2 naprawił to [`0d049d6a9245`](https://github.com/ggml-org/llama.cpp/commit/0d049d6a9245ccffc6073743ff8b6bb24ac6a47b).

**Jak przenieść do innych silników.** Napisy tokenów i merge'ów warto trzymać w jednym ciągłym buforze, a mapy budować na `string_view`; nie warto też składać pełnych napisów metadanych tylko dla logu. Ręcznie pisany pre-tokenizer dla rodziny modeli jest szybszy niż `std::regex` i nie ma rekurencji. Każdą zmianę trzeba sprawdzić testem identyczności id tokenów na kilku słownikach.

**Przydatność dla unpolar.** Częściowa. Tokenizer i słownik są na ścieżce iPhone'a niezależnie od backendu, ale te commity niewiele tam dają. Poprawka ładowania z #30679 już jest w b12110 i skraca start świeżego procesu (karta O13). Interpretacja z liczb #32859 (qwen2: 35.4 ms na 145.8 KB przed zmianą): prompt do ok. 1 000 tokenów to kilka KB tekstu i ok. 1 ms tokenizacji, więc HEAD oszczędziłby poniżej 0,1% z 1 339 ms na element, bez wpływu na odczyty. Ważniejsza jest pamięć: „vocabulary” 14,7 MB to jeden ze znanych celów w ledgerze iOS. `id_to_token`, `token_to_id` i `cache_token_to_piece` rosną z liczbą tokenów, a `bpe_ranks` z liczbą merge'ów, więc przycięcie słownika do 40 000 tokenów w `pico-t` już je zmniejszyło (o ile przycięto też merge'e). Żaden z tych commitów nie zmniejsza ich dalej. Kroki:

1. Rozłożyć 14,7 MB: na iPhone Air w trzech świeżych procesach zmierzyć `phys_footprint` przed i po `llama_model_load_from_file` z `vocab_only = true` dla `pico-t` i zapisać z logu llama.cpp `n_merges` oraz „token to piece cache size”.
2. Jeśli większość to struktury słownika, przygotować łatkę llama.cpp (karta O12): jedna kopia tekstu tokenu (klucze `token_to_id` jako `std::string_view` do `id_to_token`) i napisy merge'ów w jednym buforze. Zmierzyć w trzech świeżych procesach pik `phys_footprint` i ms na element; odczyty muszą być identyczne (więc w granicy 0,01), bo id tokenów się nie zmieniają.
3. Przy przejściu na pin po b12110 sprawdzić, czy #32859 nie podnosi piku.

## Ślepe zaułki i regresje

- **Instrukcje wybierane przy kompilacji.** Pierwszy SDOT został wycofany po kilku godzinach ([`c80e2a8f2ade`](https://github.com/ggml-org/llama.cpp/commit/c80e2a8f2adeda202cbffe76ef800f134e51f03f): „There are some reports for illegal instruction”), a próba poprawnego wykrywania flag ARM przez `-march=native` została cofnięta tego samego dnia ([`9eb9a1331dec`](https://github.com/ggml-org/llama.cpp/commit/9eb9a1331dec83098c858150cd0a8ad9f6d8f46c), bez podanego powodu). Ładowanie `int8x16x4_t` przez `vld4q_s8` cofnięto przez błąd kompilacji w GCC ([`0bf7cf1b296f`](https://github.com/ggml-org/llama.cpp/commit/0bf7cf1b296fc9fca05411b37afdf08a531487d2)). Lekcja: kernel zależny od rozszerzenia ISA potrzebuje albo wyboru w czasie działania ([T19. Warianty backendu CPU i wykrywanie cech procesora w czasie działania](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania)), albo jawnej flagi celu w każdym buildzie ([T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)).
- **Pule pamięci i wątków.** Pula `cudaMallocAsync` przetrwała trzy dni ([`48ade94538fa`](https://github.com/ggml-org/llama.cpp/commit/48ade94538fa509465d71023e49d07aab0ec8cd5)), zanim zastąpiła ją pula na pamięci wirtualnej ([T32. Pula VRAM na pamięci wirtualnej (VMM) dla buforów tymczasowych](#t32-pula-vram-na-pamięci-wirtualnej-vmm-dla-buforów-tymczasowych)). Jedna pula wątków dla `-t` i `-tb` została cofnięta, bo „each pool needs to match the respective n_threads exactly” ([`3e7344670adf`](https://github.com/ggml-org/llama.cpp/commit/3e7344670adf63ce28527a4d42f2d71eca27c41e)).
- **Mniej synchronizacji.** Druga próba usunięcia synchronizacji w schedulerze wróciła po 4 dniach ([`86b94708f224`](https://github.com/ggml-org/llama.cpp/commit/86b94708f22478f900b76ca02e316f4f3418faff): „the perf regressions are not restriced to EOL AMD HW”), a kernele FA wyjęto z PDL po race condition na DGX Spark ([`241cbd41d21f`](https://github.com/ggml-org/llama.cpp/commit/241cbd41d21fca058c5ce900502e5d6d8d5b041b)). Lekcja: oszczędność na synchronizacji jest warta 1–2%, a jej koszt to błędy trudne do wykrycia ([T7. Scheduler backendów: podział grafu na splity, kopie wejść i synchronizacje](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje), [T29. Nakładanie kerneli na GPU: współbieżne streamy w grafie i Programmatic Dependent Launch](#t29-nakładanie-kerneli-na-gpu-współbieżne-streamy-w-grafie-i-programmatic-dependent-launch)).
- **Fuzje, które zmieniły liczby.** Kernel redukcji ekspertów MoE w CUDA cofnięto, bo „causes some weird perplexity behavior which I can't explain” ([`64fe17fbb84f`](https://github.com/ggml-org/llama.cpp/commit/64fe17fbb84f493dbc33e4c13042953c4f5bfaeb)); wrócił w innej postaci dopiero po 10 miesiącach ([T28. Fuzje operacji w backendzie CUDA: RMSNorm z mnożeniem, router MoE, gate/up z GLU](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu)).
- **Szybsze ścieżki, które najpierw przegrywały.** MMQ na `__dp4a` było wolniejsze od cuBLAS na RTX 3090 („1042 | 924 | 0.89”, [T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)), kernel FA na `mma` cofał małe batche („0.72” przy ub 64, [T26. Kernele FlashAttention na CUDA: vec, tile i mma, pakowanie GQA i odczyt kwantyzowanego KV](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv)), a llamafile sgemm wyłączono na pięć dni z powodu MoE ([`3b8f1ec4b187`](https://github.com/ggml-org/llama.cpp/commit/3b8f1ec4b18770531d0b1d792f3edf08254e4f0c), [T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)). Wszystkie trzy wróciły po poprawkach, a wybór ścieżki zależy dziś od liczby tokenów.
- **Mechanizmy zastąpione lepszymi.** Podział mnożeń po wierszach (`-sm row`) usunięto z CUDA, bo wymagał „a synchronization after every single operation”, a zastąpił go tensor parallelism ([`74976e1aefd8`](https://github.com/ggml-org/llama.cpp/commit/74976e1aefd8d64845ae5510674b36079c855c0c), [T30. Wiele GPU: podział wierszy, podział warstw z pipeline parallelism i tensor parallelism](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)). FA przez rocWMMA usunięto, bo „all relevant AMD hardware can use the better kernel” ([`fa72aeccb239`](https://github.com/ggml-org/llama.cpp/commit/fa72aeccb23947074c12b5fec25f5b6ced28cbfe)). Backend Kompute usunięto w całości ([`d4cdd9c1c3ce`](https://github.com/ggml-org/llama.cpp/commit/d4cdd9c1c3cebdafca735958597de4ff7b7c0f54)). Ścieżki non-fused Gated DeltaNet stały się martwym kodem po wymuszeniu opu fused i zniknęły po b12110 ([`ccd360f060a0`](https://github.com/ggml-org/llama.cpp/commit/ccd360f060a0f17b87ee0d4c5d91ee84cfdff484), [T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)); dla unpolar to istotne, bo razem z nimi znika jedyna gotowa forma chunked GDN na CPU.
- **Domyślne ustawienia cofnięte po zgłoszeniach.** Direct I/O wyłączono domyślnie miesiąc po wprowadzeniu ([`c5c64f72ac45`](https://github.com/ggml-org/llama.cpp/commit/c5c64f72ac452b4be8335631ac9269f10355b597)), leniwe ładowanie tensorów wyłączono na iGPU ([`f3f1a8f2760f`](https://github.com/ggml-org/llama.cpp/commit/f3f1a8f2760f28325a5ec20c05b171e5b7c83a29)), wyłączenie kwantyzacji KV dla warstw SWA ([`17193cce3403`](https://github.com/ggml-org/llama.cpp/commit/17193cce34036a6488b092ca79313d4ee1f895f5)) cofnięto następnego dnia ([`39b27f0da027`](https://github.com/ggml-org/llama.cpp/commit/39b27f0da0271c06986cb31b68bc0fe68e780616)), a wymuszanie pełnych subgroup we FA Vulkana dla kart Intela cofnięto ([`067b8d7af3f4`](https://github.com/ggml-org/llama.cpp/commit/067b8d7af3f4775b1ad39470d1860696a8a7b3a3), [T59. Backend Vulkan: shadery SPIR-V, lżejsze bariery, fuzje i mat-vec na iloczynach int8](#t59-backend-vulkan-shadery-spir-v-lżejsze-bariery-fuzje-i-mat-vec-na-iloczynach-int8)). Metal stracił kwantyzowane kernele FA dla rozmiarów głów niebędących wielokrotnością 32 ([`035b8c1745d9`](https://github.com/ggml-org/llama.cpp/commit/035b8c1745d9881476996ac7825705aa427d1635)).
- **Repack w nowych kształtach.** Obsługę tensorów 3D w przepakowanym `mul_mat` cofnięto i wprowadzono ponownie w innej formie ([`2776db6c810c`](https://github.com/ggml-org/llama.cpp/commit/2776db6c810cc08b44b68326204a6c6a228ad4ff), [T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)).

## Lekcje dla innych silników

1. **Kwantyzuj aktywacje do formatu wag i licz wewnętrzną pętlę na liczbach całkowitych** ([T1. Blokowe formaty Q4_0–Q8_0 i kwantyzacja aktywacji do Q8_0 w iloczynach skalarnych](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych), [T24. MMQ: kwantyzowany GEMM na int8, stream-k i wybór kernela według liczby tokenów](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów)). Dotyczy wszystkich: lokalnych CPU, mobilnych i serwerowych GPU. Warunek: format wag z blokami o stałej długości i skalą na blok.
2. **Nie przenoś wag do pamięci procesu, jeśli nie musisz** ([T5. Ładowanie wag: mmap, formaty ggjt i GGUF, direct I/O i leniwe odczyty tensorów](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). Mapowanie pliku z wyrównanymi danymi oddziela rozmiar modelu od limitu pamięci procesu; to warunek działania na telefonach. Kopie wag (repack, pakowanie dla bibliotek) trzeba wtedy liczyć jako pełny koszt pamięci ([T15. Repacking wag na CPU: przeplecione bloki i kernele GEMV/GEMM jako dodatkowy typ bufora](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora), [T18. KleidiAI: mikrokernele Arm z wyborem w czasie działania (dotprod, i8mm, SME2)](#t18-kleidiai-mikrokernele-arm-z-wyborem-w-czasie-działania-dotprod-i8mm-sme2)).
3. **Planuj pamięć pośrednią według czasu życia tensorów w grafie i rezerwuj na realny kształt** ([T6. Alokator grafu (ggml-alloc): jeden bufor obliczeń planowany według ostatniego użycia tensorów](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów), [T8. Logity tylko dla wybranych tokenów: bufor wyjściowy, out_ids i limit n_outputs_max](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)). Dla silników lokalnych i mobilnych: bufor obliczeń warto zarezerwować dla rzeczywistej liczby wyjść, a nie dla rozmiaru batcha.
4. **Każdą rekurencję i attention licz jednym opem, który nie materializuje dużych tensorów pośrednich** ([T33. FlashAttention jako op ggml i jego implementacja na CPU: online softmax, kafelki i podział KV](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv), [T43. Fused GATED_DELTA_NET: jeden op na warstwę Gated DeltaNet zamiast podgrafu](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu), [T45. SSM_CONV i SSM_SCAN: rekurencja Mamby w jednym opie, równe podziały ubatcha i konwolucja na CPU](#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu)). Zysk to głównie pamięć; czas zależy od tego, czy kernel ma wersję równoległą po tokenach.
5. **Utrzymuj stały kształt grafu między wywołaniami** ([T36. Zapisy KV przez ggml_set_rows, wyrównanie n_kv i stały kształt grafu](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu), [T9. Ponowne użycie grafu obliczeń między ubatchami](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami), [T27. CUDA graphs: graf tokenu nagrany raz i odtwarzany, potem dzielony na kawałki](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)). Wtedy da się ponownie używać grafów, nagrywać sekwencje kerneli i planować pamięć raz. Najwięcej daje przy decode na GPU.
6. **BLAS producenta wołaj tylko powyżej progu i z ograniczonym buforem** ([T16. Backend BLAS: wagi dekwantyzowane do F32 i cblas_sgemm dla ubatchy od 32 tokenów](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Dekwantyzacja całej macierzy do F32 przy każdym wywołaniu kosztuje pamięć równą największej wadze; plastry albo ścieżka int8 ([T13. llamafile sgemm (tinyBLAS): GEMM na rejestrach CPU dla prefillu bez zmiany układu wag](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)) to usuwają. Dotyczy silników CPU, zwłaszcza mobilnych.
7. **Wybór kerneli musi pasować do sposobu dystrybucji binarki** ([T19. Warianty backendu CPU i wykrywanie cech procesora w czasie działania](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania), [T14. Instrukcje int8 na ARM: SDOT, SMMLA (i8mm) i SVE w iloczynach skalarnych](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). Biblioteki współdzielone pozwalają wybierać warianty w czasie działania, statyczne buildy (np. na iOS) potrzebują jawnej flagi celu.
8. **Wątki: jedna trwała pula, pauza w bezczynności, bariery w osobnych liniach cache** ([T17. Pula wątków CPU: OpenMP albo trwały threadpool ggml, hybrydowe odpytywanie, bariery i pauza](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)). Dla urządzeń zasilanych z baterii pauza zmienia zużycie energii bardziej niż przepustowość (6,1 W → 0,7 W w #32378).
9. **Mierz względem właściwego punktu odniesienia.** Najmocniejsze pomiary prefillu na Apple w tej historii (repack, KleidiAI) porównują się ze ścieżką CPU bez BLAS-u, a nie z Accelerate. Dla wdrożeń, które już używają BLAS-u producenta, nie mówią one, czy zmiana się opłaci.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`a4e4ef8d00c4`](https://github.com/ggml-org/llama.cpp/commit/a4e4ef8d00c417297e100ffa6a021b2f77b66663) z 2026-12-09; jednostką jest commit squash (llama.cpp merguje pull requesty przez squash). Analiza zaczęła się od HEAD [`527b67126eda`](https://github.com/ggml-org/llama.cpp/commit/527b67126edabbaec810786ef4ffa98046f6e7b0) z 2026-12-06, a 94 commity z kolejnych trzech dni dołączono przed publikacją.
- Pominięte automatycznie: 1428 commitów (1424 zmieniające tylko docs, CI lub testy, 4 puste). Z pozostałych 11 695 commitów 11 606 starszych przejrzało po opisie i katalogach 8 subagentów, po ok. 1450 wierszy; skrypt sprawdził, że każdy wiersz ma dokładnie jeden werdykt. 89 nowszych przejrzał autor raportu. Kandydatów było 3402 i jeden dopisany ręcznie ([`edc4a29effe7`](https://github.com/ggml-org/llama.cpp/commit/edc4a29effe716956fdfd2bc5b9cba2a6d8492f8), pamięć hybrydowa), razem 3403; 962 z nich subagenci oznaczyli jako wątpliwe. Z nowszych commitów kandydatami jest 45 (7 wątpliwych), łącznie 3448.
- 173 commity `sync : ggml` (zbiorcze przeniesienia zmian z repozytorium ggml) są wśród kandydatów, ale nie zostały przeczytane w całości; ich tytuły nie mówią, co przenoszą.
- Przeczytane w całości (diff, opis PR, w razie potrzeby kod w b12110 i HEAD): ok. 320 commitów w 8 grupach tematycznych przez subagentów i 4 nowsze przez autora raportu (#33541, #34030, #34038, #34106). Twierdzenia o b12110, od których zależą oceny dla unpolar, autor raportu sprawdził w kodzie b12110: wymuszony fused GDN, `min_batch` i `work_data` backendu BLAS, jednorazowa pula wątków, `n_outputs_max` w rezerwacji grafu, ścieżki Q8_0 w repack, KleidiAI i llamafile.
- Pozostali kandydaci są w tabeli niżej z techniką, do której subagenci (a dla nowszych commitów autor) przypisali ich po tytule, albo w zestawieniu per kategoria, bez opisu. Kod opisany w sekcjach jako „HEAD” czytano w `527b67126eda`; zmiany opisanych mechanizmów z nowszych commitów są dopisane do sekcji technik.
- Liczby pochodzą z commitów i opisów PR; żadnej nie powtórzono. Wiele pomiarów zrobili współtwórcy na własnym sprzęcie, a część PR-ów pokazuje wyniki tylko na obrazkach, których raport nie cytuje. Żaden commit nie porównuje Accelerate z kernelami CPU ggml na Apple.
- Nie sprawdzono, jaki domyślny procesor docelowy wybiera Apple clang dla `arm64-apple-ios` (na maszynie analizy nie ma clanga); wnioski o braku dotprod i i8mm w buildzie unpolar są oznaczone jako Interpretacja.
- Wymiary `qwen35` 0.8B (16 głów po 128 w warstwach GDN, 6144 kanały konwolucji) wyprowadzono z ledgera iOS (40,4 MB stanu rekurencyjnego dla 2 sekwencji zgadza się co do bajta). To Interpretacja, nie odczyt z GGUF.
- Profil unpolar (`references/unpolar.md`) pochodzi z 2026-12-06, czyli z dnia rozpoczęcia analizy; analiza skończyła się 2026-12-09.
- Kandydatów jest ponad 1500, więc tabela niżej wymienia tylko 360 commitów cytowanych w tabelach technik. 1201 dalszych commitów, które subagenci (a dla nowszych commitów autor) przypisali do technik po tytule, jest zliczonych per technika, a pozostałe 1889 per kategoria.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2023-03-13 | [`113a9e83ebc0`](https://github.com/ggml-org/llama.cpp/commit/113a9e83ebc0f788f861394437087bf3ca0e019b) | `kernels` | 10% performance boost on ARM | T14 |
| 2023-03-13 | [`84d9015c4a91`](https://github.com/ggml-org/llama.cpp/commit/84d9015c4a91ab586ba65d5bd31a8482baf46ba1) | `kernels` | Use vdotq_s32 to improve performance (#67) | T14 |
| 2023-03-13 | [`c80e2a8f2ade`](https://github.com/ggml-org/llama.cpp/commit/c80e2a8f2adeda202cbffe76ef800f134e51f03f) | `kernels` | Revert "10% performance boost on ARM" | T14 |
| 2023-03-19 | [`0b366e735729`](https://github.com/ggml-org/llama.cpp/commit/0b366e735729327476ec31da02de3c9c9771ddfb) | `kv-cache` | Command line switch to use F16 for memory_k and memory_v (refactor of #154) (#294) | T35 |
| 2023-03-30 | [`78ca9838ee36`](https://github.com/ggml-org/llama.cpp/commit/78ca9838ee36660a776e97e3391b6fb5dcaacf7f) | `loading-startup` | Make loading weights 10-100x faster | T5 |
| 2023-04-05 | [`986b6ce9f995`](https://github.com/ggml-org/llama.cpp/commit/986b6ce9f99503c51ec5afd8a10baa32359434c6) | `kv-cache` | ggml, llama : avoid heavy V transpose + improvements (#775) | T35 |
| 2023-04-15 | [`e95b6554b493`](https://github.com/ggml-org/llama.cpp/commit/e95b6554b493e71a0275764342e09bd5784a7026) | `quantization` | ggml : add Q8_0 quantization for intermediate results (#951) | T1 |
| 2023-04-19 | [`884e7d7a2bfd`](https://github.com/ggml-org/llama.cpp/commit/884e7d7a2bfd7325b107442d6758983f5886ed3d) | `quantization` | ggml : use 8-bit precision for Q4_1 intermediate results (#1047) | T1 |
| 2023-04-19 | [`8944a1329648`](https://github.com/ggml-org/llama.cpp/commit/8944a1329648c57bb7d66851170938230587a52c) | `hardware-backends` | Add NVIDIA cuBLAS support (#1044) | T23 |
| 2023-04-25 | [`7a32fcb3b29f`](https://github.com/ggml-org/llama.cpp/commit/7a32fcb3b29f4db8aed8a85dc58eb958fb118153) | `quantization` | ggml : add Q8_0 quantization format (rename the old one to Q8_1) (ARM NEON) (#1179) | T1 |
| 2023-04-28 | [`04aaae1d7948`](https://github.com/ggml-org/llama.cpp/commit/04aaae1d79482cad2564412f3b32e70298ac7789) | `kernels` | add avx2 for dot_q8_0_q8_0, 2x faster than scalar (#1211) | T1 |
| 2023-04-28 | [`1481a9cf25ea`](https://github.com/ggml-org/llama.cpp/commit/1481a9cf25ea2e4abef6b13a57660a35f3e66af1) | `kv-cache` | llama : add session file format and saved sessions in main (#1169) | T70 |
| 2023-05-03 | [`799fdc1b5d88`](https://github.com/ggml-org/llama.cpp/commit/799fdc1b5d888b8a8682baf112e1c2a2df0df1c4) | `kernels` | ggml : vectorize Q8_0 quantization | T1 |
| 2023-05-13 | [`905d87b70aa1`](https://github.com/ggml-org/llama.cpp/commit/905d87b70aa189623d500a28602d7a3a755a4769) | `hardware-backends` | ggml : GPU-accelerated token generation (#1412) | T23 |
| 2023-05-18 | [`5ea433927310`](https://github.com/ggml-org/llama.cpp/commit/5ea43392731040b454c293123839b90e159cbb99) | `kv-cache` | make kv_f16 the default for api users (#1517) | T35 |
| 2023-05-19 | [`2d5db4837105`](https://github.com/ggml-org/llama.cpp/commit/2d5db48371052087a83974abda3767d1aedec598) | `quantization` | ggml : use F16 instead of F32 in Q4_0, Q4_1, Q8_0 (#1508) | T1 |
| 2023-06-04 | [`ecb217db4fcf`](https://github.com/ggml-org/llama.cpp/commit/ecb217db4fcfa3880300ad08531a5fb6bb142d45) | `hardware-backends` | llama : Metal inference (#1642) | T50 |
| 2023-06-05 | [`99009e72f807`](https://github.com/ggml-org/llama.cpp/commit/99009e72f8072fa552eb02efee436be596c71cdd) | `quantization` | ggml : add SOTA 2,3,4,5,6 bit k-quantizations (#1684) | T2 |
| 2023-06-05 | [`9d0693bce380`](https://github.com/ggml-org/llama.cpp/commit/9d0693bce38013364b1042568d9083353bfff48f) | `memory` | metal : use shared buffers between CPU and GPU (#1696) | T50 |
| 2023-06-06 | [`17366df842e3`](https://github.com/ggml-org/llama.cpp/commit/17366df842e358768c0df7024484fffecfc7865b) | `parallelism` | Multi GPU support, CUDA refactor, CUDA scratch buffer (#1703) | T30 |
| 2023-06-13 | [`2347e45e7bdb`](https://github.com/ggml-org/llama.cpp/commit/2347e45e7bdb09c9a7d74b2c0bc86c2b65f0c343) | `loading-startup` | llama : do a warm-up eval at start for better timings (#1824) | T12 |
| 2023-06-14 | [`254a7a7a5ff4`](https://github.com/ggml-org/llama.cpp/commit/254a7a7a5ff4c874ff8488f1f5cbdd7e9c89d682) | `hardware-backends` | CUDA full GPU acceleration, KV cache in VRAM (#1827) | T23 |
| 2023-06-15 | [`4bfcc855abdb`](https://github.com/ggml-org/llama.cpp/commit/4bfcc855abdb2c9fcc3c5a84747974521909fa41) | `cpu-overhead` | metal : parallel command buffer encoding (#1860) | T52 |
| 2023-06-26 | [`6769e944c727`](https://github.com/ggml-org/llama.cpp/commit/6769e944c727c63612dcafbef52009d21ae00fff) | `quantization` | k-quants : support for super-block size of 64 (#2001) | T2 |
| 2023-06-26 | [`b853d456018b`](https://github.com/ggml-org/llama.cpp/commit/b853d456018b10820686362af41b2f2f75f1eec6) | `cpu-overhead` | ggml : add NUMA support (#1556) | T17 |
| 2023-07-05 | [`924dd22fd3ba`](https://github.com/ggml-org/llama.cpp/commit/924dd22fd3ba93e097f8d19ba5cda919ca2fe2fb) | `kernels` | Quantized dot products for CUDA mul mat vec (#2067) | T25 |
| 2023-07-25 | [`1aa18ef994a6`](https://github.com/ggml-org/llama.cpp/commit/1aa18ef994a6a2b531434eb13251ef48e56d345b) | `graphs-compilation` | metal : concurrently dispatch commands (#2358) | T52 |
| 2023-07-27 | [`1a941869cbef`](https://github.com/ggml-org/llama.cpp/commit/1a941869cbef8e9cc351a6c6987e4ae3b0f021f7) | `graphs-compilation` | metal : disable graph concurrency optimization due to bug (#2413) | T52 |
| 2023-07-29 | [`11f3ca06b8c6`](https://github.com/ggml-org/llama.cpp/commit/11f3ca06b8c66b0427aab0a472479da22553b472) | `kernels` | CUDA: Quantized matrix matrix multiplication (#2160) | T24 |
| 2023-07-30 | [`a11368957142`](https://github.com/ggml-org/llama.cpp/commit/a113689571420fb4d6540f1a324d12965781356a) | `memory` | ggml : add graph tensor allocator (#2411) | T6 |
| 2023-08-16 | [`bf83bff6742c`](https://github.com/ggml-org/llama.cpp/commit/bf83bff6742c0f1795b4c18695a13a34ac7adf62) | `kernels` | metal : matrix-matrix multiplication kernel (#2615) | T50, T51 |
| 2023-08-21 | [`6381d4e110bd`](https://github.com/ggml-org/llama.cpp/commit/6381d4e110bd0ec02843a60bbeb8b6fc37a9ace9) | `loading-startup` | gguf : new file format with flexible meta data (beta) (#2398) | T5 |
| 2023-08-24 | [`d67777c202c0`](https://github.com/ggml-org/llama.cpp/commit/d67777c202c03bcb74372690599ef3c03affb3ba) | `quantization` | metal : add Q8_0 support (#2763) | T51 |
| 2023-08-25 | [`6bbc598a6325`](https://github.com/ggml-org/llama.cpp/commit/6bbc598a632560cb45dd2c51ad403bda8723b629) | `hardware-backends` | ROCm Port (#1087) | T31 |
| 2023-08-29 | [`e37e69dcc3d5`](https://github.com/ggml-org/llama.cpp/commit/e37e69dcc3d52f21222a63cafed2a71b3f6b53c6) | `serving-io` | 10X faster BPE tokenizer (#2876) | T75 |
| 2023-09-03 | [`47068e517004`](https://github.com/ggml-org/llama.cpp/commit/47068e517004d90f13c16352bb3b4cafd53a00cd) | `speculative-decoding` | speculative : PoC for speeding-up inference via speculative sampling (#2926) | T71 |
| 2023-09-11 | [`f31b6f4e2d6d`](https://github.com/ggml-org/llama.cpp/commit/f31b6f4e2d6def3c0bd7c75f75c0c1e8698e0589) | `kernels` | metal : PP speedup (#3084) | T51 |
| 2023-09-28 | [`ec893798b7a2`](https://github.com/ggml-org/llama.cpp/commit/ec893798b7a2a803466cc8f063051499ec3d96f7) | `batching-scheduling` | llama : custom attention mask + parallel decoding + no context swaps (#3228) | T34, T39 |
| 2023-10-22 | [`438c2ca83045`](https://github.com/ggml-org/llama.cpp/commit/438c2ca83045a00ef244093d27e9ed41a8cb4ea9) | `batching-scheduling` | server : parallel decoding and multimodal (#3677) | T69 |
| 2023-11-02 | [`d6069051de71`](https://github.com/ggml-org/llama.cpp/commit/d6069051de7165a4e06662c89257f5d2905bb156) | `memory` | cuda : use CUDA memory pool with async memory allocation/deallocation when available (#3903) | T32 |
| 2023-11-05 | [`48ade94538fa`](https://github.com/ggml-org/llama.cpp/commit/48ade94538fa509465d71023e49d07aab0ec8cd5) | `memory` | cuda : revert CUDA pool stuff (#3944) | T32 |
| 2023-11-26 | [`922754a8d600`](https://github.com/ggml-org/llama.cpp/commit/922754a8d60080e956891f6cee1fb03aa48d57c6) | `speculative-decoding` | lookahead : add example for lookahead decoding (#4207) | T72 |
| 2023-11-28 | [`8406b0924bf3`](https://github.com/ggml-org/llama.cpp/commit/8406b0924bf323f37d536dee8b8165c1f3d9d11d) | `hardware-backends` | ggml : re-enable BLAS for CPU when src0 != F32 + remove redundant full offload checks in llama.cpp (#4240) | T16 |
| 2023-12-07 | [`bcc0eb4591be`](https://github.com/ggml-org/llama.cpp/commit/bcc0eb4591bec5ec02fad3f2bdcb1b265052ea56) | `kv-cache` | llama : per-layer KV cache + quantum K cache (#4309) | T35 |
| 2023-12-22 | [`7082d24cec35`](https://github.com/ggml-org/llama.cpp/commit/7082d24cec35e9ce9147535a2224dfc67ee0a78c) | `speculative-decoding` | lookup : add prompt lookup decoding example (#4484) | T72 |
| 2023-12-24 | [`5bf3953d7e98`](https://github.com/ggml-org/llama.cpp/commit/5bf3953d7e9831ea22b0bc017ce97409b801ccf1) | `memory` | cuda : improve cuda pool efficiency using virtual memory (#4606) | T32 |
| 2024-01-05 | [`c1d7cb28d3fe`](https://github.com/ggml-org/llama.cpp/commit/c1d7cb28d3fed97fbc95fc3c43f0c5e2113e546c) | `cpu-overhead` | ggml : do not sched_yield when calling BLAS (#4761) | T16 |
| 2024-01-08 | [`dd5ae06405c5`](https://github.com/ggml-org/llama.cpp/commit/dd5ae06405c5565b99889bdb3f168f4351252cfb) | `quantization` | SOTA 2-bit quants (#4773) | T3 |
| 2024-01-12 | [`326b418b59b6`](https://github.com/ggml-org/llama.cpp/commit/326b418b59b6d48d854c4461a2303e8ac0a311e6) | `quantization` | Importance Matrix calculation (#4861) | T3 |
| 2024-01-13 | [`c71d608ce7a1`](https://github.com/ggml-org/llama.cpp/commit/c71d608ce7a1584bf5072f197919dd24f3a6163f) | `kernels` | ggml: cache sin/cos for RoPE (#4908) | T21 |
| 2024-01-14 | [`147b17ac94a2`](https://github.com/ggml-org/llama.cpp/commit/147b17ac94a24d524e367cda26a9ff6245689f34) | `quantization` | 2-bit quantizations (#4897) | T3 |
| 2024-01-14 | [`467a882fd2e5`](https://github.com/ggml-org/llama.cpp/commit/467a882fd2e5b6172897b49aa45aa29bd3f27685) | `quantization` | Add ability to use importance matrix for all k-quants (#4930) | T3 |
| 2024-01-22 | [`66d575c45c5a`](https://github.com/ggml-org/llama.cpp/commit/66d575c45c5a370d668f9c3283cdf348e2329fa2) | `quantization` | llama : add Q3_K_XS (#5060) | T2 |
| 2024-01-22 | [`780e24a22eb5`](https://github.com/ggml-org/llama.cpp/commit/780e24a22eb595b705cbe8284771e9ceff1c4dd2) | `cpu-overhead` | ggml : parallelize FP32 conversion when using BLAS (#5045) | T16 |
| 2024-01-26 | [`1182cf4d4f6e`](https://github.com/ggml-org/llama.cpp/commit/1182cf4d4f6ee383b92695c2e3fe438086dcdba7) | `sampling-output` | Another bucket sort (#5109) | T74 |
| 2024-01-28 | [`0f648573dde6`](https://github.com/ggml-org/llama.cpp/commit/0f648573dde61c510560f68244f70ece7e60d8c1) | `hardware-backends` | ggml : add unified SYCL backend for Intel GPUs (#2690) | T61 |
| 2024-01-28 | [`2307523d322a`](https://github.com/ggml-org/llama.cpp/commit/2307523d322af762ae06648b29ec5a9eb1c73032) | `hardware-backends` | ggml : add Vulkan backend (#2059) | T59 |
| 2024-02-11 | [`a07d0fee1f05`](https://github.com/ggml-org/llama.cpp/commit/a07d0fee1f05c5c1dc49948ae1a3293db017275f) | `kernels` | ggml : add mmla kernels for quantized GEMM (#4966) | T14 |
| 2024-02-21 | [`a14679cc30c7`](https://github.com/ggml-org/llama.cpp/commit/a14679cc30c785e75d38028bae6ec39c6209ddef) | `quantization` | IQ4_NL: 4-bit non-linear quants with blocks of 32 (#5590) | T3 |
| 2024-02-25 | [`bf08e00643fd`](https://github.com/ggml-org/llama.cpp/commit/bf08e00643fd529f748f0a858fd79f3061e3fa18) | `kv-cache` | llama : refactor k-shift implementation + KV defragmentation (#5691) | T39 |
| 2024-03-04 | [`6d341ab6c53c`](https://github.com/ggml-org/llama.cpp/commit/6d341ab6c53cd51f2921d986d0090cc8b049b39a) | `speculative-decoding` | speculative : implement stochastic speculative sampling (#5625) | T71 |
| 2024-03-08 | [`c2101a2e909a`](https://github.com/ggml-org/llama.cpp/commit/c2101a2e909ac7c08976d414e64e96c90ee5fa9e) | `attention` | llama : support Mamba Selective State Space Models (#5328) | T44, T45 |
| 2024-03-13 | [`f30ea47a87ed`](https://github.com/ggml-org/llama.cpp/commit/f30ea47a87ed4446ad55adb265755dc9102956a2) | `parallelism` | llama : add pipeline parallelism support (#6017) | T30 |
| 2024-03-14 | [`2c4fb6924683`](https://github.com/ggml-org/llama.cpp/commit/2c4fb69246834503db7b78bcbedcef506bbc60c4) | `kv-cache` | llama : optimize defrag moves + fix fragmentation calculation (#6037) | T39 |
| 2024-03-14 | [`381da2d9f094`](https://github.com/ggml-org/llama.cpp/commit/381da2d9f0940d7009e3e918bed36338c8ff2fbb) | `loading-startup` | metal : build metallib + fix embed path (#6015) | T56 |
| 2024-03-21 | [`76aa30a26353`](https://github.com/ggml-org/llama.cpp/commit/76aa30a26353f597e4fbe3cf776772ae812af89a) | `kv-cache` | Add ability to use Q5_0, Q5_1, and IQ4_NL for quantized K cache (#6183) | T35 |
| 2024-03-22 | [`68e210b3543e`](https://github.com/ggml-org/llama.cpp/commit/68e210b3543e0cc71268bee0920441747679ee13) | `batching-scheduling` | server : enable continuous batching by default (#6231) | T69 |
| 2024-03-23 | [`50ccaf5eacb5`](https://github.com/ggml-org/llama.cpp/commit/50ccaf5eacb50a2ca378a4ef0dc7aeb45fead652) | `speculative-decoding` | lookup: complement data from context with general text statistics (#5479) | T72 |
| 2024-03-26 | [`557410b8f063`](https://github.com/ggml-org/llama.cpp/commit/557410b8f06380560155ac7fcb8316d71ddc9837) | `memory` | llama : greatly reduce output buffer memory usage (#6122) | T8 |
| 2024-04-08 | [`beea6e1b16e7`](https://github.com/ggml-org/llama.cpp/commit/beea6e1b16e783a0886e78dec01002a8c00db24d) | `kv-cache` | llama : save and restore kv cache for single seq id (#6341) | T70 |
| 2024-04-16 | [`8cc91dc63c0d`](https://github.com/ggml-org/llama.cpp/commit/8cc91dc63c0df397d644a581b2cbeea74eb51ae0) | `kernels` | ggml : add llamafile sgemm (#6414) | T13 |
| 2024-04-17 | [`3b8f1ec4b187`](https://github.com/ggml-org/llama.cpp/commit/3b8f1ec4b18770531d0b1d792f3edf08254e4f0c) | `kernels` | llamafile : tmp disable + build sgemm.o when needed (#6716) | T13 |
| 2024-04-22 | [`192090bae479`](https://github.com/ggml-org/llama.cpp/commit/192090bae47960f0d38d4967abe398a5d190057e) | `kernels` | llamafile : improve sgemm.cpp (#6796) | T13 |
| 2024-04-30 | [`9c67c2773d4b`](https://github.com/ggml-org/llama.cpp/commit/9c67c2773d4b706cf71d70ecf4aa180b62501960) | `attention` | ggml : add Flash Attention (#5021) | T33 |
| 2024-05-08 | [`bc4bba364fb9`](https://github.com/ggml-org/llama.cpp/commit/bc4bba364fb96d908f2698e908648df5e6f55e02) | `graphs-compilation` | Introduction of CUDA Graphs to LLama.cpp (#6766) | T27 |
| 2024-05-13 | [`614d3b914e1c`](https://github.com/ggml-org/llama.cpp/commit/614d3b914e1c3e02596f869649eb4f1d3b68614d) | `kv-cache` | llama : less KV padding when FA is off (#7257) | T36 |
| 2024-05-14 | [`5e31828d3e35`](https://github.com/ggml-org/llama.cpp/commit/5e31828d3e35c76ecfee665bc23771a4bec1d130) | `parallelism` | ggml : add RPC backend (#6829) | T66 |
| 2024-05-15 | [`e1b40ac3b948`](https://github.com/ggml-org/llama.cpp/commit/e1b40ac3b94824d761b5e26ea1bc5692706029d9) | `kernels` | ggml : use dynamic thread scheduling for matrix multiplication (#6915) | T20 |
| 2024-05-17 | [`934266c0e0b2`](https://github.com/ggml-org/llama.cpp/commit/934266c0e0b2aa9781fdba2deb112c161ff038a9) | `kernels` | ggml : rewrite silu and softmax for cpu (#7154) | T21 |
| 2024-05-25 | [`faa0e6979a11`](https://github.com/ggml-org/llama.cpp/commit/faa0e6979a11dcb731e9d778ad42ceaa0302015e) | `kernels` | ggml: aarch64: SVE kernels for q8_0_q8_0, q4_0_q8_0 vector dot (#7433) | T14 |
| 2024-06-01 | [`9b596417af11`](https://github.com/ggml-org/llama.cpp/commit/9b596417af11c9ac44fcae0fcfbc6f3665089083) | `kv-cache` | CUDA: quantized KV support for FA vec (#7527) | T26 |
| 2024-06-03 | [`a5735e4426b1`](https://github.com/ggml-org/llama.cpp/commit/a5735e4426b19a3ebd0c653ad8ac01420458ee95) | `cpu-overhead` | ggml : use OpenMP as a thread pool (#7606) | T17 |
| 2024-06-08 | [`7a16ce7db2a7`](https://github.com/ggml-org/llama.cpp/commit/7a16ce7db2a74a223f0f3b9cee66d4539c5bce8f) | `kv-cache` | server : smart slot selection using Longest Common Prefix (#7728) | T69 |
| 2024-06-10 | [`1f0dabda8d5c`](https://github.com/ggml-org/llama.cpp/commit/1f0dabda8d5c131f9d4632aa41de74317cdd61fb) | `kernels` | CUDA: use tensor cores for MMQ (#7676) | T24 |
| 2024-06-13 | [`f578b86b2123`](https://github.com/ggml-org/llama.cpp/commit/f578b86b2123d0f92afbaa98a031df4d4464e582) | `hardware-backends` | move BLAS to a separate backend (#6210) | T7, T16 |
| 2024-06-20 | [`d50f8897a797`](https://github.com/ggml-org/llama.cpp/commit/d50f8897a797a5a03f31228d1b5a7b8130ee1bc2) | `kernels` | CUDA: stream-k decomposition for MMQ (#8018) | T24 |
| 2024-06-24 | [`9a590c82262d`](https://github.com/ggml-org/llama.cpp/commit/9a590c82262dd518137f85406e65e452fdf2aca3) | `kernels` | CUDA: optimize MMQ int8 tensor core performance (#8062) | T24 |
| 2024-06-24 | [`a818f3028d14`](https://github.com/ggml-org/llama.cpp/commit/a818f3028d1497a51cb2b8eb7d993ad58784940e) | `kernels` | CUDA: use MMQ instead of cuBLAS by default (#8075) | T24 |
| 2024-07-10 | [`0f1a39f34398`](https://github.com/ggml-org/llama.cpp/commit/0f1a39f3439825acf7e3a1663566d410be152170) | `kernels` | ggml : add AArch64 optimized GEMV and GEMM Q4 kernels (#5780) | T15 |
| 2024-07-17 | [`1bdd8ae19f50`](https://github.com/ggml-org/llama.cpp/commit/1bdd8ae19f50bc6f108fa247e90688e5c60559fc) | `hardware-backends` | [CANN] Add Ascend NPU backend (#6035) | T64 |
| 2024-07-28 | [`e54c35e4fb57`](https://github.com/ggml-org/llama.cpp/commit/e54c35e4fb5777c76316a50671640e6e144c9538) | `hardware-backends` | feat: Support Moore Threads GPU  (#8383) | T31 |
| 2024-08-11 | [`7c5bfd57f83f`](https://github.com/ggml-org/llama.cpp/commit/7c5bfd57f83fd3630934cfa70892aa4022d3faf7) | `cpu-overhead` | Optimize Vulkan backend for better CPU performance and less GPU synchronization overhead. (#8943) | T59 |
| 2024-08-21 | [`a1631e53f676`](https://github.com/ggml-org/llama.cpp/commit/a1631e53f6763e17da522ba219b030d8932900bd) | `kv-cache` | llama : simplify Mamba with advanced batch splits (#8526) | T45 |
| 2024-08-26 | [`fc18425b6a8a`](https://github.com/ggml-org/llama.cpp/commit/fc18425b6a8ad03847383ce2b69d52edfd49b0ff) | `attention` | ggml : add SSM Metal kernels (#8546) | T58 |
| 2024-08-30 | [`42c76d135802`](https://github.com/ggml-org/llama.cpp/commit/42c76d1358021ccdbe8ba89109c143dd7ae166df) | `cpu-overhead` | Threadpool: take 2 (#8672) | T17 |
| 2024-08-31 | [`ea5d7478b1ed`](https://github.com/ggml-org/llama.cpp/commit/ea5d7478b1edcfc83f8ea8f9f0934585cc0b92e3) | `kernels` | sgemm : improved Q4_0 and Q8_0 performance via 4xN and Mx4 gemm (#8908) | T13 |
| 2024-09-05 | [`9bc6db28d011`](https://github.com/ggml-org/llama.cpp/commit/9bc6db28d011d47a5f318dc4aebbe7927fac4629) | `quantization` | ggml-quants : ternary packing for TriLMs and BitNet b1.58 (#8151) | T4 |
| 2024-09-07 | [`e536426ded3f`](https://github.com/ggml-org/llama.cpp/commit/e536426ded3fb4a8cd13626e53508cd92928d6c2) | `kernels` | llamafile : disable sgemm for batch-size 1 (#9330) | T13 |
| 2024-09-09 | [`5fac4d57643b`](https://github.com/ggml-org/llama.cpp/commit/5fac4d57643b1de8e9ab746f14d2fc4e319ae0c2) | `kernels` | ggml : vector length agnostic SVE support (#9290) | T14 |
| 2024-09-23 | [`f0c7b5edf82a`](https://github.com/ggml-org/llama.cpp/commit/f0c7b5edf82aa200656fd88c11ae3a805d7130bf) | `cpu-overhead` | threads: improve ggml_barrier scaling with large number of threads (#9598) | T17 |
| 2024-09-24 | [`b0f27361f353`](https://github.com/ggml-org/llama.cpp/commit/b0f27361f3539a81d983a8b045f3c61e682d9fc0) | `sampling-output` | sampling : avoid expensive softmax during greedy sampling (#9605) | T74 |
| 2024-09-28 | [`6a0f77948472`](https://github.com/ggml-org/llama.cpp/commit/6a0f7794847244fb3b99a983e03137d7e832b585) | `build` | ggml : add run-time detection of neon, i8mm and sve (#9331) | T19 |
| 2024-10-13 | [`c7181bd29475`](https://github.com/ggml-org/llama.cpp/commit/c7181bd294757dd80a7904e3dd0fea2d0be914e7) | `kv-cache` | server : reuse cached context chunks (#9866) | T69 |
| 2024-10-18 | [`60ce97c9d809`](https://github.com/ggml-org/llama.cpp/commit/60ce97c9d809f4b040e90b597468b839df5728d0) | `kernels` | add amx kernel for gemm (#8998) | T22 |
| 2024-11-15 | [`1607a5e5b08f`](https://github.com/ggml-org/llama.cpp/commit/1607a5e5b08f4e55f118af3d7de325949d8f1835) | `kernels` | backend cpu: add online flow for aarch64 Q4_0 GEMV/GEMM kernels (#9921) | T15 |
| 2024-11-25 | [`47f931c8f9a2`](https://github.com/ggml-org/llama.cpp/commit/47f931c8f9a26c072d71224bc8013cc66ea9e445) | `kv-cache` | server : enable cache_prompt by default (#10501) | T69 |
| 2024-11-25 | [`5931c1f233c6`](https://github.com/ggml-org/llama.cpp/commit/5931c1f233c616083d64e41a228249d58e039aa5) | `build` | ggml : add support for dynamic loading of backends (#10469) | T19 |
| 2024-11-25 | [`9ca2e677626f`](https://github.com/ggml-org/llama.cpp/commit/9ca2e677626fce759d5d95c407c03677b9c87a26) | `speculative-decoding` | server : add speculative decoding support (#10455) | T71 |
| 2024-11-25 | [`d9d54e498d38`](https://github.com/ggml-org/llama.cpp/commit/d9d54e498d38ec99bbc0031022f9c92711e97bbc) | `speculative-decoding` | speculative : refactor and add a simpler example (#10362) | T71 |
| 2024-11-29 | [`7cc2d2c88908`](https://github.com/ggml-org/llama.cpp/commit/7cc2d2c88908fc92b97b28acafb82f7d6e425b85) | `kernels` | ggml : move AMX to the CPU backend (#10570) | T22 |
| 2024-12-01 | [`3420909dffa5`](https://github.com/ggml-org/llama.cpp/commit/3420909dffa50e70660524797a1e715a717684d2) | `build` | ggml : automatic selection of best CPU backend (#10606) | T19 |
| 2024-12-05 | [`c9c6e01daeda`](https://github.com/ggml-org/llama.cpp/commit/c9c6e01daedac542b174c235872569fce5385982) | `kernels` | vulkan: Add VK_NV_cooperative_matrix2 support for mul_mat and flash attention (#10206) | T60 |
| 2024-12-07 | [`19d8762ab61d`](https://github.com/ggml-org/llama.cpp/commit/19d8762ab61df8286367588a80b9c7db4cb568db) | `kernels` | ggml : refactor online repacking (#10446) | T15 |
| 2024-12-07 | [`3df784b3050f`](https://github.com/ggml-org/llama.cpp/commit/3df784b3050f657ea681f804187ce5bddb433e88) | `kernels` | Vulkan: VK_KHR_cooperative_matrix support to speed up prompt processing (#10597) | T60 |
| 2024-12-13 | [`a76c56fa1a3d`](https://github.com/ggml-org/llama.cpp/commit/a76c56fa1a3d27467eb97468d8c3b2fe1243b61a) | `hardware-backends` | Introducing experimental OpenCL backend with support for Qualcomm Adreno GPUs (#10693) | T63 |
| 2025-01-26 | [`178a7eb952d2`](https://github.com/ggml-org/llama.cpp/commit/178a7eb952d211b8d4232d5e50ae1b64519172a9) | `memory` | metal : use residency sets (#11427) | T55 |
| 2025-02-02 | [`864a0b67a6c8`](https://github.com/ggml-org/llama.cpp/commit/864a0b67a6c8f648c43ce8271f9cb2e12dd5df6e) | `attention` | CUDA: use mma PTX instructions for FlashAttention (#11583) | T26 |
| 2025-02-04 | [`534c46b53c23`](https://github.com/ggml-org/llama.cpp/commit/534c46b53c23613628d72e93c63ea01ea4d1e2ac) | `memory` | metal : use residency set for other platforms (#11648) | T55 |
| 2025-02-20 | [`c5d91a74006c`](https://github.com/ggml-org/llama.cpp/commit/c5d91a74006c49376590ef2b67420bc7ce206397) | `kernels` | ggml-cpu: Add CPU backend support for KleidiAI library (#11390) | T18 |
| 2025-02-22 | [`5fa07c2f93c7`](https://github.com/ggml-org/llama.cpp/commit/5fa07c2f93c73161bf09ef0b23b5d2686f9a073e) | `attention` | CUDA: optimize FA for GQA + large batches (#12014) | T26 |
| 2025-02-24 | [`08d5986290cc`](https://github.com/ggml-org/llama.cpp/commit/08d5986290cc42d2c52739e046642b8252f97e4b) | `kernels` | [SYCL] Optimize mul_mat for Q4_0 on Intel GPU (#12035) | T61 |
| 2025-03-03 | [`becade5de776`](https://github.com/ggml-org/llama.cpp/commit/becade5de77674696539163dfbaf5c041a1a8e97) | `attention` | HIP: implement FlashAttention via rocWMMA for CDNA and RDNA3+ (#12032) | T31 |
| 2025-03-18 | [`35cae5ba05a5`](https://github.com/ggml-org/llama.cpp/commit/35cae5ba05a5292dc3108636a71ec59fa2f80ab7) | `graphs-compilation` | SYCL: using graphs is configurable by environment variable and compile option (#12371) | T61 |
| 2025-03-21 | [`af04481e6b3b`](https://github.com/ggml-org/llama.cpp/commit/af04481e6b3b8dcdf5c1cc7d84bc7ece5658e9ab) | `kernels` | model : do not repack if a GPU device is present (#12498) | T15 |
| 2025-03-25 | [`e2f560175a19`](https://github.com/ggml-org/llama.cpp/commit/e2f560175a195f63c3276972a3d1caec0bd13e05) | `kernels` | SYCL: disable Q4_0 reorder optimization (#12560) | T61 |
| 2025-03-28 | [`ab6ab8f809bd`](https://github.com/ggml-org/llama.cpp/commit/ab6ab8f809bd514d88e02a63869b4d619f13fa86) | `loading-startup` | rpc : send hash when tensor data is above some fixed threshold (#12496) | T66 |
| 2025-04-02 | [`e0e912f49b31`](https://github.com/ggml-org/llama.cpp/commit/e0e912f49b3195ef9d0c51378629ba03c9b972da) | `memory` | llama : add option to override model tensor buffers (#11397) | T10 |
| 2025-04-15 | [`daa422881a0e`](https://github.com/ggml-org/llama.cpp/commit/daa422881a0ec7944771bcc8ff8de34d11f5bd3b) | `attention` | llama : DeepSeek V2/V3 MLA implementation (#12801) | T42 |
| 2025-05-06 | [`1e333d5bba18`](https://github.com/ggml-org/llama.cpp/commit/1e333d5bba18e99bc328bb87ac1ee6a4e6260e0e) | `kernels` | SYCL: Disable reorder optimize by default and stop setting tensor extras when optimize is disabled (#13254) | T61 |
| 2025-05-10 | [`dc1d2adfc0f4`](https://github.com/ggml-org/llama.cpp/commit/dc1d2adfc0f4de84da7923866d00781ec5c4e666) | `attention` | vulkan: scalar flash attention implementation (#13324) | T60 |
| 2025-05-14 | [`24e86cae7219`](https://github.com/ggml-org/llama.cpp/commit/24e86cae7219b0f3ede1d5abdf5bf3ad515cccb8) | `attention` | vulkan: KHR_coopmat flash attention (#13506) | T60 |
| 2025-05-14 | [`5ab5d5fb256a`](https://github.com/ggml-org/llama.cpp/commit/5ab5d5fb256aa23f8ab4de8463515ea627f43006) | `kernels` | arm64: optimize q6_k_q8_k kernel with i8mm (#13519) | T14 |
| 2025-05-17 | [`4f41ee11d6a4`](https://github.com/ggml-org/llama.cpp/commit/4f41ee11d6a4ddb02e4644922bf0b56880ee6f55) | `attention` | vulkan: use scalar FA rather than coopmat2 when N==1 (#13554) | T60 |
| 2025-05-20 | [`e298d2fbd082`](https://github.com/ggml-org/llama.cpp/commit/e298d2fbd082a52c0f6ed02729f94e9bf630cf17) | `kv-cache` | kv-cache : add SWA support (#13194) | T38 |
| 2025-05-27 | [`81713121ee56`](https://github.com/ggml-org/llama.cpp/commit/81713121ee56755ba4a147d1a1e3fa248ec31a66) | `kv-cache` | kv-cells : track min/max used cells and per-sequence positions (#13808) | T34 |
| 2025-05-31 | [`3600cc288695`](https://github.com/ggml-org/llama.cpp/commit/3600cc2886956fc0a07ef6ad2f4128ccfdbc8c6f) | `kv-cache` | llama : use n_swa + n_ubatch cells for SWA cache (#13833) | T38 |
| 2025-06-18 | [`ef035803eb9d`](https://github.com/ggml-org/llama.cpp/commit/ef035803eb9dbc306ea9a8ff82e30af12b567cf7) | `build` | ggml: Add Apple support for GGML_CPU_ALL_VARIANTS (#14258) | T19 |
| 2025-06-19 | [`edc4a29effe7`](https://github.com/ggml-org/llama.cpp/commit/edc4a29effe716956fdfd2bc5b9cba2a6d8492f8) | `kv-cache` | memory : Hybrid recurrent cache (#13979) | T44 |
| 2025-06-20 | [`4c9fdfbe1580`](https://github.com/ggml-org/llama.cpp/commit/4c9fdfbe1580a66fd7d77c77418ce2c606a29fdd) | `batching-scheduling` | ubatch : new splitting logic (#14217) | T34 |
| 2025-06-27 | [`8d94219a4a7f`](https://github.com/ggml-org/llama.cpp/commit/8d94219a4a7f2da72ee542019ca01f36af93d1d6) | `kv-cache` | ggml : add ggml_set_rows (#14274) | T36 |
| 2025-07-02 | [`ec68e84c3232`](https://github.com/ggml-org/llama.cpp/commit/ec68e84c32325a3417fbcd2e60d4bda6adb4e4bc) | `attention` | ggml : support bcast ggml_soft_max_ext, ggml_flash_attn_ext (#14435) | T33 |
| 2025-07-03 | [`a70c8a0c4b4c`](https://github.com/ggml-org/llama.cpp/commit/a70c8a0c4b4c1606cd9a0ba889ce61aa88610095) | `kv-cache` | kv-cache : use ggml_set_rows (#14285) | T36 |
| 2025-07-16 | [`21c021745d78`](https://github.com/ggml-org/llama.cpp/commit/21c021745d781edf9c44b4972ef6cbbf53b0ecff) | `hardware-backends` | ggml: Add initial WebGPU backend (#14521) | T65 |
| 2025-07-16 | [`225e7a1438f4`](https://github.com/ggml-org/llama.cpp/commit/225e7a1438f4ea85eaa7b5ef3ab3b266ee4d9c06) | `kv-cache` | llama : add high-throughput mode (#14363) | T37 |
| 2025-07-17 | [`01612b74090d`](https://github.com/ggml-org/llama.cpp/commit/01612b74090df592663cfa01f661c9628f403b59) | `graphs-compilation` | llama : reuse compute graphs (#14482) | T9 |
| 2025-07-18 | [`bf9087f59aab`](https://github.com/ggml-org/llama.cpp/commit/bf9087f59aab940cf312b85a67067ce33d9e365a) | `kernels` | metal : fuse add, mul + add tests (#14596) | T53 |
| 2025-07-23 | [`14c28dfc50a2`](https://github.com/ggml-org/llama.cpp/commit/14c28dfc50a2e3915e697122cd3c5343224009be) | `kernels` | CANN: weight format to NZ for Ascend310P3 (#14407) | T64 |
| 2025-07-23 | [`8c988fa41db4`](https://github.com/ggml-org/llama.cpp/commit/8c988fa41db4d9dbc05abfd666c04def1259c645) | `kernels` | CUDA: add fused rms norm (#14800) | T28 |
| 2025-07-27 | [`66906cd82a4a`](https://github.com/ggml-org/llama.cpp/commit/66906cd82a4a1fd10151707cee3f66cb61fc4055) | `kernels` | HIP: Enable Matrix cores for MMQ Kernels, Enable stream-K for CDNA 3 (#14624) | T31 |
| 2025-07-31 | [`66625a59a54d`](https://github.com/ggml-org/llama.cpp/commit/66625a59a54d0a7504eda4c4e83abfcd83ba1cf8) | `graphs-compilation` | graph : reduce splits for recurrent and hybrid models (#14825) | T47 |
| 2025-08-02 | [`a4569c41fd22`](https://github.com/ggml-org/llama.cpp/commit/a4569c41fd2253c89ef52fc2378687bdbf42f61a) | `kv-cache` | llama : enable LLAMA_SET_ROWS=1 by default (#14959) | T36 |
| 2025-08-03 | [`11a3811164ef`](https://github.com/ggml-org/llama.cpp/commit/11a3811164ef2d75393c6b0a632f4c608e3e3dd2) | `kv-cache` | memory : handle kv_unified for hybrid models (#15050) | T37 |
| 2025-08-05 | [`fd1234cb4689`](https://github.com/ggml-org/llama.cpp/commit/fd1234cb468935ea087d6929b2487926c3afff4b) | `quantization` | llama : add gpt-oss (#15091) | T4 |
| 2025-08-06 | [`224145325214`](https://github.com/ggml-org/llama.cpp/commit/2241453252147bb7362a286977ee9f9a92130062) | `graphs-compilation` | CANN: add support for ACL Graph (#15065) | T64 |
| 2025-08-14 | [`d32e03f4495d`](https://github.com/ggml-org/llama.cpp/commit/d32e03f4495d3efa1c5126f53b449f1d429c5664) | `kv-cache` | server : add SWA checkpoints (#15293) | T70 |
| 2025-08-22 | [`9ebebef62fd0`](https://github.com/ggml-org/llama.cpp/commit/9ebebef62fd0adf8685874f154e227ea87b7c6f4) | `kv-cache` | llama : remove KV cache defragmentation logic (#15473) | T39 |
| 2025-08-27 | [`1bded5a3b337`](https://github.com/ggml-org/llama.cpp/commit/1bded5a3b3376b2aa3ba2f11ade5910c550f354b) | `kv-cache` | kv-cache : better estimate of n_kv for multi-sequence batches (#15610) | T37 |
| 2025-08-30 | [`e81b8e4b7f5a`](https://github.com/ggml-org/llama.cpp/commit/e81b8e4b7f5ab870836fad26d154a7507b341b36) | `attention` | llama: use FA + max. GPU layers by default (#15434) | T33 |
| 2025-08-31 | [`e92d53b29e39`](https://github.com/ggml-org/llama.cpp/commit/e92d53b29e393fc4c0f9f1f7c3fe651be8d36faa) | `sampling-output` | sampling : optimize samplers by reusing bucket sort (#15665) | T74 |
| 2025-09-01 | [`02c181351741`](https://github.com/ggml-org/llama.cpp/commit/02c1813517412f3e00aa6ca7c0273fea64edb492) | `kernels` | Vulkan: Add Integer Dot Product mul_mat_vec shader for legacy quants (#14903) | T59 |
| 2025-09-09 | [`e68aa10d8f3d`](https://github.com/ggml-org/llama.cpp/commit/e68aa10d8f3d26fdad5b912540362d79de5460e3) | `graphs-compilation` | vulkan: sort graph to allow more parallel execution (#15850) | T59 |
| 2025-09-10 | [`0f0a3c285113`](https://github.com/ggml-org/llama.cpp/commit/0f0a3c2851134d49955f3c85afbb0b1bb47c3e07) | `cpu-overhead` | metal : make the backend async (#15906) | T50, T52 |
| 2025-09-10 | [`28b5f190ef1d`](https://github.com/ggml-org/llama.cpp/commit/28b5f190ef1dbea5edf82dbc8b4407b721fadd13) | `graphs-compilation` | CANN: implement LRU cache for ACL graphs (#15814) | T64 |
| 2025-09-11 | [`24a6734daf69`](https://github.com/ggml-org/llama.cpp/commit/24a6734daf6932ff29ba8c1ff0245c51d76f783e) | `build` | ggml-cpu : add check for ARM MATMUL_INT8/i8mm support (#15922) | T19 |
| 2025-09-11 | [`c0389dba43d5`](https://github.com/ggml-org/llama.cpp/commit/c0389dba43d50695f9d3f57dd1f1a14cbefc100c) | `graphs-compilation` | CANN: Disable acl_graph for prefill stage (#15933) | T64 |
| 2025-09-13 | [`f161463a54d9`](https://github.com/ggml-org/llama.cpp/commit/f161463a54d9f93d41246286aa4a9569a91d804d) | `graphs-compilation` | metal : allow ops to run concurrently (#15929) | T52 |
| 2025-09-14 | [`9dcd200d57bc`](https://github.com/ggml-org/llama.cpp/commit/9dcd200d57bc6f05a59a6a8df361d5d183af4124) | `memory` | metal : remove memory pools (#15966) | T50 |
| 2025-09-25 | [`077c94d0caf8`](https://github.com/ggml-org/llama.cpp/commit/077c94d0caf87fbd3cf3288dbb5c0fd9670294cf) | `kernels` | CUDA: add a fused top-K MoE kernel (#16130) | T28 |
| 2025-09-25 | [`dfcd53f7ecb9`](https://github.com/ggml-org/llama.cpp/commit/dfcd53f7ecb9bb897a9d752d09c59d10be47237a) | `kernels` | metal : fuse NORM + MUL + ADD, support non-multiples of 4 (#16220) | T53 |
| 2025-10-03 | [`f6dcda390004`](https://github.com/ggml-org/llama.cpp/commit/f6dcda390004b627ef30af378d0c01ad2519289e) | `kv-cache` | server : context checkpointing for hybrid and recurrent models (#16382) | T70 |
| 2025-10-07 | [`0123ff38f53d`](https://github.com/ggml-org/llama.cpp/commit/0123ff38f53d34752f29239a29d0e40a6dc4110f) | `batching-scheduling` | memory : use sequential equal splits for recurrent modules (#16442) | T45 |
| 2025-10-08 | [`b2c08c9ec4cd`](https://github.com/ggml-org/llama.cpp/commit/b2c08c9ec4cd59ed88c1ebdd94f109af5ccc978e) | `attention` | metal : mark FA blocks (#16372) | T54 |
| 2025-10-09 | [`d00cbea63c67`](https://github.com/ggml-org/llama.cpp/commit/d00cbea63c671cd85a57adaa50abf60b3b87d86f) | `kv-cache` | server : host-memory prompt caching (#16391) | T69 |
| 2025-10-22 | [`63d2fc46e17a`](https://github.com/ggml-org/llama.cpp/commit/63d2fc46e17a06be5b4b5823a5ada088317f1f0a) | `hardware-backends` | Add experimental ggml-hexagon backend for the Hexagon NPU (#16547) | T62 |
| 2025-10-26 | [`3470a5c891dc`](https://github.com/ggml-org/llama.cpp/commit/3470a5c891dcc94363e492a3760af92b6b07241c) | `memory` | ggml-alloc : make gallocr prefer chunks that allow memory reuse (#16788) | T6 |
| 2025-10-26 | [`f77c13b91f4d`](https://github.com/ggml-org/llama.cpp/commit/f77c13b91f4d25754b6a0b857f98a6bc922a0aa7) | `kernels` | CUDA: General GEMV fusion (#16715) | T28 |
| 2025-10-28 | [`85a7d8677bf2`](https://github.com/ggml-org/llama.cpp/commit/85a7d8677bf2200981e52f744a21d5267964ffcf) | `kv-cache` | memory : remove KV cache size padding (#16812) | T36 |
| 2025-10-29 | [`3eb2be1ca5f3`](https://github.com/ggml-org/llama.cpp/commit/3eb2be1ca5f37480aeb16102970d9e65f43347fe) | `cpu-overhead` | Hexagon Op queue & dispatch optimizations (#16820) | T62 |
| 2025-10-30 | [`dcca0d3ab840`](https://github.com/ggml-org/llama.cpp/commit/dcca0d3ab840ebe9b2ccd4719033d408eeb758d7) | `attention` | cpu: introduce chunking for flash attention (#16829) | T33 |
| 2025-10-31 | [`4146d6a1a622`](https://github.com/ggml-org/llama.cpp/commit/4146d6a1a6228711a487a1e3e9ddd120f8d027d7) | `kernels` | CUDA: add expert reduce kernel (#16857) | T28 |
| 2025-11-02 | [`cd5e3b57541e`](https://github.com/ggml-org/llama.cpp/commit/cd5e3b57541ecc52421130742f4d89acbcf77cd4) | `kv-cache` | server : support unified cache across slots (#16736) | T37 |
| 2025-11-06 | [`5b180c3d60f3`](https://github.com/ggml-org/llama.cpp/commit/5b180c3d60f3df61cd9955bc5c69e64537958f92) | `hardware-backends` | metal : initial Metal4 tensor API support (#16634) | T57 |
| 2025-11-07 | [`16bcc1259d31`](https://github.com/ggml-org/llama.cpp/commit/16bcc1259d311d0fd37fe00fefcc7900324d38cb) | `kv-cache` | kv-cache : pad the cache size to 256 for performance (#17046) | T36 |
| 2025-11-07 | [`647b960bd801`](https://github.com/ggml-org/llama.cpp/commit/647b960bd8017ee882d6633bc2e43e2ae82ee85c) | `kernels` | ggml webgpu: faster matrix multiplication/matrix-vector multiplication (#17031) | T65 |
| 2025-11-07 | [`7c23f3f0d4b9`](https://github.com/ggml-org/llama.cpp/commit/7c23f3f0d4b9f5d6ea140756eb694b562d5acebb) | `build` | ggml-cpu: detect correct cpu flags for arm64 (#16229) (#16239) | T19 |
| 2025-11-07 | [`9eb9a1331dec`](https://github.com/ggml-org/llama.cpp/commit/9eb9a1331dec83098c858150cd0a8ad9f6d8f46c) | `build` | Revert "ggml-cpu: detect correct cpu flags for arm64 (#16229) (#16239)" (#17084) | T19 |
| 2025-11-08 | [`64fe17fbb84f`](https://github.com/ggml-org/llama.cpp/commit/64fe17fbb84f493dbc33e4c13042953c4f5bfaeb) | `kernels` | Revert "CUDA: add expert reduce kernel (#16857)" (#17100) | T28 |
| 2025-11-08 | [`b4e335d8dc50`](https://github.com/ggml-org/llama.cpp/commit/b4e335d8dc503ec0adf76fa4053ab7094b6310dd) | `kernels` | vulkan: fuse rms_norm + mul + rope (+ view + set_rows) (#16977) | T59 |
| 2025-11-10 | [`0c74f3263273`](https://github.com/ggml-org/llama.cpp/commit/0c74f3263273cf0d95d1f10930a12cad94c375af) | `kv-cache` | memory: Hybrid context shift (#17009) | T39 |
| 2025-11-10 | [`395e286bc9bc`](https://github.com/ggml-org/llama.cpp/commit/395e286bc9bc67f45f01dc951e2a408cca2a6b29) | `cpu-overhead` | cpu: skip NOPs to avoid barriers (#17133) | T17 |
| 2025-11-10 | [`c27efd2bd1f2`](https://github.com/ggml-org/llama.cpp/commit/c27efd2bd1f27b1ad2f0b7cb417dbb9b62b57d44) | `hardware-backends` | metal : enable tensor API for A19 (#17087) | T57 |
| 2025-11-11 | [`8c583242adfe`](https://github.com/ggml-org/llama.cpp/commit/8c583242adfe09cbf35e41353aa01fb96da301a0) | `kernels` | kleidiai: add optimized per-channel kernels for Q8_0 (#16993) | T18 |
| 2025-11-13 | [`2776db6c810c`](https://github.com/ggml-org/llama.cpp/commit/2776db6c810cc08b44b68326204a6c6a228ad4ff) | `kernels` | Revert "ggml-cpu: handle 3d tensors in repack mat_mul (#17030)" (#17233) | T15 |
| 2025-11-24 | [`dbb852b549ad`](https://github.com/ggml-org/llama.cpp/commit/dbb852b549adf29609ec53b518f7922a982f14b9) | `kernels` | ggml-cpu: arm64: q4_K repack gemm and gemv implementations (i8mm) (#16739) | T15 |
| 2025-11-28 | [`15d2b46b4dec`](https://github.com/ggml-org/llama.cpp/commit/15d2b46b4dec7747ca50c2f950f6f482ea0d6198) | `graphs-compilation` | rpc : cache and reuse compute graphs (#15405) | T66 |
| 2025-11-30 | [`c7af376c298b`](https://github.com/ggml-org/llama.cpp/commit/c7af376c298b7d09c280233548668ba6fcc17deb) | `graphs-compilation` | CUDA: add stream-based concurrency (#16991) | T29 |
| 2025-12-02 | [`746f9ee88941`](https://github.com/ggml-org/llama.cpp/commit/746f9ee88941c2f259268c484fe8278375387081) | `graphs-compilation` | Override SSM_A op for Qwen3 Next to reduce splits (#17587) | T46 |
| 2025-12-03 | [`2e1c9cd81422`](https://github.com/ggml-org/llama.cpp/commit/2e1c9cd814227c576da56379d79b15d7dfd199b2) | `attention` | CUDA: generalized (mma) FA, add Volta support (#17505) | T26 |
| 2025-12-03 | [`7ca5991d2b72`](https://github.com/ggml-org/llama.cpp/commit/7ca5991d2b7238ab04bc3dca9c2a9b92f4548238) | `hardware-backends` | ggml webgpu: add support for emscripten builds (#17184) | T65 |
| 2025-12-05 | [`c41bde6fbda1`](https://github.com/ggml-org/llama.cpp/commit/c41bde6fbda169b504a37e590798be6cd058f60f) | `memory` | metal : add residency sets keep-alive heartbeat (#17766) | T55 |
| 2025-12-08 | [`f896d2c34f7b`](https://github.com/ggml-org/llama.cpp/commit/f896d2c34f7bb502c13986830b3ed7d85aac67d9) | `speculative-decoding` | server: improve speed of speculative decoding (#17808) | T71 |
| 2025-12-09 | [`086a63e3a5d2`](https://github.com/ggml-org/llama.cpp/commit/086a63e3a5d2dbbb7183a74db453459e544eb55a) | `attention` | metal: SSM kernel improvements (#17876) | T58 |
| 2025-12-15 | [`b1f3a6e5db7b`](https://github.com/ggml-org/llama.cpp/commit/b1f3a6e5db7b782ef077bd0e8253ce03283b1f37) | `memory` | llama: automatically set parameters not set by the user in such a way that maximizes GPU utilization (#16653) | T10 |
| 2025-12-16 | [`a5251ca11d23`](https://github.com/ggml-org/llama.cpp/commit/a5251ca11d2317d93a7b6da4217483f4e83beb3d) | `attention` | Optimization: Qwen3 next autoregressive pass (#17996) | T46 |
| 2025-12-16 | [`c56031644092`](https://github.com/ggml-org/llama.cpp/commit/c560316440925e03d3ba006eb5710f6678802ce8) | `graphs-compilation` | graph : reuse SSM graphs (#16490) | T9 |
| 2025-12-17 | [`669696e00d60`](https://github.com/ggml-org/llama.cpp/commit/669696e00d60e7ffa0223ee61242318a51f33a79) | `kernels` | ggml-cpu: ARM64: repack version of q8_0 (dotprod and i8mm) (#18096) | T15 |
| 2025-12-18 | [`4d4f4cacd1c1`](https://github.com/ggml-org/llama.cpp/commit/4d4f4cacd1c18975e5a97f20369fc30a225dc51f) | `loading-startup` | llama : Async DirectIO model loading on Linux (#18012) | T5 |
| 2026-01-04 | [`d3dce4e0a5f2`](https://github.com/ggml-org/llama.cpp/commit/d3dce4e0a5f2fd497a312a3152f2eab939f0d519) | `sampling-output` | sampling : add support for backend sampling (#17004) | T74 |
| 2026-01-11 | [`506bb6e01009`](https://github.com/ggml-org/llama.cpp/commit/506bb6e01009058f35558474cf987eeb56361782) | `attention` | model: try to improve Qwen3 Next (#18683) | T46 |
| 2026-01-15 | [`be8e3d951587`](https://github.com/ggml-org/llama.cpp/commit/be8e3d9515870a63b250c203d263f9dd2232eb3c) | `loading-startup` | context : do not reserve scheduler for warmups (#18867) | T11, T12 |
| 2026-01-21 | [`067b8d7af3f4`](https://github.com/ggml-org/llama.cpp/commit/067b8d7af3f4775b1ad39470d1860696a8a7b3a3) | `attention` | Revert "vulkan: force full subgroups for flash attention to fix intel subgroup crash (#17356)" (#18831) | T59 |
| 2026-01-25 | [`bcb43163aed6`](https://github.com/ggml-org/llama.cpp/commit/bcb43163aed6a8986cf3d66e90848c9c258d4936) | `attention` | ggml-cpu: Use tiled FA for prompt-processing (#19012) | T33 |
| 2026-01-28 | [`72d3b1898a9c`](https://github.com/ggml-org/llama.cpp/commit/72d3b1898a9c81152710cc37dd1dfd26764055d9) | `speculative-decoding` | spec : add self‑speculative decoding (no draft model required) + refactor (#18471) | T72 |
| 2026-01-28 | [`c5c64f72ac45`](https://github.com/ggml-org/llama.cpp/commit/c5c64f72ac452b4be8335631ac9269f10355b597) | `loading-startup` | llama : disable Direct IO by default (#19109) | T5 |
| 2026-01-30 | [`dabaa2e77a9d`](https://github.com/ggml-org/llama.cpp/commit/dabaa2e77a9d94ee1466ce55f9ff47d5c1daae43) | `speculative-decoding` | spec : add ngram-mod (#19164) | T72 |
| 2026-02-03 | [`9f682fb64076`](https://github.com/ggml-org/llama.cpp/commit/9f682fb640765ff79ee13a7a00cdbaa15c1ed07a) | `attention` | ggml-cpu: FA split across kv for faster TG (#19209) | T33 |
| 2026-02-05 | [`22cae832188a`](https://github.com/ggml-org/llama.cpp/commit/22cae832188a1f08d18bd0a707a4ba5cd03c7349) | `cpu-overhead` | metal : adaptive CPU/GPU interleave based on number of nodes (#19369) | T52 |
| 2026-02-13 | [`0644baefde6a`](https://github.com/ggml-org/llama.cpp/commit/0644baefde6afc8d2fee8d0ce7770b6485aa4c06) | `hardware-backends` | metal : improve concurrency (#19555) | T52 |
| 2026-02-13 | [`bb96bfd36122`](https://github.com/ggml-org/llama.cpp/commit/bb96bfd36122aa491a4572afe92991ac89942328) | `kv-cache` | memory : fix kv cache size for hybrid models (#19559) | T37 |
| 2026-02-14 | [`1725e316c1a7`](https://github.com/ggml-org/llama.cpp/commit/1725e316c1a780759ec134ca5a2999f4d53ce273) | `attention` | models : optimize qwen3next graph (#19375) | T46 |
| 2026-02-15 | [`684b36101c9e`](https://github.com/ggml-org/llama.cpp/commit/684b36101c9eeb7e89c9e602f9ded05f1353a0c6) | `attention` | ggml-cpu: FA add GEMM microkernel (#19422) | T33 |
| 2026-03-05 | [`2cd20b72ed35`](https://github.com/ggml-org/llama.cpp/commit/2cd20b72ed3565ac6935911ca0d9b5d73ae70d0d) | `cpu-overhead` | CUDA:  Improve performance via less synchronizations between token (#17795) | T7 |
| 2026-03-06 | [`ba2fd11cdf2a`](https://github.com/ggml-org/llama.cpp/commit/ba2fd11cdf2ac70093ec4287e34dcfffa004f171) | `kernels` | cpu: skip redudant ROPE cache updates (#20149) | T21 |
| 2026-03-06 | [`f5ddcd1696ec`](https://github.com/ggml-org/llama.cpp/commit/f5ddcd1696eca5069dc7915f4d4c03c9a709afea) | `kv-cache` | Checkpoint every n tokens: squash (#20087) | T70 |
| 2026-03-07 | [`c5a778891ba0`](https://github.com/ggml-org/llama.cpp/commit/c5a778891ba0ddbd4cbb507c823f970595b1adc2) | `attention` | ggml: add GATED_DELTA_NET op (#19504) | T43 |
| 2026-03-10 | [`0cd4f4720b71`](https://github.com/ggml-org/llama.cpp/commit/0cd4f4720b71dd7eb5fb3e3e86ffdd8ec5ac7c9f) | `kernels` | kleidiai : support for concurrent sme and neon kernel execution (#20070) | T18 |
| 2026-03-11 | [`5eae9cb1d9ec`](https://github.com/ggml-org/llama.cpp/commit/5eae9cb1d9ecf0bbe031352da61b8b22a3e10bbb) | `quantization` | ggml : add NVFP4 quantization type support (#19769) | T4 |
| 2026-03-11 | [`d28961d81e73`](https://github.com/ggml-org/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda) | `attention` | llama : enable chunked fused GDN path (#20340) | T43, T58 |
| 2026-03-13 | [`e30f1fdf74ea`](https://github.com/ggml-org/llama.cpp/commit/e30f1fdf74ea9238ff562901aa974c75aab6619b) | `attention` | graph : remove redundant GDN state transposes (#20443) | T43 |
| 2026-03-14 | [`9789c4ecdc01`](https://github.com/ggml-org/llama.cpp/commit/9789c4ecdc01d571331c14e5197514b53839de4b) | `hardware-backends` | ggml : add OpenVINO backend (#15307) | T67 |
| 2026-03-14 | [`a93c0ef0fa9a`](https://github.com/ggml-org/llama.cpp/commit/a93c0ef0fa9ad7b6afed0ac5245d854870b8685e) | `attention` | add op gated_delta_net (#20455) | T43 |
| 2026-03-16 | [`3c8521c4f59a`](https://github.com/ggml-org/llama.cpp/commit/3c8521c4f59a07302076dc5d41424bb3a25777d8) | `model-architecture` | llama-graph: replace cont with reshape for alpha in qwen35 (#20640) | T46 |
| 2026-03-19 | [`74c42ee1f4f0`](https://github.com/ggml-org/llama.cpp/commit/74c42ee1f4f0fa3609c8aef543edb6f307826063) | `hardware-backends` | hexagon: add Matrix Extensions (HMX) for Hexagon NPU backend (#20693) | T62 |
| 2026-04-01 | [`744c0c7310aa`](https://github.com/ggml-org/llama.cpp/commit/744c0c7310aad90e99a29c5739e4ee317fb6a748) | `kv-cache` | llama : rotate activations for better quantization (#21038) | T40 |
| 2026-04-01 | [`82764c341a18`](https://github.com/ggml-org/llama.cpp/commit/82764c341a182218f9c391774e2013400e5f4b29) | `hardware-backends` | ggml webgpu: quantized buffers to u32 + wider browser/device support (#21046) | T65 |
| 2026-04-01 | [`d43375ff7f73`](https://github.com/ggml-org/llama.cpp/commit/d43375ff7f73e5098837c20512aa58f4bc8edb02) | `kernels` | ggml : fix RWKV ops thread assignment (#21226) | T45 |
| 2026-04-02 | [`17193cce3403`](https://github.com/ggml-org/llama.cpp/commit/17193cce34036a6488b092ca79313d4ee1f895f5) | `kv-cache` | kv-cache : do not quantize SWA KV cache (#21277) | T40 |
| 2026-04-03 | [`39b27f0da027`](https://github.com/ggml-org/llama.cpp/commit/39b27f0da0271c06986cb31b68bc0fe68e780616) | `kv-cache` | (revert) kv-cache : do not quantize SWA KV cache (#21332) | T40 |
| 2026-04-07 | [`0988accf824e`](https://github.com/ggml-org/llama.cpp/commit/0988accf824e817d0e3db55c05f5f2954fbfe505) | `kernels` | [SYCL] Add Q8_0 reorder optimization (~3x tg speedup on Intel Arc) (#21527) | T61 |
| 2026-04-07 | [`4eb19514dd29`](https://github.com/ggml-org/llama.cpp/commit/4eb19514dd2984662f13aacbb052c559c8fde3b1) | `kv-cache` | kv-cache : support attention rotation for heterogeneous iSWA (#21513) | T40 |
| 2026-04-07 | [`957d717ce544`](https://github.com/ggml-org/llama.cpp/commit/957d717ce54401a28591c265d19c53ba620f4c46) | `cpu-overhead` | ggml-webgpu: parameterize submission size and add iOS specific limits (#21533) | T65 |
| 2026-04-09 | [`d6f3030047f8`](https://github.com/ggml-org/llama.cpp/commit/d6f3030047f85a98b009189e76f441fe818ea44d) | `parallelism` | ggml: backend-agnostic tensor parallelism (experimental) (#19378) | T30 |
| 2026-04-15 | [`adb541a6ad07`](https://github.com/ggml-org/llama.cpp/commit/adb541a6ad077d037edcdca346c6c9624b2aac66) | `parallelism` | rpc : add native RDMA transport for RPC backend (RoCEv2) (#20590) | T66 |
| 2026-04-16 | [`82677a6ede79`](https://github.com/ggml-org/llama.cpp/commit/82677a6ede7927d2286ef1c9e481ce4caf52866f) | `cpu-overhead` | ggml-webgpu: compute pass batching and removing profiling overhead (#21873) | T65 |
| 2026-04-25 | [`d1649047a33d`](https://github.com/ggml-org/llama.cpp/commit/d1649047a33d436142c9d496e190742992c08942) | `kernels` | metal : optimize Metal Tensor API usage for GGML_OP_MUL_MAT (#20962) | T57 |
| 2026-05-01 | [`1a03cf47f67b`](https://github.com/ggml-org/llama.cpp/commit/1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e) | `attention` | hexagon: hmx flash attention (#22347) | T62 |
| 2026-05-02 | [`0754b7b6fe61`](https://github.com/ggml-org/llama.cpp/commit/0754b7b6fe6109909786bdaa763111167b7410c8) | `kv-cache` | server : avoid checkpoint data host copies (#22558) | T70 |
| 2026-05-05 | [`a817a22bc664`](https://github.com/ggml-org/llama.cpp/commit/a817a22bc66465ae0c08a69fc1571b0ec69570ad) | `kv-cache` | ggml : implement fast walsh-hadamard transform for kv rotation (#21352) (#22631) | T40 |
| 2026-05-06 | [`f08f20a0e330`](https://github.com/ggml-org/llama.cpp/commit/f08f20a0e330da9530ded3e800dff9fbb05a3288) | `kernels` | ggml-cpu: fuse RMS_NORM + MUL on CPU backend  (#22423) | T21 |
| 2026-05-10 | [`f3c3e0e9a087`](https://github.com/ggml-org/llama.cpp/commit/f3c3e0e9a087835639733485b8900b195ba4ca47) | `parallelism` | internal AllReduce kernel for CUDA provider (#22299) | T30 |
| 2026-05-11 | [`68e7ea3eabef`](https://github.com/ggml-org/llama.cpp/commit/68e7ea3eabef29a3e222681c81e0cc7ed070c09d) | `speculative-decoding` | spec : parallel drafting support (#22838) | T71 |
| 2026-05-16 | [`255582687b8d`](https://github.com/ggml-org/llama.cpp/commit/255582687b8dd211fdbc582e43ab842491554e94) | `speculative-decoding` | llama + spec: MTP Support  (#22673) | T73 |
| 2026-05-20 | [`e94722822214`](https://github.com/ggml-org/llama.cpp/commit/e947228222147356bc7e64154d3439e142481632) | `kernels` | Programmatic Dependent Launch (PDL) for more performance on newer NVIDIA GPUs (Hopper+) (#22522) | T29 |
| 2026-05-25 | [`826539ce590f`](https://github.com/ggml-org/llama.cpp/commit/826539ce590fe294642db0acd54ea5e0a2fcd739) | `loading-startup` | ggml : Parallelize quant LUT init (#23595) | T12 |
| 2026-05-29 | [`1f0aa2a69640`](https://github.com/ggml-org/llama.cpp/commit/1f0aa2a6964091c33827b1daae1e2b74118c6fa7) | `attention` | model : support for DeepseekV32ForCausalLM with generic DeepSeek Sparse Attention (DSA) implementation (#23346) | T42 |
| 2026-05-29 | [`241cbd41d21f`](https://github.com/ggml-org/llama.cpp/commit/241cbd41d21fca058c5ce900502e5d6d8d5b041b) | `kernels` | cuda : disables launch_fattn PDL enrollment due to compiler bug (#23825) | T29 |
| 2026-06-01 | [`de6f727aaec7`](https://github.com/ggml-org/llama.cpp/commit/de6f727aaec7dc477629946d80c803a0bb7af0a1) | `memory` | llama: limit max outputs of 'llama_context' (#23861) | T8 |
| 2026-06-04 | [`3d1998634e62`](https://github.com/ggml-org/llama.cpp/commit/3d1998634e62b3a9920ea549c920bfc356ac599e) | `memory` | metal : reduce rset heartbeat from 500ms -) 5ms (#24074) | T55 |
| 2026-06-07 | [`379ac6673b5c`](https://github.com/ggml-org/llama.cpp/commit/379ac6673b5cd75c7b4e07d1521c50f1e093878c) | `kv-cache` | kv-cache : avoid kv cells copies (#24277) | T34 |
| 2026-06-12 | [`88a39274ecf8`](https://github.com/ggml-org/llama.cpp/commit/88a39274ecf88ba11686acd357b59685b1cbf03d) | `speculative-decoding` | spec: add EAGLE3 speculative decoding support (#18039) | T73 |
| 2026-06-20 | [`37a77fb0579b`](https://github.com/ggml-org/llama.cpp/commit/37a77fb0579be9d71e2c73da0553cfd42b7b103a) | `kernels` | ggml : optimize AMX (#24806) | T22 |
| 2026-06-26 | [`3fc4e1052791`](https://github.com/ggml-org/llama.cpp/commit/3fc4e105279105106b08a133a4e3e483116e621f) | `cpu-overhead` | sched : reintroduce less synchronizations during split compute (#20793) | T7 |
| 2026-06-28 | [`d1b34251bc57`](https://github.com/ggml-org/llama.cpp/commit/d1b34251bc57b696a5c91968069f8a0e6be13ef4) | `speculative-decoding` | spec : add DFlash support (#22105) | T73 |
| 2026-06-30 | [`86b94708f224`](https://github.com/ggml-org/llama.cpp/commit/86b94708f22478f900b76ca02e316f4f3418faff) | `cpu-overhead` | Revert "sched : reintroduce less synchronizations during split compute (#20793)" (#25138) | T7 |
| 2026-07-06 | [`74976e1aefd8`](https://github.com/ggml-org/llama.cpp/commit/74976e1aefd8d64845ae5510674b36079c855c0c) | `parallelism` | CUDA: remove -sm row, refactor cuBLAS (#24216) | T30 |
| 2026-07-07 | [`6c487e2f79de`](https://github.com/ggml-org/llama.cpp/commit/6c487e2f79dea747d70325250121e750ed364b2b) | `kv-cache` | server: enforce prompt cache RAM limit (#25070) | T69 |
| 2026-07-08 | [`230ea9d21432`](https://github.com/ggml-org/llama.cpp/commit/230ea9d214320c5e79cc8166ed708ac60514c71e) | `batching-scheduling` | llama-batch: add n_keep_tail in split_equal for recurrent models (#25278) | T49 |
| 2026-07-10 | [`082b326fc76f`](https://github.com/ggml-org/llama.cpp/commit/082b326fc76f6e9bbb835b3920a3022bfdb6691c) | `hardware-backends` | ggml-et: Initial ET backend  (#24179) | T68 |
| 2026-07-10 | [`1d1d9a9ed7a4`](https://github.com/ggml-org/llama.cpp/commit/1d1d9a9ed7a4f09c4225ea4cc8fd3bd1cf2c940f) | `kernels` | opencl: add int8 dp4 dense and MoE prefill optimization for Adreno GPUs (#25537) | T63 |
| 2026-07-10 | [`2ed3c1abbb8e`](https://github.com/ggml-org/llama.cpp/commit/2ed3c1abbb8e155226b0b2cbeb9e9efad77fbb02) | `attention` | llama : make all KQ masks f16 if FA is used, remove zero attention bias, remove raw_k repeats in DeepSeek V4 (#25370) | T33 |
| 2026-07-11 | [`00f5442cc4e8`](https://github.com/ggml-org/llama.cpp/commit/00f5442cc4e805293280c8f85d21d8f9d4aad206) | `attention` | ggml : add GGML_OP_LIGHTNING_INDEXER that implements DeepSeek V3.2/V4 lightning indexer (#24231) | T42 |
| 2026-07-17 | [`11fd0a6fb756`](https://github.com/ggml-org/llama.cpp/commit/11fd0a6fb756b9d3f387b4901aa1ce8173c03170) | `kernels` | ggml-blas: default hadamard mul_mat to cpu routine (#25710) | T16 |
| 2026-07-17 | [`86a9c79f8667`](https://github.com/ggml-org/llama.cpp/commit/86a9c79f866799eb0e7e89c03578ccfbcc5d808e) | `kernels` | opencl: load and use 'kernel_gemm_moe_q6_k_f32_ns' from bin kernel lib (#25797) | T63 |
| 2026-07-24 | [`fa72aeccb239`](https://github.com/ggml-org/llama.cpp/commit/fa72aeccb23947074c12b5fec25f5b6ced28cbfe) | `attention` | HIP: remove rocWMMA FlashAttention (#26046) | T31 |
| 2026-07-28 | [`84075273c82f`](https://github.com/ggml-org/llama.cpp/commit/84075273c82f7681d43436b692073cbd4ab15fe9) | `speculative-decoding` | spec: add DSpark speculative decoding (#25173) | T73 |
| 2026-07-31 | [`9d9a6d29f6b9`](https://github.com/ggml-org/llama.cpp/commit/9d9a6d29f6b981cc7f41983d26e56485c6af1811) | `attention` | SYCL: add oneMKL GEMM flash attention for XMX-accelerated prompt proc… (#25025) | T61 |
| 2026-07-31 | [`a09d8abf8c92`](https://github.com/ggml-org/llama.cpp/commit/a09d8abf8c926be74c040674e86c69955deac09f) | `kv-cache` | Support rotated kv cache quant (#26180) | T40 |
| 2026-08-10 | [`dd1ea524333b`](https://github.com/ggml-org/llama.cpp/commit/dd1ea524333b1e697489067d7a4c39c60d32beee) | `sampling-output` | llama : support multi-output backend sampling (#25532) | T74 |
| 2026-08-11 | [`153d324bcf86`](https://github.com/ggml-org/llama.cpp/commit/153d324bcf86d220b235ca010eeb11213f32b5d1) | `loading-startup` | llama: add default load-mode auto, which avoids mmap on iGPUs (#26081) | T5 |
| 2026-08-13 | [`8efbf65dbd55`](https://github.com/ggml-org/llama.cpp/commit/8efbf65dbd55bc2387d9632ce2f3cd66d33b3813) | `kernels` | sycl : Add DMMV ESIMD Q3_K kernel (#26251) | T61 |
| 2026-08-13 | [`a94d563ed801`](https://github.com/ggml-org/llama.cpp/commit/a94d563ed801d1da1b8c2432946de07d0231bb3d) | `cpu-overhead` | common: apply CPU parameters across tools (#27026) | T17 |
| 2026-08-13 | [`aee56b3abfeb`](https://github.com/ggml-org/llama.cpp/commit/aee56b3abfeb134218fe5c496c329a1faac1ef28) | `hardware-backends` | OpenVINO: Qwen3.5, memory optimization, and test-recurrent-state-rollback (#26952) | T67 |
| 2026-08-13 | [`eeae28b67e94`](https://github.com/ggml-org/llama.cpp/commit/eeae28b67e94cbce01f016576803509dbad11d09) | `attention` | ggml-cpu/ops: vectorize flash-attention V-cache F16 to F32 conversion (#26947) | T33 |
| 2026-08-14 | [`1692f9e50bb2`](https://github.com/ggml-org/llama.cpp/commit/1692f9e50bb20fd96b963af38a282daf78feea64) | `kv-cache` | ggml : recurrent state rollback for ggml_ssm_scan (#26623) | T49 |
| 2026-08-18 | [`04b569142da2`](https://github.com/ggml-org/llama.cpp/commit/04b569142da23d91beca090a99098d592d3f3c80) | `cpu-overhead` | common: share thread pools when 'n_threads' differ (#27138) | T17 |
| 2026-08-19 | [`3e7344670adf`](https://github.com/ggml-org/llama.cpp/commit/3e7344670adf63ce28527a4d42f2d71eca27c41e) | `cpu-overhead` | Revert "common: share thread pools when 'n_threads' differ (#27138)" (#27337) | T17 |
| 2026-08-19 | [`8ef78e644f55`](https://github.com/ggml-org/llama.cpp/commit/8ef78e644f559db4e8716b59bf76b8e11619337d) | `kernels` | metal : dequantize q8_0 using packed types (#27370) | T51 |
| 2026-08-20 | [`2b5621094ef3`](https://github.com/ggml-org/llama.cpp/commit/2b5621094ef383cdcd8428ef6d22efe5df976532) | `kernels` | CUDA: adding switch points per HW and quant type to tune the mvq-)MMQ decode crossover (#26079) | T24 |
| 2026-08-24 | [`b615f5b4bd99`](https://github.com/ggml-org/llama.cpp/commit/b615f5b4bd9903206f5e8dcb67bdf2fd5d88efea) | `loading-startup` | metal: per-op source split + parallel compile (#26561) | T56 |
| 2026-08-24 | [`f280b26983ad`](https://github.com/ggml-org/llama.cpp/commit/f280b26983ad0fdb705a0d9ebf0503e76f2899b0) | `attention` | metal : per-device tuned (Q, NE) for flash-attn vec (#26570) | T54 |
| 2026-08-25 | [`b114b47397c2`](https://github.com/ggml-org/llama.cpp/commit/b114b47397c287f969e8d02053c880e83e8c40c3) | `parallelism` | rpc: support apple RDMA as an RPC transport (#26421) | T66 |
| 2026-08-27 | [`915dc6d38c9b`](https://github.com/ggml-org/llama.cpp/commit/915dc6d38c9b7545745f7ef71d7f6bd4103103bb) | `memory` | metal : fix memory leaks due to missing autoreleasepools (#27758) | T50 |
| 2026-08-27 | [`b10f9ca58c89`](https://github.com/ggml-org/llama.cpp/commit/b10f9ca58c89ccfc3653ac01e979dd085d582b76) | `speculative-decoding` | spec : add DFlash2 support (local convolution + candidate selector) (#27342) (#27816) | T73 |
| 2026-08-27 | [`fac889fb38fd`](https://github.com/ggml-org/llama.cpp/commit/fac889fb38fd0e267636bd95bf096555e45b2270) | `loading-startup` | llama: model_loader: add TENSOR_READ_LAZY (#27794) | T5 |
| 2026-08-28 | [`86632248188c`](https://github.com/ggml-org/llama.cpp/commit/86632248188c106d749fad34a1dcd237c95863d4) | `attention` | context : disable non-fused GDN and LID ops (#27877) | T43 |
| 2026-08-28 | [`f5e85d43a048`](https://github.com/ggml-org/llama.cpp/commit/f5e85d43a048f3d5adefb4c5e29867d8077fba62) | `attention` | metal : add fa-vec tunings for M4 (#27875) | T54 |
| 2026-08-31 | [`2d8d612e4c68`](https://github.com/ggml-org/llama.cpp/commit/2d8d612e4c68d3801e556a1b4a028f55ec33ecbb) | `kv-cache` | kv-cache : optimize restoring non-contiguous cells (#27991) | T70 |
| 2026-09-01 | [`3466812d1f06`](https://github.com/ggml-org/llama.cpp/commit/3466812d1f06728effe7c0f3c0671117f461672d) | `kernels` | cuda: fuse MoE weighted expert reduction (#25952) | T28 |
| 2026-09-01 | [`d5d993a0938d`](https://github.com/ggml-org/llama.cpp/commit/d5d993a0938ddc0d2a4328632b8dcfbfa64b63e6) | `hardware-backends` | metal: enable Metal 4.0 tensor API on M5+/A19+ (#27461) | T57 |
| 2026-09-01 | [`fe2120bc9db2`](https://github.com/ggml-org/llama.cpp/commit/fe2120bc9db242c4349a6f71810af1cd52ee8580) | `memory` | metal : fix more leaks due to missing autoreleasepools (#27883) | T50 |
| 2026-09-02 | [`b96806d96061`](https://github.com/ggml-org/llama.cpp/commit/b96806d96061049a5b574269b049bf6241d63d46) | `loading-startup` | metal : add metallib build support for xcframework (#28163) | T56 |
| 2026-09-03 | [`5ec4eab69edb`](https://github.com/ggml-org/llama.cpp/commit/5ec4eab69edbfaa4b01bcf1ee1123bb885b8d892) | `memory` | misc : prevent RAM peaking at model loading stage (#27483) | T5 |
| 2026-09-19 | [`5b59b83f4e21`](https://github.com/ggml-org/llama.cpp/commit/5b59b83f4e2101ea173d4f853a0522d9971f48c6) | `kernels` | metal : add MoE and SSM_CONV fusion optimizations (#28948) | T53 |
| 2026-09-23 | [`ee3ecce05ca9`](https://github.com/ggml-org/llama.cpp/commit/ee3ecce05ca9f3b77927a145b4ef4e3abea81316) | `attention` | metal : key the fa-vec tuned table by family instead of SKU (#29075) | T54 |
| 2026-09-25 | [`5a75f14c0f0f`](https://github.com/ggml-org/llama.cpp/commit/5a75f14c0f0fd643e3629b48b297cb44a7361f94) | `loading-startup` | metal : split fa kernels into per-dtype libraries (#29329) | T56 |
| 2026-09-25 | [`e9f824d8c0f0`](https://github.com/ggml-org/llama.cpp/commit/e9f824d8c0f011662a742c9d15d4aa18a41e32c0) | `quantization` | llama : add 'llama_prec_policy' + model-driven W4A4 path (#24364) | T4 |
| 2026-09-26 | [`d834d44e6436`](https://github.com/ggml-org/llama.cpp/commit/d834d44e643681f7b046a22d357335f6f4ff6107) | `kernels` | ggml-cpu:  tiled mul_mat for k-quants (#27851) | T22 |
| 2026-10-01 | [`13b4d7135a63`](https://github.com/ggml-org/llama.cpp/commit/13b4d7135a6351f81e1eccf6361a4eafd50350eb) | `memory` | metal : release temporary private transfer buffers (#29777) | T50 |
| 2026-10-02 | [`1fb7ef3e3327`](https://github.com/ggml-org/llama.cpp/commit/1fb7ef3e3327f18f1e99d294115b8493d54e196a) | `speculative-decoding` | spec : add probabilistic sampling for simple draft and MTP (#27694) | T71 |
| 2026-10-02 | [`bed0a856606e`](https://github.com/ggml-org/llama.cpp/commit/bed0a856606ee4a24a164066f73d2379447033f5) | `kernels` | CUDA: fuse shared experts into MMVQ (#29184) | T28 |
| 2026-10-03 | [`436f6f89e1e5`](https://github.com/ggml-org/llama.cpp/commit/436f6f89e1e581249900b37a5b8a12a36a6d0912) | `kv-cache` | graph: gather the recurrent states once so the reserve covers every split (#29856) | T47 |
| 2026-10-05 | [`a3a1c4747fdc`](https://github.com/ggml-org/llama.cpp/commit/a3a1c4747fdc0dcad40b3946108b89375d9a7d0e) | `kernels` | metal : few-row MMA mat-mul (#29869) | T51 |
| 2026-10-06 | [`a46709b683ab`](https://github.com/ggml-org/llama.cpp/commit/a46709b683aba9274d8ab29f5b42f7e551d1dff6) | `parallelism` | RPC: add '-sm tensor' (#26610) | T66 |
| 2026-10-07 | [`d0b490f25ede`](https://github.com/ggml-org/llama.cpp/commit/d0b490f25edec147b4dcd69cce31c7d1099dff1d) | `sampling-output` | sampling : use greedy selection for eligible temperature-zero chains (#29797) | T74 |
| 2026-10-07 | [`d6cf9acb25e6`](https://github.com/ggml-org/llama.cpp/commit/d6cf9acb25e6c657d6c6a4645ab7b69fce119995) | `memory` | llama : add a GPU cache for MoE experts kept in host memory (#29887) | T10 |
| 2026-10-13 | [`ed019cd8b94a`](https://github.com/ggml-org/llama.cpp/commit/ed019cd8b94a8194881e3d2448075156939d32a1) | `memory` | llama : skip logits buffer allocation when graph produces no logits (#30255) | T8 |
| 2026-10-20 | [`119f68d7d441`](https://github.com/ggml-org/llama.cpp/commit/119f68d7d441d66bdf8ebd117ca0deee2119fbcc) | `kernels` | ggml-cpu : select the NEON fp32-)fp16 conversion (#30505) | T21 |
| 2026-10-20 | [`839a572a4cde`](https://github.com/ggml-org/llama.cpp/commit/839a572a4cdecdb80d211297b8e7d7323a6e99d2) | `model-architecture` | qwen: reshape output to 2d instead of 3d (#30823) | T46 |
| 2026-10-21 | [`824eaecf486f`](https://github.com/ggml-org/llama.cpp/commit/824eaecf486f5ce0070f71501094b60f3cd70864) | `loading-startup` | llama : optimize vocabulary loading (#30679) | T75 |
| 2026-10-22 | [`7377bada8c22`](https://github.com/ggml-org/llama.cpp/commit/7377bada8c22bce1b234f4b435ee69012f0300a9) | `graphs-compilation` | sycl: Add graph record and replay (#28725) | T61 |
| 2026-10-22 | [`dfeea5200588`](https://github.com/ggml-org/llama.cpp/commit/dfeea520058802ef3528d7a262d3fc4a91268cf9) | `kernels` | kleidiai : add Q8_0 SVE dotprod GEMV and SVE i8mm GEMM kernels (#30808) | T18 |
| 2026-10-24 | [`280141e6d476`](https://github.com/ggml-org/llama.cpp/commit/280141e6d4769b1e4424de999437cc72ffac33d6) | `graphs-compilation` | CUDA: chunk graphs to amortize graph launch (#30804) | T27 |
| 2026-10-25 | [`2280f0fd163b`](https://github.com/ggml-org/llama.cpp/commit/2280f0fd163b03d4331d49e08460f66502e35854) | `model-architecture` | qwen: merge tensors on convert (#31028) | T48 |
| 2026-10-25 | [`c49edf0963a7`](https://github.com/ggml-org/llama.cpp/commit/c49edf0963a76d5e78b2a7278c9bd5b71d26c84f) | `kernels` | CUDA: fuse FFN gate/up matmuls and GLU in MMQ with interleaved gate/up rows (#29948) | T28 |
| 2026-10-26 | [`4d71b42fd87d`](https://github.com/ggml-org/llama.cpp/commit/4d71b42fd87db24b8b7c808c151b713aa4459cfd) | `kernels` | ggml-cpu : rewrite concat as one row kernel for all types (#31179) | T45 |
| 2026-10-29 | [`68d20b884c38`](https://github.com/ggml-org/llama.cpp/commit/68d20b884c3878217de79eade0a249efde96ab38) | `quantization` | Quant: OCP FP8 E4M3 support (#27512) | T4 |
| 2026-10-30 | [`fb5997274ec0`](https://github.com/ggml-org/llama.cpp/commit/fb5997274ec0d0b4d8fe067eb55f87c0ad405478) | `kv-cache` | kv-cache : keep rotation constants on the GPU (#31073) | T40 |
| 2026-11-02 | [`1b6935b227b9`](https://github.com/ggml-org/llama.cpp/commit/1b6935b227b9f9aa89deea8016c0e208f547446f) | `attention` | llama : flash_attn_ext_rows - more efficient unified kv for multi-seq (#29510) | T41 |
| 2026-11-02 | [`ea24b952cd21`](https://github.com/ggml-org/llama.cpp/commit/ea24b952cd21a3c00ecffa23b328a6037a8692eb) | `memory` | ggml : use 'vm_allocate' instead of 'posix_memalign' on all Apple platforms (#31437) | T11 |
| 2026-11-03 | [`71efc559a00b`](https://github.com/ggml-org/llama.cpp/commit/71efc559a00b236851f6ba00a629d776f2416d2b) | `parallelism` | Add nccl support for multi-node tensor parallelism (#28967) | T30 |
| 2026-11-03 | [`b74298c109c1`](https://github.com/ggml-org/llama.cpp/commit/b74298c109c107494b792c30af4bb8fa0ce1eb2f) | `speculative-decoding` | delta_net_base: refactor conv state (#30878) | T49 |
| 2026-11-05 | [`44f91a02b2df`](https://github.com/ggml-org/llama.cpp/commit/44f91a02b2dfea240610851cdc2fd691e8e8205c) | `kernels` | metal: keep fusable node groups inside one command buffer (#31688) | T53 |
| 2026-11-05 | [`e152332a1598`](https://github.com/ggml-org/llama.cpp/commit/e152332a15986f4b15f79396df1980276b984001) | `kv-cache` | llama-server: Use reference-counted checkpoints instead of deep-copies (#30137) | T70 |
| 2026-11-08 | [`12ab5979869a`](https://github.com/ggml-org/llama.cpp/commit/12ab5979869aecdf3593de260a99ca91263bf5a1) | `kernels` | ggml : switch to F32 src1 in the CPU backend (#31854) | T1 |
| 2026-11-10 | [`202c1a229f5a`](https://github.com/ggml-org/llama.cpp/commit/202c1a229f5a83d1c9d758ed0f2d43760fa4bab0) | `kv-cache` | llama : Add FP8 KV-cache support (#28392) | T35 |
| 2026-11-10 | [`3e86ce2c2dd1`](https://github.com/ggml-org/llama.cpp/commit/3e86ce2c2dd11ae084fa435c11ea99cfd035988e) | `cpu-overhead` | llama : reuse backend scheduler when sched_params are compatible (#32009) | T11 |
| 2026-11-11 | [`cb44fdb1892e`](https://github.com/ggml-org/llama.cpp/commit/cb44fdb1892eebca072e0949875a60c11245a8bb) | `cpu-overhead` | llama : reuse graph result instances across scheduler reserves (#32089) | T11 |
| 2026-11-11 | [`ccd360f060a0`](https://github.com/ggml-org/llama.cpp/commit/ccd360f060a0f17b87ee0d4c5d91ee84cfdff484) | `graphs-compilation` | llama : remove non-fused GDN and ubatch-dependent graph nodes (#32078) | T43 |
| 2026-11-12 | [`3ba1ce0e28d9`](https://github.com/ggml-org/llama.cpp/commit/3ba1ce0e28d991800e1585b7d3533f77213939d6) | `model-architecture` | qwen3.5: merge tensors on convert also (#32102) | T48 |
| 2026-11-12 | [`4fffab623eb3`](https://github.com/ggml-org/llama.cpp/commit/4fffab623eb37ca13a220489970b8915d5a5233c) | `memory` | llama : avoid touching unused graph metadata pages (#32043) | T11 |
| 2026-11-12 | [`ab4a77b9ad21`](https://github.com/ggml-org/llama.cpp/commit/ab4a77b9ad2198e4d1cf9359e3218660937e969a) | `kernels` | ggml-cpu: use the 4x4 simd_gemm tile on ARM NEON (#32128) | T33 |
| 2026-11-15 | [`429460dc0e0c`](https://github.com/ggml-org/llama.cpp/commit/429460dc0e0c52fcf108cd72aadb10e308e4ffa9) | `batching-scheduling` | server: refactor, add server_slot_sched, prompt running hash (#32154) | T69 |
| 2026-11-16 | [`21fa9c043f0e`](https://github.com/ggml-org/llama.cpp/commit/21fa9c043f0e4f574b36cd06cff4b4bce64ec76f) | `kv-cache` | kv-cells: avoid an O(n_cells) scan per sequence removal (#32380) | T34 |
| 2026-11-21 | [`660be5506b15`](https://github.com/ggml-org/llama.cpp/commit/660be5506b15eae512f0df3ae0cc168712555319) | `kernels` | ggml : improvements to the memory access pattern in 'ggml_compute_forward_mul_mat_one_chunk' (#30846) | T14 |
| 2026-11-23 | [`30ec35ae2e27`](https://github.com/ggml-org/llama.cpp/commit/30ec35ae2e27f1eca486af02b9d3d53fa7a26950) | `quantization` | quantize: add option to automatically choose optimal quant types to reach a file/bpw target size at lowest error (#15550 | T2 |
| 2026-11-23 | [`d35dc4d9e682`](https://github.com/ggml-org/llama.cpp/commit/d35dc4d9e6827db8e08426a2340d8a71ea863cd9) | `speculative-decoding` | GDN: use replay instead of rollback (#31669) | T49 |
| 2026-11-24 | [`2a487782f2f2`](https://github.com/ggml-org/llama.cpp/commit/2a487782f2f218bc6c01e1f366a7e73f002faf08) | `serving-io` | vocab : speed up BPE tokenization (#32859) | T75 |
| 2026-11-24 | [`d3c257a493b3`](https://github.com/ggml-org/llama.cpp/commit/d3c257a493b31cf06a4e724ab4648d6f1a3e5e1e) | `cpu-overhead` | context : prevent excessive CPU polling without OpenMP (#32378) | T17 |
| 2026-11-24 | [`f20c5907c00c`](https://github.com/ggml-org/llama.cpp/commit/f20c5907c00c1a7edc32209aa97df992152b10b8) | `kernels` | ggml-cpu: repack kernels for targets without dotprod (ARMv8.0 64-bit) for Q4_0/Q8_0 (#32142) | T15 |
| 2026-11-25 | [`52f6e0247a5a`](https://github.com/ggml-org/llama.cpp/commit/52f6e0247a5a7b0aecaa8e70ac128f6942899c4c) | `cpu-overhead` | metal : commit the graph in chunks with one command buffer thread (#32947) | T52 |
| 2026-11-25 | [`e0f884d4058d`](https://github.com/ggml-org/llama.cpp/commit/e0f884d4058d7acc117eb768a0a1c5290d0a8b94) | `hardware-backends` | ggml-hexagon 2.0 : support for int-hmx, automatic f32 -) f16 lowering, and generic dma pipelines (#32582) | T62 |
| 2026-11-27 | [`7b74cb92d673`](https://github.com/ggml-org/llama.cpp/commit/7b74cb92d67384373e87512f4ffd2dbef756b944) | `kv-cache` | graph : read recurrent states in place instead of copying (#28841) (#30139) | T47 |
| 2026-11-27 | [`a386950136a8`](https://github.com/ggml-org/llama.cpp/commit/a386950136a817a6e0368446922a48431920103c) | `quantization` | ggml: support quant scales for fp8 and nvfp4 (#28898) | T4 |
| 2026-11-28 | [`a43d06ef9059`](https://github.com/ggml-org/llama.cpp/commit/a43d06ef90598b075210208f4f21a2a6f00e05d4) | `serving-io` | unicode : speed up tokenization (#33164) | T75 |
| 2026-12-01 | [`06fa894b15f7`](https://github.com/ggml-org/llama.cpp/commit/06fa894b15f744d952df69357d4d2591cddac0d3) | `hardware-backends` | metal : detect Neural Accelerators without hardcoding chips (#33272) | T57 |
| 2026-12-01 | [`ce94c097bc2e`](https://github.com/ggml-org/llama.cpp/commit/ce94c097bc2e6d8023728ce9f85de8247264d8b7) | `kv-cache` | kv-cache : reuse SWA cells shared by several sequences once masked for all of them (#32309) | T38 |
| 2026-12-05 | [`3bf411934ca8`](https://github.com/ggml-org/llama.cpp/commit/3bf411934ca8e79759b8dd676dfdf0cf6aad3f73) | `model-architecture` | models: early token crop before gate/o_proj in last layer for 5 gated-attn architectures (#33734) | T8 |
| 2026-12-07 | [`866dc60a3b37`](https://github.com/ggml-org/llama.cpp/commit/866dc60a3b378e4e40460cddd2fd59deb2e79205) | `memory` | ggml-alloc: reuse view parents in place (#34030) | T6 |
| 2026-12-08 | [`65c9b1582451`](https://github.com/ggml-org/llama.cpp/commit/65c9b1582451bc2033101a7459b2263ff57fd407) | `cpu-overhead` | ggml-cpu : round the chunk size up to an even number when MUL_MAT nrc=2 (#33541) | T20 |
| 2026-12-08 | [`7750660a9334`](https://github.com/ggml-org/llama.cpp/commit/7750660a933495cf730681049e9e030855de319b) | `memory` | common: return freed state blobs to the system on Apple platforms (#34106) | T11 |

Dalsze commity przypisane do techniki po tytule i katalogach, bez czytania w całości:

| Technika | Commity |
| --- | --- |
| [T1](#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych) | 95 |
| [T2](#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów) | 15 |
| [T3](#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji) | 12 |
| [T4](#t4-nowe-formaty-ternarne-tq1_0-i-tq2_0-mxfp4-nvfp4-fp8-e4m3-i-polityka-precyzji-w4a4) | 4 |
| [T5](#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów) | 36 |
| [T6](#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów) | 9 |
| [T7](#t7-scheduler-backendów-podział-grafu-na-splity-kopie-wejść-i-synchronizacje) | 25 |
| [T8](#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max) | 4 |
| [T9](#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami) | 10 |
| [T10](#t10-rozmieszczanie-tensorów-między-urządzeniami-override-buforów-eksperci-moe-w-ram-i-automatyczne-dopasowanie-parametrów) | 19 |
| [T11](#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania) | 8 |
| [T12](#t12-warmup-i-koszty-pierwszego-uruchomienia-procesu) | 6 |
| [T13](#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag) | 23 |
| [T14](#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych) | 13 |
| [T15](#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora) | 31 |
| [T16](#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów) | 13 |
| [T17](#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza) | 32 |
| [T18](#t18-kleidiai-mikrokernele-arm-z-wyborem-w-czasie-działania-dotprod-i8mm-sme2) | 15 |
| [T19](#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania) | 74 |
| [T20](#t20-dynamiczny-podział-pracy-w-mul_mat-na-cpu-kafelki-pobierane-atomowo-przez-wątki) | 2 |
| [T21](#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16) | 13 |
| [T22](#t22-ścieżki-macierzowe-x86-intel-amx-i-kafelkowany-mul_mat-dla-k-quants) | 5 |
| [T23](#t23-offload-na-gpu-od-cublas-przez--ngl-do-całego-grafu-i-kv-cache-w-vram) | 7 |
| [T24](#t24-mmq-kwantyzowany-gemm-na-int8-stream-k-i-wybór-kernela-według-liczby-tokenów) | 46 |
| [T25](#t25-mmvq-mnożenie-macierz-wektor-na-wagach-skwantyzowanych-i-aktywacjach-q8_1) | 21 |
| [T26](#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv) | 30 |
| [T27](#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki) | 24 |
| [T28](#t28-fuzje-operacji-w-backendzie-cuda-rmsnorm-z-mnożeniem-router-moe-gateup-z-glu) | 29 |
| [T29](#t29-nakładanie-kerneli-na-gpu-współbieżne-streamy-w-grafie-i-programmatic-dependent-launch) | 4 |
| [T30](#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism) | 11 |
| [T31](#t31-jedno-źródło-cuda-dla-hiprocm-i-musa-makra-producentów-i-strojenie-per-architektura) | 28 |
| [T32](#t32-pula-vram-na-pamięci-wirtualnej-vmm-dla-buforów-tymczasowych) | 5 |
| [T33](#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv) | 17 |
| [T34](#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq) | 12 |
| [T35](#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8) | 13 |
| [T36](#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu) | 2 |
| [T37](#t37-zunifikowany-kv-cache-kontra-osobne-strumienie-sekwencji-high-throughput-mode) | 2 |
| [T38](#t38-cache-okna-przesuwnego-swa-i-iswa) | 3 |
| [T39](#t39-k-shift-i-defragmentacja-kv-cache) | 4 |
| [T42](#t42-attention-deepseek-mla-z-kv-cache-z-samego-latentu-i-sparse-attention-z-indekserem-top-k) | 18 |
| [T43](#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu) | 2 |
| [T45](#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu) | 6 |
| [T46](#t46-porządki-w-grafie-qwen3-next-i-qwen35-mniej-kopii-transpozycji-i-powtórzeń) | 6 |
| [T47](#t47-kopie-stanu-rekurencyjnego-w-grafie-jeden-gather-mniej-splitów-i-odczyt-w-miejscu) | 2 |
| [T48](#t48-scalone-projekcje-przy-konwersji-gguf-qkv-z-bramką-i-beta-z-alfa-w-jednym-gemm) | 5 |
| [T49](#t49-rollback-stanu-rekurencyjnego-dla-speculative-decoding-snapshoty-stanu-potem-replay) | 7 |
| [T50](#t50-backend-metal-cały-graf-na-gpu-apple-i-bufory-współdzielone-bez-kopii-wag) | 19 |
| [T51](#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0) | 24 |
| [T52](#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche) | 9 |
| [T53](#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań) | 7 |
| [T54](#t54-flashattention-na-metalu-pomijanie-zamaskowanych-bloków-i-strojenie-fa-vec-dla-rodzin-gpu-apple) | 50 |
| [T56](#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu) | 5 |
| [T57](#t57-metal-4-tensor-api-na-m5-i-a19) | 5 |
| [T58](#t58-ssm_conv-i-fused-gated_delta_net-na-metalu) | 2 |
| [T59](#t59-backend-vulkan-shadery-spir-v-lżejsze-bariery-fuzje-i-mat-vec-na-iloczynach-int8) | 38 |
| [T60](#t60-vulkan-cooperative-matrix-coopmat1-i-coopmat2-dla-mnożeń-i-flashattention) | 21 |
| [T61](#t61-backend-sycl-dla-gpu-intel-migracja-z-cuda-reorder-wag-esimd-onemkl-i-nagrywanie-grafów) | 31 |
| [T62](#t62-backend-hexagon-dla-npu-qualcomma-hvx-vtcm-macierze-hmx-i-potoki-dma) | 16 |
| [T63](#t63-opencl-dla-adreno-wagi-jako-struct-of-arrays-w-image1d_buffer-i-prefill-na-int8) | 10 |
| [T64](#t64-backend-cann-dla-ascend-aclnn-graf-acl-z-cache-lru-i-układ-wag-nz) | 6 |
| [T65](#t65-backend-webgpu-dawn-natywnie-i-przeglądarka-przez-emscripten) | 10 |
| [T66](#t66-backend-rpc-zdalny-offload-przez-tcp-i-rdma-oraz-tensor-parallelism-między-serwerami) | 11 |
| [T67](#t67-backend-openvino-tłumaczenie-całego-grafu-i-cache-skompilowanych-modeli) | 4 |
| [T68](#t68-backend-et-dla-esperanto-et-soc-1-uberkernel-po-stronie-urządzenia) | 1 |
| [T69](#t69-serwer-sloty-continuous-batching-ponowne-użycie-prefiksu-i-prompt-cache-w-ram) | 29 |
| [T70](#t70-zapis-i-odtwarzanie-stanu-pliki-sesji-llama_state_seq-i-context-checkpoints) | 21 |
| [T71](#t71-speculative-decoding-z-modelem-draft-od-poc-przez-serwer-do-probabilistycznego-draftowania) | 20 |
| [T72](#t72-speculative-decoding-bez-modelu-draft-lookup-n-gramów-lookahead-i-self-speculative) | 8 |
| [T73](#t73-drafting-z-cech-modelu-docelowego-mtp-eagle3-dflash-i-dspark) | 49 |
| [T74](#t74-sampling-łańcuch-samplerów-na-cpu-i-sampling-na-backendzie) | 26 |
| [T75](#t75-tokenizer-i-słownik-szybsze-ładowanie-słownika-i-tokenizacja) | 11 |

Pozostali kandydaci bez przypisanej techniki (w tym 173 commity `sync : ggml`):

| Kategoria | Commity |
| --- | --- |
| `kernels` | 778 |
| `hardware-backends` | 522 |
| `attention` | 196 |
| `memory` | 101 |
| `quantization` | 77 |
| `cpu-overhead` | 49 |
| `build` | 37 |
| `loading-startup` | 23 |
| `model-architecture` | 23 |
| `parallelism` | 20 |
| `serving-io` | 20 |
| `tooling` | 14 |
| `graphs-compilation` | 13 |
| `kv-cache` | 6 |
| `batching-scheduling` | 5 |
| `sampling-output` | 5 |
