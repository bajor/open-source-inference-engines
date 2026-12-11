# MLC LLM: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) |
| Kategoria w katalogu | Urządzenia mobilne i embedded |
| Przeanalizowany HEAD | [`ca6274826acd`](https://github.com/mlc-ai/mlc-llm/commit/ca6274826acda36fc87c9f40218a8819318ff6bb) z 2026-11-21 |
| Historia | 2023-04-28 – 2026-11-21: 1834 commitów w historii głównej (first-parent) |
| Przegląd | 1594 przejrzanych po opisie, 240 pominiętych automatycznie (tylko docs, CI, testy), 341 związanych z wydajnością, 314 przeczytanych w całości |
| Data analizy | 2026-12-11 |

## Najważniejsze wnioski

- MLC LLM to kompilator, nie zbiór ręcznych kerneli. Wagi q4f16 są pakowane do `uint32`, a passy kompilatora wtapiają dekwantyzację w matmul ([T1. Grupowa kwantyzacja q4f16 z dekwantyzacją wtopioną w matmul przez kompilator](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)). Harmonogramy kerneli GPU od połowy 2023 roku generują reguły `dlight`: zastąpiły bazę strojenia MetaSchedule i ręczne tablice dispatch, a PR #670 nie zanotował przy tym regresji „on both RTX-4090 with CUDA and M1 Max MacStudio” ([T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)).
- W styczniu 2024 roku do repozytorium weszła seria commitów silnika serwującego `cpp/serve`. Przyniosła continuous batching ([T5. Silnik serwujący z continuous batching i funkcjami modelu dla batcha](#t5-silnik-serwujący-z-continuous-batching-i-funkcjami-modelu-dla-batcha)), paged KV cache tworzony przez pass kompilatora z przenośnymi kernelami TIR ([T3. Paged KV cache w TIR tworzony przez pass kompilatora](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora), [T4. Przenośne kernele paged attention w TIR i ich strojenie pod target](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)) oraz attention dzielone na nowe tokeny i historię, łączone przez LSE ([T18. Attention dzielona na nowe tokeny i historię, łączona przez LSE](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)). W ciągu kolejnych miesięcy doszły chunked prefill i hybrid prefill ([T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji), [T13. Hybrid prefill: tokeny decode doklejane do batcha prefill](#t13-hybrid-prefill-tokeny-decode-doklejane-do-batcha-prefill)), prefix cache ([T12. Prefix cache na stronicowanym radix tree](#t12-prefix-cache-na-stronicowanym-radix-tree)), sampler na GPU ([T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)) i trzy rodzaje speculative decoding ([T11. Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym), [T33. EAGLE i Medusa jako drafterzy](#t33-eagle-i-medusa-jako-drafterzy), [T34. Tree attention oraz drzewiasty drafting i weryfikacja](#t34-tree-attention-oraz-drzewiasty-drafting-i-weryfikacja)).
- Pomiarów w historii jest mało: większość PR-ów nie podaje liczb. Do wyjątków należą offload attention i RMSNorm do CUTLASS na RTX 4080 („12-15 tok / s improvement”, [T44. Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite)), ROCm na 7900 XTX („prefill: 507.3 tok/s, decode: 92.0 tok/s”, [T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode)), ręczne kernele Adreno („Prefille: 30 toks/sec Decode  : 11 toks/sec” na Snapdragon Gen 2, [T53. Ręcznie planowane kernele dequantize i matmul dla Adreno](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno)) i jump-forward decoding (132,29 → 182,59 tokenów decode na sekundę na RTX 3080, [T64. Jump-forward decoding przy wyjściu ograniczonym gramatyką](#t64-jump-forward-decoding-przy-wyjściu-ograniczonym-gramatyką)).
- Od sierpnia 2024 roku kernele attention, `PagedKVCache` i `RNNState` są w submodule TVM (#2857). Lata 2025–2026 w tym repozytorium to głównie adaptacje do zmian API TVM i nowe modele. Z wydajnością wiążą się w tym okresie m.in. FP8 z blokowymi skalami ([T48. FP8 z blokowymi skalami 128 × 128 dla DeepSeek-v3, Qwen3 i Ministral 3](#t48-fp8-z-blokowymi-skalami-128--128-dla-deepseek-v3-qwen3-i-ministral-3)), MLA dla DeepSeek ([T32. MLA w DeepSeek: absorpcja wag, skompresowany KV i osobne ścieżki prefill i decode](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode)), backend CPU ([T51. Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)), sampler na Metal i WebGPU ([T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)) oraz Qwen3.5 ([T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).
- Dla unpolar MLC LLM daje niewiele gotowego kodu: żadna technika nie dostała oceny „wysoka”, 13 dostało „częściowa”. Na iOS MLC liczy na GPU przez Metal, a backend CPU ma harmonogram tylko dla GEMV ([T51. Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)). Qwen3.5, czyli ta sama architektura co model unpolar, liczy Gated DeltaNet token po tokenie w fp32, tak samo jak op CPU w llama.cpp b12110, więc dla karty O08 nie ma tu szybszej formy prefillu ([T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)). Najbardziej konkretny trop daje porównanie z tą hybrydą. Stan rekurencyjny w wymiarach MLC to 20,20 MB na sekwencję, a dwie sekwencje dają dokładnie 40,4 MB z ledgera iOS (Interpretacja). MLC kopiuje stan tylko wtedy, gdy kontynuacji jest więcej niż jedna, a iOS zadaje najwyżej jedno pytanie na element, więc druga sekwencja może być zbędna ([T30. Fork sekwencji: wspólne strony prefiksu, kopia jednej strony i generacja wielu odpowiedzi](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi)). Pozostałe tropy to idee pamięciowe i fuzje: rozmiar chunka prefillu jako budżet pamięci aktywacji ([T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)), rezerwacja logitów tylko dla wierszy wyjściowych ([T6. Batchowany prefill ragged z logitami tylko na wskazanych pozycjach](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach), [T8. Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych)) oraz fuzje Add + RMSNorm i projekcji ([T16. Fuzja dodawania residuala z RMSNorm w jednym kernelu](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu), [T17. Połączone projekcje QKV oraz gate/up w jeden matmul](#t17-połączone-projekcje-qkv-oraz-gateup-w-jeden-matmul)).

## Architektura w skrócie

MLC LLM (licencja Apache-2.0) kompiluje modele językowe na konkretny target za pomocą Apache TVM. Fork TVM `mlc-ai/relax` jest submodułem `3rdparty/tvm`. Model jest zdefiniowany w Pythonie (`python/mlc_llm/model/<arch>/`, API `tvm.relax.frontend.nn`). `mlc_llm convert_weight` kwantyzuje i dzieli wagi na shardy, a `mlc_llm compile` przepuszcza graf przez pipeline `mlc_llm` (`python/mlc_llm/compiler_pass/pipeline.py`). Pipeline ma fazy: dołączenie funkcji pomocniczych (tworzenie KV cache, sampler, softmax z temperaturą), passy na grafie Relax (fuzje dekwantyzacji, `FuseAddRMSNorm`, dispatch do cuBLAS, CUTLASS i FasterTransformer), obniżenie do TIR i fuzję operatorów, harmonogramy `dlight` (na GPU `Matmul`, `GEMV`, `Reduction`, `Fallback`, na CPU tylko `dl.cpu.GEMV`), a na końcu statyczny plan pamięci i bytecode maszyny wirtualnej Relax. Wynikiem jest biblioteka modelu: `.so` na serwer, statyczna biblioteka systemowa (`.tar`) dla iOS i Androida albo `.wasm` dla WebLLM.

Runtime to silnik C++ `MLCEngine` w `cpp/serve`. `ThreadedEngine` uruchamia pętlę kroków na osobnym wątku. Każdy krok to akcja silnika (`engine_actions/`): prefill nowych żądań, batch decode, draft i verify dla speculative decoding, wersje EAGLE i jump-forward. `PagedKVCache` i `RNNState` (stan modeli rekurencyjnych) to obiekty runtime TVM, a ich kernele TIR od #2857 (2024-08-28) też są w TVM. Sampler działa na GPU (CUDA, Vulkan, Metal) albo na CPU. Aplikacje iOS i Android korzystają z silnika przez JSON FFI (`MLCSwift`, `mlc4j`). WebLLM uruchamia te same skompilowane biblioteki w przeglądarce przez WebGPU, ale z runtime w JavaScripcie, poza tym repozytorium.

Targety: CUDA (z FlashInfer, cuBLAS, CUTLASS, CUDA Graphs), ROCm, Metal na macOS i iOS, Vulkan, OpenCL (Android Adreno, Mali), WebGPU, a od lutego 2025 roku CPU (`llvm`). Hot path: prefill to GEMM z wtopioną dekwantyzacją i attention ragged + paged łączone przez LSE (albo FlashInfer na CUDA). Decode to GEMV z dekwantyzacją w rejestrach, batch decode attention i sampling, a na hoście pętla akcji silnika.

Historia ma trzy okresy. Do marca 2024 roku działał stary flow: `mlc_llm/` z `build.py`, `relax_model/`, `transform/`, ręcznymi tablicami dispatch i runtime `cpp/llm_chat.cc` (ChatModule) dla jednej sekwencji. Usunęły go [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) (2024-03-11) i [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) (2024-05-27). Od października 2023 roku powstawał flow SLM (`python/mlc_chat`, potem `python/mlc_llm`), a od stycznia 2024 roku silnik `cpp/serve`. Od sierpnia 2024 roku kod kerneli KV i attention żyje w TVM, a commitów jest coraz mniej: 1407 do czerwca 2024 roku, 205 w drugiej połowie 2024 roku, 128 w 2025 i 94 w 2026.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Grupowa kwantyzacja q4f16 z dekwantyzacją wtopioną w matmul przez kompilator](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator) | częściowa | Zasada karty O07: wagi rozpakowywane w rejestrach zamiast bufora F32 Accelerate 26,9 MB; MLC liczy jednak w float, ma tylko formaty 4-bit i 3-bit i nie planuje GEMM na CPU, więc przenosi się sam pomysł. |
| [T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli) | brak | Dlight generuje harmonogramy kerneli GPU w TVM, na CPU tylko dla GEMV; unpolar liczy ręcznie pisanymi kernelami ggml na CPU, bez kompilatora, do którego dałoby się przenieść te reguły. |
| [T3. Paged KV cache w TIR tworzony przez pass kompilatora](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora) | brak | Strony dzielą KV między wiele sekwencji o różnej długości; unpolar ma jeden element naraz, stałe n_ctx i KV tylko w 6 warstwach attention (12,6 MB w ledgerze iOS). |
| [T4. Przenośne kernele paged attention w TIR i ich strojenie pod target](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target) | brak | To kernele GPU w TIR, a iOS liczy na CPU; zmierzone zyski dotyczą decode i Adreno, a na Macu 6 z 24 warstw attention liczą własne kernele FA backendu Metal llama.cpp. |
| [T5. Silnik serwujący z continuous batching i funkcjami modelu dla batcha](#t5-silnik-serwujący-z-continuous-batching-i-funkcjami-modelu-dla-batcha) | brak | unpolar liczy jeden element naraz, z jedną sekwencją na llama_decode i bez decode; nawet aplikacja iOS MLC ustawia tryb interactive, czyli max_num_sequence = 1. |
| [T6. Batchowany prefill ragged z logitami tylko na wskazanych pozycjach](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach) | częściowa | Pakowanie wielu sekwencji jest wykluczone, a b12110 już wycina wiersze wyjściowe; zostaje rezerwacja logitów n_outputs_max = 1 (10,24 MB przy n_ubatch 64), krok znany z analizy ExecuTorch. |
| [T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji) | częściowa | Odpowiednikiem jest n_ubatch, który unpolar już ustawia (64: 11,1 MB marginesu, 128: 2,32 MB i szybciej); MLC nie dodaje mechanizmu, otwarty krok to karta O10. |
| [T8. Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych) | częściowa | llama.cpp też rezerwuje bufor obliczeń raz na najgorszy graf; przenosi się dobór granic, a luźna jest granica logitów: n_outputs_max 0 rezerwuje cały ubatch (10,24 MB przy n_ubatch 64). |
| [T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu) | brak | Unpolar nie próbkuje tokenów, tylko liczy softmax po kilku logitach kodów opcji, a GPU jest na iOS zabronione; sampler GPU MLC działa tylko na CUDA, Vulkan i Metal. |
| [T10. FlashInfer jako kernele attention i KV cache na CUDA](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda) | brak | FlashInfer to kernele CUDA dla sm80 i nowszych; unpolar liczy na CPU iPhone'a i na GPU Apple przez Metal, bez GPU NVIDIA. |
| [T11. Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym) | brak | Unpolar niczego nie generuje, a MLC od PR 3579 sam odrzuca speculative decoding dla hybryd ze stanem rekurencyjnym, czyli dla architektury Qwen3.5 używanej przez unpolar. |
| [T12. Prefix cache na stronicowanym radix tree](#t12-prefix-cache-na-stronicowanym-radix-tree) | brak | MLC sam wyłącza radix prefix cache dla hybryd jak qwen35, bo stanu rekurencyjnego nie da się cofnąć do dowolnej pozycji; jedyny wspólny prefiks unpolar to stałe 37 tokenów. |
| [T13. Hybrid prefill: tokeny decode doklejane do batcha prefill](#t13-hybrid-prefill-tokeny-decode-doklejane-do-batcha-prefill) | brak | Technika przyspiesza decode trwających żądań w czasie cudzego prefillu, a unpolar nie generuje żadnego tokenu i liczy jedno żądanie naraz. |
| [T14. CUDA Graphs dla decode i weryfikacji z symbolicznym przechwytywaniem](#t14-cuda-graphs-dla-decode-i-weryfikacji-z-symbolicznym-przechwytywaniem) | brak | CUDA Graphs w MLC działają tylko na targecie cuda i nagrywają funkcje decode i verify; unpolar nie ma GPU NVIDIA i nie generuje tokenów. |
| [T15. Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache) | brak | Llama.cpp b12110 już obraca K raz przed zapisem do cache, a w qwen35 RoPE działa tylko w 6 z 24 warstw; fuzja oszczędziłaby ok. 12 MB ruchu pamięci na element, czego nie widać w czasie. |
| [T16. Fuzja dodawania residuala z RMSNorm w jednym kernelu](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu) | częściowa | Ggml CPU scala tylko RMS_NORM + MUL; dodanie residuala do tej fuzji to mała łatka w 48 miejscach przebiegu qwen35, ale tensor ubatcha ma 0,26 MB, więc zysk trzeba najpierw wykazać profilem. |
| [T17. Połączone projekcje QKV oraz gate/up w jeden matmul](#t17-połączone-projekcje-qkv-oraz-gateup-w-jeden-matmul) | częściowa | Mniej mnożeń na warstwę bez repackingu, ale gate i up w qwen35 b12110 ładuje się tylko osobno, a przy BLAS-ie większa scalona macierz powiększa bufor F32 Accelerate; ma sens razem z kartą O07. |
| [T18. Attention dzielona na nowe tokeny i historię, łączona przez LSE](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse) | brak | llama.cpp trzyma KV w ciągłym tensorze, a pytanie czyta komórki elementu w jednym FA; podział z LSE nie zmniejsza pracy, tylko dodaje bufor LSE i scalanie. |
| [T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet) | częściowa | Ten sam model qwen35, ale rekurencja GDN w MLC idzie token po tokenie w fp32 jak operator CPU w b12110, więc prefill nic nie zyskuje (O08); zostaje stan conv w F16 (O11, najwyżej 1,33 MB). |
| [T20. Prefill modeli rekurencyjnych: projekcje jako GEMM i jedna sekwencyjna rekurencja w kernelu](#t20-prefill-modeli-rekurencyjnych-projekcje-jako-gemm-i-jedna-sekwencyjna-rekurencja-w-kernelu) | brak | b12110 już liczy projekcje na cały ubatch i GDN jednym opem token po tokenie; kernel GDN w MLC jest tak samo szeregowy, a formy chunked z karty O08 MLC nie ma. |
| [T21. Osobne funkcje prefill i decode dla jednej sekwencji](#t21-osobne-funkcje-prefill-i-decode-dla-jednej-sekwencji) | brak | llama.cpp buduje graf przy każdym wywołaniu z rzeczywistymi kształtami, więc nie ma ogólnej wersji do zastąpienia, a MLC dla hybrydy Qwen3.5 i tak tej ścieżki nie używa. |
| [T22. GEMM dla małych batchy kierowany do harmonogramu w stylu GEMV](#t22-gemm-dla-małych-batchy-kierowany-do-harmonogramu-w-stylu-gemv) | brak | Pass dotyczy GEMM-ów z 2 do 8 wierszy, czyli decode kilku sekwencji na GPU, i na CPU nic nie robi; llama.cpp już wybiera ścieżkę mnożenia według liczby wierszy. |
| [T23. Dwuetapowy softmax z temperaturą dla dużych słowników](#t23-dwuetapowy-softmax-z-temperaturą-dla-dużych-słowników) | brak | Unpolar liczy softmax w float32 tylko po kilku logitach kodów opcji na ostatniej pozycji, więc nie ma dużego słownika do rozłożenia na bloki GPU. |
| [T24. Przetwarzanie logitów na urządzeniu: bias, kary i maska gramatyki](#t24-przetwarzanie-logitów-na-urządzeniu-bias-kary-i-maska-gramatyki) | brak | Unpolar nie stosuje biasu, kar ani gramatyki; softmax po samych kodach opcji daje to samo co maska bitowa, bez przechodzenia po 40 000 tokenach słownika. |
| [T25. Mniejszy narzut CPU w pętli silnika: zapamiętane uchwyty funkcji i odroczone obliczenia](#t25-mniejszy-narzut-cpu-w-pętli-silnika-zapamiętane-uchwyty-funkcji-i-odroczone-obliczenia) | brak | Usunięte koszty należą do serwera wielu żądań (wyszukiwanie funkcji po nazwie, listy żądań, prefix cache), a unpolar woła llama_decode kilka razy na element. |
| [T26. Mniej synchronizacji urządzenia: bez zbędnych barier, osobny copy stream i pinned memory](#t26-mniej-synchronizacji-urządzenia-bez-zbędnych-barier-osobny-copy-stream-i-pinned-memory) | brak | Na iOS llama.cpp liczy tylko na CPU, bez streamów i kopii na urządzenie; copy stream i pinned memory działają w MLC tylko na CUDA i ROCm. |
| [T27. Wątki hosta: pula TVM zamiast OpenMP, limit współbieżności i wątek pętli silnika](#t27-wątki-hosta-pula-tvm-zamiast-openmp-limit-współbieżności-i-wątek-pętli-silnika) | częściowa | Trwała pula to karta O05, a llama.cpp ma ją jako ggml_threadpool; MLC dokłada lekcje: limit z liczby sekwencji dawał 1 wątek przy batchu 1, a pętla silnika na iOS ma QoS userInteractive. |
| [T28. Pass ScatterTupleGetItem skracający ścieżkę CPU w maszynie wirtualnej](#t28-pass-scattertuplegetitem-skracający-ścieżkę-cpu-w-maszynie-wirtualnej) | brak | Pass ukrywa pracę interpretera Relax VM za asynchronicznymi kernelami GPU; llama.cpp nie ma takiej VM, a na CPU iPhone'a kernele biegną synchronicznie. |
| [T29. Pojemność KV cache liczona z pamięci urządzenia i limit 32768 tokenów na Metal](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal) | brak | unpolar ma stałe n_ctx i mierzy pik phys_footprint zamiast wyliczać KV z wolnej pamięci; limit Metal 32768 tokenów leży daleko nad n_ctx 2 048 na Macu. |
| [T30. Fork sekwencji: wspólne strony prefiksu, kopia jednej strony i generacja wielu odpowiedzi](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi) | częściowa | unpolar już robi ten fork (llama_memory_seq_cp po prefillu elementu); MLC forkuje tylko przy kilku kontynuacjach, więc przy jednym pytaniu na iOS warto zmierzyć wariant bez kopii z n_seq_max 1. |
| [T31. Sliding window: bufor kołowy z attention sinks, okno stronicowane i okno per warstwa](#t31-sliding-window-bufor-kołowy-z-attention-sinks-okno-stronicowane-i-okno-per-warstwa) | brak | qwen35 nie ma sliding window: 6 warstw pełnej attention z KV 12,6 MB i 18 warstw Gated DeltaNet ze stałym stanem; okno zmieniłoby wynik modelu. |
| [T32. MLA w DeepSeek: absorpcja wag, skompresowany KV i osobne ścieżki prefill i decode](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode) | brak | Warstwy attention qwen35 to zwykłe GQA bez latentnego KV, a absorpcja wag pomaga głównie w decode, którego unpolar nie używa. |
| [T33. EAGLE i Medusa jako drafterzy](#t33-eagle-i-medusa-jako-drafterzy) | brak | Unpolar niczego nie generuje, a drafter EAGLE i głowy Medusy to nowe wytrenowane wagi obok modelu, których reguła modeli basal w Q8_0 nie dopuszcza. |
| [T34. Tree attention oraz drzewiasty drafting i weryfikacja](#t34-tree-attention-oraz-drzewiasty-drafting-i-weryfikacja) | brak | Unpolar niczego nie generuje; pytań nie da się liczyć jako gałęzi drzewa, bo warstwy Gated DeltaNet potrzebują osobnego stanu na gałąź, a dozwolona jest jedna sekwencja na llama_decode. |
| [T35. Tensor parallelism na Disco z NCCL i RCCL oraz broadcast token ids](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids) | brak | Tensor parallelism dzieli warstwy między kilka GPU CUDA lub ROCm, a Qwen3.5 w MLC odmawia podziału; unpolar liczy na jednym urządzeniu. |
| [T36. Własne kernele all-reduce na pamięci IPC: one-shot, two-shot i AUTO](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto) | brak | Kernele all-reduce na pamięci IPC działają tylko na CUDA między GPU jednego węzła; w jednourządzeniowym grafie unpolar nie ma kolektywów. |
| [T37. Dodawanie residuala wliczone do all-reduce](#t37-dodawanie-residuala-wliczone-do-all-reduce) | brak | Fuzja residuala z all-reduce istnieje tylko w buildach z tensor parallelism; unpolar nie ma all-reduce, a pokrewną fuzję add z RMSNorm oceniono osobno. |
| [T38. Sharding wag przy ładowaniu funkcjami shard i wagi podzielone z góry](#t38-sharding-wag-przy-ładowaniu-funkcjami-shard-i-wagi-podzielone-z-góry) | brak | Sharding wag rozdziela je między workery Disco na kilku GPU; unpolar mapuje jeden plik GGUF na jedno urządzenie bez przekształcania wag. |
| [T39. Pipeline parallelism na grupach workerów Disco](#t39-pipeline-parallelism-na-grupach-workerów-disco) | brak | Pipeline parallelism bez micro-batchy daje pojemność dla modeli większych niż jeden węzeł; pico-t (575,6 MB) mieści się na jednym urządzeniu. |
| [T40. MicroServing: rozdzielenie prefill i decode z transferem KV](#t40-microserving-rozdzielenie-prefill-i-decode-z-transferem-kv) | brak | Router HTTP rozdziela prefill i decode między serwery CUDA połączone NVSHMEM; unpolar nic nie generuje i liczy lokalnie, jeden element naraz. |
| [T41. Formaty 8-bit q8f16_1 i q8f32 z dekwantyzacją w rejestrach, później usunięte](#t41-formaty-8-bit-q8f16_1-i-q8f32-z-dekwantyzacją-w-rejestrach-później-usunięte) | częściowa | q8f16_1 ma budżet Q8_0 (8,5 bita) i dekwantyzuje wagi w rejestrach matmula bez bufora F32 (26,9 MB scratch na iOS), ale MLC nie miał harmonogramu CPU ani pomiaru, a format usunął w 2024-03 |
| [T42. GEMM FasterTransformer z wagami int4 i int8 oraz fuzją epilogu](#t42-gemm-fastertransformer-z-wagami-int4-i-int8-oraz-fuzją-epilogu) | brak | Kernel CutlassFpAIntB działa tylko na CUDA, przestawia wagi pod architekturę SM (repacking), a w HEAD zostało tylko int4, poniżej Q8_0 |
| [T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode) | brak | cuBLAS i hipBLAS to tylko CUDA i ROCm, a b12110 ma już ten sam podział: ggml-blas bierze mnożenia od 32 wierszy, a jeden wiersz zostaje na CPU |
| [T44. Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite) | brak | Kernele CUTLASS i Flash Attention działają tylko na CUDA, a mechanizm zniknął z HEAD razem ze starym flow w 2024-03 |
| [T45. Import gotowych checkpointów int4: AutoGPTQ i AWQ z zero-pointami](#t45-import-gotowych-checkpointów-int4-autogptq-i-awq-z-zero-pointami) | brak | Checkpointy AutoGPTQ i AWQ są 4-bitowe (ok. 4,16 bita na wagę), poniżej Q8_0, z kalibracją poza silnikiem, a unpolar dopuszcza tylko Q8_0 |
| [T46. Skwantyzowana wspólna tablica embeddingu jako lm_head i format q4f16_2](#t46-skwantyzowana-wspólna-tablica-embeddingu-jako-lm_head-i-format-q4f16_2) | brak | llama.cpp już czyta jedną zmapowaną tablicę Q8_0 dla embeddingu i LM head; oszczędność MLC wymaga 4 bitów, a 14,7 MB vocabulary to struktury tokenizera |
| [T47. FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8) | brak | Iloczyny fp8 × fp8 liczą tylko cuBLAS i CUTLASS na CUDA, a e4m3 z jedną skalą na tensor i aktywacjami w fp8 to inny format niż Q8_0 |
| [T48. FP8 z blokowymi skalami 128 × 128 dla DeepSeek-v3, Qwen3 i Ministral 3](#t48-fp8-z-blokowymi-skalami-128--128-dla-deepseek-v3-qwen3-i-ministral-3) | brak | Kernele Triton i CUTLASS działają tylko na CUDA, a e4m3 z blokami 128 × 128 i aktywacjami w fp8 to inny format niż Q8_0 |
| [T49. MoE: grupowanie tokenów po ekspertach i grouped GEMM](#t49-moe-grupowanie-tokenów-po-ekspertach-i-grouped-gemm) | brak | Model unpolar nie ma ekspertów (Qwen3.5 ma jeden gęsty MLP na warstwę), więc grupowanie tokenów po ekspertach nie ma zastosowania |
| [T50. Bramka MoE: top-k i softmax w jednym kernelu generowanym meta-programowaniem TIR](#t50-bramka-moe-top-k-i-softmax-w-jednym-kernelu-generowanym-meta-programowaniem-tir) | brak | Router MoE nie istnieje w gęstym qwen35, a kernel top-k jest dodatkowo wiązany do wątków GPU |
| [T51. Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm) | brak | Backend llvm w MLC planuje tylko GEMV dla decode, GEMM prefillu i normy zostają w domyślnym obniżeniu TVM, a kernel Gated DeltaNet działa tylko na GPU; nie ma kerneli ARM do przeniesienia. |
| [T52. Akumulacja w float32 w attention i projekcjach Qwen3.5 zamiast fp16](#t52-akumulacja-w-float32-w-attention-i-projekcjach-qwen35-zamiast-fp16) | częściowa | Na iPhonie ggml liczy już w F32; pożytek tylko dla bramki 0,01 buildu Metal na Macu, gdzie macOS i iOS różnią się już o 9,675e-03; MLC nie podaje pomiarów. |
| [T53. Ręcznie planowane kernele dequantize i matmul dla Adreno](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno) | brak | Kernele pisano pod GPU Adreno przez OpenCL i wagi 4-bit poniżej Q8_0, w HEAD nie ma ich od 2024-03-11, a skalę grupy mnożoną raz na blok ggml już ma w iloczynie Q8_0. |
| [T54. Bufory OpenCL z host pointerem na Androidzie](#t54-bufory-opencl-z-host-pointerem-na-androidzie) | brak | iPhone liczy na CPU bez kopii host-urządzenie, a backend Metal w llama.cpp b12110 już owija zmapowane wagi buforem newBufferWithBytesNoCopy w pamięci współdzielonej. |
| [T55. OpenCL: kompilacja wszystkich programów kerneli przy ładowaniu](#t55-opencl-kompilacja-wszystkich-programów-kerneli-przy-ładowaniu) | częściowa | Na iPhonie nie ma czego kompilować; na Macu b12110 tworzy pipeline'y Metal leniwie przy pierwszym użyciu, więc rozgrzewka przy ładowaniu może skrócić pierwszy element (O13), bez pomiaru. |
| [T56. WebGPU: redukcje przez subgroup shuffle](#t56-webgpu-redukcje-przez-subgroup-shuffle) | brak | Inferencja WebGPU w rozszerzeniu jest odrzucona dla R1, a kernele Metal w llama.cpp już redukują przez operacje simdgroup simd_sum i simd_max. |
| [T57. Mniejsza binarka na Androidzie](#t57-mniejsza-binarka-na-androidzie) | brak | PR mierzy rozmiar aplikacji na Androidzie, a nie pamięć procesu; główną lekcję unpolar już stosuje, bo build iOS ma GGML_METAL=OFF wobec 74–76 MB za samo linkowanie Metal. |
| [T58. Bufory runtime prealokowane w maksymalnym kształcie i używane przez widoki](#t58-bufory-runtime-prealokowane-w-maksymalnym-kształcie-i-używane-przez-widoki) | brak | To małe bufory do kopii host–GPU, batcha sekwencji i Disco; llama.cpp i tak rezerwuje graf i bufor obliczeń raz, dla najgorszego ubatcha. |
| [T59. KV cache liczony z głów KV (GQA, MQA) i prealokowany na pełną długość](#t59-kv-cache-liczony-z-głów-kv-gqa-mqa-i-prealokowany-na-pełną-długość) | brak | llama.cpp b12110 już liczy KV z głów KV i alokuje go raz na n_ctx; w ledgerze iOS to 12,6 MB dla 6 warstw attention. |
| [T60. Prefill system promptu zaraz po załadowaniu modelu](#t60-prefill-system-promptu-zaraz-po-załadowaniu-modelu) | częściowa | Każdy prompt zaczyna się od tych samych 37 tokenów (ok. 154–161 ms na iPhonie), ale stały stan prefiksu to zapisany stan sekwencji zakazany na iOS (PERF-08); na Macu dozwolone. |
| [T61. Sampling na CPU dla batcha: jedna kopia z urządzenia i wątek na sekwencję](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję) | brak | Unpolar nie próbkuje i liczy jedną sekwencję naraz, a sampler CPU MLC zrównolegla tylko po sekwencjach; na iOS llama.cpp liczy na CPU, więc kopii z urządzenia nie ma. |
| [T62. Top-p przez wyszukiwanie pivota zamiast sortowania](#t62-top-p-przez-wyszukiwanie-pivota-zamiast-sortowania) | brak | Unpolar nie stosuje top-p: softmax obejmuje kilka logitów kodów opcji, więc nie ma czego obcinać ani sortować, a kernel wymaga bloków wątków GPU. |
| [T63. Maska tokenów gramatyki liczona z góry dla stanów, później XGrammar](#t63-maska-tokenów-gramatyki-liczona-z-góry-dla-stanów-później-xgrammar) | brak | Unpolar nie generuje tekstu; dozwolone odpowiedzi to stały zbiór kilku kodów opcji, których logity czyta wprost z ostatniej pozycji, więc maska gramatyki nic nie daje. |
| [T64. Jump-forward decoding przy wyjściu ograniczonym gramatyką](#t64-jump-forward-decoding-przy-wyjściu-ograniczonym-gramatyką) | brak | Unpolar nie ma kroków decode do pominięcia: szablon, element i pytanie są znane z góry i trafiają do modelu jako prefill, a jump-forward zamienia wymuszony decode właśnie w prefill. |
| [T65. Wyszukiwanie stop stringów algorytmem KMP](#t65-wyszukiwanie-stop-stringów-algorytmem-kmp) | brak | unpolar niczego nie generuje i nie ma stop stringów; czyta logity kodów opcji na ostatniej pozycji pytania. |
| [T66. Presety optymalizacji O0–O3 włączane zależnie od targetu](#t66-presety-optymalizacji-o0o3-włączane-zależnie-od-targetu) | brak | Presety O0 do O3 przełączają tylko mechanizmy CUDA i ROCm, więc na Metalu i CPU dają te same kernele. |
| [T67. Narzędzia pomiarowe: benchmarki, EventTraceRecorder, NVTX i dump PrimFunc](#t67-narzędzia-pomiarowe-benchmarki-eventtracerecorder-nvtx-i-dump-primfunc) | brak | To narzędzia pomiaru, nie optymalizacje; benchmarki MLC mierzą po rozgrzewce tokeny na sekundę, a unpolar ms na element w trzech świeżych procesach. |

## Oś czasu optymalizacji

Commitów związanych z wydajnością przybywało do połowy 2024 roku, potem ich liczba gwałtownie spadła: 20 w pierwszej połowie 2023 roku, 74 w drugiej, 150 w pierwszej połowie 2024, 36 w drugiej, 18 w pierwszej połowie 2025 i 9 od lipca 2025 do 21 listopada 2026. Część spadku wynika z przeniesienia kerneli KV i attention do TVM ([`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857), 2024-08-28), którego dalsza historia nie jest częścią tego repozytorium.

- **2023-04 – 2023-06: kernele z bazy strojenia i pierwsze telefony.** Pierwszy commit [`cea09f2f5651`](https://github.com/mlc-ai/mlc-llm/commit/cea09f2f5651fab837109505cb9869ecf6a92b2a) (2023-04-28) przepuszczał każdy kernel GPU przez bazę strojenia MetaSchedule i ręczną tablicę dispatch strojoną na M1 ([T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)). Dalej przyszły: statyczna pamięć urządzenia ([`486d5b0b8e03`](https://github.com/mlc-ai/mlc-llm/commit/486d5b0b8e033b620559bdf91d4636fe4ae42b3c), [#21](https://github.com/mlc-ai/mlc-llm/pull/21), [T58. Bufory runtime prealokowane w maksymalnym kształcie i używane przez widoki](#t58-bufory-runtime-prealokowane-w-maksymalnym-kształcie-i-używane-przez-widoki)), pass przenoszący globalne bufory kerneli do planu pamięci ([`4ebfba9394ea`](https://github.com/mlc-ai/mlc-llm/commit/4ebfba9394ea3ac9facc1d31477afee3e98cf0c8), [#184](https://github.com/mlc-ai/mlc-llm/pull/184), [T8. Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych)), Android z ręcznymi kernelami Adreno ([`460884f81c0f`](https://github.com/mlc-ai/mlc-llm/commit/460884f81c0f21cc6dcdd913d54f3c24455427a2), [#106](https://github.com/mlc-ai/mlc-llm/pull/106), [T53. Ręcznie planowane kernele dequantize i matmul dla Adreno](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno)), KV cache prealokowany na pełną długość ([`a181bd5ac07c`](https://github.com/mlc-ai/mlc-llm/commit/a181bd5ac07c85ed794c074facfe8f4ac6afac44), [#179](https://github.com/mlc-ai/mlc-llm/pull/179), [T59. KV cache liczony z głów KV (GQA, MQA) i prealokowany na pełną długość](#t59-kv-cache-liczony-z-głów-kv-gqa-mqa-i-prealokowany-na-pełną-długość)) i prefill system promptu zaraz po załadowaniu ([`46b1be379912`](https://github.com/mlc-ai/mlc-llm/commit/46b1be3799127c1e211670a076d3b5dcba5b4f98), [#298](https://github.com/mlc-ai/mlc-llm/pull/298), [T60. Prefill system promptu zaraz po załadowaniu modelu](#t60-prefill-system-promptu-zaraz-po-załadowaniu-modelu)). Pod koniec okresu weszły ParamManager i nowy framework kwantyzacji ([`1283cbfedab5`](https://github.com/mlc-ai/mlc-llm/commit/1283cbfedab56ee4dc10eef9f9dc8de461abc500), [#477](https://github.com/mlc-ai/mlc-llm/pull/477)) oraz `q4f16_1` z fuzją dekwantyzacji ([`3f29772ecdc4`](https://github.com/mlc-ai/mlc-llm/commit/3f29772ecdc459bbe1e5da0e364b2aaf74034123), [#484](https://github.com/mlc-ai/mlc-llm/pull/484), [T1. Grupowa kwantyzacja q4f16 z dekwantyzacją wtopioną w matmul przez kompilator](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)).
- **2023-07 – 2023-09: dlight i biblioteki CUDA.** Reguły `dlight` zastąpiły ręczny dispatch i bazę MetaSchedule ([`8f638e05a9ce`](https://github.com/mlc-ai/mlc-llm/commit/8f638e05a9ce0ce95d4836860aadfe82dc0eb6a0), [`651706c86baa`](https://github.com/mlc-ai/mlc-llm/commit/651706c86baab3a43040ed83bb14351677a33da5), [`da7fe570a8bb`](https://github.com/mlc-ai/mlc-llm/commit/da7fe570a8bb1b2e9ad5665606e6bace9ec1dfab), [`502f6808b807`](https://github.com/mlc-ai/mlc-llm/commit/502f6808b8073b87e561817a5a80b50810ab47be), [T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)). Na CUDA przyszedł offload do CUTLASS ([`41172de16d62`](https://github.com/mlc-ai/mlc-llm/commit/41172de16d62a396a190fbe359d380d1e69ff765), [#651](https://github.com/mlc-ai/mlc-llm/pull/651), [T44. Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite)), FasterTransformer ([`ac39027f8d15`](https://github.com/mlc-ai/mlc-llm/commit/ac39027f8d15741f598fb42bd17f8a0e03c40295), [#661](https://github.com/mlc-ai/mlc-llm/pull/661), [T42. GEMM FasterTransformer z wagami int4 i int8 oraz fuzją epilogu](#t42-gemm-fastertransformer-z-wagami-int4-i-int8-oraz-fuzją-epilogu)), cuBLAS ([`5b3fa3134d0a`](https://github.com/mlc-ai/mlc-llm/commit/5b3fa3134d0a6be8d4a3f50306d46847201e778d), [#695](https://github.com/mlc-ai/mlc-llm/pull/695), [T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode)) i CUDA Graph dla dekodera ([`66135d63eddd`](https://github.com/mlc-ai/mlc-llm/commit/66135d63eddd35c5b02bad86415a48e5c116b894), [#653](https://github.com/mlc-ai/mlc-llm/pull/653), [T14. CUDA Graphs dla decode i weryfikacji z symbolicznym przechwytywaniem](#t14-cuda-graphs-dla-decode-i-weryfikacji-z-symbolicznym-przechwytywaniem)). Do tego fuzje QKV ([`69111ef78895`](https://github.com/mlc-ai/mlc-llm/commit/69111ef78895f140e9dbd87adeceac703a71c77d), [#559](https://github.com/mlc-ai/mlc-llm/pull/559), [T17. Połączone projekcje QKV oraz gate/up w jeden matmul](#t17-połączone-projekcje-qkv-oraz-gateup-w-jeden-matmul)) i split + rotary ([`113bf7c97410`](https://github.com/mlc-ai/mlc-llm/commit/113bf7c97410b422bf2b0bb52887156a50f26390), [#654](https://github.com/mlc-ai/mlc-llm/pull/654), [T15. Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)), backend ROCm ([`ac8fa45030c0`](https://github.com/mlc-ai/mlc-llm/commit/ac8fa45030c0d65dbff1f132773662571d5879c5), [#652](https://github.com/mlc-ai/mlc-llm/pull/652)), równoległy prefill RWKV ([`0fb027f78b4f`](https://github.com/mlc-ai/mlc-llm/commit/0fb027f78b4f138c54988381e734e8263e300a99), [#615](https://github.com/mlc-ai/mlc-llm/pull/615), [T20. Prefill modeli rekurencyjnych: projekcje jako GEMM i jedna sekwencyjna rekurencja w kernelu](#t20-prefill-modeli-rekurencyjnych-projekcje-jako-gemm-i-jedna-sekwencyjna-rekurencja-w-kernelu)) i tensor parallelism ([`5c15ad9cc7a1`](https://github.com/mlc-ai/mlc-llm/commit/5c15ad9cc7a17f7d37e2557f8ef5a4c002290cb5), [#867](https://github.com/mlc-ai/mlc-llm/pull/867), [T35. Tensor parallelism na Disco z NCCL i RCCL oraz broadcast token ids](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)).
- **2023-10 – 2023-12: batching w starym flow i początek flow SLM.** Presety optymalizacji O0–O3 ([`a4279e37319b`](https://github.com/mlc-ai/mlc-llm/commit/a4279e37319b9a3a0a670754a6800a2c02fe9de7), [#1123](https://github.com/mlc-ai/mlc-llm/pull/1123)) i pipeline `mlc_llm` we flow SLM ([`0a253741dbd6`](https://github.com/mlc-ai/mlc-llm/commit/0a253741dbd647660acbe95b152263fc7025ac28), [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150), [T66. Presety optymalizacji O0–O3 włączane zależnie od targetu](#t66-presety-optymalizacji-o0o3-włączane-zależnie-od-targetu)), batching i paged attention z vLLM ([`d8541050cb42`](https://github.com/mlc-ai/mlc-llm/commit/d8541050cb42c1c026265c878c94193057876a4d), [`fee2cb543459`](https://github.com/mlc-ai/mlc-llm/commit/fee2cb543459aaa65b95e50fcc6c0a3d70a74419), [T3. Paged KV cache w TIR tworzony przez pass kompilatora](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)), chunked prefill dla wszystkich modeli ([`b4ba7ca9a337`](https://github.com/mlc-ai/mlc-llm/commit/b4ba7ca9a337f64838083fd64fdc7ff52fd0a6de), [#1280](https://github.com/mlc-ai/mlc-llm/pull/1280), [T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)), sliding window i attention sinks dla Mistrala ([`6ae02dd0746e`](https://github.com/mlc-ai/mlc-llm/commit/6ae02dd0746e51184a4c5041dcca91ea9183c6aa), [`02f1fdf56aa8`](https://github.com/mlc-ai/mlc-llm/commit/02f1fdf56aa8f323956a3bfe370d9dbfd0960675), [T31. Sliding window: bufor kołowy z attention sinks, okno stronicowane i okno per warstwa](#t31-sliding-window-bufor-kołowy-z-attention-sinks-okno-stronicowane-i-okno-per-warstwa)), AWQ ([`4042626997c4`](https://github.com/mlc-ai/mlc-llm/commit/4042626997c44c486f550b611d8bb904a637e7e3), [T45. Import gotowych checkpointów int4: AutoGPTQ i AWQ z zero-pointami](#t45-import-gotowych-checkpointów-int4-autogptq-i-awq-z-zero-pointami)), FlashInfer ([`d406c175d2f9`](https://github.com/mlc-ai/mlc-llm/commit/d406c175d2f9164a08450a4a3eafbda061f30393), [#1415](https://github.com/mlc-ai/mlc-llm/pull/1415), [T10. FlashInfer jako kernele attention i KV cache na CUDA](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)) i kernel fused RoPE w TIR ([`cd84bed571b5`](https://github.com/mlc-ai/mlc-llm/commit/cd84bed571b583728fbf018bdd76d967e547ea49), [#1493](https://github.com/mlc-ai/mlc-llm/pull/1493), [T15. Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)).
- **2024-01 – 2024-03: silnik serwujący.** 12 stycznia 2024 roku weszła seria commitów `cpp/serve`: silnik z continuous batching ([`dfcc5b20d61f`](https://github.com/mlc-ai/mlc-llm/commit/dfcc5b20d61f3117ac3ac683c56f1000a75db9e1), [T5. Silnik serwujący z continuous batching i funkcjami modelu dla batcha](#t5-silnik-serwujący-z-continuous-batching-i-funkcjami-modelu-dla-batcha)), batched prefill ([`61b5d6031262`](https://github.com/mlc-ai/mlc-llm/commit/61b5d603126259a0e2e03bc15e907137992be88a), [T6. Batchowany prefill ragged z logitami tylko na wskazanych pozycjach](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach)), kernele TIR dla `PagedKVCache` ([`161825eda421`](https://github.com/mlc-ai/mlc-llm/commit/161825eda421f105b5257bb7be347669294296de), [T4. Przenośne kernele paged attention w TIR i ich strojenie pod target](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)) z LSE i łączeniem stanów attention ([T18. Attention dzielona na nowe tokeny i historię, łączona przez LSE](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)) oraz speculative decoding ([`ed1fe3895cd4`](https://github.com/mlc-ai/mlc-llm/commit/ed1fe3895cd43d76616e46cfe9700b0bdf76575d), [T11. Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)). Dalej: szacowanie pojemności KV cache ([`8085059964ab`](https://github.com/mlc-ai/mlc-llm/commit/8085059964ab8c199a381584d4770270908ab8a1), [#1603](https://github.com/mlc-ai/mlc-llm/pull/1603), [T29. Pojemność KV cache liczona z pamięci urządzenia i limit 32768 tokenów na Metal](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal)), fuzja Add + RMSNorm ([`b01b06cddbf3`](https://github.com/mlc-ai/mlc-llm/commit/b01b06cddbf33824380b9548a67b04182f698eca), [#1627](https://github.com/mlc-ai/mlc-llm/pull/1627), [T16. Fuzja dodawania residuala z RMSNorm w jednym kernelu](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu)), Mixtral ([`e32c6c9bd811`](https://github.com/mlc-ai/mlc-llm/commit/e32c6c9bd8112d7b355a04ef6c12f45cf3e4777e), [#1529](https://github.com/mlc-ai/mlc-llm/pull/1529), [T49. MoE: grupowanie tokenów po ekspertach i grouped GEMM](#t49-moe-grupowanie-tokenów-po-ekspertach-i-grouped-gemm)), funkcje dla jednej sekwencji ([`46b606cc0e18`](https://github.com/mlc-ai/mlc-llm/commit/46b606cc0e186f7ebe365577fea176dca9669a73), [#1724](https://github.com/mlc-ai/mlc-llm/pull/1724), [T21. Osobne funkcje prefill i decode dla jednej sekwencji](#t21-osobne-funkcje-prefill-i-decode-dla-jednej-sekwencji)), KV cache tworzony przez pass ([`23c3b046340c`](https://github.com/mlc-ai/mlc-llm/commit/23c3b046340c10bb552e477149cea6e09ce6170a), [#1762](https://github.com/mlc-ai/mlc-llm/pull/1762), [T3. Paged KV cache w TIR tworzony przez pass kompilatora](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)), logity przetwarzane na GPU ([`e30a457a8369`](https://github.com/mlc-ai/mlc-llm/commit/e30a457a8369f64cb38de1cc6357db23aacf349b), [#1828](https://github.com/mlc-ai/mlc-llm/pull/1828), [T24. Przetwarzanie logitów na urządzeniu: bias, kary i maska gramatyki](#t24-przetwarzanie-logitów-na-urządzeniu-bias-kary-i-maska-gramatyki)), sampler na GPU dla CUDA ([`5b8c529e9704`](https://github.com/mlc-ai/mlc-llm/commit/5b8c529e9704abd09b0432da6dcb4b013fdf43b1), [#1934](https://github.com/mlc-ai/mlc-llm/pull/1934), [T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)), GEMM dla małych batchy ([`3f05a1f58787`](https://github.com/mlc-ai/mlc-llm/commit/3f05a1f587871cffabcf5884a515e6eff0e38a53), [#1769](https://github.com/mlc-ai/mlc-llm/pull/1769), [T22. GEMM dla małych batchy kierowany do harmonogramu w stylu GEMV](#t22-gemm-dla-małych-batchy-kierowany-do-harmonogramu-w-stylu-gemv)) i własny all-reduce ([`0772940d3037`](https://github.com/mlc-ai/mlc-llm/commit/0772940d3037a0fa311607d54eb566c0e028b79c), [#1990](https://github.com/mlc-ai/mlc-llm/pull/1990), [T36. Własne kernele all-reduce na pamięci IPC: one-shot, two-shot i AUTO](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto)). 11 marca [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunął stary flow.
- **2024-04 – 2024-06: prefix cache, speculative decoding i FP8.** Paged radix tree i prefix cache ([`12647d57c4f3`](https://github.com/mlc-ai/mlc-llm/commit/12647d57c4f3c8a86d2212764319e11a564d78c1), [`5444fd5aba87`](https://github.com/mlc-ai/mlc-llm/commit/5444fd5aba87e3a4e14a7ae697d49b3df8e7407e), [T12. Prefix cache na stronicowanym radix tree](#t12-prefix-cache-na-stronicowanym-radix-tree)), chunking wejścia w silniku ([`b7416c0297da`](https://github.com/mlc-ai/mlc-llm/commit/b7416c0297dae281a12aa0c94051b53ea2d09404), [#2069](https://github.com/mlc-ai/mlc-llm/pull/2069), [T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)), EAGLE i Medusa ([`4dfb9f070fe8`](https://github.com/mlc-ai/mlc-llm/commit/4dfb9f070fe865ea8299a85e4e6557e6a2042785), [`b247f8d2c733`](https://github.com/mlc-ai/mlc-llm/commit/b247f8d2c733c71924c4afc2abc427f6c8d0ab91), [T33. EAGLE i Medusa jako drafterzy](#t33-eagle-i-medusa-jako-drafterzy)), tree attention ([`d12afce87416`](https://github.com/mlc-ai/mlc-llm/commit/d12afce87416b31d5da3a457048c3ccfed3da1e2), [#2376](https://github.com/mlc-ai/mlc-llm/pull/2376), [T34. Tree attention oraz drzewiasty drafting i weryfikacja](#t34-tree-attention-oraz-drzewiasty-drafting-i-weryfikacja)), FP8 ([`7f1aacc01d75`](https://github.com/mlc-ai/mlc-llm/commit/7f1aacc01d75b7f1c44980d5a9e91364dff44154), [`9216467cda60`](https://github.com/mlc-ai/mlc-llm/commit/9216467cda604978c702ef336eb46f0e1afaf82b), [T47. FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8)), dwuetapowy softmax ([`ff72113272a4`](https://github.com/mlc-ai/mlc-llm/commit/ff72113272a4e5073c4ed18c6a11b80a3f677755), [#2220](https://github.com/mlc-ai/mlc-llm/pull/2220), [T23. Dwuetapowy softmax z temperaturą dla dużych słowników](#t23-dwuetapowy-softmax-z-temperaturą-dla-dużych-słowników)), top-p przez pivot ([`c166a900a86b`](https://github.com/mlc-ai/mlc-llm/commit/c166a900a86b7c6ce2d7b3599030df5bddfd85fd), [T62. Top-p przez wyszukiwanie pivota zamiast sortowania](#t62-top-p-przez-wyszukiwanie-pivota-zamiast-sortowania)), jump-forward decoding ([`42f146d49586`](https://github.com/mlc-ai/mlc-llm/commit/42f146d495862f36144a7bbe9a3e966c513e1e36), [#2551](https://github.com/mlc-ai/mlc-llm/pull/2551), [T64. Jump-forward decoding przy wyjściu ograniczonym gramatyką](#t64-jump-forward-decoding-przy-wyjściu-ograniczonym-gramatyką)) i hybrid prefill ([`6a48a02eb9a9`](https://github.com/mlc-ai/mlc-llm/commit/6a48a02eb9a96988dfc22bbe0bd95dd0305be1dc), [#2604](https://github.com/mlc-ai/mlc-llm/pull/2604), [T13. Hybrid prefill: tokeny decode doklejane do batcha prefill](#t13-hybrid-prefill-tokeny-decode-doklejane-do-batcha-prefill)). 27 maja [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunął ChatModule.
- **2024-07 – 2024-12: narzut CPU, pipeline parallelism i przeniesienie kerneli do TVM.** Seria redukcji narzutu pętli silnika ([`c6122d73e85a`](https://github.com/mlc-ai/mlc-llm/commit/c6122d73e85a15556691d4379c1c897d0cc84f49) … [`3efd4de41fd5`](https://github.com/mlc-ai/mlc-llm/commit/3efd4de41fd5f26e4fa86b04752257fb1210a3dd), [T25. Mniejszy narzut CPU w pętli silnika: zapamiętane uchwyty funkcji i odroczone obliczenia](#t25-mniejszy-narzut-cpu-w-pętli-silnika-zapamiętane-uchwyty-funkcji-i-odroczone-obliczenia)), mniejsza binarka na Androidzie ([`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273), [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606), [T57. Mniejsza binarka na Androidzie](#t57-mniejsza-binarka-na-androidzie)), pipeline parallelism ([`cfb6f5866ebe`](https://github.com/mlc-ai/mlc-llm/commit/cfb6f5866ebe76dae6e423e126767b66e9c5f23c), [#2757](https://github.com/mlc-ai/mlc-llm/pull/2757), [T39. Pipeline parallelism na grupach workerów Disco](#t39-pipeline-parallelism-na-grupach-workerów-disco)), drzewiasty drafting i adaptacyjne speculative decoding ([`20e7c4c59083`](https://github.com/mlc-ai/mlc-llm/commit/20e7c4c590835af67e9d7c7455a463c547e2179a), [`52c96ac93b59`](https://github.com/mlc-ai/mlc-llm/commit/52c96ac93b5940db89b40f874909a6e63506d0d5), [T34. Tree attention oraz drzewiasty drafting i weryfikacja](#t34-tree-attention-oraz-drzewiasty-drafting-i-weryfikacja), [T11. Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)), GEMM FP8 w CUTLASS ([`d89016c43d38`](https://github.com/mlc-ai/mlc-llm/commit/d89016c43d38a53157234274bfd2a2b7efec8193), [T47. FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8)), prekompilacja kerneli OpenCL ([`d2cd68edf24a`](https://github.com/mlc-ai/mlc-llm/commit/d2cd68edf24abdd6414d87b857dd942a015be8da), [#2954](https://github.com/mlc-ai/mlc-llm/pull/2954), [T55. OpenCL: kompilacja wszystkich programów kerneli przy ładowaniu](#t55-opencl-kompilacja-wszystkich-programów-kerneli-przy-ładowaniu)), XGrammar ([`9214f71f78fa`](https://github.com/mlc-ai/mlc-llm/commit/9214f71f78fa4e4ee19db28274654e909686d472), [#3015](https://github.com/mlc-ai/mlc-llm/pull/3015), [T63. Maska tokenów gramatyki liczona z góry dla stanów, później XGrammar](#t63-maska-tokenów-gramatyki-liczona-z-góry-dla-stanów-później-xgrammar)) i MicroServing ([`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be), [#3064](https://github.com/mlc-ai/mlc-llm/pull/3064), [T40. MicroServing: rozdzielenie prefill i decode z transferem KV](#t40-microserving-rozdzielenie-prefill-i-decode-z-transferem-kv)).
- **2025 – 2026-11: MLA, CPU i Qwen3.5.** MLA z absorpcją wag dla DeepSeek ([`f9da13f45e77`](https://github.com/mlc-ai/mlc-llm/commit/f9da13f45e7738eb62ebd62aa4fe7777d6e43b65), [`11672d40e0fa`](https://github.com/mlc-ai/mlc-llm/commit/11672d40e0fadd86b3334a8a87d94b8ea4cf5dfa), [T32. MLA w DeepSeek: absorpcja wag, skompresowany KV i osobne ścieżki prefill i decode](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode)), backend CPU ([`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116), [`bef6c83dafcb`](https://github.com/mlc-ai/mlc-llm/commit/bef6c83dafcb16977b02d53d8dc6e91ea6e49df3), [T51. Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)), FP8 z blokowymi skalami dla DeepSeek-v3, Qwen3 i Blackwell ([`1434760b7461`](https://github.com/mlc-ai/mlc-llm/commit/1434760b7461ff7babbc01a71221e7bf1c7005de), [`10996d8bc014`](https://github.com/mlc-ai/mlc-llm/commit/10996d8bc014de66bf39aed7b63392cd2cd59772), [T48. FP8 z blokowymi skalami 128 × 128 dla DeepSeek-v3, Qwen3 i Ministral 3](#t48-fp8-z-blokowymi-skalami-128--128-dla-deepseek-v3-qwen3-i-ministral-3)), okno per warstwa ([`5de1873688bb`](https://github.com/mlc-ai/mlc-llm/commit/5de1873688bbac7c3220bd17d5f9c3326b18f686), [#3248](https://github.com/mlc-ai/mlc-llm/pull/3248), [T31. Sliding window: bufor kołowy z attention sinks, okno stronicowane i okno per warstwa](#t31-sliding-window-bufor-kołowy-z-attention-sinks-okno-stronicowane-i-okno-per-warstwa)), sampler na Metal i WebGPU ([`9fa51dbb7d59`](https://github.com/mlc-ai/mlc-llm/commit/9fa51dbb7d59a0bf99670d32260fa80f09c60a1e), [`862a73116ef5`](https://github.com/mlc-ai/mlc-llm/commit/862a73116ef58241e85dd1f09e30c8e8f8f8f6af), [T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)), Qwen3.5 z hybrydowym stanem Gated DeltaNet ([`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449), [T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)), subgroups w WebGPU ([`63ab82faaf53`](https://github.com/mlc-ai/mlc-llm/commit/63ab82faaf53f079c663a23b3472bcc96184de1d), [#3431](https://github.com/mlc-ai/mlc-llm/pull/3431), [T56. WebGPU: redukcje przez subgroup shuffle](#t56-webgpu-redukcje-przez-subgroup-shuffle)) i opcjonalna akumulacja projekcji Qwen3.5 w float32 ([`f55364f19854`](https://github.com/mlc-ai/mlc-llm/commit/f55364f1985471e7405936ff79e63d10bf278e58), [#3604](https://github.com/mlc-ai/mlc-llm/pull/3604), [T52. Akumulacja w float32 w attention i projekcjach Qwen3.5 zamiast fp16](#t52-akumulacja-w-float32-w-attention-i-projekcjach-qwen35-zamiast-fp16)).

## Techniki

### T1. Grupowa kwantyzacja q4f16 z dekwantyzacją wtopioną w matmul przez kompilator

![T1: Grupowa kwantyzacja q4f16 z dekwantyzacją wtopioną w matmul przez kompilator](mlc-ai--mlc-llm/t1.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`1283cbfedab5`](https://github.com/mlc-ai/mlc-llm/commit/1283cbfedab56ee4dc10eef9f9dc8de461abc500) wprowadzenie: ParamManager, schematy grupowe i passy fuzji dekwantyzacji, [`3f29772ecdc4`](https://github.com/mlc-ai/mlc-llm/commit/3f29772ecdc459bbe1e5da0e364b2aaf74034123) `q4f16_1`: wagi bez transpozycji (NK), fuzja także poza GEMV, [`5a4ba31cfa67`](https://github.com/mlc-ai/mlc-llm/commit/5a4ba31cfa67ac8347b47166aa6cd73890affc6e) rozszerzenie: `q3f16_1`, [`75fb79230b12`](https://github.com/mlc-ai/mlc-llm/commit/75fb79230b12503c6d4f273a5c605db608a723e9) rozszerzenie: `q4f32_1` dla web, [`cf883b01a1cf`](https://github.com/mlc-ai/mlc-llm/commit/cf883b01a1cf4cc6b07eb431ff248b87799ee96c) usunięcie warunku `gemv_only`: fuzja w GEMM dla każdego formatu i targetu, [`c0c3a8d6eb2d`](https://github.com/mlc-ai/mlc-llm/commit/c0c3a8d6eb2dab6542ac7ad0837fcb4c1ff8b40f) port do SLM: kwantyzator przy konwersji wag, [`0a253741dbd6`](https://github.com/mlc-ai/mlc-llm/commit/0a253741dbd647660acbe95b152263fc7025ac28) port passów fuzji do pipeline'u `mlc_llm`, [`b5bfa5be8363`](https://github.com/mlc-ai/mlc-llm/commit/b5bfa5be8363ffdbb26d901582962bb3882c1dcb) `GroupQuantize` jako mutator `nn.Module`, [`1015aaecbb7b`](https://github.com/mlc-ai/mlc-llm/commit/1015aaecbb7b1af1209c294ed9cceb31d1f1982e) `q3f16_1` i `q4f32_1` w SLM, symetryczne, [`eba40b7c9f68`](https://github.com/mlc-ai/mlc-llm/commit/eba40b7c9f6844271dae718e57daf3b6ae9d790e) powrót układu KN (`q4f16_0`, `q3f16_0`), [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starej ścieżki, a z nią formatów 8-bit, [`d128e59d79bc`](https://github.com/mlc-ai/mlc-llm/commit/d128e59d79bcc28495808c1cd467adca0601d5a5) rozszerzenie: bfloat16 |
| PR | [#477](https://github.com/mlc-ai/mlc-llm/pull/477), [#484](https://github.com/mlc-ai/mlc-llm/pull/484), [#560](https://github.com/mlc-ai/mlc-llm/pull/560), [#562](https://github.com/mlc-ai/mlc-llm/pull/562), [#910](https://github.com/mlc-ai/mlc-llm/pull/910), [#1129](https://github.com/mlc-ai/mlc-llm/pull/1129), [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150), [#1154](https://github.com/mlc-ai/mlc-llm/pull/1154), [#1215](https://github.com/mlc-ai/mlc-llm/pull/1215), [#1566](https://github.com/mlc-ai/mlc-llm/pull/1566), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#3158](https://github.com/mlc-ai/mlc-llm/pull/3158) |
| unpolar | **częściowa**: zasada pasuje do karty O07 (wagi rozpakowywane w rejestrach zamiast bufora F32 Accelerate 26,9 MB), ale MLC liczy w float bez iloczynów int8, jego formaty grupowe to 4-bit i 3-bit, których unpolar nie dopuszcza, i nie ma harmonogramu GEMM dla CPU |

**Problem.** Wagi 4-bit zmniejszają model i ruch pamięci, ale tylko wtedy, gdy nikt nie rozpakowuje ich do pełnej macierzy f16 w pamięci. Osobny kernel `dequantize`, który zapisuje wagi f16, i matmul, który je potem czyta, przesyłają więcej bajtów niż matmul na samych wagach f16. MLC kompiluje każdy model na kilka targetów (CUDA, ROCm, Metal, Vulkan, OpenCL, WebGPU, CPU), więc dekwantyzację w matmulu musi wygenerować kompilator, a nie ręczny kernel dla każdego backendu.

**Mechanizm.** W HEAD (`python/mlc_llm/quantization/group_quantization.py`, `compiler_pass/pipeline.py`):

1. Format: dla grupy g wag wzdłuż K skala = max|w| / max_int (7 dla int4, 3 dla int3), kod = clamp(round(w/skala + max_int), 0, 2·max_int) zapisany bez znaku i pakowany od najmłodszych bitów do `uint32` (8 kodów int4 albo 10 kodów int3 w słowie). Dekwantyzacja to `(((słowo >> poz·b) & maska) − max_int) · skala`. `q4f16_1`: int4, g = 32, skala f16, układ NK, czyli 4 + 16/32 = 4,5 bita na wagę (wyliczone z konfiguracji). Wszystkie formaty grupowe w HEAD są symetryczne, bez zera.
2. Model: `GroupQuantize` (mutator `nn.Module`, [#1154](https://github.com/mlc-ai/mlc-llm/pull/1154)) zamienia `nn.Linear` na `GroupQuantizeLinear`, którego forward emituje op `dequantize` i za nim matmul. Kwantyzator to funkcja TVM kompilowana przy konwersji wag na dostępne urządzenie, GPU albo CPU ([#1129](https://github.com/mlc-ai/mlc-llm/pull/1129)).
3. Kompilator: faza 1 `FuseDequantizeTranspose` i `FuseTransposeMatmul` (wynik `NT_matmul`); faza 2 obniżenie TVM (`LegalizeOps`, `FuseOps`, `FuseTIR`); faza 3 `FuseDequantizeMatmulEwise`, czyli wzorzec „`dequantize*` z 0–4 tensorami pomocniczymi → `matmul*`/`NT_matmul*` z 0, 1, 2, 3 albo 6 wejściami epilogu” sklejany w jeden PrimFunc, oraz `FuseDequantizeTake` (`compute_inline("dequantize")` w `take`: embedding dekoduje tylko pobrane wiersze); faza 4 planuje kernel regułami dlight ([T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)).
4. Historia: [#477](https://github.com/mlc-ai/mlc-llm/pull/477) wprowadził passy fuzji „which are essential to performance”. Do [#910](https://github.com/mlc-ai/mlc-llm/pull/910) obowiązywało `gemv_only = quantization_name not in ["q4f16_1", "q4f16_2"] and target_kind != "android"`, czyli poza `q4f16_1`/`q4f16_2` i Androidem dekwantyzacja wtapiała się tylko w GEMV. [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) usunął starą ścieżkę razem z formatami 8-bit ([T41](#t41-formaty-8-bit-q8f16_1-i-q8f32-z-dekwantyzacją-w-rejestrach-później-usunięte)).

Na GPU kernel rozpakowuje wagi w rejestrach i liczy FMA w f16, bf16 albo f32. W repozytorium nie ma iloczynów int8. Na CPU (`llvm`) harmonogram dostaje tylko GEMV ([T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)), a GEMM prefillu z wtopioną dekwantyzacją zostaje przy domyślnym obniżeniu TVM.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Skala z max|w| bez szukania przycięcia i bez zera; zapis z przesunięciem zostawia int4 tylko 15 z 16 poziomów, a int3 marnuje 2 bity na słowo. Skala f16 na 32 wagi kosztuje 0,5 bita na wagę. Układ KN wyklucza tensor parallelism. Interpretacja: liczenie w float oszczędza pasmo, ale nie pracę ALU, bo każda waga przed FMA przechodzi przez przesunięcie, maskę, odjęcie i mnożenie przez skalę.

**Jak przenieść do innych silników.** Trzymać wagi w spakowanym formacie aż do kernela, rozpakowywać je w rejestrach w pętli redukcji i doklejać operacje epilogu. Embedding dekwantyzuje tylko pobrane wiersze. Silnik bez kompilatora potrzebuje takiego kernela dla każdego formatu i ISA, jak `vec_dot` i tinyBLAS w llama.cpp.

**Przydatność dla unpolar.** Częściowa. Formaty `q4*` i `q3*` łamią regułę „tylko Q8_0”, a 8-bitowe `q8f16_1` (8,5 bita na wagę, ten sam budżet co Q8_0, też liczone w float) zniknęło w 2024 roku. Przenosi się zasada, która dotyczy karty O07. Na iOS backend BLAS w b12110 dekwantyzuje każdą macierz Q8_0 do F32 przed `cblas_sgemm`, stąd 26,9 MB „Accelerate scratch” ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). llama.cpp ma już ścieżki bez tego bufora (`vec_dot`, `tinyBLAS_Q0_ARM`, [raport llama.cpp, T13](ggml-org--llama.cpp.md#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)), ale kwantyzują one aktywacje do Q8_0, co może przesunąć odczyty wobec stockowego buildu z aktywacjami F32. Interpretacja: wariant MLC, czyli rozpakowanie bloku Q8_0 w rejestrach i FMA w F32, zachowałby aktywacje F32 jak ścieżka BLAS, a bufora F32 by nie potrzebował. Konkurowałby jednak z Accelerate, którego na A19 nikt nie porównał z kernelami ggml. MLC nie daje do tego kodu, bo na CPU nie planuje GEMM. Kroki:

1. Karta O07 najpierw: wariant z `GGML_BLAS=OFF` i `dotprod` ([raport llama.cpp, T14](ggml-org--llama.cpp.md#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)); na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint`, odczyty w granicy 0,01 od stockowego b12110.
2. Jeśli ścieżka int8 przekroczy 0,01 albo przegra z Accelerate: w kopii llama.cpp (karta O12) dodać MUL_MAT Q8_0 × F32, który rozpakowuje blok 32 wag do rejestrów NEON i liczy FMA w F32 w kafelku rejestrów jak tinyBLAS, bez `work_data`. Zmierzyć te same trzy wielkości; pik może spaść najwyżej o 26,9 MB.
3. Odzyskany margines przeznaczyć na `n_ubatch` 128 (karta O10).

### T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli

![T2: Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](mlc-ai--mlc-llm/t2.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`cea09f2f5651`](https://github.com/mlc-ai/mlc-llm/commit/cea09f2f5651fab837109505cb9869ecf6a92b2a) wprowadzenie: baza MetaSchedule i tabela dispatch w `build()`, [`909f2675ce67`](https://github.com/mlc-ai/mlc-llm/commit/909f2675ce67632730deca53d8dc1a0b6c987523) rozszerzenie: skrypt strojenia i bazy per model, [`305865cf5cd0`](https://github.com/mlc-ai/mlc-llm/commit/305865cf5cd03469066202e0d24cf758fbc28833) poprawka: layer norm Dolly z 1024 na 256 wątków, [`31bcf0ed74f4`](https://github.com/mlc-ai/mlc-llm/commit/31bcf0ed74f43afa459862855dc581a2868a96d7) scalanie baz w pamięci, [`952367db56b5`](https://github.com/mlc-ai/mlc-llm/commit/952367db56b583f3179447b09d7d7f0136b79f2f) strojenie: harmonogramy fp32 dla Vicuny, [`d4c96e16a311`](https://github.com/mlc-ai/mlc-llm/commit/d4c96e16a3118398172d404d502f3a12e79d98cc) poprawka: `CleanUpTIRAttrs`, żeby wpisy dalej pasowały, [`8f638e05a9ce`](https://github.com/mlc-ai/mlc-llm/commit/8f638e05a9ce0ce95d4836860aadfe82dc0eb6a0) zastąpienie `DefaultGPUSchedule` przez `dlight.gpu.Fallback`, [`ce23bd62a19b`](https://github.com/mlc-ai/mlc-llm/commit/ce23bd62a19b79504aa9844d5e557188fd411811) reguły Matmul, DecodeGEMV i Reduction, [`75fb79230b12`](https://github.com/mlc-ai/mlc-llm/commit/75fb79230b12503c6d4f273a5c605db608a723e9) dispatch pominięty na CUDA, [`da7fe570a8bb`](https://github.com/mlc-ai/mlc-llm/commit/da7fe570a8bb1b2e9ad5665606e6bace9ec1dfab) usunięcie ogólnego dispatch, [`651706c86baa`](https://github.com/mlc-ai/mlc-llm/commit/651706c86baab3a43040ed83bb14351677a33da5) reguła `GEMV` zamiast `DecodeGEMV` i `GeneralReduction`, [`502f6808b807`](https://github.com/mlc-ai/mlc-llm/commit/502f6808b8073b87e561817a5a80b50810ab47be) usunięcie bazy MetaSchedule, [`bef6c83dafcb`](https://github.com/mlc-ai/mlc-llm/commit/bef6c83dafcb16977b02d53d8dc6e91ea6e49df3) na `llvm` tylko `dl.cpu.GEMV` |
| PR | brak numeru PR (`cea09f2f5651`), [#62](https://github.com/mlc-ai/mlc-llm/pull/62), [#193](https://github.com/mlc-ai/mlc-llm/pull/193), [#206](https://github.com/mlc-ai/mlc-llm/pull/206), [#208](https://github.com/mlc-ai/mlc-llm/pull/208), [#486](https://github.com/mlc-ai/mlc-llm/pull/486), [#527](https://github.com/mlc-ai/mlc-llm/pull/527), [#558](https://github.com/mlc-ai/mlc-llm/pull/558), [#562](https://github.com/mlc-ai/mlc-llm/pull/562), [#575](https://github.com/mlc-ai/mlc-llm/pull/575), [#599](https://github.com/mlc-ai/mlc-llm/pull/599), [#670](https://github.com/mlc-ai/mlc-llm/pull/670), [#3140](https://github.com/mlc-ai/mlc-llm/pull/3140) |
| unpolar | **brak**: dlight to generator harmonogramów kerneli GPU w TVM (na CPU tylko reguła GEMV), a unpolar liczy na CPU iPhone'a ręcznie pisanymi kernelami ggml, bez kompilatora, do którego dałoby się te reguły przenieść |

**Problem.** TVM kompiluje każdy scalony PrimFunc (kernel w TIR, niskopoziomowym IR TVM). Bez harmonogramu (schedule: podział pętli, przypisanie do bloków i wątków GPU, pamięć współdzielona) PrimFunc to naiwne pętle. W 2023 roku MLC brał harmonogramy z bazy strojenia MetaSchedule (auto-tuner TVM) i z ręcznej tabeli kerneli; oba źródła pasowały tylko do konkretnego modelu, kształtu, formatu i targetu.

**Mechanizm.**

1. Pierwszy commit (`cea09f2f5651`): `build()` dla każdego targetu innego niż CPU uruchamiał `MetaScheduleApplyDatabase` (pliki `log_db`), potem `DispatchTIROperator` (tabela 6461 linii ręcznie planowanych kerneli), potem `DefaultGPUSchedule`, wszystko pod `Target("apple/m1-gpu-restricted")`. Funkcje szukano po `structural_hash` i `structural_equal`.
2. [#62](https://github.com/mlc-ai/mlc-llm/pull/62): `tuning.py` z `tune_tir_module(max_trials_global=10000, max_trials_per_task=2, space="cuda")` i ręcznymi szkicami dla dekwantyzacji z GEMV; bazy dla vicuna-v1-7b, dolly-v2-3b i RedPajama. Zapisy mają `"kind":"metal"`, czyli strojono je na GPU Apple. [#486](https://github.com/mlc-ai/mlc-llm/pull/486) usuwa atrybut `op_pattern`, bo inaczej wpisy przestawały pasować: „some other mismatches might be hard to catch”.
3. Wymiana: [#527](https://github.com/mlc-ai/mlc-llm/pull/527) zastąpił `DefaultGPUSchedule` regułą `dlight.gpu.Fallback`, [#558](https://github.com/mlc-ai/mlc-llm/pull/558) dodał przed nią Matmul, DecodeGEMV i Reduction, [#575](https://github.com/mlc-ai/mlc-llm/pull/575) wyłączył ogólny dispatch (tabela Adreno została, [T53](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno)), [#599](https://github.com/mlc-ai/mlc-llm/pull/599) wprowadził `dl.gpu.GEMV` i `GeneralReduction`, a [#670](https://github.com/mlc-ai/mlc-llm/pull/670) usunął bazę, `--db-path` i wszystkie pliki `log_db`.
4. HEAD, faza 4 `_mlc_llm_pipeline`: `LowBatchGemvSpecialize` ([T22](#t22-gemm-dla-małych-batchy-kierowany-do-harmonogramu-w-stylu-gemv)), potem `dl.ApplyDefaultSchedule(dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Reduction(), dl.gpu.GeneralReduction(), dl.gpu.Fallback())` dla każdego targetu poza `llvm`; kernel dostaje harmonogram pierwszej pasującej reguły, sparametryzowany limitami z obiektu Target. Na `llvm` działa tylko `dl.cpu.GEMV()` ([#3140](https://github.com/mlc-ai/mlc-llm/pull/3140), [T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)). Kod reguł jest w TVM (`tvm.s_tir.dlight`), poza tą historią.

**Efekt.**

- PR #575: „Experiments show that the dispatching is less efficient than dlight on multiple platforms.”
- PR #670 (Llama2-7b i RedPajama-3b, RTX-4090 z CUDA i M1 Max Mac Studio): „Confirmed that the deprecation does not bring performance regression to both Llama2-7b and RedPajama-3b on both RTX-4090 with CUDA and M1 Max MacStudio. (It brings better performance to RedPajama-3b as some tuned workloads in the database are less optimal.)”

Żaden z tych PR nie podaje liczb.

**Koszty i ograniczenia.** Reguły dlight są ogólne i nie przeszukują harmonogramów dla danego kształtu. Zastąpione tabele wymagały jednak strojenia na model × dtype × kształt × target: [#208](https://github.com/mlc-ai/mlc-llm/pull/208) powstał, bo kształty fp32 nie pasowały, a [#193](https://github.com/mlc-ai/mlc-llm/pull/193) naprawia harmonogram z 1024 wątkami, który psuł się na urządzeniach z limitem 256.

**Jak przenieść do innych silników.** Silnik generujący kernele kompilatorem może zastąpić bazę strojenia uporządkowaną listą reguł dla klas kerneli (matmul, GEMV, redukcja, reszta), sparametryzowaną limitami sprzętu, i stroić tylko tam, gdzie pomiar pokaże przewagę.

**Przydatność dla unpolar.** Brak. dlight planuje kernele, które TVM generuje dla GPU; na CPU MLC ma z niego tylko regułę GEMV dla decode. unpolar nie kompiluje kerneli: llama.cpp b12110 liczy na iOS ręcznie napisanymi kernelami ggml na CPU, z BLAS-em dla dużych mnożeń. Preset `iphone:generic` (256 wątków, 32 KB pamięci współdzielonej) parametryzuje reguły dla GPU, którego unpolar na iOS nie używa.

### T3. Paged KV cache w TIR tworzony przez pass kompilatora

![T3: Paged KV cache w TIR tworzony przez pass kompilatora](mlc-ai--mlc-llm/t3.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`fee2cb543459`](https://github.com/mlc-ai/mlc-llm/commit/fee2cb543459aaa65b95e50fcc6c0a3d70a74419) wprowadzenie: wariant vLLM w starym flow (CUDA), [`f8ca10003399`](https://github.com/mlc-ai/mlc-llm/commit/f8ca100033999aef26111747491b929f291f48e7) nowy interfejs KV z TVM w silniku, [`370dcbff6ca3`](https://github.com/mlc-ai/mlc-llm/commit/370dcbff6ca38de5f4f4df73e8564f9cc997c649) PagedKVCache także w ChatModule, [`23c3b046340c`](https://github.com/mlc-ai/mlc-llm/commit/23c3b046340c10bb552e477149cea6e09ce6170a) tworzenie cache przez pass, [`46dc775fd937`](https://github.com/mlc-ai/mlc-llm/commit/46dc775fd937fc91fb155692399793dfb871ef2d) rozszerzenie: GPT-2 i skalowanie wyniku attention, [`b9052d71c386`](https://github.com/mlc-ai/mlc-llm/commit/b9052d71c3863c944ed644cba8a16f56f85c74ce) poprawka tile size, GPT-NeoX, [`aeb55f1e721c`](https://github.com/mlc-ai/mlc-llm/commit/aeb55f1e721c4b77a3b3bbfc47a193679d2bda08) BigCode i filtr grup GQA dla FlashInfer, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie wariantu vLLM ze starym flow, [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) przeniesienie klas i kerneli do TVM |
| PR | [#1134](https://github.com/mlc-ai/mlc-llm/pull/1134), [#1492](https://github.com/mlc-ai/mlc-llm/pull/1492), [#1651](https://github.com/mlc-ai/mlc-llm/pull/1651), [#1762](https://github.com/mlc-ai/mlc-llm/pull/1762), [#1784](https://github.com/mlc-ai/mlc-llm/pull/1784), [#1786](https://github.com/mlc-ai/mlc-llm/pull/1786), [#1891](https://github.com/mlc-ai/mlc-llm/pull/1891), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857) |
| unpolar | **brak**: strony rozwiązują przydział KV dla wielu sekwencji o różnej długości; unpolar ma jeden element naraz, stałe `n_ctx` i KV tylko w 6 warstwach attention (12,6 MB w ledgerze iOS) |

**Problem.** Ciągły KV cache rezerwuje pełną długość dla każdej sekwencji ([T59](#t59-kv-cache-liczony-z-głów-kv-gqa-mqa-i-prealokowany-na-pełną-długość)). Serwer z wieloma sekwencjami różnej długości potrzebuje KV przydzielanego stronami ze wspólnej puli. Kernele attention zależą przy tym od targetu (tile size, limity wątków), a definicja modelu targetu nie zna.

**Mechanizm.**

1. [#1134](https://github.com/mlc-ai/mlc-llm/pull/1134): batchowana Llama na paged attention z vLLM w starym flow (bloki po 16, tablice bloków w Pythonie), tylko CUDA. Usunięta razem ze starym flow w [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928).
2. [#1492](https://github.com/mlc-ai/mlc-llm/pull/1492): silnik przechodzi na nowy interfejs KV z TVM (apache/tvm#16273): jawne identyfikatory sekwencji i `begin_forward(seq_ids, lengths)`. [#1651](https://github.com/mlc-ai/mlc-llm/pull/1651) przenosi na PagedKVCache także jednosekwencyjny ChatModule.
3. [#1762](https://github.com/mlc-ai/mlc-llm/pull/1762): model woła ogólne `PagedKVCache.create_generic(...)` (extern `mlc.create_paged_kv_cache_generic` z liczbą warstw, głów, wymiarem, RoPE i dtype) oraz `attention_with_fused_qkv(layer_id, qkv, h_q)`. Pass podmienia to wywołanie na `create_tir_paged_kv_cache` (kernele TIR dla targetu: prefill, decode, ragged prefill, scalanie stanów, RoPE, później kopia strony) i, gdy wolno, `create_flashinfer_paged_kv_cache`. Uzasadnienie: „the attention kernels PagedKVCache uses may have target dependent configurations, while the target is not available at model definition.”
4. Migracje modeli (luty i marzec 2024) dodały `attn_score_scaling_factor` (GPT-2, #1784), poprawkę tile size dla head_dim 80 (#1786) i FlashInfer tylko dla grup GQA 1, 4 i 8 (BigCode, #1891).
5. [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857): klasy KV w Pythonie i kernele TIR przeniesione do TVM; ich dalsza ewolucja jest poza tą historią ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)).

W HEAD pass nazywa się `DispatchKVCacheCreation` (`compiler_pass/dispatch_kv_cache_creation.py`), ma `attn_kind` per warstwa i podział warstw dla pipeline parallelism. FlashInfer wybiera tylko dla CUDA, fp16 lub bf16 i zgodnego RoPE ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)). Strony mają układ `(num_pages, 2, kv_heads, page_size, head_dim)`, domyślnie `page_size` 16. Runtime bierze FlashInfer, jeśli jest skompilowany i model nie ma sliding window, w przeciwnym razie TIR.

**Efekt.** Commity i PR nie podają pomiarów. #1492 stwierdza tylko: „Verified that the performance can align the perf prior to refactor.”

**Koszty i ograniczenia.** Jedna tablica stron na sekwencję, wspólna dla wszystkich warstw. Kernele powstają dla targetu przy kompilacji, a zasięg FlashInfer ogranicza dtype, head_dim, wielkość grupy i tryb RoPE. Pula powstaje raz, w rozmiarze z [T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal). Kernele dla CPU są po stronie TVM i nie zostały tu sprawdzone.

**Jak przenieść do innych silników.** Dwie osobne idee: KV w stronach z tablicą stron na sekwencję dla wielu sekwencji oraz ogólne wywołanie tworzące cache w modelu, które pass kompilatora zamienia na kernele dla znanego targetu bez zmian w kodzie modelu.

**Przydatność dla unpolar.** Brak. Strony przydzielają KV wielu sekwencjom o różnej długości z jednej puli. unpolar przetwarza jeden element naraz przy stałym `n_ctx` (1 024 na iOS), a KV ma tylko 6 warstw attention `qwen35`: 12,6 MB w ledgerze iOS wobec 40,4 MB stanu rekurencyjnego, którego stronicowanie nie dotyczy. Druga idea należy do toru kompilacji TVM, którego unpolar nie używa. Współdzielenie stron przy forku opisuje [T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi).

### T4. Przenośne kernele paged attention w TIR i ich strojenie pod target

![T4: Przenośne kernele paged attention w TIR i ich strojenie pod target](mlc-ai--mlc-llm/t4.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`161825eda421`](https://github.com/mlc-ai/mlc-llm/commit/161825eda421f105b5257bb7be347669294296de) wprowadzenie: `TIRPagedKVCache` z kernelami prefill i decode, [`de666d28167a`](https://github.com/mlc-ai/mlc-llm/commit/de666d28167a396562e3771afdf4814cd215efaf) strojenie decode: do 512 wątków na CTA, [`43d38eeca510`](https://github.com/mlc-ai/mlc-llm/commit/43d38eeca5102865b860c8d248a73a6ef61d9beb) strojenie: limit 256 wątków WebGPU, [`745631477591`](https://github.com/mlc-ai/mlc-llm/commit/74563147759144dd6885f6f9e7d22e018a9a7a80) strojenie: limity wątków dla każdego targetu i kontrola przy kompilacji, [`b44cdc53381b`](https://github.com/mlc-ai/mlc-llm/commit/b44cdc53381bd804ef000775bb280de1c7ca6439) strojenie: OpenCL na Androidzie, [`4cbda040176d`](https://github.com/mlc-ai/mlc-llm/commit/4cbda040176dce418838908244ce8c0bf569d94f) presety `android:adreno`, [`85fffee2d9dc`](https://github.com/mlc-ai/mlc-llm/commit/85fffee2d9dc4083ec406dd6e983cda65def18c5) strojenie: limit Adreno 64 → 256, [`c5801409cf55`](https://github.com/mlc-ai/mlc-llm/commit/c5801409cf555c925dfbbae42abdf7d1c9a2f8bc) strojenie: nowy harmonogram decode, [`d4977902d2ca`](https://github.com/mlc-ai/mlc-llm/commit/d4977902d2cae8f262de8c5122403378c233a940) rozszerzenie: Adreno na Windows, [`ae0853e2e2fd`](https://github.com/mlc-ai/mlc-llm/commit/ae0853e2e2fdf76ca1e0ef305915f3f80b9e2aaf) rozszerzenie: kernel prefill bez stron dla CLIP, [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) usunięcie z repozytorium: kernele przeniesione do TVM |
| PR | [#1570](https://github.com/mlc-ai/mlc-llm/pull/1570), [#1698](https://github.com/mlc-ai/mlc-llm/pull/1698), [#1817](https://github.com/mlc-ai/mlc-llm/pull/1817), [#1822](https://github.com/mlc-ai/mlc-llm/pull/1822), [#1915](https://github.com/mlc-ai/mlc-llm/pull/1915), [#2141](https://github.com/mlc-ai/mlc-llm/pull/2141), [#2216](https://github.com/mlc-ai/mlc-llm/pull/2216), [#2289](https://github.com/mlc-ai/mlc-llm/pull/2289), [#2785](https://github.com/mlc-ai/mlc-llm/pull/2785), [#2827](https://github.com/mlc-ai/mlc-llm/pull/2827), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857) |
| unpolar | **brak**: to kernele GPU (TIR z `blockIdx`/`threadIdx`), a iOS liczy w unpolar na CPU; zmierzone zyski dotyczą decode (#2289) i Adreno (#2216), a na Macu attention w 6 z 24 warstw liczą własne kernele FA llama.cpp |

**Problem.** MLC kompiluje ten sam model na CUDA, ROCm, Metal, Vulkan, OpenCL i WebGPU, a FlashInfer działa tylko na CUDA sm80+ ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)). Paged KV cache ([T3](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)) potrzebuje więc kerneli attention czytających K/V przez tablicę stron na każdym z tych GPU, przy różnych limitach wątków na blok i pamięci współdzielonej.

**Mechanizm.**

1. [#1570](https://github.com/mlc-ai/mlc-llm/pull/1570): `TIRPagedKVCache` w `python/mlc_chat/nn/kv_cache.py` z kernelami TIR (TensorIR, pętlowy IR kerneli w TVM) kompilowanymi dla targetu: prefill, decode, RoPE w miejscu i zapis do stron; początkowo tylko fp16. Strony mają układ `[num_pages, 2 (K/V), h_kv, page_size, d]`, tablica stron jest w formie CSR.
2. Prefill: 16 trwałych CTA (blok wątków) × `h_kv`, 4 warpy po 32 wątki. Kafel to `tile_x` wierszy par (token, głowa zapytania), wiersz i to token `i // group_size`, więc jeden kafel K/V w shared memory obsługuje całą grupę GQA. Online softmax z `exp2`, wynik O w rejestrach float32.
3. Decode: siatka (batch, `h_kv`); `bdx` po wymiarze głowy, `bdy` = rozmiar grupy GQA, `bdz` dzieli sekwencję KV, a częściowe wyniki łączy shared memory (split-K w jednym CTA). [#1698](https://github.com/mlc-ai/mlc-llm/pull/1698): do 512 wątków na CTA. [#2289](https://github.com/mlc-ai/mlc-llm/pull/2289): K i V w jednym bloku ładowania (jedna bariera zamiast dwóch), iloczyny Q·K w float32 w `QK_local`.
4. Strojenie pod target: [#1817](https://github.com/mlc-ai/mlc-llm/pull/1817) i [#1822](https://github.com/mlc-ai/mlc-llm/pull/1822) pilnują limitu WebGPU („`bdx * bdy * bdz <= 256`”), a `check_thread_limits` przerywa kompilację zamiast błędu dopiero w przeglądarce. OpenCL na Androidzie: [#1915](https://github.com/mlc-ai/mlc-llm/pull/1915) 64 wątki i `TILE_SIZE_PER_BDX` 1, [#2216](https://github.com/mlc-ai/mlc-llm/pull/2216) 256, [#2289](https://github.com/mlc-ai/mlc-llm/pull/2289) 256 przy `H_kv < 8`, inaczej 512. Presety Adreno ([#2141](https://github.com/mlc-ai/mlc-llm/pull/2141), [#2785](https://github.com/mlc-ai/mlc-llm/pull/2785)) ustawiają `max_threads_per_block` 512.
5. [#2827](https://github.com/mlc-ai/mlc-llm/pull/2827): ten sam kafelkowy kernel dla attention bez stron (enkoder CLIP, fallback `op_ext.attention`) zamiast matmul → softmax → matmul z macierzą wyników [b, h, s, s].

W HEAD kernele są w TVM (`tvm.relax.frontend.nn.llm.kv_cache`, od [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857)), a `dispatch_kv_cache_creation.py` buduje `kv_cache.TIRPagedKVCache(target=...)` dla każdego targetu; ich dalsza ewolucja jest poza tą historią. W tej historii wiązania wątków są tylko GPU.

**Efekt.**

- Commit c5801409 (decode, sprzęt niepodany): „Improved tir schedule of page attention (It improved 30% to this function)”; PR #2289 pisze „It improved 40% to this function”.
- PR #2216 (urządzenie i model niepodane): „It improves 2x time for tir based page attention for opencl adreno.”
- Pozostałe commity i PR nie podają pomiarów (#1698: „This PR makes the kernel faster”).

**Koszty i ograniczenia.** Stałe są dobierane ręcznie dla każdego backendu, bez strojenia automatycznego. Stary kod Androida „generates incorrect code when tile_size_per_bdx=1 on Android” (#1915). #2827 liczył stałe kafla dla `Target("cuda")` bez względu na target. Rozmiar strony jest od [#1599](https://github.com/mlc-ai/mlc-llm/pull/1599) przypięty do 16 ([T15](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)).

**Jak przenieść do innych silników.** Jedno źródło kernela z limitami czytanymi z opisu targetu (maksimum wątków, pamięć współdzielona) i kontrolą tych limitów przy kompilacji, a nie przy uruchomieniu. Wszystkie głowy zapytań jednej grupy GQA w jednym bloku, który raz ładuje kafel K/V.

**Przydatność dla unpolar.** Brak. Kernele są związane z wątkami GPU, a iOS liczy w unpolar na CPU; MLC na iOS używa tych kerneli na Metalu (preset `iphone:generic`: 256 wątków, 32 KB shared memory), czyli drogą, której unpolar zabrania. Na Macu attention to 6 z 24 warstw `qwen35`, liczone kernelami FA backendu Metal llama.cpp ([raport llama.cpp, T54](ggml-org--llama.cpp.md#t54-flashattention-na-metalu-pomijanie-zamaskowanych-bloków-i-strojenie-fa-vec-dla-rodzin-gpu-apple)). Jedyne liczby z MLC dotyczą decode (#2289) i Adreno (#2216), a nie prefillu na GPU Apple.

### T5. Silnik serwujący z continuous batching i funkcjami modelu dla batcha

![T5: Silnik serwujący z continuous batching i funkcjami modelu dla batcha](mlc-ai--mlc-llm/t5.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`d8541050cb42`](https://github.com/mlc-ai/mlc-llm/commit/d8541050cb42c1c026265c878c94193057876a4d) wprowadzenie w starym flow: Llama z `--enable-batching`, [`7239a91d4319`](https://github.com/mlc-ai/mlc-llm/commit/7239a91d4319d57307466bfe3ebf159b6eb82d37) przeniesienie do SLM: `batch_prefill` i `batch_decode` na paged KV cache, [`dfcc5b20d61f`](https://github.com/mlc-ai/mlc-llm/commit/dfcc5b20d61f3117ac3ac683c56f1000a75db9e1) wprowadzenie silnika C++ `cpp/serve/engine.cc`, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starego flow razem ze ścieżką z #1048 |
| PR | [#1048](https://github.com/mlc-ai/mlc-llm/pull/1048), [#1520](https://github.com/mlc-ai/mlc-llm/pull/1520), [#1075](https://github.com/mlc-ai/mlc-llm/pull/1075), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: unpolar liczy jeden element naraz i ma jedną sekwencję na `llama_decode`, a niczego nie generuje; nawet aplikacja iOS samego MLC ustawia `mode: interactive`, czyli `max_num_sequence = 1` |

**Problem.** Serwer dostaje żądania w różnych chwilach i o różnej długości, a stary ChatModule MLC (`cpp/llm_chat.cc`) obsługiwał jedną rozmowę naraz. Continuous batching (dokładanie i zdejmowanie żądań z batcha w każdym kroku) wymaga funkcji modelu ze zmienną liczbą sekwencji i KV cache, który trzyma je obok siebie.

**Mechanizm.**

1. [#1048](https://github.com/mlc-ai/mlc-llm/pull/1048) (2023-10, stary flow): Llama zbudowana z `--enable-batching` używa `LlamaPagedAttention`, które woła `vm.builtin.paged_attention_kv_cache_append` i `..._attention`, obok ścieżki jednej sekwencji. PR: „currently the built library with batching enabled is not runnable”, bo kernel paged attention miał przyjść później.
2. [#1520](https://github.com/mlc-ai/mlc-llm/pull/1520) (2024-01-04, flow SLM): Llama eksportuje `batch_prefill` i `batch_decode` nad `PagedKVCache` albo `FlashInferPagedKVCache` ([T3](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)). `--max-batch-size` (domyślnie 80) ogranicza symboliczny `batch_size` w statycznym planie pamięci ([T8](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych)).
3. [#1075](https://github.com/mlc-ai/mlc-llm/pull/1075) (wmergowany 2024-01-12 z gałęzią serwującą #1592): silnik C++. Żądania trafiają do kolejki `waiting`. `Step()` obsługuje anulowania, potem prefill żądania z początku kolejki (prefill ma pierwszeństwo), a gdy nie ma czego prefillować, jeden decode wszystkich działających żądań. Gdy decode się nie mieści (`CanDecode`: `current_total_seq_len + n < max_total_sequence_length`), ostatnie działające żądanie jest wywłaszczane przez recompute: wraca na początek kolejki z wejściem równym promptowi i zatwierdzonym tokenom.
4. HEAD: `EngineImpl::Step` przechodzi po liście `actions_` i wykonuje pierwszą akcję, która przetworzy jakieś żądanie. W trybie zwykłym lista to {`NewRequestPrefill`, `BatchJumpForward`, `BatchDecode`} (`engine_actions/action_commons.cc`). Domyślne `max_num_sequence` w `cpp/serve/config.cc`: tryb local min(4, `max_batch_size` modelu), interactive 1, server `max_batch_size`. Dalsze kroki to [T6](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach), [T7](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji) i [T13](#t13-hybrid-prefill-tokeny-decode-doklejane-do-batcha-prefill).
5. [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) (2024-03-11) usunął stary flow razem z wersją z #1048.

Silnik działa na wszystkich targetach natywnych, także na iOS; build WebGPU nie kompiluje `cpp/serve`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wywłaszczenie przez recompute powtarza prefill wywłaszczonego żądania. Funkcje batchowe mają dynamiczny wymiar batcha, więc kernele są ogólne; ucieczką dla jednej sekwencji jest [T21](#t21-osobne-funkcje-prefill-i-decode-dla-jednej-sekwencji). Interpretacja: w trybie interactive (`max_num_sequence = 1`, przypadek czatu na urządzeniu) silnik sprowadza się do prefillu i decode jednej sekwencji, a liczy się wtedy narzut hosta na krok ([T25](#t25-mniejszy-narzut-cpu-w-pętli-silnika-zapamiętane-uchwyty-funkcji-i-odroczone-obliczenia)).

**Jak przenieść do innych silników.** Pętla kroków: prefill nowych żądań, jeśli mieszczą się ich strony KV, w przeciwnym razie jeden decode wszystkich działających; brak miejsca rozwiązuje wywłaszczenie z ponownym prefillem. Warunkiem jest paged KV cache i funkcje modelu ze zmiennym wymiarem batcha.

**Przydatność dla unpolar.** Brak. unpolar decyduje jeden element naraz na szeregowym executorze, a w jednym `llama_decode` jest zawsze jedna sekwencja (więcej niż jedna jest wykluczona, PERF-08). `n_seq_max` 2 służy stanowi elementu i kopii dla pytania, a decode nie ma wcale. Aplikacja iOS samego MLC (`ios/MLCSwift/Sources/Swift/LLMEngine.swift`) ładuje model z `"mode": "interactive"`, czyli z jedną sekwencją. Odpowiednik w llama.cpp, sloty serwera ([raport llama.cpp, T69](ggml-org--llama.cpp.md#t69-serwer-sloty-continuous-batching-ponowne-użycie-prefiksu-i-prompt-cache-w-ram)), też leży poza unpolar.

### T6. Batchowany prefill ragged z logitami tylko na wskazanych pozycjach

![T6: Batchowany prefill ragged z logitami tylko na wskazanych pozycjach](mlc-ai--mlc-llm/t6.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`cd7166564041`](https://github.com/mlc-ai/mlc-llm/commit/cd7166564041e4733a8a904af9fc8698b738ab3c) wprowadzenie w starym flow: `prefill_with_embed` z `logit_positions`, [`7239a91d4319`](https://github.com/mlc-ai/mlc-llm/commit/7239a91d4319d57307466bfe3ebf159b6eb82d37) przeniesienie do SLM: `batch_forward` z `op.take`, [`61b5d6031262`](https://github.com/mlc-ai/mlc-llm/commit/61b5d603126259a0e2e03bc15e907137992be88a) wprowadzenie w silniku: kilka żądań w jednym `batch_prefill`, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starego flow z wersją z #1233, [`ac4252a2a4b1`](https://github.com/mlc-ai/mlc-llm/commit/ac4252a2a4b168d8c4323d2ae3a0f379afd71a16) rozszerzenie: sub-batche w silniku embeddingów |
| PR | [#1233](https://github.com/mlc-ai/mlc-llm/pull/1233), [#1520](https://github.com/mlc-ai/mlc-llm/pull/1520), [#1250](https://github.com/mlc-ai/mlc-llm/pull/1250), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#3436](https://github.com/mlc-ai/mlc-llm/pull/3436) |
| unpolar | **częściowa**: pakowanie wielu sekwencji jest wykluczone, a wycinanie wierszy wyjściowych b12110 już ma; zostaje rezerwacja wierszy logitów (`n_outputs_max = 1`, 10,24 MB przy `n_ubatch` 64), krok opisany już w analizie ExecuTorch, karta O10 |

**Problem.** Prefill kilku żądań po kolei uruchamia każdy kernel osobno dla krótkich wejść. Jedno wywołanie dla wszystkich wymaga wejścia z sekwencjami różnej długości (ragged), a z każdej sekwencji potrzebny jest tylko wiersz ostatniego tokenu; projekcja na słownik (LM head) dla wszystkich tokenów marnowałaby obliczenia i pamięć.

**Mechanizm.**

1. [#1233](https://github.com/mlc-ai/mlc-llm/pull/1233) (2023-11, stary flow): `prefill_with_embed` przyjmuje sklejone embeddingi `(1, total_seq_len, hidden)` z `nseq` sekwencji i `logit_positions (nseq,)`. `relax.op.take(hidden_states, logit_positions, axis=1)` przed `lm_head` zostawia jeden wiersz na sekwencję. Ten sam PR dzieli attention na `attention_prefill` i `attention_decode`, wybierane przy kompilacji po `q_len == 1`.
2. [#1520](https://github.com/mlc-ai/mlc-llm/pull/1520): w HEAD `batch_forward` (`python/mlc_llm/model/llama/llama_model.py`) liczy wszystkie warstwy i końcową RMSNorm dla wszystkich wierszy, potem `op.take(hidden_states, logit_positions, axis=1)` i `get_logits`. Qwen3.5 (`_forward` w `qwen35_model.py`) robi to samo.
3. [#1250](https://github.com/mlc-ai/mlc-llm/pull/1250) (2024-01-12): silnik bierze żądania z kolejki w kolejności FIFO, dopóki `CanPrefill` jest spełnione, i woła `batch_prefill` raz na model. W HEAD `GetRequestStateEntriesToPrefill` i `HasPrefillSpace` (`engine_actions/batch_prefill_base.cc`) wymagają: (running + prefill) × spec_factor ≤ min(`max_num_sequence`, `prefill_chunk_size`), suma tokenów ≤ `prefill_chunk_size`, strony KV + batch ≤ wolne strony oraz `current_total_seq_len + total_input_length + 8 * new_batch_size <= max_total_sequence_length` (8 tokenów zapasu na decode, bez zmian od #1250).
4. `Model::BatchPrefill` (`cpp/serve/model.cc`) wpisuje `logit_pos[i]` = skumulowany koniec sekwencji i − 1 do prealokowanej tablicy `logit_pos_arr_` o rozmiarze `max_num_sequence`, a embeddingi wszystkich żądań leżą w jednym buforze pod przesunięciami ([T58](#t58-bufory-runtime-prealokowane-w-maksymalnym-kształcie-i-używane-przez-widoki)).
5. [#3436](https://github.com/mlc-ai/mlc-llm/pull/3436) (2026-03): silnik embeddingów (`_build_sub_batches` w `serve/embedding_engine.py`) pakuje kolejne teksty do sumy `prefill_chunk_size`; tekst dłuższy niż chunk idzie osobno, kolejność zostaje.

Pamięć: `AttachVariableBounds` daje `seq_len = prefill_chunk_size` i `batch_size = max_batch_size`, a `logit_positions` ma kształt `["batch_size"]`. Interpretacja: wiersze logitów w `batch_prefill` są planowane na liczbę sekwencji, a nie na liczbę tokenów chunka. `config.cc` szacuje też bufor procesora logitów jako `max_num_sequence * vocab_size * 16.125` B.

**Efekt.**

- PR #3436 (MacBook M1 Pro 16 GB, silnik embeddingów) opisuje problem, który naprawia: „When total tokens in a batch exceed `prefill_chunk_size (2048 in my case)`, `_embed_decoder()` falls back to sequential processing for **ALL** texts, causing a throughput cliff (53 → 4 texts/s at batch_size=64)”. Wynik po poprawce jest tylko na wykresach, bez liczby w tekście.
- #1233 i #1250 piszą o wyższej przepustowości bez liczb.

**Koszty i ograniczenia.** Przyjmowanie FIFO zatrzymuje się na pierwszym żądaniu, które się nie mieści (head-of-line blocking). Zysk wymaga kilku czekających żądań, które dzielą jeden budżet `prefill_chunk_size`. Końcowa norma liczy się dla wszystkich wierszy przed `take`. Interpretacja (niesprawdzona w działaniu): dla hybrydy Qwen3.5 `batch_prefill` pakuje wszystkie sekwencje w `(1, total_len)`, a warstwa Gated DeltaNet prosi `RNNState` o stan `(b=1, ...)`, więc kilka sekwencji w jednym prefillu przeszłoby przez jedną rekurencję ponad granicą sekwencji. Model LFM2 ([`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f)) ogranicza `max_batch_size` do 1, bo „the conv state cannot be carried through a packed multi-sequence prefill”; Qwen3.5 takiego limitu nie ma (stan hybrydy: [T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

**Jak przenieść do innych silników.** Skleić sekwencje w jeden tensor wierszy, podać pozycje ich ostatnich tokenów i wyciąć te wiersze przed LM head. Pamięć na logity planować według liczby wyjść, nie liczby tokenów. Warstwy rekurencyjne wymagają osobnego stanu na sekwencję i granic sekwencji w kernelu.

**Przydatność dla unpolar.** Częściowa. Z dwóch części techniki pakowanie wielu sekwencji w jednym wywołaniu jest wykluczone (jedna sekwencja na `llama_decode`, PERF-08). Wiersze wyjściowe b12110 już wycina, i to wcześniej niż MLC: `inp_out_ids` i `ggml_get_rows` stoją przed końcową normą, a w `qwen35` po bloku attention warstwy 23 ([raport llama.cpp, T8](ggml-org--llama.cpp.md#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)). Zostaje jedna różnica: MLC planuje wiersze logitów według liczby sekwencji, a b12110 rezerwuje graf na min(`n_ubatch`, `n_outputs_max`) wierszy, przy domyślnym 0 na cały ubatch, czyli 40 000 × 64 × 4 B = 10,24 MB przy `n_ubatch` 64 (analiza ExecuTorch w tym katalogu). Ten krok opisują już tamte analizy; MLC nie dodaje nowego. Kroki:

1. W `BasalRuntime` ustawić `n_outputs_max = 1` w `llama_context_params` i sprawdzić, że prefill stanu elementu nie oznacza żadnego tokenu jako wyjścia, a prefill pytania tylko ostatni.
2. Na iPhone Air zmierzyć trzy świeże procesy dla `n_ubatch` 64 i 128 oraz `n_outputs_max` 0 i 1: log `compute buffer size`, pik `phys_footprint`, ms na element. Odczyty mają być identyczne z buildem b12110, bo zmienia się tylko rezerwacja.
3. Odzyskany margines przeznaczyć na większy `n_ubatch` ([T7](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji), karta O10).

### T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji

![T7: Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](mlc-ai--mlc-llm/t7.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`b4ba7ca9a337`](https://github.com/mlc-ai/mlc-llm/commit/b4ba7ca9a337f64838083fd64fdc7ff52fd0a6de) rozszerzenie: chunking promptu z Mistrala na wszystkie modele, `--prefill-chunk-size`, [`b7416c0297da`](https://github.com/mlc-ai/mlc-llm/commit/b7416c0297dae281a12aa0c94051b53ea2d09404) wprowadzenie w silniku: input chunking, [`23636e5c0f4e`](https://github.com/mlc-ai/mlc-llm/commit/23636e5c0f4ede72e143ed1168a22860b814a59b) strojenie: domyślnie min(kontekst, 2048), [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunięcie ChatModule z pętlą chunków starego flow, [`66fd62df1b68`](https://github.com/mlc-ai/mlc-llm/commit/66fd62df1b68d1182623d7a934469ecbfa61422c) strojenie: domyślnie min(kontekst, 8192), [`967fb76cbcd2`](https://github.com/mlc-ai/mlc-llm/commit/967fb76cbcd2709eed24a5e73f2a0ee79049e5a5) strojenie: DeepSeek z 2048 na 8192 |
| PR | [#1280](https://github.com/mlc-ai/mlc-llm/pull/1280), [#2069](https://github.com/mlc-ai/mlc-llm/pull/2069), [#2278](https://github.com/mlc-ai/mlc-llm/pull/2278), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440), [#2917](https://github.com/mlc-ai/mlc-llm/pull/2917), [#3009](https://github.com/mlc-ai/mlc-llm/pull/3009) |
| unpolar | **częściowa**: odpowiednikiem jest `n_ubatch` w llama.cpp, który unpolar już ustawia (64 zamiast 128, bo 128 zostawia 2,32 MB marginesu); MLC nie dodaje mechanizmu, a otwarty krok to karta O10 |

**Problem.** Bez podziału promptu jeden forward musi pomieścić aktywacje i bufory attention dla całego promptu. MLC planuje pamięć statycznie przy kompilacji, na górną granicę wymiaru `seq_len`, więc długi kontekst oznacza duży plan nawet dla krótkich wejść. Do listopada 2023 prompt dzielił tylko Mistral z oknem przesuwnym (`sliding_window_chunk_size`), a do kwietnia 2024 silnik odrzucał każde żądanie o długości co najmniej `prefill_chunk_size`.

**Mechanizm.**

1. [#1280](https://github.com/mlc-ai/mlc-llm/pull/1280) (2023-11): chunking działa dla wszystkich modeli jako `--prefill-chunk-size`. Pętla `PrefillStep` starego ChatModule wołała `ForwardTokens` po kolei dla chunków. Rozmiar chunka ogranicza skompilowany `seq_len` i trafia do metadanych modelu. Pętlę usunięto razem z ChatModule ([#2440](https://github.com/mlc-ai/mlc-llm/pull/2440), 2024-05).
2. [#2069](https://github.com/mlc-ai/mlc-llm/pull/2069) (2024-04): input chunking w silniku. Przedtem silnik odrzucał żądanie z `input_total_length >= prefill_chunk_size`, potem tylko z `>= max_single_sequence_length`. Przyjmowanie próbuje całego wejścia (Attempt 1), potem części mieszczącej się w pozostałym budżecie (Attempt 2). `ChunkPrefillInputData` tnie wejście, reszta zostaje w `mstate->inputs`, żądanie zostaje w kolejce `waiting`, a dopóki wejście się nie skończy, żaden token nie jest losowany (HEAD: `batch_prefill_base.cc`).
3. Granica pamięci: `AttachVariableBounds` ustawia `seq_len = prefill_chunk_size` ([T8](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych)), więc ta wartość wyznacza bufor embeddingów, pomocniczy workspace KV i wszystkie aktywacje prefillu. [#2278](https://github.com/mlc-ai/mlc-llm/pull/2278): „When the number is large, our memory planning during model compilation will allocate a lot memory. Given we have support for input chunking, we can reduce the prefill chunk size to a small value to save runtime memory.”
4. Wartości domyślne: [#2278](https://github.com/mlc-ai/mlc-llm/pull/2278) min(`context_window_size`, 2048) w 14 konfiguracjach modeli; [#2917](https://github.com/mlc-ai/mlc-llm/pull/2917) min(`context_window_size`, 8192) w 20 plikach i `--max-batch-size` z 80 na 128, bez uzasadnienia w PR; [#3009](https://github.com/mlc-ai/mlc-llm/pull/3009) DeepSeek na 8192, „just the same as other models”. W HEAD Llama i DeepSeek mają min(kontekst, 8192), Qwen3.5 min(kontekst, 2048). Silnik (`cpp/serve/config.cc`) bierze w trybach local i interactive min(maksimum modelu, `max_total_sequence_length`, `max_single_sequence_length`), w trybie server maksimum modelu, i szacuje bufor modelu wzorem `prefill_chunk_size * 4 + max_num_sequence * 4 + (prefill_chunk_size * 2 + max_num_sequence) * hidden_size * 2`.

**Efekt.**

- PR #1280 (sprzęt niepodany): „with `max_seq_len = 4096` llama goes from roughly 9GB to 6GB of VRAM consumption (chunk_size=128)”.
- Pozostałe commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Mniejszy chunk to mniejszy plan pamięci i krótszy pojedynczy krok, ale więcej kroków: każdy czyta wszystkie wagi od nowa, więc przepustowość prefillu długich promptów spada. Granica jest wkompilowana w bibliotekę, więc wartość w czasie działania nie może jej przekroczyć. Podniesienie domyślnej wartości do 8192 w 20 modelach (#2917) zwiększyło ich pamięć tymczasową, bo workspace rośnie liniowo z `prefill_chunk_size`.

**Jak przenieść do innych silników.** Oddzielić „ile tokenów liczy jeden forward” od „jak długi może być prompt”. Pamięć aktywacji planować na rozmiar chunka, a scheduler niech tnie prompt i nie losuje tokenu, dopóki wejście się nie skończy. Rozmiar chunka wybierać jako minimum limitów kontekstu i pamięci.

**Przydatność dla unpolar.** Częściowa. llama.cpp ma ten sam podział: `n_batch` to logiczny rozmiar wywołania, `n_ubatch` fizyczny rozmiar forwardu, a bufor obliczeń jest rezerwowany na `n_ubatch`. unpolar już go używa jako dźwigni pamięci: na iPhone Air pik wynosi 118,93 MB przy `n_ubatch` 64 (11,1 MB marginesu) i 127,68 MB przy 128 (2,32 MB), a 128 jest szybszy o 13% przy dziesięciu pytaniach i o 5,4% przy jednym pytaniu, które zadaje iOS (M27i). Interpretacja: na iOS każdy MUL_MAT wag w ubatchu od 32 tokenów dekwantyzuje całą macierz Q8_0 do F32 ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), więc element około 960 tokenów przy 64 płaci tę dekwantyzację 15 razy, a przy 128 osiem razy. Rekurencji Gated DeltaNet na CPU rozmiar ubatcha nie skraca, bo liczy token po tokenie. MLC nie daje tu nowego mechanizmu, tylko potwierdza zależność pamięć–rozmiar chunka. Kroki karty O10:

1. Najpierw odzyskać pamięć bez zmiany odczytów: `n_outputs_max = 1` ([T6](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach)).
2. Na iPhone Air zmierzyć trzy świeże procesy dla `n_ubatch` 64, 96 i 128: pik `phys_footprint`, ms na element (osobno prefill stanu i pytanie) oraz odczyty w granicy 0,01 od buildu b12110 (64 i 128 różnią się dziś o 1,781e-03).
3. Wybrać największy `n_ubatch`, który mieści się pod 130 MB z marginesem ustalonym dla iOS.

### T8. Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych

![T8: Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych](mlc-ai--mlc-llm/t8.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`4ebfba9394ea`](https://github.com/mlc-ai/mlc-llm/commit/4ebfba9394ea3ac9facc1d31477afee3e98cf0c8) wprowadzenie: `LiftTIRGlobalBufferAlloc`, [`fab448673169`](https://github.com/mlc-ai/mlc-llm/commit/fab448673169f7d9f2b7e9a7eebb5d57fd50059b) rozszerzenie: `max_vocab_size` i `max_batch_size` jako granice, [`0a253741dbd6`](https://github.com/mlc-ai/mlc-llm/commit/0a253741dbd647660acbe95b152263fc7025ac28) przeniesienie passu do potoku `mlc_llm`, [`11daf9a6ef51`](https://github.com/mlc-ai/mlc-llm/commit/11daf9a6ef514660e1c97da83057c84e629a1aa4) rozszerzenie: wymiary jako `SizeVar`, [`c1092642b418`](https://github.com/mlc-ai/mlc-llm/commit/c1092642b418303a53cd89f51f6133938cc29b66) rozszerzenie: planowanie wyjść o dynamicznym kształcie, [`65e4a56ddb39`](https://github.com/mlc-ai/mlc-llm/commit/65e4a56ddb3939bf3746a132b087d4a905bd4cf4) rozszerzenie: `tir_non_negative_var`, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) ograniczenie: na CPU bez podnoszenia alokacji z kerneli |
| PR | [#184](https://github.com/mlc-ai/mlc-llm/pull/184), [#1076](https://github.com/mlc-ai/mlc-llm/pull/1076), [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150), [#1432](https://github.com/mlc-ai/mlc-llm/pull/1432), [#1604](https://github.com/mlc-ai/mlc-llm/pull/1604), [#2125](https://github.com/mlc-ai/mlc-llm/pull/2125), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116) |
| unpolar | **częściowa**: llama.cpp też rezerwuje bufor obliczeń raz, dla najgorszego kształtu grafu; z MLC przenosi się tylko dobór granic, a w b12110 luźna jest granica wierszy logitów (przy domyślnym `n_outputs_max = 0` cały ubatch, 10,24 MB przy `n_ubatch` 64) |

**Problem.** Funkcje modelu mają wymiary dynamiczne: długość chunka prefillu, łączną długość kontekstu, batch, słownik. Bez górnych granic planer pamięci nie może przydzielić tensorów z góry, więc runtime alokuje w trakcie działania, a pamięć może rosnąć z kolejnymi kształtami. Bufory, które harmonogramy kerneli tworzą wewnątrz kerneli, są dla planera niewidoczne.

**Mechanizm.** Plan liczy `StaticPlanBlockMemory` z TVM: tensory o rozłącznych czasach życia dzielą pamięć, a wymiar dynamiczny planuje się na jego górną granicę. W HEAD (`compiler_pass/pipeline.py`) faza 0 dopina `AttachVariableBounds` i `AttachMemoryPlanAttr`, a przy obniżaniu do VM kolejność to `LiftTIRGlobalBufferAlloc` (poza `llvm`), `StaticPlanBlockMemory`, `AttachMetadataWithMemoryUsage`, `KillAfterLastUse`.

1. [#184](https://github.com/mlc-ai/mlc-llm/pull/184): `LiftTIRGlobalBufferAlloc` zamienia globalne `alloc_buffer` wewnątrz zaplanowanych PrimFunc (scratch harmonogramu) na dodatkowe wyjścia `call_tir`, więc należą do planera Relax i są reużywane. Gdy symbolicznych wymiarów nie da się powiązać, pass rezygnuje. [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150) przeniósł go do potoku `mlc_llm`, a od [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116) jest pomijany na CPU.
2. [#1076](https://github.com/mlc-ai/mlc-llm/pull/1076): argumenty `max_vocab_size` (domyślnie 40000) i `max_batch_size` (w kodzie domyślnie 80, choć opis mówi „currently set as 256”) zasilają `tir_var_upper_bound`. W HEAD `AttachVariableBounds` dostaje z `_get_variable_bounds` `total_seq_len = context_window_size`, `seq_len = prefill_chunk_size` i `batch_size = max_batch_size` (dla sliding window `rolling_cache_len` i `kv_seq_len`), a od [#2125](https://github.com/mlc-ai/mlc-llm/pull/2125) też `tir_non_negative_var = ["vocab_size"]`.
3. [#1432](https://github.com/mlc-ai/mlc-llm/pull/1432): wymiary w starym flow jako `tvm.tir.SizeVar`: „Struct info inference can benefit from the implicit >= 0 bound of SizeVar.” Pliki zniknęły ze starym flow; HEAD pisze `T.dynamic` i atrybut nieujemności.
4. [#1604](https://github.com/mlc-ai/mlc-llm/pull/1604): atrybut `relax.memory_plan_dynamic_func_output` na każdej funkcji, więc wyjścia o dynamicznym kształcie też trafiają do planu (działa od apache/tvm#16111).

**Efekt.** Commity i PR nie podają pomiarów. #184 pisze tylko „Confirmed its effect on RedPajama.”, a #1604 podaje cel: „our memory allcoation is completely static after stablized. So we will not be worried about continuing memory usage growth, and can allocate more memory for KV cache.”

**Koszty i ograniczenia.** Pamięć jest planowana na granicę, nie na faktyczny rozmiar, więc `prefill_chunk_size` wprost wyznacza pamięć aktywacji ([T7](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)). Granica jest wkompilowana w bibliotekę i runtime jej nie przekroczy. Na CPU scratch kerneli zostaje poza planem. Wynik planu zasila estymator pojemności KV ([T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal)).

**Jak przenieść do innych silników.** Każdy wymiar dynamiczny dostaje jawną górną granicę, plan liczy się raz na tę granicę, a scratch kernela staje się tensorem planu, nie prywatną alokacją.

**Przydatność dla unpolar.** Częściowa. llama.cpp działa tu podobnie: bufor obliczeń (ggml-alloc) jest rezerwowany raz, dla grafu w najgorszym kształcie ubatcha. Sam mechanizm MLC nic więc nie dodaje; liczy się dobór granic. W MLC `seq_len` ogranicza `prefill_chunk_size`, a w unpolar odpowiada mu `n_ubatch` (64 albo 128, karta O10). Interpretacja (za analizą ExecuTorch w tym katalogu): luźna w b12110 jest granica wierszy logitów. Przy domyślnym `n_outputs_max = 0` rezerwacja obejmuje cały ubatch: 40 000 × 64 × 4 B = 10,24 MB przy `n_ubatch` 64, czyli rząd pozycji „compute buffer 9,9 MB” z ledgera. Odpowiednik scratchu poza planem to w unpolar 26,9 MB „Accelerate scratch”, ale tam właściwą drogą jest karta O07 (iloczyny int8 bez dekwantyzacji do F32), nie planowanie. Kroki:

1. W `BasalRuntime` ustawić `n_outputs_max = 1` (ten sam krok co w analizie ExecuTorch) i dla `n_ubatch` 64 i 128 zapisać rozmiar bufora obliczeń z logu ładowania, jak raport `memory_usage` w MLC.
2. Na iPhone Air zmierzyć trzy świeże procesy: pik `phys_footprint`, ms na element, odczyty w granicy 0,01 od stock b12110 (powinny być identyczne, bo zmienia się tylko rezerwacja).
3. Odzyskany margines przeznaczyć na `n_ubatch` 128 (karta O10).

### T9. Sampler na GPU: CUDA, Vulkan, Metal i WebGPU

![T9: Sampler na GPU: CUDA, Vulkan, Metal i WebGPU](mlc-ai--mlc-llm/t9.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`b345a9e10881`](https://github.com/mlc-ai/mlc-llm/commit/b345a9e10881deeed6e5297c076328c3ad27c074) thrust dla sort i scan na CUDA, [`5b8c529e9704`](https://github.com/mlc-ai/mlc-llm/commit/5b8c529e9704abd09b0432da6dcb4b013fdf43b1) wprowadzenie: `GPUSampler` tylko na CUDA, [`651c2a0c295a`](https://github.com/mlc-ai/mlc-llm/commit/651c2a0c295a85fe70469382c297b4de4e2ea4f3) rozszerzenie: weryfikacja draftu na GPU, [`3cb2ee83324d`](https://github.com/mlc-ai/mlc-llm/commit/3cb2ee83324dca47e7490209484b0a314372145d) rozszerzenie: kernel samplingu FlashInfer, [`b18284bfcf87`](https://github.com/mlc-ai/mlc-llm/commit/b18284bfcf87062109bf56cc159af0aae57eab35) rozszerzenie na Vulkan, [`d6f7a58e9c85`](https://github.com/mlc-ai/mlc-llm/commit/d6f7a58e9c85dcbddc542aa4da656ea10af6a104) poprawka: FlashInfer tylko od compute capability 8, [`9fa51dbb7d59`](https://github.com/mlc-ai/mlc-llm/commit/9fa51dbb7d59a0bf99670d32260fa80f09c60a1e) rozszerzenie na Metal, [`862a73116ef5`](https://github.com/mlc-ai/mlc-llm/commit/862a73116ef58241e85dd1f09e30c8e8f8f8f6af) rozszerzenie na WebGPU (dwie funkcje) |
| PR | [#1866](https://github.com/mlc-ai/mlc-llm/pull/1866), [#1934](https://github.com/mlc-ai/mlc-llm/pull/1934), [#2198](https://github.com/mlc-ai/mlc-llm/pull/2198), [#2224](https://github.com/mlc-ai/mlc-llm/pull/2224), [#2368](https://github.com/mlc-ai/mlc-llm/pull/2368), [#2502](https://github.com/mlc-ai/mlc-llm/pull/2502), [#3349](https://github.com/mlc-ai/mlc-llm/pull/3349), [#3365](https://github.com/mlc-ai/mlc-llm/pull/3365) |
| unpolar | **brak**: unpolar nie próbkuje tokenów, tylko liczy softmax po kilku logitach kodów opcji, a GPU jest na iOS zabronione |

**Problem.** Sampler na CPU ([T61](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję)) w każdym kroku decode kopiuje z GPU na hosta całe wiersze prawdopodobieństw (n, V) float32, gdzie V to rozmiar słownika (przy V = 128k to 512 KB na sekwencję), i tam je sortuje. Sampler na GPU zostawia te wiersze na urządzeniu i zwraca hostowi tylko identyfikatory tokenów.

**Mechanizm.**

1. Pass `AttachGPUSamplingFunc` (`python/mlc_llm/compiler_pass/attach_sampler.py`) dokłada do biblioteki modelu funkcje zbudowane na opach samplingu TVM (apache/tvm#16575): `multinomial_from_uniform` (odwrotna dystrybuanta, jedna liczba losowa na próbkę), `argsort_probs`, `sample_with_top_p`, `sampler_take_probs` (wartości logprob), `sampler_verify_draft_tokens` (#2198, [T11](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)) i `renormalize_by_top_p` ([T62](#t62-top-p-przez-wyszukiwanie-pivota-zamiast-sortowania)). W HEAD pass działa dla `cuda`, `vulkan`, `metal` i `webgpu`. WebGPU dostaje tylko `argsort_probs` i `sample_with_top_p`, czyli funkcje, które „do not contain unsupported types (such as i8s)” (#3365).
2. Runtime `cpp/serve/sampler/gpu_sampler.cc`: liczby losowe losuje CPU, osobno dla każdego żądania, i kopiuje je H2D (z hosta na urządzenie) razem z indeksami próbek. Bez top-p i bez logprobs wystarcza jeden kernel multinomial, bez sortowania. Z top-p decode woła `BatchRenormalizeProbsByTopP`, a potem `BatchSampleTokensWithProbAfterTopP`; argsort jest potrzebny tylko przy logprobs. Na hosta wracają tablice int32 z tokenami (opcjonalnie top-5 logprob). Bufory pomocnicze są prealokowane na `max_num_sample`.
3. [#2224](https://github.com/mlc-ai/mlc-llm/pull/2224): jeśli zarejestrowana jest `flashinfer.sampling.parallel_sampling_from_prob`, zastępuje multinomial, ale tylko bez top-p („We integrate the one without top-p for now”). Od #2502 wymaga urządzenia CUDA z compute capability co najmniej 8.
4. Wybór w czasie działania: `Sampler::SupportGPUSampler` (`cpp/serve/sampler/sampler.h`) zwraca true dla CUDA, Vulkan i Metal. ROCm, OpenCL i CPU (`llvm`) zostają przy samplerze CPU. Metal dostał sampler GPU dopiero 2025-09-25 (#3349). Interpretacja: do tej daty także aplikacja iOS (silnik na Metal) próbkowała na CPU, a funkcje dla WebGPU służą runtime'owi WebLLM spoza tego repozytorium, bo C++ `SupportGPUSampler` WebGPU nie wymienia.
5. [#1866](https://github.com/mlc-ai/mlc-llm/pull/1866) dodał targetowi CUDA `libs=["thrust"]`, „so that we can dispatch some operators (e.g., cumsum) to thrust”. W HEAD pipeline woła `DispatchSampling`, a potem `DispatchSortScan`. Interpretacja: argsort i cumsum samplera idą na CUDA przez thrust, na pozostałych targetach przez kernele TIR.

**Efekt.** Commity i PR nie podają pomiarów. PR #1934 tylko zapowiada: „We will follow up to benchmark the performance of the GPU sampler over CPU sampler.”

**Koszty i ograniczenia.** Funkcje samplingu muszą być wkompilowane w bibliotekę modelu, więc zmiana samplera to rekompilacja dla każdego targetu. Próbki dzielące jeden wiersz prawdopodobieństw muszą mieć to samo top_p. Argsort po całym słowniku jest drogi, dlatego powstał pivot ([T62](#t62-top-p-przez-wyszukiwanie-pivota-zamiast-sortowania)). Liczby losowe nadal powstają na CPU. FlashInfer działa tylko na CUDA od sm80, a WebGPU ma tylko dwie funkcje.

**Jak przenieść do innych silników.** Gdy model liczy na GPU, sampling powinien być funkcją tej samej biblioteki kerneli, a host powinien wysyłać tylko małe tablice (liczby losowe, indeksy, top_p) i odbierać id tokenów. Najtańsza ścieżka (bez top-p i logprobs) to jeden kernel multinomial bez sortowania.

**Przydatność dla unpolar.** Brak. unpolar niczego nie próbkuje: po prefillu pytania bierze logity kodów opcji z ostatniej pozycji i liczy po nich softmax float32 z temperaturą. Na iOS GPU jest zabronione (samo linkowanie Metal kosztuje 74–76 MB). Na Macu llama.cpp liczy na Metal i oddaje hostowi wiersz logitów. Interpretacja: przy pełnym słowniku `basal-omni-pico` to 248 320 × 4 B = 0,99 MB na odczyt; to mały koszt wobec prefillu i nie uzasadnia przenoszenia wyboru logitów kodów opcji na GPU.

### T10. FlashInfer jako kernele attention i KV cache na CUDA

![T10: FlashInfer jako kernele attention i KV cache na CUDA](mlc-ai--mlc-llm/t10.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`d406c175d2f9`](https://github.com/mlc-ai/mlc-llm/commit/d406c175d2f9164a08450a4a3eafbda061f30393) wprowadzenie: kernele single prefill i decode w Llama, [`2761e6ed1974`](https://github.com/mlc-ai/mlc-llm/commit/2761e6ed1974e8f81d26d2c6196f7911ed5d7769) strojenie: włączone w O2, scratch 32 MB, grupa GQA 4, [`bb8ea0c93538`](https://github.com/mlc-ai/mlc-llm/commit/bb8ea0c93538b9daf7183c6114d1e9e8e68b05ce) rozszerzenie na silnik serwujący (`USE_FLASHINFER`), [`7857c59ed9ae`](https://github.com/mlc-ai/mlc-llm/commit/7857c59ed9aeb53f6e757ee1495c582b146f9da3) usunięcie submodułu `3rdparty/flashinfer`, [`aeb55f1e721c`](https://github.com/mlc-ai/mlc-llm/commit/aeb55f1e721c4b77a3b3bbfc47a193679d2bda08) filtr grup GQA [1, 4, 8] w passie, [`880c68a00d61`](https://github.com/mlc-ai/mlc-llm/commit/880c68a00d6138590b206e9d8703d4bee9047c82) rozszerzenie: grupa 6, [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) klasa cache FlashInfer przeniesiona do TVM |
| PR | [#1415](https://github.com/mlc-ai/mlc-llm/pull/1415), [#1527](https://github.com/mlc-ai/mlc-llm/pull/1527), [#1168](https://github.com/mlc-ai/mlc-llm/pull/1168), [#1287](https://github.com/mlc-ai/mlc-llm/pull/1287), [#1891](https://github.com/mlc-ai/mlc-llm/pull/1891), [#2124](https://github.com/mlc-ai/mlc-llm/pull/2124), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857) |
| unpolar | **brak**: FlashInfer działa tylko na CUDA z architekturą sm80 lub nowszą, a unpolar liczy na CPU (iOS) i na GPU Apple przez Metal (Mac) |

**Problem.** MLC generuje kernele attention kompilatorem dla każdego GPU ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)). Na GPU NVIDIA istnieje gotowa biblioteka pisana pod tę architekturę: FlashInfer, z kernelami prefill, decode, ragged i scalania stanów. MLC wpina ją jako zewnętrzne kernele obok własnych.

**Mechanizm.**

1. [#1415](https://github.com/mlc-ai/mlc-llm/pull/1415): `compiler/extern/flashinfer.py` buduje `$TVM_HOME/3rdparty/flashinfer/src/tvm_wrapper.cu` jako `nn.SourceModule` przez nvcc dla wykrytej architektury. Attention Llama woła `FlashInferSinglePrefillWithKVCache` albo `...SingleDecode...` (decode przy s == 1, inaczej prefill przyczynowy), z RoPE w kernelu (`kLlama`) i `allow_fp16_qk_reduction=1`. Dla dtype innego niż fp16 albo grupy GQA spoza listy działa fallback matmul/softmax w Relax.
2. [#1527](https://github.com/mlc-ai/mlc-llm/pull/1527): włączone w O2; scratch 32 MB (`op.empty([8192 * 1024], "float32")`) z puli pamięci maszyny wirtualnej Relax; grupa 4 (Mistral); GPT-BigCode przez `op_ext.attention`.
3. [#1168](https://github.com/mlc-ai/mlc-llm/pull/1168) dodał do silnika serwującego submoduł `3rdparty/flashinfer` i opcję CMake `USE_FLASHINFER`, która buduje `flashinfer_tvm` i linkuje go do `mlc_llm_module`. Na tej ścieżce `FlashInferPagedKVCache` podłącza externy `paged_kv_cache.attention_kernel_prefill/decode`, `flashinfer.attention_kernel_prefill_with_ragged_kv_cache` i `flashinfer.merge_state_in_place` ([T18](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)); `cpp/serve/function_table.cc` bierze `create_flashinfer_paged_kv_cache`, jeśli istnieje, inaczej `create_tir_paged_kv_cache`. [#1287](https://github.com/mlc-ai/mlc-llm/pull/1287) usunął submoduł `3rdparty/flashinfer` (zmiana wpisu gitlink sprawdzona w klonie).
4. Grupy GQA: [#1891](https://github.com/mlc-ai/mlc-llm/pull/1891) wprowadził filtr [1, 4, 8] w passie tworzącym cache (MQA w BigCode wraca do TIR), [#2124](https://github.com/mlc-ai/mlc-llm/pull/2124) dodał 6.

W HEAD flaga `flashinfer` jest włączona w O2 i O3 ([T66](#t66-presety-optymalizacji-o0o3-włączane-zależnie-od-targetu)), ale `OptimizationFlags.update()` zostawia ją tylko dla `target.kind == "cuda"`, gdy każda architektura ma co najmniej 80 („flashinfer is not supported on CUDA arch < 80”). `DispatchKVCacheCreation` wymaga dodatkowo float16 albo bfloat16 i odrzuca RoPE `INLINE` z `rotary_dim != head_dim`; buduje `kv_cache.FlashInferPagedKVCache` z TVM i przy każdym wyjątku zostaje przy TIR. Filtra grup w passie już nie ma, ale `op/attention.py` nadal przepuszcza tylko [1, 4, 6, 8]. Runtime wybiera FlashInfer, jeśli jest skompilowany i model nie ma sliding window ([T31](#t31-sliding-window-bufor-kołowy-z-attention-sinks-okno-stronicowane-i-okno-per-warstwa)); MLA używa tylko TIR ([T32](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode)).

**Efekt.** Commity i PR nie podają pomiarów. #1527 uzasadnia włączenie w O2 tym, że FlashInfer „has been relatively stable over the past few weeks”.

**Koszty i ograniczenia.** Kompilacja nvcc dla każdej architektury, stały scratch 32 MB, a grupy GQA spoza listy po cichu trafiają na wolniejszy fallback. Redukcja QK w fp16 zamienia zakres liczb na szybkość ([T52](#t52-akumulacja-w-float32-w-attention-i-projekcjach-qwen35-zamiast-fp16)). Brak wsparcia dla sliding window, MLA i targetów innych niż CUDA oznacza, że MLC i tak utrzymuje pełny zestaw kerneli TIR.

**Jak przenieść do innych silników.** Zewnętrzna biblioteka kerneli za wspólnym interfejsem KV cache, z filtrem przy kompilacji (target, dtype, tryb RoPE, rozmiar grupy) i zawsze dostępnym własnym fallbackiem.

**Przydatność dla unpolar.** Brak. FlashInfer to kernele CUDA dla sm80+, a unpolar nie ma GPU NVIDIA: iOS liczy na CPU, Mac na GPU Apple przez backend Metal llama.cpp.

### T11. Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym

![T11: Speculative decoding z modelem draft, weryfikacją na GPU i trybem adaptacyjnym](mlc-ai--mlc-llm/t11.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`ed1fe3895cd4`](https://github.com/mlc-ai/mlc-llm/commit/ed1fe3895cd43d76616e46cfe9700b0bdf76575d) wprowadzenie: BatchDraft, BatchVerify i rollback KV, [`830c908f6528`](https://github.com/mlc-ai/mlc-llm/commit/830c908f6528eb513bbaa9ec797d0de447918799) kernel `batch_spec_verify`, [`651c2a0c295a`](https://github.com/mlc-ai/mlc-llm/commit/651c2a0c295a85fe70469382c297b4de4e2ea4f3) weryfikacja w samplerze GPU, [`8e7b38a6678f`](https://github.com/mlc-ai/mlc-llm/commit/8e7b38a6678fa831b347b5525b89571aa7a2f0df) strojenie: 1024 wątki i próg 1e-7, [`afde65c8dc03`](https://github.com/mlc-ai/mlc-llm/commit/afde65c8dc03c724691cf56c6b1e7595260e6116) `DraftTokenWorkspaceManager`: rozkłady q w slotach na urządzeniu, [`9941b4fff01d`](https://github.com/mlc-ai/mlc-llm/commit/9941b4fff01d533809cb0924baf551b4dee577a3) strojenie: bez zbędnej synchronizacji w weryfikacji, [`cbaa2d0d3bb4`](https://github.com/mlc-ai/mlc-llm/commit/cbaa2d0d3bb40c4f754aac2ad58835d127e6829f) przygotowanie: przełączanie trybów i nadrabianie draftu, [`52c96ac93b59`](https://github.com/mlc-ai/mlc-llm/commit/52c96ac93b5940db89b40f874909a6e63506d0d5) tryb adaptacyjny jako domyślny, [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) odrzucenie dla modeli hybrydowych |
| PR | [#1539](https://github.com/mlc-ai/mlc-llm/pull/1539), [#2186](https://github.com/mlc-ai/mlc-llm/pull/2186), [#2198](https://github.com/mlc-ai/mlc-llm/pull/2198), [#2236](https://github.com/mlc-ai/mlc-llm/pull/2236), [#2250](https://github.com/mlc-ai/mlc-llm/pull/2250), [#2260](https://github.com/mlc-ai/mlc-llm/pull/2260), [#2867](https://github.com/mlc-ai/mlc-llm/pull/2867), [#2906](https://github.com/mlc-ai/mlc-llm/pull/2906), [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579) |
| unpolar | **brak**: unpolar niczego nie generuje, a MLC od #3579 sam odrzuca speculative decoding dla hybryd ze stanem rekurencyjnym, czyli dla Qwen3.5 |

**Problem.** Decode przy małym batchu liczy jeden token na forward i jest ograniczony odczytem wag. Speculative decoding (mały model draft zgaduje kilka tokenów, a model docelowy sprawdza je jednym forwardem) zamienia kilka forwardów dużego modelu na jeden szerszy.

**Mechanizm.**

1. [#1539](https://github.com/mlc-ai/mlc-llm/pull/1539): przy dwóch modelach silnik zamiast BatchDecode robi BatchDraft i BatchVerify. BatchDraft wykonuje `draft_length` rund; w każdej dekoduje batch wszystkich żądań na modelu draft i zapisuje token, q(token) i pełny rozkład q. BatchVerify buduje na żądanie ragged batch [ostatni zatwierdzony token, drafty bez ostatniego] i liczy go na modelu docelowym forwardem typu prefill. Token jest przyjęty, gdy p ≥ q, inaczej z prawdopodobieństwem p/q; po odrzuceniu silnik losuje z normalize(max(p − q, 0)) i kończy. Odrzucone pozycje cofa `PopNFromKVCache` na obu modelach. Gdy brak stron KV, żądania są wywłaszczane.
2. Weryfikacja na GPU: kernel `batch_spec_verify` (`python/mlc_llm/op/batch_spec_verify.py`) ma jeden blok wątków na żądanie i wątki po słowniku. Drzewo draftu przychodzi jako tablice first-child, next-sibling i parent. Akceptacja, gdy p ≥ u·q (mnożenie zamiast dzielenia, bez dzielenia przez zero); inaczej all-reduce liczy max(p − q, 0), wiersz p jest renormalizowany w miejscu i kernel próbuje następnego rodzeństwa. [#2236](https://github.com/mlc-ai/mlc-llm/pull/2236): 128 → 1024 wątki i akceptacja, gdy masa resztowa jest poniżej 1e-7 („p and q are close enough”).
3. [#2250](https://github.com/mlc-ai/mlc-llm/pull/2250): `DraftTokenWorkspaceManager` trzyma listę wolnych slotów i bufor `draft_probs` [max_num_tokens, vocab] float32 na urządzeniu; tokeny draftu niosą numer slotu, a `scatter_probs` i `gather_probs` przenoszą q bez udziału hosta. [#2260](https://github.com/mlc-ai/mlc-llm/pull/2260): host czeka na urządzenie tylko przy logprobs. W HEAD sampler GPU (CUDA, Vulkan, Metal) przyjmuje drzewa ([T34](#t34-tree-attention-oraz-drzewiasty-drafting-i-weryfikacja)), a sampler CPU tylko łańcuchy („CPU sampler only supports chain-style draft tokens”).
4. [#2906](https://github.com/mlc-ai/mlc-llm/pull/2906), `cpp/serve/engine_actions/auto_spec_decode.cc`: w każdym kroku n = liczba działających żądań; długość draftu 4 przy n < 10, 3 przy n < 20, 2 przy n < 30, inaczej 0, czyli zwykły decode. HEAD dodaje 0, gdy n·(draft_length + 1) > `max_num_sequence`. `spec_draft_length = 0` oznacza tryb adaptacyjny i jest domyślne; dotyczy tylko małego modelu draft. [#2867](https://github.com/mlc-ai/mlc-llm/pull/2867): draft, który został w tyle, najpierw nadrabia zatwierdzone tokeny prefillem.
5. [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579): `engine.cc` zwraca błąd „Speculative decoding is not supported for hybrid models with recurrent state.” dla modeli `kHybrid` ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Drugi model to drugie wagi i drugi KV cache; każdy slot draftu kosztuje 4 B × vocab. Rundy draftu są ściśle sekwencyjne. Tabela adaptacyjna patrzy tylko na liczbę żądań, nie na odsetek akceptacji („We will follow up with more powerful draft length selection”), a powrót do spekulacji wymaga prefillu nadrabiającego w drafcie. Interpretacja: rollback przez `PopNFromKVCache` działa dla KV, ale stanu rekurencyjnego nie da się tak cofnąć, stąd blokada dla hybryd.

**Jak przenieść do innych silników.** Rozkłady q i akceptację trzymać na urządzeniu, porównywać p ≥ u·q bez dzielenia, a długość draftu dobierać do obciążenia (przy dużym batchu spekulacja przestaje się opłacać). Model z rekurencją wymaga kopii stanu dla każdej pozycji draftu.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów: liczy prefill elementu, kopiuje stan przez `llama_memory_seq_cp`, liczy prefill pytania i czyta logity kodów opcji z ostatniej pozycji. Nie ma czego zgadywać ani weryfikować. Do tego MLC blokuje ten mechanizm dokładnie dla architektury, którą uruchamia unpolar: hybrydy Gated DeltaNet z attention.

### T12. Prefix cache na stronicowanym radix tree

![T12: Prefix cache na stronicowanym radix tree](mlc-ai--mlc-llm/t12.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`12647d57c4f3`](https://github.com/mlc-ai/mlc-llm/commit/12647d57c4f3c8a86d2212764319e11a564d78c1) wprowadzenie: `PagedRadixTree`, [`5444fd5aba87`](https://github.com/mlc-ai/mlc-llm/commit/5444fd5aba87e3a4e14a7ae697d49b3df8e7407e) wprowadzenie: `PrefixCache` w silniku, [`17ad72c6a82b`](https://github.com/mlc-ai/mlc-llm/commit/17ad72c6a82b4a112d614839ede3f50e634f7cb4) strojenie: odroczone dopisywanie tokenów do drzewa, [`66730dc0b7af`](https://github.com/mlc-ai/mlc-llm/commit/66730dc0b7afce2dc5a7afe6f32c5dd82ce6cc0f) poprawka: eksmisja tylko przy braku miejsca na KV, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) rozszerzenie: sloty RNNState dla sekwencji z recyklingu, [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) wyłączenie dla modeli hybrydowych |
| PR | [#2183](https://github.com/mlc-ai/mlc-llm/pull/2183), [#2295](https://github.com/mlc-ai/mlc-llm/pull/2295), [#2654](https://github.com/mlc-ai/mlc-llm/pull/2654), [#2859](https://github.com/mlc-ai/mlc-llm/pull/2859), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449), [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579) |
| unpolar | **brak**: MLC sam wyłącza radix prefix cache dla hybryd takich jak `qwen35` (#3579), bo stanu rekurencyjnego nie da się odtworzyć w dowolnej pozycji prefiksu; jedyny wspólny prefiks unpolar to stałe 37 tokenów, opisane przy [T60](#t60-prefill-system-promptu-zaraz-po-załadowaniu-modelu) |

**Problem.** Żądania do serwera często zaczynają się tak samo: ten sam system prompt, wcześniejsze tury rozmowy. Bez cache każde żądanie liczy prefill tokenów, które silnik już raz przeliczył.

**Mechanizm.**

1. [#2183](https://github.com/mlc-ai/mlc-llm/pull/2183): `PagedRadixTree` (`cpp/serve/radix_tree.cc`) trzyma prefiksy tokenów na stronach z prealokowanej puli, z listą sekwencji kończących się na każdej stronie. Operacje: `MatchPrefix`, `AddSequence`, `ForkSequence(seq, parent, offset)`, `ExtendSequence`, `RollBackSequence`.
2. [#2295](https://github.com/mlc-ai/mlc-llm/pull/2295): `PrefixCache::InsertSequence` dopasowuje `tokens[:-1]` (ostatni token zawsze liczy się od nowa, dla logitów). Potem (a) bierze zakończoną sekwencję z recyklingu (KV skończonych żądań trzymane w LRU), wybiera najkrótsze dopasowanie i zdejmuje nadmiarowy ogon przez `PopNFromKVCache`; w HEAD tylko gdy `matched_offset > shortest_recycling_seq_length * 0.9`. Jeśli to niemożliwe, (b) forkuje sekwencję z najdłuższym dopasowaniem w pozycji `prefilled_offset` ([T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi)). W ostatniej kolejności (c) zakłada nową sekwencję. Dopasowane tokeny znikają z wejścia prefillu. `TryFreeMemory` usuwa sekwencje z recyklingu, gdy brakuje stron.
3. [#2654](https://github.com/mlc-ai/mlc-llm/pull/2654) dopisuje tokeny do drzewa z opóźnieniem, w czasie pracy GPU ([T25](#t25-mniejszy-narzut-cpu-w-pętli-silnika-zapamiętane-uchwyty-funkcji-i-odroczone-obliczenia)). [#2859](https://github.com/mlc-ai/mlc-llm/pull/2859) usuwa sekwencje z recyklingu tylko przy braku miejsca na KV, a nie przy każdym wejściu dłuższym niż `prefill_chunk_size`.
4. Hybrydy: #3449 zostawił prefix cache włączony, z dodatkowymi slotami RNNState dla sekwencji z recyklingu. #3579 go wyłącza: „Disabling prefix caching for hybrid models because recurrent state cannot be restored at arbitrary prefix positions.” i ustawia liczbę sekwencji w recyklingu na 0.

W HEAD `prefix_cache_mode` domyślnie `radix`, a `prefix_cache_max_num_recycling_seqs` domyślnie równe `max_num_sequence`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Sekwencje w recyklingu trzymają strony KV do eksmisji. Dopasowanie jest dokładne co do tokenu, a przy sliding window ograniczone do attention sinks. Stan rekurencyjny nie ma historii, więc nie da się go uciąć do pozycji dopasowania.

**Jak przenieść do innych silników.** Radix tree nad tokenami, LRU zakończonych sekwencji i fork w pozycji dopasowania pasują do każdego silnika z blokowym KV cache. Warstwy rekurencyjne wymagają zapisanych stanów w punktach reużycia.

**Przydatność dla unpolar.** Brak. MLC wyłączył ten mechanizm dokładnie dla klasy modeli, którą uruchamia unpolar: stanu GDN w `qwen35` nie da się cofnąć do dowolnej pozycji prefiksu, a radix tree tego wymaga. unpolar przetwarza jeden element naraz, bez rozmowy, a jedyny powtarzalny prefiks to stałe 37 tokenów na początku promptu ([T60](#t60-prefill-system-promptu-zaraz-po-załadowaniu-modelu)). Trzymanie zakończonych sekwencji to zapisany stan sekwencji, wykluczony na iOS (PERF-08), a slot kosztuje (Interpretacja) około 20,20 MB stanu rekurencyjnego ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)) przy marginesie 11,1 MB. Ponowne wizyty elementu obsługuje cache prawdopodobieństw.

### T13. Hybrid prefill: tokeny decode doklejane do batcha prefill

![T13: Hybrid prefill: tokeny decode doklejane do batcha prefill](mlc-ai--mlc-llm/t13.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`6a48a02eb9a9`](https://github.com/mlc-ai/mlc-llm/commit/6a48a02eb9a96988dfc22bbe0bd95dd0305be1dc) wprowadzenie, [`4c4f060f87e4`](https://github.com/mlc-ai/mlc-llm/commit/4c4f060f87e4bdb3a6af61d93d1548cc1d42576b) poprawka narzutu: wejścia decode zbierane dopiero po przyjęciu prefillu, [`6156dc3a2128`](https://github.com/mlc-ai/mlc-llm/commit/6156dc3a2128b9c9f05863ed38ec995c31f6e00a) rozszerzenie: opcja `prefill_mode`, domyślnie hybrid, [`da06a06db98a`](https://github.com/mlc-ai/mlc-llm/commit/da06a06db98a8097df08fee765051db34e955a51) poprawka: pusty prefill w trybie chunked po #2701 |
| PR | [#2604](https://github.com/mlc-ai/mlc-llm/pull/2604), [#2668](https://github.com/mlc-ai/mlc-llm/pull/2668), [#2701](https://github.com/mlc-ai/mlc-llm/pull/2701), [#2705](https://github.com/mlc-ai/mlc-llm/pull/2705) |
| unpolar | **brak**: technika przyspiesza decode trwających żądań w czasie prefillu nowych, a unpolar nie generuje żadnego tokenu i ma jedno żądanie naraz |

**Problem.** W [T5](#t5-silnik-serwujący-z-continuous-batching-i-funkcjami-modelu-dla-batcha) krok prefill ma pierwszeństwo przed decode. Gdy przychodzi długi prompt, dzielony na chunki ([T7](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)), każdy jego krok wstrzymuje generowanie wszystkich trwających żądań, więc ich czas między tokenami skacze.

**Mechanizm.**

1. [#2604](https://github.com/mlc-ai/mlc-llm/pull/2604) (2024-06): „during the prefill engine action, it will do the decode for running requests as well”. W `NewRequestPrefill` każdy działający wpis (rsentry, jedna generowana sekwencja żądania) dostaje `PrefillInput{is_decode=true}` z `num_tokens_for_next_decode` tokenami (zwykle 1) w tym samym wywołaniu `batch_prefill` ([T6](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach)). `ChunkPrefillInputData` zamienia wpis z pustym `inputs` na `TokenData` z jego ostatnich zatwierdzonych tokenów, a `UpdateRequestStateEntriesWithSampleResults` zatwierdza wylosowany token. Krok prefill posuwa więc wszystkie trwające sekwencje o token.
2. Tokeny decode liczą się do budżetu: `total_input_length` startuje od sumy tokenów decode, a `total_required_pages` od liczby wpisów decode.
3. [#2668](https://github.com/mlc-ai/mlc-llm/pull/2668) (2024-07): wejścia decode są zbierane dopiero, gdy przyjęto co najmniej jedno wejście prefill, bo „the collection of decode inputs may cause much CPU overhead while it ends up no prefill can be performed”.
4. [#2701](https://github.com/mlc-ai/mlc-llm/pull/2701): `EngineConfig.prefill_mode` = `"chunked"` albo `"hybrid"`, domyślnie hybrid; przy speculative decoding silnik wraca do trybu chunked. [#2705](https://github.com/mlc-ai/mlc-llm/pull/2705) naprawił błąd #2701, po którym w trybie chunked lista prefill była pusta: teraz zaczyna się od kandydatów prefill, a wpisy decode dochodzą tylko w trybie hybrid.

HEAD: `batch_prefill_base.cc` (`if (engine_config_->prefill_mode == PrefillMode::kHybrid)`), domyślne `PrefillMode::kHybrid` w `cpp/serve/config.h` i `python/mlc_llm/serve/config.py`. Działa na wszystkich targetach natywnych, poza speculative decoding.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wiersze decode idą przez kernele ragged prefill zamiast ścieżki batch decode. Interpretacja: bez CUDA graph ([T14](#t14-cuda-graphs-dla-decode-i-weryfikacji-z-symbolicznym-przechwytywaniem)) i z kernelami attention dla prefillu. Tokeny decode zjadają budżet `prefill_chunk_size`, więc nowy prompt dostaje mniejszy chunk. Interpretacja (z odczytu kodu HEAD): rezerwacja tokenów decode w `total_input_length` jest liczona w obu trybach, więc także tryb chunked zmniejsza budżet prefillu o liczbę trwających sekwencji.

**Jak przenieść do innych silników.** W kroku prefill dołożyć do batcha po jednym tokenie każdej trwającej sekwencji, policzyć je w budżecie tokenów i stron KV, a decyzję, czy prefill w ogóle się zmieści, podjąć przed kosztownym zbieraniem wejść decode. Wymaga kerneli attention, które w jednym wywołaniu obsłużą sekwencje z jednym i z wieloma nowymi tokenami.

**Przydatność dla unpolar.** Brak. unpolar niczego nie generuje: po prefillu pytania czyta logity kodów opcji na ostatniej pozycji i kończy. Nie ma więc trwających sekwencji, którym decode mógłby utknąć za cudzym prefillem, a elementy są liczone po kolei, jeden na wywołanie.

### T14. CUDA Graphs dla decode i weryfikacji z symbolicznym przechwytywaniem

![T14: CUDA Graphs dla decode i weryfikacji z symbolicznym przechwytywaniem](mlc-ai--mlc-llm/t14.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`66135d63eddd`](https://github.com/mlc-ai/mlc-llm/commit/66135d63eddd35c5b02bad86415a48e5c116b894) wprowadzenie: `--use-cuda-graph` dla `decode` w starym flow, [`c81ef0405889`](https://github.com/mlc-ai/mlc-llm/commit/c81ef0405889cefe49e44240f240efd9b2d9483a) poprawka: flaga z O3 trafia do buildu, [`2d68e64fe790`](https://github.com/mlc-ai/mlc-llm/commit/2d68e64fe7905263398be5bb904a9862c3668897) kolejność passów pod własny all-reduce, [`203afab8a932`](https://github.com/mlc-ai/mlc-llm/commit/203afab8a9328f287e2b660508f36f72e9859207) rozszerzenie: symboliczne przechwytywanie `batch_decode`, [`33c15e72a356`](https://github.com/mlc-ai/mlc-llm/commit/33c15e72a3567292cba577ea7f89652ec9f2bd6e) rozszerzenie na `batch_verify`, [`c4d337d94e6a`](https://github.com/mlc-ai/mlc-llm/commit/c4d337d94e6ad064b382ef94570059239a41a2c5) strojenie: domyślnie włączone w O2, [`d23d6f51e4d7`](https://github.com/mlc-ai/mlc-llm/commit/d23d6f51e4d72cb5105ae79ecb1e854ca490acb7) poprawka: alokacja dla grafów przy inicjalizacji |
| PR | [#653](https://github.com/mlc-ai/mlc-llm/pull/653), [#1799](https://github.com/mlc-ai/mlc-llm/pull/1799), [#2038](https://github.com/mlc-ai/mlc-llm/pull/2038), [#2050](https://github.com/mlc-ai/mlc-llm/pull/2050), [#2304](https://github.com/mlc-ai/mlc-llm/pull/2304), [#2467](https://github.com/mlc-ai/mlc-llm/pull/2467), [#3042](https://github.com/mlc-ai/mlc-llm/pull/3042) |
| unpolar | **brak**: flaga działa tylko na targecie `cuda` i obejmuje funkcje decode i verify; unpolar nie ma GPU NVIDIA i nie generuje tokenów |

**Problem.** W decode kernele są krótkie, a CPU uruchamia każdy z nich osobno. PR #653: „MLP and QKV projection between two attention layers are completely static, so they can be put into a graph. Several matmuls, RMS norm, silu etc are executed in one graph launch.”

**Mechanizm.**

1. [#653](https://github.com/mlc-ai/mlc-llm/pull/653): flaga `--use-cuda-graph` (domyślnie wyłączona, tylko `cuda`) ustawia w `PassContext` `relax.backend.use_cuda_graph`, a funkcja `decode` dostaje atrybut `num_input: 3`, żeby dało się nagrać także wagi przekazane jako wejścia. Pass TVM `RewriteCUDAGraph` (kod TVM) przenosi statyczne alokacje przechwytywanych regionów do funkcji alokującej z cache i odtwarza nagraną sekwencję kerneli. Wywołania attention i KV cache zostają poza grafem.
2. [#2050](https://github.com/mlc-ai/mlc-llm/pull/2050): `AttachCUDAGraphSymbolicCaptureHints` ustawia `relax.rewrite_cuda_graph.capture_symbolic_vars`, więc regiony o kształcie zależnym od `batch_size` też są nagrywane. Interpretacja (notatki): jeden graf na każdą wartość zmiennej. [#2304](https://github.com/mlc-ai/mlc-llm/pull/2304) dodał `batch_verify` z `["batch_size", "seq_len"]` dla weryfikacji speculative decoding ([T11](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)). W HEAD (`interface/compile.py`) wskazówki mają cztery funkcje: `batch_decode`, `batch_decode_to_last_hidden_states`, `batch_verify` i `batch_verify_to_last_hidden_states`. Funkcje prefill wskazówek nie mają.
3. [#1799](https://github.com/mlc-ai/mlc-llm/pull/1799) naprawił flagę O3, która „is not propagated to build config”. [#2467](https://github.com/mlc-ai/mlc-llm/pull/2467) włączył `cudagraph` w O2, domyślnym poziomie `mlc_llm compile` i JIT, „since it is generally helpful”.
4. Współpraca z pamięcią IPC ([T36](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto)): [#2038](https://github.com/mlc-ai/mlc-llm/pull/2038) przesunął `LowerGPUIPCAllocStorage` za `RewriteCUDAGraph` „to enable CUDA graph with the customized all-reduce kernels”, a [#3042](https://github.com/mlc-ai/mlc-llm/pull/3042) dodał funkcję `cuda_graph_alloc_init`, którą `FunctionTable::Init` woła przy ładowaniu, bo „the storage allocation may contain CUDA IPC memory alloc that has to run through a Disco session”.

W HEAD `OptimizationFlags.update` (`_cudagraph`) zeruje flagę, gdy `target.kind.name != "cuda"`, więc Metal, Vulkan, OpenCL, WebGPU i CPU kompilują się bez grafów.

**Efekt.**

- PR #653: „This brings 1-2 tok / sec speed up.” Sprzęt i model nie są podane. Pozostałe commity nie podają pomiarów.

**Koszty i ograniczenia.** Każdy graf trzyma własne alokacje z cache, a nowa wartość `batch_size` (i `seq_len` w verify) to nowe nagranie. Attention i KV cache zostają poza grafem. Dwie poprawki (#2038, #3042) pokazują dodatkową pracę przy pamięci IPC i sesji Disco ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)).

**Jak przenieść do innych silników.** Statyczne odcinki grafu między wywołaniami attention można nagrać raz i odtwarzać, a wymiary zmienne (batch) obsłużyć osobnym nagraniem na wartość i alokacjami przygotowanymi przy ładowaniu. llama.cpp ma własną wersję dla CUDA ([raport llama.cpp, T27](ggml-org--llama.cpp.md#t27-cuda-graphs-graf-tokenu-nagrany-raz-i-odtwarzany-potem-dzielony-na-kawałki)).

**Przydatność dla unpolar.** Brak. Mechanizm istnieje tylko dla CUDA, a MLC na Metalu go wyłącza. Nagrywa funkcje decode i verify, a unpolar nie generuje tokenów: liczy prefill stanu elementu i prefill pytania na CPU iPhone'a albo na GPU Maca. Interpretacja: w prefillu do ok. 960 tokenów kernele są duże, więc narzut uruchamiania jest małą częścią czasu elementu.

### T15. Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache

![T15: Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache](mlc-ai--mlc-llm/t15.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`113bf7c97410`](https://github.com/mlc-ai/mlc-llm/commit/113bf7c97410b422bf2b0bb52887156a50f26390) wprowadzenie: pass `split` + rotary w decode, [`51c3db1feed3`](https://github.com/mlc-ai/mlc-llm/commit/51c3db1feed3fbb7299a692e3db0bea7f38a95b1) cos/sin liczone w kernelu zamiast tablic, [`8c87e090f40d`](https://github.com/mlc-ai/mlc-llm/commit/8c87e090f40deecef540876ed67a13ecb9a161c9) rozszerzenie na GQA, [`b9179cfdf02e`](https://github.com/mlc-ai/mlc-llm/commit/b9179cfdf02e041be15871b36e74400ab9001921) rozszerzenie na prefill, [`bfaa5b9c0c38`](https://github.com/mlc-ai/mlc-llm/commit/bfaa5b9c0c38b7930e3394585ba1de878be70907) revert, [`ece97b16916c`](https://github.com/mlc-ai/mlc-llm/commit/ece97b16916c28043072cf64ddd503f43b9e8691) ponowne wprowadzenie z poprawionym offsetem, [`65506f3297cb`](https://github.com/mlc-ai/mlc-llm/commit/65506f3297cb6cb4f6ccca7e0c6cf6cbcff5577f) port do SLM, [`cd84bed571b5`](https://github.com/mlc-ai/mlc-llm/commit/cd84bed571b583728fbf018bdd76d967e547ea49) zastąpienie passu operatorem RoPE na scalonym QKV, [`14e74c599f62`](https://github.com/mlc-ai/mlc-llm/commit/14e74c599f624d2bc8fe04cd5953180733609315) `rotary_dim` (częściowa rotacja), [`7be883cf2826`](https://github.com/mlc-ai/mlc-llm/commit/7be883cf282691f1795806463c9a3b3eb91b9f03) RoPE w kernelach attention prefillu, [`59fdfc46825a`](https://github.com/mlc-ai/mlc-llm/commit/59fdfc46825a31a5618e6a7563d1ce5b3154df1c) `RopeMode` NORMAL: split i RoPE przy zapisie do KV cache, [`53dcac8da036`](https://github.com/mlc-ai/mlc-llm/commit/53dcac8da036559f0ec850af8e072dba52757a2d) RoPE w miejscu z `rotary_dim`, [`73bfbe6a458e`](https://github.com/mlc-ai/mlc-llm/commit/73bfbe6a458eb11b4d2c14c9dd847218450a196c) strojenie: częstotliwość liczona raz (`tir.Let`), [`c4342edab905`](https://github.com/mlc-ai/mlc-llm/commit/c4342edab905d2aef31f73ed0d768f3ba66ebe4d) usunięcie modułu `op/position_embedding.py` |
| PR | [#654](https://github.com/mlc-ai/mlc-llm/pull/654), [#896](https://github.com/mlc-ai/mlc-llm/pull/896), [#940](https://github.com/mlc-ai/mlc-llm/pull/940), [#1033](https://github.com/mlc-ai/mlc-llm/pull/1033), [#1058](https://github.com/mlc-ai/mlc-llm/pull/1058), [#1125](https://github.com/mlc-ai/mlc-llm/pull/1125), [#1365](https://github.com/mlc-ai/mlc-llm/pull/1365), [#1493](https://github.com/mlc-ai/mlc-llm/pull/1493), [#1518](https://github.com/mlc-ai/mlc-llm/pull/1518), [#1599](https://github.com/mlc-ai/mlc-llm/pull/1599), [#1650](https://github.com/mlc-ai/mlc-llm/pull/1650), [#1772](https://github.com/mlc-ai/mlc-llm/pull/1772), [#2816](https://github.com/mlc-ai/mlc-llm/pull/2816), [#3424](https://github.com/mlc-ai/mlc-llm/pull/3424) |
| unpolar | **brak**: llama.cpp b12110 już obraca K raz przed zapisem do cache (odpowiednik trybu NORMAL), a w `qwen35` RoPE działa tylko w 6 z 24 warstw i po normach Q/K, więc fuzja oszczędziłaby jedno przejście po małym tensorze |

**Problem.** Po scalonej projekcji QKV ([T17](#t17-połączone-projekcje-qkv-oraz-gateup-w-jeden-matmul)) wynik trzeba rozdzielić na Q, K i V, a Q i K obrócić RoPE (rotary position embedding, obrót par wymiarów o kąt zależny od pozycji tokenu). Osobne kernele `split` i dwa `rotary` to dodatkowe odczyty, zapisy i uruchomienia. Drugie pytanie to miejsce RoPE: tryb INLINE trzyma w cache nieobrócone K i obraca je w kernelu attention przy każdym kroku decode, tryb NORMAL obraca K raz, przy dopisaniu do cache.

**Mechanizm.**

1. Pass (2023): [#654](https://github.com/mlc-ai/mlc-llm/pull/654) przepisuje w `decode` wzorzec `split → reshape → rotary(q), rotary(k)` na jeden kernel TIR `split_rotary`, który czyta scalone QKV raz i zapisuje obrócone Q i K (`cos·x + sin·rotate_half(x)`) oraz skopiowane V. Pierwsza wersja czytała tablice cos/sin `[2048, head_dim]`; [#896](https://github.com/mlc-ai/mlc-llm/pull/896) liczy je w kernelu w fp32, więc biblioteka nie zależy od maksymalnej długości sekwencji. [#1033](https://github.com/mlc-ai/mlc-llm/pull/1033) rozszerzył pass na prefill, [#1058](https://github.com/mlc-ai/mlc-llm/pull/1058) to wycofał, a [#1125](https://github.com/mlc-ai/mlc-llm/pull/1125) przywrócił z poprawionym `rotary_embedding_offset` (brał długość zapytania zamiast długości KV).
2. Operator: [#1493](https://github.com/mlc-ai/mlc-llm/pull/1493) usunął pass i dał modelom op `llama_rope(qkv, total_seq_len, theta, h_q, h_kv)`: PrimFunc po `(b, s, głowy, d)`, w którym pierwsze `h_q` głów to obrócone Q, kolejne `h_kv` to obrócone K, a reszta to kopia V. [#1518](https://github.com/mlc-ai/mlc-llm/pull/1518) dodał `rotary_dim`.
3. KV cache: [#1599](https://github.com/mlc-ai/mlc-llm/pull/1599) obracał Q i K przy ładowaniu do pamięci współdzielonej w kernelach attention prefillu (INLINE). [#1650](https://github.com/mlc-ai/mlc-llm/pull/1650) wprowadził `RopeMode` i `attention_with_fused_qkv`: obiekt cache robi split, RoPE (`tir_split_rotary`), dopisanie i attention, a Llama dostała NORMAL. [#2816](https://github.com/mlc-ai/mlc-llm/pull/2816) liczy częstotliwość raz przez `tir.Let` zamiast osobno w `cos` i `sin`.
4. HEAD: modele używają NORMAL albo NONE (gemma3/4, llama4, gpt2, gpt_bigcode i MLA w deepseek_v2 obracają same); INLINE nie używa nikt. Kernele są w TVM ([#2857](https://github.com/mlc-ai/mlc-llm/pull/2857)), a lokalny moduł usunięto jako „stale duplicate” ([#3424](https://github.com/mlc-ai/mlc-llm/pull/3424)). Qwen3.5 w MLC: `c_attn` → split → `q_norm`, `k_norm` → `op.concat([q, k, v])` → `attention_with_fused_qkv` z `RopeMode.NORMAL` i `rotary_dim = head_dim × partial_rotary_factor` (domyślnie 256 × 0,25).

**Efekt.**

- PR #654 (RTX 4080, decode): „On RTX 4080 and 7B, this gives 2-3 tok / s improvement. On 13B the improvement is smaller (~1 tok / sec).”
- PR #896 (RTX 4090): „Tested `q4f16_1` on RTX 4090 and observed no performance regression.”
- PR #2816 bez liczb: „We observed some overhead caused by the recomputation of a same expression in the RoPE kernel”.

**Koszty i ograniczenia.** Dopasowanie wzorca było kruche: pass nie był wywoływany ([#662](https://github.com/mlc-ai/mlc-llm/pull/662)), nie działał bez `--max-seq-len` ([#801](https://github.com/mlc-ai/mlc-llm/pull/801)) i miał zły offset w prefillu. Liczenie cos i sin w kernelu kosztuje `pow`, `sin` i `cos` na element. INLINE dokłada arytmetykę do pętli decode ograniczonej pasmem, NORMAL jeden kernel na warstwę przy dopisaniu. Qwen3.5 skleja Q, K i V z powrotem po normach, żeby użyć wejścia fused QKV.

**Jak przenieść do innych silników.** Obracać K raz, przy zapisie do cache, a split, RoPE i zapis scalić w kernel czytający wynik projekcji raz.

**Przydatność dla unpolar.** Brak. W b12110 `qwen35` w 6 warstwach attention liczy QKV, normy Q i K, `ggml_rope_multi` na Q i K, a `build_attn` zapisuje do cache już obrócone K, czyli robi to, co NORMAL w MLC. RoPE na CPU liczy sin i cos raz na parę kolumn w wątku ([raport llama.cpp, T21](ggml-org--llama.cpp.md#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16)). Zostaje fuzja normy, RoPE i kopii do cache. Interpretacja: z ledgera (KV cache 12,6 MB na 6 warstw przy `n_ctx` 1 024, przy założeniu typu F16) K jednego tokenu w warstwie to ok. 512 wartości, więc przy 960 tokenach dodatkowe przejście po K w F32 to ok. 2 MB na warstwę i ok. 12 MB na element. To ułamek procenta wobec wag Q8_0 czytanych w każdym z 15 ubatchy po 64 tokeny, więc zysku nie da się zmierzyć w czasie elementu.

### T16. Fuzja dodawania residuala z RMSNorm w jednym kernelu

![T16: Fuzja dodawania residuala z RMSNorm w jednym kernelu](mlc-ai--mlc-llm/t16.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`b01b06cddbf3`](https://github.com/mlc-ai/mlc-llm/commit/b01b06cddbf33824380b9548a67b04182f698eca) wprowadzenie: pass `FuseAddRMSNorm` z kernelami decode i prefill, residual w TP po all-reduce, [`24dc1ef8cebe`](https://github.com/mlc-ai/mlc-llm/commit/24dc1ef8cebed4639233f47c93c036a70063a6fe) strojenie: `TX = min(1024, max wątków targetu)`, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) pominięcie na CPU (`llvm`), [`ff9467e7fdcd`](https://github.com/mlc-ai/mlc-llm/commit/ff9467e7fdcdd76bdeb918b46c90f4bf219eb4be) rozszerzenie: bfloat16 |
| PR | [#1627](https://github.com/mlc-ai/mlc-llm/pull/1627), [#1735](https://github.com/mlc-ai/mlc-llm/pull/1735), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116), [#3211](https://github.com/mlc-ai/mlc-llm/pull/3211) |
| unpolar | **częściowa**: ggml CPU w b12110 scala tylko RMS_NORM + MUL, więc dołączenie dodawania residuala to mała łatka w `ggml_cpu_try_fuse_ops` (karta O12), ale tensor ubatcha 64 × 1 024 F32 ma 0,26 MB i zysk trzeba najpierw wykazać profilem |

**Problem.** W transformerze z pre-normą po każdym bloku jest `x = x + f(x)`, a zaraz potem `RMSNorm(x) · w`. Osobny kernel dodawania zapisuje sumę, a kernel normy czyta ją ponownie, czyli dwa uruchomienia kernela i dodatkowy pełny odczyt każdego wiersza.

**Mechanizm.** W HEAD `python/mlc_llm/compiler_pass/fuse_add_norm.py`:

1. Pass na grafie Relax dopasowuje `rms_norm(add(x1, x2), w)` i zastępuje go jednym `call_tir`, który zwraca parę `(normed, sum)`. Suma dalej trafia do pamięci, bo potrzebuje jej kolejny residual.
2. Kernel jest zaplanowany ręcznie (`tir.is_scheduled`): jeden blok wątków na wiersz tokenu (decode: `batch_size` wierszy, prefill: `seq_len` wierszy), `TX` wątków. Każdy wątek trzyma `hidden/TX` sum w rejestrach (`local`), zapisuje je, sumuje kwadraty w fp32, blok redukuje sumy w pamięci współdzielonej, a potem z rejestrów liczy `rsqrt(mean + eps) · x · w`.
3. Warunki: fp16 (bf16 od [#3211](https://github.com/mlc-ai/mlc-llm/pull/3211)) i `hidden % TX == 0`, gdzie `TX = min(1024, get_max_num_threads_per_block(target))` ([#1735](https://github.com/mlc-ai/mlc-llm/pull/1735); preset `iphone:generic` ma limit 256). W innym razie pass nic nie robi.
4. [#1627](https://github.com/mlc-ai/mlc-llm/pull/1627) przepisał też residual Llamy, Mistrala i Mixtrala w tensor parallelism na `ccl_allreduce(out) + residual`, żeby dodawanie stało tuż przed normą ([T37](#t37-dodawanie-residuala-wliczone-do-all-reduce)).
5. Faza 1 pipeline'u: `FuseAddRMSNorm(target) if target.kind.name != "llvm"`. Od [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116) CPU go pomija, bo kernel jest związany z `blockIdx` i `threadIdx` ([T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Autorzy sami nazwali to obejściem: „This is a temporary workaround that allows us to fuse "add" into RMSNorm once it is not fused into GEMM epilogue.” Kernel działa tylko na GPU, nie obejmuje modeli fp32 i po cichu nie włącza się, gdy `hidden` nie dzieli się przez `TX`.

**Jak przenieść do innych silników.** Dla każdego wiersza w jednym przejściu: policzyć `x1 + x2`, zapisać sumę (residual), w tej samej pętli sumować kwadraty, potem z rejestrów albo z L1 zapisać `norm · w`. Przy dwóch wyjściach fuzja nie może usunąć tensora sumy, tylko jego ponowny odczyt.

**Przydatność dla unpolar.** Częściowa. Wzorzec występuje w `qwen35` b12110 dwa razy na warstwę: `attn_residual` → `attn_post_norm` i `post_ffn` → norma następnej warstwy (na końcu `output_norm`). Jedyna fuzja CPU w b12110 to RMS_NORM + MUL ([#22423 w raporcie llama.cpp, T21](ggml-org--llama.cpp.md#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16): na MacBook Air M2, 1 wątek, test `RMS_NORM_MUL_ADD` ne=[1024,512], „1116.29 us/run” → „538.98 us/run”). Tabela fuzji Metala ma NORM_MUL, NORM_MUL_ADD i ADD_CHAIN, ale nie dodawanie przed normą ([raport llama.cpp, T53](ggml-org--llama.cpp.md#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)). Interpretacja: suma dla ubatcha 64 tokenów to 64 × 1 024 × 4 B = 0,26 MB, więc mieści się w cache L2 i fuzja oszczędza odczyt z cache, a nie z DRAM; przy 48 takich miejscach na przebieg zysk w czasie elementu będzie mały. Kroki:

1. W buildzie testowym `BasalRuntime` z callbackiem `cb_eval` zmierzyć na iPhone Air czas węzłów ADD, RMS_NORM i MUL w jednym elemencie wobec całego czasu elementu.
2. Tylko gdy te węzły przekroczą 2% czasu elementu (próg roboczy): w kopii llama.cpp (karta O12) dodać w `ggml_cpu_try_fuse_ops` wzorzec {ADD, RMS_NORM, MUL}, który dla każdego wiersza zapisuje sumę do węzła ADD, w tej samej pętli sumuje kwadraty i zapisuje `norm · w` do węzła MUL.
3. Zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` (nie powinien się zmienić) i odczyty w granicy 0,01 od stockowego b12110, bo kolejność sumowania kwadratów może się zmienić.

### T17. Połączone projekcje QKV oraz gate/up w jeden matmul

![T17: Połączone projekcje QKV oraz gate/up w jeden matmul](mlc-ai--mlc-llm/t17.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`69111ef78895`](https://github.com/mlc-ai/mlc-llm/commit/69111ef78895f140e9dbd87adeceac703a71c77d) wprowadzenie: `query_key_value_proj` i `gate_up_proj` w LLaMA, [`07491d456eb8`](https://github.com/mlc-ai/mlc-llm/commit/07491d456eb8de4c2dc1081d8c47279297d6af05) rozszerzenie: GPT-NeoX używa scalonej wagi z HF bez dzielenia, [`65506f3297cb`](https://github.com/mlc-ai/mlc-llm/commit/65506f3297cb6cb4f6ccca7e0c6cf6cbcff5577f) SLM: `nn.MultiLinear` zastąpione przez `Linear` + `split`, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) Qwen3.5: `c_attn` (Q z bramką, K, V) i `gate_up_proj` |
| PR | [#559](https://github.com/mlc-ai/mlc-llm/pull/559), [#667](https://github.com/mlc-ai/mlc-llm/pull/667), [#1365](https://github.com/mlc-ai/mlc-llm/pull/1365), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449) |
| unpolar | **częściowa**: mniej mnożeń na warstwę bez repackingu w pamięci, ale wymaga GGUF ze scalonymi tensorami (gate i up `qwen35` b12110 ładuje tylko osobno), a przy dzisiejszym BLAS-ie większa macierz powiększa bufor F32 Accelerate |

**Problem.** Kilka projekcji czyta te same aktywacje: Q, K i V w attention oraz gate i up w MLP. Osobne matmule to osobne kernele i osobne przejścia po aktywacjach, a w decode każdy z nich to osobny GEMV.

**Mechanizm.**

1. [#559](https://github.com/mlc-ai/mlc-llm/pull/559) (stara ścieżka, LLaMA): `query_key_value_proj` (3 × heads × head_dim) i `gate_up_proj` (2 × intermediate) zastępują osobne Linear. Konwersja skleja wagi z HF (`f_compute_relax_param`: `np.concatenate(torch_params, axis=0)`), a po matmulu `relax.op.split` dzieli wynik na 3 części (attention) albo 2 (MLP, potem `silu(gate) * up`). Opcja `combine_matmul` w `LlamaConfig` jest włączona, gdy kwantyzacja nie zaczyna się od `autogptq`.
2. [#667](https://github.com/mlc-ai/mlc-llm/pull/667): GPT-NeoX bierze scaloną wagę `query_key_value` z HF bez zmian i przekształca wynik do `(b, s, heads, 3·head_dim)` przed `split`, zamiast dzielić wagę przy ładowaniu.
3. HEAD: każdy model SLM w `python/mlc_llm/model/` ma scalone projekcje (np. `qkv_proj` i `gate_up_proj` + `op.split` w `llama_model.py`). Wynik QKV idzie do `paged_kv_cache.attention_with_fused_qkv` ([T15](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)). Tensor parallelism tnie scaloną wagę po segmentach (`tp.ShardSingleDim("_shard_qkv", segs=[q, k, v], dim=0)`, [T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)), a kwantyzacja traktuje ją jak jedną macierz ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)).
4. Qwen3.5 w HEAD (`qwen35_model.py`): `c_attn` liczy Q z bramką, K i V jednym Linear, MLP ma `gate_up_proj`. W warstwach Gated DeltaNet `in_proj_qkv` jest scalone jak w HF, ale `in_proj_z`, `in_proj_a` i `in_proj_b` to trzy osobne matmule.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Po scalonym matmulu dochodzi `split`, czyli kopia, jeśli nie zostanie wtopiona w następny kernel (stąd [T15](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)). Rozmiary grup kwantyzacji i podziały TP muszą dzielić każdy segment. W starej ścieżce checkpointy AutoGPTQ były wyłączone z fuzji.

**Jak przenieść do innych silników.** Wagi projekcji z tego samego wejścia skleić przy konwersji w jedną macierz, liczyć jeden GEMM i rozdzielać wynik widokami. Silnik, który dekwantyzuje całe macierze przed GEMM-em, musi przeliczyć bufor roboczy, bo rośnie z największą macierzą.

**Przydatność dla unpolar.** Częściowa. W b12110 `qwen35` ma już scalone `wqkv` w 18 warstwach GDN, ale Z (`wqkv_gate`), beta i alfa liczy osobno. W 24 warstwach `ffn_gate` i `ffn_up` są ładowane tylko jako osobne tensory. Warstwy attention przyjmą scalone `attn_qkv` z GGUF (`create_tensor_qkv`), ale `build_qkv(..., reshape=false)` robi wtedy `ggml_cont` z Q, K i V. llama.cpp po b12110 scalił w `qwen35` QKV z Z oraz beta z alfa ([raport llama.cpp, T48](ggml-org--llama.cpp.md#t48-scalone-projekcje-przy-konwersji-gguf-qkv-z-bramką-i-beta-z-alfa-w-jednym-gemm); PR #31028 dla qwen4exp: „+7% TG and +5% prefill”, sprzęt niepodany). Ten sam raport liczy koszt: backend BLAS dekwantyzuje całą macierz do bufora F32 o rozmiarze największej wagi, więc scalone QKV+Z dodałoby ok. 8,4 MB do piku iOS przy marginesie 11,1 MB. Interpretacja: scalone gate/up ma 2 × `n_ff` wierszy i powiększy ten bufor, jeśli przekroczy największą dzisiejszą macierz (według raportu llama.cpp prawdopodobnie `wqkv` z 6 144 wierszami). Sklejenie wierszy nie zmienia bloków Q8_0 (biegną wzdłuż K), więc wagi zostają te same. Kroki:

1. Nie robić tego przy dzisiejszym BLAS-ie; rozważać razem z kartą O07 (mnożenia bez BLAS-u) albo z BLAS-em liczonym w plastrach (karta O12, [raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)).
2. W kopii llama.cpp (karta O12): w `qwen35.cpp` ładować opcjonalny tensor gate/up i liczyć go jednym `build_lora_mm` z dwoma widokami; przekonwertować `pico-t` ze sklejonymi wierszami gate i up.
3. Zmierzyć na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego b12110.

### T18. Attention dzielona na nowe tokeny i historię, łączona przez LSE

![T18: Attention dzielona na nowe tokeny i historię, łączona przez LSE](mlc-ai--mlc-llm/t18.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`2f7793abecf1`](https://github.com/mlc-ai/mlc-llm/commit/2f7793abecf1ab4aa35275fc97d1fe525b71d6d8) wprowadzenie: kernele prefill i decode zapisują LSE, [`e6a3338b6564`](https://github.com/mlc-ai/mlc-llm/commit/e6a3338b6564c32f0e92620a5d6850dce93a284d) poprawka: kompilacja i `log2` w LSE prefillu, [`c0f6d0b54f54`](https://github.com/mlc-ai/mlc-llm/commit/c0f6d0b54f540a853d7523da45c97585bfcbc3c8) wprowadzenie: kernel scalania `_merge_state_inplace`, [`4a3797a7b804`](https://github.com/mlc-ai/mlc-llm/commit/4a3797a7b80489c1a40851e80b08a25469519fec) wprowadzenie: prefill na ciągłych K/V nowych tokenów (ragged), [`7be883cf2826`](https://github.com/mlc-ai/mlc-llm/commit/7be883cf282691f1795806463c9a3b3eb91b9f03) rejestracja obu kerneli w KV cache, [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) kernele przeniesione do TVM, [`11672d40e0fa`](https://github.com/mlc-ai/mlc-llm/commit/11672d40e0fadd86b3334a8a87d94b8ea4cf5dfa) jawne scalanie w trybie `extend` DeepSeek-V2 |
| PR | [#1594](https://github.com/mlc-ai/mlc-llm/pull/1594), [#1595](https://github.com/mlc-ai/mlc-llm/pull/1595), [#1596](https://github.com/mlc-ai/mlc-llm/pull/1596), [#1598](https://github.com/mlc-ai/mlc-llm/pull/1598), [#1599](https://github.com/mlc-ai/mlc-llm/pull/1599), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857), [#3147](https://github.com/mlc-ai/mlc-llm/pull/3147) |
| unpolar | **brak**: llama.cpp trzyma K i V warstwy w jednym ciągłym tensorze, a pytanie czyta komórki elementu w jednym wywołaniu FA; podział nie zmniejsza pracy, tylko dodaje bufor LSE i przebieg scalania |

**Problem.** W paged KV cache ([T3](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)) nowe tokeny prefillu i historia sekwencji leżą w różnych miejscach: nowe K/V są jeszcze w ciągłym tensorze batcha, historia w stronach, często wspólnych dla kilku sekwencji ([T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi), [T12](#t12-prefix-cache-na-stronicowanym-radix-tree)). Jeden kernel nad całością musiałby czytać wszystko przez tablicę stron.

**Mechanizm.** LSE (log-sum-exp wyników attention dla pary token, głowa) pozwala policzyć attention po rozłącznych częściach KV osobno i złożyć wynik dokładnie, bez ponownego czytania K/V.

1. [#1594](https://github.com/mlc-ai/mlc-llm/pull/1594): kernele TIR prefill i decode ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)) zapisują `lse[token, head]` w float32. [#1595](https://github.com/mlc-ai/mlc-llm/pull/1595) naprawia kompilację („PR #1594 fails to compile and this PR is a hot fix.”) i zmienia w prefillu `T.log` na `T.log2`, bo decode liczy w podstawie 2.
2. [#1598](https://github.com/mlc-ai/mlc-llm/pull/1598): `_attention_prefill_ragged` (`batch_prefill_ragged_kv`), ta sama maszyneria kafli prefillu, ale K/V nowych tokenów czytane z ciągłych tensorów ragged przez `kv_indptr`, bez stron.
3. [#1596](https://github.com/mlc-ai/mlc-llm/pull/1596): `_merge_state_inplace` dla każdej pary (token, głowa): s_max = max(s, s'), wagi 2^(s − s_max) i 2^(s' − s_max) po normalizacji, V = V·w + V'·w', S = log2(suma) + s_max; wektoryzacja po wymiarze głowy.
4. [#1599](https://github.com/mlc-ai/mlc-llm/pull/1599) rejestruje je jako `tir_attention_prefill_ragged` i `tir_attention_merge_state`, obok odpowiedników FlashInfer (`attention_kernel_prefill_with_ragged_kv_cache`, `merge_state_in_place`, [T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)). Zestaw TIR odwzorowuje więc FlashInfer.

Interpretacja (notatki): PagedKVCache w C++ (w TVM) liczy attention nowych zapytań po nowych K/V z maską przyczynową i bez stron, osobno attention po wcześniejszych stronach bez maski, a potem scala oba wyniki przez LSE; dzięki temu sekwencje po forku czytają wspólne strony. Ta orkiestracja jest w TVM, nie w tym repozytorium. W HEAD kernele są w TVM ([#2857](https://github.com/mlc-ai/mlc-llm/pull/2857)), a jawny przykład użycia to DeepSeek-V2 ([#3147](https://github.com/mlc-ai/mlc-llm/pull/3147)): w trybie `extend` `self_attn` liczy nowe tokeny, `cross_attn` skompresowany cache, a `paged_kv_cache.merge_attn_output_inplace(o1, lse1, o2, lse2)` łączy wyniki ([T32](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Dodatkowy bufor LSE float32 [tokeny, głowy], drugie uruchomienie kernela i jeden przebieg scalania po wyjściach. Oba kernele muszą liczyć LSE w tej samej podstawie logarytmu; #1595 naprawiał dokładnie tę niezgodność.

**Jak przenieść do innych silników.** W silniku ze stronicowanym albo współdzielonym KV: nowe tokeny liczyć po ich własnych, ciągłych K/V, historię osobno po stronach, a wyniki łączyć przez LSE. To ta sama matematyka co split-K w FlashAttention, więc kernel scalania jest krótki i wspólny dla obu przypadków.

**Przydatność dla unpolar.** Brak. W llama.cpp b12110 K i V warstwy attention to po jednym ciągłym tensorze, bez stron. Po `llama_memory_seq_cp` pytanie czyta komórki elementu przez listę wierszy `kv_rows` w jednym wywołaniu FlashAttention ([raport llama.cpp, T41](ggml-org--llama.cpp.md#t41-flash_attn_ext_rows-lista-wierszy-kv-dla-zunifikowanego-cache-wielu-sekwencji)). Podział nie zmniejsza pracy: 38–80 tokenów pytania i tak liczy attention po wszystkich pozycjach elementu w 6 warstwach, a dochodzi bufor LSE i przebieg scalania. W MLC technika służy stronicowaniu i współdzieleniu stron, których unpolar nie ma.

### T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet

![T19: Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](mlc-ai--mlc-llm/t19.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) wprowadzenie: `kHybrid`, model Qwen3.5 i kernel Gated DeltaNet w TIR, [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) poprawka: RNNState także przy FlashInfer, prefix cache i speculative decoding wyłączone dla hybryd |
| PR | [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449), [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579) |
| unpolar | **częściowa**: ten sam model co w unpolar, ale rekurencja GDN w MLC idzie token po tokenie w fp32, tak jak operator CPU w b12110, więc nie daje szybszego prefillu (O08); przenieść się da tylko układ i precyzję stanu (O11, najwyżej ~1,3 MB) |

**Problem.** Qwen3.5 ma dwa rodzaje warstw. Co czwarta warstwa to pełna attention z KV cache rosnącym z kontekstem. Pozostałe to Gated DeltaNet (GDN, linear attention ze stanem rekurencyjnym: macierz S o wymiarach K × V na głowę, aktualizowana regułą delta i wygaszana bramką). Stan GDN ma stały rozmiar. Silnik MLC obsługiwał albo PagedKVCache (`kKVCache`), albo RNNState (`kRNNState`, RWKV), ale nie oba naraz.

**Mechanizm.** W HEAD (`cpp/serve/model.cc`, `python/mlc_llm/model/qwen35/qwen35_model.py`):

1. `KVStateKind::kHybrid = 3`. `_infer_kv_state_kind` zwraca „hybrid” dla `qwen3_5*`. `CreateKVCache` tworzy PagedKVCache tylko dla warstw attention (`num_hidden_layers = num_attention_layers`) oraz RNNState z `max_batch = max_num_sequence + prefix_cache_max_num_recycling_seqs` i `max_history = max(max_history_size, 1)`, czyli 1. `AddNewSequence`, `ForkSequence`, `RemoveSequence`, `PopNFromKVCache` i `Reset` trafiają do obu obiektów, a `begin_forward`/`end_forward` otaczają na obu każde wywołanie modelu. Pojemność liczy tylko PagedKVCache. Hybryda zawsze woła `batch_prefill`/`batch_decode`, bez wariantów jednosekwencyjnych ([T21](#t21-osobne-funkcje-prefill-i-decode-dla-jednej-sekwencji)).
2. Warstwa i jest attention, gdy `(i+1) % 4 == 0`. Attention ma połączone QKV z bramką wyjścia, RMSNorm na q i k oraz częściowe RoPE (`rotary_dim = head_dim * 0.25`).
3. Warstwa GDN: projekcje `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` na wszystkich pozycjach naraz (GEMM). Potem przyczynowa konwolucja depthwise (jądro 4) jako op TE nad `[conv_state ‖ qkv]`, równoległa po pozycjach. `conv_state` `(b, 3, qkv_dim)` jest w dtype modelu (stan 1 RNNState). Dalej SiLU, normalizacja L2 q i k w fp32 z rzutowaniem z powrotem, a także `gate = exp(-exp(A_log) * softplus(alpha + dt_bias))` i `beta = sigmoid(b)` w fp32.
4. Rekurencja `create_gated_delta_net_func`: blok = (sekwencja, głowa wartości), wątek = kolumna c stanu (V = 128 wątków). Wątek kopiuje swoją kolumnę z `state_in` do `state_out` i w pętli `for t in range(seq_len)` liczy szeregowo: `S[:,c] *= g_t`, `o = Σ S[r,c]·k_t[r]`, `S[r,c] += k_t[r]·β_t·(v_t[c] − o)`, `o = Σ S[r,c]·q_t[r] / √K`. Wszystko w fp32, stan w pamięci globalnej, bez shared memory i tilingu. Kernel jest oznaczony `tirx.is_scheduled`, więc dlight go nie zmienia. Komentarz w kodzie: „matching RWKV6's approach” ([T20](#t20-prefill-modeli-rekurencyjnych-projekcje-jako-gemm-i-jedna-sekwencyjna-rekurencja-w-kernelu)). To nie jest forma chunked.
5. Na każdy krok i warstwę GDN: `rnn_state_get` (kopia do ciągłego tensora; docstring dopuszcza pominięcie kopii przy jednej sekwencji, a runtime jest w TVM), kernel, `rnn_state_set` (zapis z powrotem). Wartości początkowe to stałe `R.const`, bo „TVMs memory planner was reusing the initialization tensor's backing memory” (05f79e11).
6. [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579) (PR modelu LFM2): `create_rnn_state` jest pobierane zawsze (wcześniej tylko bez FlashInfer). Radix prefix cache jest wyłączany, bo „recurrent state cannot be restored at arbitrary prefix positions”, sloty recycling ustawione na 0, a speculative decoding odrzucane. Fork hybrydy zostaje tylko dla n > 1, na końcu prefillu rodzica ([T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi), [T12](#t12-prefix-cache-na-stronicowanym-radix-tree)).

**Efekt.** Commity i PR nie podają pomiarów. PR #3449 podaje tylko zakres testu: „Tested with Qwen3.5-0.8B, 2B, 4B, 9B (fp16), and 9B (q4f16_1) on Metal via MLCEngine.”

**Koszty i ograniczenia.** Prefill GDN ma b × n_vh × 128 wątków niezależnie od długości promptu (Interpretacja: dla 0.8B i jednej sekwencji 16 × 128 = 2 048). Każdy wątek wykonuje około 4·K kolejnych FMA na token na kolumnie w pamięci globalnej, więc długi prompt czeka na opóźnienie. Kernel jest związany z wątkami GPU i nie ma wariantu CPU ([T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)). Stan liczy się w slotach, nie w tokenach, i estymator pojemności go pomija ([T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal)). Bez historii (`max_history` 1) nie da się cofnąć stanu. Interpretacja (za notatkami, niesprawdzona w działaniu): packed prefill wielu sekwencji puściłby jedną rekurencję przez granice sekwencji. LFM2 ogranicza batch do 1, Qwen3.5 nie.

**Jak przenieść do innych silników.** Jedna przestrzeń identyfikatorów sekwencji nad dwoma magazynami: KV dla warstw attention i sloty stanu dla warstw rekurencyjnych. Każdą operację cyklu życia trzeba wykonać na obu, a pamięć liczyć dla obu. Fork stanu rekurencyjnego to kopia całego slotu, a reużycie prefiksu wymaga zapisanych stanów w punktach reużycia.

**Przydatność dla unpolar.** Częściowa. To jedyna technika MLC dla dokładnie tego modelu, który uruchamia unpolar (`qwen35`, 18 warstw GDN i 6 attention). Rozstrzyga jednak fakt negatywny: rekurencja w MLC ma ten sam kształt co operator CPU `GATED_DELTA_NET` w b12110 (token po tokenie w F32, równolegle tylko po 16 głowach). Istnieje tylko jako kernel GPU testowany na Metal, a formy chunked brak, więc karta O08 nie ma tu czego przenieść. Lepszego wzorca dla Maca też nie ma: kernel GDN na Metal w llama.cpp również idzie token po tokenie. Przenieść da się układ stanu. MLC trzyma S w fp32, a w dtype modelu tylko stan conv. Interpretacja: w wymiarach MLC dla 0.8B (16 głów, K = V = 128, `qkv_dim` 6 144, jądro conv 4) dwie sekwencje to 2 × 18 warstw × (1 048 576 B + 3 × 6 144 × 4 B) = 40,40 MB. To dokładnie pozycja ledgera, jeśli b12110 trzyma oba stany w F32 przy `n_seq_max` 2. S miałby wtedy 37,75 MB, a stan conv 2,65 MB. Stan rośnie z liczbą slotów, co wykorzystuje krok w [T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi). Kroki:

1. Na Macu w buildzie CPU b12110 z `pico-t` wypisać typy i rozmiary tensorów stanu rekurencyjnego przy `n_seq_max` 1 i 2. Potwierdzić albo odrzucić rozkład 37,75 + 2,65 MB.
2. Jeśli stan conv jest w F32: w kopii b12110 (karta O12) trzymać tylko stan conv w F16, jak MLC, a S zostawić w F32 (karta O11). Na iPhone Air zmierzyć trzy świeże procesy: pik `phys_footprint` (oczekiwane do −1,33 MB), ms na element, odczyty w granicy 0,01 od stock b12110.
3. Do karty O08 szukać formy chunked (bloki tokenów jako iloczyny macierzy) poza MLC.

### T20. Prefill modeli rekurencyjnych: projekcje jako GEMM i jedna sekwencyjna rekurencja w kernelu

![T20: Prefill modeli rekurencyjnych: projekcje jako GEMM i jedna sekwencyjna rekurencja w kernelu](mlc-ai--mlc-llm/t20.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`0fb027f78b4f`](https://github.com/mlc-ai/mlc-llm/commit/0fb027f78b4f138c54988381e734e8263e300a99) wprowadzenie: funkcja `prefill` RWKV-4 i kernel `wkv`, [`1f70d7177c25`](https://github.com/mlc-ai/mlc-llm/commit/1f70d7177c25162d159ad3d526bfb2c8061c5638) ten sam układ w RWKV5 we flow SLM, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starego flow z `rwkv.py`, [`5243b27a383c`](https://github.com/mlc-ai/mlc-llm/commit/5243b27a383c1d111503a35d1c1ad74cc4455962) RWKV6: `create_wkv6_func` ze stanem macierzowym, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) Gated DeltaNet w Qwen3.5 według tego samego wzoru |
| PR | [#615](https://github.com/mlc-ai/mlc-llm/pull/615), [#1787](https://github.com/mlc-ai/mlc-llm/pull/1787), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#1977](https://github.com/mlc-ai/mlc-llm/pull/1977), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449) |
| unpolar | **brak**: llama.cpp b12110 już liczy projekcje GDN na cały ubatch i rekurencję jednym opem `GATED_DELTA_NET` token po tokenie; kernel GDN w MLC jest tak samo szeregowy, a formy chunked z karty O08 MLC nie ma |

**Problem.** Przed [#615](https://github.com/mlc-ai/mlc-llm/pull/615) RWKV miał skompilowaną tylko funkcję `decode`, a `llm_chat.cc` („running decode function when prefill is not available”) wołał ją dla każdego tokenu promptu. Prefill n tokenów to było n przejść przez całą sieć, w których każda projekcja była GEMV.

**Mechanizm.**

1. [#615](https://github.com/mlc-ai/mlc-llm/pull/615) (`mlc_llm/relax_model/rwkv.py`): `create_func(..., "prefill" | "decode")` tworzy obie funkcje z jednego modułu, z `input_ids (1, n)` i n ograniczonym przez `tir_var_upper_bound` do długości kontekstu.
2. Token shift dla wszystkich pozycji jednym opem TE (`_te_concat_saved_x`: x_prev[0] to zapisany stan, x_prev[i] = x[i−1]), mieszanie xk/xv/xr elementowo po [n, hidden], a key, value, receptance i output jako `Linear` na [n, hidden], czyli GEMM.
3. Rekurencja WKV to jedno `call_tir` do `create_wkv_func`: hidden_size/32 bloków po 32 wątki, wątek na kanał. Stan kanału (licznik A, mianownik B, bieżący maksymalny wykładnik P, wszystko float32) leży w rejestrach, a pętla `for j in range(context_length)` idzie szeregowo po tokenach. Końcowe A/B/P wracają do stanu; `tir.is_scheduled` wyłącza dlight.
4. `_te_get_last_x` zostawia ostatni wiersz jako nowy stan shiftu, a po ostatniej warstwie tylko ostatni token przechodzi przez `ln_out` i LM head (logity (1, 1, vocab)).

„Równoległy” znaczy więc: równoległy po tokenach w każdej projekcji i po kanałach w rekurencji; czas płynie szeregowo w jednym kernelu (bez scanu chunked ani asocjacyjnego), a liczba wywołań na warstwę spada z O(n) do O(1).

Plik zniknął razem ze starym flow ([#1928](https://github.com/mlc-ai/mlc-llm/pull/1928)). Ten sam układ mają RWKV5 ([#1787](https://github.com/mlc-ai/mlc-llm/pull/1787)) i RWKV6 ([#1977](https://github.com/mlc-ai/mlc-llm/pull/1977), w HEAD `create_wkv6_func`: stan [batch, głowy, head_size, head_size] w `RNNState`, siatka batch × głowy, wątek na wiersz stanu, szeregowe `for t in range(seq_len)`). [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449) zrobił tak samo Gated DeltaNet w Qwen3.5 („matching RWKV6's approach”): projekcje `in_proj_*` na całą sekwencję, potem `gated_delta_net` z wątkiem na kolumnę stanu 128 × 128 w float32, szeregowo po tokenach, ze stanem w globalnym buforze `state_out` (bez shared memory i bez kafli) ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

**Efekt.**

- PR #615 (sprzęt niepodany): „Enable parallel prefill for RWKV, speed up prefill stage more than 10x”.
- PR #615: „perf with latest unity branch on 3080: 3b: 173.648 tok/s 7b: 104.372 tok/s” (PR nie mówi, czy to prefill, czy decode).
- Commity RWKV5, RWKV6 i Qwen3.5 nie podają pomiarów.

**Koszty i ograniczenia.** Równoległość rekurencji jest ograniczona liczbą kanałów (RWKV-4: hidden_size wątków; GDN: b × głowy V × 128), a czas rośnie liniowo z długością promptu. Bufory są planowane na górną granicę długości. Kernele są związane z `blockIdx`/`threadIdx`, więc działają tylko na GPU; hidden_size musi dzielić się przez 32.

**Jak przenieść do innych silników.** Dla modeli rekurencyjnych: wszystkie projekcje liczyć raz na cały chunk jako GEMM, rekurencję stanu w jednym kernelu z pętlą po tokenach, a logity tylko dla ostatniego tokenu. Następny krok, którego MLC nie robi, to forma chunked (bloki tokenów jako mnożenia macierzy), która zrównolegla także czas.

**Przydatność dla unpolar.** Brak. Oba elementy tej techniki są już w llama.cpp b12110: projekcje warstw `qwen35` idą na cały ubatch (przez BLAS od 32 tokenów), a każda z 18 warstw Gated DeltaNet to jeden op `GATED_DELTA_NET`. Kernel CPU tego opu liczy rekurencję F32 token po tokenie, równolegle tylko po 16 głowach ([raport llama.cpp, T43](ggml-org--llama.cpp.md#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)). Kernel GDN w MLC ma ten sam szeregowy układ, więc nie ma tu algorytmu do przeniesienia. Dźwignią karty O08 jest forma chunked na mnożeniach macierzy, której MLC nie ma ani dla RWKV, ani dla Qwen3.5; w b12110 jej stara wersja grafowa jest martwym kodem.

### T21. Osobne funkcje prefill i decode dla jednej sekwencji

![T21: Osobne funkcje prefill i decode dla jednej sekwencji](mlc-ai--mlc-llm/t21.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`46b606cc0e18`](https://github.com/mlc-ai/mlc-llm/commit/46b606cc0e186f7ebe365577fea176dca9669a73) wprowadzenie: `prefill` i `decode` jako embedding na wejściu, logity na wyjściu, wołane przy jednej sekwencji, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) wyjątek: hybryda Qwen3.5 zawsze w funkcjach batch |
| PR | [#1724](https://github.com/mlc-ai/mlc-llm/pull/1724), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449) |
| unpolar | **brak**: llama.cpp buduje graf przy każdym wywołaniu z rzeczywistymi kształtami, więc wywołanie z jedną sekwencją już jest „funkcją batch 1”, a sam MLC tej ścieżki dla hybrydy Qwen3.5 nie używa |

**Problem.** Funkcje batchowe ([T5](#t5-silnik-serwujący-z-continuous-batching-i-funkcjami-modelu-dla-batcha)) mają symboliczny wymiar `batch_size`, wejście ragged i `logit_positions` do wycięcia wierszy ([T6](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach)). Kompilator generuje dla nich kernele ogólne. Na urządzeniu, gdzie w kroku prawie zawsze jest jedna sekwencja, ta ogólność nic nie daje.

**Mechanizm.**

1. [#1724](https://github.com/mlc-ai/mlc-llm/pull/1724) (2024-02-07): „change the signature of `decode` and `prefill` to embed-in-logit-out when using paged kv cache” oraz „run `decode` / `prefill` instead of `batch_decode` / `batch_prefill` when batch size = 1 in mlc serve”.
2. Llama eksportuje obok funkcji batchowych `prefill` z wejściem `[1, "seq_len", hidden]`, w którym ostatnią pozycję bierze op `index_last_token` (bez gathera po `logit_positions`), i `decode` z wejściem `[1, 1, hidden]`. `FunctionTable` ładuje je jako `single_batch_prefill_func_` i `single_batch_decode_func_`. W HEAD `llama_model.py` eksportuje nadal `prefill`, `decode`, `batch_prefill`, `batch_decode` i `batch_verify`.
3. HEAD, `cpp/serve/model.cc`: `BatchPrefill` wybiera ścieżkę pojedynczą, gdy `seq_ids.size() == 1 && !padded` (z `single_batch_extend_func_`, gdy sekwencja ma już KV), a `BatchDecode`, gdy `seq_ids.size() == 1`. Wyjątki: modele token-aware i `KVStateKind::kHybrid` zawsze wołają funkcje batch. Komentarz z [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449): „Hybrid always uses batch_prefill (single_batch prefill has tensor-based GDN args).” `qwen35_model.py` eksportuje tylko `embed`, `batch_prefill`, `batch_decode`, `batch_verify` i funkcje tworzenia stanu. W `BatchTreeDecode` gałąź jest wyłączona: `if (0 && seq_ids.size() == 1)`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Dwie dodatkowe skompilowane funkcje na model, czyli większa biblioteka i dłuższa kompilacja. Interpretacja: zysk bierze się ze statycznego kształtu 1 (harmonogramy GEMV z dlight, [T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli), bez gathera i bez metadanych ragged), więc dotyczy głównie decode; prefill jednej sekwencji różni się od batchowego tylko brakiem gathera.

**Jak przenieść do innych silników.** W silniku z kompilacją przed uruchomieniem warto wyeksportować obok wersji dynamicznej wariant ze stałym batchem 1 i wybierać go w czasie działania, jeśli w kroku jest jedna sekwencja. Każdy rodzaj stanu (tu rekurencyjny stan Gated DeltaNet) musi mieć wtedy obie sygnatury, inaczej wariant wypada.

**Przydatność dla unpolar.** Brak. llama.cpp nie kompiluje funkcji z góry: graf ggml powstaje przy każdym `llama_decode` z faktyczną liczbą tokenów i sekwencji, a unpolar zawsze podaje jedną sekwencję. Nie ma więc ogólnej wersji, którą trzeba by zastąpić. Zysk wskazany wyżej jako interpretacja (GEMV przy kształcie 1) dotyczy decode, a unpolar liczy tylko prefill 38–960 tokenów. Do tego hybryda Qwen3.5 w MLC w ogóle nie korzysta z tej ścieżki, bo stan Gated DeltaNet ma w funkcjach pojedynczych inną sygnaturę.

### T22. GEMM dla małych batchy kierowany do harmonogramu w stylu GEMV

![T22: GEMM dla małych batchy kierowany do harmonogramu w stylu GEMV](mlc-ai--mlc-llm/t22.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`3f05a1f58787`](https://github.com/mlc-ai/mlc-llm/commit/3f05a1f587871cffabcf5884a515e6eff0e38a53) wprowadzenie: pass `LowBatchGemvSpecialize`, [`60597635082f`](https://github.com/mlc-ai/mlc-llm/commit/60597635082f6888fb50847b27e112102167543a) poprawka: `continue` zamiast asercji, gdy funkcja nie ma dokładnie jednej zmiennej symbolicznej |
| PR | [#1769](https://github.com/mlc-ai/mlc-llm/pull/1769), [#3082](https://github.com/mlc-ai/mlc-llm/pull/3082) |
| unpolar | **brak**: pass dotyczy GEMM-ów z 2–8 wierszami, czyli decode kilku sekwencji na GPU, a na `llvm` nic nie zmienia; unpolar prefilluje jedną sekwencję ubatchami po 64 albo 128 tokenów, a llama.cpp już wybiera ścieżkę mnożenia według liczby wierszy |

**Problem.** Przy decode kilku sekwencji naraz matmul ma 2–8 wierszy aktywacji. Reguła `dl.gpu.Matmul` kafelkuje pod dużą liczbę wierszy, więc większość kafla liczy pustkę, a reguła `dl.gpu.GEMV` obsługuje tylko jeden wiersz.

**Mechanizm.** HEAD `python/mlc_llm/compiler_pass/low_batch_specialization.py`, faza 4 pipeline'u, przed regułami dlight ([T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)):

1. Dla każdego PrimFunc pass próbuje `dl.gpu.LowBatchGEMV(bucket)` dla `buckets = [2, 4]`. Jeśli któraś próba zostawia funkcję bez zmian (`structural_equal`), funkcja nie jest GEMM-em do specjalizacji i pass ją pomija.
2. Bufory funkcji muszą mieć dokładnie jedną zmienną symboliczną (liczbę wierszy `n`); w innym razie `continue` (od [#3082](https://github.com/mlc-ai/mlc-llm/pull/3082), wcześniej asercja).
3. Pass planuje tę samą funkcję także regułą `dl.gpu.Matmul()` i składa ciało `if n <= 2: GEMV(bucket 2) elif n <= 8: GEMV(bucket 4) else: Matmul`. Warunki są opakowane w `gpu_thread_invariant`, a funkcja dostaje atrybuty `tirx.is_scheduled` i `tirx.HoistIfThenElseExprWithBlock`, więc dlight jej już nie dotyka.
4. Decode jednego tokenu obsługuje zwykła reguła `dl.gpu.GEMV`, a ponad 8 wierszy zwykły Matmul.

Pass jest wstawiony dla każdego targetu, ale używa reguł GPU, więc działa na CUDA, ROCm, Metal, Vulkan, OpenCL i WebGPU. Interpretacja: na `llvm` reguły GPU się nie stosują, funkcja zostaje równa i pass ją pomija ([T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Trzy ścieżki kodu w każdym takim kernelu zwiększają binarkę i czas kompilacji. Progi 2 i 8 są stałe, a powyżej 8 wierszy zostaje zwykły kafelkowany Matmul.

**Jak przenieść do innych silników.** Wybierać kernel według faktycznej liczby wierszy aktywacji: redukcja w stylu GEMV dla kilku wierszy, kafelkowany GEMM dla wielu. Jeśli liczba wierszy jest znana dopiero w czasie działania, wybór można zrobić w jednym kernelu warunkiem niezależnym od wątku, jak tutaj.

**Przydatność dla unpolar.** Brak. To optymalizacja decode dla kilku sekwencji na GPU, a unpolar nie generuje tokenów i ma jedną sekwencję. W b12110 wybór według liczby wierszy już istnieje na CPU: BLAS od 32 wierszy ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), tinyBLAS od 2 wierszy (Q8_0 tylko w buildzie z `dotprod`) i `vec_dot` dla pozostałych ([raport llama.cpp, T13](ggml-org--llama.cpp.md#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)). Interpretacja: kilka wierszy pojawia się w unpolar tylko w ogonie prefillu pytania (np. 70 tokenów przy `n_ubatch` 64 to 64 + 6) i w LM head dla jednej pozycji wyjściowej; obie sytuacje już trafiają do kerneli CPU ggml.

### T23. Dwuetapowy softmax z temperaturą dla dużych słowników

![T23: Dwuetapowy softmax z temperaturą dla dużych słowników](mlc-ai--mlc-llm/t23.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`ff72113272a4`](https://github.com/mlc-ai/mlc-llm/commit/ff72113272a4e5073c4ed18c6a11b80a3f677755) wprowadzenie: pass `RewriteTwoStageSoftmax`, [`c0306602492c`](https://github.com/mlc-ai/mlc-llm/commit/c0306602492c8a6c89eb0dd679a0ef50f5313173) poprawka: usunięcie przekształcenia `log2e`/`exp2`, [`cd0993390e96`](https://github.com/mlc-ai/mlc-llm/commit/cd0993390e964523f7a69d07c1b92796ce0c8a8a) zastąpienie: `AttachSoftmaxWithTemperature` z temperaturą w kernelu, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) na CPU (`llvm`) kernele bez harmonogramu, [`8b2195c9ab6f`](https://github.com/mlc-ai/mlc-llm/commit/8b2195c9ab6f91f8f7fb404a627a0c318151eefb) rozszerzenie: maska `active_vocab_size`, [`a0f0436008fd`](https://github.com/mlc-ai/mlc-llm/commit/a0f0436008fd6668f03bccb562b25fbc5d1a7e33) poprawka: wyścig w redukcji w pamięci współdzielonej |
| PR | [#2220](https://github.com/mlc-ai/mlc-llm/pull/2220), [#2269](https://github.com/mlc-ai/mlc-llm/pull/2269), [#2280](https://github.com/mlc-ai/mlc-llm/pull/2280), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116), [#3383](https://github.com/mlc-ai/mlc-llm/pull/3383), [#3580](https://github.com/mlc-ai/mlc-llm/pull/3580) |
| unpolar | **brak**: unpolar liczy softmax w float32 tylko po logitach kilku kodów opcji na ostatniej pozycji, więc nie ma dużego słownika, który trzeba by rozłożyć na wiele bloków GPU |

**Problem.** Sampling potrzebuje prawdopodobieństw z logitów o długości słownika (dziesiątki do setek tysięcy wartości) dla każdej sekwencji. Zwykły softmax daje jednemu wierszowi jeden blok GPU, więc przy małym batchu GPU stoi prawie puste. [#2220](https://github.com/mlc-ai/mlc-llm/pull/2220): „when vocabulary size is large, the normal softmax cannot have high-enough parallelism on GPU”.

**Mechanizm.** HEAD `python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py`, wszystko w float32:

1. Kernel `chunk_lse` dzieli słownik na kawałki po 4096 (dopełnienie i pozycje od `active_vocab_size` dostają najmniejszą wartość float32). Dla T > 1e-5 liczy x' = x / T, a dla każdego kawałka maksimum m_c i s_c = log Σ exp(x' − m_c). Dla T ≤ 1e-5 zamiast sumy liczy, ile pozycji równa się maksimum.
2. Kernel `softmax_with_chunked_sum` łączy kawałki: M = max m_c, S = Σ exp(s_c + m_c − M), p = exp(x/T − (log S + M)). Przy T ≤ 1e-5 wynik to argmax z równym podziałem przy remisach. Harmonogram GPU: blok na parę (wiersz, kawałek), `TX = 32`, `TY = max_threads/32`, redukcje w pamięci współdzielonej, unroll 64. Pierwszy kernel planują reguły dlight ([T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)).
3. Historia: [#2220](https://github.com/mlc-ai/mlc-llm/pull/2220) wprowadził dwa etapy przez przepisanie `nn.softmax`. [#2269](https://github.com/mlc-ai/mlc-llm/pull/2269) usunął przekształcenie przez `log2e`, bo „under the case of low temperature, the log2e transformation is not numerically stable, which may cause the softmax result not summing up to 1”. [#2280](https://github.com/mlc-ai/mlc-llm/pull/2280) zastąpił pass funkcją z wtopionym dzieleniem przez temperaturę. Na CPU kernele nie dostają harmonogramu ([#3116](https://github.com/mlc-ai/mlc-llm/pull/3116), [T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)). [#3580](https://github.com/mlc-ai/mlc-llm/pull/3580) naprawił wyścig w redukcji, który dawał złe prawdopodobieństwa na WebGPU bez subgroups.

**Efekt.**

- PR #2280 (bez sprzętu i liczb): „Unit benchmark shows that the inline of division does no harm to the softmax. When batch size is large, the inlined softmax can have better performance than a standalone divide kernel, which takes much time when batch size is large.”

**Koszty i ograniczenia.** Dwa przejścia po słowniku i dodatkowy bufor `(B, ceil(V/4096))`. Zysk tylko przy małym B i dużym V. Temperatura ≤ 1e-5 jest w kernelu traktowana jako greedy.

**Jak przenieść do innych silników.** Softmax jednego długiego wiersza dzielić na kawałki: każdy liczy własne maksimum i sumę, a drugi etap łączy je przez log-sum-exp. Ta sama algebra scala częściowe wyniki attention ([T18](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)).

**Przydatność dla unpolar.** Brak. unpolar nie liczy softmaxu po słowniku: bierze z llama.cpp logity ostatniej pozycji i w `BasalRuntime` liczy float32 softmax z temperaturą tylko po kodach opcji, czyli po kilku liczbach na CPU. Interpretacja: jedyna przydatna obserwacja jest numeryczna, nie wydajnościowa: przy niskiej temperaturze MLC musiał wycofać `exp2` z `log2e`, więc kalibracja unpolar powinna zostać przy dzieleniu przez T i odejmowaniu maksimum przed `exp` w float32.

### T24. Przetwarzanie logitów na urządzeniu: bias, kary i maska gramatyki

![T24: Przetwarzanie logitów na urządzeniu: bias, kary i maska gramatyki](mlc-ai--mlc-llm/t24.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`e30a457a8369`](https://github.com/mlc-ai/mlc-llm/commit/e30a457a8369f64cb38de1cc6357db23aacf349b) wprowadzenie: `LogitProcessor` z kernelami w bibliotece modelu, koniec kar i softmaxu na CPU, [`2872f70be279`](https://github.com/mlc-ai/mlc-llm/commit/2872f70be279a289f5823c5ccfda474c4531e373) strojenie: liczba wątków zależna od targetu, [`af7ef3e2aaed`](https://github.com/mlc-ai/mlc-llm/commit/af7ef3e2aaed09aa06654f67662b395869628431) rozszerzenie: kopie H2D na osobnym copy stream (CUDA, ROCm), [`65f97160133c`](https://github.com/mlc-ai/mlc-llm/commit/65f97160133c1264ca85bea5e940199ca778d811) ChatModule: softmax na GPU po karach liczonych na CPU, [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunięcie ChatModule razem z tą ścieżką, [`e0e779a0a021`](https://github.com/mlc-ai/mlc-llm/commit/e0e779a0a021a00cac7fa44344fc46d5a169d37a) bufory hosta w preferowanej pamięci hosta, [`fe79e9accbb7`](https://github.com/mlc-ai/mlc-llm/commit/fe79e9accbb73c2c2bf2a8028886796c2c25355e) poprawka: znak kary za powtórzenia, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) rozszerzenie: pętle szeregowe dla targetu `llvm` |
| PR | [#1828](https://github.com/mlc-ai/mlc-llm/pull/1828), [#1955](https://github.com/mlc-ai/mlc-llm/pull/1955), [#2058](https://github.com/mlc-ai/mlc-llm/pull/2058), [#2288](https://github.com/mlc-ai/mlc-llm/pull/2288), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440), [#2468](https://github.com/mlc-ai/mlc-llm/pull/2468), [#2937](https://github.com/mlc-ai/mlc-llm/pull/2937), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116) |
| unpolar | **brak**: unpolar nie stosuje biasu, kar ani gramatyki; softmax po samych kodach opcji daje to, co maska, bez przechodzenia po słowniku |

**Problem.** Przed samplingiem logity trzeba zmienić: dodać bias wybranych tokenów, odjąć kary za obecność, częstość i powtórzenia oraz wyzerować tokeny, których nie dopuszcza gramatyka. Przed [#1828](https://github.com/mlc-ai/mlc-llm/pull/1828) silnik kierował każdy batch z repetition penalty albo temperaturą 0 (`RequireGPUSoftmax`) do softmaxu na CPU, po kopii pełnych logitów na hosta.

**Mechanizm.**

1. Pass `AttachLogitProcessFunc` (`python/mlc_llm/compiler_pass/attach_logit_processor.py`) dokłada do biblioteki modelu trzy funkcje TIR działające w miejscu: `apply_logit_bias_inplace` (rzadka lista (wiersz, token, bias), wątek na wpis), `apply_penalty_inplace` (rzadka lista (wiersz, token, licznik): logit −= presence + count·frequency, potem kara za powtórzenia, która w HEAD mnoży logity ujemne i dzieli dodatnie, po poprawce znaku w #2937) oraz `apply_bitmask_inplace` (jedno słowo 32-bit na 32 tokeny; odrzucone tokeny dostają `T.min_value("float32")`, przy wprowadzeniu −1e10).
2. `LogitProcessor::InplaceUpdateLogits` (`cpp/serve/logit_processor.cc`) woła je w kolejności bias, kary, maska, a `ComputeProbsFromLogits` liczy `softmax_with_temperature` ([T23](#t23-dwuetapowy-softmax-z-temperaturą-dla-dużych-słowników)). Host buduje zwarte tablice w stylu CSR w prealokowanych buforach o rozmiarze `max_num_token` × V, kopiuje na urządzenie tylko użyty prefiks i pomija kernel, gdy żadne żądanie go nie potrzebuje. Od #2468 bufory leżą w pamięci zwracanej przez `GetPreferredHostDevice`.
3. #1955 ogranicza wątki na blok przez `get_max_num_threads_per_block(target)`. #2058 przenosi małe kopie H2D na osobny stream, ale tylko na CUDA i ROCm ([T26](#t26-mniej-synchronizacji-urządzenia-bez-zbędnych-barier-osobny-copy-stream-i-pinned-memory)).
4. [#2288](https://github.com/mlc-ai/mlc-llm/pull/2288) w starym ChatModule (runtime jednej sekwencji) odsyłał logity po karze liczonej na CPU z powrotem na GPU, do softmaxu modelu, zamiast `ApplySoftmaxWithTemperatureOnCPU`. Ta ścieżka zniknęła z ChatModule w #2440.
5. [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116): dla targetu `llvm` te same funkcje są pętlami szeregowymi (`T.serial(num_seq * vocab_size)` dla maski) zamiast kerneli z 1024 wątkami na blok.

**Efekt.**

- #1828 (bez sprzętu i liczb): „Preliminary results show that LogitProcessor brings a bit perf improvement when any processing is needed.”
- #2288 (ChatModule, sprzęt niepodany): „It improved 10 to15% for decode performance for few llm models (Qwen model uplifted from 10.8 tok/sec - > 11.8 tok/sec)”.

**Koszty i ograniczenia.** Bufory hosta `max_num_token` × V (kilka tablic int32 i float32) są rezerwowane z góry. Maskę gramatyki nadal liczy CPU, osobno dla każdego żądania, i kopiuje ją H2D w każdym kroku ([T63](#t63-maska-tokenów-gramatyki-liczona-z-góry-dla-stanów-później-xgrammar)). #2288 dodał pełną kopię logitów H2D, żeby uniknąć softmaxu na CPU.

**Jak przenieść do innych silników.** Edycję logitów zrobić jako małe kernele działające w miejscu, na rzadkich wejściach (tylko tokeny z biasem albo z historii), z pominięciem kernela, gdy żadne żądanie go nie używa. Na hosta nie wracają wtedy pełne logity, a na urządzenie trafiają tylko krótkie listy.

**Przydatność dla unpolar.** Brak. unpolar nie stosuje biasu, kar ani gramatyki: po prefillu pytania bierze logity kodów opcji z ostatniej pozycji i liczy po nich softmax float32 z temperaturą. Maska z `T.min_value("float32")` daje zerowe prawdopodobieństwo wszystkim tokenom poza dozwolonymi, czyli to samo, co softmax po samych kodach opcji. Interpretacja: unpolar osiąga to kilkoma odczytami z wiersza logitów, a maska po 40 000 tokenach słownika `pico-t` byłaby dodatkową pracą bez zmiany odczytów.

### T25. Mniejszy narzut CPU w pętli silnika: zapamiętane uchwyty funkcji i odroczone obliczenia

![T25: Mniejszy narzut CPU w pętli silnika: zapamiętane uchwyty funkcji i odroczone obliczenia](mlc-ai--mlc-llm/t25.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`a4ffb1adacc5`](https://github.com/mlc-ai/mlc-llm/commit/a4ffb1adacc58ea9b47e3658592d9809cb0e091b) wprowadzenie: uchwyty `PackedFunc` zapamiętane przy ładowaniu, [`c6122d73e85a`](https://github.com/mlc-ai/mlc-llm/commit/c6122d73e85a15556691d4379c1c897d0cc84f49) jedno wywołanie embeddingu na krok prefill, [`23459002cc66`](https://github.com/mlc-ai/mlc-llm/commit/23459002cc6649aa77b0f5bd1e10ad787dbb9ae1) mniej alokacji w post-processingu i zakresy NVTX, [`17ad72c6a82b`](https://github.com/mlc-ai/mlc-llm/commit/17ad72c6a82b4a112d614839ede3f50e634f7cb4) odroczone rozszerzanie prefix cache, [`baeb195b7922`](https://github.com/mlc-ai/mlc-llm/commit/baeb195b79229e5ff68f9518013acf4bcd365f51) leniwa lista działających wpisów, [`4c4f060f87e4`](https://github.com/mlc-ai/mlc-llm/commit/4c4f060f87e4bdb3a6af61d93d1548cc1d42576b) odroczone zbieranie wejść decode, [`3efd4de41fd5`](https://github.com/mlc-ai/mlc-llm/commit/3efd4de41fd5f26e4fa86b04752257fb1210a3dd) refaktor struktur danych |
| PR | [#1192](https://github.com/mlc-ai/mlc-llm/pull/1192), [#2629](https://github.com/mlc-ai/mlc-llm/pull/2629), [#2653](https://github.com/mlc-ai/mlc-llm/pull/2653), [#2654](https://github.com/mlc-ai/mlc-llm/pull/2654), [#2655](https://github.com/mlc-ai/mlc-llm/pull/2655), [#2668](https://github.com/mlc-ai/mlc-llm/pull/2668), [#2756](https://github.com/mlc-ai/mlc-llm/pull/2756) |
| unpolar | **brak**: usunięte koszty należą do serwera wielu żądań (wyszukiwanie funkcji po nazwie, listy żądań, prefix cache, strumień wyjść do Pythona), a unpolar woła `llama_decode` kilka razy na element |

**Problem.** Krok decode dużego batcha na GPU trwa krótko, a host między kernelami szuka funkcji po nazwach, alokuje wektory, przelicza listy żądań i aktualizuje prefix cache. Gdy ta praca trwa dłużej niż kolejka kerneli, GPU czeka. W lipcu 2024 autorzy dodali szczegółowsze zakresy NVTX (znaczniki profilera NVIDIA) i usunęli kolejne źródła tego narzutu.

**Mechanizm.**

1. [#1192](https://github.com/mlc-ai/mlc-llm/pull/1192) (2024-01-12): uchwyty funkcji modelu, samplera i tokenizera są rozwiązywane raz, przy ładowaniu, zamiast `GetFunction("decode")` przy każdym wywołaniu: „This reduces the overhead of getting packed function using strings every time.” W HEAD robi to `FunctionTable::_InitFunctions` (`function_table.cc`).
2. [#2629](https://github.com/mlc-ai/mlc-llm/pull/2629): tokeny wszystkich wpisów prefill są sklejane w `cached_token_data` i idą przez jedno `GetEmbedding` (jedna kopia, jedno wywołanie `embed`), bo „multiple lookup will introduces extra overhead”.
3. [#2653](https://github.com/mlc-ai/mlc-llm/pull/2653): wyjścia delta są przenoszone zamiast kopiowane, `StopStrHandler::Put` i `Finish` dopisują do wektora wywołującego ([T65](#t65-wyszukiwanie-stop-stringów-algorytmem-kmp)), identyfikatory int64 budują `IntTuple` bez konwersji.
4. [#2654](https://github.com/mlc-ai/mlc-llm/pull/2654): `ExtendSequence` tylko dopisuje tokeny do listy, a `CommitSequenceExtention` wpisuje je do drzewa radix ([T12](#t12-prefix-cache-na-stronicowanym-radix-tree)) przy następnym użyciu cache albo w BatchDecode i BatchVerify tuż po zakolejkowaniu kerneli logity → prawdopodobieństwa, „to overlap this commit with the GPU execution”.
5. [#2655](https://github.com/mlc-ai/mlc-llm/pull/2655): `GetRunningRequestStateEntries` przelicza listę tylko po ustawieniu flagi `running_rsentries_changed`: „During consecutive rounds of batch decode, the running requests don't change”.
6. [#2668](https://github.com/mlc-ai/mlc-llm/pull/2668): wejścia decode dla [T13](#t13-hybrid-prefill-tokeny-decode-doklejane-do-batcha-prefill) są zbierane dopiero, gdy prefill na pewno się odbędzie.
7. [#2756](https://github.com/mlc-ai/mlc-llm/pull/2756): `RequestStreamOutput` trzyma `std::vector` zamiast tablic TVM, bufory wyjść są używane ponownie, a `Request` trzyma surowy wskaźnik `rstate`, więc `GetRequestState` nie szuka w mapie po stringu.

Wszystko jest w HEAD (`engine_state.h`, `request.h`, `prefix_cache.cc`).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Surowe wskaźniki i przechowywane referencje wymagają dyscypliny czasu życia: komentarz w `prefix_cache.cc` mówi, że zapamiętane tokeny to referencje, które trzeba zatwierdzić, zanim się zmienią. Każde miejsce, które zmienia listę działających wpisów, musi ustawić flagę. Interpretacja: zysk jest widoczny tylko wtedy, gdy krok GPU jest krótki, czyli przy decode; przy prefillu setek tokenów praca hosta to mały ułamek kroku.

**Jak przenieść do innych silników.** Najpierw oznaczyć fazy kroku zakresami profilera po stronie hosta. Potem: uchwyty funkcji rozwiązywać raz, małe wywołania łączyć w jedno, pochodne listy trzymać w cache z flagą zmiany, a księgowanie, którego wynik nie jest potrzebny od razu, wykonywać po zakolejkowaniu pracy GPU.

**Przydatność dla unpolar.** Brak. Usunięte koszty należą do serwera wielu żądań. unpolar woła `llama_decode` kilka razy na element (prefill stanu w ubatchach 64 albo 128 tokenów i prefill pytania), a llama.cpp nie szuka funkcji po nazwie przy wywołaniu. Interpretacja: przy 1 339 ms na element na iPhone Air księgowanie hosta w kilku wywołaniach nie jest dźwignią. Podobny koszt po stronie llama.cpp, budowę grafu przy każdym wywołaniu, ocenia [raport llama.cpp, T9](ggml-org--llama.cpp.md#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami), a tworzenie wątków przy każdym grafie [T27](#t27-wątki-hosta-pula-tvm-zamiast-openmp-limit-współbieżności-i-wątek-pętli-silnika).

### T26. Mniej synchronizacji urządzenia: bez zbędnych barier, osobny copy stream i pinned memory

![T26: Mniej synchronizacji urządzenia: bez zbędnych barier, osobny copy stream i pinned memory](mlc-ai--mlc-llm/t26.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`cf8d458225a9`](https://github.com/mlc-ai/mlc-llm/commit/cf8d458225a9fca53eaad5f722691b875b1e17d2) wprowadzenie: `TVMSynchronize` po forwardzie tylko przy tracingu, [`af7ef3e2aaed`](https://github.com/mlc-ai/mlc-llm/commit/af7ef3e2aaed09aa06654f67662b395869628431) wprowadzenie: copy stream w `LogitProcessor` i `GPUSampler`, [`9941b4fff01d`](https://github.com/mlc-ai/mlc-llm/commit/9941b4fff01d533809cb0924baf551b4dee577a3) rozszerzenie: weryfikator speculative decoding bez synchronizacji hosta, [`e0e779a0a021`](https://github.com/mlc-ai/mlc-llm/commit/e0e779a0a021a00cac7fa44344fc46d5a169d37a) wprowadzenie: pinned memory dla tablic hosta |
| PR | [#2041](https://github.com/mlc-ai/mlc-llm/pull/2041), [#2058](https://github.com/mlc-ai/mlc-llm/pull/2058), [#2260](https://github.com/mlc-ai/mlc-llm/pull/2260), [#2468](https://github.com/mlc-ai/mlc-llm/pull/2468) |
| unpolar | **brak**: na iOS llama.cpp liczy na CPU, więc nie ma urządzenia, streamów ani kopii host–urządzenie; copy stream i pinned memory działają w MLC tylko na CUDA i ROCm |

**Problem.** Po każdym forwardzie silnik czekał na koniec pracy GPU (`TVMSynchronize`), choć host mógł już kolejkować następne kernele (przetwarzanie logitów, sampling). Małe tablice na krok (temperatury, kary, maska gramatyki, losowe liczby) szły na tym samym streamie co obliczenia, a tablice hosta leżały w zwykłej, stronicowanej pamięci.

**Mechanizm.**

1. [#2041](https://github.com/mlc-ai/mlc-llm/pull/2041) (2024-03-28): synchronizacja po forwardzie (prefill, decode, verify) w `model.cc` zostaje tylko przy włączonym tracingu (`if (trace_enabled_)`), bo bez niej znaczniki czasu byłyby błędne. PR: „It can help some logit process kernels launching earlier.” Host czeka nadal raz na krok, przy odczycie wylosowanych tokenów (`CopyArraysToCPU` → `StreamSync(compute_stream_)`).
2. [#2058](https://github.com/mlc-ai/mlc-llm/pull/2058) (2024-03-30): `LogitProcessor` i `GPUSampler` tworzą drugi stream, gdy urządzenie to CUDA albo ROCm, i kopiują na nim małe tablice na krok. Przed kernelem, który je czyta, stoi `DeviceAPI::SyncStreamFromTo(copy_stream, compute_stream)`, czyli zależność stream–stream, a nie czekanie hosta. Tablice top-p są wysyłane zaraz po uruchomieniu argsort, więc kopia nakłada się na sortowanie. PR: „so that auxiliary data can be copied on a separate stream and overlap with the computation time”.
3. [#2260](https://github.com/mlc-ai/mlc-llm/pull/2260) (2024-05-01): weryfikator speculative decoding na GPU trzyma indeksy zaakceptowanej ścieżki na urządzeniu (`token_tree_parent_ptr_device` służy wprost jako indeksy próbek), kopia na host idzie copy streamem, a host synchronizuje się tylko, gdy żądanie chce logprobs (`need_prob_values`).
4. [#2468](https://github.com/mlc-ai/mlc-llm/pull/2468) (2024-05-29): `GetPreferredHostDevice(device)` (`cpp/support/device.h`) zwraca `kDLCUDAHost` dla CUDA, `kDLROCMHost` dla ROCm, a w pozostałych przypadkach zwykłe CPU. Z tej pamięci korzystają tablice hosta `LogitProcessor`, `GPUSampler` i `token_ids_storage_` modelu. PR: pinned memory „may be faster than the default CPU memory during copying”.

Wszystkie cztery mechanizmy są w HEAD. Copy stream działa po stronie samplera tylko na CUDA, bo ROCm używa dziś samplera CPU ([T61](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję)); Metal, Vulkan, OpenCL i CPU używają domyślnego streamu.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Tracing zachowuje synchronizację. Drugi stream na komponent i zależności między streamami komplikują kod; zysk ogranicza się do nakładania małych kopii na obliczenia. Pinned memory to pamięć hosta zablokowana w RAM, więc jej ilość jest ograniczona; na urządzeniach z pamięcią zunifikowaną nic nie daje. Interpretacja: na targecie CPU synchronizacja po forwardzie nie ma na co czekać, bo kernele liczą się synchronicznie.

**Jak przenieść do innych silników.** Barierę hosta stawiać tylko tam, gdzie host czyta wynik. Małe kopie na krok wysyłać osobnym streamem i łączyć je z obliczeniami zdarzeniem, a bufory przejściowe hosta trzymać w pinned memory. Dotyczy GPU z osobną pamięcią.

**Przydatność dla unpolar.** Brak. Na iOS llama.cpp liczy tylko na CPU, więc nie ma streamów ani kopii na urządzenie. Na Macu GPU Apple ma pamięć zunifikowaną, a llama.cpp już wysyła pracę w asynchronicznych command bufferach ([raport llama.cpp, T52](ggml-org--llama.cpp.md#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)). Interpretacja: unpolar czyta jeden wiersz logitów na pytanie i nie uruchamia po forwardzie kerneli samplingu, które bariera mogłaby opóźnić. Copy stream i pinned memory działają w MLC wyłącznie na CUDA i ROCm, a weryfikator z #2260 dotyczy speculative decoding, którego unpolar nie używa.

### T27. Wątki hosta: pula TVM zamiast OpenMP, limit współbieżności i wątek pętli silnika

![T27: Wątki hosta: pula TVM zamiast OpenMP, limit współbieżności i wątek pętli silnika](mlc-ai--mlc-llm/t27.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`153d97b2c240`](https://github.com/mlc-ai/mlc-llm/commit/153d97b2c240e394139830906e3a888211125ef0) wprowadzenie: sampler CPU na puli TVM zamiast OpenMP, [`9a279bbdd0d5`](https://github.com/mlc-ai/mlc-llm/commit/9a279bbdd0d552ea283e6be781b5ec624d4347a3) wprowadzenie: pętla `Step` na osobnym wątku, [`d840de5a5ff6`](https://github.com/mlc-ai/mlc-llm/commit/d840de5a5ff6ea7d0edbee0e5db731c93ca4a73f) strojenie: limit puli zależny od TP i `max_num_sequence`, [`522db058853a`](https://github.com/mlc-ai/mlc-llm/commit/522db058853aa2b83d44b2214707a6f41d873f60) rozszerzenie: callbacki w osobnym wątku stream-back, [`1d345273f086`](https://github.com/mlc-ai/mlc-llm/commit/1d345273f086abf5ef1c9dcc592148841bd5a6a9) rozszerzenie: przypinanie workerów Disco do rdzeni, [`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273) poprawka: limit puli tylko przy tensor parallelism |
| PR | [#1270](https://github.com/mlc-ai/mlc-llm/pull/1270), [#1343](https://github.com/mlc-ai/mlc-llm/pull/1343), [#1714](https://github.com/mlc-ai/mlc-llm/pull/1714), [#2046](https://github.com/mlc-ai/mlc-llm/pull/2046), [#2042](https://github.com/mlc-ai/mlc-llm/pull/2042), [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606) |
| unpolar | **częściowa**: trwała pula wątków to karta O05 i llama.cpp ma ją już jako `ggml_threadpool`; MLC dokłada dwie rzeczy do sprawdzenia: limit liczony z liczby sekwencji dawał 1 wątek przy batchu 1, a pętla silnika na iOS biegnie z QoS `.userInteractive` |

**Problem.** Po stronie hosta silnik ma trzy rodzaje pracy: równoległy sampling na CPU, pętlę kroków i oddawanie wyników do aplikacji. Sampler liczył równolegle przez OpenMP, przy tensor parallelism (TP) jego wątki blokowały procesy workerów Disco (wieloprocesowego runtime TVM), a callbacki Pythona wywoływane w pętli kroków zabierały jej czas CPU.

**Mechanizm.**

1. [#1270](https://github.com/mlc-ai/mlc-llm/pull/1270) (2024-01-12): `parallel_for_with_threading_backend`, czyli `TVMBackendParallelLaunch` na puli TVM, zastępuje w samplerze `#pragma omp parallel for` z `omp_get_max_threads() / 2` wątkami; `-fopenmp` znika z flag. PR nie podaje powodu. W HEAD to `cpp/support/threading_backend.h` (zakres długości 1 liczy się bez puli), używany w `cpu_sampler.cc` ([T61](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję)), który w HEAD działa na ROCm, OpenCL i CPU; Metal, CUDA i Vulkan losują na GPU.
2. [#1714](https://github.com/mlc-ai/mlc-llm/pull/1714) (2024-02-06): `SetThreadMaxConcurrency` ustawia limit puli TVM na min(max(`MaxConcurrency()` − `host_cpu_usage`, 1), `max_num_sequence`), gdzie `host_cpu_usage` to 1 plus liczba shardów TP, jeśli jest ich więcej niż jeden. PR: „so that the disco processes will not be stuck by the CPU sampler due to the overuse of threads”. Bez TP wzór dawał min(max(rdzenie − 1, 1), `max_num_sequence`), czyli 1 wątek przy `max_num_sequence = 1`.
3. [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606) (2024-07-01, PR o rozmiarze binarki Androida): wywołanie trafia pod `if (host_cpu_usage > 1)`, więc limit działa tylko z TP. PR nie podaje powodu tej części; HEAD (`engine.cc`) jest taki sam.
4. [#2042](https://github.com/mlc-ai/mlc-llm/pull/2042): opcjonalne `MLC_DISCO_WORKER_CPU_BINDING` przypina workery Disco do rdzeni, „to try reduce the CPU core switch overhead”.
5. [#1343](https://github.com/mlc-ai/mlc-llm/pull/1343) (2024-01-12): `AsyncThreadedEngine`. Pętla `Step` biegnie na własnym wątku; nowe i anulowane żądania trafiają do wektorów pod mutexem, a bezczynna pętla śpi na zmiennej warunkowej.
6. [#2046](https://github.com/mlc-ai/mlc-llm/pull/2046) (2024-03-29): callbacki przechodzą na drugi wątek (`RunBackgroundStreamBackLoop`), który skleja wszystkie czekające wyniki w jedno wywołanie Pythona, „to reduce the CPU time overhead of invoking Python callback”.

HEAD: `cpp/serve/threaded_engine.cc`. Na iOS `ios/MLCSwift/Sources/Swift/LLMEngine.swift` startuje dwa `Thread`: pętlę silnika z `Thread.setThreadPriority(1)` i `qualityOfService = QualityOfService.userInteractive` (komentarz: „set background worker to be high QoS so it gets higher p for gpu”) oraz wątek stream-back bez ustawionego QoS. Interpretacja (z notatek o backendzie CPU, [T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)): na targecie `llvm`, dostępnym od 2025-02, skompilowane kernele też korzystają z puli TVM, więc dzielą ją z samplerem; limit 1 wątku zniknął wcześniej, więc target CPU nigdy z nim nie działał.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Jedna pula obsługuje całą równoległą pracę hosta, a bez TP HEAD nie ustawia żadnego limitu. Pętla silnika i wątek stream-back to dwa dodatkowe wątki i przekazanie przez kolejkę w każdym kroku; sklejanie callbacków zgrubia strumieniowanie.

**Jak przenieść do innych silników.** Jedna trwała pula na proces dla całej pracy równoległej hosta. Limit wątków liczyć z tego, co jeszcze potrzebuje rdzeni (procesy TP, wątek pętli), nigdy z liczby sekwencji. Pętlę obliczeń trzymać na osobnym wątku o wysokim priorytecie, a oddawanie wyników do aplikacji na innym.

**Przydatność dla unpolar.** Częściowa. Trwała pula to karta O05, a llama.cpp ma ją już jako `ggml_threadpool` z `llama_attach_threadpool`; jeśli `BasalRuntime` jej nie podpina, build iOS bez OpenMP tworzy wątki przy każdym splicie grafu ([raport llama.cpp, T17](ggml-org--llama.cpp.md#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)). MLC nie ma kerneli CPU do przeniesienia, ale daje dwie lekcje. Limit z #1714 pokazuje, jak reguła wyprowadzona z liczby sekwencji po cichu daje 1 wątek przy batchu 1, a unpolar zawsze ma batch 1. Aplikacja iOS MLC ustawia pętli silnika QoS `.userInteractive`. Interpretacja: QoS wątku, który woła `llama_decode`, i wątków roboczych ggml wpływa na to, czy iOS da im rdzenie wydajnościowe, a QoS szeregowego executora unpolar nie jest w znanych faktach. Kroki karty O05:

1. W `BasalRuntime` zalogować `n_threads` i `n_threads_batch` z `llama_context_params` oraz `qos_class_self()` wątku executora, a w Instruments sprawdzić, na ilu wątkach i z jakim QoS naprawdę liczy prefill.
2. Porównać QoS executora `.userInitiated` i `.userInteractive`, potem trwałą `ggml_threadpool` z 4 wątkami podpiętą przez `llama_attach_threadpool` (jak w raporcie llama.cpp, T17).
3. Na iPhone Air zmierzyć trzy świeże procesy: ms na element (osobno prefill stanu i pytanie), pik `phys_footprint` i odczyty w granicy 0,01 od buildu b12110.

### T28. Pass ScatterTupleGetItem skracający ścieżkę CPU w maszynie wirtualnej

![T28: Pass ScatterTupleGetItem skracający ścieżkę CPU w maszynie wirtualnej](mlc-ai--mlc-llm/t28.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`6cf63bbf22a8`](https://github.com/mlc-ai/mlc-llm/commit/6cf63bbf22a8568f3936a9edb1c2ffe33787e523) wprowadzenie passu `ScatterTupleGetItem` |
| PR | [#1775](https://github.com/mlc-ai/mlc-llm/pull/1775) |
| unpolar | **brak**: pass ukrywa pracę interpretera Relax VM za asynchronicznymi kernelami GPU; llama.cpp nie ma takiej maszyny wirtualnej ani krotki wag, a na CPU iPhone'a nie ma kolejki kerneli, za którą można coś schować |

**Problem.** Skompilowany model MLC to funkcje Relax wykonywane przez maszynę wirtualną TVM (Relax VM, interpreter bytecode'u na CPU). Wagi przychodzą jako jedna spakowana krotka, a każda funkcja zaczyna się od setek wiązań `TupleGetItem` (wyjęcie jednej wagi z krotki), które VM wykonuje przed pierwszym kernelem. Commit: „currently doing TupleGetItems in runtime for hundreds of times will cause significant CPU delay, which can be hidden when these operations are scattered, so that they can run in parallel with GPU kernels.”

**Mechanizm.** `python/mlc_llm/compiler_pass/scatter_tuple_get_item.py` (`_Scatter`, `PyExprMutator`):

1. `visit_var_binding_` zapamiętuje w `var_map` każde wiązanie, którego wartością jest `relax.TupleGetItem`.
2. `visit_dataflow_var_` przy pierwszym użyciu takiej zmiennej emituje `TupleGetItem` tuż przed nim, przepina zmienną na nowe wiązanie i usuwa ją z mapy.
3. `remove_all_unused` kasuje oryginalne wiązania z początku funkcji.

Praca zostaje ta sama, zmienia się tylko kolejność: wyjęcie wagi stoi przy kernelu, który jej używa. W HEAD pass działa w fazie „Lowering to VM bytecode” w `pipeline.py`, po `LiftTIRGlobalBufferAlloc`, bez warunku na target, czyli także dla WebGPU i CPU (`llvm`).

**Efekt.** Commity i PR nie podają pomiarów. Opis mówi tylko o „significant CPU delay”.

**Koszty i ograniczenia.** W czasie działania pass nic nie kosztuje. Zysk wymaga kolejki asynchronicznej: CPU uruchamia kernel GPU i od razu wraca do interpretowania kolejnych instrukcji. Interpretacja (notatki): na targecie CPU kernele wykonują się w VM synchronicznie, więc nie ma z czym nakładać pracy interpretera i pass niczego tam nie ukrywa.

**Jak przenieść do innych silników.** Silnik, który przed pierwszym kernelem wykonuje dużo taniej pracy hosta (rozpakowanie parametrów, ustawienie widoków, wiązanie buforów), może przenieść każdą z tych operacji tuż przed jej pierwszym konsumentem, żeby GPU ruszył wcześniej. llama.cpp ogranicza narzut hosta inaczej: nie przebudowuje grafu przy tej samej topologii ([raport llama.cpp, T9](ggml-org--llama.cpp.md#t9-ponowne-użycie-grafu-obliczeń-między-ubatchami)), a na Metalu wysyła pierwsze węzły, zanim zakoduje resztę ([raport llama.cpp, T52](ggml-org--llama.cpp.md#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)).

**Przydatność dla unpolar.** Brak. W llama.cpp wagi to tensory ggml ze stałymi wskaźnikami do zmapowanego pliku, więc nie ma krotki do rozpakowania ani interpretera bytecode'u. Na iOS backend CPU ggml liczy węzły synchronicznie w swoich wątkach, czyli tak jak target CPU w MLC, gdzie pass nic nie daje. Na Macu nakładanie pracy hosta z GPU llama.cpp ma już w backendzie Metal.

### T29. Pojemność KV cache liczona z pamięci urządzenia i limit 32768 tokenów na Metal

![T29: Pojemność KV cache liczona z pamięci urządzenia i limit 32768 tokenów na Metal](mlc-ai--mlc-llm/t29.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`9ee570562dca`](https://github.com/mlc-ai/mlc-llm/commit/9ee570562dca1ef3b777e979f3df25135c7a719d) wprowadzenie: `memory_usage` w metadanych biblioteki, [`fa924b0feac6`](https://github.com/mlc-ai/mlc-llm/commit/fa924b0feac620ccf0601f4889f667aa5fd237a9) rozszerzenie: raport parametrów, bufora i KV, [`8085059964ab`](https://github.com/mlc-ai/mlc-llm/commit/8085059964ab8c199a381584d4770270908ab8a1) wprowadzenie: automatyczna pojemność KV, [`2d4221aa3451`](https://github.com/mlc-ai/mlc-llm/commit/2d4221aa3451f668c6e08d2df2f281f39330c702) raport przy kompilacji, [`25877f9ff909`](https://github.com/mlc-ai/mlc-llm/commit/25877f9ff909bbe8c6af7301b5334e832e3af373) poprawka: wymiary KV z metadanych, [`73b99655d4de`](https://github.com/mlc-ai/mlc-llm/commit/73b99655d4dec2f66c16b907e8bacc35414e7e6a) limit 32768 na Metal, [`2146f1524d2e`](https://github.com/mlc-ai/mlc-llm/commit/2146f1524d2ea38e1120794e011dc597bec67889) poprawka: limit sliding window w trybie interactive, [`5de1873688bb`](https://github.com/mlc-ai/mlc-llm/commit/5de1873688bbac7c3220bd17d5f9c3326b18f686) usunięcie tego limitu, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) hybrydy: pojemność tylko z PagedKVCache |
| PR | [#1224](https://github.com/mlc-ai/mlc-llm/pull/1224), [#1525](https://github.com/mlc-ai/mlc-llm/pull/1525), [#1603](https://github.com/mlc-ai/mlc-llm/pull/1603), [#1655](https://github.com/mlc-ai/mlc-llm/pull/1655), [#1888](https://github.com/mlc-ai/mlc-llm/pull/1888), [#1943](https://github.com/mlc-ai/mlc-llm/pull/1943), [#2364](https://github.com/mlc-ai/mlc-llm/pull/2364), [#3248](https://github.com/mlc-ai/mlc-llm/pull/3248), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449) |
| unpolar | **brak**: unpolar ma stałe `n_ctx` i mierzy pik `phys_footprint`, więc nie wylicza KV z wolnej pamięci; limit Metal 32768 leży daleko nad `n_ctx` 2 048 na Macu |

**Problem.** Serwer chce dać KV cache tyle pamięci GPU, ile zostaje po wagach i buforach, ale bez ręcznego strojenia `max_total_sequence_length` na każdym sprzęcie. Zbyt duża pula kończy się błędem braku pamięci, a zbyt mała ogranicza liczbę sekwencji.

**Mechanizm.**

1. [#1224](https://github.com/mlc-ai/mlc-llm/pull/1224): pass zapisuje w `_metadata` bajty planu pamięci każdej funkcji (`memory_usage`); w HEAD `AttachMetadataWithMemoryUsage` biegnie zaraz po `StaticPlanBlockMemory` ([T8](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych)). [#1525](https://github.com/mlc-ai/mlc-llm/pull/1525) i [#1655](https://github.com/mlc-ai/mlc-llm/pull/1655) wypisują z tego raport, także przy kompilacji.
2. [#1603](https://github.com/mlc-ai/mlc-llm/pull/1603): przy `max_total_sequence_length=None` pojemność = (pamięć GPU × 0,98 − parametry × 1,04 − bufor tymczasowy) / bajty KV na token. [#1888](https://github.com/mlc-ai/mlc-llm/pull/1888) bierze wymiary KV z metadanych `kv_cache`, które dopina pass tworzący cache.
3. W HEAD (`cpp/serve/config.cc::EstimateMemoryUsageOnMode`): `kv_bytes_per_token = head_dim * kv_heads * (layers / pipeline_stages) * 4 + 1.25`. Od `gpu_size * gpu_memory_utilization` (domyślnie 0,85) odejmowane są parametry, maksimum `memory_usage` razy 2 („for safety”), workspace KV (z 48 MiB stałej części), workspace modelu i logit processora. Na OpenCL rozmiar pamięci jest podnoszony do co najmniej 5 GB. Tryb local ucina wynik dodatkowo do 8192.
4. [#1943](https://github.com/mlc-ai/mlc-llm/pull/1943): na Metal pojemność jest ucinana do 32768, bo „Metal runtime has performance issue when running a kernel where when some input buffer is very large, even if little of the large buffer is accesed in the kernel.” Modele z samym RNNState mają domyślnie 32768 na każdym urządzeniu.
5. [#2364](https://github.com/mlc-ai/mlc-llm/pull/2364) ograniczył pojemność oknem sliding window w trybie interactive, a [#3248](https://github.com/mlc-ai/mlc-llm/pull/3248) ten limit usunął.
6. [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449): dla hybryd pojemność liczy tylko PagedKVCache. Interpretacja (za notatkami): bajty na token obejmują tylko warstwy attention, a pamięci RNNState estymator nie odejmuje ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

**Efekt.** Commity i PR nie podają pomiarów. PR #1603 pokazuje tylko wyjście estymatora (GPU i model niepodane): „Estimated KVCacheConfig "max_total_sequence_length": 18267.” oraz „Estimated total single GPU memory usage: 23374.68 MB (Parameters: 12852.51 MB. KVCache: 9590.18 MB. Temporary buffer: 932.00 MB)”.

**Koszty i ograniczenia.** Estymacja jest analityczna, bez próbnej alokacji. Mnożnik 2 dla bufora tymczasowego rezerwuje pamięć, która może nigdy nie być użyta. Na Metal łączny kontekst wszystkich sekwencji nie przekroczy 32768 tokenów mimo wolnej pamięci.

**Jak przenieść do innych silników.** Budżet liczyć z planu pamięci, wag i workspace'ów, resztę dać na KV, a przy backendzie wolnym dla dużych buforów ograniczyć pulę do potrzeby.

**Przydatność dla unpolar.** Brak. unpolar nie wylicza pojemności z wolnej pamięci: `n_ctx` jest stałe (1 024 na iOS, 2 048 na Macu), a pik mierzy się jako `phys_footprint` w trzech świeżych procesach wobec limitów 130 MB i 730 MB. Rolę analitycznego budżetu pełni już ledger iOS (D29 §29.4). Limit 32768 na Metal leży daleko nad `n_ctx` 2 048 Maca. Z MLC zostaje jedna przestroga dla ledgera: estymator MLC dla Qwen3.5 liczy tylko warstwy attention, a w ledgerze iOS stan rekurencyjny (40,4 MB) jest ponad trzy razy większy od KV cache (12,6 MB).

### T30. Fork sekwencji: wspólne strony prefiksu, kopia jednej strony i generacja wielu odpowiedzi

![T30: Fork sekwencji: wspólne strony prefiksu, kopia jednej strony i generacja wielu odpowiedzi](mlc-ai--mlc-llm/t30.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`7806dee5c455`](https://github.com/mlc-ai/mlc-llm/commit/7806dee5c4554f02876ec03bf4e61ff0aaa49be3) wprowadzenie: `n` z OpenAI API, jeden prefill i fork dzieci, [`9ecc00edd3cf`](https://github.com/mlc-ai/mlc-llm/commit/9ecc00edd3cff739cfbd4ae781409d98060a8ac2) rozszerzenie: kernel TIR kopiujący jedną stronę, [`ed62796189ac`](https://github.com/mlc-ai/mlc-llm/commit/ed62796189ac99046ee94abc18e7c0d7fdf4a765) rozszerzenie: `ForkSequence` z pozycją forka, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) rozszerzenie na RNNState hybryd, [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) ograniczenie: hybrydy forkują tylko dzieci n > 1 |
| PR | [#1868](https://github.com/mlc-ai/mlc-llm/pull/1868), [#2060](https://github.com/mlc-ai/mlc-llm/pull/2060), [#2067](https://github.com/mlc-ai/mlc-llm/pull/2067), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449), [#3579](https://github.com/mlc-ai/mlc-llm/pull/3579) |
| unpolar | **częściowa**: unpolar już robi ten fork (`llama_memory_seq_cp` stanu elementu przed pytaniem, czyli jedyny fork hybrydy, jaki zostawia HEAD MLC); nowa jest tylko wskazówka, że przy jednym pytaniu na iOS kopia i druga sekwencja mogą być zbędne, co trzeba zmierzyć |

**Problem.** Generacja n > 1 (pole `n` w OpenAI API) i reużycie wspólnego prefiksu potrzebują kilku sekwencji o tym samym początku. Prefill tego samego promptu n razy mnoży pracę i KV cache.

**Mechanizm.**

1. [#1868](https://github.com/mlc-ai/mlc-llm/pull/1868): żądanie z n > 1 to rodzic (`RequestStateEntry`) i dzieci. Rodzic dostaje jeden prefill, dzieci powstają przez `vm.builtin.kv_state_fork_sequence`, a każde losuje swój pierwszy token z logitów rodzica. Opis: „This parallel generation effectively leverages the "fork" functionality of paged KV cache.” Przy n = 1 forka nie ma.
2. [#2060](https://github.com/mlc-ai/mlc-llm/pull/2060): kernel TIR `copy_single_page(pages, src_page_id, tgt_page_id, copy_length)` kopiuje K i V pierwszych `copy_length` pozycji jednej strony (siatka 1-D po `copy_length × heads × head_dim`). Strony mają układ `(num_pages, 2, kv_heads, page_size, head_dim)`, domyślnie `page_size` 16 ([T3](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)). PR to „breaking change” (wymaga apache/tvm#16813).
3. [#2067](https://github.com/mlc-ai/mlc-llm/pull/2067): `Model::ForkSequence(parent, child, fork_pos = -1)`; „The fork position defaults to -1, which means the last position.” Dowolnej pozycji używa prefix cache ([T12](#t12-prefix-cache-na-stronicowanym-radix-tree)).
4. Interpretacja (za notatkami): kopiowana jest tylko niepełna strona w punkcie forka, a pełne strony rodzic i dziecko współdzielą w runtime TVM, którego kod nie należy do tego repozytorium.
5. Hybrydy: 05f79e11 powtarza `ForkSequence` na RNNState (`fork_sequence` w TVM kopiuje slot stanu). Od 87a90ce0 prefix cache jest dla nich wyłączony, więc fork zachodzi tylko dla dzieci n > 1 na końcu prefillu rodzica ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

W HEAD: `ModelImpl::ForkSequence` w `cpp/serve/model.cc`, dzieci n > 1 w `engine_actions/new_request_prefill.cc`. Kernel kopii jest w TVM od #2857.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Sekwencję ze sliding window można forkować tylko w obrębie prefiksu attention sinks, a sliding window włącza się tylko dla sekwencji, które nie są rodzicami ([T31](#t31-sliding-window-bufor-kołowy-z-attention-sinks-okno-stronicowane-i-okno-per-warstwa)). Stanu rekurencyjnego nie da się forkować w dowolnej pozycji (brak historii), a jego fork kopiuje cały slot. Interpretacja: w wymiarach MLC dla 0.8B to 18 × (1 048 576 + 3 × 6 144 × 4) B = 20,20 MB na dziecko. Kernel kopii jest planowany pod GPU; ścieżka CPU jest po stronie TVM i nie została sprawdzona.

**Jak przenieść do innych silników.** Pełne bloki KV współdzielić, kopiować tylko niepełny blok w punkcie forka. Stan rekurencyjny kopiować raz, w miejscu, gdzie ścieżki się rozchodzą. Gdy kontynuacja jest jedna, nie forkować wcale.

**Przydatność dla unpolar.** Częściowa. Od 87a90ce0 MLC pozwala hybrydzie tylko na fork na końcu prefillu rodzica. Dokładnie to robi unpolar: `llama_memory_seq_cp` stanu elementu, potem prefill pytania. Mechanizm już więc jest. MLC forkuje jednak tylko wtedy, gdy kontynuacji jest więcej niż jedna. Na iPhonie i iPadzie unpolar zadaje 0 albo 1 pytanie na element (A45), a prawdopodobieństwa są w cache, więc stan elementu po pytaniu nie jest potrzebny. Interpretacja: jeśli 40,4 MB stanu rekurencyjnego to 2 sloty po 20,20 MB ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)), prefill pytania wprost w sekwencji elementu przy `n_seq_max` 1 usunąłby drugi slot. Ile to da, zależy od tego, jak b12110 przydziela stan i KV dla `n_seq_max`, a tego ten raport nie ustala. Mac (do 3 pytań) nadal potrzebuje kopii. Kroki:

1. Na Macu w buildzie CPU b12110 wypisać rozmiary stanu rekurencyjnego i KV cache przy `n_seq_max` 1 i 2. Zmierzyć też czas samego `llama_memory_seq_cp` po prefillu 957 tokenów.
2. W `BasalRuntime` na iOS, przy jednym pytaniu, robić prefill pytania w tej samej sekwencji co element, bez kopii, z `n_seq_max` 1. Mac zostaje bez zmian.
3. Na iPhone Air zmierzyć trzy świeże procesy: pik `phys_footprint`, ms na element, odczyty w granicy 0,01 od stock b12110 (pytanie startuje z tego samego stanu, więc powinny wyjść identyczne). Odzyskany margines przeznaczyć na `n_ubatch` 128 (karta O10).

### T31. Sliding window: bufor kołowy z attention sinks, okno stronicowane i okno per warstwa

![T31: Sliding window: bufor kołowy z attention sinks, okno stronicowane i okno per warstwa](mlc-ai--mlc-llm/t31.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`6ae02dd0746e`](https://github.com/mlc-ai/mlc-llm/commit/6ae02dd0746e51184a4c5041dcca91ea9183c6aa) wprowadzenie: bufor kołowy i chunking promptu dla Mistrala, [`02f1fdf56aa8`](https://github.com/mlc-ai/mlc-llm/commit/02f1fdf56aa8f323956a3bfe370d9dbfd0960675) rozszerzenie: attention sinks, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starego flow z buforem kołowym, [`edffce44c555`](https://github.com/mlc-ai/mlc-llm/commit/edffce44c55539ca43c3eff4b4022dd628205cb7) zastąpienie: okno w PagedKVCache z kernelami TIR, [`2146f1524d2e`](https://github.com/mlc-ai/mlc-llm/commit/2146f1524d2ea38e1120794e011dc597bec67889) poprawka: pojemność KV w trybie interaktywnym ograniczona oknem, [`5de1873688bb`](https://github.com/mlc-ai/mlc-llm/commit/5de1873688bbac7c3220bd17d5f9c3326b18f686) rozszerzenie: okno per warstwa (Gemma 3), [`44fd06d04f22`](https://github.com/mlc-ai/mlc-llm/commit/44fd06d04f22c87820e205b0f2b2e5e6a1f6ca85) poprawka: okno 512 i RoPE per warstwa w Gemma 3 |
| PR | [#1087](https://github.com/mlc-ai/mlc-llm/pull/1087), [#1435](https://github.com/mlc-ai/mlc-llm/pull/1435), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#1967](https://github.com/mlc-ai/mlc-llm/pull/1967), [#2364](https://github.com/mlc-ai/mlc-llm/pull/2364), [#3248](https://github.com/mlc-ai/mlc-llm/pull/3248), [#3588](https://github.com/mlc-ai/mlc-llm/pull/3588) |
| unpolar | **brak**: `qwen35` nie ma sliding window: 6 warstw pełnej attention i 18 warstw Gated DeltaNet ze stałym stanem, a okno zmieniłoby wynik modelu |

**Problem.** Przy pełnej attention KV cache rośnie z długością kontekstu. Modele trenowane z oknem (Mistral, warstwy lokalne Gemmy 3) patrzą tylko na ostatnie W tokenów, więc starsze K/V można nadpisywać.

**Mechanizm.**

1. [#1087](https://github.com/mlc-ai/mlc-llm/pull/1087) (stary flow, `mlc_llm/relax_model/mistral.py`, `cpp/llm_chat.cc`): cache każdej warstwy to pierścień `sliding_window` slotów nadpisywanych przez `vm.builtin.attention_kv_cache_window_override` (nadpisywanie dodał TVM PR 15963). Przed attention `te_unrotate_concat` odtwarza kolejność logiczną od `cache_offset = (all_seq_len - q_len) % sliding_window` i dokleja bieżące K/V; maska dopuszcza (i, j), gdy i + cache_len ≥ j oraz i + cache_len − j < sliding_window. `cache_len` i `kv_seq_len` liczy C++, bo TVM odrzucał kształt z minimum dwóch zmiennych. Prompt jest dzielony na chunki `sliding_window_chunk_size` (domyślnie równe oknu), co ogranicza pik pamięci ([T7](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)).
2. [#1435](https://github.com/mlc-ai/mlc-llm/pull/1435): `RollingKVCacheWithSinks` trzyma pierwsze `attention_sink_size` slotów na stałe, a resztę nadpisuje w kółko; klucze są zapisywane przed RoPE, a RoPE liczy się na pozycjach względem cache.
3. [#1967](https://github.com/mlc-ai/mlc-llm/pull/1967): Mistral na PagedKVCache z trybem `support_sliding_window` i osobnymi kernelami `tir_attention_{prefill,decode}_sliding_window` ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)); `_get_seq_offset` mapuje pozycję na pos, gdy pos < sink_size, inaczej na pos − sink_size + sliding_window_offset. Silnik woła `EnableSlidingWindowForSeq(seq, window, sink)` tylko dla sekwencji bez dzieci; z oknem nie działa FlashInfer ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)), a `batch_prefill_base.cc` liczy najwyżej 1 + ceil(window / page_size) stron na sekwencję.
4. [#3248](https://github.com/mlc-ai/mlc-llm/pull/3248): lista `attn_kind` per warstwa (`mha` / `mha_sliding`); Gemma 3 oznacza jako przesuwne warstwy z (i+1) % 6 != 0, domyślne `layer_sliding_window_size` to 1024. [#3588](https://github.com/mlc-ai/mlc-llm/pull/3588): Gemma 3 potrzebuje 512, RoPE per warstwa (10 000 lokalnie, 1 000 000 globalnie, `RopeMode.NONE` w cache), model-level `sliding_window_size = -1` „so global layers retain the full context”, a chunk prefillu jest przycinany do okna: „Cap prefill chunks at the local window; the within-chunk prefill mask is causal”.

W HEAD działają punkty 3 i 4; bufor kołowy z punktów 1–2 zniknął ze starym flow i migracją na strony. #3248 usunął też limit pojemności w trybie interaktywnym z [#2364](https://github.com/mlc-ai/mlc-llm/pull/2364) ([T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal)).

**Efekt.**

- PR #1435 (jakość, nie szybkość): „Mistral with attention sinks can withstand long contexts with small sliding windows as low as 1024 (tested 768 and it can provide acceptable results too) and only 4 sinks.”
- PR #1967 (bez liczb): „The chat performance of Mistral 7B gets improvement than before, benefitted from the paged attention implementation.”
- PR #1087 (bez liczb): chunking pozwala „reduce the peak memory usage in runtime”.

**Koszty i ograniczenia.** Bufor kołowy kopiował całe okno przy każdym kroku i obsługiwał jedną sekwencję. #1435: z sinks „sometimes quantized models start repeating emojis and paragraphs”, co łagodził `repetition_penalty` około 1,2. #2364 naprawiał „memory usage higher than expected in the interactive mode for mistral model”. Interpretacja (notatki): przy oknie per warstwa wszystkie warstwy dzielą jedną tablicę stron, a okno na poziomie modelu jest wyłączone, więc okno oszczędza obliczenia attention, ale nie pamięć KV; chunk prefillu jest ograniczony do okna (512 w Gemmie 3).

**Jak przenieść do innych silników.** Dla modeli z oknem: K/V warstw lokalnych w buforze kołowym z kilkoma stałymi slotami sinks, okno per warstwa, a chunk prefillu nie dłuższy niż okno, jeśli kernel w obrębie chunka stosuje tylko maskę przyczynową.

**Przydatność dla unpolar.** Brak. Warstwy attention `qwen35` są pełne, bez okna, a 18 warstw Gated DeltaNet ma stały stan niezależny od długości. Narzucenie okna zmieniłoby wynik modelu, a odczyty muszą zostać w 0,01 od b12110. Prompty unpolar (do 957 tokenów) mieszczą się w `n_ctx` 1 024, a KV tych 6 warstw to 12,6 MB. Dla modeli, które okna potrzebują, llama.cpp ma własny cache SWA ([raport llama.cpp, T38](ggml-org--llama.cpp.md#t38-cache-okna-przesuwnego-swa-i-iswa)).

### T32. MLA w DeepSeek: absorpcja wag, skompresowany KV i osobne ścieżki prefill i decode

![T32: MLA w DeepSeek: absorpcja wag, skompresowany KV i osobne ścieżki prefill i decode](mlc-ai--mlc-llm/t32.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`cf7ae82ce0cf`](https://github.com/mlc-ai/mlc-llm/commit/cf7ae82ce0cfebf6c5805f641463bcc8d58e297f) pozycje RoPE zapytań raz na forward zamiast w każdej warstwie, [`f9da13f45e77`](https://github.com/mlc-ai/mlc-llm/commit/f9da13f45e7738eb62ebd62aa4fe7777d6e43b65) wprowadzenie: absorpcja wag (`forward_absorb`), [`ca927c77a51f`](https://github.com/mlc-ai/mlc-llm/commit/ca927c77a51fc664434d644bd2b249fe2bdee30d) osobny cache MLA i `mla_absorbed`, [`11672d40e0fa`](https://github.com/mlc-ai/mlc-llm/commit/11672d40e0fadd86b3334a8a87d94b8ea4cf5dfa) zastąpienie: osobne ścieżki prefill, decode i extend |
| PR | [#3084](https://github.com/mlc-ai/mlc-llm/pull/3084), [#3092](https://github.com/mlc-ai/mlc-llm/pull/3092), [#3115](https://github.com/mlc-ai/mlc-llm/pull/3115), [#3147](https://github.com/mlc-ai/mlc-llm/pull/3147) |
| unpolar | **brak**: warstwy attention `qwen35` to zwykłe GQA bez latentnego KV, a absorpcja wag pomaga głównie w decode, którego unpolar nie używa |

**Problem.** MLA (Multi-head Latent Attention z DeepSeek-V2 i V3) trzyma w cache zamiast K i V każdej głowy jeden skompresowany wektor latentny na token. Liczone wprost wymaga na każdym kroku dekompresji całej historii przez `kv_b_proj` do pełnych K i V wszystkich głów.

**Mechanizm.**

1. Cache: na token tylko latent `c_kv` (`kv_lora_rank`, po `kv_a_layernorm`) i wspólny klucz rotacyjny `k_pe` (`qk_rope_head_dim`). Interpretacja (notatki): bajty KV na token i warstwę spadają z h·(qk_nope + qk_rope + v_head_dim) do kv_lora_rank + qk_rope_head_dim.
2. [#3092](https://github.com/mlc-ai/mlc-llm/pull/3092), absorpcja: loader dzieli `kv_b_proj.weight` na `w_uk` [heads, kv_lora_rank, qk_nope_head_dim] i `w_uv` [heads, v_head_dim, kv_lora_rank]. `q_nope` razy `w_uk` daje zapytanie w przestrzeni latentnej, sklejane z obróconym `q_pe`; attention działa jak MQA (jedna „głowa” KV dla wszystkich głów zapytań) po [c_kv | k_pe], z `c_kv` jako wartościami; wynik latentny razy `w_uv` daje `v_head_dim`, potem `o_proj`. Pierwsza wersja używała kerneli MHA z head_dim = kv_lora_rank + qk_rope_head_dim, dopełniała V zerami, mnożyła skalę przez sqrt(head_dim), żeby znieść 1/sqrt(d) kernela, i przycinała wynik.
3. [#3115](https://github.com/mlc-ai/mlc-llm/pull/3115): osobny cache `PagedKVCache.create_generic_mla`, rodzaj „mla” w `DispatchKVCacheCreation` (FlashInfer tylko dla „mha”, [T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)) i wywołanie `paged_kv_cache.mla_absorbed(layer_id, q, compressed_kv, k_pe, softmax_scale)`; pozostałe modele przeszły na `create_generic_mha`.
4. [#3147](https://github.com/mlc-ai/mlc-llm/pull/3147), stan HEAD (`deepseek_v2_model.py`): `forward_mode` „prefill” liczy attention bez absorpcji (`self_attn`, dekompresja przez `kv_b_proj`, MHA po nowych tokenach), „decode” z absorpcją (`cross_attn` po cache latentnym), „extend” (prefill z prefiksem w cache, także `batch_verify`) liczy oba i łączy je przez LSE w `merge_attn_output_inplace` ([T18](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)). Kernele MLA są w TVM.
5. [#3084](https://github.com/mlc-ai/mlc-llm/pull/3084): `paged_kv_cache.get_query_positions(...)` raz w `DeepseekV2Model.forward`, przekazywane do każdej warstwy: „Prior to this PR, we will query the RoPE positions for every single layer, while in fact these arrays can be reused and thus only one query is sufficient.”

**Efekt.** Commity i PR nie podają pomiarów. #3115 pisze tylko jakościowo: „for the first prefill, computing without weight absorption is usually more efficient.”

**Koszty i ograniczenia.** Attention z absorpcją ma dla każdej głowy zapytania wymiar kv_lora_rank + qk_rope_head_dim, więc więcej FLOP na wynik: opłaca się w decode ograniczonym przepustowością pamięci, a przy długim prefillu przegrywa, stąd hybryda z #3147. Decode z absorpcją dokłada mnożenia przez `w_uk` per głowa. `w_uk` i `w_uv` są dzielone po wymiarze 0 przy tensor parallelism. Interpretacja: przez miesiąc (od #3092 z 2025-01-31 do #3147 z 2025-03-02) każdy prefill szedł ścieżką z absorpcją, którą sam #3115 uznał za zwykle mniej wydajną.

**Jak przenieść do innych silników.** Dla modeli MLA: w cache tylko latent i klucz rotacyjny; prefill bez absorpcji, decode z absorpcją, prefill z prefiksem w cache jako suma obu przez LSE. Stałe dla całego forwardu (pozycje RoPE) liczyć raz, poza pętlą warstw.

**Przydatność dla unpolar.** Brak. `qwen35` ma w 6 warstwach attention zwykłe GQA, bez latentnego KV ([raport llama.cpp, T42](ggml-org--llama.cpp.md#t42-attention-deepseek-mla-z-kv-cache-z-samego-latentu-i-sparse-attention-z-indekserem-top-k)), a 18 warstw Gated DeltaNet nie ma KV wcale. Absorpcja wag przyspiesza głównie decode, którego unpolar nie używa. Osobna lekcja z #3084 (pozycje liczone raz na forward) nie ma odpowiednika do zrobienia: w llama.cpp pozycje są jednym wejściem grafu wspólnym dla wszystkich warstw.

### T33. EAGLE i Medusa jako drafterzy

![T33: EAGLE i Medusa jako drafterzy](mlc-ai--mlc-llm/t33.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`4dfb9f070fe8`](https://github.com/mlc-ai/mlc-llm/commit/4dfb9f070fe865ea8299a85e4e6557e6a2042785) wprowadzenie EAGLE, [`51391c3c1b72`](https://github.com/mlc-ai/mlc-llm/commit/51391c3c1b720378694c876ca8b84d8cc9400907) strojenie: ukryte stany zostają na workerach, [`3621bf63b53f`](https://github.com/mlc-ai/mlc-llm/commit/3621bf63b53f494888a0c2ce1fae9136315c1e15) poprawka: dodatkowy decode draftu po przyjęciu wszystkich propozycji, [`b247f8d2c733`](https://github.com/mlc-ai/mlc-llm/commit/b247f8d2c733c71924c4afc2abc427f6c8d0ab91) wprowadzenie Medusa |
| PR | [#2080](https://github.com/mlc-ai/mlc-llm/pull/2080), [#2256](https://github.com/mlc-ai/mlc-llm/pull/2256), [#2294](https://github.com/mlc-ai/mlc-llm/pull/2294), [#2337](https://github.com/mlc-ai/mlc-llm/pull/2337) |
| unpolar | **brak**: unpolar niczego nie generuje, a EAGLE i Medusa to dodatkowe wytrenowane wagi, których reguła modeli basal nie dopuszcza |

**Problem.** Osobny mały model draft ([T11](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)) ma własne wagi, własny KV cache i nie widzi ukrytych stanów modelu docelowego. EAGLE i Medusa zgadują kolejne tokeny z ostatniego ukrytego stanu modelu docelowego, więc drafter jest mały i korzysta z tego, co model już policzył.

**Mechanizm.**

1. EAGLE ([#2080](https://github.com/mlc-ai/mlc-llm/pull/2080), `model/eagle/eagle_model.py`): drafter to warstwy dekodera Llama (pierwsza bez wejściowej RMSNorm) nałożone na fc(concat(embedding tokenu, ostatni ukryty stan modelu docelowego)), gdzie `fc` rzutuje 2·hidden → hidden. Gdy drafter nie ma własnego LM head, używa głowy modelu docelowego (`models_[0]->GetLogits`). Każdy krok draftu bierze poprzedni ukryty stan i embedding poprzedniego tokenu draftu. Weryfikacja zwraca ukryte stany modelu docelowego dla każdej sprawdzonej pozycji; ostatni przyjęty zasila następną rundę, a pierwszy token draftu powstaje już w prefillu albo w weryfikacji. Modele dostały funkcje `*_to_last_hidden_states`, `FuseEmbedHidden` i `GetLogits`, a silnik tryb `SpeculativeMode::kEagle` i akcje `eagle_new_request_prefill.cc`, `eagle_batch_draft.cc`, `eagle_batch_verify.cc`.
2. [#2256](https://github.com/mlc-ai/mlc-llm/pull/2256): `BatchPrefillToLastHidden` i `BatchDecodeToLastHidden` zwracają ukryte stany, które zostają na workerach (pamięć z `ft_.Empty`), więc przy tensor parallelism na Disco nie ma transferu worker–silnik.
3. [#2294](https://github.com/mlc-ai/mlc-llm/pull/2294): gdy wszystkie drafty zostały przyjęte, ostatni proponowany token nigdy nie trafił do KV cache draftu. Silnik robi wtedy dodatkowy decode draftu na `committed_tokens[-2]` z jego ukrytym stanem (ta sama poprawka co #2285 w trybie małego modelu draft).
4. Medusa ([#2337](https://github.com/mlc-ai/mlc-llm/pull/2337), `model/medusa/medusa_model.py`): `medusa_num_heads` głów, każda z `medusa_num_layers` bloków ResBlock (x + SiLU(Wx)) i warstwy Linear(hidden, vocab). Wszystkie głowy liczy się raz na ostatnim ukrytym stanie (`GetMultiStepLogits`): głowa i proponuje token t+i+1, więc cały draft powstaje w jednym wywołaniu. Drafter nie ma cache (`KVStateKind::kNone`) ani własnej akcji draftu; używa `EagleNewRequestPrefill` i `EagleBatchVerify`.
5. HEAD: katalogi `eagle/` i `medusa/` są, a `CreateEngineActions` wymaga dla obu `spec_draft_length > 0`, więc tryb adaptacyjny z [T11](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym) ich nie obejmuje.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Obie metody wymagają wag wytrenowanych pod konkretny model docelowy (#2080: „Add Eagle-Llama-7b-chat model support.”). EAGLE trzyma ukryty stan na każdy token draftu (pamięć urządzenia [sloty, hidden]). Każda głowa Medusy kończy się warstwą Linear o rozmiarze słownika. Długość draftu jest stała.

**Jak przenieść do innych silników.** Drafter jako lekka głowa na ostatnim ukrytym stanie modelu docelowego, z LM head pożyczonym od modelu, zamiast osobnego modelu z własnym KV cache. Ukryte stany trzymać na urządzeniu, na którym liczy model, i przekazywać do draftu bez kopii.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc drafter nie ma czego proponować. Niezależnie od tego EAGLE i Medusa to nowe wytrenowane wagi obok modelu, a unpolar dopuszcza tylko model basal w Q8_0: bez zmian, z przyciętym słownikiem albo jako destylowanego ucznia. MLC od #3579 odrzuca też speculative decoding dla modeli hybrydowych ze stanem rekurencyjnym ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

### T34. Tree attention oraz drzewiasty drafting i weryfikacja

![T34: Tree attention oraz drzewiasty drafting i weryfikacja](mlc-ai--mlc-llm/t34.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`d12afce87416`](https://github.com/mlc-ai/mlc-llm/commit/d12afce87416b31d5da3a457048c3ccfed3da1e2) wprowadzenie kernela `tree_attn`, [`c0c33a530578`](https://github.com/mlc-ai/mlc-llm/commit/c0c33a53057865d2a8ca2b425732399d5f595af2) integracja z PagedKVCache: maska drzewa, `compact_kv_copy`, commit przyjętych węzłów, [`dcece515ec90`](https://github.com/mlc-ai/mlc-llm/commit/dcece515ec9063b3e11c558382d94ff3f6526379) rozszerzenie: drzewo w weryfikacji draftu, [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) usunięcie z repozytorium: kernel przeniesiony do TVM, [`20e7c4c59083`](https://github.com/mlc-ai/mlc-llm/commit/20e7c4c590835af67e9d7c7455a463c547e2179a) rozszerzenie: drzewiasty drafting `spec_tree_width` |
| PR | [#2376](https://github.com/mlc-ai/mlc-llm/pull/2376), [#2487](https://github.com/mlc-ai/mlc-llm/pull/2487), [#2563](https://github.com/mlc-ai/mlc-llm/pull/2563), [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857), [#2879](https://github.com/mlc-ai/mlc-llm/pull/2879) |
| unpolar | **brak**: unpolar niczego nie generuje; kilku pytań nie da się policzyć jako gałęzi drzewa, bo warstwy Gated DeltaNet nie mają postaci drzewiastej, a unpolar dopuszcza jedną sekwencję na `llama_decode` |

**Problem.** Łańcuch draftu ([T11](#t11-speculative-decoding-z-modelem-draft-weryfikacją-na-gpu-i-trybem-adaptacyjnym)) przepada od pierwszego odrzuconego tokenu. Drzewo kilku kandydatów na każdym poziomie zwiększa szansę, że któraś ścieżka zostanie przyjęta, ale wymaga attention, w którym każdy węzeł widzi tylko swoich przodków, i KV cache, z którego da się zatrzymać jedną gałąź.

**Mechanizm.**

1. [#2376](https://github.com/mlc-ai/mlc-llm/pull/2376), `op/tree_attn.py`: kernel `tree_attn` to kafelkowy kernel prefill z [T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target) po nowych tokenach każdego żądania (ragged q, k, v adresowane przez `q_indptr` i `kv_indptr`), w którym test przyczynowości zastąpiono spłaszczoną maską n × n int32 na żądanie: `mask[mn_indptr[b] + row*n + col] == 1`, gdzie n to liczba tokenów tego żądania. Pozycja RoPE to głębokość w drzewie (`q_rope_position`). Kernel zwraca też LSE (log-sum-exp wyników attention) do połączenia z historią ([T18](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)).
2. [#2487](https://github.com/mlc-ai/mlc-llm/pull/2487): oba KV cache (TIR i FlashInfer) dostają `tir_attention_prefill_with_tree_mask` i `kv_cache_compact_kv_copy`. BatchVerify przekazuje `token_tree_parent_ptr` do `kv_cache_begin_forward`, a po weryfikacji `CommitAcceptedTokenTreeNodesToKVCache` zastępuje `PopNFromKVCache` na modelu docelowym. `compact_kv_copy` (wątek na żądanie, głowę i wymiar) kopiuje K i V przyjętych węzłów na ich docelowe miejsca, więc przyjęta ścieżka staje się ciągła w stronach. Wtedy jeszcze „Right now only chains are supported.”
3. [#2563](https://github.com/mlc-ai/mlc-llm/pull/2563): stan draftu zapisuje `draft_token_parent_idx`, weryfikacja buduje z niego wskaźniki rodzica, a samplery przyjmują drzewo. Kernel weryfikacji na GPU przechodzi drzewo w głąb i próbuje rodzeństwa po odrzuceniu.
4. [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857) usunął `python/mlc_llm/op/tree_attn.py`; kernel żyje odtąd w TVM (`tvm.relax.frontend.nn.llm.tree_attn`), poza tą historią.
5. [#2879](https://github.com/mlc-ai/mlc-llm/pull/2879): drzewiasty drafting w trybie małego modelu draft. Każdy liść jest rozwijany o top-`spec_tree_width` tokenów (kopia konfiguracji z `top_logprobs = width`, `logprobs` i temperaturą 1.0), a wszystkie liście idą razem przez `BatchTreeDecode(embeddings, ids, input_lengths, token_tree_parent_ptr)`. W HEAD `spec_tree_width` ma domyślnie 1 (`cpp/serve/config.h`), czyli bez rozgałęzień.

Drzewo weryfikuje tylko sampler GPU (CUDA, Vulkan, Metal); sampler CPU przyjmuje wyłącznie łańcuchy.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Maska jest gęsta, n² wpisów na żądanie. Liczba węzłów rośnie jak width^depth, a szerokość jest jedna dla wszystkich żądań („In the future, we can make this adaptable.”). Drzewiasty drafting jest tylko w trybie małego modelu draft, a domyślnie wyłączony.

**Jak przenieść do innych silników.** Maskę drzewa podawać jako spłaszczoną macierz na żądanie do kernela prefill, pozycje RoPE brać z głębokości, a po weryfikacji przenosić K i V przyjętej ścieżki na miejsca ciągłe, bo cofnięcie ostatnich n pozycji (`PopNFromKVCache`) działa tylko dla łańcucha.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc nie ma drafterów ani weryfikacji. Interpretacja: jedyne możliwe użycie to policzenie kilku pytań (do 3 na Macu) jako gałęzi jednego drzewa nad wspólnym stanem elementu w jednym forwardzie. Blokują to dwie rzeczy. 18 z 24 warstw `qwen35` to Gated DeltaNet, w którym każda gałąź potrzebuje własnego stanu rekurencyjnego, więc maska attention ich nie obejmuje; MLC odrzuca zresztą dla takich hybryd całe speculative decoding (#3579, [T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)). Do tego unpolar wyklucza więcej niż jedną sekwencję na `llama_decode`. Wspólny prefiks unpolar już dzieli przez `llama_memory_seq_cp`.

### T35. Tensor parallelism na Disco z NCCL i RCCL oraz broadcast token ids

![T35: Tensor parallelism na Disco z NCCL i RCCL oraz broadcast token ids](mlc-ai--mlc-llm/t35.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`5c15ad9cc7a1`](https://github.com/mlc-ai/mlc-llm/commit/5c15ad9cc7a17f7d37e2557f8ef5a4c002290cb5) wprowadzenie: `--num-shards` w starym flow, [`3ed639e0c971`](https://github.com/mlc-ai/mlc-llm/commit/3ed639e0c97135bbc80297d2ec308ed9b1bdea3e) rozszerzenie: RCCL dla ROCm, [`f91b5d0cc31d`](https://github.com/mlc-ai/mlc-llm/commit/f91b5d0cc31d1a0e6b873f31b14ed961508b9aa6) port do SLM: `tensor_parallel_shards` i `op.ccl_allreduce`, [`9b27fc93e28c`](https://github.com/mlc-ai/mlc-llm/commit/9b27fc93e28c82d96dc1f75745ff5e80d6b71594) port RedPajama, [`095858cc6f9b`](https://github.com/mlc-ai/mlc-llm/commit/095858cc6f9b01b5a02f1e8b3dd4510903ced31e) port Mistral, [`7857c59ed9ae`](https://github.com/mlc-ai/mlc-llm/commit/7857c59ed9aeb53f6e757ee1495c582b146f9da3) rozszerzenie na silnik serwujący, [`88ac813cf339`](https://github.com/mlc-ai/mlc-llm/commit/88ac813cf33922fee5924cb2c9fa191c0def3a92) broadcast token ids w `embed`, [`ab9fa81321ea`](https://github.com/mlc-ai/mlc-llm/commit/ab9fa81321ead4f5ceb8b54c31234ea1ffa7a451) port Qwen2, [`94a029526b22`](https://github.com/mlc-ai/mlc-llm/commit/94a029526b224a577ecec366578476ebdc05fbd4) Qwen-MoE: podział wewnątrz eksperta, [`8243b2b2788f`](https://github.com/mlc-ai/mlc-llm/commit/8243b2b2788f4d2e29de533ed05a5259fa838777) DeepSeek-V2: MLA dzielone po głowach |
| PR | [#867](https://github.com/mlc-ai/mlc-llm/pull/867), [#1009](https://github.com/mlc-ai/mlc-llm/pull/1009), [#1212](https://github.com/mlc-ai/mlc-llm/pull/1212), [#1507](https://github.com/mlc-ai/mlc-llm/pull/1507), [#1532](https://github.com/mlc-ai/mlc-llm/pull/1532), [#1287](https://github.com/mlc-ai/mlc-llm/pull/1287), [#1900](https://github.com/mlc-ai/mlc-llm/pull/1900), [#1985](https://github.com/mlc-ai/mlc-llm/pull/1985), [#2573](https://github.com/mlc-ai/mlc-llm/pull/2573), [#3080](https://github.com/mlc-ai/mlc-llm/pull/3080) |
| unpolar | **brak**: podział warstw między kilka GPU CUDA albo ROCm; silnik odrzuca inne urządzenia, a model Qwen3.5 w MLC odmawia `tensor_parallel_shards != 1`; unpolar liczy na jednym urządzeniu |

**Problem.** Model większy niż pamięć jednego GPU trzeba rozłożyć na kilka GPU, które liczą tę samą warstwę naraz.

**Mechanizm.** Disco to rozproszony runtime TVM w modelu SPMD (jeden program na wielu procesach): kontroler steruje N workerami, każda skompilowana funkcja wykonuje się na wszystkich, a wyniki są uchwytami `DRef`.

1. Biblioteka modelu jest kompilowana dla stałego N (`tensor_parallel_shards`). Podział w stylu Megatron: głowy attention i głowy KV dzielone przez N (Llama w HEAD sprawdza `num_key_value_heads % N == 0` i `num_key_value_heads >= N`, bez powielania głów KV), `qkv_proj` i `gate_up_proj` dzielone po wierszach wyjścia z segmentami `[q,k,v]` i `[i,i]`, żeby każdy shard dostał całe głowy, `o_proj` i `down_proj` po kolumnach wejścia. Po attention i po MLP jest `op.ccl_allreduce(..., "sum")`, czyli dwa all-reduce na warstwę.
2. Embedding i `lm_head` są powielone; każdy worker liczy pełne logity, a silnik czyta kopię workera 0. MoE (Qwen2-MoE, MiniCPM, DeepSeek) dzieli wymiar pośredni każdego eksperta, bez expert parallelism. DeepSeek-V2 dzieli projekcje MLA po głowach, a `*_a_proj` zostają powielone.
3. Runtime w HEAD: `CreateDiscoSession` tworzy `ProcessSession` z `shards × stages` workerami na kolejnych numerach urządzeń i wybiera `"nccl"` dla CUDA, `"rccl"` dla ROCm, a dla innych urządzeń kończy się błędem „Currently, only NCCL and RCCL are integrated.”. Build Androida definiuje `MLC_SINGLE_GPU_ONLY`, które wycina tę ścieżkę.
4. [#1900](https://github.com/mlc-ai/mlc-llm/pull/1900): silnik kopiuje wejścia tylko do workera 0, więc model musi je rozesłać. Broadcast przeszedł z embeddingów w `prefill`/`decode` do `embed(input_ids)`: „broadcasting token ids in `embed` is more lightweight than broadcasting embeddings in `prefill`/`decode`, since the tensor size of token ids is much smaller.” Poprawił też błąd: inne workery mogły widzieć „illegal token ids which is not in the range of vocab size”. W HEAD tak samo rozsyłane są `logit_positions`.

**Efekt.** Commity i PR nie podają pomiarów. PR #2573 mówi tylko „Validated on 4090x2.”. Interpretacja (notatki): broadcast na krok maleje z `tokens × hidden × 2` B (fp16) do `tokens × 4` B.

**Koszty i ograniczenia.** Osobna kompilacja na każde N; liczby głów muszą dzielić się przez N. Powielony embedding i `lm_head` kosztują pamięć i obliczenia na każdym GPU. Dwa all-reduce na warstwę uzależniają decode od opóźnienia łącza ([T36](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto), [T37](#t37-dodawanie-residuala-wliczone-do-all-reduce)). Tylko jeden węzeł; wiele węzłów to [T39](#t39-pipeline-parallelism-na-grupach-workerów-disco). Ładowanie wag opisuje [T38](#t38-sharding-wag-przy-ładowaniu-funkcjami-shard-i-wagi-podzielone-z-góry).

**Jak przenieść do innych silników.** Pierwszą macierz bloku dzielić po wyjściu, drugą po wejściu, z jednym all-reduce na blok; segmenty QKV i gate/up dzielić osobno, żeby shard dostał całe głowy; rozsyłać najmniejsze wejście (token ids), a nie aktywacje. llama.cpp ma własny tryb `-sm tensor` ([raport llama.cpp, T30](ggml-org--llama.cpp.md#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)).

**Przydatność dla unpolar.** Brak. unpolar liczy na jednym urządzeniu: na iOS na CPU, na Macu na jednym GPU. W HEAD `qwen35_model.py` zgłasza „Qwen3.5 declares no sharding strategies, so it runs on one device”. Interpretacja: wątki CPU dzielą mnożenia w jednej pamięci bez kolektywów, więc odpowiednikiem dla unpolar jest pula wątków ggml (karta O05), a nie tensor parallelism.

### T36. Własne kernele all-reduce na pamięci IPC: one-shot, two-shot i AUTO

![T36: Własne kernele all-reduce na pamięci IPC: one-shot, two-shot i AUTO](mlc-ai--mlc-llm/t36.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`0772940d3037`](https://github.com/mlc-ai/mlc-llm/commit/0772940d3037a0fa311607d54eb566c0e028b79c) wprowadzenie: flaga `allreduce-strategy`, domyślnie `ring`, [`0a23af5fe9a6`](https://github.com/mlc-ai/mlc-llm/commit/0a23af5fe9a688bf3f3c24c95dc30e6314f85e7b) `ipc_allreduce_strategy` z `NONE` i `AUTO`, [`2d68e64fe790`](https://github.com/mlc-ai/mlc-llm/commit/2d68e64fe7905263398be5bb904a9862c3668897) poprawka: kolejność passów zgodna z CUDA Graphs, [`3c7a6d52eb92`](https://github.com/mlc-ai/mlc-llm/commit/3c7a6d52eb92045fd9f70e03ab1142daad6733cc) strojenie: `AUTO` w O3, [`d23d6f51e4d7`](https://github.com/mlc-ai/mlc-llm/commit/d23d6f51e4d72cb5105ae79ecb1e854ca490acb7) poprawka: alokacja IPC przy inicjalizacji w sesji Disco, [`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be) `AUTO` także w O2 (przy MicroServing), [`6faf68e92489`](https://github.com/mlc-ai/mlc-llm/commit/6faf68e924899147fd83d10b9c7c8183a4b2d7e1) revert: O2 z powrotem `NONE` |
| PR | [#1990](https://github.com/mlc-ai/mlc-llm/pull/1990), [#2034](https://github.com/mlc-ai/mlc-llm/pull/2034), [#2038](https://github.com/mlc-ai/mlc-llm/pull/2038), [#2706](https://github.com/mlc-ai/mlc-llm/pull/2706), [#3042](https://github.com/mlc-ai/mlc-llm/pull/3042), [#3064](https://github.com/mlc-ai/mlc-llm/pull/3064), [#3081](https://github.com/mlc-ai/mlc-llm/pull/3081) |
| unpolar | **brak**: kernele działają tylko na CUDA, między GPU jednego węzła z pamięcią IPC; unpolar liczy na jednym urządzeniu i nie wykonuje żadnego all-reduce |

**Problem.** W tensor parallelism ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)) każda warstwa wykonuje dwa all-reduce. Według notatek to wiąże czas decode z opóźnieniem łącza: przy decode komunikat to tylko `batch × hidden` aktywacji.

**Mechanizm.**

1. [#1990](https://github.com/mlc-ai/mlc-llm/pull/1990): flaga kompilatora `allreduce-strategy` (`ring`, `one-shot`, `two-shot`; domyślnie `ring`, czyli NCCL). Pipeline wstawia `tvm.relax.transform.IPCAllReduceRewrite(strategy)` i `LowerGPUIPCAllocStorage()`; PR nazywa to „IPC memory and customized all-reduce kernel dispatches”. Pamięć IPC to bufor GPU udostępniony innym procesom przez CUDA IPC, które mapują go i czytają wprost. „As of now the IPC-memory-backed customized all-reduce kernels are only available on CUDA.” Oba passy i kernele są kodem TVM.
2. [#2034](https://github.com/mlc-ai/mlc-llm/pull/2034): nazwa `ipc_allreduce_strategy`, `RING` zmienione na `NONE` (NCCL bez przepisania), nowy tryb `AUTO`: „the ideal way is to do `ipc-allreduce-strategy=auto`”.
3. Kolejność w HEAD (`compiler_pass/pipeline.py`): `CallTIRRewrite`, `IPCAllReduceRewrite` (tylko gdy strategia ≠ `NONE`), `StaticPlanBlockMemory`, `RewriteCUDAGraph`, `AttachCUDAGraphAllocInitFunc`, `LowerGPUIPCAllocStorage`. [#2038](https://github.com/mlc-ai/mlc-llm/pull/2038) przesunął ostatni pass „to enable CUDA graph with the customized all-reduce kernels” ([T14](#t14-cuda-graphs-dla-decode-i-weryfikacji-z-symbolicznym-przechwytywaniem)), a [#3042](https://github.com/mlc-ai/mlc-llm/pull/3042) wywołuje alokację przy ładowaniu, bo alokacja IPC „has to run through a Disco session”.
4. Domyślne wartości: O3 ma `AUTO` od [#2706](https://github.com/mlc-ai/mlc-llm/pull/2706). Commit MicroServing ([T40](#t40-microserving-rozdzielenie-prefill-i-decode-z-transferem-kv)) ustawił `AUTO` w O2, domyślnym `--opt` dla `mlc_llm compile`; [#3081](https://github.com/mlc-ai/mlc-llm/pull/3081) wrócił do `NONE` „for platform compatability”, więc `AUTO` było domyślne przez 18 dni (2024-12-16 do 2025-01-03). `OptimizationFlags.update()` nie zeruje tej flagi dla innych targetów, w przeciwieństwie do `cudagraph` czy `flashinfer`.

Interpretacja (notatki, nie do sprawdzenia w tym repozytorium): kernele w TVM idą za projektem custom all-reduce z TensorRT-LLM. Przepisanie sprawia, że planer pamięci alokuje wejście all-reduce w pamięci IPC. One-shot: każdy GPU czyta bufory IPC wszystkich pozostałych i sumuje lokalnie (małe komunikaty). Two-shot: reduce-scatter i all-gather przez IPC (większe komunikaty).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wymaga GPU w jednym węźle z dostępem peer-to-peer i buforów alokowanych jako IPC; według #1990 nie działa na ROCm. Od #3081 jest wyłączone w domyślnym O2 i działa tylko z O3 albo jawną flagą. Ewolucja kerneli odbywa się w TVM, poza tą historią.

**Jak przenieść do innych silników.** Przy all-reduce małych komunikatów w jednym węźle zamiast pierścienia NCCL warto użyć kernela, który czyta pamięć sąsiednich GPU wprost, a wybór one-shot albo two-shot uzależnić od rozmiaru komunikatu. Planer pamięci musi wtedy alokować wejście all-reduce w pamięci współdzielonej. llama.cpp ma własny kernel AllReduce bez NCCL ([raport llama.cpp, T30](ggml-org--llama.cpp.md#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)).

**Przydatność dla unpolar.** Brak. unpolar liczy model na jednym urządzeniu (CPU iPhone'a, jedno GPU Maca), więc w jego grafie nie ma kolektywów, a mechanizm działa tylko na CUDA.

### T37. Dodawanie residuala wliczone do all-reduce

![T37: Dodawanie residuala wliczone do all-reduce](mlc-ai--mlc-llm/t37.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`5902cc6624b8`](https://github.com/mlc-ai/mlc-llm/commit/5902cc6624b828858060654fbcad3eb7c5158179) wprowadzenie: `allreduce(residual / N + out)` w Llama starego flow, [`f91b5d0cc31d`](https://github.com/mlc-ai/mlc-llm/commit/f91b5d0cc31d1a0e6b873f31b14ed961508b9aa6) port do SLM z tą samą fuzją, [`9b27fc93e28c`](https://github.com/mlc-ai/mlc-llm/commit/9b27fc93e28c82d96dc1f75745ff5e80d6b71594) GPT-NeoX z odejmowaniem biasu po all-reduce, [`d89ae08f58b5`](https://github.com/mlc-ai/mlc-llm/commit/d89ae08f58b5fd282a73dd6d59b523c064b5b1e9) poprawka: `tp.shard_bias` i port Phi, [`b01b06cddbf3`](https://github.com/mlc-ai/mlc-llm/commit/b01b06cddbf33824380b9548a67b04182f698eca) wycofanie w Llama, Mistral i Mixtral na rzecz fuzji add + RMSNorm |
| PR | [#941](https://github.com/mlc-ai/mlc-llm/pull/941), [#1212](https://github.com/mlc-ai/mlc-llm/pull/1212), [#1507](https://github.com/mlc-ai/mlc-llm/pull/1507), [#1546](https://github.com/mlc-ai/mlc-llm/pull/1546), [#1627](https://github.com/mlc-ai/mlc-llm/pull/1627) |
| unpolar | **brak**: zmiana działa tylko w buildach z tensor parallelism (CUDA, ROCm); bez all-reduce nie ma czego łączyć, a rodzina Llama w MLC porzuciła ją dla fuzji add + RMSNorm |

**Problem.** W tensor parallelism ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)) wyjście `o_proj` i `down_proj` to suma częściowa na każdym GPU. Zwykła kolejność to all-reduce, a potem dodanie residuala osobnym kernelem elementowym.

**Mechanizm.**

1. [#941](https://github.com/mlc-ai/mlc-llm/pull/941) („Reorder allreduce and residual add to enable better fusion”): all-reduce wychodzi z attention i MLP do warstwy dekodera. Każdy z N workerów liczy `residual / N + out_i`, a all-reduce sumuje: Σ(out_i + residual / N) = Σ out_i + residual. Dodawanie dzieje się przed kolektywem i może się złączyć z poprzednim kernelem.
2. Port do SLM ([#1212](https://github.com/mlc-ai/mlc-llm/pull/1212)) zachował `allreduce(out + residual / N)`. GPT-NeoX ([#1507](https://github.com/mlc-ai/mlc-llm/pull/1507)) liczył `allreduce(out + residual / N) - bias`, co według notatek jest poprawne tylko dla N = 2, bo bias warstwy row-parallel trafia do sumy N razy.
3. [#1546](https://github.com/mlc-ai/mlc-llm/pull/1546) dodał `tp.shard_bias(linear, N)`: menedżer kontekstu na czas wywołania ustawia bias na `bias / N`, więc all-reduce składa go z powrotem w jedną kopię. Phi liczy `allreduce(attn_out + mlp_out + residual / N)`.
4. [#1627](https://github.com/mlc-ai/mlc-llm/pull/1627) przełączył Llama, Mistral i Mixtral na `ccl_allreduce(out, "sum") + residual`, żeby dodawanie złączyło się z następną RMSNorm w passie `FuseAddRMSNorm` ([T16](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu)): „This is a temporary workaround that allows us to fuse "add" into RMSNorm once it is not fused into GEMM epilogue.”

W HEAD fuzja z all-reduce zostaje w gpt2 i gpt_neox (`_apply_residual`), phi oraz phi3 i cohere (`_apply_parallel_residual`). Llama, mistral, qwen2, qwen3, deepseek_v2 i porty od Qwen2 ([#1985](https://github.com/mlc-ai/mlc-llm/pull/1985)) najpierw robią all-reduce, potem dodawanie.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Oszczędza jeden kernel elementowy po kolektywie, ale blokuje fuzję dodawania z następną RMSNorm, bo po all-reduce nie zostaje żadne dodawanie, które pass mógłby dopasować; dlatego rodzina Llama z tego zrezygnowała. Interpretacja (notatki): dzielenie residuala fp16 przez N i sumowanie N części dodaje błąd zaokrąglenia wobec zwykłego dodawania; dla N będącego potęgą dwójki samo dzielenie jest dokładne, o ile nie wpada w underflow.

**Jak przenieść do innych silników.** Gdy po row-parallel matmul następują all-reduce i dodanie residuala (lub biasu), można dodać `residual / N` i `bias / N` w epilogu matmulu na każdym GPU i usunąć kernel po kolektywie. Trzeba wybrać jedną z dwóch fuzji: z epilogiem przed kolektywem albo z normą po nim.

**Przydatność dla unpolar.** Brak. unpolar liczy na jednym urządzeniu, więc jego graf nie ma all-reduce. Pokrewna fuzja na jednym urządzeniu, czyli dodanie residuala połączone z RMSNorm, jest oceniona osobno w [T16](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu).

### T38. Sharding wag przy ładowaniu funkcjami shard i wagi podzielone z góry

![T38: Sharding wag przy ładowaniu funkcjami shard i wagi podzielone z góry](mlc-ai--mlc-llm/t38.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`5c15ad9cc7a1`](https://github.com/mlc-ai/mlc-llm/commit/5c15ad9cc7a17f7d37e2557f8ef5a4c002290cb5) pierwsza wersja: wiersze przestawiane przy konwersji, [`7c6f9a19b2cd`](https://github.com/mlc-ai/mlc-llm/commit/7c6f9a19b2cda838222d5bd335ad5721ebf27d09) wprowadzenie: funkcje shard w bibliotece modelu zamiast `shard_info.json`, [`834811f0df84`](https://github.com/mlc-ai/mlc-llm/commit/834811f0df84e97561d1934b1215c2f8d509b48b) wprowadzenie wag podzielonych z góry (stary flow), [`cc94447a6ea6`](https://github.com/mlc-ai/mlc-llm/commit/cc94447a6ea695dbb9288727f6eb12f0d01d51fc) `ShardSingleDim` zamiast `Row`/`Col`/`RowSeg`, [`d9a1430ef78a`](https://github.com/mlc-ai/mlc-llm/commit/d9a1430ef78aec5c9d971a744e9d827d6568c85e) rozszerzenie na układ FasterTransformer, [`f58a06176a54`](https://github.com/mlc-ai/mlc-llm/commit/f58a06176a548de6f02aa613e4ccec8f8f8705ad) port wag podzielonych z góry do SLM, [`fd0328e2b978`](https://github.com/mlc-ai/mlc-llm/commit/fd0328e2b978dfa107da4e64a1c1e0a9482bb673) strategie `shard_axis_0`/`shard_axis_1` w starym flow, [`78494f624839`](https://github.com/mlc-ai/mlc-llm/commit/78494f62483973183cf213a6627b376a1f90008f) rozszerzenie na pipeline parallelism |
| PR | [#867](https://github.com/mlc-ai/mlc-llm/pull/867), [#985](https://github.com/mlc-ai/mlc-llm/pull/985), [#1096](https://github.com/mlc-ai/mlc-llm/pull/1096), [#1509](https://github.com/mlc-ai/mlc-llm/pull/1509), [#1565](https://github.com/mlc-ai/mlc-llm/pull/1565), [#1690](https://github.com/mlc-ai/mlc-llm/pull/1690), [#1758](https://github.com/mlc-ai/mlc-llm/pull/1758), [#2825](https://github.com/mlc-ai/mlc-llm/pull/2825) |
| unpolar | **brak**: oba tryby rozdzielają wagi między workery Disco na kilku GPU; unpolar mapuje jeden plik GGUF na jedno urządzenie, bez przekształcania wag przy ładowaniu |

**Problem.** Przy tensor parallelism ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)) każdy GPU potrzebuje swojego wycinka każdej dzielonej wagi. Przed [#985](https://github.com/mlc-ai/mlc-llm/pull/985) wagi zależały od N ([#867](https://github.com/mlc-ai/mlc-llm/pull/867) przestawiał wiersze q/k/v przy konwersji), więc zmiana liczby GPU wymagała ponownej kwantyzacji, a opis podziału leżał w osobnym pliku `shard_info.json`.

**Mechanizm.**

1. [#985](https://github.com/mlc-ai/mlc-llm/pull/985): funkcje shard (TE PrimFunc: `shard_qkv`, `shard_mlp_k`, `shard_o_proj_k`, `shard_gate_up`, dla wagi i skali) i `get_shard_info` w bibliotece modelu; `ShardLoader` z TVM stosuje je przy ładowaniu. „model weights are not dependent of the `num_shards` hyperparameter, meaning varying `num_shards` doesn't need to do quantization again.”
2. W HEAD `support/tensor_parallel.py` ma `ShardSingleDim(name, dim, segs)` ([#1509](https://github.com/mlc-ai/mlc-llm/pull/1509)). `gen_tir` buduje funkcję z pełnej wagi `[.., dim*N, ..]` do `[N, .., dim, ..]`, segment po segmencie, z indeksami int64 „to prevent int32 overflow”. Przy kompilacji parametr dostaje ją w `preprocs`, a kwantyzator dopina tę samą strategię do spakowanych wag i skal.
3. Ładowanie (`cpp/multi_gpu/multi_gpu_loader.cc: LoadMultiGPU`): worker 0 czyta każdy rekord pliku na swój GPU, uruchamia funkcje shard (`PreprocessorPool`) i wysyła wycinki przez `ScatterFromWorker0`; wagi niedzielone idą przez `BroadcastFromWorker0`.
4. Wagi podzielone z góry ([#1096](https://github.com/mlc-ai/mlc-llm/pull/1096), w SLM [#1690](https://github.com/mlc-ai/mlc-llm/pull/1690)): przy `MLC_INTERNAL_PRESHARD_NUM` `convert_weight` zapisuje `<name>_shard-<rank>`, a `LoadMultiGPUPresharded` pozwala każdemu workerowi czytać własne rekordy wprost na swój GPU, bez scatter. `FunctionTable::LoadParams` wybiera ten loader tylko wtedy, gdy zmienna jest ustawiona także przy serwowaniu. [#2825](https://github.com/mlc-ai/mlc-llm/pull/2825) pomija parametry spoza etapu workera ([T39](#t39-pipeline-parallelism-na-grupach-workerów-disco)). Dla kwantyzacji FasterTransformer [#1565](https://github.com/mlc-ai/mlc-llm/pull/1565) wymusza ten tryb, bo `cutlass.ft_preprocess_weight` musi działać po podziale.

**Efekt.** Commity i PR nie podają pomiarów. Opisy są jakościowe: PR #1096 o starym trybie „may have slow model start-up time”, a zysk „depends on the number of GPUs being used”; PR #2825: „can significant reduce the runtime weight loading time”.

**Koszty i ograniczenia.** Przy podziale w czasie ładowania wszystkie wagi przechodzą przez GPU 0 i kolektyw, więc start rośnie z N. Wagi podzielone z góry wiążą katalog z jednym N, sterowane są wewnętrzną zmienną środowiskową, a wagi powielone każdy worker czyta osobno.

**Jak przenieść do innych silników.** Funkcję podziału warto trzymać w artefakcie modelu jako skompilowaną transformację, żeby jeden zestaw wag działał dla każdego N, i dodać opcjonalny zapis z góry podzielonych wag, które każdy worker czyta sam.

**Przydatność dla unpolar.** Brak. unpolar ładuje jeden plik GGUF przez mmap na jedno urządzenie i nie przekształca wag w pamięci (`use_extra_bufts = false`); każda transformacja przy ładowaniu byłaby repackingiem, który unpolar wyklucza.

### T39. Pipeline parallelism na grupach workerów Disco

![T39: Pipeline parallelism na grupach workerów Disco](mlc-ai--mlc-llm/t39.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`cfb6f5866ebe`](https://github.com/mlc-ai/mlc-llm/commit/cfb6f5866ebe76dae6e423e126767b66e9c5f23c) wprowadzenie: etapy w grupach workerów, także między węzłami, [`78494f624839`](https://github.com/mlc-ai/mlc-llm/commit/78494f62483973183cf213a6627b376a1f90008f) rozszerzenie: wagi podzielone z góry dla etapów |
| PR | [#2757](https://github.com/mlc-ai/mlc-llm/pull/2757), [#2825](https://github.com/mlc-ai/mlc-llm/pull/2825) |
| unpolar | **brak**: PP rozkłada warstwy na grupy GPU (także na kilku maszynach) bez micro-batchy, więc daje pojemność, a nie szybkość; unpolar mieści model na jednym urządzeniu |

**Problem.** PR #2757: „to run large models (such as Llama3.1 405B) on multiple nodes ... without parallelizing micro-batches.” Model nie mieści się w pamięci GPU jednego węzła, nawet z tensor parallelism ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)).

**Mechanizm.**

1. Konfiguracja `pipeline_parallel_stages` (S). Llama liczy `layer_partition`: ceil(L / S) warstw na etap, i na każdej granicy wstawia znacznik `op_ext.pipeline_stage_boundary(hidden_states)`. Parametry dostają atrybut `pipeline_stages`: warstwa swój etap, końcowa norma ostatni, embedding i `lm_head` niewspółdzielony z embeddingiem wszystkie.
2. Pass kompilatora `PipelineParallelRewrite` tnie blok dataflow na znacznikach na funkcje `<func>_stage<i>` połączone przez `runtime.disco.send_to_next_group` i `recv_from_prev_group`. Wejście funkcji staje się `mlc.multi_gpu.DispatchFunctionByGroup` (`cpp/multi_gpu/builtin.cc`), które uruchamia etap grupy danego workera.
3. KV cache dostaje `layer_partition`, więc każda grupa alokuje tylko swoje warstwy. Logity wracają z ostatniej grupy do workera 0 (`mlc.multi_gpu.SendFromLastGroupToWorker0`). `LoadMultiGPU` wysyła parametr tylko do grup, które go potrzebują; [#2825](https://github.com/mlc-ai/mlc-llm/pull/2825) dodał wagi podzielone z góry ([T38](#t38-sharding-wag-przy-ładowaniu-funkcjami-shard-i-wagi-podzielone-z-góry)).
4. Sesja: `SocketSession`, gdy ustawione są `MLC_SOCKET_HOST` i `MLC_SOCKET_PORT` (zdalne węzły uruchamiają `python -m mlc_llm.cli.disco_remote_socket_session`), w przeciwnym razie `ProcessSession` z `num_groups = stages`. W każdej grupie może działać tensor parallelism; workerów jest `shards × stages`.

W HEAD projekt się nie zmienił: micro-batchy nigdy nie dodano. Znacznik granicy emitują modele llama, nemotron, olmo, olmo2 i smollm3; qwen35 go nie ma.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Bez micro-batchy etapy liczą jeden po drugim: PP dodaje pamięć, nie przepustowość. Embedding i `lm_head` są powielone w każdym etapie. Działa tylko na CUDA i ROCm. Interpretacja (notatki, zgodne z kodem HEAD): `_set_pp` przypisuje etap wzorem `layer_id // (L // S)` (podłoga), a `layer_partition` używa sufitu; gdy L nie dzieli się przez S, oba podziały się rozjeżdżają (np. L = 80, S = 3: `layer_partition` to [0, 27, 54, 80], a `_set_pp` dzieli przez 26, więc warstwy 78–79 dostają etap 3, którego nie ma), więc PP wygląda na bezpieczne tylko dla podzielnej liczby warstw.

**Jak przenieść do innych silników.** Znacznik granicy etapu w definicji modelu i pass, który tnie funkcję na funkcje etapów z send i recv, a KV cache i wagi alokuje per etap. Bez micro-batchy to tylko sposób na pojemność. llama.cpp dzieli batch na ubatche i liczy je w potoku na kilku GPU ([raport llama.cpp, T30](ggml-org--llama.cpp.md#t30-wiele-gpu-podział-wierszy-podział-warstw-z-pipeline-parallelism-i-tensor-parallelism)), a między maszynami używa backendu RPC ([raport llama.cpp, T66](ggml-org--llama.cpp.md#t66-backend-rpc-zdalny-offload-przez-tcp-i-rdma-oraz-tensor-parallelism-między-serwerami)).

**Przydatność dla unpolar.** Brak. `pico-t` ma 575,6 MB w Q8_0 i mieści się na jednym urządzeniu, a unpolar liczy jeden element naraz bez innych maszyn. Nie ma czego dzielić na etapy ani z czym nakładać obliczeń.

### T40. MicroServing: rozdzielenie prefill i decode z transferem KV

![T40: MicroServing: rozdzielenie prefill i decode z transferem KV](mlc-ai--mlc-llm/t40.svg)

| | |
| --- | --- |
| Kategoria | `disaggregation` |
| Commity | [`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be) wprowadzenie: router, akcje sub-request i wysyłka KV przez NVSHMEM, [`8a1bfd6f8fa6`](https://github.com/mlc-ai/mlc-llm/commit/8a1bfd6f8fa68f487afc4dc7972d7f26123ccd77) refaktor API: endpointy `/microserving/*` i nowe nazwy akcji |
| PR | [#3064](https://github.com/mlc-ai/mlc-llm/pull/3064), [#3071](https://github.com/mlc-ai/mlc-llm/pull/3071) |
| unpolar | **brak**: router HTTP rozdziela prefill i decode między serwery na GPU CUDA połączone NVSHMEM; unpolar nic nie generuje i liczy lokalnie, jeden element naraz |

**Problem.** Rozdzielenie prefill i decode (disaggregation) liczy prefill żądania na innym silniku niż decode i przenosi KV cache do silnika, który generuje, żeby długie prefille nie zatrzymywały decode innych żądań. MicroServing robi to przez API, a nie wewnątrz jednego silnika. PR #3064: „REST APIs to support fine-grained sub-request level actions. A programmable router transforms user requests into sub-request calls”.

**Mechanizm.**

1. Nadpisanie `disaggregation` przy kompilacji włącza `enable_disaggregation` przy tworzeniu KV cache. Silnik inicjuje NVSHMEM (bibliotekę jednostronnych zapisów między pamięciami GPU) z `MLC_NVSHMEM_INIT_CONFIG_JSON_STR`. Python `Router` uruchamia po jednym `PopenServer` na endpoint (`cuda:<pierwsze urządzenie>`), wszystkie w jednym świecie NVSHMEM.
2. Tryb `disagg` dla jednego żądania (nazwy z HEAD):
   - serwer decode D, `/microserving/prep_recv`: dopasowuje prefix cache, rezerwuje strony KV i zwraca skompresowane `kv_append_metadata` (`vm.builtin.kv_cache_disagg_prepare_recv`);
   - serwer prefill P, `/microserving/remote_send`: po `vm.builtin.kv_cache_disagg_mark_send` liczy prefill `prompt[prefix_matched_length:kv_window_end]`, a policzone KV trafia wprost do stron D (akcja `disagg_remote_send.cc`);
   - D, `/microserving/start_generate`: liczy prefill pozostałych tokenów i strumieniuje wynik.
3. `pd_balance_factor` przenosi ostatnią część prefillu promptu z P na D. Router ma też tryb `round-robin` na poziomie całych żądań. Samo wysyłanie KV jest w paged KV cache TVM, poza tym repozytorium. Ten sam commit ustawił własny all-reduce w O2, cofnięty po 18 dniach ([T36](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** P i D muszą być w jednym świecie NVSHMEM, a router ma na sztywno `device=f"cuda:{...}"`, więc to tylko CUDA. Serwer prefill to zawsze endpoint 0. Strony KV są rezerwowane na D przed prefillem, a każde żądanie wymaga dodatkowych wywołań HTTP.

**Jak przenieść do innych silników.** Podzielić żądanie na trzy akcje (przygotuj odbiór, wyślij KV, generuj) wystawione jako API. Silnik odbierający najpierw rezerwuje strony i przekazuje ich metadane nadawcy, który zapisuje KV wprost do tych stron. Parametr balansu dzieli prompt między P i D.

**Przydatność dla unpolar.** Brak. unpolar nie ma fazy decode, liczy lokalnie w jednym procesie na jednym urządzeniu, bez serwera i bez drugiego GPU. Interpretacja: najbliższy odpowiednik w unpolar to kopia stanu elementu (`llama_memory_seq_cp`) przed pytaniem, wewnątrz jednego procesu; dotyczy jej [T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi).

### T41. Formaty 8-bit q8f16_1 i q8f32 z dekwantyzacją w rejestrach, później usunięte

![T41: Formaty 8-bit q8f16_1 i q8f32 z dekwantyzacją w rejestrach, później usunięte](mlc-ai--mlc-llm/t41.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`c409ca011467`](https://github.com/mlc-ai/mlc-llm/commit/c409ca0114672ae79a948d79a1517bbbc2294f79) zmiana nazwy `q8f16` na `q8f16_0` (uint8, RWKV), [`c219355f2190`](https://github.com/mlc-ai/mlc-llm/commit/c219355f2190481924a96abd17951d1a61c329bf) wprowadzenie `q8f32_0`, [`1283cbfedab5`](https://github.com/mlc-ai/mlc-llm/commit/1283cbfedab56ee4dc10eef9f9dc8de461abc500) nowy framework kwantyzacji bez `q8f16_0` i `q8f32_0`, [`0fb027f78b4f`](https://github.com/mlc-ai/mlc-llm/commit/0fb027f78b4f138c54988381e734e8263e300a99) usunięcie `q8f16_0`, [`282f87ba4a04`](https://github.com/mlc-ai/mlc-llm/commit/282f87ba4a04ce442f379b662105c59804204c9c) wprowadzenie `q8f16_1` (int8 symetryczny, grupa 32), [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie razem ze starym flow |
| PR | [#264](https://github.com/mlc-ai/mlc-llm/pull/264), [#472](https://github.com/mlc-ai/mlc-llm/pull/472), [#477](https://github.com/mlc-ai/mlc-llm/pull/477), [#615](https://github.com/mlc-ai/mlc-llm/pull/615), [#736](https://github.com/mlc-ai/mlc-llm/pull/736), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **częściowa**: `q8f16_1` ma budżet Q8_0 (8,5 bita na wagę) i dekwantyzuje wagi w rejestrach wewnątrz matmula, bez bufora F32, czyli zasadę, która zdjęłaby „Accelerate scratch” 26,9 MB; MLC nie miał jednak harmonogramu CPU ani pomiaru, a format usunął w 2024-03 |

**Problem.** Formaty 4-bit ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)) tracą precyzję, a f16 zajmuje dwa razy więcej niż 8 bitów. Wcześniej 8 bitów miał tylko RWKV; PR #472 dodał ogólny wariant 8-bit, bo „may be useful for some models requiring float32”.

**Mechanizm.** Wszystko w starym flow (`mlc_llm/`, `build.py`):

1. `q8f16_0` (do [#264](https://github.com/mlc-ai/mlc-llm/pull/264) `q8f16`): uint8 z czynnikami min i max na wiersz i kolumnę, w = (q + 0,5) · max_y · max_x + min_y + min_x, czynniki f16, asymetryczny, tylko RWKV (`RWKVQuantizationSpec`). Dekwantyzacja do f16, potem matmul. [#615](https://github.com/mlc-ai/mlc-llm/pull/615): „Deprecate `q8f16_0` quantization”.
2. [#472](https://github.com/mlc-ai/mlc-llm/pull/472): `q8f32_0` (`mode="uint8"`, `sym=False`, model w f32). `build.py` wysyłał modele inne niż RWKV do `GroupQuantize(group_size=32, sym=False, mode="uint8")`: min i max na 32 wagi, skala (max − min)/255, kody 0…255, 4 na `uint32`, skala i min jako para bf16 w jednym `uint32`, czyli 9 bitów na wagę. Funkcja TIR `decode` wtopiona w matmul (`FuseDecodeMatmulEwise`), obliczenia float. Dzień później [#477](https://github.com/mlc-ai/mlc-llm/pull/477) zastąpił kwantyzację ParamManagerem z komentarzem „NOTE: `q8f16_0` and `q8f32_0` are not yet supported in the new quantization framework.”
3. [#736](https://github.com/mlc-ai/mlc-llm/pull/736) „for benchmark”: `q8f16_1` = `GroupQuantizationSpec(dtype="float16", mode="int8", sym=True, storage_nbit=32, group_size=32, transpose=False)` dla warstw liniowych, embeddingu i lm_head. Skala = max|w|/127 w f16, kod = clamp(round(w/s + 127), 0, 254) bez znaku, 4 kody na `uint32` w układzie NK; dekodowanie (((word >> 8·pos) & 0xFF) − 127) · s. Kernel decode-matmul rozpakowuje wagi do f16 w rejestrach i akumuluje w float. Aktywacje zostają w f16; iloczynów int8 × int8 nie ma.
4. [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) (2024-03-11) usunął stary flow razem z `mlc_llm/quantization/*`. Rejestr SLM nigdy nie dostał wpisu int8, choć `GroupQuantize` w HEAD przyjmuje `quantize_dtype` „int8”. W HEAD jedyne ścieżki 8-bit to int8 FasterTransformer ([T42](#t42-gemm-fastertransformer-z-wagami-int4-i-int8-oraz-fuzją-epilogu), tylko w kodzie, nie w rejestrze) i FP8 ([T47](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8), [T48](#t48-fp8-z-blokowymi-skalami-128--128-dla-deepseek-v3-qwen3-i-ministral-3)).

Interpretacja: `q8f16_1` ma tę samą siatkę wartości co Q8_0 w llama.cpp (kody −127…127 i skala f16 na 32 wagi). Inny jest układ: kody (`q_weight` [N, K/4]) i skale (`q_scale` [N, K/32]) leżą w osobnych tensorach, a nie w 34-bajtowych blokach.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Interpretacja: 8,5 bita zamiast 16 to ok. 1,9 raza mniej bajtów wag niż f16, ale tyle samo działań zmiennoprzecinkowych, bo brak iloczynów int8. `q8f32_0` był asymetryczny (min i skala), więc dekodowanie kosztowało dodatkowe odejmowanie. Żaden z formatów nie przeszedł do flow SLM; w HEAD MLC nie ma 8-bitowego formatu całkowitego. Na CPU stary flow kompilował bez harmonogramu (domyślne obniżenie TVM), a backend CPU z harmonogramem GEMV (od 2025-02) powstał już po usunięciu.

**Jak przenieść do innych silników.** Format 8-bit z grupą 32 i skalą f16 może dzielić kernel z formatem 4-bit: zmienia się tylko rozpakowanie słowa. Dekwantyzacja w rejestrach wewnątrz kafelka matmula nie potrzebuje bufora na zdekwantyzowaną macierz.

**Przydatność dla unpolar.** Częściowa. Q8_0 to jedyny dozwolony format, a `q8f16_1` ma jego budżet i siatkę wartości. W b12110 na iOS mnożenia ubatcha od 32 tokenów bierze backend BLAS, który dekwantyzuje całą macierz Q8_0 do F32 w buforze roboczym przed `cblas_sgemm` ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)); to pozycja „Accelerate scratch” 26,9 MB w ledgerze. Zasada `q8f16_1` usuwa ten bufor i zostawia aktywacje w F32. Karta O07 też usuwa bufor, ale kwantyzuje aktywacje do Q8_0 ([raport llama.cpp, T1](ggml-org--llama.cpp.md#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). MLC nie daje jednak nic do przeniesienia poza zasadą. Harmonogram istniał tylko dla GPU, a commity nie mają pomiarów. Pomiaru takiego kernela NEON wobec `cblas_sgemm` z Accelerate nie ma ani w MLC, ani w raporcie llama.cpp. Kroki:

1. Karta O12: w kopii b12110 dodać dla MUL_MAT z wagami Q8_0 i aktywacjami F32 (ubatch od 32 tokenów) kernel NEON, który rozpakowuje blok 32 kodów i skalę f16 do F32 w rejestrach i akumuluje w F32, zamiast oddawać mnożenie do ggml-blas. Wagi zostają zmapowane, bez repackingu.
2. Zmierzyć na iPhone Air trzy świeże procesy przy `n_ubatch` 64 i 128: ms na element, pik `phys_footprint` (oczekiwany spadek o bufor F32) i odczyty w granicy 0,01 od stockowego b12110, bo kolejność sumowania różni się od Accelerate.
3. Porównać z wariantem karty O07 (`GGML_BLAS=OFF`, iloczyny int8). Wariant `q8f16_1` ma sens, jeśli jest szybszy od O07 albo trzyma odczyty bliżej stockowego buildu.

### T42. GEMM FasterTransformer z wagami int4 i int8 oraz fuzją epilogu

![T42: GEMM FasterTransformer z wagami int4 i int8 oraz fuzją epilogu](mlc-ai--mlc-llm/t42.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`ac39027f8d15`](https://github.com/mlc-ai/mlc-llm/commit/ac39027f8d15741f598fb42bd17f8a0e03c40295) wprowadzenie `q4f16_ft` i `q8f16_ft` z offloadem przez CUTLASS BYOC, [`2fd1bf510c2c`](https://github.com/mlc-ai/mlc-llm/commit/2fd1bf510c2c5ec54bb8323b5166851cb9007885) rozszerzenie: warianty grupowe `*_ft_group`, [`791b09a1ccfa`](https://github.com/mlc-ai/mlc-llm/commit/791b09a1ccfadc169eea407d4dde11812d6807f9) port do SLM (`FTQuantize`), [`78f283cf6dc0`](https://github.com/mlc-ai/mlc-llm/commit/78f283cf6dc016b22837379cf0e216c5198493ce) fuzja epilogu, [`62af7c1591c2`](https://github.com/mlc-ai/mlc-llm/commit/62af7c1591c278931feede053f85fb3253ed821c) poprawka: lm_head przez GroupQuantize zamiast bez kwantyzacji, [`a2d9eea1b702`](https://github.com/mlc-ai/mlc-llm/commit/a2d9eea1b7025b8174ebb7913dcf878bd8d13f13) rozszerzenie na wszystkie modele SLM, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie wersji starego flow (w tym 8-bit) |
| PR | [#661](https://github.com/mlc-ai/mlc-llm/pull/661), [#1284](https://github.com/mlc-ai/mlc-llm/pull/1284), [#1480](https://github.com/mlc-ai/mlc-llm/pull/1480), [#1544](https://github.com/mlc-ai/mlc-llm/pull/1544), [#1774](https://github.com/mlc-ai/mlc-llm/pull/1774), [#1792](https://github.com/mlc-ai/mlc-llm/pull/1792), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: kernel CutlassFpAIntB działa tylko na CUDA, wagi przestawia pod architekturę SM (repacking), a w HEAD rejestr ma tylko 4-bitowy `q4f16_ft`, poniżej Q8_0 |

**Problem.** Na CUDA gotowe kernele FasterTransformer (FT) i TensorRT-LLM mnożą aktywacje fp16 przez wagi int4 lub int8. Żeby zastąpić nimi dekwantyzację i matmul z TIR ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)), wagi muszą mieć ich skalę i układ. Po GEMM-ie zostają też osobne kernele na bias, aktywację i residual.

**Mechanizm.**

1. [#661](https://github.com/mlc-ai/mlc-llm/pull/661): „a simple symmetric one where each column of `(K, N)` matrix is scaled by the corresponding element from a scale vector of shape `(N,)`”. int4 po dwa w int8, potem `cutlass.ft_preprocess_weight` przestawia wagi pod kernel, a `decode -> matmul` trafia do FT przez CUTLASS BYOC (offload wzorca grafu do biblioteki). [#1284](https://github.com/mlc-ai/mlc-llm/pull/1284) dodał skalę na grupę 64 wag.
2. [#1480](https://github.com/mlc-ai/mlc-llm/pull/1480): w SLM `Linear` woła `fastertransformer.gemm_fp16_int(x, w, scale, activation, m, n, k, group_size)`; embedding zostaje przy grupie 32, bez tensor parallelism.
3. [#1544](https://github.com/mlc-ai/mlc-llm/pull/1544): pass `FuseFTDequantizeEpilogue` zamienia `add(bias)` na `gemm_fp16_int_bias`, `silu`/`gelu`/`relu` na argument aktywacji, a `add`/`multiply` z residualem na `gemm_fp16_int_bias_residual`.
4. [#1774](https://github.com/mlc-ai/mlc-llm/pull/1774) odwrócił #1731, który zostawiał lm_head bez kwantyzacji („This led to performance degradation”): lm_head i macierze z N niepodzielnym przez 8 (int4) lub 4 (int8) idą przez `GroupQuantizeLinear`.

HEAD: `quantization/ft_quantization.py` (int8 w kodzie, w rejestrze tylko `q4f16_ft`), `op/ft_gemm.py` i pass epilogu. Flaga `faster_transformer` działa tylko na CUDA; w domyślnym O2 jest wyłączona, w O1 i O3 włączona. Interpretacja: CutlassFpAIntB zamienia int4 i int8 na f16 w rejestrach i liczy MMA fp16, więc int8 jest tu tylko formatem wag.

**Efekt.**

- PR #1774, RTX 4090, model nie podany, zmiana tylko dla lm_head: „Prefill: throughput: **950.792 --> 973.859 tok/s** total tokens: 7 tok”; „Decode: throughput: **214.372 --> 223.491 tok/s** total tokens: 256 tok”.
- Pomiaru FT wobec kernela TIR commity nie podają.

**Koszty i ograniczenia.** Tylko CUDA i TVM z CUTLASS, tylko f16, wagi dla jednej rodziny SM. Skala na kanał jest grubsza niż grupa 32. Bias nie da się wtopić po aktywacji.

**Jak przenieść do innych silników.** Fuzję epilogu robić passem grafu: dopasować bias, aktywację i residual za GEMM-em i przekazać je jako argumenty jednego wywołania kernela.

**Przydatność dla unpolar.** Brak. Kernel jest tylko na CUDA, a `ft_preprocess_weight` to repacking wag, którego unpolar nie dopuszcza. W HEAD zostało tylko int4, poniżej Q8_0; stare `q8f16_ft` miało skalę na kanał, a `q8f16_ft_group` na 64 wagi zamiast bloku 32, więc zmieniłyby odczyty. Fuzja epilogu nie ma odpowiednika na iOS: mnożenia ubatcha od 32 tokenów liczy `cblas_sgemm` z Accelerate, który epilogu nie przyjmuje.

### T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode

![T43: Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](mlc-ai--mlc-llm/t43.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`5b3fa3134d0a`](https://github.com/mlc-ai/mlc-llm/commit/5b3fa3134d0a6be8d4a3f50306d46847201e778d) wprowadzenie w starym flow dla `q0f16` i `q0f32`, [`cb7bd105fab5`](https://github.com/mlc-ai/mlc-llm/commit/cb7bd105fab53ae3e6971c018feb75d5f9483898) port do SLM: pass `CublasDispatch`, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie wersji starego flow, [`347222cfc158`](https://github.com/mlc-ai/mlc-llm/commit/347222cfc158e0a2cf28ac26e5de4f3e75d3778d) strojenie: wykluczenie funkcji z „batch” w nazwie, [`2bbbd52cde62`](https://github.com/mlc-ai/mlc-llm/commit/2bbbd52cde62aeed2d0a6f7975c5af81ba84da4a) poprawka: wykluczony tylko `decode` jednej sekwencji, [`3869fa1531fc`](https://github.com/mlc-ai/mlc-llm/commit/3869fa1531fc7b6edf30cb1b891fdabf3c10b62d) rozszerzenie: `BLASDispatch` z hipBLAS na ROCm, [`3fb97a7a732f`](https://github.com/mlc-ai/mlc-llm/commit/3fb97a7a732fee7041420a8830a74f06b825708b) rozszerzenie na `q0bf16` |
| PR | [#695](https://github.com/mlc-ai/mlc-llm/pull/695), [#1380](https://github.com/mlc-ai/mlc-llm/pull/1380), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#2315](https://github.com/mlc-ai/mlc-llm/pull/2315), [#2343](https://github.com/mlc-ai/mlc-llm/pull/2343), [#2830](https://github.com/mlc-ai/mlc-llm/pull/2830), [#3220](https://github.com/mlc-ai/mlc-llm/pull/3220) |
| unpolar | **brak**: dotyczy tylko CUDA i ROCm, a ten sam podział (BLAS dla wielu wierszy, własny kernel dla jednego) b12110 już ma: ggml-blas bierze MUL_MAT dopiero od 32 wierszy |

**Problem.** Na CUDA i ROCm producent dostarcza dostrojony GEMM (cuBLAS, hipBLAS). MLC może go użyć tylko dla wag, które biblioteka przyjmuje: nieskwantyzowanych (f16, bf16, f32) i FP8. Przy jednym wierszu (decode jednej sekwencji) mnożenie jest GEMV-em, dla którego MLC ma własny harmonogram ([T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)).

**Mechanizm.**

1. [#695](https://github.com/mlc-ai/mlc-llm/pull/695) (stary flow): przy targecie CUDA, TVM z `relax.ext.cublas` i kwantyzacji `q0f16` lub `q0f32` wzorce `cublas` dołączały do listy CUTLASS ([T44](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite)), a `FuseOpsByPattern` i `RunCodegen` zamieniały pasujące matmule na wywołania cuBLAS. Kod dodaje flagę `--no-cublas`, więc offload był domyślnie włączony.
2. [#1380](https://github.com/mlc-ai/mlc-llm/pull/1380): pass SLM `CublasDispatch` za flagą `cublas_gemm`.
3. [#2315](https://github.com/mlc-ai/mlc-llm/pull/2315), tytuł „Skip cublas dispatch for single batch”: `entry_functions` bez nazw zawierających „batch”. To wyłączyło cuBLAS we wszystkich funkcjach `batch_*` silnika serwującego, a zostawiło go w `prefill` i `decode` jednej sekwencji. Cztery dni później [#2343](https://github.com/mlc-ai/mlc-llm/pull/2343) zmienił filtr na `"batch" in name or "decode" not in name` z komentarzem „exclude single batch decode”.
4. [#2830](https://github.com/mlc-ai/mlc-llm/pull/2830): `BLASDispatch(target)` wybiera cuBLAS na `cuda`, hipBLAS na `rocm`, a na innym targecie rzuca wyjątek.

W HEAD `compiler_pass/blas_dispatch.py` działa w fazie 1, po `FuseDequantizeTranspose`. `compiler_flags.py` (`_cublas_gemm`) włącza go tylko na `cuda` i `rocm` i tylko dla `q0f16`, `q0bf16`, `q0f32` oraz nazw z `e4m3` lub `e5m2` ([T47](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8)); w domyślnym O2 flaga jest włączona. Matmule z dekwantyzacją int4 zostają w kernelu TIR ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Tylko wagi nieskwantyzowane i FP8 oraz zależność od biblioteki producenta. Granica między BLAS a GEMV wynika z nazwy funkcji, a nie z liczby wierszy w czasie działania; pierwszy filtr przez cztery dni wyłączał cuBLAS w całym batchowanym serwowaniu. Interpretacja: powodu #2315 PR nie podaje; najpewniej cuBLAS przegrywał z harmonogramem GEMV przy jednym wierszu.

**Jak przenieść do innych silników.** BLAS producenta dla mnożeń z wieloma wierszami, własny GEMV dla jednego; granicę lepiej wyznaczać progiem liczby wierszy w czasie działania niż nazwą funkcji.

**Przydatność dla unpolar.** Brak. cuBLAS i hipBLAS nie działają na urządzeniach Apple. Podział jest już w b12110: `ggml_backend_blas_device_supports_op` przyjmuje MUL_MAT, gdy `ne0`, `ne1` i `ne10` ≥ 32 ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)), więc jednowierszowy LM head zostaje na CPU. Różnica jest gdzie indziej: MLC nie wysyła do BLAS-u wag skwantyzowanych, a ggml-blas przyjmuje Q8_0 i dekwantyzuje całą macierz do F32 („Accelerate scratch” 26,9 MB). To argument karty O07, opisany w [T41](#t41-formaty-8-bit-q8f16_1-i-q8f32-z-dekwantyzacją-w-rejestrach-później-usunięte) i w raporcie llama.cpp; MLC nie dokłada do niego pomiaru.

### T44. Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite

![T44: Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite](mlc-ai--mlc-llm/t44.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`41172de16d62`](https://github.com/mlc-ai/mlc-llm/commit/41172de16d62a396a190fbe359d380d1e69ff765) wprowadzenie: `rewrite_attention` i offload LayerNorm/RMSNorm, [`8f5e4a2c19e1`](https://github.com/mlc-ai/mlc-llm/commit/8f5e4a2c19e146607515e1c33348e27939f56c7f) strojenie: domyślnie włączone, [`6a970d63a0d6`](https://github.com/mlc-ai/mlc-llm/commit/6a970d63a0d6215d9674ba81eb7b97b53b433878) poprawka: SM z `compute_version` zamiast stałego 80, [`1c82625dfe48`](https://github.com/mlc-ai/mlc-llm/commit/1c82625dfe48e8f0078459c809f3572ba825ef28) rozszerzenie: MQA/GQA do Flash Attention, [`b1905787d372`](https://github.com/mlc-ai/mlc-llm/commit/b1905787d37261f4f35384b89d1f0d6b9492e8ec) poprawka: zwykły rewrite także po MQA, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie ze starym flow |
| PR | [#651](https://github.com/mlc-ai/mlc-llm/pull/651), [#660](https://github.com/mlc-ai/mlc-llm/pull/660), [#664](https://github.com/mlc-ai/mlc-llm/pull/664), [#990](https://github.com/mlc-ai/mlc-llm/pull/990), [#1138](https://github.com/mlc-ai/mlc-llm/pull/1138), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: kernele CUTLASS i Flash Attention działają tylko na CUDA, a mechanizm zniknął z HEAD razem ze starym flow w 2024-03 |

**Problem.** W starym flow (jedna sekwencja, batch 1) attention była zwykłym podgrafem Relax: permutacje, matmul, skalowanie, maska, softmax i drugi matmul, liczonym kernelami z TIR; normalizacje też. TVM miał gotowe kernele CUTLASS dla attention i norm, ale kompilator musiał rozpoznać ten podgraf w modelu.

**Mechanizm.**

1. [#651](https://github.com/mlc-ai/mlc-llm/pull/651): `mlc_llm/transform/rewrite_attention.py` dopasowuje w funkcjach `prefill` i `decode` łańcuch permute(Q), permute(K)ᵀ → matmul → divide(const) → maximum(const) → minimum(maska) → astype → softmax → astype → matmul(V) → permute i zamienia go na `R.nn.attention(Q, K, V, causal_mask="BottomRight")`. W `mod_transform_before_build`, tylko dla `target_kind == "cuda"` i TVM z `relax.ext.cutlass`, `FuseOpsByPattern` z wzorcami `cutlass.attention`, `cutlass.layer_norm`, `cutlass.rms_norm`, potem `annotate_workspace`, `AllocateWorkspace` i `RunCodegen({"cutlass": {"sm": 80, ...}})`.
2. [#660](https://github.com/mlc-ai/mlc-llm/pull/660): „Use cutlass unless user explicitly told the compiler not to” (`--no-cutlass-attn`, `--no-cutlass-norm`). [#664](https://github.com/mlc-ai/mlc-llm/pull/664): SM z `tvm.cuda(0).compute_version` (dla 8.x zawsze 80).
3. [#990](https://github.com/mlc-ai/mlc-llm/pull/990): `--use-flash-attn-mqa` dopasowuje `permute(repeat(K))`, więc kernel dostaje K i V tylko z h_kv głowami ([T59](#t59-kv-cache-liczony-z-głów-kv-gqa-mqa-i-prealokowany-na-pełną-długość)). Wymagał upstreamowego TVM, bo submoduł `mlc-ai/relax` „doesn't support flash attention at all”; domyślnie wyłączony. [#1138](https://github.com/mlc-ai/mlc-llm/pull/1138) naprawił błąd, w którym ta flaga wyłączała CUTLASS attention w modelach bez MQA.

HEAD: usunięte. Flow SLM nie przejął flag `cutlass_attn` i `cutlass_norm`, a attention na CUDA przeszła do FlashInfer ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)). Dzisiejsza flaga `cutlass` włącza tylko externy group GEMM i FP8 GEMM ([T49](#t49-moe-grupowanie-tokenów-po-ekspertach-i-grouped-gemm), [T47](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8)).

**Efekt.**

- PR #651 (RTX 4080, Vicuna 7B): „attention offload brings 12-15 tok / s improvement, and RMS norm offload adds another 4-5 tok / sec.”

**Koszty i ograniczenia.** Wzorzec zadziała tylko na dokładnie tym łańcuchu operacji (maska przez maximum i minimum, rzutowania), więc inna definicja modelu go omija bez ostrzeżenia. Build wymaga TVM z CUTLASS, a kod kernela jest generowany pod jedną wersję SM. Flagi wchodziły ze sobą w konflikt (#1138).

**Jak przenieść do innych silników.** Dopasowanie wzorca w grafie i zamiana go na jeden op biblioteczny wymaga testu, który sprawdza, że wzorzec nadal się dopasowuje po zmianie definicji modelu. Bez tego regresja wydajności jest cicha.

**Przydatność dla unpolar.** Brak. CUTLASS i Flash Attention to kernele CUDA, a w HEAD mechanizmu nie ma. Model unpolar ma attention tylko w 6 z 24 warstw. Na CPU ggml jedyną fuzją jest RMSNorm + MUL; fuzję normalizacji z dodawaniem residuala w przenośnej postaci opisuje [T16](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu).

### T45. Import gotowych checkpointów int4: AutoGPTQ i AWQ z zero-pointami

![T45: Import gotowych checkpointów int4: AutoGPTQ i AWQ z zero-pointami](mlc-ai--mlc-llm/t45.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`95e8139103f2`](https://github.com/mlc-ai/mlc-llm/commit/95e8139103f2e3ef0ebf035cbd83f6fcfbfddcc5) wprowadzenie `autogptq_llama_q4f16_0` w starym flow, [`5fe6344948e0`](https://github.com/mlc-ai/mlc-llm/commit/5fe6344948e0f6409f920043b1636ad3163f65b0) strojenie: refaktor AutoGPTQ, wariant na kanał i scalone matmule, [`4042626997c4`](https://github.com/mlc-ai/mlc-llm/commit/4042626997c44c486f550b611d8bb904a637e7e3) wprowadzenie w SLM: `AWQQuantize` dla wag llm-awq, [`45bf1c5f7344`](https://github.com/mlc-ai/mlc-llm/commit/45bf1c5f7344e6a6ac373ab71fe64d67acf781c1) rozszerzenie: `--source-format awq` od konwersji do uruchomienia, [`26d348aa7243`](https://github.com/mlc-ai/mlc-llm/commit/26d348aa72431d009f27150438097a90ee940ec7) zastąpienie formatu GEMV formatem AutoAWQ GEMM, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie AutoGPTQ ze starym flow |
| PR | [#506](https://github.com/mlc-ai/mlc-llm/pull/506), [#694](https://github.com/mlc-ai/mlc-llm/pull/694), [#1114](https://github.com/mlc-ai/mlc-llm/pull/1114), [#1229](https://github.com/mlc-ai/mlc-llm/pull/1229), [#1362](https://github.com/mlc-ai/mlc-llm/pull/1362), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: to formaty int4 (ok. 4,16 bita na wagę w `q4f16_autoawq`), poniżej Q8_0, z kalibracją wykonaną poza silnikiem, a unpolar dopuszcza tylko Q8_0 |

**Problem.** Symetryczna kwantyzacja MLC ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)) bierze skalę z max|w| bez kalibracji. AutoGPTQ i AWQ kalibrują wagi na danych i publikują gotowe checkpointy int4 z własnymi skalami i zero-pointami. Żeby z nich korzystać, silnik musi przyjąć ich układ i asymetryczną dekwantyzację.

**Mechanizm.**

1. [#506](https://github.com/mlc-ai/mlc-llm/pull/506) (stary flow, ParamManager): `autogptq_llama_q4f16_0` wczytuje `qweight`, `qzeros`, `scales` i `g_idx` z auto_gptq. Dekodowanie `(q - (z+1)) * scale` z indeksem grupy przez `g_idx` (act-order). [#694](https://github.com/mlc-ai/mlc-llm/pull/694) sam uruchamia kwantyzację AutoGPTQ, dodaje `autogptq_llama_q4f16_1` (grupa −1, czyli na kanał) obok grupy 128 i włącza `combine_matmul=True` (scalone QKV i gate/up, [T17](#t17-połączone-projekcje-qkv-oraz-gateup-w-jeden-matmul)).
2. [#1114](https://github.com/mlc-ai/mlc-llm/pull/1114) (SLM): `AWQQuantize` i loader wag llm-awq INT4-GEMV; q, k, v oraz gate i up są łączone przy wczytaniu. [#1229](https://github.com/mlc-ai/mlc-llm/pull/1229) dał ścieżkę `--source-format awq` i zmienił nazwę opu TE `decode` na `dequantize`, który dopasowuje `FuseDequantizeMatmulEwise`.
3. [#1362](https://github.com/mlc-ai/mlc-llm/pull/1362) zastąpił format GEMV formatem AutoAWQ INT4-GEMM (`q4f16_awq` → `q4f16_autoawq`).

W HEAD (`quantization/awq_quantization.py`) `q4f16_autoawq` to int4, grupa 128, słowa `uint32`, skale f16 i zero-pointy int4 pakowane jak wagi. Wagi leżą w układzie KN [K, N/8] w kolejności półbajtów AutoAWQ. `dequantize` rozpakowuje wagi i zera, transponuje do [N, K] i liczy (q − z) · s, a dalej działa ta sama fuzja z matmulem co w [T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator). lm_head i bramka MoE nie są kwantyzowane. Format przyjmuje tylko wagi już skwantyzowane (brak `quantize_weight`); `supports_awq=True` ma w `model.py` sześć wpisów (llama, mixtral, llava, eagle, olmo, nemotron). AutoGPTQ zniknął ze starym flow.

**Efekt.** Commity i PR nie podają pomiarów. [#694](https://github.com/mlc-ai/mlc-llm/pull/694) mówi tylko o koszcie konwersji: „the first run may take around 10 min for AutoGPTQ quantization computation”.

**Koszty i ograniczenia.** Zero-pointy kosztują dodatkowe odejmowanie na wagę. `g_idx` w starym AutoGPTQ rozbijał ciągły dostęp do skal. Jakość pochodzi z zewnętrznej kalibracji, a szybkość jest taka jak w kernelach klasy q4f16. Interpretacja: przy grupie 128 skale i zera dodają ok. 0,16 bita na wagę (4 + 16/128 + 4/128 ≈ 4,16), mniej niż 0,5 bita skal w `q4f16_1` z grupą 32 (4,5).

**Jak przenieść do innych silników.** Loader, który przepisuje cudzy układ (kolejność półbajtów, KN, zera) na wejście istniejącego kernela dekwantyzacji, wystarcza, żeby uruchomić checkpointy AWQ bez nowego kernela.

**Przydatność dla unpolar.** Brak. Oba formaty są 4-bitowe, a unpolar dopuszcza tylko Q8_0 (8,5 bita na wagę) i pochodne modelu basal (przycięty słownik, destylowany student). Interpretacja: zysk to mniejszy plik i mniej bajtów na mnożenie, a nie szybsza arytmetyka; commity nie mierzą nic, co uzasadniałoby zmianę reguły.

### T46. Skwantyzowana wspólna tablica embeddingu jako lm_head i format q4f16_2

![T46: Skwantyzowana wspólna tablica embeddingu jako lm_head i format q4f16_2](mlc-ai--mlc-llm/t46.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`0fb027f78b4f`](https://github.com/mlc-ai/mlc-llm/commit/0fb027f78b4f138c54988381e734e8263e300a99) pierwszy `q4f16_2` w starym flow (RWKV, embedding i head w f16), [`bb08a98c63c9`](https://github.com/mlc-ai/mlc-llm/commit/bb08a98c63c9a2a2d7d481ee2e6c4202ddc6162f) flagi `quantize_embedding` i `quantize_final_fc` oraz `q4f16_2` w SLM, [`62af7c1591c2`](https://github.com/mlc-ai/mlc-llm/commit/62af7c1591c278931feede053f85fb3253ed821c) poprawka: lm_head w ścieżce FT kwantyzowany grupowo, [`5584cac6cbd8`](https://github.com/mlc-ai/mlc-llm/commit/5584cac6cbd865a89bc83835f180afc260c26d27) rozszerzenie: wspólna tablica Gemmy kwantyzowana i używana jako lm_head |
| PR | [#615](https://github.com/mlc-ai/mlc-llm/pull/615), [#1747](https://github.com/mlc-ai/mlc-llm/pull/1747), [#1774](https://github.com/mlc-ai/mlc-llm/pull/1774), [#1807](https://github.com/mlc-ai/mlc-llm/pull/1807) |
| unpolar | **brak**: llama.cpp już czyta jedną zmapowaną tablicę Q8_0 (`token_embd`, tied) i dla embeddingu, i dla LM head; zysk MLC bierze się z 4 bitów, poniżej Q8_0, a „vocabulary” 14,7 MB w ledgerze to struktury tokenizera, nie ta tablica |

**Problem.** Tablica słownika (vocab × hidden) jest jedną z największych macierzy modelu. Przy wspólnych wagach (tied embeddings) ta sama tablica służy do wyboru wierszy na wejściu i do LM head na wyjściu, więc silnik musi ją skwantyzować raz dla obu ról albo zostawić obie w f16. Osobny lm_head może mieć własną precyzję.

**Mechanizm.**

1. [#615](https://github.com/mlc-ai/mlc-llm/pull/615) (stary flow): „Enable `q4f16_2` quantization for RWKV”: int4 symetryczny, grupa 32 dla warstw liniowych, `embedding_table` i `final_fc_weight` jako `NoQuantizationSpec("float16")`.
2. [#1747](https://github.com/mlc-ai/mlc-llm/pull/1747): w SLM `GroupQuantize` dostaje flagi `quantize_embedding` i `quantize_final_fc` (domyślnie `True`); `q4f16_2` ma obie `False`, „useful for some models (like RWKV)”.
3. [#1807](https://github.com/mlc-ai/mlc-llm/pull/1807): Gemma kwantyzuje wspólną tablicę („which is also shared by the lm_head layer”). Wcześniej `gemma_quantization.py` wyłączał to z komentarzem „Gemma shares the embedding and lm_head weight”.

W HEAD `nn.Embedding` zamienia się w `GroupQuantizeEmbedding` (`q_weight` [V, D·b/32], `q_scale` [V, D/g]). `forward` to `dequantize` + `take`, a `FuseDequantizeTake` wtapia dekwantyzację w `take`, więc dekodowane są tylko wybrane wiersze. `lm_head_forward` dekwantyzuje tablicę, transponuje ją i liczy `matmul(..., out_dtype="float32")`. Np. `qwen35_model.py` przy `tie_word_embeddings` woła `embed_tokens.lm_head_forward`. Osobny lm_head (`is_final_fc`: nazwy `head`, `lm_head`, `lm_head.linear`, `embed_out`) jest kwantyzowany, chyba że `quantize_final_fc=False`. Ścieżka FT bierze dla lm_head `GroupQuantizeLinear` ([T42](#t42-gemm-fastertransformer-z-wagami-int4-i-int8-oraz-fuzją-epilogu)).

**Efekt.** Commity i PR nie podają pomiarów. Pośrednio: PR #1774 (RTX 4090) zmierzył skutek kwantyzacji lm_head w ścieżce FT, opisany w [T42](#t42-gemm-fastertransformer-z-wagami-int4-i-int8-oraz-fuzją-epilogu).

**Koszty i ograniczenia.** Interpretacja: presety Gemmy w #1807 mają słownik 256 000 i hidden 2048 albo 3072. Przy 2048 tablica f16 to 256 000 × 2048 × 2 B ≈ 1,05 GB, a przy 4,5 bita na wagę ok. 0,29 GB. Kosztem jest precyzja logitów: `q4f16_2` istnieje właśnie po to, żeby zostawić embedding i LM head w f16.

**Jak przenieść do innych silników.** Jedna skwantyzowana tablica dla obu ról, z dekwantyzacją tylko wybranych wierszy przy embeddingu i z fuzją dekwantyzacji z matmulem przy LM head. Precyzję obu ról warto ustawiać osobną flagą.

**Przydatność dla unpolar.** Brak. llama.cpp robi to już samo z siebie: `pico-t` ma tied embeddings, więc LM head i embedding czytają tę samą zmapowaną macierz `token_embd` w Q8_0. Interpretacja: to 40 000 × 1 024 × 1,0625 B = 43,52 MB stron pliku, które ledger liczy w pozycji „mapped weights” 1,0 MB. `get_rows` dekwantyzuje tylko wybrane wiersze, jak `FuseDequantizeTake`, a LM head na jednym wierszu idzie iloczynami Q8_0 × Q8_0 ([raport llama.cpp, T1](ggml-org--llama.cpp.md#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). Oszczędność MLC wymaga 4 bitów, czyli łamie regułę Q8_0, a `q4f16_2` idzie w przeciwną stronę (f16 w LM head) i zmieniłby odczyty wobec stockowego b12110. Interpretacja (jak w raporcie MNN, T24): pozycja „vocabulary” 14,7 MB to struktury tokenizera `llama_vocab`, nie tablica embeddingu, więc ta technika jej nie dotyczy.

### T47. FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8

![T47: FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8](mlc-ai--mlc-llm/t47.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`7f1aacc01d75`](https://github.com/mlc-ai/mlc-llm/commit/7f1aacc01d75b7f1c44980d5a9e91364dff44154) wprowadzenie `PerTensorQuantize` i `e5m2_e5m2_f16`, [`e9a4a0bf719a`](https://github.com/mlc-ai/mlc-llm/commit/e9a4a0bf719a7c4fd42b438cf9e159a1e8d72590) tryb e4m3 i natywne przechowywanie fp8, [`7d3f34e686ee`](https://github.com/mlc-ai/mlc-llm/commit/7d3f34e686ee64ffd207595043656ff88360d51f) revert, [`9216467cda60`](https://github.com/mlc-ai/mlc-llm/commit/9216467cda604978c702ef336eb46f0e1afaf82b) ponowne wprowadzenie, [`249b9452bbba`](https://github.com/mlc-ai/mlc-llm/commit/249b9452bbbae3e120bff668c73b806b15f1339b) kalibracja skal aktywacji, [`64e33c5997d8`](https://github.com/mlc-ai/mlc-llm/commit/64e33c5997d8c820865ef5f6c5981750df51ea5d) strojenie: skale f32 pod wzorzec skalowania cuBLAS, [`d89016c43d38`](https://github.com/mlc-ai/mlc-llm/commit/d89016c43d38a53157234274bfd2a2b7efec8193) rozszerzenie: GEMM FP8 z CUTLASS na sm_90a |
| PR | [#2079](https://github.com/mlc-ai/mlc-llm/pull/2079), [#2154](https://github.com/mlc-ai/mlc-llm/pull/2154), [#2158](https://github.com/mlc-ai/mlc-llm/pull/2158), [#2161](https://github.com/mlc-ai/mlc-llm/pull/2161), [#2454](https://github.com/mlc-ai/mlc-llm/pull/2454), [#2505](https://github.com/mlc-ai/mlc-llm/pull/2505), [#2936](https://github.com/mlc-ai/mlc-llm/pull/2936) |
| unpolar | **brak**: iloczyny fp8 × fp8 liczy tylko cuBLAS albo CUTLASS na CUDA, a format e4m3 z jedną skalą na tensor i kwantyzacją aktywacji to inny format niż Q8_0, którego reguła unpolar nie dopuszcza |

**Problem.** Wagi 4-bit z dekwantyzacją w rejestrach ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)) zmniejszają ruch pamięci, ale liczą w f16. Na GPU z instrukcjami FP8 (w MLC: CUTLASS na sm_90a i sm_100a, cuBLAS) można mnożyć w fp8 i wagi, i aktywacje (W8A8). Aktywacje trzeba wtedy przeskalować do zakresu fp8, a skalę znać przed uruchomieniem.

**Mechanizm.**

1. [#2079](https://github.com/mlc-ai/mlc-llm/pull/2079): `PerTensorQuantize`, `e5m2_e5m2_f16` „quantizes both weight and activation”, fp8 pakowane po 4 w `uint32`; eksperci MoE przez grouped GEMM fp8 ([T49](#t49-moe-grupowanie-tokenów-po-ekspertach-i-grouped-gemm)); „Calibration is not supported in this PR”.
2. [#2154](https://github.com/mlc-ai/mlc-llm/pull/2154): tryb e4m3 i przechowywanie wag jako fp8, co „avoids logical shifts during dequantization”. [#2158](https://github.com/mlc-ai/mlc-llm/pull/2158) wycofał go dzień później, [#2161](https://github.com/mlc-ai/mlc-llm/pull/2161) przywrócił: „previous CI error was due to latest relax package not being used in CI”.
3. [#2454](https://github.com/mlc-ai/mlc-llm/pull/2454): kalibracja. Build `e4m3_e4m3_f16_max_calibrate` uruchamia próbki z datasetu przez `AsyncMLCEngine`; extern `mlc_llm.calibration_observer` trzyma bieżące maksimum skali aktywacji na tensor (z all-reduce max między shardami TP), a `mlc_llm calibrate` wpisuje `q_calibration_scale` do wag.
4. [#2505](https://github.com/mlc-ai/mlc-llm/pull/2505): skale f32 i matmul fp8 × fp8 z wyjściem f32, potem mnożenie przez `x_scale · w_scale`: „It allows offloading to the matmul scaling pattern in cublas”.
5. [#2936](https://github.com/mlc-ai/mlc-llm/pull/2936): `cutlass.gemm_e4m3_e4m3_fp16` z workspace 4 MiB dla sm_90a przy M ≠ 1, „for better performance over cuBLAS”.

W HEAD `e4m3_e4m3_f16`: wagi `float8_e4m3fn`, jedna skala f32 na tensor = max(max|w|/448, 1/(448·512)) (minimum „taken from TRT-LLM”), jedna statyczna skala aktywacji f32 na tensor z kalibracji; embedding i lm_head bez kwantyzacji. Forward: x / skala → fp8, matmul z wyjściem f32, · skala → f16. Batch > 1 idzie do CUTLASS, gdy flaga `cutlass` jest włączona, inaczej `BLASDispatch` oddaje matmul do cuBLAS ([T43](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode)). Bez kalibracji albo przy pakowanym przechowywaniu waga jest dekwantyzowana do f16. `e5m2_e5m2_f16` nie ma skal.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Jedna skala na tensor jest gruba; Interpretacja: jedna wartość odstająca ustala skalę całej macierzy. Statyczne skale aktywacji wymagają osobnego buildu kalibracyjnego i przebiegu na danych. e5m2 bez skali traci precyzję. Commity opisują tylko CUDA (i ROCm przez hipBLAS); inne targety wymagałyby generowania kodu fp8.

**Jak przenieść do innych silników.** Kalibrację statyczną robi zwykły silnik z obserwatorem maksimum w miejscu kwantyzacji aktywacji, a wynik trafia do wag jako dodatkowy parametr. Skale f32 poza GEMM-em pozwalają oddać mnożenie bibliotece ze skalowaniem wyjścia.

**Przydatność dla unpolar.** Brak. Iloczyny fp8 × fp8 liczą tu tylko cuBLAS i CUTLASS na GPU NVIDIA. Wagi e4m3 z jedną skalą na tensor to inny format niż Q8_0 (MODEL-04), a kwantyzacja aktywacji do fp8 przesunęłaby odczyty wobec stockowego b12110, w którym prefill na iOS liczy aktywacje w F32.

### T48. FP8 z blokowymi skalami 128 × 128 dla DeepSeek-v3, Qwen3 i Ministral 3

![T48: FP8 z blokowymi skalami 128 × 128 dla DeepSeek-v3, Qwen3 i Ministral 3](mlc-ai--mlc-llm/t48.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`1434760b7461`](https://github.com/mlc-ai/mlc-llm/commit/1434760b7461ff7babbc01a71221e7bf1c7005de) wprowadzenie `BlockScaleQuantize` z DeepSeek-v3 (Triton i CUTLASS), [`fd8e84aecd7d`](https://github.com/mlc-ai/mlc-llm/commit/fd8e84aecd7d39e29fb422e76cbcbd8803489944) port na Qwen3 i Qwen3-MoE, [`10996d8bc014`](https://github.com/mlc-ai/mlc-llm/commit/10996d8bc014de66bf39aed7b63392cd2cd59772) rozszerzenie na Blackwell (sm_100a) i GEMV dla M = 1, [`6eba7b23f784`](https://github.com/mlc-ai/mlc-llm/commit/6eba7b23f78420607dbd55fc47c19d5bc8309b26) przypadkowy merge: kwantyzator blokowy ze skalą aktywacji, [`0f7b7631c50b`](https://github.com/mlc-ai/mlc-llm/commit/0f7b7631c50bfcc1484127102d015389f747f4a7) przypadkowy merge: poprawka nazwy skali aktywacji, [`e26907727bdd`](https://github.com/mlc-ai/mlc-llm/commit/e26907727bdd4dd3162f2661eeaf64a5efd8dd86) revert obu, [`af1020e486f2`](https://github.com/mlc-ai/mlc-llm/commit/af1020e486f271c142b64eec973113c290029421) rozszerzenie: statyczne skale aktywacji (Ministral 3) |
| PR | [#3192](https://github.com/mlc-ai/mlc-llm/pull/3192), [#3219](https://github.com/mlc-ai/mlc-llm/pull/3219), [#3260](https://github.com/mlc-ai/mlc-llm/pull/3260), brak numeru PR (`6eba7b23f784`), brak numeru PR (`0f7b7631c50b`), [#3402](https://github.com/mlc-ai/mlc-llm/pull/3402), [#3409](https://github.com/mlc-ai/mlc-llm/pull/3409) |
| unpolar | **brak**: tylko CUDA (Triton, CUTLASS sm_90a i sm_100a), wagi e4m3 z gotowych checkpointów FP8 i aktywacje kwantyzowane do fp8, czyli inny format niż Q8_0 |

**Problem.** DeepSeek-v3, a potem Qwen3 i Ministral 3 publikują checkpointy FP8 ze skalą na blok 128 × 128 wag, a nie na cały tensor jak w [T47](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8). Silnik musi je wczytać bez ponownej kwantyzacji i mnożyć z aktywacjami w fp8 ze skalami tej samej ziarnistości.

**Mechanizm.**

1. [#3192](https://github.com/mlc-ai/mlc-llm/pull/3192): `BlockScaleQuantize` (`fp8_e4m3fn_bf16_block_scale`) wczytuje wagi e4m3 i `weight_scale_inv` f32 na blok 128 × 128. Aktywacje są kwantyzowane dynamicznie przez `rowwise_group_quant_fp8`: skala f32 = max|x|/448 na token i 128 kanałów. GEMM idzie przez Tritonowy `w8a8_block_fp8_matmul` („Some blockwise scale matmul kernels are adapted from SGLang project”), wkompilowany przez nowy pass `DispatchTritonKernel`, albo przez blokowy GEMM z CUTLASS (sm_90a, wymiary podzielne przez 128). MoE używa Tritonowego grouped GEMM, a wagi MLA po absorpcji ([T32](#t32-mla-w-deepseek-absorpcja-wag-skompresowany-kv-i-osobne-ścieżki-prefill-i-decode)) bmm z CUTLASS.
2. [#3219](https://github.com/mlc-ai/mlc-llm/pull/3219): loadery i modele Qwen3 oraz Qwen3-MoE.
3. [#3260](https://github.com/mlc-ai/mlc-llm/pull/3260): CUTLASS dla sm_100a i grouped GEMM blokowy dla MoE; dla M = 1 GEMV z TIR `dequantize_float8_groupwise_scaled_gemv`, który dekwantyzuje fp8 do float. `AttachSequenceLengthPaddingFactor` dopełnia liczbę tokenów do wielokrotności 4 na sm_100a (tokenem 0 w `cpp/serve/model.cc`).
4. [#3409](https://github.com/mlc-ai/mlc-llm/pull/3409): `fp8_e4m3fn_bf16_block_scale_static_activation` ze statyczną skalą f32 na 128 kanałów wejścia; loader rozszerza skale per tensor z checkpointu do kształtu blokowego.

Wagi są zawsze wczytywane już skwantyzowane; MLC ich nie kwantyzuje. Model ma dtype bf16. Dwa commity z 2025-12 z podobnym kodem cofnął [#3402](https://github.com/mlc-ai/mlc-llm/pull/3402) („Revert accidental merge”); statyczne skale weszły dopiero w #3409.

**Efekt.** Commity i PR nie podają pomiarów. PR #3409 zaznacza: „Instruct variant (block scale quantization) is buggy and will require additional changes for CUDA deployment”.

**Koszty i ograniczenia.** Interpretacja: jedna skala f32 na 16 384 wagi to ok. 8,002 bita na wagę. Triton jest zależnością buildu. Dopełnienie do 4 tokenów marnuje do 3 tokenów na prefill na sm_100a. Ścieżka jest tylko dla CUDA: `DispatchTritonKernel` zwraca moduł bez zmian na innym targecie.

**Jak przenieść do innych silników.** Skala blokowa 128 × 128 dla wag i 1 × 128 dla aktywacji pozwala nałożyć skale wewnątrz kafelka GEMM-a, bez osobnej dekwantyzacji; dla M = 1 prostsza jest dekwantyzacja w GEMV.

**Przydatność dla unpolar.** Brak. Kernele są tylko na CUDA. Format e4m3 z blokami 128 × 128 to inny format niż Q8_0 (MODEL-04), a dynamiczna kwantyzacja aktywacji do fp8 przesunęłaby odczyty wobec stockowego b12110.

### T49. MoE: grupowanie tokenów po ekspertach i grouped GEMM

![T49: MoE: grupowanie tokenów po ekspertach i grouped GEMM](mlc-ai--mlc-llm/t49.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`e32c6c9bd811`](https://github.com/mlc-ai/mlc-llm/commit/e32c6c9bd8112d7b355a04ef6c12f45cf3e4777e) wprowadzenie: Mixtral, `moe_misc.py` i `moe_matmul.py` w TIR, [`9ddffd65851e`](https://github.com/mlc-ai/mlc-llm/commit/9ddffd65851ec206ebb84988b5d4d264eb7e564e) rozszerzenie: MoE GEMM z FasterTransformer, [`c74f176a5eeb`](https://github.com/mlc-ai/mlc-llm/commit/c74f176a5eeb07758e2cac115aa0ddbc6917986d) rozszerzenie: group GEMM z CUTLASS na sm_90a, [`7f1aacc01d75`](https://github.com/mlc-ai/mlc-llm/commit/7f1aacc01d75b7f1c44980d5a9e91364dff44154) rozszerzenie: eksperci FP8, [`1434760b7461`](https://github.com/mlc-ai/mlc-llm/commit/1434760b7461ff7babbc01a71221e7bf1c7005de) rozszerzenie: Tritonowy grouped GEMM z blokowymi skalami FP8, [`10996d8bc014`](https://github.com/mlc-ai/mlc-llm/commit/10996d8bc014de66bf39aed7b63392cd2cd59772) rozszerzenie: grouped GEMM z CUTLASS dla blokowego FP8 i bf16 |
| PR | [#1529](https://github.com/mlc-ai/mlc-llm/pull/1529), [#1697](https://github.com/mlc-ai/mlc-llm/pull/1697), [#1988](https://github.com/mlc-ai/mlc-llm/pull/1988), [#2079](https://github.com/mlc-ai/mlc-llm/pull/2079), [#3192](https://github.com/mlc-ai/mlc-llm/pull/3192), [#3260](https://github.com/mlc-ai/mlc-llm/pull/3260) |
| unpolar | **brak**: model unpolar nie ma ekspertów (Qwen3.5 w MLC ma jeden gęsty `Qwen35MLP` na warstwę), więc nie ma czego grupować |

**Problem.** W warstwie MoE każdy token idzie do k z E ekspertów. Liczenie każdego eksperta na wszystkich tokenach marnuje pracę, a pętla po ekspertach z osobnymi GEMM-ami daje wiele małych kerneli. Przy decode jednego tokenu wystarczy przeczytać wagi k aktywnych ekspertów.

**Mechanizm.**

1. [#1529](https://github.com/mlc-ai/mlc-llm/pull/1529) wprowadził kernele TIR według MegaBlocks („transpose indices” i „blocked-CSR-COO”). Eksperci jednego rodzaju leżą w tensorze (Ne, N, K), kwantyzowanym grupowo wzdłuż K.
2. Decode (`indptr.ndim == 2`, jeden token): `moe_matmul.gemv` albo `dequantize_gemv` wiąże k aktywnych ekspertów z `blockIdx.y`, więc czyta tylko ich wagi.
3. Prefill i batch: `moe_cumsum` po masce one-hot ekspertów, `get_indices` (indeksy tokenów i odwrotne), `get_indptr` (zakresy wierszy na eksperta, CSR), `take` układa tokeny ciągle po ekspertach. `group_gemm` w HEAD to trwałe bloki wątków (`CTA_COUNT` 1024), z których każdy przechodzi po numerach kafelków 8 × 128 przez granice ekspertów według `indptr`, z kafelkami X i W w pamięci shared. Potem `scatter_output`, mnożenie przez wagi routingu i `moe_sum`.
4. [#1697](https://github.com/mlc-ai/mlc-llm/pull/1697) i [#1988](https://github.com/mlc-ai/mlc-llm/pull/1988): dla ekspertów w fp16 extern `fastertransformer.moe_gemm_fp16_fp16` albo `cutlass.group_gemm_fp16_sm90` (workspace 4 MB). W HEAD `nn/expert.py` wybiera CUTLASS (f16 i bf16, sm_90a i sm_100a), potem FT, potem TIR `group_gemm`; jeden token zawsze idzie przez TIR `gemv`.
5. FP8: grouped GEMM fp8 z CUTLASS ([#2079](https://github.com/mlc-ai/mlc-llm/pull/2079)), Tritonowy grouped GEMM z blokowymi skalami ([#3192](https://github.com/mlc-ai/mlc-llm/pull/3192)) i CUTLASS dla nich ([#3260](https://github.com/mlc-ai/mlc-llm/pull/3260)), zob. [T47](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8) i [T48](#t48-fp8-z-blokowymi-skalami-128--128-dla-deepseek-v3-qwen3-i-ministral-3).

Router (`is_moe_gate`: nazwa kończy się na „gate”, out_features ≤ 256) nigdy nie jest kwantyzowany. Wybór top-k opisuje [T50](#t50-bramka-moe-top-k-i-softmax-w-jednym-kernelu-generowanym-meta-programowaniem-tir). W tensor parallelism każdy GPU trzyma wszystkich ekspertów z 1/N ich wymiaru pośredniego, bez expert parallelism ([T35](#t35-tensor-parallelism-na-disco-z-nccl-i-rccl-oraz-broadcast-token-ids)).

**Efekt.** Commity i PR nie podają pomiarów szybkości. PR #1529: „The int4-quantized Mixtral model has 24.5G of parameters”; „3-bit (19.662 GB)”, „4-bit (24.466 GB)”; „The 3-bit version can be run comfortably using a 24G GPU (e.g. 4090, 3090Ti).”

**Koszty i ograniczenia.** PR #1529: „The current TIR is highly optimized for non-tensor core scenarios (Metal, WebGPU, non-TensorCore CUDA, AMD, etc) and tensor core performance is left for a PR in the nearest future.” Przetasowanie tokenów dodaje gather i scatter. Kernele mają jawne wiązanie wątków GPU (na WebGPU limit 256 wątków); Interpretacja: na CPU (llvm) ta ścieżka nie jest sprawdzona.

**Jak przenieść do innych silników.** Posortować tokeny po ekspertach przez prefix sum i CSR, liczyć jeden grouped GEMM z trwałymi blokami, które same rozdzielają kafelki między ekspertów, a dla jednego tokenu czytać tylko k aktywnych ekspertów.

**Przydatność dla unpolar.** Brak. `qwen35` nie ma warstw MoE: implementacja Qwen3.5 w MLC (`qwen35_model.py`) ma jeden gęsty `Qwen35MLP`, a model unpolar to 18 warstw Gated DeltaNet i 6 warstw attention z gęstym MLP.

### T50. Bramka MoE: top-k i softmax w jednym kernelu generowanym meta-programowaniem TIR

![T50: Bramka MoE: top-k i softmax w jednym kernelu generowanym meta-programowaniem TIR](mlc-ai--mlc-llm/t50.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`0e7ee2032283`](https://github.com/mlc-ai/mlc-llm/commit/0e7ee203228334301423867ac54f53a1575ed9da) wprowadzenie: `gating_softmax_topk` dla k = 2 zamiast `topk` i osobnego softmaxu, [`3463ab717bf9`](https://github.com/mlc-ai/mlc-llm/commit/3463ab717bf9274f2e3f4bbd7754a51a3505563c) zastąpienie ręcznych kerneli k = 2 i k = 4 jednym generatorem dla dowolnego k, [`f870395c6bb7`](https://github.com/mlc-ai/mlc-llm/commit/f870395c6bb7e90c451553d4a47693d8501c3bb4) poprawka: softmax z powrotem w kernelu dla ścieżki z normalizacją |
| PR | [#1730](https://github.com/mlc-ai/mlc-llm/pull/1730), [#3079](https://github.com/mlc-ai/mlc-llm/pull/3079), [#3218](https://github.com/mlc-ai/mlc-llm/pull/3218) |
| unpolar | **brak**: dotyczy tylko routera MoE, a `qwen35` w unpolar nie ma ekspertów; kernel jest też wiązany do wątków GPU |

**Problem.** Router MoE ([T49](#t49-moe-grupowanie-tokenów-po-ekspertach-i-grouped-gemm)) dla każdego tokenu wybiera k ekspertów z E logitów bramki i normalizuje ich wagi. Osobne `topk` i softmax to dwa kernele i zapis tensora [tokeny, k] do pamięci między nimi, choć sama praca to ok. E porównań na token.

**Mechanizm.**

1. [#1730](https://github.com/mlc-ai/mlc-llm/pull/1730): Mixtral zamiast `moe_misc.topk` i `op.softmax(expert_weights.astype("float32"))` woła `gating_softmax_topk`. Jeden wątek na token przechodzi po ekspertach i trzyma 2 najlepsze logity i indeksy w rejestrach (`scope="local"`), potem rzutuje je na f32, odejmuje maksimum i liczy softmax po tych 2 wartościach. To ten sam wynik co softmax po wszystkich ekspertach i renormalizacja top-k. Dla k ≠ 2 zostało `topi.topk` i softmax.
2. [#3079](https://github.com/mlc-ai/mlc-llm/pull/3079): „we can deprecate the previous ad-hoc kernels specialized for k=2 and k=4”. Python rozwija łańcuch k porównań `if x > top[i]: przesuń w dół, wstaw` w ramkach `T.If`/`T.Then`/`T.Else` (w HEAD `T.if_`, `T.then_`, `T.else_`) do jednej PrimFunc dla danego k. Wątek na token (`blockIdx.x * TX + threadIdx.x`, TX = 1024), jedno przejście po ekspertach. W tej wersji ścieżka z normalizacją oddawała k surowych logitów bez softmaxu, który miał usunięty kernel top-2.
3. [#3218](https://github.com/mlc-ai/mlc-llm/pull/3218) (Qwen3): „A bug of topk-softmax is fixed in the PR”. Od tej wersji `gating_softmax_topk` znów liczy softmax po k wartościach w kernelu (`_nested_max`, `_nested_sum`).

W HEAD (`op/moe_misc.py`): `gating_softmax_topk(x, k, norm_topk_prob)`. Przy `norm_topk_prob=True` kernel `top{k}_softmax` robi wybór i softmax po k; przy `False` najpierw pełny `op.softmax` w f32, potem `gating_topk`. DeepSeek ma osobny `group_limited_greedy_topk`. `_moe_num_threads` ogranicza TX do 256 na WebGPU.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Jeden wątek liczy O(E · k) porównań szeregowo, co pasuje do małych k i E, a nie do setek ekspertów. Uogólnienie z #3079 przez blisko 4 miesiące (2025-01-03 do 2025-04-30) zwracało w ścieżce z normalizacją wagi bez softmaxu.

**Jak przenieść do innych silników.** Dla małego k top-k w rejestrach jednego wątku plus softmax po wybranych wartościach zastępuje sortowanie i osobny softmax. Generowanie kernela dla konkretnego k (rozwinięte porównania) usuwa ręczne warianty. Warto mieć test porównujący wynik z pełnym softmaxem i renormalizacją, bo regresja z #3079 przetrwała blisko 4 miesiące.

**Przydatność dla unpolar.** Brak. Model unpolar nie ma warstw MoE (w MLC `qwen35_model.py` ma gęsty `Qwen35MLP`), więc router nie istnieje. Softmax unpolar liczy się raz, po logitach kodów opcji na ostatniej pozycji, w float32 na CPU, i nie ma nic wspólnego z wyborem ekspertów.

### T51. Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM

![T51: Backend CPU (llvm): harmonogram tylko dla GEMV, reszta w domyślnym obniżeniu TVM](mlc-ai--mlc-llm/t51.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273) limit puli wątków TVM tylko przy `host_cpu_usage > 1`, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) wprowadzenie: target `llvm` w pipelinie, logit processorze i softmaxie, [`bef6c83dafcb`](https://github.com/mlc-ai/mlc-llm/commit/bef6c83dafcb16977b02d53d8dc6e91ea6e49df3) na `llvm` tylko `dl.cpu.GEMV` zamiast listy reguł GPU |
| PR | [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116), [#3140](https://github.com/mlc-ai/mlc-llm/pull/3140) |
| unpolar | **brak**: backend `llvm` planuje tylko GEMV (decode), GEMM prefillu, normy i RoPE zostają w domyślnym obniżeniu TVM, kernel Gated DeltaNet jest związany z wątkami GPU, a presetu iOS-CPU nie ma, więc MLC nie ma kerneli ARM do przeniesienia |

**Problem.** MLC powstał dla GPU: kernele są planowane na `blockIdx`/`threadIdx`, sampler i logit processor mają wersje GPU, a obsługę samego CPU w przepływie SLM dodano dopiero w 2025 roku.

**Mechanizm.** Gałęzie `target.kind.name == "llvm"` w HEAD:

1. [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116): `"cpu"` na początku `AUTO_DETECT_DEVICES`, gałęzie `llvm` w pipelinie i passach logit processora oraz softmaxu. PR opisuje tylko: „Implementation of KV Cache TIR for CPU-based processing.” Ten kod jest w TVM, z którego MLC bierze klasy KV cache od [#2857](https://github.com/mlc-ai/mlc-llm/pull/2857).
2. Faza 1: `FuseAddRMSNorm` pominięty ([T16](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu)). Obniżanie: `LiftTIRGlobalBufferAlloc` pominięty, więc globalne alokacje wewnątrz kerneli zostają w kernelach.
3. Faza 4: tylko `dl.ApplyDefaultSchedule(dl.cpu.GEMV())` ([#3140](https://github.com/mlc-ai/mlc-llm/pull/3140); wcześniej działała lista reguł GPU, [T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)). Matmule prefillu, normy, softmax, RoPE i operacje elementwise nie dostają harmonogramu MLC.
4. `apply_logit_bias`, kary i maska gramatyki to pętle szeregowe zamiast kerneli na 1024 wątkach; `softmax_with_chunked_sum` zostaje bez harmonogramu ([T23](#t23-dwuetapowy-softmax-z-temperaturą-dla-dużych-słowników)). `AttachGPUSamplingFunc` kończy się od razu, więc sampling liczy `cpp/serve/sampler/cpu_sampler.cc`, a `CopyProbsToCPU` zwraca tensor bez kopii, gdy już jest na CPU.
5. Wątki: kernele używają puli wątków TVM. Od [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606) `SetThreadMaxConcurrency` ogranicza ją tylko przy `host_cpu_usage > 1`; wcześniej jeden model ustawiał `min(max(rdzenie − 1, 1), max_num_sequence)`, czyli 1 wątek przy `max_num_sequence` 1.
6. Nie ma presetu iOS-CPU: host pochodzi z `Target.from_device("cpu")` albo `--host`. Kernel Gated DeltaNet dla Qwen3.5 jest zaplanowany ręcznie z wiązaniami wątków GPU i nie ma wariantu CPU ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** To wsparcie nastawione na poprawność. Równoległość i wektoryzacja wszystkiego poza GEMV zależą od domyślnego obniżenia TVM do LLVM. Interpretacja: prefill na CPU w MLC to w praktyce nieplanowane pętle TIR.

**Jak przenieść do innych silników.** Backend CPU, który planuje tylko GEMV, pokrywa decode, a prefill zostawia bez optymalizacji; dla obciążeń, w których dominuje prefill, sednem jest harmonogram GEMM. Przypadek sprzed #2606 pokazuje też, że liczbę wątków trzeba wiązać z liczbą rdzeni, a nie z liczbą sekwencji.

**Przydatność dla unpolar.** Brak. unpolar przyspiesza prefill batch-1 na CPU, a tu MLC ma tylko domyślne pętle TVM: brak harmonogramu GEMM prefillu, brak fuzji, brak kernela Gated DeltaNet na CPU. Ścieżka iOS w MLC idzie przez GPU Metal, którego unpolar na iOS nie używa. Pomysły z MLC trafiają do unpolar jako algorytmy, nie jako kod CPU. Pułapka z liczbą wątków nie dotyczy `BasalRuntime`, który ustawia 4 wątki jawnie.

### T52. Akumulacja w float32 w attention i projekcjach Qwen3.5 zamiast fp16

![T52: Akumulacja w float32 w attention i projekcjach Qwen3.5 zamiast fp16](mlc-ai--mlc-llm/t52.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`d406c175d2f9`](https://github.com/mlc-ai/mlc-llm/commit/d406c175d2f9164a08450a4a3eafbda061f30393) punkt wyjścia: FlashInfer z `allow_fp16_qk_reduction=1`, [`18e11f0b1a99`](https://github.com/mlc-ai/mlc-llm/commit/18e11f0b1a99600b38c2fb90f26c209ea4998632) wprowadzenie: `qk_dtype`, iloczyn QK w float32 dla Phi, [`e8b5b0bd9eff`](https://github.com/mlc-ai/mlc-llm/commit/e8b5b0bd9eff8474beda7d20642594f0d65602aa) poprawka: kernele TIR mnożą Q, K i V po rzutowaniu na float32, [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) Qwen3.5: rekurencja i stan Gated DeltaNet w float32, [`f55364f19854`](https://github.com/mlc-ai/mlc-llm/commit/f55364f1985471e7405936ff79e63d10bf278e58) rozszerzenie: `projection_out_dtype: "float32"` dla projekcji Qwen3.5 |
| PR | [#1415](https://github.com/mlc-ai/mlc-llm/pull/1415), [#1638](https://github.com/mlc-ai/mlc-llm/pull/1638), [#1870](https://github.com/mlc-ai/mlc-llm/pull/1870), [#3449](https://github.com/mlc-ai/mlc-llm/pull/3449), [#3604](https://github.com/mlc-ai/mlc-llm/pull/3604) |
| unpolar | **częściowa**: na iPhonie ggml już liczy w F32; pożytek tylko dla Maca, gdzie build Metal musi zostać w 0,01 od buildu CPU, a macOS i iOS różnią się już o 9,675e-03; MLC nie podaje pomiarów |

**Problem.** Na GPU fp16 jest szybkie, ale ma mały zakres i krótką mantysę. Iloczyn dwóch wartości rzędu kilkuset wychodzi poza zakres fp16, a suma, w której duże składniki się znoszą, gubi małe. Oba błędy pojawiły się w MLC na prawdziwych modelach (Phi-2, Qwen3.5).

**Mechanizm.**

1. Attention: [#1638](https://github.com/mlc-ai/mlc-llm/pull/1638) dodał `qk_dtype` w `op/attention.py` (fallback `matmul(q, k, out_dtype=qk_dtype)`). Gdy `qk_dtype == "float32"`, FlashInfer dostaje `allow_fp16_qk_reduction = 0`, czyli wyłączenie opcji szybkości z [#1415](https://github.com/mlc-ai/mlc-llm/pull/1415) ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)); Phi używa float32. Powód: „some models (e.g. phi), when operating under float16, can observe INF in Q@K.”
2. [#1870](https://github.com/mlc-ai/mlc-llm/pull/1870): akumulatory kerneli TIR ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)) były już float32, zmienia się precyzja iloczynów: prefill, ragged i decode liczą S += f32(Q)·f32(K) i O += S·f32(V). Powód: „For models like Phi-2 which may have large Q/K/V data (at the level of a few hundreds), the fp16 multiplication exceeds the range of fp16, and lead to attention result being NAN sometimes.” Interpretacja: 300 × 300 = 90 000, a maksimum fp16 to 65 504.
3. Qwen3.5 ([#3449](https://github.com/mlc-ai/mlc-llm/pull/3449)): L2-norma q i k, bramka, beta, rekurencja Gated DeltaNet i jej stan są w float32 ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)).
4. [#3604](https://github.com/mlc-ai/mlc-llm/pull/3604): pole `projection_out_dtype` (None albo „float32”, inna wartość rzuca wyjątek). Każda projekcja Qwen3.5 (`c_attn`, `o_proj`, `in_proj_qkv/z/a/b`, `out_proj`, `gate_up_proj`, `down_proj`, nie-tied `lm_head`) powstaje jako `nn.Linear(..., out_dtype=config.projection_out_dtype)` z rzutowaniem wyniku z powrotem `.astype(x.dtype)`. Dokumentacja: „It accumulates linear projections in float32 and rounds their outputs back to the activation dtype.” Wspólna z embeddingiem głowa (`embed_tokens.lm_head_forward`) nie jest objęta. Test `test_projection_retains_small_terms`: wagi same jedynki, wejście fp16 `[2048, 1, -2048, 1]` powtórzone 32 razy, oczekiwane 64. Interpretacja: odstęp sąsiednich liczb fp16 przy 2048 to 2, więc sumowanie w fp16 zaokrągla 2048 + 1 z powrotem do 2048 i może zgubić wszystkie jedynki.

W HEAD wszystkie cztery elementy działają; `projection_out_dtype` pojawił się dzień przed HEAD i jest domyślnie wyłączony.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** To poprawki dokładności, nie przyspieszenia. Mnożenia float32 kosztują przepustowość na GPU z szybkim fp16, zwłaszcza mobilnych, a wyjścia projekcji float32 podwajają zapis i mogą wybrać wolniejsze kernele: „Compilation may use slower kernels; measure latency on the target device.” Przy biasach attention zmiana wymaga nowych wag („Regenerate weights when changing this option for models with attention biases”).

**Jak przenieść do innych silników.** Iloczyny i akumulację attention trzymać w float32, gdy aktywacje mogą sięgać setek; dla projekcji dać przełącznik precyzji per model i testować go wejściem, w którym duże składniki się znoszą, a małe muszą przetrwać.

**Przydatność dla unpolar.** Częściowa, i to nie jako przyspieszenie. Na iPhonie problemu nie ma: ggml dekwantyzuje wagi Q8_0 do F32 i mnoży przez `cblas_sgemm`, a kafelkowany FA na CPU zamienia kafle K/V z F16 na F32 ([raport llama.cpp, T33](ggml-org--llama.cpp.md#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)). Na Macu build Metal musi zostać w 0,01 od buildu CPU, a macOS i iOS różnią się już o 9,675e-03 (M27i). Interpretacja: część tej różnicy może pochodzić z kerneli Metal liczonych w połówkowej precyzji; MLC pokazuje na tym samym Qwen3.5, że akumulacja fp16 gubi małe składniki. Odwrotnie dla karty O11: obniżanie precyzji stanu i KV trzeba sprawdzać na takich wejściach. Kroki:

1. Na MacBooku Air M4 policzyć maksymalną różnicę odczytów buildu Metal i buildu CPU b12110 na tym samym zestawie elementów i pytań (trzy świeże procesy na build).
2. Jeśli różnica przekracza 0,005 (próg roboczy, połowa limitu), callbackiem `cb_eval` zapisać w obu buildach wyjścia 6 warstw attention i projekcji Gated DeltaNet jednego elementu i znaleźć pierwszy węzeł, w którym się rozjeżdżają.
3. Tylko dla tych węzłów przetestować wyższą precyzję w kopii b12110 (karta O12) i zmierzyć ms na element (p95) oraz różnicę odczytów. Na iPhonie nic nie zmieniać.

### T53. Ręcznie planowane kernele dequantize i matmul dla Adreno

![T53: Ręcznie planowane kernele dequantize i matmul dla Adreno](mlc-ai--mlc-llm/t53.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`460884f81c0f`](https://github.com/mlc-ai/mlc-llm/commit/460884f81c0f21cc6dcdd913d54f3c24455427a2) wprowadzenie: target Android i `DispatchTIROperatorAdreno` z 11 kernelami dla Vicuna-7B q4, [`0422ab97f3e4`](https://github.com/mlc-ai/mlc-llm/commit/0422ab97f3e4fcf1d605edeb12f63ac2f78eec99) rozszerzenie: 6 kerneli GEMV dla RedPajama-3B, [`2b078ac90387`](https://github.com/mlc-ai/mlc-llm/commit/2b078ac90387a8dc93eb26a00dcad01378586a06) rozszerzenie: 5 kerneli GEMM prefillu, [`da7fe570a8bb`](https://github.com/mlc-ai/mlc-llm/commit/da7fe570a8bb1b2e9ad5665606e6bace9ec1dfab) usunięcie ogólnej tabeli dispatch, tabela Adreno zostaje, [`cf883b01a1cf`](https://github.com/mlc-ai/mlc-llm/commit/cf883b01a1cf4cc6b07eb431ff248b87799ee96c) usunięcie dispatchu Adreno, [`5953ccec533a`](https://github.com/mlc-ai/mlc-llm/commit/5953ccec533ab6e2cff21339426ff6c26ca24a2e) przywrócenie z nowymi kernelami i fuzją transpozycji, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie razem ze starym flow |
| PR | [#106](https://github.com/mlc-ai/mlc-llm/pull/106), [#201](https://github.com/mlc-ai/mlc-llm/pull/201), [#209](https://github.com/mlc-ai/mlc-llm/pull/209), [#575](https://github.com/mlc-ai/mlc-llm/pull/575), [#910](https://github.com/mlc-ai/mlc-llm/pull/910), [#1536](https://github.com/mlc-ai/mlc-llm/pull/1536), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: kernele pisano pod GPU Adreno (OpenCL) i wagi 4-bit poniżej Q8_0, w HEAD nie ma ich od 2024-03-11, a ich jedyny ogólny wzór (skala grupy mnożona raz na blok) ggml już stosuje |

**Problem.** Stary flow MLC podmieniał wybrane funkcje TIR na ręcznie zaplanowane wersje z tabeli wyszukiwanej po `structural_hash` ([T2](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)), strojone na GPU Apple. Adreno (GPU Qualcomm Snapdragon, przez OpenCL) potrzebował własnych harmonogramów dla najdroższych kerneli: dekwantyzacji wag q4 połączonej z matmulem ([T1](#t1-grupowa-kwantyzacja-q4f16-z-dekwantyzacją-wtopioną-w-matmul-przez-kompilator)).

**Mechanizm.**

1. [#106](https://github.com/mlc-ai/mlc-llm/pull/106): target Android (OpenCL, host `aarch64-linux-android`) i `DispatchTIROperatorAdreno` z 11 kernelami dla kształtów Vicuna-7B q4, przed ogólną tabelą. Na Androidzie `FuseDecodeMatmulEwise` łączył dekwantyzację także z GEMM prefillu.
2. GEMV z #106 i [#201](https://github.com/mlc-ai/mlc-llm/pull/201): dekwantyzacja w kernelu `((w >> 4*(k%8)) & 15) - 7) * scale`, wyjście dzielone np. 4096 = 32 bloki × 64 wątki × 2, wagi i skale w rejestrach, aktywacja w shared memory, bez warp shuffle.
3. GEMM prefillu z [#209](https://github.com/mlc-ai/mlc-llm/pull/209): wiersze dopełniane do wielokrotności 32, wątek liczy 4 wiersze × 8 kolumn w rejestrach, bez kafelków w shared memory.
4. [#575](https://github.com/mlc-ai/mlc-llm/pull/575) wyłączył ogólną tabelę („Experiments show that the dispatching is less efficient than dlight on multiple platforms.”), a [#910](https://github.com/mlc-ai/mlc-llm/pull/910) także tabelę Adreno: „As https://github.com/apache/tvm/pull/15730 merged, it's no need to dispatch pre-tuned kernel anymore.”
5. [#1536](https://github.com/mlc-ai/mlc-llm/pull/1536) przywrócił dispatch z przepisanymi kernelami. GEMV: 32 bloki × (32 × 8) wątków, `threadIdx.y` dzieli K na 8 części, aktywacja trafia do shared memory po 2048 wartości half, każdy wątek sumuje x · (q − 7) dla 4 wyjść i mnoży przez skalę raz na grupę 32 elementów. `FuseTranspose1Matmul` i `FuseTranspose2Matmul` liczą matmule attention, czytając Q, K, V w układzie [b, s, h, d] bez `permute_dims`.
6. [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) usunął stary flow razem z tabelą. W HEAD Adreno dostaje ogólne reguły dlight, preset `android:adreno` (`max_threads_per_block` 512) i własny limit wątków paged attention ([T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)).

**Efekt.**

- PR #201 (profil decode RedPajama-3B na Adreno, bez punktu odniesienia): „Total time: 93.9403 ms”; `fused_layer_norm1_cast8` „0.3802 64 24.3335 25.90” (ms na wywołanie, liczba wywołań, ms łącznie, %), drugi po największym kernelu matmul (31.23 %).
- PR #209 (prefill, długość promptu niepodana): „Total time: 772.1569 ms”.
- Commit #1536: „The performance of on Snapdragon Gen 2 is now improved upto Prefille: 30 toks/sec Decode  : 11 toks/sec”; opis PR: „Snapdragon Gen 2 :  11 toks/sec Snapdragon Gen 3 : 14 toks/sec” (model i punkt odniesienia niepodane).

**Koszty i ograniczenia.** Każdy kernel pasował do jednego kształtu, modelu i kwantyzacji, a zmiana fuzji dawała ciche chybienie wyszukiwania. Tysiące linii TIR dwa razy znikały, gdy reguły TVM doganiały ręczne harmonogramy. Matmule attention bez transpozycji czytają Q, K, V z krokiem.

**Jak przenieść do innych silników.** Ręczny kernel pod dokładny kształt to etap przejściowy: potrzebuje ścieżki generycznej i testu, który wykrywa, że tabela przestała trafiać. Wzór z #1536 (suma x · (q − przesunięcie) w grupie, jedno mnożenie przez skalę na grupę) pasuje do każdego formatu blokowego.

**Przydatność dla unpolar.** Brak. Kernele dotyczą GPU Adreno przez OpenCL i wag 4-bit, a unpolar liczy Q8_0 na CPU iPhone'a i na Metalu Maca; w HEAD MLC nie ma ich od 2024-03-11. Skalę mnożoną raz na blok ggml już stosuje: iloczyn Q8_0 na CPU sumuje produkty int8 w bloku 32, a potem mnoży wynik przez skale (temat karty O07). Interpretacja: w profilu #201 jeden kernel normy zajmuje ćwierć kroku decode, więc przy batchu 1 trzeba profilować także kernele inne niż matmul.

### T54. Bufory OpenCL z host pointerem na Androidzie

![T54: Bufory OpenCL z host pointerem na Androidzie](mlc-ai--mlc-llm/t54.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`55b5c007d065`](https://github.com/mlc-ai/mlc-llm/commit/55b5c007d065f20d3168afc83384111dd46d278c) wprowadzenie: build biblioteki Androida z `-DUSE_OPENCL_ENABLE_HOST_PTR=ON`, [`d01e1fcaa9ea`](https://github.com/mlc-ai/mlc-llm/commit/d01e1fcaa9eae0d95fac7847c45ba3d962626c12) rozszerzenie: opcja w `cmake/gen_cmake_config.py` dla innych buildów |
| PR | [#2215](https://github.com/mlc-ai/mlc-llm/pull/2215), [#2287](https://github.com/mlc-ai/mlc-llm/pull/2287) |
| unpolar | **brak**: iOS liczy na CPU bez kopii host-urządzenie, a backend Metal w b12110 już owija zmapowane wagi buforem `newBufferWithBytesNoCopy` w pamięci współdzielonej |

**Problem.** Na SoC z Androidem CPU i GPU (Adreno, Mali) dzielą tę samą pamięć fizyczną, ale bufor OpenCL przydzielony przez sterownik jest dla hosta osobnym obiektem. Każdy transfer host-urządzenie idzie przez jawną kopię: token ids na wejściu, logity do samplera na CPU (OpenCL w HEAD używa samplera CPU, [T61](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję)) i wagi przy ładowaniu.

**Mechanizm.**

1. [#2215](https://github.com/mlc-ai/mlc-llm/pull/2215) dodaje do `android/library/prepare_libs.sh` flagę `-DUSE_OPENCL_ENABLE_HOST_PTR=ON`. To przełącznik kompilacji runtime OpenCL w TVM; implementacja jest w TVM, nie w tym repozytorium. Opis PR: „Take advantage of OpenCl host ptr that improves copy performance”.
2. [#2287](https://github.com/mlc-ai/mlc-llm/pull/2287) dodaje pytanie „Use OpenCLHostPtr? (y/n): ” do `cmake/gen_cmake_config.py`, więc flagę można włączyć także w buildach poza Androidem.
3. W HEAD `android/mlc4j/prepare_libs.py` nadal podaje `-DUSE_OPENCL=ON` i `-DUSE_OPENCL_ENABLE_HOST_PTR=ON`.

Interpretacja (za notatkami): w pamięci zunifikowanej ten tryb pozwala ominąć kopię pośrednią przy każdym transferze. Dokładnych flag alokacji i mapowania OpenCL po stronie TVM nie sprawdzano.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Działa tylko tam, gdzie sterownik obsługuje alokacje dostępne dla hosta, czyli sensownie na SoC z pamięcią zunifikowaną. Zachowanie zależy od TVM, a jego ewolucja jest poza historią MLC. Interpretacja: zysk dotyczy kopii, nie obliczeń, a przy batchu 1 kopia logitów do samplera to jeden wiersz na krok ([T26](#t26-mniej-synchronizacji-urządzenia-bez-zbędnych-barier-osobny-copy-stream-i-pinned-memory)).

**Jak przenieść do innych silników.** Na urządzeniu z pamięcią zunifikowaną przydzielać bufory, które CPU i GPU widzą pod tym samym adresem (w OpenCL alokacja z pamięcią hosta i mapowanie, w Metal tryb `Shared`, w Vulkan pamięć host-visible), a zmapowane z pliku wagi owijać buforem bez kopii.

**Przydatność dla unpolar.** Brak. Na iPhonie unpolar liczy wyłącznie na CPU, więc nie ma żadnej kopii host-urządzenie do usunięcia. Na Macu llama.cpp b12110 ma już odpowiednik: `ggml_metal_buffer_map` w `ggml/src/ggml-metal/ggml-metal-device.m` owija zmapowane wagi przez `newBufferWithBytesNoCopy` z `MTLResourceStorageModeShared`, backend zgłasza `buffer_from_host_ptr = true`, a `use_shared_buffers` jest włączane, gdy urządzenie ma pamięć zunifikowaną. OpenCL nie występuje w żadnym buildzie unpolar.

### T55. OpenCL: kompilacja wszystkich programów kerneli przy ładowaniu

![T55: OpenCL: kompilacja wszystkich programów kerneli przy ładowaniu](mlc-ai--mlc-llm/t55.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`d2cd68edf24a`](https://github.com/mlc-ai/mlc-llm/commit/d2cd68edf24abdd6414d87b857dd942a015be8da) wprowadzenie: `opencl.GetPreCompiledPrograms` i `opencl.SetPreCompiledPrograms` w `FunctionTable::Init` |
| PR | [#2954](https://github.com/mlc-ai/mlc-llm/pull/2954) |
| unpolar | **częściowa**: iPhone liczy na CPU i nie ma czego kompilować, ale na Macu b12110 tworzy pipeline'y Metal leniwie przy pierwszym użyciu, więc ta idea dotyczy pierwszego elementu świeżego procesu na Macu (karta O13), bez pomiaru |

**Problem.** Biblioteka modelu skompilowana przez TVM dla OpenCL (Adreno, Mali) zawiera kod kerneli, który sterownik musi jeszcze zbudować do postaci binarnej urządzenia. Interpretacja (za notatkami): bez tej zmiany TVM buduje program przy pierwszym wywołaniu kernela, więc pierwsze żądanie płaci za kompilację. Opis PR mówi wprost o pomiarach: „Pre compiler cache enable for opencl to avoid kernel compile affecting benchmark”.

**Mechanizm.**

1. [#2954](https://github.com/mlc-ai/mlc-llm/pull/2954): w `FunctionTable::Init` (`cpp/serve/function_table.cc`), dla `kDLOpenCL`, silnik woła na załadowanej bibliotece `opencl.GetPreCompiledPrograms` i od razu przekazuje zwrócone bajty do `opencl.SetPreCompiledPrograms`.
2. W HEAD kod jest na miejscu (z `TVM_FFI_ICHECK` sprawdzającymi obie funkcje), ale tylko w gałęzi jednego urządzenia, która ładuje bibliotekę z pliku (`Module::LoadFromFile`). Nie ma go w gałęzi `system://` ani pod Disco. Aplikacja na Androida ładuje `"system://$modelLib"`, więc z tej ścieżki nie korzysta; korzystają CLI, benchmarki i binarki ładujące bibliotekę z pliku.
3. Repozytorium nic nie zapisuje na dysk. Interpretacja (za notatkami): w module OpenCL TVM `GetPreCompiledPrograms` buduje wszystkie programy i zwraca ich binaria, a `SetPreCompiledPrograms` je instaluje; para wywołań to więc zachłanna kompilacja przy ładowaniu, a nie trwały cache. Cache powstałby dopiero po zapisaniu tych bajtów.

Podobnie przesuwa pracę na moment ładowania [T60](#t60-prefill-system-promptu-zaraz-po-załadowaniu-modelu).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Start trwa dłużej, bo budowane są wszystkie programy, także nieużywane. Każdy nowy proces kompiluje od nowa. Mechanizm działa tylko dla OpenCL i biblioteki ładowanej z pliku, czyli nie w aplikacji mobilnej MLC.

**Jak przenieść do innych silników.** Dwa kroki o różnym efekcie: (a) zbudować wszystkie kernele i pipeline'y przy ładowaniu, co usuwa przestój z pierwszego żądania, ale nie skraca startu; (b) zapisać binaria (OpenCL program binaries, Vulkan pipeline cache, Metal binary archive) z kluczem wersji sterownika, co skraca też kolejne starty.

**Przydatność dla unpolar.** Częściowa. Na iPhonie build jest tylko CPU i nie kompiluje żadnych shaderów. Na Macu b12110 ma te same dwa etapy co OpenCL w TVM: `ggml_metal_library_compile_all` w `ggml/src/ggml-metal/ggml-metal-device.m` kompiluje przy inicjalizacji źródła MSL wbudowane w binarkę (z `GGML_METAL_EMBED_LIBRARY`; gotowy `default.metallib` ładuje bez kompilacji), a `ggml_metal_library_compile_pipeline` tworzy `MTLComputePipelineState` dopiero przy pierwszym użyciu kernela i zapamiętuje go po nazwie. Interpretacja: pierwszy graf świeżego procesu na Macu płaci więc za tworzenie pipeline'ów, tak jak pierwsze żądanie OpenCL przed #2954. Zachłanne zbudowanie przy ładowaniu pomoże tylko wtedy, gdy model ładuje się przed nadejściem pierwszego elementu; ile to ms, nikt nie zmierzył. Kroki:

1. Na floor Macu (MacBook Air M4) w buildzie Metal z logiem debug zapisać czas kompilacji biblioteki i znaczniki czasu linii „compiling pipeline”, potem zmierzyć ms pierwszego i drugiego elementu w trzech świeżych procesach.
2. Jeśli tworzenie pipeline'ów zajmuje mierzalną część pierwszego elementu, dodać w `BasalRuntime` na Macu rozgrzewkę przy ładowaniu: `llama_decode` o kształtach elementu (pełny ubatch i krótkie pytanie), potem `llama_memory_clear`. Odczyty muszą zostać w granicy 0,01 od buildu b12110 (po wyczyszczeniu stanu powinny być identyczne), a pik pamięci w limicie 730 MB.
3. Jeśli log pokazuje „using embedded metal library”, porównać czas ładowania z buildem bez `GGML_METAL_EMBED_LIBRARY` i z `default.metallib` w zasobach rozszerzenia; trzeba sprawdzić, czy `ggml_metal_find_metallib` znajdzie plik w bundlu app extension (karta O13).

### T56. WebGPU: redukcje przez subgroup shuffle

![T56: WebGPU: redukcje przez subgroup shuffle](mlc-ai--mlc-llm/t56.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`63ab82faaf53`](https://github.com/mlc-ai/mlc-llm/commit/63ab82faaf53f079c663a23b3472bcc96184de1d) wprowadzenie: flaga `--enable-subgroups` ustawia `supports_subgroups` dla targetu webgpu, [`95d7fd67b7c4`](https://github.com/mlc-ai/mlc-llm/commit/95d7fd67b7c4e77d56529e0cbcacf95bcfe4f5bf) rozszerzenie: `subgroups` i `shader-f16` w wymaganiach artefaktu WebGPU |
| PR | [#3431](https://github.com/mlc-ai/mlc-llm/pull/3431), [#3583](https://github.com/mlc-ai/mlc-llm/pull/3583) |
| unpolar | **brak**: inferencja WebGPU w rozszerzeniu jest odrzucona dla R1 (D29, D30), a kernele Metal w llama.cpp już redukują przez operacje simdgroup (`simd_sum`, `simd_max`) |

**Problem.** Operacje na podgrupach (subgroup: grupa wątków wykonywanych razem, odpowiednik warpa w CUDA i simdgroup w Metal) są w WebGPU funkcją opcjonalną, której nie obsługuje każda przeglądarka i każde urządzenie. TVM generował więc dla WebGPU redukcje (np. sumy w normach i GEMV, maksimum w softmaxie) przez shared memory i bariery. To działa wszędzie, ale wymaga zapisów do pamięci wspólnej i synchronizacji całej grupy roboczej.

**Mechanizm.**

1. [#3431](https://github.com/mlc-ai/mlc-llm/pull/3431): `mlc_llm compile --enable-subgroups` woła `_apply_webgpu_subgroups` (`python/mlc_llm/support/auto_target.py`), które ustawia `supports_subgroups = True` w targecie webgpu. Dla innych targetów flaga daje ostrzeżenie i nic nie zmienia.
2. Według opisu PR: „When flag is enabled, TVM's target parser automatically sets `thread_warp_size=32` (default is 1), which triggers warp reduction lowering. Without flag, reductions use shared memory barriers (universally compatible).” Wygenerowany WGSL używa wtedy operacji `subgroupShuffle*`. Logika bramkowania jest w TVM (towarzyszący PR CharlieFRuan/tvm#1), nie w MLC.
3. [#3583](https://github.com/mlc-ai/mlc-llm/pull/3583) (punkt 6 opisu): HEAD `interface/compile.py` dopisuje `subgroups` (oraz `shader-f16` dla modeli fp16) do `required_features` artefaktu, więc WebLLM może wybrać jeden z dwóch wariantów WASM.

Interpretacja (za notatkami): presety `iphone:generic`, `macabi:generic`, `metal:generic` i `vulkan:generic` także ustawiają `thread_warp_size` 1, więc według tej samej reguły TVM kod Metal z tych presetów redukuje przez shared memory i bariery, a nie przez simdgroup shuffle.

**Efekt.** Commity i PR nie podają pomiarów. PR podaje tylko „Tested with Llama-3.2-1B-q4f16_1” i różnicę w WGSL.

**Koszty i ograniczenia.** Wariant z podgrupami wymaga obsługi `subgroups` przez przeglądarkę i urządzenie, więc trzeba wydawać dwa warianty WASM i wybierać je w czasie działania. Interpretacja: `thread_warp_size=32` zakłada podgrupę 32 wątków, a WebGPU dopuszcza też inne rozmiary; jak TVM obsługuje takie urządzenia, notatki nie mówią.

**Jak przenieść do innych silników.** Kompilować redukcje w dwóch wariantach (podgrupy i shared memory), zapisywać wymagane funkcje w manifeście artefaktu i wybierać wariant po możliwościach urządzenia, z wersją bez podgrup jako zapasową.

**Przydatność dla unpolar.** Brak. Inferencja w JavaScript, WebGPU ani WASM w rozszerzeniu jest odrzucona dla R1 (D29, D30), a na iOS GPU jest zabronione. Na Macu llama.cpp b12110 już ma to, co ta flaga daje WebGPU: kernele Metal `mul_mv.metal`, `norm.metal`, `softmax.metal` i `gated_delta_net.metal` redukują przez `simd_sum` i `simd_max`. Interpretacja z presetów dotyczy samego MLC i nie przenosi się na llama.cpp.

### T57. Mniejsza binarka na Androidzie

![T57: Mniejsza binarka na Androidzie](mlc-ai--mlc-llm/t57.svg)

| | |
| --- | --- |
| Kategoria | `build` |
| Commity | [`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273) wprowadzenie: ręczna lista źródeł runtime TVM, bez profilera VM, SentencePiece i multi-GPU, [`2538b87fa7aa`](https://github.com/mlc-ai/mlc-llm/commit/2538b87fa7aa38b058d8a4b019abfcf19242d88c) poprawka listy po refaktoryzacji runtime TVM, [`95d7fd67b7c4`](https://github.com/mlc-ai/mlc-llm/commit/95d7fd67b7c4e77d56529e0cbcacf95bcfe4f5bf) usunięcie listy: statyczne archiwum runtime składane przez CMake |
| PR | [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606), [#3185](https://github.com/mlc-ai/mlc-llm/pull/3185), [#3583](https://github.com/mlc-ai/mlc-llm/pull/3583) |
| unpolar | **brak**: PR mierzy rozmiar aplikacji na Androidzie, nie pamięć procesu, a główną lekcję (nie linkować nieużywanego backendu) unpolar już stosuje: build iOS ma `GGML_METAL=OFF`, bo samo linkowanie Metal kosztuje 74–76 MB |

**Problem.** Biblioteka JNI aplikacji MLC na Androida linkowała cały runtime TVM (`tvm_runtime` z `--whole-archive`), tokenizer SentencePiece i kod wielu GPU (Disco, loader shardów), choć aplikacja używa jednego GPU przez OpenCL.

**Mechanizm.** [#2606](https://github.com/mlc-ai/mlc-llm/pull/2606):

1. `android/mlc4j/src/cpp/tvm_runtime.h` dołącza przez `#include` wybrane pliki `.cc` runtime TVM (m.in. `c_runtime_api`, `ndarray`, API urządzenia OpenCL, `module`, `thread_pool`, a z `relax_vm` `builtin`, `bytecode`, `executable`, `kv_state`, `paged_kv_cache`, `rnn_state`, `vm`) zamiast linkować całe `tvm_runtime`.
2. `TVM_RELAX_VM_ENABLE_PROFILER=0`.
3. `MLC_ENABLE_SENTENCEPIECE_TOKENIZER OFF`: znika `sentencepiece-static`, a `tokenizers-cpp` dostaje nowszą wersję.
4. `MLC_SINGLE_GPU_ONLY` wycina `multi_gpu_loader.cc` i tworzenie sesji Disco; przy `num_shards > 1` jest `LOG(FATAL)`.
5. Przy okazji `SetThreadMaxConcurrency` ogranicza pulę wątków TVM tylko przy `host_cpu_usage > 1`. Wcześniej pojedynczy model ustawiał limit min(max(rdzenie − 1, 1), `max_num_sequence`), czyli 1 wątek przy `max_num_sequence` 1, domyślnym w trybie interaktywnym. Ta zmiana działa na każdym urządzeniu ([T27](#t27-wątki-hosta-pula-tvm-zamiast-openmp-limit-współbieżności-i-wątek-pętli-silnika), [T51](#t51-backend-cpu-llvm-harmonogram-tylko-dla-gemv-reszta-w-domyślnym-obniżeniu-tvm)).

Ręczna lista wymagała opieki: [#3185](https://github.com/mlc-ai/mlc-llm/pull/3185) „removes the include of a removed file, and inserts the include of a new source file. This fixes the broken android app build flow.” [#3583](https://github.com/mlc-ai/mlc-llm/pull/3583) usunął listę i składa `libtvm_runtime.a` ze wszystkich źródeł runtime (`cmake/StaticRuntime.cmake`; opis: „Keep the combined static runtime archive used by iOS and Android”). W HEAD `android/mlc4j/CMakeLists.txt` nadal ma `MLC_SINGLE_GPU_ONLY`, `TVM_VM_ENABLE_PROFILER=0` i SentencePiece wyłączone.

**Efekt.**

- PR #2606 (Android, bez wartości przed zmianą): „Right now it can be reduced to 108MB when only building with the Phi-3-mini-4k model.”

**Koszty i ograniczenia.** Na Androidzie nie ma multi-GPU, profilera VM ani tokenizera SentencePiece. Lista plików źródłowych psuła build przy każdej refaktoryzacji runtime TVM. Interpretacja: archiwum statyczne z #3583 pozwala linkerowi brać tylko obiekty, do których są odwołania, ale wpływu na rozmiar aplikacji nikt nie zmierzył.

**Jak przenieść do innych silników.** Wyłączać nieużywane podsystemy flagami builda (jedno urządzenie, bez profilera, jeden tokenizer) i zostawić usuwanie martwego kodu linkerowi, zamiast utrzymywać ręczną listę plików źródłowych.

**Przydatność dla unpolar.** Brak. MLC mierzy rozmiar aplikacji na Androidzie, a budżety unpolar dotyczą piku `phys_footprint` (130 MB na iOS) i rozmiaru artefaktu modelu. Największą pozycję tego typu unpolar już usunął: build iOS ma `GGML_METAL=OFF`, bo linkowanie Metal kosztowało 74–76 MB nawet bez warstw na GPU. Interpretacja: llama.cpp wchodzi do rozszerzenia jako statyczny XCFramework, więc linker dołącza z niego tylko obiekty, do których są odwołania. Punkt 5 dotyczył puli wątków TVM; unpolar podaje llama.cpp 4 wątki jawnie.

### T58. Bufory runtime prealokowane w maksymalnym kształcie i używane przez widoki

![T58: Bufory runtime prealokowane w maksymalnym kształcie i używane przez widoki](mlc-ai--mlc-llm/t58.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`486d5b0b8e03`](https://github.com/mlc-ai/mlc-llm/commit/486d5b0b8e033b620559bdf91d4636fe4ae42b3c) wprowadzenie: bufor id tokenów raz i widoki w ChatModule, [`058cbbfe17a8`](https://github.com/mlc-ai/mlc-llm/commit/058cbbfe17a8a1fa5f0cd5e6c16924eb64cd29a3) poprawka: czyszczenie puli alokatora przy przeładowaniu, [`7bfcd1aa84a8`](https://github.com/mlc-ai/mlc-llm/commit/7bfcd1aa84a80f50a0776c2407092c0f948a6eab) rozszerzenie: temperatura i token decode raz przy załadowaniu, [`4d9ef0ec2128`](https://github.com/mlc-ai/mlc-llm/commit/4d9ef0ec21286b47ffc23483ceaf9a2e7cbd1c34) rozszerzenie: cache buforów worker 0 w Disco, [`a41f9037c4a7`](https://github.com/mlc-ai/mlc-llm/commit/a41f9037c4a7d971f6ba70be935d7bf2b453f635) rozszerzenie: jeden bufor embeddingu na chunk, [`1b3cfd599e04`](https://github.com/mlc-ai/mlc-llm/commit/1b3cfd599e0493db66168c1ed13c3fa3d00de46e) rozszerzenie: id tokenów pod offsetami, bez synchronizacji workera, [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunięcie kodu ChatModule |
| PR | [#21](https://github.com/mlc-ai/mlc-llm/pull/21), [#181](https://github.com/mlc-ai/mlc-llm/pull/181), [#942](https://github.com/mlc-ai/mlc-llm/pull/942), [#1611](https://github.com/mlc-ai/mlc-llm/pull/1611), [#1899](https://github.com/mlc-ai/mlc-llm/pull/1899), [#1909](https://github.com/mlc-ai/mlc-llm/pull/1909), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440) |
| unpolar | **brak**: to małe bufory pomocnicze do kopii host–GPU i multi-GPU; llama.cpp i tak rezerwuje graf i bufor obliczeń raz, dla najgorszego ubatcha |

**Problem.** Alokacja w każdym kroku (na token, na sekwencję) kosztuje czas runtime'u i sterownika, a przy dużym batchu prefillu także pamięć. PR #1899: „Prior to this PR, a large embedding tensor will be created for each sequence in the prefilled batch, thus may take unexpectedly large memory when the batch size is large.”

**Mechanizm.**

1. [#21](https://github.com/mlc-ai/mlc-llm/pull/21): ChatModule alokuje id tokenów raz, jako (1, `max_window_size`) int32, a każdy prefill i decode kopiuje do `CreateView` o faktycznej długości („This PR makes the chat.cc mostly static allocate memory to reduce overall memory allocations in runtime.”). Ten sam commit każe aplikacji iOS odmówić startu, gdy `os_proc_available_memory() < 4000000000`.
2. [#181](https://github.com/mlc-ai/mlc-llm/pull/181): `Reload` najpierw woła `vm.builtin.memory_manager.clear`, więc alokator z pulą zwalnia bloki po poprzednim modelu.
3. [#942](https://github.com/mlc-ai/mlc-llm/pull/942): tensor temperatury powstaje raz przy załadowaniu, a nie w każdym `Softmax`; z Disco token decode trafia do prealokowanego bufora (1, 1).
4. [#1611](https://github.com/mlc-ai/mlc-llm/pull/1611): `CopyToWorker0` w Disco trzyma jeden bufor na nazwę w maksymalnym kształcie (`token_ids`, `embedding_prefill`, `embedding_decode`, `logit_pos`) i kopiuje do widoku `vm.builtin.reshape`.
5. [#1899](https://github.com/mlc-ai/mlc-llm/pull/1899): pass `AttachAllocEmbeddingTensorFunc` daje jeden bufor embeddingu na `prefill_chunk_size` wierszy. Każde żądanie zapisuje embeddingi pod swoim offsetem (`mlc.copy_embedding_to_offset`), a `ConcatEmbeddings`, który powiększał wspólny bufor przez podwajanie, znika.
6. [#1909](https://github.com/mlc-ai/mlc-llm/pull/1909): jeden bufor hosta na id tokenów (`prefill_chunk_size` int32). `TokenEmbed` pisze każdą sekwencję pod jej offsetem, więc żaden adres nie jest nadpisany przed asynchroniczną kopią do worker 0, a `SyncWorker(0)` z #1906 znika ([T26](#t26-mniej-synchronizacji-urządzenia-bez-zbędnych-barier-osobny-copy-stream-i-pinned-memory)).

W HEAD: `ModelImpl::token_ids_storage_` (`prefill_chunk_size`, w pamięci hosta preferowanej dla urządzenia), `logit_pos_arr_`, `FunctionTable::CopyToWorker0(..., max_reserved_shape)` z `cached_buffers`, `compiler_pass/attach_embedding_allocator.py`. LogitProcessor i GPUSampler też mają tablice o rozmiarze ustalonym przy konstrukcji. Kod ChatModule razem z `memory_manager.clear` usunął #2440.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Bufory mają rozmiar najgorszego przypadku (okno albo chunk) także dla decode jednego tokenu; dla id tokenów to tylko `prefill_chunk_size` × 4 B. Schemat bez synchronizacji jest poprawny tylko przy unikalnych offsetach w obrębie kroku.

**Jak przenieść do innych silników.** Bufory pomocnicze hosta i urządzenia alokować raz w maksymalnym kształcie, w kroku używać widoków i offsetów, nie powiększać buforów przez podwajanie.

**Przydatność dla unpolar.** Brak. Te bufory obsługują kopie host–GPU, batch wielu sekwencji i Disco; największy z nich, bufor embeddingu, ma `prefill_chunk_size` wierszy. llama.cpp i tak rezerwuje graf i bufor obliczeń raz, dla najgorszego ubatcha (według analizy ExecuTorch w tym katalogu na `min(n_ubatch, n_outputs_max)` wierszy logitów), więc tę lekcję unpolar już ma. Skalę różnicy pokazuje #21: aplikacja iOS MLC wymagała co najmniej `4000000000` B dostępnej pamięci, a handler unpolar ma limit 180 MiB.

### T59. KV cache liczony z głów KV (GQA, MQA) i prealokowany na pełną długość

![T59: KV cache liczony z głów KV (GQA, MQA) i prealokowany na pełną długość](mlc-ai--mlc-llm/t59.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`a181bd5ac07c`](https://github.com/mlc-ai/mlc-llm/commit/a181bd5ac07c85ed794c074facfe8f4ac6afac44) wprowadzenie: KV GPT-NeoX prealokowany na `max_sequence_length`, [`428287a5475d`](https://github.com/mlc-ai/mlc-llm/commit/428287a5475d1edadaf170dcc88856e4d8fb3d2c) wprowadzenie: GQA w Llama-2, cache z `num_key_value_heads`, [`f421ddf4feff`](https://github.com/mlc-ai/mlc-llm/commit/f421ddf4fefffb927da3163d132759023b4bec65) poprawka: liczba głów KV przy tworzeniu cache, [`1c82625dfe48`](https://github.com/mlc-ai/mlc-llm/commit/1c82625dfe48e8f0078459c809f3572ba825ef28) rozszerzenie: offload MQA i GQA do Flash Attention bez kopii `repeat`, [`161825eda421`](https://github.com/mlc-ai/mlc-llm/commit/161825eda421f105b5257bb7be347669294296de) rozszerzenie: kernele TIR pakują grupę GQA w jednym bloku, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie starego flow |
| PR | [#179](https://github.com/mlc-ai/mlc-llm/pull/179), [#567](https://github.com/mlc-ai/mlc-llm/pull/567), [#576](https://github.com/mlc-ai/mlc-llm/pull/576), [#990](https://github.com/mlc-ai/mlc-llm/pull/990), [#1570](https://github.com/mlc-ai/mlc-llm/pull/1570), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928) |
| unpolar | **brak**: llama.cpp b12110 już liczy KV cache z głów KV i alokuje go raz na `n_ctx`; w ledgerze iOS to 12,6 MB dla 6 warstw attention |

**Problem.** W GQA (grouped-query attention) kilka głów zapytań dzieli jedną głowę K/V, a w MQA (multi-query) wszystkie dzielą jedną. Cache liczony z liczby głów zapytań trzyma kopie tych samych K/V. Osobny problem: cache rosnący w trakcie rozmowy realokuje pamięć w czasie działania.

**Mechanizm.**

1. [#179](https://github.com/mlc-ai/mlc-llm/pull/179) (stary flow): K i V każdej warstwy to tablice TVM `AttentionKVCache` tworzone przez `create_kv_cache` (`vm.builtin.attention_kv_cache_create`) z początkową rezerwacją; dopisanie poza nią realokuje. GPT-NeoX dostał kształt (max_sequence_length, heads, head_dim) zamiast (1, heads, head_dim), „so no memory allocation will be required when running on the fly”; Llama rezerwowała już pełną długość.
2. [#567](https://github.com/mlc-ai/mlc-llm/pull/567): `LlamaConfig.num_key_value_heads` (domyślnie równe `num_attention_heads`). Fuzja QKV ma szerokość (h_q + 2·h_kv)·d i jest dzielona w [h_q·d, (h_q+h_kv)·d], osobne `k_proj`/`v_proj` mają h_kv·d, a `create_kv_cache_func` alokuje [max_sequence_length, num_key_value_heads, head_dim]. Pamięć KV i bajty dopisywane na token spadają o rozmiar grupy. [#576](https://github.com/mlc-ai/mlc-llm/pull/576) wraca do `num_attention_heads`, gdy `num_key_value_heads` to None.
3. Samo attention w starym flow nadal rozszerzało K/V przez `relax.op.repeat(key_states, n_rep, axis=2)` przed ogólnym matmul → softmax → matmul, więc co krok powstawała kopia z h_q głowami. Później tę kopię omijają: przepisanie MQA na Flash Attention, które dopasowuje `repeat` i podaje K/V bez powielenia ([#990](https://github.com/mlc-ai/mlc-llm/pull/990), [T44](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite)), FlashInfer z grupami 1, 4, 6 i 8 ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)) i kernele TIR, które pakują wszystkie głowy zapytań grupy w jeden blok dzielący kafel K/V ([#1570](https://github.com/mlc-ai/mlc-llm/pull/1570), [T4](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target)).

W HEAD każdy model flow SLM podaje `num_key_value_heads // tensor_parallel_shards` do `PagedKVCache.create_generic`, a pula stron powstaje raz z pojemnością `max_total_sequence_length` ([T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal)) i nic nie rośnie w czasie działania ([T3](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora)). Tylko fallback bez stron w `python/mlc_llm/op/attention.py` nadal robi `k.repeat(h_q // h_kv, axis=2)`. Stary flow zniknął z [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Prealokacja rezerwuje pamięć na pełny kontekst także dla krótkich rozmów: przy KV w fp16 to 2 · warstwy · głowy KV · head_dim · 2 B · max_sequence_length, płatne przy ładowaniu. W starym flow GQA oszczędzała pamięć cache, ale nie przepustowość attention (kopie `repeat` co krok). #567 usunął asercje kształtu wag attention.

**Jak przenieść do innych silników.** Cache liczyć z głów KV, a odwzorowanie głowy zapytania na głowę KV robić w kernelu, bez materializowania `repeat`. Cache alokować raz, na maksymalną długość, jeśli ta jest znana przy ładowaniu.

**Przydatność dla unpolar.** Brak. llama.cpp b12110 robi obie rzeczy: tensory K i V każdej warstwy attention mają szerokość głowy KV razy liczba głów KV i są alokowane raz dla `n_ctx` komórek przy tworzeniu kontekstu; FlashAttention przyjmuje mniej głów K/V niż głów Q bez kopii. W ledgerze iOS KV cache to 12,6 MB i obejmuje tylko 6 warstw attention `qwen35`. Interpretacja: 12,6 MB / (6 warstw × 1 024 pozycji × K i V × 2 B w F16) ≈ 512 wartości na token, czyli liczba głów KV × head_dim; przy head_dim 256 (domyślnym w `Qwen35Config` MLC) to 2 głowy KV.

### T60. Prefill system promptu zaraz po załadowaniu modelu

![T60: Prefill system promptu zaraz po załadowaniu modelu](mlc-ai--mlc-llm/t60.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`46b1be379912`](https://github.com/mlc-ai/mlc-llm/commit/46b1be3799127c1e211670a076d3b5dcba5b4f98) wprowadzenie: `ProcessSystemPrompts` po załadowaniu i po `/reset`, [`94bda9195d97`](https://github.com/mlc-ai/mlc-llm/commit/94bda9195d9769fc20c4feb6ca4b95a359f7120e) poprawka: bez dekodowania tokenu po system prompcie, [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunięcie razem z ChatModule |
| PR | [#298](https://github.com/mlc-ai/mlc-llm/pull/298), [#807](https://github.com/mlc-ai/mlc-llm/pull/807), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440) |
| unpolar | **częściowa**: każdy prompt unpolar zaczyna się od tych samych 37 tokenów (około 154–161 ms na element na iPhonie), ale trzymanie ich stanu między elementami to zapisany stan sekwencji, którego PERF-08 zakazuje na iOS; na Macu nic tego nie blokuje |

**Problem.** W dawnym ChatModule (jedna rozmowa, jedna sekwencja) system prompt i przykłady few-shot z szablonu szły do prefillu dopiero razem z pierwszą wiadomością użytkownika, więc pierwsza odpowiedź czekała na oba prefille. PR #298: „The current system prompts are run after the first input, which may slow down the first reply, especially for RWKV model.”

**Mechanizm.**

1. [#298](https://github.com/mlc-ai/mlc-llm/pull/298): `LLMChat::ProcessSystemPrompts()` to `PrefillStep("")` wołane zaraz po załadowaniu modelu i po `/reset`. System prompt trafia do KV cache, zanim użytkownik cokolwiek wpisze. `PrefillStep` dokleja wiadomość użytkownika tylko dla niepustego wejścia, więc pierwsza prawdziwa tura liczy prefill tylko nowej wiadomości.
2. [#807](https://github.com/mlc-ai/mlc-llm/pull/807): prefill system promptu bez losowania tokenu (`decode_next_token=false`), bo „In some cases, the model may produce a single EOS token for system prompt and cause assertion errors”.
3. [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440) usunął `cpp/llm_chat.cc`. W HEAD nie ma odpowiednika w `cpp/serve` ani w silniku JSON FFI. W MLCEngine wspólny prefiks obsługuje radix prefix cache ([T12](#t12-prefix-cache-na-stronicowanym-radix-tree)), który reużywa KV system promptu między żądaniami zamiast liczyć go z góry. Dla hybryd takich jak Qwen3.5 jest on od #3579 wyłączony.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Technika przesuwa opóźnienie, a nie usuwa pracy: system prompt i tak liczy się raz na załadowanie i reset, a praca idzie na marne, jeśli użytkownik nic nie napisze. Policzony prefiks służy tylko następnej turze tej samej rozmowy. Dla stanu rekurencyjnego (RWKV) działa, bo prefiks jest na początku i rozmowa tylko dopisuje tokeny, więc nic nie trzeba cofać.

**Jak przenieść do innych silników.** Stały początek każdego promptu policzyć w czasie bezczynności po załadowaniu i zachować jego stan. W modelu z rekurencją stan po prefiksie musi być osobną sekwencją albo snapshotem, z którego każdy nowy prompt startuje kopią.

**Przydatność dla unpolar.** Częściowa. Każdy prompt unpolar zaczyna się od tych samych 37 tokenów: szablon czatu, wiadomość systemowa i nagłówek `State:` (M24). Interpretacja: przy 230–240 tokenach/s prefillu batch 1 na iPhone Air (D34 §34.3) to około 154–161 ms z 1 339 ms na element. MLC liczy prefiks raz na rozmowę, a unpolar musiałby startować od niego przy każdym elemencie. To wymaga trzymania stanu prefiksu jako osobnej, stałej sekwencji i kopiowania go `llama_memory_seq_cp` do sekwencji elementu. Na iOS zderza się to z zakazem zapisanego stanu sekwencji (PERF-08). Zderza się też z marginesem 11,1 MB, bo kolejny slot stanu rekurencyjnego to (Interpretacja) około 20,20 MB ([T19](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)). Połączone z krokiem z [T30](#t30-fork-sekwencji-wspólne-strony-prefiksu-kopia-jednej-strony-i-generacja-wielu-odpowiedzi) (pytanie w sekwencji elementu) prefiks zająłby zwolniony slot, więc `n_seq_max` zostałby 2 jak dziś (Interpretacja). Zysk rzędu 12% czasu elementu mógłby uzasadnić rozmowę o PERF-08. Na Macu (limit 730 MB, dziś 330,6 MB) nic tego nie blokuje. Kroki:

1. Na Macu sprawdzić, że tokenizacja całego promptu daje na granicy 37 tokenów te same tokeny co osobno prefiks i reszta.
2. W `BasalRuntime` na Macu: po załadowaniu prefill 37 tokenów w osobnej sekwencji (`n_seq_max` o jeden większy). Przed każdym elementem `llama_memory_seq_cp` z niej do sekwencji elementu, potem prefill tylko tekstu elementu od pozycji 37.
3. Zmierzyć na Macu trzy świeże procesy: ms na element, pik `phys_footprint`, odczyty w granicy 0,01 od stock b12110 (inny podział na ubatche też przesuwa odczyty: `n_ubatch` 64 wobec 128 o 1,781e-03). Na iOS wrócić do tematu dopiero po decyzji w sprawie PERF-08.

### T61. Sampling na CPU dla batcha: jedna kopia z urządzenia i wątek na sekwencję

![T61: Sampling na CPU dla batcha: jedna kopia z urządzenia i wątek na sekwencję](mlc-ai--mlc-llm/t61.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`c8ca245fff1f`](https://github.com/mlc-ai/mlc-llm/commit/c8ca245fff1fcc65695fb575e728008463e72c9a) wprowadzenie: jedna kopia D2H całego batcha do bufora wielokrotnego użytku, [`974f24ac2d81`](https://github.com/mlc-ai/mlc-llm/commit/974f24ac2d8125c271a0c09a2fa4f38fd029e512) wprowadzenie: API batchowe i OpenMP po sekwencjach, [`153d97b2c240`](https://github.com/mlc-ai/mlc-llm/commit/153d97b2c240e394139830906e3a888211125ef0) pula wątków TVM zamiast OpenMP, [`e30a457a8369`](https://github.com/mlc-ai/mlc-llm/commit/e30a457a8369f64cb38de1cc6357db23aacf349b) usunięcie softmaxu na CPU, [`d7c5a6e300d9`](https://github.com/mlc-ai/mlc-llm/commit/d7c5a6e300d9d30bdddddfeadce1ce23744ba02b) rozszerzenie: renormalizacja top-p na CPU, [`61f56230c649`](https://github.com/mlc-ai/mlc-llm/commit/61f56230c64943a287000bfbc88d920d5f38b1e1) strojenie: brak renormalizacji przy top_p = 1, [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) target `llvm`: prawdopodobieństwa bez kopii |
| PR | [#1187](https://github.com/mlc-ai/mlc-llm/pull/1187), [#1232](https://github.com/mlc-ai/mlc-llm/pull/1232), [#1270](https://github.com/mlc-ai/mlc-llm/pull/1270), [#1828](https://github.com/mlc-ai/mlc-llm/pull/1828), [#2201](https://github.com/mlc-ai/mlc-llm/pull/2201), [#2528](https://github.com/mlc-ai/mlc-llm/pull/2528), [#3116](https://github.com/mlc-ai/mlc-llm/pull/3116) |
| unpolar | **brak**: unpolar nie próbkuje i liczy jedną sekwencję naraz, a równoległość tego samplera jest tylko po sekwencjach |

**Problem.** Pierwszy sampler serwujący kopiował z urządzenia osobny wycinek logitów dla każdego tokenu i przetwarzał sekwencje jedna po drugiej. Przy dużym batchu to wiele małych kopii D2H (z urządzenia na hosta) i jeden zajęty rdzeń CPU.

**Mechanizm.** Stan w HEAD (`cpp/serve/sampler/cpu_sampler.cc`):

1. `CPUSampler::CopyProbsToCPU` robi jeden `CopyFromTo` całej macierzy (n, V) float32 do `probs_host_`, którego pojemność w wierszach zaczyna się od 32 i rośnie dwukrotnie. Gdy model liczy na CPU, tensor jest użyty w miejscu, bez kopii (#3116).
2. `BatchSampleTokensImpl` i `BatchRenormalizeProbsByTopP` wołają `parallel_for_with_threading_backend` (shim w `cpp/support/threading_backend.h` nad `TVMBackendParallelLaunch`) z jednym zadaniem na sekwencję. Zakres jednego elementu wykonuje się w wątku wywołującym. [#1232](https://github.com/mlc-ai/mlc-llm/pull/1232) używał OpenMP i flag `-O3 -fopenmp -ffast-math -march=native`; #1270 zamienił OpenMP na pulę TVM ([T27](#t27-wątki-hosta-pula-tvm-zamiast-openmp-limit-współbieżności-i-wątek-pętli-silnika)), a w HEAD z flag zostało `-ffast-math`.
3. `SampleTopPFromProb` dla jednej sekwencji: przy `top_p == 0` argmax z wczesnym wyjściem, gdy pozostała masa nie przekracza bieżącego maksimum; przy `top_p >= 1 - 1e-5` liniowy skan odwrotnej dystrybuanty; w pozostałych przypadkach tylko tokeny z p ≥ top_p/1024 („by pigeonhole principle we will get at most 1024 elements / usually it is much less ... (order of 10 - 20)”), sortowanie tego podzbioru, zwrot pierwszego tokenu, gdy u < p0/top_p, i pełne sortowanie tylko wtedy, gdy przefiltrowana masa jest mniejsza niż top_p.
4. `RenormalizeProbByTopP` ([#2201](https://github.com/mlc-ai/mlc-llm/pull/2201)) dzieli wiersz progami top_p/256, top_p/8192 i 0, zatrzymuje się na pierwszym progu, przy którym górna część osiąga top_p, sortuje tylko ją, zeruje resztę i dzieli przez zachowaną sumę. [#2528](https://github.com/mlc-ai/mlc-llm/pull/2528) wychodzi od razu przy `top_p == 1.0`.
5. Softmax na CPU, który zrównoleglił #1232, usunął [#1828](https://github.com/mlc-ai/mlc-llm/pull/1828); od tego czasu prawdopodobieństwa zawsze liczy `softmax_with_temperature` na urządzeniu modelu ([T24](#t24-przetwarzanie-logitów-na-urządzeniu-bias-kary-i-maska-gramatyki)).

Sampler CPU obsługuje w HEAD ROCm, OpenCL i CPU (`llvm`); wcześniej także CUDA (do 2024-03-12), Vulkan (do 2024-05-24) i Metal (do 2025-09-25), zanim dostały sampler GPU ([T9](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Pełny wiersz (n, V) float32 trafia na hosta w każdym kroku; przy V = 128k to 512 KB na sekwencję. Równoległość jest tylko po sekwencjach, więc batch 1 (czat na urządzeniu) nic nie zyskuje. Filtr top_p/1024 daje wynik dokładny dzięki ścieżce zapasowej, ale jego koszt zależy od kształtu rozkładu.

**Jak przenieść do innych silników.** Jedna kopia całego batcha do bufora, który rośnie potęgami dwójki, zamiast kopii na token; jedno zadanie puli wątków na sekwencję. Na CPU top-p nie musi sortować słownika: wystarczy odciąć tokeny poniżej top_p/1024 i posortować kilkanaście pozostałych, a argmax może skończyć, gdy reszta masy nie przebije maksimum.

**Przydatność dla unpolar.** Brak. unpolar nie próbkuje: softmax obejmuje kilka logitów kodów opcji, więc filtr top-p i wczesne wyjście argmaxu nie mają czego skrócić. unpolar liczy też jedną sekwencję naraz, a równoległość tego samplera jest tylko po sekwencjach. Kopii z urządzenia nie ma: na iOS llama.cpp liczy na CPU, tak jak MLC na targecie `llvm`.

### T62. Top-p przez wyszukiwanie pivota zamiast sortowania

![T62: Top-p przez wyszukiwanie pivota zamiast sortowania](mlc-ai--mlc-llm/t62.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`93c560b470a5`](https://github.com/mlc-ai/mlc-llm/commit/93c560b470a5e4c8105eddd34e0cc118d2b9d9e6) wprowadzenie: opy TIR `top_p_pivot` i `top_p_renorm`, [`c166a900a86b`](https://github.com/mlc-ai/mlc-llm/commit/c166a900a86b7c6ce2d7b3599030df5bddfd85fd) integracja: `renormalize_by_top_p` na pivotach, potem sampling z top_p = 1 |
| PR | [#2221](https://github.com/mlc-ai/mlc-llm/pull/2221), [#2272](https://github.com/mlc-ai/mlc-llm/pull/2272) |
| unpolar | **brak**: unpolar nie stosuje top-p ani samplingu, a kernel działa na blokach wątków GPU, których na iOS nie ma |

**Problem.** Top-p (nucleus sampling) zostawia najmniejszy zbiór najbardziej prawdopodobnych tokenów o łącznej masie co najmniej top_p. Zwykła implementacja sortuje cały wiersz prawdopodobieństw (argsort po V elementach), a na GPU sortowanie dużego słownika jest drogie.

**Mechanizm.** Op w `python/mlc_llm/op/top_p_pivot.py`, wywołanie w `gpu_sampler.cc` (`BatchRenormalizeProbsByTopP`):

1. Jeden blok wątków na wiersz prawdopodobieństw, TX = min(1024, maksimum wątków targetu). Pivot t jest poprawny, gdy suma lsum(t) wszystkich p ≥ t spełnia lsum ≥ top_p oraz top_p > lsum − cmin·lmin, gdzie lmin to najmniejsze zachowane p, a cmin jego liczność. Czyli: po usunięciu najmniejszych zachowanych tokenów masa spadłaby poniżej top_p.
2. Każda iteracja przechodzi wiersz raz i liczy lsum, lmin i cmin dla trzech kandydatów naraz (pN = 3), redukcjami w obrębie bloku. Co K = 32 kroki sprawdza, czy masa jeszcze niewidziana (1 − total_sum) jest mniejsza od najmniejszego pivota, i wtedy kończy przejście wcześniej.
3. Gdy żaden kandydat nie jest poprawny, przedział [R, L] (start L = 1 − top_p, R = 1e-7) się zawęża i trzy nowe pivoty rozkładane są w nim równomiernie. Pętla trwa do L − R ≤ 1e-7.
4. Pivoty startowe liczy host: gdy 1 − top_p ≥ 0,02, `[min(1 - top_p, 0.5), 0.02, 0.01]`, inaczej `[1 - top_p, (1 - top_p)/2, (1 - top_p)/4]`; top_p jest ograniczone od dołu do 1e-5. W HEAD `num_top_p_cutoff_pivots_ = 3`.
5. `top_p_renorm` (512 bloków rozłożonych na batch) zapisuje p/lsum dla p ≥ pivot, a 0 dla reszty. Wiersz po renormalizacji trafia do zwykłego multinomial albo do FlashInfer ([T9](#t9-sampler-na-gpu-cuda-vulkan-metal-i-webgpu)), już z top_p = 1, więc sortowanie odpada; argsort zostaje tylko dla logprobs.

Targety: tam, gdzie pass dołącza `renormalize_by_top_p`, czyli CUDA, Vulkan i Metal. WebGPU dostaje tylko argsort i `sample_with_top_p`. ROCm, OpenCL i `llvm` używają `RenormalizeProbByTopP` z samplera CPU, który robi to samo progami top_p/256 i top_p/8192 ([T61](#t61-sampling-na-cpu-dla-batcha-jedna-kopia-z-urządzenia-i-wątek-na-sekwencję)).

**Efekt.**

- #2272 (CUDA, bez modelu i liczb): „whose performance is a few times faster than the current sort-based top-p sampling on CUDA.”

**Koszty i ograniczenia.** Przy płaskim rozkładzie potrzeba kilku pełnych przejść po słowniku. Tokeny o tej samej wartości co pivot zostają zachowane razem. Wynik zgadza się z top-p liczonym przez sortowanie tylko z dokładnością przedziału 1e-7.

**Jak przenieść do innych silników.** Zamiast sortować V elementów, szukać progu: kilka kandydatów na jedno przejście, redukcje sumy i minimum, zawężanie przedziału, potem maska i renormalizacja. Po renormalizacji sampling idzie najtańszą ścieżką (multinomial bez sortowania).

**Przydatność dla unpolar.** Brak. unpolar nie stosuje top-p ani samplingu: liczy softmax float32 po kilku logitach kodów opcji i czyta prawdopodobieństwa, więc nie ma czego obcinać ani sortować. Kernel jest napisany dla bloków wątków GPU, a iOS liczy tylko na CPU.

### T63. Maska tokenów gramatyki liczona z góry dla stanów, później XGrammar

![T63: Maska tokenów gramatyki liczona z góry dla stanów, później XGrammar](mlc-ai--mlc-llm/t63.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`bcb9b6a33a67`](https://github.com/mlc-ai/mlc-llm/commit/bcb9b6a33a672a70d760c9a8b03234124aab50c4) wprowadzenie: matcher gramatyki z preprocessingiem gramatyki i tablicy tokenów, [`5f2a06e5508e`](https://github.com/mlc-ai/mlc-llm/commit/5f2a06e5508eba19bfd5e9156ddad8b88329f7e6) włączenie do generacji (JSON), [`448c5c408659`](https://github.com/mlc-ai/mlc-llm/commit/448c5c408659e45cbd1d351a6e4ec2a2ab3bed2e) rozszerzenie: gramatyki ogólne, [`bc6e3eddbd09`](https://github.com/mlc-ai/mlc-llm/commit/bc6e3eddbd0979d365d8f8586c2c88d480bc1699) strojenie: refaktor pod słownik 128k LLaMA-3, [`9214f71f78fa`](https://github.com/mlc-ai/mlc-llm/commit/9214f71f78fa4e4ee19db28274654e909686d472) zastąpienie: silnik przeniesiony do XGrammar |
| PR | [#1801](https://github.com/mlc-ai/mlc-llm/pull/1801), [#1867](https://github.com/mlc-ai/mlc-llm/pull/1867), [#1917](https://github.com/mlc-ai/mlc-llm/pull/1917), [#2335](https://github.com/mlc-ai/mlc-llm/pull/2335), [#3015](https://github.com/mlc-ai/mlc-llm/pull/3015) |
| unpolar | **brak**: unpolar nie generuje tekstu; dozwolone odpowiedzi to stały zbiór kilku kodów opcji, których logity czyta wprost z ostatniej pozycji |

**Problem.** Wyjście ograniczone gramatyką (np. JSON zgodny ze schematem) wymaga przed każdym krokiem decode maski tokenów, które gramatyka dopuszcza. Sprawdzenie każdego z V tokenów (128k w LLaMA-3) wobec stanu automatu w każdym kroku kosztowałoby więcej niż sam sampling.

**Mechanizm.**

1. [#1801](https://github.com/mlc-ai/mlc-llm/pull/1801): `GrammarStateMatcher` to „an effecient implementation of non-deterministic pushdown automata (NPDA)”, czyli automat ze stosem dopasowujący znaki do gramatyki EBNF. `CreateInitContext(grammar, token_table)` przetwarza z góry gramatykę razem z tablicą tokenów, a `FindNextTokenBitmask` wypełnia maskę (ceil(vocab_size/32),) uint32. Matcher umie cofnąć kilka tokenów (rollback). [#1867](https://github.com/mlc-ai/mlc-llm/pull/1867) włączył go do generacji (`response_format` typu `json_object`), a [#1917](https://github.com/mlc-ai/mlc-llm/pull/1917) rozszerzył na ogólne gramatyki.
2. Po [#2335](https://github.com/mlc-ai/mlc-llm/pull/2335): dla każdej pozycji w regule gramatyki (RulePosition) kontekst początkowy dzieli z góry leksykograficznie posortowaną tablicę tokenów (sortowanie zwiększa reuse wspólnych prefiksów) na tokeny przyjmowane, odrzucane i niepewne. W czasie działania sprawdzane są tylko niepewne, wobec stosu rodzica.
3. #2335 dopasowuje bajt po bajcie, więc obsługuje tokeny będące niepełnymi znakami UTF-8. Dla każdej pozycji zapisuje krótszą z list (przyjmowane albo odrzucane) albo bitset przyjmowanych, gdy obie listy przekraczają `USE_BITSET_THRESHOLD = 200`. Asercje lookahead `(= ...)` pozwalają rozstrzygnąć więcej tokenów już w preprocessingu; wbudowaną gramatykę JSON przepisano z ich użyciem.
4. Maskę (V/32 słów na żądanie) liczy CPU, a na urządzeniu nakłada ją `apply_bitmask_inplace` ([T24](#t24-przetwarzanie-logitów-na-urządzeniu-bias-kary-i-maska-gramatyki)). Konteksty początkowe są cache'owane (`GrammarInitContextCache`).
5. [#3015](https://github.com/mlc-ai/mlc-llm/pull/3015) usunął `cpp/grammar/*` i przeniósł silnik do submodułu `3rdparty/xgrammar`, który jest „basically the same as our current version, but more modularized and robust”. W HEAD `RequestModelStateNode::GetNextTokenBitmask` woła `GetNextTokenBitmask` z XGrammar; dalszy rozwój jest w repozytorium xgrammar, poza tą historią.

**Efekt.**

- #1801 (gramatyka JSON, tokenizer LLaMA, sprzęt niepodany): „`<16 us` for finding all possible tokens in LLaMA tokenizer for a grammar matcher state”; „`380 us` for matching a string with 3.8k characters (~0.1us/char)”.
- #2335 (Ryzen 5900X, jeden wątek, słownik LLaMA-3): „For JSON, finding mask requires <30us on 5900X with single thread. The uncertain tokens is <30 in most cases.” To samo zdanie podaje dla JSON schema.

**Koszty i ograniczenia.** Preprocessing kosztuje czas i pamięć dla każdej pary gramatyka–tokenizer, stąd cache. Maska jest liczona szeregowo dla każdego żądania na CPU w pętli silnika i kopiowana H2D w każdym kroku. #1917 ostrzega, że przy gramatykach z głębokim zagnieżdżeniem „the performance will significantly decrease”.

**Jak przenieść do innych silników.** Przed generacją przetworzyć stany gramatyki razem ze słownikiem i zapamiętać dla każdego stanu tokeny przyjmowane, odrzucane i niepewne; w kroku decode sprawdzać tylko niepewne (zwykle poniżej 30 według #2335) i nakładać bitset przed softmaxem. Dziś to samo daje gotowy XGrammar.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tekstu, więc nie ma kroków decode, przed którymi trzeba liczyć maskę. Odpowiedź to wybór jednego z kilku kodów opcji, znanych przed prefillem; unpolar czyta ich logity wprost z wiersza ostatniej pozycji i liczy po nich softmax float32. Automat ze stosem i maska po 40 000 tokenach słownika `pico-t` niczego tu nie dodają.

### T64. Jump-forward decoding przy wyjściu ograniczonym gramatyką

![T64: Jump-forward decoding przy wyjściu ograniczonym gramatyką](mlc-ai--mlc-llm/t64.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`42f146d49586`](https://github.com/mlc-ai/mlc-llm/commit/42f146d495862f36144a7bbe9a3e966c513e1e36) wprowadzenie: `FindJumpForwardString`, akcja `BatchJumpForward`, retokenizacja i metryki, [`9214f71f78fa`](https://github.com/mlc-ai/mlc-llm/commit/9214f71f78fa4e4ee19db28274654e909686d472) przeniesienie `FindJumpForwardString` do XGrammar |
| PR | [#2551](https://github.com/mlc-ai/mlc-llm/pull/2551), [#3015](https://github.com/mlc-ai/mlc-llm/pull/3015) |
| unpolar | **brak**: unpolar nie ma kroków decode do pominięcia; cały znany tekst (szablon, element, pytanie) i tak trafia do modelu jako prefill |

**Problem.** Przy wyjściu ograniczonym gramatyką ([T63](#t63-maska-tokenów-gramatyki-liczona-z-góry-dla-stanów-później-xgrammar)) duża część tekstu jest wymuszona: klucze JSON, cudzysłowy, dwukropki, literały. Zwykły decode i tak liczy dla każdego takiego tokenu osobny forward, a sampling wybiera jedyny dopuszczalny token.

**Mechanizm.** [#2551](https://github.com/mlc-ai/mlc-llm/pull/2551) przenosi metodę opisaną na blogu LMSYS (`lmsys.org/blog/2024-02-05-compressed-fsm`):

1. Akcja `BatchJumpForward` (`cpp/serve/engine_actions/batch_jumpforward.cc`, w trybie normalnym między prefillem a decode) przed każdym decode pyta matcher o najdłuższy ciąg wymuszony przez gramatykę, czyli taki, w którym każdy wierzchołek stosu dopuszcza dokładnie jeden następny bajt.
2. Ciąg jest doklejany do zdetokenizowanego końca wyjścia, a ostatnie do `MAX_ROLLBACK_TOKENS_ = 10` tokenów jest tokenizowanych ponownie. Tokeny, które się zmieniły, są cofane, a nowe zatwierdzane z prawdopodobieństwem 1.0 bez wywołania modelu.
3. Ostatni token wymuszonego ciągu jest pomijany, gdy jest prefiksem innego tokenu („prefix token”), bo „it's highly possible that it will be rolled back in the next decode stage”.
4. Następny `BatchDecode` podaje wszystkie oczekujące tokeny sekwencji jednym forwardem (`BatchPrefill`, gdy któraś długość przekracza 1) i po samplingu znów retokenizuje koniec (`require_retokenization_in_next_decode`).
5. Akcja wymaga 10 wolnych stron KV na żądanie (`MAX_AVG_JUMPFORWARD_PAGES_PER_REQUEST`), inaczej silnik wywłaszcza żądania. Jest pomijana, gdy żądanie chce logprobs, i nie działa w trybie speculative decoding. `GrammarExecutionMode::kJumpForward` jest domyślne przy każdej gramatyce. Od [#3015](https://github.com/mlc-ai/mlc-llm/pull/3015) akcja woła `mstate->grammar_matcher->FindJumpForwardString()` z XGrammar; reszta jest w HEAD bez zmian.

**Efekt.**

- #2551, „Platform: AMD Ryzen 9 5900X, NVIDIA 3080 10G”, schemat Pydantic `Product`, model niepodany; `"decode_tokens_per_s"` bez i z jump-forward:
  - batch 1: `132.2926785010378` → `182.58591850246378` (`"jump_forward_tokens_sum": 28` z `"completion_tokens_sum": 68`);
  - batch 4: `286.5988546470984` → `388.71694415405966`;
  - batch 8: `331.1533573475325` → `499.5694990767436`;
  - batch 16: `460.8853398080531` → `758.4363246533227`.
- Interpretacja: przy batchu 1 28 z 68 tokenów (41%) powstało bez forwardu modelu, a przepustowość wzrosła 1,38 razy.

**Koszty i ograniczenia.** Retokenizacja może dać inne granice tokenów niż zwykły decode. Zysk zależy od udziału wymuszonego tekstu w wyjściu. Każdy krok dokłada pracę tokenizera na CPU, a każde żądanie rezerwuje strony KV na wymuszone tokeny.

**Jak przenieść do innych silników.** W generacji z gramatyką: po każdym kroku zapytać automat o ciąg wymuszony, dopisać go bez wywołania modelu, retokenizować ostatnie kilka tokenów do postaci kanonicznej i policzyć nowe tokeny razem z następnym krokiem jednym forwardem.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tekstu: szablon czatu, element i pytanie z opcjami są znane przed wywołaniem i trafiają do modelu jako prefill, po którym unpolar czyta logity kodów opcji z ostatniej pozycji. Jump-forward zamienia wymuszone tokeny decode w prefill, a w unpolar wszystkie tokeny już są prefillem.

### T65. Wyszukiwanie stop stringów algorytmem KMP

![T65: Wyszukiwanie stop stringów algorytmem KMP](mlc-ai--mlc-llm/t65.svg)

| | |
| --- | --- |
| Kategoria | `serving-io` |
| Commity | [`a81e9248e4d8`](https://github.com/mlc-ai/mlc-llm/commit/a81e9248e4d8d48502b535e086be80e7dafa2cc6) wprowadzenie: `StopStrHandler` z KMP w silniku zamiast we frontendzie, [`4aa70d6d9f7f`](https://github.com/mlc-ai/mlc-llm/commit/4aa70d6d9f7f25284f5be0cd5dee30550c2ef179) strojenie: tablica tokenów jako `std::vector` zamiast `std::unordered_map` |
| PR | [#1711](https://github.com/mlc-ai/mlc-llm/pull/1711), [#1713](https://github.com/mlc-ai/mlc-llm/pull/1713) |
| unpolar | **brak**: unpolar nic nie generuje i nie ma stop stringów; czyta logity kodów opcji na ostatniej pozycji pytania |

**Problem.** Przed [#1711](https://github.com/mlc-ai/mlc-llm/pull/1711) stop stringi sprawdzał frontend w Pythonie po zdekodowaniu UTF-8 i zawsze wstrzymywał ostatni fragment tekstu o długości stop stringu. Opis PR: „This algorithm is not optimal though, since it may delay the response time for a request til the first token, due to the string suffix cache.”

**Mechanizm.**

1. #1711 przenosi obsługę do silnika C++. Każde żądanie dostaje `StopStrHandler`, który dla każdego stop stringu buduje tablicę częściowych dopasowań KMP (`CreatePartialMatchTable`, algorytm Knutha-Morrisa-Pratta: po niedopasowaniu wiadomo, od jakiej długości dopasowania kontynuować, bez cofania się w tekście).
2. `Put(token_id)` bierze bajty tokenu z tablicy tokenów i przepuszcza je przez automat każdego stop stringu. Dla każdego bajtu liczy, ile znaków na pewno nie należy do żadnego możliwego dopasowania (`cutoff_length`), i od razu oddaje tokeny, które w całości mieszczą się w tym prefiksie. Wstrzymane zostają tylko tokeny pokrywające bieżące częściowe dopasowanie.
3. Po pełnym dopasowaniu `Put` oddaje tokeny sprzed początku stop stringu i ustawia `stop_triggered_`. `RequestState::GetReturnTokenIds` (później `GetDeltaRequestReturn`) woła `Put` dla każdego zatwierdzonego tokenu, potem sprawdza stop token ids; przy zatrzymaniu z powodu długości `Finish()` oddaje wstrzymane tokeny.
4. [#1713](https://github.com/mlc-ai/mlc-llm/pull/1713): „Given the token table is continuous, there is no need to use `std::unordered_map<int32_t, std::string>` as the token table type, and we can switch to use `std::vector`.” `Put` indeksuje tablicę wprost.

W HEAD: `cpp/tokenizers/streamer.cc`, `CreatePartialMatchTable` i `StopStrHandlerObj::Put(token_id, std::vector<int64_t>*)`; bez stop stringów `Put` od razu zwraca token.

**Efekt.** Commity i PR nie podają pomiarów. PR pisze tylko: „The stop string is validated to be efficient, as tested in `tests/python/support/test_streamer.py`.”

**Koszty i ograniczenia.** Koszt na token to liczba bajtów tokenu razy liczba stop stringów. Tokeny pokrywające częściowe dopasowanie czekają, aż przestaną nim być. Dopasowanie działa na surowych bajtach tokenów, przed składaniem UTF-8.

**Jak przenieść do innych silników.** Automat KMP na stop string, karmiony bajtami tokenów w pętli silnika, i wstrzymywanie tylko najdłuższego żywego częściowego dopasowania zamiast stałego okna o długości stop stringu.

**Przydatność dla unpolar.** Brak. unpolar nie generuje żadnego tokenu: po prefillu pytania liczy softmax float32 po logitach kodów opcji na ostatniej pozycji. Stop stringi i opóźnienie strumieniowania tekstu w tym obciążeniu nie występują.

### T66. Presety optymalizacji O0–O3 włączane zależnie od targetu

![T66: Presety optymalizacji O0–O3 włączane zależnie od targetu](mlc-ai--mlc-llm/t66.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`a4279e37319b`](https://github.com/mlc-ai/mlc-llm/commit/a4279e37319b9a3a0a670754a6800a2c02fe9de7) wprowadzenie: `OptimizationFlags`, presety O0–O3 i `--opt`, [`0a253741dbd6`](https://github.com/mlc-ai/mlc-llm/commit/0a253741dbd647660acbe95b152263fc7025ac28) przeniesienie do `flags_optimization.py` razem z pipeline'em `mlc_llm`, [`2761e6ed1974`](https://github.com/mlc-ai/mlc-llm/commit/2761e6ed1974e8f81d26d2c6196f7911ed5d7769) FlashInfer w O2, [`102592697d29`](https://github.com/mlc-ai/mlc-llm/commit/102592697d29398f792c34d67544c4ed07450180) poprawka: `cudagraph` tylko na CUDA, [`c4d337d94e6a`](https://github.com/mlc-ai/mlc-llm/commit/c4d337d94e6ad064b382ef94570059239a41a2c5) CUDA graphs w O2, [`3c7a6d52eb92`](https://github.com/mlc-ai/mlc-llm/commit/3c7a6d52eb92045fd9f70e03ab1142daad6733cc) O3: IPC all-reduce `AUTO`, [`3869fa1531fc`](https://github.com/mlc-ai/mlc-llm/commit/3869fa1531fc7b6edf30cb1b891fdabf3c10b62d) `cublas_gemm` także na ROCm, [`e283cd09ac37`](https://github.com/mlc-ai/mlc-llm/commit/e283cd09ac3793eb7471030af4f6b4fb4abf8c97) JIT przyjmuje własny `opt`, [`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be) O2: IPC all-reduce `AUTO` (przy MicroServing), [`6faf68e92489`](https://github.com/mlc-ai/mlc-llm/commit/6faf68e924899147fd83d10b9c7c8183a4b2d7e1) revert w O2: z powrotem `NONE` |
| PR | [#1123](https://github.com/mlc-ai/mlc-llm/pull/1123), [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150), [#1527](https://github.com/mlc-ai/mlc-llm/pull/1527), [#2433](https://github.com/mlc-ai/mlc-llm/pull/2433), [#2467](https://github.com/mlc-ai/mlc-llm/pull/2467), [#2706](https://github.com/mlc-ai/mlc-llm/pull/2706), [#2830](https://github.com/mlc-ai/mlc-llm/pull/2830), [#3032](https://github.com/mlc-ai/mlc-llm/pull/3032), [#3064](https://github.com/mlc-ai/mlc-llm/pull/3064), [#3081](https://github.com/mlc-ai/mlc-llm/pull/3081) |
| unpolar | **brak**: presety przełączają tylko mechanizmy CUDA i ROCm (FlashInfer, cuBLAS/hipBLAS, CUTLASS, FasterTransformer, CUDA graphs, IPC all-reduce), więc na Metalu i CPU, dla modelu na jednym urządzeniu, O0–O3 dają te same kernele |

**Problem.** MLC ma kilka opcjonalnych optymalizacji, które działają tylko na niektórych GPU i z niektórymi formatami wag. Użytkownik potrzebuje jednej nazwy z sensownymi wartościami domyślnymi, a kompilator nie może włączyć mechanizmu tam, gdzie da zły wynik.

**Mechanizm.**

1. [#1123](https://github.com/mlc-ai/mlc-llm/pull/1123): dataclass `OptimizationFlags` i `--opt` przyjmujące nazwę presetu albo `"klucz=0/1;..."`. Opis flagi: „O0 means no optimization, O2 means majority of them, and O3 represents extreme optimization that could potentially break the system.” Pierwsze presety: O0 nic, O1 `cutlass_norm`, O2 `cutlass_attn` + `cutlass_norm`, O3 dodatkowo `cudagraph`. [#1150](https://github.com/mlc-ai/mlc-llm/pull/1150) przeniósł klasę do osobnego pliku razem z pipeline'em `mlc_llm`.
2. Strojenie presetów: [#1527](https://github.com/mlc-ai/mlc-llm/pull/1527) włączył FlashInfer w O2 ([T10](#t10-flashinfer-jako-kernele-attention-i-kv-cache-na-cuda)), [#2467](https://github.com/mlc-ai/mlc-llm/pull/2467) CUDA graphs w O2 („since it is generally helpful”, [T14](#t14-cuda-graphs-dla-decode-i-weryfikacji-z-symbolicznym-przechwytywaniem)), [#2706](https://github.com/mlc-ai/mlc-llm/pull/2706) IPC all-reduce `AUTO` w O3 ([T36](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto)). [#3064](https://github.com/mlc-ai/mlc-llm/pull/3064) ustawił `AUTO` także w O2, a [#3081](https://github.com/mlc-ai/mlc-llm/pull/3081) cofnął to „for platform compatability”; przez 18 dni `AUTO` było domyślne. [#3032](https://github.com/mlc-ai/mlc-llm/pull/3032): „Prior to this PR, the JIT compilation always uses O2”.
3. `OptimizationFlags.update(target, quantization)` w HEAD (`interface/compiler_flags.py`): `flashinfer` tylko na CUDA z arch ≥ 80; `cublas_gemm` tylko na CUDA i ROCm ([#2830](https://github.com/mlc-ai/mlc-llm/pull/2830)) i tylko dla `q0f16`, `q0bf16`, `q0f32`, `e4m3`, `e5m2`; `cutlass`, `faster_transformer` i `cudagraph` tylko na CUDA. Sprawdzenie dla `cudagraph` dodał [#2433](https://github.com/mlc-ai/mlc-llm/pull/2433): „Otherwise, CUDA graph may be enabled for other backends and causes result error.”
4. HEAD: O0 wszystko wyłączone; O1 `cublas_gemm` + `faster_transformer` + `cutlass`; O2 `flashinfer` + `cublas_gemm` + `cudagraph` + `cutlass`; O3 to O2 + `faster_transformer` + IPC all-reduce `AUTO`. Domyślne `--opt` w `mlc_llm compile` i w JIT to O2. Fuzje dekwantyzacji, `FuseAddRMSNorm` (poza CPU), `LowBatchGemvSpecialize` i dlight nie mają flagi i działają zawsze.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Presety to menu zależne od targetu: na Metalu, Vulkanie, OpenCL, WebGPU i CPU `update()` zeruje wszystkie flagi poza strategią IPC all-reduce, której nie resetuje, ale która działa tylko przy tensor parallelism. O3 z założenia może coś zepsuć, a każda zmiana presetu O2 zmienia wynik każdej kompilacji bez jawnego `--opt` (#3064, #3081).

**Jak przenieść do innych silników.** Nazwane zestawy flag i jedno miejsce, które sprawdza każdą flagę wobec targetu i formatu wag i wyłącza nieobsługiwane. #2433 pokazuje, dlaczego to sprawdzenie musi być centralne.

**Przydatność dla unpolar.** Brak. Żadna flaga nie dotyczy CPU ani Metala, a ustawienia unpolar to flagi CMake llama.cpp i parametry kontekstu w `BasalRuntime`. Wybór flag budowania dla ARM to osobna sprawa karty O06, której ta technika nie dotyczy.

### T67. Narzędzia pomiarowe: benchmarki, EventTraceRecorder, NVTX i dump PrimFunc

![T67: Narzędzia pomiarowe: benchmarki, EventTraceRecorder, NVTX i dump PrimFunc](mlc-ai--mlc-llm/t67.svg)

| | |
| --- | --- |
| Kategoria | `tooling` |
| Commity | [`f985af319986`](https://github.com/mlc-ai/mlc-llm/commit/f985af319986695476412e0241bafe845d9a1489) wprowadzenie: `mlc_chat_cli --evaluate`, [`750d4ea1eaa8`](https://github.com/mlc-ai/mlc-llm/commit/750d4ea1eaa80689b54a11de9c9347f01f68b516) zastąpienie: `RawGenerate` i `benchmark_generate` z rozgrzewką, [`94e0109d7851`](https://github.com/mlc-ai/mlc-llm/commit/94e0109d78517a9df4ae7354f1da1ac4190a5c1d) wprowadzenie: dump PrimFunc do benchmarku kerneli, [`d0e4b48d3afb`](https://github.com/mlc-ai/mlc-llm/commit/d0e4b48d3afb6231aeccc8fe052c3add92c9d017) wprowadzenie: `Engine.generate` i benchmark opóźnienia, [`1e9aa3dcd988`](https://github.com/mlc-ai/mlc-llm/commit/1e9aa3dcd988bceb97ce047cd0bce774a67bf749) rozszerzenie: `ignore_eos`, [`76684c093f00`](https://github.com/mlc-ai/mlc-llm/commit/76684c093f002bd449e7683f74902c1f05e63c9e) wprowadzenie: `EventTraceRecorder`, [`f79687efc9e2`](https://github.com/mlc-ai/mlc-llm/commit/f79687efc9e2d829d3a9afeea3395bffcf96b3dc) rozszerzenie: `python -m mlc_chat bench`, [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) usunięcie dumpu PrimFunc ze starym flow, [`4255a451172f`](https://github.com/mlc-ai/mlc-llm/commit/4255a451172fdcaf3e9ea751eddc346071652663) wprowadzenie: zakresy NVTX, [`9f9436b6f7ef`](https://github.com/mlc-ai/mlc-llm/commit/9f9436b6f7ef7487c129f984c8a7784b70765296) rozszerzenie: start i stop profilera CUDA, [`a5e71b39374c`](https://github.com/mlc-ai/mlc-llm/commit/a5e71b39374c83cddb1bcd4bd1ea48104f6d2eca) usunięcie CLI `bench`, [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) usunięcie ChatModule z `benchmark_generate`, [`71828b03276c`](https://github.com/mlc-ai/mlc-llm/commit/71828b03276c86b51c583685009ed2dc33d3e4ef) wprowadzenie: `python/mlc_llm/bench`, [`95f8797971f3`](https://github.com/mlc-ai/mlc-llm/commit/95f8797971f3d1bb0baceb9df62afcf123df7929) przebudowa `mlc_llm.bench` |
| PR | [#612](https://github.com/mlc-ai/mlc-llm/pull/612), [#697](https://github.com/mlc-ai/mlc-llm/pull/697), [#738](https://github.com/mlc-ai/mlc-llm/pull/738), [#1084](https://github.com/mlc-ai/mlc-llm/pull/1084), [#1396](https://github.com/mlc-ai/mlc-llm/pull/1396), [#1399](https://github.com/mlc-ai/mlc-llm/pull/1399), [#1564](https://github.com/mlc-ai/mlc-llm/pull/1564), [#1928](https://github.com/mlc-ai/mlc-llm/pull/1928), [#2043](https://github.com/mlc-ai/mlc-llm/pull/2043), [#2148](https://github.com/mlc-ai/mlc-llm/pull/2148), [#2375](https://github.com/mlc-ai/mlc-llm/pull/2375), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440), [#2474](https://github.com/mlc-ai/mlc-llm/pull/2474), [#2702](https://github.com/mlc-ai/mlc-llm/pull/2702) |
| unpolar | **brak**: to narzędzia pomiaru, a nie optymalizacje; benchmarki MLC mierzą po rozgrzewce tokeny na sekundę, a unpolar ms na element w trzech świeżych procesach, z pierwszym elementem włącznie |

**Problem.** Żeby porównywać implementacje kerneli i silnika, MLC potrzebował powtarzalnych liczb (PR #612: „We need to have a rigorous e2e speed benchmark to compare different implementations.”) oraz rozkładu czasu na etapy kroku silnika.

**Mechanizm.** Pięć narzędzi:

1. Benchmark jednej sekwencji: [#612](https://github.com/mlc-ai/mlc-llm/pull/612) dodał `--evaluate` z promptem z powtórzonego tokenu o id 2 i pomiarem każdego kroku decode z synchronizacją urządzenia; [#697](https://github.com/mlc-ai/mlc-llm/pull/697) zastąpił go `RawGenerate` (ignoruje stop tokeny) i `benchmark_generate` z jedną rozgrzewką. Wynik: prefill i decode w tokenach na sekundę. Zniknęło razem z ChatModule ([#2375](https://github.com/mlc-ai/mlc-llm/pull/2375), [#2440](https://github.com/mlc-ai/mlc-llm/pull/2440)).
2. Benchmarki serwowania: [#1084](https://github.com/mlc-ai/mlc-llm/pull/1084) (`benchmark_latency.py`: batch identycznych promptów, 3 pomiary po 1 rozgrzewce), [#1396](https://github.com/mlc-ai/mlc-llm/pull/1396) (`ignore_eos`, żeby wyjścia osiągały `max_tokens`), [#2474](https://github.com/mlc-ai/mlc-llm/pull/2474) i [#2702](https://github.com/mlc-ai/mlc-llm/pull/2702): `python -m mlc_llm.bench` z datasetami, współbieżnością, rozgrzewką i metrykami TTFT (czas do pierwszego tokenu) oraz czasu między tokenami. W HEAD: `python/mlc_llm/bench/`.
3. [#1399](https://github.com/mlc-ai/mlc-llm/pull/1399) `EventTraceRecorder`: `RECORD_EVENT(recorder, request_ids, "start X")` zapisuje znacznik czasu per żądanie (pod mutexem); `DumpJSON` zamienia pary „start”/„finish” na zdarzenia „B”/„E” formatu Chrome Trace. Włączane `enable_tracing`; wtedy LogitProcessor i sampler synchronizują urządzenie po kernelach. Jest w HEAD.
4. [#2043](https://github.com/mlc-ai/mlc-llm/pull/2043) i [#2148](https://github.com/mlc-ai/mlc-llm/pull/2148): `NVTXScopedRange` w akcjach silnika, wywołaniach modelu i samplerze GPU oraz endpointy `/debug/cuda_profiler_start` i `_end` dla okna nagrywania Nsight. W HEAD `cpp/support/nvtx.h` kompiluje się do niczego bez `MLC_NVTX_ENABLED`.
5. [#738](https://github.com/mlc-ai/mlc-llm/pull/738): przy `--debug-dump` każda PrimFunc modelu trafiała jako TVMScript z `DlightBench.register_bench_workload(...)` do `<artifact>/debug/<model>.py`, do benchmarku kerneli w zewnętrznym repozytorium dlight-bench. Usunięte ze starym flow ([#1928](https://github.com/mlc-ai/mlc-llm/pull/1928)).

Statyczny szacunek pamięci zapisywany w bibliotece modelu opisuje [T29](#t29-pojemność-kv-cache-liczona-z-pamięci-urządzenia-i-limit-32768-tokenów-na-metal); kompilację kerneli OpenCL przy ładowaniu, dodaną, żeby nie psuła benchmarków, [T55](#t55-opencl-kompilacja-wszystkich-programów-kerneli-przy-ładowaniu).

**Efekt.** Narzędzia niczego nie przyspieszają. Przykład wyjścia z PR #612 (Llama-2-7b-chat-hf-q4f16_1, biblioteka CUDA, `--eval-prompt-len 1024 --eval-gen-len=256`, GPU niepodane): „encoding-time=466.727ms”, „[i: 0] decoding-time=8.62598ms tok/s: 115.929.”, „[i: 32] decoding-time=8.40086ms tok/s: 119.178”.

**Koszty i ograniczenia.** Powtórzony token 2 i ignorowane stop tokeny dają powtarzalne długości, ale nie realistyczne wzorce attention. Włączony `EventTraceRecorder` dodaje synchronizacje i mutex, więc zmienia mierzony czas. `ignore_eos` służy tylko benchmarkom, a jest w publicznym API.

**Jak przenieść do innych silników.** Znaczniki „start”/„finish” per żądanie zrzucane do Chrome Trace to tani sposób, żeby zobaczyć, ile kroku zajmuje każdy etap; zakresy profilera warto kompilować warunkowo.

**Przydatność dla unpolar.** Brak. To narzędzia pomiaru, a nie technika przyspieszająca prefill na CPU iPhone'a. Benchmark jednej sekwencji MLC jest przy tym odwrotnością metody unpolar: rozgrzewka, sztuczny prompt, wynik w tokenach na sekundę. unpolar mierzy ms na prawdziwy element w trzech świeżych procesach, razem z pierwszym elementem procesu (karta O13), oraz pik `phys_footprint`. Zapożyczyć można co najwyżej format Chrome Trace dla własnej uprzęży pomiarowej.

## Ślepe zaułki i regresje

- **Baza strojenia i ręczny dispatch kerneli.** Pierwszy commit ([`cea09f2f5651`](https://github.com/mlc-ai/mlc-llm/commit/cea09f2f5651fab837109505cb9869ecf6a92b2a)) przepuszczał kernele przez bazę MetaSchedule i tablicę 6461 linii ręcznie planowanych kerneli, dopasowywanych po hashu struktury. Każda zmiana fuzji psuła dopasowanie bez ostrzeżenia ([`d4c96e16a311`](https://github.com/mlc-ai/mlc-llm/commit/d4c96e16a3118398172d404d502f3a12e79d98cc), [#486](https://github.com/mlc-ai/mlc-llm/pull/486): „some other mismatches might be hard to catch”). [`da7fe570a8bb`](https://github.com/mlc-ai/mlc-llm/commit/da7fe570a8bb1b2e9ad5665606e6bace9ec1dfab) ([#575](https://github.com/mlc-ai/mlc-llm/pull/575)) wyłączył dispatch: „Experiments show that the dispatching is less efficient than dlight on multiple platforms”, a [`502f6808b807`](https://github.com/mlc-ai/mlc-llm/commit/502f6808b8073b87e561817a5a80b50810ab47be) ([#670](https://github.com/mlc-ai/mlc-llm/pull/670)) usunął bazę bez regresji „on both RTX-4090 with CUDA and M1 Max MacStudio”. Lekcja: kilka reguł parametryzowanych targetem utrzymuje się łatwiej niż tablice strojenia per model i kształt, o ile reguły dorównują strojeniu ([T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli)).
- **Kernele Adreno usunięte i przywrócone.** [`cf883b01a1cf`](https://github.com/mlc-ai/mlc-llm/commit/cf883b01a1cf4cc6b07eb431ff248b87799ee96c) ([#910](https://github.com/mlc-ai/mlc-llm/pull/910)) usunął ręczne kernele dla Adreno, bo TVM dostał ogólniejsze reguły („As https://github.com/apache/tvm/pull/15730 merged”). Pięć miesięcy później [`5953ccec533a`](https://github.com/mlc-ai/mlc-llm/commit/5953ccec533ab6e2cff21339426ff6c26ca24a2e) ([#1536](https://github.com/mlc-ai/mlc-llm/pull/1536)) przywrócił je w nowej wersji, z wynikiem „Prefille: 30 toks/sec Decode  : 11 toks/sec” na Snapdragon Gen 2. Na mobilnym GPU generator harmonogramów nie dogonił ręcznych kerneli ([T53. Ręcznie planowane kernele dequantize i matmul dla Adreno](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno)).
- **Split + rotary w prefillu: revert, reland i usunięcie.** Rozszerzenie passu split + rotary na prefill ([`b9179cfdf02e`](https://github.com/mlc-ai/mlc-llm/commit/b9179cfdf02e041be15871b36e74400ab9001921), [#1033](https://github.com/mlc-ai/mlc-llm/pull/1033)) wycofano tego samego dnia ([`bfaa5b9c0c38`](https://github.com/mlc-ai/mlc-llm/commit/bfaa5b9c0c38b7930e3394585ba1de878be70907), [#1058](https://github.com/mlc-ai/mlc-llm/pull/1058)). Reland [`ece97b16916c`](https://github.com/mlc-ai/mlc-llm/commit/ece97b16916c28043072cf64ddd503f43b9e8691) ([#1125](https://github.com/mlc-ai/mlc-llm/pull/1125)) poprawił offset RoPE, który brał długość zapytania zamiast długości KV. Cały pass usunął [`cd84bed571b5`](https://github.com/mlc-ai/mlc-llm/commit/cd84bed571b583728fbf018bdd76d967e547ea49) ([#1493](https://github.com/mlc-ai/mlc-llm/pull/1493)) na rzecz kernela fused RoPE w TIR. Fuzja przez dopasowanie wzorca w grafie potrzebowała trzech poprawek, zanim w ogóle zadziałała we wszystkich ścieżkach ([T15. Fuzja RoPE: od passu split + rotary do RoPE przy zapisie do KV cache](#t15-fuzja-rope-od-passu-split--rotary-do-rope-przy-zapisie-do-kv-cache)).
- **Residual wliczony do all-reduce.** [`5902cc6624b8`](https://github.com/mlc-ai/mlc-llm/commit/5902cc6624b828858060654fbcad3eb7c5158179) ([#941](https://github.com/mlc-ai/mlc-llm/pull/941)) liczył `allreduce(out + residual / N)`, żeby zaoszczędzić jeden kernel po komunikacji. [`b01b06cddbf3`](https://github.com/mlc-ai/mlc-llm/commit/b01b06cddbf33824380b9548a67b04182f698eca) ([#1627](https://github.com/mlc-ai/mlc-llm/pull/1627)) wrócił w Llamie, Mistralu i Mixtralu do `allreduce(out) + residual`, bo dopiero wtedy dodawanie łączy się z następnym RMSNorm ([T37. Dodawanie residuala wliczone do all-reduce](#t37-dodawanie-residuala-wliczone-do-all-reduce), [T16. Fuzja dodawania residuala z RMSNorm w jednym kernelu](#t16-fuzja-dodawania-residuala-z-rmsnorm-w-jednym-kernelu)). Dwie fuzje wykluczały się nawzajem i wygrała ta, która działa także bez tensor parallelism.
- **FP8 wycofane i wprowadzone ponownie.** [`e9a4a0bf719a`](https://github.com/mlc-ai/mlc-llm/commit/e9a4a0bf719a7c4fd42b438cf9e159a1e8d72590) ([#2154](https://github.com/mlc-ai/mlc-llm/pull/2154)) dodał tryb e4m3 i typ przechowywania fp8. Dzień później wycofał go [`7d3f34e686ee`](https://github.com/mlc-ai/mlc-llm/commit/7d3f34e686ee64ffd207595043656ff88360d51f) ([#2158](https://github.com/mlc-ai/mlc-llm/pull/2158)), a [`9216467cda60`](https://github.com/mlc-ai/mlc-llm/commit/9216467cda604978c702ef336eb46f0e1afaf82b) ([#2161](https://github.com/mlc-ai/mlc-llm/pull/2161)) wprowadził go ponownie z wyjaśnieniem „previous CI error was due to latest relax package not being used in CI” ([T47. FP8 per-tensor W8A8: kalibracja skal aktywacji i GEMM FP8](#t47-fp8-per-tensor-w8a8-kalibracja-skal-aktywacji-i-gemm-fp8)). Powodem był CI, nie wydajność.
- **Formaty 8-bit bez następcy.** `q8f16_1` (int8, grupa 32, skala f16, czyli 8,5 bita na wagę, tyle co Q8_0) zniknął razem ze starym flow ([`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90), 2024-03-11), a flow SLM nie dostał żadnego formatu int8 dla wag ([T41. Formaty 8-bit q8f16_1 i q8f32 z dekwantyzacją w rejestrach, później usunięte](#t41-formaty-8-bit-q8f16_1-i-q8f32-z-dekwantyzacją-w-rejestrach-później-usunięte)).
- **Paged attention z vLLM i offload attention do CUTLASS.** Oba działały tylko na CUDA ([`fee2cb543459`](https://github.com/mlc-ai/mlc-llm/commit/fee2cb543459aaa65b95e50fcc6c0a3d70a74419), [`41172de16d62`](https://github.com/mlc-ai/mlc-llm/commit/41172de16d62a396a190fbe359d380d1e69ff765)). Zastąpił je `PagedKVCache` z przenośnymi kernelami TIR i FlashInfer na CUDA ([T3. Paged KV cache w TIR tworzony przez pass kompilatora](#t3-paged-kv-cache-w-tir-tworzony-przez-pass-kompilatora), [T4. Przenośne kernele paged attention w TIR i ich strojenie pod target](#t4-przenośne-kernele-paged-attention-w-tir-i-ich-strojenie-pod-target), [T44. Offload attention i normalizacji do CUTLASS i Flash Attention przez pattern rewrite](#t44-offload-attention-i-normalizacji-do-cutlass-i-flash-attention-przez-pattern-rewrite)).
- **All-reduce w O2 włączony i wyłączony.** Własny all-reduce na pamięci IPC trafił do domyślnego O3 ([`3c7a6d52eb92`](https://github.com/mlc-ai/mlc-llm/commit/3c7a6d52eb92045fd9f70e03ab1142daad6733cc), [#2706](https://github.com/mlc-ai/mlc-llm/pull/2706)), MicroServing ustawił AUTO także w O2 ([`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be)), a [`6faf68e92489`](https://github.com/mlc-ai/mlc-llm/commit/6faf68e924899147fd83d10b9c7c8183a4b2d7e1) ([#3081](https://github.com/mlc-ai/mlc-llm/pull/3081)) przywrócił NONE w O2 „for platform compatability” ([T36. Własne kernele all-reduce na pamięci IPC: one-shot, two-shot i AUTO](#t36-własne-kernele-all-reduce-na-pamięci-ipc-one-shot-two-shot-i-auto)).
- **Filtr cuBLAS i softmax z log2e.** Filtr z [`347222cfc158`](https://github.com/mlc-ai/mlc-llm/commit/347222cfc158e0a2cf28ac26e5de4f3e75d3778d) ([#2315](https://github.com/mlc-ai/mlc-llm/pull/2315), „Skip cublas dispatch for single batch”) działał odwrotnie niż tytuł: wyłączał cuBLAS we wszystkich funkcjach `batch_*`, a w `decode` jednej sekwencji go zostawiał. Cztery dni później naprawił to [`2bbbd52cde62`](https://github.com/mlc-ai/mlc-llm/commit/2bbbd52cde62aeed2d0a6f7975c5af81ba84da4a) ([#2343](https://github.com/mlc-ai/mlc-llm/pull/2343)) ([T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode)). Dwuetapowy softmax stracił trik z `exp2` i log2e ([`c0306602492c`](https://github.com/mlc-ai/mlc-llm/commit/c0306602492c8a6c89eb0dd679a0ef50f5313173), [#2269](https://github.com/mlc-ai/mlc-llm/pull/2269)), bo przy niskiej temperaturze był niestabilny numerycznie ([T23. Dwuetapowy softmax z temperaturą dla dużych słowników](#t23-dwuetapowy-softmax-z-temperaturą-dla-dużych-słowników)).
- **Limit wątków ustawiony dla jednego użytkownika puli.** [`d840de5a5ff6`](https://github.com/mlc-ai/mlc-llm/commit/d840de5a5ff6ea7d0edbee0e5db731c93ca4a73f) ([#1714](https://github.com/mlc-ai/mlc-llm/pull/1714)) ograniczył pulę wątków TVM do `min(max(rdzenie − 1, 1), max_num_sequence)`, „so that the disco processes will not be stuck by the CPU sampler”. Limit działał też bez tensor parallelism, czyli przy `max_num_sequence` 1 dawał jeden wątek. Pulę używał wtedy tylko sampler CPU, a [`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273) ([#2606](https://github.com/mlc-ai/mlc-llm/pull/2606)) bez podanego powodu zawęził limit do przypadku z kilkoma shardami. Interpretacja: od lutego 2025 roku na tej samej puli liczą kernele targetu CPU, więc gdyby limit został, spadłby na nie po cichu. Limit ustawiony pod jednego użytkownika wspólnej puli trzeba sprawdzać przy każdym nowym użytkowniku ([T27. Wątki hosta: pula TVM zamiast OpenMP, limit współbieżności i wątek pętli silnika](#t27-wątki-hosta-pula-tvm-zamiast-openmp-limit-współbieżności-i-wątek-pętli-silnika)).
- **Prefix cache i modele hybrydowe.** Qwen3.5 wszedł z prefix cache i dodatkowymi slotami stanu rekurencyjnego ([`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab)). [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) ([#3579](https://github.com/mlc-ai/mlc-llm/pull/3579)) wyłączył prefix cache i speculative decoding dla modeli hybrydowych, bo stanu rekurencyjnego nie da się odtworzyć na dowolnej pozycji prefiksu ([T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet), [T12. Prefix cache na stronicowanym radix tree](#t12-prefix-cache-na-stronicowanym-radix-tree)).
- **Softmax w bramce MoE zgubiony przy uogólnieniu.** Generyczny kernel top-k ([`3463ab717bf9`](https://github.com/mlc-ai/mlc-llm/commit/3463ab717bf9274f2e3f4bbd7754a51a3505563c), [#3079](https://github.com/mlc-ai/mlc-llm/pull/3079)) w ścieżce `norm_topk_prob` Mixtrala zwracał surowe logity bramki bez softmaxu, który liczył wcześniejszy kernel top-2. Softmax wrócił do kernela z obsługą Qwen3 ([`f870395c6bb7`](https://github.com/mlc-ai/mlc-llm/commit/f870395c6bb7e90c451553d4a47693d8501c3bb4), [#3218](https://github.com/mlc-ai/mlc-llm/pull/3218)) ([T50. Bramka MoE: top-k i softmax w jednym kernelu generowanym meta-programowaniem TIR](#t50-bramka-moe-top-k-i-softmax-w-jednym-kernelu-generowanym-meta-programowaniem-tir)).

## Lekcje dla innych silników

1. **Pamięć planowana z jawnych górnych granic** (wszystkie silniki, najbardziej mobilne). MLC kompiluje graf z górnymi granicami wymiarów dynamicznych (`seq_len` = `prefill_chunk_size`, `batch_size`, `total_seq_len`, `vocab_size`), a bufory pomocnicze kerneli przenosi do statycznego planu ([T8. Statyczny plan pamięci z górnymi granicami wymiarów dynamicznych](#t8-statyczny-plan-pamięci-z-górnymi-granicami-wymiarów-dynamicznych), [T7. Chunked prefill i prefill_chunk_size jako górna granica pamięci aktywacji](#t7-chunked-prefill-i-prefill_chunk_size-jako-górna-granica-pamięci-aktywacji)). Szczyt pamięci da się wtedy policzyć przed uruchomieniem, a rozmiar chunka prefillu jest jedną gałką, która wymienia pamięć na czas.
2. **Logity tylko tam, gdzie są czytane** (wszystkie). `batch_prefill` wybiera ukryte stany na pozycjach `logit_positions` przed LM head ([T6. Batchowany prefill ragged z logitami tylko na wskazanych pozycjach](#t6-batchowany-prefill-ragged-z-logitami-tylko-na-wskazanych-pozycjach)). Zysk w pamięci pojawia się tylko wtedy, gdy plan pamięci też liczy z liczby wierszy wyjściowych, a nie z długości chunka.
3. **Reguły zamiast tablic strojenia** (silniki kompilujące albo generujące kernele). Zarówno MLC, jak i jego mobilne ścieżki pokazują, że reguły parametryzowane targetem wygrywają z tablicami per model, ale ręczny kernel zostaje tam, gdzie reguły nie dorównują (Adreno) ([T2. Reguły dlight zamiast bazy strojenia MetaSchedule i ręcznie planowanych kerneli](#t2-reguły-dlight-zamiast-bazy-strojenia-metaschedule-i-ręcznie-planowanych-kerneli), [T53. Ręcznie planowane kernele dequantize i matmul dla Adreno](#t53-ręcznie-planowane-kernele-dequantize-i-matmul-dla-adreno)).
4. **Attention w dwóch częściach łączonych przez LSE** (serwery i silniki z prefix cache). Osobny kernel dla nowych tokenów (ragged) i dla historii w stronach, połączone log-sum-exp, pozwala reużyć ten sam kod dla prefillu, rozszerzenia sekwencji i prefiksu wspólnego ([T18. Attention dzielona na nowe tokeny i historię, łączona przez LSE](#t18-attention-dzielona-na-nowe-tokeny-i-historię-łączona-przez-lse)).
5. **Osobna, statyczna ścieżka dla batcha 1** (lokalne i mobilne). Funkcje `prefill` i `decode` dla jednej sekwencji omijają metadane ragged i gather ([T21. Osobne funkcje prefill i decode dla jednej sekwencji](#t21-osobne-funkcje-prefill-i-decode-dla-jednej-sekwencji)). Interpretacja: w silniku z dynamicznymi kształtami to tani sposób na lepsze kernele w najczęstszym przypadku lokalnym.
6. **Modele hybrydowe potrzebują innej polityki cache niż transformery** (wszystkie z Gated DeltaNet, Mamba, RWKV). Stan rekurencyjny ma stały rozmiar na sekwencję, nie da się go cofnąć do dowolnej pozycji i nie mieści się w szacowaniu pojemności KV ([T19. Hybrydowy stan Qwen3.5: PagedKVCache dla attention i RNNState dla Gated DeltaNet](#t19-hybrydowy-stan-qwen35-pagedkvcache-dla-attention-i-rnnstate-dla-gated-deltanet)). MLC po ośmiu miesiącach wyłączył dla hybryd prefix cache i speculative decoding.
7. **Biblioteki producenta bramkowane targetem i batchem** (serwerowe GPU). cuBLAS tylko dla wag bez kwantyzacji i nie dla pojedynczego decode, FlashInfer tylko od sm80, CUDA Graphs tylko na CUDA, a reszta targetów dostaje kernele z kompilatora ([T43. Offload GEMM do cuBLAS i hipBLAS z pominięciem pojedynczego decode](#t43-offload-gemm-do-cublas-i-hipblas-z-pominięciem-pojedynczego-decode), [T66. Presety optymalizacji O0–O3 włączane zależnie od targetu](#t66-presety-optymalizacji-o0o3-włączane-zależnie-od-targetu)).
8. **Synchronizacja hosta jest kosztem, który trzeba usuwać po kolei** (serwerowe). Seria z lipca i sierpnia 2024 roku oraz usunięcie zbędnych `TVMSynchronize` pokazują, że w silniku z małymi kernelami decode pętla hosta staje się wąskim gardłem ([T25. Mniejszy narzut CPU w pętli silnika: zapamiętane uchwyty funkcji i odroczone obliczenia](#t25-mniejszy-narzut-cpu-w-pętli-silnika-zapamiętane-uchwyty-funkcji-i-odroczone-obliczenia), [T26. Mniej synchronizacji urządzenia: bez zbędnych barier, osobny copy stream i pinned memory](#t26-mniej-synchronizacji-urządzenia-bez-zbędnych-barier-osobny-copy-stream-i-pinned-memory)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `ca6274826acd`; jednostką jest commit squash albo zmergowany pull request.
- Pominięte automatycznie: 240 commitów zmieniających tylko docs, CI lub testy (237) albo pustych (3). Pozostałe 1594 przejrzane po opisie i katalogach.
- Przeczytane w całości (diff i opis PR): wszystkie 314 kandydatów z przeglądu. Pięciu z nich nie ma w tabeli, bo okazały się poprawkami bez celu wydajnościowego albo zmianami narzędzi budowania. Autorzy sekcji technik dopisali 32 commity spoza listy kandydatów, przeczytane przy pisaniu techniki, którą opisują: usunięcia mechanizmów (np. [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90)), poprawki (np. [`2bbbd52cde62`](https://github.com/mlc-ai/mlc-llm/commit/2bbbd52cde62aeed2d0a6f7975c5af81ba84da4a)) i przeniesienia kodu do TVM ([`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc)). Tabela ma więc 341 wierszy. Kilka drobnych kandydatów nie ma osobnej sekcji techniki: układ NHWC w preprocessingu obrazów, embedding bez końcowego reshape, fatbin CUDA, konwersja wag shard po shardzie i włączenie nowych targetów (Mali, Jetson, Pixel, Blackwell, Mac Catalyst). Są w tabeli bez numeru techniki.
- Część kodu, o którym mówią commity, leży poza tym repozytorium: submoduł TVM (`mlc-ai/relax`) z `PagedKVCache`, `RNNState`, kernelami attention po #2857 i regułami `dlight`, submoduły `tokenizers-cpp` i `xgrammar` oraz WebLLM (osobne repozytorium). Ich zmiany są widoczne tylko jako przesunięcia wskaźnika submodułu i nie zostały przeanalizowane.
- Dla commitów silnika z 2024-01-12, które weszły jedną gałęzią, skrypt `show` dołączał opis zbiorczego PR #1592. Raport podaje numery PR z tematów commitów.
- Liczby pochodzą wyłącznie z commitów i PR; autor analizy ich nie powtarzał. Większość PR-ów nie podaje pomiarów, a te, które podają, często nie wymieniają sprzętu albo modelu, co jest zaznaczone przy cytatach.
- Oceny dla unpolar opierają się na profilu z 2026-12-06 (`et/unpolar/unpolar-architecture` w commicie `555d3a9`).

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2023-04-28 | [`cea09f2f5651`](https://github.com/mlc-ai/mlc-llm/commit/cea09f2f5651fab837109505cb9869ecf6a92b2a) | `graphs-compilation` | Initial commit | T2 |
| 2023-04-30 | [`486d5b0b8e03`](https://github.com/mlc-ai/mlc-llm/commit/486d5b0b8e033b620559bdf91d4636fe4ae42b3c) | `memory` | Moving most device memory static (#21) | T58 |
| 2023-05-07 | [`909f2675ce67`](https://github.com/mlc-ai/mlc-llm/commit/909f2675ce67632730deca53d8dc1a0b6c987523) | `graphs-compilation` | Auto-tuning scripts to maximize GPU kernel performance (#62) | T2 |
| 2023-05-08 | [`460884f81c0f`](https://github.com/mlc-ai/mlc-llm/commit/460884f81c0f21cc6dcdd913d54f3c24455427a2) | `hardware-backends` | MLC-LLM support for Android (#106) | T53 |
| 2023-05-18 | [`058cbbfe17a8`](https://github.com/mlc-ai/mlc-llm/commit/058cbbfe17a8a1fa5f0cd5e6c16924eb64cd29a3) | `memory` | Free memory on reload using memory allocator clear func (#181) | T58 |
| 2023-05-18 | [`a181bd5ac07c`](https://github.com/mlc-ai/mlc-llm/commit/a181bd5ac07c85ed794c074facfe8f4ac6afac44) | `kv-cache` | GPT-NeoX allocating full-length KV cache (#179) | T59 |
| 2023-05-19 | [`4ebfba9394ea`](https://github.com/mlc-ai/mlc-llm/commit/4ebfba9394ea3ac9facc1d31477afee3e98cf0c8) | `memory` | [Transform] Lift global buffer allocation in TIR PrimFunc (#184) | T8 |
| 2023-05-20 | [`305865cf5cd0`](https://github.com/mlc-ai/mlc-llm/commit/305865cf5cd03469066202e0d24cf758fbc28833) | `kernels` | Fix excessive thread usages in layer norm (#193) | T2 |
| 2023-05-21 | [`0422ab97f3e4`](https://github.com/mlc-ai/mlc-llm/commit/0422ab97f3e4fcf1d605edeb12f63ac2f78eec99) | `hardware-backends` | decode (#201) | T53 |
| 2023-05-21 | [`2b078ac90387`](https://github.com/mlc-ai/mlc-llm/commit/2b078ac90387a8dc93eb26a00dcad01378586a06) | `hardware-backends` | prefill (#209) | T53 |
| 2023-05-21 | [`31bcf0ed74f4`](https://github.com/mlc-ai/mlc-llm/commit/31bcf0ed74f43afa459862855dc581a2868a96d7) | `graphs-compilation` | Database in-memory merge (#206) | T2 |
| 2023-05-21 | [`952367db56b5`](https://github.com/mlc-ai/mlc-llm/commit/952367db56b583f3179447b09d7d7f0136b79f2f) | `kernels` | Update tir dispatch for vicuna fp32 (#208) | T2 |
| 2023-05-29 | [`c409ca011467`](https://github.com/mlc-ai/mlc-llm/commit/c409ca0114672ae79a948d79a1517bbbc2294f79) | `hardware-backends` | Enable vulkan for RWKV and some misc updates (#264) | T41 |
| 2023-05-31 | [`32424721d9aa`](https://github.com/mlc-ai/mlc-llm/commit/32424721d9aa443a594187af998154482fce594f) | `memory` | LLaMA family loading model on shard level - reducing memory usage (#282) | — |
| 2023-06-01 | [`e3586352d8a5`](https://github.com/mlc-ai/mlc-llm/commit/e3586352d8a5712efa7cdeba65a225c70e134337) | `memory` | Model loading on shard level - GPT-NeoX, RWKV (#289) | — |
| 2023-06-03 | [`46b1be379912`](https://github.com/mlc-ai/mlc-llm/commit/46b1be3799127c1e211670a076d3b5dcba5b4f98) | `kv-cache` | Introduce System Prompts Step (#298) | T60 |
| 2023-06-26 | [`c219355f2190`](https://github.com/mlc-ai/mlc-llm/commit/c219355f2190481924a96abd17951d1a61c329bf) | `quantization` | Add support for q8f32 quantization (#472) | T41 |
| 2023-06-27 | [`1283cbfedab5`](https://github.com/mlc-ai/mlc-llm/commit/1283cbfedab56ee4dc10eef9f9dc8de461abc500) | `quantization` | ParamManager and new quantization framework (#477) | T1, T41 |
| 2023-06-29 | [`3f29772ecdc4`](https://github.com/mlc-ai/mlc-llm/commit/3f29772ecdc459bbe1e5da0e364b2aaf74034123) | `quantization` | Initial 'q4f16_1' quantization support with fusion (#484) | T1 |
| 2023-06-30 | [`d4c96e16a311`](https://github.com/mlc-ai/mlc-llm/commit/d4c96e16a3118398172d404d502f3a12e79d98cc) | `graphs-compilation` | Clean up 'op_pattern' attr in all places (#486) | T2 |
| 2023-07-10 | [`8f638e05a9ce`](https://github.com/mlc-ai/mlc-llm/commit/8f638e05a9ce0ce95d4836860aadfe82dc0eb6a0) | `graphs-compilation` | Switch DefaultGPUSchedule pass to dlight fallback GPU schedule (#527) | T2 |
| 2023-07-13 | [`95e8139103f2`](https://github.com/mlc-ai/mlc-llm/commit/95e8139103f2e3ef0ebf035cbd83f6fcfbfddcc5) | `quantization` | [Param Manager] suppport auto-gptq checkpoints from param manager. (#506) | T45 |
| 2023-07-17 | [`2d4a17fc284e`](https://github.com/mlc-ai/mlc-llm/commit/2d4a17fc284e9843bbe28c4cc8ecc67d3f9bd8ee) | `hardware-backends` | Add OpenCL+LLVM to compile targets (#552) | — |
| 2023-07-18 | [`5a4ba31cfa67`](https://github.com/mlc-ai/mlc-llm/commit/5a4ba31cfa67ac8347b47166aa6cd73890affc6e) | `quantization` | Introducing 'q3f16_1' group quantization scheme (#560) | T1 |
| 2023-07-18 | [`75fb79230b12`](https://github.com/mlc-ai/mlc-llm/commit/75fb79230b12503c6d4f273a5c605db608a723e9) | `quantization` | Stop-str for Llama-2, and 'q4f32_1' for web (#562) | T1, T2 |
| 2023-07-18 | [`ce23bd62a19b`](https://github.com/mlc-ai/mlc-llm/commit/ce23bd62a19b79504aa9844d5e557188fd411811) | `graphs-compilation` | [Model] LLaMA-2 support (#558) | T2 |
| 2023-07-19 | [`428287a5475d`](https://github.com/mlc-ai/mlc-llm/commit/428287a5475d1edadaf170dcc88856e4d8fb3d2c) | `attention` | Llama-2: Support Grouped Query Attention (#567) | T59 |
| 2023-07-19 | [`69111ef78895`](https://github.com/mlc-ai/mlc-llm/commit/69111ef78895f140e9dbd87adeceac703a71c77d) | `kernels` | QKV and MLP matmul combination for LLaMA (#559) | T17 |
| 2023-07-19 | [`da7fe570a8bb`](https://github.com/mlc-ai/mlc-llm/commit/da7fe570a8bb1b2e9ad5665606e6bace9ec1dfab) | `graphs-compilation` | Disable dispatching (#575) | T2, T53 |
| 2023-07-19 | [`f421ddf4feff`](https://github.com/mlc-ai/mlc-llm/commit/f421ddf4fefffb927da3163d132759023b4bec65) | `kv-cache` | [Fix] Correcting num-kv-heads in Llama kv-cache creation func (#576) | T59 |
| 2023-07-25 | [`651706c86baa`](https://github.com/mlc-ai/mlc-llm/commit/651706c86baab3a43040ed83bb14351677a33da5) | `kernels` | Update dlight rule application with GeMV rules (#599) | T2 |
| 2023-07-27 | [`f985af319986`](https://github.com/mlc-ai/mlc-llm/commit/f985af319986695476412e0241bafe845d9a1489) | `tooling` | [Perf] end-to-end benchmark, configurable prompt-len and gen-len (#612) | T67 |
| 2023-08-03 | [`113bf7c97410`](https://github.com/mlc-ai/mlc-llm/commit/113bf7c97410b422bf2b0bb52887156a50f26390) | `kernels` | Add pass to fuse split after QKV projection and rotary embedding (#654) | T15 |
| 2023-08-03 | [`41172de16d62`](https://github.com/mlc-ai/mlc-llm/commit/41172de16d62a396a190fbe359d380d1e69ff765) | `attention` | Enable offloading attention and layer / RMS norm to CUTLASS (#651) | T44 |
| 2023-08-03 | [`8f5e4a2c19e1`](https://github.com/mlc-ai/mlc-llm/commit/8f5e4a2c19e146607515e1c33348e27939f56c7f) | `kernels` | Enable cutlass by default (#660) | T44 |
| 2023-08-03 | [`ac8fa45030c0`](https://github.com/mlc-ai/mlc-llm/commit/ac8fa45030c0d65dbff1f132773662571d5879c5) | `hardware-backends` | [Backend] Add ROCm support (#652) | T43 |
| 2023-08-03 | [`b0d5edb405ee`](https://github.com/mlc-ai/mlc-llm/commit/b0d5edb405ee1525db9a5bdab0377393d5da640f) | `kernels` | [FIX] Split -) Rotary fusion not getting applied (#662) | T15 |
| 2023-08-04 | [`07491d456eb8`](https://github.com/mlc-ai/mlc-llm/commit/07491d456eb8de4c2dc1081d8c47279297d6af05) | `kernels` | [Model] QKV matmul combination for GPT-NeoX (#667) | T17 |
| 2023-08-04 | [`66135d63eddd`](https://github.com/mlc-ai/mlc-llm/commit/66135d63eddd35c5b02bad86415a48e5c116b894) | `graphs-compilation` | Enable cuda graph for the decoder (#653) | T14 |
| 2023-08-04 | [`6a970d63a0d6`](https://github.com/mlc-ai/mlc-llm/commit/6a970d63a0d6215d9674ba81eb7b97b53b433878) | `kernels` | Fix hardcoded SM version in CUTLASS offload (#664) | T44 |
| 2023-08-04 | [`ac39027f8d15`](https://github.com/mlc-ai/mlc-llm/commit/ac39027f8d15741f598fb42bd17f8a0e03c40295) | `kernels` | FasterTransformer offloading integration (#661) | T42 |
| 2023-08-05 | [`502f6808b807`](https://github.com/mlc-ai/mlc-llm/commit/502f6808b8073b87e561817a5a80b50810ab47be) | `graphs-compilation` | Deprecate MetaSchedule database (#670) | T2 |
| 2023-08-07 | [`2440594b0c25`](https://github.com/mlc-ai/mlc-llm/commit/2440594b0c2508d5a9777b3f7513e500998c8800) | `tooling` | [Python] Perf evaluation interface, and publicity update (#688) | T67 |
| 2023-08-07 | [`bdca829061da`](https://github.com/mlc-ai/mlc-llm/commit/bdca829061da20d78dbdb362ff9bea2adf26bd60) | `build` | Support CUDA multiarch build for compatibility (#686) | — |
| 2023-08-08 | [`750d4ea1eaa8`](https://github.com/mlc-ai/mlc-llm/commit/750d4ea1eaa80689b54a11de9c9347f01f68b516) | `tooling` | [ChatModule] Raw text generation and benchmark (#697) | T67 |
| 2023-08-09 | [`5b3fa3134d0a`](https://github.com/mlc-ai/mlc-llm/commit/5b3fa3134d0a6be8d4a3f50306d46847201e778d) | `kernels` | Add cublas offload (#695) | T43 |
| 2023-08-09 | [`ae76577c6ce4`](https://github.com/mlc-ai/mlc-llm/commit/ae76577c6ce4919eb8c31be7082ef8f2803a8050) | `build` | [Fix] Disable CUDA multiarch fatbin by default (#716) | — |
| 2023-08-10 | [`0fb027f78b4f`](https://github.com/mlc-ai/mlc-llm/commit/0fb027f78b4f138c54988381e734e8263e300a99) | `attention` | [RWKV] Improve RWKV (#615) | T20, T41, T46 |
| 2023-08-11 | [`282f87ba4a04`](https://github.com/mlc-ai/mlc-llm/commit/282f87ba4a04ce442f379b662105c59804204c9c) | `quantization` | Add 'q8f16_1' for benchmark (#736) | T41 |
| 2023-08-11 | [`3c7bac558c07`](https://github.com/mlc-ai/mlc-llm/commit/3c7bac558c07d740731b3597bbd898446129e043) | `hardware-backends` | [Mali] Add CLI support for Mali device (#734) | — |
| 2023-08-11 | [`47e929786563`](https://github.com/mlc-ai/mlc-llm/commit/47e9297865639547b54a97c515589c2393553ea7) | `hardware-backends` | [Mali] Add Mali Device Tag (#733) | — |
| 2023-08-11 | [`94e0109d7851`](https://github.com/mlc-ai/mlc-llm/commit/94e0109d78517a9df4ae7354f1da1ac4190a5c1d) | `tooling` | Add PrimFunc Benchmark Script Dump in Debug Dump Mode (#738) | T67 |
| 2023-08-13 | [`e9579e4cc239`](https://github.com/mlc-ai/mlc-llm/commit/e9579e4cc23936940a410c05124f289b62ac87d0) | `hardware-backends` | [Android] Add libOpenCL-pixel for supporintg Pixel phones. (#723) | — |
| 2023-08-24 | [`7c135b83b1c9`](https://github.com/mlc-ai/mlc-llm/commit/7c135b83b1c96acdfcb313a76d70ec6987f8dd87) | `kernels` | Optionaly use max_sequence_length in config for split rotary fusion (#801) | T15 |
| 2023-08-25 | [`5fe6344948e0`](https://github.com/mlc-ai/mlc-llm/commit/5fe6344948e0f6409f920043b1636ad3163f65b0) | `quantization` | [Quantization] AutoGPTQ refactor and matmul combination support (#694) | T45 |
| 2023-08-25 | [`94bda9195d97`](https://github.com/mlc-ai/mlc-llm/commit/94bda9195d9769fc20c4feb6ca4b95a359f7120e) | `cpu-overhead` | Disable decoding for system prompts (#807) | T60 |
| 2023-09-06 | [`40f99c7bcaf1`](https://github.com/mlc-ai/mlc-llm/commit/40f99c7bcaf1d22b09da41878db3f4014b1d4870) | `hardware-backends` | Add nvidia/jetson target for cross-compile model (#863) | — |
| 2023-09-11 | [`51c3db1feed3`](https://github.com/mlc-ai/mlc-llm/commit/51c3db1feed3fbb7299a692e3db0bea7f38a95b1) | `kernels` | [Llama] Online rotary embedding (#896) | T15 |
| 2023-09-12 | [`5c15ad9cc7a1`](https://github.com/mlc-ai/mlc-llm/commit/5c15ad9cc7a17f7d37e2557f8ef5a4c002290cb5) | `parallelism` | Multi-GPU Tensor Parallelism Support (#867) | T35, T38 |
| 2023-09-14 | [`cf883b01a1cf`](https://github.com/mlc-ai/mlc-llm/commit/cf883b01a1cf4cc6b07eb431ff248b87799ee96c) | `graphs-compilation` | [Perf] Disable dispatch (#910) | T1, T53 |
| 2023-09-19 | [`7bfcd1aa84a8`](https://github.com/mlc-ai/mlc-llm/commit/7bfcd1aa84a80f50a0776c2407092c0f948a6eab) | `cpu-overhead` | [ChatModule] Pre-allocate fixed-sized NDArray to reduce overhead  (#942) | T58 |
| 2023-09-19 | [`8c87e090f40d`](https://github.com/mlc-ai/mlc-llm/commit/8c87e090f40deecef540876ed67a13ecb9a161c9) | `kernels` | [Optim] Fuse split rotary for Group Query Attention (#940) | T15 |
| 2023-09-25 | [`5902cc6624b8`](https://github.com/mlc-ai/mlc-llm/commit/5902cc6624b828858060654fbcad3eb7c5158179) | `parallelism` | Reorder allreduce and residual add to enable better fusion (#941) | T37 |
| 2023-10-03 | [`3ed639e0c971`](https://github.com/mlc-ai/mlc-llm/commit/3ed639e0c97135bbc80297d2ec308ed9b1bdea3e) | `parallelism` | Finalize Multi-GPU for AMD RCCL (#1009) | T35 |
| 2023-10-03 | [`7c6f9a19b2cd`](https://github.com/mlc-ai/mlc-llm/commit/7c6f9a19b2cda838222d5bd335ad5721ebf27d09) | `parallelism` | Finalize Multi-GPU Inference (#985) | T38 |
| 2023-10-04 | [`1c82625dfe48`](https://github.com/mlc-ai/mlc-llm/commit/1c82625dfe48e8f0078459c809f3572ba825ef28) | `attention` | Enable offloading multi-query attention by Flash Attention (#990) | T44, T59 |
| 2023-10-12 | [`b9179cfdf02e`](https://github.com/mlc-ai/mlc-llm/commit/b9179cfdf02e041be15871b36e74400ab9001921) | `kernels` | [Transform] Apply split_rotary optimization on prefill (#1033) | T15 |
| 2023-10-12 | [`bfaa5b9c0c38`](https://github.com/mlc-ai/mlc-llm/commit/bfaa5b9c0c38b7930e3394585ba1de878be70907) | `kernels` | Revert "[Transform] Apply split_rotary optimization on prefill (#1033)" (#1058) | T15 |
| 2023-10-13 | [`d8541050cb42`](https://github.com/mlc-ai/mlc-llm/commit/d8541050cb42c1c026265c878c94193057876a4d) | `batching-scheduling` | [Model] Initial batching support for Llama (#1048) | T5 |
| 2023-10-24 | [`a4279e37319b`](https://github.com/mlc-ai/mlc-llm/commit/a4279e37319b9a3a0a670754a6800a2c02fe9de7) | `graphs-compilation` | Add --opt flag parsing to CLI (#1123) | T66 |
| 2023-10-29 | [`0a253741dbd6`](https://github.com/mlc-ai/mlc-llm/commit/0a253741dbd647660acbe95b152263fc7025ac28) | `graphs-compilation` | Migrate Compiler Passes (#1150) | T1, T8, T66 |
| 2023-10-29 | [`c0c3a8d6eb2d`](https://github.com/mlc-ai/mlc-llm/commit/c0c3a8d6eb2dab6542ac7ad0837fcb4c1ff8b40f) | `quantization` | [Slim-LM] Enable Group Quant (#1129) | T1 |
| 2023-10-30 | [`fee2cb543459`](https://github.com/mlc-ai/mlc-llm/commit/fee2cb543459aaa65b95e50fcc6c0a3d70a74419) | `kv-cache` | Add batched Llama model definition using vLLM paged attention (#1134) | T3 |
| 2023-10-31 | [`02d1e57404b3`](https://github.com/mlc-ai/mlc-llm/commit/02d1e57404b3362362f1ec44e48558e5af637d19) | `build` | Support CUDA Multi-Arch Compilation (#1166) | — |
| 2023-10-31 | [`b1905787d372`](https://github.com/mlc-ai/mlc-llm/commit/b1905787d37261f4f35384b89d1f0d6b9492e8ec) | `attention` | Apply rewrite for normal attention and MQA (#1138) | T44 |
| 2023-10-31 | [`b5bfa5be8363`](https://github.com/mlc-ai/mlc-llm/commit/b5bfa5be8363ffdbb26d901582962bb3882c1dcb) | `quantization` | Enable group quant transform with nn.Module (#1154) | T1 |
| 2023-10-31 | [`ece97b16916c`](https://github.com/mlc-ai/mlc-llm/commit/ece97b16916c28043072cf64ddd503f43b9e8691) | `kernels` | [Transform][Redo] Apply split_rotary optimization on prefill (#1125) | T15 |
| 2023-11-03 | [`6ae02dd0746e`](https://github.com/mlc-ai/mlc-llm/commit/6ae02dd0746e51184a4c5041dcca91ea9183c6aa) | `attention` | [Model Support][SWA] Add support for sliding window attention for Mistral (#1087) | T31 |
| 2023-11-06 | [`4042626997c4`](https://github.com/mlc-ai/mlc-llm/commit/4042626997c44c486f550b611d8bb904a637e7e3) | `quantization` | [Slim-LM] Enable loading from AWQ pre-quantized weight. (#1114) | T45 |
| 2023-11-07 | [`1015aaecbb7b`](https://github.com/mlc-ai/mlc-llm/commit/1015aaecbb7b1af1209c294ed9cceb31d1f1982e) | `quantization` | [SLM] Support 'q3f16_1' and 'q4f32_1' (#1215) | T1 |
| 2023-11-08 | [`9ee570562dca`](https://github.com/mlc-ai/mlc-llm/commit/9ee570562dca1ef3b777e979f3df25135c7a719d) | `tooling` | Bake in RAM Usage in the Generated DSO (#1224) | T29 |
| 2023-11-10 | [`45bf1c5f7344`](https://github.com/mlc-ai/mlc-llm/commit/45bf1c5f7344e6a6ac373ab71fe64d67acf781c1) | `quantization` | [AWQ] e2e awq-quantized model (#1229) | T45 |
| 2023-11-10 | [`834811f0df84`](https://github.com/mlc-ai/mlc-llm/commit/834811f0df84e97561d1934b1215c2f8d509b48b) | `loading-startup` | [MultiGPU] Support pre-sharded model weights (#1096) | T38 |
| 2023-11-11 | [`cd7166564041`](https://github.com/mlc-ai/mlc-llm/commit/cd7166564041e4733a8a904af9fc8698b738ab3c) | `batching-scheduling` | [Llama] Support batched prefill (#1233) | T6 |
| 2023-11-11 | [`fab448673169`](https://github.com/mlc-ai/mlc-llm/commit/fab448673169f7d9f2b7e9a7eebb5d57fd50059b) | `memory` | [Core][Llama] Argument 'max_vocab_size' and 'max_batch_size' (#1076) | T8 |
| 2023-11-20 | [`b4ba7ca9a337`](https://github.com/mlc-ai/mlc-llm/commit/b4ba7ca9a337f64838083fd64fdc7ff52fd0a6de) | `batching-scheduling` | [Feature] Prefill chunking for non-SWA models (#1280) | T7 |
| 2023-11-21 | [`2fd1bf510c2c`](https://github.com/mlc-ai/mlc-llm/commit/2fd1bf510c2c5ec54bb8323b5166851cb9007885) | `quantization` | Add q4/q8_ft_group quantization mode (#1284) | T42 |
| 2023-12-03 | [`65506f3297cb`](https://github.com/mlc-ai/mlc-llm/commit/65506f3297cb6cb4f6ccca7e0c6cf6cbcff5577f) | `kernels` | [SLM] Support fuse split rotary in SLM flow (#1365) | T15, T17 |
| 2023-12-10 | [`f91b5d0cc31d`](https://github.com/mlc-ai/mlc-llm/commit/f91b5d0cc31d1a0e6b873f31b14ed961508b9aa6) | `parallelism` | [SLM] Integration with Disco sharding. (#1212) | T35, T37 |
| 2023-12-13 | [`11daf9a6ef51`](https://github.com/mlc-ai/mlc-llm/commit/11daf9a6ef514660e1c97da83057c84e629a1aa4) | `graphs-compilation` | Use SizeVar instead of Var for model definition (#1432) | T8 |
| 2023-12-14 | [`02f1fdf56aa8`](https://github.com/mlc-ai/mlc-llm/commit/02f1fdf56aa8f323956a3bfe370d9dbfd0960675) | `kv-cache` | [Feature] Attention sinks kvcache on mistral (#1435) | T31 |
| 2023-12-16 | [`d406c175d2f9`](https://github.com/mlc-ai/mlc-llm/commit/d406c175d2f9164a08450a4a3eafbda061f30393) | `attention` | Integrate FlashInfer into llama model (#1415) | T10, T52 |
| 2023-12-17 | [`26d348aa7243`](https://github.com/mlc-ai/mlc-llm/commit/26d348aa72431d009f27150438097a90ee940ec7) | `quantization` | [SLIM][AWQ] AWQ GEMM support (#1362) | T45 |
| 2023-12-27 | [`cd84bed571b5`](https://github.com/mlc-ai/mlc-llm/commit/cd84bed571b583728fbf018bdd76d967e547ea49) | `kernels` | Introduce a Fused RoPE Kernel in TIR (#1493) | T15 |
| 2023-12-28 | [`9b27fc93e28c`](https://github.com/mlc-ai/mlc-llm/commit/9b27fc93e28c82d96dc1f75745ff5e80d6b71594) | `parallelism` | [SLM] Red-pajama Disco support (#1507) | T35, T37 |
| 2023-12-29 | [`cb7bd105fab5`](https://github.com/mlc-ai/mlc-llm/commit/cb7bd105fab53ae3e6971c018feb75d5f9483898) | `kernels` | [SLM] cublas dispatch  (#1380) | T43 |
| 2023-12-30 | [`14e74c599f62`](https://github.com/mlc-ai/mlc-llm/commit/14e74c599f624d2bc8fe04cd5953180733609315) | `kernels` | [SLM] Fused Rope Integration (#1518) | T15 |
| 2023-12-31 | [`fa924b0feac6`](https://github.com/mlc-ai/mlc-llm/commit/fa924b0feac620ccf0601f4889f667aa5fd237a9) | `tooling` | Report upper-bound memory usage based on SLM model lib (#1525) | T29 |
| 2024-01-01 | [`2761e6ed1974`](https://github.com/mlc-ai/mlc-llm/commit/2761e6ed1974e8f81d26d2c6196f7911ed5d7769) | `attention` | Enable FlashInfer in O2 mode (#1527) | T10, T66 |
| 2024-01-01 | [`cc94447a6ea6`](https://github.com/mlc-ai/mlc-llm/commit/cc94447a6ea695dbb9288727f6eb12f0d01d51fc) | `loading-startup` | Refactor tensor parallel (#1509) | T38 |
| 2024-01-02 | [`791b09a1ccfa`](https://github.com/mlc-ai/mlc-llm/commit/791b09a1ccfadc169eea407d4dde11812d6807f9) | `quantization` | [SLM] Enable FasterTransformer quantization (#1480) | T42 |
| 2024-01-03 | [`095858cc6f9b`](https://github.com/mlc-ai/mlc-llm/commit/095858cc6f9b01b5a02f1e8b3dd4510903ced31e) | `parallelism` | [SLM] Mistral Multi-GPU support (#1532) | T35 |
| 2024-01-04 | [`7239a91d4319`](https://github.com/mlc-ai/mlc-llm/commit/7239a91d4319d57307466bfe3ebf159b6eb82d37) | `batching-scheduling` | [SLM] Batched Llama (#1520) | T5, T6 |
| 2024-01-07 | [`78f283cf6dc0`](https://github.com/mlc-ai/mlc-llm/commit/78f283cf6dc016b22837379cf0e216c5198493ce) | `kernels` | [SLM] Fuse FasterTransformer dequantize matmul epilogue (#1544) | T42 |
| 2024-01-08 | [`e32c6c9bd811`](https://github.com/mlc-ai/mlc-llm/commit/e32c6c9bd8112d7b355a04ef6c12f45cf3e4777e) | `model-architecture` | Mixtral support (#1529) | T49 |
| 2024-01-10 | [`d9a1430ef78a`](https://github.com/mlc-ai/mlc-llm/commit/d9a1430ef78aec5c9d971a744e9d827d6568c85e) | `parallelism` | Add multi-gpu support for FT quantization (#1565) | T38 |
| 2024-01-10 | [`eba40b7c9f68`](https://github.com/mlc-ai/mlc-llm/commit/eba40b7c9f6844271dae718e57daf3b6ae9d790e) | `quantization` | [SLM] Support Quantization 'q4f16_0' and 'q3f16_0' (#1566) | T1 |
| 2024-01-12 | [`153d97b2c240`](https://github.com/mlc-ai/mlc-llm/commit/153d97b2c240e394139830906e3a888211125ef0) | `cpu-overhead` | [Serving] Substitute OpenMP multi-threading with TVM threading backend (#1270) | T27, T61 |
| 2024-01-12 | [`161825eda421`](https://github.com/mlc-ai/mlc-llm/commit/161825eda421f105b5257bb7be347669294296de) | `attention` | [Serving] Support TIR kernel for PagedKVCache in Llama (#1570) | T4, T59 |
| 2024-01-12 | [`1e9aa3dcd988`](https://github.com/mlc-ai/mlc-llm/commit/1e9aa3dcd988bceb97ce047cd0bce774a67bf749) | `tooling` | [Serving] Support 'ignore-eos' for benchmarking (#1396) | T67 |
| 2024-01-12 | [`61b5d6031262`](https://github.com/mlc-ai/mlc-llm/commit/61b5d603126259a0e2e03bc15e907137992be88a) | `batching-scheduling` | [Serving] Support batched prefill and benchmark (#1250) | T6 |
| 2024-01-12 | [`76684c093f00`](https://github.com/mlc-ai/mlc-llm/commit/76684c093f002bd449e7683f74902c1f05e63c9e) | `tooling` | [Serving] Introducing EventTraceRecorder (#1399) | T67 |
| 2024-01-12 | [`7857c59ed9ae`](https://github.com/mlc-ai/mlc-llm/commit/7857c59ed9aeb53f6e757ee1495c582b146f9da3) | `parallelism` | [Serving] Disco Support (#1287) | T10, T35 |
| 2024-01-12 | [`974f24ac2d81`](https://github.com/mlc-ai/mlc-llm/commit/974f24ac2d8125c271a0c09a2fa4f38fd029e512) | `sampling-output` | [Serving] Support multi-threading CPU sampling (#1232) | T61 |
| 2024-01-12 | [`9a279bbdd0d5`](https://github.com/mlc-ai/mlc-llm/commit/9a279bbdd0d552ea283e6be781b5ec624d4347a3) | `cpu-overhead` | [Serving] AsyncThreadedEngine and PopenServer (#1343) | T27 |
| 2024-01-12 | [`a4ffb1adacc5`](https://github.com/mlc-ai/mlc-llm/commit/a4ffb1adacc58ea9b47e3658592d9809cb0e091b) | `cpu-overhead` | [Serving] Replace 'GetFunction' uses with pre-stored functions (#1192) | T25 |
| 2024-01-12 | [`bb8ea0c93538`](https://github.com/mlc-ai/mlc-llm/commit/bb8ea0c93538b9daf7183c6114d1e9e8e68b05ce) | `attention` | [Serving] Integrate with FlashInfer (#1168) | T10 |
| 2024-01-12 | [`c8ca245fff1f`](https://github.com/mlc-ai/mlc-llm/commit/c8ca245fff1fcc65695fb575e728008463e72c9a) | `sampling-output` | [Serving] Update sampling logits to unify memory copy (#1187) | T61 |
| 2024-01-12 | [`d0e4b48d3afb`](https://github.com/mlc-ai/mlc-llm/commit/d0e4b48d3afb6231aeccc8fe052c3add92c9d017) | `tooling` | [Serving] Engine "'generate'" function and latency benchmark (#1084) | T67 |
| 2024-01-12 | [`dfcc5b20d61f`](https://github.com/mlc-ai/mlc-llm/commit/dfcc5b20d61f3117ac3ac683c56f1000a75db9e1) | `batching-scheduling` | [Serving] Serving Engine (#1075) | T5 |
| 2024-01-12 | [`ed1fe3895cd4`](https://github.com/mlc-ai/mlc-llm/commit/ed1fe3895cd43d76616e46cfe9700b0bdf76575d) | `speculative-decoding` | [Serving] Add speculative decoding (#1539) | T11 |
| 2024-01-12 | [`f79687efc9e2`](https://github.com/mlc-ai/mlc-llm/commit/f79687efc9e2d829d3a9afeea3395bffcf96b3dc) | `tooling` | [SLM] mlc_chat CLI bench (#1564) | T67 |
| 2024-01-12 | [`f8ca10003399`](https://github.com/mlc-ai/mlc-llm/commit/f8ca100033999aef26111747491b929f291f48e7) | `kv-cache` | [Serving] Integrate with new KV interface (#1492) | T3 |
| 2024-01-13 | [`2f7793abecf1`](https://github.com/mlc-ai/mlc-llm/commit/2f7793abecf1ab4aa35275fc97d1fe525b71d6d8) | `attention` | [Serving] Return LSE in TIR PagedKVCache kernels (#1594) | T18 |
| 2024-01-13 | [`4a3797a7b804`](https://github.com/mlc-ai/mlc-llm/commit/4a3797a7b80489c1a40851e80b08a25469519fec) | `attention` | [Serving] BatchPrefillRaggedKVCache TIR kernel (#1598) | T18 |
| 2024-01-13 | [`c0f6d0b54f54`](https://github.com/mlc-ai/mlc-llm/commit/c0f6d0b54f540a853d7523da45c97585bfcbc3c8) | `attention` | [Serving] TIR MergeStateInplace kernel (#1596) | T18 |
| 2024-01-13 | [`e6a3338b6564`](https://github.com/mlc-ai/mlc-llm/commit/e6a3338b6564c32f0e92620a5d6850dce93a284d) | `attention` | [Serving] Hotfix TIR kernels for LSE computation (#1595) | T18 |
| 2024-01-14 | [`7be883cf2826`](https://github.com/mlc-ai/mlc-llm/commit/7be883cf282691f1795806463c9a3b3eb91b9f03) | `attention` | [Serving] Update KV cache with fused RoPE attn kernels (#1599) | T15, T18 |
| 2024-01-14 | [`c1092642b418`](https://github.com/mlc-ai/mlc-llm/commit/c1092642b418303a53cd89f51f6133938cc29b66) | `memory` | [Pass] Attach memory-planning attributes for dynamic func output (#1604) | T8 |
| 2024-01-16 | [`4d9ef0ec2128`](https://github.com/mlc-ai/mlc-llm/commit/4d9ef0ec21286b47ffc23483ceaf9a2e7cbd1c34) | `memory` | [Serving] Remove dynamic allocation in FunctionTable (#1611) | T58 |
| 2024-01-18 | [`8085059964ab`](https://github.com/mlc-ai/mlc-llm/commit/8085059964ab8c199a381584d4770270908ab8a1) | `kv-cache` | [Serving] Automatically estimate KV cache capacity (#1603) | T29 |
| 2024-01-21 | [`18e11f0b1a99`](https://github.com/mlc-ai/mlc-llm/commit/18e11f0b1a99600b38c2fb90f26c209ea4998632) | `attention` | [Attention] Add out dtype for QK matmul (#1638) | T52 |
| 2024-01-21 | [`d89ae08f58b5`](https://github.com/mlc-ai/mlc-llm/commit/d89ae08f58b5fd282a73dd6d59b523c064b5b1e9) | `parallelism` | [SLM] Phi Multi-GPU support (#1546) | T37 |
| 2024-01-22 | [`a7c73fea67a1`](https://github.com/mlc-ai/mlc-llm/commit/a7c73fea67a16555a900deee037f5eae6678f232) | `parallelism` | [SLM] GPT2 multi-gpu support (#1647) | T35 |
| 2024-01-24 | [`2d4221aa3451`](https://github.com/mlc-ai/mlc-llm/commit/2d4221aa3451f668c6e08d2df2f281f39330c702) | `tooling` | [VRAM] Report memory usage in mlc_chat compile (#1655) | T29 |
| 2024-01-24 | [`2fc7288e1f2b`](https://github.com/mlc-ai/mlc-llm/commit/2fc7288e1f2b9d916ef796500e459c4a1192e164) | `hardware-backends` | [SLM] Support Mali Cross-Compile (#1657) | — |
| 2024-01-25 | [`59fdfc46825a`](https://github.com/mlc-ai/mlc-llm/commit/59fdfc46825a31a5618e6a7563d1ce5b3154df1c) | `attention` | [Serving] Use RoPE mode and AttentionWithFusedQKV (#1650) | T15 |
| 2024-01-25 | [`b01b06cddbf3`](https://github.com/mlc-ai/mlc-llm/commit/b01b06cddbf33824380b9548a67b04182f698eca) | `kernels` | [SLM] Fuse Add and RMSNorm (#1627) | T16, T37 |
| 2024-02-01 | [`370dcbff6ca3`](https://github.com/mlc-ai/mlc-llm/commit/370dcbff6ca38de5f4f4df73e8564f9cc997c649) | `kv-cache` | Support paged kv cache for single batch chat module (#1651) | T3 |
| 2024-02-01 | [`de666d28167a`](https://github.com/mlc-ai/mlc-llm/commit/de666d28167a396562e3771afdf4814cd215efaf) | `attention` | Improve TIR batch_decode attn kernel  (#1698) | T4 |
| 2024-02-02 | [`f58a06176a54`](https://github.com/mlc-ai/mlc-llm/commit/f58a06176a548de6f02aa613e4ccec8f8f8705ad) | `loading-startup` | [SLM] Pre-sharded weight support (#1690) | T38 |
| 2024-02-04 | [`4aa70d6d9f7f`](https://github.com/mlc-ai/mlc-llm/commit/4aa70d6d9f7f25284f5be0cd5dee30550c2ef179) | `cpu-overhead` | [Serving] Update token table type to vector (#1713) | T65 |
| 2024-02-04 | [`a81e9248e4d8`](https://github.com/mlc-ai/mlc-llm/commit/a81e9248e4d8d48502b535e086be80e7dafa2cc6) | `serving-io` | [Serving] Stop string matching algo enhancement (#1711) | T65 |
| 2024-02-05 | [`9ddffd65851e`](https://github.com/mlc-ai/mlc-llm/commit/9ddffd65851ec206ebb84988b5d4d264eb7e564e) | `kernels` | [SLM] Optimize Mixtral with fastertransformer kernel dipatch (#1697) | T49 |
| 2024-02-06 | [`d840de5a5ff6`](https://github.com/mlc-ai/mlc-llm/commit/d840de5a5ff6ea7d0edbee0e5db731c93ca4a73f) | `cpu-overhead` | [Serving] Set max threading concurrency for sampling manually (#1714) | T27 |
| 2024-02-07 | [`46b606cc0e18`](https://github.com/mlc-ai/mlc-llm/commit/46b606cc0e186f7ebe365577fea176dca9669a73) | `cpu-overhead` | [Serve] Single-sequence specialization for MLC serve (#1724) | T21 |
| 2024-02-09 | [`0e7ee2032283`](https://github.com/mlc-ai/mlc-llm/commit/0e7ee203228334301423867ac54f53a1575ed9da) | `model-architecture` | Fuse gating topk and softmax in moe (#1730) | T50 |
| 2024-02-09 | [`24dc1ef8cebe`](https://github.com/mlc-ai/mlc-llm/commit/24dc1ef8cebed4639233f47c93c036a70063a6fe) | `kernels` | [Pass] FuseAddRMSNorm max_num_threads awareness (#1735) | T16 |
| 2024-02-13 | [`bb08a98c63c9`](https://github.com/mlc-ai/mlc-llm/commit/bb08a98c63c9a2a2d7d481ee2e6c4202ddc6162f) | `quantization` | [SLM] Introduce 'q4f16_2' Quantization (#1747) | T46 |
| 2024-02-14 | [`2d609b1aeec9`](https://github.com/mlc-ai/mlc-llm/commit/2d609b1aeec9684ac03b2451225ea12f0a4e3db8) | `hardware-backends` | [KVCache] Fix attention kernel for ROCm (#1759) | T43 |
| 2024-02-14 | [`5953ccec533a`](https://github.com/mlc-ai/mlc-llm/commit/5953ccec533ab6e2cff21339426ff6c26ca24a2e) | `hardware-backends` | [ANDROID][ADRENO] Various enhancements for Adreno target  (#1536) | T53 |
| 2024-02-14 | [`fd0328e2b978`](https://github.com/mlc-ai/mlc-llm/commit/fd0328e2b978dfa107da4e64a1c1e0a9482bb673) | `parallelism` | [Models] Define sharding strategy when combine_matmul=False (#1758) | T38 |
| 2024-02-15 | [`23c3b046340c`](https://github.com/mlc-ai/mlc-llm/commit/23c3b046340c10bb552e477149cea6e09ce6170a) | `kv-cache` | [KVCache][Pass] Creating Paged KV Cache in pass (#1762) | T3 |
| 2024-02-15 | [`53dcac8da036`](https://github.com/mlc-ai/mlc-llm/commit/53dcac8da036559f0ec850af8e072dba52757a2d) | `kernels` | [Op] Inplace RoPE supporting rotary dim (#1772) | T15 |
| 2024-02-16 | [`62af7c1591c2`](https://github.com/mlc-ai/mlc-llm/commit/62af7c1591c278931feede053f85fb3253ed821c) | `quantization` | [FT] Fallback to GroupQuantize for lm head in FasterTransformer (#1774) | T42, T46 |
| 2024-02-16 | [`6cf63bbf22a8`](https://github.com/mlc-ai/mlc-llm/commit/6cf63bbf22a8568f3936a9edb1c2ffe33787e523) | `cpu-overhead` | [Pass] Scatter centralized TupleGetItems (#1775) | T28 |
| 2024-02-19 | [`a2d9eea1b702`](https://github.com/mlc-ai/mlc-llm/commit/a2d9eea1b7025b8174ebb7913dcf878bd8d13f13) | `quantization` | [SLM] Support ft quantization in all SLM models (#1792) | T42 |
| 2024-02-20 | [`46dc775fd937`](https://github.com/mlc-ai/mlc-llm/commit/46dc775fd937fc91fb155692399793dfb871ef2d) | `kv-cache` | [KVCache] Migrate GPT-2 model to PagedKVCache, add support for attention score scaling in PagedKVCache (#1784) | T3 |
| 2024-02-20 | [`b9052d71c386`](https://github.com/mlc-ai/mlc-llm/commit/b9052d71c3863c944ed644cba8a16f56f85c74ce) | `kv-cache` | [KVCache][Bugfix] Fix KV cache kernel tile size. Migrate GPT-NeoX model to PagedKVCache (#1786) | T3 |
| 2024-02-21 | [`5584cac6cbd8`](https://github.com/mlc-ai/mlc-llm/commit/5584cac6cbd865a89bc83835f180afc260c26d27) | `quantization` | [Gemma] Supporting quantization of embedding and lm_head (#1807) | T46 |
| 2024-02-21 | [`c81ef0405889`](https://github.com/mlc-ai/mlc-llm/commit/c81ef0405889cefe49e44240f240efd9b2d9483a) | `graphs-compilation` | [SLM] Enable cuda graph in O3 mode (#1799) | T14 |
| 2024-02-22 | [`43d38eeca510`](https://github.com/mlc-ai/mlc-llm/commit/43d38eeca5102865b860c8d248a73a6ef61d9beb) | `attention` | [Attn] Making decode attn kernel be aware of webgpu target (#1817) | T4 |
| 2024-02-22 | [`fb4c52c749c4`](https://github.com/mlc-ai/mlc-llm/commit/fb4c52c749c4b32594f1e9382113fecd11847893) | `memory` | [GPTNeoX] Remove the "effect" KV Cache (#1812) | T3 |
| 2024-02-23 | [`e30a457a8369`](https://github.com/mlc-ai/mlc-llm/commit/e30a457a8369f64cb38de1cc6357db23aacf349b) | `sampling-output` | [Serving][Refactor] Logit processor and logit bias support (#1828) | T24, T61 |
| 2024-02-24 | [`bcb9b6a33a67`](https://github.com/mlc-ai/mlc-llm/commit/bcb9b6a33a672a70d760c9a8b03234124aab50c4) | `sampling-output` | [Serving][Grammar] BNF grammar simplifier and matcher (#1801) | T63 |
| 2024-02-28 | [`52d002fd71ef`](https://github.com/mlc-ai/mlc-llm/commit/52d002fd71eff2789f6335452556524806cb0638) | `kv-cache` | [KVCache] Migrate Baichuan model to PagedKVCache (#1854) | T3 |
| 2024-02-28 | [`745631477591`](https://github.com/mlc-ai/mlc-llm/commit/74563147759144dd6885f6f9e7d22e018a9a7a80) | `attention` | [KVCache] Add max num threads awareness to KVCache kernels (#1822) | T4 |
| 2024-02-29 | [`1f70d7177c25`](https://github.com/mlc-ai/mlc-llm/commit/1f70d7177c25162d159ad3d526bfb2c8061c5638) | `attention` | [SLM] RWKV5 World Support (#1787) | T20 |
| 2024-03-01 | [`5f2a06e5508e`](https://github.com/mlc-ai/mlc-llm/commit/5f2a06e5508eba19bfd5e9156ddad8b88329f7e6) | `sampling-output` | [Serving][Grammar] Integrate JSON grammar into the generation pipeline (#1867) | T63 |
| 2024-03-02 | [`7806dee5c455`](https://github.com/mlc-ai/mlc-llm/commit/7806dee5c4554f02876ec03bf4e61ff0aaa49be3) | `kv-cache` | [Serving] Support "n" for parallel generation (#1868) | T30 |
| 2024-03-02 | [`e8b5b0bd9eff`](https://github.com/mlc-ai/mlc-llm/commit/e8b5b0bd9eff8474beda7d20642594f0d65602aa) | `attention` | [Attn] Use float32 accumulation in attention kernel (#1870) | T52 |
| 2024-03-03 | [`731616e9ba4e`](https://github.com/mlc-ai/mlc-llm/commit/731616e9ba4e521718114fce693e794a8e8ad90d) | `kv-cache` | [SLM] Migrate Phi-2 to paged KV Cache #1871 (#1872) | T3 |
| 2024-03-04 | [`25877f9ff909`](https://github.com/mlc-ai/mlc-llm/commit/25877f9ff909bbe8c6af7301b5334e832e3af373) | `kv-cache` | [Serving] Estimate KV cache memory usage with metadata (#1888) | T29 |
| 2024-03-04 | [`aeb55f1e721c`](https://github.com/mlc-ai/mlc-llm/commit/aeb55f1e721c4b77a3b3bbfc47a193679d2bda08) | `kv-cache` | [KVCache] Migrate bigcode arch to PagedKVCache (#1891) | T3, T10 |
| 2024-03-04 | [`ef2db85873d6`](https://github.com/mlc-ai/mlc-llm/commit/ef2db85873d6e9d5c619d9b15cd839564ef8fdc2) | `kv-cache` | [KVCache] Qwen 1.0 Model PagedKV Support (#1887) | T3 |
| 2024-03-04 | [`ffef890c0650`](https://github.com/mlc-ai/mlc-llm/commit/ffef890c0650b5bb521447f0275ea9791092b492) | `kv-cache` | [SLM] Update StableLM model and migrate it to paged KV Cache (#1882) | T3 |
| 2024-03-05 | [`b345a9e10881`](https://github.com/mlc-ai/mlc-llm/commit/b345a9e10881deeed6e5297c076328c3ad27c074) | `kernels` | [Python] Enable "thrust" for CUDA by default (#1866) | T9 |
| 2024-03-07 | [`1eaef7c23b03`](https://github.com/mlc-ai/mlc-llm/commit/1eaef7c23b03f639f1adf0b44a6d3d813a379d3f) | `kv-cache` | [KVCache]Migrate Qwen2 model to PagedKVCache (#1903) | T3 |
| 2024-03-07 | [`88ac813cf339`](https://github.com/mlc-ai/mlc-llm/commit/88ac813cf33922fee5924cb2c9fa191c0def3a92) | `parallelism` | [Model] Remove redundant 'batch_forward' and move broadcast (#1900) | T35 |
| 2024-03-07 | [`a41f9037c4a7`](https://github.com/mlc-ai/mlc-llm/commit/a41f9037c4a7d971f6ba70be935d7bf2b453f635) | `memory` | [Serving] Address embedding lookup OOM issue (#1899) | T58 |
| 2024-03-08 | [`1b3cfd599e04`](https://github.com/mlc-ai/mlc-llm/commit/1b3cfd599e0493db66168c1ed13c3fa3d00de46e) | `cpu-overhead` | [Serving] Avoid unnecessary worker sync in Model (#1909) | T58 |
| 2024-03-08 | [`3f05a1f58787`](https://github.com/mlc-ai/mlc-llm/commit/3f05a1f587871cffabcf5884a515e6eff0e38a53) | `kernels` | [Pass] Low batch GEMM using GEMV-like schedule (#1769) | T22 |
| 2024-03-08 | [`3f3e3fdad467`](https://github.com/mlc-ai/mlc-llm/commit/3f3e3fdad467c7eb61904089e2c29d4e81edeee2) | `kernels` | [Model] Eliminate the reshape in embedding func (#1908) | — |
| 2024-03-09 | [`448c5c408659`](https://github.com/mlc-ai/mlc-llm/commit/448c5c408659e45cbd1d351a6e4ec2a2ab3bed2e) | `sampling-output` | [Serving][Grammar] Enhance GrammarStateMatcher to support general grammar (#1917) | T63 |
| 2024-03-10 | [`b44cdc53381b`](https://github.com/mlc-ai/mlc-llm/commit/b44cdc53381bd804ef000775bb280de1c7ca6439) | `attention` | [Android] Improve perf of TIR PagedAttn kernel on Android (#1915) | T4 |
| 2024-03-11 | [`20efccb76285`](https://github.com/mlc-ai/mlc-llm/commit/20efccb7628562974794a1d9d96763bea2cd2f90) | `quantization` | Deprecate old flow (#1928) | T1, T3, T5, T6, T20, T31, T41, T42, T43, T44, T45, T53, T59, T67 |
| 2024-03-12 | [`5b8c529e9704`](https://github.com/mlc-ai/mlc-llm/commit/5b8c529e9704abd09b0432da6dcb4b013fdf43b1) | `sampling-output` | [Serve] Introducing GPU sampler for CUDA (#1934) | T9 |
| 2024-03-13 | [`73b99655d4de`](https://github.com/mlc-ai/mlc-llm/commit/73b99655d4dec2f66c16b907e8bacc35414e7e6a) | `hardware-backends` | [Serve] Constrain KV cache capacity on Metal (#1943) | T29 |
| 2024-03-14 | [`2872f70be279`](https://github.com/mlc-ai/mlc-llm/commit/2872f70be279a289f5823c5ccfda474c4531e373) | `sampling-output` | [LogitProcessor] Add max thread awareness to logit processing kernels (#1955) | T24 |
| 2024-03-16 | [`edffce44c555`](https://github.com/mlc-ai/mlc-llm/commit/edffce44c55539ca43c3eff4b4022dd628205cb7) | `kv-cache` | [Model] Migrate Mistral to use PagedKVCache (#1967) | T31 |
| 2024-03-20 | [`c74f176a5eeb`](https://github.com/mlc-ai/mlc-llm/commit/c74f176a5eeb07758e2cac115aa0ddbc6917986d) | `kernels` | [Model] Use optimized group gemm for Mixtral (#1988) | T49 |
| 2024-03-21 | [`0772940d3037`](https://github.com/mlc-ai/mlc-llm/commit/0772940d3037a0fa311607d54eb566c0e028b79c) | `parallelism` | [Compiler] Support IPC memory and customized all-reduce kernels (#1990) | T36 |
| 2024-03-25 | [`ab9fa81321ea`](https://github.com/mlc-ai/mlc-llm/commit/ab9fa81321ead4f5ceb8b54c31234ea1ffa7a451) | `parallelism` | [SLM] Qwen2 Multi-GPU support (#1985) | T35 |
| 2024-03-27 | [`0a23af5fe9a6`](https://github.com/mlc-ai/mlc-llm/commit/0a23af5fe9a688bf3f3c24c95dc30e6314f85e7b) | `parallelism` | [Compiler] Support AUTO mode for all-reduce strategy (#2034) | T36 |
| 2024-03-27 | [`2d68e64fe790`](https://github.com/mlc-ai/mlc-llm/commit/2d68e64fe7905263398be5bb904a9862c3668897) | `graphs-compilation` | [Pipeline] Defer GPU IPC memory lowering (#2038) | T14, T36 |
| 2024-03-27 | [`a0c0f2105f4a`](https://github.com/mlc-ai/mlc-llm/commit/a0c0f2105f4a92482dcff3fd36442f500d00df65) | `parallelism` | [SLM] Baichuan Multi-GPU support (#2037) | T35 |
| 2024-03-28 | [`4255a451172f`](https://github.com/mlc-ai/mlc-llm/commit/4255a451172fdcaf3e9ea751eddc346071652663) | `tooling` | [Serving] Support NVTX for benchmarking (#2043) | T67 |
| 2024-03-28 | [`cf8d458225a9`](https://github.com/mlc-ai/mlc-llm/commit/cf8d458225a9fca53eaad5f722691b875b1e17d2) | `cpu-overhead` | [Model] Skip TVMSynchronize when tracing is not enabled (#2041) | T26 |
| 2024-03-29 | [`203afab8a932`](https://github.com/mlc-ai/mlc-llm/commit/203afab8a9328f287e2b660508f36f72e9859207) | `graphs-compilation` | [Pipeline] Insert hints to enable cuda graph symbolic capture (#2050) | T14 |
| 2024-03-29 | [`522db058853a`](https://github.com/mlc-ai/mlc-llm/commit/522db058853aa2b83d44b2214707a6f41d873f60) | `cpu-overhead` | [Serve] Separate callback invocation to another thread in AsyncEngine (#2046) | T27 |
| 2024-03-30 | [`2600a70dcb28`](https://github.com/mlc-ai/mlc-llm/commit/2600a70dcb28301f21d446c4b08f67734436793c) | `parallelism` | [SLM] Stablelm Multi-GPU support (#2052) | T35 |
| 2024-03-30 | [`9ecc00edd3cf`](https://github.com/mlc-ai/mlc-llm/commit/9ecc00edd3cff739cfbd4ae781409d98060a8ac2) | `kv-cache` | [KVCache] Introducing single page copy func for KV cache fork (#2060) | T30 |
| 2024-03-30 | [`af7ef3e2aaed`](https://github.com/mlc-ai/mlc-llm/commit/af7ef3e2aaed09aa06654f67662b395869628431) | `cpu-overhead` | [Serving] Support copy stream in LogitProcessor and GPUSampler (#2058) | T24, T26 |
| 2024-03-31 | [`5243b27a383c`](https://github.com/mlc-ai/mlc-llm/commit/5243b27a383c1d111503a35d1c1ad74cc4455962) | `attention` | [SLM] Add support for RWKV6 model  (#1977) | T20 |
| 2024-03-31 | [`ed62796189ac`](https://github.com/mlc-ai/mlc-llm/commit/ed62796189ac99046ee94abc18e7c0d7fdf4a765) | `kv-cache` | [Serve] Fork sequence at specified positions (#2067) | T30 |
| 2024-04-01 | [`b7416c0297da`](https://github.com/mlc-ai/mlc-llm/commit/b7416c0297dae281a12aa0c94051b53ea2d09404) | `batching-scheduling` | [Serving] Support input chunking (#2069) | T7 |
| 2024-04-01 | [`eb3d1e457704`](https://github.com/mlc-ai/mlc-llm/commit/eb3d1e457704d2e3dca07decfadef2bbe9527ee7) | `parallelism` | [SLM] Internlm Multi-GPU support (#2072) | T35 |
| 2024-04-02 | [`5bc3ffa6f682`](https://github.com/mlc-ai/mlc-llm/commit/5bc3ffa6f682a4cf42fdeba3a4c505d0e7c08c3c) | `parallelism` |  [SLM] Qwen Multi-GPU support (#2075) | T35 |
| 2024-04-03 | [`1d345273f086`](https://github.com/mlc-ai/mlc-llm/commit/1d345273f086abf5ef1c9dcc592148841bd5a6a9) | `cpu-overhead` | [Disco] Set worker CPU affinity with env variable (#2042) | T27 |
| 2024-04-03 | [`7f1aacc01d75`](https://github.com/mlc-ai/mlc-llm/commit/7f1aacc01d75b7f1c44980d5a9e91364dff44154) | `quantization` | [Quantization] Introduce PerTensor and F8 quantization (#2079) | T47, T49 |
| 2024-04-11 | [`880c68a00d61`](https://github.com/mlc-ai/mlc-llm/commit/880c68a00d6138590b206e9d8703d4bee9047c82) | `attention` | Enable flashinfer when group_size == 6 (#2124) | T10 |
| 2024-04-12 | [`4dfb9f070fe8`](https://github.com/mlc-ai/mlc-llm/commit/4dfb9f070fe865ea8299a85e4e6557e6a2042785) | `speculative-decoding` | [SpecDecode] Support Eagle in speculative decoding (#2080) | T33 |
| 2024-04-12 | [`65e4a56ddb39`](https://github.com/mlc-ai/mlc-llm/commit/65e4a56ddb3939bf3746a132b087d4a905bd4cf4) | `memory` | [Pass] Attach non-negative TIR var attributes (#2125) | T8 |
| 2024-04-14 | [`a361119184bc`](https://github.com/mlc-ai/mlc-llm/commit/a361119184bc1c85ff4d35d7bf22c1fced577c0a) | `parallelism` | [SLM] Chatglm3 Multi-GPU support (#2123) | T35 |
| 2024-04-16 | [`4cbda040176d`](https://github.com/mlc-ai/mlc-llm/commit/4cbda040176dce418838908244ce8c0bf569d94f) | `hardware-backends` | [Target] Update Target tags (#2141) | T4 |
| 2024-04-17 | [`9f9436b6f7ef`](https://github.com/mlc-ai/mlc-llm/commit/9f9436b6f7ef7487c129f984c8a7784b70765296) | `tooling` | [Serving] Support 'DebugCallFuncOnAllAllWorker' and CUDA profiler (#2148) | T67 |
| 2024-04-17 | [`e9a4a0bf719a`](https://github.com/mlc-ai/mlc-llm/commit/e9a4a0bf719a7c4fd42b438cf9e159a1e8d72590) | `quantization` | [Quantization] Add e4m3 mode and enable fp8 storage type (#2154) | T47 |
| 2024-04-18 | [`7d3f34e686ee`](https://github.com/mlc-ai/mlc-llm/commit/7d3f34e686ee64ffd207595043656ff88360d51f) | `quantization` | Revert "[Quantization] Add e4m3 mode and enable fp8 storage type" (#2158) | T47 |
| 2024-04-19 | [`9216467cda60`](https://github.com/mlc-ai/mlc-llm/commit/9216467cda604978c702ef336eb46f0e1afaf82b) | `quantization` | [Quantization] Add e4m3 mode and enable fp8 storage type (reland #2154) (#2161) | T47 |
| 2024-04-21 | [`830c908f6528`](https://github.com/mlc-ai/mlc-llm/commit/830c908f6528eb513bbaa9ec797d0de447918799) | `speculative-decoding` | [Op] Batch verify for speculative decoding (#2186) | T11 |
| 2024-04-22 | [`12647d57c4f3`](https://github.com/mlc-ai/mlc-llm/commit/12647d57c4f3c8a86d2212764319e11a564d78c1) | `kv-cache` | [Serving] Paged Radix Tree for Prefix Caching (#2183) | T12 |
| 2024-04-22 | [`651c2a0c295a`](https://github.com/mlc-ai/mlc-llm/commit/651c2a0c295a85fe70469382c297b4de4e2ea4f3) | `sampling-output` | [Sampler] Enable GPU sampler for draft verification (#2198) | T9, T11 |
| 2024-04-23 | [`d7c5a6e300d9`](https://github.com/mlc-ai/mlc-llm/commit/d7c5a6e300d9d30bdddddfeadce1ce23744ba02b) | `sampling-output` | [Sampler] Prob renormalization with top p for spec decoding (#2201) | T61 |
| 2024-04-25 | [`55b5c007d065`](https://github.com/mlc-ai/mlc-llm/commit/55b5c007d065f20d3168afc83384111dd46d278c) | `hardware-backends` | [Android ] Enable OpenCL host pointer usage (#2215) | T54 |
| 2024-04-25 | [`85fffee2d9dc`](https://github.com/mlc-ai/mlc-llm/commit/85fffee2d9dc4083ec406dd6e983cda65def18c5) | `hardware-backends` | [PYTHON][KVCACHE] Enhance the thread limit for opencl (#2216) | T4 |
| 2024-04-26 | [`93c560b470a5`](https://github.com/mlc-ai/mlc-llm/commit/93c560b470a5e4c8105eddd34e0cc118d2b9d9e6) | `sampling-output` | [Op] Top-p cutoff pivot (#2221) | T62 |
| 2024-04-26 | [`ff72113272a4`](https://github.com/mlc-ai/mlc-llm/commit/ff72113272a4e5073c4ed18c6a11b80a3f677755) | `kernels` | [Pass] Support two-stage softmax (#2220) | T23 |
| 2024-04-27 | [`8e7b38a6678f`](https://github.com/mlc-ai/mlc-llm/commit/8e7b38a6678fa831b347b5525b89571aa7a2f0df) | `speculative-decoding` | [Op] Batch Verify: accept proposal when p and q are close enough (#2236) | T11 |
| 2024-04-29 | [`3cb2ee83324d`](https://github.com/mlc-ai/mlc-llm/commit/3cb2ee83324dca47e7490209484b0a314372145d) | `sampling-output` | [Sampler] FlashInfer sampling func integration (#2224) | T9 |
| 2024-04-30 | [`51391c3c1b72`](https://github.com/mlc-ai/mlc-llm/commit/51391c3c1b720378694c876ca8b84d8cc9400907) | `speculative-decoding` | [Eagle] Avoid worker - engine transfer for hidden states (#2256) | T33 |
| 2024-04-30 | [`afde65c8dc03`](https://github.com/mlc-ai/mlc-llm/commit/afde65c8dc03c724691cf56c6b1e7595260e6116) | `speculative-decoding` | [Serving] Introduce DraftTokenWorkspaceManager (#2250) | T11 |
| 2024-05-01 | [`9941b4fff01d`](https://github.com/mlc-ai/mlc-llm/commit/9941b4fff01d533809cb0924baf551b4dee577a3) | `cpu-overhead` | [Sampler] Avoid unnecessary sync in GPU verifier (#2260) | T11, T26 |
| 2024-05-03 | [`c0306602492c`](https://github.com/mlc-ai/mlc-llm/commit/c0306602492c8a6c89eb0dd679a0ef50f5313173) | `sampling-output` | [Fix] Fix the two-stage softmax func by removing log2e (#2269) | T23 |
| 2024-05-04 | [`c166a900a86b`](https://github.com/mlc-ai/mlc-llm/commit/c166a900a86b7c6ce2d7b3599030df5bddfd85fd) | `sampling-output` | [Sampler] Use pivot-based renormalization for top-p sampling (#2272) | T62 |
| 2024-05-05 | [`23636e5c0f4e`](https://github.com/mlc-ai/mlc-llm/commit/23636e5c0f4ede72e143ed1168a22860b814a59b) | `memory` | [GenConfig] Set upper bound for prefill chunk size (#2278) | T7 |
| 2024-05-06 | [`cd0993390e96`](https://github.com/mlc-ai/mlc-llm/commit/cd0993390e964523f7a69d07c1b92796ce0c8a8a) | `sampling-output` | [Pass] Attach manual softmax-with-temperature (#2280) | T23 |
| 2024-05-07 | [`3621bf63b53f`](https://github.com/mlc-ai/mlc-llm/commit/3621bf63b53f494888a0c2ce1fae9136315c1e15) | `speculative-decoding` | [Eagle] Run additional decode for draft model when all proposals are accepted (#2294) | T33 |
| 2024-05-07 | [`d01e1fcaa9ea`](https://github.com/mlc-ai/mlc-llm/commit/d01e1fcaa9eae0d95fac7847c45ba3d962626c12) | `hardware-backends` | [CMAKE][BUILD] Add config option to enable OpenCL Host ptr (#2287) | T54 |
| 2024-05-08 | [`65f97160133c`](https://github.com/mlc-ai/mlc-llm/commit/65f97160133c1264ca85bea5e940199ca778d811) | `sampling-output` | [LLM-CHAT] Enable gpu softmax for penality softmax (#2288) | T24 |
| 2024-05-08 | [`c5801409cf55`](https://github.com/mlc-ai/mlc-llm/commit/c5801409cf555c925dfbbae42abdf7d1c9a2f8bc) | `attention` | [KVCACHE][TIR] Improved tir schedule for decode tir page attention (#2289) | T4 |
| 2024-05-09 | [`33c15e72a356`](https://github.com/mlc-ai/mlc-llm/commit/33c15e72a3567292cba577ea7f89652ec9f2bd6e) | `graphs-compilation` | Enable cuda graph for batch_verify (#2304) | T14 |
| 2024-05-10 | [`347222cfc158`](https://github.com/mlc-ai/mlc-llm/commit/347222cfc158e0a2cf28ac26e5de4f3e75d3778d) | `kernels` | Skip cublas dispatch for single batch (#2315) | T43 |
| 2024-05-14 | [`2bbbd52cde62`](https://github.com/mlc-ai/mlc-llm/commit/2bbbd52cde62aeed2d0a6f7975c5af81ba84da4a) | `kernels` | Fix cublas offloading (#2343) | T43 |
| 2024-05-14 | [`b247f8d2c733`](https://github.com/mlc-ai/mlc-llm/commit/b247f8d2c733c71924c4afc2abc427f6c8d0ab91) | `speculative-decoding` | [Serving] Add Medusa speculative decoding (#2337) | T33 |
| 2024-05-14 | [`bc6e3eddbd09`](https://github.com/mlc-ai/mlc-llm/commit/bc6e3eddbd0979d365d8f8586c2c88d480bc1699) | `sampling-output` | [Serving][Grammar] Refactor GrammarStateMatcher and support LLaMA-3 (#2335) | T63 |
| 2024-05-20 | [`2146f1524d2e`](https://github.com/mlc-ai/mlc-llm/commit/2146f1524d2ea38e1120794e011dc597bec67889) | `memory` | [Fix][Serving] Respect sliding window size in config inference (#2364) | T29, T31 |
| 2024-05-21 | [`5444fd5aba87`](https://github.com/mlc-ai/mlc-llm/commit/5444fd5aba87e3a4e14a7ae697d49b3df8e7407e) | `kv-cache` | [Serving] Prefix Cache (#2295) | T12 |
| 2024-05-22 | [`a5e71b39374c`](https://github.com/mlc-ai/mlc-llm/commit/a5e71b39374c83cddb1bcd4bd1ea48104f6d2eca) | `tooling` | [CLI] Migrate CLI to use the new Engine (#2375) | T67 |
| 2024-05-24 | [`b18284bfcf87`](https://github.com/mlc-ai/mlc-llm/commit/b18284bfcf87062109bf56cc159af0aae57eab35) | `sampling-output` | [Serving] Enable GPU Sampling (#2368) | T9 |
| 2024-05-24 | [`d12afce87416`](https://github.com/mlc-ai/mlc-llm/commit/d12afce87416b31d5da3a457048c3ccfed3da1e2) | `attention` | [Op] Tree attention (#2376) | T34 |
| 2024-05-27 | [`102592697d29`](https://github.com/mlc-ai/mlc-llm/commit/102592697d29398f792c34d67544c4ed07450180) | `graphs-compilation` | [Compile] Skip CUDA graph rewrite when target is not CUDA (#2433) | T66 |
| 2024-05-27 | [`be15b2293c99`](https://github.com/mlc-ai/mlc-llm/commit/be15b2293c994d019a1b3717a1529b7ddd9b402d) | `batching-scheduling` | [Refactor] Remove ChatModule (#2440) | T7, T24, T58, T60, T67 |
| 2024-05-29 | [`249b9452bbba`](https://github.com/mlc-ai/mlc-llm/commit/249b9452bbbae3e120bff668c73b806b15f1339b) | `quantization` |  Implemented FP8 calibration (#2454) | T47 |
| 2024-05-29 | [`c4d337d94e6a`](https://github.com/mlc-ai/mlc-llm/commit/c4d337d94e6ad064b382ef94570059239a41a2c5) | `graphs-compilation` | [CUDA] Turn on cuda graph at O2 (#2467) | T14, T66 |
| 2024-05-29 | [`e0e779a0a021`](https://github.com/mlc-ai/mlc-llm/commit/e0e779a0a021a00cac7fa44344fc46d5a169d37a) | `memory` | [Serving] Use preferred host memory for host NDArrays (#2468) | T24, T26 |
| 2024-06-03 | [`71828b03276c`](https://github.com/mlc-ai/mlc-llm/commit/71828b03276c86b51c583685009ed2dc33d3e4ef) | `tooling` | [Bench] Add mlc bench (#2474) | T67 |
| 2024-06-04 | [`c0c33a530578`](https://github.com/mlc-ai/mlc-llm/commit/c0c33a53057865d2a8ca2b425732399d5f595af2) | `speculative-decoding` | [Serving] PagedKVCache tree-attention integration (#2487) | T34 |
| 2024-06-04 | [`d6f7a58e9c85`](https://github.com/mlc-ai/mlc-llm/commit/d6f7a58e9c85dcbddc542aa4da656ea10af6a104) | `sampling-output` | [Sampler] Enhance checks for whether FlashInfer is enabled (#2502) | T9 |
| 2024-06-05 | [`64e33c5997d8`](https://github.com/mlc-ai/mlc-llm/commit/64e33c5997d8c820865ef5f6c5981750df51ea5d) | `quantization` | [FP8] Use f32 scale to enable better fusion (#2505) | T47 |
| 2024-06-06 | [`61f56230c649`](https://github.com/mlc-ai/mlc-llm/commit/61f56230c64943a287000bfbc88d920d5f38b1e1) | `sampling-output` | [Sampler] Skip top-p renormalization if top-p is 1 in CPUSampler (#2528) | T61 |
| 2024-06-11 | [`42f146d49586`](https://github.com/mlc-ai/mlc-llm/commit/42f146d495862f36144a7bbe9a3e966c513e1e36) | `sampling-output` | [Serving][Grammar] Jump-forward decoding (#2551) | T64 |
| 2024-06-12 | [`dcece515ec90`](https://github.com/mlc-ai/mlc-llm/commit/dcece515ec9063b3e11c558382d94ff3f6526379) | `speculative-decoding` | [Serving] Apply tree structure in draft token verification (#2563) | T34 |
| 2024-06-13 | [`94a029526b22`](https://github.com/mlc-ai/mlc-llm/commit/94a029526b224a577ecec366578476ebdc05fbd4) | `parallelism` | [Model] Support Multi-GPU for Qwen-MoE model (#2573) | T35 |
| 2024-06-25 | [`6a48a02eb9a9`](https://github.com/mlc-ai/mlc-llm/commit/6a48a02eb9a96988dfc22bbe0bd95dd0305be1dc) | `batching-scheduling` | [Serving] Hybrid prefill (#2604) | T13 |
| 2024-07-01 | [`fbb6a48fa606`](https://github.com/mlc-ai/mlc-llm/commit/fbb6a48fa606fd5eba9a8a5e085da2692c433273) | `build` | [Android] Reduce binary size (#2606) | T27, T51, T57 |
| 2024-07-07 | [`5165a583d9db`](https://github.com/mlc-ai/mlc-llm/commit/5165a583d9dbe0f92715e02e4283e3fece71887f) | `parallelism` | [SLM] Internlm2 Multi-GPU support (#2626) | T35 |
| 2024-07-07 | [`c6122d73e85a`](https://github.com/mlc-ai/mlc-llm/commit/c6122d73e85a15556691d4379c1c897d0cc84f49) | `cpu-overhead` | [Serving] Merge multiple token embedding lookup into one (#2629) | T25 |
| 2024-07-13 | [`23459002cc66`](https://github.com/mlc-ai/mlc-llm/commit/23459002cc6649aa77b0f5bd1e10ad787dbb9ae1) | `cpu-overhead` | [Engine] Reduce action post-process overhead (#2653) | T25 |
| 2024-07-14 | [`17ad72c6a82b`](https://github.com/mlc-ai/mlc-llm/commit/17ad72c6a82b4a112d614839ede3f50e634f7cb4) | `cpu-overhead` | [PrefixCache] Defer sequence extension (#2654) | T12, T25 |
| 2024-07-15 | [`baeb195b7922`](https://github.com/mlc-ai/mlc-llm/commit/baeb195b79229e5ff68f9518013acf4bcd365f51) | `cpu-overhead` | [Engine] Lazy recompute in GetRunningRequestStateEntries (#2655) | T25 |
| 2024-07-16 | [`c06bb3969b1d`](https://github.com/mlc-ai/mlc-llm/commit/c06bb3969b1d14db3ade81cdc7ebd46f2a2c0a52) | `parallelism` |  [SLM] Starcoder2 Multi-GPU support (#2662) | T35 |
| 2024-07-17 | [`4c4f060f87e4`](https://github.com/mlc-ai/mlc-llm/commit/4c4f060f87e4bdb3a6af61d93d1548cc1d42576b) | `cpu-overhead` | [Engine] Defer the collection of decode inputs in prefill (#2668) | T13, T25 |
| 2024-07-28 | [`6156dc3a2128`](https://github.com/mlc-ai/mlc-llm/commit/6156dc3a2128b9c9f05863ed38ec995c31f6e00a) | `batching-scheduling` | [Serve] Expose prefill mode option (#2701) | T13 |
| 2024-07-29 | [`da06a06db98a`](https://github.com/mlc-ai/mlc-llm/commit/da06a06db98a8097df08fee765051db34e955a51) | `batching-scheduling` | [Fix] Fix hybrid prefill disabled (#2705) | T13 |
| 2024-07-30 | [`3c7a6d52eb92`](https://github.com/mlc-ai/mlc-llm/commit/3c7a6d52eb92045fd9f70e03ab1142daad6733cc) | `parallelism` | Turn on custom allreduce by default in O3 (#2706) | T36, T66 |
| 2024-07-30 | [`95f8797971f3`](https://github.com/mlc-ai/mlc-llm/commit/95f8797971f3d1bb0baceb9df62afcf123df7929) | `tooling` | [Bench] Revamp benchmark submodule (#2702) | T67 |
| 2024-08-05 | [`3efd4de41fd5`](https://github.com/mlc-ai/mlc-llm/commit/3efd4de41fd5f26e4fa86b04752257fb1210a3dd) | `cpu-overhead` | [Engine] Reducing MLC engine CPU overhead (#2756) | T25 |
| 2024-08-06 | [`cfb6f5866ebe`](https://github.com/mlc-ai/mlc-llm/commit/cfb6f5866ebe76dae6e423e126767b66e9c5f23c) | `parallelism` | [Engine] Initial support of pipeline parallelism (#2757) | T39 |
| 2024-08-09 | [`d4977902d2ca`](https://github.com/mlc-ai/mlc-llm/commit/d4977902d2cae8f262de8c5122403378c233a940) | `hardware-backends` | [Windows] Windows build target definitions for adreno (#2785) | T4 |
| 2024-08-19 | [`73bfbe6a458e`](https://github.com/mlc-ai/mlc-llm/commit/73bfbe6a458eb11b4d2c14c9dd847218450a196c) | `kernels` | [Op] Improve the RoPE embedding implementation (#2816) | T15 |
| 2024-08-19 | [`78494f624839`](https://github.com/mlc-ai/mlc-llm/commit/78494f62483973183cf213a6627b376a1f90008f) | `loading-startup` | [MultiGPU] Enable pre-sharding for pipeline parallelism (#2825) | T38, T39 |
| 2024-08-22 | [`9f87508d1d1e`](https://github.com/mlc-ai/mlc-llm/commit/9f87508d1d1e1b8fc5a1708979e3815f016027b8) | `parallelism` | [SLM] MiniCPM Multi-GPU support (#2826) | T35 |
| 2024-08-23 | [`3869fa1531fc`](https://github.com/mlc-ai/mlc-llm/commit/3869fa1531fc7b6edf30cb1b891fdabf3c10b62d) | `hardware-backends` | [ROCm] hipBLAS integration (#2830) | T43, T66 |
| 2024-08-26 | [`ae0853e2e2fd`](https://github.com/mlc-ai/mlc-llm/commit/ae0853e2e2fdf76ca1e0ef305915f3f80b9e2aaf) | `attention` | [Model] Use attention kernel implemented by tir for CLIP vision encoder (#2827) | T4 |
| 2024-08-27 | [`66730dc0b7af`](https://github.com/mlc-ai/mlc-llm/commit/66730dc0b7afce2dc5a7afe6f32c5dd82ce6cc0f) | `kv-cache` | [Fix] Improve prefill policy for prefix cache reuse (#2859) | T12 |
| 2024-08-28 | [`5a1bd3c1b08b`](https://github.com/mlc-ai/mlc-llm/commit/5a1bd3c1b08bdd75835eea9682a1ce41616e60bc) | `kv-cache` | [Python] Reuse KVCache classes from TVM (#2857) | T3, T4, T10, T18, T34 |
| 2024-09-02 | [`cbaa2d0d3bb4`](https://github.com/mlc-ai/mlc-llm/commit/cbaa2d0d3bb40c4f754aac2ad58835d127e6829f) | `speculative-decoding` | [Engine] Preparation for switching between spec-decode mode and normal mode (#2867) | T11 |
| 2024-09-06 | [`20e7c4c59083`](https://github.com/mlc-ai/mlc-llm/commit/20e7c4c590835af67e9d7c7455a463c547e2179a) | `speculative-decoding` | [Serving] Tree drafting (#2879) | T34 |
| 2024-09-16 | [`52c96ac93b59`](https://github.com/mlc-ai/mlc-llm/commit/52c96ac93b5940db89b40f874909a6e63506d0d5) | `speculative-decoding` | [Engine][Spec] Initiali adaptive speculative decoding (#2906) | T11 |
| 2024-09-18 | [`66fd62df1b68`](https://github.com/mlc-ai/mlc-llm/commit/66fd62df1b68d1182623d7a934469ecbfa61422c) | `batching-scheduling` | [Model] Udpate default prefill chunk size and max batch size (#2917) | T7 |
| 2024-09-23 | [`cb333ea17e98`](https://github.com/mlc-ai/mlc-llm/commit/cb333ea17e98def076c91f63add572ecb7c45e34) | `kernels` | [Vision] Make image_embed kernel input layout NHWC to eliminate permute_dim (#2933) | — |
| 2024-09-27 | [`d89016c43d38`](https://github.com/mlc-ai/mlc-llm/commit/d89016c43d38a53157234274bfd2a2b7efec8193) | `quantization` | [CUTLASS] Add FP8 gemm kernels (#2936) | T47 |
| 2024-09-27 | [`fe79e9accbb7`](https://github.com/mlc-ai/mlc-llm/commit/fe79e9accbb73c2c2bf2a8028886796c2c25355e) | `sampling-output` | [Fix] Repetition penalty calculation fix (#2937) | T24 |
| 2024-09-30 | [`d2cd68edf24a`](https://github.com/mlc-ai/mlc-llm/commit/d2cd68edf24abdd6414d87b857dd942a015be8da) | `loading-startup` | [SERVE][OPENCL] Pre compiler cache enable for opencl (#2954) | T55 |
| 2024-10-16 | [`3e8d4dd42279`](https://github.com/mlc-ai/mlc-llm/commit/3e8d4dd42279e9b9f2562870e4a4a943c95b05df) | `kernels` | [Model] Optimize image preprocess for vision model (#2981) | — |
| 2024-10-22 | [`42237203803f`](https://github.com/mlc-ai/mlc-llm/commit/42237203803f16796fd4831c6ac8d95a5ec41556) | `parallelism` | [SLM] Deepseek Multi-GPU support (#2988) | T35 |
| 2024-11-11 | [`9214f71f78fa`](https://github.com/mlc-ai/mlc-llm/commit/9214f71f78fa4e4ee19db28274654e909686d472) | `sampling-output` | [Grammar] Migrate to XGrammar (#3015) | T63, T64 |
| 2024-11-15 | [`967fb76cbcd2`](https://github.com/mlc-ai/mlc-llm/commit/967fb76cbcd2709eed24a5e73f2a0ee79049e5a5) | `memory` | [Model] Update default prefill chunk size of Deepseek (#3009) | T7 |
| 2024-11-16 | [`e283cd09ac37`](https://github.com/mlc-ai/mlc-llm/commit/e283cd09ac3793eb7471030af4f6b4fb4abf8c97) | `graphs-compilation` | [JIT] Support overriding optimization flags in JIT (#3032) | T66 |
| 2024-11-21 | [`d23d6f51e4d7`](https://github.com/mlc-ai/mlc-llm/commit/d23d6f51e4d72cb5105ae79ecb1e854ca490acb7) | `graphs-compilation` | [C++] Invoke storage allocation for CUDA Graph explicitly (#3042) | T14, T36 |
| 2024-12-16 | [`5c9ebcb5602c`](https://github.com/mlc-ai/mlc-llm/commit/5c9ebcb5602c00b03f14868bfe98e6b0daa9e2be) | `disaggregation` | [Serve] MicroServing Implementation (#3064) | T36, T40, T66 |
| 2024-12-18 | [`8a1bfd6f8fa6`](https://github.com/mlc-ai/mlc-llm/commit/8a1bfd6f8fa68f487afc4dc7972d7f26123ccd77) | `disaggregation` | [Serve] MicroServing API refactor (#3071) | T40 |
| 2024-12-19 | [`1825fed682ea`](https://github.com/mlc-ai/mlc-llm/commit/1825fed682ea2217cf65ee082ffcdb4090f53ec5) | `parallelism` | [SLM] GPTJ Multi-GPU support (#3070) | T35 |
| 2025-01-03 | [`3463ab717bf9`](https://github.com/mlc-ai/mlc-llm/commit/3463ab717bf9274f2e3f4bbd7754a51a3505563c) | `kernels` | [Python] Update top-k kernel with TIR meta-programming (#3079) | T50 |
| 2025-01-03 | [`6faf68e92489`](https://github.com/mlc-ai/mlc-llm/commit/6faf68e924899147fd83d10b9c7c8183a4b2d7e1) | `parallelism` | [Compile] Reset custom allreduce flag in O2 mode to NONE (#3081) | T36, T66 |
| 2025-01-04 | [`8243b2b2788f`](https://github.com/mlc-ai/mlc-llm/commit/8243b2b2788f4d2e29de533ed05a5259fa838777) | `parallelism` | [Model] Support multi-GPU for Deepseek-v2 (#3080) | T35 |
| 2025-01-05 | [`60597635082f`](https://github.com/mlc-ai/mlc-llm/commit/60597635082f6888fb50847b27e112102167543a) | `kernels` | [Model] Fix cached buffer allocation and fix dynamic shape in Phi3v (#3082) | T22 |
| 2025-01-08 | [`cf7ae82ce0cf`](https://github.com/mlc-ai/mlc-llm/commit/cf7ae82ce0cfebf6c5805f641463bcc8d58e297f) | `model-architecture` | [Model] Reuse RoPE positions for Deepseek-v2 model (#3084) | T32 |
| 2025-01-24 | [`00f530373c69`](https://github.com/mlc-ai/mlc-llm/commit/00f530373c6961a3070b809e572b980dc5d80766) | `kernels` | [Model] Fused rope implementation for DeepSeek-v2 (#3105) | T15 |
| 2025-01-31 | [`f9da13f45e77`](https://github.com/mlc-ai/mlc-llm/commit/f9da13f45e7738eb62ebd62aa4fe7777d6e43b65) | `attention` | [Model] Initial weight absorption impl for Deepseek-v2/v3 (#3092) | T32 |
| 2025-02-03 | [`b66965c13312`](https://github.com/mlc-ai/mlc-llm/commit/b66965c13312eaeca824a66bc7c1f1d6f6f7927b) | `hardware-backends` | [Backend] Initial support of CPU backend (#3116) | T8, T16, T23, T24, T51, T61 |
| 2025-02-08 | [`ca927c77a51f`](https://github.com/mlc-ai/mlc-llm/commit/ca927c77a51fc664434d644bd2b249fe2bdee30d) | `attention` | [Model] Support weight absorption for DeepSeek-v2 (#3115) | T32 |
| 2025-02-11 | [`b636b2ac5e0c`](https://github.com/mlc-ai/mlc-llm/commit/b636b2ac5e0c8bac6cf2a5427c3380fff856447e) | `hardware-backends` | [CUDA] Blackwell Support Codegen (#3103) | — |
| 2025-03-02 | [`11672d40e0fa`](https://github.com/mlc-ai/mlc-llm/commit/11672d40e0fadd86b3334a8a87d94b8ea4cf5dfa) | `kv-cache` | [KVCache] Refactor KV cache interface and DeepSeek-v2 modeling (#3147) | T18, T32 |
| 2025-03-03 | [`bef6c83dafcb`](https://github.com/mlc-ai/mlc-llm/commit/bef6c83dafcb16977b02d53d8dc6e91ea6e49df3) | `kernels` | [Pipeline] Add CPU GEMV Scheduling in Compilation Pipeline (#3140) | T2, T51 |
| 2025-03-10 | [`d128e59d79bc`](https://github.com/mlc-ai/mlc-llm/commit/d128e59d79bcc28495808c1cd467adca0601d5a5) | `quantization` | [DataType] BF16 Support (#3158) | T1 |
| 2025-03-20 | [`2538b87fa7aa`](https://github.com/mlc-ai/mlc-llm/commit/2538b87fa7aa38b058d8a4b019abfcf19242d88c) | `build` | [Android] Fix header after recent tvm runtime refactor (#3185) | T57 |
| 2025-04-06 | [`1434760b7461`](https://github.com/mlc-ai/mlc-llm/commit/1434760b7461ff7babbc01a71221e7bf1c7005de) | `quantization` | [Model] Deepseek-v3 support (#3192) | T48, T49 |
| 2025-04-21 | [`ff9467e7fdcd`](https://github.com/mlc-ai/mlc-llm/commit/ff9467e7fdcdd76bdeb918b46c90f4bf219eb4be) | `kernels` | [Bfloat16] Added support for bfloat16 in fuse add norm (#3211) | T16 |
| 2025-04-30 | [`f870395c6bb7`](https://github.com/mlc-ai/mlc-llm/commit/f870395c6bb7e90c451553d4a47693d8501c3bb4) | `model-architecture` | [Model] Qwen3 support (#3218) | T50 |
| 2025-04-30 | [`fd8e84aecd7d`](https://github.com/mlc-ai/mlc-llm/commit/fd8e84aecd7d39e29fb422e76cbcbd8803489944) | `quantization` | [Model] Qwen3 FP8 support (#3219) | T48 |
| 2025-05-01 | [`3fb97a7a732f`](https://github.com/mlc-ai/mlc-llm/commit/3fb97a7a732fee7041420a8830a74f06b825708b) | `kernels` | [Optim] Enable cuBLAS GeMM for bfloat16 (#3220) | T43 |
| 2025-06-23 | [`5de1873688bb`](https://github.com/mlc-ai/mlc-llm/commit/5de1873688bbac7c3220bd17d5f9c3326b18f686) | `kv-cache` | [KVCache] Per Layer Sliding Window (#3248) | T29, T31 |
| 2025-06-24 | [`10996d8bc014`](https://github.com/mlc-ai/mlc-llm/commit/10996d8bc014de66bf39aed7b63392cd2cd59772) | `quantization` | [Model] Enable Qwen3 FP8 support on Blackwell GPUs (#3260) | T48, T49 |
| 2025-09-25 | [`9fa51dbb7d59`](https://github.com/mlc-ai/mlc-llm/commit/9fa51dbb7d59a0bf99670d32260fa80f09c60a1e) | `sampling-output` | [Serve] Enable GPU sampler for Metal (#3349) | T9 |
| 2025-10-24 | [`862a73116ef5`](https://github.com/mlc-ai/mlc-llm/commit/862a73116ef58241e85dd1f09e30c8e8f8f8f6af) | `sampling-output` | [Python][Web] Enable sampler on WebGPU (#3365) | T9 |
| 2025-11-25 | [`8b2195c9ab6f`](https://github.com/mlc-ai/mlc-llm/commit/8b2195c9ab6f91f8f7fb404a627a0c318151eefb) | `sampling-output` | [Sampling] Softmax Predicate patch (#3383) | T23 |
| 2025-12-23 | [`6eba7b23f784`](https://github.com/mlc-ai/mlc-llm/commit/6eba7b23f78420607dbd55fc47c19d5bc8309b26) | `quantization` | Add dequantization and block-scale quantizer with activation scale | T48 |
| 2025-12-26 | [`0f7b7631c50b`](https://github.com/mlc-ai/mlc-llm/commit/0f7b7631c50bfcc1484127102d015389f747f4a7) | `quantization` | Add modules_to_not_convert and fix activation scale name | T48 |
| 2025-12-31 | [`e26907727bdd`](https://github.com/mlc-ai/mlc-llm/commit/e26907727bdd4dd3162f2661eeaf64a5efd8dd86) | `quantization` | Revert accidental merge (#3402) | T48 |
| 2026-02-03 | [`af1020e486f2`](https://github.com/mlc-ai/mlc-llm/commit/af1020e486f271c142b64eec973113c290029421) | `quantization` | [Model] Support Ministral 3 (#3409) | T48 |
| 2026-02-09 | [`1a23ff5c3273`](https://github.com/mlc-ai/mlc-llm/commit/1a23ff5c3273956ec49cdad48feae9e4b520ab46) | `hardware-backends` | Add Mac Catalyst (macabi) support for iOS build and packaging (#3406) | — |
| 2026-02-13 | [`c4342edab905`](https://github.com/mlc-ai/mlc-llm/commit/c4342edab905d2aef31f73ed0d768f3ba66ebe4d) | `kernels` | Remove unused mlc_llm.op.position_embedding module (#3424) | T15 |
| 2026-03-01 | [`ac4252a2a4b1`](https://github.com/mlc-ai/mlc-llm/commit/ac4252a2a4b168d8c4323d2ae3a0f379afd71a16) | `batching-scheduling` | fix(serve): add greedy sub-batching for decoder embedding when batch exceeds prefill_chunk_size (#3436) | T6 |
| 2026-03-26 | [`05f79e11b1c5`](https://github.com/mlc-ai/mlc-llm/commit/05f79e11b1c5c54eb93be9dfab5919ff02e336ab) | `kv-cache` | Add Qwen3.5 GatedDeltaNet hybrid model + kHybrid KVStateKind (#3449) | T12, T17, T19, T20, T21, T29, T30, T52 |
| 2026-04-14 | [`63ab82faaf53`](https://github.com/mlc-ai/mlc-llm/commit/63ab82faaf53f079c663a23b3472bcc96184de1d) | `hardware-backends` | [WebGPU] Add --enable-subgroups flag for optional subgroup support (#3431) | T56 |
| 2026-10-30 | [`44fd06d04f22`](https://github.com/mlc-ai/mlc-llm/commit/44fd06d04f22c87820e205b0f2b2e5e6a1f6ca85) | `kv-cache` | [Fix] Correct Gemma 3 sliding-window attention (#3588) | T31 |
| 2026-10-30 | [`95d7fd67b7c4`](https://github.com/mlc-ai/mlc-llm/commit/95d7fd67b7c4e77d56529e0cbcacf95bcfe4f5bf) | `hardware-backends` | [Deps] Bump TVM and adapt to the TIRx split (#3583) | T56, T57 |
| 2026-10-30 | [`a0f0436008fd`](https://github.com/mlc-ai/mlc-llm/commit/a0f0436008fd6668f03bccb562b25fbc5d1a7e33) | `sampling-output` | [Fix] Remove a shared-memory race in the softmax_with_temperature reduction (#3580) | T23 |
| 2026-11-16 | [`87a90ce00289`](https://github.com/mlc-ai/mlc-llm/commit/87a90ce0028901e17ab50ff3ee3caea33c204a5f) | `speculative-decoding` | [Model] Add LFM2 support (#3579) | T11, T12, T19, T30 |
| 2026-11-21 | [`f55364f19854`](https://github.com/mlc-ai/mlc-llm/commit/f55364f1985471e7405936ff79e63d10bf278e58) | `model-architecture` | [Model] Support float32 projection accumulation in Qwen3.5 (#3604) | T52 |
