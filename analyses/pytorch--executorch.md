# ExecuTorch: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [pytorch/executorch](https://github.com/pytorch/executorch) |
| Kategoria w katalogu | Urządzenia mobilne i embedded |
| Przeanalizowany HEAD | [`8710ed343689`](https://github.com/pytorch/executorch/commit/8710ed3436896cc2b925e2a9422c7a7b9dea1e62) z 2026-12-09 |
| Historia | 2023-07-31 – 2026-12-09: 15765 commitów w historii głównej (first-parent) |
| Przegląd | 12909 przejrzanych po opisie, 2856 pominiętych automatycznie (2823 tylko docs, CI albo testy, 33 puste), 2770 związanych z wydajnością, ok. 380 przeczytanych w całości |
| Data analizy | 2026-12-10 |

## Najważniejsze wnioski

- ExecuTorch przenosi jak najwięcej pracy przed uruchomienie. Pamięć aktywacji planuje się przy eksporcie algorytmem greedy po czasie życia tensorów ([T1. Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)), a operacje in-place i widoki usuwają kopie z planu ([T17. Operacje in-place i widoki bez kopii w planie pamięci](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci)). Runtime dostaje gotowe offsety w arenach i nie alokuje nic w pętli.
- Na CPU ARM główną ścieżką LLM jest delegat XNNPACK z aktywacjami kwantyzowanymi dynamicznie do int8 ([T2. XNNPACK: linear z dynamiczną kwantyzacją aktywacji do int8](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8)) i kernelami KleidiAI ([T3. KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2)). Wokół niego jest własny flash attention na CPU ([T5. Flash attention na CPU w custom op custom_sdpa](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa)) i KV cache aktualizowany w miejscu ([T6. KV cache jako mutable buffer aktualizowany w miejscu](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)).
- Dla Qwen3.5 ExecuTorch ma kernel Gated DeltaNet na CPU: rekurencję z dwoma przejściami po stanie dla decode i formę chunked WY dla prefillu, ze strażnikiem NaN i ręcznym NEON na iOS ([T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill)). To najcenniejsza technika dla unpolar, bo w llama.cpp b12110 ten op na CPU liczy token po tokenie.
- Najtańsze duże zyski pochodzą z konfiguracji, nie z kerneli. Wątki tylko na rdzeniach wydajnościowych dały 2–4× na iPhone 15 Pro w modelach CV ([T10. Wątki tylko na rdzeniach wydajnościowych](#t10-wątki-tylko-na-rdzeniach-wydajnościowych)), a logits tylko dla ostatniego tokenu zmniejszyły aktywacje z 284 MB do 162 MB ([T8. Logits tylko dla ostatniego tokenu](#t8-logits-tylko-dla-ostatniego-tokenu)).
- Pamięć na iOS liczona jest w `phys_footprint`, więc projekt pilnuje, żeby wagi były czystymi stronami pliku: przez mmap z podpowiedziami dla jądra ([T13. Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise)) i przez przepakowane wagi XNNPACK zapisane w pliku `MAP_SHARED` ([T14. Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)). Delegat MLX pokazuje z kolei, jak zwalniać pośrednie tensory, żeby prefill nie kończył się zabiciem przez jetsam ([T42. Delegat MLX: ograniczanie szczytu phys_footprint](#t42-delegat-mlx-ograniczanie-szczytu-phys_footprint)).
- Od sierpnia 2026 powstaje ExecuTorch Native z silnikiem na vendorowanym ggml ([T36. ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)). Graf PyTorcha jest tam obniżany do tych samych wzorców, które fuzjuje llama.cpp, a wagi GGUF zostają spakowane w pliku `.ptn` ([T37. Pakiet .ptn: stałe mapowane w miejscu i bloki GGUF bez rozpakowania](#t37-pakiet-ptn-stałe-mapowane-w-miejscu-i-bloki-gguf-bez-rozpakowania)).

## Architektura w skrócie

Model PyTorcha przechodzi przez `torch.export`, a potem przez EXIR (`exir/`). Tam passy grafu usuwają pracę, partitioner oddaje fragmenty delegatom (`backends/`), memory planning przydziela offsety w arenach, a emitter zapisuje program `.pte` (FlatBuffer z wyrównanymi segmentami wag, opcjonalnie z wagami w osobnym pliku `.ptd`). Delegaty to biblioteki konkretnego sprzętu: XNNPACK i KleidiAI dla CPU, Core ML, Metal (AOTInductor) i MLX dla Apple, Vulkan i WebGPU dla GPU, QNN, MediaTek, Ethos-U, Samsung, NXP, OpenVINO i Cadence dla NPU i DSP, CUDA (AOTInductor, Triton) dla serwerów.

Runtime (`runtime/`, C++ bez wyjątków i bez alokacji w hot path) ładuje program przez `DataLoader` (plik, mmap), tworzy `Method` z planowanymi arenami i wykonuje listę instrukcji: `KernelCall` (operator z `kernels/portable`, `kernels/optimized` albo `kernels/quantized`), `DelegateCall`, `MoveCall`, `JumpFalseCall`, `FreeCall`. Wspólny threadpool (pthreadpool) obsługuje `parallel_for` w kernelach i w XNNPACK.

Ścieżka LLM to `extension/llm`. Runner liczy prefill całego promptu w jednym `forward` (w kawałkach, jeśli prompt jest dłuższy niż wymiar eksportu), potem decode token po tokenie i sampling. Custom ops (`custom_sdpa`, `update_cache`, `gated_delta_rule`) obsługują attention, KV cache i warstwy liniowej attention na CPU. Przepisy eksportu (`examples/models/llama`, `extension/llm/export`) wybierają kwantyzację (8da4w, 8da8w), partitionery i rozmiary kontekstu. Hot path na telefonie to więc: kernele XNNPACK dla mnożeń macierzy, custom ops dla attention i GDN, kernele portable/optimized dla reszty i narzut runtime między instrukcjami.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia) | częściowa | Llama.cpp ma już planowanie po czasach życia (ggml-alloc, bufor obliczeń 9,9 MB); sortowanie po rozmiarze odbierze najwyżej część tych 9,9 MB, a luki wobec optimum nikt nie zmierzył. |
| [T2. XNNPACK: linear z dynamiczną kwantyzacją aktywacji do int8](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8) | częściowa | To kierunek karty O07 (iloczyny int8 zamiast dekwantyzacji i SGEMM), ale XNNPACK nie ma wag int8 z blokami i pakuje wagi do pamięci anonimowej, więc przenosi się tylko idea, którą llama.cpp już ma. |
| [T3. KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2) | brak | Kernele KleidiAI wymagają wag spakowanych do pamięci anonimowej i skali int8 na wiersz zamiast na blok 32 jak Q8_0; repacking jest w unpolar wykluczony. |
| [T4. Przepis kwantyzacji LLM: 8da4w i 8da8w, HQQ, GPTQ i SpinQuant](#t4-przepis-kwantyzacji-llm-8da4w-i-8da8w-hqq-gptq-i-spinquant) | brak | Wagi 4-bit są zabronione, 8da8w ma skalę na wiersz zamiast na blok 32, a HQQ, GPTQ i SpinQuant wytwarzają nowe wagi, czego reguła tylko Q8_0 nie dopuszcza. |
| [T5. Flash attention na CPU w custom op custom_sdpa](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa) | częściowa | Llama.cpp b12110 liczy już 6 warstw attention qwen35 kafelkowym flash attention na CPU; do przeniesienia zostaje tylko liczenie GEMM-ów kafli przez BLAS platformy, a attention to mały udział prefillu. |
| [T6. KV cache jako mutable buffer aktualizowany w miejscu](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu) | brak | Llama.cpp trzyma KV w trwałym buforze i wpisuje nowe wiersze w miejscu przez ggml_set_rows, więc kopii całego cache, które ExecuTorch tu usuwa, w unpolar nie ma. |
| [T7. Prefill całego promptu w jednym forward i chunked prefill](#t7-prefill-całego-promptu-w-jednym-forward-i-chunked-prefill) | częściowa | To samo robią n_batch i n_ubatch (unpolar ma 64 albo 128); zostaje lekcja, by logować rozmiary ubatchy, bo końcówki poniżej 32 tokenów omijają BLAS (karta O10). |
| [T8. Logits tylko dla ostatniego tokenu](#t8-logits-tylko-dla-ostatniego-tokenu) | wysoka | Llama.cpp liczy LM head tylko dla wierszy wyjściowych, ale domyślne n_outputs_max = 0 rezerwuje logity na cały ubatch (10,24 MB przy 64); n_outputs_max = 1 to zmiana bez patcha (karta O10). |
| [T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill) | wysoka | Kernel chunked dla prefillu GDN na CPU (kawałki po 32 tokeny, równolegle po głowach) to brakująca ścieżka karty O08: w b12110 op GDN na CPU jest szeregowy po tokenach. |
| [T10. Wątki tylko na rdzeniach wydajnościowych](#t10-wątki-tylko-na-rdzeniach-wydajnościowych) | wysoka | Unpolar ma na sztywno 4 wątki, a ExecuTorch mierzy 2–4× zysku z wątków tylko na rdzeniach wydajnościowych na iPhone 15 Pro; zmiana konfiguracji karty O05. |
| [T11. Wspólny threadpool i parallel_for w kernelach CPU](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu) | częściowa | Ggml ma już własną pulę wątków dla operacji grafu; przenosi się zasada jednej puli dla całej pracy CPU, a dekwantyzacja w backendzie BLAS tworzy na iOS 3 wątki std::async przy każdym mnożeniu. |
| [T12. Wagi w osobnych segmentach i zwalnianie surowych wag po packingu](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu) | brak | Unpolar mapuje GGUF (1,0 MB mapped weights w ledgerze) i nie pakuje wag, więc nie ma drugiej kopii wag do zwolnienia. |
| [T13. Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise) | częściowa | Unpolar już mapuje wagi bez mlock, a b12110 robi madvise WILLNEED; do zmierzenia zostaje F_RDADVISE dla pierwszego elementu (karta O13). |
| [T14. Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint) | częściowa | Przepakowane wagi w pliku MAP_SHARED po MS_SYNC znikają z phys_footprint na iOS: argument za zmianą reguły bez repackingu, dziś wykluczone. |
| [T15. Wspólny workspace XNNPACK dla wszystkich delegatów](#t15-wspólny-workspace-xnnpack-dla-wszystkich-delegatów) | brak | Problem wielu aren istnieje tylko przy wielu delegatach XNNPACK; llama.cpp planuje cały graf qwen35 w jednym buforze compute (9,9 MB w ledgerze iOS). |
| [T16. Wspólny stan i areny pamięci między metodami prefill i decode](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode) | brak | Llama.cpp ma jeden kontekst z jedną pamięcią stanu i buforem obliczeń zarezerwowanym na maksimum grafów prefill i decode; unpolar nie dzieli modelu na metody. |
| [T17. Operacje in-place i widoki bez kopii w planie pamięci](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci) | częściowa | B12110 pisze już KV w miejscu, a widoki nic nie kopiują; zostają kopie stanu GDN co ubatch, ale usunięcie jednej z nich w llama.cpp nie zmieniło prefillu (pp512 x1,001). |
| [T18. Planowanie kształtów dynamicznych po górnym ograniczeniu](#t18-planowanie-kształtów-dynamicznych-po-górnym-ograniczeniu) | brak | Llama.cpp nie ma kształtów symbolicznych; najgorszy przypadek wyznaczają n_ubatch i n_ctx, które unpolar już ustawia i mierzy (karta O10). |
| [T19. Partycjonowanie grafu do XNNPACK](#t19-partycjonowanie-grafu-do-xnnpack) | brak | Llama.cpp liczy graf w jednym backendzie CPU, a jedyny podział grafu (MUL_MAT dla BLAS) usuwa karta O07; partitioner nie ma tu czego zastąpić. |
| [T20. Przepisywanie grafu przed XNNPACK: układ NHWC, usuwanie kopii i fuzje](#t20-przepisywanie-grafu-przed-xnnpack-układ-nhwc-usuwanie-kopii-i-fuzje) | brak | Passy zyskują głównie na konwolucjach i układzie NHWC; graf qwen35 w ggml nie ma konwolucji 2D ani problemu NCHW/NHWC. |
| [T21. Usuwanie pracy z grafu: constant propagation, CSE i składanie stałych](#t21-usuwanie-pracy-z-grafu-constant-propagation-cse-i-składanie-stałych) | brak | Konwerter b12110 zapisuje już w GGUF -exp(A_log) i 1 + w norm Qwen3.5, a graf qwen35 buduje maskę i pozycje raz przed pętlą warstw. |
| [T22. Pomijanie zamaskowanych kluczy w SDPA na CPU](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu) | brak | Kafelkowy flash attention na CPU w b12110 już pomija w pełni zamaskowane kafle, a one_chunk pomija klucze z maską -INF, więc zostają tylko kafle przekątnej w 6 warstwach. |
| [T23. KV cache int8 i quantized SDPA na CPU](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu) | częściowa | KV to tylko 12,6 MB w F16 (6 warstw attention), Q8_0 zdjęłoby ok. 5,9 MB; ExecuTorch pokazuje, jak zachować szybki prefill (dekwantyzacja kafla i GEMM), ale dryf musi zostać w 0,01 (karta O11). |
| [T24. Wagi i aktywacje fp16 i bf16 na CPU: XNNPACK, BFDOT i KleidiAI](#t24-wagi-i-aktywacje-fp16-i-bf16-na-cpu-xnnpack-bfdot-i-kleidiai) | brak | Wagi muszą zostać Q8_0, a fp16 i bf16 mają 2 bajty na wagę; na rdzeniach Apple XNNPACK liczy BF16 przez FP32, a aktywacje bf16 zmieniają wynik (+0,82% perplexity). |
| [T25. op_linear przez CPUBlas: Eigen, Accelerate i MKL](#t25-op_linear-przez-cpublas-eigen-accelerate-i-mkl) | brak | Unpolar już liczy wagi zdekwantyzowane do F32 przez cblas_sgemm z Accelerate; op_linear nie przyjmuje Q8_0, a w buildach CMake używa jednowątkowego Eigen BLAS. |
| [T26. Wektoryzacja i szybkie ścieżki indeksowania w kernelach portable](#t26-wektoryzacja-i-szybkie-ścieżki-indeksowania-w-kernelach-portable) | częściowa | Ggml ma już ręczny NEON dla operacji elementwise; przenosi się kontrola, czy build iOS naprawdę wektoryzuje pętle poza GEMM, bo w ExecuTorch dwa razy się to nie działo. |
| [T27. Kwantyzacja poza GEMM: embedding 8, 4 i 2-bit, NEON quantize i choose_qparams](#t27-kwantyzacja-poza-gemm-embedding-8-4-i-2-bit-neon-quantize-i-choose_qparams) | brak | Llama.cpp robi to samo dla Q8_0: get_rows dekwantyzuje tylko wybrane wiersze, a quantize_row_q8_0 ma NEON i dzieli wiersze między wątki; tabele 4- i 2-bit łamią regułę Q8_0. |
| [T28. Kernele niskobitowe torchao: linear 1–8 bit i MoE FFN](#t28-kernele-niskobitowe-torchao-linear-18-bit-i-moe-ffn) | częściowa | Wariant 8-bit to iloczyny int8 na wagach spakowanych przy eksporcie, bez repacku w pamięci (karta O07); w llama.cpp wymagałby nowego układu Q8_0 w GGUF, a 1-7 bit i MoE odpadają. |
| [T29. Pamięć tymczasowa kerneli: temp allocator, cache alokacji i scratch planowany AOT](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot) | częściowa | Bufor BLAS 26,9 MB to pula poza planem, niewidoczna w logu; mechanizm ExecuTorcha go nie zmniejsza, robi to dopiero dekwantyzacja w plastrach (karta O12). |
| [T30. Wagi poza programem i deduplikacja: pliki .ptd, NamedDataMap i dedup stałych](#t30-wagi-poza-programem-i-deduplikacja-pliki-ptd-nameddatamap-i-dedup-stałych) | brak | Unpolar ma jeden plik GGUF, jeden kontekst i jeden graf, bez adapterów LoRA i wielu programów, więc nie ma czego deduplikować. |
| [T31. Pierwsze uruchomienie: jawne load_method, warmup i cache skompilowanych artefaktów](#t31-pierwsze-uruchomienie-jawne-load_method-warmup-i-cache-skompilowanych-artefaktów) | częściowa | Świeży proces jest o ok. 14% wolniejszy od rozgrzanego, ale warmup prawdziwym prefillem tylko przesuwa koszt i pomoże pierwszemu elementowi, gdy zdąży przed żądaniem. |
| [T32. KV cache o ograniczonej pamięci: ring buffer, sliding window, attention sink i YOCO](#t32-kv-cache-o-ograniczonej-pamięci-ring-buffer-sliding-window-attention-sink-i-yoco) | brak | Warstwy attention qwen35 mają pełny kontekst bez okna przesuwnego, a YOCO wymaga modelu trenowanego z dzieleniem KV; cache ogranicza już n_ctx 1024. |
| [T33. KV cache poza grafem, rosnący na żądanie](#t33-kv-cache-poza-grafem-rosnący-na-żądanie) | brak | Llama.cpp trzyma KV poza grafem, a wzrost na żądanie nie obniża szczytu, bo najdłuższy prompt (957 tokenów) wypełnia prawie cały n_ctx 1024; podwajanie chwilowo trzymałoby dwie kopie. |
| [T34. Static attention o stałych kształtach dla NPU i ANE](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane) | brak | Stałe kształty i K/V jako wejścia i wyjścia grafu służą NPU i ANE, a unpolar liczy na CPU w llama.cpp, który zapisuje K/V w miejscu w komórkach cache. |
| [T35. Fuzje wzorców LLM: SwiGLU, RMSNorm, RoPE i update_cache z SDPA](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa) | brak | Graf qwen35 w llama.cpp b12110 ma już SwiGLU i M-RoPE jako pojedyncze węzły ggml, a CPU fuzuje RMS_NORM z MUL; dalsze fuzje ExecuTorch działają tylko w ggml-cuda i w shaderach Vulkan. |
| [T36. ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory) | brak | Libllama b12110 ma już ponowne użycie grafu, jeden scheduler z rezerwą i jedną kopię stanu, a silnik ExecuTorch na CPU kopiuje wagi do anonimowego bufora (575 MB wobec limitu 130 MB). |
| [T37. Pakiet .ptn: stałe mapowane w miejscu i bloki GGUF bez rozpakowania](#t37-pakiet-ptn-stałe-mapowane-w-miejscu-i-bloki-gguf-bez-rozpakowania) | brak | Llama.cpp mapuje GGUF i wskazuje tensory w głąb mapowania (1,0 MB w ledgerze), a bloki Q8_0 to jego format; silnik ggml ExecuTorch w HEAD wciąż kopiuje stałe z mapowania. |
| [T38. Widoki strided zamiast kopii w loweringu do ggml](#t38-widoki-strided-zamiast-kopii-w-loweringu-do-ggml) | brak | Llama.cpp buduje graf qwen35 ręcznie na widokach ggml z jednym ggml_rope_multi, więc kopie z eksportu PyTorch, które ten mechanizm usuwa, w nim nie powstają. |
| [T39. Pozycje liczone na hoście: attention tylko po otwartym zakresie kluczy](#t39-pozycje-liczone-na-hoście-attention-tylko-po-otwartym-zakresie-kluczy) | brak | Llama.cpp b12110 robi to natywnie: attention czyta zajęte komórki KV dopełnione do 256, a stan rekurencyjny zeruje tylko komórka nowej sekwencji (rs_z). |
| [T40. Delegat Core ML dla ANE: cały graf, stan KV, kompresja wag i cache modeli](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli) | brak | Unpolar wyklucza Core ML i Neural Engine (brak eksportu Gated DeltaNet), a w pomiarze M24 Core ML na GPU zajmował 124–187 MB i był wolniejszy niż CPU. |
| [T41. Backend Metal (AOTInductor): commitAndContinue, pula buforów i kernele z MLX](#t41-backend-metal-aotinductor-commitandcontinue-pula-buforów-i-kernele-z-mlx) | częściowa | Tylko build macOS: ggml-metal już planuje bufory raz i wysyła graf przed końcem kodowania, a do zmierzenia zostaje gęstsze wysyłanie command bufferów. |
| [T42. Delegat MLX: ograniczanie szczytu phys_footprint](#t42-delegat-mlx-ograniczanie-szczytu-phys_footprint) | brak | Unpolar nie używa MLX, a llama.cpp nie ma leniwego grafu: wyniki pośrednie dzielą jeden bufor obliczeń planowany według ostatniego użycia. |
| [T43. Kwantyzowane kernele na GPU Apple: GGUF K-quants i W4A8](#t43-kwantyzowane-kernele-na-gpu-apple-gguf-k-quants-i-w4a8) | brak | Kernele 4–6-bit dla GPU Apple w delegacie MLX, a unpolar dopuszcza tylko Q8_0 i nie używa MLX. |
| [T44. Vulkan: kafelkowany GEMM oraz linear 4-bit i int8](#t44-vulkan-kafelkowany-gemm-oraz-linear-4-bit-i-int8) | brak | Kernele GLSL dla Vulkana strojone pod Adreno i Mali, z wagami 4-bit; unpolar liczy prefill Q8_0 na CPU (iOS) albo Metalem (Mac), a Vulkan działa na Apple tylko przez MoltenVK. |
| [T45. Vulkan: SDPA dla decode i prefill](#t45-vulkan-sdpa-dla-decode-i-prefill) | brak | Shadery Vulkana, większość zmian dla decode; unpolar nic nie generuje, a attention 6 z 24 warstw liczy na CPU (iOS) albo Metalem (Mac). |
| [T46. Vulkan: cooperative matrix, strojenie shaderów pod GPU i fp16](#t46-vulkan-cooperative-matrix-strojenie-shaderów-pod-gpu-i-fp16) | brak | Strojenie shaderów Vulkana pod Adreno, Mali, Intel i NVIDIA; cooperative matrix nie działa przez MoltenVK, a unpolar liczy na CPU (iOS) i Metalem (Mac). |
| [T47. Vulkan: narzut hosta, pamięć przy ładowaniu i pipeline cache](#t47-vulkan-narzut-hosta-pamięć-przy-ładowaniu-i-pipeline-cache) | brak | Usuwa koszty delegata GPU (staging, kopia na GPU, nagrywanie poleceń); unpolar na iOS czyta zmapowane wagi na CPU bez kopii, a Metal w b12110 mapuje je bez kopiowania. |
| [T48. WebGPU i Wasm: kernele WGSL i limity pamięci przeglądarki](#t48-webgpu-i-wasm-kernele-wgsl-i-limity-pamięci-przeglądarki) | brak | Inferencja WebGPU/Wasm w rozszerzeniu jest odrzucona dla R1, kernele są 4-bit, a o iOS ExecuTorch podaje tylko, że Safari zamyka kartę z braku pamięci. |
| [T49. Delegaty NPU i DSP: QNN, MediaTek, Ethos-U, Samsung, NXP, OpenVINO i Cadence](#t49-delegaty-npu-i-dsp-qnn-mediatek-ethos-u-samsung-nxp-openvino-i-cadence) | brak | Delegaty działają na NPU i DSP Qualcomma, MediaTeka, Arm, Samsunga, NXP, Intela i Cadence; żaden nie celuje w sprzęt Apple, a kernele Cadence liczą wagi 4- i 6-bit zamiast Q8_0. |
| [T50. LLM na NPU: osobne grafy prefill i decode, KV cache i podział kontekstu QNN](#t50-llm-na-npu-osobne-grafy-prefill-i-decode-kv-cache-i-podział-kontekstu-qnn) | brak | Grafy o stałych kształtach dla NPU; prefill blokami i zapis nowego KV w miejscu llama.cpp już ma (n_ubatch), a rozwinięcie Gated DeltaNet dla Ethos-U liczy token po tokenie. |
| [T51. Kwantyzacja statyczna dla NPU: Q/DQ, granice int8, LUT aktywacji i PTQ z danymi](#t51-kwantyzacja-statyczna-dla-npu-qdq-granice-int8-lut-aktywacji-i-ptq-z-danymi) | brak | Statyczne skale aktywacji, LUT int8 i wagi 2–4 bit dla NPU; unpolar ma wagi Q8_0 i aktywacje float bez kalibracji, więc nie ma par Q/DQ do składania, a niższe bity są zakazane. |
| [T52. Pamięć delegatów NPU: scratch planowany AOT i zero-copy na granicach](#t52-pamięć-delegatów-npu-scratch-planowany-aot-i-zero-copy-na-granicach) | brak | Scratch i zero-copy delegatów Ethos-U, QNN i VGF; llama.cpp już planuje bufor obliczeń, a osobny bufor BLAS (26,9 MB) usuwa karta O07, nie wspólny plan. |
| [T53. Delegat CUDA (AOTInductor): wagi w .ptd, mały narzut hosta i CUDA graphs](#t53-delegat-cuda-aotinductor-wagi-w-ptd-mały-narzut-hosta-i-cuda-graphs) | brak | Delegat AOTInductor dla GPU NVIDIA; CUDA graphs ukrywają narzut uruchamiania kerneli w decode, którego unpolar nie wykonuje, a llama.cpp już ma jedną kopię wag i bufor alokowany raz. |
| [T54. Triton SDPA: pomijanie bloków w prefillu i split-K w decode](#t54-triton-sdpa-pomijanie-bloków-w-prefillu-i-split-k-w-decode) | brak | Kernele Triton dla GPU NVIDIA; unpolar liczy attention 6 warstw na CPU albo w Metalu, a split-K przyspiesza decode, którego unpolar nie wykonuje. |
| [T55. KV cache 4-bit na CUDA: TurboQuant i q4_gs32](#t55-kv-cache-4-bit-na-cuda-turboquant-i-q4_gs32) | brak | KV 4-bit w kernelach Triton dla kontekstów do 200K; w unpolar KV ma 6 warstw i 12,6 MB przy n_ctx 1 024, a jego precyzję sprawdza karta O11 w llama.cpp. |
| [T56. Kwantyzowane GEMM na CUDA: W4A8 z dp4a i kafle weight-only](#t56-kwantyzowane-gemm-na-cuda-w4a8-z-dp4a-i-kafle-weight-only) | brak | Kernele dp4a i rdzeni INT8 dla wag 4–6 bit na GPU NVIDIA; unpolar ma Q8_0 na CPU, a iloczyny int8 zamiast dekwantyzacji przed SGEMM daje mu karta O07 w llama.cpp. |
| [T57. Autotuning w czasie eksportu i kernele Helion](#t57-autotuning-w-czasie-eksportu-i-kernele-helion) | brak | Strojenie przy eksporcie kerneli Triton na GPU NVIDIA i kerneli Metal dla MLX; unpolar na iOS liczy tylko na CPU, a MLX jest wykluczony. |
| [T58. Continuous batching, executor i serving](#t58-continuous-batching-executor-i-serving) | brak | Unpolar liczy jeden element naraz z jedną sekwencją na llama_decode, a zapisany stan sekwencji na iOS jest wykluczony; prefiks elementu współdzieli już seq_cp. |
| [T59. Speculative decoding: lookahead i DFlash](#t59-speculative-decoding-lookahead-i-dflash) | brak | Unpolar niczego nie generuje: po prefillu czyta logity kodów opcji na ostatniej pozycji, więc nie ma tokenów do zgadywania ani weryfikacji. |
| [T60. Sampling: tańszy sampler na CPU i sampling w grafie](#t60-sampling-tańszy-sampler-na-cpu-i-sampling-w-grafie) | brak | Unpolar nie próbkuje: czyta kilka logitów kodów opcji na ostatniej pozycji i sam liczy po nich softmax float32. |
| [T61. Rozmiar binarki i stały narzut runtime](#t61-rozmiar-binarki-i-stały-narzut-runtime) | częściowa | Rozmiar kodu nie skraca elementu ani nie obniża piku, ale zwarta mapa tokenizera (16 MB do 2,6 MB) celuje w ten sam rodzaj pamięci co pozycja vocabulary 14,7 MB z ledgera iOS. |

## Oś czasu optymalizacji

| Okres | Główny kierunek | Kluczowe commity |
| --- | --- | --- |
| 2023 Q3–Q4 | Fundament runtime: delegat XNNPACK, memory planning greedy jako domyślny, wagi w osobnym segmencie, pierwsze delegaty NPU (Qualcomm, Ethos-U), Core ML i MPS | [`e3da931d3670`](https://github.com/pytorch/executorch/commit/e3da931d3670f1ef8f0f8c5475509b5c914e5ffa) XNNPACK, [`14715f67ae8a`](https://github.com/pytorch/executorch/commit/14715f67ae8aded18c18757d433246eab1696157) greedy, [`d707966baa8f`](https://github.com/pytorch/executorch/commit/d707966baa8fd15bf5a85b8c602d39ede96bdda1) segment stałych, [`ef97148455ab`](https://github.com/pytorch/executorch/commit/ef97148455abcd384fd7989c2828b7a05e1e7ff4) QNN ([T1. Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia), [T12. Wagi w osobnych segmentach i zwalnianie surowych wag po packingu](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu)) |
| 2024 Q1 | Pierwsze LLM na telefonie: KV cache, 8da4w, `sdpa_with_kv_cache` z flash attention na CPU, KV cache jako mutable buffer, `parallel_for` i wątki na rdzeniach wydajnościowych | [`a9439586f09f`](https://github.com/pytorch/executorch/commit/a9439586f09ff30f6605edf418973ea60cd21e87) 8da4w, [`ce99c2168d09`](https://github.com/pytorch/executorch/commit/ce99c2168d092f131eabd090e50e3660d25b34c1) fused SDPA, [`1d934f029b60`](https://github.com/pytorch/executorch/commit/1d934f029b607a4f918e909398d5e85be857929c) mutable buffer, [`391c498e9c15`](https://github.com/pytorch/executorch/commit/391c498e9c15ef7a3c15657fc6da87eb75c3a96a) wątki ([T4. Przepis kwantyzacji LLM: 8da4w i 8da8w, HQQ, GPTQ i SpinQuant](#t4-przepis-kwantyzacji-llm-8da4w-i-8da8w-hqq-gptq-i-spinquant), [T5. Flash attention na CPU w custom op custom_sdpa](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa), [T6. KV cache jako mutable buffer aktualizowany w miejscu](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu), [T10. Wątki tylko na rdzeniach wydajnościowych](#t10-wątki-tylko-na-rdzeniach-wydajnościowych)) |
| 2024 Q2–Q3 | Prefill i pamięć LLM: prefill w jednym forward, logits tylko dla ostatniego tokenu, wspólny workspace XNNPACK, BF16 na ARM, KleidiAI (domyślnie wyłączone), SpinQuant, stan KV w Core ML | [`59e706a3c0df`](https://github.com/pytorch/executorch/commit/59e706a3c0df0d155929d58fa29535b3171037c4) prefill, [`11e8ed33bed0`](https://github.com/pytorch/executorch/commit/11e8ed33bed08b4cb893ab8dda201f683017dee7) logits, [`8079eb700336`](https://github.com/pytorch/executorch/commit/8079eb70033624b52c3a5330808ab2f0a399f029) KleidiAI ([T7. Prefill całego promptu w jednym forward i chunked prefill](#t7-prefill-całego-promptu-w-jednym-forward-i-chunked-prefill), [T8. Logits tylko dla ostatniego tokenu](#t8-logits-tylko-dla-ostatniego-tokenu), [T15. Wspólny workspace XNNPACK dla wszystkich delegatów](#t15-wspólny-workspace-xnnpack-dla-wszystkich-delegatów), [T40. Delegat Core ML dla ANE: cały graf, stan KV, kompresja wag i cache modeli](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli)) |
| 2024 Q4 – 2025 Q2 | Kwantyzowany KV cache i SDPA, kernele torchao, wagi w `.ptd`, cache wag XNNPACK, nowy planner greedy, chunked prefill, wektoryzacja kerneli portable, int4 na Vulkanie | [`055bed53ae12`](https://github.com/pytorch/executorch/commit/055bed53ae12295d8446edae8fa01de230d44b88) KV int8, [`32d842bed63c`](https://github.com/pytorch/executorch/commit/32d842bed63c53201194fcdb95fc56c574f66e2c) `.ptd`, [`23fe285c1b83`](https://github.com/pytorch/executorch/commit/23fe285c1b830e582e44ea85abdb96270883788a) cache wag, [`bdd3d9c8f1aa`](https://github.com/pytorch/executorch/commit/bdd3d9c8f1aaf31a4a0c308775db6cc531b2a5c4) planner, [`d023a77e0ed7`](https://github.com/pytorch/executorch/commit/d023a77e0ed7625e1d3974b3b74270ea77180a20) chunked prefill ([T23. KV cache int8 i quantized SDPA na CPU](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu), [T30. Wagi poza programem i deduplikacja: pliki .ptd, NamedDataMap i dedup stałych](#t30-wagi-poza-programem-i-deduplikacja-pliki-ptd-nameddatamap-i-dedup-stałych), [T26. Wektoryzacja i szybkie ścieżki indeksowania w kernelach portable](#t26-wektoryzacja-i-szybkie-ścieżki-indeksowania-w-kernelach-portable), [T44. Vulkan: kafelkowany GEMM oraz linear 4-bit i int8](#t44-vulkan-kafelkowany-gemm-oraz-linear-4-bit-i-int8)) |
| 2025 Q3–Q4 | Domyślne KleidiAI i SME2, domyślna pula na rdzeniach wydajnościowych, wspólny stan między metodami, delegaty CUDA i Metal przez AOTInductor | [`54813d9898ac`](https://github.com/pytorch/executorch/commit/54813d9898ac25f02bb632633cde2270bed413c2) KleidiAI ON, [`a26412e7f0af`](https://github.com/pytorch/executorch/commit/a26412e7f0af3b11e93baa69d466a227519567b4) pula, [`d43cde5a49d4`](https://github.com/pytorch/executorch/commit/d43cde5a49d4fe0e06f09d702f42e2945f507468) wspólny stan, [`697078b7bb70`](https://github.com/pytorch/executorch/commit/697078b7bb70306f828e278ba5a78ec93e949f33) CUDA, [`06ea3d691dd8`](https://github.com/pytorch/executorch/commit/06ea3d691dd883d2ff8e089687e59f89e27593d0) Metal ([T3. KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2), [T16. Wspólny stan i areny pamięci między metodami prefill i decode](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode), [T53. Delegat CUDA (AOTInductor): wagi w .ptd, mały narzut hosta i CUDA graphs](#t53-delegat-cuda-aotinductor-wagi-w-ptd-mały-narzut-hosta-i-cuda-graphs), [T41. Backend Metal (AOTInductor): commitAndContinue, pula buforów i kernele z MLX](#t41-backend-metal-aotinductor-commitandcontinue-pula-buforów-i-kernele-z-mlx)) |
| 2026 Q1–Q2 | Qwen3.5 i duże modele na Apple: delegat MLX, Metal z `commitAndContinue`, mmap z `madvise` i `F_RDADVISE`, spakowane wagi XNNPACK w pliku, element-wise in-place w planie pamięci, CUDA graphs, TurboQuant | [`9d413ac8b270`](https://github.com/pytorch/executorch/commit/9d413ac8b270ecb925d92ffa77cee411d4e90ad8) Qwen3.5, [`38c5ca30c3cb`](https://github.com/pytorch/executorch/commit/38c5ca30c3cb8b6e520a4075c1fa6bb499a6c04b) MLX, [`87b667b47bca`](https://github.com/pytorch/executorch/commit/87b667b47bca92544f957731878c72ee2cbecade) madvise, [`1b7008bdfa1c`](https://github.com/pytorch/executorch/commit/1b7008bdfa1c6cebd2ab574b9588c2277504e61d) cache w pliku, [`79cbc45f252a`](https://github.com/pytorch/executorch/commit/79cbc45f252aaa9f53412d42caafe13f7d3c927b) in-place ([T42. Delegat MLX: ograniczanie szczytu phys_footprint](#t42-delegat-mlx-ograniczanie-szczytu-phys_footprint), [T13. Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise), [T14. Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint), [T17. Operacje in-place i widoki bez kopii w planie pamięci](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci)) |
| 2026 Q3 | Kernel Gated DeltaNet na CPU, KV cache poza grafem, pomijanie zamaskowanych kluczy w SDPA, BF16 SDPA przez KleidiAI, batching i serving, start ExecuTorch Native | [`8134bb23df6e`](https://github.com/pytorch/executorch/commit/8134bb23df6effa1a4976760a9a62121bb77a1c8) chunked GDN, [`3389d5191877`](https://github.com/pytorch/executorch/commit/3389d51918773afb9fabb848c9b52b4bff042dd6) off-graph KV, [`3470baafb9ad`](https://github.com/pytorch/executorch/commit/3470baafb9ad743b95f2d7be628669c272c9838b) pomijanie kluczy, [`2aac1f5a5350`](https://github.com/pytorch/executorch/commit/2aac1f5a5350fdabb9925ab87c1c38c8413a34b9) Native ([T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill), [T33. KV cache poza grafem, rosnący na żądanie](#t33-kv-cache-poza-grafem-rosnący-na-żądanie), [T22. Pomijanie zamaskowanych kluczy w SDPA na CPU](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu), [T58. Continuous batching, executor i serving](#t58-continuous-batching-executor-i-serving)) |
| 2026 Q4 | Silnik ggml w ExecuTorch Native (replay grafów, wspólne stałe i stan, bloki GGUF), CPU backend z providerem XNNPACK, W4A8 na CUDA i MLX, cooperative matrix na Vulkanie, WebGPU w Wasm | [`bfb3a995ee52`](https://github.com/pytorch/executorch/commit/bfb3a995ee52f84c9861a0fa8ac5f87e72446a2a) silnik ggml, [`118f5ee3bee0`](https://github.com/pytorch/executorch/commit/118f5ee3bee0dfe18a430ec8c178f1ceb0e490b7) CPU backend, [`0770af776e25`](https://github.com/pytorch/executorch/commit/0770af776e256439222215e7f3cb2869a9ebc3f2) W4A8 CUDA ([T36. ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory), [T37. Pakiet .ptn: stałe mapowane w miejscu i bloki GGUF bez rozpakowania](#t37-pakiet-ptn-stałe-mapowane-w-miejscu-i-bloki-gguf-bez-rozpakowania), [T56. Kwantyzowane GEMM na CUDA: W4A8 z dp4a i kafle weight-only](#t56-kwantyzowane-gemm-na-cuda-w4a8-z-dp4a-i-kafle-weight-only), [T46. Vulkan: cooperative matrix, strojenie shaderów pod GPU i fp16](#t46-vulkan-cooperative-matrix-strojenie-shaderów-pod-gpu-i-fp16), [T48. WebGPU i Wasm: kernele WGSL i limity pamięci przeglądarki](#t48-webgpu-i-wasm-kernele-wgsl-i-limity-pamięci-przeglądarki)) |

Liczba kandydatów rosła z ok. 25–45 na kwartał w 2023 r. do 587 w 2026 Q4. Ostatni kwartał to głównie ExecuTorch Native (97 kandydatów w grupie Apple i Native), CUDA (117) i NPU (105).

## Techniki

### T1. Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia

![T1: Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia](pytorch--executorch/t1.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`14715f67ae8a`](https://github.com/pytorch/executorch/commit/14715f67ae8aded18c18757d433246eab1696157) greedy jako domyślny algorytm, [`bdd3d9c8f1aa`](https://github.com/pytorch/executorch/commit/bdd3d9c8f1aaf31a4a0c308775db6cc531b2a5c4) greedy sortowany po rozmiarze, z przesunięciami wewnątrz obiektu, [`d3863a8d8037`](https://github.com/pytorch/executorch/commit/d3863a8d803703aec9c303cd51a0987e0a162d0a) `MemoryPlanningAlgorithmSuite` wybiera najmniejszy plan, [`cb3b99a8d693`](https://github.com/pytorch/executorch/commit/cb3b99a8d693909da1546bef0103eab424cbe065) podgrafy control flow: maksimum zamiast sumy, [`b584d82b4b87`](https://github.com/pytorch/executorch/commit/b584d82b4b87006c1392feceffc3dcf3e18791a6) `banked_greedy` z pojemnością banków, [`51fa9416ce0b`](https://github.com/pytorch/executorch/commit/51fa9416ce0b0eb810fe211c1e182aa8479aaafe) `storage_base`: tensor w cudzej alokacji pod przesunięciem |
| PR | [#830](https://github.com/pytorch/executorch/pull/830), [#7995](https://github.com/pytorch/executorch/pull/7995), [#8440](https://github.com/pytorch/executorch/pull/8440), [#11860](https://github.com/pytorch/executorch/pull/11860), [#21821](https://github.com/pytorch/executorch/pull/21821), [#21840](https://github.com/pytorch/executorch/pull/21840) |
| unpolar | **częściowa**: llama.cpp ma już ten typ planowania (ggml-alloc, bufor obliczeń 9,9 MB w ledgerze iOS); sortowanie po rozmiarze może odebrać najwyżej część tych 9,9 MB, a luki wobec optimum nikt nie zmierzył |

**Problem.** Program ExecuTorch nie przydziela pamięci w czasie działania. Każdy pośredni tensor dostaje przy eksporcie (AOT, ahead of time) stały `mem_id` i offset w arenie, a runtime dostaje tylko rozmiary aren. Pik pamięci aktywacji to więc dokładnie wynik planera: zły plan oznacza większą arenę na każdym urządzeniu.

**Mechanizm.** W HEAD `exir/memory_planning.py`:

1. `update_all_tensors_lifetime` nadaje każdemu `TensorSpec` czas życia `[first, last]` w indeksach węzłów grafu.
2. `greedy()` sortuje specyfikacje malejąco po `allocated_memory` (`bisect.insort`, potem `reverse`). Dla każdej `pick_shared_obj` (a) bierze pierwszy `SharedObject`, w którym żadna alokacja nie nakłada się czasem życia, pod offsetem 0; obiekty nigdy nie rosną, a sortowanie gwarantuje, że tensor się mieści; (b) jeśli `allow_overlapping_allocations` (domyślnie tak, Vulkan podaje `False`), kładzie tensor nad najwyżej sięgającą z nakładających się alokacji, o ile zmieści się w obiekcie; (c) w przeciwnym razie tworzy nowy obiekt.
3. `_compute_total_sizes` układa obiekty jeden za drugim w każdym `mem_id` (1 to domyślnie aktywacje). Tensory z `storage_base` (in-place, widoki) są rozwiązywane na swoją bazę na końcu.
4. `MemoryPlanningAlgorithmSuite` uruchamia listę algorytmów (domyślnie `[greedy]`, dostępny też `naive`) i zostawia plan o najmniejszej sumie `bufsizes`. `Verifier` sprawdza, że żadne dwa tensory nie dzielą bajtów i czasu.

[#7995](https://github.com/pytorch/executorch/pull/7995) zastąpił wcześniejszy greedy, który przechodził tensory chronologicznie. [#11860](https://github.com/pytorch/executorch/pull/11860) planuje podgrafy `cond`/`while` od dołu, więc rodzic rezerwuje maksimum gałęzi, a nie sumę. [#21821](https://github.com/pytorch/executorch/pull/21821) dodał `banked_greedy` dla mikrokontrolerów: banki o znanej pojemności, przelanie do następnego banku i błąd przy eksporcie zamiast na urządzeniu.

**Efekt.**

- PR #7995 (bez sprzętu, rozmiar planowanej areny): „Older algorithm resulted in 35% worse compared to theoretical optimum”; „the theorical optimial for llama3_2 8B, 4-bit quantized modelw ith context length of 2k needs about 1G of memory ... Current agorithm resulted in about 1.6GB of planned memory. New algorithm reduce that to about 1.1G.”
- PR #11860: układ podgrafów zmienia się z „`A + B + C + D`” na „`max(C + B, D) + A`” (bez bajtów).

**Koszty i ograniczenia.** Plan jest statyczny: kształty dynamiczne planuje się na górne ograniczenie ([T18](#t18-planowanie-kształtów-dynamicznych-po-górnym-ograniczeniu)). Arena jest osobna dla każdej metody; współdzielenie między metodami to [T16](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode). Greedy nie jest optymalny: dopasowuje tylko po rozmiarze i nie przesuwa raz położonych tensorów. Wnętrza delegatów (XNNPACK, Core ML) są dla planera nieprzezroczyste, chyba że delegat zadeklaruje scratch ([T29](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot)); XNNPACK planuje swoje pośrednie tensory we własnym workspace ([T15](#t15-wspólny-workspace-xnnpack-dla-wszystkich-delegatów)).

**Jak przenieść do innych silników.** Silnik, który zna graf przed wykonaniem, może planować jak tu: posortować tensory malejąco po rozmiarze, wkładać tensor do obiektu, w którym nic nie żyje w tym samym czasie, a w razie kolizji kłaść go nad nakładającymi się alokacjami. Warto policzyć kilka algorytmów, zostawić najmniejszy plan i na końcu zweryfikować brak nakładania się.

**Przydatność dla unpolar.** Częściowa. llama.cpp planuje bufor obliczeń tą samą metodą, czyli przez czasy życia tensorów w grafie zarezerwowanym na najgorszy przypadek ([raport llama.cpp, T6](ggml-org--llama.cpp.md#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)). Różnica jest jedna: ggml-alloc przydziela w kolejności węzłów z listy wolnych bloków, a ExecuTorch najpierw sortuje po rozmiarze. Liczba 35% z PR #7995 porównuje stary greedy ExecuTorcha z optimum, a nie ggml-alloc. Interpretacja: w b12110 rezerwacja przewiduje przy domyślnym `n_outputs_max = 0` tensor logitów 40 000 × 64 × 4 B = 10,24 MB ([raport llama.cpp, T8](ggml-org--llama.cpp.md#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)). Pojedynczego tensora żaden algorytm nie upakuje ciaśniej, więc lepsze pakowanie może coś dać dopiero po `n_outputs_max = 1`. Kroki:

1. Na Macu w buildzie CPU, z `n_outputs_max = 1` i `n_ubatch` 64 oraz 128, wypisać z zarezerwowanego grafu `pico-t` rozmiar każdego tensora, indeks węzła, który go tworzy, i indeks jego ostatniego konsumenta. Policzyć dolną granicę: maksimum po węzłach z sumy żywych bajtów. Porównać ją z `compute buffer size` z logu.
2. Tylko jeśli różnica przekracza 1 MB (próg roboczy): w kopii b12110 (karta O12) dodać przed `ggml_gallocr` przebieg, który rozkłada offsety greedy posortowanym po rozmiarze. Potem zmierzyć na iPhone Air trzy świeże procesy: pik `phys_footprint` i ms na element. Odczyty powinny być identyczne, bo zmieniają się tylko adresy. Odzyskany margines przeznaczyć na `n_ubatch` 128 (karta O10).

### T2. XNNPACK: linear z dynamiczną kwantyzacją aktywacji do int8

![T2: XNNPACK: linear z dynamiczną kwantyzacją aktywacji do int8](pytorch--executorch/t2.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`b2b9766bec8d`](https://github.com/pytorch/executorch/commit/b2b9766bec8d91f828b8e83339c3de65d049ef6f) flaga dq linear w runtime, [`70679da50f05`](https://github.com/pytorch/executorch/commit/70679da50f05b85ef0dd8016689bdbb7123584bf) wagi int4 na kanał, [`df2074229c48`](https://github.com/pytorch/executorch/commit/df2074229c489af1f54c0aea31e8c9cfffedbbd2) pass `duplicate_dynamic_quant_chain`, [`5c6cefcc9b76`](https://github.com/pytorch/executorch/commit/5c6cefcc9b7646c151df86d26ad26af93ac3fe85) pakowanie int4 w custom op, [`7973d7a5b967`](https://github.com/pytorch/executorch/commit/7973d7a5b967c8225b401866774b74f43039aba7) nowa ścieżka DQ linear z tensorem `qdint8`, [`34db73d72c4c`](https://github.com/pytorch/executorch/commit/34db73d72c4c8b9e2700e14f8723100cd78a7ade) poprawka int4 z grupami, [`202bcf872eb5`](https://github.com/pytorch/executorch/commit/202bcf872eb50e97c801632d8a962d1ff54d82a5) wagi blokowe `qbint4`, [`3c64e8f0cf13`](https://github.com/pytorch/executorch/commit/3c64e8f0cf13545c199f6484abd9e9ad8f07f5cc) pakowanie bez custom op, [`cfd1be33ee1b`](https://github.com/pytorch/executorch/commit/cfd1be33ee1bee512ca1532604d42b9835c9f880) rozszerzenie na konwolucje 2D, [`c4fc948261af`](https://github.com/pytorch/executorch/commit/c4fc948261af4930744a1bafffca5c9fae735256) grupa równa K jako skala na kanał |
| PR | [#66](https://github.com/pytorch/executorch/pull/66), [#1664](https://github.com/pytorch/executorch/pull/1664), [#1867](https://github.com/pytorch/executorch/pull/1867), [#1899](https://github.com/pytorch/executorch/pull/1899), [#1961](https://github.com/pytorch/executorch/pull/1961), [#2251](https://github.com/pytorch/executorch/pull/2251), [#2512](https://github.com/pytorch/executorch/pull/2512), [#2649](https://github.com/pytorch/executorch/pull/2649), [#10347](https://github.com/pytorch/executorch/pull/10347), [#14248](https://github.com/pytorch/executorch/pull/14248) |
| unpolar | **częściowa**: to kierunek karty O07 (iloczyny int8 zamiast dekwantyzacji i SGEMM), ale XNNPACK nie ma wag int8 z blokami, więc Q8_0 straciłby skale na blok 32, a wagi trafiają do spakowanej kopii w pamięci anonimowej |

**Problem.** Wagi linear w LLM na telefonie są int4 albo int8, a aktywacje fp32. Statyczna kwantyzacja aktywacji wymaga kalibracji, a dekwantyzacja wag do fp32 przed GEMM traci zysk z mniejszych wag. Dynamiczna kwantyzacja liczy skalę aktywacji w czasie działania, osobno dla każdego wiersza (tokenu), a potem mnoży int8 × int8 z akumulacją int32.

**Mechanizm.**

1. Eksport: kwantyzator zostawia na wejściu linear łańcuch `choose_qparams → quantize → dequantize`, a na wadze `dequantize` ze skalą na kanał albo na grupę. Pass `duplicate_dynamic_quant_chain` ([#1867](https://github.com/pytorch/executorch/pull/1867)) daje każdemu linear własny łańcuch, bo partitioner dopasowuje wzorzec DQ-linear jako całość ([T19](#t19-partycjonowanie-grafu-do-xnnpack)).
2. Serializacja: `get_serialized_dtype` w `backends/xnnpack/operators/node_visitor.py` zamienia aktywację w tensor `qdint8` (int8 asymetryczny, skala i zero point na wiersz), a wagę w `qcint8` lub `qcint4` (skala na kanał wyjściowy) albo `qbint4` (skala na blok, [#2512](https://github.com/pytorch/executorch/pull/2512)). W HEAD grupa musi być wielokrotnością 32 i dzielić K, a dla grup działa tylko int4 (asercja „Only 4-bit per channel group quantization is supported”). Od [#14248](https://github.com/pytorch/executorch/pull/14248) int8 z grupą równą K idzie jako skala na kanał.
3. Ładowanie: `XNNCompiler.cpp::defineTensor` definiuje `qdint8` przez `xnn_define_dynamically_quantized_tensor_value` i węzeł `xnn_define_convert` fp32 → qdint8. Wagi definiuje `xnn_define_channelwise_quantized_tensor_value_v2` albo `xnn_define_blockwise_quantized_tensor_value`. Int4 jest symetryczne [-8, 7] (zero point 8 dla `qbint4`), a skale bloków są „preferably serialized as bf16”: skale fp32 `convertF32TensorToBF16` zamienia przy ładowaniu. Potem XNNPACK pakuje wagi do własnego bufora przy tworzeniu runtime ([T12](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu), [T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)).
4. Pakowanie int4 przeszło z custom op C++ ([#1899](https://github.com/pytorch/executorch/pull/1899)) na metody tensorów ([#2649](https://github.com/pytorch/executorch/pull/2649): „Just use tensor methods, drop custom op and the previous python logic”). Stara serializacja (`dq_datatype`) żyje w HEAD jako „HACK TO Maintain FC/BC for ASR this will be removed after 01/2024”.

**Efekt.** Commity i PR nie podają pomiarów. Ścieżka QD8 jest punktem odniesienia w pomiarze z [T3](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2).

**Koszty i ograniczenia.** Kwantyzacja aktywacji to dodatkowe przejście przy każdym wywołaniu. Nie ma typu int8 z blokami (`qb8w`), więc 8da8w z grupą mniejszą niż K nie trafi do XNNPACK ([T4](#t4-przepis-kwantyzacji-llm-8da4w-i-8da8w-hqq-gptq-i-spinquant)). Interpretacja: jedna skala na wiersz aktywacji jest grubsza niż skala na 32 wartości, więc pojedyncza duża wartość w wierszu zmniejsza rozdzielczość całego wiersza.

**Jak przenieść do innych silników.** Kwantyzacja aktywacji w grafie jako jawny wzorzec Q/DQ, który backend rozpoznaje i zamienia na jeden GEMM int8. Własny łańcuch qparams dla każdego konsumenta upraszcza dopasowanie. Interpretacja: zero point aktywacji koryguje suma wag każdego kanału, liczona raz przy pakowaniu, więc asymetria kosztuje niewiele.

**Przydatność dla unpolar.** Częściowa. Idea to karta O07: iloczyny int8 zamiast dekwantyzacji Q8_0 do F32 i `cblas_sgemm`, czyli bez pozycji „Accelerate scratch” 26,9 MB. Samej ścieżki XNNPACK nie da się jednak przenieść. Q8_0 ma skalę na blok 32, a XNNPACK przyjmuje int8 tylko ze skalą na kanał, więc przekwantyzowanie zmieniłoby wagi i odczyty. Wagi są też pakowane do pamięci anonimowej przy inicjalizacji delegata, a unpolar wyklucza repacking (575,6 MB wag `pico-t` przy limicie 130 MB). llama.cpp ma własny odpowiednik bez tych wad: aktywacje kwantyzowane do Q8_0 w blokach po 32 i iloczyny Q8_0 × Q8_0 na zmapowanych wagach. Kroki:

1. Karty O06 i O07: zbudować wariant b12110 z `GGML_BLAS=OFF` i `GGML_CPU_ARM_ARCH` z `dotprod`, żeby cały prefill szedł przez iloczyny int8.
2. Zmierzyć na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego buildu. Aktywacje przechodzą z F32 na int8, więc dryf odczytów to osobny punkt pomiaru.

### T3. KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2

![T3: KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2](pytorch--executorch/t3.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`8079eb700336`](https://github.com/pytorch/executorch/commit/8079eb70033624b52c3a5330808ab2f0a399f029) wprowadzenie kerneli QB4 z pakowaniem aktywacji, [`065d480842fb`](https://github.com/pytorch/executorch/commit/065d480842fb19a3fb27ca160ec9e5a5200542ab) flaga QP8 tylko dla QB4W, domyślnie wyłączone, [`54813d9898ac`](https://github.com/pytorch/executorch/commit/54813d9898ac25f02bb632633cde2270bed413c2) domyślnie włączone w CMake, [`ab0c6c561d49`](https://github.com/pytorch/executorch/commit/ab0c6c561d497e3024980760493bdf9670aae01b) `libkleidiai.a` we frameworkach Apple, [`932818c0f312`](https://github.com/pytorch/executorch/commit/932818c0f3123b0267f38f33e6a2f3daff211b18) QP8 dla wag int4 i int8 na kanał oraz SME2, [`3c1500c6b9e4`](https://github.com/pytorch/executorch/commit/3c1500c6b9e41f1ea1e58c9d0137e5ffb8de723f) wariant Androida bez SME2, [`e08fe953bd36`](https://github.com/pytorch/executorch/commit/e08fe953bd36fcfb057d67c39bff794b5ea43d42) opt-out także w buildach wewnętrznych, [`b50c57116631`](https://github.com/pytorch/executorch/commit/b50c5711663182a584b621096039249e18ed1cec) opcja wyłączenia pakowanego LHS, [`4d7366965ae7`](https://github.com/pytorch/executorch/commit/4d7366965ae70f7a1ad1eae24f1dcc628cb461f9) revert tej opcji |
| PR | [#5162](https://github.com/pytorch/executorch/pull/5162), [#6220](https://github.com/pytorch/executorch/pull/6220), [#12452](https://github.com/pytorch/executorch/pull/12452), [#12552](https://github.com/pytorch/executorch/pull/12552), [#13887](https://github.com/pytorch/executorch/pull/13887), [#16589](https://github.com/pytorch/executorch/pull/16589), [#23416](https://github.com/pytorch/executorch/pull/23416), [#24245](https://github.com/pytorch/executorch/pull/24245), [#26271](https://github.com/pytorch/executorch/pull/26271) |
| unpolar | **brak**: kernele KleidiAI w XNNPACK liczą na wagach spakowanych do pamięci anonimowej (repacking wykluczony, 575,6 MB wag przy limicie 130 MB) i ze skalą int8 na wiersz zamiast na blok 32 jak w Q8_0 |

**Problem.** W ścieżce QD8 ([T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8)) kwantyzacja aktywacji to osobny krok, a GEMM czyta potem wiersze int8 we własnym porządku. Mikrokernele KleidiAI (biblioteka Arm) chcą aktywacji (LHS, lewy operand GEMM) w układzie kafelków pod rejestry. QP8 kwantyzuje do int8 i pakuje do tego układu w jednym przejściu. SME2 (Scalable Matrix Extension 2) to jednostka macierzowa Arm.

**Mechanizm.**

1. `XNNCompiler.cpp::isQP8` (pod `ENABLE_XNNPACK_KLEIDI`) sprawdza, czy węzeł Convert daje `qdint8` i zasila fully connected z wagą `qbint4`, `qcint4` albo `qcint8` (dwie ostatnie od [#13887](https://github.com/pytorch/executorch/pull/13887)).
2. `defineConvertNode` dopisuje wtedy flagę `XNN_FLAG_MAYBE_PACK_FOR_QB4W_GEMM` (0x100), zdefiniowaną lokalnie, bo „This is not currently exposed at include/xnnpack.h yet”. XNNPACK kwantyzuje aktywację fp32 prosto do pakowanego LHS i woła GEMM KleidiAI, a z `XNNPACK_ENABLE_ARM_SME2` (domyślnie ON) może wybrać kernele SME2.
3. Od [#6220](https://github.com/pytorch/executorch/pull/6220) CMake mówił „Keeping this OFF by default due to regressions in decode and model load with kleidi kernels”; [#12452](https://github.com/pytorch/executorch/pull/12452) przestawił `EXECUTORCH_XNNPACK_ENABLE_KLEIDI` na ON. [#16589](https://github.com/pytorch/executorch/pull/16589) dodał wariant bez SME2 dla emulatorów Androida.
4. [#24245](https://github.com/pytorch/executorch/pull/24245) dodał opcję `disable_packed_lhs` „to preserve explicit dynamic quantization”, a [#26271](https://github.com/pytorch/executorch/pull/26271) usunął ją bez podania powodu. W HEAD nie ma wyłącznika.

**Efekt.**

- PR #5162, Samsung S22, 4 wątki, llama3.1 z wagami 4-bit blokowymi, prompt 8 tokenów: QD8 „Prompt evaluation: 2.971000 (seconds) Rate: 2.692696 (tokens/second)”, QP8 „Prompt evaluation: 1.770000 (seconds) Rate: 4.519774”; decode „Rate: 8.197286” wobec „Rate: 7.140286”; „Model Load Time: 15.273000 (seconds)” wobec „28.297000 (seconds)”; „We see ~+68% Perf Improvement on Prefill, ad ~-13% regression on Decode.”
- PR #13887, Apple M4: „w/ SME2 it is consistently faster”, bez liczb; „LLM packing perf is still needs to be validated with QP8.”
- PR #23416: „We also see improved performance for majority of models”, bez liczb.

**Koszty i ograniczenia.** Decode wolniejszy o 13% i prawie dwa razy dłuższe ładowanie trzymały KleidiAI wyłączone od 2024-10 do 2025-07. Interpretacja: przy jednym wierszu pakowanie LHS jest narzutem, a ładowanie wydłuża pakowanie wag do układu KleidiAI. Opis #24245 sugeruje, że pakowany LHS kwantyzuje inaczej niż jawny Convert, więc wyniki różnią się od QD8.

**Jak przenieść do innych silników.** Kwantyzacja aktywacji połączona z pakowaniem pod kernel, tylko dla prefillu, z wyborem SME2, i8mm albo dotprod w czasie działania. Prefill, decode i ładowanie trzeba mierzyć osobno.

**Przydatność dla unpolar.** Brak. Kernele KleidiAI wymagają wag w ich własnym układzie, czyli repackingu do pamięci anonimowej, który unpolar wyklucza (`use_extra_bufts = false`). Skala int8 na wiersz zamiast na blok 32 zmieniłaby odczyty. Pomiar z PR #5162 dotyczy promptu 8 tokenów i wag 4-bit, a nie Q8_0 i 256–960 tokenów.

### T4. Przepis kwantyzacji LLM: 8da4w i 8da8w, HQQ, GPTQ i SpinQuant

![T4: Przepis kwantyzacji LLM: 8da4w i 8da8w, HQQ, GPTQ i SpinQuant](pytorch--executorch/t4.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`a9439586f09f`](https://github.com/pytorch/executorch/commit/a9439586f09ff30f6605edf418973ea60cd21e87) wprowadzenie 8da4w, [`2a4273762238`](https://github.com/pytorch/executorch/commit/2a42737622386546734f6e3a6f40b90a3d48be38) poprawka: asymetryczne qparams aktywacji, [`246ed45ef326`](https://github.com/pytorch/executorch/commit/246ed45ef3262d9d115e9afe727939e76a3b3199) GPTQ, [`b904833bfddf`](https://github.com/pytorch/executorch/commit/b904833bfddfbd55063d4c39f310a908aa5f34fd) kernele szybkiej transformaty Hadamarda, [`eedc38af472e`](https://github.com/pytorch/executorch/commit/eedc38af472e87ab7d6606703129e8eb7c988e26) generator kodu NEON dla FFHT, [`a556a2d73a78`](https://github.com/pytorch/executorch/commit/a556a2d73a78e934e249e3219e15650eb9598836) SpinQuant w ExecuTorch, [`6f9cd8c8488b`](https://github.com/pytorch/executorch/commit/6f9cd8c8488bfabfca480a709ce1d2f9b22a1a00) 8da8w, [`088815eefe89`](https://github.com/pytorch/executorch/commit/088815eefe89019392c56e486adf861a48fa3827) usunięcie `8da4w-gptq`, [`d39992f6d971`](https://github.com/pytorch/executorch/commit/d39992f6d971e3548ee3ffe943d9224f63979126) HQQ domyślnie |
| PR | [#1904](https://github.com/pytorch/executorch/pull/1904), brak numeru PR, [#2425](https://github.com/pytorch/executorch/pull/2425), [#5283](https://github.com/pytorch/executorch/pull/5283), [#5289](https://github.com/pytorch/executorch/pull/5289), [#5435](https://github.com/pytorch/executorch/pull/5435), [#5605](https://github.com/pytorch/executorch/pull/5605), [#11274](https://github.com/pytorch/executorch/pull/11274), [#14834](https://github.com/pytorch/executorch/pull/14834) |
| unpolar | **brak**: wagi 4-bit są zabronione, 8da8w ma skalę na wiersz zamiast na blok 32 jak Q8_0, a HQQ, GPTQ i SpinQuant wytwarzają nowe wagi, czego reguła „tylko Q8_0” nie dopuszcza |

**Problem.** Eksport LLM na telefon potrzebuje formatu, który CPU liczy szybko (aktywacje int8 kwantyzowane dynamicznie, [T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8)), i sposobu na ograniczenie strat jakości przy wagach 4-bit.

**Mechanizm.** W HEAD `quantize()` w `examples/models/llama/source_transformation/quantize.py`:

1. `-qmode 8da4w` albo `8da8w` woła `quantize_` z torchao z `Int8DynamicActivationIntxWeightConfig(weight_dtype=int4|int8, weight_granularity=PerAxis(0) if group_size == 0 else PerGroup(group_size), intx_choose_qparams_algorithm="hqq_scale_only")`. Domyślna grupa to 128. `filter_fn` pomija linear, których K nie dzieli się przez grupę, i warstwy LoRA. Wariant `torchao:8daXw` (1–8 bitów) idzie do kerneli torchao ([T28](#t28-kernele-niskobitowe-torchao-linear-18-bit-i-moe-ffn)).
2. Aktywacje: int8 na token, asymetrycznie. Wersja symetryczna dawała „significant numerical discrepancies between eager and lowered models” (`2a4273762238`).
3. Skale wag: od [#14834](https://github.com/pytorch/executorch/pull/14834) HQQ „scale only”, czyli szukanie skal bez danych kalibracyjnych.
4. GPTQ ([#2425](https://github.com/pytorch/executorch/pull/2425)) usunięto w [#11274](https://github.com/pytorch/executorch/pull/11274) („This is being deprecated in torchao”). Parser w HEAD nadal przyjmuje `8da4w-gptq`, ale `quantize()` rzuca wtedy „Unrecognized quantize mode”.
5. SpinQuant ([#5435](https://github.com/pytorch/executorch/pull/5435)): checkpoint ma rotacje wliczone w wagi, a w grafie zostaje rotacja R4 przed `w2`: `w2(fast_hadamard_transform(silu(w1 x) * w3 x))`. Kernel z [#5283](https://github.com/pytorch/executorch/pull/5283) używa FFHT (MIT) z generowanym kodem dla potęg dwójki i dla 28·2^k. Generator NEON wybiera „the smallest code that isn't more than 10% slower than the very fastest code” ([#5289](https://github.com/pytorch/executorch/pull/5289)).

**Efekt.**

- PR #14834 (MMLU, `lm_eval`): „On MMLU, we see a 1% to 10% improvement on MMLU accuracy by using HQQ algorithm for quantization, depending on the model.” INT8-INT4 wobec INT8-INT4-HQQ: „Gemma3-4B 0.50 0.55”, „Qwen3-4B 0.6526 0.6585”, „Llama1B 0.2892 0.3153”.
- Pozostałe commity nie podają pomiarów.

**Koszty i ograniczenia.** Linear z K niepodzielnym przez grupę po cichu zostają w float. 8da8w z grupą mniejszą niż K nie trafi do XNNPACK. Rotacja R4 to dodatkowy op w każdym FFN; R3 („needs to be injected as well when KV cache quantization is enabled”) nie jest wstawiana.

**Jak przenieść do innych silników.** Int8 aktywacje na token × int4 wagi w grupach, z HQQ jako tanim domyślnym doborem skal. Rotacja Hadamarda przed kwantyzowaną projekcją rozprasza wartości odstające aktywacji kosztem O(n log n).

**Przydatność dla unpolar.** Brak. unpolar dopuszcza tylko Q8_0, bez innych pochodnych wag poza przycięciem słownika i destylacją, z odczytami w granicy 0,01. 8da4w łamie zakaz kwantyzacji poniżej Q8_0, 8da8w ze skalą na wiersz jest grubszy niż bloki po 32, a HQQ, GPTQ i SpinQuant (z obróconą macierzą `w2`) zmieniają wagi. Interpretacja: zyskiem przepisu są mniejsze wagi 4-bit, z których unpolar świadomie rezygnuje, a tabela MMLU z #14834 pokazuje tylko, ile jakości HQQ odzyskuje w 4 bitach.

### T5. Flash attention na CPU w custom op custom_sdpa

![T5: Flash attention na CPU w custom op custom_sdpa](pytorch--executorch/t5.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`b8c733e251c5`](https://github.com/pytorch/executorch/commit/b8c733e251c5a964acb37128732ce598a80ee15b) wprowadzenie: kopia flash attention z ATen, [`ccd2fe8a622f`](https://github.com/pytorch/executorch/commit/ccd2fe8a622f2b3728f7505d06918809b66d7d21) równoległość na threadpoolu, [`bae038792303`](https://github.com/pytorch/executorch/commit/bae038792303512e439c2868b23de5c220969299) MQA/GQA bez powielania K/V, [`95e7aa3a6412`](https://github.com/pytorch/executorch/commit/95e7aa3a6412c242758003b905638f4add01ad86) Eigen BLAS zamiast OpenBLAS, [`7ba799015ea1`](https://github.com/pytorch/executorch/commit/7ba799015ea1a061b54103c2dab6d78bacbf1645) revert, [`97a19658f2fb`](https://github.com/pytorch/executorch/commit/97a19658f2fb2f5704aab1c86a9e3ec5ca3aac4b) ponowne wprowadzenie, [`356d4f950f7a`](https://github.com/pytorch/executorch/commit/356d4f950f7affa1686734efb90de7fa1b24124d) klucze ograniczone do `start_pos + seq_len` bez widoku, [`68f07685a9a8`](https://github.com/pytorch/executorch/commit/68f07685a9a85383dbca122300168961e59f2224) poprawka: GEMM jednowątkowy pod OpenMP MKL, [`0f2c4fcb68df`](https://github.com/pytorch/executorch/commit/0f2c4fcb68dfacc90e59262df0797bce1a8fce07) `exp_u20` w softmaksie |
| PR | brak numeru PR, [#2501](https://github.com/pytorch/executorch/pull/2501), [#3080](https://github.com/pytorch/executorch/pull/3080), [#6197](https://github.com/pytorch/executorch/pull/6197), brak numeru PR, [#6229](https://github.com/pytorch/executorch/pull/6229), [#9911](https://github.com/pytorch/executorch/pull/9911), [#20267](https://github.com/pytorch/executorch/pull/20267), [#22082](https://github.com/pytorch/executorch/pull/22082) |
| unpolar | **częściowa**: llama.cpp b12110 liczy już 6 warstw attention `qwen35` kafelkowym flash attention na CPU; z ExecuTorch można przenieść tylko pomysł liczenia GEMM-ów kafli przez BLAS platformy, a attention to mały udział prefillu |

**Problem.** Zwykłe SDPA (scaled dot-product attention) materializuje macierz wyników Q·Kᵀ o rozmiarze T × liczba kluczy na każdą głowę, a przy GQA (grouped-query attention, kilka głów Q na jedną głowę K/V) eksport z PyTorch dodatkowo kopiuje K i V do liczby głów Q. Na CPU to zbędna pamięć i ruch danych.

**Mechanizm.** Kernel żyje w `extension/llm/custom_ops/op_sdpa_impl.h::cpu_flash_attention`, a op `llama::custom_sdpa` w `op_sdpa.cpp`.

1. Pierwsza wersja (bez PR): „Copy paste cpu flash attention impl from aten and adjust for executorch.” Szablon `cpu_flash_attention<scalar_t, q_split_size, kv_split_size>` dzieli Q na bloki wierszy, a klucze na bloki kolumn. Dla każdej pary liczy Q·Kᵀ i P·V przez `executorch::cpublas::gemm` i łączy bloki online softmaksem (bieżące maksimum i suma na wiersz, przeskalowanie wyniku przy nowym maksimum). Układ [B, S, H, D] lub [B, H, S, D] obsługują strides, bez transpozycji. Początkowo tylko fp32 i jeden wątek.
2. [#2501](https://github.com/pytorch/executorch/pull/2501): `parallel_for(0, batchSize * num_head * qSlice, 1, ...)` na pthreadpool ExecuTorch ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)); scratch każdego wątku wskazuje `thread_local thread_num_`.
3. [#3080](https://github.com/pytorch/executorch/pull/3080): głowa Q `j` czyta głowę K/V `j / num_reps`, więc powtórzone K/V nigdy nie powstają.
4. [#6197](https://github.com/pytorch/executorch/pull/6197): na android-arm64 Eigen BLAS zamiast OpenBLAS, bo „OpenBlas's implementation is not thread safe. Thus when used within parallel_for, it produces incorrect output.” Revert i ponowne wprowadzenie bez zmian nastąpiły tego samego dnia.
5. [#9911](https://github.com/pytorch/executorch/pull/9911): `custom_sdpa` przekazuje `num_keys_for_causal_attention = start_pos + seq_len` i kernel skraca `kvSize` do zapisanego prefiksu cache (wcześniej robił to wycięty widok K/V). Bez maski causal wynika z `start_pos`, bo według komentarza w kodzie maska float w każdej warstwie kosztowałaby pamięć.
6. [#20267](https://github.com/pytorch/executorch/pull/20267): `SingleThreadedGemmGuard` wyłącza wątki MKL wewnątrz GEMM-ów kafli, gdy BLAS to MKL z OpenMP. [#22082](https://github.com/pytorch/executorch/pull/22082): wykładnik w softmaksie z `exp()` na przybliżone `exp_u20()`.

W HEAD `custom_sdpa_out_impl` wybiera kafle po długości zapytania: `seq_len >= 768` → `<256, 512>`, `>= 192` → `<64, 512>`, inaczej `<32, 512>`, z komentarzem „TODO we need to re-evaluate this for ARM CPUs”. Scratch wątku (kafel qk qSplit × kvSplit, maksima, sumy, wynik qSplit × headSize, osobno kafel kvSplit × headSize do dekwantyzacji, przydzielany także bez kwantyzacji) pochodzi z `ctx.allocate_temp(size, 64)`, a gdy go brak, ze sterty ([T29](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot)).

**Efekt.**

- Commity i PR nie podają pomiarów samego kernela.
- PR #20267 (zagnieżdżone wątki): „On a 96-core host this turned ~40 of the ~63 workers into roots (~3562 live threads)”.
- PR #22082 o `exp_u20`: „This is not bit-exact. `exp_u20` is a ULP-20 approximation ... fourteen autoregressive layers on that is enough to flip a near-tie argmax.”

**Koszty i ograniczenia.** Równoległość obejmuje tylko (batch, głowa, blok Q); bloki kluczy w jednym zadaniu idą szeregowo, więc krótki prompt daje mało zadań. Rozmiary kafli to szablony dobrane na x86. Poprawność wymaga BLAS-u bezpiecznego wątkowo i bez własnych wątków. Interpretacja: w buildach OSS CMake `kernels/optimized` linkuje Eigen BLAS, a Accelerate (`ET_BUILD_FOR_APPLE`) jest tylko w buildach Buck Mety, więc na iOS z CMake GEMM-y kafli liczy Eigen. Kafel qk przy `<256, 512>` to 512 KiB na wątek (2 MiB przy 4 wątkach).

**Jak przenieść do innych silników.** Flash attention z online softmaksem, w którym mnożenia kafli idą przez GEMM platformy, GQA przez indeks głowy zamiast kopii, causal z pozycji zamiast tensora maski, a rozmiar bloku Q zależy od długości zapytania.

**Przydatność dla unpolar.** Częściowa. W b12110 sześć warstw attention `qwen35` liczy już `GGML_OP_FLASH_ATTN_EXT` na CPU: pełne ubatche 64 i 128 tokenów liczy kernel kafelkowy z mikrokernelem `simd_gemm` (kafle 64 × 64, kafel K/V konwertowany do F32), a krótsze, np. pytanie poniżej 64 tokenów, kernel `one_chunk`. ExecuTorch dodaje tylko pomysł oddania GEMM-ów kafli BLAS-owi platformy. Interpretacja: przy 6 z 24 warstw i promptach poniżej 1000 tokenów attention to mały ułamek pracy prefillu wobec mnożeń wag, więc zysk będzie mały, a zmiana kolejności sumowania wymaga kontroli odczytów. Kroki:

1. Karta O08: w profilu per op na iPhone Air zmierzyć udział `FLASH_ATTN_EXT` w czasie elementu.
2. Tylko jeśli udział przekracza kilka procent, w kopii llama.cpp (karta O12) zastąpić `simd_gemm` w ścieżce kafelkowej wywołaniem `cblas_sgemm` z Accelerate dla Q·Kᵀ i P·V i zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01.

### T6. KV cache jako mutable buffer aktualizowany w miejscu

![T6: KV cache jako mutable buffer aktualizowany w miejscu](pytorch--executorch/t6.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`927e2a128716`](https://github.com/pytorch/executorch/commit/927e2a12871669487a7e59c3e9dcf6461fd16023) pierwszy KV cache jako wejście i wyjście modelu, [`a704dd649ad8`](https://github.com/pytorch/executorch/commit/a704dd649ad8c8483b54765aee9184ac496f62a6) węzły write-back `copy_` dla mutowanych buforów, [`ce99c2168d09`](https://github.com/pytorch/executorch/commit/ce99c2168d092f131eabd090e50e3660d25b34c1) op `sdpa_with_kv_cache` zapisujący cache w miejscu, [`1d934f029b60`](https://github.com/pytorch/executorch/commit/1d934f029b607a4f918e909398d5e85be857929c) wprowadzenie: KV cache jako mutable buffer, [`5d58203f4fb9`](https://github.com/pytorch/executorch/commit/5d58203f4fb93f773553c55dbb32c8d19cb8d801) wyłączenie op po błędnych wynikach, [`43d7662c988a`](https://github.com/pytorch/executorch/commit/43d7662c988a91f106e5a91fbb39e206418b895c) osobne `custom_sdpa`, [`b5dbfb763413`](https://github.com/pytorch/executorch/commit/b5dbfb7634136b882981a35b96694b4f20986099) poprawka planowania mutowalnych specs, [`5b829f9b33cc`](https://github.com/pytorch/executorch/commit/5b829f9b33cc73cdbe13053e199822b4e2b73594) ścieżka włączona w konfiguracji Qwen3.5 |
| PR | [#1619](https://github.com/pytorch/executorch/pull/1619), [#1995](https://github.com/pytorch/executorch/pull/1995), brak numeru PR, [#2595](https://github.com/pytorch/executorch/pull/2595), [#4319](https://github.com/pytorch/executorch/pull/4319), [#5669](https://github.com/pytorch/executorch/pull/5669), [#17629](https://github.com/pytorch/executorch/pull/17629), [#22390](https://github.com/pytorch/executorch/pull/22390) |
| unpolar | **brak**: llama.cpp b12110 trzyma KV w stałym buforze backendu i zapisuje nowe wiersze w miejscu przez `ggml_set_rows`, więc problem kopii całego cache, który ExecuTorch tu rozwiązuje, w unpolar nie występuje |

**Problem.** `torch.export` daje graf funkcyjny: `k_cache[:, pos] = k` staje się operacją `index_put` lub `slice_scatter`, która tworzy nowy tensor wielkości całego cache. Pierwsza wersja ([#1619](https://github.com/pytorch/executorch/pull/1619)) podawała cache jako wejście i wyjście modelu, więc runner i plan pamięci przepychały cały cache przy każdym wywołaniu.

**Mechanizm.**

1. [#1995](https://github.com/pytorch/executorch/pull/1995): zmutowane bufory wychodzą z grafu jako BUFFER_MUTATION, a `insert_write_back_for_buffers_pass` dopisuje `copy_(buffer, new_value)`, czyli zapis z powrotem do stanu.
2. Op bez numeru PR: `llama::sdpa_with_kv_cache` „takes in kv cache along with projected q, k, v and applies cache mutation in place” i od razu liczy attention ([T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa)).
3. [#2595](https://github.com/pytorch/executorch/pull/2595) „Kv Cache as mutable buffer”: `KVCache(nn.Module)` z `register_buffer("k_cache", ...)`. Runner podaje już tylko tokeny i `input_pos`, a planner daje mutowalnym buforom stałe miejsce w arenie, żywe między wywołaniami ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)).
4. [#4319](https://github.com/pytorch/executorch/pull/4319) wyłączył fused op („gives wrong result after prefill”), który potem wrócił za opcją, a [#5669](https://github.com/pytorch/executorch/pull/5669) rozdzielił zapis i attention, bo przy kwantyzowanym cache fused op kopiował K i V do zdekwantyzowanej kopii („For very large context length this will add significant amount data copy.”).

W HEAD `CustomKVCache.update` woła `llama::update_cache(value, Tensor(a!) cache, start_pos)`. Custom op jest dla functionalization czarną skrzynką, więc eksport nie wstawia kopii. W runtime `update_cache_impl` robi jeden `memcpy` T × H_kv × D elementów na wiersz batcha do układu [B, S, H, D] od pozycji `start_pos`, a `custom_sdpa` czyta tylko [0, start_pos + T). [#17629](https://github.com/pytorch/executorch/pull/17629) pilnuje, by takie mutowalne specs nie trafiały do zwykłego memory planning, a [#18864](https://github.com/pytorch/executorch/pull/18864) (CUDA) po „garbage output” zrobił współdzielenie cache między metodami opcją. Współdzielenie stanu między metodami opisuje [T16](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Rozmiar cache ustala eksport (`max_context_len`) i cały bufor jest przydzielany przy ładowaniu, niezależnie od długości promptu; domyślny `dtype` `CustomKVCache` to fp32. Operacje in-place omijają functionalization, więc memory planning wymagał osobnych poprawek.

**Jak przenieść do innych silników.** Stan trzymać w trwałym buforze poza areną aktywacji, nowe wiersze zapisywać jednym op w miejscu, a attention czytać tylko zapisany prefiks.

**Przydatność dla unpolar.** Brak. W b12110 KV warstw attention `qwen35` to trwały bufor `llama_kv_cache`, do którego `ggml_set_rows` wpisuje tylko nowe wiersze, a flash attention czyta zajęte komórki; kopii całego cache nie ma. Interpretacja: pozycja KV z ledgera iOS, 12,6 MB, to dokładnie 6 warstw × 1024 komórki × (K + V) × 512 wartości × 2 B (F16), czyli bufor przydzielony z góry na `n_ctx` 1024, tak jak `max_context_len` w ExecuTorch. Najdłuższy prompt ma 957 tokenów, więc ten rozmiar jest już dopasowany do obciążenia.

### T7. Prefill całego promptu w jednym forward i chunked prefill

![T7: Prefill całego promptu w jednym forward i chunked prefill](pytorch--executorch/t7.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`59e706a3c0df`](https://github.com/pytorch/executorch/commit/59e706a3c0df0d155929d58fa29535b3171037c4) wprowadzenie: dynamiczny wymiar tokenów i prefill w jednym kroku, [`14c24732bcf8`](https://github.com/pytorch/executorch/commit/14c24732bcf82220e2a6e826b39c4c55e16f026b) rozszerzenie na phi-3-mini, [`395d3f5399a9`](https://github.com/pytorch/executorch/commit/395d3f5399a9cfe621e291a550e695055b521c0a) poprawka: flaga zgubiona po refaktorze, [`afc5a50c86b2`](https://github.com/pytorch/executorch/commit/afc5a50c86b2a6af425d9d8868d623f6b69eb35e) rozdzielenie `max_seq_len` i `max_context_len`, [`d023a77e0ed7`](https://github.com/pytorch/executorch/commit/d023a77e0ed7625e1d3974b3b74270ea77180a20) chunked prefill w runnerze, [`2330652dae1f`](https://github.com/pytorch/executorch/commit/2330652dae1f9213322112955c2380e7a020c86d) poprawka: usunięta blokada długich promptów, [`743e762e896f`](https://github.com/pytorch/executorch/commit/743e762e896fcd408f07d40e211183a0b720ac8d) chunk ograniczony wymiarem wejścia z `MethodMeta`, [`583c34885ae4`](https://github.com/pytorch/executorch/commit/583c34885ae41a6b43900543488e89d018e69932) poprawka granicy eksportu o jeden token |
| PR | [#4068](https://github.com/pytorch/executorch/pull/4068), [#4531](https://github.com/pytorch/executorch/pull/4531), [#4893](https://github.com/pytorch/executorch/pull/4893), [#8047](https://github.com/pytorch/executorch/pull/8047), [#9805](https://github.com/pytorch/executorch/pull/9805), [#19052](https://github.com/pytorch/executorch/pull/19052), [#25156](https://github.com/pytorch/executorch/pull/25156), [#26259](https://github.com/pytorch/executorch/pull/26259) |
| unpolar | **częściowa**: w llama.cpp to samo robią `n_batch` i `n_ubatch` (unpolar ma 64 albo 128), więc nie ma czego przenosić; z ExecuTorch zostaje lekcja, by sprawdzać rozmiary ubatchy, bo końcówki poniżej 32 tokenów omijają BLAS |

**Problem.** Prefill token po tokenie wywołuje cały model raz na token, a każde mnożenie wag ma wtedy jeden wiersz aktywacji (GEMV), więc wagi są czytane T razy. Jeden forward na cały prompt daje GEMM z T wierszami, ale wymaga dynamicznego kształtu wejścia, a długi prompt podnosi rozmiar aktywacji.

**Mechanizm.**

1. [#4068](https://github.com/pytorch/executorch/pull/4068): „Model export changes to allow indexing into freqcis - xnnpack delegate change to partition with dynamic shape - runner change to do perfill in single step”. `prefill()` zmienia kształt tensora tokenów na `{1, num_tokens}` i wykonuje jeden `forward`; włącza to `enable_parallel_prefill_` z metadanej `enable_dynamic_shape`. [#4531](https://github.com/pytorch/executorch/pull/4531) zrobił to samo dla phi-3-mini (`XnnpackPartitioner(has_dynamic_shapes=True)`).
2. [#4893](https://github.com/pytorch/executorch/pull/4893): „Accidentally the parallel prefill enablement logic fell through the cracks ... Observe the calls to 4x8 kernels”. Po refaktorze runnera flaga nie była przekazywana i prefill po cichu szedł token po tokenie.
3. [#8047](https://github.com/pytorch/executorch/pull/8047): „Decouple max sequence length, for shape dynamism in torch.export, from sequence length used for kv cache sizing.” `max_seq_len` to odtąd górna granica tokenów na jeden forward, a `max_context_len` rozmiar KV cache.
4. [#9805](https://github.com/pytorch/executorch/pull/9805): `TextPrefiller::prefill` dzieli prompt dłuższy niż `max_seq_len_` na chunki i woła `prefill_chunk` kolejno, przesuwając `start_pos`. [#19052](https://github.com/pytorch/executorch/pull/19052) usunął sprawdzenie, które odrzucało takie prompty („e.g. a 1024 prefill chunk over a 4096 KV cache”).
5. [#25156](https://github.com/pytorch/executorch/pull/25156): fabryka runnera bierze `max_prefill_chunk = min(max_seq_len, wymiar 1 wejścia tokenów z MethodMeta)`. [#26259](https://github.com/pytorch/executorch/pull/26259): eksport z KV cache deklaruje `Dim("token_dim", max=self.max_seq_len)` zamiast `max_seq_len - 1`, więc pełny chunk mieści się w grafie.

W HEAD tylko ostatni chunk wybiera pierwszy token odpowiedzi („Only the final chunk samples the first generated token”). Memory planning rozmiaruje aktywacje według górnej granicy wymiaru tokenów ([T18](#t18-planowanie-kształtów-dynamicznych-po-górnym-ograniczeniu)), więc aktywacje rosną z chunkiem, a nie z kontekstem.

**Efekt.** Commity i PR nie podają pomiarów. PR #4893 pokazuje tylko zrzuty profilera.

**Koszty i ograniczenia.** Rozmiar chunka to stała z eksportu. Granica była przez lata o jeden token mniejsza od deklarowanej („-1 because for some reason tracing results in this upperbound” w #9805, poprawione w #26259). Gdy model nie ma dynamicznego kształtu, runner wraca do pętli po tokenach bez ostrzeżenia, co pokazał #4893.

**Jak przenieść do innych silników.** Dwie osobne granice: tokeny na forward (aktywacje) i długość kontekstu (KV cache). Prompt podzielić na chunki o pierwszej granicy i sprawdzać w logach, że każdy chunk to jeden forward z wieloma wierszami.

**Przydatność dla unpolar.** Częściowa. llama.cpp robi to samo: `llama_decode` dzieli batch na ubatche po `n_ubatch` tokenów, bufor obliczeń jest rezerwowany na `n_ubatch` wierszy, a KV na `n_ctx`. unpolar już wybiera ten rozmiar: przy `n_ubatch` 64 pik wynosi 118,93 MB, przy 128 jest 127,68 MB i element jest o 5,4% szybszy przy jednym pytaniu (M27i). Interpretacja: przydatna jest lekcja z #4893. W b12110 backend BLAS bierze mnożenie dopiero od 32 wierszy (`min_batch`), więc pytanie o 70 tokenach przy `n_ubatch` 64 to ubatch 64 przez Accelerate i ubatch 6 przez kernele CPU. To może tłumaczyć część zysku z `n_ubatch` 128, ale nikt tego nie mierzył. Kroki:

1. W `BasalRuntime` zalogować dla korpusu rozmiary ubatchy prefillu stanu i pytania oraz policzyć ubatche poniżej 32 tokenów.
2. Karta O10: zmierzyć na iPhone Air `n_ubatch` 64, 96 i 128 (trzy świeże procesy, ms na element, pik `phys_footprint`, odczyty w granicy 0,01 wobec stockowego b12110; sama zmiana `n_ubatch` przesuwa odczyty o 1,781e-03).

### T8. Logits tylko dla ostatniego tokenu

![T8: Logits tylko dla ostatniego tokenu](pytorch--executorch/t8.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`11e8ed33bed0`](https://github.com/pytorch/executorch/commit/11e8ed33bed08b4cb893ab8dda201f683017dee7) wprowadzenie: domyślnie logity tylko ostatniego tokenu, [`2afcd96aa0a3`](https://github.com/pytorch/executorch/commit/2afcd96aa0a33b4dea7d1d82cc0f409362e0d44b) rozszerzenie: przycięty słownik wyjścia, [`b342f8391e45`](https://github.com/pytorch/executorch/commit/b342f8391e45e99750510986ff9d707932d80d03) rozszerzenie: `last_valid_token_pos` dla wejść o stałej długości, [`b3c44c97ba7e`](https://github.com/pytorch/executorch/commit/b3c44c97ba7e1e2f99cce9af6f096c38a1e32097) rozszerzenie na runtime StaticAttention, [`6386cefea784`](https://github.com/pytorch/executorch/commit/6386cefea7841e41120cbc68c71bfd8de3f8ed61) to samo w Qwen na MLX |
| PR | [#4688](https://github.com/pytorch/executorch/pull/4688), [#5426](https://github.com/pytorch/executorch/pull/5426), [#12239](https://github.com/pytorch/executorch/pull/12239), [#16171](https://github.com/pytorch/executorch/pull/16171), [#20604](https://github.com/pytorch/executorch/pull/20604) |
| unpolar | **wysoka**: llama.cpp liczy już LM head tylko dla wierszy wyjściowych, ale przy domyślnym `n_outputs_max = 0` rezerwuje tensor logitów na cały ubatch (40 000 × 64 × 4 B = 10,24 MB); PR #4688 mierzy ten sam efekt, a `n_outputs_max = 1` to zmiana bez patcha (karta O10) |

**Problem.** Model zwraca logity dla każdej pozycji wejścia: tensor T × rozmiar słownika w fp32. Generowanie i odczyt odpowiedzi potrzebują tylko ostatniej pozycji, a LM head (ostatnia projekcja na słownik) przy pełnych logitach mnoży wszystkie T wierszy.

**Mechanizm.**

1. [#4688](https://github.com/pytorch/executorch/pull/4688): `generate_full_logits` domyślnie `False`. Transformer wycina ukryty stan ostatniego tokenu przed końcową normą RMSNorm i LM head, więc mnożenie ma kształt [1 × dim] × [dim × vocab], a bufor logitów [1 × vocab]. Runner bierze wyjście wprost.
2. [#5426](https://github.com/pytorch/executorch/pull/5426): przycinanie słownika wyjścia: „if the last linear layer has 2048 x 128k shape, and we trained the model to output only 20 output vocab, then we can prune away the last layer to have a shape of 2048 x 20”. W HEAD wynik jest rozszerzany do pełnego słownika tensorem `-inf` z wpisanymi logitami zachowanych tokenów.
3. [#12239](https://github.com/pytorch/executorch/pull/12239): opcja `last_valid_token_pos` dla akceleratorów bez dynamicznych kształtów, gdzie wejście jest dopełniane i ostatnia pozycja nie musi być ważna. [#16171](https://github.com/pytorch/executorch/pull/16171) używa tego w runtime StaticAttention ([T34](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane)), zostawiając pełne logity dla lookahead decoding.
4. [#20604](https://github.com/pytorch/executorch/pull/20604): forward Qwen na MLX zwraca logity `(B, vocab)`, więc `lm_head` liczy się raz na chunk prefillu.

W HEAD (`examples/models/llama/llama_transformer.py`) wycięcie następuje po wszystkich warstwach: `h = h[:, pos, :]`, potem `self.norm(h)` i `self.output(h)`. Ostatnia warstwa nadal liczy wszystkie T wierszy.

**Efekt.**

- PR #4688 (stories110M, 8da4w, fp32, `--max_seq_length 1024 --profile_memory`): „Before: 284 MB activation, with 262 MB on logits / After: 162 MB activation, with 0.128 MB on logits”; „Now the dominant memory usage would be KV cache.”
- PR #20604 (Qwen na MLX, GPU Apple): „Prefill ~19% faster (1505-token prompt): ~1352 → ~1612 tok/s; decode unchanged (~75 tok/s).”

**Koszty i ograniczenia.** Narzędzia perplexity i lookahead decoding potrzebują pełnych logitów, a wejścia dopełniane do stałej długości wymagają wskaźnika ostatniej ważnej pozycji. Przycięty słownik wyjścia wymaga modelu, który ma generować tylko te tokeny.

**Jak przenieść do innych silników.** Wyciąć wiersze wyjściowe przed końcową normą i LM head, a plan pamięci liczyć dla tej liczby wierszy, nie dla długości chunka.

**Przydatność dla unpolar.** Wysoka. unpolar czyta logity tylko na ostatniej pozycji pytania. W b12110 wycinanie już działa (`inp_out_ids` i `ggml_get_rows` przed normą i LM head, w `qwen35` po bloku attention ostatniej warstwy, czyli wcześniej niż w ExecuTorch). Rezerwacja grafu przyjmuje jednak `min(n_ubatch, n_outputs_max)` wierszy, a przy domyślnym 0 to cały ubatch. Interpretacja: tensor logitów w buforze obliczeń to 40 000 × 64 × 4 B = 10,24 MB przy `n_ubatch` 64 i 20,48 MB przy 128, czyli rząd pozycji „compute buffer 9,9 MB” z ledgera; ile z tego trafia do `phys_footprint`, rozstrzygnie pomiar. Dalszy krok dla karty O12: softmax unpolar obejmuje tylko kody opcji, więc LM head ograniczony do ich wierszy (jak w #5426) dałby te same logity bez odczytu 43,52 MB zmapowanych wag Q8_0 (40 000 × 1 024 × 1,0625 B) na pytanie, ale wymaga patcha llama.cpp. Kroki:

1. W `BasalRuntime` ustawić `n_outputs_max = 1` i sprawdzić, że prefill stanu elementu nie oznacza żadnego tokenu jako wyjścia, a prefill pytania tylko ostatni.
2. Zmierzyć na iPhone Air trzy świeże procesy dla `n_ubatch` 64 i 128 oraz `n_outputs_max` 0 i 1: log `compute buffer size`, pik `phys_footprint`, ms na element. Odczyty powinny być identyczne, bo zmienia się tylko rezerwacja.
3. Jeśli margines urośnie o kilka MB, przejść na `n_ubatch` 128 (karta O10).

### T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill

![T9: Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](pytorch--executorch/t9.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`9d413ac8b270`](https://github.com/pytorch/executorch/commit/9d413ac8b270ecb925d92ffa77cee411d4e90ad8) eksport Qwen3.5 0.8B/2B/4B z rekurencją w Pythonie, [`476a7ef427cc`](https://github.com/pytorch/executorch/commit/476a7ef427cc4b78c8767b7ed6f3b7db82642867) pierwszy fused op rekurencji, [`0852840b3328`](https://github.com/pytorch/executorch/commit/0852840b3328d1e37506bb2340c178c9e30b1995) revert, [`931ba24d20cf`](https://github.com/pytorch/executorch/commit/931ba24d20cfb80ec4c41df2d2dea739ff6c1737) op `channelwise_gated_delta_rule` (rekurencja po tokenach), [`564e65573798`](https://github.com/pytorch/executorch/commit/564e655737981859048ddac453f96d3794c860a7) dwa przejścia po stanie zamiast czterech, [`0fc1f61aa9ce`](https://github.com/pytorch/executorch/commit/0fc1f61aa9ce1a1bbefd1cc21cae2fbacdbf1c5b) revert (błąd w BUCK), [`430b73d1cf51`](https://github.com/pytorch/executorch/commit/430b73d1cf51e5dfa7d0af593cfda9f64a7a9022) ponowne wprowadzenie, [`8134bb23df6e`](https://github.com/pytorch/executorch/commit/8134bb23df6effa1a4976760a9a62121bb77a1c8) chunkowany prefill WY równolegle po głowach, [`17c17e428a9e`](https://github.com/pytorch/executorch/commit/17c17e428a9e1486c9e11df8505944c2809f4936) pętle pod autowektoryzację, [`2a64e2d74660`](https://github.com/pytorch/executorch/commit/2a64e2d746607ebc8f99d44f70a841a35b5481dd) strażnik przed NaN, [`c2221eb52898`](https://github.com/pytorch/executorch/commit/c2221eb528983a1ba8b1fe3d9c4f1143f254f700) grupowane głowy stanu, [`84b2b8a9b627`](https://github.com/pytorch/executorch/commit/84b2b8a9b627aa34112cd062bb0b012a4d403dac) ręczny NEON na iOS, [`7615f3d47696`](https://github.com/pytorch/executorch/commit/7615f3d4769616277f552e0073aef63c70399a2f) skalarny decay (Qwen3.5), [`08bf3a2485a2`](https://github.com/pytorch/executorch/commit/08bf3a2485a251efe0da920f356628c483357a91) lowering do `ggml_gated_delta_net` w ExecuTorch Native |
| PR | [#17800](https://github.com/pytorch/executorch/pull/17800), [#18088](https://github.com/pytorch/executorch/pull/18088), [#19178](https://github.com/pytorch/executorch/pull/19178), [#20913](https://github.com/pytorch/executorch/pull/20913), [#21020](https://github.com/pytorch/executorch/pull/21020), [#21103](https://github.com/pytorch/executorch/pull/21103), [#21105](https://github.com/pytorch/executorch/pull/21105), [#21061](https://github.com/pytorch/executorch/pull/21061), [#21021](https://github.com/pytorch/executorch/pull/21021), [#21417](https://github.com/pytorch/executorch/pull/21417), [#21402](https://github.com/pytorch/executorch/pull/21402), [#21479](https://github.com/pytorch/executorch/pull/21479), [#21844](https://github.com/pytorch/executorch/pull/21844), [#25502](https://github.com/pytorch/executorch/pull/25502) |
| unpolar | **wysoka**: to gotowy kernel chunked dla prefillu Gated DeltaNet na CPU (kawałki po 32 tokeny, równolegle po głowach, ok. 56 KiB scratch na wątek), którego brakuje w b12110, gdzie op GDN na CPU jest szeregowy po tokenach (karta O08) |

**Problem.** Gated DeltaNet (GDN) to liniowa attention z macierzowym stanem rekurencyjnym S (K×V na głowę). Qwen3.5 ma 18 takich warstw na 24. Do marca 2026 eksport Qwen3.5 ([#17800](https://github.com/pytorch/executorch/pull/17800)) liczył rekurencję pętlą w Pythonie, token po tokenie. Wersja wyeksportowana do `.pte` miała więc dla każdego tokenu osobny łańcuch małych operacji. Pierwszy fused op ([#18088](https://github.com/pytorch/executorch/pull/18088)) cofnięto po czterech dniach: „Broke some stuff internally”. Op, który został w HEAD, zaczynał od prostej rekurencji: „This lands a straightforward per-token recurrence; later commits optimize it.” (PR #20913).

**Mechanizm.** Op `llama::gated_delta_rule` (przed [#21920](https://github.com/pytorch/executorch/pull/21920): `channelwise_gated_delta_rule`) w `extension/llm/custom_ops/op_sdpa.cpp` liczy `S_t = (I − β k kᵀ) Diag(α_t) S_{t−1} + β k vᵀ`, `o_t = S_tᵀ q`, w fp32. Wybiera ścieżkę po długości wejścia: „T == 1 is autoregressive decode (token-by-token recurrence), T != 1 is prefill (chunkwise WY kernel)”.

1. Decode, czyli rekurencja ([#21020](https://github.com/pytorch/executorch/pull/21020)). Wersja naiwna przechodziła po całej macierzy S cztery razy na token: decay, `v_pred = Sᵀk`, zapis rank-1 i odczyt wyjścia. Po zmianie są dwa przejścia. Pierwsze tylko czyta S i liczy `v_pred` z decay wliczonym w locie. Drugie w jednej pętli zapisuje wiersz `S = Diag(decay) S + k ⊗ δ` i dolicza wyjście `o += S·q`. Kolejność mnożeń pozostaje jak w wersji naiwnej („results are identical up to floating-point contraction”). Scratch na `v_pred` i `delta` pochodzi z `ctx.allocate_temp` zamiast `std::vector` na każde wywołanie.
2. Prefill, czyli forma chunked WY ([#21061](https://github.com/pytorch/executorch/pull/21061)). Tokeny dzielone są na kawałki `CHUNK_SIZE = 32`. W kawałku kernel liczy `gc = cumsum(log decay)`, `exp(gc)` i `exp(−gc)`. Potem macierz trójkątną A z `kkᵀ` i β z odwracaniem przez podstawianie w przód (UT), pseudo-klucze `w = A·(exp(gc)·k)` i pseudo-wartości `u = A·v`. Następnie `pv = u − w·S_old`, wyjście `o = (q·exp gc)·S_old + Aqk·pv`, a na końcu stan przechodzi do następnego kawałka. Postrzępiony ostatni kawałek nie ma osobnej implementacji. Pary (batch, głowa) liczy `parallel_for` z `grain_size = 1` na threadpoolu ExecuTorch. Każdy wątek dostaje rozłączny, wyrównany do 64 B fragment jednej areny `allocate_temp` („avoids false sharing between workers”).
3. Pętle w kawałku ustawione są tak, żeby najgłębsza szła po ciągłym wymiarze głowy ([#21021](https://github.com/pytorch/executorch/pull/21021)): „hand-written at::vec was tried and was slower than the compiler output, so the loops stay scalar”. Na iOS to nie wystarczyło. [#21479](https://github.com/pytorch/executorch/pull/21479): „The default implementation auto-vectorized well for Android builds, but the specific LLVM Clang 21 toolchain + compiler flags did not auto-vectorize, resulting in only scalar operations. This commit selectively forces neon vectorization for iOS”. W HEAD pomocnicze `vec_scale`, `vec_axpy` i `vec_state_update_and_output` są pod `#if defined(__APPLE__) && defined(__ARM_NEON)` i obsługują obie ścieżki.
4. Strażnik numeryczny ([#21417](https://github.com/pytorch/executorch/pull/21417)). Przy bardzo małym dodatnim decay („observed decay.min ~= 6.5e-12 at the 2nd GDN layer”) `exp(−gc)` przepełniał się do inf, a `0 * inf` dawał NaN aż do logitów. `gated_delta_rule_chunked_is_safe` przechodzi po głowach i kawałkach i kieruje do dokładnej rekurencji, gdy suma `−log(decay)` w kawałku przekracza `kMaxNegLogSum = 80.0f` (poniżej progu ok. 88,7 dla `expf`) albo gdy decay ≤ 0.
5. Qwen3.5 ma jeden decay na głowę, a nie na kanał klucza. [#21844](https://github.com/pytorch/executorch/pull/21844): „Qwen3-Next-style GatedDeltaNet produces one gate per head ..., so it had no path to the optimized kernels and fell back to a Python token-by-token recurrence.” Szablon `kScalarDecay` ustawia `decay_channel_stride = 0`, więc ten sam kod czyta jedną wartość na głowę. [#21402](https://github.com/pytorch/executorch/pull/21402) dodał różną liczbę głów zapytań i stanu.

Na innych backendach ten sam podział decode/prefill wygląda tak: na CUDA chunked FLA w Tritonie dla prefillu ([`8f928b7450df`](https://github.com/pytorch/executorch/commit/8f928b7450df728346b5d83120e3c601e6b0cd80)), osobna metoda decode z rekurencją ([`266ff2d71dfb`](https://github.com/pytorch/executorch/commit/266ff2d71dfb6fbe8b95dc1cf5848e185b4a61ee)) i jeden fused kernel decode ([`69684751e960`](https://github.com/pytorch/executorch/commit/69684751e96082dabee8edbdc87c02a94bd20ffa)). Metal ma kernel `gated_delta_rule` ([`d408a101caa4`](https://github.com/pytorch/executorch/commit/d408a101caa425b27cd8921096be792c2eaee69b)). Silnik ggml w ExecuTorch Native przekazuje op do `ggml_gated_delta_net` bez kopii: „This is how llama.cpp runs Gated DeltaNet layers, one kernel per layer and call, decode or prompt chunk.” (PR #25502).

**Efekt.** Commity i PR kernela CPU nie podają pomiarów; [#21020](https://github.com/pytorch/executorch/pull/21020) dodał tylko mikrobenchmark `bench_gated_delta_rule.py` (decode T=1, prefill T=128 i T=512, K=V=128, 1 wątek), bez wyników w opisie. Liczby z tej samej techniki na CUDA (Qwen3.5 MoE):

- PR #18667: osobne metody prefill i decode „boost the decode performance from 77.7 token/s to 88.3 token/s, while maintain the prefill performance”.
- PR #18865: jeden fused kernel decode „Replaces ~6 small AOTI-generated kernels with one, reducing GatedDeltaNet kernel time by ~62%”.

**Koszty i ograniczenia.** Forma chunked zmienia kolejność sumowania, więc wyniki różnią się od rekurencji o zaokrąglenia. Przy małym decay potrzebny jest strażnik i powrót do rekurencji (NaN z PR #21417 dotknął wszystkie trzy porównywane wyjścia: eager, exported i PTE). Kod jest skalarny z ręcznym NEON tylko dla Apple. Kompilator Androida wektoryzuje te pętle, a kompilator iOS nie, więc wynik zależy od toolchainu. Kernel jest tylko fp32. Równoległość idzie po (batch, głowa), więc przy batch 1 liczba zadań równa się liczbie głów stanu. Interpretacja z kodu HEAD (`ChunkScratch::elems`): przy skalarnym decay i K = V = 128 scratch jednego wątku to 14 464 floaty, ok. 56,5 KiB.

**Jak przenieść do innych silników.** Rekurencję liniowej attention trzeba trzymać w jednym opie z dwiema ścieżkami: rekurencją dla T = 1 i formą chunked (WY/UT) dla prefillu. Przejścia po stanie warto łączyć tak, żeby macierz S była czytana jak najmniej razy na token. Forma chunked potrzebuje strażnika zakresu `exp` z powrotem do rekurencji. Scratch na wątek lepiej wyciąć z jednej areny z wyrównaniem do linii cache. Na każdym docelowym toolchainie trzeba sprawdzić w asemblerze, czy pętle naprawdę są wektorowe.

**Przydatność dla unpolar.** Wysoka. W b12110 op `GGML_OP_GATED_DELTA_NET` liczy na CPU 18 z 24 warstw `qwen35` w każdym prefillu elementu i pytania. Według raportu llama.cpp ([raport llama.cpp, T43](ggml-org--llama.cpp.md#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)) jest to szeregowa rekurencja F32 po tokenach, równoległa tylko po głowach, bez GEMM. Kernel ExecuTorch robi to, co tamten raport wskazał jako krok 3 karty O08: wprowadza formę chunked wewnątrz opu. Obsługuje skalarny decay Qwen3.5, ma strażnik NaN i ręczny NEON na iOS. Licencja ExecuTorch to BSD-3-Clause. Interpretacja: jest zgodna z MIT/Apache-2.0, ale wymaga zachowania noty copyright, a D14 wymienia wprost tylko llama.cpp i basal, więc przed portem właściciel musi to potwierdzić. Dodatkowa pamięć: ok. 56,5 KiB na wątek (4 wątki to poniżej 0,25 MB), co mieści się w marginesie 11,1 MB. Kroki:

1. Na iPhone Air zmierzyć udział `GATED_DELTA_NET` w czasie prefillu elementu 256 i 960 tokenów (profil per op w b12110).
2. Przenieść ścieżkę T > 1 (`gated_delta_rule_chunked<kScalarDecay=true>`, strażnik `kMaxNegLogSum`, pomocnicze funkcje NEON) do `ggml_compute_forward_gated_delta_net_f32` jako łatkę na llama.cpp (karta O12). Uwzględnić układ stanu ggml (stan w transpozycji, value-major) i podział pracy na wątki ggml zamiast `parallel_for`.
3. Sprawdzić w asemblerze slice'a iOS, czy pętle mają wektorowe FMA.
4. Zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego b12110. Forma chunked zmienia zaokrąglenia, więc kryterium 0,01 jest tu warunkiem przyjęcia.

### T10. Wątki tylko na rdzeniach wydajnościowych

![T10: Wątki tylko na rdzeniach wydajnościowych](pytorch--executorch/t10.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`e65358c02498`](https://github.com/pytorch/executorch/commit/e65358c024986d62d7d59dba2f66a2a3181d9010) liczenie rdzeni wydajnościowych przez cpuinfo, [`86b9ff7b8bf3`](https://github.com/pytorch/executorch/commit/86b9ff7b8bf38a8c9c8feb71608e4eea2672bbe1) API do zmiany liczby wątków puli, [`391c498e9c15`](https://github.com/pytorch/executorch/commit/391c498e9c15ef7a3c15657fc6da87eb75c3a96a) runner llama na rdzeniach wydajnościowych, [`d0a434f23332`](https://github.com/pytorch/executorch/commit/d0a434f2333277c69b895bda8ab5124b4d7f9d7a) flaga `--threads` z tą wartością domyślną, [`27330f20c3db`](https://github.com/pytorch/executorch/commit/27330f20c3db60f19f310d557e6dff18725c343e) połowa rdzeni domyślnie w JNI, [`4b150298048d`](https://github.com/pytorch/executorch/commit/4b150298048d697f217942b3b612b1120b33538a) wykrywanie rdzeni na Apple przez `sysctl`, [`72d50b2fc005`](https://github.com/pytorch/executorch/commit/72d50b2fc0059ec2887915cec99a529ff24ef88f) domyślny rozmiar puli = rdzenie wydajnościowe, [`750cba7321e6`](https://github.com/pytorch/executorch/commit/750cba7321e6f21bb85819d27241e40aff4bf461) revert, [`1da530df8539`](https://github.com/pytorch/executorch/commit/1da530df8539611b0ff23013e6bc5b78c69dfc52) poprawka symboli pthreadpool na Apple, [`a26412e7f0af`](https://github.com/pytorch/executorch/commit/a26412e7f0af3b11e93baa69d466a227519567b4) ponowne wprowadzenie, [`e68a824ca116`](https://github.com/pytorch/executorch/commit/e68a824ca11632086ee8f1caaa788de751c7deaf) pula ograniczona do dozwolonych CPU na Linuksie |
| PR | [#2350](https://github.com/pytorch/executorch/pull/2350), [#2351](https://github.com/pytorch/executorch/pull/2351), [#2352](https://github.com/pytorch/executorch/pull/2352), brak numeru PR dla `d0a434f23332`, [#6042](https://github.com/pytorch/executorch/pull/6042), [#11268](https://github.com/pytorch/executorch/pull/11268), [#14090](https://github.com/pytorch/executorch/pull/14090), [#14307](https://github.com/pytorch/executorch/pull/14307), [#14838](https://github.com/pytorch/executorch/pull/14838), [#14842](https://github.com/pytorch/executorch/pull/14842), [#24395](https://github.com/pytorch/executorch/pull/24395) |
| unpolar | **wysoka**: unpolar ustawia na sztywno 4 wątki, a ExecuTorch mierzy na telefonach z rdzeniami wydajnościowymi i energooszczędnymi 2–4× zysku z wątków tylko na rdzeniach wydajnościowych (iPhone 15 Pro); to zmiana konfiguracji karty O05 |

**Problem.** Telefony i komputery Apple mają dwa rodzaje rdzeni: wydajnościowe (P) i energooszczędne (E). Pula wątków z jednym wątkiem na rdzeń dzieli pracę operatora równo. Operator kończy się dopiero wtedy, gdy skończy najwolniejszy wątek, więc rdzenie P czekają na rdzenie E. [#2352](https://github.com/pytorch/executorch/pull/2352): „When using all cores, slower ones are dragging the performance down by blocking large cores.” `parallel_for` w ExecuTorch dzieli zakres statycznie, po jednym kawałku na wątek, bez kradzieży pracy, więc jeden wolny wątek wstrzymuje cały op (zob. [T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)).

**Mechanizm.**

1. 2024: `cpuinfo_utils` ([#2350](https://github.com/pytorch/executorch/pull/2350)) liczy rdzenie wydajnościowe. Runner llama ustawia na nie liczbę wątków ([#2352](https://github.com/pytorch/executorch/pull/2352)) przez prywatne API zmiany rozmiaru puli ([#2351](https://github.com/pytorch/executorch/pull/2351)). Warstwa JNI na Androidzie bierze połowę rdzeni ([#6042](https://github.com/pytorch/executorch/pull/6042)), dopóki wykrywanie nie będzie dokładniejsze.
2. 2025: [#11268](https://github.com/pytorch/executorch/pull/11268) dodaje ścieżkę Apple („should actually work for ios as well. ... Validated on iphone 14 pro”). [#14090](https://github.com/pytorch/executorch/pull/14090) czyni rdzenie wydajnościowe domyślnym rozmiarem puli (`EXECUTORCH_THREADPOOL_USE_PERFORMANCE_CORES`; stare zachowanie zostaje jako `EXECUTORCH_THREADPOOL_USE_ALL_LOGICAL_CORES`). Revert [#14307](https://github.com/pytorch/executorch/pull/14307) („Seeing crashes in macos unittest job”) wynikał z dwóch kopii pthreadpool w jednym procesie. Symbole jednej z nich toolchain Apple oznaczał jako weak, co naprawił [#14838](https://github.com/pytorch/executorch/pull/14838) (widoczność hidden). Potem zmiana wróciła w [#14842](https://github.com/pytorch/executorch/pull/14842).
3. HEAD, `extension/threadpool/cpuinfo_utils.cpp`: na Apple arm64 `sysctlbyname("hw.perflevel0.physicalcpu")` (kod skopiowany z `ATen/ParallelCommon.cpp`). Na Linuksie/Androidzie z ARM liczba rdzeni minus rdzenie z listy mikroarchitektur energooszczędnych cpuinfo (Cortex-A53, A55, A510, A520, rdzenie E Apple). Na Linuksie (poza Androidem) pula jest jeszcze przycinana do maski affinity ([#24395](https://github.com/pytorch/executorch/pull/24395): wcześniej pod `taskset -c 0-3` pula miała „168” wątków zamiast 4, a mały model XNNPACK był „1.4x slower”).

**Efekt.**

- PR #14090 (modele CV na XNNPACK): „From testing with CV models on ~10 representative devices across the performance spectrum, this gives anywhere from parity with the existing perf to up to a 13x speedup (measured on Pixel 6). Many common devices (S20, S22, iPhone 15 Pro) show a 2-4x speedup.”
- PR #14090, M1 Pro: „Measuring MobileNet V3 (exported from examples) on XNNPACK, time to run 100 iterations drops from ~450ms to ~230ms”.
- PR #14842: „I measured 4x speedup on M1 with MobileNet V3 + XNNPACK”.
- [`27330f20c3db`](https://github.com/pytorch/executorch/commit/27330f20c3db60f19f310d557e6dff18725c343e) (Android): „In extreme cases, using all cores can be 10x slower than using cores/2.”

**Koszty i ograniczenia.** Mniej wątków oznacza niższy sufit równoległości dla dużych GEMM, jeśli rdzenie E naprawdę dokładałyby pracy. Pomiary dotyczą modeli CV, nie LLM. Heurystyka zależy od tego, czy cpuinfo zna mikroarchitekturę. Rozmiar puli trzeba ustawić przed załadowaniem metody, bo XNNPACK zapamiętuje pulę przy `init`.

**Jak przenieść do innych silników.** Domyślną liczbą wątków powinna być liczba rdzeni wydajnościowych, nie wszystkich rdzeni. Na Apple daje ją `hw.perflevel0.physicalcpu`, na Linuksie z ARM lista mikroarchitektur, a na serwerach maska affinity. Dotyczy to szczególnie silników ze statycznym podziałem pracy i barierą po każdym operatorze.

**Przydatność dla unpolar.** Wysoka. `BasalRuntime` ustawia na sztywno 4 wątki (D30 §30.3-30.4). Interpretacja: A19 w iPhone Air ma według danych Apple 2 rdzenie wydajnościowe i 4 energooszczędne, więc co najmniej 2 z 4 wątków pracują na rdzeniach E. Profil unpolar tego nie podaje, więc trzeba to sprawdzić tym samym `sysctl`. Pula ggml ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu), [raport llama.cpp, T17](ggml-org--llama.cpp.md#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)) dzieli `MUL_MAT` na kafelki pobierane atomowo, co łagodzi problem w mnożeniach, ale nie w barierach między operatorami ani w opie GDN dzielonym po głowach. ExecuTorch mierzy na iPhone 15 Pro 2–4× przy przejściu ze wszystkich rdzeni na rdzenie wydajnościowe (modele CV, inny silnik). unpolar przeszedłby z 4 wątków na liczbę rdzeni P, więc zysk może być inny. Ma to też wpływ na energię i temperaturę (M27e: `thermalState` `serious` po 1 890 s pętli). Kroki karty O05:

1. Odczytać w handlerze rozszerzenia `sysctlbyname("hw.perflevel0.physicalcpu")` na iPhone Air, iPadzie i Macu i zalogować wynik.
2. Zbudować warianty `BasalRuntime` z `n_threads` = 2, 3 i 4 (oraz `n_threads_batch` tak samo).
3. Zmierzyć trzy świeże procesy na element 256 i 960 tokenów: ms na element (p50 i p95), pik `phys_footprint` (bez zmian, bo bufory nie zależą od wątków) i odczyty w granicy 0,01 (liczba wątków nie powinna ich zmieniać).
4. Zmierzyć pętlę ciągłą z M27e (punkty baterii na godzinę i czas do `thermalState` `fair` i `serious`), bo mniej rdzeni pod obciążeniem może zmienić zachowanie termiczne.

### T11. Wspólny threadpool i parallel_for w kernelach CPU

![T11: Wspólny threadpool i parallel_for w kernelach CPU](pytorch--executorch/t11.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`566209d6ecd4`](https://github.com/pytorch/executorch/commit/566209d6ecd4ad6038935cd7a073e573dcea2ecb) wprowadzenie `parallel_for`, [`923f2d5ed9d8`](https://github.com/pytorch/executorch/commit/923f2d5ed9d8deb0b1a0332099171f896de00c41) condvar zamiast GCD na Apple, [`c183ef05fa07`](https://github.com/pytorch/executorch/commit/c183ef05fa07935c29f87f2cf485a225220884de) równoległy `op_where`, [`1bd72607081d`](https://github.com/pytorch/executorch/commit/1bd72607081ddc1e0f42eeb14b02b640395a598c) `FunctionRef` zamiast `std::function`, [`a69956cbee42`](https://github.com/pytorch/executorch/commit/a69956cbee424e8f4b0eedd49ce7f842f90e12e9) `FunctionRef` w `ThreadPool::run`, [`78a73d4a6acb`](https://github.com/pytorch/executorch/commit/78a73d4a6acb74ce50c99b60daff1d7f25ae4e68) równoległy `slice_copy`, [`1227757b61d0`](https://github.com/pytorch/executorch/commit/1227757b61d0646a5c0c9c8d45afa717b7710cf4) revert aktualizacji pthreadpool, [`e37af234c8b0`](https://github.com/pytorch/executorch/commit/e37af234c8b0cc9bafc9cef73cd48bf55942e517) poprawka zagnieżdżonego `parallel_for`, [`e34f8cf592e3`](https://github.com/pytorch/executorch/commit/e34f8cf592e324cd8974ac6d569af75a82ec5258) pula w `shared_ptr` trzymana przez XNNPACK, [`f08dfa2e3ff8`](https://github.com/pytorch/executorch/commit/f08dfa2e3ff853acb08b4755192dadcc343da829) równoległy `embedding_bag`, [`651c720750a9`](https://github.com/pytorch/executorch/commit/651c720750a91ef8cc17596c86b7a3ff234b84c0) równoległy LayerNorm |
| PR | [#2173](https://github.com/pytorch/executorch/pull/2173), [#2839](https://github.com/pytorch/executorch/pull/2839), [#9059](https://github.com/pytorch/executorch/pull/9059), [#10442](https://github.com/pytorch/executorch/pull/10442), [#15265](https://github.com/pytorch/executorch/pull/15265), [#16125](https://github.com/pytorch/executorch/pull/16125), [#20521](https://github.com/pytorch/executorch/pull/20521), [#22663](https://github.com/pytorch/executorch/pull/22663), [#24770](https://github.com/pytorch/executorch/pull/24770), [#24851](https://github.com/pytorch/executorch/pull/24851), [#25945](https://github.com/pytorch/executorch/pull/25945) |
| unpolar | **częściowa**: ggml ma już własną pulę dla operacji grafu; z ExecuTorch przenosi się zasada jednej puli dla całej pracy CPU, a w buildzie iOS dekwantyzacja backendu BLAS tworzy przy każdym mnożeniu 3 wątki `std::async` |

**Problem.** Kernele CPU poza delegatem (operacje portable i optimized, custom ops LLM) liczyły na jednym rdzeniu, podczas gdy XNNPACK miał własną pulę wątków (pthreadpool). Dwie pule naraz to nadsubskrypcja (więcej aktywnych wątków niż rdzeni), a jedna pula wymaga wspólnego interfejsu i taniego wywołania.

**Mechanizm.**

1. [#2173](https://github.com/pytorch/executorch/pull/2173) dodał `parallel_for(begin, end, grain_size, f)` na puli ExecuTorch („Use the ET threadpool (with underlying pthreadpool) to provide `parallel_for` functionality”). W HEAD (`extension/threadpool/thread_parallel.cpp`) zakres krótszy niż `grain_size` to jedno zadanie. Dłuższy dostaje `chunk = max(grain_size, ceil(zakres / liczba_wątków))`, czyli w praktyce jeden kawałek na wątek. `ThreadPool::run` woła blokujące `pthreadpool_parallelize_1d` pod mutexem. Każde zadanie zapisuje swój numer w `thread_local thread_num_`, żeby kernel mógł indeksować scratch per wątek. `GRAIN_SIZE = 32768` („Match GRAIN_SIZE from PyTorch core”) leży w `runtime/kernel/thread_parallel_interface.h`. Bez `ET_USE_THREADPOOL` ten sam interfejs jest zwykłą pętlą.
2. Wdrożenie: `optimized_portable_kernels` ([#8987](https://github.com/pytorch/executorch/pull/8987)) kompiluje źródła portable z pulą. Redukcje dzielą wyjścia, nie redukowany wymiar (`parallel_for_each_reduce_over_dim_output_index`, grain `max(1, GRAIN_SIZE / reduction_size)`). Operacje elementwise ([#9243](https://github.com/pytorch/executorch/pull/9243)) to jedno `parallel_for(0, out.numel(), GRAIN_SIZE, ...)`. LayerNorm ([#25945](https://github.com/pytorch/executorch/pull/25945)) liczy szeregowo do 32 768 elementów albo jeden wiersz, a powyżej w zadaniach po ok. 8 192 elementy zaokrąglonych do całych wierszy. Każde zadanie liczy całe wyjścia, więc wynik nie zależy od liczby wątków.
3. Jedna pula: [#11194](https://github.com/pytorch/executorch/pull/11194) dał pakietom Apple wspólny framework puli dla XNNPACK i kerneli, a [#24770](https://github.com/pytorch/executorch/pull/24770) trzyma pthreadpool w `std::shared_ptr` (`get_shared_pthreadpool()`), który executor XNNPACK przekazuje do `xnn_create_runtime_v4`. Delegat, custom ops (SDPA, Gated DeltaNet z [T9](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill)) i kernele używają tych samych wątków. Liczbę wątków ustala [T10](#t10-wątki-tylko-na-rdzeniach-wydajnościowych).
4. Narzut wywołania: na Apple pthreadpool budzi wątki przez condvar zamiast GCD ([#2839](https://github.com/pytorch/executorch/pull/2839): „My local M1 runs reveal that GCG was not great as a threadpool”). `runtime::FunctionRef` zastąpił `std::function` w `parallel_for` ([#10442](https://github.com/pytorch/executorch/pull/10442)) i w `ThreadPool::run` ([#15265](https://github.com/pytorch/executorch/pull/15265): „Profiling showed that we were doing heap allocations on each parallel_for invocation”). Zagnieżdżone wywołanie liczy się od [#22663](https://github.com/pytorch/executorch/pull/22663) w bieżącym wątku.

**Efekt.**

- PR #9059 (model wewnętrzny, sprzęt niepodany): „Internal model got a 5.7% latency improvement (313.8 ms before, 296.0 ms after).”
- PR #16125, bez liczb po zmianie: „When doing large prefills in LLMs, slice_copy takes about 5-10% time. Mainly coming from slicing in the rope implementation.”
- PR #25945 (AMD EPYC Genoa, 8 rdzeni fizycznych, 16 wątków): „FP32 | 1,024 × 256 | 328.4 → 331.1 | 328.4 → 39.7 | 8.28×”; SmolVLA: „median full-policy action-chunk time fell from 1548.7 to 1426.4 ms (7.9%)”, „Both builds produced bit-identical actions.”
- PR #24851 (FP32 sum, tabela 4096 × 128, 256 worków po 32 indeksy; zysk 1 wątku wobec portable | skalowanie 1 → 4 wątki): „iPhone 17 | 5.90× | 1.58×”, „Mac · Apple Silicon | 4.14× | 2.35×”.
- PR #10442 (Mac, rozmiar binarki): „`__TEXT` size improvement is 835584 bytes, or 15%.”

**Koszty i ograniczenia.** Jeden kawałek na wątek nie zostawia pracy do przerzucenia, więc wolny rdzeń zatrzymuje całą operację. `run` trzyma mutex, więc dwie metody na różnych wątkach czekają na jedną pulę. Tensory poniżej 32 768 elementów (np. wektor 1 024 wartości w decode) i redukcje do jednej liczby zostają szeregowe. Aktualizację pthreadpool cofnięto w [#20521](https://github.com/pytorch/executorch/pull/20521) („suspected to have regressed performance on wearable PLLM/FLLM”). Liczbę wątków trzeba ustawić przed załadowaniem metody.

**Jak przenieść do innych silników.** Jedna pula na proces dla całej pracy CPU: GEMM delegata, custom ops i drobnych kerneli. Podział po wyjściach daje wynik niezależny od liczby wątków. Minimalny rozmiar zadania chroni małe operacje przed budzeniem puli. Wywołanie nie powinno alokować na stercie, a wywołanie zagnieżdżone powinno liczyć się w bieżącym wątku.

**Przydatność dla unpolar.** Częściowa. Pula ggml już dzieli każdy węzeł grafu na 4 wątki, a trwałą pulę i pauzę opisuje raport llama.cpp (karta O05). Interpretacja: zasada „jedna pula, zero nadsubskrypcji” nie jest spełniona w samym backendzie BLAS. W b12110 `ggml_backend_blas_mul_mat` w buildzie bez OpenMP dzieli dekwantyzację Q8_0 → F32 przez `std::async(std::launch::async, ...)`. Przy 4 wątkach to 3 nowe wątki na każde mnożenie, obok puli ggml i wątków Accelerate. Próg `GRAIN_SIZE` niewiele by tu zmienił: ubatch 64 × 1 024 = 65 536 elementów, więc i w ExecuTorch operacje elementwise prefillu szłyby równolegle. Interpretacja: wynik z iPhone 17 (1,58× na 4 wątkach dla operacji ograniczonej pamięcią, PR #24851) to realny pułap skalowania takich operacji. Kroki:

1. Karta O12: w kopii llama.cpp zastąpić pętlę `std::async` w `ggml_backend_blas_mul_mat` stałym zestawem wątków tworzonym raz w `ggml_backend_blas_context` i usypianym na condvar. Arytmetyka dekwantyzacji się nie zmienia.
2. Karta O05: zmierzyć na iPhone Air trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty (oczekiwane identyczne, czyli w granicy 0,01). Porównać z wariantem z samą trwałą pulą ggml (`llama_attach_threadpool`).

### T12. Wagi w osobnych segmentach i zwalnianie surowych wag po packingu

![T12: Wagi w osobnych segmentach i zwalnianie surowych wag po packingu](pytorch--executorch/t12.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`d707966baa8f`](https://github.com/pytorch/executorch/commit/d707966baa8fd15bf5a85b8c602d39ede96bdda1) `constant_segment` w schemacie .pte, [`842acfce594d`](https://github.com/pytorch/executorch/commit/842acfce594dc203bc140f4ca12333b4c8aa31d1) revert segmentu domyślnie, [`1711bbcadc1d`](https://github.com/pytorch/executorch/commit/1711bbcadc1d90555a86c251ea82445689c1f7fd) ponowne wprowadzenie z wyrównaniem, [`75aa0b45c4ff`](https://github.com/pytorch/executorch/commit/75aa0b45c4ff48537496872e3228da9438961131) mmap przy stronach 16 KB na iOS, [`cc1154167b23`](https://github.com/pytorch/executorch/commit/cc1154167b23fa221a33f79e09a1a9629f9ef722) bloby delegatów w segmentach, [`149bba5a2805`](https://github.com/pytorch/executorch/commit/149bba5a2805de817e3c226e020d83aaa76406f0) backend CPU zwalnia stałe potrzebne tylko do packingu |
| PR | [#1305](https://github.com/pytorch/executorch/pull/1305), [#1667](https://github.com/pytorch/executorch/pull/1667), [#1965](https://github.com/pytorch/executorch/pull/1965), [#1975](https://github.com/pytorch/executorch/pull/1975), [#3405](https://github.com/pytorch/executorch/pull/3405), [#24235](https://github.com/pytorch/executorch/pull/24235) |
| unpolar | **brak**: unpolar mapuje GGUF (1,0 MB „mapped weights” w ledgerze) i nie pakuje wag (`use_extra_bufts = false`), więc nie ma drugiej kopii wag do zwolnienia |

**Problem.** Danych wewnątrz flatbuffera nie da się zwolnić ani wyrównać do strony. Delegat, który pakuje wagi do własnego układu (packing), trzymałby wtedy dwie kopie: surową z programu i spakowaną.

**Mechanizm.**

1. Plik .pte to flatbuffer plus wyrównane segmenty: segment stałych ([#1305](https://github.com/pytorch/executorch/pull/1305)) i bloby delegatów (`extract_delegate_segments=True` od [#3405](https://github.com/pytorch/executorch/pull/3405)). Domyślny segment stałych wycofano dwa razy (#1538, [#1667](https://github.com/pytorch/executorch/pull/1667): „This change causes ios_test.sh to fail”), a wszedł w [#1965](https://github.com/pytorch/executorch/pull/1965) z opcją wyrównania („Ios uses 0x4000 alignment”). [#1975](https://github.com/pytorch/executorch/pull/1975) pozwala mapować segmenty wyrównane do 4096 B na iOS, „which use 16384-byte OS pages”.
2. W HEAD `Program::load` wczytuje segment stałych jako jeden `FreeableBuffer`. Delegat XNNPACK (`XNNCompiler.cpp::compileModel`) zostawia tylko bufory stałych opów, które nie pakują (nachylenia PReLU), a resztę zwalnia (`Free()`) po `xnn_create_runtime_v4`; potem zwalnia też blob. Zasada z #8599: „The NamedDataMap should not persist data, as most cases (eg. delegate) will want it to be freed”.
3. Natywny backend CPU ([#24235](https://github.com/pytorch/executorch/pull/24235)) oznacza stałe czytane tylko przez spakowany linear XNNPACK jako `preparation_only`, zwalnia je po `prepare()` i raportuje `released_constant_bytes`.

**Efekt.**

- PR #3405 (bez liczb): „this reduces peak memory consumption as a result. the con is that this leads to an increased program size due to internal padding”.
- Piku pamięci na urządzeniu commity nie mierzą; PR #1544 mierzy tylko eksport (pamięć eksportu modelu 1 GB „16523.1796875 MB” → „9026.05859375 MB”).

**Koszty i ograniczenia.** Wyrównanie powiększa małe pliki (#4994 obniżył domyślne z 4096 do 128 B). Z `FileDataLoader` cały segment stałych ląduje w pamięci anonimowej na czas życia programu ([T13](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise)). Zwolnić można tylko to, co delegat skopiował albo spakował.

**Jak przenieść do innych silników.** Wagi trzymać poza metadanymi, w segmentach wyrównanych do strony systemu (16 KB na iOS), ładowanych jako osobno zwalniane bufory. Po packingu zwolnić źródło.

**Przydatność dla unpolar.** Brak. GGUF trzyma dane tensorów w wyrównanym bloku poza metadanymi, a llama.cpp mapuje plik w całości ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). Czyste strony pliku nie liczą się do `phys_footprint`, a repacking jest wykluczony (PERF-08), więc nie ma czego zwalniać. Jedyna pełna kopia wagi w unpolar to przejściowy bufor F32 backendu BLAS (26,9 MB, [T29](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot)), a tej techniki on nie dotyczy. Gdyby reguła o repackingu się zmieniła, lekcją jest para: zwolnić źródło i trzymać spakowane wagi w pliku mapowanym ([T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)).

### T13. Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE

![T13: Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE](pytorch--executorch/t13.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`75aa0b45c4ff`](https://github.com/pytorch/executorch/commit/75aa0b45c4ff48537496872e3228da9438961131) mmap segmentów niewyrównanych do strony 16 KB na iOS, [`8740c6932ce8`](https://github.com/pytorch/executorch/commit/8740c6932ce86cb7a5298245f2b558d90f0e1adf) runner na iOS: `FileDataLoader` zamiast mmap z mlock, [`023ab35e8209`](https://github.com/pytorch/executorch/commit/023ab35e8209667204ec9a3d0536e8085254ca36) `LoadMode::Mmap` bez mlock, [`ccd684f82e9f`](https://github.com/pytorch/executorch/commit/ccd684f82e9f7484ef9d94e3253708fb65946d56) `pread()` w `FileDataLoader`, [`aa73a55a9fed`](https://github.com/pytorch/executorch/commit/aa73a55a9fed2ae14a2815267e695877c31f81a4) domyślny tryb File w `Module`, [`5ca987677d5b`](https://github.com/pytorch/executorch/commit/5ca987677d5ba38429c6fc7567519be58310e9b3) `MAP_SHARED` zamiast `MAP_PRIVATE`, [`18e42406559f`](https://github.com/pytorch/executorch/commit/18e42406559fb0bb5f06cb761f49498ea0863a6e) `load_into` dla mmap, [`d5fe5faadb8a`](https://github.com/pytorch/executorch/commit/d5fe5faadb8a46375d925b18827493cd65ec84ce) revert, [`40e33551cefe`](https://github.com/pytorch/executorch/commit/40e33551cefea9a0dd4b2458eb7f95ecd0846284) ponowne wprowadzenie, [`b7ca1a4526a4`](https://github.com/pytorch/executorch/commit/b7ca1a4526a45f01c974e95238b1ce0034a49db3) `MADV_WILLNEED` na blobie wag w backendzie Metal, [`24d1337bef0c`](https://github.com/pytorch/executorch/commit/24d1337bef0cb6d00faccf00b6a4c3786baf9ecf) LLM na Androidzie: mmap bez mlock, [`87b667b47bca`](https://github.com/pytorch/executorch/commit/87b667b47bca92544f957731878c72ee2cbecade) tryb `MmapUseMadvise`, [`1c9c115d4433`](https://github.com/pytorch/executorch/commit/1c9c115d44331a95b10624e3d8ddeabede385bf4) `fcntl(F_RDADVISE)` na Apple, [`66534dba3920`](https://github.com/pytorch/executorch/commit/66534dba3920d38c2e5af347b1085757fb7a368b) poprawki mlock i munmap |
| PR | [#1975](https://github.com/pytorch/executorch/pull/1975), [#4032](https://github.com/pytorch/executorch/pull/4032), [#4712](https://github.com/pytorch/executorch/pull/4712), [#4760](https://github.com/pytorch/executorch/pull/4760), [#10827](https://github.com/pytorch/executorch/pull/10827), [#11733](https://github.com/pytorch/executorch/pull/11733), [#11654](https://github.com/pytorch/executorch/pull/11654), [#11928](https://github.com/pytorch/executorch/pull/11928), [#18236](https://github.com/pytorch/executorch/pull/18236), [#18398](https://github.com/pytorch/executorch/pull/18398), [#19586](https://github.com/pytorch/executorch/pull/19586), [#19587](https://github.com/pytorch/executorch/pull/19587), [#25413](https://github.com/pytorch/executorch/pull/25413) |
| unpolar | **częściowa**: unpolar już mapuje wagi (`load_mode = MMAP`, bez mlock), a b12110 na Apple robi `posix_madvise(WILLNEED)`; z ExecuTorch zostaje do zmierzenia tylko `F_RDADVISE` dla pierwszego elementu świeżego procesu (karta O13) |

**Problem.** Plik `.pte` (albo `.ptd` z wagami) trzeba udostępnić runtime'owi. Są trzy sposoby i każdy płaci inaczej. Odczyt do bufora (`FileDataLoader`) jest szybki przy czytaniu sekwencyjnym, ale tworzy brudną pamięć anonimową, którą iOS wlicza do `phys_footprint`. `mmap` daje czyste strony powiązane z plikiem, ale każda pierwsza strona to błąd strony (page fault), czyli przerwanie i odczyt na żądanie. `mlock` przypina strony w RAM: ładowanie jest wolne, pamięć zajęta, a na Androidzie 14 i 15 oraz przy dużych plikach wywołanie zawodzi.

**Mechanizm.** HEAD `Module::LoadMode`: `File`, `Mmap`, `MmapUseMlock`, `MmapUseMlockIgnoreErrors`, `MmapUseMadvise`.

1. `MmapDataLoader` mapuje strony obejmujące dowolny offset. [#1975](https://github.com/pytorch/executorch/pull/1975) dodał to, żeby segmenty wyrównane do 4096 B działały na iOS ze stronami 16 384 B. [#11733](https://github.com/pytorch/executorch/pull/11733) zmienił mapowanie na `MAP_SHARED` („to allow sharing memory between processing”).
2. `FileDataLoader` czyta segmenty przez `pread()` ([#4760](https://github.com/pytorch/executorch/pull/4760): „Allow reading from multiple threads simultaneously.”).
3. `MmapUseMadvise` ([#19586](https://github.com/pytorch/executorch/pull/19586)) wywołuje po zmapowaniu `madvise(MADV_WILLNEED)` i `madvise(MADV_SEQUENTIAL)` zamiast `mlock`: „prefetch pages eagerly and optimize for sequential reads, without pinning them in RAM”.
4. Na Apple ten tryb dodatkowo woła `fcntl(fd, F_RDADVISE, {ra_offset = 0, ra_count = rozmiar pliku})` ([#19587](https://github.com/pytorch/executorch/pull/19587)). Komentarz w kodzie: „This is more aggressive than madvise for cold starts: it brings pages into the unified buffer cache so first-touch faults are serviced from RAM instead of storage.”
5. Backend Metal przed kopiowaniem wag do buforów GPU wywołuje `madvise(MADV_WILLNEED)` na blobie wag ([#18236](https://github.com/pytorch/executorch/pull/18236)).

Domyślne ustawienia zmieniały się kilka razy, zależnie od produktu. Runner llama na iOS w 2024 r. przeszedł na `FileDataLoader` ([#4032](https://github.com/pytorch/executorch/pull/4032)). `Module` domyślnie używa `File` ([#10827](https://github.com/pytorch/executorch/pull/10827): „mlock will fail above a certain PTE size and may require elevated permissions”). Pomocnik runnera LLM używa `MmapUseMlockIgnoreErrors` ([#17613](https://github.com/pytorch/executorch/pull/17613)), a aplikacje LLM na Androidzie samego mmap ([#18398](https://github.com/pytorch/executorch/pull/18398)).

**Efekt.**

- `8740c6932ce8` (komentarz w kodzie): „we observed ~2x loading performance increase on iPhone 15 and a ~5% improvement on Galaxy S22 by switching to FileDataLoader instead of MmapDataLoader + UseMlockIgnoreErrors.” W opisie: „mmap is not recommended for large sequential workloads -- you have to take a bunch of page faults.”
- PR #18236 (backend Metal, model Voxtral int4): „Weight loading via update_constants_from_blob was achieving only 0.3-0.4 GB/s (vs 8 GB/s hardware capability) because memcpy from mmap'd pages triggers synchronous page faults — each 16K page traps into the kernel”; „Metal init time: ~25s -> ~9s (2.7x faster) on int4 Voxtral model.”
- PR #19586 i #19587: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Zysk z `FileDataLoader` to tylko szybkość ładowania. W zamian wagi stają się brudną pamięcią anonimową, chyba że delegat zwolni je po spakowaniu ([T12](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu)). `WILLNEED` i `F_RDADVISE` czytają cały plik przy starcie, także strony, których pierwsze wywołanie nie potrzebuje, i zużywają page cache systemu. `mlock` ma limity rozmiaru i uprawnień, a [#25413](https://github.com/pytorch/executorch/pull/25413) poprawił jeszcze przypadek, w którym ostatnia strona niewyrównanego segmentu zostawała nieprzypięta. Domyślne tryby różnią się między iOS, Androidem, `Module` i runnerem LLM, więc ten sam model ładuje się różnie w różnych aplikacjach.

**Jak przenieść do innych silników.** Wagi warto mapować i używać w miejscu, jeśli limit pamięci procesu liczy tylko brudne strony. Dla zimnego startu trzeba osobno zmierzyć podpowiedzi dla jądra: `madvise(WILLNEED)` na mapowaniu oraz na Apple `F_RDADVISE` na deskryptorze pliku. Kopiowanie z mmap do własnych buforów (jak w backendzie Metal) jest najgorszym przypadkiem: każda strona daje synchroniczny błąd strony w `memcpy`, i tam prefetch daje największy zysk.

**Przydatność dla unpolar.** Częściowa. unpolar już ma to, co najważniejsze: b12110 mapuje cały GGUF przez `MAP_SHARED`, wagi wskazują w głąb mapowania (w ledgerze „mapped weights 1,0 MB”), a mlock jest wykluczony. Według raportu llama.cpp ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)) b12110 na Apple robi już `posix_madvise(..., POSIX_MADV_WILLNEED)`. Z ExecuTorch zostaje jeden nowy element: `F_RDADVISE` na deskryptorze pliku. Według komentarza w kodzie wczytuje on strony do unified buffer cache, zanim prefill ich dotknie. Liczby z backendu Metal (25 s → 9 s) dotyczą kopiowania wag do GPU, czego CPU w unpolar nie robi, więc nie przenoszą się wprost. Kroki karty O13:

1. W `BasalRuntime` przed `llama_model_load_from_file` otworzyć plik GGUF i wywołać `fcntl(fd, F_RDADVISE, ...)` na cały plik (575 MB `pico-t`). Zrobić to jako wariant za flagą.
2. Zmierzyć pierwszy element świeżego procesu (M27i: 1 339 ms) w trzech świeżych procesach, z zimnym i ciepłym page cache: ms do wyniku pierwszego elementu, pik `phys_footprint` (czyste strony nie powinny się w nim pojawić) i odczyty w granicy 0,01 (powinny być identyczne).
3. Sprawdzić, czy czytanie całego pliku przy starcie nie pogarsza energii w pętli z M27e.

### T14. Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint

![T14: Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint](pytorch--executorch/t14.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`23fe285c1b83`](https://github.com/pytorch/executorch/commit/23fe285c1b830e582e44ea85abdb96270883788a) `XNNWeightsCache` z danymi z NamedDataMap, [`4ecfc621a7c9`](https://github.com/pytorch/executorch/commit/4ecfc621a7c9a649aca00197616508c829bace11) klucz sha256 zamiast nazwy, [`785d29808860`](https://github.com/pytorch/executorch/commit/785d29808860e1fe65d0b9f207330f6914967133) włączenie w presetach iOS i Androida, [`742164662ae4`](https://github.com/pytorch/executorch/commit/742164662ae4f279c44412900e0dabfe0b95e5e3) poprawka wyrównania, [`1b7008bdfa1c`](https://github.com/pytorch/executorch/commit/1b7008bdfa1c6cebd2ab574b9588c2277504e61d) spakowane wagi w pliku `MAP_SHARED`, [`0378fc4a46e2`](https://github.com/pytorch/executorch/commit/0378fc4a46e24d7be322eac034ab5ba3e2b02452) ponowne użycie pliku przy kolejnym ładowaniu, [`0632135842ce`](https://github.com/pytorch/executorch/commit/0632135842cef160d1686613586f963d68303c3d) unieważnianie po aktualizacji XNNPACK, [`71cbe9fd8e69`](https://github.com/pytorch/executorch/commit/71cbe9fd8e69a9db5838fbbed9e2178f49986e31) `MS_SYNC` przeciw kompresorowi iOS, [`be9b80c6b471`](https://github.com/pytorch/executorch/commit/be9b80c6b4715eda3b229211d6565ccbc84dfd29) plik nie rośnie przy przeładowaniu, [`9939f2b8981a`](https://github.com/pytorch/executorch/commit/9939f2b8981acc7c425f75f668858bddcb002515) bez zerowania alokacji, [`3fd80c74df5f`](https://github.com/pytorch/executorch/commit/3fd80c74df5fe7ea5ddc465be0c93532ce180c27) poprawka use-after-free, [`3ad3e2271152`](https://github.com/pytorch/executorch/commit/3ad3e227115286d8489a173d5f9ce1d82c608645) poprawka dla wag konwertowanych do fp32 |
| PR | [#9294](https://github.com/pytorch/executorch/pull/9294), [#9413](https://github.com/pytorch/executorch/pull/9413), [#13738](https://github.com/pytorch/executorch/pull/13738), [#15039](https://github.com/pytorch/executorch/pull/15039), [#19862](https://github.com/pytorch/executorch/pull/19862), [#19988](https://github.com/pytorch/executorch/pull/19988), [#20170](https://github.com/pytorch/executorch/pull/20170), [#20294](https://github.com/pytorch/executorch/pull/20294), [#20833](https://github.com/pytorch/executorch/pull/20833), [#22617](https://github.com/pytorch/executorch/pull/22617), [#22779](https://github.com/pytorch/executorch/pull/22779), [#26305](https://github.com/pytorch/executorch/pull/26305) |
| unpolar | **częściowa**: plik `MAP_SHARED` z `msync` wyprowadza przepakowane wagi z `phys_footprint` na iOS, co jest argumentem za zmianą reguły „bez repackingu” w unpolar, ale dziś ta reguła technikę wyklucza |

**Problem.** XNNPACK przy `init` delegata kopiuje każdą wagę do własnego, spakowanego układu. Kopia jest pamięcią anonimową, liczoną w całości do `phys_footprint` na iOS. Gdy prefill i decode są osobnymi metodami albo program ładuje się ponownie, każda metoda pakuje wagi od nowa i trzyma własną kopię.

**Mechanizm.**

1. `XNNWeightsCache` implementuje `xnn_weights_cache_provider` ([#9294](https://github.com/pytorch/executorch/pull/9294)). Kluczem wagi jest sha256 jej bajtów ([#9413](https://github.com/pytorch/executorch/pull/9413): „stronger weight deduplication guarantees”, kosztem „a guaranteed 64 bytes per weight”). Druga metoda albo delegat dostaje istniejący spakowany bufor zamiast pakować ponownie; licznik referencji zwalnia go przy niszczeniu.
2. [#19862](https://github.com/pytorch/executorch/pull/19862): `reserve_space` wydłuża plik przez `ftruncate` i mapuje nowy fragment `MAP_SHARED`, więc XNNPACK pakuje wagi wprost do stron pliku. `finalize_for_runtime` wywołuje `msync`, po którym strony są czyste i powiązane z plikiem.
3. [#19988](https://github.com/pytorch/executorch/pull/19988): na końcu pliku zapisywany jest indeks (magic „XPWC”), więc następny proces mapuje plik, a „`xnn_create_runtime` skips packing entirely”. Ziarno wersji XNNPACK w każdym wpisie unieważnia stare spakowania ([#20170](https://github.com/pytorch/executorch/pull/20170)).
4. [#20294](https://github.com/pytorch/executorch/pull/20294) zmienił `MS_ASYNC` na `MS_SYNC`, bo iOS kompresował jeszcze brudne strony pliku, gdy aplikacja przeszła w tło.

**Efekt.**

- PR #19862: „~400 MB packed weights move from dirty heap to clean file-backed pages (0 `phys_footprint` on iOS).”
- PR #19988: bez trwałych wpisów „every PTE destroy/recreate cycle appended a fresh copy to the file (~450 MB per cycle).”
- PR #20294: „iOS can put the still-dirty mmap pages into the compressor ... On re-activation those pages decompress into phys_footprint, causing a 700 → 1400 MB spike that the user observed in production.” Koszt `MS_SYNC`: „~hundreds of ms in finalize for a 500 MB fresh write, paid once per pack session.”

**Koszty i ograniczenia.** Plik zajmuje miejsce na dysku i wymaga unieważniania po zmianie wersji XNNPACK albo modelu. Pierwsze ładowanie płaci za pakowanie i `MS_SYNC`. Cache serializuje inicjalizację i wykonanie delegatów na swoim mutexie (komentarz w presecie CMake), a w preset `default.cmake` jest domyślnie wyłączony. Historia ma kilka błędów poprawności: wyrównanie, use-after-free i wagi bf16 konwertowane do fp32, które mogły „silently run with another program's weights”.

**Jak przenieść do innych silników.** Jeśli silnik musi przepakować wagi, a limit pamięci liczy tylko brudne strony, przepakowanie można zapisać do pliku `MAP_SHARED`, zsynchronizować (`MS_SYNC`) i używać ze zmapowanych, czystych stron. Indeks w pliku pozwala pominąć pakowanie w następnych procesach. Klucz po treści wagi (hash) zapewnia jedną kopię dla wielu metod.

**Przydatność dla unpolar.** Częściowa. unpolar zabrania przepakowywania wag w pamięci (`use_extra_bufts = false`, PERF-08), bo przepakowane kopie liczą się do limitu 130 MB. Ta technika pokazuje na iOS, że przepakowanie zapisane w pliku `MAP_SHARED` po `MS_SYNC` nie liczy się do `phys_footprint`. Interpretacja: to argument za zmianą reguły, jeśli przepakowany układ (np. ścieżki repack i KleidiAI w ggml, raport llama.cpp) okaże się szybszy na A19. Wymaga to łatki w llama.cpp (bufor repack w pliku zamiast w pamięci, karta O12) i decyzji właściciela o regule. Kroki:

1. Zmierzyć na iPhone Air zysk czasu z repacku ggml bez limitu pamięci (`use_extra_bufts = true`), żeby ocenić, czy zmiana reguły ma sens.
2. Jeśli zysk jest duży: prototyp bufora repack w pliku `MAP_SHARED` z `MS_SYNC` w kontenerze rozszerzenia i pomiar trzech świeżych procesów (pik `phys_footprint`, ms na element, odczyty w granicy 0,01), także po przejściu aplikacji w tło.

### T15. Wspólny workspace XNNPACK dla wszystkich delegatów

![T15: Wspólny workspace XNNPACK dla wszystkich delegatów](pytorch--executorch/t15.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`ef564147ba1a`](https://github.com/pytorch/executorch/commit/ef564147ba1a2815c1b02fab1722942159b9172a) wprowadzenie: `xnn_create_runtime_v4` ze wspólnym workspace, [`c83fd2e2f480`](https://github.com/pytorch/executorch/commit/c83fd2e2f480f894b9e9be7f5dcb1abe518141fc) frameworki Apple z flagą, [`ce767cbed1e5`](https://github.com/pytorch/executorch/commit/ce767cbed1e5ef105a91a993f42253b6c8ceeded) domyślnie wyłączone po crashu, [`43bd889fc221`](https://github.com/pytorch/executorch/commit/43bd889fc22199df12a301c6cfa7b2142e6930e7) opcja runtime z trybami, [`e9e868cfc54c`](https://github.com/pytorch/executorch/commit/e9e868cfc54cd667fdf7c8fd34ff2d99def6408b) backout, [`a523306de447`](https://github.com/pytorch/executorch/commit/a523306de447359d51e5df1413c72a1b3ba4dc25) ponowne wprowadzenie z poprawką use-after-free, [`bad1aec67e9d`](https://github.com/pytorch/executorch/commit/bad1aec67e9d8e133efbc1b37a2335fac0cdb910) bez blokady w trybie Disabled, [`33419c04447d`](https://github.com/pytorch/executorch/commit/33419c04447d654ca2afa937eb3c885cf4f4aea2) runner Gemma 4 ustawia PerModel, [`6bda6c490ed8`](https://github.com/pytorch/executorch/commit/6bda6c490ed8c2e2ac02049725b9a454dc92ec07) globalny mutex, [`ba6074c3868a`](https://github.com/pytorch/executorch/commit/ba6074c3868abb8f602a22565445b52f8b5bdfb1) backout mutexu |
| PR | [#4526](https://github.com/pytorch/executorch/pull/4526), [#5135](https://github.com/pytorch/executorch/pull/5135), [#6199](https://github.com/pytorch/executorch/pull/6199), [#11748](https://github.com/pytorch/executorch/pull/11748), [#13921](https://github.com/pytorch/executorch/pull/13921), [#13934](https://github.com/pytorch/executorch/pull/13934), [#17780](https://github.com/pytorch/executorch/pull/17780), [#19214](https://github.com/pytorch/executorch/pull/19214), [#19742](https://github.com/pytorch/executorch/pull/19742), [#19752](https://github.com/pytorch/executorch/pull/19752) |
| unpolar | **brak**: problem wielu aren istnieje tylko przy wielu delegatach XNNPACK; llama.cpp planuje cały graf `qwen35` w jednym buforze compute (9,9 MB w ledgerze iOS) |

**Problem.** Każdy delegat XNNPACK (jeden na partycję, a z partitionerem DQ-linear może ich być setki, [T19](#t19-partycjonowanie-grafu-do-xnnpack)) planuje tensory pośrednie we własnym workspace, czyli arenie pamięci. Bez współdzielenia szczyt pamięci to suma aren, choć delegaty jednej metody wykonują się po kolei.

**Mechanizm.**

1. [#4526](https://github.com/pytorch/executorch/pull/4526) przeszedł na `xnn_create_runtime_v4`, które przyjmuje `xnn_workspace_t` należący do backendu. Arena ma rozmiar największego delegata i jest używana przez wszystkie. Flaga kompilacji `ENABLE_XNNPACK_SHARED_WORKSPACE` miała komentarz „NB: Enabling this will serialize execution of delegate instances”.
2. [#11748](https://github.com/pytorch/executorch/pull/11748), po backoucie i ponownym wprowadzeniu w [#13934](https://github.com/pytorch/executorch/pull/13934), dodał opcję backendu `workspace_sharing_mode`: `Disabled`, `PerModel` (jedna arena na program) albo `Global` (jedna na proces). `XNNWorkspaceManager` trzyma areny przez `weak_ptr`, a `XNNWorkspace::acquire()` zwraca blokadę na czas init i execute. W trybie `Disabled` blokady nie ma ([#17780](https://github.com/pytorch/executorch/pull/17780)).
3. W HEAD domyślny tryb to `Global`, jeśli build ma flagę, inaczej `Disabled`. Preset CMake ustawia `EXECUTORCH_XNNPACK_SHARED_WORKSPACE` na ON, ale buildy aplikacji w Buck bez `--config xnnpack_workspace_sharing=1` dostają `Disabled`, dlatego runner Gemma 4 ([#19214](https://github.com/pytorch/executorch/pull/19214)) ustawia `PerModel` i weight cache ([T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)) w kodzie przed ładowaniem.
4. Globalny mutex na wszystkie operacje XNNPACK ([#19742](https://github.com/pytorch/executorch/pull/19742), „nuclear option”) cofnięto po dwóch dniach ([#19752](https://github.com/pytorch/executorch/pull/19752)).

**Efekt.**

- PR #5135: „Reduced the memory when runing LLMs.”, bez liczb.
- PR #19214 (Gemma 4 E4B, aplikacje Android i iOS): „Without this, real Android/iOS app builds (which don't pass the bench's compile-time `--config xnnpack_workspace_sharing=1`) end up with `Disabled` mode and OOM crash silently on E4B (>2 GB peak memory regression reported by app teams).” Ten PR włącza naraz wspólny workspace i weight cache, więc 2 GB nie dotyczą samego workspace.
- PR #19752: globalna serializacja „seems to cause latency regression on PhoneLLM for Comms ..., and also Llama4-mini TISO and On-Phone NGTTS”.

**Koszty i ograniczenia.** Delegaty i metody dzielące arenę wykonują się po kolei. Arena `Global` „does not shrink when a method is unloaded” (`XNNPACKBackend.h`). Zwalnianie delegata dwa razy kończyło się use-after-free: crash z 2024-10 ([#6199](https://github.com/pytorch/executorch/pull/6199)) i backout z 2025-09.

**Jak przenieść do innych silników.** Tensory pośrednie podgrafów wykonywanych po kolei planować w jednej arenie o rozmiarze największego z nich, z blokadą tylko przy współbieżności. Tak planuje ExecuTorch tensory poza delegatami ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)).

**Przydatność dla unpolar.** Brak. unpolar nie ma delegatów: `ggml-alloc` planuje cały graf w jednym buforze compute (9,9 MB w ledgerze iOS), a element jest liczony w jednym `llama_context`, jedna sekwencja na raz. Interpretacja: jedynym buforem roboczym poza tą areną jest bufor dekwantyzacji backendu BLAS („Accelerate scratch” 26,9 MB), ale jego zmniejszenie to plastrowanie dekwantyzacji albo wyłączenie BLAS-u (karta O07), a nie współdzielenie areny.

### T16. Wspólny stan i areny pamięci między metodami prefill i decode

![T16: Wspólny stan i areny pamięci między metodami prefill i decode](pytorch--executorch/t16.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`76cbfb7cce22`](https://github.com/pytorch/executorch/commit/76cbfb7cce22b6794a5c7787d9a5caca049204ea) bez planowania wejść (KV cache przekazywany jako IO), [`bdc8338bdde7`](https://github.com/pytorch/executorch/commit/bdc8338bdde74ab425ed20ddc4b870989326ac03) planowanie mutable buffers, [`a5157de760f3`](https://github.com/pytorch/executorch/commit/a5157de760f332b79d5f931b6f65c95200a1c87b) stan wewnątrz delegata, [`75898bf2a9da`](https://github.com/pytorch/executorch/commit/75898bf2a9da8a7bba9c446fce47bf46bc153db2) zewnętrzny `HierarchicalAllocator` w `load_method`, [`d43cde5a49d4`](https://github.com/pytorch/executorch/commit/d43cde5a49d4fe0e06f09d702f42e2945f507468) `share_mutable_buffers`: ten sam stan pod tym samym offsetem, [`bcfb551015d1`](https://github.com/pytorch/executorch/commit/bcfb551015d1bb70fb3332a95a920737ee9b0ab3) opcja w eksporcie LLM, [`6412f55a54dd`](https://github.com/pytorch/executorch/commit/6412f55a54dd3ce1f4ed220a3e96ee19b8f37967) `share_memory_arenas` w `Module` |
| PR | [#2155](https://github.com/pytorch/executorch/pull/2155), [#2411](https://github.com/pytorch/executorch/pull/2411), [#4830](https://github.com/pytorch/executorch/pull/4830), [#8032](https://github.com/pytorch/executorch/pull/8032), [#14230](https://github.com/pytorch/executorch/pull/14230), [#17763](https://github.com/pytorch/executorch/pull/17763), [#17719](https://github.com/pytorch/executorch/pull/17719) |
| unpolar | **brak**: llama.cpp ma jeden kontekst z jedną pamięcią KV i stanu rekurencyjnego oraz jednym buforem obliczeń zarezerwowanym na maksimum grafów prefill i decode; unpolar nie dzieli modelu na osobne metody |

**Problem.** Eksport LLM daje często kilka metod (entry points) w jednym programie, np. `prefill` i `decode`, każdą z własnym planem pamięci ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)). Bez współdzielenia każda trzyma własną kopię KV cache albo stanu rekurencyjnego i własną arenę aktywacji, więc pamięć to suma metod, a stan trzeba przenosić między nimi kopią.

**Mechanizm.**

1. Stan jako planowany bufor: [#2155](https://github.com/pytorch/executorch/pull/2155) przestał planować wejścia, bo przy KV cache przekazywanym jako IO oznaczało to „allocating kv cache in the memory plan but also allocated by llama runner” i „Doing actual copy of kv cache”. [#2411](https://github.com/pytorch/executorch/pull/2411) zawsze planuje mutable buffers (zapis w miejscu opisuje [T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)). [#4830](https://github.com/pytorch/executorch/pull/4830) pozwala delegatowi trzymać stan u siebie.
2. Ten sam stan w każdej metodzie: `MemoryPlanningPass(share_mutable_buffers=True)` ([#14230](https://github.com/pytorch/executorch/pull/14230), w HEAD domyślnie `False`) zbiera w `_insert_mutable_buffer_specs` specyfikacje bufora o tej samej nazwie (FQN) ze wszystkich metod i kładzie je w `mem_id` 2 pod tym samym offsetem. Metody `prefill`, `decode` czy `get_state` czytają i piszą te same bajty.
3. Wspólne areny w runtime: [#8032](https://github.com/pytorch/executorch/pull/8032) pozwala podać własny `HierarchicalAllocator` („share memory allocations between multiple methods”). [#17719](https://github.com/pytorch/executorch/pull/17719) dodał `Module(share_memory_arenas=true)`: `Module` przydziela raz `shared_arenas_` dla `mem_id` 1 (aktywacje) i 2 (stan), o rozmiarze maksimum po metodach, i daje je każdej metodzie. `mem_id` > 2 zostaje osobny.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wspólna arena aktywacji oznacza, że wynik jednej metody nadpisze następna („m1 must be copied to a separate buffer”), a „Running multiple methods concurrently in the same Module is unsafe”. `share_memory_arenas` nie działa z buforami planowanymi na urządzeniu ani z `skip_h2d_for_constants`. Wagi współdzieli się osobno: [T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint) i [T30](#t30-wagi-poza-programem-i-deduplikacja-pliki-ptd-nameddatamap-i-dedup-stałych).

**Jak przenieść do innych silników.** Silnik z wieloma grafami na jeden model powinien trzymać stan raz, adresowany nazwą, a bufory aktywacji rezerwować na maksimum grafów zamiast sumy. Ta sama zasada działa w silniku ggml wewnątrz ExecuTorcha ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)).

**Przydatność dla unpolar.** Brak. Prefill elementu i prefill pytania idą przez ten sam `llama_context`, czyli jedną pamięć hybrydową ([raport llama.cpp, T44](ggml-org--llama.cpp.md#t44-pamięć-hybrydowa-i-seq_cp-kv-dla-attention-i-stan-rekurencyjny-kopiowany-przy-zapisie)) i jeden scheduler. W b12110 `llama-context.cpp` rezerwuje graf promptu, potem graf jednego tokenu, potem znowu graf promptu („reserve again with pp graph to avoid ggml-alloc reallocations during inference”), więc bufor obliczeń jest już maksimum grafów, a nie sumą. Pamięć stanu zależy tu od `n_seq_max` (40,4 MB przy 2 sekwencjach), a nie od liczby grafów.

### T17. Operacje in-place i widoki bez kopii w planie pamięci

![T17: Operacje in-place i widoki bez kopii w planie pamięci](pytorch--executorch/t17.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`93fa3d629283`](https://github.com/pytorch/executorch/commit/93fa3d6292839bf460b4b9fea51e452dcdc6c986) `memory.view` zamiast `view_copy`, [`85cf6ce138a5`](https://github.com/pytorch/executorch/commit/85cf6ce138a50bce673c002644e872242c7c59e2) `reinplace_pass` dla `index_put`, [`ad73cbd399ae`](https://github.com/pytorch/executorch/commit/ad73cbd399ae03320599d4b83c1932f4ca1824d2) bez zapisu zwrotnego `copy_`, [`79cbc45f252a`](https://github.com/pytorch/executorch/commit/79cbc45f252aaa9f53412d42caafe13f7d3c927b) wyniki elementwise w slocie wejścia, [`338ac76122c3`](https://github.com/pytorch/executorch/commit/338ac76122c3be5efe391a0d64e7b851d9ff611a) cat i slice jako nop przez rozmieszczenie (Cadence), [`5ef276786635`](https://github.com/pytorch/executorch/commit/5ef276786635b579faa60b38c8556ce712d209c5) poprawka czasu życia wyników in-place, [`9c3bcd80eb55`](https://github.com/pytorch/executorch/commit/9c3bcd80eb5539d81b598773e3277a58e8a41460) revert, [`541a2fab6219`](https://github.com/pytorch/executorch/commit/541a2fab62195a2212fcf16afe152358ae4feb11) ponowne wprowadzenie, [`f85132f1a11b`](https://github.com/pytorch/executorch/commit/f85132f1a11bf523d28fc966ede4682f12d4ee73) KV cache z wejścia też w miejscu |
| PR | [#2461](https://github.com/pytorch/executorch/pull/2461), [#11918](https://github.com/pytorch/executorch/pull/11918), [#12008](https://github.com/pytorch/executorch/pull/12008), [#19067](https://github.com/pytorch/executorch/pull/19067), [#22651](https://github.com/pytorch/executorch/pull/22651), [#23526](https://github.com/pytorch/executorch/pull/23526), [#23555](https://github.com/pytorch/executorch/pull/23555), [#23563](https://github.com/pytorch/executorch/pull/23563), [#23583](https://github.com/pytorch/executorch/pull/23583) |
| unpolar | **częściowa**: b12110 już pisze KV w miejscu, a widoki ggml nic nie kopiują; zostaje stan Gated DeltaNet, kopiowany co ubatch, ale usunięcie jednej z tych kopii w llama.cpp nie zmieniło prefillu (llama.cpp PR #30139, RTX 5090: pp512 ×1,001) |

**Problem.** Eksportowany graf jest funkcyjny: aktualizacja KV cache to `index_put` zwracający nowy tensor, który `copy_` na końcu metody zapisuje z powrotem do bufora. `view_copy`, `slice_copy` i `cat` też tworzą nowe tensory. Każda taka operacja to pełna kopia i osobne miejsce w arenie.

**Mechanizm.**

1. Reinplace (`exir/passes/reinplace.py`, domyślnie tylko `index_put`): przejście od końca grafu zamienia op funkcyjny na wariant `_` tylko wtedy, gdy mutowane wejście nie ma późniejszego czytelnika i nie jest wyjściem grafu. Planer traktuje wynik jako alias wejścia (ten sam `TensorSpec`), więc nie ma nowego slotu, a [#12008](https://github.com/pytorch/executorch/pull/12008) pomija zapis zwrotny „if all operations are inplace”. [#19067](https://github.com/pytorch/executorch/pull/19067) kładzie wyniki elementwise w slocie wejścia (`memory.alloc_inplace`). W HEAD włącza to `ExecutorchBackendConfig(run_reinplace_pass=True)` z komentarzem „Experimental”, domyślnie wyłączone.
2. Poprawność: [#23526](https://github.com/pytorch/executorch/pull/23526) naprawił czasy życia aliasów. Wcześniej późniejsza alokacja mogła nadpisać żywy wynik in-place, co dawało „incorrect, non-repeatable Whisper static-prefill logits and KV caches”. Zmianę wycofano ([#23555](https://github.com/pytorch/executorch/pull/23555)) i wprowadzono ponownie następnego dnia ([#23563](https://github.com/pytorch/executorch/pull/23563)). [#23583](https://github.com/pytorch/executorch/pull/23583) usuwa `aten.copy(dst, index_put(dst, ...))`, więc w miejscu działa też KV cache podany jako wejście.
3. Widoki: [#2461](https://github.com/pytorch/executorch/pull/2461) zamienia `view_copy` na `memory.view` ze specyfikacją czytającą pamięć bazy. Planer wydłuża czas życia bazy, a emiter zapisuje widok jako alias, więc żaden kernel się nie wykonuje. Statyczne widoki znikają z grafu (`remove_view_copy=True` w HEAD). W Cadence ([#22651](https://github.com/pytorch/executorch/pull/22651)) `cat`, `slice` i `select` stają się nopami, gdy planer umieści wejścia jedno za drugim wewnątrz wyjścia; producenci piszą wtedy wprost w swój fragment wyniku.

**Efekt.**

- PR #23526 (Whisper-tiny FP32, XNNPACK, 4 przypięte rdzenie CPU maszyny gościa, mediany static prefill w ms, A/B/B/A): „| 232.730 | 26.247 | 25.989 | 232.396 |”; „This is an 8.90× component speedup from enabling reinplace with correct outputs, not a full-transcription measurement.” Arena: „31,219,232 bytes versus 33,899,072 bytes without reinplace.”
- Dla widoków commity nie podają pomiarów.

**Koszty i ograniczenia.** Poprawność zależy od księgowania aliasów i czasów życia (błąd z #23526, revert i ponowne wprowadzenie). Działa tylko dla opów z pasującym wariantem in-place. Widoki na planowanych buforach wydłużają życie bazy, czyli powiększają arenę. Interpretacja: przyspieszenie 8,9× to koszt kopiowania statycznego KV cache przy każdym wywołaniu, a nie zysk z samego opu ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)).

**Jak przenieść do innych silników.** Cache i stan aktualizowane przez scatter trzeba pisać w miejscu, gdy nikt później nie czyta starej wartości. Widoki powinny być aliasami bazy z wydłużonym czasem życia, a `concat` da się zastąpić rozmieszczeniem producentów w buforze wyniku.

**Przydatność dla unpolar.** Częściowa. Większość jest już w b12110: K i V trafiają do cache przez `ggml_set_rows` ([raport llama.cpp, T36](ggml-org--llama.cpp.md#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu)), widoki ggml nie kopiują danych, a ggml-alloc kładzie wynik opu zdolnego do pracy w miejscu na buforze wejścia ([raport llama.cpp, T6](ggml-org--llama.cpp.md#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)). Zostaje stan Gated DeltaNet: `ggml_gated_delta_net` zapisuje nowy stan w swoim wyniku, `build_recurrent_attn` kopiuje go `ggml_cpy` do `ssm_states_all`, a na początku ubatcha stan jest zbierany gatherem ([raport llama.cpp, T47](ggml-org--llama.cpp.md#t47-kopie-stanu-rekurencyjnego-w-grafie-jeden-gather-mniej-splitów-i-odczyt-w-miejscu)). Interpretacja: 40,4 MB stanu na 2 sekwencje i 18 warstw to ok. 1,1 MB na warstwę, więc każda kopia przenosi ok. 20 MB na ubatch. Kroki:

1. W profilu per op z karty O08 (iPhone Air, CPU, `n_ubatch` 64) zsumować czas węzłów `GET_ROWS` i `CPY` 18 warstw GDN na element.
2. Jeśli to więcej niż 1% z 1 339 ms (próg roboczy): w kopii b12110 (karta O12) przenieść odczyt stanu w miejscu z #30139 i kazać opowi pisać stan końcowy wprost w wiersz cache zamiast w wynik z `ggml_cpy`. Zmierzyć trzy świeże procesy: ms na element i pik `phys_footprint`. Odczyty powinny być identyczne, bo zmienia się tylko miejsce zapisu.

### T18. Planowanie kształtów dynamicznych po górnym ograniczeniu

![T18: Planowanie kształtów dynamicznych po górnym ograniczeniu](pytorch--executorch/t18.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`0f3d42f2671a`](https://github.com/pytorch/executorch/commit/0f3d42f2671a808f286007c619a26dbc6dfc7c79) górne ograniczenie z analizy zakresów, [`83ad15a43a03`](https://github.com/pytorch/executorch/commit/83ad15a43a03b57e4a5940c5290711081393db7c) ConstraintBased domyślnie, [`2a157887ced5`](https://github.com/pytorch/executorch/commit/2a157887ced54f07f3d94cfdbe377028b6487e75) revert, [`f65531bc1218`](https://github.com/pytorch/executorch/commit/f65531bc12182099835c2844442cf029fdfa2caf) ponowne wprowadzenie, [`776979f22622`](https://github.com/pytorch/executorch/commit/776979f226225b9faf61839574b3d40eef3521fa) poprawka złego maksimum w preprocesorze audio, [`4bce1e15c7d1`](https://github.com/pytorch/executorch/commit/4bce1e15c7d1f0a01cceacf3fe6c08908f87441e) dokładne maksimum przez wyliczenie wartości symboli |
| PR | [#264](https://github.com/pytorch/executorch/pull/264), [#1399](https://github.com/pytorch/executorch/pull/1399), [#1424](https://github.com/pytorch/executorch/pull/1424), [#5033](https://github.com/pytorch/executorch/pull/5033), [#18229](https://github.com/pytorch/executorch/pull/18229), [#24610](https://github.com/pytorch/executorch/pull/24610) |
| unpolar | **brak**: llama.cpp nie ma kształtów symbolicznych; najgorszy przypadek wyznaczają `n_ubatch` i `n_ctx`, które unpolar już ustawia i mierzy (karta O10) |

**Problem.** Planer pamięci ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)) potrzebuje rozmiaru każdego tensora przy eksporcie, a długość promptu czy audio jest znana dopiero w czasie działania. Za ciasna granica psuje program, za luźna mnoży pamięć na każdym urządzeniu.

**Mechanizm.**

1. `exir/passes/sym_shape_eval_pass.py` zamienia każdy symboliczny rozmiar w `TensorSpec` na górne ograniczenie, a planer planuje tę granicę (`DynamicMemoryPlanningMode.UPPER_BOUND`). W czasie działania tensor ma dowolny kształt do tej granicy.
2. [#264](https://github.com/pytorch/executorch/pull/264) dodał `ConstraintBasedSymShapeEvalPass` (analiza zakresów symboli z deklaracji eksportu) obok `HintBasedSymShapeEvalPass` (kształty z przykładowego wejścia). [#1399](https://github.com/pytorch/executorch/pull/1399) zrobił go domyślnym („Hint based doesnt seem to work for data dependent”), [#1424](https://github.com/pytorch/executorch/pull/1424) to wycofał bez podania powodu, a [#5033](https://github.com/pytorch/executorch/pull/5033) przywrócił („ConstraintBased is more intuitive with the Export dynamic shapes api”).
3. [#24610](https://github.com/pytorch/executorch/pull/24610): rozmiar z `//` albo `%` i najwyżej 1024 kombinacjami wartości symboli jest liczony dla każdej kombinacji. Wygrywa mniejsza z dwóch wartości: wyliczone maksimum albo granica z arytmetyki przedziałów. Budżet to 65 536 wyliczeń na przebieg (`enumeration_budget=`, 0 wyłącza). Planer rezerwuje też miejsce na każdy `memory.view` tensora.

**Efekt.**

- PR #24610 (x86 Linux, bez delegata): dla `swin_v2_t` „the plan is 45.7 GB”, bo „interval arithmetic gets 71, so attention scores are planned at 5041 x 5041, not 64 x 64”; po zmianie „the plan drops to 17 MB”. Koszt: „`eval_upper_bound` takes 7.4 s instead of 6.7 s”; dla 45 kształtów okien „4.7 s instead of 2.3 s, and the plan drops from 1.9 GB to 3.6 MB”.
- PR #18229 (Voxtral, preprocesor mel): złe maksimum wymiaru dawało „~3.3 GB planned buffer for STFT intermediates” offline i „6.6 GB planned buffer” w streamingu; po poprawce „~110 MB” i „~0.7 MB”, a „Peak RSS for voxtral runner: (before) 9,556 MB, after (4,712 MB)”.

**Koszty i ograniczenia.** Każde dynamiczne wejście i wynik zależny od danych potrzebuje jawnego maksimum (`constrain_as_size`), inaczej eksport się nie uda. Plan ma rozmiar najgorszego przypadku także dla krótkich wejść. Wyliczanie kosztuje czas eksportu, a rozmiary z ponad 1024 kombinacjami zostają przy starej granicy.

**Jak przenieść do innych silników.** Pamięć planowaną na najgorszy przypadek trzeba wyprowadzać z realnego maksimum wejścia i sprawdzać, czy granica jest ciasna, bo zła granica po cichu mnoży pik (Voxtral: dwa razy większy RSS). Jeśli jedna granica jest za luźna, lepiej mieć kilka metod o stałych długościach.

**Przydatność dla unpolar.** Brak. llama.cpp nie analizuje zakresów symboli. W b12110 `llama-context.cpp` rezerwuje graf dla `n_tokens = min(n_ctx, n_ubatch)` i pełnego KV `n_ctx`, a te liczby unpolar ustawia sam (`n_ubatch` 64 albo 128, `n_ctx` 1 024) i mierzy ich wpływ na pik (118,93 wobec 127,68 MB, M27i). Lekcja o ciasnej granicy ma w llama.cpp swój odpowiednik w liczbie rezerwowanych wierszy logitów (`n_outputs_max`, [raport llama.cpp, T8](ggml-org--llama.cpp.md#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)), ale to parametr, a nie ta technika.

### T19. Partycjonowanie grafu do XNNPACK

![T19: Partycjonowanie grafu do XNNPACK](pytorch--executorch/t19.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`61a69d5cf154`](https://github.com/pytorch/executorch/commit/61a69d5cf154b4dec59cb6623e0dea38629ab71d) partitioner DQ-linear w eksporcie llama, [`f93a5b5f8bf2`](https://github.com/pytorch/executorch/commit/f93a5b5f8bf21ac03976f308c09b407b3fae3441) konfiguracja SDPA, [`030fc3f8190c`](https://github.com/pytorch/executorch/commit/030fc3f8190c7e577f90d3af73688e9e9e9af191) drugi przebieg partycjonowania dla LLaVA, [`55cc4302a9aa`](https://github.com/pytorch/executorch/commit/55cc4302a9aa531db7513b11c70d0850e113d87b) zawsze dwa partitionery, [`7924942b5fb3`](https://github.com/pytorch/executorch/commit/7924942b5fb3fb3f461905e71565ab47e159a070) addmm i mm z dynamicznymi wagami fp32, [`b5344c17d606`](https://github.com/pytorch/executorch/commit/b5344c17d6069f6fbe3b28db7bf67376cc2fb629) `to_edge_transform_and_lower`, [`f9dc6ef56d30`](https://github.com/pytorch/executorch/commit/f9dc6ef56d305f5b9d127ce551582cea9db9cfed) revert, [`30d4cc87f37f`](https://github.com/pytorch/executorch/commit/30d4cc87f37f43a493f243cb949a65970a8d6819) ponowne wprowadzenie, [`7fa0b8a5b963`](https://github.com/pytorch/executorch/commit/7fa0b8a5b9639546aaec2e1f2372d91c006d7eeb) GEMM z wagą liczoną z parametrów, [`2da0815ac24f`](https://github.com/pytorch/executorch/commit/2da0815ac24ff86c3e6d23d7a8f283d257ca0caf) GEMM na częściach jednej spakowanej wagi |
| PR | [#2252](https://github.com/pytorch/executorch/pull/2252), [#4797](https://github.com/pytorch/executorch/pull/4797), [#4968](https://github.com/pytorch/executorch/pull/4968), [#5573](https://github.com/pytorch/executorch/pull/5573), [#7232](https://github.com/pytorch/executorch/pull/7232), [#8624](https://github.com/pytorch/executorch/pull/8624), [#8716](https://github.com/pytorch/executorch/pull/8716), [#24352](https://github.com/pytorch/executorch/pull/24352), [#25005](https://github.com/pytorch/executorch/pull/25005) |
| unpolar | **brak**: llama.cpp liczy graf `qwen35` w jednym backendzie CPU, a jedyny podział grafu (MUL_MAT dla BLAS) usuwa karta O07; partitioner ExecuTorch nie ma tu czego zastąpić |

**Problem.** Delegat XNNPACK przejmuje tylko op, dla których ma konfigurację. Reszta idzie do kerneli portable albo optimized, a każda granica delegata to kopia lub konwersja i wybudzenie threadpoola ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)). W LLM linear z dynamiczną kwantyzacją muszą trafić do delegata razem z łańcuchem qparams ([T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8)).

**Mechanizm.**

1. Najpierw `XnnpackDynamicallyQuantizedPartitioner` (`backends/xnnpack/partition/xnnpack_partitioner.py`, przypięty do `ConfigPrecisionType.DYNAMIC_QUANT`) oznacza tylko linear DQ. Potem zachłanny `XnnpackPartitioner` bierze pozostałe obsługiwane op: normy, elementwise, części SDPA ([#4797](https://github.com/pytorch/executorch/pull/4797)). Kolejność ustala `export_llama_lib.py`: „Order matters here, dynamic quantization should be applied first”.
2. Historia: [#2252](https://github.com/pytorch/executorch/pull/2252) brał tylko DQ-linear („Ideally -X option just uses both dqlinear as well as regular partitioner but the latter doesnt yet work”), [#4968](https://github.com/pytorch/executorch/pull/4968) dodał drugi przebieg dla LLaVA, a [#5573](https://github.com/pytorch/executorch/pull/5573) zrobił dwa partitionery domyślnymi. W HEAD `--xnnpack-extended-ops` i `extended_ops` w `LlmConfig` są domyślnie włączone.
3. [#8624](https://github.com/pytorch/executorch/pull/8624) przeszedł na `to_edge_transform_and_lower`, które zostawia op nierozłożone do decyzji partitionera; pierwszą wersję cofnięto razem z #8501 i wprowadzono następnego dnia.
4. Zakres rośnie op po op (GELU, tanh, exp, `view_copy` i inne; cztery z nich raz cofnięto). [#24352](https://github.com/pytorch/executorch/pull/24352) bierze do delegata GEMM razem z obliczeniem wagi z parametrów (np. `weight_norm`) i składa je w stałą (`FoldComputedParamsPass`), a [#25005](https://github.com/pytorch/executorch/pull/25005) GEMM na częściach jednej spakowanej wagi (`in_proj` w MHA).

**Efekt.**

- PR #5573: „Helps prefill ~20%, hurts decode ~7%”. S23, llama z grupą 32, prompt 44 tokeny: prefill „Rate: 25.287356” → „Rate: 28.405423” tokenów/s, decode „11.048988” → „10.676614”. OnePlus12, grupa 32, prompt 5 tokenów: prefill „13.698630” → „17.482517”, decode „12.110016” → „11.054900”.
- PR #24352 (wav2vec2 `pos_conv`, macOS arm64): „main | 2 | `pow`, `sum`, `convolution` | 3709.8 ms” wobec „this PR | 1 | none | 3.6 ms”.
- PR #25005 (Apple M4 Max, 1 wątek, cross-attention E=512, 1500 pozycji pamięci enkodera): „623 ms → 2.34 ms”.
- PR #24746: „A mean alone in its delegate ... pays the threadpool wake-up on its own and can be slower than the portable kernel at high thread counts”.

**Koszty i ograniczenia.** Spadku decode o 7% PR nie wyjaśnia („I will try to debug more into perf regression on decode”). Interpretacja: więcej mniejszych delegatów to więcej granic i wybudzeń puli na token. Op bez kernela XNNPACK w danym typie (bf16) kończy się błędem przy ładowaniu, jeśli konfiguracja go nie odrzuci.

**Jak przenieść do innych silników.** Partycjonowanie dwuetapowe: najpierw wzorce kwantyzowanych GEMM w całości, potem zachłanne wchłanianie sąsiadów, żeby zostało mniej granic. Obliczenia na samych parametrach składać w stałe przed wykonaniem.

**Przydatność dla unpolar.** Brak. llama.cpp nie ma delegatów: cały graf liczy backend CPU, a `ggml_backend_sched` wycina tylko MUL_MAT od 32 wierszy dla backendu BLAS. Interpretacja: lekcja z #24746 (samotny op płaci za wybudzenie wątków) pasuje do tych podziałów, ale dźwignią jest już karta O07 (`GGML_BLAS=OFF`), a nie lepszy partitioner. W samym ExecuTorch Gated DeltaNet to custom op `llama::gated_delta_rule` poza XNNPACK ([T9](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill)), więc graf takiego modelu dzieli się w każdej z 18 warstw GDN.

### T20. Przepisywanie grafu przed XNNPACK: układ NHWC, usuwanie kopii i fuzje

![T20: Przepisywanie grafu przed XNNPACK: układ NHWC, usuwanie kopii i fuzje](pytorch--executorch/t20.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`52a4cecf215a`](https://github.com/pytorch/executorch/commit/52a4cecf215aa773c3368b5bbd4738e8efa46b31) fuzja linear z ReLU, [`4e29bc982da4`](https://github.com/pytorch/executorch/commit/4e29bc982da4ae4bf2e4e47a877f5f5536fdc6cc) `RemoveRedundantCopyPass`, [`206493605e38`](https://github.com/pytorch/executorch/commit/206493605e38be3ca60d224d76c0792f239e7702) usuwanie pustych `expand_copy`, [`558c071ef273`](https://github.com/pytorch/executorch/commit/558c071ef27376516f8a27a6206e8488d35efe24) NHWC zachowany przy operandach skalarnych, [`b3b565b5b62f`](https://github.com/pytorch/executorch/commit/b3b565b5b62f5e03d57c9054b5a2570a04f0d937) dekonwolucje depthwise jako konwolucje polifazowe, [`ef93dd827be7`](https://github.com/pytorch/executorch/commit/ef93dd827be7a20807a9664063453db007c8f225) poprawka: softmax w NCHW, [`2adf1e8ff5ef`](https://github.com/pytorch/executorch/commit/2adf1e8ff5ef933888ef7a8da9f2622c8931d3c0) gęste dekonwolucje polifazowo, [`2b267e0aa911`](https://github.com/pytorch/executorch/commit/2b267e0aa91161b4c4849d0a3e450938759e58bd) Conv3d jako fully connected, [`bdf94a6310f7`](https://github.com/pytorch/executorch/commit/bdf94a6310f7f797f3878ceb01f9e29736f8255c) revert, [`4711fa6a16e7`](https://github.com/pytorch/executorch/commit/4711fa6a16e7a4d1dcf20b9f4cdac48cc51bf25d) ponowne wprowadzenie |
| PR | [#1551](https://github.com/pytorch/executorch/pull/1551), [#11316](https://github.com/pytorch/executorch/pull/11316), [#19978](https://github.com/pytorch/executorch/pull/19978), [#24183](https://github.com/pytorch/executorch/pull/24183), [#24114](https://github.com/pytorch/executorch/pull/24114), [#25078](https://github.com/pytorch/executorch/pull/25078), [#25037](https://github.com/pytorch/executorch/pull/25037), [#25982](https://github.com/pytorch/executorch/pull/25982), [#26182](https://github.com/pytorch/executorch/pull/26182), [#26286](https://github.com/pytorch/executorch/pull/26286) |
| unpolar | **brak**: passy działają na grafie eksportowanym do XNNPACK i zyskują głównie na konwolucjach (układ NHWC, dekonwolucje); graf `qwen35` w ggml nie ma problemu układu NCHW/NHWC |

**Problem.** XNNPACK liczy konwolucje w układzie NHWC (kanały na końcu), a grafy PyTorch są w NCHW. Konwersja przy każdej granicy op dokłada transpozycje, a eksport zostawia puste kopie i osobne aktywacje.

**Mechanizm.** Listę passów w HEAD ustala `backends/xnnpack/_passes/__init__.py` (m.in. `FoldComputedParamsPass`, `ConvertToLinearPass`, `FuseBatchNormPass`, `FuseActivationPass`, `ChannelsLastTaggedReshapePass`, `RemoveRedundantCopyPass`, `FusePadIntoConvPass`, w tej kolejności).

1. Układ: `ChannelsLastTaggedReshapePass` oznacza każdy węzeł jako NHWC albo NCHW i wstawia kopie na granicach. [#24183](https://github.com/pytorch/executorch/pull/24183) nie pozwala, żeby skalar albo stała niższej rangi wymuszały powrót do NCHW. [#25078](https://github.com/pytorch/executorch/pull/25078) naprawił softmax, który po konwolucji zostawał w NHWC i normalizował po kanałach zamiast po szerokości.
2. Kopie: `RemoveRedundantCopyPass` ([#11316](https://github.com/pytorch/executorch/pull/11316)) usuwa pary konwersji układu, które się znoszą, razem z otaczającymi je q/dq. Puste `clone` i `expand_copy` o niezmienionym kształcie ([#19978](https://github.com/pytorch/executorch/pull/19978)) znikają przed partycjonowaniem.
3. Fuzje: aktywacja wliczona w poprzedni op ([#1551](https://github.com/pytorch/executorch/pull/1551)), a także BatchNorm w linear i zerowy padding w konwolucję.
4. Konwolucje: dekonwolucje jako polifazowe konwolucje o kroku 1 plus `depth_to_space_2d` ([#24114](https://github.com/pytorch/executorch/pull/24114), [#25037](https://github.com/pytorch/executorch/pull/25037)); Conv3d na całą objętość jako fully connected ([#25982](https://github.com/pytorch/executorch/pull/25982), cofnięte w [#26182](https://github.com/pytorch/executorch/pull/26182), ponownie w [#26286](https://github.com/pytorch/executorch/pull/26286)).

**Efekt.**

- PR #24183 (MI-GAN 256/512 fp16, pomiar razem z loweringiem `upsample_nearest2d` z #24113): „about 25% of the run time spent in NCHW<->NHWC transposes”; „layout conversions per forward went from 128 to 26, the delegated share of run time from 87/82% to 98/95%, and `Method::execute` dropped by 29%/28%”.
- PR #19978 (dekoder masek EdgeTAM): „expand_copy ops drop from 32 to 0, non-delegate kernel calls drop from 114 to 82, and delegate calls drop by 1, resulting in a ~9% speedup on a measured SVE2 and SME2 Android devices”.
- PR #24114 (S23, MI-GAN 256): dekonwolucja „235 ms” wobec „100 ms”, „The polyphase convs do a quarter of the filter MACs”; PR #25037 (Apple M4 Max, `mimi_decode`, 1 wątek): „6.91 ms” → „2.01 ms”.

**Koszty i ograniczenia.** Zyski dotyczą modeli konwolucyjnych i audio. Znakowanie układu potrafi po cichu zmienić semantykę (#25078), a lowering Conv3d przeszedł revert i ponowne wprowadzenie w cztery dni.

**Jak przenieść do innych silników.** Propagować układ danych tak, żeby skalary i stałe niższej rangi nie wymuszały konwersji, usuwać pary kopii, które się znoszą, wliczać aktywacje w producenta i zamieniać dekonwolucje na konwolucje polifazowe.

**Przydatność dla unpolar.** Brak. Graf `qwen35` w llama.cpp to linear, normy, attention i Gated DeltaNet bez konwolucji 2D, więc problem NCHW/NHWC nie istnieje, a krótka konwolucja GDN to osobny op ggml. Fuzje dla grafu LLM opisuje [T35](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa).

### T21. Usuwanie pracy z grafu: constant propagation, CSE i składanie stałych

![T21: Usuwanie pracy z grafu: constant propagation, CSE i składanie stałych](pytorch--executorch/t21.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`c226e6f37f1f`](https://github.com/pytorch/executorch/commit/c226e6f37f1f6adfe8aa493cd493667b32e34507) constant propagation, [`83493496ee8e`](https://github.com/pytorch/executorch/commit/83493496ee8e22f401c8170f89ed8d456f75a8e6) quant fusion i constant propagation w eksporcie LLM, [`4dfddf5e5276`](https://github.com/pytorch/executorch/commit/4dfddf5e5276bdd19be143729fed12b446e7fefe) usuwanie nieużywanych parametrów, [`1f4ad079a003`](https://github.com/pytorch/executorch/commit/1f4ad079a003b9d21d30675db4e4d768bee53efe) CSE, [`5fb06a3bde33`](https://github.com/pytorch/executorch/commit/5fb06a3bde3380e9ab26c3b253355b5976fedb27) transpozycje wag składane przy eksporcie, [`df3507964238`](https://github.com/pytorch/executorch/commit/df3507964238f2c44510272412c54a3cdfafbecc) podgrafy samych stałych liczone raz (ggml), [`d2c3e4e45934`](https://github.com/pytorch/executorch/commit/d2c3e4e45934a9717ca7acaa34fca5c428cb60d5) pozycje i maska ring buffera raz na forward |
| PR | [#1146](https://github.com/pytorch/executorch/pull/1146), [#10394](https://github.com/pytorch/executorch/pull/10394), [#10484](https://github.com/pytorch/executorch/pull/10484), [#17752](https://github.com/pytorch/executorch/pull/17752), [#25108](https://github.com/pytorch/executorch/pull/25108), [#25513](https://github.com/pytorch/executorch/pull/25513), [#26238](https://github.com/pytorch/executorch/pull/26238) |
| unpolar | **brak**: konwerter b12110 już zapisuje w GGUF `-exp(A_log)` i `1 + w` norm Qwen3.5, a graf `qwen35` buduje maskę i pozycje raz przed pętlą warstw |

**Problem.** Graf wyeksportowany z PyTorcha liczy przy każdym wywołaniu rzeczy, które nie zależą od wejścia: matematykę na samych parametrach, transpozycję wagi każdego `nn.Linear`, maski i pozycje budowane osobno w każdej warstwie.

**Mechanizm.**

1. Przebiegi EXIR przed memory planning, który musi być ostatni: constant propagation ([#1146](https://github.com/pytorch/executorch/pull/1146)); flaga `do_quant_fusion_and_const_prop` ([#10394](https://github.com/pytorch/executorch/pull/10394), w HEAD domyślnie `False`, ale włączona w `extension/llm/export/builder.py`); usuwanie parametrów, które zostają po kwantyzacji ([#10484](https://github.com/pytorch/executorch/pull/10484)).
2. CSE (common subexpression elimination, usuwanie powtórzonych wyrażeń, [#17752](https://github.com/pytorch/executorch/pull/17752)) przeniesione z delegata MLX; w HEAD używa go tylko lista przebiegów MLX. [#26238](https://github.com/pytorch/executorch/pull/26238) liczy pozycje i maskę ring buffera raz na forward zamiast w każdej warstwie.
3. `fold_constant_transposes` ([#25108](https://github.com/pytorch/executorch/pull/25108), domyślnie wyłączone) zastępuje `permute_copy` wagi stałą już przetransponowaną.
4. Silnik ggml w ExecuTorch Native ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)): [#25513](https://github.com/pytorch/executorch/pull/25513) liczy raz, przy kompilacji, węzeł z samymi niekwantyzowanymi stałymi i czystym opem z listy `is_foldable_op`, jeśli wynik nie jest większy od wejść (albo ma mniej niż 1 MiB).

**Efekt.**

- PR #25108 (ścieżka portable): „For a small 3 layer MLP, folding the transpose cuts planned memory from 16896 to 512 bytes and halves call time.”
- PR #25513 (CUDA, Qwen3.5-9B): „Every decode step re-ran math on parameters, e.g. -exp(A_log) and the 1 + w of zero-centered norms: about 130 kernels per Qwen3.5-9B step on CUDA.”
- PR #26238: „about 20 small portable ops per layer” (liczba opów, bez czasu).

**Koszty i ograniczenia.** #25108: „During export each folded weight is held twice, so peak memory grows by about the size of the folded weights”; fold nie zachodzi, gdy dodałby drugą kopię wspólnych bajtów. Quant fusion z constant propagation „stores a tied weight twice”. Złożone wyniki to dodatkowe rezydentne stałe.

**Jak przenieść do innych silników.** Matematykę na samych parametrach policzyć raz, przy konwersji albo ładowaniu, maski i pozycje budować raz na forward, a wagi zapisywać w układzie, który czyta kernel.

**Przydatność dla unpolar.** Brak. W b12110 `Qwen3NextModel.modify_tensors` (`conversion/qwen.py`, dziedziczone przez konwerter Qwen3.5) zapisuje w GGUF `-torch.exp(A_log)` i `norm.weight + 1`, a `qwen35.cpp` mnoży wprost przez `ssm_a` (komentarz `// -A_log.exp() * softplus`). Oba przykłady z PR #25513 nic więc w unpolar nie kosztują. Graf woła `build_inp_mem_hybrid()`, `build_inp_pos()` i `build_inp_out_ids()` raz przed pętlą warstw, a `ggml_mul_mat` czyta wagi w zapisanym układzie, bez transpozycji. Pozostałe porządki grafu: [raport llama.cpp, T46](ggml-org--llama.cpp.md#t46-porządki-w-grafie-qwen3-next-i-qwen35-mniej-kopii-transpozycji-i-powtórzeń).

### T22. Pomijanie zamaskowanych kluczy w SDPA na CPU

![T22: Pomijanie zamaskowanych kluczy w SDPA na CPU](pytorch--executorch/t22.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`ad2de690ce06`](https://github.com/pytorch/executorch/commit/ad2de690ce06dc46eaec72fb07d3e9d2172f4869) wprowadzenie szerokiej wersji, [`a33ac10541b9`](https://github.com/pytorch/executorch/commit/a33ac10541b9d2de5f95bde4f16cfe6c2fbff1fc) revert, [`3470baafb9ad`](https://github.com/pytorch/executorch/commit/3470baafb9ad743b95f2d7be628669c272c9838b) causal: blok kluczy przycięty do `num_keys`, [`ccecb93dfd68`](https://github.com/pytorch/executorch/commit/ccecb93dfd68343ecbe2b4a9315280088f4ffe82) softmax tylko po ważnym prefiksie wiersza, [`09f33cfa9555`](https://github.com/pytorch/executorch/commit/09f33cfa95557d45789790ff8ff91255c090a503) jawna maska: pomijanie kafli po 32 klucze, [`d5b729aa2f67`](https://github.com/pytorch/executorch/commit/d5b729aa2f6730bd0ee307f2bbe434abfe808d66) pomijanie przerw wewnątrz bloku |
| PR | [#22358](https://github.com/pytorch/executorch/pull/22358), [#22660](https://github.com/pytorch/executorch/pull/22660), [#22112](https://github.com/pytorch/executorch/pull/22112), [#22483](https://github.com/pytorch/executorch/pull/22483), [#26242](https://github.com/pytorch/executorch/pull/26242), [#26243](https://github.com/pytorch/executorch/pull/26243) |
| unpolar | **brak**: kafelkowy flash attention na CPU w b12110 już pomija w pełni zamaskowane kafle, a kernel `one_chunk` pomija klucze z maską `-INF`, więc stratę, którą te PR usunęły z `custom_sdpa`, llama.cpp ma tylko na kaflach przekątnej |

**Problem.** Flash attention w `custom_sdpa` ([T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa)) liczy bloki Q × bloki kluczy po 512 kolumn. Przy causal attention blok Q od wiersza m widzi tylko `m + start_pos + qBlockSize` kluczy, a przy jawnej masce (ring buffer, [T32](#t32-kv-cache-o-ograniczonej-pamięci-ring-buffer-sliding-window-attention-sink-i-yoco)) duże części cache mogą być ukryte. Kolumny poza tym zakresem przechodzą przez GEMM, softmax i P·V, żeby dać dokładnie zero.

**Mechanizm.**

1. [#22358](https://github.com/pytorch/executorch/pull/22358) robił wszystko naraz, łącznie z nowym rozmiarem lokalnych cache, i tego samego dnia został wycofany ([#22660](https://github.com/pytorch/executorch/pull/22660): „Broke:” i dwa zadania CI). Zastąpiły go mniejsze PR.
2. [#22112](https://github.com/pytorch/executorch/pull/22112): „the flash-attention custom SDPA kernel sized every key block to the full `kvSize`. ... Clamp the block width to `num_keys`”. W HEAD `kvBlockSize` to `min(kvSplitSize, num_keys - n)`.
3. [#22483](https://github.com/pytorch/executorch/pull/22483): „run scaling and softmax only over each query row's causally valid prefix, then zero masked weights before the value GEMM.”
4. [#26242](https://github.com/pytorch/executorch/pull/26242) i [#26243](https://github.com/pytorch/executorch/pull/26243): dla jawnej maski `attendable_key_runs` raz na wywołanie wyznacza dla każdej pary (blok Q, blok kluczy) ciągi kafli po 32 klucze (`kMaskKvTileSize`), w których jakikolwiek wiersz coś widzi; puste bloki są pomijane, a dla pojedynczego wiersza bez causal ciągi idą do jednego softmaksu. Ciągi zaczynają się na granicy kafla, więc pasy wektorowe się nie przesuwają.

Interpretacja: bez maski `custom_sdpa` skraca `kvSize` do `start_pos + seq_len` od [#9911](https://github.com/pytorch/executorch/pull/9911), więc strata dotyczyła tylko ostatniego bloku kluczy każdego bloku Q, a nie całego cache. Przykład: prefill 100 tokenów od pozycji 0 (bloki Q po 32): wcześniej każdy blok mnożył 100 kolumn, czyli 10 000 par wiersz × klucz; teraz 32, 64, 96 i 100 kolumn, czyli 6 544 pary (−35%).

**Efekt.**

- PR #22112: „Worth -9.5% to -33% of SDPA time on multi-token prefill on an S25, and provably inert at `qSize == 1`.”
- PR #26242 (x86): „with 25 live entries in a 256-slot cache, all 256 keys are still multiplied. Skipping the hidden keys takes such a call (16 heads, head dim 32, 4 queries) from 90 us to 17 us on x86.”; „large prefill blocks differ by rounding (max 2.4e-7)”.

**Koszty i ograniczenia.** Wynik nie jest bit-exact, bo krótsza redukcja zmienia podział na pasy wektorowe. Pomijane są tylko klucze z maską `-inf`; duże skończone wartości ujemne przechodzą pełną drogą. Klucze w pominiętych kaflach nie są czytane, więc NaN lub Inf zapisane tam już nie trafiają do wyniku.

**Jak przenieść do innych silników.** Dla każdego kafla Q ograniczyć zakres kluczy do causal prefiksu, a przy jawnej masce raz na wywołanie wyznaczyć kafle kluczy, które ktokolwiek widzi.

**Przydatność dla unpolar.** Brak. Sześć warstw attention `qwen35` liczy w b12110 flash attention ggml-cpu: przy ubatchach od 64 zapytań kernel kafelkowy pomija w pełni zamaskowane kafle, a krótsze ubatche idą przez `one_chunk`, który pomija klucze z maską `-INF`. Interpretacja: zostaje część kafli na przekątnej causal, przy 6 z 24 warstw i promptach poniżej 1000 tokenów; zysk byłby za mały, by mierzyć go w ms na element.

### T23. KV cache int8 i quantized SDPA na CPU

![T23: KV cache int8 i quantized SDPA na CPU](pytorch--executorch/t23.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`055bed53ae12`](https://github.com/pytorch/executorch/commit/055bed53ae12295d8446edae8fa01de230d44b88) wprowadzenie: `QuantizedKVCache`, [`5f324ce51e50`](https://github.com/pytorch/executorch/commit/5f324ce51e50e9f0b89c1c2f19c4503927788b80) op `update_quantized_cache` w miejscu, [`bca3ad6a55c0`](https://github.com/pytorch/executorch/commit/bca3ad6a55c0e143185c38f9d7d8c2b60b2f0a72) SDPA na zdekwantyzowanym cache, [`73b823b126cf`](https://github.com/pytorch/executorch/commit/73b823b126cf53e32de22b6d026bdeae053b39c0) bieżący token bez kwantyzacji, [`40beadec800d`](https://github.com/pytorch/executorch/commit/40beadec800dd618ca7c9ebb248fb01b096f5ca6) quantized SDPA na int8, [`8d8f677ee043`](https://github.com/pytorch/executorch/commit/8d8f677ee043829faca80306d501e620f5a5ad67) dekwantyzacja V i BLAS, [`4022ff142a53`](https://github.com/pytorch/executorch/commit/4022ff142a5392aa5197e05f4dfe85d356f742bf) poprawka: podział prefill/decode po liczbie wierszy, [`4aaa7ff54a35`](https://github.com/pytorch/executorch/commit/4aaa7ff54a35afa3b4562e88c4dca987f47fba42) scratch raz na wywołanie, [`6e2e55cc1751`](https://github.com/pytorch/executorch/commit/6e2e55cc1751201d218a0891678a8bc7b48e424d) na Apple Q·Kᵀ przez BLAS |
| PR | [#5664](https://github.com/pytorch/executorch/pull/5664), [#5527](https://github.com/pytorch/executorch/pull/5527), [#5666](https://github.com/pytorch/executorch/pull/5666), [#7164](https://github.com/pytorch/executorch/pull/7164), [#10062](https://github.com/pytorch/executorch/pull/10062), [#10097](https://github.com/pytorch/executorch/pull/10097), [#10108](https://github.com/pytorch/executorch/pull/10108), [#16119](https://github.com/pytorch/executorch/pull/16119), [#22760](https://github.com/pytorch/executorch/pull/22760) |
| unpolar | **częściowa**: KV unpolar to tylko 12,6 MB w F16 (6 warstw attention), więc Q8_0 zdjęłoby ok. 5,9 MB; ExecuTorch pokazuje, jak nie stracić przy tym szybkiego prefillu (dekwantyzacja kafla i GEMM), ale dryf musi zmieścić się w 0,01 (karta O11) |

**Problem.** KV cache rośnie liniowo z kontekstem, a w ExecuTorch przy modelu fp32 jest w fp32. Kwantyzacja do int8 zmniejsza go prawie czterokrotnie, ale ktoś musi kwantyzować nowe wiersze, a attention musi czytać int8 bez kopii całego cache.

**Mechanizm.**

1. [#5664](https://github.com/pytorch/executorch/pull/5664): `QuantizedKVCache` trzyma `k_cache` i `v_cache` int8 [B, S, H, D] oraz skalę fp32 i zero point int8 na każdą parę (token, głowa) jako bufory. [#5527](https://github.com/pytorch/executorch/pull/5527) dodał op zapisu w miejscu: „ton of copies due to functionalization - mutable buffer support without such custom inplace ops will results in giant copies at the end” ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)).
2. [#5666](https://github.com/pytorch/executorch/pull/5666): SDPA na całym cache zdekwantyzowanym do fp32 przy każdym wywołaniu. [#7164](https://github.com/pytorch/executorch/pull/7164) wpisuje do tej kopii bieżące K/V w fp32 („Dont quantize the current token for attention”).
3. [#10062](https://github.com/pytorch/executorch/pull/10062): `QuantizedSDPA` ustawia `return_float_values = False`, kwantyzuje Q dynamicznie per token do int8 i woła `custom_quantized_sdpa`; Q·Kᵀ liczy kernel torchao `get_int8_a_int8_b_channelwise_qmatmul`. Bieżący token jest wtedy już skwantyzowany.
4. [#10097](https://github.com/pytorch/executorch/pull/10097) i [#10108](https://github.com/pytorch/executorch/pull/10108): dla P·V przy `m > 4` wierszach kafel V jest dekwantyzowany do scratch wątku i mnożony przez `cpublas::gemm`; przy decode zostaje kernel fp32 × int8 (`get_fp32_a_input_channelwise_8bit_b_f32_c_matmul`).
5. [#16119](https://github.com/pytorch/executorch/pull/16119): jeden scratch na wątek zamiast `std::vector` przy każdym kaflu. [#22760](https://github.com/pytorch/executorch/pull/22760): „Dequantize multi-row int8 Q and K into per-thread scratch on Apple and use the platform BLAS for QK as the Apple library is very performant, more so than ET's INT8 path. Decode and non-Apple platforms keep the existing int8 dot-product kernel as it beats the Eigen path.”

W HEAD (`op_sdpa_impl.h`) warunek Apple to `#if defined(__APPLE__)`, `gemm_uses_blas()` i `qSplitSize > 4`; softmax i akumulacja zostają w fp32.

**Efekt.**

- PR #10097: „This improves prefill to 121 from 80 but degrades decode.” (bez sprzętu, modelu i jednostki).

**Koszty i ograniczenia.** Kwantyzacja nowych K/V i Q przy każdym wywołaniu oraz dekwantyzacja kafli w prefillu. Na wiersz (token, głowa) przypada D bajtów plus 5 bajtów skali i zero pointu. Interpretacja: buildy OSS CMake linkują Eigen BLAS, a warunek patrzy tylko na `__APPLE__`, więc iOS z CMake weźmie ścieżkę dekwantyzacji z Eigen, którą #22760 uznaje za wolniejszą od kernela int8.

**Jak przenieść do innych silników.** Kafel kwantyzowanego KV w prefillu dekwantyzować do scratch wątku i mnożyć GEMM-em, a kernele int8 zostawić dla decode z kilkoma wierszami.

**Przydatność dla unpolar.** Częściowa. KV trzyma tylko 6 warstw attention: 12,6 MB w F16. Q8_0 kosztuje 1,0625 B na wartość, więc K i V w Q8_0 to ok. 6,7 MB, czyli ok. 5,9 MB marginesu. W b12110 kwantyzowany KV przenosi jednak prefill attention z kafelkowego flash attention na wolniejszy kernel `one_chunk`. ExecuTorch pokazuje wyjście: w prefillu dekwantyzować kafel i liczyć GEMM, tak jak llama.cpp już robi z kaflami F16. Kroki:

1. Karta O11: w stockowym b12110 ustawić `type_k` i `type_v` na `GGML_TYPE_Q8_0` i zmierzyć na iPhone Air trzy świeże procesy: pik `phys_footprint`, ms na element i odczyty w granicy 0,01.
2. Jeśli czas wyraźnie rośnie, w kopii llama.cpp (karta O12) dekwantyzować kafel Q8_0 do F32 w ścieżce kafelkowej i powtórzyć pomiar.
3. Zyskany margines wydać na `n_ubatch` 128 (karta O10).

### T24. Wagi i aktywacje fp16 i bf16 na CPU: XNNPACK, BFDOT i KleidiAI

![T24: Wagi i aktywacje fp16 i bf16 na CPU: XNNPACK, BFDOT i KleidiAI](pytorch--executorch/t24.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`5e7efe6070ed`](https://github.com/pytorch/executorch/commit/5e7efe6070ed78e581b8389722cc443820b3a656) kernel dot bf16 z ATen, [`248ba52567c5`](https://github.com/pytorch/executorch/commit/248ba52567c54246b7859cf3ddcc96637f999f4f) bf16 w buildzie i wybór w runtime, [`a5994ac9e271`](https://github.com/pytorch/executorch/commit/a5994ac9e2715c3fbb1900a1b8fefb2bbee49b32) wagi fp16 zapisane jako fp16, [`411a01e1b9e4`](https://github.com/pytorch/executorch/commit/411a01e1b9e4054a2168909a4fe1971ac5a95dbf) aktywacje bf16 i fp16 w SDPA, [`4019e4c0addc`](https://github.com/pytorch/executorch/commit/4019e4c0addc6eda8e1af6cf4c4fac5d02684720) bf16 FC w XNNPACK, [`a886f38702c1`](https://github.com/pytorch/executorch/commit/a886f38702c1ac6dbf0c94d39c85965957f63512) revert, [`d29706ab8cf7`](https://github.com/pytorch/executorch/commit/d29706ab8cf7de53e566271fa33e91876f321789) ponowne wprowadzenie, [`32fb20652393`](https://github.com/pytorch/executorch/commit/32fb206523934e6f59750affc8a0d1f94288cfad) GEMM BF16 z KleidiAI dla prefillu SDPA, [`1c4a684a9934`](https://github.com/pytorch/executorch/commit/1c4a684a99345c5fe277c79118bcc9e067ea9c9a) XNNPACK z kernelami BF16 |
| PR | [#5245](https://github.com/pytorch/executorch/pull/5245), [#5251](https://github.com/pytorch/executorch/pull/5251), [#9753](https://github.com/pytorch/executorch/pull/9753), [#20611](https://github.com/pytorch/executorch/pull/20611), [#21409](https://github.com/pytorch/executorch/pull/21409), [#21465](https://github.com/pytorch/executorch/pull/21465), [#21493](https://github.com/pytorch/executorch/pull/21493), [#22886](https://github.com/pytorch/executorch/pull/22886), [#25855](https://github.com/pytorch/executorch/pull/25855) |
| unpolar | **brak**: wagi muszą zostać Q8_0, a fp16 i bf16 zajmują 2 bajty na wagę; na rdzeniach Apple XNNPACK liczy BF16 przez FP32, a aktywacje bf16 zmieniają wynik (+0,82% perplexity w PR #20611) |

**Problem.** Wagi fp16 lub bf16 są o połowę mniejsze niż fp32, ale CPU nie zawsze ma dla nich natywne instrukcje. Bez nich runtime konwertuje wszystko do fp32 albo spada do kerneli skalarnych.

**Mechanizm.**

1. `kernels/optimized/blas/BlasKernel.cpp`: dot i GEMV bf16 z ATen ([#5245](https://github.com/pytorch/executorch/pull/5245)), 8 akumulatorów fp32x4, z `vbfdotq_f32` przy obsłudze BF16 ([#5249](https://github.com/pytorch/executorch/pull/5249)). Od [#5251](https://github.com/pytorch/executorch/pull/5251) ścieżkę wybiera w runtime `cpuinfo_has_arm_bf16()`. Half nie ma tu szybkiej ścieżki: `gemm` dla Half idzie przez ogólne `gemm_impl`.
2. XNNPACK fp16: przed [#9753](https://github.com/pytorch/executorch/pull/9753) wagi leżały w pliku jako fp32 i były konwertowane przy ładowaniu („we lose the benefit of the smaller .pte file”); teraz są zapisane jako `xnn_datatype_fp16`.
3. XNNPACK bf16: jest tylko FC `bf16_bf16_f32`, więc [#21409](https://github.com/pytorch/executorch/pull/21409) daje wyjście fp32 i `xnn_define_convert` do bf16 (revert [#21465](https://github.com/pytorch/executorch/pull/21465) bez podanego powodu, powrót w [#21493](https://github.com/pytorch/executorch/pull/21493)). Softmax ([#24805](https://github.com/pytorch/executorch/pull/24805)) i mean ([#24746](https://github.com/pytorch/executorch/pull/24746)) liczą się w fp32 między konwersjami.
4. SDPA bf16 ([T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa)): [#20611](https://github.com/pytorch/executorch/pull/20611) zaczął od zapasowego GEMM („Apple's Accelerate doesn't support BF16 gemms as far as I can tell”). [#21789](https://github.com/pytorch/executorch/pull/21789) dodał kernele bf16 → fp32 z BFDOT, a [#22886](https://github.com/pytorch/executorch/pull/22886) kieruje prefill do GEMM BF16 z KleidiAI (SME2, gdy `cpuinfo_has_arm_sme2()`, inaczej NEON BF16). Decode zostaje na BFDOT, softmax i akumulacja w fp32.

**Efekt.**

- PR #9753 (Llama 3.2): plik .pte „5468937344” → „2997443712” bajtów.
- PR #20611 (M4 Max, wikitext, perplexity f32 | bf16 | różnica): „| 26.453 | 26.671 | +0.22 (+0.82%) |”; SDPA qwen3-1.7b na zapasowym GEMM: „| M4 Max | 1024 | Prefill | 76.930 | 1254.800 | 16.3× |”.
- PR #24746 (Apple M-series, 16 wątków, czas po / przed): „bf16 RMSNorm 1x128x2048 0.56x”.
- PR #25855 (M4 Max): „At this pin XNNPACK runs BF16 linear and convolution through FP32 on Apple cores.” PR #21789 i #22886 nie podają czasów.

**Koszty i ograniczenia.** Ścieżki BFDOT i rozszerzania do fp32 nie muszą zaokrąglać identycznie. Każda konwersja to kopia: „Each bf16 mean adds an fp32 copy of its input to the XNNPACK workspace (1 MiB for 1x128x2048)” (PR #24746). Starszy runtime nie wczyta nowego programu bf16, a plik tego nie oznacza (PR #24805).

**Jak przenieść do innych silników.** Wagi zapisywać w docelowym typie, a nie konwertować przy ładowaniu. Bez natywnej operacji trzymać dane w 16 bitach i liczyć w fp32 z konwersją na krawędziach. Kernel wybierać według cech CPU raz, poza pętlą.

**Przydatność dla unpolar.** Brak. Reguła pozwala tylko na wagi Q8_0 (ok. 1,06 bajtu na wagę), więc fp16 i bf16 zwiększyłyby plik i ruch pamięci. Aktywacje bf16 nie mają na rdzeniach Apple zmierzonego zysku, a zmieniają wynik, więc wymagałyby sprawdzenia granicy 0,01. KV cache w llama.cpp jest domyślnie już F16. Interpretacja: jedyny wspólny wątek to karta O11 (precyzja stanu rekurencyjnego 40,4 MB i KV): wzór „zapis w 16 bitach, softmax i akumulacja w fp32” pasuje do niej, ale ta technika niczego dla stanu nie mierzy.

### T25. op_linear przez CPUBlas: Eigen, Accelerate i MKL

![T25: op_linear przez CPUBlas: Eigen, Accelerate i MKL](pytorch--executorch/t25.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`192da3660a76`](https://github.com/pytorch/executorch/commit/192da3660a7604b09b226a3cb5771dbb5648e560) biblioteka optimized przykrywa portable, [`2b4e07805d35`](https://github.com/pytorch/executorch/commit/2b4e07805d35f061c1e50d7b722b2515b446a2a3) `op_mm` i `op_bmm` przez `cpublas::gemm`, [`33e13a23a138`](https://github.com/pytorch/executorch/commit/33e13a23a138cc2379ce26194b68d5a8eb09ed43) Eigen BLAS w CMake, [`260cf6fc1a04`](https://github.com/pytorch/executorch/commit/260cf6fc1a04cc7aca51da77dfd0fe759f2b0cf0) revert wariantów MKL z OpenMP, [`d73a653c000c`](https://github.com/pytorch/executorch/commit/d73a653c000c35428a73b85be636432aebe09f11) wprowadzenie `op_linear`, [`c9f2fd017b0e`](https://github.com/pytorch/executorch/commit/c9f2fd017b0e2ba602ff01060b1ecd72923bae21) Accelerate w buildach Buck dla Apple, [`1f697f06d2f8`](https://github.com/pytorch/executorch/commit/1f697f06d2f854b3f54d148c71cdf91a5da67f66) pakiet Swift tylko z `kernels_optimized`, [`95a1db5b797e`](https://github.com/pytorch/executorch/commit/95a1db5b797e4be6198cea2821069175fd9e61bd) bias w `op_linear`, [`1227757b61d0`](https://github.com/pytorch/executorch/commit/1227757b61d0646a5c0c9c8d45afa717b7710cf4) revert `SingleThreadedGemmGuard` dla MKL |
| PR | [#324](https://github.com/pytorch/executorch/pull/324), [#1721](https://github.com/pytorch/executorch/pull/1721), [#2670](https://github.com/pytorch/executorch/pull/2670), [#4906](https://github.com/pytorch/executorch/pull/4906), [#5243](https://github.com/pytorch/executorch/pull/5243), [#6603](https://github.com/pytorch/executorch/pull/6603), [#11226](https://github.com/pytorch/executorch/pull/11226), [#11210](https://github.com/pytorch/executorch/pull/11210), [#20521](https://github.com/pytorch/executorch/pull/20521) |
| unpolar | **brak**: unpolar już liczy wagi zdekwantyzowane do F32 przez `cblas_sgemm` z Accelerate; `op_linear` przyjmuje tylko wagi w typie aktywacji, a w buildach CMake idzie do jednowątkowego Eigen BLAS |

**Problem.** Operacje, których nie przejmie delegat (XNNPACK, Core ML i inne), liczą kernele CPU. Portable `linear` to `permute_copy` wag (fizyczna transpozycja) i osobne mnożenie, czyli kopia całej macierzy przy każdym wywołaniu.

**Mechanizm.**

1. [#324](https://github.com/pytorch/executorch/pull/324): biblioteka `kernels/optimized` zastępuje kernel portable, jeśli ma tę samą operację. [#1721](https://github.com/pytorch/executorch/pull/1721) liczy `mm` i `bmm` przez `cpublas::gemm`.
2. [#5243](https://github.com/pytorch/executorch/pull/5243): `op_linear` („directly implementing linear is much more efficient than permute_copy_out (materialize a transpose) followed by matmul”). W HEAD (`kernels/optimized/cpu/op_linear.cpp`) wyjście jest najpierw wypełniane biasem (`Vectorized::store` albo `memcpy` wiersza), potem idzie jedno `gemm(Transpose, NoTranspose, m, n, k, 1, W, k, in, k, beta, out, m)` z `beta = 1`, gdy był bias. Wagi są czytane jako transponowane w miejscu. Wejście, wagi i wyjście mają ten sam typ (`ET_SWITCH_REAL_TYPES_AND2` z Half i BFloat16).
3. `kernels/optimized/blas/CPUBlas.cpp` wybiera implementację w czasie kompilacji. Float i double idą do `cblas_sgemm`/`cblas_dgemm` z Accelerate tylko z `ET_BUILD_FOR_APPLE`, który ustawia wyłącznie build Buck ([#6603](https://github.com/pytorch/executorch/pull/6603), `lib_defs.bzl`). W CMake idą do fortranowego `sgemm_` z Eigen BLAS ([#2670](https://github.com/pytorch/executorch/pull/2670)); `kernels/optimized/CMakeLists.txt` dołącza go zawsze („Note for apple platform we can rely on Accelerate framework Will come back to this”). Wewnętrzne buildy x86 używają MKL. BFloat16 próbuje KleidiAI ([T24](#t24-wagi-i-aktywacje-fp16-i-bf16-na-cpu-xnnpack-bfdot-i-kleidiai)), Half idzie do ogólnego `gemm_impl`.

**Efekt.** PR #324 (wewnętrzny model transformer, aibench, sprzęt niepodany): „With optimized: ... (750 ms per iteration)”, „With portable: ... (1200 ms per iteration)”. Dla `op_linear` i dla wyboru Eigen kontra Accelerate commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** `eigen_blas` to zwykła biblioteka statyczna bez OpenMP i bez puli ExecuTorch, więc GEMM na tej ścieżce idzie na jednym wątku. Warianty z MKL i OpenMP cofnięto ([#4906](https://github.com/pytorch/executorch/pull/4906), bez podanego powodu), a `SingleThreadedGemmGuard` zniknął razem z aktualizacją pthreadpool ([#20521](https://github.com/pytorch/executorch/pull/20521), [T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)).

**Jak przenieść do innych silników.** Linear jako jedno wywołanie GEMM z flagą transpozycji, bez kopii wag, a bias wpisany do wyjścia przed GEMM z `beta = 1`. Wybór BLAS-u producenta powinien być jawny w każdym systemie budowania, bo inaczej build open source cicho używa wolniejszej biblioteki.

**Przydatność dla unpolar.** Brak. Backend BLAS w llama.cpp już robi to samo dla każdego mnożenia od 32 tokenów: dekwantyzuje Q8_0 do F32 i woła `cblas_sgemm` z Accelerate z flagą transpozycji, bez kopii transponowanej macierzy. `op_linear` nie przyjmuje wag Q8_0 z aktywacjami F32, a w buildach CMake (także w pakiecie Swift) używa Eigen BLAS zamiast Accelerate. Interpretacja: przy porównaniach z ExecuTorch na iPhonie trzeba pamiętać, że model z linearami poza XNNPACK liczy je w OSS na jednym wątku Eigen.

### T26. Wektoryzacja i szybkie ścieżki indeksowania w kernelach portable

![T26: Wektoryzacja i szybkie ścieżki indeksowania w kernelach portable](pytorch--executorch/t26.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`2b9057036779`](https://github.com/pytorch/executorch/commit/2b9057036779b2b2fbef17b834976d02376a2892) wprowadzenie `BroadcastIndexesRange`, [`89a0bdf060d0`](https://github.com/pytorch/executorch/commit/89a0bdf060d09e75f8db522e5d5199ba20ed017a) tani przypadek bez broadcastu, [`208a341e0b04`](https://github.com/pytorch/executorch/commit/208a341e0b04e835c3111d45dce8076c2291bfed) ścieżka dla jednego typu danych, [`9ea93134bb05`](https://github.com/pytorch/executorch/commit/9ea93134bb05e96d21580d5c65f790602d0e8b41) `memcpy` w `copy_`, [`4c35fe04477e`](https://github.com/pytorch/executorch/commit/4c35fe04477efb99b2f2c1da7402de8f08c3129c) wektoryzacja `elementwise_util`, [`c6c361653503`](https://github.com/pytorch/executorch/commit/c6c36165350389067120054a0a1a7d44fcba2be3) revert, [`6bc9fc1d895f`](https://github.com/pytorch/executorch/commit/6bc9fc1d895febe0f7812e9a091e4cfdbc5c41d4) ponowne wprowadzenie, [`fc6855d1e397`](https://github.com/pytorch/executorch/commit/fc6855d1e3971f793a7e2a5694c73c1615208f23) skalarny LayerNorm dla N < 256, [`92e6a4ced262`](https://github.com/pytorch/executorch/commit/92e6a4ced262f982d7b341ea932a6d36a2a0dadd) ręczny NEON zamiast vDSP w obróbce obrazu, [`902fcf5e3f5c`](https://github.com/pytorch/executorch/commit/902fcf5e3f5ca7a29e259f7a7d6f25c5b57ee97a) poprawka flagi SLEEF, [`256f7779b1e1`](https://github.com/pytorch/executorch/commit/256f7779b1e1b50c83ca7579bbace25fde31ddde) kopie blokami w `repeat` i `expand_copy` |
| PR | [#8864](https://github.com/pytorch/executorch/pull/8864), [#9298](https://github.com/pytorch/executorch/pull/9298), [#9388](https://github.com/pytorch/executorch/pull/9388), [#10487](https://github.com/pytorch/executorch/pull/10487), [#9432](https://github.com/pytorch/executorch/pull/9432), [#11536](https://github.com/pytorch/executorch/pull/11536), [#11912](https://github.com/pytorch/executorch/pull/11912), [#18636](https://github.com/pytorch/executorch/pull/18636), [#20137](https://github.com/pytorch/executorch/pull/20137), [#22442](https://github.com/pytorch/executorch/pull/22442), [#25981](https://github.com/pytorch/executorch/pull/25981) |
| unpolar | **częściowa**: ggml ma już ręczny NEON dla operacji elementwise, więc mechanizm się nie przenosi; przenosi się kontrola, czy build iOS naprawdę wektoryzuje pętle poza GEMM, bo w ExecuTorch ścieżka wektorowa dwa razy się po cichu nie włączała |

**Problem.** Kernele portable ExecuTorch są pisane skalarnie, z pełnym przeliczaniem współrzędnych przy broadcaście i osobną instancją dla każdej kombinacji typów. Optimized miały ręczne kopie najczęstszych operacji, ale każda dodatkowa kopia to kod do utrzymania.

**Mechanizm.**

1. Indeksowanie: `BroadcastIndexesRange<N>` ([#8864](https://github.com/pytorch/executorch/pull/8864), `kernels/portable/cpu/util/broadcast_indexes_range.h`) zwraca `[out_idx, in0_idx, ...]` przyrostowo, z przeniesieniem na małym liczniku wymiarów, bez dzielenia i modulo na element. Bez broadcastu sprawdza to raz przy tworzeniu iteratora i zostawia „a highly-predictable branch inside the loop” ([#9298](https://github.com/pytorch/executorch/pull/9298)).
2. Wektoryzacja: kernele optimized biorą nagłówki `at::vec` z PyTorch ([#8322](https://github.com/pytorch/executorch/pull/8322)). W `elementwise_util.h` ścieżka dla jednego typu danych ([#9388](https://github.com/pytorch/executorch/pull/9388)) i wektorowa ([#9432](https://github.com/pytorch/executorch/pull/9432); revert [#11536](https://github.com/pytorch/executorch/pull/11536) „These broke some internal tests”, powrót [#11912](https://github.com/pytorch/executorch/pull/11912)) działają tak: lambda operacji z parametrami `auto` (np. `[](auto x, auto y){ return x * y; }`) przyjmuje też `Vectorized<CTYPE>`. Gdy wejścia mają układ wyjścia, każdy kawałek `parallel_for` ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)) robi skalarny wstęp do wyrównania, pętlę `loadu`/`store` i skalarną końcówkę. W debugu wstęp i końcówka też używają `Vectorized`, więc krótkie testy sprawdzają lambdę wektorową.
3. Szybkie ścieżki układu: `memcpy` w `copy_` dla ciągłych tensorów ([#10487](https://github.com/pytorch/executorch/pull/10487)), kopie blokami z podwajaniem w `repeat` i `expand_copy` ([#25981](https://github.com/pytorch/executorch/pull/25981)), skalarny LayerNorm dla wierszy krótszych niż 256 ([#18636](https://github.com/pytorch/executorch/pull/18636)).
4. Pułapki buildu: [#22442](https://github.com/pytorch/executorch/pull/22442) naprawił nazwę flagi w buildzie Buck dla ARM, przez którą „the SLEEF path was never enabled” (`Vectorized<float>::exp()` bez `Sleef_expf4_u10`). [#20137](https://github.com/pytorch/executorch/pull/20137) zastąpił vDSP ręcznym NEON (`vld4q_u8`, `vfmaq_f32`) w obróbce obrazu. Ręczny NEON dla iOS w kernelu Gated DeltaNet, gdzie Clang 21 nie zwektoryzował pętli, opisuje [T9](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill).

**Efekt.**

- PR #9388 (M1 MacBook Pro, `mul` 3000×2000, 1000 wykonań, 2 wątki, ms): „Previous diff: 8295, 8187, 8139 / This diff: 2953, 2806, 2861”.
- PR #10487 (bufor (2,10,1024,1024)): „S23, average of 50 runs, time in copy_: 4.1ms vs 22.3ms”, „This is approximately a ~5.5x speedup of the copy operator”.
- PR #18636 (x86_64, model trackpad, 1 wątek): „4,826 us | 8,818 us | 3,929 us | 2.24x” (portable, stary optimized, nowy optimized).
- PR #25981 (AMD EPYC Genoa, ms): „`[1,1,2048,256]` × `[1,8,1,1]` | 1.491 → 0.646 (2.31×)”.
- PR #20137 (obraz na CPU): „CPU rows n=120 median=1.19x min=0.98x max=1.86x”.

**Koszty i ograniczenia.** Ścieżka wektorowa wymaga `ET_USE_PYTORCH_HEADERS`, więc nie ma jej w osadzonym buildzie portable. Wejścia o różnych typach idą przez skalarne konwertery, a nieciągłe przez `BroadcastIndexesRange`. Każda szybka ścieżka to przypadek szczególny z ogólnym zapasem. SIMD może przegrać ze skalarem dla krótkich wierszy (#18636).

**Jak przenieść do innych silników.** Jedna ogólna lambda dla skalara i wektora zamiast ręcznych kopii, iterator indeksów bez dzielenia, `memcpy` dla ciągłych kopii. Po każdej zmianie toolchainu albo flag trzeba sprawdzić w asemblerze, że ścieżka wektorowa naprawdę się kompiluje.

**Przydatność dla unpolar.** Częściowa. Operacje elementwise w ggml (`vec.h`) mają już jawny NEON pod `__ARM_NEON`, a GEMM-y idą do Accelerate, więc sam mechanizm niczego nie wnosi. Przenosi się doświadczenie z buildów: w ExecuTorch ścieżka wektorowa dwa razy się nie włączała (zła nazwa flagi SLEEF w buildzie Buck, pętle GDN pod Clang 21 na iOS). Build iOS unpolar ma `GGML_NATIVE=OFF` i nie ma `GGML_CPU_ARM_ARCH`, więc pętle pisane w nadziei na autowektoryzację są tam najbardziej narażone. Kroki:

1. Karta O06: zdeasemblować (`otool -tV`) `libggml-cpu.a` z XCFrameworka iOS i sprawdzić, czy pętle operacji poza MUL_MAT na ścieżce `qwen35` (Gated DeltaNet, `ssm_conv`, RMSNorm, softmax, SiLU) mają instrukcje wektorowe (`fmla.4s`), czy skalarne (`fmadd s`).
2. Profilerem Instruments zmierzyć na iPhone Air udział tych operacji w czasie elementu.
3. Jeśli gorąca pętla jest skalarna, dopisać NEON w kopii llama.cpp (karty O08 i O12) i zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 (inne zaokrąglenia FMA mogą je przesunąć).

### T27. Kwantyzacja poza GEMM: embedding 8, 4 i 2-bit, NEON quantize i choose_qparams

![T27: Kwantyzacja poza GEMM: embedding 8, 4 i 2-bit, NEON quantize i choose_qparams](pytorch--executorch/t27.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`e9737d0ff470`](https://github.com/pytorch/executorch/commit/e9737d0ff47000380ba06489fdcfcfc20e659885) grupowa kwantyzacja tabeli embedding w eksporcie, [`638bc0a61821`](https://github.com/pytorch/executorch/commit/638bc0a61821a8e5e7b3497d34640b049fbec040) wprowadzenie `embedding_byte`, [`65eee43a4a9c`](https://github.com/pytorch/executorch/commit/65eee43a4a9cb8af13861ef3877af1ecb3af0128) skale per grupa w `embedding_byte`, [`3b31eff785c9`](https://github.com/pytorch/executorch/commit/3b31eff785c9790a6dd6143b19d50da3a22b4f2e) embedding 4-bit, [`d63b35240094`](https://github.com/pytorch/executorch/commit/d63b35240094fabb99533fc5e24a3e306605965c) embedding 2-bit, [`ed264febb85b`](https://github.com/pytorch/executorch/commit/ed264febb85b1294920f5ef3be198a7cb62c6835) równoległe `choose_qparams`, [`b433278ec47a`](https://github.com/pytorch/executorch/commit/b433278ec47a2ff9274fc456b62a0511a941dee7) `quantize` na NEON, [`be741ad77862`](https://github.com/pytorch/executorch/commit/be741ad77862960e012c0020d95acf033cbc7e63) wielowątkowe `quantize`, [`e2323a0dc6eb`](https://github.com/pytorch/executorch/commit/e2323a0dc6eb56ababf02f1b268e8b4718564105) wspólne minimum i maksimum w jednym przejściu |
| PR | [#1815](https://github.com/pytorch/executorch/pull/1815), [#1782](https://github.com/pytorch/executorch/pull/1782), [#1864](https://github.com/pytorch/executorch/pull/1864), [#3050](https://github.com/pytorch/executorch/pull/3050), [#5800](https://github.com/pytorch/executorch/pull/5800), [#15767](https://github.com/pytorch/executorch/pull/15767), [#15768](https://github.com/pytorch/executorch/pull/15768), [#15769](https://github.com/pytorch/executorch/pull/15769), [#22759](https://github.com/pytorch/executorch/pull/22759) |
| unpolar | **brak**: llama.cpp robi to samo dla Q8_0 (`get_rows` dekwantyzuje tylko wybrane wiersze, `quantize_row_q8_0` ma NEON i dzieli wiersze między wątki), a tabele 4- i 2-bit łamią regułę Q8_0 |

**Problem.** Wokół kwantyzowanego GEMM zostaje praca, której delegat nie przejmuje: wyszukiwanie wierszy w tabeli embedding (u małych modeli z dużym słownikiem to duża część wag) oraz dynamiczna kwantyzacja aktywacji, czyli wyznaczenie skali i zera (`choose_qparams`) i zamiana fp32 na int8 dla każdego tokenu. Przy długim prefillu te operacje rosną z liczbą tokenów × hidden.

**Mechanizm.**

1. Embedding ([#1782](https://github.com/pytorch/executorch/pull/1782), [#1864](https://github.com/pytorch/executorch/pull/1864), [#3050](https://github.com/pytorch/executorch/pull/3050), [#5800](https://github.com/pytorch/executorch/pull/5800)): tabela int8, int4 albo int2 ze skalą (i opcjonalnym zerem) na wiersz lub grupę. Kernel w `kernels/quantized/cpu/op_embedding.cpp` przechodzi po indeksach i dekwantyzuje tylko wybrane wiersze do wyjścia fp32, fp16 albo bf16. To op CPU, nie XNNPACK.
2. `choose_qparams` per token: od [#15767](https://github.com/pytorch/executorch/pull/15767) `parallel_for` po tokenach (grain 1), gdy tensor ma co najmniej 512 elementów (`MIN_ELEMENTS_FOR_PARALLEL`). [#22759](https://github.com/pytorch/executorch/pull/22759) liczy minimum i maksimum w jednym przejściu (`vec_minmaxf`, cztery niezależne tory) „with a narrowly scoped Clang vectorization hint for NEON/SSE2 targets and no fast-math requirement”.
3. `quantize` ([#15768](https://github.com/pytorch/executorch/pull/15768), [#15769](https://github.com/pytorch/executorch/pull/15769)): `quantize_arm<T>` w `op_quantize.cpp` bierze 8 liczb na iterację: `vmulq_f32` przez odwrotność skali, `vcvtnq_s32_f32` (zaokrąglenie do najbliższej parzystej), zwężenie do int16, dodanie zera z nasyceniem, obcięcie i zwężenie do int8 lub uint8. Duże tensory dzieli między wątki ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)).

**Efekt.** Commity i PR nie podają pomiarów. PR #15767 podaje tylko powód: „When doing prefill for quantized kv cache, with large prefill length, parallelizing this op helps.”

**Koszty i ograniczenia.** Kernel embedding jest skalarny i działa poza delegatem; tied embeddings potrzebują osobnej ścieżki współdzielenia. `quantize` nie używa klasy `Vectorized`, bo „the equivalent APIs dont exist in Vectorize class” (PR #15768). Skala dla całego tensora (per-tensor) jest liczona na jednym wątku.

**Jak przenieść do innych silników.** Kwantyzowaną tabelę embedding czytać tylko w wybranych wierszach. Wyznaczanie skal i kwantyzację aktywacji dzielić po tokenach, bo każdy token ma własną skalę, a minimum i maksimum liczyć w jednym przejściu.

**Przydatność dla unpolar.** Brak. `token_embd` w Q8_0 llama.cpp czyta przez `get_rows`, który dekwantyzuje tylko wiersze z ubatcha, a zmapowane strony tabeli są czyste i nie wchodzą do `phys_footprint`. Tabele 4- i 2-bit to kwantyzacja poniżej Q8_0, której reguła zabrania. Dynamiczna kwantyzacja aktywacji pojawi się dopiero na ścieżce karty O07 (bez BLAS-u), a tam `ggml_compute_forward_mul_mat` już dzieli wiersze aktywacji między wątki i woła `quantize_row_q8_0` z NEON. Interpretacja: skala Q8_0 liczona jest na blok 32 wartości, a nie na token, więc fuzja min/max z #22759 nie ma tu odpowiednika do przeniesienia.

### T28. Kernele niskobitowe torchao: linear 1–8 bit i MoE FFN

![T28: Kernele niskobitowe torchao: linear 1–8 bit i MoE FFN](pytorch--executorch/t28.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`a809953b3aa6`](https://github.com/pytorch/executorch/commit/a809953b3aa6d838d74b27bf2f0514f67172c51d) wprowadzenie kerneli torchao w runnerze llama, [`1f5ca0c01e41`](https://github.com/pytorch/executorch/commit/1f5ca0c01e4199f6a1ac340a9862c618e393cbc4) GEMM int8 z torchao w SDPA, [`e81727ab39b9`](https://github.com/pytorch/executorch/commit/e81727ab39b9e3b3a5f34a5d55a7cc16cc7887d3) domyślnie wyłączone w buildzie, [`d4c78ab22c47`](https://github.com/pytorch/executorch/commit/d4c78ab22c47b510bdf4c82ba1bc523f44747633) kernele w XCFrameworku Apple, [`b623687705ff`](https://github.com/pytorch/executorch/commit/b623687705ff354d4a303a211426ca51e323c1e9) custom op `quantized_moe_ffn`, [`cb5e32fa8076`](https://github.com/pytorch/executorch/commit/cb5e32fa80769062a6ee34c5a210708d4c4e9f6d) w1 i w3 w jednym GEMM, [`9789eea32706`](https://github.com/pytorch/executorch/commit/9789eea327069b90ecb9fc7b250b340f49b237e2) flaga eksportu MoE, [`5c119448b03b`](https://github.com/pytorch/executorch/commit/5c119448b03b4d38dbf6705d574f14afcbc4086b) kernele w wheelu macOS arm64, [`d9b3e457ccd5`](https://github.com/pytorch/executorch/commit/d9b3e457ccd5db188fe659655609ae859554d519) build CMake dla MoE, [`a350a629c8ce`](https://github.com/pytorch/executorch/commit/a350a629c8ce38595137635d5f487dd7edcc3ebb) kernele w wheelu Linux aarch64 |
| PR | [#6195](https://github.com/pytorch/executorch/pull/6195), [#9933](https://github.com/pytorch/executorch/pull/9933), [#12779](https://github.com/pytorch/executorch/pull/12779), [#10963](https://github.com/pytorch/executorch/pull/10963), [#21533](https://github.com/pytorch/executorch/pull/21533), [#21538](https://github.com/pytorch/executorch/pull/21538), [#21540](https://github.com/pytorch/executorch/pull/21540), [#22187](https://github.com/pytorch/executorch/pull/22187), [#22547](https://github.com/pytorch/executorch/pull/22547), [#22300](https://github.com/pytorch/executorch/pull/22300) |
| unpolar | **częściowa**: wariant 8-bit to iloczyny int8 zamiast dekwantyzacji (karta O07) na wagach spakowanych już przy eksporcie, czyli bez repacku w pamięci; dla llama.cpp wymagałoby to nowego układu Q8_0 w pliku GGUF, a 1–7 bit i MoE nie mają zastosowania |

**Problem.** XNNPACK obsługuje wagi 4- i 8-bitowe w kilku stałych formatach ([T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8)). Eksperymenty z innymi szerokościami bitowymi i z modelami MoE potrzebowały kerneli CPU spoza delegata.

**Mechanizm.**

1. [#6195](https://github.com/pytorch/executorch/pull/6195) dodał submoduł `third-party/ao` i tryb `-qmode torchao:8da<x>w`. W HEAD `examples/models/llama/source_transformation/quantize.py` woła `Int8DynamicActivationIntxWeightConfig` z `weight_dtype=int<x>` (x od 1 do 8), skalą na grupę (`PerGroup`) albo na kanał i `intx_packing_format="opaque_torchao_auto"`. Wagi są więc pakowane przy eksporcie, a w pliku leży blob z nagłówkiem formatu (`packed_weights_header`), z którego kernel wybiera ukernel uniwersalny albo KleidiAI. Aktywacje są kwantyzowane dynamicznie do 8 bitów. Embedding ma osobny tryb `-E torchao:<bity>,<grupa>`. Przy wprowadzeniu: „Dynamic shape is not currently supported with torchao ops. Please use --disable_dynamic_shape.”
2. Quantized SDPA ([#9933](https://github.com/pytorch/executorch/pull/9933)): int8 Q × int8 K przez `get_int8_a_int8_b_channelwise_qmatmul`, potem attention fp32 × int8 V przez `get_fp32_a_input_channelwise_8bit_b_f32_c_matmul`, bez dekwantyzacji KV cache ([T23](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu)).
3. Build: od [#12779](https://github.com/pytorch/executorch/pull/12779) kernele trzeba włączyć (`EXECUTORCH_BUILD_TORCHAO=1`). [#10963](https://github.com/pytorch/executorch/pull/10963) dodał je do XCFrameworka, a [#22187](https://github.com/pytorch/executorch/pull/22187) i [#22300](https://github.com/pytorch/executorch/pull/22300) do wheeli arm64. x86 zostaje wyłączone, bo „the kernels need the Arm NEON dot product paths, and the portable fallback for the linear operator raises an error when called” (PR #22300).
4. MoE FFN ([#21533](https://github.com/pytorch/executorch/pull/21533), `extension/llm/custom_ops/op_moe.cpp`): router (softmax albo sigmoid i top-k) w C++, dla każdego eksperta GEMM przez `linear_8bit_act_xbit_weight::linear_operator`, w1 i w3 w jednym GEMM ([#21538](https://github.com/pytorch/executorch/pull/21538)), SwiGLU w miejscu, projekcja w dół i suma ważona. Gdy `linear_operator` ma jeden wątek, a pula więcej, eksperci idą równolegle przez `parallel_for(0, E, 1, ...)` ([T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu)). Bez kerneli torchao ścieżka referencyjna rozpakowuje wagi eksperta do fp32 i woła `cpublas::gemm`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** To osobny build i osobny format wag, domyślnie wyłączony od lipca 2025. Spakowany blob jest związany z formatem torchao, a nie z GGUF ani z XNNPACK. Ścieżka referencyjna MoE tworzy przy każdym wywołaniu pełne wagi eksperta w fp32. Aktywacje int8 skalowane per token są mniej dokładne niż fp32.

**Jak przenieść do innych silników.** Pakować wagi do układu kernela przy eksporcie i zapisywać w pliku z samoopisującym nagłówkiem. Kernel mapuje wtedy gotowy układ, bez kopii w pamięci przy ładowaniu. W MoE łączyć projekcje, które czytają to samo wejście (w1 i w3), i dzielić pracę po ekspertach, gdy kernel jest jednowątkowy.

**Przydatność dla unpolar.** Częściowa. Szerokości 1–7 bit łamią regułę Q8_0, a MoE nie dotyczy gęstego modelu 0,8B. Zostaje idea z wariantu 8-bit: iloczyny int8 × int8 (karta O07) na wagach, które leżą w pliku już w układzie kernela. W llama.cpp ten sam zysk daje repack Q8_0 do bloków `block_q8_0x4` (`ggml-cpu/repack.cpp`), ale robi to w pamięci anonimowej, którą unpolar wyklucza (`use_extra_bufts = false`). Interpretacja: odpowiednikiem „pakowania przy eksporcie” byłby GGUF z blokami Q8_0 już przeplecionymi, mapowany jak dziś. To nowy format pliku i łatka llama.cpp, więc wymaga zgody na zmianę artefaktu, a zysk na A19 jest niezmierzony. Kroki:

1. Karta O07, pomiar pułapu: na iPhone Air zbudować wariant z `dotprod` i `GGML_BLAS=OFF`, raz bez repacku i raz z `use_extra_bufts = true` (tylko do pomiaru). Zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01.
2. Karta O12: dopiero jeśli wariant z repackiem jest wyraźnie szybszy, przygotować w kopii llama.cpp odczyt przeplecionych bloków Q8_0 prosto z mapowanego GGUF i powtórzyć pomiar; pik nie może wzrosnąć wobec stockowego `b12110`.

### T29. Pamięć tymczasowa kerneli: temp allocator, cache alokacji i scratch planowany AOT

![T29: Pamięć tymczasowa kerneli: temp allocator, cache alokacji i scratch planowany AOT](pytorch--executorch/t29.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`98862f293421`](https://github.com/pytorch/executorch/commit/98862f2934211d836530527639899c136639b90a) reset temp allocatora po każdym opie i wywołaniu delegata, [`22591bd32c82`](https://github.com/pytorch/executorch/commit/22591bd32c8268b533724a95eacd62f83a3d27a5) temp allocator w `execute` delegatów, [`719b368c58d1`](https://github.com/pytorch/executorch/commit/719b368c58d136a543fcf176940a108a79cbc816) `KernelRuntimeContext::allocate_temp`, [`ce9c22dd4c68`](https://github.com/pytorch/executorch/commit/ce9c22dd4c68b60079a1f27b05ba085be17da14e) reset po każdym użyciu, [`c455f1b9fba2`](https://github.com/pytorch/executorch/commit/c455f1b9fba211c47591d89eb723e771afcb4775) 1 MB temp allocatora dla executora, [`7e1fefa72bc7`](https://github.com/pytorch/executorch/commit/7e1fefa72bc71c8865e833cb5856fafc7ae4294b) `CPUCachingAllocator`, [`44ae134fe0d7`](https://github.com/pytorch/executorch/commit/44ae134fe0d7d397459f76c1c31cbae119414fbe) scratch flash attention z temp allocatora, [`c21619991d48`](https://github.com/pytorch/executorch/commit/c21619991d485dbe6bbd42bd5a1ff2df364c4697) scratch delegatów planowany AOT |
| PR | [#1207](https://github.com/pytorch/executorch/pull/1207), [#1187](https://github.com/pytorch/executorch/pull/1187), [#3209](https://github.com/pytorch/executorch/pull/3209), [#13384](https://github.com/pytorch/executorch/pull/13384), [#13533](https://github.com/pytorch/executorch/pull/13533), [#16120](https://github.com/pytorch/executorch/pull/16120), [#16121](https://github.com/pytorch/executorch/pull/16121), [#21985](https://github.com/pytorch/executorch/pull/21985) |
| unpolar | **częściowa**: bufor BLAS z ledgera (26,9 MB) to dokładnie opisana tu pula poza planem, której rozmiaru nie widać w logu; sam mechanizm ExecuTorcha go jednak nie zmniejsza, robi to dopiero dekwantyzacja w plastrach |

**Problem.** Kernele potrzebują pamięci roboczej (scratch), której rozmiar zależy od kształtów, np. attention przy prefillu. Arena z [T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia) obejmuje tylko tensory grafu. `malloc` i `free` przy każdym wywołaniu kosztują czas, a stała pula wymaga, żeby ktoś znał jej rozmiar.

**Mechanizm.**

1. `MemoryManager` ma trzy alokatory: metody, planowaną pamięć i `temp_allocator`. Executor resetuje temp allocator po każdym opie i wywołaniu delegata ([#1207](https://github.com/pytorch/executorch/pull/1207): „we'll reset for every operator/delegate call”). Kernele biorą z niego pamięć przez `ctx.allocate_temp` ([#3209](https://github.com/pytorch/executorch/pull/3209)). [#13384](https://github.com/pytorch/executorch/pull/13384) dodał reset także przed pierwszą instrukcją, bo pozostałości z `init` rozbiły dokładnie dobraną pulę. Bez temp allocatora `Method::load` bierze `PlatformMemoryAllocator`, czyli przydział z warstwy platformy ([#13533](https://github.com/pytorch/executorch/pull/13533)).
2. `CPUCachingAllocator(max_size)` ([#16120](https://github.com/pytorch/executorch/pull/16120)) trzyma zwolnione bloki na listach według rozmiaru i oddaje je ponownie po `reset()`. Gdy zajętość przekroczy `max_size`, zwalnia wszystko. Runner LLM (`extension/llm/runner/llm_runner_helper.cpp`) daje `Module` taki alokator z limitem `1024 * 1024 * 10` („10MB”). [#16121](https://github.com/pytorch/executorch/pull/16121) bierze z niego scratch `cpu_flash_attention` ([T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa)), z zapasowym przydziałem na stercie.
3. [#21985](https://github.com/pytorch/executorch/pull/21985): delegat deklaruje `scratch_specs=[DelegateScratchSpec(nbytes=...)]` w `PreprocessResult`. `DelegateScratchSpecPass` dokleja do wywołania tensor `uint8` z czasem życia tego wywołania, więc planer kładzie scratch w arenie obok tensorów, które wtedy nie żyją, a delegat dostaje go przez `context.scratch_buffers()`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** PR #21985 nazywa dwie wady puli w czasie działania: „**The size is invisible** — nothing in the program says how much is needed, so an integrator runs the model, watches the high-water mark, and hard-codes the result” oraz „**Each is a single pool**”. `CPUCachingAllocator` może chwilowo przekroczyć `max_size`. Scratch planowany AOT działa tylko dla delegatów, które go zadeklarują, i nie jest dostępny w `init()`.

**Jak przenieść do innych silników.** Pamięć tymczasowa w trzech stopniach: jedna pula resetowana po każdym opie, cache bloków z górnym limitem, a najlepiej rozmiar zadeklarowany przy planowaniu, żeby scratch dzielił miejsce z martwymi aktywacjami, a pik był znany przed pierwszym wywołaniem.

**Przydatność dla unpolar.** Częściowa. W b12110 poza planowanym buforem obliczeń są dwie takie pule. Backend CPU trzyma `work_data` (`new uint8_t[cplan.work_size]`, rośnie do maksimum po węzłach grafu). Backend BLAS trzyma całą macierz wag w F32, czyli pozycję „Accelerate scratch 26,9 MB” z ledgera ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Żadnej z nich nie ma w logu `compute buffer size`, a obie idą przez libmalloc, nie przez `vm_allocate` ([raport llama.cpp, T11](ggml-org--llama.cpp.md#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)). Interpretacja: odpowiednik #21985 w ggml, czyli zdekwantyzowana waga jako tensor planowany przez ggml-alloc, oszczędziłby najwyżej tę część 9,9 MB bufora obliczeń, która w chwili mnożenia jest martwa, bo sama waga żyje przez całe mnożenie. Kroki:

1. W kopii b12110 logować obok `compute buffer size` maksymalne `work_size` backendu CPU i rozmiar `work_data` BLAS-u dla `n_ubatch` 64 i 128, najpierw na Macu w buildzie CPU, potem na iPhonie.
2. Karta O12: ograniczyć bufor BLAS-u dekwantyzacją i `cblas_sgemm` w plastrach wierszy wyjścia ze stałym buforem, przydzielanym przez `ggml_aligned_malloc` (krok z raportu llama.cpp, T16). Zmierzyć na iPhone Air trzy świeże procesy: pik `phys_footprint`, ms na element i odczyty w granicy 0,01. Interpretacja: spadek piku nie przekroczy 26,9 MB minus rozmiar plastra.

### T30. Wagi poza programem i deduplikacja: pliki .ptd, NamedDataMap i dedup stałych

![T30: Wagi poza programem i deduplikacja: pliki .ptd, NamedDataMap i dedup stałych](pytorch--executorch/t30.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`3e9993011132`](https://github.com/pytorch/executorch/commit/3e9993011132f3bb751b338eb9d1b7e9e355ca6e) hasz bufora w deduplikacji stałych, [`32d842bed63c`](https://github.com/pytorch/executorch/commit/32d842bed63c53201194fcdb95fc56c574f66e2c) `external_constants`: stałe w osobnym pliku, [`13b5605833e0`](https://github.com/pytorch/executorch/commit/13b5605833e08d1f8faede09b0015f28565e42a4) `NamedDataStore`, [`5669cca6818b`](https://github.com/pytorch/executorch/commit/5669cca6818b9fc82def140157f2e3beecaaf94f) `PteDataMap` dla delegatów, [`650b32f4fa67`](https://github.com/pytorch/executorch/commit/650b32f4fa677d35b27e37f8be18fb100cc58739) wagi bazowe w .ptd, LoRA w .pte, [`fd5f94619cfc`](https://github.com/pytorch/executorch/commit/fd5f94619cfc0d3b07cbe48c62070d2bca3eb947) dedup blobów delegatów, [`922adad72167`](https://github.com/pytorch/executorch/commit/922adad721670ddc17841b0cb2e960ba243cda87) cache wag po FQN między metodami (CUDA), [`cef2de7db2cc`](https://github.com/pytorch/executorch/commit/cef2de7db2ccc1d745fd1ce1eb57f20c31655ff7) jeden delegat dla powtarzanych wywołań |
| PR | [#1185](https://github.com/pytorch/executorch/pull/1185), [#7193](https://github.com/pytorch/executorch/pull/7193), [#8719](https://github.com/pytorch/executorch/pull/8719), [#8960](https://github.com/pytorch/executorch/pull/8960), [#13268](https://github.com/pytorch/executorch/pull/13268), [#14564](https://github.com/pytorch/executorch/pull/14564), [#18901](https://github.com/pytorch/executorch/pull/18901), [#24127](https://github.com/pytorch/executorch/pull/24127) |
| unpolar | **brak**: unpolar ma jeden plik GGUF, jeden kontekst i jeden graf, bez adapterów LoRA i bez wielu programów, więc nie ma czego deduplikować |

**Problem.** Gdy kilka programów albo metod używa tych samych wag (model bazowy z adapterami LoRA, osobne metody prefill i decode), każdy .pte niesie własną kopię na dysku, a każda metoda może ładować własną kopię do pamięci.

**Mechanizm.**

1. Plik .ptd: pass z [#7193](https://github.com/pytorch/executorch/pull/7193) oznacza stałe nazwą pliku, a serializacja zapisuje je do FlatTensor `.ptd` z kluczami FQN. W runtime `NamedDataMap::get_data(key)` zwraca `FreeableBuffer` z `DataLoader` (mmap albo odczyt pliku), a `Module` przyjmuje `data_files`.
2. Delegaty: `NamedDataStore` ([#8719](https://github.com/pytorch/executorch/pull/8719): „Keys are unique ... Different keys can point to the same data”), `PteDataMap` z dostępem po kluczu przy `init` ([#8960](https://github.com/pytorch/executorch/pull/8960)) i `MergedDataMap` dla kilku plików. [#13268](https://github.com/pytorch/executorch/pull/13268): wagi bazowe trafiają do .ptd, a wagi LoRA zostają w .pte.
3. Deduplikacja przy zapisie: emiter trzyma mapę z haszu bufora na indeks ([#1185](https://github.com/pytorch/executorch/pull/1185); wcześniej porównania O(n²), „especially if we have more than one ExecutionPlan”), więc identyczne bajty trafiają do pliku raz. [#14564](https://github.com/pytorch/executorch/pull/14564) robi to samo z blobami delegatów.
4. Współdzielenie w pamięci wymaga backendu: cache spakowanych wag XNNPACK ([T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)), wspólny kontekst QNN albo cache wag po FQN w CUDA ([#18901](https://github.com/pytorch/executorch/pull/18901)). [#24127](https://github.com/pytorch/executorch/pull/24127) pozwala jednemu delegatowi obsłużyć powtarzane wywołania tego samego modułu.

**Efekt.**

- PR #18901 (CUDA, Qwen3.5 MoE z metodami prefill i decode): „Qwen3.5 MoE peaked at ~35 GB, making it impossible to run on a single 24 GB GPU (e.g., 4090).” → „Peak GPU memory: 35.4 GB → 17.6 GB (-50%)”.
- PR #24127 (NVIDIA Jetson, TensorRT, krok wołany 10 razy): „load time 435 ms to 74 ms, memory 1060 MiB to 284 MiB, with the same outputs and speed.”

**Koszty i ograniczenia.** Drugi plik trzeba dostarczyć i trzymać w zgodzie z programem, a klucze muszą być unikalne między plikami. Dedup działa tylko na identycznych bajtach. Współdzielenie w pamięci zależy od backendu, a #24127 nie jest bezpieczne dla backendów trzymających wskaźniki argumentów w uchwycie.

**Jak przenieść do innych silników.** Wagi trzymać w osobnym, wyrównanym pliku z kluczami nazw, przy zapisie deduplikować po haszu zawartości, a w runtime wiązać wszystkie grafy z jednym buforem na wagę.

**Przydatność dla unpolar.** Brak. `pico-t` to jeden GGUF (575 619 136 bajtów) mapowany przez jeden `llama_context`. GGUF już oddziela wagi od kodu ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)), a przy wagach wiązanych `qwen35.cpp` w b12110 tworzy macierz wyjściową z `token_embd` (`TENSOR_DUPLICATED`), więc w pliku jest jedna kopia. Problem wielu metod rozwiązuje w llama.cpp jeden kontekst ([T16](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode)).

### T31. Pierwsze uruchomienie: jawne load_method, warmup i cache skompilowanych artefaktów

![T31: Pierwsze uruchomienie: jawne load_method, warmup i cache skompilowanych artefaktów](pytorch--executorch/t31.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`9a53ffec68fc`](https://github.com/pytorch/executorch/commit/9a53ffec68fc9b30b0e52188b0eea572e4f662fd) wprowadzenie jawnego `load_method`, [`a5add5f2b5ed`](https://github.com/pytorch/executorch/commit/a5add5f2b5edd702c6ef46d6b4d10a16cdc94580) ładowanie poza wątkiem UI, [`ebdb152aba54`](https://github.com/pytorch/executorch/commit/ebdb152aba547f17ef2952d105658e16afb70a0b) zapis i odczyt `VkPipelineCache`, [`6cb5726b598d`](https://github.com/pytorch/executorch/commit/6cb5726b598d29de8cb82de8c3a2ac6ac50f5312) jeden `Program` dla kilku `Module`, [`660ef7761087`](https://github.com/pytorch/executorch/commit/660ef7761087668e78d9ec97d500b1c6cd486983) warmup runnera Llama, [`04669a19b559`](https://github.com/pytorch/executorch/commit/04669a19b5594ef01a73d14b3a7a3f4ba1b6e46c) poprawka pomiaru czasu ładowania, [`732973080d66`](https://github.com/pytorch/executorch/commit/732973080d66cc08676c3bb7e1211a554d6ca4c7) Vulkan: przebieg zaraz po kompilacji, [`4557df5a1f5f`](https://github.com/pytorch/executorch/commit/4557df5a1f5fb32e79618ea93176f3e298a7c1e6) stały proces pomocniczy Parakeet, [`7cfcde74a818`](https://github.com/pytorch/executorch/commit/7cfcde74a818f3cf200d174e3248b2e5fcfd069b) runtime w Pythonie bez importu `exir`, [`a2cd31227a32`](https://github.com/pytorch/executorch/commit/a2cd31227a32985ce8421954f72ff9c67d00b781) runtime w Pythonie bez importu `torch` |
| PR | [#2408](https://github.com/pytorch/executorch/pull/2408), [#2470](https://github.com/pytorch/executorch/pull/2470), [#3546](https://github.com/pytorch/executorch/pull/3546), [#4749](https://github.com/pytorch/executorch/pull/4749), [#5756](https://github.com/pytorch/executorch/pull/5756), [#5781](https://github.com/pytorch/executorch/pull/5781), [#15962](https://github.com/pytorch/executorch/pull/15962), [#18861](https://github.com/pytorch/executorch/pull/18861), [#23301](https://github.com/pytorch/executorch/pull/23301), [#24321](https://github.com/pytorch/executorch/pull/24321) |
| unpolar | **częściowa**: świeży proces jest o ok. 14% wolniejszy od rozgrzanego (M27i), ale warmup tylko przesuwa ten koszt; pomoże pierwszemu elementowi (karta O13) tylko wtedy, gdy handler zdąży go wykonać przed pierwszym żądaniem |

**Problem.** Pierwsze wywołanie płaci za pracę, której kolejne już nie robią: ładowanie metody (planowana pamięć, `init` delegatów, czyli packing wag w XNNPACK, kompilacja modelu Core ML, tworzenie pipeline'ów Vulkan), pierwsze dotknięcie stron zmapowanych wag i pierwsze alokacje. Gdy ładowanie dzieje się leniwie przy pierwszym `execute`, pierwszy wynik jest wyraźnie wolniejszy od pozostałych.

**Mechanizm.**

1. Jawne ładowanie: [#2408](https://github.com/pytorch/executorch/pull/2408) dodał `Module::load_method`, bo metody ładowały się dopiero przy pierwszym `forward`, a „we want to explicitly load the method before the first inference, so that we get consistent performance between all runs”. [#2470](https://github.com/pytorch/executorch/pull/2470) przeniósł ładowanie w demo na Androida do wątku w tle („If we load it on main thread, it could cause ANR”). [#4749](https://github.com/pytorch/executorch/pull/4749) pozwala kilku `Module` dzielić jeden sparsowany `Program`.
2. Warmup: [#5756](https://github.com/pytorch/executorch/pull/5756), wzorowany na llama.cpp, w runnerze Llama ładuje model, uruchamia całą generację dwa razy i zeruje statystyki między przebiegami; domyślnie wyłączony. [#15962](https://github.com/pytorch/executorch/pull/15962) daje Vulkanowi opcję `warmup_execute_after_compile`, czyli jedno `execute` zaraz po prepackingu, żeby zbudować command buffery przy ładowaniu.
3. Cache artefaktów między uruchomieniami: [#3546](https://github.com/pytorch/executorch/pull/3546) zapisuje i wczytuje `VkPipelineCache` ([T47](#t47-vulkan-narzut-hosta-pamięć-przy-ładowaniu-i-pipeline-cache)); Core ML trzyma skompilowane `.mlmodelc` ([T40](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli)); XNNPACK zapisuje spakowane wagi do pliku, z którego kolejny proces je mapuje bez packingu ([T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)). Prefetch stron wag przez `madvise` i `F_RDADVISE` opisuje [T13](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise).
4. Długo żyjący proces: [#18861](https://github.com/pytorch/executorch/pull/18861) dodał `parakeet_helper`, który trzyma model w pamięci i przyjmuje kolejne żądania przez stdin/stdout, bo jednorazowe CLI płaciło za każdym razem „the ~1.4 s model-load cost”.
5. Narzut startu w Pythonie: [#23301](https://github.com/pytorch/executorch/pull/23301) przestał importować `executorch.exir` (a z nim `torch._dynamo`, Inductor, Triton i torchao) przy ładowaniu runtime, a [#24321](https://github.com/pytorch/executorch/pull/24321) importuje `torch` dopiero wtedy, gdy wywołanie zwraca tensor.

**Efekt.**

- PR #3546 (model wewnętrzny, „resource-constrained device”): „this improves model-load time from ~1200ms to ~500ms”.
- PR #23301 (Jetson AGX Thor, trzy świeże procesy): „time to import the runtime and load the program | 3.3 s | 0.24 s”; wcześniej import dodawał „over 250 MB of resident memory”.
- PR #24321: import PyTorcha „costs about 2 s and 500 MB of peak memory”.
- PR #18861 podaje koszt ładowania Parakeet („~1.4 s”) bez urządzenia i bez pomiaru po zmianie; #2408 i #5756 nie podają pomiarów.

**Koszty i ograniczenia.** Jawne ładowanie i warmup przesuwają koszt na start, a nie go usuwają. Warmup zajmuje urządzenie przez czas jednego pełnego przebiegu. Cache na dysku wymagają unieważniania przy zmianie modelu lub biblioteki i miejsca na dysku, a zarządzanie cache Core ML raz wycofano. Stały proces trzyma model w pamięci także między żądaniami.

**Jak przenieść do innych silników.** Ładować i przygotowywać wszystko jawnie przy starcie, poza wątkiem UI. Warmup powinien przejść tę samą ścieżkę co prawdziwe wywołanie, tego samego kształtu (ExecuTorch powtarza całą generację), a nie kilka tokenów. To, co da się zapisać (skompilowane shadery, spakowane wagi), trzymać w cache na dysku.

**Przydatność dla unpolar.** Częściowa. Rozgrzany proces jest o ok. 14% szybszy od świeżego (M27i), a karta O13 dotyczy pierwszego elementu w świeżym procesie (1 339 ms na iPhone Air). W llama.cpp b12110 warmup żyje w `common/common.cpp` (`common_init_from_params`), a nie w `libllama`: dekoduje BOS i EOS, czyli 2 tokeny, potem `llama_memory_clear`. Interpretacja: 2 tokeny nie przechodzą przez backend BLAS (próg 32 wierszy), więc taki warmup nie rozgrzewa ścieżki Accelerate i jej bufora 26,9 MB. Warmup w stylu ExecuTorcha, z kształtem prawdziwego prefillu, by to zrobił. Kroki:

1. W `BasalRuntime` po utworzeniu kontekstu zdekodować na sekwencji 0 stały 37-tokenowy początek promptu (szablon, system i nagłówek `State:`), potem `llama_memory_clear`, i dopiero wtedy przyjąć pierwszy element.
2. Zmierzyć w trzech świeżych procesach na iPhone Air czas pierwszego elementu z warmupem i bez, pik `phys_footprint` (nie powinien wzrosnąć, bo bufory są te same) i odczyty (powinny być identyczne po wyczyszczeniu pamięci).
3. Sprawdzić, czy rozszerzenie może wysłać do handlera komunikat przygotowujący przed pierwszym elementem; bez tego warmup tylko wydłuży pierwsze żądanie.

### T32. KV cache o ograniczonej pamięci: ring buffer, sliding window, attention sink i YOCO

![T32: KV cache o ograniczonej pamięci: ring buffer, sliding window, attention sink i YOCO](pytorch--executorch/t32.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`9d084c4a7e9a`](https://github.com/pytorch/executorch/commit/9d084c4a7e9acb97a2dfa315e680654578aed010) attention sink przez usuwanie wpisów, [`d7201abe5f7e`](https://github.com/pytorch/executorch/commit/d7201abe5f7e9ad1f1758ca4f7460d8516840a85) wprowadzenie: `RingKVCache` i bufor pozycji, [`0bb059fa6175`](https://github.com/pytorch/executorch/commit/0bb059fa617508c25cabfff6b73ce3a451c27ee8) maska ring buffera w MHA, [`0b231c4e338b`](https://github.com/pytorch/executorch/commit/0b231c4e338b557a4ca033669cece7495df7757b) `update_cache` po indeksach, [`8d43d9749f41`](https://github.com/pytorch/executorch/commit/8d43d9749f41562a27f837475be1a0964553ff37) YOCO: KV dzielony z warstwą-dawcą, [`4e79ee43fafa`](https://github.com/pytorch/executorch/commit/4e79ee43fafa04cb00d863b651fe962bdb381bc5) ring buffer w dekoderze Voxtral, [`56d6e4d74810`](https://github.com/pytorch/executorch/commit/56d6e4d74810ec881df5cc7aaf1bda73a3ce1b08) attention sink jako ring buffer |
| PR | [#7119](https://github.com/pytorch/executorch/pull/7119), [#10832](https://github.com/pytorch/executorch/pull/10832), [#10833](https://github.com/pytorch/executorch/pull/10833), [#10834](https://github.com/pytorch/executorch/pull/10834), [#18485](https://github.com/pytorch/executorch/pull/18485), [#18637](https://github.com/pytorch/executorch/pull/18637), [#18821](https://github.com/pytorch/executorch/pull/18821) |
| unpolar | **brak**: warstwy attention `qwen35` mają pełny kontekst, bez okna przesuwnego, a YOCO wymaga modelu trenowanego z dzieleniem KV; cache unpolar ogranicza już `n_ctx` 1024 |

**Problem.** Płaski KV cache ma tyle wierszy, ile maksymalny kontekst, i jest przydzielany z góry ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)). Modele z oknem przesuwnym (sliding window) i strumieniowe zadania, na przykład transkrypcja bez limitu czasu, potrzebują pamięci zależnej od okna, a nie od długości całej sekwencji.

**Mechanizm.**

1. Ring buffer ([#10832](https://github.com/pytorch/executorch/pull/10832)–[#10834](https://github.com/pytorch/executorch/pull/10834)): wiersze trafiają pod `(arange(seq_len) + start_pos) % max_context_length` przez `llama::update_cache_with_indices`, a bufor `cache_positions` zapamiętuje pozycję każdego slotu (−1 dla pustych): „This is used to generate mask”. Maska (causal plus okno) jest budowana przy każdym wywołaniu, a `custom_sdpa` dostaje ją jawnie (`is_causal=False`), więc czyta wszystkie sloty, chyba że zadziała pomijanie kafli z [T22](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu).
2. W HEAD `RingKVCache` i `CustomRingKVCache` mają `max_context_length * 2` wierszy. Docstring tłumaczy dlaczego: chunk prefillu długości okna nadpisałby historię, którą jego pierwsze tokeny mają jeszcze widzieć. Wycofany [#22358](https://github.com/pytorch/executorch/pull/22358) proponował zamiast tego okno plus największy chunk prefillu.
3. Attention sink: wersja z [#7119](https://github.com/pytorch/executorch/pull/7119) usuwała wpisy i przesuwała pozycje. [#18821](https://github.com/pytorch/executorch/pull/18821): „Replace the eviction-based attention sink implementation with a torch.export compatible ring buffer approach ... Cache layout: [sink slots | ring buffer]. ... no more position shifting or k re-rotation”.
4. [#18637](https://github.com/pytorch/executorch/pull/18637): dekoder Voxtral z ring bufferem `sliding_window=8192` „removes all position limits for streaming transcription”; płaski cache kończył się na „max_seq_len (default 4096 = ~5.5 min)”.
5. YOCO ([#18485](https://github.com/pytorch/executorch/pull/18485)): „YOCO allows decoder layers to share KV cache from an earlier donor layer instead of computing their own K/V projections, reducing memory usage and compute.” Późniejsze warstwy wskazane przez `num_kv_shared_layers` nie liczą projekcji K/V i stosują RoPE tylko do Q.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Ring buffer zmienia semantykę na okno przesuwne, wymaga jawnej maski i zajmuje dwa okna. YOCO działa tylko z modelem trenowanym w ten sposób.

**Jak przenieść do innych silników.** Dla warstw z oknem: cache o rozmiarze okna plus największy zapis, bufor pozycji slotów i maska z niego liczona; sink jako stały prefiks slotów zamiast przesuwania.

**Przydatność dla unpolar.** Brak. Sześć warstw attention `qwen35` to pełne attention bez okna (w llama.cpp `swa_type` zostaje `LLAMA_SWA_TYPE_NONE`), więc ring buffer zmieniłby wynik modelu. YOCO wymaga innego modelu, a unpolar dopuszcza tylko modele basal o tej samej architekturze. KV ogranicza już `n_ctx` 1024, dopasowany do najdłuższego promptu (957 tokenów).

### T33. KV cache poza grafem, rosnący na żądanie

![T33: KV cache poza grafem, rosnący na żądanie](pytorch--executorch/t33.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`3389d5191877`](https://github.com/pytorch/executorch/commit/3389d51918773afb9fabb848c9b52b4bff042dd6) wprowadzenie: op `kvcache::update_and_attend` i rejestr cache, [`32f56beb7247`](https://github.com/pytorch/executorch/commit/32f56beb724753e6690790164943695368419407) kontroler `SequenceCache` i `FlatPolicy`, [`bc13a7b5337b`](https://github.com/pytorch/executorch/commit/bc13a7b5337b41d02c7007e00ee4f069616339ef) MLX: cache poza grafem, [`849f9d87de69`](https://github.com/pytorch/executorch/commit/849f9d87de694a42414af12a0a2de830381754db) MLX: pula rośnie na żądanie, [`e78c79217625`](https://github.com/pytorch/executorch/commit/e78c79217625695604177e68848db68dcfdd01ae) CUDA: menedżer rosnącej pamięci, [`43686d174542`](https://github.com/pytorch/executorch/commit/43686d174542418f6d055b4eb7565e2912a9efdc) ggml: `GgmlSequenceCache` podwajany do pojemności, [`3275c372e089`](https://github.com/pytorch/executorch/commit/3275c372e089aab1e5ba5193dcee832d9be35bf4) K/V rzutowane do F16 przed flash attention |
| PR | [#21112](https://github.com/pytorch/executorch/pull/21112), [#21412](https://github.com/pytorch/executorch/pull/21412), [#21501](https://github.com/pytorch/executorch/pull/21501), [#21525](https://github.com/pytorch/executorch/pull/21525), [#23293](https://github.com/pytorch/executorch/pull/23293), [#24637](https://github.com/pytorch/executorch/pull/24637), [#25884](https://github.com/pytorch/executorch/pull/25884) |
| unpolar | **brak**: llama.cpp trzyma KV poza grafem od zawsze, a wzrost na żądanie nie obniża szczytu, bo najdłuższy prompt (957 tokenów) wypełnia prawie cały `n_ctx` 1024; ścieżka istnieje tylko w MLX, CUDA i silniku ggml |

**Problem.** Mutable buffer ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)) wpisuje rozmiar cache w plik `.pte`: pamięć na `max_context_len` jest zajęta od załadowania, a graf nie wyrazi cofnięcia tury, czyszczenia między promptami ani jednej puli dla wielu sekwencji.

**Mechanizm.**

1. [#21112](https://github.com/pytorch/executorch/pull/21112): „a neutral kvcache::update_and_attend custom op ... functional to the tracer with the cache held off-graph via a process-global registry, so the exported .pte does not bake in cache size”. Runner tworzy cache i publikuje go pod kluczem, backend odnajduje go przy init (`extension/llm/cache`). [#21412](https://github.com/pytorch/executorch/pull/21412): `SequenceCache` („single logical length, admission, rewind, per-layer plan dispatch”).
2. MLX: w [#21501](https://github.com/pytorch/executorch/pull/21501) węzeł nie ma operandu cache („the cache owns KV byte movement and attention semantics”), a w [#21525](https://github.com/pytorch/executorch/pull/21525) pula zaczyna od `initial_capacity` i podwaja się do limitu.
3. CUDA: [#23292](https://github.com/pytorch/executorch/pull/23292) zamienia op na `index_copy_` i `triton::sdpa` po stałych zadeklarowanych w maksymalnym kształcie, a [#23293](https://github.com/pytorch/executorch/pull/23293): „Every access is bounded by kv_len along the sequence, so a flat layer may be backed by fewer rows than declared and grow on demand”. Wzrost przepina wskaźniki stałych i wymusza ponowne nagranie CUDA graphs.
4. ggml ([#24637](https://github.com/pytorch/executorch/pull/24637)): „Storage starts at the config's `initial_capacity` rows and doubles toward `capacity`, copying existing rows across. Short sequences don't pay for the full context.” Op staje się `ggml_set_rows`, widokiem zapisanego prefiksu i `ggml_flash_attn_ext` z maską F16; czytane wiersze to `max(position) + 1` zaokrąglone w górę do 256 (część klucza cache grafu). Limity: „flat layers only ..., batch 1, fp32 or fp16 storage.”
5. Typ KV: [#25493](https://github.com/pytorch/executorch/pull/25493) dodał `--kv_dtype auto` (F16 na GPU, F32 na CPU), a [#25884](https://github.com/pytorch/executorch/pull/25884) rzutuje F32 K/V do F16 tuż przed flash attention na każdym backendzie, „as llama.cpp's build_attn_mha does”.

**Efekt.**

- [PR #23791](https://github.com/pytorch/executorch/pull/23791) (prefix cache w serwerze): „A Muse-Glimmer replacement reused 1524 of 4096 prompt tokens and matched eight greedy cold-replay tokens.”
- PR #25493: przed zmianą „the off-graph cache was F32 everywhere, twice the KV bytes per step.” Pomiarów czasu ani pamięci wzrostu na żądanie commity nie podają.

**Koszty i ograniczenia.** Każdy wzrost kopiuje wiersze do nowej alokacji i unieważnia zapamiętane grafy. Na CPU ścieżka działa tylko w silniku ggml ExecuTorch Native ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)); delegaty XNNPACK i op `custom_sdpa` jej nie mają. Domyślny KV na CPU zostaje w F32, a #25884 dodaje rzutowanie do F16 przy każdym wywołaniu.

**Jak przenieść do innych silników.** Graf eksportować bez cache, a pamięć KV dać obiektowi runtime, który zna wypełnioną długość, rośnie skokami i wybiera typ przechowywania pod kernel attention.

**Przydatność dla unpolar.** Brak. W llama.cpp KV od zawsze jest obiektem kontekstu poza grafem (`seq_cp`, `seq_rm`, rezerwa na `n_ctx`), przechowywanym w F16, czyli w typie czytanym przez flash attention na CPU. Pozostaje wzrost na żądanie. Interpretacja: limit 130 MB dotyczy szczytu, a ten wyznaczają najdłuższe elementy, które wypełniają prawie cały cache 12,6 MB. Podwajanie z 512 do 1024 wierszy trzymałoby przez chwilę starą i nową kopię (ok. 6,3 + 12,6 MB), więc szczyt by wzrósł.

### T34. Static attention o stałych kształtach dla NPU i ANE

![T34: Static attention o stałych kształtach dla NPU i ANE](pytorch--executorch/t34.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`513e92d5b835`](https://github.com/pytorch/executorch/commit/513e92d5b835d24293e1013ad6575355fdc2cdf3) wprowadzenie (Python, cache przesuwany, MHA → SHA), [`a70c6a348379`](https://github.com/pytorch/executorch/commit/a70c6a348379aff0f793430aede6e7cfa3aeb4a0) `StaticAttentionIOManager` w C++, [`463119eead76`](https://github.com/pytorch/executorch/commit/463119eead765398a9a85caf44c97913a8fdb558) styl „smart mask”, [`8606725aee7e`](https://github.com/pytorch/executorch/commit/8606725aee7e766ce6592999648fbda5b383b60f) smart mask w runtime C++, [`0c8879e243fb`](https://github.com/pytorch/executorch/commit/0c8879e243fb69edd20ec07daa857291c9420418) usunięcie stylu przesuwanego z C++, [`cd34c4747831`](https://github.com/pytorch/executorch/commit/cd34c474783100495479cff21fb044d4db803d4c) sliding window domyślnie, [`9eaea4ad0f6b`](https://github.com/pytorch/executorch/commit/9eaea4ad0f6bd0840aa74907f287db90f21eeb6c) poprawka numeryki Core ML na iOS 26, [`1d4df21a8504`](https://github.com/pytorch/executorch/commit/1d4df21a8504534e43821ae659b03d3157cff11a) warstwy lokalne na pierścieniu smart mask |
| PR | [#8310](https://github.com/pytorch/executorch/pull/8310), [#8486](https://github.com/pytorch/executorch/pull/8486), [#8463](https://github.com/pytorch/executorch/pull/8463), [#9843](https://github.com/pytorch/executorch/pull/9843), [#12931](https://github.com/pytorch/executorch/pull/12931), [#12975](https://github.com/pytorch/executorch/pull/12975), [#16144](https://github.com/pytorch/executorch/pull/16144), [#21929](https://github.com/pytorch/executorch/pull/21929) |
| unpolar | **brak**: stałe kształty i K/V jako wejścia i wyjścia grafu są dla kompilatorów NPU i ANE, a unpolar liczy na CPU w llama.cpp, który już zapisuje K/V w miejscu w komórkach cache |

**Problem.** Kompilatory NPU (Qualcomm HTP) i Core ML dla ANE (Apple Neural Engine, akcelerator sieci neuronowych w układach Apple) chcą grafu o stałych kształtach. Mutable buffer z KV cache aktualizowany w miejscu ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)) i dynamiczna długość promptu na nie nie pasują.

**Mechanizm.** Kod w HEAD: `examples/models/llama/static_attention.py` i `examples/models/llama/runner/static_attention_io_manager.h`.

1. Model przyjmuje stałą liczbę tokenów `input_len`, cache K i V o długości `cache_len` i addytywną maskę `[input_len, cache_len + input_len]` jako jawne wejścia. Nowe K/V oddaje jako wyjścia. [#8310](https://github.com/pytorch/executorch/pull/8310) trzymał ważne dane na końcu cache („valid data are kept at the end of cache”) i rozbijał MHA na osobne głowy (SHA). [#9025](https://github.com/pytorch/executorch/pull/9025) zamienia linear na conv2d, bo „This is needed by some backends such as HTP”.
2. Cache między wywołaniami aktualizuje host (`StaticAttentionIOManager`, [#8486](https://github.com/pytorch/executorch/pull/8486)). Styl `shift_pointer` przesuwa cały cache (`torch.roll`) i dopisuje nowe wiersze na końcu. Styl `smart_mask` ([#8463](https://github.com/pytorch/executorch/pull/8463), w C++ od [#9843](https://github.com/pytorch/executorch/pull/9843)) wpisuje nowe wiersze na pozycji `pos` i odsłania w masce kolejne kolumny, bez kopiowania całego cache. Komentarz w HEAD: „I/O pointers do not change which can enable persistent memory mapping between AP and NPU. However cache updates need to be copied.” [#12931](https://github.com/pytorch/executorch/pull/12931) usunął z C++ styl przesuwany (`SLIDING_CACHE`), bo nie obsługiwał attention lokalno-globalnej. W HEAD enum ma tylko `SMART_MASK`.
3. Dla ANE: [#12589](https://github.com/pytorch/executorch/pull/12589) robi podział MHA opcjonalnym („for ANE it's better to not split up MHA”), [#12681](https://github.com/pytorch/executorch/pull/12681) dopuszcza kilka głów w jednym tensorze cache (Core ML), a [#16184](https://github.com/pytorch/executorch/pull/16184) używa tego modelu jako jedynego statycznego LLM dla Core ML ([T40](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli)).
4. Pamięć: [#12975](https://github.com/pytorch/executorch/pull/12975) robi z cache domyślnie sliding window. W HEAD smart mask to pierścień (`update_one_cache` zawija zapis na początek), a [#21929](https://github.com/pytorch/executorch/pull/21929) i [#22285](https://github.com/pytorch/executorch/pull/22285) poprawiły maski warstw lokalnych ([T32](#t32-kv-cache-o-ograniczonej-pamięci-ring-buffer-sliding-window-attention-sink-i-yoco)).
5. Prompt dłuższy niż `input_len` idzie w kilku wywołaniach (`prefill` z [#12904](https://github.com/pytorch/executorch/pull/12904)), a ostatni kawałek jest dopełniany zerami.

**Efekt.**

- PR #16144 (Core ML, bez modelu i sprzętu): usunięcie `repeat_interleave` „further optimize performance on Core ML by about 10-15%, depending on the hardware”.
- Pozostałe commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Każde wywołanie liczy attention po pełnych `cache_len + input_len` kolumnach, a krótki kawałek promptu jest dopełniany do `input_len`. Cache trzeba kopiować na hoście po każdym wywołaniu. Sliding window wyrzuca stare tokeny z attention. Commity przepisują model pod konkretny akcelerator (conv2d, SHA), więc model staje się specyficzny dla backendu.

**Jak przenieść do innych silników.** Dla akceleratora ze statycznymi kształtami: K/V jako wejścia i wyjścia, maska jako wejście, a cache jako pierścień ze stałymi wskaźnikami, który aktualizuje host. Na CPU i GPU z dynamicznymi kształtami lepszy jest zapis K/V w miejscu.

**Przydatność dla unpolar.** Brak. Technika istnieje dla NPU i ANE, a unpolar nie używa Neural Engine ani Core ML (brak eksportu dla Gated DeltaNet). Na CPU llama.cpp ma dynamiczną długość ubatcha i zapisuje K/V w komórkach cache, bez przesuwania cache i bez kopii na hoście. Interpretacja: statyczny model dla `qwen35` musiałby też przyjmować i oddawać stan rekurencyjny 18 warstw GDN (w ledgerze iOS 40,4 MB na dwie sekwencje), więc host kopiowałby ten stan po każdym wywołaniu.

### T35. Fuzje wzorców LLM: SwiGLU, RMSNorm, RoPE i update_cache z SDPA

![T35: Fuzje wzorców LLM: SwiGLU, RMSNorm, RoPE i update_cache z SDPA](pytorch--executorch/t35.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`08733f0c7239`](https://github.com/pytorch/executorch/commit/08733f0c7239c2219c06a34f9844cd62f25a49b6) tablice RoPE rozszerzone na głowy (ścieżka CPU), [`d36157379728`](https://github.com/pytorch/executorch/commit/d3615737972861ddbce6a0ff69060ed5531f0009) `update_cache` + `custom_sdpa` sklejone w `sdpa_with_kv_cache` (Vulkan), [`b93a21adfaf5`](https://github.com/pytorch/executorch/commit/b93a21adfaf514067db264bd1f3b9639425f694d) RoPE w konwencji HF (Vulkan), [`3b065a64920f`](https://github.com/pytorch/executorch/commit/3b065a64920fcd38d08acd8b76eb7b601730b399) `FuseRoPEPass` i `native::rope`, [`aaa31adfff59`](https://github.com/pytorch/executorch/commit/aaa31adfff5915fa773d5e954850c60ca4f08f3d) fuzja SwiGLU (Vulkan), [`33fbfe38e2c4`](https://github.com/pytorch/executorch/commit/33fbfe38e2c4f85dcb4c28f63ae11e24fa9e9ba1) SwiGLU jako `ggml_swiglu_split`, [`96c1c4bd9c19`](https://github.com/pytorch/executorch/commit/96c1c4bd9c193ebe11554d2ecea95ea81410f864) rozszerzenie na M-RoPE Qwen3.5, [`b2a879dd8511`](https://github.com/pytorch/executorch/commit/b2a879dd851103a77be26efe79f3079eb304cc6a) GEGLU jako `ggml_geglu_split`, [`e55609850d21`](https://github.com/pytorch/executorch/commit/e55609850d21fdccf572aea634e9de2a6c6aa4d8) RMS_NORM → MUL → ROPE w ggml-cuda, [`b6435d747570`](https://github.com/pytorch/executorch/commit/b6435d74757098ec73322451dbc50cfb3dde6283) poprawka wzorca RMSNorm (Vulkan), [`c43f71a066ed`](https://github.com/pytorch/executorch/commit/c43f71a066ed04a3b234c3724d557a6a5135727c) przywrócenie fuzji RoPE w Vulkan i WebGPU |
| PR | [#2353](https://github.com/pytorch/executorch/pull/2353), [#15645](https://github.com/pytorch/executorch/pull/15645), [#18592](https://github.com/pytorch/executorch/pull/18592), [#22918](https://github.com/pytorch/executorch/pull/22918), [#22979](https://github.com/pytorch/executorch/pull/22979), [#23839](https://github.com/pytorch/executorch/pull/23839), [#25485](https://github.com/pytorch/executorch/pull/25485), [#25694](https://github.com/pytorch/executorch/pull/25694), [#25695](https://github.com/pytorch/executorch/pull/25695), [#24119](https://github.com/pytorch/executorch/pull/24119), [#26272](https://github.com/pytorch/executorch/pull/26272) |
| unpolar | **brak**: graf `qwen35` w llama.cpp b12110 ma już SwiGLU (`ggml_swiglu_split`) i M-RoPE (`ggml_rope_multi`) jako pojedyncze węzły, a CPU fuzuje RMS_NORM + MUL; fuzje dodane przez ExecuTorch ponad to działają tylko w ggml-cuda i w shaderach Vulkan |

**Problem.** `torch.export` rozkłada moduły HuggingFace na operatory ATen: RoPE (`x*cos + rotate_half(x)*sin`) to ok. 7 operacji, SwiGLU to sigmoid i dwa mnożenia, RMSNorm to m.in. `mean` i `add.Scalar`. Każda operacja to osobny kernel albo dispatch i pełny odczyt oraz zapis aktywacji, a backend z gotowym kernelem fuzji nie widzi wzorca.

**Mechanizm.** Passy dopasowujące wzorce (pattern matching: znaleźć znany podgraf i zastąpić go jednym op) działają przed serializacją albo w loweringu.

1. Delegat Vulkan (ET-VK), `backends/vulkan/patterns/`: [#18592](https://github.com/pytorch/executorch/pull/18592) dodał `et_vk.apply_rotary_emb_hf` dla układu split-half, [#22979](https://github.com/pytorch/executorch/pull/22979) liczy `gate * sigmoid(gate) * up` w jednym kernelu (FP16 w FP32), [#24119](https://github.com/pytorch/executorch/pull/24119) dopasowuje rozkład `aten.rms_norm`. [#15645](https://github.com/pytorch/executorch/pull/15645) skleja `update_cache` i `custom_sdpa` z powrotem w `sdpa_with_kv_cache`; na CPU te opy rozdzielono wcześniej ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu)).
2. ExecuTorch Native: `FuseRoPEPass` ([#22918](https://github.com/pytorch/executorch/pull/22918)) zwija łańcuch HF RoPE w `native::rope(x, cos, sin, interleaved=False)`, a [#25485](https://github.com/pytorch/executorch/pull/25485) także M-RoPE Qwen3.5: „Qwen3.5 graphs built these tables from cos, sin, where, slice_scatter and strided slices instead of one rope per projection.”
3. Silnik ggml ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)) obniża wzorce do węzłów z grafów llama.cpp: `silu(gate) * up` → `ggml_swiglu_split` ([#23839](https://github.com/pytorch/executorch/pull/23839)), `gelu(gate) * up` → `ggml_geglu_split` ([#25694](https://github.com/pytorch/executorch/pull/25694)), a RoPE bez widoków pośrednich, żeby ggml-cuda złożył `RMS_NORM → MUL → ROPE` ([#25695](https://github.com/pytorch/executorch/pull/25695)).
4. Ścieżka CPU (XNNPACK, portable) dostała tylko [#2353](https://github.com/pytorch/executorch/pull/2353): tablice cos/sin rozszerzone na głowy, bo „Current implementation of oiptimized ops doesnt handle broadcasting and falls back to portable op implementation.”

**Efekt.**

- PR #22979 (Apple M1 Pro, MoltenVK, Qwen3-0.6B W4): „removes 56 dispatches per token (737 → 681)”; decode ms/token „20.47 → 19.52 | +4.1%” (prompt 41 tokenów) i „21.87 → 20.59 | +6.5%” (768 tokenów); „Prefill showed no regression in these runs.”
- PR #18592 (Qwen3, Vulkan): rozłożony RoPE to „~560 GPU dispatches per decode step instead of 16 fused dispatches (~1,295 µs/decode, 7% of total)”.
- PR #25695 (A100, Gemma 4 31B Q4_K_M): „120 `rms_norm` and 120 `rope_neox` kernels become 120 `rms_norm_mul_rope`: 0.19 ms less GPU time and 120 fewer kernels.” PR #25694 (to samo): „The fused gate/up kernel takes 8.02 ms per step, vs 8.03 ms in llama.cpp.”

**Koszty i ograniczenia.** Fuzja działa dopiero po ponownym eksporcie (#22979). Dopasowanie jest kruche: zmiana budowy kątów RoPE w modelach wyłączyła fuzję w Vulkan i WebGPU, aż przywrócił ją #26272, a niedopasowany RMSNorm przepełniał sumę kwadratów w FP16 (#24119). Fuzja zmienia zaokrąglenia: po #25695 zachłanny tekst Gemmy 4 zmienił się przy remisie 0.089 logitu, choć „The graph change itself is exact”.

**Jak przenieść do innych silników.** Silnik, który dostaje graf z eksportu PyTorch, potrzebuje passu wzorców przed loweringiem, inaczej nie użyje własnych kerneli fuzji. Silnik z ręcznie pisanym grafem modelu emituje te węzły od razu.

**Przydatność dla unpolar.** Brak. W b12110 `llama_model_qwen35::graph` buduje FFN przez `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR)`, czyli jeden `ggml_swiglu_split`, a RoPE w 6 warstwach attention to jedno `ggml_rope_multi` na Q i jedno na K; backend CPU fuzuje RMS_NORM + MUL (raport llama.cpp). Fuzje, które ExecuTorch dodał ponad to, istnieją tylko w ggml-cuda i ggml-hip albo w shaderach ET-VK. Interpretacja: ExecuTorch odtwarza przez dopasowanie wzorców graf, który llama.cpp pisze ręcznie, więc nie ma tu czego przenosić. Brakująca w b12110 fuzja gated RMSNorm w 18 warstwach GDN (RMS_NORM, MUL, SILU, MUL) nie pochodzi z ExecuTorch.

### T36. ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory

![T36: ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory](pytorch--executorch/t36.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`b3b82cd10588`](https://github.com/pytorch/executorch/commit/b3b82cd10588af0669b4a98216afd7c2260eb952) silnik Vulkan dla `.ptn` z loweringiem przy ładowaniu, [`bfb3a995ee52`](https://github.com/pytorch/executorch/commit/bfb3a995ee52f84c9861a0fa8ac5f87e72446a2a) wprowadzenie silnika ggml (graf budowany przy każdym wywołaniu), [`2f62fb2f3720`](https://github.com/pytorch/executorch/commit/2f62fb2f37207822cc0e8ced4154b9d180946873) replay grafów dla powtórzonych kształtów, [`e1bb9d854499`](https://github.com/pytorch/executorch/commit/e1bb9d8544996e68cb61e489a39021e840c992e9) rozmiar grafu i schedulera z grafu, [`502aa9673195`](https://github.com/pytorch/executorch/commit/502aa9673195a712babb762ff89a9fd881d02ab7) wspólne mutable buffers (KV, stan), [`53e889c6ff08`](https://github.com/pytorch/executorch/commit/53e889c6ff085ef437d8cf207fd3e3b5bf7ef68e) wspólne stałe, [`ed9409b0377f`](https://github.com/pytorch/executorch/commit/ed9409b0377fbc160247eb5d44627804413a9edd) jeden scheduler i compute bufory rezerwowane raz, [`af237461d147`](https://github.com/pytorch/executorch/commit/af237461d147103c057a9b077270f7e602c3bf35) CUDA graphs w buildach CMake, [`e6181be1e9a3`](https://github.com/pytorch/executorch/commit/e6181be1e9a360432d509310ac3cdc364d8b9b1f) tablice RoPE wysyłane raz przy ładowaniu |
| PR | [#23455](https://github.com/pytorch/executorch/pull/23455), [#23826](https://github.com/pytorch/executorch/pull/23826), [#23836](https://github.com/pytorch/executorch/pull/23836), [#25438](https://github.com/pytorch/executorch/pull/25438), [#25504](https://github.com/pytorch/executorch/pull/25504), [#25516](https://github.com/pytorch/executorch/pull/25516), [#25517](https://github.com/pytorch/executorch/pull/25517), [#25691](https://github.com/pytorch/executorch/pull/25691), [#25693](https://github.com/pytorch/executorch/pull/25693) |
| unpolar | **brak**: libllama b12110 ma już ponowne użycie grafu, jeden scheduler z rezerwą i jedną kopię wag i stanu, a silnik ExecuTorch na CPU kopiuje każdą stałą do anonimowego bufora ggml (575 MB wag `pico-t` w `phys_footprint` przy limicie 130 MB) |

**Problem.** ExecuTorch Native zapisuje model jako `.ptn`: cały graf z `torch.export` i stałe w safetensors, bez loweringu do backendu przed czasem. Każdy silnik obniża metodę dopiero przy kompilacji. Silnik ggml (`backends/native/runtime/engine/ggml/`) buduje z tego graf ggml na dołączonym llama.cpp (submoduł 171527522610 z 2026-11-26, 664 commity po b12110) i liczy go przez `ggml_backend_sched` na CPU, CUDA, HIP albo Metal. Pierwsza wersja przy każdym wywołaniu budowała graf od nowa, a każda metoda (np. prefill i decode) miała własne wagi, KV cache i bufory.

**Mechanizm.**

1. [#23826](https://github.com/pytorch/executorch/pull/23826): `GgmlEngineHost` (proces), `GgmlEngineContext` (załadowany program), `GgmlExecutable` (skompilowana metoda); `execute()` za każdym razem budował i alokował graf.
2. [#23836](https://github.com/pytorch/executorch/pull/23836): wykonywalna metoda trzyma do `max_cached_graphs` grafów (domyślnie 1, najwyżej 16) z kluczem z kształtów wejść, w kolejności LRU. Trafienie tylko odświeża bajty wejść i woła `ggml_backend_sched_graph_compute`. W HEAD klucz obejmuje też zakresy kluczy attention zaokrąglone do 256 i flagi liczone na hoście ([T39](#t39-pozycje-liczone-na-hoście-attention-tylko-po-otwartym-zakresie-kluczy)).
3. [#25504](https://github.com/pytorch/executorch/pull/25504): klucz mutable buffera wskazuje jedną pamięć kontekstu, bo „Static-shape methods such as prefill and decode share one KV cache and recurrent state; the engine contract allows this, but ggml refused it.”
4. [#25516](https://github.com/pytorch/executorch/pull/25516): jeden tensor na stałą w kontekście, z kluczem `GgmlLoadPlan` (źródło bajtów, typ bufora, typ ggml, kształt, transformacje przy ładowaniu), bo „Each method held its own copy of every weight, so a model with several methods ran out of GPU memory at load.”
5. [#25517](https://github.com/pytorch/executorch/pull/25517): kontekst ma jeden scheduler, a każda kompilacja robi `ggml_backend_sched_reserve` dla najgorszego przypadku metody (największe wejścia, pełne zakresy kluczy); wcześniej „methods and key extents multiplied buffers and allocations”.
6. [#25693](https://github.com/pytorch/executorch/pull/25693) i [#25691](https://github.com/pytorch/executorch/pull/25691) zdjęły narzut hosta na CUDA. Silnik Vulkan ([#23455](https://github.com/pytorch/executorch/pull/23455)) obniża ten sam `.ptn` przy ładowaniu do grafu ET-VK ([T47](#t47-vulkan-narzut-hosta-pamięć-przy-ładowaniu-i-pipeline-cache)).

W HEAD na CPU kontekst tworzy tylko `ggml_backend_cpu_init()`, bez backendu BLAS, `cpu_threads = 0` zostawia domyślne 4 wątki ggml, a stałe trafiają do buforów z `ggml_backend_alloc_ctx_tensors` ([T37](#t37-pakiet-ptn-stałe-mapowane-w-miejscu-i-bloki-gguf-bez-rozpakowania)).

**Efekt.**

- PR #25691 (A100, Gemma 4 31B Q4_K_M): bez CUDA graphs „about 1,900 launches per Gemma 4 31B step, which cost 2.2–2.5 ms of a ~26 ms step.”
- PR #25693 (ten sam sprzęt i model): „A Gemma 4 31B decode step made 62 host-to-device copies and 64 stream syncs.” → „A decode step makes 2 copies and 4 syncs.”
- Replay grafów, wspólne stałe, stan i scheduler: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Przy domyślnym `max_cached_graphs = 1` prefill i decode jednej metody wypychają sobie graf. Każde przekroczenie kubełka 256 kluczy buduje graf od nowa („Decode still rebuilds its graph once per 256 steps”, #25697). Compute bufor ma rozmiar najgorszego przypadku największej metody przy pełnym cache, nawet gdy kontekst tylko dekoduje. Wyparty graf trzeba ponownie rozłożyć w buforach.

**Jak przenieść do innych silników.** Silnik z kilkoma metodami nad jednym modelem powinien trzymać wagi, KV cache i stan raz na kontekst, rezerwować compute bufory przy kompilacji i trzymać zbudowane grafy w cache z kluczem z kształtów, tak jak llama.cpp w jednym `llama_context`.

**Przydatność dla unpolar.** Brak. libllama b12110 ma te mechanizmy: ponowne użycie grafu przez `can_reuse` (dwa wyniki), jeden `ggml_backend_sched` z rezerwą najgorszego przypadku i jedną pamięć hybrydową dla stanu elementu i pytania. Na CPU silnik ExecuTorch byłby dla unpolar gorszy: kopiuje każdą stałą do anonimowego bufora ggml, więc 575 MB wag `pico-t` liczyłoby się do `phys_footprint` przy limicie 130 MB. Brak backendu BLAS oznacza, że mnożenia Q8_0 idą kernelami ggml-cpu, ale tę samą drogę (karta O07) daje sam llama.cpp z `GGML_BLAS=OFF`. Interpretacja: dla karty O12 to wskazówka ostrożności. Własny silnik na ggml wymagał w ExecuTorch dziesiątek commitów, które dopasowują graf do kształtów llama.cpp, a nadal nie mapuje wag.

### T37. Pakiet .ptn: stałe mapowane w miejscu i bloki GGUF bez rozpakowania

![T37: Pakiet .ptn: stałe mapowane w miejscu i bloki GGUF bez rozpakowania](pytorch--executorch/t37.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`a081a3da09f4`](https://github.com/pytorch/executorch/commit/a081a3da09f4ab40320a47ba16dbd6a16fd48651) stałe czytane na żądanie, [`c589d6c66098`](https://github.com/pytorch/executorch/commit/c589d6c6609863206167267daa8cf504d2e97a78) kontrakt dla spakowanych stałych, [`5b1be3944c50`](https://github.com/pytorch/executorch/commit/5b1be3944c502b80f0573c78545e10f982c615d7) mapowanie pakietu i `view_constant`, [`e97f481dd15c`](https://github.com/pytorch/executorch/commit/e97f481dd15c50d96077b7f3af0d742f2c85992a) ggml: stałe bez kopii na stercie, [`6e7819fb1ac5`](https://github.com/pytorch/executorch/commit/6e7819fb1ac57b2fd76d6f2701088dcfcfaa02e4) spakowane wagi GGUF Q6_K, [`d46adde9ea27`](https://github.com/pytorch/executorch/commit/d46adde9ea270a36f48e6f5a1ce8f81688506d6a) kontrakt `gguf:<type>` i Q8_0 na każdym silniku, [`0fb29cb64d3f`](https://github.com/pytorch/executorch/commit/0fb29cb64d3f59bc9368aed3de31c4b227588fc8) aktywacje int8 domyślnie, jak w llama.cpp, [`c52683d52395`](https://github.com/pytorch/executorch/commit/c52683d523956a91f2f23e86e02b4d8515314f96) `out_proj` Qwen3.5 zostaje spakowany, [`7f7be10bd928`](https://github.com/pytorch/executorch/commit/7f7be10bd928eeb9146020833b9d9ff674f10a66) stałe wyrównane do 64 bajtów |
| PR | [#22703](https://github.com/pytorch/executorch/pull/22703), [#23336](https://github.com/pytorch/executorch/pull/23336), [#23335](https://github.com/pytorch/executorch/pull/23335), [#23835](https://github.com/pytorch/executorch/pull/23835), [#23837](https://github.com/pytorch/executorch/pull/23837), [#25456](https://github.com/pytorch/executorch/pull/25456), [#25494](https://github.com/pytorch/executorch/pull/25494), [#25488](https://github.com/pytorch/executorch/pull/25488), [#26160](https://github.com/pytorch/executorch/pull/26160) |
| unpolar | **brak**: llama.cpp b12110 mapuje GGUF i wskazuje tensory wag w głąb mapowania, a bloki Q8_0 to jego własny format; silnik ggml ExecuTorch w HEAD nadal kopiuje każdą stałą z mapowania do bufora CPU |

**Problem.** Pierwszy czytnik `.ptn` rozpakowywał stałe przy ładowaniu: „Eager extraction duplicates model-sized weights and prevents direct placement into backend-managed memory” (#22703). Drugi problem to wagi GGUF: silnik, który rozpakowuje bloki do F32, trzyma kilka razy więcej bajtów niż plik.

**Mechanizm.**

1. [#22703](https://github.com/pytorch/executorch/pull/22703): `Package::load(path)` czyta tylko katalog ZIP, `program.ptg` i nagłówek safetensors. Dane są czytane na żądanie: `constant_info` (bez odczytu), `acquire_constant` (własna kopia), `load_constant_into` (do bufora wywołującego).
2. [#23335](https://github.com/pytorch/executorch/pull/23335): `Package::load` mapuje plik, a `ZipReader::locate_member_data` szuka początku danych w nagłówkach lokalnych ZIP („libzip does not expose where member data starts”) i przyjmuje tylko członków zapisanych bez kompresji. `view_constant` zwraca widok, który trzyma mapowanie.
3. [#23835](https://github.com/pytorch/executorch/pull/23835): silnik ggml ładuje stałą dla bufora CPU przez `load_constant_into` prosto do `tensor->data`, bez kopii na stercie. Dla GPU kopia zostaje: „ROCm fails to pin a file-backed mapping, and ggml_backend_tensor_set from one is several times slower.”
4. [#26160](https://github.com/pytorch/executorch/pull/26160): `write_ptn` zaczyna dane każdej stałej od wielokrotności 64 bajtów, wypełniając luki tensorami `__padding__.<n>`, bo „Engines that map a package, such as ggml-CPU, can then use constants in place.” W HEAD ten ostatni krok nie istnieje: `GgmlExecutor.cpp` alokuje stałe przez `ggml_backend_alloc_ctx_tensors` i kopiuje je z mapowania.
5. GGUF: [#23336](https://github.com/pytorch/executorch/pull/23336) pozwala, by spakowany tensor był bezpośrednim operandem op. [#25456](https://github.com/pytorch/executorch/pull/25456) definiuje `gguf:<type>` jako „a GGUF tensor's blocks exactly as the file stores them in ggml's little-endian layout” i dodaje Q8_0. Silnik ggml przekazuje bloki do `mul_mat`, a [#25494](https://github.com/pytorch/executorch/pull/25494) kwantyzuje aktywacje do formatu bloków wag („ggml's int8 activations as in llama.cpp”). [#25488](https://github.com/pytorch/executorch/pull/25488) zamiast przestawiać kolumny `linear_attn.out_proj` Qwen3.5 (co przecinało bloki) permutuje wejście tej warstwy.

**Efekt.**

- PR #25488: przestawione kolumny wymuszały dekwantyzację, „1.33 GB more in a Qwen3.5-9B PTN, 5.19 GB in a 27B one.”
- Opcja testowa `dequantize_weight_only_for_testing` w HEAD opisuje koszt rozpakowania: „about 4-12x their packed size by type (q8_0 ~3.8x, q4_k ~7x, q2_k ~12x)”.
- Mapowanie i wyrównanie: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Na ggml-CPU w HEAD zniknęła tylko kopia pośrednia; stała i tak ląduje w buforze ggml, więc pamięć procesu obejmuje całe wagi. Widok w miejscu wymaga wyrównania do rozmiaru elementu, a starsze pakiety go nie mają. Typy GGUF są dodawane tylko „with eager validation” (lista `kValidatedGgufTypes`), a pakiety big-endian są odrzucane.

**Jak przenieść do innych silników.** Format kontenera z wyrównanymi, nieskompresowanymi danymi pozwala mapować wagi zamiast je kopiować; ostatni krok to bufor backendu owinięty wokół adresu w mapowaniu. Wagi kwantyzowane warto trzymać w formacie bloków kernela, a permutacje kanałów przenosić na stronę aktywacji, żeby nie przecinać bloków.

**Przydatność dla unpolar.** Brak. To, do czego `.ptn` dopiero dąży, llama.cpp b12110 już robi: mapuje cały GGUF i ustawia tensory wag w buforze CPU na adresy w mapowaniu, dzięki czemu w ledgerze iOS wagi `pico-t` to 1,0 MB „mapped weights”. Bloki Q8_0 trzymane bez rozpakowania i kwantyzacja aktywacji do Q8_0 to domyślna ścieżka ggml-cpu. Interpretacja: na iOS silnik ExecuTorch w HEAD trzymałby całe wagi w pamięci anonimowej liczonej do `phys_footprint`. Lekcja z #25488 dotyczy ładowania GGUF do modułów transformers, a nie llama.cpp, który czyta tensory w swoim układzie.

### T38. Widoki strided zamiast kopii w loweringu do ggml

![T38: Widoki strided zamiast kopii w loweringu do ggml](pytorch--executorch/t38.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`96887ee790ea`](https://github.com/pytorch/executorch/commit/96887ee790ea34f46d7c7f97ee57ae49bd372277) kopia o ciągłym wyniku jako widok wejścia, [`94065b7d3780`](https://github.com/pytorch/executorch/commit/94065b7d3780bd62eae755ae4838c22cf183fcce) permutacje jako odroczone widoki strided, [`593e408e1e41`](https://github.com/pytorch/executorch/commit/593e408e1e41338a5f6cb393bebaee7ca7df77f2) `slice_copy` jako widok, [`09d46a77bdf5`](https://github.com/pytorch/executorch/commit/09d46a77bdf55139afb2394b4d268938f91de6ba) `cat` jednym kernelem przez widoki `[inner, mid, outer]`, [`4a2db6404a27`](https://github.com/pytorch/executorch/commit/4a2db6404a2757d865e29e7c5ed1507b22d58a2b) rozgłaszanie lewego operandu bez `ggml_repeat`, [`06278d4c8594`](https://github.com/pytorch/executorch/commit/06278d4c85948ea700be961ef80aafa7ed1cf42a) suma kilku wycinków przez dodawanie widoków |
| PR | [#23840](https://github.com/pytorch/executorch/pull/23840), [#23854](https://github.com/pytorch/executorch/pull/23854), [#25514](https://github.com/pytorch/executorch/pull/25514), [#25515](https://github.com/pytorch/executorch/pull/25515), [#25838](https://github.com/pytorch/executorch/pull/25838), [#25833](https://github.com/pytorch/executorch/pull/25833) |
| unpolar | **brak**: llama.cpp buduje graf `qwen35` ręcznie na widokach ggml, a M-RoPE to jedno `ggml_rope_multi`; kopie, które ten mechanizm usuwa (`permute_copy`, `slice_copy`, tablice M-RoPE ze `slice_scatter`), pochodzą z eksportu PyTorch i w grafie llama.cpp nie powstają |

**Problem.** Graf z `torch.export` jest funkcyjny: transpozycja, wycinek czy `cat` to operacje kopiujące (`permute_copy`, `slice_copy`). Dosłowne obniżenie każdej z nich do ggml daje węzeł `CONT` (kopię do ciągłej pamięci) albo osobny kernel. Każdy taki węzeł to pełny odczyt i zapis aktywacji oraz, na GPU, czas hosta na węzeł.

**Mechanizm.** Lowering silnika ggml ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory); `GgmlGraphBuilder.cpp`, `GgmlLowerShape.cpp`, `GgmlLowerElementwise.cpp`) zostawia kopie jako widoki, gdy wolno:

1. [#23840](https://github.com/pytorch/executorch/pull/23840): op kopiujący o ciągłym wyniku współdzieli pamięć wejścia przez widok, chyba że pamięć jest trwała, już zapisana albo węzeł dotyka wartości zapisywanej w miejscu (`index_written_values`).
2. [#23854](https://github.com/pytorch/executorch/pull/23854): permutacja pamięci, której graf nie zapisuje, zostaje odroczonym widokiem strided (`deferred_`). Zwykły konsument dostaje jeden `ggml_cont` na wartość, a lowering czytający strides (permute, cast, rope, zapis wierszy, attention, prawy operand matmul) bierze widok wprost, „so a transpose -> rope -> transpose back chain costs no copies at any length.”
3. [#25514](https://github.com/pytorch/executorch/pull/25514): to samo dla `slice_copy`; `slice_scatter` łączy zakresy wierszy bez kopii.
4. [#25515](https://github.com/pytorch/executorch/pull/25515): `cat` ciągłych operandów idzie jako widoki `[inner, mid, outer]`, więc ggml-cuda uruchamia jeden kernel zamiast jednego na wycinek `ne[3]`.
5. [#25838](https://github.com/pytorch/executorch/pull/25838) i [#25833](https://github.com/pytorch/executorch/pull/25833): lewy operand add/mul rozgłasza się jak prawy („ggml broadcasts only a binary op's right operand”), a suma 2–15 wycinków środkowego wymiaru to dodawania widoków zamiast permutacji i kopii.

**Efekt.**

- PR #25514 (Qwen3.5, decode): „A tiny Qwen3.5 decode step drops from 488 to 468 ggml nodes and from 24 to 4 CONT nodes.”
- PR #25515 (Qwen3.5, ggml-cuda): „A Qwen3.5 512-token prefill chunk launched about 2,100 concat kernels for 69 concat nodes, most from M-RoPE's interleaving slice_scatter over tokens.”
- Czasy: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Widok jest legalny tylko na pamięci, której nic nie zapisuje w miejscu, więc lowering śledzi zapisane i aliasowane pamięci (`written_storage_`, `aliased_storage_`) i w razie wątpliwości kopiuje; zapis w miejscu do pamięci objętej widokiem rzuca wyjątek. Kernel konsumenta musi umieć czytać strides, inaczej widok i tak skończy się `ggml_cont`.

**Jak przenieść do innych silników.** Kompilator grafu z eksportu powinien traktować `permute`, `slice` i `cat` jako zmianę metadanych, dopóki pamięć nie jest zapisywana, i materializować kopię dopiero u konsumenta, który wymaga ciągłości. Na CPU zysk to ruch w pamięci: każda pominięta kopia to jeden odczyt i zapis aktywacji.

**Przydatność dla unpolar.** Brak. llama.cpp nie dostaje grafu z eksportu: `llama_model_qwen35::graph` buduje węzły ręcznie na `ggml_view_*`, `ggml_reshape` i `ggml_permute`, a kernele ggml-cpu czytają strides (`nb`). Wzorzec, który w ExecuTorch dał ok. 2100 kerneli concat (tablice M-RoPE ze `slice_scatter`), w b12110 jest jednym `ggml_rope_multi` na Q i na K. Interpretacja: w grafie `qwen35` b12110 zostają pojedyncze jawne kopie, np. `ggml_cont_2d` bramki w 6 warstwach attention, ale nie pochodzą z tego mechanizmu, a ich koszt przy prefillu 64–128 tokenów jest mały wobec mnożeń macierzy.

### T39. Pozycje liczone na hoście: attention tylko po otwartym zakresie kluczy

![T39: Pozycje liczone na hoście: attention tylko po otwartym zakresie kluczy](pytorch--executorch/t39.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`2b439d684002`](https://github.com/pytorch/executorch/commit/2b439d68400254e900a4be66cd2b3b1aba656d5a) lowering attention HF Llama do ggml, [`8656f636c717`](https://github.com/pytorch/executorch/commit/8656f636c717d199e4426afca373a46952b6b2f7) wspólna maska F16 dla warstw, [`cd3e4dcd6677`](https://github.com/pytorch/executorch/commit/cd3e4dcd6677fbade995be74dae044b6f056909d) wprowadzenie `HostIntEvaluator` i prefiksu kluczy w kubełkach po 256, [`366220c4cc1d`](https://github.com/pytorch/executorch/commit/366220c4cc1d552c1e3e07b20227adbf7979c208) poprawka: `aten.slice` (transformers 5), [`93fae695280c`](https://github.com/pytorch/executorch/commit/93fae695280c308a2b33873d4eac0a0605a8f413) rozszerzenie na iloczyny masek i grupy masek, [`fae391ddeae6`](https://github.com/pytorch/executorch/commit/fae391ddeae667fe811cdc9275d5c49b11a8c480) wspólna maska iloczynu, [`8ddf65b35887`](https://github.com/pytorch/executorch/commit/8ddf65b35887fc1ec2b3d42f5aa46cb21ab2bd43) początek zakresu dla sliding window, [`e221680b6cd2`](https://github.com/pytorch/executorch/commit/e221680b6cd260bb0b810078968f59f0ad5a91c4) flagi znane na hoście usuwają mnożenia stanu, [`2813139ca40f`](https://github.com/pytorch/executorch/commit/2813139ca40fafb4619de04dd38ef4ad8e9dc382) poprawka: cache ponad 65 536 kluczy, [`d7b9e129f284`](https://github.com/pytorch/executorch/commit/d7b9e129f284f5d78d7e341c9891abe4d29bfc2f) opcja `flash_attention` |
| PR | [#23831](https://github.com/pytorch/executorch/pull/23831), [#23838](https://github.com/pytorch/executorch/pull/23838), [#23856](https://github.com/pytorch/executorch/pull/23856), [#25465](https://github.com/pytorch/executorch/pull/25465), [#25692](https://github.com/pytorch/executorch/pull/25692), [#25696](https://github.com/pytorch/executorch/pull/25696), [#25697](https://github.com/pytorch/executorch/pull/25697), [#25830](https://github.com/pytorch/executorch/pull/25830), [#25834](https://github.com/pytorch/executorch/pull/25834), [#25883](https://github.com/pytorch/executorch/pull/25883) |
| unpolar | **brak**: llama.cpp b12110 robi to natywnie: attention czyta tylko zajęte komórki KV dopełnione do 256 (`get_n_kv`), a stan rekurencyjny zeruje tylko komórka nowej sekwencji (`rs_z`), więc nie ma czego przenosić |

**Problem.** Model wyeksportowany ze statycznym KV cache i maską jako wejściem ma stałe kształty: attention za każdym razem czyta cały bufor, a maska zeruje nieużyte klucze. Eksporty modeli z Gated DeltaNet resetują też stan rekurencyjny mnożeniem `state * (position != 0)` przy każdym wywołaniu. Pozycje są znane na hoście przed obliczeniem, ale graf tego nie wie.

**Mechanizm.** Silnik ggml ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory); `GgmlHostInts.cpp`, `GgmlLowerAttention.cpp`):

1. [#23856](https://github.com/pytorch/executorch/pull/23856): `HostIntEvaluator` liczy na hoście małe podgrafy całkowitoliczbowe (arange, `sym_size`, porównania, arytmetyka na pozycjach cache i stałych) dla bieżących wejść. Gdy maska jest porównaniem indeksu klucza z pozycjami zapytań i zostawia otwarty tylko prefiks kluczy, attention i maska obejmują tylko ten prefiks, zaokrąglony w górę do 256 kluczy. Zaokrąglony prefiks wchodzi do klucza cache grafów, więc decode buduje nowy graf raz na 256 kroków.
2. [#25692](https://github.com/pytorch/executorch/pull/25692): iloczyn masek boolowskich to koniunkcja, maski o wspólnych wartościach liczą się razem po najszerszym zakresie, stałe do 2^16 elementów. [#25697](https://github.com/pytorch/executorch/pull/25697): zakres zaczyna się w kubełku pierwszego otwartego klucza (sliding window), a K/V są czytane widokami `[start, end)`.
3. [#25830](https://github.com/pytorch/executorch/pull/25830): iloczyn z jednoelementową flagą `compare(x, c)`, gdzie x jest znane na hoście, przy fladze 1 obniża się do drugiego operandu; flaga wchodzi do klucza grafu. Powód: „Exports reset each recurrent state with state * (position != 0) on every call, a full read and write of every state that decode never needs.”
4. Poprawki cichych powrotów do pełnego cache: [#25465](https://github.com/pytorch/executorch/pull/25465) (przesunięcia pozycji przez `cache_position[:1]` w transformers 5) i [#25834](https://github.com/pytorch/executorch/pull/25834) (cache ponad 2^16 kluczy, wyszukiwanie binarne).

**Efekt.**

- PR #25692 (A100, Gemma 4 31B Q4_K_M, decode): „Before: attention over all 4,096 keys in all 60 layers; flash attention kernels took 2.90 ms.” Po zmianie „0.88 ms, vs 0.93 ms in llama.cpp.”
- PR #25697 (ten sam sprzęt i model, kontekst 2048): „Before: 24.01 ms/step.” „After: 23.56 ms/step; llama.cpp takes 23.45.”
- PR #25834: bez poprawki „a 9B model at a 131,328-key context lost 34% of pp512 and 25% of tg128.”
- PR #25696: „49 `scale_f32` and 49 F32 to F16 kernels fewer per step.”

**Koszty i ograniczenia.** Zysk zależy od dopasowania wzorca maski; maska niedopasowana albo czytana przez inny op zostaje przy attention po całym cache, bez ostrzeżenia (dwie poprawki wyżej). Pominięcie zamaskowanych kluczy zmienia zaokrąglenia: w #25697 zachłanny tekst zmienił się na 16. tokenie, przy remisie. Każde przekroczenie kubełka to przebudowa grafu.

**Jak przenieść do innych silników.** Silnik z grafem o stałych kształtach może odzyskać zachowanie silników dynamicznych, licząc na hoście wartości zależne tylko od pozycji i specjalizując graf w kubełkach. Kubełki ograniczają liczbę wariantów grafu, a flagi znane przed wywołaniem usuwają operacje, które w danym kroku nic nie zmieniają.

**Przydatność dla unpolar.** Brak. llama.cpp nie potrzebuje tej rekonstrukcji, bo graf buduje z wiedzą o komórkach KV. W b12110 `llama_kv_cache::get_n_kv` zwraca zajęte komórki dopełnione do 256 („pad the n_kv value so that the graph remains constant across batches and can be reused”), czyli ten sam kubełek, do którego ExecuTorch dochodzi przez `HostIntEvaluator`. Odpowiednik flagi z #25830 to `rs_z`: graf zeruje widok jednej komórki stanu, a gdy żadna sekwencja nie startuje, widok ma rozmiar 0 („this is a no-op when the view is zero-sized”). Interpretacja: przy prefillu elementu do ok. 960 tokenów i `n_ctx` 1024 attention 6 warstw `qwen35` czyta najwyżej 1024 wiersze KV, więc nie ma tu zysku do odzyskania.

### T40. Delegat Core ML dla ANE: cały graf, stan KV, kompresja wag i cache modeli

![T40: Delegat Core ML dla ANE: cały graf, stan KV, kompresja wag i cache modeli](pytorch--executorch/t40.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`286aaccd23ca`](https://github.com/pytorch/executorch/commit/286aaccd23ca0e52fe11e6171525af9c048f58bf) wprowadzenie delegata, [`7d4bafcea55f`](https://github.com/pytorch/executorch/commit/7d4bafcea55fa829c0b64a4eefce99fb8e1c7c35) cały model w jednym delegacie, [`f471556c05a2`](https://github.com/pytorch/executorch/commit/f471556c05a26de383435cbf9f9896bb24f8ca0d) KV cache jako stan Core ML, [`1793c4a46663`](https://github.com/pytorch/executorch/commit/1793c4a466632b629d2c2e392e66ad9cfd847b6b) SDPA bez dekompozycji, [`54dccc9c6b20`](https://github.com/pytorch/executorch/commit/54dccc9c6b20f734be5c19a86baf2b73ea45f4b7) statyczny llama dla ANE, [`9574270801af`](https://github.com/pytorch/executorch/commit/9574270801af22b62f6e9f2466fdc62817bbc8d3) paletyzacja wag, [`de170428e33d`](https://github.com/pytorch/executorch/commit/de170428e33d001544add04d47af0a3ba63595ae) przechowywanie skompilowanych modeli, [`82c1d772f74b`](https://github.com/pytorch/executorch/commit/82c1d772f74beca46dd43380126dcb34500902ff) revert, [`aeee757953f4`](https://github.com/pytorch/executorch/commit/aeee757953f4ae4ad40835b92972f984ee459e11) ponowne wprowadzenie, [`8ab593b7db34`](https://github.com/pytorch/executorch/commit/8ab593b7db34243ab5604478b724e7429b2745ee) funkcje prefill i decode ze wspólnymi wagami, [`6020c29275f2`](https://github.com/pytorch/executorch/commit/6020c29275f2340dcadecc3e9f222be7a2ca6b82) cache `.mlmodelc`, [`aed328df53ef`](https://github.com/pytorch/executorch/commit/aed328df53ef2cf6a992026b4a577e83baf3126e) IOSurface bez kopii |
| PR | [#753](https://github.com/pytorch/executorch/pull/753), [#2975](https://github.com/pytorch/executorch/pull/2975), [#5165](https://github.com/pytorch/executorch/pull/5165), [#5258](https://github.com/pytorch/executorch/pull/5258), [#8436](https://github.com/pytorch/executorch/pull/8436), [#13051](https://github.com/pytorch/executorch/pull/13051), [#13560](https://github.com/pytorch/executorch/pull/13560), [#14383](https://github.com/pytorch/executorch/pull/14383), [#14768](https://github.com/pytorch/executorch/pull/14768), [#16791](https://github.com/pytorch/executorch/pull/16791), [#18682](https://github.com/pytorch/executorch/pull/18682), [#24261](https://github.com/pytorch/executorch/pull/24261) |
| unpolar | **brak**: unpolar wyklucza Core ML i Neural Engine (brak eksportu Gated DeltaNet), a w pomiarze M24 Core ML na GPU zajmował 124–187 MB i był wolniejszy niż CPU |

**Problem.** ANE (Apple Neural Engine) wykonuje tylko to, co Core ML skompiluje dla niego. Każde cięcie grafu między Core ML a kernelami ExecuTorcha to kopia tensorów, KV cache jako wejście i wyjście kopiuje się przy każdym wywołaniu, a pierwsze ładowanie kompiluje `.mlpackage` do `.mlmodelc`.

**Mechanizm.** Kod w HEAD: `backends/apple/coreml/` i `examples/apple/coreml/llama/`.

1. Cały graf w jednym delegacie: [#2975](https://github.com/pytorch/executorch/pull/2975) przestał pomijać `aten.index_put`, które dzieliło model „into 13 pieces”, bo „we prefer to delegate the whole model to Core ML”. `lower_full_graph` ([#12532](https://github.com/pytorch/executorch/pull/12532)) zgłasza błąd, gdy coś zostaje poza delegatem.
2. Stan: [#5165](https://github.com/pytorch/executorch/pull/5165) oznacza mutable buffers (KV cache) tagiem ich użytkowników, więc cache staje się stanem Core ML zamiast wejściem grafu (iOS 18 albo macOS 15).
3. Operacje: od iOS 18 SDPA zostaje w całości ([#5258](https://github.com/pytorch/executorch/pull/5258)), a widoki i `repeat_interleave` są rozkładane ([#12972](https://github.com/pytorch/executorch/pull/12972): „CoreML's translation of repeat_interleave has poor perf”).
4. Statyczny llama dla ANE ([#8436](https://github.com/pytorch/executorch/pull/8436)): stały kawałek tokenów, K/V jako wejścia i wyjścia, cache „sliding”, logit tylko ostatniej pozycji; od [#16184](https://github.com/pytorch/executorch/pull/16184) to model z [T34](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane). [#16791](https://github.com/pytorch/executorch/pull/16791) eksportuje osobne funkcje prefill i decode ze wspólnymi wagami. Skrypt `export_static_llm_coreml.py` w HEAD: `--input_len 32`, `--max_context_len 1024`, fp16 („The ANE requires fp16.”), wagi `c4w` („The ANE requires channelwise.”).
5. Kompresja: [#4458](https://github.com/pytorch/executorch/pull/4458): „fp16 model can run on iOS 15, while 8a8w quantization requires iOS 17, and 4w quantization requires iOS 18”; [#13051](https://github.com/pytorch/executorch/pull/13051) mapuje `dequantize_codebook` z torchao na `constexpr_lut_to_dense` (paletyzacja: wagi jako indeksy do tablicy wartości).
6. Ładowanie: [#13560](https://github.com/pytorch/executorch/pull/13560) przeniósł skompilowane modele z katalogu tymczasowego, [#14383](https://github.com/pytorch/executorch/pull/14383) to wycofał, [#14768](https://github.com/pytorch/executorch/pull/14768) przywrócił z poprawkami. `ETCoreMLModelCache` ([#18682](https://github.com/pytorch/executorch/pull/18682)) trzyma `{identifier}.mlmodelc` z plikami `.accessed` do usuwania najdawniej używanych i atomowym `rename()`. [#24261](https://github.com/pytorch/executorch/pull/24261) wiąże bufory IOSurface fp16, które Core ML czyta i pisze „in place”. [#19252](https://github.com/pytorch/executorch/pull/19252) dodał `coreml_compute_plan.py`, który pokazuje, na ANE, GPU czy CPU trafia każda operacja.

**Efekt.**

- PR #16144 (statyczny model dla Core ML, bez nazwy modelu i urządzenia): usunięcie `repeat_interleave` daje „about 10-15%, depending on the hardware”.
- Poza tym commity i PR nie podają pomiarów; „13 pieces” z #2975 to liczba partycji, nie czas.

**Koszty i ograniczenia.** Stan wymaga iOS 18. ANE wymaga stałych kształtów, fp16 i wag 4-bit per kanał albo LUT. Pierwsze ładowanie nowego modelu nadal go kompiluje, a cache zajmuje dysk i wymaga sprzątania.

**Jak przenieść do innych silników.** Oddawać akceleratorowi cały graf z KV cache jako jego stanem, a skompilowany artefakt trzymać na dysku pod identyfikatorem modelu, zapisywany atomowo.

**Przydatność dla unpolar.** Brak. unpolar nie używa Core ML ani Neural Engine, bo nie ma eksportu dla Gated DeltaNet. W pomiarze M24 Core ML z jednostkami GPU zajmował 124–187 MB przy limicie 130 MB i był wolniejszy niż CPU. Formaty wag ANE nie są Q8_0, więc odczyty musiałyby osobno udowodnić granicę 0,01. Interpretacja: ponowna ocena wymagałaby rekurencji GDN w operacjach, które Core ML kieruje na ANE (do sprawdzenia przez `MLComputePlan`), i pomiaru na iPhone Air; żaden commit ExecuTorcha nie daje takich danych.

### T41. Backend Metal (AOTInductor): commitAndContinue, pula buforów i kernele z MLX

![T41: Backend Metal (AOTInductor): commitAndContinue, pula buforów i kernele z MLX](pytorch--executorch/t41.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`bb4f7ae9d626`](https://github.com/pytorch/executorch/commit/bb4f7ae9d62627188dec97f7dd48b685110c7584) wprowadzenie backendu, [`3044dd839900`](https://github.com/pytorch/executorch/commit/3044dd839900de24becb57e005367f1b72d09eb7) cache grafów MPSGraph, [`e7931355bade`](https://github.com/pytorch/executorch/commit/e7931355baded9dd22b99bc535c70e0a1a96df40) kernel `sdpa_vector` z MLX, [`0e89b09086de`](https://github.com/pytorch/executorch/commit/0e89b09086de271ed00a0ddd919773e335b5a66b) `qmv` z MLX dla M = 1, [`ff761654ae69`](https://github.com/pytorch/executorch/commit/ff761654ae69ca01c4231ef68b62fa384f1b89e4) `qmm` dla M > 1, [`f2fb2149d983`](https://github.com/pytorch/executorch/commit/f2fb2149d983b4d6c0f41c98041a9e36a2639ece) commitAndContinue co N dispatchy, [`a40ceccdb91c`](https://github.com/pytorch/executorch/commit/a40ceccdb91c4ede68437f9c157afc8fdfcb891f) pula buforów, [`c015241a6096`](https://github.com/pytorch/executorch/commit/c015241a6096f121b85e76bfc49cf5fc91e45aec) GQA w kernelu zamiast `repeat_interleave`, [`fd677f301837`](https://github.com/pytorch/executorch/commit/fd677f3018371566b25372f05d401d02351388f9) usunięcie starego delegata MPS |
| PR | [#15015](https://github.com/pytorch/executorch/pull/15015), [#15346](https://github.com/pytorch/executorch/pull/15346), [#16086](https://github.com/pytorch/executorch/pull/16086), [#17187](https://github.com/pytorch/executorch/pull/17187), [#17362](https://github.com/pytorch/executorch/pull/17362), [#17671](https://github.com/pytorch/executorch/pull/17671), [#17712](https://github.com/pytorch/executorch/pull/17712), [#17720](https://github.com/pytorch/executorch/pull/17720), [#22181](https://github.com/pytorch/executorch/pull/22181) |
| unpolar | **częściowa**: tylko build macOS; ggml-metal w b12110 już planuje bufory raz i wysyła pierwszy kawałek grafu przed kodowaniem reszty, a z pomysłów ExecuTorcha zostaje do zmierzenia gęstsze wysyłanie command bufferów przy krótkim prefillu pytania |

**Problem.** Model skompilowany przez AOTInductor (kompilator PyTorcha do biblioteki `.so`) woła na Metalu setki małych kerneli. Kodowane do jednego command buffera i wysłane na końcu zostawiają GPU bezczynne w czasie kodowania. Każda alokacja tensora wołała `newBufferWithLength`, a attention szło przez MPSGraph ([#15023](https://github.com/pytorch/executorch/pull/15023)).

**Mechanizm.** Kod w HEAD: `backends/apple/metal/runtime/shims/et_metal.mm` i `backends/apple/metal/runtime/ops/`.

1. Backend ([#15015](https://github.com/pytorch/executorch/pull/15015) i sąsiednie PR z października 2025): `.so` z AOTInductor plus shimy C (`ETMetalStream`, `ETMetalKernelFunction`) i operacje awaryjne przez MPSGraph. [#15346](https://github.com/pytorch/executorch/pull/15346) dodał globalny `graph_cache` skompilowanych `MPSGraph` (klucz: operacja, kształty, dtype). [#15341](https://github.com/pytorch/executorch/pull/15341) wyjął wagi z `.so` do osobnego bloba.
2. Wysyłanie pracy ([#17671](https://github.com/pytorch/executorch/pull/17671)): `ETMetalStream` liczy dispatche i co N woła `[commandBuffer commitAndContinue]`, „so the Metal driver can prepare batch N+1 while the GPU executes batch N”. `getDefaultFlushInterval` bierze N z ostatniej litery nazwy architektury GPU: 20 dla iPhone'a, 40 dla układów bazowych i Pro, 50 dla Max i Ultra („matching MLX's approach”); `ET_METAL_FLUSH_INTERVAL` to nadpisuje.
3. Pula buforów ([#17712](https://github.com/pytorch/executorch/pull/17712)): `MetalBufferPool` zamiast `newBufferWithLength` przy każdej alokacji. Dobór best-fit z posortowanej multimapy, z zapasem do `min(2x requested, requested + 32KB)`, wyrzucanie najdawniej używanych powyżej 256 MB (`ET_METAL_BUFFER_POOL_SIZE_MB`); bufory większe niż połowa puli są zwalniane od razu.
4. Kernele z MLX: `sdpa_vector` z online softmax w pamięci threadgroup ([#16086](https://github.com/pytorch/executorch/pull/16086)), potem causal, head_dim 256 i `enable_gqa`. Model Voxtral woła SDPA tak, żeby kernel sam obsłużył GQA przez `gqa_factor = n_heads / n_kv_heads` ([#17720](https://github.com/pytorch/executorch/pull/17720)). Linear 4-bit (`torchao::_linear_fp_act_4bit_weight`): w HEAD `qmv_fast` dla `M == 1 && N % 8 == 0 && K % 512 == 0`, `qmv_impl` dla innych M = 1 i kafelkowy `qmm` dla M > 1 ([#17187](https://github.com/pytorch/executorch/pull/17187), [#17362](https://github.com/pytorch/executorch/pull/17362)).
5. [#18673](https://github.com/pytorch/executorch/pull/18673) naprawił wyciek: „1 leak per execute() call”. Wcześniejszą drogę na GPU Apple, delegat MPS, [#22181](https://github.com/pytorch/executorch/pull/22181) usunął jako przestarzały.

**Efekt.**

- PR #17671 (Voxtral, M1 Pro): „reducing Voxtral per-token latency from ~125ms to ~85ms on M1 Pro (7.5 -> 10.3 tok/s)”.
- PR #17712 (M1): „Improve Voxtral from 13 tokens/s to 19 tokens/s on M1”, „Improve Parakeet from 350 tokens/s to 560 tokens/s”.
- PR #16086: „Speeds up voxtral/whisper by 2-3x”.
- PR #17720 (Voxtral, 32 głowy Q i 8 głów KV): „repeat_interleave materialized 128MB of expanded KV per layer vs 32MB with native GQA”, „Improved from 19 tokens/s to 40 tokens/s”.
- PR #18673: bez poprawki „22K+ tensors accumulated, causing progressive slowdown (69ms → 181ms/step)”.

**Koszty i ograniczenia.** Pula trzyma domyślnie do 256 MB zwolnionych buferów w pamięci procesu. Interwał wysyłania to heurystyka dla klasy układu. Kernele są instancjonowane dla stałych head_dim (64, 96, 128, 256) i grup {32, 64, 128}.

**Jak przenieść do innych silników.** Wysyłać command buffer co kilkadziesiąt dispatchy zamiast raz na graf, rozdzielić kernele linear dla jednego wiersza i dla wielu wierszy, a GQA liczyć w kernelu attention zamiast powielać K/V. Pula buforów jest potrzebna tylko w runtime, który alokuje tensory pośrednie w czasie wykonania.

**Przydatność dla unpolar.** Częściowa, bo dotyczy tylko buildu macOS (Metal liczy cały graf, limit 730 MB, musi pobić build CPU w p95 w granicy 0,01). Większość problemów tego backendu ggml-metal w b12110 już rozwiązał: bufory planuje raz alokator grafu ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia) opisuje odpowiednik w ExecuTorchu), a wątek wywołujący wysyła pierwsze `MAX(64, 0.1*n_nodes)` węzłów przed zakodowaniem reszty w drugim command bufferze (`ggml-metal-context.m`). Kernele 4-bit odpadają przez regułę Q8_0. Interpretacja: zostaje gęstsze wysyłanie. W llama.cpp HEAD przy jednym wątku kodującym graf jest wysyłany co 256 węzłów, a ExecuTorch wysyła co 40 dispatchy na układach bazowych, więc krótki prefill pytania (38–80 tokenów) może jeszcze zyskać. Kroki:

1. Karta O12: w kopii b12110 przenieść wysyłanie kawałkami z `ggml-metal-context.m` z llama.cpp HEAD i sprawdzić kawałki 256 i 40 węzłów.
2. Na MacBooku Air M4 w trzech świeżych procesach zmierzyć czas pytania i p95 elementu wobec buildu CPU, pik `phys_footprint` (do 730 MB) i odczyty w granicy 0,01.

### T42. Delegat MLX: ograniczanie szczytu phys_footprint

![T42: Delegat MLX: ograniczanie szczytu phys_footprint](pytorch--executorch/t42.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`38c5ca30c3cb`](https://github.com/pytorch/executorch/commit/38c5ca30c3cb8b6e520a4075c1fa6bb499a6c04b) wprowadzenie delegata MLX ze stałymi bez kopii, [`66feb0adb2a1`](https://github.com/pytorch/executorch/commit/66feb0adb2a1175fc63440cd73919d8899dfe16f) pierścień KV `window + chunk - 1`, [`574bfca56ab5`](https://github.com/pytorch/executorch/commit/574bfca56ab5bcfc5194771570da96a721eb9c9f) ponowne użycie slotów tymczasowych przy eksporcie, [`1acb0da45f79`](https://github.com/pytorch/executorch/commit/1acb0da45f79a33a6b8e538e1c65cbc2a9a8185d) poprawka: bez drugiej kopii KV cache, [`067632da1584`](https://github.com/pytorch/executorch/commit/067632da15842abfb1d1192e73bcfe7f954dc37f) bariery ewaluacji po budżecie bajtów, [`419964398178`](https://github.com/pytorch/executorch/commit/4199643981782b3c34cf3922e083e0f80b7a5628) zwalnianie slotu po ostatnim użyciu, [`c43603228747`](https://github.com/pytorch/executorch/commit/c4360322874708a1dfa1613da1bd7a57d11852bd) czyszczenie cache buforów MLX po każdym forward |
| PR | [#17803](https://github.com/pytorch/executorch/pull/17803), [#20341](https://github.com/pytorch/executorch/pull/20341), [#20342](https://github.com/pytorch/executorch/pull/20342), [#20560](https://github.com/pytorch/executorch/pull/20560), [#22932](https://github.com/pytorch/executorch/pull/22932), [#23109](https://github.com/pytorch/executorch/pull/23109), [#24157](https://github.com/pytorch/executorch/pull/24157) |
| unpolar | **brak**: unpolar wyklucza MLX, a problem leniwego grafu nie istnieje w llama.cpp, który liczy węzły po kolei w jednym buforze obliczeń planowanym według ostatniego użycia (9,9 MB w ledgerze iOS) |

**Problem.** MLX liczy leniwie: interpreter delegata tylko buduje graf, a obliczenia rusza `async_eval` na wyjściach metody. PR #22932: „every intermediate in the method is live at the same instant”. Na iOS cały ten szczyt trafia do `phys_footprint` aplikacji, a po przekroczeniu limitu proces zabija jetsam (mechanizm iOS, który kończy procesy przekraczające limit pamięci).

**Mechanizm.** Kod w HEAD: `backends/mlx/runtime/MLXBackend.cpp`, `MLXInterpreter.h`, `backends/mlx/builder/slot_manager.py`.

1. Przy eksporcie ([#20342](https://github.com/pytorch/executorch/pull/20342)) menedżer kontekstu `tmp_scope` oddaje sloty tymczasowe handlera operacji do puli, więc kolejne instrukcje używają ich ponownie.
2. W runtime ([#22932](https://github.com/pytorch/executorch/pull/22932)) opcja `eval_threshold_bytes` wymusza ewaluację żywych tensorów, gdy pośrednie wyniki od ostatniej bariery przekroczą budżet bajtów. Domyślnie 0, czyli wyłączone. Budżet bajtów, a nie liczba instrukcji, bo „the cost tracks the **number** of barriers”.
3. [#23109](https://github.com/pytorch/executorch/pull/23109) zwalnia slot tymczasowy po ostatnim użyciu w łańcuchu instrukcji (tabela liczona raz przy ładowaniu; łańcuchy z SCAN albo IF są pominięte). Bez tego plan, który daje prawie każdej instrukcji własny slot, kończył prefill gemma4-e2b z 1918 żywymi tensorami.
4. MLX oddaje zwolnione bufory do własnego cache, a nie do systemu, więc `clear_cache_interval=1` czyści go po każdym forward ([#24157](https://github.com/pytorch/executorch/pull/24157) dla executora z batchingiem).
5. KV: pierścień dla chunked prefill ma `window_size + max_write_length - 1` wierszy zamiast dwóch okien ([#20341](https://github.com/pytorch/executorch/pull/20341)), a [#20560](https://github.com/pytorch/executorch/pull/20560) usunął drugą kopię KV cache przy jednej sesji (regresja z #20473).

**Efekt.**

- PR #23109, iPhone 16, gemma4-e2b int4, prompt 2392 znaki: „| stock | 1918 | 3102.9 MB | 3401 MB | killed by jetsam in prefill |” wobec „| this PR | 3 | 1.2 MB | 1379 MB | completes normally |” (kolumny: żywe sloty, MB w slotach, szczyt `phys_footprint`, wynik).
- PR #22932, iPhone 16, whisper-small int8: szczyt „1194.4” MB bez barier wobec „692.8” MB przy `eval_threshold_bytes 512 MB`; „1.72x lower peak, 2.9x lower execute-phase footprint, and 1.06x **faster** than the unbounded path”. macOS: „SmolLM2-135M | forward | 1196.5 -> 496.8 MB | 1.00x”. Wyniki „bit-identical”.
- PR #20342 (Gemma4-31B, eksport z kontekstem 4k): „by 10.54 GiB (13.16 GiB to 2.62 GiB)”; PR #20341: „from 13.84 GiB to 13.16 GiB”.
- PR #24157 (Muse Glimmer 30B 4-bit, M4 Max): „peak process footprint stays at 4.4 GB instead of growing to about 20 GB”.

**Koszty i ograniczenia.** Każda bariera to synchronizacja z GPU; bariera co 32 instrukcje (22 bariery w decode) „bought 50 MB on a method that peaks at 258 MB while costing 21% on device” (PR #22932). Sam limit cache buforów i samo zwalnianie slotów nie obniżyły szczytu whispera, bo tablice trzymał oczekujący graf. Bariery są domyślnie wyłączone i włącza się je osobno dla modelu.

**Jak przenieść do innych silników.** W runtime z leniwym albo całym naraz wykonywanym grafem szczyt pamięci to suma wszystkich żywych wyników pośrednich. Trzeba zwalniać wynik po ostatnim użyciu, wymuszać obliczenie po przekroczeniu budżetu bajtów i oddawać pamięć z cache alokatora, a szczyt mierzyć tym, co liczy system (`phys_footprint` na iOS).

**Przydatność dla unpolar.** Brak. unpolar nie używa MLX (MLX trzyma wagi jako pamięć wired). llama.cpp nie ma leniwego grafu: liczy węzły po kolei, a wyniki pośrednie dostają miejsca w jednym buforze obliczeń zaplanowanym według ostatniego użycia dla `n_ubatch` tokenów, czyli w pozycji „compute buffer 9,9 MB” ledgera. Interpretacja: z tej techniki do unpolar przenosi się tylko metoda pomiaru, ta sama co w PR #23109 (szczyt `phys_footprint` na iPhonie, jetsam jako granica), oraz ostrzeżenie, że cache alokatora, który nie oddaje pamięci systemowi, zawyża footprint.

### T43. Kwantyzowane kernele na GPU Apple: GGUF K-quants i W4A8

![T43: Kwantyzowane kernele na GPU Apple: GGUF K-quants i W4A8](pytorch--executorch/t43.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`9dac74d8c087`](https://github.com/pytorch/executorch/commit/9dac74d8c087d9d654b554036088aa1668478664) RMSNorm bez zbędnych rzutowań w grafie, [`a9d567417f6c`](https://github.com/pytorch/executorch/commit/a9d567417f6ca74fad95745826715558b521e391) wprowadzenie kerneli GGUF Q6_K, [`a6d812a082df`](https://github.com/pytorch/executorch/commit/a6d812a082df57898b8608f56c867140cc9da32c) przepakowanie Q5_K i Q6_K do formatu MLX przy eksporcie, [`69d9244cc639`](https://github.com/pytorch/executorch/commit/69d9244cc6395622083059a4c3ac13441ba82a64) target macOS 26.2 dla kerneli NAX, [`e50202ab9eb4`](https://github.com/pytorch/executorch/commit/e50202ab9eb45c03f18ade76ffb808205413f8a0) revert, [`ebd18cb352b8`](https://github.com/pytorch/executorch/commit/ebd18cb352b8966a6804cb1756dbed384f7a9dc2) ponowne wprowadzenie, [`306dcd14c26e`](https://github.com/pytorch/executorch/commit/306dcd14c26e9216dac2331a0832d3274c00058c) kernel `packed_int4_linear`, [`345701b969f0`](https://github.com/pytorch/executorch/commit/345701b969f0174ed3506e991fab47cc587817ff) INT8 × INT4 na M5 i FP16 na M2, [`25f771742c81`](https://github.com/pytorch/executorch/commit/25f771742c81a02ccac6548d537692cd9a8a8162) publiczny quantized matmul MLX dla prefillu, [`220c642427a7`](https://github.com/pytorch/executorch/commit/220c642427a70b361f9a37250f92988d3277ce1e) publiczny matmul dla 1–15 wierszy |
| PR | [#19732](https://github.com/pytorch/executorch/pull/19732), [#20004](https://github.com/pytorch/executorch/pull/20004), [#20827](https://github.com/pytorch/executorch/pull/20827), [#24803](https://github.com/pytorch/executorch/pull/24803), [#24868](https://github.com/pytorch/executorch/pull/24868), [#24936](https://github.com/pytorch/executorch/pull/24936), [#25998](https://github.com/pytorch/executorch/pull/25998), [#26035](https://github.com/pytorch/executorch/pull/26035), [#26151](https://github.com/pytorch/executorch/pull/26151), [#26183](https://github.com/pytorch/executorch/pull/26183) |
| unpolar | **brak**: kernele 4–6-bit na GPU Apple w delegacie MLX, a unpolar dopuszcza tylko Q8_0 i nie używa MLX; dla Q8_0 sztuczka z sumą aktywacji sprowadza się do zwykłego iloczynu int8 × int8, który ggml ma już na CPU |

**Problem.** Wagi 4–6-bit na GPU Apple trzeba albo rozpakować do BF16 przed mnożeniem (tak robił main przed [#26035](https://github.com/pytorch/executorch/pull/26035)), albo mnożyć w formacie skwantyzowanym. Checkpointy GGUF mają formaty K-quants, których MLX nie zna, a TorchAO 8da4w (aktywacje int8 per token, wagi int4 w grupach) zakłada przesunięcie (offset) w każdej grupie wag.

**Mechanizm.** Kod w HEAD: `backends/mlx/custom_kernel_ops/gguf/` i operatory packed INT4 w `backends/mlx/`.

1. GGUF ([#20004](https://github.com/pytorch/executorch/pull/20004)): kernele Metal czytają surowe bloki `block_q6_K`; mat-vec dla M = 1 przeniesiony z `kernel_mul_mv_q6_K_f32_impl` z llama.cpp, mat-mat dla M > 1, wybór w runtime przez `IfNode`. [#20827](https://github.com/pytorch/executorch/pull/20827) przepakowuje Q5_K i Q6_K przy eksporcie do formatu MLX, łącząc podbloki o tej samej skali w grupy do 128.
2. W4A8 (8da4w): aktywacje symetrycznie do INT8 per token, `s = fp16(max|x|/127)`; wagi to 4-bitowe kody `u` ze skalą `a[g]` i offsetem `o[g]` z checkpointu. [#25998](https://github.com/pytorch/executorch/pull/25998) dodał `packed_int4_linear` z trzema wariantami zależnie od liczby wierszy, a [#26032](https://github.com/pytorch/executorch/pull/26032) kwantyzuje aktywacje wewnątrz operatora.
3. Na M5 z NAX (jednostki macierzowe w GPU M5) ([#26035](https://github.com/pytorch/executorch/pull/26035)): `D = dot_int32(A[g], c[g])` dla `c = u - 8`, potem `t = fma(o[g], U[g], D + 8*U[g])` i `acc = fma(a[g], t, acc)`, gdzie `U[g]` to suma kodów aktywacji w grupie. [#26168](https://github.com/pytorch/executorch/pull/26168) zapisuje tę sumę jako INT16: „abs(sum(q)) <= 256 * 127 = 32512, so the store is exact”.
4. Na GPU bez NAX ([#26151](https://github.com/pytorch/executorch/pull/26151), [#26183](https://github.com/pytorch/executorch/pull/26183)) prefill od 16 wierszy, a potem także 1–15 wierszy, idzie przez publiczny quantized matmul MLX na `q / C`. Eksport wybiera potęgę dwójki `C` dla każdej projekcji tak, żeby iloczyn w FP16 się nie przepełnił, a wynik jest skalowany przez `C * s` w FP32.
5. NAX wymaga SDK macOS 26.2: [#24803](https://github.com/pytorch/executorch/pull/24803) ustawił ten target na sztywno i „broke 9 of the 31 `mlx.yml` jobs”, [#24868](https://github.com/pytorch/executorch/pull/24868) to cofnął, [#24936](https://github.com/pytorch/executorch/pull/24936) włącza go tylko przy obsługującym SDK i hoście.
6. Silnik ggml ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)) bierze ten sam checkpoint i przy ładowaniu zamienia symetryczne grupy int4 na bloki `GGML_TYPE_Q4_0` ([#23830](https://github.com/pytorch/executorch/pull/23830)).

**Efekt.**

- PR #26035, Muse-Glimmer-30B, prefill 2048 tokenów i decode z cache, tokeny/s: „M2 Ultra | 156.7 → 227.0 | 13.9 → 20.3”, „M5 Max | 603.8 → 925.3 | 31.6 → 32.1”; ΔNLL „+0.0065” (M2) i „−0.0012” (M5) na 5984 tokenach.
- PR #26151, M2 Ultra: „2,048-token prefill, tokens/s | 227.2 | 296.5”, ale „Peak process footprint during prefill was 4.74 GB, versus 3.72 GB on main”.
- PR #26169, M5 Max, prompt 128 tokenów: „1,145.7 → 1,449.1 | +26.5%”.
- PR #20595 (M4 Max): „Improves Q4K on Gemma4 from 17 tok/sec to 18 tok/sec on M4 Max. Still slower than using MLX's 4-bit kernels.”
- PR #19732 (Gemma 4 31B INT4, zmiana grafu, nie kernela): „Prefill: 22.06 -> 91.25 tok/s (4.1x)”, „AsTypeNode count: 1198 -> 5”.

**Koszty i ograniczenia.** Osobne kernele dla każdej generacji GPU (M2, M5) i każdego formatu. Ścieżka FP16 przez publiczny matmul podniosła szczyt footprintu w prefillu z 3,72 do 4,74 GB (PR #26151). Kernele NAX wymagają nowego SDK i systemu.

**Jak przenieść do innych silników.** Iloczyn aktywacji ze znakiem i wag bez znaku liczyć jako `sum(q*(u-8)) + 8*sum(q)`, z sumą `q` liczoną raz na token i grupę. Kernele GGUF przenieść z llama.cpp tak, żeby czytały bloki bez przepakowania, i osobno obsłużyć M = 1 i M > 1.

**Przydatność dla unpolar.** Brak. Wszystkie formaty mają 4–6 bitów, a unpolar dopuszcza tylko Q8_0 i nie używa MLX. Interpretacja: dla wag Q8_0 (symetrycznych, bez offsetu) poprawka `8*U[g]` znika i zostaje zwykły iloczyn int8 × int8 w blokach po 32, czyli `vec_dot` Q8_0 × Q8_0, który ggml ma na CPU; Metal ma własne kernele Q8_0. Lekcja z PR #19732 (zbędne rzutowania wokół RMSNorm kosztowały 4,1× w prefillu) dotyczy grafów eksportowanych z PyTorcha, a llama.cpp buduje graf `qwen35` ręcznie.

### T44. Vulkan: kafelkowany GEMM oraz linear 4-bit i int8

![T44: Vulkan: kafelkowany GEMM oraz linear 4-bit i int8](pytorch--executorch/t44.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`031459ff327d`](https://github.com/pytorch/executorch/commit/031459ff327d0a13ba2bb459c2be63e1dfb64161) nowy układ wag int4, [`2e8990d858bd`](https://github.com/pytorch/executorch/commit/2e8990d858bd8d7299c3210435004c98620fd9f3) szybszy GEMV: bloki 4×8 i redukcja drzewem, [`1882ea169425`](https://github.com/pytorch/executorch/commit/1882ea1694259fdcc82bd1cd500dd52d685c9944) rozszerzenie: aktywacje int8 × wagi 4-bit, [`187dc1d5f11b`](https://github.com/pytorch/executorch/commit/187dc1d5f11b4d2b029a44f6b14ee592f83443d9) GEMV int8 dla batch 1, [`89b938a73ea1`](https://github.com/pytorch/executorch/commit/89b938a73ea11a3b8e08a24d960d5ae42032f802) kafelkowany matmul fp zamiast starych shaderów, [`89284808fac9`](https://github.com/pytorch/executorch/commit/89284808fac92572c5a44703fc46ecfa0d453c18) GEMM W_4X8 i GEMV dobierany kształtem, [`8e4ec35a3efd`](https://github.com/pytorch/executorch/commit/8e4ec35a3efdf8e7ea635368c09a3d4e98a364af) węższy kafel na Mali, [`0f6ba971fe17`](https://github.com/pytorch/executorch/commit/0f6ba971fe17cf6ab52c179ad7f33034cfa72038) poprawka: iloczyny int8 tylko przy akceleracji |
| PR | [#9949](https://github.com/pytorch/executorch/pull/9949), [#12610](https://github.com/pytorch/executorch/pull/12610), [#14098](https://github.com/pytorch/executorch/pull/14098), [#17566](https://github.com/pytorch/executorch/pull/17566), [#18171](https://github.com/pytorch/executorch/pull/18171), [#20055](https://github.com/pytorch/executorch/pull/20055), [#22909](https://github.com/pytorch/executorch/pull/22909), [#24969](https://github.com/pytorch/executorch/pull/24969) |
| unpolar | **brak**: to shadery Vulkana dla GPU Adreno i Mali z wagami 4-bit; unpolar liczy prefill Q8_0 na CPU (iOS) albo w Metalu (Mac), a Vulkan dociera do Apple tylko przez MoltenVK |

**Problem.** W delegacie Vulkan (ET-VK) czas LLM to głównie mnożenia przez wagi. Decode (M = 1, jeden wiersz aktywacji) ogranicza odczyt wag, a prefill potrzebuje ponownego użycia wag w rejestrach.

**Mechanizm.**

1. fp32/fp16: [#18171](https://github.com/pytorch/executorch/pull/18171) zastąpił stare shadery jednym kafelkowanym `matmul.glsl`. Thread liczy kafel TILE_M × 4N, a TILE_M = 4, 2 albo 1 zależy od obsadzenia GPU (occupancy, czyli liczby wątków działających naraz). Stałe wagi dostają prepack w bloki 4OC × 4IC.
2. Wagi 4-bit: prepack na GPU przy ładowaniu do układu, który kernel czyta jednym ładowaniem (w HEAD „one `ivec4` covers a 4K x 8N block”). Decode to kooperacyjny GEMV: 64 wątki dzielą wymiar K, a sumy łączy redukcja drzewem w pamięci współdzielonej. Prefill to GEMM z kafelkiem w rejestrach.
3. W HEAD (`Q4gswLinear.cpp`) linear ma dwa węzły: GEMM, którego siatka „self-gates to {0,0,0} at M==1”, i GEMV, który wyłącza się przy M ≠ 1. Graf z dynamicznym kształtem przełącza się przy resize bez przebudowy, a „the weight is packed only once per linear”.
4. Int8: aktywacje są kwantyzowane na GPU i pakowane po cztery w int32, iloczyny liczy `dotPacked4x8AccSatEXT`. Od [#24969](https://github.com/pytorch/executorch/pull/24969) tylko wtedy, gdy `adapter->accelerates_signed_packed4x8_dot()`.

**Efekt.**

- PR #9949 (Adreno 740, Llama 3.2 1B): „10 tok/s, from 0.9 tok/s”.
- PR #12610 (Galaxy S24, Llama 3.2 1B): „Before: ~25 tok/s After: ~49 tok/s”.
- PR #18171 (Adreno 750, fp16): „Linear [4096,1024]x[256,1024]: 1.33x faster (texture)”.
- PR #20055 (S24, S25, Pixel 9 Pro XL): GEMV nc-coop „beats sg-GEMV on every LLM-decode shape by 3-56%”.
- PR #22909 (LFM2.5-Embedding-350M, 511 tokenów): „Mali-G76 (SM-G975F) | 24.26 s | 7.99 s (3.04x)”.
- Ścieżki int8 nie mają pomiarów end-to-end LLM.

**Koszty i ograniczenia.** Szeroki kafel zjada rejestry: „widening `linear_vec` from 4x4 to 4x8 costs 5.4x on a Mali-G76 and 1.12x on an Adreno 840”. Na Xclipse 940 emulowany iloczyn int8 „gives wrong results”, stąd [#24969](https://github.com/pytorch/executorch/pull/24969). Progi kafli różnią się dla Adreno i Mali.

**Jak przenieść do innych silników.** Jeden układ wag dla GEMM i GEMV, bez drugiej kopii. Wybór kernela przez pustą siatkę dispatch zamiast przebudowy grafu. Szybką ścieżkę włączać po właściwości „accelerated”, nie po bicie funkcji.

**Przydatność dla unpolar.** Brak. To kernele GLSL dla Vulkana strojone pod Adreno i Mali, a unpolar liczy na CPU (iOS, `GGML_METAL=OFF`) i natywnym Metalem (Mac). Ścieżka 4-bit łamie też regułę Q8_0. Odpowiedniki na CPU: [T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8) i [T3](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2).

### T45. Vulkan: SDPA dla decode i prefill

![T45: Vulkan: SDPA dla decode i prefill](pytorch--executorch/t45.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`0b8d99f99e91`](https://github.com/pytorch/executorch/commit/0b8d99f99e91a348c4bc6a7e9cf94153f81adaf0) wprowadzenie shadera flash attention, [`1487792766e4`](https://github.com/pytorch/executorch/commit/1487792766e4549acfa6b9607341935715ee4573) zastąpienie: SDPA w trzech dispatchach, [`d36157379728`](https://github.com/pytorch/executorch/commit/d3615737972861ddbce6a0ff69060ed5531f0009) fuzja update_cache i SDPA przy eksporcie, [`bd7991f4f505`](https://github.com/pytorch/executorch/commit/bd7991f4f505e30827d9d8d103525dc75b51fc39) GQA: V czytane raz na grupę, [`266e0dc4556d`](https://github.com/pytorch/executorch/commit/266e0dc4556d884cb8548455ff9d8908720e9859) kafel head_dim tylko na Adreno, [`8f64beb788cf`](https://github.com/pytorch/executorch/commit/8f64beb788cfc35482c5e435d727f41235e7e21b) redukcje GQA wspólnie dla głów, [`831918d23472`](https://github.com/pytorch/executorch/commit/831918d23472d33185fe4e1f2159ee022d6799ce) QKᵀ i softmax w jednym dispatchu przy krótkim kontekście |
| PR | [#12654](https://github.com/pytorch/executorch/pull/12654), [#14139](https://github.com/pytorch/executorch/pull/14139), [#15645](https://github.com/pytorch/executorch/pull/15645), [#21063](https://github.com/pytorch/executorch/pull/21063), [#21064](https://github.com/pytorch/executorch/pull/21064), [#23003](https://github.com/pytorch/executorch/pull/23003), [#22941](https://github.com/pytorch/executorch/pull/22941) |
| unpolar | **brak**: shadery Vulkana, głównie dla decode; unpolar nic nie generuje, a attention 6 warstw liczy na CPU (iOS) albo w Metalu (Mac) |

**Problem.** Wyeksportowane SDPA (scaled dot-product attention) było łańcuchem osobnych op (cięcia, `repeat_interleave`, transpozycje), każda jako dispatch. W decode jeden wiersz Q czyta cały KV cache, a przy GQA (grouped-query attention, kilka głów Q dzieli jedną głowę K/V) każda głowa Q czytała V osobno.

**Mechanizm.**

1. [#12654](https://github.com/pytorch/executorch/pull/12654) dodał shader flash attention („not fully optimized, but is functional”). Dwa miesiące później [#14139](https://github.com/pytorch/executorch/pull/14139) usunął go razem z `kv_cache_update.glsl` i rozbił SDPA na trzy dispatche: QKᵀ ze skalą i maską, softmax, mnożenie przez V. Każdy ma wariant tiled (prefill) i coop (decode). Skala i maska w QKᵀ „allows for the computation of elements within the mask region to be skipped”.
2. [#15645](https://github.com/pytorch/executorch/pull/15645): pass eksportu łączy `update_cache` i `custom_sdpa` w `sdpa_with_kv_cache` ([T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu), [T35](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa)).
3. GQA w decode ([#21063](https://github.com/pytorch/executorch/pull/21063)): „assigns ONE workgroup per (d4, kv_h): it loads each V texel once and reuses it across all G query heads in the group ... cuts V-cache traffic ~Gx”, dla G ≤ 8. [#23003](https://github.com/pytorch/executorch/pull/23003) redukuje wszystkie głowy na każdym poziomie drzewa naraz, „cutting the number of barriers from `7 * group_size` to 7”.
4. [#22941](https://github.com/pytorch/executorch/pull/22941): w decode jedna work group na `(s, q_h)` liczy QKᵀ całego wiersza kontekstu w pamięci współdzielonej i od razu softmax. Eksport z dynamicznym kształtem zna tylko górną granicę, więc „all three nodes are built and each global work group picker collapses to zero for the path it is not serving”. Predykat `use_fused_qk_softmax()` sprawdza kontekst przy każdym tokenie (próg 256). W HEAD obejmuje tylko head_dim ≤ 64 (`kFusedSoftmaxMaxHeadDim`), bo „on Adreno 840 it was slower for D128 and D256 at every context length”.

**Efekt.**

- PR #14139 (Llama 3.2 3B, ok. 250 tokenów, urządzenie niepodane): „decode latency increases from ~15 tok/s to ~21.5 tok/s”.
- PR #22941 (Qwen3-0.6B, Adreno 840, mediany): osobna para „1668” dispatchy na token, „90.9” tok/s przy prompcie 16 tokenów i „69.4” przy 400; wersja połączona „1640”, „97.1” i „67.5”. Pomiary sprzed bramki head_dim (Qwen3-0.6B ma D128).
- PR #23003 (M1 Pro, MoltenVK, Qwen3-0.6B): „41 | 19.10 ms/token | 18.30 ms/token | +4.62%”, „768 | 20.38 ms/token | 18.83 ms/token | +8.13%”; prefill bez zmian („104/105 ms and 640/639 ms”).

**Koszty i ograniczenia.** Połączony QKᵀ + softmax oddaje równoległość po kontekście, więc wygrywa tylko przy krótkim kontekście („crossover measured at roughly 220 tokens on Adreno 840”). Prefill zapisuje pełną macierz wag attention (Hq × S × kontekst) do pamięci globalnej. Kafel head_dim ([#21064](https://github.com/pytorch/executorch/pull/21064)) wygrywa na Adreno, a na Mali jest „a regression”.

**Jak przenieść do innych silników.** Jedna work group na głowę K/V obsługująca wszystkie jej głowy Q. Warianty kernela zbudowane z góry, a nieużywany dostaje pustą siatkę, wybieraną predykatem na żywej długości kontekstu.

**Przydatność dla unpolar.** Brak. To shadery Vulkana, a większość zmian dotyczy decode, którego unpolar nie wykonuje. Attention ma tylko 6 z 24 warstw `qwen35` i liczy się na CPU (iOS) albo w Metalu (Mac). Pomijanie zamaskowanego obszaru w prefillu ma odpowiednik na CPU w [T22](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu) i [T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa).

### T46. Vulkan: cooperative matrix, strojenie shaderów pod GPU i fp16

![T46: Vulkan: cooperative matrix, strojenie shaderów pod GPU i fp16](pytorch--executorch/t46.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`35c1f522b247`](https://github.com/pytorch/executorch/commit/35c1f522b2476b6f7f000d5dcfc7063db1e5ac34) wprowadzenie wariantów fp16 i flagi `force_fp16`, [`dbd7d7f74b4b`](https://github.com/pytorch/executorch/commit/dbd7d7f74b4bde7224acf461c4eea9915b201359) poprawka: RMSNorm z akumulacją fp32, [`40f4fa756cf1`](https://github.com/pytorch/executorch/commit/40f4fa756cf19f32756838621a065b61f830f80c) linear i matmul na `VK_KHR_cooperative_matrix`, [`3a9230de32fd`](https://github.com/pytorch/executorch/commit/3a9230de32fdd077d3f7b19d842226839d1f9662) mediump dla Mali, [`3faa2e4d0771`](https://github.com/pytorch/executorch/commit/3faa2e4d077123181529472a75a9e82d8cbf2542) liczba wątków redukcji rośnie z jej długością, [`2f964f818d2b`](https://github.com/pytorch/executorch/commit/2f964f818d2bbce9a3cebb3cf90bfe3a240741ea) softmax z redukcją drzewem, [`983f363c4f41`](https://github.com/pytorch/executorch/commit/983f363c4f41f12f9b2159884553e886f7e2b762) work group najpierw wzdłuż X, [`56e149576264`](https://github.com/pytorch/executorch/commit/56e1495762646606b3a699e437e8214b2e7664fb) Winograd F(4×4, 3×3), [`684028532783`](https://github.com/pytorch/executorch/commit/68402853278399c8930f5199ccfcb4b4f2c3833f) kernele coopmat dla rodzin GPU |
| PR | [#14245](https://github.com/pytorch/executorch/pull/14245), [#18772](https://github.com/pytorch/executorch/pull/18772), [#19009](https://github.com/pytorch/executorch/pull/19009), [#19287](https://github.com/pytorch/executorch/pull/19287), [#22348](https://github.com/pytorch/executorch/pull/22348), [#22349](https://github.com/pytorch/executorch/pull/22349), [#24694](https://github.com/pytorch/executorch/pull/24694), [#24999](https://github.com/pytorch/executorch/pull/24999), [#24000](https://github.com/pytorch/executorch/pull/24000) |
| unpolar | **brak**: strojenie shaderów Vulkana pod Adreno, Mali, Intel i NVIDIA; unpolar liczy na CPU (iOS) i natywnym Metalem (Mac) |

**Problem.** Ten sam shader GLSL działa na Adreno, Mali, Xclipse, Intelu, NVIDII i na Apple przez MoltenVK. Najszybszy wariant zależy od liczby rejestrów, szerokości subgroup, obecności jednostek macierzowych i tego, czy kompilator respektuje deklarowaną precyzję.

**Mechanizm.**

1. Cooperative matrix (instrukcje MMA na jednostkach macierzowych GPU, jak tensor cores): [#19009](https://github.com/pytorch/executorch/pull/19009) liczy „fp16×fp16→fp32 cooperative-matrix MMA on 16×16×16 tiles; 64×64 output tile per 512-thread workgroup”, gdy urządzenie ma `VK_KHR_cooperative_matrix`, a wyjście jest w buforze. [#24000](https://github.com/pytorch/executorch/pull/24000) wybiera kernel z tabeli rodzin, kluczowanej „by four things, never by device name: vendor ID, driver ID, the cooperative-matrix shapes it reports and the subgroup sizes it supports”. Kształt bez pasującego wiersza wraca do starego kernela. Na NVIDII przy K > 8192 akumulacja jest w fp32, bo „the fp16-accumulate kernel exceeds tolerance at K = 14336”.
2. Kształt work group: [#24694](https://github.com/pytorch/executorch/pull/24694) zmienił domyślne `{4, 4, 4}` na wypełnianie najpierw osi X (do 64 wywołań), bo `{4, 4, 4}` „makes a work group span four depth slices of a texture3d tensor”, a każdy plaster to osobna powierzchnia 2D. Permute i im2col zostały przy starym kształcie.
3. Redukcje: [#22348](https://github.com/pytorch/executorch/pull/22348) skaluje liczbę wątków z długością redukcji (`MAX_NTHREADS` 16 → 256). W softmaksie ([#22349](https://github.com/pytorch/executorch/pull/22349)) końcowe łączenie „was a serial walk of all `NWORKERS` shared entries executed by every thread” i zostało zastąpione drzewem.
4. fp16: `force_fp16` ([#14245](https://github.com/pytorch/executorch/pull/14245)) trzyma aktywacje i wagi w fp16. [#19287](https://github.com/pytorch/executorch/pull/19287): „The highp default in gen_vulkan_spv.py blocks Mali GPUs from using FP16 ALU because Mali respects the highp precision contract literally”, więc warianty half deklarują mediump. [#18772](https://github.com/pytorch/executorch/pull/18772): RMSNorm akumuluje w fp32, „preventing fp16 overflow when residual stream values exceed sqrt(65504) ≈ 256”.

**Efekt.**

- PR #24000 (prefill Llama 3.2 1B, prompt 512 tokenów, tok/s, 4w | 8da4w): „Arc B580 | 10667 vs 3066 (3.5x) | 13474 vs 6737 (2.0x)”, „RTX 4070 Ti SUPER | 21333 vs 6649 (3.2x) | 32000 vs 7420 (4.3x)”.
- PR #24694 (Galaxy S24): dodawanie fp16 tensora 256 × 189 × 252 „ran at 13 GB/s with `{4, 4, 4}` and 48 GB/s with `{64, 1, 1}`. Mali-G715 gains about 20%”.
- PR #22348 (MediaPipe selfie segmentation, Adreno 840): model „2.306 -> 1.625 ms (-28.5%)”.
- PR #22349 (all-MiniLM-L6-v2, Adreno 840): „baseline | 18.30 ms” → „+ tree aggregation | 15.53 ms (-15.1%)”.

**Koszty i ograniczenia.** Każda heurystyka ma zmierzonych przegranych: przy osi X „permute up to 3.3x slower, q8csw im2col up to 1.5x slower”. Cooperative matrix działa w praktyce na desktopowych GPU, a „The Xe2 rows have no GitHub CI coverage”. Mediump to „a partial fix” bez pomiaru: wcześniej „Mali-G715 was running half-precision shaders at FP32 throughput”.

**Jak przenieść do innych silników.** Wybór kernela po zgłaszanych możliwościach (producent, sterownik, kształty MMA, subgroup), nie po nazwie urządzenia. Liczba wątków redukcji zależna od długości wiersza i łączenie drzewem. Akumulacja fp32 dla sumy kwadratów w kernelach fp16.

**Przydatność dla unpolar.** Brak. To strojenie shaderów Vulkana, a unpolar liczy na CPU (iOS) i natywnym Metalem (Mac). Interpretacja: Apple przez MoltenVK nie udostępnia `VK_KHR_cooperative_matrix`, więc ścieżka coopmat nie ruszyłaby nawet na Macu. Ryzyko przepełnienia fp16 w RMSNorm nie dotyczy ścieżki CPU unpolar, bo aktywacje są tam w F32.

### T47. Vulkan: narzut hosta, pamięć przy ładowaniu i pipeline cache

![T47: Vulkan: narzut hosta, pamięć przy ładowaniu i pipeline cache](pytorch--executorch/t47.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`35508249e754`](https://github.com/pytorch/executorch/commit/35508249e75489fe3a4743e327723376c94a7487) wszystkie pipeline'y jednym wywołaniem, [`ac53c113626a`](https://github.com/pytorch/executorch/commit/ac53c113626a90f3b80fb610fb98de113e7cd376) prepack wysyłany porcjami, [`6eb7b9c4f371`](https://github.com/pytorch/executorch/commit/6eb7b9c4f3718007bba27a92236ad5077076ab9e) execute w wielu command bufferach, [`3254ddf46ed3`](https://github.com/pytorch/executorch/commit/3254ddf46ed3fcd00538392b9bf337157c212d2c) ponowne nagranie tylko po zmianie, [`85e5b6eaace8`](https://github.com/pytorch/executorch/commit/85e5b6eaace89de0d0e3203c5eae6e98bb89834d) leniwa alokacja wag i aktywacji, [`71347087ec03`](https://github.com/pytorch/executorch/commit/71347087ec0341f2a562ac78ca00894b32cec75b) poprawka: staging w pamięci HOST_CACHED, [`93821caa3acc`](https://github.com/pytorch/executorch/commit/93821caa3accca2b05fee1de44bfad75623e864b) jedna kopia wag embeddingu i LM head, [`89e641657bbe`](https://github.com/pytorch/executorch/commit/89e641657bbe8d3d517cab2fae57015adf4914d4) próg oszczędzania pamięci 500 MB → 10 MB, [`85d45414d9ea`](https://github.com/pytorch/executorch/commit/85d45414d9ea32e85910cb6cb8a2e79b91273aca) usunięcie warmupu po kompilacji |
| PR | [#11381](https://github.com/pytorch/executorch/pull/11381), [#12533](https://github.com/pytorch/executorch/pull/12533), [#13118](https://github.com/pytorch/executorch/pull/13118), [#13379](https://github.com/pytorch/executorch/pull/13379), [#13501](https://github.com/pytorch/executorch/pull/13501), [#18299](https://github.com/pytorch/executorch/pull/18299), [#18360](https://github.com/pytorch/executorch/pull/18360), [#18816](https://github.com/pytorch/executorch/pull/18816), [#24864](https://github.com/pytorch/executorch/pull/24864) |
| unpolar | **brak**: rozwiązuje koszty delegata GPU (staging, kopia na GPU, nagrywanie command bufferów); unpolar na iOS czyta zmapowane wagi na CPU bez kopii, a Metal w b12110 opakowuje zmapowaną pamięć bez kopiowania |

**Problem.** Delegat GPU płaci poza kernelami trzy koszty. CPU nagrywa command buffery (listy poleceń dla GPU), przy kształtach dynamicznych przy każdym wywołaniu. Przy ładowaniu każda stała istnieje w trzech kopiach: dane źródłowe, staging buffer (bufor pośredni widoczny dla CPU i GPU) i bufor GPU, a na telefonie wszystkie liczą się do jednego RAM-u. Do tego kompilacja pipeline'ów (shaderów).

**Mechanizm.**

1. Nagrywanie: metadane dispatchu idą w push constants. W HEAD `ComputeGraph::execute()` przy pierwszym wywołaniu nagrywa węzły i po 64 (`execute_initial_threshold_node_count`), a potem co 128 węzłach wysyła bieżący command buffer bez czekania, „so GPU work is issues while CPU is still working on issuing new work” ([#13118](https://github.com/pytorch/executorch/pull/13118)). Kolejne wywołania tylko ponownie wysyłają nagraną listę. [#13379](https://github.com/pytorch/executorch/pull/13379): ponowne nagranie jest potrzebne tylko wtedy, gdy zmieniły się push constants albo parametry dispatchu; rozmiary w buforach uniform są aktualizowane w miejscu.
2. Pamięć przy ładowaniu: [#13501](https://github.com/pytorch/executorch/pull/13501) przydziela pamięć GPU wagi tuż przed jej prepackiem, a aktywacje dopiero po wszystkich prepackach. Szczyt spada z `M = 2W + A + w` do `M = W + A` (W: wszystkie wagi, w: jedna waga, A: aktywacje). [#12533](https://github.com/pytorch/executorch/pull/12533) wysyła prepack porcjami (w HEAD 10 MB), a od [#18816](https://github.com/pytorch/executorch/pull/18816) przy stałych powyżej 10 MB każda porcja czeka na GPU i zwalnia staging (`flush()`). [#18360](https://github.com/pytorch/executorch/pull/18360) pakuje związane wagi embeddingu i LM head jednakowo, więc deduplikacja SHA256 w `NamedDataStore` zostawia jedną kopię.
3. Aktywacje dzielą pamięć według planu z EXIR ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)). [#18299](https://github.com/pytorch/executorch/pull/18299): staging dla wyjść musi być w pamięci HOST_CACHED, a `test_host_cached_available()` „only checked `memoryTypes[0]`”.
4. Pipeline'y: [#11381](https://github.com/pytorch/executorch/pull/11381) tworzy wszystkie pipeline'y grafu jednym `vkCreateComputePipelines`, bez duplikatów, a `VkPipelineCache` można zapisać w `cache_data_path`. [#24864](https://github.com/pytorch/executorch/pull/24864) usunął warmup, więc teraz „the first `execute()` records the command buffers”.

**Efekt.**

- PR #12533 (Galaxy S24): koniec gaśnięcia ekranu i „model load time for Llama models (from 9s to 3s)”.
- PR #13501 (Llama 3.2 1B, S24): VMA po przygotowaniu grafu „2326432 KB (VMA)” bez zmiany i „17920 KB (VMA)” z nią; pełne VMA pojawia się dopiero po prepacku, gdy VmRSS spadł do „1372376 KB”.
- PR #18816 (SceneX V9 FP16, 42 MB wag, Adreno 750): „transient VMA peak during prepack from 89.6 MB to 57.3 MB (-36%) at a cost of ~15 ms additional load latency (+4.4%)”.
- PR #18360 (Llama 3.2 1B): „enabling dedup and saving ~125 MB”.
- PR #18299 (EdgeTAM fp16): „Pixel 8 Pro COPY_OUTPUTS: 40ms -> 6.3ms (-84%)”, „Pixel 9 Pro XL Method::execute: 445ms -> 411ms (-7.6%)”.
- Command buffery, push constants, bramka ponownego nagrania i pipeline cache nie mają pomiarów czasu.

**Koszty i ograniczenia.** Czekanie po każdej porcji wydłuża ładowanie. Zmiana danych w push constants wymusza pełne nagranie. Pliki pipeline cache zależą od wersji sterownika.

**Jak przenieść do innych silników.** Pamięć urządzenia przydzielać per tensor w chwili jego wgrania, a aktywacje po wagach, żeby źródło, staging i kopia całego modelu nie istniały naraz. Nagrać raz i odtwarzać, a wartości zależne od kształtu trzymać w buforach aktualizowanych w miejscu.

**Przydatność dla unpolar.** Brak. Na iOS unpolar liczy na CPU na zmapowanych wagach, bez stagingu i bez kopii na urządzeniu. Na Macu Metal w b12110 opakowuje zmapowaną pamięć przez `newBufferWithBytesNoCopy` (`ggml-metal-device.m`), więc problem trzech kopii nie powstaje. Związane wagi też są już jedną kopią: `src/models/qwen35.cpp` w b12110 bierze `token_embd` jako `output` (`TENSOR_DUPLICATED`), gdy GGUF nie ma `output.weight`.

### T48. WebGPU i Wasm: kernele WGSL i limity pamięci przeglądarki

![T48: WebGPU i Wasm: kernele WGSL i limity pamięci przeglądarki](pytorch--executorch/t48.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`173c9e290502`](https://github.com/pytorch/executorch/commit/173c9e290502565da54cc7638aaa73107152460a) wprowadzenie runtime WebGPU na formacie Vulkana, [`fe2e07ba59ed`](https://github.com/pytorch/executorch/commit/fe2e07ba59edcfd8fc847450a53a5f5719808c61) linear 4-bit w WGSL, [`80b6c3414088`](https://github.com/pytorch/executorch/commit/80b6c34140882c58a755eef90c02d0feb00142b5) GEMM z kafelkiem w rejestrach i GEMV kooperacyjny, [`a0a730adffed`](https://github.com/pytorch/executorch/commit/a0a730adffedebfca02f9c3bb095ad60ef41c94f) SDPA z kafelkami i pomijaniem zamaskowanych kafli, [`821b5a92047f`](https://github.com/pytorch/executorch/commit/821b5a92047fab67ccf638a2be7cc3fd48808810) FlashDecoding z podziałem KV, [`5b001f4dd8f6`](https://github.com/pytorch/executorch/commit/5b001f4dd8f61ebc89a96a1ffac0fafa9d1add6a) GEMV „bicol”, [`55debb5f7e53`](https://github.com/pytorch/executorch/commit/55debb5f7e53c3994083853580181d4889549b91) GEMM na pamięci współdzielonej, [`582877834bb2`](https://github.com/pytorch/executorch/commit/582877834bb2a060bdb1d980405302b4bb5f90bb) fuzja projekcji QKV w prefillu, [`3fe5cbebbdff`](https://github.com/pytorch/executorch/commit/3fe5cbebbdffa43ad41e675ac2ac38dedf80ee49) backend WebGPU w buildzie Wasm, [`b03201273c83`](https://github.com/pytorch/executorch/commit/b03201273c83f277d7389629396d6794e4055ea0) ostrzeżenie o pamięci na telefonach, [`98dec97f477d`](https://github.com/pytorch/executorch/commit/98dec97f477d8c5be7fbcd1bd164321aa202a319) dławienie uploadu stałych i jeden compute pass, [`240c5e7ab63f`](https://github.com/pytorch/executorch/commit/240c5e7ab63f910f232b7c27f9164d274d1c6894) rozszerzenie: GEMV na subgroup i fuzje |
| PR | [#18808](https://github.com/pytorch/executorch/pull/18808), [#20226](https://github.com/pytorch/executorch/pull/20226), [#20500](https://github.com/pytorch/executorch/pull/20500), [#20507](https://github.com/pytorch/executorch/pull/20507), [#20586](https://github.com/pytorch/executorch/pull/20586), [#20665](https://github.com/pytorch/executorch/pull/20665), [#20672](https://github.com/pytorch/executorch/pull/20672), [#21107](https://github.com/pytorch/executorch/pull/21107), [#23938](https://github.com/pytorch/executorch/pull/23938), [#24030](https://github.com/pytorch/executorch/pull/24030), [#26029](https://github.com/pytorch/executorch/pull/26029), [#26114](https://github.com/pytorch/executorch/pull/26114) |
| unpolar | **brak**: inferencja przez WebGPU/Wasm w rozszerzeniu jest odrzucona dla R1, a ExecuTorch o Safari na iOS podaje tylko to, że system zamyka kartę z braku pamięci |

**Problem.** Model z ExecuTorch ma działać w przeglądarce na GPU. WebGPU nie ma tekstur 3D do zapisu, kernele WGSL trzeba napisać od nowa, a przeglądarka ma własne limity pamięci i kopiuje dane między procesem strony a procesem GPU.

**Mechanizm.**

1. Runtime ([#18808](https://github.com/pytorch/executorch/pull/18808)) czyta ten sam FlatBuffer co delegat Vulkan i trzyma wszystkie tensory w buforach. Fuzje z eksportu Vulkana obowiązują też tu ([T35](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa)). Natywnie działa na Dawn, w przeglądarce przez Emscripten. [#23938](https://github.com/pytorch/executorch/pull/23938) dołącza go do Wasm „behind EXECUTORCH_BUILD_WASM_WEBGPU (off by default)”, z Asyncify i stertą do 4 GB.
2. Linear 4-bit (`QuantizedLinear.cpp`) wybiera kernel po kształcie w czasie wykonania: „M==1 -> bicol GEMV; M>1 -> shmem GEMM (large K/N) else tiled GEMM” (progi `kQ4gswShmemMinDim = 4096u`, `kQ4gswShmemNMinDim = 2048u`). Bicol: 64 wątki dzielą K, a work group liczy dwie kolumny wyjścia, więc wejście czyta raz dla obu. GEMM na pamięci współdzielonej ładuje do niej blok wejścia i raz dekwantyzowany blok wag (kafel 32 × 32). [#21107](https://github.com/pytorch/executorch/pull/21107) liczy projekcje Q, K i V jednym dispatchem.
3. Attention: [#20507](https://github.com/pytorch/executorch/pull/20507) „Skip fully-masked causal tiles; mirrors Vulkan attn_weights_tiled.glsl” ([T45](#t45-vulkan-sdpa-dla-decode-i-prefill)). Decode używa FlashDecoding ([#20586](https://github.com/pytorch/executorch/pull/20586)): KV dzielone po 64 pozycje, częściowe wyniki łączy drugi przebieg.
4. Pamięć przeglądarki: [#26029](https://github.com/pytorch/executorch/pull/26029) czeka na kolejkę co 64 MB uploadu stałych, bo „an unthrottled 1 GB upload holds a second copy of the weights in the renderer”, i wrzuca dispatche do jednego compute pass. [#24030](https://github.com/pytorch/executorch/pull/24030) szacuje szczyt jako „twice the download, plus the KV cache” i na telefonie pyta użytkownika powyżej 400 MB.

**Efekt.**

- README z PR #21385 (Apple M4 Pro, Chrome Canary, Llama 3.2 1B 4-bit, mediany, kontekst | prefill | decode): „128 | 1,881.5 tokens/s | 188.3 tokens/s”, „1,024 | 2,209.7 tokens/s | 167.2 tokens/s”, „8,192 | 1,164.2 tokens/s | 96.2 tokens/s”.
- Tytuły PR #20672 i #20665: „(+150–303% large-K/N)” dla prefillu i „(conservative -15..-35% decode latency)”.
- PR #26114: „on an Apple M-series Mac, decode goes from 69 to 90 tok/s”.
- PR #24030 (iPhone, Safari): „iOS kills the tab for memory, so the page gets no error it could show”; sam KV cache fp32 na 8,960 tokenów to „Qwen 3 0.6B: 2.06 GB”.
- Żaden commit nie mierzy szybkości w Safari na iOS.

**Koszty i ograniczenia.** Tensory dynamiczne mają rozmiar górnej granicy kształtu. Ostrzeżenie z #24030 to „a guardrail, not a fix”. Fuzja QKV psuła pierwszą odpowiedź Llama 3.2 1B na GPU z `shader-f16`, więc [`cf8d91e6ba58`](https://github.com/pytorch/executorch/commit/cf8d91e6ba5848e9127a236806666d9fe10b1e2b) (#24014) podmienił model w playground. PR #26114 zostawia „normgemv and small-M off by default on Apple GPUs”.

**Jak przenieść do innych silników.** Wybór GEMV, GEMM z kafelkiem albo GEMM na pamięci współdzielonej po M, K i N. W przeglądarce: upload wag porcjami z czekaniem na kolejkę i KV cache dopasowany do faktycznego kontekstu.

**Przydatność dla unpolar.** Brak. Inferencja przez JavaScript, WebGPU albo Wasm w rozszerzeniu jest odrzucona dla R1 i wraca tylko z pomiarem na iPhonie podłogowym. ExecuTorch takiego pomiaru nie ma: o iOS mówi jedynie, że Safari zamyka kartę z modelem czatu z braku pamięci. Kernele są 4-bit, co łamie regułę Q8_0, a na iOS unpolar nie używa GPU. Liczby z M4 Pro dotyczą Maca, gdzie unpolar ma natywny Metal.

### T49. Delegaty NPU i DSP: QNN, MediaTek, Ethos-U, Samsung, NXP, OpenVINO i Cadence

![T49: Delegaty NPU i DSP: QNN, MediaTek, Ethos-U, Samsung, NXP, OpenVINO i Cadence](pytorch--executorch/t49.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`ef97148455ab`](https://github.com/pytorch/executorch/commit/ef97148455abcd384fd7989c2828b7a05e1e7ff4) delegat QNN, [`78197a308ab5`](https://github.com/pytorch/executorch/commit/78197a308ab539a8e75cb1697740dc12d95bf07a) runtime Ethos-U, [`1cb97e0750da`](https://github.com/pytorch/executorch/commit/1cb97e0750da1b05e45bab3f274e62be82728a9f) MediaTek, [`ce74f8e28076`](https://github.com/pytorch/executorch/commit/ce74f8e28076517e00f2940bd57ed96e3f1b2f22) OpenVINO, [`0a30c42178a3`](https://github.com/pytorch/executorch/commit/0a30c42178a3106021ff644cb539779f76319153) NXP Neutron, [`823dea1dfa76`](https://github.com/pytorch/executorch/commit/823dea1dfa76a4aff97421dabdc45cb040f03cf7) Samsung Exynos, [`ad434a39ea82`](https://github.com/pytorch/executorch/commit/ad434a39ea82238306d0addd02280aab2486900c) kernel HiFi dla wag 4- i 6-bit, [`0eba76c3a844`](https://github.com/pytorch/executorch/commit/0eba76c3a844c3818a890eb9fdea5c6bbced3bf6) poprawka pętli, [`b963cb9a0f93`](https://github.com/pytorch/executorch/commit/b963cb9a0f93ae3b591d0c06cc7120d3bac04c0d) fuzja 4-bit na HiFi4, [`d5e836266332`](https://github.com/pytorch/executorch/commit/d5e8362663328b548475e7564cb82f9c15713348) ESP-NN |
| PR | [#490](https://github.com/pytorch/executorch/pull/490), [#659](https://github.com/pytorch/executorch/pull/659), [#3571](https://github.com/pytorch/executorch/pull/3571), [#8573](https://github.com/pytorch/executorch/pull/8573), [#10196](https://github.com/pytorch/executorch/pull/10196), [#13677](https://github.com/pytorch/executorch/pull/13677), [#23501](https://github.com/pytorch/executorch/pull/23501), [#23867](https://github.com/pytorch/executorch/pull/23867), [#23910](https://github.com/pytorch/executorch/pull/23910), [#23956](https://github.com/pytorch/executorch/pull/23956) |
| unpolar | **brak**: żaden delegat nie celuje w sprzęt Apple, NPU są w unpolar wykluczone, a kernele Cadence liczą wagi 4- i 6-bit, których reguła Q8_0 zabrania |

**Problem.** NPU i DSP w telefonach z Androidem i układach wbudowanych liczą int8 dużo taniej niż CPU, ale każdy dostawca ma własny kompilator, format i runtime.

**Mechanizm.**

1. Wszystkie delegaty realizują ten sam kontrakt EXIR. Kwantyzator PT2E oznacza wzorce, partitioner (pass wybierający fragmenty grafu dla backendu) taguje regiony int8 i int16, a `preprocess()` serializuje je do formatu dostawcy: context binary QNN, strumień poleceń Vela, flatbuffer TOSA, mikrokod Neutron, model ENN. Resztę grafu liczą kernele CPU. ESP-NN ([#23956](https://github.com/pytorch/executorch/pull/23956)): partitioner „delegates int8 regions and leaves the rest of the graph for the portable kernels”.
2. Na DSP Cadence ExecuTorch zastępuje kernele portable bibliotekami dostawcy (NNLib `xa_nn_*`). `quantized_fully_connected_packed` ([#23501](https://github.com/pytorch/executorch/pull/23501)) trzyma wagi 4- i 6-bit jako kody offset-binary `u = w + offset`, a poprawkę `offset * sum(x)` dolicza raz do biasu, więc rozpakowanie to samo maskowanie. [#23910](https://github.com/pytorch/executorch/pull/23910) dodaje ścieżkę fused 4-bit na HiFi4: `(x - zp)` poszerzone do int16 raz na wektor, młodsze półbajty to kolumny `k`, starsze `k + in_dim/2`, cztery wiersze naraz, wynik bit w bit jak z nnlib.

**Efekt.**

- PR #23956: „MobileNetV2 lowers to 1 partition with 101 delegated operators and none left on the CPU.”
- PR #23501: bez nowego kernela „HiFi uses the generic scalar kernel, which is about 55x slower”.
- PR #23867 (RT600 HiFi4), po zmianie liczników pętli na 32-bit: „11 cycles per 32 weights for 6-bit (was 23) and 5 for 4-bit (was 17 […])”, a w warstwach FC modelu „40% fewer cycles at 6 bits and 51% fewer at 4 bits”.
- PR #23910: „The compiled loop does 32 weights in 7 cycles […]; the unpack plus nnlib multiply took 11.”
- Bring-upy delegatów nie podają pomiarów szybkości.

**Koszty i ograniczenia.** Każda ścieżka wymaga SDK dostawcy. Każde przejście między delegatem a CPU kosztuje Q/DQ i kopię ([T51](#t51-kwantyzacja-statyczna-dla-npu-qdq-granice-int8-lut-aktywacji-i-ptq-z-danymi), [T52](#t52-pamięć-delegatów-npu-scratch-planowany-aot-i-zero-copy-na-granicach)). Ścieżka fused działa tylko na HiFi4 i tylko dla 4-bit.

**Jak przenieść do innych silników.** Do GEMV z wagami 4-bit na NEON pasują trzy triki Cadence: poprawka zera przez `sum(x)` zamiast odejmowania przy każdym elemencie, układ półbajtów `k` i `k + n/2` oraz aktywacja przygotowana raz dla wszystkich wierszy. Interpretacja: to ta sama algebra co `-8 * sum(x)` dla Q4_0 w ggml.

**Przydatność dla unpolar.** Brak. Żaden delegat nie działa na sprzęcie Apple, a jego odpowiednik na iPhonie (Neural Engine przez Core ML, [T40](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli)) jest w unpolar wykluczony. Kernele Cadence przyspieszają wagi 4- i 6-bit na DSP, a unpolar ma tylko Q8_0 na CPU ARM.

### T50. LLM na NPU: osobne grafy prefill i decode, KV cache i podział kontekstu QNN

![T50: LLM na NPU: osobne grafy prefill i decode, KV cache i podział kontekstu QNN](pytorch--executorch/t50.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`84cd2bbe362c`](https://github.com/pytorch/executorch/commit/84cd2bbe362c758efdea9a5f1c53956c6763b019) wspólny spill-fill dla grupy kontekstów, [`4116cb24dbf8`](https://github.com/pytorch/executorch/commit/4116cb24dbf811d820ad7c6024dea738162f6c4a) podział LLM na shardy, [`3c83553a6520`](https://github.com/pytorch/executorch/commit/3c83553a652014e34952e740e53dfa7949b01a7a) tryb hybrid (prefill i decode), [`9484c011c441`](https://github.com/pytorch/executorch/commit/9484c011c441d30af78908fc676f674ed2dcf74f) prefill blokami AR-N, [`baf35d2c3ea4`](https://github.com/pytorch/executorch/commit/baf35d2c3ea48d5d7b43ea2552bb3b7bb69fe298) RoPE i osie conv, [`fcc1020905fc`](https://github.com/pytorch/executorch/commit/fcc1020905fcc6fbfe2fd2a11b15e01b6b985080) 3 shardy zamiast 4, [`86c3470bd435`](https://github.com/pytorch/executorch/commit/86c3470bd4351e7928210b074c505ab25c22513f) revert, [`38028312c242`](https://github.com/pytorch/executorch/commit/38028312c2421da2dd01739942ca7ac576d6d295) ponowne wprowadzenie, [`3887eeaaa342`](https://github.com/pytorch/executorch/commit/3887eeaaa3428fca94d59287cc54317941a8123b) 8-bitowe I/O KV, [`99ad27f94c56`](https://github.com/pytorch/executorch/commit/99ad27f94c56c00170bf9a691d381d8c80168ad1) rozwinięcie Gated DeltaNet dla TOSA |
| PR | [#2450](https://github.com/pytorch/executorch/pull/2450), [#4923](https://github.com/pytorch/executorch/pull/4923), [#7175](https://github.com/pytorch/executorch/pull/7175), [#8210](https://github.com/pytorch/executorch/pull/8210), [#9079](https://github.com/pytorch/executorch/pull/9079), [#20903](https://github.com/pytorch/executorch/pull/20903), [#21143](https://github.com/pytorch/executorch/pull/21143), [#21150](https://github.com/pytorch/executorch/pull/21150), [#22170](https://github.com/pytorch/executorch/pull/22170), [#24201](https://github.com/pytorch/executorch/pull/24201) |
| unpolar | **brak**: grafy o stałych kształtach dla NPU Qualcomma i Arm; prefill blokami i zapis nowego KV w miejscu llama.cpp już ma, a rozwinięcie Gated DeltaNet liczy token po tokenie |

**Problem.** NPU wykonuje skompilowane grafy o stałych kształtach, a prompt ma dowolną długość, decode liczy jeden token, KV cache rośnie, a model 1–3B nie mieści się w jednym kontekście HTP.

**Mechanizm.**

1. Z jednego modelu powstają dwa grafy: AR-N (blok `prefill_ar_len` tokenów, np. 32–256) i AR-1 (`kv_forward`), skompilowane do jednego kontekstu QNN z weight sharing ([#6657](https://github.com/pytorch/executorch/pull/6657), [#7175](https://github.com/pytorch/executorch/pull/7175)), więc wagi są raz. Prompt idzie pętlą po blokach N tokenów, ostatni z paddingiem ([#8210](https://github.com/pytorch/executorch/pull/8210)). Oba grafy muszą mieć te same skale KV, bo „the runtime shares a single `KVManager` and RPC buffer between them with no requantization” ([#24563](https://github.com/pytorch/executorch/pull/24563)).
2. KV cache jest wejściem grafu, a graf zwraca tylko nowe K/V. Runner w trybie smart mask ([#7694](https://github.com/pytorch/executorch/pull/7694)) wpisuje je w stałe bufory na pozycji `pos` i odsłania ją w masce; tryb shift-pointer wycofano w [#15438](https://github.com/pytorch/executorch/pull/15438). KV jest w uint8 albo uint16, matmul attention liczy 16a8w.
3. Graf jest przepisany pod HTP: linear jako conv 1×1, attention rozbita na pojedyncze głowy, RoPE liczone z góry.
4. Op `llama.fallback` na granicach warstw dzieli model na osobne konteksty ([#4923](https://github.com/pytorch/executorch/pull/4923)), które dzielą jeden bufor spill-fill (przelew z pamięci VTCM) o rozmiarze maksimum ([#2450](https://github.com/pytorch/executorch/pull/2450)).
5. `DecomposeGatedDeltaRulePass` (Arm) rozwija `llama.gated_delta_rule` przy statycznym `seq_len` w pętlę `for index in range(seq_len)` prostych op; formy chunkowanej nie ma.

**Efekt.**

- PR #9079 (Llama 3.2 1B, 256 tokenów promptu, AR-256, urządzenie niepodane), po zmianie RoPE i osi conv: prompt „Rate: 873.720137 (tokens/second)” → „Rate: 2031.746032 (tokens/second)”, decode „52.217266” → „52.287582”.
- PR #20903 (SM8850, Llama3.2-3B-Instruct): „Update num_sharding from 4 to 3, TPS change from 26.27 to 28.95.” Revert #21143 cofnął to przez test CI „test-sqnr-static-llm-qnn-linux (smollm2_135m)”, a #21150 przywrócił zmianę bez poprawek.
- PR #22170 (SM8750, llama3.2-1b): „HF seq=1024 improves from 16 to 55 tokens” (kilka zmian naraz, m.in. 8-bitowe I/O KV i zwracanie tylko nowej pary K/V).

**Koszty i ograniczenia.** Stałe kształty wymuszają padding ostatniego bloku i osobny graf na każdą długość AR. Eksport hybrid „can take up to 2-4 hours” i wymaga „at least 80 GB of memory and swap space” (README z #7175). Każda granica shardów to kopia na CPU. Rozwinięty GDN rośnie liniowo z `seq_len`.

**Jak przenieść do innych silników.** Prefill blokami o stałym N ogranicza bufor aktywacji do N × hidden niezależnie od długości promptu ([T7](#t7-prefill-całego-promptu-w-jednym-forward-i-chunked-prefill), [T34](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane)).

**Przydatność dla unpolar.** Brak. To grafy dla NPU, a unpolar liczy na CPU (iOS) albo w Metalu (Mac). Przenaszalne części llama.cpp już ma: `n_ubatch` dzieli prefill na bloki, a nowe K/V trafia do cache w miejscu. Rozwinięcie GDN token po tokenie jest wolniejsze od chunkowanego prefillu z [T9](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill).

### T51. Kwantyzacja statyczna dla NPU: Q/DQ, granice int8, LUT aktywacji i PTQ z danymi

![T51: Kwantyzacja statyczna dla NPU: Q/DQ, granice int8, LUT aktywacji i PTQ z danymi](pytorch--executorch/t51.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`fd584606b6d2`](https://github.com/pytorch/executorch/commit/fd584606b6d2308373b2160ad118a5b9d87f33c4) revert `fold_quantize=True`, [`f7ce83cbd493`](https://github.com/pytorch/executorch/commit/f7ce83cbd493a6fab1f7591d429590c9e057eb21) ponowne wprowadzenie (wagi zapisane skwantyzowane), [`657789e97f99`](https://github.com/pytorch/executorch/commit/657789e97f99b51c29375efeb23b7b2fbdefbe30) rotacje SpinQuant R1 i R2, [`a29b208a06ab`](https://github.com/pytorch/executorch/commit/a29b208a06ab378bb29ab1aa68932e412f8e09f1) składanie Q/DQ w Arm, [`2e4418464903`](https://github.com/pytorch/executorch/commit/2e441846490394fac3bcfc0b12d86d4cf39f5e6f) SeqMSE, [`19ffa55cf7e2`](https://github.com/pytorch/executorch/commit/19ffa55cf7e2be63ad9b57be614bfb58206d5336) LUT int8 na Cortex-M, [`56dc50b3f119`](https://github.com/pytorch/executorch/commit/56dc50b3f119410a0f35053b11bf066df835bb10) usuwanie zbędnych Q/DQ w `to_edge`, [`f11a5f8ff38d`](https://github.com/pytorch/executorch/commit/f11a5f8ff38d3f3a4593d1c5054107ce45315ef4) softplus jako TABLE, [`5454f0253404`](https://github.com/pytorch/executorch/commit/5454f02534041f253c4b6b399f0fed9f702a3738) poprawka LPBQ na HTP |
| PR | brak numeru PR, [#1882](https://github.com/pytorch/executorch/pull/1882), [#5175](https://github.com/pytorch/executorch/pull/5175), [#7340](https://github.com/pytorch/executorch/pull/7340), [#12700](https://github.com/pytorch/executorch/pull/12700), [#19792](https://github.com/pytorch/executorch/pull/19792), [#22905](https://github.com/pytorch/executorch/pull/22905), [#23522](https://github.com/pytorch/executorch/pull/23522), [#24061](https://github.com/pytorch/executorch/pull/24061) |
| unpolar | **brak**: unpolar ma wagi Q8_0 i aktywacje float bez kalibracji; statyczne skale aktywacji zmieniłyby odczyty, a wagi poniżej Q8_0 są zakazane |

**Problem.** NPU i DSP liczą na liczbach całkowitych ze skalami ustalonymi przy eksporcie. Graf PT2E ma trójki `dequantize → op → quantize`, a każda para Q/DQ, która w nim zostanie, to praca na CPU albo granica delegata.

**Mechanizm.**

1. Składanie Q/DQ. `fold_quantize=True` zapisuje wagi już skwantyzowane. Arm `FoldAndAnnotateQParamsPass` ([#7340](https://github.com/pytorch/executorch/pull/7340)) usuwa Q/DQ i zapisuje qparams na op; styk int8 i int32 staje się jednym `RESCALE` ([#8415](https://github.com/pytorch/executorch/pull/8415), ponownie w [#8513](https://github.com/pytorch/executorch/pull/8513)), a ReLU znika, gdy dolny clamp producenta to punkt zerowy. Wejścia i wyjścia zostają skwantyzowane (QNN `tag_quant_io`), więc CPU nie robi Q/DQ przy wywołaniu.
2. LUT aktywacji. Wejście int8 ma 256 kodów, więc eksport liczy `lut[i] = quantize(f(dequantize(i)))`, a kernel robi jeden odczyt z tablicy; Cortex-M koduje tak całe SiLU. [#23522](https://github.com/pytorch/executorch/pull/23522): softplus jako TOSA TABLE „lets Ethos-U85 delegate the Qwen3.5 DeltaNet gate with INT8 or INT16 activations”.
3. Wagi poniżej 8 bitów: LPBQ w QNN ([#9313](https://github.com/pytorch/executorch/pull/9313)) zapisuje skalę bloku jako małą liczbę całkowitą razy jedna skala float na kanał.
4. PTQ z danymi. SpinQuant R1 i R2 wlicza rotacje w wagi bez kosztu w runtime. SeqMSE sprawdza mnożniki skali każdej wagi conv na danych kalibracyjnych i zostawia ten o najmniejszym MSE wyjścia.

**Efekt.**

- PR #22905: „Cortex-M MLPerf Tiny DS-CNN then finishes with one quantize and one dequantize operation in both layouts, down from three of each.”
- PR #13127 (Qwen2.5 0.5B, 16a8w z `--r3` i masked softmax, SM8750): „Improving the PPL score for Qwen2.5 0.5B from 18->12.”
- Dla LUT commity nie podają pomiarów; #19792 pisze, że zastąpiona ścieżka „costs an extra s8 → s16 → activation → s8 trip per call”.

**Koszty i ograniczenia.** Skale aktywacji wymagają kalibracji. `RESCALE` różni się od dq→q „only in how the rounding is done”. [#24061](https://github.com/pytorch/executorch/pull/24061) obchodzi błąd HTP przy FC z LPBQ i ujawnia, że testy z `Tolerance() (atol=0.1, rtol=1)` przepuszczały zerowe wyjście.

**Jak przenieść do innych silników.** Rotacje i gamma normy można wliczyć w wagi przy eksporcie ([T4](#t4-przepis-kwantyzacji-llm-8da4w-i-8da8w-hqq-gptq-i-spinquant)), a skalę dobrać po MSE wyjścia w każdym kwantyzatorze wag. Testy kerneli kwantyzowanych lepiej oprzeć na podobieństwie cosinusowym niż na luźnym `atol`.

**Przydatność dla unpolar.** Brak. W unpolar wagi są w Q8_0, a aktywacje w float, więc nie ma par Q/DQ do składania ani skal do kalibracji. Statyczna kwantyzacja aktywacji zmieniłaby odczyty, a LPBQ i 2-bit to wagi poniżej Q8_0.

### T52. Pamięć delegatów NPU: scratch planowany AOT i zero-copy na granicach

![T52: Pamięć delegatów NPU: scratch planowany AOT i zero-copy na granicach](pytorch--executorch/t52.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`a531ca5a5ab5`](https://github.com/pytorch/executorch/commit/a531ca5a5ab5b5e503739a40a7cbec2e46767f0b) zero-copy QNN przez rpcmem, [`2a12f1f3573a`](https://github.com/pytorch/executorch/commit/2a12f1f3573a81cbb8343430559bce047401c1d0) scratch Ethos-U z raportu Vela, [`2f02f75949a2`](https://github.com/pytorch/executorch/commit/2f02f75949a2530d69b837cdb5fc7b5ee3590d62) propagacja transpozycji, [`473d150b5b95`](https://github.com/pytorch/executorch/commit/473d150b5b957698ffd28b79e96495722ba69880) obiekty sterownika Ethos-U tworzone raz, [`c21619991d48`](https://github.com/pytorch/executorch/commit/c21619991d485dbe6bbd42bd5a1ff2df364c4697) `DelegateScratchSpec` w EXIR, [`a12abb90ac9c`](https://github.com/pytorch/executorch/commit/a12abb90ac9c3138b6d87a021d5e8fa93d1c8f9e) zero-copy I/O w VGF, [`f2564fb486c0`](https://github.com/pytorch/executorch/commit/f2564fb486c07844d39e2eb91c7ff39b68e0dc3e) scratch Ethos-U w planie AOT, [`0ec703e1ea7b`](https://github.com/pytorch/executorch/commit/0ec703e1ea7b44348cec24e39bd892d96b28e2f2) I/O Ethos-U wewnątrz scratch |
| PR | [#2531](https://github.com/pytorch/executorch/pull/2531), [#17373](https://github.com/pytorch/executorch/pull/17373), [#20625](https://github.com/pytorch/executorch/pull/20625), [#22599](https://github.com/pytorch/executorch/pull/22599), [#21985](https://github.com/pytorch/executorch/pull/21985), [#24276](https://github.com/pytorch/executorch/pull/24276), [#24336](https://github.com/pytorch/executorch/pull/24336), [#25112](https://github.com/pytorch/executorch/pull/25112) |
| unpolar | **brak**: mechanizmy delegatów Ethos-U, Cortex-M, QNN i VGF; na CPU llama.cpp już planuje bufor obliczeń z góry, a największy osobny bufor unpolar (26,9 MB BLAS) usuwa karta O07 |

**Problem.** Delegat NPU potrzebuje pamięci roboczej (scratch), której rozmiar zna tylko jego kompilator, a dane na granicy z CPU są kopiowane do buforów sterownika. Integrator dobierał rozmiar scratch z pomiaru: „an integrator runs the model, watches the high-water mark, and hard-codes the result, even though the compiler knew the number exactly” ([#21985](https://github.com/pytorch/executorch/pull/21985)).

**Mechanizm.**

1. `preprocess()` zwraca `PreprocessResult(..., scratch_specs=[DelegateScratchSpec(nbytes, label)])`. Memory planning EXIR ([T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia)) umieszcza scratch w arenie programu z czasem życia jednego wywołania delegata, więc dzieli pamięć z innymi aktywacjami. Runtime bierze go z `context.scratch_buffers()`, a gdy go brak, z temp allocatora. Ethos-U korzysta z tego od [#24336](https://github.com/pytorch/executorch/pull/24336), a [#25112](https://github.com/pytorch/executorch/pull/25112) kładzie wejścia i wyjścia w scratch pod offsetami Vela, więc NPU czyta je w miejscu. Cortex-M ([#19636](https://github.com/pytorch/executorch/pull/19636)) planuje tak scratch kerneli CMSIS-NN.
2. Zero-copy. QNN ([#2531](https://github.com/pytorch/executorch/pull/2531)) rejestruje bufory z `rpc_mem_alloc` w HTP, który czyta je przez DMA; działa to tylko dla pamięci przydzielonej przez `QnnExecuTorchAllocCustomMem`. VGF ([#24276](https://github.com/pytorch/executorch/pull/24276)) importuje tensory przez `VK_EXT_external_memory_host` z kopią jako fallbackiem dla każdego tensora osobno. [#22599](https://github.com/pytorch/executorch/pull/22599): Ethos-U na Linuksie tworzył przy każdej inferencji obiekty sterownika, w tym „a full copy of the weights”; teraz robi to raz w `platform_init()`.
3. Passy układu danych przesuwają permute w górę i w dół grafu, aż się zniosą ([#20625](https://github.com/pytorch/executorch/pull/20625); dwa reverty, wersja v2 w [#21030](https://github.com/pytorch/executorch/pull/21030)).

**Efekt.**

- PR #17373 (MV3, ethos-u85-128), scratch z raportu Vela zamiast stałego: „saves ~66.16 MB. .ddr section drops 133,169,536 -> 67,014,016 bytes (-66,155,520; -49.4%)”.
- PR #22599 (Corstone-1000 FVP): „53-77% less CPU time in execute() per inference”.
- PR [#15696](https://github.com/pytorch/executorch/pull/15696) (ViT na QNN): „Improvements: 150ms/inference -> 4.2ms/inference.”, bo „QNN doesn't have much 5D permute optimization”.

**Koszty i ograniczenia.** Rozmiary z AOT muszą zgadzać się z wersją biblioteki w runtime, a planowany scratch wiąże `.pte` z konkretnym NPU.

**Jak przenieść do innych silników.** Pamięć roboczą kerneli warto planować razem z aktywacjami, z czasem życia jednego wywołania, zamiast trzymać osobne bufory o rozmiarze najgorszego przypadku ([T29](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot)).

**Przydatność dla unpolar.** Brak. To mechanizmy delegatów NPU. W llama.cpp bufor obliczeń planuje `ggml-alloc`, a bufor roboczy CPU ma rozmiar maksimum po węzłach. Interpretacja: wyjątkiem jest `work_data` backendu BLAS w b12110 (`ggml-blas.cpp`), alokowany poza planem i trzymający F32 kopię wagi („Accelerate scratch” 26,9 MB). Wspólny plan z buforem obliczeń (9,9 MB) zaoszczędziłby najwyżej 9,9 MB, a karta O07 usuwa ten bufor w całości.

### T53. Delegat CUDA (AOTInductor): wagi w .ptd, mały narzut hosta i CUDA graphs

![T53: Delegat CUDA (AOTInductor): wagi w .ptd, mały narzut hosta i CUDA graphs](pytorch--executorch/t53.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`697078b7bb70`](https://github.com/pytorch/executorch/commit/697078b7bb70306f828e278ba5a78ec93e949f33) runtime `CudaBackend`, [`caa00943658d`](https://github.com/pytorch/executorch/commit/caa00943658dbfbceeb7bb9bb6103a5c33556564) asynchroniczne malloc i free, [`0673d86fa79e`](https://github.com/pytorch/executorch/commit/0673d86fa79ef545764eb883de9aadd1b3e7065e) wagi poza `.so`, [`b4d450792eeb`](https://github.com/pytorch/executorch/commit/b4d450792eebb3becd9fc478bcaf72e666e53eca) CUDA graphs dla decode, [`c853622dc036`](https://github.com/pytorch/executorch/commit/c853622dc0368c5ef333869c045644c80e3cc9d0) wagi wspólne między metodami po FQN, [`9161ce1aa602`](https://github.com/pytorch/executorch/commit/9161ce1aa602241dbaf9a70c1b5b59f7f4ea4f25) prywatna pula pamięci, [`dba0550337f6`](https://github.com/pytorch/executorch/commit/dba0550337f64633597bbb374811eadb0ba43603) poprawka deduplikacji wag |
| PR | [#14827](https://github.com/pytorch/executorch/pull/14827), [#14976](https://github.com/pytorch/executorch/pull/14976), [#15180](https://github.com/pytorch/executorch/pull/15180), [#18809](https://github.com/pytorch/executorch/pull/18809), [#21823](https://github.com/pytorch/executorch/pull/21823), [#22312](https://github.com/pytorch/executorch/pull/22312), [#25059](https://github.com/pytorch/executorch/pull/25059) |
| unpolar | **brak**: delegat dla GPU NVIDIA; unpolar nie ma takiego GPU, a zysk CUDA graphs dotyczy decode, którego unpolar nie wykonuje |

**Problem.** Model eksportowany do GPU NVIDIA ma kilka metod (prefill, decode, `forward_N`), które nie mogą trzymać osobnych kopii wag. Przy decode z batchem 1 czas zjada też host: synchronizacje urządzenia, alokacje i uruchamianie setek małych kerneli.

**Mechanizm.**

1. AOTInductor (AOTI) generuje dla każdej metody kod C++ i Triton skompilowany do `.so`, który `CudaBackend` ładuje przez dlopen ([#14827](https://github.com/pytorch/executorch/pull/14827)). Wagi leżą w pliku `.ptd` ([T30](#t30-wagi-poza-programem-i-deduplikacja-pliki-ptd-nameddatamap-i-dedup-stałych)); bufor z wagami jest „freed immediately after use” po skopiowaniu na GPU ([#15180](https://github.com/pytorch/executorch/pull/15180)). Od [#21823](https://github.com/pytorch/executorch/pull/21823) kluczem jest FQN (pełna nazwa) tensora, więc metody dzielą jedną kopię na GPU; [#25059](https://github.com/pytorch/executorch/pull/25059) naprawił deduplikację, która w `low_memory_mode` po cichu nie działała. Kernele są wybrane przy eksporcie, więc jeden PTE niesie warianty `.so` dla kilku SM i fallback PTX ([#22198](https://github.com/pytorch/executorch/pull/22198), [T57](#t57-autotuning-w-czasie-eksportu-i-kernele-helion)).
2. Narzut hosta: `cudaMallocAsync` i `cudaFreeAsync` zamiast synchronizacji w zwalnianiu tensorów ([#14976](https://github.com/pytorch/executorch/pull/14976)), brak `cudaStreamSynchronize` po każdym execute ([#17594](https://github.com/pytorch/executorch/pull/17594)), wyjścia zostają na GPU między metodami, a prywatna pula `cudaMemPool` z progiem zwalniania nie oddaje pamięci sterownikowi ([#22312](https://github.com/pytorch/executorch/pull/22312)).
3. CUDA graphs ([#18809](https://github.com/pytorch/executorch/pull/18809)): `enable_cuda_graph_for_method`, trzy kroki decode bez grafu na rozgrzewkę, nagranie czwartego przez `cudaStreamBeginCapture`, potem `cudaGraphLaunch` po skopiowaniu wejść do stałych buforów. Gdy KV cache poza grafem zmienia adres, grafy są nagrywane od nowa ([#23297](https://github.com/pytorch/executorch/pull/23297)).
4. Memory planning dzieli bufory według urządzenia ([#19502](https://github.com/pytorch/executorch/pull/19502)) i usuwa zbędne pary kopii host↔GPU między delegatami ([#20914](https://github.com/pytorch/executorch/pull/20914)).

**Efekt.**

- PR #14976 (voxtral_runner, ms): „audio_encoder: 575.797” → „175.807”, „text_decoder: 3095.356” → „344.367”.
- PR #22312, jedna alokacja z synchronizacją: „Orin Nano  3790.79 us before, 2.34 us after”, „A100         18.60 us before, 1.03 us after”; model w 25 delegatach na H100 „from about 714 to about 518 microseconds median”.
- PR #18809 (decode Qwen3.5 MoE): bez grafu „~87 tok/s”, odtwarzanie „7.60 ms” i „~132 tok/s”, nagranie „~21.4 ms (one-time cost)”.
- PR #25059 (A100 80GB, 13 metod): „27.3 GB → 7.4 GB written, 313 s → 163 s materialize time”.

**Koszty i ograniczenia.** PTE jest dostrojony do GPU, na którym go wyeksportowano. Bez `low_memory_mode` każda metoda ma własną kopię wag. Pula trzyma pamięć do zniszczenia ostatniego delegata. CUDA graphs wymagają stałych kształtów.

**Jak przenieść do innych silników.** Wagi kluczowane nazwą i współdzielone między grafami jednego modelu oraz ścieżka wywołania bez ukrytych synchronizacji, alokacji i zwolnień.

**Przydatność dla unpolar.** Brak. Delegat działa tylko na GPU NVIDIA. CUDA graphs ukrywają narzut uruchamiania kerneli w decode, a unpolar nie generuje tokenów. llama.cpp już alokuje bufor obliczeń raz na kontekst i ładuje jedną kopię wag przez mmap.

### T54. Triton SDPA: pomijanie bloków w prefillu i split-K w decode

![T54: Triton SDPA: pomijanie bloków w prefillu i split-K w decode](pytorch--executorch/t54.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`9952aefbd9cb`](https://github.com/pytorch/executorch/commit/9952aefbd9cba89b50dfedcbdd218bbe279ec789) kernel SDPA w Tritonie, [`87e65acd8f34`](https://github.com/pytorch/executorch/commit/87e65acd8f341f63a758fda182436a1051cf63bf) split-K w decode, [`1014985bc628`](https://github.com/pytorch/executorch/commit/1014985bc6282b52d86d71c9e1f18b0bc4e1428f) softmax FlashDecoding++ ze stałym phi, [`635a884d3f83`](https://github.com/pytorch/executorch/commit/635a884d3f83bc563f586e984175ac5855dec380) próg split-K 256, [`6b5273f28983`](https://github.com/pytorch/executorch/commit/6b5273f28983a950c49bc834b50fcef4ab5114c6) pomijanie zamaskowanych bloków, [`7e0151e984cf`](https://github.com/pytorch/executorch/commit/7e0151e984cfa0a84773f821a9684da8979dce7b) granica `kv_len` i autotune po head_dim, [`d58fc25588bb`](https://github.com/pytorch/executorch/commit/d58fc25588bbfc907bcbe5ef074f93171e67064e) usunięcie stałego phi, [`1d95a2acf7f6`](https://github.com/pytorch/executorch/commit/1d95a2acf7f6b182a3198caaf3a60f8a70bfee36) liczba podziałów z liczby SM, [`645ec9262ffb`](https://github.com/pytorch/executorch/commit/645ec9262ffb6e10031b712c687c0fb4976882ec) maska causal liczona w kernelu, [`8734b061f117`](https://github.com/pytorch/executorch/commit/8734b061f1171e9376c8e8f36208532d30dea411) TMA na SM90+ |
| PR | [#15877](https://github.com/pytorch/executorch/pull/15877), [#18759](https://github.com/pytorch/executorch/pull/18759), [#18867](https://github.com/pytorch/executorch/pull/18867), [#20142](https://github.com/pytorch/executorch/pull/20142), [#20198](https://github.com/pytorch/executorch/pull/20198), [#20506](https://github.com/pytorch/executorch/pull/20506), [#22133](https://github.com/pytorch/executorch/pull/22133), [#22190](https://github.com/pytorch/executorch/pull/22190), [#22189](https://github.com/pytorch/executorch/pull/22189), [#22414](https://github.com/pytorch/executorch/pull/22414) |
| unpolar | **brak**: kernele Triton na GPU NVIDIA; unpolar liczy 6 warstw attention na CPU (iOS) albo w Metalu (Mac) i nie wykonuje decode |

**Problem.** W prefillu z maską causal albo sliding window kernel, który przechodzi wszystkie bloki KV, liczy też bloki całkowicie zamaskowane. W decode jest jeden wiersz zapytania, więc kernel podzielony tylko po głowach uruchamia za mało bloków wątków (CTA), żeby zająć GPU.

**Mechanizm.** W HEAD kernele są w `backends/cuda/triton/kernels/sdpa.py`.

1. Prefill: online softmax po kafelkach `BLOCK_N` kluczy z pakowaniem GQA. [#20198](https://github.com/pytorch/executorch/pull/20198) pomija bloki zamaskowane w całości („causal via start_n > max_seq_pos”). [#22189](https://github.com/pytorch/executorch/pull/22189) liczy granicę causal w kernelu zamiast budować gęstą maskę. [#20506](https://github.com/pytorch/executorch/pull/20506) dobiera kafel po `head_dim` z limitem rejestrów `BLOCK_M*HEAD_DIM <= 4096*num_warps`. [#22414](https://github.com/pytorch/executorch/pull/22414) używa TMA na SM90+ dla D = 64 i 128.
2. Decode (split-K, czyli flash-decoding): KV dzieli się na partycje, każde CTA zwraca maksimum, sumę i częściowe O, a osobny krok łączy je w stałej kolejności. Próg to `L_kv == 256` ([#20142](https://github.com/pytorch/executorch/pull/20142)), długość ogranicza skalar `kv_len` na GPU zamiast `max_seq_len` ([#20506](https://github.com/pytorch/executorch/pull/20506)), a liczbę partycji wyznacza liczba SM, `L_kv` i `B * H_kv`, najwyżej 128 ([#22190](https://github.com/pytorch/executorch/pull/22190)).
3. Softmax ze stałym przesunięciem wykładnika (FlashDecoding++, [#18867](https://github.com/pytorch/executorch/pull/18867)) usunął [#22133](https://github.com/pytorch/executorch/pull/22133): „Voxtral attention scores can exceed the fixed-phi exponent range, turning partial softmax values into infinities and decoder logits into NaNs.”

**Efekt.**

- PR #20198 (gemma4-31b, prefill tok/s, przed i po): „256 | 729.9 | 1065.7 | +46%”, „2048 | 1238.0 | 2325.5 | +88%”; „SDPA takes 58.1% ->18.5% of e2e prefilling time”.
- PR #22414 (RTX 5090): prefill „from 2,226.87 to 2,630.43 tok/s at 130K (+18.12%)”.
- PR #20142 (gemma, sliding window, D=256): „decode perf raised from 38.5 tok/s to 43.98 token/s”.
- PR #20506: decode „was flat ~36.5 t/s at all depths -> 46.5@512, 34.9@127K”.
- PR #22133 (A100): „At long context, the stable implementation is 5–16% faster than phi=5.”

**Koszty i ograniczenia.** Pomijanie działa tylko przy masce o znanej strukturze (causal, okno). Ścieżka TMA jest dla SM90+ i dwóch rozmiarów głowy. Poniżej ok. 256 pozycji KV split-K jest wolniejszy, a liczba partycji jest ustalona przy eksporcie dla liczby SM.

**Jak przenieść do innych silników.** W każdym kernelu attention granicę causal można liczyć dla kafla zapytań i nie wczytywać kafli KV za nią, zamiast trzymać gęstą maskę. Decode trzeba ograniczać wypełnioną długością KV, a nie rozmiarem bufora.

**Przydatność dla unpolar.** Brak. To kernele CUDA, a unpolar liczy attention 6 warstw na CPU albo w Metalu. Odpowiednik pomijania na CPU opisuje [T22](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu), a split-K dotyczy decode, którego unpolar nie wykonuje.

### T55. KV cache 4-bit na CUDA: TurboQuant i q4_gs32

![T55: KV cache 4-bit na CUDA: TurboQuant i q4_gs32](pytorch--executorch/t55.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`afc998987419`](https://github.com/pytorch/executorch/commit/afc998987419b4cef026e9436e0c1a79216ae5e5) KV TurboQuant TQ4 z fused SDPA, [`73f61cf930ce`](https://github.com/pytorch/executorch/commit/73f61cf930ce4eca55e972c88ab66258ff101b85) TQ4 dla Gemma4, [`63b4c4ddba21`](https://github.com/pytorch/executorch/commit/63b4c4ddba2178057f6c614b7d58920dda5f11a4) kontekst 128k, [`366969542699`](https://github.com/pytorch/executorch/commit/3669695426996a32f59e523b800cbff1b1ce5acd) split-K TQ4 dla decode, [`6021a5801f5d`](https://github.com/pytorch/executorch/commit/6021a5801f5d4c2cc8f9bfc41a3f1090cf60eadb) kernel prefillu bez spillu rejestrów, [`964a8e4c62b6`](https://github.com/pytorch/executorch/commit/964a8e4c62b65f0f5aea594815a1aa63d4ff26cc) format q4_gs32_zpf16, [`989dc3ea5762`](https://github.com/pytorch/executorch/commit/989dc3ea5762761d5d1eca91414276292d3cf8c3) q4_gs32_zpf16 w warstwach full attention |
| PR | [#18687](https://github.com/pytorch/executorch/pull/18687), [#19891](https://github.com/pytorch/executorch/pull/19891), [#20316](https://github.com/pytorch/executorch/pull/20316), [#20385](https://github.com/pytorch/executorch/pull/20385), [#20512](https://github.com/pytorch/executorch/pull/20512), [#26207](https://github.com/pytorch/executorch/pull/26207), [#26212](https://github.com/pytorch/executorch/pull/26212) |
| unpolar | **brak**: kernele Triton na GPU NVIDIA dla kontekstów do 200K; w unpolar KV ma tylko 6 warstw attention (12,6 MB przy `n_ctx` 1 024), a jego precyzję w llama.cpp obejmuje karta O11 |

**Problem.** Przy kontekście 128–200K tokenów KV cache w BF16 zajmuje gigabajty pamięci GPU. Kwantyzacja do 4 bitów zmniejsza go, ale tylko wtedy, gdy kernel attention nie rozpakowuje całego cache do BF16.

**Mechanizm.**

1. TurboQuant TQ4 ([#18687](https://github.com/pytorch/executorch/pull/18687), arXiv 2504.19874): wektor K lub V jest normalizowany i obracany losową rotacją, a każdą współrzędną koduje 4-bitowy indeks do codebooka Lloyda-Maxa. Cache trzyma „nibble-packed uint8 indices + bf16 norms”. Kernel `tq4_sdpa.py` rozpakowuje K/V kafel po kaflu w pętli attention przez tablicę 256 wartości BF16. Q jest obracane z góry, wyjście z powrotem, a normy mnożą macierze QK i P zamiast kafli K/V. Później doszły zapis przez `index_copy_` zgodny z CUDA graphs ([#20316](https://github.com/pytorch/executorch/pull/20316)), split-K dla decode ([#20385](https://github.com/pytorch/executorch/pull/20385)) i jeden kernel prefillu dla D=512 ([#20512](https://github.com/pytorch/executorch/pull/20512)).
2. q4_gs32_zpf16 ([#26207](https://github.com/pytorch/executorch/pull/26207), `backends/cuda/triton/kernels/quant_kv.py`): na każde 32 wartości wymiaru głowy skala fp16 i punkt zerowy fp16, kody 4-bit, wiersz „`D/2 + D/8` bytes (80 at `D = 128`)”. Referencja w PyTorch, zapis i dekodowanie kafla dają wynik bit w bit ten sam. [#26212](https://github.com/pytorch/executorch/pull/26212) włącza go opcjonalnie tylko w warstwach full attention; warstwy sliding window zostają w BF16.

**Efekt.**

- PR #18687 (A100, Qwen 3.5 MoE, B=1, GQA 16:2, D=256, seq=4096): „TQ4 SDPA kernel: 0.66ms (was 3.74ms before optimizations)”, „Baseline bf16: 0.45ms (1.5x overhead for 3.8x memory savings)”; cały model „runs at 75% (78->60)of baseline decode speed”; „In 200K context length, turboquant saves about 3GB (4GB -> 1GB) of kvcache.”
- PR #20316 (Gemma4-31B, A100): „per-position logit cosine of TQ4-KV vs bf16-KV is ~0.9997 and holds to the full 128k”.
- PR #20385 (A100, decode tok/s przy 32768 tokenach): „32768 | 14.83 | 41.12 | 2.77×”.
- PR #20512: „127K prefill **1.32×** (gap vs llama.cpp -37% → -7%)”.
- Dla q4_gs32_zpf16 commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** TQ4 wydłuża kernel attention 1,5 raza i spowalnia decode przy krótkim kontekście (78 → 60 tok/s w #18687). Konfiguracje z `BLOCK_N=16` były według #20316 „slow AND numerically incorrect, cos≈0.02” i zostały wycięte bez naprawy przyczyny („root cause unfixed”). q4_gs32_zpf16 wymaga układu KV poza grafem ([T33](#t33-kv-cache-poza-grafem-rosnący-na-żądanie)) i nie działa z DFlash.

**Jak przenieść do innych silników.** KV kwantyzowany grupami z dekwantyzacją w kaflu attention, nigdy całego cache naraz; rotacja przed kwantyzacją skalarną wyrównuje rozkład wartości. Jakość warto sprawdzać podobieństwem cosinusowym logitów na całej długości kontekstu.

**Przydatność dla unpolar.** Brak. To kernele Triton na GPU NVIDIA. W unpolar KV ma tylko 6 warstw attention i zajmuje 12,6 MB przy `n_ctx` 1 024. Interpretacja: przy 0,625 B na wartość (format q4_gs32_zpf16) zamiast 2 B w F16 byłoby to ok. 3,9 MB, ale 4-bitowy KV dodaje dryf, który musi zmieścić się w 0,01. To pytanie karty O11, którą w llama.cpp sprawdza się na typach KV dostępnych na CPU (por. [T23](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu)).

### T56. Kwantyzowane GEMM na CUDA: W4A8 z dp4a i kafle weight-only

![T56: Kwantyzowane GEMM na CUDA: W4A8 z dp4a i kafle weight-only](pytorch--executorch/t56.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`81dea6532c0d`](https://github.com/pytorch/executorch/commit/81dea6532c0d5a2da3ce48e29f939195de368b05) fused MoE INT4, [`a79f3e44ce6e`](https://github.com/pytorch/executorch/commit/a79f3e44ce6ec6c81e8542dbf3c68122900e02f7) `int8_plain_mm`, [`630ddba1ba9e`](https://github.com/pytorch/executorch/commit/630ddba1ba9e743cea1429904e6c0250230f3b33) wektorowe ładowanie aktywacji, [`fa5fc74bbab4`](https://github.com/pytorch/executorch/commit/fa5fc74bbab483341b12e55567888cff1a3d98cc) W6A8 dla GGUF Q6_K, [`efc7560d9327`](https://github.com/pytorch/executorch/commit/efc7560d9327d097cc2f7c1508c3ddf985269787) fuzja gate i up, [`f447c1887d06`](https://github.com/pytorch/executorch/commit/f447c1887d065a5689c20e06eadaa75cf8f299e6) kernele INT4 w Tritonie z DP4A, [`02b9df3da534`](https://github.com/pytorch/executorch/commit/02b9df3da534fd7e1fb7a9068ae4603a5c5331ed) kafle Q5_K w rejestrach, [`0770af776e25`](https://github.com/pytorch/executorch/commit/0770af776e256439222215e7f3cb2869a9ebc3f2) GEMV q4_zpf16 × INT8, [`ea590f321410`](https://github.com/pytorch/executorch/commit/ea590f321410ef2f062a27d0aef695bf69ad2445) prefill na rdzeniach INT8 |
| PR | [#18384](https://github.com/pytorch/executorch/pull/18384), [#20032](https://github.com/pytorch/executorch/pull/20032), [#20144](https://github.com/pytorch/executorch/pull/20144), [#20229](https://github.com/pytorch/executorch/pull/20229), [#20482](https://github.com/pytorch/executorch/pull/20482), [#23568](https://github.com/pytorch/executorch/pull/23568), [#23800](https://github.com/pytorch/executorch/pull/23800), [#26143](https://github.com/pytorch/executorch/pull/26143), [#26145](https://github.com/pytorch/executorch/pull/26145) |
| unpolar | **brak**: kernele dla GPU NVIDIA i wag 4–6 bit; odpowiednik dla CPU, iloczyny int8 zamiast dekwantyzacji przed SGEMM, to karta O07 realizowana kernelami llama.cpp |

**Problem.** Przy decode (M = 1–4 wiersze) mnożenie wag kwantyzowanych ogranicza odczyt pamięci i liczba instrukcji ładowania. Przy średnim M (8–64) awaryjna ścieżka dekwantyzuje całą wagę do BF16 w pamięci GPU i woła cuBLAS.

**Mechanizm.**

1. W×A8. Aktywacje są kwantyzowane do INT8 raz na token ([#26141](https://github.com/pytorch/executorch/pull/26141): `scale = fp16(max(amax / 127, 2**-24))`), a wagi zostają spakowane. Iloczyny grup liczy `dp4a` dokładnie w int32. Asymetryczne zero wag obsługują sumy kodów aktywacji, a nie dekwantyzacja: `y[m, n] = a_scale[m] * sum_g scale[n, g] * (dot_g(q, a) + offset[n, g] * asum[m, g])` ([#26143](https://github.com/pytorch/executorch/pull/26143)). [#20144](https://github.com/pytorch/executorch/pull/20144) ustalił, że GEMV ogranicza „activation load-instruction throughput, not DRAM bandwidth”, i wyrównał blok `Q8Block` z 36 do 48 B, żeby wczytywać go dwoma ładowaniami po 16 B. Gate i up są jednym mnożeniem z jedną kwantyzacją aktywacji ([#20482](https://github.com/pytorch/executorch/pull/20482)).
2. Prefill na rdzeniach tensorowych INT8 ([#26145](https://github.com/pytorch/executorch/pull/26145)): kody wycentrowane na 8, rozpakowanie daje `16 * (q - 8)` jako INT8 w trzech instrukcjach, akumulacja w INT32, konwersja do float przez dodanie stałej (magic-number I2F).
3. Kafle weight-only: dla M za dużego na GEMV i za małego na pełną dekwantyzację wagi są dekodowane do kafla w rejestrach i idą do `tl.dot` w BF16, bez zapisu wagi BF16 do pamięci ([#23800](https://github.com/pytorch/executorch/pull/23800)); INT5 → BF16 dokładnie przez `(u | 0x4300).bitcast(bf16) - 128`.

**Efekt.**

- PR #20032 (Gemma4): „gemma4 perf 21.5 tok -> 26 tok”.
- PR #20144: „decode 43.98 -> 46.557 tok/s (+6.4%)”, „int4 matvec avg 38.4 -> 34.75 us (-9.5%)”.
- PR #23800 (A100): ścieżka awaryjna „reads the packed weight, writes 2 B/weight of BF16, and reads it back — about 4.7 B/weight of HBM traffic instead of 0.70 B/weight”; nowe kafle „1.8–4.5x faster than the previous fallback”, a lm_head „from ~7.5 ms to 1.66–2.49 ms per call”.
- PR #18384 (Qwen 3.5 MoE 35B-A3B, M = 1, ms; punkt odniesienia liczy w BF16 wszystkie 256 ekspertów, kernel INT4 tylko 8 aktywnych): „1 | 1.849 | 0.391 | 4.7x”.
- `ea590f321410` (docstring): prefill na INT8 „is 1.05-1.3x faster at M = 2048” od kernela small-M; centrowanie zmniejsza znoszące się sumy „about 15x”, „at a cost of up to 4%”.

**Koszty i ograniczenia.** Kwantyzacja aktywacji per token dodaje błąd i osobny kernel. Każdy zakres M ma własny kernel ([T57](#t57-autotuning-w-czasie-eksportu-i-kernele-helion)), a dla części formatów prefill nadal dekwantyzuje wagę i chwilowo trzyma ją w BF16. Kernele q4_zpf16 × INT8 odmawiają pracy na ROCm.

**Jak przenieść do innych silników.** `sdot` i `smmla` na ARM to odpowiedniki `dp4a` i rdzeni INT8. Przenaszalne są: kwantyzacja aktywacji raz na wiersz razem z sumami grup dla wag asymetrycznych, jedna kwantyzacja aktywacji dla połączonych gate i up oraz dekodowanie wagi w kaflu zamiast zapisu zdekwantyzowanej kopii.

**Przydatność dla unpolar.** Brak. To kernele CUDA dla wag 4–6 bit, a unpolar ma Q8_0 (bez punktu zerowego) na CPU. Interpretacja: zasada z #23800, żeby nie zapisywać zdekwantyzowanej wagi do pamięci, opisuje bufor „Accelerate scratch” (26,9 MB) w unpolar. Usuwa go karta O07 kernelami CPU llama.cpp liczącymi Q8_0 × Q8_0 na int8, a nie te kernele.

### T57. Autotuning w czasie eksportu i kernele Helion

![T57: Autotuning w czasie eksportu i kernele Helion](pytorch--executorch/t57.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`ada2ec03412f`](https://github.com/pytorch/executorch/commit/ada2ec03412fb95b33f3cb8ea02d5a82953d4a2b) pomiar kandydatów przez CUDA graphs, [`d2756830a81a`](https://github.com/pytorch/executorch/commit/d2756830a81a67cefec3b3d948dd695e27a95814) split-K wybierany pomiarem przy eksporcie, [`2c982ac23664`](https://github.com/pytorch/executorch/commit/2c982ac236645ab712a746a4391e3d1e852b1646) `QuantizedGemmFamily`: osobny op na każde M, [`f447c1887d06`](https://github.com/pytorch/executorch/commit/f447c1887d065a5689c20e06eadaa75cf8f299e6) kernele INT4 na tym mechanizmie, [`7bd65d6d3352`](https://github.com/pytorch/executorch/commit/7bd65d6d33528a549778f3a826495e10e6fe6e37) wybór implementacji pomiarem (measured routing), [`596493c5f45b`](https://github.com/pytorch/executorch/commit/596493c5f45bf0747aab80e7ea0bb8627c0bdaf9) warianty Helion przypięte do chipu Apple (MLX), [`40c7e59d8ae1`](https://github.com/pytorch/executorch/commit/40c7e59d8ae1de2879dca5d03f215133347a639b) attention Helion dla KV poza grafem (MLX), [`f4b83e9d5ed7`](https://github.com/pytorch/executorch/commit/f4b83e9d5ed7a19564a64408ae37d1f393fbe36a) lowering Helion do Tritona (CUDA) |
| PR | [#23564](https://github.com/pytorch/executorch/pull/23564), [#23566](https://github.com/pytorch/executorch/pull/23566), [#23567](https://github.com/pytorch/executorch/pull/23567), [#23568](https://github.com/pytorch/executorch/pull/23568), [#25277](https://github.com/pytorch/executorch/pull/25277), [#26110](https://github.com/pytorch/executorch/pull/26110), [#26235](https://github.com/pytorch/executorch/pull/26235), [#26368](https://github.com/pytorch/executorch/pull/26368) |
| unpolar | **brak**: strojenie kerneli Triton na GPU NVIDIA i kerneli Metal dla MLX; unpolar na iOS liczy tylko na CPU, a MLX jest w nim wykluczony |

**Problem.** Plik `.so` z AOTInductor nie wybiera kernela w runtime: wszystko, co zależy od kształtu i GPU (podział split-K, kafel, implementacja op), musi być ustalone przy eksporcie. Stała reguła (np. liczba podziałów z liczby SM) myli się dla części kształtów, a wbudowany autotuning Inductora pod AOTI nie działa: każdy kandydat „times as `inf`”, więc wybór spada na domyślny „split 1 at 6x the time of split 16 in a toy split-K GEMM” ([#23566](https://github.com/pytorch/executorch/pull/23566)).

**Mechanizm.**

1. `QuantizedGemmFamily` ([#23567](https://github.com/pytorch/executorch/pull/23567)) rejestruje osobny op `triton::<name>_m{M}` dla każdej obsługiwanej liczby wierszy, więc AOTInductor kompiluje i stroi go osobno; format sam deklaruje, czego nie obsługuje (`unsupported_reason`).
2. `@autotune_launch_param("split_k", (1, 2, 4, 8, 16))` ([#23566](https://github.com/pytorch/executorch/pull/23566)) mierzy kandydatów na GPU eksportu (przez CUDA graphs, [#23564](https://github.com/pytorch/executorch/pull/23564)), a reguła brzmi: „within 2% of the fastest, the smallest candidate wins”. Wybór trafia do grafu jako stała.
3. Measured routing ([#25277](https://github.com/pytorch/executorch/pull/25277), `triton/measured_routing.py`): dla każdego wywołania worker kompiluje zwykły lowering Inductora i zamiennik w Tritonie. Zamiennik wygrywa tylko, gdy jest szybszy o margines, a jego 90. percentyl czasu jest lepszy od 10. percentyla Inductora. Wyniki są cache'owane na dysku.
4. Helion (DSL kerneli): `lower_helion.py` ([#26368](https://github.com/pytorch/executorch/pull/26368)) renderuje każde wywołanie z jedną, jawnie wybraną konfiguracją i wstawia je jako launch Tritona. W MLX `HelionTarget(name, chip, ops)` ([#26110](https://github.com/pytorch/executorch/pull/26110)) przypina warianty do konkretnego chipu Apple, a łańcuchy split-K attention ([#26235](https://github.com/pytorch/executorch/pull/26235)) są domyślnie wyłączone (`ET_MLX_ENABLE_HELION_CACHE_KERNELS=1`).

**Efekt.**

- PR #23566 (prototyp na A100): „the pick was within 3% of the best split of an independent 7-round sweep in 13/13 cases, and up to 17.7% faster than the static rule's split”.
- PR #23568 (A100): „Against the previous SM-count split rule, the measured split is never more than 3% slower”.
- Dla measured routing i Helion commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Eksport trwa dłużej (stąd równoległa kompilacja kandydatów). Losowe dane wejściowe przy pomiarze nie oddają kosztów zależnych od wartości. Wybór jest ważny tylko dla klasy GPU, na której eksportowano, a warianty Helion tylko dla przypiętych chipów.

**Jak przenieść do innych silników.** Dla stałego urządzenia docelowego parametry kerneli można zmierzyć offline i zapisać w artefakcie, a remis rozstrzygać na korzyść najmniejszego kandydata w granicy 2%, co daje stabilny wybór między eksportami.

**Przydatność dla unpolar.** Brak. Mechanizm stroi kernele Triton na GPU NVIDIA i kernele Metal dla delegata MLX, który unpolar wyklucza, a na iOS unpolar liczy tylko na CPU. Interpretacja: odpowiednikiem w unpolar jest ręczny pomiar `n_ubatch` i liczby wątków na iPhonie w kartach O05 i O10.

### T58. Continuous batching, executor i serving

![T58: Continuous batching, executor i serving](pytorch--executorch/t58.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`913315313a0c`](https://github.com/pytorch/executorch/commit/913315313a0c1e76a0b0cd0840f5f9b98732190c) scheduler `DecodeFirstScheduler`, [`e4e7a695388f`](https://github.com/pytorch/executorch/commit/e4e7a695388fad0ae615e5a8a53f2c7a9d4a3bd0) kontrakt executora, [`98bcd679f6bb`](https://github.com/pytorch/executorch/commit/98bcd679f6bb9e4185035575386bffa9c69338e5) `ModuleExecutor`: wiele sekwencji w jednym forward, [`128e126ad5f6`](https://github.com/pytorch/executorch/commit/128e126ad5f64c8b387c22cf9ed9432ac2b0a966) most do żądań serwera, [`1b9c4012678b`](https://github.com/pytorch/executorch/commit/1b9c4012678b9fb37081f249b0d93ebcebb9652f) `CudaExecutor` ze statycznymi `forward_{N}` w CUDA graphs, [`059d240c99f8`](https://github.com/pytorch/executorch/commit/059d240c99f89001138f22f712acaf4d875676f4) batching i serving na MLX, [`12af88c70af6`](https://github.com/pytorch/executorch/commit/12af88c70af6b15257d28b8f62fb9bb46d493ace) prefix cache: snapshot końca każdego promptu, [`7886584ee675`](https://github.com/pytorch/executorch/commit/7886584ee6754a2611708e8b7bc64ba6b8d52764) `NativeExecutor` dla pakietów `.ptn` |
| PR | [#22035](https://github.com/pytorch/executorch/pull/22035), [#22115](https://github.com/pytorch/executorch/pull/22115), [#22534](https://github.com/pytorch/executorch/pull/22534), [#23284](https://github.com/pytorch/executorch/pull/23284), [#23619](https://github.com/pytorch/executorch/pull/23619), [#23546](https://github.com/pytorch/executorch/pull/23546), [#24624](https://github.com/pytorch/executorch/pull/24624), brak numeru PR (7886584ee675) |
| unpolar | **brak**: unpolar liczy jeden element naraz, jedną sekwencję na `llama_decode` (więcej zabrania PERF-08), a zapisany stan sekwencji na iOS jest wykluczony; wspólny prefiks elementu i pytania daje już `llama_memory_seq_cp` |

**Problem.** Serwer obsługujący wielu użytkowników marnuje sprzęt, gdy liczy jedno żądanie naraz: decode przy batchu 1 jest ograniczony odczytem wag, a długi prompt jednego użytkownika blokuje tokeny pozostałych.

**Mechanizm.** `extension/llm/batching/` dzieli pracę na trzy warstwy:

1. Scheduler ([#22035](https://github.com/pytorch/executorch/pull/22035)): `DecodeFirstScheduler` „fills a batch with queued decodes first, at most one per session, then spends the leftover token budget on prefill, rotating one chunk per session so a long prompt cannot crowd out a decode”. Scheduler tylko księguje; nie woła executora.
2. Executor ([#22115](https://github.com/pytorch/executorch/pull/22115), [#22534](https://github.com/pytorch/executorch/pull/22534)): sesja to jedna sekwencja off-graph KV cache ([T33](#t33-kv-cache-poza-grafem-rosnący-na-żądanie)), a batch to „one forward carrying every input's tokens end to end on a single axis, with the cache's mask keeping the sequences apart”. Batch szerszy niż metoda dzieli się na kolejne forwardy. `CudaExecutor` ([#23619](https://github.com/pytorch/executorch/pull/23619)) ma statyczne metody `forward_{N}` przechwycone w CUDA graphs i wybiera najmniejszą szerokość, która mieści batch; nadmiarowe wiersze to padding. `NativeExecutor` ([`7886584ee675`](https://github.com/pytorch/executorch/commit/7886584ee6754a2611708e8b7bc64ba6b8d52764)) robi to samo dla `.ptn` na silniku ggml ([T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)): „Storage grows with the cells in use.”
3. Serving ([#23284](https://github.com/pytorch/executorch/pull/23284), [#23546](https://github.com/pytorch/executorch/pull/23546)) z ograniczonymi skrzynkami żądań i prefix cache. [#24624](https://github.com/pytorch/executorch/pull/24624) dodał `--prefix-checkpoint-prompt-end every`: snapshot stanu po końcu każdego promptu, żeby powtórzone albo anulowane żądanie nie liczyło prefillu od nowa. „CUDA snapshots share cells by reference”, a na MLX snapshot kopiuje KV.

**Efekt.**

- PR #24624 (lokalny przebieg, Muse-Glimmer 30B na MLX, powtórzona tura 561 tokenów): „it reused 560 tokens with `every`, 221 with `initial`, and none without the cache, and prefill took 0.6 s, 6.9 s, and 11.4 s.”
- Scheduler i executory: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Statyczne szerokości `forward_{N}` liczą wiersze paddingu. Na MLX każdy snapshot ma własną kopię KV, więc pamięć rośnie z liczbą wpisów. Według #24624 „Greedy outputs after a cache hit can drift late from a full prefill”. Executor wymaga eksportu z off-graph KV cache.

**Jak przenieść do innych silników.** Rozdział na scheduler bez efektów ubocznych, executor z jednym forwardem na wiele sekwencji i serwer pozwala dodać nowy backend przez sam executor. Polityka „najpierw decode, potem kawałki promptów rotacyjnie” chroni opóźnienie tokenów przy długich promptach. Dla modeli hybrydowych snapshot prefiksu musi obejmować stan rekurencyjny i stan konwolucji, a nie tylko KV.

**Przydatność dla unpolar.** Brak. unpolar woła libllama dla jednego elementu naraz na szeregowym executorze, z jedną sekwencją na `llama_decode`, i niczego nie generuje, więc nie ma decode do przeplatania z prefillem. Odpowiednik prefix cache w obrębie procesu już działa: stan elementu jest liczony raz, a pytanie startuje z kopii `llama_memory_seq_cp`. Snapshot zapisany między żądaniami to zapisany stan sekwencji, którego reguły unpolar na iOS zabraniają. Analogiczne funkcje serwera llama.cpp (sloty, continuous batching, prompt cache) raport llama.cpp też ocenia jako brak.

### T59. Speculative decoding: lookahead i DFlash

![T59: Speculative decoding: lookahead i DFlash](pytorch--executorch/t59.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`e1ac7eaf5700`](https://github.com/pytorch/executorch/commit/e1ac7eaf570046a79704a6ccee8c20a5dbbe2954) lookahead decoding na static attention (referencja w Pythonie), [`042eb1a25dfd`](https://github.com/pytorch/executorch/commit/042eb1a25dfd6e23eb9240a182c61407ad986c75) lookahead w C++, [`f35de6520d33`](https://github.com/pytorch/executorch/commit/f35de6520d33f017f571897041b51fd25dd75264) referencja eager dla Core ML, [`b562f3694345`](https://github.com/pytorch/executorch/commit/b562f3694345c17459cde743e2b4ac680f5ab387) poprawka rozmiaru bufora cache, [`82fcf09f775c`](https://github.com/pytorch/executorch/commit/82fcf09f775ccf69c903b4e0d5cfa53199ef654a) DFlash na CUDA: `target_prefill` i SDPA dla małych zapytań, [`98cf058ee88c`](https://github.com/pytorch/executorch/commit/98cf058ee88c9ed49b7059837a07d0f3cb843b8b) DFlash na MLX (Qwen3-4B), [`bb7848800655`](https://github.com/pytorch/executorch/commit/bb78488006559d157cfaac80efd99be3a79dc1b9) blok 16 pozycji i kopia tylko zatwierdzonych wierszy, [`c8ce66c51335`](https://github.com/pytorch/executorch/commit/c8ce66c513358701d89f9f496f9e70a57fc02cfa) weryfikacja na urządzeniu przy dowolnym samplingu, [`8c3f75dfb1d7`](https://github.com/pytorch/executorch/commit/8c3f75dfb1d70ad12161ab3c42b06b7e7a65e8ce) bez osobnego forwardu modelu docelowego między rundami (MLX), [`7452b18a360d`](https://github.com/pytorch/executorch/commit/7452b18a360d8d0f72627cfc1b944e14fa6e153a) DFlash2 w workerze batchingu (CUDA) |
| PR | [#12276](https://github.com/pytorch/executorch/pull/12276), [#12448](https://github.com/pytorch/executorch/pull/12448), [#12491](https://github.com/pytorch/executorch/pull/12491), brak numeru PR (b562f3694345), [#21628](https://github.com/pytorch/executorch/pull/21628), [#20840](https://github.com/pytorch/executorch/pull/20840), [#23896](https://github.com/pytorch/executorch/pull/23896), [#24042](https://github.com/pytorch/executorch/pull/24042), [#25337](https://github.com/pytorch/executorch/pull/25337), [#25843](https://github.com/pytorch/executorch/pull/25843) |
| unpolar | **brak**: unpolar niczego nie generuje; po prefillu czyta logity kodów opcji na ostatniej pozycji, więc nie ma tokenów do zgadywania ani weryfikacji |

**Problem.** Decode przy batchu 1 liczy jeden token na forward i jest ograniczony odczytem wag. Speculative decoding (zgadywanie kilku tokenów naprzód i sprawdzanie ich jednym forwardem modelu docelowego) zamienia kilka forwardów na jeden szerszy, o ile weryfikacja wielu wierszy kosztuje prawie tyle co jednego.

**Mechanizm.**

1. Lookahead (Jacobi z cache n-gramów, [#12276](https://github.com/pytorch/executorch/pull/12276), [#12448](https://github.com/pytorch/executorch/pull/12448)): `StaticAttentionIOManager.lookahead_decode(ngram_size, window_size, n_verifications)` w jednym statycznym forwardzie `input_len` tokenów niesie gałęzie okna lookahead i `n_verifications` kandydackich n-gramów z `NGramCache`, ze specjalną maską i przesunięciami pozycji RoPE. Weryfikacja jest tylko zachłanna i bierze najdłuższą pasującą gałąź. Warunek: `(ngram_size - 1) * (window_size + n_verifications) <= input_len` i pełne logity. Działa na static attention dla NPU i Core ML ([T34](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane)).
2. DFlash ([#20840](https://github.com/pytorch/executorch/pull/20840), [#21628](https://github.com/pytorch/executorch/pull/21628)): mały model draft „predicts an entire block of tokens in a single forward pass over a masked block”, a ukryte stany modelu docelowego są dodawane do projekcji K/V każdej warstwy draftu. [#23896](https://github.com/pytorch/executorch/pull/23896): blok do 16 pozycji (15 propozycji), na hosta trafiają tylko zatwierdzone wiersze. [#24042](https://github.com/pytorch/executorch/pull/24042): wyeksportowana metoda `verify_speculative` robi rejection sampling (akceptacja, gdy u < min(1, p/q)) bez rozgałęzień, przez `torch.where`, i zwraca jedną kopią D2H liczbę zatwierdzonych tokenów, token korekty i kandydatów. [#25337](https://github.com/pytorch/executorch/pull/25337) usunął osobny forward modelu docelowego przed każdą rundą, a [#25843](https://github.com/pytorch/executorch/pull/25843) przeniósł DFlash2 do workera batchingu ([T58](#t58-continuous-batching-executor-i-serving)).
3. Modele hybrydowe: według README `native::gated_delta_rule` z `snapshots` S > 1 trzyma S ostatnich stanów, „for speculative decoding to roll back to”, bo stanu rekurencyjnego nie da się cofnąć jak KV.

**Efekt.**

- PR #20840 (Apple M2, MLX, Qwen3-4B): „verifying a single token (T=1) takes approximately 32 ms, while verifying a block of 16 tokens (T=16) takes approximately 239 ms”, czyli „roughly 7.5× the latency for a 16× larger verification window”; przy akceptacji „chat: 4.17, math: 5.59, code: 6.81” implementacja „is currently slower than baseline greedy decoding for a single-request inference on an Apple M2.”
- PR #25337 (M5 Max, modele Q4_K_M, jedno żądanie, 64 tokeny), efekt usunięcia osobnego forwardu: „DFlash2 | 0 | 7 | 67.08 → 94.85 (+41.4%)” tok/s efektywnego decode; to porównanie dwóch wersji DFlash, nie DFlash wobec decode bez spekulacji.
- Lookahead: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** DFlash wymaga wytrenowanego draftu dla każdego modelu oraz sprzętu, na którym weryfikacja 16 wierszy kosztuje prawie tyle co jednego; M2 tego warunku nie spełnił. Lookahead działa tylko zachłannie i wymaga pełnych logitów. Model hybrydowy potrzebuje dodatkowo snapshotów stanu rekurencyjnego.

**Jak przenieść do innych silników.** Weryfikację i sampling trzymać na urządzeniu i kopiować na hosta tylko zatwierdzone tokeny. Przed wdrożeniem zmierzyć czas forwardu dla T = 1 i T = 16 na docelowym sprzęcie, jak zrobił PR #20840: to rozstrzyga, czy spekulacja ma szansę się opłacić.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów: liczy prefill elementu i pytania, a potem softmax float32 po logitach kodów opcji na ostatniej pozycji. Nie ma więc czego zgadywać ani weryfikować. Raport llama.cpp ocenia tamtejsze odpowiedniki (lookahead, n-gramy, model draft) tak samo.

### T60. Sampling: tańszy sampler na CPU i sampling w grafie

![T60: Sampling: tańszy sampler na CPU i sampling w grafie](pytorch--executorch/t60.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`e2ca877e788d`](https://github.com/pytorch/executorch/commit/e2ca877e788d67790886c9a95d7dff746588ecee) mnożenie przez odwrotność temperatury, [`c9e7714f906e`](https://github.com/pytorch/executorch/commit/c9e7714f906eabbcaed5cd76748c707c07d699f4) `std::sort` zamiast `qsort` w top-p, [`079799cccf8d`](https://github.com/pytorch/executorch/commit/079799cccf8d77c015e8cbdf714c6a5e40a3adbb) metoda `sampler` na urządzeniu przy temperaturze 0, [`c1731fda3990`](https://github.com/pytorch/executorch/commit/c1731fda399028f10135fafc90a9ba2d5ed77a5a) Gumbel-max w forwardzie na CUDA, [`a6bfb3ecf8a0`](https://github.com/pytorch/executorch/commit/a6bfb3ecf8a09392e7de966200c0d059b49b43c0) jeden trwały `Sampler` w runnerze, [`42ee32d5a75a`](https://github.com/pytorch/executorch/commit/42ee32d5a75addf73678d597784833d979447fbc) Gumbel-max w `.pte` na MLX, [`035b45a8f0a4`](https://github.com/pytorch/executorch/commit/035b45a8f0a4599928ec18b4207605499bf8a2ac) top-k w samplingu MLX, [`4dede3295842`](https://github.com/pytorch/executorch/commit/4dede3295842c824dde66bbbfc74a294755cd2f0) dwuetapowy argmax w samplerze na urządzeniu |
| PR | [#4656](https://github.com/pytorch/executorch/pull/4656), [#4644](https://github.com/pytorch/executorch/pull/4644), [#16888](https://github.com/pytorch/executorch/pull/16888), [#18844](https://github.com/pytorch/executorch/pull/18844), [#19351](https://github.com/pytorch/executorch/pull/19351), [#20454](https://github.com/pytorch/executorch/pull/20454), [#20564](https://github.com/pytorch/executorch/pull/20564), [#25688](https://github.com/pytorch/executorch/pull/25688) |
| unpolar | **brak**: unpolar nie próbkuje; po prefillu czyta kilka logitów kodów opcji na ostatniej pozycji i sam liczy po nich softmax float32 |

**Problem.** Sampler na CPU przy każdym tokenie przechodzi po całym słowniku (np. 128 256 pozycji w PR #4644): dzieli przez temperaturę, liczy softmax i sortuje kandydatów top-p. Gdy model liczy na GPU, dochodzi kopia całego wektora logitów na hosta w każdym kroku.

**Mechanizm.**

1. Sampler CPU (`extension/llm/sampler/sampler.cpp`): [#4656](https://github.com/pytorch/executorch/pull/4656) trzyma `inv_temperature_` i mnoży zamiast dzielić każdy logit. [#4644](https://github.com/pytorch/executorch/pull/4644) zamienił `qsort` z komparatorem C na `std::sort` z lambdą. W HEAD top-p najpierw odrzuca kandydatów poniżej `(1 - topp) / (n - 1)`, a dopiero resztę sortuje; top-k używa `std::partial_sort`. [#19351](https://github.com/pytorch/executorch/pull/19351): `TextDecoderRunner` trzyma jeden `Sampler` zamiast tworzyć go na każdy token.
2. Sampling w grafie: [#16888](https://github.com/pytorch/executorch/pull/16888) przy temperaturze 0 uruchamia wyeksportowaną metodę `sampler` (modele ASR na CUDA), bo „we don't have to copy logits from device to CPU”. [#18844](https://github.com/pytorch/executorch/pull/18844) wbudował w forward Gumbel-max: `argmax(logits / T + g)` z szumem Gumbela z shimu `rand`, z temperaturą jako tensorem wejściowym, więc z GPU wychodzi tylko id tokenu. To warunek CUDA graphs, w których wszystko zależne od danych musi zostać na urządzeniu ([T53](#t53-delegat-cuda-aotinductor-wagi-w-ptd-mały-narzut-hosta-i-cuda-graphs)).
3. [#20454](https://github.com/pytorch/executorch/pull/20454) przeniósł Gumbel-max do `.pte` dla MLX z nowym węzłem `RandomBitsNode`, „avoiding the per-step logits copy to host and the host-side softmax+multinomial”; [#20564](https://github.com/pytorch/executorch/pull/20564) dodał top-k jako dodatkową maskę progową. [#25688](https://github.com/pytorch/executorch/pull/25688): dwuetapowy argmax (szczegóły tylko w wewnętrznym diffie).

**Efekt.**

- PR #4644 (log urządzenia QNN, słownik 128256): „sampling took 47.523000 ms” → „sampling took 36.823000 ms”; „before the change, end to end latency is 149 ms”, po zmianie „116 ms”.
- PR #18844 (CUDA): „Decode performance increases from 113.8 token/s to 119.5 token/s”.
- #4656, #19351, #20454, #20564, #25688: commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Sampling w grafie potrzebuje źródła losowości w runtime (`RandomBitsNode`, shim `rand`) i liczenia w FP32: w BF16 „rounds the ~1.0 clamp up → log(0)=-inf → poisons argmax” (#20454). Parametry samplera stają się częścią eksportu; top-k na MLX wymagał zmiany op i loweringu. W samplerze CPU top-p i top-k nadal alokują tablicę kandydatów przy każdym wywołaniu (TODO w HEAD).

**Jak przenieść do innych silników.** Gdy model liczy na GPU, sampling (Gumbel-max albo argmax) powinien być ostatnim węzłem grafu, żeby na hosta wracał jeden token. Na CPU tani zysk daje odcięcie kandydatów progiem przed sortowaniem i unikanie dzielenia oraz alokacji na każdy token.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tekstu i nie próbkuje: po prefillu pytania bierze logity kodów opcji z ostatniej pozycji i liczy po nich softmax float32 z temperaturą kalibracji. Nie ma ani pętli tokenów, ani kopii z GPU na iOS. Raport llama.cpp ocenia łańcuch samplerów i sampling na backendzie tak samo. Bliską, przydatną ideą jest liczenie tylko logitów, które się czyta ([T8](#t8-logits-tylko-dla-ostatniego-tokenu)).

### T61. Rozmiar binarki i stały narzut runtime

![T61: Rozmiar binarki i stały narzut runtime](pytorch--executorch/t61.svg)

| | |
| --- | --- |
| Kategoria | `build` |
| Commity | [`2570eec34c20`](https://github.com/pytorch/executorch/commit/2570eec34c20db3aad6d06ba06cae304c58d39e1) selektywny build typów danych, [`6d04257b0717`](https://github.com/pytorch/executorch/commit/6d04257b071742ce6d799f24b88276c35081268f) opcja `-Os` dla release, [`607d4a3ee58d`](https://github.com/pytorch/executorch/commit/607d4a3ee58df48b703047d68053b6662d498f84) typ obliczeń zamiast instancji na każdy typ, [`3a1538a4efc3`](https://github.com/pytorch/executorch/commit/3a1538a4efc35aec2e35401d7612f98adf7ab78d) `-O2` dla operacji portable, [`3b458a7d4bd2`](https://github.com/pytorch/executorch/commit/3b458a7d4bd20f2dc8f3368694163eb760e67406) revert `-O2`, [`94dca7a598ae`](https://github.com/pytorch/executorch/commit/94dca7a598aed65e44b04fbab52504a96a878da2) zwarta mapa napisów tokenizera, [`4fe7367adfaa`](https://github.com/pytorch/executorch/commit/4fe7367adfaa592c492930025d06a37ba994daff) `dtype_util` bez kopii per operacja, [`096b346699db`](https://github.com/pytorch/executorch/commit/096b346699db3fdba580daf57986cd4e9a1626dc) revert, [`80752f410158`](https://github.com/pytorch/executorch/commit/80752f410158e320774edb6f51d2fc0703f4c2df) ponowne wprowadzenie, [`1143673a0d43`](https://github.com/pytorch/executorch/commit/1143673a0d4362c1fe88c199211859bc77751614) bez tablic unwind, [`6a1788b9d947`](https://github.com/pytorch/executorch/commit/6a1788b9d947dfd1bdfcbecdadf04fdd2d102e23) tablica kerneli `constexpr` bez inicjalizatora statycznego, [`ad2f500c1693`](https://github.com/pytorch/executorch/commit/ad2f500c1693c5754414da25dc5627b685f9335e) rejestr kerneli na miarę selekcji |
| PR | [#1021](https://github.com/pytorch/executorch/pull/1021), [#2009](https://github.com/pytorch/executorch/pull/2009), [#6007](https://github.com/pytorch/executorch/pull/6007), [#6588](https://github.com/pytorch/executorch/pull/6588), [#6618](https://github.com/pytorch/executorch/pull/6618), [#9113](https://github.com/pytorch/executorch/pull/9113), [#9842](https://github.com/pytorch/executorch/pull/9842), [#10410](https://github.com/pytorch/executorch/pull/10410), [#10490](https://github.com/pytorch/executorch/pull/10490), [#17906](https://github.com/pytorch/executorch/pull/17906), [#17909](https://github.com/pytorch/executorch/pull/17909), [#19118](https://github.com/pytorch/executorch/pull/19118) |
| unpolar | **częściowa**: rozmiar kodu nie skraca czasu elementu ani nie zmniejsza piku, ale zwarta mapa tokenizera (16078928 → 2623343 bajtów w PR #9113) celuje w ten sam rodzaj pamięci co pozycja „vocabulary” 14,7 MB z ledgera iOS |

**Problem.** ExecuTorch ma działać od mikrokontrolerów po telefony, a aplikacje mobilne liczą każdy kilobajt binarki. Kernele z makrami `ET_SWITCH_*` tworzą osobną instancję dla każdej kombinacji typów wejść i wyjścia. Do tego dochodzi stały narzut runtime poza tensorami: rejestr kerneli, metadane i tokenizer.

**Mechanizm.**

1. Selektywny build: codegen rejestruje tylko operacje z listy (z yaml albo wprost z pliku `.pte`), a selektywny build typów ([#1021](https://github.com/pytorch/executorch/pull/1021)) generuje nagłówek, przez który gałęzie `ET_SWITCH` dla nieużywanych typów znikają z kompilacji. [#19118](https://github.com/pytorch/executorch/pull/19118) wymiarowuje rejestr kerneli z tej samej listy (`EXECUTORCH_SELECTED_MAX_KERNEL_NUM`).
2. Mniej instancji szablonów: typ promocji liczony w czasie kompilacji, jeden typ obliczeń `CTYPE_COMP` ([#6007](https://github.com/pytorch/executorch/pull/6007)) i konwersje wejść i wyjść przez wskaźniki funkcji zamiast instancji na każdą trójkę typów. Pomocnicze funkcje `dtype_util` nie są kopiowane per operacja, gdy selektywny build typów jest wyłączony ([#9842](https://github.com/pytorch/executorch/pull/9842), revert [#10410](https://github.com/pytorch/executorch/pull/10410), powrót [#10490](https://github.com/pytorch/executorch/pull/10490)). Ścieżka dla jednego typu danych ([T26](#t26-wektoryzacja-i-szybkie-ścieżki-indeksowania-w-kernelach-portable)) świadomie oddaje część rozmiaru za szybkość ([#10491](https://github.com/pytorch/executorch/pull/10491): portable „1796928” → „1889792” bajtów).
3. Flagi: `EXECUTORCH_OPTIMIZE_SIZE` daje `-Os` ([#2009](https://github.com/pytorch/executorch/pull/2009); domyślnie wyłączone, wtedy `-O2`), a z nim `-fno-asynchronous-unwind-tables -fno-unwind-tables` ([#17906](https://github.com/pytorch/executorch/pull/17906), bezpieczne, bo „ExecuTorch already builds with -fno-exceptions”). Do tego wycinanie logów, ukryta widoczność symboli, `-dead_strip` i ThinLTO na żądanie ([#24001](https://github.com/pytorch/executorch/pull/24001)).
4. Stały narzut: konstruktory `Kernel` jako `constexpr` umieszczają tablicę operacji prim w `.data.rel.ro` zamiast budować ją inicjalizatorem statycznym ([#17909](https://github.com/pytorch/executorch/pull/17909)). [#9113](https://github.com/pytorch/executorch/pull/9113) zastąpił dwie odwrotne `std::unordered_map` tokenizera tiktoken jedną `StringIntegerMap` ze wspólnym buforem danych i wpisami zmiennej długości.

**Efekt.**

- PR #2009: `size_test` po strip „56360” → „48168” bajtów.
- PR #6007: „add: 21K -> 18K / clamp: 28K -> 23K / where: 16K -> 12K”.
- PR #10490 (Mac): portable `size_test_all_ops` bez strip „2150960” → „1796928” bajtów.
- PR #17906: „Reduces stripped size_test by 8,192 bytes (14.6%) and stripped size_test_all_ops by 143,360 bytes (8.6%).”
- PR #19118: rejestr „drops from 48000 B (2000 slots) to 840 B (35 slots)”.
- PR #9113 (aarch64 Android): „string integer map size = 2623343”, „unordered map size = 16078928”, czyli „~6x improvement”.

**Koszty i ograniczenia.** Binarka z selektywnym buildem uruchomi tylko wybrane operacje i typy. `-O2` dla bibliotek operacji cofnięto „due to app size regression” (PR #6618), więc szybkość i rozmiar wybiera się per produkt. Bez tablic unwind: „Can't run gdb / Can't run perf tooling”. `-Oz` blokuje inlining pomocników SIMD, dopóki nie są wymuszone ([#5247](https://github.com/pytorch/executorch/pull/5247)). Katalogu `extension/llm/tokenizer/` z #9113 nie ma w HEAD; tokenizer jest teraz submodułem `extension/llm/tokenizers`.

**Jak przenieść do innych silników.** Rejestrować tylko operacje i typy używanego modelu, liczyć w jednym typie obliczeń z konwersją na krawędziach, tablice stałe budować w czasie kompilacji. Słownik tokenizera trzymać w jednym buforze z indeksami w obu kierunkach zamiast dwóch map z kopiami napisów.

**Przydatność dla unpolar.** Częściowa. Rozmiar binarki nie jest budżetem unpolar, a selektywny build i flagi rozmiaru nie skracają elementu (`-Os` może go wydłużyć). Interpretacja: strony kodu są czyste i mapowane z pliku, więc `phys_footprint` ich nie liczy. Przenosi się część o stałym narzucie. Pozycja „vocabulary” 14,7 MB to jeden ze znanych celów ledgera iOS. W b12110 `llama_vocab` trzyma tekst tokenu w `id_to_token` i drugi raz jako klucz `token_to_id`, a do tego `bpe_ranks` i `cache_token_to_piece`. To ten sam problem co w tiktoken przed #9113: dwie struktury z kopiami tych samych napisów. Kroki:

1. Rozłożyć 14,7 MB: na iPhone Air zmierzyć w trzech świeżych procesach `phys_footprint` przed i po `llama_model_load_from_file` z `vocab_only = true` dla `pico-t` (ten sam pomiar proponuje raport llama.cpp przy tokenizerze).
2. Jeśli większość to struktury słownika, karta O12: w kopii llama.cpp jeden bufor tekstów tokenów, a `token_to_id` jako indeks do niego (wzór `StringIntegerMap`). Zmierzyć pik `phys_footprint` i ms na element w trzech świeżych procesach; id tokenów i odczyty muszą być identyczne.

## Ślepe zaułki i regresje

- **Domyślne włączenia cofane po awariach.** Pula wątków na rdzeniach wydajnościowych ([`72d50b2fc005`](https://github.com/pytorch/executorch/commit/72d50b2fc0059ec2887915cec99a529ff24ef88f)) wróciła revertem po czterech dniach: „Seeing crashes in macos unittest job.” ([`750cba7321e6`](https://github.com/pytorch/executorch/commit/750cba7321e6f21bb85819d27241e40aff4bf461)). Przyczyną były dwie kopie pthreadpool w procesie, których symbole toolchain Apple oznaczał jako weak ([`1da530df8539`](https://github.com/pytorch/executorch/commit/1da530df8539611b0ff23013e6bc5b78c69dfc52)). Wspólny workspace XNNPACK wyłączono domyślnie po crashu przy zwalnianiu delegata ([`ce767cbed1e5`](https://github.com/pytorch/executorch/commit/ce767cbed1e5ef105a91a993f42253b6c8ceeded): „This change will increase ET memory usage”). Opcję trybów workspace wycofano w [`e9e868cfc54c`](https://github.com/pytorch/executorch/commit/e9e868cfc54cd667fdf7c8fd34ff2d99def6408b) i wprowadzono ponownie w [`a523306de447`](https://github.com/pytorch/executorch/commit/a523306de447359d51e5df1413c72a1b3ba4dc25), a globalny mutex nad XNNPACK cofnięto w [`ba6074c3868a`](https://github.com/pytorch/executorch/commit/ba6074c3868abb8f602a22565445b52f8b5bdfb1) z powodu regresji opóźnień ([T10. Wątki tylko na rdzeniach wydajnościowych](#t10-wątki-tylko-na-rdzeniach-wydajnościowych), [T15. Wspólny workspace XNNPACK dla wszystkich delegatów](#t15-wspólny-workspace-xnnpack-dla-wszystkich-delegatów)). Lekcja: domyślne ustawienia współdzielenia i wątków wymagają testów zwalniania i wielu modeli w jednym procesie, nie tylko benchmarku.
- **KleidiAI czekało 9 miesięcy na włączenie.** Pierwszy pomiar dał „~+68% Perf Improvement on Prefill, ad ~-13% regression on Decode” i prawie dwukrotnie dłuższe ładowanie, więc flaga została wyłączona ([`065d480842fb`](https://github.com/pytorch/executorch/commit/065d480842fb19a3fb27ca160ec9e5a5200542ab)), aż do [`54813d9898ac`](https://github.com/pytorch/executorch/commit/54813d9898ac25f02bb632633cde2270bed413c2). Opcję wyłączenia pakowanego LHS dodano ([`b50c57116631`](https://github.com/pytorch/executorch/commit/b50c5711663182a584b621096039249e18ed1cec)) i cofnięto bez podania powodu ([`4d7366965ae7`](https://github.com/pytorch/executorch/commit/4d7366965ae70f7a1ad1eae24f1dcc628cb461f9)) ([T3. KleidiAI w XNNPACK: kwantyzacja aktywacji prosto do pakowanego układu (QP8) i SME2](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2)).
- **Poprawność przed szybkością w attention.** Fused `sdpa_with_kv_cache` wyłączono, bo dawał „wrong result after prefill” ([`5d58203f4fb9`](https://github.com/pytorch/executorch/commit/5d58203f4fb93f773553c55dbb32c8d19cb8d801)). OpenBLAS w `parallel_for` liczył źle, bo „is not thread safe”, co skończyło się przejściem na Eigen ([`95e7aa3a6412`](https://github.com/pytorch/executorch/commit/95e7aa3a6412c242758003b905638f4add01ad86)). Pierwsza wersja pomijania zamaskowanych kluczy wróciła revertem tego samego dnia ([`a33ac10541b9`](https://github.com/pytorch/executorch/commit/a33ac10541b9d2de5f95bde4f16cfe6c2fbff1fc)), a przybliżony softmax FlashDecoding++ dawał NaN-y na Voxtralu ([`d58fc25588bb`](https://github.com/pytorch/executorch/commit/d58fc25588bbfc907bcbe5ef074f93171e67064e)) ([T5. Flash attention na CPU w custom op custom_sdpa](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa), [T22. Pomijanie zamaskowanych kluczy w SDPA na CPU](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu), [T54. Triton SDPA: pomijanie bloków w prefillu i split-K w decode](#t54-triton-sdpa-pomijanie-bloków-w-prefillu-i-split-k-w-decode)).
- **Szybkość kontra rozmiar aplikacji.** `-O2` dla bibliotek operatorów cofnięto „due to app size regression” ([`3b458a7d4bd2`](https://github.com/pytorch/executorch/commit/3b458a7d4bd20f2dc8f3368694163eb760e67406)). Domyślne wydzielanie segmentu stałych cofano dwa razy, w tym z powodu „ios_test.sh to fail” ([`842acfce594d`](https://github.com/pytorch/executorch/commit/842acfce594dc203bc140f4ca12333b4c8aa31d1)), zanim weszło w [`1711bbcadc1d`](https://github.com/pytorch/executorch/commit/1711bbcadc1d90555a86c251ea82445689c1f7fd) ([T61. Rozmiar binarki i stały narzut runtime](#t61-rozmiar-binarki-i-stały-narzut-runtime), [T12. Wagi w osobnych segmentach i zwalnianie surowych wag po packingu](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu)).
- **Zmiany planu pamięci są ryzykowne.** Domyślny `ConstraintBasedSymShapeEvalPass` wycofano w 2023 r. ([`2a157887ced5`](https://github.com/pytorch/executorch/commit/2a157887ced54f07f3d94cfdbe377028b6487e75)) i przywrócono po dziewięciu miesiącach ([`f65531bc1218`](https://github.com/pytorch/executorch/commit/f65531bc12182099835c2844442cf029fdfa2caf)). Poprawka aliasów i czasów życia wyników in-place wróciła revertem ([`9c3bcd80eb55`](https://github.com/pytorch/executorch/commit/9c3bcd80eb5539d81b598773e3277a58e8a41460)) i weszła ponownie dzień później ([`541a2fab6219`](https://github.com/pytorch/executorch/commit/541a2fab62195a2212fcf16afe152358ae4feb11)) ([T18. Planowanie kształtów dynamicznych po górnym ograniczeniu](#t18-planowanie-kształtów-dynamicznych-po-górnym-ograniczeniu), [T17. Operacje in-place i widoki bez kopii w planie pamięci](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci)).
- **Kernele, które pomagają jednej fazie, a szkodzą drugiej.** Dekwantyzacja V i BLAS w quantized SDPA „improves prefill to 121 from 80 but degrades decode” ([`8d8f677ee043`](https://github.com/pytorch/executorch/commit/8d8f677ee043829faca80306d501e620f5a5ad67)), co rozwiązał podział po liczbie wierszy ([`4022ff142a53`](https://github.com/pytorch/executorch/commit/4022ff142a5392aa5197e05f4dfe85d356f742bf)). Dwa partitionery XNNPACK „Helps prefill ~20%, hurts decode ~7%” ([T23. KV cache int8 i quantized SDPA na CPU](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu), [T19. Partycjonowanie grafu do XNNPACK](#t19-partycjonowanie-grafu-do-xnnpack)).
- **Porzucone ścieżki.** Delegat MPS usunięto jako przestarzały ([`fd677f301837`](https://github.com/pytorch/executorch/commit/fd677f3018371566b25372f05d401d02351388f9)) na rzecz backendu Metal przez AOTInductor i delegata MLX ([T41. Backend Metal (AOTInductor): commitAndContinue, pula buforów i kernele z MLX](#t41-backend-metal-aotinductor-commitandcontinue-pula-buforów-i-kernele-z-mlx)). Kernele torchao przestały być budowane domyślnie ([`e81727ab39b9`](https://github.com/pytorch/executorch/commit/e81727ab39b9e3b3a5f34a5d55a7cc16cc7887d3)) ([T28. Kernele niskobitowe torchao: linear 1–8 bit i MoE FFN](#t28-kernele-niskobitowe-torchao-linear-18-bit-i-moe-ffn)). Wspólny KV cache dla wszystkich metod na CUDA dawał „garbage output” i stał się opcją ([`875f7c801980`](https://github.com/pytorch/executorch/commit/875f7c801980035d3e9e0793a3a3c70ff32d3537)) ([T16. Wspólny stan i areny pamięci między metodami prefill i decode](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode)).
- **Kernel GDN.** Pierwszy fused op rekurencji cofnięto („Broke some stuff internally”, [`0852840b3328`](https://github.com/pytorch/executorch/commit/0852840b3328d1e37506bb2340c178c9e30b1995)), a dwa przejścia po stanie cofnięto przez błąd w pliku BUCK benchmarku, nie w kernelu ([`0fc1f61aa9ce`](https://github.com/pytorch/executorch/commit/0fc1f61aa9ce1a1bbefd1cc21cae2fbacdbf1c5b)). Forma chunked bez strażnika dawała NaN przy małym decay ([`2a64e2d74660`](https://github.com/pytorch/executorch/commit/2a64e2d746607ebc8f99d44f70a841a35b5481dd)) ([T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill)).

## Lekcje dla innych silników

1. **Kernel chunked dla warstw liniowej attention, z osobną ścieżką decode i strażnikiem zakresu `exp`** (silniki lokalne CPU i mobilne z modelami hybrydowymi). Daje równoległość po tokenach w prefillu, a koszt to inne zaokrąglenia i potrzeba fallbacku ([T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill)).
2. **Pamięć planowana przed uruchomieniem** (każdy silnik ze statycznym grafem, szczególnie mobilny): greedy po czasie życia, in-place i widoki zamiast kopii, wspólne areny między metodami. Szczyt pamięci jest wtedy znany przy eksporcie ([T1. Planowanie pamięci AOT: greedy z reużyciem buforów po czasie życia](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia), [T17. Operacje in-place i widoki bez kopii w planie pamięci](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci), [T16. Wspólny stan i areny pamięci między metodami prefill i decode](#t16-wspólny-stan-i-areny-pamięci-między-metodami-prefill-i-decode)).
3. **Wagi jako czyste strony pliku** (iOS i każda platforma, która liczy tylko brudną pamięć): mmap z podpowiedziami dla jądra. Jeśli wagi trzeba przepakować, to do pliku `MAP_SHARED` z `MS_SYNC` ([T13. Ładowanie programu: File, mmap, mlock, madvise i F_RDADVISE](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise), [T14. Cache spakowanych wag XNNPACK: wspólny dla metod, w pliku MAP_SHARED poza phys_footprint](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint)).
4. **Liczba wątków równa liczbie rdzeni wydajnościowych** (telefony i Apple Silicon ze statycznym podziałem pracy) ([T10. Wątki tylko na rdzeniach wydajnościowych](#t10-wątki-tylko-na-rdzeniach-wydajnościowych)).
5. **Liczenie tylko tego, co potrzebne na wyjściu**: logits ostatniego tokenu, attention tylko po kluczach, które nie są zamaskowane (wszystkie silniki, największy zysk przy dużym słowniku i statycznych kształtach) ([T8. Logits tylko dla ostatniego tokenu](#t8-logits-tylko-dla-ostatniego-tokenu), [T22. Pomijanie zamaskowanych kluczy w SDPA na CPU](#t22-pomijanie-zamaskowanych-kluczy-w-sdpa-na-cpu), [T39. Pozycje liczone na hoście: attention tylko po otwartym zakresie kluczy](#t39-pozycje-liczone-na-hoście-attention-tylko-po-otwartym-zakresie-kluczy)).
6. **Sprawdzanie wektoryzacji na każdym toolchainie**: pętla, którą Clang dla Androida wektoryzuje, na iOS może zostać skalarna ([T9. Gated DeltaNet na CPU: dwa przejścia po stanie w decode i chunkowany prefill](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill), [T26. Wektoryzacja i szybkie ścieżki indeksowania w kernelach portable](#t26-wektoryzacja-i-szybkie-ścieżki-indeksowania-w-kernelach-portable)).
7. **Lowering do wzorców, które backend już fuzjuje** (silniki budowane na ggml lub innej bibliotece kerneli): kształt grafu decyduje, czy zadziałają fuzje i szybkie kernele ([T35. Fuzje wzorców LLM: SwiGLU, RMSNorm, RoPE i update_cache z SDPA](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa), [T36. ExecuTorch Native z silnikiem ggml: graf budowany raz, wspólne stałe, stan i compute bufory](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory)).
8. **Ograniczanie szczytu w leniwych runtime'ach**: zwalnianie pośrednich tensorów po ostatnim użyciu i bariery ewaluacji po budżecie bajtów (MLX, runtime'y GPU z leniwą ewaluacją) ([T42. Delegat MLX: ograniczanie szczytu phys_footprint](#t42-delegat-mlx-ograniczanie-szczytu-phys_footprint)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `8710ed343689`; jednostką jest commit squash albo zmergowany pull request.
- Pominięte automatycznie: 2856 commitów (2823 zmieniających tylko docs, CI lub testy i 33 puste). Pozostałe 12909 przejrzało po tytule i katalogach ośmiu subagentów, po ok. 1614 wierszy każdy. Wybrali 2766 kandydatów, a 4 commity Gated DeltaNet dodałem ręcznie. 1295 kandydatów ma oznaczenie wątpliwości.
- Kandydaci zostali podzieleni na 9 grup tematycznych. Ok. 380 commitów przeczytano w całości (komunikat, opis PR, diff, w razie potrzeby kod w HEAD), a dalsze ok. 250 po komunikacie i opisie PR. Przypisanie pozostałych kandydatów do technik opiera się na tytule.
- Tabela niżej wymienia commity cytowane w tabelach technik. Ponieważ kandydatów jest ponad 1500, dalsze commity są policzone per technika i per kategoria.
- Czego analiza nie obejmuje: kodu bibliotek zewnętrznych (XNNPACK, KleidiAI, vendorowany ggml, MLX), z wyjątkiem zmian przez commity ExecuTorch; wewnętrznych diffów Meta (numery D…), do których prowadzą opisy; opisów PR z ghstack, które są puste (mechanizm odczytany wtedy z diffu). Żadnego pomiaru nie powtórzył autor analizy: liczby pochodzą z commitów i PR, z ich sprzętem i modelami.
- Klon jest częściowy (`--filter=blob:none`). Triage wymagał wyłączenia `gc.auto` i `maintenance.auto` w klonie, bo automatyczne scalanie packów w tle przerywało `git log` dociągający bloby.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2023-08-23 | [`b2b9766bec8d`](https://github.com/pytorch/executorch/commit/b2b9766bec8d91f828b8e83339c3de65d049ef6f) | `quantization` | add preprocessor flag for enabling dq linear in runtime (#66) | T2 |
| 2023-09-13 | [`192da3660a76`](https://github.com/pytorch/executorch/commit/192da3660a7604b09b226a3cb5771dbb5648e560) | `kernels` | Use optimized library if op available (#324) | T25 |
| 2023-09-18 | [`0f3d42f2671a`](https://github.com/pytorch/executorch/commit/0f3d42f2671a808f286007c619a26dbc6dfc7c79) | `memory` | Constraint based upper bound memory planning. (#264) | T18 |
| 2023-10-05 | [`ef97148455ab`](https://github.com/pytorch/executorch/commit/ef97148455abcd384fd7989c2828b7a05e1e7ff4) | `hardware-backends` | Qualcomm AI Engine Direct Backend (#490) | T49 |
| 2023-10-06 | [`78197a308ab5`](https://github.com/pytorch/executorch/commit/78197a308ab539a8e75cb1697740dc12d95bf07a) | `hardware-backends` | Initial framework of an ethos-u runtime backend #3 (#659) | T49 |
| 2023-10-11 | [`14715f67ae8a`](https://github.com/pytorch/executorch/commit/14715f67ae8aded18c18757d433246eab1696157) | `memory` | Change default memory planning algorithm to greedy. (#830) | T1 |
| 2023-10-14 | [`286aaccd23ca`](https://github.com/pytorch/executorch/commit/286aaccd23ca0e52fe11e6171525af9c048f58bf) | `hardware-backends` | CoreML delegate changes (#753) | T40 |
| 2023-10-19 | [`2570eec34c20`](https://github.com/pytorch/executorch/commit/2570eec34c20db3aad6d06ba06cae304c58d39e1) | `build` | Generate selective_mobile_ops.h file for executorch (#1021) | T61 |
| 2023-11-06 | [`c226e6f37f1f`](https://github.com/pytorch/executorch/commit/c226e6f37f1f6adfe8aa493cd493667b32e34507) | `graphs-compilation` | Add constant prop pass (#1146) | T21 |
| 2023-11-14 | [`3e9993011132`](https://github.com/pytorch/executorch/commit/3e9993011132f3bb751b338eb9d1b7e9e355ca6e) | `loading-startup` | hash constant buffer to improve deduplication performance (#1185) | T30 |
| 2023-11-20 | [`98862f293421`](https://github.com/pytorch/executorch/commit/98862f2934211d836530527639899c136639b90a) | `memory` | reset temp allocator (#1207) | T29 |
| 2023-11-21 | [`22591bd32c82`](https://github.com/pytorch/executorch/commit/22591bd32c8268b533724a95eacd62f83a3d27a5) | `memory` | Allow allocate via temp allocator in backend.execute (#1187) | T29 |
| 2023-11-30 | [`d707966baa8f`](https://github.com/pytorch/executorch/commit/d707966baa8fd15bf5a85b8c602d39ede96bdda1) | `loading-startup` | Add constant_segment to schema (#1305) | T12 |
| 2023-12-12 | [`83ad15a43a03`](https://github.com/pytorch/executorch/commit/83ad15a43a03b57e4a5940c5290711081393db7c) | `memory` | Update memory plan default to use ConstraintBased instead of HintBased (#1399) | T18 |
| 2023-12-18 | [`2a157887ced5`](https://github.com/pytorch/executorch/commit/2a157887ced54f07f3d94cfdbe377028b6487e75) | `memory` | Back out "Update memory plan default to use ConstraintBased instead of HintBased" (#1424) | T18 |
| 2024-01-09 | [`52a4cecf215a`](https://github.com/pytorch/executorch/commit/52a4cecf215aa773c3368b5bbd4738e8efa46b31) | `graphs-compilation` | linear fused relu in xnnpack delegate (#1551) | T20 |
| 2024-01-18 | [`927e2a128716`](https://github.com/pytorch/executorch/commit/927e2a12871669487a7e59c3e9dcf6461fd16023) | `kv-cache` | Add kvcache to llama2 (#1619) | T6 |
| 2024-01-22 | [`842acfce594d`](https://github.com/pytorch/executorch/commit/842acfce594dc203bc140f4ca12333b4c8aa31d1) | `loading-startup` | Back out "Extract constants to segment by default" (#1667) | T12 |
| 2024-01-23 | [`70679da50f05`](https://github.com/pytorch/executorch/commit/70679da50f05b85ef0dd8016689bdbb7123584bf) | `quantization` | Add DQLinear with 4bit weights (#1664) | T2 |
| 2024-01-26 | [`2b4e07805d35`](https://github.com/pytorch/executorch/commit/2b4e07805d35f061c1e50d7b722b2515b446a2a3) | `kernels` | Matmul kernels: op_mm, op_bmm (#1721) | T25 |
| 2024-02-02 | [`e9737d0ff470`](https://github.com/pytorch/executorch/commit/e9737d0ff47000380ba06489fdcfcfc20e659885) | `quantization` | Groupwise Embedding table quantization (#1815) | T27 |
| 2024-02-06 | [`638bc0a61821`](https://github.com/pytorch/executorch/commit/638bc0a61821a8e5e7b3497d34640b049fbec040) | `quantization` | embedding quantization (#1782) | T27 |
| 2024-02-07 | [`fd584606b6d2`](https://github.com/pytorch/executorch/commit/fd584606b6d2308373b2160ad118a5b9d87f33c4) | `quantization` | Revert D53247301: Set 'fold_quantize' to True in 'convert_pt2e' | T51 |
| 2024-02-09 | [`65eee43a4a9c`](https://github.com/pytorch/executorch/commit/65eee43a4a9cb8af13861ef3877af1ecb3af0128) | `quantization` | Groupwise quantized embedding (#1864) | T27 |
| 2024-02-09 | [`a9439586f09f`](https://github.com/pytorch/executorch/commit/a9439586f09ff30f6605edf418973ea60cd21e87) | `quantization` | Add int8 per token dynamic activaiton quant and int4 weight quant for llama2 in executorch (#1904) | T4 |
| 2024-02-09 | [`f7ce83cbd493`](https://github.com/pytorch/executorch/commit/f7ce83cbd493a6fab1f7591d429590c9e057eb21) | `quantization` | Set 'fold_quantize' to True in 'convert_pt2e' (#1882) | T51 |
| 2024-02-13 | [`1711bbcadc1d`](https://github.com/pytorch/executorch/commit/1711bbcadc1d90555a86c251ea82445689c1f7fd) | `loading-startup` | Add segment alignment option to export.py, default constant_segment to True (#1965) | T12 |
| 2024-02-14 | [`df2074229c48`](https://github.com/pytorch/executorch/commit/df2074229c489af1f54c0aea31e8c9cfffedbbd2) | `quantization` | Duplicate dynamic quant chain (#1867) | T2 |
| 2024-02-15 | [`75aa0b45c4ff`](https://github.com/pytorch/executorch/commit/75aa0b45c4ff48537496872e3228da9438961131) | `loading-startup` | MmapDataLoader can handle non-page-aligned offsets (#1975) | T12, T13 |
| 2024-02-16 | [`5c6cefcc9b76`](https://github.com/pytorch/executorch/commit/5c6cefcc9b7646c151df86d26ad26af93ac3fe85) | `quantization` | Use custom cpp op for packing 4 bit weights (#1899) | T2 |
| 2024-02-20 | [`a704dd649ad8`](https://github.com/pytorch/executorch/commit/a704dd649ad8c8483b54765aee9184ac496f62a6) | `kv-cache` | Inject Inplace Copies into Graph for Mutable Bufers (#1995) | T6 |
| 2024-02-22 | [`7973d7a5b967`](https://github.com/pytorch/executorch/commit/7973d7a5b967c8225b401866774b74f43039aba7) | `quantization` | BC Fix Stage 2 new DQ Linear Path (#1961) | T2 |
| 2024-02-23 | [`6d04257b0717`](https://github.com/pytorch/executorch/commit/6d04257b071742ce6d799f24b88276c35081268f) | `build` | Optimize release build for binary size (#2009) | T61 |
| 2024-02-27 | [`b8c733e251c5`](https://github.com/pytorch/executorch/commit/b8c733e251c5a964acb37128732ce598a80ee15b) | `attention` | fp32 flash attention from aten | T5 |
| 2024-02-27 | [`ce99c2168d09`](https://github.com/pytorch/executorch/commit/ce99c2168d092f131eabd090e50e3660d25b34c1) | `attention` | Add SDPA with kv cache op | T6 |
| 2024-02-29 | [`76cbfb7cce22`](https://github.com/pytorch/executorch/commit/76cbfb7cce22b6794a5c7787d9a5caca049204ea) | `memory` | Dont memory plan for inputs (#2155) | T16 |
| 2024-03-04 | [`2a4273762238`](https://github.com/pytorch/executorch/commit/2a42737622386546734f6e3a6f40b90a3d48be38) | `quantization` | Add choose_qparams_per_token_asymmetric for llama on XNNPACK | T4 |
| 2024-03-04 | [`566209d6ecd4`](https://github.com/pytorch/executorch/commit/566209d6ecd4ad6038935cd7a073e573dcea2ecb) | `parallelism` | Implementation thread parallel with threadpool (#2173) | T11 |
| 2024-03-05 | [`34db73d72c4c`](https://github.com/pytorch/executorch/commit/34db73d72c4c8b9e2700e14f8723100cd78a7ade) | `quantization` | Fix 4bit groupwise dynamic linear quantization (#2251) | T2 |
| 2024-03-06 | [`61a69d5cf154`](https://github.com/pytorch/executorch/commit/61a69d5cf154b4dec59cb6623e0dea38629ab71d) | `quantization` | Use dynamic quantized linear partitioner of xnnpack (#2252) | T19 |
| 2024-03-13 | [`9a53ffec68fc`](https://github.com/pytorch/executorch/commit/9a53ffec68fc9b30b0e52188b0eea572e4f662fd) | `loading-startup` | Add api to explicitly load a method (#2408) | T31 |
| 2024-03-13 | [`bdc8338bdde7`](https://github.com/pytorch/executorch/commit/bdc8338bdde74ab425ed20ddc4b870989326ac03) | `memory` | Always memory plan mutable buffers (#2411) | T16 |
| 2024-03-16 | [`246ed45ef326`](https://github.com/pytorch/executorch/commit/246ed45ef3262d9d115e9afe727939e76a3b3199) | `quantization` | Enable GPTQ in executorch (#2425) | T4 |
| 2024-03-16 | [`391c498e9c15`](https://github.com/pytorch/executorch/commit/391c498e9c15ef7a3c15657fc6da87eb75c3a96a) | `parallelism` | Set # of threads to use performant cores (#2352) | T10 |
| 2024-03-16 | [`86b9ff7b8bf3`](https://github.com/pytorch/executorch/commit/86b9ff7b8bf38a8c9c8feb71608e4eea2672bbe1) | `parallelism` | Add "private" method to reset num threads in threadpool (#2351) | T10 |
| 2024-03-16 | [`e65358c02498`](https://github.com/pytorch/executorch/commit/e65358c024986d62d7d59dba2f66a2a3181d9010) | `parallelism` | Add util to find out # of performant cores (#2350) | T10 |
| 2024-03-17 | [`84cd2bbe362c`](https://github.com/pytorch/executorch/commit/84cd2bbe362c758efdea9a5f1c53956c6763b019) | `hardware-backends` | Qualcomm AI Engine Direct - support multi-context, dlbc (#2450) | T50 |
| 2024-03-19 | [`a5add5f2b5ed`](https://github.com/pytorch/executorch/commit/a5add5f2b5edd702c6ef46d6b4d10a16cdc94580) | `loading-startup` | Load model in background thread (#2470) | T31 |
| 2024-03-19 | [`d0a434f23332`](https://github.com/pytorch/executorch/commit/d0a434f2333277c69b895bda8ab5124b4d7f9d7a) | `parallelism` | Create benchmark flag for threads | T10 |
| 2024-03-20 | [`08733f0c7239`](https://github.com/pytorch/executorch/commit/08733f0c7239c2219c06a34f9844cd62f25a49b6) | `model-architecture` | Make RoPE freq calculation broadcast for per head (#2353) | T35 |
| 2024-03-20 | [`202bcf872eb5`](https://github.com/pytorch/executorch/commit/202bcf872eb50e97c801632d8a962d1ff54d82a5) | `quantization` | Add groupwise quant support (#2512) | T2 |
| 2024-03-20 | [`ccd2fe8a622f`](https://github.com/pytorch/executorch/commit/ccd2fe8a622f2b3728f7505d06918809b66d7d21) | `attention` | Make sdpa_with_kv_cache thread parallel (#2501) | T5 |
| 2024-03-22 | [`1d934f029b60`](https://github.com/pytorch/executorch/commit/1d934f029b607a4f918e909398d5e85be857929c) | `kv-cache` | Kv Cache as mutable buffer (#2595) | T6 |
| 2024-03-25 | [`a531ca5a5ab5`](https://github.com/pytorch/executorch/commit/a531ca5a5ab5b5e503739a40a7cbec2e46767f0b) | `memory` | Qualcomm AI Engine Direct - Enable zero copy feature (#2531) | T52 |
| 2024-03-27 | [`33e13a23a138`](https://github.com/pytorch/executorch/commit/33e13a23a138cc2379ce26194b68d5a8eb09ed43) | `kernels` | Enable blas and add eigen blas (#2670) | T25 |
| 2024-03-27 | [`3c64e8f0cf13`](https://github.com/pytorch/executorch/commit/3c64e8f0cf13545c199f6484abd9e9ad8f07f5cc) | `quantization` | Better 4bit packing (#2649) | T2 |
| 2024-04-02 | [`93fa3d629283`](https://github.com/pytorch/executorch/commit/93fa3d6292839bf460b4b9fea51e452dcdc6c986) | `memory` | Replace view_copy with view (1/3) (#2461) | T17 |
| 2024-04-04 | [`923f2d5ed9d8`](https://github.com/pytorch/executorch/commit/923f2d5ed9d8deb0b1a0332099171f896de00c41) | `parallelism` | Make pthreadpool not use GCD on apple platforms (#2839) | T11 |
| 2024-04-11 | [`7d4bafcea55f`](https://github.com/pytorch/executorch/commit/7d4bafcea55fa829c0b64a4eefce99fb8e1c7c35) | `kv-cache` | Core ML Has Added 'Index_Put' Support, No Need to Skip Anymore (#2975) | T40 |
| 2024-04-16 | [`3b31eff785c9`](https://github.com/pytorch/executorch/commit/3b31eff785c9790a6dd6143b19d50da3a22b4f2e) | `quantization` | 4b quantized embedding table operator (#3050) | T27 |
| 2024-04-17 | [`bae038792303`](https://github.com/pytorch/executorch/commit/bae038792303512e439c2868b23de5c220969299) | `attention` | {executorch][llama] support mqa (#3080) | T5 |
| 2024-04-23 | [`719b368c58d1`](https://github.com/pytorch/executorch/commit/719b368c58d136a543fcf176940a108a79cbc816) | `memory` | Add allocate_temp method to KernelRuntimeContext (#3209) | T29 |
| 2024-05-09 | [`cc1154167b23`](https://github.com/pytorch/executorch/commit/cc1154167b23fa221a33f79e09a1a9629f9ef722) | `memory` | make extract_delegate_segments=True by default (#3405) | T12 |
| 2024-05-09 | [`ebdb152aba54`](https://github.com/pytorch/executorch/commit/ebdb152aba547f17ef2952d105658e16afb70a0b) | `loading-startup` | Save and load VkPipelineCache data if path is specified (#3546) | T31 |
| 2024-06-26 | [`59e706a3c0df`](https://github.com/pytorch/executorch/commit/59e706a3c0df0d155929d58fa29535b3171037c4) | `batching-scheduling` | enable parallel prefill (#4068) | T7 |
| 2024-07-01 | [`8740c6932ce8`](https://github.com/pytorch/executorch/commit/8740c6932ce86cb7a5298245f2b558d90f0e1adf) | `loading-startup` | Halve model loading time for llama demo on iOS (#4032) | T13 |
| 2024-07-22 | [`5d58203f4fb9`](https://github.com/pytorch/executorch/commit/5d58203f4fb93f773553c55dbb32c8d19cb8d801) | `attention` | Disable sdpa_with_kv_cache for now (#4319) | T6 |
| 2024-08-05 | [`14c24732bcf8`](https://github.com/pytorch/executorch/commit/14c24732bcf82220e2a6e826b39c4c55e16f026b) | `batching-scheduling` | Improve prefill speed (#4531) | T7 |
| 2024-08-09 | [`e2ca877e788d`](https://github.com/pytorch/executorch/commit/e2ca877e788d67790886c9a95d7dff746588ecee) | `sampling-output` | [executorch] Avoid division in Sampler::sample (#4656) | T60 |
| 2024-08-10 | [`c9e7714f906e`](https://github.com/pytorch/executorch/commit/c9e7714f906eabbcaed5cd76748c707c07d699f4) | `sampling-output` | improve sampling time | T60 |
| 2024-08-14 | [`023ab35e8209`](https://github.com/pytorch/executorch/commit/023ab35e8209667204ec9a3d0536e8085254ca36) | `loading-startup` | Use MmapDataLoader::MlockConfig::NoMlock for Module::LoadMode::Mmap | T13 |
| 2024-08-14 | [`1cb97e0750da`](https://github.com/pytorch/executorch/commit/1cb97e0750da1b05e45bab3f274e62be82728a9f) | `hardware-backends` | Initial Implementation of MediaTek Backend for Executorch | T49 |
| 2024-08-14 | [`ef564147ba1a`](https://github.com/pytorch/executorch/commit/ef564147ba1a2815c1b02fab1722942159b9172a) | `memory` | [XNNPACK] Share workspace across delegate instances | T15 |
| 2024-08-16 | [`6cb5726b598d`](https://github.com/pytorch/executorch/commit/6cb5726b598d29de8cb82de8c3a2ac6ac50f5312) | `memory` | Allow sharing Program among several Modules. | T31 |
| 2024-08-20 | [`ccd684f82e9f`](https://github.com/pytorch/executorch/commit/ccd684f82e9f7484ef9d94e3253708fb65946d56) | `loading-startup` | Use pread() in FileDataLoader. | T13 |
| 2024-08-20 | [`f93a5b5f8bf2`](https://github.com/pytorch/executorch/commit/f93a5b5f8bf21ac03976f308c09b407b3fae3441) | `attention` | [XNNPACK][Partitioner] SDPA Config (#4797) | T19 |
| 2024-08-22 | [`11e8ed33bed0`](https://github.com/pytorch/executorch/commit/11e8ed33bed08b4cb893ab8dda201f683017dee7) | `memory` | Reduce the memory usage of logits from O(context_length) to O(1) | T8 |
| 2024-08-26 | [`260cf6fc1a04`](https://github.com/pytorch/executorch/commit/260cf6fc1a04cc7aca51da77dfd0fe759f2b0cf0) | `kernels` | Revert D61290864 | T25 |
| 2024-08-27 | [`395d3f5399a9`](https://github.com/pytorch/executorch/commit/395d3f5399a9cfe621e291a550e695055b521c0a) | `batching-scheduling` | enable parallel prefill again | T7 |
| 2024-08-28 | [`4116cb24dbf8`](https://github.com/pytorch/executorch/commit/4116cb24dbf811d820ad7c6024dea738162f6c4a) | `memory` | Qualcomm AI Engine Direct - Model sharding for LLM (#4923) | T50 |
| 2024-08-28 | [`a5157de760f3`](https://github.com/pytorch/executorch/commit/a5157de760f332b79d5f931b6f65c95200a1c87b) | `kv-cache` | Allow delegate to consume buffer mutations | T16 |
| 2024-09-03 | [`f65531bc1218`](https://github.com/pytorch/executorch/commit/f65531bc12182099835c2844442cf029fdfa2caf) | `memory` | Swap to better default symshapeevalue pass | T18 |
| 2024-09-05 | [`030fc3f8190c`](https://github.com/pytorch/executorch/commit/030fc3f8190c7e577f90d3af73688e9e9e9af191) | `hardware-backends` | [LLAVA] Enable 2nd XNNPACK Partition pass for the text model | T19 |
| 2024-09-06 | [`c83fd2e2f480`](https://github.com/pytorch/executorch/commit/c83fd2e2f480f894b9e9be7f5dcb1abe518141fc) | `memory` | Build frameworks with EXECUTORCH_XNNPACK_SHARED_WORKSPACE flag. | T15 |
| 2024-09-09 | [`f471556c05a2`](https://github.com/pytorch/executorch/commit/f471556c05a26de383435cbf9f9896bb24f8ca0d) | `kv-cache` | Partition Mutable Buffer as Core ML State (#5165) | T40 |
| 2024-09-10 | [`657789e97f99`](https://github.com/pytorch/executorch/commit/657789e97f99b51c29375efeb23b7b2fbdefbe30) | `quantization` | Qualcomm AI Engine Direct - Apply spin quant R1 and R2 (#5175) | T51 |
| 2024-09-10 | [`d73a653c000c`](https://github.com/pytorch/executorch/commit/d73a653c000c35428a73b85be636432aebe09f11) | `kernels` | Add optimized op_linear (#5243) | T25 |
| 2024-09-11 | [`5e7efe6070ed`](https://github.com/pytorch/executorch/commit/5e7efe6070ed78e581b8389722cc443820b3a656) | `kernels` | port bf16 dot product kernel from ATen CPUBlas (#5245) | T24 |
| 2024-09-12 | [`1793c4a46663`](https://github.com/pytorch/executorch/commit/1793c4a466632b629d2c2e392e66ad9cfd847b6b) | `attention` | Preserve SDPA for CoreML (#5258) | T40 |
| 2024-09-12 | [`b904833bfddf`](https://github.com/pytorch/executorch/commit/b904833bfddfbd55063d4c39f310a908aa5f34fd) | `kernels` | Add fast_hadamard_transform and fast_hadamard_transform_28N kernels (#5283) | T4 |
| 2024-09-12 | [`eedc38af472e`](https://github.com/pytorch/executorch/commit/eedc38af472e87ab7d6606703129e8eb7c988e26) | `kernels` | FFHT: ARM NEON port (#5289) | T4 |
| 2024-09-13 | [`248ba52567c5`](https://github.com/pytorch/executorch/commit/248ba52567c54246b7859cf3ddcc96637f999f4f) | `kernels` | Build optimized kernels with bf16 support and gate usage at runtime (#5251) | T24 |
| 2024-09-18 | [`2afcd96aa0a3`](https://github.com/pytorch/executorch/commit/2afcd96aa0a33b4dea7d1d82cc0f409362e0d44b) | `model-architecture` | apply output layer pruning (#5426) | T8 |
| 2024-09-19 | [`a556a2d73a78`](https://github.com/pytorch/executorch/commit/a556a2d73a78e934e249e3219e15650eb9598836) | `quantization` | Support SpinQuant to run on ET (#5435) | T4 |
| 2024-09-24 | [`6f9cd8c8488b`](https://github.com/pytorch/executorch/commit/6f9cd8c8488bfabfca480a709ce1d2f9b22a1a00) | `quantization` | Add Int8DynActInt8WeightLinear module (#5605) | T4 |
| 2024-09-27 | [`55cc4302a9aa`](https://github.com/pytorch/executorch/commit/55cc4302a9aa531db7513b11c70d0850e113d87b) | `hardware-backends` | Always use two XNNPACK Partitioners (#5573) | T19 |
| 2024-09-30 | [`04669a19b559`](https://github.com/pytorch/executorch/commit/04669a19b5594ef01a73d14b3a7a3f4ba1b6e46c) | `loading-startup` | Fix load time. (#5781) | T31 |
| 2024-09-30 | [`660ef7761087`](https://github.com/pytorch/executorch/commit/660ef7761087668e78d9ec97d500b1c6cd486983) | `loading-startup` | Add warmup for Llama (#5756) | T31 |
| 2024-09-30 | [`8079eb700336`](https://github.com/pytorch/executorch/commit/8079eb70033624b52c3a5330808ab2f0a399f029) | `kernels` | Kleidi Integration (#5162) | T3 |
| 2024-10-01 | [`055bed53ae12`](https://github.com/pytorch/executorch/commit/055bed53ae12295d8446edae8fa01de230d44b88) | `kv-cache` | Add quantized kv cache to llama (#5664) | T23 |
| 2024-10-01 | [`43d7662c988a`](https://github.com/pytorch/executorch/commit/43d7662c988a91f106e5a91fbb39e206418b895c) | `attention` | Add custom_sdpa and use that instead of sdpa_with_kv_cache (#5669) | T6 |
| 2024-10-01 | [`5f324ce51e50`](https://github.com/pytorch/executorch/commit/5f324ce51e50e9f0b89c1c2f19c4503927788b80) | `kv-cache` | Add update_quantized_cache op (#5527) | T23 |
| 2024-10-01 | [`bca3ad6a55c0`](https://github.com/pytorch/executorch/commit/bca3ad6a55c0e143185c38f9d7d8c2b60b2f0a72) | `kv-cache` | Update SDPA op to use quantized kv cache (#5666) | T23 |
| 2024-10-09 | [`27330f20c3db`](https://github.com/pytorch/executorch/commit/27330f20c3db60f19f310d557e6dff18725c343e) | `parallelism` | Default to cores/2 threads in JNI layer (#6042) | T10 |
| 2024-10-09 | [`607d4a3ee58d`](https://github.com/pytorch/executorch/commit/607d4a3ee58df48b703047d68053b6662d498f84) | `build` | Introduce notion of compute type. Refactor add/clamp/where (#6007) | T61 |
| 2024-10-14 | [`95e7aa3a6412`](https://github.com/pytorch/executorch/commit/95e7aa3a6412c242758003b905638f4add01ad86) | `attention` | Use Eigen blas for custom sdpa (#6197) | T5 |
| 2024-10-14 | [`ce767cbed1e5`](https://github.com/pytorch/executorch/commit/ce767cbed1e5ef105a91a993f42253b6c8ceeded) | `memory` | Disable XNNPACK workspace sharing by default (#6199) | T15 |
| 2024-10-15 | [`7ba799015ea1`](https://github.com/pytorch/executorch/commit/7ba799015ea1a061b54103c2dab6d78bacbf1645) | `attention` | Revert D64334733: Use Eigen blas for custom sdpa | T5 |
| 2024-10-15 | [`97a19658f2fb`](https://github.com/pytorch/executorch/commit/97a19658f2fb2f5704aab1c86a9e3ec5ca3aac4b) | `attention` | Use Eigen blas for custom sdpa (#6229) | T5 |
| 2024-10-15 | [`d63b35240094`](https://github.com/pytorch/executorch/commit/d63b35240094fabb99533fc5e24a3e306605965c) | `quantization` | Add 2b embedding op (#5800) | T27 |
| 2024-10-16 | [`065d480842fb`](https://github.com/pytorch/executorch/commit/065d480842fb19a3fb27ca160ec9e5a5200542ab) | `kernels` | Pass QP8 flag only for Kleidi QB4W (#6220) | T3 |
| 2024-10-31 | [`3a1538a4efc3`](https://github.com/pytorch/executorch/commit/3a1538a4efc35aec2e35401d7612f98adf7ab78d) | `build` | [Executorch][Portable] Compile portable ops with -O2 (#6588) | T61 |
| 2024-10-31 | [`c9f2fd017b0e`](https://github.com/pytorch/executorch/commit/c9f2fd017b0e2ba602ff01060b1ecd72923bae21) | `kernels` | [Executorch] Make apple take accelerate path for blas (#6603) | T25 |
| 2024-11-01 | [`3b458a7d4bd2`](https://github.com/pytorch/executorch/commit/3b458a7d4bd20f2dc8f3368694163eb760e67406) | `build` | [Executorch] Revert compile optimizatin flags for op libs (#6618) | T61 |
| 2024-11-11 | [`a809953b3aa6`](https://github.com/pytorch/executorch/commit/a809953b3aa6d838d74b27bf2f0514f67172c51d) | `quantization` | Add torchao kernels to llama runner | T28 |
| 2024-12-02 | [`9d084c4a7e9a`](https://github.com/pytorch/executorch/commit/9d084c4a7e9acb97a2dfa315e680654578aed010) | `kv-cache` | add attention_sink.py | T32 |
| 2024-12-03 | [`73b823b126cf`](https://github.com/pytorch/executorch/commit/73b823b126cf53e32de22b6d026bdeae053b39c0) | `kv-cache` | Dont quantize the current token for attention | T23 |
| 2024-12-09 | [`32d842bed63c`](https://github.com/pytorch/executorch/commit/32d842bed63c53201194fcdb95fc56c574f66e2c) | `loading-startup` | [executorch][passes] Add config and pass to tag constants for external file | T30 |
| 2024-12-13 | [`7924942b5fb3`](https://github.com/pytorch/executorch/commit/7924942b5fb3fb3f461905e71565ab47e159a070) | `hardware-backends` | Allow addmm and mm to call dynamic fp32 kernels Xnnpack | T19 |
| 2025-01-03 | [`3c83553a6520`](https://github.com/pytorch/executorch/commit/3c83553a652014e34952e740e53dfa7949b01a7a) | `batching-scheduling` | Qualcomm AI Engine Direct - Support Hybrid Mode for Llama3.2 | T50 |
| 2025-01-07 | [`a29b208a06ab`](https://github.com/pytorch/executorch/commit/a29b208a06ab378bb29ab1aa68932e412f8e09f1) | `graphs-compilation` | Arm backend: qdq folding support for remaining operators (#7340) | T51 |
| 2025-01-28 | [`bdd3d9c8f1aa`](https://github.com/pytorch/executorch/commit/bdd3d9c8f1aaf31a4a0c308775db6cc531b2a5c4) | `memory` | [ET][Memory planning] Improve greedy memory planning. (#7995) | T1 |
| 2025-01-30 | [`afc5a50c86b2`](https://github.com/pytorch/executorch/commit/afc5a50c86b2a6af425d9d8868d623f6b69eb35e) | `kv-cache` | [Excutorch][Llama] Decouple input sequence length from kv cache context length (#8047) | T7 |
| 2025-02-07 | [`513e92d5b835`](https://github.com/pytorch/executorch/commit/513e92d5b835d24293e1013ad6575355fdc2cdf3) | `attention` | Static attention implementation | T34 |
| 2025-02-16 | [`a70c6a348379`](https://github.com/pytorch/executorch/commit/a70c6a348379aff0f793430aede6e7cfa3aeb4a0) | `kv-cache` | Static attention IO manager | T34 |
| 2025-02-20 | [`463119eead76`](https://github.com/pytorch/executorch/commit/463119eead765398a9a85caf44c97913a8fdb558) | `kv-cache` | Add smart mask style KVCache and mask | T34 |
| 2025-02-21 | [`54dccc9c6b20`](https://github.com/pytorch/executorch/commit/54dccc9c6b20f734be5c19a86baf2b73ea45f4b7) | `model-architecture` | ANE-friendly static llama (#8436) | T40 |
| 2025-02-25 | [`13b5605833e0`](https://github.com/pytorch/executorch/commit/13b5605833e08d1f8faede09b0015f28565e42a4) | `memory` | Introduce NamedDataStore (#8719) | T30 |
| 2025-02-25 | [`9484c011c441`](https://github.com/pytorch/executorch/commit/9484c011c441d30af78908fc676f674ed2dcf74f) | `batching-scheduling` | Qualcomm AI Engine Direct - Enable AR-N model for prompt processing in hybrid mode (#8210) | T50 |
| 2025-02-25 | [`b5344c17d606`](https://github.com/pytorch/executorch/commit/b5344c17d6069f6fbe3b28db7bf67376cc2fb629) | `graphs-compilation` | Use to_edge_lower_and_transform for XNNPack (#8624) | T19 |
| 2025-02-25 | [`f9dc6ef56d30`](https://github.com/pytorch/executorch/commit/f9dc6ef56d305f5b9d127ce551582cea9db9cfed) | `quantization` | Revert #8501 and #8624 (#8716) | T19 |
| 2025-02-26 | [`30d4cc87f37f`](https://github.com/pytorch/executorch/commit/30d4cc87f37f43a493f243cb949a65970a8d6819) | `graphs-compilation` | Use to_edge_lower_and_transform for XNNPack (#8624) | T19 |
| 2025-03-04 | [`2b9057036779`](https://github.com/pytorch/executorch/commit/2b9057036779b2b2fbef17b834976d02376a2892) | `kernels` | add BroadcastIndexesRange (#8864) | T26 |
| 2025-03-04 | [`5669cca6818b`](https://github.com/pytorch/executorch/commit/5669cca6818b9fc82def140157f2e3beecaaf94f) | `memory` | [executorch][runtime] Introduce PteDataMap for weight sharing (#8960) | T30 |
| 2025-03-11 | [`75898bf2a9da`](https://github.com/pytorch/executorch/commit/75898bf2a9da8a7bba9c446fce47bf46bc153db2) | `memory` | Enhance load_method to support optional planned memory allocator (#8032) | T16 |
| 2025-03-11 | [`94dca7a598ae`](https://github.com/pytorch/executorch/commit/94dca7a598aed65e44b04fbab52504a96a878da2) | `memory` | Implemented a more space efficient string(-)integer map. | T61 |
| 2025-03-12 | [`baf35d2c3ea4`](https://github.com/pytorch/executorch/commit/baf35d2c3ea48d5d7b43ea2552bb3b7bb69fe298) | `hardware-backends` | Qualcomm AI Engine Direct - Optimize the performance for AR-N model (#9079) | T50 |
| 2025-03-12 | [`c183ef05fa07`](https://github.com/pytorch/executorch/commit/c183ef05fa07935c29f87f2cf485a225220884de) | `parallelism` | parallelize optimized op_where using parallel_for (#9059) | T11 |
| 2025-03-14 | [`23fe285c1b83`](https://github.com/pytorch/executorch/commit/23fe285c1b830e582e44ea85abdb96270883788a) | `memory` | [ExecuTorch][Weight Sharing][XNNPACK] load named data map data for xnnpack (#9294) | T14 |
| 2025-03-18 | [`89a0bdf060d0`](https://github.com/pytorch/executorch/commit/89a0bdf060d09e75f8db522e5d5199ba20ed017a) | `kernels` | Make BroadcastIndexesRange efficient if there is no broadcasting (#9298) | T26 |
| 2025-03-19 | [`4ecfc621a7c9`](https://github.com/pytorch/executorch/commit/4ecfc621a7c9a649aca00197616508c829bace11) | `memory` | [XNNPACK][Weights Cache] Use sha256 hash of bytes instead of tensor name (#9413) | T14 |
| 2025-03-24 | [`d3863a8d8037`](https://github.com/pytorch/executorch/commit/d3863a8d803703aec9c303cd51a0987e0a162d0a) | `memory` | Refactoring memory planning to allow running multiple algorithms | T1 |
| 2025-03-28 | [`ce74f8e28076`](https://github.com/pytorch/executorch/commit/ce74f8e28076517e00f2940bd57ed96e3f1b2f22) | `hardware-backends` | Openvino backend for Executorch to enable inference on Intel CPUs, GPUs, NPUs (#8573) | T49 |
| 2025-03-31 | [`a5994ac9e271`](https://github.com/pytorch/executorch/commit/a5994ac9e2715c3fbb1900a1b8fefb2bbee49b32) | `memory` | [XNNPACK] Serialize weights as fp16 rather than fp32 (#9753) | T24 |
| 2025-04-01 | [`d023a77e0ed7`](https://github.com/pytorch/executorch/commit/d023a77e0ed7625e1d3974b3b74270ea77180a20) | `batching-scheduling` | [ExecuTorch][Llama] Change runner to enable chunked prefill (#9805) | T7 |
| 2025-04-02 | [`8606725aee7e`](https://github.com/pytorch/executorch/commit/8606725aee7e766ce6592999648fbda5b383b60f) | `kv-cache` | Update static attention IO manager to use "smart mask" style update | T34 |
| 2025-04-04 | [`356d4f950f7a`](https://github.com/pytorch/executorch/commit/356d4f950f7affa1686734efb90de7fa1b24124d) | `attention` | [Executorch][SDPA] Remove slice creation (#9911) | T5 |
| 2025-04-07 | [`031459ff327d`](https://github.com/pytorch/executorch/commit/031459ff327d0a13ba2bb459c2be63e1dfb64161) | `kernels` | [ET-VK] Improve packing format for int4 linear operator + misc improvements (#9949) | T44 |
| 2025-04-07 | [`1f5ca0c01e41`](https://github.com/pytorch/executorch/commit/1f5ca0c01e4199f6a1ac340a9862c618e393cbc4) | `attention` | Add a path to use quantized gemm from torchao in sdpa | T28 |
| 2025-04-10 | [`40beadec800d`](https://github.com/pytorch/executorch/commit/40beadec800dd618ca7c9ebb248fb01b096f5ca6) | `attention` | [Executorch][llama] Enable quantized sdpa (#10062) | T23 |
| 2025-04-10 | [`8d8f677ee043`](https://github.com/pytorch/executorch/commit/8d8f677ee043829faca80306d501e620f5a5ad67) | `attention` | In quantized sdpa dequant v | T23 |
| 2025-04-13 | [`4022ff142a53`](https://github.com/pytorch/executorch/commit/4022ff142a5392aa5197e05f4dfe85d356f742bf) | `attention` | {Executorch][llm] quantized sdpa. update attn_scores @ v gemm | T23 |
| 2025-04-22 | [`208a341e0b04`](https://github.com/pytorch/executorch/commit/208a341e0b04e835c3111d45dce8076c2291bfed) | `kernels` | Specialize for non-mixed-dtype in elementwise_util (#9388) | T26 |
| 2025-04-22 | [`4fe7367adfaa`](https://github.com/pytorch/executorch/commit/4fe7367adfaa592c492930025d06a37ba994daff) | `build` | Save some size in dtype_util when dtype selective build is not in use (#9842) | T61 |
| 2025-04-22 | [`cfd1be33ee1b`](https://github.com/pytorch/executorch/commit/cfd1be33ee1bee512ca1532604d42b9835c9f880) | `quantization` | Support dynamically quantized 2D convolutions (#10347) | T2 |
| 2025-04-23 | [`096b346699db`](https://github.com/pytorch/executorch/commit/096b346699db3fdba580daf57986cd4e9a1626dc) | `build` | Revert "Save some size in dtype_util when dtype selective build is not in use" (#10410) | T61 |
| 2025-04-25 | [`1bd72607081d`](https://github.com/pytorch/executorch/commit/1bd72607081ddc1e0f42eeb14b02b640395a598c) | `parallelism` | Adopt runtime::FunctionRef in thread_parallel_interface.h and thread_parallel.h (#10442) | T11 |
| 2025-04-26 | [`9ea93134bb05`](https://github.com/pytorch/executorch/commit/9ea93134bb05e96d21580d5c65f790602d0e8b41) | `kernels` | Add direct copy fast path for portable copy op | T26 |
| 2025-04-28 | [`83493496ee8e`](https://github.com/pytorch/executorch/commit/83493496ee8e22f401c8170f89ed8d456f75a8e6) | `graphs-compilation` | Enable quant fusion and const propagation by default (#10394) | T21 |
| 2025-05-05 | [`4dfddf5e5276`](https://github.com/pytorch/executorch/commit/4dfddf5e5276bdd19be143729fed12b446e7fefe) | `memory` | Add pass to remove unused parameters in to_edge | T21 |
| 2025-05-09 | [`80752f410158`](https://github.com/pytorch/executorch/commit/80752f410158e320774edb6f51d2fc0703f4c2df) | `build` | Reapply #9842: Save some size in dtype_util when dtype selective build is not in use (#10490) | T61 |
| 2025-05-12 | [`0a30c42178a3`](https://github.com/pytorch/executorch/commit/0a30c42178a3106021ff644cb539779f76319153) | `hardware-backends` | NXP Backend: Add eIQ Neutron Backend (#10196) | T49 |
| 2025-05-12 | [`aa73a55a9fed`](https://github.com/pytorch/executorch/commit/aa73a55a9fed2ae14a2815267e695877c31f81a4) | `loading-startup` | Default to file load mode in module (#10827) | T13 |
| 2025-05-12 | [`d7201abe5f7e`](https://github.com/pytorch/executorch/commit/d7201abe5f7e9ad1f1758ca4f7460d8516840a85) | `kv-cache` | [Executorch][llm] Add support for ring kv cache and ring attention (#10832) | T32 |
| 2025-05-13 | [`0b231c4e338b`](https://github.com/pytorch/executorch/commit/0b231c4e338b557a4ca033669cece7495df7757b) | `kv-cache` | [Executorch][llm] Make custom update cache op operate on indices (#10834) | T32 |
| 2025-05-13 | [`0bb059fa6175`](https://github.com/pytorch/executorch/commit/0bb059fa617508c25cabfff6b73ce3a451c27ee8) | `kv-cache` | [Executorch][llm] Add ring buffer based kv cache and mask calculation to MHA (#10833) | T32 |
| 2025-05-29 | [`1f697f06d2f8`](https://github.com/pytorch/executorch/commit/1f697f06d2f854b3f54d148c71cdf91a5da67f66) | `kernels` | Retire kernels_portable framework in favor of kernels_optimized (#11226) | T25 |
| 2025-05-31 | [`95a1db5b797e`](https://github.com/pytorch/executorch/commit/95a1db5b797e4be6198cea2821069175fd9e61bd) | `kernels` | Add support for bias in optimized op_linear.cpp. | T25 |
| 2025-06-02 | [`088815eefe89`](https://github.com/pytorch/executorch/commit/088815eefe89019392c56e486adf861a48fa3827) | `quantization` | removing 8da4w-gptq (#11274) | T4 |
| 2025-06-02 | [`4b150298048d`](https://github.com/pytorch/executorch/commit/4b150298048d697f217942b3b612b1120b33538a) | `parallelism` | Update cpuinfo utils to account for apple soc detection | T10 |
| 2025-06-04 | [`35508249e754`](https://github.com/pytorch/executorch/commit/35508249e75489fe3a4743e327723376c94a7487) | `loading-startup` | [ET-VK] Consolidate shader compilation into one vkCreateComputePipelines call (#11381) | T47 |
| 2025-06-09 | [`4c35fe04477e`](https://github.com/pytorch/executorch/commit/4c35fe04477efb99b2f2c1da7402de8f08c3129c) | `kernels` | Add vectorization in elementwise_util (#9432) | T26 |
| 2025-06-10 | [`c6c361653503`](https://github.com/pytorch/executorch/commit/c6c36165350389067120054a0a1a7d44fcba2be3) | `kernels` | Revert vectorization stack (#11536) | T26 |
| 2025-06-18 | [`5ca987677d5b`](https://github.com/pytorch/executorch/commit/5ca987677d5ba38429c6fc7567519be58310e9b3) | `memory` | Use MAP_SHARED to allow sharing memory between processing (#11733) | T13 |
| 2025-06-23 | [`18e42406559f`](https://github.com/pytorch/executorch/commit/18e42406559fb0bb5f06cb761f49498ea0863a6e) | `loading-startup` | Implement load_into for Mmap Data Loader (#11654) | T13 |
| 2025-06-24 | [`40e33551cefe`](https://github.com/pytorch/executorch/commit/40e33551cefea9a0dd4b2458eb7f95ecd0846284) | `loading-startup` | Implement load_into for Mmap Data Loader (#11654) | T13 |
| 2025-06-24 | [`6bc9fc1d895f`](https://github.com/pytorch/executorch/commit/6bc9fc1d895febe0f7812e9a091e4cfdbc5c41d4) | `kernels` | Manual cherry-pick: Re-reapply "Add vectorized_math.h (#11204)", "Add optimized_portable_kernels test (#11205)", and "Ad | T26 |
| 2025-06-24 | [`d5fe5faadb8a`](https://github.com/pytorch/executorch/commit/d5fe5faadb8a46375d925b18827493cd65ec84ce) | `loading-startup` | Revert mmap loader changes (#11928) | T13 |
| 2025-06-25 | [`85cf6ce138a5`](https://github.com/pytorch/executorch/commit/85cf6ce138a50bce673c002644e872242c7c59e2) | `memory` | Reinplace.py | T17 |
| 2025-06-26 | [`ad73cbd399ae`](https://github.com/pytorch/executorch/commit/ad73cbd399ae03320599d4b83c1932f4ca1824d2) | `memory` | insert write back now tries to avoid inserting if all operations were inplace | T17 |
| 2025-07-01 | [`cb3b99a8d693`](https://github.com/pytorch/executorch/commit/cb3b99a8d693909da1546bef0103eab424cbe065) | `memory` | Improve memory planning for submodule hierarchies. | T1 |
| 2025-07-07 | [`b342f8391e45`](https://github.com/pytorch/executorch/commit/b342f8391e45e99750510986ff9d707932d80d03) | `model-architecture` | Add last_token_pos in llama_transformer (#11793) | T8 |
| 2025-07-09 | [`e1ac7eaf5700`](https://github.com/pytorch/executorch/commit/e1ac7eaf570046a79704a6ccee8c20a5dbbe2954) | `speculative-decoding` | Lookahead decoding on static attention | T59 |
| 2025-07-11 | [`4e29bc982da4`](https://github.com/pytorch/executorch/commit/4e29bc982da4ae4bf2e4e47a877f5f5536fdc6cc) | `graphs-compilation` | Milestone2.2: Optimize transposes in XNNPACK partition by removing redundant to_copy ops (#11316) | T20 |
| 2025-07-14 | [`042eb1a25dfd`](https://github.com/pytorch/executorch/commit/042eb1a25dfd6e23eb9240a182c61407ad986c75) | `speculative-decoding` | Lookahead decoding for static attention | T59 |
| 2025-07-15 | [`54813d9898ac`](https://github.com/pytorch/executorch/commit/54813d9898ac25f02bb632633cde2270bed413c2) | `kernels` | Change Enable KleidiAI to default in CMake (#12452) | T3 |
| 2025-07-16 | [`ac53c113626a`](https://github.com/pytorch/executorch/commit/ac53c113626a90f3b80fb610fb98de113e7cd376) | `loading-startup` | [ET-VK] Split up prepack command buffer (#12533) | T47 |
| 2025-07-16 | [`f35de6520d33`](https://github.com/pytorch/executorch/commit/f35de6520d33f017f571897041b51fd25dd75264) | `speculative-decoding` | Lookahead decoding eager implementation (#12491) | T59 |
| 2025-07-17 | [`ab0c6c561d49`](https://github.com/pytorch/executorch/commit/ab0c6c561d497e3024980760493bdf9670aae01b) | `kernels` | Add libkleidiai.a to build_apple_frameworks (#12552) | T3 |
| 2025-07-18 | [`2e8990d858bd`](https://github.com/pytorch/executorch/commit/2e8990d858bd8d7299c3210435004c98620fd9f3) | `kernels` | [ET-VK][qlinear] Faster weight only quantized linear gemv kernel (#12610) | T44 |
| 2025-07-22 | [`b562f3694345`](https://github.com/pytorch/executorch/commit/b562f3694345c17459cde743e2b4ac680f5ab387) | `speculative-decoding` | Fix lookahead decoding cache buffer size | T59 |
| 2025-07-23 | [`0b8d99f99e91`](https://github.com/pytorch/executorch/commit/0b8d99f99e91a348c4bc6a7e9cf94153f81adaf0) | `attention` | Flash Attention Buffer Compute Shader for Vulkan Backend Delegate (#12654) | T45 |
| 2025-07-23 | [`e81727ab39b9`](https://github.com/pytorch/executorch/commit/e81727ab39b9e3b3a5f34a5d55a7cc16cc7887d3) | `kernels` | Disable torchao kernels by default (#12779) | T28 |
| 2025-07-29 | [`0c8879e243fb`](https://github.com/pytorch/executorch/commit/0c8879e243fb69edd20ec07daa857291c9420418) | `attention` | StaticAttentionIOManager: remove unsupported options | T34 |
| 2025-07-29 | [`cd34c4747831`](https://github.com/pytorch/executorch/commit/cd34c474783100495479cff21fb044d4db803d4c) | `kv-cache` | Sliding window KV cache | T34 |
| 2025-07-30 | [`d4c78ab22c47`](https://github.com/pytorch/executorch/commit/d4c78ab22c47b510bdf4c82ba1bc523f44747633) | `kernels` | Add torchao kernels to xcframework (#10963) | T28 |
| 2025-08-05 | [`6eb7b9c4f371`](https://github.com/pytorch/executorch/commit/6eb7b9c4f3718007bba27a92236ad5077076ab9e) | `cpu-overhead` | [ET-VK] 7/n Split dispatches between multiple command buffers. Split execute dispatch into multiple commands based on di | T47 |
| 2025-08-06 | [`9574270801af`](https://github.com/pytorch/executorch/commit/9574270801af22b62f6e9f2466fdc62817bbc8d3) | `quantization` | Add palletization/codebook support to CoreML backend (#13051) | T40 |
| 2025-08-11 | [`650b32f4fa67`](https://github.com/pytorch/executorch/commit/650b32f4fa677d35b27e37f8be18fb100cc58739) | `memory` | Save foundation weights separately (#13268) | T30 |
| 2025-08-13 | [`3254ddf46ed3`](https://github.com/pytorch/executorch/commit/3254ddf46ed3fcd00538392b9bf337157c212d2c) | `cpu-overhead` | [ET-VK] Add mechanism to trigger command buffer re-encode only when necessary (#13379) | T47 |
| 2025-08-18 | [`85e5b6eaace8`](https://github.com/pytorch/executorch/commit/85e5b6eaace89de0d0e3203c5eae6e98bb89834d) | `memory` | [ET-VK] Allocate memory for weight and activation tensors lazily (#13501) | T47 |
| 2025-08-19 | [`ce9c22dd4c68`](https://github.com/pytorch/executorch/commit/ce9c22dd4c68b60079a1f27b05ba085be17da14e) | `memory` | Reset Temp Allocator after each use | T29 |
| 2025-08-23 | [`de170428e33d`](https://github.com/pytorch/executorch/commit/de170428e33d001544add04d47af0a3ba63595ae) | `loading-startup` | [Core ML] Improve asset management (#13560) | T40 |
| 2025-08-26 | [`c455f1b9fba2`](https://github.com/pytorch/executorch/commit/c455f1b9fba211c47591d89eb723e771afcb4775) | `memory` | Add 1MB temp allocator for executor | T29 |
| 2025-08-27 | [`785d29808860`](https://github.com/pytorch/executorch/commit/785d29808860e1fe65d0b9f207330f6914967133) | `memory` | Enable xnnpack weight sharing in ios and android (#13738) | T14 |
| 2025-09-02 | [`43bd889fc221`](https://github.com/pytorch/executorch/commit/43bd889fc22199df12a301c6cfa7b2142e6930e7) | `memory` | Add XNNPACK backend option for workspace sharing | T15 |
| 2025-09-03 | [`932818c0f312`](https://github.com/pytorch/executorch/commit/932818c0f3123b0267f38f33e6a2f3daff211b18) | `kernels` | XNNPACK: Kleidi QP8 and SME2 (#13887) | T3 |
| 2025-09-03 | [`e9e868cfc54c`](https://github.com/pytorch/executorch/commit/e9e868cfc54cd667fdf7c8fd34ff2d99def6408b) | `memory` | Back out "Add XNNPACK backend option for workspace sharing" | T15 |
| 2025-09-08 | [`1882ea169425`](https://github.com/pytorch/executorch/commit/1882ea1694259fdcc82bd1cd500dd52d685c9944) | `quantization` | [ET-VK] Implemement linear_dq8ta_q4gsw (#14098) | T44 |
| 2025-09-08 | [`823dea1dfa76`](https://github.com/pytorch/executorch/commit/823dea1dfa76a4aff97421dabdc45cb040f03cf7) | `hardware-backends` | Exynos Backend for Executorch to bring up on Exynos SoC (#13677) | T49 |
| 2025-09-10 | [`1487792766e4`](https://github.com/pytorch/executorch/commit/1487792766e4549acfa6b9607341935715ee4573) | `attention` | [ET-VK] Implement SDPA with fused ops (#14139) | T45 |
| 2025-09-11 | [`2e4418464903`](https://github.com/pytorch/executorch/commit/2e441846490394fac3bcfc0b12d86d4cf39f5e6f) | `quantization` | Qualcomm AI Engine Direct - PTQ for llama3.2 1b/3b (#12700) | T51 |
| 2025-09-11 | [`35c1f522b247`](https://github.com/pytorch/executorch/commit/35c1f522b2476b6f7f000d5dcfc7063db1e5ac34) | `kernels` | [ET-VK] Add 'half' variants to some Llama operators + enable llama vulkan export with force_fp16 flag (#14245) | T46 |
| 2025-09-11 | [`72d50b2fc005`](https://github.com/pytorch/executorch/commit/72d50b2fc0059ec2887915cec99a529ff24ef88f) | `parallelism` | Add EXECUTORCH_THREADPOOL_SIZE options, default to using only performance cores (#14090) | T10 |
| 2025-09-12 | [`c4fc948261af`](https://github.com/pytorch/executorch/commit/c4fc948261af4930744a1bafffca5c9fae735256) | `quantization` | [ExecuTorch] XNNPACK: prefer qc over qb when gs == k for non-int4 (#14248) | T2 |
| 2025-09-15 | [`750cba7321e6`](https://github.com/pytorch/executorch/commit/750cba7321e6f21bb85819d27241e40aff4bf461) | `parallelism` | Revert "Add EXECUTORCH_THREADPOOL_SIZE options, default to u… (#14307) | T10 |
| 2025-09-17 | [`82c1d772f74b`](https://github.com/pytorch/executorch/commit/82c1d772f74beca46dd43380126dcb34500902ff) | `loading-startup` | Back out "Improve asset management" | T40 |
| 2025-09-17 | [`d43cde5a49d4`](https://github.com/pytorch/executorch/commit/d43cde5a49d4fe0e06f09d702f42e2945f507468) | `memory` | Add option in memory planning to put shared state on same location across entry points | T16 |
| 2025-09-20 | [`a523306de447`](https://github.com/pytorch/executorch/commit/a523306de447359d51e5df1413c72a1b3ba4dc25) | `memory` | Add XNNPACK backend option for workspace sharing (re-land) | T15 |
| 2025-09-26 | [`fd5f94619cfc`](https://github.com/pytorch/executorch/commit/fd5f94619cfc0d3b07cbe48c62070d2bca3eb947) | `memory` | Dedup delegate blobs in emitter | T30 |
| 2025-10-07 | [`697078b7bb70`](https://github.com/pytorch/executorch/commit/697078b7bb70306f828e278ba5a78ec93e949f33) | `hardware-backends` | [aoti-et] Add cuda delegate runtime code (#14827) | T53 |
| 2025-10-08 | [`1da530df8539`](https://github.com/pytorch/executorch/commit/1da530df8539611b0ff23013e6bc5b78c69dfc52) | `parallelism` | Build pthreadpool with hidden visibility on Apple (#14838) | T10 |
| 2025-10-08 | [`a26412e7f0af`](https://github.com/pytorch/executorch/commit/a26412e7f0af3b11e93baa69d466a227519567b4) | `parallelism` | Reapply "Add EXECUTORCH_THREADPOOL_SIZE options, default to u… (#14307) (#14842) | T10 |
| 2025-10-10 | [`caa00943658d`](https://github.com/pytorch/executorch/commit/caa00943658dbfbceeb7bb9bb6103a5c33556564) | `memory` | backends/cuda: use async malloc/free (#14976) | T53 |
| 2025-10-10 | [`d39992f6d971`](https://github.com/pytorch/executorch/commit/d39992f6d971e3548ee3ffe943d9224f63979126) | `quantization` | Make HQQ default PTQ quantization in ExecuTorch | T4 |
| 2025-10-13 | [`742164662ae4`](https://github.com/pytorch/executorch/commit/742164662ae4f279c44412900e0dabfe0b95e5e3) | `memory` | Fix alignment calculation in XNNWeightsCache (#15039) | T14 |
| 2025-10-14 | [`bb4f7ae9d626`](https://github.com/pytorch/executorch/commit/bb4f7ae9d62627188dec97f7dd48b685110c7584) | `hardware-backends` | Add Metal backend Python preprocessing, partitioning, and tests (#15015) | T41 |
| 2025-10-17 | [`0673d86fa79e`](https://github.com/pytorch/executorch/commit/0673d86fa79ef545764eb883de9aadd1b3e7065e) | `loading-startup` | [aoti-et] Store weights outside of .so (#15180) | T53 |
| 2025-10-17 | [`aeee757953f4`](https://github.com/pytorch/executorch/commit/aeee757953f4ae4ad40835b92972f984ee459e11) | `loading-startup` | Re land asset management | T40 |
| 2025-10-21 | [`a69956cbee42`](https://github.com/pytorch/executorch/commit/a69956cbee424e8f4b0eedd49ce7f842f90e12e9) | `cpu-overhead` | Use runtime::FunctionRef in threadpool.h itself (#15265) | T11 |
| 2025-10-22 | [`3044dd839900`](https://github.com/pytorch/executorch/commit/3044dd839900de24becb57e005367f1b72d09eb7) | `cpu-overhead` | Metal backend: Add MPSGraph caching (#15346) | T41 |
| 2025-11-06 | [`d36157379728`](https://github.com/pytorch/executorch/commit/d3615737972861ddbce6a0ff69060ed5531f0009) | `attention` | [ET-VK][ez] Fuse update_cache + custom_sdpa into sdpa_with_kv_cache (#15645) | T35, T45 |
| 2025-11-13 | [`b433278ec47a`](https://github.com/pytorch/executorch/commit/b433278ec47a2ff9274fc456b62a0511a941dee7) | `kernels` | [Executorch] Add simd path for op quantize (#15768) | T27 |
| 2025-11-13 | [`ed264febb85b`](https://github.com/pytorch/executorch/commit/ed264febb85b1294920f5ef3be198a7cb62c6835) | `parallelism` | [Executorch] parallelize op_choose_qparams (#15767) | T27 |
| 2025-11-14 | [`be741ad77862`](https://github.com/pytorch/executorch/commit/be741ad77862960e012c0020d95acf033cbc7e63) | `parallelism` | [Executorch] Add multithreading for op_quantize (#15769) | T27 |
| 2025-11-18 | [`9952aefbd9cb`](https://github.com/pytorch/executorch/commit/9952aefbd9cba89b50dfedcbdd218bbe279ec789) | `attention` | introduce triton sdpa kernel to cuda backend (#15877) | T54 |
| 2025-11-25 | [`732973080d66`](https://github.com/pytorch/executorch/commit/732973080d66cc08676c3bb7e1211a554d6ca4c7) | `loading-startup` | Adding compile option warmup_execute_after_compile to optionally run execute rigtht after compilation to create command  | T31 |
| 2025-12-06 | [`4aaa7ff54a35`](https://github.com/pytorch/executorch/commit/4aaa7ff54a35afa3b4562e88c4dca987f47fba42) | `attention` | Reduce allocation overhead in quantized sdpa (#16119) | T23 |
| 2025-12-06 | [`7e1fefa72bc7`](https://github.com/pytorch/executorch/commit/7e1fefa72bc71c8865e833cb5856fafc7ae4294b) | `memory` | [Executorch] Introduce caching cpu memory allocator (#16120) | T29 |
| 2025-12-07 | [`44ae134fe0d7`](https://github.com/pytorch/executorch/commit/44ae134fe0d7d397459f76c1c31cbae119414fbe) | `memory` | [Executorch] Use temp allocator for allocating scratch memory (#16121) | T29 |
| 2025-12-08 | [`78a73d4a6acb`](https://github.com/pytorch/executorch/commit/78a73d4a6acb74ce50c99b60daff1d7f25ae4e68) | `parallelism` | [Executorch] make slice_copy parallel (#16125) | T11 |
| 2025-12-08 | [`e7931355bade`](https://github.com/pytorch/executorch/commit/e7931355baded9dd22b99bc535c70e0a1a96df40) | `attention` | Metal backend: SDPA metal implementation (#16086) | T41 |
| 2025-12-09 | [`9eaea4ad0f6b`](https://github.com/pytorch/executorch/commit/9eaea4ad0f6bd0840aa74907f287db90f21eeb6c) | `attention` | Fix CoreML iOS26 numerics in static attention (#16144) | T34 |
| 2025-12-11 | [`b3c44c97ba7e`](https://github.com/pytorch/executorch/commit/b3c44c97ba7e1e2f99cce9af6f096c38a1e32097) | `sampling-output` | StaticAttetnion runtime support for generate_full_logits=False | T8 |
| 2026-01-20 | [`3c1500c6b9e4`](https://github.com/pytorch/executorch/commit/3c1500c6b9e41f1ea1e58c9d0137e5ffb8de723f) | `build` | Add xnnpack-no-sme2 flavor to Android release workflow (#16589) | T3 |
| 2026-01-22 | [`8ab593b7db34`](https://github.com/pytorch/executorch/commit/8ab593b7db34243ab5604478b724e7429b2745ee) | `batching-scheduling` | Add prefill/decode multifunction support in ET (#16552) | T40 |
| 2026-01-27 | [`079799cccf8d`](https://github.com/pytorch/executorch/commit/079799cccf8d77c015e8cbdf714c6a5e40a3adbb) | `sampling-output` | Run sampler as a method if available (#16888) | T60 |
| 2026-02-05 | [`0e89b09086de`](https://github.com/pytorch/executorch/commit/0e89b09086de271ed00a0ddd919773e335b5a66b) | `kernels` | Metal backend: import qmv_impl from MLX (#17187) | T41 |
| 2026-02-11 | [`2a12f1f3573a`](https://github.com/pytorch/executorch/commit/2a12f1f3573a81cbb8343430559bce047401c1d0) | `memory` | Arm backend: Add option to specify actual scratch size for given model (#17373) | T52 |
| 2026-02-11 | [`ff761654ae69`](https://github.com/pytorch/executorch/commit/ff761654ae69ca01c4231ef68b62fa384f1b89e4) | `kernels` | Metal backend: port quantized GEMM from MLX (#17362) | T41 |
| 2026-02-21 | [`187dc1d5f11b`](https://github.com/pytorch/executorch/commit/187dc1d5f11b4d2b029a44f6b14ee592f83443d9) | `kernels` | [ET-VK][q8ta] Add q8ta_linear_gemv op for batch-1 int8 linear | T44 |
| 2026-02-24 | [`f2fb2149d983`](https://github.com/pytorch/executorch/commit/f2fb2149d983b4d6c0f41c98041a9e36a2639ece) | `cpu-overhead` | Metal backend: commitAndContinue dispatch pipelining (#17671) | T41 |
| 2026-02-25 | [`a40ceccdb91c`](https://github.com/pytorch/executorch/commit/a40ceccdb91c4ede68437f9c157afc8fdfcb891f) | `memory` | Add Metal buffer pool with best-fit matching and LRU eviction (#17712) | T41 |
| 2026-02-25 | [`b5dbfb763413`](https://github.com/pytorch/executorch/commit/b5dbfb7634136b882981a35b96694b4f20986099) | `kv-cache` | Add support for shared CustomKVCache (#17629) | T6 |
| 2026-02-25 | [`c015241a6096`](https://github.com/pytorch/executorch/commit/c015241a6096f121b85e76bfc49cf5fc91e45aec) | `attention` | Enable native GQA and hoist mask computation for Metal SDPA (#17720) | T41 |
| 2026-02-27 | [`1f4ad079a003`](https://github.com/pytorch/executorch/commit/1f4ad079a003b9d21d30675db4e4d768bee53efe) | `graphs-compilation` | Introduce CSE pass to ExecuTorch (#17752) | T21 |
| 2026-03-02 | [`bcfb551015d1`](https://github.com/pytorch/executorch/commit/bcfb551015d1bb70fb3332a95a920737ee9b0ab3) | `memory` | Pass share_mutable_buffers through llm_config | T16 |
| 2026-03-04 | [`6412f55a54dd`](https://github.com/pytorch/executorch/commit/6412f55a54dd3ce1f4ed220a3e96ee19b8f37967) | `memory` | Share state in module (#17719) | T16 |
| 2026-03-05 | [`9d413ac8b270`](https://github.com/pytorch/executorch/commit/9d413ac8b270ecb925d92ffa77cee411d4e90ad8) | `model-architecture` | Add Qwen3.5 export support for 0.8B/2B/4B (#17800) | T9 |
| 2026-03-06 | [`1143673a0d43`](https://github.com/pytorch/executorch/commit/1143673a0d4362c1fe88c199211859bc77751614) | `build` | Suppress .eh_frame generation when EXECUTORCH_OPTIMIZE_SIZE is ON (#17906) | T61 |
| 2026-03-06 | [`6a1788b9d947`](https://github.com/pytorch/executorch/commit/6a1788b9d947dfd1bdfcbecdadf04fdd2d102e23) | `build` | Mark Kernel and KernelKey constructors constexpr (#17909) | T61 |
| 2026-03-10 | [`bad1aec67e9d`](https://github.com/pytorch/executorch/commit/bad1aec67e9d8e133efbc1b37a2335fac0cdb910) | `memory` | Xnnpack disable workspace nonlock (#17780) | T15 |
| 2026-03-14 | [`89b938a73ea1`](https://github.com/pytorch/executorch/commit/89b938a73ea11a3b8e08a24d960d5ae42032f802) | `kernels` | [ET-VK][matmul] Re-implement fp32/fp16 matmul and linear with tiled compute and blocked weight packing | T44 |
| 2026-03-17 | [`776979f22622`](https://github.com/pytorch/executorch/commit/776979f226225b9faf61839574b3d40eef3521fa) | `memory` | Fix mel spectrogram preprocessor allocating gigabytes of planned memory (#18229) | T18 |
| 2026-03-17 | [`b7ca1a4526a4`](https://github.com/pytorch/executorch/commit/b7ca1a4526a45f01c974e95238b1ce0034a49db3) | `loading-startup` | Prefetch mmap'd weight blobs to eliminate page fault bottleneck (#18236) | T13 |
| 2026-03-18 | [`71347087ec03`](https://github.com/pytorch/executorch/commit/71347087ec0341f2a562ac78ca00894b32cec75b) | `memory` | [ET-VK] Fix staging buffer allocation to check all memory types for HOST_CACHED (#18299) | T47 |
| 2026-03-20 | [`81dea6532c0d`](https://github.com/pytorch/executorch/commit/81dea6532c0d5a2da3ce48e29f939195de368b05) | `kernels` | Add fused MoE Triton kernel for CUDA backend (#18384) | T56 |
| 2026-03-20 | [`93821caa3acc`](https://github.com/pytorch/executorch/commit/93821caa3accca2b05fee1de44bfad75623e864b) | `memory` | [ET-VK][embedding] Enable embedding weight dedup with tied linear weights (#18360) | T47 |
| 2026-03-24 | [`24d1337bef0c`](https://github.com/pytorch/executorch/commit/24d1337bef0cb6d00faccf00b6a4c3786baf9ecf) | `loading-startup` | Default LLM Android model loading to mmap-only (no mlock) (#18398) | T13 |
| 2026-03-25 | [`8d43d9749f41`](https://github.com/pytorch/executorch/commit/8d43d9749f41562a27f837475be1a0964553ff37) | `kv-cache` | Add YOCO (You Only Cache Once) KV sharing support to attention layer (#18485) | T32 |
| 2026-03-30 | [`b93a21adfaf5`](https://github.com/pytorch/executorch/commit/b93a21adfaf514067db264bd1f3b9639425f694d) | `kernels` | [ET-VK] Add fused HuggingFace RoPE operator (apply_rotary_emb_hf) | T35 |
| 2026-04-01 | [`4e79ee43fafa`](https://github.com/pytorch/executorch/commit/4e79ee43fafa04cb00d863b651fe962bdb381bc5) | `kv-cache` | Voxtral Realtime: unlimited streaming via decoder ring buffer KV cache (#18637) | T32 |
| 2026-04-02 | [`fc6855d1e397`](https://github.com/pytorch/executorch/commit/fc6855d1e3971f793a7e2a5694c73c1615208f23) | `kernels` | Use scalar fast path in optimized layer_norm for small tensors (#18636) | T26 |
| 2026-04-04 | [`6020c29275f2`](https://github.com/pytorch/executorch/commit/6020c29275f2340dcadecc3e9f222be7a2ca6b82) | `loading-startup` | 2/x: Introduce new ETCoreMLModelCache that adheres to cache protocol (#18682) | T40 |
| 2026-04-04 | [`afc998987419`](https://github.com/pytorch/executorch/commit/afc998987419b4cef026e9436e0c1a79216ae5e5) | `kv-cache` | TurboQuant TQ4 KV cache compression for Qwen 3.5 MoE (#18687) | T55 |
| 2026-04-07 | [`38c5ca30c3cb`](https://github.com/pytorch/executorch/commit/38c5ca30c3cb8b6e520a4075c1fa6bb499a6c04b) | `hardware-backends` | MLX delegate (part 1) (#17803) | T42 |
| 2026-04-08 | [`dbd7d7f74b4b`](https://github.com/pytorch/executorch/commit/dbd7d7f74b4bde7224acf461c4eea9915b201359) | `kernels` | [ET-VK] Fused RMSNorm operator to fix fp16 overflow | T46 |
| 2026-04-13 | [`56d6e4d74810`](https://github.com/pytorch/executorch/commit/56d6e4d74810ec881df5cc7aaf1bda73a3ce1b08) | `kv-cache` | Rewrite attention sink from eviction to ring buffer (#18821) | T32 |
| 2026-04-14 | [`87e65acd8f34`](https://github.com/pytorch/executorch/commit/87e65acd8f341f63a758fda182436a1051cf63bf) | `attention` | SDPA decode perf improvements for qwen-3.5-35B-A3B (#18759) | T54 |
| 2026-04-15 | [`89e641657bbe`](https://github.com/pytorch/executorch/commit/89e641657bbe8d3d517cab2fae57015adf4914d4) | `memory` | [ET-VK] Lower reduce_peak_memory threshold from 500 MB to 10 MB | T47 |
| 2026-04-24 | [`476a7ef427cc`](https://github.com/pytorch/executorch/commit/476a7ef427cc4b78c8767b7ed6f3b7db82642867) | `attention` | Add recurrent gated delta rule custom op for Qwen3.5 attention (#18088) | T9 |
| 2026-04-25 | [`2330652dae1f`](https://github.com/pytorch/executorch/commit/2330652dae1f9213322112955c2380e7a020c86d) | `batching-scheduling` | Allow chunked prefill when num_prompt_tokens ) max_seq_len | T7 |
| 2026-04-26 | [`b4d450792eeb`](https://github.com/pytorch/executorch/commit/b4d450792eebb3becd9fc478bcaf72e666e53eca) | `graphs-compilation` | Add CUDA graph capture/replay for qwen 3.5 moe decode method (#18809) | T53 |
| 2026-04-27 | [`1014985bc628`](https://github.com/pytorch/executorch/commit/1014985bc6282b52d86d71c9e1f18b0bc4e1428f) | `attention` | Implement FlashDecoding++ async softmax for split-K SDPA (#18867) | T54 |
| 2026-04-27 | [`922adad72167`](https://github.com/pytorch/executorch/commit/922adad721670ddc17841b0cb2e960ba243cda87) | `memory` | Per weight constant cache (#18901) | T30 |
| 2026-04-27 | [`ad2f500c1693`](https://github.com/pytorch/executorch/commit/ad2f500c1693c5754414da25dc5627b685f9335e) | `build` | Right-size operator registry from selective build metadata (#19118) | T61 |
| 2026-04-27 | [`c1731fda3990`](https://github.com/pytorch/executorch/commit/c1731fda399028f10135fafc90a9ba2d5ed77a5a) | `sampling-output` | Add GPU-side Gumbel-max sampling for CUDA graph compatibility (#18844) | T60 |
| 2026-04-28 | [`0852840b3328`](https://github.com/pytorch/executorch/commit/0852840b3328d1e37506bb2340c178c9e30b1995) | `attention` | Revert "Add recurrent gated delta rule custom op for Qwen3.5 attentio… (#19178) | T9 |
| 2026-04-29 | [`173c9e290502`](https://github.com/pytorch/executorch/commit/173c9e290502565da54cc7638aaa73107152460a) | `hardware-backends` | [ETVK] WebGPU runtime (#18808) | T48 |
| 2026-05-11 | [`33419c04447d`](https://github.com/pytorch/executorch/commit/33419c04447d654ca2afa937eb3c885cf4f4aea2) | `attention` | On-device perf + memory optimizations: custom SDPA, on-the-fly RoPE, KV cache fix, XNNPACK workspace sharing (#19214) | T15 |
| 2026-05-12 | [`a6bfb3ecf8a0`](https://github.com/pytorch/executorch/commit/a6bfb3ecf8a09392e7de966200c0d059b49b43c0) | `sampling-output` | Allow TextDecoderRunner to reuse a persistent Sampler (#19351) | T60 |
| 2026-05-13 | [`40f4fa756cf1`](https://github.com/pytorch/executorch/commit/40f4fa756cf19f32756838621a065b61f830f80c) | `kernels` | [ET-VK] Add VK_KHR_cooperative_matrix dispatch for linear/matmul | T46 |
| 2026-05-14 | [`3a9230de32fd`](https://github.com/pytorch/executorch/commit/3a9230de32fdd077d3f7b19d842226839d1f9662) | `kernels` | [ez][ET-VK][glsl-codegen] Use mediump precision for half-precision shader variants | T46 |
| 2026-05-18 | [`1c9c115d4433`](https://github.com/pytorch/executorch/commit/1c9c115d44331a95b10624e3d8ddeabede385bf4) | `loading-startup` | [ExecuTorch][MmapDataLoader] Issue F_RDADVISE on Apple platforms in UseMadvise path (#19587) | T13 |
| 2026-05-18 | [`87b667b47bca`](https://github.com/pytorch/executorch/commit/87b667b47bca92544f957731878c72ee2cbecade) | `loading-startup` | [Executorch] Enable madvise based mmap (#19586) | T13 |
| 2026-05-22 | [`9dac74d8c087`](https://github.com/pytorch/executorch/commit/9dac74d8c087d9d654b554036088aa1668478664) | `cpu-overhead` | Improve Gemma4 MLX perf by removing redundant casts  (#19732) | T43 |
| 2026-05-23 | [`6bda6c490ed8`](https://github.com/pytorch/executorch/commit/6bda6c490ed8c2e2ac02049725b9a454dc92ec07) | `parallelism` | Globally serialize XNNPACK execution, add logging (#19742) | T15 |
| 2026-05-25 | [`ba6074c3868a`](https://github.com/pytorch/executorch/commit/ba6074c3868abb8f602a22565445b52f8b5bdfb1) | `parallelism` | Back out "Globally serialize XNNPACK execution, add logging" (#19752) | T15 |
| 2026-06-02 | [`79cbc45f252a`](https://github.com/pytorch/executorch/commit/79cbc45f252aaa9f53412d42caafe13f7d3c927b) | `memory` | memory planner to allocate element-wise output buffer in place of input (#19067) | T17 |
| 2026-06-03 | [`1b7008bdfa1c`](https://github.com/pytorch/executorch/commit/1b7008bdfa1c6cebd2ab574b9588c2277504e61d) | `loading-startup` | File-backed mmap for XNNPACK packed weights (#19862) | T14 |
| 2026-06-04 | [`19ffa55cf7e2`](https://github.com/pytorch/executorch/commit/19ffa55cf7e2be63ad9b57be614bfb58206d5336) | `kernels` | Cortex-M backend: add quantized_activation op with LUT lowering for sigmoid/tanh/silu (#19792) | T51 |
| 2026-06-04 | [`206493605e38`](https://github.com/pytorch/executorch/commit/206493605e38be3ca60d224d76c0792f239e7702) | `graphs-compilation` | XNNPACK: Remove no-op expand_copy before partitioning (#19978) | T20 |
| 2026-06-04 | [`89284808fac9`](https://github.com/pytorch/executorch/commit/89284808fac92572c5a44703fc46ecfa0d453c18) | `kernels` | [ET-VK] Activation transpose preprocess shaders + dispatch helper (#20055) | T44 |
| 2026-06-08 | [`a79f3e44ce6e`](https://github.com/pytorch/executorch/commit/a79f3e44ce6ec6c81e8542dbf3c68122900e02f7) | `kernels` | [cuda backend] introduce int8_plain_mm op (#20032) | T56 |
| 2026-06-08 | [`a9d567417f6c`](https://github.com/pytorch/executorch/commit/a9d567417f6ca74fad95745826715558b521e391) | `kernels` | [MLX][Gemma4] Introduce Q6K kernels (#20004) | T43 |
| 2026-06-10 | [`92e6a4ced262`](https://github.com/pytorch/executorch/commit/92e6a4ced262f982d7b341ea932a6d36a2a0dadd) | `kernels` | Switch to neon for interleave (#20137) | T26 |
| 2026-06-11 | [`635a884d3f83`](https://github.com/pytorch/executorch/commit/635a884d3f83bc563f586e984175ac5855dec380) | `attention` | [cuda backend] optimized L_kv threshold for sdpa implementation selection.  (#20142) | T54 |
| 2026-06-11 | [`73f61cf930ce`](https://github.com/pytorch/executorch/commit/73f61cf930ce4eca55e972c88ab66258ff101b85) | `quantization` | [Cuda] enable turboquant on gemma4 (#19891) | T55 |
| 2026-06-12 | [`630ddba1ba9e`](https://github.com/pytorch/executorch/commit/630ddba1ba9e743cea1429904e6c0250230f3b33) | `kernels` | [cuda backend] int4/8 matvec: vectorized activation load  (#20144) | T56 |
| 2026-06-12 | [`fe2e07ba59ed`](https://github.com/pytorch/executorch/commit/fe2e07ba59edcfd8fc847450a53a5f5719808c61) | `quantization` | [ExecuTorch][WebGPU] Add 4-bit weight-only quantized linear (et_vk.linear_q4gsw) | T48 |
| 2026-06-13 | [`0378fc4a46e2`](https://github.com/pytorch/executorch/commit/0378fc4a46e24d7be322eac034ab5ba3e2b02452) | `loading-startup` | Cross-load packed weight cache reuse for XNNPACK (#19988) | T14 |
| 2026-06-16 | [`0632135842ce`](https://github.com/pytorch/executorch/commit/0632135842cef160d1686613586f963d68303c3d) | `memory` | Per-entry seed in XNNPACK weights cache for XNNPACK-upgrade invalidation (#20170) | T14 |
| 2026-06-16 | [`6b5273f28983`](https://github.com/pytorch/executorch/commit/6b5273f28983a950c49bc834b50fcef4ab5114c6) | `attention` | [cuda backend] skip fully-masked KV blocks calculation in SDPA (#20198) | T54 |
| 2026-06-16 | [`71cbe9fd8e69`](https://github.com/pytorch/executorch/commit/71cbe9fd8e69a9db5838fbbed9e2178f49986e31) | `memory` | Use MS_SYNC for finalize_for_runtime to avoid compressor pressure (#20294) | T14 |
| 2026-06-16 | [`fa5fc74bbab4`](https://github.com/pytorch/executorch/commit/fa5fc74bbab483341b12e55567888cff1a3d98cc) | `kernels` | [cuda] GGUF Q6_K real packed INT6 (W6A8 dp4a) + GGUF CI export (#20229) | T56 |
| 2026-06-17 | [`574bfca56ab5`](https://github.com/pytorch/executorch/commit/574bfca56ab5bcfc5194771570da96a721eb9c9f) | `memory` | [MLX] Reduce physical footprint memory in MLX (#20342) | T42 |
| 2026-06-17 | [`66feb0adb2a1`](https://github.com/pytorch/executorch/commit/66feb0adb2a1175fc63440cd73919d8899dfe16f) | `memory` | [MLX] Reduce physical footprint memory in RingBufferKVCache for chunked prefill (#20341) | T42 |
| 2026-06-17 | [`68f07685a9a8`](https://github.com/pytorch/executorch/commit/68f07685a9a85383dbca122300168961e59f2224) | `parallelism` | Fix pthreadpool subset corruption + executor deadlock; de-nest ExecuTorch SDPA under OpenMP MKL (#20267) | T5 |
| 2026-06-18 | [`4557df5a1f5f`](https://github.com/pytorch/executorch/commit/4557df5a1f5fb32e79618ea93176f3e298a7c1e6) | `loading-startup` | Add a persistent Parakeet helper for low-latency host integrations (#18861) | T31 |
| 2026-06-18 | [`63b4c4ddba21`](https://github.com/pytorch/executorch/commit/63b4c4ddba2178057f6c614b7d58920dda5f11a4) | `memory` | Enable 128k context for Gemma4-31B CUDA  (#20316) | T55 |
| 2026-06-22 | [`366969542699`](https://github.com/pytorch/executorch/commit/3669695426996a32f59e523b800cbff1b1ce5acd) | `attention` | [cuda backend] splitk turboquant sdpa for decode (#20385) | T55 |
| 2026-06-24 | [`80b6c3414088`](https://github.com/pytorch/executorch/commit/80b6c34140882c58a755eef90c02d0feb00142b5) | `kernels` | [ExecuTorch][WebGPU] Register-tile the q4gsw quantized-linear kernel (#20500) | T48 |
| 2026-06-25 | [`42ee32d5a75a`](https://github.com/pytorch/executorch/commit/42ee32d5a75addf73678d597784833d979447fbc) | `sampling-output` | MLX: on-device token sampling with Gumbel-max (#20454) | T60 |
| 2026-06-25 | [`6021a5801f5d`](https://github.com/pytorch/executorch/commit/6021a5801f5d4c2cc8f9bfc41a3f1090cf60eadb) | `attention` | [cuda backend][gemma4_31b] TQ4 SDPA: no-spill prefill kernel + analytic causal  (#20512) | T55 |
| 2026-06-25 | [`7e0151e984cf`](https://github.com/pytorch/executorch/commit/7e0151e984cfa0a84773f821a9684da8979dce7b) | `attention` | [gemma4_31b][cuda] length-aware bf16 global attention (#20506) | T54 |
| 2026-06-25 | [`a0a730adffed`](https://github.com/pytorch/executorch/commit/a0a730adffedebfca02f9c3bb095ad60ef41c94f) | `attention` | [ExecuTorch][WebGPU] Register-tile the SDPA QK/AV kernels (#20507) | T48 |
| 2026-06-25 | [`efc7560d9327`](https://github.com/pytorch/executorch/commit/efc7560d9327d097cc2f7c1508c3ddf985269787) | `kernels` | [executorch][cuda] fuse gate/up MLP projections  (#20482) | T56 |
| 2026-06-26 | [`1227757b61d0`](https://github.com/pytorch/executorch/commit/1227757b61d0646a5c0c9c8d45afa717b7710cf4) | `parallelism` | Revert pthreadpool a56dcd7 update (backout D104906625 + dependent D108226589) (#20521) | T11, T25 |
| 2026-06-28 | [`821b5a92047f`](https://github.com/pytorch/executorch/commit/821b5a92047fab67ccf638a2be7cc3fd48808810) | `attention` | [ExecuTorch][WebGPU] Enable FlashDecoding by default for decode SDPA (runtime shape gate) (#20586) | T48 |
| 2026-06-29 | [`035b45a8f0a4`](https://github.com/pytorch/executorch/commit/035b45a8f0a4599928ec18b4207605499bf8a2ac) | `sampling-output` | Add top-k support to MLX sample (#20564) | T60 |
| 2026-06-29 | [`1acb0da45f79`](https://github.com/pytorch/executorch/commit/1acb0da45f79a33a6b8e538e1c65cbc2a9a8185d) | `memory` | gemma4_31b (MLX): don't allocate a second KV-cache copy for single-session runs (#20560) | T42 |
| 2026-06-29 | [`6386cefea784`](https://github.com/pytorch/executorch/commit/6386cefea7841e41120cbc68c71bfd8de3f8ed61) | `sampling-output` | [MLX] Qwen return last-token logits from forward; make SamplingHead operate on (B, vocab) (#20604) | T8 |
| 2026-07-01 | [`55debb5f7e53`](https://github.com/pytorch/executorch/commit/55debb5f7e53c3994083853580181d4889549b91) | `kernels` | [ExecuTorch][WebGPU] q4gsw prefill: shared-memory tiled GEMM, shape-routed (+150–303% large-K/N) (#20672) | T48 |
| 2026-07-01 | [`5b001f4dd8f6`](https://github.com/pytorch/executorch/commit/5b001f4dd8f61ebc89a96a1ffac0fafa9d1add6a) | `kernels` | [ExecuTorch][WebGPU] q4gsw decode: 2-column "bicol" GEMV (conservative -15..-35% decode latency) (#20665) | T48 |
| 2026-07-02 | [`2f02f75949a2`](https://github.com/pytorch/executorch/commit/2f02f75949a2530d69b837cdb5fc7b5ee3590d62) | `graphs-compilation` | Arm backend: Add transpose propagation pass (#20625) | T52 |
| 2026-07-08 | [`411a01e1b9e4`](https://github.com/pytorch/executorch/commit/411a01e1b9e4054a2168909a4fe1971ac5a95dbf) | `attention` | Support bf16/fp16 activations in CPU SDPA (#20611) (#20611) | T24 |
| 2026-07-10 | [`a6d812a082df`](https://github.com/pytorch/executorch/commit/a6d812a082df57898b8608f56c867140cc9da32c) | `quantization` | MLX Q5K/Q6K upgrades (#20827) | T43 |
| 2026-07-13 | [`be9b80c6b471`](https://github.com/pytorch/executorch/commit/be9b80c6b4715eda3b229211d6565ccbc84dfd29) | `loading-startup` | Prevent packed weight cache file from growing on reload (#20833) | T14 |
| 2026-07-17 | [`931ba24d20cf`](https://github.com/pytorch/executorch/commit/931ba24d20cfb80ec4c41df2d2dea739ff6c1737) | `kernels` | Add channel-wise gated delta rule custom op (#20913) | T9 |
| 2026-07-20 | [`564e65573798`](https://github.com/pytorch/executorch/commit/564e655737981859048ddac453f96d3794c860a7) | `kernels` | Two-pass optimization for channelwise gated delta rule kernel (#21020) (#21020) | T9 |
| 2026-07-21 | [`0fc1f61aa9ce`](https://github.com/pytorch/executorch/commit/0fc1f61aa9ce1a1bbefd1cc21cae2fbacdbf1c5b) | `kernels` | Revert "Two-pass optimization for channelwise gated delta rule kernel (#21020)" (#21103) | T9 |
| 2026-07-21 | [`582877834bb2`](https://github.com/pytorch/executorch/commit/582877834bb2a060bdb1d980405302b4bb5f90bb) | `attention` | [ExecuTorch][WebGPU] Fuse attention QKV projections in prefill (#21107) | T48 |
| 2026-07-21 | [`fcc1020905fc`](https://github.com/pytorch/executorch/commit/fcc1020905fcc6fbfe2fd2a11b15e01b6b985080) | `hardware-backends` | Qualcomm AI Engine Direct - improve llama3.2 3B TPS (#20903) | T50 |
| 2026-07-22 | [`266e0dc4556d`](https://github.com/pytorch/executorch/commit/266e0dc4556d884cb8548455ff9d8908720e9859) | `attention` | [ET-VK][sdpa] Vendor-adaptive head_dim output-tiling (TILE_N4=2) in GQA AV coop-GEMV | T45 |
| 2026-07-22 | [`38028312c242`](https://github.com/pytorch/executorch/commit/38028312c2421da2dd01739942ca7ac576d6d295) | `hardware-backends` | Revert "Revert "Qualcomm AI Engine Direct - improve llama3.2 3B TPS"" (#21150) | T50 |
| 2026-07-22 | [`86c3470bd435`](https://github.com/pytorch/executorch/commit/86c3470bd4351e7928210b074c505ab25c22513f) | `hardware-backends` | Revert "Qualcomm AI Engine Direct - improve llama3.2 3B TPS" (#21143) | T50 |
| 2026-07-22 | [`bd7991f4f505`](https://github.com/pytorch/executorch/commit/bd7991f4f505e30827d9d8d103525dc75b51fc39) | `attention` | [ET-VK][sdpa] Reuse shared V cache across GQA query heads in AV coop-GEMV | T45 |
| 2026-07-23 | [`17c17e428a9e`](https://github.com/pytorch/executorch/commit/17c17e428a9e1486c9e11df8505944c2809f4936) | `kernels` | Reorder channelwise gated delta rule chunked hot loops for autovectorization (#21021) (#21021) | T9 |
| 2026-07-23 | [`3389d5191877`](https://github.com/pytorch/executorch/commit/3389d51918773afb9fabb848c9b52b4bff042dd6) | `kv-cache` | Add functional update_and_attend KV-cache op (#21112) | T33 |
| 2026-07-23 | [`430b73d1cf51`](https://github.com/pytorch/executorch/commit/430b73d1cf51e5dfa7d0af593cfda9f64a7a9022) | `kernels` | Reland two-pass channelwise gated delta rule kernel + OSS-safe bench BUCK (#21105) | T9 |
| 2026-07-23 | [`8134bb23df6e`](https://github.com/pytorch/executorch/commit/8134bb23df6effa1a4976760a9a62121bb77a1c8) | `parallelism` | Add parallel chunked prefill for channelwise gated delta rule (#21061) (#21061) | T9 |
| 2026-07-28 | [`2a64e2d74660`](https://github.com/pytorch/executorch/commit/2a64e2d746607ebc8f99d44f70a841a35b5481dd) | `attention` | Fix GDN channelwise_gated_delta_rule chunked-prefill NaN for tiny decay (#21417) | T9 |
| 2026-07-28 | [`32f56beb7247`](https://github.com/pytorch/executorch/commit/32f56beb724753e6690790164943695368419407) | `kv-cache` | Add off-graph KV-cache SequenceCache and flat policy (#21412) | T33 |
| 2026-07-28 | [`4019e4c0addc`](https://github.com/pytorch/executorch/commit/4019e4c0addc6eda8e1af6cf4c4fac5d02684720) | `hardware-backends` | [xnnpack] Support bf16 delegation for fully-connected (#21409) | T24 |
| 2026-07-29 | [`a886f38702c1`](https://github.com/pytorch/executorch/commit/a886f38702c1ac6dbf0c94d39c85965957f63512) | `hardware-backends` | Revert "[xnnpack] Support bf16 delegation for fully-connected (#21409)" | T24 |
| 2026-07-31 | [`849f9d87de69`](https://github.com/pytorch/executorch/commit/849f9d87de694a42414af12a0a2de830381754db) | `kv-cache` | [MLX] Grow the KV-cache pool on demand (#21525) | T33 |
| 2026-07-31 | [`bc13a7b5337b`](https://github.com/pytorch/executorch/commit/bc13a7b5337b41d02c7007e00ee4f069616339ef) | `kv-cache` | [MLX] Add off-graph KV-cache flat runtime (#21501) | T33 |
| 2026-07-31 | [`c2221eb52898`](https://github.com/pytorch/executorch/commit/c2221eb528983a1ba8b1fe3d9c4f1143f254f700) | `attention` | Support grouped state heads in GDN attention (#21402) | T9 |
| 2026-07-31 | [`d29706ab8cf7`](https://github.com/pytorch/executorch/commit/d29706ab8cf7de53e566271fa33e91876f321789) | `hardware-backends` | Support bf16 delegation for fully-connected (#21493) | T24 |
| 2026-08-01 | [`9789eea32706`](https://github.com/pytorch/executorch/commit/9789eea327069b90ecb9fc7b250b340f49b237e2) | `kernels` | [ExecuTorch][llm] Wire --use_moe_quantized_op through export pipeline and LLM config (#21540) | T28 |
| 2026-08-01 | [`b623687705ff`](https://github.com/pytorch/executorch/commit/b623687705ff354d4a303a211426ca51e323c1e9) | `kernels` | [ExecuTorch][llm] Add quantized_moe_ffn custom op with C++ kernel (#21533) | T28 |
| 2026-08-01 | [`cb5e32fa8076`](https://github.com/pytorch/executorch/commit/cb5e32fa80769062a6ee34c5a210708d4c4e9f6d) | `kernels` | [ExecuTorch][llm] Fuse w1+w3 into single GEMM in quantized_moe_ffn (#21538) | T28 |
| 2026-08-07 | [`82fcf09f775c`](https://github.com/pytorch/executorch/commit/82fcf09f775ccf69c903b4e0d5cfa53199ef654a) | `attention` | Add large CUDA DFlash target prefill and small-query SDPA (#21628) | T59 |
| 2026-08-11 | [`84b2b8a9b627`](https://github.com/pytorch/executorch/commit/84b2b8a9b627aa34112cd062bb0b012a4d403dac) | `kernels` | force neon vectorization for ios (#21479) | T9 |
| 2026-08-18 | [`7615f3d47696`](https://github.com/pytorch/executorch/commit/7615f3d4769616277f552e0073aef63c70399a2f) | `attention` | Support scalar (non-channelwise) decay in the GDN kernels (#21844) | T9 |
| 2026-08-20 | [`1d4df21a8504`](https://github.com/pytorch/executorch/commit/1d4df21a8504534e43821ae659b03d3157cff11a) | `kv-cache` | Support sliding-window layers on the smart_mask cache ring (#21929) | T34 |
| 2026-08-20 | [`98cf058ee88c`](https://github.com/pytorch/executorch/commit/98cf058ee88c9ed49b7059837a07d0f3cb843b8b) | `speculative-decoding` | [RFC] DFlash (#20840) | T59 |
| 2026-08-25 | [`b584d82b4b87`](https://github.com/pytorch/executorch/commit/b584d82b4b87006c1392feceffc3dcf3e18791a6) | `memory` | Add a capacity-aware memory planner over a target memory map (#21821) | T1 |
| 2026-08-26 | [`5c119448b03b`](https://github.com/pytorch/executorch/commit/5c119448b03b4d38dbf6705d574f14afcbc4086b) | `build` | Ship the TorchAO kernels in the wheel (#22187) | T28 |
| 2026-08-26 | [`c853622dc036`](https://github.com/pytorch/executorch/commit/c853622dc0368c5ef333869c045644c80e3cc9d0) | `memory` | [cuda backend] share AOTI weights by FQN across methods (#21823) | T53 |
| 2026-08-26 | [`fd677f301837`](https://github.com/pytorch/executorch/commit/fd677f3018371566b25372f05d401d02351388f9) | `hardware-backends` | Remove the deprecated MPS backend (#22181) | T41 |
| 2026-08-27 | [`51fa9416ce0b`](https://github.com/pytorch/executorch/commit/51fa9416ce0b0eb810fe211c1e182aa8479aaafe) | `memory` | Memory planning: Support shared_allocation with offset (#21840) | T1 |
| 2026-08-27 | [`d58fc25588bb`](https://github.com/pytorch/executorch/commit/d58fc25588bbfc907bcbe5ef074f93171e67064e) | `attention` | Prevent Voxtral NaNs in CUDA split-K attention (#22133) | T54 |
| 2026-09-01 | [`5b829f9b33cc`](https://github.com/pytorch/executorch/commit/5b829f9b33cc73cdbe13053e199822b4e2b73594) | `attention` | Enable use_sdpa_with_kv_cache in the qwen3_5 example config (#22390) | T6 |
| 2026-09-01 | [`913315313a0c`](https://github.com/pytorch/executorch/commit/913315313a0c1e76a0b0cd0840f5f9b98732190c) | `batching-scheduling` | Add scheduler for batched requests (#22035) | T58 |
| 2026-09-01 | [`9161ce1aa602`](https://github.com/pytorch/executorch/commit/9161ce1aa602241dbaf9a70c1b5b59f7f4ea4f25) | `memory` | Keep the CUDA memory pool warm between delegates (#22312) | T53 |
| 2026-09-01 | [`e4e7a695388f`](https://github.com/pytorch/executorch/commit/e4e7a695388fad0ae615e5a8a53f2c7a9d4a3bd0) | `batching-scheduling` | Adds batching executor (#22115) | T58 |
| 2026-09-02 | [`902fcf5e3f5c`](https://github.com/pytorch/executorch/commit/902fcf5e3f5ca7a29e259f7a7d6f25c5b57ee97a) | `kernels` | Fix SLEEF preprocessor macro name to match ATen vec headers | T26 |
| 2026-09-08 | [`98bcd679f6bb`](https://github.com/pytorch/executorch/commit/98bcd679f6bb9e4185035575386bffa9c69338e5) | `batching-scheduling` | Add an executor for batched generation (#22534) | T58 |
| 2026-09-09 | [`a33ac10541b9`](https://github.com/pytorch/executorch/commit/a33ac10541b9d2de5f95bde4f16cfe6c2fbff1fc) | `attention` | Revert "Optimize CPU SDPA for ring attention" (#22660) | T22 |
| 2026-09-09 | [`ad2de690ce06`](https://github.com/pytorch/executorch/commit/ad2de690ce06dc46eaec72fb07d3e9d2172f4869) | `attention` | Optimize CPU SDPA for ring attention (#22358) | T22 |
| 2026-09-09 | [`d9b3e457ccd5`](https://github.com/pytorch/executorch/commit/d9b3e457ccd5db188fe659655609ae859554d519) | `build` | CMake support for quantized MoE optimized build (#22547) | T28 |
| 2026-09-10 | [`3470baafb9ad`](https://github.com/pytorch/executorch/commit/3470baafb9ad743b95f2d7be628669c272c9838b) | `attention` | SDPA: skip the non-attendable key columns (#22112) | T22 |
| 2026-09-10 | [`3faa2e4d0771`](https://github.com/pytorch/executorch/commit/3faa2e4d077123181529472a75a9e82d8cbf2542) | `kernels` | [ET-VK] Scale reduction workers with the length of the reduction (#22348) | T46 |
| 2026-09-10 | [`a081a3da09f4`](https://github.com/pytorch/executorch/commit/a081a3da09f4ab40320a47ba16dbd6a16fd48651) | `loading-startup` | [executorch][native] Load .ptn constants on demand | T37 |
| 2026-09-11 | [`473d150b5b95`](https://github.com/pytorch/executorch/commit/473d150b5b957698ffd28b79e96495722ba69880) | `cpu-overhead` | Arm backend: Stop re-creating Ethos-U driver objects per inference on Linux | T52 |
| 2026-09-12 | [`a350a629c8ce`](https://github.com/pytorch/executorch/commit/a350a629c8ce38595137635d5f487dd7edcc3ebb) | `build` | Ship the TorchAO kernels on the Linux aarch64 wheel too (#22300) | T28 |
| 2026-09-14 | [`1d95a2acf7f6`](https://github.com/pytorch/executorch/commit/1d95a2acf7f6b182a3198caaf3a60f8a70bfee36) | `attention` | [CUDA] Tune hardware-aware split-K decode scheduling (#22190) | T54 |
| 2026-09-14 | [`645ec9262ffb`](https://github.com/pytorch/executorch/commit/645ec9262ffb6e10031b712c687c0fb4976882ec) | `attention` | [CUDA] Elide dense causal masks in long-context prefill (#22189) | T54 |
| 2026-09-14 | [`9939f2b8981a`](https://github.com/pytorch/executorch/commit/9939f2b8981acc7c425f75f668858bddcb002515) | `loading-startup` | Avoid zero-filling XNNPACK cache allocations (#22617) (#22617) | T14 |
| 2026-09-14 | [`e37af234c8b0`](https://github.com/pytorch/executorch/commit/e37af234c8b0cc9bafc9cef73cd48bf55942e517) | `parallelism` | Avoid nested thread-pool locking in 'parallel_for' (#22663) | T11 |
| 2026-09-15 | [`2f964f818d2b`](https://github.com/pytorch/executorch/commit/2f964f818d2bbce9a3cebb3cf90bfe3a240741ea) | `kernels` | [ET-VK] Scale softmax workers with the row length and reduce as a tree (#22349) | T46 |
| 2026-09-15 | [`6e2e55cc1751`](https://github.com/pytorch/executorch/commit/6e2e55cc1751201d218a0891678a8bc7b48e424d) | `attention` | Use Accelerate for quantized SDPA prefill on Apple (#22760) (#22760) | T23 |
| 2026-09-15 | [`e2323a0dc6eb`](https://github.com/pytorch/executorch/commit/e2323a0dc6eb56ababf02f1b268e8b4718564105) | `kernels` | Vectorize min + max and add fused minmax (#22759) (#22759) | T27 |
| 2026-09-16 | [`ccecb93dfd68`](https://github.com/pytorch/executorch/commit/ccecb93dfd68343ecbe2b4a9315280088f4ffe82) | `attention` | Limit softmax to causally valid keys (#22483) | T22 |
| 2026-09-17 | [`56dc50b3f119`](https://github.com/pytorch/executorch/commit/56dc50b3f119410a0f35053b11bf066df835bb10) | `graphs-compilation` | Promote NXP redundant Q/DQ cleanup to to_edge (#22905) | T51 |
| 2026-09-18 | [`338ac76122c3`](https://github.com/pytorch/executorch/commit/338ac76122c3be5efe391a0d64e7b851d9ff611a) | `memory` | Erase the cat/slice/select nop ops after memory planning (#22651) | T17 |
| 2026-09-18 | [`3fd80c74df5f`](https://github.com/pytorch/executorch/commit/3fd80c74df5fe7ea5ddc465be0c93532ce180c27) | `memory` | Fix use-after-free of unpacked constants in the XNNPACK weights cache (#22779) | T14 |
| 2026-09-21 | [`067632da1584`](https://github.com/pytorch/executorch/commit/067632da15842abfb1d1192e73bcfe7f954dc37f) | `memory` | MLX: bound the lazy graph so a method's peak memory is not its whole graph (#22932) | T42 |
| 2026-09-21 | [`32fb20652393`](https://github.com/pytorch/executorch/commit/32fb206523934e6f59750affc8a0d1f94288cfad) | `kernels` | Add KleiDI BF16 GEMM and SDPA dispatch (#22886) | T24 |
| 2026-09-21 | [`3887eeaaa342`](https://github.com/pytorch/executorch/commit/3887eeaaa3428fca94d59287cc54317941a8123b) | `hardware-backends` | Qualcomm AI Engine Direct - HF LLM Optimization Stage 1 (#22170) | T50 |
| 2026-09-21 | [`3b065a64920f`](https://github.com/pytorch/executorch/commit/3b065a64920fcd38d08acd8b76eb7b601730b399) | `graphs-compilation` | Add fused rope pass (#22918) | T35 |
| 2026-09-22 | [`8734b061f117`](https://github.com/pytorch/executorch/commit/8734b061f1171e9376c8e8f36208532d30dea411) | `attention` | [CUDA] Use Triton TMA for long-context causal prefill (#22414) | T54 |
| 2026-09-25 | [`419964398178`](https://github.com/pytorch/executorch/commit/4199643981782b3c34cf3922e083e0f80b7a5628) | `memory` | MLX: release a temp slot once its chain is done with it (#23109) | T42 |
| 2026-09-29 | [`0f2c4fcb68df`](https://github.com/pytorch/executorch/commit/0f2c4fcb68dfacc90e59262df0797bce1a8fce07) | `attention` | SDPA: use exp_u20 for the softmax exponential (#22082) | T5 |
| 2026-10-01 | [`5b1be3944c50`](https://github.com/pytorch/executorch/commit/5b1be3944c502b80f0573c78545e10f982c615d7) | `loading-startup` | [executorch][native] Map PTN packages and view constants in place (#23335) | T37 |
| 2026-10-01 | [`7cfcde74a818`](https://github.com/pytorch/executorch/commit/7cfcde74a818f3cf200d174e3248b2e5fcfd069b) | `loading-startup` | Stop importing exir when loading the runtime from Python (#23301) | T31 |
| 2026-10-01 | [`c589d6c66098`](https://github.com/pytorch/executorch/commit/c589d6c6609863206167267daa8cf504d2e97a78) | `quantization` | [executorch][native] Let quantized weights feed ops directly (#23336) | T37 |
| 2026-10-01 | [`e78c79217625`](https://github.com/pytorch/executorch/commit/e78c79217625695604177e68848db68dcfdd01ae) | `kv-cache` | [executorch][cuda] Add dynamic off-graph KV runtime manager (#23293) | T33 |
| 2026-10-05 | [`128e126ad5f6`](https://github.com/pytorch/executorch/commit/128e126ad5f64c8b387c22cf9ed9432ac2b0a966) | `batching-scheduling` | [LLM serving 3/x] Bridge serving requests to the batching runner (#23284) | T58 |
| 2026-10-05 | [`b3b82cd10588`](https://github.com/pytorch/executorch/commit/b3b82cd10588af0669b4a98216afd7c2260eb952) | `hardware-backends` | [executorch][native-vk] Add the Vulkan engine (#23455) | T36 |
| 2026-10-07 | [`5ef276786635`](https://github.com/pytorch/executorch/commit/5ef276786635b579faa60b38c8556ce712d209c5) | `memory` | Preserve in-place result aliases and lifetimes during memory planning (#23526) | T17 |
| 2026-10-07 | [`9c3bcd80eb55`](https://github.com/pytorch/executorch/commit/9c3bcd80eb5539d81b598773e3277a58e8a41460) | `memory` | Revert "Preserve in-place result aliases and lifetimes during memory planning…" | T17 |
| 2026-10-07 | [`aaa31adfff59`](https://github.com/pytorch/executorch/commit/aaa31adfff5915fa773d5e954850c60ca4f08f3d) | `graphs-compilation` | [Vulkan] Fuse SwiGLU elementwise operations (#22979) | T35 |
| 2026-10-07 | [`ad434a39ea82`](https://github.com/pytorch/executorch/commit/ad434a39ea82238306d0addd02280aab2486900c) | `kernels` | Optimized HiFi4 kernel for 4- and 6-bit packed weights (#23501) | T49 |
| 2026-10-07 | [`f11a5f8ff38d`](https://github.com/pytorch/executorch/commit/f11a5f8ff38d3f3a4593d1c5054107ce45315ef4) | `kernels` | Arm backend: Enable quantized softplus lowering through TOSA TABLE (#23522) | T51 |
| 2026-10-08 | [`1b9c4012678b`](https://github.com/pytorch/executorch/commit/1b9c4012678b9fb37081f249b0d93ebcebb9652f) | `batching-scheduling` | [executorch][cuda] Add CudaExecutor (#23619) | T58 |
| 2026-10-08 | [`2c982ac23664`](https://github.com/pytorch/executorch/commit/2c982ac236645ab712a746a4391e3d1e852b1646) | `kernels` | [executorch][cuda] Add QuantizedGemmFamily: per-M quantized GEMM ops with format-owned legality and shared dispatch | T57 |
| 2026-10-08 | [`541a2fab6219`](https://github.com/pytorch/executorch/commit/541a2fab62195a2212fcf16afe152358ae4feb11) | `memory` | Preserve in-place lifetimes and buffer allocation (#23563) | T17 |
| 2026-10-08 | [`8e4ec35a3efd`](https://github.com/pytorch/executorch/commit/8e4ec35a3efdf8e7ea635368c09a3d4e98a364af) | `kernels` | Vulkan: narrow the int4 linear output tile on Mali | T44 |
| 2026-10-08 | [`ada2ec03412f`](https://github.com/pytorch/executorch/commit/ada2ec03412fb95b33f3cb8ea02d5a82953d4a2b) | `tooling` | [executorch][cuda] Time AOTI autotune candidates with CUDA graphs so a busy CPU does not decide the pick | T57 |
| 2026-10-08 | [`c21619991d48`](https://github.com/pytorch/executorch/commit/c21619991d485dbe6bbd42bd5a1ff2df364c4697) | `memory` | Let delegate backends declare memory-planned scratch buffers (#21985) | T29, T52 |
| 2026-10-08 | [`d2756830a81a`](https://github.com/pytorch/executorch/commit/d2756830a81a67cefec3b3d948dd695e27a95814) | `kernels` | [executorch][cuda] Pick launch-time kernel parameters such as split-K by timing them during AOTI compile | T57 |
| 2026-10-08 | [`f447c1887d06`](https://github.com/pytorch/executorch/commit/f447c1887d065a5689c20e06eadaa75cf8f299e6) | `kernels` | [executorch][cuda] Run INT4 decode linears on autotuned QuantizedGemmFamily Triton kernels and delete the int4_plain_mm  | T56, T57 |
| 2026-10-09 | [`059d240c99f8`](https://github.com/pytorch/executorch/commit/059d240c99f89001138f22f712acaf4d875676f4) | `batching-scheduling` | [muse-glimmer] Add MLX batching and streaming serving (#23546) | T58 |
| 2026-10-09 | [`8f64beb788cf`](https://github.com/pytorch/executorch/commit/8f64beb788cfc35482c5e435d727f41235e7e21b) | `attention` | [Vulkan] Batch GQA AV reductions during decode (#23003) | T45 |
| 2026-10-14 | [`02b9df3da534`](https://github.com/pytorch/executorch/commit/02b9df3da534fd7e1fb7a9068ae4603a5c5331ed) | `kernels` | CUDA: fuse planar Q5_K GEMM for M8 through M64 (#23800) | T56 |
| 2026-10-14 | [`0eba76c3a844`](https://github.com/pytorch/executorch/commit/0eba76c3a844c3818a890eb9fdea5c6bbced3bf6) | `kernels` | Packed HiFi FC: 32-bit loop counters and a vectorized input sum | T49 |
| 2026-10-14 | [`2b439d684002`](https://github.com/pytorch/executorch/commit/2b439d68400254e900a4be66cd2b3b1aba656d5a) | `attention` | [executorch][native-ggml] Lower HuggingFace Llama attention ops on the ggml engine (#23831) | T39 |
| 2026-10-14 | [`2f62fb2f3720`](https://github.com/pytorch/executorch/commit/2f62fb2f37207822cc0e8ced4154b9d180946873) | `cpu-overhead` | [executorch][native-ggml] Replay ggml graphs for repeated input shapes (#23836) | T36 |
| 2026-10-14 | [`33fbfe38e2c4`](https://github.com/pytorch/executorch/commit/33fbfe38e2c4f85dcb4c28f63ae11e24fa9e9ba1) | `graphs-compilation` | [executorch][native-ggml] Lower SiLU-gated products to SwiGLU (#23839) | T35 |
| 2026-10-14 | [`6e7819fb1ac5`](https://github.com/pytorch/executorch/commit/6e7819fb1ac57b2fd76d6f2701088dcfcfaa02e4) | `quantization` | [executorch][native-ggml] Support GGUF Q6_K PackedQuant weights (#23837) | T37 |
| 2026-10-14 | [`8656f636c717`](https://github.com/pytorch/executorch/commit/8656f636c717d199e4426afca373a46952b6b2f7) | `cpu-overhead` | [executorch][native-ggml] Reuse integer casts and attention masks across ops (#23838) | T39 |
| 2026-10-14 | [`94065b7d3780`](https://github.com/pytorch/executorch/commit/94065b7d3780bd62eae755ae4838c22cf183fcce) | `memory` | [executorch][native-ggml] Keep strided permutations as views (#23854) | T38 |
| 2026-10-14 | [`96887ee790ea`](https://github.com/pytorch/executorch/commit/96887ee790ea34f46d7c7f97ee57ae49bd372277) | `memory` | [executorch][native-ggml] Share storage for no-op copies (#23840) | T38 |
| 2026-10-14 | [`bfb3a995ee52`](https://github.com/pytorch/executorch/commit/bfb3a995ee52f84c9861a0fa8ac5f87e72446a2a) | `hardware-backends` | [executorch][native-ggml] Add a ggml engine (#23826) | T36 |
| 2026-10-14 | [`cd3e4dcd6677`](https://github.com/pytorch/executorch/commit/cd3e4dcd6677fbade995be74dae044b6f056909d) | `attention` | [executorch][native-ggml] Attend only the key prefix a mask leaves open (#23856) | T39 |
| 2026-10-14 | [`e97f481dd15c`](https://github.com/pytorch/executorch/commit/e97f481dd15c50d96077b7f3af0d742f2c85992a) | `loading-startup` | [executorch][native-ggml] Load ggml constants from package views without an extra copy (#23835) | T37 |
| 2026-10-15 | [`e08fe953bd36`](https://github.com/pytorch/executorch/commit/e08fe953bd36fcfb057d67c39bff794b5ea43d42) | `kernels` | move kleidi support to opt-out (#23416) | T3 |
| 2026-10-16 | [`3fe5cbebbdff`](https://github.com/pytorch/executorch/commit/3fe5cbebbdffa43ad41e675ac2ac38dedf80ee49) | `hardware-backends` | Run WebGPU models in browser Wasm (#23938) (#23938) | T48 |
| 2026-10-16 | [`bb7848800655`](https://github.com/pytorch/executorch/commit/bb78488006559d157cfaac80efd99be3a79dc1b9) | `speculative-decoding` | [CUDA] Enable M16 DFlash and copy only committed hidden rows (#23896) | T59 |
| 2026-10-20 | [`b03201273c83`](https://github.com/pytorch/executorch/commit/b03201273c83f277d7389629396d6794e4055ea0) | `hardware-backends` | Playground: ask before loading models too big for phones and tablets (#24030) | T48 |
| 2026-10-20 | [`c8ce66c51335`](https://github.com/pytorch/executorch/commit/c8ce66c513358701d89f9f496f9e70a57fc02cfa) | `speculative-decoding` | [executorch][muse] Verify CUDA DFlash drafts on device under any sampling (#24042) | T59 |
| 2026-10-22 | [`b963cb9a0f93`](https://github.com/pytorch/executorch/commit/b963cb9a0f93ae3b591d0c06cc7120d3bac04c0d) | `kernels` | Packed HiFi FC: fused 4-bit kernel on HiFi4 (#23910) | T49 |
| 2026-10-26 | [`c43603228747`](https://github.com/pytorch/executorch/commit/c4360322874708a1dfa1613da1bd7a57d11852bd) | `memory` | [MLX] Release the backend buffer cache after each Muse Glimmer batched forward (#24157) | T42 |
| 2026-10-27 | [`cef2de7db2cc`](https://github.com/pytorch/executorch/commit/cef2de7db2ccc1d745fd1ce1eb57f20c31655ff7) | `memory` | Let a backend share one delegate across calls of the same lowered module (#24127) | T30 |
| 2026-10-28 | [`149bba5a2805`](https://github.com/pytorch/executorch/commit/149bba5a2805de817e3c226e020d83aaa76406f0) | `memory` | Release packed-only constants after CPU backend preparation (#24235) | T12 |
| 2026-10-28 | [`5454f0253404`](https://github.com/pytorch/executorch/commit/5454f02534041f253c4b6b399f0fed9f702a3738) | `quantization` | Qualcomm AI Engine Direct - Lower LPBQ linear as conv2d on HTP to avoid FullyConnected block-scale over-read bug (#24061 | T51 |
| 2026-10-28 | [`99ad27f94c56`](https://github.com/pytorch/executorch/commit/99ad27f94c56c00170bf9a691d381d8c80168ad1) | `hardware-backends` | Arm backend: Decompose gated DeltaNet for TOSA delegation (#24201) | T50 |
| 2026-10-28 | [`d5e836266332`](https://github.com/pytorch/executorch/commit/d5e8362663328b548475e7564cb82f9c15713348) | `hardware-backends` | Add ESP-NN delegate backend for Espressif ESP32-S3 / ESP32 (#23956) | T49 |
| 2026-10-29 | [`a12abb90ac9c`](https://github.com/pytorch/executorch/commit/a12abb90ac9c3138b6d87a021d5e8fa93d1c8f9e) | `serving-io` | Arm backend: Enable zero copy IO. (#24276) | T52 |
| 2026-10-30 | [`aed328df53ef`](https://github.com/pytorch/executorch/commit/aed328df53ef2cf6a992026b4a577e83baf3126e) | `serving-io` | Let a Core ML model read and write bound pixel buffers in place (#24261) | T40 |
| 2026-10-30 | [`b50c57116631`](https://github.com/pytorch/executorch/commit/b50c5711663182a584b621096039249e18ed1cec) | `kernels` | honor per-model packed-LHS disable in XNNPACK (#24245) | T3 |
| 2026-11-02 | [`e68a824ca116`](https://github.com/pytorch/executorch/commit/e68a824ca11632086ee8f1caaa788de751c7deaf) | `parallelism` | Limit the default thread pool to the allowed CPUs on Linux (not Android) (#24395) | T10 |
| 2026-11-02 | [`f2564fb486c0`](https://github.com/pytorch/executorch/commit/f2564fb486c07844d39e2eb91c7ff39b68e0dc3e) | `memory` | Arm backend: Enable planned Ethos-U scratch (#24336) | T52 |
| 2026-11-05 | [`4bce1e15c7d1`](https://github.com/pytorch/executorch/commit/4bce1e15c7d1f0a01cceacf3fe6c08908f87441e) | `memory` | Plan dynamic-shape buffers by the exact largest size when it is cheap (#24610) | T18 |
| 2026-11-05 | [`983f363c4f41`](https://github.com/pytorch/executorch/commit/983f363c4f41f12f9b2159884553e886f7e2b762) | `kernels` | [ET-VK][runtime] Default to x-major local workgroups | T46 |
| 2026-11-06 | [`558c071ef273`](https://github.com/pytorch/executorch/commit/558c071ef27376516f8a27a6206e8488d35efe24) | `graphs-compilation` | [XNNPACK] Keep NHWC across scalar and low-rank broadcast operands (#24183) | T20 |
| 2026-11-09 | [`69d9244cc639`](https://github.com/pytorch/executorch/commit/69d9244cc6395622083059a4c3ac13441ba82a64) | `build` | [MLX] Raise default macOS deployment target to 26.2 for NAX (#24803) | T43 |
| 2026-11-09 | [`e34f8cf592e3`](https://github.com/pytorch/executorch/commit/e34f8cf592e324cd8974ac6d569af75a82ec5258) | `parallelism` | Keep a loaded XNNPACK method's thread pool alive, and ship threadpool.h in the wheel (#24770) | T11 |
| 2026-11-10 | [`e50202ab9eb4`](https://github.com/pytorch/executorch/commit/e50202ab9eb45c03f18ade76ffb808205413f8a0) | `build` | Revert "[MLX] Raise default macOS deployment target to 26.2 for NAX" (#24868) | T43 |
| 2026-11-11 | [`0f6ba971fe17`](https://github.com/pytorch/executorch/commit/0f6ba971fe17cf6ab52c179ad7f33034cfa72038) | `kernels` | [ET-VK] Use int8 dot product shaders only where the driver accelerates them | T44 |
| 2026-11-11 | [`12af88c70af6`](https://github.com/pytorch/executorch/commit/12af88c70af6b15257d28b8f62fb9bb46d493ace) | `kv-cache` | Capture every prompt end in the shared LLM serving prefix cache (#24624) | T58 |
| 2026-11-11 | [`85d45414d9ea`](https://github.com/pytorch/executorch/commit/85d45414d9ea32e85910cb6cb8a2e79b91273aca) | `loading-startup` | [ET-VK][runtime] Remove the warmup_execute_after_compile option | T47 |
| 2026-11-11 | [`ebd18cb352b8`](https://github.com/pytorch/executorch/commit/ebd18cb352b8966a6804cb1756dbed384f7a9dc2) | `build` | [MLX] Default to macOS 26.2 deployment target when SDK and host support NAX (#24936) | T43 |
| 2026-11-11 | [`f85132f1a11b`](https://github.com/pytorch/executorch/commit/f85132f1a11bf523d28fc966ede4682f12d4ee73) | `memory` | Remove no-op copies so mutated inputs are reinplaced after to_edge_transform_and_lower (#23583) | T17 |
| 2026-11-12 | [`7fa0b8a5b963`](https://github.com/pytorch/executorch/commit/7fa0b8a5b9639546aaec2e1f2372d91c006d7eeb) | `hardware-backends` | [XNNPACK] Delegate GEMMs whose weight is computed from parameters (#24352) | T19 |
| 2026-11-12 | [`a2cd31227a32`](https://github.com/pytorch/executorch/commit/a2cd31227a32985ce8421954f72ff9c67d00b781) | `loading-startup` | Import torch only when the Python runtime needs it, warn before outputs follow inputs, and upload bfloat16 without torch | T31 |
| 2026-11-13 | [`56e149576264`](https://github.com/pytorch/executorch/commit/56e1495762646606b3a699e437e8214b2e7664fb) | `kernels` | [ET-VK][conv2d] Add a Winograd F(4x4, 3x3) route for 3x3 convs | T46 |
| 2026-11-14 | [`b3b565b5b62f`](https://github.com/pytorch/executorch/commit/b3b565b5b62f5e03d57c9054b5a2570a04f0d937) | `kernels` | [XNNPACK] Lower depthwise transposed convs as polyphase depthwise convs + depth_to_space (#24114) | T20 |
| 2026-11-16 | [`0ec703e1ea7b`](https://github.com/pytorch/executorch/commit/0ec703e1ea7b44348cec24e39bd892d96b28e2f2) | `memory` | Arm backend: Plan Ethos-U scratch I/O with range-aware allocation (#25112) | T52 |
| 2026-11-16 | [`dba0550337f6`](https://github.com/pytorch/executorch/commit/dba0550337f64633597bbb374811eadb0ba43603) | `memory` | Write each CUDA weight once across methods (#25059) | T53 |
| 2026-11-16 | [`ef93dd827be7`](https://github.com/pytorch/executorch/commit/ef93dd827be7a20807a9664063453db007c8f225) | `graphs-compilation` | [XNNPACK] Run softmax in NCHW (#25078) | T20 |
| 2026-11-16 | [`f08dfa2e3ff8`](https://github.com/pytorch/executorch/commit/f08dfa2e3ff853acb08b4755192dadcc343da829) | `kernels` | Add optimized embedding_bag kernel (#24851) (#24851) | T11 |
| 2026-11-18 | [`43686d174542`](https://github.com/pytorch/executorch/commit/43686d174542418f6d055b4eb7565e2912a9efdc) | `attention` | [Native] Serve kvcache::update_and_attend in the ggml engine (#24637) | T33 |
| 2026-11-18 | [`5fb06a3bde33`](https://github.com/pytorch/executorch/commit/5fb06a3bde3380e9ab26c3b253355b5976fedb27) | `graphs-compilation` | Fold weight transposes at export time in to_executorch (#25108) | T21 |
| 2026-11-18 | [`7bd65d6d3352`](https://github.com/pytorch/executorch/commit/7bd65d6d33528a549778f3a826495e10e6fe6e37) | `kernels` | [executorch][cuda] Choose among a call's implementations by measuring them on the export GPU (#25277) | T57 |
| 2026-11-19 | [`2adf1e8ff5ef`](https://github.com/pytorch/executorch/commit/2adf1e8ff5ef933888ef7a8da9f2622c8931d3c0) | `kernels` | [XNNPACK] Lower dense transposed convs as one polyphase conv + depth to space (#25037) | T20 |
| 2026-11-19 | [`684028532783`](https://github.com/pytorch/executorch/commit/68402853278399c8930f5199ccfcb4b4f2c3833f) | `kernels` | [ET-VK] Cooperative-matrix kernels for 4-bit linear on Intel Xe2 and NVIDIA (#24000) | T46 |
| 2026-11-21 | [`8c3f75dfb1d7`](https://github.com/pytorch/executorch/commit/8c3f75dfb1d70ad12161ab3c42b06b7e7a65e8ce) | `speculative-decoding` | [MLX] Avoid standalone target forwards between DFlash rounds (#25337) | T59 |
| 2026-11-23 | [`0fb29cb64d3f`](https://github.com/pytorch/executorch/commit/0fb29cb64d3f59bc9368aed3de31c4b227588fc8) | `quantization` | [executorch][native-ggml] Run weight-only quantized matmuls in F32 when activation quantization is off | T37 |
| 2026-11-23 | [`366220c4cc1d`](https://github.com/pytorch/executorch/commit/366220c4cc1d552c1e3e07b20227adbf7979c208) | `attention` | [executorch][native-ggml] Evaluate slices of host integers for key extents | T39 |
| 2026-11-23 | [`96c1c4bd9c19`](https://github.com/pytorch/executorch/commit/96c1c4bd9c193ebe11554d2ecea95ea81410f864) | `graphs-compilation` | [executorch][native-aot] Fuse M-RoPE over text positions into native.rope | T35 |
| 2026-11-23 | [`c52683d52395`](https://github.com/pytorch/executorch/commit/c52683d523956a91f2f23e86e02b4d8515314f96) | `quantization` | [executorch][native-aot] Keep out_proj quantized by permuting its input | T37 |
| 2026-11-23 | [`d46adde9ea27`](https://github.com/pytorch/executorch/commit/d46adde9ea270a36f48e6f5a1ce8f81688506d6a) | `quantization` | [executorch][native-ptn] Support GGUF Q8_0 on every engine | T37 |
| 2026-11-23 | [`e1bb9d854499`](https://github.com/pytorch/executorch/commit/e1bb9d8544996e68cb61e489a39021e840c992e9) | `memory` | [executorch][native-ggml] Size ggml graphs and the scheduler from each built graph | T36 |
| 2026-11-24 | [`08bf3a2485a2`](https://github.com/pytorch/executorch/commit/08bf3a2485a251efe0da920f356628c483357a91) | `kernels` | [executorch][native-ggml] Lower native::gated_delta_rule to ggml_gated_delta_net | T9 |
| 2026-11-24 | [`09d46a77bdf5`](https://github.com/pytorch/executorch/commit/09d46a77bdf55139afb2394b4d268938f91de6ba) | `kernels` | [executorch][native-ggml] Concatenate contiguous tensors in one kernel | T38 |
| 2026-11-24 | [`502aa9673195`](https://github.com/pytorch/executorch/commit/502aa9673195a712babb762ff89a9fd881d02ab7) | `memory` | [executorch][native-ggml] Share mutable buffers across a context's methods | T36 |
| 2026-11-24 | [`53e889c6ff08`](https://github.com/pytorch/executorch/commit/53e889c6ff085ef437d8cf207fd3e3b5bf7ef68e) | `memory` | [executorch][native-ggml] Share constant storage across a context's methods | T36 |
| 2026-11-24 | [`593e408e1e41`](https://github.com/pytorch/executorch/commit/593e408e1e41338a5f6cb393bebaee7ca7df77f2) | `memory` | [executorch][native-ggml] Read strided views instead of copying them | T38 |
| 2026-11-24 | [`df3507964238`](https://github.com/pytorch/executorch/commit/df3507964238f2c44510272412c54a3cdfafbecc) | `graphs-compilation` | [executorch][native-ggml] Compute constant-only nodes once at compile | T21 |
| 2026-11-24 | [`ed9409b0377f`](https://github.com/pytorch/executorch/commit/ed9409b0377fbc160247eb5d44627804413a9edd) | `memory` | [executorch][native-ggml] Reserve each context's compute buffers once | T36 |
| 2026-11-25 | [`8ddf65b35887`](https://github.com/pytorch/executorch/commit/8ddf65b35887fc1ec2b3d42f5aa46cb21ab2bd43) | `attention` | [executorch][native-ggml] Skip keys before a sliding window | T39 |
| 2026-11-25 | [`93fae695280c`](https://github.com/pytorch/executorch/commit/93fae695280c308a2b33873d4eac0a0605a8f413) | `attention` | [executorch][native-ggml] Truncate attention for sliding-window and shared masks | T39 |
| 2026-11-25 | [`af237461d147`](https://github.com/pytorch/executorch/commit/af237461d147103c057a9b077270f7e602c3bf35) | `cpu-overhead` | [executorch][native-ggml] Enable CUDA graphs in CMake builds | T36 |
| 2026-11-25 | [`b2a879dd8511`](https://github.com/pytorch/executorch/commit/b2a879dd851103a77be26efe79f3079eb304cc6a) | `graphs-compilation` | [executorch][native-ggml] Lower GELU-gated products to GEGLU | T35 |
| 2026-11-25 | [`e55609850d21`](https://github.com/pytorch/executorch/commit/e55609850d21fdccf572aea634e9de2a6c6aa4d8) | `graphs-compilation` | [executorch][native-ggml] Let ggml-cuda fuse RMS norm into RoPE | T35 |
| 2026-11-25 | [`e6181be1e9a3`](https://github.com/pytorch/executorch/commit/e6181be1e9a360432d509310ac3cdc364d8b9b1f) | `loading-startup` | [executorch][native-ggml] Upload RoPE frequency factors once at load | T36 |
| 2026-11-25 | [`fae391ddeae6`](https://github.com/pytorch/executorch/commit/fae391ddeae667fe811cdc9275d5c49b11a8c480) | `cpu-overhead` | [executorch][native-ggml] Reuse product-of-bools attention masks across layers | T39 |
| 2026-11-26 | [`4dede3295842`](https://github.com/pytorch/executorch/commit/4dede3295842c824dde66bbbfc74a294755cd2f0) | `sampling-output` | Muse Glimmer: two-stage argmax in the on-device sampler, plain argmax at temperature 0 (#25688) | T60 |
| 2026-11-30 | [`06278d4c8594`](https://github.com/pytorch/executorch/commit/06278d4c85948ea700be961ef80aafa7ed1cf42a) | `kernels` | [executorch][native-ggml] Sum few slices of a middle dim with adds | T38 |
| 2026-11-30 | [`2813139ca40f`](https://github.com/pytorch/executorch/commit/2813139ca40fafb4619de04dd38ef4ad8e9dc382) | `attention` | [executorch][native-ggml] Attend a key prefix of caches past 65,536 keys | T39 |
| 2026-11-30 | [`4a2db6404a27`](https://github.com/pytorch/executorch/commit/4a2db6404a2757d865e29e7c5ed1507b22d58a2b) | `kernels` | [executorch][native-ggml] Broadcast the left operand of add and mul as is | T38 |
| 2026-11-30 | [`7452b18a360d`](https://github.com/pytorch/executorch/commit/7452b18a360d8d0f72627cfc1b944e14fa6e153a) | `speculative-decoding` | [CUDA] Support off-graph DFlash2 for Muse Glimmer (#25843) | T59 |
| 2026-11-30 | [`e221680b6cd2`](https://github.com/pytorch/executorch/commit/e221680b6cd260bb0b810078968f59f0ad5a91c4) | `graphs-compilation` | [executorch][native-ggml] Multiply by a host-known flag at build time | T39 |
| 2026-12-01 | [`2da0815ac24f`](https://github.com/pytorch/executorch/commit/2da0815ac24ff86c3e6d23d7a8f283d257ca0caf) | `hardware-backends` | [XNNPACK] Delegate GEMMs that take parts of one packed weight or bias (#25005) | T19 |
| 2026-12-01 | [`3275c372e089`](https://github.com/pytorch/executorch/commit/3275c372e089aab1e5ba5193dcee832d9be35bf4) | `attention` | [executorch][native-ggml] Cast F32 keys and values to F16 for flash attention | T33 |
| 2026-12-01 | [`d7b9e129f284`](https://github.com/pytorch/executorch/commit/d7b9e129f284f5d78d7e341c9891abe4d29bfc2f) | `attention` | [executorch][native-ggml] Add a flash attention on/off option | T39 |
| 2026-12-02 | [`1c4a684a9934`](https://github.com/pytorch/executorch/commit/1c4a684a99345c5fe277c79118bcc9e067ea9c9a) | `kernels` | Update XNNPACK and cpuinfo for BF16 kernels (#25855) | T24 |
| 2026-12-02 | [`256f7779b1e1`](https://github.com/pytorch/executorch/commit/256f7779b1e1b50c83ca7579bbace25fde31ddde) | `kernels` | Copy contiguous blocks in the portable repeat and expand_copy kernels (#25981) | T26 |
| 2026-12-02 | [`651c720750a9`](https://github.com/pytorch/executorch/commit/651c720750a91ef8cc17596c86b7a3ff234b84c0) | `parallelism` | Parallelize scalar and SIMD CPU LayerNorm across rows (#25945) | T11 |
| 2026-12-02 | [`7886584ee675`](https://github.com/pytorch/executorch/commit/7886584ee6754a2611708e8b7bc64ba6b8d52764) | `batching-scheduling` | [executorch][native] Add a batching executor for native-backend packages | T58 |
| 2026-12-03 | [`306dcd14c26e`](https://github.com/pytorch/executorch/commit/306dcd14c26e9216dac2331a0832d3274c00058c) | `kernels` | [MLX] Add a fast kernel for packed TorchAO 8da4w linear (#25998) | T43 |
| 2026-12-03 | [`98dec97f477d`](https://github.com/pytorch/executorch/commit/98dec97f477d8c5be7fbcd1bd164321aa202a319) | `hardware-backends` | Run LFM on WebGPU: dynamic shapes, LLM decode and LFM3 kernels (#26029) (#26029) | T48 |
| 2026-12-03 | [`b6435d747570`](https://github.com/pytorch/executorch/commit/b6435d74757098ec73322451dbc50cfb3dde6283) | `graphs-compilation` | Vulkan: fuse aten.rms_norm's decomposition into et_vk.rms_norm (#24119) | T35 |
| 2026-12-04 | [`831918d23472`](https://github.com/pytorch/executorch/commit/831918d23472d33185fe4e1f2159ee022d6799ce) | `attention` | Vulkan: fuse Q@K^T and softmax on the SDPA decode path (#22941) | T45 |
| 2026-12-05 | [`240c5e7ab63f`](https://github.com/pytorch/executorch/commit/240c5e7ab63f910f232b7c27f9164d274d1c6894) | `kernels` | Speed up LLM decode and prefill: subgroup GEMVs, op fusion and q4 prefill kernels (#26114) | T48 |
| 2026-12-05 | [`2b267e0aa911`](https://github.com/pytorch/executorch/commit/2b267e0aa91161b4c4849d0a3e450938759e58bd) | `graphs-compilation` | Lower full-volume Conv3d projections to fully connected in XNNPACK (#25982) | T20 |
| 2026-12-06 | [`0770af776e25`](https://github.com/pytorch/executorch/commit/0770af776e256439222215e7f3cb2869a9ebc3f2) | `kernels` | [executorch][cuda] Add q4_zpf16 × INT8 dp4a decode GEMV (#26143) | T56 |
| 2026-12-06 | [`25f771742c81`](https://github.com/pytorch/executorch/commit/25f771742c81a02ccac6548d537692cd9a8a8162) | `kernels` | [MLX] Use public affine quantized matmul for packed INT4 prefill (#26151) | T43 |
| 2026-12-06 | [`345701b969f0`](https://github.com/pytorch/executorch/commit/345701b969f0174ed3506e991fab47cc587817ff) | `kernels` | [MLX] Accelerate packed 8da4w linears on Apple GPUs (#26035) | T43 |
| 2026-12-06 | [`596493c5f45b`](https://github.com/pytorch/executorch/commit/596493c5f45bf0747aab80e7ea0bb8627c0bdaf9) | `kernels` | [executorch][mlx] Helion targets: pinned kernel variants per chip (#26110) | T57 |
| 2026-12-06 | [`ea590f321410`](https://github.com/pytorch/executorch/commit/ea590f321410ef2f062a27d0aef695bf69ad2445) | `kernels` | [executorch][cuda] Add q4_zpf16 × INT8 prefill GEMM on INT8 tensor cores (#26145) | T56 |
| 2026-12-07 | [`220c642427a7`](https://github.com/pytorch/executorch/commit/220c642427a70b361f9a37250f92988d3277ce1e) | `kernels` | [MLX] Use public quantized matmul for short INT4 linears on GPUs without NAX (#26183) | T43 |
| 2026-12-07 | [`743e762e896f`](https://github.com/pytorch/executorch/commit/743e762e896fcd408f07d40e211183a0b720ac8d) | `batching-scheduling` | Add LFM3-1.7B to the generic LLM export path (XNNPACK) (#25156) | T7 |
| 2026-12-07 | [`7f7be10bd928`](https://github.com/pytorch/executorch/commit/7f7be10bd928eeb9146020833b9d9ff674f10a66) | `loading-startup` | Align each constant's data to 64 bytes in the .ptn (#26160) | T37 |
| 2026-12-07 | [`964a8e4c62b6`](https://github.com/pytorch/executorch/commit/964a8e4c62b65f0f5aea594815a1aa63d4ff26cc) | `kv-cache` | [executorch][cuda] q4_gs32_zpf16 KV format: reference, store and tile decode (#26207) | T55 |
| 2026-12-07 | [`989dc3ea5762`](https://github.com/pytorch/executorch/commit/989dc3ea5762761d5d1eca91414276292d3cf8c3) | `kv-cache` | [executorch][examples] Muse Glimmer CUDA: optional q4_gs32_zpf16 KV cache for full-attention layers (#26212) | T55 |
| 2026-12-07 | [`bdf94a6310f7`](https://github.com/pytorch/executorch/commit/bdf94a6310f7f797f3878ceb01f9e29736f8255c) | `graphs-compilation` | Revert "Lower full-volume Conv3d projections to fully connected in XNNPACK" (#26182) | T20 |
| 2026-12-08 | [`09f33cfa9555`](https://github.com/pytorch/executorch/commit/09f33cfa95557d45789790ff8ff91255c090a503) | `attention` | custom_sdpa: skip key tiles that the attention mask fully hides (#26242) | T22 |
| 2026-12-08 | [`40c7e59d8ae1`](https://github.com/pytorch/executorch/commit/40c7e59d8ae1de2879dca5d03f215133347a639b) | `attention` | [executorch][mlx] Built-in Helion attention kernels for the off-graph KV cache (#26235) | T57 |
| 2026-12-08 | [`583c34885ae4`](https://github.com/pytorch/executorch/commit/583c34885ae41a6b43900543488e89d018e69932) | `batching-scheduling` | Allow full max_seq_len prefill chunks with KV cache (#26259) (#26259) | T7 |
| 2026-12-08 | [`d2c3e4e45934`](https://github.com/pytorch/executorch/commit/d2c3e4e45934a9717ca7acaa34fca5c428cb60d5) | `cpu-overhead` | Compute ring-buffer cache positions and mask once per forward (#26238) | T21 |
| 2026-12-08 | [`d5b729aa2f67`](https://github.com/pytorch/executorch/commit/d5b729aa2f6730bd0ee307f2bbe434abfe808d66) | `attention` | custom_sdpa: also skip masked gaps inside a kv block (#26243) (#26243) | T22 |
| 2026-12-09 | [`4711fa6a16e7`](https://github.com/pytorch/executorch/commit/4711fa6a16e7a4d1dcf20b9f4cdac48cc51bf25d) | `graphs-compilation` | Lower full-volume Conv3d projections to fully connected (#26286) (#26286) | T20 |
| 2026-12-09 | [`4d7366965ae7`](https://github.com/pytorch/executorch/commit/4d7366965ae70f7a1ad1eae24f1dcc628cb461f9) | `kernels` | Revert per-model packed-LHS disable in XNNPACK | T3 |
| 2026-12-09 | [`c43f71a066ed`](https://github.com/pytorch/executorch/commit/c43f71a066ed04a3b234c3724d557a6a5135727c) | `graphs-compilation` | Restore Vulkan and WebGPU RoPE fusion for Phonon and Pocket TTS (#26272) (#26272) | T35 |
| 2026-12-09 | [`f4b83e9d5ed7`](https://github.com/pytorch/executorch/commit/f4b83e9d5ed7a19564a64408ae37d1f393fbe36a) | `kernels` | [ExecuTorch][CUDA] Lower Helion kernel calls to Triton in the CUDA backend (#26368) | T57 |
| 2026-12-10 | [`3ad3e2271152`](https://github.com/pytorch/executorch/commit/3ad3e227115286d8489a173d5f9ce1d82c608645) | `memory` | Fix XNNPACK weights cache for weights that XNNPACK converts to fp32 (#26305) | T14 |
| 2026-12-10 | [`66534dba3920`](https://github.com/pytorch/executorch/commit/66534dba3920d38c2e5af347b1085757fb7a368b) | `loading-startup` | Fix memory locking, close-on-exec and a bad free in the data loaders (#25413) | T13 |

Dalsze commity przypisane do techniki po tytule i katalogach, bez czytania w całości:

| Technika | Commity |
| --- | --- |
| [T1](#t1-planowanie-pamięci-aot-greedy-z-reużyciem-buforów-po-czasie-życia) | 10 |
| [T2](#t2-xnnpack-linear-z-dynamiczną-kwantyzacją-aktywacji-do-int8) | 1 |
| [T3](#t3-kleidiai-w-xnnpack-kwantyzacja-aktywacji-prosto-do-pakowanego-układu-qp8-i-sme2) | 3 |
| [T4](#t4-przepis-kwantyzacji-llm-8da4w-i-8da8w-hqq-gptq-i-spinquant) | 34 |
| [T5](#t5-flash-attention-na-cpu-w-custom-op-custom_sdpa) | 10 |
| [T6](#t6-kv-cache-jako-mutable-buffer-aktualizowany-w-miejscu) | 25 |
| [T7](#t7-prefill-całego-promptu-w-jednym-forward-i-chunked-prefill) | 4 |
| [T8](#t8-logits-tylko-dla-ostatniego-tokenu) | 2 |
| [T9](#t9-gated-deltanet-na-cpu-dwa-przejścia-po-stanie-w-decode-i-chunkowany-prefill) | 8 |
| [T10](#t10-wątki-tylko-na-rdzeniach-wydajnościowych) | 1 |
| [T11](#t11-wspólny-threadpool-i-parallel_for-w-kernelach-cpu) | 23 |
| [T12](#t12-wagi-w-osobnych-segmentach-i-zwalnianie-surowych-wag-po-packingu) | 23 |
| [T13](#t13-ładowanie-programu-file-mmap-mlock-madvise-i-f_rdadvise) | 9 |
| [T14](#t14-cache-spakowanych-wag-xnnpack-wspólny-dla-metod-w-pliku-map_shared-poza-phys_footprint) | 7 |
| [T15](#t15-wspólny-workspace-xnnpack-dla-wszystkich-delegatów) | 1 |
| [T17](#t17-operacje-in-place-i-widoki-bez-kopii-w-planie-pamięci) | 27 |
| [T19](#t19-partycjonowanie-grafu-do-xnnpack) | 40 |
| [T20](#t20-przepisywanie-grafu-przed-xnnpack-układ-nhwc-usuwanie-kopii-i-fuzje) | 10 |
| [T21](#t21-usuwanie-pracy-z-grafu-constant-propagation-cse-i-składanie-stałych) | 93 |
| [T23](#t23-kv-cache-int8-i-quantized-sdpa-na-cpu) | 2 |
| [T24](#t24-wagi-i-aktywacje-fp16-i-bf16-na-cpu-xnnpack-bfdot-i-kleidiai) | 39 |
| [T25](#t25-op_linear-przez-cpublas-eigen-accelerate-i-mkl) | 11 |
| [T26](#t26-wektoryzacja-i-szybkie-ścieżki-indeksowania-w-kernelach-portable) | 64 |
| [T27](#t27-kwantyzacja-poza-gemm-embedding-8-4-i-2-bit-neon-quantize-i-choose_qparams) | 23 |
| [T28](#t28-kernele-niskobitowe-torchao-linear-18-bit-i-moe-ffn) | 1 |
| [T29](#t29-pamięć-tymczasowa-kerneli-temp-allocator-cache-alokacji-i-scratch-planowany-aot) | 7 |
| [T30](#t30-wagi-poza-programem-i-deduplikacja-pliki-ptd-nameddatamap-i-dedup-stałych) | 20 |
| [T31](#t31-pierwsze-uruchomienie-jawne-load_method-warmup-i-cache-skompilowanych-artefaktów) | 5 |
| [T32](#t32-kv-cache-o-ograniczonej-pamięci-ring-buffer-sliding-window-attention-sink-i-yoco) | 10 |
| [T33](#t33-kv-cache-poza-grafem-rosnący-na-żądanie) | 57 |
| [T34](#t34-static-attention-o-stałych-kształtach-dla-npu-i-ane) | 11 |
| [T35](#t35-fuzje-wzorców-llm-swiglu-rmsnorm-rope-i-update_cache-z-sdpa) | 26 |
| [T36](#t36-executorch-native-z-silnikiem-ggml-graf-budowany-raz-wspólne-stałe-stan-i-compute-bufory) | 24 |
| [T37](#t37-pakiet-ptn-stałe-mapowane-w-miejscu-i-bloki-gguf-bez-rozpakowania) | 17 |
| [T40](#t40-delegat-core-ml-dla-ane-cały-graf-stan-kv-kompresja-wag-i-cache-modeli) | 15 |
| [T41](#t41-backend-metal-aotinductor-commitandcontinue-pula-buforów-i-kernele-z-mlx) | 27 |
| [T42](#t42-delegat-mlx-ograniczanie-szczytu-phys_footprint) | 4 |
| [T43](#t43-kwantyzowane-kernele-na-gpu-apple-gguf-k-quants-i-w4a8) | 19 |
| [T44](#t44-vulkan-kafelkowany-gemm-oraz-linear-4-bit-i-int8) | 99 |
| [T45](#t45-vulkan-sdpa-dla-decode-i-prefill) | 7 |
| [T46](#t46-vulkan-cooperative-matrix-strojenie-shaderów-pod-gpu-i-fp16) | 71 |
| [T47](#t47-vulkan-narzut-hosta-pamięć-przy-ładowaniu-i-pipeline-cache) | 88 |
| [T48](#t48-webgpu-i-wasm-kernele-wgsl-i-limity-pamięci-przeglądarki) | 17 |
| [T49](#t49-delegaty-npu-i-dsp-qnn-mediatek-ethos-u-samsung-nxp-openvino-i-cadence) | 121 |
| [T50](#t50-llm-na-npu-osobne-grafy-prefill-i-decode-kv-cache-i-podział-kontekstu-qnn) | 42 |
| [T51](#t51-kwantyzacja-statyczna-dla-npu-qdq-granice-int8-lut-aktywacji-i-ptq-z-danymi) | 126 |
| [T52](#t52-pamięć-delegatów-npu-scratch-planowany-aot-i-zero-copy-na-granicach) | 85 |
| [T53](#t53-delegat-cuda-aotinductor-wagi-w-ptd-mały-narzut-hosta-i-cuda-graphs) | 47 |
| [T54](#t54-triton-sdpa-pomijanie-bloków-w-prefillu-i-split-k-w-decode) | 2 |
| [T55](#t55-kv-cache-4-bit-na-cuda-turboquant-i-q4_gs32) | 5 |
| [T56](#t56-kwantyzowane-gemm-na-cuda-w4a8-z-dp4a-i-kafle-weight-only) | 20 |
| [T57](#t57-autotuning-w-czasie-eksportu-i-kernele-helion) | 41 |
| [T58](#t58-continuous-batching-executor-i-serving) | 9 |
| [T59](#t59-speculative-decoding-lookahead-i-dflash) | 10 |
| [T60](#t60-sampling-tańszy-sampler-na-cpu-i-sampling-w-grafie) | 2 |
| [T61](#t61-rozmiar-binarki-i-stały-narzut-runtime) | 90 |

Pozostali kandydaci bez przypisanej techniki:

| Kategoria | Commity |
| --- | --- |
| `kernels` | 176 |
| `hardware-backends` | 119 |
| `tooling` | 112 |
| `quantization` | 65 |
| `graphs-compilation` | 55 |
| `attention` | 28 |
| `build` | 26 |
| `cpu-overhead` | 21 |
| `memory` | 21 |
| `loading-startup` | 7 |
| `model-architecture` | 4 |
| `batching-scheduling` | 3 |
| `kv-cache` | 2 |
| `parallelism` | 2 |
| `serving-io` | 2 |
| `sampling-output` | 1 |
