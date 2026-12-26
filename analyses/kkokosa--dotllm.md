# dotLLM: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [kkokosa/dotLLM](https://github.com/kkokosa/dotLLM) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`90ef5adfc111`](https://github.com/kkokosa/dotLLM/commit/90ef5adfc11174a24306d28b1948fc4ae735cb20) z 2026-11-07 |
| Historia | 2026-02-25 – 2026-11-07: 92 commity w historii głównej (first-parent) |
| Przegląd | 69 przejrzanych po opisie, 23 pominięte automatycznie (tylko docs, CI, testy), 53 związane z wydajnością, 53 przeczytane w całości |
| Data analizy | 2026-12-05 |

## Najważniejsze wnioski

- Prefill na CPU przyspieszyły dwie zmiany kolejności dostępu do wag. Pierwsza to kafel wag trzymany w L2 dla wszystkich tokenów promptu ([T1. Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2](#t1-prefill-jako-gemm-z-jednorazową-kwantyzacją-wejścia-i-kaflami-wag-w-l2)): 1,24× dla Q8_0 i 1,71× dla F32 na macierzy 4096 × 4096. Druga to przeplot czterech wierszy wag (R4) z tym samym kafelkowaniem ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)): prefill 611 tokenów Llama-3.2-1B Q8_0 krótszy o 12,5% na .NET 10 i o 14,6% na .NET 11. R4 to druga kopia wag w RAM; working set to 2 690 MiB przy pliku 1 260 MiB.
- Silnik powstawał na x86. Kernele NEON dla ARM64 przyszły dopiero w ostatnim commicie i bez pomiarów ([T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](#t5-kernele-neon-z-sdot-dla-q8_0-q5_0-i-k-quants-bit-w-bit-zgodne-ze-scalar)). Kwantyzacja aktywacji, RoPE i dekwantyzacja zostały na ARM w wersji skalarnej.
- Historia dokumentuje negatywne wyniki z liczbami. Microkernel outer-product był o 14% wolniejszy przez spill rejestrów w RyuJIT ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)). AVX-VNNI na układzie R4 był 1,7–1,9× wolniejszy. Na hoście z AVX-512 najszybszy jest zwykły kernel AVX2, choć dispatch wybiera najpierw VNNI i AVX-512 ([T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni)).
- Funkcje serwerowe są głównie mechanizmami pamięci i API, a pomiary ich nie bronią. Speculative decoding zmierzono na CPU jako 0,39×–1,11× ([T15. Speculative decoding: draft, weryfikacja k+1 tokenów jednym forwardem, rollback przez długość cache](#t15-speculative-decoding-draft-weryfikacja-k1-tokenów-jednym-forwardem-rollback-przez-długość-cache)). Paged KV cache przed attention kopiuje bloki do ciągłego bufora ([T13. Paged KV cache: pula bloków po 16 tokenów, tablice bloków i kopiowanie do bufora przed attention](#t13-paged-kv-cache-pula-bloków-po-16-tokenów-tablice-bloków-i-kopiowanie-do-bufora-przed-attention)). Współczynniki kompresji KV to stosunki bajtów, nie pomiary ([T14. Kwantyzacja KV cache do Q8_0 i Q4_0 z oknem ostatnich tokenów w pełnej precyzji](#t14-kwantyzacja-kv-cache-do-q8_0-i-q4_0-z-oknem-ostatnich-tokenów-w-pełnej-precyzji)).
- Logity dla wszystkich pozycji promptu, potrzebne tylko weryfikacji w speculative decoding, przez siedem miesięcy obciążały każdy prefill. Przy 500 tokenach i słowniku 151 936 to ok. 615 MB buforów ([T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu)).
- Metodologię pomiarów poprawiano w trakcie: przeplatane pary A/B, równa liczba wątków po obu stronach, osobne wyniki dla runtime'ów .NET. W tym samym teście z PR #400 sam runtime skracał prefill bardziej niż przeplot R4: 3 643 ms na .NET 11 wobec 5 114 ms na .NET 10 ([T23. Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET](#t23-metodologia-pomiarów-benchmarkdotnet-porównanie-z-llamacpp-przeplatane-ab-i-wiele-runtimeów-net)).
- Dla unpolar częściowo pasują dwie techniki: kwantyzacja KV cache ([T14. Kwantyzacja KV cache do Q8_0 i Q4_0 z oknem ostatnich tokenów w pełnej precyzji](#t14-kwantyzacja-kv-cache-do-q8_0-i-q4_0-z-oknem-ostatnich-tokenów-w-pełnej-precyzji), ok. 5,9 MB marginesu na iOS przy `n_ctx` 1 024) i rozgrzewka przed pierwszym elementem ([T21. Rozgrzewka JIT przy starcie serwera i opcjonalny Native AOT](#t21-rozgrzewka-jit-przy-starcie-serwera-i-opcjonalny-native-aot)). Pozostałe llama.cpp b12110 już ma albo dotyczą x86, CUDA lub generowania tokenów.

## Architektura w skrócie

dotLLM to silnik inference LLM w C# na .NET 10 (`net10.0`), bez llama.cpp i bez Pythona. Licencja GPL-3.0. Kod jest podzielony na projekty publikowane jako osobne pakiety NuGet:

- **`DotLLM.Models`**: parser GGUF z mapowaniem pliku (`GgufFile`), wagi (`TransformerWeights`, w tym repacking R4), jeden parametryzowany model dekodera (`TransformerModel`) dla Llama, Mistral, Phi i Qwen. Rodzina DeepSeek jest zablokowana przy ładowaniu, bo MLA nie ma implementacji. Architektur hybrydowych z rekurencyjną uwagą (Mamba, Gated DeltaNet) silnik nie obsługuje.
- **`DotLLM.Cpu`**: kernele w `System.Runtime.Intrinsics` (AVX2, AVX-512, AVX-VNNI, od listopada 2026 także `Arm.Dp` i `AdvSimd`) i `TensorPrimitives`, własna pula wątków `ComputeThreadPool`, wykrywanie topologii NUMA.
- **`DotLLM.Cuda`**: P/Invoke do `libcuda` i cuBLAS, kernele `.cu` kompilowane do PTX (`native/kernels`, `native/ptx`), model GPU i model hybrydowy.
- **`DotLLM.Engine`**: `TextGenerator` (prefill, decode, prompt cache, speculative decoding, constrained decoding), KV cache (prosty, stronicowany, skwantyzowany), samplery.
- **`DotLLM.Tokenizers`**, **`DotLLM.Server`** (ASP.NET, API zgodne z OpenAI, jedno żądanie naraz), **`DotLLM.Cli`**.

Hot path na CPU w HEAD (`TransformerModel.Forward`) dla każdej warstwy:

1. RMSNorm. W decode łączy się z kwantyzacją wejścia w jeden kernel ([T8. Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode](#t8-fused-rmsnorm-z-kwantyzacją-i-kafelkowy-swiglu-w-decode)).
2. Wejście kwantyzowane raz do formatu partnera wag ([T3. Aktywacje kwantyzowane do formatu partnera wag: Q8_0, Q8_1 z sumą bloku, Q8_K z bsums](#t3-aktywacje-kwantyzowane-do-formatu-partnera-wag-q8_0-q8_1-z-sumą-bloku-q8_k-z-bsums)), potem projekcje Q, K i V przez `GemmInterleaved`: dla prefillu kafelkowany GEMM na R4 ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)), dla decode jeden dispatch na trzy macierze ([T7. Jeden dispatch dla projekcji Q, K, V oraz gate i up w decode](#t7-jeden-dispatch-dla-projekcji-q-k-v-oraz-gate-i-up-w-decode)).
3. Bias, QK-norm, RoPE, zapis K i V do KV cache ([T12. KV cache prealokowany na warstwę i prompt caching przez wspólny prefiks tokenów](#t12-kv-cache-prealokowany-na-warstwę-i-prompt-caching-przez-wspólny-prefiks-tokenów)), attention z online softmax ([T9. Attention na CPU: GQA bez kopiowania K i V, kafelki z online softmax, maski przez granice pętli](#t9-attention-na-cpu-gqa-bez-kopiowania-k-i-v-kafelki-z-online-softmax-maski-przez-granice-pętli), [T10. Przybliżony exp Schraudolpha w softmaxie attention](#t10-przybliżony-exp-schraudolpha-w-softmaxie-attention)), projekcja O, residual.
4. FFN: norma, gate i up, SwiGLU, kwantyzacja, down, residual.
5. Po warstwach final norm i LM head, w prefillu tylko dla ostatniej pozycji ([T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu)).

Środowisko pomiarów w commitach to głównie laptop z AMD Ryzen 7 5800HS (AVX2, bez AVX-512), desktop z Ryzen 9 7950X, później maszyna z AVX-512 i AVX-VNNI (model nie jest podany) oraz karty RTX 3050 Laptop i GTX 1050. Pomiarów na ARM w historii nie ma.

Większość PR-ów od marca do lipca opisuje i współtworzy Claude Code („Co-Authored-By: Claude Opus 4.6”, potem „Claude Opus 5”). Cztery ostatnie commity (listopad 2026) to sesja z GitHub Copilot innej autorki. Opisy PR są długie i często podają pomiary, ale sprzęt i liczbę wątków nie zawsze.

## Przydatność dla unpolar

dotLLM ma licencję GPL-3.0, więc do unpolar (llama.cpp na MIT, basal na Apache-2.0, aplikacja w App Store) można przenosić pomysły, nie kod (D14).

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2](#t1-prefill-jako-gemm-z-jednorazową-kwantyzacją-wejścia-i-kaflami-wag-w-l2) | brak | ggml-cpu w b12110 kwantyzuje wejście `mul_mat` raz do `vec_dot_type` i dzieli wynik na kafle 16 × 16 rozdzielane dynamicznie między wątki; nie ma tu czego przenosić |
| [T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4) | brak | repacking wag w pamięci jest wykluczony (PERF-08, `use_extra_bufts = false`), a sam dotLLM zmierzył przy nim 2 690 MiB working set dla pliku 1 260 MiB |
| [T3. Aktywacje kwantyzowane do formatu partnera wag: Q8_0, Q8_1 z sumą bloku, Q8_K z bsums](#t3-aktywacje-kwantyzowane-do-formatu-partnera-wag-q8_0-q8_1-z-sumą-bloku-q8_k-z-bsums) | brak | ggml robi to samo: dla wag Q8_0 `vec_dot_type` to Q8_0, dla K-quants Q8_K |
| [T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni) | brak | ggml ma już kernele Q8_0 dla AVX2 i AVX-512 na Windowsie i Linuksie, więc nie ma czego przenosić. |
| [T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](#t5-kernele-neon-z-sdot-dla-q8_0-q5_0-i-k-quants-bit-w-bit-zgodne-ze-scalar) | brak | `ggml_vec_dot_q8_0_q8_0` w b12110 ma SDOT z akumulatorami f32 przez dwa bloki i ścieżkę i8mm (`vmmlaq_s32`); kernel dotLLM redukuje ADDV co blok |
| [T6. Własna pula wątków: dispatch przez wskaźnik do funkcji, spin-wait w decode, limit wątków decode](#t6-własna-pula-wątków-dispatch-przez-wskaźnik-do-funkcji-spin-wait-w-decode-limit-wątków-decode) | brak | pula ggml już kręci się na barierze; NUMA i przypinanie do P-core nie dotyczą iPhone'a, a dotLLM sam nie przypina wątków na macOS |
| [T7. Jeden dispatch dla projekcji Q, K, V oraz gate i up w decode](#t7-jeden-dispatch-dla-projekcji-q-k-v-oraz-gate-i-up-w-decode) | brak | tylko decode (`seqLen` = 1), a unpolar niczego nie generuje |
| [T8. Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode](#t8-fused-rmsnorm-z-kwantyzacją-i-kafelkowy-swiglu-w-decode) | brak | ścieżka tylko dla decode; prefill w dotLLM liczy RMSNorm i kwantyzację osobno, tak jak ggml |
| [T9. Attention na CPU: GQA bez kopiowania K i V, kafelki z online softmax, maski przez granice pętli](#t9-attention-na-cpu-gqa-bez-kopiowania-k-i-v-kafelki-z-online-softmax-maski-przez-granice-pętli) | brak | ggml ma `flash_attn_ext` z tym samym online softmax, a `flash_attn_type` domyślnie AUTO; attention to 6 z 24 warstw `qwen35` |
| [T10. Przybliżony exp Schraudolpha w softmaxie attention](#t10-przybliżony-exp-schraudolpha-w-softmaxie-attention) | brak | pojedynczy exp myli się o kilka procent, testy poluzowano do 2e-2–5e-2, a budżet odczytów unpolar to 0,01, z czego 9,675e-03 już zajmuje różnica platform |
| [T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu) | brak | llama.cpp wybiera wiersze wyjścia (`inp_out_ids`) w ostatniej warstwie `qwen35`, przed final norm i LM head; bufor wyjścia to 0,3 MB budżetu iOS |
| [T12. KV cache prealokowany na warstwę i prompt caching przez wspólny prefiks tokenów](#t12-kv-cache-prealokowany-na-warstwę-i-prompt-caching-przez-wspólny-prefiks-tokenów) | brak | stan elementu jest już dekodowany raz i kopiowany do pytania (`llama_memory_seq_cp`); wspólny dla wszystkich elementów prefiks ma 37 tokenów, a trzymanie go wymaga trzeciej sekwencji ze stanem rekurencyjnym |
| [T13. Paged KV cache: pula bloków po 16 tokenów, tablice bloków i kopiowanie do bufora przed attention](#t13-paged-kv-cache-pula-bloków-po-16-tokenów-tablice-bloków-i-kopiowanie-do-bufora-przed-attention) | brak | jedna sekwencja na `llama_decode`, `n_ctx` 1 024; PR dotLLM sam pisze, że jeden użytkownik nic z pagingu nie ma |
| [T14. Kwantyzacja KV cache do Q8_0 i Q4_0 z oknem ostatnich tokenów w pełnej precyzji](#t14-kwantyzacja-kv-cache-do-q8_0-i-q4_0-z-oknem-ostatnich-tokenów-w-pełnej-precyzji) | częściowa | KV cache unpolar to 12,6 MB tylko w 6 warstwach uwagi; Q8_0 zamiast F16 daje ok. 5,9 MB marginesu na iOS, ale dryf odczytów musi zmieścić się w 0,01 |
| [T15. Speculative decoding: draft, weryfikacja k+1 tokenów jednym forwardem, rollback przez długość cache](#t15-speculative-decoding-draft-weryfikacja-k1-tokenów-jednym-forwardem-rollback-przez-długość-cache) | brak | unpolar nic nie generuje |
| [T16. Backend CUDA z C#: PTX przez Driver API, aktywacje FP16, prefill przez cuBLAS, decode przez własny GEMV](#t16-backend-cuda-z-c-ptx-przez-driver-api-aktywacje-fp16-prefill-przez-cublas-decode-przez-własny-gemv) | brak | iOS liczy tylko na CPU, Mac na Metal; CUDA nie występuje |
| [T17. Hybrydowy podział warstw między GPU i CPU](#t17-hybrydowy-podział-warstw-między-gpu-i-cpu) | brak | jak wyżej; podział warstw zakłada osobną pamięć GPU |
| [T18. Constrained decoding z maską tokenów zapamiętaną dla stanu automatu](#t18-constrained-decoding-z-maską-tokenów-zapamiętaną-dla-stanu-automatu) | brak | unpolar nie generuje; softmax liczy tylko po logitach kodów opcji na ostatniej pozycji |
| [T19. Sampling i pętla generowania bez zbędnych przejść po słowniku](#t19-sampling-i-pętla-generowania-bez-zbędnych-przejść-po-słowniku) | brak | brak samplingu; jedna softmax float32 z temperaturą kalibracji |
| [T20. Tokenizer BPE na liście połączonej indeksami i kolejce priorytetowej z leniwym odrzucaniem](#t20-tokenizer-bpe-na-liście-połączonej-indeksami-i-kolejce-priorytetowej-z-leniwym-odrzucaniem) | brak | tokenizacja jest w llama.cpp, a prompt ma najwyżej ok. 1 000 tokenów; jej koszt nie występuje w budżetach |
| [T21. Rozgrzewka JIT przy starcie serwera i opcjonalny Native AOT](#t21-rozgrzewka-jit-przy-starcie-serwera-i-opcjonalny-native-aot) | częściowa | ciepły proces jest na iPhonie o ok. 14% szybszy od świeżego (M27i); krótki forward zaraz po starcie handlera przeniósłby część tego kosztu przed pierwszy element, jeśli jest na to czas |
| [T22. Wagi wskazywane w zmapowanym pliku GGUF i bufory pośrednie poza stertą GC](#t22-wagi-wskazywane-w-zmapowanym-pliku-gguf-i-bufory-pośrednie-poza-stertą-gc) | brak | unpolar już mapuje wagi (`load_mode = MMAP`, 1,0 MB w budżecie), a ggml rezerwuje bufor obliczeń raz (9,9 MB) |
| [T23. Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET](#t23-metodologia-pomiarów-benchmarkdotnet-porównanie-z-llamacpp-przeplatane-ab-i-wiele-runtimeów-net) | brak | narzędzie pomiarowe; nie zmienia czasu ani pamięci, ale metoda przeplatanych par A/B przyda się do pomiarów na iPhonie (Lekcje) |

## Oś czasu optymalizacji

- **2026-02-25 – 2026-03-06: fundamenty.** Mapowanie GGUF ([`87b4de93e1bc`](https://github.com/kkokosa/dotLLM/commit/87b4de93e1bca1dcad853d477e85267ff15778ca)), GEMV Q8_0 z kwantyzacją aktywacji w locie ([`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a)), GQA i RoPE ([`a0445576191a`](https://github.com/kkokosa/dotLLM/commit/a0445576191a8028bb8efebc271d8d26a23f5a94)), pełny forward z LM head na ostatnim tokenie ([`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c)), KV cache: eval 1 091 → 227 ms/token ([`115bc59ef6dd`](https://github.com/kkokosa/dotLLM/commit/115bc59ef6dd8668e168f9ef50b25e2e9cd08984)), tuning SIMD ([`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c)), kafelkowany GEMM prefillu ([`abc3f5412d8c`](https://github.com/kkokosa/dotLLM/commit/abc3f5412d8c232781bd76e7cb3388cdf9c96d79)), wielowątkowość ([`4789366fbb07`](https://github.com/kkokosa/dotLLM/commit/4789366fbb07e5c17fce9f262c35f3f9325618bf)), BenchmarkDotNet i porównanie z llama.cpp ([`653dca0b7a58`](https://github.com/kkokosa/dotLLM/commit/653dca0b7a58aa82598567667373375546112f31)).
- **2026-03-09 – 2026-03-13: formaty i kernele CPU.** K-quants ([`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354)), Q8_K ([`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2)), Mistral, Phi i Qwen ([`f447091d8518`](https://github.com/kkokosa/dotLLM/commit/f447091d85185f648d1b0861090c432a2a50ebd1)), fuzja dispatchu w decode ([`f3d3bf88aff5`](https://github.com/kkokosa/dotLLM/commit/f3d3bf88aff5941537fcd52435e63db7f829da09)), Q8_1 ([`c12ba0a5d329`](https://github.com/kkokosa/dotLLM/commit/c12ba0a5d329850e91574ca738732e7df32cdf63)), repacking R4 ([`cdb523412557`](https://github.com/kkokosa/dotLLM/commit/cdb52341255738c7672a2fdd9161df1f81e25d3b)), negatywny outer-product ([`5531fa45d741`](https://github.com/kkokosa/dotLLM/commit/5531fa45d741dbe9799c5d98b5ec80f481f9737d)), tiled attention ([`a06274353b4a`](https://github.com/kkokosa/dotLLM/commit/a06274353b4a95a02f62e299c0b80b02e59e25f6)), szybki exp ([`f50cefe37578`](https://github.com/kkokosa/dotLLM/commit/f50cefe375781f69d2ee3b7b73e62a5aa85e1275)), fuzja RMSNorm i SwiGLU ([`6c06fbf6967c`](https://github.com/kkokosa/dotLLM/commit/6c06fbf6967c92d8c4796334e7163cdb5547f943)), spin-wait i NUMA ([`d1978d294fc8`](https://github.com/kkokosa/dotLLM/commit/d1978d294fc89aaf3571be5b4f6f30a9fb51a462)). Pięć dni, jedenaście technik.
- **2026-03-22 – 2026-04-13: GPU i serwer.** Best-of-N w benchmarkach ([`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9)), backend CUDA ([`4bcf0e0b603d`](https://github.com/kkokosa/dotLLM/commit/4bcf0e0b603d506b943aa95c06dd28051f21ada2)), hybryda CPU/GPU ([`0e482e430e75`](https://github.com/kkokosa/dotLLM/commit/0e482e430e755961777debbf2277f68d6a103678)), kwantyzacja KV ([`1652b8647b31`](https://github.com/kkokosa/dotLLM/commit/1652b8647b31d28defce7aa48ef0c860af44e405)), constrained decoding ([`bf15f1a71690`](https://github.com/kkokosa/dotLLM/commit/bf15f1a716904477580af8cbe68b2bf3abd60aa4), [`230221e17ca6`](https://github.com/kkokosa/dotLLM/commit/230221e17ca64b4ef2df9c43e7741a2aa2d8b364), [`17cec2aaf552`](https://github.com/kkokosa/dotLLM/commit/17cec2aaf552df4550c601b526ecb0f540986843)), prompt caching, rozgrzewka i Native AOT ([`a89d9260dc14`](https://github.com/kkokosa/dotLLM/commit/a89d9260dc14c8c01ea04774ed66455af1a1ec43), [`5c3cb00937f2`](https://github.com/kkokosa/dotLLM/commit/5c3cb00937f20bce9ff40086c9cf93813fbb6957), [`80c019663a1a`](https://github.com/kkokosa/dotLLM/commit/80c019663a1af8deb7c23eaab0edf43dbbf193b2)), paged KV ([`17bc43835faa`](https://github.com/kkokosa/dotLLM/commit/17bc43835faa5e89b020f45010fd1afaf6da648d)), speculative decoding ([`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c)), siedem „Wave” po przeglądzie kodu, w tym przepisanie kerneli CUDA ([`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347)) i drobne kernele CPU ([`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b)), wycofanie zbyt mocnych deklaracji ([`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52)).
- **2026-04-14 – 2026-07-27: przerwa.** Jeden commit porządkowy.
- **2026-07-28 – 2026-07-30: pomiary.** Uczciwy raport pamięci z kopią R4 ([`a73a5d1027ec`](https://github.com/kkokosa/dotLLM/commit/a73a5d1027ec5f2c16d418f99be875bf4ef1fb3d)), AVX-VNNI ([`7c7d57cc1fc2`](https://github.com/kkokosa/dotLLM/commit/7c7d57cc1fc2c923c4e9c96bbccdf790fe889e42)), prefill Q8_0 na R4 ([`a9aea8b51158`](https://github.com/kkokosa/dotLLM/commit/a9aea8b51158f2b0d1a1ab64ee43486e798c38e2)), poprawki metod pomiaru ([`e77bc581aeb5`](https://github.com/kkokosa/dotLLM/commit/e77bc581aeb59c191e1f5ea1a18d9856b7e98383), [`39e407351716`](https://github.com/kkokosa/dotLLM/commit/39e407351716b9d4fde839230eada1ec2a4ed133), [`5c42a4ad9eb1`](https://github.com/kkokosa/dotLLM/commit/5c42a4ad9eb1677451b33b5be76efe0664308e36), [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d)), benchmark tokenizera ([`7e44cad3e809`](https://github.com/kkokosa/dotLLM/commit/7e44cad3e8093e37e26297eddcd0bb61a0a35aa1)), negatywny VNNI na R4 ([`d88040451d7d`](https://github.com/kkokosa/dotLLM/commit/d88040451d7db56e5dfef9d5754ad0955b0f7fe5)).
- **2026-11-06 – 2026-11-07: zewnętrzna autorka.** Poprawka prompt cache ([`62f1c63d46cf`](https://github.com/kkokosa/dotLLM/commit/62f1c63d46cfd72b30d1e33de6dd2e14468b2b32)), logity tylko dla ostatniej pozycji ([`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c)), prefill K-quants na R4 ([`a2880cbfa81e`](https://github.com/kkokosa/dotLLM/commit/a2880cbfa81e9860217ebf22fee9186f6ee52732)), kernele NEON ([`90ef5adfc111`](https://github.com/kkokosa/dotLLM/commit/90ef5adfc11174a24306d28b1948fc4ae735cb20)).

## Techniki

### T1. Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2

![T1: Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2](kkokosa--dotllm/t1.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`abc3f5412d8c`](https://github.com/kkokosa/dotLLM/commit/abc3f5412d8c232781bd76e7cb3388cdf9c96d79) GEMM w prefillu, wejście kwantyzowane raz, pętla „kafel wag najpierw”; [`4789366fbb07`](https://github.com/kkokosa/dotLLM/commit/4789366fbb07e5c17fce9f262c35f3f9325618bf) kafle dzielone między wątki; [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2) wspólne skwantyzowane wejście także w decode |
| PR | [#38](https://github.com/kkokosa/dotLLM/pull/38), [#39](https://github.com/kkokosa/dotLLM/pull/39), [#46](https://github.com/kkokosa/dotLLM/pull/46) |
| unpolar | **brak**: ggml-cpu kwantyzuje wejście `mul_mat` raz i kafelkuje wynik w obu wymiarach |

**Problem.** Do 2026-03-05 forward liczył prompt token po tokenie. Każdy token wołał osobny GEMV, który czytał całą macierz wag i kwantyzował aktywacje od nowa. Przy N tokenach promptu każda macierz wag przechodziła przez pamięć N razy.

**Mechanizm.**
- Pierwsza część PR #38 („Restructure the forward pass from per-token GEMV to batched GEMM pattern”) przestawia forward na macierze: RMSNorm dla wszystkich tokenów, jedna kwantyzacja wejścia do bufora `InputQ8Scratch`, ten sam bufor dla Q, K i V oraz osobno dla gate i up. Sam GEMM na tym etapie nadal wołał `ComputeRows` token po tokenie.
- Druga część zmienia kolejność pętli. `ComputeGemmTiled` w `MatMul.cs` iteruje najpierw po kaflach wierszy wag, a dopiero w środku po tokenach, więc kafel wag zostaje w L2, gdy przechodzi przez niego cały prompt. Rozmiar kafla liczy `ComputeTileM(rowBytes)`: 256 KB podzielone przez bajty wiersza, wyrównane w dół do 4 wierszy, w zakresie 4–256 (komentarz: „~50% of typical 512KB L2”). Ten sam schemat dostały `GemmF32` i `GemmF16`.
- PR #39 dzieli kafle między wątki puli ([T6. Własna pula wątków: dispatch przez wskaźnik do funkcji, spin-wait w decode, limit wątków decode](#t6-własna-pula-wątków-dispatch-przez-wskaźnik-do-funkcji-spin-wait-w-decode-limit-wątków-decode)); każdy wątek ma własny zakres wierszy wyniku, więc nie ma redukcji między wątkami.
- [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2) usuwa wyjątek dla `seqLen <= 1`: także w decode wejście jest kwantyzowane raz dla Q, K i V. `IsCompatiblePreQuant` pilnuje, żeby bufor dzieliły tylko macierze o tym samym formacie aktywacji.
- W HEAD `GemmQ8_0` z gotowym wejściem woła `ComputeGemmTiled` dla wag row-major; dla wag R4 ten sam kształt ma `GemmR4TiledQ8_0` ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)).

**Efekt.** PR #38, AMD Ryzen 7 5800HS, macierz M = K = 4096, jeden wątek (interpretacja: wielowątkowość weszła dzień później):
- część 1, sama jednorazowa kwantyzacja: „Savings are marginal (~14% at N=256) from quantization amortization alone.”
- Q8_0, czas sekwencyjnych GEMV → kafelkowy GEMM: N = 4: 5,66 → 4,91 ms (1,15×); N = 64: 92,2 → 74,2 ms (1,24×); N = 512: 711 → 590 ms (1,20×).
- F32: N = 64: 169 → 98,5 ms (1,71×).
- Autor: „The Q8_0 speedup is modest (~20%) because Q8_0 weight matrices at K=4096 (~17MB) partially fit in L3 (16MB on this CPU).”
- PR #39 (ten sam CPU, .NET 10.0.3): GemmQ8_0 N = 64: 82,7 ms na 1 wątku, 16,4 ms na 8 (5,04×).

**Koszty i ograniczenia.**
- Budżet L2 jest stały (512 KB „typical”), nie odczytany z procesora. Na rdzeniach z mniejszym L2 kafel będzie za duży.
- Wejście `[N × K]` musi zmieścić się w cache obok kafla. Przy długich promptach przepływa ono z pamięci raz na kafel.
- Kafelkowany jest tylko wymiar wierszy wag. Wymiar tokenów nie jest dzielony na bloki, a mikrokernel liczy jeden token na raz (4 wiersze wag × 1 token).

**Jak przenieść do innych silników.** Pasuje do każdego silnika CPU, który liczy prefill macierzowo na skwantyzowanych wagach. Kroki: (1) kwantyzować wejście raz na grupę macierzy czytających ten sam wektor; (2) pętla zewnętrzna po kaflach wierszy wag dobranych do L2, wewnętrzna po tokenach; (3) dzielić kafle między wątki rozłącznymi zakresami wyniku. Pełniejsza wersja kafelkuje też tokeny i liczy w mikrokernelu kilka tokenów naraz, co dotLLM próbował bez sukcesu ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)).

**Przydatność dla unpolar.** Brak. W llama.cpp b12110 `ggml_compute_forward_mul_mat` najpierw próbuje `llamafile_sgemm`, a jeśli ten nie obsłuży kształtu, kwantyzuje `src1` raz do `vec_dot_type` (dla wag Q8_0 to Q8_0), dzieli wynik na kafle 16 × 16 w obu wymiarach i rozdziela je między wątki licznikiem `current_chunk`. To nadzbiór tego, co robi dotLLM.

### T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4

![T2: Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](kkokosa--dotllm/t2.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`cdb523412557`](https://github.com/kkokosa/dotLLM/commit/cdb52341255738c7672a2fdd9161df1f81e25d3b) repacking R4 przy ładowaniu i kernele R4 dla decode; [`5531fa45d741`](https://github.com/kkokosa/dotLLM/commit/5531fa45d741dbe9799c5d98b5ec80f481f9737d) microkernel outer-product na R4, wycofany z dispatchu; [`a73a5d1027ec`](https://github.com/kkokosa/dotLLM/commit/a73a5d1027ec5f2c16d418f99be875bf4ef1fb3d) raport pamięci liczy kopię R4; [`a9aea8b51158`](https://github.com/kkokosa/dotLLM/commit/a9aea8b51158f2b0d1a1ab64ee43486e798c38e2) prefill Q8_0 przez `GemmR4TiledQ8_0`; [`a2880cbfa81e`](https://github.com/kkokosa/dotLLM/commit/a2880cbfa81e9860217ebf22fee9186f6ee52732) prefill Q4_K, Q5_K i Q6_K przez kafle R4 |
| PR | [#60](https://github.com/kkokosa/dotLLM/pull/60), [#61](https://github.com/kkokosa/dotLLM/pull/61), [#398](https://github.com/kkokosa/dotLLM/pull/398), [#400](https://github.com/kkokosa/dotLLM/pull/400), [#451](https://github.com/kkokosa/dotLLM/pull/451) |
| unpolar | **brak**: repacking wag w pamięci jest wykluczony (PERF-08, `use_extra_bufts = false`) |

**Problem.** Kernel AVX2 liczący 4 wiersze naraz ([T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni)) czyta blok `b` z czterech wierszy row-major. Przy K = 4096 bloki tych wierszy leżą 4 352 B od siebie (128 bloków po 34 B), więc kernel ciągnie cztery odległe strumienie danych.

**Mechanizm.**
- `WeightRepacking.RepackR4` przy ładowaniu (`TransformerWeights.RepackWeights`, wołane z `TransformerModel.LoadFromGguf`) układa grupy 4 wierszy kolumnami bloków: `[r0_b0][r1_b0][r2_b0][r3_b0][r0_b1]…`. Dla Q8_0 cztery bloki tej samej kolumny to 136 B ciągiem. Ogon M mod 4 zostaje row-major za grupami. Obsługiwane formaty: Q8_0, Q5_0, Q4_K, Q5_K, Q6_K. Kopia leży w `NativeMemory`, wyrównana do 64 B.
- W drugiej rundzie PR #60 R4 dostał próg `InterleavedMinRowBytes` = 1024 B, bo dla krótkich wierszy prefetcher radzi sobie sam: SmolLM-135M Q4_K_M spadał „from 120→93 tok/s”.
- Do lipca R4 obsługiwał tylko decode. Prefill liczył na wagach row-major, więc obie kopie były w użyciu.
- PR #61 próbował prefillu na R4 przez microkernel outer-product 4 × 3 (4 wiersze × 3 tokeny). Wyszło 14% wolniej i dispatch wycofano (szczegóły w „Ślepe zaułki”).
- PR #400 dodał `GemmR4TiledQ8_0` o kształcie `ComputeGemmTiled` ([T1. Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2](#t1-prefill-jako-gemm-z-jednorazową-kwantyzacją-wejścia-i-kaflami-wag-w-l2)), ale na grupach 4 wierszy: kafel to `ComputeTileM(rowBytes) / 4` grup, w kaflu wszystkie tokeny promptu, wątki dzielą grupy, ogon row-major liczy wątek 0. Komentarz w kodzie: kształt ten „inherits the interleaved dot kernel's advantage instead of fighting register pressure”.
- PR #451 zrobił to samo dla K-quants. Wcześniej K-quants w prefillu trafiały do gałęzi domyślnej `GemmInterleaved` i liczyły na wagach row-major („re-streaming the entire weight matrix from memory once per prompt token”). Wersja wielowątkowa dzieliła wcześniej tokeny między wątki, więc każdy wątek czytał całą macierz.
- `GemmInterleaved` w HEAD: brak kopii R4 albo wiersz krótszy niż 1 024 B → ścieżka row-major; `n > 1` z gotowym wejściem → R4 dla Q8_0, Q4_K, Q5_K, Q6_K; Q5_0 nie ma przypadku dla `n > 1` i w prefillu liczy na row-major.

**Efekt.**
- PR #60, decode przed → po (sprzęt niepodany): „SmolLM-135M Q4_K_M: 120.7→127.8 decode (+6%)”, „Llama-1B Q4_K_M: 21.2→25.4 decode (+20%)”, „Llama-3B Q4_K_M: 8.6→10.2 decode (+19%)”.
- PR #400, mikrobenchmark (.NET 11, `blockCount` = 64): row-major 167,9 ns, row-major z VNNI 151,2 ns, „R4, existing AVX2 kernel” 144,1 ns.
- PR #400, prefill `bartowski/Llama-3.2-1B-Instruct-GGUF` Q8_0, prompt 611 tokenów, mediany z 9 przeplatanych par: „.NET 10 prefill 5114.0 -> 4414.8 ms 119.5 -> 138.4 tok/s -12.50%”, „.NET 11 prefill 3642.6 -> 3109.5 ms 167.7 -> 196.5 tok/s -14.62%”; „won 9 of 9 paired iterations on both runtimes”, wynik tekstowy identyczny co do bajtu.
- PR #451 nie podaje pomiarów.
- PR #398 (ten sam model, plik 1 260 MiB): „before: reported 1,285 MiB vs peak working set 2,690 MiB”, „after: reported 2,538 MiB vs peak working set 2,690 MiB”.

**Koszty i ograniczenia.**
- Druga kopia wag. PR #400: „Both layouts stayed live, and the weights were resident twice — the ~2× footprint #398 now reports honestly.” Zapowiedziana „Part C”, czyli usunięcie kopii row-major, nie weszła do HEAD.
- Czas ładowania: repacking przechodzi przez wszystkie projekcje przy starcie (commity nie podają jego czasu).
- W trybie hybrydowym CPU/GPU repacking obejmuje też warstwy liczone na GPU ([T17. Hybrydowy podział warstw między GPU i CPU](#t17-hybrydowy-podział-warstw-między-gpu-i-cpu)).
- Prefill Q5_0 i wiersze krótsze niż 1 024 B nadal liczą na row-major.

**Jak przenieść do innych silników.** To ten sam pomysł co repacking w ggml (bufor `CPU_REPACK` z blokami z kilku wierszy). Lekcja dotLLM dotyczy kosztu: kopię R4 trzeba robić zamiast oryginału, nie obok niego. Kroki: (1) przeplatać tylko macierze, których wiersze są dłuższe niż zasięg prefetchera (dotLLM: 1 024 B); (2) po repackingu zwolnić albo oddać systemowi strony oryginału (`madvise`/unmap), gdy wszystkie ścieżki, także prefill, czytają R4; (3) raportować footprint z kopią.

**Przydatność dla unpolar.** Brak. Repacking wag w pamięci jest wykluczony (PERF-08, `use_extra_bufts = false`). Pomiar dotLLM pokazuje powód: kopia R4 to pamięć prywatna procesu, a mapowany plik liczy się w budżecie iOS jako 1,0 MB.

### T3. Aktywacje kwantyzowane do formatu partnera wag: Q8_0, Q8_1 z sumą bloku, Q8_K z bsums

![T3: Aktywacje kwantyzowane do formatu partnera wag: Q8_0, Q8_1 z sumą bloku, Q8_K z bsums](kkokosa--dotllm/t3.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`24edc099e8f4`](https://github.com/kkokosa/dotLLM/commit/24edc099e8f430eece646c32b601be5ea2bfe083) dekwantyzacja FP16 i Q8_0; [`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a) GEMV Q8_0 × Q8_0 z kwantyzacją aktywacji w locie; [`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354) formaty Q4_K, Q5_K, Q6_K i Q5_0, fallback przez dekwantyzację; [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2) format Q8_K z `bsums`; [`c12ba0a5d329`](https://github.com/kkokosa/dotLLM/commit/c12ba0a5d329850e91574ca738732e7df32cdf63) format Q8_1 dla Q5_0 |
| PR | [#13](https://github.com/kkokosa/dotLLM/pull/13), [#15](https://github.com/kkokosa/dotLLM/pull/15), [#45](https://github.com/kkokosa/dotLLM/pull/45), [#46](https://github.com/kkokosa/dotLLM/pull/46), [#59](https://github.com/kkokosa/dotLLM/pull/59) |
| unpolar | **brak**: ggml ma te same pary formatów (`vec_dot_type`) |

**Problem.** Wagi GGUF leżą w blokach po 32 albo 256 wartości ze skalą na blok. Mnożenie każdej wagi int8 przez aktywację f32 wymaga konwersji każdej wagi. Formaty K-quants mają dodatkowo skale i minima podbloków, a Q5_0 przesunięcie o 16.

**Mechanizm.**
- [`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a): `GemvQ8_0` kwantyzuje wektor aktywacji raz do Q8_0 (`scale = max|x| / 127`, zaokrąglenie, obcięcie do ±127), a `ComputeRows` liczy iloczyn na liczbach całkowitych i skaluje go raz na blok. Bufor na stosie do 8 KB, powyżej z `ArrayPool`.
- [`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354): dekwantyzacja K-quants (AVX2 i skalarna, `UnpackQ4Q5Scales` jak `get_scale_min_k4()` w llama.cpp) i pierwsze kernele K-quant × Q8_0. Dawały bełkot, więc K-quants liczyły przez `GemvDequantFallback` (wiersz wag do f32, potem `TensorPrimitives.Dot`). PR: „The float16 precision loss compounds across 180 projections (6/layer × 30 layers) and produces gibberish output.”
- [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2): format Q8_K jak `block_q8_K` w llama.cpp: skala f32, 256 × int8 i `bsums[16]` (sumy po 16 wartości). Kernel `VecDotQ4_K_Q8_KAvx2` liczy korektę minimów raz na superblok z `bsums`, mnoży przez 6-bitową skalę podbloku w `vpmaddwd` („scale-in-madd”), akumuluje w int32 przez cały superblok i konwertuje do float raz. Kernele 4-row ładują wycinek Q8_K raz dla 4 wierszy. Wysokie bity Q5_0 rozkłada `vpshufb` zamiast pętli 32 iteracji.
- [`c12ba0a5d329`](https://github.com/kkokosa/dotLLM/commit/c12ba0a5d329850e91574ca738732e7df32cdf63): format Q8_1 (36 B: `d`, `s = d·Σq`, 32 × int8) dla wag Q5_0. Składnik przesunięcia to `−16·d5·s` liczony skalarnie na blok, bez osobnej sumy wektorowej. Enum `QuantFamily` rozdziela rodziny, więc Q8_0 i Q5_0 nie dzielą już bufora wejścia.
- `QuantizeInput` w HEAD wybiera format według wag: K-quants → Q8_K, Q5_0 → Q8_1, Q8_0 → Q8_0.

**Efekt.** [`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a), [`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354) i [`c12ba0a5d329`](https://github.com/kkokosa/dotLLM/commit/c12ba0a5d329850e91574ca738732e7df32cdf63) nie podają pomiarów (PR #59: „no regressions on any model, modest improvement on Q5_0-heavy models”, bez liczb). [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2) podaje tylko szacunki, np. „Expected ~2-3x speedup on K-quant decode”, a punkt testu „Manual validation with Q4_K_M model” został niezaznaczony. Kwantyzacja SIMD z PR #37 to 6 682 → 938 ns dla 4 096 wartości (7,1×, Ryzen 7 5800HS, [T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni)). Interpretacja: w przebiegu kontrolnym z [`f447091d8518`](https://github.com/kkokosa/dotLLM/commit/f447091d85185f648d1b0861090c432a2a50ebd1) (sprzęt niepodany) Llama-3.2-1B Q4_K_M dawała 13,1 tok/s, a Q8_0 19,8 tok/s, więc cel „Q4_K_M faster than Q8_0” nie był wtedy osiągnięty.

**Koszty i ograniczenia.**
- Kwantyzacja aktywacji to błąd 8-bitowej siatki na blok. Q8_K ma jedną skalę na 256 wartości, więc pojedyncza duża wartość zgrubia cały superblok.
- Q8_1 zajmuje 36 B zamiast 34 B na blok, a `s` jest zapisane w f16.
- Na ARM64 wszystkie trzy kwantyzatory aktywacji są w HEAD skalarne.
- Interpretacja: diagnoza „precyzji f16” dla bełkotu K-quant × Q8_0 nie jest w PR udowodniona, bo llama.cpp używa aktywacji Q8_0 ze skalą f16 dla Q4_0 i Q5_0 bez problemu; przepisanie na Q8_K mogło przy okazji naprawić inny błąd.

**Jak przenieść do innych silników.** Dla każdego formatu wag zdefiniować 8-bitowy format aktywacji o tym samym rozmiarze bloku i dodać do niego sumy, które kernel inaczej liczyłby w pętli (suma bloku dla formatów z przesunięciem, `bsums` dla minimów K-quants). Kwantyzować raz na grupę macierzy. To standard ggml.

**Przydatność dla unpolar.** Brak. W b12110 tablica typów w `ggml-cpu.c` przypisuje wagom Q8_0 `vec_dot_type` Q8_0, K-quants Q8_K, a `mul_mat` kwantyzuje wejście raz na operację.

### T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI

![T4: Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](kkokosa--dotllm/t4.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a) sign trick na AVX2; [`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c) akumulator FMA, kernel 4-row, AVX-512, kwantyzacja SIMD; [`7c7d57cc1fc2`](https://github.com/kkokosa/dotLLM/commit/7c7d57cc1fc2c923c4e9c96bbccdf790fe889e42) AVX-VNNI `vpdpbusd`; [`d88040451d7d`](https://github.com/kkokosa/dotLLM/commit/d88040451d7db56e5dfef9d5754ad0955b0f7fe5) AVX-VNNI na R4, wynik negatywny; [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) dekwantyzacja Q5_0 w AVX2 |
| PR | [#15](https://github.com/kkokosa/dotLLM/pull/15), [#37](https://github.com/kkokosa/dotLLM/pull/37), [#399](https://github.com/kkokosa/dotLLM/pull/399), [#416](https://github.com/kkokosa/dotLLM/pull/416), [#116](https://github.com/kkokosa/dotLLM/pull/116) |
| unpolar | **brak**: ggml ma już kernele Q8_0 dla AVX2 i AVX-512 na Windowsie i Linuksie, więc nie ma czego przenosić. |

**Problem.** `vpmaddubsw` mnoży bajty bez znaku przez bajty ze znakiem, a obie strony iloczynu Q8_0 mają znak. Pierwsza wersja kernela sumowała też poziomo każdy blok i liczyła jeden wiersz na raz.

**Mechanizm.**
- Sign trick ([`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a), „same trick as llama.cpp”): `Sign(x, x)` daje |x|, `Sign(w, x)` przenosi znak x na w, potem `vpmaddubsw` do par int16 i `vpmaddwd` z wektorem jedynek do int32.
- [`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c): akumulator `Vector256<float>` z FMA i jedna suma pozioma na końcu zamiast sumy co blok; kernel `VecDotQ8_0Avx2_4Rows` ładuje blok aktywacji raz dla czterech wierszy wag; kernel AVX-512 na dwóch blokach (sign trick zostaje na połówkach 256-bit, bo „no 512-bit `Sign` equivalent”); kwantyzacja aktywacji SIMD z `PackSignedSaturate` i `PermuteVar8x32`. Atrybuty `[SkipLocalsInit]` i `AggressiveOptimization` („skip Tier 0”) na gorących metodach.
- [`7c7d57cc1fc2`](https://github.com/kkokosa/dotLLM/commit/7c7d57cc1fc2c923c4e9c96bbccdf790fe889e42): `AvxVnni.MultiplyWideningAndAdd` (`vpdpbusd`) zastępuje parę `vpmaddubsw` + `vpmaddwd`. Wynik jest bit w bit taki sam: „|x|,|w| <= 127 bounds each lane at 2*127*127 = 32258 < 32767”.
- Kolejność w `ComputeRows` w HEAD: AVX-512BW z AVX-VNNI, potem AVX-512BW, potem AVX2 4-row, potem scalar albo NEON ([T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](#t5-kernele-neon-z-sdot-dla-q8_0-q5_0-i-k-quants-bit-w-bit-zgodne-ze-scalar)).
- [`d88040451d7d`](https://github.com/kkokosa/dotLLM/commit/d88040451d7db56e5dfef9d5754ad0955b0f7fe5): `VecDotQ8_0Vnni_4RowsR4` dla układu R4. Kernel został w kodzie bez dispatchu, a test `ComputeRowsQ8_0Interleaved_DispatchPrefersAvx2Tier` pilnuje kolejności.

**Efekt.**
- PR #37 (Ryzen 7 5800HS, AVX2 i FMA bez AVX-512, .NET 10.0.3, BenchmarkDotNet): pojedynczy iloczyn K = 4096: 611,5 → 512,6 ns (1,19×); GEMV 64 wierszy K = 4096: ~44 833 → 27 336 ns (1,64×), K = 11 008: 1,90×; kwantyzacja 7,1×. `docs/BENCHMARKS.md` z commita, Llama-3.2-1B Q8_0: eval 171,04 → 142,82 ms/token (1,20×), ale prompt eval 278,54 → 677,45 ms/token („2.4× slower”). Dokument przypisuje to rozgrzewce JIT, bez sprawdzenia.
- PR #399 (CPU „this class of hardware”, 1 wątek, `blockCount` = 64): „.NET 10 399.5 ns -> 369.3 ns (-7.6%)”, „.NET 11 165.5 ns -> 157.3 ns (-5.0%)”. Ten kernel to „53.3% of process CPU in an ETW trace of a 611-token prefill plus 111-token decode”. End-to-end: „ahead in only 4 of 9 iterations, mean -2.65%”, więc PR opisuje zysk jako „unproven rather than claimed”.
- PR #416 (host AVX-512F+CD+BW+DQ+VL+VBMI, .NET 10.0.10, 1 wątek): VNNI na R4 wolniejszy 1,81–1,90× w mikrokernelu i 1,68–1,71× w prefillu M = K = 2048. Na tym samym hoście kernele row-major K = 4096: AVX2 4-row 695,54 ns, VNNI 795,41 ns, AVX-512 816,83 ns. PR: „plain AVX2 beats both … the fastest of the three never gets selected on this hardware. Filed as #415”.
- Wyjaśnienie autora #416: „The cost is the per-dual-block assembly rather than vpdpbusd … Q8_0's per-block fp16 scale forces convert-scale-FMA every 32 elements, so the long int32 accumulation chain VNNI exists to feed never forms.”

**Koszty i ograniczenia.**
- Kolejność dispatchu w `ComputeRows` wybiera na hostach z AVX-512 wolniejszy kernel (issue #415 otwarte w HEAD).
- Akumulacja float zmienia kolejność sum wobec wersji skalarnej; testy PR #37 mają tolerancję 1e-2.
- Pomiar end-to-end zmian kernela ginie w szumie maszyny („baseline prefill spread reached 26% in one run”, PR #399).

**Jak przenieść do innych silników.** Kroki, które dotLLM zrobił dobrze: kernel 4-row ze wspólnym ładowaniem aktywacji, akumulator float zamiast sumy poziomej co blok, test równości bitów przy zamianie instrukcji. Czego unikać: kolejności dispatchu „szerszy znaczy szybszy” bez pomiaru na danym mikroarchitekturze. Dla formatów ze skalą co 32 wartości VNNI i AVX-512 zyskują dopiero, gdy akumulacja int32 obejmuje kilka bloków (Interpretacja: format typu Q8_K z blokiem 256 ma taki kształt).

**Przydatność dla unpolar.** Brak. ggml ma już kernele Q8_0 dla AVX2 i AVX-512 na Windowsie i Linuksie, więc nie ma czego przenosić.

### T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar

![T5: Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](kkokosa--dotllm/t5.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`90ef5adfc111`](https://github.com/kkokosa/dotLLM/commit/90ef5adfc11174a24306d28b1948fc4ae735cb20) kernele NEON dla Q8_0, Q8_0 R4, Q5_0, Q5_0 R4, Q4_K, Q5_K i Q6_K |
| PR | [#452](https://github.com/kkokosa/dotLLM/pull/452) |
| unpolar | **brak**: kernel ARM w ggml jest pełniejszy (akumulacja f32 przez bloki, i8mm) |

**Problem.** PR #452: „On ARM64 (Apple Silicon M1/M2/M3/M4, AWS Graviton, Snapdragon X, Ampere), every quantized dot product fell back to scalar byte-by-byte C# loops”. Dotyczyło to decode i prefillu, np. dla `Qwen3-4B-Instruct-2507-Q4_K_M`, który miesza Q4_K, Q5_K, Q6_K i Q8_0.

**Mechanizm.**
- Wejścia skalarne (`VecDotQ8_0Scalar`, `VecDotQ8_0ScalarR4`, `VecDotQ5_0Q8_1Scalar`, `VecDotQ{4,5,6}_K_Q8_KScalar`) sprawdzają `Dp.IsSupported && AdvSimd.Arm64.IsSupported` i wołają wersję `…Neon`; dawna pętla skalarna to teraz `…ScalarPure`.
- Q8_0 (`VecDotQ8_0Neon`): dwa `Dp.DotProduct` (SDOT) na 16 bajtach dają 4 lane'y int32 na blok, `AdvSimd.Arm64.AddAcross` (ADDV) sumuje je do jednej liczby, a `sumf += dw·dx·sumi` skaluje blok.
- Q5_0: `DuplicateSelectedScalarToVector128` rozgłasza 4 bajty `qh`, maska bitów `1 << (j & 7)` wybiera piąty bit, a `Or(lowNibble, AndNot(0x10, highBitMask))` daje wartości ze znakiem przed SDOT.
- Q6_K: maski 0x0F i 0x30 składają 6-bitowe wartości z `ql` i `qh`, potem odjęcie 32.
- Kolejność sumowania jest ta sama co w wersji skalarnej, więc wyniki są identyczne co do bitu; 32 testy porównują `BitConverter.SingleToInt32Bits`.
- Interpretacja z kodu: `VecDotQ8_0NeonR4` liczy jeden wiersz grupy R4 (`rowInGroup`), więc blok aktywacji jest ładowany osobno dla każdego z 4 wierszy. Opis PR mówi o „sharing each loaded Q8_0 activation block across all 4 weight rows”, ale tak robią tylko kernele AVX2.

**Efekt.** Commit i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Redukcja ADDV co 32 wartości i jeden łańcuch zależności na sumie float; bit-identyczność z wersją skalarną wyklucza kilka niezależnych akumulatorów (Interpretacja).
- Bez ścieżki i8mm (`SMMLA`) i bez kernela 4-row na ARM.
- Kwantyzacja aktywacji, dekwantyzacja, RoPE i maskowanie logitów zostały na ARM64 skalarne. Operacje na `TensorPrimitives` są przenośne i korzystają z NEON przez `Vector128` (Interpretacja: zachowanie biblioteki .NET, repozytorium tego nie testuje).

**Jak przenieść do innych silników.** Dla silników .NET: klasa `System.Runtime.Intrinsics.Arm.Dp` daje SDOT, a wywołanie warunkowe w istniejącym punkcie wejścia skalarnym przenosi wszystkie ścieżki naraz. Wzorzec testu wart skopiowania niezależnie od języka: każdy kernel SIMD porównany ze skalarnym na surowych bitach wyniku, dla losowych bloków i wartości granicznych (`sbyte.MinValue`, wszystkie wzorce wysokiego bitu Q5_0).

**Przydatność dla unpolar.** Brak. `ggml_vec_dot_q8_0_q8_0` w b12110 na NEON liczy dwa bloki na iterację z dwoma akumulatorami `float32x4_t` i redukuje dopiero na końcu, a przy `__ARM_FEATURE_MATMUL_INT8` liczy dwa wiersze naraz przez `vmmlaq_s32`. Jedyną rzeczą wartą zabrania są testy równości bitów jako sposób pilnowania budżetu 0,01 przy zmianach kerneli (Lekcje).

### T6. Własna pula wątków: dispatch przez wskaźnik do funkcji, spin-wait w decode, limit wątków decode

![T6: Własna pula wątków: dispatch przez wskaźnik do funkcji, spin-wait w decode, limit wątków decode](kkokosa--dotllm/t6.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`4789366fbb07`](https://github.com/kkokosa/dotLLM/commit/4789366fbb07e5c17fce9f262c35f3f9325618bf) `ComputeThreadPool` z dispatchem przez `delegate*`; [`d1978d294fc8`](https://github.com/kkokosa/dotLLM/commit/d1978d294fc89aaf3571be5b4f6f30a9fb51a462) spin-wait w decode, topologia NUMA, P-core, limit wątków decode; [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9) naprawa limitu wątków decode; [`a2880cbfa81e`](https://github.com/kkokosa/dotLLM/commit/a2880cbfa81e9860217ebf22fee9186f6ee52732) naprawa zgubionego pierwszego dispatchu; [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) przypinanie wątku wywołującego (`PinCallerThread`) |
| PR | [#39](https://github.com/kkokosa/dotLLM/pull/39), [#65](https://github.com/kkokosa/dotLLM/pull/65), [#67](https://github.com/kkokosa/dotLLM/pull/67), [#451](https://github.com/kkokosa/dotLLM/pull/451), [#116](https://github.com/kkokosa/dotLLM/pull/116) |
| unpolar | **brak**: pula ggml już kręci się na barierze, a NUMA i P-core nie dotyczą iPhone'a |

**Problem.** Do 2026-03-06 inference był jednowątkowy. Standardowa pula .NET alokuje delegaty i kolejkuje zadania, co przy 3–5 dispatchach na warstwę decode jest drogie.

**Mechanizm.**
- `ComputeThreadPool`: N − 1 wątków roboczych i wątek wywołujący; `Dispatch(nint ctxPtr, delegate*<nint, int, int, void>)` z kontekstem jako struct na stosie, więc gorąca ścieżka nie alokuje. Synchronizacja przez `ManualResetEventSlim` i `CountdownEvent`.
- Podział pracy: GEMV po wierszach (wyrównanie do 4, równolegle od 32 wierszy), GEMM po kaflach, attention po głowach. Każdy element wyniku liczy jeden wątek, więc wynik jest identyczny przy każdej liczbie wątków (26 testów w PR #39).
- [`d1978d294fc8`](https://github.com/kkokosa/dotLLM/commit/d1978d294fc89aaf3571be5b4f6f30a9fb51a462): `DispatchMode.EventBased` dla prefillu i `SpinWait` dla decode. W `SpinWait` workery czytają licznik generacji `Volatile.Read(_dispatchGeneration)` do 10 000 iteracji, potem wracają do zdarzenia. Licznik zamiast flagi chroni przed problemem ABA. Decode używa tylko tylu wątków, ile wynosi szacunek kanałów pamięci (2 na desktopie) albo `--decode-threads`. Wykrywanie NUMA i P-core przez `GetLogicalProcessorInformationEx` (Windows) i sysfs (Linux); `CpuAffinity.PinCurrentThread` na macOS zwraca false.
- [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) dodaje przypinanie wątku wywołującego na procesorach hybrydowych.

**Efekt.** PR #39 (Ryzen 7 5800HS 8C/16T, .NET 10.0.3, AVX2):
- `GemvQ8_0` M = K = 4096: 1 409 µs na 1 wątku, 731 na 2, 454 na 4, 310 na 8 (4,54×).
- `GemvF32`: 2 605 µs na 1 wątku, 2 048 µs na 8 (1,27×); autor: „memory-bandwidth bound at 64MB weight matrix”.
- `GemmQ8_0` N = 64: 5,04× na 8 wątkach; attention (32 głowy, 8 KV, headDim 64, 128 pozycji): 3,37×.
- End-to-end na 8 wątkach: SmolLM-135M Q8_0 decode 88,5 tok/s, Llama-3.2-1B Q8_0 18,8 tok/s.
- PR #65 (spin-wait, NUMA) nie podaje pomiarów.

**Koszty i ograniczenia.**
- Limit wątków decode przy braku topologii spadał do 2. Commit [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9): „causing up to 4x regression on larger models (Llama-3B Q4_K_M: 11.8 → 2.7 tok/s)”.
- Wyścig przy starcie: worker uruchomiony po pierwszym `Dispatch()` brał go za stare wybudzenie i blokował się na `_completion.Wait()`. Naprawa w [`a2880cbfa81e`](https://github.com/kkokosa/dotLLM/commit/a2880cbfa81e9860217ebf22fee9186f6ee52732) (`int lastGeneration = 0`).
- Spin-wait zużywa CPU także wtedy, gdy nie ma pracy; prefill płaci za każde wybudzenie przez jądro.

**Jak przenieść do innych silników.** Dla silników na runtime z GC: pula z własnymi wątkami i wskaźnikiem do funkcji zamiast delegatów, kontekst na stosie, deterministyczny podział wyniku. Tryb spin dla krótkich, częstych dispatchy, z limitem iteracji. Limit wątków decode jako heurystyka musi mieć bezpieczną wartość domyślną, gdy topologii nie da się odczytać.

**Przydatność dla unpolar.** Brak. Pula ggml (`ggml_barrier`) już synchronizuje wątki przez spin na atomikach i rozdziela kafle `mul_mat` dynamicznie. Przypinanie do NUMA i P-core nie ma odpowiednika na iPhonie, a dotLLM samo nie przypina wątków na systemach Apple.

### T7. Jeden dispatch dla projekcji Q, K, V oraz gate i up w decode

![T7: Jeden dispatch dla projekcji Q, K, V oraz gate i up w decode](kkokosa--dotllm/t7.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`f3d3bf88aff5`](https://github.com/kkokosa/dotLLM/commit/f3d3bf88aff5941537fcd52435e63db7f829da09) |
| PR | [#58](https://github.com/kkokosa/dotLLM/pull/58) |
| unpolar | **brak**: tylko decode |

**Problem.** W decode każda z projekcji Q, K, V, gate i up była osobnym dispatchem z barierą. PR szacuje koszt na „72 total for a 24-layer model, ~144-216μs per token” (szacunek, nie pomiar).

**Mechanizm.** `FusedDecodeGemv3` i `FusedDecodeGemv2` (`MatMulFusedDecode.cs`) dzielą łączną liczbę wierszy Q, K i V między wątki; każdy wątek przechodzi swój zakres kolejno przez trzy macierze. Wymaga tej samej rodziny formatów (Q8_0/Q5_0 albo K-quants), bo wszystkie trzy czytają jedno skwantyzowane wejście. Projekcje z różnych rodzin liczą się osobno. Ścieżka działa tylko dla `seqLen` = 1 z pulą wątków; prefill bez zmian.

**Efekt.** PR #58, SmolLM-135M Q4_K_M, krótki prompt, 20 tokenów: decode 109,5 → 119,5 tok/s (+9,2%), prefill 127,6 → 145,6 tok/s (+14,1%). Autor: „Larger models (Llama-1B, 3B) show marginal impact since per-token compute dominates dispatch overhead.” Interpretacja: fuzja dotyczy tylko `seqLen` = 1, więc zmiana prefillu na krótkim prompcie nie wynika z tej techniki; PR tego nie wyjaśnia.

**Koszty i ograniczenia.** Zysk maleje z rozmiarem modelu. Kod ma osobne ścieżki dla mieszanych formatów.

**Jak przenieść do innych silników.** Gdzie scheduler wątków jest własny: grupować macierze czytające to samo wejście w jedno zadanie z łącznym podziałem wierszy. W grafie obliczeń (ggml) odpowiednikiem jest łączenie wag Q, K i V w jedną macierz przy konwersji modelu.

**Przydatność dla unpolar.** Brak. Technika dotyczy tylko decode, a unpolar liczy jeden forward po prompcie bez generowania.

### T8. Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode

![T8: Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode](kkokosa--dotllm/t8.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`6c06fbf6967c`](https://github.com/kkokosa/dotLLM/commit/6c06fbf6967c92d8c4796334e7163cdb5547f943) |
| PR | [#64](https://github.com/kkokosa/dotLLM/pull/64) |
| unpolar | **brak**: tylko decode |

**Problem.** RMSNorm zapisywał pełny wektor `normOut`, a kwantyzacja wejścia czytała go ponownie. SiLU i mnożenie przez `up` to trzy przejścia po wektorze pośrednim (do 57 KB dla Llama-3B według PR).

**Mechanizm.**
- `FusedOps.RmsNormQuantize` (warianty Q8_0, Q8_1, Q8_K): przejście 1 liczy `SumOfSquares` i skalę; przejście 2 dla każdego bloku normalizuje `x·rmsScale·w` do bufora na stosie (128 B dla Q8_0, 1 024 B dla Q8_K), szuka maksimum i od razu zapisuje blok skwantyzowany. `normOut` nie jest zapisywany. Druga runda PR zwektoryzowała oba przejścia w AVX2.
- `FusedOps.SwiGLU`: kafle po 256 floatów (1 KB), na kaflu `TensorPrimitives.Sigmoid`, potem dwa `Multiply`; wynik pośredni zostaje w L1.
- Fuzja działa tylko dla `seqLen` = 1, gdy Q, K i V (albo gate i up) mają jedną rodzinę formatów. Prefill, wagi F32/F16 i mieszane rodziny liczą jak wcześniej.

**Efekt.** Brak pomiarów: punkt testu „Benchmark: bench_compare.py before/after” został niezaznaczony. Testy (30) sprawdzają wynik bajt w bajt z wersją niefuzowaną.

**Koszty i ograniczenia.** PR: pierwsza wersja SwiGLU miała własny wielomian exp (Cephes) i „small precision differences from `TensorPrimitives.Sigmoid` compounded across 9+ layers, producing completely different greedy decode outputs”. Fuzję QKV z RoPE odłożono: „high complexity … with modest benefit (~16KB saved per layer for 3B model)”.

**Jak przenieść do innych silników.** Fuzja normy z kwantyzacją wejścia ma sens tam, gdzie GEMV czyta wejście skwantyzowane, a norma jest osobnym kernelem. W decode oszczędza zapis i odczyt wektora `hidden`; w prefillu zysk jest mały wobec ruchu wag (Interpretacja). Lekcja z PR: przybliżenia funkcji w aktywacjach sprawdzać na wyniku całego modelu, nie tylko na tolerancji kernela.

**Przydatność dla unpolar.** Brak. Ścieżka działa tylko w decode, a prefill dotLLM liczy RMSNorm i kwantyzację osobno, tak jak ggml.

### T9. Attention na CPU: GQA bez kopiowania K i V, kafelki z online softmax, maski przez granice pętli

![T9: Attention na CPU: GQA bez kopiowania K i V, kafelki z online softmax, maski przez granice pętli](kkokosa--dotllm/t9.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`a0445576191a`](https://github.com/kkokosa/dotLLM/commit/a0445576191a8028bb8efebc271d8d26a23f5a94) attention z GQA i RoPE z tablicami cos/sin; [`f447091d8518`](https://github.com/kkokosa/dotLLM/commit/f447091d85185f648d1b0861090c432a2a50ebd1) sliding window, RoPE NeoX, QK-norm; [`a06274353b4a`](https://github.com/kkokosa/dotLLM/commit/a06274353b4a95a02f62e299c0b80b02e59e25f6) kafelki z online softmax |
| PR | [#21](https://github.com/kkokosa/dotLLM/pull/21), [#49](https://github.com/kkokosa/dotLLM/pull/49), [#62](https://github.com/kkokosa/dotLLM/pull/62) |
| unpolar | **brak**: ggml ma `flash_attn_ext` z tym samym algorytmem |

**Problem.** Pierwsza wersja attention zapisywała pełną macierz score `seqQ × seqKv` dla każdej głowy. Przy kontekście 4 096 to 64 MB na głowę, razy liczba wątków.

**Mechanizm.**
- [`a0445576191a`](https://github.com/kkokosa/dotLLM/commit/a0445576191a8028bb8efebc271d8d26a23f5a94): `Attention.Execute` mapuje głowę Q na głowę KV przez `h / (numHeads / numKvHeads)`, więc MHA, MQA i GQA działają bez kopiowania K i V. RoPE czyta tablice cos/sin `[maxSeqLen × halfDim]` liczone raz w konstruktorze; `RoPE.md`: liczba wywołań `MathF.Pow` spada z O(seqLen × halfDim) do O(halfDim), „a 4096× reduction for Llama configs”. Rotacja AVX2: `PermuteVar8x32` rozdziela pary, FMA obraca, `UnpackLow/High` składa z powrotem.
- [`f447091d8518`](https://github.com/kkokosa/dotLLM/commit/f447091d85185f648d1b0861090c432a2a50ebd1): wariant NeoX (`ApplyRotationNeoX`, pary `(i, i + halfDim)`) dla Qwen i Phi, maska sliding window dla Mistral, QK-norm dla Qwen3.
- [`a06274353b4a`](https://github.com/kkokosa/dotLLM/commit/a06274353b4a95a02f62e299c0b80b02e59e25f6): `ExecuteTiledCore` dla każdego wiersza Q przechodzi kafle K i V po `Tc` pozycji, trzyma bieżące maksimum `m`, sumę `l` i akumulator wyjścia; gdy maksimum rośnie, przeskalowuje `l` i akumulator przez `exp(m − m')`. `ComputeTileSize(headDim)` = 256 KB / (headDim · 4 B · 2), w zakresie 64–256. Score kafla leży na stosie (≤ 1 KB). Maska przyczynowa i okno to granice pętli (`visibleStart`, `visibleEnd`), nie wpisy −∞. Gdy `seqQ·seqKv·4 ≤ 8 KB`, zostaje ścieżka naiwna. Wątki dzielą głowy.

**Efekt.** PR #62: „Memory drops from O(N²) to O(tileSize) per head — 64 MB → ~1 KB at context 4096”. Pomiarów czasu nie ma; punkt „Benchmark before/after” niezaznaczony.

**Koszty i ograniczenia.**
- Iloczyn Q·K liczy `TensorPrimitives.Dot` na jednym wierszu K naraz; głowy Q z jednej grupy GQA czytają te same K i V osobno.
- Od [`f50cefe37578`](https://github.com/kkokosa/dotLLM/commit/f50cefe375781f69d2ee3b7b73e62a5aa85e1275) exp w kaflach to przybliżenie ([T10. Przybliżony exp Schraudolpha w softmaxie attention](#t10-przybliżony-exp-schraudolpha-w-softmaxie-attention)).
- W ścieżce naiwnej okno tylko wpisuje −∞, więc score poza oknem i tak są liczone (Interpretacja z kodu).
- RoPE na ARM64 jest skalarny.

**Jak przenieść do innych silników.** Online softmax na CPU wymaga tylko bufora na score jednego kafla; maski przez granice pętli oszczędzają też obliczenia. Rozmiar kafla dobierać tak, żeby kafel K i V mieścił się w L2.

**Przydatność dla unpolar.** Brak. ggml liczy `flash_attn_ext` na CPU z tym samym online softmax, a w b12110 `flash_attn_type` ma domyślnie wartość AUTO. Uwaga dotyczy tylko 6 z 24 warstw `qwen35`; pozostałe 18 to Gated DeltaNet.

### T10. Przybliżony exp Schraudolpha w softmaxie attention

![T10: Przybliżony exp Schraudolpha w softmaxie attention](kkokosa--dotllm/t10.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`f50cefe37578`](https://github.com/kkokosa/dotLLM/commit/f50cefe375781f69d2ee3b7b73e62a5aa85e1275) |
| PR | [#63](https://github.com/kkokosa/dotLLM/pull/63) |
| unpolar | **brak**: błąd kilku procent na każdym exp przy budżecie 0,01 |

**Problem.** Softmax w attention liczył `TensorPrimitives.Exp` (wielomian, według PR ~12 operacji SIMD) w trzech osobnych przejściach: odjęcie maksimum, exp, suma.

**Mechanizm.** `FastMath.FastExp` to trik Schraudolpha: `exp(x) ≈ BitCast<int, float>((int)(x · C0 + C1))` z `C0 = 12102203` (2²³/ln 2) i `C1 = 1064866805`, z obcięciem `x` do [−87,3; 88,7]. `ExpSumAndStore` w jednym przejściu odejmuje maksimum, liczy exp, zapisuje i sumuje (AVX-512, AVX2, scalar). Używają go kafle attention, ścieżka naiwna (`Softmax.ExecuteFast`) i współczynnik korekty online softmax. Softmax samplera zostaje dokładny.

**Efekt.** PR nie podaje pomiarów szybkości. Testy attention dostały tolerancję 2e-2 do 5e-2 zamiast 1e-4. Interpretacja (obliczenie autora analizy ze stałych z kodu): błąd względny pojedynczego exp na [−8; 0] to od −3,9% do +2,0%. Przy 64 losowych score (σ = 2) największy błąd prawdopodobieństwa po softmaksie wyszedł 0,006, czyli ok. 3% wartości.

**Koszty i ograniczenia.** PR zakłada, że błąd „largely absorbed by normalization”, i cytuje pracę QuAKE, ale pomiaru jakości (perplexity) nie ma. Tego samego dnia PR #64 odrzucił własny exp w SiLU, bo zmieniał greedy decode ([T8. Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode](#t8-fused-rmsnorm-z-kwantyzacją-i-kafelkowy-swiglu-w-decode)); w attention przybliżenie zostało.

**Jak przenieść do innych silników.** Tylko tam, gdzie wynik ma tolerancję rzędu procentów i jest mierzony jakością modelu. Konstrukcja jednego przejścia „shift + exp + store + sum” jest przydatna także z dokładnym exp.

**Przydatność dla unpolar.** Brak. Odczyty unpolar muszą zostać w 0,01 od referencji, a różnica między platformami zajmuje już 9,675e-03 tego budżetu (MODEL-05, M27i).

### T11. Final norm i LM head tylko dla ostatniej pozycji promptu

![T11: Final norm i LM head tylko dla ostatniej pozycji promptu](kkokosa--dotllm/t11.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c) LM head tylko dla ostatniego tokena od pierwszej wersji forward; [`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) logity dla wszystkich pozycji na potrzeby speculative decoding (regresja dla prefillu); [`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c) flaga `lastLogitOnly` |
| PR | [#22](https://github.com/kkokosa/dotLLM/pull/22), [#99](https://github.com/kkokosa/dotLLM/pull/99), [#450](https://github.com/kkokosa/dotLLM/pull/450) |
| unpolar | **brak**: llama.cpp liczy wyjście tylko dla wybranych pozycji |

**Problem.** Prefill potrzebuje logitów tylko dla ostatniej pozycji promptu, ale od [`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) (2026-04-08) `TransformerModel.Forward` liczył final RMSNorm i LM head dla wszystkich pozycji, bo weryfikacja speculative decoding czyta logity k + 1 pozycji. Bufor `Logits` urósł do `RoundUpToPowerOf2(seqLen) × vocab`.

**Mechanizm.**
- [`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c) (marzec): poprawki z przeglądu PR #22 „LM head: compute logits for last token only, return [1, vocabSize]” i „Logits buffer: constant vocabSize”.
- [`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c): logity dla wszystkich pozycji, bufor na całą sekwencję („All positions' logits for speculative verify”).
- [`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c): przeciążenie `IModel.Forward(..., bool lastLogitOnly)` z domyślną implementacją dla starych wywołań. Przy `true` final norm i `GemmInterleaved` dla LM head dostają tylko ostatni wiersz, więc projekcja idzie ścieżką GEMV `n` = 1 na wagach R4. `TransformerForwardState` śledzi `_currentLogitRows` osobno od `_currentSeqLen`. `TextGenerator` przekazuje `true` w obu ścieżkach prefillu i w prefillu modelu draft; `SpeculativeDecoder` dalej dostaje wszystkie pozycje. Modele CUDA i hybrydowy już wcześniej liczyły tylko ostatni token.

**Efekt.** Commit [`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c): „On a 151,936-vocab model (e.g., Qwen3), prefilling a 500-token prompt performed 499 discarded [151,936 x hiddenSize] projections and allocated ~615 MB of unmanaged logit buffers just to read the final 607 KB row.” Pomiaru czasu nie ma; testy sprawdzają równość logitów i spadek `ComputeMemoryBytes`.

**Koszty i ograniczenia.** Flaga jest opcjonalna, więc nowe wywołanie `Forward` bez niej wraca do liczenia wszystkich pozycji. Regresja trwała od 2026-04-08 do 2026-11-07.

**Jak przenieść do innych silników.** Wybierać wiersze wyjścia przed final norm i LM head, a bufor logitów wymiarować liczbą żądanych wierszy, nie długością batcha. Test na pamięć (`ComputeMemoryBytes`) chroni przed powrotem regresji.

**Przydatność dla unpolar.** Brak. W b12110 graf `qwen35` w ostatniej warstwie wybiera wiersze `inp_out_ids` przez `ggml_get_rows`, zanim policzy final norm i LM head, a bufor wyjścia ma rozmiar liczby żądanych logitów (0,3 MB w budżecie iOS).

### T12. KV cache prealokowany na warstwę i prompt caching przez wspólny prefiks tokenów

![T12: KV cache prealokowany na warstwę i prompt caching przez wspólny prefiks tokenów](kkokosa--dotllm/t12.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`115bc59ef6dd`](https://github.com/kkokosa/dotLLM/commit/115bc59ef6dd8668e168f9ef50b25e2e9cd08984) `SimpleKvCache`; [`a89d9260dc14`](https://github.com/kkokosa/dotLLM/commit/a89d9260dc14c8c01ea04774ed66455af1a1ec43) `PrefixCache`, czyli prompt caching przez żywy KV cache; [`17bc43835faa`](https://github.com/kkokosa/dotLLM/commit/17bc43835faa5e89b020f45010fd1afaf6da648d) trafienie także dla paged KV; [`62f1c63d46cf`](https://github.com/kkokosa/dotLLM/commit/62f1c63d46cfd72b30d1e33de6dd2e14468b2b32) sprawdzenie pojemności przed użyciem wpisu |
| PR | [#23](https://github.com/kkokosa/dotLLM/pull/23), [#91](https://github.com/kkokosa/dotLLM/pull/91), [#97](https://github.com/kkokosa/dotLLM/pull/97), [#449](https://github.com/kkokosa/dotLLM/pull/449) |
| unpolar | **brak**: stan elementu jest już kopiowany do pytania przez `llama_memory_seq_cp` |

**Problem.** Bez KV cache każdy krok decode liczył forward dla całego dotychczasowego tekstu. W czacie każda tura liczyła od nowa cały prompt z historią.

**Mechanizm.**
- `SimpleKvCache` (`DotLLM.Engine/KvCache`): dla każdej warstwy bufor K i V `[maxSeqLen × kvStride]` w FP32, alokowany z góry (`NativeMemory.AlignedAlloc`, 64 B). `Update` kopiuje wiersze po RoPE na pozycje, `GetKeysRef` zwraca widok `[0, CurrentLength)` bez kopii (`TensorRef` jako `readonly record struct`, żeby nie alokować widoków co warstwę). Rozmiar: `min(promptLen + maxTokens, MaxSequenceLength)`.
- `PrefixCache(maxEntries)`: lista wpisów (sekwencja tokenów prompt + odpowiedź, żywy `IKvCache`, czas ostatniego użycia); 1 wpis w `chat`, 4 w `serve`, LRU. `FindMatch` porównuje tokeny przez `CommonPrefixLength` (wektoryzowane w .NET) we wszystkich wpisach i wybiera najdłuższe dopasowanie. Przy trafieniu `SetCurrentLength(matched)` przycina cache w miejscu („Zero memcpy on cache hit”), a prefill liczy tylko `prompt[matched..]`. Gdy pasuje cały prompt, ostatni token idzie przez forward jeszcze raz, żeby dostać logity.
- Trafić mogą tylko `SimpleKvCache` i `PagedKvCache`; cache skwantyzowany, CUDA i hybrydowy zawsze dają miss.
- [`62f1c63d46cf`](https://github.com/kkokosa/dotLLM/commit/62f1c63d46cfd72b30d1e33de6dd2e14468b2b32): warunek `MaxLength >= requiredSize || MaxLength >= promptLen` przepuszczał za mały cache, a długość zmieniano przed sprawdzeniem. Teraz za mały cache to miss przed jakąkolwiek zmianą, a nowe alokacje przy włączonym prompt cache mają co najmniej 2 048 pozycji.

**Efekt.** PR #23 (SmolLM-135M Q8_0, Ryzen 9 7950X, jeden wątek): „eval drops from **1091 ms/token → 227 ms/token** (~4.8× speedup); gap vs llama.cpp narrows from ~132× to ~27×”; `docs/BENCHMARKS.md` zastrzega, że test generował jeden token decode. PR #91 nie podaje liczb: „This gives near-100% cache hit rates and reduces TTFT to just the cost of prefilling the new tokens.”

**Koszty i ograniczenia.**
- Cache FP32 alokowany z góry na `prompt + maxTokens`; od #449 minimum 2 048 pozycji na wpis, do 4 wpisów w serwerze.
- Błąd pojemności z kwietnia był znany jako finding w issue #121 (PR #122) i czekał na poprawkę do listopada.
- Interpretacja z czytania kodu (nieodtworzona): ostatni wygenerowany token nie przechodzi forward, więc przy zakończeniu limitem długości sekwencja wpisu może być o jeden token dłuższa niż zawartość cache.
- Cache modelu draft nie jest zapamiętywany między turami.

**Jak przenieść do innych silników.** Dla silników z jedną sekwencją na raz wystarczy kilka żywych cache z sekwencjami tokenów i porównanie najdłuższego wspólnego prefiksu; bez hashowania i bloków. Sprawdzać pojemność przed zmianą stanu wpisu.

**Przydatność dla unpolar.** Brak. unpolar dekoduje stan elementu raz i kopiuje go do pytania (`llama_memory_seq_cp`). Wspólny dla wszystkich elementów jest tylko 37-tokenowy początek (szablon, system, nagłówek `State:`, M24). Trzymanie go wymagałoby trzeciej sekwencji. Interpretacja: przy `n_seq_max` 2 stan rekurencyjny zajmuje 40,4 MB, więc kolejna sekwencja to ok. 20 MB przy marginesie 11,1 MB. Zapisany stan sekwencji na iOS jest wykluczony (PERF-08).

### T13. Paged KV cache: pula bloków po 16 tokenów, tablice bloków i kopiowanie do bufora przed attention

![T13: Paged KV cache: pula bloków po 16 tokenów, tablice bloków i kopiowanie do bufora przed attention](kkokosa--dotllm/t13.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`17bc43835faa`](https://github.com/kkokosa/dotLLM/commit/17bc43835faa5e89b020f45010fd1afaf6da648d) |
| PR | [#97](https://github.com/kkokosa/dotLLM/pull/97) |
| unpolar | **brak**: jedna sekwencja, krótki kontekst |

**Problem.** `SimpleKvCache` rezerwuje `maxSeqLen` pozycji na każde żądanie, także gdy odpowiedź kończy się wcześnie. `docs/KV_CACHE.md`: „With 10 concurrent requests averaging 200 tokens but `maxSeqLen=4096`, that's 40K tokens worth of buffers for 2K tokens of actual data — ~95% waste.”

**Mechanizm.**
- `KvBlockPool`: dla każdej warstwy jeden ciągły bufor K i V na `totalBlocks × 16` pozycji FP32, alokowany przy tworzeniu fabryki (domyślnie 65 536 tokenów = 4 096 bloków). Wolne bloki na stosie pod `lock`, liczniki referencji przez `Interlocked`, `CopyBlock` dla copy-on-write.
- `KvBlockTable`: lista bloków logicznych → fizycznych dla sekwencji, wspólna dla warstw; `Resolve(pos) = (blockIds[pos / 16], pos % 16)`, `EnsureCapacity` przydziela bloki na żądanie, `Fork` i `EnsureWritable` realizują współdzielenie i copy-on-write.
- `PagedKvCache.Update` kopiuje ciągłe pozycje w jednym bloku jednym `memcpy`.
- Attention nie czyta bloków. `GetKeysRef(layer)` kopiuje wszystkie bloki sekwencji do ciągłego bufora `[maxSeqLen × kvStride]` (jednego na sekwencję) i zwraca widok, a kernel attention zostaje bez zmian. PR: „`GetKeysRef(layer)` results are only valid until the next `GetKeysRef`/`GetValuesRef` call (shared buffer).”
- Domyślnie włączony w `serve`, opcja `--paged` w `run` i `chat`. Na GPU nie ma wersji stronicowanej, a z kwantyzacją KV silnik wraca do `QuantizedKvCache`.

**Efekt.** Liczby w PR #97 to szacunki projektowe: „<4% waste vs ~60% for static pre-allocation”, „The gather cost is O(seqLen × headDim) — negligible compared to attention's O(seqLen² × headDim).” Pomiarów brak.

**Koszty i ograniczenia.**
- Kopia całego kontekstu do bufora w każdej warstwie i w każdym kroku.
- Pula jest alokowana z góry na 65 536 tokenów (Interpretacja: przy 28 warstwach i `kvStride` 1 024 to 14 GiB adresów wirtualnych; fizycznie zależy od leniwego przydziału stron przez system).
- Zysk wymaga wielu równoległych sekwencji, a serwer obsługuje jedno żądanie naraz (`SemaphoreSlim(1, 1)`). `Fork` nie ma wywołań poza testami, więc copy-on-write w praktyce nie działa. PR sam pisze: „Single-user CLI (`run`/`chat`) doesn't benefit from paging”.

**Jak przenieść do innych silników.** Pula bloków i tablice bloków to połowa PagedAttention; zysk przy wielu sekwencjach daje dopiero kernel attention czytający bloki bezpośrednio i współdzielenie prefiksów przez `Fork`. Bez tych dwóch części paging kosztuje kopię i nic nie oszczędza.

**Przydatność dla unpolar.** Brak. unpolar woła `llama_decode` z jedną sekwencją, `n_ctx` 1 024, a KV cache to 12,6 MB w 6 warstwach uwagi.

### T14. Kwantyzacja KV cache do Q8_0 i Q4_0 z oknem ostatnich tokenów w pełnej precyzji

![T14: Kwantyzacja KV cache do Q8_0 i Q4_0 z oknem ostatnich tokenów w pełnej precyzji](kkokosa--dotllm/t14.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`1652b8647b31`](https://github.com/kkokosa/dotLLM/commit/1652b8647b31d28defce7aa48ef0c860af44e405) kwantyzacja Q8_0 i Q4_0 z oknem pełnej precyzji na CPU i GPU; [`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347) kopia okna na GPU jedną operacją |
| PR | [#75](https://github.com/kkokosa/dotLLM/pull/75), [#114](https://github.com/kkokosa/dotLLM/pull/114) |
| unpolar | **częściowa**: KV unpolar to 12,6 MB w 6 warstwach; Q8_0 daje ok. 5,9 MB marginesu, jeśli odczyty zostaną w 0,01 |

**Problem.** KV cache w FP32 (CPU) i FP16 (GPU) ogranicza długość kontekstu.

**Mechanizm.**
- `KvCacheConfig(KeyDType, ValueDType, MixedPrecisionWindowSize)`; typy F32, Q8_0, Q4_0, osobno dla K i V (`--cache-type-k`, `--cache-type-v`, `--cache-window`, domyślnie okno 0).
- Każda warstwa ma dwa regiony: skwantyzowany bufor append-only na `maxSeqLen` pozycji i ring buffer ostatnich W pozycji w pełnej precyzji (FP32 na CPU, FP16 na GPU; slot = `pos mod W`).
- „Quantize-on-evict”: pozycja wypychana z okna jest kwantyzowana z ringu do regionu skwantyzowanego; przy W = 0 każda pozycja jest kwantyzowana od razu. Serwer zawsze używa W = 0.
- Q8_0 to 34 B na 32 wartości, Q4_0 18 B. Kwantyzacja przy zapisie na CPU jest skalarna, dekwantyzacja ma AVX2.
- CPU: `TransformerModel` wykrywa `IQuantizedKvCache` i woła `ExecuteTiledQuantizedHead`: kafel jednej głowy dekwantyzowany do bufora tymczasowego, online softmax ([T9. Attention na CPU: GQA bez kopiowania K i V, kafelki z online softmax, maski przez granice pętli](#t9-attention-na-cpu-gqa-bez-kopiowania-k-i-v-kafelki-z-online-softmax-maski-przez-granice-pętli)), potem ring czytany wprost.
- GPU: `CudaQuantizedKvCache.PrepareAttentionScratch` dekwantyzuje cały region do bufora FP16 przed attention w każdej warstwie; [`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347) zamienia kopie okna wiersz po wierszu na jedną lub dwie kopie.

**Efekt.** PR #75: „**Compression ratios**: Q8_0 = 3.76× (CPU) / 1.88× (GPU), Q4_0 = 7.11× (CPU) / 3.56× (GPU)”. Interpretacja: to stosunki bajtów na wartość (4 / 1,0625, 4 / 0,5625, 2 / 1,0625, 2 / 0,5625), bez okna i bufora GPU, nie pomiary. Pomiarów szybkości i jakości (perplexity) brak; test planu sprawdza tylko „coherent output” dla SmolLM-135M.

**Koszty i ograniczenia.**
- GPU dekwantyzuje cały skwantyzowany prefiks w każdej warstwie i w każdym kroku (Interpretacja: ruch pamięci O(seqLen) na warstwę).
- Nie łączy się z paged KV ani z prompt cache.
- Interpretacja z czytania kodu (nieodtworzona): przy W > 0 i prefillu dłuższym niż W pozycje sprzed okna są kwantyzowane z niezapisanych slotów ringu, a `Rollback` nie przywraca slotów nadpisanych przez odrzucone tokeny.

**Jak przenieść do innych silników.** Okno pełnej precyzji dla ostatnich tokenów ma sens w generowaniu, gdzie najnowsze pozycje dostają najwięcej uwagi. Kwantyzację przy wypychaniu trzeba liczyć po zapisie do ringu, a prefill dłuższy niż okno kwantyzować wprost z wejścia. Na GPU dekwantyzacja powinna być w kernelu attention, nie w osobnym przejściu.

**Przydatność dla unpolar.** Częściowa. KV cache unpolar to 12,6 MB (iOS, `n_ctx` 1 024), tylko w 6 warstwach pełnej uwagi. Interpretacja: Q8_0 zamiast F16 to 34 B zamiast 64 B na 32 wartości, czyli ok. 6,7 MB i ok. 5,9 MB marginesu pod limitem 130 MB. Okno pełnej precyzji z dotLLM nic nie daje, bo unpolar zapisuje cały prompt jednym prefillem i nie generuje. llama.cpp b12110 ma to już jako `type_k` i `type_v`; skwantyzowane V wymaga Flash Attention. Następny krok: w `BasalRuntime` ustawić `type_k = type_v = GGML_TYPE_Q8_0` z `flash_attn_type` ENABLED i zmierzyć na iPhonie Air trzy świeże procesy: szczyt `phys_footprint`, ms na element i odczyty w granicy 0,01 od referencji.

### T15. Speculative decoding: draft, weryfikacja k+1 tokenów jednym forwardem, rollback przez długość cache

![T15: Speculative decoding: draft, weryfikacja k+1 tokenów jednym forwardem, rollback przez długość cache](kkokosa--dotllm/t15.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) draft, weryfikacja, akceptacja, `IKvCache.Rollback`; [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52) ograniczenie do greedy i wycofanie zbyt mocnych deklaracji |
| PR | [#99](https://github.com/kkokosa/dotLLM/pull/99), [#122](https://github.com/kkokosa/dotLLM/pull/122) |
| unpolar | **brak**: unpolar nic nie generuje |

**Problem.** Decode liczy jeden token na przejście po wszystkich wagach.

**Mechanizm.**
- Drugi model GGUF jako draft (zawsze CPU `TransformerModel`); zgodność słowników: różnica rozmiaru do 128 („matching llama.cpp's `SPEC_VOCAB_MAX_SIZE_DIFFERENCE`”), tokeny draftu spoza wspólnej części są odrzucane.
- `DraftAndVerify`: k (domyślnie 5) kroków draftu po jednym tokenie; jeden forward modelu docelowego na `[last, d1…dk]`; akceptacja od lewej, dopóki token draftu równa się argmax celu, potem token celu; przy k zgodnych dochodzi token bonusowy.
- `IKvCache.Rollback(length)` we wszystkich implementacjach tylko zmniejsza licznik długości; odrzucone wiersze zostają i są nadpisywane.
- [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52): ścieżka probabilistyczna (`r < min(1, p/q)`, poprawione losowanie z `max(0, p − q)`) liczyła p i q z surowego softmaxu, a tokeny losował pełny `SamplerPipeline`. Commit: „Only argmax is invariant to those transforms, so the implementation is distributionally correct only under effectively-greedy sampling.” Konstruktor rzuca `NotSupportedException`, a żądania z temperaturą > 0 albo z repetition penalty idą zwykłą pętlą.

**Efekt.** PR #99 („CPU, temp=0, K=5, best-of-9”, sprzęt niepodany): Llama 3B Q8 + 1B Q4: 8,9 → 9,9 tok/s, „1.11x”, akceptacja 67%; Qwen 3B Q8 + 0.5B Q8: 10,1 → 4,0 tok/s, 0,39×, 25%; Qwen 7B Q8 + 1.5B Q8: 4,5 → 2,8 tok/s, 0,63×, 35%. PR: „Speedup is modest on CPU due to compute-bound Q8_0 inference”.

**Koszty i ograniczenia.**
- Na CPU dwie z trzech par są wolniejsze niż zwykłe dekodowanie. `docs/SPECULATIVE.md` w HEAD dalej obiecuje „2-3× speedup”.
- Weryfikacja wymusiła logity dla wszystkich pozycji, co do listopada spowalniało każdy prefill ([T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu)).
- Interpretacja z czytania kodu (nieodtworzona): przy akceptacji wszystkich k tokenów cache draftu ma jedną niezapisaną pozycję; dla modelu docelowego na CUDA `DraftAndVerify` czytałby wiersze logitów, których model nie zwraca.

**Jak przenieść do innych silników.** Rollback przez licznik długości działa w każdym ciągłym KV cache. Akceptację probabilistyczną trzeba liczyć na rozkładach po tych samych transformacjach, z których losuje sampler.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden forward po prompcie i softmax kodów opcji; niczego nie generuje.

### T16. Backend CUDA z C#: PTX przez Driver API, aktywacje FP16, prefill przez cuBLAS, decode przez własny GEMV

![T16: Backend CUDA z C#: PTX przez Driver API, aktywacje FP16, prefill przez cuBLAS, decode przez własny GEMV](kkokosa--dotllm/t16.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`4bcf0e0b603d`](https://github.com/kkokosa/dotLLM/commit/4bcf0e0b603d506b943aa95c06dd28051f21ada2) backend CUDA: Driver API, PTX, potok FP16; [`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347) przepisane kernele: attention z online softmax, dekwantyzacja, `half2`, `__launch_bounds__`, wybiórczy fast-math |
| PR | [#71](https://github.com/kkokosa/dotLLM/pull/71), [#114](https://github.com/kkokosa/dotLLM/pull/114) |
| unpolar | **brak**: CUDA nie występuje na urządzeniach Apple |

**Problem.** Biblioteki .NET dla GPU nie dawały pełnej kontroli nad kernelami albo licencji. `docs/CUDA.md` (PR #71): ILGPU bez Tensor Cores w własnych kernelach i bez BF16, ManagedCuda „switched to GPLv3/Commercial dual license from CUDA 12 onward”, ComputeSharp tylko DX12.

**Mechanizm.**
- `CudaDriverApi`: `[LibraryImport("cuda")]` do Driver API, `CublasApi` do `cublasGemmEx`. Bez `cudart`, bez NVRTC i bez własnej biblioteki C. Kernele `native/kernels/*.cu` kompilowane `nvcc -ptx -arch=compute_61`; `cuModuleLoadData` kompiluje PTX do kodu karty przy ładowaniu. Uchwyty `CUfunction` w polach `CudaKernels`.
- Aktywacje, residual stream i KV cache w FP16, akumulacja w FP32 w każdym kernelu; cuBLAS jako `cublasGemmEx` z `CUBLAS_COMPUTE_32F` i `CUBLAS_TENSOR_OP_MATH`.
- `CudaTransformerModel.Project`: prefill dekwantyzuje projekcję do wspólnego bufora FP16 (`DequantScratch`) i liczy GEMM w cuBLAS; decode liczy `quantized_gemv` (256 wątków na wiersz, wątek na blok) wprost na blokach Q8_0, Q5_0, Q4_K, Q5_K, Q6_K. Typy z GEMV nie mają trwałej kopii FP16 w VRAM.
- Jeden stream, jedna synchronizacja przed kopią logitów; LM head tylko dla ostatniego tokena.
- Wave 6 ([`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347)): attention z kaflami po 256 pozycji i online softmax zamiast pełnego wektora score w pamięci współdzielonej, dekwantyzacja z zapisami coalesced i siatką do 256 bloków, `half2` w kernelach element-wise, fast-math tylko tam, gdzie precyzja nie ma znaczenia, KV kopiowany zbiorczo: „For a 512-token prefill across 32 layers, this reduces from 32,768 P/Invoke calls to 64”.

**Efekt.**
- PR #71, RTX 3050 Laptop 4 GB, decode: Llama-3.2-1B Q8_0 44,3 tok/s wobec 24,5 tok/s llama.cpp GPU i 18,4 tok/s dotLLM CPU; Llama-3.2-3B Q8_0 18,0 wobec 7,4; Q4_K_M wolniej niż llama.cpp (1B: 20,7 wobec 36,5). „GPU prefill slower than llama.cpp”, bez liczb.
- PR #114, GTX 1050: Llama-3.2-1B Q4_K_M 1,7 → 3,1 tok/s (+82%), Q8_0 4,0 → 6,1 (+53%), Qwen3-0.6B Q8_0 15,1 → 18,6 (+23%); RTX 3050: Phi-3-mini f16 3,2 → 6,6 (+106%), Qwen3-0.6B 57,2 → 66,8 (+17%), ale „Known regressions (RTX 3050 only)”: Llama-3.2-1B Q4_K_M 20,9 → 17,8 (−15%), Llama-3.2-3B Q4_K_M 9,1 → 7,9 (−13%).

**Koszty i ograniczenia.**
- FP16 residual: commit #71 „Qwen models show maxDiff=4.7/layer vs 0.3 for Llama”; ROADMAP: „growing to maxDiff=14.9 by layer 24 — enough to flip the argmax token”. Poprawka na FP32 nie weszła do HEAD.
- PTX `compute_61` nie pozwala własnym kernelom użyć `mma` (Interpretacja); Tensor Cores tylko przez cuBLAS.
- Interpretacja z notatek: GEMV Q4_K ma wątek na superblok, więc przy K = 2 048 pracuje 8 z 256 wątków, co pasuje do słabego wyniku Q4_K_M.
- Regresja Q4_K_M z Wave 6 nie została wyjaśniona ani naprawiona.

**Jak przenieść do innych silników.** Dla silników w językach zarządzanych: P/Invoke do Driver API i PTX ładowany w runtime daje kernele bez natywnej biblioteki pośredniej i bez kompilacji dla każdej platformy. Residual stream trzymać w FP32 (llama.cpp robi tak standardowo, jak zauważa ROADMAP dotLLM).

**Przydatność dla unpolar.** Brak. iOS liczy tylko na CPU, Mac na Metal; CUDA nie występuje.

### T17. Hybrydowy podział warstw między GPU i CPU

![T17: Hybrydowy podział warstw między GPU i CPU](kkokosa--dotllm/t17.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`0e482e430e75`](https://github.com/kkokosa/dotLLM/commit/0e482e430e755961777debbf2277f68d6a103678) |
| PR | [#73](https://github.com/kkokosa/dotLLM/pull/73) |
| unpolar | **brak**: brak osobnej pamięci GPU i CUDA |

**Problem.** Model większy niż VRAM nie mieścił się na GPU w całości.

**Mechanizm.** `--gpu-layers N`: embedding i warstwy 0…N−1 na GPU (FP16), warstwy N…L−1, final norm i LM head na CPU (FP32, wagi R4, pula wątków). `CudaWeights.LoadFromGguf` wysyła do VRAM tylko pierwsze N warstw i embedding. Na granicy po synchronizacji streamu stan ukryty `[seqLen × hidden]` FP16 jest kopiowany do bufora hosta i konwertowany do FP32 przez `TensorPrimitives.ConvertToSingle`. `HybridKvCache` trzyma KV warstw GPU w VRAM (FP16), a warstw CPU w RAM (FP32). LM head na CPU oszczędza kopię logitów rozmiaru słownika.

**Efekt.** PR #73: „Transfer overhead is negligible: 8 KB per decode token (hiddenSize=4096 × FP16), ~1 ms for 4096-token prefill on PCIe 4.0.” (Interpretacja: szacunek z przepustowości, nie pomiar). Jedyny pomiar: GTX 1050 2 GB, „SmolLM fits in VRAM and benefits from GPU (43 tok/s GPU vs 30 tok/s CPU)”. Liczb dla podziału warstw brak; integracyjny test przyspieszenia na większej karcie został niezaznaczony.

**Koszty i ograniczenia.** GPU czeka, gdy liczy CPU, i odwrotnie: jeden stream, bufor hosta stronicowany, bez nakładania (Interpretacja z kodu). Repacking R4 obejmuje też warstwy liczone na GPU. Tryb hybrydowy nie ma skwantyzowanego KV ani prompt cache.

**Jak przenieść do innych silników.** Podział po warstwach z jedną granicą GPU → CPU i LM head po stronie CPU jest najprostszy; zysk przy dużych modelach wymaga pamięci hosta przypiętej i nakładania kopii z obliczeniami.

**Przydatność dla unpolar.** Brak. Na iPhonie i iPadzie inference liczy tylko CPU, na Macu Metal ze wspólną pamięcią; nie ma VRAM do podziału.

### T18. Constrained decoding z maską tokenów zapamiętaną dla stanu automatu

![T18: Constrained decoding z maską tokenów zapamiętaną dla stanu automatu](kkokosa--dotllm/t18.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`bf15f1a71690`](https://github.com/kkokosa/dotLLM/commit/bf15f1a716904477580af8cbe68b2bf3abd60aa4) tryb JSON; [`230221e17ca6`](https://github.com/kkokosa/dotLLM/commit/230221e17ca64b4ef2df9c43e7741a2aa2d8b364) JSON Schema; [`17cec2aaf552`](https://github.com/kkokosa/dotLLM/commit/17cec2aaf552df4550c601b526ecb0f540986843) regex (DFA) i gramatyka GBNF (PDA); [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) kubełki pierwszego znaku i LRU dla schematu |
| PR | [#77](https://github.com/kkokosa/dotLLM/pull/77), [#79](https://github.com/kkokosa/dotLLM/pull/79), [#81](https://github.com/kkokosa/dotLLM/pull/81), [#116](https://github.com/kkokosa/dotLLM/pull/116) |
| unpolar | **brak**: unpolar nie generuje |

**Problem.** Wymuszenie poprawnego JSON, schematu, regexa albo gramatyki wymaga przed każdym tokenem maski dozwolonych tokenów; sprawdzenie całego słownika co krok jest drogie.

**Mechanizm.**
- `IDecodingConstraint` (`Advance`, `GetAllowedTokens`, `IsComplete`, `Clone`); `TokenMask` to bit na token (`long[]`, „A 128K vocabulary requires only 16KB”).
- Przy pierwszym wejściu w stan automatu `BuildAndCacheMask` przechodzi cały słownik: dekoduje token, kopiuje automat jako struct i podaje mu znaki tokena. Wynik trafia do cache pod kluczem stanu. Automaty to struktury z `InlineArray`, więc kopia nie alokuje: `JsonCharParser` (stos 64), `SchemaTracker` (~1,3 KB), `DfaSimulator` (jeden `int`; DFA z minimalizacją Hopcrofta i klasami równoważności znaków), `PdaSimulator` (stos powrotów 64).
- `TokenMaskApplier.Apply`: dla słowa 64 bitów same jedynki → pomiń, same zera → `Fill(−∞)`, inaczej AVX2 rozszerza bajt maski do 8 lane'ów i `VBLENDVPS` wpisuje −∞. Na ARM64 pętla skalarna.
- [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) dla JSON Schema: tokeny pogrupowane po pierwszym znaku (`FirstCharBuckets`), schemat odrzuca cały kubełek jednym sprawdzeniem; cache LRU 4 096 zamiast czyszczenia całości po przepełnieniu.

**Efekt.** Pomiarów czasu brak. PR #77: „First decode step builds ~20 masks (one per unique state encountered); subsequent tokens are cache hits.” PR #81 i `docs/CONSTRAINED_DECODING.md` podają szacunki, m.in. „steady-state <0.5% overhead for models ≥135M” i „~5–15μs per token”. [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b): „at typical schema states only ~10 of ~256 buckets survive, eliminating >95% of the ~160 MB per-mask-build clone cost”, bez pomiaru; benchmarki dodano bez wyników.

**Koszty i ograniczenia.**
- Każde żądanie tworzy nowy constraint, więc cache masek i kubełki budują się od zera dla każdego zapytania.
- Interpretacja z czytania kodu (nieodtworzona): klucz cache w trybie JSON to 32-bitowy hash z głębokością obciętą do 2 i wierzchołkiem stosu, więc tokeny zamykające kilka poziomów naraz (np. `}}`) mogą dostać maskę z innego stanu; podobny problem w gramatyce naprawiono w tym samym PR, w JSON nie.

**Jak przenieść do innych silników.** Maska jako bitset, cache po stanie automatu, automaty jako wartości kopiowane bez alokacji, pomijanie słów 64-bitowych w całości. Kubełki po pierwszym znaku tną skan słownika bez pełnego drzewa prefiksów.

**Przydatność dla unpolar.** Brak. unpolar czyta logity kodów opcji na ostatniej pozycji i liczy softmax float32 tylko po nich; nic nie jest generowane.

### T19. Sampling i pętla generowania bez zbędnych przejść po słowniku

![T19: Sampling i pętla generowania bez zbędnych przejść po słowniku](kkokosa--dotllm/t19.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`482b75042422`](https://github.com/kkokosa/dotLLM/commit/482b750424228cde9a3c02a720c66120ab11af8a) pipeline samplera bez alokacji; [`329945373f9a`](https://github.com/kkokosa/dotLLM/commit/329945373f9a25270fe353ca7beb7049cbc6a767) remisy w top-K i fallback samplera; [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) top-K przez kopiec rozmiaru K; [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52) `IncrementalDetokenizer` |
| PR | [#24](https://github.com/kkokosa/dotLLM/pull/24), [#111](https://github.com/kkokosa/dotLLM/pull/111), [#116](https://github.com/kkokosa/dotLLM/pull/116), [#122](https://github.com/kkokosa/dotLLM/pull/122) |
| unpolar | **brak**: brak samplingu |

**Problem.** Każdy krok samplera z pełnym softmaxem albo pełnym sortowaniem słownika (do 152 tys. pozycji) kosztuje przy każdym tokenie; pierwsza pętla generowania dekodowała też cały dotychczasowy tekst w każdym kroku.

**Mechanizm.**
- `SamplerPipeline.Sample`: najpierw repetition penalty, przy temperaturze ≤ 0 od razu `IndexOfMax`; potem temperatura, top-K, top-P, min-P i losowanie. Kroki maskują logity wpisując −∞ w miejscu; wyłączone kroki nie trafiają do tablicy.
- Min-P w przestrzeni logitów: próg `max + ln(minP)` zamiast softmaxu („eliminate SoftMax, use logit-space threshold (zero alloc)”).
- Top-P: `Array.Sort` par wartość–indeks z `ArrayPool` (wersja O(V²) z sortowaniem przez wstawianie odpadła w przeglądzie PR).
- `CategoricalSampler`: `stackalloc` do 4 096 pozycji, wyżej `ArrayPool` („avoid LOH”). Repetition penalty na posortowanej tablicy zamiast `HashSet`.
- [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b): `TopKSampler.FindKthLargest` z kopcem rozmiaru K (`stackalloc` do K = 512): O(V log K) zamiast pełnego sortowania; obsługa remisów z [`329945373f9a`](https://github.com/kkokosa/dotLLM/commit/329945373f9a25270fe353ca7beb7049cbc6a767) zachowana bit w bit.
- [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52): `IncrementalDetokenizer` dekoduje okno 4–32 ostatnich tokenów zamiast całego wyjścia co krok: „streaming + stop checks are O(n), not O(n²)”.

**Efekt.** Pomiarów samplera brak. Komentarz w kodzie top-K (szacunek): „~5–15× faster than a full `Array.Sort`” dla K = 40 przy słowniku 128K. PR #116: wahania „±40–60%” w benchmarkach po zmianie autor przypisał dławieniu termicznemu, bo „TopK early-exits when `temp=0`”.

**Koszty i ograniczenia.** Top-P nadal sortuje cały słownik, także gdy top-K zostawił K wartości, a losowanie liczy drugi softmax (Interpretacja z kodu). Repetition penalty z pełną historią sortuje rosnące okno co krok.

**Jak przenieść do innych silników.** Krótka ścieżka dla greedy, progi w przestrzeni logitów, selekcja kopcem zamiast sortowania, przyrostowa detokenizacja z oknem.

**Przydatność dla unpolar.** Brak. unpolar nie losuje tokenów; liczy jedną softmax float32 z temperaturą kalibracji po logitach kodów opcji.

### T20. Tokenizer BPE na liście połączonej indeksami i kolejce priorytetowej z leniwym odrzucaniem

![T20: Tokenizer BPE na liście połączonej indeksami i kolejce priorytetowej z leniwym odrzucaniem](kkokosa--dotllm/t20.svg)

| | |
| --- | --- |
| Kategoria | `serving-io` |
| Commity | [`35a1b6326add`](https://github.com/kkokosa/dotLLM/commit/35a1b6326addd9ebceedd2afe4459806b3f1c162) tokenizer BPE (SentencePiece i tiktoken); [`32cb02eae3d0`](https://github.com/kkokosa/dotLLM/commit/32cb02eae3d0072259c4eadedbb96128dacc1273) pre-tokenizacja regex per segment; [`56e0aa538cb2`](https://github.com/kkokosa/dotLLM/commit/56e0aa538cb2a48053204c3f856dbde9b518ed28) usunięcie LINQ w obsłudze żądań; [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) drzewo prefiksów dla special tokens; [`7e44cad3e809`](https://github.com/kkokosa/dotLLM/commit/7e44cad3e8093e37e26297eddcd0bb61a0a35aa1) pomiar wobec naiwnej implementacji |
| PR | [#16](https://github.com/kkokosa/dotLLM/pull/16), [#110](https://github.com/kkokosa/dotLLM/pull/110), [#113](https://github.com/kkokosa/dotLLM/pull/113), [#116](https://github.com/kkokosa/dotLLM/pull/116), [#412](https://github.com/kkokosa/dotLLM/pull/412) |
| unpolar | **brak**: tokenizacja jest w llama.cpp i nie występuje w budżetach |

**Problem.** Naiwny BPE w C# (obiekty węzłów, klucze string, konkatenacja do wyszukiwania) alokuje dużo na każde żądanie.

**Mechanizm.**
- `BpeCore`: symbole w jednej tablicy `struct Symbol { Prev, Next, TokenId, Deleted }` z `ArrayPool`, połączone indeksami; scalenie to zmiana dwóch pól.
- `PriorityQueue<BgramEntry, (rank, leftIdx)>` (dla SentencePiece `(−score, leftIdx)`); wpis nieaktualny po wcześniejszym scaleniu jest odrzucany przy zdjęciu z kolejki (sprawdzenie `Deleted`, sąsiedztwa i `ExpectedLeft/Right`); po scaleniu do kolejki wracają tylko dwie nowe pary.
- Rangi tiktoken w `Dictionary<(int, int), int>` po parach id; id scalonego tokenu z `Trie` po sklejeniu w `stackalloc char[256]`.
- [`32cb02eae3d0`](https://github.com/kkokosa/dotLLM/commit/32cb02eae3d0072259c4eadedbb96128dacc1273): regex z `tokenizer.ggml.pre` (`EnumerateMatches` na spanie), BPE per segment, więc kolejki są małe.
- [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b): special tokens wyszukiwane przez `Trie` zamiast porównania wszystkich na każdej pozycji.
- [`56e0aa538cb2`](https://github.com/kkokosa/dotLLM/commit/56e0aa538cb2a48053204c3f856dbde9b518ed28): pętle zamiast `Select(...).ToArray()` w `RequestConverter`; PR: „The LINQ allocations were minor … dwarfed by inference cost”.

**Efekt.** PR #412 (`net10.0`, X64 RyuJIT AVX-512, słownik SmolLM-135M 49k, wynik sprawdzony jako identyczny z wersją naiwną): 1 024 znaki: 130,6 µs i 32,82 KB wobec 226,6 µs i 335,15 KB; 8 192 znaki: 2 109 µs wobec 3 187 µs; 32 768 znaków: 8 724 µs i 1 049,15 KB wobec 21 361 µs i 10 579,91 KB. Autor: „The allocation gap is stable at ~10x across a 32x size range. The time gap is 1.5-2.5x and non-monotonic — worth quoting carefully, since '10x the garbage' and '10x faster' are not the same claim.”

**Koszty i ograniczenia.**
- PR #412: „These numbers also show the engine allocating ~32 bytes per input character and triggering Gen2 collections, which does not match the 'no per-request garbage' description. Filed separately as #413.” Do HEAD nienaprawione.
- Serwer tokenizuje prompt dwa razy: `RequestValidator` liczy tokeny przez `CountTokens`, czyli `Encode().Length`, a potem `Generate` koduje ponownie.
- Interpretacja z czytania kodu (nieodtworzona): regex pre-tokenizacji działa na tekście po mapowaniu bajtów GPT-2, w którym spacja to `Ġ`, czyli litera.

**Jak przenieść do innych silników.** Lista symboli w tablicy z indeksami, kolejka z leniwym odrzucaniem i klucze par id to standard szybkich BPE. Lekcja z PR #412: porównywać z naiwną wersją o identycznym wyniku i podawać czas oraz alokacje osobno.

**Przydatność dla unpolar.** Brak. Tokenizację robi llama.cpp, prompt ma do ok. 1 000 tokenów, a budżety unpolar jej nie wyodrębniają.

### T21. Rozgrzewka JIT przy starcie serwera i opcjonalny Native AOT

![T21: Rozgrzewka JIT przy starcie serwera i opcjonalny Native AOT](kkokosa--dotllm/t21.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`5c3cb00937f2`](https://github.com/kkokosa/dotLLM/commit/5c3cb00937f20bce9ff40086c9cf93813fbb6957) rozgrzewka przy starcie serwera; [`80c019663a1a`](https://github.com/kkokosa/dotLLM/commit/80c019663a1af8deb7c23eaab0edf43dbbf193b2) Native AOT; [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d) poprawka pomiaru AOT |
| PR | [#93](https://github.com/kkokosa/dotLLM/pull/93), [#95](https://github.com/kkokosa/dotLLM/pull/95), [#411](https://github.com/kkokosa/dotLLM/pull/411) |
| unpolar | **częściowa**: ciepły proces na iPhonie jest o ok. 14% szybszy od świeżego (M27i); rozgrzewka przed pierwszym elementem może przenieść część tego kosztu |

**Problem.** Pierwsze zapytanie w świeżym procesie płaci kompilację JIT na poziomie Tier-0, inicjalizację cuBLAS i pierwsze dotknięcie stron wag.

**Mechanizm.**
- `WarmupRunner.Run`: 3 iteracje `Generate` na krótkim promptcie („3 iterations of short dummy inference (10 prompt tokens, 16 generated tokens, greedy sampling)”), potem czyszczenie prompt cache, potem `IsReady = true`; do tego czasu `/ready` zwraca 503. Tylko serwer; `run` nie ma rozgrzewki. Opcje `--no-warmup`, `--warmup-iterations`. Uzasadnienie z PR: „Iteration 1 pays Tier-0 JIT (slowest), Iteration 2 sees some Tier-1 promotions, Iteration 3 reaches near steady-state.” Kompilacja PTX odbywa się już przy ładowaniu modelu.
- Native AOT (opcja `PublishAot`): JSON przez source generator, `WebApplication.CreateSlimBuilder`, `TrimmerRoots.xml` dla bibliotek bez adnotacji, jeden plik „~24MB”. Domyślnym trybem zostaje JIT, bo „Dynamic PGO gives better steady-state CPU decode throughput”.

**Efekt.**
- PR #93 (CPU, sprzęt niepodany), SmolLM-135M Q8_0: start 3 113 ms → 5 174 ms (w tym rozgrzewka 1 955 ms), pierwsze zapytanie 811 → 107 ms (7,6×). Llama-3.2-1B Q8_0: start 4 626 → 8 177 ms, pierwsze zapytanie 1 733 → 606 ms. PR: „Average first-request speedup: ~2-7x (model-dependent)”; Ministral-3-3B 1,1×.
- PR #95 (Windows 11, AMD Ryzen, 2 generowane tokeny): start AOT średnio „1.60x faster”, decode małych modeli AOT „1.36x–3.93x faster”. Poprawka [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d): „Decode throughput was therefore measured over two tokens in a freshly spawned process, so the figure was dominated by tiered-JIT warm-up rather than by decode”; po pomiarze na 128 tokenach „Decode ratio (AOT/JIT) goes from 5.15x to 0.68x on SmolLM-135M and from 1.04x to 0.38x on Llama-3.2-1B, i.e. JIT wins steady-state decode … AOT wins init on the 1B (604ms -> 335ms, 1.81x)”.

**Koszty i ograniczenia.** Rozgrzewka wydłuża start bardziej, niż skraca pierwsze zapytanie (SmolLM: +2,1 s startu, −0,7 s zapytania), więc opłaca się tylko, gdy start jest ukryty za bramką gotowości. AOT traci Dynamic PGO. `docs/AOT.md` w HEAD nadal pokazuje tabelę z pomiarów na 2 tokenach.

**Jak przenieść do innych silników.** Rozgrzewka ma sens wszędzie tam, gdzie między startem procesu a pierwszym zapytaniem jest czas: krótki forward na typowym kształcie wejścia, potem wyczyszczenie stanu (cache, pamięć sekwencji). W silnikach z JIT trzeba ją powtórzyć kilka razy, w natywnych wystarczy raz.

**Przydatność dla unpolar.** Częściowa. Ciepły proces jest na iPhonie o ok. 14% szybszy od świeżego (M27i), a jedna decyzja dla filtra trwa 1 339 ms w świeżym procesie. Interpretacja: unpolar nie ma JIT, ale świeży proces też płaci za pierwsze dotknięcie stron zmapowanych wag i inicjalizację Accelerate. llama.cpp ma rozgrzewkę tylko w `common` (`params.warmup`), nie w bibliotece, więc `BasalRuntime` jej nie dostaje. Zysk istnieje tylko wtedy, gdy między startem handlera a pierwszym elementem jest przerwa, a kosztem jest dodatkowe zużycie CPU i energii. Następny krok: w `BasalRuntime` po utworzeniu kontekstu zdekodować 37-tokenowy początek szablonu na sekwencji roboczej i ją wyczyścić; na iPhonie Air zmierzyć w trzech świeżych procesach czas pierwszego elementu, szczyt `phys_footprint` i odczyty, oraz sprawdzić, czy rozszerzenie może wysłać wiadomość do handlera przed pierwszym elementem.

### T22. Wagi wskazywane w zmapowanym pliku GGUF i bufory pośrednie poza stertą GC

![T22: Wagi wskazywane w zmapowanym pliku GGUF i bufory pośrednie poza stertą GC](kkokosa--dotllm/t22.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`87b4de93e1bc`](https://github.com/kkokosa/dotLLM/commit/87b4de93e1bca1dcad853d477e85267ff15778ca) parser GGUF z `MemoryMappedFile`; [`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c) wagi jako wskaźniki do mapowania i bufory forward poza GC; [`329945373f9a`](https://github.com/kkokosa/dotLLM/commit/329945373f9a25270fe353ca7beb7049cbc6a767) walidacja wyrównania i granic tensorów |
| PR | [#12](https://github.com/kkokosa/dotLLM/pull/12), [#22](https://github.com/kkokosa/dotLLM/pull/22), [#111](https://github.com/kkokosa/dotLLM/pull/111) |
| unpolar | **brak**: unpolar już mapuje wagi, a ggml rezerwuje bufor obliczeń raz |

**Problem.** W .NET kopiowanie wag do tablic zarządzanych podwaja pamięć i obciąża GC, a alokacje w pętli decode wywołują kolekcje.

**Mechanizm.**
- `GgufFile.Open`: nagłówek i metadane przez `BinaryReader`, cały plik mapowany tylko do odczytu (`MemoryMappedFile.CreateFromFile`, `AcquirePointer`), tensor to `DataBasePointer + DataOffset`. Bez prefetchu i `mlock`.
- `TransformerWeights`: normy i biasy dekwantyzowane do `float[]` przy ładowaniu, projekcje i embedding jako `nint` do mapowania z typem kwantyzacji; LM head przy tied embeddings to ten sam wskaźnik.
- `TransformerForwardState`: wszystkie bufory aktywacji z `NativeMemory.AlignedAlloc(…, 64)`, poza stertą GC; `EnsureCapacity` rośnie do potęgi dwójki i nie maleje; decode używa istniejących buforów. Tablice cos/sin RoPE liczone raz.
- [`329945373f9a`](https://github.com/kkokosa/dotLLM/commit/329945373f9a25270fe353ca7beb7049cbc6a767): sprawdzenie, że wyrównanie to potęga dwójki, a `offset + rozmiar` tensora mieści się w pliku.

**Efekt.** `docs/BENCHMARKS.md` z [`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c) (Ryzen 9 7950X, SmolLM-135M Q8_0, 136 MiB): „Load time | 228 ms | 203 ms | 0.89× (dotLLM faster)” wobec llama.cpp b5291; „Model weights 136.4 MiB (memory-mapped)”, „Compute 0.9 MiB”.

**Koszty i ograniczenia.** Od [`cdb523412557`](https://github.com/kkokosa/dotLLM/commit/cdb52341255738c7672a2fdd9161df1f81e25d3b) projekcje mają drugą kopię R4 w RAM, więc „bez kopii” przestało być prawdą ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)). `Forward` nadal alokuje natywnie nowy tensor z logitami w każdym wywołaniu. Bufory nie maleją po jednym długim promptcie.

**Jak przenieść do innych silników.** Dla silników z GC: wagi jako wskaźniki do mapowanego pliku, aktywacje w pamięci natywnej z wyrównaniem do 64 B, test „Allocated: 0 B” w benchmarkach kerneli.

**Przydatność dla unpolar.** Brak. unpolar już ładuje wagi przez mmap (`load_mode = MMAP`, 1,0 MB w budżecie iOS), a ggml rezerwuje bufor obliczeń przy tworzeniu kontekstu (9,9 MB w budżecie).

### T23. Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET

![T23: Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET](kkokosa--dotllm/t23.svg)

| | |
| --- | --- |
| Kategoria | `tooling` |
| Commity | [`0ff9e6235a0a`](https://github.com/kkokosa/dotLLM/commit/0ff9e6235a0a1dcc8c4da71a2e2087ac618e33aa) `InferenceTimings`; [`653dca0b7a58`](https://github.com/kkokosa/dotLLM/commit/653dca0b7a58aa82598567667373375546112f31) BenchmarkDotNet i `bench_compare.py` z llama.cpp; [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9) best-of-N, CV, `bench_history.py`; [`e77bc581aeb5`](https://github.com/kkokosa/dotLLM/commit/e77bc581aeb59c191e1f5ea1a18d9856b7e98383) równa liczba wątków; [`39e407351716`](https://github.com/kkokosa/dotLLM/commit/39e407351716b9d4fde839230eada1ec2a4ed133) wiele runtime'ów .NET; [`5c42a4ad9eb1`](https://github.com/kkokosa/dotLLM/commit/5c42a4ad9eb1677451b33b5be76efe0664308e36) prompty, które naprawdę generują; [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d) pomiar AOT w stanie ustalonym |
| PR | [#43](https://github.com/kkokosa/dotLLM/pull/43), [#44](https://github.com/kkokosa/dotLLM/pull/44), [#67](https://github.com/kkokosa/dotLLM/pull/67), [#404](https://github.com/kkokosa/dotLLM/pull/404), [#406](https://github.com/kkokosa/dotLLM/pull/406), [#408](https://github.com/kkokosa/dotLLM/pull/408), [#411](https://github.com/kkokosa/dotLLM/pull/411) |
| unpolar | **brak**: narzędzie, nie zmienia czasu ani pamięci |

**Problem.** Porównania z llama.cpp i między commitami dawały wyniki, które nie mierzyły tego, co deklarowały.

**Mechanizm.**
- `InferenceTimings`: `Stopwatch` wokół prefillu, każdego decode i samplingu.
- `InferenceBenchmarks` (BenchmarkDotNet, 2 rozgrzewki, 5 pomiarów) i `bench_compare.py`: llama.cpp z `--mlock`, jeden odrzucony przebieg, mediana; wyniki z procesu BDN przez plik JSON.
- [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9): best-of-N i współczynnik zmienności (CV) zamiast mediany: „On a non-isolated machine, run-to-run noise is typically 6--30%”; `bench_history.py` buduje każdy commit w osobnym worktree.
- PR #400 (lipiec): kandydat i baseline zbudowane z jednego drzewa do osobnych katalogów i uruchamiane na przemian; mediana z 9 par i liczba wygranych.
- [`e77bc581aeb5`](https://github.com/kkokosa/dotLLM/commit/e77bc581aeb59c191e1f5ea1a18d9856b7e98383): „the harness was comparing dotLLM on 32 threads against llama.cpp on 16”.
- [`39e407351716`](https://github.com/kkokosa/dotLLM/commit/39e407351716b9d4fde839230eada1ec2a4ed133): `MultiRuntimeConfig` uruchamia BDN na kilku TFM; wcześniej wyniki runtime'ów nadpisywały jeden plik: „both runtimes reported identical tok/s while their Means differed (86.59 ms vs 66.05 ms)”.
- [`5c42a4ad9eb1`](https://github.com/kkokosa/dotLLM/commit/5c42a4ad9eb1677451b33b5be76efe0664308e36): prompty medium i large na modelach instruct kończyły się od razu: „every decode measurement from `--prompt-size medium` or `large` was empty on instruction-tuned models”.

**Efekt.**
- `docs/BENCHMARKS.md` z [`653dca0b7a58`](https://github.com/kkokosa/dotLLM/commit/653dca0b7a58aa82598567667373375546112f31) (Ryzen 7 5800HS, .NET 10, llama.cpp b5291, Q8_0, krótki prompt): decode wobec llama.cpp 0,74× (SmolLM-135M), 0,95× (Llama 1B), 1,01× (Llama 3B); prefill 0,32×, 0,49×, 0,57×. Interpretacja: według #404 te porównania mogły zestawiać różne liczby wątków.
- Ten sam kod na dwóch runtime'ach (baseline z PR #400, Llama-3.2-1B Q8_0, prompt 611 tokenów): prefill 5 114,0 ms na .NET 10.0.10 i 3 642,6 ms na .NET 11.0.0-p6.
- PR #406 (SmolLM-135M Q8_0, 16 wątków, test dymny): „304.6 360.3 417.0” tok/s dla llama.cpp, .NET 10 i .NET 11; PR: „they demonstrate the plumbing, not engine performance”.

**Koszty i ograniczenia.** `docs/BENCHMARKS.md` w HEAD nadal opisuje medianę i „Thread parity — both engines default to all available cores”. Interpretacja: best-of-N w BDN obejmuje też przebiegi rozgrzewkowe, co zawyża CV.

**Jak przenieść do innych silników.** Przeplatane pary A/B z dwóch buildów tego samego drzewa, liczba wygranych obok mediany, jawne „unproven”, gdy różnica jest w szumie, równa liczba wątków i sprawdzenie, że benchmark generuje tyle tokenów, ile deklaruje.

**Przydatność dla unpolar.** Brak jako optymalizacja. Metodę przeplatanych par warto przenieść do pomiarów na iPhonie, gdzie pętle ciągłe są 1,30–1,37 raza wolniejsze od świeżego procesu (M27i, M27e), więc drift termiczny łatwo przykrywa zmianę o kilka procent.

## Ślepe zaułki i regresje

- **Microkernel outer-product dla prefillu** ([`5531fa45d741`](https://github.com/kkokosa/dotLLM/commit/5531fa45d741dbe9799c5d98b5ec80f481f9737d), PR #61). Kafel 4 wiersze × 3 tokeny na R4 miał oszczędzić ładowania wag. Commit: „4×3 microkernel is ~14% slower than 3× VecDot calls due to RyuJIT spilling 7+ YMM registers to stack (23 needed, 16 available) and Half.op_Explicit not being inlined (72 function calls per block loop)”; wstępne wyciągnięcie skal zmniejszyło stratę do 4%, wariant wiersz po wierszu był o 13% (tabela PR) albo 78% (commit) wolniejszy. Dispatch wycofano w tym samym PR; PR #400 zmierzył na AVX-512 „7–9% slower”. Lekcja: na JIT z 16 rejestrami YMM większy mikrokernel przegrywa z prostszym kernelem w kafelkowanej pętli ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)).
- **AVX-VNNI na układzie R4** ([`d88040451d7d`](https://github.com/kkokosa/dotLLM/commit/d88040451d7db56e5dfef9d5754ad0955b0f7fe5)). 1,7–1,9× wolniej; przyczyna to skala co 32 wartości, która przerywa łańcuch int32. Kernel został bez dispatchu ([T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni)).
- **AVX-512 przed AVX2 w dispatchu** ([`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c)). PR #416 zmierzył na hoście AVX-512 AVX2 4-row 695,54 ns wobec 816,83 ns dla AVX-512; kolejność nie została zmieniona (issue #415).
- **Własny exp w SwiGLU** ([`6c06fbf6967c`](https://github.com/kkokosa/dotLLM/commit/6c06fbf6967c92d8c4796334e7163cdb5547f943)). „compounded across 9+ layers, producing completely different greedy decode outputs”; wrócił `TensorPrimitives.Sigmoid`. W attention przybliżony exp z tego samego dnia został ([T10. Przybliżony exp Schraudolpha w softmaxie attention](#t10-przybliżony-exp-schraudolpha-w-softmaxie-attention)).
- **Kernele K-quant × Q8_0** ([`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354)). Dawały bełkot, zostały wyłączone, a K-quants liczyły przez dekwantyzację wiersza do czasu Q8_K w [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2).
- **Prompt eval po tuningu SIMD** ([`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c)). `docs/BENCHMARKS.md`: prompt eval 278,54 → 677,45 ms/token („2.4× slower”) przy szybszym decode; przypisane rozgrzewce JIT bez sprawdzenia.
- **Limit wątków decode** ([`d1978d294fc8`](https://github.com/kkokosa/dotLLM/commit/d1978d294fc89aaf3571be5b4f6f30a9fb51a462) → [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9)). Bez topologii limit spadał do 2 wątków: Llama-3B Q4_K_M 11,8 → 2,7 tok/s.
- **Logity dla wszystkich pozycji** ([`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) → [`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c)). Wymóg weryfikacji speculative decoding spowalniał każdy prefill przez 7 miesięcy ([T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu)).
- **Speculative decoding** ([`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) → [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52)). Ścieżka probabilistyczna nie była poprawna rozkładowo; zmierzone przyspieszenia na CPU to 0,39×–1,11×. Commit wycofał też z README deklaracje continuous batching, LoRA i OpenTelemetry jako „(Planned)”.
- **Native AOT** ([`80c019663a1a`](https://github.com/kkokosa/dotLLM/commit/80c019663a1af8deb7c23eaab0edf43dbbf193b2) → [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d)). Pomiar na 2 tokenach wskazywał AOT jako szybszy w decode; po poprawce JIT wygrywa (0,68× i 0,38×).
- **FP16 residual na GPU** ([`4bcf0e0b603d`](https://github.com/kkokosa/dotLLM/commit/4bcf0e0b603d506b943aa95c06dd28051f21ada2)). Rozbieżność na Qwen (maxDiff 4,7 na warstwę, 14,9 po 24 warstwach) zapisana w ROADMAP, nienaprawiona ([T16. Backend CUDA z C#: PTX przez Driver API, aktywacje FP16, prefill przez cuBLAS, decode przez własny GEMV](#t16-backend-cuda-z-c-ptx-przez-driver-api-aktywacje-fp16-prefill-przez-cublas-decode-przez-własny-gemv)).
- **Wave 6 na RTX 3050** ([`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347)). Q4_K_M decode −15% i −13%; próbę poprawki przez `__launch_bounds__` i fast-math cofnięto w PR („no effect on laptop, made PC worse”), tak samo deduplikację RoPE.
- **Prompt cache za mały na drugą turę** ([`a89d9260dc14`](https://github.com/kkokosa/dotLLM/commit/a89d9260dc14c8c01ea04774ed66455af1a1ec43) → [`62f1c63d46cf`](https://github.com/kkokosa/dotLLM/commit/62f1c63d46cfd72b30d1e33de6dd2e14468b2b32)). Wyjątek przy decode po przekroczeniu `MaxLength`; znany od kwietnia, naprawiony w listopadzie.

## Lekcje dla innych silników

1. **Kolejność dostępu do wag w prefillu** (lokalne CPU, mobilne). Kafel wag w L2 dla wszystkich tokenów promptu dał 1,2–1,7× bez nowych kerneli ([T1. Prefill jako GEMM z jednorazową kwantyzacją wejścia i kaflami wag w L2](#t1-prefill-jako-gemm-z-jednorazową-kwantyzacją-wejścia-i-kaflami-wag-w-l2)). Warunek: prefill liczony macierzowo i wejście skwantyzowane raz.
2. **Układ wag kosztuje pamięć; mierz footprint razem z kopią** (każdy silnik z repackingiem). Przeplot R4 przyspieszył prefill o 12–15%, ale podwoił working set, a raport pamięci przez ponad cztery miesiące tego nie pokazywał ([T2. Przeplot wierszy R4 przy ładowaniu i L2-tiled GEMM na układzie R4](#t2-przeplot-wierszy-r4-przy-ładowaniu-i-l2-tiled-gemm-na-układzie-r4)). Repacking powinien zastępować oryginał, nie leżeć obok.
3. **Testy równości bitów przy zmianie instrukcji** (silniki z wymaganiami numerycznymi). NEON, VNNI i fuzje w dotLLM są sprawdzane na surowych bitach wyniku wobec wersji skalarnej ([T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni), [T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](#t5-kernele-neon-z-sdot-dla-q8_0-q5_0-i-k-quants-bit-w-bit-zgodne-ze-scalar), [T8. Fused RMSNorm z kwantyzacją i kafelkowy SwiGLU w decode](#t8-fused-rmsnorm-z-kwantyzacją-i-kafelkowy-swiglu-w-decode)). Dla projektów z budżetem dryfu (jak 0,01 w unpolar) to tani sposób, żeby zmiana kernela nie zjadała budżetu po cichu.
4. **Skala co 32 wartości ogranicza szerszy SIMD** (CPU x86 i ARM). VNNI i AVX-512 nie wygrały z AVX2 na Q8_0, bo konwersja i skalowanie co blok przerywają akumulację całkowitą ([T4. Kernele Q8_0 na x86: sign trick, akumulator FMA, 4 wiersze naraz, AVX-512 i AVX-VNNI](#t4-kernele-q8_0-na-x86-sign-trick-akumulator-fma-4-wiersze-naraz-avx-512-i-avx-vnni)). Zysk z szerszych instrukcji wymaga bloków typu Q8_K albo akumulacji przez kilka bloków.
5. **Przeplatane pary A/B i jawne „unproven”** (wszystkie silniki). Najmocniejsze wyniki dotLLM pochodzą z dwóch buildów tego samego drzewa uruchamianych na przemian; zmiany poniżej szumu PR opisuje jako niepotwierdzone ([T23. Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET](#t23-metodologia-pomiarów-benchmarkdotnet-porównanie-z-llamacpp-przeplatane-ab-i-wiele-runtimeów-net)).
6. **Runtime to też dźwignia** (silniki w językach zarządzanych). Ten sam kod liczył prefill 3 643 ms na .NET 11 i 5 114 ms na .NET 10 ([T23. Metodologia pomiarów: BenchmarkDotNet, porównanie z llama.cpp, przeplatane A/B i wiele runtime'ów .NET](#t23-metodologia-pomiarów-benchmarkdotnet-porównanie-z-llamacpp-przeplatane-ab-i-wiele-runtimeów-net)); Native AOT przegrywa z JIT z Dynamic PGO w stanie ustalonym ([T21. Rozgrzewka JIT przy starcie serwera i opcjonalny Native AOT](#t21-rozgrzewka-jit-przy-starcie-serwera-i-opcjonalny-native-aot)).
7. **Liczyć wyjście tylko tam, gdzie ktoś je czyta, i pilnować tego testem** (wszystkie silniki). Funkcja dodana dla jednej ścieżki (weryfikacja speculative decoding) zmieniła koszt wszystkich prefillów ([T11. Final norm i LM head tylko dla ostatniej pozycji promptu](#t11-final-norm-i-lm-head-tylko-dla-ostatniej-pozycji-promptu)).
8. **Mechanizm serwerowy bez współbieżności nic nie daje** (silniki lokalne). Paged KV bez kernela czytającego bloki i bez równoległych sekwencji dodaje kopię ([T13. Paged KV cache: pula bloków po 16 tokenów, tablice bloków i kopiowanie do bufora przed attention](#t13-paged-kv-cache-pula-bloków-po-16-tokenów-tablice-bloków-i-kopiowanie-do-bufora-przed-attention)); speculative decoding na CPU z małym modelem draft był wolniejszy w dwóch z trzech par ([T15. Speculative decoding: draft, weryfikacja k+1 tokenów jednym forwardem, rollback przez długość cache](#t15-speculative-decoding-draft-weryfikacja-k1-tokenów-jednym-forwardem-rollback-przez-długość-cache)).

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `90ef5adfc111`; jednostką jest commit squash albo zmergowany pull request. Repozytorium ma 92 takie commity od 2026-02-25 do 2026-11-07.
- Pominięte automatycznie: 23 commity zmieniające tylko docs, CI lub testy. Pozostałe 69 przejrzane po opisie i katalogach; 53 uznane za związane z wydajnością.
- Przeczytane w całości (diff i opis PR): wszystkie 53. Ścieżkę CPU prefillu i kerneli (13 commitów) autor analizy przeczytał sam; pozostałe pięć grup kategorii przeczytali pomocniczy agenci według tych samych zasad, a liczby w raporcie pochodzą z ich dosłownych cytatów z commitów, PR i plików `docs` zmienionych w commicie. Commit [`e2171e057275`](https://github.com/kkokosa/dotLLM/commit/e2171e05727509b26578e9741914354608b0504d) zmienia tylko skrypt, więc triage go pominął, ale raport go cytuje, bo odwraca wniosek o AOT.
- Opisy PR od marca do lipca pisał w dużej części Claude Code, a w listopadzie GitHub Copilot. Pomiary w nich są zgłoszone przez autorów; analiza ich nie powtarzała. Wiele PR nie podaje sprzętu ani liczby wątków; raport zaznacza to przy liczbach.
- Zdania oznaczone „Interpretacja z czytania kodu (nieodtworzona)” to możliwe błędy znalezione przy czytaniu HEAD, nieuruchamiane.
- Twierdzenia o llama.cpp b12110 sprawdzono w kodzie tagu `b12110` (`ggml-cpu.c`, `arch/arm/quants.c`, `src/models/qwen35.cpp`, `src/llama-context.cpp`, `common/common.cpp`). Profil unpolar pochodzi z `references/unpolar.md` (stan 2026-12-03).
- Historia nie zawiera żadnego pomiaru na ARM, więc efektu kerneli NEON ([T5. Kernele NEON z SDOT dla Q8_0, Q5_0 i K-quants, bit w bit zgodne ze scalar](#t5-kernele-neon-z-sdot-dla-q8_0-q5_0-i-k-quants-bit-w-bit-zgodne-ze-scalar)) nie da się ocenić z repozytorium.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2026-11-07 | [`a2880cbfa81e`](https://github.com/kkokosa/dotLLM/commit/a2880cbfa81e9860217ebf22fee9186f6ee52732) | `kernels` | Route K-quant prefill through L2-tiled R4 GEMM (#451) | T2, T6 |
| 2026-11-07 | [`90ef5adfc111`](https://github.com/kkokosa/dotLLM/commit/90ef5adfc11174a24306d28b1948fc4ae735cb20) | `kernels` | perf(cpu): add ARM64 NEON Dp.DotProduct kernels for Q8_0, Q5_0, Q4_K, Q5_K, and Q6_K (#452) | T5 |
| 2026-11-07 | [`318c5d1c6615`](https://github.com/kkokosa/dotLLM/commit/318c5d1c6615b31634a592b1268831c73fde400c) | `sampling-output` | Skip non-final LM head projection and logit scratch during prefill (#450) | T11 |
| 2026-11-06 | [`62f1c63d46cf`](https://github.com/kkokosa/dotLLM/commit/62f1c63d46cfd72b30d1e33de6dd2e14468b2b32) | `kv-cache` | Fix Qwen3 Jinja slice step support, PrefixCache KV capacity check, and Sample.Server CLI options (#449) | T12 |
| 2026-07-30 | [`d88040451d7d`](https://github.com/kkokosa/dotLLM/commit/d88040451d7db56e5dfef9d5754ad0955b0f7fe5) | `kernels` | perf(cpu): measure AVX-VNNI for the R4 Q8_0 prefill kernel — negative (#414) (#416) | T4 |
| 2026-07-30 | [`7e44cad3e809`](https://github.com/kkokosa/dotLLM/commit/7e44cad3e8093e37e26297eddcd0bb61a0a35aa1) | `tooling` | bench: measure the BPE encoder against a naive allocating baseline (#410) (#412) | T20 |
| 2026-07-29 | [`e77bc581aeb5`](https://github.com/kkokosa/dotLLM/commit/e77bc581aeb59c191e1f5ea1a18d9856b7e98383) | `tooling` | bench: add --threads to match thread counts across engines (#403) (#404) | T23 |
| 2026-07-29 | [`a9aea8b51158`](https://github.com/kkokosa/dotLLM/commit/a9aea8b51158f2b0d1a1ab64ee43486e798c38e2) | `kernels` | perf(cpu): route Q8_0 prefill through an L2-tiled R4 GEMM (#400) | T2 |
| 2026-07-29 | [`a73a5d1027ec`](https://github.com/kkokosa/dotLLM/commit/a73a5d1027ec5f2c16d418f99be875bf4ef1fb3d) | `memory` | fix(cli): count R4 repacked buffers in reported memory (#397) (#398) | T2 |
| 2026-07-29 | [`7c7d57cc1fc2`](https://github.com/kkokosa/dotLLM/commit/7c7d57cc1fc2c923c4e9c96bbccdf790fe889e42) | `kernels` | perf(cpu): use AVX-VNNI vpdpbusd for the Q8_0 4-row dot product (#397) (#399) | T4 |
| 2026-07-29 | [`5c42a4ad9eb1`](https://github.com/kkokosa/dotLLM/commit/5c42a4ad9eb1677451b33b5be76efe0664308e36) | `tooling` | bench: make medium/large prompts elicit generation; tolerate degenerate llama.cpp runs (#407) (#408) | T23 |
| 2026-07-29 | [`39e407351716`](https://github.com/kkokosa/dotLLM/commit/39e407351716b9d4fde839230eada1ec2a4ed133) | `tooling` | bench: run BDN against multiple .NET runtimes in one comparison (#405) (#406) | T23 |
| 2026-04-13 | [`dcc9986134d6`](https://github.com/kkokosa/dotLLM/commit/dcc9986134d6b784906ab657a585a46a60199d52) | `speculative-decoding` | Restrict speculative decoding to greedy, demote overstated features (#121) (#122) | T15, T19 |
| 2026-04-10 | [`e8f89512eb63`](https://github.com/kkokosa/dotLLM/commit/e8f89512eb63a009c62ddad706e64e9edc94d347) | `hardware-backends` | Wave 6: CUDA kernel rewrite — attention, dequant, vectorization (#108) (#114) | T16 |
| 2026-04-10 | [`d156058ac645`](https://github.com/kkokosa/dotLLM/commit/d156058ac645df9c8e8c4cac6d54bd48e69ce31b) | `kernels` | Wave 7: CPU performance — partial sort, schema cache, AVX2 gaps, tokenizer (#109) (#116) | T19, T18, T20 |
| 2026-04-09 | [`56e0aa538cb2`](https://github.com/kkokosa/dotLLM/commit/56e0aa538cb2a48053204c3f856dbde9b518ed28) | `cpu-overhead` | Wave 4: Server hardening — validation, LINQ removal, security docs (#113) | T20 |
| 2026-04-08 | [`c9d56fe7f88b`](https://github.com/kkokosa/dotLLM/commit/c9d56fe7f88b7b7310eaaba699e7a996a5cbd53c) | `speculative-decoding` | Step 43: Speculative decoding — draft-verify-accept loop with KV-cache rollback (#98) (#99) | T15, T11 |
| 2026-04-08 | [`32cb02eae3d0`](https://github.com/kkokosa/dotLLM/commit/32cb02eae3d0072259c4eadedbb96128dacc1273) | `serving-io` | Wave 1: Security & crash fixes (P0) (#110) | T20 |
| 2026-04-07 | [`17bc43835faa`](https://github.com/kkokosa/dotLLM/commit/17bc43835faa5e89b020f45010fd1afaf6da648d) | `kv-cache` | Step 36: Paged KV-cache — PagedAttention with block pool, block tables, CLI flags (#96) (#97) | T13 |
| 2026-04-03 | [`a89d9260dc14`](https://github.com/kkokosa/dotLLM/commit/a89d9260dc14c8c01ea04774ed66455af1a1ec43) | `kv-cache` | Step 54: Simple prompt caching — live KV-cache reuse for multi-turn conversations (#91) | T12 |
| 2026-04-03 | [`80c019663a1a`](https://github.com/kkokosa/dotLLM/commit/80c019663a1af8deb7c23eaab0edf43dbbf193b2) | `loading-startup` | Step 55: Native AOT (experimental) — trimming-safe single-file deployment (#94) (#95) | T21 |
| 2026-04-03 | [`5c3cb00937f2`](https://github.com/kkokosa/dotLLM/commit/5c3cb00937f20bce9ff40086c9cf93813fbb6957) | `loading-startup` | Step 46: Warm-up — JIT pre-compilation, CUDA kernel pre-loading (#92) (#93) | T21 |
| 2026-04-01 | [`230221e17ca6`](https://github.com/kkokosa/dotLLM/commit/230221e17ca64b4ef2df9c43e7741a2aa2d8b364) | `sampling-output` | Step 40: JSON Schema — schema-compiled constrained decoding (#78) (#79) | T18 |
| 2026-04-01 | [`17cec2aaf552`](https://github.com/kkokosa/dotLLM/commit/17cec2aaf552df4550c601b526ecb0f540986843) | `sampling-output` | Step 41: Regex + CFG — DFA-based RegexConstraint and PDA-based GrammarConstraint (#80) (#81) | T18 |
| 2026-03-31 | [`bf15f1a71690`](https://github.com/kkokosa/dotLLM/commit/bf15f1a716904477580af8cbe68b2bf3abd60aa4) | `sampling-output` | Step 39: JSON mode — FSM-based constrained decoding (#76) (#77) | T18 |
| 2026-03-30 | [`1652b8647b31`](https://github.com/kkokosa/dotLLM/commit/1652b8647b31d28defce7aa48ef0c860af44e405) | `kv-cache` | Step 33: KV-cache quantization — Q8_0/Q4_0 compression, mixed-precision window (#75) | T14 |
| 2026-03-28 | [`0e482e430e75`](https://github.com/kkokosa/dotLLM/commit/0e482e430e755961777debbf2277f68d6a103678) | `memory` | Step 32: CPU/GPU hybrid — layer offloading, --gpu-layers N (#73) | T17 |
| 2026-03-26 | [`4bcf0e0b603d`](https://github.com/kkokosa/dotLLM/commit/4bcf0e0b603d506b943aa95c06dd28051f21ada2) | `hardware-backends` | Step 31: CUDA GPU backend — PTX kernels, Driver API, FP16 pipeline (#71) | T16 |
| 2026-03-22 | [`8d1f6d359c47`](https://github.com/kkokosa/dotLLM/commit/8d1f6d359c47f490563d6da7725fd47cb07b46d9) | `tooling` | Improve benchmark reliability: best-of-N, CV metrics, and history tooling (#67) | T23, T6 |
| 2026-03-13 | [`f50cefe37578`](https://github.com/kkokosa/dotLLM/commit/f50cefe375781f69d2ee3b7b73e62a5aa85e1275) | `kernels` | Step 28: Fast approximate exp/softmax — Schraudolph IEEE-754 bit trick (#63) | T10 |
| 2026-03-13 | [`d1978d294fc8`](https://github.com/kkokosa/dotLLM/commit/d1978d294fc89aaf3571be5b4f6f30a9fb51a462) | `cpu-overhead` | Step 30: NUMA-aware threading — spin-wait, topology, CPU pinning (#65) | T6 |
| 2026-03-13 | [`a06274353b4a`](https://github.com/kkokosa/dotLLM/commit/a06274353b4a95a02f62e299c0b80b02e59e25f6) | `attention` | Step 27: Tiled attention — O(N) memory flash-attention with online softmax (#62) | T9 |
| 2026-03-13 | [`6c06fbf6967c`](https://github.com/kkokosa/dotLLM/commit/6c06fbf6967c92d8c4796334e7163cdb5547f943) | `kernels` | Step 29: Operator fusion — fused RMSNorm+quantize, tiled SwiGLU (#64) | T8 |
| 2026-03-12 | [`cdb523412557`](https://github.com/kkokosa/dotLLM/commit/cdb52341255738c7672a2fdd9161df1f81e25d3b) | `kernels` | Step 25: Row-interleaved weight repacking — contiguous multi-row block layout (#52) (#60) | T2 |
| 2026-03-12 | [`5531fa45d741`](https://github.com/kkokosa/dotLLM/commit/5531fa45d741dbe9799c5d98b5ec80f481f9737d) | `kernels` | Step 26: Outer-product tiled matmul — kernels + investigation (blocked on AVX2) (#61) | T2 |
| 2026-03-11 | [`f3d3bf88aff5`](https://github.com/kkokosa/dotLLM/commit/f3d3bf88aff5941537fcd52435e63db7f829da09) | `kernels` | Step 23: Fused decode dispatch — Q/K/V and Gate/Up projection fusion (#58) | T7 |
| 2026-03-11 | [`c12ba0a5d329`](https://github.com/kkokosa/dotLLM/commit/c12ba0a5d329850e91574ca738732e7df32cdf63) | `quantization` | Step 24: Q8_1 input quantization — precomputed block sums for Q5_0 kernels (#59) | T3 |
| 2026-03-10 | [`f447091d8518`](https://github.com/kkokosa/dotLLM/commit/f447091d85185f648d1b0861090c432a2a50ebd1) | `model-architecture` | Step 20: Additional model architectures — Mistral, Phi, Qwen (#49) | T9 |
| 2026-03-09 | [`5b0468021150`](https://github.com/kkokosa/dotLLM/commit/5b04680211506114a00fe0c0a3f6703a935f9aa2) | `quantization` | Step 15: Q8_K input quantization and fused K-quant kernels (#46) | T3 |
| 2026-03-09 | [`4d5d978e15e1`](https://github.com/kkokosa/dotLLM/commit/4d5d978e15e1a4475d11765539a4ceb27f20d354) | `quantization` | Step 14: Q4_K_M dequantization, vec_dot kernels, and --quant CLI option (#28) (#45) | T3 |
| 2026-03-06 | [`653dca0b7a58`](https://github.com/kkokosa/dotLLM/commit/653dca0b7a58aa82598567667373375546112f31) | `tooling` | Step 13: BDN inference benchmarks and comparison script (#44) | T23 |
| 2026-03-06 | [`4789366fbb07`](https://github.com/kkokosa/dotLLM/commit/4789366fbb07e5c17fce9f262c35f3f9325618bf) | `cpu-overhead` | Step 20: Multi-threaded CPU inference (#36) (#39) | T6, T1 |
| 2026-03-06 | [`0ff9e6235a0a`](https://github.com/kkokosa/dotLLM/commit/0ff9e6235a0a1dcc8c4da71a2e2087ac618e33aa) | `tooling` | Step 12: Engine inference timings (#41) (#43) | T23 |
| 2026-03-05 | [`abc3f5412d8c`](https://github.com/kkokosa/dotLLM/commit/abc3f5412d8c232781bd76e7cb3388cdf9c96d79) | `kernels` | Cache-tiled GEMM loop reorder for prefill speedup (#38) | T1 |
| 2026-03-05 | [`51a2e6795910`](https://github.com/kkokosa/dotLLM/commit/51a2e6795910cbe00bd1e25bfc1242698770bc6c) | `kernels` | Step 10: SIMD kernel tuning (#26) (#37) | T4 |
| 2026-03-04 | [`482b75042422`](https://github.com/kkokosa/dotLLM/commit/482b750424228cde9a3c02a720c66120ab11af8a) | `sampling-output` | Step 8: Sampling pipeline, stop conditions, and CLI options (#24) | T19 |
| 2026-03-04 | [`115bc59ef6dd`](https://github.com/kkokosa/dotLLM/commit/115bc59ef6dd8668e168f9ef50b25e2e9cd08984) | `kv-cache` | Step 7: Simple KV-cache (#9) (#23) | T12 |
| 2026-03-04 | [`058a9fbbe3ac`](https://github.com/kkokosa/dotLLM/commit/058a9fbbe3acd3e76ff8cd4b648b09e3685dcc9c) | `memory` | Step 6: Llama forward pass (embedding → logits) (#8) (#22) | T22, T11 |
| 2026-03-03 | [`a0445576191a`](https://github.com/kkokosa/dotLLM/commit/a0445576191a8028bb8efebc271d8d26a23f5a94) | `attention` | Step 5: GQA Attention + RoPE kernels (#7) (#21) | T9 |
| 2026-03-03 | [`35a1b6326add`](https://github.com/kkokosa/dotLLM/commit/35a1b6326addd9ebceedd2afe4459806b3f1c162) | `serving-io` | Step 4: BPE Tokenizer (SentencePiece + tiktoken) (#6) (#16) | T20 |
| 2026-03-02 | [`c4f3bc3eddb6`](https://github.com/kkokosa/dotLLM/commit/c4f3bc3eddb63f61f52d1a73738296a7b9af706a) | `kernels` | Step 3: Basic CPU tensor ops (GEMV, RmsNorm, SiLU, Softmax, Add, Multiply) (#15) | T3, T4 |
| 2026-03-02 | [`24edc099e8f4`](https://github.com/kkokosa/dotLLM/commit/24edc099e8f430eece646c32b601be5ea2bfe083) | `quantization` | Closes #5 (#13) | T3 |
| 2026-03-01 | [`87b4de93e1bc`](https://github.com/kkokosa/dotLLM/commit/87b4de93e1bca1dcad853d477e85267ff15778ca) | `loading-startup` | Implement GGUF loader, CLI debug commands, HuggingFace integration (#12) | T22 |
